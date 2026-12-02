"""Dual-track zero-leakage aligned neural-to-acoustic dataset builders (Space A Mel & Space B Mimi).

Track 1 (`DutchAlignedSubjectStore`):
  - Synchronized `1024 Hz` intracranial sEEG + `24 kHz` real speech (`SingleWordProductionDutch`).
  - Strict `70 / 15 / 15` chronological split with `2.0 s` (`100` frames @ `50 Hz`) dead-zones.
  - Scalers & Mimi orthogonal subspace projector fitted strictly on `train` split.

Track 2 (`B2T25AlignedStore`):
  - `T15` 256-ch Area 6v intracortical spikes (`Brain-to-Text '25`: train / val / heldout test).
  - Trains a causal CTC forced aligner strictly on `train_trials` (`zero val/test leakage`).
  - Synthesizes coarticulated `24 kHz` speech via local Piper and time-aligns words/phonemes
    onto `T15`'s neural speech bursts (inserting true silence during pre/post/inter-word pauses
    rather than over-stretching vowels), yielding synchronized `50 Hz` Space A Mel, `12.5 Hz`
    Space B Mimi latents, `41`-class frame phoneme anchors, and `3D` prosody (`f0, energy, vad`).
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt
import piper
import torch
import torch.nn.functional as F
import torchaudio
from torch import nn

from neuroflow.config import StoragePaths
from neuroflow.dsp import (
    CausalIEEGConfig,
    CausalIEEGExtractor,
    TrainSplitScaler,
    smooth_spikes_causal,
)
from neuroflow.eval import extract_f0_and_energy_50hz
from neuroflow.vocoder import (
    MIMI_NEURAL_STRIDE,
    SAMPLES_PER_50HZ_FRAME,
    MimiCodecLatentSpace,
    OrthogonalSubspaceCodecScaler,
    VocosMelSpace,
)

Float32Array = npt.NDArray[np.float32]
Int64Array = npt.NDArray[np.int64]

B2T_NUM_CLASSES: int = 41  # 0 = BLANK/SIL_PAD, 1..39 = ARPAbet, 40 = WORD_SIL
B2T_BLANK_ID: int = 0
B2T_WORD_SIL_ID: int = 40


# ---------------------------------------------------------------------------
# Track 1: Dutch iBIDS Real Human Voice + Intracranial sEEG
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DutchAlignedSplit:
    """Frame-locked neural (`50 Hz`), Mel (`50 Hz`), Mimi (`12.5 Hz`), and prosody arrays."""

    neural_50hz: Float32Array  # (T_50, D_neu), normalized by train scaler
    mel_norm_50hz: Float32Array  # (T_50, 100), normalized by train scaler
    mimi_proj_12_5hz: (
        Float32Array  # (T_12.5, D_mimi), whitened by train projector (T_50 == 4 * T_12.5)
    )
    prosody_50hz: Float32Array  # (T_50, 3): [log_f0, norm_log_energy, vad]
    audio_24k: Float32Array  # (T_50 * 480,) ground-truth real human waveform


@dataclass(frozen=True, slots=True)
class DutchAlignedSubjectStore:
    """Complete zero-leakage chronological store for a Dutch sEEG subject."""

    subject_id: str
    sex: str
    neural_dim: int
    mimi_dim: int
    neural_scaler: TrainSplitScaler
    mel_scaler: TrainSplitScaler
    mimi_projector: OrthogonalSubspaceCodecScaler
    train: DutchAlignedSplit
    val: DutchAlignedSplit
    test: DutchAlignedSplit
    spoken_test_words: tuple[str, ...]


def _read_dutch_channels(channels_tsv: Path, fallback_count: int) -> tuple[str, ...]:
    if not channels_tsv.exists():
        return tuple(f"CH{i + 1}" for i in range(fallback_count))
    names: list[str] = []
    with channels_tsv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            nm = row.get("name", "").strip()
            ch_type = row.get("type", "SEEG").strip().upper()
            if nm and ch_type in ("SEEG", "ECOG", "IEEG"):
                names.append(nm)
    if len(names) != fallback_count:
        with channels_tsv.open("r", encoding="utf-8") as f:
            reader2 = csv.DictReader(f, delimiter="\t")
            all_nms = [r.get("name", "").strip() for r in reader2 if r.get("name")]
        return tuple(all_nms[:fallback_count])
    return tuple(names)


def _read_dutch_test_words(events_tsv: Path, test_start_sec: float) -> tuple[str, ...]:
    if not events_tsv.exists():
        return ()
    words: list[str] = []
    with events_tsv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if row.get("trial_type", "").strip().lower() == "word":
                w = row.get("value", "").strip()
                onset = float(row.get("onset", "0.0"))
                if w and w != "+" and onset >= test_start_sec:
                    words.append(w)
    return tuple(words)


def build_or_load_dutch_aligned_store(
    paths: StoragePaths | None = None,
    subject_id: str = "sub-03",
    mimi_proj_dim: int = 64,
    mimi_num_quantizers: int = 16,
    force_rebuild: bool = False,
) -> DutchAlignedSubjectStore:
    """Build or load cached zero-leakage Dutch sEEG dual-space dataset."""
    resolved = (paths or StoragePaths.resolve()).ensure_dirs()
    cache_path = resolved.processed_dir / f"dutch_{subject_id}_dual_space_d{mimi_proj_dim}.npz"

    if cache_path.exists() and not force_rebuild:
        z = np.load(cache_path, allow_pickle=False)
        neural_scaler = TrainSplitScaler(mean=z["neu_mean"], std=z["neu_std"])
        mel_scaler = TrainSplitScaler(mean=z["mel_mean"], std=z["mel_std"])
        mimi_proj = OrthogonalSubspaceCodecScaler(
            mean_512=z["mimi_mean"],
            basis_dk=z["mimi_basis"],
            comp_std=z["mimi_std"],
            explained_variance_ratio=float(z["mimi_evr"][0]),
        )
        words_raw = str(z["test_words_joined"][0])
        test_words = tuple(w for w in words_raw.split("|") if w)
        return DutchAlignedSubjectStore(
            subject_id=subject_id,
            sex=str(z["sex"][0]),
            neural_dim=int(z["tr_neu"].shape[1]),
            mimi_dim=int(z["tr_mimi"].shape[1]),
            neural_scaler=neural_scaler,
            mel_scaler=mel_scaler,
            mimi_projector=mimi_proj,
            train=DutchAlignedSplit(
                neural_50hz=z["tr_neu"],
                mel_norm_50hz=z["tr_mel"],
                mimi_proj_12_5hz=z["tr_mimi"],
                prosody_50hz=z["tr_pro"],
                audio_24k=z["tr_wav"],
            ),
            val=DutchAlignedSplit(
                neural_50hz=z["va_neu"],
                mel_norm_50hz=z["va_mel"],
                mimi_proj_12_5hz=z["va_mimi"],
                prosody_50hz=z["va_pro"],
                audio_24k=z["va_wav"],
            ),
            test=DutchAlignedSplit(
                neural_50hz=z["te_neu"],
                mel_norm_50hz=z["te_mel"],
                mimi_proj_12_5hz=z["te_mimi"],
                prosody_50hz=z["te_pro"],
                audio_24k=z["te_wav"],
            ),
            spoken_test_words=test_words,
        )

    dutch_root = resolved.resolve_dutch_ibids_raw_dir()
    ieeg_dir = dutch_root / subject_id / "ieeg"
    nwb_path = ieeg_dir / f"{subject_id}_task-wordProduction_ieeg.nwb"
    if not nwb_path.exists():
        raise FileNotFoundError(f"Missing Dutch NWB file: {nwb_path}")

    with h5py.File(nwb_path, "r") as hf:
        ieeg_grp = hf["acquisition/iEEG"]
        audio_grp = hf["acquisition/Audio"]
        ieeg_raw = np.asarray(ieeg_grp["data"][:], dtype=np.float32)
        audio_raw = np.asarray(audio_grp["data"][:], dtype=np.float32).reshape(-1)
        ieeg_sr = (
            int(round(float(ieeg_grp["starting_time"].attrs.get("rate", 1024.0))))
            if "starting_time" in ieeg_grp
            else 1024
        )
        audio_sr = (
            int(round(float(audio_grp["starting_time"].attrs.get("rate", 48000.0))))
            if "starting_time" in audio_grp
            else 48000
        )

    ieeg_raw = np.nan_to_num(ieeg_raw, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(audio_raw))) if audio_raw.size else 0.0
    if peak > 1e-8:
        audio_raw = (audio_raw / peak).astype(np.float32)

    ch_names = _read_dutch_channels(
        ieeg_dir / f"{subject_id}_task-wordProduction_channels.tsv",
        fallback_count=int(ieeg_raw.shape[1]),
    )
    sex = "F"
    participants_tsv = dutch_root / "participants.tsv"
    if participants_tsv.exists():
        with participants_tsv.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if r.get("participant_id", "").strip() == subject_id:
                    sex = r.get("sex", "M").strip()

    dsp = CausalIEEGExtractor(
        ch_names, CausalIEEGConfig(srate_hz=float(ieeg_sr), target_fps_hz=50.0)
    )
    neu_unscaled = dsp.process_chunk(ieeg_raw)

    wav_t = torch.as_tensor(audio_raw, dtype=torch.float32).unsqueeze(0)
    wav_24k = torchaudio.functional.resample(wav_t, orig_freq=audio_sr, new_freq=24000)[0].numpy()

    # Lock total length to an exact multiple of 4 neural frames (80 ms = 1,920 samples @ 24 kHz)
    max_mimi_frames = min(
        neu_unscaled.shape[0] // MIMI_NEURAL_STRIDE,
        len(wav_24k) // (MIMI_NEURAL_STRIDE * SAMPLES_PER_50HZ_FRAME),
    )
    total_50 = max_mimi_frames * MIMI_NEURAL_STRIDE
    neu_unscaled = neu_unscaled[:total_50]
    wav_24k = wav_24k[: total_50 * SAMPLES_PER_50HZ_FRAME].astype(np.float32)

    # Dead-zone chronological split on 4-frame (80 ms) boundaries: 70% / 2s / 15% / 2s / rest
    dead_mimi = 25  # 25 * 80 ms = 2.0 s = 100 frames @ 50 Hz
    tr_end_m = int(max_mimi_frames * 0.70)
    va_start_m = tr_end_m + dead_mimi
    va_end_m = va_start_m + int(max_mimi_frames * 0.15)
    te_start_m = va_end_m + dead_mimi

    space_a = VocosMelSpace(paths=resolved, device="cpu")
    space_b = MimiCodecLatentSpace(paths=resolved, device="cpu", num_quantizers=mimi_num_quantizers)

    mel_raw = space_a.encode_waveform_50hz(wav_24k, target_50hz_frames=total_50, normalize=False)
    mimi_raw_512 = space_b.encode_waveform_12_5hz(
        wav_24k, target_12_5hz_frames=max_mimi_frames, project=False
    )
    log_f0, log_energy, vad = extract_f0_and_energy_50hz(wav_24k, target_frames=total_50)

    # Fit all scalers & projectors STRICTLY on train split
    tr_end_50 = tr_end_m * MIMI_NEURAL_STRIDE
    neu_scaler = TrainSplitScaler.fit(neu_unscaled[:tr_end_50])
    mel_scaler = TrainSplitScaler.fit(mel_raw[:tr_end_50])
    mimi_proj = OrthogonalSubspaceCodecScaler.fit(mimi_raw_512[:tr_end_m], proj_dim=mimi_proj_dim)
    en_mu = float(np.mean(log_energy[:tr_end_50]))
    en_sd = max(float(np.std(log_energy[:tr_end_50])), 1e-5)
    norm_energy = np.clip((log_energy - en_mu) / en_sd, -5.0, 5.0).astype(np.float32)
    prosody_all = np.stack([log_f0, norm_energy, vad], axis=1).astype(np.float32)

    neu_norm = neu_scaler.transform(neu_unscaled)
    mel_norm = mel_scaler.transform(mel_raw)
    mimi_proj_all = mimi_proj.encode(mimi_raw_512)

    def _slice_split(m0: int, m1: int) -> DutchAlignedSplit:
        f0, f1 = m0 * MIMI_NEURAL_STRIDE, m1 * MIMI_NEURAL_STRIDE
        s0, s1 = f0 * SAMPLES_PER_50HZ_FRAME, f1 * SAMPLES_PER_50HZ_FRAME
        return DutchAlignedSplit(
            neural_50hz=neu_norm[f0:f1].copy(),
            mel_norm_50hz=mel_norm[f0:f1].copy(),
            mimi_proj_12_5hz=mimi_proj_all[m0:m1].copy(),
            prosody_50hz=prosody_all[f0:f1].copy(),
            audio_24k=wav_24k[s0:s1].copy(),
        )

    tr_split = _slice_split(0, tr_end_m)
    va_split = _slice_split(va_start_m, va_end_m)
    te_split = _slice_split(te_start_m, max_mimi_frames)
    test_words = _read_dutch_test_words(
        ieeg_dir / f"{subject_id}_task-wordProduction_events.tsv",
        test_start_sec=te_start_m * 0.080,
    )

    np.savez_compressed(
        cache_path,
        sex=np.array([sex]),
        test_words_joined=np.array(["|".join(test_words)]),
        neu_mean=neu_scaler.mean,
        neu_std=neu_scaler.std,
        mel_mean=mel_scaler.mean,
        mel_std=mel_scaler.std,
        mimi_mean=mimi_proj.mean_512,
        mimi_basis=mimi_proj.basis_dk,
        mimi_std=mimi_proj.comp_std,
        mimi_evr=np.array([mimi_proj.explained_variance_ratio], dtype=np.float32),
        tr_neu=tr_split.neural_50hz,
        tr_mel=tr_split.mel_norm_50hz,
        tr_mimi=tr_split.mimi_proj_12_5hz,
        tr_pro=tr_split.prosody_50hz,
        tr_wav=tr_split.audio_24k,
        va_neu=va_split.neural_50hz,
        va_mel=va_split.mel_norm_50hz,
        va_mimi=va_split.mimi_proj_12_5hz,
        va_pro=va_split.prosody_50hz,
        va_wav=va_split.audio_24k,
        te_neu=te_split.neural_50hz,
        te_mel=te_split.mel_norm_50hz,
        te_mimi=te_split.mimi_proj_12_5hz,
        te_pro=te_split.prosody_50hz,
        te_wav=te_split.audio_24k,
    )

    return DutchAlignedSubjectStore(
        subject_id=subject_id,
        sex=sex,
        neural_dim=int(tr_split.neural_50hz.shape[1]),
        mimi_dim=mimi_proj_dim,
        neural_scaler=neu_scaler,
        mel_scaler=mel_scaler,
        mimi_projector=mimi_proj,
        train=tr_split,
        val=va_split,
        test=te_split,
        spoken_test_words=test_words,
    )


# ---------------------------------------------------------------------------
# Track 2: Brain-to-Text '25 (`T15` 256-ch Area 6v Spikes -> Aligned Dual-Space)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _RawB2TTrial:
    session_name: str
    day_idx: int
    block_num: int
    trial_num: int
    input_features: Float32Array  # (T, 512)
    target_ids: Int64Array  # (L,) in 1..40
    sentence_text: str


@dataclass(frozen=True, slots=True)
class AlignedSentenceTrial:
    """Single `T15` sentence trial aligned across neural `50 Hz`, Space A Mel, and Space B Mimi."""

    session_name: str
    day_idx: int
    sentence_text: str
    target_ids: Int64Array  # sequence-level target phoneme IDs (1..40)
    neural_50hz: Float32Array  # (T_50, 512), causal smoothed & day-normalized
    frame_phonemes_50hz: Int64Array  # (T_50,), values in 0..40 (0=SIL/PAD)
    prosody_50hz: Float32Array  # (T_50, 3): [log_f0, norm_energy, vad]
    mel_norm_50hz: Float32Array  # (T_50, 100), normalized by train mel_scaler
    mimi_proj_12_5hz: Float32Array  # (T_12.5, D_mimi), T_50 == 4 * T_12.5


@dataclass(frozen=True, slots=True)
class B2T25AlignedStore:
    """Zero-leakage aligned dual-space sentence store for `T15` intracortical recordings."""

    session_names: tuple[str, ...]
    mel_scaler: TrainSplitScaler
    mimi_projector: OrthogonalSubspaceCodecScaler
    day_scalers: tuple[TrainSplitScaler, ...]
    train_trials: list[AlignedSentenceTrial]
    val_trials: list[AlignedSentenceTrial]
    test_trials: list[AlignedSentenceTrial]


def _decode_hdf5_str(arr: npt.NDArray[np.generic] | bytes | str | None) -> str:
    if arr is None:
        return ""
    if isinstance(arr, str):
        return arr.strip()
    if isinstance(arr, bytes):
        return arr.decode("utf-8", errors="ignore").strip()
    flat = np.asarray(arr).reshape(-1)
    chars: list[str] = []
    for v in flat:
        code = int(v)
        if code == 0:
            break
        chars.append(chr(code))
    return "".join(chars).strip()


def _read_raw_b2t_hdf5(h5_path: Path, session_name: str, day_idx: int) -> list[_RawB2TTrial]:
    trials: list[_RawB2TTrial] = []
    with h5py.File(h5_path, "r") as hf:
        for key in sorted(hf.keys()):
            grp = hf[key]
            feats_raw = np.asarray(grp["input_features"][:], dtype=np.float32)
            n_steps = int(grp.attrs.get("n_time_steps", feats_raw.shape[0]))
            feats = np.nan_to_num(feats_raw[:n_steps], nan=0.0, posinf=0.0, neginf=0.0)
            if "seq_class_ids" not in grp:
                continue
            seq_raw = np.asarray(grp["seq_class_ids"][:], dtype=np.int64)
            seq_len = int(grp.attrs.get("seq_len", seq_raw.shape[0]))
            targets = seq_raw[:seq_len]
            targets = targets[targets > 0]
            if targets.size == 0 or feats.shape[0] < 16:
                continue
            text = ""
            if "transcription" in grp:
                text = _decode_hdf5_str(grp["transcription"][:])
            elif "sentence_label" in grp.attrs:
                text = _decode_hdf5_str(grp.attrs["sentence_label"])
            trials.append(
                _RawB2TTrial(
                    session_name=session_name,
                    day_idx=day_idx,
                    block_num=int(grp.attrs.get("block_num", 0)),
                    trial_num=int(grp.attrs.get("trial_num", 0)),
                    input_features=feats,
                    target_ids=targets,
                    sentence_text=text,
                )
            )
    trials.sort(key=lambda tr: (tr.block_num, tr.trial_num))
    return trials


class _TrainOnlyCausalCTCAligner(nn.Module):
    """Causal strided-patch TCN CTC aligner trained strictly on `train_trials` (MPS-friendly)."""

    def __init__(self, num_days: int, in_dim: int = 512, hidden: int = 256) -> None:
        super().__init__()
        self.patch_size = 14
        self.stride = 4
        self.day_weights = nn.Parameter(
            torch.eye(in_dim, dtype=torch.float32).unsqueeze(0).repeat(num_days, 1, 1)
        )
        self.day_bias = nn.Parameter(torch.zeros(num_days, 1, in_dim, dtype=torch.float32))
        self.patch_proj = nn.Sequential(
            nn.Linear(self.patch_size * in_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
        )
        self.convs = nn.ModuleList(
            [nn.Conv1d(hidden, hidden, kernel_size=3, dilation=d) for d in (1, 2, 4, 8)]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(4)])
        self.dilations = (1, 2, 4, 8)
        self.head = nn.Linear(hidden, B2T_NUM_CLASSES)

    def forward(self, x_btc: torch.Tensor, day_idx: torch.Tensor) -> torch.Tensor:
        w = self.day_weights[day_idx]
        b = self.day_bias[day_idx]
        x_day = F.softsign(torch.bmm(x_btc, w) + b)
        t_aligned = (x_day.shape[1] // self.stride) * self.stride
        n_p = t_aligned // self.stride
        pad_left = self.patch_size - self.stride
        padded = F.pad(x_day[:, :t_aligned, :], (0, 0, pad_left, 0))
        flat = torch.cat(
            [padded[:, k : k + self.stride * n_p : self.stride, :] for k in range(self.patch_size)],
            dim=-1,
        )
        h = self.patch_proj(flat).transpose(1, 2)  # (B, H, T//4)
        for conv, norm, dil in zip(self.convs, self.norms, self.dilations, strict=True):
            c_out = F.gelu(conv(F.pad(h, (2 * dil, 0))))
            h = norm((h + c_out).transpose(1, 2)).transpose(1, 2)
        return F.log_softmax(self.head(h.transpose(1, 2)), dim=-1)


def viterbi_forced_align_ctc(
    log_probs_nc: Float32Array,
    target_ids: Int64Array,
    upsample_factor: int = 2,
    total_frames_50hz: int | None = None,
) -> tuple[Int64Array, list[tuple[int, int]]]:
    """Monotonic CTC Viterbi forced alignment returning `(frame_phonemes_50hz, word_spans_50hz)`.

    Returns:
      - `frame_phonemes_50hz`: `(T_50,)` array in `0..40` (`0` = pre/post/blank silence).
      - `word_spans_50hz`: list of `(start_50, end_50)` intervals for words split by `40 (SIL)`.
    """
    n_steps = int(log_probs_nc.shape[0])
    targets = [int(t) for t in target_ids if int(t) > 0]
    t_50 = total_frames_50hz if total_frames_50hz is not None else n_steps * upsample_factor
    frame_phn = np.zeros((t_50,), dtype=np.int64)
    if n_steps == 0 or not targets:
        return frame_phn, []

    ext_arr = np.array(
        [B2T_BLANK_ID] + [x for tid in targets for x in (tid, B2T_BLANK_ID)], dtype=np.int64
    )
    ext = ext_arr.tolist()
    n_ext = len(ext)
    can_skip = np.zeros((n_ext,), dtype=bool)
    if n_ext >= 3:
        can_skip[2:] = (ext_arr[2:] != B2T_BLANK_ID) & (ext_arr[2:] != ext_arr[:-2])

    neg_inf = -1e18
    dp = np.full((n_steps, n_ext), neg_inf, dtype=np.float64)
    bp = np.zeros((n_steps, n_ext), dtype=np.int32)
    s_indices = np.arange(n_ext, dtype=np.int32)
    lp_ext = log_probs_nc[:, ext_arr].astype(np.float64)  # (n_steps, n_ext)

    dp[0, 0] = lp_ext[0, 0]
    if n_ext > 1:
        dp[0, 1] = lp_ext[0, 1]
        bp[0, 1] = 1

    for t in range(1, n_steps):
        prev = dp[t - 1].copy()
        best_idx = s_indices.copy()

        cand1 = np.empty_like(prev)
        cand1[0] = neg_inf
        cand1[1:] = dp[t - 1, :-1]
        m1 = cand1 > prev
        prev = np.where(m1, cand1, prev)
        best_idx = np.where(m1, s_indices - 1, best_idx)

        if n_ext >= 3:
            cand2 = np.full_like(prev, neg_inf)
            cand2[2:] = np.where(can_skip[2:], dp[t - 1, :-2], neg_inf)
            m2 = cand2 > prev
            prev = np.where(m2, cand2, prev)
            best_idx = np.where(m2, s_indices - 2, best_idx)

        valid = prev > neg_inf * 0.5
        dp[t] = np.where(valid, prev + lp_ext[t], neg_inf)
        bp[t] = np.where(valid, best_idx, 0)

    end_s = n_ext - 1
    if n_ext >= 2 and dp[n_steps - 1, n_ext - 2] > dp[n_steps - 1, n_ext - 1]:
        end_s = n_ext - 2

    state_path = [0] * n_steps
    cur_s = end_s
    for t in range(n_steps - 1, -1, -1):
        state_path[t] = cur_s
        cur_s = int(bp[t, cur_s])

    # Expand state_path back to 50 Hz frames
    for t_step, st in enumerate(state_path):
        tok = ext[st]
        f0 = t_step * upsample_factor
        f1 = min(t_50, (t_step + 1) * upsample_factor)
        frame_phn[f0:f1] = tok

    # Group non-SIL target tokens into word intervals `[w_start_50, w_end_50)`
    word_spans: list[tuple[int, int]] = []
    cur_word_frames: list[int] = []
    for k, tid in enumerate(targets):
        if tid == B2T_WORD_SIL_ID:
            if cur_word_frames:
                w0 = cur_word_frames[0] * upsample_factor
                w1 = min(t_50, (cur_word_frames[-1] + 1) * upsample_factor)
                word_spans.append((w0, max(w0 + 3, w1)))
                cur_word_frames = []
        else:
            s_target = 2 * k + 1
            frames_k = [t for t, st in enumerate(state_path) if st == s_target]
            cur_word_frames.extend(frames_k)

    if cur_word_frames:
        w0 = cur_word_frames[0] * upsample_factor
        w1 = min(t_50, (cur_word_frames[-1] + 1) * upsample_factor)
        word_spans.append((w0, max(w0 + 3, w1)))

    return frame_phn, word_spans


def _trim_silence_24k(wav_24k: Float32Array, thr_ratio: float = 0.03) -> Float32Array:
    peak = float(np.max(np.abs(wav_24k))) if wav_24k.size else 0.0
    if peak < 1e-5:
        return wav_24k
    idx = np.flatnonzero(np.abs(wav_24k) >= peak * thr_ratio)
    if idx.size == 0:
        return wav_24k
    margin = int(0.015 * 24000)
    s0 = max(0, int(idx[0]) - margin)
    s1 = min(len(wav_24k), int(idx[-1]) + margin)
    return wav_24k[s0:s1]


def _pitch_preserving_stretch_24k(wav_24k: Float32Array, target_samples: int) -> Float32Array:
    """Stretch or compress `wav_24k` toward `target_samples` via STFT phase vocoder (no chop)."""
    src_len = len(wav_24k)
    if src_len < 512 or target_samples < 512:
        return np.zeros((max(1, target_samples),), dtype=np.float32)

    raw_rate = float(src_len) / float(target_samples)
    rate = min(max(raw_rate, 0.68), 1.35)

    n_fft = 512
    hop = 128
    win = torch.hann_window(n_fft)
    w_t = torch.as_tensor(wav_24k, dtype=torch.float32)
    spec = torch.stft(
        w_t, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True
    )
    phase_adv = torch.linspace(0.0, torch.pi * hop, spec.shape[0], dtype=torch.float32)[..., None]
    stretched_spec = torchaudio.functional.phase_vocoder(
        spec.unsqueeze(0), rate=rate, phase_advance=phase_adv
    )[0]
    out_wav = torch.istft(stretched_spec, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win)
    arr: Float32Array = out_wav.numpy().astype(np.float32)

    fade = min(int(0.010 * 24000), len(arr) // 4)
    if fade > 4:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float32))
        arr[:fade] *= ramp
        arr[-fade:] *= ramp[::-1]

    return arr


def _synth_full_sentence_24k(
    sentence_text: str,
    sent_wav_cache: dict[str, Float32Array],
    voice: piper.PiperVoice,
) -> Float32Array:
    key = sentence_text.strip()
    if not key:
        return np.zeros((2400,), dtype=np.float32)
    if key in sent_wav_cache:
        return sent_wav_cache[key]
    chunks: list[bytes] = []
    sr = 16000
    for ch in voice.synthesize(key):
        sr = ch.sample_rate
        chunks.append(ch.audio_int16_bytes)
    if not chunks:
        arr_24 = np.zeros((2400,), dtype=np.float32)
    else:
        pcm = np.frombuffer(b"".join(chunks), dtype=np.int16).astype(np.float32) / 32768.0
        wt = torch.as_tensor(pcm, dtype=torch.float32).unsqueeze(0)
        arr_24 = torchaudio.functional.resample(wt, orig_freq=sr, new_freq=24000)[0].numpy()
        arr_24 = _trim_silence_24k(arr_24.astype(np.float32))
    sent_wav_cache[key] = arr_24
    return arr_24


def _assemble_neural_aligned_waveform_24k(
    sentence_text: str,
    word_spans_50hz: Sequence[tuple[int, int]],
    total_50hz_frames: int,
    sent_wav_cache: dict[str, Float32Array],
    voice: piper.PiperVoice,
) -> Float32Array:
    """Group words into neural breath-phrases (`gap <= 560 ms`) & place causally (`+80 ms`)."""
    total_samples = total_50hz_frames * SAMPLES_PER_50HZ_FRAME
    canvas = np.zeros((total_samples,), dtype=np.float32)
    words = [w.strip() for w in sentence_text.split() if w.strip()]
    if not words or total_samples < 960:
        return canvas

    if len(word_spans_50hz) == len(words):
        spans = list(word_spans_50hz)
    else:
        s_start_f = int(0.10 * total_50hz_frames)
        s_end_f = max(s_start_f + len(words) * 6, int(0.86 * total_50hz_frames))
        step = max(4, (s_end_f - s_start_f) // len(words))
        spans = [
            (s_start_f + i * step, min(total_50hz_frames, s_start_f + (i + 1) * step - 2))
            for i in range(len(words))
        ]

    # Merge consecutive words separated by <= 28 frames (560 ms) into coarticulated breath phrases
    phrases: list[tuple[str, int, int]] = []
    cur_words = [words[0]]
    cur_f0, cur_f1 = spans[0]
    for w_str, (f0, f1) in zip(words[1:], spans[1:], strict=False):
        if f0 - cur_f1 <= 28:
            cur_words.append(w_str)
            cur_f1 = max(cur_f1, f1)
        else:
            phrases.append((" ".join(cur_words), cur_f0, cur_f1))
            cur_words = [w_str]
            cur_f0, cur_f1 = f0, f1
    phrases.append((" ".join(cur_words), cur_f0, cur_f1))

    cursor_min = 0
    for p_text, p_f0, p_f1 in phrases:
        p_query = p_text if p_text[-1] in ".!?" else f"{p_text}."
        raw_p = _synth_full_sentence_24k(p_query, sent_wav_cache, voice)
        if raw_p.size < 256:
            continue
        s0 = max(cursor_min, (p_f0 + MIMI_NEURAL_STRIDE) * SAMPLES_PER_50HZ_FRAME)
        span_samp = max(int(len(raw_p) * 0.85), (p_f1 + 6 - p_f0) * SAMPLES_PER_50HZ_FRAME)
        placed = _pitch_preserving_stretch_24k(raw_p, target_samples=span_samp)
        if s0 + len(placed) > total_samples:
            s0 = max(cursor_min, total_samples - len(placed))
        end_idx = min(total_samples, s0 + len(placed))
        if end_idx > s0:
            canvas[s0:end_idx] += placed[: end_idx - s0]
            cursor_min = end_idx + int(0.020 * 24000)

    peak = float(np.max(np.abs(canvas)))
    if peak > 1e-6:
        canvas = (0.90 * canvas / peak).astype(np.float32)
    return canvas


def build_or_load_b2t25_aligned_store(
    paths: StoragePaths | None = None,
    max_sessions: int | None = None,
    aligner_steps: int = 450,
    mimi_proj_dim: int = 64,
    mimi_num_quantizers: int = 16,
    device: str | torch.device = "cpu",
    force_rebuild: bool = False,
) -> B2T25AlignedStore:
    """Build or load cached zero-leakage `T15` dual-space aligned sentence dataset."""
    resolved = (paths or StoragePaths.resolve()).ensure_dirs()
    sess_tag = f"s{max_sessions}" if max_sessions is not None else "all"
    cache_dir = resolved.processed_dir / f"b2t25_dual_space_v3_{sess_tag}_d{mimi_proj_dim}"
    meta_npz = cache_dir / "scalers_and_meta.npz"
    trials_pt = cache_dir / "aligned_trials.pt"

    if meta_npz.exists() and trials_pt.exists() and not force_rebuild:
        m = np.load(meta_npz, allow_pickle=False)
        saved = torch.load(trials_pt, map_location="cpu", weights_only=False)
        mel_scaler = TrainSplitScaler(mean=m["mel_mean"], std=m["mel_std"])
        mimi_proj = OrthogonalSubspaceCodecScaler(
            mean_512=m["mimi_mean"],
            basis_dk=m["mimi_basis"],
            comp_std=m["mimi_std"],
            explained_variance_ratio=float(m["mimi_evr"][0]),
        )
        day_means = m["day_means"]
        day_stds = m["day_stds"]
        day_scalers = tuple(
            TrainSplitScaler(mean=day_means[d], std=day_stds[d]) for d in range(day_means.shape[0])
        )

        def _unpack_list(raw_list: list[dict[str, object]]) -> list[AlignedSentenceTrial]:
            out: list[AlignedSentenceTrial] = []
            for item in raw_list:
                out.append(
                    AlignedSentenceTrial(
                        session_name=str(item["session_name"]),
                        day_idx=int(str(item["day_idx"])),
                        sentence_text=str(item["sentence_text"]),
                        target_ids=np.asarray(item["target_ids"], dtype=np.int64),
                        neural_50hz=np.asarray(item["neural_50hz"], dtype=np.float32),
                        frame_phonemes_50hz=np.asarray(item["frame_phonemes_50hz"], dtype=np.int64),
                        prosody_50hz=np.asarray(item["prosody_50hz"], dtype=np.float32),
                        mel_norm_50hz=np.asarray(item["mel_norm_50hz"], dtype=np.float32),
                        mimi_proj_12_5hz=np.asarray(item["mimi_proj_12_5hz"], dtype=np.float32),
                    )
                )
            return out

        return B2T25AlignedStore(
            session_names=tuple(str(s) for s in m["session_names"].tolist()),
            mel_scaler=mel_scaler,
            mimi_projector=mimi_proj,
            day_scalers=day_scalers,
            train_trials=_unpack_list(saved["train"]),
            val_trials=_unpack_list(saved["val"]),
            test_trials=_unpack_list(saved["test"]),
        )

    b2t_root = resolved.resolve_b2t25_raw_dir()
    discovered = sorted(
        p.name
        for p in b2t_root.iterdir()
        if p.is_dir() and (p / "data_train.hdf5").exists() and (p / "data_val.hdf5").exists()
    )
    if max_sessions is not None:
        discovered = discovered[:max_sessions]
    if not discovered:
        raise FileNotFoundError(f"No Brain-to-Text '25 sessions found in {b2t_root}")

    raw_train: list[_RawB2TTrial] = []
    raw_val: list[_RawB2TTrial] = []
    raw_test: list[_RawB2TTrial] = []
    day_scalers_list: list[TrainSplitScaler] = []

    for day_idx, sess in enumerate(discovered):
        s_dir = b2t_root / sess
        tr_day = _read_raw_b2t_hdf5(s_dir / "data_train.hdf5", sess, day_idx)
        ev_day = _read_raw_b2t_hdf5(s_dir / "data_val.hdf5", sess, day_idx)
        split_pt = max(1, len(ev_day) // 2)
        va_day = ev_day[:split_pt]
        te_day = ev_day[split_pt:]

        # Causal smoothing + Day-Specific Train-Only Z-score scaler (ZERO val/test leakage!)
        tr_sm = [smooth_spikes_causal(t.input_features) for t in tr_day]
        d_scaler = TrainSplitScaler.fit(np.concatenate(tr_sm, axis=0))
        day_scalers_list.append(d_scaler)

        def _norm_trials(
            items: list[_RawB2TTrial], scaler: TrainSplitScaler = d_scaler
        ) -> list[_RawB2TTrial]:
            normed: list[_RawB2TTrial] = []
            for it in items:
                sm = smooth_spikes_causal(it.input_features)
                # Trim to exact multiple of 4 frames (80 ms) for 4:1 Mimi alignment
                t4 = (sm.shape[0] // MIMI_NEURAL_STRIDE) * MIMI_NEURAL_STRIDE
                if t4 < 16:
                    continue
                normed.append(
                    _RawB2TTrial(
                        session_name=it.session_name,
                        day_idx=it.day_idx,
                        block_num=it.block_num,
                        trial_num=it.trial_num,
                        input_features=scaler.transform(sm[:t4]),
                        target_ids=it.target_ids,
                        sentence_text=it.sentence_text,
                    )
                )
            return normed

        raw_train.extend(_norm_trials(tr_day))
        raw_val.extend(_norm_trials(va_day))
        raw_test.extend(_norm_trials(te_day))

    # 1. Train causal CTC forced aligner STRICTLY on `raw_train`
    dev = torch.device(device)
    torch.manual_seed(42)
    aligner = _TrainOnlyCausalCTCAligner(num_days=len(discovered)).to(dev)
    day_p = [aligner.day_weights, aligner.day_bias]
    day_ids = {id(p) for p in day_p}
    core_p = [p for p in aligner.parameters() if id(p) not in day_ids]
    opt = torch.optim.AdamW(
        [{"params": core_p, "weight_decay": 1e-3}, {"params": day_p, "weight_decay": 0.0}],
        lr=3.0e-3,
        eps=1e-3,
    )
    ctc_loss_fn = nn.CTCLoss(blank=B2T_BLANK_ID, zero_infinity=True)
    rng = np.random.default_rng(42)

    print(
        f"[F0.5 B2T25] Training zero-leakage causal CTC aligner on {len(raw_train)} train trials "
        f"({aligner_steps} steps on {dev})...",
        flush=True,
    )
    aligner.train()
    bsz = min(32, len(raw_train))
    for _ in range(1, aligner_steps + 1):
        idx = rng.choice(len(raw_train), size=bsz, replace=False)
        batch = [raw_train[int(i)] for i in idx]
        rmax = max(int(b.input_features.shape[0]) for b in batch)
        b_len = 768 if rmax <= 768 else (1152 if rmax <= 1152 else 1728)
        xs_cpu = torch.zeros((bsz, b_len, 512), dtype=torch.float32)
        for bi, b in enumerate(batch):
            tl = min(int(b.input_features.shape[0]), b_len)
            xs_cpu[bi, :tl] = torch.from_numpy(b.input_features[:tl])
        xs = xs_cpu.to(dev)
        xs = xs + 0.70 * torch.randn_like(xs)
        in_lens = torch.tensor(
            [min(int(b.input_features.shape[0]), b_len) // MIMI_NEURAL_STRIDE for b in batch],
            dtype=torch.long,
        )
        days = torch.tensor([b.day_idx for b in batch], dtype=torch.long, device=dev)
        y_cat = torch.as_tensor(np.concatenate([b.target_ids for b in batch]), dtype=torch.long)
        y_lens = torch.tensor([len(b.target_ids) for b in batch], dtype=torch.long)

        log_p = aligner(xs, days)  # (B, T//4, 41)
        loss = ctc_loss_fn(log_p.transpose(0, 1).cpu(), y_cat, in_lens, y_lens)
        opt.zero_grad()
        torch.autograd.backward(loss)
        nn.utils.clip_grad_norm_(aligner.parameters(), 5.0)
        opt.step()

    aligner.eval()

    # 2. Extract neural-synchronized audio, Space A Mel, and Space B Mimi across splits
    piper_path = resolved.resolve_piper_dir() / "en_US-lessac-low.onnx"
    voice = piper.PiperVoice.load(str(piper_path))
    sent_wav_cache: dict[str, Float32Array] = {}
    space_a = VocosMelSpace(paths=resolved, device="cpu")
    space_b = MimiCodecLatentSpace(paths=resolved, device="cpu", num_quantizers=mimi_num_quantizers)

    @torch.inference_mode()
    def _extract_raw_acoustic_split(
        split_name: str, items: list[_RawB2TTrial], encode_batch_size: int = 8
    ) -> list[dict[str, object]]:
        print(f"[F0.5 B2T25] Aligning & encoding {len(items)} `{split_name}` trials...", flush=True)
        staged: list[
            tuple[
                int,
                _RawB2TTrial,
                Float32Array,
                Int64Array,
                Float32Array,
                Float32Array,
                Float32Array,
                Float32Array,
            ]
        ] = []
        for orig_idx, tr in enumerate(items):
            t_50 = tr.input_features.shape[0]
            xt = torch.as_tensor(tr.input_features, dtype=torch.float32, device=dev).unsqueeze(0)
            dt = torch.tensor([tr.day_idx], dtype=torch.long, device=dev)
            lp = aligner(xt, dt)[0].cpu().numpy().astype(np.float32)

            frame_phn, word_spans = viterbi_forced_align_ctc(
                lp, tr.target_ids, upsample_factor=MIMI_NEURAL_STRIDE, total_frames_50hz=t_50
            )
            neu_use = tr.input_features
            wav_24k = _assemble_neural_aligned_waveform_24k(
                tr.sentence_text, word_spans, t_50, sent_wav_cache, voice
            )
            lf0, lenrg, vad = extract_f0_and_energy_50hz(wav_24k, target_frames=t_50)
            staged.append((orig_idx, tr, neu_use, frame_phn, wav_24k, lf0, lenrg, vad))

        # Sort by sequence length to eliminate outlier padding waste during batch codec encoding
        staged.sort(key=lambda item: item[2].shape[0])
        out_indexed: list[tuple[int, dict[str, object]]] = []
        mimi_cpu = space_b.mimi

        for b0 in range(0, len(staged), encode_batch_size):
            chunk = staged[b0 : b0 + encode_batch_size]
            max_t50 = max(c[2].shape[0] for c in chunk)
            max_samp = max_t50 * SAMPLES_PER_50HZ_FRAME

            wav_batch = np.zeros((len(chunk), max_samp), dtype=np.float32)
            for i, c in enumerate(chunk):
                w24 = c[4]
                L = min(len(w24), max_samp)
                wav_batch[i, :L] = w24[:L]

            w_t = torch.as_tensor(wav_batch, dtype=torch.float32, device="cpu")
            v_feats = space_a.vocos.feature_extractor(w_t)
            v_50 = (
                F.interpolate(v_feats, size=max_t50, mode="linear", align_corners=False)
                .transpose(1, 2)
                .cpu()
                .numpy()
                .astype(np.float32)
            )

            enc_m = mimi_cpu.encode(w_t.unsqueeze(1), num_quantizers=mimi_num_quantizers)
            zq_bcl = mimi_cpu.quantizer.decode(enc_m.audio_codes)
            zq_blc = zq_bcl.transpose(1, 2).cpu().numpy().astype(np.float32)

            for i, (orig_idx, tr, neu_use, frame_phn, _, lf0, lenrg, vad) in enumerate(chunk):
                t_50 = neu_use.shape[0]
                t_mimi = t_50 // MIMI_NEURAL_STRIDE
                zq_i = zq_blc[i, :t_mimi]
                if zq_i.shape[0] < t_mimi:
                    zq_i = np.pad(zq_i, ((0, t_mimi - zq_i.shape[0]), (0, 0)))
                out_indexed.append(
                    (
                        orig_idx,
                        {
                            "session_name": tr.session_name,
                            "day_idx": tr.day_idx,
                            "sentence_text": tr.sentence_text,
                            "target_ids": tr.target_ids,
                            "neural_50hz": neu_use,
                            "frame_phonemes_50hz": frame_phn,
                            "mel_raw_50hz": v_50[i, :t_50].copy(),
                            "zq_raw_12_5hz": zq_i.copy(),
                            "lf0": lf0,
                            "lenrg": lenrg,
                            "vad": vad,
                        },
                    )
                )
            done = min(len(staged), b0 + encode_batch_size)
            if (b0 // encode_batch_size) % 25 == 0 or done == len(staged):
                print(f"    [{split_name}] encoded {done}/{len(staged)} trials", flush=True)

        out_indexed.sort(key=lambda pair: pair[0])
        return [pair[1] for pair in out_indexed]

    tr_raw = _extract_raw_acoustic_split("train", raw_train)
    va_raw = _extract_raw_acoustic_split("val", raw_val)
    te_raw = _extract_raw_acoustic_split("test", raw_test)

    # 3. Fit Mel scaler, Mimi orthogonal subspace projector, and energy scaler STRICTLY on `tr_raw`
    mel_scaler = TrainSplitScaler.fit(
        np.concatenate([np.asarray(d["mel_raw_50hz"], dtype=np.float32) for d in tr_raw], axis=0)
    )
    mimi_proj = OrthogonalSubspaceCodecScaler.fit(
        np.concatenate([np.asarray(d["zq_raw_12_5hz"], dtype=np.float32) for d in tr_raw], axis=0),
        proj_dim=mimi_proj_dim,
    )
    all_tr_en = np.concatenate([np.asarray(d["lenrg"], dtype=np.float32) for d in tr_raw], axis=0)
    en_mu = float(np.mean(all_tr_en))
    en_sd = max(float(np.std(all_tr_en)), 1e-5)

    def _finalize_split(
        raw_dicts: list[dict[str, object]],
    ) -> tuple[list[AlignedSentenceTrial], list[dict[str, object]]]:
        trials_out: list[AlignedSentenceTrial] = []
        serial_out: list[dict[str, object]] = []
        for d in raw_dicts:
            mel_n = mel_scaler.transform(np.asarray(d["mel_raw_50hz"], dtype=np.float32))
            mimi_p = mimi_proj.encode(np.asarray(d["zq_raw_12_5hz"], dtype=np.float32))
            en_n = np.clip((np.asarray(d["lenrg"], dtype=np.float32) - en_mu) / en_sd, -5.0, 5.0)
            pro = np.stack(
                [
                    np.asarray(d["lf0"], dtype=np.float32),
                    en_n.astype(np.float32),
                    np.asarray(d["vad"], dtype=np.float32),
                ],
                axis=1,
            )
            at = AlignedSentenceTrial(
                session_name=str(d["session_name"]),
                day_idx=int(str(d["day_idx"])),
                sentence_text=str(d["sentence_text"]),
                target_ids=np.asarray(d["target_ids"], dtype=np.int64),
                neural_50hz=np.asarray(d["neural_50hz"], dtype=np.float32),
                frame_phonemes_50hz=np.asarray(d["frame_phonemes_50hz"], dtype=np.int64),
                prosody_50hz=pro,
                mel_norm_50hz=mel_n,
                mimi_proj_12_5hz=mimi_p,
            )
            trials_out.append(at)
            serial_out.append(
                {
                    "session_name": at.session_name,
                    "day_idx": at.day_idx,
                    "sentence_text": at.sentence_text,
                    "target_ids": at.target_ids,
                    "neural_50hz": at.neural_50hz,
                    "frame_phonemes_50hz": at.frame_phonemes_50hz,
                    "prosody_50hz": at.prosody_50hz,
                    "mel_norm_50hz": at.mel_norm_50hz,
                    "mimi_proj_12_5hz": at.mimi_proj_12_5hz,
                }
            )
        return trials_out, serial_out

    tr_final, tr_ser = _finalize_split(tr_raw)
    va_final, va_ser = _finalize_split(va_raw)
    te_final, te_ser = _finalize_split(te_raw)

    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        meta_npz,
        session_names=np.array(discovered),
        mel_mean=mel_scaler.mean,
        mel_std=mel_scaler.std,
        mimi_mean=mimi_proj.mean_512,
        mimi_basis=mimi_proj.basis_dk,
        mimi_std=mimi_proj.comp_std,
        mimi_evr=np.array([mimi_proj.explained_variance_ratio], dtype=np.float32),
        day_means=np.stack([s.mean for s in day_scalers_list], axis=0),
        day_stds=np.stack([s.std for s in day_scalers_list], axis=0),
    )
    torch.save({"train": tr_ser, "val": va_ser, "test": te_ser}, trials_pt)

    return B2T25AlignedStore(
        session_names=tuple(discovered),
        mel_scaler=mel_scaler,
        mimi_projector=mimi_proj,
        day_scalers=tuple(day_scalers_list),
        train_trials=tr_final,
        val_trials=va_final,
        test_trials=te_final,
    )
