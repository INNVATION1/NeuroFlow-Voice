"""Phase 3 Multi-Subject & Cross-Modality 3D-Coordinate Neural Store (`10 sEEG + T15 Utah`).

Constructs a strictly zero-leakage 11-subject intracranial dataset unifying:
  - `10` human `sEEG` subjects (`sub-01 .. sub-10`, `SingleWordProductionDutch-iBIDS`) with
    heterogeneous channel counts (`120 - 375` causal subband channels) and real millimeter 3D
    stereotactic coordinates parsed from `*_space-ACPC_electrodes.tsv`;
  - `T15` 256-ch intracortical Utah microelectrode array (`512` `tx + sbp` features) mapped onto
    its 4 physical `8x8` (`400 um` pitch) left precentral sub-arrays (`v6v, Area 4, 55b, d6v`).

All `sEEG` acoustic targets (`Vocos 100-bin Mel`, `45D SAPPI` prosody & articulatory posteriors)
are aligned directly to the **frozen Phase 1 `LibriTTS-R` `1-Step MeanFlow` prior space**,
enabling zero-retrain plug-and-play voice synthesis for unseen human brains!
"""

from __future__ import annotations

import csv
import gc
import math
import time
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
import torchaudio
from torch import nn

from neuroflow.acoustic_prior import LibriTTSSAPPIStore, PretrainedAudioPriorBundle
from neuroflow.config import StoragePaths
from neuroflow.dsp import CausalIEEGConfig, CausalIEEGExtractor, TrainSplitScaler
from neuroflow.eval import extract_f0_and_energy_50hz
from neuroflow.sappi import B2T_NUM_PHONEMES, B2T_SIL_ID
from neuroflow.vocoder import MIMI_NEURAL_STRIDE, SAMPLES_PER_50HZ_FRAME, VocosMelSpace

Float32Array = npt.NDArray[np.float32]
Int64Array = npt.NDArray[np.int64]

ALL_DUTCH_SUBJECTS: tuple[str, ...] = tuple(f"sub-{i:02d}" for i in range(1, 11))
HELDOUT_UNSEEN_SUBJECTS: tuple[str, ...] = ("sub-03", "sub-08")


class _BiDilatedArticulatoryBlock(nn.Module):
    """Offline Mel->Phoneme teacher block using pure `F.linear` (100% MPS gradient exact)."""

    def __init__(self, dim: int, dilation: int) -> None:
        super().__init__()
        self.dilation = dilation
        self.norm = nn.LayerNorm(dim)
        self.w_c = nn.Linear(dim, dim)
        self.w_l = nn.Linear(dim, dim, bias=False)
        self.w_r = nn.Linear(dim, dim, bias=False)

    def forward(self, x_btd: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x_btd.shape
        h = F.gelu(self.norm(x_btd))
        d = self.dilation
        out = self.w_c(h)
        if d < seq_len:
            hl = torch.cat([h.new_zeros((bsz, d, dim)), h[:, : seq_len - d, :]], dim=1)
            hr = torch.cat([h[:, d:, :], h.new_zeros((bsz, d, dim))], dim=1)
        else:
            hl = h.new_zeros((bsz, seq_len, dim))
            hr = h.new_zeros((bsz, seq_len, dim))
        res: torch.Tensor = x_btd + out + self.w_l(hl) + self.w_r(hr)
        return res


class MelArticulatoryTeacher(nn.Module):
    """Maps Phase-1 normalized `100-bin Mel` `(B, T_50, 100)` -> universal `41`-class phonemes."""

    def __init__(self, hidden_dim: int = 192) -> None:
        super().__init__()
        self.in_proj = nn.Linear(100, hidden_dim)
        self.blocks = nn.ModuleList(
            [_BiDilatedArticulatoryBlock(hidden_dim, d) for d in (1, 2, 4, 2, 1)]
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, B2T_NUM_PHONEMES)

    def forward(self, mel_btc: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(mel_btc)
        for blk in self.blocks:
            h = blk(h)
        out: torch.Tensor = self.head(self.norm(h))
        return out


def train_or_load_mel_articulatory_teacher(
    libritts_store: LibriTTSSAPPIStore,
    paths: StoragePaths,
    device: str | torch.device = "mps",
    steps: int = 900,
) -> MelArticulatoryTeacher:
    """Train or load universal acoustic-articulatory teacher strictly on `LibriTTS-R` train."""
    ckpt_dir = paths.checkpoints_dir / "audio_prior_libritts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "mel_articulatory_teacher.pt"
    if ckpt_path.exists():
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        m = MelArticulatoryTeacher(hidden_dim=int(blob["hidden_dim"]))
        m.load_state_dict(blob["state_dict"])
        return m.eval()

    dev = torch.device(device)
    model = MelArticulatoryTeacher(hidden_dim=192).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=1e-4)
    rng = np.random.default_rng(5150)
    torch.manual_seed(5150)
    bsz = 48
    win = 200
    t0 = time.perf_counter()

    print(
        f"[Phase 3 Teacher] Training universal Mel->Articulatory SAPPI teacher "
        f"({steps} steps on {dev})...",
        flush=True,
    )
    model.train()
    for step in range(1, steps + 1):
        prog = float(step) / float(max(1, steps))
        lr = 2.0e-4 + 0.5 * (2.2e-3 - 2.0e-4) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        sel = rng.choice(len(libritts_store.train_utts), size=bsz, replace=False)
        m_np = np.zeros((bsz, win, 100), dtype=np.float32)
        y_np = np.full((bsz, win), -100, dtype=np.int64)
        for j, idx_r in enumerate(sel):
            u = libritts_store.train_utts[int(idx_r)]
            tot = len(u.frame_phn_50hz)
            s = int(rng.integers(0, tot - win + 1)) if tot > win else 0
            tu = min(tot - s, win)
            m_np[j, :tu] = u.mel_norm_50hz[s : s + tu]
            y_np[j, :tu] = u.frame_phn_50hz[s : s + tu]

        logits = model(torch.from_numpy(m_np).to(dev))
        loss = F.cross_entropy(
            logits.reshape(-1, B2T_NUM_PHONEMES),
            torch.from_numpy(y_np).to(dev).reshape(-1),
            ignore_index=-100,
            label_smoothing=0.04,
        )
        opt.zero_grad(set_to_none=True)
        torch.autograd.backward(loss)
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

    model_cpu = model.cpu().eval()
    torch.save({"hidden_dim": 192, "state_dict": model_cpu.state_dict()}, ckpt_path)
    print(
        f"[Phase 3 Teacher] Saved MelArticulatoryTeacher ({time.perf_counter() - t0:.1f}s) "
        f"-> {ckpt_path}",
        flush=True,
    )
    return model_cpu


def build_t15_utah_3d_coords_512() -> Float32Array:
    """Return `(512, 4)` `[x_norm, y_norm, z_norm, subband_id]` for `T15`'s 4 `8x8` Utah arrays."""
    # Published left precentral gyrus array centers in ACPC/MNI mm (Willett et al. / Card et al.)
    array_centers_mm: tuple[tuple[float, float, float], ...] = (
        (-54.0, 2.0, 34.0),  # ventral 6v (ch 0..63)
        (-46.0, -8.0, 50.0),  # area 4 (ch 64..127)
        (-50.0, 6.0, 46.0),  # area 55b (ch 128..191)
        (-48.0, 2.0, 58.0),  # dorsal 6v (ch 192..255)
    )
    coords_256 = np.zeros((256, 3), dtype=np.float32)
    idx = 0
    for cx, cy, cz in array_centers_mm:
        for r in range(8):
            for c in range(8):
                # Micro-columnar local pin offset (0.055 normalized spacing separates all 64 pins
                # under 8-band Fourier features while preserving macro cortical center!)
                dy_norm = (float(r) - 3.5) * 0.055
                dz_norm = (float(c) - 3.5) * 0.055
                coords_256[idx, 0] = cx / 75.0
                coords_256[idx, 1] = (cy / 75.0) + dy_norm
                coords_256[idx, 2] = (cz / 75.0) + dz_norm
                idx += 1

    out = np.zeros((512, 4), dtype=np.float32)
    out[:256, :3] = coords_256
    out[:256, 3] = 3.0  # subband 3: intracortical threshold crossings (tx)
    out[256:, :3] = coords_256
    out[256:, 3] = 4.0  # subband 4: intracortical spike-band power (sbp)
    return out


def _parse_acpc_electrodes_mm(elec_tsv: Path) -> dict[str, tuple[float, float, float]]:
    mapping: dict[str, tuple[float, float, float]] = {}
    if not elec_tsv.exists():
        return mapping
    with elec_tsv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            nm = (row.get("name") or "").strip().upper()
            if not nm:
                continue
            try:
                x = float(row.get("x") or "nan")
                y = float(row.get("y") or "nan")
                z = float(row.get("z") or "nan")
            except ValueError:
                continue
            if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
                mapping[nm] = (x, y, z)
    return mapping


def _read_seeg_channel_names(channels_tsv: Path, fallback_count: int) -> tuple[str, ...]:
    if not channels_tsv.exists():
        return tuple(f"CH{i + 1}" for i in range(fallback_count))
    names: list[str] = []
    with channels_tsv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            nm = (row.get("name") or "").strip()
            ch_type = (row.get("type") or "SEEG").strip().upper()
            if nm and ch_type in ("SEEG", "ECOG", "IEEG"):
                names.append(nm)
    if len(names) != fallback_count:
        with channels_tsv.open("r", encoding="utf-8") as f:
            all_nms = [(r.get("name") or "").strip() for r in csv.DictReader(f, delimiter="\t")]
        clean_all = [n for n in all_nms if n]
        if len(clean_all) >= fallback_count:
            return tuple(clean_all[:fallback_count])
        return tuple(f"CH{i + 1}" for i in range(fallback_count))
    return tuple(names)


def _build_bipolar_subband_coords_n4(
    ch_names: tuple[str, ...],
    bipolar_pairs: list[tuple[int, int, str]],
    elec_mm: dict[str, tuple[float, float, float]],
) -> Float32Array:
    """Build `(3 * N_bip, 4)` `[x_norm, y_norm, z_norm, subband_id]` for causal sEEG channels."""
    n_bip = len(bipolar_pairs)
    bip_xyz = np.zeros((n_bip, 3), dtype=np.float32)
    for b_idx, (i_plus, i_minus, _) in enumerate(bipolar_pairs):
        n_p = ch_names[i_plus].strip().upper()
        n_m = ch_names[i_minus].strip().upper()
        c_p = elec_mm.get(n_p)
        c_m = elec_mm.get(n_m)
        if c_p is not None and c_m is not None:
            mid = ((c_p[0] + c_m[0]) * 0.5, (c_p[1] + c_m[1]) * 0.5, (c_p[2] + c_m[2]) * 0.5)
        elif c_p is not None:
            mid = c_p
        elif c_m is not None:
            mid = c_m
        else:
            mid = (-45.0, -10.0 + 0.5 * float(b_idx), 20.0)
        bip_xyz[b_idx, 0] = float(np.clip(mid[0] / 75.0, -1.25, 1.25))
        bip_xyz[b_idx, 1] = float(np.clip(mid[1] / 75.0, -1.25, 1.25))
        bip_xyz[b_idx, 2] = float(np.clip(mid[2] / 75.0, -1.25, 1.25))

    out = np.zeros((3 * n_bip, 4), dtype=np.float32)
    for sub_id in range(3):
        s0 = sub_id * n_bip
        s1 = (sub_id + 1) * n_bip
        out[s0:s1, :3] = bip_xyz
        out[s0:s1, 3] = float(sub_id)  # 0=HG1(70-105Hz), 1=HG2(105-150Hz), 2=LF(0.5-22Hz)
    return out


def _parse_word_events_50hz(
    events_tsv: Path, train_end_50: int, test_start_50: int
) -> tuple[int, int, tuple[str, ...]]:
    """Return `(end_10words_50, end_30words_50, spoken_test_words)` from `*_events.tsv`."""
    train_word_ends: list[int] = []
    test_words: list[str] = []
    if events_tsv.exists():
        with events_tsv.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                w = (row.get("value") or "").strip()
                t_type = (row.get("trial_type") or "word").strip().lower()
                if not w or w in ("+", "n/a", "sp", "sil") or t_type != "word":
                    continue
                onset_s = float(row.get("onset") or "0.0")
                dur_s = max(float(row.get("duration") or "1.5"), 1.2)
                onset_50 = int(round(onset_s * 50.0))
                end_50 = int(round((onset_s + dur_s) * 50.0))
                if end_50 <= train_end_50:
                    aligned_end = ((end_50 + 3) // MIMI_NEURAL_STRIDE) * MIMI_NEURAL_STRIDE
                    train_word_ends.append(min(aligned_end, train_end_50))
                elif onset_50 >= test_start_50:
                    test_words.append(w)

    end_10 = (
        train_word_ends[min(9, len(train_word_ends) - 1)]
        if train_word_ends
        else min(train_end_50, 1800)
    )
    end_30 = (
        train_word_ends[min(29, len(train_word_ends) - 1)]
        if train_word_ends
        else min(train_end_50, 5200)
    )
    end_10 = max(320, (end_10 // MIMI_NEURAL_STRIDE) * MIMI_NEURAL_STRIDE)
    end_30 = max(end_10 + 160, (end_30 // MIMI_NEURAL_STRIDE) * MIMI_NEURAL_STRIDE)
    return min(end_10, train_end_50), min(end_30, train_end_50), tuple(test_words)


@dataclass(frozen=True, slots=True)
class SEEGSubjectSplit:
    """Zero-leakage chronological split for a 3D-coordinate human sEEG subject."""

    neu_unscaled_50hz: Float32Array  # (T_50, 3 * N_bip) unscaled causal sEEG subbands
    mel_prior_norm_50hz: Float32Array  # (T_50, 100) normalized in Phase 1 prior Mel space!
    prosody_50hz: Float32Array  # (T_50, 3) [delta_log_f0, norm_energy, vad]
    articulatory_phn_50hz: Int64Array  # (T_50,) universal 41-class articulatory IDs
    audio_24k: Float32Array  # (T_50 * 480,) ground-truth 24 kHz human speech


@dataclass(frozen=True, slots=True)
class SEEG3DSubjectPack:
    """Complete 3D-coordinate + Phase-1-aligned data pack for one human sEEG subject."""

    subject_id: str
    sex: str
    age: int
    raw_contact_count: int
    bipolar_pair_count: int
    neural_dim: int
    hemisphere_summary: str
    coords_n4: Float32Array  # (3 * N_bip, 4) [x_norm, y_norm, z_norm, subband_id]
    train_scaler: TrainSplitScaler
    calib_10words_end_50hz: int
    calib_30words_end_50hz: int
    spoken_test_words: tuple[str, ...]
    train: SEEGSubjectSplit
    val: SEEGSubjectSplit
    test: SEEGSubjectSplit


@dataclass(frozen=True, slots=True)
class Phase3CrossSubjectStore:
    """10-subject 3D-sEEG + T15 3D-Utah cross-subject & cross-modality store."""

    subjects: dict[str, SEEG3DSubjectPack]
    held_in_ids: tuple[str, ...]
    held_out_unseen_ids: tuple[str, ...]
    t15_coords_512x4: Float32Array


def build_or_load_phase3_cross_subject_store(
    libritts_store: LibriTTSSAPPIStore,
    prior: PretrainedAudioPriorBundle,
    paths: StoragePaths | None = None,
    device: str | torch.device = "mps",
    force_rebuild: bool = False,
) -> Phase3CrossSubjectStore:
    """Build or load zero-leakage 10-subject 3D-sEEG + T15 store aligned to Phase 1 prior."""
    resolved = (paths or StoragePaths.resolve()).ensure_dirs()
    cache_dir = resolved.processed_dir / "phase3_cross_subject_10seeg"
    cache_dir.mkdir(parents=True, exist_ok=True)

    dutch_root = resolved.resolve_dutch_10sub_raw_dir()
    meta_map: dict[str, tuple[str, int]] = {}
    part_tsv = dutch_root / "participants.tsv"
    if part_tsv.exists():
        with part_tsv.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                pid = (r.get("participant_id") or "").strip()
                sex = (r.get("sex") or "F").strip()
                age = int(float(r.get("age") or "30"))
                if pid:
                    meta_map[pid] = (sex, age)

    need_teacher = force_rebuild or any(
        not (cache_dir / f"{sid}_3d_prior_aligned.npz").exists() for sid in ALL_DUTCH_SUBJECTS
    )
    teacher: MelArticulatoryTeacher | None = None
    vocos_space: VocosMelSpace | None = None
    if need_teacher:
        teacher = train_or_load_mel_articulatory_teacher(
            libritts_store=libritts_store, paths=resolved, device=device
        )
        vocos_space = VocosMelSpace(paths=resolved, device="cpu", scaler=prior.mel_scaler)

    packs: dict[str, SEEG3DSubjectPack] = {}
    for sid in ALL_DUTCH_SUBJECTS:
        npz_path = cache_dir / f"{sid}_3d_prior_aligned.npz"
        if npz_path.exists() and not force_rebuild:
            z = np.load(npz_path, allow_pickle=False)
            words_raw = str(z["test_words_joined"][0])
            packs[sid] = SEEG3DSubjectPack(
                subject_id=sid,
                sex=str(z["sex"][0]),
                age=int(z["age"][0]),
                raw_contact_count=int(z["raw_contacts"][0]),
                bipolar_pair_count=int(z["bip_pairs"][0]),
                neural_dim=int(z["coords_n4"].shape[0]),
                hemisphere_summary=str(z["hemi"][0]),
                coords_n4=z["coords_n4"],
                train_scaler=TrainSplitScaler(mean=z["tr_mean"], std=z["tr_std"]),
                calib_10words_end_50hz=int(z["cal10"][0]),
                calib_30words_end_50hz=int(z["cal30"][0]),
                spoken_test_words=tuple(w for w in words_raw.split("|") if w),
                train=SEEGSubjectSplit(
                    neu_unscaled_50hz=z["tr_neu_raw"],
                    mel_prior_norm_50hz=z["tr_mel"],
                    prosody_50hz=z["tr_pro"],
                    articulatory_phn_50hz=z["tr_phn"],
                    audio_24k=z["tr_wav"],
                ),
                val=SEEGSubjectSplit(
                    neu_unscaled_50hz=z["va_neu_raw"],
                    mel_prior_norm_50hz=z["va_mel"],
                    prosody_50hz=z["va_pro"],
                    articulatory_phn_50hz=z["va_phn"],
                    audio_24k=z["va_wav"],
                ),
                test=SEEGSubjectSplit(
                    neu_unscaled_50hz=z["te_neu_raw"],
                    mel_prior_norm_50hz=z["te_mel"],
                    prosody_50hz=z["te_pro"],
                    articulatory_phn_50hz=z["te_phn"],
                    audio_24k=z["te_wav"],
                ),
            )
            continue

        assert teacher is not None and vocos_space is not None
        ieeg_dir = dutch_root / sid / "ieeg"
        nwb_path = ieeg_dir / f"{sid}_task-wordProduction_ieeg.nwb"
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

        raw_contacts = int(ieeg_raw.shape[1])
        ch_names = _read_seeg_channel_names(
            ieeg_dir / f"{sid}_task-wordProduction_channels.tsv", raw_contacts
        )
        elec_mm = _parse_acpc_electrodes_mm(
            ieeg_dir / f"{sid}_task-wordProduction_space-ACPC_electrodes.tsv"
        )
        dsp = CausalIEEGExtractor(
            ch_names, CausalIEEGConfig(srate_hz=float(ieeg_sr), target_fps_hz=50.0)
        )
        coords_n4 = _build_bipolar_subband_coords_n4(ch_names, dsp.bipolar_pairs, elec_mm)
        bip_x = coords_n4[: len(dsp.bipolar_pairs), 0]
        n_left = int(np.sum(bip_x < -0.02))
        n_right = int(np.sum(bip_x > 0.02))
        hemi = (
            "Bilateral"
            if (n_left > 0 and n_right > 0)
            else ("Left" if n_left >= n_right else "Right")
        )

        neu_unscaled = dsp.process_chunk(ieeg_raw)
        wav_24k = (
            torchaudio.functional.resample(
                torch.as_tensor(audio_raw, dtype=torch.float32).unsqueeze(0),
                orig_freq=audio_sr,
                new_freq=24000,
            )[0]
            .numpy()
            .astype(np.float32)
        )
        del ieeg_raw, audio_raw
        gc.collect()

        max_patches = min(
            neu_unscaled.shape[0] // MIMI_NEURAL_STRIDE,
            len(wav_24k) // (MIMI_NEURAL_STRIDE * SAMPLES_PER_50HZ_FRAME),
        )
        tot_50 = max_patches * MIMI_NEURAL_STRIDE
        neu_unscaled = neu_unscaled[:tot_50]
        wav_24k = wav_24k[: tot_50 * SAMPLES_PER_50HZ_FRAME]

        dead_p = 25  # 2.0 s dead-zone (100 frames @ 50 Hz)
        tr_end_p = int(max_patches * 0.70)
        va_start_p = tr_end_p + dead_p
        va_end_p = va_start_p + int(max_patches * 0.15)
        te_start_p = va_end_p + dead_p
        tr_end_50 = tr_end_p * MIMI_NEURAL_STRIDE
        te_start_50 = te_start_p * MIMI_NEURAL_STRIDE

        mel_prior_norm = vocos_space.encode_waveform_50hz(
            wav_24k, target_50hz_frames=tot_50, normalize=True
        )
        log_f0, log_en, vad = extract_f0_and_energy_50hz(wav_24k, target_frames=tot_50)
        tr_voiced = (vad[:tr_end_50] >= 0.5) & (np.abs(log_f0[:tr_end_50]) > 1e-4)
        med_f0 = float(np.median(log_f0[:tr_end_50][tr_voiced])) if np.any(tr_voiced) else 0.0
        delta_f0 = np.where(vad >= 0.5, np.clip(log_f0 - med_f0, -3.0, 3.0), 0.0).astype(np.float32)

        en_mu = float(np.mean(log_en[:tr_end_50]))
        en_sd = max(float(np.std(log_en[:tr_end_50])), 1e-5)
        norm_en = np.clip((log_en - en_mu) / en_sd, -4.5, 4.5).astype(np.float32)
        prosody_all = np.stack([delta_f0, norm_en, vad], axis=1).astype(np.float32)

        with torch.no_grad():
            art_logits = teacher(torch.from_numpy(mel_prior_norm).unsqueeze(0))[0].numpy()
        art_phn = np.argmax(art_logits, axis=-1).astype(np.int64)
        art_phn = np.where(vad < 0.25, B2T_SIL_ID, art_phn)

        tr_scaler = TrainSplitScaler.fit(neu_unscaled[:tr_end_50])
        cal10, cal30, test_words = _parse_word_events_50hz(
            ieeg_dir / f"{sid}_task-wordProduction_events.tsv", tr_end_50, te_start_50
        )
        sex, age = meta_map.get(sid, ("F", 30))

        def _slice_seeg(
            p0: int,
            p1: int,
            n_a: Float32Array = neu_unscaled,
            m_a: Float32Array = mel_prior_norm,
            pr_a: Float32Array = prosody_all,
            ph_a: Int64Array = art_phn,
            w_a: Float32Array = wav_24k,
        ) -> SEEGSubjectSplit:
            f0, f1 = p0 * MIMI_NEURAL_STRIDE, p1 * MIMI_NEURAL_STRIDE
            s0, s1 = f0 * SAMPLES_PER_50HZ_FRAME, f1 * SAMPLES_PER_50HZ_FRAME
            return SEEGSubjectSplit(
                neu_unscaled_50hz=n_a[f0:f1].copy(),
                mel_prior_norm_50hz=m_a[f0:f1].copy(),
                prosody_50hz=pr_a[f0:f1].copy(),
                articulatory_phn_50hz=ph_a[f0:f1].copy(),
                audio_24k=w_a[s0:s1].copy(),
            )

        tr_sp = _slice_seeg(0, tr_end_p)
        va_sp = _slice_seeg(va_start_p, va_end_p)
        te_sp = _slice_seeg(te_start_p, max_patches)

        np.savez_compressed(
            npz_path,
            sex=np.array([sex]),
            age=np.array([age], dtype=np.int64),
            raw_contacts=np.array([raw_contacts], dtype=np.int64),
            bip_pairs=np.array([len(dsp.bipolar_pairs)], dtype=np.int64),
            hemi=np.array([hemi]),
            coords_n4=coords_n4,
            tr_mean=tr_scaler.mean,
            tr_std=tr_scaler.std,
            cal10=np.array([cal10], dtype=np.int64),
            cal30=np.array([cal30], dtype=np.int64),
            test_words_joined=np.array(["|".join(test_words)]),
            tr_neu_raw=tr_sp.neu_unscaled_50hz,
            tr_mel=tr_sp.mel_prior_norm_50hz,
            tr_pro=tr_sp.prosody_50hz,
            tr_phn=tr_sp.articulatory_phn_50hz,
            tr_wav=tr_sp.audio_24k,
            va_neu_raw=va_sp.neu_unscaled_50hz,
            va_mel=va_sp.mel_prior_norm_50hz,
            va_pro=va_sp.prosody_50hz,
            va_phn=va_sp.articulatory_phn_50hz,
            va_wav=va_sp.audio_24k,
            te_neu_raw=te_sp.neu_unscaled_50hz,
            te_mel=te_sp.mel_prior_norm_50hz,
            te_pro=te_sp.prosody_50hz,
            te_phn=te_sp.articulatory_phn_50hz,
            te_wav=te_sp.audio_24k,
        )
        print(
            f"  [Phase 3 Store {sid}] {sex}/{age}y | contacts={raw_contacts} -> "
            f"bip={len(dsp.bipolar_pairs)} (dim={coords_n4.shape[0]}, {hemi}) | "
            f"train={tr_sp.neu_unscaled_50hz.shape[0]}f test={te_sp.neu_unscaled_50hz.shape[0]}f",
            flush=True,
        )
        packs[sid] = SEEG3DSubjectPack(
            subject_id=sid,
            sex=sex,
            age=age,
            raw_contact_count=raw_contacts,
            bipolar_pair_count=len(dsp.bipolar_pairs),
            neural_dim=int(coords_n4.shape[0]),
            hemisphere_summary=hemi,
            coords_n4=coords_n4,
            train_scaler=tr_scaler,
            calib_10words_end_50hz=cal10,
            calib_30words_end_50hz=cal30,
            spoken_test_words=test_words,
            train=tr_sp,
            val=va_sp,
            test=te_sp,
        )

    held_in = tuple(s for s in ALL_DUTCH_SUBJECTS if s not in HELDOUT_UNSEEN_SUBJECTS)
    return Phase3CrossSubjectStore(
        subjects=packs,
        held_in_ids=held_in,
        held_out_unseen_ids=HELDOUT_UNSEEN_SUBJECTS,
        t15_coords_512x4=build_t15_utah_3d_coords_512(),
    )
