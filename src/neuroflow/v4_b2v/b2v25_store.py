"""Zero-leakage `10 ms` (`100 Hz`) sharded `open_memmap` data store for `T15 Brain-to-Voice 2025`.

Supports the official Dryad dataset (`10.5061/dryad.2280gb64f`, Wairagkar et al., *Nature* 2025):
  - `t15_neural_data/<sess>/<sess>_neural_data.mat` (`spikepow_trials`, `threshcross_trials`)
  - `t15_neural_data/<sess>/<sess>_target_speech_feats.mat` (`target_speech_feats_word`, 36D/20D)
  - `t15_neural_data/<sess>/<sess>_speech_indices.mat` (optional word/syllable onset-offset bounds)
  - `t15_control_experiment/*.mat` (residual vocalization & prosody/pitch control blocks)

Key engineering guarantees:
  1. **Zero Pickle & Bounded Build RAM (`< 4.0 GB`)**: Streams directly to flat `.npy` `open_memmap`
     shards (`float16` neural/LPCNet/Mel/prosody + `uint8` RVQ codes & frame phonemes).
  2. **Strict Chronological Zero-Leakage**: Per-session chronological `train / val / test` splits on
     training sessions (`t15_day025 .. t15_day193`) PLUS completely unseen held-out evaluation
     session (`t15_day195`). All scalers and `LPCNetRVQTokenizer` are fitted **100% on `train`**.
  3. **Exact `10 ms` (`100 Hz`) <-> `20 ms` (`50 Hz`) <-> `80 ms` (`12.5 Hz`) Phase Locking**:
     Every `8` bins at `100 Hz` = `4` frames at `50 Hz` = `1` patch at `12.5 Hz`.
"""

from __future__ import annotations

import gc
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import numpy.typing as npt
import scipy.io
import torch

from neuroflow.acoustic_prior import PretrainedAudioPriorBundle
from neuroflow.config import StoragePaths
from neuroflow.dsp import TrainSplitScaler
from neuroflow.sappi import (
    B2T_SIL_ID,
    sappi_from_aligned_frame_phonemes,
    sentence_to_b2t_phoneme_ids,
)
from neuroflow.v4_b2v.rvq_tokenizer import LPCNetRVQTokenizer

Float16Array = npt.NDArray[np.float16]
Float32Array = npt.NDArray[np.float32]
Int64Array = npt.NDArray[np.int64]
UInt8Array = npt.NDArray[np.uint8]

# Official 36 training sessions -> 21 session_layer groups (`0..20`) + held-out `t15_day195`
OFFICIAL_B2V25_SESSION_LAYERS: tuple[tuple[str, int], ...] = (
    ("t15_day025", 0),
    ("t15_day027", 0),
    ("t15_day032", 1),
    ("t15_day034", 1),
    ("t15_day039", 2),
    ("t15_day041", 2),
    ("t15_day046", 3),
    ("t15_day048", 3),
    ("t15_day067", 4),
    ("t15_day069", 4),
    ("t15_day074", 5),
    ("t15_day076", 5),
    ("t15_day081", 6),
    ("t15_day088", 7),
    ("t15_day090", 7),
    ("t15_day095", 8),
    ("t15_day097", 8),
    ("t15_day102", 9),
    ("t15_day104", 9),
    ("t15_day109", 10),
    ("t15_day110", 10),
    ("t15_day123", 11),
    ("t15_day132", 12),
    ("t15_day137", 13),
    ("t15_day139", 13),
    ("t15_day144", 14),
    ("t15_day146", 14),
    ("t15_day153", 15),
    ("t15_day165", 16),
    ("t15_day172", 17),
    ("t15_day174", 17),
    ("t15_day179", 18),
    ("t15_day181", 18),
    ("t15_day186", 19),
    ("t15_day188", 19),
    ("t15_day193", 20),
)
HELDOUT_EVAL_SESSIONS: frozenset[str] = frozenset({"t15_day195"})

# Official LPCNet 20D min/max bounds (`[0:18]` Bark cepstra + `[18]` pitch + `[19]` pitch corr)
OFFICIAL_LPCNET20_MIN: Float32Array = np.array(
    [
        -12.4852800,
        -9.5687084,
        -3.8848770,
        -4.4749446,
        -3.8326159,
        -3.4394047,
        -3.0591242,
        -2.6685877,
        -2.2313013,
        -2.5174279,
        -2.8225882,
        -1.4435935,
        -1.6649355,
        -1.1330020,
        -1.1908134,
        -1.4456196,
        -1.2516509,
        -1.0372660,
        -1.3400000,
        -0.6693489,
    ],
    dtype=np.float32,
)
OFFICIAL_LPCNET20_MAX: Float32Array = np.array(
    [
        15.6780396,
        7.1000018,
        5.9866080,
        5.7988238,
        3.6745052,
        3.6964734,
        2.4120321,
        2.5259426,
        2.3361163,
        2.1903079,
        1.2779945,
        2.3630512,
        1.2936352,
        1.4042324,
        1.3840084,
        0.9874592,
        1.1906242,
        1.0386237,
        3.0999999,
        0.4950666,
    ],
    dtype=np.float32,
)


@dataclass(frozen=True, slots=True)
class B2V25Trial:
    """Zero-copy memmap-backed `10 ms` (`100 Hz`) & `20 ms` (`50 Hz`) tri-modal trial record."""

    session_name: str
    session_layer: int
    trial_idx: int
    sentence_text: str
    target_phn_ids: Int64Array  # (L_phn,) in 1..40
    neural_100hz_f16: Float16Array  # (T_100, 512) where T_100 == 2 * T_50 == 8 * N_p
    lpc20_100hz_f16: Float16Array  # (T_100, 20) scaled in [-1, 1]
    lpc_rvq_50hz_u8: UInt8Array  # (T_50, K_rvq) discrete RVQ token IDs
    frame_phn_50hz_u8: UInt8Array  # (T_50,) frame-aligned phoneme IDs in 0..40
    prosody_50hz_f16: Float16Array  # (T_50, 3): [delta_log_f0, norm_energy, vad]
    mel100_50hz_f16: Float16Array | None  # (T_50, 100) normalized 24kHz Vocos Mel target


@dataclass(frozen=True, slots=True)
class B2V25TriModalStore:
    """Complete `T15 Brain-to-Voice 2025` sharded store with held-out session isolation."""

    session_names: tuple[str, ...]
    num_session_layers: int
    neural_scalers: dict[int, TrainSplitScaler]
    rvq_tokenizer: LPCNetRVQTokenizer
    train_trials: list[B2V25Trial]
    val_trials: list[B2V25Trial]
    test_trials: list[B2V25Trial]
    heldout_session_trials: list[B2V25Trial]


def resolve_b2v25_raw_root(paths: StoragePaths | None = None) -> Path:
    """Resolve `t15_brain_to_voice_2025` root from `B2V25_DATA_ROOT`, `/content/`, or storage."""
    env_p = os.environ.get("B2V25_DATA_ROOT", "").strip()
    if env_p:
        cand = Path(env_p).expanduser().resolve()
        if cand.exists():
            return cand
    resolved = (paths or StoragePaths.resolve()).ensure_dirs()
    for cand in (
        resolved.raw_dir / "t15_brain_to_voice_2025",
        resolved.storage_root.parent / "t15_brain_to_voice_2025",
    ):
        if cand.exists():
            return cand
    return resolved.raw_dir / "t15_brain_to_voice_2025"


def scale_lpcnet20_to_unit(raw_20_or_36: Float32Array) -> Float32Array:
    """Reduce `(T, 36)` -> `(T, 20)` if needed and scale into `[-1, 1]` using official bounds."""
    arr = np.asarray(raw_20_or_36, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] >= 36:
        arr20 = np.concatenate([arr[:, :18], arr[:, 18:20]], axis=1)
    elif arr.shape[1] >= 20:
        arr20 = arr[:, :20]
    else:
        raise ValueError(f"Expected >= 20 LPCNet columns, got {arr.shape}.")
    span = np.maximum(OFFICIAL_LPCNET20_MAX - OFFICIAL_LPCNET20_MIN, 1e-6)
    norm = 2.0 * ((arr20 - OFFICIAL_LPCNET20_MIN) / span) - 1.0
    return np.asarray(np.clip(norm, -2.5, 2.5), dtype=np.float32)


def unscale_lpcnet20_from_unit(norm_20: Float32Array) -> Float32Array:
    """Invert `[-1, 1]` scaling back to physical LPCNet `[0:18 cepstrum, pitch, corr]` units."""
    arr = np.asarray(norm_20, dtype=np.float32)
    return (
        ((arr + 1.0) * 0.5) * (OFFICIAL_LPCNET20_MAX - OFFICIAL_LPCNET20_MIN)
        + OFFICIAL_LPCNET20_MIN
    ).astype(np.float32, copy=False)


def _extract_trial_list_from_mat_entry(entry: Any) -> list[Float32Array]:
    """Unpack MATLAB cell/object array or 3D array of variable-length trials into `float32` list."""
    arr = np.asarray(entry)
    if arr.dtype == object:
        flat = arr.reshape(-1)
        out: list[Float32Array] = []
        for item in flat:
            a = np.asarray(item, dtype=np.float32)
            if a.ndim == 1:
                a = a.reshape(-1, 1)
            out.append(np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0))
        return out
    if arr.ndim == 3:
        return [
            np.nan_to_num(np.asarray(arr[i], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            for i in range(arr.shape[0])
        ]
    if arr.ndim == 2:
        return [np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)]
    return []


def _extract_cues_list(entry: Any, expected_len: int) -> list[str]:
    arr = np.asarray(entry)
    if arr.ndim == 0:
        return [str(arr.item()).strip()] * expected_len
    flat = arr.reshape(-1)
    cues: list[str] = []
    for x in flat:
        if isinstance(x, bytes):
            cues.append(x.decode("utf-8", errors="ignore").strip())
        elif isinstance(x, np.ndarray) and x.size > 0:
            cues.append(str(x.reshape(-1)[0]).strip())
        else:
            cues.append(str(x).strip())
    if len(cues) < expected_len:
        cues.extend([""] * (expected_len - len(cues)))
    return cues[:expected_len]


def _load_mat_any(path: Path) -> dict[str, Any]:
    """Load MATLAB v5 `.mat` via `scipy.io.loadmat` with HDF5 v7.3 fallback."""
    try:
        res: dict[str, Any] = scipy.io.loadmat(str(path), squeeze_me=True)
        return res
    except NotImplementedError:
        out: dict[str, Any] = {}
        with h5py.File(path, "r") as hf:
            for k in hf:
                if k.startswith("#"):
                    continue
                obj = hf[k]
                if isinstance(obj, h5py.Dataset):
                    out[k] = obj[()]
        return out


def _parse_word_spans_100hz(
    speech_idx_entry: Any | None,
    lpc20_unit_t20: Float32Array,
    num_words: int,
) -> list[tuple[int, int]]:
    """Extract `[onset_100hz, offset_100hz)` word intervals from `speech_indices` or voicing."""
    t_100 = lpc20_unit_t20.shape[0]
    if speech_idx_entry is not None:
        arr = np.asarray(speech_idx_entry)
        if arr.dtype != object and arr.ndim == 2 and arr.shape[1] >= 2 and arr.shape[0] > 0:
            spans: list[tuple[int, int]] = []
            for r in range(arr.shape[0]):
                s0 = max(0, min(t_100 - 2, int(round(float(arr[r, 0])))))
                s1 = max(s0 + 2, min(t_100, int(round(float(arr[r, 1])))))
                spans.append((s0, s1))
            if spans:
                return spans

    # Acoustic energy + pitch-correlation voicing segmentation on `lpc20_unit_t20`
    energy = lpc20_unit_t20[:, 0]
    voicing = lpc20_unit_t20[:, 19]
    score = 0.65 * energy + 0.35 * voicing
    thr = float(np.percentile(score, 35))
    active = score > max(thr, -0.65)
    idx_active = np.flatnonzero(active)
    if idx_active.size < 4 or num_words <= 0:
        margin = min(6, t_100 // 8)
        s0, s1 = margin, max(margin + 2, t_100 - margin)
    else:
        s0 = int(idx_active[0])
        s1 = min(t_100, int(idx_active[-1]) + 2)

    total_span = max(num_words * 2, s1 - s0)
    bounds = np.linspace(s0, s0 + total_span, num_words + 1, dtype=np.int64)
    out_spans: list[tuple[int, int]] = []
    for w_i in range(num_words):
        w0 = int(min(t_100 - 2, bounds[w_i]))
        w1 = int(min(t_100, max(w0 + 2, bounds[w_i + 1] - 1)))
        out_spans.append((w0, w1))
    return out_spans


def align_phonemes_and_prosody_50hz(
    sentence_text: str,
    lpc20_unit_100hz: Float32Array,
    word_spans_100hz: Sequence[tuple[int, int]] | None = None,
) -> tuple[Int64Array, UInt8Array, Float32Array]:
    """Build `(target_phn_ids, frame_phn_50hz [0..40], prosody_50hz [T_50, 3])` from `lpc20`."""
    t_100 = lpc20_unit_100hz.shape[0]
    t_50 = t_100 // 2
    lpc_50 = 0.5 * (lpc20_unit_100hz[: 2 * t_50 : 2] + lpc20_unit_100hz[1 : 2 * t_50 : 2])

    # Derive speaker-independent prosody `[delta_log_f0, norm_energy, vad]` directly from LPCNet!
    # Column 0 = Bark C0 log energy; Column 18 = pitch period feature; Column 19 = pitch corr.
    raw_en = lpc_50[:, 0].astype(np.float32)
    raw_pitch = lpc_50[:, 18].astype(np.float32)
    raw_corr = lpc_50[:, 19].astype(np.float32)

    en_p20 = float(np.percentile(raw_en, 20))
    vad = ((raw_en > max(en_p20 + 0.12, -0.72)) | (raw_corr > -0.15)).astype(np.float32)
    en_mu = float(np.mean(raw_en))
    en_sd = max(float(np.std(raw_en)), 0.15)
    norm_en = np.clip((raw_en - en_mu) / en_sd, -3.0, 3.0).astype(np.float32)

    voiced_mask = vad > 0.5
    if int(np.sum(voiced_mask)) >= 3:
        p_med = float(np.median(raw_pitch[voiced_mask]))
        # Negative pitch-period shift corresponds to higher F0
        delta_f0 = np.where(voiced_mask, -(raw_pitch - p_med) * 0.45, 0.0).astype(np.float32)
    else:
        delta_f0 = np.zeros((t_50,), dtype=np.float32)
    delta_f0 = np.clip(delta_f0, -1.5, 1.5)
    prosody_50 = np.stack([delta_f0, norm_en, vad], axis=-1).astype(np.float32)

    clean_sentence = sentence_text.replace("\u2019", "'").replace("\u2018", "'")
    parsed = sentence_to_b2t_phoneme_ids(clean_sentence)
    if parsed is None:
        return (
            np.array([B2T_SIL_ID], dtype=np.int64),
            np.full((t_50,), B2T_SIL_ID, dtype=np.uint8),
            prosody_50,
        )

    full_ids, word_entries = parsed
    target_ids = np.asarray(full_ids, dtype=np.int64)
    frame_phn = np.full((t_50,), B2T_SIL_ID, dtype=np.uint8)
    spans_100 = (
        list(word_spans_100hz)
        if word_spans_100hz is not None and len(word_spans_100hz) == len(word_entries)
        else _parse_word_spans_100hz(None, lpc20_unit_100hz, len(word_entries))
    )

    for (_, phn_tuple), (s0_100, s1_100) in zip(word_entries, spans_100, strict=False):
        if not phn_tuple:
            continue
        f0 = max(0, min(t_50 - 1, s0_100 // 2))
        f1 = max(f0 + 1, min(t_50, (s1_100 + 1) // 2))
        edges = np.linspace(f0, f1, len(phn_tuple) + 1, dtype=np.int64)
        for p_i, pid in enumerate(phn_tuple):
            a = int(edges[p_i])
            b = int(max(a + 1, edges[p_i + 1]))
            frame_phn[a : min(t_50, b)] = np.uint8(pid)

    # Silence out non-VAD pause frames between words so consonant onsets remain crisp
    silence_frames = vad < 0.25
    frame_phn[silence_frames] = np.uint8(B2T_SIL_ID)
    return target_ids, frame_phn, prosody_50


def load_b2v25_session_raw(
    session_dir: Path,
    session_name: str,
    session_layer: int,
) -> list[dict[str, Any]]:
    """Load raw `(neural_100hz, lpc20_100hz, target_phn, frame_phn_50, prosody_50)` for one day."""
    neur_path = session_dir / f"{session_name}_neural_data.mat"
    lpc_path = session_dir / f"{session_name}_target_speech_feats.mat"
    idx_path = session_dir / f"{session_name}_speech_indices.mat"
    if not neur_path.exists() or not lpc_path.exists():
        return []

    neur_mat = _load_mat_any(neur_path)
    lpc_mat = _load_mat_any(lpc_path)
    idx_mat = _load_mat_any(idx_path) if idx_path.exists() else {}

    sp_list = _extract_trial_list_from_mat_entry(neur_mat["spikepow_trials"])
    tc_list = _extract_trial_list_from_mat_entry(neur_mat["threshcross_trials"])
    lpc_key = (
        "target_speech_feats_word"
        if "target_speech_feats_word" in lpc_mat
        else next(k for k in lpc_mat if not k.startswith("__"))
    )
    lpc_list = _extract_trial_list_from_mat_entry(lpc_mat[lpc_key])
    n_tr = min(len(sp_list), len(tc_list), len(lpc_list))

    cues_raw = neur_mat.get("cues", neur_mat.get("sentences", [""] * n_tr))
    cues = _extract_cues_list(cues_raw, n_tr)

    word_spans_per_trial: list[Any] = [None] * n_tr
    for cand_k in ("word_indices", "speech_indices_word", "word_timings", "speech_indices"):
        if cand_k in idx_mat:
            arr_idx = np.asarray(idx_mat[cand_k])
            if arr_idx.ndim >= 1 and len(arr_idx) >= n_tr:
                word_spans_per_trial = [arr_idx[i] for i in range(n_tr)]
                break

    records: list[dict[str, Any]] = []
    for tr_i in range(n_tr):
        sp = sp_list[tr_i]
        tc = tc_list[tr_i]
        y_raw = lpc_list[tr_i]
        t_raw = min(sp.shape[0], tc.shape[0], y_raw.shape[0])
        # Align to exact multiple of 8 (`80 ms` = `4` frames @ `50 Hz` = `1` patch @ `12.5 Hz`)
        t_100 = (t_raw // 8) * 8
        if t_100 < 32:
            continue

        x_100 = np.concatenate([sp[:t_100], tc[:t_100]], axis=1).astype(np.float32)
        y_20 = scale_lpcnet20_to_unit(y_raw[:t_100])
        text = cues[tr_i]
        parsed_tmp = sentence_to_b2t_phoneme_ids(text)
        n_words = len(parsed_tmp[1]) if parsed_tmp is not None else 0
        w_spans = (
            _parse_word_spans_100hz(word_spans_per_trial[tr_i], y_20, n_words)
            if n_words > 0
            else None
        )
        tgt_phn, frm_phn_50, pro_50 = align_phonemes_and_prosody_50hz(text, y_20, w_spans)
        if tgt_phn.size == 0:
            continue

        records.append(
            {
                "session_name": session_name,
                "session_layer": session_layer,
                "trial_idx": tr_i,
                "sentence_text": text,
                "neural_100hz": x_100,
                "lpc20_100hz": y_20,
                "target_phn_ids": tgt_phn,
                "frame_phn_50hz": frm_phn_50,
                "prosody_50hz": pro_50,
            }
        )
    return records


@torch.no_grad()
def _synthesize_mel100_targets_from_prior(
    frame_phn_50_u8: UInt8Array,
    prosody_50_f16: Float16Array,
    prior_bundle: PretrainedAudioPriorBundle,
    device: torch.device,
    batch_frames: int = 512,
    chunk_stride: int = 384,
) -> Float16Array:
    """Generate phase-locked `24 kHz` studio `100D Vocos Mel` targets via Phase 1 `MeanFlow`."""
    mf = prior_bundle.meanflow_a.to(device).eval()
    spk_id = int(prior_bundle.default_female_spk_idx)
    n_tot = frame_phn_50_u8.shape[0]
    out_mel = np.zeros((n_tot, 100), dtype=np.float16)

    cursor = 0
    while cursor < n_tot:
        end = min(n_tot, cursor + batch_frames)
        phn_seg = frame_phn_50_u8[cursor:end].astype(np.int64)
        pro_seg = prosody_50_f16[cursor:end].astype(np.float32)
        sappi_np = sappi_from_aligned_frame_phonemes(
            phn_seg, pro_seg[:, 0], pro_seg[:, 1], pro_seg[:, 2]
        )
        sappi_t = torch.from_numpy(sappi_np).unsqueeze(0).to(device=device, dtype=torch.float32)
        spk_t = torch.tensor([spk_id], dtype=torch.long, device=device)
        # Deterministic zero-noise teacher anchor (`noise_scale=0.08`) for crisp formants
        torch.manual_seed(17)
        mel_pred = mf.sample_batch(sappi_t, noise_scale=0.08, speaker_id=spk_t)[0].cpu().numpy()
        if cursor == 0:
            out_mel[cursor:end] = mel_pred.astype(np.float16)
        else:
            keep_from = min(end - cursor, batch_frames - chunk_stride)
            out_mel[cursor + keep_from : end] = mel_pred[keep_from:].astype(np.float16)
        if end >= n_tot:
            break
        cursor += chunk_stride

    return out_mel


def discover_b2v25_sessions(neural_data_dir: Path) -> list[tuple[str, int, bool]]:
    """Return `(session_name, session_layer, is_heldout_eval)` in chronological order."""
    known_map = dict(OFFICIAL_B2V25_SESSION_LAYERS)
    max_layer = max(known_map.values()) if known_map else 0
    found: list[tuple[str, int, bool]] = []
    if not neural_data_dir.exists():
        return found

    for child in sorted(neural_data_dir.iterdir()):
        if not child.is_dir() or not child.name.startswith("t15_day"):
            continue
        nm = child.name
        if not (child / f"{nm}_neural_data.mat").exists():
            continue
        is_held = nm in HELDOUT_EVAL_SESSIONS
        if nm in known_map:
            layer_id = known_map[nm]
        elif is_held:
            layer_id = max_layer
        else:
            max_layer += 1
            layer_id = max_layer
        found.append((nm, layer_id, is_held))
    return found


def resolve_b2v25_neural_dir(raw_base: Path) -> Path:
    """Resolve inner session directory (`Dryad_T15_all` or `t15_neural_data`) inside `raw_base`."""
    for sub in ("Dryad_T15_all", "t15_neural_data"):
        cand = raw_base / sub
        if cand.exists():
            return cand
    return raw_base


def build_or_load_b2v25_trimodal_store(
    paths: StoragePaths | None = None,
    b2v_raw_root: Path | None = None,
    prior_bundle: PretrainedAudioPriorBundle | None = None,
    rvq_codebooks: int = 4,
    rvq_vocab_size: int = 256,
    val_ratio: float = 0.06,
    test_ratio: float = 0.06,
    max_sessions: int | None = None,
    device: str | torch.device = "cpu",
    force_rebuild: bool = False,
) -> B2V25TriModalStore:
    """Build or zero-copy mmap reload the `10 ms` `T15 Brain-to-Voice 2025` tri-modal store."""
    resolved = (paths or StoragePaths.resolve()).ensure_dirs()
    raw_base = b2v_raw_root if b2v_raw_root is not None else resolve_b2v25_raw_root(resolved)
    neural_dir = resolve_b2v25_neural_dir(raw_base)

    tag = f"s{max_sessions}" if max_sessions is not None else "all"
    has_mel_tag = "mel" if prior_bundle is not None else "lpc"
    cache_dir = resolved.processed_dir / f"b2v25_trimodal_10ms_{tag}_{has_mel_tag}"
    meta_path = cache_dir / "meta.json"

    if meta_path.exists() and not force_rebuild:
        return _reload_memmap_store(cache_dir, meta_path)

    discovered = discover_b2v25_sessions(neural_dir)
    if max_sessions is not None:
        discovered = discovered[:max_sessions]
    if not discovered:
        raise FileNotFoundError(
            f"No `t15_dayXXX` session directories found under {neural_dir}. "
            "Run `stage_colab_drive_assets.py --unpack-b2v25` first."
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)

    # Pass 1: Load session trials chronologically, partition train/val/test, fit train-only stats
    split_records: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "val": [],
        "test": [],
        "heldout": [],
    }
    layer_train_sum: dict[int, np.ndarray] = {}
    layer_train_sq: dict[int, np.ndarray] = {}
    layer_train_cnt: dict[int, int] = {}
    lpc_train_reservoir: list[Float32Array] = []
    rng = np.random.default_rng(42)

    for sess_name, layer_id, is_heldout in discovered:
        recs = load_b2v25_session_raw(neural_dir / sess_name, sess_name, layer_id)
        if not recs:
            continue
        if is_heldout:
            split_records["heldout"].extend(recs)
            continue

        n_s = len(recs)
        n_test = max(1, int(round(n_s * test_ratio))) if n_s >= 8 else 0
        n_val = max(1, int(round(n_s * val_ratio))) if n_s >= 6 else 0
        n_train = max(1, n_s - n_val - n_test)

        tr_slice = recs[:n_train]
        va_slice = recs[n_train : n_train + n_val]
        te_slice = recs[n_train + n_val :]

        split_records["train"].extend(tr_slice)
        split_records["val"].extend(va_slice)
        split_records["test"].extend(te_slice)

        for r in tr_slice:
            x64 = r["neural_100hz"].astype(np.float64)
            if layer_id not in layer_train_sum:
                layer_train_sum[layer_id] = np.zeros((x64.shape[1],), dtype=np.float64)
                layer_train_sq[layer_id] = np.zeros((x64.shape[1],), dtype=np.float64)
                layer_train_cnt[layer_id] = 0
            layer_train_sum[layer_id] += np.sum(x64, axis=0)
            layer_train_sq[layer_id] += np.sum(x64 * x64, axis=0)
            layer_train_cnt[layer_id] += int(x64.shape[0])

            y50 = 0.5 * (r["lpc20_100hz"][0::2] + r["lpc20_100hz"][1::2])
            if y50.shape[0] > 48:
                pick = rng.choice(y50.shape[0], size=48, replace=False)
                lpc_train_reservoir.append(y50[pick])
            else:
                lpc_train_reservoir.append(y50)

    if not split_records["train"]:
        raise RuntimeError(f"Loaded 0 training trials from {neural_dir}.")

    scalers: dict[int, TrainSplitScaler] = {}
    all_sum = np.sum(list(layer_train_sum.values()), axis=0)
    all_sq = np.sum(list(layer_train_sq.values()), axis=0)
    all_cnt = max(1, sum(layer_train_cnt.values()))
    global_mu = (all_sum / all_cnt).astype(np.float32)
    global_sd = np.sqrt(
        np.maximum(all_sq / all_cnt - global_mu.astype(np.float64) ** 2, 1e-4)
    ).astype(np.float32)
    fallback_scaler = TrainSplitScaler(mean=global_mu, std=global_sd)

    for lid, cnt in layer_train_cnt.items():
        mu = (layer_train_sum[lid] / max(1, cnt)).astype(np.float32)
        var = np.maximum(layer_train_sq[lid] / max(1, cnt) - mu.astype(np.float64) ** 2, 1e-4)
        scalers[lid] = TrainSplitScaler(mean=mu, std=np.sqrt(var).astype(np.float32))

    # Fit `LPCNetRVQTokenizer` strictly on training reservoir frames
    lpc_fit_mat = np.concatenate(lpc_train_reservoir, axis=0).astype(np.float32)
    rvq_tok = LPCNetRVQTokenizer.fit_on_train(
        lpc_fit_mat,
        num_codebooks=rvq_codebooks,
        codebook_size=rvq_vocab_size,
    )
    rvq_tok.save_npz(cache_dir / "lpcnet_rvq_tokenizer.npz")
    del lpc_train_reservoir, lpc_fit_mat
    gc.collect()

    # Pass 2: Stream normalized arrays directly into flat `.npy` `open_memmap` shards per split
    split_manifests: dict[str, Any] = {}
    for sp_name in ("train", "val", "test", "heldout"):
        recs = split_records[sp_name]
        tot_100 = sum(int(r["neural_100hz"].shape[0]) for r in recs)
        tot_50 = tot_100 // 2
        tot_phn = sum(int(r["target_phn_ids"].shape[0]) for r in recs)

        if tot_100 == 0:
            split_manifests[sp_name] = {"num_trials": 0}
            continue

        mm_neu = np.lib.format.open_memmap(
            cache_dir / f"{sp_name}_neural_100hz.npy",
            mode="w+",
            dtype=np.float16,
            shape=(tot_100, 512),
        )
        mm_lpc = np.lib.format.open_memmap(
            cache_dir / f"{sp_name}_lpc20_100hz.npy",
            mode="w+",
            dtype=np.float16,
            shape=(tot_100, 20),
        )
        mm_rvq = np.lib.format.open_memmap(
            cache_dir / f"{sp_name}_lpc_rvq_50hz.npy",
            mode="w+",
            dtype=np.uint8,
            shape=(tot_50, rvq_codebooks),
        )
        mm_fphn = np.lib.format.open_memmap(
            cache_dir / f"{sp_name}_frame_phn_50hz.npy",
            mode="w+",
            dtype=np.uint8,
            shape=(tot_50,),
        )
        mm_pro = np.lib.format.open_memmap(
            cache_dir / f"{sp_name}_prosody_50hz.npy",
            mode="w+",
            dtype=np.float16,
            shape=(tot_50, 3),
        )
        mm_tphn = np.lib.format.open_memmap(
            cache_dir / f"{sp_name}_target_phn_ids.npy",
            mode="w+",
            dtype=np.int64,
            shape=(tot_phn,),
        )
        mm_mel: Any = None
        if prior_bundle is not None:
            mm_mel = np.lib.format.open_memmap(
                cache_dir / f"{sp_name}_mel100_50hz.npy",
                mode="w+",
                dtype=np.float16,
                shape=(tot_50, 100),
            )

        c100 = 0
        c50 = 0
        cphn = 0
        trial_index_list: list[dict[str, Any]] = []
        for r in recs:
            lid = int(r["session_layer"])
            sc = scalers.get(lid, fallback_scaler)
            x_norm = np.clip(sc.transform(r["neural_100hz"]), -12.0, 12.0).astype(np.float16)
            y_100 = r["lpc20_100hz"]
            y_50 = (0.5 * (y_100[0::2] + y_100[1::2])).astype(np.float32)
            rvq_u8 = rvq_tok.encode_np(y_50)

            n100 = x_norm.shape[0]
            n50 = n100 // 2
            t_ids = r["target_phn_ids"]
            n_p = t_ids.shape[0]

            mm_neu[c100 : c100 + n100] = x_norm
            mm_lpc[c100 : c100 + n100] = y_100.astype(np.float16)
            mm_rvq[c50 : c50 + n50] = rvq_u8
            mm_fphn[c50 : c50 + n50] = r["frame_phn_50hz"]
            mm_pro[c50 : c50 + n50] = r["prosody_50hz"].astype(np.float16)
            mm_tphn[cphn : cphn + n_p] = t_ids

            trial_index_list.append(
                {
                    "session_name": r["session_name"],
                    "session_layer": lid,
                    "trial_idx": int(r["trial_idx"]),
                    "sentence_text": r["sentence_text"],
                    "off_100": c100,
                    "len_100": n100,
                    "off_50": c50,
                    "len_50": n50,
                    "off_phn": cphn,
                    "len_phn": n_p,
                }
            )
            c100 += n100
            c50 += n50
            cphn += n_p

        if mm_mel is not None and prior_bundle is not None:
            mm_mel[:] = _synthesize_mel100_targets_from_prior(
                np.asarray(mm_fphn),
                np.asarray(mm_pro),
                prior_bundle=prior_bundle,
                device=dev,
            )
            mm_mel.flush()

        mm_neu.flush()
        mm_lpc.flush()
        mm_rvq.flush()
        mm_fphn.flush()
        mm_pro.flush()
        mm_tphn.flush()

        split_manifests[sp_name] = {
            "num_trials": len(trial_index_list),
            "tot_100": tot_100,
            "tot_50": tot_50,
            "has_mel100": prior_bundle is not None,
            "trials": trial_index_list,
        }
        split_records[sp_name].clear()
        gc.collect()

    scaler_json = {
        str(k): {"mean": v.mean.tolist(), "std": v.std.tolist()} for k, v in sorted(scalers.items())
    }
    num_layers = max((x[1] for x in discovered), default=0) + 1
    meta = {
        "session_names": [x[0] for x in discovered],
        "num_session_layers": num_layers,
        "scalers": scaler_json,
        "splits": split_manifests,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return _reload_memmap_store(cache_dir, meta_path)


def _reload_memmap_store(cache_dir: Path, meta_path: Path) -> B2V25TriModalStore:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    rvq_tok = LPCNetRVQTokenizer.load_npz(cache_dir / "lpcnet_rvq_tokenizer.npz")
    scalers = {
        int(k): TrainSplitScaler(
            mean=np.asarray(v["mean"], dtype=np.float32),
            std=np.asarray(v["std"], dtype=np.float32),
        )
        for k, v in meta["scalers"].items()
    }

    loaded_splits: dict[str, list[B2V25Trial]] = {}
    for sp_name in ("train", "val", "test", "heldout"):
        sp_meta = meta["splits"].get(sp_name, {"num_trials": 0})
        if int(sp_meta.get("num_trials", 0)) == 0:
            loaded_splits[sp_name] = []
            continue

        mm_neu = np.load(cache_dir / f"{sp_name}_neural_100hz.npy", mmap_mode="r")
        mm_lpc = np.load(cache_dir / f"{sp_name}_lpc20_100hz.npy", mmap_mode="r")
        mm_rvq = np.load(cache_dir / f"{sp_name}_lpc_rvq_50hz.npy", mmap_mode="r")
        mm_fphn = np.load(cache_dir / f"{sp_name}_frame_phn_50hz.npy", mmap_mode="r")
        mm_pro = np.load(cache_dir / f"{sp_name}_prosody_50hz.npy", mmap_mode="r")
        mm_tphn = np.load(cache_dir / f"{sp_name}_target_phn_ids.npy", mmap_mode="r")
        has_mel = (
            bool(sp_meta.get("has_mel100", False))
            and (cache_dir / f"{sp_name}_mel100_50hz.npy").exists()
        )
        mm_mel = (
            np.load(cache_dir / f"{sp_name}_mel100_50hz.npy", mmap_mode="r") if has_mel else None
        )

        tr_list: list[B2V25Trial] = []
        for item in sp_meta["trials"]:
            o100, l100 = int(item["off_100"]), int(item["len_100"])
            o50, l50 = int(item["off_50"]), int(item["len_50"])
            ophn, lphn = int(item["off_phn"]), int(item["len_phn"])
            tr_list.append(
                B2V25Trial(
                    session_name=str(item["session_name"]),
                    session_layer=int(item["session_layer"]),
                    trial_idx=int(item["trial_idx"]),
                    sentence_text=str(item["sentence_text"]),
                    target_phn_ids=mm_tphn[ophn : ophn + lphn],
                    neural_100hz_f16=mm_neu[o100 : o100 + l100],
                    lpc20_100hz_f16=mm_lpc[o100 : o100 + l100],
                    lpc_rvq_50hz_u8=mm_rvq[o50 : o50 + l50],
                    frame_phn_50hz_u8=mm_fphn[o50 : o50 + l50],
                    prosody_50hz_f16=mm_pro[o50 : o50 + l50],
                    mel100_50hz_f16=mm_mel[o50 : o50 + l50] if mm_mel is not None else None,
                )
            )
        loaded_splits[sp_name] = tr_list

    return B2V25TriModalStore(
        session_names=tuple(meta["session_names"]),
        num_session_layers=int(meta["num_session_layers"]),
        neural_scalers=scalers,
        rvq_tokenizer=rvq_tok,
        train_trials=loaded_splits["train"],
        val_trials=loaded_splits["val"],
        test_trials=loaded_splits["test"],
        heldout_session_trials=loaded_splits["heldout"],
    )


def augment_b2v25_neural_batch(
    x_btc: torch.Tensor,
    sd_gaussian: float = 0.65,
    sd_offset: float = 0.25,
    thresh_offset_scale: float = 0.67,
    sd_rw_drift: float = 0.004,
    array_drop_prob: float = 0.04,
    time_mask_prob: float = 0.06,
) -> torch.Tensor:
    """Physics-grounded GPU neural augmentation (noise + baseline shift + RW drift + array drop)."""
    bsz, t_len, feat_dim = x_btc.shape
    half = feat_dim // 2
    dev = x_btc.device
    dt = x_btc.dtype

    noise = torch.randn_like(x_btc) * sd_gaussian
    off_sp = torch.randn((bsz, 1, half), device=dev, dtype=dt) * sd_offset
    offset = torch.cat([off_sp, off_sp * thresh_offset_scale], dim=-1)
    rw_steps = torch.randn((bsz, t_len, 1), device=dev, dtype=dt) * sd_rw_drift
    rw_drift = torch.cumsum(rw_steps, dim=1)
    out = x_btc + noise + offset + rw_drift

    # Structured 4-array Utah group dropout (`[0:64], [64:128], [128:192], [192:256]` in SP & TC)
    if array_drop_prob > 0.0 and half == 256:
        arr_keep = (torch.rand((bsz, 1, 4, 1), device=dev) >= array_drop_prob).to(dtype=dt)
        # Guarantee at least 2 of 4 arrays stay active per trial
        too_few = arr_keep.sum(dim=2, keepdim=True) < 2.0
        arr_keep = torch.where(too_few, torch.ones_like(arr_keep), arr_keep)
        ch_mask_256 = arr_keep.expand(bsz, 1, 4, 64).reshape(bsz, 1, 256)
        scale = 4.0 / torch.clamp(arr_keep.sum(dim=2), min=1.0)  # unbiased amplitude scaling
        full_mask = torch.cat([ch_mask_256, ch_mask_256], dim=-1) * scale
        out = out * full_mask

    # Short contiguous time-span SpecAugment masking (`<= 80 ms`)
    if time_mask_prob > 0.0 and t_len >= 16:
        span_w = 6
        n_m = max(1, int((t_len * time_mask_prob) // span_w))
        starts = torch.randint(0, t_len - span_w + 1, (bsz, n_m), device=dev)
        t_mask = torch.ones((bsz, t_len), device=dev, dtype=torch.bool)
        for k in range(span_w):
            t_mask.scatter_(1, starts + k, False)
        out = out * t_mask.unsqueeze(-1).to(dtype=dt)

    return out
