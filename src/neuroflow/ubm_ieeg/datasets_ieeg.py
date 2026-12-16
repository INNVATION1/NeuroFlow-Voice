"""Zero-Leakage Clinical `iEEG` (`ECoG` & `3D-sEEG`) Speech Stores for `v5 × Universal Brain`.

Unifies three 100% open-access (`CC-BY 4.0`), zero-pretraining-overlap clinical intracranial speech
production datasets into a dual-track representation:
  - **Track UBM (`500 Hz` continuous field potentials)**: `0.1–200 Hz` causal IIR bandpass +
    `50/60 Hz` notch, resampled to `500 Hz`, robust-scaled (`median` / `IQR`) **strictly on the
    chronological `train` split** and clamped to `[-20, 20]`, paired with `3D` electrode positions
    in `Universal Brain` head-meter units (`mm * 1e-3 * 4.348`).
  - **Track Causal Student (`50 Hz` / `20 ms` strictly causal multi-band)**: `CausalIEEGExtractor`
    (`70–105 Hz` HG1 + `105–150 Hz` HG2 + `0.5–22 Hz` LMP), standardized strictly on `train` via
    `TrainSplitScaler`, paired with `(N_ch_causal, 4)` coordinates `[x_norm, y_norm, z_norm, sub]`
    and aligned `NeuroFlow-Voice v5` (`LibriTTS-R 100h`) `100-bin Mel`, `[f0, energy, vad]`, and
    `41`-class `B2T` ARPAbet targets.
"""

from __future__ import annotations

import csv
import json
import math
import re
import unicodedata
import urllib.request
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any

import cmudict
import h5py
import numpy as np
import numpy.typing as npt
import scipy.io
import scipy.signal

from neuroflow.config import StoragePaths
from neuroflow.dsp import (
    CausalIEEGConfig,
    CausalIEEGExtractor,
    TrainSplitScaler,
    build_ecog_2d_grid_bipolar_pairs,
    build_seeg_bipolar_pairs,
)
from neuroflow.eval import extract_f0_and_energy_50hz
from neuroflow.sappi import B2T_SIL_ID
from neuroflow.sappi.lexicon_p2g import PHONEME_STR_TO_B2T_ID
from neuroflow.v5_plan_a.intelligibility_loss import MelPhonemeIntelligibilityHead
from neuroflow.vocoder import SAMPLES_PER_50HZ_FRAME, VocosMelSpace

Float32Array = npt.NDArray[np.float32]
Float16Array = npt.NDArray[np.float16]
Int64Array = npt.NDArray[np.int64]

UBM_IEEG_FS_HZ: int = 500
UBM_POSITION_FACTOR_MM_TO_SCALED_M: float = 1.0e-3 * 4.348
ALL_DUTCH_IDS: tuple[str, ...] = tuple(f"sub-{i:02d}" for i in range(1, 11))
DUTCH_HELDOUT_IDS: tuple[str, ...] = ("sub-03", "sub-08")
ALL_BOUCHARD_IDS: tuple[str, ...] = ("EC2", "EC9", "GP31", "GP33")

# Bouchard et al. (Nature 2013) consonant-vowel syllable spelling -> ARPAbet (B2T phoneme set)
BOUCHARD_CONSONANT_ARPABET: dict[str, str] = {
    "b": "B",
    "ch": "CH",
    "d": "D",
    "dh": "DH",
    "f": "F",
    "g": "G",
    "h": "HH",
    "j": "JH",
    "k": "K",
    "l": "L",
    "m": "M",
    "n": "N",
    "p": "P",
    "r": "R",
    "s": "S",
    "sh": "SH",
    "t": "T",
    "th": "TH",
    "v": "V",
    "w": "W",
    "y": "Y",
    "z": "Z",
}
BOUCHARD_VOWEL_ARPABET: dict[str, str] = {"aa": "AA", "ah": "AA", "ee": "IY", "oo": "UW"}
BOUCHARD_OFF_DESIGN_ARPABET: dict[str, tuple[str, ...]] = {
    "ha": ("HH", "AA"),
    "ya": ("Y", "AA"),
    "she": ("SH", "IY"),
    "kay": ("K", "EY"),
    "skee": ("S", "K", "IY"),
}

_LETTER_FALLBACK_ARPABET: dict[str, str] = {
    "a": "AE",
    "b": "B",
    "c": "K",
    "d": "D",
    "e": "EH",
    "f": "F",
    "g": "G",
    "h": "HH",
    "i": "IH",
    "j": "JH",
    "k": "K",
    "l": "L",
    "m": "M",
    "n": "N",
    "o": "AA",
    "p": "P",
    "q": "K",
    "r": "R",
    "s": "S",
    "t": "T",
    "u": "AH",
    "v": "V",
    "w": "W",
    "x": "K",
    "y": "Y",
    "z": "Z",
}

# Deterministic Dutch orthography -> closest shared B2T ARPAbet (`1..39`) mappings
_DUTCH_QUADGRAPH_ARPABET: dict[str, tuple[str, ...]] = {
    "eeuw": ("EY", "UW"),
    "ieuw": ("IY", "UW"),
    "isch": ("IY", "S"),
}
_DUTCH_TRIGRAPH_ARPABET: dict[str, tuple[str, ...]] = {
    "sch": ("S", "HH"),
    "aai": ("AA", "Y"),
    "ooi": ("OW", "Y"),
    "oei": ("UW", "Y"),
    "ouw": ("AW",),
    "auw": ("AW",),
    "ieu": ("IY", "UW"),
    "eeu": ("EY", "UW"),
}
_DUTCH_DIGRAPH_ARPABET: dict[str, tuple[str, ...]] = {
    "sj": ("SH",),
    "tj": ("CH",),
    "dj": ("JH",),
    "ch": ("HH",),
    "ng": ("NG",),
    "nk": ("NG", "K"),
    "ph": ("F",),
    "qu": ("K", "W"),
    "th": ("T",),
    "ck": ("K",),
    "aa": ("AA",),
    "ee": ("EY",),
    "ie": ("IY",),
    "oo": ("OW",),
    "oe": ("UW",),
    "uu": ("UW",),
    "ui": ("OY",),
    "eu": ("ER",),
    "ij": ("AY",),
    "ei": ("AY",),
    "ou": ("AW",),
    "au": ("AW",),
}
_DUTCH_LETTER_ARPABET: dict[str, tuple[str, ...]] = {
    "a": ("AA",),
    "b": ("B",),
    "c": ("K",),
    "d": ("D",),
    "e": ("EH",),
    "f": ("F",),
    "g": ("G",),
    "h": ("HH",),
    "i": ("IH",),
    "j": ("Y",),
    "k": ("K",),
    "l": ("L",),
    "m": ("M",),
    "n": ("N",),
    "o": ("AO",),
    "p": ("P",),
    "q": ("K",),
    "r": ("R",),
    "s": ("S",),
    "t": ("T",),
    "u": ("UH",),
    "v": ("V",),
    "w": ("W",),
    "x": ("K", "S"),
    "y": ("IY",),
    "z": ("Z",),
}


@dataclass(frozen=True, slots=True)
class TrainRobustScaler:
    """Per-channel `RobustScaler` (`median` & `IQR`, clamped `[-20, 20]`) fit on `train`."""

    median: Float32Array  # (N_ch,)
    iqr: Float32Array  # (N_ch,)
    clamp_val: float = 20.0

    @classmethod
    def fit(cls, x_ct_list: list[Float32Array], clamp_val: float = 20.0) -> TrainRobustScaler:
        """Fit per-channel median and IQR `(Q75 - Q25)` across `(N_ch, T_i)` `train` segments."""
        cat = np.concatenate(x_ct_list, axis=1)  # (N_ch, T_total)
        med = np.median(cat, axis=1).astype(np.float32)
        q75 = np.percentile(cat, 75.0, axis=1).astype(np.float32)
        q25 = np.percentile(cat, 25.0, axis=1).astype(np.float32)
        iqr = np.maximum(q75 - q25, 1.0e-5).astype(np.float32)
        return cls(median=med, iqr=iqr, clamp_val=clamp_val)

    def transform_ct(self, x_ct: Float32Array) -> Float32Array:
        z = (x_ct - self.median[:, None]) / self.iqr[:, None]
        res: Float32Array = np.clip(z, -self.clamp_val, self.clamp_val).astype(np.float32)
        return res


@dataclass(frozen=True, slots=True)
class IEEGSpeechTrial:
    """Unified dual-track (`500 Hz` UBM + `50 Hz` causal student) intracranial speech trial."""

    trial_id: str
    dataset: str
    subject_id: str
    session_id: str
    split: str  # "train" | "val" | "test" | "drift_calib" | "drift_eval"
    text: str
    phoneme_ids_ctc: Int64Array  # (L_phn,) values in 1..39
    frame_phn_50hz: Int64Array  # (T_50,) values in 0..40 (40 = SIL)
    ieeg_500hz_f16: Float16Array  # (N_ch_raw, T_500) train-only robust-scaled & clamped
    causal_50hz_f16: Float16Array  # (T_50, C_causal) train-only z-scored causal subbands
    prosody_50hz: Float32Array  # (T_50, 3): [delta_log_f0, norm_energy, vad]
    mel_norm_50hz_f16: Float16Array | None = None  # (T_50, 100) in v5 100h Mel prior space
    cv_transition_frame_50hz: int = -1  # exact C->V boundary frame when annotated (Bouchard)


@dataclass(frozen=True, slots=True)
class IEEGDatasetSuite:
    """Zero-leakage train/val/test (+ optional chronic drift) suite for one clinical task."""

    suite_name: str
    dataset: str
    subject_id: str
    n_raw_channels: int
    n_causal_channels: int
    ubm_channel_positions: Float32Array  # (N_ch_raw, 3) in meters * 4.348
    student_coords_n4: Float32Array  # (C_causal, 4) normalized [-1, 1] + subband_id
    channel_valid_mask: npt.NDArray[np.bool_]  # (N_ch_raw,)
    train_trials: tuple[IEEGSpeechTrial, ...]
    val_trials: tuple[IEEGSpeechTrial, ...]
    test_trials: tuple[IEEGSpeechTrial, ...]
    drift_calib_trials: tuple[IEEGSpeechTrial, ...] = ()
    drift_eval_trials: tuple[IEEGSpeechTrial, ...] = ()
    lexicon_words: tuple[str, ...] = ()
    coordinate_space: str = "unspecified_3d_mm"
    bipolar_topology: str = "seeg_1d_shaft_adjacent"
    ubm_rob_median: Float32Array | None = None
    ubm_rob_iqr: Float32Array | None = None


@lru_cache(maxsize=1)
def _cmudict_map() -> dict[str, list[list[str]]]:
    raw: dict[str, list[list[str]]] = cmudict.dict()
    return raw


def english_text_to_b2t_phonemes(text: str) -> Int64Array:
    """Convert English word/phrase to `1..39` B2T ARPAbet phoneme IDs (with OOV fallback)."""
    cmu = _cmudict_map()
    tokens = re.findall(r"[a-zA-Z']+", text.lower())
    ids: list[int] = []
    for word in tokens:
        clean = word.strip("'")
        if not clean:
            continue
        prons = cmu.get(clean)
        if prons:
            for p_raw in prons[0]:
                base = re.sub(r"\d+$", "", p_raw.upper())
                pid = PHONEME_STR_TO_B2T_ID.get(base)
                if pid is not None and 0 < pid < B2T_SIL_ID:
                    ids.append(int(pid))
        else:
            prev_pid = -1
            for ch in clean:
                arp = _LETTER_FALLBACK_ARPABET.get(ch)
                if arp is not None:
                    pid = PHONEME_STR_TO_B2T_ID[arp]
                    if pid != prev_pid:
                        ids.append(int(pid))
                        prev_pid = pid
    if not ids:
        ids = [int(PHONEME_STR_TO_B2T_ID["AH"])]
    return np.asarray(ids, dtype=np.int64)


def dutch_word_to_b2t_phonemes(text: str) -> Int64Array:
    """Deterministically map Dutch text to closest shared B2T ARPAbet IDs (`1..39`).

    Avoids English acoustic Mel-judge frame-argmax jitter on Dutch-iBIDS words by matching
    canonical Dutch multi-grapheme sequences (`sch, sj, ch, ng, nk, aa, ee, ie, oo, oe, uu, ui,
    eu, ij, ei, ou, au, ...`) and single letters greedily left-to-right.
    """
    pre = text.lower().replace("ç", "s")
    norm = unicodedata.normalize("NFKD", pre)
    ascii_text = "".join(ch for ch in norm if not unicodedata.combining(ch))
    tokens = re.findall(r"[a-z]+", ascii_text)

    ids: list[int] = []
    for word in tokens:
        i = 0
        n = len(word)
        prev_pid = -1
        while i < n:
            matched: tuple[str, ...] | None = None
            step = 1
            if i + 4 <= n and word[i : i + 4] in _DUTCH_QUADGRAPH_ARPABET:
                matched = _DUTCH_QUADGRAPH_ARPABET[word[i : i + 4]]
                step = 4
            elif i + 3 <= n and word[i : i + 3] in _DUTCH_TRIGRAPH_ARPABET:
                matched = _DUTCH_TRIGRAPH_ARPABET[word[i : i + 3]]
                step = 3
            elif i + 2 <= n and word[i : i + 2] in _DUTCH_DIGRAPH_ARPABET:
                matched = _DUTCH_DIGRAPH_ARPABET[word[i : i + 2]]
                step = 2
            else:
                ch = word[i]
                if ch == "c" and (i + 1 < n) and word[i + 1] in ("e", "i", "y"):
                    matched = ("S",)
                else:
                    matched = _DUTCH_LETTER_ARPABET.get(ch)
                step = 1

            if matched is not None:
                for arp in matched:
                    pid = PHONEME_STR_TO_B2T_ID.get(arp)
                    if pid is not None and 0 < pid < B2T_SIL_ID and pid != prev_pid:
                        ids.append(int(pid))
                        prev_pid = int(pid)
            i += step

    if not ids:
        ids = [int(PHONEME_STR_TO_B2T_ID["AH"])]
    return np.asarray(ids, dtype=np.int64)


def _resample_1d_or_2d_time_last(x: Float32Array, orig_sr: int, target_sr: int) -> Float32Array:
    if orig_sr == target_sr:
        return x.astype(np.float32, copy=False)
    frac = Fraction(int(target_sr), int(orig_sr)).limit_denominator(64)
    out = scipy.signal.resample_poly(x, frac.numerator, frac.denominator, axis=-1)
    return np.asarray(out, dtype=np.float32)


def _process_ieeg_streaming_chunks(
    dsp_ext: CausalIEEGExtractor,
    raw_tc: Float32Array,
    chunk_samples: int = 65536,
) -> Float32Array:
    """Run stateful `CausalIEEGExtractor` in bounded-memory chunks (`< 200 MB` on 256-ch ECoG)."""
    n_tot = int(raw_tc.shape[0])
    if n_tot == 0:
        return np.zeros((0, dsp_ext.output_dim), dtype=np.float32)
    outs: list[Float32Array] = []
    for s0 in range(0, n_tot, chunk_samples):
        sl = np.ascontiguousarray(raw_tc[s0 : s0 + chunk_samples], dtype=np.float32)
        chunk_out = dsp_ext.process_chunk(sl)
        if chunk_out.shape[0] > 0:
            outs.append(chunk_out)
    if not outs:
        return np.zeros((0, dsp_ext.output_dim), dtype=np.float32)
    return np.concatenate(outs, axis=0).astype(np.float32, copy=False)


def causal_preprocess_ubm_500hz_unscaled(
    raw_ct_uv: Float32Array,
    fs_hz: float,
    ch_chunk: int = 32,
) -> Float32Array:
    """Strictly causal (`sosfilt`, zero lookahead) `0.1–200 Hz` + notch -> `500 Hz` `(C, T)`."""
    fs = max(250.0, float(fs_hz))
    nyq = 0.5 * fs
    hi = min(200.0, 0.45 * fs)
    sos_list: list[npt.NDArray[np.float64]] = [
        scipy.signal.butter(
            4, [max(0.1 / nyq, 1.0e-4), min(hi / nyq, 0.98)], btype="bandpass", output="sos"
        )
    ]
    for f_notch in (50.0, 60.0):
        if f_notch < 0.46 * fs:
            b_n, a_n = scipy.signal.iirnotch(f_notch, Q=30.0, fs=fs)
            sos_list.append(scipy.signal.tf2sos(b_n, a_n))
    sos_all = np.vstack(sos_list)

    n_ch, n_samp = int(raw_ct_uv.shape[0]), int(raw_ct_uv.shape[1])
    if n_samp == 0:
        return np.zeros((n_ch, 0), dtype=np.float32)
    step = fs / float(UBM_IEEG_FS_HZ)
    n_500 = max(1, int((n_samp - 1) / step) + 1)
    pos = np.arange(n_500, dtype=np.float64) * step
    i0 = np.clip(np.floor(pos).astype(np.int64), 0, n_samp - 1)
    i1 = np.minimum(i0 + 1, n_samp - 1)
    w1 = (pos - i0.astype(np.float64)).astype(np.float32)[None, :]
    w0 = 1.0 - w1

    out_500 = np.zeros((n_ch, n_500), dtype=np.float32)
    for c0 in range(0, n_ch, ch_chunk):
        c1 = min(n_ch, c0 + ch_chunk)
        y_blk = scipy.signal.sosfilt(sos_all, raw_ct_uv[c0:c1].astype(np.float64), axis=-1)
        y_f32 = np.nan_to_num(y_blk.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        out_500[c0:c1] = w0 * y_f32[:, i0] + w1 * y_f32[:, i1]
    return out_500


def _build_bipolar_coords_from_xyz_mm(
    xyz_mm: Float32Array,
    bipolar_pairs: list[tuple[int, int, str]],
) -> Float32Array:
    n_bip = len(bipolar_pairs)
    stu_n4 = np.zeros((3 * n_bip, 4), dtype=np.float32)
    for b_i, (i_p, i_m, _) in enumerate(bipolar_pairs):
        mid = 0.5 * (xyz_mm[i_p] + xyz_mm[i_m])
        xyz_n = np.clip(mid / 75.0, -1.25, 1.25)
        for sub_id in range(3):
            stu_n4[sub_id * n_bip + b_i, :3] = xyz_n
            stu_n4[sub_id * n_bip + b_i, 3] = float(sub_id)
    return stu_n4


def _build_angrick_128ch_anatomical_coords() -> tuple[
    tuple[str, ...], Float32Array, Float32Array
]:
    """Return `(grid_ch_names, ubm_pos_128x3, student_coords_378x4)` for two `8x8` grids."""
    centers_mm = ((-56.0, -8.0, 28.0), (-46.0, -18.0, 54.0))
    xyz_mm = np.zeros((128, 3), dtype=np.float32)
    grid_names: list[str] = []
    idx = 0
    for g_idx, (cx, cy, cz) in enumerate(centers_mm, start=1):
        for r in range(8):
            for c in range(8):
                xyz_mm[idx, 0] = cx
                xyz_mm[idx, 1] = cy + (float(r) - 3.5) * 4.0
                xyz_mm[idx, 2] = cz + (float(c) - 3.5) * 4.0
                grid_names.append(f"GA{idx + 1}" if g_idx == 1 else f"GB{idx - 63}")
                idx += 1
    ch_tuple = tuple(grid_names)
    ubm_pos = (xyz_mm * UBM_POSITION_FACTOR_MM_TO_SCALED_M).astype(np.float32)
    bip_pairs = build_ecog_2d_grid_bipolar_pairs(
        8,
        8,
        n_grids=2,
        grid_prefixes=("GA", "GB"),
        extra_orthogonal_pair_per_grid=False,
    )
    stu_n4 = _build_bipolar_coords_from_xyz_mm(xyz_mm, bip_pairs)
    return ch_tuple, ubm_pos, stu_n4


def _build_frame_phonemes_from_span(
    phn_ids: Int64Array,
    t_50: int,
    speech_start_50: int,
    speech_end_50: int,
) -> Int64Array:
    """Assign `SIL (40)` outside `[speech_start_50, speech_end_50)` and uniform ARPAbet inside."""
    frames = np.full((t_50,), B2T_SIL_ID, dtype=np.int64)
    s0 = max(0, min(t_50 - 1, speech_start_50))
    s1 = max(s0 + 1, min(t_50, speech_end_50))
    n_sp = s1 - s0
    n_p = int(len(phn_ids))
    if n_p <= 0 or n_sp <= 0:
        return frames
    for f_idx in range(n_sp):
        p_i = min(n_p - 1, int((f_idx * n_p) // n_sp))
        frames[s0 + f_idx] = int(phn_ids[p_i])
    return frames


def _http_download_with_resume(url: str, dst: Path, max_retries: int = 5) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        return
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(1, max_retries + 1):
        try:
            existing = tmp.stat().st_size if tmp.exists() else 0
            headers = {"User-Agent": "NeuroFlow-Voice-Research/1.0"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=90) as resp:
                mode = "ab" if (existing > 0 and resp.status == 206) else "wb"
                with tmp.open(mode) as f:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
            tmp.replace(dst)
            return
        except OSError:
            if attempt == max_retries:
                raise


def _walk_osf_folder(api_url: str) -> list[tuple[str, str, int]]:
    """Recursively list `(rel_path, download_url, size_bytes)` from OSF v2 storage API."""
    results: list[tuple[str, str, int]] = []
    next_url: str | None = api_url + ("&page[size]=100" if "?" in api_url else "?page[size]=100")
    while next_url is not None:
        req = urllib.request.Request(
            next_url, headers={"User-Agent": "NeuroFlow-Voice-Research/1.0"}
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        for item in payload.get("data", []):
            attrs = item.get("attributes", {})
            kind = attrs.get("kind")
            mat_path = str(attrs.get("materialized_path") or "").lstrip("/")
            if kind == "folder":
                sub_url = (
                    item.get("relationships", {})
                    .get("files", {})
                    .get("links", {})
                    .get("related", {})
                    .get("href")
                )
                if isinstance(sub_url, str) and sub_url:
                    # Skip SyllableRepetition in Phase 1 if not needed? Keep all compact files!
                    results.extend(_walk_osf_folder(sub_url))
            elif kind == "file":
                dl_url = item.get("links", {}).get("download")
                sz = int(attrs.get("size") or 0)
                if isinstance(dl_url, str) and dl_url and mat_path:
                    results.append((mat_path, dl_url, sz))
        links = payload.get("links", {})
        nxt = links.get("next") if isinstance(links, dict) else None
        next_url = nxt if isinstance(nxt, str) and nxt else None
    return results


def download_angrick2025_osf(
    raw_root: Path,
    include_tasks: tuple[str, ...] = ("50words", "NGSLSWordReading", "online"),
    max_runs_per_task: int | None = None,
) -> Path:
    """Download `Angrick2025Real` (`https://osf.io/s9juc/`, `CC-BY-4.0`) via OSF v2 JSON API."""
    raw_root.mkdir(parents=True, exist_ok=True)
    sentinel = raw_root / ".osf_s9juc_complete.json"
    existing_tasks: list[str] = []
    existing_num_files = 0
    if sentinel.exists():
        try:
            sent_payload = json.loads(sentinel.read_text(encoding="utf-8"))
            if isinstance(sent_payload, dict):
                raw_tasks = sent_payload.get("tasks", [])
                if isinstance(raw_tasks, list):
                    existing_tasks = [str(t) for t in raw_tasks if str(t)]
                existing_num_files = int(sent_payload.get("num_files", 0) or 0)
        except (OSError, ValueError, TypeError):
            existing_tasks = []
            existing_num_files = 0

    existing_set = set(existing_tasks)
    missing_tasks = tuple(t for t in include_tasks if t not in existing_set)
    if sentinel.exists() and not missing_tasks:
        return raw_root

    active_tasks = missing_tasks if (sentinel.exists() and existing_tasks) else include_tasks
    listing = _walk_osf_folder("https://api.osf.io/v2/nodes/s9juc/files/osfstorage/")
    filtered: list[tuple[str, str, int]] = []
    seen_stems_per_task: dict[str, list[str]] = {}
    for rel_path, dl_url, sz in sorted(listing, key=lambda t: t[0]):
        top = rel_path.split("/", 1)[0]
        if top not in active_tasks:
            continue
        stem = re.sub(r"_trials$", "", str(Path(rel_path).with_suffix("")))
        stems = seen_stems_per_task.setdefault(top, [])
        if stem not in stems:
            if max_runs_per_task is not None and len(stems) >= max_runs_per_task:
                continue
            stems.append(stem)
        filtered.append((rel_path, dl_url, sz))

    total_mb = sum(x[2] for x in filtered) / 1e6
    print(
        f"[Angrick2025 OSF] Downloading {len(filtered)} files ({total_mb:.1f} MB) -> {raw_root}",
        flush=True,
    )
    for idx, (rel_path, dl_url, _) in enumerate(filtered, start=1):
        dst = raw_root / rel_path
        _http_download_with_resume(dl_url, dst)
        if idx % 20 == 0 or idx == len(filtered):
            print(f"  [Angrick2025 OSF] {idx}/{len(filtered)} ready ({rel_path})", flush=True)

    if max_runs_per_task is None:
        merged_tasks = list(dict.fromkeys([*existing_tasks, *include_tasks]))
        sentinel.write_text(
            json.dumps(
                {
                    "num_files": existing_num_files + len(filtered),
                    "tasks": merged_tasks,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return raw_root


def _read_wav_to_24k(wav_path: Path) -> Float32Array:
    import scipy.io.wavfile as wavfile

    sr, data = wavfile.read(str(wav_path))
    if data.ndim > 1:
        data = data[:, 0]
    if np.issubdtype(data.dtype, np.integer):
        max_v = float(np.iinfo(data.dtype).max)
        pcm = data.astype(np.float32) / max(1.0, max_v)
    else:
        pcm = data.astype(np.float32)
    return _resample_1d_or_2d_time_last(pcm, int(sr), 24000)


def _save_suite_cache(cache_dir: Path, suite: IEEGDatasetSuite) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    all_trials = (
        *suite.train_trials,
        *suite.val_trials,
        *suite.test_trials,
        *suite.drift_calib_trials,
        *suite.drift_eval_trials,
    )
    trials_dir = cache_dir / "trials"
    trials_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for idx, tr in enumerate(all_trials):
        fn = f"tr_{idx:05d}.npz"
        save_kw: dict[str, Any] = {
            "phn_ctc": tr.phoneme_ids_ctc,
            "phn_50": tr.frame_phn_50hz,
            "ieeg_500": tr.ieeg_500hz_f16,
            "causal_50": tr.causal_50hz_f16,
            "pro_50": tr.prosody_50hz,
        }
        if tr.mel_norm_50hz_f16 is not None:
            save_kw["mel_50"] = tr.mel_norm_50hz_f16
        np.savez(trials_dir / fn, **save_kw)
        records.append(
            {
                "file": fn,
                "trial_id": tr.trial_id,
                "dataset": tr.dataset,
                "subject_id": tr.subject_id,
                "session_id": tr.session_id,
                "split": tr.split,
                "text": tr.text,
                "has_mel": tr.mel_norm_50hz_f16 is not None,
                "cv_transition_frame_50hz": tr.cv_transition_frame_50hz,
            }
        )
    geo_kw: dict[str, Any] = {
        "ubm_pos": suite.ubm_channel_positions,
        "stu_coords": suite.student_coords_n4,
        "ch_valid": suite.channel_valid_mask,
    }
    if suite.ubm_rob_median is not None:
        geo_kw["ubm_rob_median"] = np.asarray(suite.ubm_rob_median, dtype=np.float32)
    if suite.ubm_rob_iqr is not None:
        geo_kw["ubm_rob_iqr"] = np.asarray(suite.ubm_rob_iqr, dtype=np.float32)
    np.savez(cache_dir / "geometry.npz", **geo_kw)
    manifest = {
        "suite_name": suite.suite_name,
        "dataset": suite.dataset,
        "subject_id": suite.subject_id,
        "n_raw_channels": suite.n_raw_channels,
        "n_causal_channels": suite.n_causal_channels,
        "coordinate_space": suite.coordinate_space,
        "bipolar_topology": suite.bipolar_topology,
        "lexicon_words": list(suite.lexicon_words),
        "trials": records,
    }
    (cache_dir / "suite_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def _load_suite_cache(cache_dir: Path) -> IEEGDatasetSuite:
    manifest = json.loads((cache_dir / "suite_manifest.json").read_text(encoding="utf-8"))
    with np.load(cache_dir / "geometry.npz", allow_pickle=False) as geo:
        ubm_pos = np.asarray(geo["ubm_pos"], dtype=np.float32)
        stu_coords = np.asarray(geo["stu_coords"], dtype=np.float32)
        ch_valid = np.asarray(geo["ch_valid"], dtype=np.bool_)
        ubm_rob_median = (
            np.asarray(geo["ubm_rob_median"], dtype=np.float32)
            if "ubm_rob_median" in geo
            else None
        )
        ubm_rob_iqr = (
            np.asarray(geo["ubm_rob_iqr"], dtype=np.float32) if "ubm_rob_iqr" in geo else None
        )
    buckets: dict[str, list[IEEGSpeechTrial]] = {
        "train": [],
        "val": [],
        "test": [],
        "drift_calib": [],
        "drift_eval": [],
    }
    for rec in manifest["trials"]:
        with np.load(cache_dir / "trials" / rec["file"], allow_pickle=False) as z:
            mel = z["mel_50"] if rec.get("has_mel", False) and "mel_50" in z else None
            tr = IEEGSpeechTrial(
                trial_id=str(rec["trial_id"]),
                dataset=str(rec["dataset"]),
                subject_id=str(rec["subject_id"]),
                session_id=str(rec["session_id"]),
                split=str(rec["split"]),
                text=str(rec["text"]),
                phoneme_ids_ctc=np.asarray(z["phn_ctc"], dtype=np.int64),
                frame_phn_50hz=np.asarray(z["phn_50"], dtype=np.int64),
                ieeg_500hz_f16=np.asarray(z["ieeg_500"], dtype=np.float16),
                causal_50hz_f16=np.asarray(z["causal_50"], dtype=np.float16),
                prosody_50hz=np.asarray(z["pro_50"], dtype=np.float32),
                mel_norm_50hz_f16=np.asarray(mel, dtype=np.float16) if mel is not None else None,
                cv_transition_frame_50hz=int(rec.get("cv_transition_frame_50hz", -1)),
            )
        buckets.setdefault(tr.split, []).append(tr)

    return IEEGDatasetSuite(
        suite_name=str(manifest["suite_name"]),
        dataset=str(manifest["dataset"]),
        subject_id=str(manifest["subject_id"]),
        n_raw_channels=int(manifest["n_raw_channels"]),
        n_causal_channels=int(manifest["n_causal_channels"]),
        ubm_channel_positions=ubm_pos,
        student_coords_n4=stu_coords,
        channel_valid_mask=ch_valid,
        train_trials=tuple(buckets["train"]),
        val_trials=tuple(buckets["val"]),
        test_trials=tuple(buckets["test"]),
        drift_calib_trials=tuple(buckets["drift_calib"]),
        drift_eval_trials=tuple(buckets["drift_eval"]),
        lexicon_words=tuple(str(w) for w in manifest.get("lexicon_words", [])),
        coordinate_space=str(manifest.get("coordinate_space", "unspecified_3d_mm")),
        bipolar_topology=str(manifest.get("bipolar_topology", "seeg_1d_shaft_adjacent")),
        ubm_rob_median=ubm_rob_median,
        ubm_rob_iqr=ubm_rob_iqr,
    )


def build_or_load_angrick2025_suites(
    paths: StoragePaths,
    mel_scaler: TrainSplitScaler,
    *,
    smoke: bool = False,
    force_rebuild: bool = False,
) -> dict[str, IEEGDatasetSuite]:
    """Build or load leak-free `Angrick2025` (`50words` + 17m drift & `NGSLS` 700-word) suites."""
    cache_50w = paths.processed_dir / (
        "ubm_angrick_50words_smoke" if smoke else "ubm_angrick_50words"
    )
    cache_ng = paths.processed_dir / ("ubm_angrick_ngsls_smoke" if smoke else "ubm_angrick_ngsls")
    if (
        not force_rebuild
        and (cache_50w / "suite_manifest.json").exists()
        and (cache_ng / "suite_manifest.json").exists()
    ):
        return {
            "angrick_50words": _load_suite_cache(cache_50w),
            "angrick_ngsls_openvocab": _load_suite_cache(cache_ng),
        }

    raw_root = paths.raw_dir / "angrick2025_s9juc"
    download_angrick2025_osf(
        raw_root,
        include_tasks=("50words", "NGSLSWordReading", "online"),
        max_runs_per_task=4 if smoke else None,
    )
    grid_ch_names, ubm_pos, stu_n4 = _build_angrick_128ch_anatomical_coords()
    angrick_bip_pairs = build_ecog_2d_grid_bipolar_pairs(
        8,
        8,
        n_grids=2,
        grid_prefixes=("GA", "GB"),
        extra_orthogonal_pair_per_grid=False,
    )
    vocos_space = VocosMelSpace(paths=paths, device="cpu", scaler=mel_scaler)

    def _build_task_suite(task_mode: str, trial_sec: float) -> IEEGDatasetSuite:
        t_500 = int(round(trial_sec * UBM_IEEG_FS_HZ))
        t_50 = int(round(trial_sec * 50.0))
        if task_mode == "50words":
            mat_files = sorted((raw_root / "50words").glob("**/*.mat"))
            online_mats = sorted((raw_root / "online").glob("**/*.mat"))
            all_mats = [*(("offline", p) for p in mat_files), *(("online", p) for p in online_mats)]
        else:
            ng_mats = sorted((raw_root / "NGSLSWordReading").glob("**/*.mat"))
            all_mats = [("ngsls", p) for p in ng_mats]

        raw_records: list[dict[str, Any]] = []
        valid_ch_accum = np.ones((128,), dtype=np.bool_)

        # Determine chronological split keys when running smoke subset vs full 10-day corpus
        offline_sessions = sorted({p.parent.name for tag, p in all_mats if tag == "offline"})
        ng_runs = sorted([f"{p.parent.name}/{p.stem}" for tag, p in all_mats if tag == "ngsls"])

        for tag, mat_p in all_mats:
            m = scipy.io.loadmat(str(mat_p), squeeze_me=True, struct_as_record=False)
            params = m["parameters"]
            names = [str(nm) for nm in np.atleast_1d(params.ChannelNames.Value)]
            ecog_idx = [i for i, nm in enumerate(names) if nm.startswith("chan")][:128]
            if len(ecog_idx) < 128:
                continue
            offset = np.asarray(params.SourceChOffset.NumericValue, dtype=np.float32)[
                ecog_idx, None
            ]
            gain = np.asarray(params.SourceChGain.NumericValue, dtype=np.float32)[ecog_idx, None]
            sig_ct = (np.asarray(m["signal"], dtype=np.float32).T[ecog_idx] - offset) * gain
            sfreq = float(params.SamplingRate.NumericValue)

            bads = {str(c) for c in np.atleast_1d(m.get("bad_channels", []))}
            for local_i, orig_i in enumerate(ecog_idx):
                if names[orig_i] in bads:
                    sig_ct[local_i, :] = 0.0
                    valid_ch_accum[local_i] = False

            ubm_500_full = causal_preprocess_ubm_500hz_unscaled(sig_ct, sfreq)
            dsp_ext = CausalIEEGExtractor(
                grid_ch_names,
                cfg=CausalIEEGConfig(srate_hz=sfreq, target_fps_hz=50.0, line_freq_hz=60.0),
                bipolar_pairs=angrick_bip_pairs,
            )
            causal_50_full = _process_ieeg_streaming_chunks(dsp_ext, sig_ct.T)

            wav_p = mat_p.with_suffix(".wav")
            vad_p = mat_p.with_suffix(".vad")
            wav_24k = _read_wav_to_24k(wav_p) if wav_p.exists() else None
            vad_segs: list[tuple[float, float]] = []
            if vad_p.exists():
                with vad_p.open("r", encoding="utf-8") as vf:
                    for line in vf:
                        parts = line.strip().split()
                        if len(parts) >= 3 and int(float(parts[2])) == 1:
                            vad_segs.append((float(parts[0]), float(parts[1])))

            code = np.asarray(m["states"].StimulusCode, dtype=np.int64).reshape(-1)
            stim_arr = np.atleast_2d(params.Stimuli.Value)[0]
            labels = [str(lbl).strip() for lbl in stim_arr]
            change = np.flatnonzero(np.diff(np.r_[0, code, 0]))
            starts, stops = change[:-1], change[1:]
            keep = code[starts] > 0
            starts, stops = starts[keep], stops[keep]

            sess_name = "online_2024_06" if tag == "online" else mat_p.parent.name
            run_stem = mat_p.stem
            run_key = f"{mat_p.parent.name}/{mat_p.stem}"

            # Assign strict chronological split
            if tag == "online":
                base_split = "online_drift"
            elif task_mode == "50words":
                if "2023_01_12" in sess_name or "2023_01_13" in sess_name:
                    base_split = "test"
                elif "2023_01_10" in sess_name:
                    base_split = "val"
                elif len(offline_sessions) >= 3 and sess_name == offline_sessions[-1]:
                    base_split = "test"
                elif len(offline_sessions) >= 3 and sess_name == offline_sessions[-2]:
                    base_split = "val"
                else:
                    base_split = "train"
            else:
                r_idx = ng_runs.index(run_key) if run_key in ng_runs else 0
                n_r = max(1, len(ng_runs))
                if r_idx == n_r - 1 and n_r >= 3:
                    base_split = "test"
                elif r_idx == n_r - 2 and n_r >= 3:
                    base_split = "val"
                else:
                    base_split = "train"

            for tr_i, (s_samp, _e_samp) in enumerate(zip(starts, stops, strict=False)):
                lbl = labels[int(code[s_samp]) - 1].strip()
                if not re.search(r"[a-zA-Z]", lbl) or lbl.upper() in (
                    "SILENCE",
                    "+",
                    "REST",
                    "NAN",
                    "NONE",
                ):
                    continue
                onset_s = float(s_samp) / sfreq
                s_500 = int(round(onset_s * UBM_IEEG_FS_HZ))
                s_50 = int(round(onset_s * 50.0))
                if s_500 + t_500 > ubm_500_full.shape[1] or s_50 + t_50 > causal_50_full.shape[0]:
                    continue

                seg_500 = ubm_500_full[:, s_500 : s_500 + t_500].copy()
                seg_50 = causal_50_full[s_50 : s_50 + t_50, :].copy()
                phn_ctc = english_text_to_b2t_phonemes(lbl)

                # Align speech onset/offset via `.vad` inside `[onset_s, onset_s + trial_sec]`
                sp_s50 = int(round(0.35 * 50.0))
                sp_e50 = int(round(min(trial_sec - 0.25, 1.85) * 50.0))
                for v_s, v_e in vad_segs:
                    if v_e > onset_s + 0.10 and v_s < onset_s + trial_sec - 0.10:
                        sp_s50 = max(0, int(round((v_s - onset_s) * 50.0)))
                        sp_e50 = min(
                            t_50, max(sp_s50 + len(phn_ctc), int(round((v_e - onset_s) * 50.0)))
                        )
                        break
                frame_phn = _build_frame_phonemes_from_span(phn_ctc, t_50, sp_s50, sp_e50)

                mel_seg: Float32Array | None = None
                pro_seg = np.zeros((t_50, 3), dtype=np.float32)
                pro_seg[:, 1] = -1.45
                pro_seg[sp_s50:sp_e50, 1] = 0.35
                pro_seg[sp_s50:sp_e50, 2] = 1.0
                if wav_24k is not None:
                    s_24k = int(round(onset_s * 24000.0))
                    n_24k = t_50 * SAMPLES_PER_50HZ_FRAME
                    if s_24k + n_24k <= len(wav_24k):
                        w_clip = wav_24k[s_24k : s_24k + n_24k]
                        mel_raw = vocos_space.encode_waveform_50hz(w_clip, normalize=True)[:t_50]
                        if mel_raw.shape[0] == t_50:
                            mel_seg = mel_raw.astype(np.float32)
                        f0_50, en_50, vad_50 = extract_f0_and_energy_50hz(w_clip, sample_rate=24000)
                        if len(f0_50) >= t_50:
                            pro_seg[:, 0] = np.clip(f0_50[:t_50], -3.5, 3.5)
                            pro_seg[:, 1] = np.clip(en_50[:t_50], -5.0, 5.0)
                            pro_seg[:, 2] = np.clip(vad_50[:t_50], 0.0, 1.0)

                raw_records.append(
                    {
                        "trial_id": f"{task_mode}_{sess_name}_{run_stem}_{tr_i:03d}",
                        "session_id": sess_name,
                        "base_split": base_split,
                        "text": lbl.lower(),
                        "phn_ctc": phn_ctc,
                        "frame_phn": frame_phn,
                        "ubm_500": seg_500,
                        "causal_50": seg_50,
                        "pro_50": pro_seg,
                        "mel_50": mel_seg,
                    }
                )

        # Split online_drift chronologically 50/50 into drift_calib and drift_eval
        drift_recs = [r for r in raw_records if r["base_split"] == "online_drift"]
        mid_d = len(drift_recs) // 2
        for idx_d, r in enumerate(drift_recs):
            r["split"] = "drift_calib" if idx_d < mid_d else "drift_eval"
        for r in raw_records:
            if r["base_split"] != "online_drift":
                r["split"] = r["base_split"]

        # Guarantee non-empty chronological 70/15/15 `train/val/test` if `<3` sessions/blocks exist
        non_drift = [r for r in raw_records if r["base_split"] != "online_drift"]
        present_splits = {str(r["split"]) for r in non_drift}
        if len(non_drift) >= 6 and not {"train", "val", "test"}.issubset(present_splits):
            n_nd = len(non_drift)
            i_tr = max(1, int(round(n_nd * 0.70)))
            i_va = max(i_tr + 1, min(n_nd - 1, i_tr + max(1, int(round(n_nd * 0.15)))))
            for idx_nd, rec_nd in enumerate(non_drift):
                if idx_nd < i_tr:
                    rec_nd["split"] = "train"
                elif idx_nd < i_va:
                    rec_nd["split"] = "val"
                else:
                    rec_nd["split"] = "test"

        # Fit scalers STRICTLY on `train` split (`0.0` leakage into val, test, or drift!)
        train_recs = [r for r in raw_records if r["split"] == "train"]
        if not train_recs:
            raise RuntimeError(f"No train trials parsed for Angrick2025 {task_mode}!")
        rob_scaler = TrainRobustScaler.fit([r["ubm_500"] for r in train_recs])
        stu_scaler = TrainSplitScaler.fit(
            np.concatenate([r["causal_50"] for r in train_recs], axis=0)
        )

        buckets: dict[str, list[IEEGSpeechTrial]] = {
            "train": [],
            "val": [],
            "test": [],
            "drift_calib": [],
            "drift_eval": [],
        }
        vocab_set: set[str] = set()
        for r in raw_records:
            sp = str(r["split"])
            vocab_set.add(str(r["text"]))
            u_norm = rob_scaler.transform_ct(r["ubm_500"]).astype(np.float16)
            c_norm = stu_scaler.transform(r["causal_50"]).astype(np.float16)
            m_f16 = r["mel_50"].astype(np.float16) if r["mel_50"] is not None else None
            buckets[sp].append(
                IEEGSpeechTrial(
                    trial_id=str(r["trial_id"]),
                    dataset="Angrick2025Real",
                    subject_id="corticom_als01",
                    session_id=str(r["session_id"]),
                    split=sp,
                    text=str(r["text"]),
                    phoneme_ids_ctc=r["phn_ctc"],
                    frame_phn_50hz=r["frame_phn"],
                    ieeg_500hz_f16=u_norm,
                    causal_50hz_f16=c_norm,
                    prosody_50hz=r["pro_50"],
                    mel_norm_50hz_f16=m_f16,
                )
            )

        return IEEGDatasetSuite(
            suite_name=f"angrick_{task_mode}",
            dataset="Angrick2025Real",
            subject_id="corticom_als01",
            n_raw_channels=128,
            n_causal_channels=int(stu_n4.shape[0]),
            ubm_channel_positions=ubm_pos,
            student_coords_n4=stu_n4,
            channel_valid_mask=valid_ch_accum,
            train_trials=tuple(buckets["train"]),
            val_trials=tuple(buckets["val"]),
            test_trials=tuple(buckets["test"]),
            drift_calib_trials=tuple(buckets["drift_calib"]),
            drift_eval_trials=tuple(buckets["drift_eval"]),
            lexicon_words=tuple(sorted(vocab_set)),
            coordinate_space="planar_2x8x8_cortical_template_mm",
            bipolar_topology="ecog_2d_grid_4mm_adjacent",
            ubm_rob_median=rob_scaler.median,
            ubm_rob_iqr=rob_scaler.iqr,
        )

    s_50w = _build_task_suite("50words", trial_sec=3.0)
    s_ng = _build_task_suite("NGSLSWordReading", trial_sec=2.5)
    _save_suite_cache(cache_50w, s_50w)
    _save_suite_cache(cache_ng, s_ng)
    return {
        "angrick_50words": s_50w,
        "angrick_ngsls_openvocab": s_ng,
    }


def _syllable_or_text_to_b2t_phonemes(label: str) -> Int64Array:
    """Map CV syllable stimuli via `_bouchard_syllable_to_arpabet` first, else CMUdict/fallback."""
    arp_seq = _bouchard_syllable_to_arpabet(label)
    if arp_seq is not None:
        ids = [
            int(PHONEME_STR_TO_B2T_ID[p])
            for p in arp_seq
            if p in PHONEME_STR_TO_B2T_ID and 0 < PHONEME_STR_TO_B2T_ID[p] < B2T_SIL_ID
        ]
        if ids:
            return np.asarray(ids, dtype=np.int64)
    return english_text_to_b2t_phonemes(label)


def build_or_load_angrick2025_syllables_suite(
    paths: StoragePaths,
    mel_scaler: TrainSplitScaler,
    *,
    smoke: bool = False,
    force_rebuild: bool = False,
) -> IEEGDatasetSuite:
    """Build or load leak-free `Angrick2025` `SyllableRepetition` (`128-ch` ALS ECoG) suite."""
    cache_syl = paths.processed_dir / (
        "ubm_angrick_syllables_smoke" if smoke else "ubm_angrick_syllables"
    )
    if not force_rebuild and (cache_syl / "suite_manifest.json").exists():
        return _load_suite_cache(cache_syl)

    raw_root = paths.raw_dir / "angrick2025_s9juc"
    download_angrick2025_osf(
        raw_root,
        include_tasks=("SyllableRepetition",),
        max_runs_per_task=4 if smoke else None,
    )
    grid_ch_names, ubm_pos, stu_n4 = _build_angrick_128ch_anatomical_coords()
    angrick_bip_pairs = build_ecog_2d_grid_bipolar_pairs(
        8,
        8,
        n_grids=2,
        grid_prefixes=("GA", "GB"),
        extra_orthogonal_pair_per_grid=False,
    )
    vocos_space: VocosMelSpace | None = None

    trial_sec = 2.0
    t_500 = int(round(trial_sec * UBM_IEEG_FS_HZ))  # 1000 @ 500 Hz
    t_50 = int(round(trial_sec * 50.0))  # 100 @ 50 Hz
    syl_mats = sorted((raw_root / "SyllableRepetition").glob("**/*.mat"))
    syl_runs = sorted([f"{p.parent.name}/{p.stem}" for p in syl_mats])
    n_runs = len(syl_runs)
    n_tr_runs = max(1, int(round(n_runs * 0.70))) if n_runs >= 3 else n_runs
    n_va_runs = max(1, int(round(n_runs * 0.15))) if n_runs >= 3 else 0
    if n_runs >= 3 and (n_tr_runs + n_va_runs >= n_runs):
        n_tr_runs = max(1, n_runs - 2)
        n_va_runs = 1

    raw_records: list[dict[str, Any]] = []
    valid_ch_accum = np.ones((128,), dtype=np.bool_)

    for mat_p in syl_mats:
        m = scipy.io.loadmat(str(mat_p), squeeze_me=True, struct_as_record=False)
        params = m["parameters"]
        names = [str(nm) for nm in np.atleast_1d(params.ChannelNames.Value)]
        ecog_idx = [i for i, nm in enumerate(names) if nm.startswith("chan")][:128]
        if len(ecog_idx) < 128:
            continue
        offset = np.asarray(params.SourceChOffset.NumericValue, dtype=np.float32)[ecog_idx, None]
        gain = np.asarray(params.SourceChGain.NumericValue, dtype=np.float32)[ecog_idx, None]
        sig_ct = (np.asarray(m["signal"], dtype=np.float32).T[ecog_idx] - offset) * gain
        sfreq = float(params.SamplingRate.NumericValue)

        bads = {str(c) for c in np.atleast_1d(m.get("bad_channels", []))}
        for local_i, orig_i in enumerate(ecog_idx):
            if names[orig_i] in bads:
                sig_ct[local_i, :] = 0.0
                valid_ch_accum[local_i] = False

        ubm_500_full = causal_preprocess_ubm_500hz_unscaled(sig_ct, sfreq)
        dsp_ext = CausalIEEGExtractor(
            grid_ch_names,
            cfg=CausalIEEGConfig(srate_hz=sfreq, target_fps_hz=50.0, line_freq_hz=60.0),
            bipolar_pairs=angrick_bip_pairs,
        )
        causal_50_full = _process_ieeg_streaming_chunks(dsp_ext, sig_ct.T)

        wav_p = mat_p.with_suffix(".wav")
        vad_p = mat_p.with_suffix(".vad")
        lab_p = mat_p.with_name(f"{mat_p.stem}_trials.lab")
        wav_24k: Float32Array | None = None
        if wav_p.exists():
            if vocos_space is None:
                vocos_space = VocosMelSpace(paths=paths, device="cpu", scaler=mel_scaler)
            wav_24k = _read_wav_to_24k(wav_p)

        vad_segs: list[tuple[float, float]] = []
        if vad_p.exists():
            with vad_p.open("r", encoding="utf-8") as vf:
                for line in vf:
                    parts = line.strip().split()
                    if len(parts) >= 3 and int(float(parts[2])) == 1:
                        vad_segs.append((float(parts[0]), float(parts[1])))

        trial_events: list[tuple[float, str]] = []
        if "states" in m and hasattr(m["states"], "StimulusCode") and hasattr(params, "Stimuli"):
            code = np.asarray(m["states"].StimulusCode, dtype=np.int64).reshape(-1)
            stim_arr = np.atleast_2d(params.Stimuli.Value)[0]
            labels = [str(lbl).strip() for lbl in stim_arr]
            change = np.flatnonzero(np.diff(np.r_[0, code, 0]))
            starts, _stops = change[:-1], change[1:]
            keep = code[starts] > 0
            for s_samp in starts[keep]:
                idx_lbl = int(code[s_samp]) - 1
                if 0 <= idx_lbl < len(labels):
                    trial_events.append((float(s_samp) / sfreq, labels[idx_lbl].strip()))
        elif lab_p.exists():
            with lab_p.open("r", encoding="utf-8") as lf:
                for line in lf:
                    parts = line.strip().split()
                    if len(parts) >= 3:
                        trial_events.append((float(parts[0]), parts[2].strip()))

        sess_name = mat_p.parent.name
        run_stem = mat_p.stem
        run_key = f"{sess_name}/{run_stem}"
        r_idx = syl_runs.index(run_key) if run_key in syl_runs else 0
        if n_runs >= 3:
            base_split = (
                "train"
                if r_idx < n_tr_runs
                else ("val" if r_idx < n_tr_runs + n_va_runs else "test")
            )
        else:
            base_split = "train"

        for tr_i, (onset_s, lbl) in enumerate(trial_events):
            if not re.search(r"[a-zA-Z]", lbl) or lbl.upper() in (
                "SILENCE",
                "+",
                "REST",
                "NAN",
                "NONE",
            ):
                continue
            s_500 = int(round(onset_s * UBM_IEEG_FS_HZ))
            s_50 = int(round(onset_s * 50.0))
            if s_500 + t_500 > ubm_500_full.shape[1] or s_50 + t_50 > causal_50_full.shape[0]:
                continue

            seg_500 = ubm_500_full[:, s_500 : s_500 + t_500].copy()
            seg_50 = causal_50_full[s_50 : s_50 + t_50, :].copy()
            phn_ctc = _syllable_or_text_to_b2t_phonemes(lbl)

            sp_s50 = int(round(0.35 * 50.0))
            sp_e50 = int(round(min(trial_sec - 0.25, 1.65) * 50.0))
            for v_s, v_e in vad_segs:
                if v_e > onset_s + 0.10 and v_s < onset_s + trial_sec - 0.10:
                    sp_s50 = max(0, int(round((v_s - onset_s) * 50.0)))
                    sp_e50 = min(
                        t_50, max(sp_s50 + len(phn_ctc), int(round((v_e - onset_s) * 50.0)))
                    )
                    break
            frame_phn = _build_frame_phonemes_from_span(phn_ctc, t_50, sp_s50, sp_e50)

            mel_seg: Float32Array | None = None
            pro_seg = np.zeros((t_50, 3), dtype=np.float32)
            pro_seg[:, 1] = -1.45
            pro_seg[sp_s50:sp_e50, 1] = 0.35
            pro_seg[sp_s50:sp_e50, 2] = 1.0
            if wav_24k is not None and vocos_space is not None:
                s_24k = int(round(onset_s * 24000.0))
                n_24k = t_50 * SAMPLES_PER_50HZ_FRAME
                if s_24k + n_24k <= len(wav_24k):
                    w_clip = wav_24k[s_24k : s_24k + n_24k]
                    mel_raw = vocos_space.encode_waveform_50hz(w_clip, normalize=True)[:t_50]
                    if mel_raw.shape[0] == t_50:
                        mel_seg = mel_raw.astype(np.float32)
                    f0_50, en_50, vad_50 = extract_f0_and_energy_50hz(w_clip, sample_rate=24000)
                    if len(f0_50) >= t_50:
                        pro_seg[:, 0] = np.clip(f0_50[:t_50], -3.5, 3.5)
                        pro_seg[:, 1] = np.clip(en_50[:t_50], -5.0, 5.0)
                        pro_seg[:, 2] = np.clip(vad_50[:t_50], 0.0, 1.0)

            raw_records.append(
                {
                    "trial_id": f"syllables_{sess_name}_{run_stem}_{tr_i:03d}",
                    "session_id": sess_name,
                    "split": base_split,
                    "text": lbl.lower(),
                    "phn_ctc": phn_ctc,
                    "frame_phn": frame_phn,
                    "ubm_500": seg_500,
                    "causal_50": seg_50,
                    "pro_50": pro_seg,
                    "mel_50": mel_seg,
                }
            )

    present_splits = {str(r["split"]) for r in raw_records}
    if len(raw_records) >= 6 and not {"train", "val", "test"}.issubset(present_splits):
        n_tot = len(raw_records)
        i_tr = max(1, int(round(n_tot * 0.70)))
        i_va = max(i_tr + 1, min(n_tot - 1, i_tr + max(1, int(round(n_tot * 0.15)))))
        for idx_r, rec_r in enumerate(raw_records):
            if idx_r < i_tr:
                rec_r["split"] = "train"
            elif idx_r < i_va:
                rec_r["split"] = "val"
            else:
                rec_r["split"] = "test"

    train_recs = [r for r in raw_records if r["split"] == "train"]
    if not train_recs:
        raise RuntimeError("No train trials parsed for Angrick2025 SyllableRepetition!")
    rob_scaler = TrainRobustScaler.fit([r["ubm_500"] for r in train_recs])
    stu_scaler = TrainSplitScaler.fit(np.concatenate([r["causal_50"] for r in train_recs], axis=0))

    buckets: dict[str, list[IEEGSpeechTrial]] = {"train": [], "val": [], "test": []}
    vocab_set: set[str] = set()
    for r in raw_records:
        sp = str(r["split"])
        vocab_set.add(str(r["text"]))
        u_norm = rob_scaler.transform_ct(r["ubm_500"]).astype(np.float16)
        c_norm = stu_scaler.transform(r["causal_50"]).astype(np.float16)
        m_f16 = r["mel_50"].astype(np.float16) if r["mel_50"] is not None else None
        buckets[sp].append(
            IEEGSpeechTrial(
                trial_id=str(r["trial_id"]),
                dataset="Angrick2025Real",
                subject_id="corticom_als01",
                session_id=str(r["session_id"]),
                split=sp,
                text=str(r["text"]),
                phoneme_ids_ctc=r["phn_ctc"],
                frame_phn_50hz=r["frame_phn"],
                ieeg_500hz_f16=u_norm,
                causal_50hz_f16=c_norm,
                prosody_50hz=r["pro_50"],
                mel_norm_50hz_f16=m_f16,
            )
        )

    suite = IEEGDatasetSuite(
        suite_name="angrick_syllables",
        dataset="Angrick2025Real",
        subject_id="corticom_als01",
        n_raw_channels=128,
        n_causal_channels=int(stu_n4.shape[0]),
        ubm_channel_positions=ubm_pos,
        student_coords_n4=stu_n4,
        channel_valid_mask=valid_ch_accum,
        train_trials=tuple(buckets["train"]),
        val_trials=tuple(buckets["val"]),
        test_trials=tuple(buckets["test"]),
        lexicon_words=tuple(sorted(vocab_set)),
        coordinate_space="planar_2x8x8_cortical_template_mm",
        bipolar_topology="ecog_2d_grid_4mm_adjacent",
        ubm_rob_median=rob_scaler.median,
        ubm_rob_iqr=rob_scaler.iqr,
    )
    _save_suite_cache(cache_syl, suite)
    return suite


def _parse_acpc_mm_map(elec_tsv: Path) -> dict[str, tuple[float, float, float]]:
    out: dict[str, tuple[float, float, float]] = {}
    if not elec_tsv.exists():
        return out
    with elec_tsv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            nm = (row.get("name") or "").strip().upper()
            try:
                x = float(row.get("x") or "nan")
                y = float(row.get("y") or "nan")
                z = float(row.get("z") or "nan")
            except ValueError:
                continue
            if nm and math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
                out[nm] = (x, y, z)
    return out


def build_or_load_dutch10_v5_suites(
    paths: StoragePaths,
    mel_scaler: TrainSplitScaler,
    mel_judge: MelPhonemeIntelligibilityHead | None,
    *,
    smoke: bool = False,
    force_rebuild: bool = False,
) -> dict[str, IEEGDatasetSuite]:
    """Build or load 10-subject `Dutch-iBIDS` `3D-sEEG` dual-track suites aligned to `v5` `100h`."""
    cache_root = paths.processed_dir / ("ubm_dutch10_v5_smoke" if smoke else "ubm_dutch10_v5")
    subject_ids = ("sub-01", "sub-02", "sub-03", "sub-08") if smoke else ALL_DUTCH_IDS
    if not force_rebuild and all(
        (cache_root / sid / "suite_manifest.json").exists() for sid in subject_ids
    ):
        return {sid: _load_suite_cache(cache_root / sid) for sid in subject_ids}

    dutch_root = paths.resolve_dutch_10sub_raw_dir()
    vocos_space = VocosMelSpace(paths=paths, device="cpu", scaler=mel_scaler)
    _ = mel_judge  # Kept in signature for backward compatibility; Dutch uses deterministic G2P.

    suites: dict[str, IEEGDatasetSuite] = {}
    win_sec = 2.0
    t_500 = int(round(win_sec * UBM_IEEG_FS_HZ))  # 1000 samples (4 UBM patches)
    t_50 = int(round(win_sec * 50.0))  # 100 frames

    for sid in subject_ids:
        s_cache = cache_root / sid
        if not force_rebuild and (s_cache / "suite_manifest.json").exists():
            suites[sid] = _load_suite_cache(s_cache)
            continue

        ieeg_dir = dutch_root / sid / "ieeg"
        nwb_p = ieeg_dir / f"{sid}_task-wordProduction_ieeg.nwb"
        elec_tsv = ieeg_dir / f"{sid}_space-ACPC_electrodes.tsv"
        ch_tsv = ieeg_dir / f"{sid}_task-wordProduction_channels.tsv"
        ev_tsv = ieeg_dir / f"{sid}_task-wordProduction_events.tsv"

        with h5py.File(str(nwb_p), "r") as hf:
            ieeg_grp = hf["acquisition/iEEG"]
            aud_grp = hf["acquisition/Audio"]
            ieeg_tc = np.nan_to_num(
                np.asarray(ieeg_grp["data"][:], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
            )
            audio_raw = np.nan_to_num(
                np.asarray(aud_grp["data"][:], dtype=np.float32).reshape(-1), nan=0.0
            )
            if "starting_time" in ieeg_grp:
                ieeg_sr = int(round(float(ieeg_grp["starting_time"].attrs.get("rate", 1024.0))))
            elif "timestamps" in ieeg_grp:
                ts_i = np.asarray(ieeg_grp["timestamps"][:512], dtype=np.float64)
                dt_i = float(np.median(np.diff(ts_i))) if len(ts_i) > 2 else (1.0 / 1024.0)
                ieeg_sr = int(round(1.0 / max(1e-6, dt_i)))
            else:
                ieeg_sr = 1024

            if "starting_time" in aud_grp:
                aud_sr = int(round(float(aud_grp["starting_time"].attrs.get("rate", 48000.0))))
            elif "timestamps" in aud_grp:
                ts_a = np.asarray(aud_grp["timestamps"][:4096], dtype=np.float64)
                dt_a = float(np.median(np.diff(ts_a))) if len(ts_a) > 2 else (1.0 / 48000.0)
                aud_sr = int(round(1.0 / max(1e-8, dt_a)))
            else:
                aud_sr = 48000

        peak_aud = float(np.max(np.abs(audio_raw))) if audio_raw.size > 0 else 0.0
        if peak_aud > 1e-8:
            audio_raw = (audio_raw / peak_aud).astype(np.float32)

        n_contacts = int(ieeg_tc.shape[1])
        ch_names: list[str] = []
        if ch_tsv.exists():
            with ch_tsv.open("r", encoding="utf-8") as f:
                for row in csv.DictReader(f, delimiter="\t"):
                    nm = (row.get("name") or "").strip()
                    if nm:
                        ch_names.append(nm)
        if len(ch_names) < n_contacts:
            ch_names = [f"CH{i + 1}" for i in range(n_contacts)]
        else:
            ch_names = ch_names[:n_contacts]

        elec_mm = _parse_acpc_mm_map(elec_tsv)
        ubm_pos = np.zeros((n_contacts, 3), dtype=np.float32)
        ch_valid = np.ones((n_contacts,), dtype=np.bool_)
        for idx_c, nm in enumerate(ch_names):
            c_mm = elec_mm.get(nm.upper())
            if c_mm is not None:
                ubm_pos[idx_c] = (
                    np.asarray(c_mm, dtype=np.float32) * UBM_POSITION_FACTOR_MM_TO_SCALED_M
                )

        bip_pairs = build_seeg_bipolar_pairs(tuple(ch_names))
        n_bip = len(bip_pairs)
        stu_n4 = np.zeros((3 * n_bip, 4), dtype=np.float32)
        for b_i, (i_p, i_m, _) in enumerate(bip_pairs):
            cp = elec_mm.get(ch_names[i_p].upper())
            cm = elec_mm.get(ch_names[i_m].upper())
            mid = (
                ((cp[0] + cm[0]) * 0.5, (cp[1] + cm[1]) * 0.5, (cp[2] + cm[2]) * 0.5)
                if (cp is not None and cm is not None)
                else (cp or cm or (-45.0, -10.0 + 0.5 * float(b_i), 20.0))
            )
            xyz_n = np.clip(np.asarray(mid, dtype=np.float32) / 75.0, -1.25, 1.25)
            for sub_id in range(3):
                stu_n4[sub_id * n_bip + b_i, :3] = xyz_n
                stu_n4[sub_id * n_bip + b_i, 3] = float(sub_id)

        ubm_500_full = causal_preprocess_ubm_500hz_unscaled(ieeg_tc.T, float(ieeg_sr))
        dsp_ext = CausalIEEGExtractor(
            tuple(ch_names),
            cfg=CausalIEEGConfig(srate_hz=float(ieeg_sr), target_fps_hz=50.0, line_freq_hz=50.0),
        )
        causal_50_full = _process_ieeg_streaming_chunks(dsp_ext, ieeg_tc)
        wav_24k = _resample_1d_or_2d_time_last(audio_raw, aud_sr, 24000)
        mel_50_full = vocos_space.encode_waveform_50hz(wav_24k, normalize=True)
        f0_full, en_full, vad_full = extract_f0_and_energy_50hz(wav_24k, sample_rate=24000)

        tot_50 = min(
            causal_50_full.shape[0],
            mel_50_full.shape[0],
            len(f0_full),
            ubm_500_full.shape[1] // 10,
        )

        # Strict chronological 70% / 2.0s dead-zone (100 frames) / 15% / 2.0s dead-zone / 15%
        dead_50 = 100
        tr_end_50 = int(tot_50 * 0.70)
        va_start_50 = tr_end_50 + dead_50
        va_end_50 = va_start_50 + int(tot_50 * 0.14)
        te_start_50 = va_end_50 + dead_50

        word_events: list[tuple[float, str]] = []
        if ev_tsv.exists():
            with ev_tsv.open("r", encoding="utf-8") as f:
                for row in csv.DictReader(f, delimiter="\t"):
                    w = (row.get("value") or "").strip()
                    tt = (row.get("trial_type") or "word").strip().lower()
                    if w and w not in ("+", "n/a", "sp", "sil") and tt == "word":
                        word_events.append((float(row.get("onset") or "0.0"), w))
        if not word_events:
            word_events = [(float(k) * 2.5, f"word_{k:03d}") for k in range(int(tot_50 // 125))]

        raw_trials: list[dict[str, Any]] = []
        for idx_w, (onset_s, w_txt) in enumerate(word_events):
            s_50 = int(round(onset_s * 50.0))
            s_500 = s_50 * 10
            if s_50 + t_50 > tot_50 or s_500 + t_500 > ubm_500_full.shape[1]:
                continue
            if s_50 + t_50 <= tr_end_50:
                sp = "train"
            elif va_start_50 <= s_50 and s_50 + t_50 <= va_end_50:
                sp = "val"
            elif s_50 >= te_start_50:
                sp = "test"
            else:
                continue  # Inside 2.0 s dead-zone boundary!

            pro_w = np.stack(
                [
                    np.clip(f0_full[s_50 : s_50 + t_50], -3.5, 3.5),
                    np.clip(en_full[s_50 : s_50 + t_50], -5.0, 5.0),
                    np.clip(vad_full[s_50 : s_50 + t_50], 0.0, 1.0),
                ],
                axis=-1,
            ).astype(np.float32)
            phn_ctc = dutch_word_to_b2t_phonemes(w_txt)[:20]
            vad_w = vad_full[s_50 : s_50 + t_50]
            active_idx = np.flatnonzero(vad_w >= 0.35)
            if active_idx.size > 0:
                sp_s = int(active_idx[0])
                sp_e = int(active_idx[-1]) + 1
                if (sp_e - sp_s) < len(phn_ctc):
                    sp_e = min(t_50, sp_s + len(phn_ctc))
                    if (sp_e - sp_s) < len(phn_ctc):
                        sp_s = max(0, sp_e - len(phn_ctc))
            else:
                sp_s = int(round(0.20 * t_50))
                sp_e = min(t_50, max(sp_s + len(phn_ctc), int(round(0.80 * t_50))))
            f_phn = _build_frame_phonemes_from_span(phn_ctc, t_50, sp_s, sp_e)

            raw_trials.append(
                {
                    "trial_id": f"{sid}_w{idx_w:03d}",
                    "split": sp,
                    "text": w_txt.lower(),
                    "phn_ctc": phn_ctc,
                    "frame_phn": f_phn,
                    "ubm_500": ubm_500_full[:, s_500 : s_500 + t_500].copy(),
                    "causal_50": causal_50_full[s_50 : s_50 + t_50].copy(),
                    "pro_50": pro_w,
                    "mel_50": mel_50_full[s_50 : s_50 + t_50].copy(),
                }
            )

        tr_only = [r for r in raw_trials if r["split"] == "train"]
        rob_sc = TrainRobustScaler.fit([r["ubm_500"] for r in tr_only])
        stu_sc = TrainSplitScaler.fit(np.concatenate([r["causal_50"] for r in tr_only], axis=0))

        buckets: dict[str, list[IEEGSpeechTrial]] = {"train": [], "val": [], "test": []}
        vocab: set[str] = set()
        for r in raw_trials:
            sp = str(r["split"])
            vocab.add(str(r["text"]))
            buckets[sp].append(
                IEEGSpeechTrial(
                    trial_id=str(r["trial_id"]),
                    dataset="Dutch-iBIDS",
                    subject_id=sid,
                    session_id=sid,
                    split=sp,
                    text=str(r["text"]),
                    phoneme_ids_ctc=r["phn_ctc"],
                    frame_phn_50hz=r["frame_phn"],
                    ieeg_500hz_f16=rob_sc.transform_ct(r["ubm_500"]).astype(np.float16),
                    causal_50hz_f16=stu_sc.transform(r["causal_50"]).astype(np.float16),
                    prosody_50hz=r["pro_50"],
                    mel_norm_50hz_f16=r["mel_50"].astype(np.float16),
                )
            )

        suite = IEEGDatasetSuite(
            suite_name=f"dutch_{sid}",
            dataset="Dutch-iBIDS",
            subject_id=sid,
            n_raw_channels=n_contacts,
            n_causal_channels=3 * n_bip,
            ubm_channel_positions=ubm_pos,
            student_coords_n4=stu_n4,
            channel_valid_mask=ch_valid,
            train_trials=tuple(buckets["train"]),
            val_trials=tuple(buckets["val"]),
            test_trials=tuple(buckets["test"]),
            lexicon_words=tuple(sorted(vocab)),
            coordinate_space="subject_native_acpc_mm",
            bipolar_topology="seeg_1d_shaft_adjacent",
            ubm_rob_median=rob_sc.median,
            ubm_rob_iqr=rob_sc.iqr,
        )
        _save_suite_cache(s_cache, suite)
        suites[sid] = suite
    return suites


def _list_dandi_000019_assets() -> dict[str, str]:
    """Query DANDI public REST API for `dandiset 000019` (`0.220126.2148`) NWB download URLs."""
    url: str | None = (
        "https://api.dandiarchive.org/api/dandisets/000019/versions/0.220126.2148/assets/?page_size=100"
    )
    assets: dict[str, str] = {}
    while url is not None:
        req = urllib.request.Request(url, headers={"User-Agent": "NeuroFlow-Voice-Research/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        for item in payload.get("results", []):
            rel_path = str(item.get("path") or "")
            asset_id = str(item.get("asset_id") or "")
            if rel_path.endswith(".nwb") and asset_id:
                dl = f"https://api.dandiarchive.org/api/assets/{asset_id}/download/"
                assets[rel_path] = dl
        nxt = payload.get("next")
        url = nxt if isinstance(nxt, str) and nxt else None
    return assets


def _bouchard_syllable_to_arpabet(label: str) -> tuple[str, ...] | None:
    clean = label.strip().lower()
    if not clean:
        return None
    if clean in BOUCHARD_OFF_DESIGN_ARPABET:
        return BOUCHARD_OFF_DESIGN_ARPABET[clean]
    if clean in BOUCHARD_VOWEL_ARPABET:
        return (BOUCHARD_VOWEL_ARPABET[clean],)
    if len(clean) >= 3:
        c_part, v_part = clean[:-2], clean[-2:]
        c_arp = BOUCHARD_CONSONANT_ARPABET.get(c_part)
        v_arp = BOUCHARD_VOWEL_ARPABET.get(v_part)
        if c_arp is not None and v_arp is not None:
            return (c_arp, v_arp)
    return None


def _synthesize_fallback_ecog_grid_mm(n_ecog: int) -> Float32Array:
    """Fallback 4 mm left-vSMC grid coordinates (mm) if NWB electrode table lacks 3D coordinates."""
    if n_ecog == 128:
        n_rows, n_cols = 8, 16
    else:
        side = max(1, int(math.ceil(math.sqrt(float(n_ecog)))))
        n_rows, n_cols = side, side
    half_r = 0.5 * float(n_rows - 1)
    half_c = 0.5 * float(n_cols - 1)
    xyz_mm = np.zeros((n_ecog, 3), dtype=np.float32)
    for idx in range(n_ecog):
        r, col = idx // n_cols, idx % n_cols
        xyz_mm[idx, 0] = -52.0
        xyz_mm[idx, 1] = -12.0 + (float(r) - half_r) * 4.0
        xyz_mm[idx, 2] = 36.0 + (float(col) - half_c) * 4.0
    return xyz_mm


def build_or_load_bouchard2013_suites(
    paths: StoragePaths,
    *,
    subjects: tuple[str, ...] = ("EC2", "GP31"),
    smoke: bool = False,
    cleanup_raw_nwb: bool = True,
    force_rebuild: bool = False,
) -> dict[str, IEEGDatasetSuite]:
    """Phase 2: Stream & preprocess `Bouchard 2013` (`EC2`, `EC9`, `GP31`, `GP33` vSMC ECoG)."""
    cache_root = paths.processed_dir / ("ubm_bouchard2013_smoke" if smoke else "ubm_bouchard2013")
    if not force_rebuild and all(
        (cache_root / sid / "suite_manifest.json").exists() for sid in subjects
    ):
        return {sid: _load_suite_cache(cache_root / sid) for sid in subjects}

    asset_map = _list_dandi_000019_assets()
    raw_dir = paths.raw_dir / "bouchard2013_dandi000019"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Window `[-0.35s, +1.15s]` = `1.5 s` = `750` @ 500Hz (`3` patches) = `75` @ 50Hz
    pre_sec = 0.35
    win_sec = 1.50
    t_500 = int(round(win_sec * UBM_IEEG_FS_HZ))  # 750
    t_50 = int(round(win_sec * 50.0))  # 75

    suites: dict[str, IEEGDatasetSuite] = {}
    for sid in subjects:
        s_cache = cache_root / sid
        if not force_rebuild and (s_cache / "suite_manifest.json").exists():
            suites[sid] = _load_suite_cache(s_cache)
            continue

        subj_assets = sorted(
            [(rel, dl) for rel, dl in asset_map.items() if rel.startswith(f"sub-{sid}/")],
            key=lambda kv: kv[0],
        )
        if smoke:
            subj_assets = subj_assets[:3]
        if len(subj_assets) < 3:
            raise RuntimeError(
                f"Expected >=3 NWB blocks for Bouchard {sid}, found {len(subj_assets)}"
            )

        n_blk = len(subj_assets)
        n_tr_blk = max(1, int(round(n_blk * 0.70)))
        n_va_blk = max(1, int(round(n_blk * 0.15)))
        if n_tr_blk + n_va_blk >= n_blk:
            n_tr_blk = max(1, n_blk - 2)
            n_va_blk = 1

        raw_records: list[dict[str, Any]] = []
        n_ecog = 0
        grid_names: tuple[str, ...] = ()
        bip_pairs: list[tuple[int, int, str]] = []
        ubm_pos_subj = np.zeros((0, 3), dtype=np.float32)
        stu_n4_bouch = np.zeros((0, 4), dtype=np.float32)
        ch_valid = np.ones((0,), dtype=np.bool_)
        geometry_initialized = False
        used_nwb_coords = False
        bouchard_bipolar_topology = "ecog_2d_grid_4mm_adjacent"

        for blk_idx, (rel_path, dl_url) in enumerate(subj_assets):
            split = (
                "train"
                if blk_idx < n_tr_blk
                else ("val" if blk_idx < n_tr_blk + n_va_blk else "test")
            )
            local_nwb = raw_dir / rel_path
            print(
                f"[Bouchard2013 {sid}] Block {blk_idx + 1}/{n_blk} ({split}): {rel_path}",
                flush=True,
            )
            _http_download_with_resume(dl_url, local_nwb)

            with h5py.File(str(local_nwb), "r") as nwb:
                series = nwb["acquisition/ElectricalSeries"]
                sfreq = float(series["starting_time"].attrs["rate"])
                table = nwb["general/extracellular_ephys/electrodes"]
                all_rows = np.asarray(series["electrodes"][:], dtype=np.int64).reshape(-1)
                n_data_cols = int(series["data"].shape[1])
                n_avail = min(len(all_rows), n_data_cols, 256)
                if not geometry_initialized:
                    if n_avail < 2:
                        raise RuntimeError(
                            f"Bouchard {sid} block {rel_path} has <2 ECoG channels ({n_avail})."
                        )
                    n_ecog = n_avail
                    grid_names = tuple(f"G{i + 1}" for i in range(n_ecog))
                    if n_ecog == 256:
                        bip_pairs = build_ecog_2d_grid_bipolar_pairs(
                            16,
                            16,
                            n_grids=1,
                            grid_prefixes=("G",),
                            extra_orthogonal_pair_per_grid=False,
                        )
                        bouchard_bipolar_topology = "ecog_2d_grid_4mm_adjacent"
                    elif n_ecog == 128:
                        bip_pairs = build_ecog_2d_grid_bipolar_pairs(
                            8,
                            16,
                            n_grids=1,
                            grid_prefixes=("G",),
                            extra_orthogonal_pair_per_grid=False,
                        )
                        bouchard_bipolar_topology = "ecog_2d_grid_4mm_adjacent"
                    else:
                        bip_pairs = build_seeg_bipolar_pairs(grid_names)
                        bouchard_bipolar_topology = "seeg_1d_shaft_adjacent"
                    ubm_pos_subj = np.zeros((n_ecog, 3), dtype=np.float32)
                    stu_n4_bouch = np.zeros((len(bip_pairs) * 3, 4), dtype=np.float32)
                    ch_valid = np.ones((n_ecog,), dtype=np.bool_)

                n_take = min(n_ecog, n_avail)
                rows = all_rows[:n_take]
                if all(ax in table for ax in ("x", "y", "z")):
                    xyz_take = np.stack(
                        [np.asarray(table[ax][:], dtype=np.float32)[rows] for ax in "xyz"],
                        axis=1,
                    )
                else:
                    xyz_take = np.full((n_take, 3), np.nan, dtype=np.float32)
                if "bad" in table:
                    bad_flags = np.asarray(table["bad"][:], dtype=np.bool_)[rows]
                else:
                    bad_flags = np.zeros((n_take,), dtype=np.bool_)

                raw_slice: Float32Array = np.asarray(
                    series["data"][:, :n_take], dtype=np.float32
                ) * np.float32(1.0e6)
                if n_take < n_ecog:
                    raw_data_tc = np.zeros((raw_slice.shape[0], n_ecog), dtype=np.float32)
                    raw_data_tc[:, :n_take] = raw_slice
                    ch_valid[n_take:n_ecog] = False
                else:
                    raw_data_tc = raw_slice

                trials_grp = nwb["intervals/trials"]
                conds = [
                    c.decode("utf-8") if isinstance(c, (bytes, bytearray)) else str(c)
                    for c in trials_grp["condition"][:]
                ]
                starts = np.asarray(trials_grp["start_time"][:], dtype=np.float64)
                stops = np.asarray(trials_grp["stop_time"][:], dtype=np.float64)
                spoken = (
                    np.asarray(trials_grp["speak"][:], dtype=np.bool_)
                    if "speak" in trials_grp
                    else np.ones((len(starts),), dtype=np.bool_)
                )
                cv_trans = (
                    np.asarray(trials_grp["cv_transition_time"][:], dtype=np.float64)
                    if "cv_transition_time" in trials_grp
                    else np.full((len(starts),), np.nan, dtype=np.float64)
                )

            raw_data_tc = np.nan_to_num(
                raw_data_tc, nan=0.0, posinf=0.0, neginf=0.0
            ).astype(np.float32, copy=False)
            for c_i in range(min(n_ecog, len(bad_flags))):
                if bad_flags[c_i]:
                    raw_data_tc[:, c_i] = 0.0
                    ch_valid[c_i] = False

            if not geometry_initialized:
                xyz = np.full((n_ecog, 3), np.nan, dtype=np.float32)
                xyz[:n_take] = xyz_take
                finite_xyz = np.isfinite(xyz).all(axis=1)
                if bool(np.any(finite_xyz)):
                    xyz_clean = np.where(finite_xyz[:, None], xyz, 0.0).astype(np.float32)
                    if float(np.ptp(xyz_clean)) < 1.0e-4:
                        xyz_clean = _synthesize_fallback_ecog_grid_mm(n_ecog)
                        used_nwb_coords = False
                    else:
                        used_nwb_coords = True
                else:
                    xyz_clean = _synthesize_fallback_ecog_grid_mm(n_ecog)
                    used_nwb_coords = False
                ubm_pos_subj = (xyz_clean * UBM_POSITION_FACTOR_MM_TO_SCALED_M).astype(np.float32)
                stu_n4_bouch = _build_bipolar_coords_from_xyz_mm(xyz_clean, bip_pairs)
                geometry_initialized = True

            ubm_500_blk = causal_preprocess_ubm_500hz_unscaled(raw_data_tc.T, sfreq)
            dsp_ext = CausalIEEGExtractor(
                grid_names,
                cfg=CausalIEEGConfig(srate_hz=sfreq, target_fps_hz=50.0, line_freq_hz=60.0),
                bipolar_pairs=bip_pairs,
            )
            causal_50_blk = _process_ieeg_streaming_chunks(dsp_ext, raw_data_tc)
            del raw_data_tc
            blk_name = Path(rel_path).stem

            for tr_i, (lbl, is_sp, t_s, t_e, t_cv) in enumerate(
                zip(conds, spoken, starts, stops, cv_trans, strict=False)
            ):
                if not is_sp:
                    continue
                arp_seq = _bouchard_syllable_to_arpabet(lbl)
                if arp_seq is None or not math.isfinite(t_s) or not math.isfinite(t_e):
                    continue
                w_onset_s = max(0.0, float(t_s) - pre_sec)
                s_500 = int(round(w_onset_s * UBM_IEEG_FS_HZ))
                s_50 = int(round(w_onset_s * 50.0))
                if s_500 + t_500 > ubm_500_blk.shape[1] or s_50 + t_50 > causal_50_blk.shape[0]:
                    continue

                phn_ids = np.asarray([PHONEME_STR_TO_B2T_ID[p] for p in arp_seq], dtype=np.int64)
                c_f0 = max(0, min(t_50 - 2, int(round((float(t_s) - w_onset_s) * 50.0))))
                e_f0 = max(c_f0 + 2, min(t_50, int(round((float(t_e) - w_onset_s) * 50.0))))
                cv_f0 = (
                    max(c_f0 + 1, min(e_f0 - 1, int(round((float(t_cv) - w_onset_s) * 50.0))))
                    if math.isfinite(t_cv)
                    else (c_f0 + e_f0) // 2
                )

                frame_phn = np.full((t_50,), B2T_SIL_ID, dtype=np.int64)
                if len(phn_ids) == 2:
                    frame_phn[c_f0:cv_f0] = int(phn_ids[0])
                    frame_phn[cv_f0:e_f0] = int(phn_ids[1])
                else:
                    frame_phn = _build_frame_phonemes_from_span(phn_ids, t_50, c_f0, e_f0)

                pro_w = np.zeros((t_50, 3), dtype=np.float32)
                pro_w[:, 1] = -1.45
                # Smooth parabolic vocalic energy & pitch contour over `[c_f0, e_f0)`
                span_len = max(1, e_f0 - c_f0)
                rel_t = np.linspace(0.0, 1.0, span_len, dtype=np.float32)
                pro_w[c_f0:e_f0, 0] = 0.25 * np.sin(np.pi * rel_t)
                pro_w[c_f0:e_f0, 1] = -0.20 + 0.85 * (1.0 - (2.0 * rel_t - 1.0) ** 2)
                pro_w[c_f0:e_f0, 2] = 1.0

                raw_records.append(
                    {
                        "trial_id": f"{sid}_{blk_name}_t{tr_i:03d}",
                        "session_id": blk_name,
                        "split": split,
                        "text": lbl.strip().lower(),
                        "phn_ctc": phn_ids,
                        "frame_phn": frame_phn,
                        "cv_frame": int(cv_f0),
                        "ubm_500": ubm_500_blk[:, s_500 : s_500 + t_500].copy(),
                        "causal_50": causal_50_blk[s_50 : s_50 + t_50].copy(),
                        "pro_50": pro_w,
                    }
                )

            if cleanup_raw_nwb and local_nwb.exists():
                local_nwb.unlink(missing_ok=True)

        tr_only = [r for r in raw_records if r["split"] == "train"]
        if not tr_only:
            raise RuntimeError(f"No train trials parsed for Bouchard2013 {sid}!")
        rob_sc = TrainRobustScaler.fit([r["ubm_500"] for r in tr_only])
        stu_sc = TrainSplitScaler.fit(np.concatenate([r["causal_50"] for r in tr_only], axis=0))

        buckets: dict[str, list[IEEGSpeechTrial]] = {"train": [], "val": [], "test": []}
        vocab: set[str] = set()
        for r in raw_records:
            sp = str(r["split"])
            vocab.add(str(r["text"]))
            buckets[sp].append(
                IEEGSpeechTrial(
                    trial_id=str(r["trial_id"]),
                    dataset="Bouchard2013Functional",
                    subject_id=sid,
                    session_id=str(r["session_id"]),
                    split=sp,
                    text=str(r["text"]),
                    phoneme_ids_ctc=r["phn_ctc"],
                    frame_phn_50hz=r["frame_phn"],
                    ieeg_500hz_f16=rob_sc.transform_ct(r["ubm_500"]).astype(np.float16),
                    causal_50hz_f16=stu_sc.transform(r["causal_50"]).astype(np.float16),
                    prosody_50hz=r["pro_50"],
                    mel_norm_50hz_f16=None,
                    cv_transition_frame_50hz=int(r["cv_frame"]),
                )
            )

        suite = IEEGDatasetSuite(
            suite_name=f"bouchard_{sid}",
            dataset="Bouchard2013Functional",
            subject_id=sid,
            n_raw_channels=n_ecog,
            n_causal_channels=int(stu_n4_bouch.shape[0]),
            ubm_channel_positions=ubm_pos_subj,
            student_coords_n4=stu_n4_bouch,
            channel_valid_mask=ch_valid,
            train_trials=tuple(buckets["train"]),
            val_trials=tuple(buckets["val"]),
            test_trials=tuple(buckets["test"]),
            lexicon_words=tuple(sorted(vocab)),
            coordinate_space=(
                "nwb_cortical_surface_mm"
                if used_nwb_coords
                else "planar_16x16_cortical_template_mm"
            ),
            bipolar_topology=bouchard_bipolar_topology,
            ubm_rob_median=rob_sc.median,
            ubm_rob_iqr=rob_sc.iqr,
        )
        _save_suite_cache(s_cache, suite)
        suites[sid] = suite
    return suites


def _select_spatial_pitch_raw_indices(
    n_raw: int,
    ubm_pos: Float32Array,
    grid_stride: int,
) -> Int64Array:
    """Deterministic 2D physical electrode contact indices for `4 mm -> 8 mm -> 12 mm` stride."""
    if n_raw == 256:
        # Bouchard 16x16 high-density 4 mm vSMC ECoG grid: 256 -> 64 -> 36
        keep = [
            c
            for c in range(256)
            if ((c // 16) % grid_stride == 0) and ((c % 16) % grid_stride == 0)
        ]
        return np.asarray(keep, dtype=np.int64)
    if n_raw == 128:
        # Angrick 2 x (8x8) CortiCom 4 mm ECoG grids: 128 -> 32 -> 18
        keep = [
            c
            for c in range(128)
            if (((c % 64) // 8) % grid_stride == 0) and (((c % 64) % 8) % grid_stride == 0)
        ]
        return np.asarray(keep, dtype=np.int64)
    if n_raw == 64:
        # Single 8x8 ECoG grid: 64 -> 16 -> 9
        keep = [
            c for c in range(64) if ((c // 8) % grid_stride == 0) and ((c % 8) % grid_stride == 0)
        ]
        return np.asarray(keep, dtype=np.int64)

    # Generic fallback: rank-quantize 2 highest-variance cortical plane axes onto 2D grid
    finite_pos = np.nan_to_num(ubm_pos, nan=0.0, posinf=0.0, neginf=0.0)
    stds = np.std(finite_pos, axis=0)
    if float(np.max(stds)) > 1.0e-7 and n_raw >= 4:
        top2 = np.argsort(stds)[-2:]
        ax_r, ax_c = int(min(top2[0], top2[1])), int(max(top2[0], top2[1]))
        side = max(2, int(round(math.sqrt(float(n_raw)))))
        order_r = np.argsort(finite_pos[:, ax_r], kind="mergesort")
        rank_r = np.empty((n_raw,), dtype=np.int64)
        rank_r[order_r] = (np.arange(n_raw, dtype=np.int64) * side) // max(1, n_raw)
        order_c = np.argsort(finite_pos[:, ax_c], kind="mergesort")
        rank_c = np.empty((n_raw,), dtype=np.int64)
        rank_c[order_c] = (np.arange(n_raw, dtype=np.int64) * side) // max(1, n_raw)
        keep_2d = [
            c
            for c in range(n_raw)
            if (int(rank_r[c]) % grid_stride == 0) and (int(rank_c[c]) % grid_stride == 0)
        ]
        if len(keep_2d) >= 2:
            return np.asarray(keep_2d, dtype=np.int64)

    step_1d = max(1, grid_stride * grid_stride)
    fallback = np.arange(0, n_raw, step_1d, dtype=np.int64)
    if len(fallback) < 2 and n_raw >= 2:
        fallback = np.asarray([0, n_raw - 1], dtype=np.int64)
    return fallback


def _reextract_suite_causal_50hz_from_500hz(
    suite: IEEGDatasetSuite,
    raw_keep_idx: Int64Array,
    bip_pairs: list[tuple[int, int, str]],
    ch_names_sub: tuple[str, ...],
    ch_valid_sub: npt.NDArray[np.bool_],
    rob_med_sub: Float32Array | None,
    rob_iqr_sub: Float32Array | None,
) -> tuple[
    tuple[IEEGSpeechTrial, ...],
    tuple[IEEGSpeechTrial, ...],
    tuple[IEEGSpeechTrial, ...],
    tuple[IEEGSpeechTrial, ...],
    tuple[IEEGSpeechTrial, ...],
]:
    """Re-extract causal `50 Hz` `[HG1, HG2, LMP]` features strictly from `500 Hz` monopolar data.

    Resets IIR filter state per trial (`0.0` cross-trial leak) and fits `TrainSplitScaler`
    strictly on `suite.train_trials` ONLY (`0.0` val/test/drift leakage).
    """
    line_freq = 50.0 if suite.dataset == "Dutch-iBIDS" else 60.0
    dsp_ext = CausalIEEGExtractor(
        ch_names_sub,
        cfg=CausalIEEGConfig(
            srate_hz=float(UBM_IEEG_FS_HZ),
            target_fps_hz=50.0,
            line_freq_hz=line_freq,
        ),
        bipolar_pairs=bip_pairs,
    )
    has_rob = (
        rob_med_sub is not None
        and rob_iqr_sub is not None
        and rob_med_sub.shape[0] == len(raw_keep_idx)
        and rob_iqr_sub.shape[0] == len(raw_keep_idx)
    )
    med_col = rob_med_sub[:, None] if has_rob and rob_med_sub is not None else None
    iqr_col = rob_iqr_sub[:, None] if has_rob and rob_iqr_sub is not None else None
    has_invalid = not bool(np.all(ch_valid_sub))
    is_full_slice = bool(
        len(raw_keep_idx) == suite.n_raw_channels
        and np.array_equal(raw_keep_idx, np.arange(suite.n_raw_channels, dtype=np.int64))
    )

    def _extract_unscaled(tr: IEEGSpeechTrial) -> Float32Array:
        mono_ct = np.asarray(tr.ieeg_500hz_f16[raw_keep_idx, :], dtype=np.float32)
        mono_ct = np.nan_to_num(mono_ct, nan=0.0, posinf=0.0, neginf=0.0)
        if med_col is not None and iqr_col is not None:
            mono_ct = mono_ct * iqr_col + med_col
        if has_invalid:
            mono_ct[~ch_valid_sub, :] = 0.0

        dsp_ext.reset()
        raw_tc = np.ascontiguousarray(mono_ct.T, dtype=np.float32)
        feats_50 = dsp_ext.process_chunk(raw_tc)

        orig_t50 = int(tr.causal_50hz_f16.shape[0])
        if feats_50.shape[0] > orig_t50:
            feats_50 = feats_50[:orig_t50]
        elif feats_50.shape[0] < orig_t50:
            if feats_50.shape[0] == 0:
                feats_50 = np.zeros((orig_t50, dsp_ext.output_dim), dtype=np.float32)
            else:
                pad_n = orig_t50 - feats_50.shape[0]
                pad = np.repeat(feats_50[-1:, :], pad_n, axis=0)
                feats_50 = np.concatenate([feats_50, pad], axis=0)

        return np.nan_to_num(feats_50, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32, copy=False
        )

    # Fit `TrainSplitScaler` STRICTLY on `train_trials` ONLY (`0.0` val/test leakage!)
    train_unscaled = [_extract_unscaled(tr) for tr in suite.train_trials]
    non_empty_train = [f for f in train_unscaled if f.shape[0] > 0]
    if non_empty_train:
        stu_scaler = TrainSplitScaler.fit(np.concatenate(non_empty_train, axis=0))
    else:
        stu_scaler = TrainSplitScaler(
            mean=np.zeros((dsp_ext.output_dim,), dtype=np.float32),
            std=np.ones((dsp_ext.output_dim,), dtype=np.float32),
        )

    def _rebuild_trial(tr: IEEGSpeechTrial, raw_feats: Float32Array) -> IEEGSpeechTrial:
        ieeg_500_out = (
            tr.ieeg_500hz_f16
            if is_full_slice
            else np.ascontiguousarray(tr.ieeg_500hz_f16[raw_keep_idx, :], dtype=np.float16)
        )
        causal_50_out = np.ascontiguousarray(
            stu_scaler.transform(raw_feats), dtype=np.float16
        )
        return IEEGSpeechTrial(
            trial_id=tr.trial_id,
            dataset=tr.dataset,
            subject_id=tr.subject_id,
            session_id=tr.session_id,
            split=tr.split,
            text=tr.text,
            phoneme_ids_ctc=tr.phoneme_ids_ctc,
            frame_phn_50hz=tr.frame_phn_50hz,
            ieeg_500hz_f16=ieeg_500_out,
            causal_50hz_f16=causal_50_out,
            prosody_50hz=tr.prosody_50hz,
            mel_norm_50hz_f16=tr.mel_norm_50hz_f16,
            cv_transition_frame_50hz=tr.cv_transition_frame_50hz,
        )

    train_out = tuple(
        _rebuild_trial(tr, feats)
        for tr, feats in zip(suite.train_trials, train_unscaled, strict=True)
    )
    val_out = tuple(_rebuild_trial(tr, _extract_unscaled(tr)) for tr in suite.val_trials)
    test_out = tuple(_rebuild_trial(tr, _extract_unscaled(tr)) for tr in suite.test_trials)
    drift_calib_out = tuple(
        _rebuild_trial(tr, _extract_unscaled(tr)) for tr in suite.drift_calib_trials
    )
    drift_eval_out = tuple(
        _rebuild_trial(tr, _extract_unscaled(tr)) for tr in suite.drift_eval_trials
    )
    return train_out, val_out, test_out, drift_calib_out, drift_eval_out


def subsample_ieeg_suite_spatial_pitch(
    suite: IEEGDatasetSuite,
    grid_stride: int,
) -> IEEGDatasetSuite:
    """Subsample an `IEEGDatasetSuite` onto `4 mm / 8 mm / 12 mm` (`grid_stride in {1, 2, 3}`).

    Re-extracts TRUE physical `8 mm / 12 mm` 2D bipolar `50 Hz` causal features (`HG1 70–105 Hz`,
    `HG2 105–150 Hz`, `LMP 0.5–22 Hz`) directly from the subsampled `500 Hz` monopolar contacts
    with per-trial filter reset and strictly `train`-only `TrainSplitScaler` fitting (`0.0`
    cross-split and `0.0` dropped-contact leakage).
    """
    if grid_stride not in (1, 2, 3):
        raise ValueError(f"grid_stride must be in (1, 2, 3), got {grid_stride}.")
    if grid_stride == 1:
        return suite

    raw_keep_idx = _select_spatial_pitch_raw_indices(
        suite.n_raw_channels, suite.ubm_channel_positions, grid_stride
    )
    n_sub = int(len(raw_keep_idx))

    if suite.n_raw_channels == 256 and n_sub in (64, 36):
        side = 8 if grid_stride == 2 else 6
        sub_bip_pairs = build_ecog_2d_grid_bipolar_pairs(
            side,
            side,
            n_grids=1,
            grid_prefixes=("G",),
            extra_orthogonal_pair_per_grid=True,
        )
        ch_names_sub = tuple(f"G{i + 1}" for i in range(n_sub))
        bipolar_topology = f"ecog_2d_grid_{4 * grid_stride}mm_physical_reextracted"
    elif suite.n_raw_channels == 128 and n_sub in (32, 18):
        side = 4 if grid_stride == 2 else 3
        sub_bip_pairs = build_ecog_2d_grid_bipolar_pairs(
            side,
            side,
            n_grids=2,
            grid_prefixes=("GA", "GB"),
            extra_orthogonal_pair_per_grid=True,
        )
        half_n = n_sub // 2
        ch_names_sub = tuple(
            [*(f"GA{i + 1}" for i in range(half_n)), *(f"GB{i + 1}" for i in range(half_n))]
        )
        bipolar_topology = f"ecog_2d_grid_{4 * grid_stride}mm_physical_reextracted"
    elif suite.n_raw_channels == 64 and n_sub in (16, 9):
        side = 4 if grid_stride == 2 else 3
        sub_bip_pairs = build_ecog_2d_grid_bipolar_pairs(
            side,
            side,
            n_grids=1,
            grid_prefixes=("G",),
            extra_orthogonal_pair_per_grid=True,
        )
        ch_names_sub = tuple(f"G{i + 1}" for i in range(n_sub))
        bipolar_topology = f"ecog_2d_grid_{4 * grid_stride}mm_physical_reextracted"
    else:
        ch_names_sub = tuple(f"S{i + 1}" for i in range(n_sub))
        sub_bip_pairs = build_seeg_bipolar_pairs(ch_names_sub)
        bipolar_topology = "seeg_subsampled_physical_reextracted"

    ubm_pos_sub = np.ascontiguousarray(suite.ubm_channel_positions[raw_keep_idx], dtype=np.float32)
    ch_valid_sub = np.ascontiguousarray(suite.channel_valid_mask[raw_keep_idx], dtype=np.bool_)
    raw_mm_sub = (ubm_pos_sub / float(UBM_POSITION_FACTOR_MM_TO_SCALED_M)).astype(np.float32)
    stu_coords_sub = np.ascontiguousarray(
        _build_bipolar_coords_from_xyz_mm(raw_mm_sub, sub_bip_pairs), dtype=np.float32
    )

    rob_med_sub = (
        np.ascontiguousarray(suite.ubm_rob_median[raw_keep_idx], dtype=np.float32)
        if (
            suite.ubm_rob_median is not None
            and suite.ubm_rob_median.shape[0] == suite.n_raw_channels
        )
        else None
    )
    rob_iqr_sub = (
        np.ascontiguousarray(suite.ubm_rob_iqr[raw_keep_idx], dtype=np.float32)
        if (
            suite.ubm_rob_iqr is not None
            and suite.ubm_rob_iqr.shape[0] == suite.n_raw_channels
        )
        else None
    )

    train_out, val_out, test_out, drift_calib_out, drift_eval_out = (
        _reextract_suite_causal_50hz_from_500hz(
            suite=suite,
            raw_keep_idx=raw_keep_idx,
            bip_pairs=sub_bip_pairs,
            ch_names_sub=ch_names_sub,
            ch_valid_sub=ch_valid_sub,
            rob_med_sub=rob_med_sub,
            rob_iqr_sub=rob_iqr_sub,
        )
    )

    pitch_mm = 4 * grid_stride
    return IEEGDatasetSuite(
        suite_name=f"{suite.suite_name}_pitch{pitch_mm}mm",
        dataset=suite.dataset,
        subject_id=suite.subject_id,
        n_raw_channels=n_sub,
        n_causal_channels=int(stu_coords_sub.shape[0]),
        ubm_channel_positions=ubm_pos_sub,
        student_coords_n4=stu_coords_sub,
        channel_valid_mask=ch_valid_sub,
        train_trials=train_out,
        val_trials=val_out,
        test_trials=test_out,
        drift_calib_trials=drift_calib_out,
        drift_eval_trials=drift_eval_out,
        lexicon_words=suite.lexicon_words,
        coordinate_space=suite.coordinate_space,
        bipolar_topology=bipolar_topology,
        ubm_rob_median=rob_med_sub,
        ubm_rob_iqr=rob_iqr_sub,
    )


def upgrade_suite_to_physical_2d_bipolar(suite: IEEGDatasetSuite) -> IEEGDatasetSuite:
    """Upgrade a legacy cached Angrick/Bouchard ECoG suite to zero-row-wrap 4 mm 2D bipolar.

    If `suite` is an older cached `Angrick` (`n_raw == 128`) or `Bouchard` (`n_raw in (128, 256)`)
    suite whose `bipolar_topology` is not already `ecog_2d_grid_4mm_adjacent*`, re-derives clean
    zero-row-wrap 4 mm 2D physical bipolar `causal_50hz_f16` and `student_coords_n4` directly from
    `ieeg_500hz_f16` (fitting `TrainSplitScaler` strictly on `train_trials` ONLY) and populates
    honest `coordinate_space` and `bipolar_topology="ecog_2d_grid_4mm_adjacent_upgraded_500hz"`.
    """
    if suite.bipolar_topology in (
        "ecog_2d_grid_4mm_adjacent",
        "ecog_2d_grid_4mm_adjacent_upgraded_500hz",
    ):
        return suite

    ds_low = suite.dataset.lower()
    sn_low = suite.suite_name.lower()
    is_angrick = "angrick" in ds_low or sn_low.startswith("angrick")
    is_bouchard = "bouchard" in ds_low or sn_low.startswith("bouchard")

    raw_mm = (
        suite.ubm_channel_positions / float(UBM_POSITION_FACTOR_MM_TO_SCALED_M)
    ).astype(np.float32)

    if is_angrick and suite.n_raw_channels == 128:
        bip_pairs = build_ecog_2d_grid_bipolar_pairs(
            8,
            8,
            n_grids=2,
            grid_prefixes=("GA", "GB"),
            extra_orthogonal_pair_per_grid=False,
        )
        ch_names = tuple([*(f"GA{i + 1}" for i in range(64)), *(f"GB{i + 1}" for i in range(64))])
        honest_coord_space = "planar_2x8x8_cortical_template_mm"
    elif is_bouchard and suite.n_raw_channels in (128, 256):
        if suite.n_raw_channels == 256:
            bip_pairs = build_ecog_2d_grid_bipolar_pairs(
                16,
                16,
                n_grids=1,
                grid_prefixes=("G",),
                extra_orthogonal_pair_per_grid=False,
            )
        else:
            bip_pairs = build_ecog_2d_grid_bipolar_pairs(
                8,
                16,
                n_grids=1,
                grid_prefixes=("G",),
                extra_orthogonal_pair_per_grid=False,
            )
        ch_names = tuple(f"G{i + 1}" for i in range(suite.n_raw_channels))
        if suite.coordinate_space != "unspecified_3d_mm":
            honest_coord_space = suite.coordinate_space
        else:
            fallback_mm = _synthesize_fallback_ecog_grid_mm(suite.n_raw_channels)
            is_fallback_planar = bool(
                np.allclose(raw_mm, fallback_mm, atol=1.0e-3)
                or not bool(np.all(np.isfinite(raw_mm)))
                or float(np.ptp(raw_mm)) < 1.0e-4
                or (
                    float(np.ptp(raw_mm[:, 0])) < 1.0e-4
                    and bool(np.allclose(raw_mm[:, 0], -52.0, atol=1.0e-3))
                )
            )
            honest_coord_space = (
                "planar_16x16_cortical_template_mm"
                if is_fallback_planar
                else "nwb_cortical_surface_mm"
            )
    else:
        return suite

    raw_keep_idx = np.arange(suite.n_raw_channels, dtype=np.int64)
    new_stu_coords = np.ascontiguousarray(
        _build_bipolar_coords_from_xyz_mm(raw_mm, bip_pairs), dtype=np.float32
    )
    train_out, val_out, test_out, drift_calib_out, drift_eval_out = (
        _reextract_suite_causal_50hz_from_500hz(
            suite=suite,
            raw_keep_idx=raw_keep_idx,
            bip_pairs=bip_pairs,
            ch_names_sub=ch_names,
            ch_valid_sub=suite.channel_valid_mask,
            rob_med_sub=suite.ubm_rob_median,
            rob_iqr_sub=suite.ubm_rob_iqr,
        )
    )

    return IEEGDatasetSuite(
        suite_name=suite.suite_name,
        dataset=suite.dataset,
        subject_id=suite.subject_id,
        n_raw_channels=suite.n_raw_channels,
        n_causal_channels=int(new_stu_coords.shape[0]),
        ubm_channel_positions=suite.ubm_channel_positions,
        student_coords_n4=new_stu_coords,
        channel_valid_mask=suite.channel_valid_mask,
        train_trials=train_out,
        val_trials=val_out,
        test_trials=test_out,
        drift_calib_trials=drift_calib_out,
        drift_eval_trials=drift_eval_out,
        lexicon_words=suite.lexicon_words,
        coordinate_space=honest_coord_space,
        bipolar_topology="ecog_2d_grid_4mm_adjacent_upgraded_500hz",
        ubm_rob_median=suite.ubm_rob_median,
        ubm_rob_iqr=suite.ubm_rob_iqr,
    )
