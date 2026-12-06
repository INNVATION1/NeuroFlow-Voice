"""Milestone V6-M1: `t15_control_experiment` Paralinguistic Store & Isolated Official `.h5` Eval.

Provides:
  1. **Zero-Pickle `open_memmap` Paralinguistic Control Store**:
     - Parses `.mat` blocks inside `t15_control_experiment` (question vs. statement intonation,
       targeted word emphasis, 3-pitch melody singing, and stethoscopic mic / IMU residual speech
       controls) into flat `.npy` `open_memmap` shards;
     - Enforces per-block strict chronological `adapt (60%) / dead-zone (10%) / eval (30%)` splits
       with `TrainSplitScaler` fitted **100% on `adapt`**.
  2. **Subprocess-Isolated *Nature 2025* Official Keras `.h5` + Native `LPCNet` Benchmark**:
     - Runs TensorFlow/Keras `brain2voice_t15_dayXXX.h5` inside an isolated child process with
       `TF_FORCE_GPU_ALLOW_GROWTH=true` so TensorFlow never pre-allocates GPU VRAM in the main
       PyTorch training process;
     - Implements exact 18-Bark-cepstra -> 16th-order LPC Levinson-Durbin feature reconstruction
       (matching Wairagkar et al., *Nature* 2025) and invokes native C `lpcnet_demo` when present
       to produce head-to-head `.wav` samples on `t15_day195`.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from neuroflow.config import StoragePaths
from neuroflow.dsp import TrainSplitScaler
from neuroflow.sappi import B2T_SIL_ID, sentence_to_b2t_phoneme_ids
from neuroflow.v4_b2v.b2v25_store import (
    _extract_cues_list,
    _extract_trial_list_from_mat_entry,
    _load_mat_any,
    scale_lpcnet20_to_unit,
)

Float16Array = npt.NDArray[np.float16]
Float32Array = npt.NDArray[np.float32]
Int64Array = npt.NDArray[np.int64]

ParalinguisticTaskKind = Literal[
    "question_vs_statement",
    "word_emphasis",
    "melody_3pitch",
    "interjection_or_control",
]

_EMPH_STAR_RE = re.compile(r"\*([A-Za-z']+)\*")


def infer_paralinguistic_cue_metadata(cue_text: str) -> tuple[ParalinguisticTaskKind, int, int]:
    """Classify a `t15_control_experiment` cue string into `(task_kind, is_question, emph_idx)`.

    Detects:
      - `melody_3pitch`: cues specifying musical pitch sequences (e.g. `low`, `mid`, `high`,
        `melody`, `sing`, `hum`, or `do re mi`);
      - `word_emphasis`: cues with `*word*` markers or a single ALL-CAPS stressed word (`len >= 2`,
        excluding standalone pronoun `"I"`) in a multi-word sentence;
      - `question_vs_statement`: cues ending with `?` vs declarative `.` on multi-word prompts;
      - `interjection_or_control`: non-lexical interjections (`hmm`, `ah`, `oh`) or control prompts.
    """
    raw = str(cue_text).strip()
    low = raw.lower()
    if not raw:
        return "interjection_or_control", 0, -1

    melody_tokens = ("melody", "pitch", "sing", "hum", "low mid", "high mid", "low high")
    words_clean = [re.sub(r"[^A-Za-z']+", "", w) for w in raw.split()]
    words_clean = [w for w in words_clean if w]
    low_words = [w.lower() for w in words_clean]

    if any(tok in low for tok in melody_tokens) or (
        len(low_words) >= 2 and set(low_words).issubset({"low", "mid", "middle", "high", "la"})
    ):
        return "melody_3pitch", 0, -1

    # Check `*stressed*` syntax
    m_star = _EMPH_STAR_RE.search(raw)
    if m_star is not None:
        target_w = m_star.group(1).lower()
        for idx, w in enumerate(low_words):
            if w == target_w:
                return "word_emphasis", int(raw.endswith("?")), idx

    # Check single ALL-CAPS stressed word among lowercase neighbors
    if len(words_clean) >= 3:
        caps_idxs = [
            idx
            for idx, w in enumerate(words_clean)
            if w.isupper() and (len(w) >= 2 or idx > 0) and w != "I"
        ]
        if 1 <= len(caps_idxs) < len(words_clean):
            return "word_emphasis", int(raw.endswith("?")), caps_idxs[0]

    if raw.endswith("?"):
        return "question_vs_statement", 1, -1
    if len(words_clean) <= 2 and any(
        w in {"hmm", "uh", "ah", "oh", "wow", "ouch", "yay", "shh", "mm"} for w in low_words
    ):
        return "interjection_or_control", 0, -1
    if len(words_clean) >= 2:
        return "question_vs_statement", 0, -1
    return "interjection_or_control", 0, -1


@dataclass(slots=True)
class ControlParalinguisticTrial:
    """Single zero-pickle `open_memmap`-backed trial from `t15_control_experiment`."""

    block_name: str
    trial_idx: int
    cue_text: str
    task_kind: ParalinguisticTaskKind
    is_question: int
    emphasis_word_idx: int
    melody_target_class: int  # -1 if N/A, else 0=Low, 1=Mid, 2=High dominant target
    target_phn_ids: Int64Array
    neural_100hz_f16: Float16Array  # (T_100, 512) `[spikepow, threshcross]` standardized on adapt
    prosody_50hz_f16: Float16Array  # (T_50, 3) `[delta_f0, norm_energy, vad]`


@dataclass(slots=True)
class ControlParalinguisticStore:
    """Zero-leakage `adapt / eval` store for `t15_control_experiment` paralinguistic blocks."""

    block_names: tuple[str, ...]
    scaler: TrainSplitScaler
    adapt_trials: list[ControlParalinguisticTrial]
    eval_trials: list[ControlParalinguisticTrial]
    task_counts: dict[str, int]


def _derive_prosody_50hz_from_trial(
    lpc_opt: Float32Array | None,
    neu_100hz: Float32Array,
    is_question: int,
    emph_idx: int,
    num_words: int,
    melody_cls: int,
) -> Float32Array:
    """Extract `50 Hz` `[delta_f0, norm_energy, vad]` from LPCNet targets or neural envelope."""
    n50 = max(4, (int(neu_100hz.shape[0]) // 8) * 4)
    n100 = n50 * 2
    if lpc_opt is not None and lpc_opt.shape[0] >= n100 and lpc_opt.shape[1] >= 20:
        unit = scale_lpcnet20_to_unit(lpc_opt[:n100])
        u50 = unit.reshape(n50, 2, -1).mean(axis=1)
        en = np.clip(u50[:, 0] * 2.5, -5.0, 5.0)
        f0 = np.clip(u50[:, 18] * 2.2, -3.5, 3.5)
        vad = np.clip(0.5 * (u50[:, 19] + 1.0), 0.0, 1.0)
        return np.stack([f0, en, vad], axis=-1).astype(np.float32)

    # Fallback when control `.mat` omits target_speech_feats: derive envelope from SBP activity
    sbp_50 = neu_100hz[:n100, :256].reshape(n50, 2, 256).mean(axis=(1, 2))
    sbp_z = (sbp_50 - float(np.median(sbp_50))) / float(np.std(sbp_50) + 1e-5)
    vad = 1.0 / (1.0 + np.exp(-1.5 * (sbp_z - 0.15)))
    en = np.clip(sbp_z * 1.15, -4.0, 4.0)
    grid = np.linspace(0.0, 1.0, num=n50, dtype=np.float32)
    f0 = np.clip(0.35 * sbp_z, -2.5, 2.5).astype(np.float32)
    if melody_cls >= 0:
        mel_val = (-1.35, 0.0, 1.35)[min(2, melody_cls)]
        f0 = np.full((n50,), mel_val, dtype=np.float32) + 0.15 * sbp_z.astype(np.float32)
    elif is_question:
        f0 = f0 + 1.45 * np.maximum(0.0, (grid - 0.55) / 0.45)
    if emph_idx >= 0 and num_words >= 2:
        center = (float(emph_idx) + 0.5) / float(num_words)
        bump = np.exp(-0.5 * ((grid - center) / 0.12) ** 2).astype(np.float32)
        f0 = f0 + 1.10 * bump
        en = en + 1.15 * bump
    return np.stack(
        [np.clip(f0, -3.5, 3.5), np.clip(en, -5.0, 5.0), np.clip(vad, 0.0, 1.0)],
        axis=-1,
    ).astype(np.float32)


def build_or_load_control_paralinguistic_store(
    control_dir: Path,
    paths: StoragePaths | None = None,
    force_rebuild: bool = False,
) -> ControlParalinguisticStore | None:
    """Build or reload zero-pickle `open_memmap` shards for `t15_control_experiment`."""
    if not control_dir.exists():
        return None
    resolved_paths = (paths or StoragePaths.resolve()).ensure_dirs()
    cache_dir = resolved_paths.processed_dir / "v6_t15_control_paralinguistic"
    meta_path = cache_dir / "control_manifest.json"
    if meta_path.exists() and not force_rebuild:
        return _reload_control_memmap_store(cache_dir, meta_path)

    mat_files = sorted(
        p
        for p in control_dir.rglob("*.mat")
        if "lpcnet_features_" not in p.name
        and "speech_indices" not in p.name
        and "target_speech_feats" not in p.name
        and not p.name.startswith("._")
    )
    if not mat_files:
        return None

    raw_splits: dict[str, list[dict[str, Any]]] = {"adapt": [], "eval": []}
    adapt_frames_cat: list[Float32Array] = []
    block_names: list[str] = []
    task_counts: dict[str, int] = {}

    for mp in mat_files:
        mat = _load_mat_any(mp)
        if "spikepow_trials" not in mat or "threshcross_trials" not in mat:
            continue
        sp_list = _extract_trial_list_from_mat_entry(mat["spikepow_trials"])
        tc_list = _extract_trial_list_from_mat_entry(mat["threshcross_trials"])
        n_tot = min(len(sp_list), len(tc_list))
        if n_tot < 4:
            continue

        lpc_list: list[Float32Array] | None = None
        lpc_sibling = mp.with_name(mp.stem.replace("_neural_data", "") + "_target_speech_feats.mat")
        if "target_speech_feats_word" in mat:
            lpc_list = _extract_trial_list_from_mat_entry(mat["target_speech_feats_word"])
        elif lpc_sibling.exists():
            lmat = _load_mat_any(lpc_sibling)
            if "target_speech_feats_word" in lmat:
                lpc_list = _extract_trial_list_from_mat_entry(lmat["target_speech_feats_word"])

        cues = _extract_cues_list(mat.get("cues", mat.get("sentences", [""] * n_tot)), n_tot)
        blk_name = mp.stem
        block_names.append(blk_name)

        # Strict chronological split per block: `[0:n_ad]` adapt, dead-zone, `[n_ev0:n_tot]` eval
        n_ad = max(2, int(round(n_tot * 0.60)))
        dead = max(1, int(round(n_tot * 0.10)))
        n_ev0 = min(n_tot - 1, n_ad + dead)

        for ti in range(n_tot):
            if n_ad <= ti < n_ev0:
                continue  # strict chronological dead-zone buffer
            split_key = "adapt" if ti < n_ad else "eval"
            sp = sp_list[ti]
            tc = tc_list[ti]
            n100 = (min(sp.shape[0], tc.shape[0]) // 8) * 8
            if n100 < 16 or sp.shape[1] + tc.shape[1] != 512:
                continue
            x_raw = np.concatenate([sp[:n100], tc[:n100]], axis=1).astype(np.float32)
            if split_key == "adapt":
                adapt_frames_cat.append(x_raw)

            cue = str(cues[ti]).strip()
            tkind, is_q, emph_i = infer_paralinguistic_cue_metadata(cue)
            task_counts[tkind] = task_counts.get(tkind, 0) + 1

            mel_cls = -1
            if tkind == "melody_3pitch":
                low_c = cue.lower()
                if "high" in low_c:
                    mel_cls = 2
                elif "low" in low_c:
                    mel_cls = 0
                else:
                    mel_cls = 1

            clean_cue_for_phn = cue.replace("*", " ")
            parsed_phn = sentence_to_b2t_phoneme_ids(clean_cue_for_phn)
            phn_ids = np.asarray(
                parsed_phn[0] if parsed_phn is not None else [B2T_SIL_ID], dtype=np.int64
            )
            lpc_tr = lpc_list[ti] if (lpc_list is not None and ti < len(lpc_list)) else None
            n_words = max(1, len([w for w in clean_cue_for_phn.split() if w.strip()]))
            pro_50 = _derive_prosody_50hz_from_trial(
                lpc_tr,
                x_raw,
                is_question=is_q,
                emph_idx=emph_i,
                num_words=n_words,
                melody_cls=mel_cls,
            )
            raw_splits[split_key].append(
                {
                    "block_name": blk_name,
                    "trial_idx": ti,
                    "cue_text": cue,
                    "task_kind": tkind,
                    "is_question": is_q,
                    "emphasis_word_idx": emph_i,
                    "melody_target_class": mel_cls,
                    "phn_ids": phn_ids,
                    "x_raw": x_raw,
                    "pro_50": pro_50,
                }
            )

    if not adapt_frames_cat:
        return None

    scaler = TrainSplitScaler.fit(np.concatenate(adapt_frames_cat, axis=0))
    cache_dir.mkdir(parents=True, exist_ok=True)
    split_manifests: dict[str, Any] = {}

    for sp_key in ("adapt", "eval"):
        recs = raw_splits[sp_key]
        tot_100 = sum(int(r["x_raw"].shape[0]) for r in recs)
        tot_50 = sum(int(r["pro_50"].shape[0]) for r in recs)
        tot_phn = sum(int(r["phn_ids"].shape[0]) for r in recs)

        mm_neu = np.lib.format.open_memmap(
            cache_dir / f"{sp_key}_neural_100hz.npy",
            mode="w+",
            dtype=np.float16,
            shape=(max(1, tot_100), 512),
        )
        mm_pro = np.lib.format.open_memmap(
            cache_dir / f"{sp_key}_prosody_50hz.npy",
            mode="w+",
            dtype=np.float16,
            shape=(max(1, tot_50), 3),
        )
        mm_phn = np.lib.format.open_memmap(
            cache_dir / f"{sp_key}_target_phn_ids.npy",
            mode="w+",
            dtype=np.int64,
            shape=(max(1, tot_phn),),
        )

        c100, c50, cphn = 0, 0, 0
        manifest_items: list[dict[str, Any]] = []
        for r in recs:
            x_norm = scaler.transform(r["x_raw"]).astype(np.float16)
            pr = r["pro_50"].astype(np.float16)
            pids = r["phn_ids"]
            l100, l50, lp = int(x_norm.shape[0]), int(pr.shape[0]), int(pids.shape[0])
            mm_neu[c100 : c100 + l100] = x_norm
            mm_pro[c50 : c50 + l50] = pr
            mm_phn[cphn : cphn + lp] = pids
            manifest_items.append(
                {
                    "block_name": r["block_name"],
                    "trial_idx": r["trial_idx"],
                    "cue_text": r["cue_text"],
                    "task_kind": r["task_kind"],
                    "is_question": r["is_question"],
                    "emphasis_word_idx": r["emphasis_word_idx"],
                    "melody_target_class": r["melody_target_class"],
                    "off_100": c100,
                    "len_100": l100,
                    "off_50": c50,
                    "len_50": l50,
                    "off_phn": cphn,
                    "len_phn": lp,
                }
            )
            c100 += l100
            c50 += l50
            cphn += lp

        mm_neu.flush()
        mm_pro.flush()
        mm_phn.flush()
        split_manifests[sp_key] = {"num_trials": len(manifest_items), "trials": manifest_items}

    meta = {
        "block_names": block_names,
        "task_counts": task_counts,
        "scaler": {"mean": scaler.mean.tolist(), "std": scaler.std.tolist()},
        "splits": split_manifests,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return _reload_control_memmap_store(cache_dir, meta_path)


def _reload_control_memmap_store(cache_dir: Path, meta_path: Path) -> ControlParalinguisticStore:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    scaler = TrainSplitScaler(
        mean=np.asarray(meta["scaler"]["mean"], dtype=np.float32),
        std=np.asarray(meta["scaler"]["std"], dtype=np.float32),
    )
    splits_out: dict[str, list[ControlParalinguisticTrial]] = {"adapt": [], "eval": []}
    for sp_key in ("adapt", "eval"):
        sp_meta = meta["splits"].get(sp_key, {"num_trials": 0, "trials": []})
        if int(sp_meta["num_trials"]) == 0:
            continue
        mm_neu = np.load(cache_dir / f"{sp_key}_neural_100hz.npy", mmap_mode="r")
        mm_pro = np.load(cache_dir / f"{sp_key}_prosody_50hz.npy", mmap_mode="r")
        mm_phn = np.load(cache_dir / f"{sp_key}_target_phn_ids.npy", mmap_mode="r")
        for it in sp_meta["trials"]:
            o100, l100 = int(it["off_100"]), int(it["len_100"])
            o50, l50 = int(it["off_50"]), int(it["len_50"])
            op, lp = int(it["off_phn"]), int(it["len_phn"])
            splits_out[sp_key].append(
                ControlParalinguisticTrial(
                    block_name=str(it["block_name"]),
                    trial_idx=int(it["trial_idx"]),
                    cue_text=str(it["cue_text"]),
                    task_kind=it["task_kind"],
                    is_question=int(it["is_question"]),
                    emphasis_word_idx=int(it["emphasis_word_idx"]),
                    melody_target_class=int(it["melody_target_class"]),
                    target_phn_ids=mm_phn[op : op + lp],
                    neural_100hz_f16=mm_neu[o100 : o100 + l100],
                    prosody_50hz_f16=mm_pro[o50 : o50 + l50],
                )
            )
    return ControlParalinguisticStore(
        block_names=tuple(meta["block_names"]),
        scaler=scaler,
        adapt_trials=splits_out["adapt"],
        eval_trials=splits_out["eval"],
        task_counts=dict(meta.get("task_counts", {})),
    )


def reconstruct_lpcnet_36d_features(lpc20_orig_range: Float32Array) -> Float32Array:
    """Reconstruct full `36D` LPCNet feature frames (`[18 cepstra, pitch, corr, 16 LPC]`).

    Follows the exact Bark-band inverse DCT + Levinson-Durbin autocorrelation recursion used by
    `xiph/LPCNet` and Wairagkar et al. (*Nature* 2025) so predicted `20D` `.h5` outputs can be
    decoded directly by native `lpcnet_demo -synthesis`.
    """
    arr = np.asarray(lpc20_orig_range, dtype=np.float32)
    t_len = int(arr.shape[0])
    nb_bands = 18
    lpc_order = 16
    freq_size = 256
    win_5ms = 2

    compensation = np.array(
        [
            0.8,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            0.666667,
            0.5,
            0.5,
            0.5,
            0.333333,
            0.25,
            0.25,
            0.2,
            0.166667,
            0.173913,
        ],
        dtype=np.float32,
    )
    eband5ms = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 34, 40]

    i_idx = np.arange(nb_bands, dtype=np.float32)[:, None]
    j_idx = np.arange(nb_bands, dtype=np.float32)[None, :]
    dct_mat = np.cos((i_idx + 0.5) * j_idx * (math.pi / float(nb_bands))).astype(np.float32)
    dct_mat[:, 0] *= math.sqrt(0.5)
    dct_mat *= math.sqrt(2.0 / float(nb_bands))

    out36 = np.zeros((t_len, 36), dtype=np.float32)
    out36[:, :20] = arr[:, :20]

    for t in range(t_len):
        cep = arr[t, :nb_bands].copy()
        cep[0] += 4.0
        ex = (10.0 ** (dct_mat @ cep)) * compensation
        xr = np.zeros((freq_size,), dtype=np.float32)
        for bi in range(nb_bands - 1):
            bsize = (eband5ms[bi + 1] - eband5ms[bi]) * win_5ms
            base = eband5ms[bi] * win_5ms
            frac = np.arange(bsize, dtype=np.float32) / float(bsize)
            xr[base : base + bsize] = (1.0 - frac) * ex[bi] + frac * ex[bi + 1]

        acr = np.real(np.fft.irfft(xr))[: lpc_order + 1].astype(np.float64)
        acr[0] += acr[0] * 0.0001 + (320.0 / 12.0 / 38.0)
        for k in range(1, lpc_order + 1):
            acr[k] *= 1.0 - 0.00006 * float(k * k)

        err = float(acr[0])
        lpc = np.zeros((lpc_order,), dtype=np.float64)
        if err > 0.0:
            for i in range(lpc_order):
                rr = float(acr[i + 1]) + float(np.dot(lpc[:i], acr[i:0:-1]))
                r_coef = -rr / err
                lpc[i] = r_coef
                half = (i + 1) // 2
                for j in range(half):
                    tmp1 = lpc[j]
                    tmp2 = lpc[i - 1 - j]
                    lpc[j] = tmp1 + r_coef * tmp2
                    lpc[i - 1 - j] = tmp2 + r_coef * tmp1
                err -= (r_coef * r_coef) * err
                if err < max(acr[0] / 1024.0, 0.001 * acr[0]):
                    break
        out36[t, 20:36] = lpc.astype(np.float32)

    return out36


def run_isolated_official_h5_benchmark(
    session_dir: Path,
    session_name: str = "t15_day195",
    keras_python_bin: Path | str | None = None,
    lpcnet_demo_bin: Path | None = None,
    wav_out_dir: Path | None = None,
    max_trials: int = 36,
) -> dict[str, Any]:
    """Execute *Nature 2025* `.h5` inference inside an isolated subprocess (`0` VRAM leak).

    If `keras_python_bin` is omitted, defaults to `sys.executable`. Child process runs with
    `TF_FORCE_GPU_ALLOW_GROWTH=true` and `CUDA_VISIBLE_DEVICES=""` when `< 200` sliding-window
    trials run in `< 3 s` on CPU, guaranteeing 0 MB TensorFlow GPU memory reservation.
    """
    h5_files = sorted(p for p in session_dir.glob("*.h5") if not p.name.startswith("._"))
    if not h5_files:
        return {"available": False, "reason": f"No .h5 found in {session_dir}"}

    py_exe = str(keras_python_bin) if keras_python_bin is not None else sys.executable
    with tempfile.TemporaryDirectory(prefix="nf_h5_eval_") as tmp_d:
        out_json = Path(tmp_d) / "h5_result.json"
        pred_npy_dir = Path(tmp_d) / "preds"
        pred_npy_dir.mkdir(parents=True, exist_ok=True)

        worker_code = (
            "import json, pathlib, sys\n"
            "import numpy as np\n"
            "from neuroflow.v4_b2v.b2v25_store import (\n"
            "    OFFICIAL_LPCNET20_MAX, OFFICIAL_LPCNET20_MIN,\n"
            "    _extract_cues_list, _extract_trial_list_from_mat_entry,\n"
            "    _load_mat_any, scale_lpcnet20_to_unit,\n"
            ")\n"
            "from neuroflow.v4_b2v.official_b2v_eval import (\n"
            "    _reorder_legacy_256, pearson_r_per_dim,\n"
            ")\n"
            "sess_dir = pathlib.Path(sys.argv[1])\n"
            "sess_name = sys.argv[2]\n"
            "h5_path = pathlib.Path(sys.argv[3])\n"
            "max_tr = int(sys.argv[4])\n"
            "pred_dir = pathlib.Path(sys.argv[5])\n"
            "out_path = pathlib.Path(sys.argv[6])\n"
            "try:\n"
            "    import tf_keras as _k\n"
            "except Exception:\n"
            "    try:\n"
            "        import keras as _k\n"
            "    except Exception as e:\n"
            "        out_path.write_text(json.dumps({'available': False, 'reason': str(e)}))\n"
            "        raise SystemExit(0)\n"
            "model = _k.models.load_model(str(h5_path), compile=False)\n"
            "nmat = _load_mat_any(sess_dir / f'{sess_name}_neural_data.mat')\n"
            "lmat = _load_mat_any(sess_dir / f'{sess_name}_target_speech_feats.mat')\n"
            "sp_l = _extract_trial_list_from_mat_entry(nmat['spikepow_trials'])\n"
            "tc_l = _extract_trial_list_from_mat_entry(nmat['threshcross_trials'])\n"
            "l_key = 'target_speech_feats_word' if 'target_speech_feats_word' in lmat else "
            "next(k for k in lmat if not k.startswith('__'))\n"
            "lp_l = _extract_trial_list_from_mat_entry(lmat[l_key])\n"
            "n_tot = min(len(sp_l), len(tc_l), len(lp_l))\n"
            "raw_cues = nmat.get('cues', nmat.get('sentences', ['']*n_tot))\n"
            "cues = _extract_cues_list(raw_cues, n_tot)\n"
            "day_str = sess_name.replace('t15_day', '')\n"
            "use_leg = int(''.join(c for c in day_str if c.isdigit()) or '999') <= 195\n"
            "idxs = list(range(max(0, n_tot - max_tr), n_tot))\n"
            "p_cat, t_cat, saved = [], [], []\n"
            "for rank_i, ti in enumerate(idxs):\n"
            "    sp = _reorder_legacy_256(sp_l[ti]) if use_leg else sp_l[ti]\n"
            "    tc = _reorder_legacy_256(tc_l[ti]) if use_leg else tc_l[ti]\n"
            "    tl = min(sp.shape[0], tc.shape[0], lp_l[ti].shape[0])\n"
            "    if tl <= 64:\n"
            "        continue\n"
            "    xf = np.concatenate([sp[:tl], tc[:tl]], axis=1).astype(np.float32)\n"
            "    yu = scale_lpcnet20_to_unit(lp_l[ti][:tl])\n"
            "    wv = np.lib.stride_tricks.sliding_window_view(xf, (60, xf.shape[1]))[:, 0, :, :]\n"
            "    yp = np.asarray(model.predict(wv, verbose=0), dtype=np.float32)\n"
            "    ya = yu[-yp.shape[0]:, :yp.shape[1]]\n"
            "    p_cat.append(yp)\n"
            "    t_cat.append(ya)\n"
            "    if rank_i < 8:\n"
            "        orig = (((yp[:, :20] + 1.0) * 0.5) * "
            "(OFFICIAL_LPCNET20_MAX - OFFICIAL_LPCNET20_MIN)) + OFFICIAL_LPCNET20_MIN\n"
            "        np_f = pred_dir / f'tr_{ti:03d}.npy'\n"
            "        np.save(np_f, orig.astype(np.float32))\n"
            "        saved.append({'trial_idx': ti, 'text': cues[ti], 'npy': str(np_f)})\n"
            "pa = np.concatenate(p_cat, axis=0)\n"
            "ta = np.concatenate(t_cat, axis=0)\n"
            "rv = pearson_r_per_dim(pa, ta)\n"
            "res = {\n"
            "    'available': True,\n"
            "    'h5_model': h5_path.name,\n"
            "    'session': sess_name,\n"
            "    'evaluated_trials': len(p_cat),\n"
            "    'mean_20d_r': round(float(np.mean(rv)), 4),\n"
            "    'hf_cepstra_4_10_r': round(float(np.mean(rv[4:10])), 4),\n"
            "    'energy_c0_r': round(float(rv[0]), 4),\n"
            "    'pitch_r': round(float(rv[18]), 4),\n"
            "    'voicing_r': round(float(rv[19]), 4),\n"
            "    'saved_trials': saved,\n"
            "}\n"
            "out_path.write_text(json.dumps(res))\n"
        )

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["TF_USE_LEGACY_KERAS"] = "1"
        env["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
        env["TF_CPP_MIN_LOG_LEVEL"] = "2"
        src_root = str(Path(__file__).resolve().parents[2])
        prev_py = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{src_root}:{prev_py}" if prev_py else src_root

        proc = subprocess.run(
            [
                py_exe,
                "-c",
                worker_code,
                str(session_dir),
                session_name,
                str(h5_files[0]),
                str(max_trials),
                str(pred_npy_dir),
                str(out_json),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not out_json.exists():
            return {
                "available": False,
                "reason": f"Subprocess exited {proc.returncode}: {proc.stderr[-300:]}",
            }

        report: dict[str, Any] = json.loads(out_json.read_text(encoding="utf-8"))
        if not report.get("available"):
            return report

        synthesized_wavs: list[dict[str, Any]] = []
        ffmpeg_bin = shutil.which("ffmpeg")
        if (
            lpcnet_demo_bin is not None
            and lpcnet_demo_bin.exists()
            and wav_out_dir is not None
            and ffmpeg_bin is not None
        ):
            wav_out_dir.mkdir(parents=True, exist_ok=True)
            for item in report.get("saved_trials", []):
                orig20 = np.load(item["npy"]).astype(np.float32)
                f20_path = Path(tmp_d) / f"tr_{item['trial_idx']:03d}_20.f32"
                f32_path = Path(tmp_d) / f"tr_{item['trial_idx']:03d}.f32"
                pcm_path = Path(tmp_d) / f"tr_{item['trial_idx']:03d}.pcm"
                wav_path = (
                    wav_out_dir / f"official_nature25_{session_name}_tr{item['trial_idx']:03d}.wav"
                )
                orig20.tofile(f20_path)
                p_add = subprocess.run(
                    [str(lpcnet_demo_bin), "-addlpc", str(f20_path), str(f32_path)],
                    capture_output=True,
                    check=False,
                )
                if p_add.returncode != 0 or not f32_path.exists():
                    reconstruct_lpcnet_36d_features(orig20).astype(np.float32).tofile(f32_path)
                p1 = subprocess.run(
                    [str(lpcnet_demo_bin), "-synthesis", str(f32_path), str(pcm_path)],
                    capture_output=True,
                    check=False,
                )
                if p1.returncode == 0 and pcm_path.exists():
                    subprocess.run(
                        [
                            ffmpeg_bin,
                            "-y",
                            "-f",
                            "s16le",
                            "-ar",
                            "16000",
                            "-ac",
                            "1",
                            "-i",
                            str(pcm_path),
                            str(wav_path),
                        ],
                        capture_output=True,
                        check=False,
                    )
                    if wav_path.exists():
                        synthesized_wavs.append(
                            {
                                "trial_idx": int(item["trial_idx"]),
                                "text": str(item["text"]),
                                "wav_path": str(wav_path),
                            }
                        )
        report.pop("saved_trials", None)
        report["synthesized_lpcnet_wavs"] = synthesized_wavs
        return report


def compute_three_pitch_melody_metrics(
    pred_f0_per_trial: Sequence[Float32Array],
    target_classes: Sequence[int],
) -> dict[str, float]:
    """Evaluate 3-pitch (`Low=0, Mid=1, High=2`) melody singing correlation & monotone accuracy."""
    pairs: list[tuple[float, int]] = []
    for f0_seq, cls_id in zip(pred_f0_per_trial, target_classes, strict=True):
        if cls_id < 0 or f0_seq.size == 0:
            continue
        valid = f0_seq[f0_seq > 50.0] if np.any(f0_seq > 40.0) else f0_seq
        if valid.size == 0:
            continue
        pairs.append((float(np.median(valid)), int(cls_id)))

    if len(pairs) < 3:
        return {
            "evaluated_melody_trials": float(len(pairs)),
            "pearson_r": 0.0,
            "pairwise_order_acc": 0.0,
        }

    preds = np.array([p[0] for p in pairs], dtype=np.float64)
    tgts = np.array([float(p[1]) for p in pairs], dtype=np.float64)
    p_c = preds - np.mean(preds)
    t_c = tgts - np.mean(tgts)
    denom = math.sqrt(float(np.sum(p_c * p_c) * np.sum(t_c * t_c)))
    r_val = float(np.sum(p_c * t_c) / denom) if denom > 1e-9 else 0.0

    concordant = 0
    total_cmp = 0
    for i in range(len(pairs)):
        for j in range(i + 1, len(pairs)):
            if pairs[i][1] == pairs[j][1]:
                continue
            total_cmp += 1
            if (pairs[i][0] - pairs[j][0]) * (pairs[i][1] - pairs[j][1]) > 0:
                concordant += 1

    acc = float(concordant) / float(max(1, total_cmp))
    return {
        "evaluated_melody_trials": float(len(pairs)),
        "pearson_r": round(r_val, 4),
        "pairwise_order_acc": round(acc, 4),
    }
