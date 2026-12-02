"""Optional head-to-head benchmark against official *Nature 2025* `.h5` & control sessions.

Lazily imports `keras` / `tensorflow` ONLY if installed on the Colab GPU VM so local environments
stay lean (`zero` TensorFlow dependency required locally) and `mypy --strict` passes cleanly.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from neuroflow.v4_b2v.b2v25_store import (
    _extract_cues_list,
    _extract_trial_list_from_mat_entry,
    _load_mat_any,
    scale_lpcnet20_to_unit,
)

Float32Array = npt.NDArray[np.float32]

# Official 1-indexed 256-electrode Legacy Mapping for `t15_day025 .. t15_day195` `.h5` models
T15_LEGACY_ELECTRODE_MAPPING_256: tuple[int, ...] = (
    63,
    64,
    62,
    61,
    59,
    58,
    60,
    54,
    57,
    50,
    53,
    49,
    52,
    45,
    55,
    44,
    56,
    39,
    51,
    43,
    46,
    38,
    48,
    37,
    47,
    36,
    42,
    35,
    41,
    34,
    40,
    33,
    96,
    90,
    95,
    89,
    94,
    88,
    93,
    87,
    92,
    82,
    86,
    81,
    91,
    77,
    85,
    83,
    84,
    78,
    80,
    73,
    79,
    74,
    75,
    76,
    71,
    72,
    68,
    69,
    66,
    70,
    65,
    67,
    128,
    120,
    127,
    119,
    126,
    118,
    125,
    117,
    124,
    116,
    123,
    115,
    122,
    114,
    121,
    113,
    112,
    111,
    109,
    110,
    107,
    108,
    106,
    105,
    104,
    103,
    102,
    101,
    100,
    99,
    97,
    98,
    32,
    30,
    31,
    29,
    28,
    27,
    26,
    25,
    24,
    23,
    22,
    21,
    20,
    19,
    18,
    16,
    17,
    7,
    15,
    6,
    14,
    5,
    13,
    4,
    12,
    3,
    11,
    2,
    10,
    1,
    9,
    8,
    191,
    192,
    190,
    189,
    187,
    186,
    188,
    182,
    185,
    178,
    181,
    177,
    180,
    173,
    183,
    172,
    184,
    167,
    179,
    171,
    174,
    166,
    176,
    165,
    175,
    164,
    170,
    163,
    169,
    162,
    168,
    161,
    224,
    218,
    223,
    217,
    222,
    216,
    221,
    215,
    220,
    210,
    214,
    209,
    219,
    205,
    213,
    211,
    212,
    206,
    208,
    201,
    207,
    202,
    203,
    204,
    199,
    200,
    196,
    197,
    194,
    198,
    193,
    195,
    256,
    248,
    255,
    247,
    254,
    246,
    253,
    245,
    252,
    244,
    251,
    243,
    250,
    242,
    249,
    241,
    240,
    239,
    237,
    238,
    235,
    236,
    234,
    233,
    232,
    231,
    230,
    229,
    228,
    227,
    225,
    226,
    160,
    158,
    159,
    157,
    156,
    155,
    154,
    153,
    152,
    151,
    150,
    149,
    148,
    147,
    146,
    144,
    145,
    135,
    143,
    134,
    142,
    133,
    141,
    132,
    140,
    131,
    139,
    130,
    138,
    129,
    137,
    136,
)


def pearson_r_per_dim(pred_td: Float32Array, tgt_td: Float32Array) -> Float32Array:
    """Compute column-wise Pearson correlation `r` across `T` frames."""
    n = min(pred_td.shape[0], tgt_td.shape[0])
    d = min(pred_td.shape[1], tgt_td.shape[1])
    if n < 6 or d == 0:
        return np.zeros((d,), dtype=np.float32)
    x = pred_td[:n, :d].astype(np.float64) - np.mean(pred_td[:n, :d], axis=0, dtype=np.float64)
    y = tgt_td[:n, :d].astype(np.float64) - np.mean(tgt_td[:n, :d], axis=0, dtype=np.float64)
    num = np.sum(x * y, axis=0)
    den = np.sqrt(np.sum(x * x, axis=0) * np.sum(y * y, axis=0))
    return np.where(den > 1e-9, num / np.maximum(den, 1e-9), 0.0).astype(np.float32)


def _reorder_legacy_256(arr_t256: Float32Array) -> Float32Array:
    idx = np.asarray(T15_LEGACY_ELECTRODE_MAPPING_256, dtype=np.int64) - 1
    step1 = arr_t256[:, idx]
    return step1[:, idx].astype(np.float32, copy=False)


def evaluate_official_keras_h5_baseline(
    session_dir: Path,
    session_name: str,
    max_trials: int = 24,
    window_bins: int = 60,
) -> dict[str, Any]:
    """Run official `brain2voice_t15_dayXXX.h5` if present & `keras` is installed."""
    h5_candidates = sorted(p for p in session_dir.glob("*.h5") if not p.name.startswith("._"))
    if not h5_candidates:
        return {"available": False, "reason": f"No .h5 model found in {session_dir}"}

    try:
        keras_models = importlib.import_module("keras.models")
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "reason": f"keras not installed ({exc})"}

    neur_path = session_dir / f"{session_name}_neural_data.mat"
    lpc_path = session_dir / f"{session_name}_target_speech_feats.mat"
    if not neur_path.exists() or not lpc_path.exists():
        return {"available": False, "reason": "Missing neural_data.mat or target_speech_feats.mat"}

    model = keras_models.load_model(str(h5_candidates[0]), compile=False)
    neur_mat = _load_mat_any(neur_path)
    lpc_mat = _load_mat_any(lpc_path)
    sp_list = _extract_trial_list_from_mat_entry(neur_mat["spikepow_trials"])
    tc_list = _extract_trial_list_from_mat_entry(neur_mat["threshcross_trials"])
    lpc_key = (
        "target_speech_feats_word"
        if "target_speech_feats_word" in lpc_mat
        else next(k for k in lpc_mat if not k.startswith("__"))
    )
    lpc_list = _extract_trial_list_from_mat_entry(lpc_mat[lpc_key])

    day_digits = "".join(ch for ch in session_name.replace("t15_day", "") if ch.isdigit())
    day_num = int(day_digits) if day_digits else 999
    use_legacy_reorder = day_num <= 195

    n_tot = min(len(sp_list), len(tc_list), len(lpc_list))
    eval_indices = list(range(max(0, n_tot - max_trials), n_tot))
    preds_cat: list[Float32Array] = []
    tgts_cat: list[Float32Array] = []

    for tr_i in eval_indices:
        sp = _reorder_legacy_256(sp_list[tr_i]) if use_legacy_reorder else sp_list[tr_i]
        tc = _reorder_legacy_256(tc_list[tr_i]) if use_legacy_reorder else tc_list[tr_i]
        t_len = min(sp.shape[0], tc.shape[0], lpc_list[tr_i].shape[0])
        if t_len <= window_bins + 4:
            continue
        x_full = np.concatenate([sp[:t_len], tc[:t_len]], axis=1).astype(np.float32)
        y_unit = scale_lpcnet20_to_unit(lpc_list[tr_i][:t_len])

        win_view = np.lib.stride_tricks.sliding_window_view(
            x_full, window_shape=(window_bins, x_full.shape[1])
        )[:, 0, :, :]
        y_pred = np.asarray(model.predict(win_view, verbose=0), dtype=np.float32)
        y_aligned = y_unit[-y_pred.shape[0] :, : y_pred.shape[1]]
        preds_cat.append(y_pred)
        tgts_cat.append(y_aligned)

    if not preds_cat:
        return {"available": False, "reason": "No valid trials >= window_bins"}

    p_all = np.concatenate(preds_cat, axis=0)
    t_all = np.concatenate(tgts_cat, axis=0)
    r_vec = pearson_r_per_dim(p_all, t_all)
    return {
        "available": True,
        "h5_model": h5_candidates[0].name,
        "session": session_name,
        "evaluated_trials": len(preds_cat),
        "mean_20d_r": round(float(np.mean(r_vec)), 4),
        "hf_cepstra_4_10_r": round(float(np.mean(r_vec[4:10])), 4) if r_vec.size >= 10 else 0.0,
        "energy_c0_r": round(float(r_vec[0]), 4),
        "pitch_r": round(float(r_vec[18]), 4) if r_vec.size >= 19 else 0.0,
        "voicing_r": round(float(r_vec[19]), 4) if r_vec.size >= 20 else 0.0,
    }


def inspect_control_experiment_blocks(control_dir: Path) -> list[dict[str, Any]]:
    """Discover `.mat` blocks in `t15_control_experiment` for paralinguistic prosody checks."""
    if not control_dir.exists():
        return []
    mat_files = sorted(
        p
        for p in control_dir.rglob("*.mat")
        if "lpcnet_features_" not in p.name and not p.name.startswith("._")
    )
    blocks: list[dict[str, Any]] = []
    for mp in mat_files[:6]:
        mat = _load_mat_any(mp)
        if "spikepow_trials" not in mat or "threshcross_trials" not in mat:
            continue
        sp = _extract_trial_list_from_mat_entry(mat["spikepow_trials"])
        tc = _extract_trial_list_from_mat_entry(mat["threshcross_trials"])
        n_t = min(len(sp), len(tc))
        cues = _extract_cues_list(mat.get("cues", mat.get("sentences", [""] * n_t)), n_t)
        blocks.append({"file": mp.name, "num_trials": n_t, "sample_cues": cues[:3]})
    return blocks
