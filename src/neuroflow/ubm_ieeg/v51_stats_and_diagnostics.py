"""Statistical Rigor, De-Oracled Boundary Estimation, and Collapse Diagnostics for `v5.1.1`.

Provides strictly leak-free evaluation, calibration, and statistical inference utilities:
  1. `ctc_greedy_decode_with_blank_bias` & `calibrate_ctc_blank_bias_on_val`: val-only CTC
     `blank`/`SIL` logit-bias calibration minimizing mean trial `PER` (`0.0` `test` peeking).
  2. `estimate_blind_cv_boundary_50hz`: completely de-oracled `50 Hz` consonant-to-vowel (`C->V`)
     transition estimator using ONLY predicted VAD and predicted consonant/vowel log-mass.
  3. `compute_prediction_diversity_diagnostics`: quantifies mode/constant-sequence collapse
     (`unique_ctc_sequences`, Shannon phoneme entropy, top-1 sequence collapse rate, exact
     single-phoneme majority baseline PER, and `is_constant_collapsed` gate).
  4. `bootstrap_confidence_interval`, `paired_permutation_pvalue`, and
     `aggregate_multiseed_metrics`: vectorized `10,000`-resample nonparametric inference.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from neuroflow.eval import phoneme_error_rate
from neuroflow.sappi import B2T_SIL_ID
from neuroflow.ubm_ieeg.causal_distill_student import CONSONANT_B2T_IDS, VOWEL_B2T_IDS
from neuroflow.ubm_ieeg.datasets_ieeg import IEEGSpeechTrial

Float32Array = npt.NDArray[np.float32]
Float64Array = npt.NDArray[np.float64]


def _apply_blank_bias(logits: Float32Array, blank_bias: float) -> Float32Array:
    """Return logits with `blank_bias` added to `BLANK (0)` and `SIL (B2T_SIL_ID)`."""
    if blank_bias == 0.0 or logits.shape[0] == 0:
        return logits
    adj: Float32Array = np.asarray(logits, dtype=np.float32).copy()
    adj[:, 0] += float(blank_bias)
    if adj.shape[-1] > B2T_SIL_ID:
        adj[:, B2T_SIL_ID] += float(blank_bias)
    return adj


def ctc_greedy_decode_with_blank_bias(
    logits_t_41: Float32Array,
    logits_50_fallback: Float32Array | None = None,
    *,
    blank_bias: float = 0.0,
) -> list[int]:
    """Greedy CTC decoding adding `blank_bias` to `BLANK (0)` and `SIL` before argmax."""
    decoded: list[int] = []
    if logits_t_41.shape[0] > 0:
        adj_12 = _apply_blank_bias(logits_t_41, blank_bias)
        pred_ids = np.argmax(adj_12, axis=-1)
        prev = -1
        for p_raw in pred_ids:
            p = int(p_raw)
            if 0 < p < B2T_SIL_ID and p != prev:
                decoded.append(p)
            prev = p

    if not decoded and logits_50_fallback is not None and logits_50_fallback.shape[0] >= 2:
        adj_50 = _apply_blank_bias(logits_50_fallback, blank_bias)
        p50 = np.argmax(adj_50, axis=-1)
        cur_id = -1
        cur_len = 0
        for x_raw in p50:
            xi = int(x_raw)
            if xi == cur_id:
                cur_len += 1
            else:
                if (
                    0 < cur_id < B2T_SIL_ID
                    and cur_len >= 2
                    and (not decoded or decoded[-1] != cur_id)
                ):
                    decoded.append(cur_id)
                cur_id = xi
                cur_len = 1
        if 0 < cur_id < B2T_SIL_ID and cur_len >= 2 and (not decoded or decoded[-1] != cur_id):
            decoded.append(cur_id)
    return decoded


def calibrate_ctc_blank_bias_on_val(
    val_trials: Sequence[IEEGSpeechTrial],
    val_p12: Sequence[Float32Array],
    val_p50: Sequence[Float32Array | None] | None = None,
    candidates: Sequence[float] = (
        -0.60,
        -0.30,
        -0.15,
        0.0,
        0.15,
        0.30,
        0.50,
        0.80,
        1.20,
    ),
) -> float:
    """Select CTC `blank_bias` strictly on `val_trials` minimizing mean trial `PER`.

    Ties (within `1e-12`) deterministically prefer smaller `abs(cand)`.
    """
    if not val_trials or not val_p12 or not candidates:
        return 0.0

    p50_seq: Sequence[Float32Array | None] = (
        val_p50 if val_p50 is not None else [None] * len(val_trials)
    )
    valid_items: list[tuple[list[int], Float32Array, Float32Array | None]] = []
    for tr, l12, l50 in zip(val_trials, val_p12, p50_seq, strict=False):
        gt_ctc = [int(x) for x in tr.phoneme_ids_ctc if 0 < int(x) < B2T_SIL_ID]
        if gt_ctc:
            valid_items.append((gt_ctc, l12, l50))

    if not valid_items:
        return 0.0

    best_bias = 0.0
    best_per = float("inf")
    for cand_raw in candidates:
        cand = float(cand_raw)
        pers = [
            phoneme_error_rate(
                gt_ctc,
                ctc_greedy_decode_with_blank_bias(l12, l50, blank_bias=cand),
            )
            for gt_ctc, l12, l50 in valid_items
        ]
        mean_per = float(np.mean(pers))
        if mean_per < best_per - 1.0e-12 or (
            abs(mean_per - best_per) <= 1.0e-12 and abs(cand) < abs(best_bias)
        ):
            best_per = mean_per
            best_bias = cand
    return best_bias


def _logsumexp_last(x: Float64Array, *, keepdims: bool = False) -> Float64Array:
    mx = np.max(x, axis=-1, keepdims=True)
    lse = mx + np.log(np.sum(np.exp(x - mx), axis=-1, keepdims=True))
    if not keepdims:
        lse = np.squeeze(lse, axis=-1)
    return np.asarray(lse, dtype=np.float64)


def estimate_blind_cv_boundary_50hz(
    lp50: Float32Array,
    pro50: Float32Array,
) -> int:
    """De-oracled `50 Hz` `C->V` boundary estimator using ONLY predicted logits & VAD.

    Uses zero ground-truth phoneme or boundary information:
      1. Extracts active speech span `[s_on, s_off)` from predicted `vad = sigmoid(pro50[:, 2])`
         (`vad >= 0.5`, else `vad >= median(vad)`, fallback `[int(0.15*T), int(0.85*T))` if `< 4`).
      2. Computes consonant (`CONSONANT_B2T_IDS`) and vowel (`VOWEL_B2T_IDS`) log-probabilities
         from per-frame log-softmax of `lp50`.
      3. Returns `argmax_{b in [s_on + 1, s_off)} (sum(c_lp[s_on:b]) + sum(v_lp[b:s_off]))`.
    """
    lp_arr = np.asarray(lp50, dtype=np.float64)
    if lp_arr.ndim != 2 or lp_arr.shape[1] < B2T_SIL_ID:
        raise ValueError(
            f"Expected lp50 with shape (T, >= {B2T_SIL_ID}), got {tuple(lp_arr.shape)}."
        )
    t_len = int(lp_arr.shape[0])
    if t_len <= 1:
        return 0

    pro_arr = np.asarray(pro50, dtype=np.float64)
    if pro_arr.ndim == 2 and pro_arr.shape[0] > 0 and pro_arr.shape[1] >= 3:
        t_use = min(t_len, int(pro_arr.shape[0]))
        vad_logits = np.clip(pro_arr[:t_use, 2], -20.0, 20.0)
        vad = 1.0 / (1.0 + np.exp(-vad_logits))
    else:
        t_use = t_len
        vad = np.full((t_use,), 0.5, dtype=np.float64)

    if t_use <= 1:
        return 0

    active = np.flatnonzero(vad >= 0.5)
    if active.size < 4:
        active = np.flatnonzero(vad >= float(np.median(vad)))

    if active.size >= 4:
        s_on = int(active[0])
        s_off = int(active[-1]) + 1
    else:
        s_on = int(0.15 * t_use)
        s_off = int(0.85 * t_use)

    if s_off - s_on < 4:
        s_on = int(0.15 * t_use)
        s_off = int(0.85 * t_use)
    if s_off - s_on < 2:
        s_on = 0
        s_off = t_use

    lp = lp_arr[:t_use] - _logsumexp_last(lp_arr[:t_use], keepdims=True)
    c_lp = _logsumexp_last(lp[:, CONSONANT_B2T_IDS], keepdims=False)
    v_lp = _logsumexp_last(lp[:, VOWEL_B2T_IDS], keepdims=False)

    c_span = c_lp[s_on:s_off]
    v_span = v_lp[s_on:s_off]
    c_pref = np.cumsum(c_span)
    v_suff = np.cumsum(v_span[::-1])[::-1]
    scores = c_pref[:-1] + v_suff[1:]
    best_offset = int(np.argmax(scores))
    return s_on + 1 + best_offset


def compute_prediction_diversity_diagnostics(
    trials: Sequence[IEEGSpeechTrial],
    hyp_seqs: Sequence[Sequence[int]],
) -> dict[str, Any]:
    """Quantify CTC sequence diversity, mode collapse, and constant-predictor baseline PER."""
    if len(trials) != len(hyp_seqs):
        raise ValueError(
            f"trials and hyp_seqs must have equal length, got {len(trials)} vs {len(hyp_seqs)}."
        )
    num_trials = len(trials)
    if num_trials == 0:
        return {
            "num_trials": 0,
            "unique_ctc_sequences": 0,
            "pred_phoneme_entropy_bits": 0.0,
            "top1_sequence_collapse_rate": 0.0,
            "top1_predicted_sequence": [],
            "empty_prediction_rate": 0.0,
            "majority_single_phoneme_baseline_per": 1.0,
            "majority_baseline_phoneme_id": 0,
            "is_constant_collapsed": False,
        }

    norm_hyps: list[tuple[int, ...]] = [
        tuple(int(p) for p in seq if 0 < int(p) < B2T_SIL_ID) for seq in hyp_seqs
    ]
    seq_counts = Counter(norm_hyps)
    unique_ctc_sequences = len(seq_counts)
    top1_seq, top1_cnt = min(seq_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    top1_collapse_rate = float(top1_cnt) / float(num_trials)
    empty_rate = float(sum(1 for seq in norm_hyps if not seq)) / float(num_trials)

    phn_counts: Counter[int] = Counter()
    for seq in norm_hyps:
        phn_counts.update(seq)
    total_phns = sum(phn_counts.values())
    if total_phns > 0:
        probs = np.asarray(list(phn_counts.values()), dtype=np.float64) / float(total_phns)
        entropy_bits = float(-np.sum(probs * np.log2(np.maximum(probs, 1.0e-15))))
        if abs(entropy_bits) < 1.0e-15:
            entropy_bits = 0.0
    else:
        entropy_bits = 0.0

    gt_seqs = [
        [int(x) for x in tr.phoneme_ids_ctc if 0 < int(x) < B2T_SIL_ID] for tr in trials
    ]
    gt_nonempty = [g for g in gt_seqs if g]
    if gt_nonempty:
        # Exact closed-form PER for constant single-phoneme predictor `[p]` on non-empty `gt`:
        # edit_dist(gt, [p]) = len(gt) - 1 if p in gt else len(gt) => PER = 1 - (1/len(gt) if in)
        inv_lens = [1.0 / float(len(g)) for g in gt_nonempty]
        gt_sets = [set(g) for g in gt_nonempty]
        n_gt = float(len(gt_nonempty))
        best_maj_per = float("inf")
        best_maj_pid = 1
        for pid in range(1, B2T_SIL_ID):
            saving = sum(
                inv_l for g_set, inv_l in zip(gt_sets, inv_lens, strict=True) if pid in g_set
            )
            maj_per = 1.0 - (saving / n_gt)
            if maj_per < best_maj_per - 1.0e-15:
                best_maj_per = maj_per
                best_maj_pid = pid
    else:
        best_maj_per = 1.0
        best_maj_pid = 1

    return {
        "num_trials": num_trials,
        "unique_ctc_sequences": unique_ctc_sequences,
        "pred_phoneme_entropy_bits": entropy_bits,
        "top1_sequence_collapse_rate": top1_collapse_rate,
        "top1_predicted_sequence": [int(p) for p in top1_seq],
        "empty_prediction_rate": empty_rate,
        "majority_single_phoneme_baseline_per": float(best_maj_per),
        "majority_baseline_phoneme_id": int(best_maj_pid),
        "is_constant_collapsed": bool(top1_collapse_rate >= 0.90),
    }


def bootstrap_confidence_interval(
    values: Sequence[float],
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Chunked vectorized nonparametric bootstrap confidence interval for the sample mean."""
    raw = np.asarray(values, dtype=np.float64).reshape(-1)
    arr = raw[np.isfinite(raw)]
    n = int(arr.size)
    a_clamped = min(max(float(alpha), 1.0e-6), 0.999999)
    if n == 0:
        return {
            "mean": 0.0,
            "std": 0.0,
            "se": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "alpha": a_clamped,
            "n": 0.0,
        }

    mean_v = float(np.mean(arr))
    if n == 1:
        return {
            "mean": mean_v,
            "std": 0.0,
            "se": 0.0,
            "ci_low": mean_v,
            "ci_high": mean_v,
            "alpha": a_clamped,
            "n": 1.0,
        }

    n_res = max(1, int(n_resamples))
    rng = np.random.default_rng(seed)
    boot_means = np.empty((n_res,), dtype=np.float64)
    chunk_size = max(1, min(n_res, max(128, 250_000 // max(1, n))))
    offset = 0
    while offset < n_res:
        cur = min(chunk_size, n_res - offset)
        idx = rng.integers(0, n, size=(cur, n), dtype=np.int32)
        boot_means[offset : offset + cur] = np.mean(arr[idx], axis=1)
        offset += cur

    lo_q = 100.0 * (0.5 * a_clamped)
    hi_q = 100.0 * (1.0 - 0.5 * a_clamped)
    q_lo, q_hi = np.percentile(boot_means, [lo_q, hi_q])
    return {
        "mean": mean_v,
        "std": float(np.std(arr, ddof=1)),
        "se": float(np.std(boot_means, ddof=1)) if n_res > 1 else 0.0,
        "ci_low": float(q_lo),
        "ci_high": float(q_hi),
        "alpha": a_clamped,
        "n": float(n),
    }


def paired_permutation_pvalue(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    n_perms: int = 10_000,
    seed: int = 42,
) -> dict[str, float]:
    """Two-sided paired sign-flip permutation test + bootstrap `95%` CI on `values_a - values_b`."""
    a_raw = np.asarray(values_a, dtype=np.float64).reshape(-1)
    b_raw = np.asarray(values_b, dtype=np.float64).reshape(-1)
    if a_raw.size != b_raw.size:
        raise ValueError(
            f"Paired sequences must have identical length, got {a_raw.size} vs {b_raw.size}."
        )
    finite = np.isfinite(a_raw) & np.isfinite(b_raw)
    a = a_raw[finite]
    b = b_raw[finite]
    n = int(a.size)
    if n == 0:
        return {
            "mean_a": 0.0,
            "mean_b": 0.0,
            "mean_diff": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "p_value": 1.0,
            "n": 0.0,
        }

    diff = a - b
    obs_diff = float(np.mean(diff))
    obs_abs = abs(obs_diff)

    n_p = max(1, int(n_perms))
    rng = np.random.default_rng(seed)
    chunk_size = max(1, min(n_p, max(256, 250_000 // max(1, n))))
    exceed = 0
    offset = 0
    inv_n = 1.0 / float(n)
    while offset < n_p:
        cur = min(chunk_size, n_p - offset)
        signs = (rng.integers(0, 2, size=(cur, n), dtype=np.int8) * 2 - 1).astype(np.float64)
        perm_means = (signs @ diff) * inv_n
        exceed += int(np.sum(np.abs(perm_means) >= obs_abs - 1.0e-12))
        offset += cur

    p_val = float(exceed + 1) / float(n_p + 1)
    ci = bootstrap_confidence_interval(
        diff.tolist(), n_resamples=n_p, alpha=0.05, seed=seed + 1
    )
    return {
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_diff": obs_diff,
        "ci_low": ci["ci_low"],
        "ci_high": ci["ci_high"],
        "p_value": p_val,
        "n": float(n),
    }


def _is_finite_real_number(val: object) -> bool:
    if isinstance(val, (bool, np.bool_)):
        return False
    if isinstance(val, (int, float, np.number)):
        return math.isfinite(float(val))
    return False


def aggregate_multiseed_metrics(
    per_seed_metrics: Sequence[Mapping[str, Any]],
    keys: Sequence[str] | None = None,
) -> dict[str, dict[str, float | int]]:
    """Aggregate numeric metrics across seeds into `{key: {mean, std, min, max, n_seeds}}`."""
    if not per_seed_metrics:
        return {}

    if keys is not None:
        target_keys = list(keys)
    else:
        seen: list[str] = []
        seen_set: set[str] = set()
        for entry in per_seed_metrics:
            for k, v in entry.items():
                if k not in seen_set and _is_finite_real_number(v):
                    seen_set.add(k)
                    seen.append(k)
        target_keys = seen

    summary: dict[str, dict[str, float | int]] = {}
    for k in target_keys:
        vals = [
            float(entry[k])
            for entry in per_seed_metrics
            if k in entry and _is_finite_real_number(entry[k])
        ]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        n_seeds = int(arr.size)
        summary[k] = {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr, ddof=1)) if n_seeds >= 2 else 0.0,
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "n_seeds": n_seeds,
        }
    return summary


__all__ = [
    "CONSONANT_B2T_IDS",
    "VOWEL_B2T_IDS",
    "aggregate_multiseed_metrics",
    "bootstrap_confidence_interval",
    "calibrate_ctc_blank_bias_on_val",
    "compute_prediction_diversity_diagnostics",
    "ctc_greedy_decode_with_blank_bias",
    "estimate_blind_cv_boundary_50hz",
    "paired_permutation_pvalue",
]
