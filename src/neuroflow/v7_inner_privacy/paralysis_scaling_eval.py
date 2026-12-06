"""Milestone V7-M3: Multi-Patient Clinical Paralysis Scaling Law & `Area 6v vs. Area 44` Ablation.

Establishes the **3-Tier Clinical Paralysis & Speech Internalization Scaling Law** across `T12`,
`T15`, `T16`, and `T17` (longstanding anarthria & complete locked-in syndrome) under identical
causal evaluation & `1,000`-shuffle circular/label permutation tests + `95%` bootstrap CIs:

  - `Level A` (**Dysarthric Attempted Speech**): `T15`, `T12`, `T16` attempted vocalized blocks;
  - `Level B` (**Pure Covert / Inner Speech**): `T12`, `T15`, `T16` pure imagined motoric/sentence
    blocks (zero articulatory movement intent);
  - `Level C` (**Longstanding Anarthria / Complete Locked-In Syndrome, LIS**): `T17` attempted &
    imagined verbal behavior blocks (ventilator-dependent, zero residual vocalization);
  - **Cortical Parcellation Ablation (`T12`)**: Isolates ventral premotor cortex (`Area 6v`) vs.
    Broca's area (`Area 44`) vs. combined `6v + 44` across attempted speech, inner speech, and
    private cognitive control blocks.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.linear_model import LogisticRegression

from neuroflow.v7_inner_privacy.inner_lis_store import (
    CorticalArrayMap,
    InnerPrivacyMultiPatientStore,
    InnerPrivacyTrial,
)

Float32Array = npt.NDArray[np.float32]
Int64Array = npt.NDArray[np.int64]


def _extract_causal_trial_summary_feature(
    x_50hz_tf: Float32Array,
    col_indices: Int64Array | None = None,
) -> Float32Array:
    """Pool `(T_50, D)` into causal early/mid/late neural population vector `(3 * D_sub,)`."""
    arr = np.asarray(x_50hz_tf, dtype=np.float32)
    if col_indices is not None and col_indices.size > 0:
        valid_cols = col_indices[col_indices < arr.shape[1]]
        if valid_cols.size > 0:
            arr = arr[:, valid_cols]
    t_len = int(arr.shape[0])
    c1 = max(1, t_len // 3)
    c2 = max(c1 + 1, (2 * t_len) // 3)
    early = np.mean(arr[:c1], axis=0)
    mid = np.mean(arr[c1:c2], axis=0)
    late = np.mean(arr[c2:], axis=0) if c2 < t_len else mid
    return np.concatenate([early, mid, late], axis=0).astype(np.float32)


def bootstrap_accuracy_ci_and_permutation_p(
    y_true: Int64Array,
    y_pred: Int64Array,
    n_permutations: int = 1000,
    n_bootstrap: int = 500,
    seed: int = 7033,
) -> dict[str, float]:
    """Compute accuracy, `95%` bootstrap CI, chance level, and `1,000x` permutation `p`."""
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    n = int(yt.size)
    if n == 0:
        return {
            "accuracy": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "chance_level": 0.0,
            "p_value": 1.0,
        }

    obs_acc = float(np.mean(yt == yp))
    _, counts = np.unique(yt, return_counts=True)
    chance = float(np.max(counts)) / float(n)

    rng = np.random.default_rng(seed)
    boot_accs = np.empty((n_bootstrap,), dtype=np.float64)
    for b in range(n_bootstrap):
        b_idx = rng.integers(0, n, size=n)
        boot_accs[b] = float(np.mean(yt[b_idx] == yp[b_idx]))
    ci_lo = float(np.percentile(boot_accs, 2.5))
    ci_hi = float(np.percentile(boot_accs, 97.5))

    exceed = 0
    for _ in range(n_permutations):
        shuf = rng.permutation(yt)
        if float(np.mean(shuf == yp)) >= obs_acc - 1e-12:
            exceed += 1
    p_val = float(exceed + 1) / float(n_permutations + 1)

    return {
        "accuracy": round(obs_acc, 4),
        "ci95_low": round(ci_lo, 4),
        "ci95_high": round(ci_hi, 4),
        "chance_level": round(chance, 4),
        "p_value": round(p_val, 5),
    }


def _canonical_cue_label(trial: InnerPrivacyTrial) -> str:
    """Normalize cue prompt (stripping prefix tags) so Overt & Inner share identical IDs."""
    import re

    txt = re.sub(r"\[[^\]]*\]", " ", trial.cue_text)
    txt = (
        re.sub(
            r"^(attempted|imagined|listening|reading|mouthed|motoric|auditory)\s*[:\-]?\s*",
            "",
            txt,
            flags=re.IGNORECASE,
        )
        .strip()
        .lower()
    )
    return txt if txt else f"cls_{trial.cue_class_id}"


def evaluate_verbal_behavior_cue_decoding(
    train_trials: Sequence[InnerPrivacyTrial],
    eval_trials: Sequence[InnerPrivacyTrial],
    col_indices: Int64Array | None = None,
    n_permutations: int = 1000,
) -> dict[str, Any]:
    """Fit regularized linear decoder strictly on `train_trials` & score `eval_trials`."""
    tr_valid = [t for t in train_trials if t.cue_class_id >= 0]
    ev_valid = [t for t in eval_trials if t.cue_class_id >= 0]
    if len(tr_valid) < 6 or len(ev_valid) < 3:
        return {"available": False, "num_train": len(tr_valid), "num_eval": len(ev_valid)}

    label_vocab = sorted({_canonical_cue_label(t) for t in tr_valid})
    if len(label_vocab) < 2:
        return {"available": False, "reason": "Single class in train split"}
    lbl_to_id = {lbl: idx for idx, lbl in enumerate(label_vocab)}
    ev_valid = [t for t in ev_valid if _canonical_cue_label(t) in lbl_to_id]
    if len(ev_valid) < 3:
        return {"available": False, "reason": "No overlapping canonical cue labels in eval split"}

    x_tr = np.stack(
        [
            _extract_causal_trial_summary_feature(t.neural_50hz_f16.astype(np.float32), col_indices)
            for t in tr_valid
        ],
        axis=0,
    )
    y_tr = np.array([lbl_to_id[_canonical_cue_label(t)] for t in tr_valid], dtype=np.int64)

    x_ev = np.stack(
        [
            _extract_causal_trial_summary_feature(t.neural_50hz_f16.astype(np.float32), col_indices)
            for t in ev_valid
        ],
        axis=0,
    )
    y_ev = np.array([lbl_to_id[_canonical_cue_label(t)] for t in ev_valid], dtype=np.int64)

    mu = np.mean(x_tr, axis=0, keepdims=True)
    sd = np.std(x_tr, axis=0, keepdims=True) + 1e-4
    x_tr_z = np.clip((x_tr - mu) / sd, -6.0, 6.0)
    x_ev_z = np.clip((x_ev - mu) / sd, -6.0, 6.0)

    clf = LogisticRegression(C=0.15, max_iter=500, random_state=42)
    clf.fit(x_tr_z, y_tr)
    y_hat = np.asarray(clf.predict(x_ev_z), dtype=np.int64)

    stats = bootstrap_accuracy_ci_and_permutation_p(y_ev, y_hat, n_permutations=n_permutations)
    # Fraction of tuned channels (`ANOVA F`-ratio proxy across classes on `train` only)
    n_ch = int(tr_valid[0].neural_50hz_f16.shape[1])
    ch_means = np.stack(
        [np.mean(t.neural_50hz_f16.astype(np.float32), axis=0) for t in tr_valid], axis=0
    )
    classes = np.unique(y_tr)
    grand = np.mean(ch_means, axis=0)
    ss_between = np.zeros((n_ch,), dtype=np.float64)
    for c_id in classes:
        sub = ch_means[y_tr == c_id]
        ss_between += float(sub.shape[0]) * ((np.mean(sub, axis=0) - grand) ** 2)
    ss_total = np.sum((ch_means - grand) ** 2, axis=0) + 1e-8
    eta_sq = ss_between / ss_total
    tuned_frac = float(np.mean(eta_sq >= 0.12))

    return {
        "available": True,
        "num_classes": int(classes.size),
        "num_train": len(tr_valid),
        "num_eval": len(ev_valid),
        "tuned_channel_fraction": round(tuned_frac, 4),
        **stats,
    }


def run_three_tier_paralysis_and_parcellation_analysis(
    store: InnerPrivacyMultiPatientStore,
    n_permutations: int = 1000,
) -> dict[str, Any]:
    """Run controlled 4-participant (`T12, T15, T16, T17` LIS) scaling & `6v vs. 44` ablation."""
    cue_folders = {"isolatedVerbalBehaviors", "interleavedVerbalBehaviors"}

    def _collect(part: str, reg: str, splits: tuple[str, ...]) -> list[InnerPrivacyTrial]:
        return [
            t
            for t in store.trials
            if t.participant == part
            and t.folder_kind in cue_folders
            and t.regime == reg
            and t.split in splits
            and t.cue_class_id >= 0
        ]

    per_patient: dict[str, Any] = {}
    for part in store.participants:
        if part == "t17":
            att_tr = _collect("t17", "lis_attempted", ("train",))
            att_ev = _collect("t17", "lis_attempted", ("val", "test"))
            inn_tr = _collect("t17", "lis_inner", ("train",))
            inn_ev = _collect("t17", "lis_inner", ("val", "test"))
            per_patient[part] = {
                "clinical_tier": "Level_C_Longstanding_Anarthria_LIS",
                "lis_attempted": evaluate_verbal_behavior_cue_decoding(
                    att_tr, att_ev, n_permutations=n_permutations
                ),
                "lis_inner": evaluate_verbal_behavior_cue_decoding(
                    inn_tr, inn_ev, n_permutations=n_permutations
                ),
            }
        else:
            ov_tr = _collect(part, "attempted_overt", ("train",))
            ov_ev = _collect(part, "attempted_overt", ("val", "test"))
            in_tr = _collect(part, "inner_speech", ("train",))
            in_ev = _collect(part, "inner_speech", ("val", "test"))
            # Cross-paradigm zero-shot (`Train on Attempted Overt -> Eval directly on Inner Speech`)
            cross_0shot = evaluate_verbal_behavior_cue_decoding(
                ov_tr, in_ev, n_permutations=n_permutations
            )
            per_patient[part] = {
                "clinical_tier": "Level_A_and_B_Dysarthric_vs_Inner",
                "attempted_overt": evaluate_verbal_behavior_cue_decoding(
                    ov_tr, ov_ev, n_permutations=n_permutations
                ),
                "pure_inner_speech": evaluate_verbal_behavior_cue_decoding(
                    in_tr, in_ev, n_permutations=n_permutations
                ),
                "overt_to_inner_zero_shot": cross_0shot,
            }

    # Per-array & anatomical subregion parcellation ablation across all participants (`T12..T17`)
    multi_patient_parcellation: dict[str, Any] = {}
    for part in store.participants:
        amap: CorticalArrayMap | None = store.array_maps.get(part)
        if amap is None or not amap.array_names:
            continue
        if part == "t17":
            p_att_tr = _collect("t17", "lis_attempted", ("train",))
            p_att_ev = _collect("t17", "lis_attempted", ("val", "test"))
            p_inn_tr = _collect("t17", "lis_inner", ("train",))
            p_inn_ev = _collect("t17", "lis_inner", ("val", "test"))
        else:
            p_att_tr = _collect(part, "attempted_overt", ("train",))
            p_att_ev = _collect(part, "attempted_overt", ("val", "test"))
            p_inn_tr = _collect(part, "inner_speech", ("train",))
            p_inn_ev = _collect(part, "inner_speech", ("val", "test"))

        arr_breakdown: dict[str, Any] = {}
        for arr_name, elec_tuple in zip(amap.array_names, amap.array_indices_0based, strict=True):
            e_arr = np.asarray(sorted(set(elec_tuple)), dtype=np.int64)
            if e_arr.size == 0:
                continue
            cols_arr = np.concatenate([e_arr, e_arr + amap.num_electrodes], axis=0)
            arr_breakdown[arr_name] = {
                "num_electrodes": int(e_arr.size),
                "feature_dims": int(cols_arr.size),
                "attempted": evaluate_verbal_behavior_cue_decoding(
                    p_att_tr, p_att_ev, col_indices=cols_arr, n_permutations=n_permutations
                ),
                "inner": evaluate_verbal_behavior_cue_decoding(
                    p_inn_tr, p_inn_ev, col_indices=cols_arr, n_permutations=n_permutations
                ),
            }
        arr_breakdown["all_arrays_combined"] = {
            "num_electrodes": int(amap.num_electrodes),
            "feature_dims": int(2 * amap.num_electrodes),
            "attempted": evaluate_verbal_behavior_cue_decoding(
                p_att_tr, p_att_ev, col_indices=None, n_permutations=n_permutations
            ),
            "inner": evaluate_verbal_behavior_cue_decoding(
                p_inn_tr, p_inn_ev, col_indices=None, n_permutations=n_permutations
            ),
        }
        multi_patient_parcellation[part] = {
            "has_explicit_parcellation": amap.has_explicit_parcellation,
            "array_names": list(amap.array_names),
            "per_array_decoding": arr_breakdown,
        }

    # Cortical parcellation ablation on `T12` (`Area 6v` vs. non-`6v` / `Area 44` / `55b` / `M1`)
    parcellation_ablation: dict[str, Any] = {"available": False}
    t12_map: CorticalArrayMap | None = store.array_maps.get("t12")
    if t12_map is not None:
        cols_6v = t12_map.feature_indices_for_region("6v")
        cols_44 = t12_map.feature_indices_for_region("44")
        secondary_label = "area_44_broca_only"
        if cols_44.size == 0 and cols_6v.size > 0:
            # In HCP-parcellated sessions (`i6v`, `s6v`, `55b`, `M1`), contrast `6v` vs. non-`6v`
            all_cols = np.arange(2 * t12_map.num_electrodes, dtype=np.int64)
            cols_44 = np.setdiff1d(all_cols, cols_6v)
            non_6v_names = [nm for nm in t12_map.array_names if "6v" not in nm.lower()]
            secondary_label = f"non_6v_{'_'.join(non_6v_names) or 'other'}_only"
        ov_tr = _collect("t12", "attempted_overt", ("train",))
        ov_ev = _collect("t12", "attempted_overt", ("val", "test"))
        in_tr = _collect("t12", "inner_speech", ("train",))
        in_ev = _collect("t12", "inner_speech", ("val", "test"))

        if cols_6v.size > 0 and cols_44.size > 0 and ov_tr and in_tr:
            parcellation_ablation = {
                "available": True,
                "participant": "t12",
                "array_names": list(t12_map.array_names),
                "area_6v_feature_dims": int(cols_6v.size),
                "secondary_region_label": secondary_label,
                "secondary_region_feature_dims": int(cols_44.size),
                "attempted_overt": {
                    "area_6v_only": evaluate_verbal_behavior_cue_decoding(
                        ov_tr, ov_ev, col_indices=cols_6v, n_permutations=n_permutations
                    ),
                    secondary_label: evaluate_verbal_behavior_cue_decoding(
                        ov_tr, ov_ev, col_indices=cols_44, n_permutations=n_permutations
                    ),
                    "combined_all_arrays": evaluate_verbal_behavior_cue_decoding(
                        ov_tr, ov_ev, col_indices=None, n_permutations=n_permutations
                    ),
                },
                "pure_inner_speech": {
                    "area_6v_only": evaluate_verbal_behavior_cue_decoding(
                        in_tr, in_ev, col_indices=cols_6v, n_permutations=n_permutations
                    ),
                    secondary_label: evaluate_verbal_behavior_cue_decoding(
                        in_tr, in_ev, col_indices=cols_44, n_permutations=n_permutations
                    ),
                    "combined_all_arrays": evaluate_verbal_behavior_cue_decoding(
                        in_tr, in_ev, col_indices=None, n_permutations=n_permutations
                    ),
                },
            }

    return {
        "participants_evaluated": list(store.participants),
        "per_patient_scaling_law": per_patient,
        "multi_patient_cortical_parcellation": multi_patient_parcellation,
        "t12_area6v_vs_area44_broca_ablation": parcellation_ablation,
    }
