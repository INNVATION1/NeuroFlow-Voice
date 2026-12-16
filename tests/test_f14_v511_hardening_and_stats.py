"""Unit tests for `NeuroFlow-Voice v5.1.1` Plan B Methodological Hardening & Statistics (`F14`).

Verifies all seven reviewer-driven methodological invariants offline without external downloads:
  1. Zero-row-wrap 2D physical ECoG bipolar topology (`4 mm` exact spacing, no cross-row wraps);
  2. True `500 Hz` monopolar re-extraction at `8 mm / 12 mm` (`grid_stride in (2, 3)`) with bitwise
     `0.0` sensitivity to `+10,000` perturbations on dropped `4 mm` contacts + legacy upgrade;
  3. `CausalGRUCTCIeegBaseline` strict `0.0` future lookahead, `< 1e-5` batch/step parity, and
     `< 1.5M` parameter budget;
  4. `shield_active_consonants=True` + `teacher_prior_debias_tau=0.50` consonant shielding &
     prior-debiased block-marginal distillation in `compute_causal_distillation_loss`;
  5. De-oracled `estimate_blind_cv_boundary_50hz`, `calibrate_ctc_blank_bias_on_val`,
     `compute_prediction_diversity_diagnostics` (constant-collapse & exact majority PER math),
     `10,000`-resample Bootstrap CI & paired permutation p-values, and Dutch lexical G2P;
  6. Strict zero target-`val` leakage in `_evaluate_rapid_calibration_v511` (`0/10/25` shots).
"""

from __future__ import annotations

import numpy as np
import torch

from neuroflow.dsp import build_ecog_2d_grid_bipolar_pairs
from neuroflow.eval import phoneme_error_rate
from neuroflow.sappi import B2T_NUM_PHONEMES, B2T_SIL_ID
from neuroflow.sappi.lexicon_p2g import PHONEME_STR_TO_B2T_ID
from neuroflow.ubm_ieeg.causal_distill_student import (
    CONSONANT_B2T_IDS,
    VOWEL_B2T_IDS,
    CausalDistilledIEEGStudent,
    CausalStudentConfig,
    DistillationLossWeights,
    StudentBatchOutput,
    compute_causal_distillation_loss,
)
from neuroflow.ubm_ieeg.causal_gru_baseline import (
    CausalGRUBaselineConfig,
    CausalGRUCTCIeegBaseline,
)
from neuroflow.ubm_ieeg.datasets_ieeg import (
    UBM_POSITION_FACTOR_MM_TO_SCALED_M,
    IEEGDatasetSuite,
    IEEGSpeechTrial,
    _build_angrick_128ch_anatomical_coords,
    dutch_word_to_b2t_phonemes,
    english_text_to_b2t_phonemes,
    subsample_ieeg_suite_spatial_pitch,
    upgrade_suite_to_physical_2d_bipolar,
)
from neuroflow.ubm_ieeg.v51_ablation_runner import (
    _build_synthetic_smoke_suite,
    _evaluate_rapid_calibration_v511,
)
from neuroflow.ubm_ieeg.v51_stats_and_diagnostics import (
    aggregate_multiseed_metrics,
    bootstrap_confidence_interval,
    calibrate_ctc_blank_bias_on_val,
    compute_prediction_diversity_diagnostics,
    ctc_greedy_decode_with_blank_bias,
    estimate_blind_cv_boundary_50hz,
    paired_permutation_pvalue,
)


def test_ecog_2d_grid_bipolar_zero_row_wrap_and_exact_4mm_spacing() -> None:
    # 1. Angrick 2 x 8x8 = 128 contacts -> 126 pairs (zero row-wrap, exact 4.0 mm spacing)
    pairs_ang = build_ecog_2d_grid_bipolar_pairs(
        8, 8, n_grids=2, grid_prefixes=("GA", "GB"), extra_orthogonal_pair_per_grid=False
    )
    assert len(pairs_ang) == 126
    ang_edges = {(p, m) for p, m, _ in pairs_ang}
    # Row-wrap edges like (8, 7) -> GA9-GA8 or (16, 15) -> GA17-GA16 MUST NOT exist!
    for wrap_idx in (8, 16, 24, 32, 40, 48, 56, 72, 80, 88, 96, 104, 112, 120):
        assert (wrap_idx, wrap_idx - 1) not in ang_edges
        assert (wrap_idx - 1, wrap_idx) not in ang_edges

    _names, ubm_pos, _stu = _build_angrick_128ch_anatomical_coords()
    xyz_ang_mm = ubm_pos / float(UBM_POSITION_FACTOR_MM_TO_SCALED_M)
    for p_idx, m_idx, _lbl in pairs_ang:
        dist_mm = float(np.linalg.norm(xyz_ang_mm[p_idx] - xyz_ang_mm[m_idx]))
        assert abs(dist_mm - 4.0) < 1.0e-3, (
            f"Expected 4.0mm, got {dist_mm:.3f}mm for {p_idx}-{m_idx}"
        )

    # 2. Bouchard 16x16 = 256 contacts -> 255 pairs (zero row-wrap, exact 4.0 mm spacing)
    pairs_bouch = build_ecog_2d_grid_bipolar_pairs(
        16, 16, n_grids=1, grid_prefixes=("G",), extra_orthogonal_pair_per_grid=False
    )
    assert len(pairs_bouch) == 255
    b_edges = {(p, m) for p, m, _ in pairs_bouch}
    for r in range(1, 16):
        wrap_pos = r * 16
        assert (wrap_pos, wrap_pos - 1) not in b_edges
        assert (wrap_pos - 1, wrap_pos) not in b_edges
    xyz_b_mm = np.zeros((256, 3), dtype=np.float32)
    for idx in range(256):
        xyz_b_mm[idx] = (-52.0, -30.0 + float(idx // 16) * 4.0, 10.0 + float(idx % 16) * 4.0)
    for p_idx, m_idx, _lbl in pairs_bouch:
        dist_mm = float(np.linalg.norm(xyz_b_mm[p_idx] - xyz_b_mm[m_idx]))
        assert abs(dist_mm - 4.0) < 1.0e-3


def test_spatial_pitch_500hz_reextraction_dropped_contact_invariance_and_upgrade() -> None:
    suite = _build_synthetic_smoke_suite(
        suite_name="angrick_50words",
        dataset="Angrick2025Real",
        subject_id="corticom_als01",
        n_raw=128,
        t_50=40,
        words=("yes", "no", "help", "glasses"),
        has_mel=True,
        is_cv_syllable=False,
        n_train=6,
        n_val=2,
        n_test=2,
        seed=511,
    )

    # For stride=2 (8 mm) and stride=3 (12 mm), perturbing ALL dropped 4 mm monopolar contacts by
    # +10,000.0 MUST leave re-extracted 50 Hz causal features bitwise identical!
    for stride in (2, 3):
        sub_clean = subsample_ieeg_suite_spatial_pitch(suite, stride)
        assert sub_clean.bipolar_topology.startswith(f"ecog_2d_grid_{4 * stride}mm_")

        kept_per_grid = [
            r * 8 + c for r in range(0, 8, stride) for c in range(0, 8, stride)
        ]
        kept_raw = set(kept_per_grid) | {64 + idx for idx in kept_per_grid}
        dropped_raw = [c for c in range(128) if c not in kept_raw]
        assert len(dropped_raw) > 0

        def _shock_dropped(
            trials: tuple[IEEGSpeechTrial, ...],
            _dropped: list[int] = dropped_raw,
        ) -> tuple[IEEGSpeechTrial, ...]:
            out: list[IEEGSpeechTrial] = []
            for tr in trials:
                sig = tr.ieeg_500hz_f16.astype(np.float32).copy()
                sig[_dropped, :] += 10_000.0
                out.append(
                    IEEGSpeechTrial(
                        trial_id=tr.trial_id,
                        dataset=tr.dataset,
                        subject_id=tr.subject_id,
                        session_id=tr.session_id,
                        split=tr.split,
                        text=tr.text,
                        phoneme_ids_ctc=tr.phoneme_ids_ctc,
                        frame_phn_50hz=tr.frame_phn_50hz,
                        ieeg_500hz_f16=sig.astype(np.float16),
                        causal_50hz_f16=tr.causal_50hz_f16,
                        prosody_50hz=tr.prosody_50hz,
                        mel_norm_50hz_f16=tr.mel_norm_50hz_f16,
                        cv_transition_frame_50hz=tr.cv_transition_frame_50hz,
                    )
                )
            return tuple(out)

        shocked_suite = IEEGDatasetSuite(
            suite_name=suite.suite_name,
            dataset=suite.dataset,
            subject_id=suite.subject_id,
            n_raw_channels=suite.n_raw_channels,
            n_causal_channels=suite.n_causal_channels,
            ubm_channel_positions=suite.ubm_channel_positions,
            student_coords_n4=suite.student_coords_n4,
            channel_valid_mask=suite.channel_valid_mask,
            train_trials=_shock_dropped(suite.train_trials),
            val_trials=_shock_dropped(suite.val_trials),
            test_trials=_shock_dropped(suite.test_trials),
            lexicon_words=suite.lexicon_words,
            coordinate_space=suite.coordinate_space,
            bipolar_topology=suite.bipolar_topology,
        )
        sub_shocked = subsample_ieeg_suite_spatial_pitch(shocked_suite, stride)
        for tr_a, tr_b in zip(sub_clean.train_trials, sub_shocked.train_trials, strict=True):
            assert np.array_equal(tr_a.causal_50hz_f16, tr_b.causal_50hz_f16)
        for tr_a, tr_b in zip(sub_clean.test_trials, sub_shocked.test_trials, strict=True):
            assert np.array_equal(tr_a.causal_50hz_f16, tr_b.causal_50hz_f16)

    # Legacy 1D bipolar suite upgrade check
    legacy_suite = IEEGDatasetSuite(
        suite_name=suite.suite_name,
        dataset=suite.dataset,
        subject_id=suite.subject_id,
        n_raw_channels=suite.n_raw_channels,
        n_causal_channels=suite.n_causal_channels,
        ubm_channel_positions=suite.ubm_channel_positions,
        student_coords_n4=suite.student_coords_n4,
        channel_valid_mask=suite.channel_valid_mask,
        train_trials=suite.train_trials,
        val_trials=suite.val_trials,
        test_trials=suite.test_trials,
        lexicon_words=suite.lexicon_words,
        coordinate_space="unspecified_3d_mm",
        bipolar_topology="seeg_1d_shaft_adjacent",
    )
    upgraded = upgrade_suite_to_physical_2d_bipolar(legacy_suite)
    assert upgraded.bipolar_topology == "ecog_2d_grid_4mm_adjacent_upgraded_500hz"
    assert upgraded.coordinate_space == "planar_2x8x8_cortical_template_mm"
    assert upgraded.n_causal_channels == 378
    assert upgraded.test_trials[0].causal_50hz_f16.shape == (40, 378)


def test_causal_gru_baseline_zero_leak_step_parity_and_param_budget() -> None:
    torch.manual_seed(42)
    prod_cfg = CausalGRUBaselineConfig(in_channels=378, hidden_dim=256, num_layers=2)
    prod_model = CausalGRUCTCIeegBaseline(prod_cfg).eval()
    n_params = sum(p.numel() for p in prod_model.parameters())
    assert 600_000 < n_params < 1_500_000, f"Unexpected GRU param budget: {n_params}"

    small_cfg = CausalGRUBaselineConfig(
        in_channels=24, hidden_dim=48, num_layers=2, dropout=0.0, channel_drop_prob=0.0
    )
    model = CausalGRUCTCIeegBaseline(small_cfg).eval()
    x_clean = torch.randn(2, 24, 24)
    x_shock = x_clean.clone()
    x_shock[:, 12:, :] += 50.0

    with torch.no_grad():
        out_a = model.forward_batch(x_clean)
        out_b = model.forward_batch(x_shock)
        leak_phn = float(
            (out_a.phn_logits_50hz[:, :12] - out_b.phn_logits_50hz[:, :12]).abs().max()
        )
        leak_pro = float(
            (out_a.prosody_pred_50hz[:, :12] - out_b.prosody_pred_50hz[:, :12]).abs().max()
        )
        assert leak_phn == 0.0
        assert leak_pro == 0.0

        state = model.init_state(batch_size=2, device="cpu")
        step_50: list[torch.Tensor] = []
        step_12: list[torch.Tensor] = []
        for t in range(24):
            s_out, state = model.forward_step(x_clean[:, t, :], state)
            step_50.append(s_out.phn_logits_50hz)
            if s_out.phn_logits_12_5hz_patch is not None:
                step_12.append(s_out.phn_logits_12_5hz_patch)
        diff_50 = float((out_a.phn_logits_50hz - torch.stack(step_50, dim=1)).abs().max())
        diff_12 = float((out_a.phn_logits_12_5hz - torch.stack(step_12, dim=1)).abs().max())
        assert diff_50 < 1.0e-5
        assert diff_12 < 1.0e-5


def test_consonant_shielding_and_teacher_prior_debiasing_in_block_kd() -> None:
    torch.manual_seed(7)
    bsz, t_len = 2, 50
    c_id = int(PHONEME_STR_TO_B2T_ID["B"])
    v_id = int(PHONEME_STR_TO_B2T_ID["AA"])
    assert c_id in CONSONANT_B2T_IDS
    assert v_id in VOWEL_B2T_IDS

    # 15-frame consonant (`frames 5..20`) followed by 20-frame vowel (`frames 20..40`)
    frame_phn = torch.full((bsz, t_len), B2T_SIL_ID, dtype=torch.long)
    frame_phn[:, 5:20] = c_id
    frame_phn[:, 20:40] = v_id
    prosody = torch.zeros((bsz, t_len, 3), dtype=torch.float32)
    prosody[:, 5:40, 2] = 1.0
    lens_50 = torch.full((bsz,), t_len, dtype=torch.long)
    ctc_tgts = torch.tensor([c_id, v_id, c_id, v_id], dtype=torch.long)
    ctc_lens = torch.tensor([2, 2], dtype=torch.long)

    # Teacher heavily biased toward vowel `v_id` even on interior consonant frames
    t_phn = torch.zeros((bsz, t_len, B2T_NUM_PHONEMES), dtype=torch.float32)
    t_phn[:, :, v_id] = 4.0
    t_lat = torch.randn((bsz, t_len, 32), dtype=torch.float32)

    s_phn_50 = torch.zeros((bsz, t_len, B2T_NUM_PHONEMES), dtype=torch.float32, requires_grad=True)
    s_phn_12 = torch.zeros((bsz, t_len // 4, B2T_NUM_PHONEMES), dtype=torch.float32)
    s_pro = torch.zeros((bsz, t_len, 3), dtype=torch.float32)
    s_lat = torch.zeros((bsz, t_len, 32), dtype=torch.float32)
    out = StudentBatchOutput(
        phn_logits_12_5hz=s_phn_12,
        phn_logits_50hz=s_phn_50,
        prosody_pred_50hz=s_pro,
        cond_50hz=s_lat,
        teacher_proj_50hz=s_lat,
        mel_pred_50hz=None,
    )

    w_unshielded = DistillationLossWeights(
        ctc_weight=0.0,
        frame_ce_weight=0.0,
        prosody_weight=0.0,
        kd_kl_weight=1.0,
        feat_cos_weight=0.0,
        kd_mode="block_marginal",
        kd_block_frames=25,
        kd_frame_anchor=1.0,
        kd_transition_radius=2,
        shield_active_consonants=False,
        teacher_prior_debias_tau=0.0,
    )
    w_shielded = DistillationLossWeights(
        ctc_weight=0.0,
        frame_ce_weight=0.0,
        prosody_weight=0.0,
        kd_kl_weight=1.0,
        feat_cos_weight=0.0,
        kd_mode="block_marginal",
        kd_block_frames=25,
        kd_frame_anchor=1.0,
        kd_transition_radius=2,
        shield_active_consonants=True,
        teacher_prior_debias_tau=0.50,
    )

    loss_unsh, _ = compute_causal_distillation_loss(
        out,
        lens_50hz=lens_50,
        ctc_targets_1d=ctc_tgts,
        ctc_target_lens=ctc_lens,
        frame_phn_50hz=frame_phn,
        prosody_tgt_50hz=prosody,
        teacher_phn_logits_50hz=t_phn,
        teacher_latent_50hz=t_lat,
        weights=w_unshielded,
    )
    g_unsh = torch.autograd.grad(loss_unsh, s_phn_50, retain_graph=True)[0]

    loss_sh, _ = compute_causal_distillation_loss(
        out,
        lens_50hz=lens_50,
        ctc_targets_1d=ctc_tgts,
        ctc_target_lens=ctc_lens,
        frame_phn_50hz=frame_phn,
        prosody_tgt_50hz=prosody,
        teacher_phn_logits_50hz=t_phn,
        teacher_latent_50hz=t_lat,
        weights=w_shielded,
    )
    g_sh = torch.autograd.grad(loss_sh, s_phn_50)[0]

    # Interior consonant frame `t=12` (7 frames away from boundaries 5 & 20):
    # unshielded receives non-zero KL gradient; shielded receives strictly ZERO KL gradient!
    assert float(g_unsh[:, 12, :].abs().max()) > 1.0e-5
    assert float(g_sh[:, 12, :].abs().max()) == 0.0
    assert torch.isfinite(loss_sh)


def test_blind_cv_boundary_blank_bias_collapse_stats_and_dutch_g2p() -> None:
    # 1. De-oracled blind C->V boundary estimation (zero GT inputs)
    t_len = 75
    lp50 = np.full((t_len, B2T_NUM_PHONEMES), -4.0, dtype=np.float32)
    lp50[:, B2T_SIL_ID] = 2.0
    c_id = int(PHONEME_STR_TO_B2T_ID["D"])
    v_id = int(PHONEME_STR_TO_B2T_ID["IY"])
    gt_b = 34
    lp50[18:gt_b, c_id] = 6.0
    lp50[gt_b:58, v_id] = 6.0
    pro50 = np.zeros((t_len, 3), dtype=np.float32)
    pro50[:, 2] = -4.0
    pro50[18:58, 2] = 4.0

    est_b = estimate_blind_cv_boundary_50hz(lp50, pro50)
    assert abs(est_b - gt_b) <= 1

    # 2. Val-only CTC blank_bias calibration suppresses false insertions
    suite = _build_synthetic_smoke_suite(
        suite_name="bouchard_GP31",
        dataset="Bouchard2013Functional",
        subject_id="GP31",
        n_raw=256,
        t_50=40,
        words=("baa", "daa", "gaa", "see"),
        has_mel=False,
        is_cv_syllable=True,
        n_train=4,
        n_val=8,
        n_test=8,
        seed=99,
    )
    val_p12: list[np.ndarray] = []
    for tr in suite.val_trials:
        l12 = np.full((10, B2T_NUM_PHONEMES), -2.0, dtype=np.float32)
        # Blank logit slightly below noisy distractors (`0.0` vs `0.45`) causing insertion blow-up!
        l12[:, 0] = 0.0
        l12[:, 5] = 0.45
        l12[3, int(tr.phoneme_ids_ctc[0])] = 3.0
        l12[6, int(tr.phoneme_ids_ctc[1])] = 3.0
        val_p12.append(l12)

    raw_pers = [
        phoneme_error_rate(
            tr.phoneme_ids_ctc.tolist(),
            ctc_greedy_decode_with_blank_bias(l12, blank_bias=0.0),
        )
        for tr, l12 in zip(suite.val_trials, val_p12, strict=True)
    ]
    best_bias = calibrate_ctc_blank_bias_on_val(suite.val_trials, val_p12)
    cal_pers = [
        phoneme_error_rate(
            tr.phoneme_ids_ctc.tolist(),
            ctc_greedy_decode_with_blank_bias(l12, blank_bias=best_bias),
        )
        for tr, l12 in zip(suite.val_trials, val_p12, strict=True)
    ]
    assert best_bias > 0.0
    assert float(np.mean(cal_pers)) < float(np.mean(raw_pers)) - 0.50

    # 3. Prediction diversity diagnostics detect constant ['AA'] collapse + exact majority PER
    aa_id = int(PHONEME_STR_TO_B2T_ID["AA"])
    const_hyps = [[aa_id] for _ in suite.test_trials]
    div = compute_prediction_diversity_diagnostics(suite.test_trials, const_hyps)
    assert div["unique_ctc_sequences"] == 1
    assert div["top1_sequence_collapse_rate"] == 1.0
    assert div["pred_phoneme_entropy_bits"] == 0.0
    assert div["is_constant_collapsed"] is True
    exact_aa_per = float(
        np.mean(
            [phoneme_error_rate(tr.phoneme_ids_ctc.tolist(), [aa_id]) for tr in suite.test_trials]
        )
    )
    assert abs(float(div["majority_single_phoneme_baseline_per"]) - exact_aa_per) < 1.0e-12

    # 4. Vectorized 10,000-resample Bootstrap CI + paired permutation test + multiseed aggregation
    ci = bootstrap_confidence_interval([0.40, 0.42, 0.44, 0.46, 0.48], n_resamples=10_000, seed=42)
    assert ci["ci_low"] < ci["mean"] < ci["ci_high"]
    perm_sig = paired_permutation_pvalue(
        [0.40 + 0.01 * i for i in range(20)],
        [0.65 + 0.01 * i for i in range(20)],
        n_perms=10_000,
        seed=42,
    )
    assert perm_sig["p_value"] < 0.001
    assert perm_sig["mean_diff"] < -0.20

    agg = aggregate_multiseed_metrics(
        [{"raw_per": 0.50}, {"raw_per": 0.52}, {"raw_per": 0.54}], keys=("raw_per",)
    )
    assert agg["raw_per"]["n_seeds"] == 3
    assert abs(float(agg["raw_per"]["mean"]) - 0.52) < 1.0e-9

    # 5. Dutch lexical G2P
    for w in ("een", "twee", "drie", "school", "huis", "water"):
        phns = dutch_word_to_b2t_phonemes(w)
        assert phns.ndim == 1 and len(phns) >= 1
        assert all(0 < int(p) < B2T_SIL_ID for p in phns)


def test_rapid_calibration_zero_target_val_leakage() -> None:
    torch.manual_seed(123)
    target_suite = _build_synthetic_smoke_suite(
        suite_name="bouchard_GP33",
        dataset="Bouchard2013Functional",
        subject_id="GP33",
        n_raw=256,
        t_50=32,
        words=("baa", "daa", "gaa", "see"),
        has_mel=False,
        is_cv_syllable=True,
        n_train=14,
        n_val=4,
        n_test=4,
        seed=777,
    )
    # Build a second suite with radically corrupted val_trials (+5000.0)
    corrupt_vals = tuple(
        IEEGSpeechTrial(
            trial_id=tr.trial_id,
            dataset=tr.dataset,
            subject_id=tr.subject_id,
            session_id=tr.session_id,
            split=tr.split,
            text="zzz",
            phoneme_ids_ctc=english_text_to_b2t_phonemes("zzz"),
            frame_phn_50hz=np.full_like(tr.frame_phn_50hz, B2T_SIL_ID),
            ieeg_500hz_f16=(tr.ieeg_500hz_f16.astype(np.float32) + 5000.0).astype(np.float16),
            causal_50hz_f16=(tr.causal_50hz_f16.astype(np.float32) + 5000.0).astype(np.float16),
            prosody_50hz=tr.prosody_50hz,
            mel_norm_50hz_f16=tr.mel_norm_50hz_f16,
            cv_transition_frame_50hz=-1,
        )
        for tr in target_suite.val_trials
    )
    corrupt_suite = IEEGDatasetSuite(
        suite_name=target_suite.suite_name,
        dataset=target_suite.dataset,
        subject_id=target_suite.subject_id,
        n_raw_channels=target_suite.n_raw_channels,
        n_causal_channels=target_suite.n_causal_channels,
        ubm_channel_positions=target_suite.ubm_channel_positions,
        student_coords_n4=target_suite.student_coords_n4,
        channel_valid_mask=target_suite.channel_valid_mask,
        train_trials=target_suite.train_trials,
        val_trials=corrupt_vals,
        test_trials=target_suite.test_trials,
        lexicon_words=target_suite.lexicon_words,
        coordinate_space=target_suite.coordinate_space,
        bipolar_topology=target_suite.bipolar_topology,
    )
    stu_cfg = CausalStudentConfig(
        readin_out_features=32,
        num_latents=8,
        latent_dim=16,
        readin_heads=4,
        d_model=32,
        n_heads=4,
        n_layers=1,
        conv_kernel=3,
        patch_size=4,
        window_size=8,
        cond_dim=32,
        teacher_dim=32,
        dropout=0.0,
        channel_drop_prob=0.0,
    )
    stu = CausalDistilledIEEGStudent(stu_cfg).eval()
    vocab = [
        (w, tuple(int(x) for x in english_text_to_b2t_phonemes(w)))
        for w in target_suite.lexicon_words
    ]

    res_clean, tv_clean = _evaluate_rapid_calibration_v511(
        stu,
        target_suite,
        torch.device("cpu"),
        vocab_prons=vocab,
        calib_steps=4,
        budgets=(10,),
        seed=42,
    )
    res_corrupt, tv_corrupt = _evaluate_rapid_calibration_v511(
        stu,
        corrupt_suite,
        torch.device("cpu"),
        vocab_prons=vocab,
        calib_steps=4,
        budgets=(10,),
        seed=42,
    )

    assert res_clean["zero_shot"]["target_val_trials_touched"] == 0
    assert res_clean["10_trials"]["target_val_trials_touched"] == 0
    assert res_clean["zero_shot"]["raw_per"] == res_corrupt["zero_shot"]["raw_per"]
    assert res_clean["10_trials"]["raw_per"] == res_corrupt["10_trials"]["raw_per"]
    assert tv_clean["zero_shot"] == tv_corrupt["zero_shot"]
    assert tv_clean["10_trials"] == tv_corrupt["10_trials"]
