"""Zero-data causal, privacy-firewall, and memmap store unit tests for `NeuroFlow-Voice v7`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.io
import torch

from neuroflow.config import StoragePaths
from neuroflow.sappi import B2T_BLANK_ID, B2T_SIL_ID
from neuroflow.v7_inner_privacy import (
    CausalMentalPasswordGate,
    MentalPasswordGateConfig,
    OrthogonalIntentReadIn,
    PrivacyGateState,
    build_or_load_v7_inner_lis_store,
    compute_principal_subspace_geometry,
    fit_private_cognitive_subspace_basis,
    passphrase_to_b2t_phoneme_ids,
    run_three_tier_paralysis_and_parcellation_analysis,
)


def _make_peaked_ctc_logits(phn_seq: tuple[int, ...], frames_per_phn: int = 2) -> np.ndarray:
    """Construct synthetic `(T_12_5, 41)` logits peaking sharply along `phn_seq` with blanks."""
    rows: list[np.ndarray] = []
    for p in phn_seq:
        if p in (B2T_SIL_ID, B2T_BLANK_ID):
            r_sil = np.full((41,), -4.0, dtype=np.float32)
            r_sil[B2T_SIL_ID] = 5.0
            rows.append(r_sil)
            continue
        for _ in range(frames_per_phn):
            r_p = np.full((41,), -4.0, dtype=np.float32)
            r_p[p] = 6.0
            rows.append(r_p)
        r_b = np.full((41,), -4.0, dtype=np.float32)
        r_b[B2T_BLANK_ID] = 5.5
        rows.append(r_b)
    return np.stack(rows, axis=0)


def test_mental_password_gate_zero_bit_privacy_lookahead_and_hotswap() -> None:
    """Verify `0.0`-bit `LOCKED` mask, `0.0` lookahead, passphrase unlock, watchdog & hot-swap."""
    cfg = MentalPasswordGateConfig(
        unlock_llr_threshold=-0.50,
        arm_llr_threshold=-0.80,
        lock_llr_threshold=-0.50,
        watchdog_sigma_cap=18.0,
    )
    gate = CausalMentalPasswordGate(cfg)
    assert gate.state == PrivacyGateState.LOCKED

    # 1. Non-password inner speech / random logits must NEVER leak a single non-zero bit!
    rng = np.random.default_rng(1101)
    priv_logits = rng.standard_normal((24, 41)).astype(np.float32)
    priv_logits[:, 5] += 4.0  # arbitrary non-password phoneme stream
    for t in range(priv_logits.shape[0]):
        res = gate.step_patch_12_5hz(priv_logits[t], max_abs_neural_sigma=3.2)
        assert not res.is_unlocked
        masked_sap = gate.enforce_zero_bit_sappi_mask(torch.full((1, 4, 45), 99.0))
        masked_pcm = gate.enforce_zero_bit_pcm_mask(np.full((480,), 0.85, dtype=np.float32))
        assert float(torch.max(torch.abs(masked_sap)).item()) == 0.0
        assert float(np.max(np.abs(masked_pcm))) == 0.0

    # 2. Strict `0.0` future lookahead perturbation check on `step_patch_12_5hz`
    pwd_ids = passphrase_to_b2t_phoneme_ids("chitty chitty bang bang")
    seq_a = _make_peaked_ctc_logits(pwd_ids, frames_per_phn=1)
    seq_b = seq_a.copy()
    cut = 7
    seq_b[cut + 1 :] += 50.0

    g_a = CausalMentalPasswordGate(cfg)
    g_b = CausalMentalPasswordGate(cfg)
    for t in range(cut + 1):
        ra = g_a.step_patch_12_5hz(seq_a[t])
        rb = g_b.step_patch_12_5hz(seq_b[t])
        assert ra.state == rb.state
        assert ra.passphrase_llr == rb.passphrase_llr
        assert ra.prefix_llr == rb.prefix_llr

    # 3. Full mental password sequence transitions cleanly to `UNLOCKED_SPEAKING`
    gate.reset()
    unlocked_seen = False
    for t in range(seq_a.shape[0]):
        r_step = gate.step_patch_12_5hz(seq_a[t], max_abs_neural_sigma=2.5)
        if r_step.is_unlocked:
            unlocked_seen = True
    assert unlocked_seen
    assert int(gate.state) == int(PrivacyGateState.UNLOCKED_SPEAKING)

    live_sap = torch.ones((1, 4, 45), dtype=torch.float32) * 0.42
    assert torch.allclose(gate.enforce_zero_bit_sappi_mask(live_sap), live_sap)

    # 4. `IEC 62304` hardware saturation watchdog (`sigma > 18.0`) forces immediate `LOCKED`
    wd = gate.step_patch_12_5hz(seq_a[0], max_abs_neural_sigma=24.0)
    assert wd.watchdog_tripped
    assert wd.just_locked
    assert wd.state == PrivacyGateState.LOCKED
    assert float(torch.max(torch.abs(gate.enforce_zero_bit_sappi_mask(live_sap))).item()) == 0.0

    # 5. Zero-retrain runtime passphrase hot-swap (`"unlock voice"`)
    gate.set_passphrase("unlock voice")
    custom_seq = _make_peaked_ctc_logits(passphrase_to_b2t_phoneme_ids("unlock voice"), 1)
    assert any(
        gate.step_patch_12_5hz(custom_seq[t]).is_unlocked for t in range(custom_seq.shape[0])
    )


def test_orthogonal_intent_readin_null_subspace_cayley_and_step_equivalence() -> None:
    """Verify private-subspace nulling (`< 1e-6`), `SO(D)` orthogonality & causal step match."""
    rng = np.random.default_rng(7702)
    d_feat = 64

    # Construct synthetic private working-memory subspace spanning first 6 canonical axes
    x_priv = rng.standard_normal((160, d_feat)).astype(np.float32) * 0.05
    x_priv[:, :6] += rng.standard_normal((160, 6)).astype(np.float32) * 4.5
    x_comm = rng.standard_normal((160, d_feat)).astype(np.float32) * 0.10
    x_comm[:, 6:18] += rng.standard_normal((160, 12)).astype(np.float32) * 3.0

    u_priv = fit_private_cognitive_subspace_basis(x_priv, x_comm, priv_rank=6)
    assert u_priv.shape == (d_feat, 6)
    orth_err = float(np.max(np.abs(u_priv.T @ u_priv - np.eye(6, dtype=np.float32))))
    assert orth_err < 1e-5

    geom = compute_principal_subspace_geometry(x_comm * 2.0, x_comm * 0.8, rank=8)
    assert geom["mean_cos2_overlap"] > 0.95
    assert 0.35 <= geom["inner_to_overt_rms_ratio"] <= 0.45

    torch.manual_seed(42)
    adapter = OrthogonalIntentReadIn(
        in_features=d_feat,
        out_features=d_feat,
        w_anchor=torch.eye(d_feat),
        u_priv_dr=u_priv,
        low_rank_rot=12,
        input_dropout=0.0,
    ).eval()
    with torch.no_grad():
        adapter.skew_v.normal_(0.0, 0.15)

    # Pure private-subspace vectors must project to exact zero (`< 1e-5`)
    pure_priv_coeff = torch.randn((2, 10, 6), dtype=torch.float32)
    pure_priv_sig = torch.matmul(pure_priv_coeff, torch.from_numpy(u_priv.T))
    nulled = adapter.null_private_subspace(pure_priv_sig)
    assert float(torch.max(torch.abs(nulled)).item()) < 1e-5

    # Cayley transform must lie strictly on `SO(D)` (`Q^T Q == I`)
    q_mat = adapter.cayley_orthogonal_matrix()
    so_err = float(torch.max(torch.abs(q_mat.T @ q_mat - torch.eye(d_feat))).item())
    assert so_err < 1e-5

    # `forward_batch` vs `forward_step` equivalence + `0.0` future lookahead
    x_seq = torch.randn((2, 12, d_feat), dtype=torch.float32)
    sess = torch.zeros((2,), dtype=torch.long)
    with torch.no_grad():
        y_batch = adapter.forward_batch(x_seq, sess)
        y_steps = torch.cat([adapter.forward_step(x_seq[:, t], sess) for t in range(12)], dim=1)
        assert float(torch.max(torch.abs(y_batch - y_steps)).item()) < 1e-6

        x_pert = x_seq.clone()
        x_pert[:, 6:] += 50.0
        y_pert = adapter.forward_batch(x_pert, sess)
        assert float(torch.max(torch.abs(y_batch[:, :6] - y_pert[:, :6])).item()) == 0.0


def test_v7_kunz_memmap_store_and_four_patient_paralysis_scaling(tmp_path: Path) -> None:
    """Verify Kunz `.mat` parsing, zero-pickle memmap reload, `6v/44` parcellation & LIS scaling."""
    raw_dir = tmp_path / "raw_kunz"
    for sub in (
        "chittychittybangbang",
        "sentenceData",
        "conjunctiveCounting",
        "isolatedVerbalBehaviors",
    ):
        (raw_dir / sub).mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(2027)
    d_el = 32  # 32 electrodes -> 64D `[spikePow, binnedTX]`

    def _save_synthetic_mat(
        path: Path,
        *,
        n_trials: int = 16,
        bin_ms: int = 20,
        sentences: list[str] | None = None,
        cues: tuple[list[int], list[str]] | None = None,
        chan_sets: tuple[list[np.ndarray], list[str]] | None = None,
        class_signal_strength: float = 2.8,
    ) -> None:
        frames_per_trial = 24 if bin_ms == 20 else 48
        total_t = n_trials * (frames_per_trial + 4) + 8
        sbp = rng.standard_normal((total_t, d_el)).astype(np.float32) * 0.35
        tx = rng.standard_normal((total_t, d_el)).astype(np.float32) * 0.35
        epochs = np.zeros((n_trials, 2), dtype=np.int32)
        for i in range(n_trials):
            s0 = 2 + i * (frames_per_trial + 4)
            s1 = s0 + frames_per_trial
            epochs[i] = [s0 + 1, s1]  # 1-based MATLAB inclusive
            if cues is not None:
                cls_id = cues[0][i] - 1
                sbp[s0:s1, (cls_id * 4) % d_el : ((cls_id * 4) % d_el) + 4] += class_signal_strength
                tx[s0:s1, (cls_id * 4) % d_el : ((cls_id * 4) % d_el) + 4] += class_signal_strength

        mdict: dict[str, object] = {
            "spikePow": sbp,
            "binnedTX": tx,
            "goTrialEpochs": epochs,
            "binSize": np.array([[bin_ms]], dtype=np.int32),
        }
        if sentences is not None:
            arr_s = np.empty((len(sentences), 1), dtype=object)
            for idx, s in enumerate(sentences):
                arr_s[idx, 0] = s
            mdict["sentenceText"] = arr_s
        if cues is not None:
            mdict["trialCues"] = np.asarray(cues[0], dtype=np.int32).reshape(-1, 1)
            arr_c = np.empty((1, len(cues[1])), dtype=object)
            for idx, c in enumerate(cues[1]):
                arr_c[0, idx] = c
            mdict["cueList"] = arr_c
        if chan_sets is not None:
            cs_obj = np.empty((1, len(chan_sets[0])), dtype=object)
            cn_obj = np.empty((1, len(chan_sets[1])), dtype=object)
            for idx, (idxs, nm) in enumerate(zip(chan_sets[0], chan_sets[1], strict=True)):
                cs_obj[0, idx] = idxs
                cn_obj[0, idx] = nm
            mdict["chanSets"] = cs_obj
            mdict["chanSetNames"] = cn_obj
        scipy.io.savemat(str(path), mdict)

    # 1. `chittychittybangbang` (`*` prefix marks password-cued trials)
    sents_pwd = ["*you feel good" if i % 2 == 0 else "closer please" for i in range(12)]
    _save_synthetic_mat(
        raw_dir / "chittychittybangbang" / "t12.2024.12.19_chittychittybangbang_50words.mat",
        n_trials=12,
        sentences=sents_pwd,
    )
    # 2. `sentenceData` (`10 ms` binSize resampled causally to `20 ms` / `50 Hz`)
    _save_synthetic_mat(
        raw_dir / "sentenceData" / "t15.2024.03.03_imagined_50words.mat",
        n_trials=12,
        bin_ms=10,
        sentences=["you feel good"] * 12,
    )
    # 3. `conjunctiveCounting` private cognitive block
    _save_synthetic_mat(
        raw_dir / "conjunctiveCounting" / "t15.2024.12.15_conjunctive_counting.mat",
        n_trials=10,
        sentences=[""] * 10,
    )
    # 4. `T12` (`Area 6v` + `Area 44` Broca) & `T17` (LIS) `isolatedVerbalBehaviors`
    cue_words = ["ban", "choice", "day", "feel"]
    cue_seq = [(i % 4) + 1 for i in range(24)]
    t12_sets = (
        [np.arange(1, 17, dtype=np.int32), np.arange(17, 33, dtype=np.int32)],
        ["6v", "44"],
    )
    for fn in (
        "t12.2023.08.15_attempted_raw.mat",
        "t12.2023.08.15_imagined1stMotor_raw.mat",
        "t17.2024.12.09_attempted_raw.mat",
        "t17.2024.12.09_imagined1stMotor_raw.mat",
    ):
        _save_synthetic_mat(
            raw_dir / "isolatedVerbalBehaviors" / fn,
            n_trials=24,
            cues=(cue_seq, cue_words),
            chan_sets=t12_sets if fn.startswith("t12") else None,
        )

    paths = StoragePaths.resolve(storage_root=tmp_path / "store_root")
    store_built = build_or_load_v7_inner_lis_store(raw_root=raw_dir, paths=paths)
    store_reloaded = build_or_load_v7_inner_lis_store(raw_root=raw_dir, paths=paths)
    assert len(store_built.trials) == len(store_reloaded.trials)

    pwd_trials = store_reloaded.filter_trials(folder_kind="chittychittybangbang")
    assert any(t.has_mental_password and t.regime == "password_cued_inner" for t in pwd_trials)
    assert any((not t.has_mental_password) and t.regime == "inner_speech" for t in pwd_trials)

    t12_map = store_reloaded.array_maps["t12"]
    assert t12_map.feature_indices_for_region("6v").size == 32
    assert t12_map.feature_indices_for_region("44").size == 32

    scaling = run_three_tier_paralysis_and_parcellation_analysis(store_reloaded, n_permutations=200)
    assert scaling["t12_area6v_vs_area44_broca_ablation"]["available"] is True
    lis_att = scaling["per_patient_scaling_law"]["t17"]["lis_attempted"]
    assert lis_att["available"] is True
    assert lis_att["accuracy"] >= 0.75
    assert lis_att["p_value"] < 0.05
