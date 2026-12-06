"""Zero-data strict causality, equivalence, and self-healing tests for `NeuroFlow-Voice v6`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.io
import torch

from neuroflow.config import StoragePaths
from neuroflow.sappi import SAPPI_DIM
from neuroflow.v6_expressive_selfheal import (
    AlwaysOnImplicitVADMachine,
    AlwaysOnVADConfig,
    CausalRNNTBridge,
    CausalRNNTConfig,
    CausalTransformerWordRescorer,
    CausalWelfordChannelScaler,
    SinkhornLoRASessionReadIn,
    VolitionalProsodyConfig,
    VolitionalProsodyResidualBridge,
    build_continuous_always_on_neural_stream,
    build_or_load_control_paralinguistic_store,
    classify_question_intonation_from_f0,
    compute_three_pitch_melody_metrics,
    compute_unsupervised_infomax_score,
    detect_hardware_precision,
    extract_waveform_f0_and_energy_50hz,
    infer_paralinguistic_cue_metadata,
    reconstruct_lpcnet_36d_features,
    rnnt_loss_fp32_exact,
    summarize_always_on_telemetry,
)


def test_volitional_prosody_step0_identity_zero_leakage_and_streaming() -> None:
    """Verify Step-0 studio identity (`< 1e-6`), `0.0` future leakage, and `< 1e-5` step match."""
    torch.manual_seed(42)
    cfg = VolitionalProsodyConfig(cond_dim=64, hidden_dim=48, zero_init_residual=True)
    bridge = VolitionalProsodyResidualBridge(cfg).eval()

    sap_can = torch.randn((2, 24, SAPPI_DIM), dtype=torch.float32)
    sap_can[:, :, :41] = torch.softmax(sap_can[:, :, :41], dim=-1)
    sap_can[:, :, 41] = torch.sigmoid(sap_can[:, :, 41])
    sap_can[:, :, 42] = torch.clamp(sap_can[:, :, 42], -2.0, 2.0)
    sap_can[:, :, 43] = torch.clamp(sap_can[:, :, 43], -3.0, 3.0)
    sap_can[:, :, 44] = torch.sigmoid(sap_can[:, :, 44])

    h_50 = torch.randn((2, 24, 64), dtype=torch.float32)
    pro_neu = torch.randn((2, 24, 3), dtype=torch.float32)

    # 1. Step-0 bit-level studio identity when `zero_init_residual=True`
    with torch.no_grad():
        sap_step0, _, _ = bridge.forward_batch(sap_can, h_50, pro_neu, melody_mode=False)
    assert float(torch.max(torch.abs(sap_step0 - sap_can)).item()) == 0.0

    # Activate non-trivial weights to test strict causality & batch-vs-step equivalence
    with torch.no_grad():
        torch.nn.init.normal_(bridge.head.weight, std=0.15)
        bridge.head.bias.fill_(0.25)
        bridge.beta_f0.fill_(1.15)
        bridge.beta_en.fill_(0.90)

    # 2. Future perturbation (`+50.0` on `t > 11`) -> `0.0` leakage on `0 .. 11`
    t_cut = 12
    h_shock = h_50.clone()
    pro_shock = pro_neu.clone()
    h_shock[:, t_cut:, :] += 50.0
    pro_shock[:, t_cut:, :] += 50.0
    with torch.no_grad():
        out_clean, g_clean, m_clean = bridge.forward_batch(sap_can, h_50, pro_neu, melody_mode=True)
        out_shock, g_shock, m_shock = bridge.forward_batch(
            sap_can, h_shock, pro_shock, melody_mode=True
        )
    assert float(torch.max(torch.abs(out_clean[:, :t_cut] - out_shock[:, :t_cut])).item()) == 0.0
    assert float(torch.max(torch.abs(g_clean[:, :t_cut] - g_shock[:, :t_cut])).item()) == 0.0
    assert float(torch.max(torch.abs(m_clean[:, :t_cut] - m_shock[:, :t_cut])).item()) == 0.0

    # 3. `forward_batch` vs frame-by-frame `forward_step` equivalence (`< 1e-5`)
    for mel_flag in (False, True):
        with torch.no_grad():
            b_sap, b_g, b_m = bridge.forward_batch(sap_can, h_50, pro_neu, melody_mode=mel_flag)
            st = bridge.init_state(batch_size=2, device="cpu")
            s_sap_list, s_g_list, s_m_list = [], [], []
            for t in range(24):
                ys, yg, ym, st = bridge.forward_step(
                    sap_can[:, t : t + 1, :],
                    h_50[:, t : t + 1, :],
                    pro_neu[:, t : t + 1, :],
                    st,
                    melody_mode=mel_flag,
                )
                s_sap_list.append(ys)
                s_g_list.append(yg)
                s_m_list.append(ym)
            s_sap = torch.cat(s_sap_list, dim=1)
            s_g = torch.cat(s_g_list, dim=1)
            s_m = torch.cat(s_m_list, dim=1)

        assert float(torch.max(torch.abs(b_sap - s_sap)).item()) < 1e-5
        assert float(torch.max(torch.abs(b_g - s_g)).item()) < 1e-5
        assert float(torch.max(torch.abs(b_m - s_m)).item()) < 1e-5


def test_sinkhorn_lora_step0_exact_identity_birkhoff_and_gradients() -> None:
    """Verify centered Sinkhorn `0.0` Step-0 diff, unit row/col sums, and live gradients."""
    torch.manual_seed(7)
    dim = 512
    w_anc = torch.randn((dim, dim), dtype=torch.float32) * 0.04
    b_anc = torch.randn((dim,), dtype=torch.float32) * 0.02
    x = torch.randn((2, 16, dim), dtype=torch.float32)
    sess = torch.zeros((2,), dtype=torch.long)

    adapter = SinkhornLoRASessionReadIn(w_anchor=w_anc, b_anchor=b_anc).eval()
    expected_step0 = torch.nn.functional.softsign(torch.matmul(x, w_anc) + b_anc.view(1, 1, dim))
    with torch.no_grad():
        actual_step0 = adapter.forward_batch(x, sess)
        step_out = torch.cat(
            [adapter.forward_step(x[:, t, :], sess) for t in range(16)],
            dim=1,
        )

    # Exact floating-point Step-0 equivalence & batch/step equivalence
    assert float(torch.max(torch.abs(actual_step0 - expected_step0)).item()) < 1e-6
    assert float(torch.max(torch.abs(actual_step0 - step_out)).item()) < 1e-6

    # Verify gradients wrt `perm_logits` are alive right from Step 0!
    adapter.train()
    y = adapter.forward_batch(x, sess)
    loss = (y**2).mean() + adapter.proximal_trust_region_loss()
    torch.autograd.backward(loss)
    assert adapter.perm_logits.grad is not None
    assert float(torch.norm(adapter.perm_logits.grad).item()) > 1e-6

    # Perturb `perm_logits` and verify row sums == 1.0 and col sums == 1.0
    with torch.no_grad():
        adapter.perm_logits.normal_(mean=0.0, std=0.8)
        p_kdd = adapter.effective_array_permutations()
        row_err = float(torch.max(torch.abs(p_kdd.sum(dim=-1) - 1.0)).item())
        col_err = float(torch.max(torch.abs(p_kdd.sum(dim=-2) - 1.0)).item())
    assert row_err < 1e-5
    assert col_err < 1e-5

    # Welford causal scaler zero-leakage & batch/step equivalence
    welford = CausalWelfordChannelScaler(num_channels=64, blend_strength=0.5)
    xw = torch.randn((2, 20, 64), dtype=torch.float32)
    xw_shock = xw.clone()
    xw_shock[:, 10:, :] += 50.0
    yb_clean = welford.forward_batch(xw)
    yb_shock = welford.forward_batch(xw_shock)
    assert float(torch.max(torch.abs(yb_clean[:, :10] - yb_shock[:, :10])).item()) == 0.0

    wst = welford.init_state(batch_size=2)
    ys_w = []
    for t in range(20):
        yt, wst = welford.forward_step(xw[:, t, :], wst)
        ys_w.append(yt)
    assert float(torch.max(torch.abs(yb_clean - torch.stack(ys_w, dim=1))).item()) < 1e-6


def test_causal_rnnt_loss_convergence_s15_bridge_and_rescorer() -> None:
    """Verify `FP32` `RNN-T` loss converges on toy sequence and `Mode S1.5` emits valid SAPPI."""
    torch.manual_seed(99)
    cfg = CausalRNNTConfig(enc_dim=64, vocab_size=41, pred_dim=48, joint_dim=48)
    rnnt = CausalRNNTBridge(cfg)
    enc = torch.randn((2, 10, 64), dtype=torch.float32)
    targets = torch.tensor([[3, 12, 25], [8, 19, 40]], dtype=torch.long)
    t_lens = torch.tensor([10, 9], dtype=torch.long)
    u_lens = torch.tensor([3, 3], dtype=torch.long)

    opt = torch.optim.AdamW(rnnt.parameters(), lr=8e-3)
    losses: list[float] = []
    for _ in range(18):
        logits = rnnt.forward_joint_lattice(enc, targets)
        loss = rnnt_loss_fp32_exact(logits, targets, t_lens, u_lens)
        opt.zero_grad()
        torch.autograd.backward(loss)
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0] * 0.55

    # Mode S1.5 single-patch causal step
    rnnt.eval()
    st = rnnt.init_state(batch_size=1)
    pro_4 = torch.zeros((4, 3), dtype=torch.float32)
    ctc_1d = torch.zeros((41,), dtype=torch.float32)
    _, sap_4, st_next = rnnt.step_patch_s15(enc[0, 0], ctc_1d, pro_4, st)
    assert sap_4.shape == (1, 4, SAPPI_DIM)
    simplex_err = float(torch.max(torch.abs(sap_4[0, :, :41].sum(dim=-1) - 1.0)).item())
    assert simplex_err < 1e-5
    assert st_next.last_token.shape == (1,)

    # Causal Transformer word rescorer zero future token leakage
    rescorer = CausalTransformerWordRescorer(
        vocab_size=32, d_model=48, n_heads=4, n_layers=2
    ).eval()
    tok_a = torch.randint(0, 32, (2, 12), dtype=torch.long)
    tok_b = tok_a.clone()
    tok_b[:, 6:] = (tok_b[:, 6:] + 7) % 32
    with torch.no_grad():
        lg_a = rescorer.forward_logits(tok_a)
        lg_b = rescorer.forward_logits(tok_b)
    assert float(torch.max(torch.abs(lg_a[:, :6] - lg_b[:, :6])).item()) < 1e-5


def test_control_store_lpcnet36d_and_always_on_zero_false_wake(tmp_path: Path) -> None:
    """Verify zero-pickle control store, 36D LPCNet math, prosody metrics, and `Always-On` VAD."""
    prof = detect_hardware_precision("cpu")
    assert prof.mode == "fp32"

    # Cue classifier checks
    assert infer_paralinguistic_cue_metadata("You feel good?") == ("question_vs_statement", 1, -1)
    assert infer_paralinguistic_cue_metadata("Tell MY family now.") == ("word_emphasis", 0, 1)
    assert infer_paralinguistic_cue_metadata("Sing melody high mid low")[0] == "melody_3pitch"

    # Synthetic `t15_control_experiment` `.mat` roundtrip -> zero-pickle `open_memmap`
    ctrl_dir = tmp_path / "t15_control_experiment"
    ctrl_dir.mkdir(parents=True)
    rng = np.random.default_rng(123)
    n_tr = 10
    sp_obj = np.empty((n_tr,), dtype=object)
    tc_obj = np.empty((n_tr,), dtype=object)
    cues_list = [
        "You feel good?",
        "You feel good.",
        "Tell *my* family.",
        "Sing melody low",
        "Sing melody high",
        "Closer please?",
        "Closer please.",
        "Tell MY nurse.",
        "Sing melody mid",
        "Sing melody high",
    ]
    for i in range(n_tr):
        sp_obj[i] = rng.normal(0.0, 1.0, size=(64, 256)).astype(np.float32)
        tc_obj[i] = rng.poisson(0.5, size=(64, 256)).astype(np.float32)
    scipy.io.savemat(
        ctrl_dir / "t15_day482_block00.mat",
        {
            "spikepow_trials": sp_obj,
            "threshcross_trials": tc_obj,
            "cues": np.array(cues_list, dtype=object),
        },
    )

    paths = StoragePaths.resolve(storage_root=tmp_path / "storage").ensure_dirs()
    store = build_or_load_control_paralinguistic_store(ctrl_dir, paths=paths)
    assert store is not None
    assert len(store.adapt_trials) >= 5
    assert len(store.eval_trials) >= 2

    # 36D LPCNet Levinson-Durbin feature reconstruction sanity
    lpc20 = rng.uniform(-1.5, 1.5, size=(15, 20)).astype(np.float32)
    f36 = reconstruct_lpcnet_36d_features(lpc20)
    assert f36.shape == (15, 36)
    assert np.all(np.isfinite(f36))

    # Acoustic rising question intonation & 3-pitch melody evaluator
    sr = 24000
    t_grid = np.arange(sr, dtype=np.float64) / float(sr)
    f_inst = 130.0 + 70.0 * np.maximum(0.0, (t_grid - 0.5) / 0.5)
    phase = 2.0 * np.pi * np.cumsum(f_inst) / float(sr)
    wav_q = (0.4 * np.sin(phase)).astype(np.float32)
    f0_est, _, vd_est = extract_waveform_f0_and_energy_50hz(wav_q)
    is_q, slope_st = classify_question_intonation_from_f0(f0_est, vd_est)
    assert is_q is True
    assert slope_st > 1.2

    mel_res = compute_three_pitch_melody_metrics(
        [
            np.full((10,), 120.0, dtype=np.float32),
            np.full((10,), 165.0, dtype=np.float32),
            np.full((10,), 220.0, dtype=np.float32),
        ],
        [0, 1, 2],
    )
    assert mel_res["pairwise_order_acc"] == 1.0
    assert mel_res["pearson_r"] > 0.95

    # InfoMax score finiteness
    lg_rand = torch.randn((24, 41), dtype=torch.float32)
    sc, n_act = compute_unsupervised_infomax_score(lg_rand)
    assert torch.isfinite(sc)
    assert n_act >= 2

    # Always-On continuous stream: 0 false wakes during rest, 100% speech recall
    utts = [rng.normal(0.0, 1.0, size=(80, 512)).astype(np.float32) for _ in range(3)]
    cont_x, segs = build_continuous_always_on_neural_stream(
        utts, ["hello there", "closer please", "you feel good"], min_rest_sec=2.0, max_rest_sec=2.5
    )
    vad_m = AlwaysOnImplicitVADMachine(AlwaysOnVADConfig())
    decs = []
    speech_mask = np.zeros((cont_x.shape[0],), dtype=bool)
    for sg in segs:
        if sg.is_speech:
            speech_mask[sg.start_bin_50hz : sg.end_bin_50hz] = True

    for t_i in range(cont_x.shape[0]):
        probs = np.zeros((41,), dtype=np.float32)
        if speech_mask[t_i]:
            probs[5] = 0.85
            probs[0] = 0.15
            vp = 0.90
        else:
            probs[0] = 0.94
            probs[40] = 0.05
            probs[5] = 0.01
            vp = 0.04
        decs.append(vad_m.step(probs, vp, cont_x[t_i]))

    tel = summarize_always_on_telemetry(decs, segs, false_words_during_rest=0)
    assert tel["false_wake_episodes_per_10min"] == 0.0
    assert tel["speech_segment_detection_recall"] == 1.0
    assert tel["onset_clipping_rate"] == 0.0
