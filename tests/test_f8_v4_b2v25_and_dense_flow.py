"""Milestones F8–F11 zero-data unit tests for `NeuroFlow-Voice v4` (`v4_b2v`).

Verifies:
  1. `LPCNetRVQTokenizer` train-only residual vector quantization, `.npz` zero-pickle roundtrip,
     and differentiable soft codebook expectation embeddings;
  2. Synthetic `t15_day025` `.mat` (`36D -> 20D` LPCNet, `spikepow + threshcross`, `speech_indices`)
     loading & zero-copy `open_memmap` shard roundtrip with chronological split isolation;
  3. `TriModalB2VFrontend` (`100 Hz -> 50 Hz -> 12.5 Hz`):
     - Strict `0.0` future leakage under `+50.0` perturbation across all 3 time scales;
     - Batch (`forward_batch_100hz`) vs. streaming (`step_pair_10ms` & `step_10ms`) equivalence
       (`< 1e-5`);
     - Full 4-objective `compute_trimodal_loss` backward gradient health;
  4. `PriorAnchoredDenseMeanFlow`:
     - Exact step-0 equivalence (`< 1e-6`) with the pretrained `OneStepMeanFlowHead` prior even
       under non-zero random dense neural inputs;
     - `OT-CFM` teacher + bounded-endpoint `1-Step MeanFlow` loss convergence & `< 1e-5`
       batch-vs-step equivalence;
  5. Stateful static-shape `ONNX Runtime` (`StatefulONNXTriModalFrontend` &
     `StatefulONNXDenseMeanFlow`) `< 1e-5` equivalence with PyTorch streaming steps.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.io
import torch

from neuroflow.config import StoragePaths
from neuroflow.flow import CausalFlowConfig, FrameCausalOTCFMHead, OneStepMeanFlowHead
from neuroflow.sappi import SAPPI_DIM
from neuroflow.v4_b2v import (
    DensePriorFlowConfig,
    DifferentiableRVQEmbedding,
    LPCNetRVQTokenizer,
    PriorAnchoredDenseMeanFlow,
    StatefulONNXDenseMeanFlow,
    StatefulONNXTriModalFrontend,
    TriModalB2VFrontend,
    TriModalFrontendConfig,
    build_or_load_b2v25_trimodal_store,
)


def test_lpcnet_rvq_tokenizer_and_differentiable_embedding(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    raw = (rng.standard_normal((512, 20)) * 0.65).astype(np.float32)

    tok = LPCNetRVQTokenizer.fit_on_train(raw, num_codebooks=4, codebook_size=32, max_iters=12)
    codes_1 = tok.encode_np(raw[:, :])
    rec_4 = tok.decode_np(codes_1)

    # Single-stage error must exceed 4-stage residual quantization error
    tok_1 = LPCNetRVQTokenizer.fit_on_train(raw, num_codebooks=1, codebook_size=32, max_iters=12)
    rec_1 = tok_1.decode_np(tok_1.encode_np(raw))
    mse_1 = float(np.mean((raw - rec_1) ** 2))
    mse_4 = float(np.mean((raw - rec_4) ** 2))
    assert mse_4 < mse_1 * 0.75

    npz_p = tmp_path / "rvq.npz"
    tok.save_npz(npz_p)
    tok_reloaded = LPCNetRVQTokenizer.load_npz(npz_p)
    assert np.allclose(tok.codebooks, tok_reloaded.codebooks)

    emb_mod = DifferentiableRVQEmbedding(num_codebooks=4, codebook_size=32, feat_dim=20, out_dim=48)
    emb_mod.bind_tokenizer(tok_reloaded)
    logits = torch.randn(2, 10, 4, 32, requires_grad=True)
    soft_emb, exp_lpc = emb_mod(logits)
    assert soft_emb.shape == (2, 10, 48)
    assert exp_lpc.shape == (2, 10, 20)
    (soft_emb.sum() + exp_lpc.sum()).backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_b2v25_mat_loader_and_sharded_memmap_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    b2v_root = tmp_path / "b2v_raw"
    for sess_name in ("t15_day025", "t15_day195"):
        sdir = b2v_root / "t15_neural_data" / sess_name
        sdir.mkdir(parents=True, exist_ok=True)

        n_trials = 10
        sp_cells = np.empty((n_trials,), dtype=object)
        tc_cells = np.empty((n_trials,), dtype=object)
        lpc_cells = np.empty((n_trials,), dtype=object)
        w_cells = np.empty((n_trials,), dtype=object)
        cues = np.array(["I like to take care."] * n_trials, dtype=object)

        for i in range(n_trials):
            t_bins = 64 + 8 * (i % 3)
            sp_cells[i] = rng.standard_normal((t_bins, 256)).astype(np.float32)
            tc_cells[i] = rng.standard_normal((t_bins, 256)).astype(np.float32)
            # Full 36D LPCNet features (`[0:18]` cepstra + `[18:20]` pitch + `[20:36]` LPC)
            lpc_cells[i] = (rng.standard_normal((t_bins, 36)) * 0.4).astype(np.float32)
            w_cells[i] = np.array([[4, 12], [14, 24], [26, 34], [36, 46], [48, 58]], dtype=np.int32)

        scipy.io.savemat(
            str(sdir / f"{sess_name}_neural_data.mat"),
            {
                "session": sess_name,
                "spikepow_trials": sp_cells,
                "threshcross_trials": tc_cells,
                "cues": cues,
            },
        )
        scipy.io.savemat(
            str(sdir / f"{sess_name}_target_speech_feats.mat"),
            {"target_speech_feats_word": lpc_cells},
        )
        scipy.io.savemat(
            str(sdir / f"{sess_name}_speech_indices.mat"),
            {"word_indices": w_cells},
        )

    paths = StoragePaths.resolve(storage_root=tmp_path / "storage").ensure_dirs()
    store = build_or_load_b2v25_trimodal_store(
        paths=paths,
        b2v_raw_root=b2v_root,
        rvq_codebooks=4,
        rvq_vocab_size=16,
    )
    assert len(store.train_trials) == 8
    assert len(store.val_trials) == 1
    assert len(store.test_trials) == 1
    assert len(store.heldout_session_trials) == 10

    tr0 = store.train_trials[0]
    assert tr0.neural_100hz_f16.shape[1] == 512
    assert tr0.lpc20_100hz_f16.shape == (tr0.neural_100hz_f16.shape[0], 20)
    assert tr0.lpc_rvq_50hz_u8.shape == (tr0.neural_100hz_f16.shape[0] // 2, 4)
    assert tr0.prosody_50hz_f16.shape == (tr0.neural_100hz_f16.shape[0] // 2, 3)

    # Zero-copy reload must return identical shapes and values
    reloaded = build_or_load_b2v25_trimodal_store(
        paths=paths,
        b2v_raw_root=b2v_root,
        rvq_codebooks=4,
        rvq_vocab_size=16,
    )
    assert np.allclose(tr0.neural_100hz_f16, reloaded.train_trials[0].neural_100hz_f16)


def test_trimodal_frontend_zero_future_leakage_and_streaming_equivalence() -> None:
    torch.manual_seed(2026)
    cfg = TriModalFrontendConfig(
        in_features=32,
        num_sessions=3,
        d_model=64,
        n_heads=4,
        n_layers=2,
        local_conv_kernel=5,
        patch_size=6,
        window_size=8,
        phn_emb_dim=16,
        rvq_vocab_size=32,
        rvq_emb_dim=16,
        cond_dim=48,
        input_dropout=0.0,
        dropout=0.0,
    )
    fe = TriModalB2VFrontend(cfg).eval()

    # T_100 = 40 bins (400 ms) -> T_50 = 20 frames -> N_p = 5 patches
    x_a = torch.randn(2, 40, 32)
    x_b = x_a.clone()
    # Drastically perturb future 10 ms bins from index 24 onwards (`t_50 >= 12`, `patch >= 3`)
    x_b[:, 24:, :] += 50.0
    sess = torch.tensor([0, 2], dtype=torch.long)

    with torch.no_grad():
        out_a = fe.forward_batch_100hz(x_a, sess)
        out_b = fe.forward_batch_100hz(x_b, sess)

    assert (
        torch.max(torch.abs(out_a.lpc20_pred_100hz[:, :24] - out_b.lpc20_pred_100hz[:, :24])).item()
        == 0.0
    )
    assert (
        torch.max(torch.abs(out_a.lpc20_pred_50hz[:, :12] - out_b.lpc20_pred_50hz[:, :12])).item()
        == 0.0
    )
    assert (
        torch.max(torch.abs(out_a.phn_logits_50hz[:, :12] - out_b.phn_logits_50hz[:, :12])).item()
        == 0.0
    )
    assert (
        torch.max(torch.abs(out_a.rvq_logits_50hz[:, :12] - out_b.rvq_logits_50hz[:, :12])).item()
        == 0.0
    )
    assert (
        torch.max(torch.abs(out_a.cond_dense_50hz[:, :12] - out_b.cond_dense_50hz[:, :12])).item()
        == 0.0
    )
    assert (
        torch.max(torch.abs(out_a.phn_logits_12_5hz[:, :3] - out_b.phn_logits_12_5hz[:, :3])).item()
        == 0.0
    )

    # Verify `step_10ms` (1 bin at a time) == `forward_batch_100hz` to `< 1e-5`
    state = fe.init_state(batch_size=2)
    s_phn50: list[torch.Tensor] = []
    s_cond50: list[torch.Tensor] = []
    s_lpc100: list[torch.Tensor] = []
    s_phn12: list[torch.Tensor] = []

    for t100 in range(40):
        st_out = fe.step_10ms(x_a[:, t100, :], sess, state)
        if st_out is not None:
            s_phn50.append(st_out.phn_logits_50hz)
            s_cond50.append(st_out.cond_dense_50hz)
            s_lpc100.append(st_out.lpc20_pred_pair_100hz)
            if st_out.phn_logits_12_5hz is not None:
                s_phn12.append(st_out.phn_logits_12_5hz)

    assert torch.max(torch.abs(torch.stack(s_phn50, dim=1) - out_a.phn_logits_50hz)).item() < 1e-5
    assert torch.max(torch.abs(torch.stack(s_cond50, dim=1) - out_a.cond_dense_50hz)).item() < 1e-5
    assert torch.max(torch.abs(torch.cat(s_lpc100, dim=1) - out_a.lpc20_pred_100hz)).item() < 1e-5
    assert torch.max(torch.abs(torch.stack(s_phn12, dim=1) - out_a.phn_logits_12_5hz)).item() < 1e-5

    # Verify full 4-objective loss + gradient health
    fe.train()
    loss, m = fe.compute_trimodal_loss(
        x_noisy_100_btc=x_a,
        x_clean_100_btc=x_a,
        session_idx=sess,
        in_lens_100=torch.tensor([40, 32], dtype=torch.long),
        target_lpc20_100_btd=torch.randn(2, 40, 20),
        target_rvq_50_btk=torch.randint(0, 32, (2, 20, 4)),
        target_frame_phn_50_bt=torch.randint(1, 40, (2, 20)),
        target_prosody_50_bt3=torch.cat([torch.randn(2, 20, 2), torch.ones(2, 20, 1)], dim=-1),
        target_ctc_ids_cat=torch.tensor([2, 5, 40, 3, 8], dtype=torch.long),
        target_ctc_lens=torch.tensor([3, 2], dtype=torch.long),
        ssl_weight=0.2,
    )
    torch.autograd.backward(loss)
    assert m["loss_total"] > 0.0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in fe.parameters())


def test_prior_anchored_dense_meanflow_step0_identity_and_onnx_equivalence(tmp_path: Path) -> None:
    torch.manual_seed(99)
    prior_cfg = CausalFlowConfig(
        target_dim=16,
        cond_dim=SAPPI_DIM,
        hidden_dim=48,
        dilations=(1, 2),
        num_speakers=4,
        speaker_emb_dim=16,
    )
    prior_mf = OneStepMeanFlowHead(prior_cfg).eval()
    prior_cfm = FrameCausalOTCFMHead(prior_cfg).eval()

    dense_cfg = DensePriorFlowConfig(
        sappi_dim=SAPPI_DIM,
        dense_in_dim=32,
        adapter_dim=24,
        target_dim=16,
        hidden_dim=48,
        num_speakers=4,
        speaker_emb_dim=16,
        dilations=(1, 2),
    )
    v4_flow = PriorAnchoredDenseMeanFlow(
        dense_cfg, meanflow_head=prior_mf, cfm_teacher=prior_cfm
    ).eval()

    sappi = torch.randn(2, 16, SAPPI_DIM)
    dense_c = torch.randn(2, 16, 32) * 5.0
    x0 = torch.randn(2, 16, 16) * 0.2
    spk = torch.tensor([1, 3], dtype=torch.long)

    # 1. Step-0 exact bit-equivalence with frozen Phase 1 prior despite large `dense_c`!
    ref_out = prior_mf.sample_batch(sappi, x0_btd=x0, speaker_id=spk)
    v4_out = v4_flow.sample_batch(sappi, dense_cond_btd=dense_c, x0_btd=x0, speaker_id=spk)
    assert torch.max(torch.abs(ref_out - v4_out)).item() < 1e-6

    # 2. Fine-tune 12 steps so `cond_in_proj[:, 45:]` is active, then verify causality & ONNX
    opt = torch.optim.AdamW(v4_flow.parameter_groups(adapter_lr=3e-3, backbone_lr=5e-4))
    target = torch.tanh(sappi[:, :, :16] + dense_c[:, :, :16] * 0.3)
    v4_flow.train()
    for _ in range(8):
        l_c = v4_flow.compute_cfm_teacher_loss(target, sappi, dense_c, speaker_id=spk)
        opt.zero_grad()
        torch.autograd.backward(l_c)
        opt.step()
    v4_flow.sync_meanflow_from_teacher()
    for _ in range(6):
        l_m = v4_flow.compute_distill_meanflow_loss(target, sappi, dense_c, speaker_id=spk)
        opt.zero_grad()
        torch.autograd.backward(l_m)
        opt.step()
    v4_flow.eval()

    # Future perturbation zero leakage
    dense_pert = dense_c.clone()
    dense_pert[:, 9:, :] += 40.0
    y_clean = v4_flow.sample_batch(sappi, dense_cond_btd=dense_c, x0_btd=x0, speaker_id=spk)
    y_pert = v4_flow.sample_batch(sappi, dense_cond_btd=dense_pert, x0_btd=x0, speaker_id=spk)
    assert torch.max(torch.abs(y_clean[:, :9] - y_pert[:, :9])).item() == 0.0

    # PyTorch batch vs PyTorch `step_sample` vs Stateful ONNX `step_sample` (`< 1e-5`)
    st_pt = v4_flow.init_streaming_state(batch_size=1)
    onnx_mf = StatefulONNXDenseMeanFlow(v4_flow, export_dir=tmp_path / "onnx")
    pt_steps: list[torch.Tensor] = []
    ort_steps: list[np.ndarray] = []
    spk0 = torch.tensor([1], dtype=torch.long)

    for t in range(16):
        pt_steps.append(
            v4_flow.step_sample(
                sappi[:1, t],
                st_pt,
                dense_cond_bd=dense_c[:1, t],
                x0_bd=x0[:1, t],
                speaker_id=spk0,
            )
        )
        ort_steps.append(
            onnx_mf.step_sample(
                sappi[0, t].numpy(),
                dense_1d=dense_c[0, t].numpy(),
                x0_1d=x0[0, t].numpy(),
                speaker_idx=1,
            )
        )

    pt_cat = torch.cat(pt_steps, dim=0)
    ort_cat = torch.from_numpy(np.stack(ort_steps, axis=0))
    assert torch.max(torch.abs(y_clean[0] - pt_cat)).item() < 1e-5
    assert torch.max(torch.abs(pt_cat - ort_cat)).item() < 1e-5


def test_stateful_onnx_trimodal_frontend_matches_pytorch_streaming(tmp_path: Path) -> None:
    torch.manual_seed(314)
    cfg = TriModalFrontendConfig(
        in_features=16,
        num_sessions=2,
        d_model=32,
        n_heads=4,
        n_layers=2,
        local_conv_kernel=3,
        patch_size=6,
        window_size=4,  # small window exercises Ring KV-Cache wraparound (> 4 patches)!
        phn_emb_dim=12,
        rvq_vocab_size=16,
        rvq_emb_dim=12,
        cond_dim=24,
        input_dropout=0.0,
        dropout=0.0,
    )
    fe = TriModalB2VFrontend(cfg).eval()
    onnx_fe = StatefulONNXTriModalFrontend(fe, export_dir=tmp_path / "fe_onnx")

    # 24 steps @ 20 ms = 6 patches (> window_size=4, testing full Ring KV eviction!)
    x_100 = torch.randn(1, 48, 16)
    sess = torch.tensor([1], dtype=torch.long)
    pt_state = fe.init_state(batch_size=1)

    for t50 in range(24):
        pair = x_100[:, 2 * t50 : 2 * t50 + 2, :]
        pt_out = fe.step_pair_10ms(pair, sess, pt_state)
        ort_out = onnx_fe.step_pair_10ms(pair[0].numpy(), session_id=1)

        assert torch.max(torch.abs(pt_out.phn_logits_50hz - ort_out.phn_logits_50hz)).item() < 1e-5
        assert torch.max(torch.abs(pt_out.cond_dense_50hz - ort_out.cond_dense_50hz)).item() < 1e-5
        assert torch.max(torch.abs(pt_out.lpc20_pred_50hz - ort_out.lpc20_pred_50hz)).item() < 1e-5
        if pt_out.phn_logits_12_5hz is not None:
            assert ort_out.phn_logits_12_5hz is not None
            assert (
                torch.max(torch.abs(pt_out.phn_logits_12_5hz - ort_out.phn_logits_12_5hz)).item()
                < 1e-5
            )
