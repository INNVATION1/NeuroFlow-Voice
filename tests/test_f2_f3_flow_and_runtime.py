"""Milestone F2 & F3 tests: Causal Flow/MeanFlow streaming equivalence, zero leakage, & runtime."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from neuroflow.config import StoragePaths
from neuroflow.flow import (
    CausalFlowConfig,
    DeterministicL1Head,
    FrameCausalOTCFMHead,
    OneStepMeanFlowHead,
)
from neuroflow.frontend import CausalFrontendConfig, CausalMultimodalFrontend
from neuroflow.runtime import (
    GenerativeMode,
    StreamingNeuroFlowRuntime,
)
from neuroflow.vocoder import (
    AcousticSpaceType,
    MimiCodecLatentSpace,
    OrthogonalSubspaceCodecScaler,
    VocosMelSpace,
)


def test_all_three_heads_batch_vs_streaming_equivalence_and_zero_leakage() -> None:
    torch.manual_seed(303)
    cfg = CausalFlowConfig(
        target_dim=32,
        cond_dim=64,
        hidden_dim=96,
        kernel_size=3,
        dilations=(1, 2, 4, 1),
        num_speakers=3,
    )
    l1_head = DeterministicL1Head(cfg)
    cfm_head = FrameCausalOTCFMHead(cfg)
    mf_head = OneStepMeanFlowHead(cfg)

    # Give AdaLN non-zero weights so modulation paths are actively exercised!
    for m in (l1_head, cfm_head, mf_head):
        for p in m.parameters():
            if p.ndim >= 2:
                torch.nn.init.normal_(p, mean=0.0, std=0.05)
        m.eval()

    cond_a = torch.randn(2, 24, 64)
    x0_a = torch.randn(2, 24, 32)
    spk = torch.tensor([0, 2], dtype=torch.long)

    # 1. Zero Future Leakage check at t = 0..11 when t = 12..23 is corrupted
    cond_b = cond_a.clone()
    x0_b = x0_a.clone()
    cond_b[:, 12:, :] += 80.0
    x0_b[:, 12:, :] -= 80.0

    with torch.no_grad():
        l1_a = l1_head.sample_batch(cond_a, speaker_id=spk)
        l1_b = l1_head.sample_batch(cond_b, speaker_id=spk)
        assert torch.max(torch.abs(l1_a[:, :12, :] - l1_b[:, :12, :])).item() == 0.0

        cfm_a = cfm_head.sample_batch(
            cond_a, n_steps=4, cfg_scale=1.35, x0_btd=x0_a, speaker_id=spk
        )
        cfm_b = cfm_head.sample_batch(
            cond_b, n_steps=4, cfg_scale=1.35, x0_btd=x0_b, speaker_id=spk
        )
        assert torch.max(torch.abs(cfm_a[:, :12, :] - cfm_b[:, :12, :])).item() == 0.0

        mf_a = mf_head.sample_batch(cond_a, x0_btd=x0_a, speaker_id=spk)
        mf_b = mf_head.sample_batch(cond_b, x0_btd=x0_b, speaker_id=spk)
        assert torch.max(torch.abs(mf_a[:, :12, :] - mf_b[:, :12, :])).item() == 0.0

    # 2. Exact Batch == Step-by-Step Streaming Equivalence across L1, 4-Step CFM, & 1-Step MeanFlow
    st_l1 = l1_head.init_streaming_state(batch_size=2)
    st_cfm = cfm_head.init_streaming_state(n_steps=4, cfg_scale=1.35, batch_size=2)
    st_mf = mf_head.init_streaming_state(batch_size=2)

    s_l1 = torch.stack(
        [l1_head.step_sample(cond_a[:, t, :], st_l1, speaker_id=spk) for t in range(24)], dim=1
    )
    s_cfm = torch.stack(
        [
            cfm_head.step_sample(
                cond_a[:, t, :],
                st_cfm,
                n_steps=4,
                cfg_scale=1.35,
                x0_bd=x0_a[:, t, :],
                speaker_id=spk,
            )
            for t in range(24)
        ],
        dim=1,
    )
    s_mf = torch.stack(
        [
            mf_head.step_sample(cond_a[:, t, :], st_mf, x0_bd=x0_a[:, t, :], speaker_id=spk)
            for t in range(24)
        ],
        dim=1,
    )

    assert torch.max(torch.abs(l1_a - s_l1)).item() < 1e-5
    assert torch.max(torch.abs(cfm_a - s_cfm)).item() < 1e-5
    assert torch.max(torch.abs(mf_a - s_mf)).item() < 1e-5


def test_cfm_and_meanflow_training_losses_converge() -> None:
    torch.manual_seed(404)
    cfg = CausalFlowConfig(target_dim=16, cond_dim=32, hidden_dim=64, dilations=(1, 2))
    cfm = FrameCausalOTCFMHead(cfg)
    mf = OneStepMeanFlowHead(cfg)

    cond = torch.randn(8, 12, 32)
    target = torch.tanh(cond[:, :, :16] * 1.5)

    opt_c = torch.optim.AdamW(cfm.parameters(), lr=3e-3)
    cfm.train()
    first_c = 0.0
    last_c = 0.0
    for step in range(40):
        loss = cfm.compute_loss(target, cond)
        if step == 0:
            first_c = loss.item()
        last_c = loss.item()
        opt_c.zero_grad()
        torch.autograd.backward(loss)
        opt_c.step()
    assert last_c < first_c * 0.65

    cfm.eval()
    mf.load_from_cfm_teacher(cfm)
    mf.train()
    opt_m = torch.optim.AdamW(mf.parameters(), lr=2e-3)
    for _ in range(20):
        m_loss = mf.compute_meanflow_loss(target, cond, teacher=cfm, teacher_cfg_scale=1.2)
        opt_m.zero_grad()
        torch.autograd.backward(m_loss)
        opt_m.step()
    mf.eval()
    pred_1step = mf.sample_batch(cond, noise_scale=0.0)
    assert torch.mean((pred_1step - target) ** 2).item() < 0.35


def test_streaming_runtime_dual_space_latency_and_speaker_switch() -> None:
    paths = StoragePaths.resolve().ensure_dirs()
    vocos_cfg = paths.models_dir / "vocos_mel_24khz" / "config.yaml"
    vocos_bin = paths.models_dir / "vocos_mel_24khz" / "pytorch_model.bin"
    mimi_cfg = paths.models_dir / "kyutai_mimi" / "config.json"
    if not (vocos_cfg.exists() and vocos_bin.exists() and mimi_cfg.exists()):
        pytest.skip("Optional Vocos or Mimi local weights not downloaded.")

    fe_cfg = CausalFrontendConfig(
        in_features=64, num_days=2, d_model=128, n_heads=4, n_layers=3, cond_dim=96, dropout=0.0
    )
    fe = CausalMultimodalFrontend(fe_cfg).eval()

    # Space A Runtime (1-Step MeanFlow -> Streaming Vocos, target < 45 ms E2E!)
    space_a = VocosMelSpace(paths=paths, device="cpu")
    mf_a = OneStepMeanFlowHead(
        CausalFlowConfig(target_dim=100, cond_dim=96, hidden_dim=128, num_speakers=2)
    ).eval()
    rt_a = StreamingNeuroFlowRuntime(
        frontend=fe,
        space_type=AcousticSpaceType.SPACE_A_VOCOS_MEL,
        mode=GenerativeMode.MEANFLOW_1STEP,
        meanflow_head=mf_a,
        vocos_space=space_a,
        device="cpu",
    )
    dummy_neu = np.zeros((40, 64), dtype=np.float32)
    wav_spk0, _, rep_a = rt_a.stream_sequence(dummy_neu, day_idx=0, speaker_idx=0)
    wav_spk1, _, _ = rt_a.stream_sequence(dummy_neu, day_idx=0, speaker_idx=1)

    assert len(wav_spk0) > 15000
    assert len(wav_spk0) == len(wav_spk1)
    assert rep_a.estimated_end_to_end_p50_ms < 45.0, (
        f"Space A 1-Step MeanFlow E2E latency {rep_a.estimated_end_to_end_p50_ms:.2f} ms >= 45 ms"
    )

    # Space B Runtime (2-Step CFM -> Streaming Kyutai Mimi)
    rng = np.random.default_rng(0)
    proj = OrthogonalSubspaceCodecScaler.fit(
        rng.standard_normal((120, 512)).astype(np.float32), proj_dim=64
    )
    space_b = MimiCodecLatentSpace(paths=paths, device="cpu", projector=proj)
    cfm_b = FrameCausalOTCFMHead(
        CausalFlowConfig(target_dim=64, cond_dim=96, hidden_dim=128, num_speakers=2)
    ).eval()
    rt_b = StreamingNeuroFlowRuntime(
        frontend=fe,
        space_type=AcousticSpaceType.SPACE_B_MIMI_LATENT,
        mode=GenerativeMode.CFM_2STEP,
        cfm_head=cfm_b,
        mimi_space=space_b,
        device="cpu",
    )
    wav_b, _, rep_b = rt_b.stream_sequence(dummy_neu, day_idx=1, speaker_idx=0)
    assert len(wav_b) == (40 // 4) * 1920
    assert rep_b.total_compute_p50_ms < 60.0
