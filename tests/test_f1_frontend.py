"""Milestone F1 tests: Causal Transformer Ring KV-Cache equivalence, zero leakage, and SSL."""

from __future__ import annotations

import os
import time

import torch

from neuroflow.frontend import (
    CausalFrontendConfig,
    CausalMultimodalFrontend,
    sample_span_mask,
)


def test_frontend_batch_vs_ring_kv_cache_exact_equivalence() -> None:
    torch.manual_seed(101)
    cfg = CausalFrontendConfig(
        in_features=64,
        num_days=4,
        d_model=128,
        n_heads=4,
        n_layers=4,
        window_size=16,  # Force multiple ring-buffer wraparounds over T = 48 frames
        cond_dim=96,
        dropout=0.0,
    )
    model = CausalMultimodalFrontend(cfg).eval()

    x = torch.randn(2, 48, 64)
    days = torch.tensor([1, 3], dtype=torch.long)

    with torch.no_grad():
        batch_out = model.forward_batch(x, days)

    state = model.init_state(batch_size=2)
    phn_steps: list[torch.Tensor] = []
    pro_steps: list[torch.Tensor] = []
    c50_steps: list[torch.Tensor] = []
    c12_steps: list[torch.Tensor] = []

    step_latencies_ms: list[float] = []
    for t in range(48):
        t0 = time.perf_counter()
        st_out = model.step(x[:, t, :], days, state)
        step_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        phn_steps.append(st_out.phn_logits)
        pro_steps.append(st_out.prosody_pred)
        c50_steps.append(st_out.cond_50hz)
        if st_out.cond_12_5hz is not None:
            c12_steps.append(st_out.cond_12_5hz)

    phn_cat = torch.stack(phn_steps, dim=1)
    pro_cat = torch.stack(pro_steps, dim=1)
    c50_cat = torch.stack(c50_steps, dim=1)
    c12_cat = torch.stack(c12_steps, dim=1)

    assert torch.max(torch.abs(batch_out.phn_logits_50hz - phn_cat)).item() < 1e-5
    assert torch.max(torch.abs(batch_out.prosody_pred_50hz - pro_cat)).item() < 1e-5
    assert torch.max(torch.abs(batch_out.cond_50hz - c50_cat)).item() < 1e-5
    assert torch.max(torch.abs(batch_out.cond_12_5hz - c12_cat)).item() < 1e-5
    ci_scale = 3.0 if os.environ.get("CI") == "true" else 1.0
    assert float(sorted(step_latencies_ms)[len(step_latencies_ms) // 2]) < 5.0 * ci_scale


def test_frontend_strict_zero_future_leakage_and_ssl_grad() -> None:
    torch.manual_seed(202)
    cfg = CausalFrontendConfig(
        in_features=48, num_days=2, d_model=96, n_heads=4, n_layers=3, window_size=20, dropout=0.0
    )
    model = CausalMultimodalFrontend(cfg).eval()

    x_a = torch.randn(2, 32, 48)
    x_b = x_a.clone()
    # Corrupt future frames t = 16 .. 31 heavily
    x_b[:, 16:, :] += 100.0
    days = torch.tensor([0, 1], dtype=torch.long)

    with torch.no_grad():
        out_a = model.forward_batch(x_a, days)
        out_b = model.forward_batch(x_b, days)

    assert (
        torch.max(torch.abs(out_a.cond_50hz[:, :16, :] - out_b.cond_50hz[:, :16, :])).item() == 0.0
    )
    assert (
        torch.max(torch.abs(out_a.cond_12_5hz[:, :4, :] - out_b.cond_12_5hz[:, :4, :])).item()
        == 0.0
    )

    # Verify Masked Neural SSL backward pass updates backbone & SSL predictor cleanly
    model.train()
    out_tr = model.forward_batch(x_a, days)
    mask = sample_span_mask(2, 32 // 4, mask_prob=0.35, span_len=2)
    ssl_loss = model.compute_masked_ssl_loss(x_a, days, out_tr.hidden_12_5hz, mask)
    assert ssl_loss.item() > 0.0
    torch.autograd.backward(ssl_loss)
    assert model.ssl_mask_embed.grad is not None
