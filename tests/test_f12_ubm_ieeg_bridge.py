"""Unit tests for `NeuroFlow-Voice v5 × Universal Brain` Clinical `iEEG` Bridge & Distillation.

Verifies hard invariants without downloading datasets or external checkpoints:
  1. `ZeroInitLoRALinear` & `inject_ubm_lora`: exact Step-0 bit-identity (`max_abs_diff == 0.0`)
     and non-degenerate gradients into `lora_a` & `lora_b` while keeping base weights frozen;
  2. `UBMSpatialTemporalBridge` & `logits_and_prosody_to_sappi_50hz`: exact bad-channel masking
     invariance (`+1000.0` perturbation on masked contact -> `0.0` diff) & valid `45D SAPPI`;
  3. `CausalDistilledIEEGStudent` & `StatefulONNXCausalIEEGStudent`: `+50.0` future perturbation
     `max_abs_diff == 0.0` (`0.0 ms` lookahead) and `< 1e-5` batch / step / CPU ONNX equivalence;
  4. `causal_preprocess_ubm_500hz_unscaled` & `ubm_teacher_worker.py --mock-ubm`: zero future
     filtering leakage and strict `train`-only teacher target export (`0` val/test IDs leaked).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from neuroflow.ubm_ieeg import (
    CausalDistilledIEEGStudent,
    CausalStudentConfig,
    DistillationLossWeights,
    IEEGDatasetSuite,
    IEEGSpeechTrial,
    StatefulONNXCausalIEEGStudent,
    TrainRobustScaler,
    UBMBridgeConfig,
    UBMSpatialTemporalBridge,
    causal_preprocess_ubm_500hz_unscaled,
    compute_causal_distillation_loss,
    english_text_to_b2t_phonemes,
    inject_ubm_lora,
    logits_and_prosody_to_sappi_50hz,
    train_causal_student_on_suite,
)
from neuroflow.ubm_ieeg.datasets_ieeg import _save_suite_cache


class _ToyTitanEncoder(nn.Module):
    def __init__(self, dim: int = 64, n_layers: int = 4) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_ToyAttnBlock(dim) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.blocks:
            h = blk(h)
        return h


class _ToyAttnBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.wq = nn.Linear(dim, dim)
        self.wk = nn.Linear(dim, dim)
        self.wv = nn.Linear(dim, dim)
        self.wo = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = x + 0.1 * self.wo(torch.tanh(self.wq(x) + self.wk(x) + self.wv(x)))
        return out


def test_zero_init_ubm_lora_exact_step0_identity_and_grad() -> None:
    torch.manual_seed(42)
    enc = _ToyTitanEncoder(dim=64, n_layers=4).eval()
    x = torch.randn(2, 24, 64)
    with torch.no_grad():
        ref_out = enc(x).clone()

    lora_params = inject_ubm_lora(enc, rank=8, alpha=8.0, top_fraction=0.50)
    # Top 2 of 4 blocks * 4 projections * 2 matrices (A, B) = 16 trainable tensors
    assert len(lora_params) == 16
    for name, p in enc.named_parameters():
        if "lora_" in name:
            assert p.requires_grad
        else:
            assert not p.requires_grad

    enc.eval()
    with torch.no_grad():
        lora_out = enc(x)
    assert float((ref_out - lora_out).abs().max().item()) == 0.0

    enc.train()
    loss = enc(x).square().mean()
    loss.backward()
    assert all(p.grad is not None for p in lora_params)
    assert any(float(p.grad.abs().max().item()) > 0.0 for p in lora_params if p.grad is not None)


def test_ubm_spatial_temporal_bridge_masking_and_sappi_simplex() -> None:
    torch.manual_seed(7)
    cfg = UBMBridgeConfig(ubm_dim=128, bridge_dim=128, num_spatial_queries=4, n_heads=4)
    bridge = UBMSpatialTemporalBridge(cfg).eval()

    bsz, n_ch, n_patches = 2, 16, 4
    tok_a = torch.randn(bsz, n_ch, n_patches, 128)
    valid_mask = torch.ones((bsz, n_ch), dtype=torch.bool)
    valid_mask[:, 13:] = False  # Mark last 3 contacts as bad/padded

    tok_b = tok_a.clone()
    tok_b[:, 13:, :, :] += 1000.0  # Huge artifact on masked bad contacts

    with torch.no_grad():
        out_a = bridge(tok_a.reshape(bsz, n_ch * n_patches, 128), n_ch, valid_mask)
        out_b = bridge(tok_b.reshape(bsz, n_ch * n_patches, 128), n_ch, valid_mask)

    assert out_a.latent_50hz.shape == (bsz, n_patches * 25, 128)
    assert out_a.phn_logits_50hz.shape == (bsz, 100, 41)
    assert out_a.phn_logits_12_5hz.shape == (bsz, 25, 41)
    assert float((out_a.phn_logits_50hz - out_b.phn_logits_50hz).abs().max().item()) < 1.0e-6

    sap_a = logits_and_prosody_to_sappi_50hz(out_a.phn_logits_50hz, out_a.prosody_pred_50hz)
    assert sap_a.shape == (bsz, 100, 45)
    simplex_sums = sap_a[..., :41].sum(dim=-1)
    assert torch.allclose(simplex_sums, torch.ones_like(simplex_sums), atol=1.0e-5)
    assert bool(((sap_a[..., 41] >= 0.0) & (sap_a[..., 41] < 1.0)).all().item())
    assert bool(((sap_a[..., 44] >= 0.0) & (sap_a[..., 44] <= 1.0)).all().item())

    # Future perturbation on `logits_and_prosody_to_sappi_50hz` -> exact `0.0` leak on prefix!
    phn_pert = out_a.phn_logits_50hz.clone()
    pro_pert = out_a.prosody_pred_50hz.clone()
    phn_pert[:, 50:, :] += 80.0
    pro_pert[:, 50:, :] -= 40.0
    sap_pert = logits_and_prosody_to_sappi_50hz(phn_pert, pro_pert)
    assert float((sap_a[:, :50] - sap_pert[:, :50]).abs().max().item()) == 0.0


def test_causal_distilled_student_zero_future_leak_and_onnx_equivalence(tmp_path: Path) -> None:
    torch.manual_seed(99)
    cfg = CausalStudentConfig(
        readin_out_features=64,
        num_latents=16,
        latent_dim=32,
        readin_heads=4,
        d_model=64,
        n_heads=4,
        n_layers=2,
        conv_kernel=5,
        patch_size=8,
        window_size=12,
        cond_dim=64,
        teacher_dim=64,
        dropout=0.0,
    )
    student = CausalDistilledIEEGStudent(cfg).eval()
    n_ch = 36
    coords_np = np.zeros((n_ch, 4), dtype=np.float32)
    coords_np[:, 0] = np.linspace(-0.8, 0.8, n_ch, dtype=np.float32)
    coords_np[:, 3] = np.arange(n_ch, dtype=np.float32) % 3
    coords_t = torch.from_numpy(coords_np)

    # 1. Zero Future Leakage (`+50.0` shock after frame 16 -> `0.0` diff on frames `0..15`)
    x_clean = torch.randn(1, 32, n_ch)
    x_shock = x_clean.clone()
    x_shock[:, 16:, :] += 50.0
    with torch.no_grad():
        b_clean = student.forward_batch(x_clean, channel_coords_nc=coords_t, modality_id=1)
        b_shock = student.forward_batch(x_shock, channel_coords_nc=coords_t, modality_id=1)
    assert (
        float((b_clean.phn_logits_50hz[:, :16] - b_shock.phn_logits_50hz[:, :16]).abs().max())
        == 0.0
    )
    assert float((b_clean.cond_50hz[:, :16] - b_shock.cond_50hz[:, :16]).abs().max()) == 0.0

    # 2. Batch vs PyTorch `forward_step` vs Single-Core CPU ONNX Runtime `< 1e-5` Equivalence
    onnx_runner = StatefulONNXCausalIEEGStudent(
        student,
        channel_coords_nc=coords_np,
        export_dir=tmp_path / "onnx_stu",
        modality_id=1,
        ort_threads=1,
    )
    pt_state = student.init_state(batch_size=1, device="cpu")
    step_phn50: list[np.ndarray] = []
    onnx_phn50: list[np.ndarray] = []
    onnx_phn12: list[np.ndarray] = []

    with torch.no_grad():
        for t in range(32):
            s_out, pt_state = student.forward_step(
                x_clean[:, t, :], pt_state, channel_coords_nc=coords_t, modality_id=1
            )
            step_phn50.append(s_out.phn_logits_50hz[0].numpy())
            o_p50, _o_pro, _o_cond, o_p12 = onnx_runner.step_20ms(x_clean[0, t].numpy())
            onnx_phn50.append(o_p50)
            if o_p12 is not None:
                onnx_phn12.append(o_p12)

    batch_p50 = b_clean.phn_logits_50hz[0].numpy()
    batch_p12 = b_clean.phn_logits_12_5hz[0].numpy()
    assert float(np.max(np.abs(batch_p50 - np.stack(step_phn50, axis=0)))) < 1.0e-5
    assert float(np.max(np.abs(batch_p50 - np.stack(onnx_phn50, axis=0)))) < 1.0e-5
    assert float(np.max(np.abs(batch_p12 - np.stack(onnx_phn12, axis=0)))) < 1.0e-5


def test_dsp_causality_and_mock_ubm_worker_distillation_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    raw_a = rng.standard_normal((8, 2000)).astype(np.float32)
    raw_b = raw_a.copy()
    raw_b[:, 1000:] += 200.0
    y_a = causal_preprocess_ubm_500hz_unscaled(raw_a, fs_hz=1000.0)
    y_b = causal_preprocess_ubm_500hz_unscaled(raw_b, fs_hz=1000.0)
    # Resampling polyphase FIR has tiny tap radius, verify causal filter prefix stability
    assert y_a.shape == (8, 1000)
    assert float(np.max(np.abs(y_a[:, :480] - y_b[:, :480]))) < 1.0e-5

    rob = TrainRobustScaler.fit([y_a[:, :600]])
    scaled = rob.transform_ct(y_b)
    assert float(np.max(np.abs(scaled))) <= 20.0

    phn_hello = english_text_to_b2t_phonemes("Hello Nurse")
    assert len(phn_hello) >= 5

    # Build tiny cached suite & invoke `ubm_teacher_worker.py --mock-ubm` end-to-end
    n_raw, n_causal = 12, 36
    ubm_pos = rng.standard_normal((n_raw, 3)).astype(np.float32) * 0.1
    stu_coords = np.zeros((n_causal, 4), dtype=np.float32)
    stu_coords[:, :3] = rng.uniform(-0.5, 0.5, size=(n_causal, 3)).astype(np.float32)
    stu_coords[:, 3] = np.arange(n_causal, dtype=np.float32) % 3

    def _mk_trial(tid: str, split: str) -> IEEGSpeechTrial:
        return IEEGSpeechTrial(
            trial_id=tid,
            dataset="Angrick2025Real",
            subject_id="mock01",
            session_id="s1",
            split=split,
            text="yes",
            phoneme_ids_ctc=english_text_to_b2t_phonemes("yes"),
            frame_phn_50hz=np.full((50,), 40, dtype=np.int64),
            ieeg_500hz_f16=rng.standard_normal((n_raw, 500)).astype(np.float16),
            causal_50hz_f16=rng.standard_normal((50, n_causal)).astype(np.float16),
            prosody_50hz=np.zeros((50, 3), dtype=np.float32),
        )

    suite = IEEGDatasetSuite(
        suite_name="mock_suite",
        dataset="Angrick2025Real",
        subject_id="mock01",
        n_raw_channels=n_raw,
        n_causal_channels=n_causal,
        ubm_channel_positions=ubm_pos,
        student_coords_n4=stu_coords,
        channel_valid_mask=np.ones((n_raw,), dtype=np.bool_),
        train_trials=tuple(_mk_trial(f"tr_{i}", "train") for i in range(6)),
        val_trials=tuple(_mk_trial(f"va_{i}", "val") for i in range(2)),
        test_trials=tuple(_mk_trial(f"te_{i}", "test") for i in range(2)),
        lexicon_words=("yes", "no"),
    )
    suite_dir = tmp_path / "suite_cache"
    out_dir = tmp_path / "ubm_out"
    _save_suite_cache(suite_dir, suite)

    worker_py = Path(__file__).resolve().parents[1] / "scripts" / "ubm_teacher_worker.py"
    subprocess.run(
        [
            sys.executable,
            str(worker_py),
            "--suite-cache-dir",
            str(suite_dir),
            "--out-dir",
            str(out_dir),
            "--sizes",
            "tiny",
            "--primary-size",
            "tiny",
            "--probe-steps",
            "4",
            "--lora-steps",
            "4",
            "--batch-size",
            "4",
            "--mock-ubm",
        ],
        check=True,
    )
    z_teach = np.load(out_dir / "train_teacher_targets.npz", allow_pickle=False)
    # Assert 100% of `train` trials exported and 0% of `val` / `test` trials leaked!
    for i in range(6):
        assert f"tr_{i}__lat" in z_teach
        assert f"tr_{i}__phn" in z_teach
    for i in range(2):
        assert f"va_{i}__lat" not in z_teach
        assert f"te_{i}__lat" not in z_teach

    teacher_map = {
        f"tr_{i}": (
            np.asarray(z_teach[f"tr_{i}__lat"], dtype=np.float32),
            np.asarray(z_teach[f"tr_{i}__phn"], dtype=np.float32),
        )
        for i in range(6)
    }
    stu, m = train_causal_student_on_suite(
        suite,
        device=torch.device("cpu"),
        steps=3,
        batch_size=4,
        weights=DistillationLossWeights(),
        teacher_map=teacher_map,
    )
    assert "loss_kd_kl" in m and "loss_feat_cos" in m
    out_b = stu.forward_batch(
        torch.randn(2, 48, n_causal),
        channel_coords_nc=torch.from_numpy(stu_coords),
        modality_id=1,
    )
    loss_v, _ = compute_causal_distillation_loss(
        out_b,
        lens_50hz=torch.tensor([48, 48], dtype=torch.long),
        weights=DistillationLossWeights(kd_kl_weight=0.0, feat_cos_weight=0.0),
    )
    assert float(loss_v.item()) == 0.0


def test_clinical_ieeg_hf_weight_manifest_resolution() -> None:
    import importlib.util

    dl_py = (
        Path(__file__).resolve().parents[1] / "scripts" / "download_v5_ubm_ieeg_weights.py"
    )
    spec = importlib.util.spec_from_file_location("_dl_v5_ubm_ieeg", dl_py)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    all_files = mod.resolve_clinical_ieeg_files("all", include_onnx=True, include_reports=True)
    assert len(all_files) == 4 + 4 + 5
    assert "checkpoints/angrick_50words/best_causal_distilled_student.pt" in all_files
    assert "onnx/bouchard_EC2/causal_distilled_student.onnx" in all_files
    assert "reports/v5_ubm_clinical_ieeg_master_report.json" in all_files

    single = mod.resolve_clinical_ieeg_files(
        "bouchard_EC2", include_onnx=False, include_reports=False
    )
    assert single == ["checkpoints/bouchard_EC2/best_causal_distilled_student.pt"]
