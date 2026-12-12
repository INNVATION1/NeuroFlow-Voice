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
import onnx
import torch
from torch import nn

from neuroflow.sappi import B2T_SIL_ID
from neuroflow.sappi.lexicon_p2g import PHONEME_STR_TO_B2T_ID
from neuroflow.ubm_ieeg import (
    CausalDistilledIEEGStudent,
    CausalStudentConfig,
    DistillationLossWeights,
    IEEGDatasetSuite,
    IEEGSpeechTrial,
    StatefulONNXCausalIEEGStudent,
    StudentBatchOutput,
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
from neuroflow.ubm_ieeg.causal_distill_student import _build_transition_mask_50hz
from neuroflow.ubm_ieeg.datasets_ieeg import _build_frame_phonemes_from_span, _save_suite_cache
from neuroflow.ubm_ieeg.mel_forced_align import (
    align_trial_mel_phonemes_viterbi,
    quantize_student_onnx_int8,
    refine_train_suite_with_mel_viterbi,
)
from neuroflow.v5_plan_a.intelligibility_loss import MelPhonemeIntelligibilityHead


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


def test_time_decoupled_block_marginal_kd_preserves_consonant_spike() -> None:
    """Verify `block_marginal` 500ms KD preserves sharp 1-frame C->V spikes vs `frame` smearing."""
    t_50 = 25
    n_cls = 41
    c_id = int(PHONEME_STR_TO_B2T_ID["B"])
    v_id = int(PHONEME_STR_TO_B2T_ID["AA"])
    t_spike = 6

    # Flat 500 ms (25-frame) Universal Brain patch teacher containing both /b/ and /aa/ mass
    teacher_phn = torch.full((1, t_50, n_cls), -3.0, dtype=torch.float32)
    teacher_phn[:, :, c_id] = 4.2
    teacher_phn[:, :, v_id] = 8.4

    # Constant 500 ms UBM teacher latent u, while student exhibits zero-mean 20 ms modulation
    u_vec = torch.zeros((1, 1, 32), dtype=torch.float32)
    u_vec[0, 0, 0] = 1.0
    v_orth = torch.zeros((1, 1, 32), dtype=torch.float32)
    v_orth[0, 0, 1] = 1.0
    teacher_lat = u_vec.expand(1, t_50, 32).clone()
    phase = torch.linspace(0.0, 2.0 * float(np.pi) * (24.0 / 25.0), t_50).view(1, t_50, 1)
    student_lat_mod = u_vec + 0.85 * torch.sin(phase) * v_orth

    # Student with a crisp 1-frame (20 ms) consonant burst at `t_spike` and vowel elsewhere
    z_spike_base = torch.full((1, t_50, n_cls), -3.0, dtype=torch.float32)
    z_spike_base[:, :, v_id] = 9.0
    z_spike_base[:, t_spike, :] = -3.0
    z_spike_base[:, t_spike, c_id] = 11.2

    z_s_blk = z_spike_base.clone().requires_grad_(True)
    z_s_frm = z_spike_base.clone().requires_grad_(True)

    def _wrap_out(phn_50: torch.Tensor) -> StudentBatchOutput:
        return StudentBatchOutput(
            phn_logits_12_5hz=torch.zeros((1, t_50 // 4, n_cls)),
            phn_logits_50hz=phn_50,
            prosody_pred_50hz=torch.zeros((1, t_50, 3)),
            cond_50hz=torch.zeros((1, t_50, 32)),
            teacher_proj_50hz=student_lat_mod,
        )

    lens = torch.tensor([t_50], dtype=torch.long)
    # 1. Pure block-marginal (`kd_frame_anchor=0.0`) + shift invariance of normalized `z_s_lme_b`
    w_blk_pure = DistillationLossWeights(
        ctc_weight=0.0,
        frame_ce_weight=0.0,
        prosody_weight=0.0,
        kd_kl_weight=1.0,
        kd_temperature=2.0,
        feat_cos_weight=1.0,
        kd_mode="block_marginal",
        kd_block_frames=25,
        kd_lme_mix=0.35,
        kd_frame_anchor=0.0,
    )
    w_frm = DistillationLossWeights(
        ctc_weight=0.0,
        frame_ce_weight=0.0,
        prosody_weight=0.0,
        kd_kl_weight=1.0,
        kd_temperature=2.0,
        feat_cos_weight=1.0,
        kd_mode="frame",
    )

    loss_blk, m_blk = compute_causal_distillation_loss(
        _wrap_out(z_s_blk),
        lens_50hz=lens,
        teacher_phn_logits_50hz=teacher_phn,
        teacher_latent_50hz=teacher_lat,
        weights=w_blk_pure,
    )
    # Arbitrary per-frame constant shifts must leave normalized LME block KL invariant (`< 1e-5`)
    per_frame_shift = torch.linspace(-60.0, 90.0, t_50).view(1, t_50, 1)
    _, m_blk_shifted = compute_causal_distillation_loss(
        _wrap_out(z_spike_base + per_frame_shift),
        lens_50hz=lens,
        teacher_phn_logits_50hz=teacher_phn,
        teacher_latent_50hz=teacher_lat,
        weights=w_blk_pure,
    )
    assert abs(m_blk["loss_kd_kl"] - m_blk_shifted["loss_kd_kl"]) < 1.0e-5

    loss_frm, m_frm = compute_causal_distillation_loss(
        _wrap_out(z_s_frm),
        lens_50hz=lens,
        teacher_phn_logits_50hz=teacher_phn,
        teacher_latent_50hz=teacher_lat,
        weights=w_frm,
    )
    torch.autograd.backward(loss_blk)
    torch.autograd.backward(loss_frm)

    assert m_blk["loss_kd_kl"] < 0.25
    assert m_blk["loss_kd_kl"] < 0.35 * m_frm["loss_kd_kl"]
    assert m_blk["loss_feat_cos"] < 1.0e-5
    assert m_frm["loss_feat_cos"] > 0.10
    assert z_s_frm.grad is not None
    assert float(z_s_frm.grad[0, t_spike, c_id].item()) > 0.05

    # 2. Localized proto-spike at `t_spike`: normalized LME focuses gradient onto `t_spike`
    z_proto = torch.full((1, t_50, n_cls), -3.0, dtype=torch.float32)
    z_proto[:, :, v_id] = 8.0
    z_proto[:, t_spike, c_id] = 3.5
    z_proto.requires_grad_(True)
    frame_phn_spike = torch.full((1, t_50), v_id, dtype=torch.long)
    frame_phn_spike[:, t_spike] = c_id
    loss_proto, _ = compute_causal_distillation_loss(
        _wrap_out(z_proto),
        lens_50hz=lens,
        frame_phn_50hz=frame_phn_spike,
        teacher_phn_logits_50hz=teacher_phn,
        weights=DistillationLossWeights(
            ctc_weight=0.0,
            frame_ce_weight=0.0,
            prosody_weight=0.0,
            kd_kl_weight=1.0,
            feat_cos_weight=0.0,
            kd_mode="block_marginal",
            kd_block_frames=25,
            kd_lme_mix=0.35,
            kd_frame_anchor=0.65,
            kd_transition_radius=3,
        ),
    )
    torch.autograd.backward(loss_proto)
    assert z_proto.grad is not None
    spike_grad = float(z_proto.grad[0, t_spike, c_id].item())
    # Verify non-vanishing negative loss gradient boosting the consonant spike at `t_spike`
    assert spike_grad < -1.0e-3

    # 3. Default Hybrid Transition-Decoupled KD (`kd_frame_anchor=0.65`, `boundary_ce_boost=2.2`):
    #    - Short consonant run (`4..6`, len=3 <= 7) + ±3 boundary frames shielded from frame KD;
    #    - Steady-state interior vowel frames (`11..24`) anchored by `kd_frame_anchor=0.65`;
    #    - `boundary_ce_boost=2.2` delivers exact 2.2x frame-CE priority on transitions vs steady.
    y_cv = torch.full((1, t_50), v_id, dtype=torch.long)
    y_cv[:, 0:4] = B2T_SIL_ID
    y_cv[:, 4:7] = c_id  # 3-frame (60 ms) consonant burst
    valid_all = torch.ones((1, t_50), dtype=torch.bool)
    trans_mask = _build_transition_mask_50hz(y_cv, valid_all, radius=3, short_run_max_frames=7)
    # Boundaries at t=4 (±3 -> 1..7) and t=7 (±3 -> 4..10) + short run 4..6 => exact [1..10]
    assert bool(trans_mask[0, 1:11].all().item())
    assert not bool(trans_mask[0, 0].item())
    assert not bool(trans_mask[0, 11:].any().item())

    # Steady-state frame anchor: perturbing teacher at transition t=5 changes steady KD by 0.0,
    # whereas perturbing teacher at steady interior vowel t=20 increases steady KD strictly > 0.
    z_cv = torch.full((1, t_50, n_cls), -3.0, dtype=torch.float32)
    z_cv[:, 0:4, B2T_SIL_ID] = 8.0
    z_cv[:, 4:7, c_id] = 8.0
    z_cv[:, 7:, v_id] = 8.0
    t_cv = z_cv.clone()
    w_steady_only = DistillationLossWeights(
        ctc_weight=0.0,
        frame_ce_weight=0.0,
        prosody_weight=0.0,
        kd_kl_weight=1.0,
        feat_cos_weight=0.0,
        kd_mode="block_marginal",
        kd_frame_anchor=1.0,
        kd_transition_radius=3,
    )
    t_cv_blur_cons = t_cv.clone()
    t_cv_blur_cons[:, 4:7, c_id] = -3.0
    t_cv_blur_cons[:, 4:7, v_id] = 8.0  # Smeared teacher predicts Vowel during Consonant burst
    _, m_cons_blur = compute_causal_distillation_loss(
        _wrap_out(z_cv),
        lens_50hz=lens,
        frame_phn_50hz=y_cv,
        teacher_phn_logits_50hz=t_cv_blur_cons,
        weights=w_steady_only,
    )
    assert m_cons_blur["loss_kd_kl"] < 1.0e-6

    t_cv_pert_steady = t_cv.clone()
    t_cv_pert_steady[:, 20, v_id] = -3.0
    t_cv_pert_steady[:, 20, c_id] = 8.0
    _, m_steady_pert = compute_causal_distillation_loss(
        _wrap_out(z_cv),
        lens_50hz=lens,
        frame_phn_50hz=y_cv,
        teacher_phn_logits_50hz=t_cv_pert_steady,
        weights=w_steady_only,
    )
    assert m_steady_pert["loss_kd_kl"] > 0.5

    # Boundary CE boost: exact 2.2x gradient ratio on transition t=5 vs steady vowel t=20
    z_zero_bm = torch.zeros((1, t_50, n_cls), dtype=torch.float32, requires_grad=True)
    loss_ce_bm, _ = compute_causal_distillation_loss(
        _wrap_out(z_zero_bm),
        lens_50hz=lens,
        frame_phn_50hz=y_cv,
        weights=DistillationLossWeights(
            ctc_weight=0.0,
            frame_ce_weight=1.0,
            prosody_weight=0.0,
            kd_kl_weight=0.0,
            feat_cos_weight=0.0,
            kd_mode="block_marginal",
            kd_transition_radius=3,
            boundary_ce_boost=2.2,
        ),
    )
    torch.autograd.backward(loss_ce_bm)
    assert z_zero_bm.grad is not None
    ratio_bm = float(
        z_zero_bm.grad[0, 5, c_id].abs().item() / z_zero_bm.grad[0, 20, v_id].abs().item()
    )
    assert abs(ratio_bm - 2.2) < 1.0e-4

    # Under v1 `kd_mode="frame"`, frame CE remains exact 1.0x uniform across all frames
    z_zero_fr = torch.zeros((1, t_50, n_cls), dtype=torch.float32, requires_grad=True)
    loss_ce_fr, _ = compute_causal_distillation_loss(
        _wrap_out(z_zero_fr),
        lens_50hz=lens,
        frame_phn_50hz=y_cv,
        weights=DistillationLossWeights(
            ctc_weight=0.0,
            frame_ce_weight=1.0,
            prosody_weight=0.0,
            kd_kl_weight=0.0,
            feat_cos_weight=0.0,
            kd_mode="frame",
            boundary_ce_boost=2.2,
        ),
    )
    torch.autograd.backward(loss_ce_fr)
    assert z_zero_fr.grad is not None
    ratio_fr = float(
        z_zero_fr.grad[0, 5, c_id].abs().item() / z_zero_fr.grad[0, 20, v_id].abs().item()
    )
    assert abs(ratio_fr - 1.0) < 1.0e-5


def test_mel_aux_head_training_causality_and_zero_overhead_onnx_export(tmp_path: Path) -> None:
    """Verify `use_mel_aux_head=True` trains cleanly, has 0.0 leak, and adds 0 ONNX overhead."""
    torch.manual_seed(2027)
    base_kw = dict(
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
    cfg_mel = CausalStudentConfig(**base_kw, use_mel_aux_head=True, mel_dim=100)  # type: ignore[arg-type]
    cfg_plain = CausalStudentConfig(**base_kw, use_mel_aux_head=False, mel_dim=100)  # type: ignore[arg-type]
    student = CausalDistilledIEEGStudent(cfg_mel)
    student_plain = CausalDistilledIEEGStudent(cfg_plain).eval()
    assert student.mel_aux_head is not None
    assert student_plain.mel_aux_head is None

    n_ch = 24
    coords_np = np.zeros((n_ch, 4), dtype=np.float32)
    coords_np[:, 0] = np.linspace(-0.7, 0.7, n_ch, dtype=np.float32)
    coords_np[:, 3] = np.arange(n_ch, dtype=np.float32) % 3
    coords_t = torch.from_numpy(coords_np)

    judge = MelPhonemeIntelligibilityHead(mel_dim=100, hidden_dim=48, dilations=(1, 2)).eval()
    judge_ref = {k: v.detach().clone() for k, v in judge.state_dict().items()}

    opt = torch.optim.AdamW(student.parameters(), lr=1.5e-3, eps=1e-4)
    x_tr = torch.randn(2, 32, n_ch)
    mel_tgt = torch.randn(2, 32, 100)
    mel_valid = torch.tensor([True, False], dtype=torch.bool)
    frame_phn = torch.full((2, 32), B2T_SIL_ID, dtype=torch.long)
    frame_phn[:, 8:14] = int(PHONEME_STR_TO_B2T_ID["P"])
    frame_phn[:, 14:26] = int(PHONEME_STR_TO_B2T_ID["AA"])
    lens = torch.tensor([32, 28], dtype=torch.long)
    w_m1 = DistillationLossWeights(
        ctc_weight=0.0,
        frame_ce_weight=0.5,
        prosody_weight=0.0,
        kd_kl_weight=0.0,
        feat_cos_weight=0.0,
        mel_aux_weight=0.40,
        mel_flux_weight=0.30,
        mel_perceptual_weight=0.20,
    )

    # Corrupting masked trial 1 (`mel_valid[1] == False`) must have 0.0 effect on loss
    student.eval()
    with torch.no_grad():
        out_chk = student.forward_batch(x_tr, channel_coords_nc=coords_t, modality_id=1)
        assert out_chk.mel_pred_50hz is not None and out_chk.mel_pred_50hz.shape == (2, 32, 100)
        l_a, _ = compute_causal_distillation_loss(
            out_chk,
            lens_50hz=lens,
            frame_phn_50hz=frame_phn,
            mel_tgt_50hz=mel_tgt,
            mel_valid_trials=mel_valid,
            frozen_mel_phn_head=judge,
            weights=w_m1,
        )
        mel_corrupt = mel_tgt.clone()
        mel_corrupt[1] += 999.0
        l_b, _ = compute_causal_distillation_loss(
            out_chk,
            lens_50hz=lens,
            frame_phn_50hz=frame_phn,
            mel_tgt_50hz=mel_corrupt,
            mel_valid_trials=mel_valid,
            frozen_mel_phn_head=judge,
            weights=w_m1,
        )
    assert float((l_a - l_b).abs().item()) == 0.0

    # Train 3 steps and confirm frozen judge receives zero parameter updates or parameter grads
    student.train()
    last_m: dict[str, float] = {}
    for _ in range(3):
        out_tr = student.forward_batch(x_tr, channel_coords_nc=coords_t, modality_id=1)
        loss, last_m = compute_causal_distillation_loss(
            out_tr,
            lens_50hz=lens,
            frame_phn_50hz=frame_phn,
            mel_tgt_50hz=mel_tgt,
            mel_valid_trials=mel_valid,
            frozen_mel_phn_head=judge,
            weights=w_m1,
        )
        opt.zero_grad(set_to_none=True)
        torch.autograd.backward(loss)
        assert any(
            p.grad is not None and float(p.grad.abs().max().item()) > 0.0
            for p in student.mel_aux_head.parameters()
        )
        assert all(not p.requires_grad and p.grad is None for p in judge.parameters())
        opt.step()

    assert "loss_mel_aux" in last_m
    assert "loss_mel_flux" in last_m
    assert "loss_mel_perceptual" in last_m
    for k, v_orig in judge_ref.items():
        assert float((judge.state_dict()[k] - v_orig).abs().max().item()) == 0.0

    # Zero Future Leakage (`+50.0` shock after frame 16 -> exact `0.0` diff on frames `0..15`)
    student.eval()
    x_clean = torch.randn(1, 32, n_ch)
    x_shock = x_clean.clone()
    x_shock[:, 16:, :] += 50.0
    with torch.no_grad():
        b_clean = student.forward_batch(x_clean, channel_coords_nc=coords_t, modality_id=1)
        b_shock = student.forward_batch(x_shock, channel_coords_nc=coords_t, modality_id=1)
    assert b_clean.mel_pred_50hz is not None and b_shock.mel_pred_50hz is not None
    assert (
        float((b_clean.phn_logits_50hz[:, :16] - b_shock.phn_logits_50hz[:, :16]).abs().max())
        == 0.0
    )
    assert float((b_clean.cond_50hz[:, :16] - b_shock.cond_50hz[:, :16]).abs().max()) == 0.0
    assert (
        float((b_clean.mel_pred_50hz[:, :16] - b_shock.mel_pred_50hz[:, :16]).abs().max()) == 0.0
    )

    # Export ONNX and assert `mel_aux_head` & `teacher_proj` are 100% excluded + `< 1e-5` parity
    student_plain.load_state_dict(student.state_dict(), strict=False)
    onnx_mel = StatefulONNXCausalIEEGStudent(
        student,
        channel_coords_nc=coords_np,
        export_dir=tmp_path / "onnx_with_mel",
        modality_id=1,
    )
    onnx_plain = StatefulONNXCausalIEEGStudent(
        student_plain,
        channel_coords_nc=coords_np,
        export_dir=tmp_path / "onnx_plain",
        modality_id=1,
    )
    proto_mel = onnx.load(str(onnx_mel.onnx_path))
    proto_plain = onnx.load(str(onnx_plain.onnx_path))
    all_names = [i.name for i in proto_mel.graph.initializer] + [
        n.name for n in proto_mel.graph.node
    ]
    assert not any("mel_aux_head" in nm or "teacher_proj" in nm for nm in all_names)
    assert len(proto_mel.graph.initializer) == len(proto_plain.graph.initializer)
    assert len(proto_mel.graph.node) == len(proto_plain.graph.node)
    assert onnx_mel.onnx_path.stat().st_size == onnx_plain.onnx_path.stat().st_size

    pt_state = student.init_state(batch_size=1, device="cpu")
    step_p50: list[np.ndarray] = []
    onnx_p50: list[np.ndarray] = []
    with torch.no_grad():
        for t in range(32):
            s_out, pt_state = student.forward_step(
                x_clean[:, t, :], pt_state, channel_coords_nc=coords_t, modality_id=1
            )
            step_p50.append(s_out.phn_logits_50hz[0].numpy())
            o_p50, _, _, _ = onnx_mel.step_20ms(x_clean[0, t].numpy())
            onnx_p50.append(o_p50)

    batch_p50 = b_clean.phn_logits_50hz[0].numpy()
    assert float(np.max(np.abs(batch_p50 - np.stack(step_p50, axis=0)))) < 1.0e-5
    assert float(np.max(np.abs(batch_p50 - np.stack(onnx_p50, axis=0)))) < 1.0e-5


class _SyntheticAcousticMelJudge(nn.Module):
    """Deterministic 41-phoneme acoustic recognizer mapping Mel bands directly to phoneme logits."""

    def __init__(self, bin_to_phn: dict[int, int], num_phonemes: int = 41) -> None:
        super().__init__()
        self.proj = nn.Linear(100, num_phonemes, bias=True)
        with torch.no_grad():
            self.proj.weight.zero_()
            self.proj.bias.fill_(-4.0)
            for mel_bin, pid in bin_to_phn.items():
                self.proj.weight[pid, mel_bin] = 10.0

    def forward(self, mel_btd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.proj(mel_btd)
        return logits, logits


def test_mel_viterbi_forced_alignment_and_train_only_suite_refinement() -> None:
    """Verify exact C->V Mel Viterbi boundary recovery and strict train-only suite refinement."""
    id_p = int(PHONEME_STR_TO_B2T_ID["P"])
    id_aa = int(PHONEME_STR_TO_B2T_ID["AA"])
    id_t = int(PHONEME_STR_TO_B2T_ID["T"])
    judge = _SyntheticAcousticMelJudge(
        {0: B2T_SIL_ID, 1: id_p, 2: id_aa, 3: id_t}
    ).eval()

    t_50 = 50
    phn_ctc = np.asarray([id_p, id_aa, id_t], dtype=np.int64)
    gt_frames = np.full((t_50,), B2T_SIL_ID, dtype=np.int64)
    gt_frames[10:13] = id_p  # crisp 60 ms /p/ burst
    gt_frames[13:37] = id_aa  # dysarthric 480 ms /aa/ vowel
    gt_frames[37:42] = id_t  # 100 ms /t/ closure

    mel_50 = np.zeros((t_50, 100), dtype=np.float32)
    mel_50[:10, 0] = 1.5
    mel_50[10:13, 1] = 1.5
    mel_50[13:37, 2] = 1.5
    mel_50[37:42, 3] = 1.5
    mel_50[42:, 0] = 1.5

    pro_50 = np.zeros((t_50, 3), dtype=np.float32)
    pro_50[8:44, 2] = 1.0  # VAD span slightly wider than speech (tests optional lead/trail SIL)

    aligned = align_trial_mel_phonemes_viterbi(mel_50, phn_ctc, pro_50, judge)
    assert np.array_equal(aligned, gt_frames)

    # Also test safe fallback to [0, T) when VAD has < 4 active frames
    pro_empty_vad = np.zeros((t_50, 3), dtype=np.float32)
    aligned_fallback = align_trial_mel_phonemes_viterbi(mel_50, phn_ctc, pro_empty_vad, judge)
    assert np.array_equal(aligned_fallback, gt_frames)

    # Build suite with uniform smeared initial frame labels across train/val/test/drift
    rng = np.random.default_rng(77)
    n_raw, n_causal = 8, 24
    uniform_wrong = _build_frame_phonemes_from_span(phn_ctc, t_50, 8, 44)
    assert not np.array_equal(uniform_wrong, gt_frames)

    def _mk(tid: str, split: str, with_mel: bool) -> IEEGSpeechTrial:
        return IEEGSpeechTrial(
            trial_id=tid,
            dataset="Angrick2025Real",
            subject_id="sub01",
            session_id="s1",
            split=split,
            text="pat",
            phoneme_ids_ctc=phn_ctc.copy(),
            frame_phn_50hz=uniform_wrong.copy(),
            ieeg_500hz_f16=rng.standard_normal((n_raw, 500)).astype(np.float16),
            causal_50hz_f16=rng.standard_normal((t_50, n_causal)).astype(np.float16),
            prosody_50hz=pro_50.copy(),
            mel_norm_50hz_f16=mel_50.astype(np.float16) if with_mel else None,
        )

    suite = IEEGDatasetSuite(
        suite_name="align_test",
        dataset="Angrick2025Real",
        subject_id="sub01",
        n_raw_channels=n_raw,
        n_causal_channels=n_causal,
        ubm_channel_positions=np.zeros((n_raw, 3), dtype=np.float32),
        student_coords_n4=np.zeros((n_causal, 4), dtype=np.float32),
        channel_valid_mask=np.ones((n_raw,), dtype=np.bool_),
        train_trials=(_mk("tr_mel", "train", True), _mk("tr_nomel", "train", False)),
        val_trials=(_mk("va_mel", "val", True),),
        test_trials=(_mk("te_mel", "test", True),),
        drift_calib_trials=(_mk("dc_mel", "drift_calib", True),),
        drift_eval_trials=(_mk("de_mel", "drift_eval", True),),
        lexicon_words=("pat",),
    )

    val_snap = suite.val_trials[0].frame_phn_50hz.copy()
    test_snap = suite.test_trials[0].frame_phn_50hz.copy()
    dc_snap = suite.drift_calib_trials[0].frame_phn_50hz.copy()
    de_snap = suite.drift_eval_trials[0].frame_phn_50hz.copy()

    refined = refine_train_suite_with_mel_viterbi(suite, judge)
    assert np.array_equal(refined.train_trials[0].frame_phn_50hz, gt_frames)
    assert np.array_equal(refined.train_trials[1].frame_phn_50hz, uniform_wrong)

    # Strict Zero-Leakage Guarantee: val/test/drift trials are 100% bitwise identical!
    assert refined.val_trials is suite.val_trials
    assert refined.test_trials is suite.test_trials
    assert refined.drift_calib_trials is suite.drift_calib_trials
    assert refined.drift_eval_trials is suite.drift_eval_trials
    assert np.array_equal(refined.val_trials[0].frame_phn_50hz, val_snap)
    assert np.array_equal(refined.test_trials[0].frame_phn_50hz, test_snap)
    assert np.array_equal(refined.drift_calib_trials[0].frame_phn_50hz, dc_snap)
    assert np.array_equal(refined.drift_eval_trials[0].frame_phn_50hz, de_snap)


def test_quantize_student_onnx_int8_execution_and_compression(tmp_path: Path) -> None:
    """Verify dynamic Q8 ONNX quantization compresses size and runs clean stateful 20 ms steps."""
    torch.manual_seed(314)
    cfg = CausalStudentConfig(
        readin_out_features=128,
        num_latents=32,
        latent_dim=32,
        readin_heads=4,
        d_model=128,
        n_heads=4,
        n_layers=3,
        conv_kernel=5,
        patch_size=8,
        window_size=12,
        cond_dim=128,
        teacher_dim=128,
        dropout=0.0,
    )
    student = CausalDistilledIEEGStudent(cfg).eval()
    n_ch = 32
    coords_np = np.zeros((n_ch, 4), dtype=np.float32)
    coords_np[:, 1] = np.linspace(-0.6, 0.6, n_ch, dtype=np.float32)
    coords_np[:, 3] = np.arange(n_ch, dtype=np.float32) % 3

    fp32_runner = StatefulONNXCausalIEEGStudent(
        student,
        channel_coords_nc=coords_np,
        export_dir=tmp_path / "fp32",
        modality_id=1,
    )
    q8_path = tmp_path / "q8" / "causal_ieeg_student_32ch_q8.onnx"
    stats = quantize_student_onnx_int8(fp32_runner.onnx_path, q8_path)

    assert q8_path.exists()
    assert 0.0 < stats["q8_mb"] < stats["fp32_mb"]
    assert stats["compression_ratio"] > 2.0

    q8_runner = StatefulONNXCausalIEEGStudent(q8_path)
    fp32_runner.reset()
    q8_runner.reset()

    rng = np.random.default_rng(2028)
    fp32_logits: list[np.ndarray] = []
    q8_logits: list[np.ndarray] = []
    patch_steps: list[int] = []
    for t in range(16):
        x_frame = rng.standard_normal((n_ch,)).astype(np.float32)
        p50_f, pro_f, cond_f, p12_f = fp32_runner.step_20ms(x_frame)
        p50_q, pro_q, cond_q, p12_q = q8_runner.step_20ms(x_frame)
        assert p50_q.shape == p50_f.shape == (41,)
        assert pro_q.shape == pro_f.shape == (3,)
        assert cond_q.shape == cond_f.shape == (128,)
        assert np.all(np.isfinite(p50_q)) and np.all(np.isfinite(cond_q))
        if p12_q is not None:
            assert p12_f is not None and p12_q.shape == (41,)
            patch_steps.append(t)
        fp32_logits.append(p50_f)
        q8_logits.append(p50_q)

    assert patch_steps == [3, 7, 11, 15]
    f_flat = np.concatenate(fp32_logits)
    q_flat = np.concatenate(q8_logits)
    cos_sim = float(
        np.dot(f_flat, q_flat) / (np.linalg.norm(f_flat) * np.linalg.norm(q_flat) + 1.0e-9)
    )
    assert cos_sim > 0.98
