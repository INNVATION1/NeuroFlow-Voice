"""Zero-data unit tests for `NeuroFlow-Voice v5` (`Plan A`, Milestones A1–A5).

Verifies:
  1. `OneStepMeanFlowHead` native `2-Step` (`NFE = 2`, midpoint `0.55`): `0.0` future leakage,
     `< 1e-5` batch-vs-streaming equivalence, and `2-Step` anchor loss gradient health;
  2. `FrameSyncSAPPIStream` `20 ms` (`50 Hz`) refined update: per-frame responsiveness, `0.0`
     future leakage, `< 1e-6` batch-vs-step equivalence, and STE differentiable dwell gradients;
  3. `CausalSAPPIProsodyPredictor` cross-word stateful delay lines (`< 1e-5` chunk vs full
     sentence equivalence) and `build_differentiable_sappi_batch` gradient flow;
  4. `AcousticIntelligibilityLossBundle` (`MelPhonemeIntelligibilityHead` + `MultiResolutionSTFT`
     + `DifferentiableVocosDecoder`): exact frozen-judge invariant + finite gradients into Mel;
  5. `PriorAnchoredDenseMeanFlowV5`: step-0 & post-training `Mode S2` (`dense=None`) `< 1e-6`
     bit-identity with untouched studio prior, `0.0` future leakage, and `< 1e-5` fused `2-Step`
     static CPU ONNX equivalence (`StatefulONNXDenseMeanFlowV5`);
  6. Two-Anchor strictly causal `B2T25 + B2V25` firewall (`Anchor I <= 2024.02.15` vs `Anchor II
     <= 2025.01.10`, zero text overlap) and `SharedAnchorDualCorpusReadIn`;
  7. Stage 3A (`Mode S2` joint bridge) and Stage 3B (`Mode S1-Dense` middle-only joint bridge)
     exact parameter freeze/unfreeze invariants and finite loss optimization;
  8. Local Drive `.tar.gz` `LibriTTS-R` streaming extractor.
"""

from __future__ import annotations

import copy
import io
import tarfile
import wave
from pathlib import Path

import numpy as np
import torch
from torch import nn

from neuroflow.acoustic_prior.libritts_sappi import AlignedSpeechPriorUtterance
from neuroflow.dsp import TrainSplitScaler
from neuroflow.flow import CausalFlowConfig, FrameCausalOTCFMHead, OneStepMeanFlowHead
from neuroflow.longitudinal.sharded_b2t_store import LongitudinalB2TStore, LongitudinalTrial
from neuroflow.sappi import (
    B2T_SIL_ID,
    SAPPI_DIM,
    CausalSAPPIProsodyPredictor,
    DysarthricRefractoryPacer,
    FrameSyncSAPPIStream,
    ProsodyPredictorConfig,
)
from neuroflow.v4_b2v import (
    B2V25Trial,
    B2V25TriModalStore,
    LPCNetRVQTokenizer,
    TriModalB2VFrontend,
    TriModalFrontendConfig,
)
from neuroflow.v5_plan_a import (
    AcousticIntelligibilityLossBundle,
    DensePriorV5Config,
    DifferentiableVocosDecoder,
    IntelligibilityLossWeights,
    PriorAnchoredDenseMeanFlowV5,
    SharedAnchorDualCorpusReadIn,
    Stage3AConfig,
    Stage3BConfig,
    StatefulONNXDenseMeanFlowV5,
    align_b2t25_to_b2v25_channels,
    build_causal_joint_t15_pool,
    joint_finetune_s1_neural_bridge,
    joint_finetune_s2_acoustic_bridge,
    train_or_load_mel_phoneme_judge,
)


class _MockDifferentiableVocos(nn.Module):
    """Lightweight differentiable `93.75 Hz Mel -> 24 kHz PCM` stand-in matching `Vocos`."""

    def __init__(self, n_mels: int = 16) -> None:
        super().__init__()
        self.backbone = nn.Conv1d(n_mels, n_mels, kernel_size=1)
        self.head = nn.ConvTranspose1d(n_mels, 1, kernel_size=256, stride=256)

    @torch.inference_mode()
    def decode(self, mel_bcl: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.head(self.backbone(mel_bcl)).squeeze(1)
        return out


def test_one_step_meanflow_2step_causality_and_streaming_equivalence() -> None:
    torch.manual_seed(501)
    cfg = CausalFlowConfig(
        target_dim=16,
        cond_dim=SAPPI_DIM,
        hidden_dim=48,
        dilations=(1, 2, 4),
        num_speakers=4,
        speaker_emb_dim=16,
    )
    head = OneStepMeanFlowHead(cfg).eval()
    cond_a = torch.randn(2, 18, SAPPI_DIM)
    cond_b = cond_a.clone()
    cond_b[:, 10:, :] += 50.0
    x0_a = torch.randn(2, 18, 16) * 0.25
    x0_b = x0_a.clone()
    x0_b[:, 10:, :] += 50.0
    spk = torch.tensor([0, 2], dtype=torch.long)

    y_a = head.sample_batch(cond_a, x0_btd=x0_a, speaker_id=spk, n_steps=2, midpoint=0.55)
    y_b = head.sample_batch(cond_b, x0_btd=x0_b, speaker_id=spk, n_steps=2, midpoint=0.55)
    assert torch.max(torch.abs(y_a[:, :10] - y_b[:, :10])).item() == 0.0

    st = head.init_streaming_state(batch_size=2, device="cpu", n_steps=2)
    step_outs = [
        head.step_sample(
            cond_a[:, t], st, x0_bd=x0_a[:, t], speaker_id=spk, n_steps=2, midpoint=0.55
        )
        for t in range(18)
    ]
    y_stream = torch.stack(step_outs, dim=1)
    assert torch.max(torch.abs(y_a - y_stream)).item() < 1e-5

    # Verify `compute_meanflow_loss_and_pred` 2-step anchor gradients
    head.train()
    tgt = torch.randn(2, 18, 16)
    loss, pred = head.compute_meanflow_loss_and_pred(
        tgt, cond_a, speaker_id=spk, midpoint=0.55, two_step_anchor_weight=0.5
    )
    assert pred.shape == tgt.shape
    torch.autograd.backward(loss)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in head.parameters())


def test_frame_sync_sappi_50hz_refined_causality_ste_grad_and_step_equivalence() -> None:
    torch.manual_seed(502)
    bridge = FrameSyncSAPPIStream()
    phn_a = torch.randn(2, 20, 41, requires_grad=True)
    pro_a = torch.randn(2, 20, 3, requires_grad=True)

    # 1. Zero future lookahead under +50.0 perturbation at t >= 11
    phn_b = phn_a.detach().clone()
    pro_b = pro_a.detach().clone()
    phn_b[:, 11:, :] += 50.0
    pro_b[:, 11:, :] += 50.0

    sap_a, _ = bridge.forward_batch_50hz_refined(phn_a.detach(), pro_a.detach())
    sap_b, _ = bridge.forward_batch_50hz_refined(phn_b, pro_b)
    assert torch.max(torch.abs(sap_a[:, :11] - sap_b[:, :11])).item() == 0.0

    # Must update on frame 0 and frame 1 (NOT held flat for 4 frames like 12.5 Hz legacy!)
    assert torch.max(torch.abs(sap_a[:, 0, :41] - sap_a[:, 1, :41])).item() > 1e-3

    # 2. Exact batch vs single-step equivalence (`< 1e-6`)
    st = bridge.init_state(batch_size=2, device="cpu")
    step_list = []
    for t in range(20):
        s_t, _ = bridge.step_50hz_refined(phn_a.detach()[:, t], pro_a.detach()[:, t], st)
        step_list.append(s_t)
    sap_stream = torch.stack(step_list, dim=1)
    assert torch.max(torch.abs(sap_a - sap_stream)).item() < 1e-6

    # 3. Differentiable STE dwell: identical forward values + finite non-zero gradients
    sap_ste, _ = bridge.forward_batch_50hz_refined(phn_a, pro_a, differentiable_dwell=True)
    assert torch.max(torch.abs(sap_ste.detach() - sap_a)).item() < 1e-6
    torch.autograd.backward(sap_ste.square().sum())
    assert phn_a.grad is not None and torch.isfinite(phn_a.grad).all()
    assert float(phn_a.grad.abs().sum().item()) > 0.0
    assert pro_a.grad is not None and float(pro_a.grad.abs().sum().item()) > 0.0

    # 4. Strictly causal `DysarthricRefractoryPacer`: 0.0 future leakage & batch==step index match
    pacer = DysarthricRefractoryPacer(max_stop_frames=3, max_speech_frames=5, max_sil_frames=3)
    seq_phn = np.array([40] * 10 + [20] * 12 + [12] * 9 + [40] * 8, dtype=np.int64)
    keep_batch = pacer.filter_indices_causal(seq_phn)
    pacer.reset()
    keep_step: list[int] = []
    for t_i, pid in enumerate(seq_phn):
        sap_row = np.zeros((SAPPI_DIM,), dtype=np.float32)
        sap_row[int(pid)] = 1.0
        emit, _ = pacer.step(sap_row)
        if emit:
            keep_step.append(t_i)
    assert keep_batch == keep_step
    assert len(keep_batch) == 3 + 3 + 5 + 3  # SIL(3) + STOP /k/(3) + VOWEL(5) + SIL(3)


def test_stateful_prosody_predictor_exact_cross_word_equivalence_and_diff_sappi() -> None:
    torch.manual_seed(503)
    cfg = ProsodyPredictorConfig(dur_hidden=32, frame_hidden=40)
    pred = CausalSAPPIProsodyPredictor(cfg).eval()

    # 1. Exact token-level & frame-level multi-chunk streaming == full-sequence batch (`< 1e-5`)
    phn_k = torch.tensor([[12, 5, 19, 8, 22, 14, 3]], dtype=torch.long)
    pos_k = torch.randn(1, 7, 3)
    full_dur = pred.predict_log_durations(phn_k, pos_k)

    st = pred.init_streaming_state("cpu")
    d_c1 = pred.predict_log_durations_stateful(phn_k[:, :3], pos_k[:, :3], st)
    d_c2 = pred.predict_log_durations_stateful(phn_k[:, 3:], pos_k[:, 3:], st)
    assert torch.max(torch.abs(full_dur - torch.cat([d_c1, d_c2], dim=1))).item() < 1e-5

    frm_phn = torch.randint(1, 39, (1, 24))
    frm_aux = torch.randn(1, 24, 4)
    full_pro = pred.predict_frame_prosody_raw(frm_phn, frm_aux)
    p_c1 = pred.predict_frame_prosody_raw_stateful(frm_phn[:, :9], frm_aux[:, :9], st)
    p_c2 = pred.predict_frame_prosody_raw_stateful(frm_phn[:, 9:17], frm_aux[:, 9:17], st)
    p_c3 = pred.predict_frame_prosody_raw_stateful(frm_phn[:, 17:], frm_aux[:, 17:], st)
    assert torch.max(torch.abs(full_pro - torch.cat([p_c1, p_c2, p_c3], dim=1))).item() < 1e-5

    # 2. Cross-word stateful synthesis over consecutive words (`my`, `nurse`, `feel`, `good`)
    st_w = pred.init_streaming_state("cpu")
    s50_1, _ = pred.synthesize_word_sappi_stateful([23, 6], st_w, mean_f0=0.15, f0_slope=0.1)
    s50_2, _ = pred.synthesize_word_sappi_stateful([24, 13, 30], st_w, mean_f0=-0.1, is_final=True)
    assert s50_1.shape[1] == SAPPI_DIM and s50_2.shape[1] == SAPPI_DIM
    assert st_w.emitted_any and st_w.prev_word_last_phn == 30

    # 3. Differentiable batch SAPPI flows gradients into prosody predictor
    pred.train()
    sap_diff = pred.build_differentiable_sappi_batch(frm_phn, frm_aux)
    assert sap_diff.shape == (1, 24, SAPPI_DIM)
    torch.autograd.backward(sap_diff[..., 42:45].square().sum())
    assert any(
        p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
        for p in pred.frm_blocks.parameters()
    )


def test_acoustic_intelligibility_loss_bundle_gradients_and_judge_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(504)
    rng = np.random.default_rng(504)
    mel_seqs = [rng.standard_normal((40, 16)).astype(np.float32) for _ in range(8)]
    phn_seqs = [rng.integers(1, 39, size=(40,), dtype=np.int64) for _ in range(8)]
    ckpt = tmp_path / "judge.pt"

    judge = train_or_load_mel_phoneme_judge(
        mel_seqs, phn_seqs, ckpt_path=ckpt, device="cpu", steps=10, batch_size=4, bucket_len=32
    )
    judge_reloaded = train_or_load_mel_phoneme_judge(
        mel_seqs, phn_seqs, ckpt_path=ckpt, device="cpu", steps=10
    )
    assert all(not p.requires_grad for p in judge_reloaded.parameters())

    mock_voc = _MockDifferentiableVocos(n_mels=16)
    scaler = TrainSplitScaler(
        mean=np.zeros((16,), dtype=np.float32), std=np.ones((16,), dtype=np.float32)
    )
    diff_voc = DifferentiableVocosDecoder(mock_voc, mel_scaler=scaler)
    bundle = AcousticIntelligibilityLossBundle(
        weights=IntelligibilityLossWeights(
            mel_phn_ce=0.25, mel_phn_ctc=0.15, mr_stft=0.20, whisper_enc_feat=0.0
        ),
        mel_judge=judge,
        diff_vocos=diff_voc,
    )

    pred_mel = torch.randn(2, 24, 16, requires_grad=True)
    tgt_mel = torch.randn(2, 24, 16)
    frm_phn = torch.randint(1, 39, (2, 24))
    mask = torch.ones((2, 24), dtype=torch.bool)

    loss, m = bundle(pred_mel, tgt_mel, frame_phn_bt=frm_phn, mask_bt=mask, max_wave_frames=24)
    assert m["intel_total"] > 0.0 and m["intel_phn"] > 0.0 and m["intel_mr_stft"] > 0.0
    loss.backward()
    assert pred_mel.grad is not None and torch.isfinite(pred_mel.grad).all()
    assert float(pred_mel.grad.abs().sum().item()) > 0.0
    assert all(p.grad is None for p in judge.parameters())
    assert all(p.grad is None for p in diff_voc.parameters())


def test_gated_lora_meanflow_v5_mode_s2_bit_identity_and_2step_onnx_equivalence(
    tmp_path: Path,
) -> None:
    torch.manual_seed(505)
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

    v5_cfg = DensePriorV5Config(
        sappi_dim=SAPPI_DIM,
        dense_in_dim=32,
        adapter_dim=24,
        target_dim=16,
        hidden_dim=48,
        num_speakers=4,
        speaker_emb_dim=16,
        dilations=(1, 2),
        lora_rank=8,
        default_n_steps=2,
        midpoint=0.55,
    )
    v5_flow = PriorAnchoredDenseMeanFlowV5(
        v5_cfg, meanflow_head=prior_mf, cfm_teacher=prior_cfm
    ).eval()

    sappi = torch.randn(2, 16, SAPPI_DIM)
    dense_c = torch.randn(2, 16, 32) * 8.0
    x0 = torch.randn(2, 16, 16) * 0.2
    spk = torch.tensor([1, 3], dtype=torch.long)

    # 1. Step-0 exact bit-identity vs `prior_mf` (2-Step) even with large random `dense_c`!
    ref_s2_2step = prior_mf.sample_batch(sappi, x0_btd=x0, speaker_id=spk, n_steps=2, midpoint=0.55)
    v5_step0 = v5_flow.sample_batch(sappi, dense_cond_btd=dense_c, x0_btd=x0, speaker_id=spk)
    assert torch.max(torch.abs(ref_s2_2step - v5_step0)).item() < 1e-6

    # 2. Freeze studio prior & train ONLY dense pre-encoder + cols 45: + gated LoRA for 8 steps
    groups = v5_flow.freeze_studio_prior_and_get_dense_params(adapter_lr=3e-3, lora_lr=3e-3)
    opt = torch.optim.AdamW(groups)
    target = torch.tanh(sappi[:, :, :16] + dense_c[:, :, :16] * 0.25)
    v5_flow.train()
    for _ in range(8):
        loss_d, _ = v5_flow.compute_dense_meanflow_loss_and_pred(
            target, sappi, dense_c, speaker_id=spk, n_steps=2
        )
        opt.zero_grad(set_to_none=True)
        torch.autograd.backward(loss_d)
        opt.step()
    v5_flow.eval()

    # Confirm LoRA weights actually moved away from zero
    assert float(v5_flow.mf_lora.out_lora.lora_b.weight.abs().sum().item()) > 1e-4

    # 3. CRITICAL INVARIANT: Even AFTER Stage 3B dense/LoRA training, `Mode S2` (`dense=None`)
    #    stays bit-identical (`< 1e-6`) to untouched studio prior `ref_s2_2step`!
    v5_s2_after = v5_flow.sample_batch(sappi, dense_cond_btd=None, x0_btd=x0, speaker_id=spk)
    assert torch.max(torch.abs(ref_s2_2step - v5_s2_after)).item() < 1e-6

    # 4. Zero future leakage under +50.0 perturbation on `dense_c[:, 9:, :]`
    dense_pert = dense_c.clone()
    dense_pert[:, 9:, :] += 50.0
    y_clean = v5_flow.sample_batch(sappi, dense_cond_btd=dense_c, x0_btd=x0, speaker_id=spk)
    y_pert = v5_flow.sample_batch(sappi, dense_cond_btd=dense_pert, x0_btd=x0, speaker_id=spk)
    assert torch.max(torch.abs(y_clean[:, :9] - y_pert[:, :9])).item() == 0.0

    # 5. Exact `< 1e-5` equivalence across PyTorch Batch, PyTorch Streaming, & Fused 2-Step ONNX
    onnx_2s = StatefulONNXDenseMeanFlowV5(v5_flow, export_dir=tmp_path / "onnx_v5", n_steps=2)
    for use_dense in (True, False):
        st_pt = v5_flow.init_streaming_state(batch_size=1, device="cpu", n_steps=2)
        onnx_2s.reset()
        pt_frames: list[torch.Tensor] = []
        ort_frames: list[np.ndarray] = []
        spk0 = torch.tensor([1], dtype=torch.long)
        for t in range(16):
            d_pt = dense_c[:1, t] if use_dense else None
            d_np = dense_c[0, t].numpy() if use_dense else None
            pt_frames.append(
                v5_flow.step_sample(
                    sappi[:1, t], st_pt, dense_cond_bd=d_pt, x0_bd=x0[:1, t], speaker_id=spk0
                )
            )
            ort_frames.append(
                onnx_2s.step_sample(
                    sappi[0, t].numpy(), dense_1d=d_np, x0_1d=x0[0, t].numpy(), speaker_idx=1
                )
            )
        ref_b = y_clean[0] if use_dense else v5_s2_after[0]
        pt_cat = torch.cat(pt_frames, dim=0)
        ort_cat = torch.from_numpy(np.stack(ort_frames, axis=0))
        assert torch.max(torch.abs(ref_b - pt_cat)).item() < 1e-5
        assert torch.max(torch.abs(pt_cat - ort_cat)).item() < 1e-5


def test_two_anchor_causal_t15_firewall_and_shared_anchor_readin() -> None:
    def _mk_b2v(sess: str, text: str) -> B2V25Trial:
        return B2V25Trial(
            session_name=sess,
            session_layer=0,
            trial_idx=0,
            sentence_text=text,
            target_phn_ids=np.array([2, 5, 40], dtype=np.int64),
            neural_100hz_f16=np.zeros((32, 512), dtype=np.float16),
            lpc20_100hz_f16=np.zeros((32, 20), dtype=np.float16),
            lpc_rvq_50hz_u8=np.zeros((16, 4), dtype=np.uint8),
            frame_phn_50hz_u8=np.full((16,), B2T_SIL_ID, dtype=np.uint8),
            prosody_50hz_f16=np.zeros((16, 3), dtype=np.float16),
            mel100_50hz_f16=None,
        )

    def _mk_b2t(sess: str, text: str) -> LongitudinalTrial:
        return LongitudinalTrial(
            session_name=sess,
            day_idx=0,
            sentence_text=text,
            target_ids=np.array([2, 5, 40], dtype=np.int64),
            neural_f16=np.zeros((16, 512), dtype=np.float16),
            prosody_f16=None,
        )

    tok = LPCNetRVQTokenizer.fit_on_train(
        np.random.default_rng(1).standard_normal((128, 20)).astype(np.float32),
        num_codebooks=4,
        codebook_size=8,
        max_iters=5,
    )
    b2v_store = B2V25TriModalStore(
        session_names=("t15_day025", "t15_day193"),
        num_session_layers=2,
        neural_scalers={},
        rvq_tokenizer=tok,
        train_trials=[_mk_b2v("t15_day025", "Hello world today.")],
        val_trials=[_mk_b2v("t15_day193", "Closer please.")],
        test_trials=[_mk_b2v("t15_day193", "My nurse is not good.")],
        heldout_session_trials=[_mk_b2v("t15_day195", "You feel good.")],
    )
    b2t_store = LongitudinalB2TStore(
        core_session_names=(
            "t15.2023.08.13",
            "t15.2023.12.29",
            "t15.2024.02.25",
            "t15.2025.01.10",
        ),
        drift_session_names=("t15.2025.01.12",),
        core_scalers=(),
        core_train=[
            _mk_b2t("t15.2023.08.13", "Good morning friend."),
            _mk_b2t("t15.2023.12.29", "my nurse is not good!"),  # text overlap with B2V25 test!
            _mk_b2t("t15.2024.02.25", "After day one ninety five."),  # future vs Anchor I!
            _mk_b2t("t15.2025.01.10", "Before drift two thousand twenty five."),
        ],
        core_val=[],
        core_test=[],
        future_drift_packs=(),
    )

    # Anchor I: strictly `<= 2024.02.15` AND zero text overlap
    pool_a1 = build_causal_joint_t15_pool(b2v_store, b2t_store, anchor="prospective_day195")
    fw1 = pool_a1.firewall_report
    assert fw1.num_b2t_trials_kept == 1
    assert fw1.num_b2t_trials_dropped_date == 2
    assert fw1.num_b2t_trials_dropped_text_overlap == 1
    assert pool_a1.b2t_train_trials[0].session_name == "t15.2023.08.13"

    # Anchor II: strictly `<= 2025.01.10`, still enforces text deduplication!
    pool_a2 = build_causal_joint_t15_pool(b2v_store, b2t_store, anchor="prospective_2025_drift")
    fw2 = pool_a2.firewall_report
    assert fw2.num_b2t_trials_kept == 3
    assert fw2.num_b2t_trials_dropped_date == 0
    assert fw2.num_b2t_trials_dropped_text_overlap == 1

    # Channel alignment `[TC, SBP] -> [SBP, TC]`
    x_raw = np.concatenate([np.ones((4, 256)), np.full((4, 256), 2.0)], axis=-1).astype(np.float32)
    x_aligned = align_b2t25_to_b2v25_channels(x_raw)
    assert np.all(x_aligned[:, :256] == 2.0) and np.all(x_aligned[:, 256:] == 1.0)

    # SharedAnchorDualCorpusReadIn causality + batch-vs-step equivalence + anchor export
    torch.manual_seed(506)
    ri = SharedAnchorDualCorpusReadIn(
        in_features=32, num_sessions=5, rank=8, input_dropout=0.0
    ).eval()
    x_t = torch.randn(2, 10, 32)
    s_t = torch.tensor([0, 4], dtype=torch.long)
    y_batch = ri.forward_batch(x_t, s_t)
    y_steps = torch.cat([ri.forward_step(x_t[:, k], s_t) for k in range(10)], dim=1)
    assert torch.max(torch.abs(y_batch - y_steps)).item() < 1e-6
    w_anc, b_anc = ri.export_anchor_affine([0, 1, 2])
    assert w_anc.shape == (32, 32) and b_anc.shape == (1, 32)


def test_stage3a_and_stage3b_joint_finetuning_freeze_invariants_and_convergence() -> None:
    torch.manual_seed(507)
    rng = np.random.default_rng(507)

    # --- Stage 3A (`ProsodyPredictor <-> 2-Step MeanFlow`) ---
    utts = [
        AlignedSpeechPriorUtterance(
            utt_id=f"u{i}",
            speaker_idx=i % 2,
            text="hello",
            frame_phn_50hz=rng.integers(1, 39, size=(24,), dtype=np.int64),
            delta_f0_50hz=(rng.standard_normal(24) * 0.2).astype(np.float32),
            norm_energy_50hz=(rng.standard_normal(24) * 0.5).astype(np.float32),
            vad_50hz=np.ones((24,), dtype=np.float32),
            mel_norm_50hz=(rng.standard_normal((24, 16)) * 0.4).astype(np.float32),
            mimi_proj_12_5hz=None,
        )
        for i in range(6)
    ]
    pros = CausalSAPPIProsodyPredictor(ProsodyPredictorConfig(dur_hidden=24, frame_hidden=24))
    mf_cfg = CausalFlowConfig(
        target_dim=16,
        cond_dim=SAPPI_DIM,
        hidden_dim=32,
        dilations=(1, 2),
        num_speakers=2,
        speaker_emb_dim=8,
    )
    mf_head = OneStepMeanFlowHead(mf_cfg)
    spk_emb_before = mf_head.net.spk_emb.weight.detach().clone()
    pros_lin = pros.frm_head[1]
    assert isinstance(pros_lin, nn.Linear)
    pros_before = pros_lin.weight.detach().clone()
    mf_out_before = mf_head.net.out_proj.weight.detach().clone()

    tel_3a = joint_finetune_s2_acoustic_bridge(
        prosody_predictor=pros,
        meanflow_head=mf_head,
        train_utts=utts,
        spk_old_to_new={0: 0, 1: 1},
        device="cpu",
        cfg=Stage3AConfig(steps=4, batch_size=3, bucket_len=24, n_steps=2),
    )
    assert tel_3a["stage3a_final_total_loss"] > 0.0
    # Speaker embeddings strictly frozen; prosody & flow weights actively updated!
    assert torch.equal(spk_emb_before, mf_head.net.spk_emb.weight.detach())
    assert not torch.equal(pros_before, pros_lin.weight.detach())
    assert not torch.equal(mf_out_before, mf_head.net.out_proj.weight.detach())

    # --- Stage 3B (`Frontend Top 50Hz <-> Gated-LoRA DenseMeanFlow`) ---
    fe_cfg = TriModalFrontendConfig(
        in_features=512,
        num_sessions=2,
        d_model=32,
        n_heads=4,
        n_layers=2,
        local_conv_kernel=3,
        patch_size=6,
        window_size=6,
        phn_emb_dim=12,
        rvq_vocab_size=16,
        rvq_emb_dim=12,
        cond_dim=24,
        input_dropout=0.0,
        dropout=0.0,
    )
    ri = SharedAnchorDualCorpusReadIn(in_features=512, num_sessions=2, rank=8, input_dropout=0.0)
    fe = TriModalB2VFrontend(fe_cfg, read_in=ri)
    dense_v5 = PriorAnchoredDenseMeanFlowV5(
        DensePriorV5Config(
            sappi_dim=SAPPI_DIM,
            dense_in_dim=24,
            adapter_dim=16,
            target_dim=16,
            hidden_dim=32,
            num_speakers=2,
            speaker_emb_dim=8,
            dilations=(1, 2),
            lora_rank=4,
            default_n_steps=2,
        ),
        meanflow_head=copy.deepcopy(mf_head),
    )

    trials = [
        B2V25Trial(
            session_name="t15_day025",
            session_layer=0,
            trial_idx=i,
            sentence_text="hello world",
            target_phn_ids=np.array([17, 11, 22, 26], dtype=np.int64),
            neural_100hz_f16=(rng.standard_normal((32, 512)) * 0.5).astype(np.float16),
            lpc20_100hz_f16=(rng.standard_normal((32, 20)) * 0.2).astype(np.float16),
            lpc_rvq_50hz_u8=rng.integers(0, 16, size=(16, 4), dtype=np.uint8),
            frame_phn_50hz_u8=rng.integers(1, 39, size=(16,), dtype=np.uint8),
            prosody_50hz_f16=np.concatenate(
                [rng.standard_normal((16, 2)) * 0.2, np.ones((16, 1))], axis=-1
            ).astype(np.float16),
            mel100_50hz_f16=(rng.standard_normal((16, 100)) * 0.3).astype(np.float16),
        )
        for i in range(4)
    ]

    w_shared_before = ri.w_shared.detach().clone()
    blk0_qkv = fe.blocks[0].qkv
    assert isinstance(blk0_qkv, nn.Linear)
    blk0_before = blk0_qkv.weight.detach().clone()
    prior_cols_before = dense_v5.meanflow.net.cond_in_proj.weight[:, :SAPPI_DIM].detach().clone()
    prior_out_before = dense_v5.meanflow.net.out_proj.weight.detach().clone()
    fe_top_before = fe.phn_refine_50hz.weight.detach().clone()
    lora_before = dense_v5.mf_lora.out_lora.lora_b.weight.detach().clone()

    tel_3b = joint_finetune_s1_neural_bridge(
        fe=fe,
        dense_mf=dense_v5,
        train_trials=trials,
        sess_name_to_idx={"t15_day025": 0},
        speaker_anchor_idx=0,
        device="cpu",
        cfg=Stage3BConfig(steps=4, batch_size=2, max_bins_100hz=64, n_steps=2),
    )
    assert tel_3b["stage3b_final_total_loss"] > 0.0
    # Both ends strictly frozen!
    assert torch.equal(w_shared_before, ri.w_shared.detach())
    assert torch.equal(blk0_before, blk0_qkv.weight.detach())
    assert torch.equal(
        prior_cols_before, dense_v5.meanflow.net.cond_in_proj.weight[:, :SAPPI_DIM].detach()
    )
    assert torch.equal(prior_out_before, dense_v5.meanflow.net.out_proj.weight.detach())
    # Middle bridge actively updated!
    assert not torch.equal(fe_top_before, fe.phn_refine_50hz.weight.detach())
    assert not torch.equal(lora_before, dense_v5.mf_lora.out_lora.lora_b.weight.detach())


def test_local_libritts_archive_extractor(tmp_path: Path) -> None:
    import importlib.util

    script_p = Path(__file__).resolve().parents[1] / "scripts" / "download_libritts_r_subset.py"
    spec = importlib.util.spec_from_file_location("dl_lt", script_p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    arch_dir = tmp_path / "archives"
    arch_dir.mkdir(parents=True, exist_ok=True)
    tar_path = arch_dir / "dev_clean.tar.gz"

    # Write a valid 1.5s 24 kHz mono wav + CMUdict text into synthetic tar.gz
    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(np.zeros((36000,), dtype=np.int16).tobytes())
    wav_bytes = wav_buf.getvalue()
    txt_bytes = b"My nurse is not good today."

    with tarfile.open(tar_path, "w:gz") as tf:
        for rel, payload in (
            ("LibriTTS_R/dev-clean/100/200/100_200_0001.wav", wav_bytes),
            ("LibriTTS_R/dev-clean/100/200/100_200_0001.normalized.txt", txt_bytes),
        ):
            ti = tarfile.TarInfo(name=rel)
            ti.size = len(payload)
            tf.addfile(ti, io.BytesIO(payload))

    out_dir = tmp_path / "libritts_100h"
    summary = mod.extract_libritts_r_from_local_archives(arch_dir, out_dir, target_hours=1.0)
    assert summary["num_utterances"] == 1
    assert summary["num_speakers"] == 1
    assert (out_dir / "manifest.json").exists()
    assert (out_dir / "wavs" / "100_200_0001.wav").exists()
