"""Milestone F4/F5 tests: Pluggable ReadInAdapters (Phase 2 & Phase 3) and SAPPI Dual-Clock."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from neuroflow.config import StoragePaths
from neuroflow.flow import CausalFlowConfig, OneStepMeanFlowHead
from neuroflow.frontend import (
    CausalFrontendConfig,
    CausalMultimodalFrontend,
    PerceiverCoordReadIn,
)
from neuroflow.runtime import DualClockSAPPIRuntime, GenerativeMode, SAPPIClockMode
from neuroflow.sappi import (
    B2T_SIL_ID,
    PHONEME_STR_TO_B2T_ID,
    SAPPI_DIM,
    FrameSyncSAPPIStream,
    StreamingLexiconSnapper,
    WordCommitSAPPIStream,
    augment_dysarthric_sappi_and_mel,
    sentence_to_b2t_phoneme_ids,
)
from neuroflow.vocoder import AcousticSpaceType, VocosMelSpace


def test_session_expansion_rapid_calibration_freeze_and_perceiver_slot() -> None:
    # 1. Phase 2 SessionAffineReadIn dynamic expansion & rapid calibration freeze
    cfg = CausalFrontendConfig(
        in_features=128, num_days=4, d_model=128, n_heads=4, n_layers=2, cond_dim=96, dropout=0.0
    )
    fe = CausalMultimodalFrontend(cfg)
    s_start, s_end = fe.add_new_sessions(num_new=3, init_from_recent=2)
    assert (s_start, s_end) == (4, 7)
    assert fe.day_weights.shape == (7, 128, 128)

    trainable = fe.freeze_for_rapid_calibration()
    assert len(trainable) == 2
    assert all(p.requires_grad for p in fe.read_in.parameters())
    assert not any(p.requires_grad for p in fe.blocks.parameters())

    # 2. Phase 3 PerceiverCoordReadIn heterogeneous channel + 3D MNI coordinate plug-and-play
    perceiver_in = PerceiverCoordReadIn(
        out_features=128, num_latents=16, latent_dim=64, n_heads=4, dropout=0.0
    )
    fe_p3 = CausalMultimodalFrontend(cfg, read_in=perceiver_in).eval()

    # Subject A: 96-ch array; Subject B: 42-ch sEEG with 3D MNI coordinates — SAME backbone!
    x_96 = torch.randn(1, 20, 96)
    coords_96 = torch.randn(96, 3) * 0.5
    x_42 = torch.randn(1, 20, 42)
    coords_42 = torch.randn(42, 3) * 0.5
    d0 = torch.zeros(1, dtype=torch.long)

    with torch.no_grad():
        out_96 = fe_p3.forward_batch(x_96, d0, channel_coords_nc=coords_96, modality_id=0)
        out_42 = fe_p3.forward_batch(x_42, d0, channel_coords_nc=coords_42, modality_id=2)
        assert out_96.cond_50hz.shape == (1, 20, 96)
        assert out_42.cond_50hz.shape == (1, 20, 96)

        # Verify batch == step equivalence (< 1e-5) & zero future leakage on PerceiverCoordReadIn
        x_42_pert = x_42.clone()
        x_42_pert[:, 12:, :] += 10.0
        out_42_pert = fe_p3.forward_batch(x_42_pert, d0, channel_coords_nc=coords_42, modality_id=2)
        assert (
            torch.max(torch.abs(out_42.cond_50hz[:, :12] - out_42_pert.cond_50hz[:, :12])).item()
            == 0.0
        )

        st = fe_p3.init_state(batch_size=1)
        step_conds = [
            fe_p3.step(x_42[:, t], d0, st, channel_coords_nc=coords_42, modality_id=2).cond_50hz
            for t in range(20)
        ]
        stacked = torch.stack(step_conds, dim=1)
        assert torch.max(torch.abs(stacked - out_42.cond_50hz)).item() < 1e-5


def test_sappi_s1_equivalence_and_s2_lexicon_runtime() -> None:
    # 1. Mode S1 FrameSyncSAPPIStream batch == step equivalence & zero future leakage
    bridge = FrameSyncSAPPIStream()
    phn_12_a = torch.randn(2, 8, 41)
    pro_50_a = torch.randn(2, 32, 3)
    phn_12_b = phn_12_a.clone()
    pro_50_b = pro_50_a.clone()
    phn_12_b[:, 4:, :] += 8.0
    pro_50_b[:, 16:, :] -= 5.0

    sap50_a, sap12_a = bridge.forward_batch(phn_12_a, pro_50_a)
    sap50_b, sap12_b = bridge.forward_batch(phn_12_b, pro_50_b)
    assert sap50_a.shape == (2, 32, SAPPI_DIM)
    assert sap12_a.shape == (2, 8, SAPPI_DIM)
    assert torch.max(torch.abs(sap50_a[:, :16] - sap50_b[:, :16])).item() == 0.0
    assert torch.max(torch.abs(sap12_a[:, :4] - sap12_b[:, :4])).item() == 0.0

    st = bridge.init_state(batch_size=2)
    s50_steps: list[torch.Tensor] = []
    s12_steps: list[torch.Tensor] = []
    for t in range(32):
        # At frame t, frontend phn_logits equals patch (t + 1) // 4 - 1
        m_idx = (t + 1) // 4 - 1
        p_in = phn_12_a[:, m_idx] if m_idx >= 0 else torch.zeros(2, 41)
        s50_t, s12_t = bridge.step(p_in, pro_50_a[:, t], st)
        s50_steps.append(s50_t)
        if s12_t is not None:
            s12_steps.append(s12_t)

    assert torch.max(torch.abs(torch.stack(s50_steps, dim=1) - sap50_a)).item() < 1e-6
    assert torch.max(torch.abs(torch.stack(s12_steps, dim=1) - sap12_a)).item() < 1e-6

    # 2. CMUdict B2T IDs + StreamingLexiconSnapper + Mode S2 DualClockSAPPIRuntime
    parsed = sentence_to_b2t_phoneme_ids("I like to take care.")
    assert parsed is not None
    full_ids, w_entries = parsed
    assert len(w_entries) == 5 and full_ids[-1] == B2T_SIL_ID

    snapper = StreamingLexiconSnapper.fit_from_train_sentences(
        ["I like to take care of it", "he does the yard"], max_extra_cmudict_words=500
    )
    # Construct noisy logits near "take" = [T, EY, K] with slight corruption on EY
    t_id = PHONEME_STR_TO_B2T_ID["T"]
    ih_id = PHONEME_STR_TO_B2T_ID["IH"]
    k_id = PHONEME_STR_TO_B2T_ID["K"]
    lp_seg = np.full((4, 41), -6.0, dtype=np.float32)
    lp_seg[0, t_id] = -0.1
    lp_seg[1, ih_id] = -0.4
    lp_seg[1, PHONEME_STR_TO_B2T_ID["EY"]] = -0.6
    lp_seg[2, 0] = -0.1
    lp_seg[3, k_id] = -0.1
    w_hat, p_hat = snapper.snap_word_segment(lp_seg, [t_id, ih_id, k_id], prev_word="to")
    assert w_hat == "take"
    assert p_hat == (t_id, PHONEME_STR_TO_B2T_ID["EY"], k_id)

    # Test WordCommitSAPPIStream directly (pure unit test, no external weights required)
    s2 = WordCommitSAPPIStream(lexicon=snapper, use_lexicon=True)
    emitted = []
    for m_step, pid in enumerate([t_id, PHONEME_STR_TO_B2T_ID["EY"], k_id, B2T_SIL_ID]):
        for sub in range(4):
            lg = np.full((41,), -5.0, dtype=np.float32)
            lg[pid] = 4.0
            pro = np.array([0.2, 1.0, 2.0], dtype=np.float32)
            _ = (m_step, sub)
            ch = s2.step_50hz(lg, pro)
            if ch is not None:
                emitted.append(ch)
    assert len(emitted) == 1
    assert emitted[0].word_text == "take"
    assert emitted[0].sappi_50hz.shape[1] == SAPPI_DIM

    # Verify end-to-end DualClockSAPPIRuntime (S1) with Phase 3 Perceiver & VocosMelSpace!
    paths = StoragePaths.resolve().ensure_dirs()
    vocos_cfg = paths.models_dir / "vocos_mel_24khz" / "config.yaml"
    vocos_bin = paths.models_dir / "vocos_mel_24khz" / "pytorch_model.bin"
    if not (vocos_cfg.exists() and vocos_bin.exists()):
        pytest.skip("Optional Vocos local weights not downloaded.")

    fe_cfg = CausalFrontendConfig(
        in_features=64, num_days=1, d_model=64, n_heads=4, n_layers=2, cond_dim=64, dropout=0.0
    )
    fe_p3 = CausalMultimodalFrontend(
        fe_cfg, read_in=PerceiverCoordReadIn(out_features=64, num_latents=8, latent_dim=32)
    ).eval()
    mf_head = OneStepMeanFlowHead(
        CausalFlowConfig(target_dim=100, cond_dim=SAPPI_DIM, hidden_dim=96, num_speakers=8)
    ).eval()
    sp_a = VocosMelSpace(paths=paths, device="cpu")

    rt_s1 = DualClockSAPPIRuntime(
        frontend=fe_p3,
        clock_mode=SAPPIClockMode.MODE_S1_FRAME_SYNC,
        space_type=AcousticSpaceType.SPACE_A_VOCOS_MEL,
        gen_mode=GenerativeMode.MEANFLOW_1STEP,
        meanflow_head=mf_head,
        vocos_space=sp_a,
    )
    neu_dummy = np.random.default_rng(0).standard_normal((24, 30)).astype(np.float32)
    wav_s1, rep_s1 = rt_s1.stream_sequence(neu_dummy, speaker_idx=3)
    assert wav_s1.shape[0] == 24 * 480
    assert rep_s1.estimated_e2e_p50_ms < 45.0


def test_dysarthric_stop_decay_and_s2_persistent_streaming() -> None:
    rng = np.random.default_rng(123)
    k_id = PHONEME_STR_TO_B2T_ID["K"]
    iy_id = PHONEME_STR_TO_B2T_ID["IY"]
    # 6 frames of stop /K/ + 6 frames of vowel /IY/
    phns = np.array([k_id] * 6 + [iy_id] * 6, dtype=np.int64)
    f0 = np.full((12,), 0.25, dtype=np.float32)
    en = np.full((12,), 1.0, dtype=np.float32)
    vad = np.ones((12,), dtype=np.float32)
    mel = np.ones((12, 100), dtype=np.float32) * 2.0
    sil_mel = np.full((100,), -3.0, dtype=np.float32)

    sap_aug, mel_aug, vad_aug = augment_dysarthric_sappi_and_mel(
        phns, f0, en, vad, mel, sil_mel, rng
    )
    assert sap_aug.shape[1] == SAPPI_DIM
    assert sap_aug.shape[0] % 4 == 0
    # Stop /K/ frames beyond dwell >= 4 must decay cleanly to silence
    k_mask = np.argmax(sap_aug[:, :41], axis=-1) == k_id
    k_indices = np.flatnonzero(k_mask)
    assert len(k_indices) >= 6
    assert float(vad_aug[k_indices[5]]) <= 0.10
    assert np.allclose(mel_aug[k_indices[5]], sil_mel)
    # Vowel /IY/ frames remain voiced even when stretched
    iy_mask = np.argmax(sap_aug[:, :41], axis=-1) == iy_id
    assert np.all(vad_aug[iy_mask] > 0.9)
