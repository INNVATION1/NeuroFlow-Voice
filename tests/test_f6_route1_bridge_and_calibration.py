"""Route 1 unit tests: CausalSAPPIProsodyPredictor, Beam-LM Decoder, and LoRAResidualReadIn."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from neuroflow.config import StoragePaths
from neuroflow.flow import CausalFlowConfig, OneStepMeanFlowHead
from neuroflow.frontend import (
    CausalFrontendConfig,
    CausalMultimodalFrontend,
    SessionAffineReadIn,
)
from neuroflow.longitudinal import LoRAResidualSessionReadIn
from neuroflow.runtime import DualClockSAPPIRuntime, GenerativeMode, SAPPIClockMode
from neuroflow.sappi import (
    B2T_SIL_ID,
    PHONEME_STR_TO_B2T_ID,
    SAPPI_DIM,
    CausalSAPPIProsodyPredictor,
    CausalWordLM,
    ProsodyPredictorConfig,
    StreamingCTCPrefixBeamDecoder,
)
from neuroflow.vocoder import AcousticSpaceType, VocosMelSpace


def test_causal_prosody_predictor_zero_future_leakage_and_bounds() -> None:
    pred = CausalSAPPIProsodyPredictor(
        ProsodyPredictorConfig(dur_hidden=64, frame_hidden=64)
    ).eval()

    p_a = torch.randint(1, 39, (2, 12), dtype=torch.long)
    pos_a = torch.zeros((2, 12, 3), dtype=torch.float32)
    p_b = p_a.clone()
    pos_b = pos_a.clone()
    p_b[:, 6:] = (p_b[:, 6:] % 35) + 1
    pos_b[:, 6:, :] = 1.0

    with torch.no_grad():
        ld_a = pred.predict_log_durations(p_a, pos_a)
        ld_b = pred.predict_log_durations(p_b, pos_b)
        assert torch.max(torch.abs(ld_a[:, :6] - ld_b[:, :6])).item() == 0.0

        ph_a = torch.randint(1, 39, (2, 24), dtype=torch.long)
        aux_a = torch.randn(2, 24, 4) * 0.2
        ph_b = ph_a.clone()
        aux_b = aux_a.clone()
        ph_b[:, 12:] = B2T_SIL_ID
        aux_b[:, 12:] += 5.0
        pr_a = pred.predict_frame_prosody_raw(ph_a, aux_a)
        pr_b = pred.predict_frame_prosody_raw(ph_b, aux_b)
        assert torch.max(torch.abs(pr_a[:, :12] - pr_b[:, :12])).item() == 0.0

    t_id = PHONEME_STR_TO_B2T_ID["T"]
    ey_id = PHONEME_STR_TO_B2T_ID["EY"]
    k_id = PHONEME_STR_TO_B2T_ID["K"]
    sap_50, sap_12 = pred.synthesize_word_sappi(
        [t_id, ey_id, k_id], mean_f0=0.2, mean_en=0.8, prepend_lead_in=True, is_final=True
    )
    assert sap_50.shape[1] == SAPPI_DIM
    assert sap_12.shape[1] == SAPPI_DIM
    assert np.all((sap_50[:, 44] >= 0.0) & (sap_50[:, 44] <= 1.0))


def test_streaming_beam_lm_absorbs_dysarthric_midword_hesitation() -> None:
    words = ("<bos>", "<eos>", "not", "know", "at", "take", "to", "ache")
    prons = (
        (),
        (),
        (PHONEME_STR_TO_B2T_ID["N"], PHONEME_STR_TO_B2T_ID["AA"], PHONEME_STR_TO_B2T_ID["T"]),
        (PHONEME_STR_TO_B2T_ID["N"], PHONEME_STR_TO_B2T_ID["OW"]),
        (PHONEME_STR_TO_B2T_ID["AE"], PHONEME_STR_TO_B2T_ID["T"]),
        (PHONEME_STR_TO_B2T_ID["T"], PHONEME_STR_TO_B2T_ID["EY"], PHONEME_STR_TO_B2T_ID["K"]),
        (PHONEME_STR_TO_B2T_ID["T"], PHONEME_STR_TO_B2T_ID["UW"]),
        (PHONEME_STR_TO_B2T_ID["EY"], PHONEME_STR_TO_B2T_ID["K"]),
    )
    uni_lp = np.log(np.array([0.05, 0.15, 0.25, 0.05, 0.05, 0.25, 0.15, 0.05], dtype=np.float32))
    torch.manual_seed(0)
    lm = CausalWordLM(vocab_size=len(words), d_model=32, n_layers=2).eval()
    dec = StreamingCTCPrefixBeamDecoder(
        words=words,
        prons=prons,
        unigram_logp=uni_lp,
        lm=lm,
        beam_size=16,
        lm_weight=0.35,
        word_bonus=1.2,
        hesitation_sil_penalty=0.9,
        commit_lag_words=1,
    )

    # Inject a 1-patch mid-word SIL (40) hesitation right inside "not" AND inside "take"!
    seq = [
        PHONEME_STR_TO_B2T_ID["N"],
        PHONEME_STR_TO_B2T_ID["AA"],
        B2T_SIL_ID,  # mid-word hesitation inside "not"
        PHONEME_STR_TO_B2T_ID["T"],
        B2T_SIL_ID,
        B2T_SIL_ID,
        PHONEME_STR_TO_B2T_ID["T"],
        PHONEME_STR_TO_B2T_ID["EY"],
        B2T_SIL_ID,  # mid-word hesitation inside "take"
        PHONEME_STR_TO_B2T_ID["K"],
        B2T_SIL_ID,
    ]
    out_words: list[str] = []
    for pid in seq:
        lg = np.full((41,), -7.0, dtype=np.float32)
        lg[pid] = 4.5
        for w_s, _ in dec.step_patch_12_5hz(lg):
            out_words.append(w_s)
    for w_s, _ in dec.flush():
        out_words.append(w_s)

    assert out_words == ["not", "take"]


def test_lora_residual_step0_equivalence_and_s2_v3_runtime() -> None:
    cfg = CausalFrontendConfig(
        in_features=64, num_days=3, d_model=64, n_heads=4, n_layers=2, cond_dim=64, dropout=0.0
    )
    fe = CausalMultimodalFrontend(cfg).eval()
    assert isinstance(fe.read_in, SessionAffineReadIn)
    w_anc = fe.read_in.weights[-1].detach().clone()
    b_anc = fe.read_in.bias[-1].detach().clone()

    lora_in = LoRAResidualSessionReadIn(
        w_anchor=w_anc, b_anchor=b_anc, rank=8, bottleneck_dim=16, input_dropout=0.0
    ).eval()

    x = torch.randn(2, 16, 64)
    d_last = torch.full((2,), 2, dtype=torch.long)
    d_zero = torch.zeros((2,), dtype=torch.long)
    with torch.no_grad():
        ref_y = fe.read_in.forward_batch(x, d_last)
        lora_y = lora_in.forward_batch(x, d_zero)
        assert torch.max(torch.abs(ref_y - lora_y)).item() < 1e-6

        step_y = torch.cat([lora_in.forward_step(x[:, t], d_zero) for t in range(16)], dim=1)
        assert torch.max(torch.abs(step_y - lora_y)).item() < 1e-6

    fe.read_in = lora_in
    trainable = fe.freeze_for_rapid_calibration()
    assert len(trainable) > 0
    assert not any(p.requires_grad for p in fe.blocks.parameters())

    # Verify full DualClockSAPPIRuntime with prosody_predictor + beam_decoder
    paths = StoragePaths.resolve().ensure_dirs()
    vocos_cfg = paths.models_dir / "vocos_mel_24khz" / "config.yaml"
    vocos_bin = paths.models_dir / "vocos_mel_24khz" / "pytorch_model.bin"
    if not (vocos_cfg.exists() and vocos_bin.exists()):
        pytest.skip("Optional Vocos local weights not downloaded.")
    pros_pred = CausalSAPPIProsodyPredictor(
        ProsodyPredictorConfig(dur_hidden=48, frame_hidden=48)
    ).eval()
    words = ("<bos>", "<eos>", "take", "care")
    prons = (
        (),
        (),
        (PHONEME_STR_TO_B2T_ID["T"], PHONEME_STR_TO_B2T_ID["EY"], PHONEME_STR_TO_B2T_ID["K"]),
        (PHONEME_STR_TO_B2T_ID["K"], PHONEME_STR_TO_B2T_ID["EH"], PHONEME_STR_TO_B2T_ID["R"]),
    )
    uni_lp = np.log(np.array([0.1, 0.2, 0.35, 0.35], dtype=np.float32))
    lm = CausalWordLM(vocab_size=4, d_model=32, n_layers=2).eval()
    beam_dec = StreamingCTCPrefixBeamDecoder(words=words, prons=prons, unigram_logp=uni_lp, lm=lm)
    mf_head = OneStepMeanFlowHead(
        CausalFlowConfig(target_dim=100, cond_dim=SAPPI_DIM, hidden_dim=64, num_speakers=4)
    ).eval()
    sp_a = VocosMelSpace(paths=paths, device="cpu")

    rt = DualClockSAPPIRuntime(
        frontend=fe.eval(),
        clock_mode=SAPPIClockMode.MODE_S2_WORD_COMMIT,
        space_type=AcousticSpaceType.SPACE_A_VOCOS_MEL,
        gen_mode=GenerativeMode.MEANFLOW_1STEP,
        meanflow_head=mf_head,
        vocos_space=sp_a,
        prosody_predictor=pros_pred,
        beam_decoder=beam_dec,
        device="cpu",
    )
    neu = np.random.default_rng(7).standard_normal((32, 64)).astype(np.float32)
    wav, rep = rt.stream_sequence(neu, day_idx=0, speaker_idx=1)
    assert wav.ndim == 1
    assert rep.clock_mode == SAPPIClockMode.MODE_S2_WORD_COMMIT
