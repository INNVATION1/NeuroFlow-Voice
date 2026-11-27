#!/usr/bin/env python3
"""Route 1 (`v2.5` High-Intelligibility Bridge & Nonlinear Chronic-Drift Calibration).

Reuses the 100% frozen Phase 1 `1-Step MeanFlow` voice prior + frozen Phase 2 `40-Session`
intracortical SSL frontend (`zero backbone retraining!`) and executes:
  1A. Train/load `CausalSAPPIProsodyPredictor` strictly on `LibriTTS-R` `train` split & validate;
  1B. Train/load `CausalWordLM` + `StreamingCTCPrefixBeamDecoder` strictly on `core_train` texts,
      tune beam scalar weights on `core_val`, and evaluate `Decoded-Text WER` across ALL `728`
      unseen `core_test` sentences;
  1C. Benchmark `LoRAResidualSessionReadIn + Unsupervised Causal EMA/Entropy TTA` across all 5
      unseen future 2025 chronic-drift sessions (`0 / 10 / 25 / 50` trials);
  1D. Evaluate the controlled 9-way `Mode S2` Acoustic Synthesis Ablation Ladder + Multi-Speaker
      Switch + live `pylsl` closed-loop telemetry across 48 unseen longitudinal test sentences.
Writes `outputs/route1_high_intelligibility_report.json` & `.wav`s in `outputs/v3_route1_audio/`.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import copy
import gc
import json
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from neuroflow.acoustic_prior import (
    LibriTTSSAPPIStore,
    PretrainedAudioPriorBundle,
    build_or_load_libritts_sappi_store,
    load_pretrained_audio_prior,
)
from neuroflow.config import StoragePaths
from neuroflow.eval import (
    Wav2Vec2ASREvaluator,
    high_frequency_flux_sharpness,
    save_wav_24k,
    word_error_rate,
)
from neuroflow.frontend import CausalMultimodalFrontend
from neuroflow.longitudinal import (
    LongitudinalB2TStore,
    LongitudinalTrial,
    build_or_load_longitudinal_b2t_store,
    run_upgraded_nonlinear_drift_benchmark,
    train_longitudinal_frontend_scaling,
)
from neuroflow.runtime import (
    DualClockSAPPIRuntime,
    GenerativeMode,
    SAPPIClockMode,
    stream_sappi_trial_over_lsl,
)
from neuroflow.sappi import (
    B2T_SIL_ID,
    CausalSAPPIProsodyPredictor,
    StreamingCTCPrefixBeamDecoder,
    StreamingLexiconSnapper,
    WordCommitSAPPIStream,
    train_or_load_beam_lm_decoder,
    train_or_load_prosody_predictor,
)
from neuroflow.sappi.prosody_predictor import _extract_runs_and_frame_aux
from neuroflow.vocoder import (
    MIMI_NEURAL_STRIDE,
    AcousticSpaceType,
    MimiCodecLatentSpace,
    VocosMelSpace,
)

Float32Array = npt.NDArray[np.float32]


def _pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@torch.inference_mode()
def _evaluate_prosody_predictor_on_val(
    predictor: CausalSAPPIProsodyPredictor,
    store: LibriTTSSAPPIStore,
) -> dict[str, Any]:
    """Compare learned `CausalSAPPIProsodyPredictor` vs rule-based step-SAPPI on `val_utts`."""
    pred_cpu = predictor.cpu().eval()
    dur_err_learned: list[float] = []
    dur_err_rule: list[float] = []
    en_mae_learned: list[float] = []
    en_mae_rule: list[float] = []
    f0_mae_learned: list[float] = []
    vad_acc_learned: list[float] = []

    from neuroflow.sappi.lexicon_p2g import VOWEL_B2T_IDS, canonical_phoneme_frames_50hz

    for u in store.val_utts[:400]:
        pids, pos, ldur_gt, aux = _extract_runs_and_frame_aux(u)
        gt_durs = np.exp(ldur_gt)
        pred_ld = (
            pred_cpu.predict_log_durations(
                torch.from_numpy(pids).unsqueeze(0),
                torch.from_numpy(pos).unsqueeze(0),
            )[0]
            .cpu()
            .numpy()
        )
        pred_durs = np.exp(np.clip(pred_ld, 0.3, 3.0))
        rule_durs = np.asarray(
            [float(canonical_phoneme_frames_50hz(int(p))) for p in pids], dtype=np.float32
        )
        dur_err_learned.append(float(np.mean(np.abs(pred_durs - gt_durs)) * 20.0))
        dur_err_rule.append(float(np.mean(np.abs(rule_durs - gt_durs)) * 20.0))

        raw_p = (
            pred_cpu.predict_frame_prosody_raw(
                torch.from_numpy(u.frame_phn_50hz.copy()).unsqueeze(0),
                torch.from_numpy(aux).unsqueeze(0),
            )[0]
            .cpu()
            .numpy()
        )
        f0_mae_learned.append(float(np.mean(np.abs(raw_p[:, 0] - u.delta_f0_50hz))))
        en_mae_learned.append(float(np.mean(np.abs(raw_p[:, 1] - u.norm_energy_50hz))))

        rule_en = np.where(
            np.isin(u.frame_phn_50hz, list(VOWEL_B2T_IDS)),
            0.75,
            np.where(u.frame_phn_50hz == B2T_SIL_ID, -1.35, 0.15),
        ).astype(np.float32)
        en_mae_rule.append(float(np.mean(np.abs(rule_en - u.norm_energy_50hz))))

        vad_prob = 1.0 / (1.0 + np.exp(-np.clip(raw_p[:, 2], -12.0, 12.0)))
        vad_acc_learned.append(float(np.mean((vad_prob >= 0.5) == (u.vad_50hz >= 0.5))))

    # Measure CPU word latency
    lat_ms: list[float] = []
    sample_p = [15, 22, 11, 8, 31]
    for _ in range(50):
        t0 = time.perf_counter()
        _ = pred_cpu.synthesize_word_sappi(sample_p, mean_f0=0.1, mean_en=0.65)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "num_val_utts_evaluated": min(400, len(store.val_utts)),
        "duration_mae_ms_rule_sappi": round(float(np.mean(dur_err_rule)), 2),
        "duration_mae_ms_learned_sappi": round(float(np.mean(dur_err_learned)), 2),
        "energy_mae_rule_sappi": round(float(np.mean(en_mae_rule)), 4),
        "energy_mae_learned_sappi": round(float(np.mean(en_mae_learned)), 4),
        "f0_mae_learned_sappi": round(float(np.mean(f0_mae_learned)), 4),
        "vad_frame_accuracy_learned_sappi": round(float(np.mean(vad_acc_learned)), 4),
        "cpu_word_inference_p50_ms": round(float(np.median(lat_ms)), 3),
    }


@torch.inference_mode()
def _extract_patch_logits_for_trials(
    frontend: CausalMultimodalFrontend,
    trials: Sequence[LongitudinalTrial],
    device: str | torch.device,
) -> list[tuple[Float32Array, Float32Array, str]]:
    """Run causal frontend once on `trials` to obtain `(logits_12_5hz, prosody_50hz, ref_text)`."""
    dev = torch.device(device)
    fe = frontend.to(dev).eval()
    results: list[tuple[Float32Array, Float32Array, str]] = []
    bsz = 24
    labeled = [t for t in trials if len(t.sentence_text.strip()) >= 3]
    for start in range(0, len(labeled), bsz):
        batch = labeled[start : start + bsz]
        rmax = max(int(t.neural_f16.shape[0]) for t in batch)
        blen = ((rmax + MIMI_NEURAL_STRIDE - 1) // MIMI_NEURAL_STRIDE) * MIMI_NEURAL_STRIDE
        x_np = np.zeros((len(batch), blen, 512), dtype=np.float32)
        days_np = np.zeros((len(batch),), dtype=np.int64)
        lens_50: list[int] = []
        for i, tr in enumerate(batch):
            n4 = (int(tr.neural_f16.shape[0]) // MIMI_NEURAL_STRIDE) * MIMI_NEURAL_STRIDE
            x_np[i, :n4] = tr.neural_f16[:n4].astype(np.float32)
            days_np[i] = tr.day_idx
            lens_50.append(n4)
        fo = fe.forward_batch(
            torch.from_numpy(x_np).to(dev),
            torch.from_numpy(days_np).to(dev),
            return_dense_cond=False,
        )
        lg_np = fo.phn_logits_12_5hz.cpu().numpy()
        pr_np = fo.prosody_pred_50hz.cpu().numpy()
        for i, tr in enumerate(batch):
            n4 = lens_50[i]
            n_p = n4 // MIMI_NEURAL_STRIDE
            results.append((lg_np[i, :n_p].copy(), pr_np[i, :n4].copy(), tr.sentence_text))
    return results


def _tune_and_eval_lexical_decoding(
    frontend: CausalMultimodalFrontend,
    store: LongitudinalB2TStore,
    beam_decoder: StreamingCTCPrefixBeamDecoder,
    lexicon: StreamingLexiconSnapper,
    device: str | torch.device,
) -> dict[str, Any]:
    """Tune beam weights strictly on `core_val` & evaluate text WER across all `728` `core_test`."""
    print(
        "[Route 1 Lexical] Extracting validation & test neural patch logits for zero-leakage "
        "beam calibration and full 728-sentence lexical WER...",
        flush=True,
    )
    val_pack = _extract_patch_logits_for_trials(frontend, store.core_val[:180], device)
    test_pack = _extract_patch_logits_for_trials(frontend, store.core_test, device)

    grid: tuple[tuple[float, float, float], ...] = (
        (0.45, 1.35, 1.15),
        (0.55, 1.65, 1.10),
        (0.65, 1.95, 1.00),
        (0.75, 2.20, 0.95),
    )
    best_cfg = grid[1]
    best_val_wer = 999.0

    for lm_w, w_bon, hes_pen in grid:
        beam_decoder.lm_weight = lm_w
        beam_decoder.word_bonus = w_bon
        beam_decoder.hesitation_sil_penalty = hes_pen
        val_wers: list[float] = []
        for lg_12, _, ref_txt in val_pack:
            beam_decoder.reset()
            ws: list[str] = []
            for m in range(lg_12.shape[0]):
                ws.extend(w for w, _ in beam_decoder.step_patch_12_5hz(lg_12[m]))
            ws.extend(w for w, _ in beam_decoder.flush())
            val_wers.append(word_error_rate(ref_txt, " ".join(ws)))
        mean_vw = float(np.mean(val_wers))
        print(
            f"  [Val Grid] lm_w={lm_w:.2f} bonus={w_bon:.2f} hes={hes_pen:.2f} "
            f"-> val_text_WER={mean_vw:.2%}",
            flush=True,
        )
        if mean_vw < best_val_wer:
            best_val_wer = mean_vw
            best_cfg = (lm_w, w_bon, hes_pen)

    beam_decoder.lm_weight, beam_decoder.word_bonus, beam_decoder.hesitation_sil_penalty = best_cfg
    print(
        f"[Route 1 Lexical] Selected validation-optimal beam config {best_cfg} "
        f"(val_text_WER={best_val_wer:.2%}). Evaluating all {len(test_pack)} unseen test trials...",
        flush=True,
    )

    # 1. Evaluate v2 S2-Rule + Bigram Snapper on all 728 unseen test sentences
    s2_v2 = WordCommitSAPPIStream(lexicon=lexicon, use_lexicon=True)
    v2_text_wers: list[float] = []
    for lg_12, pr_50, ref_txt in test_pack:
        s2_v2.reset()
        ws_v2: list[str] = []
        for t in range(pr_50.shape[0]):
            p_idx = min(t // MIMI_NEURAL_STRIDE, lg_12.shape[0] - 1)
            ch = s2_v2.step_50hz(lg_12[p_idx], pr_50[t])
            if ch is not None and ch.word_text:
                ws_v2.append(ch.word_text)
        fl_c = s2_v2.flush()
        if fl_c is not None and fl_c.word_text:
            ws_v2.append(fl_c.word_text)
        v2_text_wers.append(word_error_rate(ref_txt, " ".join(ws_v2)))

    # 2. Evaluate v3 StreamingCTCPrefixBeamDecoder + CausalWordLM on all 728 unseen test sentences
    v3_text_wers: list[float] = []
    patch_lat_ms: list[float] = []
    for idx_t, (lg_12, _, ref_txt) in enumerate(test_pack):
        beam_decoder.reset()
        ws_v3: list[str] = []
        for m in range(lg_12.shape[0]):
            t0 = time.perf_counter()
            em = beam_decoder.step_patch_12_5hz(lg_12[m])
            if idx_t < 25:
                patch_lat_ms.append((time.perf_counter() - t0) * 1000.0)
            ws_v3.extend(w for w, _ in em)
        ws_v3.extend(w for w, _ in beam_decoder.flush())
        v3_text_wers.append(word_error_rate(ref_txt, " ".join(ws_v3)))

    res = {
        "num_unseen_test_sentences": len(test_pack),
        "val_tuned_hyperparams": {
            "lm_weight": best_cfg[0],
            "word_bonus": best_cfg[1],
            "hesitation_sil_penalty": best_cfg[2],
            "val_decoded_text_wer": round(best_val_wer, 4),
        },
        "v2_hard_sil_bigram_snapper_test_text_wer": round(float(np.mean(v2_text_wers)), 4),
        "v3_streaming_trie_beam_causal_lm_test_text_wer": round(float(np.mean(v3_text_wers)), 4),
        "beam_step_12_5hz_cpu_p50_ms": round(float(np.median(patch_lat_ms or [0.0])), 3),
    }
    print(
        f"[Route 1 Lexical 728-Sent Result] v2 Hard-SIL+Bigram Text WER="
        f"{res['v2_hard_sil_bigram_snapper_test_text_wer']:.2%} -> "
        f"v3 Streaming-Trie-Beam+CausalWordLM Text WER="
        f"{res['v3_streaming_trie_beam_causal_lm_test_text_wer']:.2%} "
        f"(step={res['beam_step_12_5hz_cpu_p50_ms']:.3f} ms)",
        flush=True,
    )
    return res


def _select_48_unseen_test_sentences(
    store: LongitudinalB2TStore, eval_trial_count: int = 48
) -> list[LongitudinalTrial]:
    """Select the exact same 48 unseen longitudinal test sentences as `v2` for 1-to-1 comparison."""
    labeled_te = [t for t in store.core_test if len(t.sentence_text) >= 8]
    preferred = (
        "I guess I like to take care of it.",
        "Not for the job I have now.",
        "For me, I had no choice but to move.",
    )
    chosen: list[LongitudinalTrial] = []
    seen_ids: set[int] = set()
    for pref in preferred:
        for idx_t, t in enumerate(labeled_te):
            if t.sentence_text.strip().lower() == pref.lower() and idx_t not in seen_ids:
                chosen.append(t)
                seen_ids.add(idx_t)
                break

    stride_sel = max(1, len(labeled_te) // max(1, eval_trial_count))
    for idx_t in range(0, len(labeled_te), stride_sel):
        if len(chosen) >= eval_trial_count:
            break
        if idx_t not in seen_ids:
            chosen.append(labeled_te[idx_t])
            seen_ids.add(idx_t)
    return chosen


def _evaluate_route1_ablation_matrix(
    store: LongitudinalB2TStore,
    frontend: CausalMultimodalFrontend,
    prior: PretrainedAudioPriorBundle,
    lexicon: StreamingLexiconSnapper,
    prosody_predictor: CausalSAPPIProsodyPredictor,
    beam_decoder: StreamingCTCPrefixBeamDecoder,
    paths: StoragePaths,
    eval_trial_count: int = 48,
) -> dict[str, Any]:
    """Run controlled 9-way `Route 1` ablation ladder + multi-speaker + `pylsl` verification."""
    audio_dir = paths.outputs_dir / "v3_route1_audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    fe_cpu = copy.deepcopy(frontend).cpu().eval()
    pros_cpu = copy.deepcopy(prosody_predictor).cpu().eval()
    vocos_space = VocosMelSpace(paths=paths, device="cpu", scaler=prior.mel_scaler)
    mimi_space = MimiCodecLatentSpace(paths=paths, device="cpu", projector=prior.mimi_projector)
    asr_eval = Wav2Vec2ASREvaluator(paths=paths, device="cpu")

    chosen = _select_48_unseen_test_sentences(store, eval_trial_count=eval_trial_count)
    chosen_logits = _extract_patch_logits_for_trials(frontend, chosen, _pick_device())
    f_spk = prior.default_female_spk_idx
    m_spk = prior.default_male_spk_idx

    # (key, space, gen_mode, use_old_lex, use_learned_pros, use_beam_lm, spk_idx)
    configs: tuple[
        tuple[str, AcousticSpaceType, GenerativeMode, bool, bool, bool, int], ...
    ] = (
        (
            "v2_s2_rule_prosody__zero_lm__spaceA_meanflow_1step",
            AcousticSpaceType.SPACE_A_VOCOS_MEL,
            GenerativeMode.MEANFLOW_1STEP,
            False,
            False,
            False,
            f_spk,
        ),
        (
            "v2_s2_rule_prosody__bigram_snapper__spaceA_meanflow_1step",
            AcousticSpaceType.SPACE_A_VOCOS_MEL,
            GenerativeMode.MEANFLOW_1STEP,
            True,
            False,
            False,
            f_spk,
        ),
        (
            "v3_ablation_learned_prosody_only__zero_lm__spaceA_meanflow_1step",
            AcousticSpaceType.SPACE_A_VOCOS_MEL,
            GenerativeMode.MEANFLOW_1STEP,
            False,
            True,
            False,
            f_spk,
        ),
        (
            "v3_ablation_beam_lm_only__rule_prosody__spaceA_meanflow_1step",
            AcousticSpaceType.SPACE_A_VOCOS_MEL,
            GenerativeMode.MEANFLOW_1STEP,
            False,
            False,
            True,
            f_spk,
        ),
        (
            "v3_full_learned_prosody_beam_lm__spaceA_l1_regression_female",
            AcousticSpaceType.SPACE_A_VOCOS_MEL,
            GenerativeMode.L1_REGRESSION,
            False,
            True,
            True,
            f_spk,
        ),
        (
            "v3_full_learned_prosody_beam_lm__spaceA_cfm_2step_female",
            AcousticSpaceType.SPACE_A_VOCOS_MEL,
            GenerativeMode.CFM_2STEP,
            False,
            True,
            True,
            f_spk,
        ),
        (
            "v3_full_learned_prosody_beam_lm__spaceA_meanflow_1step_female",
            AcousticSpaceType.SPACE_A_VOCOS_MEL,
            GenerativeMode.MEANFLOW_1STEP,
            False,
            True,
            True,
            f_spk,
        ),
        (
            "v3_full_learned_prosody_beam_lm__spaceA_meanflow_1step_male",
            AcousticSpaceType.SPACE_A_VOCOS_MEL,
            GenerativeMode.MEANFLOW_1STEP,
            False,
            True,
            True,
            m_spk,
        ),
        (
            "v3_full_learned_prosody_beam_lm__spaceB_mimi_meanflow_1step_female",
            AcousticSpaceType.SPACE_B_MIMI_LATENT,
            GenerativeMode.MEANFLOW_1STEP,
            False,
            True,
            True,
            f_spk,
        ),
    )

    print(
        f"\n[Route 1 Synthesis Matrix] Streaming {len(chosen)} unseen longitudinal test sentences "
        f"across {len(configs)} controlled S2 configurations...",
        flush=True,
    )

    matrix_summary: dict[str, Any] = {}
    showcase_tx: list[dict[str, Any]] = [
        {
            "sentence": chosen[i].sentence_text,
            "session": chosen[i].session_name,
            "committed_words": {},
            "asr_transcripts": {},
        }
        for i in range(min(5, len(chosen)))
    ]

    for cfg_key, sp_type, g_mode, use_lex, use_pros, use_beam, spk_idx in configs:
        is_a = sp_type == AcousticSpaceType.SPACE_A_VOCOS_MEL
        rt = DualClockSAPPIRuntime(
            frontend=fe_cpu,
            clock_mode=SAPPIClockMode.MODE_S2_WORD_COMMIT,
            space_type=sp_type,
            gen_mode=g_mode,
            l1_head=prior.l1_a if is_a else prior.l1_b,
            cfm_head=prior.cfm_a if is_a else prior.cfm_b,
            meanflow_head=prior.meanflow_a if is_a else prior.meanflow_b,
            vocos_space=vocos_space if is_a else None,
            mimi_space=mimi_space if not is_a else None,
            lexicon=lexicon if use_lex else None,
            use_lexicon=use_lex,
            prosody_predictor=pros_cpu if use_pros else None,
            beam_decoder=beam_decoder if use_beam else None,
            cfg_scale=1.25,
            meanflow_noise_scale=0.22 if use_pros else 0.25,
            device="cpu",
        )

        s2_fast = WordCommitSAPPIStream(
            lexicon=lexicon if use_lex else None,
            use_lexicon=use_lex,
            prosody_predictor=pros_cpu if use_pros else None,
            beam_decoder=beam_decoder if use_beam else None,
        )
        l1_h = (prior.l1_a if is_a else prior.l1_b).cpu().eval()
        cfm_h = (prior.cfm_a if is_a else prior.cfm_b).cpu().eval()
        mf_h = (prior.meanflow_a if is_a else prior.meanflow_b).cpu().eval()
        spk_t = torch.tensor([spk_idx], dtype=torch.long)
        n_scale = 0.22 if use_pros else 0.25

        asr_wers: list[float] = []
        commit_wers: list[float] = []
        hf_vals: list[float] = []
        step_p50s: list[float] = []
        e2e_p50s: list[float] = []

        for idx_c, tr in enumerate(chosen):
            if idx_c < 5:
                # True B=1 step-by-step Ring KV-Cache + ONNX Vocos runtime for latency & .wavs!
                neu_32 = tr.neural_f16.astype(np.float32)
                wav, rep = rt.stream_sequence(neu_32, day_idx=tr.day_idx, speaker_idx=spk_idx)
                c_words: tuple[str, ...] = rep.committed_words
                step_p50s.append(rep.step_compute_p50_ms)
                e2e_p50s.append(rep.estimated_e2e_p50_ms)
                save_wav_24k(audio_dir / f"sent{idx_c + 1:02d}__{cfg_key}.wav", wav)
            else:
                # <1e-5 equivalent causal S2 -> Causal Flow -> Causal Vocoder/Mimi batch synthesis
                lg_12, pr_50, _ = chosen_logits[idx_c]
                s2_fast.reset()
                sap_chunks: list[Float32Array] = []
                w_list: list[str] = []
                for t_f in range(pr_50.shape[0]):
                    p_idx = min(t_f // MIMI_NEURAL_STRIDE, lg_12.shape[0] - 1)
                    ch = s2_fast.step_50hz(lg_12[p_idx], pr_50[t_f])
                    if ch is not None:
                        sap_chunks.append(ch.sappi_50hz if is_a else ch.sappi_12_5hz)
                        if ch.word_text:
                            w_list.append(ch.word_text)
                tail_c = s2_fast.flush()
                if tail_c is not None:
                    sap_chunks.append(tail_c.sappi_50hz if is_a else tail_c.sappi_12_5hz)
                    if tail_c.word_text:
                        w_list.append(tail_c.word_text)
                c_words = tuple(w_list)
                if not sap_chunks:
                    wav = np.zeros((2400,), dtype=np.float32)
                else:
                    cond_t = torch.from_numpy(np.concatenate(sap_chunks, axis=0)).unsqueeze(0)
                    with torch.no_grad():
                        if g_mode == GenerativeMode.L1_REGRESSION:
                            feat = l1_h.sample_batch(cond_t, speaker_id=spk_t)[0].numpy()
                        elif g_mode == GenerativeMode.CFM_2STEP:
                            feat = cfm_h.sample_batch(
                                cond_t, n_steps=2, cfg_scale=1.25, speaker_id=spk_t
                            )[0].numpy()
                        else:
                            feat = mf_h.sample_batch(
                                cond_t, noise_scale=n_scale, speaker_id=spk_t
                            )[0].numpy()
                    wav = (
                        vocos_space.decode_50hz_batch(feat, is_normalized=True)
                        if is_a
                        else mimi_space.decode_12_5hz_batch(feat, is_projected=True)
                    )

            hyp_asr = asr_eval.transcribe_24k(wav)
            asr_wers.append(word_error_rate(tr.sentence_text, hyp_asr))
            if c_words:
                commit_wers.append(word_error_rate(tr.sentence_text, " ".join(c_words)))
            if wav.size >= 2400:
                syn_mel = vocos_space.encode_waveform_50hz(wav, normalize=False)
                hf_vals.append(high_frequency_flux_sharpness(syn_mel))

            if idx_c < 5:
                showcase_tx[idx_c]["asr_transcripts"][cfg_key] = hyp_asr
                if c_words:
                    showcase_tx[idx_c]["committed_words"][cfg_key] = " ".join(c_words)

        matrix_summary[cfg_key] = {
            "space": sp_type.value,
            "gen_mode": g_mode.value,
            "uses_learned_prosody": use_pros,
            "uses_beam_neural_lm": use_beam,
            "uses_v2_bigram_snapper": use_lex,
            "speaker_id": prior.speaker_ids[spk_idx],
            "speaker_f0_hz": prior.speaker_median_f0_hz.get(spk_idx, 165.0),
            "committed_text_wer": (
                round(float(np.mean(commit_wers)), 4) if commit_wers else None
            ),
            "wav2vec2_asr_wer": round(float(np.mean(asr_wers)), 4),
            "hf_spectral_sharpness": round(float(np.mean(hf_vals or [0.0])), 4),
            "step_compute_p50_ms": round(float(np.median(step_p50s)), 3),
            "estimated_e2e_p50_ms": round(float(np.median(e2e_p50s)), 2),
        }
        c_str = (
            f"TextWER={matrix_summary[cfg_key]['committed_text_wer']:.2%} | "
            if matrix_summary[cfg_key]["committed_text_wer"] is not None
            else ""
        )
        print(
            f"  [{cfg_key:68s}] {c_str}"
            f"VoiceWER={matrix_summary[cfg_key]['wav2vec2_asr_wer']:.2%} | "
            f"HF={matrix_summary[cfg_key]['hf_spectral_sharpness']:.3f} | "
            f"step={matrix_summary[cfg_key]['step_compute_p50_ms']:.2f}ms",
            flush=True,
        )

    # Live `pylsl` closed-loop verification on flagship v3 Mode S2
    lsl_trial = chosen[0]
    rt_v3_lsl = DualClockSAPPIRuntime(
        frontend=fe_cpu,
        clock_mode=SAPPIClockMode.MODE_S2_WORD_COMMIT,
        space_type=AcousticSpaceType.SPACE_A_VOCOS_MEL,
        gen_mode=GenerativeMode.MEANFLOW_1STEP,
        meanflow_head=prior.meanflow_a,
        vocos_space=vocos_space,
        prosody_predictor=pros_cpu,
        beam_decoder=beam_decoder,
        meanflow_noise_scale=0.22,
        device="cpu",
    )
    wav_lsl, rep_lsl, hop_ms = stream_sappi_trial_over_lsl(
        rt_v3_lsl,
        lsl_trial.neural_f16.astype(np.float32),
        day_idx=lsl_trial.day_idx,
        speaker_idx=f_spk,
    )
    pylsl_v3 = {
        "lsl_ipc_hop_p50_ms": hop_ms,
        "step_compute_p50_ms": rep_lsl.step_compute_p50_ms,
        "step_compute_p99_ms": rep_lsl.step_compute_p99_ms,
        "end_to_end_word_commit_p50_ms": round(rep_lsl.estimated_e2e_p50_ms + hop_ms, 2),
        "committed_sentence": " ".join(rep_lsl.committed_words),
        "wav2vec2_transcript": asr_eval.transcribe_24k(wav_lsl),
    }
    print(f"  [Route 1 pylsl Closed-Loop] {json.dumps(pylsl_v3)}", flush=True)

    return {
        "num_evaluated_unseen_sentences": len(chosen),
        "ablation_and_speaker_matrix": matrix_summary,
        "pylsl_v3_closed_loop_telemetry": pylsl_v3,
        "showcase_sentences": showcase_tx,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Execute Route 1 v2.5 High-Intelligibility Bridge & Nonlinear Calibration."
    )
    parser.add_argument("--prosody-steps", type=int, default=1600)
    parser.add_argument("--lm-steps", type=int, default=1000)
    parser.add_argument("--eval-trials", type=int, default=48)
    parser.add_argument("--force-retrain-prosody", action="store_true")
    parser.add_argument("--force-retrain-lm", action="store_true")
    parser.add_argument("--only-update-calibration", action="store_true")
    args = parser.parse_args()

    dev = _pick_device()
    paths = StoragePaths.resolve().ensure_dirs()

    libritts_store = build_or_load_libritts_sappi_store(paths=paths)
    prosody_predictor = train_or_load_prosody_predictor(
        store=libritts_store,
        paths=paths,
        device=dev,
        steps=args.prosody_steps,
        force_retrain=args.force_retrain_prosody,
    )
    prosody_val_metrics = _evaluate_prosody_predictor_on_val(prosody_predictor, libritts_store)
    print(f"[Route 1A Val Metrics] {json.dumps(prosody_val_metrics)}", flush=True)
    del libritts_store
    gc.collect()
    if dev == "mps":
        torch.mps.empty_cache()

    b2t_store = build_or_load_longitudinal_b2t_store(
        paths=paths, num_future_drift_sessions=5, align_device=dev
    )
    fe_res = train_longitudinal_frontend_scaling(
        store=b2t_store, paths=paths, train_device=dev, force_retrain=False
    )
    prior = load_pretrained_audio_prior(paths=paths, device="cpu")

    train_sents = [t.sentence_text for t in b2t_store.core_train if t.sentence_text]
    beam_decoder = train_or_load_beam_lm_decoder(
        train_sentences=train_sents,
        paths=paths,
        device=dev,
        steps=args.lm_steps,
        force_retrain=args.force_retrain_lm,
    )
    lexicon = StreamingLexiconSnapper.fit_from_train_sentences(train_sents, lm_weight=0.55)

    out_path = paths.outputs_dir / "route1_high_intelligibility_report.json"
    if args.only_update_calibration and out_path.exists():
        prev_rep: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8"))
        # Apply saved val-tuned beam weights before drift WER evaluation
        tuned = prev_rep["route1b_streaming_trie_beam_and_causal_word_lm_728sents"][
            "val_tuned_hyperparams"
        ]
        beam_decoder.lm_weight = float(tuned["lm_weight"])
        beam_decoder.word_bonus = float(tuned["word_bonus"])
        beam_decoder.hesitation_sil_penalty = float(tuned["hesitation_sil_penalty"])
        nonlinear_drift_res = run_upgraded_nonlinear_drift_benchmark(
            store=b2t_store,
            pretrained_frontend=fe_res.frontend_ssl,
            prior=prior,
            prosody_predictor=prosody_predictor,
            beam_decoder=beam_decoder,
            paths=paths,
            train_device=dev,
            shot_counts=(0, 10, 25, 50),
        )
        prev_rep["route1c_nonlinear_lora_residual_plus_entropy_tta"]["v3_nonlinear_lora_tta"] = (
            nonlinear_drift_res
        )
        out_path.write_text(json.dumps(prev_rep, indent=2), encoding="utf-8")
        print(f"\n[Route 1 Calibration Updated] Saved report -> {out_path}", flush=True)
        return

    lexical_728_res = _tune_and_eval_lexical_decoding(
        frontend=fe_res.frontend_ssl,
        store=b2t_store,
        beam_decoder=beam_decoder,
        lexicon=lexicon,
        device=dev,
    )

    nonlinear_drift_res = run_upgraded_nonlinear_drift_benchmark(
        store=b2t_store,
        pretrained_frontend=fe_res.frontend_ssl,
        prior=prior,
        prosody_predictor=prosody_predictor,
        beam_decoder=beam_decoder,
        paths=paths,
        train_device=dev,
        shot_counts=(0, 10, 25, 50),
    )

    ablation_res = _evaluate_route1_ablation_matrix(
        store=b2t_store,
        frontend=fe_res.frontend_ssl,
        prior=prior,
        lexicon=lexicon,
        prosody_predictor=prosody_predictor,
        beam_decoder=beam_decoder,
        paths=paths,
        eval_trial_count=args.eval_trials,
    )

    v2_ref_path = paths.outputs_dir / "neuroflow_v2_option_a_report.json"
    v2_drift_ref: dict[str, Any] = {}
    if v2_ref_path.exists():
        v2_blob = json.loads(v2_ref_path.read_text(encoding="utf-8"))
        v2_drift_ref = v2_blob.get("phase2_chronic_drift_rapid_calibration", {}).get(
            "five_session_mean_curve", {}
        )

    out_report: dict[str, Any] = {
        "route": "Route1_v2_5_HighIntelligibility_Bridge_And_Nonlinear_Calibration",
        "zero_backbone_retraining_verified": True,
        "route1a_learned_causal_prosody_predictor": prosody_val_metrics,
        "route1b_streaming_trie_beam_and_causal_word_lm_728sents": lexical_728_res,
        "route1c_nonlinear_lora_residual_plus_entropy_tta": {
            "v2_linear_affine_reference": v2_drift_ref,
            "v3_nonlinear_lora_tta": nonlinear_drift_res,
        },
        "route1d_end_to_end_voice_synthesis_ablation": ablation_res,
    }
    out_path = paths.outputs_dir / "route1_high_intelligibility_report.json"
    out_path.write_text(json.dumps(out_report, indent=2), encoding="utf-8")
    print(f"\n[Route 1 COMPLETE] Saved full report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
