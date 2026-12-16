"""End-to-End Orchestrator for `NeuroFlow-Voice v5 × Universal Brain` Clinical `iEEG` Mainline.

Executes:
  - **Phase 1A (`Angrick2025Real`)**: Chronic `128-ch` ECoG in ALS dysarthria (`50words` + `+17m`
    Jun 2024 chronic drift calibration + `NGSLS` ~700-word open-vocabulary English speech),
    comparing `From-Scratch Causal` vs `Universal Brain (tiny/small/base) Frozen & LoRA` vs
    `Causal Distilled Student (< 35 ms CPU ONNX)` into **100% frozen `v5 100h 2-Step MeanFlow`**.
  - **Phase 1B (`Dutch-iBIDS` 10-Subject `3D-sEEG`)**: Cross-subject `0-Shot` & `10 / 30`-word rapid
    calibration on completely unseen human brains (`sub-03` Male, `sub-08` Female) upgraded from
    `v3`'s 25h 1-Step prior to `v5`'s 160-speaker `100h 2-Step MeanFlow`.
  - **Validation-Guided Hyperparameter Tuning**: Automatically selects optimal distillation
    `(temperature, kd_kl_weight, feat_cos_weight)` strictly on `val` (`0.0` `test` peeking) before
    locking final `test` evaluation and advancing to **Phase 2 (`Bouchard 2013` `256-ch` ECoG)**.
"""

from __future__ import annotations

import copy
import gc
import json
import math
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from torch import nn

from neuroflow.acoustic_prior import PretrainedAudioPriorBundle
from neuroflow.config import StoragePaths
from neuroflow.eval import (
    DualASREvaluator,
    high_frequency_flux_sharpness,
    mel_cepstral_distortion_db,
    phoneme_error_rate,
    save_wav_24k,
    word_error_rate,
)
from neuroflow.sappi import (
    B2T_NUM_PHONEMES,
    B2T_SIL_ID,
    CausalSAPPIProsodyPredictor,
    DysarthricRefractoryPacer,
    FrameSyncSAPPIStream,
    ProsodyPredictorConfig,
    sappi_from_aligned_frame_phonemes,
)
from neuroflow.sappi.lexicon_p2g import (
    PHONEME_STR_TO_B2T_ID,
    arpabet_tokens_to_b2t_ids,
    get_cmudict,
)
from neuroflow.ubm_ieeg.causal_distill_student import (
    CausalDistilledIEEGStudent,
    CausalStudentConfig,
    DistillationLossWeights,
    StatefulONNXCausalIEEGStudent,
    compute_causal_distillation_loss,
)
from neuroflow.ubm_ieeg.datasets_ieeg import (
    DUTCH_HELDOUT_IDS,
    IEEGDatasetSuite,
    IEEGSpeechTrial,
    _bouchard_syllable_to_arpabet,
    build_or_load_angrick2025_suites,
    build_or_load_bouchard2013_suites,
    build_or_load_dutch10_v5_suites,
    english_text_to_b2t_phonemes,
)
from neuroflow.ubm_ieeg.ubm_bridge_models import logits_and_prosody_to_sappi_50hz
from neuroflow.v5_plan_a.gated_lora_meanflow import (
    PriorAnchoredDenseMeanFlowV5,
    StatefulONNXDenseMeanFlowV5,
)
from neuroflow.v5_plan_a.intelligibility_loss import MelPhonemeIntelligibilityHead
from neuroflow.v5_plan_a.prior_100h_trainer import load_v5_audio_prior_100h
from neuroflow.vocoder import StreamingVocosSynthesizer, VocosMelSpace

Float32Array = npt.NDArray[np.float32]
Int64Array = npt.NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class UBMPipelineSchedule:
    """Step & hyperparameter schedule (`production` L4/V100 GPU vs `--smoke` fast verification)."""

    student_steps: int = 2200
    cross_subject_steps: int = 2200
    ubm_probe_steps: int = 700
    ubm_lora_steps: int = 720
    calib_steps: int = 180
    batch_size: int = 16
    ubm_sizes: tuple[str, ...] = ("tiny", "small", "base")
    primary_teacher_size: str = "base"
    max_synth_utts: int = 24
    noise_scale: float = 0.15


def _pearson_r(a: Float32Array, b: Float32Array) -> float:
    n = min(len(a), len(b))
    if n < 6:
        return 0.0
    x = a[:n].astype(np.float64) - float(np.mean(a[:n]))
    y = b[:n].astype(np.float64) - float(np.mean(b[:n]))
    den = float(np.sqrt(np.sum(x * x) * np.sum(y * y)))
    return float(np.sum(x * y) / den) if den > 1e-9 else 0.0


def _vad_auroc(probs: Float32Array, targets: Float32Array) -> float:
    y = (targets >= 0.5).astype(np.int64)
    pos = probs[y == 1]
    neg = probs[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Fast Mann-Whitney U rank AUROC
    all_scores = np.concatenate([pos, neg])
    order = np.argsort(all_scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(all_scores) + 1, dtype=np.float64)
    pos_ranks = np.sum(ranks[: len(pos)])
    u_stat = pos_ranks - (float(len(pos)) * float(len(pos) + 1) * 0.5)
    return float(u_stat / float(len(pos) * len(neg)))


def _fuse_12_and_50_logits(
    logits_12_5hz: Float32Array,
    logits_50hz: Float32Array | None = None,
    w_50: float = 0.30,
) -> Float32Array:
    """Fuse `12.5 Hz` CTC patch logits with `4x`-pooled `50 Hz` frame-CE articulatory logits."""
    if logits_50hz is None or logits_50hz.shape[0] < 4 or logits_12_5hz.shape[0] == 0:
        return logits_12_5hz
    n_p = min(logits_12_5hz.shape[0], logits_50hz.shape[0] // 4)
    if n_p <= 0:
        return logits_12_5hz
    pooled = logits_50hz[: n_p * 4].reshape(n_p, 4, -1).mean(axis=1)
    out: Float32Array = np.asarray(logits_12_5hz.copy(), dtype=np.float32)
    # Add `50 Hz` articulatory evidence onto active ARPAbet classes `1..39` & `SIL (40)`
    out[:n_p, 1:] = (1.0 - w_50) * out[:n_p, 1:] + w_50 * pooled[:, 1:]
    return out


def _ctc_greedy_decode(
    logits_t_41: Float32Array,
    logits_50_fallback: Float32Array | None = None,
    blank_bias: float = 0.0,
) -> list[int]:
    if logits_t_41.shape[0] > 0:
        if blank_bias != 0.0:
            adj_12 = np.asarray(logits_t_41, dtype=np.float32).copy()
            adj_12[:, 0] += float(blank_bias)
            if adj_12.shape[-1] > B2T_SIL_ID:
                adj_12[:, B2T_SIL_ID] += float(blank_bias)
            pred_ids = np.argmax(adj_12, axis=-1)
        else:
            pred_ids = np.argmax(logits_t_41, axis=-1)
    else:
        pred_ids = np.empty((0,), dtype=np.int64)
    decoded: list[int] = []
    prev = -1
    for p_raw in pred_ids:
        p = int(p_raw)
        if 0 < p < B2T_SIL_ID and p != prev:
            decoded.append(p)
        prev = p
    if not decoded and logits_50_fallback is not None and logits_50_fallback.shape[0] >= 2:
        if blank_bias != 0.0:
            adj_50 = np.asarray(logits_50_fallback, dtype=np.float32).copy()
            adj_50[:, 0] += float(blank_bias)
            if adj_50.shape[-1] > B2T_SIL_ID:
                adj_50[:, B2T_SIL_ID] += float(blank_bias)
            p50 = np.argmax(adj_50, axis=-1)
        else:
            p50 = np.argmax(logits_50_fallback, axis=-1)
        cur_id = -1
        cur_len = 0
        for x_raw in p50:
            xi = int(x_raw)
            if xi == cur_id:
                cur_len += 1
            else:
                if (
                    0 < cur_id < B2T_SIL_ID
                    and cur_len >= 2
                    and (not decoded or decoded[-1] != cur_id)
                ):
                    decoded.append(cur_id)
                cur_id = xi
                cur_len = 1
        if 0 < cur_id < B2T_SIL_ID and cur_len >= 2 and (not decoded or decoded[-1] != cur_id):
            decoded.append(cur_id)
    return decoded


def _lexicon_best_word_from_logprobs(
    logits_12_5hz: Float32Array,
    vocab_prons: Sequence[tuple[str, tuple[int, ...]]],
    logits_50hz: Float32Array | None = None,
    ins_bonus: float = 0.85,
) -> tuple[str, tuple[int, ...]]:
    """Vectorized exact causal CTC forward log-likelihood snapping over a task vocabulary."""
    if len(vocab_prons) == 0 or logits_12_5hz.shape[0] == 0:
        return ("", ())
    fused = _fuse_12_and_50_logits(logits_12_5hz, logits_50hz, w_50=0.30)
    lp = fused.astype(np.float64)
    lp = lp - np.logaddexp.reduce(lp, axis=-1, keepdims=True)
    t_steps = lp.shape[0]
    blank_lps = np.logaddexp(lp[:, 0], lp[:, B2T_SIL_ID])

    best_w = vocab_prons[0][0]
    best_p = vocab_prons[0][1]
    best_score = -1.0e18

    for word, pron in vocab_prons:
        if not pron:
            continue
        ext_list = [0]
        for pid in pron:
            ext_list.extend([int(pid), 0])
        ext_arr = np.asarray(ext_list, dtype=np.int64)
        n_s = len(ext_list)
        skip_ok = np.zeros((n_s,), dtype=np.bool_)
        for s_i in range(2, n_s):
            if ext_list[s_i] != 0 and ext_list[s_i] != ext_list[s_i - 2]:
                skip_ok[s_i] = True

        alpha = np.full((n_s,), -1.0e15, dtype=np.float64)
        alpha[0] = blank_lps[0]
        if n_s > 1:
            alpha[1] = lp[0, ext_list[1]]

        for t in range(1, t_steps):
            emit_vec = np.where(ext_arr == 0, blank_lps[t], lp[t, ext_arr])
            prev1 = np.empty_like(alpha)
            prev1[0] = -1.0e15
            prev1[1:] = alpha[:-1]
            trans = np.logaddexp(alpha, prev1)
            if n_s >= 3:
                prev2 = np.full_like(alpha, -1.0e15)
                prev2[2:] = np.where(skip_ok[2:], alpha[:-2], -1.0e15)
                trans = np.logaddexp(trans, prev2)
            alpha = emit_vec + trans

        end_score = np.logaddexp(alpha[n_s - 1], alpha[n_s - 2] if n_s >= 2 else -1.0e15)
        norm_score = float(end_score) + ins_bonus * float(len(pron))
        if norm_score > best_score:
            best_score = norm_score
            best_w = word
            best_p = pron
    return best_w, best_p


def calibrate_ins_bonus_on_val(
    val_trials: Sequence[IEEGSpeechTrial],
    val_p12: Sequence[Float32Array],
    val_p50: Sequence[Float32Array],
    vocab_prons: Sequence[tuple[str, tuple[int, ...]]],
    candidates: tuple[float, ...] = (0.18, 0.55, 0.95, 1.35, 1.75),
) -> float:
    """Tune CTC phoneme insertion bonus strictly on `val_trials` (`0.0` `test` peeking)."""
    if not val_trials or not vocab_prons:
        return 0.85
    sub_v = list(val_trials[:80])
    sub_12 = list(val_p12[:80])
    sub_50 = list(val_p50[:80])
    best_b = 0.85
    best_wer = 1.0e9
    for cand in candidates:
        wers = [
            word_error_rate(
                tr.text, _lexicon_best_word_from_logprobs(l12, vocab_prons, l50, ins_bonus=cand)[0]
            )
            for tr, l12, l50 in zip(sub_v, sub_12, sub_50, strict=False)
        ]
        m_w = float(np.mean(wers)) if wers else 1.0
        if m_w < best_wer:
            best_wer = m_w
            best_b = cand
    return best_b


def build_vocab_pronunciations(words: Sequence[str]) -> list[tuple[str, tuple[int, ...]]]:
    cmu = get_cmudict()
    out: list[tuple[str, tuple[int, ...]]] = []
    seen: set[str] = set()
    for w_raw in words:
        w = w_raw.strip().lower()
        if not w or w in seen or not any(ch.isalpha() for ch in w):
            continue
        seen.add(w)
        p_ids: tuple[int, ...] | None = None
        if len(w) <= 5:
            b_arp = _bouchard_syllable_to_arpabet(w)
            if b_arp is not None:
                p_ids = tuple(int(PHONEME_STR_TO_B2T_ID[p]) for p in b_arp)
        if p_ids is None:
            prons = cmu.get(w)
            if prons:
                p_ids = arpabet_tokens_to_b2t_ids(prons[0])
        if p_ids is None or len(p_ids) == 0:
            arr = english_text_to_b2t_phonemes(w)
            p_ids = tuple(int(x) for x in arr)
        out.append((w, p_ids))
    return out


def load_frozen_v5_voice_stack(
    paths: StoragePaths,
) -> tuple[PretrainedAudioPriorBundle, CausalSAPPIProsodyPredictor | None]:
    """Load 100% frozen `v5` `LibriTTS-R 100h` `2-Step MeanFlow` + Stage 3A `ProsodyPredictor`."""
    bundle, _ = load_v5_audio_prior_100h(paths, device="cpu")
    prosody_pred: CausalSAPPIProsodyPredictor | None = None
    p_ckpt = paths.checkpoints_dir / "v5_audio_prior_100h" / "v5_prosody_predictor_100h.pt"
    s3a_ckpt = paths.checkpoints_dir / "v5_b2voice25" / "v5_stage3a_s2_joint_bridge.pt"

    if p_ckpt.exists():
        blob = torch.load(p_ckpt, map_location="cpu", weights_only=False)
        p_cfg = blob.get("cfg")
        prosody_pred = CausalSAPPIProsodyPredictor(
            cfg=p_cfg if isinstance(p_cfg, ProsodyPredictorConfig) else ProsodyPredictorConfig()
        )
        st = blob.get("state_dict", blob)
        prosody_pred.load_state_dict(st, strict=False)
        prosody_pred.eval()

    if s3a_ckpt.exists():
        s3a = torch.load(s3a_ckpt, map_location="cpu", weights_only=False)
        if "meanflow_state_dict" in s3a:
            bundle.meanflow_a.load_state_dict(s3a["meanflow_state_dict"], strict=False)
            bundle.meanflow_a.eval()
        if prosody_pred is not None and "prosody_state_dict" in s3a:
            prosody_pred.load_state_dict(s3a["prosody_state_dict"], strict=False)
            prosody_pred.eval()

    for p in bundle.meanflow_a.parameters():
        p.requires_grad_(False)
    if prosody_pred is not None:
        for p in prosody_pred.parameters():
            p.requires_grad_(False)
    return bundle, prosody_pred


def synthesize_and_score_predictions(
    trials: Sequence[IEEGSpeechTrial],
    pred_phn_12_list: Sequence[Float32Array],
    pred_phn_50_list: Sequence[Float32Array],
    pred_pro_50_list: Sequence[Float32Array],
    *,
    vocab_prons: Sequence[tuple[str, tuple[int, ...]]],
    prior_bundle: PretrainedAudioPriorBundle,
    prosody_predictor: CausalSAPPIProsodyPredictor | None,
    vocos_space: VocosMelSpace,
    dual_asr: DualASREvaluator | None,
    speaker_idx: int,
    max_synth_utts: int = 24,
    noise_scale: float = 0.15,
    audio_out_dir: Path | None = None,
    tag_prefix: str = "eval",
    ins_bonus: float = 0.85,
) -> dict[str, Any]:
    """Evaluate neural decoding + `v5` `2-Step MeanFlow` voice synthesis (`Mode S2` & `Mode S1`)."""
    pers: list[float] = []
    text_wers: list[float] = []
    frame_accs: list[float] = []
    cv_maes_ms: list[float] = []
    vad_probs_all: list[Float32Array] = []
    vad_tgts_all: list[Float32Array] = []
    en_corrs: list[float] = []

    for tr, lp12, lp50, pro50 in zip(
        trials, pred_phn_12_list, pred_phn_50_list, pred_pro_50_list, strict=False
    ):
        hyp_ctc = _ctc_greedy_decode(lp12, lp50)
        gt_ctc = [int(x) for x in tr.phoneme_ids_ctc if 0 < int(x) < B2T_SIL_ID]
        if gt_ctc:
            pers.append(phoneme_error_rate(gt_ctc, hyp_ctc))

        if vocab_prons:
            pred_w, _ = _lexicon_best_word_from_logprobs(
                lp12, vocab_prons, lp50, ins_bonus=ins_bonus
            )
            text_wers.append(word_error_rate(tr.text, pred_w))

        t_min = min(len(tr.frame_phn_50hz), lp50.shape[0])
        if t_min > 0:
            p50_ids = np.argmax(lp50[:t_min], axis=-1)
            sp_mask = tr.frame_phn_50hz[:t_min] < B2T_SIL_ID
            if np.any(sp_mask):
                frame_accs.append(
                    float(np.mean(p50_ids[sp_mask] == tr.frame_phn_50hz[:t_min][sp_mask]))
                )
            if tr.cv_transition_frame_50hz > 0 and len(gt_ctc) == 2:
                # Locate predicted C->V transition inside active syllable window
                c_id, v_id = gt_ctc[0], gt_ctc[1]
                best_b = tr.cv_transition_frame_50hz
                best_sc = -1.0e18
                lo_f = max(4, tr.cv_transition_frame_50hz - 18)
                hi_f = min(t_min - 4, tr.cv_transition_frame_50hz + 18)
                for b_cand in range(lo_f, max(lo_f + 1, hi_f)):
                    sc = float(np.sum(lp50[lo_f - 2 : b_cand, c_id])) + float(
                        np.sum(lp50[b_cand : hi_f + 2, v_id])
                    )
                    if sc > best_sc:
                        best_sc = sc
                        best_b = b_cand
                cv_maes_ms.append(abs(float(best_b - tr.cv_transition_frame_50hz)) * 20.0)

            vad_p = 1.0 / (1.0 + np.exp(-np.clip(pro50[:t_min, 2], -20.0, 20.0)))
            vad_probs_all.append(vad_p.astype(np.float32))
            vad_tgts_all.append(tr.prosody_50hz[:t_min, 2].astype(np.float32))
            en_corrs.append(_pearson_r(pro50[:t_min, 1], tr.prosody_50hz[:t_min, 1]))

    auroc = (
        _vad_auroc(np.concatenate(vad_probs_all), np.concatenate(vad_tgts_all))
        if vad_probs_all
        else 0.5
    )

    # Synthesize `24 kHz` studio speech via frozen `v5` `100h` `2-Step MeanFlow`
    mf_cpu = prior_bundle.meanflow_a.cpu().eval()
    spk_t = torch.tensor([speaker_idx], dtype=torch.long)
    s2_wh_wers: list[float] = []
    s2_w2v_wers: list[float] = []
    s1_mcds: list[float] = []
    s1_hfs: list[float] = []
    sample_items: list[dict[str, str]] = []

    if audio_out_dir is not None:
        audio_out_dir.mkdir(parents=True, exist_ok=True)

    n_syn = min(len(trials), max_synth_utts)
    for idx in range(n_syn):
        tr = trials[idx]
        lp12 = pred_phn_12_list[idx]
        lp50 = pred_phn_50_list[idx]
        pro50 = pred_pro_50_list[idx]

        # Mode S1-Dense (`50 Hz` frame-synchronous SAPPI -> `2-Step MeanFlow`)
        sap_s1 = logits_and_prosody_to_sappi_50hz(
            torch.from_numpy(lp50).unsqueeze(0),
            torch.from_numpy(pro50).unsqueeze(0),
        )
        pacer = DysarthricRefractoryPacer(max_stop_frames=4, max_speech_frames=7, max_sil_frames=4)
        paced_rows: list[Float32Array] = []
        for f_i in range(sap_s1.shape[1]):
            emit, row = pacer.step(sap_s1[0, f_i].numpy())
            if emit:
                paced_rows.append(row)
        sap_s1_use = (
            torch.from_numpy(np.stack(paced_rows, axis=0)).unsqueeze(0)
            if len(paced_rows) >= 8
            else sap_s1
        )
        with torch.no_grad():
            mel_s1 = (
                mf_cpu.sample_batch(
                    sap_s1_use,
                    noise_scale=noise_scale,
                    speaker_id=spk_t,
                    n_steps=2,
                    midpoint=0.55,
                )[0]
                .cpu()
                .numpy()
            )
        wav_s1 = vocos_space.decode_50hz_batch(mel_s1, is_normalized=True)
        s1_hfs.append(
            high_frequency_flux_sharpness(
                vocos_space.encode_waveform_50hz(wav_s1, normalize=False)
            )
        )

        if tr.mel_norm_50hz_f16 is not None:
            gt_wav = vocos_space.decode_50hz_batch(
                tr.mel_norm_50hz_f16.astype(np.float32), is_normalized=True
            )
            # Align length or resample envelope for fair MCD against participant voice
            mel_s1_full = (
                mf_cpu.sample_batch(
                    sap_s1,
                    noise_scale=noise_scale,
                    speaker_id=spk_t,
                    n_steps=2,
                    midpoint=0.55,
                )[0]
                .detach()
                .cpu()
                .numpy()
            )
            wav_s1_full = vocos_space.decode_50hz_batch(mel_s1_full, is_normalized=True)
            s1_mcds.append(mel_cepstral_distortion_db(gt_wav, wav_s1_full))
            if audio_out_dir is not None and idx < 6:
                save_wav_24k(audio_out_dir / f"{tag_prefix}_utt{idx:02d}_gt_human.wav", gt_wav)

        # Mode S2 (`WordCommit` + `CausalSAPPIProsodyPredictor` -> `v5 2-Step MeanFlow`)
        if vocab_prons:
            pred_w, pred_pron = _lexicon_best_word_from_logprobs(
                lp12, vocab_prons, lp50, ins_bonus=ins_bonus
            )
        else:
            pred_w = tr.text
            pred_pron = tuple(_ctc_greedy_decode(lp12, lp50)) or (1,)

        mean_f0 = float(np.mean(pro50[:, 0])) if len(pro50) > 0 else 0.0
        mean_en = float(np.mean(pro50[:, 1])) if len(pro50) > 0 else 0.3
        if prosody_predictor is not None and len(pred_pron) > 0:
            sap_s2_np, _ = prosody_predictor.synthesize_word_sappi(
                pred_pron,
                mean_f0=mean_f0,
                mean_en=mean_en,
                prepend_lead_in=True,
                is_final=True,
                label_smoothing=0.02,
            )
        else:
            f_ids = np.repeat(np.asarray(pred_pron or (1,), dtype=np.int64), 6)
            sap_s2_np = sappi_from_aligned_frame_phonemes(
                f_ids,
                np.zeros_like(f_ids, dtype=np.float32),
                np.full_like(f_ids, 0.35, dtype=np.float32),
                np.ones_like(f_ids, dtype=np.float32),
            )
        tail_sil = sappi_from_aligned_frame_phonemes(
            np.full((8,), B2T_SIL_ID, dtype=np.int64),
            np.zeros((8,), dtype=np.float32),
            np.full((8,), -1.5, dtype=np.float32),
            np.zeros((8,), dtype=np.float32),
        )
        sap_s2_full = torch.from_numpy(np.concatenate([sap_s2_np, tail_sil], axis=0)).unsqueeze(0)
        with torch.no_grad():
            mel_s2 = (
                mf_cpu.sample_batch(
                    sap_s2_full,
                    noise_scale=noise_scale,
                    speaker_id=spk_t,
                    n_steps=2,
                    midpoint=0.55,
                )[0]
                .cpu()
                .numpy()
            )
        wav_s2 = vocos_space.decode_50hz_batch(mel_s2, is_normalized=True)

        if audio_out_dir is not None and idx < 6:
            save_wav_24k(audio_out_dir / f"{tag_prefix}_utt{idx:02d}_s1_dense_2step.wav", wav_s1)
            save_wav_24k(audio_out_dir / f"{tag_prefix}_utt{idx:02d}_s2_commit_2step.wav", wav_s2)

        if dual_asr is not None and tr.dataset != "Dutch-iBIDS":
            hyp_w2v, hyp_wh = dual_asr.transcribe_both_24k(wav_s2)
            s2_w2v_wers.append(word_error_rate(tr.text, hyp_w2v))
            if hyp_wh is not None:
                s2_wh_wers.append(word_error_rate(tr.text, hyp_wh))
            if idx < 8:
                sample_items.append(
                    {
                        "ground_truth": tr.text,
                        "decoded_word": pred_w,
                        "v5_2step_whisper": hyp_wh or "",
                        "v5_2step_wav2vec2": hyp_w2v,
                    }
                )

    return {
        "num_eval_trials": len(trials),
        "raw_per": round(float(np.mean(pers)), 4) if pers else None,
        "decoded_text_wer": round(float(np.mean(text_wers)), 4) if text_wers else None,
        "active_frame_phn_acc": round(float(np.mean(frame_accs)), 4) if frame_accs else None,
        "cv_boundary_mae_ms": round(float(np.mean(cv_maes_ms)), 2) if cv_maes_ms else None,
        "vad_auroc": round(auroc, 4),
        "energy_pearson_r": round(float(np.mean(en_corrs)), 4) if en_corrs else 0.0,
        "mode_s1_mcd_db": round(float(np.mean(s1_mcds)), 3) if s1_mcds else None,
        "mode_s1_hf_sharpness": round(float(np.mean(s1_hfs)), 4) if s1_hfs else 0.0,
        "mode_s2_v5_2step_whisper_wer": (
            round(float(np.mean(s2_wh_wers)), 4) if s2_wh_wers else None
        ),
        "mode_s2_v5_2step_wav2vec2_wer": (
            round(float(np.mean(s2_w2v_wers)), 4) if s2_w2v_wers else None
        ),
        "samples": sample_items,
    }


def _collate_student_batch(
    trials: Sequence[IEEGSpeechTrial],
    device: torch.device,
    teacher_map: dict[str, tuple[Float32Array, Float32Array]] | None = None,
) -> dict[str, Any]:
    bsz = len(trials)
    n_c = int(trials[0].causal_50hz_f16.shape[1])
    max_t = max((int(t.causal_50hz_f16.shape[0]) // 4) * 4 for t in trials)
    max_t = max(8, max_t)

    x_np = np.zeros((bsz, max_t, n_c), dtype=np.float32)
    phn_np = np.full((bsz, max_t), -100, dtype=np.int64)
    pro_np = np.zeros((bsz, max_t, 3), dtype=np.float32)
    lens_np = np.zeros((bsz,), dtype=np.int64)
    ctc_list: list[Int64Array] = []
    ctc_lens: list[int] = []

    has_teach = teacher_map is not None and all(t.trial_id in teacher_map for t in trials)
    t_phn_np = np.zeros((bsz, max_t, B2T_NUM_PHONEMES), dtype=np.float32) if has_teach else None
    t_lat_np = np.zeros((bsz, max_t, 384), dtype=np.float32) if has_teach else None

    for i, tr in enumerate(trials):
        tu = min(max_t, (int(tr.causal_50hz_f16.shape[0]) // 4) * 4)
        tu = max(4, tu)
        x_np[i, :tu] = tr.causal_50hz_f16[:tu].astype(np.float32)
        phn_np[i, :tu] = tr.frame_phn_50hz[:tu]
        pro_np[i, :tu] = tr.prosody_50hz[:tu]
        lens_np[i] = tu
        c_seq = tr.phoneme_ids_ctc
        max_c = max(1, (tu // 4) - 1)
        c_trim = c_seq[:max_c]
        ctc_list.append(c_trim)
        ctc_lens.append(len(c_trim))
        if has_teach and teacher_map is not None and t_phn_np is not None and t_lat_np is not None:
            t_lat, t_phn = teacher_map[tr.trial_id]
            tl = min(tu, t_phn.shape[0])
            t_phn_np[i, :tl] = t_phn[:tl]
            t_lat_np[i, :tl] = t_lat[:tl]

    out: dict[str, Any] = {
        "x_50": torch.from_numpy(x_np).to(device),
        "frame_phn": torch.from_numpy(phn_np).to(device),
        "prosody": torch.from_numpy(pro_np).to(device),
        "lens_50": torch.from_numpy(lens_np).to(device),
        "ctc_cat": torch.from_numpy(np.concatenate(ctc_list, axis=0)).to(device),
        "ctc_lens": torch.tensor(ctc_lens, dtype=torch.long, device=device),
        "teacher_phn": torch.from_numpy(t_phn_np).to(device) if t_phn_np is not None else None,
        "teacher_lat": torch.from_numpy(t_lat_np).to(device) if t_lat_np is not None else None,
    }
    return out


def train_causal_student_on_suite(
    suite: IEEGDatasetSuite,
    device: torch.device,
    *,
    steps: int,
    batch_size: int,
    weights: DistillationLossWeights,
    teacher_map: dict[str, tuple[Float32Array, Float32Array]] | None = None,
    train_fraction: float = 1.0,
    seed: int = 2026,
) -> tuple[CausalDistilledIEEGStudent, dict[str, float]]:
    """Train strictly causal `CausalDistilledIEEGStudent` (from-scratch or UBM-distilled)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    cfg = CausalStudentConfig()
    student = CausalDistilledIEEGStudent(cfg).to(device)
    coords_t = torch.from_numpy(suite.student_coords_n4).to(device)

    n_tr_all = len(suite.train_trials)
    n_use = max(4, int(round(float(n_tr_all) * min(max(train_fraction, 0.05), 1.0))))
    tr_pool = suite.train_trials[:n_use]

    opt = torch.optim.AdamW(student.parameters(), lr=1.2e-3, weight_decay=1.5e-2, eps=1e-4)
    t0 = time.perf_counter()
    last_metrics: dict[str, float] = {}
    val_sup_w = DistillationLossWeights(kd_kl_weight=0.0, feat_cos_weight=0.0)
    best_val_loss = float("inf")
    best_sd: dict[str, torch.Tensor] | None = None
    val_chk = max(40, steps // 5)

    student.train()
    for step in range(1, steps + 1):
        prog = float(step) / float(max(1, steps))
        lr_mul = 0.08 + 0.46 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = 1.2e-3 * lr_mul

        bsz = min(batch_size, len(tr_pool))
        sel = rng.choice(len(tr_pool), size=bsz, replace=(len(tr_pool) < bsz))
        batch_trials = [tr_pool[int(i)] for i in sel]
        pk = _collate_student_batch(batch_trials, device=device, teacher_map=teacher_map)

        x_noisy = pk["x_50"] + 0.15 * torch.randn_like(pk["x_50"])
        out = student.forward_batch(x_noisy, channel_coords_nc=coords_t, modality_id=1)
        loss, last_metrics = compute_causal_distillation_loss(
            out,
            lens_50hz=pk["lens_50"],
            ctc_targets_1d=pk["ctc_cat"],
            ctc_target_lens=pk["ctc_lens"],
            frame_phn_50hz=pk["frame_phn"],
            prosody_tgt_50hz=pk["prosody"],
            teacher_phn_logits_50hz=pk["teacher_phn"],
            teacher_latent_50hz=pk["teacher_lat"],
            weights=weights,
        )
        opt.zero_grad(set_to_none=True)
        torch.autograd.backward(loss)
        nn.utils.clip_grad_norm_(student.parameters(), max_norm=2.0)
        opt.step()

        if suite.val_trials and (step % val_chk == 0 or step == steps):
            student.eval()
            v_losses: list[float] = []
            with torch.no_grad():
                for vs0 in range(0, min(64, len(suite.val_trials)), batch_size):
                    v_sl = suite.val_trials[vs0 : vs0 + batch_size]
                    v_pk = _collate_student_batch(v_sl, device=device, teacher_map=None)
                    v_out = student.forward_batch(
                        v_pk["x_50"], channel_coords_nc=coords_t, modality_id=1
                    )
                    v_l, _ = compute_causal_distillation_loss(
                        v_out,
                        lens_50hz=v_pk["lens_50"],
                        ctc_targets_1d=v_pk["ctc_cat"],
                        ctc_target_lens=v_pk["ctc_lens"],
                        frame_phn_50hz=v_pk["frame_phn"],
                        prosody_tgt_50hz=v_pk["prosody"],
                        weights=val_sup_w,
                    )
                    v_losses.append(float(v_l.item()))
            m_vl = float(np.mean(v_losses)) if v_losses else float("inf")
            if m_vl < best_val_loss:
                best_val_loss = m_vl
                best_sd = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
            student.train()

    if best_sd is not None:
        student.load_state_dict(best_sd)
    student.eval()
    last_metrics["train_wall_sec"] = round(time.perf_counter() - t0, 2)
    last_metrics["num_train_trials"] = float(len(tr_pool))
    return student, last_metrics


@torch.no_grad()
def predict_student_on_trials(
    student: CausalDistilledIEEGStudent,
    coords_n4: Float32Array,
    trials: Sequence[IEEGSpeechTrial],
    device: torch.device,
) -> tuple[list[Float32Array], list[Float32Array], list[Float32Array]]:
    student.eval()
    coords_t = torch.from_numpy(coords_n4).to(device)
    p12_list: list[Float32Array] = []
    p50_list: list[Float32Array] = []
    pro_list: list[Float32Array] = []
    for tr in trials:
        x_t = torch.from_numpy(tr.causal_50hz_f16.astype(np.float32)).unsqueeze(0).to(device)
        out = student.forward_batch(x_t, channel_coords_nc=coords_t, modality_id=1)
        p12_list.append(out.phn_logits_12_5hz[0].cpu().numpy().astype(np.float32))
        p50_list.append(out.phn_logits_50hz[0].cpu().numpy().astype(np.float32))
        pro_list.append(out.prosody_pred_50hz[0].cpu().numpy().astype(np.float32))
    return p12_list, p50_list, pro_list


def benchmark_causal_student_cpu_onnx_closed_loop(
    student: CausalDistilledIEEGStudent,
    suite: IEEGDatasetSuite,
    prior_bundle: PretrainedAudioPriorBundle,
    prosody_predictor: CausalSAPPIProsodyPredictor | None,
    paths: StoragePaths,
    export_dir: Path,
    max_trials: int = 12,
) -> dict[str, Any]:
    """Export single-core CPU ONNX student + `v5 2-Step MeanFlow` ONNX and measure real latency."""
    onnx_stu = StatefulONNXCausalIEEGStudent(
        copy.deepcopy(student).cpu().eval(),
        channel_coords_nc=suite.student_coords_n4,
        export_dir=export_dir,
        modality_id=1,
        ort_threads=1,
        force_reexport=True,
    )
    dense_mf = (
        PriorAnchoredDenseMeanFlowV5.from_pretrained_prior_bundle(
            prior_bundle, dense_in_dim=384, default_n_steps=2, midpoint=0.55
        )
        .cpu()
        .eval()
    )
    onnx_mf = StatefulONNXDenseMeanFlowV5(
        dense_mf, export_dir=export_dir, n_steps=2, ort_threads=2, force_reexport=True
    )
    vocos_space = VocosMelSpace(paths=paths, device="cpu", scaler=prior_bundle.mel_scaler)
    stream_vocos = StreamingVocosSynthesizer(vocos_space, history_vocos_frames=12, ort_threads=2)
    s1_bridge = FrameSyncSAPPIStream()

    # Warmup ORT arenas (5 steps) so cold-start JIT allocation does not inflate steady-state P99
    if suite.test_trials:
        w_frames = suite.test_trials[0].causal_50hz_f16.astype(np.float32)[:5]
        for wf in w_frames:
            ph50_w, pr50_w, _, _ = onnx_stu.step_20ms(wf)
            sap_w = np.zeros((45,), dtype=np.float32)
            sap_w[0] = 1.0
            mel_w = onnx_mf.step_sample(sap_w, dense_1d=None, noise_scale=0.15, speaker_idx=0)
            _ = stream_vocos.step_50hz(mel_w, is_normalized=True)
            _ = (ph50_w, pr50_w)

    # Verify zero future leakage (`+50.0` future perturbation -> `0.0` diff on prefix)
    stu_cpu = copy.deepcopy(student).cpu().eval()
    coords_cpu = torch.from_numpy(suite.student_coords_n4)
    x_clean = torch.randn(1, 40, suite.n_causal_channels)
    x_pert = x_clean.clone()
    x_pert[:, 20:, :] += 50.0
    with torch.no_grad():
        o_clean = stu_cpu.forward_batch(x_clean, channel_coords_nc=coords_cpu, modality_id=1)
        o_pert = stu_cpu.forward_batch(x_pert, channel_coords_nc=coords_cpu, modality_id=1)
    max_future_leak = float(
        (o_clean.phn_logits_50hz[:, :20] - o_pert.phn_logits_50hz[:, :20]).abs().max().item()
    )

    stu_step_ms: list[float] = []
    e2e_step_ms: list[float] = []
    rng_np = np.random.default_rng(2026)
    spk_f = int(prior_bundle.default_female_spk_idx)

    _ = prosody_predictor
    for tr in suite.test_trials[:max_trials]:
        onnx_stu.reset()
        onnx_mf.reset()
        stream_vocos.reset()
        s1_state = s1_bridge.init_state(batch_size=1, device="cpu")
        pacer = DysarthricRefractoryPacer(max_stop_frames=4, max_speech_frames=7, max_sil_frames=4)

        x_frames = tr.causal_50hz_f16.astype(np.float32)
        for t_i in range(x_frames.shape[0]):
            t0 = time.perf_counter()
            phn_50, pro_50, _cond_50, _phn_12 = onnx_stu.step_20ms(x_frames[t_i])
            t_stu = (time.perf_counter() - t0) * 1000.0
            stu_step_ms.append(t_stu)

            sap_t, _ = s1_bridge.step_50hz_refined(
                torch.from_numpy(phn_50).unsqueeze(0),
                torch.from_numpy(pro_50).unsqueeze(0),
                s1_state,
            )
            emit, sap_paced = pacer.step(sap_t[0].numpy())
            if emit:
                mel_100 = onnx_mf.step_sample(
                    sap_paced,
                    dense_1d=None,
                    noise_scale=0.15,
                    speaker_idx=spk_f,
                    rng=rng_np,
                )
                _ = stream_vocos.step_50hz(mel_100, is_normalized=True)
                e2e_step_ms.append((time.perf_counter() - t0) * 1000.0)

    p50_stu = float(np.median(stu_step_ms)) if stu_step_ms else 0.0
    p99_stu = float(np.percentile(stu_step_ms, 99)) if stu_step_ms else 0.0
    p50_compute = float(np.median(e2e_step_ms)) if e2e_step_ms else 0.0
    p99_compute = float(np.percentile(e2e_step_ms, 99)) if e2e_step_ms else 0.0
    return {
        "max_future_leak_abs": max_future_leak,
        "student_onnx_step_p50_ms": round(p50_stu, 3),
        "student_onnx_step_p99_ms": round(p99_stu, 3),
        "full_2step_vocos_compute_p50_ms": round(p50_compute, 3),
        "full_2step_vocos_compute_p99_ms": round(p99_compute, 3),
        "estimated_mode_s1_e2e_p50_ms": round(20.0 + p50_compute, 2),
        "within_35ms_realtime_budget": bool((20.0 + p50_compute) <= 35.0),
    }


def evaluate_student_rapid_calibration(
    base_student: CausalDistilledIEEGStudent,
    coords_n4: Float32Array,
    calib_trials: Sequence[IEEGSpeechTrial],
    eval_trials: Sequence[IEEGSpeechTrial],
    *,
    vocab_prons: Sequence[tuple[str, tuple[int, ...]]],
    prior_bundle: PretrainedAudioPriorBundle,
    prosody_predictor: CausalSAPPIProsodyPredictor | None,
    vocos_space: VocosMelSpace,
    dual_asr: DualASREvaluator | None,
    device: torch.device,
    calib_steps: int = 150,
    budgets: tuple[int, ...] = (10, 25),
    ins_bonus: float = 0.85,
) -> dict[str, Any]:
    """Evaluate `0-Shot` and `10 / 25`-trial lightweight (<0.25% params) calibration."""
    if not eval_trials:
        return {"available": False}
    spk_m = int(prior_bundle.default_male_spk_idx)

    p12_0, p50_0, pro_0 = predict_student_on_trials(base_student, coords_n4, eval_trials, device)
    res: dict[str, Any] = {
        "available": True,
        "zero_shot": synthesize_and_score_predictions(
            eval_trials,
            p12_0,
            p50_0,
            pro_0,
            vocab_prons=vocab_prons,
            prior_bundle=prior_bundle,
            prosody_predictor=prosody_predictor,
            vocos_space=vocos_space,
            dual_asr=dual_asr,
            speaker_idx=spk_m,
            max_synth_utts=12,
            ins_bonus=ins_bonus,
        ),
    }

    coords_t = torch.from_numpy(coords_n4).to(device)
    for n_cal in budgets:
        if len(calib_trials) < n_cal:
            continue
        cal_slice = calib_trials[:n_cal]
        stu_cal = copy.deepcopy(base_student).to(device)
        cal_params = stu_cal.enable_subject_calibration(n_channels=coords_n4.shape[0], rank=16)
        opt_c = torch.optim.AdamW(cal_params, lr=2.0e-3, weight_decay=1e-3, eps=1e-4)
        rng_c = np.random.default_rng(7000 + n_cal)
        t_c0 = time.perf_counter()
        stu_cal.train()
        for blk in stu_cal.backbone.blocks:
            blk.eval()

        w_cal = DistillationLossWeights(kd_kl_weight=0.0, feat_cos_weight=0.0)
        for st in range(1, calib_steps + 1):
            prog = float(st) / float(max(1, calib_steps))
            for pg in opt_c.param_groups:
                pg["lr"] = 2.0e-3 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
            bsz = min(8, len(cal_slice))
            picks = rng_c.choice(len(cal_slice), size=bsz, replace=False)
            pk = _collate_student_batch([cal_slice[int(i)] for i in picks], device=device)
            out_c = stu_cal.forward_batch(pk["x_50"], channel_coords_nc=coords_t, modality_id=1)
            loss_c, _ = compute_causal_distillation_loss(
                out_c,
                lens_50hz=pk["lens_50"],
                ctc_targets_1d=pk["ctc_cat"],
                ctc_target_lens=pk["ctc_lens"],
                frame_phn_50hz=pk["frame_phn"],
                prosody_tgt_50hz=pk["prosody"],
                weights=w_cal,
            )
            opt_c.zero_grad(set_to_none=True)
            torch.autograd.backward(loss_c)
            nn.utils.clip_grad_norm_(cal_params, 2.0)
            opt_c.step()

        p12_c, p50_c, pro_c = predict_student_on_trials(stu_cal, coords_n4, eval_trials, device)
        m_c = synthesize_and_score_predictions(
            eval_trials,
            p12_c,
            p50_c,
            pro_c,
            vocab_prons=vocab_prons,
            prior_bundle=prior_bundle,
            prosody_predictor=prosody_predictor,
            vocos_space=vocos_space,
            dual_asr=dual_asr,
            speaker_idx=spk_m,
            max_synth_utts=12,
            ins_bonus=ins_bonus,
        )
        m_c["calib_wall_sec"] = round(time.perf_counter() - t_c0, 2)
        m_c["trainable_param_count"] = int(sum(p.numel() for p in cal_params))
        res[f"{n_cal}_trials"] = m_c
    return res


def invoke_ubm_teacher_worker(
    ubm_python: Path,
    worker_script: Path,
    *,
    suite_cache_dir: Path,
    out_teacher_dir: Path,
    ubm_sizes: Sequence[str],
    primary_size: str,
    probe_steps: int,
    lora_steps: int,
    batch_size: int,
) -> dict[str, Any]:
    """Run `.venv_ubm` subprocess to fine-tune `Universal Brain` & export teacher caches."""
    out_teacher_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(ubm_python),
        str(worker_script),
        "--suite-cache-dir",
        str(suite_cache_dir),
        "--out-dir",
        str(out_teacher_dir),
        "--sizes",
        *list(ubm_sizes),
        "--primary-size",
        primary_size,
        "--probe-steps",
        str(probe_steps),
        "--lora-steps",
        str(lora_steps),
        "--batch-size",
        str(batch_size),
    ]
    print(f"[UBM Worker] Launching: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)
    summary_p = out_teacher_dir / "ubm_worker_summary.json"
    result: dict[str, Any] = json.loads(summary_p.read_text(encoding="utf-8"))
    return result


def load_teacher_cache_and_eval_stage_a(
    suite: IEEGDatasetSuite,
    teacher_dir: Path,
    *,
    vocab_prons: Sequence[tuple[str, tuple[int, ...]]],
    prior_bundle: PretrainedAudioPriorBundle,
    prosody_predictor: CausalSAPPIProsodyPredictor | None,
    vocos_space: VocosMelSpace,
    dual_asr: DualASREvaluator | None,
    audio_out_dir: Path,
    max_synth_utts: int = 24,
    noise_scale: float = 0.15,
) -> tuple[dict[str, tuple[Float32Array, Float32Array]], dict[str, Any]]:
    """Load `.venv_ubm` `train` teacher targets + score Stage A (`Frozen` & `LoRA`) via `v5`."""
    train_npz = np.load(teacher_dir / "train_teacher_targets.npz", allow_pickle=False)
    teacher_map: dict[str, tuple[Float32Array, Float32Array]] = {}
    for tr in suite.train_trials:
        k_lat = f"{tr.trial_id}__lat"
        k_phn = f"{tr.trial_id}__phn"
        if k_lat in train_npz and k_phn in train_npz:
            teacher_map[tr.trial_id] = (
                np.asarray(train_npz[k_lat], dtype=np.float32),
                np.asarray(train_npz[k_phn], dtype=np.float32),
            )

    worker_meta = json.loads((teacher_dir / "ubm_worker_summary.json").read_text(encoding="utf-8"))
    stage_a_eval: dict[str, Any] = {"worker_telemetry": worker_meta, "models": {}}
    spk_f = int(prior_bundle.default_female_spk_idx)

    for pred_file in sorted(teacher_dir.glob("test_preds_*.npz")):
        tag = pred_file.stem.removeprefix("test_preds_")
        val_file = teacher_dir / f"val_preds_{tag}.npz"
        ins_b_a = 0.85
        if val_file.exists() and suite.val_trials and vocab_prons:
            zv = np.load(val_file, allow_pickle=False)
            vp12_a = [
                np.asarray(zv[f"{tr.trial_id}__p12"], dtype=np.float32) for tr in suite.val_trials
            ]
            vp50_a = [
                np.asarray(zv[f"{tr.trial_id}__p50"], dtype=np.float32) for tr in suite.val_trials
            ]
            ins_b_a = calibrate_ins_bonus_on_val(suite.val_trials, vp12_a, vp50_a, vocab_prons)
        z = np.load(pred_file, allow_pickle=False)
        p12 = [np.asarray(z[f"{tr.trial_id}__p12"], dtype=np.float32) for tr in suite.test_trials]
        p50 = [np.asarray(z[f"{tr.trial_id}__p50"], dtype=np.float32) for tr in suite.test_trials]
        pro = [np.asarray(z[f"{tr.trial_id}__pro"], dtype=np.float32) for tr in suite.test_trials]
        stage_a_eval["models"][tag] = synthesize_and_score_predictions(
            suite.test_trials,
            p12,
            p50,
            pro,
            vocab_prons=vocab_prons,
            prior_bundle=prior_bundle,
            prosody_predictor=prosody_predictor,
            vocos_space=vocos_space,
            dual_asr=dual_asr,
            speaker_idx=spk_f,
            max_synth_utts=max_synth_utts,
            noise_scale=noise_scale,
            audio_out_dir=audio_out_dir / f"stageA_{tag}",
            tag_prefix=tag,
            ins_bonus=ins_b_a,
        )
    return teacher_map, stage_a_eval


def run_suite_full_comparison_with_val_tuning(
    suite: IEEGDatasetSuite,
    suite_cache_dir: Path,
    *,
    ubm_python: Path,
    worker_script: Path,
    prior_bundle: PretrainedAudioPriorBundle,
    prosody_predictor: CausalSAPPIProsodyPredictor | None,
    paths: StoragePaths,
    device: torch.device,
    schedule: UBMPipelineSchedule,
    enable_whisper: bool = True,
    smoke: bool = False,
) -> tuple[dict[str, Any], DistillationLossWeights]:
    """Run Stage A (`UBM`), tune Stage B causal distillation strictly on `val`, & benchmark ONNX."""
    ns = "v5_ubm_ieeg_smoke" if smoke else "v5_ubm_ieeg"
    tc_ns = "ubm_teacher_caches_smoke" if smoke else "ubm_teacher_caches"
    out_root = paths.outputs_dir / ns / suite.suite_name
    out_root.mkdir(parents=True, exist_ok=True)
    ckpt_root = paths.checkpoints_dir / ns / suite.suite_name
    ckpt_root.mkdir(parents=True, exist_ok=True)
    teacher_dir = paths.processed_dir / tc_ns / suite.suite_name

    vocos_space = VocosMelSpace(paths=paths, device="cpu", scaler=prior_bundle.mel_scaler)
    dual_asr = DualASREvaluator(paths=paths, device=device, enable_whisper=enable_whisper)
    vocab_prons = (
        build_vocab_pronunciations(suite.lexicon_words) if suite.dataset != "Dutch-iBIDS" else []
    )
    spk_f = int(prior_bundle.default_female_spk_idx)

    # 1. Stage A: Fine-tune `Universal Brain` in `.venv_ubm` & export `train`-only teacher targets
    invoke_ubm_teacher_worker(
        ubm_python,
        worker_script,
        suite_cache_dir=suite_cache_dir,
        out_teacher_dir=teacher_dir,
        ubm_sizes=schedule.ubm_sizes,
        primary_size=schedule.primary_teacher_size,
        probe_steps=schedule.ubm_probe_steps,
        lora_steps=schedule.ubm_lora_steps,
        batch_size=schedule.batch_size,
    )
    teacher_map, stage_a_report = load_teacher_cache_and_eval_stage_a(
        suite,
        teacher_dir,
        vocab_prons=vocab_prons,
        prior_bundle=prior_bundle,
        prosody_predictor=prosody_predictor,
        vocos_space=vocos_space,
        dual_asr=dual_asr,
        audio_out_dir=out_root / "audio",
        max_synth_utts=schedule.max_synth_utts,
        noise_scale=schedule.noise_scale,
    )

    # 2. Stage B Baseline: Strictly Causal Student trained From-Scratch (NO `Universal Brain`)
    scratch_weights = DistillationLossWeights(kd_kl_weight=0.0, feat_cos_weight=0.0)
    stu_scratch, scratch_tr_meta = train_causal_student_on_suite(
        suite,
        device=device,
        steps=schedule.student_steps,
        batch_size=schedule.batch_size,
        weights=scratch_weights,
        teacher_map=None,
    )
    svp12, svp50, _ = predict_student_on_trials(
        stu_scratch, suite.student_coords_n4, suite.val_trials, device
    )
    scratch_ins_b = calibrate_ins_bonus_on_val(suite.val_trials, svp12, svp50, vocab_prons)
    sp12, sp50, spro = predict_student_on_trials(
        stu_scratch, suite.student_coords_n4, suite.test_trials, device
    )
    scratch_test_eval = synthesize_and_score_predictions(
        suite.test_trials,
        sp12,
        sp50,
        spro,
        vocab_prons=vocab_prons,
        prior_bundle=prior_bundle,
        prosody_predictor=prosody_predictor,
        vocos_space=vocos_space,
        dual_asr=dual_asr,
        speaker_idx=spk_f,
        max_synth_utts=schedule.max_synth_utts,
        noise_scale=schedule.noise_scale,
        audio_out_dir=out_root / "audio" / "stageB_from_scratch",
        tag_prefix="scratch",
        ins_bonus=scratch_ins_b,
    )

    # Low-Data (`25%` train budget) From-Scratch vs UBM-Distilled comparison
    stu_scratch_25, _ = train_causal_student_on_suite(
        suite,
        device=device,
        steps=max(400, schedule.student_steps // 2),
        batch_size=schedule.batch_size,
        weights=scratch_weights,
        teacher_map=None,
        train_fraction=0.25,
    )
    s25_12, s25_50, s25_pro = predict_student_on_trials(
        stu_scratch_25, suite.student_coords_n4, suite.test_trials, device
    )
    scratch_25pct_eval = synthesize_and_score_predictions(
        suite.test_trials,
        s25_12,
        s25_50,
        s25_pro,
        vocab_prons=vocab_prons,
        prior_bundle=prior_bundle,
        prosody_predictor=prosody_predictor,
        vocos_space=vocos_space,
        dual_asr=None,
        speaker_idx=spk_f,
        max_synth_utts=8,
        noise_scale=schedule.noise_scale,
        ins_bonus=scratch_ins_b,
    )

    # 3. Validation-Only Hyperparameter Tuning for Stage B Causal Distillation (`0.0` test peeking!)
    candidate_grids = (
        DistillationLossWeights(kd_temperature=1.5, kd_kl_weight=0.55, feat_cos_weight=0.35),
        DistillationLossWeights(kd_temperature=2.0, kd_kl_weight=0.75, feat_cos_weight=0.50),
        DistillationLossWeights(kd_temperature=2.5, kd_kl_weight=0.95, feat_cos_weight=0.60),
    )
    val_tuning_log: list[dict[str, Any]] = []
    best_student: CausalDistilledIEEGStudent | None = None
    best_weights = candidate_grids[1]
    best_ins_bonus = 0.85
    best_val_objective = 1.0e9

    for g_idx, cand_w in enumerate(candidate_grids):
        stu_cand, tr_m = train_causal_student_on_suite(
            suite,
            device=device,
            steps=schedule.student_steps,
            batch_size=schedule.batch_size,
            weights=cand_w,
            teacher_map=teacher_map,
            seed=2026 + g_idx * 17,
        )
        vp12, vp50, vpro = predict_student_on_trials(
            stu_cand, suite.student_coords_n4, suite.val_trials, device
        )
        cand_ins_b = calibrate_ins_bonus_on_val(suite.val_trials, vp12, vp50, vocab_prons)
        val_m = synthesize_and_score_predictions(
            suite.val_trials,
            vp12,
            vp50,
            vpro,
            vocab_prons=vocab_prons,
            prior_bundle=prior_bundle,
            prosody_predictor=prosody_predictor,
            vocos_space=vocos_space,
            dual_asr=None,
            speaker_idx=spk_f,
            max_synth_utts=8,
            noise_scale=schedule.noise_scale,
            ins_bonus=cand_ins_b,
        )
        val_per = float(val_m["raw_per"]) if val_m["raw_per"] is not None else 1.0
        val_wer = (
            float(val_m["decoded_text_wer"]) if val_m["decoded_text_wer"] is not None else val_per
        )
        val_auroc = float(val_m["vad_auroc"])
        # Composite validation minimization score (strictly on `val`)
        obj = 0.55 * val_wer + 0.45 * val_per - 0.25 * val_auroc
        val_tuning_log.append(
            {
                "grid_idx": g_idx,
                "kd_temperature": cand_w.kd_temperature,
                "kd_kl_weight": cand_w.kd_kl_weight,
                "feat_cos_weight": cand_w.feat_cos_weight,
                "val_raw_per": val_per,
                "val_text_wer": val_wer,
                "val_vad_auroc": val_auroc,
                "val_objective": round(obj, 4),
                "train_loss_total": tr_m.get("loss_total", 0.0),
            }
        )
        print(
            f"  [Val Tuning {suite.suite_name}] grid={g_idx} (T={cand_w.kd_temperature}, "
            f"kl={cand_w.kd_kl_weight}) -> val_PER={val_per:.4f}, val_WER={val_wer:.4f}, "
            f"val_AUROC={val_auroc:.4f}",
            flush=True,
        )
        if obj < best_val_objective or best_student is None:
            best_val_objective = obj
            best_student = stu_cand
            best_weights = cand_w
            best_ins_bonus = cand_ins_b

    assert best_student is not None
    torch.save(
        {
            "suite_name": suite.suite_name,
            "cfg": best_student.cfg,
            "best_distill_weights": best_weights,
            "state_dict": best_student.cpu().state_dict(),
        },
        ckpt_root / "best_causal_distilled_student.pt",
    )
    best_student = best_student.to(device)

    # Low-Data (`25%`) UBM-Distilled Student with tuned weights
    stu_distill_25, _ = train_causal_student_on_suite(
        suite,
        device=device,
        steps=max(400, schedule.student_steps // 2),
        batch_size=schedule.batch_size,
        weights=best_weights,
        teacher_map=teacher_map,
        train_fraction=0.25,
    )
    d25_12, d25_50, d25_pro = predict_student_on_trials(
        stu_distill_25, suite.student_coords_n4, suite.test_trials, device
    )
    distill_25pct_eval = synthesize_and_score_predictions(
        suite.test_trials,
        d25_12,
        d25_50,
        d25_pro,
        vocab_prons=vocab_prons,
        prior_bundle=prior_bundle,
        prosody_predictor=prosody_predictor,
        vocos_space=vocos_space,
        dual_asr=None,
        speaker_idx=spk_f,
        max_synth_utts=8,
        noise_scale=schedule.noise_scale,
        ins_bonus=best_ins_bonus,
    )

    # 4. Locked Test Evaluation + Single-Core CPU ONNX `< 35 ms` Benchmark + +17m Chronic Drift
    dp12, dp50, dpro = predict_student_on_trials(
        best_student, suite.student_coords_n4, suite.test_trials, device
    )
    distilled_test_eval = synthesize_and_score_predictions(
        suite.test_trials,
        dp12,
        dp50,
        dpro,
        vocab_prons=vocab_prons,
        prior_bundle=prior_bundle,
        prosody_predictor=prosody_predictor,
        vocos_space=vocos_space,
        dual_asr=dual_asr,
        speaker_idx=spk_f,
        max_synth_utts=schedule.max_synth_utts,
        noise_scale=schedule.noise_scale,
        audio_out_dir=out_root / "audio" / "stageB_ubm_distilled_causal",
        tag_prefix="distilled_causal",
        ins_bonus=best_ins_bonus,
    )

    onnx_bench = benchmark_causal_student_cpu_onnx_closed_loop(
        best_student,
        suite=suite,
        prior_bundle=prior_bundle,
        prosody_predictor=prosody_predictor,
        paths=paths,
        export_dir=paths.models_dir / "onnx_v5_ubm_ieeg" / suite.suite_name,
    )

    drift_report: dict[str, Any] = {"available": False}
    if suite.drift_eval_trials:
        drift_report = {
            "from_scratch_student": evaluate_student_rapid_calibration(
                stu_scratch,
                suite.student_coords_n4,
                suite.drift_calib_trials,
                suite.drift_eval_trials,
                vocab_prons=vocab_prons,
                prior_bundle=prior_bundle,
                prosody_predictor=prosody_predictor,
                vocos_space=vocos_space,
                dual_asr=dual_asr,
                device=device,
                calib_steps=schedule.calib_steps,
                ins_bonus=scratch_ins_b,
            ),
            "ubm_distilled_student": evaluate_student_rapid_calibration(
                best_student,
                suite.student_coords_n4,
                suite.drift_calib_trials,
                suite.drift_eval_trials,
                vocab_prons=vocab_prons,
                prior_bundle=prior_bundle,
                prosody_predictor=prosody_predictor,
                vocos_space=vocos_space,
                dual_asr=dual_asr,
                device=device,
                calib_steps=schedule.calib_steps,
                ins_bonus=best_ins_bonus,
            ),
        }

    suite_report: dict[str, Any] = {
        "suite_name": suite.suite_name,
        "dataset": suite.dataset,
        "subject_id": suite.subject_id,
        "n_raw_channels": suite.n_raw_channels,
        "n_causal_channels": suite.n_causal_channels,
        "split_counts": {
            "train": len(suite.train_trials),
            "val": len(suite.val_trials),
            "test": len(suite.test_trials),
            "drift_calib": len(suite.drift_calib_trials),
            "drift_eval": len(suite.drift_eval_trials),
        },
        "stage_a_universal_brain_upper_bound": stage_a_report,
        "stage_b_causal_from_scratch_100pct": {
            "train_meta": scratch_tr_meta,
            "test_eval": scratch_test_eval,
        },
        "stage_b_validation_tuning_grid": val_tuning_log,
        "stage_b_selected_distill_weights": {
            "kd_temperature": best_weights.kd_temperature,
            "kd_kl_weight": best_weights.kd_kl_weight,
            "feat_cos_weight": best_weights.feat_cos_weight,
        },
        "stage_b_causal_ubm_distilled_100pct": distilled_test_eval,
        "low_data_25pct_efficiency": {
            "from_scratch_25pct": scratch_25pct_eval,
            "ubm_distilled_25pct": distill_25pct_eval,
        },
        "cpu_onnx_realtime_closed_loop": onnx_bench,
        "chronic_17month_drift_calibration": drift_report,
    }
    (out_root / "suite_report.json").write_text(
        json.dumps(suite_report, indent=2) + "\n", encoding="utf-8"
    )
    return suite_report, best_weights


def run_dutch_cross_subject_v5_ubm_benchmark(
    dutch_suites: dict[str, IEEGDatasetSuite],
    dutch_cache_root: Path,
    *,
    ubm_python: Path,
    worker_script: Path,
    prior_bundle: PretrainedAudioPriorBundle,
    prosody_predictor: CausalSAPPIProsodyPredictor | None,
    paths: StoragePaths,
    device: torch.device,
    schedule: UBMPipelineSchedule,
    tuned_weights: DistillationLossWeights,
    smoke: bool = False,
) -> dict[str, Any]:
    """Cross-subject 3D-sEEG pretraining on Held-In brains -> `0/10/30`-word unseen brains."""
    ns = "v5_ubm_ieeg_smoke" if smoke else "v5_ubm_ieeg"
    tc_ns = "ubm_teacher_caches_smoke" if smoke else "ubm_teacher_caches"
    held_in_ids = [sid for sid in sorted(dutch_suites) if sid not in DUTCH_HELDOUT_IDS]
    held_out_ids = [sid for sid in DUTCH_HELDOUT_IDS if sid in dutch_suites]
    out_root = paths.outputs_dir / ns / "dutch10_cross_subject_v5"
    out_root.mkdir(parents=True, exist_ok=True)
    vocos_space = VocosMelSpace(paths=paths, device="cpu", scaler=prior_bundle.mel_scaler)

    # 1. Extract UBM teacher targets on each Held-In subject's `train` split ONLY
    held_in_teachers: dict[str, tuple[Float32Array, Float32Array]] = {}
    for sid in held_in_ids:
        t_dir = paths.processed_dir / tc_ns / f"dutch_{sid}"
        invoke_ubm_teacher_worker(
            ubm_python,
            worker_script,
            suite_cache_dir=dutch_cache_root / sid,
            out_teacher_dir=t_dir,
            ubm_sizes=(schedule.primary_teacher_size,),
            primary_size=schedule.primary_teacher_size,
            probe_steps=min(schedule.ubm_probe_steps, max(40, schedule.ubm_probe_steps // 2)),
            lora_steps=min(schedule.ubm_lora_steps, max(40, schedule.ubm_lora_steps // 2)),
            batch_size=schedule.batch_size,
        )
        z_tr = np.load(t_dir / "train_teacher_targets.npz", allow_pickle=False)
        for tr in dutch_suites[sid].train_trials:
            k_lat = f"{tr.trial_id}__lat"
            k_phn = f"{tr.trial_id}__phn"
            if k_lat in z_tr and k_phn in z_tr:
                held_in_teachers[tr.trial_id] = (
                    np.asarray(z_tr[k_lat], dtype=np.float32),
                    np.asarray(z_tr[k_phn], dtype=np.float32),
                )

    def _train_multi_subject_student(use_teacher: bool, seed: int) -> CausalDistilledIEEGStudent:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        stu = CausalDistilledIEEGStudent(CausalStudentConfig()).to(device)
        opt = torch.optim.AdamW(stu.parameters(), lr=1.1e-3, weight_decay=1.5e-2, eps=1e-4)
        w_use = (
            tuned_weights
            if use_teacher
            else DistillationLossWeights(kd_kl_weight=0.0, feat_cos_weight=0.0)
        )
        stu.train()
        for st in range(1, schedule.cross_subject_steps + 1):
            prog = float(st) / float(max(1, schedule.cross_subject_steps))
            for pg in opt.param_groups:
                pg["lr"] = 1.1e-3 * (0.08 + 0.46 * (1.0 + math.cos(math.pi * prog)))
            sid = held_in_ids[int(rng.integers(0, len(held_in_ids)))]
            s_suite = dutch_suites[sid]
            coords_t = torch.from_numpy(s_suite.student_coords_n4).to(device)
            bsz = min(schedule.batch_size, len(s_suite.train_trials))
            picks = rng.choice(len(s_suite.train_trials), size=bsz, replace=False)
            pk = _collate_student_batch(
                [s_suite.train_trials[int(i)] for i in picks],
                device=device,
                teacher_map=held_in_teachers if use_teacher else None,
            )
            out = stu.forward_batch(
                pk["x_50"] + 0.12 * torch.randn_like(pk["x_50"]),
                channel_coords_nc=coords_t,
                modality_id=1,
            )
            loss, _ = compute_causal_distillation_loss(
                out,
                lens_50hz=pk["lens_50"],
                ctc_targets_1d=pk["ctc_cat"],
                ctc_target_lens=pk["ctc_lens"],
                frame_phn_50hz=pk["frame_phn"],
                prosody_tgt_50hz=pk["prosody"],
                teacher_phn_logits_50hz=pk["teacher_phn"],
                teacher_latent_50hz=pk["teacher_lat"],
                weights=w_use,
            )
            opt.zero_grad(set_to_none=True)
            torch.autograd.backward(loss)
            nn.utils.clip_grad_norm_(stu.parameters(), 2.0)
            opt.step()
        return stu.eval()

    stu_scratch_multi = _train_multi_subject_student(use_teacher=False, seed=3100)
    stu_distill_multi = _train_multi_subject_student(use_teacher=True, seed=3200)
    dutch_ckpt_dir = paths.checkpoints_dir / ns / "dutch10_cross_subject_v5"
    dutch_ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "suite_name": "dutch10_cross_subject_v5",
            "held_in_subjects": held_in_ids,
            "cfg": stu_distill_multi.cfg,
            "best_distill_weights": tuned_weights,
            "state_dict": stu_distill_multi.cpu().state_dict(),
        },
        dutch_ckpt_dir / "best_causal_distilled_student.pt",
    )
    stu_distill_multi = stu_distill_multi.to(device)

    unseen_results: dict[str, Any] = {}
    for sid in held_out_ids:
        u_suite = dutch_suites[sid]
        # Also evaluate UBM direct probe/LoRA on unseen brain (`10 / 30` words vs full train)
        t_dir_u = paths.processed_dir / tc_ns / f"dutch_unseen_{sid}"
        invoke_ubm_teacher_worker(
            ubm_python,
            worker_script,
            suite_cache_dir=dutch_cache_root / sid,
            out_teacher_dir=t_dir_u,
            ubm_sizes=(schedule.primary_teacher_size,),
            primary_size=schedule.primary_teacher_size,
            probe_steps=schedule.ubm_probe_steps,
            lora_steps=schedule.ubm_lora_steps,
            batch_size=schedule.batch_size,
        )
        _, stage_a_u = load_teacher_cache_and_eval_stage_a(
            u_suite,
            t_dir_u,
            vocab_prons=[],
            prior_bundle=prior_bundle,
            prosody_predictor=prosody_predictor,
            vocos_space=vocos_space,
            dual_asr=None,
            audio_out_dir=out_root / "audio" / sid,
            max_synth_utts=12,
            noise_scale=schedule.noise_scale,
        )

        unseen_results[sid] = {
            "n_raw_contacts": u_suite.n_raw_channels,
            "n_causal_channels": u_suite.n_causal_channels,
            "stage_a_ubm_direct": stage_a_u,
            "causal_cross_subject_from_scratch": evaluate_student_rapid_calibration(
                stu_scratch_multi,
                u_suite.student_coords_n4,
                u_suite.train_trials,
                u_suite.test_trials,
                vocab_prons=[],
                prior_bundle=prior_bundle,
                prosody_predictor=prosody_predictor,
                vocos_space=vocos_space,
                dual_asr=None,
                device=device,
                calib_steps=schedule.calib_steps,
                budgets=(10, 30),
            ),
            "causal_cross_subject_ubm_distilled": evaluate_student_rapid_calibration(
                stu_distill_multi,
                u_suite.student_coords_n4,
                u_suite.train_trials,
                u_suite.test_trials,
                vocab_prons=[],
                prior_bundle=prior_bundle,
                prosody_predictor=prosody_predictor,
                vocos_space=vocos_space,
                dual_asr=None,
                device=device,
                calib_steps=schedule.calib_steps,
                budgets=(10, 30),
            ),
        }

    report = {
        "held_in_subjects": held_in_ids,
        "held_out_unseen_subjects": held_out_ids,
        "acoustic_prior": "v5_libritts_r_100h_160spk_2step_meanflow_frozen",
        "unseen_brain_evaluations": unseen_results,
    }
    (out_root / "dutch10_cross_subject_v5_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def run_phase1_and_phase2_pipeline(
    paths: StoragePaths,
    *,
    ubm_python: Path,
    worker_script: Path,
    phase: str = "all",
    smoke: bool = False,
    schedule: UBMPipelineSchedule | None = None,
) -> dict[str, Any]:
    """Execute Phase 1 (`Angrick + Dutch10` + Val Tuning) and/or Phase 2 (`Bouchard 256-ch`)."""
    sched = schedule or (
        UBMPipelineSchedule(
            student_steps=120,
            cross_subject_steps=120,
            ubm_probe_steps=60,
            ubm_lora_steps=60,
            calib_steps=30,
            batch_size=8,
            ubm_sizes=("tiny",),
            primary_teacher_size="tiny",
            max_synth_utts=4,
        )
        if smoke
        else UBMPipelineSchedule()
    )
    dev = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")

    prior_bundle, prosody_pred = load_frozen_v5_voice_stack(paths)
    mel_judge_p = paths.checkpoints_dir / "v5_audio_prior_100h" / "mel_phoneme_judge.pt"
    mel_judge: MelPhonemeIntelligibilityHead | None = None
    if mel_judge_p.exists():
        jb = torch.load(mel_judge_p, map_location="cpu", weights_only=False)
        mel_judge = MelPhonemeIntelligibilityHead(hidden_dim=int(jb.get("hidden_dim", 256)))
        mel_judge.load_state_dict(jb["state_dict"], strict=False)
        mel_judge.eval()

    ns = "v5_ubm_ieeg_smoke" if smoke else "v5_ubm_ieeg"
    out_summary_dir = paths.outputs_dir / ns
    out_summary_dir.mkdir(parents=True, exist_ok=True)
    tuned_weights_p = out_summary_dir / "phase1_tuned_distill_weights.json"
    tuned_weights = DistillationLossWeights()
    if tuned_weights_p.exists():
        tw_d = json.loads(tuned_weights_p.read_text(encoding="utf-8"))
        tuned_weights = DistillationLossWeights(
            kd_temperature=float(tw_d["kd_temperature"]),
            kd_kl_weight=float(tw_d["kd_kl_weight"]),
            feat_cos_weight=float(tw_d["feat_cos_weight"]),
        )

    master_report: dict[str, Any] = {
        "acoustic_prior_locked": (
            "TYTYZhu/NeuroFlow-Voice-v5 (LibriTTS-R 100h, 160-spk 2-Step MeanFlow)"
        ),
        "device": str(dev),
        "smoke": smoke,
    }

    if phase in ("phase1", "all"):
        angrick_suites = build_or_load_angrick2025_suites(
            paths, prior_bundle.mel_scaler, smoke=smoke
        )
        ang_50_cache = paths.processed_dir / (
            "ubm_angrick_50words_smoke" if smoke else "ubm_angrick_50words"
        )
        ang_ng_cache = paths.processed_dir / (
            "ubm_angrick_ngsls_smoke" if smoke else "ubm_angrick_ngsls"
        )
        rep_50w, tuned_weights = run_suite_full_comparison_with_val_tuning(
            angrick_suites["angrick_50words"],
            ang_50_cache,
            ubm_python=ubm_python,
            worker_script=worker_script,
            prior_bundle=prior_bundle,
            prosody_predictor=prosody_pred,
            paths=paths,
            device=dev,
            schedule=sched,
            enable_whisper=not smoke,
            smoke=smoke,
        )
        tuned_weights_p.write_text(
            json.dumps(
                {
                    "kd_temperature": tuned_weights.kd_temperature,
                    "kd_kl_weight": tuned_weights.kd_kl_weight,
                    "feat_cos_weight": tuned_weights.feat_cos_weight,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        rep_ngsls, _ = run_suite_full_comparison_with_val_tuning(
            angrick_suites["angrick_ngsls_openvocab"],
            ang_ng_cache,
            ubm_python=ubm_python,
            worker_script=worker_script,
            prior_bundle=prior_bundle,
            prosody_predictor=prosody_pred,
            paths=paths,
            device=dev,
            schedule=sched,
            enable_whisper=not smoke,
            smoke=smoke,
        )

        dutch_suites = build_or_load_dutch10_v5_suites(
            paths, prior_bundle.mel_scaler, mel_judge, smoke=smoke
        )
        dutch_cache_root = paths.processed_dir / (
            "ubm_dutch10_v5_smoke" if smoke else "ubm_dutch10_v5"
        )
        rep_dutch = run_dutch_cross_subject_v5_ubm_benchmark(
            dutch_suites,
            dutch_cache_root,
            ubm_python=ubm_python,
            worker_script=worker_script,
            prior_bundle=prior_bundle,
            prosody_predictor=prosody_pred,
            paths=paths,
            device=dev,
            schedule=sched,
            tuned_weights=tuned_weights,
            smoke=smoke,
        )
        master_report["phase1"] = {
            "angrick2025_50words_and_17m_drift": rep_50w,
            "angrick2025_ngsls_700w_openvocab": rep_ngsls,
            "dutch10_3d_seeg_cross_subject_v5": rep_dutch,
            "phase1_locked_distill_weights": {
                "kd_temperature": tuned_weights.kd_temperature,
                "kd_kl_weight": tuned_weights.kd_kl_weight,
                "feat_cos_weight": tuned_weights.feat_cos_weight,
            },
        }
        (out_summary_dir / "phase1_report.json").write_text(
            json.dumps(master_report["phase1"], indent=2) + "\n", encoding="utf-8"
        )

    if phase == "phase2" and (out_summary_dir / "phase1_report.json").exists():
        master_report["phase1"] = json.loads(
            (out_summary_dir / "phase1_report.json").read_text(encoding="utf-8")
        )

    if phase in ("phase2", "all"):
        bouchard_subjects = ("EC2",) if smoke else ("EC2", "GP31")
        b_cache_root = paths.processed_dir / (
            "ubm_bouchard2013_smoke" if smoke else "ubm_bouchard2013"
        )
        b_reports: dict[str, Any] = {}
        # Use Phase 1 tuned teacher sizes (`small` + `base`) on 256-ch vSMC ECoG!
        p2_sched = UBMPipelineSchedule(
            student_steps=sched.student_steps,
            cross_subject_steps=sched.cross_subject_steps,
            ubm_probe_steps=sched.ubm_probe_steps,
            ubm_lora_steps=sched.ubm_lora_steps,
            calib_steps=sched.calib_steps,
            batch_size=sched.batch_size,
            ubm_sizes=("small", "base") if not smoke else ("tiny",),
            primary_teacher_size="base" if not smoke else "tiny",
            max_synth_utts=sched.max_synth_utts,
            noise_scale=sched.noise_scale,
        )
        for sid in bouchard_subjects:
            saved_rep_p = out_summary_dir / f"bouchard_{sid}" / "suite_report.json"
            if not smoke and saved_rep_p.exists():
                print(
                    f"[Bouchard2013 {sid}] Reusing completed suite_report.json: {saved_rep_p}",
                    flush=True,
                )
                b_reports[sid] = json.loads(saved_rep_p.read_text(encoding="utf-8"))
                continue
            b_single = build_or_load_bouchard2013_suites(
                paths, subjects=(sid,), smoke=smoke, cleanup_raw_nwb=True
            )
            rep_b, _ = run_suite_full_comparison_with_val_tuning(
                b_single[sid],
                b_cache_root / sid,
                ubm_python=ubm_python,
                worker_script=worker_script,
                prior_bundle=prior_bundle,
                prosody_predictor=prosody_pred,
                paths=paths,
                device=dev,
                schedule=p2_sched,
                enable_whisper=False,  # isolated CV syllables scored by PER, WER, & C->V MAE
                smoke=smoke,
            )
            b_reports[sid] = rep_b
            del b_single
            gc.collect()
        master_report["phase2_bouchard2013_256ch_ecog"] = b_reports
        (out_summary_dir / "phase2_report.json").write_text(
            json.dumps(b_reports, indent=2) + "\n", encoding="utf-8"
        )

    (out_summary_dir / "v5_ubm_clinical_ieeg_master_report.json").write_text(
        json.dumps(master_report, indent=2) + "\n", encoding="utf-8"
    )
    return master_report
