"""End-to-End Orchestration for `NeuroFlow-Voice v5` (`Plan A` · Milestones A1–A5).

Integrates:
  - A1 & A2: Isolated `LibriTTS-R 100h` 160-speaker `hidden=512` `2-Step MeanFlow` +
    Differentiable Acoustic Intelligibility Loss;
  - A3: Cross-word stateful `CausalSAPPIProsodyPredictor` + Stage 3A `Mode S2` joint fine-tuning;
  - A4: Two-Anchor Strictly Causal Prospective `T15` (`B2V25 + B2T25`) Dual-Rate Co-Training
    with `SharedAnchorDualCorpusReadIn` + expanded zero-leakage 3-layer `CausalWordLM`;
  - A5: `20 ms` `FrameSyncSAPPIStream` fix + Stage 3B `Mode S1-Dense` gated-LoRA bridge tuning
    + fused `2-Step` CPU ONNX export + Dual-ASR (`Whisper-small.en` + `Wav2Vec2-Base-960h`)
    evaluation + held-out `t15_day195` rapid calibration.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import nn

from neuroflow.acoustic_prior import PretrainedAudioPriorBundle
from neuroflow.acoustic_prior.libritts_sappi import LibriTTSSAPPIStore
from neuroflow.config import StoragePaths
from neuroflow.dsp import TrainSplitScaler
from neuroflow.eval import (
    DualASREvaluator,
    high_frequency_flux_sharpness,
    mel_cepstral_distortion_db,
    phoneme_error_rate,
    save_wav_24k,
    word_error_rate,
)
from neuroflow.frontend import sample_span_mask
from neuroflow.longitudinal import LongitudinalB2TStore, LoRAResidualSessionReadIn
from neuroflow.sappi import (
    B2T_SIL_ID,
    CausalSAPPIProsodyPredictor,
    DysarthricRefractoryPacer,
    FrameSyncSAPPIStream,
    StreamingCTCPrefixBeamDecoder,
    WordCommitSAPPIStream,
    sappi_from_aligned_frame_phonemes,
    train_or_load_prosody_predictor,
)
from neuroflow.v4_b2v.b2v25_store import B2V25TriModalStore, augment_b2v25_neural_batch
from neuroflow.v4_b2v.onnx_export import StatefulONNXTriModalFrontend
from neuroflow.v4_b2v.train_v4_pipeline import (
    _collate_b2v25_batch,
    evaluate_trimodal_frontend,
)
from neuroflow.v4_b2v.trimodal_frontend import TriModalB2VFrontend, TriModalFrontendConfig
from neuroflow.v5_plan_a.gated_lora_meanflow import (
    PriorAnchoredDenseMeanFlowV5,
    StatefulONNXDenseMeanFlowV5,
)
from neuroflow.v5_plan_a.intelligibility_loss import (
    AcousticIntelligibilityLossBundle,
    DifferentiableVocosDecoder,
    IntelligibilityLossWeights,
    MelPhonemeIntelligibilityHead,
)
from neuroflow.v5_plan_a.joint_finetune import (
    Stage3AConfig,
    Stage3BConfig,
    joint_finetune_s1_neural_bridge,
    joint_finetune_s2_acoustic_bridge,
)
from neuroflow.v5_plan_a.joint_t15_corpus import (
    JointT15CoTrainPool,
    ProspectiveAnchor,
    SharedAnchorDualCorpusReadIn,
    align_b2t25_to_b2v25_channels,
    build_causal_joint_t15_pool,
    train_or_load_v5_joint_beam_lm,
)
from neuroflow.v5_plan_a.prior_100h_trainer import select_balanced_speakers
from neuroflow.vocoder import StreamingVocosSynthesizer, VocosMelSpace

Float32Array = npt.NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class V5PlanASchedule:
    """Configurable step schedule (`full` Colab L4/A100 GPU vs `--smoke` verification)."""

    stage1_cotrain_steps: int = 16000
    b2t_cotrain_ratio: float = 0.45  # probability of paired `50 Hz` B2T25 step per iteration
    stage3a_steps: int = 4000
    stage3b_steps: int = 2000
    prosody_base_steps: int = 2400
    lm_steps: int = 1800
    batch_size: int = 24
    eval_every: int = 1000
    calib_steps_day195: int = 220


def _cuda_bf16_ctx(dev: torch.device) -> AbstractContextManager[Any]:
    if dev.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def train_or_load_v5_dual_corpus_frontend(
    b2v_store: B2V25TriModalStore,
    pool: JointT15CoTrainPool,
    paths: StoragePaths,
    device: torch.device,
    schedule: V5PlanASchedule,
    d_model: int = 512,
    n_layers: int = 8,
    n_heads: int = 8,
    force_retrain: bool = False,
    on_stage_complete: Callable[[str], None] | None = None,
) -> tuple[TriModalB2VFrontend, dict[str, Any]]:
    """Milestone A4: Dual-Rate (`100 Hz B2V25 + 50 Hz B2T25`) Same-Brain Co-Training."""
    ckpt_dir = paths.checkpoints_dir / "v5_b2voice25"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    fe_ckpt = ckpt_dir / f"v5_trimodal_frontend_{pool.anchor}.pt"

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    fe_cfg = TriModalFrontendConfig(
        in_features=512,
        num_sessions=pool.total_sessions,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        num_rvq_codebooks=b2v_store.rvq_tokenizer.num_codebooks,
        rvq_vocab_size=b2v_store.rvq_tokenizer.codebook_size,
        cond_dim=384 if d_model >= 384 else 192,
    )
    read_in = SharedAnchorDualCorpusReadIn(
        in_features=512,
        num_sessions=pool.total_sessions,
        rank=64,
        input_dropout=fe_cfg.input_dropout,
    )
    fe = TriModalB2VFrontend(fe_cfg, read_in=read_in).to(device)
    fe.bind_rvq_tokenizer(b2v_store.rvq_tokenizer)

    if fe_ckpt.exists() and not force_retrain:
        blob = torch.load(fe_ckpt, map_location=device, weights_only=False)
        saved_cfg = blob.get("cfg")
        if isinstance(saved_cfg, TriModalFrontendConfig) and saved_cfg != fe_cfg:
            read_in = SharedAnchorDualCorpusReadIn(
                in_features=saved_cfg.in_features,
                num_sessions=saved_cfg.num_sessions,
                rank=64,
                input_dropout=saved_cfg.input_dropout,
            )
            fe = TriModalB2VFrontend(saved_cfg, read_in=read_in).to(device)
            fe.bind_rvq_tokenizer(b2v_store.rvq_tokenizer)
        fe.load_state_dict(blob["state_dict"])
        tel = dict(blob.get("telemetry", {}))
        print(f"[v5 Stage 1] Loaded cached dual-corpus frontend -> {fe_ckpt}", flush=True)
        return fe.eval(), tel

    t0 = time.perf_counter()
    rng = np.random.default_rng(5026)
    ctc_fn = nn.CTCLoss(blank=0, zero_infinity=True)

    lr_backbone = 6.0e-4 if d_model >= 512 else 1.2e-3
    lr_readin = 1.2e-3 if d_model >= 512 else 1.6e-3
    readin_ids = {id(p) for p in fe.read_in.parameters()}
    opt = torch.optim.AdamW(
        [
            {
                "params": [p for p in fe.parameters() if id(p) not in readin_ids],
                "lr": lr_backbone,
                "weight_decay": 1e-3,
            },
            {"params": list(fe.read_in.parameters()), "lr": lr_readin, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.999),
        eps=1e-4,
    )

    tr_b2v = pool.b2v_train_trials
    s1_buckets: list[tuple[int, list[int]]] = [
        (1280, [i for i, t in enumerate(tr_b2v) if t.neural_100hz_f16.shape[0] <= 1280]),
        (1664, [i for i, t in enumerate(tr_b2v) if 1280 < t.neural_100hz_f16.shape[0] <= 1664]),
        (2176, [i for i, t in enumerate(tr_b2v) if 1664 < t.neural_100hz_f16.shape[0] <= 2176]),
        (2816, [i for i, t in enumerate(tr_b2v) if 2176 < t.neural_100hz_f16.shape[0] <= 2816]),
        (3840, [i for i, t in enumerate(tr_b2v) if t.neural_100hz_f16.shape[0] > 2816]),
    ]
    s1_buckets = [(bl, idxs) for bl, idxs in s1_buckets if idxs]
    s1_probs = np.array([float(len(idxs)) for _, idxs in s1_buckets], dtype=np.float64)
    s1_probs /= np.sum(s1_probs)

    tr_b2t = pool.b2t_train_trials
    b2t_buckets: list[tuple[int, list[int]]] = []
    b2t_probs = np.zeros((0,), dtype=np.float64)
    if tr_b2t:
        b2t_buckets = [
            (576, [i for i, t in enumerate(tr_b2t) if t.neural_f16.shape[0] <= 576]),
            (768, [i for i, t in enumerate(tr_b2t) if 576 < t.neural_f16.shape[0] <= 768]),
            (960, [i for i, t in enumerate(tr_b2t) if 768 < t.neural_f16.shape[0] <= 960]),
            (1280, [i for i, t in enumerate(tr_b2t) if 960 < t.neural_f16.shape[0] <= 1280]),
            (1728, [i for i, t in enumerate(tr_b2t) if t.neural_f16.shape[0] > 1280]),
        ]
        b2t_buckets = [(bl, idxs) for bl, idxs in b2t_buckets if idxs]
        if b2t_buckets:
            b2t_probs = np.array([float(len(idxs)) for _, idxs in b2t_buckets], dtype=np.float64)
            b2t_probs /= np.sum(b2t_probs)

    def _compute_b2t_cotrain_loss() -> torch.Tensor:
        bc = int(rng.choice(len(b2t_buckets), p=b2t_probs))
        b_50, b_pool = b2t_buckets[bc]
        bsz_b = min(schedule.batch_size, len(b_pool))
        picks = rng.choice(b_pool, size=bsz_b, replace=(len(b_pool) < bsz_b))
        items = [tr_b2t[int(i)] for i in picks]

        x_50 = torch.zeros((bsz_b, b_50, 512), dtype=torch.float32)
        lens_p: list[int] = []
        sess_ids: list[int] = []
        y_parts: list[np.ndarray] = []
        y_lens: list[int] = []
        for idx, it in enumerate(items):
            n50 = min(b_50, (int(it.neural_f16.shape[0]) // 4) * 4)
            aligned_50 = align_b2t25_to_b2v25_channels(it.neural_f16[:n50].astype(np.float32))
            x_50[idx, :n50] = torch.from_numpy(aligned_50)
            np_len = max(2, n50 // 4)
            lens_p.append(np_len)
            sess_ids.append(pool.b2t_session_to_idx[it.session_name])
            tgt = it.target_ids[: max(1, np_len - 1)]
            y_parts.append(tgt)
            y_lens.append(int(tgt.shape[0]))

        x_clean_50 = x_50.to(device)
        d_idx = torch.tensor(sess_ids, dtype=torch.long, device=device)
        offset = 0.20 * torch.randn((bsz_b, 1, 512), device=device)
        x_noisy_50 = x_clean_50 + 0.55 * torch.randn_like(x_clean_50) + offset
        out_b2t = fe.forward_batch_50hz(x_noisy_50, d_idx)

        lp_tbc = F.log_softmax(out_b2t.phn_logits_12_5hz.float(), dim=-1).transpose(0, 1)
        if device.type == "cuda":
            l_ctc = ctc_fn(
                lp_tbc,
                torch.from_numpy(np.concatenate(y_parts).astype(np.int64)).to(device),
                torch.tensor(lens_p, dtype=torch.long, device=device),
                torch.tensor(y_lens, dtype=torch.long, device=device),
            )
        else:
            l_ctc = ctc_fn(
                lp_tbc.cpu(),
                torch.from_numpy(np.concatenate(y_parts).astype(np.int64)),
                torch.tensor(lens_p, dtype=torch.long),
                torch.tensor(y_lens, dtype=torch.long),
            ).to(device)

        # Light longitudinal Masked Neural Span SSL regularizer across all `B2T25` days
        n_p = b_50 // 4
        valid_p = torch.arange(n_p, device=device).unsqueeze(0) < torch.tensor(
            lens_p, dtype=torch.long, device=device
        ).unsqueeze(1)
        span_m = sample_span_mask(bsz_b, n_p, mask_prob=0.18, span_len=3, device=device) & valid_p
        l_ssl = x_clean_50.new_zeros(())
        if torch.any(span_m):
            x_100_c = x_clean_50.unsqueeze(2).expand(-1, -1, 2, -1).reshape(bsz_b, b_50 * 2, 512)
            l_ssl = fe.compute_masked_ssl_loss_100hz(x_100_c, d_idx, out_b2t.hidden_12_5hz, span_m)
        cotrain_loss: torch.Tensor = l_ctc + 0.20 * l_ssl
        return cotrain_loss

    warmup = min(300, max(20, schedule.stage1_cotrain_steps // 20))
    best_score = -1e9
    best_state: dict[str, torch.Tensor] | None = None
    b2t_steps_used = 0
    fe.train()

    for step in range(1, schedule.stage1_cotrain_steps + 1):
        if step <= warmup:
            lr_mult = float(step) / float(warmup)
        else:
            prog = float(step - warmup) / float(max(1, schedule.stage1_cotrain_steps - warmup))
            lr_mult = 0.10 + 0.45 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = lr_backbone * lr_mult
        opt.param_groups[1]["lr"] = lr_readin * lr_mult

        bc_i = int(rng.choice(len(s1_buckets), p=s1_probs))
        b_cap, b_pool = s1_buckets[bc_i]
        bsz_cur = min(schedule.batch_size, len(b_pool))
        picks = rng.choice(b_pool, size=bsz_cur, replace=(len(b_pool) < bsz_cur))
        pack = _collate_b2v25_batch(
            [tr_b2v[int(i)] for i in picks],
            device=device,
            max_bins_100hz=b_cap,
            sess_name_to_idx=pool.b2v_session_to_idx,
        )
        x_clean = pack["x_100"]
        x_noisy = augment_b2v25_neural_batch(x_clean)

        opt.zero_grad(set_to_none=True)
        with _cuda_bf16_ctx(device):
            loss_b2v, m_dict = fe.compute_trimodal_loss(
                x_noisy_100_btc=x_noisy,
                x_clean_100_btc=x_clean,
                session_idx=pack["sess_idx"],
                in_lens_100=pack["lens_100"],
                target_lpc20_100_btd=pack["y_lpc_100"],
                target_rvq_50_btk=pack["y_rvq_50"],
                target_frame_phn_50_bt=pack["y_fphn_50"],
                target_prosody_50_bt3=pack["y_pro_50"],
                target_ctc_ids_cat=pack["ctc_cat"],
                target_ctc_lens=pack["ctc_lens"],
                ssl_weight=0.10,
            )

        # Backward B2V25 immediately before B2T25 forward to halve peak CUDA VRAM on 22 GB L4
        torch.autograd.backward(loss_b2v.float())
        del loss_b2v
        if b2t_buckets and float(rng.random()) < schedule.b2t_cotrain_ratio:
            with _cuda_bf16_ctx(device):
                l_b2t = _compute_b2t_cotrain_loss()
            torch.autograd.backward(0.65 * l_b2t.float())
            del l_b2t
            b2t_steps_used += 1

        nn.utils.clip_grad_norm_(fe.parameters(), 4.0)
        opt.step()

        if step % schedule.eval_every == 0 or step == schedule.stage1_cotrain_steps or step == 1:
            val_m = (
                evaluate_trimodal_frontend(
                    fe,
                    b2v_store.val_trials,
                    device=device,
                    sess_name_to_idx=pool.b2v_session_to_idx,
                )
                if b2v_store.val_trials
                else evaluate_trimodal_frontend(
                    fe,
                    tr_b2v[:16],
                    device=device,
                    sess_name_to_idx=pool.b2v_session_to_idx,
                )
            )
            score = (1.0 - val_m["raw_per"]) + 0.5 * val_m["lpc20_r"]
            if score > best_score and step >= warmup:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in fe.state_dict().items()}
            print(
                f"  [v5 Stage 1 ({pool.anchor})] step {step}/{schedule.stage1_cotrain_steps} | "
                f"b2v={m_dict['loss_total']:.3f} | b2t_steps={b2t_steps_used} | "
                f"val_per={val_m['raw_per']:.2%}, lpc_r={val_m['lpc20_r']:.3f}",
                flush=True,
            )

    if best_state is not None:
        fe.load_state_dict(best_state)
    fe.eval()
    test_m = evaluate_trimodal_frontend(
        fe,
        b2v_store.test_trials or b2v_store.val_trials,
        device=device,
        sess_name_to_idx=pool.b2v_session_to_idx,
    )
    telemetry: dict[str, Any] = {
        "anchor": pool.anchor,
        "wall_sec": round(time.perf_counter() - t0, 2),
        "b2t_paired_steps": b2t_steps_used,
        "firewall": dataclasses.asdict(pool.firewall_report),
        "test_metrics": test_m,
    }
    torch.save(
        {"state_dict": fe.state_dict(), "cfg": fe_cfg, "telemetry": telemetry},
        fe_ckpt,
    )
    if on_stage_complete is not None:
        on_stage_complete(f"v5_stage1_frontend_{pool.anchor}")
    return fe.eval(), telemetry


def _select_golden_speakers_for_s2(
    mf_s2: nn.Module,
    pros_pred: CausalSAPPIProsodyPredictor,
    lt_store: LibriTTSSAPPIStore,
    prior_bundle: PretrainedAudioPriorBundle,
    vocos_dev: VocosMelSpace,
    paths: StoragePaths,
    device: torch.device,
) -> tuple[int, int, dict[str, Any]]:
    """Select robust golden Female & Male anchors on `val_utts` under stateful WordCommit + DualASR.

    Includes Stage A1/A2's prior default voices alongside F0-centered candidates and scores them
    strictly on `val_utts` with actual `synthesize_word_sappi_stateful` (`noise_scale=0.15`).
    """
    from neuroflow.flow.causal_flow import OneStepMeanFlowHead

    val_norm = [
        u
        for u in lt_store.val_utts
        if 120 <= int(u.frame_phn_50hz.shape[0]) <= 360 and len(u.text.split()) >= 5
    ][:8]
    if (
        len(val_norm) < 4
        or prior_bundle.num_speakers < 8
        or not isinstance(mf_s2, OneStepMeanFlowHead)
    ):
        return (
            int(prior_bundle.default_female_spk_idx),
            int(prior_bundle.default_male_spk_idx),
            {},
        )

    f0_map = prior_bundle.speaker_median_f0_hz
    def_f = int(prior_bundle.default_female_spk_idx)
    def_m = int(prior_bundle.default_male_spk_idx)
    f_cands_raw = sorted(
        [s for s, hz in f0_map.items() if 185.0 <= hz <= 238.0],
        key=lambda s: abs(f0_map[s] - 210.0),
    )[:9]
    m_cands_raw = sorted(
        [s for s, hz in f0_map.items() if 100.0 <= hz <= 140.0],
        key=lambda s: abs(f0_map[s] - 118.0),
    )[:9]
    f_cands = [def_f] + [s for s in f_cands_raw if s != def_f]
    m_cands = [def_m] + [s for s in m_cands_raw if s != def_m]

    dual_asr = DualASREvaluator(paths=paths, device=device, enable_whisper=True)
    mf_eval = mf_s2.to(device).eval()
    pros_eval = pros_pred.cpu().eval()

    # Precompute `WordCommit` stateful `ProsodyPredictor` SAPPI across the 8 `val` sentences
    val_saps: list[tuple[str, torch.Tensor]] = []
    with torch.no_grad():
        for u in val_norm:
            ph = np.asarray(u.frame_phn_50hz, dtype=np.int64)
            words_phns: list[list[int]] = []
            cur_w: list[int] = []
            prev_p = -1
            for pid in ph.tolist():
                if pid == prev_p:
                    continue
                prev_p = pid
                if 0 < pid < B2T_SIL_ID:
                    cur_w.append(pid)
                elif cur_w:
                    words_phns.append(cur_w)
                    cur_w = []
            if cur_w:
                words_phns.append(cur_w)
            if not words_phns:
                continue
            st_p = pros_eval.init_streaming_state()
            chunks_p: list[Float32Array] = []
            for wi, pids in enumerate(words_phns):
                s50, _ = pros_eval.synthesize_word_sappi_stateful(
                    pids, state=st_p, is_final=(wi == len(words_phns) - 1)
                )
                if s50.shape[0] > 0:
                    chunks_p.append(s50)
            if chunks_p:
                sap_cat = np.concatenate(chunks_p, axis=0)
                val_saps.append((u.text, torch.from_numpy(sap_cat).unsqueeze(0).to(device)))

    def _pick_best(cands: list[int], tag: str) -> tuple[int, float, float]:
        best_s = cands[0]
        best_score = 1e9
        best_w2v = 1.0
        best_wh = 1.0
        for s_idx in cands:
            w2_l: list[float] = []
            wh_l: list[float] = []
            spk_t = torch.tensor([s_idx], dtype=torch.long, device=device)
            with torch.no_grad():
                for u_i, (txt, sap_p) in enumerate(val_saps):
                    torch.manual_seed(5400 + u_i)
                    mel = (
                        mf_eval.sample_batch(
                            sap_p, noise_scale=0.15, speaker_id=spk_t, n_steps=2, midpoint=0.55
                        )[0]
                        .float()
                        .cpu()
                        .numpy()
                    )
                    wav = vocos_dev.decode_50hz_batch(mel, is_normalized=True)
                    hw, hwh = dual_asr.transcribe_both_24k(wav)
                    w2_l.append(word_error_rate(txt, hw))
                    if hwh is not None:
                        wh_l.append(word_error_rate(txt, hwh))
            mw = float(np.mean(w2_l))
            mwh = float(np.mean(wh_l)) if wh_l else mw
            sc = 0.5 * mw + 0.5 * mwh
            if sc < best_score:
                best_score, best_s, best_w2v, best_wh = sc, s_idx, mw, mwh
        print(
            f"  [v5 Stage 3A Golden {tag}] spk={best_s} (id={prior_bundle.speaker_ids[best_s]}, "
            f"f0={f0_map.get(best_s, 0.0):.1f} Hz) | val WordCommit(ns=0.15) "
            f"W2V={best_w2v:.2%}, WH={best_wh:.2%}",
            flush=True,
        )
        return best_s, best_w2v, best_wh

    gf, fw2, fwh = _pick_best(f_cands, "Female")
    gm, mw2, mwh = _pick_best(m_cands, "Male")
    return (
        gf,
        gm,
        {
            "val_wordcommit_selected": True,
            "golden_female_spk_idx": gf,
            "golden_female_id": prior_bundle.speaker_ids[gf],
            "golden_female_val_w2v": round(fw2, 4),
            "golden_female_val_wh": round(fwh, 4),
            "golden_male_spk_idx": gm,
            "golden_male_id": prior_bundle.speaker_ids[gm],
            "golden_male_val_w2v": round(mw2, 4),
            "golden_male_val_wh": round(mwh, 4),
        },
    )


def run_v5_training_and_joint_finetune(
    b2v_store: B2V25TriModalStore,
    prior_bundle: PretrainedAudioPriorBundle,
    mel_judge: MelPhonemeIntelligibilityHead | None,
    lt_store: LibriTTSSAPPIStore | None,
    paths: StoragePaths,
    device: torch.device,
    schedule: V5PlanASchedule,
    b2t_store: LongitudinalB2TStore | None = None,
    anchor: ProspectiveAnchor = "prospective_day195",
    d_model: int = 512,
    n_layers: int = 8,
    n_heads: int = 8,
    force_retrain: bool = False,
    on_stage_complete: Callable[[str], None] | None = None,
) -> tuple[
    TriModalB2VFrontend,
    PriorAnchoredDenseMeanFlowV5,
    CausalSAPPIProsodyPredictor | None,
    StreamingCTCPrefixBeamDecoder,
    JointT15CoTrainPool,
    dict[str, Any],
]:
    """Run full `v5 Plan A` training: A3 (Stage 3A) + A4 (Dual-Corpus) + A5 (Stage 3B)."""
    ckpt_dir = paths.checkpoints_dir / "v5_b2voice25"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    telemetry: dict[str, Any] = {"anchor": anchor}

    # 1. Build strictly causal, text-deduplicated same-brain pool (also excluding 2025 drift evals)
    drift_forbidden: list[str] = []
    if b2t_store is not None:
        for pack in b2t_store.future_drift_packs:
            drift_forbidden.extend(
                t.sentence_text
                for t in (*pack.calib_pool_unscaled, *pack.heldout_test_unscaled)
                if t.sentence_text
            )
    pool = build_causal_joint_t15_pool(
        b2v_store=b2v_store,
        b2t_store=b2t_store,
        anchor=anchor,
        extra_forbidden_texts=drift_forbidden,
    )
    telemetry["firewall"] = dataclasses.asdict(pool.firewall_report)

    # 2. Train/load Milestone A4 Dual-Rate Frontend + Expanded Zero-Leakage CausalWordLM
    fe, s1_tel = train_or_load_v5_dual_corpus_frontend(
        b2v_store=b2v_store,
        pool=pool,
        paths=paths,
        device=device,
        schedule=schedule,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        force_retrain=force_retrain,
        on_stage_complete=on_stage_complete,
    )
    telemetry["stage1_cotrain"] = s1_tel

    beam_dec = train_or_load_v5_joint_beam_lm(
        train_sentences=pool.lm_train_sentences,
        paths=paths,
        anchor=anchor,
        device=device,
        steps=schedule.lm_steps,
        force_retrain=force_retrain,
    )
    if on_stage_complete is not None:
        on_stage_complete(f"v5_causal_word_lm_{pool.anchor}")

    # 3. Build IntelligibilityLossBundle for Stage 3A & Stage 3B
    vocos_dev = VocosMelSpace(paths=paths, device=device, scaler=prior_bundle.mel_scaler)
    diff_vocos = DifferentiableVocosDecoder.from_vocos_space(vocos_dev).to(device)
    intel_bundle = AcousticIntelligibilityLossBundle(
        weights=IntelligibilityLossWeights(
            mel_phn_ce=0.25, mel_phn_ctc=0.15, mr_stft=0.20, whisper_enc_feat=0.0
        ),
        mel_judge=mel_judge.to(device) if mel_judge is not None else None,
        diff_vocos=diff_vocos,
    )

    # 4. Stage 3A: Mode S2 Joint Fine-Tuning (`StatefulProsodyPredictor <-> 2-Step MeanFlow`)
    s3a_ckpt = ckpt_dir / "v5_stage3a_s2_joint_bridge.pt"
    mf_s2 = copy.deepcopy(prior_bundle.meanflow_a).to(device)
    pros_pred: CausalSAPPIProsodyPredictor | None = None
    golden_f_idx = int(prior_bundle.default_female_spk_idx)
    golden_m_idx = int(prior_bundle.default_male_spk_idx)

    if s3a_ckpt.exists() and not force_retrain:
        blob3a = torch.load(s3a_ckpt, map_location="cpu", weights_only=False)
        mf_s2.load_state_dict(blob3a["meanflow_state_dict"])
        if "prosody_state_dict" in blob3a and "prosody_cfg" in blob3a:
            pros_pred = CausalSAPPIProsodyPredictor(blob3a["prosody_cfg"])
            pros_pred.load_state_dict(blob3a["prosody_state_dict"])
            pros_pred.eval()
        s3a_loaded_tel = dict(blob3a.get("telemetry", {}))
        if (
            not s3a_loaded_tel.get("val_wordcommit_selected")
            and lt_store is not None
            and pros_pred is not None
            and schedule.stage3a_steps >= 500
        ):
            golden_f_idx, golden_m_idx, spk_info = _select_golden_speakers_for_s2(
                mf_s2=mf_s2,
                pros_pred=pros_pred,
                lt_store=lt_store,
                prior_bundle=prior_bundle,
                vocos_dev=vocos_dev,
                paths=paths,
                device=device,
            )
            s3a_loaded_tel.update(spk_info)
            blob3a["telemetry"] = s3a_loaded_tel
            torch.save(blob3a, s3a_ckpt)
            if on_stage_complete is not None:
                on_stage_complete("v5_stage3a_s2_joint")
        else:
            golden_f_idx = int(s3a_loaded_tel.get("golden_female_spk_idx", golden_f_idx))
            golden_m_idx = int(s3a_loaded_tel.get("golden_male_spk_idx", golden_m_idx))
        telemetry["stage3a_s2_joint"] = s3a_loaded_tel
        print(
            f"[v5 Stage 3A] Loaded cached S2 joint bridge -> {s3a_ckpt} "
            f"(golden F={golden_f_idx}, M={golden_m_idx})",
            flush=True,
        )
    elif lt_store is not None and schedule.stage3a_steps > 0:
        pros_ckpt_100h = (
            paths.checkpoints_dir / "v5_audio_prior_100h" / "v5_prosody_predictor_100h.pt"
        )
        pros_pred = train_or_load_prosody_predictor(
            lt_store,
            paths=paths,
            device=device,
            steps=schedule.prosody_base_steps,
            force_retrain=force_retrain,
            ckpt_path=pros_ckpt_100h,
        )
        if on_stage_complete is not None:
            on_stage_complete("v5_prosody_predictor_100h")
        # Map `lt_store` speaker IDs to `prior_bundle` active speaker indices
        spk_id_to_bundle = {sid: idx for idx, sid in enumerate(prior_bundle.speaker_ids)}
        spk_old_to_new: dict[int, int] = {}
        for old_idx, sid in enumerate(lt_store.speaker_ids):
            if sid in spk_id_to_bundle:
                spk_old_to_new[old_idx] = spk_id_to_bundle[sid]
        if not spk_old_to_new:
            raw_f0 = {i: 165.0 for i in range(lt_store.num_speakers)}
            spk_old_to_new, _, _ = select_balanced_speakers(
                lt_store, raw_f0, max_speakers=prior_bundle.num_speakers
            )

        s3a_tel: dict[str, Any] = dict(
            joint_finetune_s2_acoustic_bridge(
                prosody_predictor=pros_pred,
                meanflow_head=mf_s2,
                train_utts=lt_store.train_utts,
                spk_old_to_new=spk_old_to_new,
                device=device,
                cfg=Stage3AConfig(
                    steps=schedule.stage3a_steps,
                    batch_size=min(24, schedule.batch_size),
                    n_steps=2,
                ),
                intel_bundle=intel_bundle,
            )
        )
        if schedule.stage3a_steps >= 500:
            golden_f_idx, golden_m_idx, spk_info = _select_golden_speakers_for_s2(
                mf_s2=mf_s2,
                pros_pred=pros_pred,
                lt_store=lt_store,
                prior_bundle=prior_bundle,
                vocos_dev=vocos_dev,
                paths=paths,
                device=device,
            )
            s3a_tel.update(spk_info)
        telemetry["stage3a_s2_joint"] = s3a_tel
        torch.save(
            {
                "meanflow_state_dict": mf_s2.cpu().state_dict(),
                "prosody_cfg": pros_pred.cfg,
                "prosody_state_dict": pros_pred.cpu().state_dict(),
                "telemetry": s3a_tel,
            },
            s3a_ckpt,
        )
        if on_stage_complete is not None:
            on_stage_complete("v5_stage3a_s2_joint")

    # 5. Construct `PriorAnchoredDenseMeanFlowV5` from Stage-3A-tuned `mf_s2` & run Stage 3B
    tuned_bundle = dataclasses.replace(
        prior_bundle,
        meanflow_a=mf_s2.cpu().eval(),
        default_female_spk_idx=golden_f_idx,
        default_male_spk_idx=golden_m_idx,
    )
    dense_mf = PriorAnchoredDenseMeanFlowV5.from_pretrained_prior_bundle(
        tuned_bundle,
        dense_in_dim=fe.cfg.cond_dim,
        adapter_dim=128,
        lora_rank=16,
        default_n_steps=2,
        midpoint=0.55,
    ).to(device)

    s3b_ckpt = ckpt_dir / f"v5_stage3b_s1_bridge_{pool.anchor}.pt"
    if s3b_ckpt.exists() and not force_retrain:
        blob3b = torch.load(s3b_ckpt, map_location=device, weights_only=False)
        fe.load_state_dict(blob3b["fe_state_dict"])
        dense_mf.load_state_dict(blob3b["dense_mf_state_dict"])
        telemetry["stage3b_s1_bridge"] = blob3b.get("telemetry", {})
        print(f"[v5 Stage 3B] Loaded cached S1-Dense bridge -> {s3b_ckpt}", flush=True)
    elif schedule.stage3b_steps > 0:
        s3b_tel = joint_finetune_s1_neural_bridge(
            fe=fe,
            dense_mf=dense_mf,
            train_trials=pool.b2v_train_trials,
            sess_name_to_idx=pool.b2v_session_to_idx,
            speaker_anchor_idx=golden_m_idx,
            speaker_anchor_indices=(golden_f_idx, golden_m_idx),
            device=device,
            cfg=Stage3BConfig(
                steps=schedule.stage3b_steps,
                batch_size=min(16, schedule.batch_size),
                n_steps=2,
            ),
            intel_bundle=intel_bundle,
        )
        telemetry["stage3b_s1_bridge"] = s3b_tel
        torch.save(
            {
                "fe_state_dict": fe.cpu().state_dict(),
                "dense_mf_state_dict": dense_mf.cpu().state_dict(),
                "telemetry": s3b_tel,
            },
            s3b_ckpt,
        )
        fe = fe.to(device)
        dense_mf = dense_mf.to(device)
        if on_stage_complete is not None:
            on_stage_complete(f"v5_stage3b_s1_bridge_{pool.anchor}")

    return fe.eval(), dense_mf.eval(), pros_pred, beam_dec, pool, telemetry


def _eval_b2t_50hz_trials(
    fe: TriModalB2VFrontend,
    trials: list[Any],
    scaler: TrainSplitScaler,
    beam_dec: StreamingCTCPrefixBeamDecoder,
    device: torch.device,
    session_override: int = 0,
) -> dict[str, float]:
    """Evaluate `Raw PER` & `Mode S2 Committed Text WER` on `50 Hz` `B2T25` drift trials."""
    fe.eval()
    pers: list[float] = []
    wers: list[float] = []
    with torch.no_grad():
        for tr in trials:
            n50 = (int(tr.neural_f16.shape[0]) // 4) * 4
            if n50 < 8:
                continue
            x_sc = scaler.transform(tr.neural_f16[:n50].astype(np.float32))
            x_al = align_b2t25_to_b2v25_channels(x_sc)
            x_t = torch.from_numpy(x_al).unsqueeze(0).to(device)
            s_t = torch.tensor([session_override], dtype=torch.long, device=device)
            out = fe.forward_batch_50hz(x_t, s_t)
            logits_12 = out.phn_logits_12_5hz[0].float().cpu().numpy()
            raw_arg = np.argmax(logits_12, axis=-1).tolist()
            pred_ids: list[int] = []
            prev_id = -1
            for pid in raw_arg:
                p_i = int(pid)
                if p_i != prev_id and p_i != 0:
                    pred_ids.append(p_i)
                prev_id = p_i
            pers.append(phoneme_error_rate(tr.target_ids.tolist(), pred_ids))
            if tr.sentence_text:
                beam_dec.reset()
                words: list[str] = []
                for k in range(logits_12.shape[0]):
                    for w_txt, _ in beam_dec.step_patch_12_5hz(logits_12[k]):
                        if w_txt:
                            words.append(w_txt)
                for w_txt, _ in beam_dec.flush():
                    if w_txt:
                        words.append(w_txt)
                wers.append(word_error_rate(tr.sentence_text, " ".join(words)))
    return {
        "raw_per": round(float(np.mean(pers)) if pers else 1.0, 4),
        "committed_text_wer": round(float(np.mean(wers)) if wers else 1.0, 4),
        "num_trials": float(len(pers)),
    }


def evaluate_b2t_2025_chronic_drift(
    fe: TriModalB2VFrontend,
    b2t_store: LongitudinalB2TStore,
    pool: JointT15CoTrainPool,
    beam_dec: StreamingCTCPrefixBeamDecoder,
    device: torch.device,
    calib_steps: int = 160,
) -> dict[str, Any]:
    """Evaluate 0-shot and rapid LoRA calibration on the 5 unseen 2025 `B2T25` drift sessions."""
    if not b2t_store.future_drift_packs or not isinstance(
        fe.read_in, SharedAnchorDualCorpusReadIn
    ):
        return {"available": False}

    # Strictly causal recent-session anchor: average only the latest 5 chronological `B2T25`
    # sessions `<= cutoff` (avoids diluting 2025 drift initialization with stale 2023 sessions).
    sorted_b2t = sorted(pool.b2t_session_to_idx.items(), key=lambda kv: kv[0])
    recent_b2t_ids = [idx for _, idx in sorted_b2t[-5:]]
    anchor_ids = recent_b2t_ids or [
        *pool.b2v_session_to_idx.values(),
        *pool.b2t_session_to_idx.values(),
    ]
    w_anc, b_anc = fe.read_in.export_anchor_affine(anchor_ids)
    fallback_scaler = b2t_store.core_scalers[-1]
    ctc_fn = nn.CTCLoss(blank=0, zero_infinity=True)

    per_session: dict[str, Any] = {}
    agg: dict[str, dict[str, list[float]]] = {
        k: {"raw_per": [], "committed_text_wer": [], "calib_wall_sec": []}
        for k in ("zero_shot_anchor", "10_trials", "25_trials", "50_trials")
    }

    for pack in b2t_store.future_drift_packs:
        cal_pool = pack.calib_pool_unscaled
        eval_pool = pack.heldout_test_unscaled
        if not eval_pool or len(cal_pool) < 5:
            continue

        fe_0 = copy.deepcopy(fe).to(device)
        fe_0.read_in = LoRAResidualSessionReadIn(
            w_anchor=w_anc, b_anchor=b_anc, rank=48, bottleneck_dim=64, input_dropout=0.0
        ).to(device)
        m0 = _eval_b2t_50hz_trials(fe_0, eval_pool, fallback_scaler, beam_dec, device, 0)
        sess_res: dict[str, Any] = {"zero_shot_anchor": m0}
        agg["zero_shot_anchor"]["raw_per"].append(m0["raw_per"])
        agg["zero_shot_anchor"]["committed_text_wer"].append(m0["committed_text_wer"])

        for n_cal in (10, 25, 50):
            if len(cal_pool) < n_cal:
                continue
            cal_slice = cal_pool[:n_cal]
            # Fit per-session z-score scaler strictly on `cal_slice` (`0.0` test leakage!)
            cal_mat = np.concatenate(
                [t.neural_f16.astype(np.float32) for t in cal_slice], axis=0
            )
            sess_sc = TrainSplitScaler.fit(cal_mat)

            fe_c = copy.deepcopy(fe).to(device)
            ad_c = LoRAResidualSessionReadIn(
                w_anchor=w_anc, b_anchor=b_anc, rank=48, bottleneck_dim=64, input_dropout=0.12
            ).to(device)
            fe_c.read_in = ad_c
            fe_c.freeze_for_rapid_calibration()
            lr_sc = 0.35 if n_cal <= 10 else (0.75 if n_cal <= 25 else 1.0)
            opt_c = torch.optim.AdamW(ad_c.parameters(), lr=1.6e-3 * lr_sc, eps=1e-4)
            fe_c.train()
            for blk in fe_c.blocks:
                blk.eval()

            rng_c = np.random.default_rng(52025 + pack.drift_idx * 100 + n_cal)
            steps_k = max(35, min(calib_steps, 35 + n_cal * 3))
            t_c0 = time.perf_counter()
            for st_c in range(1, steps_k + 1):
                cos_m = 0.10 + 0.45 * (1.0 + math.cos(math.pi * float(st_c) / float(steps_k)))
                for pg in opt_c.param_groups:
                    pg["lr"] = 1.6e-3 * lr_sc * cos_m
                picks = rng_c.choice(len(cal_slice), size=min(12, len(cal_slice)), replace=False)
                batch = [cal_slice[int(i)] for i in picks]
                max_t50 = min(1280, max((int(t.neural_f16.shape[0]) // 4) * 4 for t in batch))
                x_b = torch.zeros((len(batch), max_t50, 512), dtype=torch.float32)
                lens_p: list[int] = []
                y_parts: list[np.ndarray] = []
                y_lens: list[int] = []
                for j, tr_c in enumerate(batch):
                    n50 = min(max_t50, (int(tr_c.neural_f16.shape[0]) // 4) * 4)
                    x_al = align_b2t25_to_b2v25_channels(
                        sess_sc.transform(tr_c.neural_f16[:n50].astype(np.float32))
                    )
                    x_b[j, :n50] = torch.from_numpy(x_al)
                    np_l = max(2, n50 // 4)
                    lens_p.append(np_l)
                    tgt = tr_c.target_ids[: max(1, np_l - 1)]
                    y_parts.append(tgt)
                    y_lens.append(int(tgt.shape[0]))
                x_dev = x_b.to(device) + 0.40 * torch.randn_like(x_b, device=device)
                s_z = torch.zeros((len(batch),), dtype=torch.long, device=device)
                out_c = fe_c.forward_batch_50hz(x_dev, s_z)
                lp_c = F.log_softmax(out_c.phn_logits_12_5hz.float(), dim=-1).transpose(0, 1)
                if device.type == "cuda":
                    l_c = ctc_fn(
                        lp_c,
                        torch.from_numpy(np.concatenate(y_parts).astype(np.int64)).to(device),
                        torch.tensor(lens_p, dtype=torch.long, device=device),
                        torch.tensor(y_lens, dtype=torch.long, device=device),
                    )
                else:
                    l_c = ctc_fn(
                        lp_c.cpu(),
                        torch.from_numpy(np.concatenate(y_parts).astype(np.int64)),
                        torch.tensor(lens_p, dtype=torch.long),
                        torch.tensor(y_lens, dtype=torch.long),
                    ).to(device)
                opt_c.zero_grad(set_to_none=True)
                torch.autograd.backward(l_c)
                nn.utils.clip_grad_norm_(ad_c.parameters(), 2.5)
                opt_c.step()

            wall_s = round(time.perf_counter() - t_c0, 2)
            mc = _eval_b2t_50hz_trials(fe_c, eval_pool, sess_sc, beam_dec, device, 0)
            mc["calib_wall_sec"] = wall_s
            key_b = f"{n_cal}_trials"
            sess_res[key_b] = mc
            agg[key_b]["raw_per"].append(mc["raw_per"])
            agg[key_b]["committed_text_wer"].append(mc["committed_text_wer"])
            agg[key_b]["calib_wall_sec"].append(wall_s)

        per_session[pack.session_name] = sess_res

    macro: dict[str, Any] = {}
    for b_key, vals in agg.items():
        if vals["raw_per"]:
            macro[b_key] = {
                "mean_raw_per": round(float(np.mean(vals["raw_per"])), 4),
                "mean_committed_text_wer": round(float(np.mean(vals["committed_text_wer"])), 4),
                "mean_calib_wall_sec": (
                    round(float(np.mean(vals["calib_wall_sec"])), 2)
                    if vals["calib_wall_sec"]
                    else 0.0
                ),
            }
    return {
        "available": True,
        "num_drift_sessions": len(per_session),
        "macro_average": macro,
        "per_session": per_session,
    }


def evaluate_v5_complete(
    fe: TriModalB2VFrontend,
    dense_mf: PriorAnchoredDenseMeanFlowV5,
    b2v_store: B2V25TriModalStore,
    pool: JointT15CoTrainPool,
    prior_bundle: PretrainedAudioPriorBundle,
    beam_dec: StreamingCTCPrefixBeamDecoder,
    paths: StoragePaths,
    device: torch.device,
    prosody_predictor: CausalSAPPIProsodyPredictor | None = None,
    max_eval_utts: int = 36,
    calib_steps: int = 200,
    enable_whisper: bool = True,
    b2t_store: LongitudinalB2TStore | None = None,
) -> dict[str, Any]:
    """Full `v5` CPU ONNX Evaluation (`Mode S1-Dense` + `Mode S2 1-Step/2-Step` + Dual ASR)."""
    out_audio_dir = paths.outputs_dir / "v5_plan_a" / pool.anchor / "audio"
    out_audio_dir.mkdir(parents=True, exist_ok=True)
    onnx_dir = paths.models_dir / "onnx_v5" / pool.anchor
    sess_map = pool.b2v_session_to_idx

    onnx_fe = StatefulONNXTriModalFrontend(
        fe, export_dir=onnx_dir, ort_threads=2, force_reexport=True
    )
    onnx_mf_2step = StatefulONNXDenseMeanFlowV5(
        dense_mf, export_dir=onnx_dir, n_steps=2, ort_threads=2, force_reexport=True
    )
    onnx_mf_1step = StatefulONNXDenseMeanFlowV5(
        dense_mf, export_dir=onnx_dir, n_steps=1, ort_threads=2, force_reexport=True
    )

    vocos_space = VocosMelSpace(paths=paths, device="cpu", scaler=prior_bundle.mel_scaler)
    stream_vocos = StreamingVocosSynthesizer(vocos_space, history_vocos_frames=12, ort_threads=2)
    dual_asr = DualASREvaluator(paths=paths, device=device, enable_whisper=enable_whisper)

    eval_pool = (b2v_store.test_trials or b2v_store.val_trials)[:max_eval_utts]
    spk_f = int(prior_bundle.default_female_spk_idx)
    spk_m = int(prior_bundle.default_male_spk_idx)

    s1_step_ms: list[float] = []
    s1_mcds: list[float] = []
    s1_hf: list[float] = []
    s1_w2v_wers: list[float] = []
    s1_wh_wers: list[float] = []

    s2_text_wers: list[float] = []
    s2_metrics: dict[str, list[float]] = {
        "w2v_2step_female": [],
        "w2v_2step_male": [],
        "whisper_2step_female": [],
        "whisper_2step_male": [],
        "w2v_1step_male": [],
        "whisper_1step_male": [],
    }
    sample_transcripts: list[dict[str, str]] = []
    tail_release_sappi = sappi_from_aligned_frame_phonemes(
        np.full((8,), B2T_SIL_ID, dtype=np.int64),
        np.zeros((8,), dtype=np.float32),
        np.full((8,), -1.6, dtype=np.float32),
        np.zeros((8,), dtype=np.float32),
    )

    rng_np = np.random.default_rng(5077)
    for idx, tr in enumerate(eval_pool):
        onnx_fe.reset()
        onnx_mf_1step.reset()
        stream_vocos.reset()
        s1_bridge = FrameSyncSAPPIStream()
        s1_state = s1_bridge.init_state(batch_size=1, device="cpu")
        s1_pacer = DysarthricRefractoryPacer(
            max_stop_frames=3, max_speech_frames=5, max_sil_frames=3
        )

        s2_stream = WordCommitSAPPIStream(
            prosody_predictor=prosody_predictor,
            beam_decoder=beam_dec,
            use_stateful_prosody=(prosody_predictor is not None),
        )
        s2_stream.reset()

        x_100 = tr.neural_100hz_f16.astype(np.float32)
        n50 = x_100.shape[0] // 2
        s1_pcm_chunks: list[Float32Array] = []
        s1_mel_frames: list[Float32Array] = []
        s2_sappi_chunks: list[Float32Array] = []
        s2_words: list[str] = []
        s_id_eval = sess_map.get(tr.session_name, tr.session_layer)

        for t50 in range(n50):
            pair = x_100[2 * t50 : 2 * t50 + 2]
            t_t0 = time.perf_counter()
            step_out = onnx_fe.step_pair_10ms(pair, session_id=s_id_eval)
            # Fixed `20 ms` `50 Hz` refined SAPPI + strictly causal refractory sustain gate
            sap_50_t, _ = s1_bridge.step_50hz_refined(
                step_out.phn_logits_50hz, step_out.prosody_raw_50hz, s1_state
            )
            should_emit, sap_paced = s1_pacer.step(sap_50_t[0].numpy())
            if should_emit:
                mel_100 = onnx_mf_1step.step_sample(
                    sap_paced,
                    dense_1d=step_out.cond_dense_50hz[0].numpy(),
                    noise_scale=0.15,
                    speaker_idx=spk_m,
                    rng=rng_np,
                )
                pcm = stream_vocos.step_50hz(mel_100, is_normalized=True)
                s1_step_ms.append((time.perf_counter() - t_t0) * 1000.0)
                s1_mel_frames.append(mel_100)
                s1_pcm_chunks.append(pcm)

            phn_for_s2 = (
                step_out.phn_logits_12_5hz
                if step_out.phn_logits_12_5hz is not None
                else step_out.phn_logits_50hz
            )
            wc = s2_stream.step_50hz(
                phn_for_s2[0].numpy(),
                step_out.prosody_raw_50hz[0].numpy(),
            )
            if wc is not None:
                s2_sappi_chunks.append(wc.sappi_50hz)
                if wc.word_text:
                    s2_words.append(wc.word_text)

        s1_pcm_chunks.append(stream_vocos.flush())
        wc_tail = s2_stream.flush()
        if wc_tail is not None:
            s2_sappi_chunks.append(wc_tail.sappi_50hz)
            if wc_tail.word_text:
                s2_words.append(wc_tail.word_text)
        elif s2_sappi_chunks:
            s2_sappi_chunks.append(tail_release_sappi)

        wav_s1 = np.concatenate(s1_pcm_chunks, axis=0)
        pro_gt = tr.prosody_50hz_f16.astype(np.float32)
        gt_phn_arr = tr.frame_phn_50hz_u8.astype(np.int64)
        gt_keep = s1_pacer.filter_indices_causal(gt_phn_arr)
        if len(gt_keep) >= 4:
            gt_phn_use = gt_phn_arr[gt_keep]
            pro_gt_use = pro_gt[gt_keep]
        else:
            gt_phn_use = gt_phn_arr
            pro_gt_use = pro_gt
        gt_sappi = sappi_from_aligned_frame_phonemes(
            gt_phn_use,
            pro_gt_use[:, 0],
            pro_gt_use[:, 1],
            pro_gt_use[:, 2],
        )
        with torch.no_grad():
            ref_mel = (
                prior_bundle.meanflow_a.cpu()
                .sample_batch(
                    torch.from_numpy(gt_sappi).unsqueeze(0),
                    noise_scale=0.15,
                    speaker_id=torch.tensor([spk_m], dtype=torch.long),
                    n_steps=2,
                )[0]
                .numpy()
            )
        wav_ref = vocos_space.decode_50hz_batch(ref_mel, is_normalized=True)
        s1_mcds.append(mel_cepstral_distortion_db(wav_ref, wav_s1))
        mel_s1_phys = (
            (
                np.stack(s1_mel_frames, axis=0) * prior_bundle.mel_scaler.std
                + prior_bundle.mel_scaler.mean
            ).astype(np.float32)
            if s1_mel_frames
            else np.zeros((0, 100), dtype=np.float32)
        )
        s1_hf.append(high_frequency_flux_sharpness(mel_s1_phys))
        hyp_s1_w2v, hyp_s1_wh = dual_asr.transcribe_both_24k(wav_s1)
        if tr.sentence_text:
            s1_w2v_wers.append(word_error_rate(tr.sentence_text, hyp_s1_w2v))
            if hyp_s1_wh is not None:
                s1_wh_wers.append(word_error_rate(tr.sentence_text, hyp_s1_wh))

        committed_str = " ".join(s2_words)
        if tr.sentence_text:
            s2_text_wers.append(word_error_rate(tr.sentence_text, committed_str))

        if s2_sappi_chunks:
            sap_s2_all = np.concatenate(s2_sappi_chunks, axis=0)
            # 2-Step Male & Female + 1-Step Male ablation (`noise_scale=0.15` for natural timbre)
            for runner, spk_id, key_w2v, key_wh, tag in (
                (onnx_mf_2step, spk_f, "w2v_2step_female", "whisper_2step_female", "2step_F"),
                (onnx_mf_2step, spk_m, "w2v_2step_male", "whisper_2step_male", "2step_M"),
                (onnx_mf_1step, spk_m, "w2v_1step_male", "whisper_1step_male", "1step_M"),
            ):
                runner.reset()
                mels_s2 = np.stack(
                    [
                        runner.step_sample(
                            sap_s2_all[k],
                            dense_1d=None,
                            noise_scale=0.15,
                            speaker_idx=spk_id,
                            rng=rng_np,
                        )
                        for k in range(sap_s2_all.shape[0])
                    ],
                    axis=0,
                )
                wav_s2 = vocos_space.decode_50hz_batch(mels_s2, is_normalized=True)
                hyp_w2v, hyp_wh = dual_asr.transcribe_both_24k(wav_s2)
                if tr.sentence_text:
                    s2_metrics[key_w2v].append(word_error_rate(tr.sentence_text, hyp_w2v))
                    if hyp_wh is not None:
                        s2_metrics[key_wh].append(word_error_rate(tr.sentence_text, hyp_wh))
                if idx < 5:
                    save_wav_24k(out_audio_dir / f"utt{idx:02d}_mode_s2_{tag}.wav", wav_s2)
                    if tag == "2step_M":
                        save_wav_24k(
                            out_audio_dir / f"utt{idx:02d}_mode_s1_dense_1step_M.wav", wav_s1
                        )
                        sample_transcripts.append(
                            {
                                "ground_truth": tr.sentence_text,
                                "s2_committed_words": committed_str,
                                "s2_2step_male_wav2vec2": hyp_w2v,
                                "s2_2step_male_whisper": hyp_wh or "",
                                "s1_dense_wav2vec2": hyp_s1_w2v,
                            }
                        )

    # --- Held-Out Session `t15_day195` Prospective Rapid Calibration ---
    heldout_report: dict[str, Any] = {"available": False}
    if len(b2v_store.heldout_session_trials) >= 20:
        ho = b2v_store.heldout_session_trials
        eval_ho = ho[50:] if len(ho) > 55 else ho[len(ho) // 2 :]
        anchor_sess_idx = max(sess_map.values()) if sess_map else 0
        adj_zero_shot = evaluate_trimodal_frontend(
            fe, eval_ho, device=device, session_override=anchor_sess_idx
        )
        calib_budgets: dict[str, Any] = {"adjacent_day193_0_shot": adj_zero_shot}
        if isinstance(fe.read_in, SharedAnchorDualCorpusReadIn):
            w_anc, b_anc = fe.read_in.export_anchor_affine(list(sess_map.values()))
            fe_0 = copy.deepcopy(fe).to(device)
            fe_0.read_in = LoRAResidualSessionReadIn(
                w_anchor=w_anc, b_anchor=b_anc, rank=48, bottleneck_dim=64, input_dropout=0.0
            ).to(device)
            calib_budgets["shared_anchor_0_shot"] = evaluate_trimodal_frontend(
                fe_0, eval_ho, device=device, session_override=0
            )
            ctc_cal_fn = nn.CTCLoss(blank=0, zero_infinity=True)
            for n_cal in (10, 25, 50):
                if len(ho) <= n_cal + 5:
                    continue
                fe_cal = copy.deepcopy(fe).to(device)
                ad_cal = LoRAResidualSessionReadIn(
                    w_anchor=w_anc, b_anchor=b_anc, rank=48, bottleneck_dim=64, input_dropout=0.12
                ).to(device)
                fe_cal.read_in = ad_cal
                fe_cal.freeze_for_rapid_calibration()
                lr_scale = 0.35 if n_cal <= 10 else (0.75 if n_cal <= 25 else 1.0)
                opt_c = torch.optim.AdamW(ad_cal.parameters(), lr=1.6e-3 * lr_scale, eps=1e-4)
                cal_slice = ho[:n_cal]
                eval_slice = ho[50:] if len(ho) > 55 else ho[n_cal:]
                fe_cal.train()
                for blk in fe_cal.blocks:
                    blk.eval()
                rng_c = np.random.default_rng(5195 + n_cal)
                steps_k = max(35, min(calib_steps, 35 + n_cal * 3))
                t_c0 = time.perf_counter()
                for st_c in range(1, steps_k + 1):
                    cos_m = 0.10 + 0.45 * (1.0 + math.cos(math.pi * float(st_c) / float(steps_k)))
                    for pg in opt_c.param_groups:
                        pg["lr"] = 1.6e-3 * lr_scale * cos_m
                    picks = rng_c.choice(
                        len(cal_slice), size=min(12, len(cal_slice)), replace=False
                    )
                    pk = _collate_b2v25_batch([cal_slice[int(i)] for i in picks], device=device)
                    xn_c = pk["x_100"] + 0.40 * torch.randn_like(pk["x_100"])
                    s_zero = torch.zeros_like(pk["sess_idx"])
                    out_c = fe_cal.forward_batch_100hz(xn_c, s_zero)
                    lp_c = F.log_softmax(out_c.phn_logits_12_5hz.float(), dim=-1).transpose(0, 1)
                    if device.type == "cuda":
                        l_ctc_c = ctc_cal_fn(
                            lp_c,
                            pk["ctc_cat"],
                            pk["lens_100"] // 8,
                            pk["ctc_lens"],
                        )
                    else:
                        l_ctc_c = ctc_cal_fn(
                            lp_c.cpu(),
                            pk["ctc_cat"].cpu(),
                            (pk["lens_100"] // 8).cpu(),
                            pk["ctc_lens"].cpu(),
                        ).to(device)
                    opt_c.zero_grad(set_to_none=True)
                    torch.autograd.backward(l_ctc_c)
                    nn.utils.clip_grad_norm_(ad_cal.parameters(), 2.5)
                    opt_c.step()
                m_cal = evaluate_trimodal_frontend(
                    fe_cal, eval_slice, device=device, session_override=0
                )
                m_cal["calib_wall_sec"] = round(time.perf_counter() - t_c0, 2)
                calib_budgets[f"{n_cal}_trials"] = m_cal
        heldout_report = {
            "available": True,
            "session": ho[0].session_name,
            "budgets": calib_budgets,
        }

    drift_2025_report: dict[str, Any] = (
        evaluate_b2t_2025_chronic_drift(
            fe=fe,
            b2t_store=b2t_store,
            pool=pool,
            beam_dec=beam_dec,
            device=device,
            calib_steps=calib_steps,
        )
        if b2t_store is not None and b2t_store.future_drift_packs
        else {"available": False}
    )

    p50_compute = float(np.median(s1_step_ms)) if s1_step_ms else 0.0
    p99_compute = float(np.percentile(s1_step_ms, 99)) if s1_step_ms else 0.0
    return {
        "whisper_available": dual_asr.has_whisper,
        "mode_s1_dense_2step_onnx": {
            "compute_step_p50_ms": round(p50_compute, 3),
            "compute_step_p99_ms": round(p99_compute, 3),
            "estimated_e2e_p50_ms": round(20.0 + p50_compute, 2),
            "mcd_vs_prior_db": round(float(np.mean(s1_mcds)), 3) if s1_mcds else 0.0,
            "hf_flux_sharpness": round(float(np.mean(s1_hf)), 4) if s1_hf else 0.0,
            "wav2vec2_wer": round(float(np.mean(s1_w2v_wers)), 4) if s1_w2v_wers else 1.0,
            "whisper_wer": round(float(np.mean(s1_wh_wers)), 4) if s1_wh_wers else None,
        },
        "mode_s2_v5_stateful_beam_lm": {
            "committed_text_wer": round(float(np.mean(s2_text_wers)), 4) if s2_text_wers else 1.0,
            "wav2vec2_wer_2step_female": (
                round(float(np.mean(s2_metrics["w2v_2step_female"])), 4)
                if s2_metrics["w2v_2step_female"]
                else 1.0
            ),
            "wav2vec2_wer_2step_male": (
                round(float(np.mean(s2_metrics["w2v_2step_male"])), 4)
                if s2_metrics["w2v_2step_male"]
                else 1.0
            ),
            "whisper_wer_2step_female": (
                round(float(np.mean(s2_metrics["whisper_2step_female"])), 4)
                if s2_metrics["whisper_2step_female"]
                else None
            ),
            "whisper_wer_2step_male": (
                round(float(np.mean(s2_metrics["whisper_2step_male"])), 4)
                if s2_metrics["whisper_2step_male"]
                else None
            ),
            "wav2vec2_wer_1step_male": (
                round(float(np.mean(s2_metrics["w2v_1step_male"])), 4)
                if s2_metrics["w2v_1step_male"]
                else 1.0
            ),
            "whisper_wer_1step_male": (
                round(float(np.mean(s2_metrics["whisper_1step_male"])), 4)
                if s2_metrics["whisper_1step_male"]
                else None
            ),
        },
        "heldout_day195_rapid_calibration": heldout_report,
        "chronic_2025_drift_5sess": drift_2025_report,
        "sample_transcripts": sample_transcripts,
    }
