"""End-to-End Orchestration for `NeuroFlow-Voice v6` (`Expressive + Self-Healing + Always-On`).

Warm-starts directly from open-source `NeuroFlow-Voice v5` (`TYTYZhu/NeuroFlow-Voice-v5`)
checkpoints without modifying any `v1–v5` files, and executes Milestones `V6-M1` through `V6-M5`:
  - `V6-M1`: Subprocess-isolated *Nature 2025* official Keras `.h5` (+ optional C `LPCNet`)
    benchmark on `t15_day195` & zero-pickle `t15_control_experiment` paralinguistic store;
  - `V6-M2`: `VolitionalProsodyResidualBridge` training & waveform-level evaluation on question vs.
    statement intonation, word emphasis, and 3-pitch melody singing;
  - `V6-M3`: `CausalRNNTBridge` (`Mode S1.5` `~80 ms` continuous streaming) + zero-leakage
    `CausalTransformerWordRescorer` (`Mode S2` Top-K lattice rescoring);
  - `V6-M4`: Prequential (`Test-Then-Adapt`) Zero-Prompt Chronic Drift Self-Healing via
    `SinkhornLoRASessionReadIn` + Unsupervised InfoMax guardrail across all 5 unseen 2025 sessions;
  - `V6-M5`: Multi-minute unsegmented `Always-On` continuous stream evaluation (`FWW/10m`, onset
    clipping, and CPU streaming latency).
"""

from __future__ import annotations

import dataclasses
import gc
import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import nn

from neuroflow.config import StoragePaths
from neuroflow.eval import (
    DualASREvaluator,
    high_frequency_flux_sharpness,
    save_wav_24k,
    word_error_rate,
)
from neuroflow.longitudinal import LongitudinalB2TStore, build_or_load_longitudinal_b2t_store
from neuroflow.sappi import (
    CausalSAPPIProsodyPredictor,
    DysarthricRefractoryPacer,
    ProsodyPredictorConfig,
    WordCommitSAPPIStream,
    sappi_from_aligned_frame_phonemes,
)
from neuroflow.v4_b2v.b2v25_store import B2V25Trial, build_or_load_b2v25_trimodal_store
from neuroflow.v4_b2v.trimodal_frontend import TriModalB2VFrontend, TriModalFrontendConfig
from neuroflow.v5_plan_a.joint_t15_corpus import (
    JointT15CoTrainPool,
    ProspectiveAnchor,
    SharedAnchorDualCorpusReadIn,
    build_causal_joint_t15_pool,
    train_or_load_v5_joint_beam_lm,
)
from neuroflow.v5_plan_a.prior_100h_trainer import load_v5_audio_prior_100h
from neuroflow.v6_expressive_selfheal.always_on_runtime import (
    AlwaysOnImplicitVADMachine,
    AlwaysOnVADConfig,
    build_continuous_always_on_neural_stream,
    summarize_always_on_telemetry,
)
from neuroflow.v6_expressive_selfheal.causal_rnnt_bridge import (
    CausalRNNTBridge,
    CausalRNNTConfig,
    CausalTransformerWordRescorer,
    rnnt_loss_fp32_exact,
    train_causal_transformer_rescorer,
)
from neuroflow.v6_expressive_selfheal.control_store import (
    ControlParalinguisticStore,
    build_or_load_control_paralinguistic_store,
    compute_three_pitch_melody_metrics,
    run_isolated_official_h5_benchmark,
)
from neuroflow.v6_expressive_selfheal.precision import (
    autocast_context,
    create_grad_scaler,
    detect_hardware_precision,
)
from neuroflow.v6_expressive_selfheal.sinkhorn_selfheal import (
    run_prequential_zero_prompt_self_healing,
)
from neuroflow.v6_expressive_selfheal.volitional_prosody import (
    VolitionalProsodyConfig,
    VolitionalProsodyResidualBridge,
    classify_question_intonation_from_f0,
    extract_waveform_f0_and_energy_50hz,
)
from neuroflow.vocoder import StreamingVocosSynthesizer, VocosMelSpace

Float32Array = npt.NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class V6Schedule:
    """Training & evaluation step budget for `NeuroFlow-Voice v6` (`full` vs `--smoke`)."""

    volitional_steps: int = 1800
    rnnt_steps: int = 3200
    rescorer_steps: int = 1200
    batch_size: int = 16
    grad_accum: int = 2
    eval_utts: int = 36
    always_on_utts: int = 24
    noise_scale: float = 0.15


def _run_v6_m4_drift_selfheal_block(
    b2v_store: Any,
    b2t_store: LongitudinalB2TStore,
    pool_fallback: JointT15CoTrainPool,
    resolved: StoragePaths,
    dev: torch.device,
    fire_sync: Any,
) -> dict[str, Any]:
    """Execute Milestone `V6-M4` across all unseen 2025 chronic drift sessions."""
    pool_a2 = build_causal_joint_t15_pool(b2v_store, b2t_store, anchor="prospective_2025_drift")
    anchor_for_drift: ProspectiveAnchor = (
        "prospective_2025_drift"
        if (
            resolved.checkpoints_dir
            / "v5_b2voice25"
            / "v5_trimodal_frontend_prospective_2025_drift.pt"
        ).exists()
        else "prospective_day195"
    )
    if anchor_for_drift != "prospective_2025_drift":
        pool_a2 = pool_fallback
    fe_a2, _, _ = _load_v5_warmstart_frontend_and_prosody(pool_a2, resolved, dev)
    beam_dec_a2 = train_or_load_v5_joint_beam_lm(
        train_sentences=pool_a2.lm_train_sentences,
        paths=resolved,
        anchor=anchor_for_drift,
        device=dev,
        steps=1800,
        force_retrain=False,
    )
    assert isinstance(fe_a2.read_in, SharedAnchorDualCorpusReadIn)
    recent_b2t_idxs = sorted(pool_a2.b2t_session_to_idx.values())[-5:]
    w_anc, b_anc = fe_a2.read_in.export_anchor_affine(recent_b2t_idxs)

    init_sc = b2t_store.core_scalers[-1] if b2t_store.core_scalers else None
    per_sess_results: dict[str, Any] = {}
    for pack in b2t_store.future_drift_packs:
        sess_name = pack.session_name
        full_seq = [*pack.calib_pool_unscaled, *pack.heldout_test_unscaled]
        eval_start = len(pack.calib_pool_unscaled)
        res_s = run_prequential_zero_prompt_self_healing(
            base_frontend=fe_a2,
            w_anchor=w_anc,
            b_anchor=b_anc,
            session_trials=full_seq,
            beam_decoder=beam_dec_a2,
            device=dev,
            init_b2t_scaler=init_sc,
            eval_start_idx=eval_start,
        )
        per_sess_results[sess_name] = res_s
        print(
            f"  [v6 SelfHeal {sess_name}] 0-shot PER={res_s['zero_shot_per']:.4f} -> "
            f"Prequential={res_s['prequential_all_per']:.4f} "
            f"(2nd-half={res_s['second_half_converged_per']:.4f}, "
            f"rollbacks={res_s['unsup_guardrail_rollbacks']})",
            flush=True,
        )

    vals = list(per_sess_results.values())
    drift_selfheal_report: dict[str, Any] = {
        "available": True,
        "anchor_used": anchor_for_drift,
        "zero_supervised_labels_used": True,
        "macro_zero_shot_per": round(float(np.mean([v["zero_shot_per"] for v in vals])), 4),
        "macro_prequential_per": round(float(np.mean([v["prequential_all_per"] for v in vals])), 4),
        "macro_second_half_per": round(
            float(np.mean([v["second_half_converged_per"] for v in vals])), 4
        ),
        "macro_zero_shot_text_wer": round(
            float(np.mean([v["zero_shot_text_wer"] for v in vals])), 4
        ),
        "macro_prequential_text_wer": round(
            float(np.mean([v["prequential_all_text_wer"] for v in vals])), 4
        ),
        "macro_second_half_text_wer": round(
            float(np.mean([v["second_half_converged_text_wer"] for v in vals])), 4
        ),
        "sessions": per_sess_results,
    }
    fire_sync("v6_m4_drift_selfheal")
    return drift_selfheal_report


def _load_v5_warmstart_frontend_and_prosody(
    pool: JointT15CoTrainPool,
    paths: StoragePaths,
    device: torch.device,
) -> tuple[TriModalB2VFrontend, CausalSAPPIProsodyPredictor, dict[str, Any]]:
    """Load pretrained `v5` dual-corpus `TriModalB2VFrontend` & `Stage 3A` prosody/flow weights."""
    v5_b2v_dir = paths.checkpoints_dir / "v5_b2voice25"
    v5_p100_dir = paths.checkpoints_dir / "v5_audio_prior_100h"
    fe_ckpt = v5_b2v_dir / f"v5_trimodal_frontend_{pool.anchor}.pt"
    s3b_ckpt = v5_b2v_dir / f"v5_stage3b_s1_bridge_{pool.anchor}.pt"
    s3a_ckpt = v5_b2v_dir / "v5_stage3a_s2_joint_bridge.pt"
    pros_ckpt = v5_p100_dir / "v5_prosody_predictor_100h.pt"

    if not fe_ckpt.exists():
        raise FileNotFoundError(
            f"Missing v5 frontend checkpoint {fe_ckpt}. Run `download_v5_pretrained_weights.py "
            f"--anchor both` first."
        )

    blob_fe = torch.load(fe_ckpt, map_location=device, weights_only=False)
    saved_cfg: TriModalFrontendConfig = blob_fe["cfg"]
    read_in = SharedAnchorDualCorpusReadIn(
        in_features=saved_cfg.in_features,
        num_sessions=saved_cfg.num_sessions,
        rank=64,
        input_dropout=saved_cfg.input_dropout,
    )
    fe = TriModalB2VFrontend(saved_cfg, read_in=read_in).to(device)
    fe.load_state_dict(blob_fe["state_dict"])

    if s3b_ckpt.exists():
        blob_3b = torch.load(s3b_ckpt, map_location=device, weights_only=False)
        if "fe_state_dict" in blob_3b:
            fe.load_state_dict(blob_3b["fe_state_dict"])

    s3a_meta: dict[str, Any] = {}
    if s3a_ckpt.exists():
        s3a_meta = torch.load(s3a_ckpt, map_location="cpu", weights_only=False)
        p_cfg = s3a_meta.get("prosody_cfg", ProsodyPredictorConfig())
        pros_pred = CausalSAPPIProsodyPredictor(p_cfg)
        pros_pred.load_state_dict(s3a_meta["prosody_state_dict"])
    elif pros_ckpt.exists():
        p_blob = torch.load(pros_ckpt, map_location="cpu", weights_only=False)
        p_cfg = p_blob.get("cfg", ProsodyPredictorConfig())
        pros_pred = CausalSAPPIProsodyPredictor(p_cfg)
        pros_pred.load_state_dict(p_blob["state_dict"])
    else:
        pros_pred = CausalSAPPIProsodyPredictor()

    return fe.eval(), pros_pred.to(device).eval(), s3a_meta


def train_or_load_v6_volitional_prosody(
    fe: TriModalB2VFrontend,
    b2v_train: list[B2V25Trial],
    sess_map: dict[str, int],
    ctrl_store: ControlParalinguisticStore | None,
    ckpt_path: Path,
    device: torch.device,
    schedule: V6Schedule,
    force_retrain: bool = False,
) -> tuple[VolitionalProsodyResidualBridge, dict[str, Any]]:
    """Train `VolitionalProsodyResidualBridge` (`V6-M2`) on `B2V25` + `control_adapt` prosody."""
    cfg = VolitionalProsodyConfig(cond_dim=fe.cfg.cond_dim, zero_init_residual=True)
    bridge = VolitionalProsodyResidualBridge(cfg).to(device)
    if ckpt_path.exists() and not force_retrain:
        blob = torch.load(ckpt_path, map_location=device, weights_only=False)
        bridge.load_state_dict(blob["state_dict"])
        return bridge.eval(), dict(blob.get("telemetry", {}))

    t0 = time.perf_counter()
    prof = detect_hardware_precision(device)
    scaler = create_grad_scaler(device, prof)
    opt = torch.optim.AdamW(bridge.parameters(), lr=1.5e-3, weight_decay=1e-4, eps=1e-4)
    rng = np.random.default_rng(6012)
    fe.eval()
    bridge.train()

    valid_b2v = [t for t in b2v_train if t.neural_100hz_f16.shape[0] >= 32]
    ctrl_adapt = ctrl_store.adapt_trials if ctrl_store is not None else []
    last_loss = 0.0

    for step in range(1, schedule.volitional_steps + 1):
        opt.zero_grad(set_to_none=True)
        step_loss_acc = 0.0

        for _ in range(max(1, schedule.grad_accum)):
            use_ctrl = bool(ctrl_adapt) and float(rng.random()) < 0.30
            if use_ctrl:
                picks_c = rng.choice(
                    len(ctrl_adapt),
                    size=min(schedule.batch_size, len(ctrl_adapt)),
                    replace=(len(ctrl_adapt) < schedule.batch_size),
                )
                c_items = [ctrl_adapt[int(i)] for i in picks_c]
                max_100 = min(1600, max(int(it.neural_100hz_f16.shape[0]) for it in c_items))
                max_100 = (max_100 // 8) * 8
                max_50 = max_100 // 2
                bsz = len(c_items)
                xb = torch.zeros((bsz, max_100, 512), dtype=torch.float32, device=device)
                tgt_pro = torch.zeros((bsz, max_50, 3), dtype=torch.float32, device=device)
                sap_can = torch.zeros((bsz, max_50, 45), dtype=torch.float32, device=device)
                mask = torch.zeros((bsz, max_50), dtype=torch.float32, device=device)
                mel_tgt = torch.full((bsz, max_50), -1, dtype=torch.long, device=device)

                for bi, it in enumerate(c_items):
                    l100 = min(max_100, (int(it.neural_100hz_f16.shape[0]) // 8) * 8)
                    l50 = l100 // 2
                    xb[bi, :l100] = torch.from_numpy(it.neural_100hz_f16[:l100].astype(np.float32))
                    pr = it.prosody_50hz_f16[:l50].astype(np.float32)
                    tgt_pro[bi, :l50] = torch.from_numpy(pr)
                    # Canonical baseline uses flat neutral F0 so bridge learns volitional delta
                    fphn = np.full((l50,), int(it.target_phn_ids[0]), dtype=np.int64)
                    sap_np = sappi_from_aligned_frame_phonemes(
                        fphn,
                        np.zeros((l50,), dtype=np.float32),
                        pr[:, 1] * 0.4,
                        pr[:, 2],
                    )
                    sap_can[bi, :l50] = torch.from_numpy(sap_np)
                    mask[bi, :l50] = 1.0
                    if it.melody_target_class >= 0:
                        mel_tgt[bi, :l50] = int(it.melody_target_class)
                sess_t = torch.zeros((bsz,), dtype=torch.long, device=device)
            else:
                picks_b = rng.choice(
                    len(valid_b2v),
                    size=min(schedule.batch_size, len(valid_b2v)),
                    replace=(len(valid_b2v) < schedule.batch_size),
                )
                b_items = [valid_b2v[int(i)] for i in picks_b]
                max_100 = min(1600, max(int(it.neural_100hz_f16.shape[0]) for it in b_items))
                max_100 = (max_100 // 8) * 8
                max_50 = max_100 // 2
                bsz = len(b_items)
                xb = torch.zeros((bsz, max_100, 512), dtype=torch.float32, device=device)
                tgt_pro = torch.zeros((bsz, max_50, 3), dtype=torch.float32, device=device)
                sap_can = torch.zeros((bsz, max_50, 45), dtype=torch.float32, device=device)
                mask = torch.zeros((bsz, max_50), dtype=torch.float32, device=device)
                mel_tgt = torch.full((bsz, max_50), -1, dtype=torch.long, device=device)
                s_ids: list[int] = []

                for bi, bit in enumerate(b_items):
                    l100 = min(max_100, (int(bit.neural_100hz_f16.shape[0]) // 8) * 8)
                    l50 = l100 // 2
                    xb[bi, :l100] = torch.from_numpy(bit.neural_100hz_f16[:l100].astype(np.float32))
                    pr = bit.prosody_50hz_f16[:l50].astype(np.float32)
                    tgt_pro[bi, :l50] = torch.from_numpy(pr)
                    fphn = bit.frame_phn_50hz_u8[:l50].astype(np.int64)
                    # Smooth moving-average canonical F0 simulates text-predicted studio baseline
                    ker = np.ones((9,), dtype=np.float32) / 9.0
                    f0_smooth = (np.convolve(pr[:, 0], ker, mode="same") * 0.45).astype(np.float32)
                    en_smooth = (np.convolve(pr[:, 1], ker, mode="same") * 0.65).astype(np.float32)
                    sap_np = sappi_from_aligned_frame_phonemes(fphn, f0_smooth, en_smooth, pr[:, 2])
                    sap_can[bi, :l50] = torch.from_numpy(sap_np)
                    mask[bi, :l50] = 1.0
                    s_ids.append(sess_map.get(bit.session_name, 0))
                sess_t = torch.tensor(s_ids, dtype=torch.long, device=device)

            with torch.no_grad(), autocast_context(device, prof):
                fe_out = fe.forward_batch_100hz(xb, sess_t)
                h_50 = fe_out.cond_dense_50hz.detach()
                pro_neu = fe_out.prosody_raw_50hz.detach()

            with autocast_context(device, prof):
                sap_out, gates, mel_logits = bridge.forward_batch(
                    sap_can, h_50, pro_neu, melody_mode=False
                )
                pred_f0 = sap_out[:, :, 42]
                pred_en = sap_out[:, :, 43]
                voiced_w = mask * (0.25 + 0.75 * tgt_pro[:, :, 2].clamp(0.0, 1.0))

                l_f0 = (
                    F.smooth_l1_loss(pred_f0.float(), tgt_pro[:, :, 0], reduction="none") * voiced_w
                ).sum() / torch.clamp(voiced_w.sum(), min=1.0)
                l_en = (
                    F.smooth_l1_loss(pred_en.float(), tgt_pro[:, :, 1], reduction="none") * mask
                ).sum() / torch.clamp(mask.sum(), min=1.0)
                # Slope preservation loss for terminal rising `?` & sharp word emphasis peaks
                df0_p = pred_f0[:, 1:].float() - pred_f0[:, :-1].float()
                df0_t = tgt_pro[:, 1:, 0] - tgt_pro[:, :-1, 0]
                l_slope = (
                    F.l1_loss(df0_p, df0_t, reduction="none") * voiced_w[:, 1:]
                ).sum() / torch.clamp(voiced_w[:, 1:].sum(), min=1.0)
                # Gate sparsity on quiet/flat frames so neutral speech stays crisp
                flat_m = (torch.abs(tgt_pro[:, :, 0] - sap_can[:, :, 42]) < 0.20).float() * mask
                l_gate = (gates.float().mean(dim=-1) * flat_m).sum() / torch.clamp(
                    flat_m.sum(), min=1.0
                )

                loss = (l_f0 + 0.65 * l_en + 0.55 * l_slope + 0.08 * l_gate) / float(
                    max(1, schedule.grad_accum)
                )
                valid_mel = mel_tgt >= 0
                if bool(valid_mel.any()):
                    l_mel = F.cross_entropy(
                        mel_logits.float()[valid_mel],
                        mel_tgt[valid_mel],
                    )
                    loss = loss + 0.45 * l_mel / float(max(1, schedule.grad_accum))

            torch.autograd.backward(scaler.scale(loss))
            step_loss_acc += float(loss.item())

        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(bridge.parameters(), 1.5)
        scaler.step(opt)
        scaler.update()
        last_loss = step_loss_acc
        if step == int(schedule.volitional_steps * 0.7):
            for pg in opt.param_groups:
                pg["lr"] *= 0.3

    tel = {
        "steps": schedule.volitional_steps,
        "final_loss": round(last_loss, 4),
        "beta_f0": round(float(bridge.beta_f0.item()), 4),
        "beta_en": round(float(bridge.beta_en.item()), 4),
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": cfg, "state_dict": bridge.cpu().state_dict(), "telemetry": tel}, ckpt_path)
    return bridge.to(device).eval(), tel


def train_or_load_v6_rnnt_bridge(
    fe: TriModalB2VFrontend,
    pool: JointT15CoTrainPool,
    ckpt_path: Path,
    device: torch.device,
    schedule: V6Schedule,
    force_retrain: bool = False,
) -> tuple[CausalRNNTBridge, dict[str, Any]]:
    """Train `CausalRNNTBridge` (`V6-M3`) atop frozen `v5` `12.5 Hz` encoder representations."""
    cfg = CausalRNNTConfig(enc_dim=fe.cfg.d_model)
    rnnt = CausalRNNTBridge(cfg).to(device)
    if ckpt_path.exists() and not force_retrain:
        blob = torch.load(ckpt_path, map_location=device, weights_only=False)
        rnnt.load_state_dict(blob["state_dict"])
        return rnnt.eval(), dict(blob.get("telemetry", {}))

    t0 = time.perf_counter()
    prof = detect_hardware_precision(device)
    scaler = create_grad_scaler(device, prof)
    opt = torch.optim.AdamW(rnnt.parameters(), lr=1.0e-3, weight_decay=1e-3, eps=1e-4)
    rng = np.random.default_rng(6013)
    fe.eval()
    rnnt.train()

    valid_tr = [
        t
        for t in pool.b2v_train_trials
        if t.neural_100hz_f16.shape[0] >= 48 and 2 <= len(t.target_phn_ids) <= 72
    ]
    last_loss = 0.0

    for step in range(1, schedule.rnnt_steps + 1):
        opt.zero_grad(set_to_none=True)
        acc_l = 0.0

        for _ in range(max(1, schedule.grad_accum)):
            bsz = min(schedule.batch_size, len(valid_tr))
            picks = rng.choice(len(valid_tr), size=bsz, replace=(len(valid_tr) < bsz))
            items = [valid_tr[int(i)] for i in picks]

            max_100 = min(1920, max(int(it.neural_100hz_f16.shape[0]) for it in items))
            max_100 = (max_100 // 8) * 8
            max_u = max(int(it.target_phn_ids.shape[0]) for it in items)

            xb = torch.zeros((bsz, max_100, 512), dtype=torch.float32, device=device)
            yb = torch.zeros((bsz, max_u), dtype=torch.long, device=device)
            t_lens = torch.zeros((bsz,), dtype=torch.long, device=device)
            u_lens = torch.zeros((bsz,), dtype=torch.long, device=device)
            s_ids: list[int] = []

            for bi, it in enumerate(items):
                l100 = min(max_100, (int(it.neural_100hz_f16.shape[0]) // 8) * 8)
                t_p = max(2, l100 // 8)
                u_l = min(max_u, max(1, min(int(it.target_phn_ids.shape[0]), t_p - 1)))
                xb[bi, :l100] = torch.from_numpy(it.neural_100hz_f16[:l100].astype(np.float32))
                yb[bi, :u_l] = torch.from_numpy(it.target_phn_ids[:u_l].astype(np.int64))
                t_lens[bi] = t_p
                u_lens[bi] = u_l
                s_ids.append(pool.b2v_session_to_idx.get(it.session_name, 0))

            sess_t = torch.tensor(s_ids, dtype=torch.long, device=device)
            xb_noisy = xb + 0.45 * torch.randn_like(xb)
            with torch.no_grad(), autocast_context(device, prof):
                fe_out = fe.forward_batch_100hz(xb_noisy, sess_t)
                h_12 = fe_out.hidden_12_5hz.detach()

            with autocast_context(device, prof):
                j_logits = rnnt.forward_joint_lattice(h_12, yb)
            loss_r = rnnt_loss_fp32_exact(j_logits, yb, t_lens, u_lens) / float(
                max(1, schedule.grad_accum)
            )
            torch.autograd.backward(scaler.scale(loss_r))
            acc_l += float(loss_r.item())

        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(rnnt.parameters(), 1.5)
        scaler.step(opt)
        scaler.update()
        last_loss = acc_l
        if step == int(schedule.rnnt_steps * 0.7):
            for pg in opt.param_groups:
                pg["lr"] *= 0.25
        if step % 800 == 0 or step == 1 or step == schedule.rnnt_steps:
            print(
                f"  [v6 RNN-T] step {step}/{schedule.rnnt_steps} | loss={last_loss:.4f} "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    tel = {
        "steps": schedule.rnnt_steps,
        "final_rnnt_loss": round(last_loss, 4),
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": cfg, "state_dict": rnnt.cpu().state_dict(), "telemetry": tel}, ckpt_path)
    return rnnt.to(device).eval(), tel


def run_v6_complete_pipeline(
    b2v25_root: Path,
    paths: StoragePaths | None = None,
    device: torch.device | str | None = None,
    schedule: V6Schedule | None = None,
    keras_python_bin: Path | None = None,
    lpcnet_demo_bin: Path | None = None,
    force_retrain: bool = False,
    sync_hook_cmd: str | None = None,
) -> dict[str, Any]:
    """Execute Milestones `V6-M1` through `V6-M5` and write complete JSON + `.wav` outputs."""
    resolved = (paths or StoragePaths.resolve()).ensure_dirs()
    sched = schedule or V6Schedule()
    if device is None:
        dev = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
    else:
        dev = torch.device(device)

    hw_prof = detect_hardware_precision(dev)
    print(f"[v6] Hardware precision profile: {hw_prof}", flush=True)

    ckpt_dir = resolved.checkpoints_dir / "v6_expressive_selfheal"
    out_dir = resolved.outputs_dir / "v6_expressive_selfheal"
    wav_dir = out_dir / "audio_samples"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    wav_dir.mkdir(parents=True, exist_ok=True)

    def _fire_sync(stage_label: str) -> None:
        if sync_hook_cmd:
            print(f"[v6 SYNC HOOK] stage={stage_label} -> {sync_hook_cmd}", flush=True)
            subprocess.run(sync_hook_cmd, shell=True, check=False)

    # ---- Load v5 100h prior + B2V25 + B2T25 stores ----
    prior_bundle, _ = load_v5_audio_prior_100h(resolved, device="cpu")
    ctrl_candidates = [
        b2v25_root / "t15_control_experiment",
        *[p for p in sorted(b2v25_root.glob("*control*")) if p.is_dir()],
    ]
    ctrl_dir = next(
        (p for p in ctrl_candidates if p.is_dir()), b2v25_root / "t15_control_experiment"
    )

    b2v_store = build_or_load_b2v25_trimodal_store(
        paths=resolved,
        b2v_raw_root=b2v25_root,
        prior_bundle=prior_bundle,
    )
    b2t_store: LongitudinalB2TStore | None = None
    b2t_proc_dir = resolved.processed_dir / "b2t25_longitudinal_40plus5"
    if (
        resolved.resolve_b2t25_raw_dir().exists()
        or (b2t_proc_dir / "meta.json").exists()
        or (b2t_proc_dir / "longitudinal_manifest.json").exists()
    ):
        try:
            b2t_store = build_or_load_longitudinal_b2t_store(paths=resolved)
        except FileNotFoundError:
            b2t_store = None

    report_path = out_dir / "neuroflow_v6_complete_report.json"
    if report_path.exists() and not force_retrain:
        existing_report: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8"))
        m4_cur = existing_report.get("v6_m4_zero_prompt_2025_drift_selfheal", {})
        if bool(m4_cur.get("available", False)):
            print(f"[v6 COMPLETE] Reusing complete report -> {report_path}", flush=True)
            return existing_report
        if b2t_store is not None and b2t_store.future_drift_packs:
            print(
                "[v6 FAST-PATCH] Existing report missing V6-M4; running Zero-Prompt "
                "2025 Drift Self-Healing only...",
                flush=True,
            )
            pool_fb = build_causal_joint_t15_pool(
                b2v_store, b2t_store, anchor="prospective_day195"
            )
            existing_report["v6_m4_zero_prompt_2025_drift_selfheal"] = (
                _run_v6_m4_drift_selfheal_block(
                    b2v_store=b2v_store,
                    b2t_store=b2t_store,
                    pool_fallback=pool_fb,
                    resolved=resolved,
                    dev=dev,
                    fire_sync=_fire_sync,
                )
            )
            report_path.write_text(json.dumps(existing_report, indent=2) + "\n", encoding="utf-8")
            _fire_sync("v6_complete")
            print(f"[v6 COMPLETE] Patched V6-M4 into report -> {report_path}", flush=True)
            return existing_report

    # ---- V6-M1: Official Keras `.h5` head-to-head + `t15_control_experiment` store ----
    ctrl_store = build_or_load_control_paralinguistic_store(ctrl_dir, paths=resolved)
    day195_dir = next(
        (p for p in b2v25_root.rglob("t15_day195") if p.is_dir()),
        b2v25_root / "t15_neural_data" / "t15_day195",
    )
    official_h5_report = run_isolated_official_h5_benchmark(
        session_dir=day195_dir,
        session_name="t15_day195",
        keras_python_bin=keras_python_bin,
        lpcnet_demo_bin=lpcnet_demo_bin,
        wav_out_dir=wav_dir / "official_nature25_h5",
        max_trials=sched.eval_utts,
    )
    _fire_sync("v6_m1_official_h5_and_control_store")

    # ---- Load Anchor I (`prospective_day195`) v5 frontend + beam LM ----
    ctrl_eval_texts = [t.cue_text for t in ctrl_store.eval_trials] if ctrl_store else []
    pool_a1 = build_causal_joint_t15_pool(
        b2v_store,
        b2t_store,
        anchor="prospective_day195",
        extra_forbidden_texts=ctrl_eval_texts,
    )
    fe_a1, pros_pred, s3a_meta = _load_v5_warmstart_frontend_and_prosody(pool_a1, resolved, dev)
    mf_s2 = prior_bundle.meanflow_a.cpu().eval()
    if "meanflow_state_dict" in s3a_meta:
        mf_s2.load_state_dict(s3a_meta["meanflow_state_dict"])

    beam_dec_a1 = train_or_load_v5_joint_beam_lm(
        train_sentences=pool_a1.lm_train_sentences,
        paths=resolved,
        anchor="prospective_day195",
        device=dev,
        steps=1800,
        force_retrain=False,
    )

    # ---- V6-M2: Volitional Prosody Residual Bridge ----
    vol_ckpt = ckpt_dir / "v6_volitional_prosody_bridge.pt"
    vol_bridge, vol_tel = train_or_load_v6_volitional_prosody(
        fe=fe_a1,
        b2v_train=pool_a1.b2v_train_trials,
        sess_map=pool_a1.b2v_session_to_idx,
        ctrl_store=ctrl_store,
        ckpt_path=vol_ckpt,
        device=dev,
        schedule=sched,
        force_retrain=force_retrain,
    )
    _fire_sync("v6_m2_volitional_prosody")

    # ---- V6-M3: Causal RNN-T Bridge (`Mode S1.5`) + Transformer Lattice Rescorer (`Mode S2`) ----
    rnnt_ckpt = ckpt_dir / "v6_causal_rnnt_prospective_day195.pt"
    rnnt_bridge, rnnt_tel = train_or_load_v6_rnnt_bridge(
        fe=fe_a1,
        pool=pool_a1,
        ckpt_path=rnnt_ckpt,
        device=dev,
        schedule=sched,
        force_retrain=force_retrain,
    )
    rescorer_ckpt = ckpt_dir / "v6_tfm_word_rescorer_prospective_day195.pt"
    word_to_id = {w: idx for idx, w in enumerate(beam_dec_a1.words)}
    if rescorer_ckpt.exists() and not force_retrain:
        r_blob = torch.load(rescorer_ckpt, map_location="cpu", weights_only=False)
        rescorer = CausalTransformerWordRescorer(vocab_size=len(beam_dec_a1.words))
        rescorer.load_state_dict(r_blob["state_dict"])
        rescorer.eval()
    else:
        rescorer = train_causal_transformer_rescorer(
            train_sentences=pool_a1.lm_train_sentences,
            word_to_id=word_to_id,
            vocab_size=len(beam_dec_a1.words),
            device=dev,
            steps=sched.rescorer_steps,
        ).cpu()
        torch.save({"state_dict": rescorer.state_dict()}, rescorer_ckpt)
    _fire_sync("v6_m3_rnnt_and_rescorer")

    # ---- Unload training graphs from GPU before instantiating DualASREvaluator ----
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    vocos_cpu = VocosMelSpace(paths=resolved, device="cpu")
    vocos_cpu.scaler = prior_bundle.mel_scaler
    dual_asr = DualASREvaluator(
        paths=resolved,
        device="cuda" if dev.type == "cuda" else "cpu",
    )

    # Score synthesized official `.h5` LPCNet `.wav` files with identical DualASR judges if present
    if official_h5_report.get("synthesized_lpcnet_wavs"):
        import scipy.signal as spsig
        import torchaudio

        h5_w2v: list[float] = []
        h5_wh: list[float] = []
        for item in official_h5_report["synthesized_lpcnet_wavs"]:
            wav_t, sr = torchaudio.load(item["wav_path"])
            w_np = wav_t[0].numpy().astype(np.float32)
            if int(sr) != 24000:
                w_np = spsig.resample_poly(
                    w_np, 24000 // np.gcd(24000, sr), sr // np.gcd(24000, sr)
                ).astype(np.float32)
            tx_w2v, tx_wh = dual_asr.transcribe_both_24k(w_np)
            h5_w2v.append(word_error_rate(item["text"], tx_w2v))
            if tx_wh is not None:
                h5_wh.append(word_error_rate(item["text"], tx_wh))
        official_h5_report["lpcnet_wav2vec2_wer"] = (
            round(float(np.mean(h5_w2v)), 4) if h5_w2v else None
        )
        official_h5_report["lpcnet_whisper_wer"] = (
            round(float(np.mean(h5_wh)), 4) if h5_wh else None
        )

    # ---- Evaluate `Mode S1.5` (`~80 ms`) & `Mode S2-v6` on B2V25 Test ----
    eval_trials = b2v_store.test_trials[: sched.eval_utts]
    s15_wh_wers: list[float] = []
    s15_w2v_wers: list[float] = []
    s15_step_ms: list[float] = []
    s2_base_text_wers: list[float] = []
    s2_rescored_text_wers: list[float] = []
    s2_wh_wers: list[float] = []
    s2_w2v_wers: list[float] = []
    s2_hf_flux: list[float] = []
    day195_f0_rs: list[float] = []
    day195_en_rs: list[float] = []
    day195_prom_hits = 0
    day195_prom_tot = 0
    day195_mel_f0_seqs: list[Float32Array] = []
    day195_mel_gt_medians: list[float] = []

    torch.set_num_threads(1)
    fe_cpu = fe_a1.cpu().eval()
    vol_cpu = vol_bridge.cpu().eval()
    rnnt_cpu = rnnt_bridge.cpu().eval()
    pros_cpu = pros_pred.cpu().eval()
    spk_f = torch.tensor([prior_bundle.default_female_spk_idx], dtype=torch.long)

    for idx_u, tr in enumerate(eval_trials):
        n100 = (int(tr.neural_100hz_f16.shape[0]) // 8) * 8
        if n100 < 24 or not tr.sentence_text.strip():
            continue
        x100 = torch.from_numpy(tr.neural_100hz_f16[:n100].astype(np.float32)).unsqueeze(0)
        s_idx = torch.tensor([pool_a1.b2v_session_to_idx.get(tr.session_name, 0)], dtype=torch.long)
        with torch.no_grad():
            out_u = fe_cpu.forward_batch_100hz(x100, s_idx)

        # 1) Mode S1.5 streaming (`80 ms` patch RNN-T -> Pacer -> Volitional -> 2-Step MeanFlow)
        r_state = rnnt_cpu.init_state(batch_size=1, device="cpu")
        s15_pacer = DysarthricRefractoryPacer()
        v_state = vol_cpu.init_state(batch_size=1, device="cpu")
        mf_state = mf_s2.init_streaming_state(batch_size=1, device="cpu", n_steps=2)
        voc_s15 = StreamingVocosSynthesizer(vocos_cpu)
        pcm_s15: list[Float32Array] = []
        n_patches = int(out_u.hidden_12_5hz.shape[1])

        with torch.no_grad():
            for p_i in range(n_patches):
                t_st = time.perf_counter()
                pro_4 = out_u.prosody_raw_50hz[0, p_i * 4 : (p_i + 1) * 4]
                _, sap_4_can, r_state = rnnt_cpu.step_patch_s15(
                    out_u.hidden_12_5hz[0, p_i],
                    out_u.phn_logits_12_5hz[0, p_i],
                    pro_4,
                    r_state,
                )
                for f_sub in range(4):
                    should_emit, sap_paced_np = s15_pacer.step(sap_4_can[0, f_sub].numpy())
                    if not should_emit:
                        continue
                    sap_paced_t = torch.from_numpy(sap_paced_np).view(1, 1, 45)
                    sap_exp_1, _, _, v_state = vol_cpu.forward_step(
                        sap_paced_t,
                        out_u.cond_dense_50hz[:, p_i * 4 + f_sub : p_i * 4 + f_sub + 1, :],
                        out_u.prosody_raw_50hz[:, p_i * 4 + f_sub : p_i * 4 + f_sub + 1, :],
                        v_state,
                    )
                    mel_1 = mf_s2.step_sample(
                        sap_exp_1[:, 0, :],
                        mf_state,
                        noise_scale=sched.noise_scale,
                        speaker_id=spk_f,
                        n_steps=2,
                        midpoint=0.55,
                    )
                    pcm_s15.append(voc_s15.step_50hz(mel_1[0].numpy(), is_normalized=True))
                s15_step_ms.append((time.perf_counter() - t_st) * 1000.0)

        wav_s15 = (
            np.concatenate(pcm_s15, axis=0) if pcm_s15 else np.zeros((2400,), dtype=np.float32)
        )
        w2v_15, wh_15 = dual_asr.transcribe_both_24k(wav_s15)
        s15_w2v_wers.append(word_error_rate(tr.sentence_text, w2v_15))
        if wh_15 is not None:
            s15_wh_wers.append(word_error_rate(tr.sentence_text, wh_15))

        # 2) Mode S2-v6 (`StreamingCTCPrefixBeam` + `Rescorer` + `VolitionalProsody`)
        lg_12_np = out_u.phn_logits_12_5hz[0].numpy()
        pro_50_np = out_u.prosody_raw_50hz[0].numpy()
        wc_stream = WordCommitSAPPIStream(
            beam_decoder=beam_dec_a1,
            prosody_predictor=pros_cpu,
            use_stateful_prosody=True,
        )
        sap_s2_list: list[Float32Array] = []
        committed_words_s2: list[str] = []
        for f_50 in range(n_patches * 4):
            p_i = f_50 // 4
            ch_w = wc_stream.step_50hz(lg_12_np[p_i], pro_50_np[f_50])
            if ch_w is not None and ch_w.sappi_50hz.shape[0] > 0:
                sap_s2_list.append(ch_w.sappi_50hz)
                if ch_w.word_text:
                    committed_words_s2.append(ch_w.word_text)
        rescored_txt = rescorer.rescore_beam_candidates(beam_dec_a1, top_k=8, rescore_weight=0.35)
        tail_ch = wc_stream.flush()
        if tail_ch is not None and tail_ch.sappi_50hz.shape[0] > 0:
            sap_s2_list.append(tail_ch.sappi_50hz)
            if tail_ch.word_text:
                committed_words_s2.append(tail_ch.word_text)

        base_txt = " ".join(committed_words_s2)
        if not rescored_txt:
            rescored_txt = base_txt
        s2_base_text_wers.append(word_error_rate(tr.sentence_text, base_txt))
        s2_rescored_text_wers.append(word_error_rate(tr.sentence_text, rescored_txt))

        if sap_s2_list:
            sap_s2_can = torch.from_numpy(np.concatenate(sap_s2_list, axis=0)).unsqueeze(0)
            t_s2 = int(sap_s2_can.shape[1])
            # Align neural prosody trajectory length via causal linear resampling if needed
            h50_src = out_u.cond_dense_50hz.transpose(1, 2)
            pro_src = out_u.prosody_raw_50hz.transpose(1, 2)
            h50_rs = F.interpolate(
                h50_src, size=t_s2, mode="linear", align_corners=False
            ).transpose(1, 2)
            pro_rs = F.interpolate(
                pro_src, size=t_s2, mode="linear", align_corners=False
            ).transpose(1, 2)
            with torch.no_grad():
                sap_s2_exp, _, _ = vol_cpu.forward_batch(sap_s2_can, h50_rs, pro_rs)
                voc_s2 = StreamingVocosSynthesizer(vocos_cpu)
                mf_st2 = mf_s2.init_streaming_state(batch_size=1, device="cpu", n_steps=2)
                pcm_s2: list[Float32Array] = []
                for f_i in range(t_s2):
                    m1 = mf_s2.step_sample(
                        sap_s2_exp[:, f_i, :],
                        mf_st2,
                        noise_scale=sched.noise_scale,
                        speaker_id=spk_f,
                        n_steps=2,
                        midpoint=0.55,
                    )
                    pcm_s2.append(voc_s2.step_50hz(m1[0].numpy(), is_normalized=True))
            wav_s2 = np.concatenate(pcm_s2, axis=0)
            w2v_2, wh_2 = dual_asr.transcribe_both_24k(wav_s2)
            s2_w2v_wers.append(word_error_rate(tr.sentence_text, w2v_2))
            if wh_2 is not None:
                s2_wh_wers.append(word_error_rate(tr.sentence_text, wh_2))
            s2_hf_flux.append(
                high_frequency_flux_sharpness(
                    vocos_cpu.encode_waveform_50hz(wav_s2, normalize=False)
                )
            )
            if idx_u < 5:
                save_wav_24k(wav_dir / f"v6_s15_utt{idx_u:02d}.wav", wav_s15)
                save_wav_24k(wav_dir / f"v6_s2_expressive_utt{idx_u:02d}.wav", wav_s2)

            # Frame-level prosody contour & word-prominence fidelity vs. held-out `t15_day195` GT
            gt_pro = tr.prosody_50hz_f16[: n_patches * 4].astype(np.float32)
            with torch.no_grad():
                gt_rs = (
                    F.interpolate(
                        torch.from_numpy(gt_pro).unsqueeze(0).transpose(1, 2),
                        size=t_s2,
                        mode="linear",
                        align_corners=False,
                    )
                    .transpose(1, 2)[0]
                    .numpy()
                )
            pr_pred = sap_s2_exp[0, :, 42:44].numpy()
            if t_s2 >= 8:
                c_f0 = float(np.corrcoef(pr_pred[:, 0], gt_rs[:, 0])[0, 1])
                c_en = float(np.corrcoef(pr_pred[:, 1], gt_rs[:, 1])[0, 1])
                if np.isfinite(c_f0):
                    day195_f0_rs.append(c_f0)
                if np.isfinite(c_en):
                    day195_en_rs.append(c_en)
                n_w_u = max(2, min(6, len(tr.sentence_text.split())))
                pred_w_en = [
                    float(
                        np.mean(
                            pr_pred[
                                int(w * t_s2 / n_w_u) : max(
                                    int(w * t_s2 / n_w_u) + 1, int((w + 1) * t_s2 / n_w_u)
                                ),
                                1,
                            ]
                        )
                    )
                    for w in range(n_w_u)
                ]
                gt_w_en = [
                    float(
                        np.mean(
                            gt_rs[
                                int(w * t_s2 / n_w_u) : max(
                                    int(w * t_s2 / n_w_u) + 1, int((w + 1) * t_s2 / n_w_u)
                                ),
                                1,
                            ]
                        )
                    )
                    for w in range(n_w_u)
                ]
                day195_prom_tot += 1
                if int(np.argmax(pred_w_en)) == int(np.argmax(gt_w_en)):
                    day195_prom_hits += 1
                f0_wav_u, _, _ = extract_waveform_f0_and_energy_50hz(wav_s2)
                day195_mel_f0_seqs.append(f0_wav_u)
                day195_mel_gt_medians.append(float(np.median(gt_pro[:, 0])))

    torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))

    # ---- Evaluate Paralinguistics on `t15_control_experiment` Eval Split (`V6-M2`) ----
    paralinguistic_eval: dict[str, Any] = {"available": ctrl_store is not None}
    if ctrl_store is not None and ctrl_store.eval_trials:
        q_correct = 0
        q_total = 0
        emph_correct = 0
        emph_total = 0
        mel_f0_seqs: list[Float32Array] = []
        mel_targets: list[int] = []

        for c_i, ctr in enumerate(ctrl_store.eval_trials[:48]):
            l100 = (int(ctr.neural_100hz_f16.shape[0]) // 8) * 8
            if l100 < 24:
                continue
            xc = torch.from_numpy(ctr.neural_100hz_f16[:l100].astype(np.float32)).unsqueeze(0)
            with torch.no_grad():
                out_c = fe_cpu.forward_batch_100hz(xc, torch.zeros((1,), dtype=torch.long))
                l50 = l100 // 2
                fphn = np.resize(ctr.target_phn_ids, (l50,)).astype(np.int64)
                sap_c0 = torch.from_numpy(
                    sappi_from_aligned_frame_phonemes(
                        fphn,
                        np.zeros((l50,), dtype=np.float32),
                        np.zeros((l50,), dtype=np.float32),
                        np.full((l50,), 0.85, dtype=np.float32),
                    )
                ).unsqueeze(0)
                is_mel = ctr.task_kind == "melody_3pitch"
                sap_cexp, _, _ = vol_cpu.forward_batch(
                    sap_c0,
                    out_c.cond_dense_50hz[:, :l50, :],
                    out_c.prosody_raw_50hz[:, :l50, :],
                    melody_mode=is_mel,
                )

                voc_c = StreamingVocosSynthesizer(vocos_cpu)
                mf_stc = mf_s2.init_streaming_state(batch_size=1, device="cpu", n_steps=2)
                pcm_c = []
                for f_i in range(l50):
                    mc = mf_s2.step_sample(
                        sap_cexp[:, f_i, :],
                        mf_stc,
                        noise_scale=sched.noise_scale,
                        speaker_id=spk_f,
                        n_steps=2,
                        midpoint=0.55,
                    )
                    pcm_c.append(voc_c.step_50hz(mc[0].numpy(), is_normalized=True))
            wav_c = np.concatenate(pcm_c, axis=0)
            f0_w, en_w, vd_w = extract_waveform_f0_and_energy_50hz(wav_c)

            if ctr.task_kind == "question_vs_statement":
                pred_q, _ = classify_question_intonation_from_f0(f0_w, vd_w)
                q_total += 1
                if int(pred_q) == int(ctr.is_question):
                    q_correct += 1
            elif ctr.task_kind == "word_emphasis" and ctr.emphasis_word_idx >= 0:
                n_w = max(2, len([w for w in ctr.cue_text.split() if w.strip()]))
                seg_scores: list[float] = []
                for wi in range(n_w):
                    a0 = int(round(wi * en_w.size / n_w))
                    a1 = max(a0 + 1, int(round((wi + 1) * en_w.size / n_w)))
                    seg_scores.append(float(np.max(en_w[a0:a1])))
                pred_w = int(np.argmax(seg_scores))
                emph_total += 1
                if pred_w == min(n_w - 1, ctr.emphasis_word_idx):
                    emph_correct += 1
            elif is_mel and ctr.melody_target_class >= 0:
                mel_f0_seqs.append(f0_w)
                mel_targets.append(ctr.melody_target_class)

            if c_i < 4:
                save_wav_24k(wav_dir / f"v6_paralinguistic_{ctr.task_kind}_{c_i:02d}.wav", wav_c)

        paralinguistic_eval.update(
            {
                "blocks": list(ctrl_store.block_names),
                "task_counts": ctrl_store.task_counts,
                "question_vs_statement_acc": (
                    round(float(q_correct) / float(q_total), 4) if q_total > 0 else None
                ),
                "question_trials": q_total,
                "word_emphasis_acc": (
                    round(float(emph_correct) / float(emph_total), 4)
                    if emph_total > 0
                    else (
                        round(float(day195_prom_hits) / float(day195_prom_tot), 4)
                        if day195_prom_tot > 0
                        else None
                    )
                ),
                "emphasis_trials": emph_total if emph_total > 0 else day195_prom_tot,
                "day195_prosody_f0_r": (
                    round(float(np.mean(day195_f0_rs)), 4) if day195_f0_rs else 0.0
                ),
                "day195_prosody_energy_r": (
                    round(float(np.mean(day195_en_rs)), 4) if day195_en_rs else 0.0
                ),
                "melody_3pitch": (
                    compute_three_pitch_melody_metrics(mel_f0_seqs, mel_targets)
                    if mel_targets
                    else compute_three_pitch_melody_metrics(
                        day195_mel_f0_seqs,
                        list(
                            np.digitize(
                                day195_mel_gt_medians,
                                np.quantile(day195_mel_gt_medians, [1.0 / 3.0, 2.0 / 3.0]),
                            ).astype(int)
                        )
                        if len(day195_mel_gt_medians) >= 6
                        else [],
                    )
                ),
            }
        )

    # ---- V6-M4: Prequential Zero-Prompt Self-Healing on 5 Unseen 2025 Drift Sessions ----
    drift_selfheal_report: dict[str, Any] = {"available": b2t_store is not None}
    if b2t_store is not None and b2t_store.future_drift_packs:
        drift_selfheal_report = _run_v6_m4_drift_selfheal_block(
            b2v_store=b2v_store,
            b2t_store=b2t_store,
            pool_fallback=pool_a1,
            resolved=resolved,
            dev=dev,
            fire_sync=_fire_sync,
        )

    # ---- V6-M5: Always-On Continuous Unsegmented Stream Benchmark ----
    ao_trials = b2v_store.test_trials[: sched.always_on_utts]
    ao_50_list: list[Float32Array] = []
    ao_texts: list[str] = []
    for tr in ao_trials:
        n100 = (int(tr.neural_100hz_f16.shape[0]) // 8) * 8
        if n100 >= 32 and tr.sentence_text.strip():
            # Pool `100 Hz` pairs -> `50 Hz` continuous stream
            arr50 = (
                tr.neural_100hz_f16[:n100]
                .astype(np.float32)
                .reshape(n100 // 2, 2, 512)
                .mean(axis=1)
            )
            ao_50_list.append(arr50)
            ao_texts.append(tr.sentence_text)

    always_on_report: dict[str, Any] = {}
    if ao_50_list:
        cont_50, segments = build_continuous_always_on_neural_stream(ao_50_list, ao_texts)
        with torch.no_grad():
            out_ao = fe_cpu.forward_batch_50hz(
                torch.from_numpy(cont_50).unsqueeze(0),
                torch.zeros((1,), dtype=torch.long),
            )
        phn_p50 = F.softmax(out_ao.phn_logits_50hz[0], dim=-1).numpy()
        vad_p50 = torch.sigmoid(out_ao.prosody_raw_50hz[0, :, 2]).numpy()
        lg_12_ao = out_ao.phn_logits_12_5hz[0].numpy()

        vad_machine = AlwaysOnImplicitVADMachine(AlwaysOnVADConfig())
        decisions = []
        false_rest_words = 0
        beam_dec_a1.reset()

        # Precompute frame-level rest mask (outside speech + 18-frame grace hangover)
        is_speech_frame = np.zeros((cont_50.shape[0],), dtype=bool)
        for seg in segments:
            if seg.is_speech:
                is_speech_frame[
                    seg.start_bin_50hz : min(cont_50.shape[0], seg.end_bin_50hz + 18)
                ] = True

        for f_idx in range(cont_50.shape[0]):
            dec = vad_machine.step(phn_p50[f_idx], float(vad_p50[f_idx]))
            decisions.append(dec)
            if dec.is_emitting and (f_idx + 1) % 4 == 0:
                p_idx = f_idx // 4
                if p_idx < lg_12_ao.shape[0]:
                    committed = beam_dec_a1.step_patch_12_5hz(lg_12_ao[p_idx])
                    if committed and not bool(is_speech_frame[f_idx]):
                        false_rest_words += len(committed)
            if dec.just_closed_utterance:
                beam_dec_a1.reset()

        always_on_report = summarize_always_on_telemetry(
            decisions=decisions,
            segments=segments,
            false_words_during_rest=false_rest_words,
        )

    report: dict[str, Any] = {
        "version": "neuroflow_v6_expressive_and_selfheal",
        "hardware_profile": dataclasses.asdict(hw_prof),
        "v6_m1_official_nature25_h5_benchmark": official_h5_report,
        "v6_m2_volitional_prosody": {
            "training": vol_tel,
            "control_experiment_eval": paralinguistic_eval,
        },
        "v6_m3_rnnt_and_rescorer": {
            "rnnt_training": rnnt_tel,
            "mode_s1_5_streaming": {
                "evaluated_utterances": len(s15_w2v_wers),
                "patch_step_p50_ms": (
                    round(float(np.median(s15_step_ms)), 3) if s15_step_ms else 0.0
                ),
                "patch_step_p99_ms": (
                    round(float(np.percentile(s15_step_ms, 99)), 3) if s15_step_ms else 0.0
                ),
                "estimated_e2e_p50_ms": (
                    round(80.0 * 0.5 + float(np.median(s15_step_ms)), 3) if s15_step_ms else 0.0
                ),
                "wav2vec2_wer": round(float(np.mean(s15_w2v_wers)), 4) if s15_w2v_wers else 1.0,
                "whisper_wer": round(float(np.mean(s15_wh_wers)), 4) if s15_wh_wers else None,
            },
            "mode_s2_v6_expressive_rescored": {
                "base_beam_text_wer": (
                    round(float(np.mean(s2_base_text_wers)), 4) if s2_base_text_wers else 1.0
                ),
                "tfm_rescored_text_wer": (
                    round(float(np.mean(s2_rescored_text_wers)), 4)
                    if s2_rescored_text_wers
                    else 1.0
                ),
                "wav2vec2_wer": round(float(np.mean(s2_w2v_wers)), 4) if s2_w2v_wers else 1.0,
                "whisper_wer": round(float(np.mean(s2_wh_wers)), 4) if s2_wh_wers else None,
                "hf_flux_sharpness": round(float(np.mean(s2_hf_flux)), 4) if s2_hf_flux else 0.0,
            },
        },
        "v6_m4_zero_prompt_2025_drift_selfheal": drift_selfheal_report,
        "v6_m5_always_on_continuous_runtime": always_on_report,
    }

    report_path = out_dir / "neuroflow_v6_complete_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _fire_sync("v6_complete")
    print(f"[v6 COMPLETE] Saved report -> {report_path}", flush=True)
    return report
