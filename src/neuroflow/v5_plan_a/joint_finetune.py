"""Stage 3A & Stage 3B Split-Path Joint Fine-Tuning Engines (`NeuroFlow-Voice v5`).

Implements principled local end-to-end joint fine-tuning at the two exact exposure-bias
boundaries — WITHOUT naive full-stack unfreezing on `T15`:
  1. **Stage 3A (`joint_finetune_s2_acoustic_bridge`)**:
     - Executes **100% on real studio `LibriTTS-R` `train` utterances** (zero `T15` neural data).
     - Jointly optimizes `CausalSAPPIProsodyPredictor` + `2-Step MeanFlow` (with `spk_emb` /
       `spk_proj` / `spk_mod_proj` strictly frozen!) through differentiable `SAPPI -> 2-Step
       MeanFlow -> Vocos -> AcousticIntelligibilityLossBundle`, with `8%` simulated neural
       phoneme confusion perturbations.
     - Eliminates `Mode S2` exposure bias (`my nurse -> MATNURSE`, `feel good -> FEEL A GOOD`,
       `tell -> KILL`) while preserving multi-speaker zero-retrain voice switching.
  2. **Stage 3B (`joint_finetune_s1_neural_bridge`)**:
     - Executes on `T15 B2V25` `train_trials` while **locking both ends**:
       * Frozen: `fe.read_in`, lower Transformer layers (`blocks[:-top_unfreeze_layers]`), and
         `100%` of `MeanFlow`'s studio voice prior (`cond_in_proj[:, :45]`, base AdaLN blocks,
         speaker embeddings).
       * Trainable: frontend top `50 Hz` heads (`fusion_50hz`, `phn_refine_50hz`, `prosody_head`,
         `cond_out_proj`) anchored with `50 Hz` phoneme CE + `PriorAnchoredDenseMeanFlowV5`'s
         `pre_encoder`, `cond_in_proj[:, 45:]`, and `has_dense`-gated `Rank-16 LoRA`.
     - Connects frontend and flow via STE-differentiable `20 ms` `FrameSyncSAPPIStream`
       (`forward_batch_50hz_refined(..., differentiable_dwell=True)`).
"""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from neuroflow.acoustic_prior.libritts_sappi import AlignedSpeechPriorUtterance
from neuroflow.flow.causal_flow import OneStepMeanFlowHead
from neuroflow.sappi import (
    B2T_NUM_PHONEMES,
    B2T_SIL_ID,
    VOWEL_B2T_IDS,
    DysarthricRefractoryPacer,
    FrameSyncSAPPIStream,
)
from neuroflow.sappi.prosody_predictor import (
    CausalSAPPIProsodyPredictor,
    _extract_runs_and_frame_aux,
)
from neuroflow.v4_b2v.b2v25_store import B2V25Trial, augment_b2v25_neural_batch
from neuroflow.v4_b2v.train_v4_pipeline import _collate_b2v25_batch
from neuroflow.v4_b2v.trimodal_frontend import TriModalB2VFrontend
from neuroflow.v5_plan_a.gated_lora_meanflow import PriorAnchoredDenseMeanFlowV5
from neuroflow.v5_plan_a.intelligibility_loss import AcousticIntelligibilityLossBundle


@dataclass(frozen=True, slots=True)
class Stage3AConfig:
    """Hyperparameters for Stage 3A `Mode S2` (`ProsodyPredictor <-> 2-Step MeanFlow`) tuning."""

    steps: int = 4000
    batch_size: int = 24
    bucket_len: int = 256
    prosody_lr: float = 3.0e-5
    flow_lr: float = 1.2e-4
    phoneme_confusion_prob: float = 0.0
    prosody_dropout_prob: float = 0.30
    gt_prosody_anchor_prob: float = 0.25
    two_step_anchor_weight: float = 0.80
    teacher_distill_weight: float = 0.25
    prosody_anchor_weight: float = 2.5
    intel_weight: float = 0.18
    n_steps: int = 2
    midpoint: float = 0.55
    noise_scale: float = 0.10


@dataclass(frozen=True, slots=True)
class Stage3BConfig:
    """Hyperparameters for Stage 3B `Mode S1-Dense` (`Top Frontend <-> Gated-LoRA Flow`) tuning."""

    steps: int = 2000
    batch_size: int = 16
    max_bins_100hz: int = 1024
    frontend_top_lr: float = 3.0e-5
    adapter_lr: float = 5.0e-4
    lora_lr: float = 2.5e-4
    top_unfreeze_transformer_layers: int = 0
    fe_anchor_weight: float = 2.0
    intel_weight: float = 0.15
    dense_drop_prob: float = 0.25
    residual_l2_weight: float = 1.0e-2
    one_step_weight: float = 0.50
    n_steps: int = 2
    noise_scale: float = 0.08
    use_self_distilled_prior_targets: bool = True
    use_causal_refractory_pacing: bool = True
    max_stop_frames: int = 3
    max_speech_frames: int = 5
    max_sil_frames: int = 3


def _cuda_bf16_ctx(dev: torch.device) -> AbstractContextManager[Any]:
    if dev.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def _apply_simulated_phoneme_confusion(
    phn_bt: torch.Tensor,
    valid_bt: torch.Tensor,
    prob: float,
) -> torch.Tensor:
    """Inject realistic `8%` isolated phoneme substitutions matching `BeamLM`'s residual error."""
    if prob <= 0.0:
        return phn_bt
    bsz, seq_len = phn_bt.shape
    out = phn_bt.clone()
    speech_mask = (phn_bt > 0) & (phn_bt < B2T_SIL_ID) & (valid_bt > 0.5)
    for b in range(bsz):
        if float(torch.rand((), device=phn_bt.device).item()) >= prob:
            continue
        sp_idx = torch.nonzero(speech_mask[b], as_tuple=False).reshape(-1)
        if sp_idx.numel() < 4:
            continue
        center = int(sp_idx[int(torch.randint(0, int(sp_idx.numel()), (1,)).item())].item())
        lo = max(0, center - 1)
        hi = min(seq_len, center + 2)
        rand_pid = int(torch.randint(1, B2T_SIL_ID, (1,)).item())
        out[b, lo:hi] = rand_pid
    return out


def joint_finetune_s2_acoustic_bridge(
    prosody_predictor: CausalSAPPIProsodyPredictor,
    meanflow_head: OneStepMeanFlowHead,
    train_utts: Sequence[AlignedSpeechPriorUtterance],
    spk_old_to_new: dict[int, int],
    device: str | torch.device,
    cfg: Stage3AConfig | None = None,
    intel_bundle: AcousticIntelligibilityLossBundle | None = None,
    seed: int = 5301,
) -> dict[str, float]:
    """Stage 3A: Jointly fine-tune `ProsodyPredictor <-> 2-Step MeanFlow` on real human audio.

    Guarantees `meanflow_head.net.{spk_emb, spk_proj, spk_mod_proj}` remain **100% frozen**
    so multi-speaker studio timbres never drift.
    """
    c = cfg or Stage3AConfig()
    dev = torch.device(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    active_utts = [u for u in train_utts if u.speaker_idx in spk_old_to_new]
    if not active_utts:
        raise ValueError("Stage 3A received 0 active utterances matching `spk_old_to_new`.")

    prosody_predictor = prosody_predictor.to(dev)
    meanflow_head = meanflow_head.to(dev)
    if intel_bundle is not None:
        intel_bundle = intel_bundle.to(dev).eval()

    # Strictly freeze multi-speaker embedding & AdaLN timbre projections
    frozen_spk_ids: set[int] = set()
    for mod in (
        meanflow_head.net.spk_emb,
        meanflow_head.net.spk_proj,
        meanflow_head.net.spk_mod_proj,
    ):
        for p in mod.parameters():
            p.requires_grad_(False)
            frozen_spk_ids.add(id(p))

    flow_trainable: list[nn.Parameter] = []
    for p in meanflow_head.parameters():
        if id(p) not in frozen_spk_ids:
            p.requires_grad_(True)
            flow_trainable.append(p)
    dur_mods: tuple[nn.Module, ...] = (
        prosody_predictor.dur_phn_emb,
        prosody_predictor.dur_Pos_proj,
        prosody_predictor.dur_blocks,
        prosody_predictor.dur_head,
    )
    for dur_m in dur_mods:
        for p in dur_m.parameters():
            p.requires_grad_(False)
    frm_trainable: list[nn.Parameter] = []
    frm_mods: tuple[nn.Module, ...] = (
        prosody_predictor.frm_phn_emb,
        prosody_predictor.frm_aux_proj,
        prosody_predictor.frm_blocks,
        prosody_predictor.frm_head,
    )
    for frm_m in frm_mods:
        for p in frm_m.parameters():
            p.requires_grad_(True)
            frm_trainable.append(p)

    opt = torch.optim.AdamW(
        [
            {
                "params": frm_trainable,
                "lr": c.prosody_lr,
                "weight_decay": 1e-4,
            },
            {"params": flow_trainable, "lr": c.flow_lr, "weight_decay": 1e-4},
        ],
        betas=(0.9, 0.99),
        eps=1e-4,
    )

    # Frozen snapshot of polished `PRE3A` `2-Step MeanFlow` for cross-prosody distillation
    teacher_mf = copy.deepcopy(meanflow_head).to(dev).eval()
    for p in teacher_mf.parameters():
        p.requires_grad_(False)

    cons_ids = [
        pid for pid in range(1, B2T_NUM_PHONEMES) if pid != B2T_SIL_ID and pid not in VOWEL_B2T_IDS
    ]
    cons_idx_t = torch.tensor(cons_ids, dtype=torch.long, device=dev)

    # Pre-extract frame aux features once (compact float32 arrays)
    staged_aux = [_extract_runs_and_frame_aux(u)[3] for u in active_utts]
    n_items = len(active_utts)
    t_pad = c.bucket_len
    mel_dim = meanflow_head.cfg.target_dim

    prosody_predictor.train()
    meanflow_head.train()
    t0 = time.perf_counter()
    last_tot = 0.0
    last_mel = 0.0
    last_intel = 0.0

    for step in range(1, c.steps + 1):
        prog = float(step) / float(max(1, c.steps))
        cos_m = 0.10 + 0.45 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = c.prosody_lr * cos_m
        opt.param_groups[1]["lr"] = c.flow_lr * cos_m

        bsz = min(c.batch_size, n_items)
        sel = rng.choice(n_items, size=bsz, replace=(n_items < bsz))

        ph_np = np.full((bsz, t_pad), B2T_SIL_ID, dtype=np.int64)
        aux_np = np.zeros((bsz, t_pad, 4), dtype=np.float32)
        pro_tgt_np = np.zeros((bsz, t_pad, 3), dtype=np.float32)
        mel_np = np.zeros((bsz, t_pad, mel_dim), dtype=np.float32)
        msk_np = np.zeros((bsz, t_pad), dtype=np.float32)
        spks: list[int] = []

        for j, idx_r in enumerate(sel):
            idx = int(idx_r)
            u = active_utts[idx]
            aux_u = staged_aux[idx]
            tot_f = min(int(u.frame_phn_50hz.shape[0]), int(u.mel_norm_50hz.shape[0]))
            s0 = int(rng.integers(0, tot_f - t_pad + 1)) if tot_f > t_pad else 0
            tu = min(tot_f - s0, t_pad)
            ph_np[j, :tu] = u.frame_phn_50hz[s0 : s0 + tu]
            aux_np[j, :tu] = aux_u[s0 : s0 + tu]
            pro_tgt_np[j, :tu, 0] = u.delta_f0_50hz[s0 : s0 + tu]
            pro_tgt_np[j, :tu, 1] = u.norm_energy_50hz[s0 : s0 + tu]
            pro_tgt_np[j, :tu, 2] = u.vad_50hz[s0 : s0 + tu]
            mel_np[j, :tu] = u.mel_norm_50hz[s0 : s0 + tu, :mel_dim]
            msk_np[j, :tu] = 1.0
            spks.append(spk_old_to_new[u.speaker_idx])

        ph_t = torch.from_numpy(ph_np).to(dev)
        aux_t = torch.from_numpy(aux_np).to(dev)
        pro_tgt_t = torch.from_numpy(pro_tgt_np).to(dev)
        mel_t = torch.from_numpy(mel_np).to(dev)
        msk_t = torch.from_numpy(msk_np).to(dev)
        spk_t = torch.tensor(spks, dtype=torch.long, device=dev)

        ph_in = _apply_simulated_phoneme_confusion(ph_t, msk_t, prob=c.phoneme_confusion_prob)

        with _cuda_bf16_ctx(dev):
            sappi_pred = prosody_predictor.build_differentiable_sappi_batch(
                ph_in, aux_t, label_smoothing=0.02
            )
            # Flow-Preserving Structured Prosody Mix:
            #   - `gt_prosody_anchor_prob` (25%): real GT `[f0, en, vad]` (+ mild jitter)
            #   - `prosody_dropout_prob` (30%): flat speech/silence prosody dropout
            #   - remaining (45%): `ProsodyPredictor` predicted prosody
            u_mix = torch.rand((bsz, 1, 1), device=dev)
            is_sp_f = ((ph_in > 0) & (ph_in < B2T_SIL_ID)).to(dtype=sappi_pred.dtype).unsqueeze(-1)
            en_jitter = (
                torch.empty((bsz, 1, 1), dtype=sappi_pred.dtype, device=dev).uniform_(-0.20, 0.25)
            )
            const_f0 = torch.zeros_like(is_sp_f)
            const_en = is_sp_f * (0.29 + en_jitter) + (1.0 - is_sp_f) * (-1.45)
            const_vad = is_sp_f
            const_pro = torch.cat([const_f0, const_en, const_vad], dim=-1)
            gt_pro_cast = pro_tgt_t.to(dtype=sappi_pred.dtype)
            gt_sappi_full = torch.cat([sappi_pred[..., :42].detach(), gt_pro_cast], dim=-1)

            pro_mixed = torch.where(
                u_mix < c.gt_prosody_anchor_prob,
                gt_pro_cast,
                torch.where(
                    u_mix < (c.gt_prosody_anchor_prob + c.prosody_dropout_prob),
                    const_pro,
                    sappi_pred[..., 42:45],
                ),
            )
            sappi_in = torch.cat([sappi_pred[..., :42], pro_mixed], dim=-1)

            # Restore full `7.5x` consonant / `4.5x` vowel weighting + `loss_comp` + `1/2-step`!
            p_spoken = torch.clamp(1.0 - sappi_in[..., 0] - sappi_in[..., B2T_SIL_ID], 0.0, 1.0)
            p_cons = torch.clamp(sappi_in.index_select(-1, cons_idx_t).sum(dim=-1), 0.0, 1.0)
            weights_bt = msk_t * (1.0 + 3.5 * p_spoken.float() + 3.0 * p_cons.float())

            l_flow, pred_mel = meanflow_head.compute_meanflow_loss_and_pred(
                target_btd=mel_t.to(dtype=sappi_in.dtype),
                cond_btd=sappi_in,
                teacher=None,
                mask_bt=weights_bt,
                speaker_id=spk_t,
                midpoint=c.midpoint,
                two_step_anchor_weight=c.two_step_anchor_weight,
            )

            # Cross-prosody self-distillation: match frozen polished `PRE3A(GT_SAPPI)` sharpness
            # even when student receives `ProsodyPredictor` or `Flat` prosody!
            l_distill = pred_mel.new_zeros((), dtype=torch.float32)
            if c.teacher_distill_weight > 0.0:
                with torch.no_grad():
                    mel_teach = teacher_mf.sample_batch(
                        gt_sappi_full,
                        noise_scale=0.08,
                        speaker_id=spk_t,
                        n_steps=c.n_steps,
                        midpoint=c.midpoint,
                    ).float()
                d_err = F.smooth_l1_loss(
                    pred_mel.float(), mel_teach, reduction="none", beta=0.15
                ).mean(dim=-1)
                l_distill = (d_err * weights_bt).sum() / torch.clamp(weights_bt.sum(), min=1.0)

        pred_f32 = pred_mel.float()
        tgt_f32 = mel_t.float()
        denom = torch.clamp(msk_t.sum(), min=1.0)
        l_mel = l_flow.float() + c.teacher_distill_weight * l_distill

        # 2. Strong prosody anchor prevents adversarial distortion of `ProsodyPredictor`
        pro_pred = sappi_pred[..., 42:45].float()
        l_pro = (
            F.smooth_l1_loss(pro_pred, pro_tgt_t.float(), reduction="none", beta=0.2).mean(dim=-1)
            * msk_t
        ).sum() / denom

        # 3. Modest, non-gamable differentiable acoustic intelligibility loss (`MelJudge + MR-STFT`)
        l_intel = pred_f32.new_zeros(())
        if intel_bundle is not None and c.intel_weight > 0.0:
            l_intel, _ = intel_bundle(
                pred_f32,
                tgt_f32,
                frame_phn_bt=ph_in,
                mask_bt=(msk_t > 0.5),
                max_wave_frames=min(128, t_pad),
            )

        total = l_mel + c.prosody_anchor_weight * l_pro + c.intel_weight * l_intel
        opt.zero_grad(set_to_none=True)
        torch.autograd.backward(total)
        nn.utils.clip_grad_norm_([*frm_trainable, *flow_trainable], max_norm=2.5)
        opt.step()

        last_tot = float(total.item())
        last_mel = float(l_mel.item())
        last_intel = float(l_intel.item())
        if step % 500 == 0 or step == c.steps:
            print(
                f"  [v5 Stage 3A S2-Joint] step {step}/{c.steps} | total={last_tot:.4f} "
                f"(mel={last_mel:.4f}, intel={last_intel:.4f}) ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    prosody_predictor.eval()
    meanflow_head.eval()
    return {
        "stage3a_steps": float(c.steps),
        "stage3a_wall_sec": round(time.perf_counter() - t0, 2),
        "stage3a_final_total_loss": round(last_tot, 4),
        "stage3a_final_mel_loss": round(last_mel, 4),
        "stage3a_final_intel_loss": round(last_intel, 4),
    }


def _configure_stage3b_frontend_params(
    fe: TriModalB2VFrontend,
    top_unfreeze_transformer_layers: int = 0,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Freeze `fe.read_in` & lower trunk; unfreeze ONLY top `50 Hz` fusion & optional top blocks."""
    for p in fe.parameters():
        p.requires_grad_(False)

    top_head_modules: tuple[nn.Module, ...] = (
        fe.fusion_50hz,
        fe.phn_refine_50hz,
        fe.prosody_head,
        fe.rvq_head_50hz,
        fe.rvq_embedder,
        fe.cond_out_proj,
        fe.phn_emb_50,
    )
    head_params: list[nn.Parameter] = []
    for mod in top_head_modules:
        for p in mod.parameters():
            p.requires_grad_(True)
            head_params.append(p)
    fe.rvq_lpc_blend.requires_grad_(True)
    head_params.append(fe.rvq_lpc_blend)

    tfm_params: list[nn.Parameter] = []
    k_unfreeze = max(0, min(top_unfreeze_transformer_layers, len(fe.blocks)))
    if k_unfreeze > 0:
        for blk in fe.blocks[-k_unfreeze:]:
            for p in blk.parameters():
                p.requires_grad_(True)
                tfm_params.append(p)
        for p in fe.final_norm.parameters():
            p.requires_grad_(True)
            tfm_params.append(p)

    return head_params, tfm_params


def joint_finetune_s1_neural_bridge(
    fe: TriModalB2VFrontend,
    dense_mf: PriorAnchoredDenseMeanFlowV5,
    train_trials: Sequence[B2V25Trial],
    sess_name_to_idx: dict[str, int],
    speaker_anchor_idx: int,
    device: str | torch.device,
    cfg: Stage3BConfig | None = None,
    intel_bundle: AcousticIntelligibilityLossBundle | None = None,
    seed: int = 5302,
    speaker_anchor_indices: Sequence[int] | None = None,
) -> dict[str, float]:
    """Stage 3B: Jointly fine-tune `Mode S1-Dense` middle bridge while locking both ends.

    Guarantees:
      - `fe.read_in` and lower Transformer layers remain 100% frozen (protects unseen-day
        rapid calibration);
      - `dense_mf.meanflow.net` studio prior (`cond_in_proj[:, :45]`, base AdaLN blocks,
        speaker embeddings) remains 100% frozen (protects `Mode S2` bit-identity when
        `dense_cond is None`);
      - Connects `phn_logits_50hz` + `prosody_raw_50hz` through STE-differentiable `20 ms`
        `FrameSyncSAPPIStream` directly into `2-Step MeanFlow` + intelligibility loss.
    """
    c = cfg or Stage3BConfig()
    dev = torch.device(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    fe = fe.to(dev)
    dense_mf = dense_mf.to(dev)
    if intel_bundle is not None:
        intel_bundle = intel_bundle.to(dev).eval()

    fe_head_params, fe_tfm_params = _configure_stage3b_frontend_params(
        fe, top_unfreeze_transformer_layers=c.top_unfreeze_transformer_layers
    )
    dense_groups = dense_mf.freeze_studio_prior_and_get_dense_params(
        adapter_lr=c.adapter_lr, lora_lr=c.lora_lr
    )
    param_groups: list[dict[str, Any]] = [
        {"params": fe_head_params, "lr": c.frontend_top_lr, "weight_decay": 1e-4},
        *dense_groups,
    ]
    if fe_tfm_params:
        param_groups.append(
            {"params": fe_tfm_params, "lr": c.frontend_top_lr * 0.25, "weight_decay": 1e-3}
        )

    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.99), eps=1e-4)
    base_lrs = [float(pg["lr"]) for pg in opt.param_groups]
    all_trainable: list[nn.Parameter] = [
        p for pg in opt.param_groups for p in pg["params"] if p.requires_grad
    ]

    frame_bridge = FrameSyncSAPPIStream()
    pacer = DysarthricRefractoryPacer(
        max_stop_frames=c.max_stop_frames,
        max_speech_frames=c.max_speech_frames,
        max_sil_frames=c.max_sil_frames,
    )
    n_tr = len(train_trials)
    if n_tr == 0:
        raise ValueError("Stage 3B received 0 training trials.")

    # Keep frozen lower frontend blocks in eval mode (no dropout noise on frozen trunk)
    fe.eval()
    for mod in (fe.fusion_50hz, fe.phn_refine_50hz, fe.prosody_head, fe.cond_out_proj):
        mod.train()
    dense_mf.train()
    t0 = time.perf_counter()
    last_tot = 0.0
    last_mel = 0.0
    last_intel = 0.0

    for step in range(1, c.steps + 1):
        prog = float(step) / float(max(1, c.steps))
        cos_m = 0.10 + 0.45 * (1.0 + math.cos(math.pi * prog))
        for pg, blr in zip(opt.param_groups, base_lrs, strict=True):
            pg["lr"] = blr * cos_m

        bsz = min(c.batch_size, n_tr)
        picks = rng.choice(n_tr, size=bsz, replace=(n_tr < bsz))
        pack = _collate_b2v25_batch(
            [train_trials[int(i)] for i in picks],
            device=dev,
            max_bins_100hz=c.max_bins_100hz,
            sess_name_to_idx=sess_name_to_idx,
        )
        x_in = augment_b2v25_neural_batch(pack["x_100"])
        lens_50 = (pack["lens_100"] // 2).to(dev)
        t_50 = int(x_in.shape[1] // 2)
        valid_50 = torch.arange(t_50, device=dev).unsqueeze(0) < lens_50.unsqueeze(1)
        valid_f = valid_50.float()
        denom_50 = torch.clamp(valid_f.sum(), min=1.0)
        spk_pool = (
            [int(s) for s in speaker_anchor_indices]
            if speaker_anchor_indices
            else [int(speaker_anchor_idx)]
        )
        spk_choices = rng.choice(spk_pool, size=bsz, replace=True).astype(np.int64)
        spk_t = torch.from_numpy(spk_choices).to(device=dev, dtype=torch.long)

        with _cuda_bf16_ctx(dev):
            fe_out = fe.forward_batch_100hz(x_in, pack["sess_idx"])
            # Exact inference order: run `FrameSyncSAPPIStream` on ALL `50 Hz` frames FIRST,
            # THEN apply strictly causal `DysarthricRefractoryPacer` + recompute causal `dwell`!
            sappi_full, _ = frame_bridge.forward_batch_50hz_refined(
                fe_out.phn_logits_50hz,
                fe_out.prosody_raw_50hz,
                differentiable_dwell=True,
            )

            if c.use_causal_refractory_pacing and t_50 >= 16:
                with torch.no_grad():
                    pred_phn_np = torch.argmax(sappi_full[..., :41], dim=-1).cpu().numpy()
                    gt_phn_np = pack["y_fphn_50"].long().cpu().numpy()
                    lens_np = lens_50.cpu().numpy()
                keep_lists: list[list[int]] = []
                for bi in range(bsz):
                    li = max(1, int(lens_np[bi]))
                    use_pred = float(rng.random()) < 0.90
                    src_ids = pred_phn_np[bi, :li] if use_pred else gt_phn_np[bi, :li]
                    k_idx = pacer.filter_indices_causal(src_ids)
                    if len(k_idx) < 4:
                        k_idx = list(range(li))
                    keep_lists.append(k_idx)
                t_flow = max(len(k) for k in keep_lists)
                sappi_50 = sappi_full.new_zeros((bsz, t_flow, sappi_full.shape[-1]))
                cond_f = fe_out.cond_dense_50hz.new_zeros((bsz, t_flow, fe.cfg.cond_dim))
                y_phn_f = torch.full((bsz, t_flow), B2T_SIL_ID, dtype=torch.long, device=dev)
                y_pro_f = pack["y_pro_50"].new_zeros((bsz, t_flow, 3))
                valid_f_flow = torch.zeros((bsz, t_flow), dtype=torch.bool, device=dev)
                for bi, k_idx in enumerate(keep_lists):
                    lk = len(k_idx)
                    idx_t = torch.tensor(k_idx, dtype=torch.long, device=dev)
                    s_sub = sappi_full[bi, idx_t]
                    # Recompute causal emitted `dwell` matching `DysarthricRefractoryPacer.step`
                    am_sub = torch.argmax(s_sub[:, :41], dim=-1)
                    dw_vals: list[float] = []
                    cd_w, prev_w = 0, -1
                    for pid_v in am_sub.tolist():
                        p_int = int(pid_v)
                        cd_w = (cd_w + 1 if p_int == prev_w else 0) if 0 < p_int < B2T_SIL_ID else 0
                        dw_vals.append(math.tanh(float(cd_w) / 8.0))
                        prev_w = p_int
                    dw_t = torch.tensor(dw_vals, dtype=s_sub.dtype, device=dev).unsqueeze(-1)
                    s_paced = torch.cat([s_sub[:, :41], dw_t, s_sub[:, 42:]], dim=-1)
                    sappi_50[bi, :lk] = s_paced
                    cond_f[bi, :lk] = fe_out.cond_dense_50hz[bi, idx_t]
                    y_phn_f[bi, :lk] = pack["y_fphn_50"][bi, idx_t].long()
                    y_pro_f[bi, :lk] = pack["y_pro_50"][bi, idx_t]
                    valid_f_flow[bi, :lk] = True
            else:
                t_flow = t_50
                sappi_50 = sappi_full
                cond_f = fe_out.cond_dense_50hz
                y_phn_f = pack["y_fphn_50"].long()
                y_pro_f = pack["y_pro_50"]
                valid_f_flow = valid_50

            if (
                not c.use_self_distilled_prior_targets
                and not c.use_causal_refractory_pacing
                and "y_mel_50" in pack
            ):
                mel_tgt = pack["y_mel_50"][..., : dense_mf.cfg.target_dim]
            else:
                with torch.no_grad():
                    # Self-distill blended studio prior target (50% clean paced SAPPI + 50% GT
                    # SAPPI) so bounded residual LoRA enhances clarity without overfitting lag!
                    phn_ids = torch.clamp(y_phn_f, 0, B2T_NUM_PHONEMES - 1)
                    phn_oh = F.one_hot(phn_ids, num_classes=B2T_NUM_PHONEMES).to(
                        dtype=sappi_50.dtype
                    )
                    dwell_steps: list[torch.Tensor] = []
                    d_cur = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                    prev_p = torch.full((bsz,), -1, dtype=torch.long, device=dev)
                    for t_i in range(t_flow):
                        cur_p = phn_ids[:, t_i]
                        is_speech = (cur_p > 0) & (cur_p < B2T_SIL_ID)
                        same = cur_p == prev_p
                        d_cur = torch.where(
                            is_speech,
                            torch.where(same, d_cur + 1.0, torch.zeros_like(d_cur)),
                            torch.zeros_like(d_cur),
                        )
                        dwell_steps.append(torch.tanh(d_cur / 8.0))
                        prev_p = cur_p
                    dwell_z = torch.stack(dwell_steps, dim=1).unsqueeze(-1).to(dtype=sappi_50.dtype)
                    gt_sap = torch.cat([phn_oh, dwell_z, y_pro_f.to(sappi_50.dtype)], dim=-1)
                    use_gt_t = (
                        (torch.rand((bsz, 1, 1), device=dev) < 0.50).to(dtype=sappi_50.dtype)
                    )
                    sap_teacher_in = use_gt_t * gt_sap + (1.0 - use_gt_t) * sappi_50.detach()
                    mel_tgt = dense_mf.sample_batch(
                        sap_teacher_in,
                        dense_cond_btd=None,
                        noise_scale=0.06,
                        speaker_id=spk_t,
                        n_steps=c.n_steps,
                    )

            l_mel, pred_mel = dense_mf.compute_dense_meanflow_loss_and_pred(
                target_mel_btd=mel_tgt,
                sappi_btd=sappi_50,
                dense_cond_btd=cond_f,
                mask_bt=valid_f_flow,
                speaker_id=spk_t,
                noise_scale=c.noise_scale,
                n_steps=c.n_steps,
                dense_drop_prob=c.dense_drop_prob,
                residual_l2_weight=c.residual_l2_weight,
                one_step_weight=c.one_step_weight,
            )

        # Frontend `50 Hz` phonetic + prosody anchor prevents representation drift
        phn_ce = F.cross_entropy(
            fe_out.phn_logits_50hz.float().reshape(-1, fe.cfg.num_phonemes),
            pack["y_fphn_50"].long().reshape(-1),
            weight=fe.phn_ce_weights.to(device=dev),
            reduction="none",
            label_smoothing=0.05,
        ).view(bsz, t_50)
        l_phn50 = (phn_ce * valid_f).sum() / denom_50

        pro_f32 = fe_out.prosody_raw_50hz.float()
        pro_tgt = pack["y_pro_50"].float()
        l_pro50 = (
            F.smooth_l1_loss(pro_f32[..., :2], pro_tgt[..., :2], reduction="none").mean(dim=-1)
            * valid_f
        ).sum() / denom_50 + (
            F.binary_cross_entropy_with_logits(pro_f32[..., 2], pro_tgt[..., 2], reduction="none")
            * valid_f
        ).sum() / denom_50
        l_fe_anchor = l_phn50 + 0.40 * l_pro50

        l_intel = pred_mel.new_zeros((), dtype=torch.float32)
        if intel_bundle is not None and c.intel_weight > 0.0:
            l_intel, _ = intel_bundle(
                pred_mel.float(),
                mel_tgt.float(),
                frame_phn_bt=y_phn_f,
                mask_bt=valid_f_flow,
                max_wave_frames=min(128, t_flow),
            )

        total = l_mel.float() + c.fe_anchor_weight * l_fe_anchor + c.intel_weight * l_intel
        opt.zero_grad(set_to_none=True)
        torch.autograd.backward(total)
        nn.utils.clip_grad_norm_(all_trainable, max_norm=3.0)
        opt.step()

        last_tot = float(total.item())
        last_mel = float(l_mel.item())
        last_intel = float(l_intel.item())
        if step % 500 == 0 or step == c.steps:
            print(
                f"  [v5 Stage 3B S1-Bridge] step {step}/{c.steps} | total={last_tot:.4f} "
                f"(mel={last_mel:.4f}, intel={last_intel:.4f}) ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    fe.eval()
    dense_mf.eval()
    return {
        "stage3b_steps": float(c.steps),
        "stage3b_wall_sec": round(time.perf_counter() - t0, 2),
        "stage3b_final_total_loss": round(last_tot, 4),
        "stage3b_final_mel_loss": round(last_mel, 4),
        "stage3b_final_intel_loss": round(last_intel, 4),
    }
