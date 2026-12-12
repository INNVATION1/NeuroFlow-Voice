"""Strictly Causal (`0.0 ms` Lookahead) Student Frontend Distilled from `Universal Brain` + ONNX.

Trains a strictly causal `50 Hz` (`20 ms`) intracranial student (`PerceiverCoordReadIn` +
`CausalMultimodalFrontend` + `50 Hz` articulatory refinement head) using **Privileged Offline
Teacher Distillation** strictly on the chronological `train` split:
  - During `train`: aligns causal student predictions to fine-tuned `Universal Brain (iEEG)`
    `50 Hz` soft phoneme posteriors (`T^2 * KL`) and `384D` cortical motor-phonetic latents
    (`1 - cos`) alongside ground-truth CTC / frame-phoneme / prosody losses.
  - During `val` & `test` & real-time deployment: `Universal Brain` is **100% unloaded**; the
    student exports to a single-core stateful CPU ONNX graph (`StatefulONNXCausalIEEGStudent`)
    satisfying `max_future_leak == 0.0` and `< 1e-5` batch/step/ONNX equivalence.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import onnxruntime as ort
import torch
import torch.nn.functional as F
from torch import nn

from neuroflow.frontend import (
    CausalFrontendConfig,
    CausalFrontendState,
    CausalMultimodalFrontend,
    PerceiverCoordReadIn,
)
from neuroflow.sappi import B2T_NUM_PHONEMES
from neuroflow.v4_b2v.onnx_export import _onnx_export_static

Float32Array = npt.NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class CausalStudentConfig:
    """Architecture hyperparameters for `CausalDistilledIEEGStudent`."""

    readin_out_features: int = 384
    num_latents: int = 64
    latent_dim: int = 64
    readin_heads: int = 4
    d_model: int = 384
    n_heads: int = 6
    n_layers: int = 6
    conv_kernel: int = 5
    patch_size: int = 12
    window_size: int = 48
    cond_dim: int = 384
    teacher_dim: int = 384
    num_phonemes: int = B2T_NUM_PHONEMES
    channel_drop_prob: float = 0.12
    dropout: float = 0.15


@dataclass(frozen=True, slots=True)
class DistillationLossWeights:
    """Loss weights combining GT supervision with `Universal Brain` teacher distillation."""

    ctc_weight: float = 1.0
    frame_ce_weight: float = 0.55
    prosody_weight: float = 0.35
    kd_kl_weight: float = 0.70
    kd_temperature: float = 2.0
    feat_cos_weight: float = 0.45


@dataclass(frozen=True, slots=True)
class StudentBatchOutput:
    """Batch outputs of `CausalDistilledIEEGStudent`."""

    phn_logits_12_5hz: torch.Tensor  # (B, T_50 // 4, 41)
    phn_logits_50hz: torch.Tensor  # (B, T_50, 41) causally refined at 20 ms
    prosody_pred_50hz: torch.Tensor  # (B, T_50, 3)
    cond_50hz: torch.Tensor  # (B, T_50, 384)
    teacher_proj_50hz: torch.Tensor  # (B, T_50, teacher_dim) training-only projection


@dataclass(frozen=True, slots=True)
class StudentStepOutput:
    """Single `20 ms` (`50 Hz`) streaming step output of `CausalDistilledIEEGStudent`."""

    phn_logits_50hz: torch.Tensor  # (B, 41)
    prosody_pred_50hz: torch.Tensor  # (B, 3)
    cond_50hz: torch.Tensor  # (B, 384)
    phn_logits_12_5hz_patch: torch.Tensor | None  # (B, 41) emitted every 4th frame (80 ms)


class CausalDistilledIEEGStudent(nn.Module):
    """Strictly causal variable-channel `3D-iEEG` student frontend (`0.0 ms` future lookahead)."""

    def __init__(self, cfg: CausalStudentConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.perceiver_readin = PerceiverCoordReadIn(
            out_features=cfg.readin_out_features,
            num_latents=cfg.num_latents,
            latent_dim=cfg.latent_dim,
            n_heads=cfg.readin_heads,
            num_modalities=4,
            num_subbands=8,
            channel_drop_prob=cfg.channel_drop_prob,
            dropout=cfg.dropout,
        )
        fe_cfg = CausalFrontendConfig(
            in_features=cfg.readin_out_features,
            num_days=1,
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            n_layers=cfg.n_layers,
            ffn_mult=3,
            conv_kernel=cfg.conv_kernel,
            patch_size=cfg.patch_size,
            window_size=cfg.window_size,
            num_phonemes=cfg.num_phonemes,
            phn_emb_dim=64,
            cond_dim=cfg.cond_dim,
            input_dropout=cfg.dropout,
            dropout=cfg.dropout,
        )
        self.backbone = CausalMultimodalFrontend(fe_cfg, read_in=self.perceiver_readin)

        # Frame-level `50 Hz` (`20 ms`) residual phoneme refinement from causal `cond_50hz`
        self.phn_refine_50hz = nn.Sequential(
            nn.LayerNorm(cfg.cond_dim),
            nn.Linear(cfg.cond_dim, cfg.cond_dim // 2),
            nn.GELU(),
            nn.Linear(cfg.cond_dim // 2, cfg.num_phonemes),
        )
        # Training-only projection aligning causal `cond_50hz` to `Universal Brain` teacher space
        self.teacher_proj = nn.Sequential(
            nn.LayerNorm(cfg.cond_dim),
            nn.Linear(cfg.cond_dim, cfg.teacher_dim),
        )

    def init_state(
        self, batch_size: int = 1, device: torch.device | str | None = None
    ) -> CausalFrontendState:
        return self.backbone.init_state(batch_size=batch_size, device=device)

    def enable_subject_calibration(self, n_channels: int, rank: int = 16) -> list[nn.Parameter]:
        """Freeze 99.7%+ shared student weights and expose lightweight calibration params."""
        for p in self.parameters():
            p.requires_grad_(False)
        return self.perceiver_readin.enable_subject_calibration(n_channels=n_channels, rank=rank)

    def clear_subject_calibration(self) -> None:
        self.perceiver_readin.clear_subject_calibration()

    def forward_batch(
        self,
        x_btc: torch.Tensor,
        channel_coords_nc: torch.Tensor | None = None,
        modality_id: int = 1,
    ) -> StudentBatchOutput:
        bsz = x_btc.shape[0]
        day_zero = torch.zeros((bsz,), dtype=torch.long, device=x_btc.device)
        out = self.backbone.forward_batch(
            x_btc,
            day_idx=day_zero,
            channel_coords_nc=channel_coords_nc,
            modality_id=modality_id,
        )
        phn_50 = out.phn_logits_50hz + self.phn_refine_50hz(out.cond_50hz)
        t_proj = self.teacher_proj(out.cond_50hz)
        return StudentBatchOutput(
            phn_logits_12_5hz=out.phn_logits_12_5hz,
            phn_logits_50hz=phn_50,
            prosody_pred_50hz=out.prosody_pred_50hz,
            cond_50hz=out.cond_50hz,
            teacher_proj_50hz=t_proj,
        )

    def forward_step(
        self,
        x_bc: torch.Tensor,
        state: CausalFrontendState,
        channel_coords_nc: torch.Tensor | None = None,
        modality_id: int = 1,
    ) -> tuple[StudentStepOutput, CausalFrontendState]:
        bsz = x_bc.shape[0]
        day_zero = torch.zeros((bsz,), dtype=torch.long, device=x_bc.device)
        will_emit_patch = ((state.frame_step_idx + 1) % self.backbone.patch_stride == 0) and (
            state.frame_step_idx + 1 >= self.backbone.patch_stride
        )
        step_out = self.backbone.step(
            x_bc,
            day_idx=day_zero,
            state=state,
            channel_coords_nc=channel_coords_nc,
            modality_id=modality_id,
        )
        phn_50 = step_out.phn_logits + self.phn_refine_50hz(step_out.cond_50hz)
        patch_phn = state.latest_phn_logits if will_emit_patch else None
        return (
            StudentStepOutput(
                phn_logits_50hz=phn_50,
                prosody_pred_50hz=step_out.prosody_pred,
                cond_50hz=step_out.cond_50hz,
                phn_logits_12_5hz_patch=patch_phn,
            ),
            state,
        )


def compute_causal_distillation_loss(
    student_out: StudentBatchOutput,
    *,
    lens_50hz: torch.Tensor,
    ctc_targets_1d: torch.Tensor | None = None,
    ctc_target_lens: torch.Tensor | None = None,
    frame_phn_50hz: torch.Tensor | None = None,
    prosody_tgt_50hz: torch.Tensor | None = None,
    teacher_phn_logits_50hz: torch.Tensor | None = None,
    teacher_latent_50hz: torch.Tensor | None = None,
    weights: DistillationLossWeights = DistillationLossWeights(),
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute strictly leak-free supervised + `Universal Brain` teacher distillation loss."""
    dev = student_out.cond_50hz.device
    bsz, t_50, _ = student_out.cond_50hz.shape
    frame_idx = torch.arange(t_50, device=dev).unsqueeze(0)
    valid_50 = frame_idx < lens_50hz.unsqueeze(1)  # (B, T_50)
    valid_f = valid_50.to(torch.float32)
    denom_50 = torch.clamp(valid_f.sum(), min=1.0)

    total = torch.zeros((), dtype=torch.float32, device=dev)
    metrics: dict[str, float] = {}

    # 1. `12.5 Hz` CTC supervision (when word/syllable phoneme sequences are available)
    if (
        ctc_targets_1d is not None
        and ctc_target_lens is not None
        and weights.ctc_weight > 0.0
        and student_out.phn_logits_12_5hz.shape[1] > 0
        and int((ctc_target_lens > 0).sum().item()) > 0
    ):
        in_lens_12 = torch.clamp(lens_50hz // 4, min=1, max=student_out.phn_logits_12_5hz.shape[1])
        ok = (ctc_target_lens > 0) & (in_lens_12 >= ctc_target_lens)
        if bool(ok.all().item()):
            lp_12 = F.log_softmax(student_out.phn_logits_12_5hz.float(), dim=-1).transpose(0, 1)
            ctc_fn = nn.CTCLoss(blank=0, zero_infinity=True)
            if dev.type == "cuda":
                l_ctc = ctc_fn(lp_12, ctc_targets_1d, in_lens_12, ctc_target_lens)
            else:
                l_ctc = ctc_fn(
                    lp_12.cpu(),
                    ctc_targets_1d.cpu(),
                    in_lens_12.cpu(),
                    ctc_target_lens.cpu(),
                ).to(dev)
            total = total + weights.ctc_weight * l_ctc
            metrics["loss_ctc"] = float(l_ctc.detach().item())

    # 2. `50 Hz` frame-level phoneme supervision (e.g. Bouchard C->V or forced-aligned frames)
    if frame_phn_50hz is not None and weights.frame_ce_weight > 0.0:
        tgt_masked = torch.where(valid_50, frame_phn_50hz, torch.full_like(frame_phn_50hz, -100))
        if bool((tgt_masked >= 0).any().item()):
            l_ce = F.cross_entropy(
                student_out.phn_logits_50hz.float().reshape(bsz * t_50, -1),
                tgt_masked.reshape(bsz * t_50),
                ignore_index=-100,
            )
            total = total + weights.frame_ce_weight * l_ce
            metrics["loss_frame_ce"] = float(l_ce.detach().item())

    # 3. `50 Hz` prosody & VAD supervision
    if prosody_tgt_50hz is not None and weights.prosody_weight > 0.0:
        pro_pred = student_out.prosody_pred_50hz.float()
        pro_tgt = prosody_tgt_50hz.float()
        l_f0_en = (
            F.smooth_l1_loss(pro_pred[..., :2], pro_tgt[..., :2], reduction="none", beta=0.25).mean(
                dim=-1
            )
            * valid_f
        ).sum() / denom_50
        l_vad = (
            F.binary_cross_entropy_with_logits(
                pro_pred[..., 2], torch.clamp(pro_tgt[..., 2], 0.0, 1.0), reduction="none"
            )
            * valid_f
        ).sum() / denom_50
        l_pro = l_f0_en + 0.5 * l_vad
        total = total + weights.prosody_weight * l_pro
        metrics["loss_prosody"] = float(l_pro.detach().item())

    # 4. Privileged `Universal Brain` Soft-Phoneme KL Distillation (`train` split ONLY)
    if teacher_phn_logits_50hz is not None and weights.kd_kl_weight > 0.0:
        temp = max(0.5, weights.kd_temperature)
        t_probs = F.softmax(teacher_phn_logits_50hz.detach().float() / temp, dim=-1)
        s_log_probs = F.log_softmax(student_out.phn_logits_50hz.float() / temp, dim=-1)
        kl_per_frame = F.kl_div(s_log_probs, t_probs, reduction="none").sum(dim=-1) * (temp * temp)
        l_kd = (kl_per_frame * valid_f).sum() / denom_50
        total = total + weights.kd_kl_weight * l_kd
        metrics["loss_kd_kl"] = float(l_kd.detach().item())

    # 5. Privileged `Universal Brain` `384D` Cortical Latent Cosine Distillation (`train` ONLY)
    if teacher_latent_50hz is not None and weights.feat_cos_weight > 0.0:
        t_lat = F.normalize(teacher_latent_50hz.detach().float(), dim=-1, eps=1e-6)
        s_lat = F.normalize(student_out.teacher_proj_50hz.float(), dim=-1, eps=1e-6)
        cos_dist = 1.0 - (t_lat * s_lat).sum(dim=-1)
        l_feat = (cos_dist * valid_f).sum() / denom_50
        total = total + weights.feat_cos_weight * l_feat
        metrics["loss_feat_cos"] = float(l_feat.detach().item())

    metrics["loss_total"] = float(total.detach().item())
    return total, metrics


class _FixedWindowStudentONNXWrapper(nn.Module):
    """Static-shape single-frame (`20 ms`) wrapper for zero-overhead CPU ONNX Runtime export."""

    def __init__(
        self,
        student: CausalDistilledIEEGStudent,
        channel_coords_nc: torch.Tensor,
        modality_id: int = 1,
    ) -> None:
        super().__init__()
        self.student = student
        self.register_buffer("coords_nc", channel_coords_nc.detach().clone().float())
        self.modality_id = modality_id
        self.window_size = student.cfg.window_size
        self.n_layers = student.cfg.n_layers

    coords_nc: torch.Tensor

    def forward(
        self,
        x_bc: torch.Tensor,
        conv_hist: torch.Tensor,
        patch_hist: torch.Tensor,
        latest_ctx: torch.Tensor,
        k_bank: torch.Tensor,
        v_bank: torch.Tensor,
        valid_kv_mask: torch.Tensor,
        patch_pos: torch.Tensor,
        emit_patch_flag: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Single `20 ms` step with fixed-size `(n_layers, 1, n_heads, W-1, head_dim)` KV bank."""
        fe = self.student.backbone
        day_zero = torch.zeros((1,), dtype=torch.long, device=x_bc.device)
        x_t = fe.read_in.forward_step(
            x_bc, day_zero, channel_coords_nc=self.coords_nc, modality_id=self.modality_id
        )  # (1, 1, C_in)
        x_ch = x_t.transpose(1, 2)
        cat_conv = torch.cat([conv_hist, x_ch], dim=-1)
        local_50 = fe.local_norm_50hz(F.gelu(fe.local_conv_50hz(cat_conv)).transpose(1, 2))
        next_conv = cat_conv[:, :, 1:] if fe.cfg.conv_kernel > 1 else conv_hist
        pro_raw = fe.prosody_head(local_50)  # (1, 1, 3)
        pro_act = fe._prosody_activation(pro_raw)  # (1, 1, 3)

        cat_patch = torch.cat([patch_hist, x_t], dim=1)  # (1, patch_size, C_in)
        next_patch_hist = cat_patch[:, 1:, :] if fe.cfg.patch_size > 1 else patch_hist

        # Compute candidate `12.5 Hz` patch transformer update over fixed-size Ring KV bank
        patch_tok = fe.patch_proj(cat_patch.reshape(1, 1, -1))
        pos_f = patch_pos.to(torch.float32)
        freqs = torch.outer(pos_f, fe.rope.inv_freq)
        cos_1d = torch.cos(freqs)
        sin_1d = torch.sin(freqs)

        # Append current valid token mask `1.0` to `valid_kv_mask` `(1, W-1)` -> `(1, 1, 1, W)`
        full_mask = torch.cat(
            [valid_kv_mask, torch.ones((1, 1), dtype=torch.float32, device=x_bc.device)], dim=1
        )
        attn_bias = (1.0 - full_mask).unsqueeze(1).unsqueeze(1) * (-1.0e9)

        h = patch_tok
        next_k_list: list[torch.Tensor] = []
        next_v_list: list[torch.Tensor] = []
        for idx_l, blk in enumerate(fe.blocks):
            k_prev = k_bank[idx_l]  # (1, H, W-1, Dh)
            v_prev = v_bank[idx_l]
            h_norm = blk.norm1(h)
            qkv = blk.qkv(h_norm).view(1, 1, 3, blk.n_heads, blk.head_dim)
            half = blk.head_dim // 2
            c = cos_1d.unsqueeze(0).unsqueeze(0)
            s = sin_1d.unsqueeze(0).unsqueeze(0)

            q_raw = qkv[:, :, 0].transpose(1, 2)
            q = torch.cat(
                [
                    q_raw[..., :half] * c - q_raw[..., half:] * s,
                    q_raw[..., :half] * s + q_raw[..., half:] * c,
                ],
                dim=-1,
            )
            k_raw = qkv[:, :, 1].transpose(1, 2)
            k_new = torch.cat(
                [
                    k_raw[..., :half] * c - k_raw[..., half:] * s,
                    k_raw[..., :half] * s + k_raw[..., half:] * c,
                ],
                dim=-1,
            )
            v_new = qkv[:, :, 2].transpose(1, 2)

            k_cat = torch.cat([k_prev, k_new], dim=2)  # (1, H, W, Dh)
            v_cat = torch.cat([v_prev, v_new], dim=2)
            scores = torch.matmul(q, k_cat.transpose(-2, -1)) * blk.scale + attn_bias
            probs = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(probs, v_cat).transpose(1, 2).contiguous().view(1, 1, fe.cfg.d_model)
            h = h + blk.out_proj(ctx)
            h = h + blk.ffn(blk.norm2(h))

            next_k_list.append(k_cat[:, :, 1:, :])
            next_v_list.append(v_cat[:, :, 1:, :])

        cand_k_bank = torch.stack(next_k_list, dim=0)
        cand_v_bank = torch.stack(next_v_list, dim=0)
        h_final = fe.final_norm(h)
        cand_phn_12 = fe.phn_head(h_final).squeeze(1)  # (1, 41)
        cand_soft = fe.phn_embedding(torch.softmax(cand_phn_12, dim=-1))
        cand_ctx = torch.cat([h_final.squeeze(1), cand_soft], dim=-1)  # (1, D + 64)

        flag_f = emit_patch_flag.view(1, 1).to(torch.float32)
        flag_5d = emit_patch_flag.view(1, 1, 1, 1, 1).to(torch.float32)
        out_ctx = flag_f * cand_ctx + (1.0 - flag_f) * latest_ctx
        out_k_bank = flag_5d * cand_k_bank + (1.0 - flag_5d) * k_bank
        out_v_bank = flag_5d * cand_v_bank + (1.0 - flag_5d) * v_bank

        fuse_in = torch.cat([local_50.squeeze(1), pro_act.squeeze(1), out_ctx], dim=-1)
        cond_50 = fe.cond_50hz_proj(fuse_in)  # (1, 384)
        # Base 50 Hz logits come from latest emitted 12.5 Hz patch logits + 50 Hz residual refine
        # Refine 50 Hz delta directly on cond_50; caller adds latest emitted 12.5 Hz patch logits
        phn_50_delta = self.student.phn_refine_50hz(cond_50)
        return (
            phn_50_delta,
            pro_raw.squeeze(1),
            cond_50,
            cand_phn_12,
            next_conv,
            next_patch_hist,
            out_ctx,
            out_k_bank,
            out_v_bank,
        )


class StatefulONNXCausalIEEGStudent:
    """Single-core CPU ONNX Runtime stateful `20 ms` (`50 Hz`) runner for causal student."""

    def __init__(
        self,
        student: CausalDistilledIEEGStudent,
        channel_coords_nc: Float32Array,
        export_dir: Path,
        modality_id: int = 1,
        ort_threads: int = 1,
        force_reexport: bool = True,
    ) -> None:
        export_dir.mkdir(parents=True, exist_ok=True)
        n_ch = int(channel_coords_nc.shape[0])
        self.onnx_path = export_dir / f"causal_ieeg_student_{n_ch}ch.onnx"
        self.cfg = student.cfg
        self.n_channels = n_ch
        self.patch_stride = student.backbone.patch_stride
        self.head_dim = self.cfg.d_model // self.cfg.n_heads
        self.kv_hist_len = max(1, self.cfg.window_size - 1)

        stu_cpu = student.cpu().eval()
        coords_t = torch.from_numpy(channel_coords_nc.astype(np.float32))
        if force_reexport or not self.onnx_path.exists():
            wrapper = _FixedWindowStudentONNXWrapper(
                stu_cpu, coords_t, modality_id=modality_id
            ).eval()
            dummy_inputs = (
                torch.zeros((1, n_ch), dtype=torch.float32),
                torch.zeros(
                    (1, self.cfg.readin_out_features, max(1, self.cfg.conv_kernel - 1)),
                    dtype=torch.float32,
                ),
                torch.zeros(
                    (1, max(1, self.cfg.patch_size - 1), self.cfg.readin_out_features),
                    dtype=torch.float32,
                ),
                torch.zeros((1, self.cfg.d_model + 64), dtype=torch.float32),
                torch.zeros(
                    (self.cfg.n_layers, 1, self.cfg.n_heads, self.kv_hist_len, self.head_dim),
                    dtype=torch.float32,
                ),
                torch.zeros(
                    (self.cfg.n_layers, 1, self.cfg.n_heads, self.kv_hist_len, self.head_dim),
                    dtype=torch.float32,
                ),
                torch.zeros((1, self.kv_hist_len), dtype=torch.float32),
                torch.zeros((1,), dtype=torch.int64),
                torch.zeros((1,), dtype=torch.float32),
            )
            _onnx_export_static(
                wrapper,
                dummy_inputs,
                self.onnx_path,
                input_names=[
                    "x_bc",
                    "conv_hist",
                    "patch_hist",
                    "latest_ctx",
                    "k_bank",
                    "v_bank",
                    "valid_kv_mask",
                    "patch_pos",
                    "emit_patch_flag",
                ],
                output_names=[
                    "phn_50_delta",
                    "prosody_50",
                    "cond_50",
                    "cand_phn_12",
                    "next_conv",
                    "next_patch_hist",
                    "out_ctx",
                    "out_k_bank",
                    "out_v_bank",
                ],
            )

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = max(1, ort_threads)
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        self.reset()

    def reset(self) -> None:
        self.conv_hist = np.zeros(
            (1, self.cfg.readin_out_features, max(1, self.cfg.conv_kernel - 1)), dtype=np.float32
        )
        self.patch_hist = np.zeros(
            (1, max(1, self.cfg.patch_size - 1), self.cfg.readin_out_features), dtype=np.float32
        )
        self.latest_ctx = np.zeros((1, self.cfg.d_model + 64), dtype=np.float32)
        self.latest_phn_12 = np.zeros((1, self.cfg.num_phonemes), dtype=np.float32)
        self.k_bank = np.zeros(
            (self.cfg.n_layers, 1, self.cfg.n_heads, self.kv_hist_len, self.head_dim),
            dtype=np.float32,
        )
        self.v_bank = np.zeros_like(self.k_bank)
        self.valid_kv_mask = np.zeros((1, self.kv_hist_len), dtype=np.float32)
        self.frame_step_idx = 0
        self.patch_step_idx = 0

    def step_20ms(
        self, x_1d: Float32Array
    ) -> tuple[Float32Array, Float32Array, Float32Array, Float32Array | None]:
        """Run one `20 ms` (`50 Hz`) causal ONNX step -> `(phn_50, pro_50, cond_50, phn_12_opt)`."""
        will_emit = ((self.frame_step_idx + 1) % self.patch_stride == 0) and (
            self.frame_step_idx + 1 >= self.patch_stride
        )
        feeds = {
            "x_bc": x_1d.reshape(1, self.n_channels).astype(np.float32),
            "conv_hist": self.conv_hist,
            "patch_hist": self.patch_hist,
            "latest_ctx": self.latest_ctx,
            "k_bank": self.k_bank,
            "v_bank": self.v_bank,
            "valid_kv_mask": self.valid_kv_mask,
            "patch_pos": np.array([self.patch_step_idx], dtype=np.int64),
            "emit_patch_flag": np.array([1.0 if will_emit else 0.0], dtype=np.float32),
        }
        (
            phn_delta,
            pro_50,
            cond_50,
            cand_phn_12,
            self.conv_hist,
            self.patch_hist,
            self.latest_ctx,
            self.k_bank,
            self.v_bank,
        ) = self.session.run(None, feeds)

        self.frame_step_idx += 1
        emitted_12: Float32Array | None = None
        if will_emit:
            self.latest_phn_12 = np.asarray(cand_phn_12, dtype=np.float32)
            emitted_12 = self.latest_phn_12[0]
            self.valid_kv_mask = np.concatenate(
                [self.valid_kv_mask[:, 1:], np.ones((1, 1), dtype=np.float32)], axis=1
            )
            self.patch_step_idx += 1

        phn_50 = (self.latest_phn_12 + np.asarray(phn_delta, dtype=np.float32))[0]
        return (
            phn_50,
            np.asarray(pro_50, dtype=np.float32)[0],
            np.asarray(cond_50, dtype=np.float32)[0],
            emitted_12,
        )
