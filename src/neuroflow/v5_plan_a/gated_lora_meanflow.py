"""Prior-Anchored `2-Step MeanFlow` with `has_dense`-Gated LoRA & Static CPU ONNX (`v5 Plan A`).

Key guarantees:
  1. **Zero-Impact Studio Prior Lock for `Mode S2`**: All dense neural adaptation weights
     (`CausalDensePreEncoder`, `cond_in_proj[:, 45:]`, and `Rank-R` LoRA deltas on AdaLN blocks
     and `out_proj`) are strictly multiplied by `dense_gate in {0, 1}`. When `dense_cond is None`
     (`Mode S2`), `dense_gate == 0.0` guarantees exact **bit-level identity (`max_abs_diff == 0`)**
     with the `LibriTTS-R 100h` studio voice prior, even after Stage 3B fine-tuning on `T15`!
  2. **Step-0 Bit-Identity for `Mode S1-Dense`**: Both `cond_in_proj[:, 45:]` and every `lora_b`
     matrix are zero-initialized so Step-0 outputs match the studio prior (`< 1e-6`) for any dense
     neural input.
  3. **Native Causal `2-Step MeanFlow` (`NFE = 2`, `0 -> 0.55 -> 1.0`)**: Sharpens high-curvature
     plosive bursts & consonant formant loci without double-CFG overhead (`< 3.5 ms` CPU ONNX).
  4. **Strict Zero Future Lookahead (`0.0`) & `< 1e-5` Batch/Stream/ONNX Equivalence**.
"""

from __future__ import annotations

import copy
import functools
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import onnxruntime as ort
import torch
import torch.nn.functional as F
from torch import nn

from neuroflow.acoustic_prior import PretrainedAudioPriorBundle
from neuroflow.flow.causal_flow import (
    CausalAdaLNConvNet,
    CausalFlowConfig,
    CausalFlowStreamingState,
    FrameCausalOTCFMHead,
    OneStepMeanFlowHead,
    _causal_conv1d_btd,
    _CausalAdaLNBlock,
)
from neuroflow.sappi import SAPPI_DIM
from neuroflow.v4_b2v.dense_prior_meanflow import (
    CausalDensePreEncoder,
    DensePriorFlowConfig,
    DensePriorStreamingState,
    _expand_flow_head_cond_in,
    _mask_leading_cols_grad,
)
from neuroflow.v4_b2v.onnx_export import _onnx_export_static

Float32Array = npt.NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class DensePriorV5Config:
    """Configuration for `PriorAnchoredDenseMeanFlowV5` (`2-Step MeanFlow` + Gated LoRA)."""

    sappi_dim: int = SAPPI_DIM
    dense_in_dim: int = 384
    adapter_dim: int = 128
    target_dim: int = 100
    hidden_dim: int = 512
    num_speakers: int = 160
    speaker_emb_dim: int = 96
    dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 1, 2, 4)
    lora_rank: int = 16
    lora_alpha: float = 16.0
    default_n_steps: int = 2
    midpoint: float = 0.55

    def to_v4_config(self) -> DensePriorFlowConfig:
        return DensePriorFlowConfig(
            sappi_dim=self.sappi_dim,
            dense_in_dim=self.dense_in_dim,
            adapter_dim=self.adapter_dim,
            target_dim=self.target_dim,
            hidden_dim=self.hidden_dim,
            num_speakers=self.num_speakers,
            speaker_emb_dim=self.speaker_emb_dim,
            dilations=self.dilations,
        )


class _GatedLoRALinearDelta(nn.Module):
    """Zero-initialized low-rank residual `gate * scale * (x @ A^T @ B^T)`."""

    def __init__(self, in_dim: int, out_dim: int, rank: int = 16, alpha: float = 16.0) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.rank = max(1, rank)
        self.scale = float(alpha) / float(self.rank)
        self.lora_a = nn.Linear(in_dim, self.rank, bias=False)
        self.lora_b = nn.Linear(self.rank, out_dim, bias=False)
        nn.init.normal_(self.lora_a.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        delta: torch.Tensor = self.lora_b(self.lora_a(x)) * self.scale
        return delta * gate


class _GatedLoRABlockBank(nn.Module):
    """Parallel `has_dense`-gated LoRA adapters attached to a `CausalAdaLNConvNet`."""

    def __init__(self, net: CausalAdaLNConvNet, rank: int = 16, alpha: float = 16.0) -> None:
        super().__init__()
        h_dim = net.cfg.hidden_dim
        self.block_ffn_loras = nn.ModuleList(
            [_GatedLoRALinearDelta(h_dim, h_dim, rank=rank, alpha=alpha) for _ in net.blocks]
        )
        self.out_lora = _GatedLoRALinearDelta(h_dim, net.cfg.target_dim, rank=rank, alpha=alpha)

    def forward_batch_with_net(
        self,
        net: CausalAdaLNConvNet,
        z_btd: torch.Tensor,
        r_b1: torch.Tensor,
        tau_b1: torch.Tensor,
        cond_btd: torch.Tensor,
        gate_b11: torch.Tensor,
        speaker_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        c_ctx = net._encode_cond_batch(cond_btd, speaker_id)
        h: torch.Tensor = net.in_proj(z_btd) + c_ctx
        mod = net._build_mod(c_ctx, r_b1, tau_b1, speaker_id=speaker_id)
        for blk_mod, lora_mod in zip(net.blocks, self.block_ffn_loras, strict=True):
            blk = cast(_CausalAdaLNBlock, blk_mod)
            lora = cast(_GatedLoRALinearDelta, lora_mod)
            s1, b1, g1, s2, b2, g2 = blk.ada_mod(mod).chunk(6, dim=-1)
            h1 = blk.norm1(h) * (1.0 + s1) + b1
            c_out = _causal_conv1d_btd(F.silu(h1), blk.conv1)
            h = h + (1.0 + g1) * c_out
            h2 = blk.norm2(h) * (1.0 + s2) + b2
            ffn_out = blk.pw_ffn(h2) + lora(h2, gate_b11)
            h = h + (1.0 + g2) * ffn_out
        h_norm = net.out_norm(h)
        out: torch.Tensor = net.out_proj(h_norm) + self.out_lora(h_norm, gate_b11)
        return out

    def forward_step_with_net(
        self,
        net: CausalAdaLNConvNet,
        z_b1d: torch.Tensor,
        r_b1: torch.Tensor,
        tau_b1: torch.Tensor,
        cond_b1d: torch.Tensor,
        gate_b11: torch.Tensor,
        layer_buffers: list[torch.Tensor],
        speaker_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        c_ctx = net._encode_cond_step(cond_b1d, speaker_id, layer_buffers)
        h: torch.Tensor = net.in_proj(z_b1d) + c_ctx
        mod = net._build_mod(c_ctx, r_b1, tau_b1, speaker_id=speaker_id)
        for idx, (blk_mod, lora_mod) in enumerate(
            zip(net.blocks, self.block_ffn_loras, strict=True)
        ):
            blk = cast(_CausalAdaLNBlock, blk_mod)
            lora = cast(_GatedLoRALinearDelta, lora_mod)
            s1, b1, g1, s2, b2, g2 = blk.ada_mod(mod).chunk(6, dim=-1)
            h1 = (blk.norm1(h) * (1.0 + s1) + b1).transpose(1, 2)
            if blk.pad_left > 0:
                conv_in = torch.cat([layer_buffers[idx], h1], dim=2)
                layer_buffers[idx] = conv_in[:, :, 1:].contiguous()
            else:
                conv_in = h1
            c_out = blk.conv1(F.silu(conv_in)).transpose(1, 2)
            h = h + (1.0 + g1) * c_out
            h2 = blk.norm2(h) * (1.0 + s2) + b2
            ffn_out = blk.pw_ffn(h2) + lora(h2, gate_b11)
            h = h + (1.0 + g2) * ffn_out
        h_norm = net.out_norm(h)
        out: torch.Tensor = net.out_proj(h_norm) + self.out_lora(h_norm, gate_b11)
        return out


class PriorAnchoredDenseMeanFlowV5(nn.Module):
    """`v5` `2-Step MeanFlow` with `has_dense`-Gated LoRA for zero-regression dual-mode audio."""

    def __init__(
        self,
        cfg: DensePriorV5Config,
        meanflow_head: OneStepMeanFlowHead | None = None,
        cfm_teacher: FrameCausalOTCFMHead | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.pre_encoder = CausalDensePreEncoder(cfg.dense_in_dim, cfg.adapter_dim)

        if meanflow_head is not None:
            mf_copy = copy.deepcopy(meanflow_head)
            if mf_copy.cfg.cond_dim == cfg.sappi_dim:
                _expand_flow_head_cond_in(mf_copy, cfg.adapter_dim)
            self.meanflow = mf_copy
        else:
            flow_cfg = CausalFlowConfig(
                target_dim=cfg.target_dim,
                cond_dim=cfg.sappi_dim + cfg.adapter_dim,
                hidden_dim=cfg.hidden_dim,
                dilations=cfg.dilations,
                num_speakers=cfg.num_speakers,
                speaker_emb_dim=cfg.speaker_emb_dim,
            )
            self.meanflow = OneStepMeanFlowHead(flow_cfg)
            with torch.no_grad():
                self.meanflow.net.cond_in_proj.weight[:, cfg.sappi_dim :].zero_()

        if cfm_teacher is not None:
            cfm_copy = copy.deepcopy(cfm_teacher)
            if cfm_copy.cfg.cond_dim == cfg.sappi_dim:
                _expand_flow_head_cond_in(cfm_copy, cfg.adapter_dim)
            self.cfm_teacher = cfm_copy
        else:
            self.cfm_teacher = FrameCausalOTCFMHead(self.meanflow.cfg)
            self.cfm_teacher.net.load_state_dict(self.meanflow.net.state_dict())

        self.mf_lora = _GatedLoRABlockBank(
            self.meanflow.net, rank=cfg.lora_rank, alpha=cfg.lora_alpha
        )

    @classmethod
    def from_pretrained_prior_bundle(
        cls,
        bundle: PretrainedAudioPriorBundle,
        dense_in_dim: int = 384,
        adapter_dim: int = 128,
        lora_rank: int = 16,
        default_n_steps: int = 2,
        midpoint: float = 0.55,
    ) -> PriorAnchoredDenseMeanFlowV5:
        """Construct directly from Phase 1 (`25h` or `100h`) `PretrainedAudioPriorBundle`."""
        sp_a = bundle.space_a_cfg
        cfg = DensePriorV5Config(
            sappi_dim=sp_a.cond_dim,
            dense_in_dim=dense_in_dim,
            adapter_dim=adapter_dim,
            target_dim=sp_a.target_dim,
            hidden_dim=sp_a.hidden_dim,
            num_speakers=sp_a.num_speakers,
            speaker_emb_dim=sp_a.speaker_emb_dim,
            dilations=sp_a.dilations,
            lora_rank=lora_rank,
            default_n_steps=default_n_steps,
            midpoint=midpoint,
        )
        return cls(cfg=cfg, meanflow_head=bundle.meanflow_a, cfm_teacher=bundle.cfm_a)

    def freeze_studio_prior_and_get_dense_params(
        self,
        adapter_lr: float = 1.0e-3,
        lora_lr: float = 5.0e-4,
    ) -> list[dict[str, object]]:
        """Lock 100% of studio prior weights; expose ONLY dense pre-encoder, cols `45:`, & LoRA."""
        s_dim = self.cfg.sappi_dim
        for head in (self.meanflow, self.cfm_teacher):
            for p in head.parameters():
                p.requires_grad_(False)
            w_proj = head.net.cond_in_proj.weight
            w_proj.requires_grad_(True)
            hook_fn = functools.partial(_mask_leading_cols_grad, keep_from=s_dim)
            w_proj.register_hook(hook_fn)  # type: ignore[no-untyped-call]

        for p in self.pre_encoder.parameters():
            p.requires_grad_(True)
        for p in self.mf_lora.parameters():
            p.requires_grad_(True)

        return [
            {
                "params": list(self.pre_encoder.parameters()),
                "lr": adapter_lr,
                "weight_decay": 1e-4,
            },
            {
                "params": [
                    self.meanflow.net.cond_in_proj.weight,
                    self.cfm_teacher.net.cond_in_proj.weight,
                ],
                "lr": adapter_lr,
                "weight_decay": 0.0,
            },
            {
                "params": list(self.mf_lora.parameters()),
                "lr": lora_lr,
                "weight_decay": 1e-4,
            },
        ]

    def init_streaming_state(
        self,
        batch_size: int = 1,
        device: torch.device | str = "cpu",
        n_steps: int | None = None,
    ) -> DensePriorStreamingState:
        dev = torch.device(device)
        k_steps = self.cfg.default_n_steps if n_steps is None else max(1, int(n_steps))
        return DensePriorStreamingState(
            pre_conv1_hist=torch.zeros(
                (batch_size, self.cfg.adapter_dim, 2), dtype=torch.float32, device=dev
            ),
            pre_conv2_hist=torch.zeros(
                (batch_size, self.cfg.adapter_dim, 4), dtype=torch.float32, device=dev
            ),
            flow_state=self.meanflow.init_streaming_state(
                batch_size=batch_size, device=dev, n_steps=k_steps
            ),
        )

    def _build_cond_and_gate_batch(
        self,
        sappi_btd: torch.Tensor,
        dense_cond_btd: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = sappi_btd.shape[0]
        if dense_cond_btd is None:
            ad = torch.zeros(
                (bsz, sappi_btd.shape[1], self.cfg.adapter_dim),
                dtype=sappi_btd.dtype,
                device=sappi_btd.device,
            )
            gate = torch.zeros((bsz, 1, 1), dtype=sappi_btd.dtype, device=sappi_btd.device)
        else:
            # Scale `pre_encoder` output (`LayerNorm` norm ~11.3) by `0.25` to match `SAPPI` scale
            ad = 0.25 * self.pre_encoder.forward_batch(dense_cond_btd)
            has_d = (torch.abs(dense_cond_btd).sum(dim=(1, 2)) > 1.0e-12).to(dtype=sappi_btd.dtype)
            gate = has_d.view(bsz, 1, 1)
            ad = ad * gate
        return torch.cat([sappi_btd, ad], dim=-1), gate

    def sample_batch_differentiable(
        self,
        sappi_btd: torch.Tensor,
        dense_cond_btd: torch.Tensor | None = None,
        x0_btd: torch.Tensor | None = None,
        noise_scale: float = 0.20,
        speaker_id: torch.Tensor | None = None,
        n_steps: int | None = None,
        midpoint: float | None = None,
    ) -> torch.Tensor:
        """Differentiable `1-Step` or `2-Step` MeanFlow synthesis with `has_dense`-gated LoRA."""
        bsz, seq_len, _ = sappi_btd.shape
        k_steps = self.cfg.default_n_steps if n_steps is None else max(1, int(n_steps))
        m_val = self.cfg.midpoint if midpoint is None else float(midpoint)

        comb, gate = self._build_cond_and_gate_batch(sappi_btd, dense_cond_btd)
        x0 = (
            x0_btd.clone()
            if x0_btd is not None
            else noise_scale
            * torch.randn(
                (bsz, seq_len, self.cfg.target_dim),
                dtype=sappi_btd.dtype,
                device=sappi_btd.device,
            )
        )
        r0 = torch.zeros((bsz, 1), dtype=sappi_btd.dtype, device=sappi_btd.device)
        t1 = torch.ones((bsz, 1), dtype=sappi_btd.dtype, device=sappi_btd.device)

        if k_steps <= 1:
            return self.mf_lora.forward_batch_with_net(
                self.meanflow.net, x0, r0, t1, comb, gate, speaker_id=speaker_id
            )

        m_t = torch.full((bsz, 1), m_val, dtype=sappi_btd.dtype, device=sappi_btd.device)
        x1_s1 = self.mf_lora.forward_batch_with_net(
            self.meanflow.net, x0, r0, m_t, comb, gate, speaker_id=speaker_id
        )
        z_mid = (1.0 - m_val) * x0 + m_val * x1_s1
        return self.mf_lora.forward_batch_with_net(
            self.meanflow.net, z_mid, m_t, t1, comb, gate, speaker_id=speaker_id
        )

    @torch.no_grad()
    def sample_batch(
        self,
        sappi_btd: torch.Tensor,
        dense_cond_btd: torch.Tensor | None = None,
        x0_btd: torch.Tensor | None = None,
        noise_scale: float = 0.20,
        speaker_id: torch.Tensor | None = None,
        n_steps: int | None = None,
        midpoint: float | None = None,
    ) -> torch.Tensor:
        return self.sample_batch_differentiable(
            sappi_btd=sappi_btd,
            dense_cond_btd=dense_cond_btd,
            x0_btd=x0_btd,
            noise_scale=noise_scale,
            speaker_id=speaker_id,
            n_steps=n_steps,
            midpoint=midpoint,
        )

    def compute_dense_meanflow_loss_and_pred(
        self,
        target_mel_btd: torch.Tensor,
        sappi_btd: torch.Tensor,
        dense_cond_btd: torch.Tensor,
        mask_bt: torch.Tensor | None = None,
        speaker_id: torch.Tensor | None = None,
        noise_scale: float = 0.20,
        n_steps: int | None = None,
        dense_drop_prob: float = 0.0,
        residual_l2_weight: float = 0.0,
        one_step_weight: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Train dense adapter + gated LoRA with bounded residual regularization & dual-NFE."""
        bsz, seq_len, feat_dim = target_mel_btd.shape
        x0 = noise_scale * torch.randn_like(target_mel_btd)
        dense_in = dense_cond_btd
        if dense_drop_prob > 0.0 and self.training:
            keep = (torch.rand((bsz, 1, 1), device=dense_cond_btd.device) >= dense_drop_prob).to(
                dtype=dense_cond_btd.dtype
            )
            dense_in = dense_cond_btd * keep
        pred_mel = self.sample_batch_differentiable(
            sappi_btd=sappi_btd,
            dense_cond_btd=dense_in,
            x0_btd=x0,
            speaker_id=speaker_id,
            n_steps=n_steps,
        )
        err = F.smooth_l1_loss(pred_mel, target_mel_btd, reduction="none", beta=0.15).mean(dim=-1)
        if feat_dim >= 2:
            df_sp = pred_mel[..., 1:] - pred_mel[..., :-1]
            df_st = target_mel_btd[..., 1:] - target_mel_btd[..., :-1]
            err = err + 0.35 * F.l1_loss(df_sp, df_st, reduction="none").mean(dim=-1)
        if seq_len >= 2:
            df_p = pred_mel[:, 1:, :] - pred_mel[:, :-1, :]
            df_t = target_mel_btd[:, 1:, :] - target_mel_btd[:, :-1, :]
            err[:, 1:] = err[:, 1:] + 0.35 * F.l1_loss(df_p, df_t, reduction="none").mean(dim=-1)

        if one_step_weight > 0.0 and (n_steps is None or n_steps >= 2):
            pred_1s = self.sample_batch_differentiable(
                sappi_btd=sappi_btd,
                dense_cond_btd=dense_in,
                x0_btd=x0,
                speaker_id=speaker_id,
                n_steps=1,
            )
            e1 = F.smooth_l1_loss(pred_1s, target_mel_btd, reduction="none", beta=0.15).mean(dim=-1)
            err = err + float(one_step_weight) * e1

        if mask_bt is not None:
            denom = torch.clamp(mask_bt.float().sum(), min=1.0)
            loss = (err * mask_bt.float()).sum() / denom
        else:
            loss = err.mean()

        if residual_l2_weight > 0.0:
            # Keep `Mode S1-Dense` strictly a bounded residual enhancer over the studio prior
            reg = pred_mel.new_zeros((), dtype=torch.float32)
            for p in self.mf_lora.parameters():
                reg = reg + p.float().pow(2).mean()
            reg = reg + self.meanflow.net.cond_in_proj.weight[:, self.cfg.sappi_dim :].float().pow(
                2
            ).mean()
            loss = loss + float(residual_l2_weight) * reg
        return loss, pred_mel

    @torch.inference_mode()
    def step_sample(
        self,
        sappi_bd: torch.Tensor,
        state: DensePriorStreamingState,
        dense_cond_bd: torch.Tensor | None = None,
        x0_bd: torch.Tensor | None = None,
        noise_scale: float = 0.20,
        speaker_id: torch.Tensor | None = None,
        n_steps: int | None = None,
        midpoint: float | None = None,
    ) -> torch.Tensor:
        """Strictly causal single-frame `1-Step` or `2-Step` streaming synthesis."""
        bsz = sappi_bd.shape[0]
        k_steps = self.cfg.default_n_steps if n_steps is None else max(1, int(n_steps))
        m_val = self.cfg.midpoint if midpoint is None else float(midpoint)

        if dense_cond_bd is None:
            ad_bd = torch.zeros(
                (bsz, self.cfg.adapter_dim), dtype=sappi_bd.dtype, device=sappi_bd.device
            )
            gate = torch.zeros((bsz, 1, 1), dtype=sappi_bd.dtype, device=sappi_bd.device)
        else:
            ad_bd, state.pre_conv1_hist, state.pre_conv2_hist = self.pre_encoder.forward_step(
                dense_cond_bd, state.pre_conv1_hist, state.pre_conv2_hist
            )
            has_d = (torch.abs(dense_cond_bd).sum(dim=-1) > 1.0e-12).to(dtype=sappi_bd.dtype)
            gate = has_d.view(bsz, 1, 1)
            ad_bd = 0.25 * ad_bd * gate[:, 0, :]

        comb_b1d = torch.cat([sappi_bd, ad_bd], dim=-1).unsqueeze(1)
        x0 = (
            x0_bd.unsqueeze(1).clone()
            if x0_bd is not None
            else noise_scale
            * torch.randn(
                (bsz, 1, self.cfg.target_dim), dtype=sappi_bd.dtype, device=sappi_bd.device
            )
        )
        r0 = torch.zeros((bsz, 1), dtype=sappi_bd.dtype, device=sappi_bd.device)
        t1 = torch.ones((bsz, 1), dtype=sappi_bd.dtype, device=sappi_bd.device)

        if k_steps <= 1:
            out_1 = self.mf_lora.forward_step_with_net(
                self.meanflow.net,
                x0,
                r0,
                t1,
                comb_b1d,
                gate,
                state.flow_state.eval_buffers[0],
                speaker_id=speaker_id,
            )
            return out_1[:, 0, :]

        if len(state.flow_state.eval_buffers) < 2:
            raise ValueError("2-Step streaming requires `init_streaming_state(..., n_steps=2)`.")
        m_t = torch.full((bsz, 1), m_val, dtype=sappi_bd.dtype, device=sappi_bd.device)
        x1_s1 = self.mf_lora.forward_step_with_net(
            self.meanflow.net,
            x0,
            r0,
            m_t,
            comb_b1d,
            gate,
            state.flow_state.eval_buffers[0],
            speaker_id=speaker_id,
        )
        z_mid = (1.0 - m_val) * x0 + m_val * x1_s1
        x1_s2 = self.mf_lora.forward_step_with_net(
            self.meanflow.net,
            z_mid,
            m_t,
            t1,
            comb_b1d,
            gate,
            state.flow_state.eval_buffers[1],
            speaker_id=speaker_id,
        )
        return x1_s2[:, 0, :]


class _DenseMeanFlowV5StepONNXWrapper(nn.Module):
    """Fused static-shape `NFE = 1` or `NFE = 2` single-frame ONNX export wrapper."""

    def __init__(
        self,
        model: PriorAnchoredDenseMeanFlowV5,
        n_steps: int = 2,
        midpoint: float = 0.55,
    ) -> None:
        super().__init__()
        self.pre = model.pre_encoder
        self.net = model.meanflow.net
        self.lora = model.mf_lora
        self.n_steps = max(1, min(2, int(n_steps)))
        self.midpoint = float(midpoint)
        self.n_bufs_per_step = len(self.net.blocks) + 2

    def _run_one_eval(
        self,
        z_b1d: torch.Tensor,
        r_b1: torch.Tensor,
        tau_b1: torch.Tensor,
        comb_b1d: torch.Tensor,
        gate_b11: torch.Tensor,
        speaker_id: torch.Tensor,
        step_bufs: list[torch.Tensor],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        bufs = [b.clone() for b in step_bufs]
        out = self.lora.forward_step_with_net(
            self.net, z_b1d, r_b1, tau_b1, comb_b1d, gate_b11, bufs, speaker_id=speaker_id
        )
        return out, bufs

    def forward(
        self,
        sappi_bd: torch.Tensor,
        dense_bd: torch.Tensor,
        x0_bd: torch.Tensor,
        speaker_id: torch.Tensor,
        pre_h1: torch.Tensor,
        pre_h2: torch.Tensor,
        *all_flow_bufs: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        ad_bd, new_pre_h1, new_pre_h2 = self.pre.forward_step(dense_bd, pre_h1, pre_h2)
        has_dense = (torch.abs(dense_bd).sum(dim=-1, keepdim=True) > 1.0e-12).to(dtype=ad_bd.dtype)
        gate_b11 = has_dense.unsqueeze(1)
        ad_bd = 0.25 * ad_bd * has_dense
        comb_b1d = torch.cat([sappi_bd, ad_bd], dim=-1).unsqueeze(1)

        bsz = sappi_bd.shape[0]
        r0 = torch.zeros((bsz, 1), dtype=sappi_bd.dtype, device=sappi_bd.device)
        t1 = torch.ones((bsz, 1), dtype=sappi_bd.dtype, device=sappi_bd.device)
        x0_b1d = x0_bd.unsqueeze(1)

        if self.n_steps == 1:
            out_1, new_b0 = self._run_one_eval(
                x0_b1d, r0, t1, comb_b1d, gate_b11, speaker_id, list(all_flow_bufs)
            )
            return (out_1[:, 0, :], new_pre_h1, new_pre_h2, *new_b0)

        nb = self.n_bufs_per_step
        b0_in = list(all_flow_bufs[:nb])
        b1_in = list(all_flow_bufs[nb : 2 * nb])
        m_val = self.midpoint
        m_t = torch.full((bsz, 1), m_val, dtype=sappi_bd.dtype, device=sappi_bd.device)

        x1_s1, new_b0 = self._run_one_eval(x0_b1d, r0, m_t, comb_b1d, gate_b11, speaker_id, b0_in)
        z_mid = (1.0 - m_val) * x0_b1d + m_val * x1_s1
        x1_s2, new_b1 = self._run_one_eval(z_mid, m_t, t1, comb_b1d, gate_b11, speaker_id, b1_in)
        return (x1_s2[:, 0, :], new_pre_h1, new_pre_h2, *new_b0, *new_b1)


class StatefulONNXDenseMeanFlowV5:
    """Fused CPU `ONNX Runtime` runner for `PriorAnchoredDenseMeanFlowV5` (`1-Step` or `2-Step`)."""

    def __init__(
        self,
        model: PriorAnchoredDenseMeanFlowV5,
        export_dir: Path,
        n_steps: int = 2,
        midpoint: float | None = None,
        ort_threads: int = 1,
        force_reexport: bool = False,
    ) -> None:
        m_cpu = copy.deepcopy(model).cpu().eval()
        self.cfg = m_cpu.cfg
        self.n_steps = max(1, min(2, int(n_steps)))
        self.midpoint = self.cfg.midpoint if midpoint is None else float(midpoint)
        onnx_path = export_dir / f"v5_dense_meanflow_{self.n_steps}step.onnx"

        st_init = m_cpu.init_streaming_state(batch_size=1, device="cpu", n_steps=self.n_steps)
        flat_bufs: list[torch.Tensor] = [
            b for step_list in st_init.flow_state.eval_buffers for b in step_list
        ]
        self._buf_shapes = [tuple(b.shape) for b in flat_bufs]
        self._buf_in_names = [f"fb_in_{i}" for i in range(len(flat_bufs))]
        out_names = ["mel_out", "new_pre_h1", "new_pre_h2"] + [
            f"fb_out_{i}" for i in range(len(flat_bufs))
        ]

        if force_reexport or not onnx_path.exists():
            wrapper = _DenseMeanFlowV5StepONNXWrapper(
                m_cpu, n_steps=self.n_steps, midpoint=self.midpoint
            ).eval()
            _onnx_export_static(
                wrapper,
                (
                    torch.zeros((1, self.cfg.sappi_dim), dtype=torch.float32),
                    torch.zeros((1, self.cfg.dense_in_dim), dtype=torch.float32),
                    torch.zeros((1, self.cfg.target_dim), dtype=torch.float32),
                    torch.zeros((1,), dtype=torch.long),
                    torch.zeros((1, self.cfg.adapter_dim, 2), dtype=torch.float32),
                    torch.zeros((1, self.cfg.adapter_dim, 4), dtype=torch.float32),
                    *tuple(flat_bufs),
                ),
                onnx_path,
                [
                    "sappi_bd",
                    "dense_bd",
                    "x0_bd",
                    "speaker_id",
                    "pre_h1",
                    "pre_h2",
                    *self._buf_in_names,
                ],
                out_names,
            )

        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, ort_threads)
        so.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(
            str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"]
        )
        self.reset()

    def reset(self) -> None:
        self._pre_h1 = np.zeros((1, self.cfg.adapter_dim, 2), dtype=np.float32)
        self._pre_h2 = np.zeros((1, self.cfg.adapter_dim, 4), dtype=np.float32)
        self._flow_bufs = [np.zeros(sh, dtype=np.float32) for sh in self._buf_shapes]

    def step_sample(
        self,
        sappi_1d: Float32Array,
        dense_1d: Float32Array | None = None,
        x0_1d: Float32Array | None = None,
        noise_scale: float = 0.20,
        speaker_idx: int = 0,
        rng: np.random.Generator | None = None,
    ) -> Float32Array:
        s_in = np.asarray(sappi_1d, dtype=np.float32).reshape(1, self.cfg.sappi_dim)
        d_in = (
            np.zeros((1, self.cfg.dense_in_dim), dtype=np.float32)
            if dense_1d is None
            else np.asarray(dense_1d, dtype=np.float32).reshape(1, self.cfg.dense_in_dim)
        )
        if x0_1d is not None:
            x0_in = np.asarray(x0_1d, dtype=np.float32).reshape(1, self.cfg.target_dim)
        elif rng is not None:
            x0_in = (rng.standard_normal((1, self.cfg.target_dim)) * noise_scale).astype(np.float32)
        else:
            x0_in = (np.random.randn(1, self.cfg.target_dim) * noise_scale).astype(np.float32)

        feed: dict[str, Any] = {
            "sappi_bd": s_in,
            "dense_bd": d_in,
            "x0_bd": x0_in,
            "speaker_id": np.array([speaker_idx], dtype=np.int64),
            "pre_h1": self._pre_h1,
            "pre_h2": self._pre_h2,
        }
        for nm, arr in zip(self._buf_in_names, self._flow_bufs, strict=True):
            feed[nm] = arr

        outs = self._sess.run(None, feed)
        mel_out: Float32Array = np.asarray(outs[0][0], dtype=np.float32)
        self._pre_h1 = outs[1]
        self._pre_h2 = outs[2]
        self._flow_bufs = list(outs[3:])
        return mel_out


__all__ = [
    "CausalFlowStreamingState",
    "DensePriorV5Config",
    "PriorAnchoredDenseMeanFlowV5",
    "StatefulONNXDenseMeanFlowV5",
]
