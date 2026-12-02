"""Prior-Anchored Dense-Residual `1-Step MeanFlow` (`Mode S1-Dense` & `Mode S2-v4`).

Solves the fundamental trade-off between `Option A` (`v2/v3` frozen studio voice prior behind a
narrow `45D SAPPI` bottleneck) and `Option B` (`v1` dense neural flow matching without studio
multi-speaker priors):

  - Expands `CausalAdaLNConvNet.cond_in_proj` from `SAPPI_DIM (45)` to `45 + dense_adapter_dim`,
    copying `100%` of the pretrained Phase 1 `LibriTTS-R` 40-speaker `1-Step MeanFlow` & `OT-CFM`
    weights into `[:, :45]` while initializing `[:, 45:] = 0.0` behind a strictly causal
    `CausalDensePreEncoder`.
  - **Step-0 Bit-Identity Guarantee**: Before fine-tuning on `T15`, outputs for ANY dense neural
    input match the Phase 1 40-speaker studio prior (`max_abs_diff < 1e-6`).
  - **End-to-End Coarticulation Fine-Tuning & Self-Distillation**: Unlocks sub-phonemic consonant
    bursts and `10 ms/20 ms` pitch modulation in `< 35 ms` `Mode S1-Dense` while preserving
    zero-retrain 40-speaker Female/Male timbre switching!
"""

from __future__ import annotations

import copy
import functools
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from neuroflow.acoustic_prior import PretrainedAudioPriorBundle
from neuroflow.flow import (
    CausalFlowConfig,
    CausalFlowStreamingState,
    FrameCausalOTCFMHead,
    OneStepMeanFlowHead,
)
from neuroflow.flow.causal_flow import _causal_conv1d_btd
from neuroflow.sappi import SAPPI_DIM


@dataclass(frozen=True, slots=True)
class DensePriorFlowConfig:
    """Configuration for `PriorAnchoredDenseMeanFlow`."""

    sappi_dim: int = SAPPI_DIM  # 45
    dense_in_dim: int = 384  # matches `TriModalFrontendConfig.cond_dim`
    adapter_dim: int = 128
    target_dim: int = 100  # Space A Vocos 100-bin Mel
    hidden_dim: int = 256
    num_speakers: int = 40
    speaker_emb_dim: int = 32
    dilations: tuple[int, ...] = (1, 2, 4, 1)


@dataclass
class DensePriorStreamingState:
    """Streaming delay lines for both `CausalDensePreEncoder` and `OneStepMeanFlowHead`."""

    pre_conv1_hist: torch.Tensor  # (B, adapter_dim, 2) for kernel=3, dilation=1
    pre_conv2_hist: torch.Tensor  # (B, adapter_dim, 4) for kernel=3, dilation=2
    flow_state: CausalFlowStreamingState


class CausalDensePreEncoder(nn.Module):
    """MPS-safe strictly causal pre-encoder mapping `dense_cond_50hz` -> `adapter_dim`."""

    def __init__(self, in_dim: int, adapter_dim: int) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.adapter_dim = adapter_dim
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, adapter_dim),
            nn.SiLU(),
            nn.LayerNorm(adapter_dim),
        )
        self.conv1 = nn.Conv1d(adapter_dim, adapter_dim, kernel_size=3, dilation=1, padding=0)
        self.norm1 = nn.LayerNorm(adapter_dim)
        self.conv2 = nn.Conv1d(adapter_dim, adapter_dim, kernel_size=3, dilation=2, padding=0)
        self.norm2 = nn.LayerNorm(adapter_dim)

    def forward_batch(self, dense_btd: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(dense_btd)
        h = self.norm1(h + _causal_conv1d_btd(F.silu(h), self.conv1))
        out: torch.Tensor = self.norm2(h + _causal_conv1d_btd(F.silu(h), self.conv2))
        return out

    def forward_step(
        self,
        dense_bd: torch.Tensor,
        conv1_hist: torch.Tensor,
        conv2_hist: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_b1d = self.in_proj(dense_bd.unsqueeze(1))
        in1 = torch.cat([conv1_hist, F.silu(h_b1d).transpose(1, 2)], dim=2)
        new_h1 = in1[:, :, 1:].contiguous()
        h_b1d = self.norm1(h_b1d + self.conv1(in1).transpose(1, 2))

        in2 = torch.cat([conv2_hist, F.silu(h_b1d).transpose(1, 2)], dim=2)
        new_h2 = in2[:, :, 1:].contiguous()
        out_b1d = self.norm2(h_b1d + self.conv2(in2).transpose(1, 2))
        return out_b1d[:, 0, :], new_h1, new_h2


def _expand_flow_head_cond_in(
    src_head: OneStepMeanFlowHead | FrameCausalOTCFMHead,
    extra_cond_dim: int,
) -> CausalFlowConfig:
    """Expand `net.cond_in_proj` & `net.null_cond` in-place with zero-initialized dense columns."""
    old_cfg = src_head.cfg
    old_cond_dim = old_cfg.cond_dim
    new_cond_dim = old_cond_dim + extra_cond_dim
    new_cfg = CausalFlowConfig(
        target_dim=old_cfg.target_dim,
        cond_dim=new_cond_dim,
        hidden_dim=old_cfg.hidden_dim,
        kernel_size=old_cfg.kernel_size,
        dilations=old_cfg.dilations,
        num_speakers=old_cfg.num_speakers,
        speaker_emb_dim=old_cfg.speaker_emb_dim,
        sigma_min=old_cfg.sigma_min,
        cfg_drop_prob=old_cfg.cfg_drop_prob,
    )

    old_lin = src_head.net.cond_in_proj
    dev = old_lin.weight.device
    dt = old_lin.weight.dtype
    new_lin = nn.Linear(new_cond_dim, old_cfg.hidden_dim, device=dev, dtype=dt)
    with torch.no_grad():
        new_lin.weight.zero_()
        new_lin.weight[:, :old_cond_dim].copy_(old_lin.weight)
        new_lin.bias.copy_(old_lin.bias)

    old_null = src_head.net.null_cond.data
    new_null = torch.zeros((1, 1, new_cond_dim), device=dev, dtype=dt)
    new_null[:, :, :old_cond_dim].copy_(old_null)

    src_head.cfg = new_cfg
    src_head.net.cfg = new_cfg
    src_head.net.cond_in_proj = new_lin
    src_head.net.null_cond = nn.Parameter(new_null)
    return new_cfg


def _mask_leading_cols_grad(grad: torch.Tensor, keep_from: int) -> torch.Tensor:
    masked = grad.clone()
    masked[:, :keep_from] = 0.0
    return masked


class PriorAnchoredDenseMeanFlow(nn.Module):
    """Studio-prior-anchored `1-Step MeanFlow` + `OT-CFM` teacher with dense neural conditioning."""

    def __init__(
        self,
        cfg: DensePriorFlowConfig,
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

    @classmethod
    def from_pretrained_prior_bundle(
        cls,
        bundle: PretrainedAudioPriorBundle,
        dense_in_dim: int = 384,
        adapter_dim: int = 128,
    ) -> PriorAnchoredDenseMeanFlow:
        """Construct directly from Phase 1 `LibriTTS-R` 40-speaker `audio_prior_bundle.pt`."""
        sp_a = bundle.space_a_cfg
        cfg = DensePriorFlowConfig(
            sappi_dim=sp_a.cond_dim,
            dense_in_dim=dense_in_dim,
            adapter_dim=adapter_dim,
            target_dim=sp_a.target_dim,
            hidden_dim=sp_a.hidden_dim,
            num_speakers=sp_a.num_speakers,
            speaker_emb_dim=sp_a.speaker_emb_dim,
            dilations=sp_a.dilations,
        )
        return cls(cfg=cfg, meanflow_head=bundle.meanflow_a, cfm_teacher=bundle.cfm_a)

    def parameter_groups(
        self,
        adapter_lr: float = 1.0e-3,
        backbone_lr: float = 0.0,
    ) -> list[dict[str, object]]:
        """Differential LR groups: fast dense adapter learning + exact 40-speaker prior lock."""
        s_dim = self.cfg.sappi_dim
        for head in (self.meanflow, self.cfm_teacher):
            for p in head.net.spk_emb.parameters():
                p.requires_grad_(False)
            for p in head.net.spk_proj.parameters():
                p.requires_grad_(False)
            for p in head.net.spk_mod_proj.parameters():
                p.requires_grad_(False)

        if backbone_lr <= 0.0:
            # Freeze 100% of 40-speaker prior weights (`cond_in_proj[:, :45]`, `bias`, & AdaLN);
            # train ONLY `pre_encoder` and `cond_in_proj.weight[:, 45:]` (`weight_decay=0.0`)!
            for head in (self.meanflow, self.cfm_teacher):
                for p in head.parameters():
                    p.requires_grad_(False)
                w_proj = head.net.cond_in_proj.weight
                w_proj.requires_grad_(True)
                hook_fn = functools.partial(_mask_leading_cols_grad, keep_from=s_dim)
                w_proj.register_hook(hook_fn)  # type: ignore[no-untyped-call]

            proj_weights = [
                self.meanflow.net.cond_in_proj.weight,
                self.cfm_teacher.net.cond_in_proj.weight,
            ]
            return [
                {
                    "params": list(self.pre_encoder.parameters()),
                    "lr": adapter_lr,
                    "weight_decay": 1e-4,
                },
                {"params": proj_weights, "lr": adapter_lr, "weight_decay": 0.0},
            ]

        fast_params: list[nn.Parameter] = list(self.pre_encoder.parameters())
        fast_ids = {id(p) for p in fast_params}
        for head in (self.meanflow, self.cfm_teacher):
            for p in head.net.cond_in_proj.parameters():
                if p.requires_grad and id(p) not in fast_ids:
                    fast_params.append(p)
                    fast_ids.add(id(p))

        slow_params = [p for p in self.parameters() if p.requires_grad and id(p) not in fast_ids]
        return [
            {"params": fast_params, "lr": adapter_lr, "weight_decay": 1e-4},
            {"params": slow_params, "lr": backbone_lr, "weight_decay": 1e-4},
        ]

    def init_streaming_state(
        self,
        batch_size: int = 1,
        device: torch.device | str = "cpu",
    ) -> DensePriorStreamingState:
        dev = torch.device(device)
        return DensePriorStreamingState(
            pre_conv1_hist=torch.zeros(
                (batch_size, self.cfg.adapter_dim, 2), dtype=torch.float32, device=dev
            ),
            pre_conv2_hist=torch.zeros(
                (batch_size, self.cfg.adapter_dim, 4), dtype=torch.float32, device=dev
            ),
            flow_state=self.meanflow.init_streaming_state(batch_size=batch_size, device=dev),
        )

    def build_combined_cond_batch(
        self,
        sappi_btd: torch.Tensor,
        dense_cond_btd: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Concatenate `[sappi_45d || causal_dense_adapter]` (`zeros` if `Mode S2` pure SAPPI)."""
        if dense_cond_btd is None:
            ad = torch.zeros(
                (sappi_btd.shape[0], sappi_btd.shape[1], self.cfg.adapter_dim),
                dtype=sappi_btd.dtype,
                device=sappi_btd.device,
            )
        else:
            ad = self.pre_encoder.forward_batch(dense_cond_btd)
        return torch.cat([sappi_btd, ad], dim=-1)

    def compute_cfm_teacher_loss(
        self,
        target_mel_btd: torch.Tensor,
        sappi_btd: torch.Tensor,
        dense_cond_btd: torch.Tensor | None,
        mask_bt: torch.Tensor | None = None,
        speaker_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Stage-A `OT-CFM` teacher adaptation loss (with 20% dense-dropout for S2)."""
        if dense_cond_btd is None or (
            self.training and float(torch.rand((), device=sappi_btd.device).item()) < 0.20
        ):
            comb = self.build_combined_cond_batch(sappi_btd, None)
        else:
            comb = self.build_combined_cond_batch(sappi_btd, dense_cond_btd)
        return self.cfm_teacher.compute_loss(
            target_mel_btd, comb, mask_bt=mask_bt, speaker_id=speaker_id
        )

    def sync_meanflow_from_teacher(self) -> None:
        """Copy adapted `OT-CFM` teacher weights into `meanflow` before 1-step distillation."""
        if not self.meanflow.net.out_proj.weight.requires_grad:
            # Keep pretrained 1-step studio backbone intact; only warm-start dense adapter cols!
            s_dim = self.cfg.sappi_dim
            with torch.no_grad():
                self.meanflow.net.cond_in_proj.weight[:, s_dim:].copy_(
                    self.cfm_teacher.net.cond_in_proj.weight[:, s_dim:]
                )
            return
        self.meanflow.load_from_cfm_teacher(self.cfm_teacher)

    def compute_distill_meanflow_loss(
        self,
        target_mel_btd: torch.Tensor,
        sappi_btd: torch.Tensor,
        dense_cond_btd: torch.Tensor | None,
        teacher_cfg_scale: float = 1.20,
        mask_bt: torch.Tensor | None = None,
        speaker_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Stage-B bounded endpoint `1-Step MeanFlow` distillation + interval consistency."""
        self.cfm_teacher.eval()
        if dense_cond_btd is None or (
            self.training and float(torch.rand((), device=sappi_btd.device).item()) < 0.20
        ):
            comb = self.build_combined_cond_batch(sappi_btd, None)
        else:
            comb = self.build_combined_cond_batch(sappi_btd, dense_cond_btd)
        return self.meanflow.compute_meanflow_loss(
            target_mel_btd,
            comb,
            teacher=self.cfm_teacher,
            teacher_cfg_scale=teacher_cfg_scale,
            mask_bt=mask_bt,
            speaker_id=speaker_id,
        )

    @torch.no_grad()
    def sample_batch(
        self,
        sappi_btd: torch.Tensor,
        dense_cond_btd: torch.Tensor | None = None,
        x0_btd: torch.Tensor | None = None,
        noise_scale: float = 0.20,
        speaker_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        comb = self.build_combined_cond_batch(sappi_btd, dense_cond_btd)
        return self.meanflow.sample_batch(
            comb, x0_btd=x0_btd, noise_scale=noise_scale, speaker_id=speaker_id
        )

    @torch.inference_mode()
    def step_sample(
        self,
        sappi_bd: torch.Tensor,
        state: DensePriorStreamingState,
        dense_cond_bd: torch.Tensor | None = None,
        x0_bd: torch.Tensor | None = None,
        noise_scale: float = 0.20,
        speaker_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if dense_cond_bd is None:
            ad_bd = torch.zeros(
                (sappi_bd.shape[0], self.cfg.adapter_dim),
                dtype=sappi_bd.dtype,
                device=sappi_bd.device,
            )
        else:
            ad_bd, state.pre_conv1_hist, state.pre_conv2_hist = self.pre_encoder.forward_step(
                dense_cond_bd, state.pre_conv1_hist, state.pre_conv2_hist
            )
        comb_bd = torch.cat([sappi_bd, ad_bd], dim=-1)
        return self.meanflow.step_sample(
            comb_bd,
            state.flow_state,
            x0_bd=x0_bd,
            noise_scale=noise_scale,
            speaker_id=speaker_id,
        )
