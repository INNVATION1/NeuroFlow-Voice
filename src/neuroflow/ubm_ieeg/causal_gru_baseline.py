"""Lightweight Strictly Causal (`0.0 ms` Lookahead) 2-Layer GRU-CTC `iEEG` Baseline.

Provides an attribution-control recurrent baseline (`~1.1M` parameters) that shares the exact
`StudentBatchOutput` / `StudentStepOutput` interface of `CausalDistilledIEEGStudent` so it can be
trained and scored by `compute_causal_distillation_loss` and `_predict_student_with_modality`
without architectural glue:
  - Strictly causal `(B, T, C)` shift-slice + `F.linear` temporal mixing (MPS `Conv1dBackward`-safe,
    weight-shared between `forward_batch` and `forward_step`).
  - Unidirectional multi-layer `nn.GRU` (`bidirectional=False`) with exact `0.0` future leakage.
  - Causal `50 Hz` (`20 ms`) heads (`phn_head_50hz`, `prosody_head`, `teacher_proj`) plus
    `12.5 Hz` (`80 ms`) CTC head applied strictly on every 4th causal frame `h_50[:, 3::4, :]`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from neuroflow.sappi import B2T_NUM_PHONEMES
from neuroflow.ubm_ieeg.causal_distill_student import StudentBatchOutput, StudentStepOutput
from neuroflow.vocoder import MIMI_NEURAL_STRIDE


@dataclass(frozen=True, slots=True)
class CausalGRUBaselineConfig:
    """Architecture hyperparameters for `CausalGRUCTCIeegBaseline`."""

    in_channels: int
    hidden_dim: int = 256
    num_layers: int = 2
    conv_kernel: int = 3
    num_phonemes: int = B2T_NUM_PHONEMES
    teacher_dim: int = 384
    dropout: float = 0.15
    channel_drop_prob: float = 0.10


@dataclass
class CausalGRUBaselineState:
    """Streaming state for single-frame (`20 ms`) causal GRU baseline inference."""

    conv_hist: torch.Tensor  # (B, conv_kernel - 1, hidden_dim)
    gru_h: torch.Tensor  # (num_layers, B, hidden_dim)
    frame_step_idx: int


class CausalGRUCTCIeegBaseline(nn.Module):
    """Lightweight strictly causal 2-layer GRU-CTC `iEEG` baseline (`0.0 ms` lookahead)."""

    def __init__(self, cfg: CausalGRUBaselineConfig) -> None:
        super().__init__()
        if cfg.in_channels < 1:
            raise ValueError(f"in_channels must be >= 1, got {cfg.in_channels}.")
        if cfg.hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {cfg.hidden_dim}.")
        if cfg.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {cfg.num_layers}.")
        if cfg.conv_kernel < 1:
            raise ValueError(f"conv_kernel must be >= 1, got {cfg.conv_kernel}.")
        self.cfg = cfg
        self.patch_stride: int = int(MIMI_NEURAL_STRIDE)

        self.in_norm = nn.LayerNorm(cfg.in_channels)
        self.in_proj = nn.Linear(cfg.in_channels, cfg.hidden_dim)
        self.in_drop = nn.Dropout(cfg.dropout)

        # Strictly causal left-padded temporal mixing weight-shared with `forward_step` via F.linear
        self.temporal_mix = nn.Linear(cfg.conv_kernel * cfg.hidden_dim, cfg.hidden_dim)
        self.conv_norm = nn.LayerNorm(cfg.hidden_dim)
        self.conv_drop = nn.Dropout(cfg.dropout)

        self.gru = nn.GRU(
            input_size=cfg.hidden_dim,
            hidden_size=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
        )
        self.out_norm = nn.LayerNorm(cfg.hidden_dim)

        self.phn_head_50hz = nn.Linear(cfg.hidden_dim, cfg.num_phonemes)
        self.phn_head_12_5hz = nn.Linear(cfg.hidden_dim, cfg.num_phonemes)
        self.prosody_head = nn.Linear(cfg.hidden_dim, 3)
        self.teacher_proj = nn.Linear(cfg.hidden_dim, cfg.teacher_dim)

    def _apply_channel_dropout(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self.training
            and self.cfg.channel_drop_prob > 0.0
            and x.shape[-1] >= 4
        ):
            keep_p = 1.0 - self.cfg.channel_drop_prob
            shape = (x.shape[0], 1, x.shape[-1]) if x.ndim == 3 else (x.shape[0], x.shape[-1])
            mask = (torch.rand(shape, device=x.device, dtype=x.dtype) < keep_p).to(x.dtype)
            return x * (mask / keep_p)
        return x

    def _encode_input(self, x: torch.Tensor) -> torch.Tensor:
        x_in = self._apply_channel_dropout(x)
        proj: torch.Tensor = self.in_proj(self.in_norm(x_in))
        out: torch.Tensor = self.in_drop(F.gelu(proj))
        return out

    def _apply_causal_temporal_mix_batch(self, h_bth: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, h_dim = h_bth.shape
        k_size = self.cfg.conv_kernel
        if k_size == 1:
            taps = h_bth.contiguous()
        else:
            pad = h_bth.new_zeros((bsz, k_size - 1, h_dim))
            h_pad = torch.cat([pad, h_bth], dim=1)
            taps = torch.cat(
                [h_pad[:, tap : tap + seq_len, :] for tap in range(k_size)],
                dim=-1,
            ).contiguous()
        mixed = F.linear(taps, self.temporal_mix.weight, self.temporal_mix.bias)
        out: torch.Tensor = self.conv_norm(h_bth + self.conv_drop(F.gelu(mixed)))
        return out

    def _apply_causal_temporal_mix_step(
        self,
        h_bh: torch.Tensor,
        conv_hist: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = h_bh.shape[0]
        k_size = self.cfg.conv_kernel
        if k_size == 1:
            taps = h_bh
            next_hist = conv_hist
        else:
            window = torch.cat([conv_hist, h_bh.unsqueeze(1)], dim=1)  # (B, K, H)
            taps = window.reshape(bsz, -1)
            next_hist = window[:, 1:, :]
        mixed = F.linear(taps, self.temporal_mix.weight, self.temporal_mix.bias)
        out: torch.Tensor = self.conv_norm(h_bh + self.conv_drop(F.gelu(mixed)))
        return out, next_hist

    def init_state(
        self,
        batch_size: int = 1,
        device: torch.device | str | None = None,
    ) -> CausalGRUBaselineState:
        """Allocate zero-initialized causal streaming state."""
        ref_param = self.in_proj.weight
        dev = torch.device(device) if device is not None else ref_param.device
        dtype = ref_param.dtype
        hist_len = max(0, self.cfg.conv_kernel - 1)
        conv_hist = torch.zeros(
            (batch_size, hist_len, self.cfg.hidden_dim), dtype=dtype, device=dev
        )
        gru_h = torch.zeros(
            (self.cfg.num_layers, batch_size, self.cfg.hidden_dim), dtype=dtype, device=dev
        )
        return CausalGRUBaselineState(conv_hist=conv_hist, gru_h=gru_h, frame_step_idx=0)

    def forward_batch(
        self,
        x_btc: torch.Tensor,
        channel_coords_nc: torch.Tensor | None = None,
        modality_id: int = 1,
    ) -> StudentBatchOutput:
        """Strictly causal batch forward returning `StudentBatchOutput`."""
        _ = (channel_coords_nc, modality_id)
        if x_btc.ndim != 3:
            raise ValueError(f"Expected 3D input (B, T, C), got shape {tuple(x_btc.shape)}.")
        if x_btc.shape[-1] != self.cfg.in_channels:
            raise ValueError(
                f"Expected in_channels={self.cfg.in_channels}, got {x_btc.shape[-1]}."
            )
        bsz, seq_len, _ = x_btc.shape
        if seq_len == 0:
            dev = x_btc.device
            dtype = x_btc.dtype
            return StudentBatchOutput(
                phn_logits_12_5hz=torch.empty(
                    (bsz, 0, self.cfg.num_phonemes), dtype=dtype, device=dev
                ),
                phn_logits_50hz=torch.empty(
                    (bsz, 0, self.cfg.num_phonemes), dtype=dtype, device=dev
                ),
                prosody_pred_50hz=torch.empty((bsz, 0, 3), dtype=dtype, device=dev),
                cond_50hz=torch.empty((bsz, 0, self.cfg.hidden_dim), dtype=dtype, device=dev),
                teacher_proj_50hz=torch.empty(
                    (bsz, 0, self.cfg.teacher_dim), dtype=dtype, device=dev
                ),
                mel_pred_50hz=None,
            )

        h = self._encode_input(x_btc)
        h_conv = self._apply_causal_temporal_mix_batch(h)
        gru_out, _ = self.gru(h_conv)
        h_50: torch.Tensor = self.out_norm(gru_out)

        phn_50: torch.Tensor = self.phn_head_50hz(h_50)
        h_12 = h_50[:, self.patch_stride - 1 :: self.patch_stride, :]
        phn_12: torch.Tensor = self.phn_head_12_5hz(h_12)
        pro_50: torch.Tensor = self.prosody_head(h_50)
        t_proj: torch.Tensor = self.teacher_proj(h_50)
        return StudentBatchOutput(
            phn_logits_12_5hz=phn_12,
            phn_logits_50hz=phn_50,
            prosody_pred_50hz=pro_50,
            cond_50hz=h_50,
            teacher_proj_50hz=t_proj,
            mel_pred_50hz=None,
        )

    def forward(
        self,
        x_btc: torch.Tensor,
        channel_coords_nc: torch.Tensor | None = None,
        modality_id: int = 1,
    ) -> StudentBatchOutput:
        return self.forward_batch(
            x_btc, channel_coords_nc=channel_coords_nc, modality_id=modality_id
        )

    def forward_step(
        self,
        x_bc: torch.Tensor,
        state: CausalGRUBaselineState,
        channel_coords_nc: torch.Tensor | None = None,
        modality_id: int = 1,
    ) -> tuple[StudentStepOutput, CausalGRUBaselineState]:
        """Single `20 ms` (`50 Hz`) streaming causal step matching `forward_batch` `< 1e-5`."""
        _ = (channel_coords_nc, modality_id)
        if x_bc.ndim != 2:
            raise ValueError(f"Expected 2D input (B, C), got shape {tuple(x_bc.shape)}.")
        if x_bc.shape[-1] != self.cfg.in_channels:
            raise ValueError(
                f"Expected in_channels={self.cfg.in_channels}, got {x_bc.shape[-1]}."
            )

        h_t = self._encode_input(x_bc)
        h_conv_t, next_conv_hist = self._apply_causal_temporal_mix_step(h_t, state.conv_hist)
        gru_step, next_gru_h = self.gru(h_conv_t.unsqueeze(1), state.gru_h)
        h_50_t: torch.Tensor = self.out_norm(gru_step.squeeze(1))

        phn_50_t: torch.Tensor = self.phn_head_50hz(h_50_t)
        pro_50_t: torch.Tensor = self.prosody_head(h_50_t)

        next_step_idx = state.frame_step_idx + 1
        phn_12_patch: torch.Tensor | None = (
            self.phn_head_12_5hz(h_50_t) if (next_step_idx % self.patch_stride == 0) else None
        )
        next_state = CausalGRUBaselineState(
            conv_hist=next_conv_hist,
            gru_h=next_gru_h,
            frame_step_idx=next_step_idx,
        )
        return (
            StudentStepOutput(
                phn_logits_50hz=phn_50_t,
                prosody_pred_50hz=pro_50_t,
                cond_50hz=h_50_t,
                phn_logits_12_5hz_patch=phn_12_patch,
            ),
            next_state,
        )


__all__ = [
    "CausalGRUBaselineConfig",
    "CausalGRUBaselineState",
    "CausalGRUCTCIeegBaseline",
]
