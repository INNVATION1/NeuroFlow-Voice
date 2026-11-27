"""Pluggable Neural Read-In Adapters for longitudinal & cross-subject foundation models.

Provides:
  1. `NeuralReadInAdapter`: Abstract base class decoupling heterogeneous electrode arrays from
     the shared `CausalMultimodalFrontend` RoPE Transformer backbone.
  2. `SessionAffineReadIn`: Day/Session-specific affine + softsign adapter supporting dynamic
     `add_new_sessions(...)` expansion for 5-minute rapid chronic-drift calibration (Phase 2).
  3. `PerceiverCoordReadIn`: 3D MNI coordinate + modality-aware Perceiver cross-attention
     bottleneck mapping arbitrary channel counts `(B, T, N_ch)` to fixed `out_features`
     with zero future leakage (Phase 3 plug-and-play slot).
"""

from __future__ import annotations

import abc
import math

import torch
import torch.nn.functional as F
from torch import nn


class NeuralReadInAdapter(nn.Module, abc.ABC):
    """Abstract causal per-frame spatial read-in layer `(B, T, C_raw) -> (B, T, D_out)`."""

    @property
    @abc.abstractmethod
    def out_features(self) -> int:
        """Output feature dimension fed into the shared dual-scale causal backbone."""

    @abc.abstractmethod
    def forward_batch(
        self,
        x_btc: torch.Tensor,
        session_idx: torch.Tensor,
        channel_coords_nc: torch.Tensor | None = None,
        modality_id: int = 0,
    ) -> torch.Tensor:
        """Transform `(B, T, C_raw)` neural frames causally without temporal lookahead."""

    @abc.abstractmethod
    def forward_step(
        self,
        x_bc: torch.Tensor,
        session_idx: torch.Tensor,
        channel_coords_nc: torch.Tensor | None = None,
        modality_id: int = 0,
    ) -> torch.Tensor:
        """Transform a single `20 ms` frame `(B, C_raw)` -> `(B, 1, D_out)`."""


class SessionAffineReadIn(NeuralReadInAdapter):
    """Session-specific affine + Softsign adapter with zero-retrain session expansion."""

    def __init__(
        self,
        in_features: int = 512,
        num_sessions: int = 6,
        input_dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self._in_features = in_features
        self.weights = nn.Parameter(
            torch.eye(in_features, dtype=torch.float32).unsqueeze(0).repeat(num_sessions, 1, 1)
        )
        self.bias = nn.Parameter(torch.zeros(num_sessions, 1, in_features, dtype=torch.float32))
        self.in_drop = nn.Dropout(input_dropout)

    @property
    def out_features(self) -> int:
        return self._in_features

    @property
    def num_sessions(self) -> int:
        return int(self.weights.shape[0])

    @torch.no_grad()
    def add_new_sessions(self, num_new: int, init_from_recent: int = 5) -> tuple[int, int]:
        """Append `num_new` calibration sessions initialized from mean of recent sessions.

        Returns `(start_session_idx, end_session_idx_exclusive)` for the newly added sessions.
        """
        if num_new <= 0:
            cur = self.num_sessions
            return cur, cur
        old_n = self.num_sessions
        dev = self.weights.device
        dtype = self.weights.dtype
        k = min(old_n, max(1, init_from_recent))
        w_init = self.weights[-k:].mean(dim=0, keepdim=True).repeat(num_new, 1, 1).clone()
        b_init = self.bias[-k:].mean(dim=0, keepdim=True).repeat(num_new, 1, 1).clone()
        self.weights = nn.Parameter(torch.cat([self.weights.data, w_init.to(dev, dtype)], dim=0))
        self.bias = nn.Parameter(torch.cat([self.bias.data, b_init.to(dev, dtype)], dim=0))
        return old_n, old_n + num_new

    def forward_batch(
        self,
        x_btc: torch.Tensor,
        session_idx: torch.Tensor,
        channel_coords_nc: torch.Tensor | None = None,
        modality_id: int = 0,
    ) -> torch.Tensor:
        _ = (channel_coords_nc, modality_id)
        w = self.weights[session_idx]
        b = self.bias[session_idx]
        adap = F.softsign(torch.bmm(x_btc, w) + b)
        out: torch.Tensor = self.in_drop(adap) if self.training else adap
        return out

    def forward_step(
        self,
        x_bc: torch.Tensor,
        session_idx: torch.Tensor,
        channel_coords_nc: torch.Tensor | None = None,
        modality_id: int = 0,
    ) -> torch.Tensor:
        _ = (channel_coords_nc, modality_id)
        w = self.weights[session_idx]
        b = self.bias[session_idx]
        out: torch.Tensor = F.softsign(torch.bmm(x_bc.unsqueeze(1), w) + b)
        return out


class _FourierCoordEncoder(nn.Module):
    """3D anatomical MNI coordinate `(N_ch, 3)` Fourier positional encoder."""

    freqs: torch.Tensor

    def __init__(self, num_bands: int = 8, out_dim: int = 64) -> None:
        super().__init__()
        freqs = 2.0 ** torch.linspace(0.0, float(num_bands - 1), num_bands, dtype=torch.float32)
        self.register_buffer("freqs", freqs * math.pi, persistent=False)
        raw_dim = 3 * num_bands * 2 + 3
        self.proj = nn.Linear(raw_dim, out_dim)

    def forward(self, coords_nc: torch.Tensor) -> torch.Tensor:
        # coords_nc: (N_ch, 3) normalized to [-1, 1] (e.g. MNI mm / 100.0)
        scaled = coords_nc.unsqueeze(-1) * self.freqs  # (N_ch, 3, B_f)
        flat = scaled.reshape(coords_nc.shape[0], -1)
        feat = torch.cat([coords_nc, torch.sin(flat), torch.cos(flat)], dim=-1)
        out: torch.Tensor = self.proj(feat)
        return out


class PerceiverCoordReadIn(NeuralReadInAdapter):
    """Phase 3 Full-Rank 3D-Coordinate Perceiver Spatial-Kernel Read-In Adapter.

    Maps variable-channel intracranial arrays `(B, T, N_ch)` (e.g. 256-ch Utah spikes or
    54-127 contact human sEEG shafts) annotated with 3D anatomical coordinates `(N_ch, 3)`
    or `(N_ch, 4)` (`[x, y, z, subband_id]`) into fixed `out_features` via coordinate-bound
    multi-head latent cross-attention (`sum_c A_{h,m,c} (x_{t,c} V_c)`) + nonlinear MLP.
    """

    def __init__(
        self,
        out_features: int = 512,
        num_latents: int = 64,
        latent_dim: int = 64,
        n_heads: int = 4,
        num_modalities: int = 4,
        num_subbands: int = 8,
        channel_drop_prob: float = 0.15,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        if latent_dim % n_heads != 0:
            raise ValueError("latent_dim must be divisible by n_heads.")
        self._out_features = out_features
        self.num_latents = num_latents
        self.latent_dim = latent_dim
        self.n_heads = n_heads
        self.num_subbands = num_subbands
        self.channel_drop_prob = channel_drop_prob
        self.head_dim = latent_dim // n_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.coord_enc = _FourierCoordEncoder(num_bands=8, out_dim=latent_dim)
        self.spatial_norm = nn.LayerNorm(latent_dim)
        self.modality_emb = nn.Embedding(num_modalities, latent_dim)
        self.subband_emb = nn.Embedding(num_subbands, latent_dim)
        nn.init.normal_(self.subband_emb.weight, mean=0.0, std=0.15)

        # Sharp anatomical parcel queries (std=0.35 so distinct queries specialize spatially!)
        self.latent_queries = nn.Parameter(
            torch.randn(1, num_latents, latent_dim, dtype=torch.float32) * 0.35
        )
        self.k_proj = nn.Linear(latent_dim, latent_dim)
        self.v_proj = nn.Linear(latent_dim, latent_dim)
        bottleneck = num_latents * latent_dim
        self.out_proj = nn.Sequential(
            nn.LayerNorm(bottleneck),
            nn.Linear(bottleneck, out_features),
            nn.GELU(),
            nn.Linear(out_features, out_features),
        )
        self.out_drop = nn.Dropout(dropout)

        # Optional lightweight (<0.2% params) unseen-subject rapid calibration deltas
        self.calib_ch_gain: nn.Parameter | None = None
        self.calib_ch_bias: nn.Parameter | None = None
        self.calib_coord_shift: nn.Parameter | None = None
        self.calib_query_delta: nn.Parameter | None = None
        self.calib_lora_a: nn.Parameter | None = None
        self.calib_lora_b: nn.Parameter | None = None

    @property
    def out_features(self) -> int:
        return self._out_features

    def enable_subject_calibration(self, n_channels: int, rank: int = 16) -> list[nn.Parameter]:
        """Freeze shared Perceiver weights and allocate identity-init subject calibration params."""
        dev = self.latent_queries.device
        for p in self.parameters():
            p.requires_grad_(False)
        self.calib_ch_gain = nn.Parameter(torch.ones((1, 1, n_channels), device=dev))
        self.calib_ch_bias = nn.Parameter(torch.zeros((1, 1, n_channels), device=dev))
        self.calib_coord_shift = nn.Parameter(torch.zeros((n_channels, 3), device=dev))
        self.calib_query_delta = nn.Parameter(
            torch.zeros((1, self.num_latents, self.latent_dim), device=dev)
        )
        self.calib_lora_a = nn.Parameter(torch.randn((n_channels, rank), device=dev) * 0.03)
        self.calib_lora_b = nn.Parameter(torch.zeros((rank, self._out_features), device=dev))
        return [
            self.calib_ch_gain,
            self.calib_ch_bias,
            self.calib_coord_shift,
            self.calib_query_delta,
            self.calib_lora_a,
            self.calib_lora_b,
        ]

    def clear_subject_calibration(self) -> None:
        """Remove subject-specific calibration deltas (restores pure 0-shot mode)."""
        self.calib_ch_gain = None
        self.calib_ch_bias = None
        self.calib_coord_shift = None
        self.calib_query_delta = None
        self.calib_lora_a = None
        self.calib_lora_b = None

    def _attend_frames(
        self,
        x_btc: torch.Tensor,
        channel_coords_nc: torch.Tensor | None,
        modality_id: int,
    ) -> torch.Tensor:
        bsz, seq_len, n_ch = x_btc.shape
        dev = x_btc.device
        dtype = x_btc.dtype
        if channel_coords_nc is None:
            lin = torch.linspace(-1.0, 1.0, n_ch, device=dev, dtype=dtype)
            coords = torch.stack([lin, torch.zeros_like(lin), torch.zeros_like(lin)], dim=-1)
            sub_ids = torch.zeros((n_ch,), dtype=torch.long, device=dev)
        elif channel_coords_nc.shape[-1] >= 4:
            coords = channel_coords_nc[:, :3].to(device=dev, dtype=dtype)
            sub_ids = (
                channel_coords_nc[:, 3]
                .to(device=dev)
                .round()
                .long()
                .clamp(0, self.num_subbands - 1)
            )
        else:
            coords = channel_coords_nc[:, :3].to(device=dev, dtype=dtype)
            sub_ids = torch.zeros((n_ch,), dtype=torch.long, device=dev)

        x_mod = x_btc
        if self.calib_ch_gain is not None and self.calib_ch_bias is not None:
            x_mod = x_mod * self.calib_ch_gain + self.calib_ch_bias
        if (
            self.training
            and self.calib_ch_gain is None
            and self.channel_drop_prob > 0.0
            and n_ch >= 16
        ):
            keep_p = 1.0 - self.channel_drop_prob
            ch_mask = (torch.rand((bsz, 1, n_ch), device=dev, dtype=dtype) < keep_p).to(dtype)
            x_mod = x_mod * (ch_mask / keep_p)

        if self.calib_coord_shift is not None:
            coords = coords + 0.08 * torch.tanh(self.calib_coord_shift)

        spatial_emb = self.spatial_norm(
            self.coord_enc(coords)
            + self.modality_emb(torch.tensor(modality_id, dtype=torch.long, device=dev))
            + self.subband_emb(sub_ids)
        )  # (N_ch, D_l)

        nh = self.n_heads
        dh = self.head_dim
        k_c = self.k_proj(spatial_emb).view(n_ch, nh, dh).permute(1, 2, 0)  # (H, D_h, N_ch)
        v_c = self.v_proj(spatial_emb).view(n_ch, nh, dh)  # (N_ch, H, D_h)

        q_base: torch.Tensor = self.latent_queries
        if self.calib_query_delta is not None:
            q_base = q_base + self.calib_query_delta
        q = q_base.view(self.num_latents, nh, dh).transpose(0, 1)  # (H, M, D_h)

        # Full-rank 3D cortical spatial kernel: A_{h,m,c} * V_{c,h,d} -> W_ker (N_ch, M * D_l)
        attn = F.softmax(torch.matmul(q, k_c) * self.scale, dim=-1)  # (H, M, N_ch)
        # Contract: ctx_{b,t,m,h,d} = sum_c x_{b,t,c} * attn_{h,m,c} * v_{c,h,d}
        w_ker = (
            attn.permute(2, 1, 0).unsqueeze(-1) * v_c.unsqueeze(1)
        ).reshape(n_ch, self.num_latents * self.latent_dim)
        # Scale by sqrt(n_ch) so output variance is invariant to electrode array density (54..512)!
        ctx = torch.matmul(x_mod, w_ker) * math.sqrt(float(n_ch) / 32.0)
        raw_out: torch.Tensor = self.out_proj(ctx)
        if self.calib_lora_a is not None and self.calib_lora_b is not None:
            h_lora = torch.matmul(x_mod, self.calib_lora_a)
            raw_out = raw_out + torch.matmul(h_lora, self.calib_lora_b)
        act_out = F.softsign(raw_out)
        out_final: torch.Tensor = self.out_drop(act_out) if self.training else act_out
        return out_final

    def forward_batch(
        self,
        x_btc: torch.Tensor,
        session_idx: torch.Tensor,
        channel_coords_nc: torch.Tensor | None = None,
        modality_id: int = 0,
    ) -> torch.Tensor:
        _ = session_idx
        return self._attend_frames(x_btc, channel_coords_nc, modality_id)

    def forward_step(
        self,
        x_bc: torch.Tensor,
        session_idx: torch.Tensor,
        channel_coords_nc: torch.Tensor | None = None,
        modality_id: int = 0,
    ) -> torch.Tensor:
        _ = session_idx
        return self._attend_frames(x_bc.unsqueeze(1), channel_coords_nc, modality_id)
