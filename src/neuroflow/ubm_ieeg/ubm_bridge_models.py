"""Meta `Universal Brain (iEEG)` -> `45D SAPPI` Spatial-Temporal Bridge & Zero-Init LoRA.

Provides pure-PyTorch adapters (zero top-level `universal_brain` import so core `.venv` unit
tests remain lightweight and 100% MIT-clean):
  1. `ZeroInitLoRALinear` & `inject_ubm_lora`: wraps top `TitanTransformer` linear projections
     (`wq, wk, wv, wo`) with zero-initialized `Rank-R` LoRA (`max_abs_diff == 0.0` at Step 0).
  2. `UBMSpatialTemporalBridge`: pools variable-channel `(B, N_ch, N_patches, D_ubm)` `0.5 s`
     intracranial tokens via multi-head functional articulatory queries and unfolds each `0.5 s`
     patch into `25` fine `20 ms` (`50 Hz`) sub-frames (`384D` teacher latents, `50 Hz` &
     `12.5 Hz` phoneme logits, `50 Hz` prosody, and bounded `45D SAPPI` tensors).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

B2T_NUM_PHONEMES: int = 41
B2T_SIL_ID: int = 40
SAPPI_DIM: int = 45


@dataclass(frozen=True, slots=True)
class UBMBridgeConfig:
    """Hyperparameters for `UBMSpatialTemporalBridge` and `ZeroInitLoRALinear`."""

    ubm_dim: int = 384
    bridge_dim: int = 384
    num_spatial_queries: int = 8
    n_heads: int = 4
    frames_per_patch_50hz: int = 25  # 0.5 s * 50 Hz = 25 frames (20 ms each)
    num_phonemes: int = B2T_NUM_PHONEMES
    lora_rank: int = 16
    lora_alpha: float = 16.0
    dropout: float = 0.15


@dataclass(frozen=True, slots=True)
class UBMBridgeOutput:
    """Outputs of `UBMSpatialTemporalBridge` aligned to `NeuroFlow-Voice v5` `50 Hz / 12.5 Hz`."""

    latent_50hz: torch.Tensor  # (B, T_50, bridge_dim=384) for distillation & dense conditioning
    phn_logits_50hz: torch.Tensor  # (B, T_50, 41)
    phn_logits_12_5hz: torch.Tensor  # (B, T_50 // 4, 41) for CTC supervision & beam decoding
    prosody_pred_50hz: torch.Tensor  # (B, T_50, 3): [delta_log_f0, norm_energy, vad_logit]


class ZeroInitLoRALinear(nn.Module):
    """Low-rank residual wrapper `base(x) + (alpha / r) * B(A(x))` with exact Step-0 identity."""

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int = 16,
        alpha: float = 16.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        for p in base_linear.parameters():
            p.requires_grad_(False)
        self.base_linear = base_linear
        self.rank = max(1, rank)
        self.scale = float(alpha) / float(self.rank)
        in_f = base_linear.in_features
        out_f = base_linear.out_features
        dev = base_linear.weight.device
        dt = base_linear.weight.dtype
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.lora_a = nn.Linear(in_f, self.rank, bias=False, device=dev, dtype=dt)
        self.lora_b = nn.Linear(self.rank, out_f, bias=False, device=dev, dtype=dt)
        nn.init.normal_(self.lora_a.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.lora_b.weight)

    @property
    def weight(self) -> torch.Tensor:
        return self.base_linear.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base_linear.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out: torch.Tensor = self.base_linear(x)
        delta: torch.Tensor = self.lora_b(self.lora_a(self.drop(x))) * self.scale
        return base_out + delta


def inject_ubm_lora(
    encoder_module: nn.Module,
    rank: int = 16,
    alpha: float = 16.0,
    top_fraction: float = 0.50,
    target_names: tuple[str, ...] = ("wq", "wk", "wv", "wo"),
) -> list[nn.Parameter]:
    """Freeze 100% of `encoder_module` and inject `ZeroInitLoRALinear` into top transformer blocks.

    Works seamlessly with `Universal Brain`'s `TitanTransformer` (`layers['0'..'L-1'].attention`)
    as well as standard PyTorch `nn.Module` hierarchies.
    """
    for p in encoder_module.parameters():
        p.requires_grad_(False)

    # Discover ordered transformer blocks if present so `top_fraction` targets upper layers
    candidate_parents: list[tuple[str, nn.Module]] = []
    for mod_name, mod in encoder_module.named_modules():
        if any(isinstance(getattr(mod, t_name, None), nn.Linear) for t_name in target_names):
            candidate_parents.append((mod_name, mod))

    if not candidate_parents:
        return []

    n_total = len(candidate_parents)
    n_keep = max(1, int(round(float(n_total) * min(max(top_fraction, 0.05), 1.0))))
    selected = candidate_parents[n_total - n_keep :]

    lora_params: list[nn.Parameter] = []
    for _, parent in selected:
        for t_name in target_names:
            child = getattr(parent, t_name, None)
            if isinstance(child, nn.Linear):
                wrapped = ZeroInitLoRALinear(child, rank=rank, alpha=alpha)
                setattr(parent, t_name, wrapped)
                lora_params.extend(list(wrapped.lora_a.parameters()))
                lora_params.extend(list(wrapped.lora_b.parameters()))
            elif isinstance(child, ZeroInitLoRALinear):
                for p_l in (*child.lora_a.parameters(), *child.lora_b.parameters()):
                    p_l.requires_grad_(True)
                    lora_params.append(p_l)
    return lora_params


class _LocalLinearTapBlock(nn.Module):
    """3-tap 1D refinement block implemented with pure `F.linear` (MPS & CUDA stride-safe)."""

    def __init__(self, dim: int, dilation: int = 1, dropout: float = 0.10) -> None:
        super().__init__()
        self.dilation = dilation
        self.norm = nn.LayerNorm(dim)
        self.w_prev = nn.Linear(dim, dim, bias=False)
        self.w_curr = nn.Linear(dim, dim)
        self.w_next = nn.Linear(dim, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x_btd: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x_btd.shape
        h = F.gelu(self.norm(x_btd))
        d = self.dilation
        out = self.w_curr(h)
        if d < seq_len:
            h_prev = torch.cat([h.new_zeros((bsz, d, dim)), h[:, : seq_len - d, :]], dim=1)
            h_next = torch.cat([h[:, d:, :], h.new_zeros((bsz, d, dim))], dim=1)
        else:
            h_prev = h.new_zeros((bsz, seq_len, dim))
            h_next = h.new_zeros((bsz, seq_len, dim))
        res: torch.Tensor = x_btd + self.drop(out + self.w_prev(h_prev) + self.w_next(h_next))
        return res


class UBMSpatialTemporalBridge(nn.Module):
    """Maps `Universal Brain` `(B, N_ch * N_patches, D_ubm)` tokens -> `50 Hz` & `12.5 Hz` SAPPI."""

    def __init__(self, cfg: UBMBridgeConfig) -> None:
        super().__init__()
        if cfg.bridge_dim % cfg.n_heads != 0:
            raise ValueError("bridge_dim must be divisible by n_heads.")
        self.cfg = cfg
        self.head_dim = cfg.bridge_dim // cfg.n_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.in_norm = nn.LayerNorm(cfg.ubm_dim)
        self.k_proj = nn.Linear(cfg.ubm_dim, cfg.bridge_dim)
        self.v_proj = nn.Linear(cfg.ubm_dim, cfg.bridge_dim)
        # Distinct articulatory cortical queries (lips, tongue tip/body, larynx, velum, VAD...)
        self.spatial_queries = nn.Parameter(
            torch.randn(1, 1, cfg.num_spatial_queries, cfg.bridge_dim) * 0.30
        )
        pooled_dim = cfg.num_spatial_queries * cfg.bridge_dim
        self.spatial_fuse = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Linear(pooled_dim, cfg.bridge_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )

        # Unfold each `0.5 s` patch into `25` fine `20 ms` (`50 Hz`) sub-frames
        self.subframe_unfold = nn.Linear(cfg.bridge_dim, cfg.frames_per_patch_50hz * cfg.bridge_dim)
        self.subframe_pos = nn.Parameter(
            torch.randn(1, 1, cfg.frames_per_patch_50hz, cfg.bridge_dim) * 0.02
        )
        self.refine_blocks = nn.ModuleList(
            [
                _LocalLinearTapBlock(cfg.bridge_dim, dilation=1, dropout=cfg.dropout),
                _LocalLinearTapBlock(cfg.bridge_dim, dilation=2, dropout=cfg.dropout),
                _LocalLinearTapBlock(cfg.bridge_dim, dilation=4, dropout=cfg.dropout),
            ]
        )
        self.out_norm = nn.LayerNorm(cfg.bridge_dim)
        self.phn_head_50hz = nn.Linear(cfg.bridge_dim, cfg.num_phonemes)
        self.phn_head_12_5hz = nn.Linear(cfg.bridge_dim, cfg.num_phonemes)
        self.prosody_head_50hz = nn.Linear(cfg.bridge_dim, 3)

    def forward(
        self,
        tokens: torch.Tensor,
        n_channels: int,
        channel_valid_mask: torch.Tensor | None = None,
        target_frames_50hz: int | None = None,
    ) -> UBMBridgeOutput:
        """Pool `(B, N_ch * N_patches, D_ubm)` or `(B, N_ch, N_patches, D_ubm)` -> `50 Hz` outputs.

        Args:
            tokens: Encoder tokens shaped `(B, N_ch * N_patches, D_ubm)` or
                `(B, N_ch, N_patches, D_ubm)`. Note: `Universal Brain` flattens `(channels, time)`
                in row-major order (`n_channels` outer, `n_patches` inner).
            n_channels: Number of contacts `N_ch` in the batch tensor.
            channel_valid_mask: Optional boolean mask `(B, N_ch)` (`True` = valid contact).
            target_frames_50hz: Optional exact `50 Hz` frame count `T_50 <= N_patches * 25`.
        """
        if tokens.ndim == 3:
            bsz, total_tok, d_in = tokens.shape
            if n_channels <= 0 or total_tok % n_channels != 0:
                raise ValueError(
                    f"total_tok={total_tok} must be divisible by n_channels={n_channels}."
                )
            n_patches = total_tok // n_channels
            tok_bcpt = tokens.view(bsz, n_channels, n_patches, d_in)
        elif tokens.ndim == 4:
            bsz, n_channels_in, n_patches, d_in = tokens.shape
            if n_channels_in != n_channels:
                raise ValueError(f"Expected n_channels={n_channels}, got {n_channels_in}.")
            tok_bcpt = tokens
        else:
            raise ValueError(f"Expected 3D or 4D tokens tensor, got shape {tuple(tokens.shape)}.")

        # Reorder to `(B, N_patches, N_ch, D_ubm)` for per-patch spatial cross-attention
        tok_bpcd = self.in_norm(tok_bcpt.permute(0, 2, 1, 3).contiguous())
        n_q = self.cfg.num_spatial_queries
        n_h = self.cfg.n_heads
        d_h = self.head_dim

        q = (
            self.spatial_queries.expand(bsz, n_patches, n_q, self.cfg.bridge_dim)
            .view(bsz, n_patches, n_q, n_h, d_h)
            .permute(0, 1, 3, 2, 4)
        )  # (B, P, H, Q, Dh)
        k = (
            self.k_proj(tok_bpcd).view(bsz, n_patches, n_channels, n_h, d_h).permute(0, 1, 3, 2, 4)
        )  # (B, P, H, C, Dh)
        v = (
            self.v_proj(tok_bpcd).view(bsz, n_patches, n_channels, n_h, d_h).permute(0, 1, 3, 2, 4)
        )  # (B, P, H, C, Dh)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, P, H, Q, C)
        if channel_valid_mask is not None:
            # Ensure at least 1 valid channel per sample to avoid all-`-inf` softmax NaNs
            safe_valid = channel_valid_mask.clone()
            empty_rows = ~safe_valid.any(dim=-1)
            if empty_rows.any():
                safe_valid[empty_rows, 0] = True
            mask_5d = safe_valid[:, None, None, None, :]
            scores = scores.masked_fill(~mask_5d, -1.0e4)

        attn = torch.softmax(scores.float(), dim=-1).to(dtype=v.dtype)
        pooled = (
            torch.matmul(attn, v)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
            .view(bsz, n_patches, n_q * self.cfg.bridge_dim)
        )
        patch_ctx = self.spatial_fuse(pooled)  # (B, P, D_bridge)

        # Unfold `(B, P, D)` -> `(B, P * 25, D)` (`50 Hz`)
        f_per_p = self.cfg.frames_per_patch_50hz
        sub = (
            self.subframe_unfold(patch_ctx).view(bsz, n_patches, f_per_p, self.cfg.bridge_dim)
            + self.subframe_pos.to(dtype=patch_ctx.dtype)
        ).view(bsz, n_patches * f_per_p, self.cfg.bridge_dim)

        for blk in self.refine_blocks:
            sub = blk(sub)
        latent_50 = self.out_norm(sub)
        if target_frames_50hz is not None and target_frames_50hz < latent_50.shape[1]:
            latent_50 = latent_50[:, :target_frames_50hz, :]

        phn_50 = self.phn_head_50hz(latent_50)
        pro_50 = self.prosody_head_50hz(latent_50)

        # Pool `50 Hz` -> `12.5 Hz` (`80 ms`, stride=4) for CTC alignment & `Mode S2` beam decoder
        t_50 = latent_50.shape[1]
        n_12 = t_50 // 4
        if n_12 > 0:
            lat_12 = latent_50[:, : n_12 * 4, :].view(bsz, n_12, 4, self.cfg.bridge_dim).mean(dim=2)
            phn_12 = self.phn_head_12_5hz(lat_12)
        else:
            phn_12 = phn_50.new_zeros((bsz, 0, self.cfg.num_phonemes))

        return UBMBridgeOutput(
            latent_50hz=latent_50,
            phn_logits_50hz=phn_50,
            phn_logits_12_5hz=phn_12,
            prosody_pred_50hz=pro_50,
        )


def logits_and_prosody_to_sappi_50hz(
    phn_logits_50hz: torch.Tensor,
    prosody_raw_50hz: torch.Tensor,
) -> torch.Tensor:
    """Convert `(B, T_50, 41)` logits + `(B, T_50, 3)` prosody into valid `(B, T_50, 45)` `SAPPI`.

    Computes causal phoneme dwell timer `tanh(dwell / 8.0)` frame-by-frame without future lookahead
    and clamps `[delta_log_f0, norm_energy, vad_prob]` to the `v5` `LibriTTS-R 100h` contract.
    """
    bsz, t_50, n_phn = phn_logits_50hz.shape
    if n_phn != B2T_NUM_PHONEMES:
        raise ValueError(f"Expected {B2T_NUM_PHONEMES} phoneme classes, got {n_phn}.")
    probs = torch.softmax(phn_logits_50hz.float(), dim=-1)
    top_ids = torch.argmax(probs, dim=-1)  # (B, T_50)

    dwell = torch.zeros((bsz, t_50, 1), dtype=torch.float32, device=phn_logits_50hz.device)
    cur_dwell = torch.zeros((bsz,), dtype=torch.float32, device=phn_logits_50hz.device)
    prev_id = torch.full((bsz,), -1, dtype=torch.long, device=phn_logits_50hz.device)
    for t in range(t_50):
        pid = top_ids[:, t]
        is_speech = (pid > 0) & (pid < B2T_SIL_ID)
        same = is_speech & (pid == prev_id)
        cur_dwell = torch.where(
            same,
            cur_dwell + 1.0,
            torch.zeros_like(cur_dwell),
        )
        dwell[:, t, 0] = torch.tanh(cur_dwell / 8.0) * is_speech.to(torch.float32)
        prev_id = pid

    f0 = torch.clamp(prosody_raw_50hz[..., 0:1].float(), -3.5, 3.5)
    en = torch.clamp(prosody_raw_50hz[..., 1:2].float(), -5.0, 5.0)
    vad = torch.sigmoid(prosody_raw_50hz[..., 2:3].float())
    out = torch.cat([probs, dwell, f0, en, vad], dim=-1)
    assert out.shape[-1] == SAPPI_DIM
    return out
