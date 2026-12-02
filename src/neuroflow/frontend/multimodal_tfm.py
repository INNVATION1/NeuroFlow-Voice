"""Brain2voice 2.0-inspired Dual-Scale Multimodal Causal Transformer Frontend.

Combines:
  1. Fast `50 Hz` (`20 ms`) causal local stem (`conv_kernel = 5`) for sub-phonemic
     motor timing and prosody.
  2. `12.5 Hz` (`80 ms`, `patch_size = 14`, `stride = 4`) strided causal `Conv1d` patch
     RoPE Transformer with Ring `KV-Cache`, `MaskedNeuralSSLHead`, and `41`-class
     `PhonemeAnchorHead` (preventing CTC blank collapse while running natively on MPS/CPU).
  3. Strict causal fusion (`0.0` future leakage) and `< 1e-5` batch-vs-step equivalence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import nn

from neuroflow.frontend.readin_adapters import NeuralReadInAdapter, SessionAffineReadIn
from neuroflow.vocoder import MIMI_NEURAL_STRIDE


@dataclass(frozen=True, slots=True)
class CausalFrontendConfig:
    """Hyperparameters for `CausalMultimodalFrontend`."""

    in_features: int = 512
    num_days: int = 6
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 5
    ffn_mult: int = 3
    conv_kernel: int = 5
    patch_size: int = 14  # 14 * 20 ms = 280 ms causal unfolded context per 80 ms patch
    window_size: int = 48  # 48 * 80 ms = 3.84 s causal Ring KV-Cache window
    num_phonemes: int = 41
    phn_emb_dim: int = 64
    cond_dim: int = 256
    input_dropout: float = 0.20
    dropout: float = 0.20


@dataclass
class CausalFrontendState:
    """Mutable streaming state for `20 ms` single-frame inference."""

    conv_hist: torch.Tensor  # (B, in_features, conv_kernel - 1)
    patch_hist: torch.Tensor  # (B, patch_size - 1, in_features)
    k_cache: list[torch.Tensor]  # n_layers tensors of (B, n_heads, L_cur, head_dim)
    v_cache: list[torch.Tensor]
    frame_step_idx: int
    patch_step_idx: int
    latest_patch_ctx: torch.Tensor  # (B, d_model + phn_emb_dim)
    latest_phn_logits: torch.Tensor  # (B, num_phonemes)
    pro_buf: list[torch.Tensor]


@dataclass(frozen=True, slots=True)
class FrontendBatchOutput:
    """Outputs of parallel batch forward pass."""

    hidden_12_5hz: torch.Tensor  # (B, T // 4, d_model)
    phn_logits_12_5hz: torch.Tensor  # (B, T // 4, num_phonemes) for CTC supervision
    phn_logits_50hz: torch.Tensor  # (B, T, num_phonemes) causal broadcast
    prosody_pred_50hz: torch.Tensor  # (B, T, 3): [log_f0, norm_energy, vad_logit]
    cond_50hz: torch.Tensor  # (B, T, cond_dim) for Space A (Vocos)
    cond_12_5hz: torch.Tensor  # (B, T // 4, cond_dim) for Space B (Mimi)


@dataclass(frozen=True, slots=True)
class FrontendStepOutput:
    """Outputs of a single `20 ms` streaming step."""

    phn_logits: torch.Tensor  # (B, num_phonemes)
    prosody_pred: torch.Tensor  # (B, 3)
    cond_50hz: torch.Tensor  # (B, cond_dim)
    cond_12_5hz: torch.Tensor | None  # (B, cond_dim) emitted every 4th step (80 ms), else None


def sample_span_mask(
    batch_size: int,
    seq_len: int,
    mask_prob: float = 0.18,
    span_len: int = 3,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Sample contiguous temporal span masks `(B, L)` boolean tensor (`True` = masked)."""
    if seq_len < span_len * 2 or mask_prob <= 0.0:
        return torch.zeros((batch_size, seq_len), dtype=torch.bool, device=device)
    n_spans = max(1, int(round((seq_len * mask_prob) / float(span_len))))
    mask = torch.zeros((batch_size, seq_len), dtype=torch.bool, device=device)
    starts = torch.randint(0, max(1, seq_len - span_len + 1), (batch_size, n_spans), device=device)
    for k in range(span_len):
        idx = torch.clamp(starts + k, max=seq_len - 1)
        mask.scatter_(1, idx, True)
    return mask


def _apply_rope(x_bhtd: torch.Tensor, cos_td: torch.Tensor, sin_td: torch.Tensor) -> torch.Tensor:
    half = x_bhtd.shape[-1] // 2
    x1 = x_bhtd[..., :half]
    x2 = x_bhtd[..., half:]
    c = cos_td.to(dtype=x_bhtd.dtype).unsqueeze(0).unsqueeze(0)
    s = sin_td.to(dtype=x_bhtd.dtype).unsqueeze(0).unsqueeze(0)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class _RoPECache(nn.Module):
    """Precomputed rotary sin/cos table with automatic dynamic extension."""

    inv_freq: torch.Tensor
    cos_table: torch.Tensor
    sin_table: torch.Tensor

    def __init__(self, head_dim: int, max_positions: int = 16384, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}.")
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        pos = torch.arange(max_positions, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("cos_table", torch.cos(freqs), persistent=False)
        self.register_buffer("sin_table", torch.sin(freqs), persistent=False)

    def slice_positions(self, start_pos: int, length: int) -> tuple[torch.Tensor, torch.Tensor]:
        end_pos = start_pos + length
        if end_pos <= self.cos_table.shape[0]:
            return self.cos_table[start_pos:end_pos], self.sin_table[start_pos:end_pos]
        pos = torch.arange(start_pos, end_pos, dtype=torch.float32, device=self.inv_freq.device)
        freqs = torch.outer(pos, self.inv_freq)
        return torch.cos(freqs), torch.sin(freqs)


class _CausalSlidingWindowBlock(nn.Module):
    """Pre-LN Transformer block with banded causal self-attention and Ring KV-Cache."""

    def __init__(self, cfg: CausalFrontendConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.window_size = cfg.window_size
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.resid_drop = nn.Dropout(cfg.dropout)

        self.norm2 = nn.LayerNorm(cfg.d_model)
        hidden_ffn = cfg.d_model * cfg.ffn_mult
        self.ffn = nn.Sequential(
            nn.Linear(cfg.d_model, hidden_ffn),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(hidden_ffn, cfg.d_model),
            nn.Dropout(cfg.dropout),
        )

    def forward_batch(
        self,
        x_btd: torch.Tensor,
        cos_td: torch.Tensor,
        sin_td: torch.Tensor,
        attn_bias_tt: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, d_mod = x_btd.shape
        h = self.norm1(x_btd)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q = _apply_rope(qkv[:, :, 0].transpose(1, 2), cos_td, sin_td)
        k = _apply_rope(qkv[:, :, 1].transpose(1, 2), cos_td, sin_td)
        v = qkv[:, :, 2].transpose(1, 2)

        ctx = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_bias_tt.to(dtype=q.dtype), dropout_p=0.0
        )
        ctx_btd = ctx.transpose(1, 2).contiguous().view(bsz, seq_len, d_mod)
        x_btd = x_btd + self.resid_drop(self.out_proj(ctx_btd))
        ffn_out: torch.Tensor = self.ffn(self.norm2(x_btd))
        return x_btd + ffn_out

    def forward_step(
        self,
        x_b1d: torch.Tensor,
        cos_1d: torch.Tensor,
        sin_1d: torch.Tensor,
        k_prev: torch.Tensor,
        v_prev: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, _, d_mod = x_b1d.shape
        h = self.norm1(x_b1d)
        qkv = self.qkv(h).view(bsz, 1, 3, self.n_heads, self.head_dim)
        q = _apply_rope(qkv[:, :, 0].transpose(1, 2), cos_1d, sin_1d)
        k_new = _apply_rope(qkv[:, :, 1].transpose(1, 2), cos_1d, sin_1d)
        v_new = qkv[:, :, 2].transpose(1, 2)

        k_cat = torch.cat([k_prev, k_new], dim=2)
        v_cat = torch.cat([v_prev, v_new], dim=2)
        if k_cat.shape[2] > self.window_size:
            k_cat = k_cat[:, :, -self.window_size :, :]
            v_cat = v_cat[:, :, -self.window_size :, :]

        scores = torch.matmul(q, k_cat.transpose(-2, -1)) * self.scale
        probs = F.softmax(scores, dim=-1)
        ctx = torch.matmul(probs, v_cat).transpose(1, 2).contiguous().view(bsz, 1, d_mod)
        out = x_b1d + self.out_proj(ctx)
        ffn_step: torch.Tensor = self.ffn(self.norm2(out))
        out = out + ffn_step
        return out, k_cat, v_cat


class CausalMultimodalFrontend(nn.Module):
    """Dual-scale (`20 ms` + `80 ms` patch) Causal Transformer with SSL, Phoneme, and Prosody."""

    def __init__(
        self,
        cfg: CausalFrontendConfig,
        read_in: NeuralReadInAdapter | None = None,
    ) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        self.cfg = cfg
        head_dim = cfg.d_model // cfg.n_heads
        stride = MIMI_NEURAL_STRIDE  # 4 frames = 80 ms

        # 1. Pluggable Spatial Read-In Adapter (SessionAffineReadIn Phase 2, Perceiver Phase 3)
        self.read_in: NeuralReadInAdapter = (
            read_in
            if read_in is not None
            else SessionAffineReadIn(
                in_features=cfg.in_features,
                num_sessions=cfg.num_days,
                input_dropout=cfg.input_dropout,
            )
        )
        if self.read_in.out_features != cfg.in_features:
            raise ValueError(
                f"read_in.out_features ({self.read_in.out_features}) != {cfg.in_features}"
            )

        # 2. Fast `50 Hz` (`20 ms`) causal local stem for sub-phonemic motor dynamics & prosody
        self.local_conv_50hz = nn.Conv1d(
            cfg.in_features, cfg.d_model // 2, kernel_size=cfg.conv_kernel, stride=1, padding=0
        )
        self.local_norm_50hz = nn.LayerNorm(cfg.d_model // 2)
        self.prosody_head = nn.Linear(cfg.d_model // 2, 3)

        # 3. `12.5 Hz` (`80 ms`) strided slice-cat + Linear patch projection (zero unfold fallback)
        self.patch_stride = stride
        self.patch_proj = nn.Sequential(
            nn.Linear(cfg.patch_size * cfg.in_features, cfg.d_model),
            nn.GELU(),
            nn.LayerNorm(cfg.d_model),
        )
        self.ssl_mask_embed = nn.Parameter(torch.zeros(1, 1, cfg.d_model))

        # 4. RoPE Causal Sliding-Window Transformer Backbone (`12.5 Hz`)
        self.rope = _RoPECache(head_dim=head_dim, max_positions=16384)
        self.blocks = nn.ModuleList([_CausalSlidingWindowBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = nn.LayerNorm(cfg.d_model)

        # 5. Parallel Output Heads
        self.ssl_predictor = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.phn_head = nn.Linear(cfg.d_model, cfg.num_phonemes)
        self.phn_embedding = nn.Linear(cfg.num_phonemes, cfg.phn_emb_dim, bias=False)
        self.zero_phn_logits = nn.Buffer(torch.zeros(1, 1, cfg.num_phonemes), persistent=False)

        # Fuse `50 Hz` local state + `50 Hz` prosody + latest completed `12.5 Hz` patch context
        fusion_50_in = (cfg.d_model // 2) + 3 + cfg.d_model + cfg.phn_emb_dim
        self.cond_50hz_proj = nn.Sequential(
            nn.Linear(fusion_50_in, cfg.cond_dim),
            nn.GELU(),
            nn.LayerNorm(cfg.cond_dim),
        )
        # Fuse `12.5 Hz` patch hidden + Soft Phoneme + pooled 4-frame prosody for Space B (Mimi)
        fusion_12_in = cfg.d_model + cfg.phn_emb_dim + 4 * 3
        self.cond_12_5hz_proj = nn.Sequential(
            nn.Linear(fusion_12_in, cfg.cond_dim),
            nn.GELU(),
            nn.LayerNorm(cfg.cond_dim),
        )

    @property
    def day_weights(self) -> nn.Parameter:
        if isinstance(self.read_in, SessionAffineReadIn):
            return self.read_in.weights
        raise AttributeError("Current read_in adapter does not expose day_weights.")

    @property
    def day_bias(self) -> nn.Parameter:
        if isinstance(self.read_in, SessionAffineReadIn):
            return self.read_in.bias
        raise AttributeError("Current read_in adapter does not expose day_bias.")

    def add_new_sessions(self, num_new: int, init_from_recent: int = 5) -> tuple[int, int]:
        """Expand `SessionAffineReadIn` for unseen future calibration sessions."""
        if not isinstance(self.read_in, SessionAffineReadIn):
            raise TypeError("add_new_sessions requires SessionAffineReadIn.")
        return self.read_in.add_new_sessions(num_new=num_new, init_from_recent=init_from_recent)

    def freeze_for_rapid_calibration(self) -> list[nn.Parameter]:
        """Freeze 100% of causal Transformer & heads; keep ONLY `read_in` trainable."""
        for p in self.parameters():
            p.requires_grad_(False)
        trainable: list[nn.Parameter] = []
        for p in self.read_in.parameters():
            p.requires_grad_(True)
            trainable.append(p)
        return trainable

    def unfreeze_all(self) -> None:
        """Restore gradient computation across all frontend parameters."""
        for p in self.parameters():
            p.requires_grad_(True)

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        old_w = f"{prefix}day_weights"
        old_b = f"{prefix}day_bias"
        if old_w in state_dict and isinstance(self.read_in, SessionAffineReadIn):
            state_dict[f"{prefix}read_in.weights"] = state_dict.pop(old_w)
        if old_b in state_dict and isinstance(self.read_in, SessionAffineReadIn):
            state_dict[f"{prefix}read_in.bias"] = state_dict.pop(old_b)
        cast(Any, super())._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def init_state(
        self,
        batch_size: int = 1,
        device: torch.device | str | None = None,
    ) -> CausalFrontendState:
        dev = torch.device(device) if device is not None else next(self.parameters()).device
        head_dim = self.cfg.d_model // self.cfg.n_heads
        conv_hist = torch.zeros(
            (batch_size, self.cfg.in_features, max(0, self.cfg.conv_kernel - 1)),
            dtype=torch.float32,
            device=dev,
        )
        patch_hist = torch.zeros(
            (batch_size, max(0, self.cfg.patch_size - 1), self.cfg.in_features),
            dtype=torch.float32,
            device=dev,
        )
        k_cache = [
            torch.zeros(
                (batch_size, self.cfg.n_heads, 0, head_dim), dtype=torch.float32, device=dev
            )
            for _ in range(self.cfg.n_layers)
        ]
        v_cache = [
            torch.zeros(
                (batch_size, self.cfg.n_heads, 0, head_dim), dtype=torch.float32, device=dev
            )
            for _ in range(self.cfg.n_layers)
        ]
        latest_ctx = torch.zeros(
            (batch_size, self.cfg.d_model + self.cfg.phn_emb_dim), dtype=torch.float32, device=dev
        )
        latest_phn = torch.zeros(
            (batch_size, self.cfg.num_phonemes), dtype=torch.float32, device=dev
        )
        return CausalFrontendState(
            conv_hist=conv_hist,
            patch_hist=patch_hist,
            k_cache=k_cache,
            v_cache=v_cache,
            frame_step_idx=0,
            patch_step_idx=0,
            latest_patch_ctx=latest_ctx,
            latest_phn_logits=latest_phn,
            pro_buf=[],
        )

    def _build_sliding_causal_bias(self, seq_len: int, device: torch.device) -> torch.Tensor:
        idx = torch.arange(seq_len, device=device)
        lag = idx.unsqueeze(1) - idx.unsqueeze(0)
        valid = (lag >= 0) & (lag < self.cfg.window_size)
        bias = torch.zeros((1, 1, seq_len, seq_len), dtype=torch.float32, device=device)
        return bias.masked_fill(~valid.unsqueeze(0).unsqueeze(0), float("-inf"))

    def _adapt_day(
        self,
        x_btc: torch.Tensor,
        day_idx: torch.Tensor,
        channel_coords_nc: torch.Tensor | None = None,
        modality_id: int = 0,
    ) -> torch.Tensor:
        return self.read_in.forward_batch(
            x_btc, day_idx, channel_coords_nc=channel_coords_nc, modality_id=modality_id
        )

    def _extract_patches_12_5hz(self, x_adap_btc: torch.Tensor) -> torch.Tensor:
        bsz, t_50, _ = x_adap_btc.shape
        stride = self.patch_stride
        t_aligned = (t_50 // stride) * stride
        if t_aligned == 0:
            return torch.zeros(
                (bsz, 0, self.cfg.d_model),
                dtype=x_adap_btc.dtype,
                device=x_adap_btc.device,
            )
        n_patches = t_aligned // stride
        trimmed = x_adap_btc[:, :t_aligned, :]
        pad_left = self.cfg.patch_size - stride
        padded = F.pad(trimmed, (0, 0, pad_left, 0)) if pad_left > 0 else trimmed
        # Concatenate `patch_size` non-overlapping stride-4 views -> (B, N_p, patch_size * C)
        # Equivalent to `unfold`, but uses pure `slice_backward` on MPS without CPU fallback!
        flat = torch.cat(
            [padded[:, k : k + stride * n_patches : stride, :] for k in range(self.cfg.patch_size)],
            dim=-1,
        )
        out: torch.Tensor = self.patch_proj(flat)
        return out

    def _run_transformer(self, patch_emb_bnd: torch.Tensor) -> torch.Tensor:
        n_patches = patch_emb_bnd.shape[1]
        if n_patches == 0:
            return patch_emb_bnd
        cos_td, sin_td = self.rope.slice_positions(0, n_patches)
        attn_bias = self._build_sliding_causal_bias(n_patches, patch_emb_bnd.device)
        h = patch_emb_bnd
        for blk_mod in self.blocks:
            blk = cast(_CausalSlidingWindowBlock, blk_mod)
            h = blk.forward_batch(h, cos_td, sin_td, attn_bias)
        normed: torch.Tensor = self.final_norm(h)
        return normed

    @staticmethod
    def _prosody_activation(pro_raw: torch.Tensor) -> torch.Tensor:
        return torch.cat([pro_raw[..., :2], torch.sigmoid(pro_raw[..., 2:3])], dim=-1)

    def forward_batch(
        self,
        x_btc: torch.Tensor,
        day_idx: torch.Tensor,
        channel_coords_nc: torch.Tensor | None = None,
        modality_id: int = 0,
        return_dense_cond: bool = True,
    ) -> FrontendBatchOutput:
        """Parallel causal forward over `(B, T, C_raw)` where `T` is a multiple of 4."""
        bsz, t_50, _ = x_btc.shape
        x_adap = self._adapt_day(
            x_btc, day_idx, channel_coords_nc=channel_coords_nc, modality_id=modality_id
        )

        # 1. Fast `50 Hz` causal local branch (MPS-safe pure `F.linear` over causal taps)
        k_loc = self.cfg.conv_kernel
        w_loc = self.local_conv_50hz.weight
        loc_lin = F.linear(x_adap, w_loc[:, :, k_loc - 1], self.local_conv_50hz.bias)
        for tap_i in range(k_loc - 1):
            sh = k_loc - 1 - tap_i
            if sh < t_50:
                x_sh = torch.cat(
                    [x_adap.new_zeros((bsz, sh, self.cfg.in_features)), x_adap[:, : t_50 - sh, :]],
                    dim=1,
                )
            else:
                x_sh = x_adap.new_zeros((bsz, t_50, self.cfg.in_features))
            loc_lin = loc_lin + F.linear(x_sh, w_loc[:, :, tap_i], None)
        loc_50 = self.local_norm_50hz(F.gelu(loc_lin))
        pro_raw_50 = self.prosody_head(loc_50)

        # 2. `12.5 Hz` (`80 ms`) causal patch Transformer branch
        p_emb = self._extract_patches_12_5hz(x_adap)
        h_12 = self._run_transformer(p_emb)  # (B, N_p, d_model)
        phn_12 = self.phn_head(h_12)  # (B, N_p, 41)

        if not return_dense_cond:
            empty_c = torch.zeros(
                (bsz, 0, self.cfg.cond_dim), dtype=x_btc.dtype, device=x_btc.device
            )
            empty_p = torch.zeros(
                (bsz, 0, self.cfg.num_phonemes), dtype=x_btc.dtype, device=x_btc.device
            )
            return FrontendBatchOutput(
                hidden_12_5hz=h_12,
                phn_logits_12_5hz=phn_12,
                phn_logits_50hz=empty_p,
                prosody_pred_50hz=pro_raw_50,
                cond_50hz=empty_c,
                cond_12_5hz=empty_c,
            )

        pro_act_50 = self._prosody_activation(pro_raw_50)
        soft_phn_12 = self.phn_embedding(F.softmax(phn_12, dim=-1))
        patch_ctx_12 = torch.cat([h_12, soft_phn_12], dim=-1)  # (B, N_p, d_model + phn_emb_dim)

        # 3. Strictly causal broadcast of completed patches to `50 Hz`:
        #    Patch `m` ends at `50 Hz` frame `4*m + 3`, so frame `t` sees `m = (t + 1) // 4 - 1`.
        n_p = h_12.shape[1]
        zero_ctx = torch.zeros(
            (bsz, 1, patch_ctx_12.shape[-1]), dtype=x_btc.dtype, device=x_btc.device
        )
        padded_ctx = torch.cat([zero_ctx, patch_ctx_12], dim=1)  # index 0 = zero, 1..n_p = patches
        t_idx = torch.arange(t_50, device=x_btc.device)
        ctx_lookup = torch.clamp((t_idx + 1) // self.patch_stride, min=0, max=n_p)
        ctx_at_50 = padded_ctx[:, ctx_lookup, :]  # (B, T_50, d_model + phn_emb_dim)

        zero_phn = torch.zeros(
            (bsz, 1, self.cfg.num_phonemes), dtype=x_btc.dtype, device=x_btc.device
        )
        padded_phn = torch.cat([zero_phn, phn_12], dim=1)
        phn_50 = padded_phn[:, ctx_lookup, :]

        cond_50 = self.cond_50hz_proj(torch.cat([loc_50, pro_act_50, ctx_at_50], dim=-1))

        if n_p > 0:
            pro_grouped = pro_act_50[:, : n_p * self.patch_stride, :].reshape(
                bsz, n_p, self.patch_stride * 3
            )
            cond_12 = self.cond_12_5hz_proj(torch.cat([patch_ctx_12, pro_grouped], dim=-1))
        else:
            cond_12 = torch.zeros(
                (bsz, 0, self.cfg.cond_dim), dtype=x_btc.dtype, device=x_btc.device
            )

        return FrontendBatchOutput(
            hidden_12_5hz=h_12,
            phn_logits_12_5hz=phn_12,
            phn_logits_50hz=phn_50,
            prosody_pred_50hz=pro_raw_50,
            cond_50hz=cond_50,
            cond_12_5hz=cond_12,
        )

    def compute_masked_ssl_loss(
        self,
        x_btc: torch.Tensor,
        day_idx: torch.Tensor,
        target_hidden_12_5hz: torch.Tensor,
        mask_bn: torch.Tensor,
        channel_coords_nc: torch.Tensor | None = None,
        modality_id: int = 0,
    ) -> torch.Tensor:
        """Masked Neural Span SSL loss on `12.5 Hz` patch embeddings."""
        if not torch.any(mask_bn):
            return torch.zeros((), dtype=x_btc.dtype, device=x_btc.device)
        was_training = self.read_in.training
        self.read_in.eval()
        with torch.no_grad():
            x_clean = self.read_in.forward_batch(
                x_btc, day_idx, channel_coords_nc=channel_coords_nc, modality_id=modality_id
            )
        if was_training:
            self.read_in.train()
        p_emb = self._extract_patches_12_5hz(x_clean)
        p_masked = torch.where(mask_bn.unsqueeze(-1), self.ssl_mask_embed.expand_as(p_emb), p_emb)
        h_masked = self._run_transformer(p_masked)
        pred = F.layer_norm(self.ssl_predictor(h_masked[mask_bn]), (self.cfg.d_model,))
        tgt = F.layer_norm(target_hidden_12_5hz.detach()[mask_bn], (self.cfg.d_model,))
        return F.smooth_l1_loss(pred, tgt)

    @torch.inference_mode()
    def step(
        self,
        x_bc: torch.Tensor,
        day_idx: torch.Tensor,
        state: CausalFrontendState,
        pro_4buf: list[torch.Tensor] | None = None,
        channel_coords_nc: torch.Tensor | None = None,
        modality_id: int = 0,
    ) -> FrontendStepOutput:
        """Process one incoming `20 ms` frame `(B, C_raw)` using Ring `KV-Cache`."""
        x_adap_b1c = self.read_in.forward_step(
            x_bc, day_idx, channel_coords_nc=channel_coords_nc, modality_id=modality_id
        )  # (B, 1, C)

        # 1. Update `50 Hz` local conv stem
        x_t_bc1 = x_adap_b1c.transpose(1, 2)
        if self.cfg.conv_kernel > 1:
            conv_in = torch.cat([state.conv_hist, x_t_bc1], dim=2)
            state.conv_hist = conv_in[:, :, 1:].contiguous()
        else:
            conv_in = x_t_bc1
        loc_1 = self.local_norm_50hz(
            F.gelu(self.local_conv_50hz(conv_in)).transpose(1, 2)
        )  # (B, 1, D/2)
        pro_raw = self.prosody_head(loc_1)  # (B, 1, 3)
        pro_act = self._prosody_activation(pro_raw)  # (B, 1, 3)

        # 2. Update `patch_size` rolling history & check if 4th frame completes an `80 ms` patch
        full_patch = torch.cat([state.patch_hist, x_adap_b1c], dim=1)  # (B, patch_size, C)
        if self.cfg.patch_size > 1:
            state.patch_hist = full_patch[:, 1:, :].contiguous()

        state.pro_buf.append(pro_act[:, 0, :])
        cond_12_out: torch.Tensor | None = None

        if (state.frame_step_idx + 1) % self.patch_stride == 0:
            bsz = x_bc.shape[0]
            flat_p = full_patch.reshape(bsz, 1, self.cfg.patch_size * self.cfg.in_features)
            h_p = self.patch_proj(flat_p)
            cos_1d, sin_1d = self.rope.slice_positions(state.patch_step_idx, 1)
            for idx, blk_mod in enumerate(self.blocks):
                blk = cast(_CausalSlidingWindowBlock, blk_mod)
                h_p, k_new, v_new = blk.forward_step(
                    h_p, cos_1d, sin_1d, state.k_cache[idx], state.v_cache[idx]
                )
                state.k_cache[idx] = k_new
                state.v_cache[idx] = v_new
            state.patch_step_idx += 1

            h_p = self.final_norm(h_p)
            phn_1 = self.phn_head(h_p)
            soft_e = self.phn_embedding(F.softmax(phn_1, dim=-1))
            p_ctx = torch.cat([h_p, soft_e], dim=-1)[:, 0, :]
            state.latest_patch_ctx = p_ctx
            state.latest_phn_logits = phn_1[:, 0, :]

            pro_4 = torch.cat(state.pro_buf, dim=-1)
            state.pro_buf.clear()
            cond_12_out = self.cond_12_5hz_proj(torch.cat([p_ctx, pro_4], dim=-1))

        state.frame_step_idx += 1
        cond_50 = self.cond_50hz_proj(
            torch.cat([loc_1[:, 0, :], pro_act[:, 0, :], state.latest_patch_ctx], dim=-1)
        )
        _ = pro_4buf
        return FrontendStepOutput(
            phn_logits=state.latest_phn_logits,
            prosody_pred=pro_raw[:, 0, :],
            cond_50hz=cond_50,
            cond_12_5hz=cond_12_out,
        )
