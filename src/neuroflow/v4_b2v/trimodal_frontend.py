"""Scaled Brain2Voice 2.0 Tri-Modal Causal Transformer Frontend (`100 Hz -> 50 Hz -> 12.5 Hz`).

Simultaneously supervises and fuses all four *Brain2voice 2.0* (Wairagkar et al., 2026) targets
under strict `0.0` future lookahead:
  1. **Continuous Acoustic Trajectory**: `100 Hz` (`10 ms`) & `50 Hz` (`20 ms`) `20D` LPCNet
     Bark-cepstral + pitch features (upweighting consonant formant bands `4:10` by `+1.5x`) +
     `50 Hz` `3D` speaker-independent prosody.
  2. **Tokenized Discrete Acoustic RVQ**: `50 Hz` `K x V` (`4 x 256`) residual vector quantized
     acoustic codebooks with differentiable soft codebook expectation feedback.
  3. **Linguistic Phoneme Sequence & Timing**: `12.5 Hz` (`80 ms`) `CTCLoss` + `50 Hz` (`20 ms`)
     frame-aligned phoneme Cross-Entropy (eliminating `80 ms` patch staircase lag in `Mode S1`).
  4. **Self-Supervised Neural Span Reconstruction**: Longitudinal `Masked Neural Span SSL` on
     `12.5 Hz` RoPE Ring `KV-Cache` Transformer representations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as F
from torch import nn

from neuroflow.flow.causal_flow import _causal_conv1d_btd
from neuroflow.frontend.multimodal_tfm import _apply_rope, _RoPECache, sample_span_mask
from neuroflow.frontend.readin_adapters import NeuralReadInAdapter, SessionAffineReadIn
from neuroflow.sappi import B2T_SIL_ID, STOP_B2T_IDS
from neuroflow.v4_b2v.rvq_tokenizer import DifferentiableRVQEmbedding, LPCNetRVQTokenizer
from neuroflow.vocoder import MIMI_NEURAL_STRIDE


@dataclass(frozen=True, slots=True)
class TriModalFrontendConfig:
    """Hyperparameters for the 8-layer `TriModalB2VFrontend` (`100 Hz / 50 Hz / 12.5 Hz`)."""

    in_features: int = 512
    num_sessions: int = 22
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 8
    ffn_mult: int = 3
    local_conv_kernel: int = 5
    patch_size: int = 14  # 14 * 20 ms = 280 ms causal patch receptive field
    window_size: int = 64  # 64 * 80 ms = 5.12 s causal Ring KV-Cache window
    num_phonemes: int = 41
    phn_emb_dim: int = 64
    lpc_dim: int = 20
    num_rvq_codebooks: int = 4
    rvq_vocab_size: int = 256
    rvq_emb_dim: int = 64
    cond_dim: int = 384
    input_dropout: float = 0.15
    dropout: float = 0.15


@dataclass
class TriModalStreamingState:
    """Mutable state for exact `20 ms` (`2 x 10 ms` bin pair) single-step streaming."""

    conv1_hist: torch.Tensor  # (B, in_features, local_conv_kernel - 1)
    conv2_hist: torch.Tensor  # (B, d_model // 2, 4) for kernel=3, dilation=2
    patch_hist: torch.Tensor  # (B, patch_size - 1, in_features)
    k_cache: list[torch.Tensor]  # n_layers of (B, n_heads, L_cur <= window_size, head_dim)
    v_cache: list[torch.Tensor]
    frame_50_idx: int
    patch_12_idx: int
    latest_patch_ctx: torch.Tensor  # (B, d_model + phn_emb_dim)
    latest_phn_12_logits: torch.Tensor  # (B, num_phonemes)
    pending_10ms_bin: torch.Tensor | None  # (B, in_features) when fed one `10 ms` bin at a time


@dataclass(frozen=True, slots=True)
class TriModalBatchOutput:
    """Parallel batch outputs across `100 Hz`, `50 Hz`, and `12.5 Hz` clocks."""

    hidden_12_5hz: torch.Tensor  # (B, N_p, d_model)
    phn_logits_12_5hz: torch.Tensor  # (B, N_p, 41)
    phn_logits_50hz: torch.Tensor  # (B, T_50, 41) refined 20 ms phoneme logits
    rvq_logits_50hz: torch.Tensor  # (B, T_50, K, V) discrete acoustic codebook logits
    lpc20_pred_100hz: torch.Tensor  # (B, T_100, 20) 10 ms LPCNet predictions
    lpc20_pred_50hz: torch.Tensor  # (B, T_50, 20) 20 ms pooled + RVQ-anchored LPCNet
    prosody_raw_50hz: torch.Tensor  # (B, T_50, 3) [delta_f0, norm_energy, vad_logit]
    cond_dense_50hz: torch.Tensor  # (B, T_50, cond_dim) rich conditioning for MeanFlow


@dataclass(frozen=True, slots=True)
class TriModalStepOutput:
    """Outputs emitted every `20 ms` (`2 x 10 ms` bins) during live streaming."""

    phn_logits_50hz: torch.Tensor  # (B, 41)
    phn_logits_12_5hz: torch.Tensor | None  # (B, 41) emitted every 4th 20ms step (`80 ms`)
    rvq_logits_50hz: torch.Tensor  # (B, K, V)
    lpc20_pred_pair_100hz: torch.Tensor  # (B, 2, 20) two 10ms frames
    lpc20_pred_50hz: torch.Tensor  # (B, 20)
    prosody_raw_50hz: torch.Tensor  # (B, 3)
    cond_dense_50hz: torch.Tensor  # (B, cond_dim)


class _B2VCausalTransformerBlock(nn.Module):
    """Pre-LN RoPE sliding-window causal Transformer block (`FP32`-safe mask + Ring KV-Cache)."""

    def __init__(self, cfg: TriModalFrontendConfig) -> None:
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
        ffn_dim = cfg.d_model * cfg.ffn_mult
        self.ffn = nn.Sequential(
            nn.Linear(cfg.d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(ffn_dim, cfg.d_model),
            nn.Dropout(cfg.dropout),
        )

    def forward_batch(
        self,
        x_btd: torch.Tensor,
        cos_td: torch.Tensor,
        sin_td: torch.Tensor,
        attn_bias_f32: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, d_mod = x_btd.shape
        h = self.norm1(x_btd)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q = _apply_rope(qkv[:, :, 0].transpose(1, 2), cos_td, sin_td)
        k = _apply_rope(qkv[:, :, 1].transpose(1, 2), cos_td, sin_td)
        v = qkv[:, :, 2].transpose(1, 2)

        # Keep attention mask safe under `fp16/bf16` autocast (`-1e4` never overflows `fp16`!)
        mask_cast = attn_bias_f32.clamp(min=-1.0e4).to(dtype=q.dtype)
        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=mask_cast, dropout_p=0.0)
        ctx_btd = ctx.transpose(1, 2).contiguous().view(bsz, seq_len, d_mod)
        x_btd = x_btd + self.resid_drop(self.out_proj(ctx_btd))
        out: torch.Tensor = x_btd + self.ffn(self.norm2(x_btd))
        return out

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
        out = out + self.ffn(self.norm2(out))
        return out, k_cat, v_cat


class TriModalB2VFrontend(nn.Module):
    """Full `Brain2Voice 2.0` Tri-Modal Causal Encoder supporting `100 Hz` & `50 Hz` inputs."""

    phn_ce_weights: torch.Tensor

    def __init__(
        self,
        cfg: TriModalFrontendConfig,
        read_in: NeuralReadInAdapter | None = None,
    ) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        self.cfg = cfg
        self.patch_stride = MIMI_NEURAL_STRIDE  # 4 frames @ 50 Hz = 8 bins @ 100 Hz = 80 ms
        d_loc = cfg.d_model // 2
        head_dim = cfg.d_model // cfg.n_heads

        # 1. Session/Day Read-In Adapter
        self.read_in: NeuralReadInAdapter = (
            read_in
            if read_in is not None
            else SessionAffineReadIn(
                in_features=cfg.in_features,
                num_sessions=cfg.num_sessions,
                input_dropout=cfg.input_dropout,
            )
        )

        # 2. `100 Hz -> 50 Hz` Sub-Frame Gate (`2 x 10 ms` -> `1 x 20 ms`, zero-init residual)
        self.subframe_in = nn.Linear(2 * cfg.in_features, d_loc)
        self.subframe_gate_out = nn.Linear(d_loc, cfg.in_features)
        nn.init.zeros_(self.subframe_gate_out.weight)
        nn.init.zeros_(self.subframe_gate_out.bias)

        # 3. `50 Hz` (`20 ms`) 2-Layer Causal Local Motor Stem (MPS-safe Conv1d weights)
        self.local_conv1 = nn.Conv1d(
            cfg.in_features, d_loc, kernel_size=cfg.local_conv_kernel, dilation=1, padding=0
        )
        self.local_norm1 = nn.LayerNorm(d_loc)
        self.local_conv2 = nn.Conv1d(d_loc, d_loc, kernel_size=3, dilation=2, padding=0)
        self.local_norm2 = nn.LayerNorm(d_loc)

        # `100 Hz` (`10 ms` pair) LPCNet head & `50 Hz` Prosody head
        self.pair_proj = nn.Linear(2 * cfg.in_features, d_loc)
        self.lpc_pair_head = nn.Sequential(
            nn.Linear(2 * d_loc, d_loc),
            nn.GELU(),
            nn.Linear(d_loc, 2 * cfg.lpc_dim),
        )
        self.prosody_head = nn.Linear(d_loc, 3)

        # 4. `12.5 Hz` (`80 ms`) Patch Projection + 8-Layer RoPE Causal Transformer
        self.patch_proj = nn.Sequential(
            nn.Linear(cfg.patch_size * cfg.in_features, cfg.d_model),
            nn.GELU(),
            nn.LayerNorm(cfg.d_model),
        )
        self.ssl_mask_embed = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        self.rope = _RoPECache(head_dim=head_dim, max_positions=16384)
        self.blocks = nn.ModuleList([_B2VCausalTransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = nn.LayerNorm(cfg.d_model)

        # 5. Linguistic, Discrete RVQ, Collapse-Free Raw-Patch SSL & Dense Fusion Heads
        ssl_recon_dim = self.patch_stride * cfg.in_features
        self.ssl_predictor = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, ssl_recon_dim),
        )
        self.phn_head_12_5hz = nn.Linear(cfg.d_model, cfg.num_phonemes)
        self.phn_emb_12 = nn.Linear(cfg.num_phonemes, cfg.phn_emb_dim, bias=False)
        self.phn_emb_50 = nn.Linear(cfg.num_phonemes, cfg.phn_emb_dim, bias=False)

        fusion_in_dim = d_loc + 3 + cfg.lpc_dim + cfg.d_model + cfg.phn_emb_dim
        self.fusion_50hz = nn.Sequential(
            nn.Linear(fusion_in_dim, d_loc),
            nn.GELU(),
            nn.LayerNorm(d_loc),
        )
        # Zero-init `50 Hz` phoneme refinement residual so initial logits match `12.5 Hz` CTC head
        self.phn_refine_50hz = nn.Linear(d_loc, cfg.num_phonemes)
        nn.init.zeros_(self.phn_refine_50hz.weight)
        nn.init.zeros_(self.phn_refine_50hz.bias)

        self.rvq_head_50hz = nn.Linear(d_loc, cfg.num_rvq_codebooks * cfg.rvq_vocab_size)
        self.rvq_embedder = DifferentiableRVQEmbedding(
            num_codebooks=cfg.num_rvq_codebooks,
            codebook_size=cfg.rvq_vocab_size,
            feat_dim=cfg.lpc_dim,
            out_dim=cfg.rvq_emb_dim,
        )
        self.rvq_lpc_blend = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

        cond_in_total = d_loc + cfg.rvq_emb_dim + cfg.lpc_dim + cfg.phn_emb_dim
        self.cond_out_proj = nn.Sequential(
            nn.Linear(cond_in_total, cfg.cond_dim),
            nn.GELU(),
            nn.LayerNorm(cfg.cond_dim),
        )

        # Upweight stop consonants (`1.6x`) & non-SIL phonemes (`1.25x`) vs SIL (`0.55x`) in 50Hz CE
        ce_w = torch.full((cfg.num_phonemes,), 1.25, dtype=torch.float32)
        ce_w[0] = 0.50
        ce_w[B2T_SIL_ID] = 0.55
        for sid in STOP_B2T_IDS:
            if sid < cfg.num_phonemes:
                ce_w[sid] = 1.65
        self.register_buffer("phn_ce_weights", ce_w, persistent=False)

    def bind_rvq_tokenizer(self, tokenizer: LPCNetRVQTokenizer) -> None:
        self.rvq_embedder.bind_tokenizer(tokenizer)

    def freeze_for_rapid_calibration(self) -> list[nn.Parameter]:
        """Freeze 100% of Transformer & multi-modal heads; keep only `read_in` trainable."""
        for p in self.parameters():
            p.requires_grad_(False)
        trainable: list[nn.Parameter] = []
        for p in self.read_in.parameters():
            p.requires_grad_(True)
            trainable.append(p)
        return trainable

    def init_state(
        self,
        batch_size: int = 1,
        device: torch.device | str | None = None,
    ) -> TriModalStreamingState:
        dev = torch.device(device) if device is not None else next(self.parameters()).device
        d_loc = self.cfg.d_model // 2
        head_dim = self.cfg.d_model // self.cfg.n_heads
        return TriModalStreamingState(
            conv1_hist=torch.zeros(
                (batch_size, self.cfg.in_features, max(0, self.cfg.local_conv_kernel - 1)),
                dtype=torch.float32,
                device=dev,
            ),
            conv2_hist=torch.zeros((batch_size, d_loc, 4), dtype=torch.float32, device=dev),
            patch_hist=torch.zeros(
                (batch_size, max(0, self.cfg.patch_size - 1), self.cfg.in_features),
                dtype=torch.float32,
                device=dev,
            ),
            k_cache=[
                torch.zeros(
                    (batch_size, self.cfg.n_heads, 0, head_dim), dtype=torch.float32, device=dev
                )
                for _ in range(self.cfg.n_layers)
            ],
            v_cache=[
                torch.zeros(
                    (batch_size, self.cfg.n_heads, 0, head_dim), dtype=torch.float32, device=dev
                )
                for _ in range(self.cfg.n_layers)
            ],
            frame_50_idx=0,
            patch_12_idx=0,
            latest_patch_ctx=torch.zeros(
                (batch_size, self.cfg.d_model + self.cfg.phn_emb_dim),
                dtype=torch.float32,
                device=dev,
            ),
            latest_phn_12_logits=torch.zeros(
                (batch_size, self.cfg.num_phonemes), dtype=torch.float32, device=dev
            ),
            pending_10ms_bin=None,
        )

    def _build_sliding_causal_bias(self, seq_len: int, device: torch.device) -> torch.Tensor:
        idx = torch.arange(seq_len, device=device)
        lag = idx.unsqueeze(1) - idx.unsqueeze(0)
        valid = (lag >= 0) & (lag < self.cfg.window_size)
        bias = torch.zeros((1, 1, seq_len, seq_len), dtype=torch.float32, device=device)
        return bias.masked_fill(~valid.unsqueeze(0).unsqueeze(0), -1.0e4)

    def _extract_patches_12_5hz(self, x_50_btc: torch.Tensor) -> torch.Tensor:
        bsz, t_50, _ = x_50_btc.shape
        stride = self.patch_stride
        t_al = (t_50 // stride) * stride
        if t_al == 0:
            return torch.zeros(
                (bsz, 0, self.cfg.d_model), dtype=x_50_btc.dtype, device=x_50_btc.device
            )
        n_p = t_al // stride
        trimmed = x_50_btc[:, :t_al, :]
        pad_l = self.cfg.patch_size - stride
        padded = F.pad(trimmed, (0, 0, pad_l, 0)) if pad_l > 0 else trimmed
        flat = torch.cat(
            [padded[:, k : k + stride * n_p : stride, :] for k in range(self.cfg.patch_size)],
            dim=-1,
        )
        out: torch.Tensor = self.patch_proj(flat)
        return out

    def _run_transformer(self, patch_emb_bnd: torch.Tensor) -> torch.Tensor:
        n_p = patch_emb_bnd.shape[1]
        if n_p == 0:
            return patch_emb_bnd
        cos_td, sin_td = self.rope.slice_positions(0, n_p)
        bias = self._build_sliding_causal_bias(n_p, patch_emb_bnd.device)
        h = patch_emb_bnd
        for blk_mod in self.blocks:
            blk = cast(_B2VCausalTransformerBlock, blk_mod)
            h = blk.forward_batch(h, cos_td, sin_td, bias)
        out: torch.Tensor = self.final_norm(h)
        return out

    @staticmethod
    def _prosody_act(pro_raw: torch.Tensor) -> torch.Tensor:
        return torch.cat([pro_raw[..., :2], torch.sigmoid(pro_raw[..., 2:3])], dim=-1)

    def forward_batch_100hz(
        self,
        x_100_btc: torch.Tensor,
        session_idx: torch.Tensor,
    ) -> TriModalBatchOutput:
        """Parallel strictly causal forward over `100 Hz` (`10 ms`) neural sequence `(B, T_100, C)`.

        Requires `T_100` to be an even multiple of `8` (`80 ms` patch alignment).
        """
        bsz, t_100, c_dim = x_100_btc.shape
        if t_100 % 2 != 0:
            raise ValueError(f"T_100 must be even (`2 x T_50`), got {t_100}.")
        t_50 = t_100 // 2

        x_adap_100 = self.read_in.forward_batch(x_100_btc, session_idx)
        x_pairs = x_adap_100.view(bsz, t_50, 2, c_dim)
        x_pair_flat = x_adap_100.reshape(bsz, t_50, 2 * c_dim)

        x_pool_50 = 0.5 * (x_pairs[:, :, 0, :] + x_pairs[:, :, 1, :]) + self.subframe_gate_out(
            F.gelu(self.subframe_in(x_pair_flat))
        )

        # 1. `50 Hz` 2-layer causal local motor stem (MPS-safe pure `F.linear`)
        loc1 = self.local_norm1(F.gelu(_causal_conv1d_btd(x_pool_50, self.local_conv1)))
        loc_50 = self.local_norm2(loc1 + F.gelu(_causal_conv1d_btd(loc1, self.local_conv2)))

        pair_h = F.gelu(self.pair_proj(x_pair_flat))
        lpc_pair = self.lpc_pair_head(torch.cat([loc_50, pair_h], dim=-1)).view(
            bsz, t_50, 2, self.cfg.lpc_dim
        )
        lpc_100 = lpc_pair.reshape(bsz, t_100, self.cfg.lpc_dim)
        lpc_50_base = 0.5 * (lpc_pair[:, :, 0, :] + lpc_pair[:, :, 1, :])
        pro_raw_50 = self.prosody_head(loc_50)
        pro_act_50 = self._prosody_act(pro_raw_50)

        # 2. `12.5 Hz` (`80 ms`) RoPE Causal Transformer
        p_emb = self._extract_patches_12_5hz(x_pool_50)
        h_12 = self._run_transformer(p_emb)
        phn_12 = self.phn_head_12_5hz(h_12)
        soft_phn_12 = self.phn_emb_12(F.softmax(phn_12, dim=-1))
        patch_ctx_12 = torch.cat([h_12, soft_phn_12], dim=-1)

        # 3. Strictly causal broadcast of completed `80 ms` patches -> `50 Hz` (`m = (t+1)//4 - 1`)
        n_p = h_12.shape[1]
        zero_ctx = torch.zeros(
            (bsz, 1, patch_ctx_12.shape[-1]), dtype=x_100_btc.dtype, device=x_100_btc.device
        )
        padded_ctx = torch.cat([zero_ctx, patch_ctx_12], dim=1)
        t_idx = torch.arange(t_50, device=x_100_btc.device)
        ctx_lookup = torch.clamp((t_idx + 1) // self.patch_stride, min=0, max=n_p)
        ctx_at_50 = padded_ctx[:, ctx_lookup, :]

        zero_phn = torch.zeros(
            (bsz, 1, self.cfg.num_phonemes), dtype=x_100_btc.dtype, device=x_100_btc.device
        )
        phn_50_coarse = torch.cat([zero_phn, phn_12], dim=1)[:, ctx_lookup, :]

        # 4. `50 Hz` Tri-Modal Fusion + Frame Phoneme Refinement + Discrete RVQ Head
        # Detach `phn_50_coarse` so non-blank 50Hz frame CE never suppresses 12.5Hz CTC BLANK(0)!
        joint_50 = self.fusion_50hz(torch.cat([loc_50, pro_act_50, lpc_50_base, ctx_at_50], dim=-1))
        phn_50 = phn_50_coarse.detach() + self.phn_refine_50hz(joint_50)
        rvq_logits = self.rvq_head_50hz(joint_50).view(
            bsz, t_50, self.cfg.num_rvq_codebooks, self.cfg.rvq_vocab_size
        )
        soft_rvq_50, exp_rvq_lpc = self.rvq_embedder(rvq_logits)

        blend = torch.sigmoid(self.rvq_lpc_blend).to(dtype=lpc_50_base.dtype)
        lpc_50 = (1.0 - blend) * lpc_50_base + blend * exp_rvq_lpc
        soft_phn_50 = self.phn_emb_50(F.softmax(phn_50, dim=-1))
        cond_dense = self.cond_out_proj(
            torch.cat([joint_50, soft_rvq_50, lpc_50, soft_phn_50], dim=-1)
        )

        return TriModalBatchOutput(
            hidden_12_5hz=h_12,
            phn_logits_12_5hz=phn_12,
            phn_logits_50hz=phn_50,
            rvq_logits_50hz=rvq_logits,
            lpc20_pred_100hz=lpc_100,
            lpc20_pred_50hz=lpc_50,
            prosody_raw_50hz=pro_raw_50,
            cond_dense_50hz=cond_dense,
        )

    def forward_batch_50hz(
        self,
        x_50_btc: torch.Tensor,
        session_idx: torch.Tensor,
    ) -> TriModalBatchOutput:
        """Seamless `50 Hz` (`20 ms`) wrapper for Stage-1 pretraining on `b2t25_longitudinal`."""
        x_100 = (
            x_50_btc.unsqueeze(2)
            .expand(-1, -1, 2, -1)
            .reshape(x_50_btc.shape[0], x_50_btc.shape[1] * 2, x_50_btc.shape[2])
        )
        return self.forward_batch_100hz(x_100, session_idx)

    def compute_masked_ssl_loss_100hz(
        self,
        x_clean_100_btc: torch.Tensor,
        session_idx: torch.Tensor,
        target_hidden_12_5hz: torch.Tensor,
        mask_bn: torch.Tensor,
    ) -> torch.Tensor:
        """Longitudinal `Masked Neural Span SSL` on `12.5 Hz` patch embeddings."""
        if not torch.any(mask_bn):
            return torch.zeros((), dtype=x_clean_100_btc.dtype, device=x_clean_100_btc.device)
        bsz, t_100, c_dim = x_clean_100_btc.shape
        t_50 = t_100 // 2

        was_tr = self.read_in.training
        self.read_in.eval()
        with torch.no_grad():
            x_ad = self.read_in.forward_batch(x_clean_100_btc, session_idx)
            xp = x_ad.view(bsz, t_50, 2, c_dim)
            xpf = x_ad.reshape(bsz, t_50, 2 * c_dim)
            x_p50 = 0.5 * (xp[:, :, 0, :] + xp[:, :, 1, :]) + self.subframe_gate_out(
                F.gelu(self.subframe_in(xpf))
            )
        if was_tr:
            self.read_in.train()

        p_emb = self._extract_patches_12_5hz(x_p50)
        n_p = p_emb.shape[1]
        if n_p == 0:
            return torch.zeros((), dtype=x_clean_100_btc.dtype, device=x_clean_100_btc.device)
        p_masked = torch.where(
            mask_bn.unsqueeze(-1),
            self.ssl_mask_embed.to(dtype=p_emb.dtype).expand_as(p_emb),
            p_emb,
        )
        h_masked = self._run_transformer(p_masked)
        recon_dim = self.patch_stride * c_dim
        raw_patches = x_p50[:, : n_p * self.patch_stride, :].reshape(bsz, n_p, recon_dim)
        pred = F.layer_norm(self.ssl_predictor(h_masked[mask_bn]).float(), (recon_dim,))
        tgt = F.layer_norm(raw_patches.detach()[mask_bn].float(), (recon_dim,))
        return F.smooth_l1_loss(pred, tgt, beta=0.25)

    def compute_trimodal_loss(
        self,
        x_noisy_100_btc: torch.Tensor,
        x_clean_100_btc: torch.Tensor,
        session_idx: torch.Tensor,
        in_lens_100: torch.Tensor,
        target_lpc20_100_btd: torch.Tensor,
        target_rvq_50_btk: torch.Tensor,
        target_frame_phn_50_bt: torch.Tensor,
        target_prosody_50_bt3: torch.Tensor,
        target_ctc_ids_cat: torch.Tensor,
        target_ctc_lens: torch.Tensor,
        ssl_weight: float = 0.25,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute complete Brain2Voice 2.0 multi-target loss in `FP32`-safe reductions."""
        out = self.forward_batch_100hz(x_noisy_100_btc, session_idx)
        bsz, t_100, _ = x_noisy_100_btc.shape
        t_50 = t_100 // 2
        n_p = t_50 // self.patch_stride
        dev = x_noisy_100_btc.device

        lens_50 = in_lens_100 // 2
        lens_p = lens_50 // self.patch_stride
        valid_100 = (
            torch.arange(t_100, device=dev).unsqueeze(0) < in_lens_100.to(dev).unsqueeze(1)
        ).float()
        valid_50 = (
            torch.arange(t_50, device=dev).unsqueeze(0) < lens_50.to(dev).unsqueeze(1)
        ).float()
        valid_p = torch.arange(n_p, device=dev).unsqueeze(0) < lens_p.to(dev).unsqueeze(1)

        # 1. `12.5 Hz` CTC Linguistic Loss
        ctc_fn = nn.CTCLoss(blank=0, zero_infinity=True)
        lp_tbc = F.log_softmax(out.phn_logits_12_5hz.float(), dim=-1).transpose(0, 1).cpu()
        l_ctc = ctc_fn(lp_tbc, target_ctc_ids_cat.cpu(), lens_p.cpu(), target_ctc_lens.cpu()).to(
            dev
        )

        # 2. `50 Hz` Frame-Aligned Phoneme CE (sharp 20 ms timing)
        phn_f32 = out.phn_logits_50hz.float()
        ce_per_frame = F.cross_entropy(
            phn_f32.reshape(-1, self.cfg.num_phonemes),
            target_frame_phn_50_bt.reshape(-1).long(),
            weight=self.phn_ce_weights,
            reduction="none",
            label_smoothing=0.05,
        ).view(bsz, t_50)
        l_phn_ce = (ce_per_frame * valid_50).sum() / torch.clamp(valid_50.sum(), min=1.0)

        # 3. `50 Hz` Discrete RVQ Codebook CE (`K=4` geometric decay `0.85^k`)
        rvq_f32 = out.rvq_logits_50hz.float()
        l_rvq = torch.zeros((), dtype=torch.float32, device=dev)
        w_sum = 0.0
        for k in range(self.cfg.num_rvq_codebooks):
            wk = 0.85**k
            w_sum += wk
            ce_k = F.cross_entropy(
                rvq_f32[:, :, k, :].reshape(-1, self.cfg.rvq_vocab_size),
                target_rvq_50_btk[:, :, k].reshape(-1).long(),
                reduction="none",
            ).view(bsz, t_50)
            l_rvq = l_rvq + wk * ((ce_k * valid_50).sum() / torch.clamp(valid_50.sum(), min=1.0))
        l_rvq = l_rvq / max(w_sum, 1e-6)

        # 4. Continuous `100 Hz` & `50 Hz` LPCNet Huber + High-Frequency Formant (`4:10`) + Flux
        pred_100 = out.lpc20_pred_100hz.float()
        tgt_100 = target_lpc20_100_btd.float()
        den_100 = torch.clamp(valid_100.sum(), min=1.0)
        huber_all = F.huber_loss(pred_100, tgt_100, reduction="none", delta=1.35).mean(dim=-1)
        huber_hf = F.huber_loss(
            pred_100[:, :, 4:10], tgt_100[:, :, 4:10], reduction="none", delta=1.35
        ).mean(dim=-1)
        l_lpc_100 = ((huber_all + 1.5 * huber_hf) * valid_100).sum() / den_100

        tgt_50_lpc = 0.5 * (tgt_100[:, 0::2, :] + tgt_100[:, 1::2, :])
        pred_50_lpc = out.lpc20_pred_50hz.float()
        den_50 = torch.clamp(valid_50.sum(), min=1.0)
        l_lpc_50 = (
            F.smooth_l1_loss(pred_50_lpc, tgt_50_lpc, reduction="none", beta=0.2).mean(dim=-1)
            * valid_50
        ).sum() / den_50
        if t_50 >= 2:
            df_p = pred_50_lpc[:, 1:, :] - pred_50_lpc[:, :-1, :]
            df_t = tgt_50_lpc[:, 1:, :] - tgt_50_lpc[:, :-1, :]
            l_flux = (
                F.l1_loss(df_p, df_t, reduction="none").mean(dim=-1) * valid_50[:, 1:]
            ).sum() / torch.clamp(valid_50[:, 1:].sum(), min=1.0)
        else:
            l_flux = torch.zeros((), dtype=torch.float32, device=dev)

        # 5. `50 Hz` Speaker-Independent Prosody Loss
        pro_f32 = out.prosody_raw_50hz.float()
        pro_tgt = target_prosody_50_bt3.float()
        l_f0_en = (
            F.smooth_l1_loss(pro_f32[..., :2], pro_tgt[..., :2], reduction="none").mean(dim=-1)
            * valid_50
        ).sum() / den_50
        l_vad = (
            F.binary_cross_entropy_with_logits(pro_f32[..., 2], pro_tgt[..., 2], reduction="none")
            * valid_50
        ).sum() / den_50
        l_pro = l_f0_en + l_vad

        # 6. Longitudinal Masked Neural Span SSL
        l_ssl = torch.zeros((), dtype=torch.float32, device=dev)
        if ssl_weight > 0.0 and n_p >= 6:
            span_m = sample_span_mask(bsz, n_p, mask_prob=0.20, span_len=3, device=dev) & valid_p
            l_ssl = self.compute_masked_ssl_loss_100hz(
                x_clean_100_btc, session_idx, out.hidden_12_5hz, span_m
            ).float()

        total = (
            1.00 * l_ctc
            + 0.65 * l_phn_ce
            + 0.45 * l_rvq
            + 0.90 * (l_lpc_100 + 0.5 * l_lpc_50 + 0.35 * l_flux)
            + 0.40 * l_pro
            + ssl_weight * l_ssl
        )
        metrics = {
            "loss_total": float(total.item()),
            "loss_ctc": float(l_ctc.item()),
            "loss_phn_ce_50hz": float(l_phn_ce.item()),
            "loss_rvq": float(l_rvq.item()),
            "loss_lpc_100hz": float(l_lpc_100.item()),
            "loss_prosody": float(l_pro.item()),
            "loss_ssl": float(l_ssl.item()),
        }
        return total, metrics

    @torch.inference_mode()
    def step_pair_10ms(
        self,
        x_pair_b2c: torch.Tensor,
        session_idx: torch.Tensor,
        state: TriModalStreamingState,
    ) -> TriModalStepOutput:
        """Process one `20 ms` step (`2` consecutive `10 ms` bins of shape `(B, 2, C)`)."""
        bsz, two, c_dim = x_pair_b2c.shape
        if two != 2:
            raise ValueError(f"Expected (B, 2, C) 10ms bin pair, got {x_pair_b2c.shape}.")

        x_adap_b2c = self.read_in.forward_batch(x_pair_b2c, session_idx)
        x_pair_flat = x_adap_b2c.reshape(bsz, 1, 2 * c_dim)
        x_pool_b1c = 0.5 * (x_adap_b2c[:, 0:1, :] + x_adap_b2c[:, 1:2, :]) + self.subframe_gate_out(
            F.gelu(self.subframe_in(x_pair_flat))
        )

        # 1. Update 2-layer `50 Hz` causal local conv stem
        x_bc1 = x_pool_b1c.transpose(1, 2)
        if self.cfg.local_conv_kernel > 1:
            in1 = torch.cat([state.conv1_hist, x_bc1], dim=2)
            state.conv1_hist = in1[:, :, 1:].contiguous()
        else:
            in1 = x_bc1
        loc1_b1d = self.local_norm1(F.gelu(self.local_conv1(in1)).transpose(1, 2))

        in2 = torch.cat([state.conv2_hist, loc1_b1d.transpose(1, 2)], dim=2)
        state.conv2_hist = in2[:, :, 1:].contiguous()
        loc_50_b1d = self.local_norm2(loc1_b1d + F.gelu(self.local_conv2(in2)).transpose(1, 2))

        pair_h = F.gelu(self.pair_proj(x_pair_flat))
        lpc_pair = self.lpc_pair_head(torch.cat([loc_50_b1d, pair_h], dim=-1)).view(
            bsz, 2, self.cfg.lpc_dim
        )
        lpc_50_base = 0.5 * (lpc_pair[:, 0, :] + lpc_pair[:, 1, :])
        pro_raw = self.prosody_head(loc_50_b1d)[:, 0, :]
        pro_act = self._prosody_act(pro_raw)

        # 2. Update `patch_size` buffer & run `12.5 Hz` RoPE Transformer every 4th `20 ms` step
        full_patch = torch.cat([state.patch_hist, x_pool_b1c], dim=1)
        if self.cfg.patch_size > 1:
            state.patch_hist = full_patch[:, 1:, :].contiguous()

        phn_12_emitted: torch.Tensor | None = None
        if (state.frame_50_idx + 1) % self.patch_stride == 0:
            flat_p = full_patch.reshape(bsz, 1, self.cfg.patch_size * c_dim)
            h_p = self.patch_proj(flat_p)
            cos_1d, sin_1d = self.rope.slice_positions(state.patch_12_idx, 1)
            for idx, blk_mod in enumerate(self.blocks):
                blk = cast(_B2VCausalTransformerBlock, blk_mod)
                h_p, k_new, v_new = blk.forward_step(
                    h_p, cos_1d, sin_1d, state.k_cache[idx], state.v_cache[idx]
                )
                state.k_cache[idx] = k_new
                state.v_cache[idx] = v_new
            state.patch_12_idx += 1

            h_p = self.final_norm(h_p)
            phn_12 = self.phn_head_12_5hz(h_p)[:, 0, :]
            soft_phn_12 = self.phn_emb_12(F.softmax(phn_12, dim=-1))
            state.latest_patch_ctx = torch.cat([h_p[:, 0, :], soft_phn_12], dim=-1)
            state.latest_phn_12_logits = phn_12
            phn_12_emitted = phn_12

        state.frame_50_idx += 1

        # 3. `50 Hz` Tri-Modal Fusion & RVQ Expectation
        joint_50 = self.fusion_50hz(
            torch.cat([loc_50_b1d[:, 0, :], pro_act, lpc_50_base, state.latest_patch_ctx], dim=-1)
        )
        phn_50 = state.latest_phn_12_logits + self.phn_refine_50hz(joint_50)
        rvq_logits = self.rvq_head_50hz(joint_50).view(
            bsz, self.cfg.num_rvq_codebooks, self.cfg.rvq_vocab_size
        )
        soft_rvq, exp_rvq_lpc = self.rvq_embedder(rvq_logits)
        blend = torch.sigmoid(self.rvq_lpc_blend).to(dtype=lpc_50_base.dtype)
        lpc_50 = (1.0 - blend) * lpc_50_base + blend * exp_rvq_lpc
        soft_phn_50 = self.phn_emb_50(F.softmax(phn_50, dim=-1))
        cond_dense = self.cond_out_proj(
            torch.cat([joint_50, soft_rvq, lpc_50, soft_phn_50], dim=-1)
        )

        return TriModalStepOutput(
            phn_logits_50hz=phn_50,
            phn_logits_12_5hz=phn_12_emitted,
            rvq_logits_50hz=rvq_logits,
            lpc20_pred_pair_100hz=lpc_pair,
            lpc20_pred_50hz=lpc_50,
            prosody_raw_50hz=pro_raw,
            cond_dense_50hz=cond_dense,
        )

    @torch.inference_mode()
    def step_10ms(
        self,
        x_bin_bc: torch.Tensor,
        session_idx: torch.Tensor,
        state: TriModalStreamingState,
    ) -> TriModalStepOutput | None:
        """Ingest a single `10 ms` (`100 Hz`) bin; emits output on every 2nd bin (`20 ms`)."""
        if state.pending_10ms_bin is None:
            state.pending_10ms_bin = x_bin_bc.detach().clone()
            return None
        pair = torch.stack([state.pending_10ms_bin, x_bin_bc], dim=1)
        state.pending_10ms_bin = None
        return self.step_pair_10ms(pair, session_idx, state)
