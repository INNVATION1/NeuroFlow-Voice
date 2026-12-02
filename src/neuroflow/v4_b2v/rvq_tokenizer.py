"""Zero-leakage Residual Vector Quantization (RVQ) acoustic tokenizers for Brain2Voice 2.0.

Implements:
  1. `LPCNetRVQTokenizer`: Multi-stage residual vector quantizer (`num_codebooks x codebook_size`)
     fitted **strictly on training-split** `20D` LPCNet Bark-cepstral + pitch features (`[-1, 1]`
     or standardized space). Provides fast vectorized discrete code assignment for multi-task
     cross-entropy supervision and differentiable soft codebook expectation embeddings for
     downstream `1-Step MeanFlow` conditioning.
  2. `extract_mimi_rvq_and_latent_12_5hz`: Extracts both discrete `K`-codebook `Kyutai Mimi` RVQ
     token IDs `(T_12.5, K)` and continuous `64D` whitened Mimi latents in a single causal pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import nn

from neuroflow.vocoder import SAMPLES_PER_MIMI_FRAME, MimiCodecLatentSpace

Float32Array = npt.NDArray[np.float32]
UInt8Array = npt.NDArray[np.uint8]
Int64Array = npt.NDArray[np.int64]


def _kmeans_lloyd_1stage(
    data_nd: Float32Array,
    num_clusters: int,
    max_iters: int = 25,
    max_fit_samples: int = 60000,
    seed: int = 42,
) -> Float32Array:
    """Deterministic vectorized K-Means++ + Lloyd updates in `float32` (zero sklearn overhead)."""
    rng = np.random.default_rng(seed)
    n_tot, feat_dim = data_nd.shape
    if n_tot == 0:
        return np.zeros((num_clusters, feat_dim), dtype=np.float32)

    if n_tot > max_fit_samples:
        sub_idx = rng.choice(n_tot, size=max_fit_samples, replace=False)
        x = np.asarray(data_nd[sub_idx], dtype=np.float32, copy=True)
    else:
        x = np.asarray(data_nd, dtype=np.float32, copy=True)

    n_pts = x.shape[0]
    if n_pts <= num_clusters:
        reps = int(np.ceil(float(num_clusters) / float(n_pts)))
        tiled = np.tile(x, (reps, 1))[:num_clusters]
        jitter = rng.standard_normal(tiled.shape).astype(np.float32) * 1e-3
        jitter[0] = 0.0
        return (tiled + jitter).astype(np.float32)

    # K-Means++ seeding on a compact subset (`<= 12,000` points) for sub-second startup
    seed_pool = x if n_pts <= 12000 else x[rng.choice(n_pts, size=12000, replace=False)]
    n_pool = seed_pool.shape[0]
    centers = np.empty((num_clusters, feat_dim), dtype=np.float32)
    first_i = int(rng.integers(0, n_pool))
    centers[0] = seed_pool[first_i]
    min_dist_sq = np.sum((seed_pool - centers[0]) ** 2, axis=1).astype(np.float64)

    for c_idx in range(1, num_clusters):
        tot_d = float(np.sum(min_dist_sq))
        if tot_d <= 1e-12:
            pick = int(rng.integers(0, n_pool))
        else:
            probs = min_dist_sq / tot_d
            pick = int(rng.choice(n_pool, p=probs))
        centers[c_idx] = seed_pool[pick]
        d_new = np.sum((seed_pool - centers[c_idx]) ** 2, axis=1).astype(np.float64)
        min_dist_sq = np.minimum(min_dist_sq, d_new)

    # Vectorized chunked Lloyd iterations
    chunk_sz = 16384
    x_norm_sq = np.sum(x * x, axis=1, keepdims=True)
    for _ in range(max_iters):
        c_norm_sq = np.sum(centers * centers, axis=1)[None, :]  # (1, K)
        new_sums = np.zeros((num_clusters, feat_dim), dtype=np.float64)
        counts = np.zeros((num_clusters,), dtype=np.int64)

        for s0 in range(0, n_pts, chunk_sz):
            s1 = min(n_pts, s0 + chunk_sz)
            xc = x[s0:s1]
            dists = x_norm_sq[s0:s1] + c_norm_sq - 2.0 * (xc @ centers.T)
            assign = np.argmin(dists, axis=1)
            np.add.at(new_sums, assign, xc)
            counts += np.bincount(assign, minlength=num_clusters)

        non_empty = counts > 0
        if np.any(non_empty):
            centers[non_empty] = (new_sums[non_empty] / counts[non_empty, None]).astype(np.float32)
        empty_ids = np.flatnonzero(~non_empty)
        if empty_ids.size > 0:
            re_picks = rng.integers(0, n_pts, size=empty_ids.size)
            centers[empty_ids] = x[re_picks] + (
                rng.standard_normal((empty_ids.size, feat_dim)).astype(np.float32) * 1e-3
            )

    return centers


@dataclass(frozen=True, slots=True)
class LPCNetRVQTokenizer:
    """Zero-leakage `K`-stage Residual Vector Quantizer for `20D` LPCNet acoustic targets.

    Codebook shape: `(num_codebooks, codebook_size, feat_dim)` where `codebook_size <= 256`
    so quantized indices store compactly as `uint8` in `open_memmap` shards.
    """

    codebooks: Float32Array  # (K, V, D)
    feat_mean: Float32Array  # (D,)
    feat_std: Float32Array  # (D,)

    @property
    def num_codebooks(self) -> int:
        return int(self.codebooks.shape[0])

    @property
    def codebook_size(self) -> int:
        return int(self.codebooks.shape[1])

    @property
    def feat_dim(self) -> int:
        return int(self.codebooks.shape[2])

    @classmethod
    def fit_on_train(
        cls,
        train_lpc20_nd: Float32Array,
        num_codebooks: int = 4,
        codebook_size: int = 256,
        max_iters: int = 25,
        max_fit_samples: int = 60000,
        seed: int = 42,
    ) -> LPCNetRVQTokenizer:
        """Fit standardized `K`-stage residual codebooks strictly on training frames."""
        if codebook_size > 256 or codebook_size < 2:
            raise ValueError(
                f"codebook_size must be in [2, 256] for uint8 storage, got {codebook_size}."
            )
        arr = np.asarray(train_lpc20_nd, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D (N_frames, D), got {arr.shape}.")

        mean = np.asarray(np.mean(arr, axis=0, dtype=np.float64), dtype=np.float32)
        std = np.asarray(
            np.maximum(np.std(arr, axis=0, dtype=np.float64), 1e-4), dtype=np.float32
        )
        residual = ((arr - mean) / std).astype(np.float32)

        books = np.zeros((num_codebooks, codebook_size, arr.shape[1]), dtype=np.float32)
        chunk_sz = 32768
        for k in range(num_codebooks):
            cb_k = _kmeans_lloyd_1stage(
                residual,
                num_clusters=codebook_size,
                max_iters=max_iters,
                max_fit_samples=max_fit_samples,
                seed=seed + 97 * k,
            )
            books[k] = cb_k
            cb_sq = np.sum(cb_k * cb_k, axis=1)[None, :]
            for s0 in range(0, residual.shape[0], chunk_sz):
                s1 = min(residual.shape[0], s0 + chunk_sz)
                rc = residual[s0:s1]
                r_sq = np.sum(rc * rc, axis=1, keepdims=True)
                dists = r_sq + cb_sq - 2.0 * (rc @ cb_k.T)
                idx = np.argmin(dists, axis=1)
                residual[s0:s1] = rc - cb_k[idx]

        return cls(codebooks=books, feat_mean=mean, feat_std=std)

    def encode_np(self, lpc20_td: Float32Array) -> UInt8Array:
        """Quantize `(..., D)` features into `(..., K)` `uint8` RVQ indices."""
        orig_shape = lpc20_td.shape[:-1]
        flat = np.asarray(lpc20_td, dtype=np.float32).reshape(-1, self.feat_dim)
        residual = ((flat - self.feat_mean) / self.feat_std).astype(np.float32, copy=True)
        codes = np.zeros((flat.shape[0], self.num_codebooks), dtype=np.uint8)

        chunk_sz = 32768
        for k in range(self.num_codebooks):
            cb_k = self.codebooks[k]
            cb_sq = np.sum(cb_k * cb_k, axis=1)[None, :]
            for s0 in range(0, residual.shape[0], chunk_sz):
                s1 = min(residual.shape[0], s0 + chunk_sz)
                rc = residual[s0:s1]
                r_sq = np.sum(rc * rc, axis=1, keepdims=True)
                dists = r_sq + cb_sq - 2.0 * (rc @ cb_k.T)
                idx = np.argmin(dists, axis=1).astype(np.uint8)
                codes[s0:s1, k] = idx
                residual[s0:s1] = rc - cb_k[idx]

        return codes.reshape((*orig_shape, self.num_codebooks))

    def decode_np(self, codes_tk: UInt8Array | Int64Array) -> Float32Array:
        """Reconstruct `(..., D)` features from `(..., K)` discrete RVQ indices."""
        idx_arr = np.asarray(codes_tk, dtype=np.int64)
        orig_shape = idx_arr.shape[:-1]
        flat = idx_arr.reshape(-1, self.num_codebooks)
        acc = np.zeros((flat.shape[0], self.feat_dim), dtype=np.float32)
        for k in range(self.num_codebooks):
            acc += self.codebooks[k][flat[:, k]]
        out: Float32Array = (
            (acc * self.feat_std + self.feat_mean)
            .reshape((*orig_shape, self.feat_dim))
            .astype(np.float32, copy=False)
        )
        return out

    def save_npz(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            codebooks=self.codebooks,
            feat_mean=self.feat_mean,
            feat_std=self.feat_std,
        )

    @classmethod
    def load_npz(cls, path: Path) -> LPCNetRVQTokenizer:
        z = np.load(path, allow_pickle=False)
        return cls(
            codebooks=z["codebooks"].astype(np.float32),
            feat_mean=z["feat_mean"].astype(np.float32),
            feat_std=z["feat_std"].astype(np.float32),
        )


class DifferentiableRVQEmbedding(nn.Module):
    """Maps multi-codebook RVQ logits `(..., K, V)` to continuous expectation embeddings."""

    codebooks_buf: torch.Tensor
    feat_mean_buf: torch.Tensor
    feat_std_buf: torch.Tensor

    def __init__(
        self,
        num_codebooks: int = 4,
        codebook_size: int = 256,
        feat_dim: int = 20,
        out_dim: int = 64,
    ) -> None:
        super().__init__()
        self.num_codebooks = num_codebooks
        self.codebook_size = codebook_size
        self.feat_dim = feat_dim
        self.out_dim = out_dim

        self.register_buffer(
            "codebooks_buf",
            torch.zeros((num_codebooks, codebook_size, feat_dim), dtype=torch.float32),
        )
        self.register_buffer("feat_mean_buf", torch.zeros((feat_dim,), dtype=torch.float32))
        self.register_buffer("feat_std_buf", torch.ones((feat_dim,), dtype=torch.float32))
        self.proj = nn.Sequential(
            nn.Linear(feat_dim + num_codebooks * 16, out_dim),
            nn.GELU(),
            nn.LayerNorm(out_dim),
        )
        self.cb_tables = nn.Parameter(
            torch.randn(num_codebooks, codebook_size, 16, dtype=torch.float32) * 0.02
        )

    def bind_tokenizer(self, tokenizer: LPCNetRVQTokenizer) -> None:
        """Load fitted `LPCNetRVQTokenizer` centroids into module buffers for checkpointing."""
        if (
            tokenizer.num_codebooks != self.num_codebooks
            or tokenizer.codebook_size != self.codebook_size
            or tokenizer.feat_dim != self.feat_dim
        ):
            raise ValueError("Tokenizer dimensions do not match DifferentiableRVQEmbedding.")
        dev = self.codebooks_buf.device
        self.codebooks_buf.copy_(
            torch.as_tensor(tokenizer.codebooks, dtype=torch.float32, device=dev)
        )
        self.feat_mean_buf.copy_(
            torch.as_tensor(tokenizer.feat_mean, dtype=torch.float32, device=dev)
        )
        self.feat_std_buf.copy_(
            torch.as_tensor(tokenizer.feat_std, dtype=torch.float32, device=dev)
        )

    def forward(self, rvq_logits_kv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(soft_emb, expected_lpc20)` from logits `(..., K, V)`."""
        probs = F.softmax(rvq_logits_kv.float(), dim=-1).to(dtype=rvq_logits_kv.dtype)
        cb = self.codebooks_buf.to(dtype=probs.dtype)
        # Expected standardized sum across codebooks: sum_k sum_v p_{...,k,v} * cb_{k,v,d}
        exp_std = torch.einsum("...kv,kvd->...d", probs, cb)
        exp_lpc = exp_std * self.feat_std_buf.to(dtype=probs.dtype) + self.feat_mean_buf.to(
            dtype=probs.dtype
        )
        learned_parts = torch.einsum(
            "...kv,kve->...ke", probs, self.cb_tables.to(dtype=probs.dtype)
        )
        flat_learned = learned_parts.reshape(*probs.shape[:-2], self.num_codebooks * 16)
        emb: torch.Tensor = self.proj(torch.cat([exp_lpc, flat_learned], dim=-1))
        return emb, exp_lpc


@torch.inference_mode()
def extract_mimi_rvq_and_latent_12_5hz(
    mimi_space: MimiCodecLatentSpace,
    wav_24k: Float32Array | torch.Tensor,
    target_12_5hz_frames: int | None = None,
    num_rvq_codebooks: int = 8,
) -> tuple[Int64Array, Float32Array]:
    """Single-pass extraction of `(codes_tk [T_12.5, K], whitened_latent [T_12.5, D_proj])`."""
    w = torch.as_tensor(wav_24k, dtype=torch.float32, device=mimi_space.device).reshape(1, 1, -1)
    if target_12_5hz_frames is None:
        target_12_5hz_frames = max(1, w.shape[-1] // SAMPLES_PER_MIMI_FRAME)
    needed = target_12_5hz_frames * SAMPLES_PER_MIMI_FRAME
    if w.shape[-1] < needed:
        w = F.pad(w, (0, needed - w.shape[-1]))
    elif w.shape[-1] > needed:
        w = w[:, :, :needed]

    q_total = max(mimi_space.num_quantizers, num_rvq_codebooks)
    enc = mimi_space.mimi.encode(w, num_quantizers=q_total)
    codes_bkt = enc.audio_codes  # (1, Q, L)
    zq_bcl = mimi_space.mimi.quantizer.decode(codes_bkt)

    if codes_bkt.shape[-1] > target_12_5hz_frames:
        codes_bkt = codes_bkt[:, :, :target_12_5hz_frames]
        zq_bcl = zq_bcl[:, :, :target_12_5hz_frames]
    elif codes_bkt.shape[-1] < target_12_5hz_frames:
        pad_t = target_12_5hz_frames - codes_bkt.shape[-1]
        codes_bkt = F.pad(codes_bkt, (0, pad_t))
        zq_bcl = F.pad(zq_bcl, (0, pad_t))

    codes_tk: Int64Array = (
        codes_bkt[0, :num_rvq_codebooks, :].transpose(0, 1).cpu().numpy().astype(np.int64)
    )
    zq_tc: Float32Array = zq_bcl[0].transpose(0, 1).cpu().numpy().astype(np.float32)
    if mimi_space.projector is not None:
        zq_tc = mimi_space.projector.encode(zq_tc)
    return codes_tk, zq_tc
