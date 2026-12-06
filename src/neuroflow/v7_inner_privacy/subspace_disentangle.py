"""Milestone V7-M1: Same-Brain `Overt -> Inner` Subspace Geometry & Orthogonal Intent Projector.

Quantifies and bridges the geometric relationship between attempted overt speech, volitional inner
speech, and private non-communicative cognition (silent counting / verbal working memory):
  1. **Principal Subspace Angle Analysis (`compute_principal_subspace_geometry`)**:
     - Computes top-`r` principal angles `theta_1 .. theta_r` via SVD of `U_overt^T U_inner`,
       mean directional variance overlap `mean(cos^2(theta_k))`, and the inner-to-overt firing-rate
       modulation ratio `||X_inner||_RMS / ||X_overt||_RMS`.
  2. **Orthogonal Privacy-Nulling & Cayley-Stiefel Adapter (`OrthogonalIntentReadIn`)**:
     - Projects raw neural activity onto the exact orthogonal complement `I - U_priv U_priv^T` of
       private non-communicative working-memory subspaces (`Pi_perp @ U_priv == 0` to `< 1e-6`!),
       applies an exact orthogonal rotation `Q = exp(A - A^T)` (skew-symmetric matrix exponential)
       plus attenuation-compensating channel gain, and maps inner speech directly into the frozen
       `v5/v6` cortical encoder space.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import nn

from neuroflow.frontend.readin_adapters import NeuralReadInAdapter
from neuroflow.v6_expressive_selfheal.precision import fp32_guard_context

Float32Array = npt.NDArray[np.float32]


def compute_principal_subspace_geometry(
    x_overt_nd: Float32Array,
    x_inner_md: Float32Array,
    rank: int = 16,
) -> dict[str, Any]:
    """Compute principal angles, subspace overlap, and modulation ratio between Overt & Inner."""
    xo = np.asarray(x_overt_nd, dtype=np.float64)
    xi = np.asarray(x_inner_md, dtype=np.float64)
    xo_c = xo - np.mean(xo, axis=0, keepdims=True)
    xi_c = xi - np.mean(xi, axis=0, keepdims=True)

    rms_overt = math.sqrt(float(np.mean(xo_c * xo_c)) + 1e-12)
    rms_inner = math.sqrt(float(np.mean(xi_c * xi_c)) + 1e-12)
    amp_ratio = rms_inner / max(rms_overt, 1e-9)

    _, _, vt_o = np.linalg.svd(xo_c, full_matrices=False)
    _, _, vt_i = np.linalg.svd(xi_c, full_matrices=False)
    r_eff = max(1, min(rank, vt_o.shape[0], vt_i.shape[0]))
    u_o = vt_o[:r_eff].T  # (D, r)
    u_i = vt_i[:r_eff].T  # (D, r)

    cos_vals = np.clip(np.linalg.svd(u_o.T @ u_i, compute_uv=False), 0.0, 1.0)
    angles_deg = np.degrees(np.arccos(cos_vals))
    overlap = float(np.mean(cos_vals * cos_vals))

    return {
        "subspace_rank": r_eff,
        "min_principal_angle_deg": round(float(angles_deg[0]), 2),
        "median_principal_angle_deg": round(float(np.median(angles_deg)), 2),
        "mean_cos2_overlap": round(overlap, 4),
        "inner_to_overt_rms_ratio": round(amp_ratio, 4),
    }


def fit_private_cognitive_subspace_basis(
    x_private_nd: Float32Array,
    x_communicative_md: Float32Array | None = None,
    priv_rank: int = 12,
) -> Float32Array:
    """Fit orthonormal basis `U_priv` `(D, r_priv)` capturing private-only cognitive directions.

    When `x_communicative_md` (`train` inner/overt speech) is supplied, computes the generalized
    differential covariance `Cov(X_priv) - 0.65 * Cov(X_comm)` so `U_priv` selectively nulls
    working-memory / silent-counting directions while preserving shared phonetic dimensions!
    """
    xp = np.asarray(x_private_nd, dtype=np.float64)
    xp_c = xp - np.mean(xp, axis=0, keepdims=True)
    cov_p = (xp_c.T @ xp_c) / float(max(1, xp_c.shape[0] - 1))

    if x_communicative_md is not None and x_communicative_md.shape[0] >= 8:
        xc = np.asarray(x_communicative_md, dtype=np.float64)
        xc_c = xc - np.mean(xc, axis=0, keepdims=True)
        cov_c = (xc_c.T @ xc_c) / float(max(1, xc_c.shape[0] - 1))
        diff_cov = cov_p - 0.65 * cov_c
    else:
        diff_cov = cov_p

    eigvals, eigvecs = np.linalg.eigh(diff_cov)
    # Take top eigenvectors sorted descending with positive differential variance
    order = np.argsort(eigvals)[::-1]
    pos = [int(i) for i in order[: max(1, priv_rank)] if eigvals[int(i)] > 1e-8]
    if not pos:
        pos = [int(order[0])]
    basis = eigvecs[:, pos]
    # Re-orthonormalize via QR for `< 1e-7` numerical precision
    q_orth, _ = np.linalg.qr(basis)
    return q_orth.astype(np.float32)


class OrthogonalIntentReadIn(NeuralReadInAdapter):
    """Privacy-nulling orthogonal projection + skew-symmetric `SO(D)` adapter (`Overt -> Inner`)."""

    def __init__(
        self,
        in_features: int,
        out_features: int = 512,
        w_anchor: torch.Tensor | None = None,
        b_anchor: torch.Tensor | None = None,
        u_priv_dr: Float32Array | torch.Tensor | None = None,
        low_rank_rot: int = 64,
        init_amp_boost: float = 1.35,
        input_dropout: float = 0.18,
    ) -> None:
        super().__init__()
        self._in_dim = in_features
        self._out_dim = out_features
        self.low_rank_rot = r_rot = min(low_rank_rot, out_features // 2)

        # Optional orthonormal private-thought subspace `U_priv` `(in_features, r_priv)`
        if u_priv_dr is not None:
            u_t = torch.as_tensor(u_priv_dr, dtype=torch.float32)
        else:
            u_t = torch.zeros((in_features, 0), dtype=torch.float32)
        self.u_priv: torch.Tensor
        self.register_buffer("u_priv", u_t)

        # Input projection (`w_anchor` when `in_features == out_features`, else learned linear)
        self.has_fixed_anchor = w_anchor is not None and in_features == out_features
        if self.has_fixed_anchor:
            assert w_anchor is not None
            self.w_anc: torch.Tensor
            self.register_buffer("w_anc", w_anchor.detach().float().clone())
            self.in_linear: nn.Linear | None = None
        else:
            self.register_buffer("w_anc", torch.eye(out_features, dtype=torch.float32))
            self.in_linear = nn.Linear(in_features, out_features, bias=False)

        init_b = (
            b_anchor.detach().float().clone().reshape(1, 1, out_features)
            if (b_anchor is not None and b_anchor.numel() == out_features)
            else torch.zeros((1, 1, out_features), dtype=torch.float32)
        )
        self.bias = nn.Parameter(init_b)
        self.ch_gain = nn.Parameter(
            torch.full((1, 1, in_features), float(init_amp_boost), dtype=torch.float32)
        )

        # Low-rank skew-symmetric generator `S = U_a V_b^T - V_b U_a^T` -> Cayley orthogonal `Q`
        self.skew_u = nn.Parameter(torch.randn((out_features, r_rot), dtype=torch.float32) * 0.02)
        self.skew_v = nn.Parameter(torch.zeros((out_features, r_rot), dtype=torch.float32))
        self.lora_a = nn.Parameter(torch.randn((out_features, r_rot), dtype=torch.float32) * 0.02)
        self.lora_b = nn.Parameter(torch.zeros((r_rot, out_features), dtype=torch.float32))
        self.in_drop = nn.Dropout(input_dropout)

    @property
    def out_features(self) -> int:
        return self._out_dim

    def null_private_subspace(self, x_btc: torch.Tensor) -> torch.Tensor:
        """Project `x_btc` onto exact orthogonal complement `I - U_priv U_priv^T`."""
        if self.u_priv.shape[1] == 0:
            return x_btc
        u = self.u_priv.to(dtype=x_btc.dtype)
        proj_coeff = torch.matmul(x_btc, u)
        return x_btc - torch.matmul(proj_coeff, u.transpose(0, 1))

    def cayley_orthogonal_matrix(self) -> torch.Tensor:
        """Exact `SO(D)` orthogonal rotation `(I - S)(I + S)^{-1}` (`I` when `skew_v == 0`)."""
        with fp32_guard_context(self.skew_u.device):
            s_half = torch.matmul(self.skew_u.float(), self.skew_v.float().transpose(0, 1))
            skew = 0.5 * (s_half - s_half.transpose(0, 1))
            eye = torch.eye(self._out_dim, dtype=torch.float32, device=skew.device)
            q_orth: torch.Tensor = torch.linalg.solve(eye + skew, eye - skew)
            return q_orth

    def _transform_3d(self, x_btc: torch.Tensor) -> torch.Tensor:
        x_clean = self.null_private_subspace(x_btc) * self.ch_gain
        h = self.in_linear(x_clean) if self.in_linear is not None else x_clean
        q_rot = self.cayley_orthogonal_matrix().to(dtype=h.dtype)
        w_eff = torch.matmul(q_rot, self.w_anc.to(dtype=h.dtype)) + torch.matmul(
            self.lora_a.to(dtype=h.dtype), self.lora_b.to(dtype=h.dtype)
        )
        z = F.softsign(torch.matmul(h, w_eff) + self.bias.to(dtype=h.dtype))
        out: torch.Tensor = self.in_drop(z) if self.training else z
        return out

    def forward_batch(
        self,
        x_btc: torch.Tensor,
        session_idx: torch.Tensor,
        channel_coords_nc: torch.Tensor | None = None,
        modality_id: int = 0,
    ) -> torch.Tensor:
        _ = (session_idx, channel_coords_nc, modality_id)
        return self._transform_3d(x_btc)

    def forward_step(
        self,
        x_bc: torch.Tensor,
        session_idx: torch.Tensor,
        channel_coords_nc: torch.Tensor | None = None,
        modality_id: int = 0,
    ) -> torch.Tensor:
        _ = (session_idx, channel_coords_nc, modality_id)
        return self._transform_3d(x_bc.unsqueeze(1))
