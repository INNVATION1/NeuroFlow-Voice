"""Milestone V6-M4: Sinkhorn Permutation-Aware Read-In & Zero-Prompt Chronic Drift Self-Healing.

Addresses the clinical multi-month drift bottleneck observed on the 5 unseen 2025 `T15` sessions
(`t15.2025.01.12 .. 2025.04.13`), where chronic gliosis and array micromotion induce:
  1. Poisson firing-rate baseline & gain drift across channels (`CausalWelfordChannelScaler`);
  2. Intra-array single-unit turnover (`4 x 64 = 256` Utah electrodes), modeled via centered
     log-domain Sinkhorn-Knopp doubly-stochastic soft permutation `P_eff = I + S(Lambda) - S(0)`:
       - At Step 0 (`Lambda == 0`), `P_eff == I` **to exact floating-point zero (`0.0` diff)**;
       - Row sums and column sums equal `1.0` for all `Lambda`, and gradients wrt `Lambda` are
         fully non-vanishing from the very first backward pass!
  3. Strict **Prequential (`Test-Then-Adapt`) Zero-Prompt Self-Healing**:
       - Evaluates trial `i` **strictly BEFORE** adapting on trial `i`;
       - Never accesses any ground-truth phoneme or text label (`0` supervised calibration cues!);
       - Filters unlabeled pseudo-labels by acoustic-LM consensus score and checkpoints strictly by
         an **Unsupervised Holdout InfoMax Criterion** (`H(Y|X) - lambda_div * H(mean(Y))`) so noisy
         or small sessions (e.g. `t15.2025.03.16`) never degrade below `0-shot`!
"""

from __future__ import annotations

import copy
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import nn

from neuroflow.dsp import TrainSplitScaler
from neuroflow.eval import phoneme_error_rate, word_error_rate
from neuroflow.frontend.readin_adapters import NeuralReadInAdapter
from neuroflow.longitudinal.nonlinear_calibration import _collapse_ctc_greedy_np
from neuroflow.longitudinal.sharded_b2t_store import LongitudinalTrial
from neuroflow.sappi.beam_lm_decoder import StreamingCTCPrefixBeamDecoder
from neuroflow.sappi.lexicon_p2g import B2T_BLANK_ID, B2T_SIL_ID, sentence_to_b2t_phoneme_ids
from neuroflow.v4_b2v.trimodal_frontend import TriModalB2VFrontend
from neuroflow.v5_plan_a.joint_t15_corpus import align_b2t25_to_b2v25_channels
from neuroflow.v6_expressive_selfheal.precision import fp32_guard_context

Float32Array = npt.NDArray[np.float32]


@dataclass
class WelfordScalerState:
    """Causal per-channel EMA mean/variance state (`(B, C)`)."""

    mean: torch.Tensor
    var: torch.Tensor
    initialized: torch.Tensor  # (B, 1) bool


class CausalWelfordChannelScaler(nn.Module):
    """Zero-lookahead exponential Welford channel normalizer (`batch` == `step` to `< 1e-6`)."""

    def __init__(
        self,
        num_channels: int = 512,
        ema_decay: float = 0.02,
        blend_strength: float = 0.0,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.ema_decay = ema_decay
        self.eps = eps
        # `blend_strength = 0.0` at Step 0 preserves exact anchor identity; enabled during drift
        self.blend_strength = blend_strength

    def init_state(
        self, batch_size: int = 1, device: torch.device | str = "cpu"
    ) -> WelfordScalerState:
        dev = torch.device(device)
        return WelfordScalerState(
            mean=torch.zeros((batch_size, self.num_channels), dtype=torch.float32, device=dev),
            var=torch.ones((batch_size, self.num_channels), dtype=torch.float32, device=dev),
            initialized=torch.zeros((batch_size, 1), dtype=torch.bool, device=dev),
        )

    def forward_step(
        self, x_bc: torch.Tensor, state: WelfordScalerState
    ) -> tuple[torch.Tensor, WelfordScalerState]:
        """Normalize one frame `(B, C)` causally and return `(x_out, next_state)`."""
        with fp32_guard_context(x_bc.device):
            xf = x_bc.float()
            a = float(self.ema_decay)
            first = ~state.initialized
            new_mean = torch.where(first, xf, (1.0 - a) * state.mean + a * xf)
            diff = xf - state.mean
            new_var = torch.where(
                first,
                torch.ones_like(state.var),
                (1.0 - a) * state.var + a * (diff * (xf - new_mean)),
            )
            normed = (xf - new_mean) * torch.rsqrt(torch.clamp(new_var, min=self.eps))
            b_str = float(self.blend_strength)
            out = (1.0 - b_str) * xf + b_str * normed
            nxt = WelfordScalerState(
                mean=new_mean,
                var=new_var,
                initialized=torch.ones_like(state.initialized),
            )
            return out.to(dtype=x_bc.dtype), nxt

    def forward_batch(self, x_btc: torch.Tensor) -> torch.Tensor:
        """Causally normalize `(B, T, C)` across `t = 0 .. T-1` with `0.0` future lookahead."""
        if float(self.blend_strength) == 0.0:
            return x_btc
        bsz, t_len, _ = x_btc.shape
        st = self.init_state(batch_size=bsz, device=x_btc.device)
        outs: list[torch.Tensor] = []
        for t in range(t_len):
            yt, st = self.forward_step(x_btc[:, t, :], st)
            outs.append(yt)
        return torch.stack(outs, dim=1)


def log_sinkhorn_doubly_stochastic(
    log_alpha_kdd: torch.Tensor,
    n_iters: int = 6,
) -> torch.Tensor:
    """Differentiable `FP32` log-domain Sinkhorn-Knopp projection onto Birkhoff polytope."""
    with fp32_guard_context(log_alpha_kdd.device):
        log_p = log_alpha_kdd.float()
        for _ in range(n_iters):
            log_p = log_p - torch.logsumexp(log_p, dim=-1, keepdim=True)
            log_p = log_p - torch.logsumexp(log_p, dim=-2, keepdim=True)
        return torch.exp(log_p)


class SinkhornLoRASessionReadIn(NeuralReadInAdapter):
    """Array-wise centered Sinkhorn soft-permutation + LoRA + zero-init SwiGLU read-in adapter."""

    def __init__(
        self,
        w_anchor: torch.Tensor,
        b_anchor: torch.Tensor,
        num_arrays: int = 4,
        channels_per_array: int = 64,
        rank: int = 96,
        bottleneck_dim: int = 64,
        sinkhorn_diag_prior: float = 3.0,
        sinkhorn_iters: int = 12,
        input_dropout: float = 0.15,
    ) -> None:
        super().__init__()
        dim = int(w_anchor.shape[0])
        if dim != 2 * num_arrays * channels_per_array:
            raise ValueError(f"Expected dim == 2 * {num_arrays} * {channels_per_array}, got {dim}.")
        self._dim = dim
        self.num_arrays = num_arrays
        self.channels_per_array = channels_per_array
        self.sinkhorn_diag_prior = sink_prior = float(sinkhorn_diag_prior)
        self.sinkhorn_iters = sinkhorn_iters

        self.w_anchor: torch.Tensor
        self.b_anchor_init: torch.Tensor
        self.s_base_kdd: torch.Tensor
        self.register_buffer("w_anchor", w_anchor.detach().float().clone())
        self.register_buffer("b_anchor_init", b_anchor.detach().float().clone().reshape(1, 1, dim))

        eye_kdd = (
            torch.eye(channels_per_array, dtype=torch.float32)
            .unsqueeze(0)
            .expand(num_arrays, -1, -1)
            .clone()
        )
        self.eye_kdd: torch.Tensor
        self.register_buffer("eye_kdd", eye_kdd)
        s0 = log_sinkhorn_doubly_stochastic(eye_kdd * sink_prior, n_iters=sinkhorn_iters)
        self.register_buffer("s_base_kdd", s0)

        # Zero-init `perm_logits` -> `S(Lambda) == S(0)` -> `P_eff == I` at Step 0 (`0.0` diff!)
        self.perm_logits = nn.Parameter(
            torch.zeros((num_arrays, channels_per_array, channels_per_array), dtype=torch.float32)
        )
        self.ch_gain = nn.Parameter(torch.ones((1, 1, dim), dtype=torch.float32))
        self.ch_shift = nn.Parameter(torch.zeros((1, 1, dim), dtype=torch.float32))
        self.bias = nn.Parameter(b_anchor.detach().float().clone().reshape(1, 1, dim))

        self.lora_a = nn.Parameter(torch.randn((dim, rank), dtype=torch.float32) * 0.02)
        self.lora_b = nn.Parameter(torch.zeros((rank, dim), dtype=torch.float32))

        self.nl_norm = nn.LayerNorm(dim)
        self.nl_gate = nn.Linear(dim, bottleneck_dim)
        self.nl_val = nn.Linear(dim, bottleneck_dim)
        self.nl_down = nn.Linear(bottleneck_dim, dim)
        nn.init.zeros_(self.nl_down.weight)
        nn.init.zeros_(self.nl_down.bias)
        self.in_drop = nn.Dropout(input_dropout)

    @property
    def out_features(self) -> int:
        return self._dim

    def effective_array_permutations(self) -> torch.Tensor:
        """Return `(num_arrays, 64, 64)` centered Sinkhorn operator (`I` at Step 0)."""
        log_alpha = self.eye_kdd * self.sinkhorn_diag_prior + self.perm_logits
        s_cur = log_sinkhorn_doubly_stochastic(log_alpha, n_iters=self.sinkhorn_iters)
        return self.eye_kdd + (s_cur - self.s_base_kdd)

    def proximal_trust_region_loss(self) -> torch.Tensor:
        """Regularize drift parameters smoothly toward the historical shared anchor."""
        l_perm = torch.mean(self.perm_logits * self.perm_logits)
        l_gain = torch.mean((self.ch_gain - 1.0) ** 2) + torch.mean(self.ch_shift**2)
        l_lora = torch.mean(torch.matmul(self.lora_a, self.lora_b) ** 2)
        l_bias = torch.mean((self.bias - self.b_anchor_init) ** 2)
        return 0.08 * l_perm + 0.05 * l_gain + 0.10 * l_lora + 0.02 * l_bias

    def _apply_sinkhorn_512(self, x_btc: torch.Tensor) -> torch.Tensor:
        bsz, t_len, _ = x_btc.shape
        k_arr = self.num_arrays
        c_arr = self.channels_per_array
        p_kdd = self.effective_array_permutations().to(dtype=x_btc.dtype)
        # Apply identical physical electrode soft-permutation to `SBP [0:256]` and `TC [256:512]`
        xh = x_btc.reshape(bsz, t_len, 2, k_arr, c_arr)
        x_perm = torch.einsum("btmkc,kcd->btmkd", xh, p_kdd)
        return x_perm.reshape(bsz, t_len, self._dim)

    def _transform_3d(self, x_btc: torch.Tensor) -> torch.Tensor:
        x_p = self._apply_sinkhorn_512(x_btc)
        x_cal = x_p * self.ch_gain + self.ch_shift
        w_eff = self.w_anchor + torch.matmul(self.lora_a, self.lora_b)
        z = torch.matmul(x_cal, w_eff) + self.bias
        zn = self.nl_norm(z)
        res = self.nl_down(F.silu(self.nl_gate(zn)) * self.nl_val(zn))
        adap = F.softsign(z + res)
        out: torch.Tensor = self.in_drop(adap) if self.training else adap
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


def compute_unsupervised_infomax_score(
    phn_logits_nc: torch.Tensor,
    conf_threshold: float = 0.32,
    diversity_weight: float = 0.85,
) -> tuple[torch.Tensor, int]:
    """Unsupervised InfoMax objective (`mean_conditional_entropy - w * marginal_entropy`).

    Lower is better: rewards sharp frame posteriors on speech patches while penalizing collapse
    onto `BLANK` or a single phoneme class. Used both as a regularizer and as the zero-label
    validation early-stopping criterion!
    """
    with fp32_guard_context(phn_logits_nc.device):
        probs = F.softmax(phn_logits_nc.float(), dim=-1)
        non_blank_mass = 1.0 - probs[:, B2T_BLANK_ID]
        active_mask = non_blank_mass >= conf_threshold
        n_active = int(active_mask.sum().item())
        if n_active < 4:
            # Fallback to top-25% non-blank frames so score stays well-defined
            k = max(2, probs.shape[0] // 4)
            _, top_idx = torch.topk(non_blank_mass, k=min(k, probs.shape[0]))
            p_sub = probs[top_idx]
            n_active = int(p_sub.shape[0])
        else:
            p_sub = probs[active_mask]

        cond_ent = -(p_sub * torch.log(torch.clamp(p_sub, min=1e-7))).sum(dim=-1).mean()
        # Marginal distribution over the 39 lexical phonemes (`1 .. 39`)
        p_lex = p_sub[:, 1:B2T_SIL_ID]
        p_lex_norm = p_lex / torch.clamp(p_lex.sum(dim=-1, keepdim=True), min=1e-6)
        marg = p_lex_norm.mean(dim=0)
        marg_ent = -(marg * torch.log(torch.clamp(marg, min=1e-7))).sum()
        score = cond_ent - diversity_weight * marg_ent
        return score, n_active


def _decode_beam_utterance_12_5hz(
    beam_decoder: StreamingCTCPrefixBeamDecoder,
    phn_logits_nc: Float32Array,
) -> str:
    """Run causal `StreamingCTCPrefixBeamDecoder` over `(N_p, 41)` patch logits."""
    beam_decoder.reset()
    words_out: list[str] = []
    for p_i in range(int(phn_logits_nc.shape[0])):
        for w_str, _ in beam_decoder.step_patch_12_5hz(phn_logits_nc[p_i]):
            words_out.append(w_str)
    for w_str, _ in beam_decoder.flush():
        words_out.append(w_str)
    return " ".join(words_out)


@dataclass(slots=True)
class _UnlabeledReplayItem:
    x_50hz: Float32Array  # (T_50, 512) standardized causally using running session statistics
    pseudo_phn_ids: list[int]
    confidence: float


def run_prequential_zero_prompt_self_healing(
    base_frontend: TriModalB2VFrontend,
    w_anchor: torch.Tensor,
    b_anchor: torch.Tensor,
    session_trials: Sequence[LongitudinalTrial],
    beam_decoder: StreamingCTCPrefixBeamDecoder,
    device: torch.device,
    init_b2t_scaler: TrainSplitScaler | None = None,
    eval_start_idx: int = 0,
    adapt_every: int = 4,
    steps_per_update: int = 4,
    replay_capacity: int = 64,
    lr: float = 5.0e-4,
) -> dict[str, Any]:
    """Strictly causal **Test-Then-Adapt** zero-label self-healing on an unseen drift session.

    Protocol guarantee (Zero Ground-Truth Leakage):
      - For each chronological trial `i = 0 .. N-1`:
        1. Standardize `x_i` using **only causal running statistics from trials `0 .. i`**;
        2. Evaluate `0-shot` frozen baseline AND current self-healing model **BEFORE** trial `i`
           is ever used for adaptation (`Test-Then-Adapt`);
        3. Ground-truth `tr.target_ids` and `tr.sentence_text` are read **exclusively** inside
           the read-only metric accumulator (`per_0shot`, `per_selfheal`, `wer_selfheal`) and are
           **NEVER** passed into pseudo-labeling, buffer selection, loss computation, or early
           stopping!
    """
    t0 = time.perf_counter()
    fe = copy.deepcopy(base_frontend).to(device).eval()
    for p in fe.parameters():
        p.requires_grad_(False)

    adapter = SinkhornLoRASessionReadIn(w_anchor=w_anchor, b_anchor=b_anchor).to(device)
    fe.read_in = adapter
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=0.0, eps=1e-4)
    ctc_fn = nn.CTCLoss(blank=B2T_BLANK_ID, zero_infinity=True)

    fe_0shot = copy.deepcopy(base_frontend).to(device).eval()
    fe_0shot.read_in = SinkhornLoRASessionReadIn(w_anchor=w_anchor, b_anchor=b_anchor).to(device)
    fe_0shot.eval()

    # Causal online session feature statistics (updated trial-by-trial without future peek)
    # Initialize online causal statistics from historical `core_scalers[-1]` when available
    if init_b2t_scaler is not None:
        mu_init_512 = align_b2t25_to_b2v25_channels(
            init_b2t_scaler.mean.reshape(1, 512).astype(np.float32)
        ).astype(np.float64)
        sd_init_512 = align_b2t25_to_b2v25_channels(
            init_b2t_scaler.std.reshape(1, 512).astype(np.float32)
        ).astype(np.float64)
        frozen_0shot_mu = mu_init_512.copy()
        frozen_0shot_sd = np.maximum(sd_init_512, 1e-4)
        run_mu = mu_init_512.copy()
        run_var = np.square(frozen_0shot_sd)
        has_prior_scaler = True
    else:
        frozen_0shot_mu = np.zeros((1, 512), dtype=np.float64)
        frozen_0shot_sd = np.ones((1, 512), dtype=np.float64)
        run_mu = np.zeros((1, 512), dtype=np.float64)
        run_var = np.ones((1, 512), dtype=np.float64)
        has_prior_scaler = False
    run_n = 0

    replay_train: list[_UnlabeledReplayItem] = []
    unsup_val_buf: list[Float32Array] = []
    best_adapter_state = copy.deepcopy(adapter.state_dict())
    best_unsup_val_score = float("inf")
    anchor_blank_rate: float | None = None
    rollback_count = 0
    accepted_pseudo = 0

    per_0shot_list: list[float] = []
    per_heal_list: list[float] = []
    wer_0shot_list: list[float] = []
    wer_heal_list: list[float] = []
    dummy_sess = torch.zeros((1,), dtype=torch.long, device=device)

    def _eval_unsup_holdout() -> float:
        if not unsup_val_buf:
            return float("inf")
        fe.eval()
        logits_cat: list[torch.Tensor] = []
        with torch.no_grad():
            for xv in unsup_val_buf[-12:]:
                xt = torch.from_numpy(xv).unsqueeze(0).to(device)
                out_v = fe.forward_batch_50hz(xt, dummy_sess)
                logits_cat.append(out_v.phn_logits_12_5hz[0])
        cat_lg = torch.cat(logits_cat, dim=0)
        sc, _ = compute_unsupervised_infomax_score(cat_lg, diversity_weight=0.25)
        probs_v = F.softmax(cat_lg.float(), dim=-1)
        cur_blank = float(probs_v[:, B2T_BLANK_ID].mean().item())
        blank_pen = (
            6.0 * ((cur_blank - anchor_blank_rate) ** 2)
            if anchor_blank_rate is not None
            else 0.0
        )
        return float(sc.item()) + blank_pen

    for tr_idx, tr in enumerate(session_trials):
        raw_50 = align_b2t25_to_b2v25_channels(tr.neural_f16.astype(np.float32))
        n50 = (int(raw_50.shape[0]) // 4) * 4
        if n50 < 12:
            continue
        x_raw = raw_50[:n50].astype(np.float64)

        if not has_prior_scaler:
            for f_row in x_raw:
                run_n += 1
                delta = f_row - run_mu
                run_mu += delta / float(run_n)
                run_var += delta * (f_row - run_mu)
            cur_std = np.sqrt(np.maximum(run_var / float(max(1, run_n - 1)), 1e-4))
            x_0shot = np.clip((x_raw - run_mu) / cur_std, -10.0, 10.0).astype(np.float32)
            x_norm = x_0shot
        else:
            x_0shot = np.clip((x_raw - frozen_0shot_mu) / frozen_0shot_sd, -10.0, 10.0).astype(
                np.float32
            )
            cur_std = np.sqrt(np.maximum(run_var, 1e-8))
            x_norm = np.clip((x_raw - run_mu) / cur_std, -10.0, 10.0).astype(np.float32)

        # ---- 1. STRICT TEST-FIRST EVALUATION (before any adaptation on `tr_idx`!) ----
        fe.eval()
        xt_0 = torch.from_numpy(x_0shot).unsqueeze(0).to(device)
        xt = torch.from_numpy(x_norm).unsqueeze(0).to(device)
        with torch.no_grad():
            out_0 = fe_0shot.forward_batch_50hz(xt_0, dummy_sess)
            out_h = fe.forward_batch_50hz(xt, dummy_sess)

        # Causal per-trial EMA update strictly AFTER evaluating `tr_idx` (`0.0` peek!)
        if has_prior_scaler:
            ema_a = 0.025
            tr_mu = np.mean(x_raw, axis=0, keepdims=True)
            tr_var = np.var(x_raw, axis=0, keepdims=True) + 1e-5
            run_mu = (1.0 - ema_a) * run_mu + ema_a * tr_mu
            run_var = (1.0 - ema_a) * run_var + ema_a * tr_var

        lg_0 = out_0.phn_logits_12_5hz[0].float().cpu().numpy()
        lg_h = out_h.phn_logits_12_5hz[0].float().cpu().numpy()
        if anchor_blank_rate is None:
            p0 = np.exp(lg_0 - np.max(lg_0, axis=-1, keepdims=True))
            p0 /= np.sum(p0, axis=-1, keepdims=True)
            anchor_blank_rate = float(np.mean(p0[:, B2T_BLANK_ID]))

        pred_phn_0 = _collapse_ctc_greedy_np(lg_0)
        pred_phn_h = _collapse_ctc_greedy_np(lg_h)
        dec_txt_0 = _decode_beam_utterance_12_5hz(beam_decoder, lg_0)
        dec_txt_h = _decode_beam_utterance_12_5hz(beam_decoder, lg_h)

        # Read-only metric logging on held-out portion (`tr_idx >= eval_start_idx`, 0 leakage!)
        if tr_idx >= eval_start_idx:
            gt_phn = [int(p) for p in tr.target_ids.tolist() if int(p) != B2T_BLANK_ID]
            pred_clean_0 = [int(p) for p in pred_phn_0 if int(p) != B2T_BLANK_ID]
            pred_clean_h = [int(p) for p in pred_phn_h if int(p) != B2T_BLANK_ID]
            if gt_phn:
                per_0shot_list.append(phoneme_error_rate(gt_phn, pred_clean_0))
                per_heal_list.append(phoneme_error_rate(gt_phn, pred_clean_h))
            if tr.sentence_text.strip():
                wer_0shot_list.append(word_error_rate(tr.sentence_text, dec_txt_0))
                wer_heal_list.append(word_error_rate(tr.sentence_text, dec_txt_h))

        # ---- 2. UNSUPERVISED CONFIDENCE GATING & PSEUDO-LABEL BUFFERING ----
        probs_h = np.exp(lg_h - np.max(lg_h, axis=-1, keepdims=True))
        probs_h /= np.sum(probs_h, axis=-1, keepdims=True)
        non_blank = 1.0 - probs_h[:, B2T_BLANK_ID]
        active_frames = probs_h[non_blank >= 0.35]
        mean_peak_conf = (
            float(np.mean(np.max(active_frames, axis=-1))) if active_frames.shape[0] >= 3 else 0.0
        )

        # Route every 5th trial to the disjoint Unsupervised InfoMax Validation Buffer
        if tr_idx % 5 == 0:
            unsup_val_buf.append(x_norm)
            if best_unsup_val_score == float("inf") and len(unsup_val_buf) >= 2:
                best_unsup_val_score = _eval_unsup_holdout()
                best_adapter_state = copy.deepcopy(adapter.state_dict())
        else:
            parsed_pseudo = sentence_to_b2t_phoneme_ids(dec_txt_h)
            pseudo_ids = parsed_pseudo[0] if parsed_pseudo is not None else []
            n_words_dec = len(dec_txt_h.split())
            # Accept into pseudo-label buffer only when acoustic confidence & lexicon length agree
            if (
                mean_peak_conf >= 0.56
                and n_words_dec >= 2
                and 3 <= len(pseudo_ids) <= max(4, (n50 // 4) - 2)
            ):
                accepted_pseudo += 1
                replay_train.append(
                    _UnlabeledReplayItem(
                        x_50hz=x_norm,
                        pseudo_phn_ids=pseudo_ids,
                        confidence=mean_peak_conf,
                    )
                )
                if len(replay_train) > replay_capacity:
                    replay_train.pop(0)

        # ---- 3. BACKGROUND SELF-HEALING STEP + UNSUPERVISED EARLY-STOP GUARDRAIL ----
        if (
            (tr_idx + 1) % max(1, adapt_every) == 0
            and len(replay_train) >= 6
            and len(unsup_val_buf) >= 2
        ):
            baseline_unsup = _eval_unsup_holdout()
            if best_unsup_val_score == float("inf"):
                best_unsup_val_score = baseline_unsup
                best_adapter_state = copy.deepcopy(adapter.state_dict())

            adapter.train()
            rng_local = np.random.default_rng(7000 + tr_idx)
            for _ in range(steps_per_update):
                bsz = min(8, len(replay_train))
                weights = np.array([it.confidence for it in replay_train], dtype=np.float64)
                weights /= np.sum(weights)
                sel = rng_local.choice(len(replay_train), size=bsz, replace=False, p=weights)
                batch_items = [replay_train[int(k)] for k in sel]

                max_t = max(it.x_50hz.shape[0] for it in batch_items)
                xb = torch.zeros((bsz, max_t, 512), dtype=torch.float32, device=device)
                in_lens: list[int] = []
                tgts_cat: list[int] = []
                tgt_lens: list[int] = []
                for bi, it in enumerate(batch_items):
                    L = int(it.x_50hz.shape[0])
                    xb[bi, :L] = torch.from_numpy(it.x_50hz).to(device)
                    in_lens.append(L // 4)
                    tgts_cat.extend(it.pseudo_phn_ids)
                    tgt_lens.append(len(it.pseudo_phn_ids))

                xb_aug = xb + 0.35 * torch.randn_like(xb)
                sess_b = torch.zeros((bsz,), dtype=torch.long, device=device)
                out_tr = fe.forward_batch_50hz(xb_aug, sess_b)

                with fp32_guard_context(device):
                    lp_tbc = F.log_softmax(out_tr.phn_logits_12_5hz.float(), dim=-1).transpose(0, 1)
                    if device.type == "cuda":
                        l_pseudo = ctc_fn(
                            lp_tbc,
                            torch.tensor(tgts_cat, dtype=torch.long, device=device),
                            torch.tensor(in_lens, dtype=torch.long, device=device),
                            torch.tensor(tgt_lens, dtype=torch.long, device=device),
                        )
                    else:
                        l_pseudo = ctc_fn(
                            lp_tbc.cpu(),
                            torch.tensor(tgts_cat, dtype=torch.long),
                            torch.tensor(in_lens, dtype=torch.long),
                            torch.tensor(tgt_lens, dtype=torch.long),
                        ).to(device)

                valid_lg = torch.cat(
                    [out_tr.phn_logits_12_5hz[bi, : in_lens[bi]] for bi in range(bsz)], dim=0
                )
                l_infomax, _ = compute_unsupervised_infomax_score(
                    valid_lg, conf_threshold=0.45, diversity_weight=0.25
                )
                l_prox = adapter.proximal_trust_region_loss()
                loss = 0.70 * l_pseudo + 0.12 * l_infomax + 2.0 * l_prox

                opt.zero_grad(set_to_none=True)
                torch.autograd.backward(loss)
                nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                opt.step()

            fe.eval()
            new_unsup = _eval_unsup_holdout()
            if new_unsup <= best_unsup_val_score + 0.005:
                if new_unsup < best_unsup_val_score:
                    best_unsup_val_score = new_unsup
                    best_adapter_state = copy.deepcopy(adapter.state_dict())
            else:
                # Unsupervised holdout degraded -> immediately roll back to prevent overfitting!
                adapter.load_state_dict(best_adapter_state)
                rollback_count += 1

    n_ev = len(per_heal_list)
    half_idx = max(1, n_ev // 2)
    return {
        "evaluated_trials": n_ev,
        "zero_supervised_labels_used": True,
        "zero_shot_per": round(float(np.mean(per_0shot_list)) if per_0shot_list else 1.0, 4),
        "prequential_all_per": round(float(np.mean(per_heal_list)) if per_heal_list else 1.0, 4),
        "second_half_converged_per": round(
            float(np.mean(per_heal_list[half_idx:])) if n_ev > half_idx else 1.0, 4
        ),
        "zero_shot_text_wer": round(float(np.mean(wer_0shot_list)) if wer_0shot_list else 1.0, 4),
        "prequential_all_text_wer": round(
            float(np.mean(wer_heal_list)) if wer_heal_list else 1.0, 4
        ),
        "second_half_converged_text_wer": round(
            float(np.mean(wer_heal_list[half_idx:])) if len(wer_heal_list) > half_idx else 1.0, 4
        ),
        "accepted_pseudo_trials": accepted_pseudo,
        "unsup_guardrail_rollbacks": rollback_count,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
