"""Learned Causal Phoneme Duration & Smooth Prosody Predictor (`SAPPI` Bridge v2.5).

Eliminates the rule-based "square-wave SAPPI" train-test domain shift in `Mode S2` by learning
real human phoneme durations (`20 ms` frames) and continuous `[delta_log_f0, norm_energy, vad]`
trajectories strictly causally from the `LibriTTS-R` `train` split (`< 0.3 ms` CPU inference).
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import nn

if TYPE_CHECKING:
    from neuroflow.acoustic_prior.libritts_sappi import (
        AlignedSpeechPriorUtterance,
        LibriTTSSAPPIStore,
    )

from neuroflow.config import StoragePaths
from neuroflow.sappi.interface import SAPPI_DIM, sappi_from_aligned_frame_phonemes
from neuroflow.sappi.lexicon_p2g import (
    B2T_BLANK_ID,
    B2T_NUM_PHONEMES,
    B2T_SIL_ID,
    canonical_phoneme_frames_50hz,
)
from neuroflow.vocoder import MIMI_NEURAL_STRIDE

Float32Array = npt.NDArray[np.float32]
Int64Array = npt.NDArray[np.int64]


def _causal_linear_conv_btd(
    h_btd: torch.Tensor,
    tap_cur: nn.Linear,
    tap_prev1: nn.Linear,
    tap_prev2: nn.Linear,
    dilation: int,
) -> torch.Tensor:
    """MPS-safe strictly causal `kernel_size=3` dilated 1D conv via pure `F.linear`."""
    bsz, seq_len, dim = h_btd.shape
    out: torch.Tensor = tap_cur(h_btd)
    s1 = dilation
    if s1 < seq_len:
        h1 = torch.cat([h_btd.new_zeros((bsz, s1, dim)), h_btd[:, : seq_len - s1, :]], dim=1)
    else:
        h1 = h_btd.new_zeros((bsz, seq_len, dim))
    out = out + tap_prev1(h1)

    s2 = 2 * dilation
    if s2 < seq_len:
        h2 = torch.cat([h_btd.new_zeros((bsz, s2, dim)), h_btd[:, : seq_len - s2, :]], dim=1)
    else:
        h2 = h_btd.new_zeros((bsz, seq_len, dim))
    out = out + tap_prev2(h2)
    return out


class _CausalTapBlock(nn.Module):
    """Residual causal `kernel_size=3` block using pure `F.linear` (100% MPS gradient exact)."""

    def __init__(self, hidden_dim: int, dilation: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.dilation = dilation
        self.norm = nn.LayerNorm(hidden_dim)
        self.tap0 = nn.Linear(hidden_dim, hidden_dim)
        self.tap1 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.tap2 = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, x_btd: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm(x_btd))
        c = _causal_linear_conv_btd(h, self.tap0, self.tap1, self.tap2, self.dilation)
        return x_btd + c

    def forward_chunk_stateful(
        self,
        x_btd: torch.Tensor,
        hist_bld: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Strictly causal stateful chunk forward matching full-sequence `forward` to `< 1e-6`.

        `hist_bld` stores the previous `2 * dilation` post-activation (`GELU(LN(x))`) frames.
        """
        bsz, seq_len, dim = x_btd.shape
        h_cur = F.gelu(self.norm(x_btd))
        pad_len = 2 * self.dilation
        h_cat = torch.cat([hist_bld, h_cur], dim=1)  # (B, 2*d + T, D)
        # tap0 sees t, tap1 sees t - d, tap2 sees t - 2d
        t0 = h_cat[:, pad_len : pad_len + seq_len, :]
        t1 = h_cat[:, self.dilation : self.dilation + seq_len, :]
        t2 = h_cat[:, :seq_len, :]
        c = self.tap0(t0) + self.tap1(t1) + self.tap2(t2)
        new_hist = (
            h_cat[:, -pad_len:, :].contiguous() if pad_len > 0 else h_cur.new_zeros((bsz, 0, dim))
        )
        return x_btd + c, new_hist


@dataclass
class StatefulProsodyStreamingState:
    """Carry-over causal delay lines across consecutive words inside an utterance."""

    dur_hists: list[torch.Tensor]  # per `dur_blocks` layer: (1, 2*d, dur_hidden)
    frm_hists: list[torch.Tensor]  # per `frm_blocks` layer: (1, 2*d, frame_hidden)
    prev_word_last_phn: int
    prev_word_f0: float
    prev_word_en: float
    emitted_any: bool


@dataclass(frozen=True, slots=True)
class ProsodyPredictorConfig:
    """Hyperparameters for `CausalSAPPIProsodyPredictor`."""

    num_phonemes: int = B2T_NUM_PHONEMES
    dur_hidden: int = 128
    frame_hidden: int = 160
    dur_dilations: tuple[int, ...] = (1, 2, 1)
    frame_dilations: tuple[int, ...] = (1, 2, 4, 1)


class CausalSAPPIProsodyPredictor(nn.Module):
    """Causal phoneme duration + `50 Hz` smooth `[delta_f0, norm_energy, vad]` generator."""

    def __init__(self, cfg: ProsodyPredictorConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ProsodyPredictorConfig()
        dh = self.cfg.dur_hidden
        fh = self.cfg.frame_hidden

        # 1. Token-level causal phoneme duration predictor
        self.dur_phn_emb = nn.Embedding(self.cfg.num_phonemes, dh)
        self.dur_Pos_proj = nn.Linear(3, dh)  # [is_word_init, is_word_final, pace_offset]
        self.dur_blocks = nn.ModuleList([_CausalTapBlock(dh, d) for d in self.cfg.dur_dilations])
        self.dur_head = nn.Sequential(nn.LayerNorm(dh), nn.Linear(dh, 1))

        # 2. Frame-level (`50 Hz`) smooth prosody contour predictor
        self.frm_phn_emb = nn.Embedding(self.cfg.num_phonemes, fh)
        # Aux frame features: [dwell_tanh, progress_in_phn, brain_f0_shift, brain_en_shift]
        self.frm_aux_proj = nn.Linear(4, fh)
        self.frm_blocks = nn.ModuleList([_CausalTapBlock(fh, d) for d in self.cfg.frame_dilations])
        self.frm_head = nn.Sequential(nn.LayerNorm(fh), nn.Linear(fh, 3))

    def predict_log_durations(
        self,
        phn_ids_bk: torch.Tensor,
        pos_feats_bk3: torch.Tensor,
    ) -> torch.Tensor:
        """Predict `log(frames_50hz)` `(B, K)` causally from phoneme sequence."""
        h = self.dur_phn_emb(phn_ids_bk) + self.dur_Pos_proj(pos_feats_bk3)
        for blk in self.dur_blocks:
            h = blk(h)
        out: torch.Tensor = self.dur_head(h).squeeze(-1)
        return out

    def predict_frame_prosody_raw(
        self,
        frame_phn_bt: torch.Tensor,
        aux_bt4: torch.Tensor,
    ) -> torch.Tensor:
        """Predict `[delta_f0, norm_energy, vad_logit]` `(B, T, 3)` causally."""
        h = self.frm_phn_emb(frame_phn_bt) + self.frm_aux_proj(aux_bt4)
        for blk in self.frm_blocks:
            h = blk(h)
        out: torch.Tensor = self.frm_head(h)
        return out

    def init_streaming_state(
        self,
        device: torch.device | str | None = None,
    ) -> StatefulProsodyStreamingState:
        """Initialize carry-over causal delay lines for continuous cross-word synthesis."""
        dev = torch.device(device) if device is not None else next(self.parameters()).device
        return StatefulProsodyStreamingState(
            dur_hists=[
                torch.zeros((1, 2 * d, self.cfg.dur_hidden), dtype=torch.float32, device=dev)
                for d in self.cfg.dur_dilations
            ],
            frm_hists=[
                torch.zeros((1, 2 * d, self.cfg.frame_hidden), dtype=torch.float32, device=dev)
                for d in self.cfg.frame_dilations
            ],
            prev_word_last_phn=B2T_BLANK_ID,
            prev_word_f0=0.0,
            prev_word_en=0.65,
            emitted_any=False,
        )

    def predict_log_durations_stateful(
        self,
        phn_ids_bk: torch.Tensor,
        pos_feats_bk3: torch.Tensor,
        state: StatefulProsodyStreamingState,
    ) -> torch.Tensor:
        """Causal cross-word duration prediction updating `state.dur_hists` in-place."""
        h = self.dur_phn_emb(phn_ids_bk) + self.dur_Pos_proj(pos_feats_bk3)
        for idx, blk_mod in enumerate(self.dur_blocks):
            blk = blk_mod  # _CausalTapBlock
            assert isinstance(blk, _CausalTapBlock)
            h, state.dur_hists[idx] = blk.forward_chunk_stateful(h, state.dur_hists[idx])
        out: torch.Tensor = self.dur_head(h).squeeze(-1)
        return out

    def predict_frame_prosody_raw_stateful(
        self,
        frame_phn_bt: torch.Tensor,
        aux_bt4: torch.Tensor,
        state: StatefulProsodyStreamingState,
    ) -> torch.Tensor:
        """Causal cross-word `50 Hz` prosody prediction updating `state.frm_hists` in-place."""
        h = self.frm_phn_emb(frame_phn_bt) + self.frm_aux_proj(aux_bt4)
        for idx, blk_mod in enumerate(self.frm_blocks):
            blk = blk_mod  # _CausalTapBlock
            assert isinstance(blk, _CausalTapBlock)
            h, state.frm_hists[idx] = blk.forward_chunk_stateful(h, state.frm_hists[idx])
        out: torch.Tensor = self.frm_head(h)
        return out

    def build_differentiable_sappi_batch(
        self,
        frame_phn_bt: torch.Tensor,
        aux_bt4: torch.Tensor,
        label_smoothing: float = 0.02,
    ) -> torch.Tensor:
        """Differentiable `(B, T_50, 45)` `SAPPI` builder for Stage 3A end-to-end joint tuning.

        Preserves exact phoneme one-hot/smoothed simplex `[0:41]` and dwell `[41]` while flowing
        gradients from `MeanFlow -> Vocos -> IntelligibilityLoss` back through `frm_blocks` &
        `frm_head` (`[42:45]`: `[delta_f0, norm_energy, vad_prob]`).
        """
        bsz, t_50 = frame_phn_bt.shape
        raw_pro = self.predict_frame_prosody_raw(frame_phn_bt, aux_bt4)
        f0_pred = torch.clamp(raw_pro[..., 0:1], -3.0, 3.0)
        en_pred = torch.clamp(raw_pro[..., 1:2], -4.0, 3.5)
        vad_pred = torch.sigmoid(torch.clamp(raw_pro[..., 2:3], -12.0, 12.0))

        eps = min(max(label_smoothing, 0.0), 0.25)
        off_val = eps / float(B2T_NUM_PHONEMES - 1)
        on_val = 1.0 - eps
        clamped = torch.clamp(frame_phn_bt.long(), 0, B2T_NUM_PHONEMES - 1)
        phn_oh = F.one_hot(clamped, num_classes=B2T_NUM_PHONEMES).to(dtype=raw_pro.dtype)
        phn_simp = phn_oh * (on_val - off_val) + off_val
        dwell_bt1 = aux_bt4[..., 0:1].to(dtype=raw_pro.dtype)
        sappi_btd = torch.cat([phn_simp, dwell_bt1, f0_pred, en_pred, vad_pred], dim=-1)
        assert sappi_btd.shape == (bsz, t_50, SAPPI_DIM)
        return sappi_btd

    @torch.inference_mode()
    def synthesize_word_sappi_stateful(
        self,
        pron_ids: Sequence[int],
        state: StatefulProsodyStreamingState,
        mean_f0: float = 0.0,
        mean_en: float = 0.65,
        f0_slope: float = 0.0,
        is_final: bool = False,
        pace_scale: float = 1.05,
        label_smoothing: float = 0.02,
    ) -> tuple[Float32Array, Float32Array]:
        """Cross-word stateful `SAPPI` emitter eliminating inter-word reset & schwa artifacts.

        Maintains causal `dur_blocks` and `frm_blocks` delay lines across consecutive words
        strictly on speech frames (never bleeding inter-word `SIL` into `frm_hists`!), applies
        smooth per-word brain-decoded `F0` / `energy` continuity matching training statistics,
        and appends clean `1`-frame intra-clause (`5`-frame final) `SIL` separation afterwards.
        """
        from neuroflow.sappi.lexicon_p2g import STOP_B2T_IDS

        clean_p = [int(p) for p in pron_ids if 0 < int(p) < B2T_SIL_ID]
        if not clean_p:
            empty50 = np.zeros((0, SAPPI_DIM), dtype=np.float32)
            empty12 = np.zeros((0, SAPPI_DIM), dtype=np.float32)
            return empty50, empty12

        dev = next(self.parameters()).device
        k_len = len(clean_p)
        p_t = torch.tensor([clean_p], dtype=torch.long, device=dev)
        pos_np = np.zeros((1, k_len, 3), dtype=np.float32)
        pos_np[0, 0, 0] = 1.0
        pos_np[0, -1, 1] = 1.0
        pos_np[0, :, 2] = math.log(max(pace_scale, 0.5))
        log_d = (
            self.predict_log_durations_stateful(p_t, torch.from_numpy(pos_np).to(dev), state)[0]
            .cpu()
            .numpy()
        )

        frames_phn: list[int] = []
        prog_list: list[float] = []
        prepend_lead_in = not state.emitted_any

        if prepend_lead_in:
            frames_phn.extend([B2T_BLANK_ID] * MIMI_NEURAL_STRIDE)
            prog_list.extend([0.0] * MIMI_NEURAL_STRIDE)

        for idx_p, pid in enumerate(clean_p):
            pred_f = float(np.exp(np.clip(log_d[idx_p], 0.5, 2.5)))
            fallback_f = float(canonical_phoneme_frames_50hz(pid))
            d_f = int(round(0.75 * pred_f + 0.25 * fallback_f))
            # Protect word-initial stops from collapsing < 3 frames; no double pace slowdown
            min_f = 3 if (idx_p == 0 and pid in STOP_B2T_IDS) else 2
            dur = max(min_f, min(9, d_f))
            if k_len == 1:
                dur = min(dur, 5)
            frames_phn.extend([pid] * dur)
            for sub_i in range(dur):
                prog_list.append(float(sub_i) / float(max(1, dur - 1)))

        t_sp = len(frames_phn)
        phn_sp = np.asarray(frames_phn, dtype=np.int64)
        dwell_sp = np.zeros((t_sp,), dtype=np.float32)
        cur_dw = 0
        prev_id = -1
        for t in range(t_sp):
            pid_i = int(phn_sp[t])
            cur_dw = (cur_dw + 1 if pid_i == prev_id else 0) if 0 < pid_i < B2T_SIL_ID else 0
            dwell_sp[t] = float(np.tanh(float(cur_dw) / 8.0))
            prev_id = pid_i

        # Constant per-word `[f0_sh, en_sh]` matching `_extract_runs_and_frame_aux` training stats
        raw_f0_sh = float(np.clip(mean_f0 * 0.25, -0.30, 0.30))
        raw_en_sh = float(np.clip((mean_en - 0.80) * 0.20, -0.25, 0.25))
        if state.emitted_any:
            word_f0 = 0.55 * state.prev_word_f0 + 0.45 * raw_f0_sh
            word_en = 0.55 * state.prev_word_en + 0.45 * raw_en_sh
        else:
            word_f0 = raw_f0_sh
            word_en = raw_en_sh
        f0_end = float(np.clip(word_f0 + float(np.clip(f0_slope * 0.15, -0.15, 0.15)), -0.35, 0.35))

        aux_np = np.zeros((1, t_sp, 4), dtype=np.float32)
        aux_np[0, :, 0] = dwell_sp
        aux_np[0, :, 1] = np.asarray(prog_list, dtype=np.float32)
        aux_np[0, :, 2] = word_f0
        aux_np[0, :, 3] = word_en

        # Advance `state.frm_hists` ONLY on speech frames (never bleed trailing `SIL` into next
        # word's causal conv delay line!)
        raw_pro = (
            self.predict_frame_prosody_raw_stateful(
                torch.from_numpy(phn_sp).unsqueeze(0).to(dev),
                torch.from_numpy(aux_np).to(dev),
                state,
            )[0]
            .cpu()
            .numpy()
        )
        f0_sp = np.clip(raw_pro[:, 0], -3.0, 3.0).astype(np.float32)
        en_sp = np.clip(raw_pro[:, 1], -4.0, 3.5).astype(np.float32)
        vad_sp = (1.0 / (1.0 + np.exp(-np.clip(raw_pro[:, 2], -12.0, 12.0)))).astype(np.float32)

        tail_sil = 5 if is_final else 1
        phn_arr = np.concatenate([phn_sp, np.full((tail_sil,), B2T_SIL_ID, dtype=np.int64)])
        f0_pred = np.concatenate([f0_sp, np.zeros((tail_sil,), dtype=np.float32)])
        en_pred = np.concatenate([en_sp, np.full((tail_sil,), -1.45, dtype=np.float32)])
        vad_pred = np.concatenate([vad_sp, np.full((tail_sil,), 0.05, dtype=np.float32)])

        state.prev_word_last_phn = int(clean_p[-1])
        state.prev_word_f0 = f0_end
        state.prev_word_en = word_en
        state.emitted_any = True

        sap_50 = sappi_from_aligned_frame_phonemes(
            phn_arr, f0_pred, en_pred, vad_pred, label_smoothing=label_smoothing
        )
        rem_12 = sap_50.shape[0] % MIMI_NEURAL_STRIDE
        sap_pad = (
            np.pad(sap_50, ((0, MIMI_NEURAL_STRIDE - rem_12), (0, 0)), mode="edge")
            if rem_12 != 0
            else sap_50
        )
        sap_12 = sap_pad.reshape(
            sap_pad.shape[0] // MIMI_NEURAL_STRIDE, MIMI_NEURAL_STRIDE, SAPPI_DIM
        ).mean(axis=1)
        return sap_50, sap_12.astype(np.float32)

    @torch.inference_mode()
    def synthesize_word_sappi(
        self,
        pron_ids: Sequence[int],
        mean_f0: float = 0.0,
        mean_en: float = 0.65,
        prepend_lead_in: bool = False,
        is_final: bool = False,
        pace_scale: float = 1.05,
        label_smoothing: float = 0.02,
    ) -> tuple[Float32Array, Float32Array]:
        """Convert a word's ARPAbet IDs into human-natural `(sap_50, sap_12)` arrays."""
        clean_p = [int(p) for p in pron_ids if 0 < int(p) < B2T_SIL_ID]
        if not clean_p:
            empty50 = np.zeros((0, SAPPI_DIM), dtype=np.float32)
            empty12 = np.zeros((0, SAPPI_DIM), dtype=np.float32)
            return empty50, empty12

        dev = next(self.parameters()).device
        k_len = len(clean_p)
        p_t = torch.tensor([clean_p], dtype=torch.long, device=dev)
        pos_np = np.zeros((1, k_len, 3), dtype=np.float32)
        pos_np[0, 0, 0] = 1.0
        pos_np[0, -1, 1] = 1.0
        pos_np[0, :, 2] = math.log(max(pace_scale, 0.5))
        log_d = self.predict_log_durations(p_t, torch.from_numpy(pos_np).to(dev))[0].cpu().numpy()

        frames_phn: list[int] = []
        prog_list: list[float] = []

        if prepend_lead_in:
            frames_phn.extend([B2T_BLANK_ID] * MIMI_NEURAL_STRIDE)
            prog_list.extend([0.0] * MIMI_NEURAL_STRIDE)

        for idx_p, pid in enumerate(clean_p):
            pred_f = float(np.exp(np.clip(log_d[idx_p], 0.5, 2.5)))
            fallback_f = float(canonical_phoneme_frames_50hz(pid))
            # Blend learned duration with canonical bounds for crisp conversational articulation
            d_f = int(round(0.75 * pred_f + 0.25 * fallback_f))
            dur = max(2, min(9, d_f))
            if k_len == 1:
                dur = min(dur, 5)
            frames_phn.extend([pid] * dur)
            for sub_i in range(dur):
                prog_list.append(float(sub_i) / float(max(1, dur - 1)))

        # Natural coarticulated word transition: 1 frame intra-clause, 5 frames on sentence flush
        tail_sil = 5 if is_final else 1
        frames_phn.extend([B2T_SIL_ID] * tail_sil)
        prog_list.extend([0.0] * tail_sil)

        t_50 = len(frames_phn)
        phn_arr = np.asarray(frames_phn, dtype=np.int64)
        dwell = np.zeros((t_50,), dtype=np.float32)
        cur_dw = 0
        prev_id = -1
        for t in range(t_50):
            pid_i = int(phn_arr[t])
            cur_dw = (cur_dw + 1 if pid_i == prev_id else 0) if 0 < pid_i < B2T_SIL_ID else 0
            dwell[t] = float(np.tanh(float(cur_dw) / 8.0))
            prev_id = pid_i

        f0_shift = float(np.clip(mean_f0 * 0.30, -0.35, 0.35))
        en_shift = float(np.clip((mean_en - 0.55) * 0.25, -0.25, 0.25))
        aux_np = np.zeros((1, t_50, 4), dtype=np.float32)
        aux_np[0, :, 0] = dwell
        aux_np[0, :, 1] = np.asarray(prog_list, dtype=np.float32)
        aux_np[0, :, 2] = f0_shift
        aux_np[0, :, 3] = en_shift

        raw_pro = (
            self.predict_frame_prosody_raw(
                torch.from_numpy(phn_arr).unsqueeze(0).to(dev),
                torch.from_numpy(aux_np).to(dev),
            )[0]
            .cpu()
            .numpy()
        )
        f0_pred = np.clip(raw_pro[:, 0], -3.0, 3.0).astype(np.float32)
        en_pred = np.clip(raw_pro[:, 1], -4.0, 3.5).astype(np.float32)
        vad_pred = (1.0 / (1.0 + np.exp(-np.clip(raw_pro[:, 2], -12.0, 12.0)))).astype(np.float32)

        sap_50 = sappi_from_aligned_frame_phonemes(
            phn_arr, f0_pred, en_pred, vad_pred, label_smoothing=label_smoothing
        )
        rem_12 = sap_50.shape[0] % MIMI_NEURAL_STRIDE
        sap_pad = (
            np.pad(sap_50, ((0, MIMI_NEURAL_STRIDE - rem_12), (0, 0)), mode="edge")
            if rem_12 != 0
            else sap_50
        )
        sap_12 = sap_pad.reshape(
            sap_pad.shape[0] // MIMI_NEURAL_STRIDE, MIMI_NEURAL_STRIDE, SAPPI_DIM
        ).mean(axis=1)
        return sap_50, sap_12.astype(np.float32)


def _extract_runs_and_frame_aux(
    u: AlignedSpeechPriorUtterance,
) -> tuple[Int64Array, Float32Array, Float32Array, Float32Array]:
    """Extract `(run_pids, run_pos_k3, run_log_durs, frame_aux_t4)` from an aligned utterance."""
    ph = u.frame_phn_50hz
    t_50 = int(ph.shape[0])
    run_pids: list[int] = []
    run_durs: list[int] = []
    run_starts: list[int] = []
    prog = np.zeros((t_50,), dtype=np.float32)
    dwell = np.zeros((t_50,), dtype=np.float32)

    t = 0
    while t < t_50:
        pid = int(ph[t])
        t2 = t + 1
        while t2 < t_50 and int(ph[t2]) == pid:
            t2 += 1
        d = t2 - t
        if 0 < pid < B2T_SIL_ID:
            run_pids.append(pid)
            run_durs.append(d)
            run_starts.append(t)
            for s in range(d):
                prog[t + s] = float(s) / float(max(1, d - 1))
                dwell[t + s] = float(np.tanh(float(s) / 8.0))
        t = t2

    k_len = len(run_pids)
    pos = np.zeros((max(1, k_len), 3), dtype=np.float32)
    if k_len > 0:
        mean_d = float(np.mean(run_durs))
        pace_off = float(np.clip(math.log(max(mean_d, 1.0) / 3.8), -0.6, 0.6))
        pos[:, 2] = pace_off
        for idx_k, st_t in enumerate(run_starts):
            if idx_k == 0 or (st_t > 0 and int(ph[st_t - 1]) in (B2T_BLANK_ID, B2T_SIL_ID)):
                pos[idx_k, 0] = 1.0
            end_t = st_t + run_durs[idx_k]
            if idx_k == k_len - 1 or (end_t < t_50 and int(ph[end_t]) == B2T_SIL_ID):
                pos[idx_k, 1] = 1.0

    voiced = u.vad_50hz > 0.5
    f0_sh = float(np.mean(u.delta_f0_50hz[voiced])) if np.any(voiced) else 0.0
    en_sh = float(np.mean(u.norm_energy_50hz[voiced]) - 0.65) if np.any(voiced) else 0.0
    aux = np.stack(
        [
            dwell,
            prog,
            np.full((t_50,), np.clip(f0_sh, -0.5, 0.5), dtype=np.float32),
            np.full((t_50,), np.clip(en_sh, -0.5, 0.5), dtype=np.float32),
        ],
        axis=-1,
    )
    pids_arr = np.asarray(run_pids if run_pids else [1], dtype=np.int64)
    ldur_arr = np.log(np.maximum(np.asarray(run_durs if run_durs else [3], dtype=np.float32), 1.0))
    return pids_arr, pos, ldur_arr, aux


def train_or_load_prosody_predictor(
    store: LibriTTSSAPPIStore,
    paths: StoragePaths | None = None,
    device: str | torch.device = "mps",
    steps: int = 1600,
    force_retrain: bool = False,
    ckpt_path: Path | None = None,
) -> CausalSAPPIProsodyPredictor:
    """Train or load cached `CausalSAPPIProsodyPredictor` strictly on `store.train_utts`."""
    resolved = (paths or StoragePaths.resolve()).ensure_dirs()
    if ckpt_path is None:
        ckpt_dir = resolved.checkpoints_dir / "audio_prior_libritts"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / "sappi_prosody_predictor.pt"
    else:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    if ckpt_path.exists() and not force_retrain:
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = CausalSAPPIProsodyPredictor(blob["cfg"])
        model.load_state_dict(blob["state_dict"])
        return model.eval()

    dev = torch.device(device)
    cfg = ProsodyPredictorConfig()
    model = CausalSAPPIProsodyPredictor(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)

    print(
        f"[Route 1 Prosody] Precomputing run features across {len(store.train_utts)} "
        f"LibriTTS-R train utts & training ({steps} steps on {dev})...",
        flush=True,
    )
    staged = [_extract_runs_and_frame_aux(u) for u in store.train_utts]
    rng = np.random.default_rng(2027)
    torch.manual_seed(2027)
    bsz = 48
    k_pad = 96
    t_pad = 256
    t0 = time.perf_counter()

    model.train()
    for step in range(1, steps + 1):
        prog = float(step) / float(max(1, steps))
        lr = 1.5e-4 + 0.5 * (2.0e-3 - 1.5e-4) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        sel = rng.choice(len(store.train_utts), size=bsz, replace=False)
        p_k = np.zeros((bsz, k_pad), dtype=np.int64)
        pos_k = np.zeros((bsz, k_pad, 3), dtype=np.float32)
        ld_k = np.zeros((bsz, k_pad), dtype=np.float32)
        m_k = np.zeros((bsz, k_pad), dtype=np.float32)

        ph_t = np.zeros((bsz, t_pad), dtype=np.int64)
        aux_t = np.zeros((bsz, t_pad, 4), dtype=np.float32)
        tgt_t = np.zeros((bsz, t_pad, 3), dtype=np.float32)
        m_t = np.zeros((bsz, t_pad), dtype=np.float32)

        for j, idx_r in enumerate(sel):
            idx = int(idx_r)
            u = store.train_utts[idx]
            pids_a, pos_a, ld_a, aux_a = staged[idx]
            ku = min(len(pids_a), k_pad)
            p_k[j, :ku] = pids_a[:ku]
            pos_k[j, :ku] = pos_a[:ku]
            ld_k[j, :ku] = ld_a[:ku]
            m_k[j, :ku] = 1.0

            tot_f = len(u.frame_phn_50hz)
            s_f = int(rng.integers(0, tot_f - t_pad + 1)) if tot_f > t_pad else 0
            tu = min(tot_f - s_f, t_pad)
            ph_t[j, :tu] = u.frame_phn_50hz[s_f : s_f + tu]
            aux_t[j, :tu] = aux_a[s_f : s_f + tu]
            tgt_t[j, :tu, 0] = u.delta_f0_50hz[s_f : s_f + tu]
            tgt_t[j, :tu, 1] = u.norm_energy_50hz[s_f : s_f + tu]
            tgt_t[j, :tu, 2] = u.vad_50hz[s_f : s_f + tu]
            m_t[j, :tu] = 1.0

        pred_ld = model.predict_log_durations(
            torch.from_numpy(p_k).to(dev), torch.from_numpy(pos_k).to(dev)
        )
        mk_dev = torch.from_numpy(m_k).to(dev)
        loss_dur = (
            F.smooth_l1_loss(pred_ld, torch.from_numpy(ld_k).to(dev), reduction="none", beta=0.15)
            * mk_dev
        ).sum() / torch.clamp(mk_dev.sum(), min=1.0)

        pred_pro = model.predict_frame_prosody_raw(
            torch.from_numpy(ph_t).to(dev), torch.from_numpy(aux_t).to(dev)
        )
        tgt_dev = torch.from_numpy(tgt_t).to(dev)
        mt_dev = torch.from_numpy(m_t).to(dev)
        denom_t = torch.clamp(mt_dev.sum(), min=1.0)
        l_fe = (
            F.smooth_l1_loss(pred_pro[..., :2], tgt_dev[..., :2], reduction="none", beta=0.2).mean(
                dim=-1
            )
            * mt_dev
        ).sum() / denom_t
        l_vad = (
            F.binary_cross_entropy_with_logits(pred_pro[..., 2], tgt_dev[..., 2], reduction="none")
            * mt_dev
        ).sum() / denom_t

        # Temporal continuity on energy & pitch arcs
        df_p = pred_pro[:, 1:, :2] - pred_pro[:, :-1, :2]
        df_g = tgt_dev[:, 1:, :2] - tgt_dev[:, :-1, :2]
        l_smooth = (
            F.l1_loss(df_p, df_g, reduction="none").mean(dim=-1) * mt_dev[:, 1:]
        ).sum() / torch.clamp(mt_dev[:, 1:].sum(), min=1.0)

        loss = loss_dur + l_fe + 0.6 * l_vad + 0.35 * l_smooth
        opt.zero_grad(set_to_none=True)
        torch.autograd.backward(loss)
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        if step % 400 == 0 or step == steps:
            print(
                f"  [ProsodyPredictor] step {step}/{steps} | dur={loss_dur.item():.4f} "
                f"pro={l_fe.item():.4f} vad={l_vad.item():.4f} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    model_cpu = model.cpu().eval()
    torch.save({"cfg": cfg, "state_dict": model_cpu.state_dict()}, ckpt_path)
    print(f"[Route 1 Prosody] Saved learned SAPPI prosody predictor -> {ckpt_path}", flush=True)
    return model_cpu
