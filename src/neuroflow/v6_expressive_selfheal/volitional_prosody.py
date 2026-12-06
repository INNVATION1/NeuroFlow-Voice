"""Milestone V6-M2: Volitional Prosody Residual Bridge & 3-Pitch Melody Quantizer.

Decouples studio-canonical word prosody `p_canon = [delta_log_f0, norm_energy, vad]` (predicted
from phonemes by `CausalSAPPIProsodyPredictor`) from the user's real-time neural paralinguistic
intent `p_neu` (`100 Hz / 50 Hz` motor-cortex pitch, word emphasis, and 3-note melody targets):

    delta_vol_t = clip(p_neu_t - ema_baseline_t - gamma_base * p_canon_t, -tau_max, tau_max)
    alpha_t     = sigmoid(CausalTapNet([h_50hz_t, |delta_vol_t|, vad_neu_t]))
    p_out_t     = p_canon_t + alpha_t * (beta * delta_vol_t)

Key guarantees:
  1. **Step-0 Studio Identity (`max_abs_diff < 1e-6`)**: Output residual scale `beta_raw` can be
     initialized near zero (`zero_init_residual=True`) or gated cleanly so neutral declarative
     sentences preserve `< 10%` `Mode S2` studio `Whisper WER`.
  2. **Strict Zero Future Lookahead (`0.0`)**: Uses MPS/CUDA gradient-safe pure `F.linear` causal
     shifted taps (`_CausalTapBlock`) and causal voiced-only EMA baseline tracking; `forward_batch`
     and `forward_step` match to `< 1e-5`.
  3. **3-Pitch Melody Singing Mode**: Quantizes/anchors continuous neural F0 into `{Low, Mid, High}`
     musical semitone targets (`[-4.0, 0.0, +4.0]` semitones -> `delta_log_f0` space) with smooth
     causal portamento.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import nn

from neuroflow.sappi.interface import SAPPI_DIM
from neuroflow.sappi.prosody_predictor import _CausalTapBlock

Float32Array = npt.NDArray[np.float32]
Int64Array = npt.NDArray[np.int64]

# Default 3-pitch musical targets in speaker-normalized `delta_log_f0` units (~ -4, 0, +4 semitones)
MELODY_SEMITONE_TARGETS: tuple[float, float, float] = (-1.35, 0.0, 1.35)


@dataclass(frozen=True, slots=True)
class VolitionalProsodyConfig:
    """Hyperparameters for `VolitionalProsodyResidualBridge`."""

    cond_dim: int = 384
    hidden_dim: int = 128
    dilations: tuple[int, ...] = (1, 2, 4)
    ema_alpha: float = 0.04
    voiced_threshold: float = 0.45
    max_f0_residual: float = 2.40
    max_energy_residual: float = 2.20
    melody_portamento_alpha: float = 0.35
    zero_init_residual: bool = True


@dataclass
class VolitionalProsodyState:
    """Per-stream causal state for `50 Hz` (`20 ms`) single-frame execution."""

    tap_hists: list[torch.Tensor]  # per `_CausalTapBlock`: (B, 2*d, hidden_dim)
    ema_f0: torch.Tensor  # (B, 1)
    ema_en: torch.Tensor  # (B, 1)
    ema_initialized: torch.Tensor  # (B, 1) bool
    melody_smooth_f0: torch.Tensor  # (B, 1)


class VolitionalProsodyResidualBridge(nn.Module):
    """Strictly causal `50 Hz` neural paralinguistic residual injector on `45D SAPPI`."""

    def __init__(self, cfg: VolitionalProsodyConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or VolitionalProsodyConfig()
        c = self.cfg
        in_dim = c.cond_dim + 8  # h_50hz + p_canon(3) + p_neu(3) + delta_vol(2)
        self.in_proj = nn.Linear(in_dim, c.hidden_dim)
        self.blocks = nn.ModuleList(
            [_CausalTapBlock(c.hidden_dim, dilation=d) for d in c.dilations]
        )
        self.out_norm = nn.LayerNorm(c.hidden_dim)
        # Outputs `[gate_f0_logit, gate_en_logit, delta_f0_refine, delta_en_refine]`
        self.head = nn.Linear(c.hidden_dim, 4)
        # Melody 3-pitch classifier head (`Low=0, Mid=1, High=2`) from `50 Hz` contextual state
        self.melody_head = nn.Linear(c.hidden_dim, 3)

        # Learnable per-channel gain scales (`[f0, energy]`)
        self.beta_f0 = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.beta_en = nn.Parameter(torch.tensor(0.85, dtype=torch.float32))
        self.gamma_base = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))

        if c.zero_init_residual:
            nn.init.zeros_(self.head.weight)
            # Bias `-4.0` on gates + `0.0` on refinements -> near-zero initial perturbation
            with torch.no_grad():
                self.head.bias.copy_(torch.tensor([-4.0, -4.0, 0.0, 0.0], dtype=torch.float32))
                self.beta_f0.fill_(0.0)
                self.beta_en.fill_(0.0)

    def init_state(
        self, batch_size: int = 1, device: torch.device | str = "cpu"
    ) -> VolitionalProsodyState:
        dev = torch.device(device)
        hists = [
            torch.zeros((batch_size, 2 * d, self.cfg.hidden_dim), dtype=torch.float32, device=dev)
            for d in self.cfg.dilations
        ]
        return VolitionalProsodyState(
            tap_hists=hists,
            ema_f0=torch.zeros((batch_size, 1), dtype=torch.float32, device=dev),
            ema_en=torch.zeros((batch_size, 1), dtype=torch.float32, device=dev),
            ema_initialized=torch.zeros((batch_size, 1), dtype=torch.bool, device=dev),
            melody_smooth_f0=torch.zeros((batch_size, 1), dtype=torch.float32, device=dev),
        )

    def _compute_causal_ema_batch(
        self,
        f0_neu_bt1: torch.Tensor,
        en_neu_bt1: torch.Tensor,
        vad_prob_bt1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Causally track per-utterance speaker/session baseline F0 & energy on voiced frames."""
        bsz, t_len, _ = f0_neu_bt1.shape
        dev = f0_neu_bt1.device
        dt = f0_neu_bt1.dtype
        ema_f0 = torch.zeros((bsz, 1), dtype=dt, device=dev)
        ema_en = torch.zeros((bsz, 1), dtype=dt, device=dev)
        init_mask = torch.zeros((bsz, 1), dtype=torch.bool, device=dev)

        f0_list: list[torch.Tensor] = []
        en_list: list[torch.Tensor] = []
        alpha = float(self.cfg.ema_alpha)
        v_thr = float(self.cfg.voiced_threshold)

        for t in range(t_len):
            f_cur = f0_neu_bt1[:, t, :]
            e_cur = en_neu_bt1[:, t, :]
            voiced = vad_prob_bt1[:, t, :] >= v_thr

            first_hit = voiced & (~init_mask)
            ema_f0 = torch.where(
                first_hit,
                f_cur,
                torch.where(voiced, (1.0 - alpha) * ema_f0 + alpha * f_cur, ema_f0),
            )
            ema_en = torch.where(
                first_hit,
                e_cur,
                torch.where(voiced, (1.0 - alpha) * ema_en + alpha * e_cur, ema_en),
            )
            init_mask = init_mask | voiced
            f0_list.append(ema_f0)
            en_list.append(ema_en)

        return torch.stack(f0_list, dim=1), torch.stack(en_list, dim=1)

    def forward_batch(
        self,
        sappi_canon_bt45: torch.Tensor,
        h_50hz_btd: torch.Tensor,
        prosody_neu_bt3: torch.Tensor,
        melody_mode: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Causally inject volitional prosody into `(B, T_50, 45)` `SAPPI`.

        Returns:
            - `sappi_expressive_bt45`: `(B, T_50, 45)` updated `SAPPI` tensor;
            - `gate_alpha_bt2`: `(B, T_50, 2)` `[alpha_f0, alpha_energy]` in `[0, 1]`;
            - `melody_logits_bt3`: `(B, T_50, 3)` 3-pitch class logits (`Low / Mid / High`).
        """
        if sappi_canon_bt45.shape[-1] != SAPPI_DIM:
            raise ValueError(f"Expected 45D SAPPI, got {sappi_canon_bt45.shape}")

        p_canon = sappi_canon_bt45[:, :, 42:45]
        f0_neu = prosody_neu_bt3[:, :, 0:1]
        en_neu = prosody_neu_bt3[:, :, 1:2]
        vad_neu = torch.sigmoid(prosody_neu_bt3[:, :, 2:3])

        ema_f0, ema_en = self._compute_causal_ema_batch(f0_neu, en_neu, vad_neu)
        gb = torch.clamp(self.gamma_base, 0.0, 1.0)
        d_f0_raw = torch.clamp(
            (f0_neu - ema_f0) - gb * p_canon[:, :, 0:1],
            -self.cfg.max_f0_residual,
            self.cfg.max_f0_residual,
        )
        d_en_raw = torch.clamp(
            (en_neu - ema_en) - gb * p_canon[:, :, 1:2],
            -self.cfg.max_energy_residual,
            self.cfg.max_energy_residual,
        )

        feats = torch.cat(
            [h_50hz_btd, p_canon, f0_neu, en_neu, vad_neu, d_f0_raw, d_en_raw],
            dim=-1,
        )
        h = self.in_proj(feats)
        for blk in self.blocks:
            h = blk(h)
        h_norm = self.out_norm(h)
        raw_out = self.head(h_norm)
        melody_logits = self.melody_head(h_norm)

        alpha_f0 = torch.sigmoid(raw_out[:, :, 0:1])
        alpha_en = torch.sigmoid(raw_out[:, :, 1:2])
        ref_f0 = torch.tanh(raw_out[:, :, 2:3]) * self.cfg.max_f0_residual
        ref_en = torch.tanh(raw_out[:, :, 3:4]) * self.cfg.max_energy_residual

        eff_df0 = 0.65 * d_f0_raw + 0.35 * ref_f0
        eff_den = 0.65 * d_en_raw + 0.35 * ref_en

        new_f0 = p_canon[:, :, 0:1] + alpha_f0 * (self.beta_f0 * eff_df0)
        new_en = p_canon[:, :, 1:2] + alpha_en * (self.beta_en * eff_den)

        if melody_mode:
            targets = torch.tensor(
                MELODY_SEMITONE_TARGETS, dtype=h_norm.dtype, device=h_norm.device
            ).view(1, 1, 3)
            mel_probs = F.softmax(melody_logits, dim=-1)
            mel_tgt_f0 = (mel_probs * targets).sum(dim=-1, keepdim=True)
            # Causal exponential portamento across frames for smooth singing glides
            p_alpha = float(self.cfg.melody_portamento_alpha)
            sm = torch.zeros((h_norm.shape[0], 1), dtype=h_norm.dtype, device=h_norm.device)
            mel_seq: list[torch.Tensor] = []
            for t in range(h_norm.shape[1]):
                sm = (1.0 - p_alpha) * sm + p_alpha * mel_tgt_f0[:, t, :]
                mel_seq.append(sm)
            new_f0 = torch.stack(mel_seq, dim=1)

        new_f0 = torch.clamp(new_f0, -3.5, 3.5)
        new_en = torch.clamp(new_en, -5.0, 5.0)
        sappi_out = torch.cat(
            [sappi_canon_bt45[:, :, :42], new_f0, new_en, sappi_canon_bt45[:, :, 44:45]],
            dim=-1,
        )
        gates = torch.cat([alpha_f0, alpha_en], dim=-1)
        return sappi_out, gates, melody_logits

    def forward_step(
        self,
        sappi_canon_b1_45: torch.Tensor,
        h_50hz_b1d: torch.Tensor,
        prosody_neu_b1_3: torch.Tensor,
        state: VolitionalProsodyState,
        melody_mode: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, VolitionalProsodyState]:
        """Single `20 ms` (`50 Hz`) causal step matching `forward_batch` to `< 1e-5`."""
        p_canon = sappi_canon_b1_45[:, :, 42:45]
        f0_cur = prosody_neu_b1_3[:, 0, 0:1]
        en_cur = prosody_neu_b1_3[:, 0, 1:2]
        vad_cur = torch.sigmoid(prosody_neu_b1_3[:, 0, 2:3])

        alpha = float(self.cfg.ema_alpha)
        voiced = vad_cur >= float(self.cfg.voiced_threshold)
        first_hit = voiced & (~state.ema_initialized)

        ema_f0 = torch.where(
            first_hit,
            f0_cur,
            torch.where(voiced, (1.0 - alpha) * state.ema_f0 + alpha * f0_cur, state.ema_f0),
        )
        ema_en = torch.where(
            first_hit,
            en_cur,
            torch.where(voiced, (1.0 - alpha) * state.ema_en + alpha * en_cur, state.ema_en),
        )
        ema_init = state.ema_initialized | voiced

        gb = torch.clamp(self.gamma_base, 0.0, 1.0)
        d_f0_raw = torch.clamp(
            (f0_cur.unsqueeze(1) - ema_f0.unsqueeze(1)) - gb * p_canon[:, :, 0:1],
            -self.cfg.max_f0_residual,
            self.cfg.max_f0_residual,
        )
        d_en_raw = torch.clamp(
            (en_cur.unsqueeze(1) - ema_en.unsqueeze(1)) - gb * p_canon[:, :, 1:2],
            -self.cfg.max_energy_residual,
            self.cfg.max_energy_residual,
        )

        feats = torch.cat(
            [
                h_50hz_b1d,
                p_canon,
                f0_cur.unsqueeze(1),
                en_cur.unsqueeze(1),
                vad_cur.unsqueeze(1),
                d_f0_raw,
                d_en_raw,
            ],
            dim=-1,
        )
        h = self.in_proj(feats)
        new_hists: list[torch.Tensor] = []
        for idx, blk_mod in enumerate(self.blocks):
            assert isinstance(blk_mod, _CausalTapBlock)
            h, nh = blk_mod.forward_chunk_stateful(h, state.tap_hists[idx])
            new_hists.append(nh)

        h_norm = self.out_norm(h)
        raw_out = self.head(h_norm)
        melody_logits = self.melody_head(h_norm)

        alpha_f0 = torch.sigmoid(raw_out[:, :, 0:1])
        alpha_en = torch.sigmoid(raw_out[:, :, 1:2])
        ref_f0 = torch.tanh(raw_out[:, :, 2:3]) * self.cfg.max_f0_residual
        ref_en = torch.tanh(raw_out[:, :, 3:4]) * self.cfg.max_energy_residual

        eff_df0 = 0.65 * d_f0_raw + 0.35 * ref_f0
        eff_den = 0.65 * d_en_raw + 0.35 * ref_en

        new_f0 = p_canon[:, :, 0:1] + alpha_f0 * (self.beta_f0 * eff_df0)
        new_en = p_canon[:, :, 1:2] + alpha_en * (self.beta_en * eff_den)

        mel_sm = state.melody_smooth_f0
        if melody_mode:
            targets = torch.tensor(
                MELODY_SEMITONE_TARGETS, dtype=h_norm.dtype, device=h_norm.device
            ).view(1, 1, 3)
            mel_probs = F.softmax(melody_logits, dim=-1)
            mel_tgt_f0 = (mel_probs * targets).sum(dim=-1)  # (B, 1)
            p_alpha = float(self.cfg.melody_portamento_alpha)
            mel_sm = (1.0 - p_alpha) * mel_sm + p_alpha * mel_tgt_f0
            new_f0 = mel_sm.unsqueeze(1)

        new_f0 = torch.clamp(new_f0, -3.5, 3.5)
        new_en = torch.clamp(new_en, -5.0, 5.0)
        sappi_out = torch.cat(
            [sappi_canon_b1_45[:, :, :42], new_f0, new_en, sappi_canon_b1_45[:, :, 44:45]],
            dim=-1,
        )
        gates = torch.cat([alpha_f0, alpha_en], dim=-1)
        next_state = VolitionalProsodyState(
            tap_hists=new_hists,
            ema_f0=ema_f0,
            ema_en=ema_en,
            ema_initialized=ema_init,
            melody_smooth_f0=mel_sm,
        )
        return sappi_out, gates, melody_logits, next_state


def extract_waveform_f0_and_energy_50hz(
    wav_24k: Float32Array,
    sample_rate: int = 24000,
    hop_samples: int = 480,
) -> tuple[Float32Array, Float32Array, Float32Array]:
    """Independent acoustic prosody estimator (`F0_Hz`, `log_RMS`, `voiced`) on synthesized audio.

    Uses normalized time-domain autocorrelation over `75–360 Hz` so paralinguistic evaluation
    (question vs. statement rising F0 slope, word-stress peak location, and 3-pitch melody `r`)
    measures actual synthesized waveform acoustics rather than internal `SAPPI` latents.
    """
    sig = np.asarray(wav_24k, dtype=np.float64).reshape(-1)
    win = hop_samples * 2  # 40 ms analysis window
    if sig.size < win:
        z = np.zeros((1,), dtype=np.float32)
        return z, z.copy(), z.copy()

    n_frames = max(1, (sig.size - win) // hop_samples + 1)
    min_lag = max(1, int(sample_rate / 360.0))
    max_lag = min(win - 2, int(sample_rate / 75.0))

    f0_hz = np.zeros((n_frames,), dtype=np.float32)
    log_en = np.zeros((n_frames,), dtype=np.float32)
    voiced = np.zeros((n_frames,), dtype=np.float32)

    hann = np.hanning(win)
    for i in range(n_frames):
        st = i * hop_samples
        frame = sig[st : st + win]
        rms = math.sqrt(float(np.mean(frame * frame)) + 1e-10)
        log_en[i] = float(math.log(rms + 1e-7))
        fw = (frame - np.mean(frame)) * hann
        e0 = float(np.dot(fw, fw))
        if e0 < 1e-8 or rms < 0.008:
            continue
        # FFT-based exact linear autocorrelation
        n_fft = 1 << (2 * win - 1).bit_length()
        spec = np.fft.rfft(fw, n=n_fft)
        ac = np.fft.irfft(spec * np.conj(spec), n=n_fft)[: max_lag + 1]
        ac_norm = ac[min_lag : max_lag + 1] / max(e0, 1e-12)
        best_rel = int(np.argmax(ac_norm))
        peak = float(ac_norm[best_rel])
        if peak >= 0.32:
            lag = min_lag + best_rel
            f0_hz[i] = float(sample_rate) / float(lag)
            voiced[i] = peak

    return f0_hz, log_en, voiced


def classify_question_intonation_from_f0(
    f0_hz: Float32Array,
    voiced: Float32Array,
    slope_threshold_semitones: float = 1.15,
) -> tuple[bool, float]:
    """Detect rising terminal intonation (`?` vs `.`) from voiced F0 contour in semitones."""
    idx = np.flatnonzero((voiced >= 0.32) & (f0_hz > 50.0))
    if idx.size < 4:
        return False, 0.0
    f_v = f0_hz[idx].astype(np.float64)
    st_v = 12.0 * np.log2(np.maximum(f_v, 50.0) / float(np.median(f_v)))
    k_tail = max(2, st_v.size // 3)
    head_mean = float(np.mean(st_v[:-k_tail]))
    tail_mean = float(np.mean(st_v[-k_tail:]))
    delta_st = tail_mean - head_mean
    return bool(delta_st >= slope_threshold_semitones), round(delta_st, 4)
