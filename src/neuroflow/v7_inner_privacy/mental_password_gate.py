"""Milestone V7-M2: `IEC 62304`-Style Hardware-State Cognitive Privacy Firewall (`v7`).

Prevents unintentional decoding of private inner monologue, mental arithmetic, or working-memory
rehearsal by placing a deterministic 4-state safety interlock (`CausalMentalPasswordGate`) directly
in front of the `SAPPI` & `MeanFlow` acoustic output bus:

  - `LOCKED`: Default safe state. Any incoming neural activity (silent counting, reading,
    or un-cued inner speech) is **hard-zeroed at bit level (`0.0` amplitude, `0.0` bits leaked)**
    unless the causal keyword spotter begins matching the user's mental passphrase prefix;
  - `UNLOCK_ARMED`: Entered when the first half of the passphrase (`"chitty chitty..."`) crosses
    `arm_llr_threshold`; returns to `LOCKED` if the full passphrase is not completed within
    `arm_window_patches`;
  - `UNLOCKED_SPEAKING`: Entered only after the full multi-syllable mental passphrase (`"chitty
    chitty bang bang"`) crosses `unlock_llr_threshold`. Streams intentional inner speech to the
    voice synthesizer until:
      1) User thinks the explicit lock phrase (`"lock voice"`), OR
      2) Continuous silence exceeds `inactivity_timeout_sec`, OR
      3) Neural amplitude saturation watchdog (`max |x| > watchdog_sigma_cap`) fires!
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import IntEnum

import numpy as np
import numpy.typing as npt
import torch

from neuroflow.sappi.lexicon_p2g import B2T_BLANK_ID, B2T_SIL_ID
from neuroflow.v7_inner_privacy.inner_lis_store import (
    PASSWORD_PHRASE,
    passphrase_to_b2t_phoneme_ids,
)

Float32Array = npt.NDArray[np.float32]


class PrivacyGateState(IntEnum):
    """Deterministic `IEC 62304`-inspired states of `CausalMentalPasswordGate`."""

    LOCKED = 0
    UNLOCK_ARMED = 1
    UNLOCKED_SPEAKING = 2


@dataclass(frozen=True, slots=True)
class MentalPasswordGateConfig:
    """Thresholds & safety watchdog timeouts for `CausalMentalPasswordGate` (`12.5 Hz` patches)."""

    passphrase: str = PASSWORD_PHRASE
    lock_phrase: str = "lock voice"
    window_patches: int = 34  # 2.72 s causal sliding alignment window (`0.0` future lookahead)
    arm_llr_threshold: float = -1.65
    unlock_llr_threshold: float = -1.35
    lock_llr_threshold: float = -1.20
    arm_timeout_patches: int = 24  # 1.92 s max gap to finish passphrase suffix
    inactivity_timeout_sec: float = 8.0
    speech_activity_floor: float = 0.22
    watchdog_sigma_cap: float = 18.0  # hardware saturation / artifact interlock


@dataclass(frozen=True, slots=True)
class PasswordGateStepResult:
    """Per-patch (`80 ms`) telemetry and hard safety mask."""

    state: PrivacyGateState
    passphrase_llr: float
    prefix_llr: float
    is_unlocked: bool
    just_unlocked: bool
    just_locked: bool
    watchdog_tripped: bool


def _ctc_subsequence_llr_window(
    log_probs_tv: Float32Array,
    target_phns: tuple[int, ...],
) -> float:
    """Compute length-normalized causal CTC forward score relative to background max path.

    Evaluates whether `target_phns` occurred as a contiguous subsequence ending near the **current**
    causal step `T-1` within `log_probs_tv` (`(T_win, 41)`), allowing free `BLANK`/`SIL` background
    absorption prior to keyword onset (`free start` in `[0 .. T-1]`) so no trial segmentation is
    required!
    """
    clean_t = [int(p) for p in target_phns if 0 < int(p) < B2T_SIL_ID]
    t_len = int(log_probs_tv.shape[0])
    u_len = len(clean_t)
    if u_len == 0 or t_len < max(3, u_len // 2):
        return -25.0

    # Expanded CTC state sequence `[BLANK, p_0, BLANK, ..., p_{U-1}, BLANK]` of length `2*U + 1`
    n_s = 2 * u_len + 1
    ext_syms = np.zeros((n_s,), dtype=np.int64)
    for i, p in enumerate(clean_t):
        ext_syms[2 * i + 1] = p

    neg_inf = -1.0e20
    dp = np.full((n_s,), neg_inf, dtype=np.float64)
    dp[0] = 0.0
    best_end_ll = neg_inf

    # Background unconstrained path log-likelihood per frame
    bg_cum = np.zeros((t_len + 1,), dtype=np.float64)
    for t in range(t_len):
        bg_cum[t + 1] = bg_cum[t] + float(np.max(log_probs_tv[t]))

    # Track best normalized LLR across free keyword start positions via rolling suffix DP
    # Vectorized over states `s = 0 .. n_s - 1`
    for t in range(t_len):
        lp_row = log_probs_tv[t].astype(np.float64)
        lp_blank_sil = float(np.logaddexp(lp_row[B2T_BLANK_ID], lp_row[B2T_SIL_ID]))

        nxt = np.full((n_s,), neg_inf, dtype=np.float64)
        # Free keyword onset at any frame `t`: background frames `0..t-1` match `bg_cum[t]`
        nxt[0] = max(dp[0] + lp_blank_sil, bg_cum[t] + lp_blank_sil)
        nxt[1] = max(
            np.logaddexp(dp[0], dp[1]) + lp_row[ext_syms[1]],
            bg_cum[t] + lp_row[ext_syms[1]],
        )

        for s in range(2, n_s):
            sym = int(ext_syms[s])
            emit_lp = lp_blank_sil if sym == B2T_BLANK_ID else float(lp_row[sym])
            stay_or_prev = np.logaddexp(dp[s], dp[s - 1])
            if sym != B2T_BLANK_ID and sym != int(ext_syms[s - 2]):
                stay_or_prev = np.logaddexp(stay_or_prev, dp[s - 2])
            nxt[s] = stay_or_prev + emit_lp
        dp = nxt

        # Check completion at latest frame `t >= t_len - 3`
        if t >= t_len - 3:
            end_score = float(np.logaddexp(dp[n_s - 1], dp[n_s - 2])) - bg_cum[t + 1]
            if end_score > best_end_ll:
                best_end_ll = end_score

    return float(best_end_ll) / float(max(1, u_len))


class CausalMentalPasswordGate:
    """Zero-lookahead `IEC 62304`-style mental password firewall & zero-bit tensor masker."""

    def __init__(self, cfg: MentalPasswordGateConfig | None = None) -> None:
        self.cfg = cfg or MentalPasswordGateConfig()
        self._pwd_phns: tuple[int, ...] = ()
        self._prefix_phns: tuple[int, ...] = ()
        self._lock_phns: tuple[int, ...] = ()
        self.set_passphrase(self.cfg.passphrase, self.cfg.lock_phrase)

        self._state: PrivacyGateState = PrivacyGateState.LOCKED
        self._lp_ring: deque[Float32Array] = deque(maxlen=max(8, self.cfg.window_patches))
        self._armed_age: int = 0
        self._quiet_patches: int = 0
        self._max_quiet_patches: int = max(4, int(round(self.cfg.inactivity_timeout_sec * 12.5)))

    @property
    def state(self) -> PrivacyGateState:
        return self._state

    @property
    def passphrase_phonemes(self) -> tuple[int, ...]:
        return self._pwd_phns

    def set_passphrase(self, passphrase: str, lock_phrase: str | None = None) -> None:
        """Hot-swap the user's mental passphrase at runtime with **zero model retraining**."""
        full_p = tuple(p for p in passphrase_to_b2t_phoneme_ids(passphrase) if 0 < p < B2T_SIL_ID)
        if len(full_p) < 2:
            raise ValueError(f"Passphrase {passphrase!r} must resolve to >= 2 ARPAbet phonemes.")
        self._pwd_phns = full_p
        half = max(2, len(full_p) // 2)
        self._prefix_phns = full_p[:half]
        lk_str = lock_phrase if lock_phrase is not None else self.cfg.lock_phrase
        self._lock_phns = tuple(
            p for p in passphrase_to_b2t_phoneme_ids(lk_str) if 0 < p < B2T_SIL_ID
        )

    def reset(self) -> None:
        self._state = PrivacyGateState.LOCKED
        self._lp_ring.clear()
        self._armed_age = 0
        self._quiet_patches = 0

    def step_patch_12_5hz(
        self,
        phn_logits_1d: Float32Array,
        max_abs_neural_sigma: float = 0.0,
    ) -> PasswordGateStepResult:
        """Advance privacy firewall by one `80 ms` (`12.5 Hz`) patch (`0.0` future lookahead)."""
        # 1. Hardware saturation / artifact interlock (`IEC 62304` fail-safe -> immediate `LOCKED`)
        if (
            not np.isfinite(max_abs_neural_sigma)
            or max_abs_neural_sigma > self.cfg.watchdog_sigma_cap
            or not np.all(np.isfinite(phn_logits_1d))
        ):
            was_open = self._state == PrivacyGateState.UNLOCKED_SPEAKING
            self.reset()
            return PasswordGateStepResult(
                state=PrivacyGateState.LOCKED,
                passphrase_llr=-25.0,
                prefix_llr=-25.0,
                is_unlocked=False,
                just_unlocked=False,
                just_locked=was_open,
                watchdog_tripped=True,
            )

        shifted = phn_logits_1d.astype(np.float64) - float(np.max(phn_logits_1d))
        lp = (shifted - float(np.log(np.sum(np.exp(shifted))))).astype(np.float32)
        self._lp_ring.append(lp)
        win_mat = np.stack(list(self._lp_ring), axis=0)

        pwd_llr = _ctc_subsequence_llr_window(win_mat, self._pwd_phns)
        pref_llr = _ctc_subsequence_llr_window(
            win_mat[-min(len(win_mat), max(6, self.cfg.window_patches // 2)) :],
            self._prefix_phns,
        )

        just_unlocked = False
        just_locked = False

        if self._state == PrivacyGateState.LOCKED:
            if pwd_llr >= self.cfg.unlock_llr_threshold:
                self._state = PrivacyGateState.UNLOCKED_SPEAKING
                self._quiet_patches = 0
                self._lp_ring.clear()
                just_unlocked = True
            elif pref_llr >= self.cfg.arm_llr_threshold:
                self._state = PrivacyGateState.UNLOCK_ARMED
                self._armed_age = 1

        elif self._state == PrivacyGateState.UNLOCK_ARMED:
            self._armed_age += 1
            if pwd_llr >= self.cfg.unlock_llr_threshold:
                self._state = PrivacyGateState.UNLOCKED_SPEAKING
                self._quiet_patches = 0
                self._lp_ring.clear()
                just_unlocked = True
            elif self._armed_age > self.cfg.arm_timeout_patches:
                self._state = PrivacyGateState.LOCKED
                self._armed_age = 0

        elif self._state == PrivacyGateState.UNLOCKED_SPEAKING:
            lock_llr = (
                _ctc_subsequence_llr_window(win_mat[-min(len(win_mat), 16) :], self._lock_phns)
                if len(self._lock_phns) >= 2
                else -25.0
            )
            probs = np.exp(lp)
            speech_mass = float(1.0 - probs[B2T_BLANK_ID] - probs[B2T_SIL_ID])
            if speech_mass < self.cfg.speech_activity_floor:
                self._quiet_patches += 1
            else:
                self._quiet_patches = 0

            if (
                lock_llr >= self.cfg.lock_llr_threshold
                or self._quiet_patches >= self._max_quiet_patches
            ):
                self._state = PrivacyGateState.LOCKED
                self._quiet_patches = 0
                self._lp_ring.clear()
                just_locked = True

        unlocked = self._state == PrivacyGateState.UNLOCKED_SPEAKING
        return PasswordGateStepResult(
            state=self._state,
            passphrase_llr=round(pwd_llr, 4),
            prefix_llr=round(pref_llr, 4),
            is_unlocked=unlocked,
            just_unlocked=just_unlocked,
            just_locked=just_locked,
            watchdog_tripped=False,
        )

    def enforce_zero_bit_sappi_mask(self, sappi_tensor: torch.Tensor) -> torch.Tensor:
        """Hard bit-level firewall: guarantees `0.0` output across all 45 dims unless UNLOCKED."""
        if self._state != PrivacyGateState.UNLOCKED_SPEAKING:
            return torch.zeros_like(sappi_tensor)
        return sappi_tensor

    def enforce_zero_bit_pcm_mask(self, pcm_24k: Float32Array) -> Float32Array:
        """Hard bit-level waveform firewall: emits exact digital zero (`0.0`) unless UNLOCKED."""
        if self._state != PrivacyGateState.UNLOCKED_SPEAKING:
            return np.zeros_like(pcm_24k)
        return pcm_24k
