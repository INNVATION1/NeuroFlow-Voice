"""Milestone V6-M5: Always-On Continuous Unsegmented Stream Engine & Implicit VAD State Machine.

Eliminates the laboratory trial-segmented assumption (`trial_idx` with known `Go Cue` boundaries)
by running continuously over multi-minute neural streams containing long resting silence intervals
(`2.0–8.0 s`), spontaneous baseline drift, and unprompted speech onsets.

State machine (`AlwaysOnImplicitVADMachine`, `50 Hz / 20 ms` step):
  - `IDLE`: Emits exact zero acoustic energy (`0.0` waveform amplitude) while maintaining a short
    strictly causal ring pre-buffer (`pre_roll_frames = 2` -> `40 ms` past history, `0.0 ms` future
    lookahead!) so initial stop bursts (`/p, t, k/`) are never clipped when speech begins;
  - `ACTIVE_SPEECH`: Triggered when smoothed speech probability (`1 - P(blank) - P(sil)` fused with
    `vad_prob`) crosses Schmitt high threshold `tau_on` for `onset_confirm_frames`;
  - `TRAILING_HOLD`: Holds speech state across intra-sentence dysarthric pauses until activity
    stays below Schmitt low threshold `tau_off` for `hangover_frames`, then flushes word beam &
    returns cleanly to `IDLE`.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import numpy as np
import numpy.typing as npt

from neuroflow.sappi.lexicon_p2g import B2T_BLANK_ID, B2T_SIL_ID

Float32Array = npt.NDArray[np.float32]


class AlwaysOnStage(IntEnum):
    """Discrete states of the `Always-On` Schmitt-trigger implicit speech detector."""

    IDLE = 0
    ACTIVE_SPEECH = 1
    TRAILING_HOLD = 2


@dataclass(frozen=True, slots=True)
class AlwaysOnVADConfig:
    """Configuration for `AlwaysOnImplicitVADMachine` (`50 Hz / 20 ms` frame clock)."""

    ema_alpha: float = 0.35
    tau_on: float = 0.46
    tau_off: float = 0.24
    onset_confirm_frames: int = 2
    hangover_frames: int = 16  # 320 ms hold across dysarthric intra-utterance pauses
    pre_roll_frames: int = 2  # 40 ms causal past ring buffer (0.0 ms future lookahead)
    max_active_frames: int = 900  # 18.0 s watchdog safety cap


@dataclass
class AlwaysOnStepDecision:
    """Per-frame (`20 ms`) output of `AlwaysOnImplicitVADMachine.step`."""

    stage: AlwaysOnStage
    smoothed_activity: float
    is_emitting: bool
    just_opened: bool
    just_closed_utterance: bool
    replayed_preroll_count: int


class AlwaysOnImplicitVADMachine:
    """Zero-lookahead Schmitt-trigger implicit VAD & utterance segmenter (`50 Hz`)."""

    def __init__(self, cfg: AlwaysOnVADConfig | None = None) -> None:
        self.cfg = cfg or AlwaysOnVADConfig()
        self._stage: AlwaysOnStage = AlwaysOnStage.IDLE
        self._ema_act: float = 0.0
        self._onset_hits: int = 0
        self._quiet_frames: int = 0
        self._active_len: int = 0
        self._preroll_buf: deque[Float32Array] = deque(maxlen=max(1, self.cfg.pre_roll_frames))

    @property
    def stage(self) -> AlwaysOnStage:
        return self._stage

    def reset(self) -> None:
        self._stage = AlwaysOnStage.IDLE
        self._ema_act = 0.0
        self._onset_hits = 0
        self._quiet_frames = 0
        self._active_len = 0
        self._preroll_buf.clear()

    def pop_preroll_frames(self) -> list[Float32Array]:
        """Drain buffered past `pre_roll_frames` when transitioning `IDLE -> ACTIVE_SPEECH`."""
        items = list(self._preroll_buf)
        self._preroll_buf.clear()
        return items

    def step(
        self,
        phn_probs_41: Float32Array,
        vad_prob: float,
        frame_payload: Float32Array | None = None,
    ) -> AlwaysOnStepDecision:
        """Advance state machine by one `20 ms` frame using strictly causal probabilities."""
        p_blank = float(phn_probs_41[B2T_BLANK_ID])
        p_sil = float(phn_probs_41[B2T_SIL_ID])
        p_speech_phn = max(0.0, min(1.0, 1.0 - p_blank - p_sil))
        v_clamped = max(0.0, min(1.0, float(vad_prob)))
        inst_act = 0.55 * v_clamped + 0.45 * p_speech_phn

        a = float(self.cfg.ema_alpha)
        self._ema_act = (1.0 - a) * self._ema_act + a * inst_act

        just_opened = False
        just_closed = False
        preroll_n = 0

        if self._stage == AlwaysOnStage.IDLE:
            if frame_payload is not None:
                self._preroll_buf.append(np.asarray(frame_payload, dtype=np.float32).copy())
            if self._ema_act >= self.cfg.tau_on:
                self._onset_hits += 1
                if self._onset_hits >= self.cfg.onset_confirm_frames:
                    self._stage = AlwaysOnStage.ACTIVE_SPEECH
                    self._onset_hits = 0
                    self._quiet_frames = 0
                    self._active_len = 1
                    just_opened = True
                    preroll_n = len(self._preroll_buf)
            else:
                self._onset_hits = 0

        elif self._stage == AlwaysOnStage.ACTIVE_SPEECH:
            self._active_len += 1
            if self._active_len >= self.cfg.max_active_frames:
                self._stage = AlwaysOnStage.IDLE
                self._quiet_frames = 0
                self._active_len = 0
                just_closed = True
            elif self._ema_act < self.cfg.tau_off:
                self._stage = AlwaysOnStage.TRAILING_HOLD
                self._quiet_frames = 1

        elif self._stage == AlwaysOnStage.TRAILING_HOLD:
            self._active_len += 1
            if self._ema_act >= self.cfg.tau_on:
                self._stage = AlwaysOnStage.ACTIVE_SPEECH
                self._quiet_frames = 0
            else:
                self._quiet_frames += 1
                if (
                    self._quiet_frames >= self.cfg.hangover_frames
                    or self._active_len >= self.cfg.max_active_frames
                ):
                    self._stage = AlwaysOnStage.IDLE
                    self._quiet_frames = 0
                    self._active_len = 0
                    just_closed = True

        emitting = self._stage in (AlwaysOnStage.ACTIVE_SPEECH, AlwaysOnStage.TRAILING_HOLD)
        return AlwaysOnStepDecision(
            stage=self._stage,
            smoothed_activity=round(self._ema_act, 5),
            is_emitting=emitting,
            just_opened=just_opened,
            just_closed_utterance=just_closed,
            replayed_preroll_count=preroll_n,
        )


@dataclass(frozen=True, slots=True)
class ContinuousStreamSegment:
    """Ground-truth interval inside a synthesized multi-minute `Always-On` stream."""

    is_speech: bool
    start_bin_50hz: int
    end_bin_50hz: int
    utterance_text: str


def build_continuous_always_on_neural_stream(
    utterance_arrays_50hz: Sequence[Float32Array],
    utterance_texts: Sequence[str],
    min_rest_sec: float = 2.4,
    max_rest_sec: float = 6.0,
    rest_noise_std: float = 0.22,
    seed: int = 6026,
) -> tuple[Float32Array, list[ContinuousStreamSegment]]:
    """Splice multiple unseen trials with realistic `2.4–6.0 s` resting neural intervals (`50 Hz`).

    Resting segments combine empirical pre-onset/post-offset edge baseline statistics from the
    preceding trial with slow random-walk drift + subthreshold Gaussian fluctuations so false
    triggers are tested against realistic intracortical resting noise rather than artificial zeros.
    """
    if len(utterance_arrays_50hz) != len(utterance_texts):
        raise ValueError("utterance_arrays_50hz and utterance_texts must have matching length.")
    if not utterance_arrays_50hz:
        return np.zeros((0, 512), dtype=np.float32), []

    rng = np.random.default_rng(seed)
    feat_dim = int(utterance_arrays_50hz[0].shape[1])
    chunks: list[Float32Array] = []
    segments: list[ContinuousStreamSegment] = []
    cursor = 0

    def _make_rest_chunk(n_frames_4: int, ref_arr: Float32Array) -> Float32Array:
        edge = ref_arr[: min(6, ref_arr.shape[0])].astype(np.float32)
        base_mu = np.mean(edge, axis=0, keepdims=True) * 0.25
        rw = np.cumsum(
            rng.normal(0.0, 0.003, size=(n_frames_4, 1)).astype(np.float32),
            axis=0,
        )
        white = rng.normal(0.0, rest_noise_std, size=(n_frames_4, feat_dim)).astype(np.float32)
        return (base_mu + rw + white).astype(np.float32)

    # Leading rest interval before first utterance
    lead_n = (int(round(rng.uniform(min_rest_sec, max_rest_sec) * 50.0)) // 4) * 4
    lead_n = max(60, lead_n)
    chunks.append(_make_rest_chunk(lead_n, utterance_arrays_50hz[0]))
    segments.append(
        ContinuousStreamSegment(
            is_speech=False,
            start_bin_50hz=cursor,
            end_bin_50hz=cursor + lead_n,
            utterance_text="",
        )
    )
    cursor += lead_n

    for arr_raw, txt in zip(utterance_arrays_50hz, utterance_texts, strict=True):
        n_u = (int(arr_raw.shape[0]) // 4) * 4
        if n_u < 8:
            continue
        u_chunk = np.asarray(arr_raw[:n_u], dtype=np.float32)
        chunks.append(u_chunk)
        segments.append(
            ContinuousStreamSegment(
                is_speech=True,
                start_bin_50hz=cursor,
                end_bin_50hz=cursor + n_u,
                utterance_text=str(txt),
            )
        )
        cursor += n_u

        gap_n = (int(round(rng.uniform(min_rest_sec, max_rest_sec) * 50.0)) // 4) * 4
        gap_n = max(60, gap_n)
        chunks.append(_make_rest_chunk(gap_n, u_chunk))
        segments.append(
            ContinuousStreamSegment(
                is_speech=False,
                start_bin_50hz=cursor,
                end_bin_50hz=cursor + gap_n,
                utterance_text="",
            )
        )
        cursor += gap_n

    full_stream = np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
    return full_stream, segments


def summarize_always_on_telemetry(
    decisions: Sequence[AlwaysOnStepDecision],
    segments: Sequence[ContinuousStreamSegment],
    false_words_during_rest: int = 0,
) -> dict[str, Any]:
    """Compute rest false-activation rate, speech recall, and onset capture latency."""
    n_tot = len(decisions)
    if n_tot == 0:
        return {
            "duration_minutes": 0.0,
            "rest_false_active_frame_rate": 0.0,
            "false_wake_episodes_per_10min": 0.0,
            "false_words_per_10min": 0.0,
            "speech_segment_detection_recall": 0.0,
            "onset_clipping_rate": 0.0,
        }

    emit_flags = np.array([1 if d.is_emitting else 0 for d in decisions], dtype=np.int32)
    open_flags = np.array([1 if d.just_opened else 0 for d in decisions], dtype=np.int32)
    act_vals = np.array([d.smoothed_activity for d in decisions], dtype=np.float32)
    preroll_vals = np.array([d.replayed_preroll_count for d in decisions], dtype=np.int32)

    rest_frames = 0
    rest_false_active = 0
    rest_false_episodes = 0
    speech_segs = 0
    speech_detected = 0
    onset_clipped = 0

    for seg in segments:
        s0 = max(0, min(n_tot, seg.start_bin_50hz))
        s1 = max(s0, min(n_tot, seg.end_bin_50hz))
        if s1 <= s0:
            continue
        if not seg.is_speech:
            # Exclude a small `360 ms` (`18`-frame) hangover grace zone immediately after speech end
            grace_s0 = min(s1, s0 + 18) if s0 > 0 else s0
            if s1 > grace_s0:
                rest_frames += s1 - grace_s0
                rest_false_active += int(np.sum(emit_flags[grace_s0:s1]))
                rest_false_episodes += int(np.sum(open_flags[grace_s0:s1]))
        else:
            speech_segs += 1
            seg_emit = emit_flags[s0:s1]
            if int(np.sum(seg_emit)) > 0:
                speech_detected += 1
                first_active = int(np.argmax(seg_emit > 0))
                replayed = int(preroll_vals[s0 + first_active])
                effective_start = max(0, first_active - replayed)
                seg_act = act_vals[s0:s1]
                true_onset = int(np.argmax(seg_act >= 0.25)) if np.any(seg_act >= 0.25) else 0
                if effective_start > true_onset + 4:
                    onset_clipped += 1
            else:
                onset_clipped += 1

    rest_min = max(1e-6, float(rest_frames) / (50.0 * 60.0))
    tot_min = float(n_tot) / (50.0 * 60.0)
    return {
        "duration_minutes": round(tot_min, 3),
        "rest_false_active_frame_rate": round(
            float(rest_false_active) / float(max(1, rest_frames)), 5
        ),
        "false_wake_episodes_per_10min": round(float(rest_false_episodes) * (10.0 / rest_min), 4),
        "false_words_per_10min": round(float(false_words_during_rest) * (10.0 / rest_min), 4),
        "speech_segment_detection_recall": round(
            float(speech_detected) / float(max(1, speech_segs)), 4
        ),
        "onset_clipping_rate": round(float(onset_clipped) / float(max(1, speech_segs)), 4),
    }
