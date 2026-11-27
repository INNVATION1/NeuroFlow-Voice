"""Subject-Agnostic Phonetic-Prosodic Interface (`SAPPI`, 45D) for Dual-Clock Brain-to-Voice.

Layout of each `45`-dim `SAPPI` frame vector:
  - `[0:41]`: Sustained phoneme posterior `s_t` over `41` B2T ARPAbet classes (`0=BLANK, 40=SIL`).
  - `[41]`: Causal phoneme dwell timer `tanh(dwell_frames / 8.0)` in `[0, 1)`.
  - `[42]`: Speaker-normalized pitch contour `delta_log_f0` in `[-3.5, 3.5]`.
  - `[43]`: Normalized log-energy `norm_energy` in `[-5.0, 5.0]`.
  - `[44]`: Voice activity probability `vad_prob` in `[0.0, 1.0]`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from neuroflow.sappi.beam_lm_decoder import StreamingCTCPrefixBeamDecoder
    from neuroflow.sappi.prosody_predictor import CausalSAPPIProsodyPredictor

from neuroflow.sappi.lexicon_p2g import (
    B2T_BLANK_ID,
    B2T_NUM_PHONEMES,
    B2T_SIL_ID,
    PHONEME_STR_TO_B2T_ID,
    STOP_B2T_IDS,
    VOWEL_B2T_IDS,
    StreamingLexiconSnapper,
    canonical_phoneme_frames_50hz,
)
from neuroflow.vocoder import MIMI_NEURAL_STRIDE

VOICELESS_B2T_IDS: frozenset[int] = frozenset(
    PHONEME_STR_TO_B2T_ID[p] for p in ("CH", "F", "HH", "K", "P", "S", "SH", "T", "TH")
)

Float32Array = npt.NDArray[np.float32]
Int64Array = npt.NDArray[np.int64]

SAPPI_PHONEME_DIM: int = B2T_NUM_PHONEMES  # 41
SAPPI_DIM: int = SAPPI_PHONEME_DIM + 4  # 45


def pool_sappi_50hz_to_12_5hz_torch(sappi_btc: torch.Tensor) -> torch.Tensor:
    """Causally pool `50 Hz` `(B, T_50, 45)` into `12.5 Hz` `(B, T_50 // 4, 45)`."""
    bsz, t_50, dim = sappi_btc.shape
    n_p = t_50 // MIMI_NEURAL_STRIDE
    if n_p == 0:
        return torch.zeros((bsz, 0, dim), dtype=sappi_btc.dtype, device=sappi_btc.device)
    trimmed = sappi_btc[:, : n_p * MIMI_NEURAL_STRIDE, :]
    return trimmed.reshape(bsz, n_p, MIMI_NEURAL_STRIDE, dim).mean(dim=2)


def sappi_from_aligned_frame_phonemes(
    frame_phn_50hz: Int64Array,
    delta_log_f0_50hz: Float32Array,
    norm_energy_50hz: Float32Array,
    vad_50hz: Float32Array,
    label_smoothing: float = 0.04,
) -> Float32Array:
    """Construct `(T_50, 45)` `SAPPI` array from frame-aligned ground-truth phonemes & prosody."""
    t_50 = int(frame_phn_50hz.shape[0])
    out = np.zeros((t_50, SAPPI_DIM), dtype=np.float32)
    if t_50 == 0:
        return out

    eps = min(max(label_smoothing, 0.0), 0.25)
    off_val = eps / float(B2T_NUM_PHONEMES - 1)
    on_val = 1.0 - eps
    out[:, :B2T_NUM_PHONEMES] = off_val
    clamped_ids = np.clip(frame_phn_50hz, 0, B2T_NUM_PHONEMES - 1)
    out[np.arange(t_50), clamped_ids] = on_val

    dwell = np.zeros((t_50,), dtype=np.float32)
    cur_dwell = 0
    prev_id = -1
    for t in range(t_50):
        pid = int(clamped_ids[t])
        if 0 < pid < B2T_SIL_ID:
            if pid == prev_id:
                cur_dwell += 1
            else:
                cur_dwell = 0
        else:
            cur_dwell = 0
        dwell[t] = float(np.tanh(float(cur_dwell) / 8.0))
        prev_id = pid

    out[:, 41] = dwell
    out[:, 42] = np.clip(delta_log_f0_50hz[:t_50], -3.5, 3.5)
    out[:, 43] = np.clip(norm_energy_50hz[:t_50], -5.0, 5.0)
    out[:, 44] = np.clip(vad_50hz[:t_50], 0.0, 1.0)
    return out


def augment_dysarthric_sappi_and_mel(
    frame_phn_50hz: Int64Array,
    delta_f0_50hz: Float32Array,
    norm_en_50hz: Float32Array,
    vad_50hz: Float32Array,
    mel_norm_50hz: Float32Array,
    silence_mel_norm_1d: Float32Array,
    rng: np.random.Generator,
) -> tuple[Float32Array, Float32Array, Float32Array]:
    """Slow-speech augmentation teaching `MeanFlow` to decay long-held stops via `dwell_timer`.

    Stretches phoneme runs by `1.4x - 2.3x`; if a stop consonant (`STOP_B2T_IDS`) exceeds
    `4` frames (`80 ms`), frames with `dwell >= 4` transition cleanly to silence/aspiration
    so slow neural motor holds never synthesize unnatural 250 ms plosive static!
    """
    t_50 = int(frame_phn_50hz.shape[0])
    if t_50 < 8:
        sap = sappi_from_aligned_frame_phonemes(
            frame_phn_50hz, delta_f0_50hz, norm_en_50hz, vad_50hz
        )
        return sap, mel_norm_50hz.copy(), vad_50hz.copy()

    phn_list: list[int] = []
    f0_list: list[float] = []
    en_list: list[float] = []
    vad_list: list[float] = []
    mel_list: list[Float32Array] = []

    t = 0
    while t < t_50:
        pid = int(frame_phn_50hz[t])
        t_end = t + 1
        while t_end < t_50 and int(frame_phn_50hz[t_end]) == pid:
            t_end += 1
        run_len = t_end - t
        mult = float(rng.uniform(1.35, 2.25))
        new_len = max(run_len, int(round(run_len * mult)))
        grid = np.linspace(t, t_end - 1, num=new_len)
        idx_src = np.round(grid).astype(np.int64)

        for local_k, src_i in enumerate(idx_src):
            si = int(src_i)
            phn_list.append(pid)
            if pid in STOP_B2T_IDS and local_k >= 4:
                # Plosive burst already released -> decay smoothly to quiet aspiration
                f0_list.append(0.0)
                en_list.append(-2.0)
                vad_list.append(0.05)
                mel_list.append(silence_mel_norm_1d)
            else:
                f0_list.append(float(delta_f0_50hz[si]))
                en_list.append(float(norm_en_50hz[si]))
                vad_list.append(float(vad_50hz[si]))
                mel_list.append(mel_norm_50hz[si])
        t = t_end

    # Trim to exact multiple of 4 frames
    n4 = (len(phn_list) // MIMI_NEURAL_STRIDE) * MIMI_NEURAL_STRIDE
    phn_arr = np.asarray(phn_list[:n4], dtype=np.int64)
    f0_arr = np.asarray(f0_list[:n4], dtype=np.float32)
    en_arr = np.asarray(en_list[:n4], dtype=np.float32)
    vad_arr = np.asarray(vad_list[:n4], dtype=np.float32)
    mel_arr = np.stack(mel_list[:n4], axis=0).astype(np.float32)
    sap_arr = sappi_from_aligned_frame_phonemes(phn_arr, f0_arr, en_arr, vad_arr)
    return sap_arr, mel_arr, vad_arr


@dataclass
class FrameSyncSAPPIState:
    """Streaming state for Mode S1 (`20 ms` direct frame-synchronous `SAPPI`)."""

    s_prev: torch.Tensor  # (B, 41) sustained phoneme simplex
    active_s_50: torch.Tensor  # (B, 41) latest completed patch s_m
    prev_argmax: torch.Tensor  # (B,) int64
    dwell_count: torch.Tensor  # (B,) float32
    frame_idx: int
    buf_4: list[torch.Tensor]


class FrameSyncSAPPIStream:
    """Mode S1: Zero-lookahead `20 ms` (`50 Hz`) `Frontend -> SAPPI` streaming bridge."""

    def init_state(
        self, batch_size: int = 1, device: torch.device | str = "cpu"
    ) -> FrameSyncSAPPIState:
        dev = torch.device(device)
        s0 = torch.zeros((batch_size, B2T_NUM_PHONEMES), dtype=torch.float32, device=dev)
        s0[:, B2T_BLANK_ID] = 1.0
        return FrameSyncSAPPIState(
            s_prev=s0.clone(),
            active_s_50=s0.clone(),
            prev_argmax=torch.full((batch_size,), -1, dtype=torch.long, device=dev),
            dwell_count=torch.zeros((batch_size,), dtype=torch.float32, device=dev),
            frame_idx=0,
            buf_4=[],
        )

    def forward_batch(
        self,
        phn_logits_12_5hz: torch.Tensor,
        prosody_raw_50hz: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Batch causal conversion `(B, T//4, 41)` + `(B, T, 3)` -> `(sappi_50, sappi_12)`."""
        bsz, t_50, _ = prosody_raw_50hz.shape
        dev = prosody_raw_50hz.device
        dtype = prosody_raw_50hz.dtype
        probs_12 = F.softmax(phn_logits_12_5hz, dim=-1)
        n_p = probs_12.shape[1]

        s_cur = torch.zeros((bsz, B2T_NUM_PHONEMES), dtype=dtype, device=dev)
        s_cur[:, B2T_BLANK_ID] = 1.0
        s_patches: list[torch.Tensor] = []
        for m in range(n_p):
            pm = probs_12[:, m, :]
            p_blank = pm[:, 0:1]
            s_cur = (1.0 - p_blank) * pm + p_blank * s_cur
            s_patches.append(s_cur)

        init_s = torch.zeros((bsz, 1, B2T_NUM_PHONEMES), dtype=dtype, device=dev)
        init_s[:, 0, B2T_BLANK_ID] = 1.0
        if s_patches:
            padded_s = torch.cat([init_s, torch.stack(s_patches, dim=1)], dim=1)
        else:
            padded_s = init_s

        t_idx = torch.arange(t_50, device=dev)
        lookup = torch.clamp((t_idx + 1) // MIMI_NEURAL_STRIDE, min=0, max=n_p)
        s_50 = padded_s[:, lookup, :]  # (B, T_50, 41)

        argmax_bt = torch.argmax(s_50, dim=-1)  # (B, T_50)
        dwell_bt = torch.zeros((bsz, t_50), dtype=dtype, device=dev)
        cur_dw = torch.zeros((bsz,), dtype=dtype, device=dev)
        prev_am = torch.full((bsz,), -1, dtype=torch.long, device=dev)
        for t in range(t_50):
            am = argmax_bt[:, t]
            is_speech = (am > 0) & (am < B2T_SIL_ID)
            same = am == prev_am
            cur_dw = torch.where(
                is_speech,
                torch.where(same, cur_dw + 1.0, torch.zeros_like(cur_dw)),
                torch.zeros_like(cur_dw),
            )
            dwell_bt[:, t] = torch.tanh(cur_dw / 8.0)
            prev_am = am

        f0_en = torch.clamp(prosody_raw_50hz[..., :2], -4.5, 4.5)
        vad_p = torch.sigmoid(prosody_raw_50hz[..., 2:3])
        sappi_50 = torch.cat([s_50, dwell_bt.unsqueeze(-1), f0_en, vad_p], dim=-1)
        sappi_12 = pool_sappi_50hz_to_12_5hz_torch(sappi_50)
        return sappi_50, sappi_12

    @torch.inference_mode()
    def step(
        self,
        phn_logits_bd: torch.Tensor,
        prosody_raw_b3: torch.Tensor,
        state: FrameSyncSAPPIState,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Single `20 ms` frame step matching `forward_batch` to `< 1e-6`."""
        if (state.frame_idx + 1) % MIMI_NEURAL_STRIDE == 0:
            pm = F.softmax(phn_logits_bd, dim=-1)
            p_blank = pm[:, 0:1]
            state.s_prev = (1.0 - p_blank) * pm + p_blank * state.s_prev
            state.active_s_50 = state.s_prev

        am = torch.argmax(state.active_s_50, dim=-1)
        is_speech = (am > 0) & (am < B2T_SIL_ID)
        same = am == state.prev_argmax
        state.dwell_count = torch.where(
            is_speech,
            torch.where(same, state.dwell_count + 1.0, torch.zeros_like(state.dwell_count)),
            torch.zeros_like(state.dwell_count),
        )
        state.prev_argmax = am
        dwell_1 = torch.tanh(state.dwell_count / 8.0).unsqueeze(-1)
        f0_en = torch.clamp(prosody_raw_b3[:, :2], -4.5, 4.5)
        vad_p = torch.sigmoid(prosody_raw_b3[:, 2:3])
        sappi_1 = torch.cat([state.active_s_50, dwell_1, f0_en, vad_p], dim=-1)  # (B, 45)

        state.buf_4.append(sappi_1)
        sappi_12_out: torch.Tensor | None = None
        if (state.frame_idx + 1) % MIMI_NEURAL_STRIDE == 0:
            sappi_12_out = torch.stack(state.buf_4, dim=1).mean(dim=1)
            state.buf_4.clear()
        state.frame_idx += 1
        return sappi_1, sappi_12_out


@dataclass(frozen=True, slots=True)
class WordCommitChunk:
    """Canonical-pace micro-chunk emitted at a `WORD_SIL` boundary in Mode S2."""

    word_text: str
    phoneme_ids: tuple[int, ...]
    sappi_50hz: Float32Array  # (T_chunk_50, 45), exact multiple of 4 frames
    sappi_12_5hz: Float32Array  # (T_chunk_50 // 4, 45)


class WordCommitSAPPIStream:
    """Mode S2: Causal Word-Boundary Canonical-Pace `SAPPI` Emitter (`~160 ms` chunking).

    Eliminates 35-WPM dysarthric plosive stretching by committing each neural word burst
    at `WORD_SIL (40)` with canonical ~145-WPM phoneme durations modulated by the user's
    decoded brain `F0` and `Energy` contour. Supports both `use_lexicon=False` (pure zero-LM
    neural phonemes) and `use_lexicon=True` (zero-leakage CMUdict + train bigram snapback).
    """

    def __init__(
        self,
        lexicon: StreamingLexiconSnapper | None = None,
        use_lexicon: bool = False,
        prosody_predictor: CausalSAPPIProsodyPredictor | None = None,
        beam_decoder: StreamingCTCPrefixBeamDecoder | None = None,
        label_smoothing: float = 0.04,
    ) -> None:
        self.lexicon = lexicon
        self.use_lexicon = use_lexicon and (lexicon is not None)
        self.prosody_predictor = prosody_predictor
        self.beam_decoder = beam_decoder
        self.label_smoothing = label_smoothing
        self.reset()

    def reset(self) -> None:
        self._frame_idx = 0
        self._patch_log_probs: list[Float32Array] = []
        self._raw_greedy_ids: list[int] = []
        self._last_patch_id = B2T_BLANK_ID
        self._f0_vals: list[float] = []
        self._en_vals: list[float] = []
        self._prev_word = "<s>"
        self._prev_pron: tuple[int, ...] = ()
        self._quiet_patches = 0
        self._sil_patches = 0
        self._emitted_any = False
        if self.beam_decoder is not None:
            self.beam_decoder.reset()

    def _build_chunk_from_phonemes(
        self,
        word_str: str,
        phn_ids: Sequence[int],
        mean_f0: float,
        mean_en: float,
        is_final: bool = False,
    ) -> WordCommitChunk | None:
        clean_p = [int(p) for p in phn_ids if 0 < int(p) < B2T_SIL_ID]
        if not clean_p:
            return None
        if self.prosody_predictor is not None:
            first_word = not self._emitted_any
            self._emitted_any = True
            sap_50_p, sap_12_p = self.prosody_predictor.synthesize_word_sappi(
                clean_p,
                mean_f0=mean_f0,
                mean_en=mean_en,
                prepend_lead_in=first_word,
                is_final=is_final,
                label_smoothing=min(self.label_smoothing, 0.02),
            )
            return WordCommitChunk(
                word_text=word_str,
                phoneme_ids=tuple(clean_p),
                sappi_50hz=sap_50_p,
                sappi_12_5hz=sap_12_p,
            )
        frames_phn: list[int] = []
        f0_list: list[float] = []
        en_list: list[float] = []
        vad_list: list[float] = []

        # Prepend 4-frame causal lead-in on first word of stream to match training onset
        if not self._emitted_any:
            self._emitted_any = True
            frames_phn.extend([B2T_BLANK_ID] * MIMI_NEURAL_STRIDE)
            f0_list.extend([0.0] * MIMI_NEURAL_STRIDE)
            en_list.extend([-1.8] * MIMI_NEURAL_STRIDE)
            vad_list.extend([0.0] * MIMI_NEURAL_STRIDE)

        f0_c = float(np.clip(mean_f0 * 0.35, -0.35, 0.35))
        en_delta = float(np.clip((mean_en - 0.5) * 0.25, -0.20, 0.25))
        for pid in clean_p:
            dur = canonical_phoneme_frames_50hz(pid)
            if len(clean_p) == 1:
                # Single-phoneme function words ("I", "a") stay crisp (~100 ms, never over-held)
                dur = min(dur, 5)
            frames_phn.extend([pid] * dur)
            if pid in VOWEL_B2T_IDS:
                f0_list.extend([f0_c] * dur)
                en_list.extend([0.75 + en_delta] * dur)
                vad_list.extend([1.0] * dur)
            elif pid in STOP_B2T_IDS:
                # Realistic closure (-0.55) -> burst (-0.05) with vad=1.0 (matches LibriTTS-R!)
                f0_list.extend([0.0] * dur)
                en_list.extend([-0.55] + [-0.05] * (dur - 1))
                vad_list.extend([1.0] * dur)
            elif pid in VOICELESS_B2T_IDS:
                f0_list.extend([0.0] * dur)
                en_list.extend([-0.05] * dur)
                vad_list.extend([1.0] * dur)
            else:
                f0_list.extend([f0_c * 0.7] * dur)
                en_list.extend([0.55 + en_delta] * dur)
                vad_list.extend([1.0] * dur)

        # Short 2-frame (40 ms) inter-word separation; 5-frame tail release on final flush
        min_sil = 5 if is_final else 2
        frames_phn.extend([B2T_SIL_ID] * min_sil)
        f0_list.extend([0.0] * min_sil)
        en_list.extend([-1.35] * min_sil)
        vad_list.extend([0.0] * min_sil)

        phn_arr = np.asarray(frames_phn, dtype=np.int64)
        f0_arr = np.asarray(f0_list, dtype=np.float32)
        en_arr = np.asarray(en_list, dtype=np.float32)
        vad_arr = np.asarray(vad_list, dtype=np.float32)
        sap_50 = sappi_from_aligned_frame_phonemes(
            phn_arr, f0_arr, en_arr, vad_arr, label_smoothing=self.label_smoothing
        )
        rem_12 = sap_50.shape[0] % MIMI_NEURAL_STRIDE
        sap_for_12 = (
            np.pad(sap_50, ((0, MIMI_NEURAL_STRIDE - rem_12), (0, 0)), mode="edge")
            if rem_12 != 0
            else sap_50
        )
        sap_12 = sap_for_12.reshape(
            sap_for_12.shape[0] // MIMI_NEURAL_STRIDE, MIMI_NEURAL_STRIDE, SAPPI_DIM
        ).mean(axis=1)
        return WordCommitChunk(
            word_text=word_str,
            phoneme_ids=tuple(clean_p),
            sappi_50hz=sap_50,
            sappi_12_5hz=sap_12.astype(np.float32),
        )

    def _commit_active_buffer(self, is_final: bool = False) -> WordCommitChunk | None:
        if not self._raw_greedy_ids or not self._patch_log_probs:
            self._patch_log_probs.clear()
            self._raw_greedy_ids.clear()
            self._f0_vals.clear()
            self._en_vals.clear()
            self._quiet_patches = 0
            self._sil_patches = 0
            return None

        lp_mat = np.stack(self._patch_log_probs, axis=0)
        mean_f0 = float(np.mean(self._f0_vals)) if self._f0_vals else 0.0
        mean_en = float(np.mean(self._en_vals)) if self._en_vals else 0.65

        if self.use_lexicon and self.lexicon is not None:
            w_str, snapped_ids = self.lexicon.snap_word_segment(
                lp_mat,
                self._raw_greedy_ids,
                prev_word=self._prev_word,
                prev_pron=self._prev_pron,
            )
            use_ids: Sequence[int] = snapped_ids if snapped_ids else self._raw_greedy_ids
            if w_str:
                self._prev_word = w_str
                self._prev_pron = tuple(use_ids)
        else:
            w_str = ""
            use_ids = list(self._raw_greedy_ids)

        self._patch_log_probs.clear()
        self._raw_greedy_ids.clear()
        self._f0_vals.clear()
        self._en_vals.clear()
        self._quiet_patches = 0
        self._sil_patches = 0
        return self._build_chunk_from_phonemes(
            w_str, use_ids, mean_f0, mean_en, is_final=is_final
        )

    def _build_multi_word_chunk(
        self,
        committed: Sequence[tuple[str, tuple[int, ...]]],
        mean_f0: float,
        mean_en: float,
        is_final: bool = False,
    ) -> WordCommitChunk | None:
        sub_chunks: list[WordCommitChunk] = []
        for idx_w, (w_str, pron) in enumerate(committed):
            ch = self._build_chunk_from_phonemes(
                w_str,
                pron,
                mean_f0,
                mean_en,
                is_final=(is_final and idx_w == len(committed) - 1),
            )
            if ch is not None:
                sub_chunks.append(ch)
        if not sub_chunks:
            return None
        if len(sub_chunks) == 1:
            return sub_chunks[0]
        sap_50 = np.concatenate([c.sappi_50hz for c in sub_chunks], axis=0)
        rem_12 = sap_50.shape[0] % MIMI_NEURAL_STRIDE
        sap_pad = (
            np.pad(sap_50, ((0, MIMI_NEURAL_STRIDE - rem_12), (0, 0)), mode="edge")
            if rem_12 != 0
            else sap_50
        )
        sap_12 = sap_pad.reshape(
            sap_pad.shape[0] // MIMI_NEURAL_STRIDE, MIMI_NEURAL_STRIDE, SAPPI_DIM
        ).mean(axis=1)
        return WordCommitChunk(
            word_text=" ".join(c.word_text for c in sub_chunks if c.word_text),
            phoneme_ids=tuple(p for c in sub_chunks for p in c.phoneme_ids),
            sappi_50hz=sap_50,
            sappi_12_5hz=sap_12.astype(np.float32),
        )

    def step_50hz(
        self,
        phn_logits_1d: Float32Array,
        prosody_raw_3d: Float32Array,
    ) -> WordCommitChunk | None:
        """Ingest one `20 ms` frontend output; emit `WordCommitChunk` when a word boundary hits."""
        emitted: WordCommitChunk | None = None
        vad_p = 1.0 / (1.0 + float(np.exp(-float(prosody_raw_3d[2]))))

        if self.beam_decoder is not None:
            if vad_p >= 0.35:
                self._f0_vals.append(float(prosody_raw_3d[0]))
                self._en_vals.append(float(prosody_raw_3d[1]))
            if (self._frame_idx + 1) % MIMI_NEURAL_STRIDE == 0:
                committed = self.beam_decoder.step_patch_12_5hz(phn_logits_1d)
                if committed:
                    mean_f0 = float(np.mean(self._f0_vals[-32:])) if self._f0_vals else 0.0
                    mean_en = float(np.mean(self._en_vals[-32:])) if self._en_vals else 0.65
                    self._f0_vals.clear()
                    self._en_vals.clear()
                    emitted = self._build_multi_word_chunk(
                        committed, mean_f0, mean_en, is_final=False
                    )
            self._frame_idx += 1
            return emitted

        if vad_p >= 0.35 or self._raw_greedy_ids:
            self._f0_vals.append(float(prosody_raw_3d[0]))
            self._en_vals.append(float(prosody_raw_3d[1]))

        if (self._frame_idx + 1) % MIMI_NEURAL_STRIDE == 0:
            shifted = phn_logits_1d.astype(np.float64) - float(np.max(phn_logits_1d))
            exp_p = np.exp(shifted)
            lp = (shifted - np.log(np.sum(exp_p))).astype(np.float32)
            pred_id = int(np.argmax(lp))

            if pred_id == B2T_SIL_ID:
                if self._raw_greedy_ids:
                    self._sil_patches += 1
                    has_vowel = any(pid in VOWEL_B2T_IDS for pid in self._raw_greedy_ids)
                    # Commit immediately once word has a vowel; hold lone stop onset 1 patch
                    if has_vowel or self._sil_patches >= 2:
                        emitted = self._commit_active_buffer(is_final=False)
                self._last_patch_id = B2T_SIL_ID
            elif pred_id == B2T_BLANK_ID:
                if self._raw_greedy_ids:
                    self._patch_log_probs.append(lp)
                    self._quiet_patches += 1
                    if self._quiet_patches >= 5:
                        emitted = self._commit_active_buffer(is_final=False)
                self._last_patch_id = B2T_BLANK_ID
            else:
                self._quiet_patches = 0
                self._sil_patches = 0
                self._patch_log_probs.append(lp)
                if pred_id != self._last_patch_id:
                    self._raw_greedy_ids.append(pred_id)
                self._last_patch_id = pred_id

        self._frame_idx += 1
        return emitted

    def flush(self) -> WordCommitChunk | None:
        if self.beam_decoder is not None:
            committed = self.beam_decoder.flush()
            if not committed:
                self._f0_vals.clear()
                self._en_vals.clear()
                return None
            mean_f0 = float(np.mean(self._f0_vals[-32:])) if self._f0_vals else 0.0
            mean_en = float(np.mean(self._en_vals[-32:])) if self._en_vals else 0.65
            self._f0_vals.clear()
            self._en_vals.clear()
            return self._build_multi_word_chunk(committed, mean_f0, mean_en, is_final=True)
        return self._commit_active_buffer(is_final=True)
