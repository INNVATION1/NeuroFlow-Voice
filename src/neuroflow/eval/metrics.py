"""Evaluation metrics for streaming neural-to-voice synthesis."""

from __future__ import annotations

import math
import re
import wave
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import torch
import torchaudio
from scipy import fft, signal

from neuroflow.config import StoragePaths

Float32Array = npt.NDArray[np.float32]
Float64Array = npt.NDArray[np.float64]


def _levenshtein(seq_a: Sequence[str | int], seq_b: Sequence[str | int]) -> int:
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def phoneme_error_rate(ref_ids: Sequence[int], hyp_ids: Sequence[int]) -> float:
    if not ref_ids:
        return 0.0 if not hyp_ids else 1.0
    return float(_levenshtein(ref_ids, hyp_ids)) / float(len(ref_ids))


def _normalize_words(text: str) -> list[str]:
    cleaned = re.sub(r"[^a-z0-9'\s]+", " ", text.lower())
    return [w for w in cleaned.split() if w]


def word_error_rate(ref_text: str, hyp_text: str) -> float:
    ref_w = _normalize_words(ref_text)
    hyp_w = _normalize_words(hyp_text)
    if not ref_w:
        return 0.0 if not hyp_w else 1.0
    return float(_levenshtein(ref_w, hyp_w)) / float(len(ref_w))


def _hz_to_mel(hz: Float64Array | float) -> Float64Array | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel: Float64Array) -> Float64Array:
    out: Float64Array = 700.0 * (np.power(10.0, mel / 2595.0) - 1.0)
    return out


def _build_mel_fb_26(sr: int, n_fft: int, n_mels: int = 26) -> Float64Array:
    f_min = 60.0
    f_max = min(7600.0, 0.48 * sr)
    mels = np.linspace(float(_hz_to_mel(f_min)), float(_hz_to_mel(f_max)), n_mels + 2)
    hz_pts = _mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(np.int64)
    n_bins = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_bins), dtype=np.float64)
    for m in range(1, n_mels + 1):
        b_l, b_c, b_r = int(bins[m - 1]), int(bins[m]), int(bins[m + 1])
        if b_c > b_l:
            for k in range(b_l, b_c):
                fb[m - 1, k] = (k - b_l) / (b_c - b_l)
        if b_r > b_c:
            for k in range(b_c, b_r):
                fb[m - 1, k] = (b_r - k) / (b_r - b_c)
    return fb


def _extract_kubichek_mfcc_13(
    audio: npt.NDArray[np.floating],
    sr: int,
    target_sr: int = 16000,
) -> tuple[Float64Array, Float64Array]:
    wav = np.asarray(audio, dtype=np.float64).reshape(-1)
    if sr != target_sr and wav.size > 0:
        g = math.gcd(int(sr), int(target_sr))
        wav = signal.resample_poly(wav, target_sr // g, sr // g)
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 1e-8:
        wav = wav / peak
    win = int(0.025 * target_sr)
    hop = int(0.020 * target_sr)
    n_fft = 512
    if wav.size < win:
        wav = np.pad(wav, (0, win - wav.size))
    _, _, zxx = signal.stft(
        wav,
        fs=target_sr,
        window="hann",
        nperseg=win,
        noverlap=win - hop,
        nfft=n_fft,
        boundary=None,
        padded=False,
    )
    power = np.square(np.abs(zxx)).T
    rms_env = np.sqrt(np.mean(power, axis=-1))
    fb = _build_mel_fb_26(target_sr, n_fft, n_mels=26)
    log_mag_mel = 0.5 * np.log(np.maximum(power @ fb.T, 1e-10))
    mfcc_all = fft.dct(log_mag_mel, type=2, axis=-1, norm=None) / (2.0 * 26.0)
    return mfcc_all[:, 1:14], rms_env


def mel_cepstral_distortion_db(
    ref_wav: Float32Array,
    syn_wav: Float32Array,
    sample_rate: int = 24000,
) -> float:
    """Compute Kubichek (1993) Mel-Cepstral Distortion (MCD, dB) over active speech frames."""
    c_ref, env_ref = _extract_kubichek_mfcc_13(ref_wav, sample_rate)
    c_syn, _ = _extract_kubichek_mfcc_13(syn_wav, sample_rate)
    n = min(c_ref.shape[0], c_syn.shape[0])
    if n == 0:
        return 99.0
    c_ref = c_ref[:n]
    c_syn = c_syn[:n]
    env_ref = env_ref[:n]
    thresh = float(np.percentile(env_ref, 25)) + 0.10 * (
        float(np.percentile(env_ref, 95)) - float(np.percentile(env_ref, 25))
    )
    active = env_ref >= thresh
    if int(np.sum(active)) < 3:
        active = np.ones(n, dtype=bool)
    diff = c_ref[active] - c_syn[active]
    euc = np.sqrt(np.sum(np.square(diff), axis=-1))
    scale = (10.0 * math.sqrt(2.0)) / math.log(10.0)
    return round(float(scale * np.mean(euc)), 3)


def high_frequency_flux_sharpness(
    mel_tc: Float32Array,
    hf_start_bin: int = 50,
) -> float:
    """Measure temporal modulation sharpness in upper Mel bands (plosive/fricative crispness).

    Deterministic L1/MSE regression collapses temporal variance in upper Mel bins, yielding
    abnormally low HF temporal flux compared to ground truth and Flow Matching.
    """
    arr = np.asarray(mel_tc, dtype=np.float32)
    if arr.shape[0] < 3:
        return 0.0
    hf = arr[:, hf_start_bin:]
    delta = np.diff(hf, axis=0)
    return float(np.sqrt(np.mean(delta * delta)))


def extract_f0_and_energy_50hz(
    wav_24k: Float32Array,
    target_frames: int | None = None,
    sample_rate: int = 24000,
) -> tuple[Float32Array, Float32Array, Float32Array]:
    """Vectorized `50 Hz` `(log_f0, log_energy, vad_mask)` via batched FFT Wiener-Khinchin."""
    hop = sample_rate // 50  # 480
    win = hop * 2  # 960 (40 ms)
    arr = np.asarray(wav_24k, dtype=np.float32).reshape(-1)
    n_frames = target_frames if target_frames is not None else max(1, len(arr) // hop)
    needed = n_frames * hop + win
    if len(arr) < needed:
        arr = np.pad(arr, (0, needed - len(arr)))

    # Build (n_frames, win) strided frame matrix
    starts = (
        np.arange(n_frames, dtype=np.int64)[:, None] * hop + np.arange(win, dtype=np.int64)[None, :]
    )
    frames = arr[starts]  # (T, 960)

    rms_vals = np.sqrt(np.mean(frames * frames, axis=1) + 1e-10).astype(np.float32)
    log_energy = np.log(rms_vals + 1e-6).astype(np.float32)

    p90 = float(np.percentile(rms_vals, 90)) if n_frames > 0 else 0.01
    energy_thr = max(1e-3, 0.12 * p90)
    vad = (rms_vals >= energy_thr).astype(np.float32)

    min_lag = int(sample_rate / 400.0)
    max_lag = min(int(sample_rate / 70.0), win - 1)

    centered = frames - np.mean(frames, axis=1, keepdims=True)
    denom = np.sum(centered * centered, axis=1) + 1e-10
    # Zero-pad to 2048 for linear autocorrelation via FFT
    spec = np.fft.rfft(centered, n=2048, axis=1)
    acorr = np.fft.irfft(spec * np.conj(spec), n=2048, axis=1)[:, :win]

    search = acorr[:, min_lag:max_lag]
    f0_hz = np.zeros((n_frames,), dtype=np.float32)
    if search.shape[1] > 0:
        best_idx = np.argmax(search, axis=1)
        peak_val = search[np.arange(n_frames), best_idx]
        norm_r = peak_val / denom
        voiced_mask = (vad > 0.5) & (norm_r > 0.28)
        f0_hz[voiced_mask] = float(sample_rate) / (min_lag + best_idx[voiced_mask]).astype(
            np.float32
        )

    voiced = f0_hz > 0.0
    log_f0 = np.zeros((n_frames,), dtype=np.float32)
    if np.any(voiced):
        v_log = np.log(f0_hz[voiced])
        mu_v = float(np.mean(v_log))
        log_f0[voiced] = (v_log - mu_v).astype(np.float32)

    return log_f0, log_energy, vad


def _compact_dysarthric_pauses_24k(wav_24k: Float32Array) -> Float32Array:
    """Compact pauses > 120 ms (`6 * 20 ms`) while preserving 100% of active speech frames."""
    arr_1d = np.asarray(wav_24k, dtype=np.float32).reshape(-1)
    hop = 480
    n_f = arr_1d.size // hop
    if n_f <= 8:
        return arr_1d
    frames = arr_1d[: n_f * hop].reshape(n_f, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    act = rms >= max(float(np.max(rms)), 1e-6) * 0.04
    kept: list[Float32Array] = []
    sil_run = 0
    for idx_f in range(n_f):
        if bool(act[idx_f]):
            sil_run = 0
            kept.append(frames[idx_f])
        else:
            sil_run += 1
            if sil_run <= 6:
                kept.append(frames[idx_f])
    if len(kept) >= 4:
        return np.concatenate(kept, axis=0).astype(np.float32, copy=False)
    return arr_1d


class Wav2Vec2ASREvaluator:
    """Zero-LM acoustic microscope ASR evaluator (`WAV2VEC2_ASR_BASE_960H`)."""

    def __init__(
        self,
        paths: StoragePaths | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        resolved = (paths or StoragePaths.resolve()).ensure_dirs()
        ta_dir = resolved.models_dir / "torchaudio_hub"
        if ta_dir.exists():
            cast(Any, torch.hub).set_dir(str(ta_dir))
        self.device = torch.device(device)
        bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
        self._sr = bundle.sample_rate  # 16000
        self._labels = bundle.get_labels()
        self._model = bundle.get_model().eval().to(self.device)

    @torch.inference_mode()
    def transcribe_24k(self, wav_24k: Float32Array) -> str:
        arr_1d = np.asarray(wav_24k, dtype=np.float32).reshape(-1)
        if arr_1d.size < 800:
            return ""
        peak = float(np.max(np.abs(arr_1d)))
        if peak < 1e-4:
            return ""
        arr_1d = _compact_dysarthric_pauses_24k(arr_1d)
        arr = ((arr_1d / float(np.max(np.abs(arr_1d)))) * 0.85).reshape(1, -1)
        w_t = torch.as_tensor(arr, dtype=torch.float32, device=self.device)
        w_16k = torchaudio.functional.resample(w_t, orig_freq=24000, new_freq=self._sr)
        emissions, _ = self._model(w_16k)
        pred_ids = torch.argmax(emissions[0], dim=-1).cpu().tolist()
        chars: list[str] = []
        prev = -1
        for idx in pred_ids:
            if idx != prev and idx != 0:
                tok = self._labels[idx]
                chars.append(" " if tok == "|" else tok)
            prev = idx
        return "".join(chars).strip()


class WhisperASREvaluator:
    """Modern blind conversational ASR judge (`openai/whisper-small.en` via `transformers`).

    Strictly excluded from all acoustic training gradients so `Whisper WER` serves as a clean,
    modern, anti-metric-gaming intelligibility benchmark alongside zero-LM `Wav2Vec2-CTC`.
    """

    def __init__(
        self,
        paths: StoragePaths | None = None,
        device: str | torch.device = "cpu",
        model_id: str = "openai/whisper-small.en",
        local_files_only: bool = False,
    ) -> None:
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        resolved = (paths or StoragePaths.resolve()).ensure_dirs()
        self.device = torch.device(device)
        self.model_id = model_id
        self._sr = 16000

        local_dir = resolved.models_dir / model_id.replace("/", "__")
        src = str(local_dir) if (local_dir / "config.json").exists() else model_id
        cache_dir = str(resolved.models_dir / "hf_cache")
        self._processor: Any = WhisperProcessor.from_pretrained(
            src, cache_dir=cache_dir, local_files_only=local_files_only
        )
        self._model: Any = (
            WhisperForConditionalGeneration.from_pretrained(
                src, cache_dir=cache_dir, local_files_only=local_files_only
            )
            .eval()
            .to(self.device)
        )
        for p in self._model.parameters():
            p.requires_grad_(False)

    @torch.inference_mode()
    def transcribe_24k(self, wav_24k: Float32Array) -> str:
        arr_1d = np.asarray(wav_24k, dtype=np.float32).reshape(-1)
        if arr_1d.size < 800:
            return ""
        peak = float(np.max(np.abs(arr_1d)))
        if peak < 1e-4:
            return ""
        arr_1d = _compact_dysarthric_pauses_24k(arr_1d)
        arr = ((arr_1d / float(np.max(np.abs(arr_1d)))) * 0.85).reshape(1, -1)
        w_t = torch.as_tensor(arr, dtype=torch.float32, device="cpu")
        w_16k = torchaudio.functional.resample(w_t, orig_freq=24000, new_freq=self._sr)[0].numpy()
        inputs = self._processor(w_16k, sampling_rate=self._sr, return_tensors="pt")
        feats = inputs.input_features.to(self.device)
        gen_ids = self._model.generate(
            feats,
            do_sample=False,
            num_beams=1,
            max_new_tokens=96,
        )
        decoded: list[str] = self._processor.batch_decode(gen_ids, skip_special_tokens=True)
        return decoded[0].strip() if decoded else ""


class DualASREvaluator:
    """Paired blind ASR judge: modern `Whisper` + zero-LM `Wav2Vec2-CTC` acoustic microscope."""

    def __init__(
        self,
        paths: StoragePaths | None = None,
        device: str | torch.device = "cpu",
        whisper_model_id: str = "openai/whisper-small.en",
        enable_whisper: bool = True,
    ) -> None:
        self.wav2vec2 = Wav2Vec2ASREvaluator(paths=paths, device=device)
        self.whisper: WhisperASREvaluator | None = None
        self.whisper_error: str | None = None
        if enable_whisper:
            try:
                self.whisper = WhisperASREvaluator(
                    paths=paths, device=device, model_id=whisper_model_id
                )
            except Exception as exc:  # noqa: BLE001
                self.whisper = None
                self.whisper_error = str(exc)

    @property
    def has_whisper(self) -> bool:
        return self.whisper is not None

    def transcribe_both_24k(self, wav_24k: Float32Array) -> tuple[str, str | None]:
        """Return `(wav2vec2_transcript, whisper_transcript_or_none)`."""
        w2v_txt = self.wav2vec2.transcribe_24k(wav_24k)
        wh_txt = self.whisper.transcribe_24k(wav_24k) if self.whisper is not None else None
        return w2v_txt, wh_txt


def save_wav_24k(path: Path, wav_24k: Float32Array, sample_rate: int = 24000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(wav_24k, dtype=np.float32), -0.999, 0.999)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
