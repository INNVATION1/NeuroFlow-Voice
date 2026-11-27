"""Milestone F0 tests: Causal DSP equivalence, Space A (Vocos) & Space B (Mimi) Oracle checks."""

from __future__ import annotations

import time
import wave

import numpy as np
import numpy.typing as npt
import piper
import pytest
import torch
import torchaudio

from neuroflow.config import StoragePaths
from neuroflow.dsp import (
    CausalIEEGExtractor,
    CausalSpikeSmoother,
    smooth_spikes_causal,
)
from neuroflow.eval import (
    Wav2Vec2ASREvaluator,
    mel_cepstral_distortion_db,
    word_error_rate,
)
from neuroflow.vocoder import (
    MimiCodecLatentSpace,
    OrthogonalSubspaceCodecScaler,
    StreamingMimiSynthesizer,
    StreamingVocosSynthesizer,
    VocosMelSpace,
    causal_upsample_50hz_to_vocos,
)


def _synth_reference_sentence_24k(paths: StoragePaths, text: str) -> npt.NDArray[np.float32]:
    piper_model = paths.resolve_piper_dir() / "en_US-lessac-low.onnx"
    assert piper_model.exists(), f"Missing Piper reference voice at {piper_model}"
    voice = piper.PiperVoice.load(str(piper_model))
    chunks: list[bytes] = []
    sr = 16000
    for ch in voice.synthesize(text):
        sr = ch.sample_rate
        chunks.append(ch.audio_int16_bytes)
    pcm = np.frombuffer(b"".join(chunks), dtype=np.int16).astype(np.float32) / 32768.0
    wav_t = torch.as_tensor(pcm, dtype=torch.float32).unsqueeze(0)
    wav_24k = torchaudio.functional.resample(wav_t, orig_freq=sr, new_freq=24000)[0].numpy()
    out: npt.NDArray[np.float32] = np.asarray(wav_24k, dtype=np.float32)
    return out


def test_causal_spike_and_ieeg_streaming_equivalence() -> None:
    rng = np.random.default_rng(42)
    x = rng.standard_normal((80, 64)).astype(np.float32)
    batch_out = smooth_spikes_causal(x, kernel_len=5, sigma_bins=2.0)

    smoother = CausalSpikeSmoother(num_features=64, kernel_len=5, sigma_bins=2.0)
    stream_out = np.stack([smoother.step(x[t]) for t in range(80)], axis=0)
    assert float(np.max(np.abs(batch_out - stream_out))) < 1e-6

    ch_names = ["LH1", "LH2", "LH3", "RY1", "RY2"]
    raw_ieeg = rng.standard_normal((2048, len(ch_names))).astype(np.float32)
    ext_batch = CausalIEEGExtractor(ch_names)
    y_batch = ext_batch.process_chunk(raw_ieeg)

    ext_stream = CausalIEEGExtractor(ch_names)
    chunks = [raw_ieeg[i : i + 73] for i in range(0, len(raw_ieeg), 73)]
    y_stream = np.concatenate([ext_stream.process_chunk(c) for c in chunks], axis=0)
    assert y_batch.shape == y_stream.shape
    assert float(np.max(np.abs(y_batch - y_stream))) < 1e-6


def test_vocos_causal_upsample_zero_future_leakage() -> None:
    torch.manual_seed(7)
    mel_a = torch.randn(2, 20, 100)
    mel_b = mel_a.clone()
    # Perturb frames 10..19 drastically
    mel_b[:, 10:, :] += 50.0

    up_a = causal_upsample_50hz_to_vocos(mel_a)
    up_b = causal_upsample_50hz_to_vocos(mel_b)
    # Frame 9 ends at sample 10 * 480 = 4800 -> Vocos hops m where 256*m < 4800 (m = 0..18)
    safe_hops = (10 * 480) // 256
    diff = torch.max(torch.abs(up_a[:, :, :safe_hops] - up_b[:, :, :safe_hops])).item()
    assert diff == 0.0


def test_dual_spaces_oracle_intelligibility_and_streaming() -> None:
    paths = StoragePaths.resolve().ensure_dirs()
    piper_model = paths.resolve_piper_dir() / "en_US-lessac-low.onnx"
    vocos_cfg = paths.models_dir / "vocos_mel_24khz" / "config.yaml"
    vocos_bin = paths.models_dir / "vocos_mel_24khz" / "pytorch_model.bin"
    mimi_cfg = paths.models_dir / "kyutai_mimi" / "config.json"
    if not (
        piper_model.exists()
        and vocos_cfg.exists()
        and vocos_bin.exists()
        and mimi_cfg.exists()
    ):
        pytest.skip("Optional Piper, Vocos, or Mimi local weights not downloaded.")

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        sentence = "I guess I like to take care of it."
        ref_24k = _synth_reference_sentence_24k(paths, sentence)

        asr = Wav2Vec2ASREvaluator(paths=paths, device="cpu")
        ref_hyp = asr.transcribe_24k(ref_24k)
        ref_wer = word_error_rate(sentence, ref_hyp)
        assert ref_wer <= 0.25

        # --- Space A: Vocos 50 Hz Mel Space (Batch & Streaming) ---
        space_a = VocosMelSpace(paths=paths, device="cpu")
        mel_50 = space_a.encode_waveform_50hz(ref_24k)
        wav_a_batch = space_a.decode_50hz_batch(mel_50)
        mcd_a_batch = mel_cepstral_distortion_db(ref_24k, wav_a_batch)
        wer_a_batch = word_error_rate(sentence, asr.transcribe_24k(wav_a_batch))

        stream_a = StreamingVocosSynthesizer(space_a, history_vocos_frames=12)
        step_times_a: list[float] = []
        out_chunks_a: list[np.ndarray] = []
        for t in range(mel_50.shape[0]):
            t0 = time.perf_counter()
            out_chunks_a.append(stream_a.step_50hz(mel_50[t]))
            step_times_a.append((time.perf_counter() - t0) * 1000.0)
        out_chunks_a.append(stream_a.flush())
        wav_a_stream = np.concatenate(out_chunks_a, axis=0)
        wer_a_stream = word_error_rate(sentence, asr.transcribe_24k(wav_a_stream))
        p50_a_ms = float(np.median(step_times_a))

        assert mcd_a_batch < 4.5, f"Vocos batch MCD too high: {mcd_a_batch:.2f} dB"
        assert wer_a_batch <= 0.25, f"Vocos batch WER too high: {wer_a_batch:.2f}"
        assert wer_a_stream <= 0.25, f"Vocos stream WER too high: {wer_a_stream:.2f}"
        assert p50_a_ms < 12.0, f"Vocos CPU step latency too slow: {p50_a_ms:.2f} ms"

        # --- Space B: Kyutai Mimi 12.5 Hz Causal Latent Space (with Subspace Projector) ---
        space_b = MimiCodecLatentSpace(paths=paths, device="cpu", num_quantizers=16)
        zq_raw = space_b.encode_waveform_12_5hz(ref_24k, project=False)
        proj = OrthogonalSubspaceCodecScaler.fit(zq_raw, proj_dim=64)
        space_b.projector = proj
        z_proj = proj.encode(zq_raw)
        wav_b_batch = space_b.decode_12_5hz_batch(z_proj, is_projected=True)
        mcd_b_batch = mel_cepstral_distortion_db(ref_24k, wav_b_batch)
        wer_b_batch = word_error_rate(sentence, asr.transcribe_24k(wav_b_batch))

        stream_b = StreamingMimiSynthesizer(space_b, history_frames=12)
        step_times_b: list[float] = []
        out_chunks_b: list[np.ndarray] = []
        for m in range(z_proj.shape[0]):
            t0 = time.perf_counter()
            out_chunks_b.append(stream_b.step_12_5hz(z_proj[m], is_projected=True))
            step_times_b.append((time.perf_counter() - t0) * 1000.0)
        wav_b_stream = np.concatenate(out_chunks_b, axis=0)
        wer_b_stream = word_error_rate(sentence, asr.transcribe_24k(wav_b_stream))
        p50_b_ms = float(np.median(step_times_b))

        print(
            f"\n[F0 Oracle] Space A (Vocos): MCD={mcd_a_batch:.2f}dB, "
            f"WER_batch={wer_a_batch:.1%}, WER_stream={wer_a_stream:.1%}, P50={p50_a_ms:.2f}ms"
        )
        print(
            f"[F0 Oracle] Space B (Mimi 64D): EVR={proj.explained_variance_ratio:.3f}, "
            f"MCD={mcd_b_batch:.2f}dB, WER_batch={wer_b_batch:.1%}, "
            f"WER_stream={wer_b_stream:.1%}, P50={p50_b_ms:.2f}ms"
        )

        assert proj.explained_variance_ratio > 0.85
        assert mcd_b_batch < 6.0, f"Mimi batch MCD too high: {mcd_b_batch:.2f} dB"
        assert wer_b_batch <= 0.30, f"Mimi batch WER too high: {wer_b_batch:.2f}"
        assert wer_b_stream <= 0.30, f"Mimi stream WER too high: {wer_b_stream:.2f}"
        assert wave is not None
    finally:
        torch.set_num_threads(prev_threads)
