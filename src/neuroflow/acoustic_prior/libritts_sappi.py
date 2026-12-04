"""Zero-leakage LibriTTS-R `50 Hz SAPPI` + Dual-Space (Vocos Mel & Kyutai Mimi) builder.

Uses locally cached `WAV2VEC2_ASR_BASE_960H` (`hop = 320 @ 16 kHz == exact 20.0 ms = 50.0 Hz`)
for monotonic character-level Viterbi word forced alignment, then partitions each word's exact
acoustic span across its CMUdict B2T ARPAbet phonemes (`1..39`, `40 = SIL`) to build:
  - `frame_phn_50hz`: `(T_50,)` int64 in `0..40`
  - `delta_log_f0_50hz`: `(T_50,)` speaker-centered pitch contour
  - `norm_energy_50hz`, `vad_50hz`: `(T_50,)`
  - `mel_norm_50hz`: `(T_50, 100)` Space A Vocos Mel (normalized strictly on train split)
  - `mimi_proj_12_5hz`: `(T_50 // 4, 64)` Space B Mimi whitened latent (optional subset)
"""

from __future__ import annotations

import gc
import json
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
import torchaudio
from torch import nn

from neuroflow.config import StoragePaths
from neuroflow.dsp import TrainSplitScaler
from neuroflow.eval import extract_f0_and_energy_50hz
from neuroflow.sappi import (
    B2T_BLANK_ID,
    B2T_NUM_PHONEMES,
    B2T_SIL_ID,
    canonical_phoneme_frames_50hz,
    sentence_to_b2t_phoneme_ids,
)
from neuroflow.vocoder import (
    MIMI_NEURAL_STRIDE,
    SAMPLES_PER_50HZ_FRAME,
    MimiCodecLatentSpace,
    OrthogonalSubspaceCodecScaler,
    VocosMelSpace,
)

Float32Array = npt.NDArray[np.float32]
Int64Array = npt.NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class AlignedSpeechPriorUtterance:
    """Single studio-clean real human utterance aligned onto the `45D SAPPI` frame grid."""

    utt_id: str
    speaker_idx: int
    text: str
    frame_phn_50hz: Int64Array  # (T_50,) in 0..40
    delta_f0_50hz: Float32Array  # (T_50,)
    norm_energy_50hz: Float32Array  # (T_50,)
    vad_50hz: Float32Array  # (T_50,)
    mel_norm_50hz: Float32Array  # (T_50, 100)
    mimi_proj_12_5hz: Float32Array | None  # (T_50 // 4, 64) when included in Mimi split


@dataclass(frozen=True, slots=True)
class LibriTTSSAPPIStore:
    """Zero-leakage `train / val / test` store for Phase 1 Audio-Prior MeanFlow pretraining."""

    num_speakers: int
    speaker_ids: tuple[str, ...]
    mel_scaler: TrainSplitScaler
    mimi_projector: OrthogonalSubspaceCodecScaler
    silence_mel_norm_1d: Float32Array
    train_utts: list[AlignedSpeechPriorUtterance]
    val_utts: list[AlignedSpeechPriorUtterance]
    test_utts: list[AlignedSpeechPriorUtterance]


def _read_wav_24k(path: Path) -> Float32Array:
    with wave.open(str(path), "rb") as wf:
        n = wf.getnframes()
        pcm = np.frombuffer(wf.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
    return pcm


def _viterbi_char_word_spans_50hz(
    char_log_probs_tc: Float32Array,
    words: list[str],
    char_to_id: dict[str, int],
    total_50hz_frames: int,
) -> list[tuple[int, int]]:
    """Monotonic character CTC Viterbi forced alignment returning `(start_50, end_50)` per word."""
    n_steps = int(char_log_probs_tc.shape[0])
    sep_id = char_to_id.get("|", 0)
    target_chars: list[int] = []
    word_char_ranges: list[tuple[int, int]] = []
    for w_idx, w in enumerate(words):
        k0 = len(target_chars)
        for ch in w.upper():
            cid = char_to_id.get(ch, -1)
            if cid > 0:
                target_chars.append(cid)
        k1 = len(target_chars)
        if k1 > k0:
            word_char_ranges.append((k0, k1))
        else:
            word_char_ranges.append((k0, k0))
        if w_idx + 1 < len(words) and sep_id > 0:
            target_chars.append(sep_id)

    if n_steps < 4 or not target_chars:
        step = max(2, total_50hz_frames // max(1, len(words)))
        return [(i * step, min(total_50hz_frames, (i + 1) * step)) for i in range(len(words))]

    ext_arr = np.array([0] + [x for c in target_chars for x in (c, 0)], dtype=np.int64)
    n_ext = len(ext_arr)
    can_skip = np.zeros((n_ext,), dtype=bool)
    if n_ext >= 3:
        can_skip[2:] = (ext_arr[2:] != 0) & (ext_arr[2:] != ext_arr[:-2])

    neg_inf = -1e18
    dp = np.full((n_steps, n_ext), neg_inf, dtype=np.float64)
    bp = np.zeros((n_steps, n_ext), dtype=np.int32)
    s_idx = np.arange(n_ext, dtype=np.int32)
    lp_e = char_log_probs_tc[:, ext_arr].astype(np.float64)

    dp[0, 0] = lp_e[0, 0]
    if n_ext > 1:
        dp[0, 1] = lp_e[0, 1]
        bp[0, 1] = 1

    for t in range(1, n_steps):
        prev = dp[t - 1].copy()
        best = s_idx.copy()
        c1 = np.full_like(prev, neg_inf)
        c1[1:] = dp[t - 1, :-1]
        m1 = c1 > prev
        prev = np.where(m1, c1, prev)
        best = np.where(m1, s_idx - 1, best)
        if n_ext >= 3:
            c2 = np.full_like(prev, neg_inf)
            c2[2:] = np.where(can_skip[2:], dp[t - 1, :-2], neg_inf)
            m2 = c2 > prev
            prev = np.where(m2, c2, prev)
            best = np.where(m2, s_idx - 2, best)
        val = prev > neg_inf * 0.5
        dp[t] = np.where(val, prev + lp_e[t], neg_inf)
        bp[t] = np.where(val, best, 0)

    cur = n_ext - 2 if (n_ext >= 2 and dp[-1, n_ext - 2] > dp[-1, n_ext - 1]) else n_ext - 1
    path = [0] * n_steps
    for t in range(n_steps - 1, -1, -1):
        path[t] = cur
        cur = int(bp[t, cur])

    scale = float(total_50hz_frames) / float(max(1, n_steps))
    spans: list[tuple[int, int]] = []
    prev_end = 0
    for k0, k1 in word_char_ranges:
        if k1 <= k0:
            spans.append((prev_end, min(total_50hz_frames, prev_end + 2)))
            continue
        s_lo = 2 * k0 + 1
        s_hi = 2 * (k1 - 1) + 1
        f_hits = [t for t, st in enumerate(path) if s_lo <= st <= s_hi]
        if f_hits:
            w0 = max(prev_end, int(round(f_hits[0] * scale)))
            w1 = min(total_50hz_frames, max(w0 + 1, int(round((f_hits[-1] + 1) * scale))))
        else:
            w0 = prev_end
            w1 = min(total_50hz_frames, w0 + 2)
        spans.append((w0, w1))
        prev_end = w1
    return spans


def _word_spans_to_frame_phonemes_50hz(
    word_entries: list[tuple[str, tuple[int, ...]]],
    word_spans: list[tuple[int, int]],
    vad_50hz: Float32Array,
    total_50hz: int,
) -> Int64Array:
    """Assign exact `0..40` B2T phoneme IDs onto `50 Hz` frames without truncating consonants."""
    frame_phn = np.full((total_50hz,), B2T_SIL_ID, dtype=np.int64)
    n_words = min(len(word_entries), len(word_spans))
    if total_50hz == 0 or n_words == 0:
        return frame_phn

    # 1-frame (20 ms) pre-onset lead before first CTC character spike preserves initial stops/frics
    cur_w0 = max(0, word_spans[0][0] - 1)
    if cur_w0 > 0:
        frame_phn[:cur_w0] = B2T_BLANK_ID

    for i in range(n_words):
        _, pron_ids = word_entries[i]
        _, raw_hi = word_spans[i]

        if i + 1 < n_words:
            next_lo, _ = word_spans[i + 1]
            gap = next_lo - raw_hi
            p_lo = min(total_50hz, raw_hi + 1)
            p_hi = max(p_lo, next_lo - 1)
            if gap >= 4 and p_hi > p_lo and float(np.mean(vad_50hz[p_lo:p_hi])) < 0.22:
                # Genuine silent inter-word pause: `[cur_w1 : p_hi]` stays `B2T_SIL_ID (40)`
                cur_w1 = min(total_50hz, max(cur_w0 + 1, p_lo))
                next_w0 = min(total_50hz - 1, max(cur_w1, p_hi))
            else:
                # Connected coarticulated speech: seamless midpoint handoff, zero fake SIL!
                mid = min(total_50hz, max(cur_w0 + 1, (raw_hi + next_lo + 1) // 2))
                cur_w1 = mid
                next_w0 = min(total_50hz - 1, mid)
        else:
            # Final word: include 2 frames (40 ms) of coda release for final stops/fricatives
            cur_w1 = min(total_50hz, max(cur_w0 + 1, raw_hi + 2))
            next_w0 = cur_w1

        span_len = max(1, cur_w1 - cur_w0)
        if pron_ids and cur_w0 < total_50hz:
            wts = np.array(
                [float(canonical_phoneme_frames_50hz(pid)) for pid in pron_ids], dtype=np.float64
            )
            if span_len >= len(pron_ids):
                # Largest-remainder integer allocation: every phoneme gets >= 1 frame (`20 ms`)
                durs = np.ones((len(pron_ids),), dtype=np.int64)
                rem_f = span_len - len(pron_ids)
                if rem_f > 0:
                    raw_extra = rem_f * (wts / np.sum(wts))
                    fl = np.floor(raw_extra).astype(np.int64)
                    durs += fl
                    leftover = int(rem_f - int(np.sum(fl)))
                    if leftover > 0:
                        top_idx = np.argsort(-(raw_extra - fl))[:leftover]
                        durs[top_idx] += 1
                cursor = cur_w0
                for pid, d_i in zip(pron_ids, durs, strict=True):
                    nxt = min(total_50hz, cursor + int(d_i))
                    frame_phn[cursor:nxt] = int(pid)
                    cursor = nxt
            else:
                cum_wts = np.cumsum(np.concatenate([[0.0], wts])) / np.sum(wts)
                bnds = np.round(cum_wts * span_len).astype(int)
                for j, pid in enumerate(pron_ids):
                    p0 = min(total_50hz - 1, cur_w0 + int(bnds[j]))
                    p1 = min(total_50hz, max(p0 + 1, cur_w0 + int(bnds[j + 1])))
                    frame_phn[p0:p1] = int(pid)

        cur_w0 = next_w0

    return frame_phn


def _estimate_utt_median_f0_hz(wav_24k: Float32Array, sr: int = 24000) -> float:
    hop = 480
    win = 960
    n_f = len(wav_24k) // hop
    if n_f < 6:
        return 165.0
    needed = n_f * hop + win
    arr = np.pad(wav_24k, (0, max(0, needed - len(wav_24k))))
    starts = np.arange(n_f)[:, None] * hop + np.arange(win)[None, :]
    frames = arr[starts]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-10)
    thr = max(1e-3, 0.18 * float(np.percentile(rms, 90)))
    min_lag = int(sr / 360.0)
    max_lag = int(sr / 75.0)
    centered = frames - np.mean(frames, axis=1, keepdims=True)
    denom = np.sum(centered * centered, axis=1) + 1e-10
    spec = np.fft.rfft(centered, n=2048, axis=1)
    acorr = np.fft.irfft(spec * np.conj(spec), n=2048, axis=1)[:, :win]
    sub = acorr[:, min_lag:max_lag]
    best = np.argmax(sub, axis=1)
    norm_r = sub[np.arange(n_f), best] / denom
    voiced = (rms >= thr) & (norm_r > 0.32)
    if int(np.sum(voiced)) < 3:
        return 165.0
    f0s = float(sr) / (min_lag + best[voiced]).astype(np.float64)
    return float(np.median(f0s))


def build_or_load_libritts_sappi_store(
    paths: StoragePaths | None = None,
    mimi_hours_cap: float = 5.0,
    mimi_proj_dim: int = 64,
    mimi_num_quantizers: int = 16,
    align_device: str | torch.device = "cpu",
    force_rebuild: bool = False,
    raw_subdir: str = "libritts_r",
    cache_subdir: str | None = None,
    skip_initial_w2v: bool = True,
) -> LibriTTSSAPPIStore:
    """Build or load cached `LibriTTS-R -> 45D SAPPI + Space A/B` pretraining dataset."""
    resolved = (paths or StoragePaths.resolve()).ensure_dirs()
    raw_lt_dir = resolved.raw_dir / raw_subdir
    manifest_path = raw_lt_dir / "manifest.json"

    cache_name = cache_subdir if cache_subdir is not None else f"libritts_r_sappi_d{mimi_proj_dim}"
    cache_dir = resolved.processed_dir / cache_name
    meta_npz = cache_dir / "scalers_and_meta.npz"
    index_json = cache_dir / "index.json"

    def _load_from_memmap_cache() -> LibriTTSSAPPIStore:
        m = np.load(meta_npz, allow_pickle=False)
        idx_blob: dict[str, Any] = json.loads(index_json.read_text(encoding="utf-8"))
        mel_scaler_c = TrainSplitScaler(mean=m["mel_mean"], std=m["mel_std"])
        mimi_proj_c = OrthogonalSubspaceCodecScaler(
            mean_512=m["mimi_mean"],
            basis_dk=m["mimi_basis"],
            comp_std=m["mimi_std"],
            explained_variance_ratio=float(m["mimi_evr"][0]),
        )
        mel_mm: Float32Array = np.load(cache_dir / "mel_norm.npy", mmap_mode="r")
        phn_mm: Int64Array = np.load(cache_dir / "phn_50hz.npy", mmap_mode="r")
        pro_mm: Float32Array = np.load(cache_dir / "prosody_50hz.npy", mmap_mode="r")
        mimi_mm: Float32Array = np.load(cache_dir / "mimi_proj.npy", mmap_mode="r")

        def _bind_split(items: list[dict[str, Any]]) -> list[AlignedSpeechPriorUtterance]:
            res: list[AlignedSpeechPriorUtterance] = []
            for d in items:
                o50 = int(d["off_50"])
                l50 = int(d["len_50"])
                om = int(d["off_mimi"])
                lm = int(d["len_mimi"])
                res.append(
                    AlignedSpeechPriorUtterance(
                        utt_id=str(d["utt_id"]),
                        speaker_idx=int(d["speaker_idx"]),
                        text=str(d["text"]),
                        frame_phn_50hz=phn_mm[o50 : o50 + l50],
                        delta_f0_50hz=pro_mm[o50 : o50 + l50, 0],
                        norm_energy_50hz=pro_mm[o50 : o50 + l50, 1],
                        vad_50hz=pro_mm[o50 : o50 + l50, 2],
                        mel_norm_50hz=mel_mm[o50 : o50 + l50],
                        mimi_proj_12_5hz=mimi_mm[om : om + lm] if lm > 0 else None,
                    )
                )
            return res

        return LibriTTSSAPPIStore(
            num_speakers=int(m["num_speakers"][0]),
            speaker_ids=tuple(str(s) for s in m["speaker_ids"].tolist()),
            mel_scaler=mel_scaler_c,
            mimi_projector=mimi_proj_c,
            silence_mel_norm_1d=np.asarray(m["silence_mel_norm_1d"], dtype=np.float32),
            train_utts=_bind_split(idx_blob["train"]),
            val_utts=_bind_split(idx_blob["val"]),
            test_utts=_bind_split(idx_blob["test"]),
        )

    if meta_npz.exists() and index_json.exists() and not force_rebuild:
        _ensure_exact_ctc_phoneme_alignment(cache_dir=cache_dir, align_device=align_device)
        print(f"[Phase 1 Data] Memmap-loading SAPPI prior store -> {cache_dir}", flush=True)
        return _load_from_memmap_cache()

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Run `scripts/download_libritts_r_subset.py` first."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    speaker_ids: list[str] = list(manifest["speaker_ids"])
    raw_records: list[dict[str, Any]] = list(manifest["utterances"])

    # Per-speaker deterministic 90 / 5 / 5 utterance split (clean heldout utts per speaker)
    by_spk: dict[int, list[dict[str, Any]]] = {}
    for rec in raw_records:
        by_spk.setdefault(int(rec["speaker_idx"]), []).append(rec)

    split_records: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    speaker_f0_hz: dict[str, float] = {}
    for spk_idx in sorted(by_spk.keys()):
        items = sorted(by_spk[spk_idx], key=lambda r: str(r["utt_id"]))
        n = len(items)
        n_te = max(1, int(round(n * 0.05)))
        n_va = max(1, int(round(n * 0.05)))
        n_tr = max(1, n - n_va - n_te)
        split_records["train"].extend(items[:n_tr])
        split_records["val"].extend(items[n_tr : n_tr + n_va])
        split_records["test"].extend(items[n_tr + n_va :])
        f0_vals: list[float] = []
        for rec_s in items[: min(4, n_tr)]:
            wp = raw_lt_dir / str(rec_s["wav_relpath"])
            if wp.exists():
                f0_vals.append(_estimate_utt_median_f0_hz(_read_wav_24k(wp)))
        speaker_f0_hz[str(spk_idx)] = round(float(np.median(f0_vals)) if f0_vals else 165.0, 1)

    dev = torch.device(align_device)
    codec_dev = dev if dev.type == "cuda" else torch.device("cpu")
    char_to_id: dict[str, int] = {}
    w2v: nn.Module | None = None
    resamp_16k: nn.Module | None = None
    if not skip_initial_w2v:
        ta_dir = resolved.models_dir / "torchaudio_hub"
        if ta_dir.exists():
            cast(Any, torch.hub).set_dir(str(ta_dir))
        bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
        labels = bundle.get_labels()
        char_to_id = {lbl: idx for idx, lbl in enumerate(labels)}
        w2v = bundle.get_model().eval().to(dev)
        resamp_16k = torchaudio.transforms.Resample(orig_freq=24000, new_freq=16000).to(codec_dev)

    space_a = VocosMelSpace(paths=resolved, device=codec_dev)
    use_mimi = mimi_hours_cap > 0.0
    space_b: MimiCodecLatentSpace | None = (
        MimiCodecLatentSpace(paths=resolved, device=codec_dev, num_quantizers=mimi_num_quantizers)
        if use_mimi
        else None
    )
    sil_wav = np.zeros((2400,), dtype=np.float32)
    sil_mel_raw = space_a.encode_waveform_50hz(sil_wav, normalize=False)[0]

    @torch.inference_mode()
    def _process_split(
        split_name: str,
        recs: list[dict[str, Any]],
        mimi_budget_sec: float,
    ) -> list[dict[str, Any]]:
        print(
            f"[Phase 1 Data] Aligning & encoding {len(recs)} `{split_name}` utterances...",
            flush=True,
        )
        # Deterministic shuffle + local 256-utt duration sort so Mimi covers all speakers & lengths!
        rng_loc = np.random.default_rng(77)
        perm = rng_loc.permutation(len(recs)).tolist()
        recs_shuf = [recs[idx_p] for idx_p in perm]
        recs_sorted: list[dict[str, Any]] = []
        for g0 in range(0, len(recs_shuf), 256):
            recs_sorted.extend(
                sorted(recs_shuf[g0 : g0 + 256], key=lambda r: float(r["duration_sec"]))
            )
        staged: list[dict[str, Any]] = []
        mimi_used_sec = 0.0
        bsz = 16

        for b0 in range(0, len(recs_sorted), bsz):
            chunk = recs_sorted[b0 : b0 + bsz]
            wavs_24k: list[Float32Array] = []
            parsed_words: list[list[tuple[str, tuple[int, ...]]]] = []
            valid_recs: list[dict[str, Any]] = []

            for r in chunk:
                parsed = sentence_to_b2t_phoneme_ids(str(r["text"]))
                if parsed is None:
                    continue
                w24 = _read_wav_24k(raw_lt_dir / str(r["wav_relpath"]))
                n4 = (len(w24) // (MIMI_NEURAL_STRIDE * SAMPLES_PER_50HZ_FRAME)) * (
                    MIMI_NEURAL_STRIDE * SAMPLES_PER_50HZ_FRAME
                )
                if n4 < MIMI_NEURAL_STRIDE * SAMPLES_PER_50HZ_FRAME * 4:
                    continue
                wavs_24k.append(w24[:n4])
                parsed_words.append(parsed[1])
                valid_recs.append(r)

            if not wavs_24k:
                continue

            max_s24 = max(len(w) for w in wavs_24k)
            max_t50 = max_s24 // SAMPLES_PER_50HZ_FRAME
            batch_24 = np.zeros((len(wavs_24k), max_s24), dtype=np.float32)
            for i, w in enumerate(wavs_24k):
                batch_24[i, : len(w)] = w

            w24_t = torch.from_numpy(batch_24)
            w24_codec_t = w24_t.to(codec_dev)
            # 1. Batched Vocos 50 Hz Mel extraction (CUDA when available, else CPU)
            v_feats = space_a.vocos.feature_extractor(w24_codec_t)
            v_50_all = (
                F.interpolate(v_feats, size=max_t50, mode="linear", align_corners=False)
                .transpose(1, 2)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )

            # 2. Optional legacy Wav2Vec2 coarse alignment (skipped when CTC-MAP v5 overwrites it)
            lp_char_all: Float32Array | None = None
            if w2v is not None and resamp_16k is not None:
                w16_t = resamp_16k(w24_codec_t)
                # Pad w16_t to static bucket (80000, 128000, 192000) to avoid MPS dynamic recompiles
                s16 = w16_t.shape[1]
                b16 = 80000 if s16 <= 80000 else (128000 if s16 <= 128000 else 192000)
                w16_pad = F.pad(w16_t, (0, b16 - s16)) if s16 < b16 else w16_t[:, :b16]
                emissions, _ = w2v(w16_pad.to(dev))
                lp_char_all = F.log_softmax(emissions.float().cpu(), dim=-1).numpy()

            # 3. Optional Space B Mimi encoding within mimi_budget_sec
            need_mimi = space_b is not None and mimi_used_sec < mimi_budget_sec
            zq_all: Float32Array | None = None
            if need_mimi and space_b is not None:
                enc_m = space_b.mimi.encode(
                    w24_codec_t.unsqueeze(1), num_quantizers=mimi_num_quantizers
                )
                zq_bcl = space_b.mimi.quantizer.decode(enc_m.audio_codes)
                zq_all = zq_bcl.transpose(1, 2).detach().cpu().numpy().astype(np.float32)
                mimi_used_sec += sum(len(w) / 24000.0 for w in wavs_24k)

            for i, (r, w24, w_entries) in enumerate(
                zip(valid_recs, wavs_24k, parsed_words, strict=True)
            ):
                t_50 = len(w24) // SAMPLES_PER_50HZ_FRAME
                t_mimi = t_50 // MIMI_NEURAL_STRIDE
                lf0, lenrg, vad = extract_f0_and_energy_50hz(w24, target_frames=t_50)
                voiced = vad > 0.5
                f0_mu = float(np.mean(lf0[voiced])) if np.any(voiced) else 0.0
                delta_f0 = np.where(voiced, lf0 - f0_mu, 0.0).astype(np.float32)
                if lp_char_all is not None:
                    n_w2v = min(lp_char_all.shape[1], max(4, len(w24) // 480))
                    words_only = [we[0] for we in w_entries]
                    w_spans = _viterbi_char_word_spans_50hz(
                        lp_char_all[i, :n_w2v], words_only, char_to_id, t_50
                    )
                    frame_phn = _word_spans_to_frame_phonemes_50hz(w_entries, w_spans, vad, t_50)
                else:
                    frame_phn = np.full((t_50,), B2T_SIL_ID, dtype=np.int64)

                zq_i: Float32Array | None = None
                if zq_all is not None:
                    zq_slice = zq_all[i, :t_mimi]
                    if zq_slice.shape[0] < t_mimi:
                        zq_slice = np.pad(zq_slice, ((0, t_mimi - zq_slice.shape[0]), (0, 0)))
                    zq_i = zq_slice.copy()

                staged.append(
                    {
                        "utt_id": str(r["utt_id"]),
                        "speaker_idx": int(r["speaker_idx"]),
                        "text": str(r["text"]),
                        "frame_phn_50hz": frame_phn,
                        "delta_f0_50hz": delta_f0,
                        "lenrg": lenrg,
                        "vad_50hz": vad,
                        "mel_raw_50hz": v_50_all[i, :t_50].astype(np.float16),
                        "zq_raw_12_5hz": zq_i.astype(np.float16) if zq_i is not None else None,
                    }
                )

            done = min(len(recs_sorted), b0 + bsz)
            if (b0 // bsz) % 40 == 0 or done == len(recs_sorted):
                print(
                    f"    [{split_name}] aligned {done}/{len(recs_sorted)} utts "
                    f"(Mimi={mimi_used_sec / 3600.0:.2f}h)",
                    flush=True,
                )
        return staged

    tr_raw = _process_split(
        "train", split_records["train"], mimi_budget_sec=mimi_hours_cap * 3600.0
    )
    va_raw = _process_split("val", split_records["val"], mimi_budget_sec=1800.0)
    te_raw = _process_split("test", split_records["test"], mimi_budget_sec=1800.0)
    gc.collect()
    if dev.type == "mps":
        torch.mps.empty_cache()

    # Fit exact train-split Mel & Energy moments online without allocating giant concat buffers
    mel_sum = np.zeros((100,), dtype=np.float64)
    mel_sq = np.zeros((100,), dtype=np.float64)
    mel_cnt = 0
    en_sum = 0.0
    en_sq = 0.0
    for d in tr_raw:
        mr = d["mel_raw_50hz"].astype(np.float64)
        er = d["lenrg"].astype(np.float64)
        mel_sum += np.sum(mr, axis=0)
        mel_sq += np.sum(mr * mr, axis=0)
        mel_cnt += int(mr.shape[0])
        en_sum += float(np.sum(er))
        en_sq += float(np.sum(er * er))

    mel_mu = (mel_sum / max(1, mel_cnt)).astype(np.float32)
    mel_var = np.maximum(mel_sq / max(1, mel_cnt) - mel_mu.astype(np.float64) ** 2, 1e-8)
    mel_scaler = TrainSplitScaler(mean=mel_mu, std=np.sqrt(mel_var).astype(np.float32))

    en_mu = float(en_sum / max(1, mel_cnt))
    en_sd = max(float(np.sqrt(max(en_sq / max(1, mel_cnt) - en_mu * en_mu, 1e-10))), 1e-5)

    # Fit Mimi SVD subspace on up to 150,000 train frames (~3.3 hours @ 12.5 Hz, <300 MB)
    mimi_tr_mats: list[Float32Array] = []
    mimi_f_acc = 0
    for d in tr_raw:
        if d["zq_raw_12_5hz"] is not None and mimi_f_acc < 150000:
            zf = d["zq_raw_12_5hz"].astype(np.float32)
            mimi_tr_mats.append(zf)
            mimi_f_acc += int(zf.shape[0])
    if mimi_tr_mats:
        mimi_proj = OrthogonalSubspaceCodecScaler.fit(
            np.concatenate(mimi_tr_mats, axis=0), proj_dim=mimi_proj_dim
        )
    else:
        eye_b = np.eye(512, mimi_proj_dim, dtype=np.float32)
        mimi_proj = OrthogonalSubspaceCodecScaler(
            mean_512=np.zeros((512,), dtype=np.float32),
            basis_dk=eye_b,
            comp_std=np.ones((mimi_proj_dim,), dtype=np.float32),
            explained_variance_ratio=0.0,
        )
    del mimi_tr_mats
    gc.collect()

    sil_mel_norm = mel_scaler.transform(sil_mel_raw.reshape(1, -1))[0]

    # Stream-write zero-pickle flat `.npy` memmap files across train / val / test
    cache_dir.mkdir(parents=True, exist_ok=True)
    all_groups = (("train", tr_raw), ("val", va_raw), ("test", te_raw))
    tot_50 = sum(int(d["mel_raw_50hz"].shape[0]) for _, grp in all_groups for d in grp)
    tot_mimi = sum(
        int(d["zq_raw_12_5hz"].shape[0])
        for _, grp in all_groups
        for d in grp
        if d["zq_raw_12_5hz"] is not None
    )

    mel_mm_out: Float32Array = np.lib.format.open_memmap(
        cache_dir / "mel_norm.npy", mode="w+", dtype=np.float32, shape=(max(1, tot_50), 100)
    )
    phn_mm_out: Int64Array = np.lib.format.open_memmap(
        cache_dir / "phn_50hz.npy", mode="w+", dtype=np.int64, shape=(max(1, tot_50),)
    )
    pro_mm_out: Float32Array = np.lib.format.open_memmap(
        cache_dir / "prosody_50hz.npy", mode="w+", dtype=np.float32, shape=(max(1, tot_50), 3)
    )
    mimi_mm_out: Float32Array = np.lib.format.open_memmap(
        cache_dir / "mimi_proj.npy",
        mode="w+",
        dtype=np.float32,
        shape=(max(1, tot_mimi), mimi_proj_dim),
    )

    cur_50 = 0
    cur_m = 0
    idx_payload: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for sp_key, grp in all_groups:
        for d in grp:
            l50 = int(d["mel_raw_50hz"].shape[0])
            en_n = np.clip((d["lenrg"] - en_mu) / en_sd, -5.0, 5.0).astype(np.float32)
            mel_n = mel_scaler.transform(d["mel_raw_50hz"].astype(np.float32))
            mel_mm_out[cur_50 : cur_50 + l50] = mel_n
            phn_mm_out[cur_50 : cur_50 + l50] = d["frame_phn_50hz"]
            pro_mm_out[cur_50 : cur_50 + l50, 0] = d["delta_f0_50hz"]
            pro_mm_out[cur_50 : cur_50 + l50, 1] = en_n
            pro_mm_out[cur_50 : cur_50 + l50, 2] = d["vad_50hz"]

            zq_r = d["zq_raw_12_5hz"]
            if zq_r is not None:
                lm = int(zq_r.shape[0])
                mimi_mm_out[cur_m : cur_m + lm] = mimi_proj.encode(zq_r.astype(np.float32))
                om = cur_m
                cur_m += lm
            else:
                lm = 0
                om = 0

            idx_payload[sp_key].append(
                {
                    "utt_id": d["utt_id"],
                    "speaker_idx": d["speaker_idx"],
                    "text": d["text"],
                    "off_50": cur_50,
                    "len_50": l50,
                    "off_mimi": om,
                    "len_mimi": lm,
                }
            )
            cur_50 += l50

    mel_mm_out.flush()  # type: ignore[attr-defined]
    phn_mm_out.flush()  # type: ignore[attr-defined]
    pro_mm_out.flush()  # type: ignore[attr-defined]
    mimi_mm_out.flush()  # type: ignore[attr-defined]
    del tr_raw, va_raw, te_raw
    gc.collect()

    np.savez_compressed(
        meta_npz,
        num_speakers=np.array([len(speaker_ids)], dtype=np.int64),
        speaker_ids=np.array(speaker_ids),
        mel_mean=mel_scaler.mean,
        mel_std=mel_scaler.std,
        mimi_mean=mimi_proj.mean_512,
        mimi_basis=mimi_proj.basis_dk,
        mimi_std=mimi_proj.comp_std,
        mimi_evr=np.array([mimi_proj.explained_variance_ratio], dtype=np.float32),
        silence_mel_norm_1d=sil_mel_norm,
    )
    tmp_idx = cache_dir / "index.json.part"
    tmp_idx.write_text(json.dumps(idx_payload), encoding="utf-8")
    tmp_idx.replace(index_json)
    (cache_dir / "speaker_f0.json").write_text(
        json.dumps(speaker_f0_hz, indent=2) + "\n", encoding="utf-8"
    )
    _ensure_exact_ctc_phoneme_alignment(cache_dir=cache_dir, align_device=align_device)
    print(f"[Phase 1 Data] Saved zero-pickle memmap SAPPI store -> {cache_dir}", flush=True)
    return _load_from_memmap_cache()


class _PureLinearBiDilatedCTC(nn.Module):
    """MPS-exact (zero-Conv1d) bidirectional dilated `F.linear` 41-phoneme CTC forced aligner."""

    def __init__(self, in_dim: int = 103, hidden: int = 320) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.dils: tuple[int, ...] = (1, 2, 4, 8, 16, 1, 2, 4)
        self.taps = nn.ModuleList([nn.Linear(hidden * 3, hidden) for _ in self.dils])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in self.dils])
        self.head = nn.Linear(hidden, B2T_NUM_PHONEMES)

    def forward(self, x_btd: torch.Tensor) -> torch.Tensor:
        h = self.proj(x_btd)
        bsz, _, dim = h.shape
        for dil, tap, nm in zip(self.dils, self.taps, self.norms, strict=True):
            zeros = h.new_zeros((bsz, dil, dim))
            h_l = torch.cat([zeros, h[:, :-dil, :]], dim=1)
            h_r = torch.cat([h[:, dil:, :], zeros], dim=1)
            h = nm(h + F.gelu(tap(torch.cat([h_l, h, h_r], dim=-1))))
        return F.log_softmax(self.head(h), dim=-1)


def _viterbi_map_phoneme_spans_50hz(
    lp_t41: Float32Array,
    vad_50hz: Float32Array,
    word_entries: list[tuple[str, tuple[int, ...]]],
) -> Int64Array:
    """Monotonic CTC Viterbi + MAP acoustic changepoint phoneme boundaries (`20 ms` exact)."""
    t_50 = int(lp_t41.shape[0])
    if t_50 == 0 or not word_entries:
        return np.full((t_50,), B2T_SIL_ID, dtype=np.int64)

    phn_seq: list[int] = []
    is_word_end: list[bool] = []
    for _, pron_ids in word_entries:
        if not pron_ids:
            continue
        for k, pid in enumerate(pron_ids):
            phn_seq.append(int(pid))
            is_word_end.append(k == len(pron_ids) - 1)

    m_phn = len(phn_seq)
    if m_phn == 0:
        return np.full((t_50,), B2T_SIL_ID, dtype=np.int64)

    ext_arr = np.array(
        [B2T_BLANK_ID] + [x for pid in phn_seq for x in (pid, B2T_BLANK_ID)], dtype=np.int64
    )
    n_ext = len(ext_arr)
    can_skip = np.zeros((n_ext,), dtype=bool)
    if n_ext >= 3:
        can_skip[2:] = (ext_arr[2:] != B2T_BLANK_ID) & (ext_arr[2:] != ext_arr[:-2])

    neg_inf = -1e18
    dp = np.full((t_50, n_ext), neg_inf, dtype=np.float64)
    bp = np.zeros((t_50, n_ext), dtype=np.int32)
    s_idx = np.arange(n_ext, dtype=np.int32)
    emit = lp_t41[:, ext_arr].astype(np.float64)

    dp[0, 0] = emit[0, 0]
    if n_ext > 1:
        dp[0, 1] = emit[0, 1]
        bp[0, 1] = 1

    for t in range(1, t_50):
        prev = dp[t - 1].copy()
        best = s_idx.copy()
        c1 = np.full_like(prev, neg_inf)
        c1[1:] = dp[t - 1, :-1]
        m1 = c1 > prev
        prev = np.where(m1, c1, prev)
        best = np.where(m1, s_idx - 1, best)
        if n_ext >= 3:
            c2 = np.full_like(prev, neg_inf)
            c2[2:] = np.where(can_skip[2:], dp[t - 1, :-2], neg_inf)
            m2 = c2 > prev
            prev = np.where(m2, c2, prev)
            best = np.where(m2, s_idx - 2, best)
        valid = prev > neg_inf * 0.5
        dp[t] = np.where(valid, prev + emit[t], neg_inf)
        bp[t] = np.where(valid, best, 0)

    cur = n_ext - 2 if (n_ext >= 2 and dp[-1, n_ext - 2] > dp[-1, n_ext - 1]) else n_ext - 1
    path = [0] * t_50
    for t in range(t_50 - 1, -1, -1):
        path[t] = cur
        cur = int(bp[t, cur])

    centers_lo: list[int] = []
    centers_hi: list[int] = []
    for k in range(m_phn):
        st_k = 2 * k + 1
        hits = [t for t, st in enumerate(path) if st == st_k]
        if hits:
            centers_lo.append(hits[0])
            centers_hi.append(hits[-1])
        else:
            prev_hi = centers_hi[-1] + 1 if centers_hi else 0
            centers_lo.append(min(t_50 - 1, prev_hi))
            centers_hi.append(min(t_50 - 1, prev_hi))

    out_phn = np.full((t_50,), B2T_SIL_ID, dtype=np.int64)
    utt_start = max(0, centers_lo[0] - 1)
    utt_end = min(t_50, centers_hi[-1] + 2)
    if utt_start > 0:
        out_phn[:utt_start] = B2T_BLANK_ID

    cur_start = utt_start
    for k in range(m_phn):
        p_cur = phn_seq[k]
        if k + 1 < m_phn:
            p_nxt = phn_seq[k + 1]
            g_lo = max(cur_start + 1, centers_hi[k] + 1)
            g_hi = max(g_lo, centers_lo[k + 1])

            # Check genuine silent inter-word pause (`>= 2` frames of `vad < 0.20`)
            if is_word_end[k] and g_hi - g_lo >= 3:
                p_in = min(t_50, g_lo + 1)
                p_out = max(p_in, g_hi - 1)
                if p_out > p_in and float(np.mean(vad_50hz[p_in:p_out])) < 0.20:
                    out_phn[cur_start:p_in] = p_cur
                    out_phn[p_in:p_out] = B2T_SIL_ID
                    cur_start = min(t_50 - 1, p_out)
                    continue

            # Exact MAP acoustic changepoint between `p_cur` and `p_nxt` over `[g_lo, g_hi]`
            if g_hi > g_lo:
                diff_lp = (lp_t41[g_lo:g_hi, p_cur] - lp_t41[g_lo:g_hi, p_nxt]).astype(np.float64)
                scores = np.concatenate([[0.0], np.cumsum(diff_lp)])
                best_b = g_lo + int(np.argmax(scores))
            else:
                best_b = g_lo
            bnd = min(t_50, max(cur_start + 1, best_b))
            out_phn[cur_start:bnd] = p_cur
            cur_start = min(t_50 - 1, bnd)
        else:
            end_k = max(cur_start + 1, utt_end)
            out_phn[cur_start:end_k] = p_cur

    return out_phn


def _ensure_exact_ctc_phoneme_alignment(
    cache_dir: Path,
    align_device: str | torch.device = "cpu",
    steps: int = 1600,
) -> None:
    """Refine `phn_50hz.npy` via MPS-exact `_PureLinearBiDilatedCTC` + MAP changepoints."""
    sentinel = cache_dir / "ctc_map_aligned_v5.done"
    if sentinel.exists():
        return

    dev = torch.device(align_device)
    idx_blob: dict[str, Any] = json.loads((cache_dir / "index.json").read_text(encoding="utf-8"))
    mel_mm: Float32Array = np.load(cache_dir / "mel_norm.npy", mmap_mode="r")
    pro_mm: Float32Array = np.load(cache_dir / "prosody_50hz.npy", mmap_mode="r")
    phn_mm: Int64Array = np.load(cache_dir / "phn_50hz.npy", mmap_mode="r+")

    tr_parsed: list[tuple[int, int, Int64Array]] = []
    for d in idx_blob["train"]:
        p = sentence_to_b2t_phoneme_ids(str(d["text"]))
        if p is None:
            continue
        no_sil = np.asarray([pid for pid in p[0] if pid != B2T_SIL_ID], dtype=np.int64)
        if no_sil.size > 0 and int(d["len_50"]) >= no_sil.size * 2 + 2:
            tr_parsed.append((int(d["off_50"]), int(d["len_50"]), no_sil))

    print(
        f"[Phase 1 Align v5] Training MPS-exact PureLinearBiDilatedCTC aligner on "
        f"{len(tr_parsed)} train utts ({steps} steps on {dev})...",
        flush=True,
    )
    torch.manual_seed(2026)
    rng = np.random.default_rng(2026)
    aligner = _PureLinearBiDilatedCTC().to(dev)
    opt = torch.optim.AdamW(aligner.parameters(), lr=2.2e-3, weight_decay=1e-4)
    ctc_fn = nn.CTCLoss(blank=0, zero_infinity=True)
    bsz = 48
    b_len = 416

    aligner.train()
    for step in range(1, steps + 1):
        sel = rng.choice(len(tr_parsed), size=min(bsz, len(tr_parsed)), replace=False)
        x_cpu = torch.zeros((len(sel), b_len, 103), dtype=torch.float32)
        in_lens: list[int] = []
        y_seqs: list[Int64Array] = []
        for j, idx_r in enumerate(sel):
            o50, l50, no_sil = tr_parsed[int(idx_r)]
            lu = min(l50, b_len)
            if lu < no_sil.size * 2 + 2:
                no_sil = no_sil[: max(1, (lu - 2) // 2)]
            x_cpu[j, :lu, :100] = torch.from_numpy(np.array(mel_mm[o50 : o50 + lu]))
            x_cpu[j, :lu, 100:] = torch.from_numpy(np.array(pro_mm[o50 : o50 + lu]))
            in_lens.append(lu)
            y_seqs.append(no_sil)

        lp_dev = aligner(x_cpu.to(dev)).transpose(0, 1)
        if dev.type == "cuda":
            y_cat = torch.as_tensor(np.concatenate(y_seqs), dtype=torch.long, device=dev)
            y_lens = torch.tensor([len(s) for s in y_seqs], dtype=torch.long, device=dev)
            loss = ctc_fn(
                lp_dev, y_cat, torch.tensor(in_lens, dtype=torch.long, device=dev), y_lens
            )
        else:
            y_cat = torch.as_tensor(np.concatenate(y_seqs), dtype=torch.long)
            y_lens = torch.tensor([len(s) for s in y_seqs], dtype=torch.long)
            loss = ctc_fn(
                lp_dev.cpu(), y_cat, torch.tensor(in_lens, dtype=torch.long), y_lens
            ).to(dev)
        opt.zero_grad(set_to_none=True)
        torch.autograd.backward(loss)
        nn.utils.clip_grad_norm_(aligner.parameters(), 3.0)
        opt.step()
        if step % 400 == 0 or step == steps:
            print(f"    [Align v5 CTC] step {step}/{steps} | ctc={loss.item():.4f}", flush=True)

    aligner.eval()
    all_recs = [*idx_blob["train"], *idx_blob["val"], *idx_blob["test"]]
    print(f"[Phase 1 Align v5] MAP-aligning {len(all_recs)} utterances in memmap...", flush=True)
    with torch.no_grad():
        for s0 in range(0, len(all_recs), 64):
            chk = all_recs[s0 : s0 + 64]
            max_l = min(640, max(int(r["len_50"]) for r in chk))
            b_pad = 256 if max_l <= 256 else (448 if max_l <= 448 else 640)
            x_in = torch.zeros((len(chk), b_pad, 103), dtype=torch.float32)
            for j, r in enumerate(chk):
                o50 = int(r["off_50"])
                lu = min(int(r["len_50"]), b_pad)
                x_in[j, :lu, :100] = torch.from_numpy(np.array(mel_mm[o50 : o50 + lu]))
                x_in[j, :lu, 100:] = torch.from_numpy(np.array(pro_mm[o50 : o50 + lu]))
            lp_all = aligner(x_in.to(dev)).cpu().numpy()

            for j, r in enumerate(chk):
                p = sentence_to_b2t_phoneme_ids(str(r["text"]))
                if p is None:
                    continue
                o50 = int(r["off_50"])
                l50 = int(r["len_50"])
                lu = min(l50, b_pad)
                vad_sub = np.array(pro_mm[o50 : o50 + lu, 2], dtype=np.float32)
                phn_mm[o50 : o50 + lu] = _viterbi_map_phoneme_spans_50hz(
                    lp_all[j, :lu], vad_sub, p[1]
                )
                if l50 > lu:
                    phn_mm[o50 + lu : o50 + l50] = B2T_SIL_ID

    phn_mm.flush()  # type: ignore[attr-defined]
    del aligner
    gc.collect()
    if dev.type == "mps":
        torch.mps.empty_cache()
    sentinel.write_text("ok\n", encoding="utf-8")
    print("[Phase 1 Align v5] Exact 20 ms MAP phoneme alignment complete.", flush=True)
