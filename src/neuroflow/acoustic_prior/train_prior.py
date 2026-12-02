"""Phase 1 Multi-Speaker `45D SAPPI -> 1-Step MeanFlow` Pretraining & Evaluation.

Pretrains a reusable, subject-agnostic real-human-voice acoustic synthesizer on `LibriTTS-R`
across BOTH Space A (`Vocos 100-bin Log-Mel` @ `50 Hz`) and Space B (`Kyutai Mimi 64D` @ `12.5 Hz`).
Once pretrained and frozen, ANY neural decoder emitting `45D SAPPI` frames (Phase 2 `T15`
45-session intracortical frontend or Phase 3 cross-subject `PerceiverCoordReadIn` foundation
model) plugs directly into this vocal synthesizer with zero acoustic retraining.
"""

from __future__ import annotations

import json
import math
import time
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from neuroflow.acoustic_prior.libritts_sappi import (
    AlignedSpeechPriorUtterance,
    LibriTTSSAPPIStore,
)
from neuroflow.config import StoragePaths
from neuroflow.dsp import TrainSplitScaler
from neuroflow.eval import (
    Wav2Vec2ASREvaluator,
    high_frequency_flux_sharpness,
    mel_cepstral_distortion_db,
    save_wav_24k,
    word_error_rate,
)
from neuroflow.flow import (
    CausalFlowConfig,
    DeterministicL1Head,
    FrameCausalOTCFMHead,
    OneStepMeanFlowHead,
)
from neuroflow.sappi import (
    B2T_NUM_PHONEMES,
    B2T_SIL_ID,
    SAPPI_DIM,
    SAPPI_PHONEME_DIM,
    VOWEL_B2T_IDS,
    augment_dysarthric_sappi_and_mel,
    pool_sappi_50hz_to_12_5hz_torch,
    sappi_from_aligned_frame_phonemes,
)
from neuroflow.vocoder import (
    MIMI_NEURAL_STRIDE,
    SAMPLES_PER_50HZ_FRAME,
    VOCOS_HOP_SAMPLES,
    MimiCodecLatentSpace,
    OrthogonalSubspaceCodecScaler,
    StreamingMimiSynthesizer,
    StreamingVocosSynthesizer,
    VocosMelSpace,
)

Float32Array = npt.NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class PretrainedAudioPriorBundle:
    """Frozen multi-speaker Audio-Prior checkpoints & scalers ready for Phase 2 / Phase 3."""

    num_speakers: int
    speaker_ids: tuple[str, ...]
    default_female_spk_idx: int
    default_male_spk_idx: int
    speaker_median_f0_hz: dict[int, float]
    mel_scaler: TrainSplitScaler
    mimi_projector: OrthogonalSubspaceCodecScaler
    space_a_cfg: CausalFlowConfig
    space_b_cfg: CausalFlowConfig
    l1_a: DeterministicL1Head
    cfm_a: FrameCausalOTCFMHead
    meanflow_a: OneStepMeanFlowHead
    l1_b: DeterministicL1Head
    cfm_b: FrameCausalOTCFMHead
    meanflow_b: OneStepMeanFlowHead
    eval_summary: dict[str, Any]


def _read_wav_pcm(path: Path) -> Float32Array:
    with wave.open(str(path), "rb") as wf:
        n = wf.getnframes()
        return np.frombuffer(wf.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0


def _estimate_median_voiced_f0_hz(wav_24k: Float32Array, sr: int = 24000) -> float:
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


def _profile_speaker_f0(
    store: LibriTTSSAPPIStore,
    raw_lt_dir: Path,
) -> tuple[dict[int, float], int, int]:
    """Profile median pitch (`Hz`) per speaker and select clean Female & Male default voices."""
    by_spk: dict[int, list[AlignedSpeechPriorUtterance]] = {}
    for u in store.train_utts:
        by_spk.setdefault(u.speaker_idx, []).append(u)

    spk_f0: dict[int, float] = {}
    for spk_idx, utts in sorted(by_spk.items()):
        vals: list[float] = []
        for u in utts[:4]:
            wp = raw_lt_dir / "wavs" / f"{u.utt_id}.wav"
            if wp.exists():
                vals.append(_estimate_median_voiced_f0_hz(_read_wav_pcm(wp)))
        spk_f0[spk_idx] = round(float(np.median(vals)) if vals else 165.0, 1)

    # Pick rich speakers (>= 15 utts) closest to clear female (~215 Hz) & male (~118 Hz)
    rich_spks = [s for s, utts in by_spk.items() if len(utts) >= 15] or list(spk_f0.keys())
    female_idx = min(rich_spks, key=lambda s: abs(spk_f0.get(s, 165.0) - 215.0))
    male_cands = [s for s in rich_spks if s != female_idx] or [female_idx]
    male_idx = min(male_cands, key=lambda s: abs(spk_f0.get(s, 165.0) - 118.0))
    return spk_f0, int(female_idx), int(male_idx)


def _pad_3d_cpu_to_dev(
    arrays: Sequence[Float32Array],
    bucket_len: int,
    device: torch.device,
) -> torch.Tensor:
    bsz = len(arrays)
    dim = int(arrays[0].shape[1])
    buf = torch.zeros((bsz, bucket_len, dim), dtype=torch.float32)
    for i, a in enumerate(arrays):
        t = min(int(a.shape[0]), bucket_len)
        buf[i, :t] = torch.from_numpy(np.array(a[:t], dtype=np.float32, copy=True))
    return buf.to(device)


def _corrupt_sappi_for_neural_robustness(
    sappi_btd: torch.Tensor,
    prob: float = 0.08,
) -> torch.Tensor:
    """Mild simplex & prosody jitter so Phase 1 MeanFlow generalizes to soft neural posteriors."""
    if prob <= 0.0:
        return sappi_btd
    bsz = sappi_btd.shape[0]
    apply_m = (torch.rand((bsz, 1, 1), device=sappi_btd.device) < prob).float()
    if float(apply_m.sum().item()) == 0.0:
        return sappi_btd

    out = sappi_btd.clone()
    phn = out[..., :SAPPI_PHONEME_DIM]
    rand_u = torch.rand_like(phn)
    rand_simp = rand_u / torch.clamp(rand_u.sum(dim=-1, keepdim=True), min=1e-6)
    mix = 0.04 * apply_m
    out[..., :SAPPI_PHONEME_DIM] = (1.0 - mix) * phn + mix * rand_simp
    f0_en_jit = 0.04 * torch.randn_like(out[..., 42:44]) * apply_m
    out[..., 42:44] = torch.clamp(out[..., 42:44] + f0_en_jit, -4.5, 4.5)
    return out


def _train_prior_space_heads(
    sappi_seqs: list[Float32Array],
    target_seqs: list[Float32Array],
    vad_seqs: list[Float32Array],
    spk_indices: list[int],
    flow_cfg: CausalFlowConfig,
    train_dev: torch.device,
    space_name: str,
    bucket_len: int,
    l1_steps: int,
    cfm_steps: int,
    mf_steps: int,
    batch_size: int = 32,
    seed: int = 2026,
) -> tuple[DeterministicL1Head, FrameCausalOTCFMHead, OneStepMeanFlowHead]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    l1_h = DeterministicL1Head(flow_cfg).to(train_dev)
    cfm_h = FrameCausalOTCFMHead(flow_cfg).to(train_dev)
    mf_h = OneStepMeanFlowHead(flow_cfg).to(train_dev)

    n_items = len(sappi_seqs)
    cons_ids = [
        pid for pid in range(1, B2T_NUM_PHONEMES) if pid != B2T_SIL_ID and pid not in VOWEL_B2T_IDS
    ]
    cons_idx_t = torch.tensor(cons_ids, dtype=torch.long, device=train_dev)

    def _draw_batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        replace = n_items < batch_size
        sel = rng.choice(n_items, size=batch_size, replace=replace)
        c_list: list[Float32Array] = []
        y_list: list[Float32Array] = []
        spks: list[int] = []
        lens: list[int] = []
        for idx_raw in sel:
            idx = int(idx_raw)
            ci = sappi_seqs[idx]
            yi = target_seqs[idx]
            _ = vad_seqs[idx]
            spks.append(spk_indices[idx])
            tot = int(ci.shape[0])
            if tot > bucket_len:
                s0 = int(rng.integers(0, tot - bucket_len + 1))
                c_list.append(ci[s0 : s0 + bucket_len])
                y_list.append(yi[s0 : s0 + bucket_len])
                lens.append(bucket_len)
            else:
                c_list.append(ci)
                y_list.append(yi)
                lens.append(tot)

        cb = _pad_3d_cpu_to_dev(c_list, bucket_len, train_dev)
        yb = _pad_3d_cpu_to_dev(y_list, bucket_len, train_dev)
        lens_t = torch.tensor(lens, dtype=torch.long, device=train_dev)
        valid_f = (
            torch.arange(bucket_len, device=train_dev).unsqueeze(0) < lens_t.unsqueeze(1)
        ).float()
        # Weight spoken phonemes (4.5x vowels, 7.5x consonants) so voiceless stops/fricatives
        # with `vad == 0` are never starved relative to loud vowel nuclei!
        p_spoken = torch.clamp(1.0 - cb[..., 0] - cb[..., B2T_SIL_ID], 0.0, 1.0)
        p_cons = torch.clamp(cb.index_select(-1, cons_idx_t).sum(dim=-1), 0.0, 1.0)
        weights = valid_f * (1.0 + 3.5 * p_spoken + 3.0 * p_cons)
        spk_t = torch.tensor(spks, dtype=torch.long, device=train_dev)
        return cb, yb, weights, spk_t

    # 1. Train Deterministic L1 Head (matched-capacity regression baseline)
    opt_l1 = torch.optim.AdamW(l1_h.parameters(), lr=1.6e-3, weight_decay=1e-4)
    l1_h.train()
    t0 = time.perf_counter()
    for step in range(1, l1_steps + 1):
        cb, yb, mask, spk = _draw_batch()
        cb_in = _corrupt_sappi_for_neural_robustness(cb, prob=0.06)
        loss_l = l1_h.compute_loss(yb, cb_in, mask_bt=mask, speaker_id=spk)
        opt_l1.zero_grad(set_to_none=True)
        torch.autograd.backward(loss_l)
        torch.nn.utils.clip_grad_norm_(l1_h.parameters(), 2.0)
        opt_l1.step()
        if step % 1000 == 0 or step == l1_steps:
            print(
                f"  [{space_name} L1] step {step}/{l1_steps} | loss={loss_l.item():.4f} "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    # 2. Train Frame-Causal OT-CFM Teacher (`NFE = 2 / 4`) with Cosine LR
    lr_max, lr_min = 1.8e-3, 1.5e-4
    warmup = min(250, max(25, cfm_steps // 12))
    opt_cfm = torch.optim.AdamW(cfm_h.parameters(), lr=lr_max, weight_decay=1e-4)
    cfm_h.train()
    t_cfm = time.perf_counter()
    for step in range(1, cfm_steps + 1):
        if step <= warmup:
            lr = lr_max * float(step) / float(warmup)
        else:
            prog = float(step - warmup) / float(max(1, cfm_steps - warmup))
            lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in opt_cfm.param_groups:
            pg["lr"] = lr

        cb, yb, mask, spk = _draw_batch()
        cb_in = _corrupt_sappi_for_neural_robustness(cb, prob=0.08)
        loss_c = cfm_h.compute_loss(yb, cb_in, mask_bt=mask, speaker_id=spk)
        opt_cfm.zero_grad(set_to_none=True)
        torch.autograd.backward(loss_c)
        torch.nn.utils.clip_grad_norm_(cfm_h.parameters(), 2.0)
        opt_cfm.step()
        if step % 1000 == 0 or step == cfm_steps or step == 1:
            print(
                f"  [{space_name} OT-CFM] step {step}/{cfm_steps} | loss={loss_c.item():.4f} "
                f"| lr={lr:.2e} ({time.perf_counter() - t_cfm:.1f}s)",
                flush=True,
            )

    # 3. Distill True `1-Step MeanFlow` (`NFE = 1`) via CFG Trajectory + Composition Identity
    cfm_h.eval()
    mf_h.load_from_cfm_teacher(cfm_h)
    mf_h.train()
    opt_mf = torch.optim.AdamW(mf_h.parameters(), lr=1.0e-3, weight_decay=1e-4)
    t_mf = time.perf_counter()
    for step in range(1, mf_steps + 1):
        prog_m = float(step) / float(max(1, mf_steps))
        lr_m = 1.0e-4 + 0.5 * (1.0e-3 - 1.0e-4) * (1.0 + math.cos(math.pi * prog_m))
        for pg in opt_mf.param_groups:
            pg["lr"] = lr_m

        cb, yb, mask, spk = _draw_batch()
        cb_in = _corrupt_sappi_for_neural_robustness(cb, prob=0.08)
        loss_m = mf_h.compute_meanflow_loss(
            yb,
            cb_in,
            teacher=cfm_h,
            teacher_cfg_scale=1.0,
            mask_bt=mask,
            speaker_id=spk,
        )
        opt_mf.zero_grad(set_to_none=True)
        torch.autograd.backward(loss_m)
        torch.nn.utils.clip_grad_norm_(mf_h.parameters(), 2.0)
        opt_mf.step()
        if step % 750 == 0 or step == mf_steps or step == 1:
            print(
                f"  [{space_name} MeanFlow-1] step {step}/{mf_steps} | loss={loss_m.item():.4f} "
                f"({time.perf_counter() - t_mf:.1f}s)",
                flush=True,
            )

    return l1_h.eval(), cfm_h.eval(), mf_h.eval()


@torch.inference_mode()
def _stream_prior_space_a_utterance(
    sap_50: Float32Array,
    spk_idx: int,
    mode: str,
    l1_a: DeterministicL1Head,
    cfm_a: FrameCausalOTCFMHead,
    mf_a: OneStepMeanFlowHead,
    vocos_space: VocosMelSpace,
    cfg_scale: float = 1.25,
    noise_scale: float = 0.25,
) -> tuple[Float32Array, float, float]:
    """Stream a single `SAPPI` utterance frame-by-frame (`20 ms`) on CPU."""
    voc_stream = StreamingVocosSynthesizer(vocos_space)
    spk_t = torch.tensor([spk_idx], dtype=torch.long)

    if mode == "l1":
        st = l1_a.init_streaming_state(1, "cpu")
    elif mode == "cfm4":
        st = cfm_a.init_streaming_state(4, cfg_scale, 1, "cpu")
    elif mode == "cfm2":
        st = cfm_a.init_streaming_state(2, cfg_scale, 1, "cpu")
    else:
        st = mf_a.init_streaming_state(1, "cpu")

    pcm_parts: list[Float32Array] = []
    step_ms: list[float] = []
    flow_ms: list[float] = []

    for t in range(sap_50.shape[0]):
        t0 = time.perf_counter()
        c_1 = torch.from_numpy(sap_50[t : t + 1])
        gen = torch.Generator(device="cpu").manual_seed(40000 + t)

        if mode == "l1":
            mel_1 = l1_a.step_sample(c_1, st, speaker_id=spk_t)[0].numpy()
        elif mode in ("cfm4", "cfm2"):
            k = 4 if mode == "cfm4" else 2
            x0 = 0.35 * torch.randn((1, 100), generator=gen, dtype=torch.float32)
            mel_1 = cfm_a.step_sample(
                c_1, st, n_steps=k, cfg_scale=cfg_scale, x0_bd=x0, speaker_id=spk_t
            )[0].numpy()
        else:
            x0 = noise_scale * torch.randn((1, 100), generator=gen, dtype=torch.float32)
            mel_1 = mf_a.step_sample(c_1, st, x0_bd=x0, noise_scale=noise_scale, speaker_id=spk_t)[
                0
            ].numpy()
        t_fl = time.perf_counter()
        pcm = voc_stream.step_50hz(mel_1, is_normalized=True)
        t_vc = time.perf_counter()
        pcm_parts.append(pcm)
        flow_ms.append((t_fl - t0) * 1000.0)
        step_ms.append((t_vc - t0) * 1000.0)

    pcm_parts.append(voc_stream.flush())
    wav = np.concatenate(pcm_parts, axis=0)
    return wav, float(np.median(flow_ms)), float(np.median(step_ms))


@torch.inference_mode()
def _stream_prior_space_b_utterance(
    sap_12: Float32Array,
    spk_idx: int,
    mode: str,
    l1_b: DeterministicL1Head,
    cfm_b: FrameCausalOTCFMHead,
    mf_b: OneStepMeanFlowHead,
    mimi_space: MimiCodecLatentSpace,
    cfg_scale: float = 1.20,
    noise_scale: float = 0.35,
) -> tuple[Float32Array, float, float]:
    """Stream a single `SAPPI` utterance at `12.5 Hz` (`80 ms`) through Space B Mimi on CPU."""
    mimi_stream = StreamingMimiSynthesizer(mimi_space, history_frames=4)
    spk_t = torch.tensor([spk_idx], dtype=torch.long)
    d_m = l1_b.cfg.target_dim

    if mode == "l1":
        st = l1_b.init_streaming_state(1, "cpu")
    elif mode == "cfm4":
        st = cfm_b.init_streaming_state(4, cfg_scale, 1, "cpu")
    elif mode == "cfm2":
        st = cfm_b.init_streaming_state(2, cfg_scale, 1, "cpu")
    else:
        st = mf_b.init_streaming_state(1, "cpu")

    pcm_parts: list[Float32Array] = []
    step_ms: list[float] = []
    flow_ms: list[float] = []

    for m in range(sap_12.shape[0]):
        t0 = time.perf_counter()
        c_1 = torch.from_numpy(sap_12[m : m + 1])
        gen = torch.Generator(device="cpu").manual_seed(50000 + m)

        if mode == "l1":
            lat_1 = l1_b.step_sample(c_1, st, speaker_id=spk_t)[0].numpy()
        elif mode in ("cfm4", "cfm2"):
            k = 4 if mode == "cfm4" else 2
            x0 = 0.45 * torch.randn((1, d_m), generator=gen, dtype=torch.float32)
            lat_1 = cfm_b.step_sample(
                c_1, st, n_steps=k, cfg_scale=cfg_scale, x0_bd=x0, speaker_id=spk_t
            )[0].numpy()
        else:
            x0 = noise_scale * torch.randn((1, d_m), generator=gen, dtype=torch.float32)
            lat_1 = mf_b.step_sample(c_1, st, x0_bd=x0, noise_scale=noise_scale, speaker_id=spk_t)[
                0
            ].numpy()
        t_fl = time.perf_counter()
        pcm = mimi_stream.step_12_5hz(lat_1, is_projected=True)
        t_vc = time.perf_counter()
        pcm_parts.append(pcm)
        flow_ms.append((t_fl - t0) * 1000.0)
        step_ms.append((t_vc - t0) * 1000.0)

    wav = np.concatenate(pcm_parts, axis=0) if pcm_parts else np.zeros((0,), dtype=np.float32)
    return wav, float(np.median(flow_ms)), float(np.median(step_ms))


def train_and_evaluate_audio_prior(
    store: LibriTTSSAPPIStore,
    paths: StoragePaths | None = None,
    train_device: str | torch.device = "mps",
    l1_steps_a: int = 2500,
    cfm_steps_a: int = 6000,
    mf_steps_a: int = 3000,
    l1_steps_b: int = 2000,
    cfm_steps_b: int = 4500,
    mf_steps_b: int = 2200,
    eval_utt_count: int = 40,
    force_retrain: bool = False,
) -> PretrainedAudioPriorBundle:
    """Train or load cached Phase 1 Multi-Speaker `1-Step MeanFlow` Audio-Prior."""
    resolved = (paths or StoragePaths.resolve()).ensure_dirs()
    ckpt_dir = resolved.checkpoints_dir / "audio_prior_libritts"
    ckpt_path = ckpt_dir / "audio_prior_bundle.pt"
    out_dir = resolved.outputs_dir / "phase1_audio_prior"
    out_dir.mkdir(parents=True, exist_ok=True)

    if ckpt_path.exists() and not force_retrain:
        print(f"[Phase 1] Loading cached pretrained Audio-Prior -> {ckpt_path}", flush=True)
        return load_pretrained_audio_prior(resolved, device="cpu")

    dev = torch.device(train_device)
    raw_lt_dir = resolved.raw_dir / "libritts_r"
    raw_f0_map, _, _ = _profile_speaker_f0(store, raw_lt_dir)

    # Select top 40 balanced speakers (20 female + 20 male with richest utterance counts)
    utt_counts: dict[int, int] = {}
    for u in store.train_utts:
        utt_counts[u.speaker_idx] = utt_counts.get(u.speaker_idx, 0) + 1
    fem_ranked = sorted(
        [s for s, f0 in raw_f0_map.items() if f0 >= 165.0],
        key=lambda s: utt_counts.get(s, 0),
        reverse=True,
    )
    mal_ranked = sorted(
        [s for s, f0 in raw_f0_map.items() if f0 < 165.0],
        key=lambda s: utt_counts.get(s, 0),
        reverse=True,
    )
    selected_old = sorted(fem_ranked[:20] + mal_ranked[:20])
    if len(selected_old) < min(40, store.num_speakers):
        rem_spks = sorted(
            [s for s in utt_counts if s not in selected_old],
            key=lambda s: utt_counts.get(s, 0),
            reverse=True,
        )
        selected_old = sorted(selected_old + rem_spks[: 40 - len(selected_old)])

    old_to_new = {old_s: new_s for new_s, old_s in enumerate(selected_old)}
    active_speaker_ids = tuple(store.speaker_ids[old_s] for old_s in selected_old)
    spk_f0_map = {new_s: raw_f0_map.get(old_s, 165.0) for old_s, new_s in old_to_new.items()}
    female_idx = min(spk_f0_map.keys(), key=lambda s: abs(spk_f0_map[s] - 215.0))
    male_cands = [s for s in spk_f0_map if s != female_idx] or [female_idx]
    male_idx = min(male_cands, key=lambda s: abs(spk_f0_map[s] - 118.0))
    num_active_spks = len(active_speaker_ids)

    f_id = active_speaker_ids[female_idx]
    m_id = active_speaker_ids[male_idx]
    print(
        f"[Phase 1] Selected {num_active_spks} rich balanced speakers (20F+20M): "
        f"female=spk#{female_idx}/{f_id} ({spk_f0_map[female_idx]:.1f} Hz), "
        f"male=spk#{male_idx}/{m_id} ({spk_f0_map[male_idx]:.1f} Hz).",
        flush=True,
    )

    # Assemble Space A (`50 Hz`) + 25% dysarthric slow-speech / stop-decay sequences
    rng_aug = np.random.default_rng(1042)
    sap_a_tr: list[Float32Array] = []
    mel_a_tr: list[Float32Array] = []
    vad_a_tr: list[Float32Array] = []
    spk_a_tr: list[int] = []

    sap_b_tr: list[Float32Array] = []
    mimi_b_tr: list[Float32Array] = []
    vad_b_tr: list[Float32Array] = []
    spk_b_tr: list[int] = []

    for u in store.train_utts:
        if u.speaker_idx not in old_to_new:
            continue
        mapped_spk = old_to_new[u.speaker_idx]
        sap_50 = sappi_from_aligned_frame_phonemes(
            u.frame_phn_50hz,
            u.delta_f0_50hz,
            u.norm_energy_50hz,
            u.vad_50hz,
            label_smoothing=0.02,
        )
        sap_a_tr.append(sap_50)
        mel_a_tr.append(u.mel_norm_50hz)
        vad_a_tr.append(u.vad_50hz[:, None])
        spk_a_tr.append(mapped_spk)

        if float(rng_aug.random()) < 0.25:
            s_aug, m_aug, v_aug = augment_dysarthric_sappi_and_mel(
                u.frame_phn_50hz,
                u.delta_f0_50hz,
                u.norm_energy_50hz,
                u.vad_50hz,
                u.mel_norm_50hz,
                store.silence_mel_norm_1d,
                rng_aug,
            )
            sap_a_tr.append(s_aug)
            mel_a_tr.append(m_aug)
            vad_a_tr.append(v_aug[:, None])
            spk_a_tr.append(mapped_spk)

        if u.mimi_proj_12_5hz is not None:
            t_m = u.mimi_proj_12_5hz.shape[0]
            t_50 = t_m * MIMI_NEURAL_STRIDE
            s12 = (
                pool_sappi_50hz_to_12_5hz_torch(torch.from_numpy(sap_50[:t_50]).unsqueeze(0))[0]
                .numpy()
                .astype(np.float32)
            )
            v12 = u.vad_50hz[:t_50].reshape(t_m, MIMI_NEURAL_STRIDE, 1).mean(axis=1)
            sap_b_tr.append(s12)
            mimi_b_tr.append(u.mimi_proj_12_5hz)
            vad_b_tr.append(v12.astype(np.float32))
            spk_b_tr.append(mapped_spk)

    print(
        f"[Phase 1] Pretraining Space A ({len(sap_a_tr)} seqs, 25% dysarthric-aug) & "
        f"Space B ({len(sap_b_tr)} seqs) on {dev}...",
        flush=True,
    )

    cfg_a = CausalFlowConfig(
        target_dim=100,
        cond_dim=SAPPI_DIM,
        hidden_dim=360,
        kernel_size=3,
        dilations=(1, 2, 4, 8, 16, 1, 2, 4),  # 1.52 s strictly causal context
        num_speakers=num_active_spks,
        speaker_emb_dim=64,
        cfg_drop_prob=0.08,
    )
    mimi_dim = int(mimi_b_tr[0].shape[1])
    cfg_b = CausalFlowConfig(
        target_dim=mimi_dim,
        cond_dim=SAPPI_DIM,
        hidden_dim=320,
        kernel_size=3,
        dilations=(1, 2, 4, 8, 1, 2),  # 2.88 s strictly causal context @ 12.5 Hz
        num_speakers=num_active_spks,
        speaker_emb_dim=64,
        cfg_drop_prob=0.08,
    )

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sa_cache = ckpt_dir / "space_a_heads.pt"
    sb_cache = ckpt_dir / "space_b_heads.pt"

    if sa_cache.exists() and not force_retrain:
        print(f"[Phase 1] Loading cached Space A heads -> {sa_cache}", flush=True)
        sa_blob = torch.load(sa_cache, map_location="cpu", weights_only=False)
        l1_a = DeterministicL1Head(cfg_a)
        cfm_a = FrameCausalOTCFMHead(cfg_a)
        mf_a = OneStepMeanFlowHead(cfg_a)
        l1_a.load_state_dict(sa_blob["l1"])
        cfm_a.load_state_dict(sa_blob["cfm"])
        mf_a.load_state_dict(sa_blob["mf"])
    else:
        l1_a, cfm_a, mf_a = _train_prior_space_heads(
            sap_a_tr,
            mel_a_tr,
            vad_a_tr,
            spk_a_tr,
            flow_cfg=cfg_a,
            train_dev=dev,
            space_name="Prior_SpaceA_Vocos",
            bucket_len=256,
            l1_steps=l1_steps_a,
            cfm_steps=cfm_steps_a,
            mf_steps=mf_steps_a,
            batch_size=32,
            seed=2026,
        )
        torch.save(
            {
                "l1": l1_a.cpu().state_dict(),
                "cfm": cfm_a.cpu().state_dict(),
                "mf": mf_a.cpu().state_dict(),
            },
            sa_cache,
        )

    if sb_cache.exists() and not force_retrain:
        print(f"[Phase 1] Loading cached Space B heads -> {sb_cache}", flush=True)
        sb_blob = torch.load(sb_cache, map_location="cpu", weights_only=False)
        l1_b = DeterministicL1Head(cfg_b)
        cfm_b = FrameCausalOTCFMHead(cfg_b)
        mf_b = OneStepMeanFlowHead(cfg_b)
        l1_b.load_state_dict(sb_blob["l1"])
        cfm_b.load_state_dict(sb_blob["cfm"])
        mf_b.load_state_dict(sb_blob["mf"])
    else:
        l1_b, cfm_b, mf_b = _train_prior_space_heads(
            sap_b_tr,
            mimi_b_tr,
            vad_b_tr,
            spk_b_tr,
            flow_cfg=cfg_b,
            train_dev=dev,
            space_name="Prior_SpaceB_Mimi",
            bucket_len=64,
            l1_steps=l1_steps_b,
            cfm_steps=cfm_steps_b,
            mf_steps=mf_steps_b,
            batch_size=32,
            seed=3026,
        )
        torch.save(
            {
                "l1": l1_b.cpu().state_dict(),
                "cfm": cfm_b.cpu().state_dict(),
                "mf": mf_b.cpu().state_dict(),
            },
            sb_cache,
        )

    l1_a_cpu, cfm_a_cpu, mf_a_cpu = l1_a.cpu().eval(), cfm_a.cpu().eval(), mf_a.cpu().eval()
    l1_b_cpu, cfm_b_cpu, mf_b_cpu = l1_b.cpu().eval(), cfm_b.cpu().eval(), mf_b.cpu().eval()

    # Evaluate on held-out unseen `test_utts` from the active 40 speakers
    active_te = [u for u in store.test_utts if u.speaker_idx in old_to_new]
    eval_utts = [u for u in active_te if u.mimi_proj_12_5hz is not None][:eval_utt_count]
    if len(eval_utts) < eval_utt_count:
        extra = [u for u in active_te if u.mimi_proj_12_5hz is None]
        eval_utts.extend(extra[: eval_utt_count - len(eval_utts)])

    vocos_space = VocosMelSpace(paths=resolved, device="cpu", scaler=store.mel_scaler)
    mimi_space = MimiCodecLatentSpace(paths=resolved, device="cpu", projector=store.mimi_projector)
    asr_eval = Wav2Vec2ASREvaluator(paths=resolved, device="cpu")

    # Select clearest Female (>=170 Hz) & Male (<145 Hz) default speakers strictly on `val_utts`
    val_by_spk: dict[int, list[AlignedSpeechPriorUtterance]] = {}
    for vu in store.val_utts:
        if vu.speaker_idx in old_to_new:
            val_by_spk.setdefault(old_to_new[vu.speaker_idx], []).append(vu)
    spk_val_wer: dict[int, float] = {}
    with torch.no_grad():
        for cand_s, v_list in val_by_spk.items():
            ws: list[float] = []
            for vu in v_list[:3]:
                vsap = sappi_from_aligned_frame_phonemes(
                    vu.frame_phn_50hz,
                    vu.delta_f0_50hz,
                    vu.norm_energy_50hz,
                    vu.vad_50hz,
                    label_smoothing=0.02,
                )
                vmel = mf_a_cpu.sample_batch(
                    torch.from_numpy(vsap).unsqueeze(0),
                    noise_scale=0.25,
                    speaker_id=torch.tensor([cand_s], dtype=torch.long),
                )[0].numpy()
                vwav = vocos_space.decode_50hz_batch(vmel, is_normalized=True)
                ws.append(word_error_rate(vu.text, asr_eval.transcribe_24k(vwav)))
            if ws:
                spk_val_wer[cand_s] = float(np.mean(ws))
    fem_pool = [s for s in spk_val_wer if spk_f0_map.get(s, 165.0) >= 170.0]
    mal_pool = [s for s in spk_val_wer if spk_f0_map.get(s, 165.0) <= 145.0]
    if fem_pool:
        female_idx = min(fem_pool, key=lambda s: spk_val_wer[s])
    if mal_pool:
        male_idx = min(mal_pool, key=lambda s: spk_val_wer[s])
    print(
        f"[Phase 1 Val Anchor] Cleanest Female=spk#{female_idx}/{active_speaker_ids[female_idx]} "
        f"({spk_f0_map[female_idx]:.1f} Hz, val_WER={spk_val_wer.get(female_idx, 0.0):.2%}), "
        f"Male=spk#{male_idx}/{active_speaker_ids[male_idx]} "
        f"({spk_f0_map[male_idx]:.1f} Hz, val_WER={spk_val_wer.get(male_idx, 0.0):.2%}).",
        flush=True,
    )

    print(
        f"[Phase 1 Eval] Streaming {len(eval_utts)} unseen LibriTTS-R utterances on CPU...",
        flush=True,
    )
    metrics_acc: dict[str, dict[str, list[float]]] = {}
    for key in (
        "oracle_spaceA",
        "spaceA_l1",
        "spaceA_cfm4",
        "spaceA_cfm2",
        "spaceA_meanflow1",
        "oracle_spaceB",
        "spaceB_l1",
        "spaceB_cfm4",
        "spaceB_cfm2",
        "spaceB_meanflow1",
    ):
        metrics_acc[key] = {
            "wer": [],
            "mcd_human": [],
            "mcd_oracle": [],
            "hf_sharp": [],
            "flow_ms": [],
            "step_ms": [],
        }

    gt_hf_vals: list[float] = []
    showcase_items: list[dict[str, Any]] = []

    for idx_u, u in enumerate(eval_utts):
        wp = raw_lt_dir / "wavs" / f"{u.utt_id}.wav"
        t_50 = u.mel_norm_50hz.shape[0]
        gt_wav = (
            _read_wav_pcm(wp)[: t_50 * SAMPLES_PER_50HZ_FRAME]
            if wp.exists()
            else vocos_space.decode_50hz_batch(u.mel_norm_50hz, is_normalized=True)
        )
        orc_a = vocos_space.decode_50hz_batch(u.mel_norm_50hz, is_normalized=True)
        gt_hf_vals.append(high_frequency_flux_sharpness(vocos_space.denormalize(u.mel_norm_50hz)))

        tx_orc_a = asr_eval.transcribe_24k(orc_a)
        metrics_acc["oracle_spaceA"]["wer"].append(word_error_rate(u.text, tx_orc_a))
        metrics_acc["oracle_spaceA"]["mcd_human"].append(mel_cepstral_distortion_db(gt_wav, orc_a))
        metrics_acc["oracle_spaceA"]["mcd_oracle"].append(0.0)
        metrics_acc["oracle_spaceA"]["hf_sharp"].append(gt_hf_vals[-1])
        metrics_acc["oracle_spaceA"]["flow_ms"].append(0.0)
        metrics_acc["oracle_spaceA"]["step_ms"].append(0.0)

        mapped_eval_spk = old_to_new[u.speaker_idx]
        sap_50 = sappi_from_aligned_frame_phonemes(
            u.frame_phn_50hz, u.delta_f0_50hz, u.norm_energy_50hz, u.vad_50hz, label_smoothing=0.02
        )
        tx_map: dict[str, str] = {"oracle_spaceA": tx_orc_a}

        for m_short, m_key in (
            ("l1", "spaceA_l1"),
            ("cfm4", "spaceA_cfm4"),
            ("cfm2", "spaceA_cfm2"),
            ("mf1", "spaceA_meanflow1"),
        ):
            w_syn, fl_ms, st_ms = _stream_prior_space_a_utterance(
                sap_50, mapped_eval_spk, m_short, l1_a_cpu, cfm_a_cpu, mf_a_cpu, vocos_space
            )
            tx = asr_eval.transcribe_24k(w_syn)
            tx_map[m_key] = tx
            syn_mel = vocos_space.encode_waveform_50hz(w_syn, normalize=False)
            metrics_acc[m_key]["wer"].append(word_error_rate(u.text, tx))
            metrics_acc[m_key]["mcd_human"].append(mel_cepstral_distortion_db(gt_wav, w_syn))
            metrics_acc[m_key]["mcd_oracle"].append(mel_cepstral_distortion_db(orc_a, w_syn))
            metrics_acc[m_key]["hf_sharp"].append(high_frequency_flux_sharpness(syn_mel))
            metrics_acc[m_key]["flow_ms"].append(fl_ms)
            metrics_acc[m_key]["step_ms"].append(st_ms)
            if idx_u < 3:
                save_wav_24k(out_dir / f"utt{idx_u + 1:02d}_{m_key}.wav", w_syn)

        if idx_u < 3:
            save_wav_24k(out_dir / f"utt{idx_u + 1:02d}_00_human_gt.wav", gt_wav)
            alt_spk = male_idx if mapped_eval_spk != male_idx else female_idx
            w_alt, _, _ = _stream_prior_space_a_utterance(
                sap_50, alt_spk, "mf1", l1_a_cpu, cfm_a_cpu, mf_a_cpu, vocos_space
            )
            save_wav_24k(out_dir / f"utt{idx_u + 1:02d}_spaceA_meanflow1_alt_spk.wav", w_alt)

        if u.mimi_proj_12_5hz is not None:
            orc_b = mimi_space.decode_12_5hz_batch(u.mimi_proj_12_5hz, is_projected=True)
            tx_orc_b = asr_eval.transcribe_24k(orc_b)
            orc_b_mel = vocos_space.encode_waveform_50hz(orc_b, normalize=False)
            metrics_acc["oracle_spaceB"]["wer"].append(word_error_rate(u.text, tx_orc_b))
            metrics_acc["oracle_spaceB"]["mcd_human"].append(
                mel_cepstral_distortion_db(gt_wav, orc_b)
            )
            metrics_acc["oracle_spaceB"]["mcd_oracle"].append(0.0)
            metrics_acc["oracle_spaceB"]["hf_sharp"].append(
                high_frequency_flux_sharpness(orc_b_mel)
            )
            metrics_acc["oracle_spaceB"]["flow_ms"].append(0.0)
            metrics_acc["oracle_spaceB"]["step_ms"].append(0.0)

            t_m = u.mimi_proj_12_5hz.shape[0]
            sap_12 = (
                pool_sappi_50hz_to_12_5hz_torch(
                    torch.from_numpy(sap_50[: t_m * MIMI_NEURAL_STRIDE]).unsqueeze(0)
                )[0]
                .numpy()
                .astype(np.float32)
            )
            for m_short, m_key in (
                ("l1", "spaceB_l1"),
                ("cfm4", "spaceB_cfm4"),
                ("cfm2", "spaceB_cfm2"),
                ("mf1", "spaceB_meanflow1"),
            ):
                w_b, fl_b, st_b = _stream_prior_space_b_utterance(
                    sap_12, mapped_eval_spk, m_short, l1_b_cpu, cfm_b_cpu, mf_b_cpu, mimi_space
                )
                tx_b = asr_eval.transcribe_24k(w_b)
                tx_map[m_key] = tx_b
                b_mel = vocos_space.encode_waveform_50hz(w_b, normalize=False)
                metrics_acc[m_key]["wer"].append(word_error_rate(u.text, tx_b))
                metrics_acc[m_key]["mcd_human"].append(mel_cepstral_distortion_db(gt_wav, w_b))
                metrics_acc[m_key]["mcd_oracle"].append(mel_cepstral_distortion_db(orc_b, w_b))
                metrics_acc[m_key]["hf_sharp"].append(high_frequency_flux_sharpness(b_mel))
                metrics_acc[m_key]["flow_ms"].append(fl_b)
                metrics_acc[m_key]["step_ms"].append(st_b)
                if idx_u < 3 and m_short == "mf1":
                    save_wav_24k(out_dir / f"utt{idx_u + 1:02d}_{m_key}.wav", w_b)

        if idx_u < 3:
            showcase_items.append(
                {
                    "utt_id": u.utt_id,
                    "speaker_id": active_speaker_ids[mapped_eval_spk],
                    "text": u.text,
                    "transcripts": tx_map,
                }
            )

    algo_a_ms = 20.0 + (VOCOS_HOP_SAMPLES / 24000.0) * 1000.0
    summary_modes: dict[str, Any] = {}
    mean_gt_hf = float(np.mean(gt_hf_vals)) if gt_hf_vals else 1.0
    for key, vals in metrics_acc.items():
        if not vals["wer"]:
            continue
        st_med = float(np.median(vals["step_ms"]))
        algo = algo_a_ms if "spaceA" in key else 80.0
        hf_m = float(np.mean(vals["hf_sharp"]))
        summary_modes[key] = {
            "wav2vec2_wer": round(float(np.mean(vals["wer"])), 4),
            "mcd_vs_human_db": round(float(np.mean(vals["mcd_human"])), 3),
            "mcd_vs_oracle_db": round(float(np.mean(vals["mcd_oracle"])), 3),
            "hf_spectral_sharpness": round(hf_m, 4),
            "hf_ratio_to_gt": round(hf_m / max(mean_gt_hf, 1e-6), 3),
            "flow_step_p50_ms": round(float(np.median(vals["flow_ms"])), 3),
            "cpu_step_total_p50_ms": round(st_med, 3),
            "estimated_e2e_p50_ms": round(algo + st_med, 3),
        }
        print(
            f"  [{key:18s}] WER={summary_modes[key]['wav2vec2_wer']:.2%} | "
            f"MCD_orc={summary_modes[key]['mcd_vs_oracle_db']:.2f}dB | "
            f"MCD_hum={summary_modes[key]['mcd_vs_human_db']:.2f}dB | "
            f"HF_ratio={summary_modes[key]['hf_ratio_to_gt']:.2f}x | "
            f"step={st_med:.2f}ms",
            flush=True,
        )

    eval_summary: dict[str, Any] = {
        "corpus": "LibriTTS-R_24kHz_Studio_Clean",
        "num_speakers": num_active_spks,
        "num_train_utts": len(sap_a_tr),
        "num_eval_utts": len(eval_utts),
        "default_female_spk_idx": female_idx,
        "default_female_spk_id": active_speaker_ids[female_idx],
        "default_female_f0_hz": spk_f0_map.get(female_idx, 215.0),
        "default_male_spk_idx": male_idx,
        "default_male_spk_id": active_speaker_ids[male_idx],
        "default_male_f0_hz": spk_f0_map.get(male_idx, 118.0),
        "mimi_64d_explained_variance_ratio": round(
            store.mimi_projector.explained_variance_ratio, 4
        ),
        "modes": summary_modes,
        "showcase_utterances": showcase_items,
    }

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "num_speakers": num_active_spks,
            "speaker_ids": active_speaker_ids,
            "default_female_spk_idx": female_idx,
            "default_male_spk_idx": male_idx,
            "speaker_median_f0_hz": spk_f0_map,
            "mel_mean": store.mel_scaler.mean,
            "mel_std": store.mel_scaler.std,
            "mimi_mean": store.mimi_projector.mean_512,
            "mimi_basis": store.mimi_projector.basis_dk,
            "mimi_std": store.mimi_projector.comp_std,
            "mimi_evr": store.mimi_projector.explained_variance_ratio,
            "space_a_cfg": cfg_a,
            "space_b_cfg": cfg_b,
            "l1_a": l1_a_cpu.state_dict(),
            "cfm_a": cfm_a_cpu.state_dict(),
            "meanflow_a": mf_a_cpu.state_dict(),
            "l1_b": l1_b_cpu.state_dict(),
            "cfm_b": cfm_b_cpu.state_dict(),
            "meanflow_b": mf_b_cpu.state_dict(),
            "eval_summary": eval_summary,
        },
        ckpt_path,
    )
    (out_dir / "phase1_prior_report.json").write_text(
        json.dumps(eval_summary, indent=2), encoding="utf-8"
    )
    print(f"[Phase 1 DONE] Saved frozen Audio-Prior bundle -> {ckpt_path}", flush=True)

    return PretrainedAudioPriorBundle(
        num_speakers=num_active_spks,
        speaker_ids=active_speaker_ids,
        default_female_spk_idx=female_idx,
        default_male_spk_idx=male_idx,
        speaker_median_f0_hz=spk_f0_map,
        mel_scaler=store.mel_scaler,
        mimi_projector=store.mimi_projector,
        space_a_cfg=cfg_a,
        space_b_cfg=cfg_b,
        l1_a=l1_a_cpu,
        cfm_a=cfm_a_cpu,
        meanflow_a=mf_a_cpu,
        l1_b=l1_b_cpu,
        cfm_b=cfm_b_cpu,
        meanflow_b=mf_b_cpu,
        eval_summary=eval_summary,
    )


def load_pretrained_audio_prior(
    paths: StoragePaths | None = None,
    device: str | torch.device = "cpu",
) -> PretrainedAudioPriorBundle:
    """Load frozen Phase 1 Multi-Speaker `1-Step MeanFlow` bundle from disk."""
    resolved = (paths or StoragePaths.resolve()).ensure_dirs()
    ckpt_path = resolved.checkpoints_dir / "audio_prior_libritts" / "audio_prior_bundle.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Missing {ckpt_path}. Run `scripts/run_phase1_audio_prior.py` first."
        )

    dev = torch.device(device)
    payload: dict[str, Any] = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_a: CausalFlowConfig = payload["space_a_cfg"]
    cfg_b: CausalFlowConfig = payload["space_b_cfg"]

    l1_a = DeterministicL1Head(cfg_a)
    cfm_a = FrameCausalOTCFMHead(cfg_a)
    mf_a = OneStepMeanFlowHead(cfg_a)
    l1_b = DeterministicL1Head(cfg_b)
    cfm_b = FrameCausalOTCFMHead(cfg_b)
    mf_b = OneStepMeanFlowHead(cfg_b)

    l1_a.load_state_dict(payload["l1_a"])
    cfm_a.load_state_dict(payload["cfm_a"])
    mf_a.load_state_dict(payload["meanflow_a"])
    l1_b.load_state_dict(payload["l1_b"])
    cfm_b.load_state_dict(payload["cfm_b"])
    mf_b.load_state_dict(payload["meanflow_b"])

    mel_scaler = TrainSplitScaler(
        mean=np.asarray(payload["mel_mean"], dtype=np.float32),
        std=np.asarray(payload["mel_std"], dtype=np.float32),
    )
    mimi_proj = OrthogonalSubspaceCodecScaler(
        mean_512=np.asarray(payload["mimi_mean"], dtype=np.float32),
        basis_dk=np.asarray(payload["mimi_basis"], dtype=np.float32),
        comp_std=np.asarray(payload["mimi_std"], dtype=np.float32),
        explained_variance_ratio=float(payload["mimi_evr"]),
    )

    return PretrainedAudioPriorBundle(
        num_speakers=int(payload["num_speakers"]),
        speaker_ids=tuple(str(s) for s in payload["speaker_ids"]),
        default_female_spk_idx=int(payload["default_female_spk_idx"]),
        default_male_spk_idx=int(payload["default_male_spk_idx"]),
        speaker_median_f0_hz={
            int(k): float(v) for k, v in dict(payload["speaker_median_f0_hz"]).items()
        },
        mel_scaler=mel_scaler,
        mimi_projector=mimi_proj,
        space_a_cfg=cfg_a,
        space_b_cfg=cfg_b,
        l1_a=l1_a.eval().to(dev),
        cfm_a=cfm_a.eval().to(dev),
        meanflow_a=mf_a.eval().to(dev),
        l1_b=l1_b.eval().to(dev),
        cfm_b=cfm_b.eval().to(dev),
        meanflow_b=mf_b.eval().to(dev),
        eval_summary=dict(payload["eval_summary"]),
    )
