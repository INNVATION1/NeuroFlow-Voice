"""Milestone A1 & A2: `LibriTTS-R 100h` 160-Speaker `2-Step MeanFlow` + Intelligibility Prior.

Scales the subject-agnostic `45D SAPPI -> 24 kHz Vocos Mel` acoustic foundation from the v2
`~10h / 40-speaker / hidden=360` prior to an isolated v5 **`~80-90h / 160-speaker / hidden=512`**
studio voice foundation with:
  1. Native `2-Step MeanFlow` (`NFE = 2`, convex midpoint `0 -> 0.55 -> 1.0`) consonant burst
     refinement without double-CFG overhead;
  2. Differentiable acoustic intelligibility refinement (`MelPhonemeIntelligibilityHead` +
     `DifferentiableVocosDecoder` + `MultiResolutionSTFTLoss` + optional `whisper-tiny.en`
     encoder perceptual loss) activated in the final `40%` of MeanFlow distillation;
  3. Independent Dual-Judge blind evaluation (`openai/whisper-small.en` + zero-LM
     `Wav2Vec2-Base-960h`) comparing `1-Step` vs `2-Step MeanFlow` head-to-head;
  4. Isolated checkpoint archive under `models/checkpoints/v5_audio_prior_100h/` so `v1-v4`
     checkpoints remain untouched.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F

from neuroflow.acoustic_prior.libritts_sappi import (
    AlignedSpeechPriorUtterance,
    LibriTTSSAPPIStore,
)
from neuroflow.acoustic_prior.train_prior import (
    PretrainedAudioPriorBundle,
    _corrupt_sappi_for_neural_robustness,
    _pad_3d_cpu_to_dev,
    _profile_speaker_f0,
    _read_wav_pcm,
)
from neuroflow.config import StoragePaths
from neuroflow.dsp import TrainSplitScaler
from neuroflow.eval import (
    DualASREvaluator,
    high_frequency_flux_sharpness,
    mel_cepstral_distortion_db,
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
    VOWEL_B2T_IDS,
    augment_dysarthric_sappi_and_mel,
    sappi_from_aligned_frame_phonemes,
)
from neuroflow.v5_plan_a.intelligibility_loss import (
    AcousticIntelligibilityLossBundle,
    DifferentiableVocosDecoder,
    FrozenWhisperEncoderPerceptualLoss,
    IntelligibilityLossWeights,
    MelPhonemeIntelligibilityHead,
    train_or_load_mel_phoneme_judge,
)
from neuroflow.vocoder import (
    SAMPLES_PER_50HZ_FRAME,
    OrthogonalSubspaceCodecScaler,
    StreamingVocosSynthesizer,
    VocosMelSpace,
)

Float32Array = npt.NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class V5Prior100hConfig:
    """Hyperparameters for `v5` `LibriTTS-R 100h` `2-Step MeanFlow` prior pretraining."""

    max_active_speakers: int = 160  # balanced 80F + 80M
    hidden_dim: int = 512
    speaker_emb_dim: int = 96
    dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 1, 2, 4)
    bucket_len: int = 256
    batch_size: int = 48
    cfm_steps: int = 20000
    mf_steps: int = 12000
    polish_steps: int = 3000
    judge_steps: int = 2000
    two_step_midpoint: float = 0.55
    two_step_anchor_weight: float = 0.50
    intelligibility_start_frac: float = 0.60
    enable_whisper_tiny_enc_loss: bool = False
    eval_utt_count: int = 48
    dysarthric_aug_prob: float = 0.25


def _cuda_bf16_ctx(dev: torch.device) -> AbstractContextManager[Any]:
    if dev.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def select_balanced_speakers(
    store: LibriTTSSAPPIStore,
    raw_f0_map: dict[int, float],
    max_speakers: int = 160,
) -> tuple[dict[int, int], tuple[str, ...], dict[int, float]]:
    """Select up to `max_speakers` balanced (50% Female / 50% Male) richest speakers."""
    utt_counts: dict[int, int] = {}
    for u in store.train_utts:
        utt_counts[u.speaker_idx] = utt_counts.get(u.speaker_idx, 0) + 1

    half = max(1, max_speakers // 2)
    fem_ranked = sorted(
        [s for s, f0 in raw_f0_map.items() if f0 >= 165.0 and s in utt_counts],
        key=lambda s: utt_counts.get(s, 0),
        reverse=True,
    )
    mal_ranked = sorted(
        [s for s, f0 in raw_f0_map.items() if f0 < 165.0 and s in utt_counts],
        key=lambda s: utt_counts.get(s, 0),
        reverse=True,
    )
    selected_old = sorted(fem_ranked[:half] + mal_ranked[:half])
    target_n = min(max_speakers, len(utt_counts))
    if len(selected_old) < target_n:
        rem = sorted(
            [s for s in utt_counts if s not in selected_old],
            key=lambda s: utt_counts.get(s, 0),
            reverse=True,
        )
        selected_old = sorted(selected_old + rem[: target_n - len(selected_old)])

    old_to_new = {old_s: new_s for new_s, old_s in enumerate(selected_old)}
    active_ids = tuple(store.speaker_ids[old_s] for old_s in selected_old)
    spk_f0 = {new_s: raw_f0_map.get(old_s, 165.0) for old_s, new_s in old_to_new.items()}
    return old_to_new, active_ids, spk_f0


def _train_v5_space_a_heads(
    sappi_seqs: list[Float32Array],
    mel_seqs: list[Float32Array],
    phn_seqs: list[np.ndarray],
    spk_indices: list[int],
    flow_cfg: CausalFlowConfig,
    cfg: V5Prior100hConfig,
    train_dev: torch.device,
    intel_bundle: AcousticIntelligibilityLossBundle | None = None,
    seed: int = 5026,
    cfm_ckpt_path: Path | None = None,
    force_retrain: bool = False,
    on_cfm_complete: Callable[[str], None] | None = None,
) -> tuple[FrameCausalOTCFMHead, OneStepMeanFlowHead]:
    """Train scaled `OT-CFM` teacher + `2-Step` anchored `MeanFlow` with intelligibility loss."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    cfm_h = FrameCausalOTCFMHead(flow_cfg).to(train_dev)
    mf_h = OneStepMeanFlowHead(flow_cfg).to(train_dev)
    if intel_bundle is not None:
        intel_bundle = intel_bundle.to(train_dev).eval()

    n_items = len(sappi_seqs)
    cons_ids = [
        pid for pid in range(1, B2T_NUM_PHONEMES) if pid != B2T_SIL_ID and pid not in VOWEL_B2T_IDS
    ]
    cons_idx_t = torch.tensor(cons_ids, dtype=torch.long, device=train_dev)

    def _draw_batch() -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        bsz = min(cfg.batch_size, n_items)
        sel = rng.choice(n_items, size=bsz, replace=(n_items < bsz))
        c_list: list[Float32Array] = []
        y_list: list[Float32Array] = []
        p_buf = torch.full((bsz, cfg.bucket_len), B2T_SIL_ID, dtype=torch.long)
        spks: list[int] = []
        lens: list[int] = []
        for j, idx_raw in enumerate(sel):
            idx = int(idx_raw)
            ci = sappi_seqs[idx]
            yi = mel_seqs[idx]
            pi = phn_seqs[idx]
            spks.append(spk_indices[idx])
            tot = min(int(ci.shape[0]), int(yi.shape[0]), int(pi.shape[0]))
            if tot > cfg.bucket_len:
                s0 = int(rng.integers(0, tot - cfg.bucket_len + 1))
                c_list.append(ci[s0 : s0 + cfg.bucket_len])
                y_list.append(yi[s0 : s0 + cfg.bucket_len])
                p_buf[j] = torch.from_numpy(np.array(pi[s0 : s0 + cfg.bucket_len], dtype=np.int64))
                lens.append(cfg.bucket_len)
            else:
                c_list.append(ci[:tot])
                y_list.append(yi[:tot])
                p_buf[j, :tot] = torch.from_numpy(np.array(pi[:tot], dtype=np.int64))
                lens.append(tot)

        cb = _pad_3d_cpu_to_dev(c_list, cfg.bucket_len, train_dev)
        yb = _pad_3d_cpu_to_dev(y_list, cfg.bucket_len, train_dev)
        lens_t = torch.tensor(lens, dtype=torch.long, device=train_dev)
        valid_f = (
            torch.arange(cfg.bucket_len, device=train_dev).unsqueeze(0) < lens_t.unsqueeze(1)
        ).float()
        p_spoken = torch.clamp(1.0 - cb[..., 0] - cb[..., B2T_SIL_ID], 0.0, 1.0)
        p_cons = torch.clamp(cb.index_select(-1, cons_idx_t).sum(dim=-1), 0.0, 1.0)
        weights = valid_f * (1.0 + 3.5 * p_spoken + 3.0 * p_cons)
        spk_t = torch.tensor(spks, dtype=torch.long, device=train_dev)
        return cb, yb, p_buf.to(train_dev), weights, spk_t

    # 1. Train or resume scaled OT-CFM teacher (`hidden=512`)
    if cfm_ckpt_path is not None and cfm_ckpt_path.exists() and not force_retrain:
        cfm_blob = torch.load(cfm_ckpt_path, map_location=train_dev, weights_only=False)
        if cfm_blob.get("flow_cfg") == flow_cfg:
            cfm_h.load_state_dict(cfm_blob["state_dict"])
            print(f"  [v5 Prior-100h OT-CFM] Resumed cached teacher -> {cfm_ckpt_path}", flush=True)
        else:
            cfm_ckpt_path = None
    if cfm_ckpt_path is None or not cfm_ckpt_path.exists() or force_retrain:
        lr_max = 1.2e-3 if flow_cfg.hidden_dim >= 512 else 1.8e-3
        lr_min = 1.2e-4
        warmup = min(400, max(20, cfg.cfm_steps // 15))
        opt_cfm = torch.optim.AdamW(cfm_h.parameters(), lr=lr_max, weight_decay=1e-4, eps=1e-4)
        cfm_h.train()
        t0 = time.perf_counter()
        for step in range(1, cfg.cfm_steps + 1):
            if step <= warmup:
                lr = lr_max * float(step) / float(warmup)
            else:
                prog = float(step - warmup) / float(max(1, cfg.cfm_steps - warmup))
                lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
            for pg in opt_cfm.param_groups:
                pg["lr"] = lr

            cb, yb, _, mask, spk = _draw_batch()
            cb_in = _corrupt_sappi_for_neural_robustness(cb, prob=0.08)
            with _cuda_bf16_ctx(train_dev):
                loss_c = cfm_h.compute_loss(yb, cb_in, mask_bt=mask, speaker_id=spk)
            opt_cfm.zero_grad(set_to_none=True)
            torch.autograd.backward(loss_c)
            torch.nn.utils.clip_grad_norm_(cfm_h.parameters(), 2.5)
            opt_cfm.step()
            if step % 2000 == 0 or step == cfg.cfm_steps or step == 1:
                print(
                    f"  [v5 Prior-100h OT-CFM] step {step}/{cfg.cfm_steps} | "
                    f"loss={loss_c.item():.4f} | lr={lr:.2e} ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
        if cfm_ckpt_path is not None:
            torch.save(
                {"flow_cfg": flow_cfg, "state_dict": cfm_h.state_dict()},
                cfm_ckpt_path,
            )
            if on_cfm_complete is not None:
                on_cfm_complete("v5_cfm_teacher_100h")

    # 2. Distill `1-Step + 2-Step MeanFlow` with Stage A2 Intelligibility Refinement
    cfm_h.eval()
    mf_h.load_from_cfm_teacher(cfm_h)
    mf_h.train()
    mf_lr_max = 8.0e-4 if flow_cfg.hidden_dim >= 512 else 1.0e-3
    opt_mf = torch.optim.AdamW(mf_h.parameters(), lr=mf_lr_max, weight_decay=1e-4, eps=1e-4)
    intel_start = int(cfg.mf_steps * cfg.intelligibility_start_frac)
    t_mf = time.perf_counter()

    for step in range(1, cfg.mf_steps + 1):
        prog_m = float(step) / float(max(1, cfg.mf_steps))
        lr_m = 8.0e-5 + 0.5 * (mf_lr_max - 8.0e-5) * (1.0 + math.cos(math.pi * prog_m))
        for pg in opt_mf.param_groups:
            pg["lr"] = lr_m

        cb, yb, phn_b, mask, spk = _draw_batch()
        cb_in = _corrupt_sappi_for_neural_robustness(cb, prob=0.08)
        with _cuda_bf16_ctx(train_dev):
            loss_m, pred_mel = mf_h.compute_meanflow_loss_and_pred(
                yb,
                cb_in,
                teacher=cfm_h,
                teacher_cfg_scale=1.10,
                mask_bt=mask,
                speaker_id=spk,
                midpoint=cfg.two_step_midpoint,
                two_step_anchor_weight=cfg.two_step_anchor_weight,
            )

        l_intel_val = 0.0
        if intel_bundle is not None and step > intel_start:
            ramp = min(
                1.0, float(step - intel_start) / float(max(1, cfg.mf_steps - intel_start) * 0.25)
            )
            valid_m = mask > 0.5
            l_intel, _ = intel_bundle(
                pred_mel.float(),
                yb.float(),
                frame_phn_bt=phn_b,
                mask_bt=valid_m,
                max_wave_frames=min(128, cfg.bucket_len),
            )
            loss_m = loss_m.float() + ramp * l_intel
            l_intel_val = float(l_intel.item())

        opt_mf.zero_grad(set_to_none=True)
        torch.autograd.backward(loss_m)
        torch.nn.utils.clip_grad_norm_(mf_h.parameters(), 2.5)
        opt_mf.step()
        if step % 1500 == 0 or step == cfg.mf_steps or step == 1:
            print(
                f"  [v5 Prior-100h MeanFlow-2Step] step {step}/{cfg.mf_steps} | "
                f"loss={loss_m.item():.4f} (intel={l_intel_val:.4f}) "
                f"({time.perf_counter() - t_mf:.1f}s)",
                flush=True,
            )

    # 3. Teacher-Free Direct `2-Step MeanFlow` + Intelligibility Polish (eliminates teacher drift)
    if cfg.polish_steps > 0:
        mf_h.train()
        opt_pol = torch.optim.AdamW(mf_h.parameters(), lr=2.5e-4, weight_decay=1e-4, eps=1e-4)
        t_pol = time.perf_counter()
        for step in range(1, cfg.polish_steps + 1):
            prog_p = float(step) / float(max(1, cfg.polish_steps))
            lr_p = 2.0e-5 + 0.5 * (2.5e-4 - 2.0e-5) * (1.0 + math.cos(math.pi * prog_p))
            for pg in opt_pol.param_groups:
                pg["lr"] = lr_p

            cb, yb, phn_b, mask, spk = _draw_batch()
            cb_in = _corrupt_sappi_for_neural_robustness(cb, prob=0.06)
            ns_pol = float(rng.uniform(0.10, 0.22))
            with _cuda_bf16_ctx(train_dev):
                pred_2s = mf_h.sample_batch_differentiable(
                    cb_in,
                    noise_scale=ns_pol,
                    speaker_id=spk,
                    n_steps=2,
                    midpoint=cfg.two_step_midpoint,
                )
                pred_1s = mf_h.sample_batch_differentiable(
                    cb_in,
                    noise_scale=ns_pol,
                    speaker_id=spk,
                    n_steps=1,
                    midpoint=cfg.two_step_midpoint,
                )

            def _mel_grad_loss(
                pred: torch.Tensor, tgt: torch.Tensor, w: torch.Tensor
            ) -> torch.Tensor:
                pf, tf = pred.float(), tgt.float()
                err = F.smooth_l1_loss(pf, tf, reduction="none", beta=0.12).mean(dim=-1)
                err = err + 0.45 * F.l1_loss(
                    pf[..., 1:] - pf[..., :-1], tf[..., 1:] - tf[..., :-1], reduction="none"
                ).mean(dim=-1)
                err[:, 1:] = err[:, 1:] + 0.45 * F.l1_loss(
                    pf[:, 1:] - pf[:, :-1], tf[:, 1:] - tf[:, :-1], reduction="none"
                ).mean(dim=-1)
                return (err * w).sum() / torch.clamp(w.sum(), min=1.0)

            l_2s = _mel_grad_loss(pred_2s, yb, mask)
            l_1s = _mel_grad_loss(pred_1s, yb, mask)
            loss_p = l_2s + 0.35 * l_1s
            l_intel_p = 0.0
            if intel_bundle is not None:
                valid_m = mask > 0.5
                li_p, _ = intel_bundle(
                    pred_2s.float(),
                    yb.float(),
                    frame_phn_bt=phn_b,
                    mask_bt=valid_m,
                    max_wave_frames=min(160, cfg.bucket_len),
                )
                loss_p = loss_p + 1.15 * li_p
                l_intel_p = float(li_p.item())

            opt_pol.zero_grad(set_to_none=True)
            torch.autograd.backward(loss_p)
            torch.nn.utils.clip_grad_norm_(mf_h.parameters(), 2.0)
            opt_pol.step()
            if step % 500 == 0 or step == cfg.polish_steps or step == 1:
                print(
                    f"  [v5 Prior-100h Polish-2Step] step {step}/{cfg.polish_steps} | "
                    f"loss={loss_p.item():.4f} (l2s={l_2s.item():.4f}, intel={l_intel_p:.4f}) "
                    f"({time.perf_counter() - t_pol:.1f}s)",
                    flush=True,
                )

    return cfm_h.eval(), mf_h.eval()


@torch.inference_mode()
def _stream_eval_meanflow_nsteps(
    sap_50: Float32Array,
    spk_idx: int,
    mf_a: OneStepMeanFlowHead,
    vocos_space: VocosMelSpace,
    n_steps: int = 2,
    midpoint: float = 0.55,
    noise_scale: float = 0.20,
) -> tuple[Float32Array, float, float]:
    voc_stream = StreamingVocosSynthesizer(vocos_space)
    spk_t = torch.tensor([spk_idx], dtype=torch.long)
    st = mf_a.init_streaming_state(batch_size=1, device="cpu", n_steps=n_steps)
    pcm_parts: list[Float32Array] = []
    flow_ms: list[float] = []
    step_ms: list[float] = []

    for t in range(sap_50.shape[0]):
        t0 = time.perf_counter()
        c_1 = torch.from_numpy(sap_50[t : t + 1])
        gen = torch.Generator(device="cpu").manual_seed(60000 + t)
        x0 = noise_scale * torch.randn((1, 100), generator=gen, dtype=torch.float32)
        mel_1 = mf_a.step_sample(
            c_1,
            st,
            x0_bd=x0,
            noise_scale=noise_scale,
            speaker_id=spk_t,
            n_steps=n_steps,
            midpoint=midpoint,
        )[0].numpy()
        t_fl = time.perf_counter()
        pcm = voc_stream.step_50hz(mel_1, is_normalized=True)
        t_vc = time.perf_counter()
        pcm_parts.append(pcm)
        flow_ms.append((t_fl - t0) * 1000.0)
        step_ms.append((t_vc - t0) * 1000.0)

    pcm_parts.append(voc_stream.flush())
    wav = np.concatenate(pcm_parts, axis=0) if pcm_parts else np.zeros((0,), dtype=np.float32)
    return wav, float(np.median(flow_ms)), float(np.median(step_ms))


def load_v5_audio_prior_100h(
    paths: StoragePaths | None = None,
    device: str | torch.device = "cpu",
) -> tuple[PretrainedAudioPriorBundle, MelPhonemeIntelligibilityHead | None]:
    """Load cached isolated `v5` `100h` `PretrainedAudioPriorBundle` & frozen phoneme judge."""
    resolved = (paths or StoragePaths.resolve()).ensure_dirs()
    ckpt_dir = resolved.checkpoints_dir / "v5_audio_prior_100h"
    ckpt_path = ckpt_dir / "v5_audio_prior_100h_bundle.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Missing v5 100h prior bundle: {ckpt_path}. Run `scripts/run_v5_plan_a.py` first."
        )
    dev = torch.device(device)
    blob: dict[str, Any] = torch.load(ckpt_path, map_location=dev, weights_only=False)
    cfg_a: CausalFlowConfig = blob["space_a_cfg"]
    cfg_b: CausalFlowConfig = blob["space_b_cfg"]

    l1_a = DeterministicL1Head(cfg_a).to(dev)
    cfm_a = FrameCausalOTCFMHead(cfg_a).to(dev)
    mf_a = OneStepMeanFlowHead(cfg_a).to(dev)
    cfm_a.load_state_dict(blob["cfm_a"])
    mf_a.load_state_dict(blob["meanflow_a"])
    if "l1_a" in blob:
        l1_a.load_state_dict(blob["l1_a"])

    l1_b = DeterministicL1Head(cfg_b).to(dev).eval()
    cfm_b = FrameCausalOTCFMHead(cfg_b).to(dev).eval()
    mf_b = OneStepMeanFlowHead(cfg_b).to(dev).eval()

    mel_scaler = TrainSplitScaler(
        mean=np.asarray(blob["mel_mean"], dtype=np.float32),
        std=np.asarray(blob["mel_std"], dtype=np.float32),
    )
    mimi_proj = OrthogonalSubspaceCodecScaler(
        mean_512=np.asarray(blob["mimi_mean"], dtype=np.float32),
        basis_dk=np.asarray(blob["mimi_basis"], dtype=np.float32),
        comp_std=np.asarray(blob["mimi_std"], dtype=np.float32),
        explained_variance_ratio=float(blob.get("mimi_evr", 0.0)),
    )
    bundle = PretrainedAudioPriorBundle(
        num_speakers=int(blob["num_speakers"]),
        speaker_ids=tuple(str(s) for s in blob["speaker_ids"]),
        default_female_spk_idx=int(blob["default_female_spk_idx"]),
        default_male_spk_idx=int(blob["default_male_spk_idx"]),
        speaker_median_f0_hz={int(k): float(v) for k, v in blob["speaker_median_f0_hz"].items()},
        mel_scaler=mel_scaler,
        mimi_projector=mimi_proj,
        space_a_cfg=cfg_a,
        space_b_cfg=cfg_b,
        l1_a=l1_a.eval(),
        cfm_a=cfm_a.eval(),
        meanflow_a=mf_a.eval(),
        l1_b=l1_b,
        cfm_b=cfm_b,
        meanflow_b=mf_b,
        eval_summary=dict(blob.get("eval_summary", {})),
    )

    judge_path = ckpt_dir / "mel_phoneme_judge.pt"
    judge: MelPhonemeIntelligibilityHead | None = None
    if judge_path.exists():
        j_blob = torch.load(judge_path, map_location=dev, weights_only=False)
        judge = MelPhonemeIntelligibilityHead(
            mel_dim=int(j_blob.get("mel_dim", 100)),
            hidden_dim=int(j_blob.get("hidden_dim", 256)),
            dilations=tuple(int(d) for d in j_blob.get("dilations", (1, 2, 4, 8, 1, 2))),
        ).to(dev)
        judge.load_state_dict(j_blob["state_dict"])
        judge.eval()
        for p in judge.parameters():
            p.requires_grad_(False)
    return bundle, judge


def train_or_load_v5_audio_prior_100h(
    store: LibriTTSSAPPIStore,
    paths: StoragePaths | None = None,
    cfg: V5Prior100hConfig | None = None,
    train_device: str | torch.device = "cuda",
    raw_subdir: str = "libritts_r_100h",
    cache_subdir: str = "libritts_r_100h_sappi_d64",
    force_retrain: bool = False,
    on_stage_complete: Callable[[str], None] | None = None,
) -> tuple[PretrainedAudioPriorBundle, MelPhonemeIntelligibilityHead]:
    """Train or load isolated `v5` `LibriTTS-R 100h` `2-Step MeanFlow` prior + phoneme judge."""
    resolved = (paths or StoragePaths.resolve()).ensure_dirs()
    p_cfg = cfg or V5Prior100hConfig()
    ckpt_dir = resolved.checkpoints_dir / "v5_audio_prior_100h"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "v5_audio_prior_100h_bundle.pt"

    if ckpt_path.exists() and not force_retrain:
        bundle, judge = load_v5_audio_prior_100h(resolved, device="cpu")
        if judge is not None:
            print(f"[v5 Prior-100h] Loaded cached bundle -> {ckpt_path}", flush=True)
            return bundle, judge

    dev = torch.device(train_device)
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")

    raw_lt_dir = resolved.raw_dir / raw_subdir
    f0_cache_path = resolved.processed_dir / cache_subdir / "speaker_f0.json"
    if f0_cache_path.exists():
        f0_blob = json.loads(f0_cache_path.read_text(encoding="utf-8"))
        raw_f0_map = {int(k): float(v) for k, v in f0_blob.items()}
    else:
        raw_f0_map, _, _ = _profile_speaker_f0(store, raw_lt_dir)
    old_to_new, active_ids, spk_f0_map = select_balanced_speakers(
        store, raw_f0_map, max_speakers=p_cfg.max_active_speakers
    )
    num_active = len(active_ids)

    # Assemble training sequences (+ 25% dysarthric slow-stop decay augmentation)
    rng_aug = np.random.default_rng(5042)
    sap_tr: list[Float32Array] = []
    mel_tr: list[Float32Array] = []
    phn_tr: list[np.ndarray] = []
    spk_tr: list[int] = []

    for u in store.train_utts:
        if u.speaker_idx not in old_to_new:
            continue
        mapped_s = old_to_new[u.speaker_idx]
        sap_50 = sappi_from_aligned_frame_phonemes(
            u.frame_phn_50hz,
            u.delta_f0_50hz,
            u.norm_energy_50hz,
            u.vad_50hz,
            label_smoothing=0.02,
        )
        sap_tr.append(sap_50)
        mel_tr.append(u.mel_norm_50hz)
        phn_tr.append(u.frame_phn_50hz)
        spk_tr.append(mapped_s)

        if float(rng_aug.random()) < p_cfg.dysarthric_aug_prob:
            s_aug, m_aug, _ = augment_dysarthric_sappi_and_mel(
                u.frame_phn_50hz,
                u.delta_f0_50hz,
                u.norm_energy_50hz,
                u.vad_50hz,
                u.mel_norm_50hz,
                store.silence_mel_norm_1d,
                rng_aug,
            )
            sap_tr.append(s_aug)
            mel_tr.append(m_aug)
            phn_aug = np.argmax(s_aug[:, :B2T_NUM_PHONEMES], axis=-1).astype(np.int64)
            phn_tr.append(phn_aug)
            spk_tr.append(mapped_s)

    print(
        f"[v5 Prior-100h] Active speakers={num_active} | train seqs={len(sap_tr)} | "
        f"hidden={p_cfg.hidden_dim} | device={dev}",
        flush=True,
    )

    # 1. Train frozen acoustic Mel-phoneme judge strictly on real train Mel spectra
    judge_ckpt = ckpt_dir / "mel_phoneme_judge.pt"
    real_mels = [u.mel_norm_50hz for u in store.train_utts if u.speaker_idx in old_to_new]
    real_phns = [u.frame_phn_50hz for u in store.train_utts if u.speaker_idx in old_to_new]
    mel_judge = train_or_load_mel_phoneme_judge(
        real_mels,
        real_phns,
        ckpt_path=judge_ckpt,
        device=dev,
        steps=p_cfg.judge_steps,
        force_retrain=force_retrain,
    )

    vocos_dev = VocosMelSpace(paths=resolved, device=dev, scaler=store.mel_scaler)
    diff_vocos = DifferentiableVocosDecoder.from_vocos_space(vocos_dev).to(dev)
    whisper_enc: FrozenWhisperEncoderPerceptualLoss | None = None
    if p_cfg.enable_whisper_tiny_enc_loss:
        try:
            whisper_enc = FrozenWhisperEncoderPerceptualLoss(
                model_id="openai/whisper-tiny.en",
                cache_dir=str(resolved.models_dir / "hf_cache"),
                device=dev,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] Whisper-tiny encoder perceptual loss unavailable ({exc})", flush=True)

    intel_bundle = AcousticIntelligibilityLossBundle(
        weights=IntelligibilityLossWeights(
            mel_phn_ce=0.25,
            mel_phn_ctc=0.15,
            mr_stft=0.20,
            whisper_enc_feat=0.15 if whisper_enc is not None else 0.0,
        ),
        mel_judge=mel_judge.to(dev),
        diff_vocos=diff_vocos,
        whisper_enc_loss=whisper_enc,
    )

    cfg_a = CausalFlowConfig(
        target_dim=100,
        cond_dim=SAPPI_DIM,
        hidden_dim=p_cfg.hidden_dim,
        kernel_size=3,
        dilations=p_cfg.dilations,
        num_speakers=num_active,
        speaker_emb_dim=p_cfg.speaker_emb_dim,
        cfg_drop_prob=0.08,
    )
    cfg_b = CausalFlowConfig(
        target_dim=store.mimi_projector.proj_dim,
        cond_dim=SAPPI_DIM,
        hidden_dim=128,
        kernel_size=3,
        dilations=(1, 2),
        num_speakers=num_active,
        speaker_emb_dim=32,
        cfg_drop_prob=0.08,
    )

    cfm_ckpt_path = ckpt_dir / "v5_cfm_teacher_100h.pt"
    cfm_a, mf_a = _train_v5_space_a_heads(
        sap_tr,
        mel_tr,
        phn_tr,
        spk_tr,
        flow_cfg=cfg_a,
        cfg=p_cfg,
        train_dev=dev,
        intel_bundle=intel_bundle,
        cfm_ckpt_path=cfm_ckpt_path,
        force_retrain=force_retrain,
        on_cfm_complete=on_stage_complete,
    )
    cfm_a_cpu = cfm_a.cpu().eval()
    mf_a_eval = mf_a.eval()

    # 2. Val-only selection of cleanest Female & Male anchors (GPU-accelerated `2-Step MeanFlow`)
    vocos_cpu = VocosMelSpace(paths=resolved, device="cpu", scaler=store.mel_scaler)
    dual_asr = DualASREvaluator(paths=resolved, device=dev, enable_whisper=True)

    val_by_spk: dict[int, list[AlignedSpeechPriorUtterance]] = {}
    for vu in store.val_utts:
        if vu.speaker_idx in old_to_new:
            val_by_spk.setdefault(old_to_new[vu.speaker_idx], []).append(vu)

    spk_val_wer: dict[int, float] = {}
    with torch.no_grad():
        for cand_s, v_list in sorted(val_by_spk.items()):
            cands_v = sorted(v_list, key=lambda x: abs(x.mel_norm_50hz.shape[0] - 220))[:4]
            ws: list[float] = []
            for vu in cands_v:
                vsap = sappi_from_aligned_frame_phonemes(
                    vu.frame_phn_50hz,
                    vu.delta_f0_50hz,
                    vu.norm_energy_50hz,
                    vu.vad_50hz,
                    label_smoothing=0.02,
                )
                vmel = (
                    mf_a_eval.sample_batch(
                        torch.from_numpy(vsap).unsqueeze(0).to(dev),
                        noise_scale=0.15,
                        speaker_id=torch.tensor([cand_s], dtype=torch.long, device=dev),
                        n_steps=2,
                        midpoint=p_cfg.two_step_midpoint,
                    )[0]
                    .cpu()
                    .numpy()
                )
                vwav = vocos_dev.decode_50hz_batch(vmel, is_normalized=True)
                ws.append(word_error_rate(vu.text, dual_asr.wav2vec2.transcribe_24k(vwav)))
            if ws:
                spk_val_wer[cand_s] = float(np.mean(ws))

    mf_a_cpu = mf_a.cpu().eval()

    fem_pool = [s for s in spk_val_wer if spk_f0_map.get(s, 165.0) >= 170.0]
    mal_pool = [s for s in spk_val_wer if spk_f0_map.get(s, 165.0) <= 145.0]
    female_idx = (
        min(fem_pool, key=lambda s: spk_val_wer[s])
        if fem_pool
        else min(spk_f0_map, key=lambda s: abs(spk_f0_map[s] - 215.0))
    )
    male_idx = (
        min(mal_pool, key=lambda s: spk_val_wer[s])
        if mal_pool
        else min(
            [s for s in spk_f0_map if s != female_idx] or [female_idx],
            key=lambda s: abs(spk_f0_map[s] - 118.0),
        )
    )

    # 3. Head-to-head unseen normal-length test evaluation (`1-Step` vs `2-Step MeanFlow`)
    long_te = [
        u
        for u in store.test_utts
        if u.speaker_idx in old_to_new
        and 150 <= u.mel_norm_50hz.shape[0] <= 400
        and len(u.text.split()) >= 7
    ]
    active_te = (
        long_te[: p_cfg.eval_utt_count]
        if len(long_te) >= 4
        else [u for u in store.test_utts if u.speaker_idx in old_to_new][: p_cfg.eval_utt_count]
    )
    eval_modes: dict[str, dict[str, list[float]]] = {
        k: {
            "w2v_wer": [],
            "whisper_wer": [],
            "mcd_human": [],
            "mcd_oracle": [],
            "hf_sharp": [],
            "flow_ms": [],
            "step_ms": [],
        }
        for k in ("oracle_spaceA", "spaceA_meanflow1", "spaceA_meanflow2")
    }
    for u in active_te:
        wp = raw_lt_dir / "wavs" / f"{u.utt_id}.wav"
        t_50 = u.mel_norm_50hz.shape[0]
        gt_wav = (
            _read_wav_pcm(wp)[: t_50 * SAMPLES_PER_50HZ_FRAME]
            if wp.exists()
            else vocos_cpu.decode_50hz_batch(u.mel_norm_50hz, is_normalized=True)
        )
        orc_a = vocos_cpu.decode_50hz_batch(u.mel_norm_50hz, is_normalized=True)
        tx_o_w2v, tx_o_wh = dual_asr.transcribe_both_24k(orc_a)
        eval_modes["oracle_spaceA"]["w2v_wer"].append(word_error_rate(u.text, tx_o_w2v))
        if tx_o_wh is not None:
            eval_modes["oracle_spaceA"]["whisper_wer"].append(word_error_rate(u.text, tx_o_wh))
        eval_modes["oracle_spaceA"]["mcd_human"].append(mel_cepstral_distortion_db(gt_wav, orc_a))
        eval_modes["oracle_spaceA"]["mcd_oracle"].append(0.0)
        eval_modes["oracle_spaceA"]["hf_sharp"].append(
            high_frequency_flux_sharpness(vocos_cpu.denormalize(u.mel_norm_50hz))
        )
        eval_modes["oracle_spaceA"]["flow_ms"].append(0.0)
        eval_modes["oracle_spaceA"]["step_ms"].append(0.0)

        sap_50 = sappi_from_aligned_frame_phonemes(
            u.frame_phn_50hz,
            u.delta_f0_50hz,
            u.norm_energy_50hz,
            u.vad_50hz,
            label_smoothing=0.02,
        )
        mapped_s = old_to_new[u.speaker_idx]
        for k_steps, m_key in ((1, "spaceA_meanflow1"), (2, "spaceA_meanflow2")):
            w_syn, fl_ms, st_ms = _stream_eval_meanflow_nsteps(
                sap_50,
                mapped_s,
                mf_a_cpu,
                vocos_cpu,
                n_steps=k_steps,
                midpoint=p_cfg.two_step_midpoint,
            )
            tx_w2v, tx_wh = dual_asr.transcribe_both_24k(w_syn)
            syn_mel = vocos_cpu.encode_waveform_50hz(w_syn, normalize=False)
            eval_modes[m_key]["w2v_wer"].append(word_error_rate(u.text, tx_w2v))
            if tx_wh is not None:
                eval_modes[m_key]["whisper_wer"].append(word_error_rate(u.text, tx_wh))
            eval_modes[m_key]["mcd_human"].append(mel_cepstral_distortion_db(gt_wav, w_syn))
            eval_modes[m_key]["mcd_oracle"].append(mel_cepstral_distortion_db(orc_a, w_syn))
            eval_modes[m_key]["hf_sharp"].append(high_frequency_flux_sharpness(syn_mel))
            eval_modes[m_key]["flow_ms"].append(fl_ms)
            eval_modes[m_key]["step_ms"].append(st_ms)

    summary_modes: dict[str, dict[str, Any]] = {}
    for m_key, d_m in eval_modes.items():
        summary_modes[m_key] = {
            "wav2vec2_wer": round(float(np.mean(d_m["w2v_wer"])), 4) if d_m["w2v_wer"] else 1.0,
            "whisper_wer": (
                round(float(np.mean(d_m["whisper_wer"])), 4) if d_m["whisper_wer"] else None
            ),
            "mcd_vs_human_db": round(float(np.mean(d_m["mcd_human"])), 3)
            if d_m["mcd_human"]
            else 0.0,
            "mcd_vs_oracle_db": round(float(np.mean(d_m["mcd_oracle"])), 3)
            if d_m["mcd_oracle"]
            else 0.0,
            "hf_sharpness": round(float(np.mean(d_m["hf_sharp"])), 4) if d_m["hf_sharp"] else 0.0,
            "flow_step_p50_ms": round(float(np.median(d_m["flow_ms"])), 3)
            if d_m["flow_ms"]
            else 0.0,
            "cpu_step_total_p50_ms": round(float(np.median(d_m["step_ms"])), 3)
            if d_m["step_ms"]
            else 0.0,
        }

    eval_summary: dict[str, Any] = {
        "version": "v5_audio_prior_100h",
        "num_speakers": num_active,
        "train_sequences": len(sap_tr),
        "default_female_spk_idx": int(female_idx),
        "default_male_spk_idx": int(male_idx),
        "default_female_id": active_ids[female_idx],
        "default_male_id": active_ids[male_idx],
        "whisper_available": dual_asr.has_whisper,
        "modes": summary_modes,
    }

    l1_a_stub = DeterministicL1Head(cfg_a).cpu().eval()
    torch.save(
        {
            "num_speakers": num_active,
            "speaker_ids": active_ids,
            "default_female_spk_idx": int(female_idx),
            "default_male_spk_idx": int(male_idx),
            "speaker_median_f0_hz": spk_f0_map,
            "mel_mean": store.mel_scaler.mean,
            "mel_std": store.mel_scaler.std,
            "mimi_mean": store.mimi_projector.mean_512,
            "mimi_basis": store.mimi_projector.basis_dk,
            "mimi_std": store.mimi_projector.comp_std,
            "mimi_evr": store.mimi_projector.explained_variance_ratio,
            "space_a_cfg": cfg_a,
            "space_b_cfg": cfg_b,
            "l1_a": l1_a_stub.state_dict(),
            "cfm_a": cfm_a_cpu.state_dict(),
            "meanflow_a": mf_a_cpu.state_dict(),
            "eval_summary": eval_summary,
        },
        ckpt_path,
    )
    report_p = resolved.outputs_dir / "v5_plan_a" / "v5_prior_100h_report.json"
    report_p.parent.mkdir(parents=True, exist_ok=True)
    report_p.write_text(json.dumps(eval_summary, indent=2) + "\n", encoding="utf-8")

    bundle, loaded_judge = load_v5_audio_prior_100h(resolved, device="cpu")
    return bundle, (loaded_judge if loaded_judge is not None else mel_judge.cpu().eval())
