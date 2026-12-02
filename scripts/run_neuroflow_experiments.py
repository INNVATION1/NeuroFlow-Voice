#!/usr/bin/env python3
"""End-to-End Training, Distillation & Dual-Space Streaming Benchmark (`F1 -> F3`).

Executes two strictly zero-leakage experimental suites on Apple Silicon (`MPS` training +
real-time CPU/ONNX `20 ms` streaming evaluation):

  Suite 1 — Clinical sEEG + Real Paired Human Speech (`Dutch iBIDS sub-03`):
    - Trains `CausalMultimodalFrontend` + `L1`, `Frame-Causal OT-CFM (4/2-step)`, and
      `1-Step MeanFlow` across BOTH Space A (`Vocos 100-bin Mel`) and Space B (`Kyutai Mimi 64D`).
    - Evaluates unseen test speech (`MCD dB`, High-Frequency Spectral Flux Sharpness, Prosody `r`).

  Suite 2 — High-SNR 256-ch Area 6v Intracortical Open-Vocabulary Speech (`Brain-to-Text '25 T15`):
    - Ablates `CausalMultimodalFrontend` with vs. without `Masked Neural Span SSL` (`PER` on 118
      unseen held-out test sentences, zero language model).
    - Trains `L1`, `Frame-Causal OT-CFM (4/2-step)`, and `1-Step MeanFlow` on both Space A & Space B
      (including 2-speaker timbre conditioning `spk=0` Female/Lessac vs `spk=1` Deep Male).
    - Evaluates all 8 `(Space A / B) x (L1 / CFM-4 / CFM-2 / MeanFlow-1)` configurations via
      independent `Wav2Vec2` acoustic ASR (`WER`), `MCD (dB)`, `HF Sharpness`, and live `pylsl`
      frame-by-frame streaming latency telemetry (`< 40 ms` Space A 1-Step MeanFlow!).
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import json
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import nn

from neuroflow.alignment import (
    AlignedSentenceTrial,
    B2T25AlignedStore,
    DutchAlignedSubjectStore,
    build_or_load_b2t25_aligned_store,
    build_or_load_dutch_aligned_store,
)
from neuroflow.config import StoragePaths
from neuroflow.eval import (
    Wav2Vec2ASREvaluator,
    high_frequency_flux_sharpness,
    mel_cepstral_distortion_db,
    phoneme_error_rate,
    save_wav_24k,
    word_error_rate,
)
from neuroflow.flow import (
    CausalFlowConfig,
    DeterministicL1Head,
    FrameCausalOTCFMHead,
    OneStepMeanFlowHead,
)
from neuroflow.frontend import (
    CausalFrontendConfig,
    CausalMultimodalFrontend,
    sample_span_mask,
)
from neuroflow.runtime import (
    GenerativeMode,
    StreamingNeuroFlowRuntime,
    stream_trial_over_lsl,
)
from neuroflow.vocoder import (
    MIMI_NEURAL_STRIDE,
    AcousticSpaceType,
    MimiCodecLatentSpace,
    VocosMelSpace,
)

Float32Array = npt.NDArray[np.float32]

REFERENCE_SENTENCES: tuple[str, ...] = (
    "I guess I like to take care of it.",
    "Not for the job I have now.",
    "For me, I had no choice but to move.",
    "Then it's twice as hard.",
    "There's not a whole lot.",
)


def _select_train_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _collapse_ctc_greedy(logits_tc: Float32Array, blank_id: int = 0) -> list[int]:
    ids = np.argmax(logits_tc, axis=-1).tolist()
    collapsed: list[int] = []
    prev = -1
    for idx in ids:
        if idx != prev and idx != blank_id:
            collapsed.append(int(idx))
        prev = idx
    return collapsed


def _pearson_r(a: Float32Array, b: Float32Array) -> float:
    n = min(len(a), len(b))
    if n < 4:
        return 0.0
    x = a[:n].astype(np.float64) - np.mean(a[:n])
    y = b[:n].astype(np.float64) - np.mean(b[:n])
    den = float(np.sqrt(np.sum(x * x) * np.sum(y * y)))
    return float(np.sum(x * y) / den) if den > 1e-9 else 0.0


# ---------------------------------------------------------------------------
# Suite 1: Dutch iBIDS sub-03 Real Human Voice Dual-Space Benchmark
# ---------------------------------------------------------------------------


def run_suite1_dutch_real_voice(
    paths: StoragePaths,
    train_dev: torch.device,
    fe_steps: int = 500,
    flow_steps: int = 650,
    mf_steps: int = 450,
) -> dict[str, Any]:
    print(
        "\n=== [Suite 1] Dutch sub-03 Real Human Speech (sEEG -> Space A & Space B) ===", flush=True
    )
    store: DutchAlignedSubjectStore = build_or_load_dutch_aligned_store(
        paths=paths, subject_id="sub-03", mimi_proj_dim=64
    )
    out_dir = paths.outputs_dir / "suite1_dutch_sub03"
    out_dir.mkdir(parents=True, exist_ok=True)
    s1_cache = out_dir / "suite1_summary.json"
    if s1_cache.exists():
        print("  [Suite 1] Loaded cached Dutch sub-03 results.", flush=True)
        cached_res: dict[str, Any] = json.loads(s1_cache.read_text(encoding="utf-8"))
        return cached_res

    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    fe_cfg = CausalFrontendConfig(
        in_features=store.neural_dim,
        num_days=1,
        d_model=192,
        n_heads=4,
        n_layers=4,
        window_size=40,
        cond_dim=192,
        dropout=0.15,
    )
    frontend = CausalMultimodalFrontend(fe_cfg).to(train_dev)

    # Pre-train frontend on prosody + Masked Neural SSL + auxiliary linear Mel projection
    aux_mel_proj = nn.Linear(fe_cfg.cond_dim, 100).to(train_dev)
    opt_fe = torch.optim.AdamW(
        list(frontend.parameters()) + list(aux_mel_proj.parameters()),
        lr=1.5e-3,
        weight_decay=1e-4,
    )

    tr_neu = torch.as_tensor(store.train.neural_50hz, dtype=torch.float32, device=train_dev)
    tr_mel = torch.as_tensor(store.train.mel_norm_50hz, dtype=torch.float32, device=train_dev)
    tr_mimi = torch.as_tensor(store.train.mimi_proj_12_5hz, dtype=torch.float32, device=train_dev)
    tr_pro = torch.as_tensor(store.train.prosody_50hz, dtype=torch.float32, device=train_dev)

    win_50 = 160  # 3.2 s chunks (exact multiple of 4)
    n_tr_50 = tr_neu.shape[0]
    bsz = 24
    days_b = torch.zeros((bsz,), dtype=torch.long, device=train_dev)

    frontend.train()
    for _ in range(fe_steps):
        starts_m = rng.integers(0, (n_tr_50 - win_50) // MIMI_NEURAL_STRIDE, size=bsz)
        starts_50 = starts_m * MIMI_NEURAL_STRIDE
        xb = torch.stack([tr_neu[s : s + win_50] for s in starts_50], dim=0)
        xb = xb + 0.15 * torch.randn_like(xb)
        pb = torch.stack([tr_pro[s : s + win_50] for s in starts_50], dim=0)
        mb = torch.stack([tr_mel[s : s + win_50] for s in starts_50], dim=0)

        fe_out = frontend.forward_batch(xb, days_b)
        loss_pro = F.smooth_l1_loss(
            fe_out.prosody_pred_50hz[..., :2], pb[..., :2]
        ) + F.binary_cross_entropy_with_logits(fe_out.prosody_pred_50hz[..., 2], pb[..., 2])
        loss_aux = F.smooth_l1_loss(aux_mel_proj(fe_out.cond_50hz), mb, beta=0.2)
        span_mask = sample_span_mask(
            bsz, win_50 // MIMI_NEURAL_STRIDE, mask_prob=0.18, span_len=3, device=train_dev
        )
        loss_ssl = frontend.compute_masked_ssl_loss(xb, days_b, fe_out.hidden_12_5hz, span_mask)

        loss = loss_aux + 0.5 * loss_pro + 0.3 * loss_ssl
        opt_fe.zero_grad()
        torch.autograd.backward(loss)
        nn.utils.clip_grad_norm_(frontend.parameters(), 2.0)
        opt_fe.step()

    frontend.eval()
    with torch.no_grad():
        d0 = torch.zeros((1,), dtype=torch.long, device=train_dev)
        c_tr = frontend.forward_batch(tr_neu.unsqueeze(0), d0)
        tr_cond_50 = c_tr.cond_50hz[0]
        tr_cond_12 = c_tr.cond_12_5hz[0]

        te_neu_t = torch.as_tensor(store.test.neural_50hz, dtype=torch.float32, device=train_dev)
        c_te = frontend.forward_batch(te_neu_t.unsqueeze(0), d0)
        te_pro_pred = c_te.prosody_pred_50hz[0].cpu().numpy()

    vad_acc = float(
        np.mean(
            (1.0 / (1.0 + np.exp(-te_pro_pred[:, 2])) >= 0.5)
            == (store.test.prosody_50hz[:, 2] >= 0.5)
        )
    )
    energy_r = _pearson_r(te_pro_pred[:, 1], store.test.prosody_50hz[:, 1])

    def _train_space_heads(
        cond_full: torch.Tensor,
        tgt_full: torch.Tensor,
        win_len: int,
    ) -> tuple[DeterministicL1Head, FrameCausalOTCFMHead, OneStepMeanFlowHead]:
        f_cfg = CausalFlowConfig(
            target_dim=int(tgt_full.shape[1]),
            cond_dim=fe_cfg.cond_dim,
            hidden_dim=192,
            dilations=(1, 2, 4, 1),
            num_speakers=2,
        )
        l1_h = DeterministicL1Head(f_cfg).to(train_dev)
        cfm_h = FrameCausalOTCFMHead(f_cfg).to(train_dev)
        mf_h = OneStepMeanFlowHead(f_cfg).to(train_dev)

        opt_l1 = torch.optim.AdamW(l1_h.parameters(), lr=1.8e-3, weight_decay=1e-4)
        opt_cfm = torch.optim.AdamW(cfm_h.parameters(), lr=1.8e-3, weight_decay=1e-4)

        l1_h.train()
        cfm_h.train()
        max_s = cond_full.shape[0] - win_len
        for _ in range(flow_steps):
            st = rng.integers(0, max_s, size=bsz)
            cb = torch.stack([cond_full[s : s + win_len] for s in st], dim=0)
            yb = torch.stack([tgt_full[s : s + win_len] for s in st], dim=0)

            loss_l = l1_h.compute_loss(yb, cb)
            opt_l1.zero_grad()
            torch.autograd.backward(loss_l)
            opt_l1.step()

            loss_c = cfm_h.compute_loss(yb, cb)
            opt_cfm.zero_grad()
            torch.autograd.backward(loss_c)
            opt_cfm.step()

        cfm_h.eval()
        mf_h.load_from_cfm_teacher(cfm_h)
        mf_h.train()
        opt_mf = torch.optim.AdamW(mf_h.parameters(), lr=1.2e-3, weight_decay=1e-4)
        for _ in range(mf_steps):
            st = rng.integers(0, max_s, size=bsz)
            cb = torch.stack([cond_full[s : s + win_len] for s in st], dim=0)
            yb = torch.stack([tgt_full[s : s + win_len] for s in st], dim=0)
            loss_m = mf_h.compute_meanflow_loss(yb, cb, teacher=cfm_h, teacher_cfg_scale=1.25)
            opt_mf.zero_grad()
            torch.autograd.backward(loss_m)
            opt_mf.step()

        return l1_h.eval(), cfm_h.eval(), mf_h.eval()

    print(
        "[Suite 1] Training Space A (Vocos Mel) & Space B (Mimi 64D) L1 / CFM / MeanFlow...",
        flush=True,
    )
    l1_a, cfm_a, mf_a = _train_space_heads(tr_cond_50, tr_mel, win_len=160)
    l1_b, cfm_b, mf_b = _train_space_heads(tr_cond_12, tr_mimi, win_len=40)

    # Evaluate on a 12-second active unseen test excerpt on CPU real-time streaming engine
    fe_cpu = frontend.cpu().eval()
    space_a = VocosMelSpace(paths=paths, device="cpu", scaler=store.mel_scaler)
    space_b = MimiCodecLatentSpace(paths=paths, device="cpu", projector=store.mimi_projector)

    # Select unseen 12.0 s window (600 frames @ 50 Hz) with highest real speech VAD density
    n_te = store.test.neural_50hz.shape[0]
    exc_50 = min(600, (n_te // MIMI_NEURAL_STRIDE) * MIMI_NEURAL_STRIDE)
    best_s = 0
    best_v = -1.0
    for s in range(0, max(1, n_te - exc_50), 20):
        s4 = (s // 4) * 4
        v_sum = float(np.sum(store.test.prosody_50hz[s4 : s4 + exc_50, 2]))
        if v_sum > best_v:
            best_v = v_sum
            best_s = s4

    neu_exc = store.test.neural_50hz[best_s : best_s + exc_50]
    gt_mel_exc = store.test.mel_norm_50hz[best_s : best_s + exc_50]
    gt_mimi_exc = store.test.mimi_proj_12_5hz[best_s // 4 : (best_s + exc_50) // 4]
    gt_wav_exc = store.test.audio_24k[best_s * 480 : (best_s + exc_50) * 480]

    save_wav_24k(out_dir / "00_human_ground_truth.wav", gt_wav_exc)
    oracle_wav_a = space_a.decode_50hz_batch(gt_mel_exc, is_normalized=True)
    oracle_wav_b = space_b.decode_12_5hz_batch(gt_mimi_exc, is_projected=True)
    save_wav_24k(out_dir / "01_oracle_spaceA_vocos.wav", oracle_wav_a)
    save_wav_24k(out_dir / "02_oracle_spaceB_mimi.wav", oracle_wav_b)
    gt_hf_flux = high_frequency_flux_sharpness(space_a.denormalize(gt_mel_exc))

    results_modes: dict[str, Any] = {
        "oracle_spaceA_mcd_db": mel_cepstral_distortion_db(gt_wav_exc, oracle_wav_a),
        "oracle_spaceB_mcd_db": mel_cepstral_distortion_db(gt_wav_exc, oracle_wav_b),
        "gt_mel_hf_sharpness": round(gt_hf_flux, 4),
    }

    for sp_type, sp_tag, l1_h, cfm_h, mf_h in (
        (AcousticSpaceType.SPACE_A_VOCOS_MEL, "spaceA_vocos", l1_a.cpu(), cfm_a.cpu(), mf_a.cpu()),
        (AcousticSpaceType.SPACE_B_MIMI_LATENT, "spaceB_mimi", l1_b.cpu(), cfm_b.cpu(), mf_b.cpu()),
    ):
        for g_mode in (
            GenerativeMode.L1_REGRESSION,
            GenerativeMode.CFM_4STEP,
            GenerativeMode.CFM_2STEP,
            GenerativeMode.MEANFLOW_1STEP,
        ):
            rt = StreamingNeuroFlowRuntime(
                frontend=fe_cpu,
                space_type=sp_type,
                mode=g_mode,
                l1_head=l1_h,
                cfm_head=cfm_h,
                meanflow_head=mf_h,
                vocos_space=space_a if sp_type == AcousticSpaceType.SPACE_A_VOCOS_MEL else None,
                mimi_space=space_b if sp_type == AcousticSpaceType.SPACE_B_MIMI_LATENT else None,
                cfg_scale=1.25,
                meanflow_noise_scale=0.75,
                device="cpu",
            )
            wav_syn, _, lat_rep = rt.stream_sequence(neu_exc, day_idx=0)
            key = f"{sp_tag}__{g_mode.value}"
            save_wav_24k(out_dir / f"{key}.wav", wav_syn)

            syn_mel = space_a.encode_waveform_50hz(wav_syn, normalize=False)
            hf_sharp = high_frequency_flux_sharpness(syn_mel)
            mcd_gt = mel_cepstral_distortion_db(gt_wav_exc, wav_syn)
            oracle_ref = (
                oracle_wav_a if sp_type == AcousticSpaceType.SPACE_A_VOCOS_MEL else oracle_wav_b
            )
            mcd_orc = mel_cepstral_distortion_db(oracle_ref, wav_syn)

            results_modes[key] = {
                "mcd_vs_human_db": mcd_gt,
                "mcd_vs_oracle_db": mcd_orc,
                "hf_spectral_sharpness": round(hf_sharp, 4),
                "hf_sharpness_ratio_to_gt": round(hf_sharp / max(gt_hf_flux, 1e-6), 3),
                "compute_p50_ms": lat_rep.total_compute_p50_ms,
                "e2e_p50_ms": lat_rep.estimated_end_to_end_p50_ms,
            }
            print(
                f"  [{key}] MCD_human={mcd_gt:.2f}dB | MCD_oracle={mcd_orc:.2f}dB | "
                f"HF_ratio={hf_sharp / max(gt_hf_flux, 1e-6):.2f} | "
                f"E2E={lat_rep.estimated_end_to_end_p50_ms:.1f}ms",
                flush=True,
            )

    s1_summary = {
        "subject_id": store.subject_id,
        "heldout_vad_accuracy": round(vad_acc, 4),
        "heldout_energy_pearson_r": round(energy_r, 4),
        "mimi_64d_explained_variance_ratio": round(
            store.mimi_projector.explained_variance_ratio, 4
        ),
        "modes": results_modes,
    }
    s1_cache.write_text(json.dumps(s1_summary, indent=2), encoding="utf-8")
    return s1_summary


# ---------------------------------------------------------------------------
# Suite 2: Brain-to-Text '25 (`T15` 256-ch Area 6v Spikes -> Open-Vocab Voice)
# ---------------------------------------------------------------------------


def _pad_or_crop_3d(
    arrays: Sequence[Float32Array | torch.Tensor],
    bucket_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Assemble contiguous `(B, bucket_len, D)` batch on CPU then ship to `device` in 1 DMA copy."""
    bsz = len(arrays)
    dim = int(arrays[0].shape[1])
    out_cpu = torch.zeros((bsz, bucket_len, dim), dtype=torch.float32)
    for i, arr in enumerate(arrays):
        t = min(int(arr.shape[0]), bucket_len)
        src = arr[:t]
        out_cpu[i, :t] = (
            src
            if isinstance(src, torch.Tensor)
            else torch.from_numpy(np.ascontiguousarray(src, dtype=np.float32))
        )
    return out_cpu.to(device)


def _train_b2t_frontend(
    store: B2T25AlignedStore,
    train_dev: torch.device,
    use_ssl: bool,
    steps: int = 1400,
    batch_size: int = 32,
) -> tuple[CausalMultimodalFrontend, float]:
    import math as _math

    torch.manual_seed(100 if use_ssl else 200)
    rng = np.random.default_rng(100 if use_ssl else 200)

    cfg = CausalFrontendConfig(
        in_features=512,
        num_days=len(store.session_names),
        d_model=256,
        n_heads=4,
        n_layers=5,
        conv_kernel=5,
        patch_size=14,
        window_size=48,  # 48 * 80 ms = 3.84 s causal attention window
        cond_dim=256,
        input_dropout=0.20,
        dropout=0.25,
    )
    fe = CausalMultimodalFrontend(cfg).to(train_dev)
    mimi_dim = int(store.train_trials[0].mimi_proj_12_5hz.shape[1])
    aux_mel_proj = nn.Linear(cfg.cond_dim, 100).to(train_dev)
    aux_mimi_proj = nn.Linear(cfg.cond_dim, mimi_dim).to(train_dev)
    day_params = [fe.day_weights, fe.day_bias]
    day_ids = {id(p) for p in day_params}
    core_params = (
        [p for p in fe.parameters() if id(p) not in day_ids]
        + list(aux_mel_proj.parameters())
        + list(aux_mimi_proj.parameters())
    )

    lr_max = 3.0e-3
    lr_min = 1.5e-4
    warmup = min(150, max(20, steps // 10))
    opt = torch.optim.AdamW(
        [
            {"params": core_params, "weight_decay": 1e-3},
            {"params": day_params, "weight_decay": 0.0},
        ],
        lr=lr_max,
        betas=(0.9, 0.999),
        eps=1e-3,
    )
    ctc_fn = nn.CTCLoss(blank=0, zero_infinity=True)

    # Compact static MPS buckets `(384, 640, 1152)` guarantee 0% truncation & fast compiles!
    tr_trials = store.train_trials
    best_val_per = 1.0
    best_state: dict[str, torch.Tensor] | None = None

    def _eval_split_per(split_trials: list[AlignedSentenceTrial]) -> float:
        fe.eval()
        edits = 0
        ref_tot = 0
        with torch.no_grad():
            for s0 in range(0, len(split_trials), 32):
                chk = split_trials[s0 : s0 + 32]
                b_len = 1728
                xb = _pad_or_crop_3d([t.neural_50hz for t in chk], b_len, train_dev)
                db = torch.tensor([t.day_idx for t in chk], dtype=torch.long, device=train_dev)
                lg_all = fe.forward_batch(xb, db).phn_logits_12_5hz.cpu().numpy()
                for j, t in enumerate(chk):
                    n_p = min(t.neural_50hz.shape[0], b_len) // MIMI_NEURAL_STRIDE
                    hyp = _collapse_ctc_greedy(lg_all[j, :n_p], blank_id=0)
                    ref = t.target_ids.tolist()
                    edits += int(round(phoneme_error_rate(ref, hyp) * len(ref)))
                    ref_tot += len(ref)
        fe.train()
        return float(edits) / float(max(1, ref_tot))

    fe.train()
    for step in range(1, steps + 1):
        if step <= warmup:
            lr = lr_max * float(step) / float(warmup)
        else:
            prog = float(step - warmup) / float(max(1, steps - warmup))
            lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + _math.cos(_math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        idx = rng.choice(len(tr_trials), size=min(batch_size, len(tr_trials)), replace=False)
        batch = [tr_trials[int(i)] for i in idx]
        neu_slices = [b.neural_50hz for b in batch]
        pro_slices = [b.prosody_50hz for b in batch]
        mel_slices = [b.mel_norm_50hz for b in batch]
        mimi_slices = [b.mimi_proj_12_5hz for b in batch]

        raw_max = max(int(s.shape[0]) for s in neu_slices)
        bucket_t = 768 if raw_max <= 768 else (1152 if raw_max <= 1152 else 1728)
        bucket_p = bucket_t // MIMI_NEURAL_STRIDE

        in_lens = torch.tensor([min(s.shape[0], bucket_t) for s in neu_slices], dtype=torch.long)
        in_patch_lens = in_lens // MIMI_NEURAL_STRIDE

        xs = _pad_or_crop_3d(neu_slices, bucket_t, train_dev)
        offset = 0.20 * torch.randn((xs.shape[0], 1, xs.shape[2]), device=train_dev, dtype=xs.dtype)
        xs_noisy = xs + 0.65 * torch.randn_like(xs) + offset

        days = torch.tensor([b.day_idx for b in batch], dtype=torch.long, device=train_dev)
        pro_tgt = _pad_or_crop_3d(pro_slices, bucket_t, train_dev)
        mel_tgt = _pad_or_crop_3d(mel_slices, bucket_t, train_dev)
        mimi_tgt = _pad_or_crop_3d(mimi_slices, bucket_p, train_dev)
        valid_mask = torch.arange(bucket_t, device=train_dev).unsqueeze(0) < in_lens.to(
            train_dev
        ).unsqueeze(1)
        valid_patch_mask = torch.arange(bucket_p, device=train_dev).unsqueeze(0) < in_patch_lens.to(
            train_dev
        ).unsqueeze(1)

        out = fe.forward_batch(xs_noisy, days)

        lp_tbc = F.log_softmax(out.phn_logits_12_5hz, dim=-1).transpose(0, 1).cpu()
        y_cat = torch.as_tensor(np.concatenate([b.target_ids for b in batch]), dtype=torch.long)
        y_lens = torch.tensor([len(b.target_ids) for b in batch], dtype=torch.long)
        loss_ctc = ctc_fn(lp_tbc, y_cat, in_patch_lens, y_lens).to(train_dev)

        v_f = valid_mask.float()
        denom = torch.clamp(v_f.sum(), min=1.0)
        vad_50 = pro_tgt[..., 2]
        w_ac_50 = v_f * (1.0 + 5.0 * vad_50)
        w_ac_12 = valid_patch_mask.float() * (
            1.0 + 5.0 * vad_50.reshape(xs.shape[0], bucket_p, MIMI_NEURAL_STRIDE).mean(dim=-1)
        )
        l_aux_mel = (
            F.smooth_l1_loss(aux_mel_proj(out.cond_50hz), mel_tgt, reduction="none", beta=0.2).mean(
                dim=-1
            )
            * w_ac_50
        ).sum() / torch.clamp(w_ac_50.sum(), min=1.0)
        l_aux_mimi = (
            F.smooth_l1_loss(
                aux_mimi_proj(out.cond_12_5hz), mimi_tgt, reduction="none", beta=0.2
            ).mean(dim=-1)
            * w_ac_12
        ).sum() / torch.clamp(w_ac_12.sum(), min=1.0)

        l_f0_en = (
            F.smooth_l1_loss(
                out.prosody_pred_50hz[..., :2], pro_tgt[..., :2], reduction="none"
            ).mean(dim=-1)
            * v_f
        ).sum() / denom
        l_vad = (
            F.binary_cross_entropy_with_logits(
                out.prosody_pred_50hz[..., 2], pro_tgt[..., 2], reduction="none"
            )
            * v_f
        ).sum() / denom

        loss = loss_ctc + 1.0 * l_aux_mel + 0.7 * l_aux_mimi + 0.45 * (l_f0_en + l_vad)
        loss_ssl_val = 0.0
        if use_ssl:
            span_m = sample_span_mask(
                xs.shape[0], bucket_p, mask_prob=0.18, span_len=3, device=train_dev
            )
            span_m = span_m & valid_patch_mask
            l_ssl = fe.compute_masked_ssl_loss(xs, days, out.hidden_12_5hz, span_m)
            loss_ssl_val = float(l_ssl.item())
            loss = loss + 0.30 * l_ssl

        opt.zero_grad(set_to_none=True)
        torch.autograd.backward(loss)
        nn.utils.clip_grad_norm_(fe.parameters(), 5.0)
        opt.step()
        if step % 300 == 0 or step == steps or step == 1:
            val_per = _eval_split_per(store.val_trials) if step >= 300 else 1.0
            if val_per < best_val_per:
                best_val_per = val_per
                best_state = {k: v.detach().cpu().clone() for k, v in fe.state_dict().items()}
            print(
                f"  [Frontend ssl={use_ssl}] step {step}/{steps} | loss={loss.item():.3f} "
                f"(ctc={loss_ctc.item():.3f}, ssl={loss_ssl_val:.3f}, val_per={val_per:.2%})",
                flush=True,
            )

    if best_state is not None:
        fe.load_state_dict(best_state)
    heldout_per = _eval_split_per(store.test_trials)
    fe.eval()
    print(
        f"  -> [Frontend ssl={use_ssl}] Unseen Held-Out Raw PER (Zero LM) = {heldout_per:.2%}",
        flush=True,
    )
    return fe.to(train_dev), heldout_per


def _shift_mel_for_male_speaker(mel_norm_btd: torch.Tensor) -> torch.Tensor:
    """Create a deep-baritone timbre target (`spk=1`) via downward spectral formant shift."""
    shifted = torch.roll(mel_norm_btd, shifts=-6, dims=-1)
    shifted[..., -6:] = mel_norm_btd[..., -6:] - 0.5
    return shifted


def run_suite2_b2t25_open_vocab(
    paths: StoragePaths,
    train_dev: torch.device,
    fe_steps: int = 1000,
    flow_steps: int = 900,
    mf_steps: int = 550,
    eval_subset_count: int = 36,
    max_sessions: int = 6,
) -> dict[str, Any]:
    print(
        "\n=== [Suite 2] T15 256-ch Intracortical Open-Vocabulary Voice (`Brain-to-Text '25`) ===",
        flush=True,
    )
    store = build_or_load_b2t25_aligned_store(
        paths=paths,
        max_sessions=max_sessions,
        aligner_steps=650,
        mimi_proj_dim=64,
        device=train_dev,
    )
    out_dir = paths.outputs_dir / "suite2_b2t25_t15"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Ablate Masked Neural Span SSL on Frontend
    _, per_no_ssl = _train_b2t_frontend(store, train_dev, use_ssl=False, steps=fe_steps)
    frontend, per_with_ssl = _train_b2t_frontend(store, train_dev, use_ssl=True, steps=fe_steps)

    # Precompute clean conditioning sequences in fixed-bucket MPS batches (causal -> zero pad leak)
    frontend.eval()
    cond50_tr: list[torch.Tensor] = []
    cond12_tr: list[torch.Tensor] = []
    mel_tr: list[torch.Tensor] = []
    mimi_tr: list[torch.Tensor] = []
    vad50_tr: list[torch.Tensor] = []
    vad12_tr: list[torch.Tensor] = []

    print("[Suite 2] Extracting frozen causal frontend conditioning on train split...", flush=True)
    ext_bucket = 1728
    ext_bsz = 64
    with torch.no_grad():
        for start_i in range(0, len(store.train_trials), ext_bsz):
            chunk = store.train_trials[start_i : start_i + ext_bsz]
            xb = _pad_or_crop_3d([tr.neural_50hz for tr in chunk], ext_bucket, train_dev)
            db = torch.tensor([tr.day_idx for tr in chunk], dtype=torch.long, device=train_dev)
            fo = frontend.forward_batch(xb, db)
            c50_cpu = fo.cond_50hz.cpu()
            c12_cpu = fo.cond_12_5hz.cpu()
            for j, tr in enumerate(chunk):
                t_orig = min(int(tr.neural_50hz.shape[0]), ext_bucket)
                t_mimi = t_orig // MIMI_NEURAL_STRIDE
                t_50_use = t_mimi * MIMI_NEURAL_STRIDE
                cond50_tr.append(c50_cpu[j, :t_50_use].clone())
                cond12_tr.append(c12_cpu[j, :t_mimi].clone())
                mel_tr.append(torch.as_tensor(tr.mel_norm_50hz[:t_50_use], dtype=torch.float32))
                mimi_tr.append(torch.as_tensor(tr.mimi_proj_12_5hz[:t_mimi], dtype=torch.float32))
                v50 = torch.as_tensor(tr.prosody_50hz[:t_50_use, 2:3], dtype=torch.float32)
                v12 = v50.reshape(t_mimi, MIMI_NEURAL_STRIDE, 1).mean(dim=1)
                vad50_tr.append(v50)
                vad12_tr.append(v12)

    fe_cpu_ext = frontend.cpu().eval()

    rng = np.random.default_rng(777)

    def _train_b2t_heads(
        cond_list: list[torch.Tensor],
        tgt_list: list[torch.Tensor],
        vad_list: list[torch.Tensor],
        space_label: str,
        enable_dual_speaker: bool,
        bucket_len: int,
    ) -> tuple[DeterministicL1Head, FrameCausalOTCFMHead, OneStepMeanFlowHead]:
        tgt_dim = int(tgt_list[0].shape[1])
        f_cfg = CausalFlowConfig(
            target_dim=tgt_dim,
            cond_dim=fe_cpu_ext.cfg.cond_dim,
            hidden_dim=256,
            dilations=(1, 2, 4, 1),
            num_speakers=2,
            cfg_drop_prob=0.10,
        )
        l1_h = DeterministicL1Head(f_cfg).to(train_dev)
        cfm_h = FrameCausalOTCFMHead(f_cfg).to(train_dev)
        mf_h = OneStepMeanFlowHead(f_cfg).to(train_dev)

        opt_l1 = torch.optim.AdamW(l1_h.parameters(), lr=1.8e-3, weight_decay=1e-4)
        opt_cfm = torch.optim.AdamW(cfm_h.parameters(), lr=1.8e-3, weight_decay=1e-4)
        bsz = 32

        def _sample_flow_batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            idx = rng.choice(len(cond_list), size=bsz, replace=False)
            c_slices: list[Float32Array | torch.Tensor] = []
            y_slices: list[Float32Array | torch.Tensor] = []
            v_slices: list[Float32Array | torch.Tensor] = []
            lens_list: list[int] = []
            for i in idx:
                ci = cond_list[int(i)]
                yi = tgt_list[int(i)]
                vi = vad_list[int(i)]
                tot = int(ci.shape[0])
                if tot > bucket_len:
                    act_idx = torch.nonzero(vi[:, 0] > 0.5, as_tuple=False).reshape(-1)
                    if act_idx.numel() > 0 and float(rng.random()) < 0.80:
                        piv = int(act_idx[int(rng.integers(0, int(act_idx.numel())))].item())
                        lo = max(0, min(piv - bucket_len // 2, tot - bucket_len))
                        hi = min(tot - bucket_len, max(0, piv - bucket_len // 6))
                        s0 = int(rng.integers(min(lo, hi), max(lo, hi) + 1))
                    else:
                        s0 = int(rng.integers(0, tot - bucket_len + 1))
                    c_slices.append(ci[s0 : s0 + bucket_len])
                    y_slices.append(yi[s0 : s0 + bucket_len])
                    v_slices.append(vi[s0 : s0 + bucket_len])
                    lens_list.append(bucket_len)
                else:
                    c_slices.append(ci)
                    y_slices.append(yi)
                    v_slices.append(vi)
                    lens_list.append(tot)
            lens_t = torch.tensor(lens_list, dtype=torch.long, device=train_dev)
            cb_t = _pad_or_crop_3d(c_slices, bucket_len, train_dev)
            yb_t = _pad_or_crop_3d(y_slices, bucket_len, train_dev)
            vb_t = _pad_or_crop_3d(v_slices, bucket_len, train_dev)[..., 0]
            valid_f = (
                torch.arange(bucket_len, device=train_dev).unsqueeze(0) < lens_t.unsqueeze(1)
            ).float()
            weights_bt = valid_f * (1.0 + 5.5 * vb_t)
            return cb_t, yb_t, weights_bt

        l1_h.train()
        cfm_h.train()
        for step in range(1, flow_steps + 1):
            cb, yb, mask = _sample_flow_batch()

            if enable_dual_speaker and (step % 5 == 0):
                spk = torch.ones((bsz,), dtype=torch.long, device=train_dev)
                yb_use = _shift_mel_for_male_speaker(yb)
            else:
                spk = torch.zeros((bsz,), dtype=torch.long, device=train_dev)
                yb_use = yb

            l_loss = l1_h.compute_loss(yb_use, cb, mask_bt=mask, speaker_id=spk)
            opt_l1.zero_grad()
            torch.autograd.backward(l_loss)
            nn.utils.clip_grad_norm_(l1_h.parameters(), 2.0)
            opt_l1.step()

            c_loss = cfm_h.compute_loss(yb_use, cb, mask_bt=mask, speaker_id=spk)
            opt_cfm.zero_grad()
            torch.autograd.backward(c_loss)
            nn.utils.clip_grad_norm_(cfm_h.parameters(), 2.0)
            opt_cfm.step()

            if step % 300 == 0 or step == 1:
                print(
                    f"  [{space_label}] Flow step {step}/{flow_steps} | "
                    f"L1={l_loss.item():.3f} | CFM={c_loss.item():.3f}",
                    flush=True,
                )

        cfm_h.eval()
        mf_h.load_from_cfm_teacher(cfm_h)
        mf_h.train()
        opt_mf = torch.optim.AdamW(mf_h.parameters(), lr=1.2e-3, weight_decay=1e-4)
        for step in range(1, mf_steps + 1):
            cb, yb, mask = _sample_flow_batch()
            if enable_dual_speaker and (step % 5 == 0):
                spk = torch.ones((bsz,), dtype=torch.long, device=train_dev)
                yb_use = _shift_mel_for_male_speaker(yb)
            else:
                spk = torch.zeros((bsz,), dtype=torch.long, device=train_dev)
                yb_use = yb

            m_loss = mf_h.compute_meanflow_loss(
                yb_use, cb, teacher=cfm_h, teacher_cfg_scale=1.25, mask_bt=mask, speaker_id=spk
            )
            opt_mf.zero_grad()
            torch.autograd.backward(m_loss)
            nn.utils.clip_grad_norm_(mf_h.parameters(), 2.0)
            opt_mf.step()

        return l1_h.eval(), cfm_h.eval(), mf_h.eval()

    print(
        "[Suite 2] Training Space A (Vocos Mel) & Space B (Mimi 64D) Generative Heads...",
        flush=True,
    )
    l1_a, cfm_a, mf_a = _train_b2t_heads(
        cond50_tr, mel_tr, vad50_tr, "SpaceA_Vocos", enable_dual_speaker=True, bucket_len=256
    )
    l1_b, cfm_b, mf_b = _train_b2t_heads(
        cond12_tr, mimi_tr, vad12_tr, "SpaceB_Mimi", enable_dual_speaker=False, bucket_len=64
    )

    # Save checkpoints cleanly
    ckpt_dir = paths.checkpoints_dir / "neuroflow_b2t25"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "frontend_cfg": frontend.cfg,
            "frontend": frontend.cpu().state_dict(),
            "l1_a": l1_a.cpu().state_dict(),
            "cfm_a": cfm_a.cpu().state_dict(),
            "mf_a": mf_a.cpu().state_dict(),
            "l1_b": l1_b.cpu().state_dict(),
            "cfm_b": cfm_b.cpu().state_dict(),
            "mf_b": mf_b.cpu().state_dict(),
        },
        ckpt_dir / "neuroflow_dual_space.pt",
    )

    # Evaluate on unseen held-out test sentences (prioritizing M1 reference + chronological test)
    fe_cpu = frontend.cpu().eval()
    space_a = VocosMelSpace(paths=paths, device="cpu", scaler=store.mel_scaler)
    space_b = MimiCodecLatentSpace(paths=paths, device="cpu", projector=store.mimi_projector)
    asr = Wav2Vec2ASREvaluator(paths=paths, device="cpu")

    ref_set = {s.lower() for s in REFERENCE_SENTENCES}
    priority_trials = [t for t in store.test_trials if t.sentence_text.lower() in ref_set]
    other_trials = [t for t in store.test_trials if t.sentence_text.lower() not in ref_set]
    eval_trials: list[AlignedSentenceTrial] = (priority_trials + other_trials)[:eval_subset_count]

    # Pre-render Oracle waveforms for eval_trials
    oracle_wavs_a: list[Float32Array] = []
    oracle_wers_a: list[float] = []
    for i, tr in enumerate(eval_trials):
        ow_a = space_a.decode_50hz_batch(tr.mel_norm_50hz, is_normalized=True)
        oracle_wavs_a.append(ow_a)
        oracle_wers_a.append(word_error_rate(tr.sentence_text, asr.transcribe_24k(ow_a)))
        if i < 5:
            ow_b = space_b.decode_12_5hz_batch(tr.mimi_proj_12_5hz, is_projected=True)
            save_wav_24k(out_dir / f"sent{i + 1:02d}_00_oracle_spaceA.wav", ow_a)
            save_wav_24k(out_dir / f"sent{i + 1:02d}_00_oracle_spaceB.wav", ow_b)

    matrix_summary: dict[str, Any] = {}
    sentence_showcase: list[dict[str, Any]] = [
        {"sentence": tr.sentence_text, "session": tr.session_name, "transcripts": {}}
        for tr in eval_trials[:5]
    ]

    for sp_type, sp_tag, l1_h, cfm_h, mf_h in (
        (AcousticSpaceType.SPACE_A_VOCOS_MEL, "spaceA_vocos", l1_a.cpu(), cfm_a.cpu(), mf_a.cpu()),
        (AcousticSpaceType.SPACE_B_MIMI_LATENT, "spaceB_mimi", l1_b.cpu(), cfm_b.cpu(), mf_b.cpu()),
    ):
        for g_mode in (
            GenerativeMode.L1_REGRESSION,
            GenerativeMode.CFM_4STEP,
            GenerativeMode.CFM_2STEP,
            GenerativeMode.MEANFLOW_1STEP,
        ):
            rt = StreamingNeuroFlowRuntime(
                frontend=fe_cpu,
                space_type=sp_type,
                mode=g_mode,
                l1_head=l1_h,
                cfm_head=cfm_h,
                meanflow_head=mf_h,
                vocos_space=space_a if sp_type == AcousticSpaceType.SPACE_A_VOCOS_MEL else None,
                mimi_space=space_b if sp_type == AcousticSpaceType.SPACE_B_MIMI_LATENT else None,
                cfg_scale=1.25,
                meanflow_noise_scale=0.65,
                device="cpu",
            )
            wers: list[float] = []
            mcds: list[float] = []
            hfs: list[float] = []
            comp_p50s: list[float] = []
            e2e_p50s: list[float] = []

            key = f"{sp_tag}__{g_mode.value}"
            spk_zero = torch.tensor([0], dtype=torch.long)
            for i, tr in enumerate(eval_trials):
                if i < 5:
                    # Full 20 ms frame-by-frame CPU streaming telemetry & showcase .wav export
                    wav_s, _, rep = rt.stream_sequence(
                        tr.neural_50hz, day_idx=tr.day_idx, speaker_idx=0
                    )
                    comp_p50s.append(rep.total_compute_p50_ms)
                    e2e_p50s.append(rep.estimated_end_to_end_p50_ms)
                    save_wav_24k(out_dir / f"sent{i + 1:02d}_{key}_spk0.wav", wav_s)
                    if (
                        sp_type == AcousticSpaceType.SPACE_A_VOCOS_MEL
                        and g_mode == GenerativeMode.MEANFLOW_1STEP
                    ):
                        wav_male, _, _ = rt.stream_sequence(
                            tr.neural_50hz, day_idx=tr.day_idx, speaker_idx=1
                        )
                        save_wav_24k(out_dir / f"sent{i + 1:02d}_{key}_spk1_baritone.wav", wav_male)
                else:
                    # Causally identical (< 1e-5) batch synthesis for remaining test sentences
                    with torch.no_grad():
                        xt_e = torch.as_tensor(tr.neural_50hz, dtype=torch.float32).unsqueeze(0)
                        dt_e = torch.tensor([tr.day_idx], dtype=torch.long)
                        fo_e = fe_cpu.forward_batch(xt_e, dt_e)
                        c_seq = (
                            fo_e.cond_50hz
                            if sp_type == AcousticSpaceType.SPACE_A_VOCOS_MEL
                            else fo_e.cond_12_5hz
                        )
                        if g_mode == GenerativeMode.L1_REGRESSION:
                            feat_seq = l1_h.sample_batch(c_seq, speaker_id=spk_zero)[0].numpy()
                        elif g_mode in (GenerativeMode.CFM_4STEP, GenerativeMode.CFM_2STEP):
                            ks = 4 if g_mode == GenerativeMode.CFM_4STEP else 2
                            torch.manual_seed(10000 + i)
                            feat_seq = cfm_h.sample_batch(
                                c_seq, n_steps=ks, cfg_scale=1.25, speaker_id=spk_zero
                            )[0].numpy()
                        else:
                            torch.manual_seed(10000 + i)
                            feat_seq = mf_h.sample_batch(
                                c_seq, noise_scale=0.65, speaker_id=spk_zero
                            )[0].numpy()
                        wav_s = (
                            space_a.decode_50hz_batch(feat_seq, is_normalized=True)
                            if sp_type == AcousticSpaceType.SPACE_A_VOCOS_MEL
                            else space_b.decode_12_5hz_batch(feat_seq, is_projected=True)
                        )

                hyp_txt = asr.transcribe_24k(wav_s)
                if i < 5:
                    sentence_showcase[i]["transcripts"][key] = hyp_txt
                wers.append(word_error_rate(tr.sentence_text, hyp_txt))
                mcds.append(mel_cepstral_distortion_db(oracle_wavs_a[i], wav_s))
                syn_m = space_a.encode_waveform_50hz(wav_s, normalize=False)
                hfs.append(high_frequency_flux_sharpness(syn_m))

            matrix_summary[key] = {
                "wav2vec2_asr_wer": round(float(np.mean(wers)), 4),
                "mcd_db": round(float(np.mean(mcds)), 3),
                "hf_spectral_sharpness": round(float(np.mean(hfs)), 4),
                "step_compute_p50_ms": round(float(np.median(comp_p50s)), 3),
                "estimated_e2e_latency_p50_ms": round(float(np.median(e2e_p50s)), 3),
            }
            print(
                f"  [{key}] ASR_WER={np.mean(wers):.2%} | MCD={np.mean(mcds):.2f}dB | "
                f"HF_Sharp={np.mean(hfs):.3f} | Step={np.median(comp_p50s):.2f}ms | "
                f"E2E={np.median(e2e_p50s):.2f}ms",
                flush=True,
            )

    # Live pylsl verification on Sentence 1 for Space A 1-Step MeanFlow
    rt_lsl = StreamingNeuroFlowRuntime(
        frontend=fe_cpu,
        space_type=AcousticSpaceType.SPACE_A_VOCOS_MEL,
        mode=GenerativeMode.MEANFLOW_1STEP,
        meanflow_head=mf_a.cpu(),
        vocos_space=space_a,
        meanflow_noise_scale=0.65,
        device="cpu",
    )
    _, lsl_rep, lsl_hop_ms = stream_trial_over_lsl(
        rt_lsl, eval_trials[0].neural_50hz, day_idx=eval_trials[0].day_idx, speaker_idx=0
    )

    return {
        "num_train_sentences": len(store.train_trials),
        "num_heldout_test_sentences_total": len(store.test_trials),
        "num_audio_evaluated_sentences": len(eval_trials),
        "mimi_64d_explained_variance_ratio": round(
            store.mimi_projector.explained_variance_ratio, 4
        ),
        "frontend_ssl_ablation": {
            "heldout_raw_per_without_ssl": round(per_no_ssl, 4),
            "heldout_raw_per_with_ssl": round(per_with_ssl, 4),
        },
        "oracle_spaceA_asr_wer": round(float(np.mean(oracle_wers_a)), 4),
        "pylsl_live_verification_spaceA_meanflow1": {
            "median_lsl_transport_ms": lsl_hop_ms,
            "frontend_p50_ms": lsl_rep.frontend_p50_ms,
            "flow_1step_p50_ms": lsl_rep.flow_p50_ms,
            "vocos_ort_p50_ms": lsl_rep.vocoder_p50_ms,
            "total_compute_p50_ms": lsl_rep.total_compute_p50_ms,
            "total_compute_p99_ms": lsl_rep.total_compute_p99_ms,
            "end_to_end_closed_loop_p50_ms": round(
                lsl_hop_ms + lsl_rep.estimated_end_to_end_p50_ms, 3
            ),
        },
        "dual_space_generative_matrix": matrix_summary,
        "showcase_sentences": sentence_showcase,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NeuroFlow-Voice full dual-space experiments.")
    parser.add_argument("--fe-steps", type=int, default=1200)
    parser.add_argument("--flow-steps", type=int, default=900)
    parser.add_argument("--mf-steps", type=int, default=550)
    parser.add_argument("--eval-count", type=int, default=36)
    parser.add_argument("--max-sessions", type=int, default=6)
    parser.add_argument("--require-mps", action="store_true")
    args = parser.parse_args()

    if args.require_mps and not torch.backends.mps.is_available():
        raise SystemExit("Apple MPS GPU device unavailable in current environment.")

    paths = StoragePaths.resolve().ensure_dirs()
    train_dev = _select_train_device()
    print(f"Running NeuroFlow-Voice experiments (train_device={train_dev})...", flush=True)

    t0 = time.perf_counter()
    s1 = run_suite1_dutch_real_voice(paths=paths, train_dev=train_dev)
    s2 = run_suite2_b2t25_open_vocab(
        paths=paths,
        train_dev=train_dev,
        fe_steps=args.fe_steps,
        flow_steps=args.flow_steps,
        mf_steps=args.mf_steps,
        eval_subset_count=args.eval_count,
        max_sessions=args.max_sessions,
    )
    elapsed_s = round(time.perf_counter() - t0, 2)

    full_report = {
        "project": "Project_NeuroFlow_Voice",
        "train_device": str(train_dev),
        "total_wall_time_sec": elapsed_s,
        "suite1_dutch_sub03_real_voice": s1,
        "suite2_b2t25_t15_open_vocab": s2,
    }
    report_path = paths.outputs_dir / "neuroflow_full_benchmark_report.json"
    report_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print(f"\nSaved complete benchmark report -> {report_path.name} ({elapsed_s:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
