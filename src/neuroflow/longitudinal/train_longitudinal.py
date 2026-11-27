"""Phase 2 40-Session Longitudinal SSL Pretraining, 5-Min Drift Calibration & S1/S2 Voice Bridge.

Implements Milestones F5 & F6:
  1. Scales `CausalMultimodalFrontend` to `(d_model=384, n_layers=6, n_heads=6, window_size=56)`.
  2. Runs Stage 2a Unsupervised `Masked Neural Span Reconstruction` across all 40 sessions
     followed by Stage 2b Supervised `CTC + Prosody` (`SAPPI`) fine-tuning, comparing against
     `40-Session (No SSL)` and the `6-Session` baseline (`18.72%` PER).
  3. Evaluates `1 / 2.5 / 5-minute` (`10 / 25 / 50` trials) Rapid Calibration on the **5 unseen
     future chronic-drift sessions** (`2025.01 – 2025.04`) with 99% of backbone weights frozen.
  4. Bridges the 40-session neural decoder into the frozen Phase 1 `LibriTTS-R` Multi-Speaker
     `1-Step MeanFlow` prior across `Mode S1 (< 36 ms)` and `Mode S2 (~160 ms)` + `pylsl`.
"""

from __future__ import annotations

import copy
import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import nn

from neuroflow.acoustic_prior import PretrainedAudioPriorBundle
from neuroflow.config import StoragePaths
from neuroflow.dsp import TrainSplitScaler
from neuroflow.eval import (
    Wav2Vec2ASREvaluator,
    high_frequency_flux_sharpness,
    phoneme_error_rate,
    save_wav_24k,
    word_error_rate,
)
from neuroflow.frontend import (
    CausalFrontendConfig,
    CausalMultimodalFrontend,
    SessionAffineReadIn,
    sample_span_mask,
)
from neuroflow.longitudinal.sharded_b2t_store import (
    LongitudinalB2TStore,
    LongitudinalTrial,
)
from neuroflow.runtime import (
    DualClockSAPPIRuntime,
    GenerativeMode,
    SAPPIClockMode,
    stream_sappi_trial_over_lsl,
)
from neuroflow.sappi import B2T_SIL_ID, StreamingLexiconSnapper
from neuroflow.vocoder import (
    MIMI_NEURAL_STRIDE,
    AcousticSpaceType,
    MimiCodecLatentSpace,
    VocosMelSpace,
)

Float32Array = npt.NDArray[np.float32]

SIX_SESSION_V1_NAMES: frozenset[str] = frozenset(
    {
        "t15.2023.08.13",
        "t15.2023.08.18",
        "t15.2023.08.20",
        "t15.2023.08.25",
        "t15.2023.08.27",
        "t15.2023.09.01",
    }
)


@dataclass(frozen=True, slots=True)
class LongitudinalFrontendResult:
    """Trained 40-session `CausalMultimodalFrontend` & scaling-law metrics."""

    frontend_ssl: CausalMultimodalFrontend
    scaling_metrics: dict[str, Any]


def _collapse_ctc_greedy(logits_nc: Float32Array, blank_id: int = 0) -> list[int]:
    ids = np.argmax(logits_nc, axis=-1).tolist()
    out: list[int] = []
    prev = -1
    for i in ids:
        if i != prev and i != blank_id:
            out.append(int(i))
        prev = i
    return out


def _pad_trials_f16_to_dev(
    trials: Sequence[LongitudinalTrial],
    bucket_len: int,
    device: torch.device,
    scaler_override: TrainSplitScaler | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz = len(trials)
    x_cpu = torch.zeros((bsz, bucket_len, 512), dtype=torch.float32)
    lens: list[int] = []
    for i, tr in enumerate(trials):
        t_use = min(int(tr.neural_f16.shape[0]), bucket_len)
        arr = tr.neural_f16[:t_use].astype(np.float32)
        if scaler_override is not None:
            arr = np.clip(scaler_override.transform(arr), -12.0, 12.0)
        x_cpu[i, :t_use] = torch.from_numpy(arr)
        lens.append(t_use)
    return x_cpu.to(device), torch.tensor(lens, dtype=torch.long)


def _pad_prosody_f16_to_dev(
    trials: Sequence[LongitudinalTrial],
    bucket_len: int,
    device: torch.device,
) -> torch.Tensor:
    bsz = len(trials)
    p_cpu = torch.zeros((bsz, bucket_len, 3), dtype=torch.float32)
    for i, tr in enumerate(trials):
        if tr.prosody_f16 is None:
            continue
        t_use = min(int(tr.prosody_f16.shape[0]), bucket_len)
        p_cpu[i, :t_use] = torch.from_numpy(tr.prosody_f16[:t_use].astype(np.float32))
    return p_cpu.to(device)


@torch.no_grad()
def _evaluate_trials_per(
    frontend: CausalMultimodalFrontend,
    trials: Sequence[LongitudinalTrial],
    device: torch.device,
    day_override: int | None = None,
    scaler_override: TrainSplitScaler | None = None,
) -> tuple[float, float]:
    """Return `(all_token_per, speech_only_per_excluding_sil40)` with zero LM."""
    was_training = frontend.training
    frontend.eval()
    edits_all = 0
    tot_all = 0
    edits_sp = 0
    tot_sp = 0

    for s0 in range(0, len(trials), 48):
        chk = trials[s0 : s0 + 48]
        b_len = 1728
        xb, lens_50 = _pad_trials_f16_to_dev(chk, b_len, device, scaler_override=scaler_override)
        if day_override is not None:
            db = torch.full((len(chk),), day_override, dtype=torch.long, device=device)
        else:
            db = torch.tensor([t.day_idx for t in chk], dtype=torch.long, device=device)
        lg_t = frontend.forward_batch(xb, db, return_dense_cond=False).phn_logits_12_5hz
        lg_all = lg_t.float().cpu().numpy()
        for j, t in enumerate(chk):
            n_p = int(lens_50[j].item()) // MIMI_NEURAL_STRIDE
            hyp = _collapse_ctc_greedy(lg_all[j, :n_p], blank_id=0)
            ref = t.target_ids.tolist()
            edits_all += int(round(phoneme_error_rate(ref, hyp) * len(ref)))
            tot_all += len(ref)

            ref_sp = [p for p in ref if p != B2T_SIL_ID]
            hyp_sp = [p for p in hyp if p != B2T_SIL_ID]
            if ref_sp:
                edits_sp += int(round(phoneme_error_rate(ref_sp, hyp_sp) * len(ref_sp)))
                tot_sp += len(ref_sp)

    if was_training:
        frontend.train()
    return (
        float(edits_all) / float(max(1, tot_all)),
        float(edits_sp) / float(max(1, tot_sp)),
    )


def _train_one_longitudinal_frontend(
    store: LongitudinalB2TStore,
    dev: torch.device,
    use_longitudinal_ssl: bool,
    ssl_pretrain_steps: int,
    sup_steps: int,
    batch_size: int = 32,
    seed: int = 4040,
) -> tuple[CausalMultimodalFrontend, dict[str, Any]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    cfg = CausalFrontendConfig(
        in_features=512,
        num_days=len(store.core_session_names),
        d_model=384,
        n_heads=6,
        n_layers=6,
        ffn_mult=3,
        conv_kernel=5,
        patch_size=14,
        window_size=56,  # 56 * 80 ms = 4.48 s causal Ring KV-Cache window
        num_phonemes=41,
        phn_emb_dim=64,
        cond_dim=256,
        input_dropout=0.22,
        dropout=0.25,
    )
    fe = CausalMultimodalFrontend(cfg).to(dev)
    tr_trials = store.core_train
    t_start_wall = time.perf_counter()
    # Keep FP32 enabled (`use_amp = False`) so `-inf` sliding causal attention masks and
    # 7168-dim patch projections never overflow IEEE FP16 (`65504`) on Apple Silicon MPS.
    use_amp = False

    # Partition `tr_trials` into 5 tight length buckets to cut zero-padding compute by ~25%
    buckets: list[tuple[int, list[int]]] = [
        (576, [i for i, t in enumerate(tr_trials) if t.neural_f16.shape[0] <= 576]),
        (768, [i for i, t in enumerate(tr_trials) if 576 < t.neural_f16.shape[0] <= 768]),
        (960, [i for i, t in enumerate(tr_trials) if 768 < t.neural_f16.shape[0] <= 960]),
        (1280, [i for i, t in enumerate(tr_trials) if 960 < t.neural_f16.shape[0] <= 1280]),
        (1728, [i for i, t in enumerate(tr_trials) if t.neural_f16.shape[0] > 1280]),
    ]
    buckets = [(bl, idxs) for bl, idxs in buckets if idxs]
    b_probs = np.array([float(len(idxs)) for _, idxs in buckets], dtype=np.float64)
    b_probs /= np.sum(b_probs)

    def _sample_bucketed_batch() -> tuple[int, list[LongitudinalTrial]]:
        b_choice = int(rng.choice(len(buckets), p=b_probs))
        b_len, pool = buckets[b_choice]
        sel = rng.choice(pool, size=min(batch_size, len(pool)), replace=(len(pool) < batch_size))
        return b_len, [tr_trials[int(i)] for i in sel]

    # Stage 2a: Collapse-free Unsupervised Longitudinal Masked Neural Patch Reconstruction
    if use_longitudinal_ssl and ssl_pretrain_steps > 0:
        print(
            f"[Phase 2 Stage 2a] Unsupervised Masked Neural Span SSL across {cfg.num_days} "
            f"sessions ({ssl_pretrain_steps} steps, d_model={cfg.d_model}, L={cfg.n_layers})...",
            flush=True,
        )
        recon_dim = MIMI_NEURAL_STRIDE * cfg.in_features  # 4 * 512 = 2048
        ssl_recon_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, recon_dim),
        ).to(dev)
        opt_ssl = torch.optim.AdamW(
            [*fe.parameters(), *ssl_recon_head.parameters()],
            lr=1.2e-3,
            weight_decay=1e-4,
            eps=1e-4,
        )
        fe.train()
        ssl_recon_head.train()
        for step in range(1, ssl_pretrain_steps + 1):
            prog = float(step) / float(max(1, ssl_pretrain_steps))
            lr_s = 1.2e-4 + 0.5 * (1.2e-3 - 1.2e-4) * (1.0 + math.cos(math.pi * prog))
            for pg in opt_ssl.param_groups:
                pg["lr"] = lr_s

            bucket_t, batch = _sample_bucketed_batch()
            bucket_p = bucket_t // MIMI_NEURAL_STRIDE

            xs, lens_50 = _pad_trials_f16_to_dev(batch, bucket_t, dev)
            days = torch.tensor([b.day_idx for b in batch], dtype=torch.long, device=dev)
            p_lens = (lens_50 // MIMI_NEURAL_STRIDE).to(dev)
            valid_p = torch.arange(bucket_p, device=dev).unsqueeze(0) < p_lens.unsqueeze(1)

            span_m = (
                sample_span_mask(xs.shape[0], bucket_p, mask_prob=0.25, span_len=3, device=dev)
                & valid_p
            )
            if not torch.any(span_m):
                continue

            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                x_adap = fe.read_in.forward_batch(xs, days)
                p_emb = fe._extract_patches_12_5hz(x_adap)
                p_masked = torch.where(
                    span_m.unsqueeze(-1), fe.ssl_mask_embed.to(p_emb.dtype).expand_as(p_emb), p_emb
                )
                h_masked = fe._run_transformer(p_masked)
                pred_raw = ssl_recon_head(h_masked[span_m]).float()

            # Ground-truth standardized 80 ms neural trajectory on masked spans (collapse-free!)
            tgt_patches = xs[:, : bucket_p * MIMI_NEURAL_STRIDE, :].reshape(
                xs.shape[0], bucket_p, recon_dim
            )
            pred_masked = F.layer_norm(pred_raw, (recon_dim,))
            tgt_masked = F.layer_norm(tgt_patches[span_m], (recon_dim,))
            loss_s2a = F.smooth_l1_loss(pred_masked, tgt_masked, beta=0.25)

            opt_ssl.zero_grad(set_to_none=True)
            torch.autograd.backward(loss_s2a)
            nn.utils.clip_grad_norm_(fe.parameters(), 3.0)
            opt_ssl.step()

            if step % 300 == 0 or step == ssl_pretrain_steps or step == 1:
                print(
                    f"  [Stage 2a SSL] step {step}/{ssl_pretrain_steps} | "
                    f"recon_loss={loss_s2a.item():.4f} ({time.perf_counter() - t_start_wall:.1f}s)",
                    flush=True,
                )

    # Stage 2b: Supervised `12.5 Hz CTC + 50 Hz Prosody` (+ joint Span SSL consistency)
    tag = "40Sess+SSL" if use_longitudinal_ssl else "40Sess_NoSSL"
    readin_params = list(fe.read_in.parameters())
    readin_ids = {id(p) for p in readin_params}
    backbone_params = [p for p in fe.parameters() if id(p) not in readin_ids]

    # Scaled Transformer (`d_model=384, L=6`) stability ceiling is ~1.6e-3 (muP scaling from d=256)
    lr_max = 1.6e-3
    lr_min = 1.0e-4
    warmup = min(200, max(30, sup_steps // 14))
    opt = torch.optim.AdamW(
        [
            {"params": backbone_params, "weight_decay": 1e-3},
            {"params": readin_params, "weight_decay": 0.0},
        ],
        lr=lr_max,
        betas=(0.9, 0.999),
        eps=1e-4,
    )
    ctc_fn = nn.CTCLoss(blank=0, zero_infinity=True)

    best_val_per = 1.0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []
    t_sup = time.perf_counter()

    fe.train()
    for step in range(1, sup_steps + 1):
        if step <= warmup:
            lr = lr_max * float(step) / float(warmup)
        else:
            prog = float(step - warmup) / float(max(1, sup_steps - warmup))
            lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        bucket_t, batch = _sample_bucketed_batch()
        bucket_p = bucket_t // MIMI_NEURAL_STRIDE

        xs, in_lens = _pad_trials_f16_to_dev(batch, bucket_t, dev)
        in_patch_lens = in_lens // MIMI_NEURAL_STRIDE
        offset = 0.20 * torch.randn((xs.shape[0], 1, xs.shape[2]), device=dev, dtype=xs.dtype)
        xs_noisy = xs + 0.65 * torch.randn_like(xs) + offset

        days = torch.tensor([b.day_idx for b in batch], dtype=torch.long, device=dev)
        pro_tgt = _pad_prosody_f16_to_dev(batch, bucket_t, dev)
        valid_50 = torch.arange(bucket_t, device=dev).unsqueeze(0) < in_lens.to(dev).unsqueeze(1)
        valid_p = torch.arange(bucket_p, device=dev).unsqueeze(0) < in_patch_lens.to(dev).unsqueeze(
            1
        )

        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            out = fe.forward_batch(xs_noisy, days, return_dense_cond=False)
            phn_f32 = out.phn_logits_12_5hz.float()
            pro_f32 = out.prosody_pred_50hz.float()
            hid_f32 = out.hidden_12_5hz.float()

        lp_tbc = F.log_softmax(phn_f32, dim=-1).transpose(0, 1).cpu()
        y_cat = torch.as_tensor(np.concatenate([b.target_ids for b in batch]), dtype=torch.long)
        y_lens = torch.tensor([len(b.target_ids) for b in batch], dtype=torch.long)
        loss_ctc = ctc_fn(lp_tbc, y_cat, in_patch_lens, y_lens).to(dev)

        vf = valid_50.float()
        denom = torch.clamp(vf.sum(), min=1.0)
        l_f0_en = (
            F.smooth_l1_loss(pro_f32[..., :2], pro_tgt[..., :2], reduction="none").mean(dim=-1)
            * vf
        ).sum() / denom
        l_vad = (
            F.binary_cross_entropy_with_logits(
                pro_f32[..., 2], pro_tgt[..., 2], reduction="none"
            )
            * vf
        ).sum() / denom

        loss = loss_ctc + 0.45 * (l_f0_en + l_vad)
        if use_longitudinal_ssl and (step % 4 == 0):
            span_m = (
                sample_span_mask(xs.shape[0], bucket_p, mask_prob=0.16, span_len=3, device=dev)
                & valid_p
            )
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                l_ssl = fe.compute_masked_ssl_loss(xs, days, hid_f32, span_m).float()
            loss = loss + 0.35 * l_ssl

        opt.zero_grad(set_to_none=True)
        torch.autograd.backward(loss)
        nn.utils.clip_grad_norm_(fe.parameters(), 5.0)
        opt.step()

        if step % 500 == 0 or step == sup_steps or step == 1:
            val_per = _evaluate_trials_per(fe, store.core_val, dev)[0] if step >= 500 else 1.0
            if val_per < best_val_per:
                best_val_per = val_per
                best_state = {k: v.detach().cpu().clone() for k, v in fe.state_dict().items()}
            history.append({"step": float(step), "val_per": round(val_per, 4)})
            print(
                f"  [{tag}] step {step}/{sup_steps} | ctc={loss_ctc.item():.3f} | "
                f"val_per={val_per:.2%} ({time.perf_counter() - t_sup:.1f}s)",
                flush=True,
            )

    if best_state is not None:
        fe.load_state_dict(best_state)
    fe.eval()

    per_40_all, per_40_sp = _evaluate_trials_per(fe, store.core_test, dev)
    six_sess_test = [t for t in store.core_test if t.session_name in SIX_SESSION_V1_NAMES]
    per_6sub_all, _ = _evaluate_trials_per(fe, six_sess_test, dev) if six_sess_test else (0.0, 0.0)
    elapsed = round(time.perf_counter() - t_start_wall, 1)
    print(
        f"  -> [{tag} Unseen Test] 40-Sess Raw PER={per_40_all:.2%} "
        f"(speech-only={per_40_sp:.2%}, 6-sess-subset={per_6sub_all:.2%}) in {elapsed:.1f}s",
        flush=True,
    )
    info: dict[str, Any] = {
        "heldout_40sess_raw_per": round(per_40_all, 4),
        "heldout_40sess_speech_only_per": round(per_40_sp, 4),
        "heldout_v1_6sess_subset_raw_per": round(per_6sub_all, 4),
        "best_val_per": round(best_val_per, 4),
        "wall_time_sec": elapsed,
        "val_curve": history,
    }
    return fe, info


def train_longitudinal_frontend_scaling(
    store: LongitudinalB2TStore,
    paths: StoragePaths | None = None,
    train_device: str | torch.device = "mps",
    ssl_pretrain_steps: int = 1500,
    sup_steps: int = 3200,
    run_no_ssl_ablation: bool = True,
    force_retrain: bool = False,
) -> LongitudinalFrontendResult:
    """Run 40-session longitudinal pretraining & scaling-law comparison (`6 -> 40 -> 40+SSL`)."""
    resolved = (paths or StoragePaths.resolve()).ensure_dirs()
    ckpt_dir = resolved.checkpoints_dir / "longitudinal_b2t25_40sess"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "frontend_40sess_bundle.pt"
    no_ssl_json = ckpt_dir / "no_ssl_metrics_cache.json"
    dev = torch.device(train_device)

    if ckpt_path.exists() and not force_retrain:
        print(f"[Phase 2] Loading cached 40-session frontend -> {ckpt_path}", flush=True)
        blob: dict[str, Any] = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        fe = CausalMultimodalFrontend(blob["cfg"])
        fe.load_state_dict(blob["state_dict_ssl"])
        return LongitudinalFrontendResult(
            frontend_ssl=fe.eval().to(dev),
            scaling_metrics=dict(blob["scaling_metrics"]),
        )

    no_ssl_metrics: dict[str, Any] | None = None
    if run_no_ssl_ablation:
        if no_ssl_json.exists() and not force_retrain:
            no_ssl_metrics = json.loads(no_ssl_json.read_text(encoding="utf-8"))
            cached_per = float(no_ssl_metrics["heldout_40sess_raw_per"])
            print(f"[Phase 2] Loaded cached 40Sess_NoSSL PER={cached_per:.2%}", flush=True)
        else:
            fe_nossl, no_ssl_metrics = _train_one_longitudinal_frontend(
                store=store,
                dev=dev,
                use_longitudinal_ssl=False,
                ssl_pretrain_steps=0,
                sup_steps=sup_steps,
                seed=4041,
            )
            del fe_nossl
            if dev.type == "mps":
                torch.mps.empty_cache()
            no_ssl_json.write_text(json.dumps(no_ssl_metrics, indent=2), encoding="utf-8")

    fe_ssl, ssl_metrics = _train_one_longitudinal_frontend(
        store=store,
        dev=dev,
        use_longitudinal_ssl=True,
        ssl_pretrain_steps=ssl_pretrain_steps,
        sup_steps=sup_steps,
        seed=4040,
    )

    scaling_metrics: dict[str, Any] = {
        "num_core_sessions": len(store.core_session_names),
        "num_core_train_trials": len(store.core_train),
        "num_core_val_trials": len(store.core_val),
        "num_core_test_trials": len(store.core_test),
        "v1_6_session_baseline_raw_per": 0.1872,
        "v2_40_session_no_ssl": no_ssl_metrics,
        "v2_40_session_with_longitudinal_ssl": ssl_metrics,
    }

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    fe_cpu = fe_ssl.cpu().eval()
    torch.save(
        {
            "cfg": fe_cpu.cfg,
            "state_dict_ssl": fe_cpu.state_dict(),
            "scaling_metrics": scaling_metrics,
        },
        ckpt_path,
    )
    print(f"[Phase 2] Saved 40-session longitudinal frontend -> {ckpt_path}", flush=True)
    return LongitudinalFrontendResult(
        frontend_ssl=fe_cpu.to(dev),
        scaling_metrics=scaling_metrics,
    )


def run_chronic_drift_calibration_benchmark(
    store: LongitudinalB2TStore,
    pretrained_frontend: CausalMultimodalFrontend,
    prior: PretrainedAudioPriorBundle,
    lexicon: StreamingLexiconSnapper,
    paths: StoragePaths | None = None,
    train_device: str | torch.device = "mps",
    shot_counts: tuple[int, ...] = (10, 25, 50),
    wer_eval_per_session: int = 8,
) -> dict[str, Any]:
    """Benchmark `0 / 1 / 2.5 / 5-minute` Rapid Calibration on 5 unseen future months."""
    resolved = (paths or StoragePaths.resolve()).ensure_dirs()
    dev = torch.device(train_device)
    base_cpu = copy.deepcopy(pretrained_frontend).cpu().eval()
    total_params = sum(p.numel() for p in base_cpu.parameters())

    vocos_space = VocosMelSpace(paths=resolved, device="cpu", scaler=prior.mel_scaler)
    asr_eval = Wav2Vec2ASREvaluator(paths=resolved, device="cpu")
    ctc_fn = nn.CTCLoss(blank=0, zero_infinity=True)

    def _eval_drift_wer_subset(
        fe_cal_cpu: CausalMultimodalFrontend,
        cal_day_idx: int,
        scaler: TrainSplitScaler,
        test_trials: Sequence[LongitudinalTrial],
    ) -> float:
        rt = DualClockSAPPIRuntime(
            frontend=fe_cal_cpu,
            clock_mode=SAPPIClockMode.MODE_S2_WORD_COMMIT,
            space_type=AcousticSpaceType.SPACE_A_VOCOS_MEL,
            gen_mode=GenerativeMode.MEANFLOW_1STEP,
            meanflow_head=prior.meanflow_a,
            vocos_space=vocos_space,
            lexicon=lexicon,
            use_lexicon=True,
            meanflow_noise_scale=0.25,
            device="cpu",
        )
        wers: list[float] = []
        for tr in test_trials[:wer_eval_per_session]:
            if not tr.sentence_text:
                continue
            neu_norm = np.clip(
                scaler.transform(tr.neural_f16.astype(np.float32)), -12.0, 12.0
            ).astype(np.float32)
            wav, _ = rt.stream_sequence(
                neu_norm,
                day_idx=cal_day_idx,
                speaker_idx=prior.default_female_spk_idx,
            )
            hyp = asr_eval.transcribe_24k(wav)
            wers.append(word_error_rate(tr.sentence_text, hyp))
        return float(np.mean(wers)) if wers else 1.0

    d0_name = store.drift_session_names[0]
    d1_name = store.drift_session_names[-1]
    print(
        f"\n[Phase 2 Drift Calibration] Evaluating {len(store.future_drift_packs)} unseen future "
        f"chronic-drift sessions ({d0_name} .. {d1_name})...",
        flush=True,
    )

    per_session_results: dict[str, Any] = {}
    agg_per: dict[str, list[float]] = {
        "0_shot_uncalibrated": [],
        **{f"adapter_{k}trials": [] for k in shot_counts},
        "from_scratch_50trials": [],
    }
    agg_wer: dict[str, list[float]] = {k: [] for k in agg_per}
    agg_sec: dict[str, list[float]] = {k: [] for k in agg_per}

    for pack in store.future_drift_packs:
        s_name = pack.session_name
        s_res: dict[str, Any] = {}
        cal_pool = pack.calib_pool_unscaled
        te_pool = pack.heldout_test_unscaled

        # 0-Shot Uncalibrated: unsupervised causal z-score on first 10 raw trials (zero labels!)
        unsup_k = min(10, len(cal_pool))
        sc_0 = TrainSplitScaler.fit(
            np.concatenate([t.neural_f16.astype(np.float32) for t in cal_pool[:unsup_k]], axis=0)
        )
        fe_0 = copy.deepcopy(base_cpu)
        new_day, _ = fe_0.add_new_sessions(1, init_from_recent=5)
        fe_0_dev = fe_0.to(dev).eval()
        per0, _ = _evaluate_trials_per(
            fe_0_dev, te_pool, dev, day_override=new_day, scaler_override=sc_0
        )
        wer0 = _eval_drift_wer_subset(fe_0_dev.cpu().eval(), new_day, sc_0, te_pool)
        s_res["0_shot_uncalibrated"] = {
            "calib_trials": 0,
            "approx_calib_minutes": 0.0,
            "unseen_raw_per": round(per0, 4),
            "synthesized_wav2vec2_wer": round(wer0, 4),
            "calib_wall_sec": 0.0,
        }
        agg_per["0_shot_uncalibrated"].append(per0)
        agg_wer["0_shot_uncalibrated"].append(wer0)
        agg_sec["0_shot_uncalibrated"].append(0.0)

        # Few-Shot Adapter-Only Rapid Calibration (`10 / 25 / 50` trials, 99% backbone frozen!)
        for k_shots in shot_counts:
            k_eff = min(k_shots, len(cal_pool))
            sub_cal = cal_pool[:k_eff]
            # Fit day scaler STRICTLY on `sub_cal` (`k_eff` trials ONLY!)
            sc_k = TrainSplitScaler.fit(
                np.concatenate([t.neural_f16.astype(np.float32) for t in sub_cal], axis=0)
            )
            fe_k = copy.deepcopy(base_cpu)
            day_k, _ = fe_k.add_new_sessions(1, init_from_recent=5)
            fe_k.freeze_for_rapid_calibration()
            fe_k = fe_k.to(dev)
            assert isinstance(fe_k.read_in, SessionAffineReadIn)
            w_anchor = fe_k.read_in.weights[day_k].detach().clone()

            opt_k = torch.optim.AdamW(
                fe_k.read_in.parameters(), lr=2.6e-3, weight_decay=0.0, eps=1e-4
            )
            rng_k = np.random.default_rng(8000 + pack.drift_idx * 100 + k_shots)
            n_steps_k = 180 + k_shots
            bsz_k = min(16, k_eff)

            t_c0 = time.perf_counter()
            fe_k.train()
            # Keep Transformer dropout off during 1-5 min rapid linear read-in calibration
            for blk in fe_k.blocks:
                blk.eval()

            for st in range(1, n_steps_k + 1):
                prog = float(st) / float(n_steps_k)
                lr_c = 2.0e-4 + 0.5 * (2.6e-3 - 2.0e-4) * (1.0 + math.cos(math.pi * prog))
                for pg in opt_k.param_groups:
                    pg["lr"] = lr_c

                sel = rng_k.choice(k_eff, size=bsz_k, replace=(k_eff < bsz_k))
                b_cal = [sub_cal[int(i)] for i in sel]
                rmax = max(int(x.neural_f16.shape[0]) for x in b_cal)
                blen = 768 if rmax <= 768 else (1152 if rmax <= 1152 else 1728)
                xb, l50 = _pad_trials_f16_to_dev(b_cal, blen, dev, scaler_override=sc_k)
                xb_n = xb + 0.55 * torch.randn_like(xb)
                db = torch.full((len(b_cal),), day_k, dtype=torch.long, device=dev)

                fo = fe_k.forward_batch(xb_n, db, return_dense_cond=False)
                lp_tbc = F.log_softmax(fo.phn_logits_12_5hz, dim=-1).transpose(0, 1).cpu()
                y_cat = torch.as_tensor(
                    np.concatenate([x.target_ids for x in b_cal]), dtype=torch.long
                )
                y_l = torch.tensor([len(x.target_ids) for x in b_cal], dtype=torch.long)
                loss_c = ctc_fn(lp_tbc, y_cat, l50 // MIMI_NEURAL_STRIDE, y_l).to(dev)
                reg = 2.5e-3 * torch.mean((fe_k.read_in.weights[day_k] - w_anchor) ** 2)
                tot_l = loss_c + reg

                opt_k.zero_grad(set_to_none=True)
                torch.autograd.backward(tot_l)
                nn.utils.clip_grad_norm_(fe_k.read_in.parameters(), 3.0)
                opt_k.step()

            dt_k = time.perf_counter() - t_c0
            fe_k.eval()
            perk, _ = _evaluate_trials_per(
                fe_k, te_pool, dev, day_override=day_k, scaler_override=sc_k
            )
            werk = _eval_drift_wer_subset(fe_k.cpu().eval(), day_k, sc_k, te_pool)
            key_k = f"adapter_{k_shots}trials"
            s_res[key_k] = {
                "calib_trials": k_eff,
                "approx_calib_minutes": round(k_shots * 0.10, 2),
                "trainable_session_params": 512 * 512 + 512,
                "frozen_backbone_ratio": round(
                    1.0 - float(512 * 512 + 512) / float(total_params + 512 * 512 + 512), 4
                ),
                "unseen_raw_per": round(perk, 4),
                "synthesized_wav2vec2_wer": round(werk, 4),
                "calib_wall_sec": round(dt_k, 2),
            }
            agg_per[key_k].append(perk)
            agg_wer[key_k].append(werk)
            agg_sec[key_k].append(dt_k)

        # From-Scratch Baseline on 50 trials (~5 min) with ZERO longitudinal pretraining
        k_scr = min(50, len(cal_pool))
        sub_scr = cal_pool[:k_scr]
        sc_scr = TrainSplitScaler.fit(
            np.concatenate([t.neural_f16.astype(np.float32) for t in sub_scr], axis=0)
        )
        scr_cfg = copy.deepcopy(base_cpu.cfg)
        fe_scr = CausalMultimodalFrontend(
            CausalFrontendConfig(
                in_features=scr_cfg.in_features,
                num_days=1,
                d_model=scr_cfg.d_model,
                n_heads=scr_cfg.n_heads,
                n_layers=scr_cfg.n_layers,
                window_size=scr_cfg.window_size,
                cond_dim=scr_cfg.cond_dim,
            )
        ).to(dev)
        opt_scr = torch.optim.AdamW(fe_scr.parameters(), lr=1.5e-3, weight_decay=1e-3)
        rng_s = np.random.default_rng(9500 + pack.drift_idx)
        t_s0 = time.perf_counter()
        fe_scr.train()
        for _ in range(320):
            sel = rng_s.choice(k_scr, size=min(16, k_scr), replace=(k_scr < 16))
            b_s = [sub_scr[int(i)] for i in sel]
            rmax = max(int(x.neural_f16.shape[0]) for x in b_s)
            blen = 768 if rmax <= 768 else (1152 if rmax <= 1152 else 1728)
            xb, l50 = _pad_trials_f16_to_dev(b_s, blen, dev, scaler_override=sc_scr)
            xb_n = xb + 0.55 * torch.randn_like(xb)
            db = torch.zeros((len(b_s),), dtype=torch.long, device=dev)
            fo = fe_scr.forward_batch(xb_n, db)
            lp_tbc = F.log_softmax(fo.phn_logits_12_5hz, dim=-1).transpose(0, 1).cpu()
            y_cat = torch.as_tensor(np.concatenate([x.target_ids for x in b_s]), dtype=torch.long)
            y_l = torch.tensor([len(x.target_ids) for x in b_s], dtype=torch.long)
            loss_s = ctc_fn(lp_tbc, y_cat, l50 // MIMI_NEURAL_STRIDE, y_l).to(dev)
            opt_scr.zero_grad(set_to_none=True)
            torch.autograd.backward(loss_s)
            nn.utils.clip_grad_norm_(fe_scr.parameters(), 3.0)
            opt_scr.step()
        dt_scr = time.perf_counter() - t_s0
        fe_scr.eval()
        pers, _ = _evaluate_trials_per(
            fe_scr, te_pool, dev, day_override=0, scaler_override=sc_scr
        )
        wers = _eval_drift_wer_subset(fe_scr.cpu().eval(), 0, sc_scr, te_pool)
        s_res["from_scratch_50trials"] = {
            "calib_trials": k_scr,
            "approx_calib_minutes": 5.0,
            "unseen_raw_per": round(pers, 4),
            "synthesized_wav2vec2_wer": round(wers, 4),
            "calib_wall_sec": round(dt_scr, 2),
        }
        agg_per["from_scratch_50trials"].append(pers)
        agg_wer["from_scratch_50trials"].append(wers)
        agg_sec["from_scratch_50trials"].append(dt_scr)

        per_session_results[s_name] = s_res
        p10 = s_res["adapter_10trials"]["unseen_raw_per"]
        p25 = s_res["adapter_25trials"]["unseen_raw_per"]
        p50 = s_res["adapter_50trials"]["unseen_raw_per"]
        w50 = s_res["adapter_50trials"]["synthesized_wav2vec2_wer"]
        print(
            f"  [{s_name}] 0-shot PER={per0:.2%} -> 10tr={p10:.2%} -> 25tr={p25:.2%} "
            f"-> 50tr={p50:.2%} (WER={w50:.2%}) | scratch-50tr PER={pers:.2%}",
            flush=True,
        )

    mean_curve: dict[str, Any] = {}
    for reg_key in agg_per:
        mean_curve[reg_key] = {
            "mean_unseen_raw_per": round(float(np.mean(agg_per[reg_key])), 4),
            "mean_synthesized_wav2vec2_wer": round(float(np.mean(agg_wer[reg_key])), 4),
            "mean_calib_wall_sec": round(float(np.mean(agg_sec[reg_key])), 2),
        }

    return {
        "drift_sessions": list(store.drift_session_names),
        "five_session_mean_curve": mean_curve,
        "per_session_breakdown": per_session_results,
    }


def evaluate_dual_clock_voice_bridge(
    store: LongitudinalB2TStore,
    frontend: CausalMultimodalFrontend,
    prior: PretrainedAudioPriorBundle,
    lexicon: StreamingLexiconSnapper,
    paths: StoragePaths | None = None,
    eval_device: str | torch.device = "mps",
    eval_trial_count: int = 48,
) -> dict[str, Any]:
    """Milestone F6: End-to-End S1/S2 Brain-to-Real-Voice Matrix + Speaker Switch + `pylsl`."""
    resolved = (paths or StoragePaths.resolve()).ensure_dirs()
    audio_dir = resolved.outputs_dir / "v2_option_a_audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    fe_cpu = copy.deepcopy(frontend).cpu().eval()
    vocos_space = VocosMelSpace(paths=resolved, device="cpu", scaler=prior.mel_scaler)
    mimi_space = MimiCodecLatentSpace(paths=resolved, device="cpu", projector=prior.mimi_projector)
    _ = eval_device
    asr_eval = Wav2Vec2ASREvaluator(paths=resolved, device="cpu")

    # Select unseen test sentences uniformly across longitudinal sessions + canonical sentences
    labeled_te = [t for t in store.core_test if len(t.sentence_text) >= 8]
    preferred = (
        "I guess I like to take care of it.",
        "Not for the job I have now.",
        "For me, I had no choice but to move.",
    )
    chosen: list[LongitudinalTrial] = []
    seen_ids: set[int] = set()
    for pref in preferred:
        for idx_t, t in enumerate(labeled_te):
            if t.sentence_text.strip().lower() == pref.lower() and idx_t not in seen_ids:
                chosen.append(t)
                seen_ids.add(idx_t)
                break

    stride_sel = max(1, len(labeled_te) // max(1, eval_trial_count))
    for idx_t in range(0, len(labeled_te), stride_sel):
        if len(chosen) >= eval_trial_count:
            break
        if idx_t not in seen_ids:
            chosen.append(labeled_te[idx_t])
            seen_ids.add(idx_t)

    f_spk = prior.default_female_spk_idx
    m_spk = prior.default_male_spk_idx

    configs: tuple[
        tuple[str, SAPPIClockMode, AcousticSpaceType, GenerativeMode, bool, int], ...
    ] = (
        (
            "s1_frame_sync_20ms__spaceA_vocos__meanflow_1step",
            SAPPIClockMode.MODE_S1_FRAME_SYNC,
            AcousticSpaceType.SPACE_A_VOCOS_MEL,
            GenerativeMode.MEANFLOW_1STEP,
            False,
            f_spk,
        ),
        (
            "s1_frame_sync_80ms__spaceB_mimi__meanflow_1step",
            SAPPIClockMode.MODE_S1_FRAME_SYNC,
            AcousticSpaceType.SPACE_B_MIMI_LATENT,
            GenerativeMode.MEANFLOW_1STEP,
            False,
            f_spk,
        ),
        (
            "s2_word_commit_zero_lm__spaceA_vocos__l1_regression",
            SAPPIClockMode.MODE_S2_WORD_COMMIT,
            AcousticSpaceType.SPACE_A_VOCOS_MEL,
            GenerativeMode.L1_REGRESSION,
            False,
            f_spk,
        ),
        (
            "s2_word_commit_zero_lm__spaceA_vocos__cfm_2step",
            SAPPIClockMode.MODE_S2_WORD_COMMIT,
            AcousticSpaceType.SPACE_A_VOCOS_MEL,
            GenerativeMode.CFM_2STEP,
            False,
            f_spk,
        ),
        (
            "s2_word_commit_zero_lm__spaceA_vocos__meanflow_1step",
            SAPPIClockMode.MODE_S2_WORD_COMMIT,
            AcousticSpaceType.SPACE_A_VOCOS_MEL,
            GenerativeMode.MEANFLOW_1STEP,
            False,
            f_spk,
        ),
        (
            "s2_word_commit_lexicon__spaceA_vocos__meanflow_1step_female",
            SAPPIClockMode.MODE_S2_WORD_COMMIT,
            AcousticSpaceType.SPACE_A_VOCOS_MEL,
            GenerativeMode.MEANFLOW_1STEP,
            True,
            f_spk,
        ),
        (
            "s2_word_commit_lexicon__spaceA_vocos__meanflow_1step_male",
            SAPPIClockMode.MODE_S2_WORD_COMMIT,
            AcousticSpaceType.SPACE_A_VOCOS_MEL,
            GenerativeMode.MEANFLOW_1STEP,
            True,
            m_spk,
        ),
        (
            "s2_word_commit_lexicon__spaceB_mimi__meanflow_1step_female",
            SAPPIClockMode.MODE_S2_WORD_COMMIT,
            AcousticSpaceType.SPACE_B_MIMI_LATENT,
            GenerativeMode.MEANFLOW_1STEP,
            True,
            f_spk,
        ),
    )

    print(
        f"\n[Milestone F6] Streaming {len(chosen)} unseen longitudinal test sentences across "
        f"{len(configs)} S1/S2 x Space A/B x Multi-Speaker configurations...",
        flush=True,
    )

    matrix_summary: dict[str, Any] = {}
    showcase_tx: list[dict[str, Any]] = [
        {
            "sentence": chosen[i].sentence_text,
            "session": chosen[i].session_name,
            "transcripts": {},
            "committed_words": {},
        }
        for i in range(min(3, len(chosen)))
    ]

    for cfg_key, clk_mode, sp_type, g_mode, use_lex, spk_idx in configs:
        is_a = sp_type == AcousticSpaceType.SPACE_A_VOCOS_MEL
        rt = DualClockSAPPIRuntime(
            frontend=fe_cpu,
            clock_mode=clk_mode,
            space_type=sp_type,
            gen_mode=g_mode,
            l1_head=prior.l1_a if is_a else prior.l1_b,
            cfm_head=prior.cfm_a if is_a else prior.cfm_b,
            meanflow_head=prior.meanflow_a if is_a else prior.meanflow_b,
            vocos_space=vocos_space if is_a else None,
            mimi_space=mimi_space if not is_a else None,
            lexicon=lexicon,
            use_lexicon=use_lex,
            cfg_scale=1.25,
            meanflow_noise_scale=0.25,
            device="cpu",
        )

        wers: list[float] = []
        hf_vals: list[float] = []
        step_p50s: list[float] = []
        e2e_p50s: list[float] = []
        fe_p50s: list[float] = []
        fl_p50s: list[float] = []
        vc_p50s: list[float] = []

        for idx_c, tr in enumerate(chosen):
            neu_32 = tr.neural_f16.astype(np.float32)
            wav, rep = rt.stream_sequence(neu_32, day_idx=tr.day_idx, speaker_idx=spk_idx)
            hyp_asr = asr_eval.transcribe_24k(wav)
            wers.append(word_error_rate(tr.sentence_text, hyp_asr))
            if wav.size >= 2400:
                syn_mel = vocos_space.encode_waveform_50hz(wav, normalize=False)
                hf_vals.append(high_frequency_flux_sharpness(syn_mel))
            step_p50s.append(rep.step_compute_p50_ms)
            e2e_p50s.append(rep.estimated_e2e_p50_ms)
            fe_p50s.append(rep.frontend_p50_ms)
            fl_p50s.append(rep.flow_p50_ms)
            vc_p50s.append(rep.vocoder_p50_ms)

            if idx_c < 3:
                save_wav_24k(audio_dir / f"sent{idx_c + 1:02d}__{cfg_key}.wav", wav)
                showcase_tx[idx_c]["transcripts"][cfg_key] = hyp_asr
                if rep.committed_words:
                    showcase_tx[idx_c]["committed_words"][cfg_key] = " ".join(rep.committed_words)

        matrix_summary[cfg_key] = {
            "clock_mode": clk_mode.value,
            "space": sp_type.value,
            "gen_mode": g_mode.value,
            "uses_streaming_lexicon": use_lex,
            "speaker_id": prior.speaker_ids[spk_idx],
            "speaker_f0_hz": prior.speaker_median_f0_hz.get(spk_idx, 165.0),
            "wav2vec2_asr_wer": round(float(np.mean(wers)), 4),
            "hf_spectral_sharpness": round(float(np.mean(hf_vals or [0.0])), 4),
            "frontend_p50_ms": round(float(np.median(fe_p50s)), 3),
            "flow_p50_ms": round(float(np.median(fl_p50s)), 3),
            "vocoder_p50_ms": round(float(np.median(vc_p50s)), 3),
            "step_compute_p50_ms": round(float(np.median(step_p50s)), 3),
            "estimated_e2e_p50_ms": round(float(np.median(e2e_p50s)), 2),
        }
        print(
            f"  [{cfg_key:58s}] WER={matrix_summary[cfg_key]['wav2vec2_asr_wer']:.2%} | "
            f"HF={matrix_summary[cfg_key]['hf_spectral_sharpness']:.3f} | "
            f"step={matrix_summary[cfg_key]['step_compute_p50_ms']:.2f}ms | "
            f"E2E={matrix_summary[cfg_key]['estimated_e2e_p50_ms']:.1f}ms",
            flush=True,
        )

    # Live `pylsl` closed-loop verification on Mode S1 (< 36 ms) and Mode S2 (~160 ms)
    lsl_trial = chosen[0]
    neu_lsl = lsl_trial.neural_f16.astype(np.float32)

    rt_s1 = DualClockSAPPIRuntime(
        frontend=fe_cpu,
        clock_mode=SAPPIClockMode.MODE_S1_FRAME_SYNC,
        space_type=AcousticSpaceType.SPACE_A_VOCOS_MEL,
        gen_mode=GenerativeMode.MEANFLOW_1STEP,
        meanflow_head=prior.meanflow_a,
        vocos_space=vocos_space,
        device="cpu",
    )
    _, rep_s1_lsl, hop_s1_ms = stream_sappi_trial_over_lsl(
        rt_s1, neu_lsl, day_idx=lsl_trial.day_idx, speaker_idx=f_spk
    )

    rt_s2 = DualClockSAPPIRuntime(
        frontend=fe_cpu,
        clock_mode=SAPPIClockMode.MODE_S2_WORD_COMMIT,
        space_type=AcousticSpaceType.SPACE_A_VOCOS_MEL,
        gen_mode=GenerativeMode.MEANFLOW_1STEP,
        meanflow_head=prior.meanflow_a,
        vocos_space=vocos_space,
        lexicon=lexicon,
        use_lexicon=True,
        device="cpu",
    )
    _, rep_s2_lsl, hop_s2_ms = stream_sappi_trial_over_lsl(
        rt_s2, neu_lsl, day_idx=lsl_trial.day_idx, speaker_idx=f_spk
    )

    pylsl_telemetry = {
        "mode_s1_frame_sync_spaceA_meanflow1": {
            "lsl_ipc_hop_p50_ms": hop_s1_ms,
            "step_compute_p50_ms": rep_s1_lsl.step_compute_p50_ms,
            "step_compute_p99_ms": rep_s1_lsl.step_compute_p99_ms,
            "end_to_end_closed_loop_p50_ms": round(
                rep_s1_lsl.estimated_e2e_p50_ms + hop_s1_ms, 2
            ),
        },
        "mode_s2_word_commit_spaceA_meanflow1": {
            "lsl_ipc_hop_p50_ms": hop_s2_ms,
            "step_compute_p50_ms": rep_s2_lsl.step_compute_p50_ms,
            "end_to_end_word_commit_p50_ms": round(
                rep_s2_lsl.estimated_e2e_p50_ms + hop_s2_ms, 2
            ),
        },
    }
    print(f"  [pylsl Closed-Loop] {json.dumps(pylsl_telemetry)}", flush=True)

    return {
        "num_evaluated_unseen_sentences": len(chosen),
        "dual_clock_voice_matrix": matrix_summary,
        "pylsl_closed_loop_telemetry": pylsl_telemetry,
        "showcase_sentences": showcase_tx,
    }
