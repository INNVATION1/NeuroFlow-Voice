"""End-to-End Training, Distillation, Calibration & Closed-Loop Evaluation for `NeuroFlow-Voice v4`.

Supports CUDA `bfloat16` (Colab L4 / A100), Apple Silicon `MPS` (`float32`), and CPU with:
  1. Optional Stage-0 Longitudinal Warmup across 40 `Brain-to-Text '25` sessions (`10,948` trials);
  2. Stage-1 `100 Hz` (`10 ms`) Tri-Modal `Brain2Voice 2.0` Causal Transformer training on
     `T15 Brain-to-Voice 2025` (`8,184` trials across `36` sessions);
  3. Stage-2 Prior-Anchored Dense-Residual `1-Step MeanFlow` (`OT-CFM` teacher + bounded-endpoint
     `1-Step` distillation) initialized from the 40-speaker `LibriTTS-R` prior;
  4. Stage-3 `Mode S1-Dense` (`< 35 ms` pure ONNX CPU + `pylsl`) & `Mode S2-v4` (`~145 ms` beam LM)
     evaluation, held-out `t15_day195` rapid calibration, and *Nature 2025* `.h5` comparison.
"""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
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
    mel_cepstral_distortion_db,
    phoneme_error_rate,
    save_wav_24k,
    word_error_rate,
)
from neuroflow.frontend import SessionAffineReadIn, sample_span_mask
from neuroflow.longitudinal import LongitudinalB2TStore, LoRAResidualSessionReadIn
from neuroflow.sappi import (
    B2T_SIL_ID,
    CausalSAPPIProsodyPredictor,
    FrameSyncSAPPIStream,
    StreamingCTCPrefixBeamDecoder,
    WordCommitSAPPIStream,
    sappi_from_aligned_frame_phonemes,
    train_or_load_beam_lm_decoder,
)
from neuroflow.v4_b2v.b2v25_store import (
    B2V25Trial,
    B2V25TriModalStore,
    augment_b2v25_neural_batch,
)
from neuroflow.v4_b2v.dense_prior_meanflow import PriorAnchoredDenseMeanFlow
from neuroflow.v4_b2v.official_b2v_eval import pearson_r_per_dim
from neuroflow.v4_b2v.onnx_export import (
    StatefulONNXDenseMeanFlow,
    StatefulONNXTriModalFrontend,
)
from neuroflow.v4_b2v.trimodal_frontend import TriModalB2VFrontend, TriModalFrontendConfig
from neuroflow.vocoder import MIMI_NEURAL_STRIDE, StreamingVocosSynthesizer, VocosMelSpace

Float32Array = npt.NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class V4TrainSchedule:
    """Configurable step schedule (`full` Colab L4/A100 GPU vs `--smoke` verification)."""

    stage0_ssl_steps: int = 1200
    stage0_ctc_steps: int = 2400
    stage1_trimodal_steps: int = 12000
    stage2a_cfm_steps: int = 4500
    stage2b_meanflow_steps: int = 3500
    batch_size: int = 24
    eval_every: int = 1000
    calib_steps_day195: int = 220


def _collapse_ctc_greedy(logits_nc: Float32Array, blank_id: int = 0) -> list[int]:
    ids = np.argmax(logits_nc, axis=-1).tolist()
    collapsed: list[int] = []
    prev = -1
    for idx in ids:
        if idx != prev and idx != blank_id:
            collapsed.append(int(idx))
        prev = idx
    return collapsed


def _autocast_ctx(dev: torch.device) -> AbstractContextManager[Any]:
    if dev.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def _derive_prefix_ctc_targets(frame_phn_50_u8: np.ndarray, max_patches: int) -> np.ndarray:
    """Derive exact CTC target sequence within a truncated prefix from `frame_phn_50hz_u8`."""
    seq: list[int] = []
    prev = -1
    for p_raw in frame_phn_50_u8.tolist():
        pid = int(p_raw)
        if pid <= 0 or pid == prev:
            prev = pid
            continue
        if pid == B2T_SIL_ID and (not seq or seq[-1] == B2T_SIL_ID):
            prev = pid
            continue
        seq.append(pid)
        prev = pid
    while seq and seq[-1] == B2T_SIL_ID:
        seq.pop()
    if not seq:
        seq = [B2T_SIL_ID]
    return np.asarray(seq[:max_patches], dtype=np.int64)


def _build_session_name_map(store: B2V25TriModalStore) -> dict[str, int]:
    """Assign a dedicated `SessionAffineReadIn` index to each recording day in `store`."""
    return {nm: idx for idx, nm in enumerate(store.session_names)}


def _collate_b2v25_batch(
    trials: Sequence[B2V25Trial],
    device: torch.device,
    max_bins_100hz: int = 3840,
    sess_name_to_idx: dict[str, int] | None = None,
) -> dict[str, torch.Tensor]:
    bsz = len(trials)
    raw_max = min(max_bins_100hz, max(int(t.neural_100hz_f16.shape[0]) for t in trials))
    # Static bucket lengths (multiples of 8) prevent CUDA/MPS graph recompilation!
    for cand in (640, 1024, 1280, 1664, 2176, 2816, 3840):
        if raw_max <= cand and cand <= max_bins_100hz:
            b_100 = cand
            break
    else:
        b_100 = max(32, (raw_max // 8) * 8)
    b_50 = b_100 // 2
    k_rvq = int(trials[0].lpc_rvq_50hz_u8.shape[1])

    x_100 = torch.zeros((bsz, b_100, 512), dtype=torch.float32)
    y_lpc = torch.zeros((bsz, b_100, 20), dtype=torch.float32)
    y_rvq = torch.zeros((bsz, b_50, k_rvq), dtype=torch.long)
    y_fphn = torch.full((bsz, b_50), B2T_SIL_ID, dtype=torch.long)
    y_pro = torch.zeros((bsz, b_50, 3), dtype=torch.float32)
    has_mel = trials[0].mel100_50hz_f16 is not None
    y_mel = torch.zeros((bsz, b_50, 100), dtype=torch.float32) if has_mel else torch.empty(0)

    lens_100: list[int] = []
    sess_ids: list[int] = []
    ctc_parts: list[np.ndarray] = []
    ctc_lens: list[int] = []

    for i, tr in enumerate(trials):
        orig_100 = int(tr.neural_100hz_f16.shape[0])
        n100 = (min(orig_100, b_100) // 8) * 8
        n50 = n100 // 2
        x_100[i, :n100] = torch.from_numpy(tr.neural_100hz_f16[:n100].astype(np.float32))
        y_lpc[i, :n100] = torch.from_numpy(tr.lpc20_100hz_f16[:n100].astype(np.float32))
        y_rvq[i, :n50] = torch.from_numpy(tr.lpc_rvq_50hz_u8[:n50].astype(np.int64))
        y_fphn[i, :n50] = torch.from_numpy(tr.frame_phn_50hz_u8[:n50].astype(np.int64))
        y_pro[i, :n50] = torch.from_numpy(tr.prosody_50hz_f16[:n50].astype(np.float32))
        if has_mel and tr.mel100_50hz_f16 is not None:
            y_mel[i, :n50] = torch.from_numpy(tr.mel100_50hz_f16[:n50].astype(np.float32))

        lens_100.append(n100)
        s_id = (
            sess_name_to_idx.get(tr.session_name, tr.session_layer)
            if sess_name_to_idx is not None
            else tr.session_layer
        )
        sess_ids.append(s_id)
        max_p = max(1, (n50 // MIMI_NEURAL_STRIDE) - 1)
        if orig_100 > n100 + 8:
            t_ids = _derive_prefix_ctc_targets(tr.frame_phn_50hz_u8[:n50], max_p)
        else:
            t_ids = tr.target_phn_ids[:max_p]
        ctc_parts.append(t_ids)
        ctc_lens.append(int(t_ids.shape[0]))

    out: dict[str, torch.Tensor] = {
        "x_100": x_100.to(device),
        "y_lpc_100": y_lpc.to(device),
        "y_rvq_50": y_rvq.to(device),
        "y_fphn_50": y_fphn.to(device),
        "y_pro_50": y_pro.to(device),
        "lens_100": torch.tensor(lens_100, dtype=torch.long),
        "sess_idx": torch.tensor(sess_ids, dtype=torch.long, device=device),
        "ctc_cat": torch.from_numpy(np.concatenate(ctc_parts).astype(np.int64)),
        "ctc_lens": torch.tensor(ctc_lens, dtype=torch.long),
    }
    if has_mel:
        out["y_mel_50"] = y_mel.to(device)
    return out


@torch.no_grad()
def evaluate_trimodal_frontend(
    fe: TriModalB2VFrontend,
    trials: Sequence[B2V25Trial],
    device: torch.device,
    session_override: int | None = None,
    scaler_override: TrainSplitScaler | None = None,
    sess_name_to_idx: dict[str, int] | None = None,
) -> dict[str, float]:
    """Evaluate zero-LM `PER`, `100 Hz` `20D LPCNet` Pearson `r`, and `HF 4:10 r`."""
    if not trials:
        return {"raw_per": 1.0, "speech_per": 1.0, "lpc20_r": 0.0, "lpc_hf_r": 0.0}

    was_tr = fe.training
    fe.eval()
    edits_all = 0
    ref_all = 0
    edits_sp = 0
    ref_sp = 0
    preds_lpc: list[Float32Array] = []
    tgts_lpc: list[Float32Array] = []

    for s0 in range(0, len(trials), 24):
        chunk = trials[s0 : s0 + 24]
        pack = _collate_b2v25_batch(
            chunk, device=device, max_bins_100hz=6528, sess_name_to_idx=sess_name_to_idx
        )
        x_in = pack["x_100"]
        if scaler_override is not None:
            # Used when evaluating unscaled future session trials with calibrated train-only scaler
            mu_t = torch.from_numpy(scaler_override.mean).to(device)
            sd_t = torch.from_numpy(scaler_override.std).to(device)
            x_in = torch.clamp((x_in - mu_t) / sd_t, -12.0, 12.0)

        s_idx = (
            torch.full_like(pack["sess_idx"], session_override)
            if session_override is not None
            else pack["sess_idx"]
        )
        out = fe.forward_batch_100hz(x_in, s_idx)
        lg_np = out.phn_logits_12_5hz.float().cpu().numpy()
        lpc_np = out.lpc20_pred_100hz.float().cpu().numpy()
        tgt_lpc_np = pack["y_lpc_100"].float().cpu().numpy()
        lens_100 = pack["lens_100"].tolist()

        for j, tr in enumerate(chunk):
            n100 = int(lens_100[j])
            n_p = (n100 // 2) // MIMI_NEURAL_STRIDE
            hyp = _collapse_ctc_greedy(lg_np[j, :n_p], blank_id=0)
            ref = tr.target_phn_ids.tolist()
            edits_all += int(round(phoneme_error_rate(ref, hyp) * max(1, len(ref))))
            ref_all += len(ref)

            hyp_ns = [p for p in hyp if p != B2T_SIL_ID]
            ref_ns = [p for p in ref if p != B2T_SIL_ID]
            if ref_ns:
                edits_sp += int(round(phoneme_error_rate(ref_ns, hyp_ns) * len(ref_ns)))
                ref_sp += len(ref_ns)

            preds_lpc.append(lpc_np[j, :n100])
            tgts_lpc.append(tgt_lpc_np[j, :n100])

    if was_tr:
        fe.train()

    p_cat = np.concatenate(preds_lpc, axis=0)
    t_cat = np.concatenate(tgts_lpc, axis=0)
    r_vec = pearson_r_per_dim(p_cat, t_cat)
    return {
        "raw_per": round(float(edits_all) / float(max(1, ref_all)), 4),
        "speech_per": round(float(edits_sp) / float(max(1, ref_sp)), 4),
        "lpc20_r": round(float(np.mean(r_vec)), 4),
        "lpc_hf_r": round(float(np.mean(r_vec[4:10])), 4),
        "pitch_r": round(float(r_vec[18]), 4),
        "voicing_r": round(float(r_vec[19]), 4),
    }


def warmup_on_b2t25_longitudinal(
    fe: TriModalB2VFrontend,
    b2t_store: LongitudinalB2TStore,
    device: torch.device,
    ssl_steps: int = 1200,
    ctc_steps: int = 2400,
    batch_size: int = 24,
) -> dict[str, float]:
    """Optional Stage-0 cross-dataset warmup on 40 `Brain-to-Text '25` sessions (`50 Hz`)."""
    orig_read_in = fe.read_in
    num_b2t_days = len(b2t_store.core_session_names)
    fe.read_in = SessionAffineReadIn(
        in_features=fe.cfg.in_features,
        num_sessions=num_b2t_days,
        input_dropout=fe.cfg.input_dropout,
    ).to(device)

    rng = np.random.default_rng(101)
    tr_pool = b2t_store.core_train
    ctc_fn = nn.CTCLoss(blank=0, zero_infinity=True)
    readin_ids = {id(p) for p in fe.read_in.parameters()}
    opt = torch.optim.AdamW(
        [
            {
                "params": [p for p in fe.parameters() if id(p) not in readin_ids],
                "weight_decay": 1e-3,
            },
            {"params": list(fe.read_in.parameters()), "weight_decay": 0.0},
        ],
        lr=1.0e-3,
        betas=(0.9, 0.999),
        eps=1e-4,
    )

    b2t_buckets: list[tuple[int, list[int]]] = [
        (576, [i for i, t in enumerate(tr_pool) if t.neural_f16.shape[0] <= 576]),
        (768, [i for i, t in enumerate(tr_pool) if 576 < t.neural_f16.shape[0] <= 768]),
        (960, [i for i, t in enumerate(tr_pool) if 768 < t.neural_f16.shape[0] <= 960]),
        (1280, [i for i, t in enumerate(tr_pool) if 960 < t.neural_f16.shape[0] <= 1280]),
        (1728, [i for i, t in enumerate(tr_pool) if t.neural_f16.shape[0] > 1280]),
    ]
    b2t_buckets = [(bl, idxs) for bl, idxs in b2t_buckets if idxs]
    b2t_probs = np.array([float(len(idxs)) for _, idxs in b2t_buckets], dtype=np.float64)
    b2t_probs /= np.sum(b2t_probs)

    def _sample_b2t() -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        bc = int(rng.choice(len(b2t_buckets), p=b2t_probs))
        b_50, pool = b2t_buckets[bc]
        picks = rng.choice(pool, size=min(batch_size, len(pool)), replace=(len(pool) < batch_size))
        items = [tr_pool[int(i)] for i in picks]
        x_50 = torch.zeros((len(items), b_50, 512), dtype=torch.float32)
        lens_p: list[int] = []
        days: list[int] = []
        y_parts: list[np.ndarray] = []
        y_lens: list[int] = []
        for idx, it in enumerate(items):
            n50 = min(b_50, (int(it.neural_f16.shape[0]) // 4) * 4)
            raw_50 = it.neural_f16[:n50].astype(np.float32)
            # Align B2T25 `[0:256]=TC, [256:512]=SBP` to B2V25 `[0:256]=SBP, [256:512]=TC`
            swapped_50 = np.concatenate([raw_50[:, 256:], raw_50[:, :256]], axis=-1)
            x_50[idx, :n50] = torch.from_numpy(swapped_50)
            np_len = max(2, n50 // 4)
            lens_p.append(np_len)
            days.append(it.day_idx)
            tgt = it.target_ids[: max(1, np_len - 1)]
            y_parts.append(tgt)
            y_lens.append(int(tgt.shape[0]))
        return (
            x_50.to(device),
            torch.tensor(days, dtype=torch.long, device=device),
            torch.tensor(lens_p, dtype=torch.long),
            torch.from_numpy(np.concatenate(y_parts).astype(np.int64)),
            torch.tensor(y_lens, dtype=torch.long),
        )

    fe.train()
    last_ssl = 0.0
    lr_w = 6.0e-4 if fe.cfg.d_model >= 512 else 1.0e-3
    for step_s in range(1, ssl_steps + 1):
        lr_s = (
            lr_w * float(step_s) / 100.0
            if step_s <= 100
            else 1.0e-4
            + 0.5 * (lr_w - 1.0e-4) * (1.0 + math.cos(math.pi * step_s / max(1, ssl_steps)))
        )
        for pg in opt.param_groups:
            pg["lr"] = lr_s
        x_50, d_idx, lens_p, _, _ = _sample_b2t()
        x_100 = (
            x_50.unsqueeze(2).expand(-1, -1, 2, -1).reshape(x_50.shape[0], x_50.shape[1] * 2, 512)
        )
        n_p = x_50.shape[1] // 4
        valid_p = torch.arange(n_p, device=device).unsqueeze(0) < lens_p.to(device).unsqueeze(1)
        span_m = (
            sample_span_mask(x_50.shape[0], n_p, mask_prob=0.20, span_len=3, device=device)
            & valid_p
        )
        if not torch.any(span_m):
            continue
        l_ssl = fe.compute_masked_ssl_loss_100hz(x_100, d_idx, x_100[:, :1, :1], span_m)
        opt.zero_grad(set_to_none=True)
        torch.autograd.backward(l_ssl)
        nn.utils.clip_grad_norm_(fe.parameters(), 3.0)
        opt.step()
        last_ssl = float(l_ssl.item())

    # Fresh AdamW state for supervised CTC warmup (avoids stale SSL second-moment scaling)
    opt_ctc = torch.optim.AdamW(
        [
            {
                "params": [p for p in fe.parameters() if id(p) not in readin_ids],
                "lr": lr_w,
                "weight_decay": 1e-3,
            },
            {"params": list(fe.read_in.parameters()), "lr": 1.2e-3, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.999),
        eps=1e-4,
    )
    last_ctc = 0.0
    warmup_c = min(150, max(20, ctc_steps // 12))
    for step in range(1, ctc_steps + 1):
        scale_c = (
            float(step) / float(warmup_c)
            if step <= warmup_c
            else 0.15
            + 0.425
            * (
                1.0
                + math.cos(math.pi * float(step - warmup_c) / float(max(1, ctc_steps - warmup_c)))
            )
        )
        opt_ctc.param_groups[0]["lr"] = lr_w * scale_c
        opt_ctc.param_groups[1]["lr"] = 1.2e-3 * scale_c
        x_50, d_idx, lens_p, y_cat, y_lens = _sample_b2t()
        offset = 0.20 * torch.randn((x_50.shape[0], 1, x_50.shape[2]), device=device)
        x_noisy = x_50 + 0.60 * torch.randn_like(x_50) + offset
        out = fe.forward_batch_50hz(x_noisy, d_idx)
        lp = F.log_softmax(out.phn_logits_12_5hz.float(), dim=-1).transpose(0, 1).cpu()
        loss = ctc_fn(lp, y_cat, lens_p, y_lens).to(device)
        opt_ctc.zero_grad(set_to_none=True)
        torch.autograd.backward(loss)
        nn.utils.clip_grad_norm_(fe.parameters(), 4.0)
        opt_ctc.step()
        last_ctc = float(loss.item())
        if step % 600 == 0 or step == ctc_steps:
            print(
                f"  [Stage 0 B2T25 Warmup] step {step}/{ctc_steps} | ctc={last_ctc:.3f}", flush=True
            )

    # Restore B2V25 `read_in` (`spikepow + threshcross` column layout) while keeping warm backbone
    fe.read_in = orig_read_in.to(device)
    return {"stage0_ssl_loss": round(last_ssl, 4), "stage0_ctc_loss": round(last_ctc, 4)}


def train_or_load_v4_models(
    store: B2V25TriModalStore,
    prior_bundle: PretrainedAudioPriorBundle,
    paths: StoragePaths,
    device: torch.device,
    schedule: V4TrainSchedule,
    b2t_warmup_store: LongitudinalB2TStore | None = None,
    d_model: int = 512,
    n_layers: int = 8,
    n_heads: int = 8,
    force_retrain: bool = False,
    on_stage_complete: Callable[[str], None] | None = None,
) -> tuple[TriModalB2VFrontend, PriorAnchoredDenseMeanFlow, dict[str, Any]]:
    """Train or load `TriModalB2VFrontend` + `PriorAnchoredDenseMeanFlow` checkpoints."""
    ckpt_dir = paths.checkpoints_dir / "v4_b2voice25"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    fe_ckpt = ckpt_dir / "v4_trimodal_frontend.pt"
    mf_ckpt = ckpt_dir / "v4_dense_prior_meanflow.pt"

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    sess_map = _build_session_name_map(store)
    fe_cfg = TriModalFrontendConfig(
        in_features=512,
        num_sessions=max(38, len(sess_map) + 2, store.num_session_layers + 2),
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        num_rvq_codebooks=store.rvq_tokenizer.num_codebooks,
        rvq_vocab_size=store.rvq_tokenizer.codebook_size,
        cond_dim=384 if d_model >= 384 else 192,
    )
    fe = TriModalB2VFrontend(fe_cfg).to(device)
    fe.bind_rvq_tokenizer(store.rvq_tokenizer)

    dense_mf = PriorAnchoredDenseMeanFlow.from_pretrained_prior_bundle(
        prior_bundle, dense_in_dim=fe_cfg.cond_dim, adapter_dim=128
    ).to(device)

    telemetry: dict[str, Any] = {}
    rng = np.random.default_rng(2026)

    # --- Stage 1: Tri-Modal Brain2Voice 2.0 Frontend ---
    if fe_ckpt.exists() and not force_retrain:
        blob = torch.load(fe_ckpt, map_location=device, weights_only=False)
        saved_cfg = blob.get("cfg")
        if isinstance(saved_cfg, TriModalFrontendConfig) and saved_cfg != fe_cfg:
            fe = TriModalB2VFrontend(saved_cfg).to(device)
            fe.bind_rvq_tokenizer(store.rvq_tokenizer)
        fe.load_state_dict(blob["state_dict"])
        telemetry["stage1"] = blob.get("telemetry", {})
        print(f"[v4 Stage 1] Loaded cached TriModalB2VFrontend -> {fe_ckpt}", flush=True)
    else:
        t0 = time.perf_counter()
        if b2t_warmup_store is not None and schedule.stage0_ctc_steps > 0:
            telemetry["stage0"] = warmup_on_b2t25_longitudinal(
                fe,
                b2t_warmup_store,
                device=device,
                ssl_steps=schedule.stage0_ssl_steps,
                ctc_steps=schedule.stage0_ctc_steps,
                batch_size=schedule.batch_size,
            )
            torch.save(
                {"state_dict": fe.state_dict(), "telemetry": telemetry["stage0"]},
                ckpt_dir / "stage0_b2t_warmup.pt",
            )
            if on_stage_complete is not None:
                on_stage_complete("stage0_b2t_warmup")

        # muP-stable differential LR (`6e-4` backbone, `1.2e-3` per-session ReadIn at d=512, L=8)
        lr_backbone = 6.0e-4 if d_model >= 512 else 1.2e-3
        lr_readin = 1.2e-3 if d_model >= 512 else 1.6e-3
        warmup = min(250, max(20, schedule.stage1_trimodal_steps // 20))
        readin_ids = {id(p) for p in fe.read_in.parameters()}
        opt_fe = torch.optim.AdamW(
            [
                {
                    "params": [p for p in fe.parameters() if id(p) not in readin_ids],
                    "lr": lr_backbone,
                    "weight_decay": 1e-3,
                },
                {
                    "params": list(fe.read_in.parameters()),
                    "lr": lr_readin,
                    "weight_decay": 0.0,
                },
            ],
            betas=(0.9, 0.999),
            eps=1e-4,
        )

        best_score = -1e9
        best_fe_state: dict[str, torch.Tensor] | None = None
        valid_tr = [t for t in store.train_trials if len(t.target_phn_ids) > 1]
        tr_list = valid_tr if valid_tr else store.train_trials
        # Partition `tr_list` into 5 tight length buckets up to `3840` bins (`38.4 s`)
        s1_buckets: list[tuple[int, list[int]]] = [
            (1280, [i for i, t in enumerate(tr_list) if t.neural_100hz_f16.shape[0] <= 1280]),
            (
                1664,
                [i for i, t in enumerate(tr_list) if 1280 < t.neural_100hz_f16.shape[0] <= 1664],
            ),
            (
                2176,
                [i for i, t in enumerate(tr_list) if 1664 < t.neural_100hz_f16.shape[0] <= 2176],
            ),
            (
                2816,
                [i for i, t in enumerate(tr_list) if 2176 < t.neural_100hz_f16.shape[0] <= 2816],
            ),
            (3840, [i for i, t in enumerate(tr_list) if t.neural_100hz_f16.shape[0] > 2816]),
        ]
        s1_buckets = [(bl, idxs) for bl, idxs in s1_buckets if idxs]
        s1_probs = np.array([float(len(idxs)) for _, idxs in s1_buckets], dtype=np.float64)
        s1_probs /= np.sum(s1_probs)
        fe.train()

        for step in range(1, schedule.stage1_trimodal_steps + 1):
            if step <= warmup:
                lr_mult = float(step) / float(warmup)
            else:
                prog = float(step - warmup) / float(max(1, schedule.stage1_trimodal_steps - warmup))
                lr_mult = 0.12 + 0.44 * (1.0 + math.cos(math.pi * prog))
            opt_fe.param_groups[0]["lr"] = lr_backbone * lr_mult
            opt_fe.param_groups[1]["lr"] = lr_readin * lr_mult

            bc_i = int(rng.choice(len(s1_buckets), p=s1_probs))
            b_cap, b_pool = s1_buckets[bc_i]
            bsz_cur = min(schedule.batch_size, len(b_pool))
            picks = rng.choice(b_pool, size=bsz_cur, replace=(len(b_pool) < schedule.batch_size))
            pack = _collate_b2v25_batch(
                [tr_list[int(i)] for i in picks],
                device=device,
                max_bins_100hz=b_cap,
                sess_name_to_idx=sess_map,
            )
            x_clean = pack["x_100"]
            x_noisy = augment_b2v25_neural_batch(x_clean)

            loss, m_dict = fe.compute_trimodal_loss(
                x_noisy_100_btc=x_noisy,
                x_clean_100_btc=x_clean,
                session_idx=pack["sess_idx"],
                in_lens_100=pack["lens_100"],
                target_lpc20_100_btd=pack["y_lpc_100"],
                target_rvq_50_btk=pack["y_rvq_50"],
                target_frame_phn_50_bt=pack["y_fphn_50"],
                target_prosody_50_bt3=pack["y_pro_50"],
                target_ctc_ids_cat=pack["ctc_cat"],
                target_ctc_lens=pack["ctc_lens"],
                ssl_weight=0.0,
            )

            opt_fe.zero_grad(set_to_none=True)
            torch.autograd.backward(loss)
            nn.utils.clip_grad_norm_(fe.parameters(), 4.0)
            opt_fe.step()

            if (
                step % schedule.eval_every == 0
                or step == schedule.stage1_trimodal_steps
                or step == 1
            ):
                val_m = (
                    evaluate_trimodal_frontend(
                        fe, store.val_trials, device=device, sess_name_to_idx=sess_map
                    )
                    if store.val_trials
                    else evaluate_trimodal_frontend(
                        fe, tr_list[:16], device=device, sess_name_to_idx=sess_map
                    )
                )
                score = (1.0 - val_m["raw_per"]) + 0.5 * val_m["lpc20_r"]
                if score > best_score and step >= warmup:
                    best_score = score
                    best_fe_state = {
                        k: v.detach().cpu().clone() for k, v in fe.state_dict().items()
                    }
                print(
                    f"  [v4 Stage 1] step {step}/{schedule.stage1_trimodal_steps} | "
                    f"loss={m_dict['loss_total']:.3f} (ctc={m_dict['loss_ctc']:.3f}, "
                    f"rvq={m_dict['loss_rvq']:.3f}, lpc={m_dict['loss_lpc_100hz']:.3f}) | "
                    f"val_per={val_m['raw_per']:.2%}, lpc_r={val_m['lpc20_r']:.3f}",
                    flush=True,
                )

        if best_fe_state is not None:
            fe.load_state_dict(best_fe_state)
        fe.eval()
        test_fe_m = evaluate_trimodal_frontend(
            fe, store.test_trials or store.val_trials, device=device, sess_name_to_idx=sess_map
        )
        telemetry["stage1"] = {
            "wall_sec": round(time.perf_counter() - t0, 2),
            "test_metrics": test_fe_m,
        }
        torch.save(
            {"state_dict": fe.state_dict(), "cfg": fe_cfg, "telemetry": telemetry["stage1"]},
            fe_ckpt,
        )
        if on_stage_complete is not None:
            on_stage_complete("stage1_trimodal_frontend")

    # --- Stage 2: Prior-Anchored Dense-Residual 1-Step MeanFlow ---
    fe.eval()
    for p in fe.parameters():
        p.requires_grad_(False)

    if mf_ckpt.exists() and not force_retrain:
        blob_mf = torch.load(mf_ckpt, map_location=device, weights_only=False)
        dense_mf.load_state_dict(blob_mf["state_dict"])
        telemetry["stage2"] = blob_mf.get("telemetry", {})
        print(f"[v4 Stage 2] Loaded cached PriorAnchoredDenseMeanFlow -> {mf_ckpt}", flush=True)
    else:
        t2 = time.perf_counter()
        opt_mf = torch.optim.AdamW(
            dense_mf.parameter_groups(adapter_lr=1.0e-3, backbone_lr=0.0),
            betas=(0.9, 0.99),
            eps=1e-4,
        )
        spk_anchor = int(prior_bundle.default_female_spk_idx)
        prior_mf_dev = copy.deepcopy(prior_bundle.meanflow_a).to(device).eval()
        tr_list = store.train_trials
        frame_bridge = FrameSyncSAPPIStream()

        def _extract_flow_batch() -> tuple[
            torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
        ]:
            picks = rng.choice(len(tr_list), size=min(16, len(tr_list)), replace=False)
            pack = _collate_b2v25_batch(
                [tr_list[int(i)] for i in picks],
                device=device,
                max_bins_100hz=1024,
                sess_name_to_idx=sess_map,
            )
            bsz_f = pack["x_100"].shape[0]
            lens_50 = (pack["lens_100"] // 2).to(device)
            with torch.no_grad():
                fe_out = fe.forward_batch_100hz(pack["x_100"], pack["sess_idx"])
                sappi_50, _ = frame_bridge.forward_batch(
                    fe_out.phn_logits_12_5hz, fe_out.prosody_raw_50hz
                )
                spk_t = torch.full((bsz_f,), spk_anchor, dtype=torch.long, device=device)
                if "y_mel_50" in pack:
                    mel_tgt = pack["y_mel_50"]
                else:
                    gt_sappi_list: list[Float32Array] = []
                    for b in range(bsz_f):
                        phn_b = pack["y_fphn_50"][b].cpu().numpy()
                        pro_b = pack["y_pro_50"][b].cpu().numpy()
                        gt_sappi_list.append(
                            sappi_from_aligned_frame_phonemes(
                                phn_b, pro_b[:, 0], pro_b[:, 1], pro_b[:, 2]
                            )
                        )
                    gt_s = torch.from_numpy(np.stack(gt_sappi_list, axis=0)).to(device)
                    mel_tgt = prior_mf_dev.sample_batch(gt_s, noise_scale=0.05, speaker_id=spk_t)
            valid_50 = torch.arange(sappi_50.shape[1], device=device).unsqueeze(
                0
            ) < lens_50.unsqueeze(1)
            return mel_tgt, sappi_50, fe_out.cond_dense_50hz, valid_50, spk_t

        dense_mf.train()
        last_cfm = 0.0
        for step in range(1, schedule.stage2a_cfm_steps + 1):
            mel_tgt, sappi_50, dense_50, valid_50, spk_t = _extract_flow_batch()
            with _autocast_ctx(device):
                l_cfm = dense_mf.compute_cfm_teacher_loss(
                    mel_tgt, sappi_50, dense_50, mask_bt=valid_50, speaker_id=spk_t
                )
            opt_mf.zero_grad(set_to_none=True)
            torch.autograd.backward(l_cfm)
            nn.utils.clip_grad_norm_(dense_mf.parameters(), 3.0)
            opt_mf.step()
            last_cfm = float(l_cfm.item())
            if step % 1000 == 0 or step == schedule.stage2a_cfm_steps:
                tot_a = schedule.stage2a_cfm_steps
                print(f"  [v4 Stage 2a CFM] step {step}/{tot_a} | loss={last_cfm:.4f}", flush=True)

        dense_mf.sync_meanflow_from_teacher()
        last_mf = 0.0
        for step in range(1, schedule.stage2b_meanflow_steps + 1):
            mel_tgt, sappi_50, dense_50, valid_50, spk_t = _extract_flow_batch()
            with _autocast_ctx(device):
                l_mf = dense_mf.compute_distill_meanflow_loss(
                    mel_tgt,
                    sappi_50,
                    dense_50,
                    teacher_cfg_scale=1.20,
                    mask_bt=valid_50,
                    speaker_id=spk_t,
                )
            opt_mf.zero_grad(set_to_none=True)
            torch.autograd.backward(l_mf)
            nn.utils.clip_grad_norm_(dense_mf.parameters(), 3.0)
            opt_mf.step()
            last_mf = float(l_mf.item())
            if step % 1000 == 0 or step == schedule.stage2b_meanflow_steps:
                tot_b = schedule.stage2b_meanflow_steps
                print(
                    f"  [v4 Stage 2b MeanFlow] step {step}/{tot_b} | loss={last_mf:.4f}",
                    flush=True,
                )

        dense_mf.eval()
        telemetry["stage2"] = {
            "wall_sec": round(time.perf_counter() - t2, 2),
            "final_cfm_loss": round(last_cfm, 4),
            "final_meanflow_loss": round(last_mf, 4),
        }
        torch.save({"state_dict": dense_mf.state_dict(), "telemetry": telemetry["stage2"]}, mf_ckpt)
        if on_stage_complete is not None:
            on_stage_complete("stage2_dense_meanflow")

    return fe.eval(), dense_mf.eval(), telemetry


def evaluate_v4_dual_modes_and_calibration(
    fe: TriModalB2VFrontend,
    dense_mf: PriorAnchoredDenseMeanFlow,
    store: B2V25TriModalStore,
    prior_bundle: PretrainedAudioPriorBundle,
    paths: StoragePaths,
    device: torch.device,
    prosody_predictor: CausalSAPPIProsodyPredictor | None = None,
    max_eval_utts: int = 36,
    calib_steps: int = 200,
) -> dict[str, Any]:
    """Run CPU ONNX `Mode S1-Dense`, `Mode S2-v4`, and held-out `t15_day195` calibration."""
    out_audio_dir = paths.outputs_dir / "v4_b2voice25_audio"
    out_audio_dir.mkdir(parents=True, exist_ok=True)
    onnx_dir = paths.models_dir / "onnx_v4"
    sess_map = _build_session_name_map(store)

    onnx_fe = StatefulONNXTriModalFrontend(
        fe, export_dir=onnx_dir, ort_threads=1, force_reexport=True
    )
    onnx_mf = StatefulONNXDenseMeanFlow(
        dense_mf, export_dir=onnx_dir, ort_threads=1, force_reexport=True
    )

    vocos_space = VocosMelSpace(paths=paths, device="cpu", scaler=prior_bundle.mel_scaler)
    stream_vocos = StreamingVocosSynthesizer(vocos_space, history_vocos_frames=8, ort_threads=2)
    asr = Wav2Vec2ASREvaluator(paths=paths, device="cpu")

    # Train strictly zero-leakage streaming word-level beam LM on `store.train_trials` sentences
    beam_dec: StreamingCTCPrefixBeamDecoder = train_or_load_beam_lm_decoder(
        train_sentences=[t.sentence_text for t in store.train_trials if t.sentence_text],
        paths=paths,
        device=device,
    )

    eval_pool = (store.test_trials or store.val_trials)[:max_eval_utts]
    spk_f = int(prior_bundle.default_female_spk_idx)
    spk_m = int(prior_bundle.default_male_spk_idx)

    s1_step_ms: list[float] = []
    s1_mcds: list[float] = []
    s1_hf: list[float] = []
    s1_wers: list[float] = []
    s2_text_wers: list[float] = []
    s2_wav_wers_f: list[float] = []
    s2_wav_wers_m: list[float] = []
    sample_transcripts: list[dict[str, str]] = []
    tail_release_sappi = sappi_from_aligned_frame_phonemes(
        np.full((8,), B2T_SIL_ID, dtype=np.int64),
        np.zeros((8,), dtype=np.float32),
        np.full((8,), -1.6, dtype=np.float32),
        np.zeros((8,), dtype=np.float32),
    )

    rng_np = np.random.default_rng(77)
    for idx, tr in enumerate(eval_pool):
        onnx_fe.reset()
        onnx_mf.reset()
        stream_vocos.reset()
        s1_bridge = FrameSyncSAPPIStream()
        s1_state = s1_bridge.init_state(batch_size=1, device="cpu")

        s2_stream = WordCommitSAPPIStream(
            prosody_predictor=prosody_predictor,
            beam_decoder=beam_dec,
        )
        s2_stream.reset()

        x_100 = tr.neural_100hz_f16.astype(np.float32)
        n50 = x_100.shape[0] // 2
        s1_pcm_chunks: list[Float32Array] = []
        s1_mel_frames: list[Float32Array] = []
        s2_sappi_chunks: list[Float32Array] = []
        s2_words: list[str] = []
        s_id_eval = sess_map.get(tr.session_name, tr.session_layer)

        for t50 in range(n50):
            pair = x_100[2 * t50 : 2 * t50 + 2]
            t_t0 = time.perf_counter()
            step_out = onnx_fe.step_pair_10ms(pair, session_id=s_id_eval)
            phn_for_bridge = (
                step_out.phn_logits_12_5hz
                if step_out.phn_logits_12_5hz is not None
                else step_out.phn_logits_50hz
            )
            sap_50_t, _ = s1_bridge.step(phn_for_bridge, step_out.prosody_raw_50hz, s1_state)
            mel_100 = onnx_mf.step_sample(
                sap_50_t[0].numpy(),
                dense_1d=step_out.cond_dense_50hz[0].numpy(),
                speaker_idx=spk_f,
                rng=rng_np,
            )
            pcm = stream_vocos.step_50hz(mel_100, is_normalized=True)
            s1_step_ms.append((time.perf_counter() - t_t0) * 1000.0)
            s1_mel_frames.append(mel_100)
            s1_pcm_chunks.append(pcm)

            # Feed `Mode S2-v4` word-commit stream concurrently (expects raw prosody logits)
            wc = s2_stream.step_50hz(
                phn_for_bridge[0].numpy(),
                step_out.prosody_raw_50hz[0].numpy(),
            )
            if wc is not None:
                s2_sappi_chunks.append(wc.sappi_50hz)
                if wc.word_text:
                    s2_words.append(wc.word_text)

        s1_pcm_chunks.append(stream_vocos.flush())
        wc_tail = s2_stream.flush()
        if wc_tail is not None:
            s2_sappi_chunks.append(wc_tail.sappi_50hz)
            if wc_tail.word_text:
                s2_words.append(wc_tail.word_text)
        elif s2_sappi_chunks:
            # Ensure causal ConvNet & Vocos release final consonant when trial ends in silence
            s2_sappi_chunks.append(tail_release_sappi)

        wav_s1 = np.concatenate(s1_pcm_chunks, axis=0)
        pro_gt = tr.prosody_50hz_f16.astype(np.float32)
        gt_sappi = sappi_from_aligned_frame_phonemes(
            tr.frame_phn_50hz_u8.astype(np.int64),
            pro_gt[:, 0],
            pro_gt[:, 1],
            pro_gt[:, 2],
        )
        with torch.no_grad():
            ref_mel = (
                prior_bundle.meanflow_a.cpu()
                .sample_batch(
                    torch.from_numpy(gt_sappi).unsqueeze(0),
                    noise_scale=0.05,
                    speaker_id=torch.tensor([spk_f], dtype=torch.long),
                )[0]
                .numpy()
            )
        wav_ref = vocos_space.decode_50hz_batch(ref_mel, is_normalized=True)

        s1_mcds.append(mel_cepstral_distortion_db(wav_ref, wav_s1))
        mel_s1_phys = (
            (
                np.stack(s1_mel_frames, axis=0) * prior_bundle.mel_scaler.std
                + prior_bundle.mel_scaler.mean
            ).astype(np.float32)
            if s1_mel_frames
            else np.zeros((0, 100), dtype=np.float32)
        )
        s1_hf.append(high_frequency_flux_sharpness(mel_s1_phys))
        hyp_s1 = asr.transcribe_24k(wav_s1)
        if tr.sentence_text:
            s1_wers.append(word_error_rate(tr.sentence_text, hyp_s1))

        # Synthesize `Mode S2-v4` in both Female & Male studio voices
        committed_str = " ".join(s2_words)
        if tr.sentence_text:
            s2_text_wers.append(word_error_rate(tr.sentence_text, committed_str))

        if s2_sappi_chunks:
            sap_s2_all = np.concatenate(s2_sappi_chunks, axis=0)
            for spk_id, wer_list, tag in (
                (spk_f, s2_wav_wers_f, "F"),
                (spk_m, s2_wav_wers_m, "M"),
            ):
                onnx_mf.reset()
                mels_s2 = np.stack(
                    [
                        onnx_mf.step_sample(
                            sap_s2_all[k],
                            dense_1d=None,
                            noise_scale=0.05,
                            speaker_idx=spk_id,
                            rng=rng_np,
                        )
                        for k in range(sap_s2_all.shape[0])
                    ],
                    axis=0,
                )
                wav_s2 = vocos_space.decode_50hz_batch(mels_s2, is_normalized=True)
                hyp_s2 = asr.transcribe_24k(wav_s2)
                if tr.sentence_text:
                    wer_list.append(word_error_rate(tr.sentence_text, hyp_s2))
                if idx < 5:
                    save_wav_24k(out_audio_dir / f"utt{idx:02d}_mode_s2_{tag}.wav", wav_s2)
                    if tag == "F":
                        save_wav_24k(out_audio_dir / f"utt{idx:02d}_mode_s1_dense_F.wav", wav_s1)
                        sample_transcripts.append(
                            {
                                "ground_truth": tr.sentence_text,
                                "s2_committed_words": committed_str,
                                "s2_wav2vec2_female": hyp_s2,
                                "s1_dense_wav2vec2": hyp_s1,
                            }
                        )

    # --- Held-Out Session `t15_day195` 5-Minute Rapid Calibration ---
    heldout_report: dict[str, Any] = {"available": False}
    if len(store.heldout_session_trials) >= 20:
        ho = store.heldout_session_trials
        eval_ho = ho[50:] if len(ho) > 55 else ho[len(ho) // 2 :]
        anchor_sess_idx = (
            max(sess_map.get(t.session_name, 0) for t in store.train_trials)
            if store.train_trials
            else 0
        )
        adj_zero_shot_m = evaluate_trimodal_frontend(
            fe, eval_ho, device=device, session_override=anchor_sess_idx
        )
        calib_budgets: dict[str, Any] = {"adjacent_day193_0_shot": adj_zero_shot_m}
        if isinstance(fe.read_in, SessionAffineReadIn):
            n_tr_sess = min(anchor_sess_idx + 1, fe.read_in.num_sessions)
            w_anc = fe.read_in.weights[:n_tr_sess].mean(dim=0).detach().clone()
            b_anc = fe.read_in.bias[:n_tr_sess].mean(dim=0).detach().clone()

            fe_0 = copy.deepcopy(fe).to(device)
            fe_0.read_in = LoRAResidualSessionReadIn(
                w_anchor=w_anc, b_anchor=b_anc, rank=48, bottleneck_dim=64, input_dropout=0.0
            ).to(device)
            calib_budgets["0_shot"] = evaluate_trimodal_frontend(
                fe_0, eval_ho, device=device, session_override=0
            )

            ctc_cal_fn = nn.CTCLoss(blank=0, zero_infinity=True)
            for n_cal in (10, 25, 50):
                if len(ho) <= n_cal + 5:
                    continue
                fe_cal = copy.deepcopy(fe).to(device)
                ad_cal = LoRAResidualSessionReadIn(
                    w_anchor=w_anc, b_anchor=b_anc, rank=48, bottleneck_dim=64, input_dropout=0.12
                ).to(device)
                fe_cal.read_in = ad_cal
                fe_cal.freeze_for_rapid_calibration()
                lr_scale = 0.35 if n_cal <= 10 else (0.75 if n_cal <= 25 else 1.0)
                reg_scale = 2.5 if n_cal <= 10 else 1.0
                opt_c = torch.optim.AdamW(
                    [
                        {
                            "params": [ad_cal.ch_gain, ad_cal.bias],
                            "lr": 2.0e-3 * lr_scale,
                            "weight_decay": 0.0,
                        },
                        {
                            "params": [ad_cal.lora_a, ad_cal.lora_b],
                            "lr": 1.6e-3 * lr_scale,
                            "weight_decay": 1e-3,
                        },
                        {
                            "params": [
                                *ad_cal.nl_norm.parameters(),
                                *ad_cal.nl_gate.parameters(),
                                *ad_cal.nl_val.parameters(),
                                *ad_cal.nl_down.parameters(),
                            ],
                            "lr": 1.0e-3 * lr_scale,
                            "weight_decay": 2e-3,
                        },
                    ],
                    eps=1e-4,
                )
                cal_slice = ho[:n_cal]
                eval_slice = ho[50:] if len(ho) > 55 else ho[n_cal:]
                fe_cal.train()
                for blk in fe_cal.blocks:
                    blk.eval()
                rng_c = np.random.default_rng(195 + n_cal)
                steps_k = max(35, min(calib_steps, 35 + n_cal * 3))
                t_c0 = time.perf_counter()
                for st_c in range(1, steps_k + 1):
                    cos_m = 0.10 + 0.45 * (1.0 + math.cos(math.pi * float(st_c) / float(steps_k)))
                    opt_c.param_groups[0]["lr"] = 2.0e-3 * lr_scale * cos_m
                    opt_c.param_groups[1]["lr"] = 1.6e-3 * lr_scale * cos_m
                    opt_c.param_groups[2]["lr"] = 1.0e-3 * lr_scale * cos_m
                    picks = rng_c.choice(
                        len(cal_slice), size=min(12, len(cal_slice)), replace=False
                    )
                    pk = _collate_b2v25_batch([cal_slice[int(i)] for i in picks], device=device)
                    xn_c = pk["x_100"] + 0.40 * torch.randn_like(pk["x_100"])
                    s_zero = torch.zeros_like(pk["sess_idx"])
                    out_c = fe_cal.forward_batch_100hz(xn_c, s_zero)
                    lp_c = (
                        F.log_softmax(out_c.phn_logits_12_5hz.float(), dim=-1).transpose(0, 1).cpu()
                    )
                    l_ctc_c = ctc_cal_fn(
                        lp_c,
                        pk["ctc_cat"].cpu(),
                        (pk["lens_100"] // 8).cpu(),
                        pk["ctc_lens"].cpu(),
                    ).to(device)
                    v100_c = (
                        torch.arange(xn_c.shape[1], device=device).unsqueeze(0)
                        < pk["lens_100"].to(device).unsqueeze(1)
                    ).float()
                    l_lpc_c = (
                        F.huber_loss(
                            out_c.lpc20_pred_100hz.float(),
                            pk["y_lpc_100"].float(),
                            reduction="none",
                        ).mean(dim=-1)
                        * v100_c
                    ).sum() / torch.clamp(v100_c.sum(), min=1.0)
                    dw_c = torch.matmul(ad_cal.lora_a, ad_cal.lora_b)
                    reg_c = reg_scale * (
                        3.0e-3 * torch.mean(dw_c * dw_c)
                        + 2.5e-3 * torch.mean((ad_cal.ch_gain - 1.0) ** 2)
                    )
                    l_tot_c = l_ctc_c + 0.4 * l_lpc_c + reg_c
                    opt_c.zero_grad(set_to_none=True)
                    torch.autograd.backward(l_tot_c)
                    nn.utils.clip_grad_norm_(ad_cal.parameters(), 2.5)
                    opt_c.step()
                m_cal = evaluate_trimodal_frontend(
                    fe_cal, eval_slice, device=device, session_override=0
                )
                m_cal["calib_wall_sec"] = round(time.perf_counter() - t_c0, 2)
                calib_budgets[f"{n_cal}_trials"] = m_cal
        heldout_report = {
            "available": True,
            "session": ho[0].session_name,
            "budgets": calib_budgets,
        }

    p50_compute = float(np.median(s1_step_ms)) if s1_step_ms else 0.0
    p99_compute = float(np.percentile(s1_step_ms, 99)) if s1_step_ms else 0.0
    return {
        "mode_s1_dense_onnx": {
            "compute_step_p50_ms": round(p50_compute, 3),
            "compute_step_p99_ms": round(p99_compute, 3),
            "estimated_e2e_p50_ms": round(20.0 + p50_compute, 2),
            "mcd_vs_prior_db": round(float(np.mean(s1_mcds)), 3) if s1_mcds else 0.0,
            "hf_flux_sharpness": round(float(np.mean(s1_hf)), 4) if s1_hf else 0.0,
            "wav2vec2_wer": round(float(np.mean(s1_wers)), 4) if s1_wers else 1.0,
        },
        "mode_s2_v4_beam_lm": {
            "committed_text_wer": round(float(np.mean(s2_text_wers)), 4) if s2_text_wers else 1.0,
            "wav2vec2_wer_female": round(float(np.mean(s2_wav_wers_f)), 4)
            if s2_wav_wers_f
            else 1.0,
            "wav2vec2_wer_male": round(float(np.mean(s2_wav_wers_m)), 4) if s2_wav_wers_m else 1.0,
        },
        "heldout_day195_rapid_calibration": heldout_report,
        "sample_transcripts": sample_transcripts,
    }
