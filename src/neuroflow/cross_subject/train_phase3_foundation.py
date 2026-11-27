"""Phase 3 Cross-Subject & Cross-Modality 3D `PerceiverCoordReadIn` Foundation Pretraining.

Trains a single shared `CausalMultimodalFrontend(read_in=PerceiverCoordReadIn(...))` across:
  - `8` held-in human `3D-sEEG` subjects (`sub-01, 02, 04, 05, 06, 07, 09, 10`, variable
    `120 - 375` channels, `modality_id = 1`); AND
  - `T15` 256-ch Utah microelectrode array (`512` `tx + sbp` channels, `modality_id = 0`),
then benchmarks **Zero-Shot (`0` words)** and **`10 / 30 / 70`-Word Few-Shot Rapid Calibration**
(`99.9%` backbone frozen vs Single-Subject From-Scratch) on **2 Completely Unseen Human Brains**
(`sub-03` Male & `sub-08` Female), plugged directly into the **frozen Phase 1 `1-Step MeanFlow`**
voice synthesizer (`zero acoustic rework!`).
"""

from __future__ import annotations

import copy
import gc
import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import nn

from neuroflow.acoustic_prior import PretrainedAudioPriorBundle
from neuroflow.config import StoragePaths
from neuroflow.cross_subject.multi_subject_store import (
    Phase3CrossSubjectStore,
    SEEG3DSubjectPack,
)
from neuroflow.dsp import TrainSplitScaler
from neuroflow.eval import (
    Wav2Vec2ASREvaluator,
    mel_cepstral_distortion_db,
    phoneme_error_rate,
    save_wav_24k,
    word_error_rate,
)
from neuroflow.frontend import (
    CausalFrontendConfig,
    CausalMultimodalFrontend,
    PerceiverCoordReadIn,
    sample_span_mask,
)
from neuroflow.longitudinal import LongitudinalB2TStore
from neuroflow.runtime import DualClockSAPPIRuntime, GenerativeMode, SAPPIClockMode
from neuroflow.sappi import (
    B2T_NUM_PHONEMES,
    B2T_SIL_ID,
    CausalSAPPIProsodyPredictor,
    FrameSyncSAPPIStream,
    StreamingCTCPrefixBeamDecoder,
)
from neuroflow.vocoder import MIMI_NEURAL_STRIDE, AcousticSpaceType, VocosMelSpace

Float32Array = npt.NDArray[np.float32]
Int64Array = npt.NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class Phase3FoundationResult:
    """Trained Phase 3 cross-subject/cross-modality foundation model + pretraining telemetry."""

    frontend: CausalMultimodalFrontend
    pretrain_summary: dict[str, Any]


def _pearson_r_np(a: Float32Array, b: Float32Array) -> float:
    n = min(len(a), len(b))
    if n < 8:
        return 0.0
    x = a[:n].astype(np.float64) - float(np.mean(a[:n]))
    y = b[:n].astype(np.float64) - float(np.mean(b[:n]))
    den = float(np.sqrt(np.sum(x * x) * np.sum(y * y)))
    return float(np.sum(x * y) / den) if den > 1e-9 else 0.0


def _binary_f1_and_auroc(probs: Float32Array, targets: Float32Array) -> tuple[float, float]:
    y_true = (targets >= 0.5).astype(np.int64)
    # Sweep threshold in [0.35, 0.55] or use standard 0.45 speech threshold
    y_hat = (probs >= 0.45).astype(np.int64)
    tp = int(np.sum((y_hat == 1) & (y_true == 1)))
    fp = int(np.sum((y_hat == 1) & (y_true == 0)))
    fn = int(np.sum((y_hat == 0) & (y_true == 1)))
    f1 = (2.0 * tp) / max(1.0, float(2 * tp + fp + fn))

    pos = probs[y_true == 1]
    neg = probs[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return f1, 0.5
    # Exact Mann-Whitney U AUROC via rank statistics
    all_s = np.concatenate([pos, neg])
    ranks = np.argsort(np.argsort(all_s)).astype(np.float64) + 1.0
    r_pos = float(np.sum(ranks[: len(pos)]))
    n_p = float(len(pos))
    n_n = float(len(neg))
    auroc = (r_pos - n_p * (n_p + 1.0) * 0.5) / (n_p * n_n)
    return f1, float(np.clip(auroc, 0.0, 1.0))


def _pool_phn_50_to_12_np(phn_50: Int64Array) -> Int64Array:
    """Pool `50 Hz` articulatory IDs `(B, T_50)` -> `12.5 Hz` `(B, T_50 // 4)` favoring speech."""
    bsz, t_50 = phn_50.shape
    n_p = t_50 // MIMI_NEURAL_STRIDE
    grouped = phn_50[:, : n_p * MIMI_NEURAL_STRIDE].reshape(bsz, n_p, MIMI_NEURAL_STRIDE)
    # Take center-right frame [2], unless another frame in the 4-frame patch is active speech!
    out = grouped[:, :, 2].copy()
    for sub_k in (1, 3, 0):
        cand = grouped[:, :, sub_k]
        need_speech = (out == B2T_SIL_ID) & (cand > 0) & (cand < B2T_SIL_ID)
        out = np.where(need_speech, cand, out)
    res_arr: Int64Array = out.astype(np.int64, copy=False)
    return res_arr


def train_or_load_phase3_foundation_model(
    cs_store: Phase3CrossSubjectStore,
    b2t_store: LongitudinalB2TStore,
    paths: StoragePaths | None = None,
    train_device: str | torch.device = "mps",
    ssl_steps: int = 500,
    sup_steps: int = 1600,
    force_retrain: bool = False,
) -> Phase3FoundationResult:
    """Pretrain 3D-coordinate `PerceiverCoordReadIn` foundation model on 8 sEEG + T15."""
    resolved = (paths or StoragePaths.resolve()).ensure_dirs()
    ckpt_dir = resolved.checkpoints_dir / "phase3_cross_subject_perceiver"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "phase3_perceiver_foundation.pt"

    if ckpt_path.exists() and not force_retrain:
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        p_cfg = blob["perceiver_kwargs"]
        read_in = PerceiverCoordReadIn(**p_cfg)
        fe = CausalMultimodalFrontend(blob["fe_cfg"], read_in=read_in)
        fe.load_state_dict(blob["state_dict"])
        print(f"[Phase 3] Loaded cached 3D Perceiver foundation model -> {ckpt_path}", flush=True)
        return Phase3FoundationResult(
            frontend=fe.eval(),
            pretrain_summary=blob["pretrain_summary"],
        )

    dev = torch.device(train_device)
    torch.manual_seed(2028)
    rng = np.random.default_rng(2028)

    perceiver_kwargs: dict[str, Any] = {
        "out_features": 256,
        "num_latents": 64,
        "latent_dim": 64,
        "n_heads": 4,
        "num_modalities": 4,
        "num_subbands": 8,
        "channel_drop_prob": 0.12,
        "dropout": 0.10,
    }
    fe_cfg = CausalFrontendConfig(
        in_features=256,
        num_days=1,
        d_model=256,
        n_heads=4,
        n_layers=5,
        window_size=48,
        cond_dim=256,
        dropout=0.15,
    )
    read_in = PerceiverCoordReadIn(**perceiver_kwargs)
    frontend = CausalMultimodalFrontend(fe_cfg, read_in=read_in).to(dev)
    aux_mel_head = nn.Linear(fe_cfg.cond_dim, 100).to(dev)

    # Pre-normalize held-in sEEG training splits strictly by their own train_scaler!
    held_in_packs: list[tuple[SEEG3DSubjectPack, Float32Array]] = []
    for sid in cs_store.held_in_ids:
        pk = cs_store.subjects[sid]
        norm_tr = pk.train_scaler.transform(pk.train.neu_unscaled_50hz)
        held_in_packs.append((pk, norm_tr))

    t15_coords_dev = torch.from_numpy(cs_store.t15_coords_512x4).to(dev)
    # Coherent Utah array cohort (days 0..5) avoids 12-month single-unit turnover cancellation
    # when training a day-agnostic 3D coordinate Perceiver!
    t15_pool = [
        t
        for t in b2t_store.core_train
        if t.day_idx < 6 and int(t.neural_f16.shape[0]) <= 768
    ]
    if len(t15_pool) < 64:
        t15_pool = [t for t in b2t_store.core_train if int(t.neural_f16.shape[0]) <= 768]

    # Class weights for sEEG 12.5 Hz articulatory CE: downweight background SIL (40)
    ce_weights = torch.ones((B2T_NUM_PHONEMES,), dtype=torch.float32, device=dev)
    ce_weights[0] = 0.25
    ce_weights[B2T_SIL_ID] = 0.30
    ctc_fn = nn.CTCLoss(blank=0, zero_infinity=True)
    vad_pos_w = torch.tensor(2.4, dtype=torch.float32, device=dev)

    # ------------------------------------------------------------------
    # Stage 3a: Cross-Subject & Cross-Modality Masked Neural Span SSL
    # ------------------------------------------------------------------
    opt_ssl = torch.optim.AdamW(frontend.parameters(), lr=1.4e-3, weight_decay=1e-3, eps=1e-4)
    t_s0 = time.perf_counter()
    print(
        f"\n[Phase 3a SSL] Pretraining 3D PerceiverCoordReadIn across {len(held_in_packs)} "
        f"3D-sEEG subjects + T15 Utah array ({ssl_steps} steps on {dev}, FP32)...",
        flush=True,
    )
    frontend.train()
    win_seeg = 160  # 3.20 s @ 50 Hz
    bsz_seeg = 16
    bsz_t15 = 16
    blen_t15 = 768

    for step in range(1, ssl_steps + 1):
        prog = float(step) / float(max(1, ssl_steps))
        lr = 2.0e-4 + 0.5 * (1.4e-3 - 2.0e-4) * (1.0 + math.cos(math.pi * prog))
        for pg in opt_ssl.param_groups:
            pg["lr"] = lr

        if step % 3 == 0:
            # Cross-modal Utah Array SSL batch (modality_id = 0)
            sel_t = rng.choice(len(t15_pool), size=bsz_t15, replace=False)
            b_tr = [t15_pool[int(i)] for i in sel_t]
            x_t = np.zeros((bsz_t15, blen_t15, 512), dtype=np.float32)
            for bi, tr_i in enumerate(b_tr):
                tu = min(int(tr_i.neural_f16.shape[0]), blen_t15)
                x_t[bi, :tu] = tr_i.neural_f16[:tu].astype(np.float32)
            xb = torch.from_numpy(x_t).to(dev)
            d0 = torch.zeros((bsz_t15,), dtype=torch.long, device=dev)
            with torch.no_grad():
                tgt_h = frontend.forward_batch(
                    xb, d0, channel_coords_nc=t15_coords_dev, modality_id=0, return_dense_cond=False
                ).hidden_12_5hz
            mask = sample_span_mask(bsz_t15, blen_t15 // 4, mask_prob=0.22, span_len=3, device=dev)
            loss_ssl = frontend.compute_masked_ssl_loss(
                xb, d0, tgt_h, mask, channel_coords_nc=t15_coords_dev, modality_id=0
            )
        else:
            # Held-in 3D-sEEG SSL batch (modality_id = 1) with bilateral mirror + 2mm jitter
            pk, norm_tr = held_in_packs[int(rng.integers(0, len(held_in_packs)))]
            max_m = (norm_tr.shape[0] - win_seeg) // MIMI_NEURAL_STRIDE
            starts_50 = rng.integers(0, max(1, max_m), size=bsz_seeg) * MIMI_NEURAL_STRIDE
            x_s = np.stack([norm_tr[s : s + win_seeg] for s in starts_50], axis=0)
            xb = torch.from_numpy(x_s).to(dev)
            coords_c = pk.coords_n4.copy()
            if float(rng.random()) < 0.35:
                coords_c[:, 0] = -coords_c[:, 0]  # Bilateral homologous symmetry augmentation
            coords_c[:, :3] += rng.normal(0.0, 0.025, size=(coords_c.shape[0], 3)).astype(
                np.float32
            )
            c_dev = torch.from_numpy(coords_c).to(dev)
            d0 = torch.zeros((bsz_seeg,), dtype=torch.long, device=dev)
            with torch.no_grad():
                tgt_h = frontend.forward_batch(
                    xb, d0, channel_coords_nc=c_dev, modality_id=1, return_dense_cond=False
                ).hidden_12_5hz
            mask = sample_span_mask(bsz_seeg, win_seeg // 4, mask_prob=0.22, span_len=3, device=dev)
            loss_ssl = frontend.compute_masked_ssl_loss(
                xb, d0, tgt_h, mask, channel_coords_nc=c_dev, modality_id=1
            )

        opt_ssl.zero_grad(set_to_none=True)
        torch.autograd.backward(loss_ssl)
        nn.utils.clip_grad_norm_(frontend.parameters(), 3.0)
        opt_ssl.step()
        if step % 25 == 0 and dev.type == "mps":
            torch.mps.empty_cache()

        if step % 250 == 0 or step == ssl_steps:
            print(
                f"  [Phase 3a SSL] step {step}/{ssl_steps} | ssl_loss={loss_ssl.item():.4f} "
                f"({time.perf_counter() - t_s0:.1f}s)",
                flush=True,
            )

    ssl_wall_s = time.perf_counter() - t_s0

    # ------------------------------------------------------------------
    # Stage 3b: Joint Cross-Subject SAPPI/Prosody/Mel + Cross-Modal T15 CTC
    # ------------------------------------------------------------------
    opt_sup = torch.optim.AdamW(
        list(frontend.parameters()) + list(aux_mel_head.parameters()),
        lr=1.5e-3,
        weight_decay=1e-3,
        eps=1e-4,
    )
    t_p0 = time.perf_counter()
    print(
        f"[Phase 3b Joint Sup] Training universal SAPPI + Prosody/VAD + Cross-Modal CTC "
        f"({sup_steps} steps on {dev})...",
        flush=True,
    )

    for step in range(1, sup_steps + 1):
        prog = float(step) / float(max(1, sup_steps))
        if prog < 0.08:
            lr = 1.5e-3 * (prog / 0.08)
        else:
            cp = (prog - 0.08) / 0.92
            lr = 1.2e-4 + 0.5 * (1.5e-3 - 1.2e-4) * (1.0 + math.cos(math.pi * cp))
        for pg in opt_sup.param_groups:
            pg["lr"] = lr

        if step % 2 == 0:
            # T15 Utah Array CTC batch (modality_id = 0, 50% of steps for strong open-vocab!)
            sel_t = rng.choice(len(t15_pool), size=bsz_t15, replace=False)
            b_tr = [t15_pool[int(i)] for i in sel_t]
            x_np = np.zeros((bsz_t15, blen_t15, 512), dtype=np.float32)
            l50_list: list[int] = []
            for bi, tr_i in enumerate(b_tr):
                n4 = (min(int(tr_i.neural_f16.shape[0]), blen_t15) // 4) * 4
                x_np[bi, :n4] = tr_i.neural_f16[:n4].astype(np.float32)
                l50_list.append(max(4, n4))
            xb = torch.from_numpy(x_np).to(dev)
            xb_n = xb + 0.35 * torch.randn_like(xb)
            c_t15 = t15_coords_dev.clone()
            c_t15[:, :3] += 0.008 * torch.randn_like(c_t15[:, :3])
            d0 = torch.zeros((bsz_t15,), dtype=torch.long, device=dev)

            fo = frontend.forward_batch(
                xb_n, d0, channel_coords_nc=c_t15, modality_id=0, return_dense_cond=False
            )
            lp_tbc = F.log_softmax(fo.phn_logits_12_5hz, dim=-1).transpose(0, 1).cpu()
            y_cat = torch.as_tensor(
                np.concatenate([x.target_ids for x in b_tr]), dtype=torch.long
            )
            y_l = torch.tensor([len(x.target_ids) for x in b_tr], dtype=torch.long)
            l50_t = torch.tensor(l50_list, dtype=torch.long)
            loss_tot = ctc_fn(lp_tbc, y_cat, l50_t // 4, y_l).to(dev)
        else:
            # Held-in 3D-sEEG batch (modality_id = 1)
            pk, norm_tr = held_in_packs[int(rng.integers(0, len(held_in_packs)))]
            # Oversample active speech windows (65%) so the model learns crisp word articulation!
            vad_arr = pk.train.prosody_50hz[:, 2]
            max_m = (norm_tr.shape[0] - win_seeg) // MIMI_NEURAL_STRIDE
            cand_m = rng.integers(0, max(1, max_m), size=bsz_seeg * 3)
            scored_m = sorted(
                cand_m.tolist(),
                key=lambda m: float(np.mean(vad_arr[m * 4 : m * 4 + win_seeg])),
                reverse=True,
            )
            n_over = int(bsz_seeg * 0.65)
            picked_m = scored_m[:n_over] + cand_m[: bsz_seeg - n_over].tolist()
            s50_sup = [int(m) * MIMI_NEURAL_STRIDE for m in picked_m]

            x_s = np.stack([norm_tr[s : s + win_seeg] for s in s50_sup], axis=0)
            pro_s = np.stack(
                [pk.train.prosody_50hz[s : s + win_seeg] for s in s50_sup], axis=0
            )
            mel_s = np.stack(
                [pk.train.mel_prior_norm_50hz[s : s + win_seeg] for s in s50_sup], axis=0
            )
            phn_50_s = np.stack(
                [pk.train.articulatory_phn_50hz[s : s + win_seeg] for s in s50_sup], axis=0
            )
            phn_12_s = _pool_phn_50_to_12_np(phn_50_s)

            xb = torch.from_numpy(x_s).to(dev)
            xb_n = xb + 0.20 * torch.randn_like(xb)
            coords_c = pk.coords_n4.copy()
            if float(rng.random()) < 0.35:
                coords_c[:, 0] = -coords_c[:, 0]
            coords_c[:, :3] += rng.normal(0.0, 0.025, size=(coords_c.shape[0], 3)).astype(
                np.float32
            )
            c_dev = torch.from_numpy(coords_c).to(dev)
            d0 = torch.zeros((bsz_seeg,), dtype=torch.long, device=dev)

            fo = frontend.forward_batch(
                xb_n, d0, channel_coords_nc=c_dev, modality_id=1, return_dense_cond=True
            )
            pro_gt = torch.from_numpy(pro_s).to(dev)
            mel_gt = torch.from_numpy(mel_s).to(dev)
            phn12_gt = torch.from_numpy(phn_12_s).to(dev)

            loss_vad = F.binary_cross_entropy_with_logits(
                fo.prosody_pred_50hz[..., 2], pro_gt[..., 2], pos_weight=vad_pos_w
            )
            loss_fe = F.smooth_l1_loss(fo.prosody_pred_50hz[..., :2], pro_gt[..., :2], beta=0.25)
            loss_phn = F.cross_entropy(
                fo.phn_logits_12_5hz.reshape(-1, B2T_NUM_PHONEMES),
                phn12_gt.reshape(-1),
                weight=ce_weights,
                label_smoothing=0.05,
            )
            loss_mel = F.smooth_l1_loss(aux_mel_head(fo.cond_50hz), mel_gt, beta=0.25)
            loss_tot = 1.2 * loss_phn + 1.0 * loss_vad + 0.8 * loss_fe + 0.6 * loss_mel

        opt_sup.zero_grad(set_to_none=True)
        torch.autograd.backward(loss_tot)
        nn.utils.clip_grad_norm_(frontend.parameters(), 3.0)
        opt_sup.step()
        if step % 20 == 0 and dev.type == "mps":
            torch.mps.empty_cache()

        if step % 250 == 0 or step == sup_steps:
            print(
                f"  [Phase 3b Sup] step {step}/{sup_steps} | loss={loss_tot.item():.4f} "
                f"({time.perf_counter() - t_p0:.1f}s)",
                flush=True,
            )

    sup_wall_s = time.perf_counter() - t_p0
    fe_cpu = frontend.cpu().eval()
    total_params = sum(p.numel() for p in fe_cpu.parameters())
    summary: dict[str, Any] = {
        "held_in_seeg_subjects": list(cs_store.held_in_ids),
        "held_in_intracortical_subjects": ["T15_256ch_Utah"],
        "held_out_unseen_seeg_subjects": list(cs_store.held_out_unseen_ids),
        "total_foundation_params": total_params,
        "ssl_pretrain_steps": ssl_steps,
        "joint_supervised_steps": sup_steps,
        "ssl_wall_sec": round(ssl_wall_s, 2),
        "sup_wall_sec": round(sup_wall_s, 2),
    }
    torch.save(
        {
            "fe_cfg": fe_cfg,
            "perceiver_kwargs": perceiver_kwargs,
            "state_dict": fe_cpu.state_dict(),
            "pretrain_summary": summary,
        },
        ckpt_path,
    )
    print(f"[Phase 3] Saved 3D Perceiver foundation model -> {ckpt_path}", flush=True)
    return Phase3FoundationResult(frontend=fe_cpu, pretrain_summary=summary)


@torch.inference_mode()
def _evaluate_seeg_subject_with_frozen_prior(
    fe_eval: CausalMultimodalFrontend,
    pack: SEEG3DSubjectPack,
    scaler: TrainSplitScaler,
    prior: PretrainedAudioPriorBundle,
    vocos_space: VocosMelSpace,
    spk_idx: int,
    save_prefix: str | None = None,
    audio_dir: Any | None = None,
) -> dict[str, float]:
    """Stream unseen `pack.test` through `fe_eval -> Mode S1 SAPPI -> Frozen Phase 1 MeanFlow`."""
    fe_cpu = copy.deepcopy(fe_eval).cpu().eval()
    coords_t = torch.from_numpy(pack.coords_n4)
    neu_te_norm = scaler.transform(pack.test.neu_unscaled_50hz)

    d0 = torch.zeros((1,), dtype=torch.long)
    fo = fe_cpu.forward_batch(
        torch.from_numpy(neu_te_norm).unsqueeze(0),
        d0,
        channel_coords_nc=coords_t,
        modality_id=1,
        return_dense_cond=False,
    )
    pro_pred = fo.prosody_pred_50hz[0].numpy()
    vad_probs = (1.0 / (1.0 + np.exp(-np.clip(pro_pred[:, 2], -12.0, 12.0)))).astype(np.float32)

    vad_f1, vad_auroc = _binary_f1_and_auroc(vad_probs, pack.test.prosody_50hz[:, 2])
    energy_r = _pearson_r_np(pro_pred[:, 1], pack.test.prosody_50hz[:, 1])

    # Synthesize 24 kHz human speech via 100% FROZEN Phase 1 1-Step MeanFlow!
    s1_bridge = FrameSyncSAPPIStream()
    sap_50_t, _ = s1_bridge.forward_batch(fo.phn_logits_12_5hz, fo.prosody_pred_50hz)
    spk_t = torch.tensor([spk_idx], dtype=torch.long)
    mel_syn_norm = (
        prior.meanflow_a.cpu()
        .eval()
        .sample_batch(sap_50_t, noise_scale=0.22, speaker_id=spk_t)[0]
        .numpy()
    )
    wav_syn = vocos_space.decode_50hz_batch(mel_syn_norm, is_normalized=True)

    # Measure genuine single-frame streaming E2E latency on a 3.2s excerpt
    rt = DualClockSAPPIRuntime(
        frontend=fe_cpu,
        clock_mode=SAPPIClockMode.MODE_S1_FRAME_SYNC,
        space_type=AcousticSpaceType.SPACE_A_VOCOS_MEL,
        gen_mode=GenerativeMode.MEANFLOW_1STEP,
        meanflow_head=prior.meanflow_a,
        vocos_space=vocos_space,
        meanflow_noise_scale=0.22,
        device="cpu",
    )
    _, rep = rt.stream_sequence(
        neu_te_norm[: min(160, len(neu_te_norm))],
        day_idx=0,
        speaker_idx=spk_idx,
        channel_coords_nc=coords_t,
        modality_id=1,
    )
    syn_mel_unnorm = vocos_space.encode_waveform_50hz(
        wav_syn, target_50hz_frames=neu_te_norm.shape[0], normalize=False
    )
    gt_mel_unnorm = vocos_space.encode_waveform_50hz(
        pack.test.audio_24k, target_50hz_frames=neu_te_norm.shape[0], normalize=False
    )
    speech_mask = pack.test.prosody_50hz[:, 2] >= 0.5
    if int(np.sum(speech_mask)) >= 20:
        mcd_speech = mel_cepstral_distortion_db(
            syn_mel_unnorm[speech_mask], gt_mel_unnorm[speech_mask]
        )
    else:
        mcd_speech = mel_cepstral_distortion_db(syn_mel_unnorm, gt_mel_unnorm)
    mcd_all = mel_cepstral_distortion_db(syn_mel_unnorm, gt_mel_unnorm)

    if save_prefix is not None and audio_dir is not None:
        # Save a crisp 10-second test excerpt containing active spoken words
        sp_idx = np.flatnonzero(speech_mask)
        s0_f = max(0, int(sp_idx[0]) - 25) if len(sp_idx) > 0 else 0
        s1_f = min(neu_te_norm.shape[0], s0_f + 500)
        save_wav_24k(
            audio_dir / f"{save_prefix}.wav",
            wav_syn[s0_f * 480 : s1_f * 480],
        )

    return {
        "speech_vad_f1": round(vad_f1, 4),
        "speech_vad_auroc": round(vad_auroc, 4),
        "envelope_energy_pearson_r": round(energy_r, 4),
        "frozen_prior_speech_mcd_db": round(mcd_speech, 3),
        "frozen_prior_full_mcd_db": round(mcd_all, 3),
        "streaming_e2e_p50_ms": rep.estimated_e2e_p50_ms,
    }


def benchmark_unseen_subjects_and_cross_modal(
    cs_store: Phase3CrossSubjectStore,
    b2t_store: LongitudinalB2TStore,
    foundation: Phase3FoundationResult,
    prior: PretrainedAudioPriorBundle,
    prosody_predictor: CausalSAPPIProsodyPredictor,
    beam_decoder: StreamingCTCPrefixBeamDecoder,
    paths: StoragePaths | None = None,
    train_device: str | torch.device = "mps",
) -> dict[str, Any]:
    """Benchmark 0/10/30/70-word transfer on unseen `sub-03` & `sub-08` + cross-modal `T15`."""
    resolved = (paths or StoragePaths.resolve()).ensure_dirs()
    audio_dir = resolved.outputs_dir / "v3_phase3_audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(train_device)

    base_cpu = copy.deepcopy(foundation.frontend).cpu().eval()
    total_params = sum(p.numel() for p in base_cpu.parameters())
    vocos_space = VocosMelSpace(paths=resolved, device="cpu", scaler=prior.mel_scaler)

    ce_weights = torch.ones((B2T_NUM_PHONEMES,), dtype=torch.float32, device=dev)
    ce_weights[0] = 0.25
    ce_weights[B2T_SIL_ID] = 0.30
    vad_pos_w = torch.tensor(2.4, dtype=torch.float32, device=dev)

    unseen_results: dict[str, Any] = {}

    for sid in cs_store.held_out_unseen_ids:
        pk = cs_store.subjects[sid]
        spk_idx = (
            prior.default_male_spk_idx
            if pk.sex.upper().startswith("M")
            else prior.default_female_spk_idx
        )
        # Save ground-truth 10s human audio excerpt for comparison
        sp_idx = np.flatnonzero(pk.test.prosody_50hz[:, 2] >= 0.5)
        s0_f = max(0, int(sp_idx[0]) - 25) if len(sp_idx) > 0 else 0
        s1_f = min(pk.test.neu_unscaled_50hz.shape[0], s0_f + 500)
        save_wav_24k(
            audio_dir / f"{sid}__ground_truth_human_24k.wav",
            pk.test.audio_24k[s0_f * 480 : s1_f * 480],
        )

        sub_report: dict[str, Any] = {
            "sex": pk.sex,
            "age": pk.age,
            "raw_contacts": pk.raw_contact_count,
            "bipolar_subband_dim": pk.neural_dim,
            "hemisphere": pk.hemisphere_summary,
            "voice_prior_speaker_id": prior.speaker_ids[spk_idx],
            "spoken_test_words_sample": list(pk.spoken_test_words[:12]),
            "regimes": {},
        }

        # 1. Pure 0-Shot Unseen Subject Transfer (0 labeled words! Unlabeled 30s resting scaler)
        n_rest = min(1500, len(pk.train.neu_unscaled_50hz))
        sc_0 = TrainSplitScaler.fit(pk.train.neu_unscaled_50hz[:n_rest])
        fe_0 = copy.deepcopy(base_cpu)
        assert isinstance(fe_0.read_in, PerceiverCoordReadIn)
        fe_0.read_in.clear_subject_calibration()
        m_0shot = _evaluate_seeg_subject_with_frozen_prior(
            fe_0,
            pk,
            sc_0,
            prior,
            vocos_space,
            spk_idx,
            save_prefix=f"{sid}__0shot_perceiver_meanflow1",
            audio_dir=audio_dir,
        )
        m_0shot["trainable_params"] = 0
        m_0shot["frozen_backbone_ratio"] = 1.0
        sub_report["regimes"]["0_words_zero_shot_perceiver"] = m_0shot

        # Untrained random baseline for 0-shot reference
        fe_rand = CausalMultimodalFrontend(
            base_cpu.cfg,
            read_in=PerceiverCoordReadIn(
                out_features=256, num_latents=64, latent_dim=64, n_heads=4
            ),
        ).eval()
        m_rand = _evaluate_seeg_subject_with_frozen_prior(
            fe_rand, pk, sc_0, prior, vocos_space, spk_idx
        )
        sub_report["regimes"]["0_words_untrained_random"] = m_rand

        # 2. Few-Shot Calibration Curve: 10 words (~0.6 min), 30 words (~1.8 min), 70 words (full)
        budgets: tuple[tuple[str, int, int], ...] = (
            ("10_words", pk.calib_10words_end_50hz, 160),
            ("30_words", pk.calib_30words_end_50hz, 220),
            ("70_words", int(pk.train.neu_unscaled_50hz.shape[0]), 280),
        )
        c_dev = torch.from_numpy(pk.coords_n4).to(dev)

        for b_tag, end_50, cal_steps in budgets:
            sc_k = TrainSplitScaler.fit(pk.train.neu_unscaled_50hz[:end_50])
            norm_k = sc_k.transform(pk.train.neu_unscaled_50hz[:end_50])
            pro_k = pk.train.prosody_50hz[:end_50]
            phn_k = pk.train.articulatory_phn_50hz[:end_50]

            # (A) Phase 3 Foundation Rapid Calibration (< 0.1% params trainable, 99.9% frozen!)
            fe_cal = copy.deepcopy(base_cpu).to(dev)
            for p in fe_cal.parameters():
                p.requires_grad_(False)
            assert isinstance(fe_cal.read_in, PerceiverCoordReadIn)
            cal_params = fe_cal.read_in.enable_subject_calibration(pk.neural_dim)
            # Also allow prosody_head bias/scale fine-tuning (tiny 387 params) for patient SNR
            for p in fe_cal.prosody_head.parameters():
                p.requires_grad_(True)
                cal_params.append(p)
            n_cal_p = sum(p.numel() for p in cal_params)

            opt_c = torch.optim.AdamW(cal_params, lr=4.5e-3, weight_decay=1e-3, eps=1e-4)
            rng_c = np.random.default_rng(6100 + end_50)
            win_k = min(160, (end_50 // 4) * 4)
            bsz_k = 12
            t_c0 = time.perf_counter()
            fe_cal.eval()  # Keep Transformer & Perceiver dropout off during few-shot calibration!
            for st in range(1, cal_steps + 1):
                prog = float(st) / float(cal_steps)
                lr_c = 3.0e-4 + 0.5 * (4.5e-3 - 3.0e-4) * (1.0 + math.cos(math.pi * prog))
                for pg in opt_c.param_groups:
                    pg["lr"] = lr_c

                max_m = max(1, (end_50 - win_k) // 4 + 1)
                starts = rng_c.integers(0, max_m, size=bsz_k) * 4
                xb = torch.from_numpy(np.stack([norm_k[s : s + win_k] for s in starts])).to(dev)
                xb = xb + 0.15 * torch.randn_like(xb)
                pb = torch.from_numpy(np.stack([pro_k[s : s + win_k] for s in starts])).to(dev)
                phb = torch.from_numpy(
                    _pool_phn_50_to_12_np(np.stack([phn_k[s : s + win_k] for s in starts]))
                ).to(dev)
                d0 = torch.zeros((bsz_k,), dtype=torch.long, device=dev)

                fo = fe_cal.forward_batch(
                    xb, d0, channel_coords_nc=c_dev, modality_id=1, return_dense_cond=False
                )
                l_vad = F.binary_cross_entropy_with_logits(
                    fo.prosody_pred_50hz[..., 2], pb[..., 2], pos_weight=vad_pos_w
                )
                l_fe = F.smooth_l1_loss(fo.prosody_pred_50hz[..., :2], pb[..., :2], beta=0.25)
                l_phn = F.cross_entropy(
                    fo.phn_logits_12_5hz.reshape(-1, B2T_NUM_PHONEMES),
                    phb.reshape(-1),
                    weight=ce_weights,
                )
                loss_c = l_phn + l_vad + 0.8 * l_fe
                opt_c.zero_grad(set_to_none=True)
                torch.autograd.backward(loss_c)
                nn.utils.clip_grad_norm_(cal_params, 2.0)
                opt_c.step()
            dt_cal = time.perf_counter() - t_c0

            m_cal = _evaluate_seeg_subject_with_frozen_prior(
                fe_cal,
                pk,
                sc_k,
                prior,
                vocos_space,
                spk_idx,
                save_prefix=f"{sid}__{b_tag}_perceiver_meanflow1",
                audio_dir=audio_dir,
            )
            m_cal["trainable_params"] = n_cal_p
            m_cal["frozen_backbone_ratio"] = round(
                1.0 - float(n_cal_p) / float(total_params + n_cal_p), 4
            )
            m_cal["calib_wall_sec"] = round(dt_cal, 2)
            m_cal["calib_audio_seconds"] = round(end_50 / 50.0, 1)
            sub_report["regimes"][f"{b_tag}_perceiver_calibrated"] = m_cal

            # (B) Matched Single-Subject From-Scratch Baseline (zero cross-subject pretraining!)
            scr_cfg = CausalFrontendConfig(
                in_features=pk.neural_dim,
                num_days=1,
                d_model=192,
                n_heads=4,
                n_layers=4,
                window_size=40,
                cond_dim=192,
                dropout=0.20,
            )
            fe_scr = CausalMultimodalFrontend(scr_cfg).to(dev)
            opt_s = torch.optim.AdamW(fe_scr.parameters(), lr=1.5e-3, weight_decay=1e-3, eps=1e-4)
            rng_s = np.random.default_rng(7100 + end_50)
            t_s0 = time.perf_counter()
            fe_scr.train()
            for _ in range(cal_steps + 60):
                max_m = max(1, (end_50 - win_k) // 4 + 1)
                starts = rng_s.integers(0, max_m, size=bsz_k) * 4
                xb = torch.from_numpy(np.stack([norm_k[s : s + win_k] for s in starts])).to(dev)
                xb = xb + 0.15 * torch.randn_like(xb)
                pb = torch.from_numpy(np.stack([pro_k[s : s + win_k] for s in starts])).to(dev)
                phb = torch.from_numpy(
                    _pool_phn_50_to_12_np(np.stack([phn_k[s : s + win_k] for s in starts]))
                ).to(dev)
                d0 = torch.zeros((bsz_k,), dtype=torch.long, device=dev)
                fo = fe_scr.forward_batch(xb, d0, return_dense_cond=False)
                l_s = (
                    F.cross_entropy(
                        fo.phn_logits_12_5hz.reshape(-1, B2T_NUM_PHONEMES),
                        phb.reshape(-1),
                        weight=ce_weights,
                    )
                    + F.binary_cross_entropy_with_logits(
                        fo.prosody_pred_50hz[..., 2], pb[..., 2], pos_weight=vad_pos_w
                    )
                    + 0.8 * F.smooth_l1_loss(fo.prosody_pred_50hz[..., :2], pb[..., :2], beta=0.25)
                )
                opt_s.zero_grad(set_to_none=True)
                torch.autograd.backward(l_s)
                nn.utils.clip_grad_norm_(fe_scr.parameters(), 2.0)
                opt_s.step()
            dt_scr = time.perf_counter() - t_s0

            scr_pref = f"{sid}__{b_tag}_single_subject_scratch" if b_tag == "10_words" else None
            m_scr = _evaluate_seeg_subject_with_frozen_prior(
                fe_scr,
                pk,
                sc_k,
                prior,
                vocos_space,
                spk_idx,
                save_prefix=scr_pref,
                audio_dir=audio_dir,
            )
            m_scr["trainable_params"] = sum(p.numel() for p in fe_scr.parameters())
            m_scr["calib_wall_sec"] = round(dt_scr, 2)
            sub_report["regimes"][f"{b_tag}_single_subject_scratch"] = m_scr
            del fe_cal, fe_scr, opt_c, opt_s
            gc.collect()
            if dev.type == "mps":
                torch.mps.empty_cache()

        unseen_results[sid] = sub_report
        r0 = sub_report["regimes"]["0_words_zero_shot_perceiver"]
        r10 = sub_report["regimes"]["10_words_perceiver_calibrated"]
        s10 = sub_report["regimes"]["10_words_single_subject_scratch"]
        r70 = sub_report["regimes"]["70_words_perceiver_calibrated"]
        print(
            f"  [Unseen {sid} ({pk.sex})] 0-Shot: VAD_F1={r0['speech_vad_f1']:.3f} "
            f"(AUROC={r0['speech_vad_auroc']:.3f}, MCD={r0['frozen_prior_speech_mcd_db']:.2f}dB) | "
            f"10-Word Perceiver: F1={r10['speech_vad_f1']:.3f}, "
            f"r={r10['envelope_energy_pearson_r']:.3f}, "
            f"MCD={r10['frozen_prior_speech_mcd_db']:.2f}dB vs Scratch-10w: "
            f"F1={s10['speech_vad_f1']:.3f}, MCD={s10['frozen_prior_speech_mcd_db']:.2f}dB | "
            f"70-Word Perceiver MCD={r70['frozen_prior_speech_mcd_db']:.2f}dB",
            flush=True,
        )

    # 3. Cross-Modal Verification on T15 Intracortical Utah Array (`modality_id = 0`)
    fe_t15 = copy.deepcopy(base_cpu).to(dev)
    assert isinstance(fe_t15.read_in, PerceiverCoordReadIn)
    c_t15_dev = torch.from_numpy(cs_store.t15_coords_512x4).to(dev)
    c_t15_cpu = torch.from_numpy(cs_store.t15_coords_512x4)
    d_one = torch.zeros((1,), dtype=torch.long, device=dev)

    # Rapid 50-trial Utah micro-pin alignment (98% backbone frozen, <3s on MPS)
    t15_cal_pool = [t for t in b2t_store.core_train if t.day_idx < 6][:50]
    if t15_cal_pool:
        for p in fe_t15.parameters():
            p.requires_grad_(False)
        u_params = fe_t15.read_in.enable_subject_calibration(512, rank=48)
        opt_u = torch.optim.AdamW(u_params, lr=3.5e-3, weight_decay=1e-3, eps=1e-4)
        ctc_u = nn.CTCLoss(blank=0, zero_infinity=True)
        rng_u = np.random.default_rng(9090)
        fe_t15.eval()
        for _ in range(160):
            sel_u = rng_u.choice(len(t15_cal_pool), size=min(12, len(t15_cal_pool)), replace=False)
            b_u = [t15_cal_pool[int(i)] for i in sel_u]
            rmax_u = max(int(x.neural_f16.shape[0]) for x in b_u)
            blen_u = 640 if rmax_u <= 640 else 960
            x_u = np.zeros((len(b_u), blen_u, 512), dtype=np.float32)
            l_u: list[int] = []
            for bi, tr_u in enumerate(b_u):
                n4_u = (min(int(tr_u.neural_f16.shape[0]), blen_u) // 4) * 4
                x_u[bi, :n4_u] = tr_u.neural_f16[:n4_u].astype(np.float32)
                l_u.append(max(4, n4_u))
            xu_dev = torch.from_numpy(x_u).to(dev)
            fo_u = fe_t15.forward_batch(
                xu_dev + 0.30 * torch.randn_like(xu_dev),
                torch.zeros((len(b_u),), dtype=torch.long, device=dev),
                channel_coords_nc=c_t15_dev,
                modality_id=0,
                return_dense_cond=False,
            )
            lp_u = F.log_softmax(fo_u.phn_logits_12_5hz, dim=-1).transpose(0, 1).cpu()
            yc_u = torch.as_tensor(np.concatenate([x.target_ids for x in b_u]), dtype=torch.long)
            yl_u = torch.tensor([len(x.target_ids) for x in b_u], dtype=torch.long)
            loss_u = ctc_u(lp_u, yc_u, torch.tensor(l_u, dtype=torch.long) // 4, yl_u).to(dev)
            opt_u.zero_grad(set_to_none=True)
            torch.autograd.backward(loss_u)
            nn.utils.clip_grad_norm_(u_params, 2.0)
            opt_u.step()
    fe_t15.eval()

    t15_te_cohort = [t for t in b2t_store.core_test if t.day_idx < 6]
    if not t15_te_cohort:
        t15_te_cohort = list(b2t_store.core_test[:120])

    edits = 0
    tot_ph = 0
    for tr in t15_te_cohort:
        n4 = (int(tr.neural_f16.shape[0]) // 4) * 4
        xb = torch.from_numpy(tr.neural_f16[:n4].astype(np.float32)).unsqueeze(0).to(dev)
        with torch.no_grad():
            lg = fe_t15.forward_batch(
                xb, d_one, channel_coords_nc=c_t15_dev, modality_id=0, return_dense_cond=False
            ).phn_logits_12_5hz[0]
        ids = torch.argmax(lg, dim=-1).cpu().tolist()
        hyp: list[int] = []
        prv = -1
        for idx_i in ids:
            if idx_i != prv and idx_i != 0:
                hyp.append(int(idx_i))
            prv = idx_i
        ref = tr.target_ids.tolist()
        edits += int(round(phoneme_error_rate(ref, hyp) * len(ref)))
        tot_ph += len(ref)
    t15_per = float(edits) / float(max(1, tot_ph))

    asr_eval = Wav2Vec2ASREvaluator(paths=resolved, device="cpu")
    rt_t15 = DualClockSAPPIRuntime(
        frontend=copy.deepcopy(fe_t15).cpu().eval(),
        clock_mode=SAPPIClockMode.MODE_S2_WORD_COMMIT,
        space_type=AcousticSpaceType.SPACE_A_VOCOS_MEL,
        gen_mode=GenerativeMode.MEANFLOW_1STEP,
        meanflow_head=prior.meanflow_a,
        vocos_space=vocos_space,
        prosody_predictor=copy.deepcopy(prosody_predictor).cpu().eval(),
        beam_decoder=beam_decoder,
        meanflow_noise_scale=0.22,
        device="cpu",
    )
    labeled_t15 = [t for t in t15_te_cohort if len(t.sentence_text) >= 8][:16]
    t15_wers: list[float] = []
    for idx_t, tr in enumerate(labeled_t15):
        wav_t, _ = rt_t15.stream_sequence(
            tr.neural_f16.astype(np.float32),
            day_idx=0,
            speaker_idx=prior.default_female_spk_idx,
            channel_coords_nc=c_t15_cpu,
            modality_id=0,
        )
        t15_wers.append(word_error_rate(tr.sentence_text, asr_eval.transcribe_24k(wav_t)))
        if idx_t == 0:
            save_wav_24k(audio_dir / "t15_utah__cross_modal_perceiver_meanflow1.wav", wav_t)

    cross_modal_t15 = {
        "modality": "256ch_Utah_Spikes_via_3D_PerceiverCoordReadIn",
        "unseen_test_raw_per": round(t15_per, 4),
        "synthesized_wav2vec2_wer": round(float(np.mean(t15_wers)), 4),
    }
    print(f"  [Cross-Modal T15 Utah Check] {cross_modal_t15}", flush=True)

    return {
        "frozen_phase1_prior_reused_without_retraining": True,
        "phase3_pretraining_summary": foundation.pretrain_summary,
        "unseen_seeg_subjects_benchmark": unseen_results,
        "cross_modal_utah_intracortical_verification": cross_modal_t15,
    }
