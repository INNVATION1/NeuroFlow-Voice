"""Route 1C: Low-Rank Nonlinear Residual Read-In + Unsupervised Causal Entropy TTA.

Overcomes the pure-linear `SessionAffineReadIn` expressivity ceiling across 5.5–8.5 months of
chronic intracortical gliosis & unit turnover (`Sessions 41–45`: `2025.01 – 2025.04`) while
keeping `> 99.5%` of the longitudinal Transformer backbone frozen.
"""

from __future__ import annotations

import copy
import gc
import math
import time
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import nn

from neuroflow.acoustic_prior import PretrainedAudioPriorBundle
from neuroflow.config import StoragePaths
from neuroflow.dsp import TrainSplitScaler
from neuroflow.eval import Wav2Vec2ASREvaluator, phoneme_error_rate, word_error_rate
from neuroflow.frontend import (
    CausalMultimodalFrontend,
    NeuralReadInAdapter,
    SessionAffineReadIn,
)
from neuroflow.longitudinal.sharded_b2t_store import LongitudinalB2TStore
from neuroflow.sappi import WordCommitSAPPIStream
from neuroflow.sappi.beam_lm_decoder import StreamingCTCPrefixBeamDecoder
from neuroflow.sappi.prosody_predictor import CausalSAPPIProsodyPredictor
from neuroflow.vocoder import MIMI_NEURAL_STRIDE, VocosMelSpace

Float32Array = npt.NDArray[np.float32]


class LoRAResidualSessionReadIn(NeuralReadInAdapter):
    """Low-rank affine + zero-init SwiGLU nonlinear residual adapter for chronic-drift days."""

    def __init__(
        self,
        w_anchor: torch.Tensor,
        b_anchor: torch.Tensor,
        rank: int = 96,
        bottleneck_dim: int = 64,
        input_dropout: float = 0.18,
    ) -> None:
        super().__init__()
        dim = int(w_anchor.shape[0])
        self._dim = dim
        self.w_anchor: torch.Tensor
        self.register_buffer("w_anchor", w_anchor.detach().clone())

        self.ch_gain = nn.Parameter(torch.ones(1, 1, dim, dtype=torch.float32))
        self.bias = nn.Parameter(b_anchor.detach().clone().reshape(1, 1, dim))

        self.lora_a = nn.Parameter(torch.randn(dim, rank, dtype=torch.float32) * 0.02)
        self.lora_b = nn.Parameter(torch.zeros(rank, dim, dtype=torch.float32))

        self.nl_norm = nn.LayerNorm(dim)
        self.nl_gate = nn.Linear(dim, bottleneck_dim)
        self.nl_val = nn.Linear(dim, bottleneck_dim)
        self.nl_down = nn.Linear(bottleneck_dim, dim)
        # Zero-init residual projection so step-0 output bit-matches the 40-session anchor!
        nn.init.zeros_(self.nl_down.weight)
        nn.init.zeros_(self.nl_down.bias)
        self.in_drop = nn.Dropout(input_dropout)

    @property
    def out_features(self) -> int:
        return self._dim

    def _transform_3d(self, x_btc: torch.Tensor) -> torch.Tensor:
        w_eff = self.w_anchor + torch.matmul(self.lora_a, self.lora_b)
        z = torch.matmul(x_btc * self.ch_gain, w_eff) + self.bias
        zn = self.nl_norm(z)
        res = self.nl_down(F.silu(self.nl_gate(zn)) * self.nl_val(zn))
        adap = F.softsign(z + res)
        out: torch.Tensor = self.in_drop(adap) if self.training else adap
        return out

    def forward_batch(
        self,
        x_btc: torch.Tensor,
        session_idx: torch.Tensor,
        channel_coords_nc: torch.Tensor | None = None,
        modality_id: int = 0,
    ) -> torch.Tensor:
        _ = (session_idx, channel_coords_nc, modality_id)
        return self._transform_3d(x_btc)

    def forward_step(
        self,
        x_bc: torch.Tensor,
        session_idx: torch.Tensor,
        channel_coords_nc: torch.Tensor | None = None,
        modality_id: int = 0,
    ) -> torch.Tensor:
        _ = (session_idx, channel_coords_nc, modality_id)
        return self._transform_3d(x_bc.unsqueeze(1))


def _collapse_ctc_greedy_np(logits_nc: Float32Array, blank_id: int = 0) -> list[int]:
    ids = np.argmax(logits_nc, axis=-1).tolist()
    out: list[int] = []
    prev = -1
    for idx in ids:
        if idx != prev and idx != blank_id:
            out.append(int(idx))
        prev = idx
    return out


def _unsupervised_causal_entropy_tta_step(
    fe_dev: CausalMultimodalFrontend,
    xb_btc: torch.Tensor,
    patch_lens_b: list[int],
    day_b: torch.Tensor,
    tta_opt: torch.optim.Optimizer,
) -> None:
    """Batched unlabeled causal entropy-minimization + diversity TTA on fixed-bucket chunks."""
    fe_dev.eval()
    out = fe_dev.forward_batch(xb_btc, day_b, return_dense_cond=False)
    valid_slices = [
        out.phn_logits_12_5hz[i, :plen] for i, plen in enumerate(patch_lens_b) if plen > 0
    ]
    if not valid_slices:
        return
    logits = torch.cat(valid_slices, dim=0)
    probs = F.softmax(logits, dim=-1)
    max_p, arg_p = probs.max(dim=-1)
    # Adapt ONLY on confident non-blank speech patches to prevent trivial blank collapse
    conf_mask = (max_p >= 0.45) & (arg_p > 0)
    if int(conf_mask.sum().item()) < 8:
        return
    p_sub = probs[conf_mask]
    ent = -(p_sub * torch.log(torch.clamp(p_sub, min=1e-7))).sum(dim=-1).mean()
    mean_p = p_sub[:, 1:].mean(dim=0)
    mean_p = mean_p / torch.clamp(mean_p.sum(), min=1e-6)
    div_bonus = (mean_p * torch.log(torch.clamp(mean_p, min=1e-7))).sum()
    loss_tta = ent + 0.25 * div_bonus

    tta_opt.zero_grad(set_to_none=True)
    torch.autograd.backward(loss_tta)
    nn.utils.clip_grad_norm_([p for g in tta_opt.param_groups for p in g["params"]], 1.0)
    tta_opt.step()


def run_upgraded_nonlinear_drift_benchmark(
    store: LongitudinalB2TStore,
    pretrained_frontend: CausalMultimodalFrontend,
    prior: PretrainedAudioPriorBundle,
    prosody_predictor: CausalSAPPIProsodyPredictor,
    beam_decoder: StreamingCTCPrefixBeamDecoder,
    paths: StoragePaths | None = None,
    train_device: str | torch.device = "mps",
    shot_counts: tuple[int, ...] = (0, 10, 25, 50),
    wer_eval_per_session: int = 8,
) -> dict[str, Any]:
    """Benchmark `LoRAResidualSessionReadIn + Causal EMA/Entropy TTA` across 5 future months."""
    resolved = (paths or StoragePaths.resolve()).ensure_dirs()
    dev = torch.device(train_device)
    base_cpu = copy.deepcopy(pretrained_frontend).cpu().eval()
    assert isinstance(base_cpu.read_in, SessionAffineReadIn)

    # Recent 5-session anchor from the 40-session longitudinal backbone
    w_recent = base_cpu.read_in.weights[-5:].mean(dim=0).detach().clone()
    b_recent = base_cpu.read_in.bias[-5:].mean(dim=0).detach().clone()
    backbone_total_params = sum(p.numel() for p in base_cpu.parameters())

    vocos_space = VocosMelSpace(paths=resolved, device="cpu", scaler=prior.mel_scaler)
    asr_eval = Wav2Vec2ASREvaluator(paths=resolved, device="cpu")
    ctc_fn = nn.CTCLoss(blank=0, zero_infinity=True)

    per_session: dict[str, Any] = {}
    agg_per: dict[str, list[float]] = {f"nonlinear_tta_{k}trials": [] for k in shot_counts}
    agg_wer: dict[str, list[float]] = {f"nonlinear_tta_{k}trials": [] for k in shot_counts}
    agg_sec: dict[str, list[float]] = {f"nonlinear_tta_{k}trials": [] for k in shot_counts}

    for pack in store.future_drift_packs:
        s_name = pack.session_name
        cal_pool = pack.calib_pool_unscaled
        te_pool = pack.heldout_test_unscaled
        s_res: dict[str, Any] = {}

        for k_shots in shot_counts:
            t_start = time.perf_counter()
            if k_shots == 0:
                unsup_k = min(10, len(cal_pool))
                init_arr = np.concatenate(
                    [t.neural_f16.astype(np.float32) for t in cal_pool[:unsup_k]], axis=0
                )
            else:
                k_eff = min(k_shots, len(cal_pool))
                init_arr = np.concatenate(
                    [t.neural_f16.astype(np.float32) for t in cal_pool[:k_eff]], axis=0
                )
            init_scaler = TrainSplitScaler.fit(init_arr)

            fe_cal = copy.deepcopy(base_cpu)
            adapter = LoRAResidualSessionReadIn(
                w_anchor=w_recent, b_anchor=b_recent, rank=96, bottleneck_dim=64
            )
            fe_cal.read_in = adapter
            fe_cal.freeze_for_rapid_calibration()
            fe_cal = fe_cal.to(dev)
            trainable_n = sum(p.numel() for p in adapter.parameters())

            if k_shots > 0:
                k_eff = min(k_shots, len(cal_pool))
                sub_cal = cal_pool[:k_eff]
                opt = torch.optim.AdamW(
                    [
                        {
                            "params": [adapter.ch_gain, adapter.bias],
                            "lr": 3.2e-3,
                            "weight_decay": 0.0,
                        },
                        {
                            "params": [adapter.lora_a, adapter.lora_b],
                            "lr": 2.8e-3,
                            "weight_decay": 1e-3,
                        },
                        {
                            "params": [
                                *adapter.nl_norm.parameters(),
                                *adapter.nl_gate.parameters(),
                                *adapter.nl_val.parameters(),
                                *adapter.nl_down.parameters(),
                            ],
                            "lr": 2.2e-3,
                            "weight_decay": 2e-3,
                        },
                    ],
                    eps=1e-4,
                )
                rng_k = np.random.default_rng(7100 + pack.drift_idx * 100 + k_shots)
                n_steps = 150 + k_shots * 2
                bsz_k = min(16, k_eff)
                fe_cal.train()
                for blk in fe_cal.blocks:
                    blk.eval()

                for st in range(1, n_steps + 1):
                    prog = float(st) / float(n_steps)
                    cos_m = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
                    opt.param_groups[0]["lr"] = 2.6e-3 * cos_m
                    opt.param_groups[1]["lr"] = 2.6e-3 * cos_m
                    opt.param_groups[2]["lr"] = 1.8e-3 * cos_m

                    sel = rng_k.choice(k_eff, size=bsz_k, replace=(k_eff < bsz_k))
                    b_cal = [sub_cal[int(i)] for i in sel]
                    rmax = max(int(x.neural_f16.shape[0]) for x in b_cal)
                    blen = 640 if rmax <= 640 else (960 if rmax <= 960 else 1408)
                    x_np = np.zeros((bsz_k, blen, 512), dtype=np.float32)
                    l50_list: list[int] = []
                    for bi, tr_i in enumerate(b_cal):
                        tu = min(int(tr_i.neural_f16.shape[0]), blen)
                        x_np[bi, :tu] = np.clip(
                            init_scaler.transform(tr_i.neural_f16[:tu].astype(np.float32)),
                            -10.0,
                            10.0,
                        )
                        l50_list.append(tu)

                    xb = torch.from_numpy(x_np).to(dev)
                    xb_n = xb + 0.52 * torch.randn_like(xb)
                    d0 = torch.zeros((bsz_k,), dtype=torch.long, device=dev)
                    fo = fe_cal.forward_batch(xb_n, d0, return_dense_cond=False)
                    lp_tbc = F.log_softmax(fo.phn_logits_12_5hz, dim=-1).transpose(0, 1).cpu()
                    y_cat = torch.as_tensor(
                        np.concatenate([x.target_ids for x in b_cal]), dtype=torch.long
                    )
                    y_l = torch.tensor([len(x.target_ids) for x in b_cal], dtype=torch.long)
                    l50_t = torch.tensor(l50_list, dtype=torch.long)
                    loss_c = ctc_fn(lp_tbc, y_cat, l50_t // MIMI_NEURAL_STRIDE, y_l).to(dev)
                    delta_w = torch.matmul(adapter.lora_a, adapter.lora_b)
                    reg_g = 2.5e-3 * torch.mean(delta_w * delta_w) + 2e-3 * torch.mean(
                        (adapter.ch_gain - 1.0) ** 2
                    )
                    loss_tot = loss_c + reg_g

                    opt.zero_grad(set_to_none=True)
                    torch.autograd.backward(loss_tot)
                    nn.utils.clip_grad_norm_(adapter.parameters(), 3.0)
                    opt.step()

            dt_cal = time.perf_counter() - t_start
            fe_cal.eval()

            # Causal online evaluation on `te_pool`: gentle EMA z-score + bucketed entropy TTA
            run_mu = init_scaler.mean.astype(np.float64).copy()
            run_var = (init_scaler.std.astype(np.float64) ** 2).copy()
            tta_lr = 4.0e-4 if k_shots == 0 else 1.5e-4
            tta_opt = torch.optim.AdamW([adapter.ch_gain, adapter.bias], lr=tta_lr, eps=1e-4)
            ema_a = 0.025 if k_shots == 0 else 0.004

            edits_all = 0
            tot_all = 0
            wer_logits_cache: list[tuple[Float32Array, Float32Array, str]] = []
            chunk_sz = 16

            for c_start in range(0, len(te_pool), chunk_sz):
                c_trials = te_pool[c_start : c_start + chunk_sz]
                c_normed: list[Float32Array] = []
                for tr in c_trials:
                    raw_32 = tr.neural_f16.astype(np.float32)
                    n4 = max(4, (raw_32.shape[0] // MIMI_NEURAL_STRIDE) * MIMI_NEURAL_STRIDE)
                    raw_32 = raw_32[:n4]
                    cur_std = np.sqrt(np.maximum(run_var, 1e-8)).astype(np.float32)
                    x_norm = np.clip(
                        (raw_32 - run_mu.astype(np.float32)) / cur_std, -10.0, 10.0
                    ).astype(np.float32)
                    c_normed.append(x_norm)

                    # Strictly causal per-trial session statistics update for subsequent trials
                    tr_mu = np.mean(raw_32.astype(np.float64), axis=0)
                    tr_var = np.var(raw_32.astype(np.float64), axis=0)
                    run_mu = (1.0 - ema_a) * run_mu + ema_a * tr_mu
                    run_var = (1.0 - ema_a) * run_var + ema_a * tr_var

                rmax_c = max(arr.shape[0] for arr in c_normed)
                blen_c = 640 if rmax_c <= 640 else (1024 if rmax_c <= 1024 else 1664)
                x_c_np = np.zeros((len(c_normed), blen_c, 512), dtype=np.float32)
                p_lens_clipped: list[int] = []
                f_lens_clipped: list[int] = []
                for idx_i, arr in enumerate(c_normed):
                    tu = min(arr.shape[0], blen_c)
                    x_c_np[idx_i, :tu] = arr[:tu]
                    f_lens_clipped.append(tu)
                    p_lens_clipped.append(tu // MIMI_NEURAL_STRIDE)

                xb_c = torch.from_numpy(x_c_np).to(dev)
                d_c = torch.zeros((len(c_normed),), dtype=torch.long, device=dev)
                with torch.no_grad():
                    fo_c = fe_cal.forward_batch(xb_c, d_c, return_dense_cond=False)
                    lg_c = fo_c.phn_logits_12_5hz.cpu().numpy()
                    pr_c = fo_c.prosody_pred_50hz.cpu().numpy()

                for idx_i, tr in enumerate(c_trials):
                    np_i = p_lens_clipped[idx_i]
                    nf_i = f_lens_clipped[idx_i]
                    hyp = _collapse_ctc_greedy_np(lg_c[idx_i, :np_i], blank_id=0)
                    ref = tr.target_ids.tolist()
                    edits_all += int(round(phoneme_error_rate(ref, hyp) * len(ref)))
                    tot_all += len(ref)
                    if len(wer_logits_cache) < wer_eval_per_session and tr.sentence_text:
                        wer_logits_cache.append(
                            (lg_c[idx_i, :np_i].copy(), pr_c[idx_i, :nf_i].copy(), tr.sentence_text)
                        )

                if c_start + chunk_sz < len(te_pool):
                    _unsupervised_causal_entropy_tta_step(
                        fe_cal, xb_c, p_lens_clipped, d_c, tta_opt
                    )

            per_val = float(edits_all) / float(max(1, tot_all))

            # Synthesize unseen test sentences via causal S2-Beam + Learned Prosody + MeanFlow!
            s2_stream = WordCommitSAPPIStream(
                prosody_predictor=copy.deepcopy(prosody_predictor).cpu().eval(),
                beam_decoder=beam_decoder,
            )
            mf_cpu = prior.meanflow_a.cpu().eval()
            spk_t = torch.tensor([prior.default_female_spk_idx], dtype=torch.long)
            wers: list[float] = []
            with torch.no_grad():
                for lg_12, pr_50, ref_txt in wer_logits_cache:
                    s2_stream.reset()
                    sap_chunks: list[Float32Array] = []
                    for t_f in range(pr_50.shape[0]):
                        p_idx = min(t_f // MIMI_NEURAL_STRIDE, lg_12.shape[0] - 1)
                        ch = s2_stream.step_50hz(lg_12[p_idx], pr_50[t_f])
                        if ch is not None:
                            sap_chunks.append(ch.sappi_50hz)
                    tail_ch = s2_stream.flush()
                    if tail_ch is not None:
                        sap_chunks.append(tail_ch.sappi_50hz)
                    if not sap_chunks:
                        wers.append(1.0)
                        continue
                    sap_full = np.concatenate(sap_chunks, axis=0)
                    mel_pred = (
                        mf_cpu.sample_batch(
                            torch.from_numpy(sap_full).unsqueeze(0),
                            noise_scale=0.22,
                            speaker_id=spk_t,
                        )[0]
                        .cpu()
                        .numpy()
                    )
                    wav = vocos_space.decode_50hz_batch(mel_pred, is_normalized=True)
                    wers.append(word_error_rate(ref_txt, asr_eval.transcribe_24k(wav)))
            wer_val = float(np.mean(wers)) if wers else 1.0

            key = f"nonlinear_tta_{k_shots}trials"
            s_res[key] = {
                "calib_trials": k_shots,
                "approx_calib_minutes": round(k_shots * 0.10, 2),
                "trainable_adapter_params": trainable_n,
                "frozen_backbone_ratio": round(
                    1.0 - float(trainable_n) / float(backbone_total_params + trainable_n), 4
                ),
                "unseen_raw_per": round(per_val, 4),
                "synthesized_wav2vec2_wer": round(wer_val, 4),
                "calib_wall_sec": round(dt_cal, 2),
            }
            agg_per[key].append(per_val)
            agg_wer[key].append(wer_val)
            agg_sec[key].append(dt_cal)

            del fe_cal, adapter, tta_opt
            gc.collect()
            if dev.type == "mps":
                torch.mps.empty_cache()

        per_session[s_name] = s_res
        p0 = s_res["nonlinear_tta_0trials"]["unseen_raw_per"]
        p10 = s_res["nonlinear_tta_10trials"]["unseen_raw_per"]
        p25 = s_res["nonlinear_tta_25trials"]["unseen_raw_per"]
        p50 = s_res["nonlinear_tta_50trials"]["unseen_raw_per"]
        w50 = s_res["nonlinear_tta_50trials"]["synthesized_wav2vec2_wer"]
        print(
            f"  [LoRA+TTA {s_name}] 0tr={p0:.2%} -> 10tr={p10:.2%} -> 25tr={p25:.2%} "
            f"-> 50tr={p50:.2%} (Voice WER={w50:.2%})",
            flush=True,
        )

    mean_curve: dict[str, Any] = {}
    for k in agg_per:
        mean_curve[k] = {
            "mean_unseen_raw_per": round(float(np.mean(agg_per[k])), 4),
            "mean_synthesized_wav2vec2_wer": round(float(np.mean(agg_wer[k])), 4),
            "mean_calib_wall_sec": round(float(np.mean(agg_sec[k])), 2),
        }
    return {
        "adapter_architecture": "LoRAResidual_r96_SwiGLU64_Plus_Causal_EMA_Entropy_TTA",
        "five_session_mean_curve": mean_curve,
        "per_session_breakdown": per_session,
    }
