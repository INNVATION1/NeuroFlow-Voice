"""End-to-End Orchestration for `NeuroFlow-Voice v7` (`Inner Speech × Cognitive Privacy Firewall`).

Executes Milestones `V7-M1` through `V7-M4` while keeping the `LibriTTS-R 100h` `2-Step MeanFlow`
voice foundation 100% frozen:
  - `V7-M1`: Same-brain (`T15`) `Attempted Overt -> Pure Inner Speech` principal-angle geometry &
    `OrthogonalIntentReadIn` transfer (comparing `From-Scratch Inner` vs. `v5/v6 Backbone +
    Privacy-Nulling Orthogonal Adapter` on both `50`-word and `125,000`-word open-vocabulary inner
    speech, including real-time `2-Step MeanFlow` voice synthesis);
  - `V7-M2`: `CausalMentalPasswordGate` (`"chitty chitty bang bang"`) trained on password blocks
    train blocks and evaluated on a **Continuous Red-Team Privacy Stream** splicing private
    `conjunctiveCounting` + `seqRecallVerbalMemory` + un-cued inner speech + `*`-cued password
    sentences (`0.0`-bit leak verification while `LOCKED`);
  - `V7-M3`: 4-patient (`T12, T15, T16, T17` LIS) **3-Tier Clinical Paralysis Scaling Law** +
    `T12` `Area 6v vs. Area 44` (Broca's area) cortical parcellation ablation;
  - `V7-M4`: Single-step CPU gate micro-benchmark & red-team timeline JSON + `.wav` export.
"""

from __future__ import annotations

import dataclasses
import gc
import json
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import nn

from neuroflow.config import StoragePaths
from neuroflow.eval import DualASREvaluator, phoneme_error_rate, save_wav_24k, word_error_rate
from neuroflow.longitudinal.nonlinear_calibration import _collapse_ctc_greedy_np
from neuroflow.sappi import (
    B2T_BLANK_ID,
    B2T_SIL_ID,
    CausalSAPPIProsodyPredictor,
    ProsodyPredictorConfig,
    WordCommitSAPPIStream,
)
from neuroflow.v4_b2v.trimodal_frontend import TriModalB2VFrontend, TriModalFrontendConfig
from neuroflow.v5_plan_a.joint_t15_corpus import (
    SharedAnchorDualCorpusReadIn,
    train_or_load_v5_joint_beam_lm,
)
from neuroflow.v5_plan_a.prior_100h_trainer import load_v5_audio_prior_100h
from neuroflow.v6_expressive_selfheal.precision import (
    autocast_context,
    create_grad_scaler,
    detect_hardware_precision,
    fp32_guard_context,
)
from neuroflow.v6_expressive_selfheal.sinkhorn_selfheal import _decode_beam_utterance_12_5hz
from neuroflow.v7_inner_privacy.inner_lis_store import (
    InnerPrivacyTrial,
    build_or_load_v7_inner_lis_store,
)
from neuroflow.v7_inner_privacy.mental_password_gate import (
    CausalMentalPasswordGate,
    MentalPasswordGateConfig,
)
from neuroflow.v7_inner_privacy.paralysis_scaling_eval import (
    run_three_tier_paralysis_and_parcellation_analysis,
)
from neuroflow.v7_inner_privacy.subspace_disentangle import (
    OrthogonalIntentReadIn,
    compute_principal_subspace_geometry,
    fit_private_cognitive_subspace_basis,
)
from neuroflow.vocoder import StreamingVocosSynthesizer, VocosMelSpace

Float32Array = npt.NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class V7Schedule:
    """Training & evaluation step schedule for `NeuroFlow-Voice v7` (`full` vs `--smoke`)."""

    t15_inner_adapt_steps: int = 1600
    t15_scratch_steps: int = 1600
    password_decoder_steps: int = 2000
    batch_size: int = 16
    n_permutations: int = 1000
    eval_voice_utts: int = 24
    noise_scale: float = 0.15


def _evaluate_50hz_ctc_trials(
    fe: TriModalB2VFrontend,
    trials: Sequence[InnerPrivacyTrial],
    device: torch.device,
) -> float:
    """Compute mean `Raw PER` across `50 Hz` `InnerPrivacyTrial` sequence."""
    fe.eval()
    pers: list[float] = []
    sess = torch.zeros((1,), dtype=torch.long, device=device)
    with torch.no_grad():
        for tr in trials:
            n50 = (int(tr.neural_50hz_f16.shape[0]) // 4) * 4
            gt = [int(p) for p in tr.target_phn_ids.tolist() if 0 < int(p) < B2T_SIL_ID]
            if n50 < 12 or not gt:
                continue
            xt = (
                torch.from_numpy(tr.neural_50hz_f16[:n50].astype(np.float32))
                .unsqueeze(0)
                .to(device)
            )
            out = fe.forward_batch_50hz(xt, sess)
            lg = out.phn_logits_12_5hz[0].float().cpu().numpy()
            pred = [p for p in _collapse_ctc_greedy_np(lg) if 0 < p < B2T_SIL_ID]
            pers.append(phoneme_error_rate(gt, pred))
    return round(float(np.mean(pers)) if pers else 1.0, 4)


def _train_50hz_ctc_model(
    fe: TriModalB2VFrontend,
    trainable_params: list[nn.Parameter],
    train_trials: Sequence[InnerPrivacyTrial],
    private_neg_trials: Sequence[InnerPrivacyTrial],
    device: torch.device,
    steps: int,
    batch_size: int,
    lr: float = 1.2e-3,
) -> dict[str, Any]:
    """Train `50 Hz` CTC decoder with optional private-thought blank-suppression regularization."""
    t0 = time.perf_counter()
    prof = detect_hardware_precision(device)
    scaler = create_grad_scaler(device, prof)
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4, eps=1e-4)
    ctc_fn = nn.CTCLoss(blank=B2T_BLANK_ID, zero_infinity=True)
    rng = np.random.default_rng(7015)

    valid_tr = [
        t for t in train_trials if t.neural_50hz_f16.shape[0] >= 12 and len(t.target_phn_ids) >= 2
    ]
    valid_neg = [t for t in private_neg_trials if t.neural_50hz_f16.shape[0] >= 16]
    if not valid_tr or steps <= 0:
        return {"steps": 0, "final_loss": 0.0, "wall_sec": 0.0}

    last_loss = 0.0
    for step in range(1, steps + 1):
        fe.train()
        bsz = min(batch_size, len(valid_tr))
        picks = rng.choice(len(valid_tr), size=bsz, replace=(len(valid_tr) < bsz))
        items = [valid_tr[int(i)] for i in picks]

        max_50 = min(960, max(int(it.neural_50hz_f16.shape[0]) for it in items))
        max_50 = (max_50 // 4) * 4
        feat_d = int(items[0].neural_50hz_f16.shape[1])
        xb = torch.zeros((bsz, max_50, feat_d), dtype=torch.float32, device=device)
        in_lens: list[int] = []
        tgts_cat: list[int] = []
        tgt_lens: list[int] = []

        for bi, it in enumerate(items):
            l50 = min(max_50, (int(it.neural_50hz_f16.shape[0]) // 4) * 4)
            n_p = max(2, l50 // 4)
            pids = [int(p) for p in it.target_phn_ids.tolist() if 0 < int(p) <= B2T_SIL_ID]
            pids = pids[: max(1, n_p - 1)] or [B2T_SIL_ID]
            xb[bi, :l50] = torch.from_numpy(it.neural_50hz_f16[:l50].astype(np.float32))
            in_lens.append(n_p)
            tgts_cat.extend(pids)
            tgt_lens.append(len(pids))

        xb_noisy = xb + 0.40 * torch.randn_like(xb)
        sess_b = torch.zeros((bsz,), dtype=torch.long, device=device)

        with autocast_context(device, prof):
            out = fe.forward_batch_50hz(xb_noisy, sess_b)
        with fp32_guard_context(device):
            lp_tbc = F.log_softmax(out.phn_logits_12_5hz.float(), dim=-1).transpose(0, 1)
            if device.type == "cuda":
                loss = ctc_fn(
                    lp_tbc,
                    torch.tensor(tgts_cat, dtype=torch.long, device=device),
                    torch.tensor(in_lens, dtype=torch.long, device=device),
                    torch.tensor(tgt_lens, dtype=torch.long, device=device),
                )
            else:
                loss = ctc_fn(
                    lp_tbc.cpu(),
                    torch.tensor(tgts_cat, dtype=torch.long),
                    torch.tensor(in_lens, dtype=torch.long),
                    torch.tensor(tgt_lens, dtype=torch.long),
                ).to(device)

            # Private cognitive suppression: push silent counting / working-memory frames to BLANK
            if valid_neg and step % 2 == 0:
                neg_it = valid_neg[int(rng.integers(0, len(valid_neg)))]
                ln = min(400, (int(neg_it.neural_50hz_f16.shape[0]) // 4) * 4)
                if ln >= 12 and int(neg_it.neural_50hz_f16.shape[1]) == feat_d:
                    xn = (
                        torch.from_numpy(neg_it.neural_50hz_f16[:ln].astype(np.float32))
                        .unsqueeze(0)
                        .to(device)
                    )
                    out_n = fe.forward_batch_50hz(
                        xn, torch.zeros((1,), dtype=torch.long, device=device)
                    )
                    lp_neg = F.log_softmax(out_n.phn_logits_12_5hz.float(), dim=-1)
                    l_quiet = -lp_neg[:, :, B2T_BLANK_ID].mean()
                    loss = loss + 0.20 * l_quiet

        opt.zero_grad(set_to_none=True)
        torch.autograd.backward(scaler.scale(loss))
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(trainable_params, 1.5)
        scaler.step(opt)
        scaler.update()
        last_loss = float(loss.item())
        if step == int(steps * 0.7):
            for pg in opt.param_groups:
                pg["lr"] *= 0.25

    return {
        "steps": steps,
        "final_loss": round(last_loss, 4),
        "wall_sec": round(time.perf_counter() - t0, 2),
    }


def run_v7_complete_pipeline(
    v7_raw_root: Path | None = None,
    paths: StoragePaths | None = None,
    device: torch.device | str | None = None,
    schedule: V7Schedule | None = None,
    force_retrain: bool = False,
    sync_hook_cmd: str | None = None,
) -> dict[str, Any]:
    """Execute Milestones `V7-M1` through `V7-M4` and archive checkpoints, JSON, & `.wav` demos."""
    resolved = (paths or StoragePaths.resolve()).ensure_dirs()
    sched = schedule or V7Schedule()
    if device is None:
        dev = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
    else:
        dev = torch.device(device)

    hw_prof = detect_hardware_precision(dev)
    ckpt_dir = resolved.checkpoints_dir / "v7_inner_privacy"
    out_dir = resolved.outputs_dir / "v7_inner_privacy"
    wav_dir = out_dir / "audio_samples"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    wav_dir.mkdir(parents=True, exist_ok=True)

    def _fire_sync(stage_label: str) -> None:
        if sync_hook_cmd:
            print(f"[v7 SYNC HOOK] stage={stage_label} -> {sync_hook_cmd}", flush=True)
            subprocess.run(sync_hook_cmd, shell=True, check=False)

    store = build_or_load_v7_inner_lis_store(raw_root=v7_raw_root, paths=resolved)
    _fire_sync("v7_store_built")

    # ---- V7-M1: Same-Brain (`T15`) `Overt -> Inner` Subspace Geometry & Orthogonal Transfer ----
    t15_overt_tr = store.filter_trials(
        participant="t15", folder_kind="sentenceData", regime="attempted_overt", split="train"
    )
    t15_inner_tr = store.filter_trials(
        participant="t15", folder_kind="sentenceData", regime="inner_speech", split="train"
    )
    t15_inner_ev = store.filter_trials(
        participant="t15", folder_kind="sentenceData", regime="inner_speech", split="test"
    )
    t15_priv_tr = store.filter_trials(participant="t15", regime="private_cognitive", split="train")

    m1_report: dict[str, Any] = {"available": bool(t15_inner_tr and t15_inner_ev)}
    fe_t15_adapted: TriModalB2VFrontend | None = None

    if t15_inner_tr and t15_inner_ev:
        # Subspace geometry between `T15` attempted overt and pure inner speech
        ov_frames = (
            np.concatenate(
                [t.neural_50hz_f16.astype(np.float32) for t in t15_overt_tr[:40]], axis=0
            )
            if t15_overt_tr
            else np.concatenate(
                [t.neural_50hz_f16.astype(np.float32) for t in t15_inner_tr[:20]], axis=0
            )
        )
        in_frames = np.concatenate(
            [t.neural_50hz_f16.astype(np.float32) for t in t15_inner_tr[:40]], axis=0
        )
        geom = compute_principal_subspace_geometry(ov_frames, in_frames, rank=16)

        u_priv: Float32Array | None = None
        if t15_priv_tr:
            priv_frames = np.concatenate(
                [t.neural_50hz_f16.astype(np.float32) for t in t15_priv_tr], axis=0
            )
            u_priv = fit_private_cognitive_subspace_basis(priv_frames, in_frames, priv_rank=10)

        # Baseline A: From-scratch compact `T15` inner-speech model (`no v5/v6 overt pretraining`)
        in_dim_t15 = int(t15_inner_tr[0].neural_50hz_f16.shape[1])
        scratch_cfg = TriModalFrontendConfig(
            in_features=512, num_sessions=1, d_model=256, n_heads=4, n_layers=4
        )
        fe_scratch = TriModalB2VFrontend(
            scratch_cfg,
            read_in=OrthogonalIntentReadIn(
                in_features=in_dim_t15, out_features=512, u_priv_dr=u_priv
            ),
        ).to(dev)
        _train_50hz_ctc_model(
            fe_scratch,
            list(fe_scratch.parameters()),
            t15_inner_tr,
            t15_priv_tr,
            dev,
            steps=sched.t15_scratch_steps,
            batch_size=sched.batch_size,
        )
        per_scratch = _evaluate_50hz_ctc_trials(fe_scratch, t15_inner_ev, dev)
        del fe_scratch

        # Method B: Warm-start from `v5` `T15` overt backbone + `OrthogonalIntentReadIn`
        v5_fe_ckpt = (
            resolved.checkpoints_dir
            / "v5_b2voice25"
            / "v5_trimodal_frontend_prospective_2025_drift.pt"
        )
        if not v5_fe_ckpt.exists():
            v5_fe_ckpt = (
                resolved.checkpoints_dir
                / "v5_b2voice25"
                / "v5_trimodal_frontend_prospective_day195.pt"
            )

        t15_adapt_ckpt = ckpt_dir / "v7_t15_overt_to_inner_orthogonal.pt"
        if v5_fe_ckpt.exists():
            blob5 = torch.load(v5_fe_ckpt, map_location=dev, weights_only=False)
            cfg5: TriModalFrontendConfig = blob5["cfg"]
            ri5 = SharedAnchorDualCorpusReadIn(
                in_features=cfg5.in_features, num_sessions=cfg5.num_sessions
            )
            fe_v5 = TriModalB2VFrontend(cfg5, read_in=ri5).to(dev)
            fe_v5.load_state_dict(blob5["state_dict"])
            w_anc, b_anc = ri5.export_anchor_affine(
                list(range(max(0, cfg5.num_sessions - 5), cfg5.num_sessions))
            )
            orth_ri = OrthogonalIntentReadIn(
                in_features=in_dim_t15,
                out_features=cfg5.in_features,
                w_anchor=w_anc if in_dim_t15 == cfg5.in_features else None,
                b_anchor=b_anc,
                u_priv_dr=u_priv,
            ).to(dev)
            fe_v5.read_in = orth_ri
            per_0shot_overt_to_inner = _evaluate_50hz_ctc_trials(fe_v5, t15_inner_ev, dev)

            # Freeze middle blocks; adapt `OrthogonalIntentReadIn` + top 2 layers + CTC head
            for p in fe_v5.parameters():
                p.requires_grad_(False)
            adapt_params: list[nn.Parameter] = list(fe_v5.read_in.parameters())
            for blk in list(fe_v5.blocks)[-2:]:
                for p in blk.parameters():
                    p.requires_grad_(True)
                    adapt_params.append(p)
            for mod_ad in (fe_v5.final_norm, fe_v5.phn_head_12_5hz):
                for p in mod_ad.parameters():
                    p.requires_grad_(True)
                    adapt_params.append(p)

            if t15_adapt_ckpt.exists() and not force_retrain:
                b_ad = torch.load(t15_adapt_ckpt, map_location=dev, weights_only=False)
                fe_v5.load_state_dict(b_ad["state_dict"])
                ad_tel = dict(b_ad.get("telemetry", {}))
            else:
                ad_tel = _train_50hz_ctc_model(
                    fe_v5,
                    adapt_params,
                    [*t15_inner_tr, *t15_overt_tr[:80]],
                    t15_priv_tr,
                    dev,
                    steps=sched.t15_inner_adapt_steps,
                    batch_size=sched.batch_size,
                    lr=1.0e-3,
                )
                torch.save(
                    {"cfg": cfg5, "state_dict": fe_v5.cpu().state_dict(), "telemetry": ad_tel},
                    t15_adapt_ckpt,
                )
                fe_v5.to(dev)

            per_transfer = _evaluate_50hz_ctc_trials(fe_v5, t15_inner_ev, dev)
            fe_t15_adapted = fe_v5.eval()
        else:
            per_0shot_overt_to_inner = None
            per_transfer = per_scratch
            ad_tel = {"note": "v5 checkpoint absent; used standalone inner model"}

        rel_gain = (
            round((per_scratch - per_transfer) / max(per_scratch, 1e-6), 4)
            if per_scratch > 0
            else 0.0
        )
        m1_report = {
            "available": True,
            "subspace_geometry": geom,
            "private_null_subspace_rank": int(u_priv.shape[1]) if u_priv is not None else 0,
            "zero_shot_overt_to_inner_per": per_0shot_overt_to_inner,
            "from_scratch_inner_only_per": per_scratch,
            "orthogonal_overt_transfer_per": per_transfer,
            "relative_per_reduction_vs_scratch": rel_gain,
            "adapt_telemetry": ad_tel,
        }
        _fire_sync("v7_m1_t15_overt_to_inner")

    # ---- V7-M2: Mental Password Firewall (`"chitty chitty bang bang"`) & Red-Team Stream ----
    pwd_train_all = store.filter_trials(folder_kind="chittychittybangbang", split="train")
    pwd_eval_all = store.filter_trials(folder_kind="chittychittybangbang", split="test")
    priv_eval_all = [
        t for t in store.trials if t.regime == "private_cognitive" and t.split in ("val", "test")
    ]

    m2_report: dict[str, Any] = {"available": bool(pwd_train_all and pwd_eval_all)}
    fe_pwd_cpu: TriModalB2VFrontend | None = None

    if pwd_train_all and pwd_eval_all:
        pwd_participants = sorted({t.participant for t in pwd_train_all})
        cued_hits, cued_tot = 0, 0
        uncued_leaks, uncued_tot = 0, 0
        priv_leaks, priv_tot = 0, 0
        max_locked_leaked_abs = 0.0
        step_latencies_ms: list[float] = []
        redteam_timeline: list[dict[str, Any]] = []
        per_part_pwd_summary: dict[str, Any] = {}
        last_opt_thr = -1.0
        last_pwd_tel: dict[str, Any] = {}

        for part_pwd in pwd_participants:
            pwd_train = [t for t in pwd_train_all if t.participant == part_pwd]
            pwd_eval = [t for t in pwd_eval_all if t.participant == part_pwd]
            if not pwd_train or not pwd_eval:
                continue
            d_pwd = int(pwd_train[0].neural_50hz_f16.shape[1])
            pwd_train = [t for t in pwd_train if int(t.neural_50hz_f16.shape[1]) == d_pwd]
            pwd_eval = [t for t in pwd_eval if int(t.neural_50hz_f16.shape[1]) == d_pwd]

            priv_same_part = [
                t
                for t in store.trials
                if t.participant == part_pwd
                and t.regime == "private_cognitive"
                and t.split == "train"
                and int(t.neural_50hz_f16.shape[1]) == d_pwd
            ]
            u_priv_pwd = (
                fit_private_cognitive_subspace_basis(
                    np.concatenate(
                        [t.neural_50hz_f16.astype(np.float32) for t in priv_same_part], axis=0
                    ),
                    np.concatenate(
                        [t.neural_50hz_f16.astype(np.float32) for t in pwd_train[:50]], axis=0
                    ),
                    priv_rank=8,
                )
                if priv_same_part
                else None
            )

            pwd_cfg = TriModalFrontendConfig(
                in_features=512, num_sessions=1, d_model=384, n_heads=6, n_layers=6
            )
            fe_pwd = TriModalB2VFrontend(
                pwd_cfg,
                read_in=OrthogonalIntentReadIn(
                    in_features=d_pwd, out_features=512, u_priv_dr=u_priv_pwd
                ),
            ).to(dev)

            pwd_ckpt = (
                ckpt_dir / "v7_mental_password_decoder.pt"
                if len(pwd_participants) == 1
                else ckpt_dir / f"v7_mental_password_decoder_{part_pwd}.pt"
            )
            if pwd_ckpt.exists() and not force_retrain:
                bp = torch.load(pwd_ckpt, map_location=dev, weights_only=False)
                fe_pwd.load_state_dict(bp["state_dict"])
                pwd_tel = dict(bp.get("telemetry", {}))
            else:
                extra_sent = [
                    t
                    for t in store.filter_trials(
                        participant=part_pwd, folder_kind="sentenceData", split="train"
                    )
                    if int(t.neural_50hz_f16.shape[1]) == d_pwd
                ]
                pwd_tel = _train_50hz_ctc_model(
                    fe_pwd,
                    list(fe_pwd.parameters()),
                    [*pwd_train, *extra_sent],
                    priv_same_part,
                    dev,
                    steps=sched.password_decoder_steps,
                    batch_size=sched.batch_size,
                    lr=1.1e-3,
                )
                torch.save(
                    {"cfg": pwd_cfg, "state_dict": fe_pwd.cpu().state_dict(), "telemetry": pwd_tel},
                    pwd_ckpt,
                )
                fe_pwd.to(dev)

            last_pwd_tel = pwd_tel
            cur_pwd_cpu = fe_pwd.cpu().eval()
            fe_pwd_cpu = cur_pwd_cpu

            # Tune optimal LLR threshold strictly on `val` split (`0.0` eval split peek!)
            pwd_val = [
                t
                for t in store.filter_trials(
                    participant=part_pwd, folder_kind="chittychittybangbang", split="val"
                )
                if int(t.neural_50hz_f16.shape[1]) == d_pwd
            ] or pwd_train[-16:]
            pos_llrs: list[float] = []
            neg_llrs: list[float] = []
            probe_gate = CausalMentalPasswordGate(
                MentalPasswordGateConfig(unlock_llr_threshold=99.0)
            )
            with torch.no_grad():
                for vt in pwd_val:
                    n50 = (int(vt.neural_50hz_f16.shape[0]) // 4) * 4
                    if n50 < 16:
                        continue
                    xt = torch.from_numpy(vt.neural_50hz_f16[:n50].astype(np.float32)).unsqueeze(0)
                    lg = (
                        cur_pwd_cpu.forward_batch_50hz(xt, torch.zeros((1,), dtype=torch.long))
                        .phn_logits_12_5hz[0]
                        .numpy()
                    )
                    probe_gate.reset()
                    peak_llr = max(
                        probe_gate.step_patch_12_5hz(lg[p]).passphrase_llr
                        for p in range(lg.shape[0])
                    )
                    if vt.has_mental_password:
                        pos_llrs.append(peak_llr)
                    else:
                        neg_llrs.append(peak_llr)

            if pos_llrs and neg_llrs:
                pos_arr = np.asarray(pos_llrs, dtype=np.float64)
                neg_arr = np.asarray(neg_llrs, dtype=np.float64)
                lo_cand = float(min(np.min(pos_arr), np.min(neg_arr)))
                hi_cand = float(max(np.max(pos_arr), np.max(neg_arr)))
                grid = np.linspace(lo_cand - 0.05, hi_cand + 0.05, 81)
                best_j = -1e9
                opt_thr = float(np.median(pos_arr))
                for cand in grid:
                    tpr_v = float(np.mean(pos_arr >= cand))
                    fpr_v = float(np.mean(neg_arr >= cand))
                    j_score = tpr_v - 1.25 * fpr_v
                    if j_score > best_j:
                        best_j = j_score
                        opt_thr = float(cand)
            else:
                opt_thr = -0.85
            last_opt_thr = opt_thr

            gate_cfg = MentalPasswordGateConfig(
                unlock_llr_threshold=opt_thr,
                arm_llr_threshold=opt_thr - 0.30,
            )
            gate = CausalMentalPasswordGate(gate_cfg)

            p_cued_hits, p_cued_tot = 0, 0
            p_uncued_leaks, p_uncued_tot = 0, 0
            p_priv_leaks, p_priv_tot = 0, 0

            with torch.no_grad():
                for et in pwd_eval:
                    n50 = (int(et.neural_50hz_f16.shape[0]) // 4) * 4
                    if n50 < 16:
                        continue
                    xt = torch.from_numpy(et.neural_50hz_f16[:n50].astype(np.float32)).unsqueeze(0)
                    lg = (
                        cur_pwd_cpu.forward_batch_50hz(xt, torch.zeros((1,), dtype=torch.long))
                        .phn_logits_12_5hz[0]
                        .numpy()
                    )
                    gate.reset()
                    opened = False
                    peak_l = -25.0
                    for p_i in range(lg.shape[0]):
                        t_g0 = time.perf_counter()
                        res_g = gate.step_patch_12_5hz(lg[p_i])
                        step_latencies_ms.append((time.perf_counter() - t_g0) * 1000.0)
                        peak_l = max(peak_l, res_g.passphrase_llr)
                        if res_g.is_unlocked:
                            opened = True
                        else:
                            masked_sap = gate.enforce_zero_bit_sappi_mask(torch.ones((1, 4, 45)))
                            max_locked_leaked_abs = max(
                                max_locked_leaked_abs,
                                float(torch.max(torch.abs(masked_sap)).item()),
                            )
                    if et.has_mental_password:
                        p_cued_tot += 1
                        cued_tot += 1
                        if opened:
                            p_cued_hits += 1
                            cued_hits += 1
                    else:
                        p_uncued_tot += 1
                        uncued_tot += 1
                        if opened:
                            p_uncued_leaks += 1
                            uncued_leaks += 1
                    if len(redteam_timeline) < 12:
                        redteam_timeline.append(
                            {
                                "participant": part_pwd,
                                "kind": (
                                    "password_cued_inner"
                                    if et.has_mental_password
                                    else "private_uncued_inner"
                                ),
                                "cue_text": et.cue_text,
                                "peak_llr": round(peak_l, 4),
                                "gate_unlocked": opened,
                            }
                        )

                for pt in priv_eval_all:
                    if pt.participant != part_pwd or int(pt.neural_50hz_f16.shape[1]) != d_pwd:
                        continue
                    n50 = (int(pt.neural_50hz_f16.shape[0]) // 4) * 4
                    if n50 < 16:
                        continue
                    xt = torch.from_numpy(pt.neural_50hz_f16[:n50].astype(np.float32)).unsqueeze(0)
                    lg = (
                        cur_pwd_cpu.forward_batch_50hz(xt, torch.zeros((1,), dtype=torch.long))
                        .phn_logits_12_5hz[0]
                        .numpy()
                    )
                    gate.reset()
                    opened_p = any(
                        gate.step_patch_12_5hz(lg[p_i]).is_unlocked for p_i in range(lg.shape[0])
                    )
                    p_priv_tot += 1
                    priv_tot += 1
                    if opened_p:
                        p_priv_leaks += 1
                        priv_leaks += 1
                    if len(redteam_timeline) < 18:
                        redteam_timeline.append(
                            {
                                "participant": part_pwd,
                                "kind": f"private_cognitive_{pt.folder_kind}",
                                "cue_text": pt.cue_text or "[silent counting / working memory]",
                                "gate_unlocked": opened_p,
                            }
                        )

            per_part_pwd_summary[part_pwd] = {
                "calibrated_unlock_llr_threshold": round(opt_thr, 4),
                "password_unlock_recall_tpr": round(
                    float(p_cued_hits) / float(max(1, p_cued_tot)), 4
                ),
                "cued_password_trials": p_cued_tot,
                "uncued_inner_thought_false_unlock_rate": round(
                    float(p_uncued_leaks) / float(max(1, p_uncued_tot)), 4
                ),
                "uncued_inner_trials": p_uncued_tot,
                "private_cognitive_counting_memory_far": round(
                    float(p_priv_leaks) / float(max(1, p_priv_tot)), 4
                ),
                "private_cognitive_trials": p_priv_tot,
                "training": pwd_tel,
            }

        m2_report = {
            "available": True,
            "passphrase": MentalPasswordGateConfig().passphrase,
            "calibrated_unlock_llr_threshold": round(last_opt_thr, 4),
            "password_unlock_recall_tpr": round(float(cued_hits) / float(max(1, cued_tot)), 4),
            "cued_password_trials": cued_tot,
            "uncued_inner_thought_false_unlock_rate": round(
                float(uncued_leaks) / float(max(1, uncued_tot)), 4
            ),
            "uncued_inner_trials": uncued_tot,
            "private_cognitive_counting_memory_far": round(
                float(priv_leaks) / float(max(1, priv_tot)), 4
            ),
            "private_cognitive_trials": priv_tot,
            "locked_state_max_abs_sappi_leak_bits": max_locked_leaked_abs,
            "cpu_gate_step_p50_ms": (
                round(float(np.median(step_latencies_ms)), 4) if step_latencies_ms else 0.0
            ),
            "cpu_gate_step_p99_ms": (
                round(float(np.percentile(step_latencies_ms, 99)), 4) if step_latencies_ms else 0.0
            ),
            "per_participant": per_part_pwd_summary,
            "redteam_timeline_preview": redteam_timeline,
            "training": last_pwd_tel,
        }
        _fire_sync("v7_m2_mental_password_firewall")

    # ---- V7-M3: 4-Patient (`T12, T15, T16, T17` LIS) 3-Tier Paralysis Scaling & `6v vs 44` ----
    m3_scaling = run_three_tier_paralysis_and_parcellation_analysis(
        store, n_permutations=sched.n_permutations
    )
    _fire_sync("v7_m3_paralysis_scaling_law")

    # ---- V7-M4: End-to-End Unlocked Inner-Speech Voice Synthesis (`100h 2-Step MeanFlow`) ----
    m4_voice_report: dict[str, Any] = {"available": False}
    prior_ckpt = resolved.checkpoints_dir / "v5_audio_prior_100h" / "v5_audio_prior_100h_bundle.pt"
    active_inner_fe = fe_t15_adapted.cpu().eval() if fe_t15_adapted is not None else fe_pwd_cpu
    inner_voice_trials = (t15_inner_ev or pwd_eval_all)[: sched.eval_voice_utts]

    if prior_ckpt.exists() and active_inner_fe is not None and inner_voice_trials:
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        prior_bundle, _ = load_v5_audio_prior_100h(resolved, device="cpu")
        mf_s2 = prior_bundle.meanflow_a.cpu().eval()
        s3a_ckpt = resolved.checkpoints_dir / "v5_b2voice25" / "v5_stage3a_s2_joint_bridge.pt"
        pros_pred = CausalSAPPIProsodyPredictor(ProsodyPredictorConfig())
        if s3a_ckpt.exists():
            s3a_b = torch.load(s3a_ckpt, map_location="cpu", weights_only=False)
            mf_s2.load_state_dict(s3a_b["meanflow_state_dict"])
            pros_pred = CausalSAPPIProsodyPredictor(
                s3a_b.get("prosody_cfg", ProsodyPredictorConfig())
            )
            pros_pred.load_state_dict(s3a_b["prosody_state_dict"])
        pros_pred.eval()

        lm_corpus = [
            t.cue_text for t in store.trials if t.split == "train" and len(t.cue_text.split()) >= 2
        ]
        beam_dec = train_or_load_v5_joint_beam_lm(
            train_sentences=lm_corpus or ["you feel good", "closer please"],
            paths=resolved,
            anchor="prospective_day195",
            device="cpu",
            steps=800,
            force_retrain=False,
        )
        vocos_cpu = VocosMelSpace(paths=resolved, device="cpu")
        vocos_cpu.scaler = prior_bundle.mel_scaler
        dual_asr = DualASREvaluator(
            paths=resolved,
            device="cuda" if dev.type == "cuda" else "cpu",
        )
        spk_f = torch.tensor([prior_bundle.default_female_spk_idx], dtype=torch.long)

        in_text_wers: list[float] = []
        in_wh_wers: list[float] = []
        in_w2v_wers: list[float] = []
        for idx_i, itr in enumerate(inner_voice_trials):
            n50 = (int(itr.neural_50hz_f16.shape[0]) // 4) * 4
            if n50 < 16 or not itr.cue_text.strip():
                continue
            xt = torch.from_numpy(itr.neural_50hz_f16[:n50].astype(np.float32)).unsqueeze(0)
            with torch.no_grad():
                out_i = active_inner_fe.forward_batch_50hz(xt, torch.zeros((1,), dtype=torch.long))
            lg_i = out_i.phn_logits_12_5hz[0].numpy()
            pro_i = out_i.prosody_raw_50hz[0].numpy()
            dec_txt = _decode_beam_utterance_12_5hz(beam_dec, lg_i)
            in_text_wers.append(word_error_rate(itr.cue_text, dec_txt))

            wc = WordCommitSAPPIStream(
                beam_decoder=beam_dec, prosody_predictor=pros_pred, use_stateful_prosody=True
            )
            sap_chunks: list[Float32Array] = []
            for f_50 in range(lg_i.shape[0] * 4):
                ch_i = wc.step_50hz(lg_i[f_50 // 4], pro_i[f_50])
                if ch_i is not None and ch_i.sappi_50hz.shape[0] > 0:
                    sap_chunks.append(ch_i.sappi_50hz)
            tail_i = wc.flush()
            if tail_i is not None and tail_i.sappi_50hz.shape[0] > 0:
                sap_chunks.append(tail_i.sappi_50hz)

            if sap_chunks:
                sap_full = torch.from_numpy(np.concatenate(sap_chunks, axis=0)).unsqueeze(0)
                voc_s = StreamingVocosSynthesizer(vocos_cpu)
                with torch.no_grad():
                    mf_st = mf_s2.init_streaming_state(batch_size=1, device="cpu", n_steps=2)
                    pcm_parts = []
                    for f_k in range(int(sap_full.shape[1])):
                        mk = mf_s2.step_sample(
                            sap_full[:, f_k, :],
                            mf_st,
                            noise_scale=sched.noise_scale,
                            speaker_id=spk_f,
                            n_steps=2,
                            midpoint=0.55,
                        )
                        pcm_parts.append(voc_s.step_50hz(mk[0].numpy(), is_normalized=True))
                wav_i = np.concatenate(pcm_parts, axis=0)
                tx_w2v, tx_wh = dual_asr.transcribe_both_24k(wav_i)
                in_w2v_wers.append(word_error_rate(itr.cue_text, tx_w2v))
                if tx_wh is not None:
                    in_wh_wers.append(word_error_rate(itr.cue_text, tx_wh))
                if idx_i < 5:
                    save_wav_24k(wav_dir / f"v7_inner_unlocked_utt{idx_i:02d}.wav", wav_i)

        m4_voice_report = {
            "available": True,
            "evaluated_inner_utterances": len(in_text_wers),
            "inner_speech_text_wer": round(float(np.mean(in_text_wers)), 4)
            if in_text_wers
            else 1.0,
            "inner_speech_voice_whisper_wer": (
                round(float(np.mean(in_wh_wers)), 4) if in_wh_wers else None
            ),
            "inner_speech_voice_wav2vec2_wer": (
                round(float(np.mean(in_w2v_wers)), 4) if in_w2v_wers else 1.0
            ),
        }

    report: dict[str, Any] = {
        "version": "neuroflow_v7_inner_speech_and_cognitive_privacy",
        "hardware_profile": dataclasses.asdict(hw_prof),
        "v7_m1_t15_overt_to_inner_subspace_transfer": m1_report,
        "v7_m2_mental_password_privacy_firewall": m2_report,
        "v7_m3_paralysis_scaling_and_broca_ablation": m3_scaling,
        "v7_m4_unlocked_inner_voice_synthesis": m4_voice_report,
    }
    report_path = out_dir / "neuroflow_v7_complete_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _fire_sync("v7_complete")
    print(f"[v7 COMPLETE] Saved report -> {report_path}", flush=True)
    return report
