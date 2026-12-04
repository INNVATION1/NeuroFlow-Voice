#!/usr/bin/env python3
"""NeuroFlow-Voice v5 (`Plan A`) Runner: `100h 2-Step MeanFlow` + Causal Same-Brain Co-Training.

Executes Milestones A1 -> A5 end-to-end under strict isolation from `v1-v4` checkpoints:
  - A1/A2: `LibriTTS-R 100h` 160-speaker `hidden=512` `2-Step MeanFlow` + Differentiable
    Acoustic Intelligibility Loss (`v5_audio_prior_100h`);
  - A3: Cross-word stateful `CausalSAPPIProsodyPredictor` + Stage 3A `Mode S2` joint tuning;
  - A4: Two-Anchor Strictly Causal Prospective `T15` (`B2V25 + B2T25`) Dual-Rate Co-Training
    + expanded zero-leakage 3-layer `CausalWordLM`;
  - A5: `20 ms` `FrameSyncSAPPIStream` + Stage 3B `Mode S1-Dense` gated-LoRA bridge + fused
    `2-Step` CPU ONNX export + Dual-ASR (`Whisper-small.en` + `Wav2Vec2-Base-960h`) evaluation.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import dataclasses
import json
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any, cast

import torch

from neuroflow.acoustic_prior import (
    build_or_load_libritts_sappi_store,
    load_pretrained_audio_prior,
)
from neuroflow.config import StoragePaths
from neuroflow.longitudinal import build_or_load_longitudinal_b2t_store
from neuroflow.v4_b2v import (
    build_or_load_b2v25_trimodal_store,
    inspect_control_experiment_blocks,
    resolve_b2v25_raw_root,
)
from neuroflow.v5_plan_a import (
    ProspectiveAnchor,
    V5PlanASchedule,
    V5Prior100hConfig,
    evaluate_v5_complete,
    run_v5_training_and_joint_finetune,
    train_or_load_v5_audio_prior_100h,
)


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run NeuroFlow-Voice v5 (Plan A: 100h 2-Step MeanFlow + T15 Co-Training)."
    )
    parser.add_argument("--b2v25-root", type=Path, default=None)
    parser.add_argument(
        "--anchor",
        choices=("prospective_day195", "prospective_2025_drift"),
        default="prospective_day195",
        help="Strict causal chronological cutoff for B2T25 co-training.",
    )
    parser.add_argument(
        "--libritts-raw-subdir",
        type=str,
        default="libritts_r_100h",
        help="Raw LibriTTS-R subdir under `data/raw/` (`libritts_r_100h` or `libritts_r`).",
    )
    parser.add_argument(
        "--libritts-cache-subdir",
        type=str,
        default="libritts_r_100h_sappi_d64",
        help="Processed memmap cache dir under `data/processed/`.",
    )
    parser.add_argument(
        "--use-existing-v4-prior",
        action="store_true",
        help="Reuse existing v2/v4 25h prior instead of training/loading v5 100h prior.",
    )
    parser.add_argument("--enable-whisper-tiny-loss", action="store_true")
    parser.add_argument("--disable-whisper-eval", action="store_true")
    parser.add_argument("--no-b2t25-cotrain", action="store_true")
    parser.add_argument("--max-sessions", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--preprocess-only",
        action="store_true",
        help="Only build & verify the LibriTTS-R 100h SAPPI memmap cache and exit.",
    )
    parser.add_argument(
        "--stage",
        choices=("all", "prior_only", "neural_and_eval"),
        default="all",
        help="Run all stages, A1/A2 prior only, or neural+joint+eval using cached prior.",
    )
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--stage1-steps", type=int, default=None)
    parser.add_argument("--stage3a-steps", type=int, default=None)
    parser.add_argument("--stage3b-steps", type=int, default=None)
    parser.add_argument("--eval-utts", type=int, default=36)
    parser.add_argument("--sync-hook-cmd", type=str, default=None)
    args = parser.parse_args()

    def _trigger_sync(stage_label: str) -> None:
        if not args.sync_hook_cmd:
            return
        print(
            f"[SYNC HOOK] Synchronously backing up v5 artifacts after `{stage_label}`...",
            flush=True,
        )
        subprocess.run(shlex.split(args.sync_hook_cmd), check=True)
        os.sync()
        print(f"[SYNC HOOK DONE] `{stage_label}` safely persisted to Drive.", flush=True)

    t_start = time.perf_counter()
    dev = _select_device()
    paths = StoragePaths.resolve().ensure_dirs()
    anchor = cast(ProspectiveAnchor, args.anchor)
    b2v_root = (
        args.b2v25_root.resolve() if args.b2v25_root is not None else resolve_b2v25_raw_root(paths)
    )
    print(
        f"[v5 Plan A] Device={dev} | Anchor={anchor} | Storage={paths.storage_root} | "
        f"B2V25={b2v_root}",
        flush=True,
    )

    # 1. Milestone A1 & A2: LibriTTS-R 100h 2-Step MeanFlow Prior + Mel Phoneme Judge
    lt_store = None
    mel_judge = None
    raw_lt_candidate = paths.raw_dir / args.libritts_raw_subdir
    cache_lt_candidate = paths.processed_dir / args.libritts_cache_subdir / "index.json"
    if (
        not raw_lt_candidate.exists()
        and not cache_lt_candidate.exists()
        and (paths.raw_dir / "libritts_r").exists()
    ):
        args.libritts_raw_subdir = "libritts_r"
        args.libritts_cache_subdir = "libritts_r_sappi_d64"
        raw_lt_candidate = paths.raw_dir / "libritts_r"
        cache_lt_candidate = paths.processed_dir / args.libritts_cache_subdir / "index.json"

    if raw_lt_candidate.exists() or cache_lt_candidate.exists():
        lt_store = build_or_load_libritts_sappi_store(
            paths=paths,
            mimi_hours_cap=0.0,
            mimi_proj_dim=64,
            align_device=dev,
            raw_subdir=args.libritts_raw_subdir,
            cache_subdir=args.libritts_cache_subdir,
        )
        _trigger_sync("libritts_100h_preprocessed")

    if args.preprocess_only:
        if lt_store is None:
            raise FileNotFoundError(
                f"Neither raw {raw_lt_candidate} nor cache {cache_lt_candidate} found."
            )
        tot_f = sum(u.mel_norm_50hz.shape[0] for u in lt_store.train_utts)
        print(
            f"[PREPROCESS COMPLETE] {args.libritts_cache_subdir}: "
            f"speakers={lt_store.num_speakers} | train={len(lt_store.train_utts)} "
            f"({tot_f / 180000.0:.2f} h) | val={len(lt_store.val_utts)} | "
            f"test={len(lt_store.test_utts)} | wall={time.perf_counter() - t_start:.1f}s",
            flush=True,
        )
        return

    if args.use_existing_v4_prior or lt_store is None:
        prior_bundle = load_pretrained_audio_prior(paths=paths, device="cpu")
    else:
        prior_cfg = (
            V5Prior100hConfig(
                max_active_speakers=16,
                hidden_dim=192,
                speaker_emb_dim=32,
                dilations=(1, 2, 4, 1),
                batch_size=16,
                cfm_steps=160,
                mf_steps=120,
                polish_steps=40,
                judge_steps=100,
                eval_utt_count=6,
                enable_whisper_tiny_enc_loss=bool(args.enable_whisper_tiny_loss),
            )
            if args.smoke
            else V5Prior100hConfig(
                enable_whisper_tiny_enc_loss=bool(args.enable_whisper_tiny_loss),
            )
        )
        prior_bundle, mel_judge = train_or_load_v5_audio_prior_100h(
            store=lt_store,
            paths=paths,
            cfg=prior_cfg,
            train_device=dev,
            raw_subdir=args.libritts_raw_subdir,
            cache_subdir=args.libritts_cache_subdir,
            force_retrain=bool(args.force_retrain) and args.stage != "neural_and_eval",
            on_stage_complete=_trigger_sync,
        )
        _trigger_sync("v5_audio_prior_100h")

    if args.stage == "prior_only":
        print(
            f"[PRIOR STAGE COMPLETE] Saved v5_audio_prior_100h in "
            f"{time.perf_counter() - t_start:.1f}s.",
            flush=True,
        )
        print(json.dumps(prior_bundle.eval_summary, indent=2), flush=True)
        return

    # 2. Load B2V25 (`10 ms`) & optional B2T25 (`45-Session`) same-brain stores
    max_sess = args.max_sessions if args.max_sessions is not None else (3 if args.smoke else None)
    b2v_store = build_or_load_b2v25_trimodal_store(
        paths=paths,
        b2v_raw_root=b2v_root,
        prior_bundle=prior_bundle,
        max_sessions=max_sess,
        device=dev,
    )
    b2t_store = None
    b2t_cache_exists = (paths.processed_dir / "b2t25_longitudinal_40plus5" / "meta.json").exists()
    if not args.no_b2t25_cotrain and (b2t_cache_exists or (paths.raw_dir / "b2t25").exists()):
        try:
            b2t_store = build_or_load_longitudinal_b2t_store(paths=paths, align_device=dev)
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] Proceeding without B2T25 co-training ({exc})", flush=True)

    # 3. Milestones A3, A4, A5: Dual-Corpus Frontend + Stage 3A + Stage 3B
    if args.smoke:
        sched = V5PlanASchedule(
            stage1_cotrain_steps=args.stage1_steps or 180,
            stage3a_steps=args.stage3a_steps or 80,
            stage3b_steps=args.stage3b_steps or 80,
            prosody_base_steps=80,
            lm_steps=120,
            batch_size=12,
            eval_every=90,
            calib_steps_day195=35,
        )
        d_mod, n_lay, n_hd = 256, 4, 4
    else:
        sched = V5PlanASchedule(
            stage1_cotrain_steps=args.stage1_steps or 16000,
            stage3a_steps=args.stage3a_steps or 4000,
            stage3b_steps=args.stage3b_steps or 2000,
        )
        d_mod, n_lay, n_hd = 512, 8, 8

    fe, dense_mf, pros_pred, beam_dec, pool, train_tel = run_v5_training_and_joint_finetune(
        b2v_store=b2v_store,
        prior_bundle=prior_bundle,
        mel_judge=mel_judge,
        lt_store=lt_store,
        paths=paths,
        device=dev,
        schedule=sched,
        b2t_store=b2t_store,
        anchor=anchor,
        d_model=d_mod,
        n_layers=n_lay,
        n_heads=n_hd,
        force_retrain=bool(args.force_retrain),
        on_stage_complete=_trigger_sync,
    )

    s3a_tel = train_tel.get("stage3a_s2_joint", {})
    eval_prior_bundle = dataclasses.replace(
        prior_bundle,
        default_female_spk_idx=int(
            s3a_tel.get("golden_female_spk_idx", prior_bundle.default_female_spk_idx)
        ),
        default_male_spk_idx=int(
            s3a_tel.get("golden_male_spk_idx", prior_bundle.default_male_spk_idx)
        ),
    )

    eval_res = evaluate_v5_complete(
        fe=fe,
        dense_mf=dense_mf,
        b2v_store=b2v_store,
        pool=pool,
        prior_bundle=eval_prior_bundle,
        beam_dec=beam_dec,
        paths=paths,
        device=dev,
        prosody_predictor=pros_pred,
        max_eval_utts=8 if args.smoke else int(args.eval_utts),
        calib_steps=sched.calib_steps_day195,
        enable_whisper=not bool(args.disable_whisper_eval),
        b2t_store=b2t_store,
    )

    ctrl_dir = b2v_root / "t15_control_experiment"
    ctrl_blocks = inspect_control_experiment_blocks(ctrl_dir) if ctrl_dir.exists() else {}
    report: dict[str, Any] = {
        "version": "neuroflow_v5_plan_a",
        "anchor": anchor,
        "device": str(dev),
        "smoke_mode": bool(args.smoke),
        "libritts_corpus": args.libritts_raw_subdir,
        "prior_num_speakers": prior_bundle.num_speakers,
        "training_telemetry": train_tel,
        "evaluation": eval_res,
        "control_experiment_blocks": ctrl_blocks,
        "total_wall_sec": round(time.perf_counter() - t_start, 2),
    }
    report_path = paths.outputs_dir / f"neuroflow_v5_plan_a_{anchor}_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _trigger_sync(f"v5_final_report_{anchor}")
    print(f"\n[DONE] Saved NeuroFlow-Voice v5 report -> {report_path}", flush=True)
    print(json.dumps(report["evaluation"], indent=2), flush=True)


if __name__ == "__main__":
    main()
