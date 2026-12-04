#!/usr/bin/env python3
"""NeuroFlow-Voice v4 Runner: `T15 Brain-to-Voice 2025` (`10 ms`) + `Brain2Voice 2.0` + `MeanFlow`.

Executes Milestones F8 -> F11 end-to-end:
  1. Builds/loads the zero-leakage `100 Hz` (`10 ms`) `B2V25TriModalStore` (`open_memmap` shards);
  2. Loads Phase 1 `LibriTTS-R` 40-speaker `1-Step MeanFlow` prior (`audio_prior_bundle.pt`) and
     optional `40-Session` `Brain-to-Text '25` longitudinal warmup store;
  3. Trains 8-layer `TriModalB2VFrontend` + `PriorAnchoredDenseMeanFlow` (CUDA `bf16` / MPS / CPU);
  4. Exports stateful single-step `ONNX` models, evaluates `Mode S1-Dense` (`< 35 ms`) &
     `Mode S2-v4` (`~145 ms`), benchmarks held-out day `t15_day195` rapid calibration, and
     compares head-to-head against official *Nature 2025* `.h5` checkpoints if present.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import json
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any

import torch

from neuroflow.acoustic_prior import (
    build_or_load_libritts_sappi_store,
    load_pretrained_audio_prior,
)
from neuroflow.config import StoragePaths
from neuroflow.longitudinal import build_or_load_longitudinal_b2t_store
from neuroflow.sappi import CausalSAPPIProsodyPredictor, train_or_load_prosody_predictor
from neuroflow.v4_b2v import (
    V4TrainSchedule,
    build_or_load_b2v25_trimodal_store,
    evaluate_official_keras_h5_baseline,
    evaluate_v4_dual_modes_and_calibration,
    inspect_control_experiment_blocks,
    resolve_b2v25_neural_dir,
    resolve_b2v25_raw_root,
    train_or_load_v4_models,
)


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run NeuroFlow-Voice v4 (Brain2Voice 2.0 + Prior-Anchored Dense MeanFlow)."
    )
    parser.add_argument("--b2v25-root", type=Path, default=None)
    parser.add_argument("--max-sessions", type=int, default=None)
    parser.add_argument("--use-b2t25-warmup", action="store_true")
    parser.add_argument(
        "--smoke", action="store_true", help="Fast 2-minute smoke verification run."
    )
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--stage1-steps", type=int, default=None)
    parser.add_argument("--cfm-steps", type=int, default=None)
    parser.add_argument("--mf-steps", type=int, default=None)
    parser.add_argument("--eval-utts", type=int, default=36)
    parser.add_argument(
        "--sync-hook-cmd",
        type=str,
        default=None,
        help="Optional command run immediately after preprocessing and each checkpoint save.",
    )
    args = parser.parse_args()

    active_sync_proc: list[subprocess.Popen[bytes]] = []

    def _trigger_sync(stage_label: str) -> None:
        if not args.sync_hook_cmd:
            return
        if active_sync_proc:
            prev = active_sync_proc.pop()
            prev.wait()
        print(f"[SYNC HOOK] Background-uploading artifacts after `{stage_label}`...", flush=True)
        active_sync_proc.append(subprocess.Popen(shlex.split(args.sync_hook_cmd)))

    t_start = time.perf_counter()
    dev = _select_device()
    paths = StoragePaths.resolve().ensure_dirs()
    b2v_root = (
        args.b2v25_root.resolve() if args.b2v25_root is not None else resolve_b2v25_raw_root(paths)
    )

    print(f"[v4] Device={dev} | Storage={paths.storage_root} | B2V25={b2v_root}", flush=True)

    prior_bundle = load_pretrained_audio_prior(paths=paths, device="cpu")
    max_sess = args.max_sessions if args.max_sessions is not None else (3 if args.smoke else None)
    store = build_or_load_b2v25_trimodal_store(
        paths=paths,
        b2v_raw_root=b2v_root,
        prior_bundle=prior_bundle,
        max_sessions=max_sess,
        device=dev,
    )
    print(
        f"[v4] B2V25 Tri-Modal Store ready: train={len(store.train_trials)}, "
        f"val={len(store.val_trials)}, test={len(store.test_trials)}, "
        f"heldout={len(store.heldout_session_trials)} across {len(store.session_names)} sessions.",
        flush=True,
    )
    _trigger_sync("b2v25_preprocessed_store")

    b2t_store = None
    if args.use_b2t25_warmup and (paths.raw_dir / "b2t25").exists():
        try:
            b2t_store = build_or_load_longitudinal_b2t_store(paths=paths, align_device=dev)
            _trigger_sync("b2t25_longitudinal_store")
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] Skipping optional B2T25 warmup ({exc})", flush=True)

    if args.smoke:
        sched = V4TrainSchedule(
            stage0_ssl_steps=60,
            stage0_ctc_steps=100,
            stage1_trimodal_steps=args.stage1_steps or 200,
            stage2a_cfm_steps=args.cfm_steps or 120,
            stage2b_meanflow_steps=args.mf_steps or 100,
            batch_size=12,
            eval_every=100,
            calib_steps_day195=40,
        )
        d_mod, n_lay, n_hd = 256, 4, 4
    else:
        sched = V4TrainSchedule(
            stage1_trimodal_steps=args.stage1_steps or 12000,
            stage2a_cfm_steps=args.cfm_steps or 4500,
            stage2b_meanflow_steps=args.mf_steps or 3500,
        )
        d_mod, n_lay, n_hd = 512, 8, 8

    fe, dense_mf, train_tel = train_or_load_v4_models(
        store=store,
        prior_bundle=prior_bundle,
        paths=paths,
        device=dev,
        schedule=sched,
        b2t_warmup_store=b2t_store,
        d_model=d_mod,
        n_layers=n_lay,
        n_heads=n_hd,
        force_retrain=bool(args.force_retrain),
        on_stage_complete=_trigger_sync,
    )

    pros_pred: CausalSAPPIProsodyPredictor | None = None
    pros_ckpt = paths.checkpoints_dir / "audio_prior_libritts" / "sappi_prosody_predictor.pt"
    legacy_pros_ckpt = paths.checkpoints_dir / "route1_prosody_predictor" / "prosody_predictor.pt"
    if pros_ckpt.exists() or legacy_pros_ckpt.exists() or (paths.raw_dir / "libritts_r").exists():
        try:
            lt_store = build_or_load_libritts_sappi_store(paths=paths)
            pros_pred = train_or_load_prosody_predictor(lt_store, paths=paths, device=dev)
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] Prosody predictor fallback to canonical durations ({exc})", flush=True)

    eval_res = evaluate_v4_dual_modes_and_calibration(
        fe=fe,
        dense_mf=dense_mf,
        store=store,
        prior_bundle=prior_bundle,
        paths=paths,
        device=dev,
        prosody_predictor=pros_pred,
        max_eval_utts=8 if args.smoke else int(args.eval_utts),
        calib_steps=sched.calib_steps_day195,
    )

    neural_dir = resolve_b2v25_neural_dir(b2v_root)
    official_h5_eval: dict[str, Any] = {"available": False}
    for cand_sess in ("t15_day195", "t15_day193", store.session_names[-1]):
        cand_dir = neural_dir / cand_sess
        if cand_dir.exists():
            official_h5_eval = evaluate_official_keras_h5_baseline(cand_dir, cand_sess)
            if official_h5_eval.get("available"):
                break

    ctrl_blocks = inspect_control_experiment_blocks(b2v_root / "t15_control_experiment")

    report: dict[str, Any] = {
        "version": "neuroflow_v4_b2voice25_dense_meanflow",
        "device": str(dev),
        "smoke_mode": bool(args.smoke),
        "num_sessions": len(store.session_names),
        "split_counts": {
            "train": len(store.train_trials),
            "val": len(store.val_trials),
            "test": len(store.test_trials),
            "heldout_day195": len(store.heldout_session_trials),
        },
        "training_telemetry": train_tel,
        "evaluation": eval_res,
        "official_nature2025_h5_baseline": official_h5_eval,
        "control_experiment_blocks": ctrl_blocks,
        "total_wall_sec": round(time.perf_counter() - t_start, 2),
    }
    report_path = paths.outputs_dir / "neuroflow_v4_b2voice25_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if active_sync_proc:
        active_sync_proc.pop().wait()
    print(f"\n[DONE] Saved NeuroFlow-Voice v4 report -> {report_path}", flush=True)
    print(json.dumps(report["evaluation"], indent=2), flush=True)


if __name__ == "__main__":
    main()
