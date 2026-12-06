#!/usr/bin/env python3
"""CLI entrypoint for `NeuroFlow-Voice v6` (`Expressive + Self-Healing + Always-On`)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from neuroflow.config import StoragePaths
from neuroflow.v6_expressive_selfheal import V6Schedule, run_v6_complete_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run NeuroFlow-Voice v6 (Expressive Paralinguistics + Zero-Prompt Self-Heal)."
    )
    parser.add_argument(
        "--b2v25-root",
        type=Path,
        default=Path(os.environ.get("B2V25_DATA_ROOT", "data/raw/t15_brain_to_voice_2025")),
        help="Root directory containing `t15_neural_data/` and optional `t15_control_experiment/`.",
    )
    parser.add_argument("--keras-python-bin", type=Path, default=None)
    parser.add_argument("--lpcnet-demo-bin", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--sync-hook-cmd", type=str, default=None)
    args = parser.parse_args()

    sched = (
        V6Schedule(
            volitional_steps=80,
            rnnt_steps=100,
            rescorer_steps=80,
            batch_size=8,
            grad_accum=1,
            eval_utts=6,
            always_on_utts=6,
        )
        if args.smoke
        else V6Schedule()
    )
    run_v6_complete_pipeline(
        b2v25_root=args.b2v25_root,
        paths=StoragePaths.resolve(),
        schedule=sched,
        keras_python_bin=args.keras_python_bin,
        lpcnet_demo_bin=args.lpcnet_demo_bin,
        force_retrain=bool(args.force_retrain),
        sync_hook_cmd=args.sync_hook_cmd,
    )


if __name__ == "__main__":
    main()
