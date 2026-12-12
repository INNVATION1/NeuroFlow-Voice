#!/usr/bin/env python3
"""CLI Entrypoint for `NeuroFlow-Voice v5.1 x Universal Brain` Controlled Ablation Sprint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from neuroflow.config import StoragePaths
from neuroflow.ubm_ieeg.v51_ablation_runner import run_v51_sprint_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run NeuroFlow-Voice v5.1 x Meta Universal Brain controlled cumulative ablation "
            "(M1), 15-brain multi-cohort & spatial pitch scaling law (M2), and INT8 Q8 audit (M3)."
        )
    )
    parser.add_argument(
        "--stage",
        choices=("all", "m1", "m2_multicohort", "m2_spatial", "m3_q8"),
        default="all",
        help="Ablation / audit stage to execute.",
    )
    parser.add_argument(
        "--ubm-python",
        type=Path,
        default=Path(sys.executable),
        help="Path to isolated `.venv_ubm/bin/python` (uses `--mock-ubm` when `--smoke` is set).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Fast deterministic CPU verification (< 60 s) under `outputs/v51_ubm_sprint/smoke/`.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore existing per-experiment JSON checkpoints and re-run from scratch.",
    )
    args = parser.parse_args()

    paths = StoragePaths.resolve().ensure_dirs()
    worker = Path(__file__).resolve().parent / "ubm_teacher_worker.py"
    run_v51_sprint_pipeline(
        paths=paths,
        ubm_python=args.ubm_python,
        worker_script=worker,
        stage=args.stage,
        smoke=args.smoke,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
