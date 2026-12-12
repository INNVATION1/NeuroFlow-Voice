#!/usr/bin/env python3
"""CLI Runner for `NeuroFlow-Voice v5 × Meta Universal Brain` Clinical `iEEG` Pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from neuroflow.config import StoragePaths
from neuroflow.ubm_ieeg.pipeline_runner import run_phase1_and_phase2_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run NeuroFlow-Voice v5 + Universal Brain Phase 1 & Phase 2 iEEG benchmarks."
    )
    parser.add_argument(
        "--phase",
        choices=("phase1", "phase2", "all"),
        default="all",
        help="Run Phase 1 (Angrick2025 + Dutch10 + Val Tuning), Phase 2 (Bouchard 256ch), or both.",
    )
    parser.add_argument(
        "--ubm-python",
        type=Path,
        default=Path(sys.executable),
        help="Path to isolated `.venv_ubm/bin/python` with `universal-brain` installed.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Fast smoke verification subset.",
    )
    args = parser.parse_args()

    paths = StoragePaths.resolve().ensure_dirs()
    worker = Path(__file__).resolve().parent / "ubm_teacher_worker.py"
    run_phase1_and_phase2_pipeline(
        paths=paths,
        ubm_python=args.ubm_python,
        worker_script=worker,
        phase=args.phase,
        smoke=args.smoke,
    )


if __name__ == "__main__":
    main()
