#!/usr/bin/env python3
"""CLI entrypoint for `NeuroFlow-Voice v7` (`Inner Speech × Mental Password Firewall × LIS`)."""

from __future__ import annotations

import argparse
from pathlib import Path

from neuroflow.config import StoragePaths
from neuroflow.v7_inner_privacy import V7Schedule, run_v7_complete_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run NeuroFlow-Voice v7 (Inner Speech + Mental Password + LIS Scaling)."
    )
    parser.add_argument("--v7-raw-root", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--sync-hook-cmd", type=str, default=None)
    args = parser.parse_args()

    sched = (
        V7Schedule(
            t15_inner_adapt_steps=80,
            t15_scratch_steps=80,
            password_decoder_steps=100,
            batch_size=8,
            n_permutations=100,
            eval_voice_utts=4,
        )
        if args.smoke
        else V7Schedule()
    )
    run_v7_complete_pipeline(
        v7_raw_root=args.v7_raw_root,
        paths=StoragePaths.resolve(),
        schedule=sched,
        force_retrain=bool(args.force_retrain),
        sync_hook_cmd=args.sync_hook_cmd,
    )


if __name__ == "__main__":
    main()
