#!/usr/bin/env python3
"""Milestone F4 (Phase 1): Pretrain & Verify Multi-Speaker `1-Step MeanFlow` Audio-Prior.

Builds the zero-leakage `LibriTTS-R -> 45D SAPPI` cache, pretrains Space A (`Vocos Mel`) and
Space B (`Kyutai Mimi 64D`) `L1 / OT-CFM / 1-Step MeanFlow` heads on Apple Silicon MPS, and
verifies unseen real-speech intelligibility (`Wav2Vec2 WER`), spectral crispness (`MCD / HF`),
and `< 5 ms` CPU single-frame streaming compute.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse

import torch

from neuroflow.acoustic_prior import (
    build_or_load_libritts_sappi_store,
    train_and_evaluate_audio_prior,
)
from neuroflow.config import StoragePaths


def _pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 Multi-Speaker Audio-Prior MeanFlow.")
    parser.add_argument("--mimi-hours-cap", type=float, default=5.0)
    parser.add_argument("--l1-steps-a", type=int, default=2500)
    parser.add_argument("--cfm-steps-a", type=int, default=6000)
    parser.add_argument("--mf-steps-a", type=int, default=3000)
    parser.add_argument("--l1-steps-b", type=int, default=2000)
    parser.add_argument("--cfm-steps-b", type=int, default=4500)
    parser.add_argument("--mf-steps-b", type=int, default=2200)
    parser.add_argument("--eval-utts", type=int, default=40)
    parser.add_argument("--force-rebuild-data", action="store_true")
    parser.add_argument("--force-retrain", action="store_true")
    args = parser.parse_args()

    dev = _pick_device()
    paths = StoragePaths.resolve().ensure_dirs()
    store = build_or_load_libritts_sappi_store(
        paths=paths,
        mimi_hours_cap=args.mimi_hours_cap,
        mimi_proj_dim=64,
        align_device=dev,
        force_rebuild=args.force_rebuild_data,
    )
    bundle = train_and_evaluate_audio_prior(
        store=store,
        paths=paths,
        train_device=dev,
        l1_steps_a=args.l1_steps_a,
        cfm_steps_a=args.cfm_steps_a,
        mf_steps_a=args.mf_steps_a,
        l1_steps_b=args.l1_steps_b,
        cfm_steps_b=args.cfm_steps_b,
        mf_steps_b=args.mf_steps_b,
        eval_utt_count=args.eval_utts,
        force_retrain=args.force_retrain,
    )
    mf_a = bundle.eval_summary["modes"]["spaceA_meanflow1"]
    print(
        f"\n[Phase 1 Gate Summary] Space A 1-Step MeanFlow: "
        f"WER={mf_a['wav2vec2_wer']:.2%} | MCD_oracle={mf_a['mcd_vs_oracle_db']:.2f} dB | "
        f"CPU_step={mf_a['cpu_step_total_p50_ms']:.2f} ms",
        flush=True,
    )


if __name__ == "__main__":
    main()
