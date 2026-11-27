#!/usr/bin/env python3
"""Milestones F5 & F6: 45-Session Longitudinal Pretraining, 5-Min Calibration & S1/S2 Bridge.

Loads the frozen Phase 1 `LibriTTS-R` Multi-Speaker `1-Step MeanFlow` prior, builds/loads the
45-session `Brain-to-Text '25` (`T15`) `float16` longitudinal cache (`40 core + 5 unseen future
chronic-drift sessions`), executes:
  1. 40-Session Longitudinal `Masked Neural Span SSL` + Supervised `SAPPI` Scaling Law;
  2. `1 / 2.5 / 5-minute` (`10 / 25 / 50` trials) Few-Shot Rapid Calibration on 5 unseen months;
  3. End-to-End `Mode S1 (< 36 ms)` & `Mode S2 (~160 ms)` Real-Human-Voice Synthesis + `pylsl`.
Writes `outputs/neuroflow_v2_option_a_report.json`.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import json
from typing import Any

import torch

from neuroflow.acoustic_prior import load_pretrained_audio_prior
from neuroflow.config import StoragePaths
from neuroflow.longitudinal import (
    build_or_load_longitudinal_b2t_store,
    evaluate_dual_clock_voice_bridge,
    run_chronic_drift_calibration_benchmark,
    train_longitudinal_frontend_scaling,
)
from neuroflow.sappi import StreamingLexiconSnapper


def _pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Phase 2 45-session pretraining, 5-min calibration & S1/S2 voice bridge."
    )
    parser.add_argument("--ssl-steps", type=int, default=1500)
    parser.add_argument("--sup-steps", type=int, default=3200)
    parser.add_argument("--eval-trials", type=int, default=48)
    parser.add_argument("--skip-no-ssl-ablation", action="store_true")
    parser.add_argument("--only-frontend-pretrain", action="store_true")
    parser.add_argument("--force-rebuild-cache", action="store_true")
    parser.add_argument("--force-retrain", action="store_true")
    args = parser.parse_args()

    dev = _pick_device()
    paths = StoragePaths.resolve().ensure_dirs()

    store = build_or_load_longitudinal_b2t_store(
        paths=paths,
        num_future_drift_sessions=5,
        align_device=dev,
        force_rebuild=args.force_rebuild_cache,
    )

    fe_res = train_longitudinal_frontend_scaling(
        store=store,
        paths=paths,
        train_device=dev,
        ssl_pretrain_steps=args.ssl_steps,
        sup_steps=args.sup_steps,
        run_no_ssl_ablation=not args.skip_no_ssl_ablation,
        force_retrain=args.force_retrain,
    )
    if args.only_frontend_pretrain:
        print(
            f"[Phase 2 Pretrain Ready] 40-Session Frontend cached: "
            f"{fe_res.scaling_metrics['v2_40_session_with_longitudinal_ssl']}",
            flush=True,
        )
        return

    prior = load_pretrained_audio_prior(paths=paths, device="cpu")

    # Fit zero-leakage streaming CMUdict + bigram lexicon STRICTLY on `core_train` sentences
    train_sents = [t.sentence_text for t in store.core_train if t.sentence_text]
    lexicon = StreamingLexiconSnapper.fit_from_train_sentences(train_sents, lm_weight=0.55)

    drift_res = run_chronic_drift_calibration_benchmark(
        store=store,
        pretrained_frontend=fe_res.frontend_ssl,
        prior=prior,
        lexicon=lexicon,
        paths=paths,
        train_device=dev,
        shot_counts=(10, 25, 50),
    )

    bridge_res = evaluate_dual_clock_voice_bridge(
        store=store,
        frontend=fe_res.frontend_ssl,
        prior=prior,
        lexicon=lexicon,
        paths=paths,
        eval_device=dev,
        eval_trial_count=args.eval_trials,
    )

    full_v2_report: dict[str, Any] = {
        "architecture": "NeuroFlow-Voice_v2_OptionA_Decoupled_SAPPI_MeanFlow",
        "phase3_forward_compatible": True,
        "phase1_audio_prior_libritts_r": prior.eval_summary,
        "phase2_longitudinal_frontend_scaling": fe_res.scaling_metrics,
        "phase2_chronic_drift_rapid_calibration": drift_res,
        "milestone_f6_dual_clock_end_to_end_bridge": bridge_res,
    }
    report_path = paths.outputs_dir / "neuroflow_v2_option_a_report.json"
    report_path.write_text(json.dumps(full_v2_report, indent=2), encoding="utf-8")
    print(f"\n[NeuroFlow v2 Option A COMPLETE] Saved full report -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
