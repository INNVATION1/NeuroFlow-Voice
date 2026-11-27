#!/usr/bin/env python3
"""Route 2 (`Phase 3` · Cross-Subject & Cross-Modality 3D `PerceiverCoordReadIn` Foundation).

Executes:
  1. Ensures all 10 `SingleWordProductionDutch-iBIDS` human `sEEG` subjects (`sub-01..sub-10`)
     are downloaded with real 3D stereotactic coordinates (`*_space-ACPC_electrodes.tsv`);
  2. Builds the zero-leakage 11-subject (`10 sEEG + T15 Utah`) Phase-1-aligned 3D store;
  3. Pretrains `CausalMultimodalFrontend(read_in=PerceiverCoordReadIn(...))` jointly on 8 held-in
     `sEEG` subjects + `T15` (`Masked Neural Span SSL` + joint `SAPPI/Prosody/CTC`);
  4. Benchmarks **0-Shot (`0` words)** and **`10 / 30 / 70`-Word Few-Shot Rapid Calibration** on
     **2 Completely Unseen Human Subjects (`sub-03` Male & `sub-08` Female)** + cross-modal `T15`
     through the **100% frozen Phase 1 `1-Step MeanFlow` voice prior**!
Writes `outputs/phase3_cross_subject_report.json` and `outputs/neuroflow_v3_complete_report.json`.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import gc
import json
from typing import Any

import torch

from neuroflow.acoustic_prior import (
    build_or_load_libritts_sappi_store,
    load_pretrained_audio_prior,
)
from neuroflow.config import StoragePaths
from neuroflow.cross_subject import (
    benchmark_unseen_subjects_and_cross_modal,
    build_or_load_phase3_cross_subject_store,
    train_or_load_phase3_foundation_model,
)
from neuroflow.longitudinal import build_or_load_longitudinal_b2t_store
from neuroflow.sappi import (
    train_or_load_beam_lm_decoder,
    train_or_load_prosody_predictor,
)


def _pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Phase 3 10-Subject sEEG + T15 3D Perceiver Foundation Model."
    )
    parser.add_argument("--ssl-steps", type=int, default=600)
    parser.add_argument("--sup-steps", type=int, default=2600)
    parser.add_argument("--force-rebuild-store", action="store_true")
    parser.add_argument("--force-retrain", action="store_true")
    args = parser.parse_args()

    dev = _pick_device()
    paths = StoragePaths.resolve().ensure_dirs()

    libritts_store = build_or_load_libritts_sappi_store(paths=paths)
    prior = load_pretrained_audio_prior(paths=paths, device="cpu")
    b2t_store = build_or_load_longitudinal_b2t_store(
        paths=paths, num_future_drift_sessions=5, align_device=dev
    )

    cs_store = build_or_load_phase3_cross_subject_store(
        libritts_store=libritts_store,
        prior=prior,
        paths=paths,
        device=dev,
        force_rebuild=args.force_rebuild_store,
    )
    prosody_predictor = train_or_load_prosody_predictor(
        store=libritts_store, paths=paths, device=dev
    )
    del libritts_store
    gc.collect()
    if dev == "mps":
        torch.mps.empty_cache()

    foundation = train_or_load_phase3_foundation_model(
        cs_store=cs_store,
        b2t_store=b2t_store,
        paths=paths,
        train_device=dev,
        ssl_steps=args.ssl_steps,
        sup_steps=args.sup_steps,
        force_retrain=args.force_retrain,
    )

    train_sents = [t.sentence_text for t in b2t_store.core_train if t.sentence_text]
    beam_decoder = train_or_load_beam_lm_decoder(
        train_sentences=train_sents, paths=paths, device=dev
    )

    p3_res = benchmark_unseen_subjects_and_cross_modal(
        cs_store=cs_store,
        b2t_store=b2t_store,
        foundation=foundation,
        prior=prior,
        prosody_predictor=prosody_predictor,
        beam_decoder=beam_decoder,
        paths=paths,
        train_device=dev,
    )

    p3_path = paths.outputs_dir / "phase3_cross_subject_report.json"
    p3_path.write_text(json.dumps(p3_res, indent=2), encoding="utf-8")

    # Merge Phase 1 + Phase 2 + Route 1 + Phase 3 into unified v3 flagship report
    r1_path = paths.outputs_dir / "route1_high_intelligibility_report.json"
    v2_path = paths.outputs_dir / "neuroflow_v2_option_a_report.json"
    unified: dict[str, Any] = {
        "architecture": "NeuroFlow-Voice_v3_Complete_ThreePhase_Foundation_System",
        "phase1_audio_prior_libritts_r": prior.eval_summary,
        "phase2_longitudinal_40plus5_reference": (
            json.loads(v2_path.read_text(encoding="utf-8")) if v2_path.exists() else {}
        ),
        "route1_v2_5_high_intelligibility_and_nonlinear_calibration": (
            json.loads(r1_path.read_text(encoding="utf-8")) if r1_path.exists() else {}
        ),
        "route2_phase3_cross_subject_3d_perceiver_foundation": p3_res,
    }
    u_path = paths.outputs_dir / "neuroflow_v3_complete_report.json"
    u_path.write_text(json.dumps(unified, indent=2), encoding="utf-8")
    print(f"\n[Phase 3 COMPLETE] Saved unified v3 report -> {u_path}", flush=True)


if __name__ == "__main__":
    main()
