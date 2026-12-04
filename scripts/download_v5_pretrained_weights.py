#!/usr/bin/env python3
"""Download open-source `NeuroFlow-Voice v5` (`Plan A`) checkpoints from Hugging Face Hub.

Downloads selected pretrained checkpoints directly into `StoragePaths.resolve().checkpoints_dir`
(respecting `NEUROFLOW_STORAGE_ROOT` and `HF_ENDPOINT`) so users can run evaluation, streaming
CPU ONNX export, or rapid session calibration without retraining from scratch.

Examples:
    # Download subject-agnostic 160-speaker 100h studio voice foundation only (~485 MB)
    .venv/bin/python scripts/download_v5_pretrained_weights.py --anchor prior_only

    # Download studio voice prior + Anchor I (`prospective_day195`, <= 2024.02.15) (~1.01 GB)
    .venv/bin/python scripts/download_v5_pretrained_weights.py --anchor prospective_day195

    # Download studio voice prior + both Anchor I & Anchor II checkpoints (~1.56 GB)
    .venv/bin/python scripts/download_v5_pretrained_weights.py --anchor both
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

from neuroflow.config import StoragePaths

DEFAULT_HF_REPO_ID = "TYTYZhu/NeuroFlow-Voice-v5"

PRIOR_FILES: tuple[str, ...] = (
    "checkpoints/v5_audio_prior_100h/v5_audio_prior_100h_bundle.pt",
    "checkpoints/v5_audio_prior_100h/mel_phoneme_judge.pt",
    "checkpoints/v5_audio_prior_100h/v5_prosody_predictor_100h.pt",
    "checkpoints/v5_b2voice25/v5_stage3a_s2_joint_bridge.pt",
)

ANCHOR_FILES: dict[str, tuple[str, ...]] = {
    "prospective_day195": (
        "checkpoints/v5_b2voice25/v5_trimodal_frontend_prospective_day195.pt",
        "checkpoints/v5_b2voice25/v5_causal_word_lm_prospective_day195.pt",
        "checkpoints/v5_b2voice25/v5_stage3b_s1_bridge_prospective_day195.pt",
    ),
    "prospective_2025_drift": (
        "checkpoints/v5_b2voice25/v5_trimodal_frontend_prospective_2025_drift.pt",
        "checkpoints/v5_b2voice25/v5_causal_word_lm_prospective_2025_drift.pt",
        "checkpoints/v5_b2voice25/v5_stage3b_s1_bridge_prospective_2025_drift.pt",
    ),
}

REPORT_FILES: tuple[str, ...] = (
    "reports/v5_prior_100h_report.json",
    "reports/neuroflow_v5_plan_a_prospective_day195_report.json",
    "reports/neuroflow_v5_plan_a_prospective_2025_drift_report.json",
)


def resolve_files_for_anchor(anchor: str, include_reports: bool = False) -> list[str]:
    """Return the exact Hugging Face Hub paths required for the requested anchor preset."""
    files = list(PRIOR_FILES)
    if anchor in ANCHOR_FILES:
        files.extend(ANCHOR_FILES[anchor])
    elif anchor == "both":
        files.extend(ANCHOR_FILES["prospective_day195"])
        files.extend(ANCHOR_FILES["prospective_2025_drift"])
    elif anchor != "prior_only":
        raise ValueError(f"Unsupported anchor preset: {anchor!r}")
    if include_reports:
        files.extend(REPORT_FILES)
    return files


def download_v5_weights(
    repo_id: str = DEFAULT_HF_REPO_ID,
    anchor: str = "prospective_day195",
    revision: str = "main",
    include_reports: bool = False,
    force: bool = False,
) -> list[Path]:
    """Download selected `v5` checkpoints from Hugging Face Hub into `StoragePaths`."""
    paths = StoragePaths.resolve().ensure_dirs()
    hf_cache = paths.models_dir / "hf_cache"
    hf_cache.mkdir(parents=True, exist_ok=True)
    target_files = resolve_files_for_anchor(anchor=anchor, include_reports=include_reports)

    downloaded: list[Path] = []
    for rel_path in target_files:
        if rel_path.startswith("checkpoints/"):
            dst = paths.models_dir / rel_path
        elif rel_path.startswith("reports/"):
            name = Path(rel_path).name
            dst = (
                paths.outputs_dir / "v5_plan_a" / name
                if name == "v5_prior_100h_report.json"
                else paths.outputs_dir / name
            )
        else:
            dst = paths.models_dir / rel_path

        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and dst.stat().st_size > 0 and not force:
            print(f"[SKIP] Already present: {dst} ({dst.stat().st_size / 1e6:.2f} MB)", flush=True)
            downloaded.append(dst)
            continue

        print(f"[HF DOWNLOAD] {repo_id}/{rel_path} -> {dst}", flush=True)
        cached_path = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=rel_path,
                repo_type="model",
                revision=revision,
                cache_dir=str(hf_cache),
            )
        )
        shutil.copy2(cached_path, dst)
        print(f"[OK] Saved {dst} ({dst.stat().st_size / 1e6:.2f} MB)", flush=True)
        downloaded.append(dst)
    return downloaded


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download open-source NeuroFlow-Voice v5 checkpoints from Hugging Face Hub."
    )
    parser.add_argument("--repo-id", type=str, default=DEFAULT_HF_REPO_ID)
    parser.add_argument(
        "--anchor",
        choices=("prior_only", "prospective_day195", "prospective_2025_drift", "both"),
        default="prospective_day195",
        help="Checkpoint bundle preset to download.",
    )
    parser.add_argument("--revision", type=str, default="main")
    parser.add_argument(
        "--include-reports",
        action="store_true",
        help="Also download reference JSON evaluation reports into outputs/.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-copy checkpoints even if target files already exist.",
    )
    args = parser.parse_args()
    out = download_v5_weights(
        repo_id=args.repo_id,
        anchor=args.anchor,
        revision=args.revision,
        include_reports=bool(args.include_reports),
        force=bool(args.force),
    )
    print(f"[DONE] {len(out)} v5 artifacts ready under {StoragePaths.resolve().storage_root}.")


if __name__ == "__main__":
    main()
