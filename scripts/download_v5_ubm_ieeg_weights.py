#!/usr/bin/env python3
"""Download open-source `NeuroFlow-Voice v5 × Universal Brain Clinical iEEG` student checkpoints.

Downloads pure-MIT `CausalDistilledIEEGStudent` PyTorch (`.pt`) and single-core CPU ONNX (`.onnx`)
checkpoints from `TYTYZhu/NeuroFlow-Voice-v5-Clinical-iEEG` directly into `StoragePaths.resolve()`
(respecting `NEUROFLOW_STORAGE_ROOT` and `HF_ENDPOINT`). Zero Meta `CC BY-NC 4.0` teacher weights or
`universal-brain` packages are bundled or required at inference time.

Examples:
    # Download all 4 clinical ECoG causal distilled student `.pt` + `.onnx` checkpoints (~280 MB)
    .venv/bin/python scripts/download_v5_ubm_ieeg_weights.py --suite all --include-onnx

    # Download only Angrick 2025 ALS 128-ch chronic ECoG 50-word checkpoint + JSON reports
    .venv/bin/python scripts/download_v5_ubm_ieeg_weights.py \\
        --suite angrick_50words --include-reports
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

from neuroflow.config import StoragePaths

DEFAULT_CLINICAL_HF_REPO_ID = "TYTYZhu/NeuroFlow-Voice-v5-Clinical-iEEG"

CLINICAL_SUITES: tuple[str, ...] = (
    "angrick_50words",
    "angrick_NGSLSWordReading",
    "bouchard_EC2",
    "bouchard_GP31",
)

CLINICAL_REPORTS: tuple[str, ...] = (
    "reports/v5_ubm_clinical_ieeg_master_report.json",
    "reports/phase1_report.json",
    "reports/phase2_report.json",
    "reports/phase1_tuned_distill_weights.json",
    "reports/dutch10_cross_subject_v5_report.json",
)


def resolve_clinical_ieeg_files(
    suite: str = "all",
    *,
    include_onnx: bool = True,
    include_reports: bool = False,
) -> list[str]:
    """Return exact Hugging Face Hub paths for the requested clinical iEEG suite preset."""
    if suite == "all":
        selected = list(CLINICAL_SUITES)
    elif suite in CLINICAL_SUITES:
        selected = [suite]
    else:
        raise ValueError(f"Unsupported clinical iEEG suite preset: {suite!r}")

    files = [f"checkpoints/{s}/best_causal_distilled_student.pt" for s in selected]
    if include_onnx:
        files.extend(f"onnx/{s}/causal_distilled_student.onnx" for s in selected)
    if include_reports:
        files.extend(CLINICAL_REPORTS)
    return files


def download_clinical_ieeg_weights(
    repo_id: str = DEFAULT_CLINICAL_HF_REPO_ID,
    suite: str = "all",
    revision: str = "main",
    include_onnx: bool = True,
    include_reports: bool = False,
    force: bool = False,
) -> list[Path]:
    """Download selected clinical iEEG causal distilled student artifacts into `StoragePaths`."""
    paths = StoragePaths.resolve().ensure_dirs()
    hf_cache = paths.models_dir / "hf_cache"
    hf_cache.mkdir(parents=True, exist_ok=True)
    target_files = resolve_clinical_ieeg_files(
        suite=suite, include_onnx=include_onnx, include_reports=include_reports
    )

    downloaded: list[Path] = []
    for rel_path in target_files:
        parts = Path(rel_path).parts
        if parts[0] == "checkpoints":
            dst = paths.checkpoints_dir / "v5_ubm_ieeg" / Path(*parts[1:])
        elif parts[0] == "onnx":
            dst = paths.models_dir / "onnx_v5_ubm_ieeg" / Path(*parts[1:])
        elif parts[0] == "reports":
            name = parts[-1]
            dst = (
                paths.outputs_dir / "v5_ubm_ieeg" / "dutch10_cross_subject_v5" / name
                if name == "dutch10_cross_subject_v5_report.json"
                else paths.outputs_dir / "v5_ubm_ieeg" / name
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
        description=(
            "Download open-source NeuroFlow-Voice v5 x Universal Brain Clinical iEEG "
            "distilled causal student checkpoints from Hugging Face Hub."
        )
    )
    parser.add_argument("--repo-id", type=str, default=DEFAULT_CLINICAL_HF_REPO_ID)
    parser.add_argument(
        "--suite",
        choices=("all", *CLINICAL_SUITES),
        default="all",
        help="Clinical iEEG benchmark suite to download.",
    )
    parser.add_argument("--revision", type=str, default="main")
    parser.add_argument(
        "--no-onnx",
        action="store_true",
        help="Skip downloading single-core CPU ONNX Runtime graphs.",
    )
    parser.add_argument(
        "--include-reports",
        action="store_true",
        help="Also download reference JSON evaluation reports into outputs/v5_ubm_ieeg/.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-copy artifacts even if target files already exist.",
    )
    args = parser.parse_args()
    out = download_clinical_ieeg_weights(
        repo_id=args.repo_id,
        suite=args.suite,
        revision=args.revision,
        include_onnx=not bool(args.no_onnx),
        include_reports=bool(args.include_reports),
        force=bool(args.force),
    )
    print(
        f"[DONE] {len(out)} clinical iEEG artifacts ready under "
        f"{StoragePaths.resolve().storage_root}."
    )


if __name__ == "__main__":
    main()
