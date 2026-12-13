#!/usr/bin/env python3
"""Download open-source `NeuroFlow-Voice v5 / v5.1 × Universal Brain Clinical iEEG` checkpoints.

Downloads pure-MIT `CausalDistilledIEEGStudent` PyTorch (`.pt`), single-core CPU ONNX (`FP32` and
WASM-safe dynamic `INT8 Q8`), JSON evaluation reports, and optional `onnx_web/` browser bundles
from `TYTYZhu/NeuroFlow-Voice-v5-Clinical-iEEG` directly into `StoragePaths.resolve()` (respecting
`NEUROFLOW_STORAGE_ROOT` and `HF_ENDPOINT`). Zero Meta `CC BY-NC 4.0` teacher weights or
`universal-brain` packages are bundled or required at inference time.

Examples:
    # Download BOTH v1 and v5.1 checkpoints + FP32/Q8 ONNX + JSON audit reports (default: both)
    .venv/bin/python scripts/download_v5_ubm_ieeg_weights.py --suite all --include-reports

    # Download v5.1 artifacts ONLY + browser WASM `onnx_web/` bundle (`13.9 MB` Q8 + 3D MNI trials)
    .venv/bin/python scripts/download_v5_ubm_ieeg_weights.py \\
        --version v51 --suite all --include-reports --include-onnx-web

    # Download only Angrick 2025 ALS 128-ch chronic ECoG 50-word checkpoints + JSON reports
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

V51_EXTRA_SUITES: tuple[str, ...] = ("multicohort_12brain",)
SUITE_ALIASES: dict[str, str] = {
    "angrick_ngsls": "angrick_NGSLSWordReading",
}
VALID_VERSIONS: tuple[str, ...] = ("v1", "v51", "both")

CLINICAL_REPORTS: tuple[str, ...] = (
    "reports/v5_ubm_clinical_ieeg_master_report.json",
    "reports/phase1_report.json",
    "reports/phase2_report.json",
    "reports/phase1_tuned_distill_weights.json",
    "reports/dutch10_cross_subject_v5_report.json",
)

V51_SUITE_CHECKPOINTS: dict[str, tuple[str, ...]] = {
    "angrick_50words": ("v51/checkpoints/angrick_50words_winning_student.pt",),
    "angrick_NGSLSWordReading": ("v51/checkpoints/angrick_ngsls_winning_student.pt",),
    "bouchard_EC2": ("v51/checkpoints/bouchard_EC2_winning_student.pt",),
    "bouchard_GP31": ("v51/checkpoints/bouchard_GP31_winning_student.pt",),
    "multicohort_12brain": ("v51/checkpoints/best_multicohort_12brain_student.pt",),
}

V51_SUITE_ONNX: dict[str, tuple[str, ...]] = {
    "angrick_50words": (
        "v51/onnx/angrick_50words_student_fp32.onnx",
        "v51/onnx/angrick_50words_student_q8.onnx",
        "v51/onnx/angrick_50words_scratch_student_fp32.onnx",
        "v51/onnx/angrick_50words_scratch_student_q8.onnx",
    ),
    "angrick_NGSLSWordReading": (
        "v51/onnx/angrick_ngsls_student_fp32.onnx",
        "v51/onnx/angrick_ngsls_student_q8.onnx",
    ),
    "bouchard_EC2": (
        "v51/onnx/bouchard_EC2_student_fp32.onnx",
        "v51/onnx/bouchard_EC2_student_q8.onnx",
        "v51/onnx/bouchard_EC2_scratch_student_fp32.onnx",
        "v51/onnx/bouchard_EC2_scratch_student_q8.onnx",
    ),
    "bouchard_GP31": (
        "v51/onnx/bouchard_GP31_student_fp32.onnx",
        "v51/onnx/bouchard_GP31_student_q8.onnx",
    ),
    "multicohort_12brain": (),
}

V51_CLINICAL_REPORTS: tuple[str, ...] = (
    "v51/reports/v51_master_audit_report.json",
    "v51/reports/m1_ablation_report.json",
    "v51/reports/r1_diagnostic_m1_ablation_report.json",
    "v51/reports/m2_multicohort_report.json",
    "v51/reports/m2_spatial_scaling_report.json",
    "v51/reports/m3_q8_parity_report.json",
)

V51_ONNX_WEB_COMMON: tuple[str, ...] = ("onnx_web/v51_web_manifest.json",)

V51_ONNX_WEB_BY_SUITE: dict[str, tuple[str, ...]] = {
    "angrick_50words": (
        "onnx_web/angrick_50words_student_q8.onnx",
        "onnx_web/angrick_50words_scratch_q8.onnx",
        "onnx_web/coords/angrick_50words_student_coords_n4.f16.bin",
        *(f"onnx_web/trials/angrick_50words/als_t{i:02d}.f16.bin" for i in range(8)),
        *(f"onnx_web/trials/angrick_50words/als_t{i:02d}_scratch.f16.bin" for i in range(8)),
    ),
    "bouchard_EC2": (
        "onnx_web/bouchard_EC2_student_q8.onnx",
        "onnx_web/bouchard_EC2_scratch_q8.onnx",
        "onnx_web/coords/bouchard_EC2_student_coords_n4.f16.bin",
        *(f"onnx_web/trials/bouchard_EC2/ec2_t{i:02d}.f16.bin" for i in range(8)),
        *(f"onnx_web/trials/bouchard_EC2/ec2_t{i:02d}_scratch.f16.bin" for i in range(8)),
    ),
}


def resolve_clinical_ieeg_files(
    suite: str = "all",
    *,
    include_onnx: bool = True,
    include_reports: bool = False,
    version: str = "v1",
    include_onnx_web: bool = False,
) -> list[str]:
    """Return exact Hugging Face Hub paths for the requested clinical iEEG suite & version."""
    if version not in VALID_VERSIONS:
        raise ValueError(f"Unsupported clinical iEEG release version: {version!r}")

    norm_suite = SUITE_ALIASES.get(suite, suite)
    want_v1 = version in ("v1", "both")
    want_v51 = version in ("v51", "both")

    if norm_suite == "all":
        selected_v1 = list(CLINICAL_SUITES)
        selected_v51 = [*CLINICAL_SUITES, *V51_EXTRA_SUITES]
    elif norm_suite in CLINICAL_SUITES:
        selected_v1 = [norm_suite]
        selected_v51 = [norm_suite]
    elif norm_suite in V51_EXTRA_SUITES and want_v51:
        selected_v1 = []
        selected_v51 = [norm_suite]
    else:
        raise ValueError(f"Unsupported clinical iEEG suite preset: {suite!r}")

    files: list[str] = []
    if want_v1 and selected_v1:
        files.extend(f"checkpoints/{s}/best_causal_distilled_student.pt" for s in selected_v1)
        if include_onnx:
            files.extend(f"onnx/{s}/causal_distilled_student.onnx" for s in selected_v1)
        if include_reports:
            files.extend(CLINICAL_REPORTS)

    if want_v51 and selected_v51:
        for s in selected_v51:
            files.extend(V51_SUITE_CHECKPOINTS.get(s, ()))
        if include_onnx:
            for s in selected_v51:
                files.extend(V51_SUITE_ONNX.get(s, ()))
        if include_reports:
            files.extend(V51_CLINICAL_REPORTS)

    if include_onnx_web:
        web_suites = (
            list(V51_ONNX_WEB_BY_SUITE.keys())
            if norm_suite == "all"
            else [s for s in selected_v51 if s in V51_ONNX_WEB_BY_SUITE]
        )
        files.extend(V51_ONNX_WEB_COMMON)
        for s in web_suites:
            files.extend(V51_ONNX_WEB_BY_SUITE[s])

    return files


def resolve_local_artifact_path(paths: StoragePaths, rel_path: str) -> Path:
    """Map a Hugging Face Hub relative path to its canonical local `StoragePaths` location."""
    parts = Path(rel_path).parts
    if parts[:2] == ("v51", "checkpoints"):
        return paths.checkpoints_dir / "v51_ubm_sprint" / Path(*parts[2:])
    if parts[:2] == ("v51", "onnx"):
        return paths.models_dir / "onnx_v51_ubm_sprint" / Path(*parts[2:])
    if parts[:2] == ("v51", "reports"):
        return paths.outputs_dir / "v51_ubm_sprint" / Path(*parts[2:])
    if parts[0] == "onnx_web":
        return paths.outputs_dir / "v51_ubm_sprint" / "onnx_web" / Path(*parts[1:])
    if parts[0] == "checkpoints":
        return paths.checkpoints_dir / "v5_ubm_ieeg" / Path(*parts[1:])
    if parts[0] == "onnx":
        return paths.models_dir / "onnx_v5_ubm_ieeg" / Path(*parts[1:])
    if parts[0] == "reports":
        name = parts[-1]
        return (
            paths.outputs_dir / "v5_ubm_ieeg" / "dutch10_cross_subject_v5" / name
            if name == "dutch10_cross_subject_v5_report.json"
            else paths.outputs_dir / "v5_ubm_ieeg" / name
        )
    return paths.models_dir / rel_path


def download_clinical_ieeg_weights(
    repo_id: str = DEFAULT_CLINICAL_HF_REPO_ID,
    suite: str = "all",
    revision: str = "main",
    include_onnx: bool = True,
    include_reports: bool = False,
    force: bool = False,
    *,
    version: str = "both",
    include_onnx_web: bool = False,
    storage_root: Path | None = None,
) -> list[Path]:
    """Download selected clinical iEEG `v1`/`v5.1` causal student artifacts into `StoragePaths`."""
    paths = StoragePaths.resolve(storage_root=storage_root).ensure_dirs()
    hf_cache = paths.models_dir / "hf_cache"
    hf_cache.mkdir(parents=True, exist_ok=True)
    target_files = resolve_clinical_ieeg_files(
        suite=suite,
        include_onnx=include_onnx,
        include_reports=include_reports,
        version=version,
        include_onnx_web=include_onnx_web,
    )

    downloaded: list[Path] = []
    for rel_path in target_files:
        dst = resolve_local_artifact_path(paths, rel_path)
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
            "Download open-source NeuroFlow-Voice v5 / v5.1 x Universal Brain Clinical iEEG "
            "distilled causal student checkpoints and WASM Q8 bundles from Hugging Face Hub."
        )
    )
    parser.add_argument("--repo-id", type=str, default=DEFAULT_CLINICAL_HF_REPO_ID)
    parser.add_argument(
        "--version",
        choices=("both", "v51", "v1"),
        default="both",
        help=(
            "Release generation to pull: 'both' (v1 + v5.1, default), "
            "'v51' (v51/{checkpoints,onnx,reports}), or 'v1' (original 09 whitepaper baseline)."
        ),
    )
    parser.add_argument(
        "--suite",
        choices=(
            "all",
            *CLINICAL_SUITES,
            "angrick_ngsls",
            *V51_EXTRA_SUITES,
        ),
        default="all",
        help="Clinical iEEG benchmark suite to download.",
    )
    parser.add_argument("--revision", type=str, default="main")
    parser.add_argument(
        "--include-onnx",
        action="store_true",
        help="Include single-core CPU ONNX Runtime graphs (enabled by default unless --no-onnx).",
    )
    parser.add_argument(
        "--no-onnx",
        action="store_true",
        help="Skip downloading single-core CPU ONNX Runtime graphs.",
    )
    parser.add_argument(
        "--include-reports",
        action="store_true",
        help=(
            "Also download reference JSON evaluation reports into "
            "outputs/{v5_ubm_ieeg,v51_ubm_sprint}/."
        ),
    )
    parser.add_argument(
        "--include-onnx-web",
        action="store_true",
        help=(
            "Also download browser WASM Q8 graphs, 3D MNI coords, FP16 held-out test trials, "
            "and v51_web_manifest.json into outputs/v51_ubm_sprint/onnx_web/."
        ),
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
        version=str(args.version),
        include_onnx_web=bool(args.include_onnx_web),
    )
    print(
        f"[DONE] {len(out)} clinical iEEG artifacts ready under "
        f"{StoragePaths.resolve().storage_root}."
    )


if __name__ == "__main__":
    main()
