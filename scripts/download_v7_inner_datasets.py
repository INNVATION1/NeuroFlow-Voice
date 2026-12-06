#!/usr/bin/env python3
"""Download curated multi-participant (`T12, T15, T16, T17`) Inner Speech & LIS `.mat` files.

Pulls login-free verified `.mat` recordings from the public Hugging Face dataset mirror of
Dryad `10.5061/dryad.gf1vhhn1j` (Kunz et al., *Cell* 2025; including `T17` longstanding anarthria /
locked-in syndrome blocks shared with BrainGate2) into `data/raw/kunz_2025_inner_speech/`.
"""

from __future__ import annotations

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

from neuroflow.config import StoragePaths

DEFAULT_INNER_HF_REPO = "raei/Kunz-2025-InnerSpeechMotorCortexImplicationsSpeechNeuroprostheses"

# Curated multi-participant suite (~5.4 GB) covering all 4 v7 milestones (`V7-M1..M4`):
#   1. Mental password lock (`chittychittybangbang`: train + real-time eval);
#   2. Same-brain `T15` + cross-patient `T12, T16` attempted vs. inner sentences (50w & 125kw);
#   3. Private cognitive controls (`conjunctiveCounting` + `seqRecallVerbalMemory`);
#   4. 4-patient (`T12, T15, T16, T17` LIS) multi-behavior scaling & `Area 6v vs. Area 44` ablation.
CURATED_V7_MAT_FILES: tuple[str, ...] = (
    # Mental password gate (`"chitty chitty bang bang"`)
    "chittychittybangbang/t12.2024.12.06_chittychittybangbang_50words.mat",
    "chittychittybangbang/t12.2024.12.17_chittychittybangbang_50words.mat",
    "chittychittybangbang/t12.2024.12.19_chittychittybangbang_50words.mat",
    "chittychittybangbang/t12.2024.12.19_chittychittybangbang_50words_eval.mat",
    # Sentence production (`T15` 50w + 125k open-vocab inner speech, `T12`, `T16`)
    "sentenceData/t15.2024.03.03_attempted_50words.mat",
    "sentenceData/t15.2024.03.03_imagined_50words.mat",
    "sentenceData/t15.2024.03.03_imagined_50words_eval.mat",
    "sentenceData/t15.2024.12.15_imagined_125kwords.mat",
    "sentenceData/t15.2024.12.15_imagined_125kwords_eval.mat",
    "sentenceData/t12.2023.11.28_attempted_50words.mat",
    "sentenceData/t12.2023.11.28_imagined_50words.mat",
    "sentenceData/t12.2023.11.28_imagined_50words_eval.mat",
    "sentenceData/t16.2024.04.29_attempted_50words.mat",
    "sentenceData/t16.2024.04.29_imagined_50words.mat",
    "sentenceData/t16.2024.04.29_imagined_50words_eval.mat",
    # Non-communicative private cognitive negative controls (must NOT unlock gate!)
    "conjunctiveCounting/t15.2024.12.15_conjunctive_counting.mat",
    "conjunctiveCounting/t16.2024.12.18_conjunctive_counting.mat",
    "seqRecallVerbalMemory/t12.2023.10.12_binnedTX_spikePow_20ms_verbalMemory.mat",
    "seqRecallVerbalMemory/t16.2024.07.17_binnedTX_spikePow_20ms_verbal.mat",
    # 4-participant (`T12, T15, T16, T17` LIS) scaling & `T12 Area 6v vs. Area 44` parcellation
    "interleavedVerbalBehaviors/t12.2024.04.11_interleavedVerbalBehaviors_raw.mat",
    "interleavedVerbalBehaviors/t15.2024.06.14_interleavedVerbalBehaviors_raw.mat",
    "interleavedVerbalBehaviors/t16.2024.07.17_interleavedVerbalBehaviors_raw.mat",
    "interleavedVerbalBehaviors/t17.2024.12.09_interleavedVerbalBehaviors_raw.mat",
    "isolatedVerbalBehaviors/t12.2023.08.15_attempted_raw.mat",
    "isolatedVerbalBehaviors/t12.2023.08.15_imagined1stMotor_raw.mat",
    "isolatedVerbalBehaviors/t15.2024.04.07_attempted_raw.mat",
    "isolatedVerbalBehaviors/t15.2024.04.07_imagined1stMotor_raw.mat",
    "isolatedVerbalBehaviors/t16.2024.03.04_attempted_raw.mat",
    "isolatedVerbalBehaviors/t16.2024.03.04_imagined1stMotor_raw.mat",
    "isolatedVerbalBehaviors/t17.2024.12.09_attempted_raw.mat",
    "isolatedVerbalBehaviors/t17.2024.12.09_imagined1stMotor_raw.mat",
)


def _fetch_single_file(
    repo_id: str,
    rel_path: str,
    raw_root: Path,
    hf_cache: Path,
    force: bool,
) -> tuple[str, int, bool]:
    dst = raw_root / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1024 and not force:
        return rel_path, dst.stat().st_size, True

    cached = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=rel_path,
            repo_type="dataset",
            cache_dir=str(hf_cache),
        )
    )
    shutil.copy2(cached, dst)
    return rel_path, dst.stat().st_size, False


def download_v7_inner_speech_corpus(
    paths: StoragePaths | None = None,
    repo_id: str = DEFAULT_INNER_HF_REPO,
    workers: int = 4,
    smoke_subset: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Download curated `v7` `.mat` corpus into `data/raw/kunz_2025_inner_speech/`."""
    resolved = (paths or StoragePaths.resolve()).ensure_dirs()
    raw_root = resolved.raw_dir / "kunz_2025_inner_speech"
    hf_cache = resolved.hf_cache_dir
    raw_root.mkdir(parents=True, exist_ok=True)
    hf_cache.mkdir(parents=True, exist_ok=True)

    target_files = (
        (
            "chittychittybangbang/t12.2024.12.19_chittychittybangbang_50words.mat",
            "chittychittybangbang/t12.2024.12.19_chittychittybangbang_50words_eval.mat",
            "sentenceData/t12.2023.11.28_attempted_50words.mat",
            "sentenceData/t12.2023.11.28_imagined_50words.mat",
            "sentenceData/t12.2023.11.28_imagined_50words_eval.mat",
            "conjunctiveCounting/t16.2024.12.18_conjunctive_counting.mat",
            "isolatedVerbalBehaviors/t12.2023.08.15_attempted_raw.mat",
            "isolatedVerbalBehaviors/t12.2023.08.15_imagined1stMotor_raw.mat",
            "isolatedVerbalBehaviors/t17.2024.12.09_attempted_raw.mat",
            "isolatedVerbalBehaviors/t17.2024.12.09_imagined1stMotor_raw.mat",
        )
        if smoke_subset
        else CURATED_V7_MAT_FILES
    )

    total_bytes = 0
    reused = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [
            pool.submit(_fetch_single_file, repo_id, rel, raw_root, hf_cache, force)
            for rel in target_files
        ]
        for idx, fut in enumerate(as_completed(futs), start=1):
            rel, nbytes, skipped = fut.result()
            total_bytes += nbytes
            if skipped:
                reused += 1
            tag = "SKIP" if skipped else "OK"
            print(
                f"  [{tag}] ({idx}/{len(target_files)}) {rel} ({nbytes / 1e6:.1f} MB)",
                flush=True,
            )

    manifest: dict[str, Any] = {
        "source_doi": "10.5061/dryad.gf1vhhn1j",
        "hf_mirror": repo_id,
        "num_files": len(target_files),
        "reused_files": reused,
        "total_gb": round(total_bytes / 1e9, 3),
        "files": list(target_files),
    }
    (raw_root / "v7_inner_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download NeuroFlow-Voice v7 Inner Speech & LIS datasets."
    )
    parser.add_argument("--repo-id", type=str, default=DEFAULT_INNER_HF_REPO)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke-subset", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    res = download_v7_inner_speech_corpus(
        paths=StoragePaths.resolve(),
        repo_id=args.repo_id,
        workers=args.workers,
        smoke_subset=bool(args.smoke_subset),
        force=bool(args.force),
    )
    print(f"[DONE] v7 corpus ready ({res['total_gb']} GB across {res['num_files']} files).")


if __name__ == "__main__":
    main()
