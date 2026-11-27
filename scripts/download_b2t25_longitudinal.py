#!/usr/bin/env python3
"""Download all 45 longitudinal `T15` sessions of Brain-to-Text '25 (`2023.08 – 2025.04`).

Preserves zero-copy per-session symlinks to any sessions already downloaded in the sibling
workspace (`Project_NeuroVocal_Stream/data/raw/b2t25/t15.*`) without modifying the sibling
project, and downloads all remaining `data_train.hdf5` & `data_val.hdf5` files concurrently
into `Project_NeuroFlow_Voice/data/raw/b2t25/`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

from neuroflow.config import StoragePaths

HF_REPO_ID: str = "Paulownia/Brain-to-text_25_data"
HF_SUBPATH: str = "neural_data_unzipped/hdf5_data_final"
HF_RESOLVE_BASE: str = (
    f"https://huggingface.co/datasets/{HF_REPO_ID}/resolve/main/{HF_SUBPATH}"
)


def _prepare_isolated_b2t_dir(paths: StoragePaths) -> Path:
    """Ensure `data/raw/b2t25` is a real directory while reusing sibling session symlinks."""
    b2t_dir = paths.raw_dir / "b2t25"
    sibling_b2t = paths.sibling_neurovocal_root / "data" / "raw" / "b2t25"
    if b2t_dir.is_symlink():
        b2t_dir.unlink()
    b2t_dir.mkdir(parents=True, exist_ok=True)

    if sibling_b2t.exists() and sibling_b2t.is_dir():
        for child in sorted(sibling_b2t.iterdir()):
            if child.is_dir() and child.name.startswith("t15."):
                dst_sess = b2t_dir / child.name
                if not dst_sess.exists() and not dst_sess.is_symlink():
                    rel_target = os.path.relpath(child, start=b2t_dir)
                    dst_sess.symlink_to(rel_target, target_is_directory=True)
    return b2t_dir


def _download_one_hdf5(url: str, dst: Path, expected_size: int) -> tuple[str, int, bool]:
    """Download `url -> dst` atomically if missing or incomplete."""
    rel_id = f"{dst.parent.name}/{dst.name}"
    if dst.exists() and dst.stat().st_size >= max(1024 * 64, int(expected_size * 0.98)):
        return rel_id, dst.stat().st_size, True

    dst.parent.mkdir(parents=True, exist_ok=True)
    part_path = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "neuroflow-longitudinal/0.2"})
            with urllib.request.urlopen(req, timeout=240) as resp, part_path.open("wb") as out_f:
                shutil.copyfileobj(resp, out_f, length=2 * 1024 * 1024)
            part_path.replace(dst)
            return rel_id, dst.stat().st_size, False
        except Exception:  # noqa: BLE001
            if attempt == 3:
                raise
    return rel_id, 0, False


def download_all_b2t25_sessions(
    paths: StoragePaths | None = None,
    num_workers: int = 6,
    num_future_drift_sessions: int = 5,
) -> dict[str, Any]:
    resolved = (paths or StoragePaths.resolve()).ensure_dirs()
    b2t_dir = _prepare_isolated_b2t_dir(resolved)

    api = HfApi()
    tree = list(
        api.list_repo_tree(
            HF_REPO_ID,
            path_in_repo=HF_SUBPATH,
            repo_type="dataset",
            recursive=True,
        )
    )

    session_files: dict[str, list[tuple[str, int]]] = {}
    for item in tree:
        parts = item.path.split("/")
        if len(parts) >= 4 and parts[2].startswith("t15."):
            fname = parts[3]
            if fname in ("data_train.hdf5", "data_val.hdf5"):
                sz = int(getattr(item, "size", 0) or 0)
                session_files.setdefault(parts[2], []).append((fname, sz))

    all_sessions = sorted(session_files.keys())
    if len(all_sessions) <= num_future_drift_sessions:
        raise RuntimeError(
            f"Expected > {num_future_drift_sessions} sessions, found {len(all_sessions)}"
        )

    jobs: list[tuple[str, Path, int]] = []
    for sess in all_sessions:
        sess_dir = b2t_dir / sess
        for fname, sz in sorted(session_files[sess]):
            url = f"{HF_RESOLVE_BASE}/{sess}/{fname}"
            jobs.append((url, sess_dir / fname, sz))

    print(
        f"[B2T25] Discovered {len(all_sessions)} longitudinal sessions ({len(jobs)} HDF5 files). "
        f"Downloading with {num_workers} workers...",
        flush=True,
    )

    total_bytes = 0
    done_cnt = 0
    skipped_cnt = 0
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        futs = [pool.submit(_download_one_hdf5, u, d, s) for u, d, s in jobs]
        for fut in as_completed(futs):
            rel_id, n_bytes, skipped = fut.result()
            total_bytes += n_bytes
            done_cnt += 1
            if skipped:
                skipped_cnt += 1
            if done_cnt % 10 == 0 or done_cnt == len(jobs):
                tag = "SKIP" if skipped else "OK"
                print(
                    f"  [{tag}] ({done_cnt}/{len(jobs)}) latest={rel_id} | "
                    f"cum={total_bytes / 1e9:.2f} GB (reused={skipped_cnt})",
                    flush=True,
                )

    core_sessions = all_sessions[:-num_future_drift_sessions]
    drift_sessions = all_sessions[-num_future_drift_sessions:]
    manifest: dict[str, Any] = {
        "dataset": HF_REPO_ID,
        "total_sessions": len(all_sessions),
        "core_longitudinal_sessions": core_sessions,
        "future_chronic_drift_sessions": drift_sessions,
        "total_labeled_hdf5_files": len(jobs),
        "total_bytes": total_bytes,
    }
    manifest_path = b2t_dir / "longitudinal_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[DONE] All {len(all_sessions)} B2T25 sessions ready ({len(core_sessions)} core + "
        f"{len(drift_sessions)} unseen future drift) -> {manifest_path}",
        flush=True,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Download all 45 B2T25 longitudinal sessions.")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--future-drift-sessions", type=int, default=5)
    args = parser.parse_args()
    download_all_b2t25_sessions(
        num_workers=args.workers,
        num_future_drift_sessions=args.future_drift_sessions,
    )


if __name__ == "__main__":
    main()
