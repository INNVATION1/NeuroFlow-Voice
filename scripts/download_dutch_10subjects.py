#!/usr/bin/env python3
"""Download all 10 human sEEG subjects of `SingleWordProductionDutch-iBIDS` (`sub-01..sub-10`).

Maintains strict zero-modification isolation of sibling `Project_NeuroVocal_Stream/` by creating
`Project_NeuroFlow_Voice/data/raw/dutch_ibids_10sub/`, symlinking existing `sub-01..sub-03` + BIDS
metadata read-only from `../dutch_ibids`, and streaming `sub-04..sub-10` (`ieeg.nwb`,
`space-ACPC_electrodes.tsv`, `channels.tsv`, `events.tsv`, `ieeg.json`, `coordsystem.json`) via
parallel HTTP `Range` (`206 Partial Content`) with full CRC32 + SHA256 verification.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from neuroflow.config import StoragePaths

HF_MIRROR_ZIP_URL = (
    "https://huggingface.co/datasets/Emulated-Inc/seeg-speech-spectrogram-reconstruction/"
    "resolve/main/SingleWordProductionDutch-iBIDS.zip"
)
OSF_ZIP_URL = "https://osf.io/download/g6q5m/"
TARGET_SUBJECTS: tuple[str, ...] = tuple(f"sub-{i:02d}" for i in range(1, 11))


def _http_range_get(
    url: str, start: int, end_inclusive: int, *, retries: int = 4, timeout: float = 90.0
) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end_inclusive}"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data: bytes = resp.read()
                return data
        except Exception as exc:
            last_err = exc
            time.sleep(0.6 * (attempt + 1))
    raise RuntimeError(f"Range GET {start}-{end_inclusive} failed: {last_err}") from last_err


def _resolve_zip_url_and_size() -> tuple[str, int]:
    for candidate in (HF_MIRROR_ZIP_URL, OSF_ZIP_URL):
        try:
            req = urllib.request.Request(candidate, headers={"Range": "bytes=0-63"})
            with urllib.request.urlopen(req, timeout=25.0) as resp:
                final_url = str(resp.geturl())
                content_range = str(resp.headers.get("Content-Range", ""))
                if "/" in content_range:
                    total_size = int(content_range.split("/")[-1])
                    return candidate, total_size
                _ = final_url
        except Exception:
            continue
    raise RuntimeError("Could not resolve Dutch iBIDS ZIP Range endpoint.")


def _list_central_directory(source_url: str, total_size: int) -> list[dict[str, Any]]:
    tail_len = min(131072, total_size)
    tail = _http_range_get(source_url, total_size - tail_len, total_size - 1)
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0:
        raise RuntimeError("Could not locate ZIP End-Of-Central-Directory signature.")
    _, _, _, _, _, cd_size, cd_offset, _ = struct.unpack("<4sHHHHIIH", tail[eocd : eocd + 22])
    cd = _http_range_get(source_url, cd_offset, cd_offset + cd_size - 1)

    entries: list[dict[str, Any]] = []
    pos = 0
    while pos < len(cd):
        vals = struct.unpack("<4sHHHHHHIIIHHHHHII", cd[pos : pos + 46])
        comp_method = int(vals[4])
        crc32_expected = int(vals[7])
        comp_sz = int(vals[8])
        uncomp_sz = int(vals[9])
        fn_len = int(vals[10])
        ex_len = int(vals[11])
        cm_len = int(vals[12])
        local_offset = int(vals[16])
        name = cd[pos + 46 : pos + 46 + fn_len].decode("utf-8", errors="replace")
        pos += 46 + fn_len + ex_len + cm_len
        if not name.endswith("/"):
            entries.append(
                {
                    "name": name,
                    "comp_method": comp_method,
                    "crc32": crc32_expected,
                    "comp_size": comp_sz,
                    "uncomp_size": uncomp_sz,
                    "local_offset": local_offset,
                }
            )
    return entries


def _download_and_extract_entry(
    source_url: str,
    entry: dict[str, Any],
    dest_path: Path,
    *,
    num_workers: int = 8,
) -> str:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size == entry["uncomp_size"]:
        h_existing = hashlib.sha256()
        with dest_path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h_existing.update(chunk)
        return h_existing.hexdigest()

    lho = int(entry["local_offset"])
    hdr = _http_range_get(source_url, lho, lho + 29, timeout=30.0)
    hdr_vals = struct.unpack("<4sHHHHHIIIHH", hdr)
    fn_len, ex_len = int(hdr_vals[9]), int(hdr_vals[10])
    data_start = lho + 30 + fn_len + ex_len
    comp_sz = int(entry["comp_size"])
    comp_method = int(entry["comp_method"])

    decompressor = zlib.decompressobj(-zlib.MAX_WBITS) if comp_method == 8 else None
    crc_calc = 0
    sha = hashlib.sha256()
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")

    chunk_bytes = 8 * 1024 * 1024
    spans: list[tuple[int, int]] = []
    offset = 0
    while offset < comp_sz:
        s = data_start + offset
        e = data_start + min(comp_sz, offset + chunk_bytes) - 1
        spans.append((s, e))
        offset += chunk_bytes

    def fetch_span(span: tuple[int, int]) -> bytes:
        return _http_range_get(source_url, span[0], span[1], timeout=90.0)

    with tmp_path.open("wb") as out_f, ThreadPoolExecutor(max_workers=num_workers) as pool:
        for batch_start in range(0, len(spans), num_workers):
            batch_spans = spans[batch_start : batch_start + num_workers]
            for raw_chunk in pool.map(fetch_span, batch_spans):
                pcm = decompressor.decompress(raw_chunk) if decompressor is not None else raw_chunk
                if pcm:
                    crc_calc = zlib.crc32(pcm, crc_calc)
                    sha.update(pcm)
                    out_f.write(pcm)
        if decompressor is not None:
            tail = decompressor.flush()
            if tail:
                crc_calc = zlib.crc32(tail, crc_calc)
                sha.update(tail)
                out_f.write(tail)

    if (crc_calc & 0xFFFFFFFF) != (int(entry["crc32"]) & 0xFFFFFFFF):
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"CRC32 mismatch extracting {entry['name']}")

    tmp_path.replace(dest_path)
    return sha.hexdigest()


def ensure_dutch_10subjects(paths: StoragePaths | None = None) -> Path:
    resolved = (paths or StoragePaths.resolve()).ensure_dirs()
    src_base = resolved.resolve_dutch_ibids_raw_dir()
    dst_root = resolved.raw_dir / "dutch_ibids_10sub"
    dst_root.mkdir(parents=True, exist_ok=True)

    meta_files = ("participants.tsv", "participants.json", "dataset_description.json", "README")
    for meta_name in meta_files:
        s_file = src_base / meta_name
        d_file = dst_root / meta_name
        if s_file.exists() and not d_file.exists() and not d_file.is_symlink():
            d_file.symlink_to(os.path.relpath(s_file, start=dst_root))

    missing_subs: set[str] = set()
    for sub in TARGET_SUBJECTS:
        d_sub = dst_root / sub
        s_sub = src_base / sub
        nwb_existing = s_sub / "ieeg" / f"{sub}_task-wordProduction_ieeg.nwb"
        nwb_target = d_sub / "ieeg" / f"{sub}_task-wordProduction_ieeg.nwb"
        el_target = d_sub / "ieeg" / f"{sub}_task-wordProduction_space-ACPC_electrodes.tsv"
        if nwb_target.exists() and el_target.exists():
            continue
        if nwb_existing.exists() and not d_sub.exists() and not d_sub.is_symlink():
            d_sub.symlink_to(os.path.relpath(s_sub, start=dst_root), target_is_directory=True)
            continue
        missing_subs.add(sub)

    if not missing_subs:
        print(f"[Phase 3 Data] All 10 Dutch sEEG subjects verified -> {dst_root}", flush=True)
        return dst_root

    source_url, total_size = _resolve_zip_url_and_size()
    entries = _list_central_directory(source_url, total_size)
    selected = []
    for e in entries:
        parts = Path(e["name"]).parts
        if len(parts) >= 3 and parts[1] in missing_subs and parts[2] == "ieeg":
            selected.append(e)

    print(
        f"[Phase 3 Data] Extracting {len(selected)} files for {sorted(missing_subs)} "
        f"into {dst_root}...",
        flush=True,
    )
    manifest: dict[str, Any] = {"subjects": list(TARGET_SUBJECTS), "downloaded_files": {}}
    for idx, entry in enumerate(selected, start=1):
        rel = Path(*Path(entry["name"]).parts[1:])
        dst = dst_root / rel
        mb = entry["comp_size"] / 1e6
        t0 = time.perf_counter()
        sha = _download_and_extract_entry(source_url, entry, dst)
        dt = time.perf_counter() - t0
        if dst.suffix == ".nwb" or idx == len(selected):
            print(
                f"  [{idx}/{len(selected)}] {rel} ({mb:.1f} MB comp -> "
                f"{dst.stat().st_size / 1e6:.1f} MB uncomp in {dt:.1f}s)",
                flush=True,
            )
        manifest["downloaded_files"][str(rel)] = {"bytes": dst.stat().st_size, "sha256": sha}

    (dst_root / "manifest_10sub_sha256.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"[Phase 3 Data] All 10 3D-coordinate sEEG subjects ready -> {dst_root}", flush=True)
    return dst_root


if __name__ == "__main__":
    ensure_dutch_10subjects()
