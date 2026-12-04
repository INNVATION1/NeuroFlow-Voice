#!/usr/bin/env python3
"""Parallel Range-accelerated extractor for studio-clean 24 kHz LibriTTS-R (SLR141).

Uses 16-connection HTTP `Range` block fetching against OpenSLR Range-enabled mirrors into a
short-lived staging file, extracts balanced `24 kHz` `.wav` + `.normalized.txt` pairs with 100%
CMUdict ARPAbet coverage directly into `data/raw/libritts_r/`, and immediately deletes the
staging archive so zero intermediate archive disk space is wasted.
"""

from __future__ import annotations

import argparse
import json
import tarfile
import urllib.request
import wave
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from neuroflow.config import StoragePaths
from neuroflow.sappi import sentence_to_b2t_phoneme_ids

MIRROR_BASES: tuple[str, ...] = (
    "https://openslr.elda.org/resources/141",
    "https://openslr.magicdatatech.com/resources/141",
)

RANGE_CHUNK_BYTES: int = 12 * 1024 * 1024  # 12 MiB per Range block


def _probe_remote_size(archive_name: str) -> tuple[str, int]:
    """Find working Range-capable mirror URL and remote byte length."""
    last_err: Exception | None = None
    for base in MIRROR_BASES:
        url = f"{base}/{archive_name}"
        try:
            req = urllib.request.Request(
                url,
                headers={"Range": "bytes=0-0", "User-Agent": "neuroflow-prior/0.2"},
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                cr = resp.headers.get("Content-Range", "")
                if "/" in cr:
                    total = int(cr.rsplit("/", 1)[1])
                    return url, total
                cl = resp.headers.get("Content-Length")
                if cl is not None:
                    return url, int(cl)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(f"Could not probe remote size for {archive_name}: {last_err}")


def _fetch_range_to_file(
    url: str,
    dst_path: Path,
    start_byte: int,
    end_byte: int,
) -> int:
    """Fetch `[start_byte, end_byte]` inclusive with retries and write at `start_byte`."""
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "Range": f"bytes={start_byte}-{end_byte}",
                    "User-Agent": "neuroflow-prior/0.2",
                },
            )
            with urllib.request.urlopen(req, timeout=90) as resp:
                payload = resp.read()
            with dst_path.open("r+b") as fp:
                fp.seek(start_byte)
                fp.write(payload)
            return len(payload)
        except Exception:  # noqa: BLE001
            if attempt == 3:
                raise
    return 0


def _parallel_download_prefix(
    archive_name: str,
    dst_path: Path,
    max_bytes: int | None = None,
    num_workers: int = 16,
) -> Path:
    url, remote_size = _probe_remote_size(archive_name)
    target_bytes = min(remote_size, max_bytes) if max_bytes is not None else remote_size
    print(
        f"[GET] Downloading {archive_name} ({target_bytes / 1e9:.2f}/{remote_size / 1e9:.2f} GB) "
        f"from {url} with {num_workers} Range workers...",
        flush=True,
    )
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with dst_path.open("wb") as fp:
        fp.truncate(target_bytes)

    ranges: list[tuple[int, int]] = []
    pos = 0
    while pos < target_bytes:
        end = min(target_bytes - 1, pos + RANGE_CHUNK_BYTES - 1)
        ranges.append((pos, end))
        pos = end + 1

    done_bytes = 0
    done_chunks = 0
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        futs = [pool.submit(_fetch_range_to_file, url, dst_path, s, e) for s, e in ranges]
        for fut in as_completed(futs):
            done_bytes += fut.result()
            done_chunks += 1
            if done_chunks % 20 == 0 or done_chunks == len(ranges):
                print(
                    f"  [DL {archive_name}] {done_bytes / 1e9:.2f}/{target_bytes / 1e9:.2f} GB "
                    f"({done_chunks}/{len(ranges)} chunks)",
                    flush=True,
                )
    return dst_path


def extract_libritts_r_subset(
    out_dir: Path,
    target_hours: float = 25.0,
    max_speakers: int = 100,
    max_hours_per_speaker: float = 0.65,
    num_workers: int = 16,
    full_100h: bool = False,
) -> dict[str, Any]:
    """Download & extract clean `24 kHz` `.wav` + `.normalized.txt` pairs with CMUdict coverage."""
    if full_100h:
        target_hours = max(target_hours, 50.0)
        max_speakers = max(max_speakers, 260)

    manifest_path = out_dir / "manifest.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    target_sec = target_hours * 3600.0
    max_spk_sec = max_hours_per_speaker * 3600.0
    speaker_sec: dict[str, float] = {}
    seen_utts: set[str] = set()
    pending_wavs: dict[str, bytes] = {}
    pending_txts: dict[str, str] = {}
    records: list[dict[str, Any]] = []
    total_sec = 0.0
    resumed_existing = False

    if manifest_path.exists():
        meta: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        if float(meta.get("total_hours", 0.0)) >= target_hours * 0.90:
            print(
                f"[SKIP] LibriTTS-R subset already extracted: "
                f"{meta['num_utterances']} utts, {meta['num_speakers']} speakers, "
                f"{meta['total_hours']:.2f} hours.",
                flush=True,
            )
            return meta
        for rec in meta.get("utterances", []):
            u_id = str(rec["utt_id"])
            if (out_dir / str(rec["wav_relpath"])).exists():
                dur_e = float(rec["duration_sec"])
                spk_e = str(rec["speaker_raw_id"])
                records.append(rec)
                seen_utts.add(u_id)
                speaker_sec[spk_e] = speaker_sec.get(spk_e, 0.0) + dur_e
                total_sec += dur_e
        if records:
            resumed_existing = True
            print(
                f"[RESUME] Keeping {len(records)} existing utts ({total_sec / 3600.0:.2f} h "
                f"across {len(speaker_sec)} speakers); topping up to {target_hours:.1f} h...",
                flush=True,
            )

    if not resumed_existing:
        for old_wav in wav_dir.glob("*.wav"):
            old_wav.unlink(missing_ok=True)

    def _try_commit(utt_id: str) -> None:
        nonlocal total_sec
        if utt_id in seen_utts:
            pending_wavs.pop(utt_id, None)
            pending_txts.pop(utt_id, None)
            return
        if utt_id not in pending_wavs or utt_id not in pending_txts:
            return
        wav_bytes = pending_wavs.pop(utt_id)
        txt = pending_txts.pop(utt_id).strip()
        if len(txt) < 6 or len(txt) > 190:
            return
        if sentence_to_b2t_phoneme_ids(txt) is None:
            return

        spk_raw = utt_id.split("_")[0]
        if spk_raw not in speaker_sec and len(speaker_sec) >= max_speakers:
            return
        if speaker_sec.get(spk_raw, 0.0) >= max_spk_sec:
            return

        dst_wav = wav_dir / f"{utt_id}.wav"
        dst_wav.write_bytes(wav_bytes)
        try:
            with wave.open(str(dst_wav), "rb") as wf:
                sr = wf.getframerate()
                n_frames = wf.getnframes()
                n_ch = wf.getnchannels()
        except Exception:  # noqa: BLE001
            dst_wav.unlink(missing_ok=True)
            return

        dur = float(n_frames) / float(max(1, sr))
        if sr != 24000 or n_ch != 1 or dur < 1.2 or dur > 12.0:
            dst_wav.unlink(missing_ok=True)
            return

        seen_utts.add(utt_id)
        speaker_sec[spk_raw] = speaker_sec.get(spk_raw, 0.0) + dur
        total_sec += dur
        records.append(
            {
                "utt_id": utt_id,
                "speaker_raw_id": spk_raw,
                "wav_relpath": f"wavs/{utt_id}.wav",
                "duration_sec": round(dur, 3),
                "text": txt,
            }
        )
        if len(records) % 500 == 0:
            print(
                f"  [Extract] {len(records)} utts | {len(speaker_sec)}/{max_speakers} spks | "
                f"{total_sec / 3600.0:.2f}/{target_hours:.1f} h",
                flush=True,
            )

    # Pull studio-clean splits: skip dev/test if already resumed, pull full train_clean_100
    archive_plan: tuple[tuple[str, int | None], ...] = (
        (("train_clean_100.tar.gz", None),)
        if resumed_existing
        else (
            ("dev_clean.tar.gz", None),
            ("test_clean.tar.gz", None),
            ("train_clean_100.tar.gz", None),
        )
    )

    tmp_tar = out_dir / "_staging_part.tar.gz"
    for archive_name, byte_cap in archive_plan:
        if total_sec >= target_sec and len(speaker_sec) >= min(40, max_speakers):
            break
        _parallel_download_prefix(
            archive_name=archive_name,
            dst_path=tmp_tar,
            max_bytes=byte_cap,
            num_workers=num_workers,
        )
        try:
            with tarfile.open(tmp_tar, mode="r|gz") as tf:
                for member in tf:
                    if total_sec >= target_sec and len(speaker_sec) >= min(40, max_speakers):
                        break
                    if not member.isfile():
                        continue
                    name = Path(member.name).name
                    if name.endswith(".wav"):
                        utt = name[:-4]
                        spk = utt.split("_")[0]
                        if spk not in speaker_sec and len(speaker_sec) >= max_speakers:
                            continue
                        if speaker_sec.get(spk, 0.0) >= max_spk_sec:
                            continue
                        f_obj = tf.extractfile(member)
                        if f_obj is not None:
                            pending_wavs[utt] = f_obj.read()
                            _try_commit(utt)
                    elif name.endswith(".normalized.txt"):
                        utt = name[: -len(".normalized.txt")]
                        spk = utt.split("_")[0]
                        if spk not in speaker_sec and len(speaker_sec) >= max_speakers:
                            continue
                        if speaker_sec.get(spk, 0.0) >= max_spk_sec:
                            continue
                        f_obj = tf.extractfile(member)
                        if f_obj is not None:
                            pending_txts[utt] = f_obj.read().decode("utf-8", errors="ignore")
                            _try_commit(utt)
                    if len(pending_wavs) > 600:
                        pending_wavs.clear()
                    if len(pending_txts) > 2500:
                        pending_txts.clear()
        except (EOFError, tarfile.ReadError, zlib.error, OSError):
            # Expected at the end of a Range-truncated .tar.gz prefix
            pass
        finally:
            tmp_tar.unlink(missing_ok=True)
            pending_wavs.clear()
            pending_txts.clear()

    unique_spks = sorted(speaker_sec.keys())
    spk_to_idx = {s: i for i, s in enumerate(unique_spks)}
    for rec in records:
        rec["speaker_idx"] = spk_to_idx[rec["speaker_raw_id"]]

    summary: dict[str, Any] = {
        "corpus": "LibriTTS-R_SLR141_24kHz",
        "num_utterances": len(records),
        "num_speakers": len(unique_spks),
        "total_hours": round(total_sec / 3600.0, 3),
        "speaker_ids": unique_spks,
        "utterances": records,
    }
    manifest_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[DONE] Extracted {len(records)} studio-clean 24 kHz utterances "
        f"({total_sec / 3600.0:.2f} h across {len(unique_spks)} speakers) -> {manifest_path}",
        flush=True,
    )
    return summary


def extract_libritts_r_from_local_archives(
    archives_dir: Path,
    out_dir: Path,
    target_hours: float = 110.0,
    max_speakers: int = 400,
    max_hours_per_speaker: float = 2.0,
) -> dict[str, Any]:
    """Extract clean `24 kHz` LibriTTS-R directly from local `.tar.gz` archives (zero download).

    Reads `dev_clean.tar.gz`, `test_clean.tar.gz`, and `train_clean_100.tar.gz` already staged
    under `BCI_Research_Assets/raw_datasets/libritts_r/archives/` into an isolated directory
    such as `data/raw/libritts_r_100h/`.
    """
    manifest_path = out_dir / "manifest.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    if manifest_path.exists():
        meta: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        if float(meta.get("total_hours", 0.0)) >= min(target_hours * 0.30, 30.0):
            print(
                f"[SKIP] Local LibriTTS-R 100h manifest already present: "
                f"{meta['num_utterances']} utts, {meta['num_speakers']} speakers, "
                f"{meta['total_hours']:.2f} h.",
                flush=True,
            )
            return meta

    target_sec = target_hours * 3600.0
    max_spk_sec = max_hours_per_speaker * 3600.0
    speaker_sec: dict[str, float] = {}
    seen_utts: set[str] = set()
    pending_wavs: dict[str, bytes] = {}
    pending_txts: dict[str, str] = {}
    records: list[dict[str, Any]] = []
    total_sec = 0.0

    def _try_commit(utt_id: str) -> None:
        nonlocal total_sec
        if utt_id in seen_utts:
            pending_wavs.pop(utt_id, None)
            pending_txts.pop(utt_id, None)
            return
        if utt_id not in pending_wavs or utt_id not in pending_txts:
            return
        wav_bytes = pending_wavs.pop(utt_id)
        txt = pending_txts.pop(utt_id).strip()
        if len(txt) < 6 or len(txt) > 190:
            return
        if sentence_to_b2t_phoneme_ids(txt) is None:
            return

        spk_raw = utt_id.split("_")[0]
        if spk_raw not in speaker_sec and len(speaker_sec) >= max_speakers:
            return
        if speaker_sec.get(spk_raw, 0.0) >= max_spk_sec:
            return

        dst_wav = wav_dir / f"{utt_id}.wav"
        dst_wav.write_bytes(wav_bytes)
        try:
            with wave.open(str(dst_wav), "rb") as wf:
                sr = wf.getframerate()
                n_frames = wf.getnframes()
                n_ch = wf.getnchannels()
        except Exception:  # noqa: BLE001
            dst_wav.unlink(missing_ok=True)
            return

        dur = float(n_frames) / float(max(1, sr))
        if sr != 24000 or n_ch != 1 or dur < 1.2 or dur > 12.0:
            dst_wav.unlink(missing_ok=True)
            return

        seen_utts.add(utt_id)
        speaker_sec[spk_raw] = speaker_sec.get(spk_raw, 0.0) + dur
        total_sec += dur
        records.append(
            {
                "utt_id": utt_id,
                "speaker_raw_id": spk_raw,
                "wav_relpath": f"wavs/{utt_id}.wav",
                "duration_sec": round(dur, 3),
                "text": txt,
            }
        )
        if len(records) % 2000 == 0:
            print(
                f"  [LocalExtract] {len(records)} utts | {len(speaker_sec)} spks | "
                f"{total_sec / 3600.0:.2f} h",
                flush=True,
            )

    archive_names = ("dev_clean.tar.gz", "test_clean.tar.gz", "train_clean_100.tar.gz")
    found_any = False
    for arch_name in archive_names:
        arch_path = archives_dir / arch_name
        if not arch_path.exists():
            continue
        found_any = True
        if total_sec >= target_sec:
            break
        print(f"[UNPACK] Streaming {arch_path.name} -> {out_dir} ...", flush=True)
        with tarfile.open(arch_path, mode="r|gz") as tf:
            for member in tf:
                if total_sec >= target_sec:
                    break
                if not member.isfile():
                    continue
                name = Path(member.name).name
                if name.endswith(".wav"):
                    utt = name[:-4]
                    spk = utt.split("_")[0]
                    if spk not in speaker_sec and len(speaker_sec) >= max_speakers:
                        continue
                    if speaker_sec.get(spk, 0.0) >= max_spk_sec:
                        continue
                    f_obj = tf.extractfile(member)
                    if f_obj is not None:
                        pending_wavs[utt] = f_obj.read()
                        _try_commit(utt)
                elif name.endswith(".normalized.txt"):
                    utt = name[: -len(".normalized.txt")]
                    spk = utt.split("_")[0]
                    if spk not in speaker_sec and len(speaker_sec) >= max_speakers:
                        continue
                    if speaker_sec.get(spk, 0.0) >= max_spk_sec:
                        continue
                    f_obj = tf.extractfile(member)
                    if f_obj is not None:
                        pending_txts[utt] = f_obj.read().decode("utf-8", errors="ignore")
                        _try_commit(utt)
                if len(pending_wavs) > 1200:
                    pending_wavs.clear()
                if len(pending_txts) > 4000:
                    pending_txts.clear()
        pending_wavs.clear()
        pending_txts.clear()

    if not found_any:
        raise FileNotFoundError(f"No LibriTTS-R `.tar.gz` archives found under {archives_dir}.")

    unique_spks = sorted(speaker_sec.keys())
    spk_to_idx = {s: i for i, s in enumerate(unique_spks)}
    for rec in records:
        rec["speaker_idx"] = spk_to_idx[rec["speaker_raw_id"]]

    summary: dict[str, Any] = {
        "corpus": "LibriTTS-R_SLR141_24kHz_100h",
        "num_utterances": len(records),
        "num_speakers": len(unique_spks),
        "total_hours": round(total_sec / 3600.0, 3),
        "speaker_ids": unique_spks,
        "utterances": records,
    }
    manifest_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[DONE] Local archive extract: {len(records)} utts ({total_sec / 3600.0:.2f} h, "
        f"{len(unique_spks)} speakers) -> {manifest_path}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract LibriTTS-R 24kHz multi-speaker subset.")
    parser.add_argument("--hours", type=float, default=25.0)
    parser.add_argument("--max-speakers", type=int, default=240)
    parser.add_argument("--max-hours-per-speaker", type=float, default=0.65)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--full-100h",
        action="store_true",
        help="Download full train-clean-100 archive (~50+ clean hours after CMUdict filter).",
    )
    parser.add_argument(
        "--from-archives-dir",
        type=Path,
        default=None,
        help="Extract directly from local Drive `.tar.gz` archives (zero external download).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional custom output directory (e.g. `data/raw/libritts_r_100h`).",
    )
    args = parser.parse_args()

    paths = StoragePaths.resolve().ensure_dirs()
    if args.from_archives_dir is not None:
        out_dir = args.out_dir if args.out_dir is not None else paths.raw_dir / "libritts_r_100h"
        extract_libritts_r_from_local_archives(
            archives_dir=args.from_archives_dir,
            out_dir=out_dir,
            target_hours=max(args.hours, 110.0) if args.full_100h else args.hours,
            max_speakers=max(args.max_speakers, 400),
            max_hours_per_speaker=max(args.max_hours_per_speaker, 2.0),
        )
        return

    out_dir = args.out_dir if args.out_dir is not None else paths.raw_dir / "libritts_r"
    extract_libritts_r_subset(
        out_dir=out_dir,
        target_hours=args.hours,
        max_speakers=args.max_speakers,
        max_hours_per_speaker=args.max_hours_per_speaker,
        num_workers=args.workers,
        full_100h=args.full_100h,
    )


if __name__ == "__main__":
    main()
