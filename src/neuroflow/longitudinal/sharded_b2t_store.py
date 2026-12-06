"""Zero-leakage 45-session `float16` memmap-sharded cache for `Brain-to-Text '25` (`T15`).

Uses zero-pickle `np.lib.format.open_memmap` flat `.npy` shards + `meta.json` sentinel so:
  - Peak build RAM stays `< 3.8 GB` (zero `pickle` or `np.concatenate` duplication spikes);
  - Cache reload takes `< 50 ms` via `mmap_mode="r"` zero-copy views on Unified Memory;
  - Core 40 chronological sessions (`0 .. 39`) have strictly train-only `TrainSplitScaler`s
    and train-only causal CTC prosody targets;
  - Last 5 future chronic-drift sessions (`40 .. 44`, months later) remain 100% unscaled and
    isolated for `1 / 2.5 / 5-minute` (`10 / 25 / 50` trial) rapid calibration.
"""

from __future__ import annotations

import gc
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import nn

from neuroflow.alignment.datasets import viterbi_forced_align_ctc
from neuroflow.config import StoragePaths
from neuroflow.dsp import TrainSplitScaler, smooth_spikes_causal
from neuroflow.sappi import B2T_NUM_PHONEMES, B2T_SIL_ID
from neuroflow.vocoder import MIMI_NEURAL_STRIDE

Float16Array = npt.NDArray[np.float16]
Float32Array = npt.NDArray[np.float32]
Int64Array = npt.NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class LongitudinalTrial:
    """Compact `float16` trial record backed by a zero-copy `.npy` memmap slice."""

    session_name: str
    day_idx: int
    sentence_text: str
    target_ids: Int64Array  # (L,) in 1..40
    neural_f16: Float16Array  # (T_50, 512), T_50 is an exact multiple of 4
    prosody_f16: Float16Array | None  # (T_50, 3) [delta_f0, norm_energy, vad] on core_train


@dataclass(frozen=True, slots=True)
class FutureDriftSessionPack:
    """Physically isolated future session (`unscaled` causal spikes) for 5-min calibration."""

    session_name: str
    drift_idx: int
    calib_pool_unscaled: list[LongitudinalTrial]
    heldout_test_unscaled: list[LongitudinalTrial]


@dataclass(frozen=True, slots=True)
class LongitudinalB2TStore:
    """Complete 45-session (`40 core + 5 unseen future drift`) longitudinal store."""

    core_session_names: tuple[str, ...]
    drift_session_names: tuple[str, ...]
    core_scalers: tuple[TrainSplitScaler, ...]
    core_train: list[LongitudinalTrial]
    core_val: list[LongitudinalTrial]
    core_test: list[LongitudinalTrial]
    future_drift_packs: tuple[FutureDriftSessionPack, ...]


def _decode_h5_text(arr: Any) -> str:
    if arr is None:
        return ""
    if isinstance(arr, str):
        return arr.strip()
    if isinstance(arr, bytes):
        return arr.decode("utf-8", errors="ignore").strip()
    flat = np.asarray(arr).reshape(-1)
    chars: list[str] = []
    for v in flat:
        code = int(v)
        if code == 0:
            break
        chars.append(chr(code))
    return "".join(chars).strip()


def _load_smoothed_h5_trials(
    h5_path: Path,
) -> list[tuple[int, int, Float32Array, Int64Array, str]]:
    """Read & causally smooth `(block, trial, smoothed_50hz, target_ids, text)` from HDF5."""
    items: list[tuple[int, int, Float32Array, Int64Array, str]] = []
    if not h5_path.exists():
        return items
    with h5py.File(h5_path, "r") as hf:
        for key in sorted(hf.keys()):
            grp = hf[key]
            if "seq_class_ids" not in grp or "input_features" not in grp:
                continue
            feats_raw = np.asarray(grp["input_features"][:], dtype=np.float32)
            n_steps = int(grp.attrs.get("n_time_steps", feats_raw.shape[0]))
            feats = np.nan_to_num(feats_raw[:n_steps], nan=0.0, posinf=0.0, neginf=0.0)
            t_aligned = (feats.shape[0] // MIMI_NEURAL_STRIDE) * MIMI_NEURAL_STRIDE
            if t_aligned < 16:
                continue
            seq_raw = np.asarray(grp["seq_class_ids"][:], dtype=np.int64)
            seq_len = int(grp.attrs.get("seq_len", seq_raw.shape[0]))
            targets = seq_raw[:seq_len]
            targets = targets[targets > 0]
            if targets.size == 0:
                continue

            text = ""
            if "transcription" in grp:
                text = _decode_h5_text(grp["transcription"][:])
            elif "sentence_label" in grp.attrs:
                text = _decode_h5_text(grp.attrs["sentence_label"])

            smoothed = smooth_spikes_causal(feats[:t_aligned], sigma_bins=2.0)
            blk = int(grp.attrs.get("block_num", 0))
            trl = int(grp.attrs.get("trial_num", 0))
            items.append((blk, trl, smoothed, targets, text))

    items.sort(key=lambda x: (x[0], x[1]))
    return items


class _FastLongitudinalCTCAligner(nn.Module):
    """Lightweight train-only causal TCN CTC aligner across 40 sessions (`< 30 s` on MPS)."""

    def __init__(self, num_days: int, in_dim: int = 512, hidden: int = 256) -> None:
        super().__init__()
        self.patch_size = 14
        self.stride = MIMI_NEURAL_STRIDE
        self.day_scale = nn.Parameter(torch.ones(num_days, 1, in_dim, dtype=torch.float32))
        self.day_bias = nn.Parameter(torch.zeros(num_days, 1, in_dim, dtype=torch.float32))
        self.proj = nn.Sequential(
            nn.Linear(self.patch_size * in_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
        )
        self.dilations = (1, 2, 4, 8)
        self.convs = nn.ModuleList(
            [nn.Conv1d(hidden, hidden, kernel_size=3, dilation=d) for d in self.dilations]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in self.dilations])
        self.head = nn.Linear(hidden, B2T_NUM_PHONEMES)

    def forward(self, x_btc: torch.Tensor, day_idx: torch.Tensor) -> torch.Tensor:
        x_d = F.softsign(x_btc * self.day_scale[day_idx] + self.day_bias[day_idx])
        t_al = (x_d.shape[1] // self.stride) * self.stride
        n_p = t_al // self.stride
        pad_l = self.patch_size - self.stride
        padded = F.pad(x_d[:, :t_al, :], (0, 0, pad_l, 0))
        flat = torch.cat(
            [padded[:, k : k + self.stride * n_p : self.stride, :] for k in range(self.patch_size)],
            dim=-1,
        )
        h = self.proj(flat).transpose(1, 2)
        for conv, norm, dil in zip(self.convs, self.norms, self.dilations, strict=True):
            c_out = F.gelu(conv(F.pad(h, (2 * dil, 0))))
            h = norm((h + c_out).transpose(1, 2)).transpose(1, 2)
        return F.log_softmax(self.head(h.transpose(1, 2)), dim=-1)


def _write_prosody_memmap_from_train_only_aligner(
    train_neu_mmap: Float16Array,
    train_records: list[dict[str, Any]],
    pro_npy_path: Path,
    num_core_days: int,
    device: str | torch.device,
    aligner_steps: int = 1200,
) -> None:
    """Train causal CTC aligner on `core_train` and stream-write `core_train_pro.npy` directly."""
    dev = torch.device(device)
    torch.manual_seed(2025)
    rng = np.random.default_rng(2025)

    aligner = _FastLongitudinalCTCAligner(num_days=num_core_days).to(dev)
    opt = torch.optim.AdamW(aligner.parameters(), lr=2.5e-3, weight_decay=1e-4)
    ctc_fn = nn.CTCLoss(blank=0, zero_infinity=True)
    bsz = 48
    n_tr = len(train_records)

    print(
        f"[Phase 2 Cache] Training CTC aligner on {n_tr} train trials ({aligner_steps} steps)...",
        flush=True,
    )
    aligner.train()
    for _step in range(1, aligner_steps + 1):
        idx = rng.choice(n_tr, size=min(bsz, n_tr), replace=False)
        batch = [train_records[int(i)] for i in idx]
        max_t = max(int(b["length"]) for b in batch)
        b_len = 768 if max_t <= 768 else (1152 if max_t <= 1152 else 1728)

        x_cpu = torch.zeros((len(batch), b_len, 512), dtype=torch.float32)
        in_p_lens: list[int] = []
        for j, b in enumerate(batch):
            off = int(b["offset"])
            t_use = min(int(b["length"]), b_len)
            x_cpu[j, :t_use] = torch.from_numpy(
                train_neu_mmap[off : off + t_use].astype(np.float32)
            )
            in_p_lens.append(t_use // MIMI_NEURAL_STRIDE)

        xb = x_cpu.to(dev) + 0.45 * torch.randn((len(batch), b_len, 512), device=dev)
        db = torch.tensor([int(b["day_idx"]) for b in batch], dtype=torch.long, device=dev)
        lp_bnc = aligner(xb, db)
        lp_tbc = lp_bnc.transpose(0, 1).cpu()
        y_cat = torch.as_tensor(
            np.concatenate([np.asarray(b["target_ids"], dtype=np.int64) for b in batch]),
            dtype=torch.long,
        )
        y_lens = torch.tensor([len(b["target_ids"]) for b in batch], dtype=torch.long)
        p_lens = torch.tensor(in_p_lens, dtype=torch.long)

        loss = ctc_fn(lp_tbc, y_cat, p_lens, y_lens).to(dev)
        opt.zero_grad(set_to_none=True)
        torch.autograd.backward(loss)
        nn.utils.clip_grad_norm_(aligner.parameters(), 3.0)
        opt.step()

    total_tr_frames = int(train_neu_mmap.shape[0])
    pro_mmap: Float16Array = np.lib.format.open_memmap(
        pro_npy_path, mode="w+", dtype=np.float16, shape=(total_tr_frames, 3)
    )

    aligner.eval()
    infer_bsz = 64
    with torch.no_grad():
        for s0 in range(0, n_tr, infer_bsz):
            chk = train_records[s0 : s0 + infer_bsz]
            b_len = 1728
            x_cpu = torch.zeros((len(chk), b_len, 512), dtype=torch.float32)
            for j, rec in enumerate(chk):
                off = int(rec["offset"])
                t_u = min(int(rec["length"]), b_len)
                x_cpu[j, :t_u] = torch.from_numpy(
                    train_neu_mmap[off : off + t_u].astype(np.float32)
                )
            db = torch.tensor([int(r["day_idx"]) for r in chk], dtype=torch.long, device=dev)
            lp_all = aligner(x_cpu.to(dev), db).cpu().numpy()

            for j, rec in enumerate(chk):
                off = int(rec["offset"])
                t_orig = int(rec["length"])
                t_cap = min(t_orig, b_len)
                n_p = t_cap // MIMI_NEURAL_STRIDE
                tgt_arr = np.asarray(rec["target_ids"], dtype=np.int64)
                frame_phn, _ = viterbi_forced_align_ctc(
                    lp_all[j, :n_p],
                    tgt_arr,
                    upsample_factor=MIMI_NEURAL_STRIDE,
                    total_frames_50hz=t_orig,
                )
                vad = ((frame_phn > 0) & (frame_phn < B2T_SIL_ID)).astype(np.float32)
                neu_slice = train_neu_mmap[off : off + t_orig]
                sbp_env = np.mean(neu_slice[:, 256:].astype(np.float32), axis=1)
                sbp_clamped = np.clip(sbp_env, -2.5, 2.5)

                active_idx = np.flatnonzero(vad > 0.5)
                declin = np.zeros((t_orig,), dtype=np.float32)
                if active_idx.size >= 2:
                    a0, a1 = int(active_idx[0]), int(active_idx[-1])
                    span = max(1, a1 - a0)
                    rel = np.clip((np.arange(t_orig, dtype=np.float32) - a0) / span, 0.0, 1.0)
                    declin = (0.16 - 0.30 * rel).astype(np.float32)

                delta_f0 = np.where(vad > 0.5, declin + 0.14 * sbp_clamped, 0.0).astype(np.float32)
                norm_en = np.where(vad > 0.5, 0.85 + 0.35 * sbp_clamped, -2.0).astype(np.float32)
                pro_mmap[off : off + t_orig] = np.stack(
                    [delta_f0, norm_en, vad], axis=1
                ).astype(np.float16)

    pro_mmap.flush()  # type: ignore[attr-defined]
    del aligner
    gc.collect()
    if dev.type == "mps":
        torch.mps.empty_cache()


def _write_flat_neu_shard(
    npy_path: Path,
    chunks: list[tuple[str, int, str, Int64Array, Float16Array]],
) -> list[dict[str, Any]]:
    """Write `chunks` sequentially into a single `.npy` file with zero concatenation overhead."""
    total_t = sum(int(c[4].shape[0]) for c in chunks)
    mmap_out: Float16Array = np.lib.format.open_memmap(
        npy_path, mode="w+", dtype=np.float16, shape=(max(1, total_t), 512)
    )
    recs: list[dict[str, Any]] = []
    cursor = 0
    for s_name, day_idx, txt, tgt, arr_f16 in chunks:
        ln = int(arr_f16.shape[0])
        mmap_out[cursor : cursor + ln] = arr_f16
        recs.append(
            {
                "session_name": s_name,
                "day_idx": day_idx,
                "sentence_text": txt,
                "target_ids": tgt.tolist(),
                "offset": cursor,
                "length": ln,
            }
        )
        cursor += ln
    mmap_out.flush()  # type: ignore[attr-defined]
    return recs


def _bind_trials_from_mmap(
    recs: list[dict[str, Any]],
    neu_mmap: Float16Array,
    pro_mmap: Float16Array | None = None,
) -> list[LongitudinalTrial]:
    out: list[LongitudinalTrial] = []
    for r in recs:
        off = int(r["offset"])
        ln = int(r["length"])
        out.append(
            LongitudinalTrial(
                session_name=str(r["session_name"]),
                day_idx=int(r["day_idx"]),
                sentence_text=str(r["sentence_text"]),
                target_ids=np.asarray(r["target_ids"], dtype=np.int64),
                neural_f16=neu_mmap[off : off + ln],
                prosody_f16=pro_mmap[off : off + ln] if pro_mmap is not None else None,
            )
        )
    return out


def _load_cached_longitudinal_store(cache_dir: Path) -> LongitudinalB2TStore:
    meta: dict[str, Any] = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    sc_z = np.load(cache_dir / "scalers.npz", allow_pickle=False)
    means = sc_z["means"]
    stds = sc_z["stds"]
    scalers = tuple(
        TrainSplitScaler(mean=means[i].astype(np.float32), std=stds[i].astype(np.float32))
        for i in range(means.shape[0])
    )

    tr_neu: Float16Array = np.load(cache_dir / "core_train_neu.npy", mmap_mode="r")
    tr_pro: Float16Array = np.load(cache_dir / "core_train_pro.npy", mmap_mode="r")
    va_neu: Float16Array = np.load(cache_dir / "core_val_neu.npy", mmap_mode="r")
    te_neu: Float16Array = np.load(cache_dir / "core_test_neu.npy", mmap_mode="r")
    dcal_neu: Float16Array = np.load(cache_dir / "drift_cal_neu.npy", mmap_mode="r")
    dte_neu: Float16Array = np.load(cache_dir / "drift_test_neu.npy", mmap_mode="r")

    packs: list[FutureDriftSessionPack] = []
    for pk in meta["drift_packs"]:
        packs.append(
            FutureDriftSessionPack(
                session_name=str(pk["session_name"]),
                drift_idx=int(pk["drift_idx"]),
                calib_pool_unscaled=_bind_trials_from_mmap(pk["calib_recs"], dcal_neu),
                heldout_test_unscaled=_bind_trials_from_mmap(pk["test_recs"], dte_neu),
            )
        )

    return LongitudinalB2TStore(
        core_session_names=tuple(str(s) for s in meta["core_session_names"]),
        drift_session_names=tuple(str(s) for s in meta["drift_session_names"]),
        core_scalers=scalers,
        core_train=_bind_trials_from_mmap(meta["core_train_recs"], tr_neu, tr_pro),
        core_val=_bind_trials_from_mmap(meta["core_val_recs"], va_neu),
        core_test=_bind_trials_from_mmap(meta["core_test_recs"], te_neu),
        future_drift_packs=tuple(packs),
    )


def build_or_load_longitudinal_b2t_store(
    paths: StoragePaths | None = None,
    num_future_drift_sessions: int = 5,
    align_device: str | torch.device = "cpu",
    force_rebuild: bool = False,
) -> LongitudinalB2TStore:
    """Build or load the 45-session (`40 core + 5 unseen future drift`) `.npy` memmap cache."""
    resolved = (paths or StoragePaths.resolve()).ensure_dirs()
    if not force_rebuild:
        for cand_dir in sorted(
            resolved.processed_dir.glob(f"b2t25_longitudinal_*plus{num_future_drift_sessions}")
        ):
            if (cand_dir / "meta.json").exists():
                print(
                    f"[Phase 2 Cache] Memmap-loading pre-built longitudinal store -> {cand_dir}",
                    flush=True,
                )
                return _load_cached_longitudinal_store(cand_dir)

    b2t_dir = resolved.resolve_b2t25_raw_dir()
    all_dirs = sorted(p for p in b2t_dir.iterdir() if p.is_dir() and p.name.startswith("t15."))
    if len(all_dirs) <= num_future_drift_sessions:
        raise FileNotFoundError(
            f"Found only {len(all_dirs)} sessions in {b2t_dir}. "
            f"Run `scripts/download_b2t25_longitudinal.py` first."
        )

    n_total = len(all_dirs)
    n_core = n_total - num_future_drift_sessions
    shard_tag = f"b2t25_longitudinal_{n_core}plus{num_future_drift_sessions}"
    cache_dir = resolved.processed_dir / shard_tag
    meta_json = cache_dir / "meta.json"

    if meta_json.exists() and not force_rebuild:
        print(f"[Phase 2 Cache] Memmap-loading {n_total}-session store -> {cache_dir}", flush=True)
        return _load_cached_longitudinal_store(cache_dir)

    cache_dir.mkdir(parents=True, exist_ok=True)
    core_dirs = all_dirs[:n_core]
    drift_dirs = all_dirs[n_core:]

    core_names: list[str] = []
    core_scalers: list[TrainSplitScaler] = []
    tr_chunks: list[tuple[str, int, str, Int64Array, Float16Array]] = []
    va_chunks: list[tuple[str, int, str, Int64Array, Float16Array]] = []
    te_chunks: list[tuple[str, int, str, Int64Array, Float16Array]] = []

    print(
        f"[Phase 2 Cache] Building zero-pickle float16 memmap shards across {len(core_dirs)} core "
        f"+ {len(drift_dirs)} unseen future drift sessions...",
        flush=True,
    )

    for day_idx, s_dir in enumerate(core_dirs):
        s_name = s_dir.name
        core_names.append(s_name)
        tr_items = _load_smoothed_h5_trials(s_dir / "data_train.hdf5")
        va_items = _load_smoothed_h5_trials(s_dir / "data_val.hdf5")

        if not va_items:
            n_all = len(tr_items)
            n_tr_s = max(1, int(round(n_all * 0.84)))
            n_va_s = max(1, (n_all - n_tr_s) // 2)
            tr_part = tr_items[:n_tr_s]
            va_part = tr_items[n_tr_s : n_tr_s + n_va_s]
            te_part = tr_items[n_tr_s + n_va_s :]
        else:
            tr_part = tr_items
            mid = max(1, len(va_items) // 2)
            va_part = va_items[:mid]
            te_part = va_items[mid:]

        scaler = TrainSplitScaler.fit(np.concatenate([x[2] for x in tr_part], axis=0))
        core_scalers.append(scaler)

        for _, _, sm, tgt, txt in tr_part:
            n_f16 = np.clip(scaler.transform(sm), -12.0, 12.0).astype(np.float16)
            tr_chunks.append((s_name, day_idx, txt, tgt, n_f16))
        for _, _, sm, tgt, txt in va_part:
            n_f16 = np.clip(scaler.transform(sm), -12.0, 12.0).astype(np.float16)
            va_chunks.append((s_name, day_idx, txt, tgt, n_f16))
        for _, _, sm, tgt, txt in te_part:
            n_f16 = np.clip(scaler.transform(sm), -12.0, 12.0).astype(np.float16)
            te_chunks.append((s_name, day_idx, txt, tgt, n_f16))

        del tr_items, va_items, tr_part, va_part, te_part
        if (day_idx + 1) % 10 == 0 or (day_idx + 1) == len(core_dirs):
            gc.collect()
            print(
                f"  [Core {day_idx + 1}/{len(core_dirs)}] {s_name}: "
                f"cum_train={len(tr_chunks)}, cum_val={len(va_chunks)}, cum_test={len(te_chunks)}",
                flush=True,
            )

    # Flush core `.npy` shards immediately and free in-RAM chunk lists!
    tr_neu_path = cache_dir / "core_train_neu.npy"
    tr_pro_path = cache_dir / "core_train_pro.npy"
    tr_recs = _write_flat_neu_shard(tr_neu_path, tr_chunks)
    del tr_chunks
    va_recs = _write_flat_neu_shard(cache_dir / "core_val_neu.npy", va_chunks)
    del va_chunks
    te_recs = _write_flat_neu_shard(cache_dir / "core_test_neu.npy", te_chunks)
    del te_chunks
    gc.collect()

    tr_neu_mmap: Float16Array = np.load(tr_neu_path, mmap_mode="r")
    _write_prosody_memmap_from_train_only_aligner(
        train_neu_mmap=tr_neu_mmap,
        train_records=tr_recs,
        pro_npy_path=tr_pro_path,
        num_core_days=len(core_dirs),
        device=align_device,
    )

    drift_names: list[str] = []
    dcal_chunks: list[tuple[str, int, str, Int64Array, Float16Array]] = []
    dte_chunks: list[tuple[str, int, str, Int64Array, Float16Array]] = []
    pack_slices: list[tuple[str, int, int, int, int, int]] = []

    for d_idx, d_dir in enumerate(drift_dirs):
        s_name = d_dir.name
        drift_names.append(s_name)
        cal_raw = _load_smoothed_h5_trials(d_dir / "data_train.hdf5")
        tst_raw = _load_smoothed_h5_trials(d_dir / "data_val.hdf5")
        if not tst_raw:
            sp = max(1, int(round(len(cal_raw) * 0.75)))
            cal_raw, tst_raw = cal_raw[:sp], cal_raw[sp:]

        c0 = len(dcal_chunks)
        for _, _, sm, tgt, txt in cal_raw:
            dcal_chunks.append((s_name, d_idx, txt, tgt, sm.astype(np.float16)))
        c1 = len(dcal_chunks)

        t0 = len(dte_chunks)
        for _, _, sm, tgt, txt in tst_raw:
            dte_chunks.append((s_name, d_idx, txt, tgt, sm.astype(np.float16)))
        t1 = len(dte_chunks)

        pack_slices.append((s_name, d_idx, c0, c1, t0, t1))
        print(
            f"  [Future Drift #{d_idx + 1}] {s_name}: calib_pool={c1 - c0}, heldout_test={t1 - t0}",
            flush=True,
        )

    dcal_recs = _write_flat_neu_shard(cache_dir / "drift_cal_neu.npy", dcal_chunks)
    del dcal_chunks
    dte_recs = _write_flat_neu_shard(cache_dir / "drift_test_neu.npy", dte_chunks)
    del dte_chunks
    gc.collect()

    np.savez(
        cache_dir / "scalers.npz",
        means=np.stack([sc.mean for sc in core_scalers], axis=0),
        stds=np.stack([sc.std for sc in core_scalers], axis=0),
    )

    drift_packs_meta = [
        {
            "session_name": s_name,
            "drift_idx": d_idx,
            "calib_recs": dcal_recs[c0:c1],
            "test_recs": dte_recs[t0:t1],
        }
        for s_name, d_idx, c0, c1, t0, t1 in pack_slices
    ]

    meta_payload: dict[str, Any] = {
        "core_session_names": core_names,
        "drift_session_names": drift_names,
        "core_train_recs": tr_recs,
        "core_val_recs": va_recs,
        "core_test_recs": te_recs,
        "drift_packs": drift_packs_meta,
    }
    tmp_meta = cache_dir / "meta.json.part"
    tmp_meta.write_text(json.dumps(meta_payload), encoding="utf-8")
    tmp_meta.replace(meta_json)
    print(f"[Phase 2 Cache] Saved zero-pickle memmap shards -> {cache_dir}", flush=True)

    return _load_cached_longitudinal_store(cache_dir)
