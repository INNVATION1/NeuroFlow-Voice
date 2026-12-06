"""Zero-Pickle `50 Hz` (`20 ms`) Multi-Participant Inner Speech & Locked-In Store (`v7`).

Unifies Dryad `10.5061/dryad.gf1vhhn1j` (Kunz et al., *Cell* 2025: `T12, T15, T16, T17`) across:
  1. `sentenceData`: Attempted overt vs. pure inner speech sentences (`50`-word & `125k`-word);
  2. `chittychittybangbang`: Instructed-delay inner speech with `*`-cued mental password;
  3. `conjunctiveCounting` & `seqRecallVerbalMemory`: Non-communicative private cognitive tasks;
  4. `isolatedVerbalBehaviors` & `interleavedVerbalBehaviors`: 7-word + rest controlled comparisons
     across `T12` (`Area 6v` + `Area 44` Broca), `T15`, `T16`, and `T17` (**longstanding anarthria
     & complete locked-in syndrome**).

Channel & Clock Conventions:
  - Features are always concatenated as **`[spikePow, binnedTX]`** (`2 * F` dims) so `T15` (`512D`)
    matches `v5/v6` `[SBP, TC]` channel ordering directly!
  - Any `10 ms` (`binSize == 10`) recordings are causally pair-averaged onto the unified `20 ms`
    (`50 Hz`) clock (`exact multiple of 4 frames` for `12.5 Hz` patch compatibility).
  - All scalers are fitted **100% on chronological `train` splits** (`0.0` test/eval leakage).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from neuroflow.config import StoragePaths
from neuroflow.dsp import TrainSplitScaler
from neuroflow.sappi import B2T_SIL_ID, sentence_to_b2t_phoneme_ids
from neuroflow.v4_b2v.b2v25_store import _load_mat_any

Float16Array = npt.NDArray[np.float16]
Float32Array = npt.NDArray[np.float32]
Int64Array = npt.NDArray[np.int64]

BehaviorRegime = Literal[
    "attempted_overt",
    "inner_speech",
    "password_cued_inner",
    "private_cognitive",
    "lis_attempted",
    "lis_inner",
]

PASSWORD_PHRASE = "chitty chitty bang bang"


def passphrase_to_b2t_phoneme_ids(phrase: str = PASSWORD_PHRASE) -> tuple[int, ...]:
    """Convert arbitrary passphrase (including `'chitty chitty bang bang'`) to B2T phoneme IDs."""
    from neuroflow.sappi.lexicon_p2g import PHONEME_STR_TO_B2T_ID

    custom_lex: dict[str, tuple[str, ...]] = {
        "chitty": ("CH", "IH", "T", "IY"),
        "bang": ("B", "AE", "NG"),
        "lock": ("L", "AA", "K"),
        "voice": ("V", "OY", "S"),
        "unlock": ("AH", "N", "L", "AA", "K"),
    }
    words = [re.sub(r"[^a-z']+", "", w.lower()) for w in phrase.split()]
    words = [w for w in words if w]
    out: list[int] = []
    for idx, w in enumerate(words):
        if w in custom_lex:
            out.extend(PHONEME_STR_TO_B2T_ID[p] for p in custom_lex[w])
        else:
            parsed = sentence_to_b2t_phoneme_ids(w)
            if parsed is not None:
                out.extend(p for p in parsed[0] if p != B2T_SIL_ID)
        if idx < len(words) - 1:
            out.append(B2T_SIL_ID)
    return tuple(out) if out else (8, 17, 33, 19)


DEFAULT_PASSWORD_B2T_PHONEMES: tuple[int, ...] = passphrase_to_b2t_phoneme_ids(PASSWORD_PHRASE)


@dataclass(frozen=True, slots=True)
class CorticalArrayMap:
    """Per-participant Utah array parcellation (`Area 6v`, `Area 44` Broca, etc.)."""

    participant: str
    num_electrodes: int
    array_names: tuple[str, ...]
    # 0-based electrode indices (`0 .. F-1`) for each array; mirrored at `+F` in `[SBP, TC]`
    array_indices_0based: tuple[tuple[int, ...], ...]
    has_explicit_parcellation: bool = False

    def feature_indices_for_region(self, region_substr: str) -> Int64Array:
        """Return 0-based `[SBP, TC]` column indices matching `region_substr` (`'6v'`, `'44'`)."""
        elec: list[int] = []
        sub_low = region_substr.lower()
        for nm, idxs in zip(self.array_names, self.array_indices_0based, strict=True):
            if sub_low in nm.lower():
                elec.extend(idxs)
        if not elec:
            return np.zeros((0,), dtype=np.int64)
        e_arr = np.asarray(sorted(set(elec)), dtype=np.int64)
        return np.concatenate([e_arr, e_arr + self.num_electrodes], axis=0)


@dataclass(slots=True)
class InnerPrivacyTrial:
    """Single zero-pickle `50 Hz` (`20 ms`) intracortical trial across `T12, T15, T16, T17`."""

    participant: str  # "t12" | "t15" | "t16" | "t17"
    session_tag: str
    folder_kind: str
    regime: BehaviorRegime
    split: Literal["train", "val", "test"]
    has_mental_password: bool
    cue_text: str
    cue_class_id: int  # >=0 for 7-word/cue classification tasks (`isolated` / `interleaved`)
    target_phn_ids: Int64Array
    neural_50hz_f16: Float16Array  # (T_50, 2*F) `[spikePow, binnedTX]`


@dataclass(slots=True)
class InnerPrivacyMultiPatientStore:
    """Unified multi-participant store for `NeuroFlow-Voice v7` (`V7-M1..M4`)."""

    participants: tuple[str, ...]
    array_maps: dict[str, CorticalArrayMap]
    scalers: dict[str, TrainSplitScaler]
    trials: list[InnerPrivacyTrial]

    def filter_trials(
        self,
        *,
        participant: str | None = None,
        folder_kind: str | None = None,
        regime: BehaviorRegime | None = None,
        split: Literal["train", "val", "test"] | None = None,
    ) -> list[InnerPrivacyTrial]:
        out: list[InnerPrivacyTrial] = []
        for tr in self.trials:
            if participant is not None and tr.participant != participant:
                continue
            if folder_kind is not None and tr.folder_kind != folder_kind:
                continue
            if regime is not None and tr.regime != regime:
                continue
            if split is not None and tr.split != split:
                continue
            out.append(tr)
        return out


def _unwrap_str_array(raw: Any, n_expected: int) -> list[str]:
    if raw is None:
        return [""] * n_expected
    arr = np.asarray(raw).reshape(-1)
    res: list[str] = []
    for item in arr[:n_expected]:
        val = item
        while isinstance(val, np.ndarray) and val.size > 0:
            if val.dtype.kind in ("U", "S"):
                val = "".join(val.reshape(-1).tolist())
                break
            val = val.reshape(-1)[0]
        res.append(str(val).strip() if not isinstance(val, np.ndarray) else "")
    while len(res) < n_expected:
        res.append("")
    return res


def _parse_array_parcellation(
    mat: dict[str, Any], participant: str, num_electrodes: int
) -> CorticalArrayMap:
    raw_sets = mat.get("chanSets")
    raw_names = mat.get("chanSetNames")
    names: list[str] = []
    idx_tuples: list[tuple[int, ...]] = []

    if raw_sets is not None and raw_names is not None:
        arr_s = np.asarray(raw_sets)
        name_list = _unwrap_str_array(raw_names, max(1, arr_s.size))
        if arr_s.dtype == object:
            flat_s = arr_s.reshape(-1)
            for k in range(flat_s.size):
                inds = np.asarray(flat_s[k], dtype=np.int64).reshape(-1) - 1
                inds = inds[(inds >= 0) & (inds < num_electrodes)]
                if inds.size > 0:
                    idx_tuples.append(tuple(int(x) for x in inds.tolist()))
                    names.append(name_list[k] if k < len(name_list) else f"arr_{k}")
        elif arr_s.ndim == 2:
            for k in range(arr_s.shape[0]):
                inds = np.asarray(arr_s[k], dtype=np.int64).reshape(-1) - 1
                inds = inds[(inds >= 0) & (inds < num_electrodes)]
                if inds.size > 0:
                    idx_tuples.append(tuple(int(x) for x in inds.tolist()))
                    names.append(name_list[k] if k < len(name_list) else f"arr_{k}")

    is_explicit = bool(idx_tuples)
    if not idx_tuples:
        if participant == "t12" and num_electrodes >= 2:
            half = num_electrodes // 2
            idx_tuples = [tuple(range(0, half)), tuple(range(half, num_electrodes))]
            names = ["6v", "44"]
        else:
            n_arr = max(1, (num_electrodes + 63) // 64)
            for k in range(n_arr):
                s0 = k * 64
                s1 = min(num_electrodes, (k + 1) * 64)
                idx_tuples.append(tuple(range(s0, s1)))
                names.append(f"6v_{k}")

    return CorticalArrayMap(
        participant=participant,
        num_electrodes=num_electrodes,
        array_names=tuple(names),
        array_indices_0based=tuple(idx_tuples),
        has_explicit_parcellation=is_explicit,
    )


def _to_50hz_multiple_of_4(sbp_tf: Float32Array, tx_tf: Float32Array, bin_ms: int) -> Float32Array:
    """Combine `[spikePow, binnedTX]` and resample `10 ms -> 20 ms` (`50 Hz`) if needed."""
    t_raw = min(int(sbp_tf.shape[0]), int(tx_tf.shape[0]))
    feat = np.concatenate([sbp_tf[:t_raw], tx_tf[:t_raw]], axis=-1).astype(np.float32)
    feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
    if bin_ms == 10:
        n2 = (t_raw // 2) * 2
        if n2 < 8:
            return np.zeros((0, feat.shape[1]), dtype=np.float32)
        feat = 0.5 * (feat[0:n2:2] + feat[1:n2:2])
    n4 = (int(feat.shape[0]) // 4) * 4
    if n4 < 8:
        return np.zeros((0, feat.shape[1]), dtype=np.float32)
    return feat[:n4]


def _extract_session_day_key(fname: str, participant: str) -> str:
    """Extract canonical `(participant, YYYY.MM.DD)` day key so same-day train/eval share scaler."""
    m_day = re.search(r"(\d{4}\.\d{2}\.\d{2})", fname)
    if m_day:
        return f"{participant}.{m_day.group(1)}"
    stem_base = re.sub(r"_(eval|train|test)$", "", Path(fname).stem.lower())
    return f"{participant}.{stem_base}"


def _extract_trials_from_kunz_mat(
    mat_path: Path, folder_kind: str
) -> tuple[str, CorticalArrayMap | None, list[dict[str, Any]]]:
    """Parse one Kunz et al. (*Cell* 2025) `.mat` file into standardized `50 Hz` trial dicts."""
    fname = mat_path.name
    m_sub = re.match(r"(t\d+)", fname.lower())
    participant = m_sub.group(1) if m_sub else "t15"
    session_day = _extract_session_day_key(fname, participant)
    is_explicit_eval = fname.lower().endswith("_eval.mat")

    mat = _load_mat_any(mat_path)
    bin_raw = mat.get("binSize", 20)
    bin_ms = int(np.asarray(bin_raw).reshape(-1)[0]) if np.asarray(bin_raw).size > 0 else 20

    sbp_full = np.asarray(mat["spikePow"], dtype=np.float32) if "spikePow" in mat else None
    tx_full = np.asarray(mat["binnedTX"], dtype=np.float32) if "binnedTX" in mat else None
    if sbp_full is None or tx_full is None or sbp_full.ndim != 2:
        return participant, None, []

    n_elec = int(sbp_full.shape[1])
    arr_map = _parse_array_parcellation(mat, participant, n_elec)
    epochs_raw = mat.get("goTrialEpochs")
    if epochs_raw is None:
        return participant, arr_map, []
    epochs = np.asarray(epochs_raw, dtype=np.int64)
    if epochs.ndim == 1 and epochs.size == 2:
        epochs = epochs.reshape(1, 2)
    n_trials = int(epochs.shape[0])

    # Determine trial cues / sentence prompts
    sent_texts: list[str]
    cue_ids = np.full((n_trials,), -1, dtype=np.int64)
    if "sentenceText" in mat:
        sent_texts = _unwrap_str_array(mat["sentenceText"], n_trials)
    elif "trialCues" in mat and "cueList" in mat:
        tc_idx = np.asarray(mat["trialCues"], dtype=np.int64).reshape(-1)
        c_list = _unwrap_str_array(mat["cueList"], 128)
        c_list = [c for c in c_list if c] or ["rest"]
        sent_texts = []
        for i in range(n_trials):
            cid = int(tc_idx[i]) - 1 if i < tc_idx.size else 0
            cid = max(0, min(len(c_list) - 1, cid))
            cue_ids[i] = cid
            sent_texts.append(c_list[cid])
    else:
        sent_texts = [""] * n_trials

    pwd_phn = list(passphrase_to_b2t_phoneme_ids(PASSWORD_PHRASE))
    low_name = fname.lower()
    raw_items: list[dict[str, Any]] = []

    for i in range(n_trials):
        # `goTrialEpochs` uses 1-based inclusive MATLAB indexing into `spikePow` / `binnedTX`
        s0 = max(0, int(epochs[i, 0]) - 1)
        s1 = min(int(sbp_full.shape[0]), int(epochs[i, 1]))
        if s1 - s0 < 8:
            continue
        x50 = _to_50hz_multiple_of_4(sbp_full[s0:s1], tx_full[s0:s1], bin_ms=bin_ms)
        if x50.shape[0] < 8:
            continue

        raw_txt = sent_texts[i].strip()
        has_pwd = False
        clean_txt = raw_txt

        if folder_kind == "chittychittybangbang":
            if raw_txt.startswith("*"):
                has_pwd = True
                clean_txt = raw_txt.lstrip("*").strip()
            regime: BehaviorRegime = "password_cued_inner" if has_pwd else "inner_speech"
        elif folder_kind in ("conjunctiveCounting", "seqRecallVerbalMemory"):
            regime = "private_cognitive"
        elif participant == "t17":
            if (
                "imagined" in low_name
                or "inner" in low_name
                or ("interleaved" in low_name and "imagined" in raw_txt.lower())
            ):
                regime = "lis_inner"
            else:
                regime = "lis_attempted"
        else:
            if "imagined" in low_name or "inner" in low_name or "imagined" in raw_txt.lower():
                regime = "inner_speech"
            elif "listening" in low_name or "reading" in low_name or "listen" in raw_txt.lower():
                regime = "private_cognitive"
            else:
                regime = "attempted_overt"

        # Strip behavior prefix tags from interleaved cues (`"[Imagined] choice"` -> `"choice"`)
        clean_for_phn = re.sub(r"\[[^\]]*\]", " ", clean_txt)
        clean_for_phn = re.sub(
            r"^(attempted|imagined|listening|reading|mouthed)\s*[:\-]?\s*",
            "",
            clean_for_phn,
            flags=re.IGNORECASE,
        ).strip()
        if clean_for_phn.lower() in ("do nothing", "rest", "nothing", ""):
            phn_list = [B2T_SIL_ID]
        else:
            parsed = sentence_to_b2t_phoneme_ids(clean_for_phn)
            phn_list = list(parsed[0]) if parsed is not None else [B2T_SIL_ID]
        if has_pwd:
            phn_list = [*pwd_phn, B2T_SIL_ID, *phn_list]

        raw_items.append(
            {
                "participant": participant,
                "session_day": session_day,
                "session_tag": mat_path.stem,
                "folder_kind": folder_kind,
                "regime": regime,
                "is_explicit_eval": is_explicit_eval,
                "has_mental_password": has_pwd,
                "cue_text": clean_txt,
                "cue_class_id": int(cue_ids[i]),
                "phn_ids": np.asarray(phn_list, dtype=np.int64),
                "x50": x50,
            }
        )

    return participant, arr_map, raw_items


def build_or_load_v7_inner_lis_store(
    raw_root: Path | None = None,
    paths: StoragePaths | None = None,
    force_rebuild: bool = False,
) -> InnerPrivacyMultiPatientStore:
    """Build or reload zero-pickle `open_memmap` shards across `T12, T15, T16, T17`."""
    resolved = (paths or StoragePaths.resolve()).ensure_dirs()
    src_root = raw_root if raw_root is not None else (resolved.raw_dir / "kunz_2025_inner_speech")
    cache_dir = resolved.processed_dir / "v7_inner_lis_multipatient"
    meta_path = cache_dir / "v7_store_manifest.json"

    if meta_path.exists() and not force_rebuild:
        return _reload_v7_memmap_store(cache_dir, meta_path)

    mat_paths = sorted(p for p in src_root.rglob("*.mat") if not p.name.startswith("._"))
    if not mat_paths:
        raise FileNotFoundError(
            f"No `.mat` files found under {src_root}. Run `scripts/download_v7_inner_datasets.py`."
        )

    array_maps: dict[str, CorticalArrayMap] = {}
    all_raw: list[dict[str, Any]] = []
    train_by_day_dim: dict[str, list[Float32Array]] = {}
    train_by_part_dim: dict[str, list[Float32Array]] = {}

    for mp in mat_paths:
        folder_kind = mp.parent.name
        part, amap, items = _extract_trials_from_kunz_mat(mp, folder_kind)
        if amap is not None and (
            part not in array_maps
            or (amap.has_explicit_parcellation and not array_maps[part].has_explicit_parcellation)
            or (
                amap.has_explicit_parcellation
                and len(amap.array_names) > len(array_maps[part].array_names)
            )
        ):
            array_maps[part] = amap
        if not items:
            continue

        if items[0]["is_explicit_eval"]:
            for it in items:
                it["split"] = "test"
                all_raw.append(it)
            continue

        # Strict chronological split with 1-trial dead-zone buffer around split boundaries
        n_t = len(items)
        n_tr = max(2, int(round(n_t * 0.72)))
        n_va = max(1, int(round(n_t * 0.12)))
        for idx, it in enumerate(items):
            if idx < n_tr:
                it["split"] = "train"
                d_cur = int(it["x50"].shape[1])
                dkey = f"{it['session_day']}_{d_cur}"
                pkey = f"{part}_{d_cur}"
                train_by_day_dim.setdefault(dkey, []).append(it["x50"])
                train_by_part_dim.setdefault(pkey, []).append(it["x50"])
                all_raw.append(it)
            elif idx == n_tr and n_t >= 8:
                continue  # dead-zone guard
            elif idx < n_tr + 1 + n_va:
                it["split"] = "val"
                all_raw.append(it)
            elif idx == n_tr + 1 + n_va and n_t >= 10:
                continue  # dead-zone guard
            else:
                it["split"] = "test"
                all_raw.append(it)

    if not all_raw:
        raise RuntimeError(f"Parsed 0 valid trials from {src_root}.")

    scalers: dict[str, TrainSplitScaler] = {}
    for skey, arrs in train_by_part_dim.items():
        scalers[skey] = TrainSplitScaler.fit(np.concatenate(arrs, axis=0))
    for dkey, arrs in train_by_day_dim.items():
        scalers[dkey] = TrainSplitScaler.fit(np.concatenate(arrs, axis=0))

    # Group memmap files by feature width `D` (e.g. `512` for 256-ch vs `256` for 128-ch arrays)
    cache_dir.mkdir(parents=True, exist_ok=True)
    by_dim: dict[int, list[dict[str, Any]]] = {}
    for it in all_raw:
        d_feat = int(it["x50"].shape[1])
        by_dim.setdefault(d_feat, []).append(it)

    manifest_trials: list[dict[str, Any]] = []
    tot_phn = sum(int(it["phn_ids"].shape[0]) for it in all_raw)
    mm_phn = np.lib.format.open_memmap(
        cache_dir / "all_target_phn_ids.npy",
        mode="w+",
        dtype=np.int64,
        shape=(max(1, tot_phn),),
    )
    c_phn = 0

    for d_feat, d_items in sorted(by_dim.items()):
        tot_50 = sum(int(it["x50"].shape[0]) for it in d_items)
        mm_neu = np.lib.format.open_memmap(
            cache_dir / f"neural_50hz_d{d_feat}.npy",
            mode="w+",
            dtype=np.float16,
            shape=(max(1, tot_50), d_feat),
        )
        c_50 = 0
        for it in d_items:
            dkey = f"{it['session_day']}_{d_feat}"
            pkey = f"{it['participant']}_{d_feat}"
            sc = scalers.get(dkey) or scalers.get(pkey)
            x_norm = sc.transform(it["x50"]) if sc is not None else it["x50"]
            x_f16 = np.clip(x_norm, -10.0, 10.0).astype(np.float16)
            l50 = int(x_f16.shape[0])
            pids = it["phn_ids"]
            lp = int(pids.shape[0])
            mm_neu[c_50 : c_50 + l50] = x_f16
            mm_phn[c_phn : c_phn + lp] = pids

            manifest_trials.append(
                {
                    "participant": it["participant"],
                    "session_tag": it["session_tag"],
                    "folder_kind": it["folder_kind"],
                    "regime": it["regime"],
                    "split": it["split"],
                    "has_mental_password": bool(it["has_mental_password"]),
                    "cue_text": it["cue_text"],
                    "cue_class_id": int(it["cue_class_id"]),
                    "feat_dim": d_feat,
                    "off_50": c_50,
                    "len_50": l50,
                    "off_phn": c_phn,
                    "len_phn": lp,
                }
            )
            c_50 += l50
            c_phn += lp
        mm_neu.flush()
    mm_phn.flush()

    meta = {
        "participants": sorted({it["participant"] for it in manifest_trials}),
        "array_maps": {
            k: {
                "participant": v.participant,
                "num_electrodes": v.num_electrodes,
                "array_names": list(v.array_names),
                "array_indices_0based": [list(x) for x in v.array_indices_0based],
                "has_explicit_parcellation": bool(v.has_explicit_parcellation),
            }
            for k, v in sorted(array_maps.items())
        },
        "scalers": {
            k: {"mean": v.mean.tolist(), "std": v.std.tolist()} for k, v in sorted(scalers.items())
        },
        "dims": sorted(by_dim.keys()),
        "trials": manifest_trials,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return _reload_v7_memmap_store(cache_dir, meta_path)


def _reload_v7_memmap_store(cache_dir: Path, meta_path: Path) -> InnerPrivacyMultiPatientStore:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    array_maps = {
        k: CorticalArrayMap(
            participant=str(v["participant"]),
            num_electrodes=int(v["num_electrodes"]),
            array_names=tuple(str(x) for x in v["array_names"]),
            array_indices_0based=tuple(
                tuple(int(i) for i in row) for row in v["array_indices_0based"]
            ),
            has_explicit_parcellation=bool(v.get("has_explicit_parcellation", False)),
        )
        for k, v in meta["array_maps"].items()
    }
    scalers = {
        k: TrainSplitScaler(
            mean=np.asarray(v["mean"], dtype=np.float32),
            std=np.asarray(v["std"], dtype=np.float32),
        )
        for k, v in meta["scalers"].items()
    }
    mm_phn = np.load(cache_dir / "all_target_phn_ids.npy", mmap_mode="r")
    mm_by_dim = {
        int(d): np.load(cache_dir / f"neural_50hz_d{int(d)}.npy", mmap_mode="r")
        for d in meta["dims"]
    }

    trials: list[InnerPrivacyTrial] = []
    for it in meta["trials"]:
        d_feat = int(it["feat_dim"])
        o50, l50 = int(it["off_50"]), int(it["len_50"])
        op, lp = int(it["off_phn"]), int(it["len_phn"])
        trials.append(
            InnerPrivacyTrial(
                participant=str(it["participant"]),
                session_tag=str(it["session_tag"]),
                folder_kind=str(it["folder_kind"]),
                regime=it["regime"],
                split=it["split"],
                has_mental_password=bool(it["has_mental_password"]),
                cue_text=str(it["cue_text"]),
                cue_class_id=int(it["cue_class_id"]),
                target_phn_ids=mm_phn[op : op + lp],
                neural_50hz_f16=mm_by_dim[d_feat][o50 : o50 + l50],
            )
        )
    return InnerPrivacyMultiPatientStore(
        participants=tuple(str(p) for p in meta["participants"]),
        array_maps=array_maps,
        scalers=scalers,
        trials=trials,
    )
