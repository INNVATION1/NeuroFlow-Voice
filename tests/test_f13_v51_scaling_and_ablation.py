"""Unit tests for Stage M2 Multi-Cohort Expansion & 2D Physical Electrode Pitch Subsampling (`F13`).

Verifies hard invariants without external downloads:
  1. `subsample_ieeg_suite_spatial_pitch` across `grid_stride in (1, 2, 3)` (`4 / 8 / 12 mm`) on
     `256-ch` (`Bouchard` `16x16`) and `128-ch` (`Angrick` `2 x 8x8`) `IEEGDatasetSuite`s:
       - exact raw channel counts (`256 -> 64 -> 36` and `128 -> 32 -> 18`),
       - exact `student_coords_n4.shape[0] == causal_50hz_f16.shape[1]`,
       - finite 3D MNI coordinates & preserved `[0, 1, 2]` subband IDs,
       - untouched `val/test` trial metadata & zero cross-split statistic leakage,
       - compatibility with `CausalDistilledIEEGStudent.forward_batch` & `forward_step`;
  2. `download_angrick2025_osf` task-specific sentinel validation so adding `"SyllableRepetition"`
     to an existing `50words` directory downloads missing task files and updates the sentinel;
  3. `build_or_load_angrick2025_syllables_suite` (`2.0 s` zero-leakage dual-track trials + syllable
     ARPAbet mapping) and `build_or_load_bouchard2013_suites` 4-subject (`EC2, EC9, GP31, GP33`)
     incremental cache reuse + `< 256` / `> 256` NWB electrode handling.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
import scipy.io
import torch

from neuroflow.config import StoragePaths
from neuroflow.dsp import TrainSplitScaler, build_seeg_bipolar_pairs
from neuroflow.sappi.lexicon_p2g import PHONEME_STR_TO_B2T_ID
from neuroflow.ubm_ieeg.causal_distill_student import (
    CausalDistilledIEEGStudent,
    CausalStudentConfig,
)
from neuroflow.ubm_ieeg.datasets_ieeg import (
    ALL_BOUCHARD_IDS,
    UBM_POSITION_FACTOR_MM_TO_SCALED_M,
    IEEGDatasetSuite,
    IEEGSpeechTrial,
    _build_angrick_128ch_anatomical_coords,
    _build_bipolar_coords_from_xyz_mm,
    _save_suite_cache,
    build_or_load_angrick2025_syllables_suite,
    build_or_load_bouchard2013_suites,
    download_angrick2025_osf,
    english_text_to_b2t_phonemes,
    subsample_ieeg_suite_spatial_pitch,
)


def _make_synthetic_suite(
    *,
    suite_name: str,
    dataset: str,
    subject_id: str,
    n_raw: int,
    seed: int = 7,
) -> IEEGDatasetSuite:
    rng = np.random.default_rng(seed)
    if n_raw == 128:
        _names, ubm_pos, stu_coords = _build_angrick_128ch_anatomical_coords()
    elif n_raw == 256:
        xyz_mm = np.zeros((256, 3), dtype=np.float32)
        for c in range(256):
            r, col = c // 16, c % 16
            xyz_mm[c] = (-52.0, -30.0 + float(r) * 4.0, 10.0 + float(col) * 4.0)
        ubm_pos = (xyz_mm * UBM_POSITION_FACTOR_MM_TO_SCALED_M).astype(np.float32)
        bip = build_seeg_bipolar_pairs(tuple(f"G{i + 1}" for i in range(256)))
        stu_coords = _build_bipolar_coords_from_xyz_mm(xyz_mm, bip)
    else:
        xyz_mm = rng.uniform(-55.0, 55.0, size=(n_raw, 3)).astype(np.float32)
        ubm_pos = (xyz_mm * UBM_POSITION_FACTOR_MM_TO_SCALED_M).astype(np.float32)
        bip = build_seeg_bipolar_pairs(tuple(f"S{i // 10 + 1}C{i % 10 + 1}" for i in range(n_raw)))
        if not bip:
            bip = build_seeg_bipolar_pairs(tuple(f"G{i + 1}" for i in range(n_raw)))
        stu_coords = _build_bipolar_coords_from_xyz_mm(xyz_mm, bip)

    n_causal = int(stu_coords.shape[0])
    ch_valid = np.ones((n_raw,), dtype=np.bool_)
    ch_valid[-1] = False

    def _mk_trial(tid: str, split: str, word: str, cv_frame: int) -> IEEGSpeechTrial:
        return IEEGSpeechTrial(
            trial_id=tid,
            dataset=dataset,
            subject_id=subject_id,
            session_id="sess_01",
            split=split,
            text=word,
            phoneme_ids_ctc=english_text_to_b2t_phonemes(word),
            frame_phn_50hz=rng.integers(1, 41, size=(40,), dtype=np.int64),
            ieeg_500hz_f16=rng.standard_normal((n_raw, 400)).astype(np.float16),
            causal_50hz_f16=rng.standard_normal((40, n_causal)).astype(np.float16),
            prosody_50hz=rng.standard_normal((40, 3)).astype(np.float32),
            mel_norm_50hz_f16=rng.standard_normal((40, 100)).astype(np.float16),
            cv_transition_frame_50hz=cv_frame,
        )

    return IEEGDatasetSuite(
        suite_name=suite_name,
        dataset=dataset,
        subject_id=subject_id,
        n_raw_channels=n_raw,
        n_causal_channels=n_causal,
        ubm_channel_positions=ubm_pos,
        student_coords_n4=stu_coords,
        channel_valid_mask=ch_valid,
        train_trials=tuple(_mk_trial(f"tr_{i}", "train", "yes", 14) for i in range(4)),
        val_trials=tuple(_mk_trial(f"va_{i}", "val", "no", 16) for i in range(2)),
        test_trials=tuple(_mk_trial(f"te_{i}", "test", "go", 18) for i in range(2)),
        drift_calib_trials=(_mk_trial("dc_0", "drift_calib", "up", -1),),
        drift_eval_trials=(_mk_trial("de_0", "drift_eval", "down", -1),),
        lexicon_words=("down", "go", "no", "up", "yes"),
    )


def test_subsample_spatial_pitch_256ch_128ch_and_causal_student_compatibility() -> None:
    torch.manual_seed(13)
    stu_cfg = CausalStudentConfig(
        readin_out_features=48,
        num_latents=12,
        latent_dim=24,
        readin_heads=4,
        d_model=48,
        n_heads=4,
        n_layers=2,
        conv_kernel=5,
        patch_size=8,
        window_size=12,
        cond_dim=48,
        teacher_dim=48,
        dropout=0.0,
    )
    student = CausalDistilledIEEGStudent(stu_cfg).eval()

    bouch_256 = _make_synthetic_suite(
        suite_name="bouchard_EC2",
        dataset="Bouchard2013Functional",
        subject_id="EC2",
        n_raw=256,
        seed=101,
    )
    angrick_128 = _make_synthetic_suite(
        suite_name="angrick_50words",
        dataset="Angrick2025Real",
        subject_id="corticom_als01",
        n_raw=128,
        seed=202,
    )

    with pytest.raises(ValueError, match="grid_stride"):
        subsample_ieeg_suite_spatial_pitch(bouch_256, 4)

    expected_specs = [
        (bouch_256, {1: (256, 765), 2: (64, 192), 3: (36, 108)}),
        (angrick_128, {1: (128, 378), 2: (32, 96), 3: (18, 54)}),
    ]

    for base_suite, stride_map in expected_specs:
        for stride, (exp_raw, exp_causal) in stride_map.items():
            sub = subsample_ieeg_suite_spatial_pitch(base_suite, stride)
            if stride == 1:
                assert sub is base_suite
            assert sub.n_raw_channels == exp_raw
            assert sub.n_causal_channels == exp_causal
            assert sub.ubm_channel_positions.shape == (exp_raw, 3)
            assert sub.channel_valid_mask.shape == (exp_raw,)
            assert sub.student_coords_n4.shape == (exp_causal, 4)
            assert bool(np.all(np.isfinite(sub.ubm_channel_positions)))
            assert bool(np.all(np.isfinite(sub.student_coords_n4)))
            assert set(np.round(sub.student_coords_n4[:, 3]).astype(int).tolist()) == {0, 1, 2}

            # Verify untouched val/test trial metadata & exact feature dimensions
            for orig_split, sub_split in (
                (base_suite.train_trials, sub.train_trials),
                (base_suite.val_trials, sub.val_trials),
                (base_suite.test_trials, sub.test_trials),
                (base_suite.drift_calib_trials, sub.drift_calib_trials),
                (base_suite.drift_eval_trials, sub.drift_eval_trials),
            ):
                assert len(sub_split) == len(orig_split)
                for orig_tr, sub_tr in zip(orig_split, sub_split, strict=True):
                    assert sub_tr.trial_id == orig_tr.trial_id
                    assert sub_tr.split == orig_tr.split
                    assert sub_tr.text == orig_tr.text
                    assert sub_tr.cv_transition_frame_50hz == orig_tr.cv_transition_frame_50hz
                    assert np.array_equal(sub_tr.phoneme_ids_ctc, orig_tr.phoneme_ids_ctc)
                    assert np.array_equal(sub_tr.frame_phn_50hz, orig_tr.frame_phn_50hz)
                    assert np.array_equal(sub_tr.prosody_50hz, orig_tr.prosody_50hz)
                    assert sub_tr.ieeg_500hz_f16.shape == (exp_raw, 400)
                    assert sub_tr.causal_50hz_f16.shape == (40, exp_causal)
                    assert sub.student_coords_n4.shape[0] == sub_tr.causal_50hz_f16.shape[1]

            # Zero cross-split leakage check: perturbing val/test before subsampling leaves train
            # features bitwise identical
            shocked_val = tuple(
                IEEGSpeechTrial(
                    trial_id=tr.trial_id,
                    dataset=tr.dataset,
                    subject_id=tr.subject_id,
                    session_id=tr.session_id,
                    split=tr.split,
                    text=tr.text,
                    phoneme_ids_ctc=tr.phoneme_ids_ctc,
                    frame_phn_50hz=tr.frame_phn_50hz,
                    ieeg_500hz_f16=(tr.ieeg_500hz_f16.astype(np.float32) + 500.0).astype(
                        np.float16
                    ),
                    causal_50hz_f16=(tr.causal_50hz_f16.astype(np.float32) + 500.0).astype(
                        np.float16
                    ),
                    prosody_50hz=tr.prosody_50hz,
                    mel_norm_50hz_f16=tr.mel_norm_50hz_f16,
                    cv_transition_frame_50hz=tr.cv_transition_frame_50hz,
                )
                for tr in base_suite.val_trials
            )
            perturbed_suite = IEEGDatasetSuite(
                suite_name=base_suite.suite_name,
                dataset=base_suite.dataset,
                subject_id=base_suite.subject_id,
                n_raw_channels=base_suite.n_raw_channels,
                n_causal_channels=base_suite.n_causal_channels,
                ubm_channel_positions=base_suite.ubm_channel_positions,
                student_coords_n4=base_suite.student_coords_n4,
                channel_valid_mask=base_suite.channel_valid_mask,
                train_trials=base_suite.train_trials,
                val_trials=shocked_val,
                test_trials=base_suite.test_trials,
                lexicon_words=base_suite.lexicon_words,
            )
            sub_pert = subsample_ieeg_suite_spatial_pitch(perturbed_suite, stride)
            assert np.array_equal(
                sub.train_trials[0].causal_50hz_f16,
                sub_pert.train_trials[0].causal_50hz_f16,
            )
            assert np.array_equal(
                sub.train_trials[0].ieeg_500hz_f16,
                sub_pert.train_trials[0].ieeg_500hz_f16,
            )

            # Compatibility with CausalDistilledIEEGStudent.forward_batch & forward_step + 0 leak
            coords_t = torch.from_numpy(sub.student_coords_n4)
            x_clean = torch.from_numpy(sub.test_trials[0].causal_50hz_f16.astype(np.float32))[
                None, :20, :
            ]
            x_shock = x_clean.clone()
            x_shock[:, 10:, :] += 50.0
            with torch.no_grad():
                b_clean = student.forward_batch(x_clean, channel_coords_nc=coords_t, modality_id=1)
                b_shock = student.forward_batch(x_shock, channel_coords_nc=coords_t, modality_id=1)
                assert (
                    float(
                        (
                            b_clean.phn_logits_50hz[:, :10] - b_shock.phn_logits_50hz[:, :10]
                        ).abs().max()
                    )
                    == 0.0
                )

                state = student.init_state(batch_size=1, device="cpu")
                step_p50: list[torch.Tensor] = []
                for t_idx in range(20):
                    s_out, state = student.forward_step(
                        x_clean[:, t_idx, :], state, channel_coords_nc=coords_t, modality_id=1
                    )
                    step_p50.append(s_out.phn_logits_50hz)
                stacked_step = torch.stack(step_p50, dim=1)
                assert float((b_clean.phn_logits_50hz - stacked_step).abs().max()) < 1.0e-5

    # Generic fallback check on arbitrary non-grid 54-channel sEEG suite
    seeg_54 = _make_synthetic_suite(
        suite_name="dutch_sub-08",
        dataset="Dutch-iBIDS",
        subject_id="sub-08",
        n_raw=54,
        seed=303,
    )
    seeg_sub = subsample_ieeg_suite_spatial_pitch(seeg_54, 2)
    assert 2 <= seeg_sub.n_raw_channels < 54
    assert seeg_sub.student_coords_n4.shape == (
        seeg_sub.test_trials[0].causal_50hz_f16.shape[1],
        4,
    )


def test_download_angrick2025_osf_task_sentinel_downloads_missing_syllables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_root = tmp_path / "angrick2025_s9juc"
    (raw_root / "50words" / "2022_11_18").mkdir(parents=True, exist_ok=True)
    sentinel = raw_root / ".osf_s9juc_complete.json"
    sentinel.write_text(
        json.dumps({"num_files": 2, "tasks": ["50words"]}, indent=2) + "\n",
        encoding="utf-8",
    )

    walk_calls: list[str] = []
    downloaded_rels: list[str] = []

    def _fake_walk(api_url: str) -> list[tuple[str, str, int]]:
        walk_calls.append(api_url)
        return [
            ("50words/2022_11_18/50word_Overt_R02.mat", "https://osf.mock/50w.mat", 1024),
            (
                "SyllableRepetition/2022_11_09/SyllableRepetition_Overt.mat",
                "https://osf.mock/syl1.mat",
                2048,
            ),
            (
                "SyllableRepetition/2022_11_09/SyllableRepetition_Overt_trials.lab",
                "https://osf.mock/syl1.lab",
                256,
            ),
            (
                "SyllableRepetition/2022_11_18/SyllableRepetition_Overt.mat",
                "https://osf.mock/syl2.mat",
                2048,
            ),
        ]

    def _fake_dl(url: str, dst: Path, max_retries: int = 5) -> None:
        _ = (url, max_retries)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"mock")
        downloaded_rels.append(dst.relative_to(raw_root).as_posix())

    monkeypatch.setattr("neuroflow.ubm_ieeg.datasets_ieeg._walk_osf_folder", _fake_walk)
    monkeypatch.setattr("neuroflow.ubm_ieeg.datasets_ieeg._http_download_with_resume", _fake_dl)

    # 1. Requesting already-complete `"50words"` skips OSF walk completely
    download_angrick2025_osf(raw_root, include_tasks=("50words",))
    assert len(walk_calls) == 0

    # 2. Requesting `"50words"` + `"SyllableRepetition"` triggers OSF download ONLY for missing task
    download_angrick2025_osf(raw_root, include_tasks=("50words", "SyllableRepetition"))
    assert len(walk_calls) == 1
    assert downloaded_rels == [
        "SyllableRepetition/2022_11_09/SyllableRepetition_Overt.mat",
        "SyllableRepetition/2022_11_09/SyllableRepetition_Overt_trials.lab",
        "SyllableRepetition/2022_11_18/SyllableRepetition_Overt.mat",
    ]
    updated = json.loads(sentinel.read_text(encoding="utf-8"))
    assert updated["tasks"] == ["50words", "SyllableRepetition"]
    assert updated["num_files"] == 5

    # 3. Subsequent `"SyllableRepetition"` call hits updated sentinel without re-walking OSF
    download_angrick2025_osf(raw_root, include_tasks=("SyllableRepetition",))
    assert len(walk_calls) == 1


def _write_synthetic_angrick_syllable_mat(
    dst_mat: Path, labels: tuple[str, ...], seed: int
) -> None:
    rng = np.random.default_rng(seed)
    sfreq = 2000.0
    sec_per_trial = 2.4
    n_samp = int((len(labels) + 1) * sec_per_trial * sfreq)
    sig = rng.standard_normal((n_samp, 130)).astype(np.float32) * 15.0
    code = np.zeros((n_samp, 1), dtype=np.int16)
    for idx in range(len(labels)):
        s0 = int((0.3 + idx * sec_per_trial) * sfreq)
        s1 = s0 + int(1.6 * sfreq)
        code[s0:s1, 0] = idx + 1

    ch_names = np.array([*(f"chan{i + 1}" for i in range(128)), "ainp1", "ainp2"], dtype=object)
    stim_mat = np.empty((2, len(labels)), dtype=object)
    for idx, lbl in enumerate(labels):
        stim_mat[0, idx] = lbl
        stim_mat[1, idx] = lbl

    params: dict[str, Any] = {
        "ChannelNames": {"Value": ch_names},
        "SourceChOffset": {"NumericValue": np.zeros((130,), dtype=np.float32)},
        "SourceChGain": {"NumericValue": np.ones((130,), dtype=np.float32)},
        "SamplingRate": {"NumericValue": np.float64(sfreq)},
        "Stimuli": {"Value": stim_mat},
    }
    dst_mat.parent.mkdir(parents=True, exist_ok=True)
    scipy.io.savemat(
        str(dst_mat),
        {
            "signal": sig,
            "states": {"StimulusCode": code},
            "parameters": params,
            "bad_channels": np.array(["chan128"], dtype=object),
        },
    )


def _write_synthetic_bouchard_nwb(dst_nwb: Path, n_channels: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    sfreq = 1000.0
    n_samp = 7000  # 7.0 s
    dst_nwb.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(str(dst_nwb), "w") as hf:
        acq = hf.create_group("acquisition/ElectricalSeries")
        st = acq.create_dataset("starting_time", data=0.0)
        st.attrs["rate"] = sfreq
        acq.create_dataset("electrodes", data=np.arange(n_channels, dtype=np.int64))
        acq.create_dataset(
            "data", data=(rng.standard_normal((n_samp, n_channels)) * 2.0e-5).astype(np.float32)
        )

        tbl = hf.create_group("general/extracellular_ephys/electrodes")
        tbl.create_dataset("x", data=np.full((n_channels,), -50.0, dtype=np.float32))
        tbl.create_dataset(
            "y", data=np.linspace(-28.0, 28.0, n_channels, dtype=np.float32)
        )
        tbl.create_dataset(
            "z", data=np.linspace(12.0, 64.0, n_channels, dtype=np.float32)
        )
        bad = np.zeros((n_channels,), dtype=np.bool_)
        bad[0] = True
        tbl.create_dataset("bad", data=bad)

        tr = hf.create_group("intervals/trials")
        tr.create_dataset("condition", data=np.array([b"baa", b"gee", b"voo"]))
        tr.create_dataset("speak", data=np.array([True, True, True], dtype=np.bool_))
        tr.create_dataset("start_time", data=np.array([0.8, 2.6, 4.4], dtype=np.float64))
        tr.create_dataset("stop_time", data=np.array([1.5, 3.3, 5.1], dtype=np.float64))
        tr.create_dataset("cv_transition_time", data=np.array([1.05, 2.85, 4.65], dtype=np.float64))


def test_angrick_syllables_builder_and_bouchard_4subject_incremental_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert ALL_BOUCHARD_IDS == ("EC2", "EC9", "GP31", "GP33")
    paths = StoragePaths(
        project_root=tmp_path, storage_root=tmp_path / "nf_store"
    ).ensure_dirs()
    mel_scaler = TrainSplitScaler(
        mean=np.zeros((100,), dtype=np.float32),
        std=np.ones((100,), dtype=np.float32),
    )

    # 1. Angrick2025 SyllableRepetition zero-leakage suite build + syllable ARPAbet mapping
    monkeypatch.setattr(
        "neuroflow.ubm_ieeg.datasets_ieeg.download_angrick2025_osf",
        lambda raw_root, include_tasks=(), max_runs_per_task=None: raw_root,
    )
    syl_root = paths.raw_dir / "angrick2025_s9juc" / "SyllableRepetition"
    for r_i, sess in enumerate(("2022_11_09", "2022_12_15", "2023_01_10", "2023_01_13")):
        _write_synthetic_angrick_syllable_mat(
            syl_root / sess / "SyllableRepetition_Overt.mat",
            labels=("BAH", "GEE", "JEE", "VOO"),
            seed=50 + r_i,
        )

    syl_suite = build_or_load_angrick2025_syllables_suite(paths, mel_scaler, smoke=True)
    assert syl_suite.suite_name == "angrick_syllables"
    assert syl_suite.n_raw_channels == 128
    assert syl_suite.n_causal_channels == 378
    assert not bool(syl_suite.channel_valid_mask[127])
    assert len(syl_suite.train_trials) == 8
    assert len(syl_suite.val_trials) == 4
    assert len(syl_suite.test_trials) == 4
    assert syl_suite.train_trials[0].ieeg_500hz_f16.shape == (128, 1000)
    assert syl_suite.train_trials[0].causal_50hz_f16.shape == (100, 378)

    # Verify `"gee"` -> `G IY` vs `"jee"` -> `JH IY` and `"voo"` -> `V UW` (not letter fallback!)
    by_txt = {tr.text: tr.phoneme_ids_ctc.tolist() for tr in syl_suite.train_trials}
    assert by_txt["bah"] == [PHONEME_STR_TO_B2T_ID["B"], PHONEME_STR_TO_B2T_ID["AA"]]
    assert by_txt["gee"] == [PHONEME_STR_TO_B2T_ID["G"], PHONEME_STR_TO_B2T_ID["IY"]]
    assert by_txt["jee"] == [PHONEME_STR_TO_B2T_ID["JH"], PHONEME_STR_TO_B2T_ID["IY"]]
    assert by_txt["voo"] == [PHONEME_STR_TO_B2T_ID["V"], PHONEME_STR_TO_B2T_ID["UW"]]

    # Reload from cache without touching raw files
    syl_cached = build_or_load_angrick2025_syllables_suite(paths, mel_scaler, smoke=True)
    assert len(syl_cached.test_trials) == 4

    # 2. Bouchard 4-subject incremental cache reuse (`EC2`, `GP31` cached; `EC9` 128, `GP33` >256)
    bouch_cache = paths.processed_dir / "ubm_bouchard2013_smoke"
    for cached_sid in ("EC2", "GP31"):
        _save_suite_cache(
            bouch_cache / cached_sid,
            _make_synthetic_suite(
                suite_name=f"bouchard_{cached_sid}",
                dataset="Bouchard2013Functional",
                subject_id=cached_sid,
                n_raw=256,
                seed=88,
            ),
        )

    fetched_nwb_rels: list[str] = []

    def _fake_dandi_assets() -> dict[str, str]:
        out: dict[str, str] = {}
        for sid in ALL_BOUCHARD_IDS:
            for b_i in range(1, 4):
                rel = f"sub-{sid}/sub-{sid}_ses-{sid}-B{b_i}.nwb"
                out[rel] = f"https://dandi.mock/{rel}"
        return out

    def _fake_nwb_dl(url: str, dst: Path, max_retries: int = 5) -> None:
        _ = (url, max_retries)
        rel = dst.name
        fetched_nwb_rels.append(rel)
        n_ch = 128 if "EC9" in rel else 264  # test both <256 and >256 channels safely!
        _write_synthetic_bouchard_nwb(dst, n_channels=n_ch, seed=len(fetched_nwb_rels))

    monkeypatch.setattr(
        "neuroflow.ubm_ieeg.datasets_ieeg._list_dandi_000019_assets", _fake_dandi_assets
    )
    monkeypatch.setattr(
        "neuroflow.ubm_ieeg.datasets_ieeg._http_download_with_resume", _fake_nwb_dl
    )

    suites_4 = build_or_load_bouchard2013_suites(
        paths, subjects=ALL_BOUCHARD_IDS, smoke=True, cleanup_raw_nwb=True
    )
    assert set(suites_4.keys()) == {"EC2", "EC9", "GP31", "GP33"}
    # EC2 & GP31 must have been reused from cache without any NWB downloads!
    assert all("EC2" not in r and "GP31" not in r for r in fetched_nwb_rels)
    assert len(fetched_nwb_rels) == 6  # 3 blocks for EC9 + 3 blocks for GP33
    assert suites_4["EC9"].n_raw_channels == 128
    assert suites_4["EC9"].n_causal_channels == 3 * 127
    assert suites_4["GP33"].n_raw_channels == 256
    assert suites_4["GP33"].n_causal_channels == 3 * 255


def test_v51_clinical_ieeg_hf_weight_and_onnx_web_downloader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util

    dl_py = (
        Path(__file__).resolve().parents[1] / "scripts" / "download_v5_ubm_ieeg_weights.py"
    )
    spec = importlib.util.spec_from_file_location("_dl_v51_ubm_ieeg", dl_py)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1. Strict backward compatibility when `version` is omitted (defaults to v1)
    v1_all = mod.resolve_clinical_ieeg_files("all", include_onnx=True, include_reports=True)
    assert len(v1_all) == 4 + 4 + 5

    # 2. Full v5.1 + onnx_web resolution (5 ckpts + 12 ONNX + 6 reports + 39 onnx_web = 62 files)
    v51_all = mod.resolve_clinical_ieeg_files(
        "all",
        include_onnx=True,
        include_reports=True,
        version="v51",
        include_onnx_web=True,
    )
    assert len(v51_all) == 5 + 12 + 6 + 39
    assert len(set(v51_all)) == len(v51_all)
    assert "v51/checkpoints/angrick_50words_winning_student.pt" in v51_all
    assert "v51/checkpoints/best_multicohort_12brain_student.pt" in v51_all
    assert "v51/onnx/bouchard_EC2_student_q8.onnx" in v51_all
    assert "v51/reports/v51_master_audit_report.json" in v51_all
    assert "onnx_web/v51_web_manifest.json" in v51_all
    assert "onnx_web/trials/angrick_50words/als_t07_scratch.f16.bin" in v51_all

    # 3. `version="both"` combines v1 (13) + v5.1 (23) cleanly + alias support (`angrick_ngsls`)
    both_all = mod.resolve_clinical_ieeg_files(
        "all", include_onnx=True, include_reports=True, version="both"
    )
    assert len(both_all) == 13 + 23
    ngsls_both = mod.resolve_clinical_ieeg_files(
        "angrick_ngsls", include_onnx=True, include_reports=False, version="both"
    )
    assert ngsls_both == [
        "checkpoints/angrick_NGSLSWordReading/best_causal_distilled_student.pt",
        "onnx/angrick_NGSLSWordReading/causal_distilled_student.onnx",
        "v51/checkpoints/angrick_ngsls_winning_student.pt",
        "v51/onnx/angrick_ngsls_student_fp32.onnx",
        "v51/onnx/angrick_ngsls_student_q8.onnx",
    ]

    # 4. Verify local `StoragePaths` mapping & offline mocked download roundtrip
    store_root = tmp_path / "nf_dl_store"
    paths = StoragePaths.resolve(storage_root=store_root).ensure_dirs()
    assert mod.resolve_local_artifact_path(
        paths, "v51/checkpoints/angrick_50words_winning_student.pt"
    ) == (paths.checkpoints_dir / "v51_ubm_sprint" / "angrick_50words_winning_student.pt")
    assert mod.resolve_local_artifact_path(
        paths, "v51/onnx/angrick_50words_student_q8.onnx"
    ) == (paths.models_dir / "onnx_v51_ubm_sprint" / "angrick_50words_student_q8.onnx")
    assert mod.resolve_local_artifact_path(
        paths, "v51/reports/v51_master_audit_report.json"
    ) == (paths.outputs_dir / "v51_ubm_sprint" / "v51_master_audit_report.json")
    assert mod.resolve_local_artifact_path(paths, "onnx_web/v51_web_manifest.json") == (
        paths.outputs_dir / "v51_ubm_sprint" / "onnx_web" / "v51_web_manifest.json"
    )

    hub_calls: list[str] = []

    def _fake_hf_download(
        repo_id: str,
        filename: str,
        repo_type: str,
        revision: str,
        cache_dir: str,
    ) -> str:
        _ = (repo_id, repo_type, revision)
        hub_calls.append(filename)
        src = Path(cache_dir) / "_mock_blob" / filename
        src.parent.mkdir(parents=True, exist_ok=True)
        src.write_bytes(b"mock-v51-artifact")
        return str(src)

    monkeypatch.setattr(mod, "hf_hub_download", _fake_hf_download)
    saved = mod.download_clinical_ieeg_weights(
        suite="multicohort_12brain",
        include_onnx=False,
        include_reports=True,
        version="v51",
        include_onnx_web=False,
        storage_root=store_root,
    )
    assert len(saved) == 1 + 6
    assert all(p.exists() and p.stat().st_size > 0 for p in saved)
    # Second call with `force=False` skips network download
    saved_cached = mod.download_clinical_ieeg_weights(
        suite="multicohort_12brain",
        include_onnx=False,
        include_reports=True,
        version="v51",
        include_onnx_web=False,
        storage_root=store_root,
    )
    assert saved_cached == saved
    assert len(hub_calls) == 7

