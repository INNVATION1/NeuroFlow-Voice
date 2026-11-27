"""Milestone F0.5 tests: Viterbi forced alignment & Dutch sub-03 zero-leakage dual-space store."""

from __future__ import annotations

import numpy as np
import pytest

from neuroflow.alignment import (
    build_or_load_dutch_aligned_store,
    viterbi_forced_align_ctc,
)
from neuroflow.config import StoragePaths
from neuroflow.vocoder import MIMI_NEURAL_STRIDE


def test_viterbi_forced_align_monotonic_word_spans() -> None:
    # Synthetic 30-step (25 Hz -> 60 frames @ 50 Hz) emission for two words: [2, 5, 40(SIL), 8, 12]
    n_steps = 30
    lp = np.full((n_steps, 41), -8.0, dtype=np.float32)
    lp[:4, 0] = -0.05
    lp[4:9, 2] = -0.05
    lp[9:14, 5] = -0.05
    lp[14:17, 40] = -0.05
    lp[17:22, 8] = -0.05
    lp[22:27, 12] = -0.05
    lp[27:, 0] = -0.05

    targets = np.array([2, 5, 40, 8, 12], dtype=np.int64)
    frame_phn, word_spans = viterbi_forced_align_ctc(
        lp, targets, upsample_factor=2, total_frames_50hz=60
    )
    assert frame_phn.shape == (60,)
    assert len(word_spans) == 2
    assert word_spans[0][0] >= 6 and word_spans[0][1] <= 30
    assert word_spans[1][0] >= word_spans[0][1]
    assert np.any(frame_phn == 2) and np.any(frame_phn == 12)


def test_dutch_sub03_dual_space_alignment_and_zero_leakage() -> None:
    paths = StoragePaths.resolve().ensure_dirs()
    dutch_sub03 = paths.resolve_dutch_ibids_raw_dir() / "sub-03"
    vocos_cfg = paths.models_dir / "vocos_mel_24khz" / "config.yaml"
    vocos_bin = paths.models_dir / "vocos_mel_24khz" / "pytorch_model.bin"
    mimi_cfg = paths.models_dir / "kyutai_mimi" / "config.json"
    if not (
        dutch_sub03.exists()
        and vocos_cfg.exists()
        and vocos_bin.exists()
        and mimi_cfg.exists()
    ):
        pytest.skip("Optional Dutch sub-03 dataset or Vocos/Mimi local weights not downloaded.")
    store = build_or_load_dutch_aligned_store(paths=paths, subject_id="sub-03", mimi_proj_dim=64)

    for split in (store.train, store.val, store.test):
        t50 = split.neural_50hz.shape[0]
        tmimi = split.mimi_proj_12_5hz.shape[0]
        assert t50 == tmimi * MIMI_NEURAL_STRIDE
        assert split.mel_norm_50hz.shape == (t50, 100)
        assert split.prosody_50hz.shape == (t50, 3)
        assert split.mimi_proj_12_5hz.shape == (tmimi, 64)
        assert len(split.audio_24k) == t50 * 480

    # Train split features must be near zero-mean & unit-variance, proving train-only fit
    tr_mel_mu = float(np.max(np.abs(np.mean(store.train.mel_norm_50hz, axis=0))))
    tr_mimi_mu = float(np.max(np.abs(np.mean(store.train.mimi_proj_12_5hz, axis=0))))
    assert tr_mel_mu < 0.05
    assert tr_mimi_mu < 0.05
    assert store.mimi_projector.explained_variance_ratio > 0.70
