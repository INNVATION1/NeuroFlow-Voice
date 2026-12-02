#!/usr/bin/env python3
"""Download and cache pretrained Vocos (Space A) and Kyutai Mimi (Space B) models locally."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, cast

from huggingface_hub import snapshot_download

from neuroflow.config import StoragePaths


def download_all(paths: StoragePaths | None = None) -> dict[str, Path]:
    resolved = (paths or StoragePaths.resolve()).ensure_dirs()
    os.environ["HF_HOME"] = str(resolved.hf_cache_dir)

    vocos_dir = resolved.models_dir / "vocos_mel_24khz"
    mimi_dir = resolved.models_dir / "kyutai_mimi"

    print("[1/2] Downloading charactr/vocos-mel-24khz (Space A Mel Vocoder)...")
    snapshot_download(
        repo_id="charactr/vocos-mel-24khz",
        local_dir=str(vocos_dir),
        allow_patterns=["config.yaml", "pytorch_model.bin", "README.md"],
    )

    print("[2/2] Downloading kyutai/mimi (Space B Causal Neural Audio Codec)...")
    snapshot_download(
        repo_id="kyutai/mimi",
        local_dir=str(mimi_dir),
        allow_patterns=["config.json", "model.safetensors", "preprocessor_config.json"],
    )

    # Also ensure torchaudio Wav2Vec2 ASR evaluator checkpoint is cached in models/torchaudio
    ta_dir = resolved.models_dir / "torchaudio_hub"
    ta_dir.mkdir(parents=True, exist_ok=True)
    import torch
    import torchaudio

    cast(Any, torch.hub).set_dir(str(ta_dir))
    print("[3/3] Caching WAV2VEC2_ASR_BASE_960H acoustic evaluator...")
    _ = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H.get_model()

    print("All pretrained vocoders and evaluators cached locally.")
    return {"vocos": vocos_dir, "mimi": mimi_dir, "torchaudio": ta_dir}


if __name__ == "__main__":
    download_all()
