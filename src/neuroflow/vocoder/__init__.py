"""Dual spaces: Space A (Vocos 24kHz Log-Mel) and Space B (Kyutai Mimi 24kHz Causal Latent)."""

from neuroflow.vocoder.spaces import (
    MIMI_NEURAL_STRIDE,
    SAMPLE_RATE_HZ,
    SAMPLES_PER_50HZ_FRAME,
    SAMPLES_PER_MIMI_FRAME,
    VOCOS_HOP_SAMPLES,
    VOCOS_N_MELS,
    AcousticSpaceType,
    MimiCodecLatentSpace,
    OrthogonalSubspaceCodecScaler,
    StreamingMimiSynthesizer,
    StreamingVocosSynthesizer,
    VocosMelSpace,
    causal_upsample_50hz_to_vocos,
)

__all__ = [
    "MIMI_NEURAL_STRIDE",
    "SAMPLE_RATE_HZ",
    "SAMPLES_PER_50HZ_FRAME",
    "SAMPLES_PER_MIMI_FRAME",
    "VOCOS_HOP_SAMPLES",
    "VOCOS_N_MELS",
    "AcousticSpaceType",
    "MimiCodecLatentSpace",
    "OrthogonalSubspaceCodecScaler",
    "StreamingMimiSynthesizer",
    "StreamingVocosSynthesizer",
    "VocosMelSpace",
    "causal_upsample_50hz_to_vocos",
]
