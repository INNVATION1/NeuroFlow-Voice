"""Multimodal Causal Transformer frontend with pluggable ReadInAdapter, Ring KV-Cache, & SSL."""

from neuroflow.frontend.multimodal_tfm import (
    CausalFrontendConfig,
    CausalFrontendState,
    CausalMultimodalFrontend,
    FrontendBatchOutput,
    FrontendStepOutput,
    sample_span_mask,
)
from neuroflow.frontend.readin_adapters import (
    NeuralReadInAdapter,
    PerceiverCoordReadIn,
    SessionAffineReadIn,
)

__all__ = [
    "CausalFrontendConfig",
    "CausalFrontendState",
    "CausalMultimodalFrontend",
    "FrontendBatchOutput",
    "FrontendStepOutput",
    "NeuralReadInAdapter",
    "PerceiverCoordReadIn",
    "SessionAffineReadIn",
    "sample_span_mask",
]
