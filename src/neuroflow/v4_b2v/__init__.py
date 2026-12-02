"""NeuroFlow-Voice v4 (`Brain2Voice 2.0` Tri-Modal Encoder + Dense `1-Step MeanFlow`)."""

from __future__ import annotations

from neuroflow.v4_b2v.b2v25_store import (
    OFFICIAL_B2V25_SESSION_LAYERS,
    OFFICIAL_LPCNET20_MAX,
    OFFICIAL_LPCNET20_MIN,
    B2V25Trial,
    B2V25TriModalStore,
    align_phonemes_and_prosody_50hz,
    augment_b2v25_neural_batch,
    build_or_load_b2v25_trimodal_store,
    discover_b2v25_sessions,
    load_b2v25_session_raw,
    resolve_b2v25_neural_dir,
    resolve_b2v25_raw_root,
    scale_lpcnet20_to_unit,
    unscale_lpcnet20_from_unit,
)
from neuroflow.v4_b2v.dense_prior_meanflow import (
    CausalDensePreEncoder,
    DensePriorFlowConfig,
    DensePriorStreamingState,
    PriorAnchoredDenseMeanFlow,
)
from neuroflow.v4_b2v.official_b2v_eval import (
    evaluate_official_keras_h5_baseline,
    inspect_control_experiment_blocks,
    pearson_r_per_dim,
)
from neuroflow.v4_b2v.onnx_export import (
    StatefulONNXDenseMeanFlow,
    StatefulONNXTriModalFrontend,
)
from neuroflow.v4_b2v.rvq_tokenizer import (
    DifferentiableRVQEmbedding,
    LPCNetRVQTokenizer,
    extract_mimi_rvq_and_latent_12_5hz,
)
from neuroflow.v4_b2v.train_v4_pipeline import (
    V4TrainSchedule,
    evaluate_trimodal_frontend,
    evaluate_v4_dual_modes_and_calibration,
    train_or_load_v4_models,
    warmup_on_b2t25_longitudinal,
)
from neuroflow.v4_b2v.trimodal_frontend import (
    TriModalB2VFrontend,
    TriModalBatchOutput,
    TriModalFrontendConfig,
    TriModalStepOutput,
    TriModalStreamingState,
)

__all__ = [
    "B2V25TriModalStore",
    "B2V25Trial",
    "CausalDensePreEncoder",
    "DensePriorFlowConfig",
    "DensePriorStreamingState",
    "DifferentiableRVQEmbedding",
    "LPCNetRVQTokenizer",
    "OFFICIAL_B2V25_SESSION_LAYERS",
    "OFFICIAL_LPCNET20_MAX",
    "OFFICIAL_LPCNET20_MIN",
    "PriorAnchoredDenseMeanFlow",
    "StatefulONNXDenseMeanFlow",
    "StatefulONNXTriModalFrontend",
    "TriModalB2VFrontend",
    "TriModalBatchOutput",
    "TriModalFrontendConfig",
    "TriModalStepOutput",
    "TriModalStreamingState",
    "V4TrainSchedule",
    "align_phonemes_and_prosody_50hz",
    "augment_b2v25_neural_batch",
    "build_or_load_b2v25_trimodal_store",
    "discover_b2v25_sessions",
    "evaluate_official_keras_h5_baseline",
    "evaluate_trimodal_frontend",
    "evaluate_v4_dual_modes_and_calibration",
    "extract_mimi_rvq_and_latent_12_5hz",
    "inspect_control_experiment_blocks",
    "load_b2v25_session_raw",
    "pearson_r_per_dim",
    "resolve_b2v25_neural_dir",
    "resolve_b2v25_raw_root",
    "scale_lpcnet20_to_unit",
    "train_or_load_v4_models",
    "unscale_lpcnet20_from_unit",
    "warmup_on_b2t25_longitudinal",
]
