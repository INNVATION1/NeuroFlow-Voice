"""NeuroFlow-Voice `v6` (`Expressive + Zero-Prompt Self-Healing + Always-On`)."""

from __future__ import annotations

from neuroflow.v6_expressive_selfheal.always_on_runtime import (
    AlwaysOnImplicitVADMachine,
    AlwaysOnStage,
    AlwaysOnStepDecision,
    AlwaysOnVADConfig,
    ContinuousStreamSegment,
    build_continuous_always_on_neural_stream,
    summarize_always_on_telemetry,
)
from neuroflow.v6_expressive_selfheal.causal_rnnt_bridge import (
    CausalRNNTBridge,
    CausalRNNTConfig,
    CausalTransformerWordRescorer,
    RNNTStreamingState,
    rnnt_loss_fp32_exact,
    train_causal_transformer_rescorer,
)
from neuroflow.v6_expressive_selfheal.control_store import (
    ControlParalinguisticStore,
    ControlParalinguisticTrial,
    ParalinguisticTaskKind,
    build_or_load_control_paralinguistic_store,
    compute_three_pitch_melody_metrics,
    infer_paralinguistic_cue_metadata,
    reconstruct_lpcnet_36d_features,
    run_isolated_official_h5_benchmark,
)
from neuroflow.v6_expressive_selfheal.precision import (
    HardwarePrecisionProfile,
    PrecisionMode,
    autocast_context,
    create_grad_scaler,
    detect_hardware_precision,
    fp32_guard_context,
)
from neuroflow.v6_expressive_selfheal.sinkhorn_selfheal import (
    CausalWelfordChannelScaler,
    SinkhornLoRASessionReadIn,
    WelfordScalerState,
    compute_unsupervised_infomax_score,
    log_sinkhorn_doubly_stochastic,
    run_prequential_zero_prompt_self_healing,
)
from neuroflow.v6_expressive_selfheal.train_v6_pipeline import (
    V6Schedule,
    run_v6_complete_pipeline,
    train_or_load_v6_rnnt_bridge,
    train_or_load_v6_volitional_prosody,
)
from neuroflow.v6_expressive_selfheal.volitional_prosody import (
    MELODY_SEMITONE_TARGETS,
    VolitionalProsodyConfig,
    VolitionalProsodyResidualBridge,
    VolitionalProsodyState,
    classify_question_intonation_from_f0,
    extract_waveform_f0_and_energy_50hz,
)

__all__ = [
    "AlwaysOnImplicitVADMachine",
    "AlwaysOnStage",
    "AlwaysOnStepDecision",
    "AlwaysOnVADConfig",
    "CausalRNNTBridge",
    "CausalRNNTConfig",
    "CausalTransformerWordRescorer",
    "CausalWelfordChannelScaler",
    "ContinuousStreamSegment",
    "ControlParalinguisticStore",
    "ControlParalinguisticTrial",
    "HardwarePrecisionProfile",
    "MELODY_SEMITONE_TARGETS",
    "ParalinguisticTaskKind",
    "PrecisionMode",
    "RNNTStreamingState",
    "SinkhornLoRASessionReadIn",
    "V6Schedule",
    "VolitionalProsodyConfig",
    "VolitionalProsodyResidualBridge",
    "VolitionalProsodyState",
    "WelfordScalerState",
    "autocast_context",
    "build_continuous_always_on_neural_stream",
    "build_or_load_control_paralinguistic_store",
    "classify_question_intonation_from_f0",
    "compute_three_pitch_melody_metrics",
    "compute_unsupervised_infomax_score",
    "create_grad_scaler",
    "detect_hardware_precision",
    "extract_waveform_f0_and_energy_50hz",
    "fp32_guard_context",
    "infer_paralinguistic_cue_metadata",
    "log_sinkhorn_doubly_stochastic",
    "reconstruct_lpcnet_36d_features",
    "rnnt_loss_fp32_exact",
    "run_isolated_official_h5_benchmark",
    "run_prequential_zero_prompt_self_healing",
    "run_v6_complete_pipeline",
    "summarize_always_on_telemetry",
    "train_causal_transformer_rescorer",
    "train_or_load_v6_rnnt_bridge",
    "train_or_load_v6_volitional_prosody",
]
