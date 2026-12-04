"""NeuroFlow-Voice v5 (`Plan A`): `100h` `2-Step MeanFlow` + Causal Same-Brain Co-Training."""

from __future__ import annotations

from neuroflow.v5_plan_a.gated_lora_meanflow import (
    DensePriorV5Config,
    PriorAnchoredDenseMeanFlowV5,
    StatefulONNXDenseMeanFlowV5,
)
from neuroflow.v5_plan_a.intelligibility_loss import (
    AcousticIntelligibilityLossBundle,
    DifferentiableVocosDecoder,
    FrozenWhisperEncoderPerceptualLoss,
    IntelligibilityLossWeights,
    MelPhonemeIntelligibilityHead,
    MultiResolutionSTFTLoss,
    train_or_load_mel_phoneme_judge,
)
from neuroflow.v5_plan_a.joint_finetune import (
    Stage3AConfig,
    Stage3BConfig,
    joint_finetune_s1_neural_bridge,
    joint_finetune_s2_acoustic_bridge,
)
from neuroflow.v5_plan_a.joint_t15_corpus import (
    ANCHOR_MAX_B2T_DATE,
    JointT15CoTrainPool,
    JointT15FirewallReport,
    ProspectiveAnchor,
    SharedAnchorDualCorpusReadIn,
    align_b2t25_to_b2v25_channels,
    build_causal_joint_t15_pool,
    normalize_prompt_key,
    parse_b2t_session_date,
    train_or_load_v5_joint_beam_lm,
)
from neuroflow.v5_plan_a.prior_100h_trainer import (
    V5Prior100hConfig,
    load_v5_audio_prior_100h,
    select_balanced_speakers,
    train_or_load_v5_audio_prior_100h,
)
from neuroflow.v5_plan_a.train_v5_pipeline import (
    V5PlanASchedule,
    evaluate_v5_complete,
    run_v5_training_and_joint_finetune,
    train_or_load_v5_dual_corpus_frontend,
)

__all__ = [
    "ANCHOR_MAX_B2T_DATE",
    "AcousticIntelligibilityLossBundle",
    "DensePriorV5Config",
    "DifferentiableVocosDecoder",
    "FrozenWhisperEncoderPerceptualLoss",
    "IntelligibilityLossWeights",
    "JointT15CoTrainPool",
    "JointT15FirewallReport",
    "MelPhonemeIntelligibilityHead",
    "MultiResolutionSTFTLoss",
    "PriorAnchoredDenseMeanFlowV5",
    "ProspectiveAnchor",
    "SharedAnchorDualCorpusReadIn",
    "Stage3AConfig",
    "Stage3BConfig",
    "StatefulONNXDenseMeanFlowV5",
    "V5PlanASchedule",
    "V5Prior100hConfig",
    "align_b2t25_to_b2v25_channels",
    "build_causal_joint_t15_pool",
    "evaluate_v5_complete",
    "joint_finetune_s1_neural_bridge",
    "joint_finetune_s2_acoustic_bridge",
    "load_v5_audio_prior_100h",
    "normalize_prompt_key",
    "parse_b2t_session_date",
    "run_v5_training_and_joint_finetune",
    "select_balanced_speakers",
    "train_or_load_mel_phoneme_judge",
    "train_or_load_v5_audio_prior_100h",
    "train_or_load_v5_dual_corpus_frontend",
    "train_or_load_v5_joint_beam_lm",
]
