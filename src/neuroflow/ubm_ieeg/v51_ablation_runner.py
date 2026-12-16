"""Controlled Cumulative Ablation & Multi-Cohort Orchestrator for `NeuroFlow-Voice v5.1 x UBM`.

Implements a zero-leakage, val-gated, checkpoint-resumable experimental audit pipeline across four
stages (`outputs/v51_ubm_sprint/`):

  1. **Stage M1 (`run_stage_m1_ablation`)**: Controlled single-variable cumulative ablation
     (`A0_v1_frame_kd -> A1_time_decoupled_block_kd -> A2_plus_mel_viterbi_align ->
     A3_plus_mel_flux_aux_head`) on `Bouchard GP31`, `Bouchard EC2`, `Angrick 50words`, and
     `Angrick NGSLS` (`seed=42`, teacher targets restricted 100% to `train`, winning configuration
     selected strictly on `val` with `0.0` `test` peeking).
  2. **Stage M2A (`run_stage_m2_multicohort`)**: `15`-brain `3D-MNI` multi-cohort joint pretraining
     pooling `12` Held-In brains (`Angrick 50words + SyllableRepetition`, `Bouchard EC2/EC9/GP31`,
     and `8` Held-In `Dutch-iBIDS` `3D-sEEG` subjects with `modality_id=1` ECoG / `2` sEEG) and
     evaluating `B0 -> B1 -> B2` (`0 / 10 / 25` trials) on `3` unseen Held-Out brains
     (`Bouchard GP33`, `Dutch sub-03`, `Dutch sub-08`) plus `Angrick (50words + Syllables) -> NGSLS`
     intra-patient open-vocabulary co-training.
  3. **Stage M2B (`run_stage_m2_spatial_law`)**: Physical electrode pitch scaling law
     (`4 mm / 8 mm / 12 mm` = `grid_stride in (1, 2, 3)`) on `Bouchard EC2` (`256 -> 64 -> 36 ch`)
     and `Angrick 50words` (`128 -> 32 -> 18 ch`) comparing `From-Scratch` vs `UBM-Distilled v5.1`
     with stride-matched `train`-only teacher targets.
  4. **Stage M3 (`run_stage_m3_q8_audit`)**: `FP32 -> INT8 Q8` stateful CPU ONNX numerical,
     latency, zero-future-leakage (`max_future_leak_abs == 0.0`), and full `test`-split `PER / WER`
     parity audit (`<= 0.50 pp` gate logged in `m3_q8_parity_report.json` and
     `v51_master_audit_report.json`).
"""

from __future__ import annotations

import copy
import gc
import json
import math
import shutil
import subprocess
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from torch import nn

from neuroflow.acoustic_prior import PretrainedAudioPriorBundle
from neuroflow.config import StoragePaths
from neuroflow.dsp import (
    TrainSplitScaler,
    build_ecog_2d_grid_bipolar_pairs,
    build_seeg_bipolar_pairs,
)
from neuroflow.eval import (
    DualASREvaluator,
    high_frequency_flux_sharpness,
    mel_cepstral_distortion_db,
    phoneme_error_rate,
    save_wav_24k,
    word_error_rate,
)
from neuroflow.flow import (
    CausalFlowConfig,
    DeterministicL1Head,
    FrameCausalOTCFMHead,
    OneStepMeanFlowHead,
)
from neuroflow.sappi import (
    B2T_NUM_PHONEMES,
    B2T_SIL_ID,
    SAPPI_DIM,
    CausalSAPPIProsodyPredictor,
    DysarthricRefractoryPacer,
    ProsodyPredictorConfig,
    sappi_from_aligned_frame_phonemes,
)
from neuroflow.sappi.lexicon_p2g import PHONEME_STR_TO_B2T_ID
from neuroflow.ubm_ieeg.causal_distill_student import (
    CausalDistilledIEEGStudent,
    CausalStudentConfig,
    DistillationLossWeights,
    StatefulONNXCausalIEEGStudent,
    compute_causal_distillation_loss,
)
from neuroflow.ubm_ieeg.causal_gru_baseline import (
    CausalGRUBaselineConfig,
    CausalGRUCTCIeegBaseline,
)
from neuroflow.ubm_ieeg.datasets_ieeg import (
    ALL_DUTCH_IDS,
    DUTCH_HELDOUT_IDS,
    UBM_POSITION_FACTOR_MM_TO_SCALED_M,
    IEEGDatasetSuite,
    IEEGSpeechTrial,
    _build_angrick_128ch_anatomical_coords,
    _build_bipolar_coords_from_xyz_mm,
    _load_suite_cache,
    _save_suite_cache,
    build_or_load_angrick2025_suites,
    build_or_load_angrick2025_syllables_suite,
    build_or_load_bouchard2013_suites,
    build_or_load_dutch10_v5_suites,
    english_text_to_b2t_phonemes,
    subsample_ieeg_suite_spatial_pitch,
    upgrade_suite_to_physical_2d_bipolar,
)
from neuroflow.ubm_ieeg.mel_forced_align import (
    quantize_student_onnx_int8,
    refine_train_suite_with_mel_viterbi,
)
from neuroflow.ubm_ieeg.pipeline_runner import (
    _ctc_greedy_decode,
    _lexicon_best_word_from_logprobs,
    _pearson_r,
    _vad_auroc,
    build_vocab_pronunciations,
    calibrate_ins_bonus_on_val,
    load_frozen_v5_voice_stack,
    synthesize_and_score_predictions,
)
from neuroflow.ubm_ieeg.ubm_bridge_models import logits_and_prosody_to_sappi_50hz
from neuroflow.ubm_ieeg.v51_stats_and_diagnostics import (
    aggregate_multiseed_metrics,
    bootstrap_confidence_interval,
    calibrate_ctc_blank_bias_on_val,
    compute_prediction_diversity_diagnostics,
    ctc_greedy_decode_with_blank_bias,
    estimate_blind_cv_boundary_50hz,
    paired_permutation_pvalue,
)
from neuroflow.v5_plan_a.intelligibility_loss import MelPhonemeIntelligibilityHead
from neuroflow.vocoder import (
    SAMPLES_PER_50HZ_FRAME,
    OrthogonalSubspaceCodecScaler,
    VocosMelSpace,
)

Float32Array = npt.NDArray[np.float32]
Int64Array = npt.NDArray[np.int64]

V511_PROTOCOL_VERSION: str = "v5.1.1-plan-b"
DEFAULT_PLAN_B_SEEDS: tuple[int, ...] = (42, 2026, 7, 1337, 99)
SMOKE_PLAN_B_SEEDS: tuple[int, ...] = (42, 2026)
STAT_BOOTSTRAP_RESAMPLES: int = 10_000
PRIMARY_MULTISEED_KEYS: tuple[str, ...] = (
    "raw_per",
    "blank_calibrated_per",
    "decoded_text_wer",
    "blind_cv_boundary_mae_ms",
    "cv_boundary_mae_ms",
    "active_frame_phn_acc",
    "vad_auroc",
    "energy_pearson_r",
    "val_selection_score",
)

M1_CANONICAL_SUITES: tuple[str, ...] = (
    "bouchard_GP31",
    "bouchard_EC2",
    "angrick_50words",
    "angrick_ngsls",
)
M3_CANONICAL_SUITES: tuple[str, ...] = (
    "angrick_50words",
    "angrick_ngsls",
    "bouchard_EC2",
    "bouchard_GP31",
)
SPATIAL_PITCH_MM_BY_STRIDE: dict[int, int] = {1: 4, 2: 8, 3: 12}


@dataclass(frozen=True, slots=True)
class V51SprintSchedule:
    """Training & evaluation budget for `v5.1` production L4 GPU vs `< 60 s` CPU `--smoke`."""

    m1_student_steps: int = 2200
    m2_multicohort_steps: int = 2600
    m2_cotrain_ngsls_steps: int = 2200
    m2_spatial_steps: int = 2000
    m2_scratch_target_10_steps: int = 300
    m2_scratch_target_25_steps: int = 450
    calib_steps: int = 180
    ubm_probe_steps: int = 650
    ubm_lora_steps: int = 680
    ubm_heldin_probe_steps: int = 360
    ubm_heldin_lora_steps: int = 380
    ubm_spatial_probe_steps: int = 440
    ubm_spatial_lora_steps: int = 460
    batch_size: int = 16
    ubm_sizes: tuple[str, ...] = ("small", "base")
    primary_teacher_size: str = "base"
    max_synth_utts: int = 24
    noise_scale: float = 0.15
    seed: int = 42
    seeds: tuple[int, ...] = DEFAULT_PLAN_B_SEEDS

    @classmethod
    def for_smoke(cls) -> V51SprintSchedule:
        """Fast deterministic CPU/CI smoke schedule completing `--stage all` in `< 60 s`."""
        return cls(
            m1_student_steps=12,
            m2_multicohort_steps=14,
            m2_cotrain_ngsls_steps=12,
            m2_spatial_steps=10,
            m2_scratch_target_10_steps=8,
            m2_scratch_target_25_steps=10,
            calib_steps=6,
            ubm_probe_steps=3,
            ubm_lora_steps=3,
            ubm_heldin_probe_steps=2,
            ubm_heldin_lora_steps=2,
            ubm_spatial_probe_steps=2,
            ubm_spatial_lora_steps=2,
            batch_size=4,
            ubm_sizes=("tiny",),
            primary_teacher_size="tiny",
            max_synth_utts=2,
            noise_scale=0.10,
            seed=42,
            seeds=SMOKE_PLAN_B_SEEDS,
        )


def _effective_seeds(sched: V51SprintSchedule) -> tuple[int, ...]:
    return tuple(int(s) for s in sched.seeds) if sched.seeds else (int(sched.seed),)


def _gru_cfg_for_mode(in_channels: int, *, smoke: bool) -> CausalGRUBaselineConfig:
    if smoke:
        return CausalGRUBaselineConfig(
            in_channels=in_channels,
            hidden_dim=64,
            num_layers=2,
            conv_kernel=3,
            dropout=0.0,
            channel_drop_prob=0.0,
        )
    return CausalGRUBaselineConfig(
        in_channels=in_channels,
        hidden_dim=256,
        num_layers=2,
        conv_kernel=3,
        dropout=0.15,
        channel_drop_prob=0.10,
    )


@dataclass(frozen=True, slots=True)
class _VoiceStackContext:
    """Frozen `v5` acoustic prior + phoneme judge + optional `VocosMelSpace` & `DualASR`."""

    prior_bundle: PretrainedAudioPriorBundle
    prosody_predictor: CausalSAPPIProsodyPredictor | None
    mel_judge: MelPhonemeIntelligibilityHead
    vocos_space: VocosMelSpace | None
    dual_asr: DualASREvaluator | None
    is_synthetic_smoke_stack: bool = False


def _rel_path_str(target: Path, paths: StoragePaths) -> str:
    """Format artifact path relative to `storage_root` (zero host home directory strings)."""
    try:
        return target.resolve().relative_to(paths.storage_root.resolve()).as_posix()
    except ValueError:
        try:
            return target.resolve().relative_to(paths.project_root.resolve()).as_posix()
        except ValueError:
            return target.name


def _sprint_dirs(paths: StoragePaths, *, smoke: bool) -> tuple[Path, Path, Path, str]:
    """Return `(out_root, ckpt_root, onnx_root, teacher_cache_ns)` for `v5.1` sprint."""
    out_base = paths.outputs_dir / "v51_ubm_sprint"
    out_root = (out_base / "smoke") if smoke else out_base
    ckpt_root = paths.checkpoints_dir / ("v51_ubm_sprint_smoke" if smoke else "v51_ubm_sprint")
    onnx_root = paths.models_dir / ("onnx_v51_ubm_sprint_smoke" if smoke else "onnx_v51_ubm_sprint")
    tc_ns = "ubm_teacher_caches_v51_smoke" if smoke else "ubm_teacher_caches"
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "checkpoints_json").mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    (ckpt_root / "exp_cache").mkdir(parents=True, exist_ok=True)
    onnx_root.mkdir(parents=True, exist_ok=True)
    return out_root, ckpt_root, onnx_root, tc_ns


def _student_cfg_for_mode(*, smoke: bool, use_mel_aux_head: bool) -> CausalStudentConfig:
    if smoke:
        return CausalStudentConfig(
            readin_out_features=64,
            num_latents=16,
            latent_dim=32,
            readin_heads=4,
            d_model=64,
            n_heads=4,
            n_layers=2,
            conv_kernel=5,
            patch_size=8,
            window_size=12,
            cond_dim=64,
            teacher_dim=384,
            channel_drop_prob=0.0,
            dropout=0.0,
            use_mel_aux_head=use_mel_aux_head,
        )
    return CausalStudentConfig(use_mel_aux_head=use_mel_aux_head)


def _modality_id_for_suite(suite: IEEGDatasetSuite) -> int:
    """Return `1` for ECoG (`Angrick`, `Bouchard`) and `2` for `3D-sEEG` (`Dutch-iBIDS`)."""
    return 2 if suite.dataset == "Dutch-iBIDS" else 1


def _load_json_ckpt(
    out_root: Path,
    exp_id: str,
    *,
    smoke: bool,
    resume: bool,
    expected_signature: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if not resume:
        return None
    p = out_root / "checkpoints_json" / f"{exp_id}.json"
    if not p.exists():
        return None
    blob: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
    if bool(blob.get("smoke", not smoke)) != smoke:
        return None
    if expected_signature is not None and blob.get("config_signature") != expected_signature:
        return None
    return blob


def _save_json_ckpt(
    out_root: Path,
    exp_id: str,
    payload: dict[str, Any],
    *,
    smoke: bool,
    config_signature: dict[str, Any] | None = None,
) -> None:
    rec: dict[str, Any] = {"exp_id": exp_id, "smoke": smoke, **payload}
    if config_signature is not None:
        rec["config_signature"] = config_signature
    p = out_root / "checkpoints_json" / f"{exp_id}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")


def _load_or_build_voice_stack(
    paths: StoragePaths,
    device: torch.device,
    *,
    smoke: bool,
) -> _VoiceStackContext:
    """Load frozen `v5 100h` voice stack or build zero-network deterministic smoke stack."""
    bundle_ckpt = paths.checkpoints_dir / "v5_audio_prior_100h" / "v5_audio_prior_100h_bundle.pt"
    if bundle_ckpt.exists():
        prior_bundle, prosody_pred = load_frozen_v5_voice_stack(paths)
        judge_p = paths.checkpoints_dir / "v5_audio_prior_100h" / "mel_phoneme_judge.pt"
        if judge_p.exists():
            jb = torch.load(judge_p, map_location="cpu", weights_only=False)
            mel_judge = MelPhonemeIntelligibilityHead(
                mel_dim=int(jb.get("mel_dim", 100)),
                hidden_dim=int(jb.get("hidden_dim", 256)),
                dilations=tuple(int(d) for d in jb.get("dilations", (1, 2, 4, 8, 1, 2))),
            )
            mel_judge.load_state_dict(jb["state_dict"], strict=False)
        else:
            mel_judge = MelPhonemeIntelligibilityHead()
        mel_judge.eval()
        for p in mel_judge.parameters():
            p.requires_grad_(False)

        vocos_local_ok = (paths.models_dir / "vocos_mel_24khz" / "config.yaml").exists()
        vocos_space = (
            VocosMelSpace(paths=paths, device="cpu", scaler=prior_bundle.mel_scaler)
            if (not smoke or vocos_local_ok)
            else None
        )
        dual_asr = (
            DualASREvaluator(paths=paths, device=device, enable_whisper=True) if not smoke else None
        )
        return _VoiceStackContext(
            prior_bundle=prior_bundle,
            prosody_predictor=prosody_pred,
            mel_judge=mel_judge,
            vocos_space=vocos_space,
            dual_asr=dual_asr,
            is_synthetic_smoke_stack=False,
        )

    if not smoke:
        raise FileNotFoundError(
            f"Missing frozen v5 100h voice bundle at {bundle_ckpt}. "
            "Stage `TYTYZhu/NeuroFlow-Voice-v5` weights before running production v5.1 sprint."
        )

    # Zero-network deterministic smoke voice stack (`< 50 ms` construction on CPU)
    torch.manual_seed(2026)
    cfg_a = CausalFlowConfig(
        target_dim=100,
        cond_dim=SAPPI_DIM,
        hidden_dim=64,
        kernel_size=3,
        dilations=(1, 2),
        num_speakers=4,
        speaker_emb_dim=16,
        cfg_drop_prob=0.0,
    )
    cfg_b = CausalFlowConfig(
        target_dim=16,
        cond_dim=SAPPI_DIM,
        hidden_dim=32,
        kernel_size=3,
        dilations=(1, 2),
        num_speakers=4,
        speaker_emb_dim=16,
        cfg_drop_prob=0.0,
    )
    mel_scaler = TrainSplitScaler(
        mean=np.zeros((100,), dtype=np.float32),
        std=np.ones((100,), dtype=np.float32),
    )
    mimi_proj = OrthogonalSubspaceCodecScaler(
        mean_512=np.zeros((512,), dtype=np.float32),
        basis_dk=np.eye(512, 16, dtype=np.float32),
        comp_std=np.ones((16,), dtype=np.float32),
        explained_variance_ratio=1.0,
    )
    bundle = PretrainedAudioPriorBundle(
        num_speakers=4,
        speaker_ids=("spk_f0", "spk_m0", "spk_f1", "spk_m1"),
        default_female_spk_idx=0,
        default_male_spk_idx=1,
        speaker_median_f0_hz={0: 195.0, 1: 120.0, 2: 205.0, 3: 115.0},
        mel_scaler=mel_scaler,
        mimi_projector=mimi_proj,
        space_a_cfg=cfg_a,
        space_b_cfg=cfg_b,
        l1_a=DeterministicL1Head(cfg_a).eval(),
        cfm_a=FrameCausalOTCFMHead(cfg_a).eval(),
        meanflow_a=OneStepMeanFlowHead(cfg_a).eval(),
        l1_b=DeterministicL1Head(cfg_b).eval(),
        cfm_b=FrameCausalOTCFMHead(cfg_b).eval(),
        meanflow_b=OneStepMeanFlowHead(cfg_b).eval(),
        eval_summary={"smoke_synthetic": True},
    )
    for p in bundle.meanflow_a.parameters():
        p.requires_grad_(False)
    prosody_pred = CausalSAPPIProsodyPredictor(ProsodyPredictorConfig()).eval()
    for p in prosody_pred.parameters():
        p.requires_grad_(False)
    mel_judge = MelPhonemeIntelligibilityHead(mel_dim=100, hidden_dim=64, dilations=(1, 2)).eval()
    for p in mel_judge.parameters():
        p.requires_grad_(False)

    return _VoiceStackContext(
        prior_bundle=bundle,
        prosody_predictor=prosody_pred,
        mel_judge=mel_judge,
        vocos_space=None,
        dual_asr=None,
        is_synthetic_smoke_stack=True,
    )


def _decode_mel_50hz_offline_smoke(mel_tc: Float32Array) -> Float32Array:
    """Zero-network deterministic harmonic filterbank synthesis from `(T_50, 100)` Mel for smoke."""
    t_50 = int(mel_tc.shape[0])
    if t_50 <= 0:
        return np.zeros((0,), dtype=np.float32)
    n_samp = t_50 * SAMPLES_PER_50HZ_FRAME
    env_50 = np.clip(np.mean(np.abs(mel_tc), axis=-1), 0.02, 1.0).astype(np.float32)
    env_pcm = np.repeat(env_50, SAMPLES_PER_50HZ_FRAME)
    t_sec = np.arange(n_samp, dtype=np.float32) / 24000.0
    carrier = (
        0.55 * np.sin(2.0 * math.pi * 165.0 * t_sec)
        + 0.30 * np.sin(2.0 * math.pi * 330.0 * t_sec)
        + 0.15 * np.sin(2.0 * math.pi * 660.0 * t_sec)
    ).astype(np.float32)
    wav: Float32Array = np.clip(0.35 * env_pcm * carrier, -0.95, 0.95).astype(np.float32)
    return wav


def _load_v1_archived_report(paths: StoragePaths) -> dict[str, Any]:
    """Load archived `v1` clinical iEEG master report when present for baseline traceability."""
    base_dirs = (
        paths.outputs_dir / "v5_ubm_ieeg",
        paths.project_root / "outputs" / "v5_ubm_ieeg",
    )
    for base_d in base_dirs:
        cand = base_d / "v5_ubm_clinical_ieeg_master_report.json"
        if cand.exists():
            data: dict[str, Any] = json.loads(cand.read_text(encoding="utf-8"))
            return data
    composed: dict[str, Any] = {}
    for base_d in base_dirs:
        p1_p = base_d / "phase1_report.json"
        p2_p = base_d / "phase2_report.json"
        if "phase1" not in composed and p1_p.exists():
            composed["phase1"] = json.loads(p1_p.read_text(encoding="utf-8"))
        if "phase2_bouchard2013_256ch_ecog" not in composed and p2_p.exists():
            composed["phase2_bouchard2013_256ch_ecog"] = json.loads(
                p2_p.read_text(encoding="utf-8")
            )
    return composed


def _extract_v1_suite_entry(v1_master: dict[str, Any], canonical_key: str) -> dict[str, Any] | None:
    p1 = v1_master.get("phase1", {})
    p2 = v1_master.get("phase2_bouchard2013_256ch_ecog", {})
    mapping: dict[str, Any] = {
        "angrick_50words": p1.get("angrick2025_50words_and_17m_drift"),
        "angrick_ngsls": p1.get("angrick2025_ngsls_700w_openvocab"),
        "bouchard_EC2": p2.get("EC2"),
        "bouchard_GP31": p2.get("GP31"),
    }
    entry = mapping.get(canonical_key)
    return entry if isinstance(entry, dict) else None


def _build_synthetic_smoke_suite(
    *,
    suite_name: str,
    dataset: str,
    subject_id: str,
    n_raw: int,
    t_50: int,
    words: tuple[str, ...],
    has_mel: bool,
    is_cv_syllable: bool,
    n_train: int,
    n_val: int,
    n_test: int,
    seed: int,
) -> IEEGDatasetSuite:
    """Construct realistic zero-leakage synthetic `IEEGDatasetSuite` for offline `< 60 s` smoke."""
    rng = np.random.default_rng(seed)
    t_500 = t_50 * 10

    if n_raw == 128 and dataset == "Angrick2025Real":
        _, ubm_pos, stu_coords = _build_angrick_128ch_anatomical_coords()
        coord_space = "planar_2x8x8_cortical_template_mm"
        bip_topo = "ecog_2d_grid_4mm_adjacent"
    elif n_raw == 256 and dataset == "Bouchard2013Functional":
        xyz_mm = np.zeros((256, 3), dtype=np.float32)
        for idx in range(256):
            r, c = idx // 16, idx % 16
            xyz_mm[idx] = np.array(
                [-52.0, -24.0 + float(r) * 4.0, 12.0 + float(c) * 4.0], dtype=np.float32
            )
        ubm_pos = (xyz_mm * UBM_POSITION_FACTOR_MM_TO_SCALED_M).astype(np.float32)
        bip256 = build_ecog_2d_grid_bipolar_pairs(16, 16)
        stu_coords = _build_bipolar_coords_from_xyz_mm(xyz_mm, bip256)
        coord_space = "planar_16x16_cortical_template_mm"
        bip_topo = "ecog_2d_grid_4mm_adjacent"
    else:
        # 3D-sEEG multi-shaft geometry matching Dutch-iBIDS contact counts (e.g., 127, 54, 24)
        ch_names: list[str] = []
        xyz_list: list[tuple[float, float, float]] = []
        shaft_idx = 0
        rem = n_raw
        while rem > 0:
            n_on_shaft = min(10, rem)
            s_tag = f"S{chr(65 + (shaft_idx % 20))}"
            for k in range(n_on_shaft):
                ch_names.append(f"{s_tag}{k + 1}")
                xyz_list.append(
                    (
                        -42.0 + 3.5 * float(k),
                        -18.0 + 5.0 * float(shaft_idx),
                        10.0 + 2.0 * float(k),
                    )
                )
            rem -= n_on_shaft
            shaft_idx += 1
        xyz_seeg = np.asarray(xyz_list, dtype=np.float32)
        ubm_pos = (xyz_seeg * UBM_POSITION_FACTOR_MM_TO_SCALED_M).astype(np.float32)
        bip_seeg = build_seeg_bipolar_pairs(tuple(ch_names))
        stu_coords = _build_bipolar_coords_from_xyz_mm(xyz_seeg, bip_seeg)
        coord_space = "subject_native_acpc_mm"
        bip_topo = "seeg_1d_shaft_adjacent"

    n_causal = int(stu_coords.shape[0])
    word_templates_50 = [
        rng.normal(0.0, 0.9, size=(t_50, n_causal)).astype(np.float32) for _ in words
    ]
    word_templates_500 = [
        rng.normal(0.0, 0.9, size=(n_raw, t_500)).astype(np.float32) for _ in words
    ]

    def _make_trial(tid: str, split: str, w_idx: int) -> IEEGSpeechTrial:
        word = words[w_idx % len(words)]
        if is_cv_syllable and len(word) >= 3:
            c_id = int(PHONEME_STR_TO_B2T_ID.get(word[:-2].upper(), 2))
            v_map = {"aa": "AA", "ee": "IY", "oo": "UW"}
            v_id = int(PHONEME_STR_TO_B2T_ID.get(v_map.get(word[-2:], "AA"), 1))
            phn_ctc = np.asarray([c_id, v_id], dtype=np.int64)
            c_start = max(4, t_50 // 5)
            cv_frame = max(c_start + 4, t_50 // 2)
            v_end = min(t_50 - 4, (4 * t_50) // 5)
            frame_phn = np.full((t_50,), B2T_SIL_ID, dtype=np.int64)
            frame_phn[c_start:cv_frame] = c_id
            frame_phn[cv_frame:v_end] = v_id
        else:
            phn_ctc = english_text_to_b2t_phonemes(word)[:6]
            cv_frame = -1
            c_start = max(4, t_50 // 5)
            v_end = min(t_50 - 4, (4 * t_50) // 5)
            frame_phn = np.full((t_50,), B2T_SIL_ID, dtype=np.int64)
            span = max(1, v_end - c_start)
            for f_i in range(span):
                p_pos = min(len(phn_ctc) - 1, (f_i * len(phn_ctc)) // span)
                frame_phn[c_start + f_i] = int(phn_ctc[p_pos])

        pro_50 = np.zeros((t_50, 3), dtype=np.float32)
        pro_50[:, 1] = -1.2
        pro_50[c_start:v_end, 0] = 0.2
        pro_50[c_start:v_end, 1] = 0.45
        pro_50[c_start:v_end, 2] = 1.0

        c_sig = (
            word_templates_50[w_idx % len(words)]
            + rng.normal(0.0, 0.15, size=(t_50, n_causal)).astype(np.float32)
        ).astype(np.float16)
        u_sig = (
            word_templates_500[w_idx % len(words)]
            + rng.normal(0.0, 0.15, size=(n_raw, t_500)).astype(np.float32)
        ).astype(np.float16)

        mel_f16 = None
        if has_mel:
            mel = rng.normal(-0.4, 0.15, size=(t_50, 100)).astype(np.float32)
            mel[c_start:v_end, :50] += 0.85
            mel[c_start : min(v_end, c_start + 5), 50:] += 1.20
            mel_f16 = mel.astype(np.float16)

        return IEEGSpeechTrial(
            trial_id=tid,
            dataset=dataset,
            subject_id=subject_id,
            session_id="s01",
            split=split,
            text=word,
            phoneme_ids_ctc=phn_ctc,
            frame_phn_50hz=frame_phn,
            ieeg_500hz_f16=u_sig,
            causal_50hz_f16=c_sig,
            prosody_50hz=pro_50,
            mel_norm_50hz_f16=mel_f16,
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
        channel_valid_mask=np.ones((n_raw,), dtype=np.bool_),
        train_trials=tuple(
            _make_trial(f"{suite_name}_tr{i:03d}", "train", i) for i in range(n_train)
        ),
        val_trials=tuple(_make_trial(f"{suite_name}_va{i:03d}", "val", i) for i in range(n_val)),
        test_trials=tuple(_make_trial(f"{suite_name}_te{i:03d}", "test", i) for i in range(n_test)),
        lexicon_words=words,
        coordinate_space=coord_space,
        bipolar_topology=bip_topo,
    )


def _cap_suite_for_smoke(
    suite: IEEGDatasetSuite,
    cache_dir: Path,
    *,
    max_train: int = 12,
    max_val: int = 4,
    max_test: int = 4,
) -> tuple[IEEGDatasetSuite, Path]:
    """Bound trial counts in `--smoke` so even real staged suites run in `< 60 s`."""
    if (
        len(suite.train_trials) <= max_train
        and len(suite.val_trials) <= max_val
        and len(suite.test_trials) <= max_test
        and (cache_dir / "suite_manifest.json").exists()
    ):
        return suite, cache_dir
    trimmed = IEEGDatasetSuite(
        suite_name=suite.suite_name,
        dataset=suite.dataset,
        subject_id=suite.subject_id,
        n_raw_channels=suite.n_raw_channels,
        n_causal_channels=suite.n_causal_channels,
        ubm_channel_positions=suite.ubm_channel_positions,
        student_coords_n4=suite.student_coords_n4,
        channel_valid_mask=suite.channel_valid_mask,
        train_trials=suite.train_trials[:max_train],
        val_trials=suite.val_trials[:max_val],
        test_trials=suite.test_trials[:max_test],
        drift_calib_trials=suite.drift_calib_trials[:max_val],
        drift_eval_trials=suite.drift_eval_trials[:max_test],
        lexicon_words=suite.lexicon_words,
        coordinate_space=suite.coordinate_space,
        bipolar_topology=suite.bipolar_topology,
        ubm_rob_median=suite.ubm_rob_median,
        ubm_rob_iqr=suite.ubm_rob_iqr,
    )
    _save_suite_cache(cache_dir, trimmed)
    return trimmed, cache_dir


def _ensure_physical_2d_bipolar_ecog(
    suite: IEEGDatasetSuite,
    cache_dir: Path,
) -> IEEGDatasetSuite:
    """Upgrade legacy 1D row-wrapped ECoG suites to zero-row-wrap 2D physical bipolar."""
    if suite.dataset not in ("Angrick2025Real", "Bouchard2013Functional"):
        return suite
    if suite.bipolar_topology.startswith("ecog_2d_grid_"):
        return suite
    upgraded = upgrade_suite_to_physical_2d_bipolar(suite)
    if upgraded is not suite:
        _save_suite_cache(cache_dir, upgraded)
    return upgraded


def _resolve_m1_suites(
    paths: StoragePaths,
    voice_ctx: _VoiceStackContext,
    *,
    smoke: bool,
) -> dict[str, tuple[IEEGDatasetSuite, Path]]:
    """Resolve `(suite, suite_cache_dir)` for the 4 Stage M1 clinical suites."""
    if not smoke:
        ang = build_or_load_angrick2025_suites(
            paths, voice_ctx.prior_bundle.mel_scaler, smoke=False
        )
        bouch = build_or_load_bouchard2013_suites(
            paths, subjects=("EC2", "GP31"), smoke=False, cleanup_raw_nwb=True
        )
        raw_map: dict[str, tuple[IEEGDatasetSuite, Path]] = {
            "bouchard_GP31": (
                bouch["GP31"],
                paths.processed_dir / "ubm_bouchard2013" / "GP31",
            ),
            "bouchard_EC2": (
                bouch["EC2"],
                paths.processed_dir / "ubm_bouchard2013" / "EC2",
            ),
            "angrick_50words": (
                ang["angrick_50words"],
                paths.processed_dir / "ubm_angrick_50words",
            ),
            "angrick_ngsls": (
                ang["angrick_ngsls_openvocab"],
                paths.processed_dir / "ubm_angrick_ngsls",
            ),
        }
        return {
            k: (_ensure_physical_2d_bipolar_ecog(s, cdir), cdir)
            for k, (s, cdir) in raw_map.items()
        }

    smoke_cache_root = paths.processed_dir / "v51_smoke_suites"
    real_candidates: dict[str, Path] = {
        "bouchard_GP31": paths.processed_dir / "ubm_bouchard2013" / "GP31",
        "bouchard_EC2": paths.processed_dir / "ubm_bouchard2013" / "EC2",
        "angrick_50words": paths.processed_dir / "ubm_angrick_50words",
        "angrick_ngsls": paths.processed_dir / "ubm_angrick_ngsls",
    }
    specs: tuple[tuple[str, str, str, str, int, int, tuple[str, ...], bool, bool, int], ...] = (
        (
            "bouchard_GP31",
            "bouchard_GP31",
            "Bouchard2013Functional",
            "GP31",
            256,
            50,
            ("baa", "daa", "gaa", "see"),
            False,
            True,
            101,
        ),
        (
            "bouchard_EC2",
            "bouchard_EC2",
            "Bouchard2013Functional",
            "EC2",
            256,
            50,
            ("baa", "daa", "gaa", "see"),
            False,
            True,
            102,
        ),
        (
            "angrick_50words",
            "angrick_50words",
            "Angrick2025Real",
            "corticom_als01",
            128,
            50,
            ("yes", "no", "help", "glasses"),
            True,
            False,
            103,
        ),
        (
            "angrick_ngsls",
            "angrick_NGSLSWordReading",
            "Angrick2025Real",
            "corticom_als01",
            128,
            50,
            ("time", "person", "world", "hand"),
            True,
            False,
            104,
        ),
    )

    resolved: dict[str, tuple[IEEGDatasetSuite, Path]] = {}
    for key, s_name, ds, subj, n_raw, t50, words, has_mel, is_cv, s_seed in specs:
        s_dir = smoke_cache_root / key
        if (s_dir / "suite_manifest.json").exists():
            resolved[key] = (_load_suite_cache(s_dir), s_dir)
        elif (real_candidates[key] / "suite_manifest.json").exists():
            full_s = _load_suite_cache(real_candidates[key])
            resolved[key] = _cap_suite_for_smoke(full_s, s_dir, max_train=8, max_val=4, max_test=4)
        else:
            syn_s = _build_synthetic_smoke_suite(
                suite_name=s_name,
                dataset=ds,
                subject_id=subj,
                n_raw=n_raw,
                t_50=t50,
                words=words,
                has_mel=has_mel,
                is_cv_syllable=is_cv,
                n_train=8,
                n_val=4,
                n_test=4,
                seed=s_seed,
            )
            _save_suite_cache(s_dir, syn_s)
            resolved[key] = (syn_s, s_dir)
    return resolved


def _resolve_m2_multicohort_suites(
    paths: StoragePaths,
    voice_ctx: _VoiceStackContext,
    *,
    smoke: bool,
) -> tuple[
    dict[str, tuple[IEEGDatasetSuite, Path]],
    dict[str, tuple[IEEGDatasetSuite, Path]],
    tuple[IEEGDatasetSuite, Path],
]:
    """Resolve `(held_in_12_map, held_out_3_map, angrick_ngsls_pair)` for Stage M2A."""
    m1_map = _resolve_m1_suites(paths, voice_ctx, smoke=smoke)
    if not smoke:
        ang_syl = build_or_load_angrick2025_syllables_suite(
            paths, voice_ctx.prior_bundle.mel_scaler, smoke=False
        )
        ang_syl_dir = paths.processed_dir / "ubm_angrick_syllables"
        bouch_all = build_or_load_bouchard2013_suites(
            paths,
            subjects=("EC2", "EC9", "GP31", "GP33"),
            smoke=False,
            cleanup_raw_nwb=True,
        )
        b_root = paths.processed_dir / "ubm_bouchard2013"
        dutch_all = build_or_load_dutch10_v5_suites(
            paths, voice_ctx.prior_bundle.mel_scaler, voice_ctx.mel_judge, smoke=False
        )
        d_root = paths.processed_dir / "ubm_dutch10_v5"

        held_in: dict[str, tuple[IEEGDatasetSuite, Path]] = {
            "angrick_50words": m1_map["angrick_50words"],
            "angrick_syllables": (
                _ensure_physical_2d_bipolar_ecog(ang_syl, ang_syl_dir),
                ang_syl_dir,
            ),
            "bouchard_EC2": (
                _ensure_physical_2d_bipolar_ecog(bouch_all["EC2"], b_root / "EC2"),
                b_root / "EC2",
            ),
            "bouchard_EC9": (
                _ensure_physical_2d_bipolar_ecog(bouch_all["EC9"], b_root / "EC9"),
                b_root / "EC9",
            ),
            "bouchard_GP31": (
                _ensure_physical_2d_bipolar_ecog(bouch_all["GP31"], b_root / "GP31"),
                b_root / "GP31",
            ),
        }
        for sid in sorted(dutch_all):
            if sid not in DUTCH_HELDOUT_IDS:
                held_in[f"dutch_{sid}"] = (dutch_all[sid], d_root / sid)

        held_out: dict[str, tuple[IEEGDatasetSuite, Path]] = {
            "bouchard_GP33": (
                _ensure_physical_2d_bipolar_ecog(bouch_all["GP33"], b_root / "GP33"),
                b_root / "GP33",
            ),
            "dutch_sub-03": (dutch_all["sub-03"], d_root / "sub-03"),
            "dutch_sub-08": (dutch_all["sub-08"], d_root / "sub-08"),
        }
        return held_in, held_out, m1_map["angrick_ngsls"]

    smoke_root = paths.processed_dir / "v51_smoke_suites"

    def _get_or_mk_smoke(
        key: str,
        suite_name: str,
        dataset: str,
        subject_id: str,
        n_raw: int,
        words: tuple[str, ...],
        has_mel: bool,
        is_cv: bool,
        n_train: int,
        seed: int,
    ) -> tuple[IEEGDatasetSuite, Path]:
        s_dir = smoke_root / key
        if (s_dir / "suite_manifest.json").exists():
            return (_load_suite_cache(s_dir), s_dir)
        syn = _build_synthetic_smoke_suite(
            suite_name=suite_name,
            dataset=dataset,
            subject_id=subject_id,
            n_raw=n_raw,
            t_50=50,
            words=words,
            has_mel=has_mel,
            is_cv_syllable=is_cv,
            n_train=n_train,
            n_val=4,
            n_test=4,
            seed=seed,
        )
        _save_suite_cache(s_dir, syn)
        return (syn, s_dir)

    held_in_smoke: dict[str, tuple[IEEGDatasetSuite, Path]] = {
        "angrick_50words": m1_map["angrick_50words"],
        "angrick_syllables": _get_or_mk_smoke(
            "angrick_syllables",
            "angrick_SyllableRepetition",
            "Angrick2025Real",
            "corticom_als01",
            128,
            ("baa", "daa", "gaa", "paa"),
            True,
            True,
            8,
            201,
        ),
        "bouchard_EC2": m1_map["bouchard_EC2"],
        "bouchard_EC9": _get_or_mk_smoke(
            "bouchard_EC9",
            "bouchard_EC9",
            "Bouchard2013Functional",
            "EC9",
            256,
            ("baa", "daa", "gaa", "see"),
            False,
            True,
            8,
            202,
        ),
        "bouchard_GP31": m1_map["bouchard_GP31"],
    }
    for idx_d, sid in enumerate(s for s in ALL_DUTCH_IDS if s not in DUTCH_HELDOUT_IDS):
        held_in_smoke[f"dutch_{sid}"] = _get_or_mk_smoke(
            f"dutch_{sid}",
            f"dutch_{sid}",
            "Dutch-iBIDS",
            sid,
            24,
            ("een", "twee", "drie", "vier"),
            True,
            False,
            6,
            300 + idx_d,
        )

    # Unseen Held-Out brains get `n_train=26` so BOTH `10_trials` and `25_trials` budgets run!
    held_out_smoke: dict[str, tuple[IEEGDatasetSuite, Path]] = {
        "bouchard_GP33": _get_or_mk_smoke(
            "bouchard_GP33",
            "bouchard_GP33",
            "Bouchard2013Functional",
            "GP33",
            256,
            ("baa", "daa", "gaa", "see"),
            False,
            True,
            26,
            401,
        ),
        "dutch_sub-03": _get_or_mk_smoke(
            "dutch_sub-03",
            "dutch_sub-03",
            "Dutch-iBIDS",
            "sub-03",
            127,
            ("een", "twee", "drie", "vier"),
            True,
            False,
            26,
            403,
        ),
        "dutch_sub-08": _get_or_mk_smoke(
            "dutch_sub-08",
            "dutch_sub-08",
            "Dutch-iBIDS",
            "sub-08",
            54,
            ("een", "twee", "drie", "vier"),
            True,
            False,
            26,
            408,
        ),
    }
    return held_in_smoke, held_out_smoke, m1_map["angrick_ngsls"]


def ensure_ubm_teacher_targets(
    suite: IEEGDatasetSuite,
    suite_cache_dir: Path,
    *,
    out_teacher_dir: Path,
    ubm_python: Path,
    worker_script: Path,
    ubm_sizes: Sequence[str],
    primary_size: str,
    probe_steps: int,
    lora_steps: int,
    batch_size: int,
    smoke: bool = False,
    force_recompute: bool = False,
    legacy_teacher_dirs: Sequence[Path] = (),
) -> tuple[dict[str, tuple[Float32Array, Float32Array]], dict[str, Any]]:
    """Load cached `train`-only UBM teacher targets or invoke isolated `.venv_ubm` worker.

    Enforces strict zero leakage: asserts 0 `val_trials` and 0 `test_trials` IDs ever enter
    `teacher_map`.
    """
    target_npz_path: Path | None = None
    summary_path: Path | None = None

    if not force_recompute:
        for cand_dir in (out_teacher_dir, *legacy_teacher_dirs):
            cand_npz = cand_dir / "train_teacher_targets.npz"
            if cand_npz.exists():
                target_npz_path = cand_npz
                cand_sum = cand_dir / "ubm_worker_summary.json"
                if cand_sum.exists():
                    summary_path = cand_sum
                break

    if target_npz_path is None:
        if not (suite_cache_dir / "suite_manifest.json").exists():
            _save_suite_cache(suite_cache_dir, suite)
        out_teacher_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(ubm_python),
            str(worker_script),
            "--suite-cache-dir",
            str(suite_cache_dir),
            "--out-dir",
            str(out_teacher_dir),
            "--sizes",
            *list(ubm_sizes),
            "--primary-size",
            primary_size,
            "--probe-steps",
            str(probe_steps),
            "--lora-steps",
            str(lora_steps),
            "--batch-size",
            str(batch_size),
        ]
        if smoke:
            cmd.append("--mock-ubm")
        print(f"[UBM Teacher Cache] Running worker for {suite.suite_name} ...", flush=True)
        subprocess.run(cmd, check=True)
        target_npz_path = out_teacher_dir / "train_teacher_targets.npz"
        summary_path = out_teacher_dir / "ubm_worker_summary.json"

    z_tr = np.load(target_npz_path, allow_pickle=False)
    forbidden_ids = {
        t.trial_id
        for t in (
            *suite.val_trials,
            *suite.test_trials,
            *suite.drift_calib_trials,
            *suite.drift_eval_trials,
        )
    }
    for fid in forbidden_ids:
        if f"{fid}__lat" in z_tr or f"{fid}__phn" in z_tr:
            raise RuntimeError(
                f"ZERO-LEAKAGE VIOLATION: non-train trial {fid!r} found in {target_npz_path}"
            )

    teacher_map: dict[str, tuple[Float32Array, Float32Array]] = {}
    for tr in suite.train_trials:
        k_lat = f"{tr.trial_id}__lat"
        k_phn = f"{tr.trial_id}__phn"
        if k_lat in z_tr and k_phn in z_tr:
            teacher_map[tr.trial_id] = (
                np.asarray(z_tr[k_lat], dtype=np.float32),
                np.asarray(z_tr[k_phn], dtype=np.float32),
            )

    assert set(teacher_map).isdisjoint(forbidden_ids)
    worker_meta: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if (summary_path is not None and summary_path.exists())
        else {"cached_npz": target_npz_path.name}
    )
    return teacher_map, worker_meta


def _collate_student_batch_v51(
    trials: Sequence[IEEGSpeechTrial],
    device: torch.device,
    teacher_map: dict[str, tuple[Float32Array, Float32Array]] | None = None,
) -> dict[str, Any]:
    """Collate `50 Hz` causal trials with optional `train`-only teacher targets & `100-bin Mel`."""
    bsz = len(trials)
    n_c = int(trials[0].causal_50hz_f16.shape[1])
    max_t = max(8, max((int(t.causal_50hz_f16.shape[0]) // 4) * 4 for t in trials))

    x_np = np.zeros((bsz, max_t, n_c), dtype=np.float32)
    phn_np = np.full((bsz, max_t), -100, dtype=np.int64)
    pro_np = np.zeros((bsz, max_t, 3), dtype=np.float32)
    lens_np = np.zeros((bsz,), dtype=np.int64)
    ctc_list: list[Int64Array] = []
    ctc_lens: list[int] = []

    has_teach = teacher_map is not None and all(t.trial_id in teacher_map for t in trials)
    t_phn_np = np.zeros((bsz, max_t, B2T_NUM_PHONEMES), dtype=np.float32) if has_teach else None
    t_lat_np = np.zeros((bsz, max_t, 384), dtype=np.float32) if has_teach else None

    mel_valid_np = np.zeros((bsz,), dtype=np.bool_)
    any_mel = any(t.mel_norm_50hz_f16 is not None for t in trials)
    mel_np = np.zeros((bsz, max_t, 100), dtype=np.float32) if any_mel else None

    for i, tr in enumerate(trials):
        tu = max(4, min(max_t, (int(tr.causal_50hz_f16.shape[0]) // 4) * 4))
        x_np[i, :tu] = tr.causal_50hz_f16[:tu].astype(np.float32)
        phn_np[i, :tu] = tr.frame_phn_50hz[:tu]
        pro_np[i, :tu] = tr.prosody_50hz[:tu]
        lens_np[i] = tu
        max_c = max(1, (tu // 4) - 1)
        c_trim = tr.phoneme_ids_ctc[:max_c]
        ctc_list.append(c_trim)
        ctc_lens.append(len(c_trim))

        if has_teach and teacher_map is not None and t_phn_np is not None and t_lat_np is not None:
            t_lat, t_phn = teacher_map[tr.trial_id]
            tl = min(tu, t_phn.shape[0], t_lat.shape[0])
            t_phn_np[i, :tl] = t_phn[:tl]
            t_lat_np[i, :tl] = t_lat[:tl]

        if mel_np is not None and tr.mel_norm_50hz_f16 is not None:
            ml = min(tu, int(tr.mel_norm_50hz_f16.shape[0]))
            if ml >= 4:
                mel_np[i, :ml] = tr.mel_norm_50hz_f16[:ml].astype(np.float32)
                mel_valid_np[i] = True

    return {
        "x_50": torch.from_numpy(x_np).to(device),
        "frame_phn": torch.from_numpy(phn_np).to(device),
        "prosody": torch.from_numpy(pro_np).to(device),
        "lens_50": torch.from_numpy(lens_np).to(device),
        "ctc_cat": torch.from_numpy(np.concatenate(ctc_list, axis=0)).to(device),
        "ctc_lens": torch.tensor(ctc_lens, dtype=torch.long, device=device),
        "teacher_phn": torch.from_numpy(t_phn_np).to(device) if t_phn_np is not None else None,
        "teacher_lat": torch.from_numpy(t_lat_np).to(device) if t_lat_np is not None else None,
        "mel_50": torch.from_numpy(mel_np).to(device) if mel_np is not None else None,
        "mel_valid": torch.from_numpy(mel_valid_np).to(device),
    }


def _train_causal_student(
    train_trials: Sequence[IEEGSpeechTrial],
    val_trials: Sequence[IEEGSpeechTrial],
    student_coords_n4: Float32Array,
    device: torch.device,
    *,
    cfg: CausalStudentConfig,
    weights: DistillationLossWeights,
    steps: int,
    batch_size: int,
    modality_id: int = 1,
    teacher_map: dict[str, tuple[Float32Array, Float32Array]] | None = None,
    frozen_mel_phn_head: nn.Module | None = None,
    input_noise_std: float = 0.15,
    seed: int = 42,
) -> tuple[CausalDistilledIEEGStudent, dict[str, float]]:
    """Train strictly causal `CausalDistilledIEEGStudent` with `val`-only checkpoint selection."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    student = CausalDistilledIEEGStudent(cfg).to(device)
    # Re-anchor RNG after model construction so optional train-only heads (`mel_aux_head`)
    # never perturb training noise draws while keeping backbone weight init bitwise identical.
    torch.manual_seed(seed + 10_000)
    coords_t = torch.from_numpy(student_coords_n4).to(device)
    mel_head_dev = (
        frozen_mel_phn_head.to(device).eval()
        if (frozen_mel_phn_head is not None and weights.mel_perceptual_weight > 0.0)
        else None
    )

    opt = torch.optim.AdamW(student.parameters(), lr=1.2e-3, weight_decay=1.5e-2, eps=1e-4)
    val_sup_w = DistillationLossWeights(
        kd_kl_weight=0.0,
        feat_cos_weight=0.0,
        kd_mode="frame",
        boundary_ce_boost=1.0,
        mel_aux_weight=0.0,
        mel_flux_weight=0.0,
        mel_perceptual_weight=0.0,
    )
    best_val_loss = float("inf")
    best_sd: dict[str, torch.Tensor] | None = None
    val_chk = max(8, steps // 5)
    last_metrics: dict[str, float] = {}
    t0 = time.perf_counter()

    student.train()
    for step in range(1, steps + 1):
        prog = float(step) / float(max(1, steps))
        lr_mul = 0.08 + 0.46 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = 1.2e-3 * lr_mul

        bsz = min(batch_size, len(train_trials))
        sel = rng.choice(len(train_trials), size=bsz, replace=(len(train_trials) < bsz))
        pk = _collate_student_batch_v51(
            [train_trials[int(i)] for i in sel],
            device=device,
            teacher_map=teacher_map,
        )
        x_noisy = pk["x_50"] + input_noise_std * torch.randn_like(pk["x_50"])
        out = student.forward_batch(x_noisy, channel_coords_nc=coords_t, modality_id=modality_id)
        loss, last_metrics = compute_causal_distillation_loss(
            out,
            lens_50hz=pk["lens_50"],
            ctc_targets_1d=pk["ctc_cat"],
            ctc_target_lens=pk["ctc_lens"],
            frame_phn_50hz=pk["frame_phn"],
            prosody_tgt_50hz=pk["prosody"],
            teacher_phn_logits_50hz=pk["teacher_phn"],
            teacher_latent_50hz=pk["teacher_lat"],
            mel_tgt_50hz=pk["mel_50"],
            mel_valid_trials=pk["mel_valid"],
            frozen_mel_phn_head=mel_head_dev,
            weights=weights,
        )
        opt.zero_grad(set_to_none=True)
        torch.autograd.backward(loss)
        nn.utils.clip_grad_norm_(student.parameters(), max_norm=2.0)
        opt.step()

        if val_trials and (step % val_chk == 0 or step == steps):
            student.eval()
            v_losses: list[float] = []
            with torch.no_grad():
                for vs0 in range(0, min(64, len(val_trials)), batch_size):
                    v_pk = _collate_student_batch_v51(
                        val_trials[vs0 : vs0 + batch_size], device=device, teacher_map=None
                    )
                    v_out = student.forward_batch(
                        v_pk["x_50"], channel_coords_nc=coords_t, modality_id=modality_id
                    )
                    v_l, _ = compute_causal_distillation_loss(
                        v_out,
                        lens_50hz=v_pk["lens_50"],
                        ctc_targets_1d=v_pk["ctc_cat"],
                        ctc_target_lens=v_pk["ctc_lens"],
                        frame_phn_50hz=v_pk["frame_phn"],
                        prosody_tgt_50hz=v_pk["prosody"],
                        weights=val_sup_w,
                    )
                    v_losses.append(float(v_l.item()))
            m_vl = float(np.mean(v_losses)) if v_losses else float("inf")
            if m_vl < best_val_loss:
                best_val_loss = m_vl
                best_sd = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
            student.train()

    if best_sd is not None:
        student.load_state_dict(best_sd)
    student.eval()
    last_metrics["best_val_sup_loss"] = (
        round(best_val_loss, 4) if math.isfinite(best_val_loss) else 0.0
    )
    last_metrics["train_wall_sec"] = round(time.perf_counter() - t0, 2)
    last_metrics["num_train_trials"] = float(len(train_trials))
    return student, last_metrics


def _train_causal_gru_baseline(
    train_trials: Sequence[IEEGSpeechTrial],
    val_trials: Sequence[IEEGSpeechTrial],
    device: torch.device,
    *,
    cfg: CausalGRUBaselineConfig,
    steps: int,
    batch_size: int,
    input_noise_std: float = 0.15,
    seed: int = 42,
) -> tuple[CausalGRUCTCIeegBaseline, dict[str, float]]:
    """Train strictly causal 2-layer GRU-CTC attribution baseline with `val`-only selection."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = CausalGRUCTCIeegBaseline(cfg).to(device)
    torch.manual_seed(seed + 10_000)

    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1.5e-2, eps=1e-4)
    sup_w = DistillationLossWeights(
        kd_kl_weight=0.0,
        feat_cos_weight=0.0,
        kd_mode="frame",
        boundary_ce_boost=1.0,
        mel_aux_weight=0.0,
        mel_flux_weight=0.0,
        mel_perceptual_weight=0.0,
    )
    best_val_loss = float("inf")
    best_sd: dict[str, torch.Tensor] | None = None
    val_chk = max(8, steps // 5)
    last_metrics: dict[str, float] = {}
    t0 = time.perf_counter()

    model.train()
    for step in range(1, steps + 1):
        prog = float(step) / float(max(1, steps))
        lr_mul = 0.08 + 0.46 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = 1.2e-3 * lr_mul

        bsz = min(batch_size, len(train_trials))
        sel = rng.choice(len(train_trials), size=bsz, replace=(len(train_trials) < bsz))
        pk = _collate_student_batch_v51(
            [train_trials[int(i)] for i in sel],
            device=device,
            teacher_map=None,
        )
        x_noisy = pk["x_50"] + input_noise_std * torch.randn_like(pk["x_50"])
        out = model.forward_batch(x_noisy)
        loss, last_metrics = compute_causal_distillation_loss(
            out,
            lens_50hz=pk["lens_50"],
            ctc_targets_1d=pk["ctc_cat"],
            ctc_target_lens=pk["ctc_lens"],
            frame_phn_50hz=pk["frame_phn"],
            prosody_tgt_50hz=pk["prosody"],
            weights=sup_w,
        )
        opt.zero_grad(set_to_none=True)
        torch.autograd.backward(loss)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        opt.step()

        if val_trials and (step % val_chk == 0 or step == steps):
            model.eval()
            v_losses: list[float] = []
            with torch.no_grad():
                for vs0 in range(0, min(64, len(val_trials)), batch_size):
                    v_pk = _collate_student_batch_v51(
                        val_trials[vs0 : vs0 + batch_size], device=device, teacher_map=None
                    )
                    v_out = model.forward_batch(v_pk["x_50"])
                    v_l, _ = compute_causal_distillation_loss(
                        v_out,
                        lens_50hz=v_pk["lens_50"],
                        ctc_targets_1d=v_pk["ctc_cat"],
                        ctc_target_lens=v_pk["ctc_lens"],
                        frame_phn_50hz=v_pk["frame_phn"],
                        prosody_tgt_50hz=v_pk["prosody"],
                        weights=sup_w,
                    )
                    v_losses.append(float(v_l.item()))
            m_vl = float(np.mean(v_losses)) if v_losses else float("inf")
            if m_vl < best_val_loss:
                best_val_loss = m_vl
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.train()

    if best_sd is not None:
        model.load_state_dict(best_sd)
    model.eval()
    last_metrics["best_val_sup_loss"] = (
        round(best_val_loss, 4) if math.isfinite(best_val_loss) else 0.0
    )
    last_metrics["train_wall_sec"] = round(time.perf_counter() - t0, 2)
    last_metrics["num_train_trials"] = float(len(train_trials))
    last_metrics["param_count"] = float(sum(p.numel() for p in model.parameters()))
    return model, last_metrics


@torch.no_grad()
def _predict_student_with_modality(
    student: CausalDistilledIEEGStudent | CausalGRUCTCIeegBaseline,
    coords_n4: Float32Array,
    trials: Sequence[IEEGSpeechTrial],
    device: torch.device,
    *,
    modality_id: int = 1,
) -> tuple[list[Float32Array], list[Float32Array], list[Float32Array]]:
    student.eval()
    coords_t = torch.from_numpy(coords_n4).to(device)
    p12_list: list[Float32Array] = []
    p50_list: list[Float32Array] = []
    pro_list: list[Float32Array] = []
    for tr in trials:
        x_t = torch.from_numpy(tr.causal_50hz_f16.astype(np.float32)).unsqueeze(0).to(device)
        out = student.forward_batch(x_t, channel_coords_nc=coords_t, modality_id=modality_id)
        p12_list.append(out.phn_logits_12_5hz[0].cpu().numpy().astype(np.float32))
        p50_list.append(out.phn_logits_50hz[0].cpu().numpy().astype(np.float32))
        pro_list.append(out.prosody_pred_50hz[0].cpu().numpy().astype(np.float32))
    return p12_list, p50_list, pro_list


def _round_stat_dict(stat: dict[str, float], digits: int = 4) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in stat.items():
        if k == "p_value":
            out[k] = round(float(v), 6)
        elif k == "n":
            out[k] = float(int(round(v)))
        else:
            out[k] = round(float(v), digits)
    return out


def _score_decoding_metrics_with_trials(
    trials: Sequence[IEEGSpeechTrial],
    pred_phn_12_list: Sequence[Float32Array],
    pred_phn_50_list: Sequence[Float32Array],
    pred_pro_50_list: Sequence[Float32Array],
    *,
    vocab_prons: Sequence[tuple[str, tuple[int, ...]]],
    ins_bonus: float = 0.85,
    blank_bias: float = 0.0,
    compute_bootstrap: bool = True,
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    """Deterministic decoding audit with de-oracled C->V MAE, blank_bias, collapse & Bootstrap."""
    pers_raw: list[float] = []
    pers_cal: list[float] = []
    hyps_raw: list[list[int]] = []
    hyps_cal: list[list[int]] = []
    text_wers: list[float] = []
    frame_accs: list[float] = []
    blind_cv_maes_ms: list[float] = []
    oracle_cv_maes_ms: list[float] = []
    vad_probs_all: list[Float32Array] = []
    vad_tgts_all: list[Float32Array] = []
    en_corrs: list[float] = []

    for tr, lp12, lp50, pro50 in zip(
        trials, pred_phn_12_list, pred_phn_50_list, pred_pro_50_list, strict=False
    ):
        hyp_raw = ctc_greedy_decode_with_blank_bias(lp12, lp50, blank_bias=0.0)
        hyp_cal = (
            hyp_raw
            if blank_bias == 0.0
            else ctc_greedy_decode_with_blank_bias(lp12, lp50, blank_bias=blank_bias)
        )
        hyps_raw.append(hyp_raw)
        hyps_cal.append(hyp_cal)

        gt_ctc = [int(x) for x in tr.phoneme_ids_ctc if 0 < int(x) < B2T_SIL_ID]
        if gt_ctc:
            pers_raw.append(phoneme_error_rate(gt_ctc, hyp_raw))
            pers_cal.append(phoneme_error_rate(gt_ctc, hyp_cal))

        if vocab_prons:
            pred_w, _ = _lexicon_best_word_from_logprobs(
                lp12, vocab_prons, lp50, ins_bonus=ins_bonus
            )
            text_wers.append(word_error_rate(tr.text, pred_w))

        t_min = min(len(tr.frame_phn_50hz), lp50.shape[0])
        if t_min > 0:
            p50_ids = np.argmax(lp50[:t_min], axis=-1)
            sp_mask = tr.frame_phn_50hz[:t_min] < B2T_SIL_ID
            if np.any(sp_mask):
                frame_accs.append(
                    float(np.mean(p50_ids[sp_mask] == tr.frame_phn_50hz[:t_min][sp_mask]))
                )
            if tr.cv_transition_frame_50hz > 0 and len(gt_ctc) == 2:
                # 1. Primary de-oracled blind C->V estimator (zero GT phoneme/window access)
                pred_blind_b = estimate_blind_cv_boundary_50hz(lp50[:t_min], pro50[:t_min])
                blind_cv_maes_ms.append(
                    abs(float(pred_blind_b - tr.cv_transition_frame_50hz)) * 20.0
                )

                # 2. Legacy v5.1.0 oracle-bounded C->V MAE retained strictly for audit comparison
                c_id, v_id = gt_ctc[0], gt_ctc[1]
                best_b = tr.cv_transition_frame_50hz
                best_sc = -1.0e18
                lo_f = max(4, tr.cv_transition_frame_50hz - 18)
                hi_f = min(t_min - 4, tr.cv_transition_frame_50hz + 18)
                for b_cand in range(lo_f, max(lo_f + 1, hi_f)):
                    sc = float(np.sum(lp50[lo_f - 2 : b_cand, c_id])) + float(
                        np.sum(lp50[b_cand : hi_f + 2, v_id])
                    )
                    if sc > best_sc:
                        best_sc = sc
                        best_b = b_cand
                oracle_cv_maes_ms.append(
                    abs(float(best_b - tr.cv_transition_frame_50hz)) * 20.0
                )

            vad_p = 1.0 / (1.0 + np.exp(-np.clip(pro50[:t_min, 2], -20.0, 20.0)))
            vad_probs_all.append(vad_p.astype(np.float32))
            vad_tgts_all.append(tr.prosody_50hz[:t_min, 2].astype(np.float32))
            en_corrs.append(_pearson_r(pro50[:t_min, 1], tr.prosody_50hz[:t_min, 1]))

    auroc = (
        _vad_auroc(np.concatenate(vad_probs_all), np.concatenate(vad_tgts_all))
        if vad_probs_all
        else 0.5
    )
    div_raw = compute_prediction_diversity_diagnostics(trials, hyps_raw)
    div_cal = (
        div_raw
        if blank_bias == 0.0
        else compute_prediction_diversity_diagnostics(trials, hyps_cal)
    )

    trial_vectors: dict[str, list[float]] = {
        "raw_per": [round(x, 6) for x in pers_raw],
        "blank_calibrated_per": [round(x, 6) for x in pers_cal],
        "decoded_text_wer": [round(x, 6) for x in text_wers],
        "blind_cv_boundary_mae_ms": [round(x, 4) for x in blind_cv_maes_ms],
        "active_frame_phn_acc": [round(x, 6) for x in frame_accs],
    }

    boot_ci: dict[str, dict[str, float]] = {}
    if compute_bootstrap:
        for mk, vec, dgs in (
            ("raw_per", pers_raw, 4),
            ("blank_calibrated_per", pers_cal, 4),
            ("decoded_text_wer", text_wers, 4),
            ("blind_cv_boundary_mae_ms", blind_cv_maes_ms, 2),
            ("active_frame_phn_acc", frame_accs, 4),
        ):
            if vec:
                boot_ci[mk] = _round_stat_dict(
                    bootstrap_confidence_interval(
                        vec, n_resamples=STAT_BOOTSTRAP_RESAMPLES, alpha=0.05, seed=42
                    ),
                    digits=dgs,
                )

    metrics: dict[str, Any] = {
        "num_eval_trials": len(trials),
        "raw_per": round(float(np.mean(pers_raw)), 4) if pers_raw else None,
        "blank_calibrated_per": round(float(np.mean(pers_cal)), 4) if pers_cal else None,
        "blank_bias_val_calibrated": round(float(blank_bias), 4),
        "decoded_text_wer": round(float(np.mean(text_wers)), 4) if text_wers else None,
        "active_frame_phn_acc": round(float(np.mean(frame_accs)), 4) if frame_accs else None,
        "blind_cv_boundary_mae_ms": (
            round(float(np.mean(blind_cv_maes_ms)), 2) if blind_cv_maes_ms else None
        ),
        "cv_boundary_mae_ms": (
            round(float(np.mean(oracle_cv_maes_ms)), 2) if oracle_cv_maes_ms else None
        ),
        "vad_auroc": round(auroc, 4),
        "energy_pearson_r": round(float(np.mean(en_corrs)), 4) if en_corrs else 0.0,
        "diversity_diagnostics": {
            **div_raw,
            "pred_phoneme_entropy_bits": round(float(div_raw["pred_phoneme_entropy_bits"]), 4),
            "top1_sequence_collapse_rate": round(
                float(div_raw["top1_sequence_collapse_rate"]), 4
            ),
            "empty_prediction_rate": round(float(div_raw["empty_prediction_rate"]), 4),
            "majority_single_phoneme_baseline_per": round(
                float(div_raw["majority_single_phoneme_baseline_per"]), 4
            ),
        },
        "diversity_diagnostics_blank_calibrated": {
            **div_cal,
            "pred_phoneme_entropy_bits": round(float(div_cal["pred_phoneme_entropy_bits"]), 4),
            "top1_sequence_collapse_rate": round(
                float(div_cal["top1_sequence_collapse_rate"]), 4
            ),
            "empty_prediction_rate": round(float(div_cal["empty_prediction_rate"]), 4),
            "majority_single_phoneme_baseline_per": round(
                float(div_cal["majority_single_phoneme_baseline_per"]), 4
            ),
        },
        "bootstrap_ci95": boot_ci,
    }
    return metrics, trial_vectors


def _score_decoding_metrics(
    trials: Sequence[IEEGSpeechTrial],
    pred_phn_12_list: Sequence[Float32Array],
    pred_phn_50_list: Sequence[Float32Array],
    pred_pro_50_list: Sequence[Float32Array],
    *,
    vocab_prons: Sequence[tuple[str, tuple[int, ...]]],
    ins_bonus: float = 0.85,
    blank_bias: float = 0.0,
    compute_bootstrap: bool = True,
) -> dict[str, Any]:
    """Fast deterministic neural decoding audit (`PER`, `blank_cal_PER`, `blind C->V MAE`)."""
    metrics, _ = _score_decoding_metrics_with_trials(
        trials,
        pred_phn_12_list,
        pred_phn_50_list,
        pred_pro_50_list,
        vocab_prons=vocab_prons,
        ins_bonus=ins_bonus,
        blank_bias=blank_bias,
        compute_bootstrap=compute_bootstrap,
    )
    return metrics


def _mean_trial_vectors_across_seeds(
    trial_vecs_by_seed: Sequence[dict[str, list[float]]],
) -> dict[str, list[float]]:
    """Average per-trial metric vectors across seeds (unit of inference = independent trial)."""
    if not trial_vecs_by_seed:
        return {}
    keys = sorted({k for tv in trial_vecs_by_seed for k in tv})
    out: dict[str, list[float]] = {}
    for k in keys:
        valid = [tv[k] for tv in trial_vecs_by_seed if k in tv and len(tv[k]) > 0]
        if not valid:
            continue
        min_len = min(len(v) for v in valid)
        arr = np.asarray([v[:min_len] for v in valid], dtype=np.float64)
        out[k] = np.mean(arr, axis=0).tolist()
    return out


def _multiseed_trial_bootstrap_ci(
    trial_vecs_by_seed: Sequence[dict[str, list[float]]],
    *,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute trial-level 10k-resample Bootstrap 95% CI on seed-averaged per-trial scores."""
    avg_vecs = _mean_trial_vectors_across_seeds(trial_vecs_by_seed)
    out: dict[str, dict[str, float]] = {}
    for mk, dgs in (
        ("raw_per", 4),
        ("blank_calibrated_per", 4),
        ("decoded_text_wer", 4),
        ("blind_cv_boundary_mae_ms", 2),
        ("active_frame_phn_acc", 4),
    ):
        vec = avg_vecs.get(mk)
        if vec:
            out[mk] = _round_stat_dict(
                bootstrap_confidence_interval(
                    vec, n_resamples=STAT_BOOTSTRAP_RESAMPLES, alpha=0.05, seed=seed
                ),
                digits=dgs,
            )
    return out


def _paired_permutation_suite_summary(
    trial_vecs_a_by_seed: Sequence[dict[str, list[float]]],
    trial_vecs_b_by_seed: Sequence[dict[str, list[float]]],
    *,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Two-sided paired permutation test (`A - B`) over independent held-out test trials."""
    avg_a = _mean_trial_vectors_across_seeds(trial_vecs_a_by_seed)
    avg_b = _mean_trial_vectors_across_seeds(trial_vecs_b_by_seed)
    out: dict[str, dict[str, float]] = {}
    for mk, dgs in (
        ("raw_per", 4),
        ("blank_calibrated_per", 4),
        ("decoded_text_wer", 4),
        ("blind_cv_boundary_mae_ms", 2),
        ("active_frame_phn_acc", 4),
    ):
        va = avg_a.get(mk)
        vb = avg_b.get(mk)
        if va and vb and len(va) == len(vb):
            out[mk] = _round_stat_dict(
                paired_permutation_pvalue(
                    va, vb, n_perms=STAT_BOOTSTRAP_RESAMPLES, seed=seed
                ),
                digits=dgs,
            )
    return out


def _build_multiseed_summary(
    seeds: Sequence[int],
    val_metrics_list: Sequence[dict[str, Any]],
    test_metrics_list: Sequence[dict[str, Any]],
    test_trial_vecs_list: Sequence[dict[str, list[float]]],
) -> dict[str, Any]:
    """Build standardized `v5.1.1` `multiseed_summary` dict compatible with WASM audit export."""
    flat_test_rows: list[dict[str, Any]] = []
    for tm in test_metrics_list:
        row = dict(tm)
        div = tm.get("diversity_diagnostics")
        if isinstance(div, dict) and "top1_sequence_collapse_rate" in div:
            row["top1_sequence_collapse_rate"] = div["top1_sequence_collapse_rate"]
            row["pred_phoneme_entropy_bits"] = div.get("pred_phoneme_entropy_bits")
        flat_test_rows.append(row)

    keys_with_div = (
        *PRIMARY_MULTISEED_KEYS,
        "top1_sequence_collapse_rate",
        "pred_phoneme_entropy_bits",
    )
    agg_val = aggregate_multiseed_metrics(val_metrics_list, keys=PRIMARY_MULTISEED_KEYS)
    agg_test = aggregate_multiseed_metrics(flat_test_rows, keys=keys_with_div)
    for d_map in (agg_val, agg_test):
        for k, stats in d_map.items():
            dgs = 2 if k.endswith("_ms") else 4
            stats["mean"] = round(float(stats["mean"]), dgs)
            stats["std"] = round(float(stats["std"]), dgs)
            stats["min"] = round(float(stats["min"]), dgs)
            stats["max"] = round(float(stats["max"]), dgs)
    return {
        "n_seeds": len(seeds),
        "seeds": [int(s) for s in seeds],
        "val_metrics": agg_val,
        "test_metrics": agg_test,
        "bootstrap_ci95": _multiseed_trial_bootstrap_ci(test_trial_vecs_list, seed=42),
    }


def _multiseed_mean_metric_dict(ms_summary: dict[str, Any], split: str) -> dict[str, Any]:
    """Extract `{metric: mean}` dict from `multiseed_summary` for clean delta computation."""
    src = ms_summary.get(f"{split}_metrics", {})
    out: dict[str, Any] = {}
    if isinstance(src, dict):
        for k, v in src.items():
            if isinstance(v, dict) and "mean" in v:
                out[k] = v["mean"]
    return out


def _evaluate_v5_synthesis(
    trials: Sequence[IEEGSpeechTrial],
    pred_phn_12_list: Sequence[Float32Array],
    pred_phn_50_list: Sequence[Float32Array],
    pred_pro_50_list: Sequence[Float32Array],
    *,
    vocab_prons: Sequence[tuple[str, tuple[int, ...]]],
    voice_ctx: _VoiceStackContext,
    speaker_idx: int,
    max_synth_utts: int,
    noise_scale: float,
    audio_out_dir: Path | None,
    tag_prefix: str,
    ins_bonus: float,
    enable_asr: bool = True,
) -> dict[str, Any]:
    """Run `v5 100h 2-Step MeanFlow` voice synthesis + blind `Whisper / Wav2Vec2` evaluation."""
    if voice_ctx.vocos_space is not None:
        return synthesize_and_score_predictions(
            trials,
            pred_phn_12_list,
            pred_phn_50_list,
            pred_pro_50_list,
            vocab_prons=vocab_prons,
            prior_bundle=voice_ctx.prior_bundle,
            prosody_predictor=voice_ctx.prosody_predictor,
            vocos_space=voice_ctx.vocos_space,
            dual_asr=voice_ctx.dual_asr if enable_asr else None,
            speaker_idx=speaker_idx,
            max_synth_utts=max_synth_utts,
            noise_scale=noise_scale,
            audio_out_dir=audio_out_dir,
            tag_prefix=tag_prefix,
            ins_bonus=ins_bonus,
        )

    # Zero-network offline `--smoke` synthesis path (still runs `2-Step MeanFlow` & writes `.wav`!)
    dec_m = _score_decoding_metrics(
        trials,
        pred_phn_12_list,
        pred_phn_50_list,
        pred_pro_50_list,
        vocab_prons=vocab_prons,
        ins_bonus=ins_bonus,
    )
    mf_cpu = voice_ctx.prior_bundle.meanflow_a.cpu().eval()
    spk_t = torch.tensor([speaker_idx], dtype=torch.long)
    s1_mcds: list[float] = []
    s1_hfs: list[float] = []
    if audio_out_dir is not None:
        audio_out_dir.mkdir(parents=True, exist_ok=True)

    n_syn = min(len(trials), max_synth_utts)
    for idx in range(n_syn):
        tr = trials[idx]
        lp12 = pred_phn_12_list[idx]
        lp50 = pred_phn_50_list[idx]
        pro50 = pred_pro_50_list[idx]

        sap_s1 = logits_and_prosody_to_sappi_50hz(
            torch.from_numpy(lp50).unsqueeze(0),
            torch.from_numpy(pro50).unsqueeze(0),
        )
        pacer = DysarthricRefractoryPacer(max_stop_frames=4, max_speech_frames=7, max_sil_frames=4)
        paced_rows = [
            row
            for f_i in range(sap_s1.shape[1])
            for emit, row in (pacer.step(sap_s1[0, f_i].numpy()),)
            if emit
        ]
        sap_use = (
            torch.from_numpy(np.stack(paced_rows, axis=0)).unsqueeze(0)
            if len(paced_rows) >= 8
            else sap_s1
        )
        with torch.no_grad():
            mel_s1 = (
                mf_cpu.sample_batch(
                    sap_use, noise_scale=noise_scale, speaker_id=spk_t, n_steps=2, midpoint=0.55
                )[0]
                .cpu()
                .numpy()
            )
        wav_s1 = _decode_mel_50hz_offline_smoke(mel_s1)
        s1_hfs.append(high_frequency_flux_sharpness(mel_s1))
        if tr.mel_norm_50hz_f16 is not None:
            gt_wav = _decode_mel_50hz_offline_smoke(tr.mel_norm_50hz_f16.astype(np.float32))
            s1_mcds.append(mel_cepstral_distortion_db(gt_wav, wav_s1))

        if vocab_prons:
            _, pred_pron = _lexicon_best_word_from_logprobs(
                lp12, vocab_prons, lp50, ins_bonus=ins_bonus
            )
        else:
            pred_pron = tuple(_ctc_greedy_decode(lp12, lp50)) or (1,)

        if voice_ctx.prosody_predictor is not None and len(pred_pron) > 0:
            sap_s2_np, _ = voice_ctx.prosody_predictor.synthesize_word_sappi(
                pred_pron,
                mean_f0=float(np.mean(pro50[:, 0])) if len(pro50) > 0 else 0.0,
                mean_en=float(np.mean(pro50[:, 1])) if len(pro50) > 0 else 0.3,
                prepend_lead_in=True,
                is_final=True,
                label_smoothing=0.02,
            )
        else:
            f_ids = np.repeat(np.asarray(pred_pron or (1,), dtype=np.int64), 6)
            sap_s2_np = sappi_from_aligned_frame_phonemes(
                f_ids,
                np.zeros_like(f_ids, dtype=np.float32),
                np.full_like(f_ids, 0.35, dtype=np.float32),
                np.ones_like(f_ids, dtype=np.float32),
            )
        with torch.no_grad():
            mel_s2 = (
                mf_cpu.sample_batch(
                    torch.from_numpy(sap_s2_np).unsqueeze(0),
                    noise_scale=noise_scale,
                    speaker_id=spk_t,
                    n_steps=2,
                    midpoint=0.55,
                )[0]
                .cpu()
                .numpy()
            )
        wav_s2 = _decode_mel_50hz_offline_smoke(mel_s2)
        if audio_out_dir is not None and idx < 4:
            save_wav_24k(audio_out_dir / f"{tag_prefix}_utt{idx:02d}_s1_dense_2step.wav", wav_s1)
            save_wav_24k(audio_out_dir / f"{tag_prefix}_utt{idx:02d}_s2_commit_2step.wav", wav_s2)

    return {
        **dec_m,
        "mode_s1_mcd_db": round(float(np.mean(s1_mcds)), 3) if s1_mcds else None,
        "mode_s1_hf_sharpness": round(float(np.mean(s1_hfs)), 4) if s1_hfs else 0.0,
        "mode_s2_v5_2step_whisper_wer": None,
        "mode_s2_v5_2step_wav2vec2_wer": None,
        "samples": [],
    }


def _evaluate_student_on_suite_v511(
    student: CausalDistilledIEEGStudent | CausalGRUCTCIeegBaseline,
    suite: IEEGDatasetSuite,
    device: torch.device,
    *,
    vocab_prons: Sequence[tuple[str, tuple[int, ...]]],
    modality_id: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any], float, float, dict[str, list[float]]]:
    """Evaluate `student` on `val` (calibrating `ins_bonus` & `blank_bias` strictly on `val`)."""
    mod_id = modality_id if modality_id is not None else _modality_id_for_suite(suite)
    vp12, vp50, vpro = _predict_student_with_modality(
        student, suite.student_coords_n4, suite.val_trials, device, modality_id=mod_id
    )
    ins_bonus = calibrate_ins_bonus_on_val(suite.val_trials, vp12, vp50, vocab_prons)
    blank_bias = calibrate_ctc_blank_bias_on_val(suite.val_trials, vp12, vp50)
    val_metrics, _ = _score_decoding_metrics_with_trials(
        suite.val_trials,
        vp12,
        vp50,
        vpro,
        vocab_prons=vocab_prons,
        ins_bonus=ins_bonus,
        blank_bias=blank_bias,
        compute_bootstrap=False,
    )
    val_score, val_key_components = _compute_val_selection_score(val_metrics)
    val_metrics["normalized_val_cv_mae"] = val_key_components["normalized_val_cv_mae"]
    val_metrics["val_selection_score"] = val_score

    tp12, tp50, tpro = _predict_student_with_modality(
        student, suite.student_coords_n4, suite.test_trials, device, modality_id=mod_id
    )
    test_metrics, test_trial_vecs = _score_decoding_metrics_with_trials(
        suite.test_trials,
        tp12,
        tp50,
        tpro,
        vocab_prons=vocab_prons,
        ins_bonus=ins_bonus,
        blank_bias=blank_bias,
        compute_bootstrap=True,
    )
    return val_metrics, test_metrics, ins_bonus, blank_bias, test_trial_vecs


def _evaluate_student_on_suite(
    student: CausalDistilledIEEGStudent | CausalGRUCTCIeegBaseline,
    suite: IEEGDatasetSuite,
    device: torch.device,
    *,
    vocab_prons: Sequence[tuple[str, tuple[int, ...]]],
    modality_id: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any], float]:
    """Backward-compatible wrapper returning `(val_metrics, test_metrics, ins_bonus)`."""
    val_m, test_m, ins_b, _, _ = _evaluate_student_on_suite_v511(
        student, suite, device, vocab_prons=vocab_prons, modality_id=modality_id
    )
    return val_m, test_m, ins_b


def _compute_val_selection_score(
    val_metrics: dict[str, Any],
) -> tuple[float, dict[str, float]]:
    """Strict `val`-only de-oracled score (`val_per + blind_val_cv_mae / 400.0`, 0 test peek)."""
    val_per = float(val_metrics["raw_per"]) if val_metrics.get("raw_per") is not None else 1.0
    cv_ms = val_metrics.get("blind_cv_boundary_mae_ms")
    if cv_ms is None:
        cv_ms = val_metrics.get("cv_boundary_mae_ms")
    norm_cv = round(float(cv_ms) / 400.0, 6) if cv_ms is not None else 0.0
    score = round(val_per + norm_cv, 6)
    return score, {"val_per": val_per, "normalized_val_cv_mae": norm_cv}


def _val_rank_tuple(val_metrics: dict[str, Any]) -> tuple[float, float, float, float]:
    """Deterministic `val`-only ordering `(val_score, val_wer, -val_frame_acc, -val_auroc)`."""
    score = float(val_metrics["val_selection_score"])
    val_per = float(val_metrics["raw_per"]) if val_metrics.get("raw_per") is not None else 1.0
    val_wer = (
        float(val_metrics["decoded_text_wer"])
        if val_metrics.get("decoded_text_wer") is not None
        else val_per
    )
    val_acc = (
        float(val_metrics["active_frame_phn_acc"])
        if val_metrics.get("active_frame_phn_acc") is not None
        else 0.0
    )
    val_auroc = float(val_metrics.get("vad_auroc", 0.5))
    return (score, round(val_wer, 6), round(-val_acc, 6), round(-val_auroc, 6))


def _metric_deltas(curr: dict[str, Any], prev: dict[str, Any]) -> dict[str, float | None]:
    keys = (
        "raw_per",
        "blank_calibrated_per",
        "decoded_text_wer",
        "blind_cv_boundary_mae_ms",
        "cv_boundary_mae_ms",
        "active_frame_phn_acc",
        "vad_auroc",
        "val_selection_score",
    )
    out: dict[str, float | None] = {}
    for k in keys:
        c_v = curr.get(k)
        p_v = prev.get(k)
        if c_v is not None and p_v is not None:
            out[k] = round(float(c_v) - float(p_v), 4)
        elif k in curr or k in prev:
            out[k] = None
    return out


def _assert_zero_val_test_mutation(orig: IEEGDatasetSuite, refined: IEEGDatasetSuite) -> int:
    """Verify `refine_train_suite_with_mel_viterbi` modified ONLY `train_trials`."""
    for split_name, a_seq, b_seq in (
        ("val", orig.val_trials, refined.val_trials),
        ("test", orig.test_trials, refined.test_trials),
        ("drift_calib", orig.drift_calib_trials, refined.drift_calib_trials),
        ("drift_eval", orig.drift_eval_trials, refined.drift_eval_trials),
    ):
        if len(a_seq) != len(b_seq):
            raise RuntimeError(f"Zero-leakage check failed: {split_name} length changed!")
        for tr_a, tr_b in zip(a_seq, b_seq, strict=True):
            if tr_a.trial_id != tr_b.trial_id or not np.array_equal(
                tr_a.frame_phn_50hz, tr_b.frame_phn_50hz
            ):
                raise RuntimeError(
                    f"ZERO-LEAKAGE VIOLATION: {split_name} trial {tr_a.trial_id!r} modified!"
                )

    changed_train = sum(
        1
        for tr_a, tr_b in zip(orig.train_trials, refined.train_trials, strict=True)
        if not np.array_equal(tr_a.frame_phn_50hz, tr_b.frame_phn_50hz)
    )
    return changed_train


def _export_student_fp32_and_q8_onnx(
    student: CausalDistilledIEEGStudent,
    coords_n4: Float32Array,
    *,
    onnx_root: Path,
    stem: str,
    modality_id: int = 1,
) -> tuple[Path, Path, dict[str, float]]:
    """Export stateful single-core FP32 ONNX + dynamic INT8 Q8 ONNX under `onnx_root`."""
    tmp_export = onnx_root / f"_export_{stem}"
    onnx_runner = StatefulONNXCausalIEEGStudent(
        copy.deepcopy(student).cpu().eval(),
        channel_coords_nc=coords_n4,
        export_dir=tmp_export,
        modality_id=modality_id,
        ort_threads=1,
        force_reexport=True,
    )
    fp32_dst = onnx_root / f"{stem}_fp32.onnx"
    q8_dst = onnx_root / f"{stem}_q8.onnx"
    shutil.copy2(onnx_runner.onnx_path, fp32_dst)
    shutil.rmtree(tmp_export, ignore_errors=True)
    q8_meta = quantize_student_onnx_int8(fp32_dst, q8_dst)
    return fp32_dst, q8_dst, q8_meta


def run_stage_m1_ablation(
    paths: StoragePaths,
    *,
    ubm_python: Path,
    worker_script: Path,
    schedule: V51SprintSchedule | None = None,
    smoke: bool = False,
    resume: bool = True,
) -> dict[str, Any]:
    """Stage M1 (`v5.1.1`): Multi-seed controlled ablation + attribution controls on 4 suites."""
    sched = schedule or (V51SprintSchedule.for_smoke() if smoke else V51SprintSchedule())
    seeds = _effective_seeds(sched)
    primary_seed = seeds[0]
    dev = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if (not smoke and torch.backends.mps.is_available()) else "cpu")
    )
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")

    out_root, ckpt_root, onnx_root, tc_ns = _sprint_dirs(paths, smoke=smoke)
    voice_ctx = _load_or_build_voice_stack(paths, dev, smoke=smoke)
    m1_suites = _resolve_m1_suites(paths, voice_ctx, smoke=smoke)
    v1_master = _load_v1_archived_report(paths)
    spk_f = int(voice_ctx.prior_bundle.default_female_spk_idx)

    suites_report: dict[str, Any] = {}
    winning_configs_by_suite: dict[str, dict[str, Any]] = {}

    for canonical_key in M1_CANONICAL_SUITES:
        suite, suite_cache_dir = m1_suites[canonical_key]
        mod_id = _modality_id_for_suite(suite)
        vocab_prons = (
            build_vocab_pronunciations(suite.lexicon_words)
            if suite.dataset != "Dutch-iBIDS"
            else []
        )
        enable_suite_asr = (not smoke) and (not canonical_key.startswith("bouchard_"))

        legacy_t_dirs = (
            paths.processed_dir / tc_ns / suite.suite_name,
            paths.processed_dir / "ubm_teacher_caches" / suite.suite_name,
            paths.processed_dir / "ubm_teacher_caches" / canonical_key,
        )
        teacher_dir = paths.processed_dir / tc_ns / canonical_key
        teacher_map, teacher_meta = ensure_ubm_teacher_targets(
            suite,
            suite_cache_dir,
            out_teacher_dir=teacher_dir,
            ubm_python=ubm_python,
            worker_script=worker_script,
            ubm_sizes=sched.ubm_sizes,
            primary_size=sched.primary_teacher_size,
            probe_steps=sched.ubm_probe_steps,
            lora_steps=sched.ubm_lora_steps,
            batch_size=sched.batch_size,
            smoke=smoke,
            legacy_teacher_dirs=legacy_t_dirs,
        )

        v1_entry = _extract_v1_suite_entry(v1_master, canonical_key)
        v1_sel_w = (
            v1_entry.get("stage_b_selected_distill_weights", {})
            if isinstance(v1_entry, dict)
            else {}
        )
        base_temp = float(v1_sel_w.get("kd_temperature", 1.5))
        base_kl = float(v1_sel_w.get("kd_kl_weight", 0.55))
        base_cos = float(v1_sel_w.get("feat_cos_weight", 0.35))

        has_train_mel = any(tr.mel_norm_50hz_f16 is not None for tr in suite.train_trials)
        n_train_mel_trials = sum(
            1 for tr in suite.train_trials if tr.mel_norm_50hz_f16 is not None
        )
        if has_train_mel:
            aligned_suite = refine_train_suite_with_mel_viterbi(
                suite, voice_ctx.mel_judge, device="cpu"
            )
            n_viterbi_refined = _assert_zero_val_test_mutation(suite, aligned_suite)
        else:
            aligned_suite = suite
            n_viterbi_refined = 0

        def _run_or_load_student_multiseed(
            *,
            base_exp_id: str,
            run_suite: IEEGDatasetSuite,
            run_weights: DistillationLossWeights,
            use_mel_aux: bool,
            use_teacher: bool,
            uses_viterbi: bool,
            built_on_label: str,
            keep_primary_model: bool = True,
            _mod_id: int = mod_id,
            _teacher_map: dict[str, tuple[Float32Array, Float32Array]] = teacher_map,
            _vocab_prons: Sequence[tuple[str, tuple[int, ...]]] = vocab_prons,
            _canonical_key: str = canonical_key,
        ) -> tuple[
            CausalDistilledIEEGStudent | None,
            list[dict[str, Any]],
            list[dict[str, Any]],
            list[dict[str, list[float]]],
            dict[str, Any],
            float,
            float,
            dict[str, float],
            Path,
        ]:
            cfg_s = _student_cfg_for_mode(smoke=smoke, use_mel_aux_head=use_mel_aux)
            val_list: list[dict[str, Any]] = []
            test_list: list[dict[str, Any]] = []
            tv_list: list[dict[str, list[float]]] = []
            primary_stu: CausalDistilledIEEGStudent | None = None
            primary_ins_b = 0.85
            primary_blank_b = 0.0
            primary_tr_m: dict[str, float] = {}
            primary_pt_p = ckpt_root / "exp_cache" / f"{base_exp_id}_seed{primary_seed}.pt"

            for s_idx, sd in enumerate(seeds):
                exp_id = f"{base_exp_id}_seed{sd}"
                pt_p = ckpt_root / "exp_cache" / f"{exp_id}.pt"
                sig: dict[str, Any] = {
                    "protocol_version": V511_PROTOCOL_VERSION,
                    "bipolar_topology": run_suite.bipolar_topology,
                    "coordinate_space": run_suite.coordinate_space,
                    "built_on_anchor_rung": built_on_label,
                    "weights": asdict(run_weights),
                    "use_mel_aux_head": use_mel_aux,
                    "use_teacher": use_teacher,
                    "rung_uses_viterbi": uses_viterbi,
                    "input_noise_std": 0.15,
                    "steps": sched.m1_student_steps,
                    "seed": int(sd),
                }
                cached = _load_json_ckpt(
                    out_root, exp_id, smoke=smoke, resume=resume, expected_signature=sig
                )
                need_pt = (s_idx == 0) and keep_primary_model
                if (
                    cached is not None
                    and "test_trial_vectors" in cached
                    and (not need_pt or pt_p.exists())
                ):
                    val_m = dict(cached["val_metrics"])
                    test_m = dict(cached["test_metrics"])
                    ins_b = float(cached.get("ins_bonus_val_calibrated", 0.85))
                    blank_b = float(cached.get("blank_bias_val_calibrated", 0.0))
                    tr_m = dict(cached["train_meta"])
                    t_vecs = {
                        str(k): [float(x) for x in v]
                        for k, v in dict(cached["test_trial_vectors"]).items()
                    }
                    if need_pt:
                        stu_l = CausalDistilledIEEGStudent(cfg_s).to(dev)
                        stu_l.load_state_dict(
                            torch.load(pt_p, map_location=dev, weights_only=False)["state_dict"]
                        )
                        primary_stu = stu_l.eval()
                else:
                    stu_cur, tr_m = _train_causal_student(
                        run_suite.train_trials,
                        run_suite.val_trials,
                        run_suite.student_coords_n4,
                        dev,
                        cfg=cfg_s,
                        weights=run_weights,
                        steps=sched.m1_student_steps,
                        batch_size=sched.batch_size,
                        modality_id=_mod_id,
                        teacher_map=_teacher_map if use_teacher else None,
                        frozen_mel_phn_head=voice_ctx.mel_judge if use_mel_aux else None,
                        input_noise_std=0.15,
                        seed=int(sd),
                    )
                    val_m, test_m, ins_b, blank_b, t_vecs = _evaluate_student_on_suite_v511(
                        stu_cur, run_suite, dev, vocab_prons=_vocab_prons, modality_id=_mod_id
                    )
                    if need_pt:
                        torch.save(
                            {
                                "suite_name": run_suite.suite_name,
                                "canonical_key": _canonical_key,
                                "protocol_version": V511_PROTOCOL_VERSION,
                                "built_on_anchor_rung": built_on_label,
                                "cfg": stu_cur.cfg,
                                "weights": run_weights,
                                "ins_bonus": ins_b,
                                "blank_bias": blank_b,
                                "seed": int(sd),
                                "student_coords_n4": run_suite.student_coords_n4,
                                "state_dict": copy.deepcopy(stu_cur).cpu().state_dict(),
                            },
                            pt_p,
                        )
                        primary_stu = stu_cur
                    else:
                        del stu_cur
                    _save_json_ckpt(
                        out_root,
                        exp_id,
                        {
                            "train_meta": tr_m,
                            "val_metrics": val_m,
                            "test_metrics": test_m,
                            "ins_bonus_val_calibrated": ins_b,
                            "blank_bias_val_calibrated": blank_b,
                            "test_trial_vectors": t_vecs,
                        },
                        smoke=smoke,
                        config_signature=sig,
                    )

                val_list.append(val_m)
                test_list.append(test_m)
                tv_list.append(t_vecs)
                if s_idx == 0:
                    primary_ins_b = ins_b
                    primary_blank_b = blank_b
                    primary_tr_m = tr_m

            ms_sum = _build_multiseed_summary(seeds, val_list, test_list, tv_list)
            return (
                primary_stu,
                val_list,
                test_list,
                tv_list,
                ms_sum,
                primary_ins_b,
                primary_blank_b,
                primary_tr_m,
                primary_pt_p,
            )

        def _run_or_load_gru_multiseed(
            *,
            base_exp_id: str,
            run_suite: IEEGDatasetSuite,
            _mod_id: int = mod_id,
            _vocab_prons: Sequence[tuple[str, tuple[int, ...]]] = vocab_prons,
        ) -> tuple[
            list[dict[str, Any]],
            list[dict[str, Any]],
            list[dict[str, list[float]]],
            dict[str, Any],
            dict[str, float],
        ]:
            gru_cfg = _gru_cfg_for_mode(run_suite.n_causal_channels, smoke=smoke)
            val_list: list[dict[str, Any]] = []
            test_list: list[dict[str, Any]] = []
            tv_list: list[dict[str, list[float]]] = []
            primary_tr_m: dict[str, float] = {}

            for s_idx, sd in enumerate(seeds):
                exp_id = f"{base_exp_id}_seed{sd}"
                sig: dict[str, Any] = {
                    "protocol_version": V511_PROTOCOL_VERSION,
                    "bipolar_topology": run_suite.bipolar_topology,
                    "model_arch": "CausalGRUCTCIeegBaseline",
                    "gru_cfg": asdict(gru_cfg),
                    "input_noise_std": 0.15,
                    "steps": sched.m1_student_steps,
                    "seed": int(sd),
                }
                cached = _load_json_ckpt(
                    out_root, exp_id, smoke=smoke, resume=resume, expected_signature=sig
                )
                if cached is not None and "test_trial_vectors" in cached:
                    val_m = dict(cached["val_metrics"])
                    test_m = dict(cached["test_metrics"])
                    tr_m = dict(cached["train_meta"])
                    t_vecs = {
                        str(k): [float(x) for x in v]
                        for k, v in dict(cached["test_trial_vectors"]).items()
                    }
                else:
                    gru_m, tr_m = _train_causal_gru_baseline(
                        run_suite.train_trials,
                        run_suite.val_trials,
                        dev,
                        cfg=gru_cfg,
                        steps=sched.m1_student_steps,
                        batch_size=sched.batch_size,
                        input_noise_std=0.15,
                        seed=int(sd),
                    )
                    val_m, test_m, ins_b, blank_b, t_vecs = _evaluate_student_on_suite_v511(
                        gru_m, run_suite, dev, vocab_prons=_vocab_prons, modality_id=_mod_id
                    )
                    del gru_m
                    _save_json_ckpt(
                        out_root,
                        exp_id,
                        {
                            "train_meta": tr_m,
                            "val_metrics": val_m,
                            "test_metrics": test_m,
                            "ins_bonus_val_calibrated": ins_b,
                            "blank_bias_val_calibrated": blank_b,
                            "test_trial_vectors": t_vecs,
                        },
                        smoke=smoke,
                        config_signature=sig,
                    )
                val_list.append(val_m)
                test_list.append(test_m)
                tv_list.append(t_vecs)
                if s_idx == 0:
                    primary_tr_m = tr_m

            ms_sum = _build_multiseed_summary(seeds, val_list, test_list, tv_list)
            return val_list, test_list, tv_list, ms_sum, primary_tr_m

        # 0. From-Scratch Causal Perceiver-Transformer Reference (0% UBM, multi-seed)
        scratch_w = DistillationLossWeights(kd_kl_weight=0.0, feat_cos_weight=0.0, kd_mode="frame")
        (
            stu_scratch,
            scratch_vals,
            scratch_tests,
            scratch_tvs,
            scratch_ms,
            scratch_ins_b,
            scratch_blank_b,
            scratch_tr_m,
            scratch_pt_p,
        ) = _run_or_load_student_multiseed(
            base_exp_id=f"m1_{canonical_key}_from_scratch",
            run_suite=suite,
            run_weights=scratch_w,
            use_mel_aux=False,
            use_teacher=False,
            uses_viterbi=False,
            built_on_label="none",
            keep_primary_model=True,
        )
        assert stu_scratch is not None
        shutil.copy2(scratch_pt_p, ckpt_root / f"{canonical_key}_from_scratch_student.pt")
        if canonical_key in ("angrick_50words", "bouchard_EC2"):
            _export_student_fp32_and_q8_onnx(
                stu_scratch,
                suite.student_coords_n4,
                onnx_root=onnx_root,
                stem=f"{canonical_key}_scratch_student",
                modality_id=mod_id,
            )

        # 1. Plan B Attribution Controls (multi-seed)
        attribution_controls: dict[str, dict[str, Any]] = {}
        control_tvs: dict[str, list[dict[str, list[float]]]] = {}

        # Control 1: Lightweight 2-Layer Causal GRU-CTC (Scratch, 0% UBM)
        gru_vals, gru_tests, gru_tvs, gru_ms, gru_tr_m = _run_or_load_gru_multiseed(
            base_exp_id=f"m1_{canonical_key}_ctrl_gru_ctc",
            run_suite=suite,
        )
        control_tvs["gru_ctc_2layer_scratch"] = gru_tvs
        attribution_controls["gru_ctc_2layer_scratch"] = {
            "control_id": "gru_ctc_2layer_scratch",
            "role": "Causal 2-Layer GRU-CTC Baseline (0% UBM, ~1.1M params)",
            "train_meta": gru_tr_m,
            "val_metrics": gru_vals[0],
            "test_metrics": gru_tests[0],
            "multiseed_summary": gru_ms,
            "bootstrap_ci95": gru_ms["bootstrap_ci95"],
            "delta_vs_scratch": {
                "val": _metric_deltas(
                    _multiseed_mean_metric_dict(gru_ms, "val"),
                    _multiseed_mean_metric_dict(scratch_ms, "val"),
                ),
                "test": _metric_deltas(
                    _multiseed_mean_metric_dict(gru_ms, "test"),
                    _multiseed_mean_metric_dict(scratch_ms, "test"),
                ),
                "reference": "from_scratch_causal",
            },
            "paired_permutation_vs_scratch": _paired_permutation_suite_summary(
                gru_tvs, scratch_tvs, seed=42
            ),
        }
        print(
            f"[M1 {canonical_key} | CTRL GRU-CTC ({len(seeds)} seeds)] "
            f"PER={gru_ms['test_metrics'].get('raw_per', {}).get('mean')}±"
            f"{gru_ms['test_metrics'].get('raw_per', {}).get('std')} | "
            f"Scratch PER={scratch_ms['test_metrics'].get('raw_per', {}).get('mean')}±"
            f"{scratch_ms['test_metrics'].get('raw_per', {}).get('std')}",
            flush=True,
        )

        # Control 2: From-Scratch + Train-Only Mel-Viterbi (No UBM!) — isolates Viterbi alone
        if has_train_mel:
            (
                _,
                scv_vals,
                scv_tests,
                scv_tvs,
                scv_ms,
                _,
                _,
                scv_tr_m,
                _,
            ) = _run_or_load_student_multiseed(
                base_exp_id=f"m1_{canonical_key}_ctrl_scratch_mel_viterbi",
                run_suite=aligned_suite,
                run_weights=scratch_w,
                use_mel_aux=False,
                use_teacher=False,
                uses_viterbi=True,
                built_on_label="from_scratch_causal",
                keep_primary_model=False,
            )
            control_tvs["from_scratch_plus_mel_viterbi"] = scv_tvs
            attribution_controls["from_scratch_plus_mel_viterbi"] = {
                "control_id": "from_scratch_plus_mel_viterbi",
                "role": "From-Scratch + Train-Only Mel-Viterbi (0% UBM; isolates alignment gain)",
                "applicable_train_mel_trials": n_train_mel_trials,
                "n_viterbi_refined_train_trials": n_viterbi_refined,
                "train_meta": scv_tr_m,
                "val_metrics": scv_vals[0],
                "test_metrics": scv_tests[0],
                "multiseed_summary": scv_ms,
                "bootstrap_ci95": scv_ms["bootstrap_ci95"],
                "delta_vs_scratch": {
                    "val": _metric_deltas(
                        _multiseed_mean_metric_dict(scv_ms, "val"),
                        _multiseed_mean_metric_dict(scratch_ms, "val"),
                    ),
                    "test": _metric_deltas(
                        _multiseed_mean_metric_dict(scv_ms, "test"),
                        _multiseed_mean_metric_dict(scratch_ms, "test"),
                    ),
                    "reference": "from_scratch_causal",
                },
                "paired_permutation_vs_scratch": _paired_permutation_suite_summary(
                    scv_tvs, scratch_tvs, seed=43
                ),
            }

        a0_weights = DistillationLossWeights(
            kd_temperature=base_temp,
            kd_kl_weight=base_kl,
            feat_cos_weight=base_cos,
            kd_mode="frame",
        )

        # Control 3: A0 Frame KD + Train-Only Mel-Viterbi (No A1!) — decouples A2 from A1
        a0_vit_cache: tuple[
            CausalDistilledIEEGStudent | None,
            list[dict[str, Any]],
            list[dict[str, Any]],
            list[dict[str, list[float]]],
            dict[str, Any],
            float,
            float,
            dict[str, float],
            Path,
        ] | None = None
        if has_train_mel:
            a0_vit_cache = _run_or_load_student_multiseed(
                base_exp_id=f"m1_{canonical_key}_ctrl_A0_mel_viterbi_no_a1",
                run_suite=aligned_suite,
                run_weights=a0_weights,
                use_mel_aux=False,
                use_teacher=True,
                uses_viterbi=True,
                built_on_label="A0_v1_frame_kd",
                keep_primary_model=True,
            )
            _, a0v_vals, a0v_tests, a0v_tvs, a0v_ms, _, _, a0v_tr_m, _ = a0_vit_cache
            control_tvs["A0_plus_mel_viterbi_no_a1"] = a0v_tvs
            attribution_controls["A0_plus_mel_viterbi_no_a1"] = {
                "control_id": "A0_plus_mel_viterbi_no_a1",
                "role": (
                    "A0 Frame KD + Train-Only Mel-Viterbi (No A1; decouples Viterbi vs Block KD)"
                ),
                "applicable_train_mel_trials": n_train_mel_trials,
                "n_viterbi_refined_train_trials": n_viterbi_refined,
                "train_meta": a0v_tr_m,
                "val_metrics": a0v_vals[0],
                "test_metrics": a0v_tests[0],
                "multiseed_summary": a0v_ms,
                "bootstrap_ci95": a0v_ms["bootstrap_ci95"],
                "delta_vs_scratch": {
                    "val": _metric_deltas(
                        _multiseed_mean_metric_dict(a0v_ms, "val"),
                        _multiseed_mean_metric_dict(scratch_ms, "val"),
                    ),
                    "test": _metric_deltas(
                        _multiseed_mean_metric_dict(a0v_ms, "test"),
                        _multiseed_mean_metric_dict(scratch_ms, "test"),
                    ),
                    "reference": "from_scratch_causal",
                },
                "paired_permutation_vs_scratch": _paired_permutation_suite_summary(
                    a0v_tvs, scratch_tvs, seed=44
                ),
            }

        # 2. Greedy `val`-Gated Multi-Seed Cumulative Chaining (`A0 -> A1 -> A2 -> A3`)
        # Decisions use ONLY multi-seed mean de-oracled `val_selection_score` (`0.0` test peek).
        rung_order: tuple[str, ...] = (
            "A0_v1_frame_kd",
            "A1_time_decoupled_block_kd",
            "A2_plus_mel_viterbi_align",
            "A3_plus_mel_flux_aux_head",
        )
        rung_descriptions: dict[str, str] = {
            "A0_v1_frame_kd": "v1 baseline frame-level 20ms KD on uniform phoneme spans",
            "A1_time_decoupled_block_kd": (
                "Switch ONLY kd_mode='block_marginal' with consonant shielding + "
                "prior-debiased teacher KL (tau=0.50)"
            ),
            "A2_plus_mel_viterbi_align": (
                "Add train-only frozen v5 MelPhonemeIntelligibilityHead monotonic Viterbi spans "
                "on top of val-best(A0, A1)"
            ),
            "A3_plus_mel_flux_aux_head": (
                "Add train-only 100-bin Mel + temporal spectral-flux + perceptual CE aux head "
                "on top of val-best(A0, A1, A2)"
            ),
        }

        rung_students: dict[str, CausalDistilledIEEGStudent] = {}
        rung_records: dict[str, dict[str, Any]] = {}
        rung_tvs: dict[str, list[dict[str, list[float]]]] = {}
        rung_ms_map: dict[str, dict[str, Any]] = {}

        anchor_rung_id = "A0_v1_frame_kd"
        anchor_suite: IEEGDatasetSuite = suite
        anchor_weights: DistillationLossWeights = a0_weights
        anchor_use_mel_aux = False
        anchor_rank: tuple[float, float, float, float] = (1.0e9, 1.0e9, 1.0e9, 1.0e9)

        for idx_r, rung_id in enumerate(rung_order):
            rung_desc = rung_descriptions[rung_id]
            prev_id = rung_order[idx_r - 1] if idx_r > 0 else "from_scratch_causal"

            if rung_id == "A0_v1_frame_kd":
                built_on = "from_scratch_causal"
                rung_suite = suite
                rung_w = a0_weights
                use_mel_aux = False
                rung_uses_viterbi = False
            elif rung_id == "A1_time_decoupled_block_kd":
                built_on = anchor_rung_id
                rung_suite = anchor_suite
                rung_w = replace(
                    anchor_weights,
                    kd_mode="block_marginal",
                    kd_block_frames=25,
                    kd_lme_mix=0.35,
                    kd_frame_anchor=0.65,
                    kd_transition_radius=3,
                    boundary_ce_boost=2.2,
                    shield_active_consonants=True,
                    teacher_prior_debias_tau=0.50,
                )
                use_mel_aux = False
                rung_uses_viterbi = False
            elif rung_id == "A2_plus_mel_viterbi_align":
                built_on = anchor_rung_id
                rung_suite = aligned_suite if has_train_mel else anchor_suite
                rung_w = anchor_weights
                use_mel_aux = anchor_use_mel_aux
                rung_uses_viterbi = has_train_mel
            else:
                built_on = anchor_rung_id
                rung_suite = anchor_suite
                rung_w = replace(
                    anchor_weights,
                    mel_aux_weight=0.40,
                    mel_flux_weight=0.30,
                    mel_perceptual_weight=0.20,
                )
                use_mel_aux = True
                rung_uses_viterbi = anchor_suite is aligned_suite and has_train_mel

            if (
                rung_id in ("A2_plus_mel_viterbi_align", "A3_plus_mel_flux_aux_head")
                and not has_train_mel
            ):
                anc_rec = rung_records[anchor_rung_id]
                anc_ms = rung_ms_map[anchor_rung_id]
                prev_ms_val = (
                    _multiseed_mean_metric_dict(scratch_ms, "val")
                    if idx_r == 0
                    else _multiseed_mean_metric_dict(rung_ms_map[prev_id], "val")
                )
                prev_ms_test = (
                    _multiseed_mean_metric_dict(scratch_ms, "test")
                    if idx_r == 0
                    else _multiseed_mean_metric_dict(rung_ms_map[prev_id], "test")
                )
                anc_ms_val = _multiseed_mean_metric_dict(anc_ms, "val")
                anc_ms_test = _multiseed_mean_metric_dict(anc_ms, "test")
                rung_students[rung_id] = rung_students[anchor_rung_id]
                rung_tvs[rung_id] = rung_tvs[anchor_rung_id]
                rung_ms_map[rung_id] = anc_ms
                rung_records[rung_id] = {
                    "rung_id": rung_id,
                    "description": rung_desc,
                    "built_on_anchor_rung": built_on,
                    "accepted_on_val": False,
                    "kept_as_running_best_on_val": False,
                    "applicable_train_mel_trials": 0,
                    "reused_identical_anchor_no_mel": True,
                    "config": {
                        **asdict(anchor_weights),
                        "use_mel_aux_head": anchor_use_mel_aux,
                        "n_viterbi_refined_train_trials": 0,
                        "input_noise_std": 0.15,
                        "seeds": list(seeds),
                    },
                    "train_meta": dict(anc_rec["train_meta"]),
                    "ins_bonus_val_calibrated": anc_rec["ins_bonus_val_calibrated"],
                    "blank_bias_val_calibrated": anc_rec["blank_bias_val_calibrated"],
                    "val_metrics": dict(anc_rec["val_metrics"]),
                    "test_metrics": dict(anc_rec["test_metrics"]),
                    "multiseed_summary": anc_ms,
                    "bootstrap_ci95": anc_ms["bootstrap_ci95"],
                    "delta_vs_anchor": {
                        "val": _metric_deltas(anc_ms_val, anc_ms_val),
                        "test": _metric_deltas(anc_ms_test, anc_ms_test),
                        "reference": built_on,
                    },
                    "delta_vs_prev_rung": {
                        "val": _metric_deltas(anc_ms_val, prev_ms_val),
                        "test": _metric_deltas(anc_ms_test, prev_ms_test),
                        "reference": prev_id,
                    },
                    "delta_vs_a0_baseline": {
                        "val": _metric_deltas(
                            anc_ms_val,
                            _multiseed_mean_metric_dict(rung_ms_map["A0_v1_frame_kd"], "val"),
                        ),
                        "test": _metric_deltas(
                            anc_ms_test,
                            _multiseed_mean_metric_dict(rung_ms_map["A0_v1_frame_kd"], "test"),
                        ),
                    },
                    "keep_or_drop_reason": (
                        "NO-OP (0 train trials carry mel_50; retaining val-anchor "
                        f"{anchor_rung_id})"
                    ),
                }
                continue

            # Exact zero-redundancy reuse when A2 builds directly on A0_v1_frame_kd
            if (
                rung_id == "A2_plus_mel_viterbi_align"
                and built_on == "A0_v1_frame_kd"
                and a0_vit_cache is not None
            ):
                (
                    stu_r,
                    val_list_r,
                    test_list_r,
                    tv_list_r,
                    ms_r,
                    ins_b,
                    blank_b,
                    tr_m,
                    _,
                ) = a0_vit_cache
            else:
                (
                    stu_r,
                    val_list_r,
                    test_list_r,
                    tv_list_r,
                    ms_r,
                    ins_b,
                    blank_b,
                    tr_m,
                    _,
                ) = _run_or_load_student_multiseed(
                    base_exp_id=f"m1_{canonical_key}_{rung_id}",
                    run_suite=rung_suite,
                    run_weights=rung_w,
                    use_mel_aux=use_mel_aux,
                    use_teacher=True,
                    uses_viterbi=rung_uses_viterbi,
                    built_on_label=built_on,
                    keep_primary_model=True,
                )
            assert stu_r is not None
            val_mean_m = _multiseed_mean_metric_dict(ms_r, "val")
            test_mean_m = _multiseed_mean_metric_dict(ms_r, "test")
            cur_rank = _val_rank_tuple(val_mean_m)

            if rung_id == "A0_v1_frame_kd":
                anchor_val_ref = _multiseed_mean_metric_dict(scratch_ms, "val")
                anchor_test_ref = _multiseed_mean_metric_dict(scratch_ms, "test")
                anchor_tv_ref = scratch_tvs
                prev_val_ref = anchor_val_ref
                prev_test_ref = anchor_test_ref
                accepted_on_val = True
                reason = (
                    f"INITIAL BASELINE on val ({len(seeds)}-seed mean): "
                    f"val_selection_score={val_mean_m['val_selection_score']:.4f}"
                )
            else:
                anchor_val_ref = _multiseed_mean_metric_dict(rung_ms_map[built_on], "val")
                anchor_test_ref = _multiseed_mean_metric_dict(rung_ms_map[built_on], "test")
                anchor_tv_ref = rung_tvs[built_on]
                prev_val_ref = _multiseed_mean_metric_dict(rung_ms_map[prev_id], "val")
                prev_test_ref = _multiseed_mean_metric_dict(rung_ms_map[prev_id], "test")
                if cur_rank < anchor_rank:
                    prev_best_sc = anchor_rank[0]
                    cur_sc = cur_rank[0]
                    accepted_on_val = True
                    reason = (
                        f"ACCEPTED strictly on {len(seeds)}-seed mean val (built on {built_on}): "
                        f"val_selection_score improved {prev_best_sc:.4f} -> {cur_sc:.4f} "
                        f"(delta {cur_sc - prev_best_sc:+.4f})"
                    )
                else:
                    accepted_on_val = False
                    reason = (
                        f"REJECTED strictly on {len(seeds)}-seed mean val (built on {built_on}): "
                        f"val_selection_score {cur_rank[0]:.4f} did not beat val-anchor "
                        f"{built_on} ({anchor_rank[0]:.4f})"
                    )

            perm_vs_anchor = _paired_permutation_suite_summary(
                tv_list_r, anchor_tv_ref, seed=100 + idx_r
            )
            perm_vs_scratch = _paired_permutation_suite_summary(
                tv_list_r, scratch_tvs, seed=200 + idx_r
            )

            rec_entry: dict[str, Any] = {
                "rung_id": rung_id,
                "description": rung_desc,
                "built_on_anchor_rung": built_on,
                "accepted_on_val": accepted_on_val,
                "kept_as_running_best_on_val": accepted_on_val,
                "applicable_train_mel_trials": n_train_mel_trials,
                "config": {
                    **asdict(rung_w),
                    "use_mel_aux_head": use_mel_aux,
                    "n_viterbi_refined_train_trials": n_viterbi_refined
                    if rung_uses_viterbi
                    else 0,
                    "input_noise_std": 0.15,
                    "seeds": list(seeds),
                },
                "train_meta": tr_m,
                "ins_bonus_val_calibrated": ins_b,
                "blank_bias_val_calibrated": blank_b,
                "val_metrics": val_list_r[0],
                "test_metrics": test_list_r[0],
                "multiseed_summary": ms_r,
                "bootstrap_ci95": ms_r["bootstrap_ci95"],
                "paired_permutation_test": perm_vs_anchor,
                "paired_permutation_vs_scratch": perm_vs_scratch,
                "delta_vs_anchor": {
                    "val": _metric_deltas(val_mean_m, anchor_val_ref),
                    "test": _metric_deltas(test_mean_m, anchor_test_ref),
                    "reference": built_on,
                    "paired_permutation_test": perm_vs_anchor,
                },
                "delta_vs_prev_rung": {
                    "val": _metric_deltas(val_mean_m, prev_val_ref),
                    "test": _metric_deltas(test_mean_m, prev_test_ref),
                    "reference": prev_id,
                    "paired_permutation_test": perm_vs_anchor,
                },
                "delta_vs_a0_baseline": (
                    {"val": {}, "test": {}}
                    if rung_id == "A0_v1_frame_kd"
                    else {
                        "val": _metric_deltas(
                            val_mean_m,
                            _multiseed_mean_metric_dict(rung_ms_map["A0_v1_frame_kd"], "val"),
                        ),
                        "test": _metric_deltas(
                            test_mean_m,
                            _multiseed_mean_metric_dict(rung_ms_map["A0_v1_frame_kd"], "test"),
                        ),
                    }
                ),
                "keep_or_drop_reason": reason,
            }
            if rung_id == "A0_v1_frame_kd" and v1_entry is not None:
                rec_entry["v1_archived_report_metrics"] = v1_entry.get(
                    "stage_b_causal_ubm_distilled_100pct"
                )

            rung_students[rung_id] = stu_r
            rung_records[rung_id] = rec_entry
            rung_tvs[rung_id] = tv_list_r
            rung_ms_map[rung_id] = ms_r

            if accepted_on_val:
                anchor_rung_id = rung_id
                anchor_suite = rung_suite
                anchor_weights = rung_w
                anchor_use_mel_aux = use_mel_aux
                anchor_rank = cur_rank

            print(
                f"[M1 {canonical_key} | {rung_id} <- {built_on} ({len(seeds)}s)] "
                f"{'ACCEPT' if accepted_on_val else 'REJECT'} | "
                f"val_score={val_mean_m['val_selection_score']:.4f} | "
                f"test_PER={test_mean_m.get('raw_per')} "
                f"(cal={test_mean_m.get('blank_calibrated_per')}), "
                f"WER={test_mean_m.get('decoded_text_wer')}, "
                f"blind_CV={test_mean_m.get('blind_cv_boundary_mae_ms')}ms",
                flush=True,
            )

        winning_rung_id = anchor_rung_id
        winning_student = rung_students[winning_rung_id]
        winning_rec = rung_records[winning_rung_id]
        winning_ms = rung_ms_map[winning_rung_id]
        winning_tvs = rung_tvs[winning_rung_id]
        winning_ins_b = float(winning_rec["ins_bonus_val_calibrated"])
        winning_blank_b = float(winning_rec["blank_bias_val_calibrated"])

        # Canonical seed (`seeds[0]`) voice synthesis + blind Dual-ASR on Scratch & Winner
        audio_suite_dir = out_root / "audio" / canonical_key
        sp12, sp50, spro = _predict_student_with_modality(
            stu_scratch, suite.student_coords_n4, suite.test_trials, dev, modality_id=mod_id
        )
        scratch_synth_eval = _evaluate_v5_synthesis(
            suite.test_trials,
            sp12,
            sp50,
            spro,
            vocab_prons=vocab_prons,
            voice_ctx=voice_ctx,
            speaker_idx=spk_f,
            max_synth_utts=sched.max_synth_utts,
            noise_scale=sched.noise_scale,
            audio_out_dir=audio_suite_dir / "from_scratch",
            tag_prefix="scratch",
            ins_bonus=scratch_ins_b,
            enable_asr=enable_suite_asr,
        )
        scratch_synth_eval = {**scratch_tests[0], **scratch_synth_eval}

        wp12, wp50, wpro = _predict_student_with_modality(
            winning_student, suite.student_coords_n4, suite.test_trials, dev, modality_id=mod_id
        )
        winning_synth_eval = _evaluate_v5_synthesis(
            suite.test_trials,
            wp12,
            wp50,
            wpro,
            vocab_prons=vocab_prons,
            voice_ctx=voice_ctx,
            speaker_idx=spk_f,
            max_synth_utts=sched.max_synth_utts,
            noise_scale=sched.noise_scale,
            audio_out_dir=audio_suite_dir / f"winner_{winning_rung_id}",
            tag_prefix="v51_winner",
            ins_bonus=winning_ins_b,
            enable_asr=enable_suite_asr,
        )
        winning_synth_eval = {**winning_rec["test_metrics"], **winning_synth_eval}

        # Export canonical `seed=seeds[0]` winning `.pt` + FP32 ONNX + INT8 Q8 ONNX
        win_cfg_dict = dict(winning_rec["config"])
        win_weights = anchor_weights
        win_pt_path = ckpt_root / f"{canonical_key}_winning_student.pt"
        win_blob = {
            "suite_name": suite.suite_name,
            "canonical_key": canonical_key,
            "protocol_version": V511_PROTOCOL_VERSION,
            "winning_rung": winning_rung_id,
            "canonical_seed": primary_seed,
            "cfg": winning_student.cfg,
            "best_distill_weights": win_weights,
            "mel_viterbi_train_aligned": bool(anchor_suite is aligned_suite and has_train_mel),
            "ins_bonus": winning_ins_b,
            "blank_bias": winning_blank_b,
            "modality_id": mod_id,
            "coordinate_space": suite.coordinate_space,
            "bipolar_topology": suite.bipolar_topology,
            "student_coords_n4": suite.student_coords_n4,
            "n_raw_channels": suite.n_raw_channels,
            "n_causal_channels": suite.n_causal_channels,
            "state_dict": copy.deepcopy(winning_student).cpu().state_dict(),
        }
        torch.save(win_blob, win_pt_path)
        suite_sub_ckpt = ckpt_root / canonical_key
        suite_sub_ckpt.mkdir(parents=True, exist_ok=True)
        shutil.copy2(win_pt_path, suite_sub_ckpt / "best_causal_distilled_student.pt")

        fp32_onnx_p, q8_onnx_p, q8_export_meta = _export_student_fp32_and_q8_onnx(
            winning_student,
            suite.student_coords_n4,
            onnx_root=onnx_root,
            stem=f"{canonical_key}_student",
            modality_id=mod_id,
        )

        winning_configs_by_suite[canonical_key] = {
            "winning_rung": winning_rung_id,
            "use_mel_aux_head": bool(win_cfg_dict["use_mel_aux_head"]),
            "mel_viterbi_train_aligned": bool(win_blob["mel_viterbi_train_aligned"]),
            "distill_weights": asdict(win_weights),
        }

        paired_tests_summary: dict[str, Any] = {
            "winner_vs_from_scratch_causal": _paired_permutation_suite_summary(
                winning_tvs, scratch_tvs, seed=301
            ),
            "winner_vs_gru_ctc_2layer_scratch": _paired_permutation_suite_summary(
                winning_tvs, control_tvs["gru_ctc_2layer_scratch"], seed=302
            ),
            "A1_vs_A0": _paired_permutation_suite_summary(
                rung_tvs["A1_time_decoupled_block_kd"],
                rung_tvs["A0_v1_frame_kd"],
                seed=303,
            ),
        }
        if "from_scratch_plus_mel_viterbi" in control_tvs:
            paired_tests_summary["winner_vs_from_scratch_plus_mel_viterbi"] = (
                _paired_permutation_suite_summary(
                    winning_tvs, control_tvs["from_scratch_plus_mel_viterbi"], seed=304
                )
            )
        if "A0_plus_mel_viterbi_no_a1" in control_tvs:
            paired_tests_summary["A2_vs_A0_plus_mel_viterbi_no_a1"] = (
                _paired_permutation_suite_summary(
                    rung_tvs["A2_plus_mel_viterbi_align"],
                    control_tvs["A0_plus_mel_viterbi_no_a1"],
                    seed=305,
                )
            )

        suites_report[canonical_key] = {
            "canonical_key": canonical_key,
            "suite_name": suite.suite_name,
            "dataset": suite.dataset,
            "subject_id": suite.subject_id,
            "modality_id": mod_id,
            "coordinate_space": suite.coordinate_space,
            "bipolar_topology": suite.bipolar_topology,
            "n_raw_channels": suite.n_raw_channels,
            "n_causal_channels": suite.n_causal_channels,
            "split_counts": {
                "train": len(suite.train_trials),
                "val": len(suite.val_trials),
                "test": len(suite.test_trials),
            },
            "teacher_cache_telemetry": teacher_meta,
            "from_scratch_causal_reference": {
                "train_meta": scratch_tr_m,
                "ins_bonus_val_calibrated": scratch_ins_b,
                "blank_bias_val_calibrated": scratch_blank_b,
                "val_metrics": scratch_vals[0],
                "test_metrics": scratch_synth_eval,
                "multiseed_summary": scratch_ms,
                "bootstrap_ci95": scratch_ms["bootstrap_ci95"],
            },
            "attribution_controls": attribution_controls,
            "rungs": [rung_records[r_id] for r_id in rung_order],
            "multiseed_summary": {
                "n_seeds": len(seeds),
                "seeds": list(seeds),
                "from_scratch_causal": scratch_ms,
                "attribution_controls": {
                    ck: cv["multiseed_summary"] for ck, cv in attribution_controls.items()
                },
                "rungs": rung_ms_map,
            },
            "paired_permutation_tests": paired_tests_summary,
            "val_selected_winner": {
                "winning_rung": winning_rung_id,
                "selection_protocol": "strict_multiseed_val_only_deoracled_zero_test_peeking",
                "val_selection_score": _multiseed_mean_metric_dict(winning_ms, "val").get(
                    "val_selection_score"
                ),
                "val_metrics": winning_rec["val_metrics"],
                "multiseed_summary": winning_ms,
                "bootstrap_ci95": winning_ms["bootstrap_ci95"],
                "paired_permutation_tests": paired_tests_summary,
                "locked_test_v5_synthesis_eval": winning_synth_eval,
                "delta_vs_a0_on_test": _metric_deltas(
                    _multiseed_mean_metric_dict(winning_ms, "test"),
                    _multiseed_mean_metric_dict(rung_ms_map["A0_v1_frame_kd"], "test"),
                ),
                "delta_vs_scratch_on_test": _metric_deltas(
                    _multiseed_mean_metric_dict(winning_ms, "test"),
                    _multiseed_mean_metric_dict(scratch_ms, "test"),
                ),
                "exported_artifacts": {
                    "pt_checkpoint": _rel_path_str(win_pt_path, paths),
                    "fp32_onnx": _rel_path_str(fp32_onnx_p, paths),
                    "q8_int8_onnx": _rel_path_str(q8_onnx_p, paths),
                    "onnx_quantization": q8_export_meta,
                },
            },
        }
        del rung_students, stu_scratch
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    report = {
        "stage": "M1_controlled_cumulative_ablation",
        "protocol_version": V511_PROTOCOL_VERSION,
        "smoke": smoke,
        "device": str(dev),
        "seed": primary_seed,
        "seeds": list(seeds),
        "bootstrap_resamples": STAT_BOOTSTRAP_RESAMPLES,
        "selection_rule": (
            "multi-seed mean (val_per + blind_val_cv_mae_ms / 400.0), 0.0 test peeking"
        ),
        "winning_configs_by_suite": winning_configs_by_suite,
        "suites": suites_report,
    }
    (out_root / "m1_ablation_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def _distill_weights_from_dict(dw: dict[str, Any]) -> DistillationLossWeights:
    """Reconstruct `DistillationLossWeights` cleanly from serialized JSON dict."""
    return DistillationLossWeights(
        ctc_weight=float(dw.get("ctc_weight", 1.0)),
        frame_ce_weight=float(dw.get("frame_ce_weight", 0.55)),
        prosody_weight=float(dw.get("prosody_weight", 0.35)),
        kd_kl_weight=float(dw.get("kd_kl_weight", 0.55)),
        kd_temperature=float(dw.get("kd_temperature", 1.5)),
        feat_cos_weight=float(dw.get("feat_cos_weight", 0.35)),
        kd_mode=str(dw.get("kd_mode", "block_marginal")),
        kd_block_frames=int(dw.get("kd_block_frames", 25)),
        kd_lme_mix=float(dw.get("kd_lme_mix", 0.35)),
        kd_frame_anchor=float(dw.get("kd_frame_anchor", 0.65)),
        kd_transition_radius=int(dw.get("kd_transition_radius", 3)),
        boundary_ce_boost=float(dw.get("boundary_ce_boost", 2.2)),
        shield_active_consonants=bool(dw.get("shield_active_consonants", True)),
        teacher_prior_debias_tau=float(dw.get("teacher_prior_debias_tau", 0.50)),
        mel_aux_weight=float(dw.get("mel_aux_weight", 0.0)),
        mel_flux_weight=float(dw.get("mel_flux_weight", 0.0)),
        mel_perceptual_weight=float(dw.get("mel_perceptual_weight", 0.0)),
    )


def _select_global_m1_kd_profile(
    out_root: Path,
    *,
    smoke: bool,
) -> tuple[DistillationLossWeights, bool, bool, str]:
    """Load winning M1 KD profile from `m1_ablation_report.json` (or default Time-Decoupled M1)."""
    m1_p = out_root / "m1_ablation_report.json"
    if m1_p.exists():
        m1_rep = json.loads(m1_p.read_text(encoding="utf-8"))
        if bool(m1_rep.get("smoke", not smoke)) == smoke:
            win_map = m1_rep.get("winning_configs_by_suite", {})
            # Prefer highest-rung Time-Decoupled (`block_marginal`) val winner across M1 suites
            rung_priority = {
                "A3_plus_mel_flux_aux_head": 3,
                "A2_plus_mel_viterbi_align": 2,
                "A1_time_decoupled_block_kd": 1,
                "A0_v1_frame_kd": 0,
            }
            candidates = [
                v
                for v in win_map.values()
                if isinstance(v, dict) and isinstance(v.get("distill_weights"), dict)
            ]
            pref = (
                max(
                    candidates,
                    key=lambda item: rung_priority.get(str(item.get("winning_rung", "")), -1),
                )
                if candidates
                else None
            )
            if isinstance(pref, dict) and isinstance(pref.get("distill_weights"), dict):
                w = _distill_weights_from_dict(pref["distill_weights"])
                return (
                    w,
                    bool(pref.get("use_mel_aux_head", False)),
                    bool(pref.get("mel_viterbi_train_aligned", True)),
                    str(pref.get("winning_rung", "m1_val_winner")),
                )

    default_w = DistillationLossWeights(
        kd_temperature=1.5,
        kd_kl_weight=0.55,
        feat_cos_weight=0.35,
        kd_mode="block_marginal",
        kd_block_frames=25,
        kd_lme_mix=0.35,
        kd_frame_anchor=0.65,
        kd_transition_radius=3,
        boundary_ce_boost=2.2,
        mel_aux_weight=0.40,
        mel_flux_weight=0.30,
        mel_perceptual_weight=0.20,
    )
    return default_w, True, True, "default_m1_a3_time_decoupled_v51"


def _evaluate_rapid_calibration_v511(
    base_student: CausalDistilledIEEGStudent,
    target_suite: IEEGDatasetSuite,
    device: torch.device,
    *,
    vocab_prons: Sequence[tuple[str, tuple[int, ...]]],
    calib_steps: int,
    budgets: tuple[int, ...] = (10, 25),
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, dict[str, list[float]]]]:
    """Evaluate `0-Shot` + `10/25`-trial calibration with ZERO target `val` leakage.

    - `zero_shot`: uses fixed default `ins_bonus=0.85, blank_bias=0.0` (0 target trials touched).
    - `10_trials` / `25_trials`: fits coordinate-affine adapter + `ins_bonus` + `blank_bias`
      strictly on `cal_slice = target_suite.train_trials[:n_cal]` (0 `val_trials` touched).
    """
    mod_id = _modality_id_for_suite(target_suite)
    coords_n4 = target_suite.student_coords_n4
    coords_t = torch.from_numpy(coords_n4).to(device)

    tp12_0, tp50_0, tpro_0 = _predict_student_with_modality(
        base_student, coords_n4, target_suite.test_trials, device, modality_id=mod_id
    )
    z_metrics, z_tv = _score_decoding_metrics_with_trials(
        target_suite.test_trials,
        tp12_0,
        tp50_0,
        tpro_0,
        vocab_prons=vocab_prons,
        ins_bonus=0.85,
        blank_bias=0.0,
        compute_bootstrap=True,
    )
    z_metrics["target_train_trials_used"] = 0
    z_metrics["target_val_trials_touched"] = 0
    res: dict[str, Any] = {"zero_shot": z_metrics}
    tv_by_budget: dict[str, dict[str, list[float]]] = {"zero_shot": z_tv}

    w_sup = DistillationLossWeights(
        kd_kl_weight=0.0,
        feat_cos_weight=0.0,
        mel_aux_weight=0.0,
        mel_flux_weight=0.0,
        mel_perceptual_weight=0.0,
    )
    for n_cal in budgets:
        if len(target_suite.train_trials) < n_cal:
            continue
        cal_slice = target_suite.train_trials[:n_cal]
        torch.manual_seed(seed + n_cal)
        rng_c = np.random.default_rng(seed + n_cal)

        stu_cal = copy.deepcopy(base_student).to(device)
        cal_params = stu_cal.enable_subject_calibration(n_channels=coords_n4.shape[0], rank=16)
        opt_c = torch.optim.AdamW(cal_params, lr=2.0e-3, weight_decay=1.0e-3, eps=1.0e-4)
        t_c0 = time.perf_counter()
        stu_cal.train()
        for blk in stu_cal.backbone.blocks:
            blk.eval()

        for st in range(1, calib_steps + 1):
            prog = float(st) / float(max(1, calib_steps))
            for pg in opt_c.param_groups:
                pg["lr"] = 2.0e-3 * (0.10 + 0.45 * (1.0 + math.cos(math.pi * prog)))
            bsz = min(8, len(cal_slice))
            picks = rng_c.choice(len(cal_slice), size=bsz, replace=False)
            pk = _collate_student_batch_v51(
                [cal_slice[int(i)] for i in picks], device=device, teacher_map=None
            )
            out_c = stu_cal.forward_batch(
                pk["x_50"], channel_coords_nc=coords_t, modality_id=mod_id
            )
            loss_c, _ = compute_causal_distillation_loss(
                out_c,
                lens_50hz=pk["lens_50"],
                ctc_targets_1d=pk["ctc_cat"],
                ctc_target_lens=pk["ctc_lens"],
                frame_phn_50hz=pk["frame_phn"],
                prosody_tgt_50hz=pk["prosody"],
                weights=w_sup,
            )
            opt_c.zero_grad(set_to_none=True)
            torch.autograd.backward(loss_c)
            nn.utils.clip_grad_norm_(cal_params, 2.0)
            opt_c.step()

        stu_cal.eval()
        cal_wall = round(time.perf_counter() - t_c0, 2)
        # Calibrate decoder biases strictly on `cal_slice` (ZERO target `val_trials` touched!)
        cp12, cp50, _ = _predict_student_with_modality(
            stu_cal, coords_n4, cal_slice, device, modality_id=mod_id
        )
        ins_bc = calibrate_ins_bonus_on_val(cal_slice, cp12, cp50, vocab_prons)
        blank_bc = calibrate_ctc_blank_bias_on_val(cal_slice, cp12, cp50)

        tp12_c, tp50_c, tpro_c = _predict_student_with_modality(
            stu_cal, coords_n4, target_suite.test_trials, device, modality_id=mod_id
        )
        m_cal, tv_cal = _score_decoding_metrics_with_trials(
            target_suite.test_trials,
            tp12_c,
            tp50_c,
            tpro_c,
            vocab_prons=vocab_prons,
            ins_bonus=ins_bc,
            blank_bias=blank_bc,
            compute_bootstrap=True,
        )
        m_cal["calib_wall_sec"] = cal_wall
        m_cal["trainable_param_count"] = int(sum(p.numel() for p in cal_params))
        m_cal["target_train_trials_used"] = int(n_cal)
        m_cal["target_val_trials_touched"] = 0
        res[f"{n_cal}_trials"] = m_cal
        tv_by_budget[f"{n_cal}_trials"] = tv_cal
    return res, tv_by_budget


def _evaluate_rapid_calibration_v51(
    base_student: CausalDistilledIEEGStudent,
    target_suite: IEEGDatasetSuite,
    device: torch.device,
    *,
    vocab_prons: Sequence[tuple[str, tuple[int, ...]]],
    calib_steps: int,
    budgets: tuple[int, ...] = (10, 25),
    seed: int = 42,
) -> dict[str, Any]:
    """Backward-compatible wrapper around zero-val-leakage `_evaluate_rapid_calibration_v511`."""
    res, _ = _evaluate_rapid_calibration_v511(
        base_student,
        target_suite,
        device,
        vocab_prons=vocab_prons,
        calib_steps=calib_steps,
        budgets=budgets,
        seed=seed,
    )
    return res


def run_stage_m2_multicohort(
    paths: StoragePaths,
    *,
    ubm_python: Path,
    worker_script: Path,
    schedule: V51SprintSchedule | None = None,
    smoke: bool = False,
    resume: bool = True,
) -> dict[str, Any]:
    """Stage M2A (`v5.1.1`): Multi-seed 15-brain (`12` Held-In -> `3` Unseen) joint pretraining."""
    sched = schedule or (V51SprintSchedule.for_smoke() if smoke else V51SprintSchedule())
    seeds = _effective_seeds(sched)
    primary_seed = seeds[0]
    dev = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if (not smoke and torch.backends.mps.is_available()) else "cpu")
    )
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")

    out_root, ckpt_root, _, tc_ns = _sprint_dirs(paths, smoke=smoke)
    voice_ctx = _load_or_build_voice_stack(paths, dev, smoke=smoke)
    held_in_map, held_out_map, ngsls_pair = _resolve_m2_multicohort_suites(
        paths, voice_ctx, smoke=smoke
    )
    m1_w, m1_use_mel_aux, m1_use_viterbi, m1_source_tag = _select_global_m1_kd_profile(
        out_root, smoke=smoke
    )

    # 1. Prepare Held-In suites (train-only Mel-Viterbi on Angrick) & train-only UBM teachers
    held_in_suites: dict[str, IEEGDatasetSuite] = {}
    pooled_teachers: dict[str, tuple[Float32Array, Float32Array]] = {}
    held_in_summary: dict[str, Any] = {}

    for key, (raw_suite, s_cache_dir) in sorted(held_in_map.items()):
        use_s = raw_suite
        if (
            m1_use_viterbi
            and raw_suite.dataset == "Angrick2025Real"
            and any(t.mel_norm_50hz_f16 is not None for t in raw_suite.train_trials)
        ):
            use_s = refine_train_suite_with_mel_viterbi(
                raw_suite, voice_ctx.mel_judge, device="cpu"
            )
            _assert_zero_val_test_mutation(raw_suite, use_s)
        held_in_suites[key] = use_s

        legacy_dirs = (
            paths.processed_dir / tc_ns / raw_suite.suite_name,
            paths.processed_dir / "ubm_teacher_caches" / key,
            paths.processed_dir / "ubm_teacher_caches" / raw_suite.suite_name,
        )
        t_map, _ = ensure_ubm_teacher_targets(
            use_s,
            s_cache_dir,
            out_teacher_dir=paths.processed_dir / tc_ns / key,
            ubm_python=ubm_python,
            worker_script=worker_script,
            ubm_sizes=(sched.primary_teacher_size,),
            primary_size=sched.primary_teacher_size,
            probe_steps=sched.ubm_heldin_probe_steps,
            lora_steps=sched.ubm_heldin_lora_steps,
            batch_size=sched.batch_size,
            smoke=smoke,
            legacy_teacher_dirs=legacy_dirs,
        )
        pooled_teachers.update(t_map)
        held_in_summary[key] = {
            "subject_id": use_s.subject_id,
            "dataset": use_s.dataset,
            "modality_id": _modality_id_for_suite(use_s),
            "coordinate_space": use_s.coordinate_space,
            "bipolar_topology": use_s.bipolar_topology,
            "n_raw_channels": use_s.n_raw_channels,
            "n_causal_channels": use_s.n_causal_channels,
            "n_train_trials": len(use_s.train_trials),
        }

    distinct_held_in_brains = sorted(
        {f"{s.dataset}:{s.subject_id}" for s in held_in_suites.values()}
    )
    distinct_held_out_brains = sorted(
        {f"{s.dataset}:{s.subject_id}" for s, _ in held_out_map.values()}
    )
    assert set(distinct_held_in_brains).isdisjoint(set(distinct_held_out_brains))

    suites_by_brain: dict[str, list[str]] = {}
    for k_s, s_obj in held_in_suites.items():
        b_id = f"{s_obj.dataset}:{s_obj.subject_id}"
        suites_by_brain.setdefault(b_id, []).append(k_s)
    brain_keys = sorted(suites_by_brain)

    def _train_or_load_shared_12brain(
        *,
        exp_id: str,
        use_ubm_kd: bool,
        seed: int,
    ) -> tuple[CausalDistilledIEEGStudent, dict[str, float]]:
        pt_p = ckpt_root / "exp_cache" / f"{exp_id}.pt"
        cfg_s = _student_cfg_for_mode(smoke=smoke, use_mel_aux_head=(use_ubm_kd and m1_use_mel_aux))
        sig: dict[str, Any] = {
            "protocol_version": V511_PROTOCOL_VERSION,
            "use_ubm_kd": use_ubm_kd,
            "m1_source_tag": m1_source_tag,
            "m1_weights": asdict(m1_w) if use_ubm_kd else {},
            "steps": sched.m2_multicohort_steps,
            "seed": int(seed),
            "held_in_topologies": {
                k: s.bipolar_topology for k, s in sorted(held_in_suites.items())
            },
        }
        cached = _load_json_ckpt(
            out_root, exp_id, smoke=smoke, resume=resume, expected_signature=sig
        )
        if cached is not None and pt_p.exists():
            stu_loaded = CausalDistilledIEEGStudent(cfg_s).to(dev)
            stu_loaded.load_state_dict(
                torch.load(pt_p, map_location=dev, weights_only=False)["state_dict"]
            )
            return stu_loaded.eval(), dict(cached["train_meta"])

        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        stu = CausalDistilledIEEGStudent(cfg_s).to(dev)
        opt = torch.optim.AdamW(stu.parameters(), lr=1.1e-3, weight_decay=1.5e-2, eps=1.0e-4)
        w_use = (
            m1_w
            if use_ubm_kd
            else DistillationLossWeights(
                kd_kl_weight=0.0,
                feat_cos_weight=0.0,
                mel_aux_weight=0.0,
                mel_flux_weight=0.0,
                mel_perceptual_weight=0.0,
            )
        )
        mel_h_dev = (
            voice_ctx.mel_judge.to(dev).eval()
            if (use_ubm_kd and m1_use_mel_aux and w_use.mel_perceptual_weight > 0.0)
            else None
        )
        t_start = time.perf_counter()
        last_m: dict[str, float] = {}
        stu.train()

        for st in range(1, sched.m2_multicohort_steps + 1):
            prog = float(st) / float(max(1, sched.m2_multicohort_steps))
            for pg in opt.param_groups:
                pg["lr"] = 1.1e-3 * (0.08 + 0.46 * (1.0 + math.cos(math.pi * prog)))

            b_choice = brain_keys[int(rng.integers(0, len(brain_keys)))]
            s_candidates = suites_by_brain[b_choice]
            s_key = s_candidates[int(rng.integers(0, len(s_candidates)))]
            cur_s = held_in_suites[s_key]
            mod_id = _modality_id_for_suite(cur_s)
            coords_t = torch.from_numpy(cur_s.student_coords_n4).to(dev)

            bsz = min(sched.batch_size, len(cur_s.train_trials))
            picks = rng.choice(
                len(cur_s.train_trials), size=bsz, replace=(len(cur_s.train_trials) < bsz)
            )
            pk = _collate_student_batch_v51(
                [cur_s.train_trials[int(i)] for i in picks],
                device=dev,
                teacher_map=pooled_teachers if use_ubm_kd else None,
            )
            out = stu.forward_batch(
                pk["x_50"] + 0.12 * torch.randn_like(pk["x_50"]),
                channel_coords_nc=coords_t,
                modality_id=mod_id,
            )
            loss, last_m = compute_causal_distillation_loss(
                out,
                lens_50hz=pk["lens_50"],
                ctc_targets_1d=pk["ctc_cat"],
                ctc_target_lens=pk["ctc_lens"],
                frame_phn_50hz=pk["frame_phn"],
                prosody_tgt_50hz=pk["prosody"],
                teacher_phn_logits_50hz=pk["teacher_phn"],
                teacher_latent_50hz=pk["teacher_lat"],
                mel_tgt_50hz=pk["mel_50"],
                mel_valid_trials=pk["mel_valid"],
                frozen_mel_phn_head=mel_h_dev,
                weights=w_use,
            )
            opt.zero_grad(set_to_none=True)
            torch.autograd.backward(loss)
            nn.utils.clip_grad_norm_(stu.parameters(), 2.0)
            opt.step()

        stu.eval()
        last_m["train_wall_sec"] = round(time.perf_counter() - t_start, 2)
        last_m["num_held_in_brains"] = float(len(distinct_held_in_brains))
        torch.save(
            {
                "exp_id": exp_id,
                "protocol_version": V511_PROTOCOL_VERSION,
                "seed": int(seed),
                "held_in_brains": distinct_held_in_brains,
                "cfg": stu.cfg,
                "weights": w_use,
                "state_dict": copy.deepcopy(stu).cpu().state_dict(),
            },
            pt_p,
        )
        _save_json_ckpt(
            out_root, exp_id, {"train_meta": last_m}, smoke=smoke, config_signature=sig
        )
        return stu, last_m

    # Train/load shared 12-brain B1 & B2 models across all seeds and evaluate unseen brains
    b1_train_metas: list[dict[str, float]] = []
    b2_train_metas: list[dict[str, float]] = []
    shared_pt_path = ckpt_root / "best_multicohort_12brain_student.pt"

    # Per-held-out-brain accumulators across seeds
    ho_accum: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {}
    ho_tv_accum: dict[str, dict[str, dict[str, list[dict[str, list[float]]]]]] = {}
    for ho_key in sorted(held_out_map):
        ho_accum[ho_key] = {"B0": {}, "B1": {}, "B2": {}}
        ho_tv_accum[ho_key] = {"B0": {}, "B1": {}, "B2": {}}

    scratch_cfg = _student_cfg_for_mode(smoke=smoke, use_mel_aux_head=False)
    scratch_w = DistillationLossWeights(kd_kl_weight=0.0, feat_cos_weight=0.0)

    for s_idx, sd in enumerate(seeds):
        stu_b1, b1_tm = _train_or_load_shared_12brain(
            exp_id=f"m2a_shared_12brain_b1_no_ubm_seed{sd}",
            use_ubm_kd=False,
            seed=int(sd),
        )
        stu_b2, b2_tm = _train_or_load_shared_12brain(
            exp_id=f"m2a_shared_12brain_b2_plus_ubm_v51_seed{sd}",
            use_ubm_kd=True,
            seed=int(sd),
        )
        b1_train_metas.append(b1_tm)
        b2_train_metas.append(b2_tm)

        if s_idx == 0:
            torch.save(
                {
                    "protocol_version": V511_PROTOCOL_VERSION,
                    "canonical_seed": int(sd),
                    "held_in_brains": distinct_held_in_brains,
                    "held_in_suites": sorted(held_in_suites),
                    "m1_kd_profile_source": m1_source_tag,
                    "cfg": stu_b2.cfg,
                    "best_distill_weights": m1_w,
                    "state_dict": copy.deepcopy(stu_b2).cpu().state_dict(),
                },
                shared_pt_path,
            )

        for ho_key, (ho_suite, _) in sorted(held_out_map.items()):
            ho_seed_exp_id = f"m2a_unseen_{ho_key}_seed{sd}"
            ho_sig: dict[str, Any] = {
                "protocol_version": V511_PROTOCOL_VERSION,
                "bipolar_topology": ho_suite.bipolar_topology,
                "coordinate_space": ho_suite.coordinate_space,
                "m1_source_tag": m1_source_tag,
                "calib_steps": sched.calib_steps,
                "seed": int(sd),
                "zero_target_val_leakage": True,
            }
            cached_ho_s = _load_json_ckpt(
                out_root, ho_seed_exp_id, smoke=smoke, resume=resume, expected_signature=ho_sig
            )
            if cached_ho_s is not None and "trial_vectors" in cached_ho_s:
                b0_res = dict(cached_ho_s["B0"])
                b1_res = dict(cached_ho_s["B1"])
                b2_res = dict(cached_ho_s["B2"])
                tv_pack = dict(cached_ho_s["trial_vectors"])
            else:
                mod_id = _modality_id_for_suite(ho_suite)
                vocab_prons = (
                    build_vocab_pronunciations(ho_suite.lexicon_words)
                    if ho_suite.dataset != "Dutch-iBIDS"
                    else []
                )

                # B0: Target-only From-Scratch under strict 10/25-trial budgets (0 val touched!)
                b0_res = {}
                b0_tvs: dict[str, dict[str, list[float]]] = {}
                for n_cal, steps_b0 in (
                    (10, sched.m2_scratch_target_10_steps),
                    (25, sched.m2_scratch_target_25_steps),
                ):
                    if len(ho_suite.train_trials) < n_cal:
                        continue
                    cal_slice = ho_suite.train_trials[:n_cal]
                    stu_b0, b0_tr_m = _train_causal_student(
                        cal_slice,
                        (),  # ZERO target val_trials touched!
                        ho_suite.student_coords_n4,
                        dev,
                        cfg=scratch_cfg,
                        weights=scratch_w,
                        steps=steps_b0,
                        batch_size=min(8, n_cal),
                        modality_id=mod_id,
                        teacher_map=None,
                        seed=int(sd) + n_cal,
                    )
                    cp12, cp50, _ = _predict_student_with_modality(
                        stu_b0, ho_suite.student_coords_n4, cal_slice, dev, modality_id=mod_id
                    )
                    ins_b0 = calibrate_ins_bonus_on_val(cal_slice, cp12, cp50, vocab_prons)
                    blank_b0 = calibrate_ctc_blank_bias_on_val(cal_slice, cp12, cp50)
                    tp12, tp50, tpro = _predict_student_with_modality(
                        stu_b0,
                        ho_suite.student_coords_n4,
                        ho_suite.test_trials,
                        dev,
                        modality_id=mod_id,
                    )
                    b0_te_m, b0_tv = _score_decoding_metrics_with_trials(
                        ho_suite.test_trials,
                        tp12,
                        tp50,
                        tpro,
                        vocab_prons=vocab_prons,
                        ins_bonus=ins_b0,
                        blank_bias=blank_b0,
                        compute_bootstrap=True,
                    )
                    b0_te_m["train_wall_sec"] = b0_tr_m["train_wall_sec"]
                    b0_te_m["target_train_trials_used"] = int(n_cal)
                    b0_te_m["target_val_trials_touched"] = 0
                    b0_res[f"{n_cal}_trials"] = b0_te_m
                    b0_tvs[f"{n_cal}_trials"] = b0_tv
                    del stu_b0

                b1_res, b1_tvs = _evaluate_rapid_calibration_v511(
                    stu_b1,
                    ho_suite,
                    dev,
                    vocab_prons=vocab_prons,
                    calib_steps=sched.calib_steps,
                    budgets=(10, 25),
                    seed=int(sd),
                )
                b2_res, b2_tvs = _evaluate_rapid_calibration_v511(
                    stu_b2,
                    ho_suite,
                    dev,
                    vocab_prons=vocab_prons,
                    calib_steps=sched.calib_steps,
                    budgets=(10, 25),
                    seed=int(sd),
                )
                tv_pack = {"B0": b0_tvs, "B1": b1_tvs, "B2": b2_tvs}
                _save_json_ckpt(
                    out_root,
                    ho_seed_exp_id,
                    {"B0": b0_res, "B1": b1_res, "B2": b2_res, "trial_vectors": tv_pack},
                    smoke=smoke,
                    config_signature=ho_sig,
                )

            for r_tag, r_dict in (("B0", b0_res), ("B1", b1_res), ("B2", b2_res)):
                for b_key, m_obj in r_dict.items():
                    ho_accum[ho_key][r_tag].setdefault(b_key, []).append(m_obj)
                    t_raw = tv_pack.get(r_tag, {}).get(b_key, {})
                    ho_tv_accum[ho_key][r_tag].setdefault(b_key, []).append(
                        {str(k): [float(x) for x in v] for k, v in dict(t_raw).items()}
                    )

        del stu_b1, stu_b2
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Aggregate multi-seed stats for the 3 unseen Held-Out brains
    unseen_evals: dict[str, Any] = {}
    for ho_key, (ho_suite, _) in sorted(held_out_map.items()):
        mod_id = _modality_id_for_suite(ho_suite)

        def _agg_rung_budgets(
            r_tag: str,
            _ho_key: str = ho_key,
        ) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
            out_r: dict[str, Any] = {}
            ms_by_b: dict[str, dict[str, Any]] = {}
            for b_key, m_list in ho_accum[_ho_key][r_tag].items():
                tv_list = ho_tv_accum[_ho_key][r_tag].get(b_key, [])
                ms_b = _build_multiseed_summary(seeds, [], m_list, tv_list)
                ms_by_b[b_key] = ms_b
                entry_b = dict(m_list[0])
                entry_b["multiseed_summary"] = ms_b
                entry_b["bootstrap_ci95"] = ms_b["bootstrap_ci95"]
                out_r[b_key] = entry_b
            return out_r, ms_by_b

        b0_out, b0_ms = _agg_rung_budgets("B0")
        b1_out, b1_ms = _agg_rung_budgets("B1")
        b2_out, b2_ms = _agg_rung_budgets("B2")

        def _budget_delta_and_perm(
            r_a: str,
            r_b: str,
            b_key: str,
            ms_a: dict[str, Any],
            ms_b: dict[str, Any],
            p_seed: int,
            _ho_key: str = ho_key,
        ) -> dict[str, Any]:
            if b_key not in ms_a or b_key not in ms_b:
                return {}
            d = _metric_deltas(
                _multiseed_mean_metric_dict(ms_a[b_key], "test"),
                _multiseed_mean_metric_dict(ms_b[b_key], "test"),
            )
            perm = _paired_permutation_suite_summary(
                ho_tv_accum[_ho_key][r_a].get(b_key, []),
                ho_tv_accum[_ho_key][r_b].get(b_key, []),
                seed=p_seed,
            )
            return {**d, "paired_permutation_test": perm}

        unseen_evals[ho_key] = {
            "suite_name": ho_suite.suite_name,
            "dataset": ho_suite.dataset,
            "subject_id": ho_suite.subject_id,
            "modality_id": mod_id,
            "modality_label": "ECoG" if mod_id == 1 else "3D-sEEG",
            "coordinate_space": ho_suite.coordinate_space,
            "bipolar_topology": ho_suite.bipolar_topology,
            "n_raw_channels": ho_suite.n_raw_channels,
            "n_causal_channels": ho_suite.n_causal_channels,
            "num_test_trials": len(ho_suite.test_trials),
            "zero_target_val_leakage_verified": True,
            "rungs": {
                "B0_from_scratch_target_only": b0_out,
                "B1_multicohort_12brain_no_ubm": b1_out,
                "B2_multicohort_12brain_plus_ubm_v51": b2_out,
            },
            "deltas": {
                "zero_shot_B2_vs_B1": _budget_delta_and_perm(
                    "B2", "B1", "zero_shot", b2_ms, b1_ms, 501
                ),
                "10_trials_B1_vs_B0": _budget_delta_and_perm(
                    "B1", "B0", "10_trials", b1_ms, b0_ms, 502
                ),
                "10_trials_B2_vs_B1": _budget_delta_and_perm(
                    "B2", "B1", "10_trials", b2_ms, b1_ms, 503
                ),
                "10_trials_B2_vs_B0": _budget_delta_and_perm(
                    "B2", "B0", "10_trials", b2_ms, b0_ms, 504
                ),
                "25_trials_B1_vs_B0": _budget_delta_and_perm(
                    "B1", "B0", "25_trials", b1_ms, b0_ms, 505
                ),
                "25_trials_B2_vs_B1": _budget_delta_and_perm(
                    "B2", "B1", "25_trials", b2_ms, b1_ms, 506
                ),
                "25_trials_B2_vs_B0": _budget_delta_and_perm(
                    "B2", "B0", "25_trials", b2_ms, b0_ms, 507
                ),
            },
        }

    # 3. Evaluate `Angrick (50words + SyllableRepetition)` co-training boost on `NGSLS` (multi-seed)
    ng_suite_raw, ng_cache_dir = ngsls_pair
    ng_use = (
        refine_train_suite_with_mel_viterbi(ng_suite_raw, voice_ctx.mel_judge, device="cpu")
        if (
            m1_use_viterbi
            and any(t.mel_norm_50hz_f16 is not None for t in ng_suite_raw.train_trials)
        )
        else ng_suite_raw
    )
    if ng_use is not ng_suite_raw:
        _assert_zero_val_test_mutation(ng_suite_raw, ng_use)

    ng_teachers, _ = ensure_ubm_teacher_targets(
        ng_use,
        ng_cache_dir,
        out_teacher_dir=paths.processed_dir / tc_ns / "angrick_ngsls",
        ubm_python=ubm_python,
        worker_script=worker_script,
        ubm_sizes=sched.ubm_sizes,
        primary_size=sched.primary_teacher_size,
        probe_steps=sched.ubm_heldin_probe_steps,
        lora_steps=sched.ubm_heldin_lora_steps,
        batch_size=sched.batch_size,
        smoke=smoke,
        legacy_teacher_dirs=(
            paths.processed_dir / tc_ns / ng_suite_raw.suite_name,
            paths.processed_dir / "ubm_teacher_caches" / ng_suite_raw.suite_name,
            paths.processed_dir / "ubm_teacher_caches" / "angrick_ngsls",
        ),
    )
    co_teachers = {**pooled_teachers, **ng_teachers}
    ng_forbidden = {t.trial_id for t in (*ng_use.val_trials, *ng_use.test_trials)}
    co_train_trials = (
        *held_in_suites["angrick_50words"].train_trials,
        *held_in_suites["angrick_syllables"].train_trials,
        *ng_use.train_trials,
    )
    assert all(t.trial_id not in ng_forbidden for t in co_train_trials)
    ng_vocab = build_vocab_pronunciations(ng_use.lexicon_words)
    co_cfg = _student_cfg_for_mode(smoke=smoke, use_mel_aux_head=m1_use_mel_aux)

    single_vals: list[dict[str, Any]] = []
    single_tests: list[dict[str, Any]] = []
    single_tvs: list[dict[str, list[float]]] = []
    co_vals: list[dict[str, Any]] = []
    co_tests: list[dict[str, Any]] = []
    co_tvs: list[dict[str, list[float]]] = []
    ng_single_tr0: dict[str, float] = {}
    ng_co_tr0: dict[str, float] = {}

    for s_idx, sd in enumerate(seeds):
        cotrain_exp_id = f"m2a_angrick_50w_syllables_ngsls_cotrain_seed{sd}"
        co_sig: dict[str, Any] = {
            "protocol_version": V511_PROTOCOL_VERSION,
            "bipolar_topology": ng_use.bipolar_topology,
            "m1_source_tag": m1_source_tag,
            "steps": sched.m2_cotrain_ngsls_steps,
            "seed": int(sd),
        }
        cached_co = _load_json_ckpt(
            out_root, cotrain_exp_id, smoke=smoke, resume=resume, expected_signature=co_sig
        )
        if cached_co is not None and "single_tv" in cached_co and "co_tv" in cached_co:
            sv, st_m, s_tr = (
                dict(cached_co["single_val"]),
                dict(cached_co["single_test"]),
                dict(cached_co["single_tr"]),
            )
            cv, ct_m, c_tr = (
                dict(cached_co["co_val"]),
                dict(cached_co["co_test"]),
                dict(cached_co["co_tr"]),
            )
            s_tv = {str(k): [float(x) for x in v] for k, v in dict(cached_co["single_tv"]).items()}
            c_tv = {str(k): [float(x) for x in v] for k, v in dict(cached_co["co_tv"]).items()}
        else:
            stu_ng_single, s_tr = _train_causal_student(
                ng_use.train_trials,
                ng_use.val_trials,
                ng_use.student_coords_n4,
                dev,
                cfg=co_cfg,
                weights=m1_w,
                steps=sched.m2_cotrain_ngsls_steps,
                batch_size=sched.batch_size,
                modality_id=1,
                teacher_map=ng_teachers,
                frozen_mel_phn_head=voice_ctx.mel_judge if m1_use_mel_aux else None,
                seed=int(sd),
            )
            sv, st_m, _, _, s_tv = _evaluate_student_on_suite_v511(
                stu_ng_single, ng_use, dev, vocab_prons=ng_vocab, modality_id=1
            )
            del stu_ng_single

            stu_ng_co, c_tr = _train_causal_student(
                co_train_trials,
                ng_use.val_trials,
                ng_use.student_coords_n4,
                dev,
                cfg=co_cfg,
                weights=m1_w,
                steps=sched.m2_cotrain_ngsls_steps,
                batch_size=sched.batch_size,
                modality_id=1,
                teacher_map=co_teachers,
                frozen_mel_phn_head=voice_ctx.mel_judge if m1_use_mel_aux else None,
                seed=int(sd),
            )
            cv, ct_m, _, _, c_tv = _evaluate_student_on_suite_v511(
                stu_ng_co, ng_use, dev, vocab_prons=ng_vocab, modality_id=1
            )
            del stu_ng_co
            _save_json_ckpt(
                out_root,
                cotrain_exp_id,
                {
                    "single_tr": s_tr,
                    "single_val": sv,
                    "single_test": st_m,
                    "single_tv": s_tv,
                    "co_tr": c_tr,
                    "co_val": cv,
                    "co_test": ct_m,
                    "co_tv": c_tv,
                },
                smoke=smoke,
                config_signature=co_sig,
            )

        single_vals.append(sv)
        single_tests.append(st_m)
        single_tvs.append(s_tv)
        co_vals.append(cv)
        co_tests.append(ct_m)
        co_tvs.append(c_tv)
        if s_idx == 0:
            ng_single_tr0 = s_tr
            ng_co_tr0 = c_tr

    single_ms = _build_multiseed_summary(seeds, single_vals, single_tests, single_tvs)
    co_ms = _build_multiseed_summary(seeds, co_vals, co_tests, co_tvs)
    angrick_cotrain_report: dict[str, Any] = {
        "target_suite": ng_use.suite_name,
        "coordinate_space": ng_use.coordinate_space,
        "bipolar_topology": ng_use.bipolar_topology,
        "co_train_trial_counts": {
            "angrick_50words_train": len(held_in_suites["angrick_50words"].train_trials),
            "angrick_syllables_train": len(held_in_suites["angrick_syllables"].train_trials),
            "angrick_ngsls_train": len(ng_use.train_trials),
            "pooled_train_total": len(co_train_trials),
        },
        "ngsls_single_task_v51": {
            "train_meta": ng_single_tr0,
            "val_metrics": single_vals[0],
            "test_metrics": single_tests[0],
            "multiseed_summary": single_ms,
            "bootstrap_ci95": single_ms["bootstrap_ci95"],
        },
        "ngsls_plus_50words_plus_syllables_cotrained_v51": {
            "train_meta": ng_co_tr0,
            "val_metrics": co_vals[0],
            "test_metrics": co_tests[0],
            "multiseed_summary": co_ms,
            "bootstrap_ci95": co_ms["bootstrap_ci95"],
        },
        "delta_cotrained_vs_single_task": {
            "val": _metric_deltas(
                _multiseed_mean_metric_dict(co_ms, "val"),
                _multiseed_mean_metric_dict(single_ms, "val"),
            ),
            "test": _metric_deltas(
                _multiseed_mean_metric_dict(co_ms, "test"),
                _multiseed_mean_metric_dict(single_ms, "test"),
            ),
            "paired_permutation_test": _paired_permutation_suite_summary(
                co_tvs, single_tvs, seed=601
            ),
        },
    }

    report = {
        "stage": "M2A_15brain_multicohort_joint_pretraining",
        "protocol_version": V511_PROTOCOL_VERSION,
        "smoke": smoke,
        "device": str(dev),
        "seed": primary_seed,
        "seeds": list(seeds),
        "bootstrap_resamples": STAT_BOOTSTRAP_RESAMPLES,
        "coordinate_space_audit_note": (
            "Each cohort retains its native documented anatomical coordinate frame "
            "(Angrick planar 2x8x8 cortical template mm; Bouchard NWB cortical surface or "
            "planar 16x16 template mm; Dutch-iBIDS subject-native AC-PC mm) rather than "
            "assuming a single unified stereotactic MNI152 transform."
        ),
        "m1_kd_profile_source": m1_source_tag,
        "num_held_in_brains": len(distinct_held_in_brains),
        "num_held_out_unseen_brains": len(distinct_held_out_brains),
        "held_in_brains": distinct_held_in_brains,
        "held_out_unseen_brains": distinct_held_out_brains,
        "held_in_suites": held_in_summary,
        "shared_student_train_meta": {
            "B1_no_ubm": b1_train_metas[0],
            "B2_plus_ubm_v51": b2_train_metas[0],
            "shared_checkpoint": _rel_path_str(shared_pt_path, paths),
        },
        "unseen_held_out_evaluations": unseen_evals,
        "angrick_intrapatient_openvocab_cotraining": angrick_cotrain_report,
    }
    (out_root / "m2_multicohort_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def run_stage_m2_spatial_law(
    paths: StoragePaths,
    *,
    ubm_python: Path,
    worker_script: Path,
    schedule: V51SprintSchedule | None = None,
    smoke: bool = False,
    resume: bool = True,
) -> dict[str, Any]:
    """Stage M2B (`v5.1.1`): True 500 Hz physical 2D bipolar pitch scaling law (`4/8/12 mm`)."""
    sched = schedule or (V51SprintSchedule.for_smoke() if smoke else V51SprintSchedule())
    seeds = _effective_seeds(sched)
    primary_seed = seeds[0]
    dev = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if (not smoke and torch.backends.mps.is_available()) else "cpu")
    )
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")

    out_root, _, _, tc_ns = _sprint_dirs(paths, smoke=smoke)
    voice_ctx = _load_or_build_voice_stack(paths, dev, smoke=smoke)
    m1_suites = _resolve_m1_suites(paths, voice_ctx, smoke=smoke)

    m1_report_p = out_root / "m1_ablation_report.json"
    m1_winners_map: dict[str, Any] = {}
    if m1_report_p.exists():
        m1_blob = json.loads(m1_report_p.read_text(encoding="utf-8"))
        if bool(m1_blob.get("smoke", not smoke)) == smoke:
            m1_winners_map = m1_blob.get("winning_configs_by_suite", {})
    fallback_w, fallback_mel_aux, fallback_vit, _ = _select_global_m1_kd_profile(
        out_root, smoke=smoke
    )

    spatial_suites_report: dict[str, Any] = {}
    for canonical_key in ("bouchard_EC2", "angrick_50words"):
        base_suite, base_cache_dir = m1_suites[canonical_key]
        mod_id = _modality_id_for_suite(base_suite)
        vocab_prons = build_vocab_pronunciations(base_suite.lexicon_words)

        suite_win_cfg = m1_winners_map.get(canonical_key)
        if isinstance(suite_win_cfg, dict) and isinstance(
            suite_win_cfg.get("distill_weights"), dict
        ):
            ubm_w = _distill_weights_from_dict(suite_win_cfg["distill_weights"])
            use_mel_aux = bool(suite_win_cfg.get("use_mel_aux_head", False))
            use_viterbi = bool(suite_win_cfg.get("mel_viterbi_train_aligned", False))
        else:
            ubm_w = fallback_w
            use_mel_aux = fallback_mel_aux and any(
                t.mel_norm_50hz_f16 is not None for t in base_suite.train_trials
            )
            use_viterbi = fallback_vit and any(
                t.mel_norm_50hz_f16 is not None for t in base_suite.train_trials
            )

        rows_3x2: list[dict[str, Any]] = []
        for grid_stride in (1, 2, 3):
            pitch_mm = SPATIAL_PITCH_MM_BY_STRIDE[grid_stride]
            sub_suite = subsample_ieeg_suite_spatial_pitch(base_suite, grid_stride)
            assert sub_suite.student_coords_n4.shape[0] == sub_suite.n_causal_channels
            assert sub_suite.train_trials[0].causal_50hz_f16.shape[1] == sub_suite.n_causal_channels

            legacy_t: tuple[Path, ...]
            if grid_stride == 1:
                sub_cache_dir = base_cache_dir
                t_dir = paths.processed_dir / tc_ns / canonical_key
                legacy_t = (
                    paths.processed_dir / tc_ns / base_suite.suite_name,
                    paths.processed_dir / "ubm_teacher_caches" / base_suite.suite_name,
                    paths.processed_dir / "ubm_teacher_caches" / canonical_key,
                )
            else:
                sub_ns = "v511_spatial_suites_smoke" if smoke else "v511_spatial_suites"
                sub_cache_dir = (
                    paths.processed_dir / sub_ns / f"{canonical_key}_stride{grid_stride}"
                )
                if not (sub_cache_dir / "suite_manifest.json").exists():
                    _save_suite_cache(sub_cache_dir, sub_suite)
                t_dir = paths.processed_dir / tc_ns / f"{canonical_key}_stride{grid_stride}"
                legacy_t = (
                    paths.processed_dir
                    / "ubm_teacher_caches"
                    / f"{canonical_key}_stride{grid_stride}",
                )

            teacher_map, _ = ensure_ubm_teacher_targets(
                sub_suite,
                sub_cache_dir,
                out_teacher_dir=t_dir,
                ubm_python=ubm_python,
                worker_script=worker_script,
                ubm_sizes=(sched.primary_teacher_size,),
                primary_size=sched.primary_teacher_size,
                probe_steps=sched.ubm_spatial_probe_steps,
                lora_steps=sched.ubm_spatial_lora_steps,
                batch_size=sched.batch_size,
                smoke=smoke,
                legacy_teacher_dirs=legacy_t,
            )

            ubm_train_suite = (
                refine_train_suite_with_mel_viterbi(sub_suite, voice_ctx.mel_judge, device="cpu")
                if use_viterbi
                else sub_suite
            )
            if ubm_train_suite is not sub_suite:
                _assert_zero_val_test_mutation(sub_suite, ubm_train_suite)

            scratch_cfg = _student_cfg_for_mode(smoke=smoke, use_mel_aux_head=False)
            scratch_w = DistillationLossWeights(kd_kl_weight=0.0, feat_cos_weight=0.0)
            ubm_cfg = _student_cfg_for_mode(smoke=smoke, use_mel_aux_head=use_mel_aux)
            gru_cfg = _gru_cfg_for_mode(sub_suite.n_causal_channels, smoke=smoke)

            scr_vals: list[dict[str, Any]] = []
            scr_tests: list[dict[str, Any]] = []
            scr_tvs: list[dict[str, list[float]]] = []
            gru_vals: list[dict[str, Any]] = []
            gru_tests: list[dict[str, Any]] = []
            gru_tvs: list[dict[str, list[float]]] = []
            ubm_vals: list[dict[str, Any]] = []
            ubm_tests: list[dict[str, Any]] = []
            ubm_tvs: list[dict[str, list[float]]] = []
            scr_tr0: dict[str, float] = {}
            gru_tr0: dict[str, float] = {}
            ubm_tr0: dict[str, float] = {}

            for s_idx, sd in enumerate(seeds):
                exp_id = f"m2b_{canonical_key}_stride{grid_stride}_{pitch_mm}mm_seed{sd}"
                row_sig: dict[str, Any] = {
                    "protocol_version": V511_PROTOCOL_VERSION,
                    "bipolar_topology": sub_suite.bipolar_topology,
                    "n_causal_channels": sub_suite.n_causal_channels,
                    "ubm_weights": asdict(ubm_w),
                    "use_mel_aux": use_mel_aux,
                    "use_viterbi": use_viterbi,
                    "steps": sched.m2_spatial_steps,
                    "seed": int(sd),
                }
                cached_sd = _load_json_ckpt(
                    out_root, exp_id, smoke=smoke, resume=resume, expected_signature=row_sig
                )
                if cached_sd is not None and "ubm_tv" in cached_sd and "gru_tv" in cached_sd:
                    sv, st_m, s_tr = (
                        dict(cached_sd["scr_val"]),
                        dict(cached_sd["scr_test"]),
                        dict(cached_sd["scr_tr"]),
                    )
                    gv, gt_m, g_tr = (
                        dict(cached_sd["gru_val"]),
                        dict(cached_sd["gru_test"]),
                        dict(cached_sd["gru_tr"]),
                    )
                    uv, ut_m, u_tr = (
                        dict(cached_sd["ubm_val"]),
                        dict(cached_sd["ubm_test"]),
                        dict(cached_sd["ubm_tr"]),
                    )
                    s_tv = {
                        str(k): [float(x) for x in v] for k, v in dict(cached_sd["scr_tv"]).items()
                    }
                    g_tv = {
                        str(k): [float(x) for x in v] for k, v in dict(cached_sd["gru_tv"]).items()
                    }
                    u_tv = {
                        str(k): [float(x) for x in v] for k, v in dict(cached_sd["ubm_tv"]).items()
                    }
                else:
                    stu_scr, s_tr = _train_causal_student(
                        sub_suite.train_trials,
                        sub_suite.val_trials,
                        sub_suite.student_coords_n4,
                        dev,
                        cfg=scratch_cfg,
                        weights=scratch_w,
                        steps=sched.m2_spatial_steps,
                        batch_size=sched.batch_size,
                        modality_id=mod_id,
                        teacher_map=None,
                        seed=int(sd),
                    )
                    sv, st_m, _, _, s_tv = _evaluate_student_on_suite_v511(
                        stu_scr, sub_suite, dev, vocab_prons=vocab_prons, modality_id=mod_id
                    )
                    del stu_scr

                    gru_m, g_tr = _train_causal_gru_baseline(
                        sub_suite.train_trials,
                        sub_suite.val_trials,
                        dev,
                        cfg=gru_cfg,
                        steps=sched.m2_spatial_steps,
                        batch_size=sched.batch_size,
                        seed=int(sd),
                    )
                    gv, gt_m, _, _, g_tv = _evaluate_student_on_suite_v511(
                        gru_m, sub_suite, dev, vocab_prons=vocab_prons, modality_id=mod_id
                    )
                    del gru_m

                    stu_ubm, u_tr = _train_causal_student(
                        ubm_train_suite.train_trials,
                        ubm_train_suite.val_trials,
                        ubm_train_suite.student_coords_n4,
                        dev,
                        cfg=ubm_cfg,
                        weights=ubm_w,
                        steps=sched.m2_spatial_steps,
                        batch_size=sched.batch_size,
                        modality_id=mod_id,
                        teacher_map=teacher_map,
                        frozen_mel_phn_head=voice_ctx.mel_judge if use_mel_aux else None,
                        seed=int(sd),
                    )
                    uv, ut_m, _, _, u_tv = _evaluate_student_on_suite_v511(
                        stu_ubm, ubm_train_suite, dev, vocab_prons=vocab_prons, modality_id=mod_id
                    )
                    del stu_ubm

                    _save_json_ckpt(
                        out_root,
                        exp_id,
                        {
                            "scr_tr": s_tr,
                            "scr_val": sv,
                            "scr_test": st_m,
                            "scr_tv": s_tv,
                            "gru_tr": g_tr,
                            "gru_val": gv,
                            "gru_test": gt_m,
                            "gru_tv": g_tv,
                            "ubm_tr": u_tr,
                            "ubm_val": uv,
                            "ubm_test": ut_m,
                            "ubm_tv": u_tv,
                        },
                        smoke=smoke,
                        config_signature=row_sig,
                    )

                scr_vals.append(sv)
                scr_tests.append(st_m)
                scr_tvs.append(s_tv)
                gru_vals.append(gv)
                gru_tests.append(gt_m)
                gru_tvs.append(g_tv)
                ubm_vals.append(uv)
                ubm_tests.append(ut_m)
                ubm_tvs.append(u_tv)
                if s_idx == 0:
                    scr_tr0, gru_tr0, ubm_tr0 = s_tr, g_tr, u_tr

            scr_ms = _build_multiseed_summary(seeds, scr_vals, scr_tests, scr_tvs)
            gru_ms = _build_multiseed_summary(seeds, gru_vals, gru_tests, gru_tvs)
            ubm_ms = _build_multiseed_summary(seeds, ubm_vals, ubm_tests, ubm_tvs)

            scr_m = _multiseed_mean_metric_dict(scr_ms, "test")
            gru_m_mean = _multiseed_mean_metric_dict(gru_ms, "test")
            ubm_m = _multiseed_mean_metric_dict(ubm_ms, "test")

            def _diff_pp(a: Any, b: Any) -> float | None:
                if a is not None and b is not None:
                    return round((float(a) - float(b)) * 100.0, 2)
                return None

            def _diff_ms(a: Any, b: Any) -> float | None:
                if a is not None and b is not None:
                    return round(float(a) - float(b), 2)
                return None

            perm_vs_scr = _paired_permutation_suite_summary(
                ubm_tvs, scr_tvs, seed=700 + grid_stride
            )
            perm_vs_gru = _paired_permutation_suite_summary(
                ubm_tvs, gru_tvs, seed=750 + grid_stride
            )

            row_entry: dict[str, Any] = {
                "grid_stride": grid_stride,
                "electrode_pitch_mm": pitch_mm,
                "bipolar_topology": sub_suite.bipolar_topology,
                "coordinate_space": sub_suite.coordinate_space,
                "n_raw_channels": sub_suite.n_raw_channels,
                "n_causal_channels": sub_suite.n_causal_channels,
                "gru_ctc_2layer_scratch": {
                    "train_meta": gru_tr0,
                    "val_metrics": gru_vals[0],
                    "test_metrics": gru_tests[0],
                    "multiseed_summary": gru_ms,
                    "bootstrap_ci95": gru_ms["bootstrap_ci95"],
                },
                "from_scratch_causal": {
                    "train_meta": scr_tr0,
                    "val_metrics": scr_vals[0],
                    "test_metrics": scr_tests[0],
                    "multiseed_summary": scr_ms,
                    "bootstrap_ci95": scr_ms["bootstrap_ci95"],
                },
                "ubm_distilled_v51": {
                    "train_meta": ubm_tr0,
                    "val_metrics": ubm_vals[0],
                    "test_metrics": ubm_tests[0],
                    "multiseed_summary": ubm_ms,
                    "bootstrap_ci95": ubm_ms["bootstrap_ci95"],
                },
                "ubm_spatial_compensation_gain": {
                    "per_gain_pp": _diff_pp(scr_m.get("raw_per"), ubm_m.get("raw_per")),
                    "blank_calibrated_per_gain_pp": _diff_pp(
                        scr_m.get("blank_calibrated_per"), ubm_m.get("blank_calibrated_per")
                    ),
                    "text_wer_gain_pp": _diff_pp(
                        scr_m.get("decoded_text_wer"), ubm_m.get("decoded_text_wer")
                    ),
                    "blind_cv_mae_gain_ms": _diff_ms(
                        scr_m.get("blind_cv_boundary_mae_ms"),
                        ubm_m.get("blind_cv_boundary_mae_ms"),
                    ),
                    "cv_mae_gain_ms": _diff_ms(
                        scr_m.get("cv_boundary_mae_ms"), ubm_m.get("cv_boundary_mae_ms")
                    ),
                    "vad_auroc_gain_pp": _diff_pp(ubm_m.get("vad_auroc"), scr_m.get("vad_auroc")),
                    "per_gain_vs_gru_pp": _diff_pp(gru_m_mean.get("raw_per"), ubm_m.get("raw_per")),
                    "paired_permutation_test": perm_vs_scr,
                    "paired_permutation_vs_gru": perm_vs_gru,
                },
            }
            rows_3x2.append(row_entry)
            print(
                f"[M2B {canonical_key} | {pitch_mm}mm "
                f"({sub_suite.n_raw_channels}ch, {len(seeds)}s)] "
                f"GRU PER={gru_m_mean.get('raw_per')} | Scratch PER={scr_m.get('raw_per')} | "
                f"UBM v5.1.1 PER={ubm_m.get('raw_per')} "
                f"(gain={row_entry['ubm_spatial_compensation_gain']['per_gain_pp']} pp, "
                f"p={perm_vs_scr.get('raw_per', {}).get('p_value')})",
                flush=True,
            )

        spatial_suites_report[canonical_key] = {
            "canonical_key": canonical_key,
            "suite_name": base_suite.suite_name,
            "dataset": base_suite.dataset,
            "subject_id": base_suite.subject_id,
            "coordinate_space": base_suite.coordinate_space,
            "scaling_table_3x2": rows_3x2,
        }

    report = {
        "stage": "M2B_physical_electrode_pitch_scaling_law",
        "protocol_version": V511_PROTOCOL_VERSION,
        "smoke": smoke,
        "device": str(dev),
        "seed": primary_seed,
        "seeds": list(seeds),
        "bootstrap_resamples": STAT_BOOTSTRAP_RESAMPLES,
        "pitches_mm": [4, 8, 12],
        "grid_strides": [1, 2, 3],
        "physical_bipolar_reextraction": (
            "True physical 2D adjacent bipolar re-extraction from 500 Hz monopolar iEEG with "
            "train-only TrainSplitScaler at every pitch (zero-row-wrap 4/8/12 mm spacing)."
        ),
        "suites": spatial_suites_report,
    }
    (out_root / "m2_spatial_scaling_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def _stream_predict_onnx_on_trials(
    runner: StatefulONNXCausalIEEGStudent,
    trials: Sequence[IEEGSpeechTrial],
    *,
    measure_latency_max_trials: int = 16,
) -> tuple[list[Float32Array], list[Float32Array], list[Float32Array], list[float]]:
    """Run stateful `20 ms` ONNX step-by-step across all `trials` on single-core CPU."""
    if trials:
        runner.reset()
        warm = trials[0].causal_50hz_f16[:5].astype(np.float32)
        for wf in warm:
            _ = runner.step_20ms(wf)

    p12_all: list[Float32Array] = []
    p50_all: list[Float32Array] = []
    pro_all: list[Float32Array] = []
    step_ms: list[float] = []

    for idx_tr, tr in enumerate(trials):
        runner.reset()
        frames = tr.causal_50hz_f16.astype(np.float32)
        p12_seq: list[Float32Array] = []
        p50_seq: list[Float32Array] = []
        pro_seq: list[Float32Array] = []
        rec_lat = idx_tr < measure_latency_max_trials

        for f_i in range(frames.shape[0]):
            t0 = time.perf_counter() if rec_lat else 0.0
            phn_50, pro_50, _, phn_12 = runner.step_20ms(frames[f_i])
            if rec_lat:
                step_ms.append((time.perf_counter() - t0) * 1000.0)
            p50_seq.append(phn_50)
            pro_seq.append(pro_50)
            if phn_12 is not None:
                p12_seq.append(phn_12)

        p50_arr = np.stack(p50_seq, axis=0).astype(np.float32)
        pro_arr = np.stack(pro_seq, axis=0).astype(np.float32)
        p12_arr = (
            np.stack(p12_seq, axis=0).astype(np.float32)
            if p12_seq
            else np.zeros((0, B2T_NUM_PHONEMES), dtype=np.float32)
        )
        p12_all.append(p12_arr)
        p50_all.append(p50_arr)
        pro_all.append(pro_arr)

    return p12_all, p50_all, pro_all, step_ms


def _verify_onnx_runner_zero_future_leak(
    runner: StatefulONNXCausalIEEGStudent,
    *,
    n_frames: int = 32,
) -> float:
    """Verify `+50.0` future shock at `t >= n_frames // 2` produces `0.0` prefix diff in ONNX."""
    rng = np.random.default_rng(2026)
    x_clean = rng.standard_normal((n_frames, runner.n_channels)).astype(np.float32)
    x_pert = x_clean.copy()
    half = n_frames // 2
    x_pert[half:] += 50.0

    runner.reset()
    out_clean = np.stack([runner.step_20ms(x_clean[t])[0] for t in range(n_frames)], axis=0)
    runner.reset()
    out_pert = np.stack([runner.step_20ms(x_pert[t])[0] for t in range(n_frames)], axis=0)
    return float(np.max(np.abs(out_clean[:half] - out_pert[:half])))


def run_stage_m3_q8_audit(
    paths: StoragePaths,
    *,
    ubm_python: Path,
    worker_script: Path,
    schedule: V51SprintSchedule | None = None,
    smoke: bool = False,
    resume: bool = True,
) -> dict[str, Any]:
    """Stage M3: `FP32 -> INT8 Q8` stateful CPU ONNX numerical, latency & `PER/WER` parity audit."""
    sched = schedule or (V51SprintSchedule.for_smoke() if smoke else V51SprintSchedule())
    out_root, ckpt_root, onnx_root, _ = _sprint_dirs(paths, smoke=smoke)
    voice_ctx = _load_or_build_voice_stack(paths, torch.device("cpu"), smoke=smoke)
    m1_suites = _resolve_m1_suites(paths, voice_ctx, smoke=smoke)

    # Ensure Stage M1 winning checkpoints exist if `--stage m3_q8` was invoked standalone
    missing_winners = [
        k for k in M3_CANONICAL_SUITES if not (ckpt_root / f"{k}_winning_student.pt").exists()
    ]
    if missing_winners:
        print(
            f"[M3 Q8 Audit] Missing M1 winning checkpoints {missing_winners}; running M1 first...",
            flush=True,
        )
        run_stage_m1_ablation(
            paths,
            ubm_python=ubm_python,
            worker_script=worker_script,
            schedule=sched,
            smoke=smoke,
            resume=resume,
        )

    suites_q8_audit: dict[str, Any] = {}
    for canonical_key in M3_CANONICAL_SUITES:
        exp_id = f"m3_q8_parity_{canonical_key}"
        fp32_p = onnx_root / f"{canonical_key}_student_fp32.onnx"
        q8_p = onnx_root / f"{canonical_key}_student_q8.onnx"
        win_pt = torch.load(
            ckpt_root / f"{canonical_key}_winning_student.pt",
            map_location="cpu",
            weights_only=False,
        )
        m3_sig: dict[str, Any] = {
            "protocol_version": V511_PROTOCOL_VERSION,
            "winning_rung": str(win_pt.get("winning_rung", "unknown")),
            "bipolar_topology": str(win_pt.get("bipolar_topology", "unknown")),
        }
        cached_m3 = _load_json_ckpt(
            out_root, exp_id, smoke=smoke, resume=resume, expected_signature=m3_sig
        )
        if cached_m3 is not None and fp32_p.exists() and q8_p.exists() and "audit" in cached_m3:
            suites_q8_audit[canonical_key] = cached_m3["audit"]
            continue

        suite, _ = m1_suites[canonical_key]
        mod_id = _modality_id_for_suite(suite)
        vocab_prons = build_vocab_pronunciations(suite.lexicon_words)

        stu_cfg: CausalStudentConfig = win_pt["cfg"]
        stu = CausalDistilledIEEGStudent(stu_cfg).eval()
        stu.load_state_dict(win_pt["state_dict"])
        ins_bonus = float(win_pt.get("ins_bonus", 0.85))

        if not fp32_p.exists() or not q8_p.exists():
            fp32_p, q8_p, q_sizes = _export_student_fp32_and_q8_onnx(
                stu,
                suite.student_coords_n4,
                onnx_root=onnx_root,
                stem=f"{canonical_key}_student",
                modality_id=mod_id,
            )
        else:
            q_sizes = quantize_student_onnx_int8(fp32_p, q8_p)

        fp32_runner = StatefulONNXCausalIEEGStudent.from_onnx_path(fp32_p, ort_threads=1)
        q8_runner = StatefulONNXCausalIEEGStudent.from_onnx_path(q8_p, ort_threads=1)

        fp32_leak = _verify_onnx_runner_zero_future_leak(fp32_runner)
        q8_leak = _verify_onnx_runner_zero_future_leak(q8_runner)
        if fp32_leak != 0.0 or q8_leak != 0.0:
            raise AssertionError(
                f"Future leakage non-zero on {canonical_key}: fp32={fp32_leak}, q8={q8_leak}"
            )

        # Calibrate CTC `blank_bias` strictly on `val_trials` for FP32 and Q8 independently
        fp_v12, fp_v50, _, _ = _stream_predict_onnx_on_trials(
            fp32_runner, suite.val_trials, measure_latency_max_trials=0
        )
        q8_v12, q8_v50, _, _ = _stream_predict_onnx_on_trials(
            q8_runner, suite.val_trials, measure_latency_max_trials=0
        )
        fp32_blank_bias_val = calibrate_ctc_blank_bias_on_val(suite.val_trials, fp_v12, fp_v50)
        q8_blank_bias_val = calibrate_ctc_blank_bias_on_val(suite.val_trials, q8_v12, q8_v50)

        fp12, fp50, fp_pro, fp_lat = _stream_predict_onnx_on_trials(fp32_runner, suite.test_trials)
        q12, q50, q_pro, q8_lat = _stream_predict_onnx_on_trials(q8_runner, suite.test_trials)

        fp32_eval = _score_decoding_metrics(
            suite.test_trials,
            fp12,
            fp50,
            fp_pro,
            vocab_prons=vocab_prons,
            ins_bonus=ins_bonus,
            blank_bias=fp32_blank_bias_val,
        )
        q8_eval = _score_decoding_metrics(
            suite.test_trials,
            q12,
            q50,
            q_pro,
            vocab_prons=vocab_prons,
            ins_bonus=ins_bonus,
            blank_bias=q8_blank_bias_val,
        )
        q8_eval_fp32_bias = _score_decoding_metrics(
            suite.test_trials,
            q12,
            q50,
            q_pro,
            vocab_prons=vocab_prons,
            ins_bonus=ins_bonus,
            blank_bias=fp32_blank_bias_val,
            compute_bootstrap=False,
        )

        logit_diffs = [
            float(np.sqrt(np.mean(np.square(a - b))))
            for a, b in zip(fp50, q50, strict=True)
            if a.size > 0
        ]
        fp_per = float(fp32_eval["raw_per"]) if fp32_eval["raw_per"] is not None else 0.0
        q_per = float(q8_eval["raw_per"]) if q8_eval["raw_per"] is not None else 0.0
        fp_cal_per = (
            float(fp32_eval["blank_calibrated_per"])
            if fp32_eval["blank_calibrated_per"] is not None
            else fp_per
        )
        q_cal_per = (
            float(q8_eval["blank_calibrated_per"])
            if q8_eval["blank_calibrated_per"] is not None
            else q_per
        )
        q_cal_fp32bias_per = (
            float(q8_eval_fp32_bias["blank_calibrated_per"])
            if q8_eval_fp32_bias["blank_calibrated_per"] is not None
            else q_per
        )
        fp_wer = (
            float(fp32_eval["decoded_text_wer"])
            if fp32_eval["decoded_text_wer"] is not None
            else 0.0
        )
        q_wer = (
            float(q8_eval["decoded_text_wer"]) if q8_eval["decoded_text_wer"] is not None else 0.0
        )

        per_abs_pp = round(abs(q_per - fp_per) * 100.0, 4)
        cal_per_abs_pp = round(abs(q_cal_per - fp_cal_per) * 100.0, 4)
        cal_per_transfer_abs_pp = round(abs(q_cal_fp32bias_per - fp_cal_per) * 100.0, 4)
        wer_abs_pp = round(abs(q_wer - fp_wer) * 100.0, 4)
        total_ref_phns = sum(
            len([int(x) for x in tr.phoneme_ids_ctc if 0 < int(x) < B2T_SIL_ID])
            for tr in suite.test_trials
        )
        min_phn_step_pp = round(100.0 / float(max(1, total_ref_phns)), 4)

        audit_item: dict[str, Any] = {
            "canonical_key": canonical_key,
            "suite_name": suite.suite_name,
            "winning_rung": str(win_pt.get("winning_rung", "unknown")),
            "bipolar_topology": suite.bipolar_topology,
            "coordinate_space": suite.coordinate_space,
            "num_test_trials": len(suite.test_trials),
            "total_test_ref_phonemes": total_ref_phns,
            "single_phoneme_quantum_pp": min_phn_step_pp,
            "artifacts": {
                "fp32_onnx": _rel_path_str(fp32_p, paths),
                "q8_int8_onnx": _rel_path_str(q8_p, paths),
                **q_sizes,
            },
            "causality_zero_leak_gate": {
                "fp32_max_future_leak_abs": fp32_leak,
                "q8_max_future_leak_abs": q8_leak,
                "assert_zero_future_leak_passed": bool(fp32_leak == 0.0 and q8_leak == 0.0),
            },
            "single_core_cpu_step_latency_ms": {
                "fp32_p50_ms": round(float(np.median(fp_lat)), 3) if fp_lat else 0.0,
                "fp32_p95_ms": round(float(np.percentile(fp_lat, 95)), 3) if fp_lat else 0.0,
                "q8_p50_ms": round(float(np.median(q8_lat)), 3) if q8_lat else 0.0,
                "q8_p95_ms": round(float(np.percentile(q8_lat, 95)), 3) if q8_lat else 0.0,
            },
            "val_calibrated_blank_bias": {
                "fp32_blank_bias_val": fp32_blank_bias_val,
                "q8_blank_bias_val": q8_blank_bias_val,
            },
            "fp32_test_metrics": fp32_eval,
            "q8_int8_test_metrics": q8_eval,
            "q8_int8_with_fp32_val_blank_bias_per": round(q_cal_fp32bias_per, 4),
            "parity_deltas": {
                "logit_50hz_rms_diff": round(float(np.mean(logit_diffs)), 5)
                if logit_diffs
                else 0.0,
                "per_signed_delta_pp": round((q_per - fp_per) * 100.0, 4),
                "per_abs_delta_pp": per_abs_pp,
                "blank_calibrated_per_signed_delta_pp": round((q_cal_per - fp_cal_per) * 100.0, 4),
                "blank_calibrated_per_abs_delta_pp": cal_per_abs_pp,
                "blank_calibrated_per_fp32bias_transfer_abs_delta_pp": cal_per_transfer_abs_pp,
                "wer_signed_delta_pp": round((q_wer - fp_wer) * 100.0, 4),
                "wer_abs_delta_pp": wer_abs_pp,
                "threshold_pp": 0.50,
                "assert_per_delta_le_0_50pp": bool(per_abs_pp <= 0.50),
                "assert_blank_calibrated_per_delta_le_0_50pp": bool(cal_per_abs_pp <= 0.50),
                "assert_wer_delta_le_0_50pp": bool(wer_abs_pp <= 0.50),
            },
        }
        suites_q8_audit[canonical_key] = audit_item
        _save_json_ckpt(
            out_root, exp_id, {"audit": audit_item}, smoke=smoke, config_signature=m3_sig
        )
        print(
            f"[M3 Q8 {canonical_key}] FP32={q_sizes['fp32_mb']:.2f}MB -> "
            f"Q8={q_sizes['q8_mb']:.2f}MB ({q_sizes['compression_ratio']:.2f}x) | "
            f"P50={audit_item['single_core_cpu_step_latency_ms']['q8_p50_ms']:.3f}ms | "
            f"|ΔRawPER|={per_abs_pp:.3f}pp, |ΔCalPER|={cal_per_abs_pp:.3f}pp, "
            f"|ΔWER|={wer_abs_pp:.3f}pp",
            flush=True,
        )

    all_per_deltas = [
        float(v["parity_deltas"]["per_abs_delta_pp"]) for v in suites_q8_audit.values()
    ]
    all_cal_per_deltas = [
        float(v["parity_deltas"]["blank_calibrated_per_abs_delta_pp"])
        for v in suites_q8_audit.values()
    ]
    all_wer_deltas = [
        float(v["parity_deltas"]["wer_abs_delta_pp"]) for v in suites_q8_audit.values()
    ]
    m3_report: dict[str, Any] = {
        "stage": "M3_fp32_to_int8_q8_numerical_and_perceptual_parity_audit",
        "protocol_version": V511_PROTOCOL_VERSION,
        "smoke": smoke,
        "ort_intra_op_threads": 1,
        "parity_threshold_pp": 0.50,
        "summary": {
            "all_zero_future_leak_passed": all(
                bool(v["causality_zero_leak_gate"]["assert_zero_future_leak_passed"])
                for v in suites_q8_audit.values()
            ),
            "mean_per_abs_delta_pp": round(float(np.mean(all_per_deltas)), 4),
            "max_per_abs_delta_pp": round(float(np.max(all_per_deltas)), 4),
            "mean_blank_calibrated_per_abs_delta_pp": round(float(np.mean(all_cal_per_deltas)), 4),
            "max_blank_calibrated_per_abs_delta_pp": round(float(np.max(all_cal_per_deltas)), 4),
            "mean_wer_abs_delta_pp": round(float(np.mean(all_wer_deltas)), 4),
            "max_wer_abs_delta_pp": round(float(np.max(all_wer_deltas)), 4),
            "all_suites_per_le_0_50pp": all(d <= 0.50 for d in all_per_deltas),
            "all_suites_blank_calibrated_per_le_0_50pp": all(d <= 0.50 for d in all_cal_per_deltas),
            "all_suites_wer_le_0_50pp": all(d <= 0.50 for d in all_wer_deltas),
        },
        "suites": suites_q8_audit,
    }
    (out_root / "m3_q8_parity_report.json").write_text(
        json.dumps(m3_report, indent=2) + "\n", encoding="utf-8"
    )
    _write_v51_master_audit_report(out_root, smoke=smoke)
    return m3_report


def _write_v51_master_audit_report(out_root: Path, *, smoke: bool) -> dict[str, Any]:
    """Assemble unified `v51_master_audit_report.json` across all completed stages."""
    master: dict[str, Any] = {
        "version": (
            "NeuroFlow-Voice v5.1.1 x Meta Universal Brain Clinical iEEG Audit (Plan B Hardened)"
        ),
        "protocol_version": V511_PROTOCOL_VERSION,
        "acoustic_prior_locked": (
            "TYTYZhu/NeuroFlow-Voice-v5 (LibriTTS-R 100h, 160-spk 2-Step MeanFlow, 100% Frozen)"
        ),
        "smoke": smoke,
        "zero_leakage_invariants": {
            "ecog_2d_bipolar_topology": "zero_row_wrap_2d_adjacent_physical_bipolar_4_8_12mm",
            "spatial_pitch_reextraction": "500hz_monopolar_reextracted_per_pitch_train_only_scaler",
            "coordinate_space_honesty": "native_documented_frame_per_cohort_no_fake_mni",
            "teacher_targets_split": "train_only_verified_disjoint_from_val_test",
            "mel_viterbi_alignment_split": "train_only_verified_bitwise_untouched_val_test",
            "mel_flux_aux_head_scope": "train_forward_batch_only_excluded_from_step_and_onnx",
            "hyperparameter_and_rung_selection": (
                "multiseed_val_split_deoracled_blind_cv_zero_test_peeking"
            ),
            "unseen_brain_calibration": "zero_shot_0_target_trials_few_shot_0_target_val_touched",
            "statistical_rigor": "5_seeds_plus_10000_bootstrap_ci95_and_paired_permutation_pvalues",
        },
        "stages": {},
    }
    for stage_key, fname in (
        ("m1_controlled_cumulative_ablation", "m1_ablation_report.json"),
        ("m2a_15brain_multicohort_pretraining", "m2_multicohort_report.json"),
        ("m2b_spatial_electrode_pitch_scaling_law", "m2_spatial_scaling_report.json"),
        ("m3_fp32_to_int8_q8_parity_audit", "m3_q8_parity_report.json"),
    ):
        fp = out_root / fname
        if fp.exists():
            blob = json.loads(fp.read_text(encoding="utf-8"))
            if bool(blob.get("smoke", not smoke)) == smoke:
                master["stages"][stage_key] = blob

    (out_root / "v51_master_audit_report.json").write_text(
        json.dumps(master, indent=2) + "\n", encoding="utf-8"
    )
    return master


def run_v51_sprint_pipeline(
    paths: StoragePaths,
    *,
    ubm_python: Path,
    worker_script: Path,
    stage: str = "all",
    smoke: bool = False,
    resume: bool = True,
    schedule: V51SprintSchedule | None = None,
) -> dict[str, Any]:
    """Top-level `v5.1` orchestrator (`--stage {all,m1,m2_multicohort,m2_spatial,m3_q8}`)."""
    sched = schedule or (V51SprintSchedule.for_smoke() if smoke else V51SprintSchedule())
    out_root, _, _, _ = _sprint_dirs(paths, smoke=smoke)
    t0 = time.perf_counter()

    if stage in ("all", "m1"):
        run_stage_m1_ablation(
            paths,
            ubm_python=ubm_python,
            worker_script=worker_script,
            schedule=sched,
            smoke=smoke,
            resume=resume,
        )
    if stage in ("all", "m2_multicohort"):
        run_stage_m2_multicohort(
            paths,
            ubm_python=ubm_python,
            worker_script=worker_script,
            schedule=sched,
            smoke=smoke,
            resume=resume,
        )
    if stage in ("all", "m2_spatial"):
        run_stage_m2_spatial_law(
            paths,
            ubm_python=ubm_python,
            worker_script=worker_script,
            schedule=sched,
            smoke=smoke,
            resume=resume,
        )
    if stage in ("all", "m3_q8"):
        run_stage_m3_q8_audit(
            paths,
            ubm_python=ubm_python,
            worker_script=worker_script,
            schedule=sched,
            smoke=smoke,
            resume=resume,
        )

    master = _write_v51_master_audit_report(out_root, smoke=smoke)
    master["wall_elapsed_sec"] = round(time.perf_counter() - t0, 2)
    (out_root / "v51_master_audit_report.json").write_text(
        json.dumps(master, indent=2) + "\n", encoding="utf-8"
    )
    return master
