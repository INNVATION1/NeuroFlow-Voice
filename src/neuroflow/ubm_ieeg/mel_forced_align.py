"""Train-Only Acoustic Mel Monotonic Viterbi Alignment & Dynamic `INT8 Q8` Student Quantization.

Provides:
  1. `align_trial_mel_phonemes_viterbi`: Runs a frozen `MelPhonemeIntelligibilityHead` over a
     single trial's `50 Hz` (`20 ms`) `100-bin` normalized `Vocos` Mel spectrogram and performs
     exact monotonic HMM-Viterbi forced alignment over the known `phn_ctc` sequence (with optional
     leading/trailing `B2T_SIL_ID` outside speech) to recover crisp `20 ms` consonant/vowel frames.
  2. `refine_train_suite_with_mel_viterbi`: Refines **ONLY `suite.train_trials`** possessing real
     synchronized speech `mel_norm_50hz_f16`, leaving `val_trials`, `test_trials`,
     `drift_calib_trials`, and `drift_eval_trials` 100% untouched (zero evaluation leakage).
  3. `quantize_student_onnx_int8`: Dynamically quantizes an exported FP32 causal student ONNX
     graph to `INT8` (`QuantType.QInt8`, WASM & x86_64/ARM64 CPU safe) and verifies stateful
     `20 ms` single-frame execution via `StatefulONNXCausalIEEGStudent(q8_onnx_path)`.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn

from neuroflow.sappi import B2T_SIL_ID
from neuroflow.ubm_ieeg.causal_distill_student import StatefulONNXCausalIEEGStudent
from neuroflow.ubm_ieeg.datasets_ieeg import IEEGDatasetSuite, IEEGSpeechTrial

Float32Array = npt.NDArray[np.float32]
Int64Array = npt.NDArray[np.int64]


def _onnx_total_bytes(onnx_path: Path) -> int:
    total = int(onnx_path.stat().st_size)
    ext_data = onnx_path.with_name(onnx_path.name + ".data")
    if ext_data.exists():
        total += int(ext_data.stat().st_size)
    return total


def align_trial_mel_phonemes_viterbi(
    mel_t_100: Float32Array,
    phn_ctc: Int64Array,
    prosody_t_3: Float32Array,
    frozen_mel_phn_head: nn.Module,
    device: str | torch.device = "cpu",
) -> Int64Array:
    """Monotonic `20 ms` (`50 Hz`) acoustic Mel Viterbi alignment over known `phn_ctc`."""
    mel_arr = np.asarray(mel_t_100, dtype=np.float32)
    t_50 = int(mel_arr.shape[0])
    aligned = np.full((t_50,), B2T_SIL_ID, dtype=np.int64)
    targets = [
        int(p)
        for p in np.asarray(phn_ctc, dtype=np.int64).reshape(-1)
        if 0 < int(p) < B2T_SIL_ID
    ]
    if t_50 <= 0 or not targets:
        return aligned

    k_phn = len(targets)
    pro_arr = np.asarray(prosody_t_3, dtype=np.float32)
    if pro_arr.ndim == 2 and pro_arr.shape[0] >= t_50 and pro_arr.shape[1] >= 3:
        vad = pro_arr[:t_50, 2]
    else:
        vad = np.ones((t_50,), dtype=np.float32)

    active_idx = np.flatnonzero(vad >= 0.5)
    min_active_span = max(k_phn, 4)
    if (
        active_idx.size > 0
        and (int(active_idx[-1]) + 1 - int(active_idx[0])) >= min_active_span
    ):
        s0 = max(0, int(active_idx[0]))
        s1 = min(t_50, int(active_idx[-1]) + 1)
    else:
        s0 = 0
        s1 = t_50

    n_span = s1 - s0
    if n_span < k_phn:
        for f_i in range(n_span):
            p_i = min(k_phn - 1, (f_i * k_phn) // max(1, n_span))
            aligned[s0 + f_i] = targets[p_i]
        return aligned

    dev = torch.device(device)
    head_dev = frozen_mel_phn_head.to(dev).eval()
    with torch.no_grad():
        mel_btd = torch.as_tensor(mel_arr, dtype=torch.float32, device=dev).unsqueeze(0)
        head_out = head_dev(mel_btd)
        logits_tp = (head_out[0] if isinstance(head_out, tuple) else head_out)[0].float()
        log_probs_tp = F.log_softmax(logits_tp, dim=-1).cpu().numpy().astype(np.float64)

    lp_span = log_probs_tp[s0:s1]
    vad_span = vad[s0:s1]
    n_cls = int(lp_span.shape[1])
    sil_cls = min(B2T_SIL_ID, n_cls - 1)

    # Monotonic states: [SIL_lead (optional), p_0, ..., p_{K-1}, SIL_trail (optional)]
    n_states = k_phn + 2
    state_tokens = np.asarray([B2T_SIL_ID, *targets, B2T_SIL_ID], dtype=np.int64)
    emit_ts = np.zeros((n_span, n_states), dtype=np.float64)
    sil_emit = lp_span[:, sil_cls] - np.where(vad_span >= 0.5, 0.15, 0.0)
    emit_ts[:, 0] = sil_emit
    emit_ts[:, n_states - 1] = sil_emit
    for idx_p, pid in enumerate(targets, start=1):
        emit_ts[:, idx_p] = lp_span[:, min(pid, n_cls - 1)]

    neg_inf = -1.0e18
    dp = np.full((n_span, n_states), neg_inf, dtype=np.float64)
    bp = np.zeros((n_span, n_states), dtype=np.int32)
    s_indices = np.arange(n_states, dtype=np.int32)

    # Frame 0 of span may start in optional leading SIL (0) or directly in p_0 (1)
    dp[0, 0] = emit_ts[0, 0]
    dp[0, 1] = emit_ts[0, 1]
    bp[0, 1] = 1

    for t in range(1, n_span):
        prev_stay = dp[t - 1]
        prev_step = np.full((n_states,), neg_inf, dtype=np.float64)
        prev_step[1:] = dp[t - 1, :-1]

        take_step = prev_step > prev_stay
        best_prev = np.where(take_step, prev_step, prev_stay)
        best_src = np.where(take_step, s_indices - 1, s_indices)
        valid = best_prev > neg_inf * 0.5
        dp[t] = np.where(valid, best_prev + emit_ts[t], neg_inf)
        bp[t] = np.where(valid, best_src, 0)

    end_state = (
        k_phn + 1
        if dp[n_span - 1, k_phn + 1] > dp[n_span - 1, k_phn]
        else k_phn
    )
    cur_s = end_state
    for t in range(n_span - 1, -1, -1):
        aligned[s0 + t] = state_tokens[cur_s]
        cur_s = int(bp[t, cur_s])

    return aligned


def refine_train_suite_with_mel_viterbi(
    suite: IEEGDatasetSuite,
    frozen_mel_phn_head: nn.Module,
    device: str | torch.device = "cpu",
) -> IEEGDatasetSuite:
    """Refine ONLY `suite.train_trials` with real `mel_norm_50hz_f16` (0% val/test touched)."""
    dev = torch.device(device)
    head_dev = frozen_mel_phn_head.to(dev).eval()
    for p in head_dev.parameters():
        if p.requires_grad:
            p.requires_grad_(False)

    refined_train: list[IEEGSpeechTrial] = []
    for tr in suite.train_trials:
        if tr.mel_norm_50hz_f16 is not None and int(len(tr.phoneme_ids_ctc)) > 0:
            aligned_phn = align_trial_mel_phonemes_viterbi(
                mel_t_100=np.asarray(tr.mel_norm_50hz_f16, dtype=np.float32),
                phn_ctc=tr.phoneme_ids_ctc,
                prosody_t_3=tr.prosody_50hz,
                frozen_mel_phn_head=head_dev,
                device=dev,
            )
            refined_train.append(replace(tr, frame_phn_50hz=aligned_phn))
        else:
            refined_train.append(tr)

    return replace(suite, train_trials=tuple(refined_train))


def quantize_student_onnx_int8(
    fp32_onnx_path: Path,
    q8_onnx_path: Path,
) -> dict[str, float]:
    """Quantize causal student ONNX to WASM-safe dynamic `INT8 Q8` and verify step execution."""
    if not fp32_onnx_path.exists():
        raise FileNotFoundError(f"FP32 student ONNX not found: {fp32_onnx_path}")
    q8_onnx_path.parent.mkdir(parents=True, exist_ok=True)

    # Quantize MatMul/Gemm linear weights to signed QInt8 while keeping 1D conv stem in FP32
    # so `onnxruntime` CPU (ARM64 & x86_64) and `onnxruntime-web` WASM avoid `ConvInteger` gaps.
    quantize_dynamic(
        model_input=str(fp32_onnx_path),
        model_output=str(q8_onnx_path),
        op_types_to_quantize=["MatMul", "Gemm"],
        weight_type=QuantType.QInt8,
    )

    q8_runner = StatefulONNXCausalIEEGStudent(q8_onnx_path)
    zero_frame = np.zeros((q8_runner.n_channels,), dtype=np.float32)
    emitted_patch = False
    for _ in range(q8_runner.patch_stride):
        phn_50, pro_50, cond_50, phn_12 = q8_runner.step_20ms(zero_frame)
        if not (
            np.all(np.isfinite(phn_50))
            and np.all(np.isfinite(pro_50))
            and np.all(np.isfinite(cond_50))
        ):
            raise RuntimeError("Quantized Q8 ONNX student produced non-finite 50 Hz outputs.")
        if phn_12 is not None:
            if not np.all(np.isfinite(phn_12)):
                raise RuntimeError("Quantized Q8 ONNX student produced non-finite 12.5 Hz outputs.")
            emitted_patch = True
    if not emitted_patch:
        raise RuntimeError("Quantized Q8 ONNX student failed to emit 12.5 Hz patch at stride.")

    fp32_mb = float(_onnx_total_bytes(fp32_onnx_path)) / (1024.0 * 1024.0)
    q8_mb = float(_onnx_total_bytes(q8_onnx_path)) / (1024.0 * 1024.0)
    compression_ratio = fp32_mb / max(q8_mb, 1.0e-9)
    return {
        "fp32_mb": fp32_mb,
        "q8_mb": q8_mb,
        "compression_ratio": compression_ratio,
    }
