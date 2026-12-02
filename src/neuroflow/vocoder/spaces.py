"""Space A (Vocos 24 kHz 100-bin Log-Mel) and Space B (Kyutai Mimi 24 kHz 12.5 Hz Causal Latent).

Provides:
  1. Exact frame-locked feature extraction from 24 kHz audio (`50 Hz` Space A, `12.5 Hz` Space B).
  2. Zero-leakage train-split standardization (Space A) & SVD whitening subspace (Space B).
  3. Strictly causal batch & frame-streaming synthesis (`< 40 ms` Space A, `80 ms` Space B).
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import onnxruntime as ort
import torch
import torch.nn.functional as F
from torch import nn
from transformers import MimiModel
from vocos import Vocos

from neuroflow.config import StoragePaths
from neuroflow.dsp.causal_dsp import TrainSplitScaler

Float32Array = npt.NDArray[np.float32]

SAMPLE_RATE_HZ: int = 24000
NEURAL_FPS_HZ: int = 50
SAMPLES_PER_50HZ_FRAME: int = SAMPLE_RATE_HZ // NEURAL_FPS_HZ  # 480 samples (20 ms)
VOCOS_HOP_SAMPLES: int = 256  # 93.75 Hz (10.67 ms)
VOCOS_N_MELS: int = 100
MIMI_FPS_HZ: float = 12.5
MIMI_NEURAL_STRIDE: int = 4  # 4 * 20 ms = 80 ms = 1 Mimi frame
SAMPLES_PER_MIMI_FRAME: int = 1920  # 80 ms @ 24 kHz
MIMI_RAW_DIM: int = 512


class AcousticSpaceType(str, Enum):
    """Supported acoustic target manifolds for Frame-Causal Flow Matching."""

    SPACE_A_VOCOS_MEL = "space_a_vocos_mel"
    SPACE_B_MIMI_LATENT = "space_b_mimi_latent"


def causal_upsample_50hz_to_vocos(mel_btc: torch.Tensor) -> torch.Tensor:
    """Strictly causal 15:8 linear upsampling from `50 Hz` `(B, T, C)` to Vocos `93.75 Hz`.

    Each Vocos hop `m` at sample offset `256 * m` inside `[480 * t, 480 * (t + 1))` interpolates
    exclusively between `(mel_{t-1}, mel_t)` with `mel_{-1} := mel_0`. Zero future frames `> t`
    are ever accessed.
    """
    if mel_btc.ndim != 3:
        raise ValueError(f"Expected 3D (B, T, C), got {mel_btc.shape}.")
    bsz, t_50, n_ch = mel_btc.shape
    if t_50 == 0:
        return torch.zeros((bsz, n_ch, 0), dtype=mel_btc.dtype, device=mel_btc.device)

    total_samples = t_50 * SAMPLES_PER_50HZ_FRAME
    n_vocos = total_samples // VOCOS_HOP_SAMPLES
    m_idx = torch.arange(n_vocos, device=mel_btc.device, dtype=torch.float32)
    sample_pos = m_idx * float(VOCOS_HOP_SAMPLES)

    t_curr = torch.clamp((sample_pos // float(SAMPLES_PER_50HZ_FRAME)).long(), 0, t_50 - 1)
    t_prev = torch.clamp(t_curr - 1, min=0)
    alpha = (sample_pos - t_curr.float() * float(SAMPLES_PER_50HZ_FRAME)) / float(
        SAMPLES_PER_50HZ_FRAME
    )
    alpha = alpha.view(1, n_vocos, 1).to(dtype=mel_btc.dtype)

    y_prev = mel_btc[:, t_prev, :]
    y_curr = mel_btc[:, t_curr, :]
    upsampled_blc: torch.Tensor = (1.0 - alpha) * y_prev + alpha * y_curr
    return upsampled_blc.transpose(1, 2).contiguous()


class VocosMelSpace:
    """Space A: `24 kHz` 100-bin Log-Mel manifold (`50 Hz` neural-locked) backed by Vocos."""

    def __init__(
        self,
        paths: StoragePaths | None = None,
        device: str | torch.device = "cpu",
        scaler: TrainSplitScaler | None = None,
    ) -> None:
        resolved = (paths or StoragePaths.resolve()).ensure_dirs()
        vocos_dir = resolved.models_dir / "vocos_mel_24khz"
        cfg_path = vocos_dir / "config.yaml"
        bin_path = vocos_dir / "pytorch_model.bin"
        if cfg_path.exists() and bin_path.exists():
            model = Vocos.from_hparams(str(cfg_path))
            state = torch.load(bin_path, map_location="cpu", weights_only=False)
            model.load_state_dict(state)
        else:
            model = Vocos.from_pretrained("charactr/vocos-mel-24khz")

        self.device = torch.device(device)
        self.vocos = model.eval().to(self.device)
        for p in self.vocos.parameters():
            p.requires_grad_(False)
        self.scaler = scaler

    @property
    def dim(self) -> int:
        return VOCOS_N_MELS

    @torch.inference_mode()
    def encode_waveform_50hz(
        self,
        wav_24k: Float32Array | torch.Tensor,
        target_50hz_frames: int | None = None,
        normalize: bool = False,
    ) -> Float32Array:
        """Extract `50 Hz` `(T_50, 100)` Vocos Log-Mel aligned to `20 ms` (`480`-sample) bins."""
        w = torch.as_tensor(wav_24k, dtype=torch.float32, device=self.device).reshape(1, -1)
        if target_50hz_frames is None:
            target_50hz_frames = max(1, w.shape[-1] // SAMPLES_PER_50HZ_FRAME)
        needed_samples = target_50hz_frames * SAMPLES_PER_50HZ_FRAME
        if w.shape[-1] < needed_samples:
            w = F.pad(w, (0, needed_samples - w.shape[-1]))
        elif w.shape[-1] > needed_samples:
            w = w[:, :needed_samples]

        # Extract native Vocos 93.75 Hz features (1, 100, L_v) and pool onto 50 Hz grid
        feats_bcl = self.vocos.feature_extractor(w)
        feats_50_bcl = F.interpolate(
            feats_bcl, size=target_50hz_frames, mode="linear", align_corners=False
        )
        out_tc: Float32Array = feats_50_bcl[0].transpose(0, 1).cpu().numpy().astype(np.float32)
        if normalize and self.scaler is not None:
            out_tc = self.scaler.transform(out_tc)
        return out_tc

    def denormalize(self, mel_tc: Float32Array) -> Float32Array:
        if self.scaler is None:
            return np.asarray(mel_tc, dtype=np.float32)
        return (np.asarray(mel_tc, dtype=np.float32) * self.scaler.std + self.scaler.mean).astype(
            np.float32
        )

    @torch.inference_mode()
    def decode_50hz_batch(
        self,
        mel_tc: Float32Array,
        is_normalized: bool = False,
    ) -> Float32Array:
        """Decode `(T_50, 100)` Mel sequence via strictly causal 15:8 upsampling + Vocos."""
        raw_tc = self.denormalize(mel_tc) if is_normalized else np.asarray(mel_tc, dtype=np.float32)
        if raw_tc.shape[0] == 0:
            return np.zeros((0,), dtype=np.float32)
        mel_t = torch.as_tensor(raw_tc, dtype=torch.float32, device=self.device).unsqueeze(0)
        mel_vocos_bcl = causal_upsample_50hz_to_vocos(mel_t)
        wav = self.vocos.decode(mel_vocos_bcl)[0]
        res: Float32Array = torch.clamp(wav, -0.99, 0.99).cpu().numpy().astype(np.float32)
        return res


class _VocosSpectralExportWrapper(nn.Module):
    """Exports `VocosBackbone + Linear` to ONNX to bypass PyTorch depthwise-conv overhead."""

    def __init__(self, vocos_model: Vocos) -> None:
        super().__init__()
        self.backbone = vocos_model.backbone
        self.out_proj = vocos_model.head.out

    def forward(self, mel_bcl: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.out_proj(self.backbone(mel_bcl))
        return out


def _fast_center_istft_1024_256(
    stft_raw_l1026: Float32Array,
    hann_win: Float32Array,
) -> Float32Array:
    """Exact vectorized NumPy replacement for `Vocos` `ISTFT(n_fft=1024, hop=256, center=True)`."""
    n_fft = 1024
    hop = VOCOS_HOP_SAMPLES
    n_frames = stft_raw_l1026.shape[0]
    half = n_fft // 2 + 1  # 513
    mag = np.minimum(np.exp(stft_raw_l1026[:, :half]), 100.0)
    phase = stft_raw_l1026[:, half:]
    spec_fl = (mag * (np.cos(phase) + 1j * np.sin(phase))).T  # (513, L)

    frames_tl = np.fft.irfft(spec_fl, n=n_fft, axis=0).astype(np.float32) * hann_win[:, None]
    full_len = (n_frames - 1) * hop + n_fft
    ola = np.zeros((full_len,), dtype=np.float32)
    env = np.zeros((full_len,), dtype=np.float32)
    win_sq = hann_win * hann_win
    for m in range(n_frames):
        s = m * hop
        ola[s : s + n_fft] += frames_tl[:, m]
        env[s : s + n_fft] += win_sq

    trimmed_ola = ola[n_fft // 2 : full_len - n_fft // 2]
    trimmed_env = np.maximum(env[n_fft // 2 : full_len - n_fft // 2], 1e-8)
    res: Float32Array = (trimmed_ola / trimmed_env).astype(np.float32, copy=False)
    return res


class StreamingVocosSynthesizer:
    """Stateful `< 38 ms` ONNX-accelerated streaming Vocos synthesizer with Overlap-Add."""

    def __init__(
        self,
        space: VocosMelSpace,
        history_vocos_frames: int = 12,
        ort_threads: int = 2,
    ) -> None:
        self.space = space
        self.history_vocos_frames = max(6, history_vocos_frames)
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, VOCOS_HOP_SAMPLES, dtype=np.float32))
        self._fade_in = ramp
        self._fade_out = 1.0 - ramp
        self._hann_win: Float32Array = torch.hann_window(1024).numpy().astype(np.float32)
        self._ort_sess = self._build_or_load_ort_session(ort_threads=ort_threads)
        self.reset()

    def _build_or_load_ort_session(self, ort_threads: int) -> ort.InferenceSession:
        resolved = StoragePaths.resolve()
        onnx_cache = resolved.models_dir / "vocos_mel_24khz" / "vocos_backbone_head.onnx"
        if not onnx_cache.exists():
            onnx_cache.parent.mkdir(parents=True, exist_ok=True)
            wrapper = _VocosSpectralExportWrapper(self.space.vocos).cpu().eval()
            dummy = torch.zeros(1, VOCOS_N_MELS, 14, dtype=torch.float32)
            export_kwargs: dict[str, object] = {
                "input_names": ["mel"],
                "output_names": ["stft_raw"],
                "dynamic_axes": {"mel": {2: "L"}, "stft_raw": {1: "L"}},
                "opset_version": 17,
            }
            if "dynamo" in inspect.signature(torch.onnx.export).parameters:
                export_kwargs["dynamo"] = False
            torch.onnx.export(wrapper, (dummy,), str(onnx_cache), **export_kwargs)  # type: ignore[arg-type]
            self.space.vocos.to(self.space.device)

        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, ort_threads)
        so.inter_op_num_threads = 1
        return ort.InferenceSession(
            str(onnx_cache),
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )

    def reset(self) -> None:
        self._frame_50_idx = 0
        self._vocos_emitted = 0
        self._prev_mel_50: Float32Array | None = None
        self._mel_ctx_list: list[Float32Array] = []
        self._overlap_tail: Float32Array | None = None

    def step_50hz(
        self,
        mel_frame_100d: Float32Array,
        is_normalized: bool = False,
    ) -> Float32Array:
        """Ingest one `20 ms` (`50 Hz`) Mel vector `(100,)` and emit fresh `24 kHz` PCM samples."""
        curr = np.asarray(mel_frame_100d, dtype=np.float32).reshape(1, VOCOS_N_MELS)
        if is_normalized:
            curr = self.space.denormalize(curr)
        curr_1d = curr[0]
        prev_1d = curr_1d if self._prev_mel_50 is None else self._prev_mel_50

        t = self._frame_50_idx
        end_samples = (t + 1) * SAMPLES_PER_50HZ_FRAME
        target_total_vocos = end_samples // VOCOS_HOP_SAMPLES
        new_v_frames: list[Float32Array] = []
        while self._vocos_emitted < target_total_vocos:
            sample_pos = self._vocos_emitted * VOCOS_HOP_SAMPLES
            alpha = float(sample_pos - t * SAMPLES_PER_50HZ_FRAME) / float(SAMPLES_PER_50HZ_FRAME)
            alpha = min(max(alpha, 0.0), 1.0)
            interp = ((1.0 - alpha) * prev_1d + alpha * curr_1d).astype(np.float32)
            new_v_frames.append(interp)
            self._vocos_emitted += 1

        self._prev_mel_50 = curr_1d
        self._frame_50_idx += 1

        k = len(new_v_frames)
        if k == 0:
            return np.zeros((0,), dtype=np.float32)

        if not self._mel_ctx_list:
            self._mel_ctx_list.extend([new_v_frames[0]] * self.history_vocos_frames)
        self._mel_ctx_list.extend(new_v_frames)
        max_keep = self.history_vocos_frames + k
        if len(self._mel_ctx_list) > max_keep:
            self._mel_ctx_list = self._mel_ctx_list[-max_keep:]

        mel_win = np.stack(self._mel_ctx_list, axis=1)[np.newaxis, :, :].astype(np.float32)
        stft_raw = self._ort_sess.run(None, {"mel": mel_win})[0][0]  # (L_win, 1026)
        wav_win = np.clip(_fast_center_istft_1024_256(stft_raw, self._hann_win), -0.99, 0.99)

        # Vocos generates L_win * 256 samples. Hold back 1 hop (256 samples) for smooth overlap-add.
        if self._overlap_tail is None:
            if k == 1:
                self._overlap_tail = wav_win[-VOCOS_HOP_SAMPLES:].copy()
                return np.zeros((0,), dtype=np.float32)
            emit: Float32Array = wav_win[-k * VOCOS_HOP_SAMPLES : -VOCOS_HOP_SAMPLES].copy()
            self._overlap_tail = wav_win[-VOCOS_HOP_SAMPLES:].copy()
            return emit

        need = (k + 1) * VOCOS_HOP_SAMPLES
        tail_seg = wav_win[-need:]
        xfade: Float32Array = (
            self._fade_out * self._overlap_tail + self._fade_in * tail_seg[:VOCOS_HOP_SAMPLES]
        ).astype(np.float32, copy=False)
        middle = tail_seg[VOCOS_HOP_SAMPLES:-VOCOS_HOP_SAMPLES]
        self._overlap_tail = tail_seg[-VOCOS_HOP_SAMPLES:].copy()
        if middle.size > 0:
            return np.concatenate([xfade, middle], axis=0).astype(np.float32, copy=False)
        return xfade

    def flush(self) -> Float32Array:
        if self._overlap_tail is None:
            return np.zeros((0,), dtype=np.float32)
        tail = self._overlap_tail
        self._overlap_tail = None
        return tail


@dataclass(frozen=True, slots=True)
class OrthogonalSubspaceCodecScaler:
    """Zero-leakage whitened PCA/SVD projector `(512 <-> D_proj)` fitted strictly on train split.

    Maps correlated `512`-dim Mimi RVQ continuous embeddings onto an isotropic $\\mathcal{N}(0, I)$
    principal subspace ideal for Optimal Transport Conditional Flow Matching.
    """

    mean_512: Float32Array
    basis_dk: Float32Array  # shape (512, D_proj), orthonormal columns
    comp_std: Float32Array  # shape (D_proj,)
    explained_variance_ratio: float
    clip: float = 6.0

    @property
    def proj_dim(self) -> int:
        return int(self.basis_dk.shape[1])

    @classmethod
    def fit(
        cls,
        train_zq_t512: Float32Array,
        proj_dim: int = 96,
        clip: float = 6.0,
    ) -> OrthogonalSubspaceCodecScaler:
        arr = np.asarray(train_zq_t512, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != MIMI_RAW_DIM:
            raise ValueError(f"Expected (N_frames, 512), got {arr.shape}.")
        mu = np.mean(arr, axis=0)
        centered = arr - mu
        # Thin SVD on centered train frames (fast for N <= 50k, D = 512)
        cov = (centered.T @ centered) / max(1, arr.shape[0] - 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]

        k = min(proj_dim, MIMI_RAW_DIM)
        basis = eigvecs[:, :k]
        stds = np.sqrt(np.maximum(eigvals[:k], 1e-6))
        total_var = float(np.sum(eigvals))
        evr = float(np.sum(eigvals[:k]) / total_var) if total_var > 0.0 else 1.0
        return cls(
            mean_512=mu.astype(np.float32),
            basis_dk=basis.astype(np.float32),
            comp_std=stds.astype(np.float32),
            explained_variance_ratio=evr,
            clip=clip,
        )

    def encode(self, zq_t512: Float32Array) -> Float32Array:
        """Project `(..., 512)` -> whitened `(..., D_proj)`."""
        arr = np.asarray(zq_t512, dtype=np.float32)
        proj = ((arr - self.mean_512) @ self.basis_dk) / self.comp_std
        res: Float32Array = np.clip(proj, -self.clip, self.clip).astype(np.float32, copy=False)
        return res

    def decode(self, z_proj: Float32Array) -> Float32Array:
        """Reconstruct `(..., D_proj)` -> `(..., 512)` on the Mimi RVQ manifold."""
        arr = np.asarray(z_proj, dtype=np.float32)
        unwhitened = arr * self.comp_std
        rec: Float32Array = (unwhitened @ self.basis_dk.T + self.mean_512).astype(
            np.float32, copy=False
        )
        return rec

    def save_npz(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            mean_512=self.mean_512,
            basis_dk=self.basis_dk,
            comp_std=self.comp_std,
            explained_variance_ratio=np.array([self.explained_variance_ratio], dtype=np.float32),
            clip=np.array([self.clip], dtype=np.float32),
        )

    @classmethod
    def load_npz(cls, path: Path) -> OrthogonalSubspaceCodecScaler:
        d = np.load(path)
        return cls(
            mean_512=d["mean_512"].astype(np.float32),
            basis_dk=d["basis_dk"].astype(np.float32),
            comp_std=d["comp_std"].astype(np.float32),
            explained_variance_ratio=float(d["explained_variance_ratio"][0]),
            clip=float(d["clip"][0]),
        )


class MimiCodecLatentSpace:
    """Space B: `24 kHz` Kyutai Mimi `12.5 Hz` (`80 ms`) Fully-Causal Neural Codec Latent Space."""

    def __init__(
        self,
        paths: StoragePaths | None = None,
        device: str | torch.device = "cpu",
        num_quantizers: int = 16,
        projector: OrthogonalSubspaceCodecScaler | None = None,
    ) -> None:
        resolved = (paths or StoragePaths.resolve()).ensure_dirs()
        mimi_dir = resolved.models_dir / "kyutai_mimi"
        model_src = str(mimi_dir) if (mimi_dir / "config.json").exists() else "kyutai/mimi"
        self.device = torch.device(device)
        mimi_model: Any = MimiModel.from_pretrained(model_src)
        self.mimi: Any = mimi_model.eval().to(self.device)
        for p in self.mimi.parameters():
            p.requires_grad_(False)
        self.num_quantizers = num_quantizers
        self.projector = projector

    @property
    def dim(self) -> int:
        return self.projector.proj_dim if self.projector is not None else MIMI_RAW_DIM

    @torch.inference_mode()
    def encode_waveform_12_5hz(
        self,
        wav_24k: Float32Array | torch.Tensor,
        target_12_5hz_frames: int | None = None,
        project: bool = False,
    ) -> Float32Array:
        """Encode `24 kHz` waveform into `12.5 Hz` (`80 ms`) continuous Mimi RVQ latents."""
        w = torch.as_tensor(wav_24k, dtype=torch.float32, device=self.device).reshape(1, 1, -1)
        if target_12_5hz_frames is None:
            target_12_5hz_frames = max(1, w.shape[-1] // SAMPLES_PER_MIMI_FRAME)
        needed = target_12_5hz_frames * SAMPLES_PER_MIMI_FRAME
        if w.shape[-1] < needed:
            w = F.pad(w, (0, needed - w.shape[-1]))
        elif w.shape[-1] > needed:
            w = w[:, :, :needed]

        enc = self.mimi.encode(w, num_quantizers=self.num_quantizers)
        zq_bcl = self.mimi.quantizer.decode(enc.audio_codes)  # (1, 512, L)
        if zq_bcl.shape[-1] > target_12_5hz_frames:
            zq_bcl = zq_bcl[:, :, :target_12_5hz_frames]
        elif zq_bcl.shape[-1] < target_12_5hz_frames:
            zq_bcl = F.pad(zq_bcl, (0, target_12_5hz_frames - zq_bcl.shape[-1]))

        zq_tc: Float32Array = zq_bcl[0].transpose(0, 1).cpu().numpy().astype(np.float32)
        if project and self.projector is not None:
            return self.projector.encode(zq_tc)
        return zq_tc

    @torch.inference_mode()
    def decode_12_5hz_batch(
        self,
        latent_tc: Float32Array,
        is_projected: bool = False,
    ) -> Float32Array:
        """Decode `(T_12.5, D)` continuous latents via causal Mimi upsampler + SEANet decoder."""
        raw_t512 = (
            self.projector.decode(latent_tc)
            if (is_projected and self.projector is not None)
            else np.asarray(latent_tc, dtype=np.float32)
        )
        if raw_t512.shape[0] == 0:
            return np.zeros((0,), dtype=np.float32)
        zq_bcl = (
            torch.as_tensor(raw_t512, dtype=torch.float32, device=self.device)
            .transpose(0, 1)
            .unsqueeze(0)
            .contiguous()
        )
        emb = self.mimi.upsample(zq_bcl)
        dec_out = self.mimi.decoder_transformer(emb.transpose(1, 2), return_dict=False)
        dec_wav = self.mimi.decoder(dec_out[0].transpose(1, 2))
        wav_bcn = dec_wav if isinstance(dec_wav, torch.Tensor) else dec_wav[0]
        wav = wav_bcn[0, 0]
        res: Float32Array = torch.clamp(wav, -0.99, 0.99).cpu().numpy().astype(np.float32)
        return res


class StreamingMimiSynthesizer:
    """Stateful `80 ms` (`12.5 Hz`) strictly causal streaming Mimi waveform decoder."""

    def __init__(
        self,
        space: MimiCodecLatentSpace,
        history_frames: int = 16,
    ) -> None:
        self.space = space
        self.history_frames = max(4, history_frames)
        self._ctx_512: list[Float32Array] = []

    def reset(self) -> None:
        self._ctx_512.clear()

    @torch.inference_mode()
    def step_12_5hz(
        self,
        latent_1d: Float32Array,
        is_projected: bool = False,
    ) -> Float32Array:
        """Ingest one `80 ms` latent vector and emit `1,920` causal `24 kHz` PCM samples."""
        arr = np.asarray(latent_1d, dtype=np.float32).reshape(1, -1)
        if is_projected and self.space.projector is not None:
            arr = self.space.projector.decode(arr)
        self._ctx_512.append(arr[0])
        if len(self._ctx_512) > self.history_frames:
            self._ctx_512 = self._ctx_512[-self.history_frames :]

        win_t512 = np.stack(self._ctx_512, axis=0)
        wav_win = self.space.decode_12_5hz_batch(win_t512, is_projected=False)
        chunk_out: Float32Array = wav_win[-SAMPLES_PER_MIMI_FRAME:].copy()
        return chunk_out
