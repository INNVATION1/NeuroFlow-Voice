"""Strictly causal DSP for 50 Hz intracortical spike bins and raw 1024/2048 Hz sEEG."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import signal

Float32Array = npt.NDArray[np.float32]
Float64Array = npt.NDArray[np.float64]

_SHAFT_RE = re.compile(r"^([A-Za-z]+)(\d+)$")


def build_causal_half_gaussian_kernel(
    kernel_len: int = 5,
    sigma_bins: float = 2.0,
) -> Float32Array:
    """Build causal 1D FIR weights `w[0..K-1]` where `w[-1]` weights current `x_t`."""
    if kernel_len < 1:
        raise ValueError(f"kernel_len must be >= 1, got {kernel_len}.")
    if sigma_bins <= 0.0:
        raise ValueError(f"sigma_bins must be > 0, got {sigma_bins}.")
    lags = np.arange(kernel_len - 1, -1, -1, dtype=np.float64)
    weights = np.exp(-0.5 * (lags / sigma_bins) ** 2)
    weights /= np.sum(weights)
    return weights.astype(np.float32)


def smooth_spikes_causal(
    x_btc: Float32Array,
    kernel_len: int = 5,
    sigma_bins: float = 2.0,
) -> Float32Array:
    """Apply causal half-Gaussian FIR smoothing along time axis of `(T, C)` or `(B, T, C)`."""
    squeeze_batch = False
    arr = np.asarray(x_btc, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[np.newaxis, :, :]
        squeeze_batch = True
    elif arr.ndim != 3:
        raise ValueError(f"Expected 2D (T, C) or 3D (B, T, C), got {arr.shape}.")

    if kernel_len == 1:
        return arr[0] if squeeze_batch else arr

    w = build_causal_half_gaussian_kernel(kernel_len=kernel_len, sigma_bins=sigma_bins)
    bsz, t_steps, n_ch = arr.shape
    pad = np.zeros((bsz, kernel_len - 1, n_ch), dtype=np.float32)
    padded = np.concatenate([pad, arr], axis=1)

    out = np.zeros_like(arr, dtype=np.float32)
    for k in range(kernel_len):
        out += w[k] * padded[:, k : k + t_steps, :]
    return out[0] if squeeze_batch else out


class CausalSpikeSmoother:
    """Stateful single-frame (`20 ms`) causal FIR smoother matching `smooth_spikes_causal`."""

    def __init__(
        self,
        num_features: int = 512,
        kernel_len: int = 5,
        sigma_bins: float = 2.0,
    ) -> None:
        self._num_features = num_features
        self._kernel_len = kernel_len
        self._weights = build_causal_half_gaussian_kernel(kernel_len, sigma_bins)
        self._history = np.zeros((kernel_len, num_features), dtype=np.float32)

    def reset(self) -> None:
        self._history.fill(0.0)

    def step(self, frame_1d: Float32Array) -> Float32Array:
        x = np.asarray(frame_1d, dtype=np.float32).reshape(self._num_features)
        if not np.all(np.isfinite(x)):
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        if self._kernel_len > 1:
            self._history[:-1] = self._history[1:]
        self._history[-1] = x
        res: Float32Array = np.dot(self._weights, self._history).astype(np.float32, copy=False)
        return res


@dataclass(frozen=True, slots=True)
class TrainSplitScaler:
    """Zero-leakage feature standardizer fitted strictly on training frames."""

    mean: Float32Array
    std: Float32Array
    clip: float = 6.0

    @classmethod
    def fit(cls, train_tc: Float32Array, clip: float = 6.0) -> TrainSplitScaler:
        arr = np.asarray(train_tc, dtype=np.float64)
        mu = np.mean(arr, axis=0)
        sd = np.std(arr, axis=0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        return cls(mean=mu.astype(np.float32), std=sd.astype(np.float32), clip=clip)

    def transform(self, x_tc: Float32Array) -> Float32Array:
        normed = (x_tc - self.mean) / self.std
        res: Float32Array = np.clip(normed, -self.clip, self.clip).astype(np.float32, copy=False)
        return res


def build_seeg_bipolar_pairs(channel_names: Sequence[str]) -> list[tuple[int, int, str]]:
    """Pair adjacent contacts along each sEEG electrode shaft (`(idx_plus, idx_minus, label)`)."""
    shaft_groups: dict[str, list[tuple[int, int, str]]] = {}
    for idx, raw_name in enumerate(channel_names):
        clean = raw_name.strip()
        m = _SHAFT_RE.match(clean)
        if m is not None:
            shaft = m.group(1).upper()
            num = int(m.group(2))
            shaft_groups.setdefault(shaft, []).append((num, idx, clean))

    pairs: list[tuple[int, int, str]] = []
    for shaft in sorted(shaft_groups.keys()):
        contacts = sorted(shaft_groups[shaft], key=lambda item: item[0])
        for k in range(len(contacts) - 1):
            num_a, idx_a, name_a = contacts[k]
            num_b, idx_b, name_b = contacts[k + 1]
            if (num_b - num_a) <= 2:
                pairs.append((idx_b, idx_a, f"{name_b}-{name_a}"))

    if not pairs and len(channel_names) >= 2:
        for idx in range(len(channel_names) - 1):
            pairs.append((idx + 1, idx, f"{channel_names[idx + 1]}-{channel_names[idx]}"))
    return pairs


def build_ecog_2d_grid_bipolar_pairs(
    n_rows: int,
    n_cols: int,
    *,
    n_grids: int = 1,
    grid_prefixes: Sequence[str] | None = None,
    extra_orthogonal_pair_per_grid: bool = False,
) -> list[tuple[int, int, str]]:
    """Build exact 1-step physical 2D ECoG grid bipolar pairs with zero cross-row wrap.

    For each grid `g in range(n_grids)` with row-major contact layout `(r, c) -> r * n_cols + c`:
      - Row-adjacent pairs `(r, c + 1) - (r, c)` for `r in range(n_rows)`, `c in range(n_cols - 1)`
        (`n_rows * (n_cols - 1)` pairs);
      - Column-0 vertical pairs `(r + 1, 0) - (r, 0)` for `r in range(n_rows - 1)` (`n_rows - 1`
        pairs), preserving full rank across rows without any cross-row boundary wrap (`GA8-GA9`);
      - Optional orthogonal vertical pair `(1, 1) - (0, 1)` when `extra_orthogonal_pair_per_grid`
        is `True` and `n_rows >= 2 and n_cols >= 2`.
    """
    if n_rows < 1 or n_cols < 1:
        raise ValueError(f"n_rows and n_cols must be >= 1, got ({n_rows}, {n_cols}).")
    if n_grids < 1:
        raise ValueError(f"n_grids must be >= 1, got {n_grids}.")

    if grid_prefixes is None:
        if n_grids == 1:
            prefixes: tuple[str, ...] = ("G",)
        else:
            prefixes = tuple(
                f"G{chr(ord('A') + g)}" if g < 26 else f"G{g + 1}" for g in range(n_grids)
            )
    else:
        prefixes = tuple(str(p) for p in grid_prefixes)
        if len(prefixes) != n_grids:
            raise ValueError(
                f"grid_prefixes length ({len(prefixes)}) must equal n_grids ({n_grids})."
            )

    pairs: list[tuple[int, int, str]] = []
    contacts_per_grid = n_rows * n_cols
    for g in range(n_grids):
        base = g * contacts_per_grid
        prefix = prefixes[g]
        for r in range(n_rows):
            row_off = r * n_cols
            for c in range(n_cols - 1):
                loc_minus = row_off + c
                loc_plus = row_off + c + 1
                pairs.append(
                    (
                        base + loc_plus,
                        base + loc_minus,
                        f"{prefix}{loc_plus + 1}-{prefix}{loc_minus + 1}",
                    )
                )
        for r in range(n_rows - 1):
            loc_minus = r * n_cols
            loc_plus = (r + 1) * n_cols
            pairs.append(
                (
                    base + loc_plus,
                    base + loc_minus,
                    f"{prefix}{loc_plus + 1}-{prefix}{loc_minus + 1}",
                )
            )
        if extra_orthogonal_pair_per_grid and n_rows >= 2 and n_cols >= 2:
            loc_minus = 1
            loc_plus = n_cols + 1
            pairs.append(
                (
                    base + loc_plus,
                    base + loc_minus,
                    f"{prefix}{loc_plus + 1}-{prefix}{loc_minus + 1}",
                )
            )
    return pairs


@dataclass(frozen=True, slots=True)
class CausalIEEGConfig:
    """Configuration for sample-exact causal multi-subband sEEG feature extraction."""

    srate_hz: float = 1024.0
    target_fps_hz: float = 50.0
    line_freq_hz: float = 50.0
    notch_q: float = 30.0
    hg_low_band_hz: tuple[float, float] = (70.0, 105.0)
    hg_high_band_hz: tuple[float, float] = (105.0, 150.0)
    lf_motor_band_hz: tuple[float, float] = (0.5, 22.0)
    envelope_tau_ms: float = 25.0
    log_eps: float = 1e-5


class CausalIEEGExtractor:
    """Stateful causal sEEG feature extractor (`1024 Hz -> 50 Hz`, zero `filtfilt`)."""

    def __init__(
        self,
        channel_names: Sequence[str],
        cfg: CausalIEEGConfig | None = None,
        scaler: TrainSplitScaler | None = None,
        bipolar_pairs: Sequence[tuple[int, int, str]] | None = None,
    ) -> None:
        self.cfg = cfg or CausalIEEGConfig()
        if bipolar_pairs is not None:
            self.bipolar_pairs = [
                (int(i_p), int(i_m), str(lbl)) for i_p, i_m, lbl in bipolar_pairs
            ]
        else:
            self.bipolar_pairs = build_seeg_bipolar_pairs(channel_names)
        if not self.bipolar_pairs:
            raise ValueError("Require >= 2 sEEG channels for bipolar derivation.")
        n_ch = len(channel_names)
        for i_p, i_m, _ in self.bipolar_pairs:
            if i_p < 0 or i_m < 0 or (n_ch > 0 and (i_p >= n_ch or i_m >= n_ch)):
                raise ValueError(
                    f"Bipolar pair index ({i_p}, {i_m}) out of bounds for {n_ch} channels."
                )

        self._idx_plus = np.array([p[0] for p in self.bipolar_pairs], dtype=np.int64)
        self._idx_minus = np.array([p[1] for p in self.bipolar_pairs], dtype=np.int64)
        self._n_bip = len(self.bipolar_pairs)
        self._scaler = scaler

        fs = self.cfg.srate_hz
        nyq = 0.5 * fs
        notch_sections: list[Float64Array] = []
        harmonic = self.cfg.line_freq_hz
        while harmonic < (nyq - 5.0):
            b_n, a_n = signal.iirnotch(harmonic, self.cfg.notch_q, fs=fs)
            notch_sections.append(signal.tf2sos(b_n, a_n))
            harmonic += self.cfg.line_freq_hz
        self._sos_notch: Float64Array = np.vstack(notch_sections)

        self._sos_hg1: Float64Array = signal.butter(
            4, self.cfg.hg_low_band_hz, btype="bandpass", fs=fs, output="sos"
        )
        self._sos_hg2: Float64Array = signal.butter(
            4, self.cfg.hg_high_band_hz, btype="bandpass", fs=fs, output="sos"
        )
        self._sos_lf: Float64Array = signal.butter(
            4, self.cfg.lf_motor_band_hz, btype="bandpass", fs=fs, output="sos"
        )

        tau_samples = max(1.0, (self.cfg.envelope_tau_ms / 1000.0) * fs)
        alpha = float(1.0 - np.exp(-1.0 / tau_samples))
        self._env_sos: Float64Array = signal.tf2sos(
            np.array([alpha], dtype=np.float64),
            np.array([1.0, -(1.0 - alpha)], dtype=np.float64),
        )

        self._step_samples = fs / self.cfg.target_fps_hz
        self.reset()

    @property
    def output_dim(self) -> int:
        return 3 * self._n_bip

    def reset(self) -> None:
        self._zi_notch = np.zeros((self._sos_notch.shape[0], 2, self._n_bip), dtype=np.float64)
        self._zi_hg1 = np.zeros((self._sos_hg1.shape[0], 2, self._n_bip), dtype=np.float64)
        self._zi_hg2 = np.zeros((self._sos_hg2.shape[0], 2, self._n_bip), dtype=np.float64)
        self._zi_lf = np.zeros((self._sos_lf.shape[0], 2, self._n_bip), dtype=np.float64)
        self._zi_env1 = np.zeros((self._env_sos.shape[0], 2, self._n_bip), dtype=np.float64)
        self._zi_env2 = np.zeros((self._env_sos.shape[0], 2, self._n_bip), dtype=np.float64)
        self._sample_cursor = 0
        self._frame_out_idx = 0

    def _next_target_sample_index(self) -> int:
        return int(round((self._frame_out_idx + 1) * self._step_samples)) - 1

    def process_chunk(self, raw_sc: Float32Array) -> Float32Array:
        """Process `(N_samples, N_raw_ch)` causally and emit `(N_frames_50Hz, 3 * N_bip)`."""
        arr = np.asarray(raw_sc, dtype=np.float64)
        if arr.shape[0] == 0:
            return np.zeros((0, self.output_dim), dtype=np.float32)

        bip = arr[:, self._idx_plus] - arr[:, self._idx_minus]
        notched, self._zi_notch = signal.sosfilt(self._sos_notch, bip, axis=0, zi=self._zi_notch)
        hg1, self._zi_hg1 = signal.sosfilt(self._sos_hg1, notched, axis=0, zi=self._zi_hg1)
        hg2, self._zi_hg2 = signal.sosfilt(self._sos_hg2, notched, axis=0, zi=self._zi_hg2)
        lf, self._zi_lf = signal.sosfilt(self._sos_lf, notched, axis=0, zi=self._zi_lf)

        env1, self._zi_env1 = signal.sosfilt(self._env_sos, hg1 * hg1, axis=0, zi=self._zi_env1)
        env2, self._zi_env2 = signal.sosfilt(self._env_sos, hg2 * hg2, axis=0, zi=self._zi_env2)

        log_hg1 = np.log(np.maximum(env1, 0.0) + self.cfg.log_eps)
        log_hg2 = np.log(np.maximum(env2, 0.0) + self.cfg.log_eps)
        full_feats = np.concatenate([log_hg1, log_hg2, lf], axis=1)

        n_samp = arr.shape[0]
        end_cursor = self._sample_cursor + n_samp
        emit_indices: list[int] = []
        while self._next_target_sample_index() < end_cursor:
            local_idx = self._next_target_sample_index() - self._sample_cursor
            emit_indices.append(local_idx)
            self._frame_out_idx += 1

        self._sample_cursor = end_cursor
        if not emit_indices:
            return np.zeros((0, self.output_dim), dtype=np.float32)

        out = full_feats[emit_indices].astype(np.float32, copy=False)
        if self._scaler is not None:
            out = self._scaler.transform(out)
        return out
