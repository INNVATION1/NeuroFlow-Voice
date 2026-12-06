"""Hardware-aware mixed-precision guardrails for GCE `L4 / A100`, Colab `T4`, `MPS`, and `CPU`.

Prevents two subtle hardware traps:
  1. PyTorch `torch.cuda.is_bf16_supported()` returns `True` via slow software emulation on Turing
     GPUs (`sm_75`, e.g. Tesla T4). We dispatch strictly by `torch.cuda.get_device_capability()`:
       - `major >= 8` (`L4 sm_89`, `A100 sm_80`, `RTX 4090 sm_89`): native hardware `bfloat16`;
       - `major == 7` (`T4 sm_75`, `V100 sm_70`): hardware Tensor-Core `float16` + `GradScaler`;
       - `MPS / CPU / older`: exact `float32`.
  2. Numerically sensitive sequence/matrix operators (`CTCLoss`, `RNNTLoss`, log-domain `Sinkhorn`
     iterations, online `Welford` variance, and `ISTFT`) are wrapped in `fp32_guard_context` so
     they never underflow or overflow under `fp16/bf16` autocast.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch.amp.grad_scaler import GradScaler

PrecisionMode = Literal["bf16", "fp16_scaled", "fp32"]


@dataclass(frozen=True, slots=True)
class HardwarePrecisionProfile:
    """Resolved accelerator capability and mixed-precision execution strategy."""

    device_type: str
    device_name: str
    compute_capability: tuple[int, int]
    vram_gb: float
    mode: PrecisionMode


def detect_hardware_precision(device: torch.device | str) -> HardwarePrecisionProfile:
    """Inspect `device` and select the optimal numerically safe precision mode."""
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return HardwarePrecisionProfile(
            device_type=dev.type,
            device_name=dev.type.upper(),
            compute_capability=(0, 0),
            vram_gb=0.0,
            mode="fp32",
        )

    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    major, minor = int(props.major), int(props.minor)
    vram_gb = round(float(props.total_memory) / (1024.0**3), 2)

    if major >= 8:
        mode: PrecisionMode = "bf16"
    elif major == 7:
        mode = "fp16_scaled"
    else:
        mode = "fp32"

    return HardwarePrecisionProfile(
        device_type="cuda",
        device_name=str(props.name),
        compute_capability=(major, minor),
        vram_gb=vram_gb,
        mode=mode,
    )


def autocast_context(
    device: torch.device | str,
    profile: HardwarePrecisionProfile | None = None,
) -> AbstractContextManager[Any]:
    """Return hardware-matched `torch.autocast` context (`bf16` on L4/A100, `fp16` on T4)."""
    prof = profile or detect_hardware_precision(device)
    if prof.mode == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if prof.mode == "fp16_scaled":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def fp32_guard_context(device: torch.device | str) -> AbstractContextManager[Any]:
    """Force exact `float32` inside an active `autocast` region for sensitive reductions."""
    dev = torch.device(device)
    if dev.type in ("cuda", "cpu"):
        return torch.autocast(device_type=dev.type, enabled=False)
    return nullcontext()


def create_grad_scaler(
    device: torch.device | str,
    profile: HardwarePrecisionProfile | None = None,
) -> GradScaler:
    """Create a `GradScaler` enabled strictly when running `fp16_scaled` on `sm_70/sm_75`."""
    prof = profile or detect_hardware_precision(device)
    enabled = prof.device_type == "cuda" and prof.mode == "fp16_scaled"
    dev_tag = "cuda" if torch.cuda.is_available() else "cpu"
    return GradScaler(dev_tag, enabled=enabled)
