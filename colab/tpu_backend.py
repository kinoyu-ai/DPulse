"""Unified TPU Backend Helper supporting modern TorchTPU (`torch_tpu`) and legacy `torch_xla`.

PyTorch/XLA (`torch_xla`) was deprecated in favor of Google/Meta's native `torch_tpu` backend
(which registers `"tpu"` as a standard PyTorch PrivateUse1 device and supports Python 3.11-3.13
on TPU v5e/v6e). This module transparently supports both backends as well as CUDA/CPU.
"""

import contextlib
import torch

try:
    import torch_tpu  # noqa: F401
    _HAS_TORCH_TPU = True
except ImportError:
    torch_tpu = None
    _HAS_TORCH_TPU = False

try:
    import torch_xla
    import torch_xla.core.xla_model as xm
    _HAS_XLA = True
except ImportError:
    torch_xla = None
    xm = None
    _HAS_XLA = False


def get_backend_name() -> str:
    if _HAS_TORCH_TPU:
        return "torch_tpu"
    if _HAS_XLA:
        return "torch_xla"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def get_device(device_str: str = "auto") -> torch.device:
    if device_str == "tpu" or (device_str == "auto" and (_HAS_TORCH_TPU or _HAS_XLA)):
        if _HAS_TORCH_TPU:
            return torch.device("tpu")
        if _HAS_XLA:
            return torch_xla.device() if hasattr(torch_xla, "device") else xm.xla_device()
        raise RuntimeError(
            "Neither `torch_tpu` nor `torch_xla` is installed. "
            "Install `torch_tpu` (`pip install torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu`) "
            "and ensure a TPU runtime (e.g. v6e-1 TPU) is selected."
        )
    if device_str == "cuda" or (device_str == "auto" and torch.cuda.is_available()):
        return torch.device("cuda:0")
    return torch.device("cpu")


def is_tpu_device(device: torch.device) -> bool:
    return device.type in ("tpu", "xla")


def tpu_sync(device: torch.device, step_only: bool = True) -> None:
    """Sync XLA lazy graph steps; for native eager torch_tpu only sync when step_only=False."""
    if device.type == "xla" and _HAS_XLA:
        if hasattr(torch_xla, "sync"):
            torch_xla.sync()
        else:
            xm.mark_step()
    elif device.type == "tpu" and not step_only:
        if hasattr(torch, "tpu") and hasattr(torch.tpu, "synchronize"):
            torch.tpu.synchronize()


_TPU_AUTOCAST_OK = None


def autocast_ctx(device: torch.device, dtype: torch.dtype):
    global _TPU_AUTOCAST_OK
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=dtype)
    if device.type == "xla":
        return torch.amp.autocast("xla", dtype=torch.bfloat16)
    if device.type == "tpu":
        if _TPU_AUTOCAST_OK is None:
            try:
                with torch.amp.autocast("tpu", dtype=torch.bfloat16):
                    pass
                _TPU_AUTOCAST_OK = True
            except Exception:
                _TPU_AUTOCAST_OK = False
        if _TPU_AUTOCAST_OK:
            return torch.amp.autocast("tpu", dtype=torch.bfloat16)
        return contextlib.nullcontext()
    return torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=(dtype == torch.bfloat16))
