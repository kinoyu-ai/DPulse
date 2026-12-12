"""Unified TPU Backend Helper aligned with TorchTPU 0.3+ (PyTorch >= 2.11) and legacy torch_xla.

Official TorchTPU (`google-pytorch/torch_tpu`) APIs:
  - Autoloaded via TORCH_DEVICE_BACKEND_AUTOLOAD on `import torch`
  - Device queries: `torch.accelerator.is_available()`, `torch.accelerator.current_accelerator()`
  - Sync: `torch.accelerator.synchronize()` (calling internal `torch.tpu.synchronize()` raises in PyTorch >= 2.11)
  - Properties: `torch.tpu.get_device_properties().name`, `.hbm_bytes_per_device`
  - Precision: `torch.set_float32_matmul_precision("medium")` (default 1-pass BF16 MXU + FP32 accum)
  - Fast eager fusion: `TORCH_TPU_DEFER_AND_FUSE=1`
"""

import contextlib
import torch

# Importing torch already autoloads torch_tpu when installed & TPU is attached;
# explicit import is safe if autoload was disabled.
try:
    import torch_tpu  # noqa: F401
    _HAS_TORCH_TPU_PKG = True
except ImportError:
    torch_tpu = None
    _HAS_TORCH_TPU_PKG = False

try:
    import torch_xla
    import torch_xla.core.xla_model as xm
    _HAS_XLA_PKG = True
except ImportError:
    torch_xla = None
    xm = None
    _HAS_XLA_PKG = False


def _has_native_tpu() -> bool:
    if not hasattr(torch, "accelerator"):
        return False
    try:
        if not torch.accelerator.is_available():
            return False
        acc = torch.accelerator.current_accelerator()
        return acc is not None and acc.type == "tpu"
    except Exception:
        return False


def get_backend_name() -> str:
    if _has_native_tpu():
        return "torch_tpu"
    if _HAS_XLA_PKG:
        return "torch_xla"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def get_device(device_str: str = "auto") -> torch.device:
    if device_str == "tpu" or (device_str == "auto" and (_has_native_tpu() or _HAS_XLA_PKG)):
        if _has_native_tpu():
            return torch.accelerator.current_accelerator()
        if _HAS_XLA_PKG:
            return torch_xla.device() if hasattr(torch_xla, "device") else xm.xla_device()
        raise RuntimeError(
            "No TPU device available via TorchTPU (`torch_tpu`) or `torch_xla`. "
            "Check Runtime -> Change runtime type -> v6e-1 TPU, and ensure `torch_tpu` is installed "
            "(`pip install torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu`) in a fresh process."
        )
    if device_str == "cuda" or (device_str == "auto" and torch.cuda.is_available()):
        return torch.device("cuda:0")
    return torch.device("cpu")


def is_tpu_device(device: torch.device) -> bool:
    return device.type in ("tpu", "xla")


def tpu_sync(device: torch.device, step_only: bool = True) -> None:
    """Sync XLA lazy steps; on native TorchTPU use official torch.accelerator.synchronize() only when needed."""
    if device.type == "xla" and _HAS_XLA_PKG:
        if hasattr(torch_xla, "sync"):
            torch_xla.sync()
        else:
            xm.mark_step()
    elif device.type == "tpu" and not step_only:
        if hasattr(torch, "accelerator"):
            torch.accelerator.synchronize()


def get_tpu_info_str(device: torch.device) -> str:
    if device.type == "tpu":
        parts = [f"device={device}"]
        try:
            props = torch.tpu.get_device_properties()
            parts.append(f"name={props.name}")
            if getattr(props, "hbm_bytes_per_device", None):
                parts.append(f"HBM={props.hbm_bytes_per_device / (1024**3):.1f}GB")
        except Exception:
            pass
        try:
            free_b, tot_b = torch.accelerator.get_memory_info()
            parts.append(f"free={free_b/(1024**3):.1f}/{tot_b/(1024**3):.1f}GB")
        except Exception:
            pass
        return ", ".join(parts)
    return str(device)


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
