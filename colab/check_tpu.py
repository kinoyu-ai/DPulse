"""Fresh-process TPU Environment Check & Diagnostics for TorchTPU (0.3+) / PyTorch >= 2.11."""

import glob
import importlib.metadata
import os
import sys


def _pkg_ver(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def main():
    print("=== DPulse TPU Environment Check ===")
    print("Python       :", sys.version.split()[0])
    print("torch (pkg)  :", _pkg_ver("torch"))
    print("torch-tpu    :", _pkg_ver("torch-tpu"))
    print("libtpu       :", _pkg_ver("libtpu"))
    print("transformers :", _pkg_ver("transformers"))
    print("numpy        :", _pkg_ver("numpy"))
    print("/dev/vfio    :", sorted(glob.glob("/dev/vfio/*"))[:8])
    print("/dev/accel*  :", sorted(glob.glob("/dev/accel*"))[:8])
    for k in ("TPU_NAME", "COLAB_TPU_ADDR", "PJRT_DEVICE", "TPU_VISIBLE_DEVICES", "TORCH_DEVICE_BACKEND_AUTOLOAD"):
        if k in os.environ:
            print(f"env {k} =", os.environ[k])

    import torch

    print("torch runtime:", torch.__version__)
    acc_avail = hasattr(torch, "accelerator") and torch.accelerator.is_available()
    acc = torch.accelerator.current_accelerator() if acc_avail else None
    print("accelerator  :", acc, f"(available={acc_avail})")

    dev = None
    if acc is not None and acc.type == "tpu":
        dev = acc
        try:
            props = torch.tpu.get_device_properties()
            print(f"TPU props    : {props.name}, HBM={props.hbm_bytes_per_device / (1024**3):.1f} GB")
        except Exception as e:
            print("TPU props    : (unavailable:", e, ")")
    else:
        # Fallback check for legacy torch_xla
        try:
            import torch_xla
            import torch_xla.core.xla_model as xm
            dev = torch_xla.device() if hasattr(torch_xla, "device") else xm.xla_device()
            print("Legacy XLA   :", dev)
        except Exception:
            pass

    if dev is None:
        # Print extra diagnostics so we know immediately whether JAX sees a TPU or runtime is CPU
        try:
            import torch_tpu._internal.utils.hardware as hw
            print("torch_tpu hw count:", hw.get_tpu_device_count(), "spec:", hw.get_tpu_spec())
        except Exception as e:
            print("torch_tpu hw check:", e)
        try:
            import jax
            print("jax.devices():", jax.devices())
        except Exception as e:
            print("jax check    :", e)
        raise SystemExit(
            "\nERROR: TPU device not detected by PyTorch!\n"
            "1) Verify Runtime -> Change runtime type -> v6e-1 TPU is selected.\n"
            "2) Check the diagnostic lines above (/dev/vfio, /dev/accel*, jax.devices())."
        )

    # Smoke test real BF16 matmul + official torch.accelerator.synchronize()
    a = torch.randn((16, 16), device=dev, dtype=torch.bfloat16)
    b = torch.randn((16, 16), device=dev, dtype=torch.bfloat16)
    c = a @ b
    if dev.type == "tpu" and hasattr(torch, "accelerator"):
        torch.accelerator.synchronize()
    c_cpu = c.cpu()
    print(f"TPU BF16 matmul smoke test OK! device={c.device}, shape={tuple(c_cpu.shape)}, sum={float(c_cpu.float().sum()):.4f}")


if __name__ == "__main__":
    main()
