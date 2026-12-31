"""Pluggable accelerator integrations for ``AcceleratedHost``.

Follows DataFusion Accelerated's core rule R13
(https://github.com/xqlsystems/datafusion-accelerated, design §5.8):
the host core depends on no hardware or vendor library. Each accelerator
integration lives behind a small protocol and is loaded only when requested:

* ``woof``: binds Recast WOOF-ArWen (https://github.com/recastsystems/woof),
  a GPU-native CUDA port of WRF-ARW, as the device-resident forecast kernel.
  Runs on modest NVIDIA GPUs such as a 16 GB Google Colab T4 or 11 GB
  GTX 1080 Ti with state held in VRAM across forecast steps.
* ``cpu``: zero-accelerator fallback (runs on DataFusion SQL directly), so
  the demo and test suite always work on CPU-only hosts and CI (R6).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class DeviceInfo:
    """Hardware target reported by an accelerator integration."""

    backend: str
    device_kind: str  # "cuda" or "cpu"
    device_name: str
    memory_limit_bytes: int | None = None


class AcceleratorBackend(Protocol):
    """Minimal hardware integration contract (cf. datafusion-accelerated §5.8)."""

    @property
    def info(self) -> DeviceInfo: ...

    @property
    def has_gpu(self) -> bool: ...


class CpuBackend:
    """Zero-accelerator reference integration (delegates to DataFusion SQL)."""

    def __init__(self) -> None:
        self._info = DeviceInfo(
            backend="cpu",
            device_kind="cpu",
            device_name="CPU (DataFusion reference)",
        )

    @property
    def info(self) -> DeviceInfo:
        return self._info

    @property
    def has_gpu(self) -> bool:
        return False


class WoofBackend:
    """Recast WOOF-ArWen GPU integration (CUDA/CuPy WRF-ARW kernels).

    Requires ``recast-woof[gpu-cu12]`` (or ``gpu-cu13``) and an NVIDIA GPU
    (e.g., Google Colab T4 16 GB, L4, or GTX 1080 Ti 11 GB).
    """

    def __init__(self) -> None:
        import cupy as cp
        import woof  # noqa: F401
        from woof.core import dycore  # noqa: F401

        dev = cp.cuda.Device(0)
        props = cp.cuda.runtime.getDeviceProperties(dev.id)
        name = props["name"].decode("utf-8", errors="replace")
        _, total = dev.mem_info
        self._cp = cp
        self._info = DeviceInfo(
            backend="woof",
            device_kind="cuda",
            device_name=f"WOOF-ArWen CUDA ({name})",
            memory_limit_bytes=int(total),
        )

    @property
    def info(self) -> DeviceInfo:
        return self._info

    @property
    def has_gpu(self) -> bool:
        return True

    def sync(self) -> None:
        self._cp.cuda.Stream.null.synchronize()


def make_backend(name: str = "auto") -> AcceleratorBackend:
    """Construct an accelerator integration, or auto-detect WOOF + CUDA."""
    if name == "cpu":
        return CpuBackend()
    if name == "woof":
        return WoofBackend()
    if name != "auto":
        raise ValueError(
            f"unknown backend {name!r}; expected one of auto, woof, cpu"
        )
    try:
        return WoofBackend()
    except (ImportError, OSError, RuntimeError):
        return CpuBackend()
