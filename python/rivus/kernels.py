"""Loader for Rivus layer-agnostic device KV primitives (CUDA and Ascend NPU)."""

from __future__ import annotations

import importlib
import threading
from pathlib import Path
from types import ModuleType

from rivus.device import ACCELERATOR_TYPES, infer_active_device

_LOCK = threading.Lock()
_KERNELS: dict[str, ModuleType] = {}


def load_kernels(device_type: str | None = None) -> ModuleType:
    """Import or JIT-compile layer-agnostic KV kernels for ``device_type`` (``cuda`` or ``npu``)."""
    resolved = _resolve_device_type(device_type)
    cached = _KERNELS.get(resolved)
    if cached is not None:
        return cached

    with _LOCK:
        cached = _KERNELS.get(resolved)
        if cached is not None:
            return cached
        mod = _load_npu_kernels() if resolved == "npu" else _load_cuda_kernels()
        _KERNELS[resolved] = mod
        return mod


def _resolve_device_type(device_type: str | None) -> str:
    if device_type is not None:
        if device_type not in ACCELERATOR_TYPES:
            raise ValueError(f"unsupported kernel device_type {device_type!r}")
        return device_type
    active = infer_active_device()
    return active.type if active is not None else "cuda"


def _load_cuda_kernels() -> ModuleType:
    try:
        return importlib.import_module("rivus._kernels")
    except ImportError as exc:
        src = _source_path()
        if src is None:
            raise ImportError(
                "rivus._kernels extension is not installed and src/kernels/cuda/kv_ops.cu "
                "was not found for JIT compilation"
            ) from exc

    from torch.utils.cpp_extension import load

    return load(
        name="rivus_kernels_jit",
        sources=[str(src)],
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=["-O3", "-std=c++20"],
        verbose=False,
    )


def _load_npu_kernels() -> ModuleType:
    try:
        return importlib.import_module("rivus._kernels_npu")
    except ImportError as exc:
        raise ImportError(
            "Ascend NPU device kernels (rivus._kernels_npu) are not installed; "
            "build/install the Ascend kernel extension under src/kernels/ascend/"
        ) from exc


def _source_path() -> Path | None:
    candidate = Path(__file__).resolve().parents[2] / "src" / "kernels" / "cuda" / "kv_ops.cu"
    return candidate if candidate.is_file() else None
