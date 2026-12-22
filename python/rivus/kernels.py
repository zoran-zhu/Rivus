"""Loader for Rivus layer-agnostic CUDA primitives (``rivus._kernels``)."""

from __future__ import annotations

import importlib
import threading
from pathlib import Path
from types import ModuleType

_LOCK = threading.Lock()
_KERNELS: ModuleType | None = None


def load_kernels() -> ModuleType:
    """Import pre-built ``rivus._kernels`` or JIT-compile ``src/kernels/cuda/kv_ops.cu``."""
    global _KERNELS
    if _KERNELS is not None:
        return _KERNELS

    with _LOCK:
        if _KERNELS is not None:
            return _KERNELS
        try:
            _KERNELS = importlib.import_module("rivus._kernels")
            return _KERNELS
        except ImportError as exc:
            src = _source_path()
            if src is None:
                raise ImportError(
                    "rivus._kernels extension is not installed and src/kernels/cuda/kv_ops.cu "
                    "was not found for JIT compilation"
                ) from exc

        from torch.utils.cpp_extension import load

        _KERNELS = load(
            name="rivus_kernels_jit",
            sources=[str(src)],
            extra_cflags=["-O3", "-std=c++20"],
            extra_cuda_cflags=["-O3", "-std=c++20"],
            verbose=False,
        )
        return _KERNELS


def _source_path() -> Path | None:
    candidate = Path(__file__).resolve().parents[2] / "src" / "kernels" / "cuda" / "kv_ops.cu"
    return candidate if candidate.is_file() else None
