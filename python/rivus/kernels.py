"""Loader for Rivus layer-agnostic device KV primitives (CUDA and Ascend NPU)."""

from __future__ import annotations

import contextlib
import ctypes
import fcntl
import hashlib
import importlib
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from types import ModuleType
from typing import Any, Protocol, runtime_checkable

import torch

from rivus.device import (
    ACCELERATOR_TYPES,
    device_module,
    infer_active_device,
    multi_processor_count,
    stream_handle,
)

_DEFAULT_NPU_ARCH = "dav-3510"
_DEFAULT_NPU_BLOCK_QUOTA = 32
_VEC16_ALIGN_BYTES = 16
_VEC8_ALIGN_BYTES = 8
_DOORBELL_ALIGN_BYTES = 32
_DOORBELL_ALIGN_U64 = _DOORBELL_ALIGN_BYTES // 8
_INT32_MAX = (1 << 31) - 1
_UINT64_MAX = (1 << 64) - 1
_ACL_MEMCPY_DEVICE_TO_HOST = 2
_ACL_RT_THREAD_LEVEL = 0
_SIGNAL_TABLE_SIZE = 4096
_SIGNAL_ELEM_BYTES = 4
_SIGNAL_SCRATCH_SLOTS = 64
_SIGNAL_SCRATCH_STRIDE_ELEMS = 8  # 32 bytes per slot (aligned for AscendC DMA/UB)

_ASCEND_SEARCH_ROOTS = (
    "/usr/local/Ascend/cann",
    "/usr/local/Ascend/ascend-toolkit/latest",
    "/home/Ascend/cann/latest",
    "/home/Ascend/cann",
)

_LOCK = threading.Lock()
_KERNELS: dict[str, KernelOps] = {}


@runtime_checkable
class KernelOps(Protocol):
    """Cross-backend contract satisfied by both ``rivus._kernels`` (CUDA) and ``_NpuKernelModule``.

    CUDA exposes this interface directly via a PyTorch pybind11 extension; Ascend exposes a
    pure ``extern "C"`` library compiled by ``bisheng`` and adapted by ``_NpuKernelModule``.
    """

    def gather_paged_to_contiguous(
        self,
        src_buf_ptrs: torch.Tensor,
        src_page_ids: torch.Tensor,
        dst_contiguous: torch.Tensor,
        full_page_bytes: int,
        shard_index: int = 0,
    ) -> None: ...

    def scatter_contiguous_to_paged(
        self,
        dst_buf_ptrs: torch.Tensor,
        dst_page_ids: torch.Tensor,
        src_contiguous: torch.Tensor,
        full_page_bytes: int,
    ) -> None: ...

    def scatter_strided_to_paged(
        self,
        src_page_ptrs: torch.Tensor,
        dst_index_tables: torch.Tensor,
        region_meta: torch.Tensor,
        page_tokens: int,
        block_quota: int = 32,
        num_shards: int = 1,
        rank_stride_bytes: int = 0,
        abort_flag: Any = None,
    ) -> None: ...

    def signal_layer_pd_transfer_ready(
        self,
        host_progress: torch.Tensor,
        layer_id: int,
        stream: int | None = None,
    ) -> None: ...

    def alloc_doorbell_u64(self, numel: int, device_index: int) -> torch.Tensor: ...

    def wait_doorbell(
        self,
        doorbell: Any,
        slot_idx: int,
        target: int,
        stream: int | None = None,
        abort_flag: Any = None,
    ) -> None: ...

    def write_u64_strided(
        self,
        dst: Any,
        stride_u64: int,
        offset_u64: int,
        count: int,
        value: int,
        stream: int | None = None,
        abort_flag: Any = None,
        abort_value: int | None = None,
    ) -> None: ...


def load_kernels(device_type: str | None = None) -> KernelOps:
    """Import or JIT-compile layer-agnostic KV kernels for ``device_type`` (``cuda`` or ``npu``)."""
    resolved = _resolve_device_type(device_type)
    cached = _KERNELS.get(resolved)
    if cached is not None:
        return cached

    with _LOCK:
        cached = _KERNELS.get(resolved)
        if cached is not None:
            return cached
        mod: KernelOps = _load_npu_kernels() if resolved == "npu" else _load_cuda_kernels()  # type: ignore[assignment]
        _KERNELS[resolved] = mod
        return mod


def _resolve_device_type(device_type: str | None) -> str:
    if device_type is not None:
        if device_type not in ACCELERATOR_TYPES:
            raise ValueError(f"unsupported kernel device_type {device_type!r}")
        return device_type
    active = infer_active_device()
    return active.type if active is not None else "cuda"


def _kernel_cache_dir() -> Path:
    cache_env = os.environ.get("RIVUS_KERNEL_CACHE_DIR", "").strip()
    cache_dir = Path(cache_env) if cache_env else (Path.home() / ".cache" / "rivus")
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


@contextlib.contextmanager
def _jit_build_lock(lock_path: Path):
    with open(lock_path, "a+b") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        yield


def _load_cuda_kernels() -> ModuleType:
    try:
        return importlib.import_module("rivus._kernels")
    except ImportError as exc:
        src = _cuda_source_path()
        if src is None:
            raise ImportError(
                "rivus._kernels extension is not installed and src/kernels/cuda/kv_ops.cu "
                "was not found for JIT compilation"
            ) from exc

    from torch.utils.cpp_extension import load

    # Serialize concurrent multi-rank JIT builds so sibling ranks never import a half-built .so.
    with _jit_build_lock(_kernel_cache_dir() / ".lock_kernels_cuda"):
        return load(
            name="rivus_kernels_jit",
            sources=[str(src)],
            extra_cflags=["-O3", "-std=c++20"],
            extra_cuda_cflags=["-O3", "-std=c++20"],
            verbose=False,
        )


def _load_npu_kernels() -> _NpuKernelModule:
    so_path = _find_or_build_npu_so()
    return _NpuKernelModule(so_path)


def _ascend_roots() -> list[str]:
    roots: list[str] = []
    for env_key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        val = os.environ.get(env_key, "").strip()
        if val:
            roots.append(val)
    roots.extend(_ASCEND_SEARCH_ROOTS)
    return roots


def _aot_npu_so_path() -> Path:
    return Path(__file__).resolve().parent / "_kernels_npu.so"


def _find_or_build_npu_so() -> Path:
    env_override = os.environ.get("RIVUS_NPU_KERNELS_SO", "").strip()
    if env_override:
        p = Path(env_override)
        if not p.is_file():
            raise ImportError(f"RIVUS_NPU_KERNELS_SO does not exist: {p}")
        return p

    aot_so = _aot_npu_so_path()
    if aot_so.is_file():
        return aot_so

    src = _ascend_source_path()
    bisheng = _find_bisheng()
    if src is None or bisheng is None:
        raise ImportError(
            "Ascend NPU device kernels (_kernels_npu.so) are not installed and "
            "src/kernels/ascend/kv_ops.cpp + bisheng compiler were not found for JIT compilation"
        )
    return _jit_compile_npu_so(src, bisheng)


def _find_bisheng() -> str | None:
    found = shutil.which("bisheng")
    if found:
        return found
    for root in _ascend_roots():
        for rel in ("bin/bisheng", "compiler/ccec_compiler/bin/bisheng"):
            cand = Path(root) / rel
            if cand.is_file():
                return str(cand)
    return None


def _jit_compile_npu_so(src: Path, bisheng: str) -> Path:
    arch = os.environ.get("RIVUS_ASCEND_NPU_ARCH", _DEFAULT_NPU_ARCH).strip() or _DEFAULT_NPU_ARCH
    compile_flags = ["-x", "asc", f"--npu-arch={arch}", "-O3", "-shared", "-fPIC"]

    bisheng_real = Path(bisheng).resolve()
    try:
        bisheng_stat = bisheng_real.stat()
        compiler_sig = f"{bisheng_real}:{bisheng_stat.st_size}:{bisheng_stat.st_mtime_ns}"
    except OSError:
        compiler_sig = str(bisheng_real)

    hasher = hashlib.sha256()
    hasher.update(src.read_bytes())
    hasher.update(b"\0")
    hasher.update(compiler_sig.encode())
    hasher.update(b"\0")
    hasher.update(" ".join(compile_flags).encode())
    cache_key = hasher.hexdigest()[:16]

    cache_dir = _kernel_cache_dir()
    target_so = cache_dir / f"_kernels_npu_{arch}_{cache_key}.so"
    if target_so.is_file():
        return target_so

    # Serialize concurrent multi-rank JIT builds via flock and publish atomically via os.replace.
    with _jit_build_lock(cache_dir / f".lock_kernels_npu_{arch}_{cache_key}"):
        if target_so.is_file():
            return target_so

        fd, tmp_name = tempfile.mkstemp(prefix=".tmp_kernels_npu_", suffix=".so", dir=cache_dir)
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            cmd = [bisheng, *compile_flags, str(src), "-o", str(tmp_path)]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"bisheng failed compiling {src} (rc={proc.returncode}):\n"
                    f"{proc.stdout}{proc.stderr}"
                )
            os.replace(tmp_path, target_so)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
    return target_so


def _cuda_source_path() -> Path | None:
    candidate = Path(__file__).resolve().parents[2] / "src" / "kernels" / "cuda" / "kv_ops.cu"
    return candidate if candidate.is_file() else None


def _ascend_source_path() -> Path | None:
    candidate = Path(__file__).resolve().parents[2] / "src" / "kernels" / "ascend" / "kv_ops.cpp"
    return candidate if candidate.is_file() else None


def _is_pointer_dtype(dtype: torch.dtype) -> bool:
    return dtype in (torch.int64, torch.uint64)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


class _NpuKernelModule:
    """Thin ctypes adapter implementing ``rivus._kernels`` plus Ascend doorbell/credit ops."""

    def __init__(self, so_path: Path) -> None:
        self._so_path = so_path
        self._lib = ctypes.CDLL(str(so_path))
        self._bind_symbols()
        self._npu: Any = None
        self._state_lock = threading.Lock()
        self._acl: ctypes.CDLL | None = None
        self._acl_get_last_error: Any = None
        self._aiv_cores: dict[int, int] = {}
        self._signal_buffers: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._signal_stream_slots: dict[tuple[int, int], int] = {}
        self._signal_next_slot: dict[int, int] = {}

    def gather_paged_to_contiguous(
        self,
        src_buf_ptrs: torch.Tensor,
        src_page_ids: torch.Tensor,
        dst_contiguous: torch.Tensor,
        full_page_bytes: int,
        shard_index: int = 0,
    ) -> None:
        _check(
            dst_contiguous.device.type == "npu" and dst_contiguous.is_contiguous(),
            "dst_contiguous must be a contiguous NPU tensor",
        )
        _check(
            dst_contiguous.dtype == torch.uint8 and dst_contiguous.dim() == 3,
            "dst_contiguous must be a 3D uint8 tensor [num_pages, num_layers, shard_bytes]",
        )
        _check(
            dst_contiguous.data_ptr() % _VEC16_ALIGN_BYTES == 0,
            "dst_contiguous data pointer must be 16-byte aligned",
        )
        num_pages, num_layers, shard_bytes = dst_contiguous.shape
        device = dst_contiguous.device

        _check(
            src_buf_ptrs.device == device
            and src_buf_ptrs.is_contiguous()
            and src_buf_ptrs.dim() == 1
            and _is_pointer_dtype(src_buf_ptrs.dtype)
            and src_buf_ptrs.size(0) == num_layers,
            "src_buf_ptrs must be a 1D int64/uint64 NPU tensor of length num_layers on the same "
            "device",
        )
        _check(
            src_page_ids.device == device
            and src_page_ids.is_contiguous()
            and src_page_ids.dim() == 1
            and src_page_ids.dtype == torch.int64
            and src_page_ids.size(0) == num_pages,
            "src_page_ids must be a 1D int64 NPU tensor of length num_pages on the same device",
        )
        _check(
            full_page_bytes > 0 and full_page_bytes % _VEC16_ALIGN_BYTES == 0,
            "full_page_bytes must be a positive multiple of 16",
        )
        _check(
            shard_bytes > 0 and shard_bytes % _VEC16_ALIGN_BYTES == 0,
            "shard_bytes must be a positive multiple of 16",
        )
        _check(
            num_layers > 0 and 0 <= shard_index <= _UINT64_MAX,
            "num_layers must be positive and shard_index must fit in uint64",
        )
        if num_pages == 0:
            return

        with self._device_context(device):
            stream_ptr = self._resolve_stream(device, None)
            block_dim = min(_DEFAULT_NPU_BLOCK_QUOTA, num_pages * num_layers)
            self._lib.rivus_ascend_gather_paged_to_contiguous(
                stream_ptr,
                block_dim,
                src_buf_ptrs.data_ptr(),
                src_page_ids.data_ptr(),
                dst_contiguous.data_ptr(),
                num_pages,
                num_layers,
                full_page_bytes,
                shard_bytes,
                shard_index,
            )
            self._check_launch_error("gather_paged_to_contiguous")

    def scatter_contiguous_to_paged(
        self,
        dst_buf_ptrs: torch.Tensor,
        dst_page_ids: torch.Tensor,
        src_contiguous: torch.Tensor,
        full_page_bytes: int,
    ) -> None:
        _check(src_contiguous.device.type == "npu", "src_contiguous must be an NPU tensor")
        _check(
            src_contiguous.dtype == torch.uint8 and src_contiguous.dim() == 4,
            "src_contiguous must be a 4D uint8 tensor [num_shards, num_pages, num_layers, "
            "shard_bytes]",
        )
        _check(
            src_contiguous.data_ptr() % _VEC16_ALIGN_BYTES == 0,
            "src_contiguous data pointer must be 16-byte aligned",
        )
        num_shards, num_pages, num_layers, shard_bytes = src_contiguous.shape
        rank_stride_bytes = src_contiguous.stride(0)
        device = src_contiguous.device

        _check(
            dst_buf_ptrs.device == device
            and dst_buf_ptrs.is_contiguous()
            and dst_buf_ptrs.dim() == 1
            and _is_pointer_dtype(dst_buf_ptrs.dtype)
            and dst_buf_ptrs.size(0) == num_layers,
            "dst_buf_ptrs must be a 1D int64/uint64 NPU tensor of length num_layers on the same "
            "device",
        )
        _check(
            dst_page_ids.device == device
            and dst_page_ids.is_contiguous()
            and dst_page_ids.dim() == 1
            and dst_page_ids.dtype == torch.int64
            and dst_page_ids.size(0) == num_pages,
            "dst_page_ids must be a 1D int64 NPU tensor of length num_pages on the same device",
        )
        _check(
            full_page_bytes > 0 and full_page_bytes % _VEC16_ALIGN_BYTES == 0,
            "full_page_bytes must be a positive multiple of 16",
        )
        _check(
            shard_bytes > 0 and shard_bytes % _VEC16_ALIGN_BYTES == 0,
            "shard_bytes must be a positive multiple of 16",
        )
        _check(
            num_layers > 0 and num_shards > 0 and num_shards * shard_bytes >= full_page_bytes,
            "num_shards * shard_bytes must cover full_page_bytes",
        )
        _check(
            src_contiguous.stride(3) == 1
            and src_contiguous.stride(2) == shard_bytes
            and src_contiguous.stride(1) == num_layers * shard_bytes
            and rank_stride_bytes >= num_pages * num_layers * shard_bytes
            and rank_stride_bytes % _VEC16_ALIGN_BYTES == 0,
            "src_contiguous must be contiguous within each shard with a 16-byte aligned rank "
            "stride",
        )
        if num_pages == 0:
            return

        with self._device_context(device):
            stream_ptr = self._resolve_stream(device, None)
            block_dim = min(_DEFAULT_NPU_BLOCK_QUOTA, num_pages * num_layers * num_shards)
            self._lib.rivus_ascend_scatter_contiguous_to_paged(
                stream_ptr,
                block_dim,
                dst_buf_ptrs.data_ptr(),
                dst_page_ids.data_ptr(),
                src_contiguous.data_ptr(),
                num_shards,
                num_pages,
                num_layers,
                full_page_bytes,
                shard_bytes,
                rank_stride_bytes,
            )
            self._check_launch_error("scatter_contiguous_to_paged")

    def scatter_strided_to_paged(
        self,
        src_page_ptrs: torch.Tensor,
        dst_index_tables: torch.Tensor,
        region_meta: torch.Tensor,
        page_tokens: int,
        block_quota: int = 32,
        num_shards: int = 1,
        rank_stride_bytes: int = 0,
        abort_flag: torch.Tensor | int | None = None,
        contig_flag: torch.Tensor | int | None = None,
    ) -> None:
        _check(
            src_page_ptrs.device.type == "npu"
            and src_page_ptrs.is_contiguous()
            and src_page_ptrs.dim() == 2
            and _is_pointer_dtype(src_page_ptrs.dtype),
            "src_page_ptrs must be a 2D contiguous int64/uint64 NPU tensor [num_pages, "
            "num_regions]",
        )
        num_pages, num_regions = src_page_ptrs.shape
        device = src_page_ptrs.device
        meta_regions = self._validate_scatter_tables(dst_index_tables, region_meta, device)
        _check(
            meta_regions == num_regions
            and page_tokens > 0
            and block_quota > 0
            and num_shards > 0
            and (
                num_shards == 1
                or (rank_stride_bytes > 0 and rank_stride_bytes % _VEC8_ALIGN_BYTES == 0)
            ),
            "invalid scatter_strided_to_paged dimensions or shard configuration",
        )
        abort_ptr = self._resolve_flag_ptr(abort_flag, device, "abort_flag")
        contig_ptr = self._resolve_flag_ptr(contig_flag, device, "contig_flag")
        if num_pages == 0:
            return

        with self._device_context(device):
            stream_ptr = self._resolve_stream(device, None)
            block_dim = max(
                1, min(block_quota, num_pages * num_regions, self._max_aiv_cores(device))
            )
            self._lib.rivus_ascend_scatter_strided_to_paged(
                stream_ptr,
                block_dim,
                src_page_ptrs.data_ptr(),
                dst_index_tables.data_ptr(),
                region_meta.data_ptr(),
                num_pages,
                num_regions,
                page_tokens,
                num_shards,
                rank_stride_bytes,
                abort_ptr,
                contig_ptr,
            )
            self._check_launch_error("scatter_strided_to_paged")

    def check_contiguous(
        self,
        dst_index_tables: torch.Tensor,
        region_geometry: torch.Tensor,
        num_pages_max: int,
        page_tokens: int,
        contig_flag: torch.Tensor | int,
        stream: int | None = None,
    ) -> None:
        device = dst_index_tables.device
        _check(device.type == "npu", "dst_index_tables must be an NPU tensor")
        num_regions = self._validate_scatter_tables(
            dst_index_tables, region_geometry, device, meta_name="region_geometry"
        )
        _check(
            num_pages_max >= 0 and page_tokens > 0,
            "invalid check_contiguous dimensions",
        )
        contig_ptr = self._resolve_flag_ptr(contig_flag, device, "contig_flag")
        _check(contig_ptr != 0, "contig_flag must be non-null")

        with self._device_context(device):
            stream_ptr = self._resolve_stream(device, stream)
            self._lib.rivus_ascend_check_contiguous(
                stream_ptr,
                dst_index_tables.data_ptr(),
                region_geometry.data_ptr(),
                num_pages_max,
                num_regions,
                page_tokens,
                contig_ptr,
            )
            self._check_launch_error("check_contiguous")

    def wait_scatter_credit(
        self,
        doorbell: torch.Tensor,
        flag_stride_u64: int,
        num_sources: int,
        layer: int,
        credit_offset_u64: int,
        write_credit: bool,
        src_page_ptrs: torch.Tensor | None,
        dst_index_tables: torch.Tensor,
        region_meta: torch.Tensor,
        page_tokens: int,
        block_quota: int = 32,
        *,
        abort_flag: torch.Tensor | int | None = None,
        contig_flag: torch.Tensor | int | None = None,
        stream: int | None = None,
    ) -> None:
        gm_base, device, numel = self._resolve_u64_buffer(
            doorbell, _DOORBELL_ALIGN_BYTES, "doorbell"
        )
        num_regions = self._validate_scatter_tables(dst_index_tables, region_meta, device)
        _check(
            flag_stride_u64 > 0
            and flag_stride_u64 % _DOORBELL_ALIGN_U64 == 0
            and num_sources >= 0
            and layer >= 0
            and credit_offset_u64 >= 0
            and page_tokens > 0
            and block_quota > 0,
            "invalid wait_scatter_credit parameters",
        )
        if num_sources > 0 and numel is not None:
            aligned_end = (layer & ~(_DOORBELL_ALIGN_U64 - 1)) + _DOORBELL_ALIGN_U64
            max_wait = (num_sources - 1) * flag_stride_u64 + aligned_end
            _check(max_wait <= numel, "wait_scatter_credit doorbell slot out of bounds")
            if write_credit:
                max_cred = (num_sources - 1) * flag_stride_u64 + credit_offset_u64
                _check(max_cred < numel, "wait_scatter_credit credit slot out of bounds")

        if src_page_ptrs is not None:
            _check(
                src_page_ptrs.device == device
                and src_page_ptrs.is_contiguous()
                and src_page_ptrs.dim() == 2
                and _is_pointer_dtype(src_page_ptrs.dtype)
                and src_page_ptrs.size(1) == num_regions,
                "src_page_ptrs must be a 2D contiguous int64/uint64 NPU tensor [num_pages, "
                "num_regions] on the same device",
            )
            num_pages_max = src_page_ptrs.size(0)
            src_ptr = src_page_ptrs.data_ptr()
            # AscendC::SyncAll() deadlocks if block_dim exceeds physical AIV cores.
            block_dim = max(
                1, min(block_quota, num_pages_max * num_regions, self._max_aiv_cores(device))
            )
        else:
            num_pages_max = 0
            src_ptr = 0
            block_dim = 1

        abort_ptr = self._resolve_flag_ptr(abort_flag, device, "abort_flag")
        contig_ptr = self._resolve_flag_ptr(contig_flag, device, "contig_flag")

        with self._device_context(device):
            stream_ptr = self._resolve_stream(device, stream)
            self._lib.rivus_ascend_wait_scatter_credit(
                stream_ptr,
                block_dim,
                gm_base,
                flag_stride_u64,
                num_sources,
                layer,
                credit_offset_u64,
                1 if write_credit else 0,
                src_ptr,
                dst_index_tables.data_ptr(),
                region_meta.data_ptr(),
                num_pages_max,
                num_regions,
                page_tokens,
                abort_ptr,
                contig_ptr,
            )
            self._check_launch_error("wait_scatter_credit")

    def signal_layer_pd_transfer_ready(
        self,
        host_progress: torch.Tensor,
        layer_id: int,
        stream: int | None = None,
    ) -> None:
        _check(
            host_progress.device.type == "cpu"
            and host_progress.is_contiguous()
            and host_progress.dtype == torch.int32
            and host_progress.numel() == 1
            and host_progress.is_pinned(),
            "host_progress must be a 1-element contiguous pinned CPU int32 tensor",
        )
        _check(0 < layer_id <= _INT32_MAX, "layer_id must fit in a positive int32")

        active = infer_active_device()
        device = active if active is not None and active.type == "npu" else torch.device("npu", 0)
        tbl, scratch = self._get_signal_buffers(device)

        with self._device_context(device):
            stream_ptr = self._resolve_stream(device, stream)
            if layer_id < _SIGNAL_TABLE_SIZE:
                src_ptr = tbl.data_ptr() + layer_id * _SIGNAL_ELEM_BYTES
            else:
                src_ptr = self._get_signal_scratch_ptr(device, stream_ptr, scratch)
                self._lib.rivus_ascend_write_u32(stream_ptr, src_ptr, layer_id)
                self._check_launch_error("signal_layer_pd_transfer_ready(write_u32)")

            rc = self._get_acl().aclrtMemcpyAsync(
                host_progress.data_ptr(),
                _SIGNAL_ELEM_BYTES,
                src_ptr,
                _SIGNAL_ELEM_BYTES,
                _ACL_MEMCPY_DEVICE_TO_HOST,
                stream_ptr,
            )
            _check(rc == 0, f"aclrtMemcpyAsync(D2H signal) failed with code {rc}")

    def alloc_doorbell_u64(self, numel: int, device_index: int) -> torch.Tensor:
        _check(numel > 0, "numel must be positive")
        _check(device_index >= 0, "device_index must be non-negative")
        dev = torch.device("npu", device_index)
        with self._device_context(dev):
            return torch.zeros(numel, dtype=torch.int64, device=dev)

    def wait_doorbell(
        self,
        doorbell: torch.Tensor | int,
        slot_idx: int,
        target: int,
        stream: int | None = None,
        abort_flag: torch.Tensor | int | None = None,
    ) -> None:
        gm_base, device, numel = self._resolve_u64_buffer(
            doorbell, _DOORBELL_ALIGN_BYTES, "doorbell"
        )
        _check(0 <= slot_idx <= _UINT64_MAX, "slot_idx must fit in uint64")
        if numel is not None:
            # Kernel reads a 32-byte aligned block at (slot_idx & ~(_DOORBELL_ALIGN_U64 - 1)).
            block_end = (slot_idx & ~(_DOORBELL_ALIGN_U64 - 1)) + _DOORBELL_ALIGN_U64
            _check(
                slot_idx < numel and block_end <= numel,
                f"slot_idx {slot_idx} requires 32B-aligned block ending at "
                f"{block_end} <= doorbell.numel() ({numel})",
            )
        _check(0 < target <= _UINT64_MAX, "target must be a positive uint64")
        abort_ptr = self._resolve_flag_ptr(abort_flag, device, "abort_flag")

        with self._device_context(device):
            stream_ptr = self._resolve_stream(device, stream)
            self._lib.rivus_ascend_wait_doorbell(stream_ptr, gm_base, slot_idx, target, abort_ptr)
            self._check_launch_error("wait_doorbell")

    def write_u64_strided(
        self,
        dst: torch.Tensor | int,
        stride_u64: int,
        offset_u64: int,
        count: int,
        value: int,
        stream: int | None = None,
        abort_flag: torch.Tensor | int | None = None,
        abort_value: int | None = None,
    ) -> None:
        _check(0 <= count <= _UINT64_MAX, "count must fit in uint64")
        _check(0 <= stride_u64 <= _UINT64_MAX, "stride_u64 must fit in uint64")
        _check(0 <= offset_u64 <= _UINT64_MAX, "offset_u64 must fit in uint64")
        _check(0 <= value <= _UINT64_MAX, "value must fit in uint64")
        if abort_value is not None:
            _check(0 <= abort_value <= _UINT64_MAX, "abort_value must fit in uint64")
        if count == 0:
            return
        _check(count == 1 or stride_u64 > 0, "stride_u64 must be positive when count > 1")
        gm_base, device, numel = self._resolve_u64_buffer(dst, _VEC8_ALIGN_BYTES, "dst")
        max_idx = (count - 1) * stride_u64 + offset_u64
        _check(max_idx <= _UINT64_MAX // 8, "strided uint64 byte offset overflows uint64")
        if numel is not None:
            _check(
                max_idx < numel,
                f"strided offset {max_idx} exceeds dst.numel() ({numel})",
            )
        abort_ptr = self._resolve_flag_ptr(abort_flag, device, "abort_flag")

        with self._device_context(device):
            stream_ptr = self._resolve_stream(device, stream)
            self._lib.rivus_ascend_write_u64_strided(
                stream_ptr,
                gm_base,
                stride_u64,
                offset_u64,
                count,
                value,
                abort_ptr,
                1 if abort_value is not None else 0,
                int(abort_value) if abort_value is not None else 0,
            )
            self._check_launch_error("write_u64_strided")

    @staticmethod
    def _resolve_u64_buffer(
        buf: torch.Tensor | int, align_bytes: int, name: str
    ) -> tuple[int, torch.device, int | None]:
        if isinstance(buf, torch.Tensor):
            _check(
                buf.device.type == "npu"
                and buf.is_contiguous()
                and _is_pointer_dtype(buf.dtype),
                f"{name} must be a contiguous int64/uint64 NPU tensor",
            )
            gm_base = buf.data_ptr()
            device = buf.device
            numel: int | None = buf.numel()
        else:
            gm_base = int(buf)
            active = infer_active_device()
            device = (
                active if active is not None and active.type == "npu" else torch.device("npu", 0)
            )
            numel = None
        _check(
            gm_base != 0 and gm_base % align_bytes == 0,
            f"{name} base pointer must be non-zero and {align_bytes}-byte aligned",
        )
        return gm_base, device, numel

    @staticmethod
    def _validate_scatter_tables(
        dst_index_tables: torch.Tensor,
        region_meta: torch.Tensor,
        device: torch.device,
        *,
        meta_name: str = "region_meta",
    ) -> int:
        _check(
            dst_index_tables.device == device
            and dst_index_tables.is_contiguous()
            and dst_index_tables.dim() == 2
            and dst_index_tables.dtype == torch.int64
            and dst_index_tables.size(0) > 0
            and dst_index_tables.size(1) == 2,
            "dst_index_tables must be a non-empty 2D contiguous int64 NPU tensor [num_regions, 2]",
        )
        num_regions = int(dst_index_tables.size(0))
        _check(
            region_meta.device == device
            and region_meta.is_contiguous()
            and region_meta.dim() == 2
            and region_meta.dtype == torch.int64
            and region_meta.size(0) == num_regions
            and region_meta.size(1) == 5,
            f"{meta_name} must be a 2D contiguous int64 NPU tensor [num_regions, 5] "
            "on the same device",
        )
        return num_regions

    @staticmethod
    def _resolve_flag_ptr(
        flag: torch.Tensor | int | None, expected_device: torch.device, name: str
    ) -> int:
        if flag is None:
            return 0
        if isinstance(flag, torch.Tensor):
            _check(
                flag.device == expected_device
                and flag.is_contiguous()
                and _is_pointer_dtype(flag.dtype)
                and flag.numel() >= _DOORBELL_ALIGN_U64,
                f"{name} must be a contiguous int64/uint64 NPU tensor of at least "
                f"{_DOORBELL_ALIGN_U64} elements on the same device",
            )
            ptr = flag.data_ptr()
        else:
            ptr = int(flag)
        _check(
            ptr != 0 and ptr % _DOORBELL_ALIGN_BYTES == 0,
            f"{name} pointer must be non-zero and {_DOORBELL_ALIGN_BYTES}-byte aligned",
        )
        return ptr

    def _bind_symbols(self) -> None:
        self._lib.rivus_ascend_gather_paged_to_contiguous.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
        ]
        self._lib.rivus_ascend_scatter_contiguous_to_paged.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
        ]
        self._lib.rivus_ascend_scatter_strided_to_paged.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self._lib.rivus_ascend_check_contiguous.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_void_p,
        ]
        self._lib.rivus_ascend_wait_scatter_credit.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint8,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self._lib.rivus_ascend_wait_doorbell.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_void_p,
        ]
        self._lib.rivus_ascend_write_u32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        self._lib.rivus_ascend_write_u64_strided.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_uint8,
            ctypes.c_uint64,
        ]

    def _npu_module(self, device: torch.device) -> Any:
        if self._npu is None:
            self._npu = device_module(device)
        return self._npu

    def _max_aiv_cores(self, device: torch.device) -> int:
        idx = int(device.index) if device.index is not None else 0
        with self._state_lock:
            cached = self._aiv_cores.get(idx)
            if cached is not None:
                return cached
        # Prefer vector_core_num first; fall back to 1 (never 64) so SyncAll() cannot deadlock.
        cores = 1
        try:
            props = self._npu_module(device).get_device_properties(device)
            for attr in ("vector_core_num", "multi_processor_count", "cube_core_num"):
                val = getattr(props, attr, 0)
                if val and int(val) > 0:
                    cores = int(val)
                    break
        except Exception:
            cores = 1
        with self._state_lock:
            self._aiv_cores[idx] = cores
        return cores

    def _device_context(self, device: torch.device) -> Any:
        mod = self._npu_module(device)
        idx = int(device.index) if device.index is not None else 0
        if mod.current_device() == idx:
            return contextlib.nullcontext()
        return mod.device(device)

    def _resolve_stream(self, device: torch.device, stream: int | None) -> int:
        if stream is not None:
            return int(stream)
        return stream_handle(self._npu_module(device).current_stream(device))

    def _get_acl(self) -> ctypes.CDLL:
        acl = self._acl
        if acl is not None:
            return acl
        with self._state_lock:
            acl = self._acl
            if acl is not None:
                return acl
            acl = self._load_acl_cdll()
            acl.aclrtMemcpyAsync.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_void_p,
            ]
            acl.aclrtMemcpyAsync.restype = ctypes.c_int
            get_last_err = getattr(acl, "aclrtGetLastError", None)
            if get_last_err is not None:
                get_last_err.argtypes = [ctypes.c_int]
                get_last_err.restype = ctypes.c_int
                self._acl_get_last_error = get_last_err
            self._acl = acl
            return acl

    @staticmethod
    def _load_acl_cdll() -> ctypes.CDLL:
        try:
            return ctypes.CDLL("libascendcl.so")
        except OSError:
            for root in _ascend_roots():
                for rel in (
                    "lib64/libascendcl.so",
                    "aarch64-linux/lib64/libascendcl.so",
                    "x86_64-linux/lib64/libascendcl.so",
                    "runtime/lib64/libascendcl.so",
                ):
                    cand = Path(root) / rel
                    if cand.is_file():
                        return ctypes.CDLL(str(cand))
            raise

    def _check_launch_error(self, op_name: str) -> None:
        if self._acl is None:
            self._get_acl()
        fn = self._acl_get_last_error
        if fn is None:
            return
        rc = fn(_ACL_RT_THREAD_LEVEL)
        _check(rc == 0, f"{op_name} launch failed with ACL error {rc}")

    def _get_signal_buffers(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        idx = int(device.index) if device.index is not None else 0
        pair = self._signal_buffers.get(idx)
        if pair is not None:
            return pair
        with self._state_lock:
            pair = self._signal_buffers.get(idx)
            if pair is not None:
                return pair
            mod = self._npu_module(device)
            with self._device_context(device):
                tbl = torch.arange(_SIGNAL_TABLE_SIZE, dtype=torch.int32, device=device)
                scratch = torch.zeros(
                    (_SIGNAL_SCRATCH_SLOTS, _SIGNAL_SCRATCH_STRIDE_ELEMS),
                    dtype=torch.int32,
                    device=device,
                )
                # Synchronize only the initialization stream so another stream blocked in
                # wait_doorbell cannot deadlock on a device-wide synchronize().
                mod.current_stream(device).synchronize()
            pair = (tbl, scratch)
            self._signal_buffers[idx] = pair
            return pair

    def _get_signal_scratch_ptr(
        self, device: torch.device, stream_ptr: int, scratch: torch.Tensor
    ) -> int:
        idx = int(device.index) if device.index is not None else 0
        key = (idx, stream_ptr)
        slot = self._signal_stream_slots.get(key)
        if slot is None:
            with self._state_lock:
                slot = self._signal_stream_slots.get(key)
                if slot is None:
                    nxt = self._signal_next_slot.get(idx, 0)
                    slot = nxt % _SIGNAL_SCRATCH_SLOTS
                    self._signal_next_slot[idx] = nxt + 1
                    self._signal_stream_slots[key] = slot
        return scratch.data_ptr() + slot * _SIGNAL_SCRATCH_STRIDE_ELEMS * _SIGNAL_ELEM_BYTES
