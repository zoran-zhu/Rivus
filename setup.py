"""Optional device kernel extension build hook for ``rivus._kernels`` / ``_kernels_npu.so``.

Package metadata lives in ``pyproject.toml``. Editable installs (``pip install -e .``)
compile ``src/kernels/cuda/kv_ops.cu`` (CUDA) or ``src/kernels/ascend/kv_ops.cpp`` (Ascend NPU)
lazily on first use. For non-editable installs or pre-built kernels, set ``RIVUS_BUILD_KERNELS=1``
(or ``RIVUS_BUILD_ASCEND_KERNELS=1`` on Ascend with optional ``RIVUS_ASCEND_NPU_ARCH=dav-3510``)
or run ``python setup.py build_ext`` to build AOT.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext as _setuptools_build_ext

_DEFAULT_NPU_ARCH = "dav-3510"

_BUILD_KERNELS = os.environ.get("RIVUS_BUILD_KERNELS", "").lower() in ("1", "true", "yes") or (
    len(sys.argv) > 1 and sys.argv[1] == "build_ext"
)
_BUILD_ASCEND_KERNELS = os.environ.get("RIVUS_BUILD_ASCEND_KERNELS", "").lower() in (
    "1",
    "true",
    "yes",
)


def _find_bisheng() -> str | None:
    found = shutil.which("bisheng")
    if found:
        return found
    for root in (
        os.environ.get("ASCEND_HOME_PATH", "").strip(),
        os.environ.get("ASCEND_TOOLKIT_HOME", "").strip(),
        "/usr/local/Ascend/cann",
        "/usr/local/Ascend/ascend-toolkit/latest",
        "/home/Ascend/cann/latest",
        "/home/Ascend/cann",
    ):
        if not root:
            continue
        for rel in ("bin/bisheng", "compiler/ccec_compiler/bin/bisheng"):
            cand = Path(root) / rel
            if cand.is_file():
                return str(cand)
    return None


class _AscendBuildExt(_setuptools_build_ext):
    def get_ext_filename(self, ext_name: str) -> str:
        if ext_name == "_kernels_npu":
            return "_kernels_npu.so"
        if ext_name == "rivus._kernels_npu":
            return os.path.join("rivus", "_kernels_npu.so")
        return super().get_ext_filename(ext_name)

    def build_extension(self, ext: Extension) -> None:
        if ext.name != "rivus._kernels_npu":
            super().build_extension(ext)
            return
        bisheng = _find_bisheng()
        if bisheng is None:
            raise RuntimeError("Ascend kernel build requires CANN bisheng compiler in PATH")
        arch = (
            os.environ.get("RIVUS_ASCEND_NPU_ARCH", _DEFAULT_NPU_ARCH).strip() or _DEFAULT_NPU_ARCH
        )
        src = Path(__file__).resolve().parent / ext.sources[0]
        out_so = Path(self.get_ext_fullpath(ext.name))
        out_so.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                bisheng,
                "-x",
                "asc",
                f"--npu-arch={arch}",
                "-O3",
                "-shared",
                "-fPIC",
                str(src),
                "-o",
                str(out_so),
            ],
            check=True,
        )


ext_modules = []
cmdclass = {}
if _BUILD_ASCEND_KERNELS or (_BUILD_KERNELS and _find_bisheng() is not None):
    ext_modules = [
        Extension(
            name="rivus._kernels_npu",
            sources=["src/kernels/ascend/kv_ops.cpp"],
        )
    ]
    cmdclass = {"build_ext": _AscendBuildExt}
elif _BUILD_KERNELS:
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    ext_modules = [
        CUDAExtension(
            name="rivus._kernels",
            sources=["src/kernels/cuda/kv_ops.cu"],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++20"],
                "nvcc": ["-O3", "-std=c++20"],
            },
        )
    ]
    cmdclass = {"build_ext": BuildExtension}

setup(ext_modules=ext_modules, cmdclass=cmdclass)
