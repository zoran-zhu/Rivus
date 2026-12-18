"""Optional CUDA extension build hook for ``rivus._kernels``.

Package metadata lives in ``pyproject.toml``. By default ``pip install .``
installs the pure-Python package cleanly (with automatic JIT fallback for
``csrc/kv_ops.cu``). Set ``RIVUS_BUILD_KERNELS=1`` or run
``python setup.py build_ext`` to pre-build ``rivus._kernels`` AOT.
"""

import os
import sys

from setuptools import setup

_BUILD_KERNELS = os.environ.get("RIVUS_BUILD_KERNELS", "").lower() in ("1", "true", "yes") or (
    len(sys.argv) > 1 and sys.argv[1] == "build_ext"
)

ext_modules = []
cmdclass = {}
if _BUILD_KERNELS:
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    ext_modules = [
        CUDAExtension(
            name="rivus._kernels",
            sources=["csrc/kv_ops.cu"],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++20"],
                "nvcc": ["-O3", "-std=c++20"],
            },
        )
    ]
    cmdclass = {"build_ext": BuildExtension}

setup(ext_modules=ext_modules, cmdclass=cmdclass)
