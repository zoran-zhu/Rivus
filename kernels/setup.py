from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT = Path(__file__).resolve().parent

setup(
    name="rivus-kernels",
    version="0.1.0",
    description="Rivus layer-agnostic CUDA KV cache memory and signaling primitives",
    ext_modules=[
        CUDAExtension(
            name="rivus._kernels",
            sources=[str(ROOT / "csrc" / "kv_ops.cu")],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++20"],
                "nvcc": ["-O3", "-std=c++20"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
