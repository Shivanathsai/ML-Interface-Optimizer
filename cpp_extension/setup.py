"""
setup.py — Build PyTorch C++ / CUDA extension
Run: python cpp_extension/setup.py install
  or: pip install -e cpp_extension/
"""

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CppExtension
import torch

# Build CUDA extension if GPU available, else CPU-only C++ extension
if torch.cuda.is_available():
    ext = CUDAExtension(
        name="fused_ops",
        sources=[
            "cpp_extension/fused_ops.cpp",
            "cpp_extension/fused_ops.cu",
        ],
        extra_compile_args={
            "cxx": ["-O3", "-march=native"],
            "nvcc": [
                "-O3",
                "--use_fast_math",
                "-gencode=arch=compute_80,code=sm_80",   # Ampere (A100)
                "-gencode=arch=compute_86,code=sm_86",   # RTX 3090
                "-gencode=arch=compute_89,code=sm_89",   # RTX 4090
            ],
        },
    )
    print("Building CUDA extension (fused_relu_layernorm on GPU)")
else:
    ext = CppExtension(
        name="fused_ops",
        sources=["cpp_extension/fused_ops.cpp"],
        extra_compile_args={"cxx": ["-O3", "-march=native"]},
    )
    print("CUDA not found — building CPU-only C++ extension")

setup(
    name="fused_ops",
    version="0.1.0",
    description="Fused ReLU + LayerNorm CUDA/CPU kernel for PyTorch",
    ext_modules=[ext],
    cmdclass={"build_ext": BuildExtension},
)
