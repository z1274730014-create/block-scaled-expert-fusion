"""Compile against the author SM120 implementation used by the official service."""
import os
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


root = Path(__file__).resolve().parent
csrc = Path(os.environ["MOESQ_ROOT"]).resolve() / "csrc"
cutlass = Path(os.environ["CUTLASS_DIR"]).resolve()
flags = ["-O3", "-std=c++17", "-DPAIRED_NVFP4_SM=120", "-DPAIRED_NVFP4_ENABLE_SM120=1"]
stage = os.environ.get("SPARSE_GATE_STAGE") == "1"
module_name = "sparse_gate_stage" if stage else "sparse_gate_quant"
source = "stage_interleave.cu" if stage else "sparse_gate_quant.cu"
setup(
    name=module_name,
    version="1.0",
    packages=[],
    ext_modules=[CUDAExtension(
        module_name + "_cuda",
        [str(root / source)],
        include_dirs=[
            str(csrc / "cutlass_overrides"), str(cutlass / "include"),
            str(cutlass / "tools" / "util" / "include"), str(csrc),
        ],
        extra_compile_args={
            "cxx": flags,
            "nvcc": flags + [
                "-gencode=arch=compute_120a,code=sm_120a",
                "--expt-relaxed-constexpr", "--expt-extended-lambda", "-lineinfo",
            ],
        },
    )],
    cmdclass={"build_ext": BuildExtension},
)
