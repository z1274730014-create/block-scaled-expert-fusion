"""Build the dual-scale SM120 grouped sparse W13 library without modifying its pinned dependencies."""
import os
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

root = Path(__file__).resolve().parent
csrc = Path(os.environ["MOESQ_ROOT"]).resolve() / "csrc"
cutlass = Path(os.environ["CUTLASS_DIR"]).resolve()
flags = ["-O3", "-std=c++17", "-DPAIRED_NVFP4_SM=120"]
setup(
    name="sparse_w13_dual",
    version="1.0",
    packages=[],
    ext_modules=[CUDAExtension("sparse_w13_dual_cuda", [str(root / "sparse_w13_dual.cu")],
        include_dirs=[str(csrc/"cutlass_overrides"), str(cutlass/"include"), str(cutlass/"tools/util/include"), str(csrc)],
        extra_compile_args={"cxx":flags, "nvcc":flags + ["-gencode=arch=compute_120a,code=sm_120a",
            "--expt-relaxed-constexpr","--expt-extended-lambda","-lineinfo"]})],
    cmdclass={"build_ext":BuildExtension},
)
