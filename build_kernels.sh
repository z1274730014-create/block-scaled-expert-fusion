#!/usr/bin/env bash
set -euo pipefail
: "${MOESQ_ROOT:?Set MOESQ_ROOT to the grouped-sparse-GEMM checkout}"
: "${CUTLASS_DIR:?Set CUTLASS_DIR to the pinned CUTLASS checkout}"
export MOESQ_ROOT="$(cd "$MOESQ_ROOT" && pwd)"
export CUTLASS_DIR="$(cd "$CUTLASS_DIR" && pwd)"
cd "$(dirname "$0")"
python_bin="${PYTHON:-python}"
"$python_bin" prepare_header.py "$MOESQ_ROOT/csrc/sm120/swiglu_epilogue.cuh" dual_swiglu_epilogue.cuh
"$python_bin" build_dual.py build_ext --inplace
SPARSE_GATE_STAGE=0 "$python_bin" build_gate.py build_ext --inplace
SPARSE_GATE_STAGE=1 "$python_bin" build_gate.py build_ext --inplace
