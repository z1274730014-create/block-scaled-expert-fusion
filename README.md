# Block-scaled expert fusion

Source code for *Verifying Bitwise Equivalence Under Weight Recoding and Accelerating Expert Inference Through Projection Fusion on Block-Scaled Tensor Cores*. The dense checker evaluates a proposed recoding against an explicit arithmetic model. The sparse CUDA kernels apply the original gate and up coefficients separately and retain branch rounding during fusion. The router checks the loaded implementation before selecting the fused path.

## Run the dense checker

Python 3.11 or newer is sufficient for the CPU checker. From the repository root, run

```sh
python check_recoding.py --demo
python check_recoding.py --input my_candidate.json
python check_recoding.py --input my_candidate.json --ablations
```

The demo generates a small arithmetic example in memory. To see the input schema, run `python -c "import json; from check_recoding import demonstration; print(json.dumps(demonstration(), indent=2))"`. A candidate supplies original and recoded weights, a contract for the reduction length, and admissible activation modes. Each G16 block uses a 16-digit hexadecimal string of E2M1 codes and an integer UE4M3 scale byte. A mode specifies the allowable choices for each block. Choices within a mode may vary independently.

`check_recoding.py` first applies the exponent-span rule and then the signed residue and carry-difference rules. A counterexample includes the legal activation and both execution traces. An `unknown` decision means that the checks did not establish an answer. CPU decisions are scoped to the stated model and input domain.

## Build the sparse kernels

The CUDA sources target SM120a. Use a compatible CUDA toolkit, PyTorch CUDA build, C++ toolchain and the pinned upstream headers. The paper's software configuration used CUDA 13.0 and PyTorch 2.13.0. Set these paths to your local source checkouts and build from the repository root.

```sh
export MOESQ_ROOT=/path/to/grouped-sparse-GEMM
export CUTLASS_DIR=/path/to/cutlass
bash build_kernels.sh
```

`prepare_header.py` checks the upstream epilogue template before generating the dual-coefficient header. `sparse_gate_quant.cu` implements fused projection, gating and quantization. `stage_interleave.cu` provides the staged control. `sparse_w13_dual.cu` implements the dual-coefficient projection. Upstream components are [grouped-sparse-GEMM](https://github.com/IST-DASLab/grouped-sparse-GEMM/tree/39c1c826647c81a597dada79c0c337e3b985cdd3), [CUTLASS](https://github.com/NVIDIA/cutlass/tree/098de2a652cf8f00fd70b2df54051c7eccbb855a) and the [MoESQ integration](https://github.com/IST-DASLab/MoESQ/tree/584d78c3d24905c24a2574c29317c985328c9fef). The accompanying license text covers the corresponding upstream Apache-licensed code.

## Bind a layer and measure service time

`checkpoint_binding.read_checkpoint_layer` reads the two branches of a locally supplied checkpoint. `loaded_router.torch_split_reference` constructs the separate-projection reference using the public sparse primitive. `load_torch_backend` and `load_qwen_layer` bind the loaded libraries, the original coefficients and the physical row layout before dispatch. Reading checkpoint arrays and running the CPU rounding model in `tail_oracle.py` require NumPy. Live dispatch also requires PyTorch, the compatible MoESQ vLLM integration, matching native libraries and a local calibration profile.

Point `FUSION_PROFILE` at your validated deployment profile and set `FUSION_PROFILE_SHA256` to its independently recorded digest. The profile binds the model revision, runtime settings, binaries and calibration registries, `gated_registry.json` and `layer_registry.json`. Strict input registration additionally uses `FUSION_STRICT_INDEX` and `FUSION_STRICT_INDEX_SHA256`. Its records identify the local operand packet, receipt, audit and weight fingerprints. The router falls back to the split implementation if the required binding fails.

With both paths installed in a service, `paired_service.py` accepts a user-supplied adapter and a local request list. The adapter exposes `select("split" | "fusion")`, `generate(requests)` returning one token-ID sequence per request, and `synchronize()`. The driver warms both paths, alternates their order, measures completed batches and checks token equality before summarizing paired time savings.

```sh
python paired_service.py my_adapter my_requests.json --pairs 6
```

## Inspect native instruction outputs

`nvfp4_scale_chain.ptx` exposes the two accumulator writes and the subsequent conversion. On compatible CUDA hardware, assemble the PTX and provide your own packed operand records. The launch helper uses CuPy.

```sh
ptxas -arch=sm_120a nvfp4_scale_chain.ptx -o scale_chain.cubin
python probe_driver.py scale_chain.cubin my_fragments.bin
```

Each input record contains two 1,024-byte warp fragments and two little-endian FP32 scale values. Each fragment contains 32 lane records of eight 32-bit words in PTX operand order. Each launch returns two FP32 accumulator words, two FP32 scaling words and one FP16 output word.
