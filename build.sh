#!/bin/bash
# Build ./atomizer.  Run inside the conda env:  conda activate kernel_coscheduling   (CUDA 13.2)
# Override the GPU architecture with ARCH=sm_89 ./build.sh (default: native).
set -e
cd "$(dirname "$0")"
KS=../kernel-sets

# Device-callable copies of the kernel-set kernels, regenerated on every build so that edits in
# kernel-sets/ are picked up: main() is cut off and the __global__ kernel becomes an inlined
# __device__ function.  atoms.cuh calls these bodies from its prelude (atom) kernels.
mkdir -p gen
for f in set-1a/gemm_fp16_tc set-2b/conv3x3_fp16_tc set-4b/decode_gemm_fp16_tc set-1a/embedding_gather \
         set-1a/gelu set-1b/layernorm set-3b/mriq set-1b/nbody set-2b/residual_add_relu set-1b/roll \
         set-2b/sha256 set-4b/silu; do
    awk '/^int main\(/ {exit} {print}' "$KS/$f.cu" \
        | sed -E 's/__global__ void __launch_bounds__\([A-Za-z_0-9]+\)/__device__ __forceinline__ void/' \
        > "gen/$(basename "$f").cuh"
    if grep -q "__global__" "gen/$(basename "$f").cuh"; then echo "error: __global__ left in gen/$(basename "$f").cuh" >&2; exit 1; fi
done

nvcc -O3 -std=c++17 -arch=${ARCH:-native} -lineinfo atomizer.cu -o atomizer -lcuda
echo "built ./atomizer"
