#!/bin/bash
# Build ./atomizer.  Both kernel sets are compiled into the one binary; pick one at run time:
#   ./atomizer pairs  --kernel-set ../kernel-sets-low-to-high      --metrics initial_kernel_set_results/metrics.csv
#   ./atomizer pairs  --kernel-set ../kernel-set-model-low-to-high --metrics model_kernel_set_results/metrics.csv
# The correctness checks are a separate binary, built only when atomizer_checks.cu is present (it is git-ignored):
#   ./atomizer_checks verify   --kernel-set ../kernel-set-model-low-to-high
#   ./atomizer_checks overhead --kernel-set ../kernel-set-model-low-to-high
#   ./atomizer_checks check
#
# Run inside the CUDA environment, e.g.  conda activate kernel_coscheduling
# Override the GPU architecture with      ARCH=sm_89 ./build.sh          (default: native)
# Override the kernel source folders with KS_INITIAL=... KS_MODEL=... ./build.sh
#
# Device-callable copies of the kernels are regenerated on every build (so that edits in the kernel
# sets are picked up), one folder per set because both sets have e.g. a gelu.cuh:
#   gen/kernel-sets-low-to-high/        included by atoms.cuh
#   gen/kernel-set-model-low-to-high/   included by atoms_model.cuh
set -euo pipefail
cd "$(dirname "$0")"

KS_INITIAL=${KS_INITIAL:-../kernel-sets-low-to-high}
KS_MODEL=${KS_MODEL:-../kernel-set-model-low-to-high/kernels}
GEN_INITIAL=gen/kernel-sets-low-to-high
GEN_MODEL=gen/kernel-set-model-low-to-high

for d in "$KS_INITIAL" "$KS_MODEL"; do
    if [[ ! -d "$d" ]]; then echo "error: kernel source directory not found: $d" >&2; exit 1; fi
done
mkdir -p "$GEN_INITIAL" "$GEN_MODEL"

# ---- kernel-sets-low-to-high: <set>/<kernel>.cu files with a main().  main() is cut off and the
# __global__ kernel becomes an inlined __device__ function.  atoms.cuh calls these bodies from its
# prelude (atom) kernels.
for f in set-1a/gemm_fp16_tc set-2b/conv3x3_fp16_tc set-4b/decode_gemm_fp16_tc set-1a/embedding_gather \
         set-1a/gelu set-1b/layernorm set-3b/mriq set-1b/nbody set-2b/residual_add_relu set-1b/roll \
         set-2b/sha256 set-4b/silu; do
    dst="$GEN_INITIAL/$(basename "$f").cuh"
    awk '/^int main\(/ {exit} {print}' "$KS_INITIAL/$f.cu" \
        | sed -E 's/__global__ void __launch_bounds__\([A-Za-z_0-9]+\)/__device__ __forceinline__ void/' \
        > "$dst"
    if grep -q "__global__" "$dst"; then echo "error: __global__ left in $dst" >&2; exit 1; fi
done
echo "generated $GEN_INITIAL/ from $KS_INITIAL"

# ---- kernel-set-model-low-to-high: .cuh headers (no main(); driver.cu holds the host-side launch
# configurations).  Every header is copied, helpers such as block_reduce.cuh too, so that the
# generated headers resolve their quoted includes from the same folder.
shopt -s nullglob
headers=("$KS_MODEL"/*.cuh)
if (( ${#headers[@]} == 0 )); then echo "error: no .cuh files found in $KS_MODEL" >&2; exit 1; fi
kernel_count=0
for src in "${headers[@]}"; do
    dst="$GEN_MODEL/$(basename "$src")"
    sed -E 's/__global__[[:space:]]+void/__device__ __forceinline__ void/g' "$src" > "$dst"
    if grep -q '__global__' "$dst"; then echo "error: __global__ left in $dst" >&2; exit 1; fi
    if grep -qE '__device__[[:space:]]+__forceinline__[[:space:]]+void' "$dst"; then
        ((kernel_count += 1))
    fi
done
if (( kernel_count == 0 )); then
    echo "error: no __global__ void kernel definitions were converted in $KS_MODEL" >&2; exit 1
fi
echo "generated $GEN_MODEL/ from $KS_MODEL (converted $kernel_count kernel header(s); copied ${#headers[@]} total header(s))"

# NVTX (header-only).  The conda CUDA 13 toolkit has no nvtx3/ headers; the pip nvidia package in the same env
# does.  Only its nvtx3/ folder is linked into gen/include, so the rest of that include folder (a second copy
# of cuda.h etc.) cannot shadow the toolkit's headers.  Override with NVTX_DIR=/path/to/nvtx3 ./build.sh
NVTX_DIR=${NVTX_DIR:-$(python3 -c 'import nvidia, os; print(os.path.join(nvidia.__path__[0], "cu13", "include", "nvtx3"))' 2>/dev/null || true)}
if [[ ! -f "$NVTX_DIR/nvToolsExt.h" ]]; then echo "error: nvtx3 headers not found (set NVTX_DIR)" >&2; exit 1; fi
mkdir -p gen/include && ln -sfn "$NVTX_DIR" gen/include/nvtx3

nvcc -O3 -std=c++17 -arch="${ARCH:-native}" -lineinfo -Igen/include atomizer.cu -o atomizer -lcuda
echo "built ./atomizer"
if [[ -f atomizer_checks.cu ]]; then
    nvcc -O3 -std=c++17 -arch="${ARCH:-native}" -lineinfo -Igen/include atomizer_checks.cu -o atomizer_checks -lcuda
    echo "built ./atomizer_checks"
fi
