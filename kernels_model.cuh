// kernels_model.cuh -- the kernels of ~/kernel_coscheduling/kernel-set-model-low-to-high/kernels,
// wrapped for the atomizer.  Counterpart of ../dymanic_paritioning_GC/kernels.cuh (which wraps the
// older kernel-sets-bak); include ONE of the two per translation unit, both define Kernel,
// make_kernel(), kernel_names().
//
// The kernels are templated __global__ functions in .cuh headers (no main()).  Each header is
// #included inside its own namespace ks_<name> from the original directory, and its include guard
// is undone afterwards so that block_reduce.cuh (used by layer_norm and softmax) and the device
// copies of atoms_model.cuh can be included again.  Each wrapper below allocates the buffers like
// driver.cu does and launches with the same template arguments, grid and block; `size` overrides
// the main problem size (0 = the driver's default).
//
// Block range.  Every kernel takes one trailing argument (int low) and runs the blocks of the FLATTENED
// block index lin = blockIdx.x + low, up to high = low + gridDim.x (not passed).  The flattened index
// numbers the kernel's logical grid (gx, gy, gz) x fastest, then y, then z, i.e. the order of a 3-D
// launch; the kernels with a 2-D / 3-D logical grid (conv*, gemm*, transpose12) rebuild (x, y, z) from
// lin with gx, gy computed from their problem size.  Every launch is therefore a 1-D grid of
// (high - low) blocks, and an atom is any contiguous range of blocks.  For atomizer.cu:
//   grid_dim()         (gx * gy * gz, 1, 1): the number of blocks, the units of [low, high)
//   full_grid()        the logical grid (gx, gy, gz), as in driver.cu
//   blocks_per_unit()  1: one unit of [low, high) is one block
//   block_dim()        the block shape (several kernels have 2-D blocks); block_size() = x*y*z
//   launch(s)          the whole kernel as one piece: 1-D grid of all blocks, low = 0
//
// To add a kernel: include its header in a namespace below (+ #undef its guard), write a small
// struct deriving from Kernel, and add one line to kernel_info() and make_kernel().  Then add its
// device copy and prelude in atoms_model.cuh.
#pragma once
// Headers used by the kernel-set files, included first at global scope so that the same
// #includes inside the namespaces below are no-ops (include guards).
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "atom_signal.cuh"   // AtomSignal, atom_signal() (no-op here when atomizer.cu included it first)

namespace ks_conv {
#include "../kernel-set-model-low-to-high/kernels/conv.cuh"
}
#undef CONV_CUH
namespace ks_conv_bn_relu {
#include "../kernel-set-model-low-to-high/kernels/conv_bn_relu.cuh"
}
#undef CONV_BN_RELU_CUH
namespace ks_conv_bn_residual {
#include "../kernel-set-model-low-to-high/kernels/conv_bn_residual.cuh"
}
#undef CONV_BN_RESIDUAL_CUH
namespace ks_max_pool2d {
#include "../kernel-set-model-low-to-high/kernels/max_pool2d.cuh"
}
#undef MAX_POOL2D_CUH
namespace ks_mean {
#include "../kernel-set-model-low-to-high/kernels/mean.cuh"
}
#undef MEAN_CUH
namespace ks_take {
#include "../kernel-set-model-low-to-high/kernels/take.cuh"
}
#undef TAKE_CUH
namespace ks_add {
#include "../kernel-set-model-low-to-high/kernels/add.cuh"
}
#undef ADD_CUH
namespace ks_gelu {
#include "../kernel-set-model-low-to-high/kernels/gelu.cuh"
}
#undef GELU_CUH
namespace ks_transpose12 {
#include "../kernel-set-model-low-to-high/kernels/transpose12.cuh"
}
#undef TRANSPOSE12_CUH
namespace ks_layer_norm {
#include "../kernel-set-model-low-to-high/kernels/layer_norm.cuh"   // pulls in block_reduce.cuh
}
#undef LAYER_NORM_CUH
#undef BLOCK_REDUCE_CUH
namespace ks_softmax {
#include "../kernel-set-model-low-to-high/kernels/softmax.cuh"      // pulls in block_reduce.cuh
}
#undef SOFTMAX_CUH
#undef BLOCK_REDUCE_CUH
namespace ks_row_any {
#include "../kernel-set-model-low-to-high/kernels/row_any.cuh"
}
#undef ROW_ANY_CUH
namespace ks_gemm {
#include "../kernel-set-model-low-to-high/kernels/gemm.cuh"
}
#undef GEMM_CUH
namespace ks_gemm_tc {
#include "../kernel-set-model-low-to-high/kernels/gemm_tc.cuh"
}
#undef GEMM_TC_CUH

// Device-callable copies of the same kernels (build.sh generates gen/kernel-set-model-low-to-high/: every
// __global__ turned into an inlined __device__ function).  The include guards above were undone, so these
// copies are really included.  Used by the atom preludes (atoms_model.cuh) and by the timed preludes below.
namespace ka_conv {
#include "gen/kernel-set-model-low-to-high/conv.cuh"
}
#undef CONV_CUH
namespace ka_conv_bn_relu {
#include "gen/kernel-set-model-low-to-high/conv_bn_relu.cuh"
}
#undef CONV_BN_RELU_CUH
namespace ka_conv_bn_residual {
#include "gen/kernel-set-model-low-to-high/conv_bn_residual.cuh"
}
#undef CONV_BN_RESIDUAL_CUH
namespace ka_max_pool2d {
#include "gen/kernel-set-model-low-to-high/max_pool2d.cuh"
}
#undef MAX_POOL2D_CUH
namespace ka_mean {
#include "gen/kernel-set-model-low-to-high/mean.cuh"
}
#undef MEAN_CUH
namespace ka_take {
#include "gen/kernel-set-model-low-to-high/take.cuh"
}
#undef TAKE_CUH
namespace ka_add {
#include "gen/kernel-set-model-low-to-high/add.cuh"
}
#undef ADD_CUH
namespace ka_gelu {
#include "gen/kernel-set-model-low-to-high/gelu.cuh"
}
#undef GELU_CUH
namespace ka_transpose12 {
#include "gen/kernel-set-model-low-to-high/transpose12.cuh"
}
#undef TRANSPOSE12_CUH
namespace ka_layer_norm {
#include "gen/kernel-set-model-low-to-high/layer_norm.cuh"   // pulls in gen/kernel-set-model-low-to-high/block_reduce.cuh
}
#undef LAYER_NORM_CUH
#undef BLOCK_REDUCE_CUH
namespace ka_softmax {
#include "gen/kernel-set-model-low-to-high/softmax.cuh"      // pulls in gen/kernel-set-model-low-to-high/block_reduce.cuh
}
#undef SOFTMAX_CUH
#undef BLOCK_REDUCE_CUH
namespace ka_row_any {
#include "gen/kernel-set-model-low-to-high/row_any.cuh"
}
#undef ROW_ANY_CUH
namespace ka_gemm {
#include "gen/kernel-set-model-low-to-high/gemm.cuh"
}
#undef GEMM_CUH
namespace ka_gemm_tc {
#include "gen/kernel-set-model-low-to-high/gemm_tc.cuh"
}
#undef GEMM_TC_CUH

// ------------------------------------------------------------------ per-block timing (rpg sweep: block_ms)
// timed_<kernel> is launched with the kernel's real grid, full_grid() = (gx, gy, gz), not the flattened 1-D
// grid of launch().  The kernel bodies only read blockIdx.x and take lin = blockIdx.x + low as the flattened
// block index (x fastest, then y, then z), so each block passes the body
//     lo = low + (blockIdx.y + gridDim.y * blockIdx.z) * gridDim.x,
// the flattened index of block (0, y, z): lin = blockIdx.x + lo is then the block's own flattened index,
// and the body's guard lin < lo + gridDim.x holds for every block.  The body is the ka_ copy, with the
// same template arguments as launch().
// The first thread of every block records the block's elapsed SM cycles:
//     t0 = clock64() at the start of the block, body, __syncthreads() (every thread of the block is done;
//     threads that returned early from the body return from the inlined function only), then
//     cycles[lin] = clock64() - t0,  lin = flattened index of (blockIdx.x, blockIdx.y, blockIdx.z).
// clock64() is the per-SM cycle counter; a block never leaves its SM, so the difference is valid.
__device__ __forceinline__ bool km_first_thread() { return threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0; }
// Atom signal (atomizer.cu, atom_signal.cuh): after the cycles, the first thread also counts its block in the
// atom's device counter; the blocks that make it reach the threshold / the atom's size set the atom's two host
// flags.  sig.count == nullptr: no signal.  `cycles` may be null too (no per-block time).
#define KM_TIMED(BODY)                                                                   \
    const int lo = low + (int)((blockIdx.y + gridDim.y * blockIdx.z) * gridDim.x);       \
    long long km_t0 = 0;                                                                 \
    if (km_first_thread()) km_t0 = clock64();                                            \
    BODY;                                                                                \
    __syncthreads();                                                                     \
    if (km_first_thread()) {                                                             \
        if (cycles) cycles[blockIdx.x + lo] = clock64() - km_t0;                         \
        atom_signal(sig);                                                                \
    }

template <unsigned KS>
__global__ void timed_conv(long long* cycles, AtomSignal sig, int CIN, int COUT, int H, int W, int stride, int pad, const float* in,
                           const float* weight, float* out, int low) {
    KM_TIMED((ka_conv::conv<KS, 32, 64, 16, 4, 4>(CIN, COUT, H, W, stride, pad, in, weight, out, lo)))
}
template <unsigned KS>
__global__ void timed_conv_bn_relu(long long* cycles, AtomSignal sig, int CIN, int COUT, int H, int W, int stride, int pad, const float* in,
                                   const float* weight, const float* mean, const float* std, const float* gamma,
                                   const float* beta, float* out, int low) {
    KM_TIMED((ka_conv_bn_relu::conv_bn_relu<KS, 32, 64, 16, 4, 4>(CIN, COUT, H, W, stride, pad, in, weight, mean, std,
                                                                  gamma, beta, out, lo)))
}
template <unsigned KS>
__global__ void timed_conv_bn_residual(long long* cycles, AtomSignal sig, int CIN, int COUT, int H, int W, int stride, int pad,
                                       const float* in, const float* weight, const float* mean, const float* std,
                                       const float* gamma, const float* beta, const float* residual, float* out, int low) {
    KM_TIMED((ka_conv_bn_residual::conv_bn_residual<KS, 32, 64, 16, 4, 4>(CIN, COUT, H, W, stride, pad, in, weight, mean,
                                                                          std, gamma, beta, residual, out, lo)))
}
__global__ void timed_max_pool2d(long long* cycles, AtomSignal sig, int NC, int H, int W, int stride, int pad, const float* in, float* out, int low) {
    KM_TIMED((ka_max_pool2d::max_pool2d<3, 1024>(NC, H, W, stride, pad, in, out, lo)))
}
__global__ void timed_mean(long long* cycles, AtomSignal sig, int NC, int HW, const float* in, float* out, int low) {
    KM_TIMED((ka_mean::mean<8>(NC, HW, in, out, lo)))
}
__global__ void timed_take(long long* cycles, AtomSignal sig, int T, int D, const int* ids, const float* table, float* out, int low) {
    KM_TIMED((ka_take::take<1024>(T, D, ids, table, out, lo)))
}
__global__ void timed_add(long long* cycles, AtomSignal sig, int n, const float* a, const float* b, float* out, int low) {
    KM_TIMED((ka_add::add<1024>(n, a, b, out, lo)))
}
__global__ void timed_gelu(long long* cycles, AtomSignal sig, int n, const float* in, float* out, int low) {
    KM_TIMED((ka_gelu::gelu<1024>(n, in, out, lo)))
}
__global__ void timed_transpose12(long long* cycles, AtomSignal sig, int A, int B, int C, int D, const float* in, float* out, int low) {
    KM_TIMED((ka_transpose12::transpose12<256>(A, B, C, D, in, out, lo)))
}
__global__ void timed_layer_norm(long long* cycles, AtomSignal sig, int ROWS, int D, float eps, const float* x, const float* gamma,
                                 const float* beta, float* out, int low) {
    KM_TIMED((ka_layer_norm::layer_norm<256>(ROWS, D, eps, x, gamma, beta, out, lo)))
}
__global__ void timed_softmax(long long* cycles, AtomSignal sig, int ROWS, int D, const float* x, const signed char* valid, float* out, int low) {
    KM_TIMED((ka_softmax::softmax<256>(ROWS, D, x, valid, out, lo)))
}
__global__ void timed_row_any(long long* cycles, AtomSignal sig, int ROWS, int D, const float* x, signed char* out, int low) {
    KM_TIMED((ka_row_any::row_any<8>(ROWS, D, x, out, lo)))
}
__global__ void timed_gemm(long long* cycles, AtomSignal sig, int M, int N, int K, const float* A, const float* B, float* C, int low) {
    KM_TIMED((ka_gemm::gemm<128, 128, 8, 8, 8>(M, N, K, A, B, C, lo)))
}
__global__ void timed_gemm_tc(long long* cycles, AtomSignal sig, int M, int N, int K, const __half* A, const __half* B, float* C, int low) {
    KM_TIMED((ka_gemm_tc::gemm_tc<128, 128, 32, 2, 4>(M, N, K, A, B, C, lo)))
}
#undef KM_TIMED

// ------------------------------------------------------------------ random inputs
// Same generator as ../kernel-set-model/driver.cu: value = f(index, seed), uniform in [lo, hi), so the
// data does not depend on the launch configuration and equals the driver's bit for bit.  As in the
// driver, the seed restarts at 1 for every kernel and goes up by one per random buffer, in the driver's
// order (Kernel::seed below).
__device__ __forceinline__ float km_hash01(unsigned long long i, unsigned seed) {
    unsigned long long x = i * 0x9E3779B97F4A7C15ull + seed * 0xBF58476D1CE4E5B9ull + 1;
    x ^= x >> 31; x *= 0x94D049BB133111EBull; x ^= x >> 29;
    return (x >> 40) * (1.0f / 16777216.0f);
}
__global__ void km_fill_float(float* p, size_t n, float lo, float hi, unsigned seed) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        p[i] = lo + (hi - lo) * km_hash01(i, seed);
}
__global__ void km_fill_half(__half* p, size_t n, float lo, float hi, unsigned seed) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        p[i] = __float2half(lo + (hi - lo) * km_hash01(i, seed));
}
__global__ void km_fill_int(int* p, size_t n, int max, unsigned seed) {          // integers in [0, max)
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        p[i] = min((int)(km_hash01(i, seed) * max), max - 1);
}
// attention scores: rows r with r % masked_every == 0 are all -inf, the rest uniform in [-4, 4)
__global__ void km_fill_scores(float* p, size_t rows, int D, int masked_every, unsigned seed) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < rows * D; i += (size_t)gridDim.x * blockDim.x)
        p[i] = (i / D) % masked_every == 0 ? -INFINITY : -4.0f + 8.0f * km_hash01(i, seed);
}

struct Kernel {
    virtual ~Kernel() {}
    virtual void launch(cudaStream_t s) = 0;   // the whole kernel in one launch
    virtual dim3 full_grid() = 0;              // the logical grid (gx, gy, gz), as in driver.cu
    virtual dim3 block_dim() = 0;
    virtual const void* symbol() = 0;          // the __global__ function (occupancy API)
    // Launch through the timed prelude (timed_<kernel>): grid g, first flattened block `low`.  Block b of the
    // flattened grid writes cycles[b] = its SM cycles (array of full_grid().x*y*z entries, block_cycles_buffer()).
    // g = full_grid(), low = 0: the whole kernel with its real (gx, gy, gz) grid (launch_timed below);
    // g = (hi - lo), low = lo: the atom [lo, hi) as a 1-D grid (launch_atom_timed in atoms_model.cuh); its
    // blocks write cycles[lo .. hi-1], so the atoms of one kernel fill one array of the whole grid.
    // sig (atom_signal.cuh; default: none): every block also counts itself in the atom's counter (see KM_TIMED).
    virtual void launch_timed_range(cudaStream_t s, long long* cycles, dim3 g, int low, AtomSignal sig) = 0;
    void launch_timed(cudaStream_t s, long long* cycles, AtomSignal sig = AtomSignal()) { launch_timed_range(s, cycles, full_grid(), 0, sig); }
    dim3 grid_dim() { dim3 g = full_grid(); return dim3(g.x * g.y * g.z, 1, 1); }  // all blocks, flattened (see above)
    unsigned blocks_per_unit() { return 1; }                                        // a unit of [low, high) is one block
    int block_size() { dim3 b = block_dim(); return (int)(b.x * b.y * b.z); }
    std::vector<void*> bufs;
    std::vector<void*> fixed_bufs;             // bufs that must keep valid contents (index buffers): do not fill with random data
    template <class T> T* alloc(size_t count) {  // zero-initialised
        void* p = nullptr;
        if (cudaMalloc(&p, count * sizeof(T)) != cudaSuccess) throw std::runtime_error("cudaMalloc failed");
        if (cudaMemset(p, 0, count * sizeof(T)) != cudaSuccess) throw std::runtime_error("cudaMemset failed");
        bufs.push_back(p);
        return (T*)p;
    }
    unsigned seed = 1;                         // next seed (driver.cu: reset to 1 for every kernel)
    float* rand_floats(size_t n, float lo, float hi) {        // driver.cu random_floats()
        float* p = alloc<float>(n); km_fill_float<<<1024, 256>>>(p, n, lo, hi, seed++); return p;
    }
    __half* rand_halfs(size_t n, float lo, float hi) {        // driver.cu random_halfs()
        __half* p = alloc<__half>(n); km_fill_half<<<1024, 256>>>(p, n, lo, hi, seed++); return p;
    }
    int* rand_ints(size_t n, int max) {                       // driver.cu random_ints(): in [0, max)
        int* p = alloc<int>(n); km_fill_int<<<64, 256>>>(p, n, max, seed++); return p;
    }
    void fill_float(float* p, size_t n, float v) {  // for small parameter arrays
        std::vector<float> h(n, v);
        if (cudaMemcpy(p, h.data(), n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
            throw std::runtime_error("cudaMemcpy failed");
    }
    // Device array of one long long per block (number of blocks = full_grid().x * .y * .z), for
    // launch_timed().  Created on the first call and reused; freed by release().
    long long* block_cycles = nullptr;
    long long* block_cycles_buffer() {
        if (!block_cycles) {
            const dim3 g = full_grid();
            const size_t n = (size_t)g.x * g.y * g.z;
            if (cudaMalloc(&block_cycles, n * sizeof(long long)) != cudaSuccess) throw std::runtime_error("cudaMalloc failed (block cycles)");
            if (cudaMemset(block_cycles, 0, n * sizeof(long long)) != cudaSuccess) throw std::runtime_error("cudaMemset failed (block cycles)");
        }
        return block_cycles;
    }
    void release() {
        for (void* p : bufs) cudaFree(p); bufs.clear(); fixed_bufs.clear();
        if (block_cycles) { cudaFree(block_cycles); block_cycles = nullptr; }
    }
};

static inline unsigned blocks_for(long work, long per_block) { return (unsigned)((work + per_block - 1) / per_block); }
static inline void need(bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); }

// ------------------------------------------------------------------ convolutions
// NCHW, FP32, stride 1, padding KS/2.  conv<KS, 32, 64, 16, 4, 4>: a block covers 32 output pixels x
// 64 output channels.  Grid (ceil(OH*OW / 32), COUT / 64, N), block (8, 16).
enum ConvKind { CONV_PLAIN, CONV_BN_RELU, CONV_BN_RES };
struct ConvK : Kernel {  // size = batch N (default 295)
    ConvKind kind; int ks, N, CIN, COUT, H = 56, W = 56, stride = 1, pad, OH, OW;
    float *in, *w, *out, *mean = nullptr, *stdv = nullptr, *gamma = nullptr, *beta = nullptr, *res = nullptr;
    ConvK(ConvKind k, int ks_, long size) : kind(k), ks(ks_), N(size ? (int)size : 295) {
        if (ks == 3) { CIN = 128; COUT = 128; }                          // resnet50/009
        else if (kind == CONV_BN_RES) { CIN = 64; COUT = 256; }          // resnet50/006
        else { CIN = 256; COUT = 64; }                                   // resnet50/007
        pad = ks / 2; OH = H; OW = W;
        need(ks == 1 || ks == 3, "conv: only 1x1 and 3x3 are instantiated");
        in = rand_floats((size_t)N * CIN * H * W, -1, 1);            // [N][CIN][H][W]
        w = rand_floats((size_t)COUT * CIN * ks * ks, -1, 1);         // [COUT][CIN][KS][KS]
        out = alloc<float>((size_t)N * COUT * OH * OW);               // zeros
        if (kind != CONV_PLAIN) {
            mean = rand_floats(COUT, -1, 1); stdv = rand_floats(COUT, 0.5f, 1.5f);   // std > 0
            gamma = rand_floats(COUT, -1, 1); beta = rand_floats(COUT, -1, 1);
        }
        if (kind == CONV_BN_RES) res = rand_floats((size_t)N * COUT * OH * OW, -1, 1);
    }
    dim3 full_grid() override { return dim3(blocks_for((long)OH * OW, 32), COUT / 64, N); }
    dim3 block_dim() override { return dim3(8, 16); }
    void launch(cudaStream_t s) override {
        const dim3 g = grid_dim(), b = block_dim();   // 1-D: all blocks, flattened
        if (kind == CONV_PLAIN) {
            if (ks == 1) ks_conv::conv<1, 32, 64, 16, 4, 4><<<g, b, 0, s>>>(CIN, COUT, H, W, stride, pad, in, w, out, 0);
            else         ks_conv::conv<3, 32, 64, 16, 4, 4><<<g, b, 0, s>>>(CIN, COUT, H, W, stride, pad, in, w, out, 0);
        } else if (kind == CONV_BN_RELU) {
            if (ks == 1) ks_conv_bn_relu::conv_bn_relu<1, 32, 64, 16, 4, 4><<<g, b, 0, s>>>(CIN, COUT, H, W, stride, pad, in, w, mean, stdv, gamma, beta, out, 0);
            else         ks_conv_bn_relu::conv_bn_relu<3, 32, 64, 16, 4, 4><<<g, b, 0, s>>>(CIN, COUT, H, W, stride, pad, in, w, mean, stdv, gamma, beta, out, 0);
        } else {
            if (ks == 1) ks_conv_bn_residual::conv_bn_residual<1, 32, 64, 16, 4, 4><<<g, b, 0, s>>>(CIN, COUT, H, W, stride, pad, in, w, mean, stdv, gamma, beta, res, out, 0);
            else         ks_conv_bn_residual::conv_bn_residual<3, 32, 64, 16, 4, 4><<<g, b, 0, s>>>(CIN, COUT, H, W, stride, pad, in, w, mean, stdv, gamma, beta, res, out, 0);
        }
    }
    void launch_timed_range(cudaStream_t s, long long* c, dim3 g, int low, AtomSignal sig) override {
        const dim3 b = block_dim();
        if (kind == CONV_PLAIN) {
            if (ks == 1) timed_conv<1><<<g, b, 0, s>>>(c, sig, CIN, COUT, H, W, stride, pad, in, w, out, low);
            else         timed_conv<3><<<g, b, 0, s>>>(c, sig, CIN, COUT, H, W, stride, pad, in, w, out, low);
        } else if (kind == CONV_BN_RELU) {
            if (ks == 1) timed_conv_bn_relu<1><<<g, b, 0, s>>>(c, sig, CIN, COUT, H, W, stride, pad, in, w, mean, stdv, gamma, beta, out, low);
            else         timed_conv_bn_relu<3><<<g, b, 0, s>>>(c, sig, CIN, COUT, H, W, stride, pad, in, w, mean, stdv, gamma, beta, out, low);
        } else {
            if (ks == 1) timed_conv_bn_residual<1><<<g, b, 0, s>>>(c, sig, CIN, COUT, H, W, stride, pad, in, w, mean, stdv, gamma, beta, res, out, low);
            else         timed_conv_bn_residual<3><<<g, b, 0, s>>>(c, sig, CIN, COUT, H, W, stride, pad, in, w, mean, stdv, gamma, beta, res, out, low);
        }
    }
    const void* symbol() override {
        if (kind == CONV_PLAIN)   return ks == 1 ? (const void*)&ks_conv::conv<1, 32, 64, 16, 4, 4> : (const void*)&ks_conv::conv<3, 32, 64, 16, 4, 4>;
        if (kind == CONV_BN_RELU) return ks == 1 ? (const void*)&ks_conv_bn_relu::conv_bn_relu<1, 32, 64, 16, 4, 4> : (const void*)&ks_conv_bn_relu::conv_bn_relu<3, 32, 64, 16, 4, 4>;
        return ks == 1 ? (const void*)&ks_conv_bn_residual::conv_bn_residual<1, 32, 64, 16, 4, 4> : (const void*)&ks_conv_bn_residual::conv_bn_residual<3, 32, 64, 16, 4, 4>;
    }
};

// ------------------------------------------------------------------ element-wise / gather
struct PoolK : Kernel {  // resnet50/002: 3x3 max pool, stride 2, pad 1, 112x112 -> 56x56;  size = N (default 295)
    int N, C = 64, H = 112, W = 112, stride = 2, pad = 1, OH, OW; float *in, *out;
    explicit PoolK(long size) : N(size ? (int)size : 295) {
        OH = (H + 2 * pad - 3) / stride + 1; OW = (W + 2 * pad - 3) / stride + 1;
        in = rand_floats((size_t)N * C * H * W, -1, 1); out = alloc<float>((size_t)N * C * OH * OW);
    }
    int NC() const { return N * C; }
    dim3 full_grid() override { return dim3(blocks_for((long)N * C * OH * OW, 1024)); }
    dim3 block_dim() override { return dim3(1024); }
    void launch(cudaStream_t s) override {
        const dim3 g = grid_dim();
        ks_max_pool2d::max_pool2d<3, 1024><<<g, 1024, 0, s>>>(NC(), H, W, stride, pad, in, out, 0);
    }
    const void* symbol() override { return (const void*)&ks_max_pool2d::max_pool2d<3, 1024>; }
    void launch_timed_range(cudaStream_t s, long long* c, dim3 g, int low, AtomSignal sig) override { timed_max_pool2d<<<g, block_dim(), 0, s>>>(c, sig, NC(), H, W, stride, pad, in, out, low); }
};
struct TakeK : Kernel {  // llama2_7b/002: out[t][d] = table[ids[t]][d];  size = tokens T (default 7168)
    int T, D = 4096, V = 32000; int* ids; float *table, *out;
    explicit TakeK(long size) : T(size ? (int)size : 7168) {
        ids = rand_ints(T, V); fixed_bufs.push_back(ids);              // valid row indices in [0, V)
        table = rand_floats((size_t)V * D, -1, 1); out = alloc<float>((size_t)T * D);
    }
    dim3 full_grid() override { return dim3(blocks_for((long)T * D, 1024)); }
    dim3 block_dim() override { return dim3(1024); }
    void launch(cudaStream_t s) override {
        const dim3 g = grid_dim();
        ks_take::take<1024><<<g, 1024, 0, s>>>(T, D, ids, table, out, 0);
    }
    const void* symbol() override { return (const void*)&ks_take::take<1024>; }
    void launch_timed_range(cudaStream_t s, long long* c, dim3 g, int low, AtomSignal sig) override { timed_take<<<g, block_dim(), 0, s>>>(c, sig, T, D, ids, table, out, low); }
};
struct AddK : Kernel {  // gpt2/017: out = a + b;  size = number of floats (default 50*512*768)
    int n; float *a, *b, *out;
    explicit AddK(long size) : n(size ? (int)size : 50 * 512 * 768) { a = rand_floats(n, -1, 1); b = rand_floats(n, -1, 1); out = alloc<float>(n); }
    dim3 full_grid() override { return dim3(blocks_for(n, 1024)); }
    dim3 block_dim() override { return dim3(1024); }
    void launch(cudaStream_t s) override {
        const dim3 g = grid_dim();
        ks_add::add<1024><<<g, 1024, 0, s>>>(n, a, b, out, 0);
    }
    const void* symbol() override { return (const void*)&ks_add::add<1024>; }
    void launch_timed_range(cudaStream_t s, long long* c, dim3 g, int low, AtomSignal sig) override { timed_add<<<g, block_dim(), 0, s>>>(c, sig, n, a, b, out, low); }
};
struct GeluK : Kernel {  // yolos_tiny/015: exact GELU;  size = number of floats (default 87615*768)
    int n; float *x, *out;
    explicit GeluK(long size) : n(size ? (int)size : 87615 * 768) { x = rand_floats(n, -4, 4); out = alloc<float>(n); }
    dim3 full_grid() override { return dim3(blocks_for(n, 1024)); }
    dim3 block_dim() override { return dim3(1024); }
    void launch(cudaStream_t s) override {
        const dim3 g = grid_dim();
        ks_gelu::gelu<1024><<<g, 1024, 0, s>>>(n, x, out, 0);
    }
    const void* symbol() override { return (const void*)&ks_gelu::gelu<1024>; }
    void launch_timed_range(cudaStream_t s, long long* c, dim3 g, int low, AtomSignal sig) override { timed_gelu<<<g, block_dim(), 0, s>>>(c, sig, n, x, out, low); }
};
struct Transpose12K : Kernel {  // llama2_7b/009: [A][B][C][D] -> [A][C][B][D];  size = A (default 14)
    int A, B = 512, C = 32, D = 128; float *in, *out;
    explicit Transpose12K(long size) : A(size ? (int)size : 14) {
        in = rand_floats((size_t)A * B * C * D, -1, 1); out = alloc<float>((size_t)A * B * C * D);
    }
    dim3 full_grid() override { return dim3(blocks_for((long)B * D, 256), A * C); }
    dim3 block_dim() override { return dim3(256); }
    void launch(cudaStream_t s) override {
        const dim3 g = grid_dim();
        ks_transpose12::transpose12<256><<<g, 256, 0, s>>>(A, B, C, D, in, out, 0);
    }
    const void* symbol() override { return (const void*)&ks_transpose12::transpose12<256>; }
    void launch_timed_range(cudaStream_t s, long long* c, dim3 g, int low, AtomSignal sig) override { timed_transpose12<<<g, block_dim(), 0, s>>>(c, sig, A, B, C, D, in, out, low); }
};

// ------------------------------------------------------------------ reductions
struct MeanK : Kernel {  // efficientnet_b7/023: global average pool, one warp per plane;  size = N (default 93)
    int N, C = 288, HW = 56 * 56; float *in, *out;
    explicit MeanK(long size) : N(size ? (int)size : 93) { in = rand_floats((size_t)N * C * HW, -1, 1); out = alloc<float>((size_t)N * C); }
    int NC() const { return N * C; }
    dim3 full_grid() override { return dim3(blocks_for(NC(), 8)); }
    dim3 block_dim() override { return dim3(32, 8); }
    void launch(cudaStream_t s) override {
        const dim3 g = grid_dim();
        ks_mean::mean<8><<<g, block_dim(), 0, s>>>(NC(), HW, in, out, 0);
    }
    const void* symbol() override { return (const void*)&ks_mean::mean<8>; }
    void launch_timed_range(cudaStream_t s, long long* c, dim3 g, int low, AtomSignal sig) override { timed_mean<<<g, block_dim(), 0, s>>>(c, sig, NC(), HW, in, out, low); }
};
struct LayerNormK : Kernel {  // gpt2/004: one block per row, eps 1e-5;  size = ROWS (default 50*512)
    int ROWS, D = 768; float *x, *gamma, *beta, *out;
    explicit LayerNormK(long size) : ROWS(size ? (int)size : 50 * 512) {
        x = rand_floats((size_t)ROWS * D, -1, 1); gamma = rand_floats(D, -1, 1); beta = rand_floats(D, -1, 1);
        out = alloc<float>((size_t)ROWS * D);
    }
    dim3 full_grid() override { return dim3(ROWS); }
    dim3 block_dim() override { return dim3(256); }
    void launch(cudaStream_t s) override {
        const dim3 g = grid_dim();
        ks_layer_norm::layer_norm<256><<<g, 256, 0, s>>>(ROWS, D, 1e-5f, x, gamma, beta, out, 0);
    }
    const void* symbol() override { return (const void*)&ks_layer_norm::layer_norm<256>; }
    void launch_timed_range(cudaStream_t s, long long* c, dim3 g, int low, AtomSignal sig) override { timed_layer_norm<<<g, block_dim(), 0, s>>>(c, sig, ROWS, D, 1e-5f, x, gamma, beta, out, low); }
};
struct SoftmaxK : Kernel {  // gpt2/013: one block per row; every row valid;  size = ROWS (default 50*12*512)
    int ROWS, D = 512; float *x, *out; signed char* valid;
    explicit SoftmaxK(long size) : ROWS(size ? (int)size : 50 * 12 * 512) {
        x = rand_floats((size_t)ROWS * D, -4, 4); out = alloc<float>((size_t)ROWS * D);
        valid = alloc<signed char>(ROWS);
        if (cudaMemset(valid, 1, ROWS) != cudaSuccess) throw std::runtime_error("softmax: cudaMemset failed");
    }
    dim3 full_grid() override { return dim3(ROWS); }
    dim3 block_dim() override { return dim3(256); }
    void launch(cudaStream_t s) override {
        const dim3 g = grid_dim();
        ks_softmax::softmax<256><<<g, 256, 0, s>>>(ROWS, D, x, valid, out, 0);
    }
    const void* symbol() override { return (const void*)&ks_softmax::softmax<256>; }
    void launch_timed_range(cudaStream_t s, long long* c, dim3 g, int low, AtomSignal sig) override { timed_softmax<<<g, block_dim(), 0, s>>>(c, sig, ROWS, D, x, valid, out, low); }
};
struct RowAnyK : Kernel {  // llama2_7b/012: out[r] = row r has a score != -inf, one warp per row;  size = ROWS (default 14*32*512)
    int ROWS, D = 512; float* x; signed char* out;
    explicit RowAnyK(long size) : ROWS(size ? (int)size : 14 * 32 * 512) {
        x = alloc<float>((size_t)ROWS * D); km_fill_scores<<<1024, 256>>>(x, ROWS, D, 7, seed++);   // every 7th row all -inf
        out = alloc<signed char>(ROWS);
    }
    dim3 full_grid() override { return dim3(blocks_for(ROWS, 8)); }
    dim3 block_dim() override { return dim3(32, 8); }
    void launch(cudaStream_t s) override {
        const dim3 g = grid_dim();
        ks_row_any::row_any<8><<<g, block_dim(), 0, s>>>(ROWS, D, x, out, 0);
    }
    const void* symbol() override { return (const void*)&ks_row_any::row_any<8>; }
    void launch_timed_range(cudaStream_t s, long long* c, dim3 g, int low, AtomSignal sig) override { timed_row_any<<<g, block_dim(), 0, s>>>(c, sig, ROWS, D, x, out, low); }
};

// ------------------------------------------------------------------ GEMMs (gpt2/018, bias left out)
struct GemmK : Kernel {  // C[MxN] = A[MxK] * B[KxN], FP32 on the CUDA cores;  size = M (default 50*512, multiple of 128)
    int M, N = 3072, K = 768; float *A, *B, *C;
    explicit GemmK(long size) : M(size ? (int)size : 50 * 512) {
        need(M % 128 == 0, "gemm: size (M) must be a multiple of 128");
        A = rand_floats((size_t)M * K, -1, 1); B = rand_floats((size_t)K * N, -1, 1); C = alloc<float>((size_t)M * N);
    }
    dim3 full_grid() override { return dim3(N / 128, M / 128); }
    dim3 block_dim() override { return dim3(16, 16); }
    void launch(cudaStream_t s) override {
        const dim3 g = grid_dim();
        ks_gemm::gemm<128, 128, 8, 8, 8><<<g, block_dim(), 0, s>>>(M, N, K, A, B, C, 0);
    }
    const void* symbol() override { return (const void*)&ks_gemm::gemm<128, 128, 8, 8, 8>; }
    void launch_timed_range(cudaStream_t s, long long* c, dim3 g, int low, AtomSignal sig) override { timed_gemm<<<g, block_dim(), 0, s>>>(c, sig, M, N, K, A, B, C, low); }
};
struct GemmTcK : Kernel {  // same on the tensor cores: A, B FP16, C FP32;  size = M
    int M, N = 3072, K = 768; __half *A, *B; float* C;
    explicit GemmTcK(long size) : M(size ? (int)size : 50 * 512) {
        need(M % 128 == 0, "gemm_tc: size (M) must be a multiple of 128");
        A = rand_halfs((size_t)M * K, -1, 1); B = rand_halfs((size_t)K * N, -1, 1); C = alloc<float>((size_t)M * N);
    }
    dim3 full_grid() override { return dim3(N / 128, M / 128); }
    dim3 block_dim() override { return dim3(256); }
    void launch(cudaStream_t s) override {
        const dim3 g = grid_dim();
        ks_gemm_tc::gemm_tc<128, 128, 32, 2, 4><<<g, 256, 0, s>>>(M, N, K, A, B, C, 0);
    }
    const void* symbol() override { return (const void*)&ks_gemm_tc::gemm_tc<128, 128, 32, 2, 4>; }
    void launch_timed_range(cudaStream_t s, long long* c, dim3 g, int low, AtomSignal sig) override { timed_gemm_tc<<<g, block_dim(), 0, s>>>(c, sig, M, N, K, A, B, C, low); }
};

// ------------------------------------------------------------------ registry
struct KernelInfo { const char* name; const char* function; const char* size_param; };
inline const std::vector<KernelInfo>& kernel_info() {
    static const std::vector<KernelInfo> v = {
        {"conv_1x1", "conv<1,32,64,16,4,4>", "batch N (default 295)"},
        {"conv_3x3", "conv<3,32,64,16,4,4>", "batch N (default 295)"},
        {"conv_bn_relu_1x1", "conv_bn_relu<1,32,64,16,4,4>", "batch N (default 295)"},
        {"conv_bn_relu_3x3", "conv_bn_relu<3,32,64,16,4,4>", "batch N (default 295)"},
        {"conv_bn_residual_1x1", "conv_bn_residual<1,32,64,16,4,4>", "batch N (default 295)"},
        {"conv_bn_residual_3x3", "conv_bn_residual<3,32,64,16,4,4>", "batch N (default 295)"},
        {"max_pool2d", "max_pool2d<3,1024>", "batch N (default 295)"},
        {"mean", "mean<8>", "batch N (default 93)"},
        {"take", "take<1024>", "tokens T (default 7168)"},
        {"add", "add<1024>", "floats (default 19660800)"},
        {"gelu", "gelu<1024>", "floats (default 67288320)"},
        {"transpose12", "transpose12<256>", "A (default 14)"},
        {"layer_norm", "layer_norm<256>", "rows (default 25600)"},
        {"softmax", "softmax<256>", "rows (default 307200)"},
        {"row_any", "row_any<8>", "rows (default 229376)"},
        {"gemm", "gemm<128,128,8,8,8>", "M (default 25600, multiple of 128)"},
        {"gemm_tc", "gemm_tc<128,128,32,2,4>", "M (default 25600, multiple of 128)"},
    };
    return v;
}
inline std::vector<std::string> kernel_names() {
    std::vector<std::string> n;
    for (auto& k : kernel_info()) n.push_back(k.name);
    return n;
}
inline std::unique_ptr<Kernel> make_kernel(const std::string& name, long size) {
    std::unique_ptr<Kernel> k;
    if (name == "conv_1x1") k.reset(new ConvK(CONV_PLAIN, 1, size));
    else if (name == "conv_3x3") k.reset(new ConvK(CONV_PLAIN, 3, size));
    else if (name == "conv_bn_relu_1x1") k.reset(new ConvK(CONV_BN_RELU, 1, size));
    else if (name == "conv_bn_relu_3x3") k.reset(new ConvK(CONV_BN_RELU, 3, size));
    else if (name == "conv_bn_residual_1x1") k.reset(new ConvK(CONV_BN_RES, 1, size));
    else if (name == "conv_bn_residual_3x3") k.reset(new ConvK(CONV_BN_RES, 3, size));
    else if (name == "max_pool2d") k.reset(new PoolK(size));
    else if (name == "mean") k.reset(new MeanK(size));
    else if (name == "take") k.reset(new TakeK(size));
    else if (name == "add") k.reset(new AddK(size));
    else if (name == "gelu") k.reset(new GeluK(size));
    else if (name == "transpose12") k.reset(new Transpose12K(size));
    else if (name == "layer_norm") k.reset(new LayerNormK(size));
    else if (name == "softmax") k.reset(new SoftmaxK(size));
    else if (name == "row_any") k.reset(new RowAnyK(size));
    else if (name == "gemm") k.reset(new GemmK(size));
    else if (name == "gemm_tc") k.reset(new GemmTcK(size));
    else throw std::runtime_error("unknown kernel: " + name);
    // Inputs are initialised on the legacy default stream, but jobs run on non-blocking
    // green-context streams that do not wait for it: finish initialisation before any launch.
    if (cudaDeviceSynchronize() != cudaSuccess || cudaGetLastError() != cudaSuccess)
        throw std::runtime_error("kernel setup failed for " + name);
    return k;
}
