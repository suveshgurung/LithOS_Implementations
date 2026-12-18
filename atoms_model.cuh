// atoms_model.cuh -- the kernel atomizer (LithOS, SOSP '25, Sec. 5.4) for the kernels of
// ~/kernel_coscheduling/kernel-set-model-low-to-high/kernels.  Counterpart of atoms.cuh, built by
// build_model_kernel_set.sh; it wraps kernels_model.cuh instead of kernels.cuh.
//
// An atom is a range [lo, hi) of the X axis of ONE launch of a kernel (see kernels_model.cuh: the
// kernels of this set read bx = blockIdx.x + low and return when bx >= low + gridDim.x; blockIdx.y/.z are the
// real ones).  An atom is therefore launched with the sub-grid (hi - lo, gy, gz): only the blocks of
// the atom exist, there are no early-exit blocks.  Launching all atoms of a kernel (disjoint ranges
// covering [0, gx)) executes every block exactly once.
//
// As in atoms.cuh, the kernels are not launched directly: build.sh generates
// gen/kernel-set-model-low-to-high/<kernel>.cuh (the header with every __global__ kernel turned into an inlined __device__
// function) and each atom_<kernel> below is the prelude kernel that calls that body.  The body
// reads blockIdx of the prelude, so the prelude must be launched with the sub-grid above.
//
// To add a kernel: include its generated header in a ka_ namespace below (+ #undef its guard),
// write one atom_<kernel> wrapper and add one branch to launch_atom().
#pragma once
#include "kernels_model.cuh"   // Kernel structs (buffers, grid), make_kernel()

// kernels_model.cuh left every include guard undone, so these copies are really included.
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

// ------------------------------------------------------------------ prelude kernels
// Same template arguments as the stand-alone launches in kernels_model.cuh.
template <unsigned KS>
__global__ void atom_conv(int CIN, int COUT, int H, int W, int stride, int pad, const float* in,
                          const float* weight, float* out, int low) {
    ka_conv::conv<KS, 32, 64, 16, 4, 4>(CIN, COUT, H, W, stride, pad, in, weight, out, low);
}
template <unsigned KS>
__global__ void atom_conv_bn_relu(int CIN, int COUT, int H, int W, int stride, int pad, const float* in,
                                  const float* weight, const float* mean, const float* std, const float* gamma,
                                  const float* beta, float* out, int low) {
    ka_conv_bn_relu::conv_bn_relu<KS, 32, 64, 16, 4, 4>(CIN, COUT, H, W, stride, pad, in, weight, mean, std, gamma, beta,
                                                        out, low);
}
template <unsigned KS>
__global__ void atom_conv_bn_residual(int CIN, int COUT, int H, int W, int stride, int pad, const float* in,
                                      const float* weight, const float* mean, const float* std, const float* gamma,
                                      const float* beta, const float* residual, float* out, int low) {
    ka_conv_bn_residual::conv_bn_residual<KS, 32, 64, 16, 4, 4>(CIN, COUT, H, W, stride, pad, in, weight, mean, std,
                                                                gamma, beta, residual, out, low);
}
__global__ void atom_max_pool2d(int NC, int H, int W, int stride, int pad, const float* in, float* out,
                                int low) {
    ka_max_pool2d::max_pool2d<3, 1024>(NC, H, W, stride, pad, in, out, low);
}
__global__ void atom_mean(int NC, int HW, const float* in, float* out, int low) {
    ka_mean::mean<8>(NC, HW, in, out, low);
}
__global__ void atom_take(int T, int D, const int* ids, const float* table, float* out, int low) {
    ka_take::take<1024>(T, D, ids, table, out, low);
}
__global__ void atom_add(int n, const float* a, const float* b, float* out, int low) {
    ka_add::add<1024>(n, a, b, out, low);
}
__global__ void atom_gelu(int n, const float* in, float* out, int low) {
    ka_gelu::gelu<1024>(n, in, out, low);
}
__global__ void atom_transpose12(int A, int B, int C, int D, const float* in, float* out, int low) {
    ka_transpose12::transpose12<256>(A, B, C, D, in, out, low);
}
__global__ void atom_layer_norm(int ROWS, int D, float eps, const float* x, const float* gamma, const float* beta,
                                float* out, int low) {
    ka_layer_norm::layer_norm<256>(ROWS, D, eps, x, gamma, beta, out, low);
}
__global__ void atom_softmax(int ROWS, int D, const float* x, const signed char* valid, float* out, int low) {
    ka_softmax::softmax<256>(ROWS, D, x, valid, out, low);
}
__global__ void atom_row_any(int ROWS, int D, const float* x, signed char* out, int low) {
    ka_row_any::row_any<8>(ROWS, D, x, out, low);
}
__global__ void atom_gemm(int M, int N, int K, const float* A, const float* B, float* C, int low) {
    ka_gemm::gemm<128, 128, 8, 8, 8>(M, N, K, A, B, C, low);
}
__global__ void atom_gemm_tc(int M, int N, int K, const __half* A, const __half* B, float* C, int low) {
    ka_gemm_tc::gemm_tc<128, 128, 32, 2, 4>(M, N, K, A, B, C, low);
}

// Launch atom [lo, hi) of kernel k on stream s: the units lo..hi-1 of the x axis of the grid (same
// arguments as k.launch()).  [lo, hi) is in the units of k.grid_dim().x.
inline void launch_atom(Kernel& k, cudaStream_t s, uint32_t lo, uint32_t hi) {
    if (hi <= lo) return;
    dim3 g = k.full_grid();
    g.x = hi - lo;                       // only the blocks of the atom; y and z are unchanged
    const dim3 b = k.block_dim();
    const int l = (int)lo;               // high is not passed: the kernels use low + gridDim.x = hi
    if (auto* p = dynamic_cast<ConvK*>(&k)) {
        if (p->kind == CONV_PLAIN) {
            if (p->ks == 1) atom_conv<1><<<g, b, 0, s>>>(p->CIN, p->COUT, p->H, p->W, p->stride, p->pad, p->in, p->w, p->out, l);
            else            atom_conv<3><<<g, b, 0, s>>>(p->CIN, p->COUT, p->H, p->W, p->stride, p->pad, p->in, p->w, p->out, l);
        } else if (p->kind == CONV_BN_RELU) {
            if (p->ks == 1) atom_conv_bn_relu<1><<<g, b, 0, s>>>(p->CIN, p->COUT, p->H, p->W, p->stride, p->pad, p->in, p->w, p->mean, p->stdv, p->gamma, p->beta, p->out, l);
            else            atom_conv_bn_relu<3><<<g, b, 0, s>>>(p->CIN, p->COUT, p->H, p->W, p->stride, p->pad, p->in, p->w, p->mean, p->stdv, p->gamma, p->beta, p->out, l);
        } else {
            if (p->ks == 1) atom_conv_bn_residual<1><<<g, b, 0, s>>>(p->CIN, p->COUT, p->H, p->W, p->stride, p->pad, p->in, p->w, p->mean, p->stdv, p->gamma, p->beta, p->res, p->out, l);
            else            atom_conv_bn_residual<3><<<g, b, 0, s>>>(p->CIN, p->COUT, p->H, p->W, p->stride, p->pad, p->in, p->w, p->mean, p->stdv, p->gamma, p->beta, p->res, p->out, l);
        }
    }
    else if (auto* p = dynamic_cast<PoolK*>(&k))
        atom_max_pool2d<<<g, b, 0, s>>>(p->NC(), p->H, p->W, p->stride, p->pad, p->in, p->out, l);
    else if (auto* p = dynamic_cast<MeanK*>(&k))
        atom_mean<<<g, b, 0, s>>>(p->NC(), p->HW, p->in, p->out, l);
    else if (auto* p = dynamic_cast<TakeK*>(&k))
        atom_take<<<g, b, 0, s>>>(p->T, p->D, p->ids, p->table, p->out, l);
    else if (auto* p = dynamic_cast<AddK*>(&k))
        atom_add<<<g, b, 0, s>>>(p->n, p->a, p->b, p->out, l);
    else if (auto* p = dynamic_cast<GeluK*>(&k))
        atom_gelu<<<g, b, 0, s>>>(p->n, p->x, p->out, l);
    else if (auto* p = dynamic_cast<Transpose12K*>(&k))
        atom_transpose12<<<g, b, 0, s>>>(p->A, p->B, p->C, p->D, p->in, p->out, l);
    else if (auto* p = dynamic_cast<LayerNormK*>(&k))
        atom_layer_norm<<<g, b, 0, s>>>(p->ROWS, p->D, 1e-5f, p->x, p->gamma, p->beta, p->out, l);
    else if (auto* p = dynamic_cast<SoftmaxK*>(&k))
        atom_softmax<<<g, b, 0, s>>>(p->ROWS, p->D, p->x, p->valid, p->out, l);
    else if (auto* p = dynamic_cast<RowAnyK*>(&k))
        atom_row_any<<<g, b, 0, s>>>(p->ROWS, p->D, p->x, p->out, l);
    else if (auto* p = dynamic_cast<GemmK*>(&k))
        atom_gemm<<<g, b, 0, s>>>(p->M, p->N, p->K, p->A, p->B, p->C, l);
    else if (auto* p = dynamic_cast<GemmTcK*>(&k))
        atom_gemm_tc<<<g, b, 0, s>>>(p->M, p->N, p->K, p->A, p->B, p->C, l);
    else
        throw std::runtime_error("launch_atom: unknown kernel type");
}
