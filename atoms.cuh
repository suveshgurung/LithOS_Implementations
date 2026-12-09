// atoms.cuh -- the kernel atomizer (LithOS, SOSP '25, Sec. 5.4), basic version.
//
// An atom is a range [lo, hi) of the linearised thread-block indices of ONE launch of a kernel.
// As in LithOS's prelude kernel (Algorithm 1) an atom is launched with the ORIGINAL grid and block
// size; every block computes its linear index and exits at once unless it lies in [lo, hi), in
// which case it runs the original kernel body.  Launching all atoms of a kernel (disjoint ranges
// that cover [0, B)) executes every block exactly once.
//
// LithOS jumps from the prelude to the original entry point by patching the QMD.  We own the
// sources, so instead build.sh generates gen/<kernel>.cuh (the kernel-set file without main(),
// its __global__ kernel turned into a __device__ function) and each atom_<kernel> below is the
// prelude: it filters the block and calls that body.  Shared memory of the atom kernels equals
// the stand-alone kernels' and registers are equal or one more (cuobjdump --dump-resource-usage
// atomizer); only decode_gemm grew from 48 to 52 registers, which cost it one resident block
// per SM (10 -> 9), so its prelude carries a minBlocks hint to keep 10.
//
// To add a kernel: add its file to build.sh, include it in a ka_ namespace below, write one
// atom_<kernel> wrapper and one line in launch_atom().
#pragma once
#include "../dymanic_paritioning_GC/kernels.cuh"   // Kernel structs (buffers, grid), make_kernel()

namespace ka_gemm      {
#include "gen/gemm_fp16_tc.cuh"
}
#include "../dymanic_paritioning_GC/ks_undef.h"
namespace ka_conv      {
#include "gen/conv3x3_fp16_tc.cuh"
}
#include "../dymanic_paritioning_GC/ks_undef.h"
namespace ka_decode    {
#include "gen/decode_gemm_fp16_tc.cuh"
}
#include "../dymanic_paritioning_GC/ks_undef.h"
namespace ka_embed     {
#include "gen/embedding_gather.cuh"
}
#include "../dymanic_paritioning_GC/ks_undef.h"
namespace ka_gelu      {
#include "gen/gelu.cuh"
}
#include "../dymanic_paritioning_GC/ks_undef.h"
namespace ka_layernorm {
#include "gen/layernorm.cuh"
}
#include "../dymanic_paritioning_GC/ks_undef.h"
namespace ka_mriq      {
#include "gen/mriq.cuh"
}
#include "../dymanic_paritioning_GC/ks_undef.h"
namespace ka_nbody     {
#include "gen/nbody.cuh"
}
#include "../dymanic_paritioning_GC/ks_undef.h"
namespace ka_residual  {
#include "gen/residual_add_relu.cuh"
}
#include "../dymanic_paritioning_GC/ks_undef.h"
namespace ka_roll      {
#include "gen/roll.cuh"
}
#include "../dymanic_paritioning_GC/ks_undef.h"
namespace ka_sha256    {
#include "gen/sha256.cuh"
}
#include "../dymanic_paritioning_GC/ks_undef.h"
namespace ka_silu      {
#include "gen/silu.cuh"
}
#include "../dymanic_paritioning_GC/ks_undef.h"

// Linear block index, exactly as in LithOS Algorithm 1.
__device__ __forceinline__ bool in_atom(uint32_t lo, uint32_t hi) {
    uint32_t b = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    return b >= lo && b < hi;
}

// ------------------------------------------------------------------ prelude kernels
__global__ void __launch_bounds__(ks_gemm::THREADS)
atom_gemm(const half* __restrict__ A, const half* __restrict__ B, float* __restrict__ C,
          int M, int N, int K, uint32_t lo, uint32_t hi) {
    if (!in_atom(lo, hi)) return;
    ka_gemm::gemm_fp16_tc(A, B, C, M, N, K);
}
__global__ void __launch_bounds__(ks_conv::THREADS)
atom_conv(const half* __restrict__ In, const half* __restrict__ Wt, float* __restrict__ Out,
          int Nb, int H, int W, int C, int Kout, uint32_t lo, uint32_t hi) {
    if (!in_atom(lo, hi)) return;
    ka_conv::conv3x3_fp16_tc(In, Wt, Out, Nb, H, W, C, Kout);
}
__global__ void __launch_bounds__(ks_decode::THREADS, 10)   // 10 blocks/SM, as the stand-alone kernel
atom_decode(const half* __restrict__ A, const half* __restrict__ B, float* __restrict__ C,
            int N, int K, uint32_t lo, uint32_t hi) {
    if (!in_atom(lo, hi)) return;
    ka_decode::decode_gemm_fp16_tc(A, B, C, N, K);
}
__global__ void __launch_bounds__(ks_embed::THREADS)
atom_embed(const int* __restrict__ ids, const float4* __restrict__ table, float4* __restrict__ out,
           int tokens, int d4, uint32_t lo, uint32_t hi) {
    if (!in_atom(lo, hi)) return;
    ka_embed::embedding_gather(ids, table, out, tokens, d4);
}
__global__ void __launch_bounds__(ks_gelu::THREADS)
atom_gelu(const float4* __restrict__ in, float4* __restrict__ out, long n4, uint32_t lo, uint32_t hi) {
    if (!in_atom(lo, hi)) return;
    ka_gelu::gelu(in, out, n4);
}
__global__ void __launch_bounds__(ks_silu::THREADS)
atom_silu(const float4* __restrict__ in, float4* __restrict__ out, long n4, uint32_t lo, uint32_t hi) {
    if (!in_atom(lo, hi)) return;
    ka_silu::silu(in, out, n4);
}
__global__ void __launch_bounds__(ks_layernorm::THREADS)
atom_layernorm(const float4* __restrict__ x, const float4* __restrict__ gamma, const float4* __restrict__ beta,
               float4* __restrict__ y, int rows, float eps, uint32_t lo, uint32_t hi) {
    if (!in_atom(lo, hi)) return;
    ka_layernorm::layernorm(x, gamma, beta, y, rows, eps);
}
__global__ void __launch_bounds__(ks_mriq::THREADS)
atom_mriq(const float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ z,
          const ka_mriq::KSample* __restrict__ ks, int numK, float* __restrict__ Qr,
          float* __restrict__ Qi, int numX, uint32_t lo, uint32_t hi) {
    if (!in_atom(lo, hi)) return;
    ka_mriq::mriq(x, y, z, ks, numK, Qr, Qi, numX);
}
__global__ void __launch_bounds__(ks_nbody::THREADS)
atom_nbody(const float4* __restrict__ pos, float4* __restrict__ acc, int n, float eps2,
           uint32_t lo, uint32_t hi) {
    if (!in_atom(lo, hi)) return;
    ka_nbody::nbody(pos, acc, n, eps2);
}
__global__ void __launch_bounds__(ks_residual::THREADS)
atom_residual(const float4* __restrict__ x, const float4* __restrict__ res, const float4* __restrict__ bias,
              float4* __restrict__ out, long n4, int c4, uint32_t lo, uint32_t hi) {
    if (!in_atom(lo, hi)) return;
    ka_residual::residual_add_relu(x, res, bias, out, n4, c4);
}
__global__ void __launch_bounds__(ks_roll::THREADS)
atom_roll(const float* __restrict__ in, float* __restrict__ out, int B, int S, int H,
          int sb, int ss, int sh, uint32_t lo, uint32_t hi) {
    if (!in_atom(lo, hi)) return;
    ka_roll::roll3d(in, out, B, S, H, sb, ss, sh);
}
__global__ void __launch_bounds__(ks_sha256::THREADS)
atom_sha256(const uint32_t* __restrict__ seeds, uint32_t* __restrict__ digests, int n, int rounds,
            uint32_t lo, uint32_t hi) {
    if (!in_atom(lo, hi)) return;
    ka_sha256::sha256_chain(seeds, digests, n, rounds);
}

// Launch atom [lo, hi) of kernel k on stream s (same arguments as k.launch()).
inline void launch_atom(Kernel& k, cudaStream_t s, uint32_t lo, uint32_t hi) {
    const dim3 g = k.grid_dim();
    const unsigned t = (unsigned)k.block_size();
    if (auto* p = dynamic_cast<GemmK*>(&k))
        atom_gemm<<<g, t, 0, s>>>(p->A, p->B, p->C, p->M, p->N, p->K, lo, hi);
    else if (auto* p = dynamic_cast<ConvK*>(&k))
        atom_conv<<<g, t, 0, s>>>(p->In, p->Wt, p->Out, p->Nb, p->H, p->W, p->C, p->Kout, lo, hi);
    else if (auto* p = dynamic_cast<MriqK*>(&k))
        atom_mriq<<<g, t, 0, s>>>(p->x, p->y, p->z, (const ka_mriq::KSample*)p->ks, p->numK, p->Qr, p->Qi, p->numX, lo, hi);
    else if (auto* p = dynamic_cast<NBodyK*>(&k))
        atom_nbody<<<g, t, 0, s>>>(p->pos, p->acc, p->n, 0.01f, lo, hi);
    else if (auto* p = dynamic_cast<Sha256K*>(&k))
        atom_sha256<<<g, t, 0, s>>>(p->seeds, p->digests, p->n, p->rounds, lo, hi);
    else if (auto* p = dynamic_cast<DecodeK*>(&k))
        atom_decode<<<g, t, 0, s>>>(p->A, p->B, p->C, p->N, p->K, lo, hi);
    else if (auto* p = dynamic_cast<EmbedK*>(&k))
        atom_embed<<<g, t, 0, s>>>(p->ids, p->table, p->out, p->tokens, p->d4, lo, hi);
    else if (auto* p = dynamic_cast<GeluSiluK*>(&k)) {
        if (p->silu) atom_silu<<<g, t, 0, s>>>(p->in, p->out, p->n4, lo, hi);
        else         atom_gelu<<<g, t, 0, s>>>(p->in, p->out, p->n4, lo, hi);
    }
    else if (auto* p = dynamic_cast<LayerNormK*>(&k))
        atom_layernorm<<<g, t, 0, s>>>(p->x, p->g, p->b, p->y, p->rows, 1e-5f, lo, hi);
    else if (auto* p = dynamic_cast<ResidualK*>(&k))
        atom_residual<<<g, t, 0, s>>>(p->x, p->res, p->bias, p->out, p->n4, p->c4, lo, hi);
    else if (auto* p = dynamic_cast<RollK*>(&k))
        atom_roll<<<g, t, 0, s>>>(p->in, p->out, p->B, p->S, p->H, 3, 7, 11, lo, hi);
    else
        throw std::runtime_error("launch_atom: unknown kernel type");
}
