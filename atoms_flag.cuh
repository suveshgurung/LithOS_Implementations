// atoms_flag.cuh -- the prelude kernels of atoms.cuh (kernel-sets-low-to-high) with the atom signal of
// atom_signal.cuh, for the launch-ahead scheduling of atomizer.cu.  atoms.cuh is left as it is; this file is
// included right after it (same namespace), so the ka_ device bodies and the Kernel structs are those of atoms.cuh.
//
// atomf_<kernel> runs exactly the body of atom_<kernel> (same block range: a 1-D grid of hi - lo blocks,
// block b runs linear block lo + b), then waits for every thread of the block (__syncthreads(); threads that
// returned early from the body return from the inlined function only) and its first thread counts the block
// in the atom's device counter (atom_signal()); the atom sets its two host flags.  sig.count == nullptr: no signal.
//
// To add a kernel: as in atoms.cuh, plus one atomf_<kernel> below and one line in launch_atom_flagged().
#pragma once

#define KA_DONE(BODY)                                                                           \
    BODY;                                                                                       \
    __syncthreads();                                                                            \
    if (threadIdx.x == 0) atom_signal(sig);

__global__ void __launch_bounds__(ks_gemm::THREADS)
atomf_gemm(const half* __restrict__ A, const half* __restrict__ B, float* __restrict__ C,
           int M, int N, int K, uint32_t lo, AtomSignal sig) {
    KA_DONE(ka_gemm::gemm_fp16_tc(A, B, C, M, N, K, lo))
}
__global__ void __launch_bounds__(ks_conv::THREADS)
atomf_conv(const half* __restrict__ In, const half* __restrict__ Wt, float* __restrict__ Out,
           int Nb, int H, int W, int C, int Kout, uint32_t lo, AtomSignal sig) {
    KA_DONE(ka_conv::conv3x3_fp16_tc(In, Wt, Out, Nb, H, W, C, Kout, lo))
}
__global__ void __launch_bounds__(ks_decode::THREADS, 10)   // 10 blocks/SM, as the stand-alone kernel
atomf_decode(const half* __restrict__ A, const half* __restrict__ B, float* __restrict__ C,
             int N, int K, uint32_t lo, AtomSignal sig) {
    KA_DONE(ka_decode::decode_gemm_fp16_tc(A, B, C, N, K, lo))
}
__global__ void __launch_bounds__(ks_embed::THREADS)
atomf_embed(const int* __restrict__ ids, const float4* __restrict__ table, float4* __restrict__ out,
            int tokens, int d4, uint32_t lo, AtomSignal sig) {
    KA_DONE(ka_embed::embedding_gather(ids, table, out, tokens, d4, lo))
}
__global__ void __launch_bounds__(ks_gelu::THREADS)
atomf_gelu(const float4* __restrict__ in, float4* __restrict__ out, long n4, uint32_t lo, AtomSignal sig) {
    KA_DONE(ka_gelu::gelu(in, out, n4, lo))
}
__global__ void __launch_bounds__(ks_silu::THREADS)
atomf_silu(const float4* __restrict__ in, float4* __restrict__ out, long n4, uint32_t lo, AtomSignal sig) {
    KA_DONE(ka_silu::silu(in, out, n4, lo))
}
__global__ void __launch_bounds__(ks_layernorm::THREADS)
atomf_layernorm(const float4* __restrict__ x, const float4* __restrict__ gamma, const float4* __restrict__ beta,
                float4* __restrict__ y, int rows, float eps, uint32_t lo, AtomSignal sig) {
    KA_DONE(ka_layernorm::layernorm(x, gamma, beta, y, rows, eps, lo))
}
__global__ void __launch_bounds__(ks_mriq::THREADS)
atomf_mriq(const float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ z,
           const ka_mriq::KSample* __restrict__ ks, int numK, float* __restrict__ Qr,
           float* __restrict__ Qi, int numX, uint32_t lo, AtomSignal sig) {
    KA_DONE(ka_mriq::mriq(x, y, z, ks, numK, Qr, Qi, numX, lo))
}
__global__ void __launch_bounds__(ks_nbody::THREADS)
atomf_nbody(const float4* __restrict__ pos, float4* __restrict__ acc, int n, float eps2,
            uint32_t lo, AtomSignal sig) {
    KA_DONE(ka_nbody::nbody(pos, acc, n, eps2, lo))
}
__global__ void __launch_bounds__(ks_residual::THREADS)
atomf_residual(const float4* __restrict__ x, const float4* __restrict__ res, const float4* __restrict__ bias,
               float4* __restrict__ out, long n4, int c4, uint32_t lo, AtomSignal sig) {
    KA_DONE(ka_residual::residual_add_relu(x, res, bias, out, n4, c4, lo))
}
__global__ void __launch_bounds__(ks_roll::THREADS)
atomf_roll(const float* __restrict__ in, float* __restrict__ out, int B, int S, int H,
           int sb, int ss, int sh, uint32_t lo, AtomSignal sig) {
    KA_DONE(ka_roll::roll3d(in, out, B, S, H, sb, ss, sh, lo))
}
__global__ void __launch_bounds__(ks_sha256::THREADS)
atomf_sha256(const uint32_t* __restrict__ seeds, uint32_t* __restrict__ digests, int n, int rounds,
             uint32_t lo, AtomSignal sig) {
    KA_DONE(ka_sha256::sha256_chain(seeds, digests, n, rounds, lo))
}
#undef KA_DONE

// Launch atom [lo, hi) of kernel k on stream s through the flagged preludes (same blocks and arguments as
// launch_atom() of atoms.cuh), with the atom signal sig.
inline void launch_atom_flagged(Kernel& k, cudaStream_t s, uint32_t lo, uint32_t hi, AtomSignal sig) {
    if (hi <= lo) return;
    const dim3 g(hi - lo);
    const unsigned t = (unsigned)k.block_size();
    if (auto* p = dynamic_cast<GemmK*>(&k))
        atomf_gemm<<<g, t, 0, s>>>(p->A, p->B, p->C, p->M, p->N, p->K, lo, sig);
    else if (auto* p = dynamic_cast<ConvK*>(&k))
        atomf_conv<<<g, t, 0, s>>>(p->In, p->Wt, p->Out, p->Nb, p->H, p->W, p->C, p->Kout, lo, sig);
    else if (auto* p = dynamic_cast<MriqK*>(&k))
        atomf_mriq<<<g, t, 0, s>>>(p->x, p->y, p->z, (const ka_mriq::KSample*)p->ks, p->numK, p->Qr, p->Qi, p->numX, lo, sig);
    else if (auto* p = dynamic_cast<NBodyK*>(&k))
        atomf_nbody<<<g, t, 0, s>>>(p->pos, p->acc, p->n, 0.01f, lo, sig);
    else if (auto* p = dynamic_cast<Sha256K*>(&k))
        atomf_sha256<<<g, t, 0, s>>>(p->seeds, p->digests, p->n, p->rounds, lo, sig);
    else if (auto* p = dynamic_cast<DecodeK*>(&k))
        atomf_decode<<<g, t, 0, s>>>(p->A, p->B, p->C, p->N, p->K, lo, sig);
    else if (auto* p = dynamic_cast<EmbedK*>(&k))
        atomf_embed<<<g, t, 0, s>>>(p->ids, p->table, p->out, p->tokens, p->d4, lo, sig);
    else if (auto* p = dynamic_cast<GeluSiluK*>(&k)) {
        if (p->silu) atomf_silu<<<g, t, 0, s>>>(p->in, p->out, p->n4, lo, sig);
        else         atomf_gelu<<<g, t, 0, s>>>(p->in, p->out, p->n4, lo, sig);
    }
    else if (auto* p = dynamic_cast<LayerNormK*>(&k))
        atomf_layernorm<<<g, t, 0, s>>>(p->x, p->g, p->b, p->y, p->rows, 1e-5f, lo, sig);
    else if (auto* p = dynamic_cast<ResidualK*>(&k))
        atomf_residual<<<g, t, 0, s>>>(p->x, p->res, p->bias, p->out, p->n4, p->c4, lo, sig);
    else if (auto* p = dynamic_cast<RollK*>(&k))
        atomf_roll<<<g, t, 0, s>>>(p->in, p->out, p->B, p->S, p->H, 3, 7, 11, lo, sig);
    else
        throw std::runtime_error("launch_atom_flagged: unknown kernel type");
}
