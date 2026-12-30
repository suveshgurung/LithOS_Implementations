// atomizer_checks.cu -- correctness checks of the atomizer, kept out of atomizer.cu (which holds only the
// pairs experiment).  Reuses the partitions, kernel sets, Task and plan() of atomizer.cu by including it.
//
//   ./atomizer_checks verify   --kernel-set <dir> [--kernels a,b,c]   atomized run == monolithic run (bitwise), every kernel
//   ./atomizer_checks check                                           the two partitions are SM-disjoint and of the right size
//   ./atomizer_checks overhead --kernel-set <dir> [--kernels a,b,c] [--metrics metrics.csv] [--reps 1] [--warmup 1]
//                              [--inflight 1] [--stat avg|min]
//                     atomization overhead of every kernel alone on the whole GPU: whole_ms vs atomization_ms
//
// Built by build.sh (when this file is present):
//   nvcc ... atomizer_checks.cu -o atomizer_checks -lcuda
#define ATOMIZER_NO_MAIN
#include "atomizer.cu"
#include <set>
#include <type_traits>

// Plain (untimed) launch of the blocks [lo, hi) of a kernel, of either kernel set.
template <class S>
static void launch_atom(typename S::Kernel& k, cudaStream_t s, uint32_t lo, uint32_t hi) {
    if constexpr (std::is_same_v<S, InitialSet>) kset_initial::launch_atom(k, s, lo, hi);
    else                                         kset_model::launch_atom(k, s, lo, hi);
}

static bool done(cudaEvent_t e) {
    cudaError_t r = cudaEventQuery(e);
    if (r == cudaSuccess) return true;
    if (r != cudaErrorNotReady) throw std::runtime_error(std::string("cudaEventQuery: ") + cudaGetErrorString(r));
    return false;
}

// ------------------------------------------------------------------------------- overhead
// Run one task alone on stream st until all of it has completed: one launch (atomized = false) or its atoms
// (atomized = true), plain launches (launch_atom, no atom signal), at most `inflight` of them submitted at a
// time, each followed by a completion event of the ring ev[0 .. inflight-1].  This check keeps its own stream
// and event ring: run_pair's launch-ahead (atom signals, two streams per partition) is not used here.
// Returns the GPU time in ms from the task's start event to its last completion event.
template <class S>
static double run_single(Task<S>& t, cudaStream_t st, cudaEvent_t* ev, int inflight, bool atomized, bool measured) {
    int issued = 0, retired = 0;
    t.cursor = 0; t.atomized = atomized; t.chunk = t.chunk0;
    cuda_ok(cudaDeviceSynchronize(), "sync before run");
    const std::string range = std::string(measured ? "single_" : "warmup_") + (atomized ? "ATOM_" : "WHOLE_") + t.name;
    nvtxRangePushA(range.c_str());
    cuda_ok(cudaEventRecord(t.start, st), "record start");
    while (t.cursor < t.B || retired < issued) {
        if (retired < issued) {                      // wait for the oldest atom, then retire every finished one
            cuda_ok(cudaEventSynchronize(ev[retired % inflight]), "cudaEventSynchronize");
            ++retired;
            while (retired < issued && done(ev[retired % inflight])) ++retired;
        }
        while (t.cursor < t.B && issued - retired < inflight) {
            if (atomized) {
                const uint32_t lo = t.cursor, hi = std::min(t.B, lo + t.chunk);
                launch_atom<S>(*t.k, st, lo, hi);
                t.cursor = hi;
            } else {
                t.k->launch(st);
                t.cursor = t.B;
            }
            cuda_ok(cudaGetLastError(), "launch");
            cuda_ok(cudaEventRecord(ev[issued % inflight], st), "cudaEventRecord");
            ++issued;
        }
    }
    nvtxRangePop();
    return gpu_ms(t.start, ev[(issued - 1) % inflight]);
}

// Atomization overhead of every kernel on the whole GPU (48 SMs): the kernel runs once as one launch and
// once as atoms, both on the same whole-GPU Green Context stream, so the only difference is the atomization.
// The atoms are cut as in a grown GC_ATOM_GROW run on the whole GPU: about latency(48 SMs) / ATOM_DURATION
// atoms, each a whole number of waves of 48 * occupancy blocks.
//   ./atomizer overhead --kernel-set <dir> [--kernels a,b,c] [--metrics metrics.csv] [--reps 1] [--warmup 1]
//                       [--inflight 1] [--stat avg|min]
// CSV on stdout: kernel_name,whole_ms,atomization_ms,atoms,overhead_pct
//   overhead_pct = 100 * (atomization_ms / whole_ms - 1)
template <class S>
static int cmd_overhead(Partitions &P) {
    std::vector<std::string> names = flag("kernels") ? split_csv(arg("kernels")) : S::kernel_names();
    load_metrics(arg("metrics", "./model_kernel_set_results/metrics.csv"));
    const int reps = std::max(1, iarg("reps", 1)), warmup = std::max(0, iarg("warmup", 1));
    const bool use_min = arg("stat", "avg") == "min";
    const int inflight = std::max(1, std::min(8, iarg("inflight", 1)));   // MAX_INFLIGHT is gone from constants.h

    cudaEvent_t events[8];
    for (auto& e : events) cuda_ok(cudaEventCreate(&e), "cudaEventCreate ring");
    cudaEvent_t start;
    cuda_ok(cudaEventCreate(&start), "cudaEventCreate start");
    cudaStream_t full = P.stream(0, P.n_atoms);          // whole GPU (all 48 SMs), used by both runs

    printf("kernel_name,whole_ms,atomization_ms,atoms,overhead_pct\n");
    for (auto& name : names) {
        fprintf(stderr, "overhead %s\n", name.c_str());
        auto k = S::make_kernel(name, 0);
        Task<S> t;
        t.name = name; t.k = k.get(); t.sms = TOTAL_SMS; t.occ = OCC.at(name);
        t.start = start;
        t.lat_full_ms = latency_ms(name, TOTAL_SMS);
        plan(t, num_atoms(t.lat_full_ms), TOTAL_SMS * t.occ);   // atoms of ~ATOM_DURATION, >= one wave of 48 SMs

        // load the kernel and its prelude into the whole-GPU context now, not inside a timed run
        t.k->launch(full); launch_atom<S>(*t.k, full, 0, 1);
        cuda_ok(cudaDeviceSynchronize(), "warm up the whole-GPU stream");

        double acc[2] = {0, 0}, cur[2];                  // whole, atomized
        for (int r = 0; r < warmup + reps; ++r) {
            const bool measured = r >= warmup;
            cur[0] = run_single(t, full, events, inflight, false, measured);
            cur[1] = run_single(t, full, events, inflight, true, measured);
            if (!measured) continue;
            for (int q = 0; q < 2; ++q)
                acc[q] = use_min ? (r == warmup ? cur[q] : std::min(acc[q], cur[q])) : acc[q] + cur[q];
        }
        if (!use_min) for (double& v : acc) v /= reps;
        printf("%s,%.4f,%.4f,%d,%.2f\n", name.c_str(), acc[0], acc[1], t.n, 100.0 * (acc[1] / acc[0] - 1.0));
        fflush(stdout);
        k->release();
    }
    for (auto& e : events) cudaEventDestroy(e);
    cudaEventDestroy(start);
    return 0;
}

// ------------------------------------------------------------------------------- verify
// Fills every buffer of a kernel with the same pseudo-random data twice: once the kernel runs as
// atoms, once as one piece.  If an atom were missing or overlapped, the buffers would differ
// (an output block never written keeps its random fill).
__global__ void fill_rand(uint32_t* p, size_t n, uint32_t seed) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint32_t x = (uint32_t)i * 2654435761u ^ seed;
        x ^= x >> 15; x *= 2246822519u; x ^= x >> 13;
        p[i] = (x & 0x807FFFFFu) | (127u << 23);      // floats in +-[1,2); also tame as fp16 pairs
    }
}
__global__ void hash_buf(const uint32_t* p, size_t n, unsigned long long* out) {
    unsigned long long h = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        h += ((unsigned long long)p[i] + 0x9E3779B97F4A7C15ull * (i + 1)) * 0xBF58476D1CE4E5B9ull;
    atomicAdd(out, h);
}
// Kernels of kernel-set-model-low-to-high list the buffers that must keep valid contents (index buffers, e.g.
// the ids of take) in fixed_bufs; verify must neither fill them with random data nor hash them.  The Kernel of
// kernel-sets-low-to-high has no fixed_bufs: nothing is fixed there (embedding_gather is handled by name).
template <class K, class = void> struct has_fixed_bufs : std::false_type {};
template <class K> struct has_fixed_bufs<K, std::void_t<decltype(std::declval<K&>().fixed_bufs)>> : std::true_type {};
template <class K>
static bool is_fixed_buf(K& k, void* p) {
    if constexpr (has_fixed_bufs<K>::value) return std::find(k.fixed_bufs.begin(), k.fixed_bufs.end(), p) != k.fixed_bufs.end();
    else return false;
}
template <class K>
static void for_each_buf(K& k, const std::string& name, void (*fn)(void*, size_t, void*), void* ctx) {
    for (size_t b = 0; b < k.bufs.size(); ++b) {
        if (name == "embedding_gather" && b == 0) continue;   // token ids must stay valid indices
        if (is_fixed_buf(k, k.bufs[b])) continue;             // index buffers (e.g. take's ids) must stay valid
        CUdeviceptr base = 0; size_t size = 0;
        CU_CHECK(cuMemGetAddressRange(&base, &size, (CUdeviceptr)k.bufs[b]));
        fn((void*)base, size & ~(size_t)3, ctx);
    }
}
template <class S>
static int cmd_verify(Partitions& P) {
    std::vector<std::string> names = flag("kernels") ? split_csv(arg("kernels")) : S::kernel_names();
    cudaStream_t st = P.stream(0, 5);                          // a 10-SM partition
    unsigned long long* d_hash; cuda_ok(cudaMalloc(&d_hash, 8), "cudaMalloc");
    int bad = 0;
    for (auto& name : names) {
        auto k = S::make_kernel(name, 0);
        Task<S> t; t.name = name; t.k = k.get();
        // plan(t, 7, 1);                                         // 7 atoms; the last one is shorter
		plan(t, INT_MAX, 1);                                     // smallest atoms: one unit each
        unsigned long long h[2];
        for (int mode = 0; mode < 2; ++mode) {
            for_each_buf(*k, name, [](void* p, size_t n, void*) { fill_rand<<<1024, 256>>>((uint32_t*)p, n / 4, 12345u); }, nullptr);
            cuda_ok(cudaDeviceSynchronize(), "fill");
            if (mode == 0) for (int i = 0; i < t.n; ++i) launch_atom<S>(*k, st, i * t.chunk, std::min(t.B, (i + 1) * t.chunk));
            else           k->launch(st);
            cuda_ok(cudaGetLastError(), "launch");
            cuda_ok(cudaDeviceSynchronize(), "run");
            cuda_ok(cudaMemset(d_hash, 0, 8), "memset");
            for_each_buf(*k, name, [](void* p, size_t n, void* d) { hash_buf<<<256, 256>>>((const uint32_t*)p, n / 4, (unsigned long long*)d); }, d_hash);
            cuda_ok(cudaDeviceSynchronize(), "hash");
            cuda_ok(cudaMemcpy(&h[mode], d_hash, 8, cudaMemcpyDeviceToHost), "memcpy");
        }
        printf("%-22s blocks=%-6u atoms=%d  %s\n", name.c_str(), t.B, t.n, h[0] == h[1] ? "OK" : "MISMATCH");
        bad += h[0] != h[1];
        k->release();
    }
    return bad ? 3 : 0;
}

// ------------------------------------------------------------------------------- check
__global__ void k_smid(int* out) {
    if (threadIdx.x == 0) {
        unsigned s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
        out[blockIdx.x] = (int)s;
        long long t = clock64(); while (clock64() - t < 100000) {}
    }
}
static std::set<int> sms_used(cudaStream_t st) {
    const int B = 2048; static int* d = nullptr; if (!d) cuda_ok(cudaMalloc(&d, B * 4), "cudaMalloc");
    k_smid<<<B, 64, 0, st>>>(d);
    cuda_ok(cudaStreamSynchronize(st), "k_smid");
    std::vector<int> h(B); cuda_ok(cudaMemcpy(h.data(), d, B * 4, cudaMemcpyDeviceToHost), "memcpy");
    return std::set<int>(h.begin(), h.end());
}
static int cmd_check(Partitions& P) {
    int bad = 0;
    for (int ka = 1; ka < P.n_atoms; ++ka) {
        auto sa = sms_used(P.stream(0, ka)), sb = sms_used(P.stream(ka, P.n_atoms - ka));
        std::vector<int> common; std::set_intersection(sa.begin(), sa.end(), sb.begin(), sb.end(), std::back_inserter(common));
        bool ok = (int)sa.size() == 2 * ka && (int)sb.size() == TOTAL_SMS - 2 * ka && common.empty();
        printf("split %2d + %2d : used %2zu + %2zu SMs, shared %zu  %s\n", 2 * ka, TOTAL_SMS - 2 * ka, sa.size(), sb.size(), common.size(), ok ? "OK" : "BAD");
        bad += !ok;
    }
    return bad ? 3 : 0;
}

int main(int argc, char** argv) {
    if (argc < 2) { printf("usage: atomizer_checks verify|overhead|check [--kernel-set <dir>] [--options]  (see the header of atomizer_checks.cu)\n"); return 1; }
    parse_args(argc, argv);
    const std::string cmd = argv[1];
    try {
        std::string ks;   // verify and overhead need a kernel set; check does not
        if (cmd == "verify" || cmd == "overhead") ks = kernel_set_name(arg("kernel-set"));
        Partitions P; P.init();
        if (cmd == "verify") return ks == InitialSet::NAME ? cmd_verify<InitialSet>(P) : cmd_verify<ModelSet>(P);
        if (cmd == "overhead") return ks == InitialSet::NAME ? cmd_overhead<InitialSet>(P) : cmd_overhead<ModelSet>(P);
        if (cmd == "check") return cmd_check(P);
    } catch (std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
    fprintf(stderr, "unknown command %s\n", cmd.c_str());
    return 1;
}
