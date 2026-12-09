// atomizer.cu -- basic LithOS-style kernel atomizer (SOSP '25, Sec. 5.4) on Green Contexts, and the
// experiment "run a pair of atomized kernels on complementary SM partitions".
//
//   ./atomizer pairs  [--kernels a,b,c] [--metrics metrics.csv] [--reps 3] [--warmup 1] [--inflight 1]
//                     [--stat avg|min]
//   ./atomizer verify [--kernels a,b,c]     atomized run == monolithic run (bitwise), every kernel
//   ./atomizer check                        the two partitions are SM-disjoint and of the right size
//
// pairs: for every pair of kernels (A, B) and every split s = 2, 4, ..., 46, A runs on s SMs and B
// on 48 - s SMs (two disjoint Green Contexts, so A goes 2 -> 46 while B goes 46 -> 2; both orders
// of a pair are covered by the sweep).  Each kernel is cut into atoms (atoms.cuh) and the atoms of
// a kernel are submitted one after the other to its partition's stream, at most --inflight at a
// time, by one host thread that polls the completion events.  A CSV row per (pair, split) goes to
// stdout; progress goes to stderr.
//
// Number of atoms (no latency predictor yet): the latency of the kernel on its partition is read
// from metrics.csv (the sweep) and divided by ATOM_DURATION (constants.h).  An atom is made of
// whole waves, i.e. a multiple of sms * occupancy blocks (occupancy = blocks per SM, also read from
// metrics.csv): a smaller atom leaves block slots of its partition empty, and a few resident blocks
// per SM run much slower than a full SM (3x slower atoms for sha256 with one block per SM).  This
// bounds the number of atoms of the few-block kernels, and of every kernel on a large partition.
//
// Columns: sweep_ms = max of the two isolated latencies in metrics.csv; mono_ms / atomized_ms =
// makespan of the pair measured here without / with atomization; finish_*_ms = when each kernel
// finished in the atomized run; overhead_pct = 100 * (atomized_ms / mono_ms - 1).  Each is the mean
// over --reps runs (--stat min: the minimum, less sensitive to other users of the GPU).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#include <cuda.h>
#include "atoms.cuh"
#include "constants.h"

// ------------------------------------------------------------------------------- helpers
static std::map<std::string, std::string> ARGS;
static std::string arg(const std::string& k, const std::string& d = "") { auto it = ARGS.find(k); return it == ARGS.end() ? d : it->second; }
static int iarg(const std::string& k, int d) { return ARGS.count(k) ? std::stoi(ARGS[k]) : d; }
static bool flag(const std::string& k) { return ARGS.count(k) > 0; }
static std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> v; std::stringstream ss(s); std::string x;
    while (std::getline(ss, x, ',')) if (!x.empty()) v.push_back(x);
    return v;
}
static double now_ms() {
    static auto t0 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
static void cuda_ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
#define CU_CHECK(x)                                                                          \
    do {                                                                                     \
        CUresult rc_ = (x);                                                                  \
        if (rc_ != CUDA_SUCCESS) {                                                           \
            const char* s_ = nullptr; cuGetErrorString(rc_, &s_);                           \
            throw std::runtime_error(std::string(#x) + " failed: " + std::to_string(rc_) + " " + (s_ ? s_ : "")); \
        }                                                                                    \
    } while (0)

// ------------------------------------------------------------------------------- partitions
// The device is split once into 24 two-SM atoms; a partition is a run of consecutive atoms with its
// own Green Context and stream, created on first use (~1.2 ms each).  Atom runs [0, k) and
// [k, 24) are disjoint, so A on the first k atoms and B on the rest never share an SM.
struct Partitions {
    std::vector<CUdevResource> sm;               // the two-SM atoms. Basically the smallest unit of split of the total number of SMs.
    std::map<std::pair<int, int>, cudaStream_t> streams;
    int n_atoms = 0;
    CUdevice dev = 0;

    void init() {
        cudaFree(0);                             // primary context (the kernels' buffers live there)
        CU_CHECK(cuInit(0));
        CU_CHECK(cuDeviceGet(&dev, 0));
        CUdevResource all;
        CU_CHECK(cuDeviceGetDevResource(dev, &all, CU_DEV_RESOURCE_TYPE_SM));
        if ((int)all.sm.smCount != TOTAL_SMS) throw std::runtime_error("device does not have TOTAL_SMS SMs (constants.h)");
        unsigned nb = TOTAL_SMS / 2;
        sm.resize(nb);
        CU_CHECK(cuDevSmResourceSplitByCount(sm.data(), &nb, &all, nullptr, 0, 2));
        if ((int)nb != TOTAL_SMS / 2) throw std::runtime_error("cannot split the device into two-SM atoms");
        for (auto& r : sm) if (r.sm.smCount != 2) throw std::runtime_error("atom is not 2 SMs");
        n_atoms = (int)nb;
    }
    cudaStream_t stream(int first, int count) {  // atoms [first, first + count)
        auto key = std::make_pair(first, count);
        auto it = streams.find(key);
        if (it != streams.end()) return it->second;
        CUdevResourceDesc desc; CUgreenCtx gc; CUstream s;
        CU_CHECK(cuDevResourceGenerateDesc(&desc, &sm[first], (unsigned)count));
        CU_CHECK(cuGreenCtxCreate(&gc, desc, dev, CU_GREEN_CTX_DEFAULT_STREAM));
        CU_CHECK(cuGreenCtxStreamCreate(&s, gc, CU_STREAM_NON_BLOCKING, 0));
        return streams[key] = (cudaStream_t)s;
    }
};

// ------------------------------------------------------------------------------- sweep latencies
static std::map<std::pair<std::string, int>, double> LAT_MS;   // (kernel, sms) -> avg_ms of metrics.csv
static std::map<std::string, int> OCC;                         // kernel -> resident blocks per SM (occupancy)
static void load_metrics(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path + " (run from this folder or pass --metrics)");
    std::string line; std::getline(in, line);    // kernel,sms,avg_ms,min_ms,max_ms,grid_x,grid_y,grid_z,n_threads,occupancy
    while (std::getline(in, line)) {
        std::stringstream ss(line); std::string f[10];
        for (auto& x : f) std::getline(ss, x, ',');
        if (f[9].empty()) continue;
        LAT_MS[{f[0], std::stoi(f[1])}] = std::stod(f[2]);
        OCC[f[0]] = std::stoi(f[9]);
    }
}
static double latency_ms(const std::string& name, int sms) {
    auto it = LAT_MS.find({name, sms});
    if (it == LAT_MS.end()) throw std::runtime_error("no row for " + name + " at " + std::to_string(sms) + " SMs in the metrics file");
    return it->second;
}

// ------------------------------------------------------------------------------- atoms of a launch
static int num_atoms(const std::string& name, int sms) {   // wanted number of atoms
    return std::max(1, (int)std::ceil(latency_ms(name, sms) * 1000.0 / ATOM_DURATION));
}

struct Task {
    std::string name; Kernel* k = nullptr; cudaStream_t st = nullptr; int sms = 0;
    uint32_t B = 0, chunk = 0; int n = 1;         // blocks, blocks per atom, atoms
    cudaEvent_t ev[8];                            // ring of completion events (>= inflight)
    int issued = 0, retired = 0, total = 1; bool atomized = true; double finish = -1;
};
// Cut the B blocks of t into about `want` atoms made of whole waves (multiples of `wave` blocks;
// the last atom takes the remainder).  wave = 1 gives atoms of equal size.
static void plan(Task& t, int want, int wave) {
    dim3 g = t.k->grid_dim();
    t.B = g.x * g.y * g.z;
    int n = std::max(1, std::min<int>(want, (int)t.B / wave));
    uint32_t chunk = (t.B + n - 1) / n;
    chunk = (chunk + wave - 1) / wave * wave;
    t.chunk = std::min(chunk, t.B);
    t.n = (int)((t.B + t.chunk - 1) / t.chunk);   // no empty atom
}

static bool done(cudaEvent_t e) {
    cudaError_t r = cudaEventQuery(e);
    if (r == cudaSuccess) return true;
    if (r != cudaErrorNotReady) throw std::runtime_error(std::string("cudaEventQuery: ") + cudaGetErrorString(r));
    return false;
}

// Run both tasks to completion at the same time; returns the makespan in ms (host clock, from the
// first submission to the last completion).  atomized = false launches each kernel as one piece.
static double run_pair(Task& a, Task& b, int inflight, bool atomized) {
    Task* ts[2] = {&a, &b};
    for (Task* t : ts) { t->issued = t->retired = 0; t->finish = -1; t->atomized = atomized; t->total = atomized ? t->n : 1; }
    cuda_ok(cudaDeviceSynchronize(), "sync before run");
    const double t0 = now_ms();
    while (a.finish < 0 || b.finish < 0) {
        for (Task* t : ts) {
            if (t->finish >= 0) continue;
            while (t->retired < t->issued && done(t->ev[t->retired % inflight])) ++t->retired;
            while (t->issued < t->total && t->issued - t->retired < inflight) {
                if (t->atomized) {
                    uint32_t lo = (uint32_t)t->issued * t->chunk, hi = std::min(t->B, lo + t->chunk);
                    launch_atom(*t->k, t->st, lo, hi);
                } else {
                    t->k->launch(t->st);
                }
                cuda_ok(cudaGetLastError(), "launch");
                cuda_ok(cudaEventRecord(t->ev[t->issued % inflight], t->st), "cudaEventRecord");
                ++t->issued;
            }
            if (t->retired == t->total) t->finish = now_ms() - t0;
        }
    }
    return std::max(a.finish, b.finish);
}

// ------------------------------------------------------------------------------- pairs
static int cmd_pairs(Partitions& P) {
    std::vector<std::string> names = flag("kernels") ? split_csv(arg("kernels")) : kernel_names();
    load_metrics(arg("metrics", "metrics.csv"));
    const int reps = iarg("reps", 3), warmup = iarg("warmup", 1);
    const bool use_min = arg("stat", "avg") == "min";
    const int inflight = std::max(1, std::min(8, iarg("inflight", MAX_INFLIGHT)));

    std::map<std::string, std::unique_ptr<Kernel>> K;
    for (auto& n : names) K[n] = make_kernel(n, 0);
    cudaEvent_t events[2][8];
    for (auto& row : events) for (auto& e : row) cuda_ok(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cudaEventCreate");

    printf("kernel_a,kernel_b,sms_a,sms_b,atoms_a,atoms_b,sweep_ms,mono_ms,atomized_ms,finish_a_ms,finish_b_ms,overhead_pct\n");
    for (size_t i = 0; i < names.size(); ++i)
        for (size_t j = i + 1; j < names.size(); ++j) {
            fprintf(stderr, "pair %s + %s\n", names[i].c_str(), names[j].c_str());
            for (int ka = 1; ka < P.n_atoms; ++ka) {        // A: ka two-SM atoms, B: the other 24 - ka
                Task a, b;
                Task* ts[2] = {&a, &b};
                const std::string nm[2] = {names[i], names[j]};
                const int first[2] = {0, ka}, count[2] = {ka, P.n_atoms - ka};
                for (int x = 0; x < 2; ++x) {
                    Task& t = *ts[x];
                    t.name = nm[x]; t.k = K[nm[x]].get(); t.sms = 2 * count[x]; t.st = P.stream(first[x], count[x]);
                    std::copy(events[x], events[x] + 8, t.ev);
                    plan(t, num_atoms(t.name, t.sms), t.sms * OCC.at(t.name));
                }
                double mono = 0, atom = 0, fa = 0, fb = 0;
                for (int r = 0; r < warmup + reps; ++r) {   // the warm-up also loads the kernels into the new contexts
                    double m = run_pair(a, b, inflight, false);		// pair makespan without atomization for comparison
                    double t = run_pair(a, b, inflight, true);		// pair makespan with atomization
                    if (r < warmup) continue;
                    if (use_min && r > warmup) {            // keep the fastest run (it is a different run per column)
                        mono = std::min(mono, m); atom = std::min(atom, t); fa = std::min(fa, a.finish); fb = std::min(fb, b.finish);
                    } else if (use_min) { mono = m; atom = t; fa = a.finish; fb = b.finish; }
                    else { mono += m; atom += t; fa += a.finish; fb += b.finish; }
                }
                if (!use_min) { mono /= reps; atom /= reps; fa /= reps; fb /= reps; }
                double sweep = std::max(latency_ms(a.name, a.sms), latency_ms(b.name, b.sms));
                printf("%s,%s,%d,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.2f\n", a.name.c_str(), b.name.c_str(), a.sms, b.sms,
                       a.n, b.n, sweep, mono, atom, fa, fb, 100.0 * (atom / mono - 1.0));
                fflush(stdout);
            }
        }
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
static void for_each_buf(Kernel& k, const std::string& name, void (*fn)(void*, size_t, void*), void* ctx) {
    for (size_t b = 0; b < k.bufs.size(); ++b) {
        if (name == "embedding_gather" && b == 0) continue;   // token ids must stay valid indices
        CUdeviceptr base = 0; size_t size = 0;
        CU_CHECK(cuMemGetAddressRange(&base, &size, (CUdeviceptr)k.bufs[b]));
        fn((void*)base, size & ~(size_t)3, ctx);
    }
}
static int cmd_verify(Partitions& P) {
    std::vector<std::string> names = flag("kernels") ? split_csv(arg("kernels")) : kernel_names();
    cudaStream_t st = P.stream(0, 5);                          // a 10-SM partition
    unsigned long long* d_hash; cuda_ok(cudaMalloc(&d_hash, 8), "cudaMalloc");
    int bad = 0;
    for (auto& name : names) {
        auto k = make_kernel(name, 0);
        Task t; t.name = name; t.k = k.get(); t.st = st;
        plan(t, 7, 1);                                         // 7 atoms; the last one is shorter
        unsigned long long h[2];
        for (int mode = 0; mode < 2; ++mode) {
            for_each_buf(*k, name, [](void* p, size_t n, void*) { fill_rand<<<1024, 256>>>((uint32_t*)p, n / 4, 12345u); }, nullptr);
            cuda_ok(cudaDeviceSynchronize(), "fill");
            if (mode == 0) for (int i = 0; i < t.n; ++i) launch_atom(*k, st, i * t.chunk, std::min(t.B, (i + 1) * t.chunk));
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
    if (argc < 2) { printf("usage: atomizer pairs|verify|check [--options]  (see the header of atomizer.cu)\n"); return 1; }
    for (int i = 2; i < argc; ++i) {
        std::string k = argv[i];
        if (k.rfind("--", 0) != 0) continue;
        k = k.substr(2);
        if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) ARGS[k] = argv[++i];
        else ARGS[k] = "1";
    }
    std::string cmd = argv[1];
    try {
        Partitions P; P.init();
        if (cmd == "pairs") return cmd_pairs(P);
        if (cmd == "verify") return cmd_verify(P);
        if (cmd == "check") return cmd_check(P);
    } catch (std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
    fprintf(stderr, "unknown command %s\n", cmd.c_str());
    return 1;
}
