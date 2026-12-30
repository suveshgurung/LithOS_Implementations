// atomizer.cu -- basic LithOS-style kernel atomizer (SOSP '25, Sec. 5.4) on Green Contexts, and the
// experiment "run a pair of atomized kernels on complementary SM partitions".
//
//   ./atomizer pairs  --kernel-set <dir> [--kernels a,b,c] [--metrics metrics.csv] [--reps 3] [--warmup 1]
//                     [--stat avg|min]
//
// The correctness checks (verify, overhead, check) live in atomizer_checks.cu, which #includes this file
// with ATOMIZER_NO_MAIN defined and builds ./atomizer_checks (see build.sh).
//
// --kernel-set selects the kernel set; a path or a folder name, only its last component is used:
//   kernel-sets-low-to-high        atoms.cuh       + ../dymanic_paritioning_GC/kernels.cuh, best_sm_split
//   kernel-set-model-low-to-high   atoms_model.cuh + kernels_model.cuh,                     best_sm_split_model
// Both sets are compiled into this one binary (one namespace each).  build.sh generates their
// device-callable copies in gen/<kernel-set>/.
//
// pairs: for every pair of kernels (A, B) and every split s = 2, 4, ..., 46, A runs on s SMs and B
// on 48 - s SMs (two disjoint Green Contexts, so A goes 2 -> 46 while B goes 46 -> 2; both orders
// of a pair are covered by the sweep).  Each kernel is cut into atoms (atoms.cuh) and the atoms of
// a kernel are submitted one after the other to its partition's stream by one host thread (launch-ahead,
// below).  A CSV row per (pair, split) goes to stdout; progress goes to stderr.
//
// Launch-ahead (hides the CPU cost of launching an atom and the idle tail of an atom):
//  * Atom signal (atom_signal.cuh).  Every atom has a counter in device memory and two bool flags in host
//    memory (cudaMallocManaged, advised to live on the host: cudaMemAdviseSetPreferredLocation =
//    cudaMemLocationTypeHost, plus SetAccessedBy for the GPU so it keeps the pages mapped).  The first thread of
//    every block adds 1 to the counter when its block has completed (a device atomic in L2, no PCIe traffic);
//    the block that makes the count reach LAUNCH_NEXT_FRACTION (constants.h) of the atom's blocks sets the
//    "threshold" flag, the one that makes it reach all of them sets the "complete" flag.  Two PCIe writes per
//    atom, whatever its number of blocks (a host flag per block made the many-block kernels 2x slower).
//  * The host thread of a kernel polls the threshold flag of the atom it submitted last, and submits the next
//    atom as soon as it is set.  No events are polled.
//  * Two streams per partition (both on the partition's Green Context): atom i goes to stream i % 2.  The next
//    atom is therefore not queued behind the running one: its blocks take the SMs that the running atom frees
//    while it drains its last wave, instead of waiting for the whole atom to end.  (The block scheduler hands
//    out the blocks of the earlier grid first, so the running atom is not slowed down.)  Atom i + 2 goes to the
//    stream of atom i, behind it.  The atoms of a kernel are independent blocks of one grid, so they may overlap.
//  * A kernel is finished when the complete flags of all its atoms are set.  CUDA events are used only to time
//    the runs: one start and one stop per stream of a kernel (the makespan is up to the later stop).  The
//    un-atomized runs (one launch) wait with cudaStreamSynchronize.
//
// Number of atoms (no latency predictor yet): the latency of the kernel on its partition is read
// from metrics.csv (the sweep) and divided by ATOM_DURATION (constants.h).  An atom is made of
// whole waves, i.e. a multiple of sms * occupancy blocks (occupancy = blocks per SM, also read from
// metrics.csv): a smaller atom leaves block slots of its partition empty, and a few resident blocks
// per SM run much slower than a full SM (3x slower atoms for sha256 with one block per SM).  This
// bounds the number of atoms of the few-block kernels, and of every kernel on a large partition.
//
// Growth: when one kernel of the pair has completed all its atoms, its SMs (and any SMs the split left
// unused) are free.  The other kernel then takes the whole GPU for its REMAINING atoms: it submits nothing
// more on its old partition and, once every atom it has submitted there has completed (complete flags; so the
// old and the new context never run at the same time), it switches to the pre-created whole-GPU streams and re-cuts the blocks it has not
// launched yet into atoms of whole waves of 48 SMs.  An atom that is already running cannot grow, so a
// kernel gains only at atom boundaries.  It grows only if metrics.csv says the whole GPU is clearly faster
// than its own partition (GROW_MIN_GAIN in constants.h); a bandwidth-bound kernel past its knee does not.
// The un-atomized GC run never grows: a launched grid is stuck on its context.
//
// Modes (macros below), each run for every (pair, split):
//   SERIAL        both kernels, one piece each, one after the other on ONE ordinary stream (whole GPU, no GC)
//   P_STREAMS     both kernels, one piece each, on two ordinary streams at once (whole GPU, no GC; the
//                 hardware block scheduler shares the SMs)
//   GC            one piece each on the two complementary Green Context partitions
//   GC_ATOM       atomized, every kernel stays on its partition
//   GC_ATOM_GROW  atomized, the survivor takes the freed SMs
// SERIAL and P_STREAMS ignore the split; they are repeated on every row for comparison.
//
// Columns: serial_ms / p_streams_ms / gc_ms / gc_atom_ms / gc_atom_grow_ms = makespan of the pair in each
// mode (GPU time from the earliest start event to the latest end event); finish_*_ms and grown_*_ms = when
// each kernel finished in the GC_ATOM / GC_ATOM_GROW run; grown_atoms = atoms launched on the whole-GPU
// stream; overhead_pct = 100 * (gc_atom_ms / gc_ms - 1); grow_gain_pct = 100 * (gc_atom_ms / gc_atom_grow_ms - 1);
// grown_vs_gc_pct = 100 * (gc_ms / gc_atom_grow_ms - 1).  Each time is the mean over --reps runs
// (--stat min: the minimum, less sensitive to other users of the GPU).
//
// Per-block time (kernel-set-model-low-to-high only): in every mode the kernels are launched through the
// timed preludes of kernels_model.cuh (KM_TIMED), i.e. the measured runs themselves are timed, no extra
// launch.  The first thread of each block writes the block's clock64() cycles to the kernel's array of the
// WHOLE grid (one entry per block): the one-piece launches (SERIAL, P_STREAMS, GC) with the real
// (gx, gy, gz) grid, every atom (GC_ATOM, GC_ATOM_GROW) to the entries of its own blocks [lo, hi).  After
// the run the host averages the array and divides by the GPU clock rate (cudaDevAttrClockRate):
// <mode>_block_a_ms / <mode>_block_b_ms, mode = serial, p_streams, gc, gc_atom, gc_atom_grow (same --stat
// over the reps as the makespans), then gc_atom_grow_block_max_a_us / _min_a_us / _max_b_us / _min_b_us: the
// longest and shortest block of a and b in GC_ATOM_GROW over all measured reps (max of maxima, min of minima).
// kernel-sets-low-to-high has no timed preludes: launched as before, nan.
#include <iostream>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <climits>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include <thread>
#include <atomic>
#include <exception>
#include <cuda.h>
#include <nvtx3/nvToolsExt.h>   // NVTX ranges for nsys / ncu (header-only, no extra link flag)
// Headers used by the two kernel sets, included first at global scope so that the same #includes
// inside the namespaces below are no-ops (include guards).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cfloat>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include "atom_signal.cuh"     // AtomSignal (one type for both kernel sets, so included here, outside their namespaces)
// Both kernel sets define Kernel, make_kernel(), kernel_names() and launch_atom(), so each one lives
// in its own namespace; InitialSet / ModelSet below pick one at run time (--kernel-set).
namespace kset_initial {
#include "atoms.cuh"
#include "atoms_flag.cuh"      // the same preludes with a per-block completion flag (atoms.cuh is unchanged)
}
namespace kset_model {
#include "atoms_model.cuh"
}
#include "constants.h"

// Run modes of a pair (see the header).
#define SERIAL        0
#define P_STREAMS     1
#define GC            2
#define GC_ATOM       3
#define GC_ATOM_GROW  4
#define N_MODES       5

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
// own Green Context and two streams on it (launch-ahead alternates the atoms of a kernel between them),
// created on first use (~1.2 ms each).  Atom runs [0, k) and
// [k, 24) are disjoint, so A on the first k atoms and B on the rest never share an SM.
struct Partitions {
    std::vector<CUdevResource> sm;               // the two-SM atoms. Basically the smallest unit of split of the total number of SMs.
    struct StreamPair { cudaStream_t s[2]; };
    std::map<std::pair<int, int>, StreamPair> streams;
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
    const StreamPair& pair(int first, int count) {   // the two streams of atoms [first, first + count)
        auto key = std::make_pair(first, count);
        auto it = streams.find(key);
        if (it != streams.end()) return it->second;
        CUdevResourceDesc desc; CUgreenCtx gc; StreamPair sp;
        CU_CHECK(cuDevResourceGenerateDesc(&desc, &sm[first], (unsigned)count));
        CU_CHECK(cuGreenCtxCreate(&gc, desc, dev, CU_GREEN_CTX_DEFAULT_STREAM));
        for (auto& st : sp.s) {
            CUstream cs;
            CU_CHECK(cuGreenCtxStreamCreate(&cs, gc, CU_STREAM_NON_BLOCKING, 0));
            st = (cudaStream_t)cs;
        }
        return streams[key] = sp;
    }
    cudaStream_t stream(int first, int count) { return pair(first, count).s[0]; }
};

// ------------------------------------------------------------------------------- sweep latencies
static std::map<std::pair<std::string, int>, double> LAT_MS;   // (kernel, sms) -> avg_ms of metrics.csv
static std::map<std::string, int> OCC;                         // kernel -> resident blocks per SM (occupancy)
static void load_metrics(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path + " (run from this folder or pass --metrics)");
    std::string line; std::getline(in, line);    // kernel,sms,avg_ms,min_ms,max_ms,grid_x,grid_y,grid_z,n_threads,occupancy,block_cycles,block_ms
    while (std::getline(in, line)) {
        std::stringstream ss(line); std::string f[12];
        for (auto& x : f) std::getline(ss, x, ',');
        if (f[11].empty()) continue;
        LAT_MS[{f[0], std::stoi(f[1])}] = std::stod(f[2]);
        OCC[f[0]] = std::stoi(f[9]);
    }
}
static double latency_ms(const std::string& name, int sms) {
    auto it = LAT_MS.find({name, sms});
    if (it == LAT_MS.end()) throw std::runtime_error("no row for " + name + " at " + std::to_string(sms) + " SMs in the metrics file");
    return it->second;
}

// ------------------------------------------------------------------------------- kernel sets
// The two kernel sets, selected at run time with --kernel-set.  Everything below that depends on the set
// (Task, plan, run_pair, cmd_pairs) is a template over one of these.
struct InitialSet {   // ../kernel-sets-low-to-high: atoms.cuh + ../dymanic_paritioning_GC/kernels.cuh
    static constexpr const char* NAME = "kernel-sets-low-to-high";
    using Kernel = kset_initial::Kernel;
    static std::vector<std::string> kernel_names() { return kset_initial::kernel_names(); }
    static std::unique_ptr<Kernel> make_kernel(const std::string& name, long size) { return kset_initial::make_kernel(name, size); }
    // [lo, hi) counts linearised blocks of the whole grid (atoms.cuh): one unit = one block.
    static unsigned blocks_per_unit(Kernel&) { return 1; }
    static const std::map<kernel_pair, sm_pair>& best_sm_split() { return ::best_sm_split; }
    // No timed preludes in this set: no per-block times, the launches are the plain ones.
    static long long* block_cycles(Kernel&) { return nullptr; }
    static void launch_timed(Kernel& k, cudaStream_t s, long long*) { k.launch(s); }
    // Atoms of the runs: the flagged preludes (atoms_flag.cuh), with the atom signal (atom_signal.cuh).
    static void launch_atom_timed(Kernel& k, cudaStream_t s, uint32_t lo, uint32_t hi, long long*, AtomSignal sig) { kset_initial::launch_atom_flagged(k, s, lo, hi, sig); }
};
struct ModelSet {     // ../kernel-set-model-low-to-high: atoms_model.cuh + kernels_model.cuh
    static constexpr const char* NAME = "kernel-set-model-low-to-high";
    using Kernel = kset_model::Kernel;
    static std::vector<std::string> kernel_names() { return kset_model::kernel_names(); }
    static std::unique_ptr<Kernel> make_kernel(const std::string& name, long size) { return kset_model::make_kernel(name, size); }
    // [lo, hi) counts blocks of the flattened grid (kernels_model.cuh): one unit = one block.
    static unsigned blocks_per_unit(Kernel& k) { return k.blocks_per_unit(); }
    static const std::map<kernel_pair, sm_pair>& best_sm_split() { return ::best_sm_split_model; }
    // Per-block times: array of one entry per block of the whole grid, and the timed launches (KM_TIMED).
    static long long* block_cycles(Kernel& k) { return k.block_cycles_buffer(); }
    static void launch_timed(Kernel& k, cudaStream_t s, long long* c) { k.launch_timed(s, c); }
    // Atoms of the runs: the timed preludes, with the atom signal (KM_TIMED, atom_signal.cuh).
    static void launch_atom_timed(Kernel& k, cudaStream_t s, uint32_t lo, uint32_t hi, long long* c, AtomSignal sig) { kset_model::launch_atom_timed(k, s, lo, hi, c, sig); }
};
// --kernel-set accepts a path or a bare folder name; only its last component is matched.
static std::string kernel_set_name(std::string dir) {
    const std::string known = std::string(InitialSet::NAME) + ", " + ModelSet::NAME;
    if (dir.empty()) throw std::runtime_error("--kernel-set <dir> is required (one of: " + known + ")");
    while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
    const std::string base = dir.substr(dir.find_last_of('/') + 1);
    if (base == InitialSet::NAME || base == ModelSet::NAME) return base;
    throw std::runtime_error("unknown kernel set '" + dir + "' (one of: " + known + ")");
}

// ------------------------------------------------------------------------------- atoms of a launch
// Wanted number of atoms (LithOS): the kernel's latency on its partition, from metrics.csv (the sweep),
// divided by ATOM_DURATION (constants.h), so that each atom lasts about ATOM_DURATION.  `fraction` is the
// part of the kernel still to run (1 at the start, less when the rest of a kernel is re-cut after growing).
static int num_atoms(double latency_ms_on_sms, double fraction = 1.0) {
    return std::max(1, (int)std::ceil(latency_ms_on_sms * fraction * 1000.0 / ATOM_DURATION));
}

template <class S> struct Task {
    std::string name; typename S::Kernel* k = nullptr; int sms = 0, occ = 1;   // partition size, resident blocks per SM
    cudaStream_t st[2] = {}, own[2] = {}, full[2] = {};            // streams now / its own partition's / whole GPU (atom i: [i % 2])
    cudaStream_t plain = nullptr;                                  // ordinary (non-GC) stream: SERIAL / P_STREAMS
    uint32_t B = 0, chunk = 0, chunk0 = 0, cursor = 0;             // units of [lo, hi); units per atom now / planned; next unit to launch
    uint32_t bpu = 1;                                              // blocks in one unit (S::blocks_per_unit)
    double lat_full_ms = 0;                                        // latency on the whole GPU (metrics.csv), for the re-cut after growing
    int n = 1;                                                     // atoms planned on the own partition
    cudaEvent_t start = nullptr, stop[2] = {};                     // timing only (start of the run, end of the work of each stream); never waited on
    int cap = 0;                                                   // atoms the signal arrays hold (>= atoms of any run: B)
    unsigned* count = nullptr;                                     // per atom: its blocks completed so far (device memory)
    bool* flags = nullptr;                                         // per atom: [2i] threshold reached, [2i + 1] complete (managed, on the host)
    uint32_t lo = 0, hi = 0;                                       // atom submitted last [lo, hi)
    int issued = 0, completed = 0, grown_atoms = 0;                // atoms submitted / known complete (all atoms below it) / on the whole GPU
    bool atomized = true, grown = false, grow_ok = false; double finish = -1;
    long long* cycles = nullptr;                                   // per-block cycles, one entry per block of the whole grid (nullptr: not timed)
    double block_ms = NAN;                                         // mean time per block of the last run_pair
    double block_max_ms = NAN, block_min_ms = NAN;                 // longest / shortest block of the last run_pair
};
// Atom size, in units of [lo, hi), for `units` units cut into about `want` atoms of whole waves (multiples
// of `wave` units; the last atom takes the remainder).  An atom is never smaller than one wave: when `want`
// would give shorter atoms, there are fewer, one-wave atoms (n <= units / wave).  wave = 1 and a large
// `want` give one-unit atoms.
static uint32_t cut_chunk(uint32_t units, int want, int wave) {
    int n = std::max(1, std::min<int>(want, (int)(units / wave)));
    uint32_t chunk = (units + n - 1) / n;
    chunk = ((chunk + wave - 1) / wave) * wave;
    return std::min(chunk, units);
}
// A wave of `wave_blocks` blocks in units of [lo, hi), rounded up: a unit cannot be split, so when one
// unit is already more than a wave, an atom is at least one unit.  Both kernel sets now count blocks (bpu = 1).
static int wave_units(int wave_blocks, uint32_t bpu) {
    return std::max(1, (int)((wave_blocks + bpu - 1) / bpu));
}
// Cut the kernel of t into about `want` atoms of whole waves; `wave` is in blocks.
template <class S>
static void plan(Task<S>& t, int want, int wave) {
    dim3 g = t.k->grid_dim();
    t.B = g.x * g.y * g.z;                    // units of [lo, hi): blocks of the flattened grid (both sets)
    t.bpu = S::blocks_per_unit(*t.k);
    t.chunk = t.chunk0 = cut_chunk(t.B, want, wave_units(wave, t.bpu));
    t.n = (int)((t.B + t.chunk - 1) / t.chunk);   // no empty atom
}

// GPU time between two recorded events (timing only; called after a run, it waits for both events).
static float gpu_ms(cudaEvent_t from, cudaEvent_t to) {
    float ms;
    cuda_ok(cudaEventSynchronize(from), "cudaEventSynchronize");
    cuda_ok(cudaEventSynchronize(to), "cudaEventSynchronize");
    cuda_ok(cudaEventElapsedTime(&ms, from, to), "cudaEventElapsedTime");
    return ms;
}

// ------------------------------------------------------------------------------- atom signals (atom_signal.cuh)
// Host flags of the atoms: n bools, false.  cudaMallocManaged, advised to live on the host (preferred location
// cudaMemLocationTypeHost) and to stay mapped in the GPU's page tables (SetAccessedBy the device), so the store
// of a block goes straight to host memory and the host polls it there, while kernels run.  That needs
// concurrent managed access (Linux, Pascal and later).
static bool* alloc_host_flags(size_t n) {
    int dev = 0, cma = 0;
    cuda_ok(cudaGetDevice(&dev), "cudaGetDevice");
    cuda_ok(cudaDeviceGetAttribute(&cma, cudaDevAttrConcurrentManagedAccess, dev), "cudaDeviceGetAttribute(ConcurrentManagedAccess)");
    if (!cma) throw std::runtime_error("atom flags: the host cannot read managed memory while kernels run (no concurrent managed access)");
    bool* p = nullptr;
    cuda_ok(cudaMallocManaged(&p, n * sizeof(bool), cudaMemAttachGlobal), "cudaMallocManaged (atom flags)");
    cudaMemLocation host = {}; host.type = cudaMemLocationTypeHost; host.id = 0;
    cuda_ok(cudaMemAdvise(p, n * sizeof(bool), cudaMemAdviseSetPreferredLocation, host), "cudaMemAdvise(PreferredLocation = host)");
    cudaMemLocation gpu = {}; gpu.type = cudaMemLocationTypeDevice; gpu.id = dev;
    cuda_ok(cudaMemAdvise(p, n * sizeof(bool), cudaMemAdviseSetAccessedBy, gpu), "cudaMemAdvise(AccessedBy = device)");
    std::memset(p, 0, n * sizeof(bool));     // first touch on the host: the pages are host-resident from the start
    return p;
}
// Signal arrays of a task for up to `cap` atoms: a device counter and two host flags per atom.
struct AtomSignals { int cap = 0; unsigned* count = nullptr; bool* flags = nullptr; };
static AtomSignals alloc_signals(int cap) {
    AtomSignals a; a.cap = cap;
    cuda_ok(cudaMalloc(&a.count, (size_t)cap * sizeof(unsigned)), "cudaMalloc (atom counters)");
    cuda_ok(cudaMemset(a.count, 0, (size_t)cap * sizeof(unsigned)), "cudaMemset (atom counters)");
    a.flags = alloc_host_flags(2 * (size_t)cap);
    return a;
}
static void free_signals(AtomSignals& a) { cudaFree(a.count); cudaFree(a.flags); a = AtomSignals(); }
// Blocks of the atom [lo, hi) that must have completed before the next atom is submitted: at least
// LAUNCH_NEXT_FRACTION of them (constants.h), at least one, at most all.
static uint32_t launch_threshold(uint32_t blocks) {
    const double f = std::min(1.0, std::max(0.0, (double)LAUNCH_NEXT_FRACTION));
    return std::max<uint32_t>(1, std::min<uint32_t>(blocks, (uint32_t)std::ceil(f * blocks)));
}

// Mean time per block (ms) of the run that just completed: the task's cycles array (written by the first
// thread of every block, KM_TIMED) averaged on the host and divided by the GPU clock rate.  nan when the
// kernel set has no per-block times.  Every block must have written its entry (the array is zeroed before
// the run): a missing entry means a block was not launched, which is reported as an error.  Also sets
// t.block_max_ms / t.block_min_ms: the longest and the shortest block of the run.
template <class S>
static double mean_block_ms(Task<S>& t) {
    t.block_max_ms = t.block_min_ms = NAN;
    if (!t.cycles) return NAN;
    static int clock_khz = 0;
    if (!clock_khz) {
        int dev = 0;
        cuda_ok(cudaGetDevice(&dev), "cudaGetDevice");
        cuda_ok(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, dev), "cudaDeviceGetAttribute(ClockRate)");
    }
    std::vector<long long> h(t.B);
    cuda_ok(cudaMemcpy(h.data(), t.cycles, (size_t)t.B * sizeof(long long), cudaMemcpyDeviceToHost), "copy block cycles");
    double sum = 0; size_t missing = 0;
    long long mx = LLONG_MIN, mn = LLONG_MAX;
    for (long long c : h) { sum += (double)c; missing += c <= 0; mx = std::max(mx, c); mn = std::min(mn, c); }
    if (missing) throw std::runtime_error(t.name + ": " + std::to_string(missing) + " of " + std::to_string(t.B) + " blocks wrote no time");
    t.block_max_ms = (double)mx / clock_khz;
    t.block_min_ms = (double)mn / clock_khz;
    return sum / t.B / clock_khz;
}

// Use the signal arrays `sig` for task t.
template <class S>
static void attach_signals(Task<S>& t, const AtomSignals& sig) { t.cap = sig.cap; t.count = sig.count; t.flags = sig.flags; }
// Before a run (nothing runs on the GPU): no atom has started.  The arrays of a kernel are shared by all the
// pairs it is in (and used by the warm-up launches), so all of them are cleared.
template <class S>
static void reset_signals(Task<S>& t) {
    cuda_ok(cudaMemset(t.count, 0, (size_t)t.cap * sizeof(unsigned)), "zero atom counters");
    std::memset(t.flags, 0, 2 * (size_t)t.cap * sizeof(bool));
    t.issued = t.completed = t.grown_atoms = 0; t.cursor = t.lo = t.hi = 0;
}
template <class S> static bool threshold_reached(const Task<S>& t, int i) { return ((const volatile bool*)t.flags)[2 * i]; }
template <class S> static bool atom_complete(const Task<S>& t, int i)     { return ((const volatile bool*)t.flags)[2 * i + 1]; }
// Move t.completed past the atoms whose complete flag is set (they complete about in order).
template <class S>
static void retire_atoms(Task<S>& t) { while (t.completed < t.issued && atom_complete(t, t.completed)) ++t.completed; }
// Timing only: one stop event on each stream of t, recorded after its last work (the makespan of the kernel
// runs up to the later of the two).
template <class S>
static void record_stops(Task<S>& t) {
    for (int i = 0; i < 2; ++i) cuda_ok(cudaEventRecord(t.stop[i], t.st[i]), "record stop");
}
template <class S>
static double finish_ms(Task<S>& t, cudaEvent_t from) { return std::max(gpu_ms(from, t.stop[0]), gpu_ms(from, t.stop[1])); }
// Submit the next atom of t, [cursor, cursor + chunk), as atom number `issued`, to stream st[issued % 2], with its
// signal; it becomes the atom whose threshold flag the host polls.  After the last atom the stop events are
// recorded (timing only).
template <class S>
static void submit_atom(Task<S>& t) {
    const int i = t.issued;
    if (i >= t.cap) throw std::runtime_error(t.name + ": more atoms than signal entries");
    t.lo = t.cursor; t.hi = std::min(t.B, t.lo + t.chunk);
    AtomSignal sig; sig.count = t.count + i; sig.flags = t.flags + 2 * i; sig.threshold = launch_threshold(t.hi - t.lo);
    S::launch_atom_timed(*t.k, t.st[i & 1], t.lo, t.hi, t.cycles, sig);   // its blocks write cycles[lo .. hi-1]
    cuda_ok(cudaGetLastError(), "launch atom");
    t.cursor = t.hi;
    ++t.issued;
    if (t.grown) ++t.grown_atoms;
    if (t.cursor >= t.B) record_stops(t);
}

typedef int Mode;   // one of SERIAL, P_STREAMS, GC, GC_ATOM, GC_ATOM_GROW
static const char* MODE_NAME[N_MODES] = {"SERIAL", "P_STREAMS", "GC", "GC_ATOM", "GC_ATOM_GROW"};

// Run both tasks to completion at the same time, one host thread each; returns the makespan in ms (GPU
// time from the earlier start event to the later stop event).
template <class S>
static double run_pair(Task<S>& a, Task<S>& b, Mode mode, bool measured) {
    Task<S>* ts[2] = {&a, &b};
    for (Task<S>* t : ts) {
        t->finish = -1;
        t->atomized = mode == GC_ATOM || mode == GC_ATOM_GROW; t->grown = false; t->chunk = t->chunk0;
        for (int i = 0; i < 2; ++i)                                                // SERIAL: both on a's stream
            t->st[i] = mode == SERIAL ? a.plain : mode == P_STREAMS ? t->plain : t->own[i];
        t->block_ms = t->block_max_ms = t->block_min_ms = NAN;
        if (t->cycles) cuda_ok(cudaMemset(t->cycles, 0, (size_t)t->B * sizeof(long long)), "zero block cycles");
    }
    cuda_ok(cudaDeviceSynchronize(), "sync before run");
    for (Task<S>* t : ts) reset_signals(*t);                              // no atom started yet (nothing runs now)
    cuda_ok(cudaDeviceSynchronize(), "sync before run");

    // NVTX: one start/end range for the whole co-run (process-wide, so it also covers the launches made by the
    // two worker threads): corun_SERIAL / corun_P_STREAMS / corun_GC / corun_GC_ATOM / corun_GC_ATOM_GROW, or
    // warmup_* for the warm-up repetitions.  Inside it every worker thread pushes its own range, e.g. A_conv_1x1_GC_ATOM.
    const std::string range = std::string(measured ? "corun_" : "warmup_") + MODE_NAME[mode];
    const nvtxRangeId_t corun = nvtxRangeStartA(range.c_str());

    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::atomic<bool> finished[2];             // set by a thread when all its atoms have completed
    finished[0] = false; finished[1] = false;
    std::exception_ptr err[2];
    std::atomic<bool> a_submitted{false};      // SERIAL: B is queued only after A, so the stream runs A then B

    auto worker = [&](int x) {
        Task<S>* t = ts[x];
        const std::string trange = std::string(x == 0 ? "A_" : "B_") + t->name + "_" + MODE_NAME[mode];
        nvtxRangePushA(trange.c_str());
        try {
            ready.fetch_add(1);
            while (!go.load(std::memory_order_acquire)) {}
            if (mode == SERIAL && x == 1) while (!a_submitted.load(std::memory_order_acquire)) {}
            cuda_ok(cudaEventRecord(t->start, t->st[0]), "record start");
            if (!t->atomized) {
                // One launch: there is nothing to overlap, wait for it on the stream.
                S::launch_timed(*t->k, t->st[0], t->cycles);                 // real grid, every block writes its entry
                cuda_ok(cudaGetLastError(), "launch");
                t->cursor = t->B; t->issued = 1;
                record_stops(*t);
                if (x == 0) a_submitted.store(true, std::memory_order_release);
                cuda_ok(cudaStreamSynchronize(t->st[0]), "cudaStreamSynchronize");
            } else {
                // Launch-ahead: once the threshold flag of the atom submitted last is set, submit the next atom on
                // the other stream, where it takes the SMs the running atom frees.
                submit_atom(*t);
                for (;;) {
                    retire_atoms(*t);
                    if (t->cursor >= t->B) {
                        if (t->completed == t->issued) break;   // every atom complete
                        continue;
                    }
                    // The partner is done: its SMs are free.  Submit nothing more on the old partition; once every
                    // atom submitted there is complete (nothing of ours left there), move the rest of the kernel to
                    // the two whole-GPU streams.
                    if (mode == GC_ATOM_GROW && t->grow_ok && !t->grown && finished[1 - x].load(std::memory_order_acquire)) {
                        if (t->completed < t->issued) continue;
                        t->st[0] = t->full[0]; t->st[1] = t->full[1]; t->grown = true;
                        const uint32_t left = t->B - t->cursor;                      // re-cut the units left
                        t->chunk = cut_chunk(left, num_atoms(t->lat_full_ms, (double)left / t->B),
                                             wave_units(TOTAL_SMS * t->occ, t->bpu));
                        submit_atom(*t);
                    } else if (threshold_reached(*t, t->issued - 1)) {
                        submit_atom(*t);
                    }
                }
            }
            finished[x].store(true, std::memory_order_release);
        } catch (...) {
            err[x] = std::current_exception();
            if (x == 0) a_submitted.store(true, std::memory_order_release);   // never leave B spinning
            finished[x].store(true, std::memory_order_release);
        }
        nvtxRangePop();
    };

    std::thread task_a(worker, 0), task_b(worker, 1);
    while (ready.load() < 2) {}
    go.store(true, std::memory_order_release);
    task_a.join(); task_b.join();               // both threads return only after all their atoms completed on the GPU
    nvtxRangeEnd(corun);

    for (auto& e : err) if (e) std::rethrow_exception(e);

    // Timing only: wait for the stop events (all blocks have completed already; this also makes sure the
    // kernels have fully retired before the cycles arrays are read).
    for (Task<S>* t : ts) for (auto& e : t->stop) cuda_ok(cudaEventSynchronize(e), "cudaEventSynchronize stop");
    Task<S>* first = gpu_ms(a.start, b.start) >= 0 ? &a : &b;
    for (Task<S>* t : ts) t->finish = finish_ms(*t, first->start);
    for (Task<S>* t : ts) t->block_ms = mean_block_ms(*t);
    return std::max(a.finish, b.finish);
}

// ------------------------------------------------------------------------------- pairs
template <class S>
static int cmd_pairs(Partitions& P) {
    std::vector<std::string> names = flag("kernels") ? split_csv(arg("kernels")) : S::kernel_names();
    load_metrics(arg("metrics", "./model_kernel_set_results/metrics.csv"));
    const int reps = iarg("reps", 3), warmup = iarg("warmup", 1);
    const bool use_min = arg("stat", "avg") == "min";

    std::map<std::string, std::unique_ptr<typename S::Kernel>> K;
    std::map<std::string, AtomSignals> SIG;            // atom signals of each kernel, for up to B atoms (one block each)
    for (auto& n : names) {
        K[n] = S::make_kernel(n, 0);
        const dim3 g = K[n]->grid_dim();
        SIG[n] = alloc_signals((int)(g.x * g.y * g.z));
    }
    cudaEvent_t starts[2], stops[2][2];                // timing only
    for (auto& e : starts) cuda_ok(cudaEventCreate(&e), "cudaEventCreate start");
    for (auto& row : stops) for (auto& e : row) cuda_ok(cudaEventCreate(&e), "cudaEventCreate stop");
    cudaStream_t plain[2];   // ordinary streams of the primary context: SERIAL uses plain[0], P_STREAMS both
    for (auto& s : plain) cuda_ok(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreate plain");

    printf("kernel_a,kernel_b,sms_a,sms_b,atoms_a,atoms_b,serial_ms,p_streams_ms,gc_ms,gc_atom_ms,finish_a_ms,finish_b_ms,overhead_pct,gc_atom_grow_ms,grown_a_ms,grown_b_ms,grown_atoms,grow_gain_pct,grown_vs_gc_pct,"
           "serial_block_a_us,serial_block_b_us,p_streams_block_a_us,p_streams_block_b_us,gc_block_a_us,gc_block_b_us,"
           "gc_atom_block_a_us,gc_atom_block_b_us,gc_atom_grow_block_a_us,gc_atom_grow_block_b_us,"
           "gc_atom_grow_block_max_a_us,gc_atom_grow_block_min_a_us,gc_atom_grow_block_max_b_us,gc_atom_grow_block_min_b_us\n");
    for (size_t i = 0; i < names.size(); ++i) {
        for (size_t j = i + 1; j < names.size(); ++j) {
            fprintf(stderr, "pair %s + %s\n", names[i].c_str(), names[j].c_str());
			auto it = S::best_sm_split().find({names[i].c_str(), names[j].c_str()});
			if (it == S::best_sm_split().end()) {
				it = S::best_sm_split().find({names[j].c_str(), names[i].c_str()});
				if (it == S::best_sm_split().end()) {
					fprintf(stderr, "pair does not exist in the sm pair map\n\n");
					return -1;
				}
			}
			auto kernel_pair = it->first;
			auto sm_split = it->second;
			Task<S> a, b;
			Task<S>* ts[2] = {&a, &b};
			const std::string nm[2] = {kernel_pair.first, kernel_pair.second};
			const int first[2] = {0, sm_split.first / 2}, count[2] = {sm_split.first / 2, sm_split.second / 2};
			for (int x = 0; x < 2; ++x) {
			    Task<S>& t = *ts[x];
			    t.name = nm[x]; t.k = K[nm[x]].get(); t.sms = 2 * count[x]; t.occ = OCC.at(t.name);
			    const auto& own = P.pair(first[x], count[x]);
			    const auto& full = P.pair(0, P.n_atoms);       // whole GPU: where a kernel goes once its partner is done
			    for (int i = 0; i < 2; ++i) { t.st[i] = t.own[i] = own.s[i]; t.full[i] = full.s[i]; }
			    t.plain = plain[x];
				t.start = starts[x]; t.stop[0] = stops[x][0]; t.stop[1] = stops[x][1];
				attach_signals(t, SIG.at(t.name));
				t.lat_full_ms = latency_ms(t.name, TOTAL_SMS);
				plan(t, num_atoms(latency_ms(t.name, t.sms)), t.sms * t.occ);   // atoms of ~ATOM_DURATION, >= one wave
				t.grow_ok = true;
				t.cycles = S::block_cycles(*t.k);              // per-block times: one entry per block of the whole grid
				// load the kernel's timed launches (the ones the runs use) into the whole-GPU context now, not
				// inside a timed run
				AtomSignal warm; warm.count = t.count; warm.flags = t.flags; warm.threshold = 1;   // cleared before every run
				S::launch_timed(*t.k, t.full[0], t.cycles); S::launch_atom_timed(*t.k, t.full[0], 0, 1, t.cycles, warm);
				S::launch_timed(*t.k, t.plain, t.cycles);       // and into the primary context (SERIAL / P_STREAMS)
				cuda_ok(cudaDeviceSynchronize(), "warm up the whole-GPU stream");
			}
			// acc: serial, p_streams, gc, gc_atom, gc_atom finish a / b, gc_atom_grow, gc_atom_grow finish a / b,
			//      then per-block time of a / b in each mode: serial, p_streams, gc, gc_atom, gc_atom_grow
			const int NQ = 9 + 2 * N_MODES;
			double acc[NQ] = {0}, cur[NQ];
			int grown_atoms = 0;
			// GC_ATOM_GROW: longest / shortest block of a and b over all measured reps (max of the maxima, min of
			// the minima; not averaged, whatever --stat)
			double grow_max[2] = {NAN, NAN}, grow_min[2] = {NAN, NAN};
			const std::string pair_range = "pair_" + a.name + "+" + b.name;
			nvtxRangePushA(pair_range.c_str());
			for (int r = 0; r < warmup + reps; ++r) {   // the warm-up also loads the kernels into the new contexts
			    const bool measured = r >= warmup;
			    cur[0] = run_pair(a, b, SERIAL, measured);		// one stream, A then B, whole GPU
			    cur[9] = a.block_ms; cur[10] = b.block_ms;
			    cur[1] = run_pair(a, b, P_STREAMS, measured);	// two streams, whole GPU, no partitioning
			    cur[11] = a.block_ms; cur[12] = b.block_ms;
			    cur[2] = run_pair(a, b, GC, measured);		// one piece each on its GC partition
			    cur[13] = a.block_ms; cur[14] = b.block_ms;
			    cur[3] = run_pair(a, b, GC_ATOM, measured);	// atomized, every kernel stays on its partition
			    cur[4] = a.finish; cur[5] = b.finish;
			    cur[15] = a.block_ms; cur[16] = b.block_ms;
			    cur[6] = run_pair(a, b, GC_ATOM_GROW, measured);	// atomized, the survivor takes the freed SMs
			    cur[7] = a.finish; cur[8] = b.finish;
			    cur[17] = a.block_ms; cur[18] = b.block_ms;
			    if (measured)
			        for (int x = 0; x < 2; ++x) {
			            const Task<S>& t = x == 0 ? a : b;
			            grow_max[x] = std::isnan(grow_max[x]) ? t.block_max_ms : std::max(grow_max[x], t.block_max_ms);
			            grow_min[x] = std::isnan(grow_min[x]) ? t.block_min_ms : std::min(grow_min[x], t.block_min_ms);
			        }
			    grown_atoms = a.grown_atoms + b.grown_atoms;
			    if (r < warmup) continue;
			    for (int q = 0; q < NQ; ++q)
			        acc[q] = use_min ? (r == warmup ? cur[q] : std::min(acc[q], cur[q])) : acc[q] + cur[q];
			}
			nvtxRangePop();   // pair_<a>+<b>
			if (!use_min) for (double& v : acc) v /= reps;
			const double serial = acc[0], pstreams = acc[1], gc = acc[2], atom = acc[3], grown = acc[6];
			printf("%s,%s,%d,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.2f,%.4f,%.4f,%.4f,%d,%.2f,%.2f", a.name.c_str(), b.name.c_str(), a.sms, b.sms,
			       a.n, b.n, serial, pstreams, gc, atom, acc[4], acc[5], 100.0 * (atom / gc - 1.0),
			       grown, acc[7], acc[8], grown_atoms, 100.0 * (atom / grown - 1.0), 100.0 * (gc / grown - 1.0));
			for (int q = 9; q < NQ; ++q) printf(",%.6f", 1000 * acc[q]); // 1000 * to change into us.
			printf(",%.6f,%.6f,%.6f,%.6f", 1000 * grow_max[0], 1000 * grow_min[0], 1000 * grow_max[1], 1000 * grow_min[1]);   // us
			printf("\n");
			fflush(stdout);
        }
	}
    for (auto& s : plain) cudaStreamDestroy(s);
    for (auto& e : starts) cudaEventDestroy(e);
    for (auto& row : stops) for (auto& e : row) cudaEventDestroy(e);
    for (auto& sg : SIG) free_signals(sg.second);
    return 0;
}

// ------------------------------------------------------------------------------- main
// --key value / --flag arguments after the command, into ARGS (shared with atomizer_checks.cu).
static void parse_args(int argc, char** argv) {
    for (int i = 2; i < argc; ++i) {
        std::string k = argv[i];
        if (k.rfind("--", 0) != 0) continue;
        k = k.substr(2);
        if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) ARGS[k] = argv[++i];
        else ARGS[k] = "1";
    }
}

#ifndef ATOMIZER_NO_MAIN   // atomizer_checks.cu includes this file and has its own main()
int main(int argc, char** argv) {
    if (argc < 2 || std::string(argv[1]) != "pairs") {
        printf("usage: atomizer pairs --kernel-set <dir> [--options]  (see the header of atomizer.cu)\n");
        return 1;
    }
    parse_args(argc, argv);
    try {
        const std::string ks = kernel_set_name(arg("kernel-set"));
        Partitions P; P.init();
        return ks == InitialSet::NAME ? cmd_pairs<InitialSet>(P) : cmd_pairs<ModelSet>(P);
    } catch (std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
#endif
