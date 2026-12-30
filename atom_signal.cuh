// atom_signal.cuh -- how an atom tells the host how far it has got (atomizer.cu, launch-ahead).
//
// Every atom gets one counter in device memory and two flags in host memory:
//   count     unsigned, cudaMalloc'd, zero before the run.  The first thread of every block of the atom adds 1
//             to it once its block has completed (after __syncthreads()).  A device-scope atomic in L2:
//             cheap, no PCIe traffic per block.
//   flags[0]  "threshold": set by the block whose increment makes the count reach `threshold`
//             (= LAUNCH_NEXT_FRACTION of the atom's blocks, computed by the host).
//   flags[1]  "complete": set by the block whose increment makes the count reach the atom's number of
//             blocks (gridDim.x * gridDim.y * gridDim.z).
// The flags live in cudaMallocManaged memory advised to stay on the host (preferred location host, accessed
// by the GPU), so each is ONE store over PCIe, and the host polls them without any CUDA call.  So an atom
// costs two host writes, however many blocks it has.  No __threadfence_system(): the host only reads the
// flags, never the kernel's results.
// count == nullptr: no signal (the un-atomized launches, the sweep of ../dymanic_paritioning_GC).
#ifndef ATOM_SIGNAL_CUH
#define ATOM_SIGNAL_CUH
struct AtomSignal {
    unsigned* count = nullptr;     // device memory: blocks of the atom completed so far
    bool* flags = nullptr;         // host memory: [0] threshold reached, [1] atom complete
    unsigned threshold = 0;        // blocks that set flags[0]
};
// Called by the first thread of a block, after the block's __syncthreads() that follows the body.
__device__ __forceinline__ void atom_signal(const AtomSignal& s) {
    if (!s.count) return;
    const unsigned blocks = gridDim.x * gridDim.y * gridDim.z;
    const unsigned c = atomicAdd(s.count, 1u) + 1u;
    if (c == s.threshold) *(volatile bool*)&s.flags[0] = true;
    if (c == blocks)      *(volatile bool*)&s.flags[1] = true;
}
#endif
