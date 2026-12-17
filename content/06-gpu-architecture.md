---
title: "GPU Architecture: SMs, Warps, Divergence and Occupancy"
part: Part II · The GPU Execution and Memory Model ★
focus: ★★★ Core
time: 12 h
summary: What the hardware actually does with your threads. The streaming multiprocessor (SM) and its warp schedulers, CUDA cores, special-function units, tensor cores, register file and shared memory; how blocks are assigned to SMs and why their order is unspecified; warps and the SIMT model, with lanes, active masks and independent thread scheduling; branch divergence and how to avoid it; latency hiding through massive multithreading and Little's law; occupancy, its resource limits and when it does and doesn't matter; and waves and tail effects. Project: a cycle-level simulator of an SM's warp schedulers showing how occupancy hides memory latency, and how divergence and instruction-level parallelism change throughput.
---

The first modules treated the GPU as "a lot of threads". To write fast kernels, you need a more accurate picture. This module opens the box. Every performance rule in the rest of the course follows from what you'll learn here.

## 6.1 The streaming multiprocessor

A GPU is an array of **streaming multiprocessors** (SMs) sharing an L2 cache and DRAM. The T4 that runs this course's examples has 40 SMs, an A100 has 108, an H100 has 132. Each SM is a self-contained processor:

<svg viewBox="0 0 720 330" class="figure" role="img" aria-label="Diagram of a streaming multiprocessor">
<rect x="10" y="10" width="700" height="310" rx="12" fill="none" stroke="currentColor" stroke-opacity=".4"/>
<text x="24" y="34" font-weight="700" fill="currentColor">Streaming multiprocessor (SM)</text>
<g font-size="12" fill="currentColor">
<g transform="translate(24,48)">
<rect width="160" height="190" rx="8" fill="#76b900" fill-opacity=".12" stroke="#76b900"/>
<text x="10" y="20" font-weight="700">Partition 0</text>
<text x="10" y="42">warp scheduler + dispatch</text>
<text x="10" y="62">register file 64 KB</text>
<rect x="10" y="74" width="140" height="40" rx="4" fill="#4c8bf5" fill-opacity=".3"/><text x="18" y="98">16–32 FP32 / INT32 cores</text>
<rect x="10" y="120" width="68" height="28" rx="4" fill="#f5a623" fill-opacity=".35"/><text x="16" y="138">tensor core</text>
<rect x="82" y="120" width="68" height="28" rx="4" fill="#d0021b" fill-opacity=".25"/><text x="96" y="138">SFU, LD/ST</text>
<text x="10" y="172">holds up to 8–16 warps</text>
</g>
<g transform="translate(194,48)"><rect width="160" height="190" rx="8" fill="#76b900" fill-opacity=".12" stroke="#76b900"/><text x="10" y="20" font-weight="700">Partition 1</text><text x="10" y="100">(identical)</text></g>
<g transform="translate(364,48)"><rect width="160" height="190" rx="8" fill="#76b900" fill-opacity=".12" stroke="#76b900"/><text x="10" y="20" font-weight="700">Partition 2</text><text x="10" y="100">(identical)</text></g>
<g transform="translate(534,48)"><rect width="160" height="190" rx="8" fill="#76b900" fill-opacity=".12" stroke="#76b900"/><text x="10" y="20" font-weight="700">Partition 3</text><text x="10" y="100">(identical)</text></g>
<rect x="24" y="250" width="670" height="56" rx="8" fill="#9b59b6" fill-opacity=".18" stroke="#9b59b6"/>
<text x="36" y="272" font-weight="700">L1 data cache / shared memory (unified, 96–256 KB)</text>
<text x="36" y="292">+ texture units, constant cache, instruction cache</text>
</g>
</svg>

- **Four partitions (sub-cores)**, each with its own warp scheduler, register file slice and execution units. A warp is assigned to one partition for its whole life.
- **Execution units**: FP32/INT32 "CUDA cores", FP64 units (many on data-centre parts, few on gaming parts), special function units (SFU) for `sinf`, `expf`, `rsqrtf`, load/store units, and tensor cores for matrix multiply-accumulate.
- **Register file**: 64 K 32-bit registers per SM (256 KB), the largest and fastest memory on the chip, partitioned among resident threads.
- **Unified L1/shared memory**: a configurable split between hardware-managed cache and programmer-managed shared memory.

How a launch maps onto this hardware:

1. The grid's blocks are queued. A **block scheduler** places each block on an SM that has enough free resources (threads, registers, shared memory, block slots). A block **never migrates**: it stays on its SM until all of its threads finish.
2. Several blocks can be **resident** on one SM at once, up to the hardware limits (§6.5).
3. When a block finishes, the next queued block takes its place.
4. **Block order is unspecified.** Block 7 may run before block 0, on a different SM, or simultaneously. Correct kernels never depend on the order of blocks or on one block waiting for another (except with cooperative launches, Module 22).

:::quiz single
Which statement about thread blocks is guaranteed?
- [ ] Block 0 finishes before block 1 starts
- [x] All threads of one block run on the same SM, which it never leaves
- [ ] Each SM runs exactly one block
- [ ] Blocks run in the order of `blockIdx.x`
> Residency is per SM, which is why threads of a block can share memory and synchronise, while threads of different blocks cannot.
:::

:::quiz multi
Which resources does an SM divide among its resident blocks?
- [x] The register file
- [x] Shared memory
- [x] Thread and warp slots
- [ ] The global memory of the GPU
> Global memory is device-wide; the other three are per-SM and cap how many blocks fit at once.
:::

## 6.2 Warps and SIMT

The SM doesn't schedule individual threads. It schedules **warps**: groups of 32 threads with consecutive IDs within a block. Threads 0–31 of a block form warp 0, threads 32–63 warp 1, and so on. For 2-D and 3-D blocks, the linear thread index `tid = threadIdx.x + threadIdx.y·blockDim.x + threadIdx.z·blockDim.x·blockDim.y` decides the warp, so x varies fastest.

Each cycle, a warp scheduler picks one **eligible** warp and issues its next instruction **for all 32 lanes at once**. NVIDIA calls this **SIMT**: single instruction, multiple threads. It looks like each thread runs its own program, but the hardware executes a warp in lockstep where it can.

Consequences:

- **Block sizes should be multiples of 32.** A 100-thread block occupies four warps, the last with only 4 of 32 lanes active, wasting 28% of the execution slots.
- The **lane** is a thread's position within its warp: `threadIdx.x % 32` for 1-D blocks. Warp-level primitives (Module 11) exchange data between lanes.
- Since Volta (CC 7.0), threads have **independent thread scheduling**: each has its own program counter, and diverged threads can interleave. Code must not assume that a warp's threads move in lockstep; explicit `__syncwarp()` or `*_sync` primitives provide that guarantee.

:::widget threadmap n=96 block=64
:::

:::quiz single
A 2-D block is 16 × 8 threads. Which warp contains the thread with `threadIdx = (5, 3)`?
- [ ] Warp 0
- [x] Warp 1
- [ ] Warp 3
- [ ] Warp 5
> Linear index = 5 + 3·16 = 53, and 53 / 32 = 1.
:::

:::quiz multi
Why should the block size be a multiple of 32?
- [x] Warps are always 32 lanes; a partial warp wastes the unused lanes
- [x] Wasted lanes still occupy scheduler issue slots
- [ ] Other sizes fail to launch
- [ ] It guarantees memory coalescing
> Other sizes launch fine — they just waste hardware.
:::

:::exercise Lanes and warps in 2-D blocks
Write `__device__ int linear_tid()` (the thread's linear index within its block, for 1-, 2- or 3-D blocks), and a kernel `warp_info(int *warp, int *lane)` that stores, for every thread at index `linear_tid() + blockIdx.x * threads_per_block`, its warp number within the block and its lane.
```cuda starter
__device__ int linear_tid() {
    return threadIdx.x;
}

__global__ void warp_info(int *warp, int *lane) {
    int t = linear_tid();
    int per_block = blockDim.x * blockDim.y * blockDim.z;
    int g = blockIdx.x * per_block + t;
    warp[g] = t / 32;
    lane[g] = t % 32;
}
```
```cuda solution
__device__ int linear_tid() {
    return threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y;
}

__global__ void warp_info(int *warp, int *lane) {
    int t = linear_tid();
    int per_block = blockDim.x * blockDim.y * blockDim.z;
    int g = blockIdx.x * per_block + t;
    warp[g] = t / 32;
    lane[g] = t % 32;
}
```
```cuda tests
int main() {
    int *w, *l;
    cudaMallocManaged(&w, 2 * 128 * sizeof(int));
    cudaMallocManaged(&l, 2 * 128 * sizeof(int));
    for (int i = 0; i < 256; i++) w[i] = l[i] = -1;
    warp_info<<<2, dim3(16, 8)>>>(w, l);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_INT(w[53], 1);                   // thread (5,3) of block 0
    CHECK_INT(l[53], 21);
    CHECK_INT(w[128 + 127], 3);            // last thread of block 1
    CHECK_INT(l[128 + 127], 31);
    int missing = 0;
    for (int i = 0; i < 256; i++) missing += (w[i] < 0);
    CHECK_INT(missing, 0);                 // every slot written exactly by its thread
    warp_info<<<1, dim3(4, 4, 4)>>>(w, l);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_INT(w[63], 1);
    CHECK_INT(l[40], 8);
    return CM_DONE();
}
```
- **L1–L3** x varies fastest, then y, then z: the same row-major linearisation used for 2-D and 3-D arrays. The starter ignored y and z, so in a 16 × 8 block, the 8 threads with the same `threadIdx.x` all claimed the same slot.
- **L7–L10** Warp = linear index / 32, lane = linear index % 32. These are the only definitions the hardware uses: a warp may span several rows of a 2-D block (two 16-wide rows here).
:::

## 6.3 Branch divergence

When the threads of a warp take different paths at a branch, the warp executes **both** paths one after the other, each with only the threads that took it enabled (the **active mask**). This is **divergence**:

```cuda norun
if (threadIdx.x % 2 == 0)      // half the lanes of every warp
    a();                        // runs with 16 lanes active, 16 idle
else
    b();                        // then this, with the other 16
// the warp reconverges here
```

The warp spends time(a) + time(b), and each path runs at half efficiency. Rules of thumb:

- Divergence costs only **within** a warp. If the condition is the same for all 32 lanes (warp-uniform), only one path runs. `if (threadIdx.x / 32 % 2 == 0)` costs nothing.
- Short branches become **predicated** instructions (both computed, one discarded), which is often cheap.
- Divergence is expensive when the branches are long and unbalanced, in data-dependent loops (`while (x > eps)` where lanes need different iteration counts), and in recursive or irregular algorithms.
- The bounds check `if (i < n)` diverges only in the last warp. It's harmless.

Fixes: reorganise work so that each warp sees uniform conditions (sort or bin items by type first); replace branches with arithmetic (`y = c ? a : b`, `fminf`); split one kernel with very different paths into several kernels.

On the T4, this kernel times a branch that depends on the lane against one that depends on the warp (`clock64()` reads the SM's cycle counter):

```cuda gpu
#include <cstdio>

__device__ float work(float x, int iters) {
    for (int k = 0; k < iters; k++) x = sinf(x) * 1.0001f + 0.5f;
    return x;
}

template <bool BY_WARP>
__global__ void branchy(float *out, long long *cycles) {
    int t = threadIdx.x;
    bool cond = BY_WARP ? ((t / 32) % 2 == 0) : (t % 2 == 0);
    long long start = clock64();
    float x = t;
    if (cond) x = work(x, 2000); else x = work(x + 1, 2000);
    long long stop = clock64();
    out[t] = x;
    if (t == 0) *cycles = stop - start;
}

int main() {
    float *out; long long *c;
    cudaMallocManaged(&out, 64 * sizeof(float));
    cudaMallocManaged(&c, sizeof(long long));
    branchy<false><<<1, 64>>>(out, c); cudaDeviceSynchronize();
    printf("condition differs within each warp: %lld cycles\n", *c);
    branchy<true><<<1, 64>>>(out, c); cudaDeviceSynchronize();
    printf("condition uniform per warp:         %lld cycles\n", *c);
    cudaFree(out); cudaFree(c);
}
```

Expect the divergent version to take about twice as long: every warp executes both 2000-iteration loops.

:::quiz single
In which branch do the 32 threads of each warp **not** diverge (block size 256)?
- [ ] `if (threadIdx.x % 2)`
- [ ] `if (threadIdx.x < 100)`
- [x] `if ((threadIdx.x / 32) % 2 == 0)`
- [ ] `if (data[threadIdx.x] > 0)` for random data
> Warp-uniform conditions depend only on `threadIdx.x / 32` (and block-wide values).
:::

:::quiz multi
Which statements about divergence are true?
- [x] A divergent warp executes each taken path in turn with some lanes masked off
- [x] Different warps taking different paths costs nothing extra
- [x] Short `if`s may be compiled to predicated instructions
- [ ] Divergence makes results incorrect
> Divergence is a performance issue, never a correctness one.
:::

:::exercise Make the work warp-uniform
A kernel processes elements of two kinds: even indices need the "heavy" routine, odd indices the "light" one. With the natural mapping (thread t → element t), every warp diverges. Write `__host__ __device__ int element_for(int t)`, which maps threads to elements so that **all 32 threads of a warp get elements of the same parity**, while every element in `0..n−1` is still handled by exactly one thread. Assume `n` is a multiple of 64. (Hint: think in pairs of warps.)
```cuda starter
__host__ __device__ int element_for(int t) {
    return t;
}
```
```cuda solution
__host__ __device__ int element_for(int t) {
    int pair = t / 64;
    int r = t % 64;
    int parity = r / 32;
    int lane = r % 32;
    return pair * 64 + 2 * lane + parity;
}
```
```cuda tests
#include <vector>
int main() {
    const int n = 4096;
    std::vector<int> seen(n, 0);
    for (int t = 0; t < n; t++) {
        int e = element_for(t);
        CHECK(e >= 0 && e < n);
        if (e >= 0 && e < n) seen[e]++;
    }
    int bad = 0;
    for (int e = 0; e < n; e++) bad += seen[e] != 1;
    CHECK_INT(bad, 0);                                  // a bijection
    int mixed = 0;
    for (int w = 0; w < n / 32; w++) {
        int p = element_for(w * 32) % 2;
        for (int l = 1; l < 32; l++) mixed += element_for(w * 32 + l) % 2 != p;
    }
    CHECK_INT(mixed, 0);                                // every warp has one parity
    CHECK_INT(element_for(0), 0);
    CHECK_INT(element_for(32), 1);
    CHECK_INT(element_for(33), 3);
    return CM_DONE();
}
```
- **L2** Group the threads into pairs of warps, 64 threads covering 64 elements.
- **L3–L5** Within the pair, the first warp (`r < 32`) takes the even elements and the second the odd ones; `lane` picks which one.
- **L6** Element = base of the pair + 2·lane + parity. Warp 0 handles 0, 2, …, 62 and warp 1 handles 1, 3, …, 63. Every element is covered once, and no warp diverges. The price is that neighbouring lanes now access every other element, a stride-2 access pattern (Module 7 quantifies that cost). In practice you'd often go further and store the two kinds of items in separate arrays.
:::

## 6.4 Latency hiding

A load from global memory takes around 400–800 cycles. A CPU hides latency with caches, prefetching and out-of-order execution. A GPU instead keeps **many warps resident** and switches between them for free: register state stays in the register file, so "switching" means only that the scheduler picks a different warp next cycle.

When warp A issues a load and must wait for it, the scheduler issues instructions from warps B, C, D, … The latency is hidden if there's always some warp ready to issue. **Little's law** says how much work must be in flight:

> concurrency needed = throughput × latency

For memory: to sustain 320 GB/s (T4) with 600 ns latency, about 320 × 10⁹ B/s × 600 × 10⁻⁹ s ≈ 190 KB must be in flight across the GPU, about 4.8 KB per SM. With 4-byte loads, that's 1200 outstanding loads per SM: dozens of warps each with a load in flight, or fewer warps each issuing several independent loads.

The two ways to supply that parallelism:

- **Thread-level parallelism (TLP)**: more resident warps (higher occupancy).
- **Instruction-level parallelism (ILP)**: each thread issues several independent operations before needing the first result, e.g. each thread processes 4 elements with loads issued back to back.

:::widget roofline
:::

:::quiz single
Why can a GPU switch between warps every cycle at no cost?
- [ ] It saves and restores registers very quickly
- [x] Every resident warp's registers stay in the register file permanently, so no state has to be saved
- [ ] Warps share registers
- [ ] The OS does the switching
> This is why the register file is so large, and why register usage limits occupancy.
:::

:::quiz multi
A memory-bound kernel achieves low bandwidth. Which changes can help hide latency?
- [x] More resident warps per SM
- [x] Each thread loading several independent elements before using them
- [ ] Adding `__syncthreads()` after every load
- [ ] Using fewer, bigger blocks of 32 threads
> Barriers after each load serialise the memory operations instead of overlapping them.
:::

:::exercise Little's law
Write two host functions. `double bytes_in_flight(double bandwidth_GBs, double latency_ns)` returns the bytes that must be in flight to sustain the bandwidth (Little's law: GB/s × ns = bytes). `int warps_per_sm(double bandwidth_GBs, double latency_ns, int sms, int bytes_per_warp_load)` returns how many warps per SM are needed if each warp keeps one load of `bytes_per_warp_load` in flight, rounded **up**.
```cuda starter
double bytes_in_flight(double bandwidth_GBs, double latency_ns) {
    return bandwidth_GBs / latency_ns;
}

int warps_per_sm(double bandwidth_GBs, double latency_ns, int sms, int bytes_per_warp_load) {
    return (int)(bytes_in_flight(bandwidth_GBs, latency_ns) / sms / bytes_per_warp_load);
}
```
```cuda solution
#include <cmath>

double bytes_in_flight(double bandwidth_GBs, double latency_ns) {
    return bandwidth_GBs * latency_ns;
}

int warps_per_sm(double bandwidth_GBs, double latency_ns, int sms, int bytes_per_warp_load) {
    double per_sm = bytes_in_flight(bandwidth_GBs, latency_ns) / sms;
    return (int)std::ceil(per_sm / bytes_per_warp_load);
}
```
```cuda tests
int main() {
    CHECK_DBL(bytes_in_flight(320, 600), 192000, 1e-6);       // T4
    CHECK_DBL(bytes_in_flight(2000, 500), 1e6, 1e-6);          // A100-class HBM
    CHECK_INT(warps_per_sm(320, 600, 40, 128), 38);            // 4800 B per SM / 128 B per warp = 37.5 -> 38
    CHECK_INT(warps_per_sm(320, 600, 40, 512), 10);            // float4 loads: 9.4 -> 10
    CHECK_INT(warps_per_sm(1000, 400, 100, 4000), 1);
    return CM_DONE();
}
```
- **L3–L5** 1 GB/s × 1 ns = 10⁹ B/s × 10⁻⁹ s = 1 byte, so the product is directly in bytes. The starter divided instead.
- **L7–L10** Split the requirement over the SMs, then over the bytes each warp keeps in flight, rounding up: you can't have half a warp. A warp loading one `float` per lane has 128 B in flight; with `float4` loads (Module 7), 512 B. That's 4× fewer warps needed, which is the ILP argument in numbers. The T4 holds at most 32 warps per SM, so the first case (38) shows plain `float` loads *can't* fully hide its latency through occupancy alone.
:::

## 6.5 Occupancy

**Occupancy** = resident warps per SM ÷ the maximum the SM supports. The number of blocks that fit on an SM is the **minimum** over several limits:

| Limit (T4, CC 7.5) | Value | Blocks per SM it allows |
|---|---|---|
| threads (warps) per SM | 1024 (32 warps) | 1024 / threads per block |
| blocks per SM | 16 | 16 |
| registers per SM | 65 536, allocated per warp in units of 256 | 65 536 / (warps per block × regs per warp rounded up to 256) |
| shared memory per SM | 64 KB | 64 KB / shared per block |

Other GPUs differ (A100: 2048 threads, 32 blocks, 164 KB shared per SM). Query them with `cudaGetDeviceProperties`, or ask the runtime: `cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, blockSize, dynSmem)`. `cudaOccupancyMaxPotentialBlockSize` suggests a block size. Compile with `-Xptxas -v` to see each kernel's registers and shared memory.

:::widget occupancy threads=256 regs=64 smem=16
:::

Does occupancy matter? Only up to the point where latency is hidden. Many of the fastest kernels (matrix multiplication, FFTs) run at 25–50% occupancy because each thread has lots of ILP and uses many registers to keep data close. Low occupancy *with* little ILP is the problem. Use occupancy as a diagnostic, not a target.

:::quiz single
On the T4, a kernel uses 256-thread blocks and 64 registers per thread, and no shared memory. How many blocks fit on one SM?
- [ ] 1
- [ ] 2
- [x] 4
- [ ] 16
> Threads allow 1024/256 = 4. Registers: 8 warps × 64 × 32 = 16 384 per block, 65 536/16 384 = 4. Both limits give 4, so occupancy is 32/32 warps = 100%.
:::

:::quiz multi
Which of these can reduce occupancy?
- [x] Using more registers per thread
- [x] Using more shared memory per block
- [x] Very small blocks (e.g. 32 threads) on a GPU with a 16-blocks-per-SM limit
- [ ] Launching more blocks
> More blocks than fit just wait in the queue; they don't reduce residency.
:::

:::exercise An occupancy calculator
Write `int blocks_per_sm(int threads, int regs, int smem_bytes)` for the T4's limits: 1024 threads per SM, 16 blocks per SM, 65 536 registers per SM allocated **per warp** in units of 256 registers, and 65 536 bytes of shared memory per SM. Return the number of resident blocks (0 if one block doesn't fit), and write `double occupancy(int threads, int regs, int smem_bytes)` = resident warps / 32.
```cuda starter
int blocks_per_sm(int threads, int regs, int smem_bytes) {
    return 1024 / threads;
}

double occupancy(int threads, int regs, int smem_bytes) {
    return blocks_per_sm(threads, regs, smem_bytes) / 32.0;
}
```
```cuda solution
#include <algorithm>

int blocks_per_sm(int threads, int regs, int smem_bytes) {
    int warps = (threads + 31) / 32;
    int by_threads = 1024 / (warps * 32);
    int regs_per_warp = (regs * 32 + 255) / 256 * 256;
    int by_regs = 65536 / (regs_per_warp * warps);
    int by_smem = smem_bytes > 0 ? 65536 / smem_bytes : 16;
    return std::min({by_threads, by_regs, by_smem, 16});
}

double occupancy(int threads, int regs, int smem_bytes) {
    int warps = (threads + 31) / 32;
    return blocks_per_sm(threads, regs, smem_bytes) * warps / 32.0;
}
```
```cuda tests
int main() {
    CHECK_INT(blocks_per_sm(256, 32, 0), 4);
    CHECK_DBL(occupancy(256, 32, 0), 1.0, 1e-12);
    CHECK_INT(blocks_per_sm(256, 128, 0), 2);             // registers limit: 2 blocks, 50 %
    CHECK_DBL(occupancy(256, 128, 0), 0.5, 1e-12);
    CHECK_INT(blocks_per_sm(32, 16, 0), 16);              // block-count limit
    CHECK_DBL(occupancy(32, 16, 0), 0.5, 1e-12);
    CHECK_INT(blocks_per_sm(128, 32, 24 * 1024), 2);      // shared memory limit
    CHECK_INT(blocks_per_sm(64, 65, 0), 14);              // 65 regs x 32 = 2080 -> 2304 per warp, 4608 per block
    CHECK_INT(blocks_per_sm(100, 32, 0), 8);              // 100 threads still occupy 4 warps
    CHECK_INT(blocks_per_sm(1024, 255, 0), 0);            // doesn't fit at all
    return CM_DONE();
}
```
- **L4** Resources are allocated per **warp**, so a 100-thread block costs 4 warps.
- **L5** The thread limit, counted in whole warps.
- **L6** Registers per warp, rounded up to the allocation unit of 256: 65 registers × 32 lanes = 2080, rounded to 2304. Without the rounding, 64-thread blocks would seem to fit 15 times; with it, 14.
- **L7** The register limit for whole blocks.
- **L8** The shared-memory limit (no limit if the kernel uses none).
- **L9** The binding constraint is the smallest, capped by the hardware's 16 blocks per SM. A result of 0 means the launch would fail with "too many resources requested".
- **L12–L15** Occupancy counts warps, not blocks: 16 blocks of 1 warp is only 50%. The starter divided blocks by 32.
:::

## 6.6 Waves and the tail effect

If the GPU holds `B` blocks at once (SMs × blocks per SM), a grid of `G` blocks executes in ⌈G / B⌉ **waves**. When the last wave is only partly full, part of the GPU sits idle at the end: the **tail effect**.

On the T4, with 4 blocks per SM, B = 160. A grid of 161 blocks needs two waves, and the second runs one block while 159 slots idle. For short kernels with few blocks, choose grid sizes that are a multiple of B, or use many small blocks so the tail is a small fraction. With a grid-stride loop, the natural choice is a grid of exactly B blocks (or a small multiple), computed from `cudaOccupancyMaxActiveBlocksPerMultiprocessor` × the SM count.

:::quiz single
A kernel's blocks all take the same time. On a GPU holding 160 blocks at once, how much longer does a 161-block grid take than a 160-block grid?
- [ ] About 0.6% longer
- [x] About twice as long
- [ ] The same time
- [ ] 161 times as long
> The 161st block runs in a second wave of its own.
:::

:::quiz multi
How can you reduce the tail effect?
- [x] Make the grid a multiple of the number of blocks the GPU holds at once
- [x] Use a grid-stride loop with a grid sized to fill the GPU exactly
- [x] Use many small blocks so the last partial wave is a small fraction of the run
- [ ] Use 1024-thread blocks always
> Bigger blocks mean fewer, longer-lasting blocks: a worse tail, not a better one.
:::

:::exercise Waves and tail efficiency
Write `int waves(int grid, int sms, int blocks_per_sm)`, the number of waves ⌈grid / (sms × blocks_per_sm)⌉, and `double wave_efficiency(int grid, int sms, int blocks_per_sm)`, the fraction of block slots doing useful work over the whole run: grid / (waves × slots). Then write `int best_grid(int min_blocks, int sms, int blocks_per_sm)`: the smallest grid of at least `min_blocks` blocks with no partial last wave.
```cuda starter
int waves(int grid, int sms, int blocks_per_sm) {
    return grid / (sms * blocks_per_sm);
}

double wave_efficiency(int grid, int sms, int blocks_per_sm) {
    return 1.0;
}

int best_grid(int min_blocks, int sms, int blocks_per_sm) {
    return min_blocks;
}
```
```cuda solution
int waves(int grid, int sms, int blocks_per_sm) {
    int slots = sms * blocks_per_sm;
    return (grid + slots - 1) / slots;
}

double wave_efficiency(int grid, int sms, int blocks_per_sm) {
    int slots = sms * blocks_per_sm;
    return (double)grid / ((double)waves(grid, sms, blocks_per_sm) * slots);
}

int best_grid(int min_blocks, int sms, int blocks_per_sm) {
    int slots = sms * blocks_per_sm;
    return waves(min_blocks, sms, blocks_per_sm) * slots;
}
```
```cuda tests
int main() {
    CHECK_INT(waves(160, 40, 4), 1);
    CHECK_INT(waves(161, 40, 4), 2);
    CHECK_INT(waves(1, 40, 4), 1);
    CHECK_DBL(wave_efficiency(160, 40, 4), 1.0, 1e-12);
    CHECK_DBL(wave_efficiency(161, 40, 4), 161.0 / 320.0, 1e-12);
    CHECK_DBL(wave_efficiency(1000, 108, 8), 1000.0 / 1728.0, 1e-12);
    CHECK_INT(best_grid(161, 40, 4), 320);
    CHECK_INT(best_grid(160, 40, 4), 160);
    return CM_DONE();
}
```
- **L1–L4** Waves is a ceiling division by the number of slots. The starter's plain integer division gave 1 wave for 161 blocks and 0 waves for fewer than 160.
- **L6–L9** Useful block-slots divided by the slots available over all waves. 161 blocks on 160 slots is barely 50% efficient: a second wave runs one block on an otherwise idle GPU.
- **L11–L14** Round up to whole waves. In practice you either make the grid this size and let a grid-stride loop distribute the work, or split the work into many small blocks so that a partial last wave matters little.
:::

## Module project: an SM simulator

**Goal.** Build a simplified cycle-level simulator of one SM to make latency hiding, occupancy, ILP and divergence tangible. The model:

- 4 warp schedulers; warp w belongs to scheduler w % 4. Each cycle, each scheduler issues one instruction from the oldest **ready** warp among its own.
- Every warp runs the same program: a loop of `iters` iterations, each with `ilp` independent loads (latency `mem_lat` cycles) followed by `alu` dependent arithmetic instructions (latency 4 cycles each) that need the loads' results.
- Divergence is modelled as a factor: a divergent warp executes the arithmetic part `paths` times.

The simulator reports cycles, the fraction of issue slots used, and the achieved memory throughput in loads per cycle. Experiments: sweep the warps per SM from 1 to 32; compare ILP 1 with ILP 4 at low occupancy; and measure divergence with 2 and 4 paths.

This is plain C++: it runs on the CPU, both in the browser runner and in your terminal.

:::answer Full solution with line-by-line explanation
```cuda
#include <cstdio>
#include <vector>

struct Config { int warps, iters, ilp, alu, mem_lat, paths; };
struct Result { long long cycles; double issue_util, loads_per_cycle; };

Result simulate(Config c) {
    const int SCHED = 4, ALU_LAT = 4;
    struct Warp { int iter = 0, pc = 0; long long ready_at = 0; long long loads_back = 0; };
    std::vector<Warp> w(c.warps);
    int body = c.ilp + c.alu * c.paths;
    long long cycle = 0, issued = 0, loads = 0;
    int done = 0;
    while (done < c.warps) {
        for (int s = 0; s < SCHED; s++) {
            for (int k = s; k < c.warps; k += SCHED) {
                Warp &x = w[k];
                if (x.iter >= c.iters || x.ready_at > cycle) continue;
                if (x.pc < c.ilp) {
                    x.loads_back = cycle + c.mem_lat;
                    loads++;
                    x.ready_at = cycle + 1;
                } else {
                    long long start = (x.pc == c.ilp) ? x.loads_back : cycle;
                    if (start > cycle) { x.ready_at = start; continue; }
                    x.ready_at = cycle + ALU_LAT;
                }
                issued++;
                if (++x.pc == body) {
                    x.pc = 0;
                    if (++x.iter == c.iters) done++;
                }
                break;
            }
        }
        cycle++;
    }
    return {cycle, issued / (4.0 * cycle), (double)loads / cycle};
}

void row(const char *label, Config c) {
    Result r = simulate(c);
    printf("%-28s %8lld cycles   issue %5.1f%%   loads/cycle %6.3f\n",
           label, r.cycles, 100 * r.issue_util, r.loads_per_cycle);
}

int main() {
    Config base{1, 256, 1, 8, 500, 1};
    printf("1) occupancy sweep: 256 loop iterations shared among the warps\n");
    for (int warps : {1, 2, 4, 8, 16, 32}) {
        Config c = base;
        c.warps = warps; c.iters = 256 / warps;
        char label[64];
        snprintf(label, sizeof label, "   %2d warps/SM (%3.0f%% occ.)", warps, 100.0 * warps / 32);
        row(label, c);
    }
    printf("2) ILP at low occupancy (8 warps)\n");
    for (int ilp : {1, 2, 4}) {
        Config c = base;
        c.warps = 8; c.ilp = ilp; c.iters = 32 / ilp;
        char label[64];
        snprintf(label, sizeof label, "   ILP %d", ilp);
        row(label, c);
    }
    printf("3) divergence (32 warps, ALU-heavy: 64 ALU ops per load)\n");
    for (int paths : {1, 2, 4}) {
        Config c = base;
        c.warps = 32; c.iters = 8; c.alu = 64; c.paths = paths;
        char label[64];
        snprintf(label, sizeof label, "   %d path(s) per warp", paths);
        row(label, c);
    }
}
```
- **L1–L2** Headers.
- **L4–L5** The experiment parameters and results.
- **L8** Four schedulers; dependent arithmetic has a 4-cycle latency, about right for FP32 on recent GPUs.
- **L9** A warp's state: which loop iteration and which instruction (`pc`) it's on, the cycle at which it can issue next, and when its outstanding loads return.
- **L11** One loop body = `ilp` loads plus the arithmetic, repeated `paths` times when divergent: a diverged warp executes each path in turn.
- **L14–L37** The main loop, one iteration per cycle. Each scheduler scans its own warps (`k = s, s+4, …`, L16) from the oldest and issues for the first ready one, then stops (L33): **one instruction per scheduler per cycle**.
- **L18** Skip finished warps and warps still waiting for a result.
- **L19–L22** A load issues and the warp can issue its next independent load next cycle (no waiting). The data arrives `mem_lat` cycles later; with ILP the later loads overlap the earlier ones.
- **L23–L26** The first arithmetic instruction needs the loads' data. If it hasn't arrived, the warp stalls until it does, so the scheduler tries the next warp. Later arithmetic instructions depend on each other, 4 cycles apart.
- **L28–L32** Count the issue, advance the program counter, and wrap to the next iteration at the end of the body.
- **L38** Issue utilisation = instructions issued ÷ (4 schedulers × cycles).
- **L41–L45** Print a result row.
- **L48** The baseline: 256 iterations of 1 load + 8 ALU ops, 500-cycle memory. Every experiment does the same total amount of work, divided among the warps.
- **L49–L56** Experiment 1. With 1 warp the SM is idle more than 99% of the time, waiting on memory. Each doubling of warps nearly halves the runtime, because the warps' memory latencies overlap. At this arithmetic intensity even 32 warps leave the schedulers mostly idle: the kernel is latency-bound, and only more independent work would help.
- **L57–L64** Experiment 2. The same total work at 8 warps, with each warp issuing 1, 2 or 4 independent loads per iteration (and correspondingly fewer iterations). The loads of one iteration overlap, so ILP 4 waits on memory a quarter as often and runs almost 4× faster: ILP substitutes for occupancy.
- **L65–L72** Experiment 3. At full occupancy and with an ALU-bound body, divergence multiplies the arithmetic work by the number of paths, and the runtime grows almost in proportion.

Output:

```text
1) occupancy sweep: 256 loop iterations shared among the warps
    1 warps/SM (  3% occ.)     136189 cycles   issue   0.4%   loads/cycle  0.002
    2 warps/SM (  6% occ.)      68093 cycles   issue   0.8%   loads/cycle  0.004
    4 warps/SM ( 12% occ.)      34045 cycles   issue   1.7%   loads/cycle  0.008
    8 warps/SM ( 25% occ.)      17022 cycles   issue   3.4%   loads/cycle  0.015
   16 warps/SM ( 50% occ.)       8512 cycles   issue   6.8%   loads/cycle  0.030
   32 warps/SM (100% occ.)       4292 cycles   issue  13.4%   loads/cycle  0.060
2) ILP at low occupancy (8 warps)
   ILP 1                        17022 cycles   issue   3.4%   loads/cycle  0.015
   ILP 2                         8527 cycles   issue   3.8%   loads/cycle  0.030
   ILP 4                         4309 cycles   issue   4.5%   loads/cycle  0.059
3) divergence (32 warps, ALU-heavy: 64 ALU ops per load)
   1 path(s) per warp            6308 cycles   issue  65.9%   loads/cycle  0.041
   2 path(s) per warp           12160 cycles   issue  67.9%   loads/cycle  0.021
   4 path(s) per warp           20340 cycles   issue  80.9%   loads/cycle  0.013
```

The numbers reproduce the qualitative behaviour of real GPUs: latency hiding needs either many warps or independent work per warp, issue slots saturate once enough warps are resident, and divergence costs exactly the serialised paths. Real SMs add caches, multiple instruction types, dual issue and memory-bandwidth limits, but this mental model is the one profilers use when they report "stall reasons" (Module 18).
:::
