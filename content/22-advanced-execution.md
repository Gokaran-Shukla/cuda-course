---
title: Advanced Execution: Persistent Kernels, Cooperative Launch and Dynamic Parallelism
part: Part V · Libraries, Advanced Features and Numerics
focus: ★★ Important
time: 9 h
summary: Ways of organising execution beyond "one launch, one grid, one pass". Persistent kernels that stay resident and pull work from a queue; the "last block" pattern for finishing a computation inside one kernel; cooperative launch and grid-wide synchronisation, with the co-residency rule that makes it safe; dynamic parallelism, where kernels launch kernels, and its CUDA 12 programming model; relocatable device code and device linking; thread block clusters, distributed shared memory and asynchronous copies on newer GPUs; and how to choose among them. Project: 2000 time steps of a 1-D heat equation done four ways on the T4: a launch per step, a CUDA graph, one cooperative kernel with grid.sync(), and a single block in shared memory.
---

So far every algorithm has been a sequence of kernels, each a grid of independent blocks, with the kernel boundary serving as the only global synchronisation point. That model is simple and scalable, but it has costs: launch overhead between steps, data written to global memory only to be read back by the next kernel, and no way for a kernel to adapt its own amount of parallelism. This module covers the tools for going beyond it, and when they pay off.

## 22.1 Persistent kernels and work queues

A **persistent kernel** launches only as many blocks as can be resident at once (SMs × blocks per SM) and loops, fetching work items until none are left:

```cpp
__global__ void persistent(Task *tasks, int ntasks, int *next) {
    __shared__ int t;
    for (;;) {
        if (threadIdx.x == 0) t = atomicAdd(next, 1);     // grab the next task
        __syncthreads();
        if (t >= ntasks) return;                          // uniform across the block
        process(tasks[t]);                                // the whole block works on it
        __syncthreads();                                  // before t is overwritten
    }
}
```

Uses: irregular work whose cost varies a lot per item (blocks that finish early take more, giving dynamic load balancing); avoiding the cost of launching and retiring many short-lived blocks; and keeping per-block state (shared memory, registers) alive across items. The atomic counter is a single global hot spot; with many tiny items, grab several at once.

:::exercise A persistent work queue
Write `persistent_scale(const float *in, float *out, int n, int *next)`: each block repeatedly grabs the next **tile** of `TILE` consecutive elements from the shared counter `*next` (which counts **elements**, starting at 0) and its threads process that tile (`out[i] = 3 * in[i]`), until the tiles run out. Every element must be processed exactly once, including a partial last tile.
```cuda starter
constexpr int TILE = 512;

__global__ void persistent_scale(const float *in, float *out, int n, int *next) {
    __shared__ int base;
    for (;;) {
        if (threadIdx.x == 0) base = atomicAdd(next, 1);
        __syncthreads();
        if (base >= n) return;
        for (int i = base + threadIdx.x; i < base + TILE && i < n; i += blockDim.x) out[i] += 3.0f * in[i];
        __syncthreads();
    }
}
```
```cuda solution
constexpr int TILE = 512;

__global__ void persistent_scale(const float *in, float *out, int n, int *next) {
    __shared__ int base;
    for (;;) {
        if (threadIdx.x == 0) base = atomicAdd(next, TILE);
        __syncthreads();
        if (base >= n) return;
        for (int i = base + threadIdx.x; i < base + TILE && i < n; i += blockDim.x) out[i] += 3.0f * in[i];
        __syncthreads();
    }
}
```
```cuda tests
int main() {
    const int n = 5000;
    float *in, *out;
    int *next;
    cudaMallocManaged(&in, n * sizeof(float));
    cudaMallocManaged(&out, n * sizeof(float));
    cudaMallocManaged(&next, sizeof(int));
    for (int i = 0; i < n; i++) { in[i] = (float)(i % 10); out[i] = 0; }
    *next = 0;
    persistent_scale<<<4, 128>>>(in, out, n, next);
    CHECK_CUDA(cudaDeviceSynchronize());
    int bad = 0;
    for (int i = 0; i < n; i++) bad += out[i] != 3.0f * (i % 10);    // += catches double processing
    CHECK_INT(bad, 0);
    return CM_DONE();
}
```
- **L1** Tile size in elements.
- **L4** The tile's start, shared by the block.
- **L6** Thread 0 claims the next tile by advancing the counter by a **whole tile**. The starter advanced it by 1, so consecutive grabs returned overlapping tiles (0, 1, 2, …) and each element was processed hundreds of times; the test accumulates with `+=` so repeated processing shows up.
- **L7** Make `base` visible to all threads of the block.
- **L8** All threads see the same `base`, so the whole block leaves together once the counter passes n.
- **L9** Process the tile, block-stride, stopping at the tile's end and at n (the partial last tile).
- **L10** Don't let thread 0 overwrite `base` while other threads are still using it.
:::

## 22.2 Finishing inside the kernel: the last-block pattern

A reduction normally needs two kernels: one producing per-block partial sums, another combining them. The **last-block pattern** does both in one: each block writes its partial result, makes it visible with `__threadfence()`, then increments a global counter; the block that sees it is **last** knows all partials are complete and does the final step.

```cpp
__device__ unsigned done = 0;
// ... after computing this block's partial sum:
if (threadIdx.x == 0) {
    partial[blockIdx.x] = s;
    __threadfence();                                   // partial is visible device-wide before the ticket
    unsigned ticket = atomicInc(&done, gridDim.x - 1); // wraps back to 0 after the last block
    is_last = (ticket == gridDim.x - 1);
}
__syncthreads();
if (is_last) { /* sum partial[0 .. gridDim.x-1] */ }
```

`atomicInc(addr, limit)` stores `old >= limit ? 0 : old + 1`, so with limit `gridDim.x − 1` the counter resets itself for the next launch. This pattern (used by CUB internally) works on every GPU and needs no special launch.

:::exercise A single-kernel reduction
Complete `sum_all(const float *x, int n, float *partial, float *result)`. Each block sums its slice into `partial[blockIdx.x]` (provided), then the last block to finish sums the partials into `*result`. The kernel must give the right answer **every time it's launched**, not only the first.
```cuda starter
__device__ unsigned done = 0;

__global__ void sum_all(const float *x, int n, float *partial, float *result) {
    __shared__ float s[256];
    __shared__ bool is_last;
    float v = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) v += x[i];
    s[threadIdx.x] = v;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k /= 2) {
        if (threadIdx.x < k) s[threadIdx.x] += s[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        partial[blockIdx.x] = s[0];
        __threadfence();
        unsigned ticket = atomicInc(&done, gridDim.x);
        is_last = (ticket == gridDim.x - 1);
    }
    __syncthreads();
    if (is_last && threadIdx.x == 0) {
        float t = 0;
        for (int b = 0; b < gridDim.x; b++) t += partial[b];
        *result = t;
    }
}
```
```cuda solution
__device__ unsigned done = 0;

__global__ void sum_all(const float *x, int n, float *partial, float *result) {
    __shared__ float s[256];
    __shared__ bool is_last;
    float v = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) v += x[i];
    s[threadIdx.x] = v;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k /= 2) {
        if (threadIdx.x < k) s[threadIdx.x] += s[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        partial[blockIdx.x] = s[0];
        __threadfence();
        unsigned ticket = atomicInc(&done, gridDim.x - 1);
        is_last = (ticket == gridDim.x - 1);
    }
    __syncthreads();
    if (is_last && threadIdx.x == 0) {
        float t = 0;
        for (int b = 0; b < gridDim.x; b++) t += partial[b];
        *result = t;
    }
}
```
```cuda tests
int main() {
    const int n = 100000, blocks = 13;
    float *x, *partial, *result;
    cudaMallocManaged(&x, n * sizeof(float));
    cudaMallocManaged(&partial, blocks * sizeof(float));
    cudaMallocManaged(&result, sizeof(float));
    for (int i = 0; i < n; i++) x[i] = (i % 4 == 0) ? 1.0f : 0.0f;
    for (int run = 0; run < 3; run++) {
        *result = -1;
        sum_all<<<blocks, 256>>>(x, n, partial, result);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_DBL(*result, 25000, 0);
    }
    return CM_DONE();
}
```
- **L1** The ticket counter lives in global memory and persists between launches.
- **L7–L14** Each block's partial sum: grid-stride accumulation, then the shared-memory tree of Module 12.
- **L15–L17** Thread 0 publishes the partial, and `__threadfence()` makes sure the write is visible to every other block before the ticket is taken.
- **L18** `atomicInc` with limit `gridDim.x − 1` returns the old count and wraps the counter to 0 after the last block, ready for the next launch. With the starter's limit `gridDim.x`, the first launch worked but left the counter at 13; the next launch's tickets ran 13, 0, 1, …, 11, so no block drew ticket 12, nobody did the final sum and `*result` was never written.
- **L19** The block that drew ticket `gridDim.x − 1` is last.
- **L21–L26** The whole block reaches the barrier; the last block's thread 0 adds up all partials.
:::

## 22.3 Cooperative launch and grid-wide synchronisation

Cooperative groups (Module 11) include a **grid group**: `cg::this_grid().sync()` is a barrier across **every thread of the grid**. It's only safe if all blocks are resident at once (a block waiting at the barrier would otherwise wait forever for a block that can't be scheduled until it leaves). So:

1. Launch with `cudaLaunchCooperativeKernel(kernel, grid, block, args, smem, stream)`, which **fails** rather than deadlocks if the grid is too large to be co-resident.
2. Size the grid from the occupancy API: `cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, block, smem)` × number of SMs, and use grid-stride loops inside.
3. Check `cudaDevAttrCooperativeLaunch` on the device.

Grid sync replaces kernel boundaries in iterative algorithms (one kernel for all the steps of a solver), saving launch overhead and letting each block keep registers and shared memory between steps. It's not free: the barrier itself costs a few microseconds per call, and the grid is limited to what fits on the GPU at once.

:::quiz single
Why must every block of a grid using `grid.sync()` be resident at the same time?
- [ ] To share registers
- [x] Blocks waiting at the barrier hold their SM; a block that hasn't started yet could never run and arrive, so the barrier would deadlock
- [ ] Because `grid.sync()` uses shared memory
- [ ] It doesn't need to be
> Cooperative launch checks co-residency and fails instead of hanging.
:::

:::quiz multi
How do you choose the grid size for a cooperative kernel?
- [x] `cudaOccupancyMaxActiveBlocksPerMultiprocessor` for the kernel, block size and shared memory, times the number of SMs (or fewer)
- [x] Use grid-stride loops so any grid size covers all the data
- [ ] One block per data element, as usual
- [ ] Always exactly one block per SM
> The maximum is set by co-residency, not by the data size.
:::

:::exercise How big can a cooperative grid be?
Write `int max_coop_blocks(int threads)` returning the largest grid of `threads`-thread blocks of the provided kernel `iterate` (no dynamic shared memory) that can be **co-resident** on device 0, using the occupancy API and the device's SM count.
```cuda starter
__global__ void iterate(float *x, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) x[i] += 1.0f;
}

int max_coop_blocks(int threads) {
    int per_sm = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, iterate, threads, 0);
    return per_sm;
}
```
```cuda solution
__global__ void iterate(float *x, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) x[i] += 1.0f;
}

int max_coop_blocks(int threads) {
    int per_sm = 0, sms = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, iterate, threads, 0);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    return per_sm * sms;
}
```
```cuda tests
int main() {
    int sms = 0, per = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    for (int t : {128, 256, 1024}) {
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, iterate, t, 0);
        CHECK_INT(max_coop_blocks(t), per * sms);
    }
    CHECK_INT(max_coop_blocks(256) > sms, 1);       // several blocks per SM fit
    return CM_DONE();
}
```
- **L1–L3** A grid-stride kernel, which works for any grid size.
- **L6–L7** Blocks of this kernel that fit on **one** SM at once (limited by threads, registers and shared memory).
- **L8** The number of SMs.
- **L9** The whole GPU holds per-SM × SMs blocks. The starter returned the per-SM figure, using a fraction of the GPU (1/40 on the T4).
:::

## 22.4 Dynamic parallelism

With **dynamic parallelism** a kernel can launch kernels, using the same `<<<>>>` syntax in device code. It suits recursive or adaptive algorithms whose parallelism is discovered as they run: adaptive mesh refinement, tree traversals, recursive quicksort, nested loops whose inner trip counts vary wildly.

```cuda gpu
// nvcc-flags: -rdc=true -lcudadevrt
#include <cstdio>

__global__ void child(int depth) {
    if (threadIdx.x == 0) printf("child at depth %d, %d threads\n", depth, blockDim.x);
}

__global__ void parent() {
    if (threadIdx.x == 0) child<<<1, 4>>>(1);       // launched from the GPU
}

int main() {
    parent<<<1, 32>>>();
    cudaError_t e = cudaDeviceSynchronize();       // waits for the parent and all its children
    printf("%s\n", cudaGetErrorString(e));
}
```

Building it requires **relocatable device code** and the device runtime library: `nvcc -rdc=true file.cu -lcudadevrt` (in the playground, the `// nvcc-flags:` comment adds them; the example above runs on the T4).

The CUDA 12 programming model:

- A child grid launched by a thread is guaranteed to **complete before the parent grid is considered complete**, so the host sees everything finished after synchronising.
- Device-side `cudaDeviceSynchronize()` (waiting for children inside the parent) is **no longer supported** in CUDA 12. Instead use special streams: `cudaStreamTailLaunch` (the child runs after the parent grid finishes, so it can use the parent's results) and `cudaStreamFireAndForget` (runs independently).
- Device launches cost a few microseconds and nesting is limited (24 levels); launching from every thread is a performance disaster. Launch from one thread per block, and only when the child has plenty of work.

In practice dynamic parallelism is used less than expected: flattening the recursion with a work queue (§22.1) or sorting work by size usually performs better. It shines when the alternative is a round trip to the host for every level of refinement.

:::quiz single
What do you need to compile a program that launches kernels from device code?
- [ ] `-G`
- [x] `-rdc=true` and linking `-lcudadevrt`
- [ ] `--use_fast_math`
- [ ] Nothing special
> Device launches need relocatable device code and the device runtime.
:::

:::quiz multi
Which statements about dynamic parallelism in CUDA 12 are true?
- [x] Child grids complete before the parent grid is considered complete
- [x] `cudaStreamTailLaunch` runs a child after the parent grid finishes
- [ ] Every thread should launch its own child kernel for best performance
- [ ] Device-side `cudaDeviceSynchronize()` is the recommended way to wait for children
> Device-side synchronisation was removed; use tail launch.
:::

## 22.5 Separate compilation, clusters and asynchronous copies

**Relocatable device code.** By default each `.cu` file's device code is self-contained: a `__device__` function or variable defined in one file can't be used in another. Compiling with `-rdc=true` (or `-dc`) produces relocatable objects, and a **device link** step (done automatically by `nvcc`, or with `nvcc -dlink`) resolves references across files, as the C linker does for host code. CMake handles this with `CUDA_SEPARABLE_COMPILATION ON`. It costs some optimisation across files unless link-time optimisation (`-dlto`) is enabled.

**Newer hardware** (Hopper, compute capability 9.0, and later) adds a level between block and grid:

- **Thread block clusters**: groups of up to 8 (portable) or 16 blocks guaranteed to run at the same time on neighbouring SMs, declared with `__cluster_dims__(2, 1, 1)` or a launch attribute; `cg::this_cluster().sync()` synchronises them.
- **Distributed shared memory**: a block can read and write the shared memory of other blocks in its cluster (`cluster.map_shared_rank(ptr, rank)`), useful for halos and larger cooperative tiles.
- **Asynchronous copies**: `cuda::memcpy_async` with `cuda::pipeline` (Ampere and later; emulated synchronously on older GPUs) copies global → shared memory without passing through registers, letting a kernel load the next tile while computing on the current one; Hopper's **Tensor Memory Accelerator** (TMA) moves whole multi-dimensional tiles with one instruction. These are the building blocks of the fastest GEMM and attention kernels (CUTLASS, FlashAttention).

None of these run on the course's T4 (compute capability 7.5), so they're described rather than exercised here.

:::quiz single
What does a thread block cluster guarantee?
- [ ] That its blocks run on the same SM
- [x] That its blocks are scheduled at the same time on nearby SMs, so they can synchronise and access each other's shared memory
- [ ] That it uses tensor cores
- [ ] That it runs before all other blocks
> Clusters are co-scheduled groups of blocks (compute capability 9.0+).
:::

## 22.6 Choosing

| Need | Tool |
|---|---|
| many short dependent steps, fixed sequence | CUDA graph (Module 19) |
| many steps, small working set that fits one SM | one block, shared memory, `__syncthreads()` |
| many steps, data needs the whole GPU | cooperative kernel with `grid.sync()` |
| irregular, unbalanced work items | persistent kernel with a work queue |
| a final combine step after a parallel phase | last-block pattern |
| parallelism discovered at run time, recursive | dynamic parallelism, or a flattened work queue |

## Module project: one heat equation, four execution strategies

**Goal.** Advance the 1-D heat equation u_t = u_xx on 4096 points for 2000 explicit time steps (the scheme of Module 16, with r = Δt/Δx² = 0.25 and fixed zero ends, starting from a square pulse of width 128 in the middle) in four ways, check that all give **bit-identical** results, and compare the time per step:

1. one kernel launch per step (ping-pong buffers);
2. the same 2000 launches captured in a CUDA graph;
3. one cooperative kernel looping over steps with `grid.sync()` between them;
4. one block of 1024 threads keeping the whole array in shared memory, with `__syncthreads()` between steps.

It's a GPU program: open it in the playground and press Run.

:::answer Full solution with line-by-line explanation
```cuda gpu
#include <cstdio>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)

constexpr int N = 4096, STEPS = 2000;
constexpr float R = 0.25f;

__global__ void step(const float *u, float *v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0 || i >= N - 1) { if (i < N) v[i] = u[i]; return; }
    v[i] = u[i] + R * (u[i - 1] - 2 * u[i] + u[i + 1]);
}

__global__ void persistent(float *u, float *v) {
    cg::grid_group grid = cg::this_grid();
    for (int s = 0; s < STEPS; s++) {
        for (int i = grid.thread_rank(); i < N; i += grid.size())
            v[i] = (i == 0 || i == N - 1) ? u[i] : u[i] + R * (u[i - 1] - 2 * u[i] + u[i + 1]);
        grid.sync();
        float *t = u; u = v; v = t;
    }
}

__global__ void one_block(float *u) {
    __shared__ float a[N], b[N];
    for (int i = threadIdx.x; i < N; i += blockDim.x) a[i] = u[i];
    __syncthreads();
    float *p = a, *q = b;
    for (int s = 0; s < STEPS; s++) {
        for (int i = threadIdx.x; i < N; i += blockDim.x)
            q[i] = (i == 0 || i == N - 1) ? p[i] : p[i] + R * (p[i - 1] - 2 * p[i] + p[i + 1]);
        __syncthreads();
        float *t = p; p = q; q = t;
    }
    for (int i = threadIdx.x; i < N; i += blockDim.x) u[i] = p[i];
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::vector<float> h0(N, 0.0f), h(N);
    for (int i = N / 2 - 64; i < N / 2 + 64; i++) h0[i] = 1.0f;
    float *u, *v;
    CK(cudaMalloc(&u, N * 4));
    CK(cudaMalloc(&v, N * 4));
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    float ms;
    std::vector<float> ref(N);
    auto reset = [&] { cudaMemcpy(u, h0.data(), N * 4, cudaMemcpyHostToDevice); };
    auto report = [&](const char *name, const float *res) {
        cudaMemcpy(h.data(), res, N * 4, cudaMemcpyDeviceToHost);
        double diff = 0, mass = 0;
        for (int i = 0; i < N; i++) { diff = fmax(diff, fabs(h[i] - ref[i])); mass += h[i]; }
        printf("%-26s %8.2f ms  %6.2f us/step  peak %.4f  mass %.1f  max diff %.1e\n", name, ms, ms * 1000 / STEPS,
               h[N / 2], mass, diff);
    };

    reset();
    step<<<N / 256, 256>>>(u, v);
    reset();
    cudaEventRecord(e0);
    for (int s = 0; s < STEPS; s++) { step<<<N / 256, 256>>>(u, v); float *t = u; u = v; v = t; }
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    cudaEventElapsedTime(&ms, e0, e1);
    cudaMemcpy(ref.data(), u, N * 4, cudaMemcpyDeviceToHost);
    report("one launch per step", u);

    cudaStream_t st;
    cudaStreamCreate(&st);
    cudaGraph_t g;
    cudaGraphExec_t ge;
    reset();
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    float *a = u, *b = v;
    for (int s = 0; s < STEPS; s++) { step<<<N / 256, 256, 0, st>>>(a, b); float *t = a; a = b; b = t; }
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    cudaEventRecord(e0, st);
    CK(cudaGraphLaunch(ge, st));
    cudaEventRecord(e1, st);
    cudaEventSynchronize(e1);
    cudaEventElapsedTime(&ms, e0, e1);
    report("CUDA graph", a);

    int dev = 0, coop = 0, sms = 0, per_sm = 0;
    CK(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, persistent, 256, 0));
    int blocks = std::min(sms * per_sm, N / 256);
    reset();
    void *args[] = {&u, &v};
    cudaEventRecord(e0);
    CK(cudaLaunchCooperativeKernel((void *)persistent, blocks, 256, args, 0, 0));
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    cudaEventElapsedTime(&ms, e0, e1);
    report(coop ? "cooperative, grid.sync()" : "cooperative (unsupported?)", STEPS % 2 ? v : u);
    printf("  (%d blocks of 256 threads; up to %d co-resident blocks per SM)\n", blocks, per_sm);

    reset();
    cudaEventRecord(e0);
    one_block<<<1, 1024>>>(u);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    cudaEventElapsedTime(&ms, e0, e1);
    report("one block, shared memory", u);
    CK(cudaGetLastError());
}
```
- **L1–L8** Headers, the cooperative-groups namespace alias, and error checking.
- **L10–L11** Problem size, number of steps and r = 0.25 (stable, since the explicit scheme needs r ≤ 0.5).
- **L13–L17** One step: interior points get the 3-point update; the two ends are copied unchanged (fixed boundary values).
- **L19–L27** The cooperative version: a grid-stride loop does one step for the points this thread owns, `grid.sync()` makes every point of the new array visible to every thread, then the pointers swap. One launch for all 2000 steps.
- **L29–L41** The single-block version: load the array into two shared buffers, step with `__syncthreads()` between steps (much cheaper than a grid barrier), write the result back.
- **L44–L53** Initial pulse, buffers, events.
- **L54** `reset` reloads the initial condition.
- **L55–L61** `report` copies a result back, computes its total heat ("mass", conserved until heat reaches the ends) and its maximum difference from the reference result, and prints the time per step.
- **L63–L72** Strategy 1 after a warm-up launch: 2000 launches with pointer swaps on the host. Its result becomes the reference.
- **L74–L89** Strategy 2: capture the same 2000 launches (with the same pointer swaps, which happen on the host during capture) and launch the graph once.
- **L91–L95** Strategy 3's grid size: the device must support cooperative launch; blocks per SM from the occupancy API times the SM count, capped at the 16 blocks the data needs.
- **L96–L104** Launch it cooperatively. Kernel arguments are passed as an array of pointers to the values. After an even number of swaps the result is back in `u`.
- **L106–L112** Strategy 4: one launch of one block.
- **L113** Check for errors.

Output (Tesla T4):

```text
one launch per step            7.32 ms    3.66 us/step  peak 0.9570  mass 128.0  max diff 0.0e+00
CUDA graph                     6.33 ms    3.17 us/step  peak 0.9570  mass 128.0  max diff 0.0e+00
cooperative, grid.sync()       4.62 ms    2.31 us/step  peak 0.9570  mass 128.0  max diff 0.0e+00
  (16 blocks of 256 threads; up to 4 co-resident blocks per SM)
one block, shared memory       2.70 ms    1.35 us/step  peak 0.9570  mass 128.0  max diff 0.0e+00
```

All four agree to the last bit (each step does the same floating-point operations in the same order), and the heat is conserved (128 units), with the peak decaying from 1 to 0.957 as the pulse spreads.

The time per step falls from 3.66 µs to 1.35 µs:

- **Launch per step**: each step is a tiny kernel (16 blocks), so it costs mostly the launch and the gap between kernels.
- **Graph**: removes the CPU side of each launch (13% faster), but each step is still a separate kernel that must start and drain.
- **Cooperative**: one launch, with a grid-wide barrier per step instead of a kernel boundary: 37% faster than launching. The barrier still has to synchronise 16 blocks on different SMs through global memory, so it remains the main cost of each step.
- **One block**: for a problem this small, the whole state fits in 32 KiB of shared memory and a block barrier is far cheaper than a grid barrier, so a single SM beats the whole GPU, 2.7× faster than launching. It uses 1 SM out of 40: the other 39 could be running other work at the same time.

The lesson isn't "always use one block": with a million points the single block, using one SM of 40, would be many times slower than the full grid. It's that for small, many-step problems, synchronisation cost dominates, and the right tool is the one with the cheapest synchronisation that still holds the data.

**Extensions.** (1) Increase N to 65 536 and 1 M (the single-block version must then use global memory) and find where each strategy wins. (2) Let each block of the cooperative kernel keep its slice and halos in shared memory between steps. (3) Do several steps per launch in the per-step version (temporal blocking, Module 16) and compare. (4) Verify that launching the cooperative kernel with more blocks than `blocks` makes `cudaLaunchCooperativeKernel` return an error rather than hang.
:::
