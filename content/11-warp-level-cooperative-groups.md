---
title: Warp-Level Programming and Cooperative Groups
part: Part II · The GPU Execution and Memory Model ★
focus: ★★★ Core
time: 10 h
summary: The 32 threads of a warp can exchange data directly through registers, without shared memory or barriers. Shuffle instructions (__shfl_sync, _up, _down, _xor) and the masks that make them safe; warp reductions and scans in five steps; votes (__ballot_sync, __any_sync, __all_sync) combined with bit tricks (__popc, __ffs); warp-aggregated atomics that cut contention 32-fold; the Cooperative Groups API (thread_block, tiled_partition, cg::reduce) for writing the same code at any granularity; and the warp-synchronous programming bugs that Volta's independent thread scheduling exposed. Project: a numerically stable softmax with one warp per row, the inner loop of attention in transformers.
---

Shared memory lets the threads of a block exchange data, at the cost of a store, a barrier and a load. Within a warp there's a faster path: **shuffle** instructions let each lane read a register of another lane directly, in a single instruction and with no shared memory. Reductions, scans, broadcasts and votes across 32 threads then take a handful of cycles. This is how the fastest library kernels (CUB, cuBLAS epilogues, FlashAttention) do their innermost communication.

## 11.1 Shuffles

```cuda norun
T __shfl_sync(unsigned mask, T var, int srcLane, int width = 32);   // read var from lane srcLane
T __shfl_up_sync(unsigned mask, T var, unsigned delta, int width = 32);   // from lane − delta
T __shfl_down_sync(unsigned mask, T var, unsigned delta, int width = 32); // from lane + delta
T __shfl_xor_sync(unsigned mask, T var, int laneMask, int width = 32);    // from lane ^ laneMask
```

- Every participating lane provides its own `var` and receives the value of **another** lane's `var`.
- `T` can be int, unsigned, long long, float, double, half and more (64-bit types take two shuffles internally).
- `mask` names the lanes that participate; all of them must execute the same shuffle. Use `0xffffffff` (the whole warp) whenever all 32 lanes are active, which is the normal case.
- When the source lane is out of range (`lane − delta < 0` for `_up`, `lane + delta ≥ width` for `_down`), the lane gets its own value back.
- `width` (a power of two ≤ 32) splits the warp into independent segments, e.g. 4 groups of 8.

```cuda
#include <cstdio>

__global__ void shuffle_demo(int *out) {
    int lane = threadIdx.x % 32;
    int v = lane * 10;
    out[0 * 32 + lane] = __shfl_sync(0xffffffff, v, 5);          // everyone gets lane 5's value
    out[1 * 32 + lane] = __shfl_up_sync(0xffffffff, v, 1);       // value from the lane below
    out[2 * 32 + lane] = __shfl_down_sync(0xffffffff, v, 4);     // value from 4 lanes above
    out[3 * 32 + lane] = __shfl_xor_sync(0xffffffff, v, 1);      // swap with the neighbour pair
}

int main() {
    int *out;
    cudaMallocManaged(&out, 4 * 32 * sizeof(int));
    shuffle_demo<<<1, 32>>>(out);
    cudaDeviceSynchronize();
    const char *names[4] = {"shfl(5)    ", "shfl_up(1) ", "shfl_down(4)", "shfl_xor(1)"};
    for (int r = 0; r < 4; r++) {
        printf("%s:", names[r]);
        for (int l = 0; l < 10; l++) printf(" %3d", out[r * 32 + l]);
        printf(" ...\n");
    }
    cudaFree(out);
}
```

:::quiz single
After `int y = __shfl_down_sync(0xffffffff, x, 4);`, what does lane 30 hold?
- [ ] Lane 34's `x`
- [x] Its own `x`, because lane 34 doesn't exist
- [ ] 0
- [ ] Undefined garbage
> Out-of-range sources return the calling lane's own value.
:::

:::quiz multi
Which statements about shuffles are true?
- [x] They move data between registers of lanes in the same warp
- [x] They need no shared memory and no `__syncthreads()`
- [x] Every lane in the mask must execute the shuffle
- [ ] They can read registers of threads in another warp
> Cross-warp communication needs shared memory.
:::

## 11.2 Warp reductions and scans

A **butterfly reduction** with `__shfl_xor_sync` sums 32 values in 5 steps, and leaves the total in **every** lane:

```cuda norun
__device__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset /= 2)
        v += __shfl_xor_sync(0xffffffff, v, offset);
    return v;                                   // all 32 lanes hold the sum
}
```

With `__shfl_down_sync` instead, only lane 0 is guaranteed to end with the full sum, which is enough when one lane writes the result.

A **block reduction** combines the two levels: each warp reduces with shuffles, lane 0 of each warp writes its partial to shared memory (at most 32 values), one barrier, and the first warp reduces those. That's one barrier instead of the eight a shared-memory tree needs for 256 threads.

An **inclusive scan** (prefix sum) uses `__shfl_up_sync`: at step d = 1, 2, 4, 8, 16, each lane adds the value d lanes below it, if there is one. After 5 steps lane i holds the sum of lanes 0…i (the Hillis–Steele algorithm, Module 13).

:::quiz single
How many shuffle steps does a full-warp butterfly reduction need?
- [ ] 1
- [x] 5
- [ ] 16
- [ ] 31
> log₂ 32 = 5 steps: offsets 16, 8, 4, 2, 1.
:::

:::quiz multi
Why is a warp-shuffle block reduction faster than a pure shared-memory tree?
- [x] Shuffles move data register to register, without shared-memory stores and loads
- [x] It needs one `__syncthreads()` instead of one per tree level
- [ ] Shuffles use the tensor cores
- [x] Fewer instructions are executed overall
> The tree's barriers and memory traffic are the main costs it removes.
:::

:::exercise Block sum with warp shuffles
Write `__device__ float warp_sum(float v)` using `__shfl_down_sync` (the result only needs to be correct in lane 0), and a kernel `block_sum(const float *x, int n, float *total)` that sums its grid-stride slice per thread, reduces within each warp, and adds each warp's result to `*total` with **one** `atomicAdd` per warp.
```cuda starter
__device__ float warp_sum(float v) {
    for (int offset = 1; offset < 32; offset *= 2)
        v += __shfl_down_sync(0xffffffff, v, 1);
    return v;
}

__global__ void block_sum(const float *x, int n, float *total) {
    float v = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) v += x[i];
    v = warp_sum(v);
    atomicAdd(total, v);
}
```
```cuda solution
__device__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset /= 2)
        v += __shfl_down_sync(0xffffffff, v, offset);
    return v;
}

__global__ void block_sum(const float *x, int n, float *total) {
    float v = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) v += x[i];
    v = warp_sum(v);
    if (threadIdx.x % 32 == 0) atomicAdd(total, v);
}
```
```cuda tests
int main() {
    const int n = 1 << 18;
    float *x, *t;
    cudaMallocManaged(&x, n * sizeof(float));
    cudaMallocManaged(&t, sizeof(float));
    for (int i = 0; i < n; i++) x[i] = (i % 8) * 0.25f;     // sums exactly in float
    *t = 0;
    block_sum<<<32, 256>>>(x, n, t);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_DBL(*t, 0.875 * n, 0);
    *t = 0;
    block_sum<<<7, 96>>>(x, 1000, t);
    CHECK_CUDA(cudaDeviceSynchronize());
    double want = 0;
    for (int i = 0; i < 1000; i++) want += x[i];
    CHECK_DBL(*t, want, 1e-3);
    cudaFree(x); cudaFree(t);
    return CM_DONE();
}
```
- **L1–L5** Offsets 16, 8, 4, 2, 1. After step 16, lane i holds `x[i] + x[i+16]` for i < 16; after step 8, lanes 0–7 hold sums of four, and so on, until lane 0 holds all 32. The starter always shuffled by 1, so it summed the wrong lanes repeatedly.
- **L7–L12** Per-thread partial sums from a grid-stride loop, a warp reduction, then **only lane 0** adds the warp's total. The starter let all 32 lanes add, counting each warp's partial sums many times over. The block size must be a multiple of 32 so that every warp is complete (the full mask).
:::

:::exercise An inclusive warp scan
Write `__device__ int warp_inclusive_scan(int v)`: lane i returns the sum of the values of lanes 0…i. Use `__shfl_up_sync` with offsets 1, 2, 4, 8, 16, adding the received value only if `lane >= offset`. The test kernel scans each warp of a block independently.
```cuda starter
__device__ int warp_inclusive_scan(int v) {
    int lane = threadIdx.x % 32;
    for (int d = 1; d < 32; d *= 2) {
        int y = __shfl_up_sync(0xffffffff, v, d);
        v += y;
    }
    return v;
}
```
```cuda solution
__device__ int warp_inclusive_scan(int v) {
    int lane = threadIdx.x % 32;
    for (int d = 1; d < 32; d *= 2) {
        int y = __shfl_up_sync(0xffffffff, v, d);
        if (lane >= d) v += y;
    }
    return v;
}
```
```cuda tests
__global__ void scan_k(const int *in, int *out) {
    out[threadIdx.x] = warp_inclusive_scan(in[threadIdx.x]);
}
int main() {
    int *in, *out;
    cudaMallocManaged(&in, 128 * sizeof(int));
    cudaMallocManaged(&out, 128 * sizeof(int));
    for (int i = 0; i < 128; i++) in[i] = (i * 7) % 5;
    scan_k<<<1, 128>>>(in, out);
    CHECK_CUDA(cudaDeviceSynchronize());
    int bad = 0;
    for (int w = 0; w < 4; w++) {
        int s = 0;
        for (int l = 0; l < 32; l++) { s += in[w * 32 + l]; bad += out[w * 32 + l] != s; }
    }
    CHECK_INT(bad, 0);
    CHECK_INT(out[0], in[0]);
    cudaFree(in); cudaFree(out);
    return CM_DONE();
}
```
- **L2** The lane index within the warp.
- **L3–L6** Hillis–Steele: at step d, every lane receives the partial sum from d lanes below. Lanes with `lane < d` have no such lane; the shuffle returns their own value, which they must **not** add, or they'd double themselves. That missing condition was the starter's bug: lane 0 ended up with 32 × its value.
- **L4** Every lane executes the shuffle, even those that will discard the result: all 32 lanes named in the mask must participate.
:::

## 11.3 Votes and warp-aggregated atomics

```cuda norun
unsigned __ballot_sync(unsigned mask, int pred);   // bit i set if lane i's pred is true
int __any_sync(unsigned mask, int pred);           // true if any lane's pred is true
int __all_sync(unsigned mask, int pred);           // true if every lane's pred is true
unsigned __activemask();                           // which lanes are executing right now
```

Combined with bit intrinsics:

| Intrinsic | Returns |
|---|---|
| `__popc(x)` | number of set bits |
| `__ffs(x)` | position of the lowest set bit, counting from 1 (0 if none) |
| `__clz(x)` | number of leading zero bits |
| `__brev(x)` | bits reversed |

**Warp-aggregated atomics.** When many lanes of a warp want to increment the same counter (e.g. stream compaction, §9.2), let the warp do it once:

1. `mask = __ballot_sync(0xffffffff, pred)`: which lanes want a slot.
2. The **leader** (lowest set lane, `__ffs(mask) − 1`) performs `base = atomicAdd(counter, __popc(mask))`.
3. `base = __shfl_sync(0xffffffff, base, leader)`: broadcast it.
4. Each participating lane's slot is `base + __popc(mask & ((1u << lane) − 1))`, the number of participating lanes below it.

This replaces up to 32 contended atomics with one, and the compiler even does it automatically in simple cases. It also keeps output in lane order within a warp.

:::quiz single
`__ballot_sync(0xffffffff, lane % 3 == 0)` returns a mask. What is `__popc` of it?
- [ ] 10
- [x] 11
- [ ] 32
- [ ] 3
> Lanes 0, 3, 6, …, 30: eleven of them.
:::

:::quiz multi
In a warp-aggregated atomic, how does each lane find its own slot?
- [x] The leader adds the warp's total count to the counter once
- [x] The leader's old value is broadcast with `__shfl_sync`
- [x] Each lane adds the number of participating lanes below it, `__popc(mask & ((1u << lane) - 1))`
- [ ] Each lane calls `atomicAdd` with 1
> That last option is exactly the contention the technique removes.
:::

:::exercise Warp-aggregated compaction
Rewrite the stream compaction of §9.2 with a warp-aggregated atomic: `keep_positive(const int *in, int n, int *out, int *count)` copies every element `> 0` into `out`, with **one** `atomicAdd` per warp. Launch blocks whose size is a multiple of 32; threads past `n` must still take part in the warp votes (with a false predicate).
```cuda starter
__global__ void keep_positive(const int *in, int n, int *out, int *count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    bool keep = in[i] > 0;
    unsigned mask = __ballot_sync(0xffffffff, keep);
    int lane = threadIdx.x % 32;
    int base = atomicAdd(count, __popc(mask));
    if (keep) out[base + __popc(mask & ((1u << lane) - 1))] = in[i];
}
```
```cuda solution
__global__ void keep_positive(const int *in, int n, int *out, int *count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool keep = i < n && in[i] > 0;
    unsigned mask = __ballot_sync(0xffffffff, keep);
    int lane = threadIdx.x % 32;
    int leader = __ffs(mask) - 1;
    int base = 0;
    if (mask != 0 && lane == leader) base = atomicAdd(count, __popc(mask));
    base = __shfl_sync(0xffffffff, base, leader < 0 ? 0 : leader);
    if (keep) out[base + __popc(mask & ((1u << lane) - 1))] = in[i];
}
```
```cuda tests
#include <algorithm>
#include <vector>
int main() {
    const int n = 10000;
    int *in, *out, *count;
    cudaMallocManaged(&in, n * sizeof(int));
    cudaMallocManaged(&out, n * sizeof(int));
    cudaMallocManaged(&count, sizeof(int));
    std::vector<int> want;
    for (int i = 0; i < n; i++) { in[i] = (i * 53) % 97 - 40; if (in[i] > 0) want.push_back(in[i]); }
    *count = 0;
    keep_positive<<<(n + 127) / 128, 128>>>(in, n, out, count);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_INT(*count, (int)want.size());
    std::vector<int> got(out, out + *count);
    std::sort(got.begin(), got.end());
    std::sort(want.begin(), want.end());
    CHECK(got == want);
    cudaFree(in); cudaFree(out); cudaFree(count);
    return CM_DONE();
}
```
- **L3** Out-of-range threads don't return; they vote "false". An early `return` before a full-mask `__ballot_sync` is undefined behaviour: the starter's last warp had missing lanes.
- **L4** One bit per lane that keeps an element.
- **L6** The leader is the lowest lane that keeps something (`__ffs` counts from 1, so subtract 1; −1 means nobody).
- **L7–L8** Only the leader touches the counter, reserving `__popc(mask)` slots at once. The starter had **every** lane add the whole warp's count, reserving 32 times too many slots.
- **L9** Broadcast the leader's base to the warp (if nobody kept anything, any source lane will do).
- **L10** A lane's offset is the number of keeping lanes below it, so the warp writes consecutive slots in lane order.
:::

## 11.4 Cooperative Groups

**Cooperative Groups** (`#include <cooperative_groups.h>`, namespace `cooperative_groups`) gives these operations a typed, composable interface:

```cuda
#include <cstdio>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

__global__ void group_sums(const int *x, int *out) {
    cg::thread_block block = cg::this_thread_block();
    cg::thread_block_tile<8> tile = cg::tiled_partition<8>(block);   // groups of 8 threads
    int v = x[block.thread_rank()];
    int s = cg::reduce(tile, v, cg::plus<int>());                     // sum within the tile
    if (tile.thread_rank() == 0) out[tile.meta_group_rank()] = s;     // one result per tile
    block.sync();                                                     // same as __syncthreads()
}

int main() {
    int *x, *out;
    cudaMallocManaged(&x, 64 * sizeof(int));
    cudaMallocManaged(&out, 8 * sizeof(int));
    for (int i = 0; i < 64; i++) x[i] = i;
    group_sums<<<1, 64>>>(x, out);
    cudaDeviceSynchronize();
    for (int t = 0; t < 8; t++) printf("tile %d: %d\n", t, out[t]);
    cudaFree(x); cudaFree(out);
}
```

- `thread_block` and `thread_block_tile<N>` (N a power of two ≤ 32) expose `thread_rank()`, `size()`, `sync()`, and for tiles `shfl`, `shfl_down`, `ballot`, `any`, `all`, `meta_group_rank()`.
- `cg::reduce(group, value, op)` and `cg::inclusive_scan` / `exclusive_scan` (in `cooperative_groups/reduce.h` and `scan.h`) implement the shuffle algorithms for you, optimally for the hardware.
- `cg::coalesced_threads()` groups whichever lanes are active in a divergent branch.
- `cg::this_grid().sync()` is a grid-wide barrier, but only in kernels launched cooperatively (Module 22).

Writing a reduction against a `thread_block_tile<N>` makes the same code work for 4-, 8-, 16- or 32-thread groups, which is handy when each output needs only a few threads.

:::quiz single
In `group_sums` above, what does tile 2 compute?
- [ ] 2
- [x] 16 + 17 + … + 23 = 156
- [ ] The sum of the whole block
- [ ] 8
> Tile 2 holds threads 16–23.
:::

:::quiz multi
What does Cooperative Groups provide?
- [x] Typed handles for blocks and fixed-size tiles of threads
- [x] Collective operations such as reduce and scan for any tile size
- [x] A grid-wide `sync()` for cooperative launches
- [ ] Automatic synchronisation between different kernels
> Kernels on a stream are already ordered.
:::

:::exercise Sums of groups of 4 with tiles
Write `group4_max(const float *x, float *out, int groups)`, which uses `cg::tiled_partition<4>` and `cg::reduce(…, cg::greater<float>())` so that each tile of 4 threads computes the **maximum** of 4 consecutive elements, and the tile's thread 0 writes it to `out[group]`. Each thread handles element `blockIdx.x * blockDim.x + threadIdx.x`; groups past the end must not write (but every thread of the block must still participate in the reduction).
```cuda starter
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

__global__ void group4_max(const float *x, float *out, int groups) {
    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<4>(block);
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = x[i];
    float m = cg::reduce(tile, v, cg::plus<float>());
    out[i / 4] = m;
}
```
```cuda solution
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

__global__ void group4_max(const float *x, float *out, int groups) {
    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<4>(block);
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int g = i / 4;
    float v = g < groups ? x[i] : -INFINITY;
    float m = cg::reduce(tile, v, cg::greater<float>());
    if (tile.thread_rank() == 0 && g < groups) out[g] = m;
}
```
```cuda tests
int main() {
    const int groups = 1001;
    float *x, *out;
    cudaMallocManaged(&x, 4 * groups * sizeof(float));
    cudaMallocManaged(&out, (groups + 1) * sizeof(float));
    for (int i = 0; i < 4 * groups; i++) x[i] = (float)((i * 37) % 23) - 11.0f;
    out[groups] = 12345;
    group4_max<<<(4 * groups + 127) / 128, 128>>>(x, out, groups);
    CHECK_CUDA(cudaDeviceSynchronize());
    int bad = 0;
    for (int g = 0; g < groups; g++) {
        float m = x[4 * g];
        for (int k = 1; k < 4; k++) m = fmaxf(m, x[4 * g + k]);
        bad += out[g] != m;
    }
    CHECK_INT(bad, 0);
    CHECK_DBL(out[groups], 12345, 0);           // nothing written past the last group
    cudaFree(x); cudaFree(out);
    return CM_DONE();
}
```
- **L1–L3** The headers and the conventional namespace alias.
- **L6–L7** The block, split into tiles of 4 consecutive threads.
- **L8–L10** Each thread's element and its group. Threads past the end contribute −∞, the identity for maximum, so they still take part in the collective without changing results. The starter read past the end of `x`.
- **L11** `cg::greater<float>()` makes `reduce` compute a maximum (`cg::less` a minimum, `cg::plus` a sum). The starter used `plus`.
- **L12** One write per tile, only for real groups. The starter let all 4 threads write and wrote past the end.
:::

## 11.5 Warp-synchronous pitfalls

Older CUDA code often assumed a warp executes in lockstep, and skipped synchronisation inside warps:

```cuda norun
// Legacy "warp-synchronous" reduction tail: UNSAFE on Volta and newer
if (tid < 32) {
    volatile float *s = sdata;
    s[tid] += s[tid + 16];  s[tid] += s[tid + 8];  ...      // no __syncwarp between steps
}
```

Since Volta, threads of a warp have independent program counters and may interleave differently, so this code can race. The rules now:

- Use the `_sync` variants of every warp intrinsic, with a mask naming exactly the lanes that execute it.
- Put `__syncwarp()` between dependent shared-memory steps inside a warp.
- Never call a full-mask (`0xffffffff`) intrinsic from inside a branch that some lanes skip; compute the predicate outside, or build the mask with `__ballot_sync` / `__activemask()` first.

compute-sanitizer's `racecheck` and `synccheck` tools (§4.3) catch most of these mistakes.

:::quiz single
Why can a legacy warp-synchronous reduction without `__syncwarp()` fail on modern GPUs?
- [ ] Warps became 64 threads wide
- [x] With independent thread scheduling, lanes of a warp may execute the steps out of lockstep
- [ ] `volatile` is no longer supported
- [ ] Shared memory is slower
> The fix is `__syncwarp()` between steps, or shuffles.
:::

:::quiz multi
Which code is unsafe?
- [x] `if (lane < 16) x = __shfl_sync(0xffffffff, x, 0);`
- [ ] `x = __shfl_sync(0xffffffff, x, 0);` executed by all 32 lanes
- [x] A warp-level shared-memory tree with no `__syncwarp()` between levels
- [ ] `unsigned m = __ballot_sync(0xffffffff, lane < 16);` executed by all lanes
> A full mask promises all 32 lanes will arrive.
:::

## Module project: softmax, one warp per row

**Goal.** Implement the row-wise **softmax** used in every transformer's attention layer: for each row `x`, `y_j = exp(x_j − m) / Σ_k exp(x_k − m)`, where `m = max_k x_k`. Subtracting the maximum makes it numerically stable: without it, `exp` of a score of 100 overflows a float.

Design: one **warp per row**. Each lane walks the row with stride 32 (coalesced), keeping a running maximum. A butterfly `__shfl_xor_sync` reduction gives every lane the row maximum. A second pass sums `exp(x − m)`, reduced the same way, and a third pass writes the normalised outputs. No shared memory and no `__syncthreads()`: every block holds 4 independent warps.

Test it on random scores, on rows with huge values (which break the naive formula), and on a row of length 1; then use it to compute attention weights for a tiny query–key example, checking that every row sums to 1.

:::answer Full solution with line-by-line explanation
```cuda
#include <cstdio>
#include <cmath>
#include <vector>
#include <algorithm>

__device__ float warp_max(float v) {
    for (int o = 16; o > 0; o /= 2) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}

__device__ float warp_sum(float v) {
    for (int o = 16; o > 0; o /= 2) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

__global__ void softmax_rows(const float *x, float *y, int rows, int cols) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (warp >= rows) return;
    const float *xr = x + (size_t)warp * cols;
    float *yr = y + (size_t)warp * cols;
    float m = -INFINITY;
    for (int j = lane; j < cols; j += 32) m = fmaxf(m, xr[j]);
    m = warp_max(m);
    float s = 0.0f;
    for (int j = lane; j < cols; j += 32) s += __expf(xr[j] - m);
    s = warp_sum(s);
    float inv = 1.0f / s;
    for (int j = lane; j < cols; j += 32) yr[j] = __expf(xr[j] - m) * inv;
}

void softmax(const float *dx, float *dy, int rows, int cols) {
    const int warps_per_block = 4;
    int blocks = (rows + warps_per_block - 1) / warps_per_block;
    softmax_rows<<<blocks, 32 * warps_per_block>>>(dx, dy, rows, cols);
}

double check(const std::vector<float> &x, const std::vector<float> &y, int rows, int cols) {
    double worst = 0;
    for (int r = 0; r < rows; r++) {
        double m = -INFINITY, s = 0;
        for (int j = 0; j < cols; j++) m = std::max(m, (double)x[r * cols + j]);
        for (int j = 0; j < cols; j++) s += std::exp(x[r * cols + j] - m);
        for (int j = 0; j < cols; j++)
            worst = std::max(worst, std::fabs(std::exp(x[r * cols + j] - m) / s - y[r * cols + j]));
    }
    return worst;
}

int main() {
    struct Case { const char *name; int rows, cols; float scale, shift; };
    Case cases[] = {{"random scores 512 x 1000", 512, 1000, 3.0f, 0.0f},
                    {"huge scores (+500)", 64, 333, 3.0f, 500.0f},
                    {"rows of length 1", 10, 1, 1.0f, 0.0f}};
    float *dx, *dy;
    cudaMalloc(&dx, 512 * 1000 * sizeof(float));
    cudaMalloc(&dy, 512 * 1000 * sizeof(float));
    unsigned st = 99;
    for (const Case &c : cases) {
        int n = c.rows * c.cols;
        std::vector<float> x(n), y(n);
        for (float &v : x) { st = st * 1664525u + 1013904223u; v = c.shift + c.scale * ((st >> 8) / 16777216.0f * 2 - 1); }
        cudaMemcpy(dx, x.data(), n * sizeof(float), cudaMemcpyHostToDevice);
        softmax(dx, dy, c.rows, c.cols);
        cudaMemcpy(y.data(), dy, n * sizeof(float), cudaMemcpyDeviceToHost);
        double row0 = 0;
        for (int j = 0; j < c.cols; j++) row0 += y[j];
        printf("%-26s max error %.1e   row 0 sums to %.6f\n", c.name, check(x, y, c.rows, c.cols), row0);
    }

    const int T = 4, D = 3;
    float q[T][D] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 0}};
    float k[T][D] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 1}};
    std::vector<float> scores(T * T), w(T * T);
    for (int i = 0; i < T; i++)
        for (int j = 0; j < T; j++) {
            float d = 0;
            for (int c = 0; c < D; c++) d += q[i][c] * k[j][c];
            scores[i * T + j] = 4.0f * d / std::sqrt((float)D);
        }
    cudaMemcpy(dx, scores.data(), T * T * sizeof(float), cudaMemcpyHostToDevice);
    softmax(dx, dy, T, T);
    cudaMemcpy(w.data(), dy, T * T * sizeof(float), cudaMemcpyDeviceToHost);
    printf("attention weights (query i attends to key j):\n");
    for (int i = 0; i < T; i++) {
        printf("  q%d:", i);
        for (int j = 0; j < T; j++) printf(" %.3f", w[i * T + j]);
        printf("\n");
    }
    cudaFree(dx); cudaFree(dy);
}
```
- **L1–L4** Headers.
- **L6–L9** A butterfly maximum: after 5 xor-shuffles, every lane holds the warp's maximum.
- **L11–L14** The same pattern for the sum.
- **L16–L30** The kernel.
- **L17–L19** Global warp index = row index; the lane within the warp. Whole warps leave together when there are more warps than rows, so the full-mask shuffles stay valid.
- **L20–L21** Pointers to this warp's row of input and output.
- **L22–L24** Pass 1: each lane scans `cols / 32` elements with stride 32 (consecutive lanes read consecutive addresses), then the warp combines the 32 partial maxima.
- **L25–L27** Pass 2: the sum of `exp(x − m)`. Every term is at most 1, so nothing overflows even for huge scores. `__expf` is the fast hardware exponential (§23), accurate to a couple of ULPs, plenty for softmax.
- **L28–L29** Pass 3: one division per lane instead of one per element, then write the normalised row.
- **L32–L36** The host wrapper: 4 warps (128 threads) per block, one block per 4 rows.
- **L38–L48** A double-precision CPU reference that returns the largest absolute error.
- **L51–L54** Three test cases: a realistic batch, scores around +500 (where `exp(500)` overflows to infinity and a naive softmax would produce NaN), and rows of a single element (where every lane but lane 0 has no data, and the answer must be exactly 1).
- **L58–L69** For each case: random scores from a small linear congruential generator, run, copy back, compare, and print the sum of row 0 as a sanity check.
- **L71–L80** A tiny attention example: 4 queries and 4 keys in 3 dimensions, with scores `4·q·k/√D` (the factor 4 sharpens the distribution for display).
- **L81–L89** Softmax over each query's scores gives its attention weights, printed as a matrix.

On the Tesla T4 behind the browser runner, a run printed:

```text
random scores 512 x 1000   max error 1.4e-09   row 0 sums to 1.000000
huge scores (+500)         max error 2.9e-09   row 0 sums to 1.000000
rows of length 1           max error 0.0e+00   row 0 sums to 1.000000
attention weights (query i attends to key j):
  q0: 0.455 0.045 0.045 0.455
  q1: 0.045 0.455 0.045 0.455
  q2: 0.045 0.045 0.455 0.455
  q3: 0.082 0.082 0.008 0.827
```

Every row sums to 1, and the errors are about 10⁻⁹ even for scores near 500, where a naive `exp(x) / Σ exp(x)` would produce NaN. In the attention matrix, queries 0–2 match their own key and key 3 = (1, 1, 1) equally well (both dot products are 1), so they split their attention between the two. Query 3 = (1, 1, 0) has a dot product of 2 with key 3 and only 1 with keys 0 and 1, and the softmax turns that difference into 83% of the weight. Real attention kernels (FlashAttention) fuse this softmax with the two matrix multiplications around it, using exactly these warp reductions on tiles held in registers.
:::
