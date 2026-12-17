---
title: "Parallel Reduction: From Naive to Near Peak"
part: Part III · Parallel Algorithms and Patterns ★
focus: ★★★ Core
time: 12 h
summary: Combining n values into one with an associative operator, the first pattern every GPU programmer must master. Work and span; why a tree beats a loop; the classic ladder of optimisations, from an interleaved tree with divergence and bank conflicts, through sequential addressing, adding during the load and warp-shuffle tails, to grid-stride loops and vectorised loads; one-pass versus two-pass designs and determinism; generalised reductions such as argmax, mean and variance with Welford's merge; floating-point accuracy, pairwise and Kahan summation; and the CUB library primitives. Project: a reduction ladder of six kernels benchmarked on the T4, climbing to near the memory bandwidth limit.
---

**Reduction** combines n values into one with an associative operator: a sum, a maximum, a logical AND, a count. It appears everywhere: norms and dot products in linear algebra, loss functions in machine learning, energies in simulations, histograms and statistics in data processing. It is also the clearest illustration of how to turn a sequential algorithm into a parallel one, and of the optimisation process that takes a correct kernel to one running at the hardware's limit.

## 12.1 Work, span and the tree

A sequential sum does n − 1 additions in n − 1 dependent steps. A parallel reduction pairs up values and adds them in a **tree**:

- **Work**: still n − 1 additions in total. The algorithm is **work-efficient**: it does no more work than the sequential one.
- **Span** (depth): log₂ n steps, since each level halves the number of values. For a million values, 20 steps instead of a million.

This only works for **associative** operators: `(a + b) + c = a + (b + c)`. Floating-point addition is *not* exactly associative, which is why parallel sums differ slightly from sequential ones (§12.5).

On a GPU the tree has three levels. Each **thread** first combines many elements sequentially (grid-stride loop): cheap and register-only. Each **block** combines its threads' values through shared memory or warp shuffles. The **blocks'** results are combined by a second kernel, a last-block step (§9.4), or atomics.

:::widget reducetree
:::

:::quiz single
What is the span (number of parallel steps) of a tree reduction of n = 1 048 576 values?
- [ ] 1 048 575
- [ ] 1024
- [x] 20
- [ ] 1
> log₂ 2²⁰ = 20.
:::

:::quiz multi
Which operators can be reduced with a parallel tree?
- [x] Integer addition
- [x] Maximum
- [x] Bitwise OR
- [ ] Subtraction
> Subtraction isn't associative: (a − b) − c ≠ a − (b − c).
:::

## 12.2 The optimisation ladder

Mark Harris's classic NVIDIA presentation optimised a sum reduction step by step. The steps remain the best way to learn how GPU performance works:

| Version | Idea | What it fixes |
|---|---|---|
| 1 | interleaved tree: `if (t % (2s) == 0) s[t] += s[t + s]` | — (baseline) |
| 2 | interleaved, but index by `2·s·t` | divergence: active threads are packed into the first warps |
| 3 | **sequential addressing**: `if (t < s) s[t] += s[t + s]` | bank conflicts of version 2's strided indices |
| 4 | **add during the load**: each thread sums 2 elements before the tree | half the threads were idle at the first level |
| 5 | **warp-shuffle tail**: below 32 values, finish with `__shfl_down_sync` | barriers and idle threads in the last 5 levels |
| 6 | **grid-stride loop**, many elements per thread, `float4` loads, fixed grid | launch overhead and low memory-level parallelism |

Each version keeps the same result and trims a specific inefficiency; the module project measures them all on the T4. The final structure is the template for most block-level reductions:

```cuda
#include <cstdio>

__inline__ __device__ float warp_reduce(float v) {
    for (int o = 16; o > 0; o /= 2) v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}

__inline__ __device__ float block_reduce(float v) {
    __shared__ float warp_sums[32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    v = warp_reduce(v);                                  // 1. reduce within each warp
    if (lane == 0) warp_sums[warp] = v;                  // 2. one value per warp
    __syncthreads();
    int nwarps = (blockDim.x + 31) / 32;
    v = (threadIdx.x < nwarps) ? warp_sums[lane] : 0.0f;
    if (warp == 0) v = warp_reduce(v);                   // 3. first warp reduces the warp sums
    return v;                                            // valid in thread 0
}

__global__ void sum(const float *x, int n, float *partial) {
    float v = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) v += x[i];
    v = block_reduce(v);
    if (threadIdx.x == 0) partial[blockIdx.x] = v;
}

int main() {
    const int n = 1000000, blocks = 120, threads = 256;
    float *x, *partial, *total;
    cudaMallocManaged(&x, n * sizeof(float));
    cudaMallocManaged(&partial, blocks * sizeof(float));
    cudaMallocManaged(&total, sizeof(float));
    for (int i = 0; i < n; i++) x[i] = 1.0f;
    sum<<<blocks, threads>>>(x, n, partial);      // pass 1: one partial per block
    sum<<<1, threads>>>(partial, blocks, total);  // pass 2: reduce the partials
    cudaDeviceSynchronize();
    printf("sum = %.0f\n", *total);
    cudaFree(x); cudaFree(partial); cudaFree(total);
}
```

:::quiz single
In an interleaved reduction with `if (t % (2*s) == 0)`, why is the first level inefficient?
- [ ] It has bank conflicts only
- [x] Half the threads of every warp are idle (divergent) while the other half add
- [ ] It skips elements
- [ ] It needs more shared memory
> Sequential addressing packs the active threads into whole warps.
:::

:::quiz multi
Which changes make a block reduction faster?
- [x] Sequential addressing (`t < s`) instead of interleaved
- [x] Each thread summing many elements in a grid-stride loop before the tree
- [x] Finishing the last 5 levels with warp shuffles
- [ ] Adding a `__syncthreads()` after every shuffle
> Shuffles within a warp need no block barrier.
:::

:::exercise Fix the interleaved tree
The block reduction below uses interleaved addressing, and its barrier sits **after** the loop instead of inside it. Rewrite the loop to use **sequential addressing**, `for (s = blockDim.x / 2; s > 0; s /= 2) if (t < s) …`, with a barrier after every level.
```cuda starter
__global__ void reduce_block(const int *in, int *out) {
    extern __shared__ int sdata[];
    unsigned t = threadIdx.x;
    sdata[t] = in[blockIdx.x * blockDim.x + t];
    __syncthreads();
    for (unsigned s = 1; s < blockDim.x; s *= 2)
        if (t % (2 * s) == 0) sdata[t] += sdata[t + s];
    __syncthreads();
    if (t == 0) out[blockIdx.x] = sdata[0];
}
```
```cuda solution
__global__ void reduce_block(const int *in, int *out) {
    extern __shared__ int sdata[];
    unsigned t = threadIdx.x;
    sdata[t] = in[blockIdx.x * blockDim.x + t];
    __syncthreads();
    for (unsigned s = blockDim.x / 2; s > 0; s /= 2) {
        if (t < s) sdata[t] += sdata[t + s];
        __syncthreads();
    }
    if (t == 0) out[blockIdx.x] = sdata[0];
}
```
```cuda tests
int main() {
    const int B = 256, blocks = 10;
    int *in, *out;
    cudaMallocManaged(&in, B * blocks * sizeof(int));
    cudaMallocManaged(&out, blocks * sizeof(int));
    for (int i = 0; i < B * blocks; i++) in[i] = i % 17;
    reduce_block<<<blocks, B, B * sizeof(int)>>>(in, out);
    CHECK_CUDA(cudaDeviceSynchronize());
    int bad = 0;
    for (int b = 0; b < blocks; b++) {
        int want = 0;
        for (int i = 0; i < B; i++) want += in[b * B + i];
        bad += out[b] != want;
    }
    CHECK_INT(bad, 0);
    cudaFree(in); cudaFree(out);
    return CM_DONE();
}
```
- **L4–L5** Stage one element per thread.
- **L6–L9** At each level, the first `s` threads add the element `s` places above them, so the active threads are always the lowest-numbered ones: whole warps stay busy or retire together (no divergence until fewer than 32 remain), and `sdata[t]`, `sdata[t+s]` are consecutive across a warp (no bank conflicts). The `__syncthreads()` must be **inside** the loop: each level reads values that other threads wrote at the previous level. The starter synchronised only once, after the whole tree, so a thread could read its partner's slot before the partner had added into it.
- **L10** The block's total ends up in `sdata[0]`.
:::

## 12.3 One pass or two, and determinism

Combining the per-block results:

- **Two passes** (two launches): simple and deterministic; the second launch is tiny. The standard approach.
- **Atomics**: each block does `atomicAdd(total, block_sum)`. One launch, but floating-point results vary from run to run with block completion order.
- **Last block** (§9.4): one launch and deterministic.

**Determinism** matters more than it seems: debugging, regression tests and reproducible science need bit-identical results across runs. A fixed tree over a fixed decomposition (same grid, same block size) always performs the same additions in the same order. Changing the grid size, or the GPU, changes the order and so the last bits of the result. Atomics on floats are never deterministic.

:::quiz single
Why might `atomicAdd(total, block_sum)` on floats give slightly different results each run?
- [ ] Atomics are imprecise
- [x] Blocks finish in different orders, so the floating-point additions happen in different orders
- [ ] The GPU's clock changes
- [ ] Shared memory isn't initialised
> Floating-point addition isn't associative; a different order rounds differently.
:::

:::quiz multi
Which reduction designs are deterministic for floats (same input, same launch configuration)?
- [x] Two passes with fixed trees
- [x] A last-block finish that sums the partials in block order
- [ ] Per-block results combined with `atomicAdd`
- [ ] Per-thread `atomicAdd` into one global variable
> Anything that depends on the order in which threads or blocks happen to run is not.
:::

:::exercise A complete multi-pass reduction
Write the host function `long long reduce_sum(const int *d_in, int n)` that sums `n` device integers into a `long long`, using the given kernel `partial_sums`, which reduces each 256-element chunk to one value. Keep launching it on the partial results until a single value remains, then copy that value back. Free any buffers you allocate.
```cuda starter
__global__ void partial_sums(const long long *in, int n, long long *out) {
    __shared__ long long s[256];
    int i = blockIdx.x * 256 + threadIdx.x;
    s[threadIdx.x] = i < n ? in[i] : 0;
    __syncthreads();
    for (int k = 128; k > 0; k /= 2) {
        if (threadIdx.x < k) s[threadIdx.x] += s[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = s[0];
}

__global__ void widen(const int *in, long long *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i];
}

long long reduce_sum(const int *d_in, int n) {
    long long *a;
    cudaMalloc(&a, n * sizeof(long long));
    widen<<<(n + 255) / 256, 256>>>(d_in, a, n);
    long long *b;
    cudaMalloc(&b, ((n + 255) / 256) * sizeof(long long));
    partial_sums<<<(n + 255) / 256, 256>>>(a, n, b);
    long long r;
    cudaMemcpy(&r, b, sizeof r, cudaMemcpyDeviceToHost);
    return r;
}
```
```cuda solution
#include <utility>

__global__ void partial_sums(const long long *in, int n, long long *out) {
    __shared__ long long s[256];
    int i = blockIdx.x * 256 + threadIdx.x;
    s[threadIdx.x] = i < n ? in[i] : 0;
    __syncthreads();
    for (int k = 128; k > 0; k /= 2) {
        if (threadIdx.x < k) s[threadIdx.x] += s[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = s[0];
}

__global__ void widen(const int *in, long long *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i];
}

long long reduce_sum(const int *d_in, int n) {
    if (n <= 0) return 0;
    long long *a, *b;
    cudaMalloc(&a, n * sizeof(long long));
    cudaMalloc(&b, ((n + 255) / 256) * sizeof(long long));
    widen<<<(n + 255) / 256, 256>>>(d_in, a, n);
    while (n > 1) {
        int blocks = (n + 255) / 256;
        partial_sums<<<blocks, 256>>>(a, n, b);
        std::swap(a, b);
        n = blocks;
    }
    long long r;
    cudaMemcpy(&r, a, sizeof r, cudaMemcpyDeviceToHost);
    cudaFree(a); cudaFree(b);
    return r;
}
```
```cuda tests
int main() {
    for (int n : {1, 255, 256, 257, 70000, 3000000}) {
        int *d;
        cudaMallocManaged(&d, n * sizeof(int));
        long long want = 0;
        for (int i = 0; i < n; i++) { d[i] = (i % 1000) * 1000; want += d[i]; }
        CHECK_INT(reduce_sum(d, n), want);
        cudaFree(d);
    }
    CHECK_INT(reduce_sum(nullptr, 0), 0LL);
    return CM_DONE();
}
```
- **L1** For `std::swap`.
- **L3–L18** The given kernels: a 256-way shared-memory tree on 64-bit values (so that sums of 3 million values can't overflow), and a widening copy.
- **L21** An empty input sums to zero.
- **L22–L25** Two ping-pong buffers. The second needs only ⌈n/256⌉ entries, since every pass shrinks the data at least 256-fold.
- **L26–L31** Keep reducing: each pass turns n values into ⌈n/256⌉, so 3 million values need three passes (3 000 000 → 11 719 → 46 → 1). After each pass the output becomes the next input. The starter did only one pass, which is enough only for n ≤ 256, and leaked both buffers.
- **L32–L35** The final value is in `a` (after the last swap), so copy it back, which also waits for the kernels, and free both buffers.
:::

## 12.4 Generalised reductions

Anything with an associative **combine** operation and an **identity** can be reduced with the same code:

| Reduction | State per thread | Combine | Identity |
|---|---|---|---|
| sum | `s` | `a + b` | 0 |
| max | `m` | `max(a, b)` | −∞ |
| argmax | `(value, index)` | larger value; on a tie, smaller index | (−∞, n) |
| count matching | `c` | `a + b` | 0 |
| mean and variance | `(n, mean, M2)` | Welford/Chan merge | (0, 0, 0) |
| min and max together | `(lo, hi)` | component-wise | (+∞, −∞) |

The variance case shows why the *combine* matters: summing x and x² and computing `E[x²] − E[x]²` loses all precision when the mean is large compared with the spread (catastrophic cancellation). **Welford's algorithm** keeps the count, the mean and M2 (the sum of squared deviations from the mean), and Chan's formula merges two such triples exactly:

n = nₐ + n_b,  δ = mean_b − meanₐ,  mean = meanₐ + δ·n_b/n,  M2 = M2ₐ + M2_b + δ²·nₐ·n_b/n

:::quiz single
Why does `variance = E[x²] − E[x]²` fail for values like 10⁸ + small noise in single precision?
- [ ] Overflow
- [x] Both terms are about 10¹⁶ and nearly equal, so their difference loses all significant digits
- [ ] Division by zero
- [ ] It doesn't fail
> Welford's method works with deviations from the running mean, which stay small.
:::

:::quiz multi
What must a reduction operator provide to be used in a parallel tree?
- [x] Associativity
- [x] An identity element for padding and empty inputs
- [ ] Commutativity in all cases
- [ ] Invertibility
> Commutativity is convenient (it allows any pairing order), but order-preserving trees work with associativity alone.
:::

:::exercise Argmax with ties
Write `__device__ ValIdx better(ValIdx a, ValIdx b)`, returning the pair with the larger value and, on a tie, the **smaller** index. Then the kernel `argmax_k(const float *x, int n, unsigned long long *best)` that finds the global argmax. Each thread scans a grid-stride slice, the warp reduces with shuffles, and lane 0 combines into `*best` with `atomicMax` on a packed 64-bit key.

Packing: for non-negative floats, `(unsigned long long)__float_as_uint(v) << 32 | (0xFFFFFFFF − index)` makes larger values, then smaller indices, compare larger as integers. The test only uses non-negative values.
```cuda starter
struct ValIdx { float v; int i; };

__device__ ValIdx better(ValIdx a, ValIdx b) {
    return a.v >= b.v ? a : b;
}

__global__ void argmax_k(const float *x, int n, unsigned long long *best) {
    ValIdx me = {-1.0f, n};
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        me = better(me, ValIdx{x[i], i});
    unsigned long long key = ((unsigned long long)__float_as_uint(me.v) << 32) | (unsigned)me.i;
    atomicMax(best, key);
}
```
```cuda solution
struct ValIdx { float v; int i; };

__device__ ValIdx better(ValIdx a, ValIdx b) {
    if (a.v != b.v) return a.v > b.v ? a : b;
    return a.i < b.i ? a : b;
}

__global__ void argmax_k(const float *x, int n, unsigned long long *best) {
    ValIdx me = {-1.0f, n};
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        me = better(me, ValIdx{x[i], i});
    for (int o = 16; o > 0; o /= 2) {
        ValIdx other = {__shfl_down_sync(0xffffffff, me.v, o), __shfl_down_sync(0xffffffff, me.i, o)};
        me = better(me, other);
    }
    if (threadIdx.x % 32 == 0 && me.i < n) {
        unsigned long long key = ((unsigned long long)__float_as_uint(me.v) << 32) | (0xFFFFFFFFu - (unsigned)me.i);
        atomicMax(best, key);
    }
}
```
```cuda tests
int main() {
    const int n = 50000;
    float *x;
    unsigned long long *best;
    cudaMallocManaged(&x, n * sizeof(float));
    cudaMallocManaged(&best, sizeof(unsigned long long));
    for (int i = 0; i < n; i++) x[i] = (float)((i * 7919) % 1000);
    x[31337] = 5000.0f; x[40000] = 5000.0f; x[123] = 4999.0f;      // a tie for the maximum
    *best = 0;
    argmax_k<<<16, 128>>>(x, n, best);
    CHECK_CUDA(cudaDeviceSynchronize());
    int idx = (int)(0xFFFFFFFFu - (unsigned)(*best & 0xFFFFFFFFu));
    unsigned bits = (unsigned)(*best >> 32);
    float val;
    memcpy(&val, &bits, 4);
    CHECK_INT(idx, 31337);
    CHECK_DBL(val, 5000.0, 0);
    cudaFree(x); cudaFree(best);
    return CM_DONE();
}
```
- **L1** The reduction state: a value and where it was found.
- **L3–L6** A total order: compare values, break ties by index. With ties resolved deterministically, the answer doesn't depend on which thread happens to look first. The starter's `>=` preferred `a` on ties regardless of index, so the result depended on the order of combination.
- **L9–L11** Grid-stride scan; the identity `(−1, n)` loses to any real element (values are ≥ 0).
- **L12–L15** A warp reduction of the pair: shuffle both fields, combine with `better`. The starter skipped it and made every thread do a global atomic.
- **L16–L19** Lane 0 publishes the warp's best, as a packed 64-bit key whose integer order matches `better`'s order: the float's bits in the high half (non-negative floats order like unsigned integers) and the complemented index in the low half (smaller index → larger key). A single `atomicMax` then combines across warps and blocks. The starter packed the index itself, so among equal values the **largest** index won, and it issued one global atomic per thread instead of one per warp.
:::

:::exercise Welford's merge
Write `__host__ __device__ Stats merge(Stats a, Stats b)` with Chan's formulas, where `Stats` holds the count `n`, the `mean` and `m2` (sum of squared deviations). Then `variance(Stats s)` = `m2 / n` (population variance). Both must handle empty inputs (n = 0). The tests merge chunks of data whose mean is 10⁸ and compare with a careful CPU computation.
```cuda starter
struct Stats { double n, mean, m2; };

__host__ __device__ Stats merge(Stats a, Stats b) {
    Stats r;
    r.n = a.n + b.n;
    r.mean = (a.mean + b.mean) / 2;
    r.m2 = a.m2 + b.m2;
    return r;
}

__host__ __device__ double variance(Stats s) { return s.m2 / s.n; }
```
```cuda solution
struct Stats { double n, mean, m2; };

__host__ __device__ Stats merge(Stats a, Stats b) {
    if (a.n == 0) return b;
    if (b.n == 0) return a;
    Stats r;
    r.n = a.n + b.n;
    double delta = b.mean - a.mean;
    r.mean = a.mean + delta * b.n / r.n;
    r.m2 = a.m2 + b.m2 + delta * delta * a.n * b.n / r.n;
    return r;
}

__host__ __device__ double variance(Stats s) { return s.n > 0 ? s.m2 / s.n : 0.0; }
```
```cuda tests
#include <vector>
#include <cmath>
Stats of(const double *x, int n) {
    Stats s = {0, 0, 0};
    for (int i = 0; i < n; i++) {                  // Welford's single-value update
        s.n += 1;
        double d = x[i] - s.mean;
        s.mean += d / s.n;
        s.m2 += d * (x[i] - s.mean);
    }
    return s;
}
int main() {
    std::vector<double> x(10000);
    for (int i = 0; i < 10000; i++) x[i] = 1e8 + std::sin(i * 0.37) * 3.0;
    double mean = 0, var = 0;
    for (double v : x) mean += v;
    mean /= x.size();
    for (double v : x) var += (v - mean) * (v - mean);
    var /= x.size();
    Stats total = {0, 0, 0};
    for (int c = 0; c < 10000; c += 1000) total = merge(total, of(x.data() + c, 1000));
    CHECK_DBL(total.n, 10000, 0);
    CHECK_DBL(total.mean, mean, 1e-6);
    CHECK_DBL(variance(total), var, 1e-6);
    Stats uneven = merge(of(x.data(), 3), of(x.data() + 3, 9997));
    CHECK_DBL(variance(uneven), var, 1e-6);
    Stats e = {0, 0, 0};
    CHECK_DBL(variance(e), 0, 0);
    return CM_DONE();
}
```
- **L4–L5** An empty side contributes nothing; returning early also avoids dividing by zero.
- **L8–L10** Chan's parallel formulas. The new mean moves from `a.mean` towards `b.mean` in proportion to b's share of the data. M2 adds both sides' internal spreads, plus a term for how far apart their means are. The starter averaged the two means equally (wrong for unequal counts) and dropped the between-group term, so its variance came out too small.
- **L14** The population variance, defined as 0 for no data.
- Because `merge` is associative and works on any split, the same function serves a per-thread Welford update, a warp shuffle tree and a block-level combine.
:::

## 12.5 Floating-point accuracy

Rounding error in a sum grows with the number of additions that each value participates in:

- **Sequential sum**: the error grows roughly in proportion to n. Late, small values are added to a huge running total and lose their low bits.
- **Pairwise (tree) sum**: the error grows only with log n, since every value goes through log₂ n additions with similarly sized partners. A GPU reduction is a pairwise sum, so it is usually *more* accurate than a naive CPU loop (§4.4).
- **Kahan (compensated) summation** keeps a running correction term that captures the low-order bits lost in each addition, making a sequential sum almost as accurate as double precision. It costs four operations per element, often free in a memory-bound kernel.

```cuda norun
float sum = 0.0f, c = 0.0f;              // c: the running compensation
for (...) {
    float y = x[i] - c;                   // apply the correction
    float t = sum + y;                    // big + small: low bits of y are lost...
    c = (t - sum) - y;                    // ...recover them algebraically
    sum = t;
}
```

Fast-math flags (`--use_fast_math`, §23) allow the compiler to "simplify" `(t − sum) − y` to zero, silently breaking Kahan summation; compile such code without them.

:::quiz single
Why is a GPU tree reduction typically more accurate than a sequential float loop over the same data?
- [ ] GPUs use extra-precision registers
- [x] Each value takes part in only about log₂ n additions with similarly sized partial sums
- [ ] It uses double precision internally
- [ ] Atomic operations round better
> The sequential loop adds tiny values to an ever-growing total, losing their low bits.
:::

:::quiz multi
What is true of Kahan summation?
- [x] It tracks the rounding error of each addition and feeds it back
- [x] It can be broken by fast-math compiler optimisations
- [x] It costs a few extra floating-point operations per element
- [ ] It makes the result independent of the order of summation
> It greatly reduces the error, but different orders still round differently.
:::

:::exercise Compensated per-thread sums
Write `__global__ void kahan_sum(const float *x, int n, float *partial)`, in which **one thread per block** (launch with 1 thread per block) sums a contiguous chunk of `chunk = ceil(n / gridDim.x)` elements using **Kahan summation**, writing its result to `partial[blockIdx.x]`. The test sums one million values of 0.1, in float, where a naive loop drifts by over 1%.
```cuda starter
__global__ void kahan_sum(const float *x, int n, float *partial) {
    int chunk = (n + gridDim.x - 1) / gridDim.x;
    int start = blockIdx.x * chunk, end = min(start + chunk, n);
    float s = 0.0f;
    for (int i = start; i < end; i++) s += x[i];
    partial[blockIdx.x] = s;
}
```
```cuda solution
__global__ void kahan_sum(const float *x, int n, float *partial) {
    int chunk = (n + gridDim.x - 1) / gridDim.x;
    int start = blockIdx.x * chunk, end = min(start + chunk, n);
    float s = 0.0f, c = 0.0f;
    for (int i = start; i < end; i++) {
        float y = x[i] - c;
        float t = s + y;
        c = (t - s) - y;
        s = t;
    }
    partial[blockIdx.x] = s;
}
```
```cuda tests
int main() {
    const int n = 1000000, blocks = 4;
    float *x, *p;
    cudaMallocManaged(&x, n * sizeof(float));
    cudaMallocManaged(&p, blocks * sizeof(float));
    for (int i = 0; i < n; i++) x[i] = 0.1f;
    kahan_sum<<<blocks, 1>>>(x, n, p);
    CHECK_CUDA(cudaDeviceSynchronize());
    double total = 0;
    for (int b = 0; b < blocks; b++) total += p[b];
    double exact = n * (double)0.1f;
    CHECK_DBL(total, exact, 1.0);              // within 1 part in 10^5
    CHECK_DBL(p[0], exact / blocks, 0.5);
    cudaFree(x); cudaFree(p);
    return CM_DONE();
}
```
- **L2–L3** Each block's thread owns a contiguous chunk of about n / gridDim.x elements.
- **L4** The sum and its compensation.
- **L6–L9** `y` is the next value minus the error left over from the previous step. `t = s + y` loses `y`'s low bits; `(t − s) − y` recovers exactly what was lost (with the opposite sign), to subtract next time. The naive loop in the starter accumulates 250 000 values of 0.1 per thread: once the total reaches the tens of thousands, each addition of 0.1 rounds noticeably, and the result is off by more than 1%.
- **L11** Write the chunk's sum; the four partials are combined on the host.
:::

## 12.6 Use the library: CUB

For production code, NVIDIA's **CUB** library (shipped with the toolkit) provides tuned reductions at every level:

```cuda norun
#include <cub/cub.cuh>
// block level, inside a kernel with 256 threads:
using BlockReduce = cub::BlockReduce<float, 256>;
__shared__ typename BlockReduce::TempStorage tmp;
float block_total = BlockReduce(tmp).Sum(thread_value);          // valid in thread 0

// device level, from the host: two calls, the first asks how much scratch memory is needed
void *scratch = nullptr; size_t bytes = 0;
cub::DeviceReduce::Sum(scratch, bytes, d_in, d_out, n);
cudaMalloc(&scratch, bytes);
cub::DeviceReduce::Sum(scratch, bytes, d_in, d_out, n);
```

`cub::WarpReduce`, `cub::DeviceReduce::Max`, `ArgMax` and `Reduce` with custom operators cover the rest. Thrust's `thrust::reduce` calls CUB underneath. Module 21 covers the libraries in depth; writing reductions yourself, as in this module, is how you learn what they do and when a custom fused kernel can beat them.

:::quiz single
Why does `cub::DeviceReduce::Sum` get called twice?
- [ ] For double-checking the result
- [x] The first call (with a null scratch pointer) only reports how much temporary storage it needs
- [ ] Once per pass
- [ ] Once for each of two streams
> This "query then run" idiom is used throughout CUB.
:::

:::quiz multi
When might a hand-written reduction beat a library call?
- [x] When it can be fused with the computation that produces the values, saving a pass through memory
- [x] When several statistics can be computed in the same pass
- [ ] Never: libraries are always faster
- [ ] When the input is tiny and fits in one block anyway
> Fusion avoids writing and re-reading intermediate arrays.
:::

## Module project: the reduction ladder

**Goal.** Implement six sum reductions of 2²⁴ floats (64 MB), from the naive interleaved tree to a grid-stride, vectorised, shuffle-based kernel, and measure each on the T4 with events. Report the time, the effective bandwidth (bytes read ÷ time) and the speedup over version 1, and check each result against a double-precision CPU sum. Each version is launched as a two-pass reduction, timing the whole operation including the copy of the 4-byte result. The program needs a real GPU: press ▶ Run.

:::answer Full solution with line-by-line explanation
```cuda gpu
#include <cstdio>
#include <cmath>
#include <vector>
#include <algorithm>

constexpr int B = 256;

__global__ void v1_interleaved(const float *in, float *out, int n) {
    __shared__ float s[B];
    unsigned t = threadIdx.x, i = blockIdx.x * B + t;
    s[t] = i < n ? in[i] : 0.0f;
    __syncthreads();
    for (unsigned k = 1; k < B; k *= 2) {
        if (t % (2 * k) == 0) s[t] += s[t + k];
        __syncthreads();
    }
    if (t == 0) out[blockIdx.x] = s[0];
}

__global__ void v2_strided_index(const float *in, float *out, int n) {
    __shared__ float s[B];
    unsigned t = threadIdx.x, i = blockIdx.x * B + t;
    s[t] = i < n ? in[i] : 0.0f;
    __syncthreads();
    for (unsigned k = 1; k < B; k *= 2) {
        unsigned idx = 2 * k * t;
        if (idx < B) s[idx] += s[idx + k];
        __syncthreads();
    }
    if (t == 0) out[blockIdx.x] = s[0];
}

__global__ void v3_sequential(const float *in, float *out, int n) {
    __shared__ float s[B];
    unsigned t = threadIdx.x, i = blockIdx.x * B + t;
    s[t] = i < n ? in[i] : 0.0f;
    __syncthreads();
    for (unsigned k = B / 2; k > 0; k /= 2) {
        if (t < k) s[t] += s[t + k];
        __syncthreads();
    }
    if (t == 0) out[blockIdx.x] = s[0];
}

__global__ void v4_add_on_load(const float *in, float *out, int n) {
    __shared__ float s[B];
    unsigned t = threadIdx.x, i = blockIdx.x * 2 * B + t;
    float v = i < n ? in[i] : 0.0f;
    if (i + B < n) v += in[i + B];
    s[t] = v;
    __syncthreads();
    for (unsigned k = B / 2; k > 0; k /= 2) {
        if (t < k) s[t] += s[t + k];
        __syncthreads();
    }
    if (t == 0) out[blockIdx.x] = s[0];
}

__device__ float warp_sum(float v) {
    for (int o = 16; o > 0; o /= 2) v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}

__device__ float block_sum(float v) {
    __shared__ float w[32];
    int lane = threadIdx.x % 32, wid = threadIdx.x / 32;
    v = warp_sum(v);
    if (lane == 0) w[wid] = v;
    __syncthreads();
    v = threadIdx.x < B / 32 ? w[lane] : 0.0f;
    if (wid == 0) v = warp_sum(v);
    return v;
}

__global__ void v5_shuffle(const float *in, float *out, int n) {
    unsigned i = blockIdx.x * 2 * B + threadIdx.x;
    float v = i < n ? in[i] : 0.0f;
    if (i + B < n) v += in[i + B];
    v = block_sum(v);
    if (threadIdx.x == 0) out[blockIdx.x] = v;
}

__global__ void v6_grid_stride_vec4(const float *in, float *out, int n) {
    float v = 0.0f;
    const float4 *in4 = reinterpret_cast<const float4 *>(in);
    int n4 = n / 4;
    for (int i = blockIdx.x * B + threadIdx.x; i < n4; i += gridDim.x * B) {
        float4 q = in4[i];
        v += (q.x + q.y) + (q.z + q.w);
    }
    for (int i = n4 * 4 + blockIdx.x * B + threadIdx.x; i < n; i += gridDim.x * B) v += in[i];
    v = block_sum(v);
    if (threadIdx.x == 0) out[blockIdx.x] = v;
}

typedef void (*Kernel)(const float *, float *, int);

float run(Kernel k, int per_block, int fixed_grid, const float *d_in, float *d_tmp, float *d_out, int n) {
    int g = fixed_grid ? fixed_grid : (n + per_block - 1) / per_block;
    k<<<g, B>>>(d_in, d_tmp, n);
    v3_sequential<<<(g + B - 1) / B, B>>>(d_tmp, d_out, g);
    if ((g + B - 1) / B > 1) v3_sequential<<<1, B>>>(d_out, d_out, (g + B - 1) / B);
    float r;
    cudaMemcpy(&r, d_out, sizeof r, cudaMemcpyDeviceToHost);
    return r;
}

int main() {
    const int n = 1 << 24;
    std::vector<float> h(n);
    double ref = 0;
    for (int i = 0; i < n; i++) { h[i] = (float)((i % 1000) / 1000.0); ref += h[i]; }
    float *d_in, *d_tmp, *d_out;
    cudaMalloc(&d_in, n * sizeof(float));
    cudaMalloc(&d_tmp, (n / B + 1) * sizeof(float));
    cudaMalloc(&d_out, (n / B / B + 2) * sizeof(float));
    cudaMemcpy(d_in, h.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    struct V { const char *name; Kernel k; int per_block, grid; };
    V versions[] = {{"1 interleaved, divergent", v1_interleaved, B, 0},
                    {"2 strided index", v2_strided_index, B, 0},
                    {"3 sequential addressing", v3_sequential, B, 0},
                    {"4 add during load", v4_add_on_load, 2 * B, 0},
                    {"5 warp-shuffle tail", v5_shuffle, 2 * B, 0},
                    {"6 grid-stride + float4", v6_grid_stride_vec4, B, 40 * 4 * 4}};
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    float base = 0;
    printf("%-26s %9s %9s %8s  %s\n", "version", "time", "GB/s", "speedup", "relative error");
    for (const V &v : versions) {
        float result = run(v.k, v.per_block, v.grid, d_in, d_tmp, d_out, n);
        float best = 1e30f;
        for (int rep = 0; rep < 10; rep++) {
            cudaEventRecord(a);
            run(v.k, v.per_block, v.grid, d_in, d_tmp, d_out, n);
            cudaEventRecord(b);
            cudaEventSynchronize(b);
            float ms;
            cudaEventElapsedTime(&ms, a, b);
            best = std::min(best, ms);
        }
        if (base == 0) base = best;
        printf("%-26s %7.3f ms %9.1f %7.1fx  %.1e\n", v.name, best, n * 4.0 / (best * 1e-3) / 1e9,
               base / best, std::fabs(result - ref) / ref);
    }
    cudaFree(d_in); cudaFree(d_tmp); cudaFree(d_out);
}
```
- **L1–L6** Headers and the block size.
- **L8–L18** Version 1: one element per thread, interleaved tree with a modulo test. Divergent: at the first level only even threads work, at the next only every fourth, and so on, while all warps stay busy issuing masked instructions.
- **L20–L31** Version 2: the active threads are packed into the lowest thread numbers (`idx = 2·k·t`), removing divergence, but `s[idx]` with stride 2k now causes bank conflicts.
- **L33–L43** Version 3: sequential addressing: no divergence above warp size, no bank conflicts.
- **L45–L57** Version 4: each block covers 2·B elements, adding two during the load, so the tree starts with useful work in every thread and half as many blocks are needed.
- **L59–L73** Warp and block reductions with shuffles (§12.2).
- **L75–L81** Version 5: version 4's load with a shuffle-based block reduction: one barrier instead of eight.
- **L83–L94** Version 6: a fixed grid of 640 blocks (16 per SM on a T4's 40 SMs) with a grid-stride loop over `float4` vectors: each thread sums about 26 vectors before the block reduction, so there are many loads in flight per thread and very little reduction overhead per element. The second loop handles the leftovers when n isn't a multiple of 4.
- **L96** A function-pointer type, so one driver can run every version.
- **L98–L106** The two-pass driver: the version under test produces one partial per block, and `v3_sequential` reduces the partials (up to twice, for very large grids). Copying the result back synchronises.
- **L109–L112** 16 M floats in [0, 1) and a double-precision reference sum.
- **L113–L117** Device buffers: input, per-block partials, and space for the second level.
- **L118–L124** The table of versions: name, kernel, elements per block, and a fixed grid (only for version 6).
- **L125–L145** For each version: one warm-up run (which also gives the result), then the best of ten timed runs. Report time, effective bandwidth (64 MB read ÷ time), speedup over version 1 and the relative error.

On the Tesla T4 behind the browser runner, a run printed:

```text
version                         time      GB/s  speedup  relative error
1 interleaved, divergent     0.899 ms      74.6     1.0x  3.3e-08
2 strided index              1.093 ms      61.4     0.8x  3.3e-08
3 sequential addressing      0.861 ms      77.9     1.0x  3.3e-08
4 add during load            0.457 ms     146.8     2.0x  3.3e-08
5 warp-shuffle tail          0.297 ms     225.8     3.0x  2.6e-08
6 grid-stride + float4       0.255 ms     262.7     3.5x  3.3e-08
```

Reading the ladder:

- **Versions 1–3 are all limited by the same thing**: one element per thread, so most of each block's time is spent in the tree and its eight barriers rather than in loading data. Fixing divergence (v2) made things *worse* on the T4: the strided shared-memory indices `2·k·t` cause bank conflicts that cost more than the divergence saved. Sequential addressing (v3) removes both problems but barely moves the needle, because neither was the real bottleneck.
- **Adding during the load (v4) doubles the speed**: every thread now does useful memory work before the tree, and half as many blocks pay the tree's fixed cost.
- **The shuffle tail (v5) gives another 1.5×**: one barrier instead of eight, and no shared-memory traffic for the last levels.
- **Grid-stride with `float4` (v6) reaches 263 GB/s**, 82% of the T4's 320 GB/s and above the 230 GB/s of the plain copy in Module 7 (a reduction only reads). At this point the kernel is memory-bound: no further change to the reduction tree can make it faster, only reading fewer bytes could.
- **All versions agree to about 3 × 10⁻⁸** relative error, much better than a sequential float loop would achieve on 16 million values, because every version is a tree (pairwise) sum.

Timings include launching two or three kernels and copying the 4-byte result back, about 10–20 µs of fixed overhead, which is why the fastest version stays a little below the bandwidth limit.
:::
