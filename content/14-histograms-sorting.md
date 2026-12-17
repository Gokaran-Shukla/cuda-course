---
title: Histograms and Sorting
part: Part III · Parallel Algorithms and Patterns ★
focus: ★★★ Core
time: 14 h
summary: Counting and ordering, two building blocks of data processing. Histogram strategies from global atomics to per-block and per-warp privatisation, and how input skew turns them into contention; sorting networks and the bitonic sort in shared memory; merging two sorted arrays in parallel with rank computations and merge-path partitioning; multi-bit radix sort with per-block digit histograms, a digit-major scan and stable in-block ranking built from warp ballots; key–value and segmented sorts; and the library sorts in CUB and Thrust. Project: a 4-bit-digit LSD radix sort that runs eight passes instead of thirty-two, measured on the T4 against the one-bit sort of Module 13.
---

Module 13 built a working radix sort from one-bit splits. This module builds the tools that make sorting and counting fast: histograms that survive skewed data, sorting networks for small arrays, parallel merging for combining sorted runs, and the multi-bit radix sort used by every high-performance GPU library.

## 14.1 Histograms revisited

Strategies, from simple to fast:

| Strategy | Global atomics | Problem |
|---|---|---|
| one global `atomicAdd` per element | n | heavy contention on popular bins |
| per-block private histogram in shared memory (§8.5) | bins × blocks | shared-memory atomic contention within a block |
| per-warp private histograms in shared memory | bins × blocks | needs warps × bins counters of shared memory |
| aggregate runs of equal values before the atomic | fewer still | helps only when neighbours repeat |
| sort the data, then count run lengths | none | sorting costs more than counting, except for huge bin counts |

**Skew** is the enemy: on uniform data, atomics on different bins proceed in parallel; on a heavily skewed input (an image that's mostly black, text that's mostly spaces) most threads hit the same few bins and serialise. Privatisation shrinks the group of threads competing for each counter; per-warp copies shrink it to 32 threads.

:::quiz single
A histogram kernel is fast on random data but 20× slower on an almost-constant image. Why?
- [ ] The image is larger
- [x] Most atomic updates hit the same bin and are serialised
- [ ] Constant images don't coalesce
- [ ] Shared memory overflows
> Contention depends on the data distribution, not just the data size.
:::

:::quiz multi
Which techniques reduce atomic contention in histograms?
- [x] Private per-block histograms in shared memory
- [x] Per-warp sub-histograms
- [x] Combining equal neighbouring values before the atomic
- [ ] Using `atomicAdd_system`
> Wider scopes make atomics more expensive.
:::

:::exercise Digit histograms for radix sort
For a radix sort with 4-bit digits, each block must count how many of its keys have each digit value. Write `digit_hist(const unsigned *keys, int n, int shift, unsigned *hist, int blocks)`, where block b handles keys `[b·TILE, (b+1)·TILE)` (TILE = 1024, blockDim = 256, so each thread handles 4 keys), counts digit `(key >> shift) & 15` in shared memory, and writes the counts in **digit-major** order: `hist[digit * blocks + b]`.
```cuda starter
constexpr int TILE = 1024, RADIX = 16;

__global__ void digit_hist(const unsigned *keys, int n, int shift, unsigned *hist, int blocks) {
    __shared__ unsigned c[RADIX];
    int i = blockIdx.x * TILE + threadIdx.x;
    if (i < n) atomicAdd(&c[(keys[i] >> shift) & 15], 1u);
    __syncthreads();
    if (threadIdx.x < RADIX) hist[blockIdx.x * RADIX + threadIdx.x] = c[threadIdx.x];
}
```
```cuda solution
constexpr int TILE = 1024, RADIX = 16;

__global__ void digit_hist(const unsigned *keys, int n, int shift, unsigned *hist, int blocks) {
    __shared__ unsigned c[RADIX];
    if (threadIdx.x < RADIX) c[threadIdx.x] = 0;
    __syncthreads();
    for (int k = threadIdx.x; k < TILE; k += blockDim.x) {
        int i = blockIdx.x * TILE + k;
        if (i < n) atomicAdd(&c[(keys[i] >> shift) & 15], 1u);
    }
    __syncthreads();
    if (threadIdx.x < RADIX) hist[threadIdx.x * blocks + blockIdx.x] = c[threadIdx.x];
}
```
```cuda tests
#include <vector>
int main() {
    const int n = 5000, blocks = (n + TILE - 1) / TILE;
    unsigned *keys, *hist;
    cudaMallocManaged(&keys, n * sizeof(unsigned));
    cudaMallocManaged(&hist, RADIX * blocks * sizeof(unsigned));
    for (int i = 0; i < n; i++) keys[i] = (unsigned)i * 2654435761u;
    for (int shift : {0, 4, 28}) {
        digit_hist<<<blocks, 256>>>(keys, n, shift, hist, blocks);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<unsigned> ref(RADIX * blocks, 0);
        for (int i = 0; i < n; i++) ref[((keys[i] >> shift) & 15) * blocks + i / TILE]++;
        int bad = 0;
        for (int k = 0; k < RADIX * blocks; k++) bad += hist[k] != ref[k];
        CHECK_INT(bad, 0);
    }
    cudaFree(keys); cudaFree(hist);
    return CM_DONE();
}
```
- **L4–L6** Zero the 16 counters before anyone counts: shared memory starts undefined (the starter never cleared it).
- **L7–L10** 256 threads cover the 1024-key tile in a block-stride loop, four keys each, coalesced. The starter only counted the first 256 keys of each tile.
- **L12** Digit-major layout: all blocks' counts of digit 0, then all counts of digit 1, and so on. An exclusive scan of this array gives, for every (digit, block) pair, where that block's keys with that digit start in the output, since all keys with smaller digits come first and, within a digit, keys from earlier blocks come first. That's what makes the radix sort stable. The starter used block-major order.
:::

## 14.2 Sorting networks and bitonic sort

A **sorting network** is a fixed sequence of compare-exchange operations that sorts any input (§10's `sort4` was one). Because the sequence doesn't depend on the data, every thread executes the same instructions: ideal for SIMT. **Bitonic sort** is the network most used on GPUs:

- A **bitonic sequence** first rises then falls (or is a rotation of one).
- A **bitonic merge** sorts a bitonic sequence of length 2k by comparing elements k apart (`i` with `i XOR k`), then recursing on both halves with k/2, k/4, … 1.
- **Bitonic sort** builds longer and longer bitonic sequences: sort pairs in alternating directions, merge to sorted 4s in alternating directions, and so on.

For n elements it does O(n log² n) comparisons, more than an O(n log n) sort, but every step is perfectly parallel, branch-free and in-place. Inside a block, with the data in shared memory, it's an excellent way to sort up to a few thousand elements:

```cuda norun
for (int k = 2; k <= n; k *= 2)                 // size of the sequences being merged
    for (int j = k / 2; j > 0; j /= 2) {        // distance of the compared pair
        int partner = i ^ j;
        if (partner > i) {
            bool ascending = (i & k) == 0;      // direction alternates between blocks of size k
            if ((s[i] > s[partner]) == ascending) swap(s[i], s[partner]);
        }
        __syncthreads();
    }
```

:::quiz single
How many compare-exchange steps (barriers) does a bitonic sort of n = 1024 elements need?
- [ ] 10
- [x] 55
- [ ] 1024
- [ ] 100
> For k = 2, 4, …, 1024 (10 stages), stage m has m steps: 1 + 2 + … + 10 = 55.
:::

:::quiz multi
Why are sorting networks a good fit for GPUs?
- [x] The sequence of comparisons doesn't depend on the data, so there's no divergence
- [x] Every step compares many independent pairs in parallel
- [x] They sort in place, in shared memory or registers
- [ ] They do fewer comparisons than merge sort
> They do more comparisons; they win on regularity.
:::

:::exercise Bitonic sort in shared memory
Write `bitonic_block(float *data, int n)`, which sorts `n` floats (a power of two, at most 2048) **ascending** with one block of `n / 2` threads. Each thread loads two elements into dynamic shared memory, the network runs with **every thread performing one compare-exchange per step** (thread t handles the pair whose lower index is obtained by inserting a 0 bit at position log₂ j of t), and finally the elements are written back.
```cuda starter
__global__ void bitonic_block(float *data, int n) {
    extern __shared__ float s[];
    int t = threadIdx.x;
    s[t] = data[t];
    s[t + n / 2] = data[t + n / 2];
    __syncthreads();
    for (int k = 2; k <= n; k *= 2)
        for (int j = k / 2; j > 0; j /= 2) {
            int i = t;
            int p = i ^ j;
            bool up = (i & k) == 0;
            if ((s[i] > s[p]) == up) { float tmp = s[i]; s[i] = s[p]; s[p] = tmp; }
            __syncthreads();
        }
    data[t] = s[t];
    data[t + n / 2] = s[t + n / 2];
}
```
```cuda solution
__global__ void bitonic_block(float *data, int n) {
    extern __shared__ float s[];
    int t = threadIdx.x;
    s[t] = data[t];
    s[t + n / 2] = data[t + n / 2];
    __syncthreads();
    for (int k = 2; k <= n; k *= 2)
        for (int j = k / 2; j > 0; j /= 2) {
            int i = 2 * t - (t & (j - 1));
            int p = i + j;
            bool up = (i & k) == 0;
            if ((s[i] > s[p]) == up) { float tmp = s[i]; s[i] = s[p]; s[p] = tmp; }
            __syncthreads();
        }
    data[t] = s[t];
    data[t + n / 2] = s[t + n / 2];
}
```
```cuda tests
#include <algorithm>
#include <vector>
int main() {
    for (int n : {2, 64, 1024, 2048}) {
        float *d;
        cudaMallocManaged(&d, n * sizeof(float));
        std::vector<float> ref(n);
        for (int i = 0; i < n; i++) ref[i] = d[i] = (float)((i * 7919) % 1009) - 500.0f;
        bitonic_block<<<1, n / 2, n * sizeof(float)>>>(d, n);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::sort(ref.begin(), ref.end());
        int bad = 0;
        for (int i = 0; i < n; i++) bad += d[i] != ref[i];
        CHECK_INT(bad, 0);
        cudaFree(d);
    }
    return CM_DONE();
}
```
- **L4–L6** Each of the n/2 threads loads two elements.
- **L7–L8** The two loops of the network: sequence size k, comparison distance j.
- **L9–L10** Map thread t to the **lower** element of its pair: insert a 0 at bit position log₂ j of t. The bits of t below j stay put (`t & (j − 1)`), the bits above shift up by one (`2t − (t & (j−1))`), and the partner is `i + j`. With n/2 threads, every pair is handled exactly once at every step. The starter gave thread t the element t and its partner `t ^ j`, so only the first n/2 elements were ever compared, and pairs among them were processed twice, once from each side.
- **L11–L12** Compare in the direction of the current k-block: ascending if bit k of `i` is 0.
- **L13** One barrier per step.
:::

## 14.3 Parallel merging

Merging two sorted arrays A and B is the core of merge sort. Two parallel approaches:

**Rank-based merge.** An element's position in the output is its index in its own array plus the number of elements of the other array that come before it. For `A[i]`: `i + lower_bound(B, A[i])`; for `B[j]`: `j + upper_bound(A, B[j])`. Using lower bound on one side and upper bound on the other makes ties go to A first, which keeps the merge **stable**. Every element finds its own position with a binary search: fully parallel, O((m + n) log) work.

**Merge path.** For large merges, split the output into equal chunks and give each thread (or block) one chunk. The split point for output position d is where a diagonal crosses the merge path: the number of elements `i` taken from A such that `A[i−1] ≤ B[d−i]` and `B[d−i−1] < A[i]`, found by a binary search along the diagonal. Each worker then merges its chunk sequentially, with perfect load balance and coalesced output.

:::quiz single
In a stable rank-based merge of A and B, where does `A[i]` land?
- [ ] At `i`
- [x] At `i + (number of B elements strictly less than A[i])`
- [ ] At `i + (number of B elements less than or equal to A[i])`
- [ ] At `2·i`
> Equal B elements must come after A's, so they aren't counted.
:::

:::quiz multi
What does merge-path partitioning achieve?
- [x] Equal-sized output chunks for every worker, regardless of the data
- [x] Each chunk can be merged sequentially and independently
- [x] Split points found by binary search, O(log n) each
- [ ] A merge with no comparisons
> It balances the load perfectly; the comparisons still happen inside each chunk.
:::

:::exercise A rank-based parallel merge
Write `merge_rank(const int *a, int na, const int *b, int nb, int *out)`, launched with `na + nb` threads: thread t < na places `a[t]`, the others place `b[t − na]`, each using a binary search on the other array. The merge must be **stable**: for equal values, all elements of `a` come first. Write the device helpers `lower_bound` (first index with value ≥ x) and `upper_bound` (first index with value > x).
```cuda starter
__device__ int lower_bound(const int *v, int n, int x) {
    int lo = 0, hi = n;
    while (lo < hi) { int mid = (lo + hi) / 2; if (v[mid] < x) lo = mid + 1; else hi = mid; }
    return lo;
}

__device__ int upper_bound(const int *v, int n, int x) {
    return lower_bound(v, n, x);
}

__global__ void merge_rank(const int *a, int na, const int *b, int nb, int *out) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < na) out[t + lower_bound(b, nb, a[t])] = a[t];
    else if (t < na + nb) { int j = t - na; out[j + upper_bound(a, na, b[j])] = b[j]; }
}
```
```cuda solution
__device__ int lower_bound(const int *v, int n, int x) {
    int lo = 0, hi = n;
    while (lo < hi) { int mid = (lo + hi) / 2; if (v[mid] < x) lo = mid + 1; else hi = mid; }
    return lo;
}

__device__ int upper_bound(const int *v, int n, int x) {
    int lo = 0, hi = n;
    while (lo < hi) { int mid = (lo + hi) / 2; if (v[mid] <= x) lo = mid + 1; else hi = mid; }
    return lo;
}

__global__ void merge_rank(const int *a, int na, const int *b, int nb, int *out) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < na) out[t + lower_bound(b, nb, a[t])] = a[t];
    else if (t < na + nb) { int j = t - na; out[j + upper_bound(a, na, b[j])] = b[j]; }
}
```
```cuda tests
#include <vector>
#include <algorithm>
int main() {
    const int na = 3000, nb = 2000;
    int *a, *b, *out;
    cudaMallocManaged(&a, na * sizeof(int));
    cudaMallocManaged(&b, nb * sizeof(int));
    cudaMallocManaged(&out, (na + nb) * sizeof(int));
    for (int i = 0; i < na; i++) a[i] = (i / 3) * 2;           // many duplicates
    for (int j = 0; j < nb; j++) b[j] = (j / 2) * 3;
    for (int i = 0; i < na + nb; i++) out[i] = -1;
    merge_rank<<<(na + nb + 255) / 256, 256>>>(a, na, b, nb, out);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<int> ref(na + nb);
    std::merge(a, a + na, b, b + nb, ref.begin());
    int bad = 0;
    for (int i = 0; i < na + nb; i++) bad += out[i] != ref[i];
    CHECK_INT(bad, 0);                                           // a hole or collision would show as -1 or a wrong value
    cudaFree(a); cudaFree(b); cudaFree(out);
    return CM_DONE();
}
```
- **L1–L5** Lower bound: the first position whose value is not less than x, i.e. how many elements are strictly smaller.
- **L7–L11** Upper bound: the first position whose value is greater than x, i.e. how many elements are ≤ x. The comparison `<=` is the only difference. The starter used lower bound on both sides, so an `a` element and a `b` element with the same value computed the **same** output slot: one overwrote the other and a slot stayed empty.
- **L13–L17** Elements of `a` count only strictly smaller `b` elements; elements of `b` count all `a` elements ≤ themselves. Equal values from `a` therefore precede those from `b`, exactly as `std::merge` does.
:::

:::exercise The merge-path split
Write `__host__ __device__ int merge_path(const int *a, int na, const int *b, int nb, int diag)`: for output position `diag` (0 ≤ diag ≤ na + nb), return the number of elements `i` of `a` among the first `diag` outputs of the stable merge (equal values from `a` first). Use a binary search on `i` in `[max(0, diag − nb), min(diag, na)]`: move right while `a[i] <= b[diag − i − 1]`.
```cuda starter
__host__ __device__ int merge_path(const int *a, int na, const int *b, int nb, int diag) {
    return diag / 2;
}
```
```cuda solution
__host__ __device__ int merge_path(const int *a, int na, const int *b, int nb, int diag) {
    int lo = diag > nb ? diag - nb : 0;
    int hi = diag < na ? diag : na;
    while (lo < hi) {
        int i = (lo + hi) / 2;
        if (a[i] <= b[diag - i - 1]) lo = i + 1;
        else hi = i;
    }
    return lo;
}
```
```cuda tests
#include <vector>
int main() {
    std::vector<int> a = {1, 3, 3, 5, 7, 9, 9, 9}, b = {2, 3, 4, 9, 10};
    int na = a.size(), nb = b.size();
    // brute force: count the a-elements among the first d outputs of std::merge
    std::vector<int> from_a;
    int i = 0, j = 0;
    while (i < na || j < nb) {
        if (j >= nb || (i < na && a[i] <= b[j])) { from_a.push_back(1); i++; }
        else { from_a.push_back(0); j++; }
    }
    int bad = 0, cnt = 0;
    for (int d = 0; d <= na + nb; d++) {
        bad += merge_path(a.data(), na, b.data(), nb, d) != cnt;
        if (d < na + nb) cnt += from_a[d];
    }
    CHECK_INT(bad, 0);
    CHECK_INT(merge_path(a.data(), na, b.data(), nb, 0), 0);
    CHECK_INT(merge_path(a.data(), na, b.data(), nb, na + nb), na);
    return CM_DONE();
}
```
- **L2–L3** The diagonal crosses the merge grid between these limits: at least `diag − nb` elements must come from `a` (b can't supply more than nb), and at most `min(diag, na)`.
- **L4–L8** Binary search for the crossing: taking `i` elements of `a` is too few if `a[i]` (the next element of `a`) would still be output before `b[diag − i − 1]` (the last element of `b` we'd be taking). With `<=`, ties favour `a`, matching the stable merge. Each worker of a parallel merge calls this for its chunk's start and end diagonals, then merges sequentially between them.
:::

## 14.4 Multi-bit radix sort

Module 13's sort used one-bit digits, 32 passes. Using **d-bit digits** needs only ⌈32 / d⌉ passes, each with 2ᵈ buckets. With d = 4 that's 8 passes and 16 buckets. Each pass:

1. **Digit histogram per block** (the first exercise), in digit-major order.
2. **Exclusive scan** of the 16 × blocks counts: the start of each (digit, block) bucket in the output.
3. **Stable scatter**: each key needs its rank among keys of the **same digit** within its block. Per warp, 16 ballots (one per digit) give each lane the number of same-digit lanes before it (`__popc(ballot & lanemask_lt)`) and each warp's count per digit; a small exclusive scan over the warps of the block, digit by digit, turns those into block-local offsets.

Libraries use 8-bit digits (4 passes) with tuned per-thread loops, decoupled look-back for the scan, and cache-friendly local sorting before the scatter. CUB's `DeviceRadixSort` sorts about two billion 32-bit keys per second on a T4 (measured in the module project).

Related tools:

- **Key–value sorting**: move a payload (an index, a record) with every key. Sorting indices with the keys gives an **argsort**, which can then gather any number of other arrays.
- **Segmented sort**: sort many independent segments in one launch (e.g. every row of a sparse matrix). For small segments, use one warp or block per segment with a sorting network.
- **Libraries**: `thrust::sort`, `thrust::sort_by_key`, `cub::DeviceRadixSort::SortPairs`, `cub::DeviceSegmentedRadixSort`. Floats sort correctly with radix sort after a bit transformation that maps their order to unsigned integer order (flip the sign bit for positives, all bits for negatives), and libraries apply it for you.

:::quiz single
How many passes does an LSD radix sort of 32-bit keys need with 8-bit digits?
- [ ] 2
- [x] 4
- [ ] 8
- [ ] 32
> 32 / 8 = 4 passes, each with 256 buckets.
:::

:::quiz multi
Why must each pass of an LSD radix sort be stable?
- [x] Keys with equal current digits must keep the order established by the earlier, lower digits
- [x] Otherwise the sort by lower digits would be destroyed
- [ ] For speed only
- [ ] To use fewer buckets
> Stability is what makes the digits combine into a full sort.
:::

:::exercise Stable ranks within a block
Write `__device__ int rank_in_block(int digit, int *warp_counts)` for blocks of 256 threads (8 warps) and 4-bit digits. Return the number of threads in the block with a **smaller thread index** and the **same** digit. `warp_counts` points to 16 × 8 ints of shared memory. Per warp, use `__ballot_sync` for each of the 16 digits to compute the lane's rank within its warp and the warp's count for each digit (stored at `warp_counts[d * 8 + warp]`). After a barrier, add the counts of the same digit in all earlier warps.
```cuda starter
__device__ int rank_in_block(int digit, int *warp_counts) {
    int lane = threadIdx.x % 32;
    unsigned m = __ballot_sync(0xffffffff, true);
    return __popc(m & ((1u << lane) - 1));
}
```
```cuda solution
__device__ int rank_in_block(int digit, int *warp_counts) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    unsigned lt = (1u << lane) - 1;
    int rank = 0;
    for (int d = 0; d < 16; d++) {
        unsigned m = __ballot_sync(0xffffffff, digit == d);
        if (digit == d) rank = __popc(m & lt);
        if (lane == 0) warp_counts[d * 8 + warp] = __popc(m);
    }
    __syncthreads();
    for (int w = 0; w < warp; w++) rank += warp_counts[digit * 8 + w];
    return rank;
}
```
```cuda tests
__global__ void rank_k(const int *digits, int *ranks) {
    __shared__ int wc[16 * 8];
    ranks[threadIdx.x] = rank_in_block(digits[threadIdx.x], wc);
}
int main() {
    int *d, *r;
    cudaMallocManaged(&d, 256 * sizeof(int));
    cudaMallocManaged(&r, 256 * sizeof(int));
    for (int i = 0; i < 256; i++) d[i] = (i * i + 3 * i) % 16;
    rank_k<<<1, 256>>>(d, r);
    CHECK_CUDA(cudaDeviceSynchronize());
    int bad = 0;
    for (int i = 0; i < 256; i++) {
        int want = 0;
        for (int j = 0; j < i; j++) want += d[j] == d[i];
        bad += r[i] != want;
    }
    CHECK_INT(bad, 0);
    cudaFree(d); cudaFree(r);
    return CM_DONE();
}
```
- **L2–L3** Lane, warp, and the mask of lanes below this one.
- **L5–L9** One ballot per digit value; all 32 lanes execute all 16 ballots (no divergence before a full-mask vote). A lane holding digit d counts the same-digit lanes below it. Lane 0 records the warp's total for every digit. The starter voted on `true`, so it ranked by lane index and ignored digits.
- **L10** Wait for every warp's counts.
- **L11** Add the same-digit counts of all earlier warps, which gives the rank within the block. Combined with a block's bucket start from the scanned digit-major histogram, that's the key's final position.
:::

## Module project: a 4-bit radix sort

**Goal.** Sort 2²⁰ random 32-bit keys with an LSD radix sort using **4-bit digits** (8 passes):

- `digit_hist`: per-block digit histograms in digit-major order (exercise 1, tiles of 1024 keys per block of 256 threads, 4 keys per thread);
- a single-block exclusive scan of the 16 × 1024 counts;
- `scatter`: each thread takes its 4 keys one round at a time (so that the order within the tile is preserved), computes stable ranks with warp ballots (the last exercise), adds the bucket start, and writes the key to its final position.

Verify against `std::sort`, time it, and compare with Module 13's one-bit sort (3.64 ms for the same number of keys on the T4).

:::answer Full solution with line-by-line explanation
```cuda gpu
#include <cstdio>
#include <vector>
#include <algorithm>
#include <chrono>
#include <utility>

constexpr int TILE = 1024, THREADS = 256, ROUNDS = TILE / THREADS, RADIX = 16, WARPS = THREADS / 32;

__global__ void digit_hist(const unsigned *keys, int n, int shift, unsigned *hist, int blocks) {
    __shared__ unsigned c[RADIX];
    if (threadIdx.x < RADIX) c[threadIdx.x] = 0;
    __syncthreads();
    for (int k = threadIdx.x; k < TILE; k += THREADS) {
        int i = blockIdx.x * TILE + k;
        if (i < n) atomicAdd(&c[(keys[i] >> shift) & 15], 1u);
    }
    __syncthreads();
    if (threadIdx.x < RADIX) hist[threadIdx.x * blocks + blockIdx.x] = c[threadIdx.x];
}

__global__ void scan_hist(unsigned *h, int m) {
    __shared__ unsigned s[THREADS];
    __shared__ unsigned carry;
    if (threadIdx.x == 0) carry = 0;
    for (int base = 0; base < m; base += THREADS) {
        int i = base + threadIdx.x;
        unsigned v = i < m ? h[i] : 0;
        s[threadIdx.x] = v;
        __syncthreads();
        for (int d = 1; d < THREADS; d *= 2) {
            unsigned add = threadIdx.x >= d ? s[threadIdx.x - d] : 0;
            __syncthreads();
            s[threadIdx.x] += add;
            __syncthreads();
        }
        if (i < m) h[i] = carry + s[threadIdx.x] - v;
        __syncthreads();
        if (threadIdx.x == THREADS - 1) carry += s[THREADS - 1];
        __syncthreads();
    }
}

__global__ void scatter(const unsigned *in, unsigned *out, int n, int shift, const unsigned *starts, int blocks) {
    __shared__ int warp_counts[RADIX * WARPS];
    __shared__ unsigned bucket[RADIX];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    unsigned lt = (1u << lane) - 1;
    if (threadIdx.x < RADIX) bucket[threadIdx.x] = starts[threadIdx.x * blocks + blockIdx.x];
    for (int r = 0; r < ROUNDS; r++) {
        int i = blockIdx.x * TILE + r * THREADS + threadIdx.x;
        bool valid = i < n;
        unsigned key = valid ? in[i] : 0;
        int digit = valid ? (int)((key >> shift) & 15) : RADIX;
        int rank = 0;
        for (int d = 0; d < RADIX; d++) {
            unsigned m = __ballot_sync(0xffffffff, digit == d);
            if (digit == d) rank = __popc(m & lt);
            if (lane == 0) warp_counts[d * WARPS + warp] = __popc(m);
        }
        __syncthreads();
        if (valid) {
            for (int w = 0; w < warp; w++) rank += warp_counts[digit * WARPS + w];
            out[bucket[digit] + rank] = key;
        }
        __syncthreads();
        if (threadIdx.x < RADIX) {
            unsigned total = 0;
            for (int w = 0; w < WARPS; w++) total += warp_counts[threadIdx.x * WARPS + w];
            bucket[threadIdx.x] += total;
        }
        __syncthreads();
    }
}

void radix_sort4(unsigned *keys, unsigned *tmp, int n, unsigned *hist) {
    int blocks = (n + TILE - 1) / TILE;
    for (int shift = 0; shift < 32; shift += 4) {
        digit_hist<<<blocks, THREADS>>>(keys, n, shift, hist, blocks);
        scan_hist<<<1, THREADS>>>(hist, RADIX * blocks);
        scatter<<<blocks, THREADS>>>(keys, tmp, n, shift, hist, blocks);
        std::swap(keys, tmp);
    }
}

int main() {
    const int n = 1 << 20, blocks = (n + TILE - 1) / TILE;
    std::vector<unsigned> h(n);
    unsigned s = 2463534242u;
    for (unsigned &k : h) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; k = s; }
    unsigned *keys, *tmp, *hist;
    cudaMalloc(&keys, n * sizeof(unsigned));
    cudaMalloc(&tmp, n * sizeof(unsigned));
    cudaMalloc(&hist, RADIX * blocks * sizeof(unsigned));

    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    float best = 1e30f;
    for (int rep = 0; rep < 3; rep++) {
        cudaMemcpy(keys, h.data(), n * sizeof(unsigned), cudaMemcpyHostToDevice);
        cudaEventRecord(a);
        radix_sort4(keys, tmp, n, hist);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms;
        cudaEventElapsedTime(&ms, a, b);
        best = std::min(best, ms);
    }
    std::vector<unsigned> got(n), ref = h;
    cudaMemcpy(got.data(), keys, n * sizeof(unsigned), cudaMemcpyDeviceToHost);
    auto t0 = std::chrono::steady_clock::now();
    std::sort(ref.begin(), ref.end());
    double cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    bool ok = got == ref;
    printf("4-bit radix sort of %d keys: %s\n", n, ok ? "matches std::sort" : "WRONG");
    printf("GPU, 8 passes of 4 bits: %6.2f ms = %4.0f Mkeys/s\n", best, n / best / 1e3);
    printf("CPU std::sort:           %6.2f ms\n", cpu_ms);
    cudaFree(keys); cudaFree(tmp); cudaFree(hist);
    return ok ? 0 : 1;
}
```
- **L1–L5** Headers.
- **L7** 1024-key tiles, 256 threads (4 rounds of one key each), 16 buckets, 8 warps.
- **L9–L19** The digit-major histogram from the first exercise.
- **L21–L41** A single-block exclusive scan of the 16 × 1024 = 16 384 counts, in chunks of 256 with a carry: a shared-memory Hillis–Steele scan with two barriers per step, since every thread both reads and writes `s`. Afterwards `h[d·blocks + b]` is where block b's keys with digit d start in the output.
- **L43–L73** The scatter. **L44–L47**: shared counters, thread coordinates and the mask of lower lanes. **L48**: the block's 16 bucket starts. **L49**: four rounds, each handling 256 consecutive keys of the tile in tile order, which keeps the scatter stable, because all keys of round r precede those of round r + 1 in the input. **L50–L53**: the key and its digit (threads past the end get the out-of-range digit 16, which matches no ballot). **L54–L59**: the ballot ranks of the exercise. **L60–L64**: after a barrier, add the earlier warps' counts and write the key to `bucket + rank`. **L65–L71**: advance each bucket by this round's count of that digit, so the next round continues after it.
- **L75–L83** Eight passes of histogram, scan and scatter, ping-ponging between the buffers; after an even number of passes the result is back in `keys`.
- **L86–L93** A million keys from a xorshift generator, and device buffers.
- **L95–L107** Best of three timed sorts, each from a fresh copy of the unsorted keys.
- **L108–L118** Verify against `std::sort`, time the CPU, and report.

On the Tesla T4 behind the browser runner, a run printed:

```text
4-bit radix sort of 1048576 keys: matches std::sort
GPU, 8 passes of 4 bits:   1.80 ms =  582 Mkeys/s
CPU std::sort:            79.88 ms
```

Four bits per pass instead of one cuts the passes from 32 to 8 and the time from 3.64 ms (Module 13) to 1.80 ms: twice as fast, and 44× faster than `std::sort` on the server's CPU. It's not 4× faster, because each pass now does more work per key (16 ballots instead of a single flag) and the single-block scan of 16 384 counts is a serial bottleneck in every pass. CUB's `DeviceRadixSort` goes further, with 8-bit digits, a decoupled look-back scan, and keys staged in shared memory so that the scattered writes become nearly coalesced. Timed the same way on the same T4, it sorted these keys in 0.52 ms (2.0 billion keys per second), 3.4× faster than our version. Learn the algorithm here, then call the library in production.
:::
