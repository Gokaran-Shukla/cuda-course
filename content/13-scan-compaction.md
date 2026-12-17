---
title: Prefix Sum (Scan) and Stream Compaction
part: Part III · Parallel Algorithms and Patterns ★
focus: ★★★ Core
time: 14 h
summary: The scan, the most versatile parallel primitive. Inclusive and exclusive scans and why they turn sequential-looking problems into parallel ones; the Hillis–Steele and Blelloch algorithms, their work and span, and their shared-memory implementations; warp-shuffle scans; scanning arrays of any size with the three-phase scan-then-propagate method, and the idea behind single-pass decoupled look-back; stream compaction, partition and the radix-sort split, all built on scan; segmented scan; and CUB's DeviceScan and DeviceSelect. Project: a complete least-significant-bit radix sort of a million keys built from your own scans, verified against std::sort.
---

A **prefix sum** or **scan** turns an array into the running totals of its elements. It looks inherently sequential, since each output depends on all the previous ones, yet it parallelises beautifully. More importantly, an enormous number of problems reduce to it: compacting arrays, allocating output space when each thread produces a variable number of results, sorting, building sparse matrices, solving recurrences, lexical analysis. Guy Blelloch called scan "the parallel equivalent of a for loop". After reduction, it's the second primitive every GPU programmer must master.

## 13.1 Definitions and uses

For an array x and an associative operator ⊕ with identity e:

- **Inclusive scan**: `yᵢ = x₀ ⊕ x₁ ⊕ … ⊕ xᵢ`
- **Exclusive scan**: `yᵢ = x₀ ⊕ … ⊕ xᵢ₋₁`, with `y₀ = e`. The exclusive scan of a set of counts is the list of **starting offsets**.

| x | 3 | 1 | 7 | 0 | 4 | 1 | 6 | 3 |
|---|---|---|---|---|---|---|---|---|
| inclusive | 3 | 4 | 11 | 11 | 15 | 16 | 22 | 25 |
| exclusive | 0 | 3 | 4 | 11 | 11 | 15 | 16 | 22 |

That last row is the key to its usefulness. If thread i needs to write `xᵢ` outputs into one shared array, the exclusive scan tells it exactly where to start, with no atomics and no conflicts, and the output order is deterministic. Examples:

- **Stream compaction**: flags (1 = keep) → exclusive scan → each kept element's output index.
- **Radix sort**: for each digit value, how many smaller keys come before.
- **Sparse matrix construction**: row lengths → row pointers (CSR format, Module 17).
- **Variable-length output**: each thread finds k triangles, intersections or tokens.
- **Recurrences**: `y[i] = a[i]·y[i−1] + b[i]` is a scan with a matrix operator.

:::quiz single
What is the exclusive scan (sum) of [2, 0, 5, 1]?
- [ ] [2, 2, 7, 8]
- [x] [0, 2, 2, 7]
- [ ] [0, 2, 7, 8]
- [ ] [2, 0, 5, 1]
> Each output is the sum of the elements strictly before it.
:::

:::quiz multi
Which problems are naturally solved with an exclusive scan?
- [x] Computing where each thread should write a variable number of outputs
- [x] Building CSR row pointers from row lengths
- [x] Stable stream compaction
- [ ] Finding the maximum of an array
> A maximum is a reduction; scan computes all the prefixes, not just the total.
:::

## 13.2 Parallel scan algorithms

**Hillis–Steele** (1986): at step d = 1, 2, 4, …, every element adds the element d positions to its left. After log₂ n steps each element holds its inclusive prefix. Span log₂ n, but **work n·log₂ n**, much more than the sequential n − 1. Fine within a warp (it's what the shuffle scan of §11.2 does), wasteful for large arrays.

**Blelloch** (1990): work-efficient, in two sweeps over a balanced tree:

1. **Up-sweep** (reduce): build partial sums in place, like a reduction tree; the last element ends up holding the total.
2. Set the last element to the identity (0).
3. **Down-sweep**: walk back down the tree; at each node, pass the node's value to the left child and (left child + node value) to the right child.

The result is the **exclusive** scan, with 2(n − 1) additions and 2·log₂ n steps.

```cuda
#include <cstdio>

// Blelloch exclusive scan of 2 * blockDim.x elements in shared memory (one block)
__global__ void blelloch(const int *in, int *out, int n) {
    extern __shared__ int t[];
    int tid = threadIdx.x;
    t[2 * tid] = in[2 * tid];
    t[2 * tid + 1] = in[2 * tid + 1];
    int offset = 1;
    for (int d = n / 2; d > 0; d /= 2) {          // up-sweep
        __syncthreads();
        if (tid < d) {
            int ai = offset * (2 * tid + 1) - 1, bi = offset * (2 * tid + 2) - 1;
            t[bi] += t[ai];
        }
        offset *= 2;
    }
    if (tid == 0) t[n - 1] = 0;                    // clear the root
    for (int d = 1; d < n; d *= 2) {               // down-sweep
        offset /= 2;
        __syncthreads();
        if (tid < d) {
            int ai = offset * (2 * tid + 1) - 1, bi = offset * (2 * tid + 2) - 1;
            int left = t[ai];
            t[ai] = t[bi];
            t[bi] += left;
        }
    }
    __syncthreads();
    out[2 * tid] = t[2 * tid];
    out[2 * tid + 1] = t[2 * tid + 1];
}

int main() {
    const int n = 8;
    int h[n] = {3, 1, 7, 0, 4, 1, 6, 3}, *in, *out;
    cudaMallocManaged(&in, n * sizeof(int));
    cudaMallocManaged(&out, n * sizeof(int));
    for (int i = 0; i < n; i++) in[i] = h[i];
    blelloch<<<1, n / 2, n * sizeof(int)>>>(in, out, n);
    cudaDeviceSynchronize();
    for (int i = 0; i < n; i++) printf("%d ", out[i]);
    printf("\n");
    cudaFree(in); cudaFree(out);
}
```

In practice, the fastest block scans combine levels just like reductions: each thread scans a few elements sequentially in registers, warps scan with shuffles, a single warp scans the warp totals, and every element adds its warp's offset.

:::quiz single
What is the total work (number of additions) of a Hillis–Steele scan of n elements?
- [ ] n − 1
- [ ] 2(n − 1)
- [x] About n·log₂ n
- [ ] log₂ n
> Every element participates at every one of the log₂ n steps.
:::

:::quiz multi
Which statements about the Blelloch scan are true?
- [x] It is work-efficient: O(n) additions
- [x] Its up-sweep is a reduction tree
- [x] It produces an exclusive scan
- [ ] It needs only one barrier
> It needs a barrier at every level of both sweeps.
:::

:::exercise A two-level block scan
Write `__device__ int block_inclusive_scan(int v, int *warp_totals)` for a block of up to 1024 threads (a multiple of 32), using `warp_totals` as 32 ints of shared memory. Each warp scans with `__shfl_up_sync`; lane 31 of each warp stores its warp's total; after a barrier, warp 0 scans the warp totals; after another barrier, each thread adds the inclusive total of all **previous** warps.
```cuda starter
__device__ int block_inclusive_scan(int v, int *warp_totals) {
    int lane = threadIdx.x % 32;
    for (int d = 1; d < 32; d *= 2) {
        int y = __shfl_up_sync(0xffffffff, v, d);
        if (lane >= d) v += y;
    }
    return v;
}

__global__ void scan_block(const int *in, int *out) {
    __shared__ int warp_totals[32];
    out[threadIdx.x] = block_inclusive_scan(in[threadIdx.x], warp_totals);
}
```
```cuda solution
__device__ int block_inclusive_scan(int v, int *warp_totals) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int d = 1; d < 32; d *= 2) {
        int y = __shfl_up_sync(0xffffffff, v, d);
        if (lane >= d) v += y;
    }
    if (lane == 31) warp_totals[warp] = v;
    __syncthreads();
    if (warp == 0) {
        int nwarps = blockDim.x / 32;
        int w = lane < nwarps ? warp_totals[lane] : 0;
        for (int d = 1; d < 32; d *= 2) {
            int y = __shfl_up_sync(0xffffffff, w, d);
            if (lane >= d) w += y;
        }
        if (lane < nwarps) warp_totals[lane] = w;
    }
    __syncthreads();
    if (warp > 0) v += warp_totals[warp - 1];
    return v;
}

__global__ void scan_block(const int *in, int *out) {
    __shared__ int warp_totals[32];
    out[threadIdx.x] = block_inclusive_scan(in[threadIdx.x], warp_totals);
}
```
```cuda tests
int main() {
    for (int B : {32, 96, 256, 1024}) {
        int *in, *out;
        cudaMallocManaged(&in, B * sizeof(int));
        cudaMallocManaged(&out, B * sizeof(int));
        for (int i = 0; i < B; i++) in[i] = (i * 13) % 7;
        scan_block<<<1, B>>>(in, out);
        CHECK_CUDA(cudaDeviceSynchronize());
        int s = 0, bad = 0;
        for (int i = 0; i < B; i++) { s += in[i]; bad += out[i] != s; }
        CHECK_INT(bad, 0);
        cudaFree(in); cudaFree(out);
    }
    return CM_DONE();
}
```
- **L2** Lane and warp numbers.
- **L3–L6** An inclusive scan within each warp (§11.2).
- **L7–L8** The last lane holds the warp's total; publish it, then wait so that all totals are visible.
- **L9–L17** The first warp scans the (at most 32) warp totals, turning them into inclusive running totals; lanes beyond the number of warps scan zeros and don't write.
- **L18** Wait until the scanned totals are written.
- **L19** Every thread in warp w adds the total of warps 0 … w−1. The starter stopped after the warp scan, so each warp restarted from zero.
:::

## 13.3 Scanning large arrays

A block scans at most a few thousand elements. For arrays of any size, the classic **scan-then-propagate** method uses three phases:

1. **Block scans**: each block scans its own chunk and writes its chunk's **total** to `block_sums[b]`.
2. **Scan the block sums** (recursively, if there are more block sums than one block can handle) to obtain each block's starting offset.
3. **Propagate**: each block adds its offset to every element of its chunk.

That reads and writes the data twice. Modern libraries (CUB's `DeviceScan`) use a **single-pass** algorithm called **decoupled look-back**: each block publishes its aggregate as soon as it knows it, and looks back at its predecessors' published values (flagged as "aggregate only" or "inclusive prefix") to find its own offset without waiting for a second kernel. It reads and writes each element once, the same traffic as a copy.

:::quiz single
In the three-phase scan, what does phase 2 compute?
- [ ] The final output
- [x] An exclusive scan of the block totals, giving each block's starting offset
- [ ] The maximum of each block
- [ ] A histogram
> Phase 3 then adds those offsets to every element.
:::

:::quiz multi
Why is a single-pass decoupled look-back scan faster than scan-then-propagate?
- [x] Each element is read and written only once
- [x] It needs one kernel launch instead of three or more
- [ ] It does fewer additions
- [ ] It avoids all synchronisation
> It still synchronises through flags in global memory, just without a kernel boundary.
:::

:::exercise Propagate the block offsets
Complete a large exclusive scan. The given `scan_chunks` exclusive-scans each 512-element chunk and writes each chunk's total to `sums`. Write the kernel `add_offsets(int *data, const int *offsets, int n)`, which adds `offsets[b]` to every element of chunk b, and the host function `void exclusive_scan(int *d, int n)`, which scans in place: scan the chunks, exclusive-scan `sums` (it's at most 512 long for the sizes tested, so one more `scan_chunks` call suffices), then add the offsets.
```cuda starter
constexpr int CH = 512;

__global__ void scan_chunks(int *data, int n, int *sums) {
    __shared__ int t[CH];
    int base = blockIdx.x * CH;
    for (int i = threadIdx.x; i < CH; i += blockDim.x) t[i] = base + i < n ? data[base + i] : 0;
    __syncthreads();
    if (threadIdx.x == 0) {
        int s = 0;
        for (int i = 0; i < CH; i++) { int v = t[i]; t[i] = s; s += v; }
        if (sums) sums[blockIdx.x] = s;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < CH; i += blockDim.x) if (base + i < n) data[base + i] = t[i];
}

__global__ void add_offsets(int *data, const int *offsets, int n) {
}

void exclusive_scan(int *d, int n) {
    int chunks = (n + CH - 1) / CH;
    scan_chunks<<<chunks, 128>>>(d, n, nullptr);
}
```
```cuda solution
constexpr int CH = 512;

__global__ void scan_chunks(int *data, int n, int *sums) {
    __shared__ int t[CH];
    int base = blockIdx.x * CH;
    for (int i = threadIdx.x; i < CH; i += blockDim.x) t[i] = base + i < n ? data[base + i] : 0;
    __syncthreads();
    if (threadIdx.x == 0) {
        int s = 0;
        for (int i = 0; i < CH; i++) { int v = t[i]; t[i] = s; s += v; }
        if (sums) sums[blockIdx.x] = s;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < CH; i += blockDim.x) if (base + i < n) data[base + i] = t[i];
}

__global__ void add_offsets(int *data, const int *offsets, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) data[i] += offsets[i / CH];
}

void exclusive_scan(int *d, int n) {
    if (n <= 0) return;
    int chunks = (n + CH - 1) / CH;
    int *sums;
    cudaMalloc(&sums, chunks * sizeof(int));
    scan_chunks<<<chunks, 128>>>(d, n, sums);
    scan_chunks<<<1, 128>>>(sums, chunks, nullptr);
    add_offsets<<<(n + 255) / 256, 256>>>(d, sums, n);
    cudaFree(sums);
}
```
```cuda tests
#include <vector>
int main() {
    for (int n : {1, 511, 512, 513, 100000, 262144}) {
        int *d;
        cudaMallocManaged(&d, n * sizeof(int));
        std::vector<int> h(n);
        for (int i = 0; i < n; i++) h[i] = d[i] = (i * 31) % 11;
        exclusive_scan(d, n);
        CHECK_CUDA(cudaDeviceSynchronize());
        int s = 0, bad = 0;
        for (int i = 0; i < n; i++) { bad += d[i] != s; s += h[i]; }
        CHECK_INT(bad, 0);
        cudaFree(d);
    }
    return CM_DONE();
}
```
- **L3–L15** The given chunk scan. It's deliberately simple (one thread scans sequentially after a coalesced load), so that the exercise focuses on the three-phase structure.
- **L17–L20** Phase 3: element i belongs to chunk `i / CH`, and gets that chunk's offset. One thread per element, fully coalesced.
- **L23** Nothing to do for an empty array.
- **L24–L26** Space for one total per chunk.
- **L27** Phase 1: scan each chunk and record its total.
- **L28** Phase 2: an exclusive scan of the totals gives each chunk's offset. With at most 512 chunks, one block suffices; beyond that you'd recurse.
- **L29–L30** Phase 3, then free the scratch space. The `cudaFree` doesn't need a synchronisation first: it waits for the device to finish using the memory. The starter only did phase 1, so every chunk restarted at zero.
:::

## 13.4 Compaction, partition and split

**Stream compaction** with scan, unlike the atomic version of §9.2, preserves order and is deterministic:

1. `flag[i] = keep(x[i]) ? 1 : 0`
2. `pos = exclusive_scan(flag)`
3. `if (flag[i]) out[pos[i]] = x[i]`; the output size is `pos[n−1] + flag[n−1]`.

**Partition** puts the kept elements first and the rest after them, both in their original order: the rejected elements go to `total_kept + (i − pos[i])`, since `i − pos[i]` counts the rejected elements before i.

The **split** used by radix sort is a partition on one bit of the key: keys with the bit equal to 0 first, then keys with 1, each group in its original order. Repeating a stable split for bits 0, 1, …, 31 sorts 32-bit keys (least-significant-digit radix sort). That's the module project.

:::quiz single
In scan-based compaction, how large is the output?
- [ ] `pos[n−1]`
- [x] `pos[n−1] + flag[n−1]`
- [ ] n
- [ ] The number of threads
> The exclusive scan doesn't include the last element's own flag.
:::

:::quiz multi
What advantages does scan-based compaction have over an atomic counter?
- [x] The output preserves the input order
- [x] The result is deterministic
- [x] There's no contended atomic
- [ ] It needs only one pass over the data
> It needs a pass for flags and scan, and one for the scatter (they can be fused).
:::

:::exercise The scatter of a stable compaction
`pos` holds the exclusive scan of `flag` (1 = keep). Write `__global__ void scatter_partition(const int *x, const int *flag, const int *pos, int n, int *out)`, which **partitions** the array: kept elements go to `out[pos[i]]` in order, and rejected elements go after all kept ones, also in order. The total number of kept elements is `pos[n−1] + flag[n−1]`.
```cuda starter
__global__ void scatter_partition(const int *x, const int *flag, const int *pos, int n, int *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (flag[i]) out[pos[i]] = x[i];
    else out[i] = x[i];
}
```
```cuda solution
__global__ void scatter_partition(const int *x, const int *flag, const int *pos, int n, int *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int kept_total = pos[n - 1] + flag[n - 1];
    if (flag[i]) out[pos[i]] = x[i];
    else out[kept_total + (i - pos[i])] = x[i];
}
```
```cuda tests
#include <vector>
int main() {
    const int n = 3000;
    int *x, *flag, *pos, *out;
    cudaMallocManaged(&x, n * sizeof(int)); cudaMallocManaged(&flag, n * sizeof(int));
    cudaMallocManaged(&pos, n * sizeof(int)); cudaMallocManaged(&out, n * sizeof(int));
    std::vector<int> want_kept, want_rest;
    int s = 0;
    for (int i = 0; i < n; i++) {
        x[i] = i;
        flag[i] = ((i * 7) % 10) < 3;
        pos[i] = s; s += flag[i];
        (flag[i] ? want_kept : want_rest).push_back(i);
    }
    scatter_partition<<<(n + 255) / 256, 256>>>(x, flag, pos, n, out);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<int> want = want_kept;
    want.insert(want.end(), want_rest.begin(), want_rest.end());
    int bad = 0;
    for (int i = 0; i < n; i++) bad += out[i] != want[i];
    CHECK_INT(bad, 0);
    cudaFree(x); cudaFree(flag); cudaFree(pos); cudaFree(out);
    return CM_DONE();
}
```
- **L4** The number of kept elements: the exclusive scan's last value plus the last flag.
- **L5** Kept elements go to their scanned position.
- **L6** For a rejected element, `i − pos[i]` is the number of rejected elements before it (all elements before it, minus the kept ones), so it lands after all kept elements, in its original order. The starter wrote rejected elements to `out[i]`, colliding with kept elements' slots and leaving gaps. This exact computation, applied to one bit of the key, is the radix-sort split.
:::

:::exercise Segmented scan within a warp
A **segmented** scan restarts at the beginning of each segment, marked by a head flag. Write `__device__ int warp_segmented_scan(int v, bool head)`: an inclusive sum scan over the 32 lanes of a warp that doesn't add values across segment boundaries. Use the standard trick: also scan the head flags as "has this lane seen a head within distance d?", and only add a neighbour's value if no head lies strictly between, i.e. the current lane's segment flag is not yet set.
```cuda starter
__device__ int warp_segmented_scan(int v, bool head) {
    int lane = threadIdx.x % 32;
    for (int d = 1; d < 32; d *= 2) {
        int y = __shfl_up_sync(0xffffffff, v, d);
        if (lane >= d) v += y;
    }
    return v;
}
```
```cuda solution
__device__ int warp_segmented_scan(int v, bool head) {
    int lane = threadIdx.x % 32;
    int f = head ? 1 : 0;
    for (int d = 1; d < 32; d *= 2) {
        int y = __shfl_up_sync(0xffffffff, v, d);
        int g = __shfl_up_sync(0xffffffff, f, d);
        if (lane >= d) {
            if (!f) v += y;
            f |= g;
        }
    }
    return v;
}
```
```cuda tests
__global__ void seg_k(const int *in, const int *heads, int *out) {
    out[threadIdx.x] = warp_segmented_scan(in[threadIdx.x], heads[threadIdx.x] != 0);
}
int main() {
    int *in, *heads, *out;
    cudaMallocManaged(&in, 64 * sizeof(int));
    cudaMallocManaged(&heads, 64 * sizeof(int));
    cudaMallocManaged(&out, 64 * sizeof(int));
    for (int i = 0; i < 64; i++) { in[i] = 1 + i % 3; heads[i] = (i % 32 == 0) || i == 5 || i == 6 || i == 20 || i == 45; }
    seg_k<<<1, 64>>>(in, heads, out);
    CHECK_CUDA(cudaDeviceSynchronize());
    int bad = 0, s = 0;
    for (int i = 0; i < 64; i++) {
        if (heads[i]) s = 0;
        s += in[i];
        bad += out[i] != s;
    }
    CHECK_INT(bad, 0);
    CHECK_INT(out[5], in[5]);                 // a segment of length one
    cudaFree(in); cudaFree(heads); cudaFree(out);
    return CM_DONE();
}
```
- **L3** `f` means "a segment head lies between my segment's start and me, inclusive" — initially, whether I am a head.
- **L4–L11** The Hillis–Steele scan of pairs (value, flag), with the combine rule: if I've already reached my segment's head (`f` set), values from further left belong to another segment, so I don't add them; either way, I inherit the neighbour's flag (`f |= g`), because a head anywhere in the range I've now covered bounds my segment. Both shuffles are executed by every lane, as the full mask requires. The starter ignored the heads altogether.
- This (value, flag) operator is associative, so it can be used in any scan algorithm, including block-wide and device-wide ones. Segmented scans process many small, variable-length sequences in one launch: per-row operations on sparse matrices, per-sentence operations on batches of text.
:::

## 13.5 Libraries

CUB provides every variant:

```cuda norun
cub::DeviceScan::ExclusiveSum(tmp, tmp_bytes, d_in, d_out, n);                 // scans
cub::DeviceScan::InclusiveScan(tmp, tmp_bytes, d_in, d_out, cub::Max(), n);
cub::DeviceSelect::Flagged(tmp, tmp_bytes, d_in, d_flags, d_out, d_num, n);    // compaction
cub::DevicePartition::If(tmp, tmp_bytes, d_in, d_out, d_num, n, pred);
cub::DeviceRadixSort::SortKeys(tmp, tmp_bytes, d_keys_in, d_keys_out, n);      // sorting
cub::BlockScan<int, 256>(temp).ExclusiveSum(v, v);                             // inside a kernel
```

Thrust's `thrust::exclusive_scan`, `thrust::copy_if`, `thrust::partition` and `thrust::sort` call these. They implement decoupled look-back and are close to memory-bandwidth speed.

:::quiz single
Which CUB call performs stream compaction with a flag array?
- [ ] `cub::DeviceReduce::Sum`
- [x] `cub::DeviceSelect::Flagged`
- [ ] `cub::DeviceScan::InclusiveSum`
- [ ] `cub::BlockLoad`
> DeviceSelect also offers `If` (with a predicate) and `Unique`.
:::

:::quiz multi
Which statements about scan libraries are true?
- [x] CUB's DeviceScan uses a single-pass decoupled look-back algorithm
- [x] Thrust's scan and copy_if are built on CUB
- [ ] Library scans only support addition
- [x] Block-level primitives like `cub::BlockScan` can be used inside your own kernels
> Any associative operator can be supplied.
:::

## Module project: radix sort from scratch

**Goal.** Sort 2²⁰ random 32-bit unsigned keys with a **least-significant-bit radix sort** built only from this module's pieces. Each of the 32 passes performs a stable split on one bit:

1. `flags[i] = 1` if bit b of key i is **0**;
2. an exclusive scan of the flags (the three-phase scan from §13.3, with a block-level shuffle scan from §13.2 as the chunk scan);
3. the partition scatter from §13.4: 0-bit keys to `pos[i]`, 1-bit keys to `zeros + i − pos[i]`, into a second buffer;
4. swap the buffers.

Because each split is stable, after the pass for bit b the keys are sorted by their lowest b + 1 bits, and after 32 passes they're fully sorted. Verify against `std::sort`, and time the GPU sort against the CPU sort.

:::answer Full solution with line-by-line explanation
```cuda gpu
#include <cstdio>
#include <vector>
#include <algorithm>
#include <chrono>
#include <utility>

constexpr int B = 512;

__device__ int block_exclusive_scan(int v, int *warp_totals) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int x = v;
    for (int d = 1; d < 32; d *= 2) {
        int y = __shfl_up_sync(0xffffffff, x, d);
        if (lane >= d) x += y;
    }
    if (lane == 31) warp_totals[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = lane < B / 32 ? warp_totals[lane] : 0;
        for (int d = 1; d < 32; d *= 2) {
            int y = __shfl_up_sync(0xffffffff, w, d);
            if (lane >= d) w += y;
        }
        warp_totals[lane] = w;
    }
    __syncthreads();
    int offset = warp > 0 ? warp_totals[warp - 1] : 0;
    return offset + x - v;
}

__global__ void flag_and_scan(const unsigned *keys, int n, int bit, int *pos, int *block_sums) {
    __shared__ int warp_totals[32];
    int i = blockIdx.x * B + threadIdx.x;
    int f = (i < n && !((keys[i] >> bit) & 1u)) ? 1 : 0;
    int e = block_exclusive_scan(f, warp_totals);
    if (i < n) pos[i] = e;
    if (threadIdx.x == B - 1) block_sums[blockIdx.x] = e + f;
}

__global__ void scan_sums(int *sums, int m, int *total) {
    __shared__ int warp_totals[32];
    __shared__ int carry;
    if (threadIdx.x == 0) carry = 0;
    __syncthreads();
    for (int base = 0; base < m; base += B) {
        int i = base + threadIdx.x;
        int v = i < m ? sums[i] : 0;
        int e = block_exclusive_scan(v, warp_totals);
        if (i < m) sums[i] = carry + e;
        __syncthreads();
        if (threadIdx.x == B - 1) carry += e + v;
        __syncthreads();
    }
    if (threadIdx.x == 0) *total = carry;
}

__global__ void split_scatter(const unsigned *in, unsigned *out, const int *pos, const int *offsets,
                              const int *zeros, int n, int bit) {
    int i = blockIdx.x * B + threadIdx.x;
    if (i >= n) return;
    unsigned k = in[i];
    int p = pos[i] + offsets[blockIdx.x];
    int dst = ((k >> bit) & 1u) ? *zeros + (i - p) : p;
    out[dst] = k;
}

void radix_sort(unsigned *d_keys, unsigned *d_tmp, int n) {
    int blocks = (n + B - 1) / B;
    int *pos, *sums, *zeros;
    cudaMalloc(&pos, n * sizeof(int));
    cudaMalloc(&sums, blocks * sizeof(int));
    cudaMalloc(&zeros, sizeof(int));
    for (int bit = 0; bit < 32; bit++) {
        flag_and_scan<<<blocks, B>>>(d_keys, n, bit, pos, sums);
        scan_sums<<<1, B>>>(sums, blocks, zeros);
        split_scatter<<<blocks, B>>>(d_keys, d_tmp, pos, sums, zeros, n, bit);
        std::swap(d_keys, d_tmp);
    }
    cudaFree(pos); cudaFree(sums); cudaFree(zeros);
}

int main() {
    const int n = 1 << 20;
    std::vector<unsigned> h(n);
    unsigned s = 12345;
    for (unsigned &k : h) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; k = s; }
    unsigned *d_keys, *d_tmp;
    cudaMalloc(&d_keys, n * sizeof(unsigned));
    cudaMalloc(&d_tmp, n * sizeof(unsigned));
    cudaMemcpy(d_keys, h.data(), n * sizeof(unsigned), cudaMemcpyHostToDevice);

    radix_sort(d_keys, d_tmp, n);                                   // warm-up run
    cudaMemcpy(d_keys, h.data(), n * sizeof(unsigned), cudaMemcpyHostToDevice);
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a);
    radix_sort(d_keys, d_tmp, n);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float gpu_ms;
    cudaEventElapsedTime(&gpu_ms, a, b);

    std::vector<unsigned> got(n), ref = h;
    cudaMemcpy(got.data(), d_keys, n * sizeof(unsigned), cudaMemcpyDeviceToHost);
    auto t0 = std::chrono::steady_clock::now();
    std::sort(ref.begin(), ref.end());
    double cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    bool ok = got == ref;
    printf("sorted %d keys: %s\n", n, ok ? "matches std::sort" : "WRONG");
    printf("first keys: %u %u %u ... last: %u\n", got[0], got[1], got[2], got[n - 1]);
    printf("GPU radix sort (32 one-bit passes): %.2f ms = %.0f Mkeys/s\n", gpu_ms, n / gpu_ms / 1e3);
    printf("CPU std::sort:                      %.2f ms\n", cpu_ms);
    cudaFree(d_keys); cudaFree(d_tmp);
    return ok ? 0 : 1;
}
```
- **L1–L5** Headers.
- **L7** 512 threads per block, one key per thread.
- **L9–L29** A block-wide **exclusive** scan built from shuffle scans (as in the exercise), returning the inclusive result minus the thread's own value.
- **L31–L38** Phase 1 of each pass: flag the keys whose current bit is 0, scan the flags within the block, store each key's local position, and let the last thread record the block's count of zeros.
- **L40–L55** Phase 2: one block scans the 2048 block counts in chunks of 512, carrying the running total between chunks, so it works for any number of blocks. The final total is the number of zero-bit keys in the whole array.
- **L57–L65** Phase 3, fused with the scatter: a key's global position among the zero-bit keys is its local position plus its block's offset. A zero-bit key goes there; a one-bit key goes after all zero-bit keys, at `zeros + i − p` (the number of one-bit keys before it).
- **L67–L80** The sort: 32 passes of three kernels, ping-ponging between the two key buffers. After an even number of swaps, the sorted keys end up back in the original buffer. The scratch arrays are freed at the end.
- **L83–L86** A million random keys from a xorshift generator.
- **L87–L90** Device buffers and upload.
- **L92–L101** A warm-up sort (the first run pays one-time costs such as loading the kernels), a fresh upload, then the timed sort. The timing includes the scratch allocations inside `radix_sort`.
- **L103–L107** Copy back, and time `std::sort` on the CPU for comparison.
- **L109–L115** Verify and report.

On the Tesla T4 behind the browser runner, a run printed:

```text
sorted 1048576 keys: matches std::sort
first keys: 1033 1695 3002 ... last: 4294960826
GPU radix sort (32 one-bit passes): 3.64 ms = 288 Mkeys/s
CPU std::sort:                      88.90 ms
```

A sort built from nothing but scans and a scatter is 24× faster than `std::sort` on the server's CPU. Each pass reads every key twice, writes and re-reads its position, and scatters it: about 20 bytes per key per pass, or 32 × 20 B × 1 M ≈ 670 MB in total. That's roughly 185 GB/s, close to 60% of the T4's bandwidth, although the scattered writes are far from coalesced. Production radix sorts (CUB's `DeviceRadixSort`) are several times faster still: they process **8 bits per pass** (4 passes instead of 32) with per-block histograms, and use decoupled look-back to avoid the separate scan kernel. Module 14 builds the multi-bit version.
:::
