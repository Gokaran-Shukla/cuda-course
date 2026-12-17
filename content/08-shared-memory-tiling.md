---
title: Shared Memory, Tiling and Bank Conflicts
part: Part II · The GPU Execution and Memory Model ★
focus: ★★★ Core
time: 14 h
summary: The programmer-managed scratchpad on every SM, and the single most important tool for turning memory-bound kernels into fast ones. Declaring static and dynamic shared memory; its lifetime and scope; __syncthreads and the two classic races it prevents; staging and halo regions for stencils; the tiled transpose that makes both reads and writes coalesced; the 32 banks, conflicts, broadcasts and the padding trick; tiling for data reuse, previewing matrix multiplication; per-block privatisation (shared-memory histograms); and configuring large dynamic allocations. Project: a 2-D Gaussian blur with shared-memory tiles and halos, verified against the CPU and timed against a naive kernel.
---

Global memory is slow and the caches are small and automatic. **Shared memory** is a few dozen kilobytes per SM that *you* control, about as fast as L1. Threads of a block use it to share data, to reuse data loaded once from global memory, and to reorder accesses so that global traffic coalesces. Nearly every fast kernel in Part III is built on it.

## 8.1 Declaring and using shared memory

```cuda norun
__global__ void k(...) {
    __shared__ float tile[256];          // static: size fixed at compile time
    extern __shared__ float dyn[];       // dynamic: size given at launch
    ...
}
k<<<grid, block, bytes_of_dyn>>>(...);   // third launch parameter = dynamic shared bytes
```

The rules:

- **One copy per block.** Every block gets its own `tile`; threads of the same block see the same array, and threads of other blocks can't see it at all.
- **Lifetime = the block.** Contents are undefined at block start and lost when it ends. Data that must survive goes to global memory.
- **Capacity.** 48 KB per block by default; up to 64 KB on a T4 and 99–227 KB on newer GPUs by opting in (§8.5). The amount per block limits how many blocks fit on an SM (§6.5).
- **Synchronisation.** `__syncthreads()` is a barrier for all threads of the block: no thread continues until all have arrived, and all shared- and global-memory writes before the barrier are visible to all threads of the block after it. Every thread of the block must reach the same `__syncthreads()`. Putting one inside a branch that only some threads take is undefined behaviour, typically a hang.

The pattern behind almost every shared-memory kernel:

1. **Load** cooperatively: each thread copies part of the input from global to shared memory, coalesced.
2. `__syncthreads()`, so the whole tile is ready.
3. **Compute** from shared memory, where threads read each other's data.
4. `__syncthreads()` again before overwriting the tile, if it's reused in a loop.

Two classic races these barriers prevent:

- **Read-after-write**: a thread reads `tile[j]` before thread j has written it. That's the first barrier's job.
- **Write-after-read**: in a loop, a fast thread loads the next tile while slow threads still read the current one. That's the second barrier's job.

:::quiz single
Two blocks both declare `__shared__ float s[256]`. What happens when block 0 writes `s[5] = 1`?
- [ ] Block 1 sees the value after `__syncthreads()`
- [x] Only block 0's copy changes; block 1 has its own array
- [ ] It's a race between the blocks
- [ ] The write goes to global memory
> Shared memory is private to each block.
:::

:::quiz multi
Which statements about `__syncthreads()` are true?
- [x] It waits until every thread of the block reaches it
- [x] It makes shared-memory writes before it visible to the block's threads after it
- [ ] It synchronises all blocks of the grid
- [x] Calling it inside `if (threadIdx.x < 16)` in a 256-thread block is undefined behaviour
> Grid-wide synchronisation needs separate kernels or cooperative launches.
:::

:::exercise The missing barrier
`block_reverse` reverses each block's segment of the array in place: thread t of a block writes the element that thread `blockDim.x − 1 − t` read. It stages the segment in shared memory, but a barrier is missing, so threads read slots that haven't been written yet. Fix it. (Assume `n` is a multiple of the block size.)
```cuda starter
__global__ void block_reverse(int *a) {
    extern __shared__ int s[];
    int t = threadIdx.x;
    int base = blockIdx.x * blockDim.x;
    s[t] = a[base + t];
    a[base + t] = s[blockDim.x - 1 - t];
}
```
```cuda solution
__global__ void block_reverse(int *a) {
    extern __shared__ int s[];
    int t = threadIdx.x;
    int base = blockIdx.x * blockDim.x;
    s[t] = a[base + t];
    __syncthreads();
    a[base + t] = s[blockDim.x - 1 - t];
}
```
```cuda tests
int main() {
    const int B = 128, n = 4 * B;
    int *a;
    cudaMallocManaged(&a, n * sizeof(int));
    for (int i = 0; i < n; i++) a[i] = i;
    block_reverse<<<n / B, B, B * sizeof(int)>>>(a);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_INT(a[0], B - 1);
    CHECK_INT(a[B - 1], 0);
    CHECK_INT(a[B], 2 * B - 1);
    int bad = 0;
    for (int i = 0; i < n; i++) bad += a[i] != (i / B) * B + (B - 1 - i % B);
    CHECK_INT(bad, 0);
    cudaFree(a);
    return CM_DONE();
}
```
- **L2** Dynamic shared memory, sized by the launch's third parameter (`B * sizeof(int)`).
- **L5** Each thread stages its own element, a coalesced read.
- **L6** The barrier: no thread may read `s` until every thread of the block has written its slot. Without it, thread 0 can read `s[B−1]` before thread B−1 has stored anything. On a real GPU the result depends on warp scheduling: often right for the first warp, garbage elsewhere, and different between runs. That's the worst kind of bug.
- **L7** Read the mirrored slot and write back, again coalesced. Because the data went through shared memory, both global accesses stay unit-stride even though the permutation reverses the order.
:::

## 8.2 Stencils and halos

A **stencil** computes each output from a neighbourhood of inputs, e.g. a 1-D smoothing filter of radius R: `out[i] = Σ_{k=−R..R} w[k]·in[i+k]`. Without shared memory, each input element is read from global memory 2R + 1 times (by 2R + 1 threads). With it, a block loads its tile **plus R extra elements on each side (the halo)** once, then all threads read their neighbourhoods from shared memory.

<svg viewBox="0 0 700 120" class="figure" role="img" aria-label="A tile with halo cells on each side">
<g font-size="12" fill="currentColor">
<rect x="20" y="30" width="90" height="40" fill="#f5a623" fill-opacity=".35" stroke="#f5a623"/><text x="38" y="55">left halo (R)</text>
<rect x="110" y="30" width="480" height="40" fill="#76b900" fill-opacity=".25" stroke="#76b900"/><text x="270" y="55">blockDim.x elements: one per thread</text>
<rect x="590" y="30" width="90" height="40" fill="#f5a623" fill-opacity=".35" stroke="#f5a623"/><text x="600" y="55">right halo (R)</text>
<text x="20" y="20">shared memory tile: blockDim.x + 2R elements</text>
<text x="110" y="95">thread t computes out[base + t] from tile[t .. t + 2R]</text>
</g>
</svg>

```cuda
#include <cstdio>
#include <cmath>

constexpr int R = 3, B = 256;

__global__ void smooth(const float *in, float *out, int n) {
    __shared__ float tile[B + 2 * R];
    int g = blockIdx.x * B + threadIdx.x;              // global index
    int l = threadIdx.x + R;                           // index in the tile
    tile[l] = in[min(g, n - 1)];                       // clamp at the right edge
    if (threadIdx.x < R) {                             // the first R threads also load the halos
        tile[l - R] = in[max(g - R, 0)];
        tile[l + B] = in[min(g + B, n - 1)];
    }
    __syncthreads();
    if (g < n) {
        float s = 0.0f;
        for (int k = -R; k <= R; k++) s += tile[l + k];
        out[g] = s / (2 * R + 1);
    }
}

int main() {
    const int n = 1000;
    float *in, *out;
    cudaMallocManaged(&in, n * sizeof(float));
    cudaMallocManaged(&out, n * sizeof(float));
    for (int i = 0; i < n; i++) in[i] = (i % 2) ? 1.0f : 0.0f;
    smooth<<<(n + B - 1) / B, B>>>(in, out, n);
    cudaDeviceSynchronize();
    double worst = 0;
    for (int i = 0; i < n; i++) {
        double s = 0;
        for (int k = -R; k <= R; k++) s += in[std::min(std::max(i + k, 0), n - 1)];
        worst = std::fmax(worst, std::fabs(s / (2 * R + 1) - out[i]));
    }
    printf("out[500] = %.4f, max error vs CPU = %.1e\n", out[500], worst);
    cudaFree(in); cudaFree(out);
}
```

Notice the boundary handling: clamping the index (replicating the edge value) keeps every thread loading something, so all threads reach the barrier. Threads past the end still help load, then skip the store.

:::quiz single
A 1-D stencil of radius 4 uses 256-thread blocks with a shared tile. How many elements does each block load?
- [ ] 256
- [x] 264
- [ ] 260
- [ ] 2304
> 256 plus a halo of 4 on each side.
:::

:::quiz multi
Why must out-of-range threads in `smooth` still execute the loads and the barrier?
- [x] `__syncthreads()` must be reached by every thread of the block
- [x] Their tile slots are part of other threads' neighbourhoods
- [ ] Threads can't return early from kernels
- [ ] To make the output array longer
> An early `return` before the barrier would make the barrier undefined behaviour.
:::

:::exercise A stencil with a halo
Write a 1-D **derivative** stencil with shared memory: `d[i] = (in[i+1] − in[i−1]) / 2` for `0 < i < n−1`, with one-sided differences at the ends: `d[0] = in[1] − in[0]` and `d[n−1] = in[n−1] − in[n−2]`. Use blocks of `BS = 128` threads and a tile of `BS + 2` elements (halo radius 1).
```cuda starter
constexpr int BS = 128;

__global__ void deriv(const float *in, float *d, int n) {
    __shared__ float t[BS + 2];
    int g = blockIdx.x * BS + threadIdx.x;
    int l = threadIdx.x + 1;
    t[l] = in[min(g, n - 1)];
    __syncthreads();
    if (g < n) d[g] = (t[l + 1] - t[l - 1]) / 2;
}
```
```cuda solution
constexpr int BS = 128;

__global__ void deriv(const float *in, float *d, int n) {
    __shared__ float t[BS + 2];
    int g = blockIdx.x * BS + threadIdx.x;
    int l = threadIdx.x + 1;
    t[l] = in[min(g, n - 1)];
    if (threadIdx.x == 0) t[0] = in[max(g - 1, 0)];
    if (threadIdx.x == BS - 1) t[BS + 1] = in[min(g + 1, n - 1)];
    __syncthreads();
    if (g >= n) return;
    if (g == 0) d[g] = t[l + 1] - t[l];
    else if (g == n - 1) d[g] = t[l] - t[l - 1];
    else d[g] = (t[l + 1] - t[l - 1]) / 2;
}
```
```cuda tests
int main() {
    for (int n : {2, 128, 129, 1000}) {
        float *in, *d;
        cudaMallocManaged(&in, n * sizeof(float));
        cudaMallocManaged(&d, n * sizeof(float));
        for (int i = 0; i < n; i++) in[i] = 0.5f * i * i;          // derivative = i
        deriv<<<(n + BS - 1) / BS, BS>>>(in, d, n);
        CHECK_CUDA(cudaDeviceSynchronize());
        int bad = 0;
        for (int i = 1; i < n - 1; i++) bad += fabsf(d[i] - i) > 1e-3f * (1 + i);
        CHECK_INT(bad, 0);
        CHECK_DBL(d[0], 0.5, 1e-6);
        CHECK_DBL(d[n - 1], in[n - 1] - in[n - 2], 1e-3);
        cudaFree(in); cudaFree(d);
    }
    return CM_DONE();
}
```
- **L4–L7** The tile with one halo cell at each end. Each thread loads its own element, clamped so that threads past the end still load something.
- **L8–L9** Thread 0 loads the left halo and the last thread the right halo, both clamped at the array ends. The starter never filled `t[0]` and `t[BS+1]`, so the first and last thread of every block read garbage: block-boundary bugs that only multi-block tests catch.
- **L10** All loads before any reads.
- **L11–L14** Threads past the end leave *after* the barrier (that's allowed). The two array ends use one-sided differences, everything else the central difference.
:::

## 8.3 Banks and bank conflicts

Shared memory is split into **32 banks**, each 4 bytes wide. Consecutive 4-byte words go to consecutive banks: word `w` lives in bank `w mod 32`. Each bank serves one word per cycle, so a warp's request completes in one pass if its 32 lanes hit 32 different banks.

- If several lanes access **different words in the same bank**, they're served one after another: an **n-way bank conflict** takes n passes.
- If several lanes access **the same word**, it's **broadcast** at no extra cost.

| Access by lane l (4-byte words) | Banks hit | Cost |
|---|---|---|
| `s[l]` | 32 different | 1 pass |
| `s[2 * l]` | 16 banks, 2 words each | 2-way conflict |
| `s[32 * l]` (a column of a 32-wide tile) | all in bank 0 | 32-way conflict |
| `s[0]` | one word | broadcast, 1 pass |
| `s[33 * l]` (column of a padded 33-wide tile) | 32 different | 1 pass |

The last row is the **padding trick**: declaring `tile[32][33]` instead of `tile[32][32]` shifts each row by one bank, so walking down a column hits every bank once.

:::widget banks
:::

:::quiz single
A warp reads column `tx` of `__shared__ float t[32][32]` as `t[lane][tx]`. What happens?
- [ ] One pass, all banks different
- [x] A 32-way bank conflict: every lane hits the same bank
- [ ] A broadcast
- [ ] A 2-way conflict
> Row stride 32 words ≡ 0 mod 32: every element of a column sits in the same bank.
:::

:::quiz multi
Which accesses by a warp are conflict-free (for 4-byte elements)?
- [x] `s[lane]`
- [x] `s[lane * 33]`
- [x] `s[7]` (all lanes the same word)
- [ ] `s[lane * 16]`
> With stride 16, the 32 lanes hit only banks 0 and 16, sixteen different words in each: a 16-way conflict. Odd strides and broadcasts are free.
:::

:::exercise Measure a conflict
Write `int conflict_ways(int stride, int elem_words)`: lane `l` (0–31) of a warp accesses the shared-memory element at index `l * stride`, where each element is `elem_words` 4-byte words wide (1 for `float`, 2 for `double`). Return the worst number of **distinct words** that any single bank must serve, which is the number of passes. Lanes accessing the same word count once (broadcast). An 8-byte element touches two consecutive words, both of which count.
```cuda starter
int conflict_ways(int stride, int elem_words) {
    return 1;
}
```
```cuda solution
#include <map>
#include <set>

int conflict_ways(int stride, int elem_words) {
    std::map<int, std::set<long long>> bank_words;
    for (int l = 0; l < 32; l++) {
        long long first = (long long)l * stride * elem_words;
        for (int w = 0; w < elem_words; w++) {
            long long word = first + w;
            bank_words[(int)(word % 32)].insert(word);
        }
    }
    int worst = 0;
    for (auto &kv : bank_words) worst = std::max(worst, (int)kv.second.size());
    return worst;
}
```
```cuda tests
int main() {
    CHECK_INT(conflict_ways(1, 1), 1);
    CHECK_INT(conflict_ways(2, 1), 2);
    CHECK_INT(conflict_ways(32, 1), 32);
    CHECK_INT(conflict_ways(33, 1), 1);
    CHECK_INT(conflict_ways(0, 1), 1);         // broadcast
    CHECK_INT(conflict_ways(3, 1), 1);         // odd strides are conflict-free
    CHECK_INT(conflict_ways(1, 2), 2);         // 32 doubles = 64 words: two passes
    CHECK_INT(conflict_ways(16, 1), 16);
    return CM_DONE();
}
```
- **L5** For each bank, the set of distinct words requested from it.
- **L6–L12** Each lane's element covers `elem_words` consecutive words starting at `l · stride · elem_words`. Every word goes into its bank's set, and duplicates collapse, which is the broadcast rule.
- **L13–L15** The number of passes is the busiest bank's count. Odd strides are coprime with 32, so they always hit 32 distinct banks: that's why padding by one works. 32 doubles are 256 bytes and need at least two passes however they're arranged; the hardware does that without further penalty, so stride-1 doubles are "conflict-free" in practice.
:::

## 8.4 The tiled transpose

Module 7 left the transpose with either strided reads or strided writes. The shared-memory version uses a 32 × 32 tile per block:

1. Read a tile of `in` **row by row** (coalesced) into `tile[ty][tx]`.
2. `__syncthreads()`.
3. Write the tile out **row by row** (coalesced) to the transposed position, reading `tile[tx][ty]`, i.e. down a column of the tile.

Step 3 reads a column of shared memory. With `tile[32][32]` that's the 32-way conflict from §8.3; with `tile[32][33]` it's conflict-free. Blocks of 32 × 8 threads each handle four rows of the tile, a common trick that gives each thread more work.

```cuda
#include <cstdio>

constexpr int TILE = 32, ROWS = 8;

__global__ void transpose_tiled(const float *in, float *out, int rows, int cols) {
    __shared__ float tile[TILE][TILE + 1];                    // +1: no bank conflicts
    int x = blockIdx.x * TILE + threadIdx.x;                  // column in `in`
    int y = blockIdx.y * TILE + threadIdx.y;                  // row in `in`
    for (int j = 0; j < TILE; j += ROWS)
        if (x < cols && y + j < rows) tile[threadIdx.y + j][threadIdx.x] = in[(y + j) * cols + x];
    __syncthreads();
    x = blockIdx.y * TILE + threadIdx.x;                      // column in `out` (= row in `in`)
    y = blockIdx.x * TILE + threadIdx.y;                      // row in `out`
    for (int j = 0; j < TILE; j += ROWS)
        if (x < rows && y + j < cols) out[(y + j) * rows + x] = tile[threadIdx.x][threadIdx.y + j];
}

int main() {
    const int rows = 100, cols = 70;
    float *in, *out;
    cudaMallocManaged(&in, rows * cols * sizeof(float));
    cudaMallocManaged(&out, rows * cols * sizeof(float));
    for (int i = 0; i < rows * cols; i++) in[i] = i;
    dim3 block(TILE, ROWS), grid((cols + TILE - 1) / TILE, (rows + TILE - 1) / TILE);
    transpose_tiled<<<grid, block>>>(in, out, rows, cols);
    cudaDeviceSynchronize();
    int bad = 0;
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++) bad += out[c * rows + r] != in[r * cols + c];
    printf("%d mismatches; out[1] = %.0f (expected %d)\n", bad, out[1], cols);
    cudaFree(in); cudaFree(out);
}
```

The tiled version moves data at close to the speed of a plain copy: both global accesses are coalesced and the shared-memory traffic is conflict-free. Without the padding, the column reads serialise 32-fold and much of the gain is lost. Time all three versions on the T4 with the playground to see it.

:::quiz single
In `transpose_tiled`, which access would cause bank conflicts without the `+ 1` padding?
- [ ] The global read of `in`
- [ ] The write `tile[threadIdx.y + j][threadIdx.x]`
- [x] The read `tile[threadIdx.x][threadIdx.y + j]`
- [ ] The global write of `out`
> Consecutive lanes (`threadIdx.x`) walk down a column of the tile.
:::

:::quiz multi
Why does the tiled transpose need a `__syncthreads()` between the two loops?
- [x] A thread writes out elements that other threads loaded
- [x] All loads of the tile must complete before any thread reads it
- [ ] To make the global writes coalesced
- [ ] Because the block has more than 32 threads
> Coalescing comes from the indexing; the barrier is about correctness.
:::

:::exercise Pad the tile
The tiled transpose below is correct but declares `tile[TILE][TILE]`. Fix it to avoid bank conflicts, **and** fix the bug in its second phase: it computes the output coordinates without swapping the block indices, which breaks non-square grids. The test transposes a 64 × 96 matrix.
```cuda starter
constexpr int TILE = 32, ROWS = 8;

__global__ void transpose(const float *in, float *out, int rows, int cols) {
    __shared__ float tile[TILE][TILE];
    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += ROWS)
        if (x < cols && y + j < rows) tile[threadIdx.y + j][threadIdx.x] = in[(y + j) * cols + x];
    __syncthreads();
    x = blockIdx.x * TILE + threadIdx.x;
    y = blockIdx.y * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += ROWS)
        if (x < rows && y + j < cols) out[(y + j) * rows + x] = tile[threadIdx.x][threadIdx.y + j];
}
```
```cuda solution
constexpr int TILE = 32, ROWS = 8;

__global__ void transpose(const float *in, float *out, int rows, int cols) {
    __shared__ float tile[TILE][TILE + 1];
    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += ROWS)
        if (x < cols && y + j < rows) tile[threadIdx.y + j][threadIdx.x] = in[(y + j) * cols + x];
    __syncthreads();
    x = blockIdx.y * TILE + threadIdx.x;
    y = blockIdx.x * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += ROWS)
        if (x < rows && y + j < cols) out[(y + j) * rows + x] = tile[threadIdx.x][threadIdx.y + j];
}
```
```cuda tests
int main() {
    const int rows = 64, cols = 96;
    float *in, *out;
    cudaMallocManaged(&in, rows * cols * sizeof(float));
    cudaMallocManaged(&out, rows * cols * sizeof(float));
    for (int i = 0; i < rows * cols; i++) { in[i] = i; out[i] = -1; }
    dim3 block(TILE, ROWS), grid(cols / TILE, rows / TILE);
    transpose<<<grid, block>>>(in, out, rows, cols);
    CHECK_CUDA(cudaDeviceSynchronize());
    int bad = 0;
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++) bad += out[c * rows + r] != in[r * cols + c];
    CHECK_INT(bad, 0);
    return CM_DONE();
}
```
- **L4** The padded tile: row stride 33 words, so a column read is conflict-free.
- **L5–L8** Phase 1: block (bx, by) reads the tile whose top-left element is row `by·32`, column `bx·32` of `in`, coalesced along x.
- **L10–L11** Phase 2: that tile lands at row `bx·32`, column `by·32` of the transposed output, so the **block** indices swap while the thread indices keep x along the output row (coalesced writes). The starter didn't swap them, which only happens to work for the diagonal blocks of a square grid.
- **L12–L13** Write `out` row by row, reading the tile by column.
:::

## 8.5 Privatisation and dynamic shared memory

**Privatisation**: when many threads update a few shared results (a histogram, a set of counters), have each block accumulate a **private copy in shared memory** using shared-memory atomics, which are fast, then merge into the global result with one atomic per bin per block. Contention on global atomics drops by a factor of the block size.

**Large dynamic allocations**: blocks may use up to 48 KB of dynamic shared memory by default. To go beyond that (up to 64 KB on a T4, 163 KB on an A100, 227 KB on an H100), opt in per kernel:

```cuda norun
cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024);
kernel<<<grid, block, 64 * 1024>>>(...);
```

On GPUs where L1 and shared memory share storage, `cudaFuncAttributePreferredSharedMemoryCarveout` hints how to split it.

:::quiz single
Why does a shared-memory histogram usually beat atomics straight to global memory?
- [ ] Shared memory is larger
- [x] Most atomic updates hit fast on-chip memory, and the global result gets only one update per bin per block
- [ ] Global atomics don't exist
- [ ] It needs no synchronisation
> Contention moves from one global array to many private, on-chip copies.
:::

:::quiz multi
A kernel needs 80 KB of dynamic shared memory per block. Which statements are true?
- [x] It needs `cudaFuncSetAttribute(…MaxDynamicSharedMemorySize…)` before launch
- [x] It can't run on a T4, whose limit is 64 KB per block
- [x] At most one or two such blocks fit on an SM at a time
- [ ] It works without changes because the default limit is 96 KB
> Above 48 KB requires an explicit opt-in, and the hardware maximum depends on the GPU.
:::

:::exercise A privatised histogram
Write `histogram(const unsigned char *data, int n, unsigned *hist, int nbins)` for byte values, where value `v` goes to bin `v * nbins / 256`. Each block keeps a private histogram of `nbins` counters in **dynamic** shared memory: zero it, `__syncthreads()`, accumulate with a grid-stride loop and `atomicAdd` on shared memory, `__syncthreads()`, then add the block's counts to the global `hist`. The tests launch it with `nbins * sizeof(unsigned)` bytes of dynamic shared memory.
```cuda starter
__global__ void histogram(const unsigned char *data, int n, unsigned *hist, int nbins) {
    extern __shared__ unsigned local[];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        atomicAdd(&local[data[i] * nbins / 256], 1u);
    __syncthreads();
    for (int b = threadIdx.x; b < nbins; b += blockDim.x)
        if (local[b]) atomicAdd(&hist[b], local[b]);
}
```
```cuda solution
__global__ void histogram(const unsigned char *data, int n, unsigned *hist, int nbins) {
    extern __shared__ unsigned local[];
    for (int b = threadIdx.x; b < nbins; b += blockDim.x) local[b] = 0;
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        atomicAdd(&local[data[i] * nbins / 256], 1u);
    __syncthreads();
    for (int b = threadIdx.x; b < nbins; b += blockDim.x)
        if (local[b]) atomicAdd(&hist[b], local[b]);
}
```
```cuda tests
int main() {
    const int n = 1 << 18;
    unsigned char *d;
    unsigned *h;
    cudaMallocManaged(&d, n);
    for (int nbins : {256, 16, 100}) {
        cudaMallocManaged(&h, nbins * sizeof(unsigned));
        cudaMemset(h, 0, nbins * sizeof(unsigned));
        for (int i = 0; i < n; i++) d[i] = (unsigned char)((i * 7) ^ (i >> 3));
        histogram<<<16, 256, nbins * sizeof(unsigned)>>>(d, n, h, nbins);
        CHECK_CUDA(cudaDeviceSynchronize());
        unsigned ref[256] = {0};
        for (int i = 0; i < n; i++) ref[d[i] * nbins / 256]++;
        int bad = 0;
        long long total = 0;
        for (int b = 0; b < nbins; b++) { bad += h[b] != ref[b]; total += h[b]; }
        CHECK_INT(bad, 0);
        CHECK_INT(total, (long long)n);
        cudaFree(h);
    }
    cudaFree(d);
    return CM_DONE();
}
```
- **L2** The private histogram, sized at launch time.
- **L3–L4** Zero it cooperatively (any number of bins, any block size), then wait: no thread may count before all bins are zeroed. The starter skipped this: shared memory starts with **undefined** contents (often whatever the previous block on that SM left behind), so its counts were wrong.
- **L5–L6** Count with **shared** atomics. A plain `++` would be a data race: concurrent increments of the same bin would overwrite each other and lose counts.
- **L7** Wait until the block has counted everything.
- **L8–L9** Merge: one global atomic per non-empty bin per block, instead of one per element. With 16 blocks and 256 bins that's at most 4096 global atomics for 262 144 elements.
:::

## Module project: a tiled Gaussian blur

**Goal.** Blur a grayscale image with a Gaussian kernel of radius R = 4 (9 × 9 taps) and find out, by measurement, what actually makes it fast. Build three versions:

- `blur_naive`: every thread reads its 81-pixel neighbourhood straight from global memory;
- `blur_tiled`: each 16 × 16 block loads a 24 × 24 tile with halo into shared memory once, cooperatively, then computes from it;
- `blur_rows` + `blur_cols`: the **separable** version. A 2-D Gaussian is the product of two 1-D Gaussians, so a horizontal 9-tap pass followed by a vertical 9-tap pass gives the same result with 18 instead of 81 multiply-adds per pixel.

The weights live in `__constant__` memory (Module 10 explains why that's ideal for values every thread reads in the same order). A CPU reference checks all three with clamp-to-edge boundaries, and events time them.

The cooperative load in the tiled kernel is the interesting part: the tile is larger than the block, so each thread loads several elements in a loop over the tile, indexed by the block's linear thread number.

:::answer Full solution with line-by-line explanation
```cuda
#include <cstdio>
#include <cmath>
#include <vector>
#include <algorithm>

constexpr int R = 4, BX = 16, BY = 16;
constexpr int TW = BX + 2 * R, TH = BY + 2 * R;
__constant__ float W[2 * R + 1][2 * R + 1];
__constant__ float G[2 * R + 1];

__device__ __host__ inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

__global__ void blur_naive(const float *in, float *out, int w, int h) {
    int x = blockIdx.x * BX + threadIdx.x, y = blockIdx.y * BY + threadIdx.y;
    if (x >= w || y >= h) return;
    float s = 0.0f;
    for (int dy = -R; dy <= R; dy++)
        for (int dx = -R; dx <= R; dx++)
            s += W[dy + R][dx + R] * in[clampi(y + dy, 0, h - 1) * w + clampi(x + dx, 0, w - 1)];
    out[y * w + x] = s;
}

__global__ void blur_tiled(const float *in, float *out, int w, int h) {
    __shared__ float tile[TH][TW + 1];
    int x0 = blockIdx.x * BX - R, y0 = blockIdx.y * BY - R;
    int t = threadIdx.y * BX + threadIdx.x;
    for (int k = t; k < TW * TH; k += BX * BY) {
        int ty = k / TW, tx = k % TW;
        tile[ty][tx] = in[clampi(y0 + ty, 0, h - 1) * w + clampi(x0 + tx, 0, w - 1)];
    }
    __syncthreads();
    int x = blockIdx.x * BX + threadIdx.x, y = blockIdx.y * BY + threadIdx.y;
    if (x >= w || y >= h) return;
    float s = 0.0f;
    for (int dy = 0; dy <= 2 * R; dy++)
        for (int dx = 0; dx <= 2 * R; dx++)
            s += W[dy][dx] * tile[threadIdx.y + dy][threadIdx.x + dx];
    out[y * w + x] = s;
}

__global__ void blur_rows(const float *in, float *out, int w, int h) {
    int x = blockIdx.x * BX + threadIdx.x, y = blockIdx.y * BY + threadIdx.y;
    if (x >= w || y >= h) return;
    float s = 0.0f;
    for (int k = -R; k <= R; k++) s += G[k + R] * in[y * w + clampi(x + k, 0, w - 1)];
    out[y * w + x] = s;
}

__global__ void blur_cols(const float *in, float *out, int w, int h) {
    int x = blockIdx.x * BX + threadIdx.x, y = blockIdx.y * BY + threadIdx.y;
    if (x >= w || y >= h) return;
    float s = 0.0f;
    for (int k = -R; k <= R; k++) s += G[k + R] * in[clampi(y + k, 0, h - 1) * w + x];
    out[y * w + x] = s;
}

int main() {
    const int w = 1024, h = 768;
    float g[2 * R + 1], hw[2 * R + 1][2 * R + 1], sum = 0, sigma = 2.0f;
    for (int i = -R; i <= R; i++) sum += g[i + R] = std::exp(-(i * i) / (2 * sigma * sigma));
    for (float &v : g) v /= sum;
    for (int i = 0; i <= 2 * R; i++)
        for (int j = 0; j <= 2 * R; j++) hw[i][j] = g[i] * g[j];
    cudaMemcpyToSymbol(W, hw, sizeof hw);
    cudaMemcpyToSymbol(G, g, sizeof g);

    std::vector<float> img(w * h), ref(w * h);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) img[y * w + x] = ((x / 32 + y / 32) % 2) ? 1.0f : 0.0f;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            float s = 0;
            for (int dy = -R; dy <= R; dy++)
                for (int dx = -R; dx <= R; dx++)
                    s += hw[dy + R][dx + R] * img[clampi(y + dy, 0, h - 1) * w + clampi(x + dx, 0, w - 1)];
            ref[y * w + x] = s;
        }

    float *din, *dout, *dtmp;
    cudaMalloc(&din, w * h * sizeof(float));
    cudaMalloc(&dout, w * h * sizeof(float));
    cudaMalloc(&dtmp, w * h * sizeof(float));
    cudaMemcpy(din, img.data(), w * h * sizeof(float), cudaMemcpyHostToDevice);
    dim3 block(BX, BY), grid((w + BX - 1) / BX, (h + BY - 1) / BY);
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    std::vector<float> got(w * h);
    const char *names[3] = {"naive 2-D (81 taps)", "tiled 2-D (81 taps)", "separable (2 x 9 taps)"};
    for (int version = 0; version < 3; version++) {
        float best = 1e30f;
        for (int rep = 0; rep < 5; rep++) {
            cudaEventRecord(a);
            if (version == 0) blur_naive<<<grid, block>>>(din, dout, w, h);
            else if (version == 1) blur_tiled<<<grid, block>>>(din, dout, w, h);
            else { blur_rows<<<grid, block>>>(din, dtmp, w, h); blur_cols<<<grid, block>>>(dtmp, dout, w, h); }
            cudaEventRecord(b);
            cudaEventSynchronize(b);
            float ms;
            cudaEventElapsedTime(&ms, a, b);
            best = std::min(best, ms);
        }
        cudaMemcpy(got.data(), dout, w * h * sizeof(float), cudaMemcpyDeviceToHost);
        float err = 0;
        for (int i = 0; i < w * h; i++) err = std::max(err, std::fabs(got[i] - ref[i]));
        printf("%-24s max error %.1e   %s\n", names[version], err, err < 1e-5f ? "ok" : "WRONG");
        printf("%-24s %.3f ms\n", "", best);
    }
    printf("centre pixel %.4f, pixel at an edge of a square %.4f\n", got[(h / 2 + 16) * w + w / 2 + 16], got[(h / 2) * w + w / 2]);
    cudaFree(din); cudaFree(dout); cudaFree(dtmp);
}
```
- **L1–L4** Headers.
- **L6–L7** Radius 4 (a 9 × 9 kernel), 16 × 16 blocks, so the tile with halo is 24 × 24.
- **L8–L9** The 2-D and 1-D weights in **constant memory**: every thread of a warp reads the same weight at the same time, which the constant cache broadcasts in a single access.
- **L11** Clamp-to-edge boundary handling, shared by CPU and GPU.
- **L13–L21** The naive kernel: 81 global loads per output pixel. Neighbouring threads load overlapping pixels, so most loads hit in L1.
- **L23–L39** The tiled kernel. **L24**: a padded 24 × 25 tile (2.4 KB). **L25**: the tile's origin in the image, including the halo (it may be negative, hence the clamping). **L26–L30**: the cooperative load: 256 threads load 576 tile elements, each taking elements `t, t + 256, t + 512`; consecutive threads load consecutive elements of a tile row, coalesced. **L31**: wait for the whole tile; only then (L32–L33) may out-of-range threads leave. **L34–L38**: 81 multiply-adds per pixel from shared and constant memory.
- **L41–L55** The separable passes, each a 1-D 9-tap filter along x or y, read straight from global memory (the reads along y are coalesced too, because consecutive threads still differ in x).
- **L59–L65** Build a normalised 1-D Gaussian (σ = 2), form the 2-D kernel as the outer product, and copy both to constant memory.
- **L67–L77** A checkerboard test image with 32-pixel squares, and the CPU reference blur.
- **L79–L87** Device buffers (including the intermediate image for the separable version) and the launch configuration.
- **L88–L107** For each version: time the best of five runs with events, copy back, compare with the CPU result, report.
- **L108** Two sample pixels: one in the middle of a square (unchanged by the blur, because all its neighbours share its value) and one at a corner where four squares meet (blurred to about 0.5).

On the Tesla T4 behind the browser runner, a run printed:

```text
naive 2-D (81 taps)      max error 0.0e+00   ok
                         0.216 ms
tiled 2-D (81 taps)      max error 0.0e+00   ok
                         0.223 ms
separable (2 x 9 taps)   max error 2.4e-07   ok
                         0.070 ms
centre pixel 0.0000, pixel at an edge of a square 0.4792
```

Two lessons, and both are worth more than the code:

1. **The shared-memory tile didn't help.** The naive kernel's overlapping reads are exactly the pattern the L1 cache is good at, so on a modern GPU it already behaves like a tiled kernel; the explicit tile only adds the load phase and a barrier. Shared memory pays off when the cache *can't* do the job: when accesses need reordering (the transpose), when the reused data exceeds what L1 keeps (large matrix-multiply tiles, Module 15), or when threads must exchange results (reductions and scans, Modules 12–13). **Measure before and after every optimisation.**
2. **The algorithmic change won by 3×.** Separability cut the arithmetic from 81 to 18 operations per pixel, at the cost of one extra pass through memory. The biggest speedups usually come from doing less work, not from doing the same work cleverly.

Timings vary by tens of percent between runs on a shared cloud GPU (an earlier run of the same program measured 0.38 ms for both 2-D kernels); the ratios are what matter. The separable result differs from the 2-D one by 2 × 10⁻⁷ because the multiply-adds happen in a different order.
:::
