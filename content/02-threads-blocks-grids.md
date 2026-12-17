---
title: Threads, Blocks and Grids in 1-D, 2-D and 3-D
part: Part I · Foundations
focus: ★☆☆ Beginner
time: 10 h
summary: Mapping threads onto data. The 1-D global index and its bounds check; grid-stride loops that let a fixed-size grid handle any amount of data; 2-D and 3-D indexing with dim3 for images, matrices and volumes, row-major layout and the x-is-fastest rule; launch limits and how to choose block and grid sizes; and patterns for elementwise maps, outer products and per-row work. Project: an image-processing pipeline (brightness, gamma, grayscale and box blur) on a synthetic RGB image.
---

Module 1 gave every element its own thread. This module makes that mapping general: arrays bigger than any grid, two- and three-dimensional data, and launch configurations chosen with care. The goal is to answer, for any kernel you write, *which thread touches which element* and to be certain that every element is touched **exactly once**.

## 2.1 The 1-D index and the bounds check

The global index `i = blockIdx.x * blockDim.x + threadIdx.x` numbers the threads of a 1-D grid 0, 1, 2, … consecutively, block after block. Launch `⌈n / B⌉` blocks of `B` threads and guard the body with `if (i < n)`.

:::widget threadmap n=50 block=16
:::

Two details matter in practice:

- **Integer overflow.** `blockIdx.x * blockDim.x` is computed in `unsigned int`. For more than 2³¹ elements (8 GiB of floats, quite possible on an 80 GB GPU), compute in 64 bits: `size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;`.
- **Grid limits.** `gridDim.x` can be up to 2³¹ − 1, but `gridDim.y` and `gridDim.z` only up to 65 535, and a block may have at most 1024 threads (with `blockDim.z ≤ 64`).

```cuda
#include <cstdio>

__global__ void iota(long long *a, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;   // 64-bit index
    if (i < n) a[i] = (long long)i;
}

int main() {
    const size_t n = 3'000'000;
    long long *a;
    cudaMallocManaged(&a, n * sizeof(long long));
    const int B = 256;
    size_t blocks = (n + B - 1) / B;
    iota<<<(unsigned)blocks, B>>>(a, n);
    cudaDeviceSynchronize();
    printf("%zu blocks; a[0]=%lld a[n-1]=%lld\n", blocks, a[0], a[n - 1]);
    cudaFree(a);
}
```

:::quiz single
Why compute the index as `(size_t)blockIdx.x * blockDim.x + threadIdx.x` for very large arrays?
- [ ] `size_t` arithmetic is faster on GPUs
- [x] The product of two `unsigned int`s overflows above 2³² − 1, giving a wrong index for arrays beyond about 4 billion elements
- [ ] `threadIdx.x` can be negative
- [ ] It is required by the compiler
> The cast must happen before the multiplication; casting the result is too late.
:::

:::quiz multi
Which launch configurations are invalid?
- [x] `kernel<<<10, 2048>>>`
- [ ] `kernel<<<100000, 256>>>`
- [x] `kernel<<<dim3(1, 70000), 128>>>`
- [ ] `kernel<<<dim3(8, 8), dim3(32, 32)>>>`
> More than 1024 threads per block and `gridDim.y` > 65 535 are both out of range; 32 × 32 = 1024 is allowed.
:::

:::exercise Every element exactly once
`void launch_negate(float *d, size_t n)` must negate every element of `d` exactly once with the kernel `negate` (given), using 256-thread blocks. The kernel itself is correct. Fix the launch so that it covers **all** `n` elements, including sizes that aren't a multiple of 256, and does nothing for `n == 0`.
```cuda starter
__global__ void negate(float *d, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = -d[i];
}

void launch_negate(float *d, size_t n) {
    unsigned blocks = (unsigned)(n / 256);
    negate<<<blocks, 256>>>(d, n);
    cudaDeviceSynchronize();
}
```
```cuda solution
__global__ void negate(float *d, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = -d[i];
}

void launch_negate(float *d, size_t n) {
    if (n == 0) return;
    unsigned blocks = (unsigned)((n + 255) / 256);
    negate<<<blocks, 256>>>(d, n);
    cudaDeviceSynchronize();
}
```
```cuda tests
int main() {
    const size_t sizes[] = {1, 255, 256, 257, 10000};
    float *d;
    cudaMallocManaged(&d, 10000 * sizeof(float));
    for (size_t n : sizes) {
        for (size_t i = 0; i < n; i++) d[i] = (float)(i + 1);
        launch_negate(d, n);
        int wrong = 0;
        for (size_t i = 0; i < n; i++) wrong += d[i] != -(float)(i + 1);
        CHECK_INT(wrong, 0);
    }
    launch_negate(d, 0);
    CHECK_CUDA(cudaGetLastError());
    cudaFree(d);
    return CM_DONE();
}
```
- **L1–L4** The kernel: one element per thread with a 64-bit index and a bounds check.
- **L7** An empty input needs no launch, and a zero-block grid would be a launch error.
- **L8** Round **up**: `(n + 255) / 256` blocks. The starter's `n / 256` produced zero blocks for `n < 256` (a launch error) and left the tail unprocessed for every size that isn't a multiple of 256.
:::

## 2.2 Grid-stride loops

Launching one thread per element ties the grid size to the data size. A **grid-stride loop** decouples them. Each thread starts at its global index and jumps forward by the total number of threads in the grid, so a grid of any size processes data of any size:

```cuda
#include <cstdio>

__global__ void saxpy(size_t n, float a, const float *x, float *y) {
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        y[i] = a * x[i] + y[i];
}

int main() {
    const size_t n = 10'000'000;
    float *x, *y;
    cudaMallocManaged(&x, n * sizeof(float));
    cudaMallocManaged(&y, n * sizeof(float));
    for (size_t i = 0; i < n; i++) { x[i] = 1.0f; y[i] = (float)(i % 3); }

    int sms;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    saxpy<<<sms * 8, 256>>>(n, 2.0f, x, y);              // a grid sized to the GPU, not to the data
    cudaDeviceSynchronize();
    printf("y[0]=%.0f y[1]=%.0f y[n-1]=%.0f (grid of %d blocks)\n", y[0], y[1], y[n - 1], sms * 8);
    cudaFree(x); cudaFree(y);
}
```

Why it's useful:

- **Scalability**: size the grid to fill the GPU (a few blocks per SM). Each thread then does several elements, amortising its setup work such as index computation and loading constants.
- **Correctness for any n**, including n larger than the maximum grid.
- **Debuggability**: launch `<<<1, 1>>>` and the kernel becomes a serial loop.

Consecutive threads still touch consecutive elements at every step of the loop, which keeps memory accesses efficient (Module 7).

:::quiz single
In a grid-stride loop launched with `<<<4, 128>>>`, which elements does thread 5 of block 1 process?
- [ ] 133 only
- [x] 133, 645, 1157, … (starting at 1 × 128 + 5 and stepping by 4 × 128 = 512)
- [ ] 5, 133, 261, …
- [ ] 640, 641, …
> Start = blockIdx.x × blockDim.x + threadIdx.x = 133, stride = gridDim.x × blockDim.x = 512.
:::

:::quiz multi
Which statements about grid-stride loops are true?
- [x] They work for any data size, including sizes larger than the grid
- [x] Launching `<<<1, 1>>>` turns the kernel into a serial loop, which is handy for debugging
- [x] Consecutive threads still access consecutive elements in each iteration
- [ ] They require the data size to be a multiple of the block size
> The loop condition `i < n` replaces the bounds check.
:::

:::exercise A grid-stride histogram of remainders
Write `__global__ void count_mod(const int *a, size_t n, int m, unsigned *counts)` using a **grid-stride loop**: for every element, increment `counts[a[i] % m]` with `atomicAdd(&counts[k], 1u)` (atomics let many threads update the same counter safely; Module 9 explains them). The tests launch a deliberately small grid, so a thread must handle many elements.
```cuda starter
__global__ void count_mod(const int *a, size_t n, int m, unsigned *counts) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(&counts[a[i] % m], 1u);
}
```
```cuda solution
__global__ void count_mod(const int *a, size_t n, int m, unsigned *counts) {
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        atomicAdd(&counts[a[i] % m], 1u);
    }
}
```
```cuda tests
int main() {
    const size_t n = 100000;
    const int m = 7;
    int *a;
    unsigned *c;
    cudaMallocManaged(&a, n * sizeof(int));
    cudaMallocManaged(&c, m * sizeof(unsigned));
    for (size_t i = 0; i < n; i++) a[i] = (int)(i * 13 + 5);
    for (int k = 0; k < m; k++) c[k] = 0;
    count_mod<<<4, 64>>>(a, n, m, c);                  // only 256 threads for 100 000 elements
    CHECK_CUDA(cudaDeviceSynchronize());
    unsigned total = 0, ref[m] = {0};
    for (size_t i = 0; i < n; i++) ref[a[i] % m]++;
    for (int k = 0; k < m; k++) total += c[k];
    CHECK_INT(total, n);
    CHECK_INT(c[0], ref[0]);
    CHECK_INT(c[6], ref[6]);
    cudaFree(a); cudaFree(c);
    return CM_DONE();
}
```
- **L2** The stride is the total number of threads in the grid. Use 64-bit arithmetic so the loop is also correct for huge arrays.
- **L3** Each thread starts at its global index and keeps jumping by the stride until it passes the end. Together the threads cover every index exactly once. The starter handled only the first 256 elements: a one-element-per-thread kernel launched with a grid that was too small.
- **L4** Many threads may hit the same counter, so the increment must be atomic.
:::

## 2.3 Two and three dimensions

`blockIdx`, `threadIdx`, `blockDim` and `gridDim` have `.x`, `.y` and `.z` components, and launches accept **`dim3`** values. For an image or matrix, use a 2-D grid of 2-D blocks:

```cuda norun
dim3 block(16, 16);                                          // 256 threads per block
dim3 grid((width + 15) / 16, (height + 15) / 16);            // enough blocks to cover the image
kernel<<<grid, block>>>(img, width, height);

// inside the kernel
int x = blockIdx.x * blockDim.x + threadIdx.x;               // column
int y = blockIdx.y * blockDim.y + threadIdx.y;               // row
if (x < width && y < height) img[y * width + x] = ...;       // row-major: rows are contiguous
```

:::widget threadmap mode=2
:::

Matrices and images are stored **row-major**: element `(row, col)` lives at `row * width + col`, so a row is contiguous in memory. Map **`x` to the column**: threads with consecutive `threadIdx.x` belong to the same warp and should touch consecutive addresses. Mapping `x` to rows instead is one of the most common performance bugs (Module 7 measures it).

```cuda
#include <cstdio>

__global__ void transpose_naive(const float *in, float *out, int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;              // column of `in`
    int r = blockIdx.y * blockDim.y + threadIdx.y;              // row of `in`
    if (r < rows && c < cols) out[c * rows + r] = in[r * cols + c];
}

int main() {
    const int R = 3, C = 5;
    float *in, *out;
    cudaMallocManaged(&in, R * C * sizeof(float));
    cudaMallocManaged(&out, R * C * sizeof(float));
    for (int i = 0; i < R * C; i++) in[i] = i;
    dim3 block(16, 16), grid((C + 15) / 16, (R + 15) / 16);
    transpose_naive<<<grid, block>>>(in, out, R, C);
    cudaDeviceSynchronize();
    for (int r = 0; r < C; r++) {
        for (int c = 0; c < R; c++) printf("%3.0f", out[r * R + c]);
        printf("\n");
    }
    cudaFree(in); cudaFree(out);
}
```

3-D works the same way: `z = blockIdx.z * blockDim.z + threadIdx.z`, element `(z, y, x)` at `(z * ny + y) * nx + x`. Blocks such as `dim3(32, 4, 2)` or `dim3(8, 8, 4)` are typical for volumes.

:::quiz single
For a row-major `height × width` image, which mapping makes consecutive threads of a warp access consecutive memory?
- [x] `x = blockIdx.x * blockDim.x + threadIdx.x` as the column, index `y * width + x`
- [ ] `x` as the row, index `x * width + y`
- [ ] Either; memory layout doesn't matter on a GPU
- [ ] Use only 1-D grids
> threadIdx.x varies fastest within a warp, and the column index varies fastest in memory.
:::

:::quiz multi
Which statements about `dim3` launches are true?
- [x] `dim3 b(16, 16)` creates blocks of 256 threads
- [x] Unspecified `dim3` components default to 1
- [x] The bounds check must test every dimension (`x < width && y < height`)
- [ ] 2-D blocks are faster than 1-D blocks with the same thread count
> The dimensionality is a convenience for indexing; the hardware executes warps of 32 threads either way.
:::

:::exercise Matrix addition in 2-D
Write `__global__ void matadd(const float *A, const float *B, float *C, int rows, int cols)` computing `C = A + B` for row-major matrices, with `x` mapped to the column and `y` to the row, and `void launch_matadd(const float *A, const float *B, float *C, int rows, int cols)` that launches it with 16 × 16 blocks covering the whole matrix and waits.
```cuda starter
__global__ void matadd(const float *A, const float *B, float *C, int rows, int cols) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < rows && y < cols) C[y * cols + x] = A[y * cols + x] + B[y * cols + x];
}

void launch_matadd(const float *A, const float *B, float *C, int rows, int cols) {
    dim3 block(16, 16);
    dim3 grid((rows + 15) / 16, (cols + 15) / 16);
    matadd<<<grid, block>>>(A, B, C, rows, cols);
    cudaDeviceSynchronize();
}
```
```cuda solution
__global__ void matadd(const float *A, const float *B, float *C, int rows, int cols) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < cols && y < rows) C[y * cols + x] = A[y * cols + x] + B[y * cols + x];
}

void launch_matadd(const float *A, const float *B, float *C, int rows, int cols) {
    dim3 block(16, 16);
    dim3 grid((cols + 15) / 16, (rows + 15) / 16);
    matadd<<<grid, block>>>(A, B, C, rows, cols);
    cudaDeviceSynchronize();
}
```
```cuda tests
int main() {
    const int R = 37, C = 53;
    float *A, *B, *D;
    cudaMallocManaged(&A, R * C * sizeof(float));
    cudaMallocManaged(&B, R * C * sizeof(float));
    cudaMallocManaged(&D, R * C * sizeof(float));
    for (int i = 0; i < R * C; i++) { A[i] = i; B[i] = 1000.0f * (i % 3); D[i] = -1; }
    launch_matadd(A, B, D, R, C);
    int bad = 0;
    for (int i = 0; i < R * C; i++) bad += D[i] != A[i] + B[i];
    CHECK_INT(bad, 0);
    CHECK_DBL(D[R * C - 1], A[R * C - 1] + B[R * C - 1], 0);
    CHECK_CUDA(cudaGetLastError());
    cudaFree(A); cudaFree(B); cudaFree(D);
    return CM_DONE();
}
```
- **L2–L3** `x` is the column and `y` the row, so consecutive threads touch consecutive elements of a row.
- **L4** The bounds check compares each coordinate with **its own** extent: columns with `cols`, rows with `rows`. The starter swapped them, which is harmless for square matrices and wrong for everything else.
- **L8–L9** The grid's x-dimension covers the columns and its y-dimension the rows. The order of the `dim3` arguments is (x, y, z), not (rows, cols).
:::

## 2.4 Choosing block and grid sizes

Rules of thumb that work on every NVIDIA GPU:

- **Make the block size a multiple of 32** (the warp size). A block of 100 threads still occupies 4 warps, and the last one runs with only 4 of its 32 lanes doing useful work.
- **Start with 128–256 threads per block.** Smaller blocks (32–64) can limit occupancy, because an SM can host only a limited number of blocks. 1024-thread blocks leave the scheduler little flexibility and run into register limits. Module 6 explains occupancy; Module 18 tunes it with a profiler.
- **Launch enough blocks to fill the GPU**: at least a few per SM (a grid-stride loop with `numSMs × 4..32` blocks is a robust default), or simply one thread per element.
- **2-D blocks**: 16 × 16, 32 × 8 or 32 × 4, keeping `blockDim.x` at least 32 so each warp is one contiguous row segment.

The runtime can suggest a block size that maximises occupancy for a particular kernel:

```cuda gpu
#include <cstdio>

__global__ void work(float *a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = sqrtf(a[i]) * 2.0f + 1.0f;
}

int main() {
    int minGrid = 0, block = 0;
    cudaOccupancyMaxPotentialBlockSize(&minGrid, &block, work, 0, 0);
    int blocksPerSM = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, work, block, 0);
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, 0);
    printf("suggested block size %d; %d blocks of it fit on each of the %d SMs (occupancy %.0f%%)\n",
           block, blocksPerSM, p.multiProcessorCount,
           100.0 * blocksPerSM * block / p.maxThreadsPerMultiProcessor);
}
```

:::widget occupancy threads=256 regs=32
:::

:::quiz single
Why should the block size be a multiple of 32?
- [ ] The compiler rejects other sizes
- [x] Threads execute in warps of 32; a partial last warp wastes the lanes it doesn't fill
- [ ] Shared memory requires it
- [ ] It makes `threadIdx.x` start at 0
> A 100-thread block is executed as four warps, the last with only 4 active lanes.
:::

:::quiz multi
Which are reasonable starting points for a simple elementwise kernel?
- [x] 256 threads per block, ⌈n/256⌉ blocks
- [x] 256 threads per block with a grid-stride loop and a few blocks per SM
- [ ] 1 thread per block, n blocks
- [ ] 1024 threads per block and 1 block in total
> One-thread blocks waste 31 of every 32 lanes; a single block uses one SM out of dozens.
:::

:::exercise A 3-D volume initialiser
Write `__global__ void init_volume(float *v, int nx, int ny, int nz)` that sets every voxel `(x, y, z)` of a row-major volume (x fastest, index `(z * ny + y) * nx + x`) to `x + 10 * y + 100 * z`, and `void launch_volume(float *v, int nx, int ny, int nz)` that launches it with `dim3 block(8, 8, 4)` and a grid covering the volume, then waits.
```cuda starter
__global__ void init_volume(float *v, int nx, int ny, int nz) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x < nx && y < ny && z < nz) v[(x * ny + y) * nz + z] = x + 10 * y + 100 * z;
}

void launch_volume(float *v, int nx, int ny, int nz) {
    dim3 block(8, 8, 4);
    dim3 grid((nx + 7) / 8, (ny + 7) / 8, nz);
    init_volume<<<grid, block>>>(v, nx, ny, nz);
    cudaDeviceSynchronize();
}
```
```cuda solution
__global__ void init_volume(float *v, int nx, int ny, int nz) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x < nx && y < ny && z < nz) v[((size_t)z * ny + y) * nx + x] = x + 10 * y + 100 * z;
}

void launch_volume(float *v, int nx, int ny, int nz) {
    dim3 block(8, 8, 4);
    dim3 grid((nx + 7) / 8, (ny + 7) / 8, (nz + 3) / 4);
    init_volume<<<grid, block>>>(v, nx, ny, nz);
    cudaDeviceSynchronize();
}
```
```cuda tests
int main() {
    const int nx = 13, ny = 9, nz = 6;
    float *v;
    cudaMallocManaged(&v, nx * ny * nz * sizeof(float));
    for (int i = 0; i < nx * ny * nz; i++) v[i] = -1;
    launch_volume(v, nx, ny, nz);
    CHECK_DBL(v[0], 0, 0);
    CHECK_DBL(v[1], 1, 0);                       // x is the fastest-varying index
    CHECK_DBL(v[nx], 10, 0);                     // next row
    CHECK_DBL(v[nx * ny], 100, 0);               // next plane
    CHECK_DBL(v[nx * ny * nz - 1], (nx - 1) + 10 * (ny - 1) + 100 * (nz - 1), 0);
    int unset = 0;
    for (int i = 0; i < nx * ny * nz; i++) unset += v[i] < 0;
    CHECK_INT(unset, 0);
    cudaFree(v);
    return CM_DONE();
}
```
- **L2–L4** One coordinate per dimension, each from its own block and thread index.
- **L5** Row-major with x fastest: `(z·ny + y)·nx + x`. The starter used an x-slowest layout, which scatters consecutive threads across memory and here also writes the values to the wrong places. Computing in `size_t` keeps big volumes safe.
- **L9** The z-dimension of the grid must also be a ceiling division by the block's z-size (4). The starter launched `nz` blocks of depth 4, which covers 4× too many planes (out-of-range threads are idle) and would break if `nz` exceeded 65 535 / 4.
:::

## 2.5 Common mapping patterns

Most kernels are a variation on a few mappings between threads and data:

| Pattern | Mapping | Example |
|---|---|---|
| elementwise map | one thread per element | SAXPY, activation functions, unit conversion |
| 2-D map | one thread per (row, col) | image filters, matrix add |
| outer product | thread (i, j) combines `a[i]` and `b[j]` | pair distances, `C = a bᵀ` |
| one thread per row | each thread loops over a row | row sums of a small-width matrix, CSR SpMV (Module 17) |
| one *block* per row | threads of a block cooperate on a row | softmax, large row reductions (Module 12) |
| gather / scatter | thread `i` reads `a[idx[i]]` / writes `b[idx[i]]` | permutations, sparse updates (scatter needs care: Module 9) |

```cuda
#include <cstdio>
#include <cmath>

// Pairwise distances between n points: thread (i, j) computes |p_i - p_j|.
__global__ void distances(const float2 *p, float *d, int n) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < n && j < n) {
        float dx = p[i].x - p[j].x, dy = p[i].y - p[j].y;
        d[i * n + j] = sqrtf(dx * dx + dy * dy);
    }
}

int main() {
    const int n = 5;
    float2 *p;
    float *d;
    cudaMallocManaged(&p, n * sizeof(float2));
    cudaMallocManaged(&d, n * n * sizeof(float));
    for (int k = 0; k < n; k++) p[k] = make_float2(cosf(k * 1.2566f), sinf(k * 1.2566f));   // a regular pentagon
    dim3 block(16, 16), grid((n + 15) / 16, (n + 15) / 16);
    distances<<<grid, block>>>(p, d, n);
    cudaDeviceSynchronize();
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) printf("%6.3f", d[i * n + j]);
        printf("\n");
    }
    cudaFree(p); cudaFree(d);
}
```

`float2`, `float3`, `float4`, `int2` and friends are built-in vector types, with constructors `make_float2(...)` etc.; `float4` loads can move 16 bytes in one instruction (Module 7).

:::quiz single
In the pairwise-distance kernel, why is `j` (not `i`) derived from the x-dimension?
- [ ] Because `j` is the outer loop
- [x] `j` is the column of the row-major output `d[i * n + j]`, so consecutive threads write consecutive addresses
- [ ] The x-dimension supports larger values
- [ ] It doesn't matter
> Keep the fastest-varying thread index on the fastest-varying memory index.
:::

:::quiz multi
Which statements about these mapping patterns are true?
- [x] In a scatter, two threads may write the same location, which needs atomics or a different algorithm
- [x] An outer product launches n × m threads for vectors of lengths n and m
- [x] "One block per row" lets the threads of a block cooperate through shared memory
- [ ] Gather patterns always access memory contiguously
> Gathers read wherever the index array points, so access patterns depend on the data.
:::

:::exercise Row sums, one thread per row
Write `__global__ void row_sums(const float *M, float *s, int rows, int cols)` where each thread sums one row of a row-major matrix into `s[row]`. Use a 1-D grid over rows.
```cuda starter
__global__ void row_sums(const float *M, float *s, int rows, int cols) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) {
        float acc = 0.0f;
        for (int c = 0; c < cols; c++) acc += M[c * rows + r];
        s[r] = acc;
    }
}
```
```cuda solution
__global__ void row_sums(const float *M, float *s, int rows, int cols) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) {
        float acc = 0.0f;
        for (int c = 0; c < cols; c++) acc += M[(size_t)r * cols + c];
        s[r] = acc;
    }
}
```
```cuda tests
int main() {
    const int R = 100, C = 37;
    float *M, *s;
    cudaMallocManaged(&M, R * C * sizeof(float));
    cudaMallocManaged(&s, R * sizeof(float));
    for (int r = 0; r < R; r++)
        for (int c = 0; c < C; c++) M[r * C + c] = r + 0.5f * c;
    row_sums<<<(R + 63) / 64, 64>>>(M, s, R, C);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_DBL(s[0], 0.5 * (C - 1) * C / 2, 1e-3);
    CHECK_DBL(s[42], 42.0 * C + 0.5 * (C - 1) * C / 2, 1e-2);
    CHECK_DBL(s[R - 1], (R - 1.0) * C + 0.5 * (C - 1) * C / 2, 1e-2);
    cudaFree(M); cudaFree(s);
    return CM_DONE();
}
```
- **L2** One thread per row.
- **L4–L6** Accumulate the row in a register, then write once. Element `(r, c)` of a row-major matrix is at `r * cols + c`; the starter indexed column-major, summing a column instead.
- **L6** A note on performance: in this mapping, consecutive threads read addresses `cols` elements apart at each step, so accesses are strided. For wide rows, "one block per row" with a shared-memory reduction (Module 12) is far faster, or "one warp per row" (Module 11).
:::

## Module project: an image-processing pipeline

**Goal.** Build a small GPU image pipeline on an RGB image stored as an array of `uchar3` pixels (one byte per channel). Generate a synthetic test image on the GPU (a colour gradient with circles), then apply four kernels in sequence: brightness/contrast, gamma correction with a lookup table, conversion to grayscale (with the standard luma weights), and a 2-D box blur that reads a neighbourhood around each pixel, with careful handling of the image borders. Verify every stage against a CPU implementation and print an ASCII thumbnail.

:::answer Full solution with line-by-line explanation
```cuda
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>

struct RGB { uint8_t r, g, b; };

__host__ __device__ inline uint8_t clamp8(float v) { return (uint8_t)fminf(255.0f, fmaxf(0.0f, v + 0.5f)); }

__global__ void synth(RGB *img, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    float u = (float)x / (w - 1), v = (float)y / (h - 1);
    float d1 = hypotf(u - 0.3f, v - 0.4f), d2 = hypotf(u - 0.7f, v - 0.6f);
    RGB p{ (uint8_t)(255 * u), (uint8_t)(255 * v), 60 };
    if (d1 < 0.18f) p = RGB{ 250, 240, 40 };
    if (d2 < 0.12f) p = RGB{ 20, 30, 200 };
    img[y * w + x] = p;
}

__global__ void brightness_contrast(RGB *img, int n, float gain, float bias) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        RGB p = img[i];
        img[i] = RGB{ clamp8(gain * p.r + bias), clamp8(gain * p.g + bias), clamp8(gain * p.b + bias) };
    }
}

__global__ void apply_lut(RGB *img, int n, const uint8_t *lut) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        RGB p = img[i];
        img[i] = RGB{ lut[p.r], lut[p.g], lut[p.b] };
    }
}

__global__ void to_gray(const RGB *img, uint8_t *gray, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        RGB p = img[i];
        gray[i] = clamp8(0.299f * p.r + 0.587f * p.g + 0.114f * p.b);
    }
}

__host__ __device__ inline uint8_t blur_at(const uint8_t *in, int w, int h, int x, int y, int rad) {
    int sum = 0, cnt = 0;
    for (int dy = -rad; dy <= rad; dy++)
        for (int dx = -rad; dx <= rad; dx++) {
            int xx = x + dx, yy = y + dy;
            if (xx < 0 || xx >= w || yy < 0 || yy >= h) continue;
            sum += in[yy * w + xx];
            cnt++;
        }
    return (uint8_t)((sum + cnt / 2) / cnt);
}

__global__ void box_blur(const uint8_t *in, uint8_t *out, int w, int h, int rad) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < w && y < h) out[y * w + x] = blur_at(in, w, h, x, y, rad);
}

int main() {
    const int W = 120, H = 80, N = W * H, RAD = 2;
    RGB *img;
    uint8_t *lut, *gray, *blurred;
    cudaMallocManaged(&img, N * sizeof(RGB));
    cudaMallocManaged(&lut, 256);
    cudaMallocManaged(&gray, N);
    cudaMallocManaged(&blurred, N);
    for (int v = 0; v < 256; v++) lut[v] = clamp8(255.0f * powf(v / 255.0f, 1.0f / 2.2f));

    dim3 block2(16, 16), grid2((W + 15) / 16, (H + 15) / 16);
    synth<<<grid2, block2>>>(img, W, H);
    cudaDeviceSynchronize();
    std::vector<RGB> ref(img, img + N);

    brightness_contrast<<<32, 256>>>(img, N, 1.2f, -20.0f);
    apply_lut<<<32, 256>>>(img, N, lut);
    to_gray<<<32, 256>>>(img, gray, N);
    box_blur<<<grid2, block2>>>(gray, blurred, W, H, RAD);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { printf("CUDA error: %s\n", cudaGetErrorString(err)); return 1; }

    std::vector<uint8_t> g(N);
    int bad = 0;
    for (int i = 0; i < N; i++) {
        RGB p = ref[i];
        p = RGB{ clamp8(1.2f * p.r - 20), clamp8(1.2f * p.g - 20), clamp8(1.2f * p.b - 20) };
        p = RGB{ lut[p.r], lut[p.g], lut[p.b] };
        g[i] = clamp8(0.299f * p.r + 0.587f * p.g + 0.114f * p.b);
        bad += abs(g[i] - gray[i]) > 1;
    }
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) bad += abs(blur_at(g.data(), W, H, x, y, RAD) - blurred[y * W + x]) > 1;

    const char *ramp = " .:-=+*#%@";
    for (int y = 0; y < H; y += 4) {
        for (int x = 0; x < W; x += 2) putchar(ramp[blurred[y * W + x] * 9 / 255]);
        putchar('\n');
    }
    long sum = 0;
    for (int i = 0; i < N; i++) sum += blurred[i];
    printf("%dx%d image, mean brightness after the pipeline: %.1f; pixels differing from the CPU: %d\n",
           W, H, (double)sum / N, bad);
    cudaFree(img); cudaFree(lut); cudaFree(gray); cudaFree(blurred);
    return bad == 0 ? 0 : 1;
}
```
- **L1–L6** A pixel is three bytes. A plain struct works on both host and device.
- **L8** Rounding and clamping to 0–255, compiled for both CPU and GPU (`__host__ __device__`) so the checks use identical arithmetic.
- **L10–L19** The synthetic image: a 2-D kernel with x as the column. Each pixel gets a colour gradient, overwritten inside two discs. `hypotf` is the device version of the standard library function.
- **L21–L26** Brightness and contrast, `p' = gain·p + bias` per channel, in a grid-stride loop over all pixels treated as a flat array: per-pixel operations don't care about 2-D structure.
- **L28–L33** Gamma correction through a **lookup table**: 256 precomputed values, indexed by each channel. Table lookups are cheap and replace a `powf` per channel.
- **L35–L40** Grayscale with the Rec. 601 luma weights (green contributes most to perceived brightness).
- **L42–L52** The blur of one pixel: average the (2·rad+1)² neighbourhood, **skipping neighbours outside the image** so border pixels average fewer values instead of reading out of bounds. Shared between the kernel and the CPU check.
- **L54–L57** The 2-D blur kernel: one thread per output pixel, reading the input and writing a separate output. Blurring in place would make threads read pixels their neighbours have already overwritten.
- **L59–L67** Allocate unified buffers and build the gamma table (γ = 2.2) on the host.
- **L69–L72** Generate the image on the GPU, then copy it to the host to use as the reference input.
- **L74–L79** The pipeline: four kernels launched back to back. Launches into the same (default) stream execute **in order**, so each kernel sees the previous one's output without explicit synchronisation in between. One synchronisation at the end also collects any error.
- **L81–L91** The CPU reference: the same four steps with the same helpers. Allow a difference of 1 because the GPU may contract `gain * p + bias` into an FMA and round differently.
- **L93–L97** An ASCII thumbnail: every 4th row and every 2nd column, mapped onto a 10-level brightness ramp.
- **L98–L104** Report and exit with the verification result.

Output:

```text
      ............::::::::::::::::::::::::::::--------------
     ..........::::::::::::::::::::::::::-------------------
.....::::::::::-------------------------====================
:::::::---------------==============================++++++++
:::::--------===+++++===============++++++++++++++++++++++++
--------===+*##%%%%%%###*+++++++++++++++++++++++++++++++++++
------==+*#%%%%%%%%%%%%%%%#*+++++++++++++++++++*************
-----==+#%%%%%%%%%%%%%%%%%%%#*+++++++***********************
=======*#%%%%%%%%%%%%%%%%%%%#*******************************
=======+#%%%%%%%%%%%%%%%%%%%#*******************************
======+++*#%%%%%%%%%%%%%%%#*********+==------==+*###########
=====++++++**############**********=-::::::::::-=*##########
====++++++++***********************=::::::::::::-+##########
++++++++++********************####*+=-::::::::--+###########
++++++++******************###########*++=====+*#############
+++++++***************##############################%%%%%%%%
++++++************############################%%%%%%%%%%%%%%
+++++**********##########################%%%%%%%%%%%%%%%%%%%
+++++********########################%%%%%%%%%%%%%%%%%%%%%%%
+++++********########################%%%%%%%%%%%%%%%%%%%%%%%
120x80 image, mean brightness after the pipeline: 168.5; pixels differing from the CPU: 0
```
:::
