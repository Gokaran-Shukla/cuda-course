---
title: Matrix Multiplication, from Naive to Register-Blocked
part: Part III · Parallel Algorithms and Patterns ★
focus: ★★★ Core
time: 16 h
summary: Dense matrix multiplication (GEMM) is the most important kernel in scientific computing and deep learning, and the clearest example of turning a memory-bound computation into a compute-bound one. Arithmetic intensity and the roofline model; the naive kernel and why it reads each element thousands of times; shared-memory tiling and the reuse it buys; register blocking, where each thread computes a small tile of outputs and reuses operands in registers; vectorised loads, transposed operands and the choice of tile sizes; matrix–vector products and why they stay memory-bound; and when to call cuBLAS. Project: an SGEMM ladder on the T4, from 0.33 to 4.3 TFLOP/s, more than half the GPU's peak.
---

C = A·B with A of size M × K and B of size K × N costs 2·M·N·K floating-point operations (a multiply and an add per term) while touching only (M·K + K·N + M·N) values. For square matrices of size N that's 2N³ operations on 3N² numbers: the work grows much faster than the data. That's what makes GEMM the one kernel that can actually run at a GPU's peak arithmetic speed, provided each value loaded from memory is reused many times. This module shows how, step by step.

## 15.1 Arithmetic intensity and the roofline

**Arithmetic intensity** (AI) is the number of floating-point operations per byte moved from DRAM. A GPU can sustain at most

> attainable FLOP/s = min(peak FLOP/s, bandwidth × AI)

This is the **roofline model**. On a T4, the peak is about 8.1 TFLOP/s (FP32) and the bandwidth 320 GB/s, so a kernel needs AI ≥ 8100 / 320 ≈ 25 FLOP/byte (the *ridge point*) to be limited by arithmetic rather than memory.

| Kernel | AI (FLOP/byte) | Bound on a T4 |
|---|---|---|
| vector add | 1/12 | memory: ≤ 27 GFLOP/s |
| matrix–vector (GEMV) | about 1/2 | memory: ≤ 160 GFLOP/s |
| naive GEMM, if nothing were cached | 1/4 | memory |
| GEMM with T × T tiles | about T/4 | memory for T < 100, compute beyond |
| ideal GEMM, N = 4096 | about 680 | compute: ≤ 8.1 TFLOP/s |

:::widget roofline
:::

:::quiz single
A kernel does 50 floating-point operations per 4-byte value it loads. On a T4 (8.1 TFLOP/s, 320 GB/s), what limits it?
- [x] Memory bandwidth
- [ ] Arithmetic throughput
- [ ] Neither: it runs at peak
- [ ] The number of registers
> 50 / 4 = 12.5 FLOP/byte, below the ridge point of 25: memory-bound, at most 320 × 12.5 = 4 TFLOP/s. Always compute the intensity before guessing.
:::

:::quiz multi
Why can GEMM reach a GPU's peak arithmetic rate while vector addition can't?
- [x] GEMM performs O(N³) operations on O(N²) data, so each value can be reused many times
- [x] With enough reuse, its arithmetic intensity exceeds the ridge point
- [ ] Vector addition uses slower instructions
- [ ] GEMM doesn't read memory
> Vector addition uses each loaded value exactly once.
:::

:::exercise Intensity and the roofline
Write `double gemm_flops(long long M, long long N, long long K)` (2·M·N·K), `double tiled_gemm_bytes(long long M, long long N, long long K, int T)`, the DRAM bytes moved by a tiled GEMM with T × T output tiles in which every tile reads a T-row strip of A and a T-column strip of B once and writes its outputs once (4-byte floats), and `double roofline(double flops, double bytes, double peak_gflops, double bw_gbs)`, the attainable GFLOP/s.
```cuda starter
double gemm_flops(long long M, long long N, long long K) { return (double)M * N * K; }

double tiled_gemm_bytes(long long M, long long N, long long K, int T) {
    return 4.0 * (M * K + K * N + M * N);
}

double roofline(double flops, double bytes, double peak_gflops, double bw_gbs) {
    return peak_gflops;
}
```
```cuda solution
#include <algorithm>

double gemm_flops(long long M, long long N, long long K) { return 2.0 * M * N * K; }

double tiled_gemm_bytes(long long M, long long N, long long K, int T) {
    double tiles_m = (double)((M + T - 1) / T), tiles_n = (double)((N + T - 1) / T);
    double a_reads = tiles_m * tiles_n * T * K;
    double b_reads = tiles_m * tiles_n * K * T;
    return 4.0 * (a_reads + b_reads + (double)M * N);
}

double roofline(double flops, double bytes, double peak_gflops, double bw_gbs) {
    double ai = flops / bytes;
    return std::min(peak_gflops, bw_gbs * ai);
}
```
```cuda tests
int main() {
    CHECK_DBL(gemm_flops(1024, 1024, 1024), 2.0 * 1073741824.0, 0);
    double b32 = tiled_gemm_bytes(4096, 4096, 4096, 32);
    CHECK_DBL(b32, 4.0 * (2.0 * 128 * 128 * 32 * 4096 + 4096.0 * 4096), 1);
    double f = gemm_flops(4096, 4096, 4096);
    CHECK_DBL(f / b32, 7.97, 0.01);                               // about T/4 = 8 FLOP/byte for T = 32
    CHECK_DBL(roofline(f, b32, 8100, 320), 320 * f / b32, 1e-6);
    double b128 = tiled_gemm_bytes(4096, 4096, 4096, 128);
    CHECK_DBL(roofline(f, b128, 8100, 320), 8100, 1e-6);       // compute-bound
    return CM_DONE();
}
```
- **L3** Two operations (multiply, add) per term of every dot product. The starter counted one.
- **L5–L10** There are ⌈M/T⌉ × ⌈N/T⌉ output tiles. Each reads a T × K strip of A and a K × T strip of B, so each element of A is read ⌈N/T⌉ times instead of N times (the reuse factor T), and C is written once. The starter assumed every value is read only once, which no real kernel achieves.
- **L12–L15** The roofline: arithmetic intensity times bandwidth, capped by the peak. With 32 × 32 tiles a 4096³ GEMM has an intensity of about 8 FLOP/byte (T/4), so on a T4 it can't exceed about 2.5 TFLOP/s if every tile came from DRAM; with 128 × 128 tiles (32 FLOP/byte) it becomes compute-bound. In practice L2 serves part of the re-reads, which helps further. That's why fast GEMMs use large tiles, which in turn need registers, not just shared memory.
:::

## 15.2 The naive kernel

One thread per element of C, each computing a K-long dot product:

```cuda
#include <cstdio>

__global__ void gemm_naive(const float *A, const float *B, float *C, int M, int N, int K) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    for (int k = 0; k < K; k++) acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
}

int main() {
    const int M = 3, N = 4, K = 2;
    float hA[M * K] = {1, 2, 3, 4, 5, 6}, hB[K * N] = {1, 0, 1, 2, 0, 1, 1, -1};
    float *A, *B, *C;
    cudaMallocManaged(&A, sizeof hA); cudaMallocManaged(&B, sizeof hB); cudaMallocManaged(&C, M * N * sizeof(float));
    for (int i = 0; i < M * K; i++) A[i] = hA[i];
    for (int i = 0; i < K * N; i++) B[i] = hB[i];
    gemm_naive<<<dim3(1, 1), dim3(16, 16)>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
    for (int r = 0; r < M; r++) {
        for (int c = 0; c < N; c++) printf("%5.0f", C[r * N + c]);
        printf("\n");
    }
    cudaFree(A); cudaFree(B); cudaFree(C);
}
```

Access patterns, for a warp of 32 threads with consecutive `col` and the same `row`:

- `B[k * N + col]`: 32 consecutive floats, **coalesced**.
- `A[row * K + k]`: the same address for all lanes, a **broadcast**.

So the accesses are efficient, but every thread re-reads a full row of A and column of B: each element of A and B is fetched N (respectively M) times. The L1 and L2 caches catch part of this reuse, which is why the naive kernel isn't hopeless, but on large matrices it reaches only a few percent of the peak.

:::quiz single
In `gemm_naive`, which global access is coalesced across a warp with consecutive `col`?
- [ ] `A[row * K + k]`
- [x] `B[k * N + col]`
- [ ] Both are strided
- [ ] Neither
> The A access is a broadcast: all lanes read the same element.
:::

:::quiz multi
Why is the naive kernel slow for large N?
- [x] Each element of A and B is loaded from memory many times
- [x] Its effective arithmetic intensity is far below the ridge point
- [ ] Its accesses are uncoalesced
- [ ] It has bank conflicts
> The accesses are fine; the reuse isn't.
:::

:::exercise A rectangular GEMM
Write `gemm(const float *A, const float *B, float *C, int M, int N, int K, float alpha, float beta)` computing the BLAS operation `C = alpha·A·B + beta·C` for row-major matrices (A is M × K, B is K × N, C is M × N), with one thread per element of C and a 2-D grid of 16 × 16 blocks. Note that `beta = 0` must ignore whatever is in C, even NaN.
```cuda starter
__global__ void gemm(const float *A, const float *B, float *C, int M, int N, int K, float alpha, float beta) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    for (int k = 0; k < K; k++) acc += A[row * K + k] * B[col * K + k];
    C[row * N + col] = alpha * acc + beta * C[row * N + col];
}
```
```cuda solution
__global__ void gemm(const float *A, const float *B, float *C, int M, int N, int K, float alpha, float beta) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    for (int k = 0; k < K; k++) acc += A[row * K + k] * B[k * N + col];
    float c = alpha * acc;
    if (beta != 0.0f) c += beta * C[row * N + col];
    C[row * N + col] = c;
}
```
```cuda tests
#include <vector>
#include <cmath>
int main() {
    const int M = 37, N = 50, K = 23;
    float *A, *B, *C;
    cudaMallocManaged(&A, M * K * sizeof(float));
    cudaMallocManaged(&B, K * N * sizeof(float));
    cudaMallocManaged(&C, M * N * sizeof(float));
    for (int i = 0; i < M * K; i++) A[i] = (i % 7) - 3;
    for (int i = 0; i < K * N; i++) B[i] = (i % 5) * 0.5f;
    for (int i = 0; i < M * N; i++) C[i] = 1.0f;
    dim3 blk(16, 16), grd((N + 15) / 16, (M + 15) / 16);
    gemm<<<grd, blk>>>(A, B, C, M, N, K, 2.0f, 3.0f);
    CHECK_CUDA(cudaDeviceSynchronize());
    int bad = 0;
    for (int r = 0; r < M; r++)
        for (int c = 0; c < N; c++) {
            float s = 0;
            for (int k = 0; k < K; k++) s += A[r * K + k] * B[k * N + c];
            bad += std::fabs(C[r * N + c] - (2 * s + 3)) > 1e-3f;
        }
    CHECK_INT(bad, 0);
    for (int i = 0; i < M * N; i++) C[i] = NAN;
    gemm<<<grd, blk>>>(A, B, C, M, N, K, 1.0f, 0.0f);
    CHECK_CUDA(cudaDeviceSynchronize());
    bool finite = true;
    for (int i = 0; i < M * N; i++) finite &= std::isfinite(C[i]);
    CHECK(finite);
    return CM_DONE();
}
```
- **L2–L4** Columns along x (so a warp reads consecutive elements of B and writes consecutive elements of C), rows along y, and the bounds check for edge blocks.
- **L6** B is row-major K × N, so element (k, col) is at `k·N + col`. The starter indexed B as if it were stored transposed (`col·K + k`).
- **L7–L9** The BLAS convention: when beta is zero, C is an output only and must not be read, because `0 × NaN` is NaN. The starter always read C.
:::

## 15.3 Shared-memory tiling

Split the K dimension into tiles of width T. A block of T × T threads computes a T × T tile of C:

1. Each thread loads one element of the current T × T tile of A and one of B into shared memory (coalesced).
2. `__syncthreads()`.
3. Each thread accumulates T products from shared memory.
4. `__syncthreads()`, then move to the next tile along K.

Every element loaded from global memory is now used T times from shared memory, raising the intensity T-fold. With T = 32 that's about 8 FLOP/byte, plus whatever L2 saves.

```cuda norun
__global__ void gemm_tiled(const float *A, const float *B, float *C, int M, int N, int K) {
    __shared__ float As[T][T], Bs[T][T];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * T + ty, col = blockIdx.x * T + tx;
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += T) {
        As[ty][tx] = (row < M && k0 + tx < K) ? A[row * K + k0 + tx] : 0.0f;   // zero-pad the edges
        Bs[ty][tx] = (k0 + ty < K && col < N) ? B[(k0 + ty) * N + col] : 0.0f;
        __syncthreads();
        for (int k = 0; k < T; k++) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = acc;
}
```

In the inner loop, `As[ty][k]` is a broadcast across the warp (same ty, same k) and `Bs[k][tx]` reads consecutive banks: no conflicts.

:::quiz single
In a tiled GEMM with 32 × 32 tiles, how many times is each element loaded into shared memory used by the block?
- [ ] 1
- [x] 32
- [ ] 1024
- [ ] K
> Each element of an A tile is used by the 32 threads of its row of C, each element of a B tile by the 32 threads of its column.
:::

:::quiz multi
Why does the tiled kernel need two `__syncthreads()` per tile?
- [x] The first ensures the whole tile is loaded before anyone reads it
- [x] The second ensures nobody overwrites the tile while others are still reading it
- [ ] One for A and one for B
- [ ] They aren't needed when T = 32
> These are the read-after-write and write-after-read hazards of §8.1.
:::

:::exercise Tiling with ragged edges
Write `gemm_tiled16(const float *A, const float *B, float *C, int M, int N, int K)` with T = 16, launched with 16 × 16 blocks, correct for **any** M, N, K (pad out-of-range tile elements with zeros, and still execute every barrier).
```cuda starter
constexpr int T = 16;

__global__ void gemm_tiled16(const float *A, const float *B, float *C, int M, int N, int K) {
    __shared__ float As[T][T], Bs[T][T];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * T + ty, col = blockIdx.x * T + tx;
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += T) {
        As[ty][tx] = A[row * K + k0 + tx];
        Bs[ty][tx] = B[(k0 + ty) * N + col];
        __syncthreads();
        for (int k = 0; k < T; k++) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    C[row * N + col] = acc;
}
```
```cuda solution
constexpr int T = 16;

__global__ void gemm_tiled16(const float *A, const float *B, float *C, int M, int N, int K) {
    __shared__ float As[T][T], Bs[T][T];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * T + ty, col = blockIdx.x * T + tx;
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += T) {
        As[ty][tx] = (row < M && k0 + tx < K) ? A[row * K + k0 + tx] : 0.0f;
        Bs[ty][tx] = (k0 + ty < K && col < N) ? B[(k0 + ty) * N + col] : 0.0f;
        __syncthreads();
        for (int k = 0; k < T; k++) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = acc;
}
```
```cuda tests
#include <cmath>
int main() {
    int sizes[3][3] = {{16, 16, 16}, {33, 47, 19}, {5, 70, 100}};
    for (auto &sz : sizes) {
        int M = sz[0], N = sz[1], K = sz[2];
        float *A, *B, *C;
        cudaMallocManaged(&A, M * K * sizeof(float));
        cudaMallocManaged(&B, K * N * sizeof(float));
        cudaMallocManaged(&C, M * N * sizeof(float));
        for (int i = 0; i < M * K; i++) A[i] = ((i * 3) % 11) - 5;
        for (int i = 0; i < K * N; i++) B[i] = ((i * 7) % 13) * 0.25f;
        gemm_tiled16<<<dim3((N + T - 1) / T, (M + T - 1) / T), dim3(T, T)>>>(A, B, C, M, N, K);
        CHECK_CUDA(cudaDeviceSynchronize());
        int bad = 0;
        for (int r = 0; r < M; r++)
            for (int c = 0; c < N; c++) {
                float s = 0;
                for (int k = 0; k < K; k++) s += A[r * K + k] * B[k * N + c];
                bad += std::fabs(C[r * N + c] - s) > 1e-3f * (1 + std::fabs(s));
            }
        CHECK_INT(bad, 0);
        cudaFree(A); cudaFree(B); cudaFree(C);
    }
    return CM_DONE();
}
```
- **L6** No early return: threads outside C still help load tiles and must reach every `__syncthreads()`. The starter's early return made barriers undefined for edge blocks.
- **L8–L9** Zero-padding: an out-of-range element contributes 0 to every dot product, so the inner loop needs no bounds checks. The starter read beyond the matrices whenever K, M or N wasn't a multiple of 16.
- **L14** Only threads that own a real element of C write it.
:::

## 15.4 Register blocking

Tiling moves reuse into shared memory, but each multiply-add still needs two shared-memory loads: the inner loop is bound by shared-memory bandwidth, not arithmetic. The next step moves reuse into **registers**: each thread computes a small TM × TN tile of C (say 4 × 4 or 8 × 8).

For each k in the shared tile, a thread loads TM values of A and TN values of B into registers and performs TM × TN multiply-adds. With 8 × 8 that's 64 FMAs for 16 shared loads, a 4:1 ratio instead of 1:2. The block tile grows accordingly (64 × 64 or 128 × 128), raising the DRAM intensity too.

Further refinements used by production kernels:

- **Vectorised loads** (`float4`) for the global → shared copies and shared → register reads.
- **Transposing A in shared memory** so that each thread's TM values of A are contiguous.
- **Double buffering**: load the next tile from global memory into registers while computing the current one, hiding latency. Ampere's `cp.async` copies global → shared asynchronously.
- **Warp tiling**: an intermediate level so that each warp works on a sub-tile, improving register-to-shared-memory locality.
- **Tensor cores** (Module 23): hardware matrix-multiply units, 4–16× faster than FMA units for half precision.

:::quiz single
Why does register blocking speed up a shared-memory-tiled GEMM?
- [ ] It reduces global memory traffic only
- [x] Each value loaded from shared memory feeds several multiply-adds held in registers
- [ ] Registers are larger than shared memory
- [ ] It removes the need for barriers
> The inner loop's bottleneck shifts from shared-memory loads to FMAs.
:::

:::quiz multi
What are the costs of a large per-thread tile (e.g. 8 × 8 outputs)?
- [x] More registers per thread, so lower occupancy
- [x] Larger block tiles, so more shared memory per block
- [x] Larger edge effects for matrices whose sizes aren't tile multiples
- [ ] More global memory traffic
> Global traffic goes down; resource use per thread goes up.
:::

:::exercise Matrix–vector with a warp per row
GEMV, `y = A·x` with A of size M × N, is memory-bound however you write it: each element of A is used once. The best you can do is read A at full bandwidth. Write `gemv_warp(const float *A, const float *x, float *y, int M, int N)`, in which each **warp** computes one row: lanes stride through the row by 32 (coalesced), then reduce their partial sums with `__shfl_down_sync`, and lane 0 writes `y[row]`. Launch with 128-thread blocks (4 rows per block).
```cuda starter
__global__ void gemv_warp(const float *A, const float *x, float *y, int M, int N) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (row >= M) return;
    float s = 0.0f;
    for (int j = lane; j < N; j += 32) s += A[(size_t)row * N + j] * x[j];
    for (int o = 16; o > 0; o /= 2) s += __shfl_down_sync(0xffffffff, s, o);
    y[row] = s;
}
```
```cuda solution
__global__ void gemv_warp(const float *A, const float *x, float *y, int M, int N) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (row >= M) return;
    float s = 0.0f;
    for (int j = lane; j < N; j += 32) s += A[(size_t)row * N + j] * x[j];
    for (int o = 16; o > 0; o /= 2) s += __shfl_down_sync(0xffffffff, s, o);
    if (lane == 0) y[row] = s;
}
```
```cuda tests
#include <cmath>
int main() {
    const int M = 301, N = 777;
    float *A, *x, *y;
    cudaMallocManaged(&A, M * N * sizeof(float));
    cudaMallocManaged(&x, N * sizeof(float));
    cudaMallocManaged(&y, M * sizeof(float));
    for (int i = 0; i < M * N; i++) A[i] = ((i * 13) % 17) * 0.125f;
    for (int j = 0; j < N; j++) x[j] = (j % 3) - 1;
    gemv_warp<<<(M * 32 + 127) / 128, 128>>>(A, x, y, M, N);
    CHECK_CUDA(cudaDeviceSynchronize());
    int bad = 0;
    for (int r = 0; r < M; r++) {
        double s = 0;
        for (int j = 0; j < N; j++) s += A[r * N + j] * x[j];
        bad += std::fabs(y[r] - s) > 1e-3 * (1 + std::fabs(s));
    }
    CHECK_INT(bad, 0);
    return CM_DONE();
}
```
- **L2–L4** One warp per row. Whole warps leave together (row depends only on the warp), so the full-mask shuffle below stays valid.
- **L6** Lane j reads elements j, j + 32, j + 64, … of the row: at every step the warp reads 32 consecutive floats, coalesced.
- **L7–L8** A shuffle reduction of the 32 partial sums. With `__shfl_down_sync` only lane 0 ends with the full sum, so only lane 0 may write. In the starter all 32 lanes wrote `y[row]`, and whichever wrote last (often a lane holding a partial sum) won. A one-thread-per-row GEMV would also be correct, but adjacent threads would read addresses N floats apart, wasting almost every byte fetched.
:::

:::exercise C = A·Bᵀ
Many applications store the second operand transposed (e.g. a layer's weights, or the keys in attention: scores = Q·Kᵀ). Write `gemm_abt(const float *A, const float *Bt, float *C, int M, int N, int K)`, where Bt is the N × K matrix Bᵀ (row-major), so `C[r][c] = Σ_k A[r][k]·Bt[c][k]`. Use 16 × 16 shared tiles; when loading the Bt tile, make the **global** read coalesced (consecutive threads read consecutive k) and store it so that the inner loop reads `Bs[k][tx]`.
```cuda starter
constexpr int T = 16;

__global__ void gemm_abt(const float *A, const float *Bt, float *C, int M, int N, int K) {
    __shared__ float As[T][T], Bs[T][T];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * T + ty, col = blockIdx.x * T + tx;
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += T) {
        As[ty][tx] = (row < M && k0 + tx < K) ? A[row * K + k0 + tx] : 0.0f;
        Bs[ty][tx] = (blockIdx.x * T + ty < N && k0 + tx < K) ? Bt[(blockIdx.x * T + ty) * K + k0 + tx] : 0.0f;
        __syncthreads();
        for (int k = 0; k < T; k++) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = acc;
}
```
```cuda solution
constexpr int T = 16;

__global__ void gemm_abt(const float *A, const float *Bt, float *C, int M, int N, int K) {
    __shared__ float As[T][T], Bs[T][T + 1];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * T + ty, col = blockIdx.x * T + tx;
    int bt_row = blockIdx.x * T + ty;
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += T) {
        As[ty][tx] = (row < M && k0 + tx < K) ? A[row * K + k0 + tx] : 0.0f;
        Bs[tx][ty] = (bt_row < N && k0 + tx < K) ? Bt[bt_row * K + k0 + tx] : 0.0f;
        __syncthreads();
        for (int k = 0; k < T; k++) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = acc;
}
```
```cuda tests
#include <cmath>
int main() {
    const int M = 40, N = 35, K = 50;
    float *A, *Bt, *C;
    cudaMallocManaged(&A, M * K * sizeof(float));
    cudaMallocManaged(&Bt, N * K * sizeof(float));
    cudaMallocManaged(&C, M * N * sizeof(float));
    for (int i = 0; i < M * K; i++) A[i] = ((i * 5) % 9) - 4;
    for (int i = 0; i < N * K; i++) Bt[i] = ((i * 11) % 7) * 0.5f;
    gemm_abt<<<dim3((N + T - 1) / T, (M + T - 1) / T), dim3(T, T)>>>(A, Bt, C, M, N, K);
    CHECK_CUDA(cudaDeviceSynchronize());
    int bad = 0;
    for (int r = 0; r < M; r++)
        for (int c = 0; c < N; c++) {
            float s = 0;
            for (int k = 0; k < K; k++) s += A[r * K + k] * Bt[c * K + k];
            bad += std::fabs(C[r * N + c] - s) > 1e-3f * (1 + std::fabs(s));
        }
    CHECK_INT(bad, 0);
    return CM_DONE();
}
```
- **L4** A padded `Bs` tile: it's written column-wise (`Bs[tx][ty]`), a strided pattern that would cause bank conflicts without the extra column.
- **L7** The thread's row **of Bt** to load: within the block, thread (tx, ty) loads row `blockIdx.x·16 + ty` of Bt, column `k0 + tx`.
- **L11** Consecutive tx read consecutive k of the same Bt row: coalesced. The value lands **transposed** in shared memory, at `Bs[k][n] = Bt[n][k]`, so the inner loop is unchanged. The starter already read Bt coalesced, but stored the tile **untransposed** (`Bs[ty][tx]` holds Bt[n][k] with n along y), so the inner loop paired the wrong elements. The naive alternative, reading `Bt[col·K + k0 + ty]` directly into `Bs[ty][tx]`, is correct but uncoalesced: consecutive threads would read addresses K floats apart.
:::

## 15.5 When to use cuBLAS

For any standard GEMM, use **cuBLAS** (you'll need your own machine: the browser runner can compile programs that use the CUDA libraries but can't execute them) (`cublasSgemm`, `cublasGemmEx` for mixed precision, `cublasLt` for fused epilogues). It contains hand-tuned kernels for every GPU generation, uses tensor cores automatically when the data types allow, and picks kernels by matrix shape. One catch: cuBLAS assumes **column-major** storage (the Fortran convention). For row-major C = A·B, compute Cᵀ = Bᵀ·Aᵀ, which in column-major terms means passing B first:

```cuda norun
// row-major C (M x N) = A (M x K) * B (K x N), using column-major cuBLAS
cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, N, A, K, &beta, C, N);
```

Write your own GEMM when you need to **fuse** work into it (an activation function, a reduction, a custom data type) or for odd shapes the library handles poorly. CUTLASS, NVIDIA's open-source template library, provides cuBLAS-quality building blocks for exactly that.

:::quiz single
cuBLAS uses column-major storage. How do you compute a row-major C = A·B with it?
- [ ] It's impossible without transposing the data in memory
- [x] Ask cuBLAS for Bᵀ·Aᵀ in its column-major view, which is C in row-major layout
- [ ] Pass `CUBLAS_ROW_MAJOR`
- [ ] Use `cublasSgemv`
> A row-major matrix is its own transpose in column-major order.
:::

:::quiz multi
When is writing your own GEMM kernel worthwhile?
- [x] When you can fuse an element-wise operation or reduction into it
- [x] For unusual data types or shapes the library doesn't handle well
- [ ] Whenever you need a fast standard SGEMM
- [x] To learn how GPUs reach peak performance
> For a standard SGEMM, cuBLAS is the baseline to beat, and rarely beaten.
:::

## Module project: the SGEMM ladder

**Goal.** Multiply two 2048 × 2048 matrices (17.2 GFLOP) with four kernels of increasing sophistication, and measure them on the T4:

1. `naive`: one output per thread;
2. `tiled32`: 32 × 32 shared-memory tiles;
3. `reg4x4`: 64 × 64 block tiles, 8-wide K tiles, 256 threads each computing a 4 × 4 output tile in registers;
4. `reg8x8`: 128 × 128 block tiles, 8-wide K tiles, 256 threads each computing an 8 × 8 tile, with `float4` loads and A transposed in shared memory.

Each kernel is checked against 2000 randomly chosen elements of C computed in double precision on the CPU, and timed with events. (The browser runner can't execute programs that use cuBLAS, so the library comparison is left for your own machine: add the `cublasSgemm` call of §15.5 and build with `-lcublas`.)

:::answer Full solution with line-by-line explanation
```cuda gpu
#include <cstdio>
#include <cmath>
#include <vector>
#include <algorithm>

__global__ void naive(const float *A, const float *B, float *C, int N) {
    int col = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y * blockDim.y + threadIdx.y;
    float acc = 0.0f;
    for (int k = 0; k < N; k++) acc += A[row * N + k] * B[k * N + col];
    C[row * N + col] = acc;
}

__global__ void tiled32(const float *A, const float *B, float *C, int N) {
    __shared__ float As[32][32], Bs[32][32];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * 32 + ty, col = blockIdx.x * 32 + tx;
    float acc = 0.0f;
    for (int k0 = 0; k0 < N; k0 += 32) {
        As[ty][tx] = A[row * N + k0 + tx];
        Bs[ty][tx] = B[(k0 + ty) * N + col];
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 32; k++) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    C[row * N + col] = acc;
}

__global__ void reg4x4(const float *A, const float *B, float *C, int N) {
    __shared__ float As[8][64], Bs[8][64];
    int t = threadIdx.x, tr = t / 16, tc = t % 16;
    int row0 = blockIdx.y * 64, col0 = blockIdx.x * 64;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < N; k0 += 8) {
        for (int i = t; i < 512; i += 256) {
            int r = i / 8, c = i % 8;
            As[c][r] = A[(row0 + r) * N + k0 + c];
            int br = i / 64, bc = i % 64;
            Bs[br][bc] = B[(k0 + br) * N + col0 + bc];
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 8; k++) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; i++) { a[i] = As[k][tr * 4 + i]; b[i] = Bs[k][tc * 4 + i]; }
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) C[(row0 + tr * 4 + i) * N + col0 + tc * 4 + j] = acc[i][j];
}

__global__ void __launch_bounds__(256) reg8x8(const float *A, const float *B, float *C, int N) {
    __shared__ float As[8][128], Bs[8][128];
    int t = threadIdx.x, tr = t / 16, tc = t % 16;
    int row0 = blockIdx.y * 128, col0 = blockIdx.x * 128;
    float acc[8][8] = {};
    int ar = t / 2, ac = (t % 2) * 4;
    int br = t / 32, bc = (t % 32) * 4;
    for (int k0 = 0; k0 < N; k0 += 8) {
        float4 va = *reinterpret_cast<const float4 *>(&A[(row0 + ar) * N + k0 + ac]);
        As[ac + 0][ar] = va.x; As[ac + 1][ar] = va.y; As[ac + 2][ar] = va.z; As[ac + 3][ar] = va.w;
        *reinterpret_cast<float4 *>(&Bs[br][bc]) = *reinterpret_cast<const float4 *>(&B[(k0 + br) * N + col0 + bc]);
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 8; k++) {
            float a[8], b[8];
            *reinterpret_cast<float4 *>(&a[0]) = *reinterpret_cast<const float4 *>(&As[k][tr * 8]);
            *reinterpret_cast<float4 *>(&a[4]) = *reinterpret_cast<const float4 *>(&As[k][tr * 8 + 4]);
            *reinterpret_cast<float4 *>(&b[0]) = *reinterpret_cast<const float4 *>(&Bs[k][tc * 8]);
            *reinterpret_cast<float4 *>(&b[4]) = *reinterpret_cast<const float4 *>(&Bs[k][tc * 8 + 4]);
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int j = 0; j < 8; j++) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < 8; i++) {
        float *c = &C[(row0 + tr * 8 + i) * N + col0 + tc * 8];
        *reinterpret_cast<float4 *>(c) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
        *reinterpret_cast<float4 *>(c + 4) = make_float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
    }
}

int main() {
    const int N = 2048;
    const double flops = 2.0 * N * N * N;
    std::vector<float> hA(N * N), hB(N * N);
    unsigned s = 1;
    for (auto *v : {&hA, &hB})
        for (float &x : *v) { s = s * 1664525u + 1013904223u; x = (s >> 9) / 8388608.0f - 0.5f; }
    float *A, *B, *C;
    cudaMalloc(&A, N * N * 4); cudaMalloc(&B, N * N * 4); cudaMalloc(&C, N * N * 4);
    cudaMemcpy(A, hA.data(), N * N * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(B, hB.data(), N * N * 4, cudaMemcpyHostToDevice);
    const int samples = 2000;
    std::vector<int> si(samples), sj(samples);
    std::vector<double> ref(samples);
    for (int t = 0; t < samples; t++) {
        s = s * 1664525u + 1013904223u; si[t] = s % N;
        s = s * 1664525u + 1013904223u; sj[t] = s % N;
        double d = 0;
        for (int k = 0; k < N; k++) d += (double)hA[si[t] * N + k] * hB[k * N + sj[t]];
        ref[t] = d;
    }
    std::vector<float> got(N * N);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    auto bench = [&](const char *name, auto launch) {
        launch();
        cudaMemcpy(got.data(), C, N * N * 4, cudaMemcpyDeviceToHost);
        double err = 0;
        for (int t = 0; t < samples; t++) err = std::max(err, std::fabs(got[si[t] * N + sj[t]] - ref[t]) / (std::fabs(ref[t]) + 1));
        float best = 1e30f;
        for (int r = 0; r < 3; r++) {
            cudaEventRecord(e0); launch(); cudaEventRecord(e1); cudaEventSynchronize(e1);
            float ms; cudaEventElapsedTime(&ms, e0, e1); best = std::min(best, ms);
        }
        printf("%-8s %8.2f ms %8.0f GFLOP/s  max rel. error %.1e\n", name, best, flops / (best * 1e-3) / 1e9, err);
    };
    bench("naive", [&] { naive<<<dim3(N / 16, N / 16), dim3(16, 16)>>>(A, B, C, N); });
    bench("tiled32", [&] { tiled32<<<dim3(N / 32, N / 32), dim3(32, 32)>>>(A, B, C, N); });
    bench("reg4x4", [&] { reg4x4<<<dim3(N / 64, N / 64), 256>>>(A, B, C, N); });
    bench("reg8x8", [&] { reg8x8<<<dim3(N / 128, N / 128), 256>>>(A, B, C, N); });
    cudaFree(A); cudaFree(B); cudaFree(C);
}
```
- **L1–L4** Headers.
- **L6–L11** The naive kernel, for square N divisible by 16 (no bounds checks needed).
- **L13–L27** 32 × 32 shared-memory tiles (§15.3), with an unrolled inner loop.
- **L29–L56** Register blocking with 4 × 4 outputs per thread. **L30**: tiles of 64 rows × 8 k of A and 8 k × 64 columns of B. **L31**: the 256 threads form a 16 × 16 grid, each owning a 4 × 4 patch of the 64 × 64 output tile. **L35–L40**: each thread loads two elements of each tile; A is stored **transposed** (`As[k][row]`), so that a thread's four A values for a given k are contiguous. **L43–L51**: for each k, load 4 values of A and 4 of B into registers, then do 16 FMAs: 8 shared loads for 16 FMAs. **L54–L55**: write the 16 outputs.
- **L58–L89** 8 × 8 outputs per thread on a 128 × 128 tile: each thread does 64 FMAs per 16 shared loads, and four `float4` loads replace sixteen scalar ones. **L66–L68**: each thread loads one `float4` of A (4 consecutive k of one row), scattering it transposed into `As`, and one `float4` of B. **L70–L81**: per k, four 16-byte shared loads fill `a[8]` and `b[8]`, then 64 FMAs. **L84–L88**: each row of the 8 × 8 patch is written as two `float4` stores. `__launch_bounds__(256)` lets the compiler use up to 255 registers, enough for the 64 accumulators plus operands.
- **L92–L101** Random matrices in [−0.5, 0.5) and device buffers.
- **L102–L111** The reference: 2000 random elements of C, each a 2048-term dot product computed in double precision on the CPU.
- **L112–L126** A benchmark helper: run once and check the sampled elements, then time the best of three runs and report GFLOP/s.
- **L127–L130** The four contestants.

On the Tesla T4 behind the browser runner, a run printed:

```text
naive       52.30 ms      328 GFLOP/s  max rel. error 1.1e-05
tiled32     15.97 ms     1075 GFLOP/s  max rel. error 1.1e-05
reg4x4       5.51 ms     3118 GFLOP/s  max rel. error 1.1e-05
reg8x8       4.02 ms     4276 GFLOP/s  max rel. error 1.1e-05
```

Each rung is a big step:

- **naive → tiled32: 3.3×.** Shared-memory tiles cut global traffic 32-fold, and the caches had already been absorbing much of the naive kernel's reuse.
- **tiled32 → reg4x4: 2.9×.** With one output per thread, the tiled kernel's inner loop does two shared-memory loads per FMA and is limited by shared-memory bandwidth. Sixteen outputs per thread reverse that ratio.
- **reg4x4 → reg8x8: 1.4×.** 64 outputs per thread, `float4` loads and larger tiles reach **4.3 TFLOP/s, 53% of the T4's 8.1 TFLOP/s peak**, 13× faster than the naive kernel.
- All four agree with the double-precision reference to about 10⁻⁵ relative error, as expected for 2048-term float dot products.

The remaining gap to the peak is what the techniques of §15.4 close: double buffering to overlap loads with arithmetic, warp tiling, and tuning tile sizes for the T4. cuBLAS's SGEMM typically reaches 70–90% of a GPU's FP32 peak on large matrices; and in FP16, the T4's tensor cores offer 65 TFLOP/s, eight times the FP32 peak (Module 23).
:::
