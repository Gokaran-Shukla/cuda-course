---
title: The CUDA Libraries: Thrust, CUB, cuBLAS, cuFFT, cuRAND, cuSPARSE
part: Part V · Libraries, Advanced Features and Numerics
focus: ★★★ Core
time: 12 h
summary: Most production GPU code calls libraries for the standard building blocks and writes custom kernels only for what's specific to the application. Thrust's containers, algorithms, iterators and execution policies; CUB's device-wide, block-wide and warp-wide primitives and its two-phase temporary-storage idiom; cuBLAS and the column-major convention (and the trick for row-major data); cuFFT plans, real-to-complex layouts and normalisation; cuRAND's host and device APIs and how to give every thread an independent stream; cuSPARSE's generic SpMV; and an overview of cuSOLVER, cuTENSOR, CUTLASS, cuDNN and libcu++. Project: CUB reduce, scan, radix sort and run-length encoding measured on the T4 against the course's hand-written kernels.
---

Every algorithm in Part III exists in a library, written by people who tune it for every GPU generation. Writing them yourself was how you learned what they do and what limits them; now use the libraries, and save your effort for the parts of your problem nobody else has written. This module tours the core libraries, with their conventions and traps.

A note on running the examples. **Thrust and CUB are header-only** and run in this course's playground (but their heavy templates compile slowly: a program using many algorithms can exceed the runner's 20-second compile limit, so keep browser experiments small). **cuBLAS, cuFFT, cuRAND and cuSPARSE are shared libraries**: their programs compile here, and the `gpu` examples below are checked by compiling them, but the browser runner can't load the libraries at run time. Run those examples on your own machine with `nvcc file.cu -lcublas` (or `-lcufft`, `-lcurand`, `-lcusparse`).

## 21.1 Thrust

Thrust is the C++ standard library for GPUs: containers (`thrust::device_vector`, `host_vector`), and algorithms (`transform`, `reduce`, `sort`, `scan`, `unique`, `copy_if`, `reduce_by_key`, ...) that dispatch to the GPU when given device iterators or the `thrust::device` execution policy.

```cuda gpu
#include <cstdio>
#include <thrust/device_vector.h>
#include <thrust/transform_reduce.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/functional.h>

int main() {
    const int n = 1 << 20;
    // sum of squares of 0..n-1 without storing anything: a counting iterator feeds a transform-reduce
    double s = thrust::transform_reduce(thrust::counting_iterator<int>(0), thrust::counting_iterator<int>(n),
                                        [] __device__(int i) { return (double)i * i; }, 0.0, thrust::plus<double>());
    thrust::device_vector<float> v(n, 1.0f);              // allocated and filled on the GPU
    float total = thrust::reduce(v.begin(), v.end());     // dispatches to the GPU
    printf("%.0f %.0f\n", s, total);
}
```

Things to know:

- **Fancy iterators** (`counting_iterator`, `constant_iterator`, `transform_iterator`, `zip_iterator`, `permutation_iterator`) generate or combine values on the fly, so algorithms can be fused without temporary arrays: the example above never stores the squares.
- Every Thrust call is a separate kernel (or several) and most **synchronise** with the host to return results. Reading a `device_vector` element (`v[i]`) from host code is a hidden device-to-host copy, so don't do it in a loop.
- `thrust::raw_pointer_cast(v.data())` gives a raw pointer for your own kernels; `thrust::device_pointer_cast` wraps one going the other way.
- Lambdas passed to algorithms need `__device__` (and `nvcc --extended-lambda`).

:::quiz single
What does `thrust::counting_iterator<int>(0)` store in memory?
- [ ] An array 0, 1, 2, …
- [x] Nothing but its current value; dereferencing it at position i yields i
- [ ] A device_vector
- [ ] A random sequence
> Fancy iterators compute their values on demand.
:::

:::quiz multi
Which statements about Thrust are true?
- [x] Algorithms run on the GPU when given device iterators or the `thrust::device` policy
- [x] Reading `v[i]` of a `device_vector` from the host costs a device-to-host copy
- [ ] Thrust calls are always fused into a single kernel
- [x] `raw_pointer_cast` lets you pass Thrust storage to your own kernels
> Each algorithm is at least one kernel; fusion comes from fancy iterators.
:::

## 21.2 CUB

CUB is the layer underneath Thrust, with finer control at three scopes:

- **Device-wide** (`cub::DeviceReduce`, `DeviceScan`, `DeviceRadixSort`, `DeviceSelect`, `DeviceRunLengthEncode`, `DeviceHistogram`, `DeviceSegmentedReduce`, ...): whole-array algorithms.
- **Block-wide** (`cub::BlockReduce`, `BlockScan`, `BlockLoad`, `BlockStore`, `BlockRadixSort`, ...): cooperative collectives you call **inside your own kernels**, with their shared memory declared via `typename BlockReduce::TempStorage`.
- **Warp-wide** (`cub::WarpReduce`, `WarpScan`): the shuffle patterns of Module 11, packaged.

Device-wide calls use the **two-phase** idiom: call once with a null temporary-storage pointer to learn how much scratch memory is needed, allocate it, then call again to do the work. You can allocate one buffer for several algorithms and reuse it, as the project does, so the hot path never calls `cudaMalloc`. All calls take an optional stream and are asynchronous.

```cuda gpu
#include <cub/cub.cuh>

__global__ void block_sums(const float *in, float *out) {
    using BlockReduce = cub::BlockReduce<float, 256>;
    __shared__ typename BlockReduce::TempStorage temp;    // CUB sizes the shared memory it needs
    float x = in[blockIdx.x * 256 + threadIdx.x];
    float s = BlockReduce(temp).Sum(x);                   // result valid in thread 0
    if (threadIdx.x == 0) out[blockIdx.x] = s;
}

int main() {
    float *in, *out;
    cudaMalloc(&in, 1024 * sizeof(float));
    cudaMalloc(&out, 4 * sizeof(float));
    cudaMemset(in, 0, 1024 * sizeof(float));
    block_sums<<<4, 256>>>(in, out);
    return cudaDeviceSynchronize() != cudaSuccess;
}
```

:::quiz single
Why do CUB device-wide algorithms take a `d_temp_storage` pointer that you first pass as `nullptr`?
- [ ] To make the call synchronous
- [x] The first call only reports how many bytes of scratch space the algorithm needs; you allocate it and call again to run the algorithm
- [ ] `nullptr` selects the CPU implementation
- [ ] To clear the output
> Allocation stays under your control and can be reused.
:::

## 21.3 cuBLAS

cuBLAS implements the BLAS (vector, matrix–vector and matrix–matrix operations) plus batched and mixed-precision extensions. Its conventions come from Fortran:

- Matrices are **column-major**: element (i, j) of an m × n matrix with leading dimension `ld` is at `A[i + j * ld]`.
- Every call takes a **handle** (`cublasCreate`) that carries the stream and settings; scalars α, β are passed by pointer (host or device, per `cublasSetPointerMode`).
- `cublasSgemm(handle, opA, opB, m, n, k, &alpha, A, lda, B, ldb, &beta, C, ldc)` computes C = α·op(A)·op(B) + β·C with C m × n.

**Row-major data.** C/C++ code usually stores matrices row-major. A row-major matrix read as column-major is its **transpose**. Since Cᵀ = Bᵀ·Aᵀ, you can compute a row-major C = A·B by asking cuBLAS for the column-major product **B·A** with the dimensions swapped: m = N, n = M, k = K, first operand B (ld = N), second A (ld = K), ld of C = N. No transposes or copies needed.

```cuda gpu
// nvcc-flags: -lcublas
#include <cstdio>
#include <cublas_v2.h>

int main() {
    const int M = 2, K = 3, N = 2;                       // row-major A (M x K), B (K x N), C (M x N)
    float hA[M * K] = {1, 2, 3, 4, 5, 6}, hB[K * N] = {1, 0, 0, 1, 1, 1}, hC[M * N];
    float *A, *B, *C;
    cudaMalloc(&A, sizeof hA); cudaMalloc(&B, sizeof hB); cudaMalloc(&C, sizeof hC);
    cudaMemcpy(A, hA, sizeof hA, cudaMemcpyHostToDevice);
    cudaMemcpy(B, hB, sizeof hB, cudaMemcpyHostToDevice);
    cublasHandle_t h;
    cublasCreate(&h);
    const float alpha = 1.0f, beta = 0.0f;
    // row-major C = A*B  ==  column-major C^T = B^T * A^T: pass B first, and swap M and N
    cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, N, A, K, &beta, C, N);
    cudaMemcpy(hC, C, sizeof hC, cudaMemcpyDeviceToHost);
    printf("%g %g / %g %g\n", hC[0], hC[1], hC[2], hC[3]);   // 4 5 / 10 11
    cublasDestroy(h);
}
```

For performance: use batched (`cublasSgemmStridedBatched`) calls for many small matrices; use `cublasGemmEx` / cuBLASLt for FP16, BF16, TF32 or INT8 with tensor cores (Module 23); and expect cuBLAS SGEMM to reach most of the FP32 peak, well beyond Module 15's 4.3 TFLOP/s hand-written kernel on large matrices.

:::quiz single
In column-major storage with leading dimension `ld`, where is element (i, j)?
- [ ] `A[i * ld + j]`
- [x] `A[i + j * ld]`
- [ ] `A[i + j]`
- [ ] `A[j * i + ld]`
> Columns are contiguous; `ld` is the distance between columns.
:::

:::exercise Row-major GEMM through cuBLAS
Write `GemmArgs rowmajor_gemm(int M, int N, int K)` returning the arguments to pass to `cublasSgemm` (with no transposes) so that it computes the row-major product C (M × N) = A (M × K) · B (K × N) of row-major arrays. `first_is_B` says whether B is passed as the first matrix operand.
```cuda starter
struct GemmArgs { int m, n, k, ld_first, ld_second, ldc; bool first_is_B; };

GemmArgs rowmajor_gemm(int M, int N, int K) {
    return GemmArgs{M, N, K, M, K, M, false};
}
```
```cuda solution
struct GemmArgs { int m, n, k, ld_first, ld_second, ldc; bool first_is_B; };

GemmArgs rowmajor_gemm(int M, int N, int K) {
    return GemmArgs{N, M, K, N, K, N, true};
}
```
```cuda tests
#include <vector>
// a tiny column-major reference SGEMM: C = A * B, A is m x k (lda), B is k x n (ldb)
void cm_gemm(int m, int n, int k, const float *A, int lda, const float *B, int ldb, float *C, int ldc) {
    for (int j = 0; j < n; j++)
        for (int i = 0; i < m; i++) {
            float s = 0;
            for (int p = 0; p < k; p++) s += A[i + p * lda] * B[p + j * ldb];
            C[i + j * ldc] = s;
        }
}
int main() {
    const int M = 3, N = 4, K = 5;
    std::vector<float> A(M * K), B(K * N), C(M * N), ref(M * N);
    for (int i = 0; i < M * K; i++) A[i] = (float)(i % 7) - 3;
    for (int i = 0; i < K * N; i++) B[i] = (float)(i % 5) - 2;
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            float s = 0;
            for (int p = 0; p < K; p++) s += A[i * K + p] * B[p * N + j];   // row-major reference
            ref[i * N + j] = s;
        }
    GemmArgs g = rowmajor_gemm(M, N, K);
    const float *first = g.first_is_B ? B.data() : A.data(), *second = g.first_is_B ? A.data() : B.data();
    cm_gemm(g.m, g.n, g.k, first, g.ld_first, second, g.ld_second, C.data(), g.ldc);
    int bad = 0;
    for (int i = 0; i < M * N; i++) bad += C[i] != ref[i];
    CHECK_INT(bad, 0);
    CHECK_INT(g.m, N);
    return CM_DONE();
}
```
- **L1** The arguments: the three GEMM dimensions, the leading dimensions of the two operands and of C, and the operand order.
- **L4** A row-major array read as column-major is the transpose, so cuBLAS sees Aᵀ (K × M, ld = K), Bᵀ (N × K, ld = N) and must produce Cᵀ (N × M, ld = N). Since Cᵀ = Bᵀ·Aᵀ, the call is m = N, n = M, k = K with **B first** (ld N) and A second (ld K), and ldc = N. The starter passed the row-major dimensions straight through, which computes a different product (and, with these leading dimensions, reads the wrong elements). The test runs both through a tiny column-major SGEMM and compares with a row-major reference.
:::

## 21.4 cuFFT

cuFFT computes discrete Fourier transforms in 1, 2 and 3 dimensions, batched, single or double precision:

1. Create a **plan** once for a given size, type and batch (`cufftPlan1d`, `cufftPlan2d`, `cufftPlanMany`): this chooses the algorithm and allocates work space, and is expensive.
2. Execute it as often as needed (`cufftExecC2C`, `cufftExecR2C`, `cufftExecC2R`, and `Z`/`D` versions for double); associate a stream with `cufftSetStream`.
3. `cufftDestroy` the plan.

Two conventions trip everyone up:

- **Real-to-complex layout.** The transform of n real values has Hermitian symmetry, so R2C stores only the **n/2 + 1** non-redundant complex outputs; in 2-D/3-D, only the **last** dimension is halved (nx × (ny/2 + 1) for an nx × ny real array).
- **No normalisation.** A forward then inverse transform multiplies the data by the number of points (n, or nx·ny·nz). Divide by it yourself, ideally fused into the next kernel.

Performance is best for sizes whose prime factors are 2, 3, 5 and 7.

```cuda gpu
// nvcc-flags: -lcufft
#include <cstdio>
#include <cufft.h>

int main() {
    const int n = 8;
    float h[n] = {1, 1, 1, 1, 0, 0, 0, 0};
    float *x;
    cufftComplex *X;
    cudaMalloc(&x, n * sizeof(float));
    cudaMalloc(&X, (n / 2 + 1) * sizeof(cufftComplex));       // only n/2 + 1 outputs for real input
    cudaMemcpy(x, h, sizeof h, cudaMemcpyHostToDevice);
    cufftHandle fwd, inv;
    cufftPlan1d(&fwd, n, CUFFT_R2C, 1);
    cufftPlan1d(&inv, n, CUFFT_C2R, 1);
    cufftExecR2C(fwd, x, X);
    cufftExecC2R(inv, X, x);                                    // round trip: x is now n times the input
    cudaMemcpy(h, x, sizeof h, cudaMemcpyDeviceToHost);
    printf("%g %g ... (divide by %d)\n", h[0], h[4], n);       // 8 0 ... (divide by 8)
    cufftDestroy(fwd);
    cufftDestroy(inv);
}
```

:::quiz single
A 2-D real-to-complex FFT of a 256 × 300 real array produces how many complex values?
- [ ] 256 × 300
- [ ] 128 × 300
- [x] 256 × 151
- [ ] 129 × 151
> Only the last dimension is halved: 300/2 + 1 = 151.
:::

:::exercise FFT bookkeeping
Write `int r2c_outputs(int nx, int ny)` returning the number of complex outputs of a 2-D real-to-complex FFT of an nx × ny real array (ny is the fastest-varying dimension), and a kernel `normalize(float *x, int count, int nx, int ny)` that divides each of `count` elements by the factor a forward + inverse round trip of that 2-D transform introduces.
```cuda starter
int r2c_outputs(int nx, int ny) { return nx * ny / 2 + 1; }

__global__ void normalize(float *x, int count, int nx, int ny) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) x[i] /= ny;
}
```
```cuda solution
int r2c_outputs(int nx, int ny) { return nx * (ny / 2 + 1); }

__global__ void normalize(float *x, int count, int nx, int ny) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) x[i] /= (float)nx * ny;
}
```
```cuda tests
int main() {
    CHECK_INT(r2c_outputs(256, 300), 256 * 151);
    CHECK_INT(r2c_outputs(4, 7), 4 * 4);
    CHECK_INT(r2c_outputs(1, 8), 5);
    const int nx = 4, ny = 6, n = nx * ny;
    float *x;
    cudaMallocManaged(&x, n * sizeof(float));
    for (int i = 0; i < n; i++) x[i] = 24.0f * i;            // as if after a round trip
    normalize<<<1, 64>>>(x, n, nx, ny);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_DBL(x[5], 5.0, 1e-6);
    CHECK_DBL(x[23], 23.0, 1e-6);
    return CM_DONE();
}
```
- **L1** Only the last (fastest) dimension is halved: nx rows of ny/2 + 1 complex values. The starter halved the total, which is only right when nx = 1.
- **L3–L6** cuFFT is unnormalised in every dimension, so a 2-D round trip multiplies by nx·ny. The starter divided by ny only. The multiplication is done in float to avoid overflowing int for large 3-D sizes.
:::

## 21.5 cuRAND

cuRAND generates pseudo-random (XORWOW, MRG32k3a, Philox4x32-10, MT19937) and quasi-random (Sobol) numbers, with uniform, normal, log-normal and Poisson distributions.

- The **host API** (`curandCreateGenerator`, `curandSetPseudoRandomGeneratorSeed`, `curandGenerateUniform(gen, ptr, n)`) fills a device array with numbers in one call. Simple and fast when you need a big array of randoms.
- The **device API** (`curand_init(seed, subsequence, offset, &state)` then `curand_uniform(&state)` inside kernels) generates numbers where they're used, with no array. Give each thread a **different subsequence** (usually its global index) so the streams are independent; initialising XORWOW states is slow, so initialise once and keep the states, or use Philox, whose state is cheap.

The principle behind Philox, **counter-based** generation, is worth knowing on its own: the random number is a hash of (seed, stream, counter), so any thread can produce the k-th number of its own stream directly, with no state at all. The project and Module 14 use a small hash of this kind.

```cuda gpu
// nvcc-flags: -lcurand
#include <cstdio>
#include <curand.h>
#include <curand_kernel.h>

__global__ void walk(float *out, unsigned long long seed, int steps) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    curandStatePhilox4_32_10_t st;
    curand_init(seed, tid, 0, &st);                 // subsequence = thread index: independent streams
    float x = 0;
    for (int s = 0; s < steps; s++) x += curand_normal(&st);
    out[tid] = x;
}

int main() {
    float *u, *w;
    cudaMalloc(&u, 1024 * sizeof(float));
    cudaMalloc(&w, 1024 * sizeof(float));
    curandGenerator_t g;                            // host API: fill an array in one call
    curandCreateGenerator(&g, CURAND_RNG_PSEUDO_PHILOX4_32_10);
    curandSetPseudoRandomGeneratorSeed(g, 1234);
    curandGenerateUniform(g, u, 1024);
    walk<<<4, 256>>>(w, 1234, 100);                 // device API: generate inside the kernel
    float h[2];
    cudaMemcpy(h, w, sizeof h, cudaMemcpyDeviceToHost);
    printf("%f %f\n", h[0], h[1]);
    curandDestroyGenerator(g);
}
```

:::quiz multi
Which practices give independent random streams per thread with cuRAND's device API?
- [x] `curand_init(seed, thread_index, 0, &state)`, the same seed with a different subsequence per thread
- [ ] `curand_init(seed, 0, 0, &state)` in every thread
- [x] A counter-based generator such as Philox, keyed by thread index
- [ ] Seeding each thread with `seed + thread_index` and subsequence 0, which guarantees independence
> Different seeds aren't guaranteed to give uncorrelated streams; different subsequences are.
:::

:::exercise A counter-based random stream per thread
Write `__device__ float rand01(unsigned seed, unsigned stream, unsigned k)` returning the k-th uniform number in [0, 1) of stream `stream`, using the provided `hash32`, and a kernel `fill_uniform(float *out, unsigned seed, int per_thread, int threads)` in which thread t writes its first `per_thread` numbers to `out[t * per_thread + k]`. Different threads must produce different streams.
```cuda starter
__host__ __device__ unsigned hash32(unsigned x) {
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
    return x;
}

__device__ float rand01(unsigned seed, unsigned stream, unsigned k) {
    return (hash32(hash32(seed) ^ k) >> 8) * (1.0f / 16777216.0f);
}

__global__ void fill_uniform(float *out, unsigned seed, int per_thread, int threads) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= threads) return;
    for (int k = 0; k < per_thread; k++) out[t * per_thread + k] = rand01(seed, t, k);
}
```
```cuda solution
__host__ __device__ unsigned hash32(unsigned x) {
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
    return x;
}

__device__ float rand01(unsigned seed, unsigned stream, unsigned k) {
    return (hash32(hash32(hash32(seed) ^ stream) ^ k) >> 8) * (1.0f / 16777216.0f);
}

__global__ void fill_uniform(float *out, unsigned seed, int per_thread, int threads) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= threads) return;
    for (int k = 0; k < per_thread; k++) out[t * per_thread + k] = rand01(seed, t, k);
}
```
```cuda tests
#include <cmath>
int main() {
    const int threads = 256, per = 64, n = threads * per;
    float *out;
    cudaMallocManaged(&out, n * sizeof(float));
    fill_uniform<<<2, 128>>>(out, 42, per, threads);
    CHECK_CUDA(cudaDeviceSynchronize());
    int same = 0;
    for (int t = 1; t < threads; t++) same += out[t * per] == out[0];
    CHECK_INT(same, 0);                                    // streams must differ
    double mean = 0, var = 0;
    for (int i = 0; i < n; i++) mean += out[i];
    mean /= n;
    for (int i = 0; i < n; i++) var += (out[i] - mean) * (out[i] - mean);
    var /= n;
    CHECK_DBL(mean, 0.5, 0.01);
    CHECK_DBL(var, 1.0 / 12, 0.005);                      // uniform variance
    int lo = 0;
    for (int i = 0; i < n; i++) lo += out[i] < 0.0f || out[i] >= 1.0f;
    CHECK_INT(lo, 0);
    return CM_DONE();
}
```
- **L1–L4** The integer hash (a well-mixed bijection on 32-bit values).
- **L7** Hash the seed, mix in the **stream** and hash again, then mix in the counter k and hash once more. Keep the top 24 bits and scale by 2⁻²⁴, which gives a float in [0, 1) with every value exactly representable. The starter ignored `stream`, so every thread produced the identical sequence: a Monte Carlo run with 10 000 threads would then use only 64 distinct points, and its error would not shrink with more threads.
- **L10–L14** Thread t writes its own k-th numbers. No state is stored, so any thread could jump straight to any k: that's the advantage of counter-based generators.
:::

## 21.6 cuSPARSE and the rest

**cuSPARSE** provides sparse operations through a **generic API**: describe matrices and vectors once (`cusparseCreateCsr`, `cusparseCreateDnVec`), query a buffer size, then call `cusparseSpMV`, `cusparseSpMM` (sparse × dense), `cusparseSpGEMM` (sparse × sparse) or `cusparseSpSV` (triangular solve). It picks among the SpMV strategies of Module 17, including merge-based load balancing.

```cuda gpu
// nvcc-flags: -lcusparse
#include <cstdio>
#include <cusparse.h>

int main() {
    // the 4 x 4 example matrix of Module 17 in CSR
    int hrp[5] = {0, 2, 3, 6, 7}, hcol[7] = {0, 3, 1, 0, 2, 3, 3};
    float hval[7] = {10, 2, 3, 1, 4, 5, 6}, hx[4] = {1, 2, 3, 4}, hy[4];
    int *rp, *col;
    float *val, *x, *y;
    cudaMalloc(&rp, sizeof hrp); cudaMalloc(&col, sizeof hcol); cudaMalloc(&val, sizeof hval);
    cudaMalloc(&x, sizeof hx); cudaMalloc(&y, sizeof hy);
    cudaMemcpy(rp, hrp, sizeof hrp, cudaMemcpyHostToDevice);
    cudaMemcpy(col, hcol, sizeof hcol, cudaMemcpyHostToDevice);
    cudaMemcpy(val, hval, sizeof hval, cudaMemcpyHostToDevice);
    cudaMemcpy(x, hx, sizeof hx, cudaMemcpyHostToDevice);
    cusparseHandle_t h;
    cusparseCreate(&h);
    cusparseSpMatDescr_t A;
    cusparseDnVecDescr_t vx, vy;
    cusparseCreateCsr(&A, 4, 4, 7, rp, col, val, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                      CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
    cusparseCreateDnVec(&vx, 4, x, CUDA_R_32F);
    cusparseCreateDnVec(&vy, 4, y, CUDA_R_32F);
    const float alpha = 1.0f, beta = 0.0f;
    size_t bytes = 0;
    void *buf = nullptr;
    cusparseSpMV_bufferSize(h, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, A, vx, &beta, vy, CUDA_R_32F,
                            CUSPARSE_SPMV_ALG_DEFAULT, &bytes);
    cudaMalloc(&buf, bytes);
    cusparseSpMV(h, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, A, vx, &beta, vy, CUDA_R_32F,
                 CUSPARSE_SPMV_ALG_DEFAULT, buf);
    cudaMemcpy(hy, y, sizeof hy, cudaMemcpyDeviceToHost);
    printf("%g %g %g %g\n", hy[0], hy[1], hy[2], hy[3]);    // 18 6 33 24
    cusparseDestroySpMat(A); cusparseDestroyDnVec(vx); cusparseDestroyDnVec(vy); cusparseDestroy(h);
}
```

The wider ecosystem, briefly:

| Library | For |
|---|---|
| **cuSOLVER** | dense LU, QR, Cholesky, eigenvalues, SVD (LAPACK-like); sparse direct solvers |
| **cuTENSOR** | tensor contractions, reductions and permutations |
| **CUTLASS** | header-only C++ templates for writing your own GEMM-like kernels at cuBLAS speed, with fused epilogues |
| **cuDNN** | convolutions, attention, normalisation for deep learning |
| **NCCL** | multi-GPU collectives (Module 20) |
| **libcu++ / CCCL** | `cuda::std` (atomics, `<chrono>`, `<complex>`, `span`), `cuda::barrier`, `cuda::memcpy_async`; Thrust, CUB and libcu++ now ship together as the CUDA C++ Core Libraries |
| **AmgX** | algebraic multigrid and Krylov solvers |

:::quiz multi
You need to solve a dense 4000 × 4000 linear system, then run 1000 FFTs of length 4096, then sort 100 M key–value pairs. Which libraries fit?
- [x] cuSOLVER (LU factorisation and solve)
- [x] cuFFT with a batched plan
- [x] CUB `DeviceRadixSort::SortPairs` or `thrust::sort_by_key`
- [ ] cuRAND for the sort
> Pick the specialised library for each step.
:::

## Module project: CUB primitives versus the course's kernels

**Goal.** Measure CUB's device-wide reduce, inclusive scan, radix sort (6 key bits) and run-length encoding on 16 M elements on the T4, and compare with the hand-written kernels of Modules 12–14. It also demonstrates the shared temporary-storage pattern: four algorithms, one allocation sized for the largest.

The keys are products of two uniform numbers times 64, so small keys are much more common than large ones (a skewed distribution); run-length encoding of the sorted keys gives a 64-bin histogram.

It's a GPU program: open it in the playground and press Run. Its first compilation takes about 20 seconds, close to the runner's limit; if it times out, press Run again.

:::answer Full solution with line-by-line explanation
```cuda gpu
#include <cstdio>
#include <algorithm>
#include <cub/cub.cuh>

__host__ __device__ unsigned hash32(unsigned x) {
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
    return x;
}

__host__ __device__ float uniform(unsigned seed, unsigned i) { return (hash32(hash32(seed) ^ i) >> 8) * (1.0f / 16777216.0f); }

__global__ void fill(float *v, int *key, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { v[i] = uniform(1, i); key[i] = (int)(uniform(4, i) * uniform(5, i) * 64); }
}

struct Timer {
    cudaEvent_t a, b;
    Timer() { cudaEventCreate(&a); cudaEventCreate(&b); }
    void start() { cudaEventRecord(a); }
    float stop() { cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); return ms; }
};

template <class F> float timed(Timer &t, F f) { f(); t.start(); f(); return t.stop(); }

int main() {
    const int n = 1 << 24;
    Timer t;
    float *v, *scan, *sum;
    int *key, *sorted, *uniq, *count, *nruns;
    cudaMalloc(&v, n * 4); cudaMalloc(&scan, n * 4); cudaMalloc(&sum, 4);
    cudaMalloc(&key, n * 4); cudaMalloc(&sorted, n * 4);
    cudaMalloc(&uniq, 64 * 4); cudaMalloc(&count, 64 * 4); cudaMalloc(&nruns, 4);
    fill<<<(n + 255) / 256, 256>>>(v, key, n);

    size_t b1 = 0, b2 = 0, b3 = 0, b4 = 0;
    cub::DeviceReduce::Sum(nullptr, b1, v, sum, n);
    cub::DeviceScan::InclusiveSum(nullptr, b2, v, scan, n);
    cub::DeviceRadixSort::SortKeys(nullptr, b3, key, sorted, n, 0, 6);
    cub::DeviceRunLengthEncode::Encode(nullptr, b4, sorted, uniq, count, nruns, n);
    size_t tb = std::max(std::max(b1, b2), std::max(b3, b4));
    void *tmp;
    cudaMalloc(&tmp, tb);
    printf("CUB temporary storage: %.1f MiB (the largest of the four requests)\n", tb / 1048576.0);

    float ms = timed(t, [&] { cub::DeviceReduce::Sum(tmp, tb, v, sum, n); });
    float hs;
    cudaMemcpy(&hs, sum, 4, cudaMemcpyDeviceToHost);
    printf("CUB reduce:     %6.3f ms  %6.1f GB/s   mean %.5f\n", ms, n * 4 / ms / 1e6, hs / n);

    ms = timed(t, [&] { cub::DeviceScan::InclusiveSum(tmp, tb, v, scan, n); });
    float last;
    cudaMemcpy(&last, scan + n - 1, 4, cudaMemcpyDeviceToHost);
    printf("CUB scan:       %6.3f ms  %6.1f GB/s   last %.0f\n", ms, 2.0 * n * 4 / ms / 1e6, last);

    ms = timed(t, [&] { cub::DeviceRadixSort::SortKeys(tmp, tb, key, sorted, n, 0, 6); });
    printf("CUB sort:       %6.3f ms  %6.0f Mkeys/s (6 key bits)\n", ms, n / ms / 1e3);

    ms = timed(t, [&] { cub::DeviceRunLengthEncode::Encode(tmp, tb, sorted, uniq, count, nruns, n); });
    int hn, hc[64];
    cudaMemcpy(&hn, nruns, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hc, count, hn * 4, cudaMemcpyDeviceToHost);
    printf("CUB run-length: %6.3f ms  %d distinct keys; count[0] %d, count[%d] %d\n", ms, hn, hc[0], hn - 1, hc[hn - 1]);

    cudaError_t e = cudaGetLastError();
    printf("%s\n", e == cudaSuccess ? "ok" : cudaGetErrorString(e));
}
```
- **L1–L3** Headers; CUB is header-only.
- **L5–L10** A counter-based hash generator (as in the exercise): the i-th uniform number of stream `seed`.
- **L12–L15** Fill the input: uniform floats for reduce and scan; skewed integer keys in 0–63 for the sort.
- **L17–L24** An event timer, and `timed`, which runs a call once to warm up and then times a second run.
- **L27–L34** Allocate 16 M floats and keys plus small outputs, and fill them.
- **L36–L43** Phase one of the two-phase idiom for all four algorithms: query each one's scratch size, then allocate a single buffer large enough for any of them. They'll run one after another in the same stream, so they can share it.
- **L44** Report the scratch size.
- **L46–L49** Device-wide sum: bandwidth = bytes read ÷ time; the mean of uniform numbers should be 0.5.
- **L51–L54** Inclusive scan: reads and writes every element; the last prefix sum ≈ n/2.
- **L56–L57** Radix sort over only the 6 low key bits (`begin_bit = 0, end_bit = 6`): telling CUB how many bits matter saves passes.
- **L59–L63** Run-length encoding of the sorted keys gives the distinct keys and their counts, a histogram computed by sorting.
- **L65–L66** Check for errors.

Output (Tesla T4):

```text
CUB temporary storage: 2.8 MiB (the largest of the four requests)
CUB reduce:      0.259 ms   258.8 GB/s   mean 0.49998
CUB scan:        0.574 ms   233.8 GB/s   last 8388336
CUB sort:        1.925 ms    8716 Mkeys/s (6 key bits)
CUB run-length:  0.592 ms  64 distinct keys; count[0] 1352502, count[63] 2056
ok
```

Compared with the course's kernels:

- **Reduce**: 258.8 GB/s, the same as Module 12's best hand-written version (v6, 262.7 GB/s). Both are at the memory-bandwidth limit; once you're there, there's nothing left to win, and the library gets there with one line.
- **Scan**: 233.8 GB/s counting a read and a write per element, also at the bandwidth limit, using the decoupled look-back single-pass algorithm mentioned in Module 13.
- **Sort**: 16 M keys in 1.9 ms. Module 14's 4-bit radix sort managed 582 Mkeys/s over 32-bit keys with 8 passes; CUB, told that only 6 bits matter, sorts in a single pass. Passing `end_bit` is a free speed-up whenever you know your key range.
- **Run-length**: counts falling from 1.35 M for key 0 to about 2 thousand for key 63, as the product of two uniform numbers predicts (its density is −ln x, largest near 0).

**Extensions.** (1) Replace `SortKeys` with `SortPairs` carrying the original indices. (2) Time `cub::DeviceHistogram::HistogramEven` for the same 64 bins and compare with sort + run-length. (3) On your own machine, add a cuBLAS SGEMM of 2048 × 2048 matrices and compare with Module 15's 4.3 TFLOP/s. (4) Rewrite Module 12's block reduction using `cub::BlockReduce` and check it compiles to similar code with the PTX button.
:::
