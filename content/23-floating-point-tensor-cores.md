---
title: Floating Point, Mixed Precision and Tensor Cores
part: Part V · Libraries, Advanced Features and Numerics
focus: ★★★ Core
time: 11 h
summary: The numerics every GPU programmer needs. The IEEE-754 formats from FP64 down to FP8, machine epsilon and units in the last place; why parallel sums give different answers from serial ones, and compensated (Kahan) and pairwise summation; fused multiply–add; fast-math flags and intrinsics and what they cost in accuracy; denormals; reproducibility; half precision, bfloat16 and TF32; mixed precision (low-precision inputs, higher-precision accumulation) and loss scaling; and tensor cores, programmed through the WMMA API. Project: an FP16 tensor-core matrix multiplication on the T4 with WMMA, compared with FP32 CUDA cores for speed and for accuracy, with FP16 and FP32 accumulation.
---

GPUs made their name with single-precision arithmetic and now advertise their fastest numbers in formats with 8 or 16 bits. Using them well means knowing exactly what each format can represent, how errors grow, and when lower precision is harmless. This module covers the numerics and then the hardware that exploits it: tensor cores.

## 23.1 The formats

A binary floating-point number is (−1)^s × 1.f × 2^(e − bias): a sign bit, an exponent field e and a fraction f. The fraction width sets the **precision** (machine epsilon ε = 2^−(fraction bits), the gap between 1 and the next number); the exponent width sets the **range**.

| Format | Bits (sign/exp/frac) | ε | Largest | Typical use |
|---|---|---|---|---|
| FP64 (double) | 1/11/52 | 2.2 × 10⁻¹⁶ | 1.8 × 10³⁰⁸ | scientific codes needing accuracy |
| FP32 (float) | 1/8/23 | 1.2 × 10⁻⁷ | 3.4 × 10³⁸ | default GPU arithmetic |
| TF32 | 1/8/10 (in 19 bits) | 9.8 × 10⁻⁴ | 3.4 × 10³⁸ | tensor-core input format for FP32 data (Ampere+) |
| BF16 (bfloat16) | 1/8/7 | 7.8 × 10⁻³ | 3.4 × 10³⁸ | deep learning: float's range, little precision |
| FP16 (half) | 1/5/10 | 9.8 × 10⁻⁴ | 65 504 | deep learning, graphics; small range |
| FP8 E4M3 / E5M2 | 1/4/3, 1/5/2 | 0.125 / 0.25 | 448 / 57 344 | inference and training on Hopper and later |

Values smaller than the smallest normal number become **subnormals** (gradual underflow, losing precision) and then zero. The float widget shows the bits of any value:

:::widget floatbits
:::

A useful unit of error is the **ULP** (unit in the last place): the spacing between adjacent representable numbers at a given magnitude. Correctly rounded operations (+, −, ×, ÷, sqrt in IEEE mode) are within 0.5 ULP; CUDA's `sinf`, `expf` etc. are documented within 1–4 ULP; the intrinsics `__sinf`, `__expf` trade accuracy for speed (§23.3).

:::quiz single
Why is bfloat16 popular for training neural networks even though it has fewer fraction bits than FP16?
- [ ] It's more precise
- [x] It has float's 8-bit exponent, hence float's range, so gradients and activations rarely overflow or underflow
- [ ] It's the only format tensor cores support
- [ ] It uses less memory than FP16
> FP16's largest value is 65 504; BF16 reaches 3.4 × 10³⁸.
:::

:::quiz multi
Which statements are true?
- [x] FP32's machine epsilon is about 1.2 × 10⁻⁷
- [x] FP16 can't represent 100 000
- [x] Adding 1 to 2²⁴ in FP32 gives 2²⁴ back unchanged
- [ ] TF32 has more fraction bits than FP32
> 2²⁴ + 1 isn't representable in a 24-bit significand.
:::

:::exercise Distance in ULPs
Write `__host__ __device__ int ulp_distance(float a, float b)` returning how many representable floats lie between a and b (0 if equal, 1 for neighbours), for finite a and b of **any sign**. Treat +0 and −0 as equal. (Hint: map each float's bit pattern to an integer that increases monotonically with the value.)
```cuda starter
#include <cstring>

__host__ __device__ int bits(float x) { int i; memcpy(&i, &x, 4); return i; }

__host__ __device__ int ulp_distance(float a, float b) {
    int ia = bits(a), ib = bits(b);
    return ia > ib ? ia - ib : ib - ia;
}
```
```cuda solution
#include <cstring>

__host__ __device__ int bits(float x) { int i; memcpy(&i, &x, 4); return i; }

__host__ __device__ int ordered(float x) {
    int i = bits(x);
    return i < 0 ? (int)(0x80000000u - (unsigned)i) : i;
}

__host__ __device__ int ulp_distance(float a, float b) {
    long long d = (long long)ordered(a) - ordered(b);
    return (int)(d < 0 ? -d : d);
}
```
```cuda tests
#include <cmath>
int main() {
    CHECK_INT(ulp_distance(1.0f, 1.0f), 0);
    CHECK_INT(ulp_distance(1.0f, std::nextafter(1.0f, 2.0f)), 1);
    CHECK_INT(ulp_distance(-0.0f, 0.0f), 0);
    CHECK_INT(ulp_distance(-1e-45f, 1e-45f), 2);                 // smallest subnormals either side of zero
    CHECK_INT(ulp_distance(-1.0f, -std::nextafter(1.0f, 2.0f)), 1);
    CHECK_INT(ulp_distance(1.0f, 2.0f), 1 << 23);                // one binade = 2^23 floats
    CHECK_INT(ulp_distance(-1.0f, 1.0f), 2 * 0x3f800000);
    return CM_DONE();
}
```
- **L1–L3** `memcpy` reinterprets the float's bits as an int, and works in host and device code (`__float_as_int` is device-only); the compiler turns it into a plain register move.
- **L5–L8** For non-negative floats the bit patterns, read as integers, already increase with the value. Negative floats have the sign bit set (negative ints), and their magnitude bits increase as the value decreases, so map them to `0x80000000 − i`: −0 (bits `0x80000000`) maps to 0, the same as +0, and larger negative values map to more negative integers.
- **L10–L13** Subtract in 64-bit to avoid overflow (−max to +max is about 2³²), then take the absolute value. The starter subtracted raw bit patterns, which works only when both numbers have the same sign: −0 and +0 came out 2³¹ apart, and the two smallest subnormals either side of zero over two billion apart instead of 2.
:::

## 23.2 Rounding errors and summation

Floating-point addition isn't associative: (a + b) + c can differ from a + (b + c). A GPU reduction adds in a tree order, a CPU loop left to right, so their results differ in the last bits, and both differ from the exact sum. Neither is "wrong"; but errors can be large when many small numbers are added to a large running total: each addition loses the low bits of the small term. Summing n numbers left to right has a worst-case error growing like n·ε; a **pairwise** (tree) sum grows like log₂n · ε, which is one reason GPU reductions are often *more* accurate than naive CPU loops.

**Kahan (compensated) summation** keeps a running correction of the bits lost so far:

```cpp
float sum = 0, c = 0;               // c accumulates the lost low-order bits
for (int i = 0; i < n; i++) {
    float y = x[i] - c;             // add back what was lost last time
    float t = sum + y;              // big + small: low bits of y are lost here...
    c = (t - sum) - y;              // ...and recovered here (algebraically zero)
    sum = t;
}
```

Its error is about 2ε independent of n. Compilers must not simplify `(t − sum) − y` to 0, which is why fast-math flags (which permit reassociation) break it. Other tools: accumulate in a wider type (float data, double sum; FP16 data, FP32 sum, as tensor cores do), and sort or block the summation.

**Fused multiply–add.** `fmaf(a, b, c)` computes a·b + c with a single rounding. nvcc contracts `a * b + c` into an FMA by default (`--fmad=true`), so GPU results usually differ slightly from a CPU computing the product and sum separately, and are usually more accurate.

**Reproducibility.** Results depend on the order of operations, which depends on grid size, block size, atomics (whose order varies run to run) and library algorithm choices. For bit-reproducible results: avoid floating-point atomics for sums (use a fixed-order reduction), fix launch configurations, and use deterministic library modes (e.g. `CUBLAS_WORKSPACE_CONFIG`, cuBLAS's deterministic algorithms). Never compare floating-point results for exact equality across implementations; compare with a tolerance scaled to the expected error.

:::quiz single
A float sum of 10⁸ values computed with `atomicAdd` differs slightly from run to run. Why?
- [ ] Atomics are inaccurate
- [x] The order in which the atomics are applied varies between runs, and floating-point addition isn't associative
- [ ] The GPU's clock changes
- [ ] Memory errors
> Each order rounds differently.
:::

:::quiz multi
Which reduce the error of summing many floats?
- [x] Pairwise (tree) summation
- [x] Kahan compensated summation
- [x] Accumulating in double
- [ ] Compiling with `--use_fast_math`
> Fast math allows reassociation, which can defeat compensation.
:::

:::exercise Kahan summation
Write `kahan_sum(const float *x, int n, float *out)` (launched with one thread) that sums the array with compensated summation and writes the result to `*out`.
```cuda starter
__global__ void kahan_sum(const float *x, int n, float *out) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) sum += x[i];
    *out = sum;
}
```
```cuda solution
__global__ void kahan_sum(const float *x, int n, float *out) {
    float sum = 0.0f, c = 0.0f;
    for (int i = 0; i < n; i++) {
        float y = x[i] - c;
        float t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    *out = sum;
}
```
```cuda tests
int main() {
    const int n = (1 << 20) + 1;
    float *x, *out;
    cudaMallocManaged(&x, n * sizeof(float));
    cudaMallocManaged(&out, sizeof(float));
    x[0] = 1.0f;
    for (int i = 1; i < n; i++) x[i] = 1e-8f;      // each one alone is below half an ulp of 1.0
    kahan_sum<<<1, 1>>>(x, n, out);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_DBL(*out, 1.0 + (1 << 20) * 1e-8, 1e-6);  // 1.01048576
    return CM_DONE();
}
```
- **L2** The running sum and the compensation term (the low-order part lost so far, with its sign flipped).
- **L4** Correct the next term by what was lost before.
- **L5** Add it: when `sum` is large, the low bits of `y` are rounded away.
- **L6** `(t − sum)` is the part of `y` that actually made it into the sum; subtracting `y` leaves minus the part that was lost. In exact arithmetic this is 0, which is why it must not be "simplified".
- **L7** Advance. In the test, every 10⁻⁸ added to 1.0 is less than half an ULP of 1.0 (6 × 10⁻⁸), so the starter's plain loop never changes the sum from 1.0; Kahan recovers 1.0104858, correct to float precision.
:::

## 23.3 Fast math and intrinsics

`--use_fast_math` makes nvcc:

- use hardware approximations for `sinf`, `cosf`, `expf`, `logf`, `powf` (the `__sinf`-style intrinsics: a few instructions instead of dozens, with errors growing for large arguments: `__sinf(x)` is only accurate for |x| ≲ π);
- flush subnormals to zero (`-ftz=true`);
- use approximate division and square root (`-prec-div=false -prec-sqrt=false`).

That can be 2–10× faster in transcendental-heavy kernels, and harmful elsewhere (Kahan summation, codes relying on subnormals, iterative methods sensitive to rounding). You can also use intrinsics selectively: `__expf`, `__fdividef`, `__frsqrt_rn`, `rsqrtf`, and `sincospif`/`sinpif` (argument in units of π, both faster and more accurate). Measure accuracy and speed; don't assume either.

:::quiz single
What does `--use_fast_math` NOT do?
- [ ] Replace `sinf` with a fast hardware approximation
- [ ] Flush subnormals to zero
- [ ] Use approximate division
- [x] Use FP16 arithmetic automatically
> Precision of the data type doesn't change; operations get cheaper and less accurate.
:::

## 23.4 Half precision and bfloat16 in CUDA

`<cuda_fp16.h>` defines `__half` and `__half2` (two halves in 32 bits, processed together); `<cuda_bf16.h>` defines `__nv_bfloat16` and `__nv_bfloat162`. Conversions: `__float2half`, `__half2float`, `__float2bfloat16`, `__bfloat162float` (round to nearest even). Arithmetic on `__half2` (`__hadd2`, `__hfma2`) processes two values per instruction, doubling throughput on GPUs with fast FP16 (on the T4, FP16 math runs at twice the FP32 rate).

**Mixed precision** stores and moves data in 16 bits (half the memory traffic, so memory-bound kernels get up to 2× faster) while computing or accumulating in FP32 where accuracy needs it. In deep-learning training, it's paired with **loss scaling**: gradients are multiplied by a large factor before the backward pass so that small values don't underflow FP16, then divided out before the update. With BF16 this is usually unnecessary because of its range.

:::exercise Rounding to bfloat16
bfloat16 is simply the top 16 bits of a float. Write `__host__ __device__ float round_bf16(float x)` returning the float value of x rounded to the **nearest** bfloat16 (ties to even), using only integer operations on the bits. You may assume x is finite.
```cuda starter
#include <cstring>

__host__ __device__ float round_bf16(float x) {
    unsigned u;
    memcpy(&u, &x, 4);
    u &= 0xffff0000u;
    memcpy(&x, &u, 4);
    return x;
}
```
```cuda solution
#include <cstring>

__host__ __device__ float round_bf16(float x) {
    unsigned u;
    memcpy(&u, &x, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    u &= 0xffff0000u;
    memcpy(&x, &u, 4);
    return x;
}
```
```cuda tests
int main() {
    CHECK_DBL(round_bf16(1.0f), 1.0, 0);
    CHECK_DBL(round_bf16(1.006f), 1.0078125, 0);           // nearest bf16 is 1 + 2^-7, truncation gives 1
    CHECK_DBL(round_bf16(1.00390625f), 1.0, 0);            // exactly halfway: ties to even (1.0)
    CHECK_DBL(round_bf16(1.01171875f), 1.015625, 0);       // halfway, rounds up to the even neighbour
    CHECK_DBL(round_bf16(-3.14159f), -3.140625, 0);
    CHECK_DBL(round_bf16(3.39e38f), 3.3895313892515355e38, 1e31);
    return CM_DONE();
}
```
- **L4–L5** Copy the float's bits into an unsigned integer (`memcpy` works in host and device code).
- **L6** Rounding to nearest at bit 16: add just under half a unit of the kept part (`0x7fff`), plus 1 more if the lowest kept bit is odd. Exact halves therefore round up only when that makes the result even (ties to even); anything above half always carries into the kept bits, and a carry out of the fraction correctly bumps the exponent. The starter truncated (rounding toward zero), which is biased: every value moves toward zero, so errors accumulate instead of cancelling.
- **L7–L9** Clear the dropped bits and copy back; the result is exactly representable in bfloat16.
:::

## 23.5 Tensor cores

**Tensor cores** are units that compute a small matrix multiply–accumulate D = A·B + C per instruction: on the T4 (Turing), FP16 inputs with FP16 or FP32 accumulation, plus INT8 and INT4. Volta introduced them; Ampere added TF32, BF16 and FP64; Hopper adds FP8 and asynchronous warpgroup instructions. The T4's tensor cores peak at 65 TFLOP/s in FP16, against 8.1 TFLOP/s for its FP32 CUDA cores.

The portable C++ interface is **WMMA** (`<mma.h>`, namespace `nvcuda::wmma`), operating on **fragments** held collectively by a warp:

```cpp
using namespace nvcuda;
wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;   // a 16x16 tile of A
wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;                  // FP32 accumulator
wmma::fill_fragment(c, 0.0f);
wmma::load_matrix_sync(a, A_tile, lda);        // all 32 lanes cooperate
wmma::load_matrix_sync(b, B_tile, ldb);
wmma::mma_sync(c, a, b, c);                    // c += a * b on the tensor cores
wmma::store_matrix_sync(C_tile, c, ldc, wmma::mem_row_major);
```

Rules: all 32 threads of the warp must call these together (like a shuffle); the layout of elements inside a fragment is unspecified (use only element-wise operations on `frag.x[i]`); supported shapes for FP16 are 16×16×16, 32×8×16 and 8×32×16; pointers must be 256-bit aligned and leading dimensions multiples of 8 halves. Below WMMA, inline PTX `mma.sync` (and on Hopper `wgmma`) exposes more shapes and control; above it, cuBLAS and CUTLASS give near-peak tensor-core GEMMs without writing any of this.

Feeding tensor cores is the hard part: one `mma_sync` does 8192 FLOPs per warp, so the data for it must arrive very fast. Fast kernels stage tiles in shared memory (often with asynchronous copies), have each warp compute several output fragments to reuse loaded inputs (as the project's 2×2 version does), and avoid shared-memory bank conflicts with swizzled layouts.

:::quiz single
In WMMA, which threads must call `mma_sync`?
- [ ] Only lane 0
- [ ] Any subset of the block
- [x] All 32 threads of the warp, together
- [ ] All threads of the block
> Fragments are distributed across the warp.
:::

:::quiz multi
Why does the project's 2×2 WMMA kernel beat the 1-tile-per-warp version?
- [x] Each loaded A fragment is used for two products, and each B fragment for two, halving global loads per FLOP
- [x] More independent `mma_sync` operations per warp keep the tensor cores busier
- [ ] It uses a different instruction set
- [ ] It does fewer FLOPs
> Register blocking, as in Module 15, applied to fragments.
:::

## Module project: a tensor-core GEMM

**Goal.** Multiply two 2048 × 2048 matrices of uniform numbers in [−0.5, 0.5) four ways on the T4, checking 500 random entries against a double-precision CPU reference:

1. FP32 on CUDA cores, the shared-memory tiled kernel of Module 15;
2. FP16 inputs, FP32 accumulation, WMMA, each warp computing one 16 × 16 output tile;
3. the same with each warp computing a 32 × 32 output (2 × 2 fragments), reusing loaded fragments;
4. as 3, with FP16 accumulation.

It's a GPU program: open it in the playground and press Run.

:::answer Full solution with line-by-line explanation
```cuda gpu
#include <cstdio>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

constexpr int N = 2048;

__global__ void to_half(const float *x, __half *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

__global__ void tiled32(const float *A, const float *B, float *C) {
    __shared__ float As[32][32], Bs[32][32];
    int tx = threadIdx.x, ty = threadIdx.y, row = blockIdx.y * 32 + ty, col = blockIdx.x * 32 + tx;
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

__global__ void wmma_1x1(const __half *A, const __half *B, float *C) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int tr = warp / (N / 16), tc = warp % (N / 16);
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
    wmma::fill_fragment(c, 0.0f);
    for (int k = 0; k < N; k += 16) {
        wmma::load_matrix_sync(a, A + tr * 16 * N + k, N);
        wmma::load_matrix_sync(b, B + k * N + tc * 16, N);
        wmma::mma_sync(c, a, b, c);
    }
    wmma::store_matrix_sync(C + tr * 16 * N + tc * 16, c, N, wmma::mem_row_major);
}

__global__ void to_float(const __half *x, float *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __half2float(x[i]);
}

template <typename Acc>
__global__ void wmma_2x2(const __half *A, const __half *B, Acc *C) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int tr = warp / (N / 32), tc = warp % (N / 32);
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, Acc> c[2][2];
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) wmma::fill_fragment(c[i][j], (Acc)0);
    for (int k = 0; k < N; k += 16) {
        for (int i = 0; i < 2; i++) wmma::load_matrix_sync(a[i], A + (tr * 32 + i * 16) * N + k, N);
        for (int j = 0; j < 2; j++) wmma::load_matrix_sync(b[j], B + k * N + tc * 32 + j * 16, N);
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++) wmma::mma_sync(c[i][j], a[i], b[j], c[i][j]);
    }
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
            wmma::store_matrix_sync(C + (tr * 32 + i * 16) * N + tc * 32 + j * 16, c[i][j], N, wmma::mem_row_major);
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const size_t nn = (size_t)N * N;
    std::vector<float> hA(nn), hB(nn), hC(nn);
    unsigned s = 7;
    for (auto *v : {&hA, &hB})
        for (float &x : *v) { s = s * 1664525u + 1013904223u; x = (s >> 9) / 8388608.0f - 0.5f; }
    float *A, *B, *C;
    __half *Ah, *Bh, *Ch;
    cudaMalloc(&A, nn * 4); cudaMalloc(&B, nn * 4); cudaMalloc(&C, nn * 4);
    cudaMalloc(&Ah, nn * 2); cudaMalloc(&Bh, nn * 2); cudaMalloc(&Ch, nn * 2);
    cudaMemcpy(A, hA.data(), nn * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(B, hB.data(), nn * 4, cudaMemcpyHostToDevice);
    to_half<<<(nn + 255) / 256, 256>>>(A, Ah, (int)nn);
    to_half<<<(nn + 255) / 256, 256>>>(B, Bh, (int)nn);

    const int samples = 500;
    std::vector<int> si(samples), sj(samples);
    std::vector<double> ref(samples);
    for (int t = 0; t < samples; t++) {
        s = s * 1664525u + 1013904223u; si[t] = s % N;
        s = s * 1664525u + 1013904223u; sj[t] = s % N;
        double d = 0;
        for (int k = 0; k < N; k++) d += (double)hA[si[t] * N + k] * hB[k * N + sj[t]];
        ref[t] = d;
    }
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    auto bench = [&](const char *name, auto launch, bool half_out) {
        float ms = 1e30f;
        launch();
        for (int r = 0; r < 3; r++) {
            float t;
            cudaEventRecord(e0);
            launch();
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            cudaEventElapsedTime(&t, e0, e1);
            ms = std::min(ms, t);
        }
        if (half_out) to_float<<<(nn + 255) / 256, 256>>>(Ch, C, (int)nn);
        cudaMemcpy(hC.data(), C, nn * 4, cudaMemcpyDeviceToHost);
        double err = 0, scale = 0;
        for (int t = 0; t < samples; t++) {
            err = std::max(err, std::fabs(hC[si[t] * N + sj[t]] - ref[t]));
            scale = std::max(scale, std::fabs(ref[t]));
        }
        printf("%-30s %7.2f ms %7.0f GFLOP/s   max abs error %.1e (results up to %.1f)\n", name, ms,
               2.0 * N * N * N / (ms * 1e-3) / 1e9, err, scale);
    };
    bench("FP32 SIMT, tiled 32x32", [&] { tiled32<<<dim3(N / 32, N / 32), dim3(32, 32)>>>(A, B, C); }, false);
    bench("WMMA FP16, FP32 acc, 1 tile/warp", [&] { wmma_1x1<<<(N / 16) * (N / 16) / 4, 128>>>(Ah, Bh, C); }, false);
    bench("WMMA FP16, FP32 acc, 2x2/warp", [&] { wmma_2x2<float><<<(N / 32) * (N / 32) / 4, 128>>>(Ah, Bh, C); }, false);
    bench("WMMA FP16, FP16 acc, 2x2/warp", [&] { wmma_2x2<__half><<<(N / 32) * (N / 32) / 4, 128>>>(Ah, Bh, Ch); }, true);
    cudaError_t e = cudaGetLastError();
    printf("%s\n", e == cudaSuccess ? "ok" : cudaGetErrorString(e));
}
```
- **L1–L7** Headers: `<cuda_fp16.h>` for `__half`, `<mma.h>` for WMMA.
- **L9** The matrix size, a multiple of 32 so every tile is full.
- **L11–L14** Convert the FP32 inputs to FP16 on the GPU (round to nearest).
- **L16–L29** Module 15's tiled FP32 kernel, as the baseline.
- **L31–L44** One warp per 16 × 16 output tile: the warp's global index gives its tile row and column; it walks along K 16 at a time, loading a 16 × 16 tile of A and of B straight from global memory into fragments and accumulating with `mma_sync`, then stores the result.
- **L46–L49** Converts the FP16 results of version 4 back to float for checking.
- **L51–L69** Each warp computes a 32 × 32 output as 2 × 2 fragments: per K step it loads two A fragments and two B fragments and does four `mma_sync`s, so each loaded fragment is used twice. The accumulator type is a template parameter (float or half).
- **L72–L85** Random inputs on the host, device copies in FP32 and FP16.
- **L87–L96** The reference: 500 random entries of C computed in double from the FP32 inputs.
- **L99–L120** The benchmark: warm-up, best of three timed runs, then the largest absolute error over the sampled entries.
- **L121–L124** The four versions. The WMMA launches use 4 warps (128 threads) per block and one warp per output tile (or 2 × 2 tiles).
- **L125–L126** Check for errors.

Output (Tesla T4):

```text
FP32 SIMT, tiled 32x32           26.26 ms     654 GFLOP/s   max abs error 1.4e-05 (results up to 13.0)
WMMA FP16, FP32 acc, 1 tile/warp  7.74 ms    2220 GFLOP/s   max abs error 2.9e-03 (results up to 13.0)
WMMA FP16, FP32 acc, 2x2/warp     2.36 ms    7265 GFLOP/s   max abs error 2.9e-03 (results up to 13.0)
WMMA FP16, FP16 acc, 2x2/warp     2.29 ms    7514 GFLOP/s   max abs error 3.5e-02 (results up to 13.0)
```

**Speed.** With almost no tuning, tensor cores run 11× faster than the tiled FP32 kernel, and 1.7× faster than Module 15's best hand-tuned FP32 kernel (4.3 TFLOP/s). Register-blocking the fragments (2 × 2 per warp) gave 3.3× over one tile per warp, the same lesson as Module 15. Still, 7.3 TFLOP/s is only 11% of the T4's 65 TFLOP/s tensor peak: these kernels load every fragment from global memory (through L1/L2), and the tensor cores spend most of their time waiting. Shared-memory staging, larger warp tiles and asynchronous copies close the gap, which is what cuBLAS and CUTLASS do.

Cloud GPU timings vary from run to run. An earlier run of this same program measured 3.6 TFLOP/s for the 2 × 2 version and 536 GFLOP/s for the FP32 baseline; Module 15 measured the tiled kernel at 1075 GFLOP/s. Compare kernels within one run, as here, and repeat runs before drawing conclusions from absolute numbers.

**Accuracy.** The error comes almost entirely from rounding the **inputs** to FP16 (ε ≈ 10⁻³): 2.9 × 10⁻³ against FP32's 1.4 × 10⁻⁵, about 200 times larger, for results up to 13. Accumulating in FP16 as well makes it another 12 times worse (3.5 × 10⁻²), because each of the 2048 additions rounds to FP16's 11-bit significand. Here it bought almost no speed (FP16 and FP32 accumulation run at the same rate on the T4's tensor cores), so FP32 accumulation is the right default. Whether 3 × 10⁻³ is acceptable depends on the application: fine for neural networks and many iterative methods, not for a final answer that needs 6 digits. Mixed-precision **iterative refinement** gets both: solve fast in low precision, compute the residual in high precision, correct, repeat.

**Extensions.** (1) Stage A and B tiles in shared memory, with each block of 8 warps computing a 128 × 128 output, and measure. (2) Try 4 × 2 fragments per warp. (3) Split each FP32 input into a "high" FP16 part and a "low" FP16 remainder and use three tensor-core products to recover near-FP32 accuracy (the idea behind error-compensated tensor-core GEMM). (4) On your own machine, compare with `cublasGemmEx` using `CUDA_R_16F` inputs and `CUBLAS_COMPUTE_32F`.
:::
