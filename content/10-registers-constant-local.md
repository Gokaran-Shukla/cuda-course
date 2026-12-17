---
title: Registers, Constant Memory, Local Memory and Spills
part: Part II · The GPU Execution and Memory Model ★
focus: ★★★ Core
time: 10 h
summary: The fastest memory is the one closest to the arithmetic. How the compiler allocates registers and how to read its report (-Xptxas -v, cudaFuncGetAttributes); the register–occupancy trade-off and the tools to control it (__launch_bounds__, -maxrregcount); local memory, register spills and the dynamically indexed arrays that silently land there; constant memory and its broadcast cache, and when it serialises; the read-only data path and texture objects with free hardware interpolation; and thread coarsening, giving each thread several outputs to raise instruction-level parallelism and reuse data in registers. Project: an FIR filter bank with taps in constant memory and a register sliding window, timed on the T4 against a naive version.
---

Every kernel's data passes through registers: operands come from registers and results go to registers. A load from global memory takes hundreds of cycles; a register read takes none. This module is about keeping as much as possible in registers and the small, specialised memories next to them, and about the traps that silently push data out of registers into slow memory.

## 10.1 Registers and the compiler's report

Each SM has 65 536 32-bit registers, divided among its resident threads. Automatic scalar variables of a kernel (`int i`, `float acc`) live in registers. The compiler decides how many each thread needs, from 16 up to 255. Ask it:

```bash
nvcc -O2 -arch=sm_75 -Xptxas -v kernel.cu
# ptxas info : Compiling entry function '_Z6kernelPfi' for 'sm_75'
# ptxas info : Function properties for _Z6kernelPfi
#     0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
# ptxas info : Used 18 registers, 356 bytes cmem[0]
```

At run time, `cudaFuncGetAttributes` reports the same: `numRegs`, `localSizeBytes`, `sharedSizeBytes`.

Registers and occupancy trade against each other (§6.5): with 64 registers per thread, a T4 SM holds 1024 threads (100%); with 128, only 512 (50%). Two ways to steer the compiler:

- `__launch_bounds__(MAX_THREADS_PER_BLOCK, MIN_BLOCKS_PER_SM)` on a kernel says how it will be launched, so the compiler limits registers enough to fit that many blocks. This is the precise, per-kernel tool.
- `-maxrregcount=N` caps registers for every kernel in the file: a blunt instrument.

Capping registers too hard forces **spills** (next section), which can cost more than the lost occupancy.

```cuda
#include <cstdio>

__global__ void light(float *x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = 2.0f * x[i] + 1.0f;
}

__global__ void __launch_bounds__(256, 4) heavy(float *x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = x[i], b = a * a, c = b * a, d = c * a, e = d * a;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < 16; k++) { s += a * b - c; a += d; b *= e; c -= s; d += 0.5f * b; e = e * 0.999f + c; }
    x[i] = s;
}

int main() {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, light);
    printf("light: %d registers, %zu bytes local\n", fa.numRegs, fa.localSizeBytes);
    cudaFuncGetAttributes(&fa, heavy);
    printf("heavy: %d registers, %zu bytes local\n", fa.numRegs, fa.localSizeBytes);
}
```

(The emulator prints placeholder numbers; press ▶ Run to see the T4's.)

:::quiz single
A kernel uses 96 registers per thread and 256-thread blocks. How many blocks fit on a T4 SM by registers alone?
- [ ] 1
- [x] 2
- [ ] 4
- [ ] 8
> 96 × 256 = 24 576 registers per block; 65 536 / 24 576 = 2.67, so 2 blocks (50% occupancy).
:::

:::quiz multi
What does `__launch_bounds__(256, 4)` tell the compiler?
- [x] The kernel is never launched with more than 256 threads per block
- [x] It should use few enough registers that 4 such blocks fit on an SM
- [ ] To launch exactly 4 blocks
- [ ] To use 256 registers per thread
> It's a promise and a hint: launching with more than 256 threads then fails.
:::

:::exercise A register budget
Write `int max_regs_per_thread(int threads_per_block, int blocks_per_sm)` for a T4: the largest register count per thread that still lets `blocks_per_sm` blocks fit on one SM. Registers are allocated **per warp** in units of 256 (so a thread's count is effectively rounded up to a multiple of 8), the SM has 65 536, and a thread can't use more than 255. Return 0 if even the minimum doesn't fit.
```cuda starter
int max_regs_per_thread(int threads_per_block, int blocks_per_sm) {
    return 65536 / (threads_per_block * blocks_per_sm);
}
```
```cuda solution
int max_regs_per_thread(int threads_per_block, int blocks_per_sm) {
    int warps = (threads_per_block + 31) / 32 * blocks_per_sm;
    int per_warp = 65536 / warps;
    per_warp = per_warp / 256 * 256;
    int per_thread = per_warp / 32;
    if (per_thread > 255) per_thread = 255;
    return per_thread < 8 ? 0 : per_thread;
}
```
```cuda tests
int main() {
    CHECK_INT(max_regs_per_thread(256, 4), 64);
    CHECK_INT(max_regs_per_thread(256, 2), 128);
    CHECK_INT(max_regs_per_thread(256, 1), 255);       // capped
    CHECK_INT(max_regs_per_thread(128, 5), 96);        // 102.4 -> whole units of 8
    CHECK_INT(max_regs_per_thread(96, 7), 96);         // 3 warps per block
    CHECK_INT(max_regs_per_thread(1024, 9), 0);        // under one 256-register unit per warp: impossible
    return CM_DONE();
}
```
- **L2** Resources are counted in warps: a 96-thread block is 3 warps.
- **L3–L4** Registers available to each warp, rounded **down** to the allocation unit of 256. The starter divided threads straight into the register file and ignored both the granularity and the 255 cap.
- **L5** A warp's registers split evenly over its 32 lanes, a multiple of 8 per thread.
- **L6–L7** Cap at the architectural maximum; and if fewer than 8 per thread remain (the minimum unit), the configuration can't run.
:::

## 10.2 Local memory and spills

**Local memory** is per-thread storage that lives in global memory (cached in L1/L2). Despite the name, it's as slow as global memory. Data lands there when:

- **Register spills**: the kernel needs more live values than the register limit allows, so the compiler stores some to local memory and reloads them later. `-Xptxas -v` reports spill stores and loads.
- **Dynamically indexed arrays**: registers have no addresses, so a per-thread array indexed by a value the compiler can't resolve at compile time (`float a[8]; … a[k]` with a run-time `k`) must live in local memory. With constant indices (after full unrolling), the array dissolves into registers.
- **Large structures** or arrays too big for registers, and taking the address of a local variable in ways the compiler can't eliminate.

```cuda norun
float v[4];
for (int k = 0; k < 4; k++) v[k] = x[4 * i + k];   // fully unrolled: v lives in registers
float s = v[idx[i] & 3];                            // run-time index: v is forced into local memory
```

Fixes: make indices compile-time (template parameters, `#pragma unroll`), replace the lookup with a `switch` or arithmetic select, or move the array to shared memory if threads can share it.

:::quiz single
Where does `float buf[16]` live if a kernel indexes it with `buf[threadIdx.x % 16]`?
- [ ] Registers
- [x] Local memory: registers can't be indexed by a run-time value
- [ ] Shared memory
- [ ] Constant memory
> The compiler needs to know every index at compile time to map the array onto registers.
:::

:::quiz multi
Which statements about local memory are true?
- [x] It is private to each thread
- [x] It physically resides in device memory, cached in L1/L2
- [x] Register spills go there
- [ ] It is as fast as registers
> "Local" refers to scope, not to location.
:::

:::exercise Sort four values in registers
Write `__device__ void sort4(float &a, float &b, float &c, float &d)`, which sorts four values ascending **without arrays**, using a sorting network of compare-exchange steps, and a kernel `sort_groups(float *x, int groups)` in which each thread sorts its own group of 4 consecutive elements. Because every comparison is fixed at compile time, the values never leave registers.
```cuda starter
__device__ void sort4(float &a, float &b, float &c, float &d) {
    float v[4] = {a, b, c, d};
    for (int i = 0; i < 3; i++)
        if (v[i] > v[i + 1]) { float t = v[i]; v[i] = v[i + 1]; v[i + 1] = t; }
    a = v[0]; b = v[1]; c = v[2]; d = v[3];
}

__global__ void sort_groups(float *x, int groups) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    float a = x[4 * g], b = x[4 * g + 1], c = x[4 * g + 2], d = x[4 * g + 3];
    sort4(a, b, c, d);
    x[4 * g] = a; x[4 * g + 1] = b; x[4 * g + 2] = c; x[4 * g + 3] = d;
}
```
```cuda solution
__device__ void cswap(float &p, float &q) {
    float lo = fminf(p, q), hi = fmaxf(p, q);
    p = lo; q = hi;
}

__device__ void sort4(float &a, float &b, float &c, float &d) {
    cswap(a, b); cswap(c, d);
    cswap(a, c); cswap(b, d);
    cswap(b, c);
}

__global__ void sort_groups(float *x, int groups) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    float a = x[4 * g], b = x[4 * g + 1], c = x[4 * g + 2], d = x[4 * g + 3];
    sort4(a, b, c, d);
    x[4 * g] = a; x[4 * g + 1] = b; x[4 * g + 2] = c; x[4 * g + 3] = d;
}
```
```cuda tests
#include <algorithm>
int main() {
    const int groups = 24 * 10;
    float *x;
    cudaMallocManaged(&x, 4 * groups * sizeof(float));
    int perm[24][4], p = 0;
    int v[4] = {0, 1, 2, 3};
    do { for (int k = 0; k < 4; k++) perm[p][k] = v[k]; p++; } while (std::next_permutation(v, v + 4));
    for (int g = 0; g < groups; g++)
        for (int k = 0; k < 4; k++) x[4 * g + k] = perm[g % 24][k] * 1.5f - (g / 24);
    sort_groups<<<(groups + 63) / 64, 64>>>(x, groups);
    CHECK_CUDA(cudaDeviceSynchronize());
    int bad = 0;
    for (int g = 0; g < groups; g++)
        for (int k = 0; k < 4; k++) bad += x[4 * g + k] != k * 1.5f - (g / 24);
    CHECK_INT(bad, 0);
    cudaFree(x);
    return CM_DONE();
}
```
- **L1–L4** A compare-exchange: after it, `p ≤ q`. `fminf`/`fmaxf` compile to single instructions, with no branch.
- **L6–L10** The optimal 5-comparator sorting network for 4 elements: sort the pairs (a,b) and (c,d), then the minima and maxima of the pairs, then the middle two. A network sorts every input with the same fixed sequence of comparisons, so there's no data-dependent control flow and no array. The starter's single bubble pass didn't even sort, and its run-time-indexed array risks local memory.
- **L12–L18** Each thread loads its group, sorts it in registers, and stores it back.
- The test runs all 24 permutations of four distinct values, the standard way to verify a sorting network exhaustively.
:::

## 10.3 Constant memory

`__constant__` variables live in a 64 KB region of device memory with a dedicated **constant cache** per SM. Write them from the host with `cudaMemcpyToSymbol`; kernels can only read them.

The constant cache is designed for **uniform** access: when all threads of a warp read the **same** address, the value is broadcast to all of them in one access, as fast as a register. When lanes read **different** addresses, the accesses are serialised, one per distinct address. Ideal uses: filter coefficients and lookup tables read in lockstep, physical parameters, small matrices applied to every element. Bad uses: tables indexed by per-thread data (use global memory with `__ldg`, or shared memory).

Kernel arguments themselves are stored in constant memory, which is why passing a parameter struct by value is cheap (§5.4).

:::quiz single
In which kernel does constant memory perform worst?
- [ ] Every thread multiplies by `coef[k]` inside a loop over `k`
- [ ] Every thread reads `params.dt`
- [x] Every thread reads `table[data[i]]`, where data values are random
- [ ] Every thread reads the same 3 × 3 matrix
> Different addresses within a warp are served one after another.
:::

:::quiz multi
Which statements about `__constant__` memory are true?
- [x] It is limited to 64 KB
- [x] Kernels can't write to it
- [x] A warp reading one address gets it broadcast in a single access
- [ ] It is private to each block
> It's global in scope; every block sees the same contents.
:::

:::exercise Polynomial coefficients in constant memory
Write `__global__ void poly_eval(const float *x, float *y, int n)`, which evaluates the polynomial `c[0] + c[1]·x + … + c[DEG]·x^DEG` with **Horner's method**, reading the coefficients from the `__constant__` array `C`. Then write the host function `void set_coeffs(const float *h)` that uploads `DEG + 1` coefficients.
```cuda starter
constexpr int DEG = 5;
__constant__ float C[DEG + 1];

void set_coeffs(const float *h) {
}

__global__ void poly_eval(const float *x, float *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.0f;
    for (int k = 0; k <= DEG; k++) s += C[k] * powf(x[i], k);
    y[i] = s;
}
```
```cuda solution
constexpr int DEG = 5;
__constant__ float C[DEG + 1];

void set_coeffs(const float *h) {
    cudaMemcpyToSymbol(C, h, (DEG + 1) * sizeof(float));
}

__global__ void poly_eval(const float *x, float *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    float s = C[DEG];
#pragma unroll
    for (int k = DEG - 1; k >= 0; k--) s = fmaf(s, v, C[k]);
    y[i] = s;
}
```
```cuda tests
int main() {
    const float h[DEG + 1] = {1.0f, -2.0f, 0.5f, 3.0f, 0.0f, -0.25f};
    set_coeffs(h);
    const int n = 1000;
    float *x, *y;
    cudaMallocManaged(&x, n * sizeof(float));
    cudaMallocManaged(&y, n * sizeof(float));
    for (int i = 0; i < n; i++) x[i] = -2.0f + 0.004f * i;
    poly_eval<<<(n + 255) / 256, 256>>>(x, y, n);
    CHECK_CUDA(cudaDeviceSynchronize());
    int bad = 0;
    for (int i = 0; i < n; i++) {
        double v = x[i], ref = 0, p = 1;
        for (int k = 0; k <= DEG; k++) { ref += h[k] * p; p *= v; }
        bad += fabs(y[i] - ref) > 1e-4 * (1 + fabs(ref));
    }
    CHECK_INT(bad, 0);
    CHECK_DBL(y[500], 1.0, 1e-6);                     // x = 0 gives c[0]
    cudaFree(x); cudaFree(y);
    return CM_DONE();
}
```
- **L1–L2** Six coefficients in constant memory.
- **L4–L6** `cudaMemcpyToSymbol` copies host data into a `__constant__` (or `__device__`) variable by name. The starter never uploaded them, so the kernel read zeros.
- **L11–L14** Horner's method, `c₀ + x(c₁ + x(c₂ + …))`, needs one fused multiply-add per coefficient, with no `powf` (which is slow and less accurate). Every lane reads the same `C[k]` at the same time: a broadcast. With `#pragma unroll` and a compile-time degree, the loop disappears.
:::

## 10.4 The read-only path and textures

Data that a kernel only reads can go through the **read-only (texture) cache** path: declare pointers `const T *__restrict__` (the compiler then uses it automatically when safe) or load explicitly with `__ldg(ptr)`. On recent GPUs L1 and the texture cache are unified, so the gains are modest but free.

**Texture objects** add hardware features on top of caching:

- **Addressing modes**: clamp, wrap, mirror and border handling for out-of-range coordinates, at no cost.
- **Filtering**: `tex2D<float>(t, x + 0.3f, y + 0.7f)` returns a **bilinearly interpolated** value computed by dedicated hardware.
- **Normalised coordinates** in [0, 1), and conversion from 8- or 16-bit integers to floats in [0, 1].

They're ideal for image resampling, lookups into smooth tables, and volume rendering:

```cuda gpu
#include <cstdio>

__global__ void sample(cudaTextureObject_t t, float *out) {
    int i = threadIdx.x;
    out[i] = tex2D<float>(t, 0.5f + i * 0.25f, 0.5f);       // walk along row 0 in quarter-pixel steps
}

int main() {
    const int w = 4, h = 2;
    float img[h][w] = {{0, 10, 20, 30}, {100, 110, 120, 130}};
    cudaArray_t arr;
    cudaChannelFormatDesc fmt = cudaCreateChannelDesc<float>();
    cudaMallocArray(&arr, &fmt, w, h);
    cudaMemcpy2DToArray(arr, 0, 0, img, w * sizeof(float), w * sizeof(float), h, cudaMemcpyHostToDevice);

    cudaResourceDesc res = {};
    res.resType = cudaResourceTypeArray;
    res.res.array.array = arr;
    cudaTextureDesc td = {};
    td.addressMode[0] = td.addressMode[1] = cudaAddressModeClamp;
    td.filterMode = cudaFilterModeLinear;                    // hardware bilinear interpolation
    td.readMode = cudaReadModeElementType;
    cudaTextureObject_t tex;
    cudaCreateTextureObject(&tex, &res, &td, nullptr);

    float *out;
    cudaMallocManaged(&out, 13 * sizeof(float));
    sample<<<1, 13>>>(tex, out);
    cudaDeviceSynchronize();
    for (int i = 0; i < 13; i++) printf("%.2f ", out[i]);
    printf("\n");
    cudaDestroyTextureObject(tex);
    cudaFreeArray(arr);
    cudaFree(out);
}
```

Texel centres sit at half-integer coordinates, so `x = 0.5` hits the first pixel exactly, `x = 0.75` lies a quarter of the way to the next (2.5), and coordinates beyond the edge clamp to the last value. The interpolation weights have only 8 bits of fractional precision, fine for images but not for high-accuracy numerics.

:::quiz single
What does `cudaFilterModeLinear` give you when sampling a 2-D float texture?
- [ ] The nearest pixel
- [x] A bilinear interpolation of the four neighbouring texels, computed in hardware
- [ ] A cubic spline
- [ ] An error for non-integer coordinates
> Interpolation weights have limited (8-bit) precision.
:::

:::quiz multi
Which are features of texture objects?
- [x] Hardware handling of out-of-range coordinates (clamp, wrap, mirror)
- [x] Free bilinear or trilinear interpolation
- [x] Normalised coordinates and integer-to-float conversion
- [ ] Writable from kernels like ordinary global memory
> Writes go through surface objects or the underlying memory, not the texture.
:::

## 10.5 Thread coarsening

The simplest kernels map one thread to one output. Giving each thread **several** outputs (thread coarsening) often helps:

- **More ILP**: a thread issues several independent loads before using any (§6.4).
- **Reuse in registers**: neighbouring outputs share inputs (stencils, filters, matrix tiles), and a thread can keep shared inputs in registers instead of reloading them.
- **Amortised overhead**: index computation and bounds checks happen once per group.

The cost: fewer threads (less TLP) and more registers per thread. Keep accesses coalesced by giving each thread elements **blockDim.x apart**, not adjacent ones, so that at every step the warp touches consecutive addresses:

```cuda norun
template <int C>
__global__ void scale_coarse(float *x, int n, float a) {
    int base = blockIdx.x * blockDim.x * C + threadIdx.x;
#pragma unroll
    for (int k = 0; k < C; k++) {                 // C independent loads in flight per thread
        int i = base + k * blockDim.x;            // stride blockDim.x: coalesced at every k
        if (i < n) x[i] *= a;
    }
}
```

:::quiz single
In a coarsened kernel where each thread handles C elements, why use the index `base + k * blockDim.x` rather than `C * i + k`?
- [ ] It uses fewer registers
- [x] At each step k, consecutive threads access consecutive addresses, so the accesses coalesce
- [ ] It avoids bank conflicts in shared memory
- [ ] `C * i + k` overflows
> With `C·i + k`, a warp touches addresses C elements apart at each step: a stride-C pattern.
:::

:::quiz multi
What can thread coarsening improve?
- [x] Instruction-level parallelism
- [x] Data reuse in registers between neighbouring outputs
- [x] Amortisation of per-thread index arithmetic
- [ ] It always raises occupancy
> It usually lowers occupancy slightly, by using more registers and fewer threads.
:::

:::exercise A coarsened kernel
Write `template <int C> __global__ void add_coarse(const float *a, const float *b, float *c, int n)`, where each thread computes `C` elements of `c = a + b` with the coalesced indexing `base + k * blockDim.x`, and the host function `void launch_add(const float *a, const float *b, float *c, int n)`, which launches `add_coarse<4>` with 256-thread blocks and **just enough blocks** to cover `n`.
```cuda starter
template <int C>
__global__ void add_coarse(const float *a, const float *b, float *c, int n) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * C;
    for (int k = 0; k < C; k++) c[i + k] = a[i + k] + b[i + k];
}

void launch_add(const float *a, const float *b, float *c, int n) {
    add_coarse<4><<<(n + 255) / 256, 256>>>(a, b, c, n);
}
```
```cuda solution
template <int C>
__global__ void add_coarse(const float *a, const float *b, float *c, int n) {
    int base = blockIdx.x * blockDim.x * C + threadIdx.x;
#pragma unroll
    for (int k = 0; k < C; k++) {
        int i = base + k * blockDim.x;
        if (i < n) c[i] = a[i] + b[i];
    }
}

void launch_add(const float *a, const float *b, float *c, int n) {
    const int B = 256, C = 4;
    int blocks = (n + B * C - 1) / (B * C);
    if (blocks > 0) add_coarse<C><<<blocks, B>>>(a, b, c, n);
}
```
```cuda tests
int main() {
    for (int n : {0, 1, 1023, 1024, 1025, 100001}) {
        float *a, *b, *c;
        cudaMallocManaged(&a, (n + 1) * sizeof(float));
        cudaMallocManaged(&b, (n + 1) * sizeof(float));
        cudaMallocManaged(&c, (n + 1) * sizeof(float));
        for (int i = 0; i <= n; i++) { a[i] = i; b[i] = 0.5f; c[i] = -7; }
        launch_add(a, b, c, n);
        CHECK_CUDA(cudaDeviceSynchronize());
        int bad = 0;
        for (int i = 0; i < n; i++) bad += c[i] != i + 0.5f;
        CHECK_INT(bad, 0);
        CHECK_DBL(c[n], -7, 0);                      // nothing past the end
        cudaFree(a); cudaFree(b); cudaFree(c);
    }
    return CM_DONE();
}
```
- **L3** Each block covers `blockDim.x · C` elements; a thread starts at its own offset within that range.
- **L4–L8** At step k, the 32 threads of a warp touch 32 consecutive elements: coalesced. The bounds check stays inside the loop, because the last block may be partly empty. The starter used the adjacent mapping `i·C + k` (a stride-4 access pattern at every step), had no bounds check, and launched four times too many blocks.
- **L11–L15** Grid size: ⌈n / (B·C)⌉ blocks. With n = 0 there is nothing to launch (a zero-block launch is an error).
:::

## Module project: an FIR filter bank

**Goal.** Apply a finite-impulse-response (FIR) filter, `y[i] = Σ_{k=0}^{T−1} h[k]·x[i+k]`, with T = 32 taps, to a long signal. FIR filters are the workhorse of signal processing (audio, radio, seismic data). The taps live in constant memory, broadcast because every thread uses tap k at the same time. Build three kernels and let the T4 judge them:

- `fir_naive`: one output per thread, inputs straight from global memory: 32 loads per output;
- `fir_window`: thread coarsening. Each thread computes **O = 8 consecutive outputs** with a sliding window of 39 inputs held in registers, so every input it loads feeds up to 8 outputs;
- `fir_staged`: the same register window, but the block first copies its whole input span into shared memory with **coalesced** loads, and each thread fills its window from there.

Verify all three against a double-precision CPU reference and report time, GFLOP/s and effective bandwidth. (`n_out` must be a multiple of 2048 for the staged kernel, which handles whole blocks.)

:::answer Full solution with line-by-line explanation
```cuda
#include <cstdio>
#include <cmath>
#include <vector>
#include <algorithm>

constexpr int T = 32, O = 8;
__constant__ float H[T];

__global__ void fir_naive(const float *__restrict__ x, float *__restrict__ y, int n_out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_out) return;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < T; k++) s = fmaf(H[k], x[i + k], s);
    y[i] = s;
}

__global__ void fir_window(const float *__restrict__ x, float *__restrict__ y, int n_out) {
    int first = (blockIdx.x * blockDim.x + threadIdx.x) * O;
    if (first >= n_out) return;
    float w[O + T - 1];
#pragma unroll
    for (int j = 0; j < O + T - 1; j++) w[j] = x[first + j];
    float acc[O];
#pragma unroll
    for (int o = 0; o < O; o++) acc[o] = 0.0f;
#pragma unroll
    for (int k = 0; k < T; k++) {
        float h = H[k];
#pragma unroll
        for (int o = 0; o < O; o++) acc[o] = fmaf(h, w[o + k], acc[o]);
    }
#pragma unroll
    for (int o = 0; o < O; o++)
        if (first + o < n_out) y[first + o] = acc[o];
}

__global__ void fir_staged(const float *__restrict__ x, float *__restrict__ y, int n_out) {
    constexpr int SPAN = 256 * O + T - 1;
    __shared__ float s[SPAN];
    int base = blockIdx.x * 256 * O;
    for (int j = threadIdx.x; j < SPAN; j += 256) s[j] = x[base + j];
    __syncthreads();
    int first = threadIdx.x * O;
    float w[O + T - 1];
#pragma unroll
    for (int j = 0; j < O + T - 1; j++) w[j] = s[first + j];
    float acc[O];
#pragma unroll
    for (int o = 0; o < O; o++) acc[o] = 0.0f;
#pragma unroll
    for (int k = 0; k < T; k++) {
        float h = H[k];
#pragma unroll
        for (int o = 0; o < O; o++) acc[o] = fmaf(h, w[o + k], acc[o]);
    }
#pragma unroll
    for (int o = 0; o < O; o++)
        if (base + first + o < n_out) y[base + first + o] = acc[o];
}

int main() {
    const int n_out = 1 << 22, n_in = n_out + T - 1 + O;
    std::vector<float> h(T), x(n_in);
    for (int k = 0; k < T; k++) {
        double t = k - (T - 1) / 2.0;
        h[k] = (float)((t == 0 ? 0.25 : std::sin(0.25 * M_PI * t) / (M_PI * t)) * (0.54 - 0.46 * std::cos(2 * M_PI * k / (T - 1))));
    }
    for (int i = 0; i < n_in; i++) x[i] = (float)(std::sin(0.01 * i) + 0.5 * std::sin(1.3 * i));
    cudaMemcpyToSymbol(H, h.data(), T * sizeof(float));

    float *dx, *dy;
    cudaMalloc(&dx, n_in * sizeof(float));
    cudaMalloc(&dy, n_out * sizeof(float));
    cudaMemcpy(dx, x.data(), n_in * sizeof(float), cudaMemcpyHostToDevice);
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    std::vector<float> got(n_out);

    for (int version = 0; version < 3; version++) {
        float best = 1e30f;
        for (int rep = 0; rep < 5; rep++) {
            cudaEventRecord(a);
            if (version == 0) fir_naive<<<(n_out + 255) / 256, 256>>>(dx, dy, n_out);
            else if (version == 1) fir_window<<<(n_out / O + 255) / 256, 256>>>(dx, dy, n_out);
            else fir_staged<<<(n_out / O + 255) / 256, 256>>>(dx, dy, n_out);
            cudaEventRecord(b);
            cudaEventSynchronize(b);
            float ms;
            cudaEventElapsedTime(&ms, a, b);
            best = std::min(best, ms);
        }
        cudaMemcpy(got.data(), dy, n_out * sizeof(float), cudaMemcpyDeviceToHost);
        double worst = 0;
        for (int i = 0; i < n_out; i += 101) {
            double r = 0;
            for (int k = 0; k < T; k++) r += (double)h[k] * x[i + k];
            worst = std::max(worst, std::fabs(r - got[i]));
        }
        double gflops = 2.0 * T * n_out / (best * 1e-3) / 1e9;
        double gbs = 2.0 * n_out * sizeof(float) / (best * 1e-3) / 1e9;
        printf("%-12s %7.3f ms  %6.1f GFLOP/s  %6.1f GB/s  max error %.1e\n",
               version == 0 ? "naive" : version == 1 ? "window x8" : "staged x8", best, gflops, gbs, worst);
    }
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, fir_naive);
    printf("registers: naive %d", fa.numRegs);
    cudaFuncGetAttributes(&fa, fir_window);
    printf(", window %d (local memory %zu bytes)\n", fa.numRegs, fa.localSizeBytes);
    cudaFree(dx); cudaFree(dy);
}
```
- **L1–L4** Headers.
- **L6–L7** 32 taps, 8 outputs per thread, and the taps in constant memory.
- **L9–L16** The naive filter: a fully unrolled 32-tap dot product per thread. Every lane of a warp reads the same tap (a broadcast), and neighbouring lanes read overlapping inputs, which L1 absorbs.
- **L18–L36** The register window. **L19–L20**: each thread owns outputs `first … first + 7`. **L21–L23**: load the 39 inputs they need into a register array; every index is a compile-time constant after unrolling, so `w` stays in registers. **L24–L32**: for each tap, one constant read and eight FMAs, so one loaded value feeds up to eight outputs. **L33–L35**: store.
- **L38–L60** The staged version. **L39–L40**: the block's 256 threads × 8 outputs need 2048 + 31 inputs, 8.1 KB of shared memory. **L42**: the threads copy that span cooperatively, with consecutive threads reading consecutive floats: fully coalesced. **L43**: wait for the span. **L44–L47**: each thread fills its register window from shared memory. **L48–L59**: the same arithmetic as `fir_window`.
- **L63–L69** A windowed-sinc low-pass filter (cut-off at a quarter of the sampling rate, Hamming window), a textbook FIR design, and a test signal of a slow sine (which passes) plus a fast one (which the filter removes).
- **L72–L78** Device buffers and timing events.
- **L80–L104** Time each version (best of five), verify every 101st output against a double-precision CPU sum, and print time, GFLOP/s (2 operations per tap per output) and effective bandwidth (one input read and one output written per output).
- **L105–L109** Ask the runtime how many registers the first two kernels use, and whether anything spilled to local memory.

On the Tesla T4 behind the browser runner, a run printed:

```text
naive          0.295 ms   910.2 GFLOP/s   113.8 GB/s  max error 3.6e-07
window x8      0.327 ms   819.7 GFLOP/s   102.5 GB/s  max error 3.6e-07
staged x8      0.212 ms  1268.1 GFLOP/s   158.5 GB/s  max error 3.6e-07
registers: naive 63, window 51 (local memory 0 bytes)
```

What the numbers say:

- **Coarsening alone made things slightly worse.** The register window cuts the loads per output from 32 to about 5, but its loads are **uncoalesced**: at each step, lane t reads `x[8t + j]`, a stride-8 pattern, so every load instruction touches 32 different sectors. Fewer loads, but each much more expensive, and the naive kernel's overlapping, coalesced loads are served well by L1.
- **Coarsening plus coalesced staging wins by 40%.** Loading through shared memory restores coalescing, and the register window keeps its reuse. The shared-memory reads of the window have 8-way bank conflicts (stride 8 again), yet they're cheap next to the 256 FMAs each thread then performs from registers.
- **No spills**: 51–63 registers per thread, 0 bytes of local memory, despite the 39-element and 8-element arrays: full unrolling with compile-time indices kept them in registers.
- At 1.27 TFLOP/s the staged kernel reaches about 16% of the T4's FP32 peak and half its memory bandwidth, so neither limit is reached yet. Warp shuffles (Module 11) can share window values between lanes without shared memory, the next step for kernels like this.

Timings on the shared cloud GPU vary by about 10% between runs; the ranking doesn't.
:::
