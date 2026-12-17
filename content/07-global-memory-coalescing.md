---
title: Global Memory and Coalescing
part: Part II · The GPU Execution and Memory Model ★
focus: ★★★ Core
time: 12 h
summary: Most kernels are limited by memory bandwidth, so how threads access global memory decides their speed. The memory hierarchy and its bandwidths and latencies; how a warp's loads become 32-byte sector transactions; coalesced, strided, offset and random access patterns and their costs; structure-of-arrays layouts and vectorised float4 loads; alignment rules; the L1 and L2 caches, read-only loads and __restrict__; measuring effective bandwidth and comparing it with the hardware peak; and the coalescing problem of matrix transpose. Project: a memory-access laboratory that measures bandwidth for every access pattern on a real GPU, next to a model that predicts it from sector counts.
---

A T4 can execute about 8 TFLOP/s of FP32 arithmetic but read only 320 GB/s from memory, 80 bytes per thousand flops, or **one float per 100 floating-point operations**. Most real kernels (element-wise operations, stencils, reductions, sparse matrices) do far less arithmetic than that per byte, so they're limited by memory bandwidth. Making every byte count is the most important optimisation in CUDA.

## 7.1 The memory hierarchy

| Level | Size (T4) | Latency (cycles) | Bandwidth | Scope |
|---|---|---|---|---|
| registers | 64 K × 32 bit per SM | 0–1 | ~ 100 TB/s aggregate | thread |
| shared memory / L1 | 64 KB (+ 32 KB L1) per SM | ~ 30 | ~ 10 TB/s aggregate | block / SM |
| L2 cache | 4 MB | ~ 200 | ~ 1–2 TB/s | whole GPU |
| global memory (GDDR6) | 15 GB | ~ 400–600 | 320 GB/s | whole GPU, persists between kernels |
| host memory over PCIe 3 | system RAM | ~ 10 000+ | ~ 12 GB/s | across the bus |

Each level down is larger, slower and shared more widely. Global memory traffic flows DRAM → L2 → L1 → registers. The unit of transfer between them is not a single word:

- A **sector** is 32 bytes, the smallest unit of DRAM and L2 traffic.
- A **cache line** is 128 bytes = 4 sectors. L1 tracks lines but fetches only the sectors that are needed.

When a warp executes a load, the hardware collects the 32 addresses, works out which sectors they touch, and fetches each sector once. That's **coalescing**. The cost of a warp's load is the **number of distinct sectors**, not the number of threads.

:::quiz single
32 threads each load one 4-byte float from consecutive, 128-byte-aligned addresses. How many 32-byte sectors does the warp fetch?
- [ ] 1
- [x] 4
- [ ] 32
- [ ] 128
> 32 × 4 = 128 bytes = 4 sectors: perfect coalescing, every fetched byte is used.
:::

:::quiz multi
Which statements about the GPU memory hierarchy are true?
- [x] Registers are the fastest storage and private to each thread
- [x] L2 is shared by all SMs
- [x] Global memory has latencies of hundreds of cycles
- [ ] L1 caches are kept coherent across SMs automatically for ordinary stores
> L1 is per SM and not coherent; that's why one block's writes aren't guaranteed visible to another block until the kernel ends (or fences, Module 9).
:::

## 7.2 Access patterns

The **efficiency** of an access is bytes the threads requested ÷ bytes fetched. Explore the patterns:

:::widget coalesce
:::

| Pattern (4-byte elements) | Example | Sectors per warp | Efficiency |
|---|---|---|---|
| unit stride, aligned | `x[i]` | 4 | 100% |
| unit stride, misaligned by 1 element | `x[i + 1]` | 5 | 80% |
| stride 2 | `x[2 * i]` | 8 | 50% |
| stride 8 or more | `x[8 * i]` | 32 | 12.5% |
| all lanes the same address | `x[0]` | 1 (broadcast) | — |
| random | `x[idx[i]]` | up to 32 | as low as 12.5% |

Two misconceptions to avoid:

- **Misalignment is cheap.** Modern GPUs fetch only the sectors needed, so an offset of one element costs one extra sector (25%), not double. Stencils that read `x[i−1]`, `x[i]`, `x[i+1]` are fine.
- **Strides are expensive.** Once the stride reaches 32 bytes (8 floats), every thread needs its own sector, and 7/8 of the fetched bytes are wasted. Column access in a row-major matrix (`a[i * n + col]` with `i` the thread index) is the classic case.

:::quiz single
A kernel reads `a[threadIdx.x * 16]` (floats). What fraction of the fetched bytes is used?
- [ ] 100%
- [ ] 50%
- [x] 12.5%
- [ ] 1/16
> Each lane touches its own 32-byte sector and uses 4 bytes of it.
:::

:::quiz multi
Which accesses coalesce well (≥ 80% efficiency) for a warp of 32 threads reading floats?
- [x] `x[blockIdx.x * blockDim.x + threadIdx.x]`
- [x] `x[blockIdx.x * blockDim.x + threadIdx.x + 3]`
- [ ] `x[(blockIdx.x * blockDim.x + threadIdx.x) * 4]`
- [ ] `m[threadIdx.x * width + col]` for a large width
> Offsets cost at most one extra sector; strides multiply the sectors.
:::

:::exercise Count the sectors
Write `int sectors_for_warp(long long base_bytes, int elem_size, int stride, int offset)`: lane `l` (0–31) accesses the address `base_bytes + (offset + l * stride) * elem_size`, reading `elem_size` bytes. Return the number of **distinct 32-byte sectors** touched (an element may straddle a sector boundary; count every sector it touches). Then `double efficiency(...)` with the same arguments = requested bytes ÷ fetched bytes.
```cuda starter
int sectors_for_warp(long long base_bytes, int elem_size, int stride, int offset) {
    return 32 * elem_size / 32;
}

double efficiency(long long base_bytes, int elem_size, int stride, int offset) {
    return 1.0;
}
```
```cuda solution
#include <set>

int sectors_for_warp(long long base_bytes, int elem_size, int stride, int offset) {
    std::set<long long> sectors;
    for (int l = 0; l < 32; l++) {
        long long first = base_bytes + (long long)(offset + l * stride) * elem_size;
        long long last = first + elem_size - 1;
        for (long long s = first / 32; s <= last / 32; s++) sectors.insert(s);
    }
    return (int)sectors.size();
}

double efficiency(long long base_bytes, int elem_size, int stride, int offset) {
    double requested = 32.0 * elem_size;
    if (stride == 0) requested = elem_size;
    return requested / (32.0 * sectors_for_warp(base_bytes, elem_size, stride, offset));
}
```
```cuda tests
int main() {
    CHECK_INT(sectors_for_warp(0, 4, 1, 0), 4);
    CHECK_INT(sectors_for_warp(0, 4, 1, 1), 5);
    CHECK_INT(sectors_for_warp(0, 4, 2, 0), 8);
    CHECK_INT(sectors_for_warp(0, 4, 8, 0), 32);
    CHECK_INT(sectors_for_warp(0, 4, 0, 5), 1);            // broadcast
    CHECK_INT(sectors_for_warp(0, 16, 1, 0), 16);          // float4: 512 bytes
    CHECK_INT(sectors_for_warp(0, 8, 1, 0), 8);            // double
    CHECK_INT(sectors_for_warp(12, 8, 1, 0), 9);           // misaligned doubles
    CHECK_INT(sectors_for_warp(28, 8, 8, 0), 64);          // each 8-byte read straddles two sectors
    CHECK_DBL(efficiency(0, 4, 1, 0), 1.0, 1e-12);
    CHECK_DBL(efficiency(0, 4, 1, 1), 0.8, 1e-12);
    CHECK_DBL(efficiency(0, 4, 32, 0), 0.125, 1e-12);
    return CM_DONE();
}
```
- **L4** A set collects distinct sector numbers.
- **L5–L9** For each lane, compute the first and last byte it reads; every sector from `first/32` to `last/32` is touched. Most of the time that's one sector, two when an element straddles a boundary. The starter assumed perfect coalescing.
- **L13–L17** Requested bytes over fetched bytes (sectors × 32). A broadcast (stride 0) requests one element's worth of distinct data. This is the "sectors per request" metric that Nsight Compute reports for every load instruction (Module 18).
:::

## 7.3 Layouts and vectorised access

**Structure of arrays.** An array of structures `struct P { float x, y, z, m; } p[N]` makes `p[i].x` a stride-4 access (50% efficient at best, 25% here since `y, z, m` are fetched and discarded). Storing each field in its own array makes every field access unit-stride. If a kernel needs all fields of each element anyway, AoS is fine; the cost comes from fetching fields you don't use.

**Vectorised loads.** CUDA's built-in vector types `float2`, `float4`, `int4`, `double2` are 8 or 16 bytes and must be aligned to their size. A warp loading `float4`s moves 512 bytes in one instruction instead of four. The DRAM traffic is the same, but there are 4× fewer load instructions and more bytes in flight per thread, which helps latency hiding (§6.4). Reinterpreting a `float*` as `float4*` is common:

```cuda
#include <cstdio>

__global__ void scale_vec4(const float *in, float *out, int n, float a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n4 = n / 4;
    if (i < n4) {
        float4 v = reinterpret_cast<const float4 *>(in)[i];   // one 16-byte load
        v.x *= a; v.y *= a; v.z *= a; v.w *= a;
        reinterpret_cast<float4 *>(out)[i] = v;                // one 16-byte store
    }
    if (i == 0)                                                // leftover elements, if n % 4 != 0
        for (int j = n4 * 4; j < n; j++) out[j] = a * in[j];
}

int main() {
    const int n = 1003;
    float *in, *out;
    cudaMallocManaged(&in, n * sizeof(float));
    cudaMallocManaged(&out, n * sizeof(float));
    for (int i = 0; i < n; i++) in[i] = i;
    scale_vec4<<<(n / 4 + 255) / 256, 256>>>(in, out, n, 2.0f);
    cudaDeviceSynchronize();
    printf("out[0] = %.0f, out[1000] = %.0f, out[1002] = %.0f\n", out[0], out[1000], out[1002]);
    cudaFree(in); cudaFree(out);
}
```

Alignment matters: `cudaMalloc` returns 256-byte-aligned pointers, but `in + 1` is not 16-byte aligned, and a `float4` load from it faults with a misaligned-address error. Vectorise only from aligned starting points.

:::quiz single
Why can `float4` loads speed up a memory-bound kernel even though the bytes moved are the same?
- [ ] They bypass the cache
- [x] Fewer instructions are issued and each thread keeps more bytes in flight, improving latency hiding
- [ ] They compress the data
- [ ] They use a faster memory bus
> Same traffic, fewer instructions, more memory-level parallelism per thread.
:::

:::quiz multi
Which statements about vector loads are true?
- [x] A `float4` load requires a 16-byte-aligned address
- [x] Pointers from `cudaMalloc` are suitably aligned
- [ ] `reinterpret_cast<float4*>(p + 1)` is always safe
- [x] Code must handle the leftover elements when n isn't a multiple of 4
> `p + 1` is only 4-byte aligned.
:::

:::exercise AoS to SoA
A particle array uses the struct `P { float x, y, z, m; }`. Write a kernel `aos_to_soa(const P *p, float *x, float *y, float *z, float *m, int n)` that splits it into four arrays, then `soa_kinetic(const float *m, const float *vx, int n, float *e)` computing `e[i] = 0.5 · m[i] · vx[i]²`. Use one thread per particle.
```cuda starter
struct P { float x, y, z, m; };

__global__ void aos_to_soa(const P *p, float *x, float *y, float *z, float *m, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { x[i] = p[i].x; y[i] = p[i].x; z[i] = p[i].x; m[i] = p[i].x; }
}

__global__ void soa_kinetic(const float *m, const float *vx, int n, float *e) {
}
```
```cuda solution
struct P { float x, y, z, m; };

__global__ void aos_to_soa(const P *p, float *x, float *y, float *z, float *m, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        P q = p[i];
        x[i] = q.x; y[i] = q.y; z[i] = q.z; m[i] = q.m;
    }
}

__global__ void soa_kinetic(const float *m, const float *vx, int n, float *e) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) e[i] = 0.5f * m[i] * vx[i] * vx[i];
}
```
```cuda tests
int main() {
    const int n = 777;
    P *p; float *x, *y, *z, *m, *e;
    cudaMallocManaged(&p, n * sizeof(P));
    float **arr[5] = {&x, &y, &z, &m, &e};
    for (float **a : arr) cudaMallocManaged(a, n * sizeof(float));
    for (int i = 0; i < n; i++) p[i] = P{1.0f * i, 2.0f * i, 3.0f * i, 0.5f + i % 3};
    aos_to_soa<<<(n + 127) / 128, 128>>>(p, x, y, z, m, n);
    soa_kinetic<<<(n + 127) / 128, 128>>>(m, x, n, e);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_DBL(y[10], 20, 0);
    CHECK_DBL(z[776], 2328, 0);
    CHECK_DBL(m[4], 1.5, 0);
    CHECK_DBL(e[4], 0.5 * 1.5 * 16, 1e-5);
    CHECK_DBL(e[776], 0.5 * (0.5 + 776 % 3) * 776.0 * 776.0, 1.0);
    for (float **a : arr) cudaFree(*a);
    cudaFree(p);
    return CM_DONE();
}
```
- **L1** The AoS element: 16 bytes, so a warp's 32 structs span 512 contiguous bytes.
- **L5–L8** Load the whole struct at once (`P q = p[i]`). The compiler can emit a single 16-byte load, since the struct is 16 bytes, and all four fields are then used: no waste. The writes go to four unit-stride arrays, each perfectly coalesced. The starter copied `x` into every field.
- **L11–L14** On the SoA arrays, the kinetic-energy kernel reads only the two fields it needs, each with unit stride: 8 bytes per particle instead of the 16 a full struct load would cost.
:::

:::exercise Vectorised copy with a tail
Write `__global__ void copy_vec4(const float *in, float *out, int n)` that copies `n` floats using `float4` loads and stores in a **grid-stride loop**, then handles the 0–3 leftover elements. Both pointers come from `cudaMalloc` (aligned).
```cuda starter
__global__ void copy_vec4(const float *in, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n / 4) reinterpret_cast<float4 *>(out)[i] = reinterpret_cast<const float4 *>(in)[i];
}
```
```cuda solution
__global__ void copy_vec4(const float *in, float *out, int n) {
    int n4 = n / 4;
    const float4 *in4 = reinterpret_cast<const float4 *>(in);
    float4 *out4 = reinterpret_cast<float4 *>(out);
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) out4[i] = in4[i];
    int tail = n4 * 4 + blockIdx.x * blockDim.x + threadIdx.x;
    if (tail < n) out[tail] = in[tail];
}
```
```cuda tests
int main() {
    for (int n : {0, 1, 3, 4, 5, 1023, 100002}) {
        float *in, *out;
        cudaMallocManaged(&in, (n + 1) * sizeof(float));
        cudaMallocManaged(&out, (n + 1) * sizeof(float));
        for (int i = 0; i <= n; i++) { in[i] = i + 0.5f; out[i] = -1; }
        copy_vec4<<<8, 128>>>(in, out, n);
        CHECK_CUDA(cudaDeviceSynchronize());
        int bad = 0;
        for (int i = 0; i < n; i++) bad += out[i] != in[i];
        CHECK_INT(bad, 0);
        CHECK_DBL(out[n], -1, 0);                       // nothing written past the end
        cudaFree(in); cudaFree(out);
    }
    return CM_DONE();
}
```
- **L2–L4** The number of whole `float4`s, and the reinterpreted pointers.
- **L5–L6** A grid-stride loop over the vectors, so a fixed grid of 8 × 128 threads covers any size. The starter had no loop, so it copied only the first 1024 vectors and never the leftovers.
- **L7–L8** The last `n % 4` elements are handled by the first 0–3 threads of the grid, as plain floats. Writing past `n` would corrupt neighbouring data, and the test checks the element just past the end.
:::

## 7.4 Caches and read-only data

All global loads go through **L2**. On recent GPUs they're also cached in **L1** by default. Caches help when data is reused: by the same thread, by neighbouring threads (stencils), or by other blocks in the same wave (L2).

Hints you can give the compiler:

- `const float *__restrict__ in` promises that no other pointer aliases `in` during the kernel. The compiler can then keep values in registers across stores and route loads through the read-only (texture) data path. `__restrict__` on every pointer argument is a cheap, common optimisation, but only valid if the arrays really don't overlap.
- `__ldg(&in[i])` forces a load through the read-only cache.
- Cache-control intrinsics (`__ldcs`, streaming; `__ldcg`, cache in L2 only) and, from Ampere, L2 persistence windows (`cudaAccessPolicyWindow`) tune the policy for data that's used once or reused heavily.

**Effective bandwidth** is the number you compare with the hardware peak:

> effective bandwidth = (bytes read + bytes written) ÷ time

A good streaming kernel reaches 75–90% of the peak (about 240–290 GB/s on a T4). If yours reaches 30%, the access pattern or the parallelism is the problem.

:::quiz single
What does `__restrict__` on a kernel's pointer arguments promise?
- [ ] The pointers are aligned to 16 bytes
- [x] The arrays they point to don't overlap, so the compiler may reorder and cache accesses
- [ ] The data is read-only
- [ ] The pointers are device pointers
> A broken promise is undefined behaviour: wrong results, silently.
:::

:::quiz multi
A kernel reads 1 GB and writes 1 GB in 10 ms. Which statements are true?
- [x] Its effective bandwidth is 200 GB/s
- [x] On a T4 (320 GB/s peak) that's about 62% of the peak
- [ ] Its effective bandwidth is 100 GB/s
- [ ] Effective bandwidth can't exceed half the peak for copy kernels
> Count both directions: 2 GB / 0.01 s.
:::

:::exercise Effective bandwidth
Write `double effective_bw(double bytes_read, double bytes_written, float ms)` in GB/s (10⁹ bytes per second), and `double percent_of_peak(double bw, double peak)`. Then, for a SAXPY `y = a·x + y` on `n` floats, write `double saxpy_bytes(long long n)`, the bytes the kernel must move.
```cuda starter
double effective_bw(double bytes_read, double bytes_written, float ms) {
    return bytes_read / ms;
}

double percent_of_peak(double bw, double peak) {
    return bw / peak;
}

double saxpy_bytes(long long n) {
    return 2.0 * n;
}
```
```cuda solution
double effective_bw(double bytes_read, double bytes_written, float ms) {
    return (bytes_read + bytes_written) / (ms * 1e-3) / 1e9;
}

double percent_of_peak(double bw, double peak) {
    return 100.0 * bw / peak;
}

double saxpy_bytes(long long n) {
    return 3.0 * n * sizeof(float);
}
```
```cuda tests
int main() {
    CHECK_DBL(effective_bw(1e9, 1e9, 10.0f), 200.0, 1e-9);
    CHECK_DBL(effective_bw(4e8, 0, 2.0f), 200.0, 1e-9);
    CHECK_DBL(percent_of_peak(240, 320), 75.0, 1e-9);
    CHECK_DBL(saxpy_bytes(1000000), 12e6, 0);
    CHECK_DBL(effective_bw(saxpy_bytes(100000000), 0, 4.0f), 300.0, 1e-9);
    return CM_DONE();
}
```
- **L1–L3** Add both directions, convert milliseconds to seconds and bytes to gigabytes. The starter ignored writes and units.
- **L5–L7** As a percentage.
- **L9–L11** SAXPY reads `x` and `y` and writes `y`: three floats, 12 bytes per element. 10⁸ elements in 4 ms would be 300 GB/s, about 94% of a T4's peak.
:::

## 7.5 The transpose problem

Transposing a matrix, `out[c][r] = in[r][c]`, is the canonical coalescing problem. With threads indexed along the columns, the reads of a row are coalesced, but the writes go down a column of the output with a stride of the matrix height. Swap the roles and the reads become strided instead. **No assignment of threads makes both coalesced.** Module 8 solves this with shared memory: read a tile coalesced, transpose it in shared memory, write it coalesced.

```cuda
#include <cstdio>

__global__ void transpose_naive(const float *in, float *out, int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;          // consecutive threads: consecutive columns
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < rows && c < cols) out[c * rows + r] = in[r * cols + c];   // coalesced read, strided write
}

int main() {
    const int rows = 3, cols = 5;
    float *in, *out;
    cudaMallocManaged(&in, rows * cols * sizeof(float));
    cudaMallocManaged(&out, rows * cols * sizeof(float));
    for (int i = 0; i < rows * cols; i++) in[i] = i;
    transpose_naive<<<dim3(1, 1), dim3(32, 8)>>>(in, out, rows, cols);
    cudaDeviceSynchronize();
    for (int c = 0; c < cols; c++) {
        for (int r = 0; r < rows; r++) printf("%3.0f", out[c * rows + r]);
        printf("\n");
    }
    cudaFree(in); cudaFree(out);
}
```

:::quiz single
In `transpose_naive`, consecutive threads in x write to addresses how far apart?
- [ ] 4 bytes
- [x] `rows × 4` bytes
- [ ] `cols × 4` bytes
- [ ] 128 bytes
> Consecutive `c` means consecutive rows of the output, each `rows` floats long.
:::

:::quiz multi
Why is matrix transpose hard to coalesce with direct global memory accesses?
- [x] Reading rows coalesced forces writing columns strided
- [x] Reading columns coalesced is impossible in row-major storage
- [x] A staging buffer in shared memory can reorder the data within a tile
- [ ] Transposes don't move any data
> Shared memory acts as a fast scratch pad where the reordering is cheap.
:::

:::exercise A correct rectangular transpose
Write `transpose(const float *in, float *out, int rows, int cols)` for a rectangular row-major `rows × cols` matrix with a 2-D grid of 2-D blocks, so that `out` is the row-major `cols × rows` transpose. Consecutive threads in x must read consecutive elements of `in`.
```cuda starter
__global__ void transpose(const float *in, float *out, int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < rows && c < cols) out[r * cols + c] = in[c * rows + r];
}
```
```cuda solution
__global__ void transpose(const float *in, float *out, int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < rows && c < cols) out[c * rows + r] = in[r * cols + c];
}
```
```cuda tests
int main() {
    const int rows = 37, cols = 70;
    float *in, *out;
    cudaMallocManaged(&in, rows * cols * sizeof(float));
    cudaMallocManaged(&out, rows * cols * sizeof(float));
    for (int i = 0; i < rows * cols; i++) { in[i] = i; out[i] = -1; }
    dim3 block(32, 8), grid((cols + 31) / 32, (rows + 7) / 8);
    transpose<<<grid, block>>>(in, out, rows, cols);
    CHECK_CUDA(cudaDeviceSynchronize());
    int bad = 0;
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++) bad += out[c * rows + r] != in[r * cols + c];
    CHECK_INT(bad, 0);
    CHECK_DBL(out[1], 70, 0);                // out[0][1] = in[1][0]
    cudaFree(in); cudaFree(out);
    return CM_DONE();
}
```
- **L2–L3** x indexes columns, y rows, so a warp's 32 threads read 32 consecutive elements of a row of `in`.
- **L4** Element `(r, c)` of `in` lives at `r·cols + c`; in the `cols × rows` output it becomes element `(c, r)` at `c·rows + r`. The starter swapped the two formulas. With a square matrix that bug would only transpose twice (giving the identity); with a rectangle it reads out of bounds. Testing rectangular, odd-sized matrices catches it.
:::

## Module project: a memory-access laboratory

**Goal.** Measure, on a real GPU, the bandwidth of every access pattern from this module, and compare each with the prediction of the sector model. The lab has four parts:

- one templated copy kernel `out[i] = in[f(i)]` per pattern: unit stride, offset by 1, stride 2/4/8/32, a random permutation, `float4`, and AoS-vs-SoA field reads;
- timing with CUDA events, best of 5 runs, reporting effective GB/s counting the **useful** bytes;
- for each pattern, the sector model's predicted efficiency (from §7.2's function) next to the measured fraction of the unit-stride bandwidth;
- a correctness check of every kernel against the CPU.

The program needs a real GPU: press ▶ Run to measure the T4 behind the browser runner, or compile it on your own machine.

:::answer Full solution with line-by-line explanation
```cuda gpu
#include <cstdio>
#include <set>
#include <vector>
#include <algorithm>

struct P4 { float x, y, z, m; };

template <int STRIDE, int OFFSET>
__global__ void gather(const float *__restrict__ in, float *__restrict__ out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        out[i] = in[(long long)i * STRIDE + OFFSET];
}

__global__ void gather_idx(const float *__restrict__ in, const int *__restrict__ idx, float *__restrict__ out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        out[i] = in[idx[i]];
}

__global__ void copy4(const float4 *__restrict__ in, float4 *__restrict__ out, int n4) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x)
        out[i] = in[i];
}

__host__ __device__ float value(size_t i) { return (float)(i % 1000003); }

__global__ void fill(float *x, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        x[i] = value(i);
}

__global__ void aos_x(const P4 *__restrict__ p, float *__restrict__ out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        out[i] = p[i].x;
}

double model(int elem, int stride, int offset) {
    std::set<long long> s;
    for (int l = 0; l < 32; l++) {
        long long a = (long long)(offset + l * stride) * elem;
        for (long long k = a / 32; k <= (a + elem - 1) / 32; k++) s.insert(k);
    }
    return (32.0 * elem) / (32.0 * s.size());
}

template <typename F>
float best_ms(F launch) {
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    float best = 1e30f;
    for (int rep = 0; rep < 5; rep++) {
        cudaEventRecord(a);
        launch();
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms;
        cudaEventElapsedTime(&ms, a, b);
        best = std::min(best, ms);
    }
    cudaEventDestroy(a); cudaEventDestroy(b);
    return best;
}

int main() {
    const int n = 1 << 22;
    const size_t big = (size_t)n * 33;
    float *in, *out;
    int *idx;
    cudaMalloc(&in, big * sizeof(float));
    cudaMalloc(&out, n * sizeof(float));
    cudaMalloc(&idx, n * sizeof(int));
    fill<<<1024, 256>>>(in, big);
    std::vector<int> perm(n);
    unsigned s = 7;
    for (int i = 0; i < n; i++) perm[i] = i;
    for (int i = n - 1; i > 0; i--) { s = s * 1664525u + 1013904223u; std::swap(perm[i], perm[s % (i + 1)]); }
    cudaMemcpy(idx, perm.data(), n * sizeof(int), cudaMemcpyHostToDevice);

    const int G = 4 * 40 * 8, B = 256;
    std::vector<float> got(n);
    auto check = [&](auto ref) {
        cudaMemcpy(got.data(), out, n * sizeof(float), cudaMemcpyDeviceToHost);
        for (int i = 0; i < n; i += 997) if (got[i] != ref(i)) return false;
        return true;
    };
    double base_bw = 0;
    printf("%-22s %9s %8s %8s  %s\n", "pattern", "GB/s", "of unit", "model", "check");
    auto report = [&](const char *name, float ms, double useful_bytes, double pred, bool ok) {
        double bw = useful_bytes / (ms * 1e-3) / 1e9;
        if (base_bw == 0) base_bw = bw;
        printf("%-22s %9.1f %7.0f%% %7.0f%%  %s\n", name, bw, 100 * bw / base_bw, 100 * pred, ok ? "ok" : "WRONG");
    };
    double bytes = 2.0 * n * sizeof(float);
#define RUN(S, O, NAME) { float ms = best_ms([&] { gather<S, O><<<G, B>>>(in, out, n); }); \
    report(NAME, ms, bytes, model(4, S, O), check([&](int i) { return value((size_t)i * S + O); })); }
    RUN(1, 0, "unit stride");
    RUN(1, 1, "offset by 1");
    RUN(2, 0, "stride 2");
    RUN(4, 0, "stride 4");
    RUN(8, 0, "stride 8");
    RUN(32, 0, "stride 32");
    {
        float ms = best_ms([&] { gather_idx<<<G, B>>>(in, idx, out, n); });
        report("random permutation", ms, 3.0 * n * sizeof(float), 0.125, check([&](int i) { return value(perm[i]); }));
    }
    {
        float ms = best_ms([&] { copy4<<<G, B>>>((const float4 *)in, (float4 *)out, n / 4); });
        report("float4 copy", ms, bytes, 1.0, check([&](int i) { return value(i); }));
    }
    {
        float ms = best_ms([&] { aos_x<<<G, B>>>((const P4 *)in, out, n); });
        report("AoS field (x of 4)", ms, bytes, model(4, 4, 0), check([&](int i) { return value((size_t)i * 4); }));
    }
    cudaFree(in); cudaFree(out); cudaFree(idx);
}
```
- **L1–L4** Headers.
- **L6** A 16-byte particle struct for the AoS test.
- **L8–L12** One kernel template for every strided pattern: compile-time stride and offset, a grid-stride loop, and `__restrict__` pointers. Writes are always unit-stride, so only the reads vary.
- **L14–L17** Random access through an index array: the index read is coalesced, the data read is not.
- **L19–L22** A pure `float4` copy for comparison.
- **L24–L29** The input is generated on the GPU from a formula that the host can also evaluate, so checking needs no 550 MB host copy.
- **L31–L34** Reading one field of an AoS array is a stride-4 access in disguise.
- **L36–L43** The sector model from §7.2: the fraction of fetched bytes that are useful for one warp's request.
- **L45–L61** Event timing as in Module 1, taking the best of five runs to suppress noise. The lambda parameter lets one function time any launch.
- **L64–L76** A source array 33× larger than the output (room for stride 32 plus the offset), filled on the device, and a pseudo-random permutation (a Fisher–Yates shuffle) for the random gather.
- **L78** A fixed grid of 1280 blocks of 256 threads, eight full waves on a T4 (40 SMs × 4 blocks), with grid-stride loops.
- **L80–L84** Verification: copy the output back and compare every 997th element with the formula.
- **L85–L91** A report line: bandwidth counted in **useful** bytes (one 4-byte read and one write per element). The first row, unit stride, is the 100% reference.
- **L92–L100** One macro per strided pattern: time it, predict it, check it.
- **L101–L104** The random gather moves an extra 4-byte index per element, which is included in its useful bytes.
- **L105–L112** The `float4` copy and the AoS field read.

On the Tesla T4 behind the browser runner, a run printed:

```text
pattern                     GB/s  of unit    model  check
unit stride                230.7     100%     100%  ok
offset by 1                227.6      99%      80%  ok
stride 2                   165.6      72%      50%  ok
stride 4                   104.1      45%      25%  ok
stride 8                    54.8      24%      12%  ok
stride 32                   26.3      11%      12%  ok
random permutation          27.0      12%      12%  ok
float4 copy                234.1     101%     100%  ok
AoS field (x of 4)         104.3      45%      25%  ok
```

Read it against the model:

- **Unit stride reaches 230 GB/s**, 72% of the T4's 320 GB/s peak, typical for a simple copy.
- **Offsets are nearly free.** The extra sector each warp fetches is usually the one its neighbouring warp needs next, so it's already in L2.
- **Strides 2–8 follow the model** once you remember that the unit-stride writes cost the same in every row. Stride 2 moves 8 bytes read + 4 written per element for 8 useful bytes: 8/12 = 67% predicted, 72% measured. Stride 4: 8/20 = 40% vs 45%. Stride 8: 8/36 = 22% vs 24%.
- **Stride 32 and random access are worse than the sector model**: 11–12% instead of 22–30%. Here every warp's 32 sectors are scattered across different DRAM pages, and DRAM row switches (plus address-translation misses) add cost that sector counting ignores. Scattered access is the worst case on any memory system.
- **`float4` matches or slightly beats the scalar copy**: same traffic, fewer instructions.
- **One field of a 4-field struct costs exactly as much as stride 4**, because it *is* stride 4: the strongest argument for structure-of-arrays.

Your numbers will vary by a few percent from run to run, and more on other GPUs.
:::
