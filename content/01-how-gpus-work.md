---
title: "How GPUs Work: Your First CUDA Program"
part: Part I · Foundations
focus: ★☆☆ Beginner
time: 10 h
summary: Why GPUs exist and what they are good at - latency-oriented CPUs versus throughput-oriented GPUs, and when a problem suits the GPU; the CUDA programming model - host and device, kernels, the <<<grid, block>>> launch, asynchrony and synchronisation; how nvcc turns one .cu file into CPU code plus PTX and SASS for the GPU, and what compute capability means; your first parallel kernels with threadIdx, blockIdx and blockDim; and querying the GPU you are running on. Project: a Mandelbrot-set renderer that computes every pixel in its own GPU thread.
---

A modern GPU is a processor with tens of thousands of threads in flight. It was built to shade millions of pixels per frame, and it turned out to be equally good at the arithmetic of science and AI: simulating molecules and galaxies, solving PDEs, training neural networks. **CUDA** is NVIDIA's platform for programming those GPUs in C++. You write ordinary C++ for the CPU (the *host*) plus special functions called **kernels** that run on the GPU (the *device*), many thousands of copies at once.

Every example on these pages is real CUDA: press **▶ Run** and it is compiled with `nvcc` and executed on an NVIDIA GPU through Compiler Explorer. **PTX** shows the GPU assembly the compiler produced.

## 1.1 Latency versus throughput

A CPU core is designed to finish **one** instruction stream as fast as possible. It spends most of its silicon on large caches, branch prediction and out-of-order execution to hide memory latency for that one stream. A GPU makes the opposite bet: it spends its silicon on **many simple arithmetic units**, and hides memory latency by keeping so many threads resident that whenever some wait for memory, others are ready to compute.

:::figure
<svg viewBox="0 0 660 250" xmlns="http://www.w3.org/2000/svg" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
<text x="150" y="18" text-anchor="middle" font-weight="700" fill="currentColor">CPU: a few powerful cores</text>
<rect x="20" y="28" width="260" height="200" rx="8" fill="none" stroke="currentColor" opacity=".4"/>
<g fill="#4c8bf5" fill-opacity=".85"><rect x="32" y="40" width="70" height="60" rx="5"/><rect x="112" y="40" width="70" height="60" rx="5"/><rect x="32" y="108" width="70" height="60" rx="5"/><rect x="112" y="108" width="70" height="60" rx="5"/></g>
<g fill="#fff" font-size="10" text-anchor="middle"><text x="67" y="74">core + OoO</text><text x="147" y="74">core + OoO</text><text x="67" y="142">core + OoO</text><text x="147" y="142">core + OoO</text></g>
<rect x="192" y="40" width="78" height="128" rx="5" fill="#f2a93b" fill-opacity=".8"/><text x="231" y="100" text-anchor="middle" fill="#000" font-size="11">large</text><text x="231" y="114" text-anchor="middle" fill="#000" font-size="11">caches</text>
<rect x="32" y="176" width="238" height="42" rx="5" fill="#8e6bd8" fill-opacity=".7"/><text x="151" y="201" text-anchor="middle" fill="#fff">DRAM ~100 GB/s</text>
<text x="500" y="18" text-anchor="middle" font-weight="700" fill="currentColor">GPU: many simple cores in SMs</text>
<rect x="360" y="28" width="280" height="200" rx="8" fill="none" stroke="currentColor" opacity=".4"/>
<g fill="#3fb57a" fill-opacity=".85">
<rect x="370" y="38" width="62" height="52" rx="4"/><rect x="438" y="38" width="62" height="52" rx="4"/><rect x="506" y="38" width="62" height="52" rx="4"/><rect x="574" y="38" width="56" height="52" rx="4"/>
<rect x="370" y="96" width="62" height="52" rx="4"/><rect x="438" y="96" width="62" height="52" rx="4"/><rect x="506" y="96" width="62" height="52" rx="4"/><rect x="574" y="96" width="56" height="52" rx="4"/></g>
<g fill="#fff" font-size="10" text-anchor="middle"><text x="401" y="60">SM</text><text x="469" y="60">SM</text><text x="537" y="60">SM</text><text x="602" y="60">SM</text><text x="401" y="118">SM</text><text x="469" y="118">SM</text><text x="537" y="118">SM</text><text x="602" y="118">SM</text>
<text x="401" y="76" font-size="8">128 lanes</text><text x="469" y="76" font-size="8">128 lanes</text><text x="537" y="76" font-size="8">128 lanes</text><text x="602" y="76" font-size="8">128 lanes</text></g>
<rect x="370" y="154" width="260" height="18" rx="4" fill="#f2a93b" fill-opacity=".8"/><text x="500" y="167" text-anchor="middle" fill="#000" font-size="10">shared L2 cache</text>
<rect x="370" y="178" width="260" height="40" rx="5" fill="#8e6bd8" fill-opacity=".7"/><text x="500" y="202" text-anchor="middle" fill="#fff">HBM / GDDR ~1–3 TB/s</text>
<text x="330" y="244" text-anchor="middle" fill="currentColor" opacity=".7" font-size="11">CPU: minimise the time of one thread · GPU: maximise the work finished per second</text>
</svg>
A CPU devotes its area to making a few threads fast; a GPU devotes it to arithmetic units grouped into streaming multiprocessors (SMs), and feeds them with very high memory bandwidth.
:::

Typical numbers (2024–2026 hardware):

| | Server CPU | Data-centre GPU (e.g. H100) |
|---|---|---|
| cores / lanes | 32–128 cores | 132 SMs × 128 FP32 lanes ≈ 17 000 |
| threads in flight | 64–256 | up to 2048 per SM ≈ 270 000 |
| peak FP32 | ~5 TFLOP/s | ~67 TFLOP/s (plus ~1 000 on tensor cores) |
| memory bandwidth | ~0.3 TB/s | ~3.3 TB/s |
| latency of one operation | low | high — hidden by parallelism |

So a GPU wins when a problem has **lots of independent work** — the same operation over millions of elements — and loses when the work is sequential, branchy, or too small to fill the machine. Typical GPU-friendly tasks: dense and sparse linear algebra, stencils and PDEs, Monte Carlo, N-body forces, FFTs, image processing, and neural networks.

:::quiz single
Why can a GPU tolerate a memory latency of several hundred cycles without large caches for every core?
- [ ] Its memory is faster than a CPU's cache
- [x] It keeps so many threads resident that while some wait for memory, others are ready to compute
- [ ] GPU programs never read memory
- [ ] It predicts which memory will be needed
> This is *latency hiding by parallelism*: the GPU switches between warps for free every cycle.
:::

:::quiz multi
Which workloads suit a GPU well?
- [x] Applying the same update to every cell of a 4096 × 4096 grid
- [x] Computing forces between 100 000 particles
- [ ] Parsing a single JSON file character by character
- [x] Multiplying two large matrices
> Sequential, dependency-heavy work (like a parser's state machine) leaves the GPU's thousands of lanes idle.
:::

## 1.2 Host, device and kernels

A CUDA program is a C++ program with two kinds of code:

- **Host code** runs on the CPU: `main`, file I/O, allocating GPU memory, launching work.
- **Device code** runs on the GPU. A function marked **`__global__`** is a **kernel**: it is called from the host and executed by many GPU threads at once. A function marked **`__device__`** runs on the GPU and is called from kernels.

A kernel launch names the kernel and its **execution configuration** in triple angle brackets: `kernel<<<blocks, threadsPerBlock>>>(args)`. Every thread runs the same function body, and finds out *which* thread it is through built-in variables.

```cuda
#include <cstdio>

__global__ void hello() {
    printf("Hello from thread %d of block %d\n", threadIdx.x, blockIdx.x);
}

int main() {
    hello<<<2, 4>>>();            // 2 blocks of 4 threads = 8 threads
    cudaDeviceSynchronize();      // wait for the GPU to finish (and flush its printf buffer)
    printf("Back on the CPU\n");
}
```

Three things to notice:

1. **Launches are asynchronous.** `hello<<<2, 4>>>()` queues the work and returns immediately; the CPU keeps going. `cudaDeviceSynchronize()` blocks until the GPU has finished. Without it, `main` could return before the kernel runs.
2. **Order between threads isn't guaranteed.** Blocks may run in any order, on any SM. Output from different blocks may interleave differently from run to run.
3. **Kernels return `void`.** Results come back through memory the kernel writes.

```cuda
#include <cstdio>

__device__ int square(int x) { return x * x; }          // GPU helper, callable from kernels

__global__ void squares(int *out) {
    int i = threadIdx.x;                                 // 0..blockDim.x-1
    out[i] = square(i);
}

int main() {
    int *out;
    cudaMallocManaged(&out, 8 * sizeof(int));            // memory both CPU and GPU can access
    squares<<<1, 8>>>(out);
    cudaDeviceSynchronize();                             // must finish before the CPU reads `out`
    for (int i = 0; i < 8; i++) printf("%d ", out[i]);
    printf("\n");
    cudaFree(out);
}
```

`cudaMallocManaged` allocates **unified memory**, which the CPU and GPU can both access; the driver migrates pages as needed. It's the simplest way to start. Module 4 covers explicit device memory (`cudaMalloc` + `cudaMemcpy`), which gives full control.

```cuda error
__global__ int twice(int x) {     // error: a __global__ function must return void
    return 2 * x;
}

int main() {}
```

:::quiz single
What does `kernel<<<4, 64>>>(p)` do?
- [ ] Calls `kernel` 4 times, each with 64 arguments
- [x] Launches 4 blocks of 64 threads, so 256 threads each run `kernel(p)`
- [ ] Launches 64 blocks of 4 threads
- [ ] Runs `kernel` on 4 GPUs
> The first value is the number of blocks (the grid size), the second the threads per block.
:::

:::quiz multi
Which statements about kernel launches are true?
- [x] The launch returns to the CPU before the kernel has finished
- [x] `cudaDeviceSynchronize()` waits for all previously launched GPU work
- [ ] Blocks always execute in order of `blockIdx.x`
- [x] A `__global__` function must return `void`
> No ordering between blocks is guaranteed; design kernels so that order doesn't matter.
:::

:::exercise Fill an array on the GPU
Write the kernel `__global__ void fill(int *a, int n, int value)` that sets `a[i] = value` for every `i < n`, where `i = blockIdx.x * blockDim.x + threadIdx.x`. The tests launch more threads than elements (a whole number of blocks), so **threads with `i >= n` must do nothing** — the tests check that the memory just past the end is untouched.
```cuda starter
__global__ void fill(int *a, int n, int value) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    a[i] = value;
}
```
```cuda solution
__global__ void fill(int *a, int n, int value) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        a[i] = value;
    }
}
```
```cuda tests
int main() {
    const int n = 1000, guard = 64;
    int *a;
    cudaMallocManaged(&a, (n + guard) * sizeof(int));
    for (int i = 0; i < n + guard; i++) a[i] = -1;
    fill<<<(n + 127) / 128, 128>>>(a, n, 7);          // 8 blocks x 128 = 1024 threads for 1000 elements
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_INT(a[0], 7);
    CHECK_INT(a[n - 1], 7);
    int bad = 0;
    for (int i = 0; i < n; i++) bad += a[i] != 7;
    CHECK_INT(bad, 0);
    int touched = 0;
    for (int i = n; i < n + guard; i++) touched += a[i] != -1;
    CHECK_INT(touched, 0);
    cudaFree(a);
    return CM_DONE();
}
```
- **L1** `__global__` marks a kernel: launched from the host, executed by every thread of the grid.
- **L2** The standard 1-D global index: the block's offset (`blockIdx.x * blockDim.x`) plus the thread's position inside its block.
- **L3–L5** The **bounds check**. Grids come in whole blocks, so the last block usually has threads past the end of the data. Without the check they write out of bounds. On a real GPU that corrupts other allocations or triggers an *illegal address* error, so the bug can stay hidden for a long time. The starter overwrote 24 elements of the guard region.
:::

:::exercise Reverse into a second array
Write `__global__ void reverse(const int *in, int *out, int n)` so that `out[n - 1 - i] = in[i]` for every `i < n`, one element per thread. The tests use a size that isn't a multiple of the block size.
```cuda starter
__global__ void reverse(const int *in, int *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[n - i] = in[i];
}
```
```cuda solution
__global__ void reverse(const int *in, int *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[n - 1 - i] = in[i];
}
```
```cuda tests
int main() {
    const int n = 333;
    int *in, *out;
    cudaMallocManaged(&in, n * sizeof(int));
    cudaMallocManaged(&out, (n + 1) * sizeof(int));
    for (int i = 0; i < n; i++) { in[i] = i * 3; out[i] = -1; }
    out[n] = -7;
    reverse<<<(n + 31) / 32, 32>>>(in, out, n);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_INT(out[0], (n - 1) * 3);
    CHECK_INT(out[n - 1], 0);
    CHECK_INT(out[n / 2], (n - 1 - n / 2) * 3);
    CHECK_INT(out[n], -7);
    cudaFree(in); cudaFree(out);
    return CM_DONE();
}
```
- **L1** `in` is `const`: the kernel only reads it, and saying so lets the compiler use read-only caching paths.
- **L2–L3** Each thread moves one element to its mirrored position. Index `n − 1 − i` maps 0 to the last element and `n − 1` to 0. The starter's `n − i` was off by one: it wrote one element past the end (overwriting the guard value) and never filled `out[0]`. Off-by-one errors in index arithmetic are the most common CUDA bug, so make a habit of checking the first and last element.
:::

## 1.3 From .cu to GPU machine code

`nvcc`, the CUDA compiler driver, splits a `.cu` file in two. Host code goes to the system C++ compiler (gcc, clang or MSVC). Device code is compiled into:

- **PTX**, a virtual instruction set, stable across GPU generations (like a portable assembly);
- **SASS**, the real machine code for a specific GPU architecture.

Both are embedded in the executable as a **fat binary**. At run time the driver picks the SASS that matches your GPU, or JIT-compiles the PTX if there is none.

:::flow
your_program.cu | host code + device code in one file
nvcc front end | separates them
host C++ compiler | CPU code that also contains the launch stubs
device compiler (NVVM) | device code → PTX (virtual ISA, e.g. compute_80)
ptxas | PTX → SASS machine code for a real GPU (e.g. sm_80)
fat binary | SASS + PTX embedded in the executable; the driver JIT-compiles PTX for newer GPUs
:::

The GPU generation is identified by its **compute capability** (CC), `major.minor`: 7.0 Volta (V100), 7.5 Turing (T4, RTX 20xx), 8.0 Ampere (A100), 8.6 (RTX 30xx), 8.9 Ada (RTX 40xx, L4), 9.0 Hopper (H100), 10.x/12.x Blackwell. Features such as tensor-core types, larger shared memory or thread-block clusters depend on it. Choose targets with `-arch`:

```bash
nvcc -O2 -arch=sm_80 saxpy.cu -o saxpy                # SASS for sm_80 plus PTX for compute_80
nvcc -O2 -gencode arch=compute_70,code=sm_70 \
         -gencode arch=compute_80,code=sm_80 \
         -gencode arch=compute_90,code=[sm_90,compute_90] app.cu -o app   # several targets
nvcc -arch=native app.cu                               # build for the GPU in this machine
nvcc --ptx kernel.cu -o kernel.ptx                     # just emit PTX
cuobjdump -sass app                                    # disassemble the SASS in a binary
```

**About the in-browser GPU.** The ▶ Run buttons in this course send your code to Compiler Explorer, which compiles it with `nvcc -arch=sm_75` and runs it on an **NVIDIA Tesla T4**: compute capability 7.5, 40 SMs, 1024 threads per SM, 48 KiB of shared memory per block, 4 MiB of L2 and about 15 GiB of memory. Features that need a newer GPU (bf16 tensor cores, thread-block clusters, TMA) are compiled but not run there; those examples say so.

Press **PTX** on the next example to see what one line of CUDA becomes. You'll recognise `ld.global` (load from global memory), `fma.rn.f32` (fused multiply-add) and `st.global`. The special registers `%ctaid.x`, `%ntid.x` and `%tid.x` are `blockIdx.x`, `blockDim.x` and `threadIdx.x`: CTA, "cooperative thread array", is the hardware name for a block.

```cuda
#include <cstdio>

__global__ void saxpy(int n, float a, const float *x, float *y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}

int main() {
    const int n = 1 << 20;
    float *x, *y;
    cudaMallocManaged(&x, n * sizeof(float));
    cudaMallocManaged(&y, n * sizeof(float));
    for (int i = 0; i < n; i++) { x[i] = 1.0f; y[i] = 2.0f; }
    saxpy<<<(n + 255) / 256, 256>>>(n, 3.0f, x, y);
    cudaDeviceSynchronize();
    float maxErr = 0;
    for (int i = 0; i < n; i++) maxErr = fmaxf(maxErr, fabsf(y[i] - 5.0f));
    printf("max error: %g\n", maxErr);
    cudaFree(x); cudaFree(y);
}
```

:::quiz single
What is PTX?
- [ ] The CPU assembly that nvcc generates
- [x] A virtual GPU instruction set that the driver can compile to the machine code of any later GPU
- [ ] A profiler
- [ ] The name of NVIDIA's newest GPU
> PTX gives forward compatibility: a binary with PTX for compute_70 runs on a 2026 GPU via JIT compilation.
:::

:::quiz multi
Which statements about compute capability and `-arch` are true?
- [x] Compute capability identifies the GPU architecture generation and its feature set
- [x] Embedding PTX lets the driver JIT-compile the code for newer GPUs
- [x] SASS built for sm_90 does not run on an sm_80 GPU
- [ ] Compute capability is the number of SMs
> SASS is architecture-specific; PTX is the portable part of the fat binary.
:::

:::exercise A device helper function
Physics codes evaluate the same formula for every element. Write a `__device__` function `float lj(float r)` returning the Lennard-Jones potential 4·(r⁻¹² − r⁻⁶) (with ε = σ = 1). Then write the kernel `__global__ void lj_kernel(const float *r, float *e, int n)` that stores `lj(r[i])` in `e[i]` for every valid `i`.
```cuda starter
__device__ float lj(float r) {
    float ir6 = 1.0f / (r * r * r * r * r * r);
    return 4.0f * (ir6 - ir6 * ir6);
}

__global__ void lj_kernel(const float *r, float *e, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) e[i] = lj(r[i]);
}
```
```cuda solution
__device__ float lj(float r) {
    float r2 = r * r;
    float ir6 = 1.0f / (r2 * r2 * r2);
    return 4.0f * (ir6 * ir6 - ir6);
}

__global__ void lj_kernel(const float *r, float *e, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) e[i] = lj(r[i]);
}
```
```cuda tests
int main() {
    const int n = 300;
    float *r, *e;
    cudaMallocManaged(&r, n * sizeof(float));
    cudaMallocManaged(&e, n * sizeof(float));
    for (int i = 0; i < n; i++) r[i] = 0.9f + 0.01f * i;
    lj_kernel<<<(n + 63) / 64, 64>>>(r, e, n);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_DBL(e[10], 0.0f, 1e-5);                         // r = 1: the potential crosses zero
    float rmin = powf(2.0f, 1.0f / 6.0f);
    int k = (int)lroundf((rmin - 0.9f) / 0.01f);
    CHECK_DBL(e[k], 4.0 * (pow(r[k], -12) - pow(r[k], -6)), 1e-4);
    CHECK(e[k] < -0.99f);                                 // the well depth is -1 at r = 2^(1/6)
    CHECK(e[0] > 0.0f);                                   // strongly repulsive at short range
    cudaFree(r); cudaFree(e);
    return CM_DONE();
}
```
- **L1** `__device__` functions run on the GPU and can only be called from device code (kernels or other `__device__` functions). The compiler usually inlines them, so they cost nothing.
- **L2–L3** Compute r⁻⁶ with three multiplications and one division. `powf` would be slower and less accurate.
- **L4** The attractive term is −r⁻⁶ and the repulsive term is +r⁻¹² = (r⁻⁶)². The starter had the signs reversed, turning the potential well into a hill.
- **L7–L10** Each thread handles one distance, with the usual bounds check.
:::

## 1.4 Threads, blocks and the grid

Threads are organised in two levels:

- A **block** is a group of up to 1024 threads that run on the **same SM**, can cooperate through fast **shared memory**, and can synchronise with each other.
- The **grid** is all the blocks of one launch. Blocks are independent: they may run in any order, concurrently or one after another, which is what lets the same program scale from a laptop GPU with 20 SMs to a data-centre GPU with 132.

Inside a kernel, four built-in variables describe a thread's position:

| Variable | Meaning |
|---|---|
| `threadIdx` | the thread's index inside its block (`.x`, `.y`, `.z`) |
| `blockIdx` | the block's index inside the grid |
| `blockDim` | the number of threads per block in each dimension |
| `gridDim` | the number of blocks in each dimension |

The hardware also groups every 32 consecutive threads of a block into a **warp**, the unit that actually executes instructions together (Module 6). Explore how indices map to data:

:::widget threadmap n=40 block=16
:::

The pattern you will write thousands of times is:

```cuda norun
int i = blockIdx.x * blockDim.x + threadIdx.x;   // global index of this thread
if (i < n) { /* work on element i */ }
// launched with: kernel<<<(n + B - 1) / B, B>>>(...);   // B = threads per block, often 128 or 256
```

`(n + B - 1) / B` is the integer ceiling of n / B: enough blocks to cover all n elements.

:::quiz single
With `kernel<<<(1000 + 255) / 256, 256>>>`, how many threads are launched, and how many are idle?
- [ ] 1000 launched, none idle
- [x] 1024 launched, 24 idle
- [ ] 256 launched, none idle
- [ ] 1280 launched, 280 idle
> ⌈1000/256⌉ = 4 blocks × 256 = 1024 threads; the 24 with i ≥ 1000 fail the bounds check.
:::

:::quiz multi
Which statements about blocks are true?
- [x] Threads of one block run on the same SM and can share fast on-chip memory
- [x] A block can have at most 1024 threads
- [ ] Blocks of a grid can synchronise with each other with `__syncthreads()`
- [x] Blocks must be independent, because they can run in any order
> `__syncthreads()` synchronises the threads of one block only.
:::

:::exercise Who am I?
Write a kernel `__global__ void whoami(int *gidx, int *bidx, int *tidx)` that every thread uses to record, at position `g = blockIdx.x * blockDim.x + threadIdx.x`, its global index in `gidx[g]`, its block index in `bidx[g]` and its thread index in `tidx[g]`. Then write `void launch_whoami(int *gidx, int *bidx, int *tidx, int blocks, int threads)` that launches it with the given configuration and waits for it.
```cuda starter
__global__ void whoami(int *gidx, int *bidx, int *tidx) {
    int g = threadIdx.x;
    gidx[g] = g;
    bidx[g] = blockIdx.x;
    tidx[g] = threadIdx.x;
}

void launch_whoami(int *gidx, int *bidx, int *tidx, int blocks, int threads) {
    whoami<<<threads, blocks>>>(gidx, bidx, tidx);
}
```
```cuda solution
__global__ void whoami(int *gidx, int *bidx, int *tidx) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    gidx[g] = g;
    bidx[g] = blockIdx.x;
    tidx[g] = threadIdx.x;
}

void launch_whoami(int *gidx, int *bidx, int *tidx, int blocks, int threads) {
    whoami<<<blocks, threads>>>(gidx, bidx, tidx);
    cudaDeviceSynchronize();
}
```
```cuda tests
int main() {
    const int B = 3, T = 4, N = B * T;
    int *g, *b, *t;
    cudaMallocManaged(&g, 64 * sizeof(int));
    cudaMallocManaged(&b, 64 * sizeof(int));
    cudaMallocManaged(&t, 64 * sizeof(int));
    for (int i = 0; i < 64; i++) g[i] = b[i] = t[i] = -1;
    launch_whoami(g, b, t, B, T);
    CHECK_INT(g[0], 0);
    CHECK_INT(g[N - 1], N - 1);
    CHECK_INT(b[5], 1);          // global thread 5 = block 1, thread 1
    CHECK_INT(t[5], 1);
    CHECK_INT(b[11], 2);
    CHECK_INT(t[11], 3);
    CHECK_INT(g[N], -1);         // nothing beyond the 12 launched threads
    cudaFree(g); cudaFree(b); cudaFree(t);
    return CM_DONE();
}
```
- **L2** Each thread computes its unique global index from its block's offset and its position in the block. The starter used `threadIdx.x` alone, so every block wrote to the same few slots.
- **L3–L5** Record the three indices so the host can inspect the mapping (block 1, thread 1 is global thread 5 when blocks have 4 threads).
- **L9** The order inside `<<< >>>` is **blocks first, then threads per block**. Swapping them, as the starter did, is a classic bug: it still launches 12 threads here, but with the wrong grouping.
- **L10** The launch is asynchronous: wait before the host reads the results.
:::

## 1.5 Knowing your GPU

Programs often need to adapt to the GPU they run on. `cudaGetDeviceProperties` returns its name, compute capability, number of SMs, memory sizes and limits:

```cuda gpu
#include <cstdio>

int main() {
    int count = 0;
    cudaGetDeviceCount(&count);
    printf("%d CUDA device(s)\n", count);
    for (int d = 0; d < count; d++) {
        cudaDeviceProp p;
        cudaGetDeviceProperties(&p, d);
        printf("device %d: %s, compute capability %d.%d\n", d, p.name, p.major, p.minor);
        printf("  SMs: %d, max threads per SM: %d, max threads per block: %d, warp size: %d\n",
               p.multiProcessorCount, p.maxThreadsPerMultiProcessor, p.maxThreadsPerBlock, p.warpSize);
        printf("  global memory: %.1f GiB, L2 cache: %d MiB, shared memory per block: %zu KiB\n",
               p.totalGlobalMem / 1073741824.0, p.l2CacheSize >> 20, p.sharedMemPerBlock / 1024);
        printf("  max resident threads on the whole GPU: %d\n", p.multiProcessorCount * p.maxThreadsPerMultiProcessor);
    }
}
```

Timing GPU work requires care: launches are asynchronous, the first launch pays one-off initialisation costs, and CPU timers measure the launch rather than the work. **CUDA events** are timestamps recorded in the GPU's own command stream:

```cuda gpu
#include <cstdio>

__global__ void scale(float *x, int n, float s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}

int main() {
    const int n = 1 << 24;                       // 16 M floats = 64 MiB
    float *x;
    cudaMalloc(&x, n * sizeof(float));
    cudaMemset(x, 0, n * sizeof(float));
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    scale<<<(n + 255) / 256, 256>>>(x, n, 2.0f); // warm-up: the first launch pays initialisation costs
    cudaEventRecord(start);
    for (int r = 0; r < 10; r++) scale<<<(n + 255) / 256, 256>>>(x, n, 2.0f);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);                  // wait until `stop` has actually happened
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    double bytes = 10.0 * 2 * n * sizeof(float); // each pass reads and writes every element
    printf("%.3f ms per pass, %.0f GB/s\n", ms / 10, bytes / (ms / 1000) / 1e9);
    cudaFree(x);
}
```

This kernel does almost no arithmetic, so its speed is set by **memory bandwidth**: compare the GB/s you get with the GPU's specification. That idea — measure, then compare with a hardware limit — runs through the whole course.

:::quiz single
Why do we time kernels with CUDA events rather than a CPU clock around the launch?
- [ ] CPU clocks are inaccurate
- [x] Launches are asynchronous, so a CPU timer around the launch measures only the time to queue it; events are recorded when the GPU reaches them
- [ ] Events make the kernel faster
- [ ] CPU timers can't measure milliseconds
> A CPU timer works too if you call `cudaDeviceSynchronize()` before stopping it; events avoid that host round-trip.
:::

:::quiz multi
Which practices make GPU timing measurements trustworthy?
- [x] Running a warm-up launch first
- [x] Repeating the kernel several times and averaging
- [x] Waiting for the stop event before reading the time
- [ ] Including `cudaMalloc` in the timed region
> Allocation is slow and usually done once; time the steady-state work you care about.
:::

:::exercise Choosing a launch configuration
Write `int blocks_for(int n, int threads)` returning the smallest number of blocks of `threads` threads that covers `n` elements (0 for n = 0), and `void square_all(float *d, int n)`, which launches the kernel `square_k` (already written for you at the top) over `n` elements with 256 threads per block, waits for it, and does nothing when `n` is 0 (a launch with zero blocks is an error).
```cuda starter
__global__ void square_k(float *d, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = d[i] * d[i];
}

int blocks_for(int n, int threads) {
    return n / threads;
}

void square_all(float *d, int n) {
    square_k<<<blocks_for(n, 256), 256>>>(d, n);
    cudaDeviceSynchronize();
}
```
```cuda solution
__global__ void square_k(float *d, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = d[i] * d[i];
}

int blocks_for(int n, int threads) {
    return (n + threads - 1) / threads;
}

void square_all(float *d, int n) {
    if (n == 0) return;
    square_k<<<blocks_for(n, 256), 256>>>(d, n);
    cudaDeviceSynchronize();
}
```
```cuda tests
int main() {
    CHECK_INT(blocks_for(1000, 256), 4);
    CHECK_INT(blocks_for(1024, 256), 4);
    CHECK_INT(blocks_for(1025, 256), 5);
    CHECK_INT(blocks_for(1, 128), 1);
    CHECK_INT(blocks_for(0, 128), 0);
    const int n = 777;
    float *d;
    cudaMallocManaged(&d, n * sizeof(float));
    for (int i = 0; i < n; i++) d[i] = i;
    square_all(d, n);
    CHECK_DBL(d[776], 776.0 * 776.0, 1e-3);
    square_all(d, 0);
    CHECK_CUDA(cudaGetLastError());
    cudaFree(d);
    return CM_DONE();
}
```
- **L1–L4** The kernel you are launching, given.
- **L6–L8** Integer ceiling division: adding `threads − 1` before dividing rounds up, so a partial last block is included. The starter's plain division dropped the last partial block, leaving the final elements unprocessed (here the last 9).
- **L10–L11** A grid with zero blocks is an invalid configuration: the launch would fail with `cudaErrorInvalidConfiguration`, and the error would stay recorded and surface at the next error check. Skip the launch instead.
- **L12–L13** Launch and wait, as before.
:::

## Module project: a Mandelbrot renderer on the GPU

**Goal.** Render the Mandelbrot set as ASCII art. Each character is a pixel; a pixel's value is the number of iterations of z ← z² + c (with c the pixel's position in the complex plane) before |z| exceeds 2, up to a maximum. Pixels are completely independent, so give **each pixel its own GPU thread**, which is the essence of data parallelism. Use a 1-D grid over all pixels, derive the pixel's row and column from its global index, check the result against a CPU version, and report how much work the GPU did.

:::answer Full solution with line-by-line explanation
```cuda
#include <cstdio>
#include <cstdlib>

constexpr int W = 72, H = 28, MAX_IT = 200;

__device__ __host__ int mandel(float cx, float cy) {
    float x = 0.0f, y = 0.0f;
    int it = 0;
    while (it < MAX_IT && x * x + y * y <= 4.0f) {
        float xt = x * x - y * y + cx;
        y = 2.0f * x * y + cy;
        x = xt;
        it++;
    }
    return it;
}

__device__ __host__ void pixel_to_c(int col, int row, float *cx, float *cy) {
    *cx = -2.2f + 3.0f * col / (W - 1);
    *cy = -1.2f + 2.4f * row / (H - 1);
}

__global__ void render(int *iters) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= W * H) return;
    int row = i / W, col = i % W;
    float cx, cy;
    pixel_to_c(col, row, &cx, &cy);
    iters[i] = mandel(cx, cy);
}

int main() {
    int *iters;
    cudaMallocManaged(&iters, W * H * sizeof(int));
    const int threads = 128, blocks = (W * H + threads - 1) / threads;
    render<<<blocks, threads>>>(iters);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { printf("CUDA error: %s\n", cudaGetErrorString(err)); return 1; }

    const char *shades = " .:-=+*#%@";
    long long total = 0;
    int mismatches = 0;
    for (int row = 0; row < H; row++) {
        for (int col = 0; col < W; col++) {
            int it = iters[row * W + col];
            total += it;
            float cx, cy;
            pixel_to_c(col, row, &cx, &cy);
            if (mandel(cx, cy) != it) mismatches++;
            putchar(it == MAX_IT ? '@' : shades[it % 9]);
        }
        putchar('\n');
    }
    printf("%d pixels in %d blocks of %d threads; %lld iterations in total\n", W * H, blocks, threads, total);
    printf("CPU check: %d of %d pixels differ\n", mismatches, W * H);
    cudaFree(iters);
    return mismatches < W * H / 50 ? 0 : 1;
}
```
- **L1–L4** The image size and iteration cap as compile-time constants, visible to both host and device code.
- **L6–L16** The escape-time iteration. `__device__ __host__` compiles the function for **both** processors, so the same code renders on the GPU and checks the result on the CPU. Iterate z ← z² + c using real and imaginary parts, stopping when |z|² > 4 or at the cap.
- **L18–L21** Map a pixel to a point of the complex plane: x from −2.2 to 0.8, y from −1.2 to 1.2. Also shared by host and device.
- **L23–L30** The kernel: one thread per pixel. The global index is unravelled into row and column (division and remainder by the width). Threads past the last pixel return early: the same bounds check as before, written as an early exit.
- **L32–L38** Unified memory for the result, enough 128-thread blocks to cover 72 × 28 = 2016 pixels (16 blocks), launch, and wait. `cudaDeviceSynchronize` also returns any error from the kernel.
- **L40–L53** Back on the CPU: draw each pixel as a character (points inside the set, which never escape, are `@`), total the iterations, and recompute every pixel on the CPU to verify the GPU result.
- **L54–L58** Report, and fail only if more than 2% of the pixels differ. A handful of boundary pixels may legitimately disagree: nvcc fuses `x * x - y * y + cx` into fused multiply-add instructions, which round once instead of twice. Near the edge of the set, that tiny difference can change the iteration count. (Module 23 covers floating point on the GPU.)

Output:

```text
...............:::::::::::------------------------------::::::::::::::::
.............::::::::--------------------=====+.#+++===-----::::::::::::
............::::::-------------------=======++****%##+=====----:::::::::
...........::::-------------------========++++#% -# #*+======-----::::::
..........:::-------------------========+++** %*#@-*#%*+++====------::::
.........::------------------========++****#%  @@@@@# #***+++===------::
........::-----------------======+++*%:+-  ==-#.@@@-*+:%:%##%**==-------
.......::---------------====++++++**#%:%@@-@@@@@@@@@@@@@:+-@=*#+==------
.......:------------===+++++++++***#.#**@@@@@@@@@@@@@@@@@@@@#%*++==-----
......:--------====++*.%##########% =-@@@@@@@@@@@@@@@@@@@@@@-:  +==-----
......----======++++*#%#-%:-:=-.  .*@@@@@@@@@@@@@@@@@@@@@@@@@@-#+===----
......-=======+++++*## :.@@@@@@@+=+@@@@@@@@@@@@@@@@@@@@@@@@@@@.#+===----
.....-======++***#%- .+%@@@@@@@@@@=@@@@@@@@@@@@@@@@@@@@@@@@@@@%*+====---
.....=++*# ###%%%::* @@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@.%*++====---
.....=++*# ###%%%::* @@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@.%*++====---
.....-======++***#%- .+%@@@@@@@@@@=@@@@@@@@@@@@@@@@@@@@@@@@@@@%*+====---
......-=======+++++*## :.@@@@@@@+=+@@@@@@@@@@@@@@@@@@@@@@@@@@@.#+===----
......----======++++*#%#-%:-:=-.  .*@@@@@@@@@@@@@@@@@@@@@@@@@@-#+===----
......:--------====++*.%##########% =-@@@@@@@@@@@@@@@@@@@@@@-:  +==-----
.......:------------===+++++++++***#.#**@@@@@@@@@@@@@@@@@@@@#%*++==-----
.......::---------------====++++++**#%:*@@-@@@@@@@@@@@@@:+-@=*#+==------
........::-----------------======+++*%:+-  ==-#.@@@-*+:%:%##%**==-------
.........::------------------========++****#%  @@@@@# #***+++===------::
..........:::-------------------========+++** %*#@-*#%*+++====------::::
...........::::-------------------========++++#% -# #*+======-----::::::
............::::::-------------------=======++****%##+=====----:::::::::
.............::::::::--------------------=====+.#+++===-----::::::::::::
...............:::::::::::------------------------------::::::::::::::::
2016 pixels in 16 blocks of 128 threads; 89682 iterations in total
CPU check: 0 of 2016 pixels differ
```

On a real GPU your picture and totals may differ in a few characters, for the FMA reason above. Pixels near the boundary of the set take up to 200 iterations, while those far outside escape after one or two. So threads of the same warp do very different amounts of work. This **load imbalance** and **warp divergence** reappear in Module 6.
:::
