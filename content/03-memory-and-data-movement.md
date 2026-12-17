---
title: Memory Management and Data Movement
part: Part I · Foundations
focus: ★☆☆ Beginner
time: 12 h
summary: Two address spaces and the bus between them. Device memory with cudaMalloc, cudaMemcpy and cudaFree, and the host/device pointer discipline; what transfers cost over PCIe and NVLink, and the first rule of GPU performance - keep data on the GPU; pinned (page-locked) host memory and why it copies faster; unified (managed) memory, page migration and prefetching; pitched 2-D allocations, cudaMemset, device-to-device copies and __device__/__constant__ variables with cudaMemcpyToSymbol. Project: a GPU-resident heat-equation solver that copies data back only for snapshots, compared with a naive version that copies every step.
---

So far, unified memory has hidden a fact that shapes all GPU programming: a discrete GPU has its **own memory**, physically separate from the CPU's RAM and connected to it by a bus. Data has to move between the two, and moving it is often more expensive than computing on it. This module makes the movement explicit, so you control where data lives and when it travels.

## 3.1 Host memory, device memory, and copies

The classic pattern has four steps: allocate on the device, copy the input over, launch, copy the result back.

| Call | Meaning |
|---|---|
| `cudaMalloc(&d, bytes)` | allocate `bytes` of **device** (GPU global) memory; `d` holds a device address |
| `cudaMemcpy(dst, src, bytes, kind)` | copy; `kind` is `cudaMemcpyHostToDevice`, `DeviceToHost`, `DeviceToDevice` or `Default` |
| `cudaMemset(d, value, bytes)` | fill device memory byte-wise (like `memset`) |
| `cudaFree(d)` | release device memory |

:::mem Explicit allocation and copies: the host and the GPU each have their own memory
```cuda
int main() {
    const int n = 4;
    int h[n] = {1, 2, 3, 4};
    int *d;
    cudaMalloc(&d, n * sizeof(int));
    cudaMemcpy(d, h, n * sizeof(int), cudaMemcpyHostToDevice);
    times10<<<1, n>>>(d);
    cudaMemcpy(h, d, n * sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d);
}
```
@ 3 | the host array lives on the CPU stack
stack main
  h : int[4] = 1 | 2 | 3 | 4 *
  d : int* = ?
@ 5 | cudaMalloc reserves GPU memory and stores its address in d. The address is meaningless to the CPU: dereferencing d on the host is a bug
stack main
  h : int[4] = 1 | 2 | 3 | 4
  d : int* -> #g *
device
  #g : int[4] = ? | ? | ? | ? *
@ 6 | cudaMemcpy host → device sends the 16 bytes over the bus
stack main
  h : int[4] = 1 | 2 | 3 | 4
  d : int* -> #g
device
  #g : int[4] = 1 | 2 | 3 | 4 *
@ 7 | the kernel runs on the GPU and works only on device memory
stack main
  h : int[4] = 1 | 2 | 3 | 4
  d : int* -> #g
device
  #g : int[4] = 10 | 20 | 30 | 40 *
@ 8 | copy device → host: this cudaMemcpy also waits for the kernel to finish, because both are in the same stream
stack main
  h : int[4] = 10 | 20 | 30 | 40 *
  d : int* -> #g
device
  #g : int[4] = 10 | 20 | 30 | 40
@ 9 | cudaFree releases the GPU memory; d now dangles
stack main
  h : int[4] = 10 | 20 | 30 | 40
  d : int* -> !#g *
device
  #g (freed) : int[4] = ? | ? | ? | ?
:::

The complete, runnable version:

```cuda
#include <cstdio>

__global__ void times10(int *d) { d[threadIdx.x] *= 10; }

int main() {
    const int n = 4;
    int h[n] = {1, 2, 3, 4};
    int *d;
    cudaMalloc(&d, n * sizeof(int));
    cudaMemcpy(d, h, n * sizeof(int), cudaMemcpyHostToDevice);
    times10<<<1, n>>>(d);
    cudaMemcpy(h, d, n * sizeof(int), cudaMemcpyDeviceToHost);   // also waits for the kernel
    cudaFree(d);
    for (int i = 0; i < n; i++) printf("%d ", h[i]);
    printf("\n");
}
```

Rules that prevent most memory bugs:

- **A device pointer is only meaningful on the device, and a host pointer only on the host.** Both are plain `int*`, so the compiler can't tell them apart. Naming conventions help: `d_x` and `h_x`.
- **`cudaMemcpy` is synchronous with respect to the host**: it returns when the copy is complete, and it starts only after previously launched work in the default stream has finished. That's why no `cudaDeviceSynchronize()` is needed before copying results back.
- **Every `cudaMalloc` needs one `cudaFree`.** Leaks accumulate across iterations and exhaust GPU memory.
- **Sizes are in bytes.** `cudaMalloc(&d, n)` for `n` ints is a classic bug (4× too small).

:::quiz single
Why doesn't the program above need `cudaDeviceSynchronize()` between the kernel and the device-to-host copy?
- [ ] Kernels are synchronous
- [x] The copy is issued to the same (default) stream, so it begins only after the kernel completes, and the host call blocks until the copy is done
- [ ] cudaMemcpy cancels running kernels
- [ ] The kernel is too small to matter
> Operations in one stream execute in order. Module 19 uses several streams to overlap work.
:::

:::quiz multi
Which statements are true?
- [x] Dereferencing a `cudaMalloc` pointer in host code is a bug
- [x] `cudaMalloc(&d, n * sizeof(float))` takes a size in bytes
- [ ] A device pointer can be used directly by `printf("%f", *d)` on the host
- [x] Forgetting `cudaFree` in a loop leaks GPU memory
> Host code may pass device pointers around and hand them to kernels or CUDA API calls, but never dereference them.
:::

:::exercise A complete round trip
Write `void gpu_cube(float *h, int n)` that cubes every element of the **host** array `h` on the GPU: allocate device memory, copy `h` to it, launch `cube_k` (given) with 256-thread blocks, copy the results back into `h`, and free the device memory.
```cuda starter
__global__ void cube_k(float *d, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = d[i] * d[i] * d[i];
}

void gpu_cube(float *h, int n) {
    float *d;
    cudaMalloc(&d, n);
    cudaMemcpy(d, h, n, cudaMemcpyHostToDevice);
    cube_k<<<(n + 255) / 256, 256>>>(d, n);
    cudaFree(d);
}
```
```cuda solution
__global__ void cube_k(float *d, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = d[i] * d[i] * d[i];
}

void gpu_cube(float *h, int n) {
    size_t bytes = n * sizeof(float);
    float *d;
    cudaMalloc(&d, bytes);
    cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice);
    cube_k<<<(n + 255) / 256, 256>>>(d, n);
    cudaMemcpy(h, d, bytes, cudaMemcpyDeviceToHost);
    cudaFree(d);
}
```
```cuda tests
int main() {
    const int n = 1000;
    float *h = (float *)malloc(n * sizeof(float));
    for (int i = 0; i < n; i++) h[i] = 0.01f * i;
    gpu_cube(h, n);
    CHECK_DBL(h[0], 0.0, 1e-6);
    CHECK_DBL(h[100], 1.0, 1e-5);
    CHECK_DBL(h[n - 1], 9.99 * 9.99 * 9.99, 1e-2);
    CHECK_CUDA(cudaGetLastError());
    free(h);
    return CM_DONE();
}
```
- **L1–L4** The kernel works only on device memory.
- **L7** Compute the size **in bytes** once and use it everywhere. The starter passed `n` (elements) as the byte count, so it allocated and copied only a quarter of the array.
- **L8–L10** Allocate, copy in, launch.
- **L11** Copy the results back. The starter never did, so the host array was unchanged. The copy waits for the kernel, as discussed.
- **L12** Release the device memory.
:::

## 3.2 What transfers cost

The link between CPU and GPU is far slower than either memory:

| Path | Typical bandwidth |
|---|---|
| GPU ↔ its own HBM memory | 1.5–3.3 TB/s |
| CPU ↔ DDR5 memory | 0.1–0.5 TB/s |
| CPU ↔ GPU over PCIe 4.0 ×16 | ~25 GB/s (≈ 32 theoretical) |
| CPU ↔ GPU over PCIe 5.0 ×16 | ~50 GB/s |
| GPU ↔ GPU / Grace CPU over NVLink | 0.3–0.9 TB/s |

Each copy also has a fixed **latency** of roughly 5–10 µs, so many small copies are far worse than one large one. A useful model: **time = latency + bytes / bandwidth**.

Consider SAXPY on 10⁸ floats. The kernel moves 1.2 GB through the GPU's memory in about 0.6 ms on an A100. Copying x and y over PCIe and y back moves the same 1.2 GB in about 48 ms. The transfer is **80× slower than the work**. Hence the first rule of GPU performance:

> **Keep data on the GPU.** Copy inputs once, run as many kernels as possible on them, and copy back only what you need, when you need it.

```cuda gpu
#include <cstdio>
#include <cstdlib>

int main() {
    const size_t bytes = 256 << 20;                       // 256 MiB
    float *h = (float *)malloc(bytes), *d;
    cudaMalloc(&d, bytes);
    for (size_t i = 0; i < bytes / 4; i++) h[i] = 1.0f;
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice);      // warm-up
    float ms;
    cudaEventRecord(a);
    cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice);
    cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b);
    printf("host -> device (pageable): %.1f GB/s\n", bytes / ms / 1e6);
    cudaEventRecord(a);
    cudaMemcpy(h, d, bytes, cudaMemcpyDeviceToHost);
    cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b);
    printf("device -> host (pageable): %.1f GB/s\n", bytes / ms / 1e6);
    cudaEventRecord(a);
    cudaMemcpy(d + bytes / 8, d, bytes / 2, cudaMemcpyDeviceToDevice);
    cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b);
    printf("device -> device:          %.1f GB/s (each byte read and written)\n", 2.0 * (bytes / 2) / ms / 1e6);
    free(h); cudaFree(d);
}
```

:::quiz single
A kernel takes 2 ms on data that takes 20 ms to copy in and out. What's the most effective optimisation?
- [ ] Make the kernel 2× faster
- [x] Avoid the transfers: keep the data on the GPU across many kernels, or generate it there
- [ ] Use more threads per block
- [ ] Use double precision
> Even an infinitely fast kernel would only save 2 of the 22 ms.
:::

:::quiz multi
Which practices reduce transfer overhead?
- [x] Batching many small copies into one large copy
- [x] Keeping intermediate results on the device between kernels
- [x] Copying back only the part of the result that is needed
- [ ] Calling cudaMemcpy once per element
> Every copy pays a latency of several microseconds.
:::

:::exercise Is the GPU worth it?
Model a computation that must copy `in_bytes` to the GPU, run a kernel that takes `kernel_ms`, and copy `out_bytes` back. Write `double offload_ms(double in_bytes, double out_bytes, double kernel_ms, double gbps, double latency_us)` returning the total time, with each copy costing `latency + bytes / bandwidth` (bandwidth in GB/s, 1 GB = 10⁹ bytes). Then write `bool worth_offloading(...)` with the same parameters plus `cpu_ms`, returning true when the GPU total is strictly less than `cpu_ms`.
```cuda starter
double offload_ms(double in_bytes, double out_bytes, double kernel_ms, double gbps, double latency_us) {
    return kernel_ms + (in_bytes + out_bytes) / gbps;
}

bool worth_offloading(double in_bytes, double out_bytes, double kernel_ms, double gbps, double latency_us, double cpu_ms) {
    return kernel_ms < cpu_ms;
}
```
```cuda solution
double offload_ms(double in_bytes, double out_bytes, double kernel_ms, double gbps, double latency_us) {
    double bytes_per_ms = gbps * 1e9 / 1e3;
    double copy_ms = 2 * latency_us / 1e3 + (in_bytes + out_bytes) / bytes_per_ms;
    return copy_ms + kernel_ms;
}

bool worth_offloading(double in_bytes, double out_bytes, double kernel_ms, double gbps, double latency_us, double cpu_ms) {
    return offload_ms(in_bytes, out_bytes, kernel_ms, gbps, latency_us) < cpu_ms;
}
```
```cuda tests
int main() {
    CHECK_DBL(offload_ms(25e6, 25e6, 1.0, 25.0, 10.0), 1.0 + 2.0 + 0.02, 1e-9);
    CHECK_DBL(offload_ms(0, 0, 0.5, 25.0, 10.0), 0.52, 1e-9);
    CHECK(!worth_offloading(400e6, 400e6, 1.0, 25.0, 10.0, 20.0));    // 32 ms of copies
    CHECK(worth_offloading(4e6, 4e6, 1.0, 25.0, 10.0, 20.0));
    CHECK(!worth_offloading(4e3, 4e3, 0.001, 25.0, 10.0, 0.01));      // tiny problem: latency dominates
    return CM_DONE();
}
```
- **L2** Convert GB/s into bytes per millisecond: 25 GB/s is 2.5 × 10⁷ bytes/ms.
- **L3** Two copies, each with a fixed latency, plus the bytes divided by the bandwidth. The starter ignored latency and mixed units, dividing bytes directly by GB/s.
- **L4** Add the kernel time.
- **L7–L9** The decision compares the **total** GPU time with the CPU time. Comparing kernel time alone, as the starter did, is the classic mistake that makes GPU speed-ups look better than they are: always include data movement unless the data already lives on the GPU.
:::

## 3.3 Pinned host memory

Ordinary `malloc` memory is **pageable**: the operating system may move it or swap it out. The GPU's copy engines use DMA, which needs physical addresses that won't change, so a copy from pageable memory first goes through a hidden pinned staging buffer. That's an extra CPU copy.

**Pinned (page-locked) memory**, allocated with `cudaMallocHost` or `cudaHostAlloc`, can be read directly by the copy engine. It copies faster, typically close to the full bus speed, and it is **required** for asynchronous copies that overlap with kernels (Module 19).

```cuda gpu
#include <cstdio>
#include <cstdlib>

float copy_gbps(float *h, float *d, size_t bytes) {
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice);        // warm-up
    cudaEventRecord(a);
    for (int r = 0; r < 5; r++) cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice);
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b);
    return 5.0f * bytes / ms / 1e6f;
}

int main() {
    const size_t bytes = 128 << 20;
    float *d, *pageable = (float *)malloc(bytes), *pinned;
    cudaMalloc(&d, bytes);
    cudaMallocHost(&pinned, bytes);                          // page-locked host memory
    for (size_t i = 0; i < bytes / 4; i++) pageable[i] = pinned[i] = 1.0f;
    printf("pageable: %.1f GB/s\n", copy_gbps(pageable, d, bytes));
    printf("pinned:   %.1f GB/s\n", copy_gbps(pinned, d, bytes));
    cudaFreeHost(pinned); free(pageable); cudaFree(d);
}
```

Pinned memory is a limited system resource: pinning tens of gigabytes reduces the memory the OS can page and can slow the whole machine. Pin the buffers you actually transfer, not everything.

:::quiz single
Why are copies from pinned memory faster?
- [ ] Pinned memory is on the GPU
- [x] The GPU's DMA engine can read it directly, avoiding an extra copy through a driver staging buffer
- [ ] It's cached in L2
- [ ] It's compressed
> Pageable copies are staged through a pinned buffer by the driver, which costs an extra memcpy on the CPU.
:::

:::quiz multi
Which statements about pinned memory are true?
- [x] It's allocated with `cudaMallocHost` or `cudaHostAlloc` and freed with `cudaFreeHost`
- [x] Asynchronous copies that overlap with computation need it
- [ ] It should be used for every host allocation
- [x] Over-allocating it can hurt overall system performance
> Pinned pages can't be swapped, so the OS has less flexibility.
:::

## 3.4 Unified memory

**Unified (managed) memory**, from `cudaMallocManaged`, gives one pointer valid on both CPU and GPU. On modern GPUs (Pascal and later, on Linux), pages migrate **on demand**: when the GPU touches a page that currently lives in CPU memory, a page fault moves it to the GPU, and vice versa.

It is convenient and great for prototyping, complex data structures with pointers, and data larger than GPU memory. But page faults are expensive when they happen one at a time. **Prefetching** moves data in bulk ahead of use:

```cuda gpu
#include <cstdio>

__global__ void inc(float *a, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        a[i] += 1.0f;
}

float run(float *a, size_t n, bool prefetch) {
    for (size_t i = 0; i < n; i++) a[i] = 0.0f;              // pages now live on the CPU
    int dev; cudaGetDevice(&dev);
    cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
    cudaEventRecord(s);
    if (prefetch) cudaMemPrefetchAsync(a, n * sizeof(float), dev);   // bulk migration to the GPU
    inc<<<1024, 256>>>(a, n);
    cudaEventRecord(e); cudaEventSynchronize(e);
    float ms; cudaEventElapsedTime(&ms, s, e);
    return ms;
}

int main() {
    const size_t n = 64 << 20;                                 // 256 MiB
    float *a;
    cudaMallocManaged(&a, n * sizeof(float));
    printf("on-demand page faults: %.2f ms\n", run(a, n, false));
    printf("with prefetch:         %.2f ms\n", run(a, n, true));
    cudaFree(a);
}
```

When to use which:

| Allocation | Use it for |
|---|---|
| `cudaMalloc` + explicit copies | performance-critical code with clear data movement: you control everything |
| `cudaMallocManaged` (+ prefetch) | prototypes, pointer-rich data structures, oversubscribing GPU memory, CPU/GPU sharing |
| `cudaMallocHost` | host staging buffers for fast and asynchronous transfers |

Module 20 goes deeper: access-counter migration, `cudaMemAdvise`, and coherent systems such as Grace Hopper, where the CPU and GPU share memory at full speed.

:::quiz single
What does `cudaMemPrefetchAsync(ptr, bytes, device)` do for managed memory?
- [ ] Allocates more memory
- [x] Migrates the pages to the given processor ahead of use, avoiding many individual page faults
- [ ] Pins the memory
- [ ] Copies the data to the CPU
> Bulk migration uses the full bandwidth of the link; fault-driven migration moves a page at a time.
:::

:::quiz multi
Which statements about unified memory are true?
- [x] One pointer is valid on both the CPU and the GPU
- [x] Pages migrate on demand when the other processor touches them
- [ ] It removes the cost of moving data between CPU and GPU
- [x] The CPU must not access managed data while a kernel using it may be running, unless the system supports concurrent access
> Migration still moves bytes across the bus; it only hides *when* and *how*.
:::

:::exercise Keep it on the device
`normalize_on_gpu(float *h, int n)` scales the host vector `h` to unit length: one kernel (`sumsq_k`, given) computes Σx² into a device scalar, the host reads that scalar and computes the scale factor, and a second kernel (`scale_k`, given) scales the vector. Write the function so that the **vector crosses the bus only twice** (in and out). Only the 4-byte scalar should be copied in between, and it must be zeroed before `sumsq_k` runs.
```cuda starter
__global__ void sumsq_k(const float *x, int n, float *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(out, x[i] * x[i]);
}
__global__ void scale_k(float *x, int n, float s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}

void normalize_on_gpu(float *h, int n) {
    float *d, *d_sum, sum;
    cudaMalloc(&d, n * sizeof(float));
    cudaMalloc(&d_sum, sizeof(float));
    cudaMemcpy(d, h, n * sizeof(float), cudaMemcpyHostToDevice);
    sumsq_k<<<(n + 255) / 256, 256>>>(d, n, d_sum);
    cudaMemcpy(&sum, d_sum, sizeof(float), cudaMemcpyDeviceToHost);
    scale_k<<<(n + 255) / 256, 256>>>(d, n, 1.0f / sqrtf(sum));
    cudaMemcpy(h, d, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d); cudaFree(d_sum);
}
```
```cuda solution
__global__ void sumsq_k(const float *x, int n, float *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(out, x[i] * x[i]);
}
__global__ void scale_k(float *x, int n, float s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}

void normalize_on_gpu(float *h, int n) {
    float *d, *d_sum, sum;
    cudaMalloc(&d, n * sizeof(float));
    cudaMalloc(&d_sum, sizeof(float));
    cudaMemcpy(d, h, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_sum, 0, sizeof(float));
    sumsq_k<<<(n + 255) / 256, 256>>>(d, n, d_sum);
    cudaMemcpy(&sum, d_sum, sizeof(float), cudaMemcpyDeviceToHost);
    scale_k<<<(n + 255) / 256, 256>>>(d, n, 1.0f / sqrtf(sum));
    cudaMemcpy(h, d, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d); cudaFree(d_sum);
}
```
```cuda tests
int main() {
    const int n = 1000;
    float *h = (float *)malloc(n * sizeof(float));
    for (int i = 0; i < n; i++) h[i] = 3.0f;                  // length 3*sqrt(1000)
    float *junk;                                               // leave garbage in a freed block so that a new
    cudaMalloc(&junk, sizeof(float));                          // cudaMalloc may hand back non-zero memory
    float big = 12345.0f;
    cudaMemcpy(junk, &big, sizeof(float), cudaMemcpyHostToDevice);
    cudaFree(junk);
    normalize_on_gpu(h, n);
    double len = 0;
    for (int i = 0; i < n; i++) len += (double)h[i] * h[i];
    CHECK_DBL(len, 1.0, 1e-4);
    CHECK_DBL(h[0], 1.0 / sqrt(1000.0), 1e-5);
    free(h);
    return CM_DONE();
}
```
- **L1–L8** The two kernels, given.
- **L11–L14** Allocate the vector and a single-float accumulator, and copy the vector in once.
- **L15** `cudaMalloc` does **not** zero memory, so the accumulator must be cleared before atomically adding to it. The starter left whatever bytes happened to be there. The tests deliberately leave a non-zero value in recently freed memory, and the starter summed into it.
- **L16–L18** Reduce on the GPU, copy back only 4 bytes, and scale on the GPU. Between the two kernels, the vector never leaves device memory.
- **L19–L20** One copy back, then free both allocations.
:::

:::exercise Pointer-rich data in managed memory
Unified memory makes structures that contain pointers easy to share with the GPU: the pointers are valid on both sides. A jagged collection of rows is stored as an array of `struct Row { int len; const float *vals; }`, where every `vals` points into one managed buffer. Write `__global__ void row_max(const Row *rows, int nrows, float *out)` with one thread per row, storing the maximum of each row in `out` (rows are never empty).
```cuda starter
struct Row { int len; const float *vals; };

__global__ void row_max(const Row *rows, int nrows, float *out) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < nrows) {
        float m = 0.0f;
        for (int k = 0; k < nrows; k++) m = fmaxf(m, rows[r].vals[k]);
        out[r] = m;
    }
}
```
```cuda solution
struct Row { int len; const float *vals; };

__global__ void row_max(const Row *rows, int nrows, float *out) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < nrows) {
        Row row = rows[r];
        float m = row.vals[0];
        for (int k = 1; k < row.len; k++) m = fmaxf(m, row.vals[k]);
        out[r] = m;
    }
}
```
```cuda tests
int main() {
    const int nrows = 6, lens[nrows] = {1, 4, 7, 2, 9, 3};
    int total = 0;
    for (int r = 0; r < nrows; r++) total += lens[r];
    float *pool, *out;
    Row *rows;
    cudaMallocManaged(&pool, total * sizeof(float));
    cudaMallocManaged(&rows, nrows * sizeof(Row));
    cudaMallocManaged(&out, nrows * sizeof(float));
    int off = 0;
    for (int r = 0; r < nrows; r++) {
        for (int k = 0; k < lens[r]; k++) pool[off + k] = -100.0f + 10 * r - k;   // all negative, max at k = 0
        rows[r] = Row{lens[r], pool + off};
        off += lens[r];
    }
    pool[1 + 2] = 55.0f;                                                       // row 1's max is in the middle
    row_max<<<1, 32>>>(rows, nrows, out);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_DBL(out[0], -100.0, 0);
    CHECK_DBL(out[1], 55.0, 0);
    CHECK_DBL(out[4], -60.0, 0);
    CHECK_DBL(out[5], -50.0, 0);
    cudaFree(pool); cudaFree(rows); cudaFree(out);
    return CM_DONE();
}
```
- **L1** The row descriptor: a length and a pointer into the shared pool. With managed memory the same pointer works in host code and in kernels; with `cudaMalloc` you would have to build the pointers from device addresses yourself.
- **L4–L5** One thread per row.
- **L6** Copy the small descriptor into registers once.
- **L7–L8** Start from the first element, not from 0: the starter's `m = 0` gives the wrong answer for all-negative rows. Loop to the row's **own** length; the starter looped `nrows` times, reading past the end of short rows and stopping early in long ones.
:::

## 3.5 More memory tools: 2-D allocations, symbols and device-to-device copies

**Pitched 2-D memory.** For 2-D arrays, `cudaMallocPitch` pads each row to a multiple of an alignment the hardware likes (often 512 bytes) and returns the padded row length, the **pitch**, in bytes. Row `r` then starts at `(char*)base + r * pitch`. `cudaMemcpy2D` copies between pitched and packed layouts.

```cuda
#include <cstdio>

__global__ void fill_rows(float *img, size_t pitch, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < w && y < h) {
        float *row = (float *)((char *)img + y * pitch);      // pitch is in BYTES
        row[x] = 100.0f * y + x;
    }
}

int main() {
    const int w = 5, h = 3;
    float *d;
    size_t pitch;
    cudaMallocPitch(&d, &pitch, w * sizeof(float), h);
    printf("row width %zu bytes, pitch %zu bytes\n", w * sizeof(float), pitch);
    fill_rows<<<dim3(1, 1), dim3(16, 16)>>>(d, pitch, w, h);
    float host[h][w];
    cudaMemcpy2D(host, w * sizeof(float), d, pitch, w * sizeof(float), h, cudaMemcpyDeviceToHost);
    for (int y = 0; y < h; y++) { for (int x = 0; x < w; x++) printf("%6.0f", host[y][x]); printf("\n"); }
    cudaFree(d);
}
```

**Global variables on the device.** A variable declared `__device__` lives in GPU global memory for the program's lifetime. `__constant__` places it in a small (64 KiB), cached, read-only constant memory that is ideal for parameters every thread reads (Module 10). The host writes them with `cudaMemcpyToSymbol` and reads them with `cudaMemcpyFromSymbol`:

```cuda
#include <cstdio>

__constant__ float c_coeffs[4];          // polynomial coefficients, read by every thread
__device__ int d_calls;                  // a counter in global memory

__global__ void poly(const float *x, float *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        y[i] = ((c_coeffs[3] * v + c_coeffs[2]) * v + c_coeffs[1]) * v + c_coeffs[0];   // Horner's rule
        atomicAdd(&d_calls, 1);
    }
}

int main() {
    const int n = 8;
    float h_c[4] = {1, -2, 0, 0.5f}, *x, *y;
    int zero = 0, calls;
    cudaMemcpyToSymbol(c_coeffs, h_c, sizeof h_c);
    cudaMemcpyToSymbol(d_calls, &zero, sizeof zero);
    cudaMallocManaged(&x, n * sizeof(float));
    cudaMallocManaged(&y, n * sizeof(float));
    for (int i = 0; i < n; i++) x[i] = i;
    poly<<<1, 32>>>(x, y, n);
    cudaMemcpyFromSymbol(&calls, d_calls, sizeof calls);
    for (int i = 0; i < n; i++) printf("p(%d) = %g\n", i, y[i]);
    printf("%d evaluations\n", calls);
    cudaFree(x); cudaFree(y);
}
```

:::quiz single
In a pitched allocation, how do you find the start of row `r`?
- [ ] `base + r * width`
- [x] `(char*)base + r * pitch`, because the pitch is in bytes and may exceed the row width
- [ ] `base[r]`
- [ ] `base + r * pitch` without a cast
> Adding `r * pitch` to a `float*` would advance by `4 × r × pitch` bytes.
:::

:::quiz multi
Which statements about `__device__` and `__constant__` variables are true?
- [x] They are written from the host with `cudaMemcpyToSymbol`
- [x] `__constant__` memory is read-only from kernels and limited to 64 KiB
- [ ] They are automatically copied back to the host after each kernel
- [x] A `__device__` variable persists across kernel launches
> They live for the whole program, like global variables in C.
:::

:::exercise Pitched image brightness
Write `__global__ void brighten(float *img, size_t pitch, int w, int h, float delta)` that adds `delta` to every pixel of a **pitched** 2-D float image (x = column, y = row; remember that the pitch is in bytes).
```cuda starter
__global__ void brighten(float *img, size_t pitch, int w, int h, float delta) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < w && y < h) img[y * w + x] += delta;
}
```
```cuda solution
__global__ void brighten(float *img, size_t pitch, int w, int h, float delta) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < w && y < h) {
        float *row = (float *)((char *)img + y * pitch);
        row[x] += delta;
    }
}
```
```cuda tests
int main() {
    const int w = 37, h = 11;
    float *d;
    size_t pitch;
    CHECK_CUDA(cudaMallocPitch(&d, &pitch, w * sizeof(float), h));
    CHECK(pitch >= w * sizeof(float));
    float *host = (float *)malloc(w * h * sizeof(float));
    for (int i = 0; i < w * h; i++) host[i] = i;
    cudaMemcpy2D(d, pitch, host, w * sizeof(float), w * sizeof(float), h, cudaMemcpyHostToDevice);
    brighten<<<dim3((w + 15) / 16, (h + 15) / 16), dim3(16, 16)>>>(d, pitch, w, h, 0.5f);
    cudaMemcpy2D(host, w * sizeof(float), d, pitch, w * sizeof(float), h, cudaMemcpyDeviceToHost);
    int bad = 0;
    for (int i = 0; i < w * h; i++) bad += host[i] != i + 0.5f;
    CHECK_INT(bad, 0);
    free(host); cudaFree(d);
    return CM_DONE();
}
```
- **L2–L3** 2-D coordinates as usual.
- **L5** Row `y` starts `y * pitch` **bytes** after the base, so do the arithmetic on a `char*` and cast back. The starter indexed as if rows were packed (`y * w + x`). Whenever the pitch is larger than the row width, as it nearly always is, that lands in the padding of earlier rows.
- **L6** Within a row, elements are packed, so ordinary indexing works.
:::

## Module project: a GPU-resident heat-equation solver

**Goal.** Solve the 1-D heat equation ∂u/∂t = α ∂²u/∂x² on a rod with fixed-temperature ends, using the explicit finite-difference update uᵢ ← uᵢ + r(uᵢ₋₁ − 2uᵢ + uᵢ₊₁) with r = αΔt/Δx² ≤ ½ for stability. Write it twice. The **naive** version copies the whole field to and from the GPU at every time step, as code ported line by line from a CPU loop often does. The **resident** version uploads once, alternates between two device buffers (**double buffering** with a pointer swap), and downloads only occasional snapshots. Count the bytes each version moves across the bus, check that both give the same answer, and compare the final profile with the analytic steady state, a straight line between the two end temperatures.

:::answer Full solution with line-by-line explanation
```cuda
#include <cstdio>
#include <cmath>
#include <vector>

__global__ void heat_step(const float *u, float *un, int n, float r, float left, float right) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (i == 0) { un[i] = left; return; }
    if (i == n - 1) { un[i] = right; return; }
    un[i] = u[i] + r * (u[i - 1] - 2.0f * u[i] + u[i + 1]);
}

struct Stats { double bytes = 0; int copies = 0; };

void copy(void *dst, const void *src, size_t bytes, cudaMemcpyKind k, Stats &s) {
    cudaMemcpy(dst, src, bytes, k);
    s.bytes += bytes;
    s.copies++;
}

std::vector<float> naive(const std::vector<float> &u0, int steps, float r, Stats &s) {
    int n = (int)u0.size();
    size_t bytes = n * sizeof(float);
    std::vector<float> u = u0, un(n);
    float *d_u, *d_un;
    cudaMalloc(&d_u, bytes);
    cudaMalloc(&d_un, bytes);
    for (int t = 0; t < steps; t++) {
        copy(d_u, u.data(), bytes, cudaMemcpyHostToDevice, s);
        heat_step<<<(n + 255) / 256, 256>>>(d_u, d_un, n, r, u0[0], u0[n - 1]);
        copy(un.data(), d_un, bytes, cudaMemcpyDeviceToHost, s);
        u.swap(un);
    }
    cudaFree(d_u); cudaFree(d_un);
    return u;
}

std::vector<float> resident(const std::vector<float> &u0, int steps, float r, int snap_every, Stats &s) {
    int n = (int)u0.size();
    size_t bytes = n * sizeof(float);
    float *d_a, *d_b;
    cudaMalloc(&d_a, bytes);
    cudaMalloc(&d_b, bytes);
    copy(d_a, u0.data(), bytes, cudaMemcpyHostToDevice, s);
    std::vector<float> snap(n);
    for (int t = 1; t <= steps; t++) {
        heat_step<<<(n + 255) / 256, 256>>>(d_a, d_b, n, r, u0[0], u0[n - 1]);
        std::swap(d_a, d_b);
        if (t % snap_every == 0) {
            copy(snap.data(), d_a, bytes, cudaMemcpyDeviceToHost, s);
            printf("  step %5d: u at 1/4, 1/2, 3/4 of the rod = %7.3f %7.3f %7.3f\n",
                   t, snap[n / 4], snap[n / 2], snap[3 * n / 4]);
        }
    }
    std::vector<float> u(n);
    copy(u.data(), d_a, bytes, cudaMemcpyDeviceToHost, s);
    cudaFree(d_a); cudaFree(d_b);
    return u;
}

int main() {
    const int n = 512, steps = 20000;
    const float r = 0.45f, left = 100.0f, right = 20.0f;
    std::vector<float> u0(n, 20.0f);
    u0[0] = left; u0[n - 1] = right;

    Stats sn, sr;
    printf("resident solver (snapshots every 5000 steps):\n");
    std::vector<float> a = resident(u0, steps, r, 5000, sr);
    std::vector<float> b = naive(u0, steps, r, sn);

    double maxdiff = 0, steady_err = 0;
    for (int i = 0; i < n; i++) {
        maxdiff = fmax(maxdiff, fabs(a[i] - b[i]));
        double exact = left + (right - left) * i / (n - 1.0);
        steady_err = fmax(steady_err, fabs(a[i] - exact));
    }
    printf("naive:    %6d copies, %9.3f MB over the bus\n", sn.copies, sn.bytes / 1e6);
    printf("resident: %6d copies, %9.3f MB over the bus (%.0fx less)\n", sr.copies, sr.bytes / 1e6, sn.bytes / sr.bytes);
    printf("max |resident - naive| = %g\n", maxdiff);
    printf("max distance from the linear steady state after %d steps: %.2f degrees\n", steps, steady_err);
    cudaError_t e = cudaGetLastError();
    printf("%s\n", e == cudaSuccess ? "no CUDA errors" : cudaGetErrorString(e));
    return maxdiff == 0 ? 0 : 1;
}
```
- **L1–L3** Standard headers: `std::vector` holds host data.
- **L5–L11** One explicit time step. Each thread updates one point from its neighbours in the **old** array `u` and writes the **new** array `un`. Reading and writing the same array would let a thread see a neighbour's already-updated value, so the result would depend on thread timing. The end points hold the boundary temperatures.
- **L13–L19** A tiny wrapper that counts every copy and every byte, so the two strategies can be compared exactly. (Timing them would mostly measure the bus of whatever machine runs this.)
- **L21–L36** The naive port: every step copies the field in, runs one kernel and copies the result out. That's two full transfers per step for a few nanoseconds of arithmetic per point.
- **L38–L59** The resident version uploads once into `d_a` and computes `d_a → d_b`. `std::swap(d_a, d_b)` then exchanges the **pointers**, so no data moves: the new field becomes the input of the next step. Consecutive launches in the default stream run in order, so no synchronisation is needed between steps. Snapshots copy the field back only every `snap_every` steps, and one final copy brings the result home.
- **L61–L65** A 512-point rod at 20°, with its ends held at 100° and 20°. r = 0.45 satisfies the stability limit r ≤ ½.
- **L67–L70** Run both versions.
- **L72–L77** Compare the two (they execute identical kernels on identical data, so they must agree exactly), and compare with the steady state, which for the heat equation with fixed ends is a straight line.
- **L78–L85** Report the traffic, the agreement, the physics check and any CUDA error.

Output:

```text
resident solver (snapshots every 5000 steps):
  step  5000: u at 1/4, 1/2, 3/4 of the rod =  24.510  20.011  20.000
  step 10000: u at 1/4, 1/2, 3/4 of the rod =  34.181  20.557  20.004
  step 15000: u at 1/4, 1/2, 3/4 of the rod =  41.649  22.206  20.076
  step 20000: u at 1/4, 1/2, 3/4 of the rod =  47.204  24.510  20.336
naive:     40000 copies,    81.920 MB over the bus
resident:      6 copies,     0.012 MB over the bus (6667x less)
max |resident - naive| = 0
max distance from the linear steady state after 20000 steps: 37.81 degrees
no CUDA errors
```

With 20 000 steps on 512 points, the naive version moves about 82 MB across the bus for roughly the same arithmetic. On a real GPU that typically makes it 50–200× slower, depending on the machine. The rod has not yet reached the steady state after 20 000 steps (diffusion across 512 points takes about n²/r ≈ 600 000 steps), which is exactly why real solvers run many steps between snapshots, and why the data must stay on the GPU.
:::
