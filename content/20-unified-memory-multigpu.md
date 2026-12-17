---
title: Unified Memory in Depth and Multi-GPU Programming
part: Part IV · Performance Engineering and Concurrency
focus: ★★ Important
time: 9 h
summary: What really happens behind `cudaMallocManaged`, and how to use more than one GPU. Pages, page faults and on-demand migration; prefetching with `cudaMemPrefetchAsync`; memory advice (read-mostly, preferred location, accessed-by); oversubscription; heterogeneous memory management and system-allocated memory on newer platforms; when managed memory is the right choice. Then multiple GPUs: device selection, partitioning work, peer-to-peer access and copies over PCIe or NVLink, halo exchange for domain decomposition, and an overview of NCCL and CUDA-aware MPI for multi-node codes. Project: measuring on-demand migration, prefetching and read-mostly duplication on the T4.
---

Module 3 introduced unified (managed) memory as a convenience: one pointer valid on both CPU and GPU. This module looks underneath, because the convenience has a price that depends on how you use it, and then scales out to several GPUs, where explicit control over data placement becomes unavoidable.

## 20.1 How managed memory works

`cudaMallocManaged` reserves a range of virtual addresses valid on the CPU and every GPU. Physical pages live in one place at a time (by default). On Pascal and later GPUs on Linux:

1. A page is physically allocated on **first touch**, wherever that happens.
2. When the GPU touches a page that lives in CPU memory, the GPU raises a **page fault**; the driver migrates the page (in chunks of 4 KiB up to 2 MiB, depending on access pattern heuristics) over PCIe, updates the page tables, and the faulting warps resume.
3. When the CPU then touches it, the reverse happens.

Faults are expensive: tens of microseconds each, serviced in batches. A kernel that first-touches 64 MiB of CPU-resident managed memory spends most of its time migrating (20 ms in the project, against 0.68 ms for the same kernel once the data is resident). Managed memory also enables **oversubscription**: allocations larger than GPU memory, with pages evicted to host as needed. This works but can thrash badly if the access pattern sweeps through more data than fits.

On systems with **heterogeneous memory management** (HMM, recent Linux kernels with the open GPU driver) or hardware coherence (Grace Hopper), even ordinary `malloc` memory is GPU-accessible: the device attribute `cudaDevAttrPageableMemoryAccess` reports it. The T4 used by this course reports 1, so on it a kernel could dereference a `std::vector`'s data pointer directly. Portable code shouldn't rely on that.

:::quiz single
A kernel's first launch on managed data takes 20 ms and its second 0.7 ms. What's the likely reason?
- [ ] The first launch compiles the kernel
- [x] The first launch page-faults and migrates the data from CPU memory; the second finds it already resident on the GPU
- [ ] The second launch skips work
- [ ] Managed memory is cached in L2 forever
> On-demand migration is paid on first GPU touch.
:::

:::quiz multi
Which statements about managed memory on a Pascal-or-later GPU under Linux are true?
- [x] Pages migrate on demand when the other processor touches them
- [x] Allocations can exceed the GPU's physical memory
- [x] The CPU and GPU can access the same allocation concurrently, though not efficiently if they fight over the same pages
- [ ] Every access goes over PCIe
> Once migrated, accesses are local and full speed.
:::

## 20.2 Prefetching and advice

Faulting is reactive. You usually know in advance where the data will be needed, so tell the driver:

- `cudaMemPrefetchAsync(ptr, bytes, device, stream)` migrates the range to a GPU (or to the CPU with `cudaCpuDeviceId`) in bulk, at near copy-engine speed, ordered in a stream like any other async operation. It's the managed-memory equivalent of `cudaMemcpyAsync`.
- `cudaMemAdvise(ptr, bytes, advice, device)` sets policy:
  - `cudaMemAdviseSetReadMostly`: pages may be **duplicated** on every processor that reads them; a write anywhere invalidates the other copies. Ideal for lookup tables and parameters read by everyone.
  - `cudaMemAdviseSetPreferredLocation`: keep pages on this device; other processors map them remotely rather than migrating them when possible.
  - `cudaMemAdviseSetAccessedBy`: keep the pages **mapped** for that device so its accesses don't fault (they may go over the bus instead).

When to use managed memory: prototypes, complex pointer-based data structures (no deep copies needed), data too big for the GPU, and codes being ported incrementally. For production hot paths, either prefetch carefully or use explicit device memory, whose behaviour is fully predictable.

:::quiz single
What does `cudaMemPrefetchAsync(p, bytes, 0, s)` do?
- [ ] Allocates `bytes` on device 0
- [x] Migrates the managed range to device 0 in bulk, ordered in stream s, so later kernels don't fault on it
- [ ] Copies the data and keeps both copies coherent
- [ ] Pins the range in host memory
> It's a bulk, asynchronous migration.
:::

:::quiz multi
A 4 MB table of coefficients is read by every kernel and by the CPU but never written after initialisation. Which choices make sense?
- [x] `cudaMemAdviseSetReadMostly`, so each processor gets its own read-only copy
- [x] Prefetch it to the GPU once after initialisation
- [ ] `cudaMemAdviseSetPreferredLocation` to the CPU, so the GPU reads it over PCIe every time
- [x] Putting it in plain device memory with one explicit copy
> Read-mostly duplication suits data that's rarely written.
:::

:::exercise How many pages does a range touch?
Migration works in pages, so the cost of touching a range depends on how many pages it spans, not just its length. Write `size_t pages_touched(size_t offset, size_t len, size_t page)` returning the number of `page`-byte pages that bytes `[offset, offset + len)` overlap (0 if `len` is 0).
```cuda starter
size_t pages_touched(size_t offset, size_t len, size_t page) {
    return (len + page - 1) / page;
}
```
```cuda solution
size_t pages_touched(size_t offset, size_t len, size_t page) {
    if (len == 0) return 0;
    size_t first = offset / page, last = (offset + len - 1) / page;
    return last - first + 1;
}
```
```cuda tests
int main() {
    CHECK_INT((int)pages_touched(0, 4096, 4096), 1);
    CHECK_INT((int)pages_touched(4000, 200, 4096), 2);          // straddles a boundary
    CHECK_INT((int)pages_touched(4096, 1, 4096), 1);
    CHECK_INT((int)pages_touched(100, 0, 4096), 0);
    CHECK_INT((int)pages_touched(1 << 20, 64 << 20, 2 << 20), 33);  // misaligned by 1 MiB on 2 MiB pages
    return CM_DONE();
}
```
- **L2** An empty range touches nothing (and would underflow `offset + len − 1` at offset 0).
- **L3** Index of the page holding the first byte and of the page holding the last byte.
- **L4** Count from first to last inclusive. The starter divided the length by the page size, ignoring alignment: 200 bytes starting at byte 4000 straddle two 4 KiB pages, and a 64 MiB range starting halfway into a 2 MiB page touches 33 pages, not 32.
:::

## 20.3 Several GPUs

The host selects which GPU subsequent calls refer to with `cudaSetDevice(d)`; allocations, launches and streams belong to the device that was current when they were created. The simplest multi-GPU pattern is **one host thread (or one loop iteration) per GPU**, each working on its own slice of the data:

```cpp
int ngpu;
cudaGetDeviceCount(&ngpu);
for (int g = 0; g < ngpu; g++) {
    cudaSetDevice(g);
    cudaMalloc(&d_part[g], bytes_of_part(g));
    cudaMemcpyAsync(d_part[g], h + begin(g), bytes_of_part(g), cudaMemcpyHostToDevice, stream[g]);
    kernel<<<grid(g), block, 0, stream[g]>>>(d_part[g], ...);
}
for (int g = 0; g < ngpu; g++) { cudaSetDevice(g); cudaStreamSynchronize(stream[g]); }
```

Since launches are asynchronous, a single host thread can keep all GPUs busy as long as it never blocks on one of them inside the loop.

**Peer-to-peer.** GPUs on the same PCIe switch or connected by **NVLink** can access each other's memory directly: check `cudaDeviceCanAccessPeer`, then `cudaDeviceEnablePeerAccess(peer, 0)`. A kernel on GPU 0 can then dereference a pointer into GPU 1's memory, and `cudaMemcpyPeer(dst, dstDev, src, srcDev, bytes)` copies without going through host memory. NVLink offers hundreds of GB/s between GPUs, PCIe tens.

**Domain decomposition.** Grid codes (Module 16) split the domain into slabs, one per GPU. Each slab keeps a layer of **halo** (ghost) cells copied from its neighbours: after each step, the boundary rows are exchanged, then the next step can proceed. Good codes overlap the halo exchange with computing the interior, which doesn't need the halos.

**Beyond one node.** **NCCL** (NVIDIA Collective Communications Library) provides all-reduce, broadcast, all-gather and so on across GPUs and nodes, topology-aware; it's what deep-learning frameworks use for data-parallel training. **CUDA-aware MPI** lets `MPI_Send` take device pointers directly, with GPUDirect RDMA moving data from GPU memory to the network card without host copies. **NVSHMEM** offers one-sided puts and gets between GPUs from inside kernels.

:::quiz single
After `cudaSetDevice(1); cudaMalloc(&p, n);`, where does `p` live?
- [ ] On device 0
- [x] On device 1
- [ ] In managed memory
- [ ] On the host
> Allocations belong to the current device.
:::

:::quiz multi
What do halo cells in a multi-GPU stencil code hold?
- [x] Copies of the neighbouring partition's boundary rows from the previous step
- [x] Data that must be refreshed after every step
- [ ] The final answer
- [ ] Data that never changes
> Each partition can then compute its boundary rows without remote reads.
:::

:::exercise Balanced partitioning
Write `void partition(int n, int parts, int p, int *begin, int *end)` giving part p the half-open range `[begin, end)` of `n` items, so that the parts are contiguous, cover everything in order, and differ in size by **at most one** (the first `n % parts` parts get one extra item).
```cuda starter
void partition(int n, int parts, int p, int *begin, int *end) {
    int base = n / parts;
    *begin = p * base;
    *end = (p == parts - 1) ? n : *begin + base;
}
```
```cuda solution
void partition(int n, int parts, int p, int *begin, int *end) {
    int base = n / parts, extra = n % parts;
    *begin = p * base + (p < extra ? p : extra);
    *end = *begin + base + (p < extra ? 1 : 0);
}
```
```cuda tests
int main() {
    for (int n : {0, 5, 100, 1003, 4099}) {
        for (int parts : {1, 3, 4, 7}) {
            int expect = 0, lo = 1 << 30, hi = -1, ok = 1;
            for (int p = 0; p < parts; p++) {
                int b, e;
                partition(n, parts, p, &b, &e);
                ok &= (b == expect);
                expect = e;
                lo = e - b < lo ? e - b : lo;
                hi = e - b > hi ? e - b : hi;
            }
            ok &= (expect == n) && (hi - lo <= 1);
            CHECK_INT(ok, 1);
        }
    }
    int b, e;
    partition(10, 4, 1, &b, &e);
    CHECK_INT(b, 3);
    CHECK_INT(e, 6);
    return CM_DONE();
}
```
- **L2** Every part gets `base` items, and `extra` parts get one more.
- **L3** Part p starts after p full parts plus one extra item for each earlier part that got one, which is `min(p, extra)`.
- **L4** Its length is `base`, plus one if it's among the first `extra` parts. The starter dumped the whole remainder on the last part: for 4099 items on 7 GPUs that's 585 items for six parts and 589 for the last, so the last GPU finishes late and everyone waits for it. With many GPUs and small parts the imbalance can be large.
:::

:::exercise Halo exchange
The domain of `parts × rows` interior rows of `cols` floats is split into `parts` slabs, one per GPU, each stored as `rows + 2` rows: row 0 is the top halo, rows 1 … rows are interior, row `rows + 1` is the bottom halo. Write `void exchange_halos(float **slab, int parts, int rows, int cols)` that fills each slab's top halo with the **last interior row** of the slab above, and its bottom halo with the **first interior row** of the slab below (the outermost halos are left alone). Use `cudaMemcpy` with `cudaMemcpyDefault`; on a multi-GPU machine each would be a `cudaMemcpyPeer`.
```cuda starter
void exchange_halos(float **slab, int parts, int rows, int cols) {
    size_t row = cols * sizeof(float);
    for (int g = 0; g < parts; g++) {
        if (g > 0) cudaMemcpy(slab[g], slab[g - 1] + (size_t)(rows + 1) * cols, row, cudaMemcpyDefault);
        if (g < parts - 1) cudaMemcpy(slab[g] + (size_t)(rows + 1) * cols, slab[g + 1], row, cudaMemcpyDefault);
    }
}
```
```cuda solution
void exchange_halos(float **slab, int parts, int rows, int cols) {
    size_t row = cols * sizeof(float);
    for (int g = 0; g < parts; g++) {
        if (g > 0) cudaMemcpy(slab[g], slab[g - 1] + (size_t)rows * cols, row, cudaMemcpyDefault);
        if (g < parts - 1) cudaMemcpy(slab[g] + (size_t)(rows + 1) * cols, slab[g + 1] + cols, row, cudaMemcpyDefault);
    }
}
```
```cuda tests
int main() {
    const int parts = 3, rows = 4, cols = 5;
    float *slab[parts];
    for (int g = 0; g < parts; g++) {
        cudaMallocManaged(&slab[g], (rows + 2) * cols * sizeof(float));
        for (int r = 0; r < rows + 2; r++)
            for (int c = 0; c < cols; c++)
                slab[g][r * cols + c] = (r == 0 || r == rows + 1) ? -1.0f : (float)(100 * (g * rows + r - 1) + c);
    }
    exchange_halos(slab, parts, rows, cols);
    CHECK_CUDA(cudaDeviceSynchronize());
    // global interior row k holds 100*k + c; slab g's top halo must equal global row g*rows - 1
    CHECK_DBL(slab[1][0 * cols + 2], 100 * 3 + 2, 0);
    CHECK_DBL(slab[2][0 * cols + 4], 100 * 7 + 4, 0);
    // bottom halo of slab g must equal global row (g + 1) * rows
    CHECK_DBL(slab[0][(rows + 1) * cols + 0], 100 * 4, 0);
    CHECK_DBL(slab[1][(rows + 1) * cols + 3], 100 * 8 + 3, 0);
    CHECK_DBL(slab[0][0], -1, 0);                               // outermost halos untouched
    CHECK_DBL(slab[2][(rows + 1) * cols], -1, 0);
    return CM_DONE();
}
```
- **L2** Bytes in one row.
- **L4** Slab g's top halo (row 0) receives the **last interior row** of slab g − 1, which is row `rows`. The starter copied row `rows + 1`, the neighbour's own bottom **halo**, i.e. stale data from slab g itself rather than its neighbour.
- **L5** Slab g's bottom halo (row `rows + 1`) receives the **first interior row** of slab g + 1, row 1 at offset `cols`. The starter copied row 0, again a halo instead of interior data. Off-by-one-row errors like these give results that look plausible but converge to the wrong answer, so always test halo code against a single-domain run.
:::

## Module project: watching unified memory move

**Goal.** Measure, on the T4, what each way of using managed memory costs, with explicit copies as the baseline, using 16 M floats (64 MiB) and a simple update kernel:

1. explicit: `cudaMemcpy` in, kernel, `cudaMemcpy` out (from a pageable `std::vector`);
2. managed, initialised on the CPU, then the kernel's **first** GPU touch (on-demand faults);
3. the same kernel again, data already resident;
4. the CPU reading the result back (one float per 4 KiB page, so pages fault back);
5. managed with **prefetch** to the GPU before the kernel and back to the CPU after it;
6. **read-mostly** advice, then the CPU reading data that also has a GPU copy, twice.

It's a GPU program: open it in the playground and press Run.

:::answer Full solution with line-by-line explanation
```cuda gpu
#include <cstdio>
#include <chrono>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)

__global__ void update(float *a, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        a[i] = a[i] * 0.5f + 1.0f;
}

struct Clock {
    std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now();
    double ms() {
        auto now = std::chrono::steady_clock::now();
        double r = std::chrono::duration<double, std::milli>(now - t).count();
        t = now;
        return r;
    }
};

double host_sum(const float *a, size_t n) {
    double s = 0;
    for (size_t i = 0; i < n; i += 1024) s += a[i];
    return s;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int dev = 0, ndev = 0, cma = 0, pma = 0;
    CK(cudaGetDeviceCount(&ndev));
    CK(cudaDeviceGetAttribute(&cma, cudaDevAttrConcurrentManagedAccess, dev));
    CK(cudaDeviceGetAttribute(&pma, cudaDevAttrPageableMemoryAccess, dev));
    printf("%d GPU(s); concurrentManagedAccess %d, pageableMemoryAccess %d\n", ndev, cma, pma);

    const size_t n = 1 << 24, bytes = n * sizeof(float);
    const int G = 160, B = 256;
    float *warm;
    CK(cudaMalloc(&warm, 4));
    update<<<1, 1>>>(warm, 1);
    CK(cudaDeviceSynchronize());

    std::vector<float> h(n, 1.0f);
    float *d;
    CK(cudaMalloc(&d, bytes));
    Clock c;
    cudaMemcpy(d, h.data(), bytes, cudaMemcpyHostToDevice);
    update<<<G, B>>>(d, n);
    cudaMemcpy(h.data(), d, bytes, cudaMemcpyDeviceToHost);
    double t_explicit = c.ms();
    printf("explicit copies:            %7.2f ms   (sum %.0f)\n", t_explicit, host_sum(h.data(), n));

    float *m;
    CK(cudaMallocManaged(&m, bytes));
    for (size_t i = 0; i < n; i++) m[i] = 1.0f;
    c.ms();
    update<<<G, B>>>(m, n);
    CK(cudaDeviceSynchronize());
    double t_fault = c.ms();
    update<<<G, B>>>(m, n);
    CK(cudaDeviceSynchronize());
    double t_resident = c.ms();
    double s = host_sum(m, n);
    double t_back = c.ms();
    printf("managed, first GPU touch:   %7.2f ms   (page faults migrate on demand)\n", t_fault);
    printf("managed, already on GPU:    %7.2f ms\n", t_resident);
    printf("managed, CPU reads back:    %7.2f ms   (sum %.0f; strided read faults pages back)\n", t_back, s);

    for (size_t i = 0; i < n; i++) m[i] = 1.0f;
    c.ms();
    CK(cudaMemPrefetchAsync(m, bytes, dev, 0));
    update<<<G, B>>>(m, n);
    CK(cudaMemPrefetchAsync(m, bytes, cudaCpuDeviceId, 0));
    CK(cudaDeviceSynchronize());
    double t_pref = c.ms();
    printf("managed + prefetch both ways: %5.2f ms   (sum %.0f)\n", t_pref, host_sum(m, n));

    CK(cudaMemAdvise(m, bytes, cudaMemAdviseSetReadMostly, dev));
    CK(cudaMemPrefetchAsync(m, bytes, dev, 0));
    CK(cudaDeviceSynchronize());
    c.ms();
    s = host_sum(m, n);
    double t_rm = c.ms();
    s += host_sum(m, n);
    double t_rm2 = c.ms();
    printf("read-mostly, CPU 1st read:  %7.2f ms\n", t_rm);
    printf("read-mostly, CPU 2nd read:  %7.2f ms   (sum %.0f)\n", t_rm2, s);

    cudaFree(m);
    cudaFree(d);
    CK(cudaGetLastError());
}
```
- **L1–L5** Headers and error checking.
- **L7–L10** A grid-stride update kernel.
- **L12–L20** A host wall-clock timer: `ms()` returns the time since the last call. Host timing (with synchronisation) is right here because page migrations happen outside any one kernel.
- **L22–L26** A strided host read: one float per 4 KiB page, so it touches every page while doing almost no work, which isolates the page-migration cost.
- **L29–L34** Report the device count and the two capabilities that govern managed memory behaviour.
- **L36–L41** Sizes, launch shape (160 blocks of 256 threads, a grid-stride loop) and a warm-up launch.
- **L43–L51** Baseline: explicit copies from pageable host memory.
- **L53–L67** Managed: initialise on the CPU (pages allocated there), time the first kernel (faults), the second kernel (resident) and a CPU read-back (faults the other way).
- **L69–L76** Re-initialise on the CPU, then prefetch to the GPU, run the kernel, prefetch back to the CPU, all ordered in stream 0, and time the whole round trip.
- **L78–L87** Mark the range read-mostly, prefetch to the GPU (creating a GPU copy while the CPU keeps its own), then time two CPU reads.
- **L89–L91** Clean up and check for errors.

Output (Tesla T4):

```text
1 GPU(s); concurrentManagedAccess 1, pageableMemoryAccess 1
explicit copies:              29.58 ms   (sum 24576)
managed, first GPU touch:     20.44 ms   (page faults migrate on demand)
managed, already on GPU:       0.68 ms
managed, CPU reads back:      19.64 ms   (sum 28672; strided read faults pages back)
managed + prefetch both ways: 22.28 ms   (sum 24576)
read-mostly, CPU 1st read:     0.19 ms
read-mostly, CPU 2nd read:     0.14 ms   (sum 49152)
```

What it shows:

- **Faults are the cost.** The same kernel takes 20.4 ms on first touch and 0.68 ms once resident: 30× slower, all of it migration at about 3.3 GB/s. Reading the data back on the CPU costs as much again, even though the CPU reads only 16 384 floats.
- **Prefetching wins.** Moving the data both ways with prefetches and running the kernel takes 22.3 ms, against 40 ms for faulting in and out, and is even faster than explicit copies from a pageable vector (29.6 ms), because the driver migrates managed pages without the extra staging copy.
- **Read-mostly duplication** made the CPU's reads local (0.19 ms) while the GPU kept its own copy. In an earlier run of the same program, this first read took 208 ms instead: unified-memory timings depend on driver state and heuristics, which is a strong reason to prefetch explicitly, and to measure more than once.
- The sums check correctness: 16 384 samples × 1.5 after one update, × 1.75 after two.

**Extensions.** (1) Replace the strided CPU read with a full sequential read and compare. (2) Allocate more managed memory than the GPU has (on your own machine) and time a kernel sweeping it twice. (3) Use `cudaMemAdviseSetAccessedBy` instead of migration for data the GPU touches only once. (4) On a multi-GPU machine, split the update across all GPUs with the partition function from the exercise and time the scaling.
:::
