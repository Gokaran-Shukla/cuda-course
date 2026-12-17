---
title: Performance Analysis and Nsight
part: Part IV · Performance Engineering and Concurrency
focus: ★★★ Core
time: 10 h
summary: How to find out why a kernel is slow instead of guessing. Timing correctly with events, warm-up runs and repeated measurements; achieved bandwidth and FLOP/s as percentages of what the hardware can do ("speed of light"); the roofline model and arithmetic intensity; Little's law and how much parallelism it takes to hide latency; the four kinds of bottleneck (memory, compute, latency, overhead) and the metrics that reveal each; Nsight Systems for timelines and Nsight Compute for per-kernel analysis, with the commands and sections to read; and an optimisation workflow. Project: a micro-benchmark suite that measures a GPU's launch overhead, bandwidths, FP32/FP64 throughput and cache/DRAM latencies on the T4.
---

Every earlier module ended with a measurement, and several of them contained a surprise: the tiled blur in Module 8 was no faster than the naive one, the "cleverer" FIR in Module 10 was slower. Intuition about GPU performance is unreliable; measurement is not. This module turns measurement into a method: time correctly, compare against what the hardware can do, identify which resource is the limit, and use the profilers to confirm it before changing code.

## 18.1 Timing correctly

Kernel launches are **asynchronous**: `kernel<<<...>>>()` returns as soon as the launch is queued. A host timer around a launch measures only the queueing. Correct options:

- **CUDA events** recorded into the stream before and after the work, then `cudaEventSynchronize(stop)` and `cudaEventElapsedTime` (milliseconds, resolution about 0.5 µs). They time exactly the GPU work between them.
- A host timer around the work **plus** `cudaDeviceSynchronize()` before reading the clock. Includes launch overhead; good for end-to-end time.

Rules for trustworthy numbers:

1. **Warm up.** The first launch pays one-time costs (module loading, JIT compilation of PTX, first-touch page mapping, cache and clock ramp-up). Run once untimed.
2. **Repeat** and report the minimum (best-case hardware capability) or median (typical behaviour), never a single run.
3. Make the work **long enough** (≥ 1 ms or so) that event resolution and launch overhead don't dominate; or time many launches together and divide.
4. **Check results**: a kernel that computes nothing is very fast. The compiler removes work whose results are never stored, which is why benchmark kernels end with a conditional store such as `if (s == -1) out[0] = s;`.
5. Know your clocks: GPUs boost and throttle with temperature and power, so a 70 W card like the T4 may not hold its maximum clock under sustained load. Production benchmarks lock clocks (`nvidia-smi -lgc`) or report them.

:::quiz single
Why does `auto t0 = now(); kernel<<<g, b>>>(...); auto t1 = now();` give a misleadingly small time?
- [ ] Host clocks are inaccurate
- [x] The launch is asynchronous: the host continues as soon as the kernel is queued, before it runs
- [ ] The kernel runs on a different clock
- [ ] Kernels run faster when timed
> Add `cudaDeviceSynchronize()` before `t1`, or use events.
:::

:::quiz multi
Which practices make a GPU benchmark trustworthy?
- [x] An untimed warm-up launch first
- [x] Several repetitions, reporting the minimum or median
- [x] Checking the output is correct and actually used
- [ ] Timing only the first launch, since it reflects real usage
> The first launch includes one-time costs.
:::

## 18.2 Speed of light and the roofline

Raw milliseconds mean little on their own. Convert them to **achieved throughput** and compare with the hardware limit:

- **achieved bandwidth** = (bytes read + bytes written) / time, against peak DRAM bandwidth (T4: 320 GB/s on the spec sheet, about 230–240 GB/s achievable, as the project shows);
- **achieved FLOP/s** = floating-point operations / time, against peak (an FMA counts as 2 FLOPs).

Nsight Compute calls these percentages **Speed of Light** (SOL). A kernel at 85% of DRAM bandwidth is done unless you can move fewer bytes; one at 15% of everything has a latency or occupancy problem.

The **roofline** (Module 7's widget) combines both: with **arithmetic intensity** I = FLOPs / DRAM bytes, attainable performance = min(peak FLOP/s, bandwidth × I). The **ridge point** = peak FLOP/s / bandwidth separates memory-bound kernels (left) from compute-bound ones (right). On the T4 as measured in the project, it's about 17.5 FLOP/byte in FP32: a kernel needs roughly 70 FLOPs per float it loads before compute becomes the limit. Element-wise kernels, reductions, stencils, SpMV and most of what scientific codes do sit far to the left.

:::quiz single
A kernel reads 400 MB and writes 100 MB in 2.5 ms. What is its achieved bandwidth?
- [ ] 160 GB/s
- [x] 200 GB/s
- [ ] 40 GB/s
- [ ] 250 GB/s
> 500 MB / 2.5 ms = 200 GB/s. Count bytes written as well as read.
:::

:::quiz multi
A kernel has arithmetic intensity 2 FLOP/byte on a GPU whose ridge point is 17.5 FLOP/byte. Which statements are true?
- [x] It's memory-bound
- [x] Its attainable FLOP/s is at most 2 × peak bandwidth
- [ ] Using `--use_fast_math` will make it much faster
- [x] Reducing bytes moved (fusion, smaller types, reuse) is the way to speed it up
> Left of the ridge, only memory traffic matters.
:::

:::exercise Achieved bandwidth and intensity
Write two host functions: `double achieved_gbs(double bytes_read, double bytes_written, double ms)` returning GB/s (10⁹ bytes per second), and `double intensity(double flops, double bytes_read, double bytes_written)` returning FLOP per byte of total traffic.
```cuda starter
double achieved_gbs(double bytes_read, double bytes_written, double ms) {
    return bytes_read / ms / 1e9;
}

double intensity(double flops, double bytes_read, double bytes_written) {
    return flops / bytes_read;
}
```
```cuda solution
double achieved_gbs(double bytes_read, double bytes_written, double ms) {
    return (bytes_read + bytes_written) / (ms * 1e-3) / 1e9;
}

double intensity(double flops, double bytes_read, double bytes_written) {
    return flops / (bytes_read + bytes_written);
}
```
```cuda tests
int main() {
    CHECK_DBL(achieved_gbs(400e6, 100e6, 2.5), 200.0, 1e-9);
    CHECK_DBL(achieved_gbs(1e9, 0, 1000), 1.0, 1e-12);
    // SAXPY on n floats: reads x and y, writes y, 2 flops per element
    double n = 1 << 24;
    CHECK_DBL(intensity(2 * n, 8 * n, 4 * n), 2.0 / 12.0, 1e-12);
    return CM_DONE();
}
```
- **L2** Total traffic is reads **plus** writes, and milliseconds must be converted to seconds before dividing (×10⁻³), then bytes/s to GB/s (÷10⁹). The starter forgot the writes and the ms conversion, so its answer was off by a factor of 1000 and more.
- **L6** Intensity divides by all DRAM traffic, reads and writes. SAXPY's 1/6 FLOP/byte puts it at the far left of every roofline.
:::

:::exercise The roofline
Write `double attainable(double peak_gflops, double bw_gbs, double ai)` returning the roofline's attainable GFLOP/s, and `int bound(double peak_gflops, double bw_gbs, double ai)` returning 0 if the kernel is memory-bound (left of or at the ridge point) and 1 if compute-bound.
```cuda starter
double attainable(double peak_gflops, double bw_gbs, double ai) {
    return peak_gflops > bw_gbs * ai ? peak_gflops : bw_gbs * ai;
}

int bound(double peak_gflops, double bw_gbs, double ai) {
    return ai > bw_gbs / peak_gflops;
}
```
```cuda solution
double attainable(double peak_gflops, double bw_gbs, double ai) {
    return peak_gflops < bw_gbs * ai ? peak_gflops : bw_gbs * ai;
}

int bound(double peak_gflops, double bw_gbs, double ai) {
    return ai > peak_gflops / bw_gbs;
}
```
```cuda tests
int main() {
    CHECK_DBL(attainable(4000, 230, 0.25), 57.5, 1e-9);    // memory-bound: 230 x 0.25
    CHECK_DBL(attainable(4000, 230, 100), 4000, 1e-9);     // compute-bound: the flat roof
    CHECK_INT(bound(4000, 230, 1), 0);
    CHECK_INT(bound(4000, 230, 17), 0);
    CHECK_INT(bound(4000, 230, 18), 1);
    return CM_DONE();
}
```
- **L2** The roofline is the **minimum** of the two ceilings: the kernel can't exceed peak compute, nor the rate at which memory delivers the bytes its FLOPs need. The starter took the maximum.
- **L6** The ridge point, where the sloped and flat roofs meet, is peak FLOP/s ÷ bandwidth (FLOP/byte). The starter inverted it, giving bytes per FLOP, so almost every kernel came out "compute-bound".
:::

## 18.3 Latency and Little's law

Bandwidth is only reached if enough requests are **in flight** to cover the latency. **Little's law**: concurrency = throughput × latency. For DRAM on the T4: 230 GB/s × ~400 ns ≈ 92 KB must be in flight at all times, about 2.3 KB per SM. A warp loading one float per thread requests 128 bytes, so each SM needs ~18 warps' worth of outstanding loads, which is why occupancy and **instruction-level parallelism** (several independent loads per thread, vector loads like `float4`) matter for memory-bound kernels.

The same law applies to arithmetic: an FMA has ~4 cycles of latency, so each scheduler needs ~4 independent FMAs in flight per cycle of issue. The project's FMA kernel keeps **8 independent chains** per thread for exactly this reason; with one chain it would measure latency, not throughput.

The four kinds of limiter, and their signatures:

| Limiter | Signature | Typical fixes |
|---|---|---|
| **Memory bandwidth** | DRAM throughput near peak | move fewer bytes: fuse kernels, smaller types, reuse via shared memory/cache |
| **Compute** | an execution pipe (FMA, tensor, special-function) near peak | fewer instructions, fast math, tensor cores, better algorithm |
| **Latency** | nothing near peak; warps mostly stalled waiting | more occupancy or more ILP; fewer dependent long-latency operations |
| **Overhead** | many tiny kernels; GPU idle between them on the timeline | fuse, batch, CUDA Graphs (Module 19), keep data on the GPU |

:::quiz single
A memory-bound kernel reaches only 30% of DRAM bandwidth with 25% occupancy. What does Little's law suggest?
- [ ] It's compute-bound
- [x] Too few bytes are in flight to cover the memory latency; raise occupancy or have each thread issue more independent loads
- [ ] DRAM is broken
- [ ] Lower the occupancy further
> Throughput = in-flight bytes ÷ latency.
:::

:::exercise Little's law
Write `double bytes_in_flight(double bw_gbs, double latency_ns)` returning the bytes that must be outstanding to sustain the bandwidth, and `int warps_per_sm(double bw_gbs, double latency_ns, int sms, int bytes_per_warp)` returning the number of warps per SM, each with `bytes_per_warp` outstanding, needed to reach it (rounded **up**).
```cuda starter
double bytes_in_flight(double bw_gbs, double latency_ns) {
    return bw_gbs / latency_ns;
}

int warps_per_sm(double bw_gbs, double latency_ns, int sms, int bytes_per_warp) {
    return (int)(bytes_in_flight(bw_gbs, latency_ns) / sms / bytes_per_warp);
}
```
```cuda solution
#include <cmath>

double bytes_in_flight(double bw_gbs, double latency_ns) {
    return bw_gbs * latency_ns;
}

int warps_per_sm(double bw_gbs, double latency_ns, int sms, int bytes_per_warp) {
    return (int)std::ceil(bytes_in_flight(bw_gbs, latency_ns) / sms / bytes_per_warp);
}
```
```cuda tests
int main() {
    CHECK_DBL(bytes_in_flight(230, 400), 92000, 1e-6);      // 1 GB/s x 1 ns = 1 byte
    CHECK_INT(warps_per_sm(230, 400, 40, 128), 18);         // 2300 B per SM / 128 B = 17.97
    CHECK_INT(warps_per_sm(230, 400, 40, 512), 5);          // float4 loads: 4x fewer warps
    CHECK_INT(warps_per_sm(100, 256, 1, 128), 200);
    return CM_DONE();
}
```
- **L1** `<cmath>` for `std::ceil`.
- **L4** Little's law: in-flight = throughput × latency. Units work out neatly: 1 GB/s × 1 ns = 10⁹ B/s × 10⁻⁹ s = 1 byte. The starter divided.
- **L8** Spread over the SMs, divide by each warp's outstanding bytes and round **up**: 17.97 warps isn't enough, you need 18. Truncation, as in the starter, under-provisions. Note how 16-byte loads per thread (512 B per warp) cut the requirement from 18 warps to 5.
:::

## 18.4 The profilers

**Nsight Systems** (`nsys`) shows the **timeline** of a whole application: CPU threads, CUDA API calls, kernels, memory copies, streams, NVTX ranges you add yourself. Use it first, to answer: where does the time go, is the GPU idle, are copies overlapping with compute, how many tiny kernels are there?

```text
nsys profile -o report --stats=true ./app        # then open report.nsys-rep in the GUI
nsys stats report.nsys-rep                       # text summaries: kernels, API calls, memcpy
```

**Nsight Compute** (`ncu`) profiles **individual kernels** in depth by replaying each one many times to collect hardware counters. Use it second, on the kernels the timeline says matter:

```text
ncu --set full -o kreport ./app                  # all sections, every kernel (slow!)
ncu -k regex:spmv -c 3 --set full ./app          # only kernels matching "spmv", first 3 launches
```

Sections to read, in order:

1. **GPU Speed Of Light Throughput**: compute and memory throughput as % of peak. Tells you which limiter you're near, if any.
2. **Memory Workload Analysis**: bytes per level (L1, L2, DRAM), hit rates, and sectors per request (uncoalesced access shows as many more sectors than needed, Module 7).
3. **Occupancy** and **Launch Statistics**: theoretical vs achieved occupancy, registers, shared memory, the limiting resource (Module 6).
4. **Warp State Statistics**: why warps are stalled (long scoreboard = waiting for global memory; barrier; math pipe throttle; not selected = plenty of work).
5. **Source Counters**: compile with `-lineinfo` and see the stalls and memory traffic per source line.

Build profiled code with optimisation (`-O3`) and `-lineinfo`, never `-G` (which disables optimisation). Add **NVTX** ranges (`nvtxRangePushA("solve")` / `nvtxRangePop()`, from `nvtx3/nvToolsExt.h`) to label phases in the timeline. Neither profiler can run in this course's browser runner; install the CUDA toolkit on a machine with an NVIDIA GPU.

:::quiz single
Which tool answers "is the GPU sitting idle between kernels?"
- [x] Nsight Systems
- [ ] Nsight Compute
- [ ] compute-sanitizer
- [ ] cuobjdump
> Idle gaps are visible on the timeline.
:::

:::quiz multi
Nsight Compute reports a kernel with low DRAM throughput, low compute throughput and warps mostly stalled on "long scoreboard". What's likely?
- [x] The kernel is latency-bound on global memory loads
- [x] More memory parallelism (occupancy or independent loads per thread) should help
- [ ] It's compute-bound
- [ ] Profiling it with `-G` will give better data
> Long scoreboard stalls are waits for data from the memory system.
:::

## 18.5 A workflow

1. **Correctness first**, with tests and compute-sanitizer (Module 4).
2. **Profile the application** with Nsight Systems. Fix overheads: transfers, synchronisations, idle gaps, too many small kernels.
3. Pick the **top kernel**. Compute its minimum bytes and FLOPs on paper, then its achieved % of the roofline.
4. **Nsight Compute** on that kernel: which limiter? Which lines?
5. Change **one thing**, re-measure, keep it only if it helps. Record each step, as the reduction and SGEMM ladders did.
6. **Stop** when the kernel is near its roofline bound or it's no longer the top kernel (Amdahl: a kernel that takes 10% of runtime can save at most 10%).

## Module project: a GPU micro-benchmark suite

**Goal.** Measure the numbers this whole course has been quoting, on the course's own T4, with six probes:

- **launch overhead**: 1000 back-to-back empty kernels;
- **DRAM bandwidth**: a `float4` grid-stride copy kernel and `cudaMemcpy` device-to-device;
- **PCIe bandwidth**: host-to-device copies from pageable and pinned memory;
- **compute throughput**: FP32 and FP64 FMA kernels with 8 independent chains per thread, and the ratio between them;
- the **ridge point** that follows from the measured numbers;
- **memory latency**: a single thread chasing a random cyclic linked list (one element per 128-byte line, so every step touches a new line) whose footprint ranges from 8 KiB to 32 MiB, so it lands in L1, L2 and DRAM.

It's marked as a GPU program: open it in the playground and press Run.

:::answer Full solution with line-by-line explanation
```cuda gpu
#include <cstdio>
#include <vector>
#include <algorithm>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)

__global__ void empty() {}

__global__ void copy4(const float4 *in, float4 *out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) out[i] = in[i];
}

template <typename T>
__global__ void fma_peak(T *out, int iters) {
    T a0 = threadIdx.x, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3, a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7;
    const T m = (T)0.999, c = (T)0.001;
    for (int i = 0; i < iters; i++) {
        a0 = a0 * m + c; a1 = a1 * m + c; a2 = a2 * m + c; a3 = a3 * m + c;
        a4 = a4 * m + c; a5 = a5 * m + c; a6 = a6 * m + c; a7 = a7 * m + c;
    }
    T s = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
    if (s == (T)-1) out[0] = s;
}

__global__ void chase(const unsigned *next, int steps, unsigned *sink) {
    unsigned j = 0;
    for (int s = 0; s < steps; s++) j = next[j];
    *sink = j;
}

struct Timer {
    cudaEvent_t a, b;
    Timer() { cudaEventCreate(&a); cudaEventCreate(&b); }
    void start() { cudaEventRecord(a); }
    float stop() { cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); return ms; }
};

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    printf("%s: %d SMs, L2 %d KiB, %.1f GiB\n", prop.name, prop.multiProcessorCount, prop.l2CacheSize / 1024,
           prop.totalGlobalMem / 1073741824.0);
    int khz;
    CK(cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, 0));
    const double ghz = khz / 1e6;
    Timer t;

    empty<<<1, 1>>>();
    CK(cudaDeviceSynchronize());
    t.start();
    for (int i = 0; i < 1000; i++) empty<<<1, 1>>>();
    printf("launch: %.2f us per empty kernel (back to back)\n", t.stop());

    const size_t bytes = 128u << 20, n4 = bytes / 16;
    float4 *a, *b;
    CK(cudaMalloc(&a, bytes));
    CK(cudaMalloc(&b, bytes));
    CK(cudaMemset(a, 0, bytes));
    copy4<<<prop.multiProcessorCount * 8, 256>>>(a, b, n4);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) { t.start(); copy4<<<prop.multiProcessorCount * 8, 256>>>(a, b, n4); best = std::min(best, t.stop()); }
    double bw = 2.0 * bytes / (best * 1e-3) / 1e9;
    printf("DRAM copy kernel: %.1f GB/s\n", bw);
    best = 1e9f;
    for (int r = 0; r < 5; r++) { t.start(); cudaMemcpy(b, a, bytes, cudaMemcpyDeviceToDevice); best = std::min(best, t.stop()); }
    printf("cudaMemcpy D2D:   %.1f GB/s\n", 2.0 * bytes / (best * 1e-3) / 1e9);

    const size_t hb = 32u << 20;
    std::vector<char> pageable(hb);
    char *pinned;
    CK(cudaMallocHost(&pinned, hb));
    t.start(); cudaMemcpy(a, pageable.data(), hb, cudaMemcpyHostToDevice);
    printf("H2D pageable:     %.1f GB/s\n", hb / (t.stop() * 1e-3) / 1e9);
    t.start(); cudaMemcpy(a, pinned, hb, cudaMemcpyHostToDevice);
    printf("H2D pinned:       %.1f GB/s\n", hb / (t.stop() * 1e-3) / 1e9);

    const int blocks = prop.multiProcessorCount * 8, threads = 256, iters = 4096;
    double flops = 2.0 * 8 * iters * (double)blocks * threads;
    fma_peak<float><<<blocks, threads>>>((float *)b, iters);
    t.start(); fma_peak<float><<<blocks, threads>>>((float *)b, iters);
    double f32 = flops / (t.stop() * 1e-3) / 1e9;
    t.start(); fma_peak<double><<<blocks, threads>>>((double *)b, iters / 16);
    double f64 = flops / 16 / (t.stop() * 1e-3) / 1e9;
    printf("FP32 FMA: %.0f GFLOP/s   FP64 FMA: %.0f GFLOP/s   (ratio %.0f:1)\n", f32, f64, f32 / f64);
    printf("ridge point: %.1f FLOP/byte (FP32)\n", f32 / bw);

    const int steps = 1 << 16;
    unsigned *next, *sink;
    CK(cudaMallocManaged(&sink, 4));
    for (size_t kib : {8, 64, 512, 2048, 8192, 32768}) {
        size_t n = kib * 1024 / 4;
        std::vector<unsigned> h(n), perm(n / 32);
        for (size_t i = 0; i < perm.size(); i++) perm[i] = i;
        unsigned s = 12345;
        for (size_t i = perm.size() - 1; i > 0; i--) { s = s * 1664525u + 1013904223u; std::swap(perm[i], perm[(s >> 8) % (i + 1)]); }
        for (size_t i = 0; i < perm.size(); i++) h[perm[i] * 32] = perm[(i + 1) % perm.size()] * 32;
        CK(cudaMalloc(&next, n * 4));
        cudaMemcpy(next, h.data(), n * 4, cudaMemcpyHostToDevice);
        chase<<<1, 1>>>(next, steps, sink);
        t.start(); chase<<<1, 1>>>(next, steps, sink);
        float ms = t.stop();
        printf("latency, %6zu KiB footprint: %5.0f ns  (%4.0f cycles at %.2f GHz)\n", kib, ms * 1e6 / steps,
               ms * 1e6 / steps * ghz, ghz);
        cudaFree(next);
    }
    CK(cudaGetLastError());
}
```
- **L1–L5** Headers and an error-checking macro that prints and exits on failure.
- **L7** The empty kernel for launch overhead.
- **L9–L11** Grid-stride copy with 16-byte `float4` accesses: the fastest simple way to move memory (Module 7).
- **L13–L23** FMA throughput: 8 independent accumulators per thread so the FMA latency (~4 cycles) is hidden by instruction-level parallelism; the conditional store at the end keeps the compiler from deleting the loop, since `s` is never −1.
- **L25–L29** Pointer chase: each load's address depends on the previous load, so nothing overlaps and the time per step is the full latency.
- **L31–L36** A tiny event timer (Module 3).
- **L39** Unbuffered output, so every line printed appears even if the program is killed part-way. An earlier version of this project with 256 MB buffers was killed by the browser runner's memory limit, and buffered output meant nothing at all was printed.
- **L40–L47** Print the device and read its clock rate in kHz (used to convert latencies to cycles).
- **L49–L53** Warm up, then time 1000 empty launches with events. The total in milliseconds divided by 1000 launches is microseconds per launch, so the printed number is just the total.
- **L55–L67** DRAM bandwidth: 128 MiB per buffer, far bigger than the 4 MiB L2; warm-up launch, best of 5; read + write traffic counted. Then the same with `cudaMemcpy`.
- **L69–L76** Host-to-device copies, 32 MiB, from a `std::vector` (pageable, staged through a hidden pinned buffer by the driver) and from `cudaMallocHost` memory (pinned, DMA directly).
- **L78–L86** FMA throughput: FP32 with 4096 iterations, FP64 with 1/16 as many (FP64 is slow on the T4, so the run stays short); FLOPs = 2 per FMA × 8 chains × iterations × threads. The ridge point uses the measured copy bandwidth.
- **L88–L106** Latency: for each footprint, build a random permutation of the 128-byte lines (Fisher–Yates with an LCG), link them into one cycle, copy to the GPU, run once to warm the caches and TLBs, then time 65 536 dependent steps with one thread.
- **L107** Catch any launch error.

Output (Tesla T4):

```text
Tesla T4: 40 SMs, L2 4096 KiB, 14.6 GiB
launch: 2.45 us per empty kernel (back to back)
DRAM copy kernel: 232.0 GB/s
cudaMemcpy D2D:   241.4 GB/s
H2D pageable:     4.5 GB/s
H2D pinned:       6.2 GB/s
FP32 FMA: 4054 GFLOP/s   FP64 FMA: 105 GFLOP/s   (ratio 39:1)
ridge point: 17.5 FLOP/byte (FP32)
latency,      8 KiB footprint:    51 ns  (  80 cycles at 1.59 GHz)
latency,     64 KiB footprint:   122 ns  ( 194 cycles at 1.59 GHz)
latency,    512 KiB footprint:   274 ns  ( 436 cycles at 1.59 GHz)
latency,   2048 KiB footprint:   274 ns  ( 436 cycles at 1.59 GHz)
latency,   8192 KiB footprint:   464 ns  ( 737 cycles at 1.59 GHz)
latency,  32768 KiB footprint:   334 ns  ( 532 cycles at 1.59 GHz)
```

How to read it:

- **Launch overhead** is about 2.5 µs. A kernel that does less than a few microseconds of work is dominated by it; that's the case for fusion and CUDA Graphs.
- **DRAM**: 232–241 GB/s, about 73–75% of the 320 GB/s on the spec sheet. That is typical: the spec number is the raw interface rate, and these measured values are the realistic ceiling for your rooflines on this GPU.
- **PCIe**: 4.5 GB/s pageable and 6.2 GB/s pinned. Both are about 40 times slower than the GPU's own memory, which is why data should stay on the GPU between kernels.
- **FP32**: 4.05 TFLOP/s, about half of the 8.1 TFLOP/s you get from 40 SMs × 64 lanes × 2 FLOPs × 1.59 GHz. The 1.59 GHz the driver reports is the maximum boost clock; a likely explanation is that this 70 W card runs below it under sustained load, which is exactly the kind of thing only measuring reveals. **FP64** is 39 times slower (32:1 by design on this architecture), so double-precision-heavy codes belong on data-centre GPUs like the A100 or H100.
- **Latency**: about 80 cycles from L1 (8 KiB), 430 cycles from L2 (512 KiB to 2 MiB, inside the 4 MiB L2) and 500–740 cycles from DRAM. The 64 KiB point sits in between, partly in L1. The 8 MiB point being slower than 32 MiB isn't physics; it shows that single runs on a shared cloud GPU are noisy and that address-translation (TLB) effects add steps of their own. Repeat it on your own GPU with more steps and several runs.
- **Little's law with these numbers**: 232 GB/s × ~350 ns ≈ 81 KB in flight, about 2 KB per SM, as §18.3 predicted.

**Extensions.** (1) Add shared-memory bandwidth and latency probes. (2) Measure the L2 bandwidth by copying a 1 MiB buffer repeatedly. (3) Time `cudaMemcpyAsync` from pinned memory in both directions at once. (4) Profile the copy kernel with `ncu --section SpeedOfLight` on your own machine and compare its DRAM % with your measurement.
:::
