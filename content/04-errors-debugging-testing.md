---
title: Error Handling, Debugging and Testing
part: Part I · Foundations
focus: ★★☆ Intermediate
time: 10 h
summary: Making GPU code trustworthy. How CUDA reports errors - return codes, launch errors versus asynchronous execution errors, sticky errors that poison the context - and an error-checking macro used everywhere afterwards; debugging kernels with device printf, assert, tiny launches and CUDA_LAUNCH_BLOCKING; compute-sanitizer's memcheck, racecheck, initcheck and synccheck tools; testing kernels against CPU references with sensible floating-point tolerances and adversarial sizes; and a catalogue of the most common CUDA bugs and their symptoms. Project: a reusable CUDA debugging toolkit - checked launches, device-side NaN and range scanners, and a randomised size-sweep test harness that catches an off-by-one bug.
---

GPU bugs are sneaky. A kernel that writes one element past the end of its array may "work" for months, then corrupt a neighbouring allocation when the sizes change. An error raised inside a kernel surfaces only at some later, unrelated API call. Threads racing on shared memory produce wrong answers one run in a thousand. This module builds the habits that make CUDA code trustworthy: **check every error, debug small, use the sanitizer, test against a reference.**

## 4.1 How CUDA reports errors

Every runtime API call returns a `cudaError_t`; `cudaSuccess` is 0. Kernel launches return nothing, so their errors are fetched separately, and they come in two kinds:

- **Launch errors**: the launch itself was invalid (too many threads per block, too much shared memory, an invalid argument). They are reported immediately by `cudaGetLastError()` (or `cudaPeekAtLastError()`, which doesn't clear the error).
- **Execution errors** happen while the kernel runs: an illegal memory access, a device-side `assert`, a trap. The launch has already returned, so they surface at the **next synchronising call**, such as `cudaDeviceSynchronize`, `cudaMemcpy` or `cudaEventSynchronize`, which then returns the error.

Most execution errors are **sticky**: the CUDA context is corrupted, and *every* subsequent call fails with the same error until the process exits. Launch-configuration errors are not sticky: the next valid launch works.

Every serious CUDA code base wraps calls in a checking macro:

```cuda exit
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                          \
    do {                                                                          \
        cudaError_t err_ = (call);                                                \
        if (err_ != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error %s (%s) at %s:%d in `%s`\n",              \
                    cudaGetErrorName(err_), cudaGetErrorString(err_),             \
                    __FILE__, __LINE__, #call);                                   \
            exit(EXIT_FAILURE);                                                   \
        }                                                                         \
    } while (0)

// after a launch: catch configuration errors now, execution errors at the next sync
#define CUDA_CHECK_LAUNCH() CUDA_CHECK(cudaGetLastError())

__global__ void scale(float *x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= 2.0f;
}

int main() {
    float *d;
    CUDA_CHECK(cudaMalloc(&d, 1000 * sizeof(float)));
    scale<<<4, 256>>>(d, 1000);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());
    printf("first launch OK\n");
    scale<<<1, 2048>>>(d, 1000);                    // invalid: more than 1024 threads per block
    CUDA_CHECK_LAUNCH();                            // reports the error and exits
    printf("never printed\n");
}
```

Adopt the macro from now on. `do { ... } while (0)` makes the macro behave like a single statement after an `if`, and `#call` prints the failing expression. In production code you might throw an exception or return the error instead of exiting.

:::quiz single
A kernel writes out of bounds and triggers an illegal-address error. When does the host find out?
- [ ] Immediately, from the `<<< >>>` expression
- [x] At the next synchronising call, such as `cudaDeviceSynchronize()` or a blocking `cudaMemcpy`, which returns the error
- [ ] Never
- [ ] When the program exits
> The launch returned long before the kernel faulted; the error is recorded and reported later.
:::

:::quiz multi
Which statements about CUDA errors are true?
- [x] `cudaGetLastError()` returns and clears the last launch error
- [x] An illegal memory access is sticky: later CUDA calls keep failing
- [x] A launch with 2048 threads per block fails with `cudaErrorInvalidConfiguration`
- [ ] Kernel launches return a `cudaError_t`
> Sticky errors require restarting the process (or, in multi-process designs, the worker).
:::

:::exercise A defensive launcher
Write `cudaError_t launch_scale(float *d, int n, int threads)` that launches the given kernel `scale_k` over `n` elements with `threads` threads per block, then **returns the first error**: the launch error from `cudaGetLastError()` if there is one, otherwise the result of `cudaDeviceSynchronize()`. For `n <= 0` it returns `cudaSuccess` without launching.
```cuda starter
__global__ void scale_k(float *d, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] *= 3.0f;
}

cudaError_t launch_scale(float *d, int n, int threads) {
    scale_k<<<(n + threads - 1) / threads, threads>>>(d, n);
    return cudaSuccess;
}
```
```cuda solution
__global__ void scale_k(float *d, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] *= 3.0f;
}

cudaError_t launch_scale(float *d, int n, int threads) {
    if (n <= 0) return cudaSuccess;
    scale_k<<<(n + threads - 1) / threads, threads>>>(d, n);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    return cudaDeviceSynchronize();
}
```
```cuda tests
int main() {
    const int n = 500;
    float *d;
    cudaMallocManaged(&d, n * sizeof(float));
    for (int i = 0; i < n; i++) d[i] = 1.0f;
    CHECK_INT(launch_scale(d, n, 128), cudaSuccess);
    CHECK_DBL(d[n - 1], 3.0, 0);
    CHECK_INT(launch_scale(d, n, 2048), cudaErrorInvalidConfiguration);
    CHECK_INT(cudaGetLastError(), cudaSuccess);        // the error was consumed by the launcher
    CHECK_INT(launch_scale(d, 0, 128), cudaSuccess);
    CHECK_INT(launch_scale(d, n, 64), cudaSuccess);   // not sticky: later launches work
    CHECK_DBL(d[0], 9.0, 0);
    cudaFree(d);
    return CM_DONE();
}
```
- **L1–L4** The kernel, given.
- **L7** Nothing to do for an empty range, and a zero-block launch would itself be an error.
- **L8–L10** After the launch, `cudaGetLastError()` reports (and clears) configuration errors. The starter returned success unconditionally, so an invalid launch silently did nothing.
- **L11** Then synchronise, which waits for the kernel and returns any execution error. In performance-critical code you'd avoid synchronising after every launch; check launches always, and synchronise only at points where the host needs results (or in debug builds).
:::

## 4.2 Debugging kernels

**`printf` in kernels** works on all modern GPUs. Output is buffered on the device and flushed at synchronisation points, so it appears after the kernel ends, interleaved arbitrarily between threads. Guard it so only interesting threads print, or a million threads will flood the buffer (1 MiB by default; `cudaDeviceSetLimit(cudaLimitPrintfFifoSize, …)` raises it).

**`assert`** works in device code (include `<cassert>`). A failing assertion prints the thread, block, file and line, then aborts the kernel with `cudaErrorAssert`, a sticky error. Compile with `-DNDEBUG` to remove assertions from release builds.

```cuda gpu
#include <cstdio>
#include <cassert>

__global__ void normalise(float *w, int n, float total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    assert(total > 0.0f && "total weight must be positive");
    w[i] /= total;
    if (i == 0) printf("block %d thread %d: w[0] = %f\n", blockIdx.x, threadIdx.x, w[0]);
}

int main() {
    float *w;
    cudaMallocManaged(&w, 4 * sizeof(float));
    for (int i = 0; i < 4; i++) w[i] = 1.0f;
    normalise<<<1, 32>>>(w, 4, 4.0f);
    printf("first launch: %s\n", cudaGetErrorString(cudaDeviceSynchronize()));
    normalise<<<1, 32>>>(w, 4, 0.0f);                    // the assertion fires
    printf("second launch: %s\n", cudaGetErrorString(cudaDeviceSynchronize()));
    printf("a later call: %s (the error is sticky)\n", cudaGetErrorString(cudaMemset(w, 0, 4)));
}
```

A debugging workflow that works:

1. **Make it fail reproducibly and small.** Shrink the input until the bug still shows. Launch `<<<1, 1>>>` with a grid-stride loop to rule out concurrency.
2. **Make errors synchronous.** Running with the environment variable `CUDA_LAUNCH_BLOCKING=1` makes every launch synchronous, so an error is reported at the launch that caused it.
3. **Run compute-sanitizer** (next section). It finds most memory bugs immediately.
4. **Compare with a CPU reference** element by element and print the first mismatch.
5. **Use a debugger**: `cuda-gdb` (Linux) or Nsight Visual Studio Edition lets you set breakpoints in kernels, switch between threads (`cuda thread (5,0,0)`) and inspect registers and shared memory. Compile with `-G -g` for device debugging, which disables optimisations.

:::quiz single
Why does `printf` output from a kernel appear only after the kernel ends?
- [ ] printf is executed by the CPU
- [x] Device printf writes into a buffer that is copied to the host and flushed at synchronisation points
- [ ] Kernels can't print at all
- [ ] It is a compiler bug
> If you never synchronise (or the program crashes first), buffered output can be lost.
:::

:::quiz multi
Which techniques make a kernel bug easier to locate?
- [x] Setting `CUDA_LAUNCH_BLOCKING=1`
- [x] Running a tiny input or a single thread
- [x] Comparing each element against a CPU reference
- [ ] Removing all error checks to speed up iteration
> Disabling checks hides the moment things go wrong.
:::

:::exercise Find the first bad value
A device-side validator helps track down where NaNs come from. Write `__global__ void first_nonfinite(const float *x, int n, int *first)` that sets `*first` to the **smallest** index `i` for which `x[i]` is NaN or ±infinity (use `isfinite`). The host initialises `*first` to `n`, meaning "none found". Many threads may find bad values at once, so use `atomicMin`.
```cuda starter
__global__ void first_nonfinite(const float *x, int n, int *first) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && isnan(x[i])) *first = i;
}
```
```cuda solution
__global__ void first_nonfinite(const float *x, int n, int *first) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && !isfinite(x[i])) atomicMin(first, i);
}
```
```cuda tests
int main() {
    const int n = 4096;
    float *x;
    int *first;
    cudaMallocManaged(&x, n * sizeof(float));
    cudaMallocManaged(&first, sizeof(int));
    for (int i = 0; i < n; i++) x[i] = 1.0f / (i + 1);
    *first = n;
    first_nonfinite<<<n / 256, 256>>>(x, n, first);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_INT(*first, n);                                // nothing bad
    x[3000] = NAN; x[2000] = INFINITY; x[2500] = -INFINITY;
    *first = n;
    first_nonfinite<<<n / 256, 256>>>(x, n, first);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_INT(*first, 2000);                             // the smallest bad index, which is an infinity
    cudaFree(x); cudaFree(first);
    return CM_DONE();
}
```
- **L2** One element per thread.
- **L3** `isfinite` rejects NaN and both infinities. `atomicMin` keeps the smallest index however the threads are scheduled. The starter missed infinities and wrote with a plain store: when several threads find bad values, whichever writes last wins. That's a **race**, so the reported index would change from run to run on a real GPU.
:::

## 4.3 compute-sanitizer

`compute-sanitizer` (shipped with the CUDA toolkit) runs your program under instrumentation and reports the exact faulting thread, block, source line and address. Compile with `-lineinfo` to get source lines without disabling optimisations. It has four tools:

| Tool | Command | Finds |
|---|---|---|
| memcheck (default) | `compute-sanitizer ./app` | out-of-bounds and misaligned accesses, invalid frees, device memory leaks (with `--leak-check full`) |
| racecheck | `compute-sanitizer --tool racecheck ./app` | data races on **shared** memory, such as a missing `__syncthreads()` |
| initcheck | `compute-sanitizer --tool initcheck ./app` | reads of uninitialised global memory, such as a forgotten `cudaMemset` |
| synccheck | `compute-sanitizer --tool synccheck ./app` | invalid synchronisation, e.g. `__syncthreads()` in divergent code |

For example, the `fill` kernel from Module 1 *without* its bounds check, run on 1000 elements with 1024 threads, produces a report like this:

```text
========= COMPUTE-SANITIZER
========= Invalid __global__ write of size 4 bytes
=========     at fill(int *, int, int)+0x70 in /work/fill.cu:4
=========     by thread (104,0,0) in block (7,0,0)
=========     Address 0x7f3a5c000fa0 is out of bounds
=========     and is 0 bytes after the nearest allocation at 0x7f3a5c000000 of size 4000 bytes
=========     Saved host backtrace up to driver entry point at kernel launch time
=========         Host Frame: main in /work/fill.cu:12
...
========= ERROR SUMMARY: 24 errors
```

The report gives everything you need: the kind of access, the kernel and line, the exact thread (block 7, thread 104 is global index 1000, the first one past the end), and how far outside the allocation it landed. Run the sanitizer as part of your test suite: it is slow (10–100×) but catches bugs that ordinary runs hide.

:::quiz single
A kernel uses shared memory and sometimes gives wrong answers. Which tool should you run first?
- [ ] memcheck
- [x] racecheck, which detects shared-memory data races such as a missing `__syncthreads()`
- [ ] initcheck
- [ ] cuobjdump
> Intermittent wrong answers with shared memory are the classic symptom of a race.
:::

:::quiz multi
Which statements about compute-sanitizer are true?
- [x] It reports the thread and block that made an invalid access
- [x] Compiling with `-lineinfo` lets it show source lines
- [ ] It makes programs run faster
- [x] initcheck finds reads of device memory that was never written
> Expect a 10–100× slowdown; use small inputs.
:::

:::exercise The boundary bug
`adjacent_diff` computes `d[0] = a[0]` and `d[i] = a[i] − a[i−1]` for `0 < i < n` (the inverse of a prefix sum). The starter reads `a[i − 1]` for thread 0 too: that's `a[−1]`, before the start of the array. compute-sanitizer would report it at once. Fix it.
```cuda starter
__global__ void adjacent_diff(const int *a, int *d, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = a[i] - a[i - 1];
}
```
```cuda solution
__global__ void adjacent_diff(const int *a, int *d, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = (i == 0) ? a[0] : a[i] - a[i - 1];
}
```
```cuda tests
int main() {
    const int n = 300;
    int *buf, *d;
    cudaMallocManaged(&buf, (n + 1) * sizeof(int));
    cudaMallocManaged(&d, n * sizeof(int));
    buf[0] = 999;                                   // the int just before the array
    int *a = buf + 1;
    for (int i = 0; i < n; i++) a[i] = i * i;
    adjacent_diff<<<(n + 127) / 128, 128>>>(a, d, n);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_INT(d[0], 0);
    CHECK_INT(d[1], 1);
    CHECK_INT(d[10], 19);
    long long sum = 0;
    for (int i = 0; i < n; i++) sum += d[i];
    CHECK_INT(sum, (long long)(n - 1) * (n - 1));   // the differences telescope back to a[n-1]
    cudaFree(buf); cudaFree(d);
    return CM_DONE();
}
```
- **L2** One output per thread.
- **L3** Thread 0 has no left neighbour, so it copies `a[0]`. Every other thread subtracts its neighbour. The starter read the integer before the array, here a sentinel value. In real code that might be another allocation's data, or an unmapped address and a crash. Boundary threads (the first, the last, and the first and last of each block) are where most indexing bugs hide.
:::

## 4.4 Testing kernels

A kernel is correct only if it agrees with a trusted reference on **every** input that matters. A good test suite for a kernel:

- **Compares against a simple CPU implementation** (or an earlier, slower GPU version that is already verified).
- **Uses adversarial sizes**: 0, 1, 31, 32, 33, block size − 1, block size, block size + 1, a prime number, a large size. Off-by-one and partial-block bugs only show at particular sizes.
- **Uses varied data**: random values, all equal, sorted, reverse sorted, extremes (0, negative, huge, NaN if relevant).
- **Compares floating point with a tolerance**, not `==`. GPU and CPU results legitimately differ: different summation order, FMA contraction, fast-math intrinsics.

A robust float comparison combines an absolute and a relative tolerance, like NumPy's `isclose`: `|a − b| ≤ atol + rtol · |b|`. The absolute term handles values near zero, the relative term large values. Reasonable defaults for single precision: `rtol = 1e-5`, `atol = 1e-6` for elementwise work; looser for long reductions, whose rounding error grows with the number of terms.

```cuda
#include <cstdio>
#include <cmath>
#include <vector>

__global__ void sum_blocks(const float *x, float *out, int n) {
    float acc = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) acc += x[i];
    atomicAdd(out, acc);
}

int main() {
    const int n = 1 << 20;
    std::vector<float> h(n);
    for (int i = 0; i < n; i++) h[i] = 1.0f / (1 + i % 1000);
    double ref = 0;                              // reference in double precision
    float naive = 0;                             // the "obvious" single-precision CPU loop
    for (int i = 0; i < n; i++) { ref += h[i]; naive += h[i]; }
    float *d, *out;
    cudaMalloc(&d, n * sizeof(float));
    cudaMallocManaged(&out, sizeof(float));
    cudaMemcpy(d, h.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    *out = 0;
    sum_blocks<<<64, 256>>>(d, out, n);
    cudaDeviceSynchronize();
    printf("double reference  %.6f\n", ref);
    printf("GPU (float)       %.6f   rel. error %.1e\n", *out, fabs(*out - ref) / ref);
    printf("CPU loop (float)  %.6f   rel. error %.1e\n", naive, fabs(naive - ref) / ref);
    cudaFree(d); cudaFree(out);
}
```

Notice that the GPU result is usually **more** accurate than the naive sequential float loop. The parallel version adds many short partial sums, which keeps the partial sums small and the rounding error low. Different does not mean wrong: compare both with a higher-precision reference.

:::quiz single
Why compare floating-point GPU results with a tolerance instead of `==`?
- [ ] GPUs have random rounding
- [x] Legitimate differences in operation order, FMA contraction and intrinsics change the last bits of the result
- [ ] `==` doesn't compile for floats in CUDA
- [ ] Tolerances make tests faster
> Bitwise equality is only expected when both sides execute exactly the same operations in the same order.
:::

:::quiz multi
Which test sizes are most likely to expose indexing bugs in a kernel launched with 256-thread blocks?
- [x] 255, 256 and 257
- [x] 1
- [x] 0
- [ ] Only very large sizes like 10⁹
> Bugs live at block boundaries and in the degenerate cases.
:::

:::exercise A tolerant comparison
Write `bool close(float a, float b, float rtol, float atol)` implementing `|a − b| ≤ atol + rtol·|b|`, where two NaNs are **not** close and equal infinities **are** close. Then write `int count_mismatches(const float *got, const float *want, int n, float rtol, float atol)`.
```cuda starter
bool close(float a, float b, float rtol, float atol) {
    return a == b;
}

int count_mismatches(const float *got, const float *want, int n, float rtol, float atol) {
    int bad = 0;
    for (int i = 0; i < n; i++) bad += !close(got[i], want[i], rtol, atol);
    return bad;
}
```
```cuda solution
bool close(float a, float b, float rtol, float atol) {
    if (isnan(a) || isnan(b)) return false;
    if (isinf(a) || isinf(b)) return a == b;
    return fabsf(a - b) <= atol + rtol * fabsf(b);
}

int count_mismatches(const float *got, const float *want, int n, float rtol, float atol) {
    int bad = 0;
    for (int i = 0; i < n; i++) bad += !close(got[i], want[i], rtol, atol);
    return bad;
}
```
```cuda tests
int main() {
    CHECK(close(1.0f, 1.0f + 1e-7f, 1e-5f, 1e-6f));
    CHECK(close(1e6f, 1e6f + 5.0f, 1e-5f, 1e-6f));          // relative tolerance: 10 allowed
    CHECK(!close(1e6f, 1e6f + 50.0f, 1e-5f, 1e-6f));
    CHECK(close(0.0f, 5e-7f, 1e-5f, 1e-6f));                // absolute tolerance near zero
    CHECK(!close(NAN, NAN, 1e-5f, 1e-6f));
    CHECK(close(INFINITY, INFINITY, 1e-5f, 1e-6f));
    CHECK(!close(INFINITY, -INFINITY, 1e-5f, 1e-6f));
    float got[4] = {1.0f, 2.0f, 3.0001f, 4.1f}, want[4] = {1.0f, 2.0f + 1e-6f, 3.0f, 4.0f};
    CHECK_INT(count_mismatches(got, want, 4, 1e-4f, 1e-6f), 1);
    return CM_DONE();
}
```
- **L2** NaN compares false with everything, including itself. Make that explicit so a NaN result can never pass a test.
- **L3** Infinities are close only to the same infinity. Without this line, `inf − inf` is NaN and the comparison would be false even for equal infinities.
- **L4** The combined absolute-plus-relative test, measured relative to the **expected** value. The starter's exact equality rejected results that are correct up to rounding.
:::

## 4.5 A catalogue of common CUDA bugs

| Symptom | Likely cause | How to confirm |
|---|---|---|
| results unchanged, all zeros or garbage | missing copy back, missing synchronisation before reading managed memory, kernel never launched (error not checked) | error checks; print `cudaGetLastError()` after the launch |
| correct for small sizes, wrong for large | grid too small, 32-bit index overflow, missing grid-stride loop | adversarial sizes |
| wrong only for sizes not divisible by the block size | missing or wrong bounds check | sizes B−1, B+1; memcheck |
| "an illegal memory access was encountered" | out-of-bounds index, host pointer passed to a kernel, freed memory used | memcheck |
| different answer each run | race: missing `__syncthreads()`, non-atomic updates to shared counters | racecheck; repeat runs |
| hangs | `__syncthreads()` not reached by all threads of a block, spin-waiting on another block | synccheck; reduce to one block |
| wrong answer only on some GPUs | relying on warp-synchronous behaviour without `__syncwarp`, undefined behaviour | racecheck; read the memory-model rules (Module 9) |
| results slightly different from the CPU | floating-point order or FMA — usually not a bug | compare with a double-precision reference |
| out of memory after many iterations | leak: `cudaMalloc` in a loop without `cudaFree` | `cudaMemGetInfo` over time; memcheck `--leak-check full` |

:::quiz single
A kernel gives correct results for n = 1024 and 2048 but wrong ones for n = 1000. The most likely bug?
- [ ] A race condition
- [x] A missing or incorrect bounds check in the last, partial block
- [ ] Too many registers
- [ ] A floating-point rounding difference
> Sizes that are multiples of the block size never create a partial block.
:::

:::quiz multi
A program reports "an illegal memory access was encountered". Which could be the cause?
- [x] An index past the end of a `cudaMalloc` allocation
- [x] Passing a pointer from `malloc` to a kernel
- [x] Using device memory after `cudaFree`
- [ ] Launching too few blocks
> Too few blocks leaves elements unprocessed but doesn't fault.
:::

:::exercise Plug the leak
`process_batches` allocates a scratch buffer for every batch and never frees it. After enough batches the GPU runs out of memory, the classic "works in testing, dies in production" bug. Fix it so the function frees everything it allocates, then returns the total of all doubled values. The test measures free device memory before and after (each batch is 1 MiB, so the starter leaks 20 MiB).
```cuda starter
__global__ void double_k(const int *in, int *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = 2 * in[i];
}

long long process_batches(const int *h, int batches, int n) {
    long long total = 0;
    int *in, *out;
    cudaMalloc(&in, n * sizeof(int));
    for (int b = 0; b < batches; b++) {
        cudaMalloc(&out, n * sizeof(int));
        cudaMemcpy(in, h + (size_t)b * n, n * sizeof(int), cudaMemcpyHostToDevice);
        double_k<<<(n + 255) / 256, 256>>>(in, out, n);
        int *res = new int[n];
        cudaMemcpy(res, out, n * sizeof(int), cudaMemcpyDeviceToHost);
        for (int i = 0; i < n; i++) total += res[i];
    }
    return total;
}
```
```cuda solution
__global__ void double_k(const int *in, int *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = 2 * in[i];
}

long long process_batches(const int *h, int batches, int n) {
    long long total = 0;
    int *in, *out;
    cudaMalloc(&in, n * sizeof(int));
    cudaMalloc(&out, n * sizeof(int));
    int *res = new int[n];
    for (int b = 0; b < batches; b++) {
        cudaMemcpy(in, h + (size_t)b * n, n * sizeof(int), cudaMemcpyHostToDevice);
        double_k<<<(n + 255) / 256, 256>>>(in, out, n);
        cudaMemcpy(res, out, n * sizeof(int), cudaMemcpyDeviceToHost);
        for (int i = 0; i < n; i++) total += res[i];
    }
    delete[] res;
    cudaFree(in);
    cudaFree(out);
    return total;
}
```
```cuda tests
int main() {
    const int batches = 20, n = 1 << 18;
    int *h = new int[batches * n];
    for (int i = 0; i < batches * n; i++) h[i] = i % 100;
    size_t free0, free1, total;
    cudaMemGetInfo(&free0, &total);
    long long s = process_batches(h, batches, n);
    cudaMemGetInfo(&free1, &total);
    long long want = 0;
    for (int i = 0; i < batches * n; i++) want += 2 * (h[i]);
    CHECK_INT(s, want);
    long long leaked = (long long)free0 - (long long)free1;
    CHECK(leaked < (4LL << 20));                    // allow allocator granularity, not 20 leaked MiB
    delete[] h;
    return CM_DONE();
}
```
- **L1–L4** The kernel, given.
- **L9–L11** Allocate every buffer **once**, outside the loop: the device input and output, and the host result buffer. Allocation is expensive (`cudaMalloc` can take far longer than a small kernel), so hoisting it is also a speed-up.
- **L12–L17** The loop now only copies, launches and accumulates, reusing the same buffers. Note that the blocking `cudaMemcpy` back to the host also waits for the kernel.
- **L18–L20** Free everything, both host and device. The starter leaked one device buffer (and one host array) per batch. `compute-sanitizer --leak-check full` reports device leaks at exit, and watching `cudaMemGetInfo` over time shows them while the program runs.
:::

## Module project: a CUDA debugging toolkit

**Goal.** Build a small toolkit you'll reuse for the rest of the course, and use it to catch a real bug. It has five parts:

- `CUDA_CHECK` and a checked-launch macro that report the kernel name, file and line;
- a device-side **scanner** kernel that counts NaNs, infinities and values outside an expected range, and finds the index of the first offending element;
- a **comparison kernel** that computes the maximum absolute and relative error between a result and a reference on the GPU, without copying both arrays to the host;
- a **size-sweep harness** that runs a kernel across adversarial sizes and reports the first mismatch at each size;
- a demonstration of the harness on two versions of a 3-point smoothing kernel. The buggy version computes its neighbours with the wrong index at block boundaries, and the harness pinpoints exactly which sizes and indices fail.

:::answer Full solution with line-by-line explanation
```cuda
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

#define CUDA_CHECK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorName(e_), __FILE__, __LINE__, #call); exit(1); } } while (0)
#define LAUNCH(kernel, grid, block, ...) do { kernel<<<(grid), (block)>>>(__VA_ARGS__); \
    cudaError_t e_ = cudaGetLastError(); if (e_ != cudaSuccess) { \
    fprintf(stderr, "launch of %s failed at %s:%d: %s\n", #kernel, __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

struct ScanResult { int nan, inf, out_of_range, first_bad; };

__global__ void scan_values(const float *x, int n, float lo, float hi, ScanResult *r) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float v = x[i];
        bool bad = false;
        if (isnan(v)) { atomicAdd(&r->nan, 1); bad = true; }
        else if (isinf(v)) { atomicAdd(&r->inf, 1); bad = true; }
        else if (v < lo || v > hi) { atomicAdd(&r->out_of_range, 1); bad = true; }
        if (bad) atomicMin(&r->first_bad, i);
    }
}

struct ErrResult { float max_abs, max_rel; };

__global__ void compare(const float *got, const float *want, int n, ErrResult *r) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float a = fabsf(got[i] - want[i]);
        float rel = a / fmaxf(fabsf(want[i]), 1e-30f);
        atomicMax((int *)&r->max_abs, __float_as_int(a));
        atomicMax((int *)&r->max_rel, __float_as_int(rel));
    }
}

__global__ void smooth_ok(const float *x, float *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float l = x[i > 0 ? i - 1 : i], r = x[i < n - 1 ? i + 1 : i];
    y[i] = 0.25f * l + 0.5f * x[i] + 0.25f * r;
}

__global__ void smooth_buggy(const float *x, float *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int t = threadIdx.x;
    float l = x[t > 0 ? i - 1 : i];
    float r = x[i < n - 1 ? i + 1 : i];
    y[i] = 0.25f * l + 0.5f * x[i] + 0.25f * r;
}

void smooth_cpu(const std::vector<float> &x, std::vector<float> &y) {
    int n = (int)x.size();
    for (int i = 0; i < n; i++) {
        float l = x[i > 0 ? i - 1 : i], r = x[i < n - 1 ? i + 1 : i];
        y[i] = 0.25f * l + 0.5f * x[i] + 0.25f * r;
    }
}

typedef void (*Kernel)(const float *, float *, int);

int sweep(const char *name, Kernel k) {
    const int sizes[] = {1, 2, 31, 32, 33, 127, 128, 129, 1000, 4099};
    int failing = 0;
    printf("%s:\n", name);
    for (int n : sizes) {
        std::vector<float> h(n), ref(n);
        for (int i = 0; i < n; i++) h[i] = sinf(0.37f * i) + 0.01f * (i % 7);
        smooth_cpu(h, ref);
        float *dx, *dy, *dref;
        ErrResult *er;
        ScanResult *sr;
        CUDA_CHECK(cudaMalloc(&dx, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dy, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dref, n * sizeof(float)));
        CUDA_CHECK(cudaMallocManaged(&er, sizeof(ErrResult)));
        CUDA_CHECK(cudaMallocManaged(&sr, sizeof(ScanResult)));
        CUDA_CHECK(cudaMemcpy(dx, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dref, ref.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        LAUNCH(k, (n + 127) / 128, 128, dx, dy, n);
        *er = ErrResult{0.0f, 0.0f};
        *sr = ScanResult{0, 0, 0, n};
        LAUNCH(compare, 32, 128, dy, dref, n, er);
        LAUNCH(scan_values, 32, 128, dy, n, -1.5f, 1.5f, sr);
        CUDA_CHECK(cudaDeviceSynchronize());
        bool ok = er->max_abs <= 1e-5f && sr->first_bad == n;
        if (!ok) {
            failing++;
            std::vector<float> y(n);
            CUDA_CHECK(cudaMemcpy(y.data(), dy, n * sizeof(float), cudaMemcpyDeviceToHost));
            int first = 0;
            while (first < n && fabsf(y[first] - ref[first]) <= 1e-5f) first++;
            printf("  n = %4d  FAIL  max abs error %.3g, first wrong index %d (thread %d of block %d)\n",
                   n, er->max_abs, first, first % 128, first / 128);
        } else {
            printf("  n = %4d  ok\n", n);
        }
        cudaFree(dx); cudaFree(dy); cudaFree(dref); cudaFree(er); cudaFree(sr);
    }
    return failing;
}

int main() {
    int a = sweep("smooth_ok", smooth_ok);
    int b = sweep("smooth_buggy", smooth_buggy);
    printf("smooth_ok fails at %d sizes; smooth_buggy fails at %d sizes\n", a, b);
    return a == 0 && b > 0 ? 0 : 1;
}
```
- **L1–L4** Headers.
- **L6–L7** `CUDA_CHECK` from §4.1, compact.
- **L8–L10** A launch macro that checks the launch immediately and names the kernel in its message. `__VA_ARGS__` forwards the kernel's arguments.
- **L12–L23** The scanner: a grid-stride loop that classifies each value as NaN, infinite or out of range, counts each kind with `atomicAdd`, and tracks the first offending index with `atomicMin`. The result lives in a struct of counters.
- **L25–L34** A comparison done entirely on the GPU. Floats can't be maxed atomically, but non-negative IEEE floats compare like their bit patterns interpreted as integers, so `atomicMax` on `__float_as_int` works. This is a standard trick, and Module 9 explains it. Keeping the comparison on the device avoids copying both arrays back just to check them.
- **L36–L41** The correct 3-point smoother with clamped edges: the neighbour index is clamped at 0 and n−1.
- **L43–L50** The buggy version tests `threadIdx.x > 0` instead of `i > 0`. Inside block 0 that's equivalent, but thread 0 of **every other block** wrongly uses itself as its left neighbour. That's a classic mix-up of local and global indices.
- **L52–L58** The CPU reference.
- **L60** A function-pointer type, so the harness can test any kernel with this signature.
- **L62–L101** The sweep: for each adversarial size, build input, compute the reference, run the kernel, then compare and scan on the GPU. Each kernel is launched through the checked macro and the whole thing synchronised once. On failure, copy the result back and locate the first wrong index, reported as (thread, block), which immediately points at block boundaries.
- **L103–L108** Run both kernels. The program succeeds only if the good kernel passes everywhere *and* the buggy one is caught, so the harness itself is tested.

Output:

```text
smooth_ok:
  n =    1  ok
  n =    2  ok
  n =   31  ok
  n =   32  ok
  n =   33  ok
  n =  127  ok
  n =  128  ok
  n =  129  ok
  n = 1000  ok
  n = 4099  ok
smooth_buggy:
  n =    1  ok
  n =    2  ok
  n =   31  ok
  n =   32  ok
  n =   33  ok
  n =  127  ok
  n =  128  ok
  n =  129  FAIL  max abs error 0.0894, first wrong index 128 (thread 0 of block 1)
  n = 1000  FAIL  max abs error 0.0907, first wrong index 128 (thread 0 of block 1)
  n = 4099  FAIL  max abs error 0.107, first wrong index 128 (thread 0 of block 1)
smooth_ok fails at 0 sizes; smooth_buggy fails at 3 sizes
```

The buggy kernel passes every size up to 128, where there is only one block. A test suite that used only small sizes would have declared it correct. The failures all sit at multiples of 128, thread 0 of a block, which identifies the bug at a glance.
:::
