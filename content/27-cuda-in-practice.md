---
title: "CUDA in Practice: Builds, Tools, Testing and Portability"
part: Part VI · Applications and Practice
focus: ★★★ Core
time: 9 h
summary: Turning kernels into maintainable software. How nvcc compiles (host and device passes, PTX, SASS, fat binaries) and how `-arch`, `-code` and `-gencode` decide which GPUs a binary runs on; driver and runtime version compatibility; reading PTX and SASS with cuobjdump and nvdisasm; CMake for CUDA projects; testing GPU code (CPU references, tolerances, edge cases, compute-sanitizer, CI); robust code organisation with RAII and checked errors; portability to AMD and others through HIP and higher-level models; and where to go next. Project: a small production-style toolkit (checked errors, move-only device buffers, occupancy-based launch sizing) with its own unit-test runner, run on the T4.
---

The previous 26 modules were about making kernels correct and fast. This one is about everything around them: building for the right GPUs, knowing what the compiler produced, testing, structuring code so it stays correct as it grows, and running on hardware that isn't NVIDIA's.

## 27.1 How nvcc compiles

A `.cu` file contains host and device code. `nvcc` splits it:

1. The **device** code is compiled for each requested virtual architecture into **PTX** (a stable, documented virtual instruction set), and then by `ptxas` into **SASS**, the real machine code of a specific GPU generation.
2. The **host** code (with `<<<>>>` replaced by runtime calls) goes to the host compiler (g++, clang, MSVC).
3. The results are bundled into a **fat binary** embedded in the executable, which can hold SASS for several GPUs plus PTX.

At run time the driver picks the SASS matching the GPU; if there is none, it **JIT-compiles** embedded PTX for the GPU (slow on first run, cached afterwards). Compatibility rules:

- SASS for compute capability X.y runs on X.z with z ≥ y (same major version), not on other major versions.
- PTX for compute capability X.y can be JIT-compiled for any GPU with capability ≥ X.y, including future ones.

The flags:

| Flag | Meaning |
|---|---|
| `-arch=sm_75` | shorthand: SASS for sm_75 plus PTX for compute_75 (what this course's runner uses) |
| `-gencode arch=compute_80,code=sm_80` | one virtual → real pair; repeat for each target |
| `-gencode arch=compute_90,code=compute_90` | embed PTX only, for forward compatibility |
| `-arch=native` / `-arch=all-major` | the GPUs in this machine / every major architecture |

A typical release build lists SASS for every GPU generation you support plus PTX for the newest. Too many targets mean long compile times and big binaries.

**Versions.** The **driver** (installed with the GPU driver, `cudaDriverGetVersion`) must be at least as new as the **runtime/toolkit** the program was built with (`cudaRuntimeGetVersion`), with *minor-version compatibility* allowing, for example, a 12.9 runtime on any 12.x driver for most features. The project's T4 shows driver 13.0 with a 12.9 runtime: an older toolkit on a newer driver is always fine.

**Inspecting the output.** `nvcc -ptx` (or the PTX button in this course's code blocks) shows PTX; `cuobjdump -sass app` and `nvdisasm` show SASS; `-Xptxas -v` prints registers, shared memory and spills per kernel (Module 10); `cuobjdump -lelf` lists which architectures a binary contains. Reading SASS for a hot loop is the definitive way to check whether loads are vectorised, loops unrolled or registers spilled.

:::quiz single
A program was compiled with `-gencode arch=compute_70,code=sm_70` only. What happens on an sm_80 (Ampere) GPU?
- [ ] The driver JIT-compiles the embedded PTX
- [x] It fails to launch kernels: there is no SASS for sm_8x and no PTX to JIT-compile
- [ ] It runs the sm_70 SASS unchanged
- [ ] It runs on the CPU
> SASS is only compatible within a major version; with no PTX there's nothing to JIT.
:::

:::quiz multi
Which statements about PTX and SASS are true?
- [x] PTX is a virtual ISA that can be JIT-compiled for newer GPUs
- [x] SASS is the actual machine code for a specific GPU generation
- [x] `ptxas` turns PTX into SASS
- [ ] SASS for sm_75 runs on sm_90
> PTX gives forward compatibility; SASS gives fast startup and exact control.
:::

## 27.2 Building with CMake

CMake treats CUDA as a first-class language:

```cmake
cmake_minimum_required(VERSION 3.24)
project(nbody LANGUAGES CXX CUDA)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 75 80 90)        # SASS for each, PTX for the last ("90-virtual" for PTX only)
find_package(CUDAToolkit REQUIRED)            # imported targets CUDA::cudart, CUDA::cublas, ...

add_library(physics STATIC forces.cu integrate.cu)
set_target_properties(physics PROPERTIES CUDA_SEPARABLE_COMPILATION ON)   # -rdc: device calls across files
target_compile_options(physics PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -lineinfo>)

add_executable(nbody main.cpp)
target_link_libraries(nbody PRIVATE physics CUDA::cublas)

enable_testing()
add_executable(physics_tests tests.cu)
target_link_libraries(physics_tests PRIVATE physics)
add_test(NAME physics_tests COMMAND physics_tests)
```

Keep host-only code in `.cpp` files compiled by the host compiler, and include CUDA headers only where needed: compile times stay down, and the host code can be built and tested without a GPU.

## 27.3 Testing GPU code

GPU bugs are often silent: a race that only shows on another GPU, an off-by-one that reads padding, a missing synchronisation that works at today's clock speed. Defences:

- **CPU reference implementations** for every kernel, in double precision where it helps, compared with a **tolerance** derived from the expected error (Module 23), never exact equality for floating point unless the operation order is identical.
- **Awkward sizes**: 0, 1, one less and one more than the block size, primes, sizes that don't fill the last tile, sizes over 2³¹ elements for 64-bit indexing.
- **compute-sanitizer** in CI: `memcheck` (out-of-bounds and misaligned accesses, leaks with `--leak-check full`), `racecheck` (shared-memory races), `synccheck` (illegal barriers), `initcheck` (reads of uninitialised device memory). Run the test suite under each; they're slow but catch what tests miss.
- **Determinism tests**: run twice and compare bitwise where the algorithm should be deterministic.
- **Hardware variety**: GPU CI runners (self-hosted or cloud) with at least two architectures, since warp-size assumptions, independent thread scheduling (Volta+) and memory-model subtleties differ.

The emulator behind this course's exercises does something similar in spirit: it runs your kernels on the CPU with deterministic thread scheduling, so a test failure always reproduces.

:::quiz multi
Which belong in a GPU kernel's test suite?
- [x] n = 0, n = 1 and n not a multiple of the block size
- [x] Comparison with a CPU reference within a tolerance
- [x] A run under `compute-sanitizer --tool racecheck`
- [ ] Exact equality with the CPU result for floating-point reductions
> Reduction order differs, so results differ in the last bits.
:::

## 27.4 Structure and robustness

- **Check every CUDA call**, with file and line, and decide on one policy: return codes or exceptions. Check launches with `cudaGetLastError()` (configuration errors) and, in debug builds, synchronise to catch execution errors close to their source.
- **Own resources with RAII**: device buffers, streams, events, graphs, cuBLAS handles, in classes whose destructors release them, which are **move-only** (copying a raw device pointer leads to double frees).
- **Pass streams explicitly** to every function that launches work, so callers control concurrency.
- **Separate policy from mechanism**: a kernel takes pointers and sizes; host wrappers choose launch configurations (from the occupancy API, not hard-coded numbers) and check arguments.
- **Keep device code in headers templated and small**; put `__host__ __device__` utility functions where both sides can test them.
- **Document assumptions** in code: alignment, contiguity, maximum sizes, which stream.

:::exercise A move-only device buffer
Complete the move constructor and move assignment of `DeviceBuffer`, which owns a `cudaMalloc` allocation and frees it in its destructor. After a move, the source must own nothing, so every allocation is freed **exactly once**.
```cuda starter
class DeviceBuffer {
    float *p_ = nullptr;
    size_t n_ = 0;
public:
    explicit DeviceBuffer(size_t n) : n_(n) { cudaMalloc(&p_, n * sizeof(float)); }
    ~DeviceBuffer() { if (p_) cudaFree(p_); }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    DeviceBuffer(DeviceBuffer &&o) noexcept : p_(o.p_), n_(o.n_) {}
    DeviceBuffer &operator=(DeviceBuffer &&o) noexcept {
        p_ = o.p_;
        n_ = o.n_;
        return *this;
    }
    float *data() const { return p_; }
    size_t size() const { return n_; }
};
```
```cuda solution
class DeviceBuffer {
    float *p_ = nullptr;
    size_t n_ = 0;
public:
    explicit DeviceBuffer(size_t n) : n_(n) { cudaMalloc(&p_, n * sizeof(float)); }
    ~DeviceBuffer() { if (p_) cudaFree(p_); }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    DeviceBuffer(DeviceBuffer &&o) noexcept : p_(o.p_), n_(o.n_) { o.p_ = nullptr; o.n_ = 0; }
    DeviceBuffer &operator=(DeviceBuffer &&o) noexcept {
        if (this != &o) {
            if (p_) cudaFree(p_);
            p_ = o.p_; n_ = o.n_;
            o.p_ = nullptr; o.n_ = 0;
        }
        return *this;
    }
    float *data() const { return p_; }
    size_t size() const { return n_; }
};
```
```cuda tests
#include <utility>
int main() {
    size_t free0, free1, total;
    cudaMemGetInfo(&free0, &total);
    {
        DeviceBuffer a(1 << 20);
        DeviceBuffer b = std::move(a);               // move construction
        CHECK_INT(a.data() == nullptr, 1);
        CHECK_INT((int)b.size(), 1 << 20);
        DeviceBuffer c(1000);
        c = std::move(b);                            // move assignment: c's old buffer must be freed
        CHECK_INT((int)c.size(), 1 << 20);
        CHECK_INT(b.data() == nullptr, 1);
        c = std::move(c);                            // self-move must be harmless
        CHECK_INT((int)c.size(), 1 << 20);
    }
    CHECK_CUDA(cudaGetLastError());                  // a double free would report cudaErrorInvalidValue
    cudaMemGetInfo(&free1, &total);
    CHECK_INT(free1 == free0, 1);                    // and nothing leaked
    return CM_DONE();
}
```
- **L2–L3** The owned allocation and its length.
- **L5–L6** Acquire in the constructor, release in the destructor.
- **L7–L8** Copying is forbidden: two objects owning one pointer would both free it.
- **L9** The move constructor takes the pointer **and empties the source**. The starter copied the pointer but left it in the source, so both destructors freed it (a double free, reported as `cudaErrorInvalidValue`).
- **L10–L17** Move assignment: ignore self-assignment, free what this object already owns (the starter leaked it), take the other object's allocation and empty it.
:::

:::exercise Launch configuration for any size
Write `int grid_size(size_t n, int block, int max_blocks)` returning the number of blocks to launch a grid-stride kernel over n elements: enough to cover n (rounding up), but no more than `max_blocks`, and **at least 1** (a zero-block launch is an error, while a grid-stride kernel with n = 0 simply does nothing).
```cuda starter
int grid_size(size_t n, int block, int max_blocks) {
    int g = (int)(n / block);
    return g < max_blocks ? g : max_blocks;
}
```
```cuda solution
int grid_size(size_t n, int block, int max_blocks) {
    size_t g = (n + block - 1) / block;
    if (g > (size_t)max_blocks) g = max_blocks;
    return g < 1 ? 1 : (int)g;
}
```
```cuda tests
int main() {
    CHECK_INT(grid_size(0, 256, 160), 1);
    CHECK_INT(grid_size(1, 256, 160), 1);
    CHECK_INT(grid_size(256, 256, 160), 1);
    CHECK_INT(grid_size(257, 256, 160), 2);
    CHECK_INT(grid_size(1000000, 256, 160), 160);
    CHECK_INT(grid_size(10000000000ull, 256, 160), 160);       // more than 2^32 elements
    CHECK_INT(grid_size(40000, 256, 1 << 30), 157);
    return CM_DONE();
}
```
- **L2** Round up in `size_t`, so huge n doesn't overflow an `int`. The starter rounded down (n = 257 got one block, so with a non-grid-stride kernel the last element would be skipped; n < 256 got zero blocks, an invalid launch) and converted 10¹⁰/256 to `int` before capping.
- **L3** Cap at the number of blocks that can usefully be resident (typically SMs × blocks per SM from the occupancy API); a grid-stride loop covers the rest.
- **L4** Never return 0.
:::

:::exercise Catching both kinds of launch error
Write `cudaError_t launch_checked(float *x, int n, int block)` that launches `fill<<<(n + block - 1) / block, block>>>(x, n)` and returns the **first** error, whether it's a launch error (such as an invalid configuration, reported by `cudaGetLastError`) or an error during execution (reported when synchronising), or `cudaSuccess`.
```cuda starter
__global__ void fill(float *x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = 1.0f;
}

cudaError_t launch_checked(float *x, int n, int block) {
    fill<<<(n + block - 1) / block, block>>>(x, n);
    return cudaDeviceSynchronize();
}
```
```cuda solution
__global__ void fill(float *x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = 1.0f;
}

cudaError_t launch_checked(float *x, int n, int block) {
    fill<<<(n + block - 1) / block, block>>>(x, n);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    return cudaDeviceSynchronize();
}
```
```cuda tests
int main() {
    float *x;
    cudaMallocManaged(&x, 1000 * sizeof(float));
    CHECK_INT(launch_checked(x, 1000, 256), cudaSuccess);
    CHECK_DBL(x[999], 1.0, 0);
    CHECK_INT(launch_checked(x, 1000, 2048), cudaErrorInvalidConfiguration);   // too many threads per block
    CHECK_INT(cudaGetLastError(), cudaSuccess);                                // and the error was consumed
    return CM_DONE();
}
```
- **L1–L4** A trivial kernel.
- **L7** The launch itself returns nothing.
- **L8–L9** Configuration errors (too many threads, too much shared memory, zero blocks) are detected at launch and reported by `cudaGetLastError()`, which also clears them. They are **not** returned by `cudaDeviceSynchronize()`, since the kernel never ran: the starter returned success for a launch with 2048 threads per block, and the error stayed pending to confuse some later, unrelated check.
- **L10** Errors during execution (illegal addresses, assertions) appear when synchronising.
:::

## 27.5 Portability

CUDA runs only on NVIDIA GPUs. Options for other hardware:

- **HIP** (AMD ROCm): a near one-to-one copy of the CUDA runtime API (`hipMalloc`, `hipLaunchKernelGGL` or `<<<>>>`, `__syncthreads`, `__shfl_down`). `hipify-perl`/`hipify-clang` translate CUDA source mechanically, and HIP code can also compile back to CUDA. Watch for **warp size**: AMD wavefronts are 64 lanes on most data-centre GPUs, so code that hard-codes 32 (shuffles with `0xffffffff` masks, warp-level reductions) needs `warpSize` and 64-bit masks. Libraries map to rocBLAS/hipBLAS, rocFFT, rocPRIM/hipCUB, rocThrust.
- **SYCL** (Intel oneAPI, AdaptiveCpp): standard C++ with queues and kernels as lambdas; runs on Intel, NVIDIA and AMD GPUs.
- **Kokkos**, **RAJA**: C++ performance-portability layers used by many national-laboratory codes, with CUDA, HIP, SYCL and OpenMP back ends.
- **OpenMP target offload** and **OpenACC**: directives on loops (`#pragma omp target teams distribute parallel for`), the lowest-effort route for existing Fortran and C++ codes.
- **Standard parallelism**: `std::transform(std::execution::par_unseq, ...)` compiled with `nvc++ -stdpar` offloads standard algorithms to the GPU, and Fortran's `do concurrent` likewise.

Everything in this course (memory hierarchy, coalescing, occupancy, latency hiding, the parallel algorithms) transfers unchanged; only the syntax differs.

:::quiz single
What is the most common source of bugs when porting CUDA warp-level code to AMD GPUs with HIP?
- [ ] HIP has no shared memory
- [x] Assuming 32 threads per warp: AMD data-centre GPUs use 64-wide wavefronts, so hard-coded masks, shuffle loops and lane arithmetic break
- [ ] HIP doesn't support atomics
- [ ] HIP kernels can't use templates
> Use `warpSize` and avoid hard-coded 32-bit lane masks.
:::

## 27.6 Where to go next

- The **CUDA C++ Programming Guide** and **Best Practices Guide** (docs.nvidia.com/cuda), the **PTX ISA** reference, and the **Nsight Compute** kernel profiling guide.
- **CUTLASS** and **CCCL** (Thrust, CUB, libcu++) source code: the best-engineered CUDA C++ there is.
- NVIDIA GTC talks on new architecture features (asynchronous copies, TMA, clusters, FP8).
- *Programming Massively Parallel Processors* (Hwu, Kirk, El Hajj) for algorithms in more depth.
- Reading the kernels of projects you use (PyTorch, llama.cpp, GROMACS, LAMMPS) and profiling them on your own GPU.

## Module project: a small production toolkit

**Goal.** Package the habits of this module into one program that runs on the T4:

- a `CUDA_CHECK` macro turning any failed CUDA call into an exception carrying the file, line, call and error text, and a `LAUNCH_CHECK` for kernel launches;
- a move-only `DeviceBuffer<T>` that can't leak or double-free, with upload and download;
- a grid-size helper using the occupancy API;
- a minimal self-registering test framework, with tests for awkward sizes (including 0), accuracy of a reduction, absence of leaks, and error reporting;
- a startup report of device, driver and runtime versions and the compiled kernel's attributes.

It's a GPU program: open it in the playground and press Run.

:::answer Full solution with line-by-line explanation
```cuda gpu
#include <cstdio>
#include <cmath>
#include <vector>
#include <string>
#include <stdexcept>
#include <functional>
#include <utility>

// ---------- error handling: every CUDA call checked, failures become exceptions with location ----------
struct CudaError : std::runtime_error { using std::runtime_error::runtime_error; };
inline void check(cudaError_t e, const char *what, const char *file, int line) {
    if (e != cudaSuccess)
        throw CudaError(std::string(file) + ":" + std::to_string(line) + ": " + what + ": " + cudaGetErrorString(e));
}
#define CUDA_CHECK(x) check((x), #x, __FILE__, __LINE__)
#define LAUNCH_CHECK() do { CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize()); } while (0)

// ---------- RAII device memory: no leaks, no double frees, move-only ----------
template <typename T>
class DeviceBuffer {
    T *p_ = nullptr;
    size_t n_ = 0;
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t n) : n_(n) { if (n) CUDA_CHECK(cudaMalloc(&p_, n * sizeof(T))); }
    DeviceBuffer(const std::vector<T> &h) : DeviceBuffer(h.size()) { upload(h); }
    ~DeviceBuffer() { if (p_) cudaFree(p_); }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    DeviceBuffer(DeviceBuffer &&o) noexcept : p_(std::exchange(o.p_, nullptr)), n_(std::exchange(o.n_, 0)) {}
    DeviceBuffer &operator=(DeviceBuffer &&o) noexcept {
        if (this != &o) { if (p_) cudaFree(p_); p_ = std::exchange(o.p_, nullptr); n_ = std::exchange(o.n_, 0); }
        return *this;
    }
    T *data() const { return p_; }
    size_t size() const { return n_; }
    void upload(const std::vector<T> &h) { CUDA_CHECK(cudaMemcpy(p_, h.data(), n_ * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> download() const {
        std::vector<T> h(n_);
        if (n_) CUDA_CHECK(cudaMemcpy(h.data(), p_, n_ * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
};

// ---------- kernels with explicit edge-case handling ----------
__global__ void saxpy(size_t n, float a, const float *x, float *y) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        y[i] = a * x[i] + y[i];
}

__global__ void sum_kernel(const float *x, size_t n, double *out) {
    __shared__ double s[256];
    double v = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) v += x[i];
    s[threadIdx.x] = v;
    __syncthreads();
    for (int k = 128; k > 0; k /= 2) {
        if (threadIdx.x < k) s[threadIdx.x] += s[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(out, s[0]);
}

int grid_for(size_t n, int block) {
    int dev, sms, per_sm;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, saxpy, block, 0));
    size_t needed = (n + block - 1) / block;
    return (int)std::max<size_t>(1, std::min<size_t>(needed, (size_t)sms * per_sm));
}

double gpu_sum(const DeviceBuffer<float> &x) {
    DeviceBuffer<double> acc(1);
    CUDA_CHECK(cudaMemset(acc.data(), 0, sizeof(double)));
    sum_kernel<<<grid_for(x.size(), 256), 256>>>(x.data(), x.size(), acc.data());
    LAUNCH_CHECK();
    return acc.download()[0];
}

// ---------- a tiny test framework ----------
struct Test { const char *name; std::function<void()> body; };
std::vector<Test> &registry() { static std::vector<Test> r; return r; }
struct Register { Register(const char *n, std::function<void()> f) { registry().push_back({n, f}); } };
#define TEST(name) void name(); Register reg_##name(#name, name); void name()
#define EXPECT(cond) do { if (!(cond)) throw std::runtime_error(std::string("expectation failed: ") + #cond); } while (0)

TEST(saxpy_matches_cpu_for_awkward_sizes) {
    for (size_t n : {0ul, 1ul, 255ul, 256ul, 257ul, 1000003ul}) {
        std::vector<float> hx(n), hy(n);
        for (size_t i = 0; i < n; i++) { hx[i] = (float)(i % 13); hy[i] = (float)(i % 7); }
        DeviceBuffer<float> x(hx), y(hy);
        saxpy<<<grid_for(n, 256), 256>>>(n, 2.0f, x.data(), y.data());
        LAUNCH_CHECK();
        auto out = y.download();
        for (size_t i = 0; i < n; i++) EXPECT(out[i] == 2.0f * hx[i] + hy[i]);
    }
}

TEST(sum_is_accurate) {
    const size_t n = 1 << 24;
    std::vector<float> h(n);
    for (size_t i = 0; i < n; i++) h[i] = (i % 2) ? 0.1f : 0.3f;
    double expect = (n / 2) * ((double)0.1f + (double)0.3f);
    EXPECT(std::fabs(gpu_sum(DeviceBuffer<float>(h)) - expect) < 1e-6 * expect);
}

TEST(buffers_do_not_leak) {
    size_t free0, free1, total;
    CUDA_CHECK(cudaMemGetInfo(&free0, &total));
    for (int k = 0; k < 100; k++) {
        DeviceBuffer<float> a(1 << 20);
        DeviceBuffer<float> b = std::move(a);
        EXPECT(a.data() == nullptr && b.size() == (1u << 20));
    }
    CUDA_CHECK(cudaMemGetInfo(&free1, &total));
    EXPECT(free1 >= free0);
}

TEST(errors_are_reported) {
    bool caught = false;
    try {
        saxpy<<<1, 2048>>>(0, 1.0f, nullptr, nullptr);       // too many threads per block
        LAUNCH_CHECK();
    } catch (const CudaError &e) {
        caught = std::string(e.what()).find("invalid configuration") != std::string::npos;
    }
    EXPECT(caught);
}

int main() {
    int drv, rt, dev;
    cudaDeviceProp prop;
    cudaFuncAttributes fa;
    CUDA_CHECK(cudaDriverGetVersion(&drv));
    CUDA_CHECK(cudaRuntimeGetVersion(&rt));
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaFuncGetAttributes(&fa, saxpy));
    printf("%s (sm_%d%d), driver %d.%d, runtime %d.%d\n", prop.name, prop.major, prop.minor, drv / 1000,
           drv % 1000 / 10, rt / 1000, rt % 1000 / 10);
    printf("saxpy: %d registers, binary sm_%d, PTX %d, grid for 1M elements: %d blocks\n", fa.numRegs,
           fa.binaryVersion, fa.ptxVersion, grid_for(1 << 20, 256));
    int failed = 0;
    for (auto &t : registry()) {
        try {
            t.body();
            printf("[ PASS ] %s\n", t.name);
        } catch (const std::exception &e) {
            printf("[ FAIL ] %s: %s\n", t.name, e.what());
            failed++;
        }
    }
    printf("%d/%zu tests passed\n", (int)registry().size() - failed, registry().size());
    return failed ? 1 : 0;
}
```
- **L1–L7** Headers.
- **L10–L16** Errors: `check` throws a `CudaError` describing what failed and where; `CUDA_CHECK` passes the call's text and location; `LAUNCH_CHECK` checks both launch errors and execution errors after a kernel.
- **L19–L43** `DeviceBuffer<T>`: allocates in its constructor (nothing for size 0), frees in its destructor, can't be copied, and moves by stealing the pointer and leaving the source empty (as in the exercise). `std::exchange` sets the source to null and returns the old value in one step.
- **L46–L49** A grid-stride SAXPY with `size_t` indices, correct for any n including 0.
- **L51–L62** A grid-stride sum with a double accumulator per thread, a shared-memory tree, and one double atomic per block.
- **L64–L71** The grid size: enough blocks for n but no more than can be co-resident (SMs × blocks per SM from the occupancy API), and at least one, as in the exercise.
- **L73–L79** A checked host wrapper around the sum kernel; the accumulator is an RAII buffer too.
- **L82–L86** The test framework in five lines: a global registry of named test functions, a `TEST` macro that defines a function and registers it at static-initialisation time, and `EXPECT`, which throws on failure.
- **L88–L98** SAXPY against the CPU for sizes 0, 1, 255, 256, 257 and 1 000 003, compared exactly: the operands are small integers, so every result is exact whether or not the multiply and add are fused into an FMA.
- **L100–L106** The sum of 16 M floats within 10⁻⁶ relative error of the exact value.
- **L108–L118** 100 allocate–move–destroy cycles must leave free memory unchanged.
- **L120–L129** A launch with 2048 threads per block must be reported as an invalid configuration through the exception.
- **L131–L143** Report device, versions (encoded as 1000 × major + 10 × minor) and the kernel's register count and compiled architectures.
- **L144–L155** Run every registered test, catching failures so one failing test doesn't stop the others, and return a non-zero exit code if any failed (so CI notices).

Output (Tesla T4):

```text
Tesla T4 (sm_75), driver 13.0, runtime 12.9
saxpy: 10 registers, binary sm_75, PTX 75, grid for 1M elements: 160 blocks
[ PASS ] saxpy_matches_cpu_for_awkward_sizes
[ PASS ] sum_is_accurate
[ PASS ] buffers_do_not_leak
[ PASS ] errors_are_reported
4/4 tests passed
```

The driver (13.0) is newer than the runtime the program was built with (12.9), which is always allowed. The kernel was compiled to SASS for sm_75 (matching the T4, so no JIT) with PTX 7.5 embedded. The grid for a million elements is capped at 160 blocks: 40 SMs × 4 co-resident 256-thread blocks, the most the T4 can run at once, with the grid-stride loop covering the rest. All four tests pass, including the one that deliberately provokes an error and checks it's reported correctly, which is a test of the error handling itself.

**Extensions.** (1) Add a `Stream` and an `Event` RAII class and give every function a stream parameter. (2) Make the tests run under `compute-sanitizer` on your machine and add a deliberately out-of-bounds test to see memcheck catch it. (3) Write a CMake project for this toolkit with a library target, a test executable and `ctest`. (4) Port it to HIP with `hipify-perl` and note what changed.
:::
