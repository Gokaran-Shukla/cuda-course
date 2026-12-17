---
title: Modern C++ for CUDA
part: Part I · Foundations
focus: ★★☆ Intermediate
time: 10 h
summary: CUDA is C++, and the abstractions of modern C++ make GPU code shorter and safer at no run-time cost. Which C++ features work in device code and which don't; __host__ __device__ functions shared between CPU and GPU; kernel templates and compile-time parameters; functors and extended __device__ lambdas for generic algorithms; structs and classes on the device and how kernel arguments are passed; and RAII wrappers that make leaks and double frees impossible. Project: a mini Thrust-like library - an RAII device_vector, generic transform, reduce and transform_reduce kernels, and an expression of a statistics pipeline in a few lines.
---

Writing every kernel from scratch with raw pointers, as in the first modules, gets tedious and error-prone. NVIDIA's own libraries (Thrust, CUB, CUTLASS) are built from C++ templates, functors and lambdas. This module teaches the C++ that makes those libraries possible, and has you build a tiny one yourself.

## 5.1 C++ in device code

nvcc compiles C++17 (C++20 with `-std=c++20`) on both sides. Device code supports most of the core language:

| Works in device code | Doesn't work in device code |
|---|---|
| classes, structs, inheritance, operator overloading | exceptions (`throw`, `try`) |
| templates, `constexpr`, `auto`, `if constexpr` | RTTI (`dynamic_cast`, `typeid`) |
| lambdas (with `__device__` annotation, see §5.3) | most of the standard library: `std::vector`, `std::string`, `std::map`, iostreams |
| references, `static_assert`, `<type_traits>` | calling ordinary host functions |
| `printf`, `malloc`/`new` (device heap, slow) | taking the address of a `__device__` function from host code |
| virtual functions, if the object is created on the device | virtual calls on objects created on the host |

The rule underneath: device code can call only functions compiled for the device. Annotate a function with `__device__` (GPU only) or `__host__ __device__` (compiled twice, usable from both sides). `constexpr` functions such as `std::min` can be called in device code if you compile with `--expt-relaxed-constexpr`; to stay portable, CUDA's own `min`, `max`, `fminf`, `sqrtf` and friends are always available.

```cuda
#include <cstdio>

struct Vec3 {
    float x, y, z;
    __host__ __device__ Vec3 operator+(Vec3 o) const { return {x + o.x, y + o.y, z + o.z}; }
    __host__ __device__ Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    __host__ __device__ float dot(Vec3 o) const { return x * o.x + y * o.y + z * o.z; }
};

__host__ __device__ float kinetic_energy(Vec3 v, float m) { return 0.5f * m * v.dot(v); }

__global__ void energies(const Vec3 *v, float *e, int n, float m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) e[i] = kinetic_energy(v[i] * 2.0f, m);       // same function the CPU uses
}

int main() {
    const int n = 4;
    Vec3 *v; float *e;
    cudaMallocManaged(&v, n * sizeof(Vec3));
    cudaMallocManaged(&e, n * sizeof(float));
    for (int i = 0; i < n; i++) v[i] = Vec3{1.0f * i, 0.0f, 1.0f};
    energies<<<1, 32>>>(v, e, n, 2.0f);
    cudaDeviceSynchronize();
    for (int i = 0; i < n; i++)
        printf("GPU %.1f   CPU %.1f\n", e[i], kinetic_energy(v[i] * 2.0f, 2.0f));
    cudaFree(v); cudaFree(e);
}
```

Sharing one implementation between the CPU reference and the GPU kernel is the single best way to keep them consistent.

:::quiz single
Which of these can you use inside a `__global__` function?
- [ ] `std::vector<float>`
- [ ] `throw std::runtime_error("bad")`
- [x] A struct with `__host__ __device__` member functions
- [ ] `std::cout`
> Standard containers, exceptions and iostreams are host-only.
:::

:::quiz multi
What does `__host__ __device__` on a function do?
- [x] Compiles it for both the CPU and the GPU
- [x] Lets the same code serve as a CPU reference and inside kernels
- [ ] Makes it run on both processors at once
- [ ] Turns it into a kernel that can be launched with `<<< >>>`
> It produces two separate compiled versions; each side calls its own.
:::

:::exercise One function, two processors
Write `__host__ __device__ float smoothstep(float e0, float e1, float x)`: clamp `t = (x − e0)/(e1 − e0)` into `[0, 1]` and return `t²(3 − 2t)`. Then write a kernel `smooth_all(const float *x, float *y, int n, float e0, float e1)` that applies it to every element. The test compares GPU results with the very same function called on the CPU.
```cuda starter
float smoothstep(float e0, float e1, float x) {
    float t = (x - e0) / (e1 - e0);
    return t * t * (3.0f - 2.0f * t);
}

__global__ void smooth_all(const float *x, float *y, int n, float e0, float e1) {
}
```
```cuda solution
__host__ __device__ float smoothstep(float e0, float e1, float x) {
    float t = (x - e0) / (e1 - e0);
    t = fminf(fmaxf(t, 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

__global__ void smooth_all(const float *x, float *y, int n, float e0, float e1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = smoothstep(e0, e1, x[i]);
}
```
```cuda tests
int main() {
    CHECK_DBL(smoothstep(0, 1, -3), 0, 0);
    CHECK_DBL(smoothstep(0, 1, 7), 1, 0);
    CHECK_DBL(smoothstep(0, 2, 1), 0.5, 1e-7);
    const int n = 1000;
    float *x, *y;
    cudaMallocManaged(&x, n * sizeof(float));
    cudaMallocManaged(&y, n * sizeof(float));
    for (int i = 0; i < n; i++) x[i] = -1.0f + 0.004f * i;
    smooth_all<<<(n + 255) / 256, 256>>>(x, y, n, 0.0f, 1.0f);
    CHECK_CUDA(cudaDeviceSynchronize());
    int bad = 0;
    for (int i = 0; i < n; i++) bad += fabsf(y[i] - smoothstep(0.0f, 1.0f, x[i])) > 1e-6f;
    CHECK_INT(bad, 0);
    CHECK_DBL(y[0], 0, 0);
    CHECK_DBL(y[999], 1, 0);
    cudaFree(x); cudaFree(y);
    return CM_DONE();
}
```
- **L1** `__host__ __device__` compiles the function for both processors. Without it, the starter's plain function is host-only, and calling it from a kernel would be a compile error.
- **L2–L4** Normalise, clamp with the CUDA math functions `fminf`/`fmaxf` (available on both sides), then evaluate the cubic. The starter forgot the clamp, so values outside the edges overshot.
- **L7–L10** The kernel is one line of indexing and one call. Any later fix to `smoothstep` automatically applies to the CPU reference too.
:::

## 5.2 Templates and compile-time parameters

Kernels can be templates. One generic kernel serves every element type, and template parameters become **compile-time constants**, which the compiler uses to unroll loops and size arrays.

```cuda
#include <cstdio>

template <typename T>
__global__ void axpy(T a, const T *x, T *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}

// a per-thread register array whose size must be known at compile time
template <int K>
__global__ void moving_sum(const float *x, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i + K > n) return;
    float window[K];
#pragma unroll
    for (int k = 0; k < K; k++) window[k] = x[i + k];
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < K; k++) s += window[k];
    out[i] = s;
}

int main() {
    const int n = 10;
    double *xd, *yd;
    float *xf, *of;
    cudaMallocManaged(&xd, n * sizeof(double)); cudaMallocManaged(&yd, n * sizeof(double));
    cudaMallocManaged(&xf, n * sizeof(float));  cudaMallocManaged(&of, n * sizeof(float));
    for (int i = 0; i < n; i++) { xd[i] = i; yd[i] = 1; xf[i] = i; }
    axpy<<<1, 32>>>(0.5, xd, yd, n);                 // T deduced as double
    moving_sum<3><<<1, 32>>>(xf, of, n);              // K = 3 fixed at compile time
    cudaDeviceSynchronize();
    printf("axpy y[9] = %.1f   moving_sum<3> out[0..2] = %.0f %.0f %.0f\n", yd[9], of[0], of[1], of[2]);
    cudaFree(xd); cudaFree(yd); cudaFree(xf); cudaFree(of);
}
```

Two details matter here:

- **`#pragma unroll`** with a compile-time trip count makes the loop disappear, so `window` stays in registers. With a run-time `K`, the array would have to live in slow local memory (Module 10).
- **Dispatch from run time to compile time** with a `switch`: `switch (k) { case 3: moving_sum<3><<<…>>>(…); break; case 5: moving_sum<5><<<…>>>(…); break; }`. Libraries instantiate a handful of tuned variants this way. A common case is a block size template parameter, `template <int BLOCK>`, so shared arrays can be sized `__shared__ float tile[BLOCK]`.

:::quiz single
Why might `template <int K>` beat passing `int k` as a kernel argument?
- [ ] Template arguments are passed faster
- [x] The compiler knows K, so it can fully unroll loops and keep fixed-size arrays in registers
- [ ] Kernels can't take int arguments
- [ ] Templates use less shared memory automatically
> Compile-time constants unlock unrolling and register allocation of arrays.
:::

:::quiz multi
Which statements about kernel templates are true?
- [x] `axpy<<<g, b>>>(0.5, x, y, n)` can deduce `T` from the arguments
- [x] `moving_sum<3><<<g, b>>>(…)` needs the explicit argument because `K` can't be deduced
- [x] Each instantiation is a separate compiled kernel
- [ ] Templates can't be used for shared-memory array sizes
> Non-type parameters are exactly how libraries size shared arrays.
:::

:::exercise A generic clamp kernel
Write a kernel template `clamp_k<T>(T *x, int n, T lo, T hi)` that clamps every element into `[lo, hi]`. It must work for `int`, `float` and `double`. Use a `__host__ __device__` helper `clamp_val`, which the tests also call on the host.
```cuda starter
template <typename T>
__host__ __device__ T clamp_val(T v, T lo, T hi) {
    return v < lo ? lo : v;
}

template <typename T>
__global__ void clamp_k(T *x, int n, T lo, T hi) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = clamp_val(x[i], lo, hi);
}
```
```cuda solution
template <typename T>
__host__ __device__ T clamp_val(T v, T lo, T hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

template <typename T>
__global__ void clamp_k(T *x, int n, T lo, T hi) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = clamp_val(x[i], lo, hi);
}
```
```cuda tests
int main() {
    CHECK_INT(clamp_val(5, 0, 3), 3);
    CHECK_DBL(clamp_val(-2.5, -1.0, 1.0), -1.0, 0);
    const int n = 200;
    int *xi; float *xf;
    cudaMallocManaged(&xi, n * sizeof(int));
    cudaMallocManaged(&xf, n * sizeof(float));
    for (int i = 0; i < n; i++) { xi[i] = i - 100; xf[i] = 0.01f * (i - 100); }
    clamp_k<<<(n + 63) / 64, 64>>>(xi, n, -10, 10);
    clamp_k<float><<<(n + 63) / 64, 64>>>(xf, n, -0.5f, 0.25f);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_INT(xi[0], -10);
    CHECK_INT(xi[105], 5);
    CHECK_INT(xi[199], 10);
    CHECK_DBL(xf[0], -0.5, 1e-6);
    CHECK_DBL(xf[199], 0.25, 1e-6);
    CHECK_DBL(xf[110], 0.1, 1e-6);
    cudaFree(xi); cudaFree(xf);
    return CM_DONE();
}
```
- **L1–L4** A function template compiled for both sides. The starter clamped only the lower bound. The nested conditional handles both bounds without branches that depend on the type.
- **L6–L10** The kernel template simply applies the helper. `T` is deduced from the arguments: `-10, 10` give `int`, and the test spells out `<float>` explicitly to show the other form. Mixing types, such as an `int*` with `0.5` bounds, would fail deduction. That's a feature: it catches accidental conversions.
:::

## 5.3 Functors and lambdas

To write a **generic algorithm** such as "apply any operation to every element", pass the operation as a template parameter. Kernel arguments are passed by value, so the operation can be a **functor** (a struct with `operator()`) or a **lambda**.

```cuda
#include <cstdio>

template <typename T, typename Op>
__global__ void transform(const T *in, T *out, int n, Op op) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        out[i] = op(in[i]);
}

struct Saxpy {                                   // a functor carries its own state
    float a, b;
    __device__ float operator()(float x) const { return a * x + b; }
};

int main() {
    const int n = 8;
    float *x, *y;
    cudaMallocManaged(&x, n * sizeof(float));
    cudaMallocManaged(&y, n * sizeof(float));
    for (int i = 0; i < n; i++) x[i] = i;

    transform<<<1, 64>>>(x, y, n, Saxpy{2.0f, 1.0f});
    cudaDeviceSynchronize();
    printf("functor: y[7] = %.0f\n", y[7]);

    float scale = 10.0f;
    auto op = [=] __device__ (float v) { return scale * v * v; };   // an extended lambda
    transform<<<1, 64>>>(x, y, n, op);
    cudaDeviceSynchronize();
    printf("lambda:  y[7] = %.0f\n", y[7]);
    cudaFree(x); cudaFree(y);
}
```

A lambda defined in host code but called on the device must be marked `__device__` (or `__host__ __device__`), and needs nvcc's `--extended-lambda` flag. This course compiles with it everywhere. The rules for extended lambdas:

- **Capture by value** (`[=]` or a list of names). A capture by reference would capture *host* addresses, which the GPU cannot dereference.
- Captured variables are copied into the lambda object, which is copied into the kernel's arguments: cheap, and exactly like a functor's members.
- **Capturing `this`** in a member function captures a host pointer. Use `[*this]` (C++17) to copy the object instead, or copy the needed members into locals first.
- Lambdas defined inside device code need no annotation.

:::quiz single
Why must an extended `__device__` lambda capture by value?
- [ ] Reference captures are forbidden in C++
- [x] A reference capture would store host addresses, which device code can't dereference
- [ ] By-value captures are faster on the CPU
- [ ] The GPU has no registers for references
> The lambda object is copied to the GPU as a kernel argument; references inside it would point at host stack memory.
:::

:::quiz multi
Which can be passed as the `op` of a `transform` kernel template?
- [x] A struct with a `__device__ operator()`
- [x] A `[=] __device__` lambda (compiled with `--extended-lambda`)
- [ ] A lambda without `__device__`, defined in `main`
- [ ] A pointer to a host function
> Without the annotation the lambda's body is compiled for the host only.
:::

:::exercise Count with a predicate
Write a generic kernel `count_if_k(const T *x, int n, Pred p, int *count)` that counts the elements for which `p(x[i])` is true, using a grid-stride loop and `atomicAdd`. Then write the host function `int count_between(const float *d_x, int n, float lo, float hi)`, which calls it with a `__device__` lambda testing `lo <= v && v < hi`, synchronises, and returns the count.
```cuda starter
template <typename T, typename Pred>
__global__ void count_if_k(const T *x, int n, Pred p, int *count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && p(x[i])) atomicAdd(count, 1);
}

int count_between(const float *d_x, int n, float lo, float hi) {
    return 0;
}
```
```cuda solution
template <typename T, typename Pred>
__global__ void count_if_k(const T *x, int n, Pred p, int *count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        if (p(x[i])) atomicAdd(count, 1);
}

int count_between(const float *d_x, int n, float lo, float hi) {
    int *d_count, h_count = 0;
    cudaMalloc(&d_count, sizeof(int));
    cudaMemset(d_count, 0, sizeof(int));
    auto in_range = [=] __device__ (float v) { return lo <= v && v < hi; };
    count_if_k<<<64, 256>>>(d_x, n, in_range, d_count);
    cudaMemcpy(&h_count, d_count, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_count);
    return h_count;
}
```
```cuda tests
int main() {
    const int n = 100000;
    float *x;
    cudaMallocManaged(&x, n * sizeof(float));
    for (int i = 0; i < n; i++) x[i] = (i % 1000) * 0.001f;     // 0.000 .. 0.999
    CHECK_INT(count_between(x, n, 0.0f, 1.0f), n);
    CHECK_INT(count_between(x, n, 0.25f, 0.5f), 25000);
    CHECK_INT(count_between(x, n, 2.0f, 3.0f), 0);
    cudaFree(x);
    return CM_DONE();
}
```
- **L1–L5** The generic kernel. The grid-stride loop handles any `n` with a fixed grid. The starter's one-element-per-thread version silently skipped everything beyond the first 64×256 elements, which is why a fixed grid needs the stride loop.
- **L8–L10** A device counter, zeroed with `cudaMemset`.
- **L11** The predicate captures `lo` and `hi` by value. It's `__device__` because the kernel calls it.
- **L12** `Pred` is deduced as the lambda's unique type, so the call is inlined: no function-pointer overhead.
- **L13–L15** The blocking copy also waits for the kernel. Then free the counter and return.
:::

## 5.4 Structs, classes and kernel arguments

Kernel arguments are **copied by value** into a constant memory bank when you launch. Consequences:

- Pass small structs freely: a `Params` struct with ten scalars is as cheap as ten arguments, and much more readable.
- The total size of the arguments is limited: 4 KB traditionally, 32 KB from CUDA 12.1 on Volta and newer. Large arrays must be passed as pointers to device memory.
- A struct containing **pointers** copies the pointers, not what they point to, so they must be device (or managed) pointers.
- Kernels can't take arguments by reference (`Vec3 &v`), only by value or by pointer.

**Array of structures (AoS) vs structure of arrays (SoA).** `Particle p[N]` with `{x, y, z, vx, vy, vz}` is natural in C++, but a warp reading `p[i].x` touches every sixth float, wasting most of each memory transaction. Three arrays `x[N], y[N], z[N]`, … let a warp read 32 consecutive floats at once. Module 7 measures the difference. GPU code favours SoA, often wrapped in a struct of pointers:

```cuda
#include <cstdio>

struct ParticlesSoA {                       // a "view": just pointers and a size, cheap to pass by value
    float *x, *y, *vx, *vy;
    int n;
    __device__ void step(int i, float dt) const { x[i] += vx[i] * dt; y[i] += vy[i] * dt; }
};

__global__ void advance(ParticlesSoA p, float dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.n) p.step(i, dt);
}

int main() {
    const int n = 1000;
    ParticlesSoA p;
    p.n = n;
    float **fields[4] = {&p.x, &p.y, &p.vx, &p.vy};
    for (float **f : fields) cudaMallocManaged(f, n * sizeof(float));
    for (int i = 0; i < n; i++) { p.x[i] = p.y[i] = 0; p.vx[i] = 1; p.vy[i] = 0.5f * i; }
    advance<<<(n + 255) / 256, 256>>>(p, 0.1f);
    cudaDeviceSynchronize();
    printf("particle 999 at (%.1f, %.1f)\n", p.x[999], p.y[999]);
    for (float **f : fields) cudaFree(*f);
}
```

:::quiz single
A kernel takes `struct Mesh { float *nodes; int n; }` by value. What does the GPU receive?
- [ ] A copy of the whole node array
- [x] A copy of the pointer and the integer; `nodes` must point to device or managed memory
- [ ] A reference to the host struct
- [ ] Nothing: structs can't be kernel arguments
> Pointer members are shallow-copied.
:::

:::quiz multi
Why do GPU codes often prefer structure-of-arrays layouts?
- [x] Consecutive threads read consecutive addresses, which coalesces into few memory transactions
- [x] Kernels that need only some fields don't load the others
- [ ] SoA uses less total memory than AoS
- [ ] AoS layouts don't compile with nvcc
> Both layouts store the same bytes; the difference is the access pattern.
:::

:::exercise Pass a parameter struct
A 2-D affine transform has six coefficients. Write `__global__ void apply_affine(Affine t, float2 *pts, int n)` that replaces every point `(x, y)` by `(a·x + b·y + tx, c·x + d·y + ty)`. Put the arithmetic in a `__host__ __device__` member function `Affine::apply(float2)`, so the test can check it on the CPU. **Watch out:** the new `y` must use the *old* `x`.
```cuda starter
struct Affine {
    float a, b, c, d, tx, ty;
    __host__ __device__ float2 apply(float2 p) const {
        p.x = a * p.x + b * p.y + tx;
        p.y = c * p.x + d * p.y + ty;
        return p;
    }
};

__global__ void apply_affine(Affine t, float2 *pts, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) pts[i] = t.apply(pts[i]);
}
```
```cuda solution
struct Affine {
    float a, b, c, d, tx, ty;
    __host__ __device__ float2 apply(float2 p) const {
        float2 q;
        q.x = a * p.x + b * p.y + tx;
        q.y = c * p.x + d * p.y + ty;
        return q;
    }
};

__global__ void apply_affine(Affine t, float2 *pts, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) pts[i] = t.apply(pts[i]);
}
```
```cuda tests
int main() {
    Affine rot90 = {0, -1, 1, 0, 0, 0};                   // rotate by 90 degrees
    float2 r = rot90.apply(make_float2(1, 0));
    CHECK_DBL(r.x, 0, 1e-6);
    CHECK_DBL(r.y, 1, 1e-6);
    const int n = 300;
    float2 *p;
    cudaMallocManaged(&p, n * sizeof(float2));
    for (int i = 0; i < n; i++) p[i] = make_float2(i, 2.0f * i);
    Affine t = {2, 0, 1, 1, 5, -5};
    apply_affine<<<(n + 127) / 128, 128>>>(t, p, n);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_DBL(p[10].x, 25, 1e-5);                         // 2*10 + 5
    CHECK_DBL(p[10].y, 25, 1e-5);                         // 10 + 20 - 5
    CHECK_DBL(p[299].y, 892, 1e-3);                       // 299 + 598 - 5
    cudaFree(p);
    return CM_DONE();
}
```
- **L1–L2** Six floats, 24 bytes, copied into the kernel's arguments at launch: no `cudaMemcpy` needed.
- **L3–L8** Build the result in a fresh `float2 q`. The starter overwrote `p.x` and then used the *new* `x` to compute `y`, the classic in-place update bug (rotating `(1, 0)` by 90° gave `(0, 0)`).
- **L11–L14** The kernel stays a one-liner: the arithmetic lives in the shared, testable member function.
:::

## 5.5 RAII: making leaks impossible

Module 4 showed a leak from a forgotten `cudaFree`. In C++ the fix is structural: tie the allocation to an object's lifetime. A minimal **RAII** (Resource Acquisition Is Initialisation) device buffer:

```cuda
#include <cstdio>
#include <utility>
#include <vector>

template <typename T>
class DeviceBuffer {
    T *ptr_ = nullptr;
    size_t n_ = 0;
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t n) : n_(n) { cudaMalloc(&ptr_, n * sizeof(T)); }
    ~DeviceBuffer() { cudaFree(ptr_); }

    DeviceBuffer(const DeviceBuffer &) = delete;                 // no accidental double frees
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    DeviceBuffer(DeviceBuffer &&o) noexcept : ptr_(o.ptr_), n_(o.n_) { o.ptr_ = nullptr; o.n_ = 0; }
    DeviceBuffer &operator=(DeviceBuffer &&o) noexcept {
        std::swap(ptr_, o.ptr_); std::swap(n_, o.n_); return *this;
    }

    T *data() { return ptr_; }
    const T *data() const { return ptr_; }
    size_t size() const { return n_; }
    void upload(const std::vector<T> &h) { cudaMemcpy(ptr_, h.data(), n_ * sizeof(T), cudaMemcpyHostToDevice); }
    std::vector<T> download() const {
        std::vector<T> h(n_);
        cudaMemcpy(h.data(), ptr_, n_ * sizeof(T), cudaMemcpyDeviceToHost);
        return h;
    }
};

__global__ void iota(int *x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = i;
}

DeviceBuffer<int> make_iota(int n) {
    DeviceBuffer<int> b(n);
    iota<<<(n + 255) / 256, 256>>>(b.data(), n);
    return b;                                                    // moved out, not copied
}

int main() {
    size_t free0, free1, total;
    cudaMemGetInfo(&free0, &total);
    {
        DeviceBuffer<int> a = make_iota(1 << 20);
        auto h = a.download();
        printf("a[12345] = %d, size %zu\n", h[12345], a.size());
    }                                                            // freed here, automatically
    cudaMemGetInfo(&free1, &total);
    printf("leaked bytes: %lld\n", (long long)free0 - (long long)free1);
}
```

The details that make it safe:

- **Deleted copy operations.** A copy would duplicate the pointer, and both destructors would free it.
- **Move operations** transfer ownership and null the source, so buffers can be returned from functions and stored in `std::vector<DeviceBuffer<T>>`.
- **Pass `b.data()`** (a raw pointer) to kernels; the buffer object itself stays on the host.
- A production version would check errors (throwing from constructors is fine on the host), and could take a stream for asynchronous frees (`cudaFreeAsync`, Module 19).

You can get the same effect with the standard library: `std::unique_ptr<float, decltype(&cudaFree)> p(raw, &cudaFree);` frees with `cudaFree` when it goes out of scope.

:::quiz single
Why is `DeviceBuffer`'s copy constructor deleted?
- [ ] Copying device memory is impossible
- [x] Two objects owning the same pointer would both call `cudaFree` on it
- [ ] Copies are too slow
- [ ] The compiler requires it for templates
> A deep copy (allocate and copy) would also be valid, but it would hide expensive transfers; deleting makes ownership explicit.
:::

:::quiz multi
Which statements about the RAII `DeviceBuffer` are true?
- [x] The memory is freed when the object goes out of scope, even on an early return
- [x] It can be returned from a function because it has a move constructor
- [x] Kernels receive `buf.data()`, a raw device pointer
- [ ] The object itself must be copied to the GPU before a kernel can use it
> The object is a host-side handle; only the pointer travels to the device.
:::

:::exercise Make it movable
The `DeviceBuffer` below has a move constructor that forgets to null the source, so when the moved-from temporary dies, it frees memory the new owner still uses. (On a real GPU that's a use-after-free or a double free.) Fix the move constructor and implement `void fill(T v)` using the given kernel `fill_k`.
```cuda starter
template <typename T>
__global__ void fill_k(T *x, size_t n, T v) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) x[i] = v;
}

template <typename T>
class DeviceBuffer {
    T *ptr_ = nullptr;
    size_t n_ = 0;
public:
    explicit DeviceBuffer(size_t n) : n_(n) { cudaMalloc(&ptr_, n * sizeof(T)); }
    ~DeviceBuffer() { cudaFree(ptr_); }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    DeviceBuffer(DeviceBuffer &&o) noexcept : ptr_(o.ptr_), n_(o.n_) {}
    T *data() { return ptr_; }
    size_t size() const { return n_; }
    void fill(T v) {}
};
```
```cuda solution
template <typename T>
__global__ void fill_k(T *x, size_t n, T v) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) x[i] = v;
}

template <typename T>
class DeviceBuffer {
    T *ptr_ = nullptr;
    size_t n_ = 0;
public:
    explicit DeviceBuffer(size_t n) : n_(n) { cudaMalloc(&ptr_, n * sizeof(T)); }
    ~DeviceBuffer() { cudaFree(ptr_); }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    DeviceBuffer(DeviceBuffer &&o) noexcept : ptr_(o.ptr_), n_(o.n_) { o.ptr_ = nullptr; o.n_ = 0; }
    T *data() { return ptr_; }
    size_t size() const { return n_; }
    void fill(T v) {
        if (n_ == 0) return;
        fill_k<<<128, 256>>>(ptr_, n_, v);
    }
};
```
```cuda tests
#include <vector>
DeviceBuffer<float> make(size_t n, float v) {
    DeviceBuffer<float> b(n);
    b.fill(v);
    return DeviceBuffer<float>(std::move(b));            // force a move
}
int main() {
    size_t free0, free1, total;
    cudaMemGetInfo(&free0, &total);
    {
        DeviceBuffer<float> a = make(1000, 2.5f);
        CHECK(a.data() != nullptr);
        std::vector<float> h(a.size());
        cudaError_t e = cudaMemcpy(h.data(), a.data(), a.size() * sizeof(float), cudaMemcpyDeviceToHost);
        CHECK_INT(e, cudaSuccess);
        CHECK_DBL(h[0], 2.5, 0);
        CHECK_DBL(h[999], 2.5, 0);
        DeviceBuffer<float> b(std::move(a));
        CHECK(a.data() == nullptr);
        CHECK_INT(a.size(), 0);
        CHECK(b.data() != nullptr);
    }
    cudaMemGetInfo(&free1, &total);
    CHECK_INT((long long)free0 - (long long)free1, 0LL);
    CHECK_INT(cudaGetLastError(), cudaSuccess);
    return CM_DONE();
}
```
- **L1–L4** A grid-stride fill kernel using `size_t` indices, so it works beyond 2³¹ elements. The `(size_t)` cast prevents the stride product from overflowing in `int`.
- **L15** The move constructor steals the pointer and size, then **nulls the source**. `cudaFree(nullptr)` is a no-op, so the moved-from object's destructor is harmless.
- **L18–L21** Fill with a fixed grid of 128 × 256 threads, which the stride loop makes correct for any size. An empty buffer returns early, since launching for zero elements is pointless.
:::

## Module project: thrust-lite

**Goal.** Build a tiny generic GPU algorithms library in the style of Thrust, then use it to compute statistics of a large data set in a few lines. It has four parts:

- `device_vector<T>`: RAII, movable, constructible from a `std::vector`, with `to_host()`;
- `transform(in, out, op)` for any unary functor or lambda;
- `reduce(v, init, op)`: a generic reduction. Each block reduces its slice in shared memory with any associative `op`, then one more launch reduces the per-block partial results, so no atomics are needed and it works for any type and operator;
- `transform_reduce(v, f, init, op)`, which fuses the two in one pass;
- a demonstration computing the sum, minimum, maximum, mean, variance and the count of outliers of four million samples, checked against a double-precision CPU reference.

The reduction's shared-memory tree uses `__syncthreads()`, which Module 12 explains in depth.

:::answer Full solution with line-by-line explanation
```cuda
#include <cstdio>
#include <cmath>
#include <vector>
#include <utility>

template <typename T>
class device_vector {
    T *p_ = nullptr;
    size_t n_ = 0;
public:
    explicit device_vector(size_t n) : n_(n) { cudaMalloc(&p_, n * sizeof(T)); }
    explicit device_vector(const std::vector<T> &h) : device_vector(h.size()) {
        cudaMemcpy(p_, h.data(), n_ * sizeof(T), cudaMemcpyHostToDevice);
    }
    ~device_vector() { cudaFree(p_); }
    device_vector(const device_vector &) = delete;
    device_vector &operator=(const device_vector &) = delete;
    device_vector(device_vector &&o) noexcept : p_(o.p_), n_(o.n_) { o.p_ = nullptr; o.n_ = 0; }
    T *data() const { return p_; }
    size_t size() const { return n_; }
    std::vector<T> to_host() const {
        std::vector<T> h(n_);
        cudaMemcpy(h.data(), p_, n_ * sizeof(T), cudaMemcpyDeviceToHost);
        return h;
    }
};

template <typename T, typename U, typename F>
__global__ void transform_k(const T *in, U *out, size_t n, F f) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        out[i] = f(in[i]);
}

template <typename T, typename U, typename F>
void transform(const device_vector<T> &in, device_vector<U> &out, F f) {
    transform_k<<<256, 256>>>(in.data(), out.data(), in.size(), f);
}

constexpr int BLOCK = 256;

template <typename T, typename R, typename F, typename Op>
__global__ void reduce_k(const T *in, size_t n, R init, F f, Op op, R *partial) {
    __shared__ R buf[BLOCK];
    R acc = init;
    for (size_t i = blockIdx.x * (size_t)BLOCK + threadIdx.x; i < n; i += (size_t)gridDim.x * BLOCK)
        acc = op(acc, f(in[i]));
    buf[threadIdx.x] = acc;
    __syncthreads();
    for (int s = BLOCK / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) buf[threadIdx.x] = op(buf[threadIdx.x], buf[threadIdx.x + s]);
        __syncthreads();
    }
    if (threadIdx.x == 0) partial[blockIdx.x] = buf[0];
}

struct Identity {
    template <typename T> __host__ __device__ T operator()(T x) const { return x; }
};

template <typename T, typename R, typename F, typename Op>
R transform_reduce(const device_vector<T> &v, F f, R init, Op op) {
    const int blocks = 240;
    device_vector<R> partial(blocks), result(1);
    reduce_k<<<blocks, BLOCK>>>(v.data(), v.size(), init, f, op, partial.data());
    reduce_k<<<1, BLOCK>>>(partial.data(), (size_t)blocks, init, Identity{}, op, result.data());
    return result.to_host()[0];
}

template <typename T, typename Op>
T reduce(const device_vector<T> &v, T init, Op op) { return transform_reduce(v, Identity{}, init, op); }

struct Plus { template <typename T> __host__ __device__ T operator()(T a, T b) const { return a + b; } };
struct Min  { template <typename T> __host__ __device__ T operator()(T a, T b) const { return a < b ? a : b; } };
struct Max  { template <typename T> __host__ __device__ T operator()(T a, T b) const { return a > b ? a : b; } };

int main() {
    const size_t n = 1 << 22;
    std::vector<float> h(n);
    unsigned s = 12345;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        h[i] = 10.0f + 4.0f * ((s >> 8) / 16777216.0f - 0.5f) + ((i % 100000) == 0 ? 50.0f : 0.0f);
    }
    device_vector<float> x(h);

    double sum = reduce(x, 0.0f, Plus{});
    float lo = reduce(x, INFINITY, Min{});
    float hi = reduce(x, -INFINITY, Max{});
    double mean = sum / n;
    float m = (float)mean;
    auto sq_dev = [=] __device__ (float v) { return (v - m) * (v - m); };
    double var = transform_reduce(x, sq_dev, 0.0f, Plus{}) / n;
    auto outlier = [=] __device__ (float v) { return fabsf(v - m) > 5.0f ? 1 : 0; };
    int outliers = transform_reduce(x, outlier, 0, Plus{});

    device_vector<float> z(n);
    float sd = (float)std::sqrt(var);
    transform(x, z, [=] __device__ (float v) { return (v - m) / sd; });
    float zmax = reduce(z, -INFINITY, Max{});

    double rs = 0, rv = 0;
    for (float v : h) rs += v;
    double rmean = rs / n;
    for (float v : h) rv += (v - rmean) * (v - rmean);
    rv /= n;
    printf("n = %zu\n", n);
    printf("sum      GPU %.6e   CPU %.6e\n", sum, rs);
    printf("min, max %.4f, %.4f\n", lo, hi);
    printf("mean     GPU %.6f    CPU %.6f\n", mean, rmean);
    printf("variance GPU %.6f    CPU %.6f\n", var, rv);
    printf("outliers %d   max z-score %.1f\n", outliers, zmax);
    bool ok = std::fabs(mean - rmean) < 1e-4 && std::fabs(var - rv) / rv < 1e-3 && outliers == 42;
    printf("%s\n", ok ? "all statistics agree" : "MISMATCH");
    return ok ? 0 : 1;
}
```
- **L1–L4** Headers.
- **L6–L26** `device_vector`: RAII with deleted copies and a nulling move (§5.5). The second constructor delegates to the first, then uploads. `data()` is `const` but returns `T*`, so read-only views can still be passed to kernels that write the output vector.
- **L28–L32** A generic transform kernel: any input type, any output type, any callable. `size_t` indices allow more than 2³¹ elements, and the stride loop lets a fixed grid cover everything.
- **L34–L37** The host wrapper: `transform(in, out, f)` reads like the standard algorithm.
- **L39** The block size is a compile-time constant, so the shared array can be sized with it.
- **L41–L54** The heart of the library. Each thread first folds a grid-stride slice into a private accumulator `acc` (L44–L46), applying `f` on the fly. That's the "transform" in transform-reduce, so `f(x)` is never stored. Then the block combines its 256 accumulators in a shared-memory tree (L47–L52): at each step the lower half adds in the upper half, halving the active threads until `buf[0]` holds the block's result. The `__syncthreads()` between steps makes sure every value is written before anyone reads it. Thread 0 writes the block's partial result. Because only `op` combines values, the same code computes sums, minima and maxima, and works for any type.
- **L56–L58** An identity functor with a templated `operator()`, so it works for every type.
- **L60–L67** Two launches: 240 blocks produce 240 partial results, then a single block reduces those. The order of operations is fixed, so the result is deterministic: no atomics, unlike §5.3's counter. `init` must be the identity of `op` (0 for +, +∞ for min).
- **L69–L70** `reduce` is just transform-reduce with the identity.
- **L72–L74** Functors for the operators, generic in `T`.
- **L77–L84** Four million samples, uniform around 10, from a simple linear congruential generator. Every 100 000th sample gets a +50 spike, so there are 42 outliers.
- **L86–L88** Sum, minimum and maximum, each one line. Note that `0.0f` makes the sum accumulate in `float`; per-thread partial sums keep its error small (§4.4).
- **L89–L92** Variance as the mean of squared deviations, using a lambda that captures the mean, fused with the reduction so no temporary array of squares is ever stored.
- **L93–L94** Counting is summing an indicator: `transform_reduce` with an `int` result type.
- **L96–L99** A transform producing z-scores, then their maximum: the spikes sit about 45 standard deviations out, since the uniform noise has σ ≈ 1.15 and the spikes add 50.
- **L101–L105** A double-precision CPU reference.
- **L106–L114** Report and verify: the program succeeds only if mean, variance and outlier count agree.

Output:

```text
n = 4194304
sum      GPU 4.194472e+07   CPU 4.194472e+07
min, max 8.0000, 61.9895
mean     GPU 10.000400    CPU 10.000400
variance GPU 1.358874    CPU 1.358874
outliers 42   max z-score 44.6
all statistics agree
```

Compare the length of `main` with what the same pipeline costs in raw CUDA: one kernel, launch configuration, temporary buffer and copy per statistic. Generic building blocks are why real projects use Thrust and CUB (Module 21), which work exactly like this, with much more tuning.
:::
