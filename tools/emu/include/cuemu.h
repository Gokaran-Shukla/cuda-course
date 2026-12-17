/* cuemu.h — a small CPU emulator of the CUDA execution model, used only to VERIFY the course's
 * examples and exercises on a machine without a GPU (tools/check.py). It is not shipped to learners.
 *
 * Model: blocks run one after another; the threads of a block run as cooperative fibers (ucontext)
 * on one OS thread and switch only at __syncthreads(), __syncwarp() and warp-collective operations.
 * Consequences: shared memory can be `static`; atomics are trivially atomic; data races never show.
 * Supported: dim3 indexing, static/dynamic shared memory, block and warp barriers, warp shuffles and
 * votes, atomics, the common runtime API (memory, errors, events, streams, properties, occupancy),
 * a subset of cooperative groups, device math intrinsics and vector types.
 */
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <ucontext.h>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __noinline__
#define __constant__
#define __managed__
#define __shared__ static
#define __launch_bounds__(...)
#define __align__(n) alignas(n)
#define __CUDACC__ 1
#define CUDART_VERSION 12000
#define CUDA_VERSION 12000

/* ------------------------------------------------------------------ vector types */
struct uint3 { unsigned x, y, z; };
struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
    constexpr dim3(uint3 v) : x(v.x), y(v.y), z(v.z) {}
    constexpr operator uint3() const { return uint3{x, y, z}; }
};
#define CUEMU_VEC2(T, N) struct N { T x, y; }; inline N make_##N(T a, T b) { return N{a, b}; }
#define CUEMU_VEC3(T, N) struct N { T x, y, z; }; inline N make_##N(T a, T b, T c) { return N{a, b, c}; }
#define CUEMU_VEC4(T, N) struct alignas(4 * sizeof(T) <= 16 ? 4 * sizeof(T) : 16) N { T x, y, z, w; }; \
    inline N make_##N(T a, T b, T c, T d) { return N{a, b, c, d}; }
CUEMU_VEC2(float, float2) CUEMU_VEC3(float, float3) CUEMU_VEC4(float, float4)
CUEMU_VEC2(double, double2) CUEMU_VEC3(double, double3) CUEMU_VEC4(double, double4)
CUEMU_VEC2(int, int2) CUEMU_VEC3(int, int3) CUEMU_VEC4(int, int4)
CUEMU_VEC2(unsigned, uint2) CUEMU_VEC4(unsigned, uint4)
inline uint3 make_uint3(unsigned a, unsigned b, unsigned c) { return uint3{a, b, c}; }

inline uint3 threadIdx, blockIdx;
inline dim3 blockDim, gridDim;
constexpr int warpSize = 32;

/* ------------------------------------------------------------------ errors */
enum cudaError_t {
    cudaSuccess = 0, cudaErrorInvalidValue = 1, cudaErrorMemoryAllocation = 2, cudaErrorInitializationError = 3,
    cudaErrorInvalidConfiguration = 9, cudaErrorInvalidDevicePointer = 17, cudaErrorInvalidMemcpyDirection = 21,
    cudaErrorInvalidDevice = 101, cudaErrorNoDevice = 100, cudaErrorNotReady = 600, cudaErrorIllegalAddress = 700,
    cudaErrorLaunchFailure = 719, cudaErrorCooperativeLaunchTooLarge = 720, cudaErrorUnknown = 999
};
typedef cudaError_t cudaError;
namespace cuemu { inline cudaError_t last_error = cudaSuccess; }
inline const char* cudaGetErrorString(cudaError_t e) {
    switch (e) {
        case cudaSuccess: return "no error";
        case cudaErrorInvalidValue: return "invalid argument";
        case cudaErrorMemoryAllocation: return "out of memory";
        case cudaErrorInvalidConfiguration: return "invalid configuration argument";
        case cudaErrorInvalidDevicePointer: return "invalid device pointer";
        case cudaErrorIllegalAddress: return "an illegal memory access was encountered";
        case cudaErrorInvalidDevice: return "invalid device ordinal";
        case cudaErrorNotReady: return "device not ready";
        default: return "unknown error";
    }
}
inline const char* cudaGetErrorName(cudaError_t e) {
    switch (e) {
        case cudaSuccess: return "cudaSuccess";
        case cudaErrorInvalidValue: return "cudaErrorInvalidValue";
        case cudaErrorMemoryAllocation: return "cudaErrorMemoryAllocation";
        case cudaErrorInvalidConfiguration: return "cudaErrorInvalidConfiguration";
        case cudaErrorIllegalAddress: return "cudaErrorIllegalAddress";
        case cudaErrorInvalidDevice: return "cudaErrorInvalidDevice";
        default: return "cudaErrorUnknown";
    }
}
inline cudaError_t cudaGetLastError() { cudaError_t e = cuemu::last_error; cuemu::last_error = cudaSuccess; return e; }
inline cudaError_t cudaPeekAtLastError() { return cuemu::last_error; }

/* ------------------------------------------------------------------ fibers and launches */
namespace cuemu {
struct Fiber { ucontext_t ctx; uint3 tid; int state = 0; unsigned lin = 0; };  // 0 run, 1 block bar, 2 warp bar, 3 done
inline std::vector<Fiber> fibers;
inline std::vector<std::vector<char>> stacks;
inline ucontext_t sched_ctx;
inline int cur = -1;
inline const std::function<void()>* body = nullptr;
inline std::vector<unsigned char> dyn_smem_buf;
inline void* dyn_smem = nullptr;
inline unsigned long long warp_buf[1024];
inline int warp_pred[1024];
constexpr size_t STACK = 256 * 1024;

inline void fiber_main() { (*body)(); fibers[cur].state = 3; swapcontext(&fibers[cur].ctx, &sched_ctx); }
inline void yield(int st) { fibers[cur].state = st; swapcontext(&fibers[cur].ctx, &sched_ctx); }
inline unsigned nthreads() { return blockDim.x * blockDim.y * blockDim.z; }

inline void run_block(const std::function<void()>& f) {
    unsigned n = nthreads();
    fibers.assign(n, Fiber{});
    if (stacks.size() < n) stacks.resize(n);
    body = &f;
    for (unsigned i = 0; i < n; i++) {
        Fiber& fb = fibers[i];
        fb.lin = i;
        fb.tid = uint3{i % blockDim.x, (i / blockDim.x) % blockDim.y, i / (blockDim.x * blockDim.y)};
        if (stacks[i].empty()) stacks[i].resize(STACK);
        getcontext(&fb.ctx);
        fb.ctx.uc_stack.ss_sp = stacks[i].data();
        fb.ctx.uc_stack.ss_size = STACK;
        fb.ctx.uc_link = &sched_ctx;
        makecontext(&fb.ctx, fiber_main, 0);
    }
    for (;;) {
        bool ran = false;
        for (unsigned i = 0; i < n; i++) {
            if (fibers[i].state != 0) continue;
            cur = (int)i; threadIdx = fibers[i].tid; ran = true;
            swapcontext(&sched_ctx, &fibers[i].ctx);
        }
        bool any_alive = false, all_block = true;
        for (auto& fb : fibers) if (fb.state != 3) { any_alive = true; if (fb.state != 1) all_block = false; }
        if (!any_alive) break;
        bool released = false;
        if (all_block) { for (auto& fb : fibers) if (fb.state == 1) fb.state = 0; released = true; }
        else {
            for (unsigned w = 0; w * 32 < n; w++) {
                bool all_w = true, some = false;
                for (unsigned l = w * 32; l < std::min(n, w * 32 + 32); l++)
                    if (fibers[l].state != 3) { some = true; if (fibers[l].state != 2) all_w = false; }
                if (some && all_w) { for (unsigned l = w * 32; l < std::min(n, w * 32 + 32); l++) if (fibers[l].state == 2) fibers[l].state = 0; released = true; }
            }
        }
        if (!released && !ran) { fprintf(stderr, "cuemu: deadlock (threads wait at different barriers)\n"); std::abort(); }
    }
    cur = -1;
}

struct Cfg { dim3 g, b; size_t smem; void* stream; };
inline std::vector<std::function<void()>>* capturing = nullptr;
inline Cfg cfg(dim3 g, dim3 b, size_t smem = 0, const void* s = nullptr) { return Cfg{g, b, smem, (void*)s}; }

inline void run(const Cfg& c, const std::function<void()>& f) {
    unsigned long long nt = (unsigned long long)c.b.x * c.b.y * c.b.z;
    if (nt == 0 || nt > 1024 || c.b.z > 64 || c.g.x == 0 || c.g.y == 0 || c.g.z == 0 || c.g.y > 65535 || c.g.z > 65535 || c.smem > 99 * 1024) {
        last_error = cudaErrorInvalidConfiguration; return;
    }
    dim3 sg = gridDim, sb = blockDim; uint3 sbi = blockIdx, sti = threadIdx;
    gridDim = c.g; blockDim = c.b;
    dyn_smem_buf.assign(c.smem + 16, 0); dyn_smem = dyn_smem_buf.data();
    for (unsigned z = 0; z < c.g.z; z++)
        for (unsigned y = 0; y < c.g.y; y++)
            for (unsigned x = 0; x < c.g.x; x++) { blockIdx = uint3{x, y, z}; run_block(f); }
    gridDim = sg; blockDim = sb; blockIdx = sbi; threadIdx = sti;
}

template <class... P> struct Launch {
    Cfg c; void (*k)(P...);
    template <class... A> void operator()(A&&... a) { auto args = std::make_tuple(P(a)...); run(c, [&] { std::apply(k, args); }); }
};
template <class... P> Launch<P...> launch(Cfg c, void (*k)(P...)) { return Launch<P...>{c, k}; }
template <class F> struct LaunchAny {
    Cfg c; F f;
    template <class... A> void operator()(A&&... a) {
        auto args = std::make_tuple(std::decay_t<A>(a)...);
        if (capturing) { Cfg cc = c; F ff = f; capturing->push_back([cc, ff, args]() mutable { run(cc, [&] { std::apply(ff, args); }); }); return; }
        run(c, [&] { std::apply(f, args); });
    }
};
template <class F> LaunchAny<F> launch_any(Cfg c, F f) { return LaunchAny<F>{c, f}; }

inline unsigned lane() { return fibers[cur].lin % 32; }
inline unsigned warp_base() { return fibers[cur].lin - fibers[cur].lin % 32; }
inline unsigned warp_alive_mask() {
    unsigned m = 0, b = warp_base();
    for (unsigned l = 0; l < 32 && b + l < fibers.size(); l++) if (fibers[b + l].state != 3) m |= 1u << l;
    return m;
}
template <class T> T exchange(T v, int src_lane) {
    unsigned long long bits = 0; std::memcpy(&bits, &v, sizeof(T));
    warp_buf[fibers[cur].lin] = bits;
    yield(2);
    unsigned b = warp_base();
    T r = v;
    if (src_lane >= 0 && src_lane < 32 && b + src_lane < fibers.size()) std::memcpy(&r, &warp_buf[b + src_lane], sizeof(T));
    yield(2);
    return r;
}
inline unsigned vote(int pred) {
    warp_pred[fibers[cur].lin] = pred ? 1 : 0;
    yield(2);
    unsigned m = 0, b = warp_base();
    for (unsigned l = 0; l < 32 && b + l < fibers.size(); l++) if (fibers[b + l].state != 3 && warp_pred[b + l]) m |= 1u << l;
    yield(2);
    return m;
}
inline int block_count(int pred) {
    static int acc; static int result;
    if (fibers[cur].lin == 0) acc = 0;
    yield(1);
    acc += pred ? 1 : 0;
    yield(1);
    result = acc;
    yield(1);
    return result;
}
}  // namespace cuemu

inline void __syncthreads() { cuemu::yield(1); }
inline int __syncthreads_count(int p) { return cuemu::block_count(p); }
inline int __syncthreads_or(int p) { return cuemu::block_count(p) > 0; }
inline int __syncthreads_and(int p) { return cuemu::block_count(p) == (int)cuemu::nthreads(); }
inline void __syncwarp(unsigned = 0xffffffffu) { cuemu::yield(2); }
inline void __threadfence() {}
inline void __threadfence_block() {}
inline void __threadfence_system() {}
inline unsigned __activemask() { return cuemu::warp_alive_mask(); }

template <class T> T __shfl_sync(unsigned, T v, int src, int width = 32) {
    int l = (int)cuemu::lane(); return cuemu::exchange(v, (l / width) * width + ((src % width) + width) % width);
}
template <class T> T __shfl_down_sync(unsigned, T v, unsigned d, int width = 32) {
    int l = (int)cuemu::lane(); return cuemu::exchange(v, (l % width) + (int)d < width ? l + (int)d : l);
}
template <class T> T __shfl_up_sync(unsigned, T v, unsigned d, int width = 32) {
    int l = (int)cuemu::lane(); return cuemu::exchange(v, (l % width) >= (int)d ? l - (int)d : l);
}
template <class T> T __shfl_xor_sync(unsigned, T v, int m, int width = 32) {
    int l = (int)cuemu::lane(); int s = l ^ m; return cuemu::exchange(v, (s / width == l / width) ? s : l);
}
inline unsigned __ballot_sync(unsigned, int p) { return cuemu::vote(p); }
inline int __any_sync(unsigned, int p) { return cuemu::vote(p) != 0; }
inline int __all_sync(unsigned, int p) { return cuemu::vote(p) == cuemu::warp_alive_mask(); }

/* ------------------------------------------------------------------ atomics (trivially atomic here) */
#define CUEMU_ATOMIC(T) \
    inline T atomicAdd(T* a, T v) { T o = *a; *a = o + v; return o; } \
    inline T atomicExch(T* a, T v) { T o = *a; *a = v; return o; } \
    inline T atomicAdd_block(T* a, T v) { return atomicAdd(a, v); } \
    inline T atomicAdd_system(T* a, T v) { return atomicAdd(a, v); }
CUEMU_ATOMIC(int) CUEMU_ATOMIC(unsigned) CUEMU_ATOMIC(unsigned long long) CUEMU_ATOMIC(float) CUEMU_ATOMIC(double)
#define CUEMU_IATOMIC(T) \
    inline T atomicSub(T* a, T v) { T o = *a; *a = o - v; return o; } \
    inline T atomicMin(T* a, T v) { T o = *a; *a = std::min(o, v); return o; } \
    inline T atomicMax(T* a, T v) { T o = *a; *a = std::max(o, v); return o; } \
    inline T atomicCAS(T* a, T cmp, T v) { T o = *a; if (o == cmp) *a = v; return o; } \
    inline T atomicAnd(T* a, T v) { T o = *a; *a = o & v; return o; } \
    inline T atomicOr(T* a, T v) { T o = *a; *a = o | v; return o; } \
    inline T atomicXor(T* a, T v) { T o = *a; *a = o ^ v; return o; }
CUEMU_IATOMIC(int) CUEMU_IATOMIC(unsigned) CUEMU_IATOMIC(unsigned long long)
inline unsigned atomicInc(unsigned* a, unsigned v) { unsigned o = *a; *a = (o >= v) ? 0 : o + 1; return o; }
inline unsigned atomicDec(unsigned* a, unsigned v) { unsigned o = *a; *a = (o == 0 || o > v) ? v : o - 1; return o; }

/* ------------------------------------------------------------------ device math and intrinsics */
inline int min(int a, int b) { return a < b ? a : b; }
inline int max(int a, int b) { return a > b ? a : b; }
inline unsigned min(unsigned a, unsigned b) { return a < b ? a : b; }
inline unsigned max(unsigned a, unsigned b) { return a > b ? a : b; }
inline long long min(long long a, long long b) { return a < b ? a : b; }
inline long long max(long long a, long long b) { return a > b ? a : b; }
inline unsigned long long min(unsigned long long a, unsigned long long b) { return a < b ? a : b; }
inline unsigned long long max(unsigned long long a, unsigned long long b) { return a > b ? a : b; }
inline float min(float a, float b) { return std::fmin(a, b); }
inline float max(float a, float b) { return std::fmax(a, b); }
inline double min(double a, double b) { return std::fmin(a, b); }
inline double max(double a, double b) { return std::fmax(a, b); }
inline float __expf(float x) { return std::exp(x); }
inline float __logf(float x) { return std::log(x); }
inline float __sinf(float x) { return std::sin(x); }
inline float __cosf(float x) { return std::cos(x); }
inline float __powf(float a, float b) { return std::pow(a, b); }
inline float __fdividef(float a, float b) { return a / b; }
inline float __saturatef(float x) { return x < 0 ? 0.f : (x > 1 ? 1.f : x); }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
using std::isnan; using std::isinf; using std::isfinite; using std::signbit;
inline int __float_as_int(float f) { int i; std::memcpy(&i, &f, 4); return i; }
inline float __int_as_float(int i) { float f; std::memcpy(&f, &i, 4); return f; }
inline unsigned __float_as_uint(float f) { unsigned i; std::memcpy(&i, &f, 4); return i; }
inline float __uint_as_float(unsigned i) { float f; std::memcpy(&f, &i, 4); return f; }
inline long long __double_as_longlong(double d) { long long i; std::memcpy(&i, &d, 8); return i; }
inline double __longlong_as_double(long long i) { double d; std::memcpy(&d, &i, 8); return d; }
inline double rsqrt(double x) { return 1.0 / std::sqrt(x); }
inline float __fmaf_rn(float a, float b, float c) { return std::fma(a, b, c); }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fmul_rn(float a, float b) { return a * b; }
inline int __float2int_rn(float x) { return (int)std::nearbyint(x); }
inline int __float2int_rz(float x) { return (int)x; }
inline float __int2float_rn(int x) { return (float)x; }
inline void sincosf(float x, float* s, float* c) { *s = std::sin(x); *c = std::cos(x); }
inline int __popc(unsigned x) { return __builtin_popcount(x); }
inline int __popcll(unsigned long long x) { return __builtin_popcountll(x); }
inline int __clz(int x) { return x == 0 ? 32 : __builtin_clz((unsigned)x); }
inline int __ffs(int x) { return __builtin_ffs(x); }
inline unsigned __brev(unsigned x) { unsigned r = 0; for (int i = 0; i < 32; i++) { r = (r << 1) | (x & 1); x >>= 1; } return r; }
inline int __mul24(int a, int b) { return a * b; }
inline unsigned __umulhi(unsigned a, unsigned b) { return (unsigned)(((unsigned long long)a * b) >> 32); }
inline long long clock64() { return std::chrono::steady_clock::now().time_since_epoch().count(); }
template <class T> inline T __ldg(const T* p) { return *p; }

/* ------------------------------------------------------------------ runtime API */
enum cudaMemcpyKind { cudaMemcpyHostToHost = 0, cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2,
                      cudaMemcpyDeviceToDevice = 3, cudaMemcpyDefault = 4 };
struct CUstream_st { int id; };
struct CUevent_st { std::chrono::steady_clock::time_point t; };
typedef CUstream_st* cudaStream_t;
typedef CUevent_st* cudaEvent_t;
constexpr unsigned cudaStreamNonBlocking = 1, cudaStreamDefault = 0, cudaEventDefault = 0, cudaEventDisableTiming = 2;
constexpr unsigned cudaHostAllocDefault = 0, cudaHostAllocPortable = 1, cudaHostAllocMapped = 2, cudaMemAttachGlobal = 1;
enum cudaMemoryAdvise { cudaMemAdviseSetReadMostly = 1, cudaMemAdviseUnsetReadMostly, cudaMemAdviseSetPreferredLocation,
                        cudaMemAdviseUnsetPreferredLocation, cudaMemAdviseSetAccessedBy, cudaMemAdviseUnsetAccessedBy };
constexpr int cudaCpuDeviceId = -1;
enum cudaFuncCache { cudaFuncCachePreferNone, cudaFuncCachePreferShared, cudaFuncCachePreferL1, cudaFuncCachePreferEqual };

namespace cuemu {
inline std::map<void*, size_t> allocs;
inline void* alloc(size_t n) { void* p = std::aligned_alloc(256, (n + 255) / 256 * 256 + 256); if (p) allocs[p] = n; return p; }
}
template <class T> inline cudaError_t cudaMalloc(T** p, size_t n) {
    if (n > (size_t)64 << 30) { *p = nullptr; return cuemu::last_error = cudaErrorMemoryAllocation; }
    *p = (T*)cuemu::alloc(n); return *p ? cudaSuccess : (cuemu::last_error = cudaErrorMemoryAllocation);
}
template <class T> inline cudaError_t cudaMallocManaged(T** p, size_t n, unsigned = 1) { return cudaMalloc(p, n); }
template <class T> inline cudaError_t cudaMallocHost(T** p, size_t n) { return cudaMalloc(p, n); }
template <class T> inline cudaError_t cudaHostAlloc(T** p, size_t n, unsigned) { return cudaMalloc(p, n); }
template <class T> inline cudaError_t cudaMallocPitch(T** p, size_t* pitch, size_t w, size_t h) {
    *pitch = (w + 255) / 256 * 256; return cudaMalloc(p, *pitch * h);
}
inline cudaError_t cudaFree(void* p) {
    if (!p) return cudaSuccess;
    auto it = cuemu::allocs.find(p);
    if (it == cuemu::allocs.end()) return cuemu::last_error = cudaErrorInvalidValue;
    cuemu::allocs.erase(it); std::free(p); return cudaSuccess;
}
inline cudaError_t cudaFreeHost(void* p) { return cudaFree(p); }
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) { std::memmove(d, s, n); return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind k, cudaStream_t = nullptr) {
    if (cuemu::capturing) { cuemu::capturing->push_back([=] { cudaMemcpy(d, s, n, k); }); return cudaSuccess; }
    return cudaMemcpy(d, s, n, k);
}
inline cudaError_t cudaMemcpy2D(void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h, cudaMemcpyKind) {
    for (size_t r = 0; r < h; r++) std::memcpy((char*)d + r * dp, (const char*)s + r * sp, w); return cudaSuccess;
}
inline cudaError_t cudaMemset(void* d, int v, size_t n) { std::memset(d, v, n); return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void* d, int v, size_t n, cudaStream_t = nullptr) {
    if (cuemu::capturing) { cuemu::capturing->push_back([=] { cudaMemset(d, v, n); }); return cudaSuccess; }
    return cudaMemset(d, v, n);
}
template <class T> inline cudaError_t cudaMemcpyToSymbol(T& sym, const void* s, size_t n, size_t off = 0, cudaMemcpyKind = cudaMemcpyHostToDevice) {
    std::memcpy((char*)&sym + off, s, n); return cudaSuccess;
}
template <class T> inline cudaError_t cudaMemcpyFromSymbol(void* d, const T& sym, size_t n, size_t off = 0, cudaMemcpyKind = cudaMemcpyDeviceToHost) {
    std::memcpy(d, (const char*)&sym + off, n); return cudaSuccess;
}
template <class T> inline cudaError_t cudaGetSymbolAddress(void** p, T& sym) { *p = (void*)&sym; return cudaSuccess; }
inline cudaError_t cudaMemPrefetchAsync(const void*, size_t, int, cudaStream_t = nullptr) { return cudaSuccess; }
inline cudaError_t cudaMemAdvise(const void*, size_t, cudaMemoryAdvise, int) { return cudaSuccess; }
inline cudaError_t cudaMemGetInfo(size_t* f, size_t* t) {
    size_t used = 0; for (auto& a : cuemu::allocs) used += a.second;
    *t = (size_t)80 << 30; *f = ((size_t)79 << 30) - used; return cudaSuccess;
}
inline cudaError_t cudaDeviceSynchronize() { return cuemu::last_error == cudaErrorInvalidConfiguration ? cudaSuccess : cuemu::last_error; }
inline cudaError_t cudaDeviceReset() { return cudaSuccess; }
inline cudaError_t cudaSetDevice(int d) { return d == 0 ? cudaSuccess : (cuemu::last_error = cudaErrorInvalidDevice); }
inline cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
inline cudaError_t cudaGetDeviceCount(int* n) { *n = 1; return cudaSuccess; }
inline cudaError_t cudaDeviceCanAccessPeer(int* r, int, int) { *r = 0; return cudaSuccess; }
inline cudaError_t cudaDeviceEnablePeerAccess(int, unsigned) { return cudaSuccess; }
inline cudaError_t cudaMemcpyPeer(void* d, int, const void* s, int, size_t n) { return cudaMemcpy(d, s, n, cudaMemcpyDefault); }
inline cudaError_t cudaMemcpyPeerAsync(void* d, int, const void* s, int, size_t n, cudaStream_t = nullptr) { return cudaMemcpy(d, s, n, cudaMemcpyDefault); }
inline cudaError_t cudaFuncSetCacheConfig(const void*, cudaFuncCache) { return cudaSuccess; }
inline cudaError_t cudaDriverGetVersion(int* v) { *v = 12000; return cudaSuccess; }
inline cudaError_t cudaRuntimeGetVersion(int* v) { *v = 12000; return cudaSuccess; }

struct cudaDeviceProp {
    char name[256]; size_t totalGlobalMem, sharedMemPerBlock, sharedMemPerMultiprocessor, sharedMemPerBlockOptin, totalConstMem;
    int regsPerBlock, regsPerMultiprocessor, warpSize, maxThreadsPerBlock, maxThreadsDim[3], maxGridSize[3], clockRate,
        multiProcessorCount, major, minor, maxThreadsPerMultiProcessor, maxBlocksPerMultiProcessor, l2CacheSize,
        memoryBusWidth, memoryClockRate, concurrentKernels, asyncEngineCount, unifiedAddressing, managedMemory,
        canMapHostMemory, cooperativeLaunch, computeMode, ECCEnabled, pciBusID;
};
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int) {
    std::memset(p, 0, sizeof *p);
    std::strcpy(p->name, "cuemu CPU emulator (sm_80-like)");
    p->totalGlobalMem = (size_t)80 << 30; p->sharedMemPerBlock = 48 * 1024; p->sharedMemPerMultiprocessor = 164 * 1024;
    p->sharedMemPerBlockOptin = 163 * 1024; p->totalConstMem = 64 * 1024; p->regsPerBlock = 65536; p->regsPerMultiprocessor = 65536;
    p->warpSize = 32; p->maxThreadsPerBlock = 1024; p->maxThreadsDim[0] = 1024; p->maxThreadsDim[1] = 1024; p->maxThreadsDim[2] = 64;
    p->maxGridSize[0] = 2147483647; p->maxGridSize[1] = 65535; p->maxGridSize[2] = 65535; p->clockRate = 1410000;
    p->multiProcessorCount = 108; p->major = 8; p->minor = 0; p->maxThreadsPerMultiProcessor = 2048; p->maxBlocksPerMultiProcessor = 32;
    p->l2CacheSize = 40 * 1024 * 1024; p->memoryBusWidth = 5120; p->memoryClockRate = 1215000; p->concurrentKernels = 1;
    p->asyncEngineCount = 3; p->unifiedAddressing = 1; p->managedMemory = 1; p->canMapHostMemory = 1; p->cooperativeLaunch = 1;
    return cudaSuccess;
}
enum cudaDeviceAttr { cudaDevAttrMaxThreadsPerBlock = 1, cudaDevAttrMultiProcessorCount = 16, cudaDevAttrWarpSize = 10,
                      cudaDevAttrMaxSharedMemoryPerBlock = 8, cudaDevAttrComputeCapabilityMajor = 75, cudaDevAttrComputeCapabilityMinor = 76 };
inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr a, int) {
    cudaDeviceProp p; cudaGetDeviceProperties(&p, 0);
    switch (a) { case cudaDevAttrMaxThreadsPerBlock: *v = 1024; break; case cudaDevAttrMultiProcessorCount: *v = p.multiProcessorCount; break;
        case cudaDevAttrWarpSize: *v = 32; break; case cudaDevAttrMaxSharedMemoryPerBlock: *v = 49152; break;
        case cudaDevAttrComputeCapabilityMajor: *v = 8; break; default: *v = 0; }
    return cudaSuccess;
}

inline cudaError_t cudaStreamCreate(cudaStream_t* s) { *s = new CUstream_st{1}; return cudaSuccess; }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) { return cudaStreamCreate(s); }
inline cudaError_t cudaStreamDestroy(cudaStream_t s) { delete s; return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cuemu::last_error == cudaErrorInvalidConfiguration ? cudaSuccess : cuemu::last_error; }
inline cudaError_t cudaStreamQuery(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned = 0) { return cudaSuccess; }
typedef void (*cudaHostFn_t)(void*);
inline cudaError_t cudaLaunchHostFunc(cudaStream_t, cudaHostFn_t f, void* d) { f(d); return cudaSuccess; }
struct CUgraph_st { std::vector<std::function<void()>> ops; };
struct CUgraphExec_st { std::vector<std::function<void()>> ops; };
typedef CUgraph_st* cudaGraph_t;
typedef CUgraphExec_st* cudaGraphExec_t;
enum cudaStreamCaptureMode { cudaStreamCaptureModeGlobal = 0, cudaStreamCaptureModeThreadLocal = 1, cudaStreamCaptureModeRelaxed = 2 };
inline cudaError_t cudaStreamBeginCapture(cudaStream_t, cudaStreamCaptureMode = cudaStreamCaptureModeGlobal) {
    if (cuemu::capturing) return cudaErrorInvalidValue;
    cuemu::capturing = new std::vector<std::function<void()>>(); return cudaSuccess;
}
inline cudaError_t cudaStreamEndCapture(cudaStream_t, cudaGraph_t* g) {
    if (!cuemu::capturing) return cudaErrorInvalidValue;
    *g = new CUgraph_st{std::move(*cuemu::capturing)}; delete cuemu::capturing; cuemu::capturing = nullptr; return cudaSuccess;
}
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* e, cudaGraph_t g, unsigned long long = 0) { *e = new CUgraphExec_st{g->ops}; return cudaSuccess; }
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t e, cudaStream_t = nullptr) { for (auto& op : e->ops) op(); return cuemu::last_error; }
inline cudaError_t cudaGraphDestroy(cudaGraph_t g) { delete g; return cudaSuccess; }
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t e) { delete e; return cudaSuccess; }
inline cudaError_t cudaEventCreate(cudaEvent_t* e) { *e = new CUevent_st{std::chrono::steady_clock::now()}; return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) { return cudaEventCreate(e); }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { delete e; return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t = nullptr) { e->t = std::chrono::steady_clock::now(); return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventQuery(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) {
    *ms = std::chrono::duration<float, std::milli>(b->t - a->t).count(); return cudaSuccess;
}

template <class... P> inline cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* n, void (*)(P...), int bs, size_t smem) {
    int by_threads = 2048 / bs, by_blocks = 32, by_regs = 65536 / (bs * 32), by_smem = smem ? (int)(164 * 1024 / smem) : 32;
    *n = std::max(0, std::min({by_threads, by_blocks, by_regs, by_smem})); return cudaSuccess;
}
template <class... P> inline cudaError_t cudaOccupancyMaxPotentialBlockSize(int* grid, int* block, void (*)(P...), size_t = 0, int = 0) {
    *block = 256; *grid = 108 * 8; return cudaSuccess;
}
template <class F> inline cudaError_t cudaFuncSetAttribute(F, int, int) { return cudaSuccess; }
struct cudaFuncAttributes { size_t sharedSizeBytes = 0, constSizeBytes = 0, localSizeBytes = 0; int maxThreadsPerBlock = 1024, numRegs = 32, ptxVersion = 75, binaryVersion = 75, cacheModeCA = 0, maxDynamicSharedSizeBytes = 49152, preferredShmemCarveout = -1; };
template <class F> inline cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* a, F) { *a = cudaFuncAttributes{}; return cudaSuccess; }
constexpr int cudaFuncAttributeMaxDynamicSharedMemorySize = 8;
