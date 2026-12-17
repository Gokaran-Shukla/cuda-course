---
title: "Specialised APIs: Textures, Surfaces, the Driver API, NVRTC, Interop and Virtual Memory"
part: Part VI · Applications and Practice
focus: ★★ Specialist
time: 10 h
summary: The CUDA features you use less often but need to know about. Texture objects (CUDA arrays, address and filter modes, normalised coordinates, hardware interpolation and its 8-bit weight precision, layered and mipmapped textures) and surface objects for writing; the driver API (contexts, modules, cuLaunchKernel, and how it works alongside the runtime); run-time compilation with NVRTC (specialising kernels by constants, name expressions, caching, nvJitLink); OpenGL and Vulkan interop; virtual memory management (reserving address ranges, mapping physical memory, growable buffers, sharing between processes) and the stream-ordered allocator; and a hands-on tour of the Nsight Systems and Nsight Compute GUIs. Project: hardware-filtered image resizing, a kernel compiled at run time and launched through the driver API, and a growable buffer built from virtual memory, all run on the T4.
---

Modules 1–27 covered the CUDA most programs use. This module covers the rest: features that matter a lot for some applications (image processing, graphics, code generators, memory allocators, profiling) and that you should at least recognise when you meet them. Everything here except the interop code runs on the course's T4.

## 28.1 Texture objects

GPUs were built for graphics, and graphics reads images through **texture units**: dedicated hardware next to each SM that fetches from 1-D, 2-D or 3-D data and can, for free:

- **interpolate** between neighbouring elements (linear filtering: bilinear in 2-D, trilinear in 3-D);
- handle **out-of-range coordinates** by a rule (the *address mode*) instead of you writing bounds checks;
- accept **normalised coordinates** in [0, 1), so the same code works for any image size;
- convert 8- or 16-bit integers to floats in [0, 1] or [−1, 1] on the fly;
- cache with a layout optimised for **2-D locality**, so neighbours in both x and y are likely in the cache.

A texture is read through a **texture object**, a 64-bit handle passed to kernels like any argument. It describes a *resource* (what memory) and a *texture description* (how to read it):

```cuda gpu
#include <cstdio>

__global__ void sample(cudaTextureObject_t tex, float *out, int n) {
    int i = threadIdx.x;
    if (i < n) out[i] = tex2D<float>(tex, 0.25f * i, 0.5f);   // unnormalised coordinates
}

int main() {
    const int w = 4, h = 1;
    float img[w * h] = {0.f, 10.f, 20.f, 30.f};
    cudaChannelFormatDesc fmt = cudaCreateChannelDesc<float>();
    cudaArray_t arr;
    cudaMallocArray(&arr, &fmt, w, h);
    cudaMemcpy2DToArray(arr, 0, 0, img, w * sizeof(float), w * sizeof(float), h, cudaMemcpyHostToDevice);

    cudaResourceDesc res = {};
    res.resType = cudaResourceTypeArray;
    res.res.array.array = arr;
    cudaTextureDesc td = {};
    td.addressMode[0] = td.addressMode[1] = cudaAddressModeClamp;
    td.filterMode = cudaFilterModeLinear;
    td.readMode = cudaReadModeElementType;
    td.normalizedCoords = 0;
    cudaTextureObject_t tex;
    cudaCreateTextureObject(&tex, &res, &td, nullptr);

    float *out;
    cudaMallocManaged(&out, 17 * sizeof(float));
    sample<<<1, 17>>>(tex, out, 17);
    cudaDeviceSynchronize();
    for (int i = 0; i < 17; i++) printf("x=%.2f -> %.3f\n", 0.25f * i, out[i]);
    cudaDestroyTextureObject(tex);
    cudaFreeArray(arr);
}
```

**CUDA arrays.** `cudaMallocArray` allocates a **CUDA array**: opaque memory in a layout chosen by the driver (a space-filling, tiled order) so that 2-D neighbours are close. You can't take a pointer to it; you copy in and out with `cudaMemcpy2DToArray` / `cudaMemcpy2DFromArray` (or `cudaMemcpy3D` for 3-D) and read it through a texture or surface. A texture can also be bound to ordinary linear memory (`cudaResourceTypeLinear`) or pitched 2-D memory (`cudaResourceTypePitch2D`, from `cudaMallocPitch`), which avoids the copy but loses the 2-D-friendly layout.

**Where the samples are.** With unnormalised coordinates, element *i* occupies [*i*, *i* + 1) and its **centre is at *i* + 0.5**. Point filtering (`cudaFilterModePoint`) returns the element containing the coordinate. Linear filtering interpolates between the two nearest *centres*: for coordinate *x*, let *u* = *x* − 0.5, *i* = ⌊*u*⌋ and α = *u* − *i*; the result is (1 − α)·T[*i*] + α·T[*i* + 1]. So `tex1D(tex, 1.5f)` returns exactly T[1], and `tex1D(tex, 1.0f)` returns the average of T[0] and T[1]. Forgetting the half-texel offset shifts the whole image by half a pixel, a classic bug. Normalised coordinates divide everything by the size: the centre of element *i* is (*i* + 0.5)/*w*.

**Address modes** decide what happens outside [0, *w*):

| Mode | Coordinate −1.2 on a width-4 texture reads | Typical use |
|---|---|---|
| `cudaAddressModeClamp` | element 0 (edge repeated) | images |
| `cudaAddressModeBorder` | 0 (a zero border) | convolution with zero padding |
| `cudaAddressModeWrap` | as if at 2.8 (periodic) | periodic domains, tiling (normalised coords only) |
| `cudaAddressModeMirror` | as if at 1.2 (reflected) | symmetric boundary conditions (normalised coords only) |

**Precision.** Linear filtering is done in fixed-point hardware: the weight α is stored with **8 fractional bits** (it's a multiple of 1/256). For most images that's invisible, but for numerical work (interpolating a lookup table, a physical field) the result can differ from exact interpolation by up to about 1/512 of the difference between neighbours. If you need full float accuracy, use point filtering (or plain loads) and interpolate yourself. The project shows a case where the coordinates happen to be multiples of 1/8 and the hardware result is essentially exact.

**Read modes.** For 8- and 16-bit integer data, `cudaReadModeNormalizedFloat` returns a float in [0, 1] (unsigned) or [−1, 1] (signed): an `unsigned char` 255 becomes 1.0. Linear filtering of integer data requires this mode. `cudaReadModeElementType` returns the raw type.

**Variants.** `tex1D`, `tex2D`, `tex3D` for 1–3 dimensions; **layered** textures (`tex2DLayered(tex, x, y, layer)`) hold a stack of 2-D images with no filtering between layers, ideal for a batch of images; **cubemaps** for six faces; **mipmapped** textures (`cudaMallocMipmappedArray`, `tex2DLod`) hold successively halved copies for multi-resolution sampling; `tex2Dgather` returns the four texels a bilinear fetch would use, as a `float4`, without blending.

**When to use textures today.** On GPUs before Kepler the texture cache was the only way to cache read-only data; today global loads go through L1 and the read-only path (`const __restrict__`, `__ldg`), so a texture is no longer faster for plain array reads. Use textures when you want what the hardware gives you for free: interpolation (image warping, resampling, lookup tables where 8-bit weights are acceptable), automatic boundary handling, normalised coordinates, integer-to-float conversion, and access patterns that are irregular in 2-D or 3-D (rotations, perspective warps), where the tiled layout of CUDA arrays helps.

:::quiz single
A 1-D texture holds T = {0, 10, 20, 30} with linear filtering and unnormalised coordinates. What does `tex1D<float>(tex, 2.0f)` return?
- [ ] 20
- [x] 15
- [ ] 25
- [ ] 10
> Centres are at i + 0.5; u = 2.0 − 0.5 = 1.5, so it's halfway between T[1] = 10 and T[2] = 20.
:::

:::quiz multi
Which are reasons to read data through a texture object on a modern GPU?
- [x] Hardware bilinear or trilinear interpolation
- [x] Automatic handling of out-of-range coordinates
- [x] Conversion of 8-bit integers to floats in [0, 1]
- [ ] Linear interpolation exact to full float precision
- [ ] It is always faster than coalesced global loads
> Filtering weights have 8 fractional bits, and plain coalesced reads through L1 are just as fast for regular access.
:::

:::exercise Emulating a bilinear texture fetch
Write `float tex2D_linear_clamp(const float *img, int w, int h, float x, float y)` that returns exactly what the hardware computes (ignoring its 8-bit weight rounding) for a 2-D texture of `w × h` floats (row-major, `img[j * w + i]`) with **linear filtering, clamp addressing and unnormalised coordinates**. Remember that element centres are at *i* + 0.5.
```cuda starter
__host__ __device__ float tex2D_linear_clamp(const float *img, int w, int h, float x, float y) {
    int i0 = (int)floorf(x), j0 = (int)floorf(y);
    float a = x - i0, b = y - j0;
    auto at = [&](int i, int j) { return img[j * w + i]; };
    return (1 - a) * (1 - b) * at(i0, j0) + a * (1 - b) * at(i0 + 1, j0) +
           (1 - a) * b * at(i0, j0 + 1) + a * b * at(i0 + 1, j0 + 1);
}
```
```cuda solution
__host__ __device__ float tex2D_linear_clamp(const float *img, int w, int h, float x, float y) {
    float u = x - 0.5f, v = y - 0.5f;
    int i0 = (int)floorf(u), j0 = (int)floorf(v);
    float a = u - i0, b = v - j0;
    auto at = [&](int i, int j) {
        i = i < 0 ? 0 : (i > w - 1 ? w - 1 : i);
        j = j < 0 ? 0 : (j > h - 1 ? h - 1 : j);
        return img[j * w + i];
    };
    return (1 - a) * (1 - b) * at(i0, j0) + a * (1 - b) * at(i0 + 1, j0) +
           (1 - a) * b * at(i0, j0 + 1) + a * b * at(i0 + 1, j0 + 1);
}
```
```cuda tests
int main() {
    // 3 x 2 image:  0 10 20
    //              30 40 50
    float img[6] = {0, 10, 20, 30, 40, 50};
    CHECK_DBL(tex2D_linear_clamp(img, 3, 2, 0.5f, 0.5f), 0.0, 1e-5);     // centre of (0,0)
    CHECK_DBL(tex2D_linear_clamp(img, 3, 2, 2.5f, 1.5f), 50.0, 1e-5);    // centre of (2,1)
    CHECK_DBL(tex2D_linear_clamp(img, 3, 2, 1.0f, 0.5f), 5.0, 1e-5);     // halfway along x
    CHECK_DBL(tex2D_linear_clamp(img, 3, 2, 1.5f, 1.0f), 25.0, 1e-5);    // halfway along y
    CHECK_DBL(tex2D_linear_clamp(img, 3, 2, -3.0f, 0.5f), 0.0, 1e-5);    // clamped on the left
    CHECK_DBL(tex2D_linear_clamp(img, 3, 2, 9.0f, 9.0f), 50.0, 1e-5);    // clamped corner
    CHECK_DBL(tex2D_linear_clamp(img, 3, 2, 3.0f, 0.5f), 20.0, 1e-5);    // right edge
    return CM_DONE();
}
```
- **L2** Shift by half a texel so that the centres land on integers. Without this (the starter) every sample is displaced by half a pixel: the centre of element (0, 0) returned a blend of four elements instead of 0.
- **L3–L4** The integer part picks the top-left of the four surrounding centres; the fractional parts are the weights.
- **L5–L9** Clamp addressing: an index outside the image reads the nearest edge element. The starter read outside the array for coordinates past the edges.
- **L10–L11** Bilinear blend of the four neighbours. On the GPU `a` and `b` would first be rounded to multiples of 1/256.
:::

## 28.2 Surface objects

Textures are **read-only** within a kernel (writes to the underlying array become visible to texture reads only in a later kernel). To **write** to a CUDA array, use a **surface object**: created like a texture object but without filtering or address modes, and accessed with `surf2Dread` / `surf2Dwrite` (also 1-D, 3-D and layered forms). The array must be allocated with `cudaArraySurfaceLoadStore`.

```cuda gpu
#include <cstdio>

__global__ void gradient(cudaSurfaceObject_t surf, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < w && y < h) surf2Dwrite((float)(x + y), surf, x * sizeof(float), y);   // x is in BYTES
}

int main() {
    const int w = 64, h = 32;
    cudaChannelFormatDesc fmt = cudaCreateChannelDesc<float>();
    cudaArray_t arr;
    cudaMallocArray(&arr, &fmt, w, h, cudaArraySurfaceLoadStore);
    cudaResourceDesc res = {};
    res.resType = cudaResourceTypeArray;
    res.res.array.array = arr;
    cudaSurfaceObject_t surf;
    cudaCreateSurfaceObject(&surf, &res);
    gradient<<<dim3(w / 16, h / 16), dim3(16, 16)>>>(surf, w, h);
    float out[w * h];
    cudaMemcpy2DFromArray(out, w * sizeof(float), arr, 0, 0, w * sizeof(float), h, cudaMemcpyDeviceToHost);
    printf("out[31][63] = %.0f (expect 94)\n", out[31 * w + 63]);
    cudaDestroySurfaceObject(surf);
    cudaFreeArray(arr);
}
```

Two traps: the **x coordinate of a surface access is in bytes**, not elements (so `x * sizeof(float)`), while y and z are in rows and slices; and out-of-range accesses are controlled by a final argument (`cudaBoundaryModeTrap` by default, which aborts the kernel; `cudaBoundaryModeClamp` or `cudaBoundaryModeZero` instead). A common pattern is a ping-pong of two arrays, one read as a texture (with filtering) and one written as a surface, swapped every step: for example in semi-Lagrangian fluid advection, where each cell traces backwards along the velocity and samples the old field at a non-integer position.

:::quiz single
A kernel writes element (x, y) of a `float` CUDA array with `surf2Dwrite(v, surf, x, y)`. What's wrong?
- [ ] Nothing
- [x] The x coordinate must be in bytes: `x * sizeof(float)`
- [ ] y must be in bytes too
- [ ] Surfaces can't be written from kernels
> Only the x (innermost) coordinate of surface functions is a byte offset.
:::

## 28.3 The driver API

Everything so far used the **runtime API** (`cuda*` functions, `<<<>>>`). Underneath it is the **driver API** (`cu*` functions, in `cuda.h`, linked with `-lcuda`), which the runtime itself is built on. It's more verbose but gives explicit control over:

- **contexts** (`CUcontext`): the GPU-side state of a process on a device (its memory allocations, loaded modules, streams). The runtime silently creates and uses one **primary context** per device; the driver API lets you create others or select one explicitly;
- **modules** (`CUmodule`): units of device code loaded **at run time** from PTX, cubin or fatbin, from a file (`cuModuleLoad`) or memory (`cuModuleLoadData`), and their functions (`cuModuleGetFunction`), global variables (`cuModuleGetGlobal`) and textures;
- **launches** (`cuLaunchKernel`) with the grid, block, shared memory, stream and an array of pointers to the arguments.

The typical flow of a driver-API program:

```cuda gpu
// nvcc-flags: -lcuda
#include <cstdio>
#include <cuda.h>

#define CU(x) do { CUresult r = (x); if (r != CUDA_SUCCESS) { const char *s; cuGetErrorString(r, &s); \
                    printf("%s failed: %s\n", #x, s); return 1; } } while (0)

// PTX for: extern "C" __global__ void add1(int *p) { p[threadIdx.x] += 1; }
const char *ptx = R"(
.version 7.0
.target sm_52
.address_size 64
.visible .entry add1(.param .u64 p) {
    .reg .b32 %r<3>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [p];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd3, %r1, 4;
    add.s64 %rd2, %rd2, %rd3;
    ld.global.u32 %r2, [%rd2];
    add.s32 %r2, %r2, 1;
    st.global.u32 [%rd2], %r2;
    ret;
}
)";

int main() {
    CUdevice dev;
    CUcontext ctx;
    CUmodule mod;
    CUfunction fn;
    CU(cuInit(0));                                   // must be first
    CU(cuDeviceGet(&dev, 0));
    CU(cuDevicePrimaryCtxRetain(&ctx, dev));         // the same context the runtime would use
    CU(cuCtxSetCurrent(ctx));
    CU(cuModuleLoadData(&mod, ptx));                 // JIT-compiles the PTX for this GPU
    CU(cuModuleGetFunction(&fn, mod, "add1"));
    CUdeviceptr d;
    int h[32] = {};
    CU(cuMemAlloc(&d, sizeof h));
    CU(cuMemcpyHtoD(d, h, sizeof h));
    void *args[] = {&d};                             // pointers TO the arguments
    CU(cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, nullptr, args, nullptr));
    CU(cuMemcpyDtoH(h, d, sizeof h));
    printf("h[31] = %d\n", h[31]);
    cuMemFree(d);
    cuModuleUnload(mod);
    cuDevicePrimaryCtxRelease(dev);
}
```

Things to know:

- **`kernelParams` holds pointers to the arguments**, not the arguments: `&d`, not `d`. Getting this wrong passes an address where the kernel expects a value.
- Names: a `__global__` function compiled as C++ has a **mangled** name (`_Z4add1Pi`); declare it `extern "C"` to look it up as `add1`, or get the mangled name from NVRTC (next section).
- **Mixing with the runtime.** The runtime uses the device's primary context, so retaining it with `cuDevicePrimaryCtxRetain` (or simply calling any runtime function first, as the project does with `cudaFree(0)`) lets both APIs share allocations, streams and events: a `CUdeviceptr` is the same address as a runtime pointer, and `cudaStream_t` and `CUstream` are interchangeable. Contexts created with `cuCtxCreate` are separate, and switching between contexts is costly.
- From CUDA 12 the runtime also has **`cudaLibraryLoadData` / `cudaLibraryGetKernel` / `cudaLaunchKernel`** ("context-independent loading"), so you can load modules without touching the driver API at all, and `cudaGetDriverEntryPoint` gives access to any driver function without linking `-lcuda`.

**Who uses it.** Language bindings and JIT systems (CuPy, Numba, PyTorch's inductor, Julia, JAX/XLA load generated PTX or cubins this way), plugins that must coexist with other GPU code in one process, and programs that manage multiple contexts explicitly.

:::quiz single
A kernel takes `(float *x, int n)`. How must `kernelParams` be built for `cuLaunchKernel`?
- [ ] `void *args[] = {x, (void *)n};`
- [x] `void *args[] = {&x, &n};`
- [ ] `void *args[] = {x, &n};`
- [ ] `int args[] = {n};`
> Each entry points to the argument's value; the driver copies sizeof(parameter) bytes from it.
:::

:::quiz multi
Which statements about the driver API are true?
- [x] The runtime API is built on top of it
- [x] It can load device code at run time from PTX in memory
- [x] Runtime and driver API code share allocations when they use the device's primary context
- [ ] A `CUdeviceptr` from `cuMemAlloc` can't be passed to a `<<<>>>` kernel
> A device pointer is a device pointer; only separate contexts are isolated from each other.
:::

## 28.4 Run-time compilation with NVRTC

**NVRTC** (`nvrtc.h`, `-lnvrtc`) is a library that compiles CUDA C++ source held in a string into PTX (or directly into cubin) **while the program runs**. Combined with the driver API (or `cudaLibraryLoadData`), it lets a program generate kernels it couldn't know about at build time.

```cuda norun
nvrtcProgram prog;
nvrtcCreateProgram(&prog, source, "kernel.cu", 0, nullptr, nullptr);
const char *opts[] = {"--gpu-architecture=compute_75", "-DTILE=32", "--use_fast_math"};
nvrtcResult r = nvrtcCompileProgram(prog, 3, opts);
// always read the log: it has the compiler's errors and warnings
size_t n; nvrtcGetProgramLogSize(prog, &n); std::string log(n, '\0'); nvrtcGetProgramLog(prog, &log[0]);
size_t sz; nvrtcGetPTXSize(prog, &sz); std::string ptx(sz, '\0'); nvrtcGetPTX(prog, &ptx[0]);
nvrtcDestroyProgram(&prog);
cuModuleLoadData(&mod, ptx.c_str());                // JIT the PTX for this GPU
```

**Why do it?**

- **Specialisation by constants.** Values known only at run time (a stencil's coefficients, matrix dimensions, a tile size chosen for the GPU found, a user's formula) become compile-time constants, so the compiler can unroll loops, fold arithmetic and keep arrays in registers. The project bakes a polynomial's coefficients into the kernel with `-D` options.
- **Code generation.** Expression templates, fused element-wise kernels (CuPy's `ElementwiseKernel`, PyTorch's fusers), domain-specific languages and physics codes that generate a kernel for each model all compile generated source.
- **Templates with run-time types.** `nvrtcAddNameExpression(prog, "scale<float, 4>")` asks NVRTC to instantiate a template; after compiling, `nvrtcGetLoweredName` returns the mangled name to pass to `cuModuleGetFunction`.

**Options.** `--gpu-architecture=compute_XX` produces PTX (portable, JIT-compiled at load); `--gpu-architecture=sm_XX` produces a **cubin** for exactly that GPU (get it with `nvrtcGetCUBIN`, no JIT at load). Also `-D`, `-I` (NVRTC has no file system access to system headers by default: pass headers as strings in `nvrtcCreateProgram`, or add include paths), `-std=c++17`, `--use_fast_math`, `-lineinfo`, `-G`.

**Costs and caching.** Compiling takes tens to hundreds of milliseconds (more with heavy headers), so never compile in a hot loop. Cache compiled code keyed by **everything that affects it**: the source, every option, the target architecture and the NVRTC version. In memory that's a hash map from key to `CUfunction`; across runs, save the PTX or cubin to disk. (The driver separately caches PTX-to-SASS JIT results in `~/.nv/ComputeCache`.)

**Linking.** NVRTC compiles one translation unit. To link several pieces, or to link generated code with a precompiled library of device functions, use **nvJitLink** (`nvJitLinkCreate`, `nvJitLinkAddData`, `nvJitLinkComplete`, `nvJitLinkGetLinkedCubin`), which also supports link-time optimisation across them.

**Static linking.** NVRTC is a large library (tens of megabytes with its builtins). It can also be linked statically (`-lnvrtc_static -lnvrtc-builtins_static -lnvptxcompiler_static`), which the course's runner needs because its machines have no `libnvrtc.so` at run time; most systems with a CUDA toolkit installed simply use `-lnvrtc`.

:::quiz multi
Which belong in the cache key for a kernel compiled at run time with NVRTC?
- [x] The source text
- [x] Every compile option, including `-D` definitions
- [x] The GPU architecture compiled for
- [x] The NVRTC version
- [ ] The kernel's launch configuration
> Anything that can change the generated code belongs in the key; the launch configuration doesn't affect compilation.
:::

:::exercise A cache key for run-time compilation
Write `uint64_t jit_cache_key(const char *src, const char *const *opts, int nopts, int sm)` returning a 64-bit **FNV-1a** hash of everything that determines the compiled code: the source, then each option, then the architecture `sm`. FNV-1a starts from `h = 14695981039346656037` and for each byte does `h ^= byte; h *= 1099511628211`. Hash a **zero byte after the source and after each option**, so that splitting text differently between them changes the key, and finally hash the four bytes of `sm` (least significant first).
```cuda starter
#include <cstdint>

static void fnv(uint64_t &h, unsigned char c) { h ^= c; h *= 1099511628211ull; }

uint64_t jit_cache_key(const char *src, const char *const *opts, int nopts, int sm) {
    uint64_t h = 14695981039346656037ull;
    for (const char *p = src; *p; p++) fnv(h, *p);
    return h;
}
```
```cuda solution
#include <cstdint>

static void fnv(uint64_t &h, unsigned char c) { h ^= c; h *= 1099511628211ull; }

uint64_t jit_cache_key(const char *src, const char *const *opts, int nopts, int sm) {
    uint64_t h = 14695981039346656037ull;
    for (const char *p = src; *p; p++) fnv(h, *p);
    fnv(h, 0);
    for (int k = 0; k < nopts; k++) {
        for (const char *p = opts[k]; *p; p++) fnv(h, *p);
        fnv(h, 0);
    }
    for (int b = 0; b < 4; b++) fnv(h, (sm >> (8 * b)) & 0xff);
    return h;
}
```
```cuda tests
int main() {
    const char *src = "extern \"C\" __global__ void k(float *x) { x[0] = A; }";
    const char *o1[] = {"-DA=1.0f", "--use_fast_math"};
    const char *o2[] = {"-DA=2.0f", "--use_fast_math"};
    const char *o3[] = {"-DA=1.0f"};
    const char *s1[] = {"-DA=1.0f-", "DB"};
    const char *s2[] = {"-DA=1.0f", "-DB"};
    uint64_t k1 = jit_cache_key(src, o1, 2, 75);
    CHECK_INT(k1 == jit_cache_key(src, o1, 2, 75), 1);            // deterministic
    CHECK_INT(k1 != jit_cache_key(src, o2, 2, 75), 1);            // a different constant
    CHECK_INT(k1 != jit_cache_key(src, o3, 1, 75), 1);            // a missing option
    CHECK_INT(k1 != jit_cache_key(src, o1, 2, 80), 1);            // another GPU
    CHECK_INT(jit_cache_key(src, s1, 2, 75) != jit_cache_key(src, s2, 2, 75), 1);   // same bytes, split differently
    CHECK_INT(jit_cache_key("", nullptr, 0, 0) == 0xe4bc4fd9252be94full, 1);        // known value
    return CM_DONE();
}
```
- **L3** One FNV-1a step: XOR the byte in, multiply by the FNV prime (arithmetic wraps modulo 2⁶⁴).
- **L6–L8** Start from the offset basis and hash the source followed by a terminator.
- **L9–L12** Hash each option with its own terminator. The starter hashed only the source, so changing `-DA=1.0f` to `-DA=2.0f` returned the cached kernel with the **old** constant baked in, a silent wrong answer. Without the terminators, `{"-DA=1.0f-", "DB"}` and `{"-DA=1.0f", "-DB"}` would hash the same bytes.
- **L13** The architecture: PTX for compute_75 and a cubin for sm_80 are different code.
- In a real cache also include the NVRTC version (`nvrtcVersion`) and the content of any headers passed in, and keep the full key text next to the hash to rule out collisions.
:::

## 28.5 Graphics interop

A simulation that renders its results, or a renderer that post-processes frames with CUDA, shouldn't copy data GPU → CPU → GPU between the two. **Interop** APIs let CUDA and a graphics API use the **same GPU memory**.

**OpenGL.** Register a GL buffer or texture with CUDA once, then map it around each CUDA use:

```cuda norun
// once, after creating the GL buffer object vbo
cudaGraphicsResource_t res;
cudaGraphicsGLRegisterBuffer(&res, vbo, cudaGraphicsRegisterFlagsWriteDiscard);

// every frame
cudaGraphicsMapResources(1, &res, stream);           // GL must not use it now
float4 *pos; size_t bytes;
cudaGraphicsResourceGetMappedPointer((void **)&pos, &bytes, res);
update_particles<<<grid, block, 0, stream>>>(pos, n, dt);
cudaGraphicsUnmapResources(1, &res, stream);         // GL may use it again
glDrawArrays(GL_POINTS, 0, n);                       // draws what the kernel wrote

// at exit
cudaGraphicsUnregisterResource(res);
```

For a GL texture use `cudaGraphicsGLRegisterImage` and `cudaGraphicsSubResourceGetMappedArray`, which gives a CUDA array to read through a texture object or write through a surface object (Sections 28.1–28.2). Mapping and unmapping are the synchronisation points: they order the CUDA work in `stream` against the GL work. Registration is expensive, so do it once, not per frame.

**Vulkan and Direct3D 12.** Modern APIs use **external memory** and **external semaphores**: the graphics API allocates memory as exportable and gives CUDA an OS handle (a file descriptor on Linux, an NT handle on Windows); CUDA imports it with `cudaImportExternalMemory` and `cudaExternalMemoryGetMappedBuffer` (or `...GetMappedMipmappedArray`). Synchronisation is explicit: semaphores imported with `cudaImportExternalSemaphore`, which CUDA waits on and signals in a stream (`cudaWaitExternalSemaphoresAsync`, `cudaSignalExternalSemaphoresAsync`) while Vulkan does the same in its queues. NVIDIA's `simpleVulkan` and `vulkanImageCUDA` samples are complete examples.

None of this can run on the course's runner (there is no display or graphics API on it), but the pattern, *register once, then map/use/unmap or wait/use/signal each frame*, is the whole idea.

:::quiz single
In OpenGL interop, why must a resource be unmapped before `glDrawArrays` uses it?
- [ ] Unmapping copies the data back to the CPU
- [x] Unmapping orders the CUDA work before the subsequent GL work and gives the resource back to GL
- [ ] Mapped resources are in a different memory
- [ ] It frees the CUDA allocation
> Map and unmap are the hand-over points between the two APIs; no copy is made.
:::

## 28.6 Virtual memory management

`cudaMalloc` does two things at once: it reserves a range of **virtual addresses** and backs it with **physical memory**. The **virtual memory management** (VMM) driver API, from CUDA 10.2, separates them:

| Step | Call | Effect |
|---|---|---|
| 1 | `cuMemGetAllocationGranularity` | the unit everything must be a multiple of (2 MiB on the T4) |
| 2 | `cuMemAddressReserve` | reserve a range of virtual addresses: no memory used |
| 3 | `cuMemCreate` | allocate physical memory, returning a handle |
| 4 | `cuMemMap` | map the physical memory to part of the reserved range |
| 5 | `cuMemSetAccess` | allow devices to read/write that part (until then, access faults) |
| … | `cuMemUnmap`, `cuMemRelease`, `cuMemAddressFree` | undo, in reverse order |

What this makes possible:

- **Growable buffers without copying.** Reserve a big range once (say 64 GiB of addresses, which costs nothing), map physical chunks onto its end as the data grows. The buffer's address never changes, so pointers into it stay valid, and nothing is copied: compare `std::vector`'s grow-by-copy, which on a GPU means a new allocation, a device copy and a free, and temporarily twice the memory. The project grows a buffer this way.
- **Control of access.** `cuMemSetAccess` can give access to some GPUs and not others, or make memory read-only, per mapping.
- **Sharing between processes.** `cuMemCreate` with `requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR` lets `cuMemExportToShareableHandle` produce a file descriptor that another process (passed over a Unix socket) imports with `cuMemImportFromShareableHandle` and maps into its own address space. (The older `cudaIpcGetMemHandle` / `cudaIpcOpenMemHandle` does the same for whole `cudaMalloc` allocations.)
- **Multi-GPU and fabric memory.** Physical memory can live on one GPU and be mapped into a range that also contains memory from others, and on NVLink systems a handle can be shared across nodes (`CU_MEM_HANDLE_TYPE_FABRIC`).
- **Custom allocators.** Frameworks like PyTorch use VMM ("expandable segments") to grow memory pools without fragmentation.

**The stream-ordered allocator.** For the common need, fast allocation that's cheap enough to do inside a loop, you don't need VMM: `cudaMallocAsync(&p, bytes, stream)` and `cudaFreeAsync(p, stream)` (CUDA 11.2+) allocate from a **memory pool** in stream order. A free followed by an allocation in the same stream can reuse the memory immediately, without synchronising the device the way `cudaFree` does. Tune the pool with `cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &bytes)`: by default the pool returns memory to the system at every synchronisation, so set a threshold to keep it. Allocations made with `cudaMallocAsync` can also be captured in CUDA graphs (Module 19).

```cuda gpu
#include <cstdio>

__global__ void touch(float *x, int n) { for (int i = threadIdx.x; i < n; i += blockDim.x) x[i] = i; }

int main() {
    cudaStream_t s;
    cudaStreamCreate(&s);
    cudaMemPool_t pool;
    cudaDeviceGetDefaultMemPool(&pool, 0);
    unsigned long long keep = 1ull << 30;                     // keep up to 1 GiB cached in the pool
    cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep);
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    for (int pass = 0; pass < 2; pass++) {
        cudaEventRecord(a, s);
        for (int it = 0; it < 1000; it++) {                   // a temporary buffer every iteration
            float *tmp;
            cudaMallocAsync(&tmp, 1 << 22, s);
            touch<<<1, 256, 0, s>>>(tmp, 1024);
            cudaFreeAsync(tmp, s);
        }
        cudaEventRecord(b, s);
        cudaEventSynchronize(b);
        float ms;
        cudaEventElapsedTime(&ms, a, b);
        printf("pass %d: 1000 x (allocate 4 MiB, kernel, free) in %.2f ms\n", pass, ms);
    }
}
```

:::quiz multi
What does the virtual memory management API make possible that `cudaMalloc` doesn't?
- [x] Reserving addresses without using memory
- [x] Growing a buffer in place, keeping its address and copying nothing
- [x] Sharing physical memory with another process through a file descriptor
- [ ] Allocating sizes that aren't multiples of the granularity
> Sizes and offsets for cuMemCreate and cuMemMap must be multiples of the granularity.
:::

:::exercise Growing a buffer with virtual memory
A growable buffer reserves `reserved` bytes of addresses and has `mapped` bytes mapped (always a multiple of the granularity `gran`). Write `size_t bytes_to_map(size_t mapped, size_t needed, size_t gran, size_t reserved)` returning how many **more** bytes must be mapped so that at least `needed` bytes are usable: 0 if `needed ≤ mapped`; otherwise the shortfall rounded **up** to a multiple of `gran`; and 0 if the result would go past `reserved` (the caller must then reserve a bigger range).
```cuda starter
#include <cstddef>

size_t bytes_to_map(size_t mapped, size_t needed, size_t gran, size_t reserved) {
    size_t extra = (needed - mapped) / gran * gran + gran;
    return extra;
}
```
```cuda solution
#include <cstddef>

size_t bytes_to_map(size_t mapped, size_t needed, size_t gran, size_t reserved) {
    if (needed <= mapped) return 0;
    size_t extra = (needed - mapped + gran - 1) / gran * gran;
    if (mapped + extra > reserved) return 0;
    return extra;
}
```
```cuda tests
int main() {
    const size_t G = 2u << 20, R = 1ull << 30;                 // 2 MiB granularity, 1 GiB reserved
    CHECK_INT((long long)bytes_to_map(0, 1, G, R), (long long)G);
    CHECK_INT((long long)bytes_to_map(0, G, G, R), (long long)G);             // exact multiple: one chunk
    CHECK_INT((long long)bytes_to_map(G, G + 1, G, R), (long long)G);
    CHECK_INT((long long)bytes_to_map(4 * G, 3 * G, G, R), 0);              // already enough
    CHECK_INT((long long)bytes_to_map(4 * G, 4 * G, G, R), 0);
    CHECK_INT((long long)bytes_to_map(0, 5 * G + 7, G, R), (long long)(6 * G));
    CHECK_INT((long long)bytes_to_map(R - G, R + 1, G, R), 0);              // would pass the reservation
    CHECK_INT((long long)bytes_to_map(R - G, R, G, R), (long long)G);
    return CM_DONE();
}
```
- **L4** Nothing to do if the mapped part is already big enough. In the starter `needed - mapped` underflowed (size_t is unsigned) to a huge number when `needed < mapped`.
- **L5** Round the shortfall up. The starter's "divide, multiply, add one granule" maps an unnecessary extra chunk when the shortfall is an exact multiple (asking for exactly 2 MiB mapped 4 MiB).
- **L6** Mapping past the reserved range would fail (or overlap another reservation); report it so the caller can reserve a bigger range and remap the existing chunks there, which, with VMM, still copies nothing.
:::

## 28.7 The Nsight tools hands-on

Module 18 explained what to measure; here is how to drive the tools themselves on your own machine (the browser runner can't run them). Both have a command line for collecting and a GUI for exploring; collect on the GPU machine, open the report anywhere.

**Nsight Systems: the timeline.**

```text
nsys profile -o run1 --trace=cuda,nvtx,osrt --cuda-memory-usage=true ./app
nsys stats run1.nsys-rep            # text summary: top kernels, memcpy, API calls
nsys-ui run1.nsys-rep               # the GUI
```

In the GUI's timeline, from top to bottom:

- **CPU threads** with the **CUDA API** row: every `cudaMemcpy`, `cudaLaunchKernel`, `cudaDeviceSynchronize` as a bar. Long synchronisation bars mean the CPU is waiting for the GPU; short launches with gaps between them on the GPU mean the CPU can't launch fast enough (Module 19's case for graphs).
- **NVTX** rows: your own named ranges (`nvtxRangePushA("solve")` / `nvtxRangePop()`, header `nvtx3/nvToolsExt.h`), the best way to map the timeline to phases of your program.
- **The GPU**: rows for **kernels** and **memory** (HtoD, DtoH, memset), split per **stream**. Look for: gaps where the GPU is idle; copies that don't overlap kernels when they could (Module 19); many tiny kernels; unexpected pageable copies (shown as such in the tooltip); unified-memory page faults (with `--cuda-um-cpu-page-faults=true --cuda-um-gpu-page-faults=true`).

Select a kernel to see its grid, block, registers and duration; right-click it, *Analyze the selected kernel with Nsight Compute*, to get the command line for the next step. Zoom with Ctrl + scroll, and select a range to see statistics for just that range.

**Nsight Compute: one kernel in depth.**

```text
ncu --set full -k regex:matmul --launch-skip 2 --launch-count 1 -o mm ./app
ncu-ui mm.ncu-rep
```

`-k` picks kernels by name, `--launch-skip` skips warm-up launches, and `--set full` collects every section (slower: the kernel is replayed many times). The GUI's **Details** page shows sections in order of how you should read them:

1. **GPU Speed Of Light Throughput**: compute and memory throughput as a percentage of peak. If one is near 100 %, that's the bound; if both are low, the problem is latency (occupancy, dependencies, too few threads). The **roofline** chart places the kernel against the device's ridge point (Module 18).
2. **Memory Workload Analysis**: a chart of data flowing between L1, L2 and DRAM with hit rates, and tables of sectors per request (4 for a fully coalesced 32-bit warp access; more means wasted bandwidth: Module 7) and shared-memory bank conflicts (Module 8).
3. **Compute Workload Analysis**: utilisation of each pipeline (FMA, ALU, tensor, FP64, load/store).
4. **Occupancy**: theoretical and achieved, and which resource (registers, shared memory, block size) limits it, with a calculator to try other values (Module 6).
5. **Warp State Statistics**: why warps were stalled (waiting on memory: *long scoreboard*; barriers: *barrier*; instruction dependencies: *wait*, *short scoreboard*). This tells you what to fix.
6. **Source Counters** and the **Source** page: with `-lineinfo` in the build, metrics per line of CUDA source next to the PTX and SASS, so you can find the exact load that's uncoalesced or the line where warps stall.

Each section ends with **rules**: highlighted findings with an estimated speed-up ("uncoalesced global accesses: 75 % of sectors are excess"). Read them, but check them against the numbers.

**Baselines.** The most useful habit: after a first profile, click *Add Baseline*; profile the changed kernel; every metric then shows the difference from the baseline in colour. This turns "is it faster and why?" into one screen. Keep the reports of each optimisation step, as the course's matrix-multiplication module (15) did with timings.

**Other tools.** `compute-sanitizer` (memcheck, racecheck, initcheck, synccheck: Module 4), `cuda-gdb` for stepping through device code (build with `-G`), and Nsight Visual Studio Code Edition and Nsight Visual Studio Edition, which integrate debugging into those editors.

:::quiz single
Nsight Systems shows the GPU idle between short kernels while the CPU's CUDA API row is full of launch calls. What's the most likely remedy?
- [ ] Increase occupancy
- [x] Reduce launch overhead: fuse kernels, use CUDA graphs, or make each kernel do more work
- [ ] Use pinned memory
- [ ] Use a texture object
> The GPU is waiting for the CPU to submit work, not limited by its own resources.
:::

:::quiz multi
Nsight Compute's Speed Of Light section shows compute 18 % and memory 22 % of peak. What do you look at next?
- [x] Occupancy
- [x] Warp state statistics (stall reasons)
- [ ] Nothing: the kernel is near its roofline bound
- [x] Whether the grid has enough blocks to fill the GPU
> Both throughputs low means the kernel is latency-bound: too little parallelism or long dependency chains.
:::

## Module project: textures, run-time compilation and virtual memory on one GPU

**Goal.** One program that uses three specialised APIs on the T4 and checks each one against a reference:

1. **Texture object.** Upscale a 512 × 512 image to 2048 × 2048 by bilinear interpolation twice: with a texture object (the hardware does the interpolation and the boundary clamping) and with a hand-written kernel doing the same arithmetic. Compare speed and results.
2. **NVRTC and the driver API.** Compile a kernel from a string at run time, with the coefficients of a polynomial 2x² − 3x + 1 baked in through `-D` options, load the PTX as a module, launch it with `cuLaunchKernel` on driver-API memory and check a million results.
3. **Virtual memory.** Reserve 1 GiB of addresses, grow a buffer in four chunks by mapping physical memory onto the end of the range, fill the whole buffer with one call (which only works because it is contiguous), and read back its last element.

It's a GPU program: open it in the playground and press Run. The first line tells the runner to link the driver API and NVRTC (statically, since the runner has no shared NVRTC library).

:::answer Full solution with line-by-line explanation
```cuda gpu
// nvcc-flags: -lcuda -lnvrtc_static -lnvrtc-builtins_static -lnvptxcompiler_static
#include <cstdio>
#include <cmath>
#include <vector>
#include <cuda.h>
#include <nvrtc.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)
#define CU(x) do { CUresult r = (x); if (r != CUDA_SUCCESS) { const char *s; cuGetErrorString(r, &s); printf("%s: %s\n", #x, s); return 1; } } while (0)
#define NV(x) do { nvrtcResult r = (x); if (r != NVRTC_SUCCESS) { printf("%s: %s\n", #x, nvrtcGetErrorString(r)); return 1; } } while (0)

// ---------- 1. texture objects: hardware bilinear filtering ----------
__global__ void resize_tex(cudaTextureObject_t tex, float *out, int W, int H, float sx, float sy) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < W && y < H) out[y * W + x] = tex2D<float>(tex, (x + 0.5f) * sx, (y + 0.5f) * sy);
}

__global__ void resize_manual(const float *in, int w, int h, float *out, int W, int H, float sx, float sy) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float u = (x + 0.5f) * sx - 0.5f, v = (y + 0.5f) * sy - 0.5f;
    int x0 = (int)floorf(u), y0 = (int)floorf(v);
    float a = u - x0, b = v - y0;
    auto at = [&](int i, int j) { i = min(max(i, 0), w - 1); j = min(max(j, 0), h - 1); return in[j * w + i]; };
    out[y * W + x] = (1 - a) * (1 - b) * at(x0, y0) + a * (1 - b) * at(x0 + 1, y0) + (1 - a) * b * at(x0, y0 + 1) +
                     a * b * at(x0 + 1, y0 + 1);
}

// ---------- 2. a kernel compiled at run time by NVRTC ----------
const char *src = R"(
extern "C" __global__ void poly(const float *x, float *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = x[i]; y[i] = COEF_A * v * v + COEF_B * v + COEF_C; }
}
)";

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    CK(cudaFree(0));                                                // create the primary context

    // 1. texture: upscale a 512 x 512 image to 2048 x 2048 with bilinear interpolation
    const int w = 512, h = 512, W = 2048, H = 2048;
    std::vector<float> img(w * h);
    for (int j = 0; j < h; j++)
        for (int i = 0; i < w; i++) img[j * w + i] = sinf(i * 0.05f) * cosf(j * 0.03f);
    cudaChannelFormatDesc fmt = cudaCreateChannelDesc<float>();
    cudaArray_t arr;
    CK(cudaMallocArray(&arr, &fmt, w, h));
    CK(cudaMemcpy2DToArray(arr, 0, 0, img.data(), w * 4, w * 4, h, cudaMemcpyHostToDevice));
    cudaResourceDesc res = {};
    res.resType = cudaResourceTypeArray;
    res.res.array.array = arr;
    cudaTextureDesc td = {};
    td.addressMode[0] = td.addressMode[1] = cudaAddressModeClamp;
    td.filterMode = cudaFilterModeLinear;
    td.readMode = cudaReadModeElementType;
    td.normalizedCoords = 0;
    cudaTextureObject_t tex;
    CK(cudaCreateTextureObject(&tex, &res, &td, nullptr));
    float *in, *o1, *o2;
    CK(cudaMalloc(&in, w * h * 4)); CK(cudaMalloc(&o1, W * H * 4)); CK(cudaMalloc(&o2, W * H * 4));
    CK(cudaMemcpy(in, img.data(), w * h * 4, cudaMemcpyHostToDevice));
    dim3 blk(16, 16), grd(W / 16, H / 16);
    float sx = (float)w / W, sy = (float)h / H;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    float ms_tex = 1e9f, ms_man = 1e9f, ms;
    for (int r = 0; r < 4; r++) {
        cudaEventRecord(e0); resize_tex<<<grd, blk>>>(tex, o1, W, H, sx, sy); cudaEventRecord(e1);
        cudaEventSynchronize(e1); cudaEventElapsedTime(&ms, e0, e1); if (r) ms_tex = fminf(ms_tex, ms);
        cudaEventRecord(e0); resize_manual<<<grd, blk>>>(in, w, h, o2, W, H, sx, sy); cudaEventRecord(e1);
        cudaEventSynchronize(e1); cudaEventElapsedTime(&ms, e0, e1); if (r) ms_man = fminf(ms_man, ms);
    }
    std::vector<float> a(W * H), b(W * H);
    CK(cudaMemcpy(a.data(), o1, W * H * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), o2, W * H * 4, cudaMemcpyDeviceToHost));
    double d = 0;
    for (int i = 0; i < W * H; i++) d = fmax(d, fabs(a[i] - b[i]));
    printf("texture resize %.3f ms, manual bilinear %.3f ms, max difference %.1e\n", ms_tex, ms_man, d);

    // 2. NVRTC: compile CUDA source at run time with constants chosen now, launch via the driver API
    nvrtcProgram prog;
    NV(nvrtcCreateProgram(&prog, src, "poly.cu", 0, nullptr, nullptr));
    const char *opts[] = {"--gpu-architecture=compute_75", "-DCOEF_A=2.0f", "-DCOEF_B=-3.0f", "-DCOEF_C=1.0f"};
    nvrtcResult cr = nvrtcCompileProgram(prog, 4, opts);
    size_t logsz;
    nvrtcGetProgramLogSize(prog, &logsz);
    if (cr != NVRTC_SUCCESS) { std::vector<char> log(logsz); nvrtcGetProgramLog(prog, log.data()); printf("%s\n", log.data()); return 1; }
    size_t ptxsz;
    NV(nvrtcGetPTXSize(prog, &ptxsz));
    std::vector<char> ptx(ptxsz);
    NV(nvrtcGetPTX(prog, ptx.data()));
    nvrtcDestroyProgram(&prog);
    CUmodule mod;
    CUfunction fn;
    CU(cuModuleLoadData(&mod, ptx.data()));                         // JIT the PTX for this GPU
    CU(cuModuleGetFunction(&fn, mod, "poly"));
    int n = 1 << 20;
    std::vector<float> hx(n), hy(n);
    for (int i = 0; i < n; i++) hx[i] = (i % 100) * 0.01f;
    CUdeviceptr dx, dy;
    CU(cuMemAlloc(&dx, n * 4)); CU(cuMemAlloc(&dy, n * 4));
    CU(cuMemcpyHtoD(dx, hx.data(), n * 4));
    void *args[] = {&dx, &dy, &n};
    CU(cuLaunchKernel(fn, (n + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
    CU(cuMemcpyDtoH(hy.data(), dy, n * 4));
    int bad = 0;
    for (int i = 0; i < n; i++) bad += fabsf(hy[i] - (2 * hx[i] * hx[i] - 3 * hx[i] + 1)) > 1e-5f;
    printf("NVRTC: %zu bytes of PTX, kernel 'poly' launched with cuLaunchKernel, %d wrong of %d\n", ptxsz, bad, n);

    // 3. virtual memory management: reserve a large address range, map physical memory into it as needed
    CUdevice dev;
    CU(cuDeviceGet(&dev, 0));
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    size_t gran;
    CU(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    const size_t reserve = 1ull << 30;                              // 1 GiB of addresses, no memory yet
    CUdeviceptr base;
    CU(cuMemAddressReserve(&base, reserve, 0, 0, 0));
    CUmemAccessDesc acc = {};
    acc.location = prop.location;
    acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    std::vector<CUmemGenericAllocationHandle> chunks;
    size_t mapped = 0;
    for (int k = 0; k < 4; k++) {                                   // grow in 4 steps of 32 granules
        size_t sz = 32 * gran;
        CUmemGenericAllocationHandle hdl;
        CU(cuMemCreate(&hdl, sz, &prop, 0));
        CU(cuMemMap(base + mapped, sz, 0, hdl, 0));
        CU(cuMemSetAccess(base + mapped, sz, &acc, 1));
        chunks.push_back(hdl);
        mapped += sz;
    }
    CU(cuMemsetD32(base, 0x3f800000, mapped / 4));                  // 1.0f over the whole mapped range
    float last;
    CU(cuMemcpyDtoH(&last, base + mapped - 4, 4));
    printf("VMM: granularity %zu KiB, reserved 1 GiB, mapped %zu MiB in 4 chunks at one contiguous address, last = %.1f\n",
           gran / 1024, mapped >> 20, last);
    CU(cuMemUnmap(base, mapped));
    for (auto hdl : chunks) CU(cuMemRelease(hdl));
    CU(cuMemAddressFree(base, reserve));
    CU(cuModuleUnload(mod));
    cudaDestroyTextureObject(tex);
    cudaFreeArray(arr);
    CK(cudaGetLastError());
    printf("ok\n");
}
```
- **L1** Link flags for the runner: the driver API (`-lcuda`) and NVRTC with its builtins and PTX compiler as static libraries. On your own machine `-lcuda -lnvrtc` is enough.
- **L2–L6** Headers: `cuda.h` for the driver API, `nvrtc.h` for run-time compilation.
- **L8–L10** One checking macro per API, each with its own error type and string function.
- **L13–L16** The texture kernel: one thread per output pixel samples at its centre (x + 0.5) mapped into input coordinates by the scale factor. `tex2D` does the half-texel shift, the bilinear blend and the clamping in hardware.
- **L18–L27** The same computation by hand: shift by half a texel (Section 28.1), take the four neighbours, clamp indices to the image (the lambda `at`) and blend.
- **L30–L35** The source compiled at run time. `COEF_A`, `COEF_B` and `COEF_C` aren't defined in it: they'll come from compile options. `extern "C"` keeps the name `poly` unmangled for `cuModuleGetFunction`.
- **L39** `cudaFree(0)` makes the runtime create the device's primary context, which the driver-API calls below then use (Section 28.3); without some such call, `cuModuleLoadData` would fail with "invalid context".
- **L42–L45** A smooth test image.
- **L46–L49** A CUDA array of floats and a copy into it (source pitch, width in bytes, height).
- **L50–L59** The texture object: resource = the array; clamp addressing in both directions, linear filtering, values returned as stored, unnormalised coordinates.
- **L60–L62** Linear copies of the image for the hand-written kernel, and two output images.
- **L63–L64** 16 × 16 blocks covering the 2048 × 2048 output; each output pixel is ¼ of an input pixel.
- **L67–L73** Time each kernel four times and keep the best of the last three (the first run includes one-time costs).
- **L74–L79** Compare the two outputs element by element and print the timings and the largest difference.
- **L82–L85** Create the program from the string and compile it for the virtual architecture compute_75 (so it produces PTX), defining the three coefficients.
- **L86–L88** On failure, print the compiler log: with run-time compilation, this is where syntax errors in generated code show up.
- **L89–L93** Fetch the PTX (its size includes the terminating zero) and destroy the program.
- **L94–L97** Load the PTX into a module (the driver JIT-compiles it to SASS for the T4) and look up the kernel.
- **L98–L103** Input values 0.00 to 0.99 and two device buffers allocated through the driver API.
- **L104–L105** The argument array holds pointers to the three arguments (Section 28.3); launch 4096 blocks of 256 threads on the default stream.
- **L106–L109** Copy back (synchronous, so it waits for the kernel) and count results that differ from 2x² − 3x + 1.
- **L112–L119** Describe the physical memory: ordinary device memory on GPU 0. Ask for the granularity.
- **L120–L122** Reserve 1 GiB of addresses. Nothing is allocated yet.
- **L123–L125** The access descriptor: read-write for this GPU.
- **L126–L136** Grow the buffer four times: create 32 granules of physical memory, map them right after the part already mapped, and enable access. The handles are kept to release later.
- **L137** Fill all mapped memory with the bit pattern of 1.0f in one call: one contiguous range, although it's made of four separate physical allocations.
- **L138–L141** Read back the very last float and report.
- **L142–L144** Tear down in reverse: unmap, release the physical memory, free the address range.
- **L145–L149** Unload the module and destroy the texture; check for errors.

Output (Tesla T4):

```text
texture resize 0.135 ms, manual bilinear 0.150 ms, max difference 1.2e-07
NVRTC: 1023 bytes of PTX, kernel 'poly' launched with cuLaunchKernel, 0 wrong of 1048576
VMM: granularity 2048 KiB, reserved 1 GiB, mapped 256 MiB in 4 chunks at one contiguous address, last = 1.0
ok
```

**Textures.** The hardware-filtered resize took 0.135 ms against 0.150 ms by hand, about 10 % faster. Each kernel writes 16 MiB and reads from a 1 MiB image that stays in cache, so both are limited by writing the output; the texture version saves the index arithmetic, clamping and four separate loads. The results differ by at most 1.2 × 10⁻⁷, one rounding error of a float near 1. That's not luck: with a scale of ¼ the sample positions (x + 0.5)/4 − 0.5 are multiples of 1/8, which the hardware's 8-bit weights represent exactly. At arbitrary positions (a rotation, say) you'd see differences up to about 1/512 of the difference between neighbouring pixels.

**NVRTC.** The compiled kernel is about 1 KB of PTX, JIT-compiled at load, and all 1 048 576 results match 2x² − 3x + 1. To use different coefficients you'd compile again with other `-D` options, which is exactly why compiled kernels must be cached by their options (the exercise in Section 28.4).

**Virtual memory.** On the T4 the granularity is 2 MiB, so 32 granules make 64 MiB per chunk and four chunks make 256 MiB. Every chunk is a separate physical allocation, yet a single `cuMemsetD32` over the whole range works and the last element reads 1.0: the four chunks form one contiguous buffer at an address that never changed while it grew, which no sequence of `cudaMalloc` calls could guarantee.

**Extensions.** (1) Rotate the image by 30° using normalised coordinates and border addressing, and compare with the manual kernel to see the 8-bit weight error. (2) Replace the texture's output with a surface and do a ping-pong of a 2-D advection step. (3) Add the cache from the exercise: keep a map from key to `CUfunction` and show that the second request for the same coefficients doesn't compile. (4) Compile with `--gpu-architecture=sm_75` and `nvrtcGetCUBIN`, and time `cuModuleLoadData` for the cubin against the PTX. (5) Turn the VMM code into a `GrowableBuffer` class with `reserve`, `grow_to(bytes)` (using the second exercise) and a destructor, and use it as the output of a kernel that appends an unknown number of results.
:::
