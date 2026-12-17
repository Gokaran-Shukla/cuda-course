---
title: "GPU Programming from Python: Numba, CuPy and PyTorch"
part: Part VI · Applications and Practice
focus: ★★ Important
time: 8 h
summary: Most GPU users today write Python. How the CUDA model you've learned shows up in Python tools, and how to drop down to your own kernels when the libraries aren't enough. Numba's `@cuda.jit` kernels, with threads, shared memory and atomics written in Python; CuPy as a GPU NumPy, with elementwise, reduction and raw CUDA C++ kernels; PyTorch tensors, streams and timing, and custom CUDA operators built with `load_inline`; zero-copy interoperability through `__cuda_array_interface__` and DLPack; Triton and torch.compile; and the pitfalls (hidden synchronisation, float64 defaults, non-contiguous strides). Project: a fused bias + GELU kernel, the kind of operator worth writing by hand for a neural network, measured on the T4 against the unfused version, with CuPy and PyTorch bindings.
---

You don't need to leave Python to use the GPU well, but you do need the mental model of the previous 24 modules: kernels are launched over grids of blocks, memory traffic dominates, launches and host–device transfers have overhead, and work is asynchronous. Python tools hide the syntax, not the physics. This module maps the concepts onto Numba, CuPy and PyTorch, and shows how to call your own CUDA C++ from them.

The Python examples here can't run in the course's browser runner (it compiles CUDA C++ only); install `numba`, `cupy-cuda12x` and `torch` on a machine with an NVIDIA GPU to try them. The CUDA C++ parts, including the project's kernels, run in the playground.

## 25.1 Numba: kernels written in Python

Numba compiles a subset of Python to PTX. A kernel looks like a CUDA kernel in Python syntax:

```python
import numpy as np
from numba import cuda, float32

@cuda.jit
def saxpy(a, x, y, out):
    i = cuda.grid(1)                       # blockIdx.x * blockDim.x + threadIdx.x
    if i < x.size:                         # the usual bounds check
        out[i] = a * x[i] + y[i]

@cuda.jit
def block_sums(x, out):
    s = cuda.shared.array(256, dtype=float32)    # __shared__ float s[256]
    t = cuda.threadIdx.x
    i = cuda.grid(1)
    s[t] = x[i] if i < x.size else 0.0
    cuda.syncthreads()
    k = 128
    while k > 0:                                 # the tree reduction of Module 12
        if t < k:
            s[t] += s[t + k]
        cuda.syncthreads()
        k //= 2
    if t == 0:
        cuda.atomic.add(out, 0, s[0])

n = 1 << 20
x = cuda.to_device(np.random.rand(n).astype(np.float32))   # float32 explicitly: NumPy defaults to float64
y = cuda.to_device(np.random.rand(n).astype(np.float32))
out = cuda.device_array_like(x)
threads = 256
blocks = (n + threads - 1) // threads
saxpy[blocks, threads](np.float32(2.0), x, y, out)          # kernel[grid, block](args)
total = cuda.to_device(np.zeros(1, dtype=np.float32))
block_sums[blocks, threads](out, total)
print(total.copy_to_host()[0])
```

Everything from Parts II and III applies: coalescing, shared-memory tiling, occupancy, warp divergence. Numba compiles on the first call for each combination of argument types (seconds), so time later calls. Passing NumPy arrays directly to a kernel works but silently copies them to the GPU and back on every launch; use device arrays.

:::quiz single
What does `saxpy[blocks, threads](a, x, y, out)` do in Numba?
- [ ] Calls saxpy on the CPU with a for loop
- [x] Launches the compiled kernel with `blocks` blocks of `threads` threads, like `saxpy<<<blocks, threads>>>` in CUDA C++
- [ ] Indexes an array of kernels
- [ ] Compiles without launching
> Square brackets give the launch configuration.
:::

## 25.2 CuPy: NumPy on the GPU

CuPy mirrors the NumPy API on GPU arrays (`cp.ndarray`); most array code works by changing `np` to `cp`. Each operation is a kernel launch, so chains of small operations pay launch overhead and memory round trips, which is where custom kernels come in:

```python
import cupy as cp

x = cp.random.rand(4096, 4096, dtype=cp.float32)
b = cp.random.rand(4096, dtype=cp.float32)

y = x + b                      # one kernel, broadcasting b over rows
z = cp.tanh(y) * 0.5           # two more kernels and two more full-size temporaries

# an elementwise kernel from a C++ expression: one fused kernel, CuPy handles indexing and broadcasting
bias_tanh = cp.ElementwiseKernel('float32 x, float32 b', 'float32 z', 'z = 0.5f * tanhf(x + b)', 'bias_tanh')
z2 = bias_tanh(x, b)

# full control: a raw CUDA C++ kernel, compiled at run time by NVRTC
scale = cp.RawKernel(r"""
extern "C" __global__ void scale(const float *x, float *y, float a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i];
}""", "scale")
n = x.size
out = cp.empty_like(x)
scale(((n + 255) // 256,), (256,), (x, out, cp.float32(3.0), cp.int32(n)))   # grid, block, args
```

`cp.RawModule(code=..., options=("-std=c++17",))` compiles a whole source file with several kernels; `extern "C"` keeps the names unmangled so `get_function("name")` finds them. Arguments must have the exact C types: pass `cp.int32(n)` and `cp.float32(a)`, not Python ints and floats (which become 64-bit). Reductions have `cp.ReductionKernel`, and `cp.fuse` fuses simple Python functions of arrays into one kernel.

:::quiz multi
Which statements about CuPy are true?
- [x] Each array operation like `x + b` launches at least one kernel and allocates its result
- [x] `RawKernel` compiles CUDA C++ source at run time
- [x] Scalar kernel arguments should be passed as NumPy/CuPy scalars of the exact type, such as `cp.int32(n)`
- [ ] CuPy arrays live in host memory and are copied for each operation
> Arrays stay on the device; only explicit transfers (`cp.asnumpy`, `.get()`) copy them back.
:::

## 25.3 PyTorch: tensors, streams and custom operators

PyTorch tensors on `device="cuda"` run every operator as one or more kernels, asynchronously on the current CUDA stream. Three things matter for performance work:

- **Timing**: operations return before they finish. Use `torch.cuda.Event(enable_timing=True)` pairs, or call `torch.cuda.synchronize()` before reading a wall clock. Anything that needs a value on the host (`.item()`, `.cpu()`, `print(t)`, Python `if t > 0:`) **synchronises**, and inside a training loop such calls can dominate the time.
- **Memory**: PyTorch's caching allocator keeps freed blocks for reuse, so `nvidia-smi` shows more memory in use than your tensors need; `torch.cuda.memory_allocated()` reports the truth.
- **Fusion**: a sequence of elementwise operations reads and writes memory once per operation. `torch.compile` generates fused kernels (written in **Triton**, a Python-embedded language for block-level GPU kernels) automatically; for anything it can't handle, write a CUDA extension.

A custom operator in a few lines, compiled on first use:

```python
import torch
from torch.utils.cpp_extension import load_inline

cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

__device__ __forceinline__ float gelu(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
}

__global__ void bias_gelu_kernel(const float *x, const float *b, float *y, int rows, int cols) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i < (long long)rows * cols) y[i] = gelu(x[i] + b[i % cols]);
}

torch::Tensor bias_gelu(torch::Tensor x, torch::Tensor b) {
    TORCH_CHECK(x.is_cuda() && b.is_cuda(), "tensors must be on the GPU");
    TORCH_CHECK(x.dtype() == torch::kFloat32 && b.dtype() == torch::kFloat32, "float32 only");
    TORCH_CHECK(x.dim() == 2 && b.dim() == 1 && b.size(0) == x.size(1), "shapes (rows, cols) and (cols)");
    x = x.contiguous();                                   // the kernel assumes row-major, dense storage
    auto y = torch::empty_like(x);
    int rows = x.size(0), cols = x.size(1);
    long long n = (long long)rows * cols;
    int threads = 256, blocks = (int)((n + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream();       // launch on PyTorch's current stream
    bias_gelu_kernel<<<blocks, threads, 0, stream>>>(x.data_ptr<float>(), b.data_ptr<float>(),
                                                     y.data_ptr<float>(), rows, cols);
    return y;
}
"""
cpp_src = "torch::Tensor bias_gelu(torch::Tensor x, torch::Tensor b);"
ext = load_inline(name="bias_gelu_ext", cpp_sources=cpp_src, cuda_sources=cuda_src, functions=["bias_gelu"])

x = torch.randn(4096, 4096, device="cuda")
b = torch.randn(4096, device="cuda")
y = ext.bias_gelu(x, b)
ref = torch.nn.functional.gelu(x + b, approximate="tanh")
print((y - ref).abs().max().item())
```

The important details: validate device, dtype, shape and **contiguity** (a transposed or sliced tensor has strides, not dense rows); launch on `getCurrentCUDAStream()` so the kernel is ordered with the surrounding PyTorch operations; allocate outputs with PyTorch so its allocator manages them. For training, wrap the operator in a `torch.autograd.Function` with a backward kernel.

:::quiz single
Why does the extension launch its kernel on `at::cuda::getCurrentCUDAStream()` rather than the default stream?
- [ ] The default stream is slower
- [x] So it's ordered correctly with the PyTorch operations around it, which run on PyTorch's current stream (not necessarily stream 0)
- [ ] Custom kernels can't use stream 0
- [ ] To use tensor cores
> Mixing streams without synchronisation can read data before it's written.
:::

:::quiz multi
Which of these force a host–device synchronisation in a PyTorch training loop?
- [x] `loss.item()`
- [x] `print(tensor)`
- [x] `if (t > 0).any():` on a CUDA tensor
- [ ] `y = x @ w` on CUDA tensors
> The matrix multiply is queued asynchronously; the others need a value on the host.
:::

## 25.4 Interoperability and strides

Libraries share GPU memory without copies through two protocols:

- `__cuda_array_interface__` (a dict with pointer, shape, strides, dtype): Numba, CuPy and PyTorch all accept each other's arrays.
- **DLPack**: `torch.from_dlpack(cupy_array)`, `cp.from_dlpack(torch_tensor)`, `jax.dlpack`, zero-copy.

Each framework uses its own streams, so synchronise (or pass a stream) when handing data from one to another.

**Strides.** A Python array is a pointer plus shape plus **strides** (the step, in elements or bytes, along each dimension). Transposes, slices and broadcasting only change the strides. A kernel that assumes dense row-major storage computes garbage on such views: either make the input contiguous first (`.contiguous()`, `cp.ascontiguousarray`), which costs a copy, or index with the strides.

:::exercise A stride-aware kernel
Python arrays may be non-contiguous. Write `scale2d(const float *x, float *y, int rows, int cols, long long sr, long long sc, float a)` computing `y[r][c] = a * x[r][c]` for a `rows × cols` view of `x` whose element (r, c) is at `x[r * sr + c * sc]` (strides in elements). The output `y` is dense row-major. Use a 2-D grid with x for columns.
```cuda starter
__global__ void scale2d(const float *x, float *y, int rows, int cols, long long sr, long long sc, float a) {
    int c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < rows && c < cols) y[(long long)r * cols + c] = a * x[(long long)r * cols + c];
}
```
```cuda solution
__global__ void scale2d(const float *x, float *y, int rows, int cols, long long sr, long long sc, float a) {
    int c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < rows && c < cols) y[(long long)r * cols + c] = a * x[r * sr + c * sc];
}
```
```cuda tests
int main() {
    const int R = 7, C = 5;                                 // the source is a dense C x R array
    float *base, *y;
    cudaMallocManaged(&base, R * C * sizeof(float));
    cudaMallocManaged(&y, R * C * sizeof(float));
    for (int i = 0; i < R * C; i++) base[i] = (float)i;
    // view = transpose of the C x R array: element (r, c) is base[c * R + r]  ->  sr = 1, sc = R
    scale2d<<<dim3(1, 1), dim3(8, 8)>>>(base, y, R, C, 1, R, 2.0f);
    CHECK_CUDA(cudaDeviceSynchronize());
    int bad = 0;
    for (int r = 0; r < R; r++)
        for (int c = 0; c < C; c++) bad += y[r * C + c] != 2.0f * (c * R + r);
    CHECK_INT(bad, 0);
    // a dense view still works: sr = C, sc = 1
    scale2d<<<dim3(1, 1), dim3(8, 8)>>>(base, y, R, C, C, 1, 1.0f);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_DBL(y[3 * C + 4], 3 * C + 4, 0);
    return CM_DONE();
}
```
- **L2** Column from x, row from y, so consecutive threads write consecutive output elements.
- **L3** The output is dense; the input element (r, c) is found through the strides. The starter assumed the input was dense too, so for the transposed view it read the wrong elements (it computed the original array instead of its transpose). Reads through a column stride aren't coalesced; for large transposed inputs, a shared-memory tiled transpose (Module 8) does better.
:::

:::exercise Channels-last layout
PyTorch images are 4-D tensors (N, C, H, W). The default layout is NCHW (`x[((n * C + c) * H + h) * W + w]`), while tensor-core convolutions prefer **channels-last**, NHWC (`y[((n * H + h) * W + w) * C + c]`). Write `nchw_to_nhwc(const float *x, float *y, int N, int C, int H, int W)` with one thread per element, indexed by the **output** position.
```cuda starter
__global__ void nchw_to_nhwc(const float *x, float *y, int N, int C, int H, int W) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= (long long)N * C * H * W) return;
    int c = i % C, w = (i / C) % W, h = (i / C / W) % H, n = i / C / W / H;
    y[i] = x[((n * C + c) * W + w) * H + h];
}
```
```cuda solution
__global__ void nchw_to_nhwc(const float *x, float *y, int N, int C, int H, int W) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= (long long)N * C * H * W) return;
    int c = i % C, w = (i / C) % W, h = (i / C / W) % H, n = i / C / W / H;
    y[i] = x[((long long)(n * C + c) * H + h) * W + w];
}
```
```cuda tests
int main() {
    const int N = 2, C = 3, H = 4, W = 5, total = N * C * H * W;
    float *x, *y;
    cudaMallocManaged(&x, total * sizeof(float));
    cudaMallocManaged(&y, total * sizeof(float));
    for (int i = 0; i < total; i++) x[i] = (float)i;
    nchw_to_nhwc<<<(total + 127) / 128, 128>>>(x, y, N, C, H, W);
    CHECK_CUDA(cudaDeviceSynchronize());
    int bad = 0;
    for (int n = 0; n < N; n++)
        for (int h = 0; h < H; h++)
            for (int w = 0; w < W; w++)
                for (int c = 0; c < C; c++)
                    bad += y[((n * H + h) * W + w) * C + c] != x[((n * C + c) * H + h) * W + w];
    CHECK_INT(bad, 0);
    return CM_DONE();
}
```
- **L2–L3** One thread per output element, in output (NHWC) order so the writes are coalesced.
- **L4** Decompose the output index: C varies fastest, then W, H and N.
- **L5** Read the same (n, c, h, w) element from the NCHW input: channel-major, then rows of W. The starter swapped H and W in the input formula, which happens to stay in bounds but reads the wrong pixels whenever H ≠ W; tests on square images wouldn't catch it, which is why the test uses H = 4, W = 5.
:::

## 25.5 Choosing a tool

| Need | Tool |
|---|---|
| array math, fast | CuPy or PyTorch operators |
| a few fused elementwise operations | `cp.ElementwiseKernel`, `cp.fuse`, `torch.compile` |
| block-level kernels in Python (softmax, attention, GEMM variants) | Triton |
| full CUDA control from Python, experiments | Numba, or CuPy `RawKernel` |
| a production operator for a framework | CUDA C++ extension (`load_inline`, or a setup.py / CMake build), with autograd |
| the CUDA runtime and driver APIs themselves | `cuda-python` (`cuda.bindings`, `cuda.core`) |

## Module project: a fused bias + GELU operator

**Goal.** Transformer networks apply y = GELU(x + b) after many matrix multiplications: add a per-column bias, then the GELU activation (tanh approximation). Done with two framework operators, it reads and writes the whole tensor twice. Write it as one fused kernel, measure the difference on a 4096 × 4096 tensor on the T4, and expose it to Python.

The kernels are declared `extern "C"` so CuPy can load them by name. The C++ program times them; the Python wrappers follow.

:::answer Full solution with line-by-line explanation
```cuda gpu
#include <cstdio>
#include <cmath>
#include <vector>
#include <algorithm>

__device__ __forceinline__ float gelu(float x) {
    const float k = 0.7978845608f;                       // sqrt(2 / pi)
    return 0.5f * x * (1.0f + tanhf(k * (x + 0.044715f * x * x * x)));
}

extern "C" __global__ void bias_add(const float *x, const float *b, float *y, int rows, int cols) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i < (long long)rows * cols) y[i] = x[i] + b[i % cols];
}

extern "C" __global__ void gelu_inplace(float *y, long long n) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i < n) y[i] = gelu(y[i]);
}

extern "C" __global__ void bias_gelu(const float *x, const float *b, float *y, int rows, int cols) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i < (long long)rows * cols) y[i] = gelu(x[i] + b[i % cols]);
}

extern "C" __global__ void bias_gelu4(const float4 *x, const float4 *b, float4 *y, int rows, int cols4) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= (long long)rows * cols4) return;
    float4 v = x[i], c = b[i % cols4];
    y[i] = make_float4(gelu(v.x + c.x), gelu(v.y + c.y), gelu(v.z + c.z), gelu(v.w + c.w));
}

int main() {
    const int rows = 4096, cols = 4096;
    const long long n = (long long)rows * cols;
    std::vector<float> hx(n), hb(cols), hy(n);
    for (long long i = 0; i < n; i++) hx[i] = (float)((i * 2654435761u) % 2001) / 500.0f - 2.0f;
    for (int j = 0; j < cols; j++) hb[j] = 0.001f * (j % 100) - 0.05f;
    float *x, *b, *y;
    cudaMalloc(&x, n * 4); cudaMalloc(&b, cols * 4); cudaMalloc(&y, n * 4);
    cudaMemcpy(x, hx.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(b, hb.data(), cols * 4, cudaMemcpyHostToDevice);
    const int T = 256;
    const int G = (int)((n + T - 1) / T), G4 = (int)((n / 4 + T - 1) / T);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    auto bench = [&](const char *name, auto launch, int passes) {
        launch();
        float best = 1e30f;
        for (int r = 0; r < 5; r++) {
            float ms;
            cudaEventRecord(e0); launch(); cudaEventRecord(e1); cudaEventSynchronize(e1);
            cudaEventElapsedTime(&ms, e0, e1);
            best = std::min(best, ms);
        }
        cudaMemcpy(hy.data(), y, n * 4, cudaMemcpyDeviceToHost);
        double err = 0;
        for (long long i = 0; i < n; i += 997) {
            double v = (double)hx[i] + hb[i % cols];
            double ref = 0.5 * v * (1 + std::tanh(0.7978845608 * (v + 0.044715 * v * v * v)));
            err = std::max(err, std::fabs(hy[i] - ref));
        }
        printf("%-28s %6.3f ms  %6.1f GB/s moved   max error %.1e\n", name, best,
               passes * n * 4.0 / (best * 1e-3) / 1e9, err);
    };
    bench("bias_add + gelu (2 kernels)", [&] {
        bias_add<<<G, T>>>(x, b, y, rows, cols);
        gelu_inplace<<<G, T>>>(y, n);
    }, 4);
    bench("bias_gelu (fused)", [&] { bias_gelu<<<G, T>>>(x, b, y, rows, cols); }, 2);
    bench("bias_gelu4 (fused, float4)", [&] {
        bias_gelu4<<<G4, T>>>((const float4 *)x, (const float4 *)b, (float4 *)y, rows, cols / 4);
    }, 2);
    cudaError_t e = cudaGetLastError();
    printf("%s\n", e == cudaSuccess ? "ok" : cudaGetErrorString(e));
}
```
- **L1–L4** Headers.
- **L6–L9** The GELU activation in its tanh form, 0.5x(1 + tanh(√(2/π)(x + 0.044715x³))), inlined into every kernel.
- **L11–L14** Unfused step 1: add the bias, broadcast over rows (`i % cols` is the column of element i in row-major storage). 64-bit indices, since rows × cols can exceed 2³¹ for large tensors.
- **L16–L19** Unfused step 2: apply GELU in place.
- **L21–L24** The fused kernel: one read of x, one write of y.
- **L26–L31** The same with `float4` accesses (cols must be a multiple of 4).
- **L34–L42** A 4096 × 4096 input with values in [−2, 2], a small bias, device copies.
- **L43–L46** Launch shapes and events.
- **L47–L65** The benchmark: warm-up, best of five, then the maximum error over every 997th element against a double-precision reference, and the bandwidth computed from the bytes each version actually moves (4 passes over the tensor unfused, 2 fused).
- **L66–L73** The three versions.
- **L74–L75** Error check.

Output (Tesla T4):

```text
bias_add + gelu (2 kernels)   1.069 ms   251.0 GB/s moved   max error 2.1e-07
bias_gelu (fused)             0.539 ms   249.2 GB/s moved   max error 2.1e-07
bias_gelu4 (fused, float4)    0.556 ms   241.5 GB/s moved   max error 2.1e-07
```

All three run at the memory-bandwidth limit (about 250 GB/s here), so the time is set entirely by the bytes moved: fusion halves the traffic and halves the time. The `tanhf` and the other arithmetic are free, hidden behind memory. `float4` doesn't help because the scalar version already saturates bandwidth: vectorisation matters for latency-bound kernels with little parallelism, not here. A typical transformer layer has several such chains (bias + activation, residual add + layer normalisation, softmax with scaling and masking), which is why fused kernels, and compilers that generate them, matter so much in deep learning.

The Python side. With CuPy, load the same source (the `extern "C"` kernels above, without `main`):

```python
import cupy as cp

src = open("bias_gelu.cu").read()                      # the kernels above
mod = cp.RawModule(code=src, options=("-std=c++17",))
bias_gelu = mod.get_function("bias_gelu")

rows, cols = 4096, 4096
x = cp.random.uniform(-2, 2, (rows, cols), dtype=cp.float32)
b = cp.random.uniform(-0.05, 0.05, cols, dtype=cp.float32)
y = cp.empty_like(x)
n = rows * cols
bias_gelu(((n + 255) // 256,), (256,), (x, b, y, cp.int32(rows), cp.int32(cols)))

v = x + b
ref = 0.5 * v * (1 + cp.tanh(0.7978845608 * (v + 0.044715 * v ** 3)))
print(float(cp.abs(y - ref).max()))                     # about 2e-7
```

With PyTorch, the `load_inline` extension of §25.3 wraps the same kernel, adds the shape, type and contiguity checks, and launches on PyTorch's current stream; compare it with `torch.nn.functional.gelu(x + b, approximate="tanh")` using CUDA events.

**Extensions.** (1) Add a backward kernel (dGELU) and wrap both in a `torch.autograd.Function`. (2) Support `__half` and `__nv_bfloat16` inputs with FP32 arithmetic inside. (3) Fuse a residual add as well: y = GELU(x + b) + r. (4) Write the same operator in Triton and compare.
:::
