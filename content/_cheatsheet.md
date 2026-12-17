# Cheat sheet

The essentials of the whole course on one page. Each section links back to its module.

## Compiling ([Module 1](modules/01-how-gpus-work.html), [Module 27](modules/27-cuda-in-practice.html))

| Purpose | Command |
|---|---|
| build and run | `nvcc -O2 -std=c++17 app.cu -o app && ./app` |
| target the GPU in this machine | `nvcc -arch=native ...` |
| several GPU generations | `-gencode arch=compute_80,code=sm_80 -gencode arch=compute_90,code=[sm_90,compute_90]` |
| registers, shared memory, spills | `-Xptxas -v` |
| line info for profilers (keeps optimisation) | `-lineinfo` |
| device debugging (disables optimisation) | `-G -g` |
| lambdas in Thrust/CUB calls | `--extended-lambda` |
| device code across files, dynamic parallelism | `-rdc=true` (+ `-lcudadevrt` for device launches) |
| fast approximate math | `--use_fast_math` |
| see PTX / SASS | `nvcc -ptx app.cu` · `cuobjdump -sass app` |

## Kernels and indexing ([Module 1](modules/01-how-gpus-work.html), [Module 2](modules/02-threads-blocks-grids.html))

| | |
|---|---|
| qualifiers | `__global__` (kernel, called from host) · `__device__` (GPU function) · `__host__ __device__` (both) |
| launch | `kernel<<<grid, block, shared_bytes, stream>>>(args);` |
| global index | `int i = blockIdx.x * blockDim.x + threadIdx.x;` and always `if (i < n)` |
| 2-D | `col = blockIdx.x * blockDim.x + threadIdx.x; row = blockIdx.y * blockDim.y + threadIdx.y;` (x = fastest = columns) |
| grid size | `(n + block - 1) / block` (round up), at least 1 |
| grid-stride loop | `for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)` |
| limits | ≤ 1024 threads per block; block size a multiple of 32; grid.x up to 2³¹ − 1, grid.y/z up to 65 535 |
| warp / lane | `threadIdx.x / 32`, `threadIdx.x % 32` (1-D blocks) |

## Memory API ([Module 3](modules/03-memory-and-data-movement.html), [Module 19](modules/19-streams-graphs.html), [Module 20](modules/20-unified-memory-multigpu.html))

| Kind | Allocate / free | Notes |
|---|---|---|
| device | `cudaMalloc(&p, bytes)` / `cudaFree(p)` | copy with `cudaMemcpy(dst, src, bytes, kind)` |
| managed (unified) | `cudaMallocManaged(&p, bytes)` | migrates on demand; `cudaMemPrefetchAsync(p, bytes, dev, stream)` |
| pinned host | `cudaMallocHost(&p, bytes)` / `cudaFreeHost` | needed for truly async copies; faster PCIe |
| async copy | `cudaMemcpyAsync(dst, src, bytes, kind, stream)` | ordered in its stream |
| set bytes | `cudaMemset(p, byte, bytes)` | byte-wise: only 0 (or −1) makes sense for floats |
| free memory | `cudaMemGetInfo(&free, &total)` | |

## Memory spaces ([Modules 7–10](modules/07-global-memory-coalescing.html))

| Space | Declared as | Scope | Speed | Key rule |
|---|---|---|---|---|
| registers | local variables | thread | fastest | too many per thread lowers occupancy; arrays with dynamic indices spill to local memory |
| shared | `__shared__ float s[N];` / `extern __shared__ float s[];` | block | on-chip, far faster than global | `__syncthreads()` between writing and reading; avoid bank conflicts (pad `[32][33]`) |
| global | `cudaMalloc`, `__device__` variables | grid + host | 230–240 GB/s on the T4 | **coalesce**: consecutive threads, consecutive addresses |
| constant | `__constant__ float c[N];` + `cudaMemcpyToSymbol` | grid | cached broadcast | fast only when a warp reads the same address |
| local | spilled registers | thread | as slow as global | check `-Xptxas -v` for spills |

## Synchronisation and atomics ([Module 9](modules/09-synchronisation-atomics.html), [Module 11](modules/11-warp-level-cooperative-groups.html), [Module 22](modules/22-advanced-execution.html))

| Need | Use |
|---|---|
| all threads of a block | `__syncthreads()` (every thread must reach it: never inside divergent code) |
| a warp | `__syncwarp(mask)` |
| the whole grid | `cg::this_grid().sync()` with `cudaLaunchCooperativeKernel`, or end the kernel |
| make a write visible to other blocks | `__threadfence()` |
| read–modify–write | `atomicAdd`, `atomicSub`, `atomicMax`, `atomicMin`, `atomicExch`, `atomicCAS`, `atomicInc`, `atomicAnd/Or/Xor` |
| finish inside one kernel | last-block pattern: partial → `__threadfence()` → `atomicInc(&done, gridDim.x - 1)` |

## Warp-level primitives ([Module 11](modules/11-warp-level-cooperative-groups.html))

| Intrinsic | Effect |
|---|---|
| `__shfl_sync(m, v, src)` | read v from lane `src` |
| `__shfl_down_sync(m, v, d)` / `__shfl_up_sync` / `__shfl_xor_sync` | read from lane ± d / lane ^ d |
| `__ballot_sync(m, pred)` | bitmask of lanes where pred is true |
| `__any_sync` / `__all_sync` | any / all lanes true |
| `__popc(x)`, `__ffs(x)`, `__clz(x)` | count bits, find first set, count leading zeros |
| warp sum | `for (int o = 16; o > 0; o /= 2) v += __shfl_down_sync(0xffffffff, v, o);` (result in lane 0) |

## Error checking ([Module 4](modules/04-errors-debugging-testing.html), [Module 27](modules/27-cuda-in-practice.html))

```cpp
#define CUDA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e)); exit(1); } } while (0)

kernel<<<g, b>>>(...);
CUDA_CHECK(cudaGetLastError());        // launch errors (bad configuration)
CUDA_CHECK(cudaDeviceSynchronize());   // execution errors (illegal address, ...)
```

Tools: `compute-sanitizer --tool memcheck|racecheck|synccheck|initcheck ./app`.

## Performance checklist ([Module 18](modules/18-performance-nsight.html))

1. Measure with events, after a warm-up, best or median of several runs.
2. Compute **achieved GB/s** = (bytes read + written) / time and **GFLOP/s**; compare with the limits; place the kernel on the **roofline** (intensity = FLOP / byte).
3. Memory-bound (most kernels): coalesce, use `float4`, reuse data through shared memory or registers, **fuse** kernels, use smaller types.
4. Latency-bound: more parallelism (occupancy or independent work per thread, Little's law).
5. Compute-bound: fewer instructions, `rsqrtf`/intrinsics, tensor cores, FP16/BF16.
6. Overhead-bound: fewer, bigger kernels; CUDA graphs; avoid host round trips.
7. Profile: Nsight Systems (`nsys profile --stats=true ./app`) for the timeline, then Nsight Compute (`ncu --set full -k name ./app`) for one kernel.

## Measured on the course's Tesla T4

| | |
|---|---|
| SMs, L2 | 40 SMs, 4 MiB L2, 15 GiB memory, compute capability 7.5 |
| DRAM bandwidth (copy kernel) | 232 GB/s (spec sheet 320) |
| PCIe host → device | 4.5 GB/s pageable, 6.2 GB/s pinned |
| FP32 FMA / FP64 FMA | ~4.1 TFLOP/s / 0.1 TFLOP/s |
| FP16 tensor cores (simple WMMA kernel) | 7.3 TFLOP/s (peak 65) |
| kernel launch | ~2.4 µs back to back |
| latency | ~80 cycles L1, ~430 cycles L2, 500–740 cycles DRAM |
| ridge point | ~17.5 FLOP/byte (FP32) |

Numbers vary from run to run on a shared cloud GPU (Module 18).

## Streams, events and graphs ([Module 19](modules/19-streams-graphs.html))

```cpp
cudaStream_t s;  cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
cudaEvent_t e;   cudaEventCreate(&e);
cudaMemcpyAsync(d, h_pinned, bytes, cudaMemcpyHostToDevice, s);
kernel<<<g, b, 0, s>>>(...);
cudaEventRecord(e, s);  cudaStreamWaitEvent(other, e);       // cross-stream dependency
cudaGraph_t gr; cudaGraphExec_t ex;
cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);  /* launches */  cudaStreamEndCapture(s, &gr);
cudaGraphInstantiate(&ex, gr, 0);  cudaGraphLaunch(ex, s);
```

## Algorithms ([Part III](modules/12-reduction.html))

| Pattern | Key idea | Module |
|---|---|---|
| reduction | tree in shared memory → warp shuffles → many elements per thread | [12](modules/12-reduction.html) |
| scan | Hillis–Steele / Blelloch per block, scan of block sums, add back | [13](modules/13-scan-compaction.html) |
| compaction | flags → exclusive scan → scatter | [13](modules/13-scan-compaction.html) |
| histogram | privatised per-block histograms in shared memory, then merge | [14](modules/14-histograms-sorting.html) |
| radix sort | per digit: histogram → scan → stable scatter | [14](modules/14-histograms-sorting.html) |
| GEMM | shared-memory tiles → register blocking → tensor cores | [15](modules/15-matrix-multiplication.html), [23](modules/23-floating-point-tensor-cores.html) |
| stencil | tile + halo in shared memory, ping-pong buffers | [16](modules/16-stencils-pdes.html) |
| SpMV | CSR, warp per row; merge-path for skewed rows | [17](modules/17-sparse-graphs.html) |
| BFS | frontiers + `atomicCAS` claims | [17](modules/17-sparse-graphs.html) |
| N-body | all-pairs with shared-memory tiles, `rsqrtf` | [24](modules/24-scientific-computing.html) |

## Libraries ([Module 21](modules/21-libraries.html))

| Need | Library |
|---|---|
| containers and algorithms | Thrust (`thrust::device_vector`, `sort`, `reduce`, `transform_reduce`) |
| device/block/warp primitives | CUB (two-phase temp storage: call with `nullptr` first) |
| dense linear algebra | cuBLAS (column-major! row-major C = A·B ⇒ call with B first, dimensions swapped) |
| FFT | cuFFT (R2C gives n/2 + 1 outputs; unnormalised) |
| random numbers | cuRAND (`curand_init(seed, subsequence = thread id, 0, &state)`) |
| sparse | cuSPARSE (generic API: `cusparseSpMV`) |
| solvers / tensors / DL | cuSOLVER · cuTENSOR · cuDNN · CUTLASS |

## Floating point ([Module 23](modules/23-floating-point-tensor-cores.html))

| Format | ε | Largest |
|---|---|---|
| FP64 | 2.2 × 10⁻¹⁶ | 1.8 × 10³⁰⁸ |
| FP32 | 1.2 × 10⁻⁷ | 3.4 × 10³⁸ |
| TF32 | 9.8 × 10⁻⁴ | 3.4 × 10³⁸ |
| BF16 | 7.8 × 10⁻³ | 3.4 × 10³⁸ |
| FP16 | 9.8 × 10⁻⁴ | 65 504 |

Sums: pairwise or Kahan, or accumulate in a wider type. Compare with tolerances, not `==`.

## Specialised APIs ([Module 28](modules/28-specialised-apis.html))

| Need | API |
|---|---|
| hardware interpolation, boundary modes | texture object: `cudaCreateTextureObject`, `tex2D<float>(tex, x + 0.5f, y + 0.5f)` (centres at i + 0.5; weights have 8 fractional bits) |
| writing a CUDA array | surface object: `surf2Dwrite(v, surf, x * sizeof(T), y)` (x in bytes) |
| load code at run time | driver API: `cuModuleLoadData`, `cuModuleGetFunction`, `cuLaunchKernel(..., args = {&a, &b}, ...)` |
| compile at run time | NVRTC: `nvrtcCompileProgram(prog, n, {"--gpu-architecture=compute_75", "-DK=4"})`, cache by source + options + arch |
| share with OpenGL / Vulkan | `cudaGraphicsGLRegisterBuffer` + map/unmap; `cudaImportExternalMemory` + external semaphores |
| growable buffer, IPC | VMM: `cuMemAddressReserve` → `cuMemCreate` → `cuMemMap` → `cuMemSetAccess` (multiples of the granularity, 2 MiB on the T4) |
| allocation inside loops | `cudaMallocAsync` / `cudaFreeAsync` + `cudaMemPoolAttrReleaseThreshold` |
| profiling | `nsys profile -o r ./app` (timeline), `ncu --set full -k regex:name -o k ./app` (one kernel, use baselines) |
