# CUDA Mastery: from your first kernel to near-peak GPU code

An exhaustive, interactive, open CUDA course in **28 modules (~320 hours)**. It starts at a first `__global__` function and works up through:

- how GPUs work: threads, blocks, warps and SMs, divergence and occupancy;
- the memory hierarchy, from coalesced global memory through shared memory and bank conflicts to registers and spills;
- the core parallel algorithms (reduction, scan, histograms, radix sort, matrix multiplication, stencils, sparse matrices and graphs), each built step by step from naive to fast and measured;
- performance analysis with the roofline model and Nsight, streams and CUDA graphs, unified memory and multiple GPUs;
- the CUDA libraries, persistent and cooperative kernels, dynamic parallelism, floating point, mixed precision and tensor cores;
- scientific computing (N-body, molecular dynamics, Monte Carlo), CUDA from Python, a neural network trained from scratch, professional practice, and the specialised APIs (textures and surfaces, the driver API, NVRTC run-time compilation, graphics interop, virtual memory management, the Nsight GUIs).

**▶ Open the course website: https://gokaran-shukla.github.io/cuda-course/**

## What makes it different

- **Run and edit CUDA on a real GPU in your browser.** Examples compile with nvcc 12.9 and run on an NVIDIA Tesla T4 through Compiler Explorer. The page shows compiler errors and warnings, the program's output and its exit status, and a **PTX** button shows the generated assembly. Header-only libraries (Thrust, CUB, cooperative groups, WMMA) work too. Programs that need the shared CUDA libraries (cuBLAS, cuFFT, cuRAND, cuSPARSE) are checked by compiling them and are marked to run on your own machine.
- **Real measurements, not claims.** Every module project that measures performance ran on the course's T4, and its real output is in the solution, including the surprises: a shared-memory "optimisation" that gains nothing, a run-to-run variation, an advice flag that made things slower in one run.
- **Heavy use of graphics:**
  - **interactive widgets**: the thread/block/warp map, coalescing (which 32-byte sectors a warp touches), shared-memory banks and conflicts, an occupancy calculator, the roofline model with the T4's measured limits, the reduction tree and IEEE-754 floats;
  - diagrams and tables for every key idea: the SM, warp scheduling, tiling, scans, pipelines, streams.
- **A quiz after every concept**: 233 questions, single-answer and multiple-answer, each with an explanation.
- **112 auto-graded coding exercises, one per concept.** Write CUDA in the browser, press ▶ Run tests, and see which checks pass. Every starter contains a classic bug (a race, an off-by-one, a missing barrier, a wrong stride), and every exercise is followed by a **full line-by-line explanation** of the solution.
- **An ambitious project after every module**, with a complete solution explained line by line:
  - a Mandelbrot renderer, an image-processing pipeline, a GPU-resident heat-equation solver, a debugging toolkit, a mini Thrust;
  - an SM simulator, a memory-access laboratory, a tiled Gaussian blur, a lock-free k-mer counter, an FIR filter bank, a warp-per-row softmax;
  - the reduction ladder, radix sorts from scratch, the SGEMM ladder from 0.3 to 4.3 TFLOP/s, an electrostatics solver, conjugate gradient on a sparse matrix;
  - a GPU micro-benchmark suite, a copy–compute pipeline with CUDA graphs, unified-memory migration measured, CUB against hand-written kernels;
  - one heat equation four ways (launches, graph, `grid.sync()`, one block), a tensor-core GEMM, a gravitational N-body simulation;
  - a fused bias + GELU operator for PyTorch and CuPy, a neural network trained from scratch (from chance level to 99.9% test accuracy), and a production toolkit with its own tests.
- **Practice Arena:** random exams drawn from the whole course, plus a personal review deck of the questions you got wrong.
- **Usability:** progress tracking (stored locally), full-text search, dark mode, keyboard shortcuts (`/` to search, `n`/`p` for the next or previous module), a cheat sheet and print-friendly pages.
- **Everything is verified.** `tools/check.py` checks the whole course:
  - every runnable example is compiled warning-free with nvcc and run on a deterministic CPU emulator of the CUDA execution model (`tools/emu`), which runs every thread of every block as a fibre and switches at barriers and warp operations;
  - examples marked `error`, `warn` or `exit` must fail exactly as labelled, and GPU-only programs must compile;
  - every exercise's solution must pass its tests, and every starter must compile and **fail** them;
  - every line reference in the explanations must point to a real, non-blank line of the solution.

## Syllabus

| # | Module | Part |
|---|---|---|
| 01 | How GPUs Work: Your First CUDA Program | Part I · Foundations |
| 02 | Threads, Blocks and Grids in 1-D, 2-D and 3-D | Part I |
| 03 | Memory Management and Data Movement | Part I |
| 04 | Error Handling, Debugging and Testing | Part I |
| 05 | Modern C++ for CUDA | Part I |
| 06 | ★ GPU Architecture: SMs, Warps, Divergence and Occupancy | Part II · The GPU Execution and Memory Model ★ |
| 07 | ★ Global Memory and Coalescing | Part II |
| 08 | ★ Shared Memory, Tiling and Bank Conflicts | Part II |
| 09 | ★ Synchronisation, Atomics and the Memory Model | Part II |
| 10 | ★ Registers, Constant Memory, Local Memory and Spills | Part II |
| 11 | ★ Warp-Level Programming and Cooperative Groups | Part II |
| 12 | ★ Parallel Reduction: From Naive to Near Peak | Part III · Parallel Algorithms and Patterns ★ |
| 13 | ★ Prefix Sum (Scan) and Stream Compaction | Part III |
| 14 | ★ Histograms and Sorting | Part III |
| 15 | ★ Matrix Multiplication, from Naive to Register-Blocked | Part III |
| 16 | ★ Stencils, Convolution and PDE Solvers | Part III |
| 17 | ★ Sparse Matrices and Graph Algorithms | Part III |
| 18 | Performance Analysis and Nsight | Part IV · Performance Engineering and Concurrency |
| 19 | Streams, Events, Concurrency and CUDA Graphs | Part IV |
| 20 | Unified Memory in Depth and Multi-GPU Programming | Part IV |
| 21 | The CUDA Libraries: Thrust, CUB, cuBLAS, cuFFT, cuRAND, cuSPARSE | Part V · Libraries, Advanced Features and Numerics |
| 22 | Advanced Execution: Persistent Kernels, Cooperative Launch and Dynamic Parallelism | Part V |
| 23 | Floating Point, Mixed Precision and Tensor Cores | Part V |
| 24 | Scientific Computing: N-Body, Molecular Dynamics and Monte Carlo | Part VI · Applications and Practice |
| 25 | GPU Programming from Python: Numba, CuPy and PyTorch | Part VI |
| 26 | Capstone: Training a Neural Network from Scratch | Part VI |
| 27 | CUDA in Practice: Builds, Tools, Testing and Portability | Part VI |
| 28 | Specialised APIs: Textures, Surfaces, the Driver API, NVRTC, Interop and Virtual Memory | Part VI |

★ marks the core of the course (Parts II and III, about half of the hours). See the study plan on the website for the weighting, paces and the method.

## Repository layout

```text
content/        course source: one Markdown file per module (+ study plan, cheat sheet)
assets/         front-end: app.js (runner, quizzes, exercises), widgets.js, memviz.js, harness.cuh, style.css
tools/build.py  static-site generator  ->  docs/  (served by GitHub Pages)
tools/check.py  compiles every example with nvcc, runs it on the emulator, validates exercises and line references
tools/cuemu.py  the CPU emulator driver; tools/emu/include/cuemu.h is the emulated CUDA runtime
tools/refs.py   prints each line reference next to the code line it points at
docs/           the generated website (do not edit by hand)
```

### Authoring syntax

````text
```cuda               compiled warning-free with nvcc, run on the emulator, must exit 0
```cuda error         must fail to compile
```cuda warn          must compile with a warning
```cuda exit          must exit with a non-zero status
```cuda gpu           compiled only (timing, libraries, features the emulator lacks); runs on the T4 in the browser
```cuda norun         display only

// nvcc-flags: -rdc=true -lcudadevrt     extra (whitelisted) flags, honoured by the checker and the browser runner

:::quiz single | multi            :::answer Optional title         :::note / warn / deep / tip
Question                          markdown (hidden until clicked)  callout box
- [ ] wrong                       :::                              :::
- [x] right
> explanation
:::

:::exercise Title
prompt
```cuda starter    ```cuda solution    ```cuda tests
...                ...                 int main() { CHECK_INT(f(2), 4); return CM_DONE(); }
```                ```                 ```
- **L3–L5** line-by-line explanation (references into the solution)
:::

:::widget threadmap | coalesce | banks | occupancy | roofline | reducetree | floatbits
:::mem Title                       step-through diagram of host and device memory
````

Exercise tests use the harness in `assets/harness.cuh`: `CHECK_INT(a, b)`, `CHECK_DBL(a, b, tol)` and `CHECK_CUDA(call)`, finishing with `return CM_DONE();`.

### Build locally

```bash
python3 -m pip install markdown pygments
python3 tools/check.py          # check every example and exercise (needs nvcc and g++-12)
python3 tools/check.py "07-*"   # just one module
python3 tools/build.py          # generate docs/
```

## Licence

Course text and figures: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Code: MIT. See `LICENSE`.

## Author

**Gokaran Shukla** — computational condensed matter physicist

[GitHub](https://github.com/Gokaran-Shukla) · [Website](https://gokaran-shukla.github.io) · [Google Scholar](https://scholar.google.com/citations?user=ChR9ktYAAAAJ) · [ORCID](https://orcid.org/0000-0001-9332-3332)
