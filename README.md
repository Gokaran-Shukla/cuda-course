# CUDA Mastery: from your first kernel to near-peak GPU code

An exhaustive, interactive, open CUDA course in **32 modules (~357 hours)**. It starts at a first `__global__` function and works up through:

- how GPUs work: threads, blocks, warps and SMs, divergence and occupancy;
- the memory hierarchy, from coalesced global memory through shared memory and bank conflicts to registers and spills;
- the core parallel algorithms (reduction, scan, histograms, radix sort, matrix multiplication, stencils, sparse matrices and graphs), each built step by step from naive to fast and measured;
- performance analysis with the roofline model and Nsight, streams and CUDA graphs, unified memory and multiple GPUs;
- the CUDA libraries, persistent and cooperative kernels, dynamic parallelism, floating point, mixed precision and tensor cores;
- scientific computing (N-body, molecular dynamics, Monte Carlo), CUDA from Python, a neural network trained from scratch, professional practice, and the specialised APIs (textures and surfaces, the driver API, NVRTC run-time compilation, graphics interop, virtual memory management, the Nsight GUIs).

**▶ Open the course website: https://gokaran-shukla.github.io/cuda-course/**

## Built on fifty sources

Every module ends with **Fifty sources, one chapter**: what the sources agree on about its topic, what each adds, and where they differ. The site's Book Map lists 106 chapters and links each to the sections that teach its main topics. The text, programs and exercises are original; nothing is copied from them.

1. *Programming Massively Parallel Processors*, Wen-mei W. Hwu, David B. Kirk and Izzat El Hajj (3rd edition, 2017 (a 4th appeared in 2022))
2. *CUDA by Example*, Jason Sanders and Edward Kandrot (2010)
3. *The CUDA Handbook*, Nicholas Wilt (2013)
4. *Professional CUDA C Programming*, John Cheng, Max Grossman and Ty McKercher (2014)
5. *CUDA Programming*, Shane Cook (2012)
6. *CUDA Application Design and Development*, Rob Farber (2011)
7. *CUDA for Engineers*, Duane Storti and Mete Yurtoglu (2015)
8. *Programming in Parallel with CUDA*, Richard Ansorge (2022)
9. *Hands-On GPU Programming with Python and CUDA*, Brian Tuomanen (2018)
10. *Multicore and GPU Programming*, Gerassimos Barlas (2nd edition, 2022)
11. *GPU Parallel Program Development Using CUDA*, Tolga Soyata (2018)
12. *Learn CUDA Programming*, Jaegeun Han and Bharatkumar Sharma (2019)
13. *GPU Gems 3*, Hubert Nguyen (editor) (2007)
14. *GPU Computing Gems, Emerald Edition*, Wen-mei W. Hwu (editor) (2011)
15. *GPU Computing Gems, Jade Edition*, Wen-mei W. Hwu (editor) (2011)
16. *General-Purpose Graphics Processor Architectures*, Tor M. Aamodt, Wilson Wai Lun Fung and Timothy G. Rogers (2018)
17. *Computer Architecture: A Quantitative Approach*, John L. Hennessy and David A. Patterson (6th edition, 2017)
18. *CUDA Fortran for Scientists and Engineers*, Gregory Ruetsch and Massimiliano Fatica (2nd edition, 2024)
19. *Data Parallel C++ (the SYCL book)*, James Reinders and others (2nd edition, 2023)
20. *Programming Your GPU with OpenMP*, Tom Deakin and Timothy G. Mattson (2023)
21. *The Lattice Boltzmann Method*, Timm Krüger and others (2017)
22. *Physically Based Rendering*, Matt Pharr, Wenzel Jakob and Greg Humphreys (4th edition, 2023)
23. *Ray Tracing Gems*, Eric Haines and Tomas Akenine-Möller (editors) (2019)
24. *Accuracy and Stability of Numerical Algorithms*, Nicholas J. Higham (2nd edition, 2002)
25. *Iterative Methods for Sparse Linear Systems*, Yousef Saad (2nd edition, 2003)
26. *Understanding Molecular Simulation*, Daan Frenkel and Berend Smit (3rd edition, 2023)
27. *Introduction to Algorithms*, Thomas H. Cormen, Charles E. Leiserson, Ronald L. Rivest and Clifford Stein (4th edition, 2022)
28. *CUDA C++ Programming Guide*, NVIDIA (online)
29. *CUDA C++ Best Practices Guide*, NVIDIA (online)
30. *CUDA Runtime and Driver API reference*, NVIDIA (online)
31. *Parallel Thread Execution ISA*, NVIDIA (online)
32. *CUDA Core Compute Libraries: Thrust, CUB and libcu++*, NVIDIA (online)
33. *Documentation of cuBLAS, cuSOLVER, cuSPARSE, cuFFT and cuRAND*, NVIDIA (online)
34. *Nsight Systems and Nsight Compute*, NVIDIA (online)
35. *CUDA Samples*, NVIDIA (online)
36. *CUDA series of the NVIDIA technical blog*, Mark Harris, Tero Karras and others (online)
37. *cuCollections*, NVIDIA (online)
38. *MAGMA: matrix algebra on GPUs*, University of Tennessee (online)
39. *Course on CUDA Programming on NVIDIA GPUs*, Mike Giles, University of Oxford (course)
40. *Parallel Computing*, Stanford University (course)
41. *Computer architecture and heterogeneous systems lectures*, Onur Mutlu, ETH Zürich (course)
42. *CUDA training series*, Oak Ridge Leadership Computing Facility and NVIDIA (course)
43. *Summer school material on GPU programming*, Swiss National Supercomputing Centre (course)
44. *GPU MODE lectures*, the GPU MODE community (course)
45. *Numba for CUDA GPUs*, the Numba developers (online)
46. *CuPy*, the CuPy developers (online)
47. *PyTorch: CUDA semantics and extensions*, the PyTorch team (online)
48. *Better Performance at Lower Occupancy*, Vasily Volkov (talk, 2010)
49. *Roofline: An Insightful Visual Performance Model*, Samuel Williams, Andrew Waterman and David Patterson (article, 2009)
50. *llm.c: language models in plain C and CUDA*, Andrej Karpathy (online)

## What makes it different

- **Run and edit CUDA on a real GPU in your browser.** Examples compile with nvcc 12.9 and run on an NVIDIA Tesla T4 through Compiler Explorer. The page shows compiler errors and warnings, the program's output and its exit status, and a **PTX** button shows the generated assembly. Header-only libraries (Thrust, CUB, cooperative groups, WMMA) work too. Programs that need the shared CUDA libraries (cuBLAS, cuFFT, cuRAND, cuSPARSE) are checked by compiling them and are marked to run on your own machine.
- **Real measurements, not claims.** Module projects that measure performance ran on the course's T4, and their real output is in the solution (the timing of Module 30 is left for you to measure), including the surprises: a shared-memory "optimisation" that gains nothing, a run-to-run variation, an advice flag that made things slower in one run.
- **Heavy use of graphics:**
  - **interactive widgets**: the thread/block/warp map, coalescing (which 32-byte sectors a warp touches), shared-memory banks and conflicts, an occupancy calculator, the roofline model with the T4's measured limits, the reduction tree and IEEE-754 floats;
  - diagrams and tables for every key idea: the SM, warp scheduling, tiling, scans, pipelines, streams.
- **A quiz after every concept**: 242 questions, single-answer and multiple-answer, each with an explanation.
- **122 auto-graded coding exercises, one per concept.** Write CUDA in the browser, press ▶ Run tests, and see which checks pass. Every starter contains a classic bug (a race, an off-by-one, a missing barrier, a wrong stride), and every exercise is followed by a **full line-by-line explanation** of the solution.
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
| 29 | Tridiagonal and Batched Solvers | Part VII · More from the Books |
| 30 | Hash Tables and Dynamic Programming | Part VII |
| 31 | Grids, Trees and Rays | Part VII |
| 32 | Fluids: the Lattice Boltzmann Method | Part VII |

★ marks the core of the course (Parts II and III, more than 40% of the hours). See the study plan on the website for the weighting, paces and the method.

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
