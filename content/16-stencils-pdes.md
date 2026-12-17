---
title: Stencils, Convolution and PDE Solvers
part: Part III · Parallel Algorithms and Patterns ★
focus: ★★★ Core
time: 12 h
summary: Grid computations where every point is updated from its neighbours, the backbone of physical simulation and image processing. Finite-difference stencils and their arithmetic intensity; 2-D and 3-D stencil kernels with boundary conditions; convolution with masks in constant memory; ping-pong buffers and why in-place updates are wrong; Jacobi, red–black Gauss–Seidel and successive over-relaxation for elliptic problems; explicit time stepping and the stability limit; residuals and convergence checks computed with reductions; temporal blocking; and cellular automata. Project: a 2-D Poisson solver for the electrostatic potential of two charged plates, with Jacobi and red–black SOR compared by iteration count.
---

Many scientific problems are written as partial differential equations (PDEs): heat flow, diffusion, electrostatics, fluid flow, wave propagation. Discretised on a grid, each derivative becomes a weighted combination of neighbouring values, a **stencil**, and the solver applies that stencil to every grid point, over and over. The same pattern is convolution in image processing and the update rule of cellular automata. Stencils are naturally parallel (every point updates independently from the previous values), memory-bound (a few flops per point loaded), and full of instructive details about boundaries, buffering and convergence.

## 16.1 Finite-difference stencils

On a grid with spacing h, the second derivative is approximated by `f''(x) ≈ (f(x−h) − 2f(x) + f(x+h)) / h²`. In 2-D, the **Laplacian** ∇²u = u_xx + u_yy becomes the 5-point stencil

```text
          u[i-1][j]
u[i][j-1]  -4 u[i][j]  u[i][j+1]      all divided by h²
          u[i+1][j]
```

and in 3-D the 7-point stencil (−6 at the centre). Higher-order stencils use more neighbours (9-, 13-, 25-point) for more accuracy per grid point.

**Arithmetic intensity**: the 5-point Laplacian does about 6 operations per output while (ideally) reading one new value and writing one: 6 / 8 = 0.75 FLOP/byte. Stencils are firmly memory-bound, so the goal is to load each value from DRAM once (caches or shared memory serve the neighbours) and keep accesses coalesced.

**Boundary conditions** decide what happens at the edges:

- **Dirichlet**: fixed values on the boundary (a plate held at 100 V).
- **Neumann**: fixed derivative, often zero (an insulated wall: copy the neighbour inward).
- **Periodic**: the grid wraps around (index modulo the size).

The simplest implementation stores the boundary as an extra ring of **ghost cells** around the interior and only updates interior points.

:::quiz single
What is the arithmetic intensity of a 5-point Laplacian on floats if every value is read from DRAM exactly once?
- [ ] About 6 FLOP/byte
- [x] About 0.75 FLOP/byte
- [ ] About 25 FLOP/byte
- [ ] Zero
> ~6 operations per point, 4 bytes read and 4 written: memory-bound on every GPU.
:::

:::quiz multi
Which statements about boundary conditions are true?
- [x] Dirichlet conditions fix the values on the boundary
- [x] Periodic conditions wrap indices around the domain
- [x] A ring of ghost cells lets the interior kernel skip edge cases
- [ ] Neumann conditions fix the boundary to zero
> Neumann fixes the derivative, not the value.
:::

:::exercise The 5-point Laplacian
Write `laplacian(const float *u, float *lap, int nx, int ny, float inv_h2)` for an `ny × nx` row-major grid: for every **interior** point (1 ≤ i < ny−1, 1 ≤ j < nx−1), `lap = (u_left + u_right + u_up + u_down − 4u) · inv_h2`; boundary points get 0. Use a 2-D grid of 16 × 16 blocks, with x along columns.
```cuda starter
__global__ void laplacian(const float *u, float *lap, int nx, int ny, float inv_h2) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= ny || j >= nx) return;
    int c = i * nx + j;
    lap[c] = (u[c - 1] + u[c + 1] + u[c - nx] + u[c + nx] - 4 * u[c]) * inv_h2;
}
```
```cuda solution
__global__ void laplacian(const float *u, float *lap, int nx, int ny, float inv_h2) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= ny || j >= nx) return;
    int c = i * nx + j;
    if (i == 0 || j == 0 || i == ny - 1 || j == nx - 1) { lap[c] = 0.0f; return; }
    lap[c] = (u[c - 1] + u[c + 1] + u[c - nx] + u[c + nx] - 4.0f * u[c]) * inv_h2;
}
```
```cuda tests
#include <cmath>
int main() {
    const int nx = 50, ny = 37;
    float *u, *lap;
    cudaMallocManaged(&u, nx * ny * sizeof(float));
    cudaMallocManaged(&lap, nx * ny * sizeof(float));
    const float h = 0.1f;
    for (int i = 0; i < ny; i++)
        for (int j = 0; j < nx; j++) { float x = j * h, y = i * h; u[i * nx + j] = x * x + 3 * y * y; }   // ∇²u = 2 + 6 = 8
    for (int k = 0; k < nx * ny; k++) lap[k] = -99;
    laplacian<<<dim3((nx + 15) / 16, (ny + 15) / 16), dim3(16, 16)>>>(u, lap, nx, ny, 1.0f / (h * h));
    CHECK_CUDA(cudaDeviceSynchronize());
    int bad = 0;
    for (int i = 1; i < ny - 1; i++)
        for (int j = 1; j < nx - 1; j++) bad += std::fabs(lap[i * nx + j] - 8.0f) > 0.05f;
    CHECK_INT(bad, 0);
    CHECK_DBL(lap[0], 0, 0);
    CHECK_DBL(lap[(ny - 1) * nx + 5], 0, 0);
    CHECK_DBL(lap[7 * nx + nx - 1], 0, 0);
    return CM_DONE();
}
```
- **L2–L5** Column j along x (coalesced rows), row i along y, the bounds check, and the linear index.
- **L6** Boundary points have neighbours outside the grid; give them 0. The starter applied the stencil everywhere, reading before the array's start and across row ends (`c − 1` at j = 0 is the previous row's last element: a silent wrap-around bug).
- **L7** The interior stencil. Neighbours left and right are adjacent in memory; up and down are `nx` apart but still coalesced across a warp, since consecutive threads take consecutive j. On a quadratic test function the 5-point stencil is exact, so the test can demand ∇²u = 8 almost exactly.
:::

## 16.2 Convolution

A 2-D **convolution** with a (2R+1) × (2R+1) mask w is the general form of a stencil: `out[i][j] = Σ w[a][b] · in[i+a][j+b]`. Image filters (blur, sharpen, edge detection) and convolutional neural networks are built on it. On the GPU:

- Put the mask in `__constant__` memory: every thread reads the same weight at the same time (a broadcast, §10.3).
- Rely on L1 for neighbour reuse, or tile with halos in shared memory (§8.2). Module 8's project measured that for small masks on a T4 the cache does as well as an explicit tile.
- Prefer **separable** masks (a product of two 1-D masks, like the Gaussian): two passes of 2R+1 taps instead of (2R+1)² taps.
- For very large masks, FFT-based convolution (cuFFT, Module 21) costs O(N log N) regardless of mask size.

:::quiz single
A 7 × 7 Gaussian blur is separable. How many multiply-adds per pixel does the two-pass version need?
- [ ] 49
- [x] 14
- [ ] 7
- [ ] 98
> 7 for the horizontal pass and 7 for the vertical.
:::

:::quiz multi
Why is `__constant__` memory a good place for convolution weights?
- [x] All threads of a warp read the same weight at the same time, which constant memory broadcasts
- [x] The weights are small and read-only
- [ ] Constant memory is larger than shared memory
- [ ] Threads can update weights during the kernel
> It's limited to 64 KB and read-only in kernels.
:::

:::exercise Edge detection with a constant mask
Write `sobel(const float *img, float *mag, int w, int h)`: for every interior pixel, compute gx and gy with the 3 × 3 Sobel masks `KX` and `KY` (declared in `__constant__` memory, already filled by the test) and write `sqrtf(gx² + gy²)`; boundary pixels get 0.
```cuda starter
__constant__ float KX[3][3], KY[3][3];

__global__ void sobel(const float *img, float *mag, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    float gx = 0, gy = 0;
    for (int a = -1; a <= 1; a++)
        for (int b = -1; b <= 1; b++) {
            float p = img[(y + a) * w + (x + b)];
            gx += KX[a][b] * p;
            gy += KY[a][b] * p;
        }
    mag[y * w + x] = sqrtf(gx * gx + gy * gy);
}
```
```cuda solution
__constant__ float KX[3][3], KY[3][3];

__global__ void sobel(const float *img, float *mag, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    if (x == 0 || y == 0 || x == w - 1 || y == h - 1) { mag[y * w + x] = 0.0f; return; }
    float gx = 0, gy = 0;
    for (int a = -1; a <= 1; a++)
        for (int b = -1; b <= 1; b++) {
            float p = img[(y + a) * w + (x + b)];
            gx += KX[a + 1][b + 1] * p;
            gy += KY[a + 1][b + 1] * p;
        }
    mag[y * w + x] = sqrtf(gx * gx + gy * gy);
}
```
```cuda tests
#include <cmath>
int main() {
    float kx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}}, ky[3][3] = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};
    cudaMemcpyToSymbol(KX, kx, sizeof kx);
    cudaMemcpyToSymbol(KY, ky, sizeof ky);
    const int w = 40, h = 30;
    float *img, *mag;
    cudaMallocManaged(&img, w * h * sizeof(float));
    cudaMallocManaged(&mag, w * h * sizeof(float));
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) img[y * w + x] = x < 20 ? 0.0f : 1.0f;   // vertical edge
    sobel<<<dim3((w + 15) / 16, (h + 15) / 16), dim3(16, 16)>>>(img, mag, w, h);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_DBL(mag[10 * w + 19], 4.0, 1e-5);     // right at the edge
    CHECK_DBL(mag[10 * w + 20], 4.0, 1e-5);
    CHECK_DBL(mag[10 * w + 5], 0.0, 1e-6);      // flat region
    CHECK_DBL(mag[0], 0.0, 0);
    return CM_DONE();
}
```
- **L1** The two 3 × 3 masks in constant memory, uploaded by the host with `cudaMemcpyToSymbol`.
- **L6** Border pixels lack a full neighbourhood: write 0 and stop. The starter read outside the image there.
- **L7–L13** The 3 × 3 neighbourhood. The loop offsets a, b run from −1 to 1, but array indices must run from 0 to 2: `KX[a + 1][b + 1]`. The starter indexed `KX[a][b]`, reading before the array.
- **L14** The gradient magnitude: 4 on each side of a sharp step from 0 to 1, 0 in flat regions.
:::

## 16.3 Iterative solvers for elliptic problems

The **Poisson equation** ∇²u = f (electrostatics, steady heat flow, pressure in fluids) and its homogeneous form, the Laplace equation, are solved iteratively on grids:

- **Jacobi**: `u_new[i][j] = (u[i−1][j] + u[i+1][j] + u[i][j−1] + u[i][j+1] − h²·f[i][j]) / 4`, computed entirely from the *old* values. Perfectly parallel, but it needs **two buffers** (ping-pong): writing in place would mix old and new values in an order that depends on thread scheduling, a race. Convergence is slow: the number of iterations grows like N² for an N × N grid.
- **Gauss–Seidel** uses new values as soon as they're available: faster convergence, but sequential in its natural order.
- **Red–black Gauss–Seidel** colours the grid like a chessboard. Red points depend only on black neighbours and vice versa, so all red points update in parallel (in place, safely), then all black points. It converges about twice as fast as Jacobi.
- **Successive over-relaxation (SOR)** extrapolates each update: `u ← u + ω·(u_GS − u)` with 1 < ω < 2. With the optimal ω ≈ 2 / (1 + sin(π/N)), iterations grow only like N.
- **Multigrid** and **conjugate gradient** (with sparse matrices, Module 17) are faster still for large problems.

**Convergence check**: compute the **residual** r = f − ∇²u (or the largest change between iterations) with a reduction (Module 12), and stop when its norm drops below a tolerance. Checking every iteration costs a reduction and a copy to the host; checking every 50 or 100 iterations is common.

:::quiz single
Why can't a Jacobi iteration update `u` in place?
- [ ] It would use too much memory
- [x] Some neighbours would already hold new values and others old ones, depending on thread scheduling, a race
- [ ] Kernels can't write their inputs
- [ ] It would converge too fast
> Use two buffers and swap pointers after each sweep.
:::

:::quiz multi
Why can red–black Gauss–Seidel update in place in parallel?
- [x] Each red point's neighbours are all black, and vice versa
- [x] During the red sweep no red point reads another red point
- [x] The two sweeps are separated by a kernel boundary (or grid barrier)
- [ ] Because it uses atomics
> The colouring removes every dependency within a sweep.
:::

:::exercise One red–black sweep
Write `rb_sweep(float *u, const float *f, int n, float h2, int color, float omega)` for an `n × n` grid with fixed (Dirichlet) boundaries: update in place every **interior** point with `(i + j) % 2 == color`, using SOR: `gs = (u_up + u_down + u_left + u_right − h2·f) / 4`, then `u += omega · (gs − u)`. One thread per point, 16 × 16 blocks.
```cuda starter
__global__ void rb_sweep(float *u, const float *f, int n, float h2, int color, float omega) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < 1 || j < 1 || i >= n - 1 || j >= n - 1) return;
    int c = i * n + j;
    float gs = (u[c - n] + u[c + n] + u[c - 1] + u[c + 1] - h2 * f[c]) / 4;
    u[c] += omega * (gs - u[c]);
}
```
```cuda solution
__global__ void rb_sweep(float *u, const float *f, int n, float h2, int color, float omega) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < 1 || j < 1 || i >= n - 1 || j >= n - 1) return;
    if (((i + j) & 1) != color) return;
    int c = i * n + j;
    float gs = (u[c - n] + u[c + n] + u[c - 1] + u[c + 1] - h2 * f[c]) * 0.25f;
    u[c] += omega * (gs - u[c]);
}
```
```cuda tests
#include <vector>
#include <cmath>
int main() {
    const int n = 33;
    float *u, *f;
    cudaMallocManaged(&u, n * n * sizeof(float));
    cudaMallocManaged(&f, n * n * sizeof(float));
    for (int k = 0; k < n * n; k++) { u[k] = 0; f[k] = 0; }
    for (int j = 0; j < n; j++) u[j] = 1.0f;                     // top edge held at 1, others at 0
    std::vector<float> ref(u, u + n * n);
    // one red sweep then one black sweep on the CPU, sequentially
    for (int color = 0; color < 2; color++)
        for (int i = 1; i < n - 1; i++)
            for (int j = 1; j < n - 1; j++)
                if (((i + j) & 1) == color) {
                    int c = i * n + j;
                    float gs = (ref[c - n] + ref[c + n] + ref[c - 1] + ref[c + 1]) * 0.25f;
                    ref[c] += 1.5f * (gs - ref[c]);
                }
    dim3 blk(16, 16), grd((n + 15) / 16, (n + 15) / 16);
    rb_sweep<<<grd, blk>>>(u, f, n, 0.0f, 0, 1.5f);
    rb_sweep<<<grd, blk>>>(u, f, n, 0.0f, 1, 1.5f);
    CHECK_CUDA(cudaDeviceSynchronize());
    int bad = 0;
    for (int k = 0; k < n * n; k++) bad += std::fabs(u[k] - ref[k]) > 1e-6f;
    CHECK_INT(bad, 0);
    return CM_DONE();
}
```
- **L2–L3** Map threads to grid points and skip the fixed boundary.
- **L4** Only points of the current colour update. Without this test (the starter), every interior point updates in place in the same sweep: a race, since a point's neighbours may or may not have been updated yet depending on scheduling. The test compares with a sequential CPU sweep, which only matches if each colour depends solely on the other.
- **L5–L7** The Gauss–Seidel value from the four neighbours (all of the other colour) and the source term, then over-relaxation by ω.
:::

## 16.4 Explicit time stepping

Time-dependent problems advance the grid step by step. The heat equation ∂u/∂t = α∇²u with forward Euler in time becomes

> u_new = u + (α·Δt / h²) · (u_up + u_down + u_left + u_right − 4u)

The factor r = α·Δt/h² must satisfy **r ≤ 1/4 in 2-D** (1/2 in 1-D, 1/6 in 3-D); otherwise errors grow exponentially and the simulation blows up. That **stability limit** forces tiny time steps on fine grids (Δt ∝ h²), which is why implicit methods (solving a system each step) exist.

Each step is one kernel launch over the grid with ping-pong buffers. Running many steps entirely on the GPU, and copying data back only occasionally, is essential (Module 3's project showed the cost of the alternative).

**Temporal blocking** goes further: a block loads a tile with a halo k cells wide, advances it k time steps in shared memory (the valid region shrinking by one cell per step), and writes back the interior. Global traffic drops k-fold, at the cost of redundant computation in the halo.

:::quiz single
A 2-D explicit heat simulation uses r = α·Δt/h² = 0.3. What happens?
- [ ] It's accurate
- [x] It's unstable: errors grow every step and the solution blows up
- [ ] It converges faster
- [ ] Nothing: r doesn't matter
> The 2-D limit for forward Euler with the 5-point stencil is r ≤ 0.25.
:::

:::quiz multi
Which statements about temporal blocking are true?
- [x] Several time steps are computed per trip through global memory
- [x] The halo must be as wide as the number of fused steps
- [x] Points near the tile edge are computed redundantly by neighbouring blocks
- [ ] It removes the stability limit
> It's a memory optimisation; the numerics are unchanged.
:::

:::exercise Conway's Game of Life on a torus
Write `life_step(const unsigned char *cur, unsigned char *next, int w, int h)`: each cell (0 dead, 1 alive) counts its 8 neighbours with **periodic** boundaries (the grid wraps around); a live cell survives with 2 or 3 live neighbours, a dead cell becomes alive with exactly 3. Use separate input and output buffers.
```cuda starter
__global__ void life_step(const unsigned char *cur, unsigned char *next, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int n = 0;
    for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++) {
            int xx = (x + dx) % w, yy = (y + dy) % h;
            n += cur[yy * w + xx];
        }
    next[y * w + x] = (n == 3) || (cur[y * w + x] && n == 2);
}
```
```cuda solution
__global__ void life_step(const unsigned char *cur, unsigned char *next, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int n = 0;
    for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++) {
            if (dx == 0 && dy == 0) continue;
            int xx = (x + dx + w) % w, yy = (y + dy + h) % h;
            n += cur[yy * w + xx];
        }
    unsigned char alive = cur[y * w + x];
    next[y * w + x] = (n == 3) || (alive && n == 2);
}
```
```cuda tests
#include <utility>
int main() {
    const int w = 20, h = 12;
    unsigned char *a, *b;
    cudaMallocManaged(&a, w * h);
    cudaMallocManaged(&b, w * h);
    for (int k = 0; k < w * h; k++) a[k] = 0;
    // a glider near the top-left corner, so that it crosses the wrap-around
    a[0 * w + 1] = 1; a[1 * w + 2] = 1; a[2 * w + 0] = 1; a[2 * w + 1] = 1; a[2 * w + 2] = 1;
    dim3 blk(16, 16), grd((w + 15) / 16, (h + 15) / 16);
    for (int s = 0; s < 4 * 12; s++) {                       // 48 steps: the glider moves 12 cells down and right
        life_step<<<grd, blk>>>(a, b, w, h);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::swap(a, b);
    }
    int alive = 0;
    for (int k = 0; k < w * h; k++) alive += a[k];
    CHECK_INT(alive, 5);
    CHECK_INT(a[(0 + 12) % h * w + (1 + 12) % w], 1);       // the same shape, shifted by (12, 12) with wrap-around
    CHECK_INT(a[(2 + 12) % h * w + (0 + 12) % w], 1);
    CHECK_INT(a[(1 + 12) % h * w + (2 + 12) % w], 1);
    cudaFree(a); cudaFree(b);
    return CM_DONE();
}
```
- **L4–L10** Count the 8 neighbours, skipping the cell itself. The starter counted the cell too, so live cells saw one neighbour too many.
- **L8** Periodic wrap-around: adding w before `%` keeps the index non-negative. In C++ `−1 % w` is −1, so the starter's `(x + dx) % w` produced negative indices at the left and top edges.
- **L11–L12** The rules of Life, applied from the *old* buffer into the new one. A glider moves one cell diagonally every 4 generations, so after 48 generations it reappears 12 cells down and right, having crossed both wrapped edges.
:::

## Module project: an electrostatics solver

**Goal.** Solve the Laplace equation ∇²V = 0 for the electric potential V in a 2-D box, with **two parallel plates** held at +1 V and −1 V inside a grounded box (V = 0 on the walls): a capacitor. Implement and compare:

- **Jacobi** with ping-pong buffers;
- **red–black SOR** with ω = 2 / (1 + sin(π/N)), in place;
- a **max-change reduction** each 50 iterations to test convergence (stop when the largest update is below 10⁻⁵).

Plates are fixed cells: both solvers skip them. Report the iteration counts, the potential at the centre (exactly 0 by symmetry), and the field E = −∂V/∂x between the plates, which should be nearly uniform.

:::answer Full solution with line-by-line explanation
```cuda
#include <cstdio>
#include <cmath>
#include <vector>
#include <utility>

constexpr int N = 65;

__device__ __host__ inline bool fixed_cell(int i, int j) {
    if (i == 0 || j == 0 || i == N - 1 || j == N - 1) return true;
    bool plate_rows = i >= N / 4 && i <= 3 * N / 4;
    return plate_rows && (j == N / 2 - 8 || j == N / 2 + 8);
}

__global__ void jacobi(const float *u, float *v, float *maxdiff) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= N || j >= N) return;
    int c = i * N + j;
    if (fixed_cell(i, j)) { v[c] = u[c]; return; }
    float nv = 0.25f * (u[c - N] + u[c + N] + u[c - 1] + u[c + 1]);
    v[c] = nv;
    atomicMax((int *)maxdiff, __float_as_int(fabsf(nv - u[c])));
}

__global__ void sor(float *u, int color, float omega, float *maxdiff) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= N || j >= N || ((i + j) & 1) != color || fixed_cell(i, j)) return;
    int c = i * N + j;
    float gs = 0.25f * (u[c - N] + u[c + N] + u[c - 1] + u[c + 1]);
    float d = omega * (gs - u[c]);
    u[c] += d;
    atomicMax((int *)maxdiff, __float_as_int(fabsf(d)));
}

void init(std::vector<float> &h) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            float v = 0.0f;
            if (fixed_cell(i, j) && i > 0 && i < N - 1 && j > 0 && j < N - 1) v = (j < N / 2) ? 1.0f : -1.0f;
            h[i * N + j] = v;
        }
}

int main() {
    std::vector<float> h(N * N);
    init(h);
    float *a, *b, *md;
    cudaMalloc(&a, N * N * sizeof(float));
    cudaMalloc(&b, N * N * sizeof(float));
    cudaMallocManaged(&md, sizeof(float));
    dim3 blk(16, 16), grd((N + 15) / 16, (N + 15) / 16);
    const float tol = 1e-5f;

    cudaMemcpy(a, h.data(), N * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(b, h.data(), N * N * sizeof(float), cudaMemcpyHostToDevice);
    int it = 0;
    for (; it < 200000; it++) {
        bool check = (it % 50 == 49);
        if (check) *md = 0.0f;
        jacobi<<<grd, blk>>>(a, b, md);
        std::swap(a, b);
        if (check) { cudaDeviceSynchronize(); if (*md < tol) { it++; break; } }
    }
    std::vector<float> vj(N * N);
    cudaMemcpy(vj.data(), a, N * N * sizeof(float), cudaMemcpyDeviceToHost);
    printf("Jacobi:         %6d iterations\n", it);

    cudaMemcpy(a, h.data(), N * N * sizeof(float), cudaMemcpyHostToDevice);
    const float omega = 2.0f / (1.0f + std::sin(3.14159265f / N));
    int is = 0;
    for (; is < 200000; is++) {
        bool check = (is % 50 == 49);
        if (check) *md = 0.0f;
        sor<<<grd, blk>>>(a, 0, omega, md);
        sor<<<grd, blk>>>(a, 1, omega, md);
        if (check) { cudaDeviceSynchronize(); if (*md < tol) { is++; break; } }
    }
    std::vector<float> vs(N * N);
    cudaMemcpy(vs.data(), a, N * N * sizeof(float), cudaMemcpyDeviceToHost);
    printf("red-black SOR:  %6d iterations (omega = %.4f)\n", is, omega);

    double diff = 0;
    for (int k = 0; k < N * N; k++) diff = std::fmax(diff, std::fabs(vj[k] - vs[k]));
    int mid = N / 2;
    printf("max |V_jacobi - V_sor| = %.1e\n", diff);
    printf("V at the centre = %.5f (0 by symmetry)\n", vs[mid * N + mid]);
    printf("field between the plates, E = -dV/dx (per cell), along the centre row:\n ");
    for (int j = mid - 6; j <= mid + 6; j += 2) printf(" %.4f", -(vs[mid * N + j + 1] - vs[mid * N + j - 1]) / 2);
    printf("\nfield outside the plates: %.4f\n", -(vs[mid * N + 10 + 1] - vs[mid * N + 10 - 1]) / 2);
    cudaFree(a); cudaFree(b); cudaFree(md);
}
```
- **L1–L4** Headers.
- **L6** A 65 × 65 grid (odd, so there's an exact centre cell).
- **L8–L12** Fixed cells: the outer walls, and two vertical plates 16 cells apart spanning the middle half of the box.
- **L14–L22** A Jacobi sweep from `u` into `v`. Fixed cells copy through unchanged. Every other cell takes the average of its four neighbours (∇²V = 0 means V equals the average of its neighbours). The largest change is tracked with the non-negative float `atomicMax` trick (§12).
- **L24–L32** A red–black SOR half-sweep in place, also tracking the largest update.
- **L34–L41** The initial state: plates at ±1 V, everything else 0.
- **L44–L51** Buffers and launch geometry.
- **L53–L65** Jacobi: two buffers swapped every iteration. Every 50th iteration it resets the maximum, then synchronises and checks it; the other iterations run without any host synchronisation.
- **L67–L79** SOR with the optimal ω for an N × N grid: two half-sweeps per iteration, in place.
- **L81–L89** Compare the two solutions, and print the potential at the centre and the field E = −dV/dx (per cell, central difference) along the middle row between the plates and outside them.

Output:

```text
Jacobi:           1250 iterations
red-black SOR:     150 iterations (omega = 1.9078)
max |V_jacobi - V_sor| = 1.6e-03
V at the centre = -0.00000 (0 by symmetry)
field between the plates, E = -dV/dx (per cell), along the centre row:
  0.1251 0.1250 0.1249 0.1248 0.1249 0.1250 0.1251
field outside the plates: -0.0394
```

What the run shows:

- **SOR needed 150 iterations, Jacobi 1250**, and Jacobi still isn't converged. The two solutions differ by 1.6 × 10⁻³, because Jacobi's stopping test fooled it: when a method converges slowly, each iteration changes the solution very little even though it's still far from the answer. A small *change* is not a small *error*. Robust solvers test the **residual** ∇²V (or run until the change is far below the accuracy needed). Run Jacobi with a tolerance of 10⁻⁷ and it needs tens of thousands of iterations; SOR's optimal ω makes the iteration count grow like N instead of N².
- **The centre potential is 0** by symmetry, to rounding.
- **Between the plates the field is uniform at 0.125 V per cell**, 2 V across 16 cells: the textbook parallel-plate capacitor. Outside the plates a weaker field of opposite sign closes the field lines (fringing), which a 1-D model would miss.

:::
