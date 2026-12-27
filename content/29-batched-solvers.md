---
title: Tridiagonal and Batched Solvers
part: Part VII · More from the Books
focus: ★★ Deeper
time: 9 h
summary: Linear systems that a matrix product can't solve. Why elimination looks sequential and how to break its chain with parallel cyclic reduction; thousands of small systems at once, with an interleaved layout that turns each step into a coalesced access; batched Cholesky factorisation; and how the large dense and sparse factorisations are organised around GEMM. Project: an alternating-direction implicit solver for the heat equation, with time steps far beyond the explicit limit.
---

Module 15 multiplied matrices and Module 17 solved sparse systems by iteration. Many programs need something else: *direct* solutions of systems that are small or have a narrow band, and very many of them. A spline through each row of an image, an implicit step along each line of a grid, a 6 × 6 system for each particle: the systems are easy, and the challenge is to solve a million of them.

## 29.1 Breaking the chain

A **tridiagonal** system couples each unknown to its two neighbours:

a[i]·x[i−1] + b[i]·x[i] + c[i]·x[i+1] = d[i].

On a CPU one uses the **Thomas algorithm**: a forward sweep eliminates the a's, a backward sweep finds the x's. It needs only about 8n operations. But each step uses the result of the one before. There's nothing to do in parallel *inside* one system.

**Parallel cyclic reduction (PCR)** pays with more work and gains parallelism. Take equation i, and use equations i − 1 and i + 1 to eliminate its two neighbours. What appears instead are the unknowns i − 2 and i + 2. Every equation can do this at the same time. Now the even and the odd unknowns form two separate systems. Repeat with distance 2, then 4, and after log₂ n steps each equation contains only its own unknown.

With the distance s, α = −a[i]/b[i−s] and γ = −c[i]/b[i+s]:

| New coefficient | Formula |
|---|---|
| a′[i] | α·a[i−s] |
| b′[i] | b[i] + α·c[i−s] + γ·a[i+s] |
| c′[i] | γ·c[i+s] |
| d′[i] | d[i] + α·d[i−s] + γ·d[i+s] |

Neighbours outside the system don't exist: their terms are left out. At the end x[i] = d[i]/b[i].

| | Operations | Parallel steps |
|---|---|---|
| Thomas | about 8n | 2n |
| PCR | about 12n·log₂ n | log₂ n |

:::quiz single
A block with 256 threads solves a tridiagonal system with 256 unknowns by PCR. How many steps are needed?
- [ ] 256
- [ ] 16
- [x] 8
- [ ] 1
> The distance doubles in each step: 1, 2, 4, …, 128. That's log₂ 256 = 8 steps.
:::

:::exercise PCR in shared memory
Write the kernel `pcr(a, b, c, d, x, n)`. Block number k solves the system stored at the positions k·n … k·n + n − 1, with one thread per unknown (n ≤ 256). In each step, every thread reads the old coefficients of its neighbours from shared memory, and only after a barrier writes its new ones. The starter writes too early.
```cuda starter
__global__ void pcr(const float *a, const float *b, const float *c, const float *d, float *x, int n) {
    __shared__ float A[256], B[256], C[256], D[256];
    int i = threadIdx.x, g = blockIdx.x * n + i;
    if (i < n) { A[i] = a[g]; B[i] = b[g]; C[i] = c[g]; D[i] = d[g]; }
    __syncthreads();
    for (int s = 1; s < n; s *= 2) {
        if (i < n) {
            float na = 0, nb = B[i], nc = 0, nd = D[i];
            if (i - s >= 0) { float al = -A[i] / B[i - s]; na = al * A[i - s]; nb += al * C[i - s]; nd += al * D[i - s]; }
            if (i + s < n) { float ga = -C[i] / B[i + s]; nc = ga * C[i + s]; nb += ga * A[i + s]; nd += ga * D[i + s]; }
            A[i] = na; B[i] = nb; C[i] = nc; D[i] = nd;
        }
        __syncthreads();
    }
    if (i < n) x[g] = D[i] / B[i];
}
```
```cuda solution
__global__ void pcr(const float *a, const float *b, const float *c, const float *d, float *x, int n) {
    __shared__ float A[256], B[256], C[256], D[256];
    int i = threadIdx.x, g = blockIdx.x * n + i;
    if (i < n) { A[i] = a[g]; B[i] = b[g]; C[i] = c[g]; D[i] = d[g]; }
    __syncthreads();
    for (int s = 1; s < n; s *= 2) {
        float na = 0, nb = 1, nc = 0, nd = 0;
        if (i < n) {
            nb = B[i]; nd = D[i];
            if (i - s >= 0) { float al = -A[i] / B[i - s]; na = al * A[i - s]; nb += al * C[i - s]; nd += al * D[i - s]; }
            if (i + s < n) { float ga = -C[i] / B[i + s]; nc = ga * C[i + s]; nb += ga * A[i + s]; nd += ga * D[i + s]; }
        }
        __syncthreads();
        if (i < n) { A[i] = na; B[i] = nb; C[i] = nc; D[i] = nd; }
        __syncthreads();
    }
    if (i < n) x[g] = D[i] / B[i];
}
```
```cuda tests
int main() {
    const int sys = 5;
    for (int n : {1, 7, 100, 256}) {
        float *m;
        cudaMallocManaged(&m, 5 * sys * n * sizeof(float));
        float *a = m, *b = m + sys * n, *c = b + sys * n, *d = c + sys * n, *x = d + sys * n;
        for (int k = 0; k < sys * n; k++) {
            int i = k % n;
            a[k] = i > 0 ? -1.0f - 0.1f * (k % 3) : 0.0f;
            c[k] = i < n - 1 ? -1.0f + 0.2f * (k % 2) : 0.0f;
            b[k] = 3.0f + 0.01f * k / n;
        }
        for (int k = 0; k < sys * n; k++) {            // right-hand side for the solution i + 1 + system
            int i = k % n, q = k / n;
            float v = (float)(i + 1 + q);
            d[k] = a[k] * (v - 1) + b[k] * v + c[k] * (v + 1);
        }
        pcr<<<sys, 256>>>(a, b, c, d, x, n);
        CHECK_CUDA(cudaDeviceSynchronize());
        double worst = 0;
        for (int k = 0; k < sys * n; k++) worst = fmax(worst, fabs(x[k] - (k % n + 1 + k / n)) / (k % n + 1 + k / n));
        CHECK(worst < 2e-5);
        cudaFree(m);
    }
    return CM_DONE();
}
```
- **`A`, `B`, `C`, `D`** are the block's private copy. All the steps work in shared memory, and global memory is touched only at the beginning and the end.
- **The first half of a step** only reads, and keeps the results in registers.
- **The two barriers** separate reading from writing. In the starter a fast thread overwrites its coefficients while its neighbours still need the old ones: a data race. Whether you notice depends on the timing, which is what makes such bugs expensive.
- **The variables `na` … `nd` are declared outside the `if`**, because they must survive the barrier. The barrier itself stays outside every `if`: all the threads of the block must reach it, those with i ≥ n too.
- **After the last step** the neighbours at the distance s ≥ n don't exist any more, and each equation reads b·x = d.
:::

## 29.2 Many systems: turn the problem round

Usually there isn't one long system but thousands of short ones. Then the best plan is the simplest: **one thread per system**, and each thread runs the sequential Thomas algorithm. Nobody has to wait for anybody.

What decides about the speed is the *layout*. If the systems lie one after the other, thread t starts at t·n: the 32 threads of a warp touch 32 distant places. **Interleave** them instead: element i of system s is at `i * batch + s`. Now a warp reads 32 neighbouring values in each step. It's the step from an array of structures to a structure of arrays (Module 7), applied to linear systems.

:::exercise Thomas for a batch
Write the kernel `thomas(a, b, c, d, cp, n, batch)`: thread s solves system s with the interleaved layout, and the solution replaces `d`. `cp` is scratch space of the same size. Forward: cp₀ = c₀/b₀, d₀ = d₀/b₀, then m = 1/(bᵢ − aᵢ·cpᵢ₋₁), cpᵢ = cᵢ·m, dᵢ = (dᵢ − aᵢ·dᵢ₋₁)·m. Backward: dᵢ = dᵢ − cpᵢ·dᵢ₊₁. The starter uses the layout of a CPU, one system after the other.
```cuda starter
__global__ void thomas(const float *a, const float *b, const float *c, float *d, float *cp, int n, int batch) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= batch) return;
    int k = s * n;
    cp[k] = c[k] / b[k];
    d[k] = d[k] / b[k];
    for (int i = 1; i < n; i++) {
        k++;
        float m = 1.0f / (b[k] - a[k] * cp[k - 1]);
        cp[k] = c[k] * m;
        d[k] = (d[k] - a[k] * d[k - 1]) * m;
    }
    for (int i = n - 2; i >= 0; i--) {
        k--;
        d[k] -= cp[k] * d[k + 1];
    }
}
```
```cuda solution
__global__ void thomas(const float *a, const float *b, const float *c, float *d, float *cp, int n, int batch) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= batch) return;
    int k = s;
    float cprev = c[k] / b[k], dprev = d[k] / b[k];
    cp[k] = cprev;
    d[k] = dprev;
    for (int i = 1; i < n; i++) {
        k += batch;
        float m = 1.0f / (b[k] - a[k] * cprev);
        cprev = c[k] * m;
        dprev = (d[k] - a[k] * dprev) * m;
        cp[k] = cprev;
        d[k] = dprev;
    }
    for (int i = n - 2; i >= 0; i--) {
        k -= batch;
        dprev = d[k] - cp[k] * dprev;
        d[k] = dprev;
    }
}
```
```cuda tests
int main() {
    const int n = 50, batch = 300, N = n * batch;
    float *m;
    cudaMallocManaged(&m, 5 * N * sizeof(float));
    float *a = m, *b = m + N, *c = m + 2 * N, *d = m + 3 * N, *cp = m + 4 * N;
    for (int i = 0; i < n; i++)
        for (int s = 0; s < batch; s++) {
            int k = i * batch + s;
            a[k] = i > 0 ? -1.0f : 0.0f;
            c[k] = i < n - 1 ? -1.0f : 0.0f;
            b[k] = 2.5f + 0.01f * s;
            float v = 1.0f + s % 7 + 0.1f * i;
            d[k] = a[k] * (v - 0.1f) + b[k] * v + c[k] * (v + 0.1f);
        }
    thomas<<<(batch + 127) / 128, 128>>>(a, b, c, d, cp, n, batch);
    CHECK_CUDA(cudaDeviceSynchronize());
    double worst = 0;
    for (int i = 0; i < n; i++)
        for (int s = 0; s < batch; s++) worst = fmax(worst, fabs(d[i * batch + s] - (1.0 + s % 7 + 0.1 * i)));
    CHECK(worst < 1e-4);
    cudaFree(m);
    return CM_DONE();
}
```
- **`k = s`, then `k += batch`** walks through one system in the interleaved layout. All 32 threads of a warp are always in the same row, so each access is coalesced.
- **`cprev`, `dprev`** keep the last values in registers. The starter reads them from memory again, although it has just written them.
- **The backward sweep** goes the same way back.
- **No division twice**: `m` is calculated once and used for both.
:::

:::quiz multi
Which statements are true?
- [x] For thousands of short systems, one thread per system is a good plan
- [x] The interleaved layout makes the accesses of a warp coalesced
- [ ] PCR needs fewer operations than Thomas
- [x] A single long system needs a method such as PCR, or a combination of PCR and Thomas
> The usual combination for one long system: a few PCR steps split it into many independent ones, and then each thread solves one of those with Thomas.
:::

## 29.3 Small dense matrices in a batch

The same idea works for small **dense** systems: a covariance matrix per track in a detector, a stiffness matrix per element, a normal-equation matrix per pixel. For sizes up to about 32, give each matrix to one thread and interleave. For larger ones, give each matrix to a *block*.

:::exercise Batched Cholesky
Write the kernel template `cholesky<N>(A, batch)`: thread s factorises the symmetric positive definite N × N matrix number s in place, A = L·Lᵀ. Element (i, j) of matrix s is at `(i * N + j) * batch + s`. Only the lower triangle is read and written. Column by column: Lⱼⱼ = √(Aⱼⱼ − Σₖ Lⱼₖ²), then Lᵢⱼ = (Aᵢⱼ − Σₖ Lᵢₖ·Lⱼₖ)/Lⱼⱼ for i > j, with k < j. The starter forgets the sum in the elements below the diagonal.
```cuda starter
template <int N>
__global__ void cholesky(float *A, int batch) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= batch) return;
    float L[N][N];
    for (int i = 0; i < N; i++)
        for (int j = 0; j <= i; j++) L[i][j] = A[(i * N + j) * batch + s];
    for (int j = 0; j < N; j++) {
        for (int k = 0; k < j; k++) L[j][j] -= L[j][k] * L[j][k];
        L[j][j] = sqrtf(L[j][j]);
        for (int i = j + 1; i < N; i++) L[i][j] /= L[j][j];
    }
    for (int i = 0; i < N; i++)
        for (int j = 0; j <= i; j++) A[(i * N + j) * batch + s] = L[i][j];
}
```
```cuda solution
template <int N>
__global__ void cholesky(float *A, int batch) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= batch) return;
    float L[N][N];
    for (int i = 0; i < N; i++)
        for (int j = 0; j <= i; j++) L[i][j] = A[(i * N + j) * batch + s];
    for (int j = 0; j < N; j++) {
        for (int k = 0; k < j; k++) L[j][j] -= L[j][k] * L[j][k];
        L[j][j] = sqrtf(L[j][j]);
        float inv = 1.0f / L[j][j];
        for (int i = j + 1; i < N; i++) {
            for (int k = 0; k < j; k++) L[i][j] -= L[i][k] * L[j][k];
            L[i][j] *= inv;
        }
    }
    for (int i = 0; i < N; i++)
        for (int j = 0; j <= i; j++) A[(i * N + j) * batch + s] = L[i][j];
}
```
```cuda tests
int main() {
    constexpr int N = 5;
    const int batch = 200;
    float *A;
    cudaMallocManaged(&A, N * N * batch * sizeof(float));
    auto ref = [](int i, int j, int s) { return i == j ? 2.0 + i + s % 5 : 0.3 * (i + 1) - 0.2 * j + 0.01 * (s % 9); };
    for (int s = 0; s < batch; s++)
        for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++) {
                double v = 0;
                for (int k = 0; k <= (i < j ? i : j); k++) v += ref(i, k, s) * ref(j, k, s);
                A[(i * N + j) * batch + s] = (float)v;
            }
    cholesky<N><<<(batch + 63) / 64, 64>>>(A, batch);
    CHECK_CUDA(cudaDeviceSynchronize());
    double worst = 0;
    for (int s = 0; s < batch; s++)
        for (int i = 0; i < N; i++)
            for (int j = 0; j <= i; j++) worst = fmax(worst, fabs(A[(i * N + j) * batch + s] - ref(i, j, s)));
    CHECK(worst < 1e-4);
    cudaFree(A);
    return CM_DONE();
}
```
- **`L[N][N]`** is a local array of the thread. Because N is a template parameter, the compiler unrolls the loops and can keep all the elements in registers, at least for small N. With a run-time N the array would live in local memory, that is, in slow global memory (Module 10).
- **`inv`** replaces N − j − 1 divisions by one.
- **The starter** divides without subtracting the contributions of the earlier columns, so the first column is right and the others aren't.
- **A production version** also checks that each `L[j][j]` is positive before the root, and reports the matrices that fail.
:::

**In the libraries.** cuBLAS and cuSOLVER have batched versions of many routines (`getrfBatched`, `potrfBatched`), and cuSPARSE solves batches of tridiagonal systems (`gtsv2StridedBatch`, `gtsvInterleavedBatch`). MAGMA has the largest collection. Write your own only for very small N that's known at compile time.

## 29.4 One large matrix

For one large dense matrix the factorisations are organised in **blocks of columns**. Factorise a narrow panel, solve a triangular system, and update the whole rest of the matrix. The update is a matrix product, and for a large matrix nearly all the operations are in it. So a factorisation runs almost as fast as GEMM (Module 15). The panel itself has little parallelism. Many programs leave it to the CPU while the GPU is still busy with the last update: this **look-ahead** hides the slow part.

For **sparse** direct solvers the elimination tree tells which columns are independent. That's a research subject of its own: use cuDSS, or an iterative method.

:::quiz single
Why does a blocked factorisation run nearly as fast as a matrix product?
- [ ] Because panels are factorised in half precision
- [x] Because for a large matrix nearly all the operations are in the update, which is a matrix product
- [ ] Because it has fewer operations than a product
- [ ] Because the CPU does most of the work
> The panels cost of the order n²·nb, the updates n³.
:::

## Challenge questions

1. **Which method?** (a) One system with 10⁷ unknowns. (b) 10⁵ systems with 64 unknowns. (c) 100 systems with 512 unknowns.

:::answer Answer
(a) One long system. A few steps of PCR split it: after k steps there are 2ᵏ independent systems, and then each thread solves one with Thomas. The combination has much less work than PCR down to the end. (b) Thomas with one thread per system, interleaved: 10⁵ threads keep any GPU busy, and the work is minimal. (c) With only 100 threads the GPU would be nearly empty. Use one block per system, with PCR in shared memory: 100 blocks of 512 threads. The rule: first count how many independent threads you need, then choose the method with the least work that supplies them.
:::

2. **Stability.** Neither Thomas nor PCR exchanges rows. When is this a problem, and when not?

:::answer Answer
It's safe for diagonally dominant matrices (|b| ≥ |a| + |c|), and for symmetric positive definite ones. The matrices of implicit diffusion steps and of splines belong to these. For general matrices a pivot can become small or zero, and the result is wrong although the matrix is harmless. Then use a routine with pivoting: `gtsv2` in cuSPARSE pivots, the versions with `_nopivot` in their names don't. And in any case: check the residual.
:::

## Module project: an implicit heat solver (ADI)

The explicit step for the heat equation (Module 16) is unstable if r = D·Δt/Δx² exceeds ¼ in two dimensions. An implicit step has no such limit, but couples all the N² unknowns. The **alternating-direction implicit** method of Peaceman and Rachford (1955) splits each step into two halves, and each half is implicit along *one* direction only:

- (1 − r/2·δₓ²) u* = (1 + r/2·δ_y²) uⁿ: one tridiagonal system per row,
- (1 − r/2·δ_y²) uⁿ⁺¹ = (1 + r/2·δₓ²) u*: one per column.

δ² is the second difference u₋ − 2u + u₊. The method is second order in time and space, and unconditionally stable for this problem.

**Design decisions**

- *One kernel for both directions.* A line is given by its start and its stride: along the columns the stride is N, along the rows 1.
- *One thread per line.* Along the columns the layout is interleaved by nature, and coalesced. Along the rows it's the bad one. A serious program transposes in between (Module 8).
- *Test.* The start sin(πx)·sin(πy) keeps its shape and decays with exp(−2π²Dt). Use r = 20, eighty times the explicit limit.

**Milestones**: (1) the right-hand side in one direction; (2) the sweep; (3) both halves; (4) comparison with the exact decay; (5) halve Δx and Δt and watch the error.

:::answer Full solution with line-by-line explanation

```cuda
#include <cstdio>
#include <cmath>

using real = double;

// Each thread solves one line: (1 - r/2 dd_along) v = (1 + r/2 dd_across) u.   n inner points, walls = 0
__global__ void half_step(const real *u, real *v, real *cp, int n, real r, bool rows) {
    int line = blockIdx.x * blockDim.x + threadIdx.x;
    if (line >= n) return;
    int along = rows ? 1 : n, across = rows ? n : 1;
    int k = line * across;
    real h = r / 2, cprev = 0, dprev = 0;
    for (int i = 0; i < n; i++, k += along) {
        real below = line > 0 ? u[k - across] : 0;
        real above = line < n - 1 ? u[k + across] : 0;
        real rhs = u[k] + h * (below - 2 * u[k] + above);
        real m = 1 / (1 + r + h * cprev);                     // a = c = -h, b = 1 + r
        cprev = -h * m;
        dprev = (rhs + h * dprev) * m;
        cp[k] = cprev;
        v[k] = dprev;
    }
    k -= along;
    for (int i = n - 2; i >= 0; i--) {
        k -= along;
        dprev = v[k] - cp[k] * dprev;
        v[k] = dprev;
    }
}

double solve(int n, real r, int steps, float *ms) {                // returns the largest error
    const double pi = 3.14159265358979, dx = 1.0 / (n + 1), t = steps * r * dx * dx;
    real *u, *v, *cp;
    cudaMallocManaged(&u, n * n * sizeof(real));
    cudaMalloc(&v, n * n * sizeof(real));
    cudaMalloc(&cp, n * n * sizeof(real));
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) u[i * n + j] = sin(pi * (i + 1) * dx) * sin(pi * (j + 1) * dx);
    int blocks = (n + 63) / 64;
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int s = 0; s < steps; s++) {
        half_step<<<blocks, 64>>>(u, v, cp, n, r, true);
        half_step<<<blocks, 64>>>(v, u, cp, n, r, false);
    }
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    cudaEventElapsedTime(ms, a, b);
    cudaDeviceSynchronize();
    double decay = exp(-2 * pi * pi * t), worst = 0;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            double exact = decay * sin(pi * (i + 1) * dx) * sin(pi * (j + 1) * dx);
            worst = fmax(worst, fabs(u[i * n + j] - exact));
        }
    printf("  t = %.4f, peak: %.5f exact, error %.2e\n", t, decay, worst);
    cudaFree(u); cudaFree(v); cudaFree(cp);
    cudaEventDestroy(a); cudaEventDestroy(b);
    return worst;
}

int main() {
    const real r = 20;                                             // the explicit method needs r <= 0.25
    double e[3];
    float ms;
    int n = 31, steps = 4;
    for (int k = 0; k < 3; k++) {                                  // same time t, dx and dt halved each time
        printf("%3d x %3d grid, %2d steps with r = %.0f\n", n, n, steps, r * (1 << k));
        e[k] = solve(n, r * (1 << k), steps, &ms);
        n = 2 * n + 1;
        steps *= 2;
    }
    printf("error ratios: %.2f and %.2f (second order: 4)\n", e[0] / e[1], e[1] / e[2]);
    if (cudaGetLastError() != cudaSuccess) return 1;
    solve(1023, r, 10, &ms);
    printf("1023 x 1023 grid: %.3f ms per time step\n", ms / 10);
    return 0;
}
```

**`real`.** Double precision, although a T4 is slow at it. In single precision the last error ratio is 2.9 instead of 4: with r = 80 the rounding errors are already as large as the error of the method. Try it.

**`half_step`.** `along` is the distance between neighbours in the line that's being solved, `across` the distance to the neighbouring lines. The right-hand side needs only the explicit half, across the line. So it can be calculated in the same loop as the forward sweep, and no additional array is necessary. The coefficients a = c = −r/2 and b = 1 + r are the same everywhere. Therefore the general formula m = 1/(b − a·cp) becomes 1/(1 + r + h·cp).

**The two launches** go from `u` to `v` and back. No synchronisation is needed between them: kernels of the same stream run in order.

**`solve`** measures with events, compares with the exact decay, and returns the largest error.

**`main`.** If Δx is halved and the time step too, r = D·Δt/Δx² doubles. The error must fall by a factor of 4.

Output on the T4:

```text
 31 x  31 grid,  4 steps with r = 20
  t = 0.0781, peak: 0.21393 exact, error 7.59e-04
 63 x  63 grid,  8 steps with r = 40
  t = 0.0781, peak: 0.21393 exact, error 1.89e-04
127 x 127 grid, 16 steps with r = 80
  t = 0.0781, peak: 0.21393 exact, error 4.73e-05
error ratios: 4.01 and 4.00 (second order: 4)
  t = 0.0002, peak: 0.99624 exact, error 2.93e-09
1023 x 1023 grid: 4.201 ms per time step
```

**Reading the results.** With a time step 80 times beyond the explicit limit (and 320 times on the finest grid) the solution is smooth, and the error falls by a factor of 4. A step on the large grid takes 4.2 ms, in which about 100 MB are read and written; that would need less than half a millisecond at full bandwidth. The sweep along the rows is the slower half, because the threads of a warp are n floats apart. Exchange it for a transpose plus a second sweep along the columns, and measure whether it pays.
:::
