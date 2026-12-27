---
title: "Fluids: the Lattice Boltzmann Method"
part: Part VII · More from the Books
focus: ★★ Deeper
time: 9 h
summary: A method for flowing fluids that might have been invented for GPUs. From particles that hop on a lattice to the Navier–Stokes equations; collision and streaming; the pull scheme in one kernel; the structure of arrays and what 72 bytes per cell mean for the speed; walls by bounce-back, and forces. Project: a channel flow whose computed profile agrees with the exact parabola, and a measurement of how many million cells per second your GPU updates.
---

Water in a pipe, air round a car, blood in a vessel: all follow the Navier–Stokes equations. Classic solvers must calculate a pressure in each time step, and that's a large linear system (Module 16). The **lattice Boltzmann method** (LBM) avoids it. It simulates neither the equations nor single molecules, but something between the two: how many particles in each cell fly in which direction. Every cell needs only its direct neighbours. So it has become one of the great successes of GPU computing.

## 32.1 Particles on a lattice

In two dimensions there are usually nine directions, the lattice **D2Q9**: rest, four straight, four diagonal. Each cell stores nine numbers fᵢ. The macroscopic quantities are sums:

- density ρ = Σ fᵢ,
- velocity u = (1/ρ) Σ fᵢ·cᵢ.

One time step has two parts:

1. **Collision**, in each cell alone: the fᵢ relax towards an equilibrium that depends only on ρ and u:

   fᵢ ← fᵢ − (fᵢ − fᵢᵉᑫ)/τ, with fᵢᵉᑫ = wᵢ·ρ·(1 + 3(cᵢ·u) + 4.5(cᵢ·u)² − 1.5u²).

2. **Streaming**: each fᵢ moves to the neighbour in its direction.

The weights wᵢ are 4/9 (rest), 1/9 (straight) and 1/36 (diagonal). The relaxation time τ decides about the viscosity: **ν = (τ − ½)/3** in lattice units. That's all. It can be shown that density and velocity then obey the Navier–Stokes equations, as long as the speed is small compared with the speed of sound, 1/√3 ≈ 0.58. Keep |u| below 0.1.

:::exercise The equilibrium
Write the function `equilibrium(i, rho, ux, uy)` for the directions with cx = {0, 1, 0, −1, 0, 1, −1, −1, 1} and cy = {0, 0, 1, 0, −1, 1, 1, −1, −1}. The starter has a wrong sign.
```cuda starter
__host__ __device__ inline float equilibrium(int i, float rho, float ux, float uy) {
    const int cx[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1}, cy[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
    float w = i == 0 ? 4.0f / 9 : i < 5 ? 1.0f / 9 : 1.0f / 36;
    float cu = cx[i] * ux + cy[i] * uy;
    return w * rho * (1.0f + 3.0f * cu + 4.5f * cu * cu + 1.5f * (ux * ux + uy * uy));
}
```
```cuda solution
__host__ __device__ inline float equilibrium(int i, float rho, float ux, float uy) {
    const int cx[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1}, cy[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
    float w = i == 0 ? 4.0f / 9 : i < 5 ? 1.0f / 9 : 1.0f / 36;
    float cu = cx[i] * ux + cy[i] * uy;
    return w * rho * (1.0f + 3.0f * cu + 4.5f * cu * cu - 1.5f * (ux * ux + uy * uy));
}
```
```cuda tests
__global__ void moments(float rho, float ux, float uy, float *m) {
    const int cx[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1}, cy[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
    if (threadIdx.x > 0) return;
    for (int k = 0; k < 4; k++) m[k] = 0;
    for (int i = 0; i < 9; i++) {
        float f = equilibrium(i, rho, ux, uy);
        m[0] += f;
        m[1] += f * cx[i];
        m[2] += f * cy[i];
        m[3] += f * cx[i] * cy[i];
    }
}
int main() {
    float *m;
    cudaMallocManaged(&m, 4 * sizeof(float));
    moments<<<1, 32>>>(1.2f, 0.08f, -0.05f, m);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_DBL(m[0], 1.2, 1e-6);
    CHECK_DBL(m[1], 1.2 * 0.08, 1e-6);
    CHECK_DBL(m[2], -1.2 * 0.05, 1e-6);
    CHECK_DBL(m[3], -1.2 * 0.08 * 0.05, 1e-6);
    CHECK_DBL(equilibrium(0, 1.0f, 0.0f, 0.0f), 4.0 / 9, 1e-7);
    cudaFree(m);
    return CM_DONE();
}
```
- **`w`** chooses the weight by the number of the direction: 0 is rest, 1 to 4 straight, 5 to 8 diagonal.
- **`cu`** is the component of the velocity in this direction.
- **The tests** check what a collision must not change: the sum is ρ, the first moment is ρu. The momentum flux ρ·uₓ·u_y must be right too, or the fluid would obey the wrong equations. With the sign of the starter, mass is created out of nothing.
:::

:::quiz single
What does a collision change in a cell?
- [ ] The density
- [ ] The momentum
- [x] Only how the particles are distributed over the directions
- [ ] The number of directions
> Mass and momentum are conserved, since the equilibrium has the same ρ and u. That's exactly what makes it a fluid.
:::

## 32.2 One kernel, two arrays

Both parts fit into one kernel. The **pull scheme**: each cell *fetches* from its neighbours what flies towards it, calculates ρ and u, collides, and writes the result to its own place in a second array. Then the arrays are swapped.

**Layout.** All the f₁ together, then all the f₂, and so on: structure of arrays, `f[i * cells + cell]`. A warp then reads nine coalesced lines. (For a CPU the opposite is often better.)

**How fast can it be?** Each cell reads 9 floats and writes 9: 72 bytes. The arithmetic is only about 100 operations. So the memory is the limit:

largest rate = bandwidth / 72 bytes.

With the 320 GB/s of a T4: 4400 million lattice updates per second (MLUPS) at most, and with a realistic 250 GB/s about 3500. If you measure 500, something is wrong with your accesses. In three dimensions with 19 directions it's 152 bytes. Professional codes save memory and time by updating *in place* (the "AA pattern" and its relatives), and by storing the numbers in 16 bits.

:::exercise Streaming by pulling
Write the kernel `stream(f, g, nx, ny)`: cell (x, y) fetches for each direction i the value from the cell (x − cx, y − cy), with periodic borders. Index: `f[i * nx * ny + y * nx + x]`. Launch with one thread per cell. The starter pushes in the wrong direction.
```cuda starter
__constant__ int CX[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
__constant__ int CY[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1};

__global__ void stream(const float *f, float *g, int nx, int ny) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nx * ny) return;
    int x = c % nx, y = c / nx;
    for (int i = 0; i < 9; i++) {
        int sx = (x + CX[i] + nx) % nx, sy = (y + CY[i] + ny) % ny;
        g[i * nx * ny + c] = f[i * nx * ny + sy * nx + sx];
    }
}
```
```cuda solution
__constant__ int CX[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
__constant__ int CY[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1};

__global__ void stream(const float *f, float *g, int nx, int ny) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nx * ny) return;
    int x = c % nx, y = c / nx;
    for (int i = 0; i < 9; i++) {
        int sx = x - CX[i], sy = y - CY[i];
        if (sx < 0) sx += nx; else if (sx >= nx) sx -= nx;
        if (sy < 0) sy += ny; else if (sy >= ny) sy -= ny;
        g[i * nx * ny + c] = f[i * nx * ny + sy * nx + sx];
    }
}
```
```cuda tests
int main() {
    const int nx = 10, ny = 6, N = nx * ny;
    const int cx[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1}, cy[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
    float *f, *g;
    cudaMallocManaged(&f, 9 * N * sizeof(float));
    cudaMallocManaged(&g, 9 * N * sizeof(float));
    for (int k = 0; k < 9 * N; k++) f[k] = 0;
    for (int i = 0; i < 9; i++) f[i * N + 0] = 1.0f + i;                    // everything starts in cell (0, 0)
    stream<<<1, 64>>>(f, g, nx, ny);
    CHECK_CUDA(cudaDeviceSynchronize());
    int right = 0;
    float sum = 0;
    for (int i = 0; i < 9; i++) right += g[i * N + ((cy[i] + ny) % ny) * nx + (cx[i] + nx) % nx] == 1.0f + i;
    for (int k = 0; k < 9 * N; k++) sum += g[k];
    CHECK_INT(right, 9);
    CHECK_DBL(sum, 45, 1e-5);
    cudaFree(f); cudaFree(g);
    return CM_DONE();
}
```
- **Pulling**: what flies in the direction c and arrives here comes from here − c.
- **The comparisons** replace `%`. An integer division is one of the slowest operations of a GPU.
- **`__constant__`** puts the small tables into constant memory. A production code writes the nine directions out by hand or with templates.
- **The starter** lets everything fly backwards. The flow would look plausible, but mirrored.
:::

## 32.3 Walls and forces

**Walls: bounce-back.** A particle that would fly into a wall comes back in the opposite direction. In the pull scheme: if the cell from which one wants to fetch direction i is solid, take instead the *opposite* direction from the own cell. The wall then lies halfway between the two cells. It's one line of code, and works for any shape, even for the pores of a sandstone read from a scan. That's the main reason why engineers love the method.

**Forces** (gravity, or a pressure difference along a pipe) add a term to the collision. In the form of Guo, Zheng and Shi (2002):

- u = (Σ fᵢcᵢ + F/2)/ρ,
- added to fᵢ: (1 − 1/(2τ))·wᵢ·(3(cᵢ − u) + 9(cᵢ·u)cᵢ)·F.

:::quiz multi
Which statements about LBM are true?
- [x] Each cell needs only its direct neighbours, so halos between several GPUs are thin
- [x] A complicated wall costs hardly more than a straight one
- [ ] The time step can be chosen as large as you like
- [x] The speed is limited by the memory bandwidth, not by the arithmetic
> The time step is fixed by the lattice: one cell per step. And the velocity must remain well below the speed of sound.
:::

**Stability.** If τ comes close to ½, the viscosity becomes small, and the calculation can explode. Better collision rules relax different quantities at different rates (TRT, MRT, cumulants), or add a model for the small eddies.

## Challenge questions

1. **Units.** You want to simulate a pipe with a diameter of 1 cm, water (ν = 10⁻⁶ m²/s) and a speed of 1 cm/s, with 100 cells across. How do you choose the lattice speed and τ?

:::answer Answer
Only dimensionless numbers count. The Reynolds number is u·L/ν = 0.01 · 0.01/10⁻⁶ = 100. In the lattice it must be the same: u·100/ν = 100, so ν = u. With u = 0.05 this gives ν = 0.05 and τ = 3ν + ½ = 0.65: comfortable. One time step then corresponds to Δt = u_lattice·Δx/u = 0.05 · 10⁻⁴/0.01 = 5·10⁻⁴ s. With u = 0.1 the steps would be twice as long, but the error from the finite speed of sound, which grows with u², four times as large.
:::

2. **Two GPUs.** The domain is cut into two halves. What must be sent per step, and how do you hide the time it needs?

:::answer Answer
Only the directions that cross the cut: three of nine in two dimensions, five of nineteen in three. So for a cut with L cells 3L floats in each direction. Hide it as in Module 20: calculate the cells next to the cut first, start their transfer in a second stream, calculate the interior meanwhile, and wait for both. If the interior takes longer than the transfer, the communication costs nothing.
:::

## Module project: flow through a channel

Between two plates a force drives a fluid. After some time the profile is a parabola: u(y) = F/(2νρ)·y·(H − y), the flow of Hagen and Poiseuille. It's the standard test for every flow solver.

For this flow there's a famous fact: with bounce-back walls and the simple collision, the error of the wall position vanishes if (τ − ½)² = 3/16, that is τ = 0.9330. Then the method gives the parabola *exactly*. Use it as a sharp test. Then try another τ.

**Design decisions**

- *One kernel* `step`: pull, bounce-back, moments, force, collision.
- *Store fᵢ − wᵢ* instead of fᵢ. In single precision this saves two to three digits, since the interesting deviations are tiny.
- *Directions in x periodic*, walls at the top and at the bottom.
- *Second part*: a large grid, to measure the updates per second.

**Milestones**: (1) a fluid at rest stays at rest; (2) the force accelerates it; (3) walls; (4) the profile; (5) the measurement.

:::answer Full solution with line-by-line explanation

```cuda
#include <cmath>
#include <cstdio>
#include <utility>

__constant__ int CX[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
__constant__ int CY[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
__constant__ int OPP[9] = {0, 3, 4, 1, 2, 7, 8, 5, 6};
__constant__ float W[9] = {4.0f / 9, 1.0f / 9, 1.0f / 9, 1.0f / 9, 1.0f / 9, 1.0f / 36, 1.0f / 36, 1.0f / 36, 1.0f / 36};

// f and g hold the deviations f_i - w_i after the collision
__global__ void step(const float *f, float *g, int nx, int ny, float omega, float force) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= nx || y >= ny) return;
    int cells = nx * ny, c = y * nx + x;
    float h[9], drho = 0, mx = 0, my = 0;
    for (int i = 0; i < 9; i++) {
        int sx = x - CX[i], sy = y - CY[i];
        if (sx < 0) sx += nx; else if (sx >= nx) sx -= nx;
        if (sy < 0 || sy >= ny) h[i] = f[OPP[i] * cells + c];            // a wall: my own particle comes back
        else h[i] = f[i * cells + sy * nx + sx];
        drho += h[i];
        mx += CX[i] * h[i];
        my += CY[i] * h[i];
    }
    float rho = 1.0f + drho;
    float ux = (mx + 0.5f * force) / rho, uy = my / rho, uu = 1.5f * (ux * ux + uy * uy);
    for (int i = 0; i < 9; i++) {
        float cu = CX[i] * ux + CY[i] * uy;
        float eq = W[i] * (drho + rho * (3.0f * cu + 4.5f * cu * cu - uu));                 // minus w_i already
        float push = (1.0f - 0.5f * omega) * W[i] * force * (3.0f * (CX[i] - ux) + 9.0f * cu * CX[i]);
        g[i * cells + c] = h[i] - omega * (h[i] - eq) + push;
    }
}

float run(float **f, float **g, int nx, int ny, int steps, float tau, float force) {
    dim3 block(32, 4), grid((nx + 31) / 32, (ny + 3) / 4);
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int s = 0; s < steps; s++) {
        step<<<grid, block>>>(*f, *g, nx, ny, 1.0f / tau, force);
        std::swap(*f, *g);
    }
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    cudaDeviceSynchronize();
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms;
}

void allocate(float **f, float **g, int nx, int ny) {
    size_t bytes = 9 * sizeof(float) * nx * ny;
    cudaMalloc(f, bytes);
    cudaMalloc(g, bytes);
    cudaMemset(*f, 0, bytes);                                             // a fluid at rest: all deviations are 0
}

double channel(float tau, bool show) {                                    // returns the largest relative error
    const int nx = 32, ny = 16;
    const float nu = (tau - 0.5f) / 3, top = 0.05f;                       // the speed that we want in the middle
    const float force = 8 * nu * top / (ny * ny);
    float *f, *g, h[9 * nx * ny];
    allocate(&f, &g, nx, ny);
    run(&f, &g, nx, ny, 4000, tau, force);
    cudaMemcpy(h, f, sizeof(h), cudaMemcpyDeviceToHost);
    double worst = 0;
    for (int y = 0; y < ny; y++) {
        double rho = 1, m = 0;
        const int cx[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
        for (int i = 0; i < 9; i++) {
            double v = h[i * nx * ny + y * nx + 5];
            rho += v;
            m += cx[i] * v;
        }
        double u = (m - 0.5 * force) / rho;                               // h is after the collision
        double exact = force / (2 * nu) * (y + 0.5) * (ny - y - 0.5);
        worst = fmax(worst, fabs(u - exact) / top);
        if (show && y < ny / 2) printf("  y = %4.1f   u = %.6f   exact %.6f\n", y + 0.5, u, exact);
    }
    cudaFree(f);
    cudaFree(g);
    return worst;
}

int main() {
    const float magic = 0.5f + sqrtf(3.0f / 16);
    double e = channel(magic, true);
    printf("tau = %.4f: largest error %.1e of the maximum\n", magic, e);
    printf("tau = 2.0000: largest error %.1e of the maximum\n", channel(2.0f, false));
    const int n = 1024, steps = 20;
    float *f, *g;
    allocate(&f, &g, n, n);
    run(&f, &g, n, n, 2, 0.8f, 1e-6f);                                    // warm-up
    float ms = run(&f, &g, n, n, steps, 0.8f, 1e-6f);
    double rate = (double)n * n * steps / (ms * 1e3);
    printf("%d x %d cells: %.0f million updates per second, %.0f GB/s\n", n, n, rate, rate * 72e-3);
    cudaFree(f);
    cudaFree(g);
    return cudaGetLastError() != cudaSuccess;
}
```

**`step`, first loop.** Fetch nine values and add up the moments in the same pass. If the source lies beyond a wall, `OPP` gives the opposite direction in the own cell: that's the whole treatment of walls.

**`drho`.** Since the array holds fᵢ − wᵢ and the weights add up to 1, the sum is ρ − 1. `eq` is written so that the 1 never appears: wᵢρ(1 + …) − wᵢ = wᵢ(δρ + ρ(…)).

**`0.5f * force`** and `push` are Guo's two corrections. With them the scheme is second order in time also with a force.

**`run`** launches the steps one after the other without synchronising, and measures the time with two events. The block shape 32 × 4 lets each warp work on one row: all the accesses are coalesced.

**`channel`.** The force is chosen so that the maximum is 0.05. The velocity is read from the values *after* the collision, whose momentum already contains the full force; hence the minus sign. The time to reach the steady state is about H²/ν, some 1800 steps for the first τ.

Output on the T4:

```text
  y =  0.5   u = 0.006055   exact 0.006055
  y =  1.5   u = 0.016992   exact 0.016992
  y =  2.5   u = 0.026367   exact 0.026367
  y =  3.5   u = 0.034179   exact 0.034180
  y =  4.5   u = 0.040429   exact 0.040430
  y =  5.5   u = 0.045117   exact 0.045117
  y =  6.5   u = 0.048242   exact 0.048242
  y =  7.5   u = 0.049804   exact 0.049805
tau = 0.9330: largest error 1.0e-05 of the maximum
tau = 2.0000: largest error 4.3e-02 of the maximum
1024 x 1024 cells: 3112 million updates per second, 224 GB/s
```

**Reading the results.** With the magic τ the profile agrees to the rounding error of single precision. With τ = 2 there's an error of several per cent: the wall isn't where one believes it to be. Many published simulations have this mistake, without anybody noticing.

**The rate.** 224 GB/s is 70% of the peak of 320 GB/s, close to what the best streaming kernels of Module 7 reach. So the kernel is nearly as good as the memory allows. Only a smaller number of bytes per cell could make it faster.
:::
