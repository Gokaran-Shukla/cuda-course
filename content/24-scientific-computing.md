---
title: "Scientific Computing: N-Body, Molecular Dynamics and Monte Carlo"
part: Part VI · Applications and Practice
focus: ★★★ Core
time: 12 h
summary: Three workhorses of computational science on the GPU. Gravitational and Coulomb N-body problems: all-pairs forces with shared-memory tiling, softening, symplectic leapfrog integration and energy conservation, and where tree codes and fast multipole methods come in. Molecular dynamics with short-range potentials: Lennard-Jones forces, cutoffs, periodic boundaries and the minimum-image convention, cell lists and neighbour lists. Monte Carlo: independent random streams, error that falls as one over the square root of the samples, variance reduction, and Metropolis sampling of the Ising model with a checkerboard update. Project: a gravitational N-body simulation of 8192 bodies on the T4, with naive and tiled force kernels and a 1000-step leapfrog run checked by energy conservation.
---

Much of what GPUs do in science comes down to a few patterns: particles interacting with all others (N-body), particles interacting with nearby neighbours (molecular dynamics, smoothed-particle hydrodynamics, discrete elements), and many independent random experiments (Monte Carlo). Each maps onto the GPU differently, and each has a classic trap.

## 24.1 All-pairs N-body

The gravitational acceleration of body i is

a_i = Σ_j m_j (r_j − r_i) / (|r_j − r_i|² + ε²)^(3/2),

where the **softening** ε avoids the singularity when two bodies get close (and makes the j = i term vanish harmlessly, since r_j − r_i = 0). All-pairs evaluation costs N² interactions per step, about 20 floating-point operations each by convention, and parallelises perfectly: one thread per body, each looping over all others.

**Tiling.** Every thread reads every body's position. Loading positions into shared memory a tile at a time, as in matrix multiplication, turns N² global reads into N²/TILE, making the kernel compute-bound. With `float4` positions (x, y, z, mass) each load is one 16-byte transaction, and `rsqrtf` (a single hardware instruction) gives 1/r directly. These two changes are 4.4× in the project.

**Integration.** The **leapfrog** (kick–drift–kick) scheme

v ← v + ½Δt·a(x);  x ← x + Δt·v;  v ← v + ½Δt·a(x)

is **symplectic**: it doesn't conserve energy exactly, but the energy error stays bounded instead of drifting, so long runs stay physical. The total energy (kinetic + potential) is therefore the standard correctness check for an N-body code.

**Beyond N².** For large N, tree codes (Barnes–Hut, O(N log N)) approximate distant groups of bodies by their centre of mass, and the fast multipole method (O(N)) uses multipole expansions. Both have GPU implementations, but their irregular trees make them much harder to optimise; for N up to about 10⁵–10⁶, a well-tiled all-pairs kernel is often competitive, being so regular.

:::quiz single
Why does tiling the N-body force loop in shared memory help so much?
- [ ] It reduces the number of interactions
- [x] Each position loaded into shared memory is reused by every thread in the block, cutting global-memory traffic by the tile size, so the kernel becomes compute-bound
- [ ] It avoids softening
- [ ] Shared memory is more precise
> The same reuse argument as tiled matrix multiplication.
:::

:::quiz multi
Which statements about leapfrog (kick–drift–kick) integration are true?
- [x] It's symplectic, so the energy error stays bounded over long runs
- [x] It needs one force evaluation per step
- [ ] It conserves energy exactly
- [ ] It's a fourth-order method
> Second order, time-reversible and symplectic.
:::

:::exercise Gravitational acceleration
Write `accel(const float4 *p, float3 *a, int n, float eps2)` with one thread per body i computing a_i = Σ_j m_j (r_j − r_i) / (|r_j − r_i|² + ε²)^(3/2) over **all** j (the j = i term vanishes), where `p[j]` holds (x, y, z, m).
```cuda starter
__global__ void accel(const float4 *p, float3 *a, int n, float eps2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float ax = 0, ay = 0, az = 0;
    for (int j = 0; j < n; j++) {
        float dx = p[j].x - p[i].x, dy = p[j].y - p[i].y, dz = p[j].z - p[i].z;
        float r2 = dx * dx + dy * dy + dz * dz + eps2;
        float s = p[j].w / (r2 * r2);
        ax += s * dx; ay += s * dy; az += s * dz;
    }
    a[i] = make_float3(ax, ay, az);
}
```
```cuda solution
__global__ void accel(const float4 *p, float3 *a, int n, float eps2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float ax = 0, ay = 0, az = 0;
    for (int j = 0; j < n; j++) {
        float dx = p[j].x - p[i].x, dy = p[j].y - p[i].y, dz = p[j].z - p[i].z;
        float r2 = dx * dx + dy * dy + dz * dz + eps2;
        float inv = rsqrtf(r2);
        float s = p[j].w * inv * inv * inv;
        ax += s * dx; ay += s * dy; az += s * dz;
    }
    a[i] = make_float3(ax, ay, az);
}
```
```cuda tests
#include <cmath>
int main() {
    const int n = 100;
    float4 *p;
    float3 *a;
    cudaMallocManaged(&p, n * sizeof(float4));
    cudaMallocManaged(&a, n * sizeof(float3));
    for (int i = 0; i < n; i++) p[i] = make_float4(std::cos(0.7f * i) * (1 + i % 3), std::sin(1.3f * i), 0.01f * i, 1.0f + i % 5);
    accel<<<1, 128>>>(p, a, n, 0.01f);
    CHECK_CUDA(cudaDeviceSynchronize());
    int bad = 0;
    for (int i = 0; i < n; i++) {
        double rx = 0;
        for (int j = 0; j < n; j++) {
            double dx = p[j].x - p[i].x, dy = p[j].y - p[i].y, dz = p[j].z - p[i].z;
            double r2 = dx * dx + dy * dy + dz * dz + 0.01;
            rx += p[j].w * dx / (r2 * std::sqrt(r2));
        }
        bad += std::fabs(a[i].x - rx) > 1e-3 * (1 + std::fabs(rx));
    }
    CHECK_INT(bad, 0);
    return CM_DONE();
}
```
- **L2–L4** One thread per body, three accumulators.
- **L6–L7** Separation vector and softened squared distance.
- **L8–L9** The force law needs 1/r³ = (r²)^(−3/2): one `rsqrtf` gives 1/r, cubed by two multiplications. The starter divided by r⁴, which is the wrong power law: nearby bodies would pull too hard, and distant ones too weakly.
- **L10** Accumulate m_j · (r_j − r_i) / r³.
:::

## 24.2 Molecular dynamics

Molecular dynamics (MD) integrates Newton's equations for atoms interacting through **short-range** potentials such as Lennard-Jones,

V(r) = 4ε[(σ/r)¹² − (σ/r)⁶],

cut off beyond r_c ≈ 2.5σ, plus long-range electrostatics handled separately (by particle–mesh Ewald, which uses FFTs). The ingredients:

- **Periodic boundaries**: the simulation box (side L) is surrounded by copies of itself, so particles leaving one side re-enter on the other. Distances use the **minimum-image convention**: dx ← dx − L·round(dx/L), the shortest separation among all copies.
- **Cell lists**: divide the box into cells of side ≥ r_c. Each particle interacts only with particles in its own and the 26 neighbouring cells. On the GPU, build the cell list by computing each particle's cell index, then **sorting** particles by cell (Module 14) and finding each cell's start with a scan or a binary search, so particles in the same cell are adjacent in memory.
- **Neighbour (Verlet) lists**: for each particle, store the indices within r_c + skin; rebuild only when some particle has moved more than skin/2. Force kernels then loop over a short list.
- **Newton's third law**: on a CPU you compute each pair once and apply ±F. On a GPU, applying the force to j as well needs atomics; it's usually faster to compute each pair twice (once from each side) and write without conflicts.

Production codes (GROMACS, LAMMPS, HOOMD-blue, OpenMM, AMBER) do all of this with mixed precision and careful data layouts.

:::quiz single
In a periodic box of side 10, particle A is at x = 0.5 and particle B at x = 9.8. What is the minimum-image separation x_A − x_B?
- [ ] −9.3
- [x] 0.7
- [ ] 0.0
- [ ] 10.3
> x_A − x_B = −9.3, and −9.3 − 10·round(−0.93) = −9.3 + 10 = 0.7: through the boundary, A is just 0.7 to the right of B.
:::

:::exercise The minimum-image convention
Write `__host__ __device__ float min_image(float dx, float L)` returning the separation equivalent to `dx` under periodic boundaries of period L with the smallest magnitude, i.e. in [−L/2, L/2]. `dx` may be any value, even several box lengths (as when particles have crossed the boundary many times without being wrapped).
```cuda starter
#include <cmath>

__host__ __device__ float min_image(float dx, float L) {
    if (dx > L) dx -= L;
    if (dx < -L) dx += L;
    return dx;
}
```
```cuda solution
#include <cmath>

__host__ __device__ float min_image(float dx, float L) {
    return dx - L * rintf(dx / L);
}
```
```cuda tests
#include <cmath>
int main() {
    CHECK_DBL(min_image(0.3f, 10.0f), 0.3, 1e-6);
    CHECK_DBL(min_image(9.3f, 10.0f), -0.7, 1e-5);
    CHECK_DBL(min_image(-9.3f, 10.0f), 0.7, 1e-5);
    CHECK_DBL(min_image(6.0f, 10.0f), -4.0, 1e-5);
    CHECK_DBL(min_image(-23.0f, 10.0f), -3.0, 1e-5);
    CHECK_DBL(min_image(41.5f, 10.0f), 1.5, 1e-5);
    return CM_DONE();
}
```
- **L1** `<cmath>` for `rintf` on the host (it's built in on the device).
- **L4** dx/L counts how many box lengths dx spans; `rintf` rounds it to the nearest integer (ties to even), and subtracting that many box lengths leaves a value in [−L/2, L/2]. The starter only corrected separations larger than a whole box length, so 9.3 in a box of 10 stayed 9.3 instead of −0.7 (the two particles are actually close), and 41.5 became 31.5. It's also branch-free, which suits the GPU.
:::

:::exercise Cell index in a periodic box
Write `__host__ __device__ int cell_index(float x, float y, float z, float L, int nc)` returning the index `(cz * nc + cy) * nc + cx` of the cell (out of nc³ cells of side L/nc) containing the point, where coordinates are first **wrapped** into [0, L) periodically (they may be negative or ≥ L).
```cuda starter
__host__ __device__ int cell_index(float x, float y, float z, float L, int nc) {
    int cx = (int)(x / L * nc), cy = (int)(y / L * nc), cz = (int)(z / L * nc);
    return (cz * nc + cy) * nc + cx;
}
```
```cuda solution
#include <cmath>

__host__ __device__ int wrap_cell(float x, float L, int nc) {
    int c = (int)floorf(x / L * nc) % nc;
    return c < 0 ? c + nc : c;
}

__host__ __device__ int cell_index(float x, float y, float z, float L, int nc) {
    return (wrap_cell(z, L, nc) * nc + wrap_cell(y, L, nc)) * nc + wrap_cell(x, L, nc);
}
```
```cuda tests
int main() {
    const float L = 12.0f;
    const int nc = 4;                                     // cells of side 3
    CHECK_INT(cell_index(0.5f, 0.5f, 0.5f, L, nc), 0);
    CHECK_INT(cell_index(4.0f, 7.0f, 11.9f, L, nc), (3 * nc + 2) * nc + 1);
    CHECK_INT(cell_index(-0.5f, 1.0f, 1.0f, L, nc), 3);   // just left of 0 wraps to the last cell
    CHECK_INT(cell_index(12.0f, 1.0f, 1.0f, L, nc), 0);   // exactly L wraps to the first
    CHECK_INT(cell_index(1.0f, 1.0f, 25.0f, L, nc), 0);   // two boxes up: z = 25 -> 1
    CHECK_INT(cell_index(-13.0f, 1.0f, 1.0f, L, nc), 3);  // -13 -> 11
    return CM_DONE();
}
```
- **L1** `floorf`.
- **L3–L6** Scale to cell units and round **down** with `floorf`: a plain `(int)` cast truncates toward zero, putting x = −0.5 in cell 0 instead of the last cell. Then wrap with `%`, which in C++ can return a negative remainder for negative operands, so add nc in that case.
- **L8–L10** Combine the three wrapped coordinates, x fastest. The starter neither floored nor wrapped, so points outside [0, L) got out-of-range or wrong cells, and a particle exactly at L landed in a nonexistent cell nc.
:::

## 24.3 Monte Carlo

Monte Carlo methods estimate quantities by averaging over random samples: integrals in many dimensions, option prices, radiation transport, statistical physics. They're naturally parallel (each thread runs independent samples) but need care:

- **Independent random streams** per thread (Module 21: cuRAND subsequences or counter-based generators). Correlated streams give confidently wrong answers.
- **Error ∝ σ/√N**: to halve the error you need four times the samples. Always report the estimated standard error alongside the mean; compute both with a single reduction of Σx and Σx² (in double, or with Welford's update).
- **Variance reduction** (importance sampling, stratification, control variates, antithetic variates) often helps more than extra GPU speed.
- **Markov chain Monte Carlo** (Metropolis) is sequential along each chain. Parallelise across many chains, or across sites that don't interact: in the 2-D **Ising model**, colour the lattice like a checkerboard; all black sites can be updated simultaneously (their neighbours are all white), then all white sites. This is the same red–black idea as Gauss–Seidel in Module 16.

:::quiz single
A Monte Carlo estimate with 10⁶ samples has a standard error of 0.004. About how many samples are needed for 0.001?
- [ ] 4 × 10⁶
- [x] 1.6 × 10⁷
- [ ] 10⁹
- [ ] 2 × 10⁶
> Error ∝ 1/√N: a 4× reduction needs 16× the samples.
:::

:::quiz multi
Why does the checkerboard decomposition make Metropolis updates of the Ising model parallel?
- [x] Each site's energy change depends only on its nearest neighbours
- [x] All neighbours of a black site are white, so all black sites can be updated at once without conflicts
- [ ] It removes the need for random numbers
- [ ] It changes the model's physics
> The update rule stays exact; only the order changes.
:::

## Module project: a gravitational N-body simulation

**Goal.** Simulate 8192 equal-mass bodies (total mass 1) placed uniformly at random in a unit sphere and set slowly rotating, with softening ε² = 10⁻⁴ and time step 10⁻³:

1. time a naive all-pairs force kernel (positions read from global memory) and a tiled one (positions staged in shared memory, `rsqrtf`), and check they agree;
2. run 1000 kick–drift–kick leapfrog steps with the tiled kernel;
3. check the physics: total energy (computed in double precision on the GPU) before and after.

It's a GPU program: open it in the playground and press Run.

:::answer Full solution with line-by-line explanation
```cuda gpu
#include <cstdio>
#include <cmath>
#include <vector>
#include <algorithm>

constexpr int N = 8192, TILE = 256;
constexpr float EPS2 = 1e-4f, DT = 1e-3f;

__global__ void accel_naive(const float4 *p, float3 *a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float3 acc = {0, 0, 0};
    float4 pi = p[i];
    for (int j = 0; j < N; j++) {
        float dx = p[j].x - pi.x, dy = p[j].y - pi.y, dz = p[j].z - pi.z;
        float r2 = dx * dx + dy * dy + dz * dz + EPS2;
        float inv = 1.0f / sqrtf(r2 * r2 * r2);
        acc.x += p[j].w * dx * inv; acc.y += p[j].w * dy * inv; acc.z += p[j].w * dz * inv;
    }
    a[i] = acc;
}

__global__ void accel_tiled(const float4 *p, float3 *a) {
    __shared__ float4 sh[TILE];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float3 acc = {0, 0, 0};
    float4 pi = p[i];
    for (int t = 0; t < N; t += TILE) {
        sh[threadIdx.x] = p[t + threadIdx.x];
        __syncthreads();
#pragma unroll 8
        for (int j = 0; j < TILE; j++) {
            float dx = sh[j].x - pi.x, dy = sh[j].y - pi.y, dz = sh[j].z - pi.z;
            float r2 = dx * dx + dy * dy + dz * dz + EPS2;
            float inv = rsqrtf(r2);
            float s = sh[j].w * inv * inv * inv;
            acc.x += s * dx; acc.y += s * dy; acc.z += s * dz;
        }
        __syncthreads();
    }
    a[i] = acc;
}

__global__ void kick_drift(float4 *p, float3 *v, const float3 *a, float h, float d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    v[i].x += h * a[i].x; v[i].y += h * a[i].y; v[i].z += h * a[i].z;
    p[i].x += d * v[i].x; p[i].y += d * v[i].y; p[i].z += d * v[i].z;
}

__global__ void energy(const float4 *p, const float3 *v, double *e) {
    __shared__ double red[TILE];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double pot = 0;
    for (int j = 0; j < N; j++) {
        if (j == i) continue;
        double dx = p[j].x - p[i].x, dy = p[j].y - p[i].y, dz = p[j].z - p[i].z;
        pot -= 0.5 * p[i].w * p[j].w / sqrt(dx * dx + dy * dy + dz * dz + EPS2);
    }
    red[threadIdx.x] = pot + 0.5 * p[i].w * (v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z);
    __syncthreads();
    for (int k = TILE / 2; k > 0; k /= 2) {
        if (threadIdx.x < k) red[threadIdx.x] += red[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(e, red[0]);
}

int main() {
    std::vector<float4> hp(N);
    std::vector<float3> hv(N, float3{0, 0, 0});
    unsigned s = 12345;
    auto rnd = [&] { s = s * 1664525u + 1013904223u; return (s >> 8) / 16777216.0f; };
    for (int i = 0; i < N; i++) {
        float x, y, z;
        do { x = 2 * rnd() - 1; y = 2 * rnd() - 1; z = 2 * rnd() - 1; } while (x * x + y * y + z * z > 1);
        hp[i] = float4{x, y, z, 1.0f / N};
        hv[i] = float3{-0.3f * y, 0.3f * x, 0};
    }
    float4 *p;
    float3 *v, *a;
    double *e;
    cudaMalloc(&p, N * sizeof(float4)); cudaMalloc(&v, N * sizeof(float3)); cudaMalloc(&a, N * sizeof(float3));
    cudaMallocManaged(&e, sizeof(double));
    cudaMemcpy(p, hp.data(), N * sizeof(float4), cudaMemcpyHostToDevice);
    cudaMemcpy(v, hv.data(), N * sizeof(float3), cudaMemcpyHostToDevice);

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    std::vector<float3> r1(N), r2(N);
    auto bench = [&](const char *name, auto launch, std::vector<float3> &out) {
        launch();
        float best = 1e30f;
        for (int r = 0; r < 3; r++) {
            float ms;
            cudaEventRecord(e0); launch(); cudaEventRecord(e1); cudaEventSynchronize(e1);
            cudaEventElapsedTime(&ms, e0, e1);
            best = std::min(best, ms);
        }
        cudaMemcpy(out.data(), a, N * sizeof(float3), cudaMemcpyDeviceToHost);
        double inter = (double)N * N;
        printf("%-22s %7.3f ms  %6.2f G interactions/s  %6.0f GFLOP/s (20 flops each)\n", name, best,
               inter / (best * 1e-3) / 1e9, 20 * inter / (best * 1e-3) / 1e9);
    };
    bench("naive (global memory)", [&] { accel_naive<<<N / TILE, TILE>>>(p, a); }, r1);
    bench("tiled (shared memory)", [&] { accel_tiled<<<N / TILE, TILE>>>(p, a); }, r2);
    double diff = 0, mag = 0;
    for (int i = 0; i < N; i++) {
        diff = std::max(diff, (double)std::fabs(r1[i].x - r2[i].x));
        mag = std::max(mag, (double)std::fabs(r1[i].x));
    }
    printf("kernels agree: max |dax| %.1e (|ax| up to %.2f)\n", diff, mag);

    auto total_energy = [&] {
        *e = 0;
        energy<<<N / TILE, TILE>>>(p, v, e);
        cudaDeviceSynchronize();
        return *e;
    };
    double E0 = total_energy();
    accel_tiled<<<N / TILE, TILE>>>(p, a);
    cudaEventRecord(e0);
    const int steps = 1000;
    for (int k = 0; k < steps; k++) {
        kick_drift<<<N / TILE, TILE>>>(p, v, a, 0.5f * DT, DT);
        accel_tiled<<<N / TILE, TILE>>>(p, a);
        kick_drift<<<N / TILE, TILE>>>(p, v, a, 0.5f * DT, 0.0f);
    }
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms;
    cudaEventElapsedTime(&ms, e0, e1);
    double E1 = total_energy();
    printf("%d leapfrog steps in %.1f ms; energy %.6f -> %.6f (relative drift %.1e)\n", steps, ms, E0, E1,
           std::fabs((E1 - E0) / E0));
    cudaError_t err = cudaGetLastError();
    printf("%s\n", err == cudaSuccess ? "ok" : cudaGetErrorString(err));
}
```
- **L1–L7** Headers, sizes (8192 bodies, 256-body tiles), softening and time step.
- **L9–L20** The naive kernel: each thread loops over all bodies reading `p[j]` from global memory (cached, since every thread of a warp reads the same `p[j]`), computing r⁻³ with a division and a square root.
- **L22–L41** The tiled kernel: each block cooperatively loads 256 positions into shared memory, then every thread loops over the tile; `rsqrtf` gives 1/r in one instruction and two multiplications make 1/r³. The loop is unrolled by 8.
- **L43–L47** One kernel for both halves of a leapfrog step: kick the velocity by h·a, then drift the position by d·v (d = 0 for the second half-kick).
- **L49–L65** Total energy in double precision: each thread sums its body's potential energy with every other body (half of each pair, so pairs aren't counted twice) plus its kinetic energy; a block reduction and one atomic per block add them up.
- **L67–L77** Initial conditions: rejection sampling for uniform points in the unit sphere, masses 1/N, and a slow rotation about the z axis.
- **L78–L84** Device arrays.
- **L86–L102** The benchmark: warm-up, best of three, reported as interactions per second and as GFLOP/s using the conventional 20 floating-point operations per interaction.
- **L103–L110** Time both force kernels and compare their results.
- **L112–L118** The energy before the run, and the initial accelerations.
- **L119–L130** 1000 leapfrog steps: half-kick and drift, new forces, half-kick.
- **L131–L135** Energy after the run, relative drift and an error check.

Output (Tesla T4):

```text
naive (global memory)    2.395 ms   28.02 G interactions/s     560 GFLOP/s (20 flops each)
tiled (shared memory)    0.543 ms  123.62 G interactions/s    2472 GFLOP/s (20 flops each)
kernels agree: max |dax| 2.4e-07 (|ax| up to 1.39)
1000 leapfrog steps in 433.0 ms; energy -0.578873 -> -0.578869 (relative drift 5.6e-06)
```

- **Speed.** Shared-memory tiling with `rsqrtf` is 4.4× faster: 124 billion pairwise interactions per second, 2.5 TFLOP/s by the usual 20-flop count. (The real instruction count is lower, since `rsqrtf` is a single instruction; the convention allows comparison between codes.) A whole step, 67 M interactions, takes about 0.43 ms.
- **Agreement.** The two kernels differ by 2.4 × 10⁻⁷ in accelerations of order 1, the expected difference between `1/sqrtf(r2³)` and `rsqrtf(r2)³` in single precision.
- **Physics.** After 1000 steps (one time unit, of the order of a dynamical time for this system), total energy has changed by 6 parts per million. A bug in the integrator (say, a full kick instead of a half-kick) or in the force law would show up as an energy drift orders of magnitude larger, so this one number validates the whole pipeline.

**Extensions.** (1) Make each thread compute 2 or 4 bodies to reuse each shared-memory load more. (2) Halve Δt and check the energy error falls about 4× (the scheme is second order). (3) Replace the 1000 × 3 launches with a CUDA graph (Module 19). (4) Add a cell list and a Lennard-Jones force for a liquid simulation, and compare the cost with the all-pairs kernel as N grows.
:::
