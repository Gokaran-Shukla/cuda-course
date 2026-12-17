---
title: Sparse Matrices and Graph Algorithms
part: Part III · Parallel Algorithms and Patterns ★
focus: ★★★ Core
time: 14 h
summary: Irregular data, where the work per row or per vertex varies and memory access is indirect. Sparse storage formats (COO, CSR, ELL) and their trade-offs; sparse matrix–vector multiplication with a thread per row and with a warp per row, and the load-imbalance problem of power-law matrices; building CSR from coordinates with a histogram and a scan; the conjugate gradient method assembled from SpMV, dot products and vector updates; graphs stored as CSR adjacency lists; level-synchronous breadth-first search with frontiers and atomics; PageRank as repeated SpMV; and the cuSPARSE and Gunrock-style libraries. Project: a conjugate gradient solver for the 2-D Poisson equation on a CSR matrix, converging in a fraction of the iterations Jacobi needed in Module 16.
---

Dense matrices store every entry. Most matrices in science and engineering are **sparse**: a finite-difference Laplacian on a million-point grid has 5 million non-zeros out of 10¹² entries. Graphs (social networks, road maps, the web, molecules) are sparse matrices too. Storing and processing only the non-zeros is essential, but it makes access indirect (`x[col[k]]`) and work uneven, the two things GPUs dislike most. This module shows how to get good performance anyway.

## 17.1 Storage formats

For a matrix with `nnz` non-zeros:

| Format | Arrays | Good for |
|---|---|---|
| **COO** (coordinate) | `row[nnz]`, `col[nnz]`, `val[nnz]` | building and modifying; simple parallel SpMV with atomics |
| **CSR** (compressed sparse row) | `row_ptr[n+1]`, `col[nnz]`, `val[nnz]` | the general-purpose standard: row i occupies `[row_ptr[i], row_ptr[i+1])` |
| **ELL** (ELLPACK) | `col[n][K]`, `val[n][K]`, padded to the longest row K, stored column-major | regular matrices with similar row lengths: perfectly coalesced |
| **Hybrid / sliced ELL / SELL-C-σ** | ELL for most rows, COO or slices for the long ones | matrices with a few very long rows |

A small example:

```text
    | 10  0  0  2 |          row_ptr = [0, 2, 3, 6, 7]
A = |  0  3  0  0 |          col     = [0, 3, 1, 0, 2, 3, 3]
    |  1  0  4  5 |          val     = [10, 2, 3, 1, 4, 5, 6]
    |  0  0  0  6 |
```

:::quiz single
In CSR, how many non-zeros does row i have?
- [ ] `row_ptr[i]`
- [x] `row_ptr[i+1] − row_ptr[i]`
- [ ] `col[i]`
- [ ] Always the same number
> The row pointers are an exclusive scan of the row lengths.
:::

:::quiz multi
Which statements about ELL are true?
- [x] Every row is padded to the length of the longest row
- [x] Stored column-major, consecutive threads (rows) read consecutive memory
- [x] It wastes memory when row lengths vary a lot
- [ ] It's the best format for power-law graphs
> One row with 10 000 neighbours would pad every row to 10 000.
:::

## 17.2 Sparse matrix–vector multiplication

`y = A·x` is the core of iterative solvers and graph algorithms. Two CSR kernels:

- **Scalar (thread per row)**: thread i loops over its row. Simple, but consecutive threads read `col`/`val` at addresses far apart (each row starts somewhere else), and a warp waits for its longest row.
- **Vector (warp per row)**: the 32 lanes of a warp share a row, stride through it (coalesced), and reduce with shuffles. Better when rows have dozens of non-zeros or more; wasteful for rows of 3–5 entries, where most lanes idle. Libraries pick between them (or use a sub-warp of 2, 4, 8, 16 lanes) based on the average row length.

SpMV is memory-bound: for every non-zero it reads a value (4 bytes), a column index (4 bytes) and an entry of x (gathered, often cached), for 2 flops. Expect a fraction of the bandwidth limit, depending on how well x's accesses hit the cache.

**Load imbalance**: in power-law graphs, a few rows have millions of entries. Thread- or warp-per-row kernels then leave one thread or warp working while the rest of the GPU idles. **Merge-based SpMV** (Merrill and Garland) splits the combined work of rows and non-zeros evenly among threads with merge path (§14.3), balancing any matrix.

:::quiz single
Why is the scalar CSR kernel slow on matrices with long rows?
- [ ] It uses too many registers
- [x] Consecutive threads read `val` and `col` far apart (uncoalesced), and each thread does a long serial loop
- [ ] CSR doesn't support long rows
- [ ] It needs atomics
> The vector kernel fixes both by spreading each row across a warp.
:::

:::quiz multi
How can SpMV cope with very uneven row lengths?
- [x] Merge-path load balancing over rows and non-zeros
- [x] Processing very long rows with whole blocks and short rows with sub-warps
- [x] Hybrid formats (ELL for most rows plus COO for the rest)
- [ ] Sorting the vector x
> Balancing the work per thread is the key.
:::

:::exercise CSR SpMV, one thread per row
Write `spmv_csr(int n, const int *row_ptr, const int *col, const float *val, const float *x, float *y)` computing `y = A·x` with one thread per row.
```cuda starter
__global__ void spmv_csr(int n, const int *row_ptr, const int *col, const float *val, const float *x, float *y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.0f;
    for (int k = row_ptr[i]; k <= row_ptr[i + 1]; k++) s += val[k] * x[k];
    y[i] = s;
}
```
```cuda solution
__global__ void spmv_csr(int n, const int *row_ptr, const int *col, const float *val, const float *x, float *y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.0f;
    for (int k = row_ptr[i]; k < row_ptr[i + 1]; k++) s += val[k] * x[col[k]];
    y[i] = s;
}
```
```cuda tests
int main() {
    int hrp[5] = {0, 2, 3, 6, 7}, hc[7] = {0, 3, 1, 0, 2, 3, 3};
    float hv[7] = {10, 2, 3, 1, 4, 5, 6}, hx[4] = {1, 2, 3, 4};
    int *rp, *c; float *v, *x, *y;
    cudaMallocManaged(&rp, sizeof hrp); cudaMallocManaged(&c, sizeof hc);
    cudaMallocManaged(&v, sizeof hv); cudaMallocManaged(&x, sizeof hx); cudaMallocManaged(&y, 4 * sizeof(float));
    for (int i = 0; i < 5; i++) rp[i] = hrp[i];
    for (int i = 0; i < 7; i++) { c[i] = hc[i]; v[i] = hv[i]; }
    for (int i = 0; i < 4; i++) x[i] = hx[i];
    spmv_csr<<<1, 32>>>(4, rp, c, v, x, y);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_DBL(y[0], 18, 0);      // 10*1 + 2*4
    CHECK_DBL(y[1], 6, 0);
    CHECK_DBL(y[2], 33, 0);      // 1*1 + 4*3 + 5*4
    CHECK_DBL(y[3], 24, 0);
    return CM_DONE();
}
```
- **L5** Row i's entries are `[row_ptr[i], row_ptr[i+1])`, a half-open range, and each value multiplies the entry of x in its **column**. The starter had both classic CSR bugs: `<=` reads the first entry of the next row, and `x[k]` indexes x by position in the non-zero list instead of by column.
:::

:::exercise CSR SpMV, one warp per row
Write `spmv_warp(...)` with the same arguments, using one **warp** per row: lanes stride through the row's entries by 32, reduce with `__shfl_down_sync`, and lane 0 writes `y[row]`. Launch with 128 threads per block.
```cuda starter
__global__ void spmv_warp(int n, const int *row_ptr, const int *col, const float *val, const float *x, float *y) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (row >= n) return;
    float s = 0.0f;
    for (int k = row_ptr[row] + lane; k < row_ptr[row + 1]; k++) s += val[k] * x[col[k]];
    for (int o = 16; o > 0; o /= 2) s += __shfl_down_sync(0xffffffff, s, o);
    if (lane == 0) y[row] = s;
}
```
```cuda solution
__global__ void spmv_warp(int n, const int *row_ptr, const int *col, const float *val, const float *x, float *y) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (row >= n) return;
    float s = 0.0f;
    for (int k = row_ptr[row] + lane; k < row_ptr[row + 1]; k += 32) s += val[k] * x[col[k]];
    for (int o = 16; o > 0; o /= 2) s += __shfl_down_sync(0xffffffff, s, o);
    if (lane == 0) y[row] = s;
}
```
```cuda tests
#include <vector>
#include <cmath>
int main() {
    const int n = 300;
    std::vector<int> hrp(n + 1, 0), hc;
    std::vector<float> hv;
    for (int i = 0; i < n; i++) {
        int len = (i * 37) % 90;                          // rows of 0 to 89 entries
        for (int k = 0; k < len; k++) { hc.push_back((i + 7 * k) % n); hv.push_back(0.5f + (k % 3)); }
        hrp[i + 1] = hrp[i] + len;
    }
    int nnz = hrp[n];
    int *rp, *c; float *v, *x, *y;
    cudaMallocManaged(&rp, (n + 1) * sizeof(int)); cudaMallocManaged(&c, nnz * sizeof(int));
    cudaMallocManaged(&v, nnz * sizeof(float)); cudaMallocManaged(&x, n * sizeof(float)); cudaMallocManaged(&y, n * sizeof(float));
    for (int i = 0; i <= n; i++) rp[i] = hrp[i];
    for (int k = 0; k < nnz; k++) { c[k] = hc[k]; v[k] = hv[k]; }
    for (int j = 0; j < n; j++) x[j] = (j % 5) - 2;
    spmv_warp<<<(n * 32 + 127) / 128, 128>>>(n, rp, c, v, x, y);
    CHECK_CUDA(cudaDeviceSynchronize());
    int bad = 0;
    for (int i = 0; i < n; i++) {
        double s = 0;
        for (int k = hrp[i]; k < hrp[i + 1]; k++) s += hv[k] * x[hc[k]];
        bad += std::fabs(y[i] - s) > 1e-3;
    }
    CHECK_INT(bad, 0);
    return CM_DONE();
}
```
- **L2–L3** Global warp index = row; lane within the warp. Whole warps exit together, keeping the full-mask shuffle valid.
- **L5** Lane l handles entries l, l + 32, l + 64, … of the row, so at each step the warp reads 32 consecutive entries of `val` and `col`: coalesced. The starter advanced by 1, so every lane summed (almost) the whole row and the shuffle added the row up to 32 times.
- **L6–L7** Reduce the partial sums and write from lane 0.
:::

:::exercise COO to CSR
Write the two kernels of a COO → CSR conversion for entries **already sorted by row**: `count_rows(const int *row, int nnz, int *counts)` counts the entries of each row with `atomicAdd` (counts start at 0), and after an exclusive scan of the counts into `row_ptr` (done by the host in the test), nothing more is needed for sorted input. Then write `rows_from_csr(const int *row_ptr, int n, int *row)`, the inverse, which fills the row index of every entry with one thread per **row**.
```cuda starter
__global__ void count_rows(const int *row, int nnz, int *counts) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < nnz) counts[row[k]]++;
}

__global__ void rows_from_csr(const int *row_ptr, int n, int *row) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) row[row_ptr[i]] = i;
}
```
```cuda solution
__global__ void count_rows(const int *row, int nnz, int *counts) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < nnz) atomicAdd(&counts[row[k]], 1);
}

__global__ void rows_from_csr(const int *row_ptr, int n, int *row) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int k = row_ptr[i]; k < row_ptr[i + 1]; k++) row[k] = i;
}
```
```cuda tests
#include <vector>
int main() {
    const int n = 50;
    std::vector<int> hrow;
    for (int i = 0; i < n; i++) for (int k = 0; k < (i * 7) % 6; k++) hrow.push_back(i);
    int nnz = hrow.size();
    int *row, *counts, *rp, *back;
    cudaMallocManaged(&row, nnz * sizeof(int)); cudaMallocManaged(&counts, n * sizeof(int));
    cudaMallocManaged(&rp, (n + 1) * sizeof(int)); cudaMallocManaged(&back, nnz * sizeof(int));
    for (int k = 0; k < nnz; k++) { row[k] = hrow[k]; back[k] = -1; }
    for (int i = 0; i < n; i++) counts[i] = 0;
    count_rows<<<(nnz + 127) / 128, 128>>>(row, nnz, counts);
    CHECK_CUDA(cudaDeviceSynchronize());
    rp[0] = 0;
    for (int i = 0; i < n; i++) rp[i + 1] = rp[i] + counts[i];
    CHECK_INT(rp[n], nnz);
    CHECK_INT(counts[5], (5 * 7) % 6);
    rows_from_csr<<<(n + 127) / 128, 128>>>(rp, n, back);
    CHECK_CUDA(cudaDeviceSynchronize());
    int bad = 0;
    for (int k = 0; k < nnz; k++) bad += back[k] != hrow[k];
    CHECK_INT(bad, 0);
    return CM_DONE();
}
```
- **L3** Many entries share a row, so the increment must be atomic. The plain `++` in the starter is a race and loses counts on a GPU. (A scan of these counts gives `row_ptr`; for row-sorted input, `col` and `val` are already in CSR order.)
- **L8–L9** Each thread writes its row number into all of its row's slots. The starter wrote only the first slot, and for empty rows it wrote into the next row's slot.
:::

## 17.3 Conjugate gradient

The **conjugate gradient** (CG) method solves A·x = b for symmetric positive-definite A, such as the discretised Laplacian (with the sign flipped). Each iteration needs:

- one SpMV: `q = A·p`;
- two dot products (reductions): `p·q` and `r·r`;
- three vector updates (AXPYs): x, r, p.

```text
r = b − A·x;  p = r;  ρ = r·r
repeat:
    q = A·p
    α = ρ / (p·q)
    x = x + α·p
    r = r − α·q
    ρ_new = r·r;  if sqrt(ρ_new) < tol·|b|: stop
    p = r + (ρ_new / ρ)·p;  ρ = ρ_new
```

For an N × N grid, CG needs O(N) iterations, versus O(N²) for Jacobi and O(N) for optimal SOR, and needs no tuning parameter. With a **preconditioner** M ≈ A⁻¹ (Jacobi diagonal, incomplete Cholesky, multigrid), it converges faster still. On a GPU, every step is a bandwidth-bound kernel; fusing the dot products into the vector updates and keeping scalars on the device (avoiding a host round trip per iteration) are the standard optimisations.

:::quiz single
Which operation dominates the cost of a CG iteration for a sparse matrix?
- [ ] The scalar divisions
- [x] The SpMV and the vector operations, all memory-bound
- [ ] Inverting A
- [ ] Sorting
> Each touches every non-zero or every vector element once.
:::

:::quiz multi
What does CG require of the matrix?
- [x] Symmetry
- [x] Positive definiteness
- [ ] Diagonal dominance
- [ ] Dense storage
> Other Krylov methods (BiCGStab, GMRES) handle non-symmetric matrices.
:::

## 17.4 Graphs

A graph with V vertices and E edges is usually stored as a **CSR adjacency list**: `row_ptr[V+1]` and `col[E]` (the neighbours of each vertex), plus optional edge weights.

**Breadth-first search** (BFS) computes the distance (in hops) from a source to every vertex. The GPU version is **level-synchronous**:

1. `dist[source] = 0`; the **frontier** is {source}.
2. For each frontier vertex (one thread or warp each), visit every neighbour; if it's unvisited (`atomicCAS(&dist[v], INF, level + 1) == INF`), claim it and add it to the next frontier (an atomic counter or a scan gives its slot).
3. Repeat with the next frontier until it's empty.

Variants: **bottom-up** BFS (each unvisited vertex checks whether any neighbour is in the frontier) is faster when the frontier is huge; direction-optimising BFS switches between the two.

**PageRank** ranks vertices by repeatedly computing `rank_new = (1−d)/V + d·Aᵀ_normalised·rank`: a sparse matrix–vector product per iteration until the ranks stop changing.

Libraries: **cuSPARSE** (SpMV, SpMM, sparse triangular solves, format conversions), **cuGraph** (BFS, PageRank, connected components, Louvain, in RAPIDS), and research frameworks like Gunrock.

:::quiz single
In GPU BFS, why use `atomicCAS(&dist[v], INF, level + 1)`?
- [ ] To compute the shortest distance faster
- [x] Several frontier vertices may discover v at once; the CAS lets exactly one of them claim it and add it to the next frontier
- [ ] To sort the frontier
- [ ] To avoid reading `dist`
> Without it, v could be added to the frontier several times.
:::

:::quiz multi
When does bottom-up BFS beat top-down?
- [x] When the frontier contains a large fraction of the vertices
- [x] When most unvisited vertices have a neighbour in the frontier
- [ ] At the first level, when the frontier is a single vertex
- [ ] Never on GPUs
> In the middle levels of small-world graphs, top-down wastes work checking already-visited vertices.
:::

:::exercise One level of BFS
Write `bfs_level(const int *row_ptr, const int *col, int *dist, const int *frontier, int fsize, int *next, int *nsize, int level)`: one thread per frontier vertex; for each neighbour v with `dist[v] == INF` (INF = 0x7fffffff), claim it with `atomicCAS`, setting `dist[v] = level + 1`, and append it to `next` using an atomic counter `*nsize`. Each vertex must be appended **at most once**, and a vertex's distance must never change once set.
```cuda starter
constexpr int INF = 0x7fffffff;

__global__ void bfs_level(const int *row_ptr, const int *col, int *dist, const int *frontier, int fsize,
                          int *next, int *nsize, int level) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= fsize) return;
    int u = frontier[t];
    for (int k = row_ptr[u]; k < row_ptr[u + 1]; k++) {
        int v = col[k];
        if (atomicExch(&dist[v], level + 1) == INF) next[atomicAdd(nsize, 1)] = v;
    }
}
```
```cuda solution
constexpr int INF = 0x7fffffff;

__global__ void bfs_level(const int *row_ptr, const int *col, int *dist, const int *frontier, int fsize,
                          int *next, int *nsize, int level) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= fsize) return;
    int u = frontier[t];
    for (int k = row_ptr[u]; k < row_ptr[u + 1]; k++) {
        int v = col[k];
        if (atomicCAS(&dist[v], INF, level + 1) == INF) next[atomicAdd(nsize, 1)] = v;
    }
}
```
```cuda tests
#include <vector>
#include <queue>
#include <utility>
int main() {
    const int V = 400;
    std::vector<std::vector<int>> adj(V);
    for (int u = 0; u < V; u++) {
        for (int d : {1, 7, 31}) { adj[u].push_back((u + d) % V); adj[(u + d) % V].push_back(u); }
        adj[u].push_back((u * 13) % V);                    // some duplicate and self edges
    }
    std::vector<int> hrp(V + 1, 0), hc;
    for (int u = 0; u < V; u++) { for (int v : adj[u]) hc.push_back(v); hrp[u + 1] = hc.size(); }
    int *rp, *c, *dist, *f1, *f2, *ns;
    cudaMallocManaged(&rp, (V + 1) * sizeof(int)); cudaMallocManaged(&c, hc.size() * sizeof(int));
    cudaMallocManaged(&dist, V * sizeof(int)); cudaMallocManaged(&f1, V * sizeof(int));
    cudaMallocManaged(&f2, V * sizeof(int)); cudaMallocManaged(&ns, sizeof(int));
    for (int i = 0; i <= V; i++) rp[i] = hrp[i];
    for (size_t k = 0; k < hc.size(); k++) c[k] = hc[k];
    for (int i = 0; i < V; i++) dist[i] = INF;
    dist[0] = 0; f1[0] = 0;
    int fsize = 1, level = 0, appended = 1;
    while (fsize > 0) {
        *ns = 0;
        bfs_level<<<(fsize + 127) / 128, 128>>>(rp, c, dist, f1, fsize, f2, ns, level);
        CHECK_CUDA(cudaDeviceSynchronize());
        fsize = *ns; appended += fsize; level++;
        std::swap(f1, f2);
    }
    std::vector<int> ref(V, INF);
    std::queue<int> q; ref[0] = 0; q.push(0);
    while (!q.empty()) { int u = q.front(); q.pop(); for (int v : adj[u]) if (ref[v] == INF) { ref[v] = ref[u] + 1; q.push(v); } }
    int bad = 0;
    for (int i = 0; i < V; i++) bad += dist[i] != ref[i];
    CHECK_INT(bad, 0);
    CHECK_INT(appended, V);                                 // every vertex entered a frontier exactly once
    return CM_DONE();
}
```
- **L3** INF marks unvisited vertices.
- **L7–L8** One thread per frontier vertex.
- **L9–L12** For each neighbour, a single `atomicCAS` both tests and claims it: it writes `level + 1` **only if** the distance is still INF, and only the thread that saw INF appends v. Others see a distance already set, change nothing and skip it, so each vertex enters a frontier exactly once (the test counts every append). The starter used `atomicExch`, which also returns the old value, so it appends correctly, but it writes unconditionally: every already-visited neighbour, including the source and the parent one level up, gets its distance overwritten with a larger one. A plain read-then-write (`if (dist[v] == INF) { dist[v] = level + 1; ... }`) is wrong in a different way: two frontier vertices with a common neighbour can both pass the test and append it twice.
:::

## Module project: conjugate gradient on a CSR matrix

**Goal.** Solve the 2-D Poisson problem −∇²u = f on a 64 × 64 interior grid with zero boundary values, using CG with a CSR matrix, and compare it with the Jacobi iteration of Module 16 on the same system. It has four parts:

- assemble the 5-point matrix A (4 on the diagonal, −1 for each neighbour) in CSR on the host;
- implement the kernels: warp-per-row SpMV, a dot product (block reduction plus one atomic per block), and AXPY-style updates;
- run CG to a relative residual ‖b − A·x‖ / ‖b‖ below 10⁻⁶, then Jacobi with the same stopping rule (checked every 50 sweeps), timing both;
- choose f so the exact solution is known, u = x(1−x)·y(1−y), and report the error against it. The 5-point stencil is exact for this polynomial, so any error you see comes from the solver, not the discretisation.

Use **double precision** for the vectors. The condition number of this matrix is about 1700, so in single precision the true residual stalls near 10⁻⁴: when this program was first run with `float` vectors on the T4, CG stopped at a true residual of 7 × 10⁻⁵ and Jacobi ran into its 100 000-sweep cap without ever reaching 10⁻⁶. (That first version also used u = sin(πx)·sin(πy), which happens to be an eigenvector of the discrete Laplacian, so CG should converge in **one** step; a test problem that's too special hides the method's real behaviour.)

:::answer Full solution with line-by-line explanation
```cuda gpu
#include <cstdio>
#include <cmath>
#include <vector>
#include <chrono>

__global__ void spmv(int n, const int *rp, const int *col, const double *val, const double *x, double *y) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (row >= n) return;
    double s = 0.0;
    for (int k = rp[row] + lane; k < rp[row + 1]; k += 32) s += val[k] * x[col[k]];
    for (int o = 16; o > 0; o /= 2) s += __shfl_down_sync(0xffffffff, s, o);
    if (lane == 0) y[row] = s;
}

__global__ void dot(int n, const double *a, const double *b, double *out) {
    __shared__ double w[8];
    double s = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) s += a[i] * b[i];
    for (int o = 16; o > 0; o /= 2) s += __shfl_down_sync(0xffffffff, s, o);
    if (threadIdx.x % 32 == 0) w[threadIdx.x / 32] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0;
        for (int k = 0; k < blockDim.x / 32; k++) t += w[k];
        atomicAdd(out, t);
    }
}

__global__ void axpy(int n, double a, const double *x, double *y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += a * x[i];
}

__global__ void xpay(int n, const double *x, double a, double *y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] + a * y[i];
}

__global__ void jacobi_step(int n, const int *rp, const int *col, const double *val, const double *b,
                            const double *x, double *xn) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double diag = 0, off = 0;
    for (int k = rp[i]; k < rp[i + 1]; k++) {
        if (col[k] == i) diag = val[k];
        else off += val[k] * x[col[k]];
    }
    xn[i] = (b[i] - off) / diag;
}

struct Csr { int n; int *rp, *col; double *val; };

double dotp(int n, const double *a, const double *b, double *acc) {
    *acc = 0;
    dot<<<64, 256>>>(n, a, b, acc);
    cudaDeviceSynchronize();
    return *acc;
}

double residual(const Csr &A, const double *x, const double *b, double *tmp, double *acc, double bnorm) {
    spmv<<<(A.n * 32 + 255) / 256, 256>>>(A.n, A.rp, A.col, A.val, x, tmp);
    xpay<<<(A.n + 255) / 256, 256>>>(A.n, b, -1.0, tmp);
    return std::sqrt(dotp(A.n, tmp, tmp, acc)) / bnorm;
}

int main() {
    const int N = 64, n = N * N;
    const double h = 1.0 / (N + 1);
    std::vector<int> hrp(n + 1, 0), hc;
    std::vector<double> hv, hb(n), exact(n);
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            int r = i * N + j;
            int nb[4][2] = {{i - 1, j}, {i, j - 1}, {i, j + 1}, {i + 1, j}};
            for (int t = 0; t < 2; t++) if (nb[t][0] >= 0 && nb[t][1] >= 0) { hc.push_back(nb[t][0] * N + nb[t][1]); hv.push_back(-1); }
            hc.push_back(r); hv.push_back(4);
            for (int t = 2; t < 4; t++) if (nb[t][0] < N && nb[t][1] < N) { hc.push_back(nb[t][0] * N + nb[t][1]); hv.push_back(-1); }
            hrp[r + 1] = hc.size();
            double x = (j + 1) * h, y = (i + 1) * h;
            exact[r] = x * (1 - x) * y * (1 - y);
            hb[r] = 2 * (x * (1 - x) + y * (1 - y)) * h * h;
        }
    Csr A{n};
    cudaMallocManaged(&A.rp, (n + 1) * sizeof(int));
    cudaMallocManaged(&A.col, hc.size() * sizeof(int));
    cudaMallocManaged(&A.val, hv.size() * sizeof(double));
    for (int k = 0; k <= n; k++) A.rp[k] = hrp[k];
    for (size_t k = 0; k < hc.size(); k++) { A.col[k] = hc[k]; A.val[k] = hv[k]; }
    double *b, *x, *r, *p, *q;
    double *acc;
    for (double **v : {&b, &x, &r, &p, &q}) cudaMallocManaged(v, n * sizeof(double));
    cudaMallocManaged(&acc, sizeof(double));
    for (int k = 0; k < n; k++) { b[k] = hb[k]; x[k] = 0; r[k] = hb[k]; p[k] = hb[k]; }
    const double bnorm = std::sqrt(dotp(n, b, b, acc)), tol = 1e-6;
    const int G = (n + 255) / 256, GW = (n * 32 + 255) / 256;

    auto t0 = std::chrono::steady_clock::now();
    double rho = dotp(n, r, r, acc);
    int it = 0;
    while (std::sqrt(rho) / bnorm > tol && it < 10000) {
        spmv<<<GW, 256>>>(n, A.rp, A.col, A.val, p, q);
        double alpha = rho / dotp(n, p, q, acc);
        axpy<<<G, 256>>>(n, alpha, p, x);
        axpy<<<G, 256>>>(n, -alpha, q, r);
        double rho_new = dotp(n, r, r, acc);
        xpay<<<G, 256>>>(n, r, rho_new / rho, p);
        rho = rho_new;
        it++;
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    double err = 0;
    for (int k = 0; k < n; k++) err = std::fmax(err, std::fabs(x[k] - exact[k]));
    printf("CG:     %5d iterations %8.1f ms, true residual %.1e, max error %.1e\n",
           it, ms, residual(A, x, b, q, acc, bnorm), err);

    double *x2;
    cudaMallocManaged(&x2, n * sizeof(double));
    for (int k = 0; k < n; k++) x[k] = x2[k] = 0;
    int jt = 0;
    t0 = std::chrono::steady_clock::now();
    for (; jt < 100000; jt += 2) {
        jacobi_step<<<G, 256>>>(n, A.rp, A.col, A.val, b, x, x2);
        jacobi_step<<<G, 256>>>(n, A.rp, A.col, A.val, b, x2, x);
        if (jt % 50 == 48 && residual(A, x, b, q, acc, bnorm) < tol) { jt += 2; break; }
    }
    cudaDeviceSynchronize();
    ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    err = 0;
    for (int k = 0; k < n; k++) err = std::fmax(err, std::fabs(x[k] - exact[k]));
    printf("Jacobi: %5d iterations %8.1f ms, true residual %.1e, max error %.1e\n",
           jt, ms, residual(A, x, b, q, acc, bnorm), err);
    printf("matrix: %d unknowns, %d non-zeros\n", n, A.rp[n]);
}
```
- **L1–L4** Headers; `<chrono>` for wall-clock timing of each solver.
- **L6–L13** Warp-per-row SpMV (the second exercise), now in double precision. `__shfl_down_sync` works on doubles.
- **L15–L27** Dot product: grid-stride partial sums, a warp shuffle reduction, one partial per warp in shared memory, and one `atomicAdd` on a double per block (supported from compute capability 6.0).
- **L29–L37** The two vector updates: `y += a·x` and `y = x + a·y`.
- **L39–L49** A Jacobi step for a general CSR matrix: separate the diagonal from the off-diagonal sum, then `x_new = (b − off) / diag`.
- **L51** A small struct bundling the CSR arrays.
- **L53–L58** Host helper: zero the accumulator, run the dot kernel, synchronise and return the scalar. That host round trip per dot product is fine here; production CG keeps the scalars on the device.
- **L60–L64** The true relative residual ‖b − A·x‖ / ‖b‖, computed from scratch.
- **L66–L82** Assemble A: each row gets its up and left neighbours, the diagonal 4, then its right and down neighbours, so columns come out sorted; neighbours outside the grid are boundary values (zero) and are dropped. The right-hand side is −∇²u = 2[x(1−x) + y(1−y)] scaled by h², because the matrix omits the 1/h².
- **L83–L95** Unified memory for the matrix and vectors; the initial guess x = 0 gives r = p = b. `G` and `GW` are the grid sizes for thread-per-element and warp-per-row kernels.
- **L97–L109** CG exactly as in §17.3: one SpMV, two dot products and three vector updates per iteration.
- **L110–L114** Time, error against the exact solution, and the true residual (CG's recursively updated residual can drift from it).
- **L116–L125** Jacobi on the same system, two sweeps per loop pass (ping-pong between `x` and `x2`), checking the true residual every 50 sweeps.
- **L126–L132** Time and report.

Output (Tesla T4):

```text
CG:        90 iterations     19.6 ms, true residual 7.1e-07, max error 5.4e-10
Jacobi: 11800 iterations    139.6 ms, true residual 9.7e-07, max error 6.8e-08
matrix: 4096 unknowns, 20224 non-zeros
```

CG needs 90 iterations where Jacobi needs 11 800, about 130 times fewer, and reaches a 100 times smaller error. Each CG iteration costs more (an SpMV, two reductions with host round trips, three updates), so the wall-clock gain is "only" about 7×; removing the round trips by keeping α and β on the device is the next step. Iteration counts scale as O(N) for CG and O(N²) for Jacobi, so the gap widens on finer grids: at 1024 × 1024 Jacobi would need millions of sweeps.

**Extensions.** (1) Add a preconditioner. A diagonal (Jacobi) one changes nothing for this matrix (why?), so try symmetric Gauss–Seidel with red-black ordering from Module 16, and count iterations. (2) Fuse the r-update with the r·r dot product. (3) Compute α and β on the device and launch the whole loop without synchronising, checking convergence every 10 iterations. (4) Replace your kernels with `cusparseSpMV` and `cublasDdot` on your own machine.
:::
