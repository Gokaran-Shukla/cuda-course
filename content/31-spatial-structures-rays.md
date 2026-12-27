---
title: Grids, Trees and Rays
part: Part VII · More from the Books
focus: ★★ Deeper
time: 10 h
summary: Finding what's near. A uniform grid built by sorting, which turns the all-pairs search of molecular dynamics and collision detection into a local one; Morton codes that put three-dimensional space in a line; a bounding volume hierarchy built completely in parallel after Karras; the ray–box test, traversal with a small stack, and why rays make warps diverge. Project: a small ray tracer that builds its own tree over thousands of spheres and proves that it finds the same hits as a brute-force search.
---

Which atoms are within the cut-off distance? Which particles collide? Which triangle does this ray of light hit first? Testing everything against everything costs n² operations. All fast methods first order the objects by their place in space. This module shows the two most useful orders: the grid and the tree.

## 31.1 The uniform grid

Cut space into cells with the edge length of the cut-off distance. All the neighbours of a particle are then in its own cell or in one of the 26 around it. One needs a list: which particles are in cell c?

Variable-length lists are unpleasant on a GPU. The elegant solution uses **sorting** (Module 14):

1. Calculate for each particle the number of its cell.
2. Sort the particles by this number.
3. For each cell note where its first particle is, and where its last one ends.

After the sort the particles of one cell lie next to each other in memory. So the third advantage comes for free: the neighbour search reads neighbouring addresses.

:::exercise Find the start of each cell
The array `cell` (length n) contains the cell numbers in ascending order. Write the kernel `find_cells(cell, n, start, end)`: for each cell c that occurs, `start[c]` becomes the index of its first particle, and `end[c]` the index after its last one. The caller has filled both arrays with 0, so empty cells have start = end. The starter forgets the end of the last cell.
```cuda starter
__global__ void find_cells(const int *cell, int n, int *start, int *end) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || i == 0) return;
    if (cell[i] != cell[i - 1]) {
        start[cell[i]] = i;
        end[cell[i - 1]] = i;
    }
}
```
```cuda solution
__global__ void find_cells(const int *cell, int n, int *start, int *end) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (i == 0 || cell[i] != cell[i - 1]) start[cell[i]] = i;
    if (i == n - 1 || cell[i] != cell[i + 1]) end[cell[i]] = i + 1;
}
```
```cuda tests
#include <vector>
int main() {
    const int cells = 40;
    int *cell, *start, *end;
    cudaMallocManaged(&cell, 1000 * sizeof(int));
    cudaMallocManaged(&start, cells * sizeof(int));
    cudaMallocManaged(&end, cells * sizeof(int));
    for (int variant = 0; variant < 2; variant++) {
        std::vector<int> count(cells, 0);
        int n = 0;
        for (int c = 0; c < cells; c++) {
            count[c] = variant ? (c == 17) : (c * 7) % 11;
            for (int k = 0; k < count[c]; k++) cell[n++] = c;
        }
        memset(start, 0, cells * sizeof(int));
        memset(end, 0, cells * sizeof(int));
        find_cells<<<(n + 63) / 64, 64>>>(cell, n, start, end);
        CHECK_CUDA(cudaDeviceSynchronize());
        int bad = 0, first = 0;
        for (int c = 0; c < cells; c++) {
            bad += end[c] - start[c] != count[c] || (count[c] && start[c] != first);
            first += count[c];
        }
        CHECK_INT(bad, 0);
    }
    cudaFree(cell); cudaFree(start); cudaFree(end);
    return CM_DONE();
}
```
- **Each thread looks at one particle** and compares it with its two neighbours in the list. A change means a border.
- **No atomics** are needed: exactly one thread finds the start of a given cell, and exactly one its end.
- **The first and the last particle** are borders without a neighbour. The starter leaves out `start` of the first cell (harmless as long as it's 0) and `end` of the last one: its particles would become invisible.
:::

The search itself: thread i goes through the 27 cells around its particle, and for each one through the particles from `start` to `end`. Compare with the neighbour lists of Module 24: they're built with exactly this grid.

:::quiz single
A grid has cells as large as the cut-off radius. Why not make the cells ten times smaller?
- [ ] Smaller cells need more accurate numbers
- [x] Then thousands of cells would have to be visited instead of 27, most of them empty
- [ ] Sorting would become slower
- [ ] The particles wouldn't fit any more
> Half the size, with 125 cells, is sometimes a little faster since the searched volume is smaller. Below that the visits cost more than they save.
:::

**When grids fail.** If the objects have very different sizes, or if most of space is empty (a galaxy, a city), no cell size is right. Then one needs a structure that adapts: a tree.

## 31.2 Space in a line: Morton codes

To build a tree in parallel, first put the objects into a line so that neighbours in the line are neighbours in space. The **Morton code** does this by mixing the bits of the coordinates: x₂y₂z₂x₁y₁z₁x₀y₀z₀. Sorted by this number, the objects follow a curve in the shape of a Z that visits each region completely before it leaves it.

:::exercise Spread the bits
Write `morton3(x, y, z)` for coordinates in [0, 1). Each coordinate becomes an integer of 10 bits (0 … 1023, clamped). Then two zeros are put between neighbouring bits, and the three numbers are combined: x is shifted by 2, y by 1. Spread the bits with multiplications and masks: v = (v·0x00010001) & 0xFF0000FF, v = (v·0x00000101) & 0x0F00F00F, v = (v·0x00000011) & 0xC30C30C3, v = (v·0x00000005) & 0x49249249. The starter doesn't clamp.
```cuda starter
__host__ __device__ inline unsigned spread(unsigned v) {
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    return (v * 0x00000005u) & 0x49249249u;
}

__host__ __device__ inline unsigned morton3(float x, float y, float z) {
    return spread((unsigned)(int)(x * 1024)) * 4 + spread((unsigned)(int)(y * 1024)) * 2 + spread((unsigned)(int)(z * 1024));
}
```
```cuda solution
__host__ __device__ inline unsigned spread(unsigned v) {
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    return (v * 0x00000005u) & 0x49249249u;
}

__host__ __device__ inline unsigned ten_bits(float x) {
    return (unsigned)fminf(fmaxf(x * 1024.0f, 0.0f), 1023.0f);
}

__host__ __device__ inline unsigned morton3(float x, float y, float z) {
    return spread(ten_bits(x)) * 4 + spread(ten_bits(y)) * 2 + spread(ten_bits(z));
}
```
```cuda tests
__global__ void codes(const float *p, unsigned *out, int n) {
    int i = threadIdx.x;
    if (i < n) out[i] = morton3(p[3 * i], p[3 * i + 1], p[3 * i + 2]);
}
int main() {
    float *p;
    unsigned *out;
    const int n = 6;
    cudaMallocManaged(&p, 3 * n * sizeof(float));
    cudaMallocManaged(&out, n * sizeof(unsigned));
    float q[3 * n] = {0, 0, 0, 0.5f, 0, 0, 0, 0.5f, 0, 0, 0, 1.0f / 1024, 1.0f, 1.0f, 1.0f, -0.1f, 0.9995f, 3.0f};
    memcpy(p, q, sizeof(q));
    codes<<<1, 32>>>(p, out, n);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_INT(out[0], 0);
    CHECK_INT(out[1], 1u << 29);
    CHECK_INT(out[2], 1u << 28);
    CHECK_INT(out[3], 1);
    CHECK_INT(out[4], (1u << 30) - 1);
    CHECK_INT(out[5], 0x1B6DB6DB);
    cudaFree(p); cudaFree(out);
    return CM_DONE();
}
```
- **`spread`** works with powers of two: multiplying by 0x00010001 copies the number 16 bits higher, and the mask removes what isn't needed. After four rounds there are two zeros between neighbouring bits.
- **`ten_bits`** keeps the point at 1.0, and those that lie outside because of rounding, in the last cell. In the starter 1.0 becomes 1024. That's an eleventh bit, which spoils the code.
- **For more precision** use 21 bits per coordinate and codes of 64 bits.
:::

## 31.3 A tree without waiting

A **bounding volume hierarchy** (BVH) encloses the objects in boxes, pairs of boxes in larger boxes, and so on up to the root. A ray that misses a box misses everything in it.

Building it level by level from the root has little parallelism at the beginning. **Karras (2012)** found that, with sorted Morton codes, *every* inner node can be calculated independently. The idea: n leaves need n − 1 inner nodes. Node i covers a range of leaves that begins or ends at leaf i. In which direction, how far, and where it's split, follows from the lengths of the common prefixes of the codes.

δ(i, j) = the number of leading bits that the codes i and j have in common (−1 if j lies outside).

1. *Direction*: d = +1 if δ(i, i+1) > δ(i, i−1), otherwise −1.
2. *Range*: everything with δ > δ(i, i−d). Find the other end by doubling the step and then by bisection.
3. *Split*: the last leaf that shares more bits with i than the two ends do with each other. Bisection again.

Equal codes would be a problem. The trick: compare the *index* too if the codes are equal.

**The boxes** are calculated from the bottom up. Each leaf starts a thread that climbs to the parent. There an atomic counter says who comes first: the *first* thread stops, since the other child isn't ready yet. The *second* one knows that both are finished, unites the two boxes, and climbs on.

:::quiz single
Why does the first thread that arrives at an inner node stop?
- [ ] To save energy
- [x] Because the box of the other child isn't finished. The second one to arrive can be sure that both are
- [ ] Because two threads can't read the same box
- [ ] Because the node has only one parent
> So each inner node is handled exactly once, without any thread waiting. There must be a memory fence between writing the box and incrementing the counter (Module 9).
:::

## 31.4 Rays

A ray is a point o and a direction d. Does it hit a box? Each pair of parallel sides cuts an interval out of the ray. The ray hits the box if the three intervals overlap: the **slab test**.

:::exercise The slab test
Write `float hit_box(o, inv, lo, hi, tmax)`: `inv` contains 1/d for each component. For each axis t₁ = (lo − o)·inv and t₂ = (hi − o)·inv. The entry is the largest of the three minima, and at least 0. The exit is the smallest of the three maxima, and at most `tmax`. Return the entry distance if entry ≤ exit, otherwise −1. The starter assumes that the direction is always positive.
```cuda starter
__host__ __device__ inline float hit_box(float3 o, float3 inv, float3 lo, float3 hi, float tmax) {
    float in = fmaxf(fmaxf((lo.x - o.x) * inv.x, (lo.y - o.y) * inv.y), fmaxf((lo.z - o.z) * inv.z, 0.0f));
    float out = fminf(fminf((hi.x - o.x) * inv.x, (hi.y - o.y) * inv.y), fminf((hi.z - o.z) * inv.z, tmax));
    return in <= out ? in : -1.0f;
}
```
```cuda solution
__host__ __device__ inline float hit_box(float3 o, float3 inv, float3 lo, float3 hi, float tmax) {
    float ax = (lo.x - o.x) * inv.x, bx = (hi.x - o.x) * inv.x;
    float ay = (lo.y - o.y) * inv.y, by = (hi.y - o.y) * inv.y;
    float az = (lo.z - o.z) * inv.z, bz = (hi.z - o.z) * inv.z;
    float in = fmaxf(fmaxf(fminf(ax, bx), fminf(ay, by)), fmaxf(fminf(az, bz), 0.0f));
    float out = fminf(fminf(fmaxf(ax, bx), fmaxf(ay, by)), fminf(fmaxf(az, bz), tmax));
    return in <= out ? in : -1.0f;
}
```
```cuda tests
__global__ void probe(const float *r, float *out, int n) {
    int i = threadIdx.x;
    if (i >= n) return;
    const float *q = r + 7 * i;
    float3 o = make_float3(q[0], q[1], q[2]), inv = make_float3(1 / q[3], 1 / q[4], 1 / q[5]);
    out[i] = hit_box(o, inv, make_float3(1, 1, 1), make_float3(2, 3, 4), q[6]);
}
int main() {
    const int n = 6;
    float *r, *out;
    cudaMallocManaged(&r, 7 * n * sizeof(float));
    cudaMallocManaged(&out, n * sizeof(float));
    float q[7 * n] = {0, 1.5f, 1.5f, 1, 0, 0, 100,           // straight along x: enters at 1
                      5, 1.5f, 1.5f, -1, 0, 0, 100,          // from the other side: 3
                      1.5f, 2, 2, 0, 0, 1, 100,              // starts inside: 0
                      0, 0, 0, 1, 0, 0, 100,                 // passes below: miss
                      0, 1.5f, 1.5f, 1, 0, 0, 0.5f,          // something nearer was hit already: miss
                      3, 4, 5, -1, -1, -1, 100};             // diagonal, backwards: 1
    memcpy(r, q, sizeof(q));
    probe<<<1, 32>>>(r, out, n);
    CHECK_CUDA(cudaDeviceSynchronize());
    float want[n] = {1, 3, 0, -1, -1, 1};
    for (int i = 0; i < n; i++) CHECK_DBL(out[i], want[i], 1e-6);
    cudaFree(r); cudaFree(out);
    return CM_DONE();
}
```
- **`fminf(ax, bx)`** finds out which side is entered first, whatever the sign of the direction. There's no branch.
- **1/d for d = 0** is infinity, and that's right: a ray parallel to the sides is either always between them (−∞ … +∞) or never.
- **`tmax`** is the distance of the nearest hit so far. Boxes behind it are of no interest any more. This makes the search much faster.
- **The starter** fails for every ray with a negative component.
:::

**Traversal.** Start at the root. If both children are hit, go to the nearer one and put the other on a small stack. If none is hit, take the last one from the stack. A stack of 32 to 64 numbers per thread is enough.

**Divergence** is the difficulty. Neighbouring rays take similar ways, but not the same. Some threads of a warp have finished while others are still searching, some test boxes and others objects. Rays from the camera are harmless. Rays after a reflection point everywhere. Countermeasures: *sort* the rays, let finished threads fetch new ones, or leave everything to the hardware. RTX cards have special units for box and triangle tests, used through OptiX. (A T4 has them as well.) But the tree in this module is useful for more than light: collisions, nearest neighbours, and gravity with the Barnes–Hut method use the same structure.

## Challenge questions

1. **Grid or tree?** (a) Molecular dynamics of a liquid. (b) A scene with a football field and a matchbox. (c) 10⁶ stars, mostly in two galaxies.

:::answer Answer
(a) A grid. The density is uniform and the cut-off is the same for everybody. Nothing is simpler or faster. (b) A tree. With cells the size of the field, the matchbox's surroundings are one cell with everything in it. With cells the size of the matchbox there are far too many. (c) A tree again, since most of space is empty. With gravity it's also useful for another reason: a distant group of stars can be replaced by its centre of mass, box by box (Barnes–Hut).
:::

2. **Morton isn't optimal.** A tree from Morton codes is built very quickly, but rays need more steps in it than in a carefully optimised one. When do you accept that?

:::answer Answer
If the objects move and the tree must be built anew for each picture or time step. Then building and searching together count, and a tree that's 30 % worse but built in a millisecond wins. For a still scene that's traversed by billions of rays one spends seconds on building it with the *surface area heuristic*, which places the splits where the expected cost is smallest. In between lies *refitting*: keep the tree and only calculate the boxes again. That works as long as the objects don't move too far.
:::

## Module project: a ray tracer with its own tree

3000 small spheres form a tilted ring. Build a tree over them, on the GPU, and look at them through a camera. Then check it: a second kernel tests each ray against *all* the spheres, and must find the same hits.

**Design decisions**

- *Nodes*: 0 … n−2 are the inner nodes, n−1 … 2n−2 the leaves. The root is 0.
- *Sorting* on the host with `std::sort`, to keep the program short. (Replace it by your radix sort from Module 14, or by `thrust::sort_by_key`.)
- *Boxes* as two `float4`, for aligned vector accesses.
- *Counters* for the tests of boxes and spheres: they show what the tree saves.
- *The picture* in ASCII: brightness from the angle between the surface and the light.

**Milestones**: (1) spheres and codes; (2) inner nodes, with a check that each node except the root has exactly one parent; (3) boxes, with a check that the root encloses all; (4) brute force; (5) traversal; (6) comparison.

:::answer Full solution with line-by-line explanation

```cuda
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <vector>

__host__ __device__ inline unsigned spread(unsigned v) {
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    return (v * 0x00000005u) & 0x49249249u;
}

struct Tree {
    int n;                                                        // number of leaves
    unsigned *code;
    float4 *ball;                                                 // centre and radius, sorted by code
    int *left, *right, *parent, *visits;
    float4 *lo, *hi;                                              // 2n - 1 boxes: inner nodes first, then leaves
};

__device__ inline int common(const Tree &t, int i, int j) {       // length of the common prefix
    if (j < 0 || j >= t.n) return -1;
    unsigned x = t.code[i] ^ t.code[j];
    return x ? __clz(x) : 32 + __clz(i ^ j);
}

__global__ void build_nodes(Tree t) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= t.n - 1) return;
    int d = common(t, i, i + 1) > common(t, i, i - 1) ? 1 : -1;   // direction of the range
    int least = common(t, i, i - d);
    int limit = 2;
    while (common(t, i, i + limit * d) > least) limit *= 2;
    int length = 0;
    for (int s = limit / 2; s > 0; s /= 2)
        if (common(t, i, i + (length + s) * d) > least) length += s;
    int j = i + length * d;                                       // the other end
    int shared_bits = common(t, i, j), split = 0;
    for (int s = length; s > 1;) {
        s = (s + 1) / 2;
        if (common(t, i, i + (split + s) * d) > shared_bits) split += s;
    }
    int g = i + split * d + min(d, 0);                            // last leaf of the left part
    int a = min(i, j) == g ? t.n - 1 + g : g;
    int b = max(i, j) == g + 1 ? t.n - 1 + g + 1 : g + 1;
    t.left[i] = a;
    t.right[i] = b;
    t.parent[a] = i;
    t.parent[b] = i;
}

__global__ void build_boxes(Tree t) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= t.n) return;
    float4 s = t.ball[i];
    int node = t.n - 1 + i;
    t.lo[node] = make_float4(s.x - s.w, s.y - s.w, s.z - s.w, 0);
    t.hi[node] = make_float4(s.x + s.w, s.y + s.w, s.z + s.w, 0);
    while (node != 0) {
        node = t.parent[node];
        __threadfence();                                          // my box is visible before I count
        if (atomicAdd(&t.visits[node], 1) == 0) return;           // the first one leaves
        __threadfence();
        float4 a = t.lo[t.left[node]], b = t.lo[t.right[node]];
        float4 c = t.hi[t.left[node]], e = t.hi[t.right[node]];
        t.lo[node] = make_float4(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z), 0);
        t.hi[node] = make_float4(fmaxf(c.x, e.x), fmaxf(c.y, e.y), fmaxf(c.z, e.z), 0);
    }
}

struct Ray { float3 o, d, inv; };

__device__ inline float hit_box(const Ray &r, float4 lo, float4 hi, float tmax) {
    float ax = (lo.x - r.o.x) * r.inv.x, bx = (hi.x - r.o.x) * r.inv.x;
    float ay = (lo.y - r.o.y) * r.inv.y, by = (hi.y - r.o.y) * r.inv.y;
    float az = (lo.z - r.o.z) * r.inv.z, bz = (hi.z - r.o.z) * r.inv.z;
    float in = fmaxf(fmaxf(fminf(ax, bx), fminf(ay, by)), fmaxf(fminf(az, bz), 0.0f));
    float out = fminf(fminf(fmaxf(ax, bx), fmaxf(ay, by)), fminf(fmaxf(az, bz), tmax));
    return in <= out ? in : -1.0f;
}

__device__ inline float hit_ball(const Ray &r, float4 s) {        // distance, or -1
    float x = s.x - r.o.x, y = s.y - r.o.y, z = s.z - r.o.z;
    float b = x * r.d.x + y * r.d.y + z * r.d.z;
    float disc = b * b - (x * x + y * y + z * z) + s.w * s.w;
    if (disc < 0) return -1.0f;
    float t = b - sqrtf(disc);
    return t > 0 ? t : -1.0f;
}

__global__ void render(Tree t, int w, int h, bool use_tree, int *hit, float *shade, int *tests) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= w * h) return;
    float u = 0.66f * (((k % w) + 0.5f) / w - 0.5f), v = 0.44f * (0.5f - ((k / w) + 0.5f) / h);
    float len = sqrtf(u * u + v * v + 1.0f);
    Ray r;
    r.o = make_float3(0.5f, 0.5f, -0.9f);
    r.d = make_float3(u / len, v / len, 1.0f / len);
    r.inv = make_float3(1 / r.d.x, 1 / r.d.y, 1 / r.d.z);
    float best = 1e30f;
    int id = -1, boxes = 0, balls = 0;
    if (use_tree) {
        int stack[64], top = 0, node = 0;
        while (true) {
            if (node >= t.n - 1) {                                // a leaf
                float d = hit_ball(r, t.ball[node - (t.n - 1)]);
                balls++;
                if (d > 0 && d < best) { best = d; id = node - (t.n - 1); }
            } else {
                int a = t.left[node], b = t.right[node];
                float da = hit_box(r, t.lo[a], t.hi[a], best), db = hit_box(r, t.lo[b], t.hi[b], best);
                boxes += 2;
                if (da >= 0 && db >= 0) {
                    stack[top++] = da < db ? b : a;               // the farther one waits
                    node = da < db ? a : b;
                    continue;
                }
                if (da >= 0) { node = a; continue; }
                if (db >= 0) { node = b; continue; }
            }
            if (top == 0) break;
            node = stack[--top];
        }
    } else {
        for (int s = 0; s < t.n; s++) {
            float d = hit_ball(r, t.ball[s]);
            if (d > 0 && d < best) { best = d; id = s; }
        }
        balls = t.n;
    }
    hit[k] = id;
    tests[2 * k] = boxes;
    tests[2 * k + 1] = balls;
    shade[k] = 0;
    if (id >= 0) {
        float4 s = t.ball[id];
        float nx = (r.o.x + best * r.d.x - s.x) / s.w, ny = (r.o.y + best * r.d.y - s.y) / s.w;
        float nz = (r.o.z + best * r.d.z - s.z) / s.w;
        shade[k] = fmaxf(0.15f, 0.48f * nx + 0.6f * ny - 0.64f * nz);     // light from the upper right, behind us
    }
}

template <class T>
T *shared_array(size_t n) {
    T *p;
    cudaMallocManaged(&p, n * sizeof(T));
    return p;
}

int main() {
    const int n = 3000, w = 76, h = 25;
    unsigned state = 11;
    auto rnd = [&] { state = state * 1664525u + 1013904223u; return (state >> 8) / 16777216.0f; };
    std::vector<float4> balls(n);
    for (auto &b : balls) {
        float a = 6.2831853f * rnd(), c = 6.2831853f * rnd(), q = 0.32f + 0.12f * cosf(c);     // a point on a ring
        float x = q * cosf(a), y = q * sinf(a), z = 0.12f * sinf(c);
        b = make_float4(0.5f + x, 0.5f + 0.5f * y - 0.866f * z, 0.5f + 0.866f * y + 0.5f * z, 0.012f + 0.03f * rnd());
    }
    std::vector<unsigned> codes(n);
    for (int i = 0; i < n; i++)
        codes[i] = spread((unsigned)(balls[i].x * 1024)) * 4 + spread((unsigned)(balls[i].y * 1024)) * 2 +
                   spread((unsigned)(balls[i].z * 1024));
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return codes[a] < codes[b]; });

    Tree t;
    t.n = n;
    t.code = shared_array<unsigned>(n);
    t.ball = shared_array<float4>(n);
    t.left = shared_array<int>(n);
    t.right = shared_array<int>(n);
    t.parent = shared_array<int>(2 * n);
    t.visits = shared_array<int>(n);
    t.lo = shared_array<float4>(2 * n);
    t.hi = shared_array<float4>(2 * n);
    for (int i = 0; i < n; i++) {
        t.code[i] = codes[order[i]];
        t.ball[i] = balls[order[i]];
        t.visits[i] = 0;
    }
    build_nodes<<<(n + 127) / 128, 128>>>(t);
    build_boxes<<<(n + 127) / 128, 128>>>(t);
    if (cudaDeviceSynchronize() != cudaSuccess) return 1;
    printf("root box: (%.3f %.3f %.3f) to (%.3f %.3f %.3f)\n", t.lo[0].x, t.lo[0].y, t.lo[0].z, t.hi[0].x, t.hi[0].y,
           t.hi[0].z);

    int *hit[2] = {shared_array<int>(w * h), shared_array<int>(w * h)};
    float *shade = shared_array<float>(w * h);
    int *tests = shared_array<int>(2 * w * h);
    for (int with_tree = 0; with_tree < 2; with_tree++) {
        render<<<(w * h + 127) / 128, 128>>>(t, w, h, with_tree == 1, hit[with_tree], shade, tests);
        if (cudaDeviceSynchronize() != cudaSuccess) return 1;
        long long boxes = 0, spheres = 0;
        for (int k = 0; k < w * h; k++) { boxes += tests[2 * k]; spheres += tests[2 * k + 1]; }
        printf("%s %6.1f boxes and %6.1f spheres tested per ray\n", with_tree ? "tree:       " : "brute force:",
               (double)boxes / (w * h), (double)spheres / (w * h));
    }
    int different = 0, seen = 0;
    for (int k = 0; k < w * h; k++) {
        different += hit[0][k] != hit[1][k];
        seen += hit[1][k] >= 0;
    }
    printf("rays with a hit: %d of %d, different results: %d\n", seen, w * h, different);
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) putchar(" .:-=+*#%@"[(int)(9.99f * fminf(shade[y * w + x], 1.0f))]);
        putchar('\n');
    }
    return different != 0;
}
```

**`common`** is Karras's δ. With equal codes the index decides: 32 plus the common bits of i and j. So all the "codes" are different.

**`build_nodes`.** `limit` doubles until the range is certainly too long, and the first bisection finds its true end. The second one finds the split. Its step is rounded *up*, otherwise it would miss the last position. `min(d, 0)` corrects by one if the range goes to the left. A child is a leaf if its part contains only one element.

**`build_boxes`** follows the way up. The fence before the atomic makes sure that whoever counts second sees the box of the first. `return` ends the thread. In the end exactly one thread reaches the root.

**`render`.** With `best` as `tmax`, boxes behind the nearest hit are skipped. That's why it pays to visit the nearer child first: a hit there often makes the other superfluous. The stack is an array of the thread in local memory.

**`hit_ball`** solves |o + t·d − c|² = r² for the nearer t, with a normalised direction.

Output on the T4:

```text
root box: (0.023 0.184 0.066) to (0.979 0.820 0.938)
brute force:    0.0 boxes and 3000.0 spheres tested per ray
tree:          48.8 boxes and    3.3 spheres tested per ray
rays with a hit: 1568 of 1900, different results: 0


                       =#@#@@%##@@+%@:*%@@*:+#@@@#@@
               *%@*%@@*%@@@#%@#@@*%@=*%@##@-+#%+%@#%-++#@%#@
           *%+#%@*%@%%=*##%@@**%@#@#+#@#@=#%@-+=#@@*-#@+%###@+*%@
        #%%#@%*%#@*%@@%#@@*###*%@=#+#%#-+%:=-+#.:+#%@.-:+-:+#@*%@%@@
     *:+#%+#%*%@@%@@%%@#++%%#%@%#%#%:-:.==*+#.+#.:==*#+*=:=#%#%*%*%#%@@@
   +##*%:#%@@*%@@@%@@@@@@@@@:-=-.:.-=+=.=*..:.-+*:=*..-+-*-+*.-*#%=*#%@%@@
 *%:##@@@+%*%#@@@@@@@@@+######*%-++.:+*+*.#%..:+#..=.:-++*%*%@+#@@@:=%@%%@@
:*#%+#%@@*%@%@%@@@%%*%@%%%#+#@%..:=+..:...-=::.:+...-..:*--*#-*.=*%@@#%@@@@@
=*%@@%+%.+#%@@%%@@%##%%%*=:-==*--*.:=......:.........-::+#%@@%+#%@*#%+*#%%@%
.+%@@@+.*=*##@%#%+%@#%%#%=*...+--+..-....:.........*%%#=.=#%#*%@#%@=*%@@#%@%
*%@@%*%*=*%@@@@+#%@%@@%%%@@@:.:#%%.      *#%%#%@*#++#%@%-**#%%#@@+#@%=*%%%%@
+-#.+##%+%@###:=*%@@@#*%@%%-*%@@@*%@@-*#%@%@@%*%#*%@@%@@#%@#%@@@@@*%@@*#%@@+
-++%-*#%+#%@@#.-+#%%-+#@@@.:+**%=#%@@=*#%@@@=#%%=*#%@%@%*#%@*#%##%-=++%@***@
..-*:=+.-+*#=*%#%--#-+#%@@%-*#@@@@@%%:=-*#@@@=*%@@-+#%@@@+*=*#%@@*%@:+#@@@@+
.=:+*...=*%%:+#%@@@+#:=++#+-+#%%@@+#%@@-*#@@@-=*#%@=+##%%#*%=*#%%%=+#@@@###%
.::+#%@=.:*%:=*##%%#@%.:*.-.-=+***%+#%%:=*#%@%.-+#%%-+#%%#.-+#=*#%%@#%@%@@%#
...-=-*%@.-+..=*%@@@@%+=#+#%-#@.:=*#%=@..-+#@@@#.-==-*#@@@*%%-+-=+=%@=+*##*#
.-....-+*=#@@..-+**=*%@@@.@+..==#=*#%=#@@*#+*#%@%@@@@-+*##*%@@@..-+*%%#%@%::
 .=+=#...:=+#*.=*#:=*#%@@@%:.=*%@+.:+#@*-+#%@@*##%@@#@.:-:=*####%..-==+**#*
  ..-*#:=.:=*#*#...-=*####*.+.-+**=*%*#%.-+*##=*####@@@@@#.:-=-#%@@@%...:*
    ..--.=..-=+*+=...:-==--:+-+#%%.-+*#%%..:--.-==+*#%%@@+#%%%@=*#%%:++#.
      .....=....*%@@##%@@@..=+#-==.-+*%%@@@=*#%@...-=++*#*=+++%%:-**...
         .....=:+*##.+%%%@@..:-=*#%.-=+*###.-=+*+#-....:....:-=:.::
```

**Reading the results.** Instead of 3000 spheres only a few have to be tested per ray, together with a few dozen boxes, and the results agree for all the rays. For ten times more spheres brute force needs ten times longer, the tree only a little.
:::
