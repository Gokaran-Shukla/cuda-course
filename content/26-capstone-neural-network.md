---
title: "Capstone: Training a Neural Network from Scratch"
part: Part VI · Applications and Practice
focus: ★★★ Core
time: 14 h
summary: Everything comes together in one program: a multilayer perceptron trained by gradient descent, with every operation written as a CUDA kernel. The forward pass as matrix multiplications plus bias and activation; softmax and cross-entropy computed stably; backpropagation derived layer by layer, with the three GEMM shapes it needs (including transposed operands); bias gradients as column reductions; ReLU masks; SGD with momentum; checking gradients with finite differences; and what the frameworks do differently (fusion, tensor cores, mixed precision, kernel autotuning). Project: a 2-128-128-3 network learning to separate three interleaved spirals on the T4, from 37% to 100% training accuracy and 99.9% on unseen points, at 2 ms per full-batch training step.
---

Deep-learning frameworks are, underneath, a library of GPU kernels plus bookkeeping. Writing a small network by hand, every kernel included, removes the mystery: training is a sequence of matrix multiplications, elementwise operations and reductions, exactly the building blocks of Parts II–V. This capstone builds one end to end.

## 26.1 The network and the forward pass

A **multilayer perceptron** maps an input x (here a 2-D point) through layers

h₁ = ReLU(x W₁ + b₁),  h₂ = ReLU(h₁ W₂ + b₂),  z = h₂ W₃ + b₃,

where each Wₗ is a weight matrix, bₗ a bias vector and ReLU(v) = max(v, 0). With a whole **batch** of B inputs as the rows of a matrix X, each layer is one GEMM (B × in) · (in × out) followed by an elementwise kernel that adds the bias (broadcast over rows) and applies the activation. The final scores z (B × K, one per class) become probabilities with **softmax**,

p_k = exp(z_k) / Σⱼ exp(zⱼ),

and the **cross-entropy loss** for a point of class y is −log p_y, averaged over the batch.

Softmax must be computed **stably**: exp(z) overflows float for z > 88. Subtracting the row maximum first (exp(z_k − m) / Σ exp(zⱼ − m)) gives the same result with every exponent ≤ 0, as in Module 11's softmax project.

:::quiz single
Why subtract the row maximum before exponentiating in softmax?
- [ ] It changes the probabilities to make training faster
- [x] It leaves the result mathematically unchanged but keeps every exponent ≤ 0, so exp never overflows
- [ ] It's required by the cross-entropy formula
- [ ] To make the outputs sum to 1
> The factor exp(−m) cancels between numerator and denominator.
:::

## 26.2 Backpropagation

Training minimises the loss L by gradient descent, which needs ∂L/∂W and ∂L/∂b for every layer. **Backpropagation** is the chain rule applied from the output backwards, with one rule per operation:

| Forward | Backward (given the gradient G of the output) |
|---|---|
| softmax + cross-entropy, averaged over B rows | dz = (p − onehot(y)) / B |
| Y = X W | dW = Xᵀ G, dX = G Wᵀ |
| Y = X + b (b broadcast over rows) | db = column sums of G |
| H = ReLU(Z) | dZ = G where Z > 0 (equivalently H > 0), else 0 |

So each layer's backward pass needs two GEMMs with transposed operands, **Xᵀ G** (in × B) · (B × out) and **G Wᵀ** (B × out) · (out × in), plus a column reduction for the bias. A GEMM kernel that can read either operand transposed covers all three shapes, which is how the project does it (and what cuBLAS's `transa`/`transb` arguments are for).

The weight-gradient GEMM Xᵀ G is an unusual shape: a small output (in × out, e.g. 128 × 128) but a long reduction over the whole batch (6000). With one thread per output element there are only 16 384 threads, each looping over 6000 terms: too little parallelism for a GPU. Libraries use **split-K** (several blocks each reduce part of the batch, then their partial results are added) for this shape.

:::quiz multi
For a layer Y = X W with X of shape (B × in) and W (in × out), which are correct?
- [x] dW = Xᵀ · dY has shape (in × out)
- [x] dX = dY · Wᵀ has shape (B × in)
- [ ] dW = dY · Xᵀ
- [ ] dX = Wᵀ · dY
> Check the shapes: the gradient of a parameter has the parameter's shape.
:::

:::exercise Stable softmax cross-entropy gradient
Write `xent_grad(const float *z, const int *y, float *dz, int rows, int K)` with one thread per row: compute the softmax of row i of the scores z (rows × K) **stably** and write dz = (p − onehot(y_i)) / rows.
```cuda starter
__global__ void xent_grad(const float *z, const int *y, float *dz, int rows, int K) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    float s = 0;
    for (int k = 0; k < K; k++) s += expf(z[i * K + k]);
    for (int k = 0; k < K; k++) dz[i * K + k] = (expf(z[i * K + k]) / s - (k == y[i])) / rows;
}
```
```cuda solution
__global__ void xent_grad(const float *z, const int *y, float *dz, int rows, int K) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    float m = z[i * K];
    for (int k = 1; k < K; k++) m = fmaxf(m, z[i * K + k]);
    float s = 0;
    for (int k = 0; k < K; k++) s += expf(z[i * K + k] - m);
    for (int k = 0; k < K; k++) dz[i * K + k] = (expf(z[i * K + k] - m) / s - (k == y[i])) / rows;
}
```
```cuda tests
#include <cmath>
int main() {
    const int rows = 3, K = 4;
    float hz[rows * K] = {1, 2, 3, 4,   100, 101, 99, 98,   1000, 0, -1000, 1000};
    int hy[rows] = {3, 0, 3};
    float *z, *dz; int *y;
    cudaMallocManaged(&z, sizeof hz); cudaMallocManaged(&dz, sizeof hz); cudaMallocManaged(&y, sizeof hy);
    for (int i = 0; i < rows * K; i++) z[i] = hz[i];
    for (int i = 0; i < rows; i++) y[i] = hy[i];
    xent_grad<<<1, 32>>>(z, y, dz, rows, K);
    CHECK_CUDA(cudaDeviceSynchronize());
    int bad = 0;
    for (int i = 0; i < rows; i++) {
        double m = -1e300, s = 0;
        for (int k = 0; k < K; k++) m = std::fmax(m, hz[i * K + k]);
        for (int k = 0; k < K; k++) s += std::exp(hz[i * K + k] - m);
        for (int k = 0; k < K; k++) {
            double ref = (std::exp(hz[i * K + k] - m) / s - (k == hy[i])) / rows;
            bad += !(std::fabs(dz[i * K + k] - ref) < 1e-6);     // also catches NaN
        }
    }
    CHECK_INT(bad, 0);
    return CM_DONE();
}
```
- **L2–L3** One thread per row.
- **L4–L5** The row maximum.
- **L6–L7** The normaliser, with every exponent ≤ 0.
- **L8** Probability minus the one-hot target, divided by the batch size because the loss is averaged. The starter exponentiated raw scores: `expf(100)` overflows to infinity, infinity / infinity is NaN, and a single NaN gradient poisons every weight it touches on the next update.
:::

:::exercise ReLU backward
Write `relu_back(float *dh, const float *h, int n)`, which zeroes the incoming gradient `dh` wherever the layer's output `h = ReLU(z)` was not positive (the gradient passes through unchanged elsewhere).
```cuda starter
__global__ void relu_back(float *dh, const float *h, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && dh[i] <= 0.0f) dh[i] = 0.0f;
}
```
```cuda solution
__global__ void relu_back(float *dh, const float *h, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && h[i] <= 0.0f) dh[i] = 0.0f;
}
```
```cuda tests
int main() {
    const int n = 8;
    float hh[n] = {1, 0, 2, 0, 0.5f, 3, 0, 1}, hd[n] = {-1, 5, 2, -3, -0.5f, 4, 1, -2};
    float *h, *d;
    cudaMallocManaged(&h, sizeof hh); cudaMallocManaged(&d, sizeof hd);
    for (int i = 0; i < n; i++) { h[i] = hh[i]; d[i] = hd[i]; }
    relu_back<<<1, 32>>>(d, h, n);
    CHECK_CUDA(cudaDeviceSynchronize());
    float expect[n] = {-1, 0, 2, 0, -0.5f, 4, 0, -2};
    int bad = 0;
    for (int i = 0; i < n; i++) bad += d[i] != expect[i];
    CHECK_INT(bad, 0);
    return CM_DONE();
}
```
- **L2** One thread per element.
- **L3** ReLU's derivative is 1 where its input was positive and 0 elsewhere, so the mask comes from the **forward** values (h > 0 exactly when z > 0), not from the gradient. The starter masked by the sign of the gradient, which kills every negative gradient (so weights can only move one way) and lets gradients through units that were inactive.
:::

:::exercise SGD with momentum
Write `sgd_momentum(float *w, float *v, const float *g, int n, float lr, float mu)` performing v ← μv − lr·g, then w ← w + v (the **updated** velocity), for each of n parameters.
```cuda starter
__global__ void sgd_momentum(float *w, float *v, const float *g, int n, float lr, float mu) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    w[i] += v[i];
    v[i] = mu * v[i] - lr * g[i];
}
```
```cuda solution
__global__ void sgd_momentum(float *w, float *v, const float *g, int n, float lr, float mu) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    v[i] = mu * v[i] - lr * g[i];
    w[i] += v[i];
}
```
```cuda tests
int main() {
    float *w, *v, *g;
    cudaMallocManaged(&w, 2 * sizeof(float)); cudaMallocManaged(&v, 2 * sizeof(float)); cudaMallocManaged(&g, 2 * sizeof(float));
    w[0] = 1.0f; v[0] = 0.0f; g[0] = 2.0f;
    w[1] = 0.0f; v[1] = 0.5f; g[1] = -1.0f;
    sgd_momentum<<<1, 32>>>(w, v, g, 2, 0.1f, 0.9f);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_DBL(v[0], -0.2, 1e-6);
    CHECK_DBL(w[0], 0.8, 1e-6);          // the first step already moves the weight
    CHECK_DBL(v[1], 0.55, 1e-6);
    CHECK_DBL(w[1], 0.55, 1e-6);
    return CM_DONE();
}
```
- **L2–L3** One thread per parameter.
- **L4** The velocity is an exponentially decaying sum of past gradients: keep μ of the old velocity, add the new gradient step.
- **L5** Move the weight by the **new** velocity. The starter applied the old velocity first, so every update lagged one step behind (and the very first step, with v = 0, didn't move the weights at all).
:::

## 26.3 Checking gradients

A wrong gradient rarely crashes: training just goes badly, and it's hard to tell why. Check every backward kernel against **finite differences** on a tiny problem: for a few parameters θ, compare the computed ∂L/∂θ with (L(θ + h) − L(θ − h)) / 2h, computed in double precision with h ≈ 10⁻⁴. Relative differences around 10⁻⁶ mean correct; 10⁻² means a bug. Do this before optimising anything, and again after each optimisation.

:::quiz single
A finite-difference check gives a relative error of 0.5 for the gradient of W₂ but 10⁻⁷ for W₃. Where is the bug most likely?
- [ ] In the softmax
- [x] Somewhere between W₃'s gradient and W₂'s: the dX = G·Wᵀ step of layer 3, the ReLU mask of h₂, or the dW GEMM of layer 2
- [ ] In the optimiser
- [ ] Nowhere; finite differences are unreliable
> Backpropagation runs backwards, so the first wrong layer brackets the error.
:::

## 26.4 What frameworks do differently

Hand-written, the network is correct but leaves performance on the table. Production frameworks:

- call cuBLAS/cuBLASLt (tensor cores, TF32/BF16/FP16, split-K, autotuned tile sizes) for the GEMMs, with **epilogue fusion** (bias, activation, even dropout applied as the GEMM writes its output, Module 15 and CUTLASS);
- fuse chains of elementwise operations (Module 25) and use fused softmax-cross-entropy kernels;
- train with **mini-batches** (stochastic gradient descent) rather than the full dataset, using mixed precision with loss scaling (Module 23);
- keep the whole step on the GPU and capture it in a CUDA graph to remove launch overhead (Module 19);
- use better optimisers (Adam: per-parameter adaptive step sizes from running averages of gradients and their squares), with **multi-tensor** kernels that update all parameters in one launch.

## Module project: three spirals

**Goal.** Train a 2-128-128-3 multilayer perceptron with ReLU activations to classify points from three interleaved spiral arms (2000 points each, with angular noise), using full-batch gradient descent with momentum (learning rate 0.2, μ = 0.9), He initialisation (normal with variance 2/inputs), and every operation a CUDA kernel. Report training loss, training accuracy and accuracy on 6000 fresh points every 400 steps, and the time per step.

It's a GPU program: open it in the playground and press Run.

:::answer Full solution with line-by-line explanation
```cuda gpu
#include <cstdio>
#include <cmath>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)

constexpr int K = 3, H = 128, PER = 2000, N = K * PER, TB = 16;

// C (M x Nc) = op(A) * op(B), all row-major; op(A) is M x Kd, op(B) is Kd x Nc; TA, TBm: read A or B transposed
template <bool TA, bool TBm>
__global__ void gemm(const float *A, const float *B, float *C, int M, int Nc, int Kd) {
    __shared__ float As[TB][TB], Bs[TB][TB + 1];
    int r = blockIdx.y * TB + threadIdx.y, c = blockIdx.x * TB + threadIdx.x;
    float acc = 0.0f;
    for (int k0 = 0; k0 < Kd; k0 += TB) {
        int ka = k0 + threadIdx.x, kb = k0 + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (r < M && ka < Kd) ? (TA ? A[ka * M + r] : A[r * Kd + ka]) : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (kb < Kd && c < Nc) ? (TBm ? B[c * Kd + kb] : B[kb * Nc + c]) : 0.0f;
        __syncthreads();
        for (int k = 0; k < TB; k++) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    if (r < M && c < Nc) C[r * Nc + c] = acc;
}

template <bool TA, bool TBm>
void matmul(const float *A, const float *B, float *C, int M, int Nc, int Kd) {
    gemm<TA, TBm><<<dim3((Nc + TB - 1) / TB, (M + TB - 1) / TB), dim3(TB, TB)>>>(A, B, C, M, Nc, Kd);
}

__global__ void bias_relu(float *z, const float *b, int rows, int cols, bool relu) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    float v = z[i] + b[i % cols];
    z[i] = relu ? fmaxf(v, 0.0f) : v;
}

__global__ void softmax_xent(const float *z, const int *y, float *dz, int rows, float *loss, int *correct) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    float m = z[i * K], p[K], s = 0;
    int best = 0;
    for (int k = 1; k < K; k++) if (z[i * K + k] > m) { m = z[i * K + k]; best = k; }
    for (int k = 0; k < K; k++) { p[k] = expf(z[i * K + k] - m); s += p[k]; }
    for (int k = 0; k < K; k++) {
        p[k] /= s;
        dz[i * K + k] = (p[k] - (k == y[i] ? 1.0f : 0.0f)) / rows;
    }
    atomicAdd(loss, -logf(p[y[i]] + 1e-12f) / rows);
    if (best == y[i]) atomicAdd(correct, 1);
}

__global__ void relu_back(float *dh, const float *h, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && h[i] <= 0.0f) dh[i] = 0.0f;
}

__global__ void col_sum(const float *g, float *out, int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float s = 0;
    for (int r = 0; r < rows; r++) s += g[r * cols + c];
    out[c] = s;
}

__global__ void sgd(float *w, float *v, const float *g, int n, float lr, float mom) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { v[i] = mom * v[i] - lr * g[i]; w[i] += v[i]; }
}

struct Layer { int in, out; float *W, *b, *gW, *gb, *vW, *vb; };

unsigned rng_state = 1;
float uniform() { rng_state = rng_state * 1664525u + 1013904223u; return ((rng_state >> 8) + 0.5f) / 16777216.0f; }
float normal() { return sqrtf(-2.0f * logf(uniform())) * cosf(6.2831853f * uniform()); }

void make_spirals(std::vector<float> &x, std::vector<int> &y) {
    x.resize(2 * N); y.resize(N);
    for (int k = 0; k < K; k++)
        for (int j = 0; j < PER; j++) {
            int i = k * PER + j;
            float u = uniform(), t = u * 3 * 3.14159265f + k * 2.0943951f + 0.3f * normal();
            x[2 * i] = u * sinf(t); x[2 * i + 1] = u * cosf(t); y[i] = k;
        }
}

float *dev(const std::vector<float> &h) {
    float *d;
    cudaMalloc(&d, h.size() * 4);
    cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
    return d;
}

Layer make_layer(int in, int out) {
    std::vector<float> w(in * out), z(in * out, 0.0f), zb(out, 0.0f);
    for (float &v : w) v = normal() * sqrtf(2.0f / in);
    return Layer{in, out, dev(w), dev(zb), dev(z), dev(zb), dev(z), dev(zb)};
}

int blocks(int n) { return (n + 255) / 256; }

int main() {
    std::vector<float> hx, hxt;
    std::vector<int> hy, hyt;
    make_spirals(hx, hy);
    make_spirals(hxt, hyt);
    float *X = dev(hx), *Xt = dev(hxt);
    int *Y, *Yt;
    CK(cudaMalloc(&Y, N * 4)); CK(cudaMalloc(&Yt, N * 4));
    cudaMemcpy(Y, hy.data(), N * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(Yt, hyt.data(), N * 4, cudaMemcpyHostToDevice);
    Layer L1 = make_layer(2, H), L2 = make_layer(H, H), L3 = make_layer(H, K);
    float *h1, *h2, *z, *dz, *dh1, *dh2, *loss;
    int *correct;
    CK(cudaMalloc(&h1, N * H * 4)); CK(cudaMalloc(&h2, N * H * 4)); CK(cudaMalloc(&z, N * K * 4));
    CK(cudaMalloc(&dz, N * K * 4)); CK(cudaMalloc(&dh1, N * H * 4)); CK(cudaMalloc(&dh2, N * H * 4));
    CK(cudaMallocManaged(&loss, 4)); CK(cudaMallocManaged(&correct, 4));

    auto forward = [&](const float *in) {
        matmul<false, false>(in, L1.W, h1, N, H, 2);     bias_relu<<<blocks(N * H), 256>>>(h1, L1.b, N, H, true);
        matmul<false, false>(h1, L2.W, h2, N, H, H);     bias_relu<<<blocks(N * H), 256>>>(h2, L2.b, N, H, true);
        matmul<false, false>(h2, L3.W, z, N, K, H);      bias_relu<<<blocks(N * K), 256>>>(z, L3.b, N, K, false);
    };
    auto evaluate = [&](const float *in, const int *labels) {
        forward(in);
        *loss = 0; *correct = 0;
        softmax_xent<<<blocks(N), 256>>>(z, labels, dz, N, loss, correct);
        cudaDeviceSynchronize();
    };
    auto update = [&](Layer &L) {
        sgd<<<blocks(L.in * L.out), 256>>>(L.W, L.vW, L.gW, L.in * L.out, 0.2f, 0.9f);
        sgd<<<blocks(L.out), 256>>>(L.b, L.vb, L.gb, L.out, 0.2f, 0.9f);
    };

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    float total_ms = 0;
    for (int it = 0; it <= 2000; it++) {
        cudaEventRecord(e0);
        forward(X);
        *loss = 0; *correct = 0;
        softmax_xent<<<blocks(N), 256>>>(z, Y, dz, N, loss, correct);
        matmul<true, false>(h2, dz, L3.gW, H, K, N);     col_sum<<<1, 256>>>(dz, L3.gb, N, K);
        matmul<false, true>(dz, L3.W, dh2, N, H, K);     relu_back<<<blocks(N * H), 256>>>(dh2, h2, N * H);
        matmul<true, false>(h1, dh2, L2.gW, H, H, N);    col_sum<<<1, 256>>>(dh2, L2.gb, N, H);
        matmul<false, true>(dh2, L2.W, dh1, N, H, H);    relu_back<<<blocks(N * H), 256>>>(dh1, h1, N * H);
        matmul<true, false>(X, dh1, L1.gW, 2, H, N);     col_sum<<<1, 256>>>(dh1, L1.gb, N, H);
        update(L1); update(L2); update(L3);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms;
        cudaEventElapsedTime(&ms, e0, e1);
        total_ms += ms;
        if (it % 400 == 0) {
            float tl = *loss;
            int tc = *correct;
            evaluate(Xt, Yt);
            printf("step %4d  train loss %.4f  train acc %5.1f%%  test acc %5.1f%%\n", it, tl, 100.0 * tc / N,
                   100.0 * *correct / N);
        }
    }
    CK(cudaGetLastError());
    printf("2001 steps, %.3f ms per step (forward + backward + update, %d points, 2-%d-%d-%d network)\n",
           total_ms / 2001, N, H, H, K);
}
```
- **L1–L7** Headers, error checking, and sizes: 3 classes, 128 hidden units, 2000 points per class, 16 × 16 GEMM tiles.
- **L9–L24** A tiled GEMM C = op(A)·op(B) for row-major matrices of any size (bounds-checked tile loads pad with zeros), with compile-time flags to read A or B transposed. `TA` reads A stored as (Kd × M); `TBm` reads B stored as (Nc × Kd).
- **L26–L29** A host helper that launches it with a 2-D grid covering C.
- **L31–L36** Bias (broadcast over rows) plus optional ReLU, in place.
- **L38–L51** Stable softmax per row, the cross-entropy gradient (the first exercise), plus the mean loss and the number of correct predictions accumulated with atomics (fine for a handful of scalars).
- **L53–L56** ReLU backward (the second exercise).
- **L58–L64** Bias gradient: the column sums of the incoming gradient, one thread per column.
- **L66–L69** SGD with momentum (the third exercise).
- **L71** A layer's parameters, their gradients and velocities, all on the device.
- **L73–L75** A host random generator: uniform from an LCG, normal by Box–Muller.
- **L77–L85** The spirals: point j of class k has radius u and angle 3πu + 2πk/3 plus Gaussian noise.
- **L87–L92** Copy a host vector to a new device array.
- **L94–L98** He initialisation for weights; biases, gradients and velocities start at zero.
- **L102–L117** Training and test sets, the three layers, and the activation and gradient buffers.
- **L119–L123** Forward: three GEMMs, each followed by bias and activation (no ReLU on the output scores).
- **L124–L129** Evaluation on another set: forward pass plus the loss kernel, then read the counters.
- **L130–L133** The optimiser step for one layer.
- **L138–L148** One training step: forward pass, softmax and loss gradient, then backpropagation layer by layer. Layer 3: dW₃ = h₂ᵀ·dz, db₃ = column sums of dz, dh₂ = dz·W₃ᵀ masked by ReLU; layer 2 the same with dh₂; layer 1 needs no gradient for its input. Then update all parameters.
- **L149–L153** Time each step with events (the event synchronisation also guarantees the managed counters are ready).
- **L154–L160** Every 400 steps, record the training metrics, evaluate on the test set and print.
- **L162–L164** Check for errors and report the average step time.

Output (Tesla T4):

```text
step    0  train loss 1.2207  train acc  36.7%  test acc  39.0%
step  400  train loss 0.0197  train acc  99.8%  test acc  99.6%
step  800  train loss 0.0096  train acc 100.0%  test acc  99.7%
step 1200  train loss 0.0067  train acc 100.0%  test acc  99.8%
step 1600  train loss 0.0053  train acc 100.0%  test acc  99.9%
step 2000  train loss 0.0045  train acc 100.0%  test acc  99.9%
2001 steps, 2.083 ms per step (forward + backward + update, 6000 points, 2-128-128-3 network)
```

**It learns.** From chance level (about 33%; 36.7% at initialisation) to 99.8% training accuracy in 400 steps, and 99.9% on 6000 points it never saw. A linear classifier can't separate spirals at all; the two hidden layers learn the curved boundaries. The loss keeps falling slowly after the accuracy saturates, as the network grows more confident.

**Cost.** Each step does about 0.6 GFLOP (three GEMMs forward, six backward), so 2.08 ms per step is roughly 0.3 TFLOP/s, a few percent of the T4's FP32 capability. The step is made of 23 kernel launches, several of them poorly shaped for a GPU: the weight-gradient GEMMs reduce over all 6000 points with only 128 × 128 (or 2 × 128, or 128 × 3) outputs, and the bias reductions use one thread per column looping over 6000 rows. That's typical of small networks, and it's exactly what profiling (Module 18) would show first.

**Extensions.** (1) Profile one step with Nsight Systems, or time each kernel with events, and find the most expensive kernel. (2) Implement split-K for the weight-gradient GEMMs and a block-parallel column sum. (3) Switch to mini-batches of 256 random points per step and compare the convergence in steps and in time. (4) Add a finite-difference gradient check for a few weights of each layer. (5) Capture the whole training step in a CUDA graph. (6) Replace SGD with Adam.
:::
