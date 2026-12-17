---
title: Streams, Events, Concurrency and CUDA Graphs
part: Part IV · Performance Engineering and Concurrency
focus: ★★★ Core
time: 10 h
summary: Keeping every engine of the GPU busy at once. Streams as ordered queues of work, and the legacy default stream's implicit synchronisation; asynchronous copies and why they need pinned host memory; overlapping transfers with computation by splitting work into chunks across streams, and a simple model that predicts the speed-up; events for timing, for cross-stream dependencies and for polling; host callbacks; stream priorities; concurrent kernels; and CUDA Graphs, which record a whole sequence of launches once and replay it with less CPU overhead. Project: a chunked copy–compute–copy pipeline that doubles throughput on the T4, plus a graph that replays 2000 small kernels.
---

A GPU has several engines that can work at the same time: the SMs running kernels, and one or more **copy engines** moving data over PCIe (the T4 reports 3). A program that copies in, computes, then copies out uses one at a time, and the other engines sit idle. **Streams** let you express which operations are independent, so the hardware can overlap them.

## 19.1 Streams and the default stream

A **stream** is a queue of operations (kernel launches, copies, memsets, event records) that execute **in order**; operations in **different** streams may run concurrently, in any order relative to each other.

```cpp
cudaStream_t s;
cudaStreamCreate(&s);
kernel<<<grid, block, 0, s>>>(args);              // 4th launch parameter = stream
cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, s);
cudaStreamSynchronize(s);                         // wait for everything in s
cudaStreamDestroy(s);
```

Work issued without a stream goes to the **default stream** (stream 0). In the default "legacy" mode it is special: it waits for all work in other (blocking) streams to finish before starting, and other streams wait for it. A single stray launch into stream 0 can therefore serialise an otherwise concurrent program. Two ways out:

- create streams with `cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)`, which don't synchronise with stream 0;
- compile with `--default-stream per-thread`, which gives each host thread its own ordinary default stream.

Kernels from different streams can also run **concurrently** when neither fills the GPU (for example many small kernels, or the tail of one overlapping the start of the next). Streams can have **priorities** (`cudaStreamCreateWithPriority`): pending blocks from a high-priority stream are scheduled first, useful for latency-sensitive work alongside bulk work.

:::quiz single
What is guaranteed about two kernels launched into the same stream?
- [x] The second starts only after the first has completed
- [ ] They run concurrently
- [ ] Their order is undefined
- [ ] They share shared memory
> A stream is an in-order queue.
:::

:::quiz multi
Which of these can silently serialise work meant to run concurrently in streams s1 and s2 (both created with plain `cudaStreamCreate`)?
- [x] A kernel launched without a stream argument between them
- [x] A synchronous `cudaMemcpy`
- [x] `cudaDeviceSynchronize()` inside the loop that issues the work
- [ ] Launching with 256 threads per block
> The legacy default stream synchronises with every blocking stream; synchronous calls block the host.
:::

## 19.2 Asynchronous copies and pinned memory

`cudaMemcpyAsync` returns immediately and performs the copy in the stream's order. It's only truly asynchronous if the host buffer is **pinned** (page-locked), allocated with `cudaMallocHost` / `cudaHostAlloc` or registered with `cudaHostRegister`. With ordinary pageable memory the driver must first copy into an internal pinned staging buffer, which makes the call behave synchronously with respect to the host, and the overlap disappears. Pinned memory is also faster (6.2 vs 4.5 GB/s on the T4 in Module 18) but is a limited resource: pinning gigabytes takes physical RAM away from the operating system.

:::quiz single
Why might `cudaMemcpyAsync` from a `std::vector`'s buffer fail to overlap with a kernel?
- [ ] Vectors can't be copied to the GPU
- [x] The buffer is pageable, so the driver stages it through pinned memory and the copy isn't truly asynchronous
- [ ] `cudaMemcpyAsync` only works with managed memory
- [ ] The vector must be resized first
> Pin it with `cudaHostRegister` or allocate with `cudaMallocHost`.
:::

## 19.3 Overlapping copies with compute

Split the data into **chunks**, and for each chunk issue copy-in, kernel, copy-out into one of several streams:

```text
stream 0:  [H2D c0][kernel c0][D2H c0]                [H2D c4]...
stream 1:          [H2D c1][kernel c1][D2H c1]
stream 2:                  [H2D c2][kernel c2][D2H c2]
stream 3:                          [H2D c3][kernel c3][D2H c3]
```

While chunk 1 is being copied in, chunk 0 computes; while chunk 2 copies in, chunk 1 computes and chunk 0 copies out. With separate copy engines for each direction, all three stages proceed at once. A simple model: with C chunks and stage times h (copy in), k (kernel) and d (copy out) for the **whole** data,

T ≈ (h + k + d) / C + (C − 1) · max(h, k, d) / C,

the first chunk's full latency plus the remaining chunks paced by the slowest stage. As C grows, T approaches max(h, k, d): the pipeline runs as fast as its bottleneck. In the project, h = 10.7, k = 5.2, d = 10.2 ms, so the best possible is about 10.7 ms against 26.1 ms serial. More chunks reduce the fill and drain time but add per-operation overhead; 4–16 chunks are typical.

:::exercise A chunked pipeline
Write `void pipeline(const float *h_in, float *h_out, float *d_in, float *d_out, int n, int chunks, cudaStream_t *st, int S)` that processes `n` elements in `chunks` pieces, chunk c going to stream `st[c % S]`, each piece doing copy-in, `scale<<<..., s>>>(d_in + off, d_out + off, len)` and copy-out. `n` need **not** be divisible by `chunks`: make the pieces `ceil(n / chunks)` long, with a shorter last piece. Synchronise all streams at the end.
```cuda starter
__global__ void scale(const float *in, float *out, int len) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < len) out[i] = 2.0f * in[i] + 1.0f;
}

void pipeline(const float *h_in, float *h_out, float *d_in, float *d_out, int n, int chunks,
              cudaStream_t *st, int S) {
    int cn = n / chunks;
    for (int c = 0; c < chunks; c++) {
        cudaStream_t s = st[c % S];
        int off = c * cn;
        cudaMemcpyAsync(d_in + off, h_in + off, cn * sizeof(float), cudaMemcpyHostToDevice, s);
        scale<<<(cn + 255) / 256, 256, 0, s>>>(d_in + off, d_out + off, cn);
        cudaMemcpyAsync(h_out + off, d_out + off, cn * sizeof(float), cudaMemcpyDeviceToHost, s);
    }
    for (int k = 0; k < S; k++) cudaStreamSynchronize(st[k]);
}
```
```cuda solution
__global__ void scale(const float *in, float *out, int len) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < len) out[i] = 2.0f * in[i] + 1.0f;
}

void pipeline(const float *h_in, float *h_out, float *d_in, float *d_out, int n, int chunks,
              cudaStream_t *st, int S) {
    int cn = (n + chunks - 1) / chunks;
    for (int c = 0; c < chunks; c++) {
        cudaStream_t s = st[c % S];
        int off = c * cn;
        if (off >= n) break;
        int len = n - off < cn ? n - off : cn;
        cudaMemcpyAsync(d_in + off, h_in + off, len * sizeof(float), cudaMemcpyHostToDevice, s);
        scale<<<(len + 255) / 256, 256, 0, s>>>(d_in + off, d_out + off, len);
        cudaMemcpyAsync(h_out + off, d_out + off, len * sizeof(float), cudaMemcpyDeviceToHost, s);
    }
    for (int k = 0; k < S; k++) cudaStreamSynchronize(st[k]);
}
```
```cuda tests
int main() {
    const int n = 10007, S = 3;
    float *h_in, *h_out, *d_in, *d_out;
    cudaMallocHost(&h_in, n * sizeof(float)); cudaMallocHost(&h_out, n * sizeof(float));
    cudaMalloc(&d_in, n * sizeof(float)); cudaMalloc(&d_out, n * sizeof(float));
    cudaStream_t st[S];
    for (int k = 0; k < S; k++) cudaStreamCreate(&st[k]);
    for (int chunks : {1, 4, 7, 16}) {
        for (int i = 0; i < n; i++) { h_in[i] = (float)(i % 97); h_out[i] = -1; }
        pipeline(h_in, h_out, d_in, d_out, n, chunks, st, S);
        int bad = 0;
        for (int i = 0; i < n; i++) bad += h_out[i] != 2.0f * (i % 97) + 1.0f;
        CHECK_INT(bad, 0);
    }
    CHECK_CUDA(cudaGetLastError());
    return CM_DONE();
}
```
- **L1–L4** The per-chunk kernel.
- **L8** Round the chunk length **up**, so `chunks` pieces cover all n elements. The starter rounded down, so for n = 10 007 and 4 chunks the last 3 elements were never processed.
- **L9–L12** Chunk c's offset and stream (round-robin). With rounding up, a late chunk can start at or past n (e.g. n = 10, chunks = 4 gives pieces of 3, 3, 3, 1), so stop there.
- **L13** The last piece may be shorter.
- **L14–L16** Copy in, compute, copy out, all in the same stream so they stay ordered for this chunk while other chunks' work overlaps.
- **L18** Wait for every stream before the host reads `h_out`.
:::

:::exercise Predict the pipeline
Write `double pipeline_ms(double h2d, double kern, double d2h, int chunks)` implementing the model of §19.3: the first chunk's full latency plus the remaining chunks paced by the slowest stage, where the arguments are the stage times for the **whole** data set.
```cuda starter
double pipeline_ms(double h2d, double kern, double d2h, int chunks) {
    double total = h2d + kern + d2h;
    return total / chunks + (chunks - 1) * total / chunks;
}
```
```cuda solution
#include <algorithm>

double pipeline_ms(double h2d, double kern, double d2h, int chunks) {
    double slowest = std::max(h2d, std::max(kern, d2h));
    return (h2d + kern + d2h) / chunks + (chunks - 1) * slowest / chunks;
}
```
```cuda tests
int main() {
    CHECK_DBL(pipeline_ms(10, 5, 10, 1), 25.0, 1e-12);                 // one chunk = serial
    CHECK_DBL(pipeline_ms(10, 5, 10, 5), 5.0 + 4 * 2.0, 1e-12);        // 13 ms
    CHECK_DBL(pipeline_ms(10.73, 5.16, 10.18, 16), 26.07 / 16 + 15 * 10.73 / 16, 1e-9);
    CHECK_DBL(pipeline_ms(1, 8, 1, 1000), 8.0, 0.01);                  // approaches the slowest stage
    return CM_DONE();
}
```
- **L1** `std::max`.
- **L4** The slowest stage sets the pace once the pipeline is full; the starter used the **sum** of the stages there, which just reproduces the serial time for any number of chunks.
- **L5** First chunk: all three stages for 1/C of the data. Then C − 1 more chunks, each taking the slowest stage's 1/C. For the project's measured stages the model predicts 11.7 ms; the T4 measured 13.1 ms, the difference being per-operation overheads the model ignores.
:::

## 19.4 Events

An **event** is a marker in a stream that completes when all work before it in that stream has completed. Uses:

- **timing**: `cudaEventElapsedTime(&ms, start, stop)` (Modules 3 and 18);
- **cross-stream dependencies**: `cudaEventRecord(e, s1); cudaStreamWaitEvent(s2, e);` makes everything later in s2 wait until s1 reaches e, without blocking the host. This is how you build a DAG of work across streams: for example, two independent kernels in s1 and s2, then a third in s1 that needs both;
- **host polling**: `cudaEventQuery(e)` returns `cudaSuccess` if done, `cudaErrorNotReady` otherwise, so the CPU can do useful work meanwhile; `cudaEventSynchronize(e)` blocks.

Create events with `cudaEventDisableTiming` when only used for dependencies; they're cheaper. **Host functions** (`cudaLaunchHostFunc(s, fn, data)`) run a CPU callback when the stream reaches that point, e.g. to hand a finished chunk to another thread; they must not call CUDA APIs.

:::quiz single
Kernel C in stream s1 needs the results of kernel B in stream s2. What's the right way to express it?
- [ ] `cudaDeviceSynchronize()` before launching C
- [x] Record an event in s2 after B, and `cudaStreamWaitEvent(s1, event)` before launching C
- [ ] Launch C in the default stream
- [ ] Put a `__syncthreads()` in C
> The dependency is enforced on the GPU; the host keeps issuing work.
:::

:::quiz multi
Which statements about `cudaEventQuery` are true?
- [x] It doesn't block the host
- [x] It returns `cudaErrorNotReady` while preceding work is still running
- [ ] It waits for the whole device
- [x] It lets the CPU overlap its own work with the GPU's
> Contrast `cudaEventSynchronize`, which blocks.
:::

## 19.5 CUDA Graphs

Every launch costs a few microseconds of CPU and driver work (2.4 µs on the T4, measured in Module 18). For workloads with many small kernels, such as the iterations of a solver or the layers of a small neural network, that overhead dominates. A **CUDA Graph** records a whole sequence of operations and their dependencies once; replaying it submits all of them with a single call that the driver has already validated and optimised.

The easiest way to build one is **stream capture**:

```cpp
cudaGraph_t graph;
cudaGraphExec_t exec;
cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
step1<<<g, b, 0, s>>>(...);                   // recorded, not executed
step2<<<g, b, 0, s>>>(...);
cudaMemcpyAsync(..., s);
cudaStreamEndCapture(s, &graph);
cudaGraphInstantiate(&exec, graph, 0);        // validate and optimise once
for (int it = 0; it < 1000; it++) cudaGraphLaunch(exec, s);   // replay cheaply
```

During capture, work is **not executed**, just recorded, so synchronous calls (`cudaMemcpy`, `cudaDeviceSynchronize`) are illegal inside it. Captures can span several streams if they're joined by events. Graphs can also be built explicitly node by node (`cudaGraphAddKernelNode` etc.), and an instantiated graph's parameters can be changed cheaply with `cudaGraphExecKernelNodeSetParams` or `cudaGraphExecUpdate`, as long as the topology stays the same. Frameworks such as PyTorch use graphs (`torch.cuda.CUDAGraph`) to remove launch overhead from inference.

:::quiz single
What happens to a kernel launched into a stream that's being captured?
- [ ] It runs immediately and is also recorded
- [x] It's recorded into the graph and doesn't run until the graph is launched
- [ ] It's an error
- [ ] It runs on the CPU
> Capture records; launch executes.
:::

:::quiz multi
When do CUDA Graphs help most?
- [x] Many short kernels whose launch overhead is comparable to their run time
- [x] The same sequence of operations repeated many times
- [ ] A single long-running kernel
- [ ] Code that changes its sequence of kernels on every iteration
> The benefit is amortised launch overhead.
:::

:::exercise Capture a graph
Write `cudaGraphExec_t make_graph(cudaStream_t s, float *a, int n, int steps)` that captures `steps` launches of `step<<<(n + 255) / 256, 256, 0, s>>>(a, n)` into a graph, instantiates it and returns the executable graph. Building the graph must **not** change `a`; each launch of the returned graph must apply the step `steps` times.
```cuda starter
__global__ void step(float *a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = a[i] + 1.0f;
}

cudaGraphExec_t make_graph(cudaStream_t s, float *a, int n, int steps) {
    cudaGraph_t g;
    cudaGraphExec_t e;
    for (int k = 0; k < steps; k++) step<<<(n + 255) / 256, 256, 0, s>>>(a, n);
    cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
    cudaStreamEndCapture(s, &g);
    cudaGraphInstantiate(&e, g, 0);
    cudaGraphDestroy(g);
    return e;
}
```
```cuda solution
__global__ void step(float *a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = a[i] + 1.0f;
}

cudaGraphExec_t make_graph(cudaStream_t s, float *a, int n, int steps) {
    cudaGraph_t g;
    cudaGraphExec_t e;
    cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
    for (int k = 0; k < steps; k++) step<<<(n + 255) / 256, 256, 0, s>>>(a, n);
    cudaStreamEndCapture(s, &g);
    cudaGraphInstantiate(&e, g, 0);
    cudaGraphDestroy(g);
    return e;
}
```
```cuda tests
int main() {
    const int n = 1000;
    float *a;
    cudaMallocManaged(&a, n * sizeof(float));
    for (int i = 0; i < n; i++) a[i] = 0;
    cudaStream_t s;
    cudaStreamCreate(&s);
    cudaGraphExec_t e = make_graph(s, a, n, 5);
    CHECK_CUDA(cudaStreamSynchronize(s));
    CHECK_DBL(a[0], 0, 0);              // building the graph runs nothing
    CHECK_CUDA(cudaGraphLaunch(e, s));
    CHECK_CUDA(cudaGraphLaunch(e, s));
    CHECK_CUDA(cudaStreamSynchronize(s));
    CHECK_DBL(a[0], 10, 0);             // two launches x 5 steps
    CHECK_DBL(a[n - 1], 10, 0);
    cudaGraphExecDestroy(e);
    return CM_DONE();
}
```
- **L1–L4** The step kernel.
- **L9–L11** Begin capture **first**, then issue the launches into the captured stream, then end capture. Between begin and end, the launches are recorded, not run. The starter launched before beginning capture: the kernels ran immediately (changing `a` while building) and the captured graph was empty, so launching it did nothing.
- **L12** Instantiation validates and optimises the graph once.
- **L13** The template graph is no longer needed once instantiated; the executable graph is independent of it.
:::

## Module project: a copy–compute pipeline and a graph

**Goal.** Measure on the T4 what streams and graphs actually buy, in two experiments:

- **The pipeline.** Process 16 M floats (64 MiB each way) with a kernel doing 24 rounds of `sin`/`cos` per element. Time copy-in, kernel and copy-out separately when done serially, then run the same work as 16 chunks over 4 streams with pinned host buffers. Check that the result is identical.
- **The graph.** Launch a tiny kernel (4 blocks) 2000 times into a stream, then capture the same 2000 launches into a graph and replay it, and compare the time per kernel.

It's a GPU program: open it in the playground and press Run.

:::answer Full solution with line-by-line explanation
```cuda gpu
#include <cstdio>
#include <cmath>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)

__global__ void work(const float *in, float *out, int n, int iters) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = in[i];
    for (int k = 0; k < iters; k++) x = sinf(x) * 0.5f + cosf(x) * 0.5f;
    out[i] = x;
}

__global__ void tiny(float *a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = a[i] * 0.999f + 1.0f;
}

float elapsed(cudaEvent_t a, cudaEvent_t b) { float ms; cudaEventElapsedTime(&ms, a, b); return ms; }

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    printf("%s: %d copy engine(s), concurrent kernels %s\n", prop.name, prop.asyncEngineCount,
           prop.concurrentKernels ? "yes" : "no");

    const int n = 1 << 24, iters = 24, S = 4, C = 16, cn = n / C;
    const size_t bytes = (size_t)n * sizeof(float), cbytes = bytes / C;
    float *h_in, *h_out, *d_in, *d_out;
    CK(cudaMallocHost(&h_in, bytes));
    CK(cudaMallocHost(&h_out, bytes));
    CK(cudaMalloc(&d_in, bytes));
    CK(cudaMalloc(&d_out, bytes));
    for (int i = 0; i < n; i++) h_in[i] = (i % 1000) * 0.001f;
    cudaStream_t st[S];
    for (auto &s : st) CK(cudaStreamCreate(&s));
    cudaEvent_t e0, e1, e2, e3;
    for (auto *ev : {&e0, &e1, &e2, &e3}) CK(cudaEventCreate(ev));

    work<<<(n + 255) / 256, 256>>>(d_in, d_out, n, iters);
    CK(cudaDeviceSynchronize());

    cudaEventRecord(e0);
    cudaMemcpy(d_in, h_in, bytes, cudaMemcpyHostToDevice);
    cudaEventRecord(e1);
    work<<<(n + 255) / 256, 256>>>(d_in, d_out, n, iters);
    cudaEventRecord(e2);
    cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost);
    cudaEventRecord(e3);
    cudaEventSynchronize(e3);
    float serial = elapsed(e0, e3);
    printf("serial:    H2D %.2f + kernel %.2f + D2H %.2f = %.2f ms\n", elapsed(e0, e1), elapsed(e1, e2),
           elapsed(e2, e3), serial);
    float ref = h_out[12345];

    for (int i = 0; i < n; i++) h_out[i] = 0;
    cudaEventRecord(e0);
    for (int c = 0; c < C; c++) {
        cudaStream_t s = st[c % S];
        size_t off = (size_t)c * cn;
        cudaMemcpyAsync(d_in + off, h_in + off, cbytes, cudaMemcpyHostToDevice, s);
        work<<<(cn + 255) / 256, 256, 0, s>>>(d_in + off, d_out + off, cn, iters);
        cudaMemcpyAsync(h_out + off, d_out + off, cbytes, cudaMemcpyDeviceToHost, s);
    }
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    CK(cudaGetLastError());
    float pipe = elapsed(e0, e1);
    printf("pipelined: %d chunks on %d streams = %.2f ms (%.2fx), result %s\n", C, S, pipe, serial / pipe,
           h_out[12345] == ref ? "matches" : "DIFFERS");

    const int K = 2000, m = 1024;
    float *a;
    CK(cudaMalloc(&a, m * sizeof(float)));
    cudaMemset(a, 0, m * sizeof(float));
    cudaStream_t s = st[0];
    for (int k = 0; k < 100; k++) tiny<<<4, 256, 0, s>>>(a, m);
    cudaEventRecord(e0, s);
    for (int k = 0; k < K; k++) tiny<<<4, 256, 0, s>>>(a, m);
    cudaEventRecord(e1, s);
    cudaEventSynchronize(e1);
    float plain = elapsed(e0, e1);

    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (int k = 0; k < K; k++) tiny<<<4, 256, 0, s>>>(a, m);
    CK(cudaStreamEndCapture(s, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaGraphLaunch(ge, s));
    cudaEventRecord(e0, s);
    CK(cudaGraphLaunch(ge, s));
    cudaEventRecord(e1, s);
    cudaEventSynchronize(e1);
    float graph = elapsed(e0, e1);
    printf("%d tiny kernels: stream %.2f us each, graph %.2f us each (%.2fx)\n", K, plain * 1000 / K,
           graph * 1000 / K, plain / graph);
    CK(cudaGetLastError());
}
```
- **L1–L4** Headers and the error-checking macro.
- **L6–L12** The work kernel: 24 dependent `sinf`/`cosf` rounds per element, enough computation to be comparable with the copies.
- **L14–L17** The tiny kernel for the launch-overhead test.
- **L19** Elapsed time between two events.
- **L22–L26** Unbuffered output; report the number of copy engines and whether concurrent kernels are supported.
- **L28–L35** 16 M elements, 4 streams, 16 chunks. Host buffers are **pinned** (`cudaMallocHost`), required for overlap.
- **L36–L39** Create the streams and events.
- **L41–L42** Warm-up launch.
- **L44–L55** Serial baseline in the default stream, with events between the stages so each can be timed; keep one output value as a reference.
- **L57–L71** The pipeline: clear the output, then for each chunk issue copy-in, kernel and copy-out into stream `c % 4`. The final event is recorded in the legacy default stream, which waits for all the blocking streams, so `e0 → e1` spans all the work. Check one element against the serial result.
- **L73–L83** 2000 tiny launches in one stream after 100 warm-up launches, timed with events in that stream.
- **L85–L96** Capture the same 2000 launches into a graph, instantiate it, launch once to warm up, then time one replay.
- **L97–L99** Report and check for errors.

Output (Tesla T4):

```text
Tesla T4: 3 copy engine(s), concurrent kernels yes
serial:    H2D 10.73 + kernel 5.16 + D2H 10.18 = 26.07 ms
pipelined: 16 chunks on 4 streams = 13.06 ms (2.00x), result matches
2000 tiny kernels: stream 2.44 us each, graph 1.90 us each (1.28x)
```

The pipeline halves the time. Copy-in and copy-out now run concurrently on separate copy engines, and the kernel hides underneath them. 13.06 ms is close to the 10.73 ms floor set by the slowest stage (the model in §19.3 predicts 11.7 ms). Further gains would need faster transfers, not faster kernels: here, optimising the kernel would change nothing. That's the general lesson of pipelines, as of rooflines: find the bottleneck stage.

The graph removes about 0.5 µs per launch (22%). The rest of the 1.9 µs is the GPU's own time to start, run and retire each dependent kernel, which no host-side trick can remove; fusing the 2000 steps into one kernel would. Graphs help most when the CPU is the bottleneck, for example when it's also busy or the launches have many parameters, and they also enable multi-stream dependency graphs that are replayed as a unit.

**Extensions.** (1) Vary the number of chunks (1, 2, 4, 8, 32, 64) and plot time against the model. (2) Replace pinned buffers with `std::vector` and watch the overlap disappear. (3) Put the pipeline's 48 operations into a graph. (4) Run two independent small kernels in two streams and use an event so a third kernel waits for both.
:::
