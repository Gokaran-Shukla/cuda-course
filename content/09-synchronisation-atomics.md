---
title: Synchronisation, Atomics and the Memory Model
part: Part II · The GPU Execution and Memory Model ★
focus: ★★★ Core
time: 12 h
summary: Coordinating thousands of threads correctly. Data races and why they are undefined behaviour; the levels of synchronisation CUDA offers (kernel boundaries, block barriers, warp synchronisation, atomics, fences); the atomic functions, their scopes, costs and contention; compare-and-swap loops for any atomic operation (float maximum, saturating add); stream compaction with an atomic cursor; the CUDA memory model, memory fences and the last-block pattern; libcu++'s cuda::atomic_ref; and why locks on a GPU are dangerous. Project: a lock-free GPU hash table with open addressing, used to count k-mers in a DNA sequence.
---

Threads that only read shared data, or write disjoint outputs, need no coordination. As soon as two threads may write the same location, or one writes what another reads, you need synchronisation, or the program has a **data race**. In CUDA, as in C++, a data race is undefined behaviour: not just "an unpredictable value", but permission for the compiler and hardware to do anything. This module covers every tool CUDA provides to avoid races, and what each one costs.

## 9.1 Levels of synchronisation

| Mechanism | Coordinates | Cost |
|---|---|---|
| kernel boundary (end of one launch, start of the next on the same stream) | the whole grid | microseconds (a launch) |
| `__syncthreads()` | one block | tens of cycles |
| `__syncwarp()`, warp primitives | one warp | a few cycles |
| atomic operations | individual memory words, any threads | ~ L2 latency, serialised under contention |
| memory fences (`__threadfence()`) | ordering of one thread's writes as seen by others | a few hundred cycles |

There is **no barrier across blocks inside an ordinary kernel**. Blocks may not even run at the same time, so a block that spins waiting for another can deadlock. When a computation needs all blocks to finish a phase before the next begins, split it into two kernels, or use a cooperative launch (Module 22).

:::quiz single
Phase 2 of an algorithm needs every block's phase-1 results. What is the standard way to synchronise?
- [ ] `__syncthreads()` between the phases
- [x] Run phase 1 and phase 2 as two separate kernel launches
- [ ] A `while` loop in which each block waits for a global flag
- [ ] `__threadfence()`
> The launch boundary is a grid-wide barrier. Spinning on a flag can deadlock if the block you wait for isn't resident.
:::

:::quiz multi
Which of these are data races?
- [x] Two threads executing `counter++` on the same global variable
- [x] One thread writing `s[0]` while another reads `s[0]` with no barrier between them
- [ ] Each thread writing `out[i]` for its own unique `i`
- [ ] All threads reading the same constant
> Concurrent accesses to the same location race only if at least one is a non-atomic write.
:::

## 9.2 Atomic operations

An **atomic** read-modify-write happens as one indivisible step: no other thread can observe or modify the word in between. CUDA provides:

| Function | Effect (returns the **old** value) | Types |
|---|---|---|
| `atomicAdd(p, v)` | `*p += v` | int, unsigned, unsigned long long, float, double (CC ≥ 6.0), half2, … |
| `atomicSub(p, v)` | `*p -= v` | int, unsigned |
| `atomicMin`, `atomicMax` | `*p = min/max(*p, v)` | integer types |
| `atomicExch(p, v)` | `*p = v` | int, unsigned, unsigned long long, float |
| `atomicCAS(p, cmp, v)` | `if (*p == cmp) *p = v` | int, unsigned, unsigned long long, unsigned short |
| `atomicAnd`, `atomicOr`, `atomicXor` | bitwise | integer types |
| `atomicInc(p, lim)`, `atomicDec` | wrap-around counters | unsigned |

Variants with `_block` (atomic only with respect to the block, cheaper) and `_system` (atomic with respect to the CPU and other GPUs too, for managed or mapped memory) change the **scope**.

Performance:

- Atomics on global memory are performed in the L2 cache. Uncontended, they cost about as much as a load.
- **Contention** serialises them: a million threads incrementing one counter queue up at that address. Reduce contention by aggregating first (per warp, per block in shared memory) and issuing one atomic per group.
- `atomicAdd` on floats is **non-deterministic**: the order of additions varies between runs, so the rounding does too. For reproducible results, use a deterministic reduction (Module 12).

:::quiz single
What does `int old = atomicAdd(&c, 1);` return?
- [ ] The new value of `c`
- [x] The value `c` had just before this thread's addition
- [ ] 1
- [ ] Nothing useful; it must be ignored
> Because each thread gets a distinct old value, atomicAdd hands out unique slots or tickets.
:::

:::quiz multi
How can you reduce the cost of a heavily contended global atomic counter?
- [x] Count per block in shared memory, then add each block's total once
- [x] Combine the warp's increments first, e.g. with `__popc(__ballot_sync(...))`
- [ ] Use `atomicAdd_system` instead
- [ ] Add `__threadfence()` after each atomic
> Wider scope makes atomics more expensive, not cheaper.
:::

:::exercise Stream compaction with an atomic cursor
Write `__global__ void keep_positive(const int *in, int n, int *out, int *count)` that copies every element of `in` that is `> 0` into `out`, using `atomicAdd(count, 1)` to obtain each element's output slot. The **order** of the output doesn't matter (the test sorts it), but no element may be lost or duplicated. `*count` starts at 0 and must end as the number of kept elements.
```cuda starter
__global__ void keep_positive(const int *in, int n, int *out, int *count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && in[i] > 0) {
        atomicAdd(count, 1);
        out[*count] = in[i];
    }
}
```
```cuda solution
__global__ void keep_positive(const int *in, int n, int *out, int *count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && in[i] > 0) {
        int slot = atomicAdd(count, 1);
        out[slot] = in[i];
    }
}
```
```cuda tests
#include <algorithm>
#include <vector>
int main() {
    const int n = 5000;
    int *in, *out, *count;
    cudaMallocManaged(&in, n * sizeof(int));
    cudaMallocManaged(&out, n * sizeof(int));
    cudaMallocManaged(&count, sizeof(int));
    std::vector<int> want;
    for (int i = 0; i < n; i++) {
        in[i] = (i * 37) % 101 - 50;
        if (in[i] > 0) want.push_back(in[i]);
    }
    *count = 0;
    keep_positive<<<(n + 255) / 256, 256>>>(in, n, out, count);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_INT(*count, (int)want.size());
    std::vector<int> got(out, out + *count);
    std::sort(got.begin(), got.end());
    std::sort(want.begin(), want.end());
    CHECK(got == want);
    cudaFree(in); cudaFree(out); cudaFree(count);
    return CM_DONE();
}
```
- **L3** Only qualifying elements take a slot.
- **L4** `atomicAdd` returns the counter's old value and increments it in one indivisible step, so every thread gets a **distinct** slot. The starter incremented atomically but then **re-read** `*count` to choose its slot. By then other threads may have incremented it too, so several threads write the same slot while others stay empty, and even alone it writes one slot too far. The value returned by the atomic is the only one that belongs to this thread.
- **L5** Write to the reserved slot. The output order depends on scheduling and changes from run to run; when order matters, use a prefix sum instead (Module 13), which is also faster for large inputs because it has no contended counter.
:::

## 9.3 Compare-and-swap: any atomic operation

`atomicCAS(p, expected, desired)` writes `desired` only if `*p` still equals `expected`, and always returns the value it found. With it you can build **any** atomic read-modify-write as a loop:

```cuda norun
__device__ float atomic_op(float *p, float v) {
    int *ip = (int *)p;                            // CAS works on integer bit patterns
    int old = *ip, assumed;
    do {
        assumed = old;
        float result = f(__int_as_float(assumed), v); // compute the new value from what we saw
        old = atomicCAS(ip, assumed, __float_as_int(result));
    } while (old != assumed);                       // someone else changed it first: retry
    return __int_as_float(old);
}
```

If another thread changed the value between the read and the CAS, the CAS fails (returns something other than `assumed`), and the loop retries with the fresh value. Under heavy contention these loops retry a lot; keep the computation inside them cheap.

For floats there's a well-known shortcut for maximum: non-negative IEEE floats order like their bit patterns as signed integers, and negative floats order in reverse as unsigned integers. So `atomicMax((int*)p, __float_as_int(v))` works when all values are ≥ 0 (as in Module 4's comparison kernel), and a sign-split version handles everything.

:::quiz single
In a CAS loop, why can `atomicCAS` return a value different from `assumed`?
- [ ] The hardware failed
- [x] Another thread modified the location after we read it, so our update was not applied
- [ ] The types don't match
- [ ] CAS always returns the new value
> The loop then retries with the value it just received.
:::

:::quiz multi
Which statements about CAS loops are true?
- [x] They can implement atomic operations the hardware lacks, such as float max or multiply
- [x] Under contention, threads may retry many times
- [x] They work on bit patterns, so floats are reinterpreted with `__float_as_int`
- [ ] They are always faster than native atomics
> Prefer native atomics when they exist.
:::

:::exercise Atomic maximum for any float
Write `__device__ float atomic_max_float(float *addr, float v)` with a CAS loop, correct for negative values, NaN-free inputs and infinities, returning the old value. Then the kernel `max_k(const float *x, int n, float *result)` that applies it to every element.
```cuda starter
__device__ float atomic_max_float(float *addr, float v) {
    return __int_as_float(atomicMax((int *)addr, __float_as_int(v)));
}

__global__ void max_k(const float *x, int n, float *result) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomic_max_float(result, x[i]);
}
```
```cuda solution
__device__ float atomic_max_float(float *addr, float v) {
    int *ip = (int *)addr;
    int old = *ip, assumed;
    do {
        assumed = old;
        if (__int_as_float(assumed) >= v) break;
        old = atomicCAS(ip, assumed, __float_as_int(v));
    } while (old != assumed);
    return __int_as_float(old);
}

__global__ void max_k(const float *x, int n, float *result) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomic_max_float(result, x[i]);
}
```
```cuda tests
int main() {
    const int n = 3000;
    float *x, *r;
    cudaMallocManaged(&x, n * sizeof(float));
    cudaMallocManaged(&r, sizeof(float));
    for (int i = 0; i < n; i++) x[i] = -1000.0f - i;          // all negative
    *r = -INFINITY;
    max_k<<<(n + 255) / 256, 256>>>(x, n, r);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_DBL(*r, -1000.0, 0);
    x[1234] = 3.5f;
    *r = -INFINITY;
    max_k<<<(n + 255) / 256, 256>>>(x, n, r);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_DBL(*r, 3.5, 0);
    cudaFree(x); cudaFree(r);
    return CM_DONE();
}
```
- **L2–L3** Work on the integer view of the float and read the current value.
- **L5** Remember what we saw.
- **L6** If the stored value is already at least `v`, there's nothing to do: leave without writing. This early exit also makes the loop cheap when most values are smaller than the current maximum, which is the common case.
- **L7–L8** Try to install `v`; if another thread got there first, `old` differs from `assumed` and we retry with the new value, which might now be large enough to stop.
- **L9** Return the value before our update, like every atomic.
- The starter's integer `atomicMax` trick is wrong for negative floats: their bit patterns compare in **reverse** order as signed integers, so −1000 loses to −3999.
:::

:::exercise A saturating counter
Write `__device__ unsigned atomic_add_sat(unsigned *p, unsigned v, unsigned cap)`, which adds `v` to `*p` but never lets it exceed `cap` (it clamps at `cap`), and returns the old value. Use a CAS loop. Avoid overflow when computing `old + v`.
```cuda starter
__device__ unsigned atomic_add_sat(unsigned *p, unsigned v, unsigned cap) {
    unsigned old = atomicAdd(p, v);
    if (old + v > cap) *p = cap;
    return old;
}
```
```cuda solution
__device__ unsigned atomic_add_sat(unsigned *p, unsigned v, unsigned cap) {
    unsigned old = *p, assumed;
    do {
        assumed = old;
        unsigned next = (assumed >= cap || v > cap - assumed) ? cap : assumed + v;
        if (next == assumed) break;
        old = atomicCAS(p, assumed, next);
    } while (old != assumed);
    return old;
}
```
```cuda tests
__global__ void add_many(unsigned *p, unsigned v, unsigned cap, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomic_add_sat(p, v, cap);
}
int main() {
    unsigned *p;
    cudaMallocManaged(&p, sizeof(unsigned));
    *p = 0;
    add_many<<<4, 256>>>(p, 3, 1000000, 1000);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_INT(*p, 3000u);
    *p = 0;
    add_many<<<4, 256>>>(p, 7, 5000, 1000);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_INT(*p, 5000u);                        // clamped, not 7000
    *p = 4294967290u;
    add_many<<<1, 32>>>(p, 100, 4294967295u, 32);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_INT(*p, 4294967295u);                  // no wrap-around
    cudaFree(p);
    return CM_DONE();
}
```
- **L2** Read the current value once; the loop refreshes it after every failed CAS.
- **L5** Compute the saturated sum **without overflowing**: `v > cap − assumed` is the overflow-free form of `assumed + v > cap`.
- **L6** Already at the cap: nothing to write.
- **L7–L8** Install the new value only if nobody changed the counter meanwhile; otherwise retry.
- The starter's add-then-fix was not atomic as a whole: between `atomicAdd` and the clamping store, other threads could add more, and its plain `*p = cap` could overwrite their updates. It also wrapped around near 2³².
:::

## 9.4 The memory model and fences

GPU memory is **weakly ordered**. Without synchronisation, writes by one thread may become visible to other threads in a different order than they were issued, and caches (L1 is per SM and not coherent) may serve stale values. Atomics guarantee that the single word they touch is updated indivisibly, but they don't order *other* memory accesses.

**Fences** order a thread's memory operations:

- `__threadfence_block()`: all writes before it are visible to the **block** before any write after it.
- `__threadfence()`: the same, for **the whole device**.
- `__threadfence_system()`: the same, including the host and peer GPUs.

The classic use is the **last-block pattern**: each block writes a partial result, executes `__threadfence()` so the result is visible device-wide, then increments a counter atomically. The block that sees the final count knows that all the others' results are visible, and finishes the job, all in one kernel:

```cuda
#include <cstdio>

__device__ unsigned blocks_done = 0;

__global__ void sum_last_block(const float *x, int n, float *partial, float *total) {
    __shared__ float s[256];
    __shared__ bool am_last;
    float v = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) v += x[i];
    s[threadIdx.x] = v;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k /= 2) {
        if (threadIdx.x < k) s[threadIdx.x] += s[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        partial[blockIdx.x] = s[0];
        __threadfence();                                        // make the partial visible device-wide
        unsigned ticket = atomicInc(&blocks_done, gridDim.x);   // wraps to 0 after the last block
        am_last = (ticket == gridDim.x - 1);
    }
    __syncthreads();
    if (am_last && threadIdx.x == 0) {                          // every other partial is now visible
        float t = 0;
        for (int b = 0; b < gridDim.x; b++) t += ((volatile float *)partial)[b];
        *total = t;
    }
}

int main() {
    const int n = 1 << 20, blocks = 64;
    float *x, *partial, *total;
    cudaMallocManaged(&x, n * sizeof(float));
    cudaMallocManaged(&partial, blocks * sizeof(float));
    cudaMallocManaged(&total, sizeof(float));
    for (int i = 0; i < n; i++) x[i] = 1.0f;
    sum_last_block<<<blocks, 256>>>(x, n, partial, total);
    cudaDeviceSynchronize();
    printf("total = %.0f (expected %d)\n", *total, n);
    cudaFree(x); cudaFree(partial); cudaFree(total);
}
```

Two details: the `volatile` read forces the last block to read `partial` from memory rather than from a stale cached copy, and `atomicInc` wrapping to 0 resets the counter for the next launch.

Modern CUDA also offers C++-style atomics with explicit ordering and scope in **libcu++**: `cuda::atomic_ref<int, cuda::thread_scope_device> a(x); a.fetch_add(1, cuda::memory_order_release);`. They express the same guarantees more precisely than fences plus `volatile`, and are the recommended style for new code.

:::quiz single
In the last-block pattern, what does the `__threadfence()` before the atomic ticket guarantee?
- [ ] That all blocks have finished
- [x] That this block's partial result is visible to the whole device before its ticket is counted
- [ ] That the atomic is faster
- [ ] That blocks run in order
> Without it, the last block could count every ticket yet still read a partial that isn't visible yet.
:::

:::quiz multi
Which statements about the CUDA memory model are true?
- [x] Writes by one thread may be observed in a different order by threads on other SMs
- [x] L1 caches of different SMs are not kept coherent for ordinary loads and stores
- [x] Fences order a thread's own memory operations; they don't wait for other threads
- [ ] `__threadfence()` is a grid-wide barrier
> A fence is not a barrier: no thread waits for any other.
:::

:::exercise The last block finishes the job
Each block of `block_max` computes the maximum of its slice into `partial[blockIdx.x]`. The block that finishes **last** must then compute the overall maximum from `partial` into `*result`, and reset the counter to 0 for the next launch. The starter's test for "am I last?" is wrong, so no block ever finishes the job. Fix it.
```cuda starter
#include <climits>

__device__ unsigned done_count = 0;

__global__ void block_max(const int *x, int n, int *partial, int *result) {
    __shared__ int s[128];
    __shared__ bool last;
    int v = INT_MIN;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) v = max(v, x[i]);
    s[threadIdx.x] = v;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k /= 2) {
        if (threadIdx.x < k) s[threadIdx.x] = max(s[threadIdx.x], s[threadIdx.x + k]);
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        partial[blockIdx.x] = s[0];
        __threadfence();
        unsigned ticket = atomicAdd(&done_count, 1u);
        last = (ticket == gridDim.x);
    }
    __syncthreads();
    if (last && threadIdx.x == 0) {
        int m = INT_MIN;
        for (int b = 0; b < gridDim.x; b++) m = max(m, ((volatile int *)partial)[b]);
        *result = m;
    }
}
```
```cuda solution
#include <climits>

__device__ unsigned done_count = 0;

__global__ void block_max(const int *x, int n, int *partial, int *result) {
    __shared__ int s[128];
    __shared__ bool last;
    int v = INT_MIN;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) v = max(v, x[i]);
    s[threadIdx.x] = v;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k /= 2) {
        if (threadIdx.x < k) s[threadIdx.x] = max(s[threadIdx.x], s[threadIdx.x + k]);
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        partial[blockIdx.x] = s[0];
        __threadfence();
        unsigned ticket = atomicAdd(&done_count, 1u);
        last = (ticket == gridDim.x - 1);
    }
    __syncthreads();
    if (last && threadIdx.x == 0) {
        int m = INT_MIN;
        for (int b = 0; b < gridDim.x; b++) m = max(m, ((volatile int *)partial)[b]);
        *result = m;
        done_count = 0;
    }
}
```
```cuda tests
#include <climits>
int main() {
    const int n = 100000, blocks = 20;
    int *x, *partial, *result;
    cudaMallocManaged(&x, n * sizeof(int));
    cudaMallocManaged(&partial, blocks * sizeof(int));
    cudaMallocManaged(&result, sizeof(int));
    for (int i = 0; i < n; i++) x[i] = (i * 7919) % 99991 - 50000;
    *result = 0;
    block_max<<<blocks, 128>>>(x, n, partial, result);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_INT(*result, 49990);
    x[777] = 1234567;
    *result = 0;
    block_max<<<blocks, 128>>>(x, n, partial, result);   // second launch: the counter must have been reset
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_INT(*result, 1234567);
    cudaFree(x); cudaFree(partial); cudaFree(result);
    return CM_DONE();
}
```
- **L3** A device-global counter, initialised once when the program loads.
- **L8–L15** Each block reduces its grid-stride slice, first per thread, then in a shared-memory tree.
- **L16–L21** Thread 0 publishes the block's maximum, fences, and takes a ticket. Tickets run from 0 to `gridDim.x − 1`, so the last block's ticket is `gridDim.x − 1`. The starter compared with `gridDim.x`, a ticket nobody ever gets.
- **L22** Broadcast the decision to the whole block through shared memory.
- **L23–L27** The last block reads all partials (`volatile`, so they come from memory) and writes the result.
- **L28** Reset the counter so the next launch starts from 0. The starter's counter would have kept counting, breaking every later launch. (Alternatively, `atomicInc(&c, gridDim.x − 1)` wraps around by itself.)
:::

## 9.5 Locks, and why to avoid them

A mutex can be built from `atomicCAS` (acquire: spin until `atomicCAS(&lock, 0, 1) == 0`; release: `atomicExch(&lock, 0)` after a fence). On a GPU this is dangerous:

- **Deadlock within a warp** (before Volta): if lane 0 acquires the lock while lane 1 spins, the warp may keep executing the spinning path forever and never let lane 0 release. Volta's independent thread scheduling fixes the guarantee of progress, but code relying on it doesn't run correctly on older GPUs.
- **Deadlock across blocks**: a block spinning on a lock held by a block that isn't resident waits forever.
- **Serialisation**: thousands of threads queueing for one lock turn a massively parallel machine into a sequential one.

Prefer lock-free designs: atomics on the data itself (as in the hash table below), privatisation plus merging (§8.5), or restructuring the algorithm so each output has exactly one writer.

:::quiz single
Why are spin locks especially risky on GPUs?
- [ ] GPUs don't support atomics
- [x] The thread holding the lock may never get to run while others spin, causing deadlock, and contention serialises thousands of threads
- [ ] Locks use too much shared memory
- [ ] `atomicCAS` is not available on global memory
> Lock-free designs avoid both problems.
:::

:::quiz multi
Which alternatives avoid locks?
- [x] Atomic operations directly on the data
- [x] Per-block private results merged afterwards
- [x] Restructuring so every output element has a single writer
- [ ] Adding more `__syncthreads()` calls
> `__syncthreads()` only coordinates threads of one block.
:::

:::exercise Claim a slot in a hash table
Write `__device__ bool insert(unsigned *keys, int capacity, unsigned key)` for an open-addressing hash set. Slots hold `EMPTY = 0xFFFFFFFF` when free. Start at slot `hash(key) % capacity`, and on a collision probe linearly (`slot + 1`, wrapping around). Use `atomicCAS(&keys[slot], EMPTY, key)` to claim a free slot. If the CAS finds the key already present, return false (it was a duplicate); return true if this call inserted it. Assume the table never fills up.
```cuda starter
constexpr unsigned EMPTY = 0xFFFFFFFFu;

__host__ __device__ unsigned hash(unsigned k) {
    k ^= k >> 16; k *= 0x7feb352dU; k ^= k >> 15; k *= 0x846ca68bU; k ^= k >> 16;
    return k;
}

__device__ bool insert(unsigned *keys, int capacity, unsigned key) {
    unsigned slot = hash(key) % capacity;
    if (keys[slot] == EMPTY) { keys[slot] = key; return true; }
    return false;
}

__global__ void insert_all(unsigned *keys, int capacity, const unsigned *in, int n, int *inserted) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && insert(keys, capacity, in[i])) atomicAdd(inserted, 1);
}
```
```cuda solution
constexpr unsigned EMPTY = 0xFFFFFFFFu;

__host__ __device__ unsigned hash(unsigned k) {
    k ^= k >> 16; k *= 0x7feb352dU; k ^= k >> 15; k *= 0x846ca68bU; k ^= k >> 16;
    return k;
}

__device__ bool insert(unsigned *keys, int capacity, unsigned key) {
    unsigned slot = hash(key) % capacity;
    while (true) {
        unsigned prev = atomicCAS(&keys[slot], EMPTY, key);
        if (prev == EMPTY) return true;
        if (prev == key) return false;
        slot = (slot + 1) % capacity;
    }
}

__global__ void insert_all(unsigned *keys, int capacity, const unsigned *in, int n, int *inserted) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && insert(keys, capacity, in[i])) atomicAdd(inserted, 1);
}
```
```cuda tests
#include <set>
int main() {
    const int n = 20000, cap = 32768;
    unsigned *keys, *in;
    int *inserted;
    cudaMallocManaged(&keys, cap * sizeof(unsigned));
    cudaMallocManaged(&in, n * sizeof(unsigned));
    cudaMallocManaged(&inserted, sizeof(int));
    std::set<unsigned> distinct;
    for (int i = 0; i < n; i++) { in[i] = (unsigned)(i * 2654435761u) % 15000u; distinct.insert(in[i]); }
    for (int i = 0; i < cap; i++) keys[i] = EMPTY;
    *inserted = 0;
    insert_all<<<(n + 255) / 256, 256>>>(keys, cap, in, n, inserted);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_INT(*inserted, (int)distinct.size());
    std::multiset<unsigned> stored;
    for (int i = 0; i < cap; i++) if (keys[i] != EMPTY) stored.insert(keys[i]);
    CHECK_INT((int)stored.size(), (int)distinct.size());     // no duplicates stored
    bool all = true;
    for (unsigned k : distinct) all &= stored.count(k) == 1;
    CHECK(all);
    cudaFree(keys); cudaFree(in); cudaFree(inserted);
    return CM_DONE();
}
```
- **L1** The sentinel for a free slot (so the key 0xFFFFFFFF itself can't be stored).
- **L3–L6** A cheap integer mixing hash (from the "lowbias32" family) that spreads nearby keys across the table.
- **L9** The home slot.
- **L10–L15** Probe until done. A single `atomicCAS` both tests and claims a slot: if it returns `EMPTY`, the slot is now ours (insert succeeded). If it returns our own key, another thread (or an earlier call) already inserted it (duplicate). Anything else means a different key lives there, so move to the next slot. The starter tested and wrote in two separate steps, so two threads with the same key could both see an empty slot and both "insert", and it gave up on any collision.
:::

## Module project: a lock-free k-mer counter

**Goal.** Count how often each substring of length k (a **k-mer**) occurs in a DNA sequence, a core step of genome assembly, using a GPU hash table that maps keys to counts. It has four parts:

- encode each k-mer of a sequence over {A, C, G, T} into a 2-bit-per-base integer key (k ≤ 15 fits in 32 bits, minus the sentinel);
- a hash **map** with two arrays, `keys` and `counts`. Inserting claims a slot with `atomicCAS` exactly as in the last exercise, then increments `counts[slot]` with `atomicAdd`, so threads that find the same k-mer share a slot without any lock;
- a lookup kernel, and statistics: distinct k-mers, the most frequent ones, the average probe length;
- verification against `std::unordered_map` on the CPU.

:::answer Full solution with line-by-line explanation
```cuda
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <algorithm>
#include <unordered_map>

constexpr unsigned EMPTY = 0xFFFFFFFFu;

__host__ __device__ unsigned mix(unsigned k) {
    k ^= k >> 16; k *= 0x7feb352dU; k ^= k >> 15; k *= 0x846ca68bU; k ^= k >> 16;
    return k;
}

__host__ __device__ int base_code(char c) {
    return c == 'A' ? 0 : c == 'C' ? 1 : c == 'G' ? 2 : 3;
}

__host__ __device__ unsigned encode(const char *s, int k) {
    unsigned key = 0;
    for (int j = 0; j < k; j++) key = (key << 2) | base_code(s[j]);
    return key;
}

__global__ void count_kmers(const char *seq, int len, int k, unsigned *keys, unsigned *counts,
                            int capacity, unsigned long long *probes) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i > len - k) return;
    unsigned key = encode(seq + i, k);
    unsigned slot = mix(key) % capacity;
    unsigned steps = 1;
    while (true) {
        unsigned prev = atomicCAS(&keys[slot], EMPTY, key);
        if (prev == EMPTY || prev == key) {
            atomicAdd(&counts[slot], 1u);
            break;
        }
        slot = (slot + 1) % capacity;
        steps++;
    }
    atomicAdd(probes, (unsigned long long)steps);
}

__global__ void lookup(const unsigned *keys, const unsigned *counts, int capacity,
                       const unsigned *queries, int nq, unsigned *result) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nq) return;
    unsigned key = queries[i], slot = mix(key) % capacity;
    for (int step = 0; step < capacity; step++) {
        unsigned found = keys[slot];
        if (found == key) { result[i] = counts[slot]; return; }
        if (found == EMPTY) break;
        slot = (slot + 1) % capacity;
    }
    result[i] = 0;
}

std::string decode(unsigned key, int k) {
    std::string s(k, 'A');
    for (int j = k - 1; j >= 0; j--, key >>= 2) s[j] = "ACGT"[key & 3];
    return s;
}

int main() {
    const int len = 2000000, k = 11, capacity = 1 << 22;
    std::string seq(len, 'A');
    unsigned st = 2024;
    for (int i = 0; i < len; i++) { st = st * 1103515245u + 12345u; seq[i] = "ACGT"[st >> 30]; }
    const std::string motif = "GATTACAGATTACA";
    for (int i = 0; i + (int)motif.size() < len; i += 5000) seq.replace(i, motif.size(), motif);

    char *dseq;
    unsigned *keys, *counts;
    unsigned long long *probes;
    cudaMalloc(&dseq, len);
    cudaMalloc(&keys, capacity * sizeof(unsigned));
    cudaMalloc(&counts, capacity * sizeof(unsigned));
    cudaMallocManaged(&probes, sizeof(unsigned long long));
    cudaMemcpy(dseq, seq.data(), len, cudaMemcpyHostToDevice);
    cudaMemset(keys, 0xFF, capacity * sizeof(unsigned));
    cudaMemset(counts, 0, capacity * sizeof(unsigned));
    *probes = 0;
    int nk = len - k + 1;
    count_kmers<<<(nk + 255) / 256, 256>>>(dseq, len, k, keys, counts, capacity, probes);
    cudaDeviceSynchronize();

    std::vector<unsigned> hk(capacity), hc(capacity);
    cudaMemcpy(hk.data(), keys, capacity * sizeof(unsigned), cudaMemcpyDeviceToHost);
    cudaMemcpy(hc.data(), counts, capacity * sizeof(unsigned), cudaMemcpyDeviceToHost);
    std::vector<std::pair<unsigned, unsigned>> table;
    long long total = 0;
    for (int s = 0; s < capacity; s++)
        if (hk[s] != EMPTY) { table.push_back({hc[s], hk[s]}); total += hc[s]; }
    std::sort(table.rbegin(), table.rend());
    printf("%d k-mers of length %d, %zu distinct (load factor %.2f), average probes %.3f\n",
           nk, k, table.size(), (double)table.size() / capacity, (double)*probes / nk);
    printf("most frequent:\n");
    for (int t = 0; t < 4; t++) printf("  %s  %u\n", decode(table[t].second, k).c_str(), table[t].first);

    std::unordered_map<unsigned, unsigned> ref;
    for (int i = 0; i < nk; i++) ref[encode(seq.data() + i, k)]++;
    bool ok = total == nk && ref.size() == table.size();
    for (auto &e : table) ok &= ref[e.second] == e.first;

    const char *q[3] = {"GATTACAGATT", "AAAAAAAAAAA", "CCCCCCCCCCC"};
    unsigned *dq, *dr;
    cudaMallocManaged(&dq, 3 * sizeof(unsigned));
    cudaMallocManaged(&dr, 3 * sizeof(unsigned));
    for (int j = 0; j < 3; j++) dq[j] = encode(q[j], k);
    lookup<<<1, 32>>>(keys, counts, capacity, dq, 3, dr);
    cudaDeviceSynchronize();
    for (int j = 0; j < 3; j++) {
        printf("lookup %s -> %u (CPU %u)\n", q[j], dr[j], ref[dq[j]]);
        ok &= dr[j] == ref[dq[j]];
    }
    printf("%s\n", ok ? "GPU counts match the CPU exactly" : "MISMATCH");
    cudaFree(dseq); cudaFree(keys); cudaFree(counts); cudaFree(probes); cudaFree(dq); cudaFree(dr);
    return ok ? 0 : 1;
}
```
- **L1–L6** Headers.
- **L8** The free-slot sentinel. With k ≤ 15, keys use at most 30 bits, so they can never equal it.
- **L10–L13** The mixing hash from the exercise, usable on both sides.
- **L15–L23** 2-bit encoding: A = 00, C = 01, G = 10, T = 11, and a k-mer packs its bases into one integer, first base in the high bits.
- **L25–L42** The counting kernel: one thread per k-mer position. It encodes its k-mer and probes from the home slot. If the CAS finds the slot empty (it claimed it) **or** already holding the same key (another thread claimed it for this k-mer), it increments that slot's count. Both cases are safe without a lock: the key is written exactly once, by the winning CAS, and counts change only through `atomicAdd`. Probe lengths are accumulated to measure table quality.
- **L44–L56** Lookup follows the same probe sequence. Reaching an empty slot proves the key is absent, because insertion would have stopped there.
- **L58–L62** Decode a key back into letters for printing.
- **L65–L70** A two-million-base pseudo-random sequence, with the motif GATTACAGATTACA planted every 5000 bases so that some k-mers stand out.
- **L72–L85** Device buffers: the hash table of 4 M slots (16 MB of keys plus 16 MB of counts), filled with `EMPTY` by setting every byte to `0xFF`. One kernel launch counts all k-mers.
- **L87–L98** Copy the table back, collect the occupied slots, sort by count, and print a summary and the top four.
- **L100–L103** The CPU reference with `std::unordered_map`: the total count, the number of distinct k-mers and every count must match.
- **L105–L115** Three device-side lookups: a planted k-mer, and two random ones.
- **L116–L118** Report.

Output:

```text
1999990 k-mers of length 11, 1587335 distinct (load factor 0.38), average probes 1.279
most frequent:
  TACAGATTACA  403
  GATTACAGATT  403
  TTACAGATTAC  402
  ATTACAGATTA  402
lookup GATTACAGATT -> 403 (CPU 403)
lookup AAAAAAAAAAA -> 0 (CPU 0)
lookup CCCCCCCCCCC -> 3 (CPU 3)
GPU counts match the CPU exactly
```

The four most frequent 11-mers are the windows of the planted motif. In random DNA each 11-mer (4¹¹ ≈ 4.2 million possibilities) is expected about 0.5 times, so a count of 400 stands out by a factor of nearly a thousand. At a load factor of 0.38, the average insertion needs only 1.28 probes. Open-addressing tables degrade quickly above a load factor of about 0.7, so size them generously.
:::
