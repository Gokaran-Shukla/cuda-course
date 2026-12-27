---
title: Hash Tables and Dynamic Programming
part: Part VII · More from the Books
focus: ★★ Deeper
time: 9 h
summary: Two kinds of irregular work that data bases, genomics and text processing live on. A lock-free hash table with compare-and-swap, linear probing, load factor and deletion; dynamic programming along anti-diagonals, from edit distance to alignment; when to put the parallelism inside one problem and when across many. Project: a Smith–Waterman search that scores a query against thousands of sequences and finds the planted relatives.
---

So far most of our data were regular: arrays, grids, matrices. This module is about searching and comparing. "Have I seen this key before?" and "How similar are these two strings?" are the questions behind joins in a data base, the removal of duplicates, spell checkers and the search for related genes.

## 30.1 A hash table without locks

A **hash table** calculates from the key the place where it should be stored. If that place is occupied by another key (a **collision**), **linear probing** tries the next one, and the next, until it finds a free one.

On a CPU with one thread that's a short loop. With 100 000 threads inserting at once, two of them may find the same slot free. The solution is **compare-and-swap** (Module 9): "write my key here if the slot is still empty, and tell me what was there". Exactly one thread wins. The others see a foreign key and go on.

```cuda norun
constexpr unsigned EMPTY = 0xffffffffu;

unsigned slot = hash(key) & (capacity - 1);              // capacity is a power of two
while (true) {
    unsigned old = atomicCAS(&keys[slot], EMPTY, key);
    if (old == EMPTY || old == key) break;               // the slot is mine, or the key was there already
    slot = (slot + 1) & (capacity - 1);
}
```

No thread ever waits for another: the table is **lock-free**.

**The hash function** must scatter similar keys. The finaliser of MurmurHash3 is short and good:

```cuda norun
__host__ __device__ unsigned hash(unsigned h) {
    h ^= h >> 16; h *= 0x85ebca6bu;
    h ^= h >> 13; h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}
```

**The load factor** (occupied slots divided by capacity) decides about the speed. The average number of probes for a new key is about (1 + 1/(1 − α)²)/2: 2.5 at α = 0.5, but 50 at α = 0.9. On a GPU it's worse than the average says, since a warp waits for its unluckiest thread. Make the table twice as large as necessary.

:::exercise Count with a hash table
Write the kernel `count_keys(input, n, keys, counts, capacity)`. Each thread inserts `input[i]` into the table, and increments the counter that belongs to its slot. `keys` was filled with `EMPTY` and `counts` with 0 (don't do it in the kernel). `hash` is given. The starter looks first and then writes: two threads can claim the same slot.
```cuda starter
constexpr unsigned EMPTY = 0xffffffffu;

__host__ __device__ inline unsigned hash(unsigned h) {
    h ^= h >> 16; h *= 0x85ebca6bu;
    h ^= h >> 13; h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

__global__ void count_keys(const unsigned *input, int n, unsigned *keys, unsigned *counts, unsigned capacity) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned key = input[i], slot = hash(key) & (capacity - 1);
    if (keys[slot] == EMPTY) keys[slot] = key;
    atomicAdd(&counts[slot], 1u);
}
```
```cuda solution
constexpr unsigned EMPTY = 0xffffffffu;

__host__ __device__ inline unsigned hash(unsigned h) {
    h ^= h >> 16; h *= 0x85ebca6bu;
    h ^= h >> 13; h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

__global__ void count_keys(const unsigned *input, int n, unsigned *keys, unsigned *counts, unsigned capacity) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned key = input[i], slot = hash(key) & (capacity - 1);
    while (true) {
        unsigned old = atomicCAS(&keys[slot], EMPTY, key);
        if (old == EMPTY || old == key) break;
        slot = (slot + 1) & (capacity - 1);
    }
    atomicAdd(&counts[slot], 1u);
}
```
```cuda tests
#include <map>
int main() {
    const int n = 6000;
    const unsigned cap = 1024;
    unsigned *in, *keys, *counts;
    cudaMallocManaged(&in, n * sizeof(unsigned));
    cudaMallocManaged(&keys, cap * sizeof(unsigned));
    cudaMallocManaged(&counts, cap * sizeof(unsigned));
    std::map<unsigned, unsigned> ref;
    unsigned r = 1;
    for (int i = 0; i < n; i++) {
        r = r * 1664525u + 1013904223u;
        in[i] = (r >> 16) % 700 * 17;
        ref[in[i]]++;
    }
    memset(keys, 0xff, cap * sizeof(unsigned));
    memset(counts, 0, cap * sizeof(unsigned));
    count_keys<<<(n + 255) / 256, 256>>>(in, n, keys, counts, cap);
    CHECK_CUDA(cudaDeviceSynchronize());
    int found = 0, bad = 0;
    for (unsigned s = 0; s < cap; s++)
        if (keys[s] != EMPTY) {
            found++;
            bad += counts[s] != ref[keys[s]];
        }
    CHECK_INT(found, (int)ref.size());
    CHECK_INT(bad, 0);
    cudaFree(in); cudaFree(keys); cudaFree(counts);
    return CM_DONE();
}
```
- **`atomicCAS`** returns what was in the slot *before*. `EMPTY`: this thread has just taken it. The same key: another thread was faster with the same key, which is fine, since both count in the same slot.
- **`(slot + 1) & (capacity - 1)`** goes round at the end of the table.
- **The loop ends** as long as at least one slot is free. In a full table a new key would circle forever. Production code counts the probes and reports an error.
- **The counter** can be incremented as soon as the slot is known: the key in a slot never changes again.
- **The starter** counts foreign keys together with its own as soon as there's a collision.
:::

**Looking up** needs no atomic operation: walk from the hash slot until you find the key (present) or an empty slot (absent). **Deleting** must not make the slot empty again: this would cut the path to keys that were placed behind it. Mark it with a special "tombstone" value, and rebuild the table when there are too many of them.

**Better tables.** *Cooperative probing* gives each key to a whole group of threads, which looks at 8 or 16 neighbouring slots at once: that's one coalesced access instead of many. *Cuckoo hashing* uses two or more hash functions and pushes older keys out, so that each lookup needs only a few accesses. The library cuCollections contains such tables.

:::quiz single
Why must a deleted slot not simply be set to `EMPTY` in a table with linear probing?
- [ ] Because `atomicCAS` can't write `EMPTY`
- [x] A lookup stops at an empty slot, so keys that were pushed further along would no longer be found
- [ ] Because the load factor would become too small
- [ ] Because the hash function would change
> The path from the hash slot to the key must stay without gaps.
:::

**Hash or sort?** Sorting first and then looking at neighbours solves the same problems (counting, duplicates, joins). It has perfectly regular memory accesses, and fast library versions exist. Hashing wins if the number of *different* keys is small compared with n, or if keys arrive over time.

## 30.2 Dynamic programming: follow the wave

The **edit distance** of two strings is the smallest number of insertions, deletions and replacements that turn one into the other. With D[i][j] for the first i characters of s and the first j of t:

D[i][j] = min(D[i−1][j] + 1, D[i][j−1] + 1, D[i−1][j−1] + (s[i−1] ≠ t[j−1])).

Each cell needs its left, upper and upper-left neighbour. Neither the cells of a row nor those of a column are independent. But the cells of an **anti-diagonal** i + j = const are: they need only the two diagonals before. The calculation runs through the table like a wave.

:::exercise One wave
Write the kernel `wave(s, m, t, n, before2, before1, now, k)`: it calculates the anti-diagonal k = i + j. The three arrays are indexed by i. So the left neighbour (i, j−1) is `before1[i]`, the upper one (i−1, j) is `before1[i-1]`, and the diagonal one `before2[i-1]`. Thread x takes care of i = max(0, k − n) + x, as long as i ≤ min(k, m). On the borders D[i][0] = i and D[0][j] = j. The starter mixes up the two neighbours of the diagonal before.
```cuda starter
__global__ void wave(const char *s, int m, const char *t, int n, const int *before2, const int *before1, int *now, int k) {
    int i = (k > n ? k - n : 0) + blockIdx.x * blockDim.x + threadIdx.x;
    if (i > k || i > m) return;
    int j = k - i;
    if (i == 0 || j == 0) { now[i] = i + j; return; }
    int best = before2[i - 1] + 1;
    int gap = min(before1[i], before1[i - 1]) + (s[i - 1] != t[j - 1]);
    now[i] = min(best, gap);
}
```
```cuda solution
__global__ void wave(const char *s, int m, const char *t, int n, const int *before2, const int *before1, int *now, int k) {
    int i = (k > n ? k - n : 0) + blockIdx.x * blockDim.x + threadIdx.x;
    if (i > k || i > m) return;
    int j = k - i;
    if (i == 0 || j == 0) { now[i] = i + j; return; }
    int replace = before2[i - 1] + (s[i - 1] != t[j - 1]);
    int gap = min(before1[i], before1[i - 1]) + 1;
    now[i] = min(replace, gap);
}
```
```cuda tests
#include <algorithm>
#include <string>
#include <vector>
int distance(const std::string &a, const std::string &b) {
    int m = (int)a.size(), n = (int)b.size(), size = std::min(m, n) + 1, r = 0;
    char *s, *t;
    int *d;
    cudaMallocManaged(&s, m + 1);
    cudaMallocManaged(&t, n + 1);
    cudaMallocManaged(&d, 3 * (m + 1) * sizeof(int));
    memcpy(s, a.c_str(), m + 1);
    memcpy(t, b.c_str(), n + 1);
    int *p2 = d, *p1 = d + m + 1, *p0 = d + 2 * (m + 1);
    for (int k = 0; k <= m + n; k++) {
        wave<<<(size + 63) / 64, 64>>>(s, m, t, n, p2, p1, p0, k);
        std::swap(p2, p1);
        std::swap(p1, p0);
    }
    cudaDeviceSynchronize();
    r = p1[m];
    cudaFree(s); cudaFree(t); cudaFree(d);
    return r;
}
int cpu(const std::string &a, const std::string &b) {
    std::vector<int> d(b.size() + 1);
    for (size_t j = 0; j <= b.size(); j++) d[j] = (int)j;
    for (size_t i = 1; i <= a.size(); i++) {
        int diag = d[0];
        d[0] = (int)i;
        for (size_t j = 1; j <= b.size(); j++) {
            int old = d[j];
            d[j] = std::min(std::min(d[j], d[j - 1]) + 1, diag + (a[i - 1] != b[j - 1]));
            diag = old;
        }
    }
    return d[b.size()];
}
int main() {
    CHECK_INT(distance("kitten", "sitting"), 3);
    CHECK_INT(distance("same", "same"), 0);
    CHECK_INT(distance("a", "xyz"), 3);
    std::string a, b;
    unsigned r = 7;
    for (int i = 0; i < 300; i++) {
        r = r * 1664525u + 1013904223u;
        a += "ACGT"[(r >> 20) & 3];
        if ((r >> 10) % 10) b += (r >> 13) % 8 ? a.back() : 'T';
    }
    CHECK_INT(distance(a, b), cpu(a, b));
    CHECK_INT(distance(b + "GATTACA", a), cpu(b + "GATTACA", a));
    CHECK_CUDA(cudaGetLastError());
    return CM_DONE();
}
```
- **`i` starts at max(0, k − n)**, because j = k − i can't exceed n. The diagonal first grows, then keeps its length, then shrinks.
- **The borders** are calculated by the same kernel: turning i characters into an empty string costs i deletions.
- **`before2`** is two waves back: the cell (i−1, j−1) has the sum k − 2. Replacing costs 1 only if the characters differ. The gaps come from the wave before, and always cost 1.
- **Memory**: only three diagonals are kept, not the whole table.
- **The host loop** launches one kernel per diagonal and rotates the three pointers.
:::

**The price of a launch.** Each diagonal costs a launch, some microseconds. For strings of 300 characters that's far more than the calculation. For long strings use **tiles**: cut the table into squares, launch one block per tile along the anti-diagonals of *tiles*, and let the threads of a block run the wave inside the tile, with barriers instead of launches.

:::quiz multi
Which statements about the wavefront are true?
- [x] All cells of an anti-diagonal can be calculated at the same time
- [x] At the beginning and the end there's little parallelism
- [ ] The cells of one row are independent of each other
- [x] For the distance alone, three diagonals of memory are enough
> If you also want the *alignment*, not only its cost, you must store where each value came from, or use a divide-and-conquer trick (Hirschberg).
:::

## 30.3 Inside one problem, or across many?

The project compares one query with thousands of sequences. Two plans are possible:

| | One pair after the other, wave inside | One pair per thread |
|---|---|---|
| Threads busy | up to the length of a diagonal | as many as there are sequences |
| Synchronisation | a barrier or launch per diagonal | none |
| Good for | few very long sequences | very many short ones |

It's the same choice as in Module 29: with enough independent problems, let each thread solve one of them sequentially. The remaining difficulty is **load balance**. Sequences have different lengths, and a warp needs as long as its longest one. **Sort the sequences by length**, so that neighbours take the same time.

## Challenge questions

1. **A slow table.** Your hash table is fast with random keys, but becomes ten times slower with the keys 0, 1024, 2048, … Someone had replaced the hash function by `key & (capacity - 1)`, "because it's faster". Explain.

:::answer Answer
With a capacity of, say, 1024 × 64, all the multiples of 1024 fall on only 64 different slots. Each new key must walk past all the keys that were inserted there before. The runs of occupied slots grow, and since neighbouring runs merge, the number of probes explodes. The atomics of thousands of threads also hit the same few slots. A good hash function costs five simple operations, much less than a single access to global memory. Never save there.
:::

2. **Lost updates.** Somebody stores values with the keys: `if (old == EMPTY) values[slot] = v;`. Another thread looks the key up at the same time. What can it see?

:::answer Answer
The key, but not yet the value. Between the `atomicCAS` and the write of the value there's a gap, and the reader may fall into it. Three ways out: (1) separate the phases, first all the insertions, then all the lookups, in two kernels. That's the usual and the best solution. (2) Pack key and value into 64 bits and write both with one 64-bit `atomicCAS`. (3) Initialise the values with a special "not ready" mark and let the reader wait until it changes, with the necessary memory fences (Module 9). The third one is easy to get wrong.
:::

## Module project: search a sequence data base

**Local alignment** (Smith and Waterman, 1981) finds the most similar *parts* of two sequences. It's the exact method behind fast heuristics such as BLAST. With affine gaps (opening a gap is expensive, extending it cheap; Gotoh, 1982), three quantities are needed per cell:

- E = max(H_left − open, E_left − extend): a gap in one sequence,
- F = max(H_up − open, F_up − extend): a gap in the other,
- H = max(0, H_diagonal + score(a, b), E, F).

The score of the pair is the largest H in the whole table. Search 2000 random DNA sequences of different lengths, in which five mutated copies of the query are hidden.

**Design decisions**

- *One thread per sequence*, sorted by length.
- *Interleaved storage*: character p of sequence s at `p * count + s`.
- *Memory per thread*: one row of H and F, as long as the query, interleaved as well.
- *Scores*: +2 for equal, −3 for different, 5 for opening, 1 for extending.
- *Check* against a simple CPU version for all the sequences.

**Milestones**: (1) CPU version; (2) data; (3) kernel; (4) comparison; (5) the best hits.

:::answer Full solution with line-by-line explanation

```cuda
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <vector>

constexpr int MATCH = 2, MISMATCH = -3, OPEN = 5, EXTEND = 1;

__global__ void align(const char *query, int m, const char *db, const int *len, int count, short *row, int *score) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= count) return;
    short *H = row, *F = row + m * count;                      // both interleaved: element i at i * count + s
    for (int i = 0; i < m; i++) { H[i * count + s] = 0; F[i * count + s] = -OPEN; }
    int best = 0;
    for (int p = 0; p < len[s]; p++) {                         // one character of the sequence after the other
        char c = db[p * count + s];
        int diag = 0, left = 0, E = -OPEN;
        for (int i = 0; i < m; i++) {
            int k = i * count + s;
            int up = H[k];
            int f = max(up - OPEN, F[k] - EXTEND);
            E = max(left - OPEN, E - EXTEND);
            int h = max(max(0, diag + (query[i] == c ? MATCH : MISMATCH)), max(E, f));
            H[k] = (short)h;
            F[k] = (short)f;
            best = max(best, h);
            diag = up;
            left = h;
        }
    }
    score[s] = best;
}

int cpu_score(const std::vector<char> &q, const std::vector<char> &t) {   // the full tables, easy to check
    int m = (int)q.size(), n = (int)t.size(), best = 0;
    std::vector<int> H((m + 1) * (n + 1), 0), E(H.size(), -1000), F(H.size(), -1000);
    for (int i = 1; i <= m; i++)
        for (int j = 1; j <= n; j++) {
            int k = i * (n + 1) + j;
            E[k] = std::max(H[k - 1] - OPEN, E[k - 1] - EXTEND);
            F[k] = std::max(H[k - n - 1] - OPEN, F[k - n - 1] - EXTEND);
            int d = H[k - n - 2] + (q[i - 1] == t[j - 1] ? MATCH : MISMATCH);
            H[k] = std::max(std::max(0, d), std::max(E[k], F[k]));
            best = std::max(best, H[k]);
        }
    return best;
}

int main() {
    unsigned state = 2027;
    auto rnd = [&](unsigned n) { state = state * 1664525u + 1013904223u; return ((state >> 16) * n) >> 16; };   // the upper bits are the good ones
    const int m = 60, count = 2000;
    std::vector<char> q(m);
    for (char &c : q) c = "ACGT"[rnd(4)];
    std::vector<std::vector<char>> seq(count);
    for (int s = 0; s < count; s++) {
        seq[s].resize(50 + rnd(100));
        for (char &c : seq[s]) c = "ACGT"[rnd(4)];
        if (s % 400 == 123) {                                  // five relatives: 10 % replaced, some lost
            std::vector<char> copy;
            for (char c : q)
                if (rnd(100) >= 4) copy.push_back(rnd(10) ? c : "ACGT"[rnd(4)]);
            seq[s].insert(seq[s].begin() + rnd((unsigned)seq[s].size()), copy.begin(), copy.end());
        }
    }
    std::vector<int> order(count);                             // similar lengths next to each other
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return seq[a].size() < seq[b].size(); });
    int longest = (int)seq[order.back()].size();

    char *query, *db;
    int *len, *score;
    short *row;
    cudaMallocManaged(&query, m);
    cudaMallocManaged(&db, (size_t)longest * count);
    cudaMallocManaged(&len, count * sizeof(int));
    cudaMallocManaged(&score, count * sizeof(int));
    cudaMalloc(&row, 2 * (size_t)m * count * sizeof(short));
    std::copy(q.begin(), q.end(), query);
    long long cells = 0;
    for (int s = 0; s < count; s++) {
        const auto &t = seq[order[s]];
        len[s] = (int)t.size();
        cells += (long long)m * len[s];
        for (int p = 0; p < len[s]; p++) db[(size_t)p * count + s] = t[p];
    }
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    align<<<(count + 127) / 128, 128>>>(query, m, db, len, count, row, score);      // warm-up, moves the pages
    cudaEventRecord(a);
    align<<<(count + 127) / 128, 128>>>(query, m, db, len, count, row, score);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    if (cudaDeviceSynchronize() != cudaSuccess) return 1;

    int wrong = 0;
    std::vector<int> rank(count);
    for (int s = 0; s < count; s++) {
        wrong += score[s] != cpu_score(q, seq[order[s]]);
        rank[s] = s;
    }
    std::sort(rank.begin(), rank.end(), [&](int x, int y) { return score[x] > score[y]; });
    printf("%d sequences, %lld cells, scores different from the CPU: %d\n", count, cells, wrong);
    printf("best hits (a perfect copy would have %d):\n", m * MATCH);
    for (int k = 0; k < 7; k++) printf("  sequence %4d  score %3d\n", order[rank[k]], score[rank[k]]);
    printf("%.2f ms, %.2f billion cells per second\n", ms, cells / (ms * 1e6));
    cudaFree(query); cudaFree(db); cudaFree(len); cudaFree(score); cudaFree(row);
    cudaEventDestroy(a); cudaEventDestroy(b);
    return wrong != 0;
}
```

**`align`.** The outer loop goes through the sequence, the inner one through the query. `H` and `F` hold the values of the character before: the row "above". When the inner loop gets to i, `H[k]` still contains the old value (`up`). It's saved as `diag` for the next i before it's overwritten. `E` needs only the cell to the left and stays in a register.

**`short`** is enough: the largest possible score is 120. Half the bytes mean half the time for a kernel that's limited by memory.

**The mismatch score of −3** keeps random similarities short. With a mild penalty, long random alignments would get high scores too, and the relatives would drown among them.

**The data.** Every 400th sequence, beginning with number 123, gets a damaged copy of the query. `order` sorts by length, so the threads of a warp finish at about the same time.

**`cpu_score`** is written as differently as possible, with complete tables. A test that repeats the same code would repeat the same mistake.

Output (the last line, with the time, depends on your GPU; run it to see):

```text
2000 sequences, 11871000 cells, scores different from the CPU: 0
best hits (a perfect copy would have 120):
  sequence 1723  score 105
  sequence  923  score  98
  sequence  523  score  86
  sequence 1323  score  83
  sequence  123  score  82
  sequence  234  score  22
  sequence  362  score  22
```

**Reading the results.** All the scores agree. The five relatives, 123, 523, 923, 1323 and 1723, are at the top, far above the best random sequence. Real programs reach much higher rates: they pack several cells into one register, and look the scores up in a table prepared for the query, the *query profile*.
:::
