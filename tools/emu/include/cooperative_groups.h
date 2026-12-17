#pragma once
#include "cuemu.h"
namespace cooperative_groups {
struct thread_block {
    void sync() const { __syncthreads(); }
    unsigned thread_rank() const { return cuemu::fibers[cuemu::cur].lin; }
    unsigned size() const { return cuemu::nthreads(); }
    unsigned num_threads() const { return size(); }
    dim3 group_index() const { return dim3(blockIdx); }
    dim3 thread_index() const { return dim3(threadIdx); }
    dim3 group_dim() const { return blockDim; }
};
inline thread_block this_thread_block() { return thread_block{}; }
inline void sync(const thread_block& b) { b.sync(); }
template <unsigned N> struct thread_block_tile {
    void sync() const { __syncwarp(); }
    unsigned thread_rank() const { return cuemu::lane() % N; }
    unsigned size() const { return N; }
    unsigned num_threads() const { return N; }
    unsigned meta_group_rank() const { return cuemu::fibers[cuemu::cur].lin / N; }
    unsigned meta_group_size() const { return (cuemu::nthreads() + N - 1) / N; }
    template <class T> T shfl(T v, int src) const { return __shfl_sync(0xffffffffu, v, src, N); }
    template <class T> T shfl_down(T v, unsigned d) const { return __shfl_down_sync(0xffffffffu, v, d, N); }
    template <class T> T shfl_up(T v, unsigned d) const { return __shfl_up_sync(0xffffffffu, v, d, N); }
    template <class T> T shfl_xor(T v, int m) const { return __shfl_xor_sync(0xffffffffu, v, m, N); }
    int any(int p) const { unsigned m = __ballot_sync(0xffffffffu, p); return ((m >> (cuemu::lane() / N * N)) & ((N == 32) ? 0xffffffffu : ((1u << N) - 1))) != 0; }
    int all(int p) const { unsigned m = __ballot_sync(0xffffffffu, !p); return ((m >> (cuemu::lane() / N * N)) & ((N == 32) ? 0xffffffffu : ((1u << N) - 1))) == 0; }
    unsigned ballot(int p) const { unsigned m = __ballot_sync(0xffffffffu, p); return (m >> (cuemu::lane() / N * N)) & ((N == 32) ? 0xffffffffu : ((1u << N) - 1)); }
};
template <unsigned N, class G> thread_block_tile<N> tiled_partition(const G&) { return thread_block_tile<N>{}; }
}  // namespace cooperative_groups
