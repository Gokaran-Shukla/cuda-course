#pragma once
#include "../cooperative_groups.h"
namespace cooperative_groups {
template <class T> struct plus { T operator()(T a, T b) const { return a + b; } };
template <class T> struct less { T operator()(T a, T b) const { return a < b ? a : b; } };
template <class T> struct greater { T operator()(T a, T b) const { return a > b ? a : b; } };
template <unsigned N, class T, class Op> T reduce(const thread_block_tile<N>& g, T v, Op op) {
    for (unsigned o = N / 2; o > 0; o /= 2) v = op(v, g.shfl_xor(v, (int)o));
    return v;
}
template <unsigned N, class T, class Op> T inclusive_scan(const thread_block_tile<N>& g, T v, Op op) {
    for (unsigned o = 1; o < N; o *= 2) { T u = g.shfl_up(v, o); if (g.thread_rank() >= o) v = op(v, u); }
    return v;
}
}
