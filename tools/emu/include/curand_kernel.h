#pragma once
#include "cuemu.h"
/* NOT the real XORWOW sequence: a splitmix-based stand-in with the same API, for verification only. */
struct curandStateXORWOW { unsigned long long s; int has; float spare; };
typedef curandStateXORWOW curandState;
typedef curandStateXORWOW curandStatePhilox4_32_10_t;
inline unsigned long long cuemu_mix(unsigned long long& s) {
    unsigned long long z = (s += 0x9E3779B97F4A7C15ull); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31);
}
inline void curand_init(unsigned long long seed, unsigned long long seq, unsigned long long off, curandState* st) {
    st->s = seed * 0x100000001B3ull ^ (seq * 0x9E3779B97F4A7C15ull) ^ off; cuemu_mix(st->s); st->has = 0;
}
inline unsigned curand(curandState* st) { return (unsigned)(cuemu_mix(st->s) >> 32); }
inline float curand_uniform(curandState* st) { return ((cuemu_mix(st->s) >> 40) + 1) * (1.0f / 16777217.0f); }
inline double curand_uniform_double(curandState* st) { return ((cuemu_mix(st->s) >> 11) + 1) * (1.0 / 9007199254740993.0); }
inline float curand_normal(curandState* st) {
    float u1 = curand_uniform(st), u2 = curand_uniform(st);
    return std::sqrt(-2.f * std::log(u1)) * std::cos(6.2831853f * u2);
}
inline double curand_normal_double(curandState* st) {
    double u1 = curand_uniform_double(st), u2 = curand_uniform_double(st);
    return std::sqrt(-2. * std::log(u1)) * std::cos(6.283185307179586 * u2);
}
