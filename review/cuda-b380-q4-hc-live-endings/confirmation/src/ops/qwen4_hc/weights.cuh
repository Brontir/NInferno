#pragma once

// The hyper-connection matrices as the kernels read them: eight consecutive K values of one row a
// lane-step, of each format unsloth ships them in.

#include "ninferno/ops/qwen4_hc.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninferno::ops::hc {

constexpr int S = kQwen4HcStreams;
constexpr int L = kQwen4HcRank;

__device__ __forceinline__ float bf16_lo(unsigned w) { return __uint_as_float(w << 16); }

__device__ __forceinline__ float bf16_hi(unsigned w) { return __uint_as_float(w & 0xffff0000U); }

__device__ __forceinline__ float half_word(unsigned bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits & 0xffffU)));
}

__device__ __forceinline__ unsigned byte_of(const uint2& q, int j) {
    return ((j < 4 ? q.x : q.y) >> (8 * (j & 3))) & 0xffU;
}

// ---------------------------------------------------------------------------------------------
// Weight access: 8 consecutive K values of one row a lane-step (k0 % 8 == 0).

enum class Fmt : int { Q8, Bf16, Q4K, Q5K, Q6K };

struct WRef {
    const std::uint8_t* codes  = nullptr;
    const std::uint8_t* high   = nullptr;
    const std::uint8_t* scales = nullptr;
    long long row_stride       = 0; // code bytes a row
    int blocks                 = 0; // Q8: 32-value groups a row; ggml: 256-value blocks a row
};

template <Fmt F>
struct Raw;

template <>
struct Raw<Fmt::Q8> {
    uint2 q;
    unsigned s;
};

template <>
struct Raw<Fmt::Bf16> {
    uint4 v;
};

template <>
struct Raw<Fmt::Q4K> {
    uint2 q;
    uint4 head;
};

template <>
struct Raw<Fmt::Q5K> {
    uint2 q, h;
    uint4 head;
};

template <>
struct Raw<Fmt::Q6K> {
    uint2 ql, qh;
    int sc;
    unsigned d;
};

template <Fmt F>
__device__ __forceinline__ Raw<F> load_raw(const WRef& w, int row, int k0) {
    Raw<F> r{};
    if constexpr (F == Fmt::Q8) {
        r.q = __ldg(reinterpret_cast<const uint2*>(w.codes + row * w.row_stride + k0));
        r.s = __ldg(reinterpret_cast<const unsigned short*>(w.scales) +
                    static_cast<long long>(row) * w.blocks + (k0 >> 5));
    } else if constexpr (F == Fmt::Bf16) {
        r.v = __ldg(reinterpret_cast<const uint4*>(w.codes + row * w.row_stride + 2LL * k0));
    } else if constexpr (F == Fmt::Q4K || F == Fmt::Q5K) {
        constexpr int bb      = F == Fmt::Q4K ? 144 : 176;
        constexpr int qoff    = F == Fmt::Q4K ? 16 : 48;
        const std::uint8_t* b = w.codes + row * w.row_stride + (k0 >> 8) * bb;
        const int p = k0 & 255, sb = p >> 5, l = p & 31;
        r.head = __ldg(reinterpret_cast<const uint4*>(b));
        r.q    = __ldg(reinterpret_cast<const uint2*>(b + qoff + (sb >> 1) * 32 + l));
        if constexpr (F == Fmt::Q5K) { r.h = __ldg(reinterpret_cast<const uint2*>(b + 16 + l)); }
    } else {
        const long long blk   = static_cast<long long>(row) * w.blocks + (k0 >> 8);
        const std::uint8_t* c = w.codes + blk * 192;
        const int p = k0 & 255, half = p >> 7, qq = (p & 127) >> 5, l = p & 31;
        r.ql = __ldg(reinterpret_cast<const uint2*>(c + 64 * half + 32 * (qq & 1) + l));
        r.qh = __ldg(reinterpret_cast<const uint2*>(c + 128 + 32 * half + l));
        r.sc = static_cast<signed char>(__ldg(w.high + blk * 16 + 8 * half + 2 * qq + l / 16));
        r.d  = __ldg(reinterpret_cast<const unsigned short*>(w.scales) + blk);
    }
    return r;
}

// Q4_K / Q5_K sub-block j's 6-bit scale and min (ggml get_scale_min_k4) from the block head.
__device__ __forceinline__ unsigned kq_byte(const uint4& head, int i) {
    const unsigned w = i < 4 ? head.y : (i < 8 ? head.z : head.w);
    return (w >> (8 * (i & 3))) & 0xffU;
}

__device__ __forceinline__ void kq_scale_min(const uint4& head, int j, float& sc, float& m) {
    unsigned s, mm;
    if (j < 4) {
        s  = kq_byte(head, j) & 63U;
        mm = kq_byte(head, j + 4) & 63U;
    } else {
        s  = (kq_byte(head, j + 4) & 0xfU) | ((kq_byte(head, j - 4) >> 6) << 4);
        mm = (kq_byte(head, j + 4) >> 4) | ((kq_byte(head, j) >> 6) << 4);
    }
    sc = static_cast<float>(s);
    m  = static_cast<float>(mm);
}

template <Fmt F>
__device__ __forceinline__ void decode(const Raw<F>& r, int k0, float (&v)[8]) {
    if constexpr (F == Fmt::Q8) {
        const float d = half_word(r.s);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = static_cast<float>(static_cast<signed char>(byte_of(r.q, j))) * d;
        }
    } else if constexpr (F == Fmt::Bf16) {
        const unsigned w[4] = {r.v.x, r.v.y, r.v.z, r.v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[2 * j]     = bf16_lo(w[j]);
            v[2 * j + 1] = bf16_hi(w[j]);
        }
    } else if constexpr (F == Fmt::Q4K || F == Fmt::Q5K) {
        const int sb = (k0 & 255) >> 5;
        float sc, m;
        kq_scale_min(r.head, sb, sc, m);
        const float d = half_word(r.head.x) * sc, dm = half_word(r.head.x >> 16) * m;
        const int shift = (sb & 1) * 4;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned q = (byte_of(r.q, j) >> shift) & 0xfU;
            if constexpr (F == Fmt::Q5K) { q |= ((byte_of(r.h, j) >> sb) & 1U) << 4; }
            v[j] = d * static_cast<float>(q) - dm;
        }
    } else {
        const int qq  = ((k0 & 255) & 127) >> 5;
        const float d = half_word(r.d) * static_cast<float>(r.sc);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned ql = byte_of(r.ql, j);
            const unsigned lo = (qq >= 2 ? ql >> 4 : ql) & 0xfU;
            const unsigned hi = (byte_of(r.qh, j) >> (2 * qq)) & 3U;
            v[j]              = d * static_cast<float>(static_cast<int>(lo | (hi << 4)) - 32);
        }
    }
}

} // namespace ninferno::ops::hc
