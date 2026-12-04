#pragma once

// FP64 oracle of Qwen4 sparse attention (docs/maintainer/qwen4-qsa.md): the pooled keys, the
// indexer queries and scores, the per-row top-512 pool selection with its deterministic tie rule
// (larger score first, equal scores lowest pool first) and the visible key set J(r). Evaluated in
// double from the represented inputs (BF16 projections, FP32 norm weights).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <numbers>
#include <vector>

namespace ninferno::test::qsa {

inline constexpr int kDim       = 128;
inline constexpr int kHeads     = 4;
inline constexpr int kPool      = 4;
inline constexpr int kTopPools  = 512;
inline constexpr int kRotaryDim = 64;

// rope over the first 64 of 128 values: NeoX pairs (i, i + 32), angle pos[axis] * theta^(-2i/64),
// axis i % 3 for M-RoPE (axes == 3), 0 for text.
inline void rope(double* x, const int* pos, int axes, double theta) {
    constexpr int half = kRotaryDim / 2;
    for (int i = 0; i < half; ++i) {
        const int axis     = axes == 3 ? i % 3 : 0;
        const double angle = double(pos[axis]) * std::pow(theta, -2.0 * i / kRotaryDim);
        const double c = std::cos(angle), s = std::sin(angle);
        const double lo = x[i], hi = x[i + half];
        x[i]        = lo * c - hi * s;
        x[i + half] = hi * c + lo * s;
    }
}

inline void rms_norm(double* x, const float* weight, double eps) {
    double squares = 0.0;
    for (int d = 0; d < kDim; ++d) squares += x[d] * x[d];
    const double inverse = 1.0 / std::sqrt(squares / kDim + eps);
    for (int d = 0; d < kDim; ++d) x[d] *= inverse * double(weight[d]);
}

// The pooled key of four raw keys (each 128 values) whose first member sits at RoPE position pos.
inline std::vector<double> pooled_key(const float* const members[kPool], const float* k_norm,
                                      double eps, const int* pos, int axes, double theta) {
    std::vector<double> key(kDim, 0.0);
    for (int m = 0; m < kPool; ++m)
        for (int d = 0; d < kDim; ++d) key[d] += double(members[m][d]);
    for (double& v : key) v /= kPool;
    rms_norm(key.data(), k_norm, eps);
    rope(key.data(), pos, axes, theta);
    return key;
}

// The four indexer query heads of one row, 512 values head-major.
inline std::vector<double> index_query(const float* q_proj, const float* q_norm, double eps,
                                       const int* pos, int axes, double theta) {
    std::vector<double> q(std::size_t(kHeads) * kDim);
    for (int h = 0; h < kHeads; ++h) {
        double* head = q.data() + std::size_t(h) * kDim;
        for (int d = 0; d < kDim; ++d) head[d] = double(q_proj[h * kDim + d]);
        rms_norm(head, q_norm, eps);
        rope(head, pos, axes, theta);
    }
    return q;
}

// s = sum_h relu(q_h . k) / sqrt(128)
template <typename K>
inline double score(const std::vector<double>& q, const K* key) {
    double total = 0.0;
    for (int h = 0; h < kHeads; ++h) {
        double dot = 0.0;
        for (int d = 0; d < kDim; ++d) dot += q[std::size_t(h) * kDim + d] * double(key[d]);
        total += std::max(dot, 0.0);
    }
    return total / std::sqrt(double(kDim));
}

inline int visible_pools(std::int64_t rank) { return int((rank + 1) / kPool); }

// Sel(r) from the scores of its visible pools (scores.size() == nv), ascending pool indices.
template <typename S>
inline std::vector<int> select_pools(const std::vector<S>& scores) {
    const int nv = int(scores.size());
    std::vector<int> order(nv);
    std::iota(order.begin(), order.end(), 0);
    if (nv > kTopPools) {
        std::partial_sort(order.begin(), order.begin() + kTopPools, order.end(), [&](int a, int b) {
            return scores[a] > scores[b] || (scores[a] == scores[b] && a < b);
        });
        order.resize(kTopPools);
        std::sort(order.begin(), order.end());
    }
    return order;
}

// The blocks a row attends: its selected pools and, when (r + 1) % 4 != 0, its tail block nv.
inline std::vector<int> attended_blocks(std::int64_t rank, const std::vector<int>& selected) {
    std::vector<int> blocks = selected;
    if ((rank + 1) % kPool != 0) blocks.push_back(visible_pools(rank));
    return blocks;
}

// J(r): the keys of the attended blocks at or before r, ascending.
inline std::vector<std::int64_t> visible_keys(std::int64_t rank, const std::vector<int>& blocks) {
    std::vector<std::int64_t> keys;
    for (const int j : blocks)
        for (int m = 0; m < kPool; ++m)
            if (std::int64_t(j) * kPool + m <= rank) keys.push_back(std::int64_t(j) * kPool + m);
    std::sort(keys.begin(), keys.end());
    return keys;
}

// The score of the 512th selected pool (the threshold), or -1 with no selection.
template <typename S>
inline double threshold_score(const std::vector<S>& scores) {
    if (int(scores.size()) <= kTopPools) return -1.0;
    std::vector<double> sorted(scores.begin(), scores.end());
    std::nth_element(sorted.begin(), sorted.begin() + (kTopPools - 1), sorted.end(),
                     std::greater<double>());
    return sorted[kTopPools - 1];
}

} // namespace ninferno::test::qsa
