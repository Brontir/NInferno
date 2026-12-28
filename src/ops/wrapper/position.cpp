#include "ninferno/ops/position.h"

#include "ops/launcher/position.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninferno::ops {
namespace {

void require_i32_vector(const Tensor& tensor, const char* name) {
    if (tensor.dtype != DType::I32 || tensor.ne[0] <= 0 || tensor.ne[1] != 1 || tensor.ne[2] != 1 ||
        tensor.ne[3] != 1 || !tensor.is_contiguous() || tensor.data == nullptr) {
        throw std::invalid_argument(std::string(name) +
                                    " must be a non-empty contiguous I32 vector");
    }
}

void require_i32_scalar(const Tensor& tensor, const char* name) {
    require_i32_vector(tensor, name);
    if (tensor.ne[0] != 1) {
        throw std::invalid_argument(std::string(name) + " must be an I32 scalar");
    }
}

} // namespace

void fill_i32_positions(Tensor& positions, std::int32_t start, cudaStream_t stream) {
    require_i32_vector(positions, "fill_i32_positions positions");
    if (start < 0 || start > std::numeric_limits<std::int32_t>::max() - positions.ne[0]) {
        throw std::invalid_argument("fill_i32_positions: range is outside non-negative I32");
    }
    detail::fill_i32_positions_launch(positions, start, stream);
}

void offset_i32_positions(const Tensor& source, const Tensor& delta, Tensor& destination,
                          cudaStream_t stream) {
    require_i32_vector(source, "offset_i32_positions source");
    require_i32_scalar(delta, "offset_i32_positions delta");
    require_i32_vector(destination, "offset_i32_positions destination");
    if (source.ne[0] != destination.ne[0]) {
        throw std::invalid_argument("offset_i32_positions: source and destination shapes differ");
    }
    if (delta.data == destination.data) {
        throw std::invalid_argument("offset_i32_positions: delta must not alias destination");
    }
    detail::offset_i32_positions_launch(source, delta, destination, stream);
}

void feed_sampled_tokens(const Tensor& sampled, Tensor& record, Tensor& tokens,
                         Tensor& cache_positions, Tensor& rope_positions, cudaStream_t stream) {
    require_i32_vector(sampled, "feed_sampled_tokens sampled");
    require_i32_vector(record, "feed_sampled_tokens record");
    require_i32_vector(tokens, "feed_sampled_tokens tokens");
    require_i32_vector(cache_positions, "feed_sampled_tokens cache positions");
    require_i32_vector(rope_positions, "feed_sampled_tokens RoPE positions");
    const std::array<const Tensor*, 5> vectors{&sampled, &record, &tokens, &cache_positions,
                                               &rope_positions};
    const auto bytes = static_cast<std::uintptr_t>(sampled.ne[0]) * sizeof(std::int32_t);
    for (std::size_t i = 0; i < vectors.size(); ++i) {
        if (vectors[i]->ne[0] != sampled.ne[0]) {
            throw std::invalid_argument("feed_sampled_tokens: vector lengths differ");
        }
        const auto begin = reinterpret_cast<std::uintptr_t>(vectors[i]->data);
        for (std::size_t j = 0; j < i; ++j) {
            const auto other = reinterpret_cast<std::uintptr_t>(vectors[j]->data);
            if (begin < other + bytes && other < begin + bytes) {
                throw std::invalid_argument("feed_sampled_tokens: vectors must not overlap");
            }
        }
    }
    detail::feed_sampled_tokens_launch(sampled, record, tokens, cache_positions, rope_positions,
                                       stream);
}

void mtp_seed_positions(int first, const Tensor& delta, Tensor& positions, Tensor& rope,
                        Tensor& frontier, cudaStream_t stream) {
    require_i32_vector(positions, "MTP seed positions");
    require_i32_vector(rope, "MTP seed rotary coordinates");
    require_i32_scalar(delta, "MTP rotary offset");
    require_i32_scalar(frontier, "MTP seed frontier");
    if (first < 0 || first > std::numeric_limits<int>::max() - positions.ne[0] ||
        positions.ne[0] != rope.ne[0])
        throw std::invalid_argument("MTP seed position range mismatch");
    if (overlaps(positions, rope)) throw std::invalid_argument("position buffers overlap");
    if (overlaps(positions, delta)) throw std::invalid_argument("position buffers overlap");
    if (overlaps(positions, frontier)) throw std::invalid_argument("position buffers overlap");
    if (overlaps(rope, delta)) throw std::invalid_argument("position buffers overlap");
    if (overlaps(rope, frontier)) throw std::invalid_argument("position buffers overlap");
    if (overlaps(delta, frontier)) throw std::invalid_argument("position buffers overlap");
    detail::mtp_seed_positions_launch(first, delta, positions, rope, frontier, stream);
}

void prefill_positions(Tensor& positions, Tensor* rope, Tensor* next, Tensor* next_rope, int start,
                       int delta, cudaStream_t stream) {
    require_i32_vector(positions, "prefill cache positions");
    if ((next == nullptr) != (next_rope == nullptr))
        throw std::invalid_argument("prefill next positions must be paired");
    const std::int64_t last = std::int64_t(start) + positions.ne[0];
    const auto rotary_last  = last + (next ? 0 : -1) + delta;
    if (start < 0 || last > std::numeric_limits<int>::max() ||
        rotary_last > std::numeric_limits<int>::max())
        throw std::invalid_argument("prefill coordinate overflow");
    if (rope) {
        require_i32_vector(*rope, "prefill rotary positions");
        if (rope->ne[0] != positions.ne[0] || overlaps(*rope, positions))
            throw std::invalid_argument("invalid prefill rotary positions");
    }
    if (next) {
        require_i32_scalar(*next, "prefill next position");
        require_i32_scalar(*next_rope, "prefill next rotary position");
        if (overlaps(*next, *next_rope)) throw std::invalid_argument("next positions overlap");
        for (auto* t : {next, next_rope})
            if (overlaps(*t, positions) || (rope && overlaps(*t, *rope)))
                throw std::invalid_argument("prefill next position overlaps input");
    }
    detail::prefill_positions_launch(positions, rope, next, next_rope, start, delta, stream);
}

void offset_i32_immediate(const Tensor& source, int delta, Tensor& destination,
                          cudaStream_t stream) {
    require_i32_vector(source, "offset_i32_immediate source");
    require_i32_vector(destination, "offset_i32_immediate destination");
    if (source.ne[0] != destination.ne[0] ||
        (source.data != destination.data && overlaps(source, destination)))
        throw std::invalid_argument(
            "offset_i32_immediate requires equal or disjoint vectors of the same length");
    detail::offset_i32_immediate_launch(source, delta, destination, stream);
}

void mtp_final_ids(const Tensor& current, const Tensor& bonus, Tensor& shifted,
                   cudaStream_t stream) {
    require_i32_vector(current, "MTP current IDs");
    require_i32_scalar(bonus, "MTP bonus token");
    require_i32_vector(shifted, "MTP shifted IDs");
    if (current.ne[0] != shifted.ne[0] || overlaps(current, shifted) || overlaps(bonus, shifted))
        throw std::invalid_argument("invalid MTP shifted output");
    detail::mtp_final_ids_launch(current, bonus, shifted, stream);
}

void prime_session(Tensor& position, Tensor& step, int first, const Tensor* pending,
                   Tensor* emitted, cudaStream_t stream) {
    require_i32_scalar(position, "session position");
    require_i32_scalar(step, "session step");
    if (first < 0 || overlaps(position, step) || (pending == nullptr) != (emitted == nullptr))
        throw std::invalid_argument("invalid session seed");
    if (pending) {
        require_i32_scalar(*pending, "session pending");
        require_i32_scalar(*emitted, "session output");
        if (overlaps(*pending, *emitted))
            throw std::invalid_argument("session pending overlaps output");
        for (auto* t : {&position, &step})
            if (overlaps(*t, *pending) || overlaps(*t, *emitted))
                throw std::invalid_argument("session counter overlaps token");
    }
    detail::prime_session_launch(position, step, first, pending, emitted, stream);
}

} // namespace ninferno::ops
