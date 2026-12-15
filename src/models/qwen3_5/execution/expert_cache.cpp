#include "models/qwen3_5/execution/expert_cache.h"

#include "core/format_facts.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace ninferno::models::qwen3_5::execution {
namespace {

// One row's bytes of a single-plane bank (ggml blocks or BF16), K padded as stored.
std::size_t row_bytes(const Weight& w) {
    const auto k = static_cast<std::size_t>(w.padded_shape[1] > 0 ? w.padded_shape[1] : w.k);
    if (w.qtype == QType::BF16) { return k * 2; }
    if (is_ggml_block(w.qtype) && ggml_block_bytes(w.qtype) != 0) {
        return k / ggml_block_values(w.qtype) * ggml_block_bytes(w.qtype);
    }
    throw std::invalid_argument("expert cache: a bank format without a fixed row size");
}

bool single_plane(const Weight& w) {
    return w.qhigh == nullptr && w.scales == nullptr && w.weight_divisors == nullptr;
}

bool host_memory(const void* p) {
    cudaPointerAttributes a{};
    if (cudaPointerGetAttributes(&a, p) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return a.type == cudaMemoryTypeHost;
}

} // namespace

ExpertCache::ExpertCache(std::vector<ops::MoeWeights*> layers, std::size_t bytes,
                         ExpertCacheRule rule)
    : rule_(rule) {
    if (layers.empty()) { throw std::invalid_argument("expert cache: no MoE layer"); }
    std::size_t per_expert_max = 0;
    for (auto* w : layers) {
        if (!single_plane(w->gate_up) || !single_plane(w->down)) {
            throw std::invalid_argument(
                "expert cache: the expert banks are not single-plane (ggml codecs or BF16)");
        }
        if (!host_memory(w->gate_up.qdata) || !host_memory(w->down.qdata)) {
            throw std::invalid_argument("expert cache: the expert banks are not in mapped host "
                                        "memory");
        }
        Layer l;
        l.weights = w;
        l.experts = w->router.n;
        if (l.experts <= 0 || w->gate_up.n % l.experts != 0 || w->down.n % l.experts != 0) {
            throw std::invalid_argument("expert cache: a bank is not whole experts");
        }
        l.gate_up      = static_cast<std::size_t>(w->gate_up.n / l.experts) * row_bytes(w->gate_up);
        l.down         = static_cast<std::size_t>(w->down.n / l.experts) * row_bytes(w->down);
        l.bank_gate_up = static_cast<const std::uint8_t*>(w->gate_up.qdata);
        l.bank_down    = static_cast<const std::uint8_t*>(w->down.qdata);
        l.slot_of.assign(static_cast<std::size_t>(l.experts), -1);
        l.heat.assign(static_cast<std::size_t>(l.experts), 0.0);
        per_expert_max = std::max(per_expert_max, l.gate_up + l.down);
        expert_count_ += static_cast<std::size_t>(l.experts);
        table_entries_ += 2 * static_cast<std::size_t>(l.experts);
        layers_.push_back(std::move(l));
    }
    // Slots: the bytes split evenly over the layers, whole experts (a slot keeps its layer's
    // size: an expert only ever moves into a slot of its own layer).
    const std::size_t per_layer = bytes / layers_.size();
    std::size_t arena           = 0;
    std::vector<std::size_t> offset(layers_.size());
    for (std::size_t i = 0; i < layers_.size(); ++i) {
        auto& l        = layers_[i];
        const auto one = l.gate_up + l.down;
        const auto n   = std::min<std::size_t>(per_layer / one, static_cast<std::size_t>(l.experts));
        l.expert_of.assign(n, -1);
        offset[i] = arena;
        arena += n * one;
        slot_count_ += n;
    }
    slot_bytes_ = arena;
    if (arena > 0) { arena_ = DeviceBuffer(arena); }
    for (std::size_t i = 0; i < layers_.size(); ++i) {
        layers_[i].slot_base = static_cast<std::uint8_t*>(arena_.p) + offset[i];
    }
    tables_ = DeviceBuffer(table_entries_ * sizeof(void*));
    usage_  = DeviceBuffer(expert_count_ * sizeof(float));
    CUDA_CHECK(cudaMemset(usage_.p, 0, usage_.bytes));
    for (auto& m : mirror_) {
        CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&m), table_entries_ * sizeof(void*)));
    }
    for (auto& e : mirror_sent_) {
        CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&usage_snapshot_),
                              expert_count_ * sizeof(float)));
    CUDA_CHECK(cudaEventCreateWithFlags(&snapshot_ready_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&evictions_sent_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&copies_landed_, cudaEventDisableTiming));
    CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking));

    // The first fill: experts 0.. of each layer (no profile yet; the adaptive rule moves the
    // cache to what the conversation routes within its first rounds).
    for (std::size_t i = 0; i < layers_.size(); ++i) {
        auto& l = layers_[i];
        for (std::size_t s = 0; s < l.expert_of.size(); ++s) {
            const auto e   = static_cast<int>(s);
            auto* slot     = l.slot_base + s * (l.gate_up + l.down);
            CUDA_CHECK(cudaMemcpy(slot, l.bank_gate_up + static_cast<std::size_t>(e) * l.gate_up,
                                  l.gate_up, cudaMemcpyDefault));
            CUDA_CHECK(cudaMemcpy(slot + l.gate_up,
                                  l.bank_down + static_cast<std::size_t>(e) * l.down, l.down,
                                  cudaMemcpyDefault));
            l.expert_of[s] = e;
            l.slot_of[static_cast<std::size_t>(e)] = static_cast<int>(s);
        }
    }
    for (int i = 0; i < static_cast<int>(layers_.size()); ++i) {
        for (int e = 0; e < layers_[static_cast<std::size_t>(i)].experts; ++e) { write_entry(i, e); }
    }
    std::memcpy(mirror_[1], mirror_[0], table_entries_ * sizeof(void*));
    CUDA_CHECK(cudaMemcpy(tables_.p, mirror_[0], tables_.bytes, cudaMemcpyHostToDevice));
    // Attach: tables and counters, per layer.
    std::size_t at = 0, counters = 0;
    for (auto& l : layers_) {
        auto* table = static_cast<const std::uint8_t**>(tables_.p) + at;
        l.weights->gate_up_experts = table;
        l.weights->down_experts    = table + l.experts;
        l.weights->expert_usage    = static_cast<float*>(usage_.p) + counters;
        at += 2 * static_cast<std::size_t>(l.experts);
        counters += static_cast<std::size_t>(l.experts);
    }
}

ExpertCache::~ExpertCache() {
    if (copy_stream_ != nullptr) {
        (void)cudaStreamSynchronize(copy_stream_);
        (void)cudaStreamDestroy(copy_stream_);
    }
    for (auto e : {mirror_sent_[0], mirror_sent_[1], snapshot_ready_, evictions_sent_,
                   copies_landed_}) {
        if (e != nullptr) { (void)cudaEventDestroy(e); }
    }
    for (auto* m : mirror_) {
        if (m != nullptr) { (void)cudaFreeHost(m); }
    }
    if (usage_snapshot_ != nullptr) { (void)cudaFreeHost(usage_snapshot_); }
}

// Expert e's two entries in the current mirror: its slot when it is held, the bank otherwise.
void ExpertCache::write_entry(int layer, int expert) {
    std::size_t at = 0;
    for (int i = 0; i < layer; ++i) { at += 2 * static_cast<std::size_t>(layers_[i].experts); }
    const auto& l   = layers_[static_cast<std::size_t>(layer)];
    const auto e    = static_cast<std::size_t>(expert);
    const int slot  = l.slot_of[e];
    const auto* g   = l.bank_gate_up + e * l.gate_up;
    const auto* d   = l.bank_down + e * l.down;
    if (slot >= 0) {
        g = l.slot_base + static_cast<std::size_t>(slot) * (l.gate_up + l.down);
        d = g + l.gate_up;
    }
    mirror_[mirror_][at + e]                                       = g;
    mirror_[mirror_][at + static_cast<std::size_t>(l.experts) + e] = d;
}

// Sends the current mirror and switches to the other one, which takes its contents (after its own
// last copy has finished: the next send would otherwise race it).
void ExpertCache::publish_tables(cudaStream_t stream) {
    CUDA_CHECK(cudaMemcpyAsync(tables_.p, mirror_[mirror_], tables_.bytes, cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaEventRecord(mirror_sent_[mirror_], stream));
    const int next = 1 - mirror_;
    CUDA_CHECK(cudaEventSynchronize(mirror_sent_[next])); // sent rounds ago: done in practice
    std::memcpy(mirror_[next], mirror_[mirror_], table_entries_ * sizeof(void*));
    mirror_ = next;
}

void ExpertCache::between_rounds(cudaStream_t stream) {
    ++round_;
    if ((round_ & 1023U) == 0) { std::fprintf(stderr, "expert cache | %s\n", describe().c_str()); }
    // Land the swaps whose copies have finished: their entries now point at the slots.
    if (!pending_.empty() && cudaEventQuery(copies_landed_) == cudaSuccess) {
        for (const auto& p : pending_) {
            auto& l                                  = layers_[static_cast<std::size_t>(p.layer)];
            l.slot_of[static_cast<std::size_t>(p.expert)] = p.slot;
            l.expert_of[static_cast<std::size_t>(p.slot)] = p.expert;
            write_entry(p.layer, p.expert);
        }
        swaps_made_ += pending_.size();
        pending_.clear();
        publish_tables(stream);
    }
    if (rule_.every <= 0 || round_ % static_cast<std::uint64_t>(rule_.every) != 0) { return; }
    adapt(stream);
}

void ExpertCache::adapt(cudaStream_t stream) {
    // The counters of the rounds since the last snapshot, when that snapshot has landed.
    if (snapshot_pending_) {
        if (cudaEventQuery(snapshot_ready_) != cudaSuccess) { return; }
        snapshot_pending_ = false;
        std::size_t at    = 0;
        for (auto& l : layers_) {
            for (int e = 0; e < l.experts; ++e) {
                const double c = usage_snapshot_[at + static_cast<std::size_t>(e)];
                routed_ += c;
                if (l.slot_of[static_cast<std::size_t>(e)] >= 0) { held_ += c; }
                auto& h = l.heat[static_cast<std::size_t>(e)];
                h       = h * rule_.decay + c;
            }
            at += static_cast<std::size_t>(l.experts);
        }
        // Choose the swaps (none while the previous ones are in flight).
        if (pending_.empty() && slot_count_ > 0) {
            struct Swap {
                double gain;
                int layer, in, out;
            };
            std::vector<Swap> swaps;
            std::vector<std::pair<double, int>> cand, vict;
            for (int li = 0; li < static_cast<int>(layers_.size()); ++li) {
                const auto& l = layers_[static_cast<std::size_t>(li)];
                cand.clear();
                vict.clear();
                for (int e = 0; e < l.experts; ++e) {
                    const double h = l.heat[static_cast<std::size_t>(e)];
                    if (l.slot_of[static_cast<std::size_t>(e)] < 0) {
                        if (h >= rule_.min_count) { cand.emplace_back(h, e); }
                    } else {
                        vict.emplace_back(h, e);
                    }
                }
                if (cand.empty() || vict.empty()) { continue; }
                std::sort(cand.begin(), cand.end(), std::greater<>());
                const std::size_t n = std::min(cand.size(), vict.size());
                std::partial_sort(vict.begin(), vict.begin() + static_cast<std::ptrdiff_t>(n),
                                  vict.end());
                for (std::size_t i = 0; i < n; ++i) {
                    if (cand[i].first < vict[i].first + rule_.min_gain) { break; }
                    swaps.push_back({cand[i].first - vict[i].first, li, cand[i].second,
                                     vict[i].second});
                }
            }
            std::sort(swaps.begin(), swaps.end(),
                      [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
            if (swaps.size() > static_cast<std::size_t>(rule_.swaps)) {
                swaps.resize(static_cast<std::size_t>(rule_.swaps));
            }
            if (!swaps.empty()) {
                // Evictions first, on the rounds' stream: the leaving experts read the bank from
                // the next round on. Their slots are free once that table has been sent.
                for (const auto& s : swaps) {
                    auto& l          = layers_[static_cast<std::size_t>(s.layer)];
                    const int slot   = l.slot_of[static_cast<std::size_t>(s.out)];
                    l.slot_of[static_cast<std::size_t>(s.out)] = -1;
                    l.expert_of[static_cast<std::size_t>(slot)] = -1;
                    write_entry(s.layer, s.out);
                    pending_.push_back({s.layer, s.in, slot});
                }
                publish_tables(stream);
                CUDA_CHECK(cudaEventRecord(evictions_sent_, stream));
                // The newcomers' copies on the side stream, after the evictions' table (no round
                // after it reads those slots) and after every round already queued.
                CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, evictions_sent_, 0));
                for (const auto& p : pending_) {
                    const auto& l = layers_[static_cast<std::size_t>(p.layer)];
                    auto* slot    = l.slot_base + static_cast<std::size_t>(p.slot) * (l.gate_up + l.down);
                    const auto e  = static_cast<std::size_t>(p.expert);
                    CUDA_CHECK(cudaMemcpyAsync(slot, l.bank_gate_up + e * l.gate_up, l.gate_up,
                                               cudaMemcpyDefault, copy_stream_));
                    CUDA_CHECK(cudaMemcpyAsync(slot + l.gate_up, l.bank_down + e * l.down, l.down,
                                               cudaMemcpyDefault, copy_stream_));
                }
                CUDA_CHECK(cudaEventRecord(copies_landed_, copy_stream_));
            }
        }
    }
    // The next snapshot: the counters since now, then zero.
    CUDA_CHECK(cudaMemcpyAsync(usage_snapshot_, usage_.p, usage_.bytes, cudaMemcpyDeviceToHost,
                               stream));
    CUDA_CHECK(cudaMemsetAsync(usage_.p, 0, usage_.bytes, stream));
    CUDA_CHECK(cudaEventRecord(snapshot_ready_, stream));
    snapshot_pending_ = true;
}

std::string ExpertCache::describe() const {
    std::ostringstream o;
    o << slot_count_ << " of " << expert_count_ << " experts in VRAM ("
      << (slot_bytes_ >> 20) << " MiB), " << layers_.size() << " layers; held "
      << static_cast<int>(held_share() * 1000.0 + 0.5) / 10.0 << " % of " << routed_
      << " routed, " << swaps_made_ << " swaps";
    return o.str();
}

} // namespace ninferno::models::qwen3_5::execution
