#include "models/qwen3_5/execution/expert_cache.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace ninferno::models::qwen3_5::execution {
namespace {

bool host_memory(const void* p) {
    cudaPointerAttributes a{};
    if (cudaPointerGetAttributes(&a, p) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return a.type == cudaMemoryTypeHost;
}

std::size_t aligned(std::size_t b) { return (b + 255) & ~std::size_t(255); }

} // namespace

ExpertCache::ExpertCache(std::vector<ops::MoeWeights*> layers, std::size_t bytes,
                         ExpertCacheRule rule)
    : rule_(rule) {
    if (layers.empty()) { throw std::invalid_argument("expert cache: no MoE layer"); }
    for (auto* w : layers) {
        if (!host_memory(w->gate_up.qdata) || !host_memory(w->down.qdata)) {
            throw std::invalid_argument("expert cache: the expert banks are not in mapped host "
                                        "memory");
        }
        Layer l;
        l.weights = w;
        l.experts = w->router.n;
        // Throws for a bank that does not relocate.
        const auto g         = ops::moe_expert_plane_bytes(w->gate_up, l.experts);
        const auto d         = ops::moe_expert_plane_bytes(w->down, l.experts);
        const void* bases[6] = {w->gate_up.qdata, w->gate_up.qhigh, w->gate_up.scales,
                                w->down.qdata,    w->down.qhigh,    w->down.scales};
        std::size_t at       = 0;
        for (int q = 0; q < 6; ++q) {
            l.plane[q] =
                q < 3 ? g[static_cast<std::size_t>(q)] : d[static_cast<std::size_t>(q - 3)];
            l.bank[q] = static_cast<const std::uint8_t*>(bases[q]);
            l.at[q]   = at;
            at += aligned(l.plane[q]);
        }
        l.slot     = at;
        l.table_at = table_entries_;
        l.slot_of.assign(static_cast<std::size_t>(l.experts), -1);
        l.heat.assign(static_cast<std::size_t>(l.experts), 0.0);
        expert_count_ += static_cast<std::size_t>(l.experts);
        table_entries_ += 6 * static_cast<std::size_t>(l.experts);
        layers_.push_back(std::move(l));
    }
    // Slots: the bytes split evenly over the layers, whole experts (a slot keeps its layer's
    // size: an expert only ever moves into a slot of its own layer).
    const std::size_t per_layer = bytes / layers_.size();
    std::size_t arena           = 0;
    std::vector<std::size_t> offset(layers_.size());
    for (std::size_t i = 0; i < layers_.size(); ++i) {
        auto& l = layers_[i];
        const auto n =
            std::min<std::size_t>(per_layer / l.slot, static_cast<std::size_t>(l.experts));
        l.expert_of.assign(n, -1);
        offset[i] = arena;
        arena += n * l.slot;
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
    CUDA_CHECK(
        cudaMallocHost(reinterpret_cast<void**>(&usage_snapshot_), expert_count_ * sizeof(float)));
    CUDA_CHECK(cudaEventCreateWithFlags(&snapshot_ready_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&evictions_sent_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&copies_landed_, cudaEventDisableTiming));
    CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking));

    // The first fill: experts 0.. of each layer (no profile yet; the adaptive rule moves the
    // cache to what the conversation routes within its first rounds).
    for (auto& l : layers_) {
        for (std::size_t s = 0; s < l.expert_of.size(); ++s) {
            fill_slot(l, static_cast<int>(s), static_cast<int>(s), nullptr);
            l.expert_of[s] = static_cast<int>(s);
            l.slot_of[s]   = static_cast<int>(s);
        }
    }
    for (int i = 0; i < static_cast<int>(layers_.size()); ++i) {
        for (int e = 0; e < layers_[static_cast<std::size_t>(i)].experts; ++e) {
            write_entry(i, e);
        }
    }
    std::memcpy(mirror_[1], mirror_[0], table_entries_ * sizeof(void*));
    CUDA_CHECK(cudaMemcpy(tables_.p, mirror_[0], tables_.bytes, cudaMemcpyHostToDevice));
    // The misses' staging (ops::MoeWeights::staging): 64 slots of the largest expert, and the
    // call's tables for the most experts a layer has; shared by the layers, whose calls run one
    // after another on the stream.
    std::size_t largest = 0;
    int widest          = 0;
    for (const auto& l : layers_) {
        largest = std::max(largest, l.slot);
        widest  = std::max(widest, l.experts);
    }
    // Staging slots (NINFERNO_EXPERT_STAGING_SLOTS, default 256): a decode call's misses go to
    // cache slots, so these serve prefill, whose misses beyond them are read in place.
    const char* slots_env = std::getenv("NINFERNO_EXPERT_STAGING_SLOTS");
    const std::size_t staging_slots =
        slots_env != nullptr ? std::max<std::size_t>(1, std::strtoull(slots_env, nullptr, 10))
                             : 256;
    staging_    = DeviceBuffer(staging_slots * largest);
    stats_      = DeviceBuffer(4 * sizeof(unsigned long long));
    stage_plan_ = DeviceBuffer(65536);
    CUDA_CHECK(cudaMemset(stats_.p, 0, stats_.bytes));
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&stats_host_), stats_.bytes));
    std::memset(stats_host_, 0, stats_.bytes);
    call_tables_ = DeviceBuffer(6 * static_cast<std::size_t>(widest) * sizeof(void*));
    // CPU experts (NINFERNO_EXPERT_CPU=1, ops/host_moe): of a staged call's misses the PCIe
    // share (NINFERNO_EXPERT_PCIE_SHARE, of 256; default 64) is copied, the rest computed by the
    // pool (NINFERNO_EXPERT_CPU_THREADS workers).
    // Off unless asked: a missed expert computed by the CPU (ggml dots on quantized activations)
    // differs in its last bits from the GPU's, and which experts miss depends on what earlier
    // requests left in the cache, so the output would depend on history (AGENTS.md, deterministic
    // decisions). "1" turns it on unless a bank is a 3-bit-or-below IQ format (Q4_K/Q5_K/Q6_K:
    // +9..17 % on 12-24 GB cards; IQ formats are compute-bound on the CPU and lost 2..18 %);
    // "force" for any format.
    const char* cpu_env = std::getenv("NINFERNO_EXPERT_CPU");
    bool cpu            = false;
    if (cpu_env != nullptr && (cpu_env[0] == '1' || std::strcmp(cpu_env, "force") == 0)) {
        // Not a 3-bit-or-below IQ codebook format (their CPU dots are compute-bound: UD-IQ3_XXS
        // lost 2..18 %). UD-Q4_K_M mixes K-quants with IQ4_XS and Q8_0 banks: all fine.
        const auto k_quant = [](QType q) {
            return !(q == QType::GGML_IQ3_XXS || q == QType::GGML_IQ3_S ||
                     q == QType::GGML_IQ2_XXS || q == QType::GGML_IQ2_XS ||
                     q == QType::GGML_IQ2_S || q == QType::GGML_IQ1_S || q == QType::GGML_IQ1_M);
        };
        cpu         = ops::host_moe::available() && !layers_.empty();
        int refused = -1;
        for (const auto& l : layers_) {
            for (const Weight* w : {&l.weights->gate_up, &l.weights->down}) {
                if (cpu_env[0] == '1' && !k_quant(w->qtype)) refused = static_cast<int>(w->qtype);
            }
        }
        if (!ops::host_moe::available()) {
            std::fprintf(stderr, "expert cache | CPU experts off: this build has no CPU dots\n");
        } else if (refused >= 0) {
            std::fprintf(stderr,
                         "expert cache | CPU experts off: a bank of format %d (an IQ format "
                         "of 3 bits or fewer)\n",
                         refused);
        }
        cpu = cpu && refused < 0;
    }
    if (cpu) {
        std::vector<ops::host_moe::Layer> views;
        std::size_t widest_plane = 0;
        for (const auto& l : layers_) {
            ops::host_moe::Layer v;
            const auto bank = [&](const Weight& w, int first) {
                ops::host_moe::Bank b;
                b.format = w.qtype;
                b.layout = w.layout;
                b.k      = w.padded_shape[1];
                b.rows   = w.n / l.experts;
                for (int q = 0; q < 3; ++q) {
                    b.plane[q]       = l.plane[first + q] != 0 ? l.bank[first + q] : nullptr;
                    b.plane_bytes[q] = l.plane[first + q];
                    widest_plane     = std::max(widest_plane, l.plane[first + q]);
                }
                return b;
            };
            v.gate_up = bank(l.weights->gate_up, 0);
            v.down    = bank(l.weights->down, 3);
            v.hidden  = l.weights->down.n / l.experts;
            v.inter   = l.weights->gate_up.n / l.experts / 2;
            views.push_back(v);
        }
        const char* threads_env = std::getenv("NINFERNO_EXPERT_CPU_THREADS");
        pool_                   = std::make_unique<ops::host_moe::Pool>(
            std::move(views), threads_env != nullptr ? std::atoi(threads_env) : 0);
        zero_ = DeviceBuffer(widest_plane);
        CUDA_CHECK(cudaMemset(zero_.p, 0, zero_.bytes));
        state_ = DeviceBuffer(2 * sizeof(unsigned));
        CUDA_CHECK(cudaMemset(state_.p, 0, state_.bytes));
        const char* share_env = std::getenv("NINFERNO_EXPERT_PCIE_SHARE");
        pcie_share256_        = share_env != nullptr ? std::atoi(share_env) : 64;
        const char* min_env   = std::getenv("NINFERNO_EXPERT_CPU_MIN_MISSES");
        cpu_min_misses_       = min_env != nullptr ? std::atoi(min_env) : 4;
    }
    // Attach: tables, counters and staging, per layer (NINFERNO_EXPERT_STAGING=0 leaves the
    // misses read in place: the A/B of the staging).
    const char* staging_env = std::getenv("NINFERNO_EXPERT_STAGING");
    const bool staged       = staging_env == nullptr || staging_env[0] != '0';
    std::size_t counters    = 0;
    for (auto& l : layers_) {
        auto* table                = static_cast<const std::uint8_t**>(tables_.p) + l.table_at;
        l.weights->gate_up_experts = table;
        l.weights->down_experts    = table + 3 * static_cast<std::size_t>(l.experts);
        l.weights->expert_usage    = static_cast<float*>(usage_.p) + counters;
        l.weights->held_begin      = static_cast<const std::uint8_t*>(arena_.p);
        l.weights->held_end        = static_cast<const std::uint8_t*>(arena_.p) + slot_bytes_;
        l.weights->staging         = staged ? static_cast<std::uint8_t*>(staging_.p) : nullptr;
        l.weights->staging_bytes   = staging_.bytes;
        l.weights->call_tables     = static_cast<const std::uint8_t**>(call_tables_.p);
        l.weights->stage_stats     = static_cast<unsigned long long*>(stats_.p);
        l.weights->stage_plan      = stage_plan_.p;
        if (pool_) {
            l.weights->cpu_mailbox    = pool_->device_mailbox();
            l.weights->cpu_x_offset   = pool_->x_offset();
            l.weights->cpu_y_offset   = pool_->y_offset();
            l.weights->cpu_state      = static_cast<unsigned*>(state_.p);
            l.weights->zero_expert    = static_cast<const std::uint8_t*>(zero_.p);
            l.weights->pcie_share256  = pcie_share256_;
            l.weights->cpu_min_misses = cpu_min_misses_;
            l.weights->cpu_layer      = static_cast<int>(&l - layers_.data());
        }
        counters += static_cast<std::size_t>(l.experts);
    }
    // The device-side cache (ops::MoeDeviceCache), the default: a staged call admits the misses it
    // copies, CLOCK picks the slot. NINFERNO_EXPERT_CACHE_POLICY=strata keeps the host's adaptive
    // rule instead (CLOCK held 83 % against 75 % of a call's experts at 4 GiB, +11..27 % tok/s on
    // RTX 3060/3090/4090/5090).
    const char* policy = std::getenv("NINFERNO_EXPERT_CACHE_POLICY");
    if ((policy == nullptr || std::string(policy) != "strata") && slot_count_ > 0) {
        device_mode_     = true;
        rule_.every      = 0;
        std::size_t ints = 0, bytes = 0;
        for (const auto& l : layers_) {
            ints += static_cast<std::size_t>(l.experts) + l.expert_of.size() + 1;
            bytes += l.expert_of.size();
        }
        clock_ints_  = DeviceBuffer(ints * sizeof(int));
        clock_bytes_ = DeviceBuffer(std::max<std::size_t>(bytes, 1));
        CUDA_CHECK(cudaMemset(clock_bytes_.p, 0, clock_bytes_.bytes));
        dev_caches_.reserve(layers_.size());
        auto* ip = static_cast<int*>(clock_ints_.p);
        auto* bp = static_cast<unsigned char*>(clock_bytes_.p);
        for (auto& l : layers_) {
            ops::MoeDeviceCache c;
            c.slots   = static_cast<int>(l.expert_of.size());
            c.slot_of = ip;
            CUDA_CHECK(cudaMemcpy(ip, l.slot_of.data(), l.slot_of.size() * sizeof(int),
                                  cudaMemcpyHostToDevice));
            ip += l.experts;
            c.expert_of = ip;
            CUDA_CHECK(cudaMemcpy(ip, l.expert_of.data(), l.expert_of.size() * sizeof(int),
                                  cudaMemcpyHostToDevice));
            ip += l.expert_of.size();
            c.hand = ip;
            CUDA_CHECK(cudaMemset(ip, 0, sizeof(int)));
            ip += 1;
            c.ref = bp;
            bp += l.expert_of.size();
            c.slot_base  = l.slot_base;
            c.slot_bytes = l.slot;
            // A/B switch: NINFERNO_EXPERT_PREFILL_ADMIT, the widest call (assignments) that admits.
            if (const char* admit = std::getenv("NINFERNO_EXPERT_PREFILL_ADMIT");
                admit != nullptr) {
                c.admit_assignments = std::atoi(admit);
            }
            for (int q = 0; q < 6; ++q) {
                c.bank[q]  = l.bank[q];
                c.plane[q] = l.plane[q];
            }
            dev_caches_.push_back(c);
            l.weights->device_cache = &dev_caches_.back();
            l.weights->expert_usage = nullptr;
        }
    }
}

ExpertCache::~ExpertCache() {
    if (copy_stream_ != nullptr) {
        (void)cudaStreamSynchronize(copy_stream_);
        (void)cudaStreamDestroy(copy_stream_);
    }
    for (auto e :
         {mirror_sent_[0], mirror_sent_[1], snapshot_ready_, evictions_sent_, copies_landed_}) {
        if (e != nullptr) { (void)cudaEventDestroy(e); }
    }
    for (auto* m : mirror_) {
        if (m != nullptr) { (void)cudaFreeHost(m); }
    }
    if (usage_snapshot_ != nullptr) { (void)cudaFreeHost(usage_snapshot_); }
    if (stats_host_ != nullptr) { (void)cudaFreeHost(stats_host_); }
}

// Expert e's six entries in the current mirror: its slot's planes when it is held, the bank's
// otherwise (a plane the bank lacks stays null).
void ExpertCache::write_entry(int layer, int expert) {
    const auto& l  = layers_[static_cast<std::size_t>(layer)];
    const auto e   = static_cast<std::size_t>(expert);
    const auto E   = static_cast<std::size_t>(l.experts);
    const int slot = l.slot_of[e];
    for (int q = 0; q < 6; ++q) {
        const std::uint8_t* p = nullptr;
        if (l.plane[q] != 0) {
            p = slot >= 0 ? l.slot_base + static_cast<std::size_t>(slot) * l.slot + l.at[q]
                          : l.bank[q] + e * l.plane[q];
        }
        mirror_[current_][l.table_at + static_cast<std::size_t>(q) * E + e] = p;
    }
}

// Copies expert e's planes from the mapped bank into slot `slot` (on `stream`, or synchronously
// when it is null).
void ExpertCache::fill_slot(const Layer& l, int expert, int slot, cudaStream_t stream) {
    auto* dst    = l.slot_base + static_cast<std::size_t>(slot) * l.slot;
    const auto e = static_cast<std::size_t>(expert);
    for (int q = 0; q < 6; ++q) {
        if (l.plane[q] == 0) { continue; }
        if (stream != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(dst + l.at[q], l.bank[q] + e * l.plane[q], l.plane[q],
                                       cudaMemcpyDefault, stream));
        } else {
            CUDA_CHECK(cudaMemcpy(dst + l.at[q], l.bank[q] + e * l.plane[q], l.plane[q],
                                  cudaMemcpyDefault));
        }
    }
}

// Sends the current mirror and switches to the other one, which takes its contents (after its own
// last copy has finished: the next send would otherwise race it).
void ExpertCache::publish_tables(cudaStream_t stream) {
    CUDA_CHECK(cudaMemcpyAsync(tables_.p, mirror_[current_], tables_.bytes, cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaEventRecord(mirror_sent_[current_], stream));
    const int next = 1 - current_;
    CUDA_CHECK(cudaEventSynchronize(mirror_sent_[next])); // sent rounds ago: done in practice
    std::memcpy(mirror_[next], mirror_[current_], table_entries_ * sizeof(void*));
    current_ = next;
}

void ExpertCache::between_rounds(cudaStream_t stream) {
    ++round_;
    if (device_mode_ && (round_ & 1023U) == 1000) {
        CUDA_CHECK(
            cudaMemcpyAsync(stats_host_, stats_.p, stats_.bytes, cudaMemcpyDeviceToHost, stream));
    }
    if ((round_ & 1023U) == 0) { std::fprintf(stderr, "expert cache | %s\n", describe().c_str()); }
    // Land the swaps whose copies have finished: their entries now point at the slots.
    if (!pending_.empty() && cudaEventQuery(copies_landed_) == cudaSuccess) {
        for (const auto& p : pending_) {
            auto& l = layers_[static_cast<std::size_t>(p.layer)];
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
    // The counters of the rounds since the last snapshot, once that snapshot has landed.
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
                    swaps.push_back(
                        {cand[i].first - vict[i].first, li, cand[i].second, vict[i].second});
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
                    auto& l        = layers_[static_cast<std::size_t>(s.layer)];
                    const int slot = l.slot_of[static_cast<std::size_t>(s.out)];
                    l.slot_of[static_cast<std::size_t>(s.out)]  = -1;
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
                    fill_slot(layers_[static_cast<std::size_t>(p.layer)], p.expert, p.slot,
                              copy_stream_);
                }
                CUDA_CHECK(cudaEventRecord(copies_landed_, copy_stream_));
            }
        }
    }
    // The next snapshot: the counters since now, then zero.
    CUDA_CHECK(
        cudaMemcpyAsync(usage_snapshot_, usage_.p, usage_.bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemsetAsync(usage_.p, 0, usage_.bytes, stream));
    CUDA_CHECK(
        cudaMemcpyAsync(stats_host_, stats_.p, stats_.bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaEventRecord(snapshot_ready_, stream));
    snapshot_pending_ = true;
}

std::string ExpertCache::describe() const {
    std::ostringstream o;
    o << slot_count_ << " of " << expert_count_ << " experts in VRAM (" << (slot_bytes_ >> 20)
      << " MiB), " << layers_.size() << " layers; held "
      << static_cast<double>(static_cast<int>(held_share() * 1000.0 + 0.5)) / 10.0 << " % of "
      << routed_ << " routed, " << swaps_made_ << " swaps";
    if (stats_host_ != nullptr && stats_host_[1] > 0) {
        const double d = static_cast<double>(stats_host_[1]);
        o << "; staged calls " << stats_host_[0] << ": per call "
          << d / static_cast<double>(stats_host_[0]) << " distinct experts, held "
          << static_cast<int>(1000.0 * (d - stats_host_[2] - stats_host_[3]) / d) / 10.0
          << " %, PCIe " << static_cast<int>(1000.0 * stats_host_[2] / d) / 10.0 << " %, CPU "
          << static_cast<int>(1000.0 * stats_host_[3] / d) / 10.0 << " %";
    }
    if (pool_) {
        o << "; CPU " << pool_->threads() << " threads, " << pool_->calls() << " calls, "
          << pool_->experts_computed() << " experts, PCIe share " << pcie_share256_ << "/256";
    }
    return o.str();
}

} // namespace ninferno::models::qwen3_5::execution
