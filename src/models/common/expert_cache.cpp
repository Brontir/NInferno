#include "models/common/expert_cache.h"

#include "artifact/materializer.h"

#include "core/format_facts.h"

#include <algorithm>
#include <filesystem>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninferno::models {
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

ExpertCache::ExpertCache(std::vector<ops::MoeWeights*> layers, std::size_t bytes, bool cpu_asked,
                         const artifact::MaterializedArtifact* backing) {
    if (layers.empty()) { throw std::invalid_argument("expert cache: no MoE layer"); }
    for (auto* w : layers) {
        const bool remote = backing != nullptr && backing->remote_place(w->gate_up.qdata) &&
                            backing->remote_place(w->down.qdata);
        if (!remote && (!host_memory(w->gate_up.qdata) || !host_memory(w->down.qdata))) {
            throw std::invalid_argument("expert cache: the expert banks are neither in mapped "
                                        "host memory nor left in the file");
        }
        Layer l;
        l.remote  = remote;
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
            l.bank[q] = remote ? nullptr : static_cast<const std::uint8_t*>(bases[q]);
            l.at[q]   = at;
            if (remote && l.plane[q] != 0) {
                const auto place = backing->remote_place(bases[q]);
                if (!place) {
                    throw std::invalid_argument("expert cache: a file-resident bank's plane "
                                                "outside the artifact's remote range");
                }
                l.fetch.offset[q]      = *place;
                l.fetch.plane_bytes[q] = l.plane[q];
                l.fetch.at[q]          = at;
            }
            at += aligned(l.plane[q]);
        }
        l.slot       = at;
        l.fetch.slot = remote ? at : 0;
        l.table_at   = table_entries_;
        l.slot_of.assign(static_cast<std::size_t>(l.experts), -1);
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
    // The first fill: experts 0.. of each layer (no profile: the device cache takes what the
    // conversation routes within its first rounds).
    for (auto& l : layers_) {
        // A file-resident layer starts empty: its first calls fetch what they route.
        for (std::size_t s = 0; !l.remote && s < l.expert_of.size(); ++s) {
            fill_slot(l, static_cast<int>(s), static_cast<int>(s));
            l.expert_of[s] = static_cast<int>(s);
            l.slot_of[s]   = static_cast<int>(s);
        }
    }
    std::vector<const std::uint8_t*> tables(table_entries_);
    for (int i = 0; i < static_cast<int>(layers_.size()); ++i) {
        for (int e = 0; e < layers_[static_cast<std::size_t>(i)].experts; ++e) {
            write_entry(tables, i, e);
        }
    }
    CUDA_CHECK(cudaMemcpy(tables_.p, tables.data(), tables_.bytes, cudaMemcpyHostToDevice));
    // The misses' staging (ops::MoeWeights::staging): slots of the largest expert, and the
    // call's tables for the most experts a layer has; shared by the layers, whose calls run one
    // after another on the stream.
    std::size_t largest = 0;
    int widest          = 0;
    bool any_remote     = false;
    for (const auto& l : layers_) {
        largest    = std::max(largest, l.slot);
        widest     = std::max(widest, l.experts);
        any_remote = any_remote || l.remote;
    }
    // Staging slots (kExpertStagingSlots, at most a layer's experts: a call misses no more): a
    // decode call's misses go to cache slots, so these serve prefill, whose misses beyond them
    // are read in place (256 against 64: prefill +2..+31 %). A file-resident layer's misses
    // cannot be read in place: a slot for each of its experts (Qwen3.8-Flash-Next's 512; the
    // plan, place_expert_offload, prices one whole layer's bank).
    const std::size_t staged =
        any_remote ? static_cast<std::size_t>(widest)
                   : std::min(kExpertStagingSlots, static_cast<std::size_t>(widest));
    staging_                 = DeviceBuffer(staged * largest);
    stats_                   = DeviceBuffer(8 * sizeof(unsigned long long));
    stage_plan_              = DeviceBuffer(65536);
    CUDA_CHECK(cudaMemset(stats_.p, 0, stats_.bytes));
    // Lab: the per-layer routing counts of the admitting calls (the expert popularity a cache of
    // K slots misses the tail of, #1570), written to the file at teardown.
    if (const char* path = std::getenv("NINFERNO_LAB_EXPERT_HISTOGRAM"); path != nullptr && *path) {
        histogram_path_   = path;
        std::size_t cells = 0;
        for (const auto& l : layers_) { cells += static_cast<std::size_t>(l.experts); }
        histogram_ = DeviceBuffer(cells * sizeof(unsigned));
        CUDA_CHECK(cudaMemset(histogram_.p, 0, histogram_.bytes));
    }
    // Lab: the admitting calls' expert sets in order (a reuse-distance law of the misses, #1570):
    // 32 Mi entries after a 4-byte cursor, written to the file at teardown.
    if (const char* path = std::getenv("NINFERNO_LAB_EXPERT_TRACE"); path != nullptr && *path) {
        trace_path_ = path;
        trace_ = DeviceBuffer(sizeof(unsigned) + (std::size_t{32} << 20) * sizeof(unsigned short));
        CUDA_CHECK(cudaMemset(trace_.p, 0, trace_.bytes));
    }
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&stats_host_), stats_.bytes));
    std::memset(stats_host_, 0, stats_.bytes);
    call_tables_ = DeviceBuffer(6 * static_cast<std::size_t>(widest) * sizeof(void*));
    // CPU experts (`cpu_asked`, ops/host_moe): of a staged call's misses the PCIe share
    // (kExpertPcieShare256 of 256) is copied, the rest computed by the pool (a worker a
    // physical core, at most 6), once a call has kExpertCpuMinMisses misses.
    // Off unless asked: the CPU's dots quantize the activations their own way (Q8_K), which moves
    // the output (RTX 3090, Qwen4 UD-Q4_K_M, 4 GiB cache: mean KLD 0.0125, top-1 95.7 % against
    // every expert on the GPU), and which experts miss depends on what earlier requests left in
    // the cache, so the output depends on history (AGENTS.md, deterministic decisions). Asked, it
    // runs unless a bank is an IQ codebook format of 3 bits or fewer: their CPU dots are
    // compute-bound and lost 2..18 % (UD-Q4_K_M's K-quant, IQ4_XS and Q8_0 banks gain 9..17 %).
    bool cpu = false;
    const bool any_file =
        std::any_of(layers_.begin(), layers_.end(), [](const Layer& l) { return l.remote; });
    if (cpu_asked && any_file) {
        std::fprintf(stderr, "expert cache | CPU experts off: some layers' banks stay in the "
                             "file (the CPU reads banks in memory)\n");
    } else if (cpu_asked) {
        const auto slow_on_cpu = [](QType q) {
            return q == QType::GGML_IQ3_XXS || q == QType::GGML_IQ3_S || q == QType::GGML_IQ2_XXS ||
                   q == QType::GGML_IQ2_XS || q == QType::GGML_IQ2_S || q == QType::GGML_IQ1_S ||
                   q == QType::GGML_IQ1_M;
        };
        // The pool computes with ggml's dots: a bank of another format (groupwise Q4/Q8) stays
        // on the GPU path.
        std::optional<QType> refused;
        for (const auto& l : layers_) {
            for (const Weight* w : {&l.weights->gate_up, &l.weights->down}) {
                if (slow_on_cpu(w->qtype) || !is_ggml_block(w->qtype)) { refused = w->qtype; }
            }
        }
        if (!ops::host_moe::available()) {
            std::fprintf(stderr, "expert cache | CPU experts off: this build has no CPU dots\n");
        } else if (refused) {
            const std::string name(format_facts(*refused).name);
            std::fprintf(stderr,
                         "expert cache | CPU experts off: a bank of %s (not a ggml block "
                         "format, or an IQ format of 3 bits or fewer)\n",
                         name.c_str());
        } else {
            cpu = true;
        }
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
        pool_ = std::make_unique<ops::host_moe::Pool>(std::move(views), 0);
        zero_ = DeviceBuffer(widest_plane);
        CUDA_CHECK(cudaMemset(zero_.p, 0, zero_.bytes));
        state_ = DeviceBuffer(2 * sizeof(unsigned));
        CUDA_CHECK(cudaMemset(state_.p, 0, state_.bytes));
    }
    // The file-resident layers' readers (#1574): a bounce slot per staging slot, 4 readers (a
    // warm page cache serves 2.6 MiB reads at 22 GB/s with 4 threads, about the PCIe rate).
    if (any_file) {
        std::vector<FetchLayer> fetch_layers;
        for (const auto& l : layers_) { fetch_layers.push_back(l.remote ? l.fetch : FetchLayer{}); }
        std::vector<FetchPiece> pieces;
        for (const auto& p : backing->remote_pieces()) {
            pieces.push_back({p.offset, p.bytes, p.file, p.file_offset});
        }
        fetch_       = std::make_unique<ExpertFetch>(backing->remote_files(), std::move(pieces),
                                                     std::move(fetch_layers), static_cast<int>(staged),
                                                     largest, 4);
        fetch_state_ = DeviceBuffer(2 * sizeof(unsigned));
        CUDA_CHECK(cudaMemset(fetch_state_.p, 0, fetch_state_.bytes));
    }
    // Attach: tables, staging and the CPU mailbox, per layer.
    for (auto& l : layers_) {
        auto* table                = static_cast<const std::uint8_t**>(tables_.p) + l.table_at;
        l.weights->gate_up_experts = table;
        l.weights->down_experts    = table + 3 * static_cast<std::size_t>(l.experts);
        l.weights->held_begin      = static_cast<const std::uint8_t*>(arena_.p);
        l.weights->held_end        = static_cast<const std::uint8_t*>(arena_.p) + slot_bytes_;
        l.weights->staging         = static_cast<std::uint8_t*>(staging_.p);
        l.weights->staging_bytes   = staging_.bytes;
        l.weights->call_tables     = static_cast<const std::uint8_t**>(call_tables_.p);
        l.weights->stage_stats     = static_cast<unsigned long long*>(stats_.p);
        if (histogram_.p != nullptr) {
            std::size_t at = 0;
            for (const auto& o : layers_) {
                if (&o == &l) { break; }
                at += static_cast<std::size_t>(o.experts);
            }
            l.weights->stage_histogram = static_cast<unsigned*>(histogram_.p) + at;
        }
        if (trace_.p != nullptr) {
            l.weights->stage_trace_cursor = static_cast<unsigned*>(trace_.p);
            l.weights->stage_trace =
                reinterpret_cast<unsigned short*>(static_cast<unsigned*>(trace_.p) + 1);
            l.weights->stage_trace_capacity = 32U << 20;
            l.weights->stage_trace_layer    = static_cast<int>(&l - layers_.data());
        }
        l.weights->stage_plan      = stage_plan_.p;
        l.weights->cpu_layer       = static_cast<int>(&l - layers_.data());
        if (l.remote) {
            l.weights->fetch_box    = fetch_->device_box();
            l.weights->fetch_bounce = fetch_->device_bounce();
            l.weights->fetch_state  = static_cast<unsigned*>(fetch_state_.p);
        }
        if (pool_) {
            l.weights->cpu_mailbox    = pool_->device_mailbox();
            l.weights->cpu_x_offset   = pool_->x_offset();
            l.weights->cpu_y_offset   = pool_->y_offset();
            l.weights->cpu_state      = static_cast<unsigned*>(state_.p);
            l.weights->zero_expert    = static_cast<const std::uint8_t*>(zero_.p);
            l.weights->pcie_share256  = kExpertPcieShare256;
            l.weights->cpu_min_misses = kExpertCpuMinMisses;
            l.weights->cpu_layer      = static_cast<int>(&l - layers_.data());
        }
    }
    // Prestaging (ops::MoePrestage, #1578): once a prefill-width call of layer i has launched its
    // expert stages, layer i + 1's misses are copied into the staging on a high-priority stream
    // beside layer i + 1's attention (copy and compute ran in series: 66 % of a 22K prefill's
    // kernel time on an RTX 4090 at a 6 GiB cache). The staging is the bank: no Device memory more.
    if (layers_.size() >= 2) {
        prestage_maps_  = DeviceBuffer(static_cast<std::size_t>(widest) * sizeof(int));
        prestage_plans_ = DeviceBuffer(std::size_t{65536});
        int lowest = 0, highest = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lowest, &highest));
        CUDA_CHECK(cudaStreamCreateWithPriority(&prestage_stream_, cudaStreamNonBlocking, highest));
        for (auto& e : prestage_events_) {
            CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        }
        prestage_.bank       = static_cast<std::uint8_t*>(staging_.p);
        prestage_.slots      = static_cast<int>(staged);
        prestage_.slot_bytes = largest;
        prestage_.slot_of    = static_cast<int*>(prestage_maps_.p);
        prestage_.plan       = prestage_plans_.p;
        prestage_.fork       = prestage_events_[0];
        prestage_.join       = prestage_events_[1];
        prestage_.stream     = prestage_stream_;
        for (std::size_t i = 0; i < layers_.size(); ++i) {
            auto* w          = layers_[i].weights;
            w->prestage      = &prestage_;
            w->prestage_next = i + 1 < layers_.size() ? layers_[i + 1].weights : nullptr;
        }
    }
    // The device-side cache (ops::MoeDeviceCache): a staged call admits the misses it copies,
    // CLOCK picks the slot.
    if (slot_count_ > 0) {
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
            for (int q = 0; q < 6; ++q) {
                c.bank[q]  = l.bank[q];
                c.plane[q] = l.plane[q];
            }
            dev_caches_.push_back(c);
            l.weights->device_cache = &dev_caches_.back();
        }
    }
    // The fills and uploads above run on the legacy stream at load; settle them before any
    // Engine stream (non-blocking, unordered against it) reads the cache.
    CUDA_CHECK(cudaDeviceSynchronize());
}

ExpertCache::~ExpertCache() {
    if (histogram_.p != nullptr && !histogram_path_.empty()) {
        std::vector<unsigned> counts(histogram_.bytes / sizeof(unsigned));
        if (cudaDeviceSynchronize() == cudaSuccess &&
            cudaMemcpy(counts.data(), histogram_.p, histogram_.bytes, cudaMemcpyDeviceToHost) ==
                cudaSuccess) {
            if (std::FILE* f = std::fopen(histogram_path_.c_str(), "w")) {
                std::fprintf(f, "layer,expert,calls\n");
                std::size_t at = 0;
                for (std::size_t i = 0; i < layers_.size(); ++i) {
                    for (int e = 0; e < layers_[i].experts; ++e) {
                        std::fprintf(f, "%zu,%d,%u\n", i, e, counts[at++]);
                    }
                }
                std::fclose(f);
            }
        }
    }
    if (trace_.p != nullptr && !trace_path_.empty()) {
        std::vector<unsigned char> bytes(trace_.bytes);
        if (cudaDeviceSynchronize() == cudaSuccess &&
            cudaMemcpy(bytes.data(), trace_.p, trace_.bytes, cudaMemcpyDeviceToHost) ==
                cudaSuccess) {
            if (std::FILE* f = std::fopen(trace_path_.c_str(), "wb")) {
                unsigned used = 0;
                std::memcpy(&used, bytes.data(), sizeof(used));
                used = std::min(used, 32U << 20);
                std::fwrite(bytes.data() + sizeof(unsigned), sizeof(unsigned short), used, f);
                std::fclose(f);
            }
        }
    }
    if (prestage_stream_ != nullptr) { (void)cudaStreamSynchronize(prestage_stream_); }
    for (auto e : prestage_events_) {
        if (e != nullptr) { (void)cudaEventDestroy(e); }
    }
    if (prestage_stream_ != nullptr) { (void)cudaStreamDestroy(prestage_stream_); }
    if (stats_host_ != nullptr) { (void)cudaFreeHost(stats_host_); }
}

// Expert e's six entries in `tables`: its slot's planes when it is held, the bank's otherwise (a
// plane the bank lacks stays null).
void ExpertCache::write_entry(std::vector<const std::uint8_t*>& tables, int layer,
                              int expert) const {
    const auto& l  = layers_[static_cast<std::size_t>(layer)];
    const auto e   = static_cast<std::size_t>(expert);
    const auto E   = static_cast<std::size_t>(l.experts);
    const int slot = l.slot_of[e];
    for (int q = 0; q < 6; ++q) {
        const std::uint8_t* p = nullptr;
        if (l.plane[q] != 0) {
            p = slot >= 0  ? l.slot_base + static_cast<std::size_t>(slot) * l.slot + l.at[q]
                : l.remote ? nullptr
                           : l.bank[q] + e * l.plane[q];
        }
        tables[l.table_at + static_cast<std::size_t>(q) * E + e] = p;
    }
}

// Copies expert e's planes from the mapped bank into slot `slot` (at load, on the legacy stream:
// the constructor settles it).
void ExpertCache::fill_slot(const Layer& l, int expert, int slot) const {
    auto* dst    = l.slot_base + static_cast<std::size_t>(slot) * l.slot;
    const auto e = static_cast<std::size_t>(expert);
    for (int q = 0; q < 6; ++q) {
        if (l.plane[q] == 0) { continue; }
        CUDA_CHECK(
            cudaMemcpy(dst + l.at[q], l.bank[q] + e * l.plane[q], l.plane[q], cudaMemcpyDefault));
    }
}

void ExpertCache::between_rounds(cudaStream_t stream) {
    ++round_;
    // The counters' snapshot (32 bytes) every 64 rounds, so /metrics is current on a fresh
    // server too; describe() logs it every 1024, 40 rounds after a snapshot has landed.
    if ((round_ & 63U) == 0) {
        CUDA_CHECK(
            cudaMemcpyAsync(stats_host_, stats_.p, stats_.bytes, cudaMemcpyDeviceToHost, stream));
    }
    if ((round_ & 1023U) == 40) { std::fprintf(stderr, "expert cache | %s\n", describe().c_str()); }
}

std::string ExpertCache::describe() const {
    std::ostringstream o;
    o << slot_count_ << " of " << expert_count_ << " experts in VRAM (" << (slot_bytes_ >> 20)
      << " MiB), " << layers_.size() << " layers";
    if (stats_host_ != nullptr && stats_host_[1] > 0) {
        const double d = static_cast<double>(stats_host_[1]);
        o << "; decode calls " << stats_host_[0] << ": per call "
          << d / static_cast<double>(stats_host_[0]) << " distinct experts, held "
          << static_cast<int>(1000.0 * (d - stats_host_[2] - stats_host_[3]) / d) / 10.0
          << " %, PCIe " << static_cast<int>(1000.0 * stats_host_[2] / d) / 10.0 << " %, CPU "
          << static_cast<int>(1000.0 * stats_host_[3] / d) / 10.0 << " %";
    }
    if (stats_host_ != nullptr && stats_host_[5] > 0) {
        const double d = static_cast<double>(stats_host_[5]);
        o << "; prefill calls " << stats_host_[4] << ": PCIe "
          << static_cast<int>(1000.0 * stats_host_[6] / d) / 10.0 << " %";
    }
    if (fetch_) {
        const auto file =
            std::count_if(layers_.begin(), layers_.end(), [](const Layer& l) { return l.remote; });
        o << "; " << file << " layers' banks in the file, " << fetch_->experts_read()
          << " experts read (" << (fetch_->bytes_read() >> 20) << " MiB) in " << fetch_->calls()
          << " calls, " << (fetch_->calls() > 0 ? fetch_->call_ns() / fetch_->calls() / 1000 : 0)
          << " us a call";
    }
    if (pool_) {
        o << "; CPU " << pool_->threads() << " threads, " << pool_->calls() << " calls, "
          << pool_->experts_computed() << " experts, PCIe share " << kExpertPcieShare256 << "/256";
    }
    return o.str();
}

void ExpertCache::report(RuntimeStats& out) const noexcept {
    out.expert_cache       = true;
    out.expert_cache_slots = slot_count_;
    if (stats_host_ == nullptr) { return; }
    out.expert_cache_staged_calls         = stats_host_[0];
    out.expert_cache_call_experts         = stats_host_[1];
    out.expert_cache_pcie_experts         = stats_host_[2];
    out.expert_cache_cpu_experts          = stats_host_[3];
    out.expert_cache_prefill_staged_calls = stats_host_[4];
    out.expert_cache_prefill_call_experts = stats_host_[5];
    out.expert_cache_prefill_pcie_experts = stats_host_[6];
    out.expert_cache_prefill_cpu_experts  = stats_host_[7];
}

} // namespace ninferno::models
