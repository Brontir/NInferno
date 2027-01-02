#include "models/common/expert_cache.h"

#include "artifact/materializer.h"

#include "core/format_facts.h"

#include <algorithm>
#include <array>
#include <filesystem>
#include <functional>
#include <cstdio>
#include <cstring>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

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

ExpertCache::ExpertCache(std::vector<ops::MoeWeights*> layers, std::size_t keys_only,
                         std::size_t bytes, bool cpu_asked,
                         const artifact::MaterializedArtifact* backing, bool relu2,
                         float relu2_clamp) {
    if (layers.empty()) { throw std::invalid_argument("expert cache: no MoE layer"); }
    for (auto* w : layers) {
        std::vector<const Weight*> banks = {&w->gate_up, &w->down};
        if (w->up.qdata != nullptr) { banks.push_back(&w->up); }
        const bool remote =
            backing != nullptr && std::ranges::all_of(banks, [&](const Weight* bank) {
                return backing->remote_place(bank->qdata).has_value();
            });
        if (!remote && !std::ranges::all_of(
                           banks, [](const Weight* bank) { return host_memory(bank->qdata); })) {
            throw std::invalid_argument("expert cache: the expert banks are neither in mapped "
                                        "host memory nor left in the file");
        }
        Layer l;
        l.remote  = remote;
        l.weights = w;
        l.experts = w->router.n;
        // Throws for a bank that does not relocate.
        l.slot = ops::moe_expert_slot(*w, l.experts);
        for (std::size_t q = 0; q < l.slot.plane.size(); ++q) {
            if (l.slot.plane[q] == 0) { continue; }
            const Weight& bank = *banks[q / 3];
            const void* base   = q % 3 == 0 ? bank.qdata : q % 3 == 1 ? bank.qhigh : bank.scales;
            l.whole[q]         = static_cast<std::size_t>(l.experts) * l.slot.plane[q];
            if (q % 3 == 2 && ops::moe_shares_scale_tiles(bank, l.experts)) {
                if (remote) {
                    throw std::invalid_argument(
                        "expert cache: the experts of an NVFP4 file end inside a scale tile of 128 "
                        "rows, and a layer left in the file cannot lay its scales out anew");
                }
                l.whole[q] = ops::moe_expert_plane_bytes(bank, 1)[2]; // as one expert
            }
            if (!remote) {
                l.bank[q] = static_cast<const std::uint8_t*>(base);
                continue;
            }
            const auto place = backing->remote_place(base);
            if (!place) {
                throw std::invalid_argument("expert cache: a file-resident bank's plane "
                                            "outside the artifact's remote range");
            }
            l.fetch.offset[q]      = *place;
            l.fetch.plane_bytes[q] = l.slot.plane[q];
            l.fetch.at[q]          = l.slot.at[q];
        }
        l.fetch.slot = remote ? l.slot.bytes : 0;
        l.table_at   = table_entries_;
        l.slot_of.assign(static_cast<std::size_t>(l.experts), -1);
        expert_count_ += static_cast<std::size_t>(l.experts);
        table_entries_ += ops::kExpertPlanes * static_cast<std::size_t>(l.experts);
        layers_.push_back(std::move(l));
    }
    // Slots: the same share of every layer's experts, whole ones (a slot keeps its layer's size: an
    // expert only ever moves into a slot of its own layer). Not the same bytes: a miss costs its
    // expert's bytes and a slot takes them, so what counts is how often an expert is asked for. An
    // MTP block with 16-bit experts beside NVFP4 layers held 15 % of them by bytes, and missed
    // nearly every one.
    std::size_t banks_bytes = 0;
    for (const auto& l : layers_) {
        banks_bytes += static_cast<std::size_t>(l.experts) * l.slot.bytes;
    }
    const double share =
        std::min(1.0, static_cast<double>(bytes) / static_cast<double>(banks_bytes));
    const bool in_memory =
        std::none_of(layers_.begin(), layers_.end(), [](const Layer& l) { return l.remote; });
    if (bytes >= planes_bytes() && in_memory && !cpu_asked) {
        place_banks(backing);
        return;
    }
    own_scale_tiles();
    std::size_t arena = 0;
    std::vector<std::size_t> offset(layers_.size());
    for (std::size_t i = 0; i < layers_.size(); ++i) {
        auto& l = layers_[i];
        const auto n = static_cast<std::size_t>(share * l.experts);
        l.expert_of.assign(n, -1);
        offset[i] = arena;
        arena += n * l.slot.bytes;
        slot_count_ += n;
    }
    slot_bytes_ = arena;
    // A slot lent comes back from its bank in host memory, which a layer in the file has not.
    lendable_ = arena;
    for (std::size_t i = layers_.size(); i-- > 0;) {
        if (layers_[i].remote) { lendable_ = offset[i]; }
    }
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
    // after another on the stream. One layer larger than every other does not count: it stages as
    // many of its experts as fit. The MTP block of an NVFP4 file has 16-bit experts, four times the
    // trunk's: slots of its size took 1.6 GiB for one layer of 41 (Qwen3.6 35B), which the plan
    // (place_expert_offload) does not count and the start did not have.
    std::vector<std::size_t> sizes;
    int widest          = 0;
    bool any_remote     = false;
    for (const auto& l : layers_) {
        sizes.push_back(l.slot.bytes);
        widest     = std::max(widest, l.experts);
        any_remote = any_remote || l.remote;
    }
    std::ranges::sort(sizes, std::greater{});
    // Every miss of a layer in the file goes through a slot.
    const std::size_t largest = sizes[!any_remote && sizes.size() > 2 ? 1 : 0];
    // Staging slots (kExpertStagingSlots, at most a layer's experts: a call misses no more): a
    // decode call's misses go to cache slots, so these serve prefill, whose misses beyond them
    // are read in place (256 against 64: prefill +2..+31 %). A file-resident layer's misses
    // cannot be read in place: a slot for each of its experts (Qwen3.8-Flash-Next's 512; the
    // plan, place_expert_offload, prices one whole layer's bank).
    const std::size_t staged =
        any_remote ? static_cast<std::size_t>(widest)
                   : std::min(kExpertStagingSlots, static_cast<std::size_t>(widest));
    staging_                 = DeviceBuffer(staged * largest);
    stats_                   = DeviceBuffer(2 * kStageCounters * sizeof(unsigned long long));
    stage_plan_              = DeviceBuffer(ops::kMoeStagePlanBytes);
    prefetch_plan_           = DeviceBuffer(ops::kMoeStagePlanBytes);
    CUDA_CHECK(cudaMemset(stats_.p, 0, stats_.bytes));
    stats_memory_.emplace(stats_.bytes);
    stats_host_ = static_cast<unsigned long long*>(stats_memory_->data());
    std::memset(stats_host_, 0, stats_.bytes);
    call_tables_ =
        DeviceBuffer(ops::kExpertPlanes * static_cast<std::size_t>(widest) * sizeof(void*));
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
        const bool halves = std::ranges::any_of(
            layers_, [](const Layer& l) { return l.weights->up.qdata != nullptr; });
        for (const auto& l : layers_) {
            for (const Weight* w : {&l.weights->gate_up, &l.weights->down, &l.weights->up}) {
                if (w->qdata == nullptr) { continue; }
                // MXFP4 banks are read as ggml's block_mxfp4 rows (ggml_published_row).
                const bool mxfp4 = w->qtype == QType::MXFP4;
                if (slow_on_cpu(w->qtype) || (!is_ggml_block(w->qtype) && !mxfp4)) {
                    refused = w->qtype;
                }
            }
        }
        if (!ops::host_moe::available()) {
            std::fprintf(stderr, "expert cache | CPU experts off: this build has no CPU dots\n");
        } else if (halves) {
            std::fprintf(stderr, "expert cache | CPU experts off: the experts' gate and up "
                                 "matrices have two formats (the CPU reads them as one bank)\n");
        } else if (refused) {
            const std::string name(format_facts(*refused).name);
            std::fprintf(stderr,
                         "expert cache | CPU experts off: a bank of %s (not a ggml block "
                         "format or MXFP4, or an IQ format of 3 bits or fewer)\n",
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
                    b.plane[q]       = l.slot.plane[first + q] != 0 ? l.bank[first + q] : nullptr;
                    b.plane_bytes[q] = l.slot.plane[first + q];
                    widest_plane     = std::max(widest_plane, l.slot.plane[first + q]);
                }
                return b;
            };
            v.gate_up = bank(l.weights->gate_up, 0);
            v.down    = bank(l.weights->down, 3);
            v.hidden  = l.weights->down.n / l.experts;
            v.inter       = l.weights->gate_up.n / l.experts / (relu2 ? 1 : 2);
            v.relu2       = relu2;
            v.relu2_clamp = relu2_clamp;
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
    place_divisors(backing);
    // Attach: tables, staging and the CPU mailbox, per layer.
    for (auto& l : layers_) {
        auto* table                = static_cast<const std::uint8_t**>(tables_.p) + l.table_at;
        l.weights->gate_up_experts = table;
        l.weights->down_experts    = table + 3 * static_cast<std::size_t>(l.experts);
        if (l.weights->up.qdata != nullptr) {
            l.weights->up_experts = table + 6 * static_cast<std::size_t>(l.experts);
        }
        l.weights->held_begin      = static_cast<const std::uint8_t*>(arena_.p);
        l.weights->held_end        = static_cast<const std::uint8_t*>(arena_.p) + slot_bytes_;
        l.weights->staging         = static_cast<std::uint8_t*>(staging_.p);
        l.weights->staging_bytes   = staging_.bytes;
        l.weights->call_tables     = static_cast<const std::uint8_t**>(call_tables_.p);
        l.weights->stage_stats     = static_cast<unsigned long long*>(stats_.p);
        l.weights->stage_plan      = stage_plan_.p;
        l.weights->prefetch_plan   = prefetch_plan_.p;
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
        prestage_plans_ = DeviceBuffer(ops::kMoeStagePlanBytes);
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
        // None for a block that computes no experts in a prompt's call: nobody would take the
        // copies, and the next round's graph would read the staging while they write it.
        const std::size_t computed = layers_.size() - std::min(keys_only, layers_.size());
        for (std::size_t i = 0; i < layers_.size(); ++i) {
            auto* w          = layers_[i].weights;
            w->prestage      = &prestage_;
            w->prestage_next = i + 1 < computed ? layers_[i + 1].weights : nullptr;
        }
    }
    // The device-side cache (ops::MoeDeviceCache): a staged call admits the misses it copies,
    // the coldest expert's slot takes them.
    if (slot_count_ > 0) {
        std::size_t ints = 0;
        for (const auto& l : layers_) {
            ints += static_cast<std::size_t>(l.experts) + l.expert_of.size() + 1;
        }
        books_ = DeviceBuffer(ints * sizeof(int));
        heat_  = DeviceBuffer(expert_count_ * sizeof(float));
        CUDA_CHECK(cudaMemset(heat_.p, 0, heat_.bytes));
        dev_caches_.reserve(layers_.size());
        auto* ip   = static_cast<int*>(books_.p);
        auto* heat = static_cast<float*>(heat_.p);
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
            c.routed = ip;
            CUDA_CHECK(cudaMemset(ip, 0, sizeof(int)));
            ip += 1;
            c.heat = heat;
            heat += l.experts;
            c.slot_base  = l.slot_base;
            c.slot_bytes = l.slot.bytes;
            std::ranges::copy(l.bank, c.bank);
            std::ranges::copy(l.slot.plane, c.plane);
            dev_caches_.push_back(c);
            l.weights->device_cache = l.device_cache = &dev_caches_.back();
        }
    }
    // The fills and uploads above run on the legacy stream at load; settle them before any
    // Engine stream (non-blocking, unordered against it) reads the cache.
    CUDA_CHECK(cudaDeviceSynchronize());
}

ExpertCache::~ExpertCache() {
    if (prestage_stream_ != nullptr) { (void)cudaStreamSynchronize(prestage_stream_); }
    for (auto e : prestage_events_) {
        if (e != nullptr) { (void)cudaEventDestroy(e); }
    }
    if (prestage_stream_ != nullptr) { (void)cudaStreamDestroy(prestage_stream_); }
}

void ExpertCache::count_drafter(ops::MoeWeights& layer) {
    if (stats_host_ == nullptr) { return; } // no call is staged (place_banks)
    layer.stage_stats = static_cast<unsigned long long*>(stats_.p) + kStageCounters;
}

// The bytes of every expert's planes.
std::size_t ExpertCache::planes_bytes() const noexcept {
    std::size_t bytes = 0;
    for (const Layer& l : layers_) {
        for (const std::size_t plane : l.whole) { bytes += plane; }
    }
    return bytes;
}

// The scales of the banks whose experts share scale tiles, each expert's in tiles of its own: what
// the slots are filled from and what a missed expert is read from.
void ExpertCache::own_scale_tiles() {
    const auto each = [&](const auto& f) {
        for (Layer& l : layers_) {
            const Weight* const banks[] = {&l.weights->gate_up, &l.weights->down, &l.weights->up};
            for (std::size_t q = 2; q < l.slot.plane.size(); q += 3) {
                if (l.slot.plane[q] != 0 && ops::moe_shares_scale_tiles(*banks[q / 3], l.experts)) {
                    f(l, *banks[q / 3], q, static_cast<std::size_t>(l.experts) * l.slot.plane[q]);
                }
            }
        }
    };
    std::size_t bytes = 0;
    each([&](Layer&, const Weight&, std::size_t, std::size_t n) { bytes += aligned(n); });
    if (bytes == 0) { return; }
    scale_tiles_.emplace(bytes);
    std::size_t at = 0;
    each([&](Layer& l, const Weight& bank, std::size_t q, std::size_t n) {
        ops::moe_own_scale_tiles(bank, l.experts, l.bank[q],
                                 static_cast<std::uint8_t*>(scale_tiles_->data()) + at);
        l.bank[q] = static_cast<std::uint8_t*>(scale_tiles_->device()) + at;
        at += aligned(n);
    });
}

// Room for every expert: the banks lie on the Device as they do in host memory, and a call reads
// them as a model's that was never offloaded. In slots each call would look its experts up and
// launch the staging of none (RTX 4070 Ti, Qwen3.6-35B UD-IQ2_XXS, a token: 4.34 ms for 4.04).
void ExpertCache::place_banks(const artifact::MaterializedArtifact* backing) {
    slot_count_ = expert_count_;
    slot_bytes_ = planes_bytes();
    // A plane begins on 256 bytes.
    arena_   = DeviceBuffer(slot_bytes_ + 256 * ops::kExpertPlanes * layers_.size());
    auto* at = static_cast<std::uint8_t*>(arena_.p);
    for (const Layer& l : layers_) {
        Weight* const banks[] = {&l.weights->gate_up, &l.weights->down, &l.weights->up};
        for (std::size_t q = 0; q < l.slot.plane.size(); ++q) {
            const std::size_t bytes = l.whole[q];
            if (bytes == 0) { continue; }
            CUDA_CHECK(cudaMemcpy(at, l.bank[q], bytes, cudaMemcpyDefault));
            Weight& bank                                                      = *banks[q / 3];
            (q % 3 == 0 ? bank.qdata : q % 3 == 1 ? bank.qhigh : bank.scales) = at;
            at += aligned(bytes);
        }
    }
    place_divisors(backing);
    CUDA_CHECK(cudaDeviceSynchronize());
}

// An NVFP4 bank has a divisor per source matrix behind its scales, in host memory or in the file
// with them: every job reads its expert's, so they live on the Device.
void ExpertCache::place_divisors(const artifact::MaterializedArtifact* backing) {
    std::vector<std::pair<Weight*, std::size_t>> banks; // and where its divisors start
    std::size_t count = 0;
    for (const Layer& l : layers_) {
        for (Weight* w : {&l.weights->gate_up, &l.weights->down}) {
            if (w->weight_divisors == nullptr || w->weight_divisor_rows <= 0) { continue; }
            banks.emplace_back(w, count);
            count += static_cast<std::size_t>(w->n / w->weight_divisor_rows);
        }
    }
    if (count == 0) { return; }
    std::vector<float> values(count);
    for (std::size_t i = 0; i < banks.size(); ++i) {
        const auto [w, first] = banks[i];
        const std::size_t end = i + 1 < banks.size() ? banks[i + 1].second : count;
        const std::span<float> mine(values.data() + first, end - first);
        if (host_memory(w->weight_divisors)) {
            std::memcpy(mine.data(), w->weight_divisors, mine.size_bytes());
        } else {
            fetch_->read_at(backing->remote_place(w->weight_divisors).value(),
                            std::as_writable_bytes(mine));
        }
    }
    divisors_ = DeviceBuffer(count * sizeof(float));
    divisors_.copy_from_host(values.data(), divisors_.bytes);
    for (const auto& [w, first] : banks) {
        w->weight_divisors = static_cast<const float*>(divisors_.p) + first;
    }
}

// Expert e's entries in `tables`: its slot's planes when it is held, the bank's otherwise (a
// plane the bank lacks stays null).
void ExpertCache::write_entry(std::vector<const std::uint8_t*>& tables, int layer,
                              int expert) const {
    const auto& l  = layers_[static_cast<std::size_t>(layer)];
    const auto e   = static_cast<std::size_t>(expert);
    const auto E   = static_cast<std::size_t>(l.experts);
    const int slot = l.slot_of[e];
    for (std::size_t q = 0; q < l.slot.plane.size(); ++q) {
        const std::uint8_t* p = nullptr;
        if (l.slot.plane[q] != 0) {
            p = slot >= 0
                    ? l.slot_base + static_cast<std::size_t>(slot) * l.slot.bytes + l.slot.at[q]
                : l.remote ? nullptr
                           : l.bank[q] + e * l.slot.plane[q];
        }
        tables[l.table_at + q * E + e] = p;
    }
}

// Copies expert e's planes from the mapped bank into slot `slot` (at load, on the legacy stream:
// the constructor settles it).
void ExpertCache::fill_slot(const Layer& l, int expert, int slot) const {
    auto* dst    = l.slot_base + static_cast<std::size_t>(slot) * l.slot.bytes;
    const auto e = static_cast<std::size_t>(expert);
    for (std::size_t q = 0; q < l.slot.plane.size(); ++q) {
        const std::size_t bytes = l.slot.plane[q];
        if (bytes == 0) { continue; }
        CUDA_CHECK(cudaMemcpy(dst + l.slot.at[q], l.bank[q] + e * bytes, bytes, cudaMemcpyDefault));
    }
}

template <class F>
void ExpertCache::lent_layers(const F& f) const {
    for (const Layer& l : layers_) {
        const auto at =
            static_cast<std::size_t>(l.slot_base - static_cast<std::uint8_t*>(arena_.p));
        if (at >= lent_) { break; }
        const std::size_t count =
            std::min(l.expert_of.size(), (lent_ - at + l.slot.bytes - 1) / l.slot.bytes);
        if (count > 0) { f(l, static_cast<int>(count)); }
    }
}

std::size_t ExpertCache::missed_bytes() const noexcept {
    std::size_t bytes = 0;
    if (slot_count_ == expert_count_) { return bytes; } // no slots (place_banks)
    for (const Layer& l : layers_) {
        bytes += (static_cast<std::size_t>(l.experts) - l.expert_of.size()) * l.slot.bytes;
    }
    return bytes;
}

DeviceSpan ExpertCache::lend(std::size_t bytes, cudaStream_t stream) {
    if (lent_ != 0) { throw std::logic_error("expert cache: its memory is lent already"); }
    if (bytes == 0 || bytes > lendable_) { return {}; }
    lent_ = bytes;
    std::array<ops::MoeLoan, ops::kMoeLoanLayers> layers{};
    std::size_t used   = 0;
    const auto publish = [&] {
        ops::moe_lend_batch({layers.data(), used}, stream);
        used = 0;
    };
    lent_layers([&](const Layer& l, int count) {
        // A short call beside a wide one (a chat's turn ends between them) would copy experts into
        // slots that hold the borrower's data.
        l.device_cache->lent = true;
        layers[used++]       = {l.weights, count};
        if (used == layers.size()) publish();
    });
    if (used) publish();
    return {arena_.p, bytes};
}

void ExpertCache::take_back(cudaStream_t stream) {
    lent_layers([&](const Layer& l, int count) {
        ops::moe_take_back(*l.weights, 0, count, stream);
        l.device_cache->lent = false;
    });
    lent_ = 0;
}

void ExpertCache::between_rounds(cudaStream_t stream) {
    if (stats_host_ == nullptr) { return; } // no call is staged (place_banks)
    if (prestage_.pending != nullptr) {
        // A prompt call that ended early, or one of a request without the drafter.
        CUDA_CHECK(cudaStreamWaitEvent(stream, prestage_.join, 0));
        prestage_.pending = nullptr;
    }
    ++round_;
    // The counters' snapshot (128 bytes) every 64 rounds, so /metrics is current on a fresh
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
    if (stats_host_ != nullptr && stats_host_[kStageCounters + 1] > 0) {
        const unsigned long long* own = stats_host_ + kStageCounters;
        const double d                = static_cast<double>(own[1]);
        o << "; the drafter's calls " << own[0] << ": per call " << d / static_cast<double>(own[0])
          << " distinct experts, PCIe " << static_cast<int>(1000.0 * own[2] / d) / 10.0 << " %";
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
    // The drafter's calls are in both: the whole and its own part.
    const unsigned long long* own         = stats_host_ + kStageCounters;
    out.expert_cache_staged_calls         = stats_host_[0] + own[0];
    out.expert_cache_call_experts         = stats_host_[1] + own[1];
    out.expert_cache_pcie_experts         = stats_host_[2] + own[2];
    out.expert_cache_cpu_experts          = stats_host_[3] + own[3];
    out.expert_cache_prefill_staged_calls = stats_host_[4] + own[4];
    out.expert_cache_prefill_call_experts = stats_host_[5] + own[5];
    out.expert_cache_prefill_pcie_experts = stats_host_[6] + own[6];
    out.expert_cache_prefill_cpu_experts  = stats_host_[7] + own[7];
    out.expert_cache_drafter_staged_calls = own[0];
    out.expert_cache_drafter_call_experts = own[1];
    out.expert_cache_drafter_pcie_experts = own[2];
}

} // namespace ninferno::models
