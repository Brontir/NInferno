// The maintainer's live check (#612): on a GPU that runs this build's SASS, every register-MMA
// kernel the price describes is read from the running GPU too (cudaFuncGetAttributes, the
// driver's occupancy) and must equal the committed snapshot and the pure occupancy on the
// device's facts. The decisions never read the live values; this test is what keeps the table
// honest against the build. Skips (77) without such a GPU, and where this nvcc is not the
// snapshot's (ptxas then differs by construction; the price still reads the snapshot).
#include "core/device_class.h"
#include "core/weight.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/generic_rmma_decoders.h"
#include "ops/generic/kernel_facts.h"
#include "ops/generic/route_query.h"
#include "ops/generic/selector_facts.h"
#include "ops/quantized_weight.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace generic = ninferno::ops::detail::generic;
namespace kf      = generic::kernel_facts;
using namespace ninferno;

constexpr int kSkip = 77;

int report(const std::string& where, const generic::LiveCheckResult& r) {
    if (r.checked == 0) { // a check that read no kernel from the GPU checked nothing
        std::cerr << where << ": the live check read no kernel from the running GPU\n";
        return 1;
    }
    if (r.mismatches.empty()) {
        std::cout << where << ": " << r.checked << " kernels agree with the snapshot\n";
        return 0;
    }
    std::cerr << where << ": " << r.mismatches.size() << " of " << r.checked
              << " kernels differ from the snapshot\n";
    std::size_t shown = 0;
    for (const auto& m : r.mismatches) {
        if (shown++ < 40) std::cerr << "  " << kf::describe(m) << '\n';
    }
    return 1;
}

// The host device's own kernels (no substitute): the register-MMA kernels described for a few
// formats, shapes and widths, under the live check.
generic::LiveCheckResult host_device_check() {
    constexpr QType kFormats[] = {
        QType::GGML_Q4_K,  QType::GGML_Q6_K,   QType::GGML_Q2_K,          QType::GGML_IQ2_S,
        QType::BF16,       QType::Q4_G64_FP16, QType::U4_G32_ZP_FP16,     QType::GGML_Q4_0,
        QType::GGML_IQ1_S, QType::GGML_Q5_K,   QType::FP8_E4M3FN_ROW_F32, QType::GGML_Q3_K};
    void* const payload        = reinterpret_cast<void*>(std::uintptr_t{1} << 32);
    kf::LiveCheckSink reads;
    {
        const kf::ScopedLiveCheck live(reads);
        for (const QType qtype : kFormats) {
            std::optional<test::quantized_weight::PackedWeight> host;
            try {
                host.emplace(test::quantized_weight::make_patterned_weight(qtype, 4096, 4096, 7U));
            } catch (const std::invalid_argument&) { continue; }
            const Weight w = host->device_weight(payload);
            if (!generic::supports(w)) continue;
            if (qtype == QType::GGML_Q4_K || qtype == QType::GGML_Q5_K) {
                const int sms = device_class().sms;
                (void)generic::rmma_resources(1, w, generic::Epilogue::Store, 4, 16 * (sms + 1));
                (void)generic::rmma_resources(19, w, generic::Epilogue::Store, 4, 16 * sms);
            }
            for (int i = 0; i < generic::rmma_schedule_count(); ++i) {
                for (const generic::Epilogue e :
                     {generic::Epilogue::Store, generic::Epilogue::AddResidual,
                      generic::Epilogue::SwiGlu}) {
                    if (qtype == QType::FP8_E4M3FN_ROW_F32 && e == generic::Epilogue::Store) {
                        // One CTA always fits, including on parts with fewer SMs.
                        (void)generic::rmma_resources(i, w, e, 24, 16);
                    }
                    if (qtype == QType::NVFP4) {
                        for (const std::int32_t t : {16, 24}) {
                            (void)generic::rmma_resources(i, w, e, t);
                        }
                    }
                    for (const std::int32_t t : {1, 8, 32}) {
                        (void)generic::rmma_resources(i, w, e, t);
                    }
                }
            }
        }
    }
    generic::LiveCheckResult r;
    r.checked        = reads.size();
    unsigned seen    = 0;
    int full         = 0;
    unsigned compact = 0;
    bool plain = false, packet = false, store = false;
    for (const auto& read : reads) {
        if (!read.agrees()) r.mismatches.push_back(read);
        const auto& k = read.key;
        if (k.decoder == "GgmlIq1SDecoder" &&
            k.epilogue != static_cast<int>(generic::Epilogue::AddResidual) &&
            generic::rmma_iq1_half_shape(k.warps_m, k.warps_k, k.m_tiles, k.n_tiles, k.cluster)) {
            const unsigned gate = k.epilogue == static_cast<int>(generic::Epilogue::SwiGlu);
            const unsigned wide = k.warps_k == 8;
            seen |= 1u << (4 * gate + 2 * wide + static_cast<unsigned>(k.latency));
        }
        if (read.key.decoder == generic::kQ3StoreFullName) {
            if (k.epilogue != static_cast<int>(generic::Epilogue::Store) || k.warps_m != 1 ||
                k.warps_k != 4 || k.m_tiles != 2 || k.n_tiles != 1 || k.cluster != 1 || k.latency ||
                k.sums != 0) {
                throw std::runtime_error("kernel facts live: unexpected Q3_K full Store key");
            }
            ++full;
        }
        if (k.decoder == "Fp8RowF32Decoder" &&
            k.epilogue == static_cast<int>(generic::Epilogue::Store) && k.warps_m == 1 &&
            k.warps_k == 4 && k.m_tiles == 1 && k.n_tiles == 3 && k.cluster == 1 && k.latency) {
            store = true;
        }
        if (k.decoder == "Fp8RowF32Decoder" &&
            k.epilogue == static_cast<int>(generic::Epilogue::AddResidual) &&
            generic::rmma_fp8_packet_shape(k.warps_m, k.warps_k, k.m_tiles, k.n_tiles, k.cluster)) {
            if (k.latency)
                packet = true;
            else
                plain = true;
        }
        if (k.decoder != generic::kQ4StoreName && k.decoder != generic::kQ5StoreName) continue;
        if (k.warps_m != 1 || (k.warps_k != 8 && k.warps_k != 16) || k.m_tiles != 1 ||
            k.n_tiles != 1 || k.cluster != 1 ||
            k.epilogue != static_cast<int>(generic::Epilogue::Store) || k.latency || k.sums != 0) {
            throw std::runtime_error("kernel facts live: unexpected compact Q45 Store key");
        }
        compact |= 1U << ((k.decoder == generic::kQ5StoreName ? 2 : 0) + (k.warps_k == 16 ? 1 : 0));
    }
    // Both old and half packets must be reached for both K partitions and epilogues.
    if (generic::rmma_iq1_half_arch(NINFERNO_BUILD_ARCH) && seen != 0xffu) {
        throw std::runtime_error("kernel facts live: missing IQ1_S latency or plain schedule");
    }
    // A single w1x4 Store launch each at T=1 and 8. T=32 is not a full tile.
    if (full != (NINFERNO_BUILD_ARCH == 75 ? 2 : 0)) {
        throw std::runtime_error("kernel facts live: missing or extra Q3_K full Store");
    }
    // The two latency instances have separate facts from the plain kernels.
    if (generic::rmma_fp8_packet_arch(NINFERNO_BUILD_ARCH) && !(plain && packet && store)) {
        throw std::runtime_error("kernel facts live: missing FP8 row-F32 packet finish");
    }
    const auto& d     = device_class();
    const bool target = d.major * 10 + d.minor == 86 || d.major * 10 + d.minor == 120;
    if (compact != (target ? 15U : 0U))
        throw std::runtime_error("kernel facts live: missing or unexpected Q45 Store");
    return r;
}

} // namespace

int main() {
    try {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
            std::cout << "kernel facts live: no CUDA device, skipped\n";
            return kSkip;
        }
        const DeviceClass& d = device_class();
        const auto arch      = kf::sass_arch();
        if (!arch) {
            std::cout << "kernel facts live: " << d.name << " (cc " << d.major << "." << d.minor
                      << ") does not run this build's sm_" << kf::build_arch()
                      << " SASS, skipped\n";
            return kSkip;
        }
        const auto header = kf::snapshot_header(*arch);
        if (!header) {
            std::cerr << "kernel facts live: no snapshot for sm_" << *arch << '\n';
            return 1;
        }
        if (header->nvcc != NINFERNO_NVCC_VERSION) {
            std::cout << "kernel facts live: this build's nvcc " << NINFERNO_NVCC_VERSION
                      << " is not the snapshot's " << header->nvcc << ", skipped\n";
            return kSkip;
        }
        int failed = report(std::string(d.name) + " (sm_" + *arch + ")", host_device_check());
        // The facts-priced golden boards of this build's capability: the probe the release runs.
        for (const auto& board : generic::kFactsBoards) {
            if (!generic::board_prices_from_facts(board) || board.major != d.major ||
                board.minor != d.minor) {
                continue;
            }
            failed += report(board.name, generic::selector_facts_live_check(board));
        }
        if (failed != 0) {
            std::cerr << "kernel facts live: the snapshot differs from this build's kernels; "
                         "regenerate it (tools/kernel_facts/kernel_facts.py)\n";
            return 1;
        }
        std::cout << "kernel facts live: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "kernel facts live: " << error.what() << '\n';
        return 1;
    }
}
