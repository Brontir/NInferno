// causal_kv_move against a host copy of the pools: every KV storage, one layer and more layers
// than a launch takes, moves inside a page and across its edge, a row that moves nothing. The
// planes afterwards are the planes before with exactly the rows of from[b] copied to to[b]. Run
// three times from one graph, changing the rows and finally masking them all.
#include "ninferno/ops/softmax_attention.h"

#include "core/decode_graph.h"
#include "core/device.h"
#include "core/paged_kv_storage.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {

constexpr int kPage = static_cast<int>(kPagedKVPageSize);
constexpr int kRows = 4, kPagesPerRow = 3, kPages = kRows * kPagesPerRow + 1;

template <class T>
GuardedDeviceBuffer upload(const std::vector<T>& host) {
    GuardedDeviceBuffer device(host.size() * sizeof(T));
    device.copy_from_host(host.data(), device.bytes());
    return device;
}

struct Plane {
    std::size_t row_bytes = 0; // of one position of one head
    std::vector<std::uint8_t> host;
    GuardedDeviceBuffer device;
};

int run_case(KvCacheStorage storage, int layer_count, int heads, std::uint32_t seed,
             int head_dim = kD256KVCacheHeadDim, int batch = 3) {
    const std::string label = "D" + std::to_string(head_dim) + ", storage " +
                              std::to_string(static_cast<int>(storage)) + ", " +
                              std::to_string(layer_count) + " layers of " + std::to_string(heads) +
                              " heads, batch " + std::to_string(batch);
    std::mt19937 rng(seed);
    std::vector<int> physical(kPages);
    std::iota(physical.begin(), physical.end(), 0);
    std::shuffle(physical.begin(), physical.end(), rng);
    const std::vector<int> tables(physical.begin(), physical.begin() + kRows * kPagesPerRow);
    std::vector<int> bindings(batch, 2);
    if (batch > 1) bindings[1] = 0;
    if (batch > 2) bindings[2] = 3;
    auto device_tables = upload(tables), device_rows = upload(bindings);

    const PagedKVStorageLayout layout = paged_kv_storage_layout(storage, head_dim);
    std::vector<std::vector<Plane>> planes(static_cast<std::size_t>(layer_count));
    std::vector<PagedKVBatchLayerView> layers;
    for (auto& layer : planes) {
        const auto add = [&](DType dtype, std::int32_t extent) {
            if (extent == 0) { return Tensor{}; }
            const std::size_t row_bytes = static_cast<std::size_t>(extent) * dtype_size(dtype);
            std::vector<std::uint8_t> host(row_bytes * kPage * heads * kPages);
            for (std::size_t i = 0; i < host.size(); i += 4) {
                const std::uint32_t word = rng();
                std::memcpy(host.data() + i, &word, std::min<std::size_t>(4, host.size() - i));
            }
            GuardedDeviceBuffer device = upload(host);
            const Tensor view(device.data(), dtype, {extent, kPage, heads, kPages});
            layer.push_back({row_bytes, std::move(host), std::move(device)});
            return view;
        };
        PagedKVBatchLayerView view;
        view.k_pages       = add(layout.key.data_dtype, layout.key.data_leading_extent);
        view.v_pages       = add(layout.value.data_dtype, layout.value.data_leading_extent);
        view.k_scale_pages = add(layout.key.scale_dtype, layout.key.scale_leading_extent);
        view.v_scale_pages = add(layout.value.scale_dtype, layout.value.scale_leading_extent);
        view.block_tables  = Tensor(device_tables.data(), DType::I32, {kPagesPerRow, kRows});
        view.head_dim      = head_dim;
        view.num_kv_heads  = heads;
        view.storage       = storage;
        layers.push_back(view);
    }
    GuardedDeviceBuffer device_from(batch * 4), device_to(batch * 4);
    DeviceContext context;
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    definition.capture(context.stream, [&] {
        ops::causal_kv_move(layers, Tensor(device_rows.data(), DType::I32, {batch}),
                            Tensor(device_from.data(), DType::I32, {batch}),
                            Tensor(device_to.data(), DType::I32, {batch}), context.stream);
    });
    graph.instantiate(definition);
    int failures = 0;
    for (int pass = 0; pass < 3; ++pass) {
        std::vector<int> from(batch, -1), to(batch, -1);
        if (pass == 0) {
            from[0] = 139;
            to[0]   = 127;
            if (batch > 2) {
                from[2] = 66;
                to[2]   = 63;
            }
            // Each later row uses the first row's binding. Its source is the
            // previous destination, so reordering pages or rows breaks the result.
            for (int b = 3; b < batch; ++b) {
                from[b] = 127 + b - 3;
                to[b]   = from[b] + 1;
            }
        } else if (pass == 1) {
            if (batch > 1) {
                from[1] = 72;
                to[1]   = 69;
            }
            from[batch - 1] = 130;
            to[batch - 1]   = 129;
        }
        device_from.copy_from_host(from.data(), device_from.bytes());
        device_to.copy_from_host(to.data(), device_to.bytes());
        graph.launch(context.stream);
        context.synchronize();
        for (std::size_t i = 0; i < planes.size(); ++i) {
            for (std::size_t p = 0; p < planes[i].size(); ++p) {
                Plane& plane = planes[i][p];
                for (int b = 0; b < batch; ++b) {
                    if (from[b] < 0) { continue; }
                    const auto row_of = [&](int position, int head) {
                        const int page = tables[bindings[b] * kPagesPerRow + position / kPage];
                        return static_cast<std::size_t>((page * heads + head) * kPage +
                                                        position % kPage) *
                               plane.row_bytes;
                    };
                    for (int head = 0; head < heads; ++head) {
                        std::copy_n(plane.host.begin() + row_of(from[b], head), plane.row_bytes,
                                    plane.host.begin() + row_of(to[b], head));
                    }
                }
                const std::string name = label + ", pass " + std::to_string(pass) + ", layer " +
                                         std::to_string(i) + ", plane " + std::to_string(p);
                if (from_device<std::uint8_t>(plane.device.data(), plane.host.size()) !=
                    plane.host) {
                    std::cerr << name << " differs\n";
                    ++failures;
                }
                failures += plane.device.verify_guards(name);
            }
        }
    }
    std::cout << "  " << label << (failures == 0 ? " ok" : " FAIL") << '\n';
    return failures;
}

int rejections() {
    DeviceBuffer scratch(1 << 16);
    const auto attempt = [&](const char* what, auto change) {
        PagedKVBatchLayerView layer;
        layer.k_pages       = Tensor(scratch.p, DType::I8, {256, kPage, 1, 1});
        layer.v_pages       = layer.k_pages;
        layer.k_scale_pages = Tensor(scratch.p, DType::FP16, {4, kPage, 1, 1});
        layer.v_scale_pages = layer.k_scale_pages;
        layer.block_tables  = Tensor(scratch.p, DType::I32, {1, 1});
        layer.head_dim      = kD256KVCacheHeadDim;
        layer.num_kv_heads  = 1;
        layer.storage       = KvCacheStorage::Int8Group64;
        std::vector<PagedKVBatchLayerView> layers(2, layer);
        Tensor rows(scratch.p, DType::I32, {2}), from = rows, to = rows;
        change(layers, rows, from, to);
        try {
            ops::causal_kv_move(layers, rows, from, to, nullptr);
        } catch (const std::invalid_argument&) { return 0; }
        std::cerr << "accepted " << what << '\n';
        return 1;
    };
    return attempt("no layers", [](auto& layers, auto&, auto&, auto&) { layers.clear(); }) +
           attempt("two storages", [](auto& layers, auto&, auto&,
                                      auto&) { layers[1].storage = KvCacheStorage::BFloat16; }) +
           attempt("a layer without its scales",
                   [](auto& layers, auto&, auto&, auto&) { layers[1].v_scale_pages = {}; }) +
           attempt("another batch",
                   [&](auto&, auto&, auto&, auto& to) { to = Tensor(scratch.p, DType::I32, {1}); });
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures       = rejections();
    std::uint32_t seed = 1;
    for (const KvCacheStorage storage :
         {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
          KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value}) {
        // A single accepted row, a same-page rewrite and a masked replay.
        failures += run_case(storage, 3, 4, seed++, 256, 1);
        failures += run_case(storage, 1, 9, seed++, 256, 1);
        failures += run_case(storage, 3, 8, seed++);
        failures += run_case(storage, 115, 1, seed++, 256, 8);
        failures += run_case(storage, 2, 3, seed++, 256, 4);
        failures += run_case(storage, 2, 9, seed++, 256, 32);
    }
    failures += run_case(KvCacheStorage::Int8Group64, 2, 3, seed++, 128);
    failures += run_case(KvCacheStorage::BFloat16, 2, 3, seed++, 128);
    failures += run_case(KvCacheStorage::BFloat16, 2, 3, seed++, 96);
    failures += run_case(KvCacheStorage::Int8Group64, 2, 3, seed++, 128, 5);
    failures += run_case(KvCacheStorage::BFloat16, 2, 7, seed++, 128, 7);
    failures += run_case(KvCacheStorage::BFloat16, 2, 3, seed++, 96, 8);
    // Boundaries of a single table ballot and a single plane stripe.
    failures += run_case(KvCacheStorage::Int8Group64, 2, 4, seed++, 256, 31);
    failures += run_case(KvCacheStorage::BFloat16, 2, 8, seed++, 256, 32);
    failures += run_case(KvCacheStorage::BFloat16, 2, 9, seed++, 256, 31);
    failures += run_case(KvCacheStorage::BFloat16, 2, 3, seed++, 256, 33);
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " causal_kv_move (" << failures
              << " failures)\n";
    return failures == 0 ? 0 : 1;
}
