#include "models/nemotron_h/pass_nemochonk.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

using namespace ninferno;
using namespace ninferno::models::nemotron_h;
using namespace ninferno::test;

int main() {
    for (int h : {3071, 3072}) {
        for (int streams : {1, 2, 3, 4}) {
            for (int offset : {0, 1}) {
                constexpr int tokens = 5;
                const int n          = h * tokens;
                std::vector<std::uint16_t> src(n + 1);
                for (int i = 0; i < n + 1; ++i) {
                    src[i] = f32_to_bf16(static_cast<float>((i * 67) % 509 - 250));
                }
                auto input = to_device(src);
                DeviceBuffer dst(n * streams * sizeof(float));
                Tensor x(static_cast<std::uint16_t*>(input.p) + offset, DType::BF16, {h, tokens});
                Tensor y(dst.p, DType::FP32, {h, streams, tokens});
                wide_init(x, y, nullptr);
                cuda_synchronize();
                const auto actual = from_device<float>(dst, n * streams);
                for (int j = 0; j < tokens; ++j) {
                    for (int k = 0; k < streams; ++k) {
                        for (int i = 0; i < h; ++i) {
                            if (actual[(j * streams + k) * h + i] !=
                                bf16_to_f32(src[offset + j * h + i])) {
                                std::cerr << "wrong embedding at token " << j << " stream " << k
                                          << " column " << i << '\n';
                                return 1;
                            }
                        }
                    }
                }
            }
        }
    }
    constexpr int width = 3072, vocab = 17, streams = 3, tokens = 5;
    const std::vector<std::int32_t> ids{16, 0, 9, 16, 2};
    std::vector<std::uint16_t> dense(width * vocab);
    for (std::size_t i = 0; i < dense.size(); ++i)
        dense[i] = f32_to_bf16(float(int((i * 41) % 601) - 300) / 43);
    auto table_data = to_device(dense), id_data = to_device(ids);
    Weight table{};
    table.qtype    = QType::BF16;
    table.layout   = QuantLayout::Contiguous;
    table.ndim     = 2;
    table.shape[0] = vocab;
    table.shape[1] = width;
    table.qdata    = table_data.p;
    DeviceBuffer result(width * streams * tokens * sizeof(float));
    Tensor tid(id_data.p, DType::I32, {tokens}),
        out(result.p, DType::FP32, {width, streams, tokens});
    table.payload_bytes = dense.size() * 2 - 2;
    if (try_wide_embedding(tid, table, out, nullptr)) return 1;
    table.payload_bytes = dense.size() * 2;
    if (!try_wide_embedding(tid, table, out, nullptr)) return 1;
    cuda_synchronize();
    const auto actual = from_device<float>(result, width * streams * tokens);
    for (int t = 0; t < tokens; ++t)
        for (int k = 0; k < streams; ++k)
            for (int i = 0; i < width; ++i)
                if (actual[(t * streams + k) * width + i] !=
                    bf16_to_f32(dense[ids[t] * width + i])) {
                    std::cerr << "wrong wide lookup at token " << t << " stream " << k << " column "
                              << i << '\n';
                    return 1;
                }
    return 0;
}
