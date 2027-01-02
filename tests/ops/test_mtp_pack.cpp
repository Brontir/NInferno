#include "ninferno/ops/mtp_pack.h"
#include "ninferno/ops/residual_add.h"
#include "ninferno/ops/rmsnorm.h"
#include "core/device_class.h"
#include "ops/op_tester.h"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {

std::vector<std::uint16_t> bit_pattern(std::size_t count, std::uint32_t seed) {
    std::vector<std::uint16_t> values(count);
    std::uint32_t state = seed;
    for (std::size_t i = 0; i < count; ++i) {
        state     = state * 1664525u + 1013904223u;
        values[i] = static_cast<std::uint16_t>((state >> 16) ^ static_cast<std::uint32_t>(i));
    }
    return values;
}

int residual_norm_case(int d, int t) {
    constexpr float eps = 1.e-6F;
    const auto n        = std::size_t(d) * t;
    std::vector<float> x(n), y(n), w(d);
    fill_uniform(x, 87, -1.f, 1.f);
    fill_uniform(y, 89, -1.f, 1.f);
    fill_uniform(w, 91, -1.f, 1.f);
    // Exact cancellation in a row and a sum that rounds before the norm.
    for (int i = 0; i < d; ++i) {
        if (t > 1) y[i] = -x[i];
    }
    x[n - 1] = 1.F;
    y[n - 1] = 1.F / 256;
    auto dx = to_device_bf16(x), dy = to_device_bf16(y), dw = to_device_bf16(w);
    GuardedDeviceBuffer residual(2 * n), output(2 * n), reference(2 * n);
    std::vector<std::uint16_t> initial(n);
    for (std::size_t i = 0; i < n; ++i) initial[i] = f32_to_bf16(x[i]);
    residual.copy_from_host(initial.data(), 2 * n);
    Tensor a(dx.p, DType::BF16, {d, t}), branch(dy.p, DType::BF16, {d, t});
    Tensor gain(dw.p, DType::BF16, {d}), live(residual.data(), DType::BF16, {d, t});
    Tensor out(output.data(), DType::BF16, {d, t}), ref(reference.data(), DType::BF16, {d, t});
    if (ops::try_mtp_residual_norm(live, branch, gain, 0.f, out, nullptr) ||
        ops::try_mtp_residual_norm(live, branch, gain, eps, live, nullptr) ||
        ops::try_mtp_residual_norm(live, live, gain, eps, out, nullptr))
        return 1;
    if (d == 2304 || t > device_class().wave()) {
        if (ops::try_mtp_residual_norm(live, branch, gain, eps, out, nullptr)) return 1;
        return verify_exact("unchanged", from_device<std::uint16_t>(live.data, n),
                            from_device<std::uint16_t>(a.data, n));
    }
    ops::residual_add(branch, a, nullptr);
    ops::rmsnorm(a, gain, eps, true, ref, nullptr);
    if (!ops::try_mtp_residual_norm(live, branch, gain, eps, out, nullptr)) return 1;
    cuda_synchronize();
    const auto label = "mtp residual D=" + std::to_string(d) + " T=" + std::to_string(t);
    const auto r     = from_device<std::uint16_t>(live.data, n);
    return (r.back() != 0x3f80) +
           verify_exact(label.c_str(), r, from_device<std::uint16_t>(a.data, n)) +
           verify_exact(label.c_str(), from_device<std::uint16_t>(out.data, n),
                        from_device<std::uint16_t>(ref.data, n)) +
           output.verify_guards(label.c_str()) + residual.verify_guards(label.c_str());
}

int norm_pack_case(int d, int t) {
    constexpr float eps = 1.e-6f;
    const auto n        = std::size_t(d) * t;
    std::vector<float> x(n), y(n), w(d), g(d);
    fill_uniform(x, 667, -1.f, 1.f);
    fill_uniform(y, 669, -1.f, 1.f);
    fill_uniform(w, 671, -1.f, 1.f);
    fill_uniform(g, 673, -1.f, 1.f);
    auto dx = to_device_bf16(x), dy = to_device_bf16(y);
    auto dw = to_device_bf16(w), dg = to_device_bf16(g);
    GuardedDeviceBuffer scratch(4 * n), reference(4 * n), output(4 * n);
    output.fill(0xcd);
    Tensor emb(dx.p, DType::BF16, {d, t}), hidden(dy.p, DType::BF16, {d, t});
    Tensor eg(dw.p, DType::BF16, {d}), hg(dg.p, DType::BF16, {d});
    Tensor both(scratch.data(), DType::BF16, {d, 2 * t});
    Tensor e = both.slice(1, 0, t), h = both.slice(1, t, t);
    Tensor out(output.data(), DType::BF16, {2 * d, t}),
        ref(reference.data(), DType::BF16, {2 * d, t});
    Tensor alias = both.view({2 * d, t});
    if (ops::try_mtp_norm_pack(emb, hidden, eg, hg, 0.f, out, nullptr)) return 1;
    if (ops::try_mtp_norm_pack(e, h, eg, hg, eps, alias, nullptr)) return 1;
    ops::rmsnorm(emb, eg, eps, true, e, nullptr);
    ops::rmsnorm(hidden, hg, eps, true, h, nullptr);
    ops::mtp_pack_fc_input(e, h, ref, nullptr);
    if (!ops::try_mtp_norm_pack(emb, hidden, eg, hg, eps, out, nullptr)) return 1;
    cuda_synchronize();
    const auto label = "mtp_norm_pack D=" + std::to_string(d) + " T=" + std::to_string(t);
    return verify_exact(label.c_str(), from_device<std::uint16_t>(output.data(), 2 * n),
                        from_device<std::uint16_t>(reference.data(), 2 * n)) +
           output.verify_guards(label.c_str());
}

int pack_case(std::int32_t hidden, std::int32_t tokens) {
    const std::int32_t output_rows = 2 * hidden;
    const std::size_t input_count  = static_cast<std::size_t>(hidden) * tokens;
    const auto embedding           = bit_pattern(input_count, 0x1234'5678u);
    const auto hidden_values       = bit_pattern(input_count, 0x8765'4321u);
    std::vector<std::uint16_t> expected(static_cast<std::size_t>(output_rows) * tokens);
    for (std::int32_t token = 0; token < tokens; ++token) {
        for (std::int32_t row = 0; row < hidden; ++row) {
            expected[static_cast<std::size_t>(token) * output_rows + row] =
                embedding[static_cast<std::size_t>(token) * hidden + row];
            expected[static_cast<std::size_t>(token) * output_rows + hidden + row] =
                hidden_values[static_cast<std::size_t>(token) * hidden + row];
        }
    }

    GuardedDeviceBuffer device_embedding(embedding.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_hidden(hidden_values.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_output(expected.size() * sizeof(std::uint16_t));
    device_embedding.copy_from_host(embedding.data(), embedding.size() * sizeof(std::uint16_t));
    device_hidden.copy_from_host(hidden_values.data(),
                                 hidden_values.size() * sizeof(std::uint16_t));
    device_output.fill(0xcd);

    Tensor embedding_tensor(device_embedding.data(), DType::BF16, {hidden, tokens});
    Tensor hidden_tensor(device_hidden.data(), DType::BF16, {hidden, tokens});
    Tensor output_tensor(device_output.data(), DType::BF16, {output_rows, tokens});
    ops::mtp_pack_fc_input(embedding_tensor, hidden_tensor, output_tensor, nullptr);
    cuda_synchronize();

    const std::string label =
        "mtp_pack_fc_input D=" + std::to_string(hidden) + " T=" + std::to_string(tokens);
    int failures = 0;
    failures += verify_exact(
        label.c_str(), from_device<std::uint16_t>(device_output.data(), expected.size()), expected);
    failures += verify_exact((label + " preserves embedding").c_str(),
                             from_device<std::uint16_t>(device_embedding.data(), embedding.size()),
                             embedding);
    failures += verify_exact((label + " preserves hidden").c_str(),
                             from_device<std::uint16_t>(device_hidden.data(), hidden_values.size()),
                             hidden_values);
    failures += device_embedding.verify_guards((label + " embedding").c_str());
    failures += device_hidden.verify_guards((label + " hidden").c_str());
    failures += device_output.verify_guards((label + " output").c_str());
    return failures;
}

int split_case(std::int32_t tokens, int dim = 256, int q_heads = 24, int kv_heads = 4) {
    const int kQueryRows = dim * q_heads;
    const int kKvRows    = dim * kv_heads;
    const int kInputRows = 2 * (kQueryRows + kKvRows);
    const auto input = bit_pattern(static_cast<std::size_t>(kInputRows) * tokens, 0x2468'ace0u);
    std::vector<std::uint16_t> expected_query(static_cast<std::size_t>(kQueryRows) * tokens);
    std::vector<std::uint16_t> expected_key(static_cast<std::size_t>(kKvRows) * tokens);
    std::vector<std::uint16_t> expected_gate(static_cast<std::size_t>(kQueryRows) * tokens);
    std::vector<std::uint16_t> expected_value(static_cast<std::size_t>(kKvRows) * tokens);
    for (std::int32_t token = 0; token < tokens; ++token) {
        const std::size_t input_base = static_cast<std::size_t>(token) * kInputRows;
        for (std::int32_t row = 0; row < kQueryRows; ++row) {
            expected_query[static_cast<std::size_t>(token) * kQueryRows + row] =
                input[input_base + row];
            expected_gate[static_cast<std::size_t>(token) * kQueryRows + row] =
                input[input_base + kQueryRows + kKvRows + row];
        }
        for (std::int32_t row = 0; row < kKvRows; ++row) {
            expected_key[static_cast<std::size_t>(token) * kKvRows + row] =
                input[input_base + kQueryRows + row];
            expected_value[static_cast<std::size_t>(token) * kKvRows + row] =
                input[input_base + kQueryRows + kKvRows + kQueryRows + row];
        }
    }

    GuardedDeviceBuffer device_input(input.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_query(expected_query.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_key(expected_key.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_gate(expected_gate.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_value(expected_value.size() * sizeof(std::uint16_t));
    device_input.copy_from_host(input.data(), input.size() * sizeof(std::uint16_t));
    device_query.fill(0xcd);
    device_key.fill(0xcd);
    device_gate.fill(0xcd);
    device_value.fill(0xcd);

    Tensor input_tensor(device_input.data(), DType::BF16, {kInputRows, tokens});
    Tensor query_tensor(device_query.data(), DType::BF16, {dim, q_heads, tokens});
    Tensor key_tensor(device_key.data(), DType::BF16, {dim, kv_heads, tokens});
    Tensor gate_tensor(device_gate.data(), DType::BF16, {dim, q_heads, tokens});
    Tensor value_tensor(device_value.data(), DType::BF16, {dim, kv_heads, tokens});
    ops::mtp_split_attn_in(input_tensor, query_tensor, key_tensor, gate_tensor, value_tensor,
                           nullptr);
    cuda_synchronize();

    const std::string label = "mtp_split_attn_in Q=" + std::to_string(q_heads) +
                              " K=" + std::to_string(kv_heads) + " T=" + std::to_string(tokens);
    int failures            = 0;
    failures += verify_exact((label + " query").c_str(),
                             from_device<std::uint16_t>(device_query.data(), expected_query.size()),
                             expected_query);
    failures += verify_exact((label + " key").c_str(),
                             from_device<std::uint16_t>(device_key.data(), expected_key.size()),
                             expected_key);
    failures += verify_exact((label + " gate").c_str(),
                             from_device<std::uint16_t>(device_gate.data(), expected_gate.size()),
                             expected_gate);
    failures += verify_exact((label + " value").c_str(),
                             from_device<std::uint16_t>(device_value.data(), expected_value.size()),
                             expected_value);
    failures += verify_exact((label + " preserves input").c_str(),
                             from_device<std::uint16_t>(device_input.data(), input.size()), input);
    failures += device_input.verify_guards((label + " input").c_str());
    failures += device_query.verify_guards((label + " query").c_str());
    failures += device_key.verify_guards((label + " key").c_str());
    failures += device_gate.verify_guards((label + " gate").c_str());
    failures += device_value.verify_guards((label + " value").c_str());
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;
    for (int d : {1024, 2048, 2304, 3072, 4096, 5120, 6144, 8192}) {
        failures += norm_pack_case(d, 1);
        failures += norm_pack_case(d, 17);
    }
    // Two CTAs per column. Exercise the last single-wave pack and the
    // first repeated wave against separate RMS norms and concatenation.
    const int limit = static_cast<int>(device_class().wave() / 2);
    for (int d : {1024, 2048, 4096, 8192}) {
        if (limit > 0 && limit <= 1024) failures += norm_pack_case(d, limit);
        if (limit < 1024) failures += norm_pack_case(d, limit + 1);
    }
    for (int d : {2048, 2304, 2560, 3072, 4096, 5120})
        for (int t : {1, 3, 17, static_cast<int>(device_class().wave()),
                      static_cast<int>(device_class().wave()) + 1})
            failures += residual_norm_case(d, t);
    failures += pack_case(5120, 1);
    failures += pack_case(5120, 6);
    failures += pack_case(5120, 48);
    failures += pack_case(2048, 1);
    failures += pack_case(2048, 6);
    failures += pack_case(2048, 48);
    failures += split_case(1, 256, 16, 2);
    failures += split_case(37, 256, 16, 2);
    failures += split_case(73, 256, 32, 8);
    failures += split_case(3, 256, 7, 3); // scalar fallback
    failures += split_case(1);
    failures += split_case(6);
    failures += split_case(48);
    failures += split_case(7, 128, 32, 4);
    failures += split_case(3, 24, 5, 1);    // partial last vector tile
    failures += split_case(2, 15, 3, 1);    // unaligned segment boundaries
    failures += split_case(65536, 8, 1, 1); // exceeds grid.y
    failures += pack_case(2049, 3);
    failures += pack_case(1032, 9);
    failures += pack_case(8, 65536);
    std::cout << (failures ? "FAIL" : "OK") << " mtp_pack\n";
    return failures ? 1 : 0;
}
