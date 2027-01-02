#include "models/qwen3_5/program/joint_inputs.h"

#include "core/device.h"
#include <vector>

#include <algorithm>
#include <stdexcept>

namespace ninferno::models::qwen3_5::execution {
namespace {

struct PromptPack {
    int ids[768];
    PromptStart rows[8];
};

__global__ void publish_prompt(const __grid_constant__ PromptPack pack, int length, int count,
                               int* ids, int* positions, int* rotary, int* tables, int* slots) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < count) {
        if (tables) tables[i] = pack.rows[i].table;
        if (slots) slots[i] = pack.rows[i].slot;
    }
    if (i >= length) return;
    int row = 0;
    while (row < count - 1 && i >= pack.rows[row].end) ++row;
    const auto r  = pack.rows[row];
    const int pos = r.position + (i - r.begin);
    ids[i]        = pack.ids[i];
    positions[i]  = pos;
    if (rotary) rotary[i] = pos + r.delta;
}

bool try_publish_prompt(const int* tokens, int length, std::span<const PromptStart> rows, int* ids,
                        int* positions, int* rotary, int* tables, int* slots, cudaStream_t stream) {
    if (length < 1 || length > 768 || rows.empty() || rows.size() > 8) return false;
    PromptPack pack{};
    std::copy_n(tokens, length, pack.ids);
    std::copy(rows.begin(), rows.end(), pack.rows);
    publish_prompt<<<(length + 127) / 128, 128, 0, stream>>>(
        pack, length, static_cast<int>(rows.size()), ids, positions, rotary, tables, slots);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace

void upload_joint_inputs(std::span<const int> tokens, std::span<const PromptStart> rows, int* ids,
                         int* positions, int* rotary, int* tables, int* slots,
                         cudaStream_t stream) {
    if (try_publish_prompt(tokens.data(), static_cast<int>(tokens.size()), rows, ids, positions,
                           rotary, tables, slots, stream))
        return;
    std::vector<int> absolute, rotated, table, slot;
    absolute.reserve(tokens.size());
    if (rotary) rotated.reserve(tokens.size());
    for (const auto& row : rows) {
        for (int i = 0; i < row.end - row.begin; ++i) {
            absolute.push_back(row.position + i);
            if (rotary) rotated.push_back(row.position + i + row.delta);
        }
        table.push_back(row.table);
        if (slots) slot.push_back(row.slot);
    }
    const auto upload = [&](int* to, std::span<const int> data) {
        CUDA_CHECK(
            cudaMemcpyAsync(to, data.data(), data.size_bytes(), cudaMemcpyHostToDevice, stream));
    };
    upload(ids, tokens);
    upload(positions, absolute);
    if (rotary) upload(rotary, rotated);
    upload(tables, table);
    if (slots) upload(slots, slot);
}

} // namespace ninferno::models::qwen3_5::execution
