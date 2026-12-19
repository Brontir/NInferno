// Host-only checks of issued, padded work against the declared grids and snapshot rows.
#include "ops/generic/tile_work.h"

#include "ops/generic/kernel_facts.h"

#include <iostream>
#include <limits>
#include <string_view>

namespace {

using namespace ninferno;
namespace a  = ops::route_analyzer;
namespace g  = ops::detail::generic;
namespace kf = g::kernel_facts;
using F      = g::Family;
using E      = g::Epilogue;

int failures = 0;

void check(bool ok, std::string_view what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

g::RouteDescription description(const a::Call& call, g::Route ran) {
    g::RouteDescription d;
    d.resolved.executed = ran;
    d.tile              = g::route_tile(ran, call.epilogue, call.tokens);
    return d;
}

void integer_tiles(const DeviceClass& device) {
    const a::Call call{QType::GGML_Q4_K, E::Store, 64, 4096, 128};
    const auto ws = a::tile_work(device, call, description(call, {F::W4a8Mma, 5}));
    // Producer-warp tile, sm_89 (#978). Count both loops, each once per K step.
    const auto row = kf::w4a8_facts("89", {"W4a8Q45K<4>", 128, 64, 4, 2, 0, 0, 3, 4});
    check(ws && ws->ctas == 1 && ws->s8_ops == 2 * 64 * 128 * 4096 && ws->bf16_ops == 0 && row &&
              row->loop && row->producer &&
              ws->warp_instructions == 32U * (8U * row->loop->total + 4U * row->producer->total),
          "producer and tensor warps both issue");

    // A resolved route's geometry, including the zero-filled tail and the two weight sets.
    const a::Call tail{QType::GGML_Q4_0, E::SwiGlu, 129, 160, 33};
    const auto d =
        g::describe_route(device, {F::W4a8Mma, 0}, tail.qtype, ops::LinearPolicy::AllowA8,
                          tail.epilogue, tail.n, tail.k, tail.tokens, std::size_t{1} << 30);
    check(d.has_value(), "classic W4A8 admits a whole-block K tail");
    if (d) {
        const auto w = a::tile_work(device, tail, *d);
        check(w && w->ctas == 6 && w->s8_ops == 6 * 2 * 128 * 32 * 256 && w->warp_instructions,
              "classic W4A8 rounds all three axes and counts both gate and up");
    }

    const a::Call sums{QType::GGML_Q2_K, E::Store, 128, 256, 32};
    const auto q2 = a::tile_work(device, sums, description(sums, {F::W4a8Mma, 0}));
    check(q2 && q2->ctas == 1 && q2->s8_ops == 2 * 8 * 640 * 16 * 8 * 2,
          "additional Q2_K IMMA work comes from the counted loop");

    const a::Call i8{QType::Q4_G64_FP16, E::Store, 64, 512, 128};
    const auto narrow = a::tile_work(device, i8, description(i8, {F::I8Mma, 2}));
    const auto i8_row = kf::i8_facts("89", {2, 1, 4, 4, 0});
    check(narrow && narrow->ctas == 1 && narrow->s8_ops == 2 * 64 * 128 * 512 && i8_row &&
              i8_row->loop && narrow->warp_instructions == 8U * 2U * i8_row->loop->total,
          "I8 uses its own stage and snapshot");
}

void native_tiles(const DeviceClass& device) {
    for (const F family : {F::RegisterMma, F::StagedMma, F::TiledMma}) {
        const auto q = family == F::TiledMma ? QType::Q4_G64_FP16 : QType::BF16;
        const a::Call call{q, E::Store, 128, 512, 128};
        const auto work = a::tile_work(device, call, description(call, {family, 0}));
        check(work && work->bf16_ops == 2 * 128 * 512 * 128 && !work->warp_instructions &&
                  work->s8_ops == 0 && work->ctas == (family == F::RegisterMma ? 128U : 1U),
              "native BF16 product without invented instruction counts");
    }
}

void refused(DeviceClass device) {
    a::Call call{QType::GGML_Q4_K, E::Store, 128, 2048, 8};
    check(!a::tile_work(device, call, description(call, {F::RegisterMma, 0})),
          "register MMA with unknown min-term implementation");
    check(!a::tile_work(device, call, description(call, {F::GgmlVec, 0})), "missing tile");
    auto d = description(call, {F::W4a8Mma, 0});
    check(d.tile.has_value(), "W4A8 declares a tile");
    if (!d.tile) return;
    d.tile->k_split = 2;
    check(!a::tile_work(device, call, d), "nonuniform split K");
    d.tile->k_split          = 1;
    device.features.mma_slow = true;
    check(!a::tile_work(device, call, d), "emulated tensor instruction");
    device.features.mma_slow = false;
    call.tokens              = 0;
    check(!a::tile_work(device, call, d), "empty product");
    call.tokens = call.n = std::numeric_limits<std::int32_t>::max();
    check(!a::tile_work(device, call, d), "overflow cannot wrap to a small launch");
}

} // namespace

int main() {
    ninferno::BoardClassSpec spec;
    spec.pci_device_id = 0x2684;
    spec.major         = 8;
    spec.minor         = 9;
    spec.sms           = 128;
    const auto device  = ninferno::board_class(spec);
    integer_tiles(device);
    native_tiles(device);
    refused(device);
    return failures == 0 ? 0 : 1;
}
