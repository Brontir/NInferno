#include "artifact/binder.h"
#include "artifact/fixture.h"
#include "artifact/formats.h"
#include "artifact/views.h"
#include "core/arena.h"
#include "core/debug_poison.h"
#include "core/device.h"
#include "core/weight_peak.h"
#include "ninferno/types.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace ninferno::test {
void materialization_cuda_errors(DeviceContext& device);
}

namespace {

using namespace ninferno;
using namespace ninferno::artifact;
using namespace ninferno::test::artifact_fixture;

void materialization(DeviceContext& device) {
    Fixture fixture;
    fixture.write(true);
    std::optional<MaterializedArtifact> backing;
    ParameterReference row;
    ObjectHandle quantized;
    ObjectHandle divisors;
    ObjectHandle resource;
    const std::byte* original_host = nullptr;
    {
        Reader reader(fixture.entry);
        Binder binder(reader);
        (void)binder.parameter("matrix", {2, 130});
        row       = binder.parameter("row", {1, 130});
        quantized = reader.find("q5");
        divisors  = reader.find("divisors");
        (void)binder.parameter("values", {2}, Residency::Host, QType::FP32);
        binder.require_device(divisors);
        resource      = binder.resource("text", "tokenizer.json");
        original_host = binder.host_object(divisors).data();
        backing.emplace(materialize(reader, std::move(binder).finish(), device));
    }
    const auto& stats = backing->stats();
    require(stats.device_object_count == 2 && stats.h2d_bytes == 536 &&
                stats.device_capacity_bytes == 776 && stats.retained_host_bytes == 13,
            "resident parents were duplicated or file gaps were allocated");
    require(backing->host_bytes(divisors).data() == original_host,
            "retained Host bytes moved after creating borrowed resource views");
    require(backing->host_bytes(resource).size() == 5,
            "Host resource was lost after Reader destruction");
    const auto view   = bind_view(row, *backing);
    const auto native = native_weight(view);
    require(native.n == 1 && native.k == 130 &&
                native.payload == backing->device_parent(quantized).data,
            "row view no longer refers to its owning parent");
    std::vector<std::byte> downloaded(528);
    CUDA_CHECK(cudaMemcpy(downloaded.data(), backing->device_parent(quantized).data,
                          downloaded.size(), cudaMemcpyDeviceToHost));
    require(std::equal(downloaded.begin(), downloaded.end(), fixture.payload.begin() + 256),
            "cross-file upload changed encoded parent bytes");
    std::array<std::byte, 8> values{};
    CUDA_CHECK(cudaMemcpy(values.data(), backing->device_parent(divisors).data, values.size(),
                          cudaMemcpyDeviceToHost));
    require(std::equal(values.begin(), values.end(), backing->host_bytes(divisors).begin()),
            "Host/device demand did not retain identical bytes");
    std::array<std::byte, 1> code{};
    CUDA_CHECK(cudaMemcpy(code.data(), native.qdata, 1, cudaMemcpyDeviceToHost));
    require(code[0] == std::byte{0x52}, "native row pointer addressed a different row");
}

// Binder::leading_rows: the first of the two rows alone is on the device, every plane of it as in
// the file; asked for whole as well, the object is there whole.
void leading_rows(DeviceContext& device) {
    Fixture fixture;
    fixture.write(true);
    const Reader reader(fixture.entry);
    const ObjectHandle parent = reader.find("q5");
    for (const bool whole : {false, true}) {
        Binder binder(reader);
        const auto first = binder.leading_rows("matrix", {2, 130}, 1);
        if (whole) { (void)binder.parameter("row", {1, 130}); }
        const auto backing = materialize(reader, std::move(binder).finish(), device);
        const auto cut     = *weight_row_prefix(reader.geometry(parent), 1);
        require(first.shape == Shape{1, 130} &&
                    backing.stats().device_capacity_bytes == (whole ? 528 : cut.bytes) &&
                    backing.stats().h2d_bytes ==
                        (whole ? 528 : cut.code_bytes + cut.high_bytes + cut.scale_bytes),
                "leading rows took another part of the object");
        const auto weight = native_weight(bind_view(first, backing));
        require(weight.n == 1 && weight.k == 130, "leading rows lost their shape");
        const auto& stored = reader.geometry(parent);
        const auto same    = [&](const void* plane, std::uint64_t offset, std::uint64_t bytes) {
            std::vector<std::byte> got(bytes);
            CUDA_CHECK(cudaMemcpy(got.data(), plane, bytes, cudaMemcpyDeviceToHost));
            return std::equal(got.begin(), got.end(),
                                 fixture.payload.begin() + static_cast<std::ptrdiff_t>(256 + offset));
        };
        require(same(weight.qdata, 0, stored.code_bytes_per_row) &&
                    same(weight.qhigh, stored.high_offset, stored.high_bytes_per_row) &&
                    same(weight.scales, stored.scale_offset, stored.scale_bytes_per_row),
                "a plane of the leading rows differs from the file's");
    }
}

// Upload::Beside: the objects have their places at once, their bytes after finish_upload.
void upload_beside(DeviceContext& device) {
    Fixture fixture;
    fixture.write(true);
    const Reader reader(fixture.entry);
    const ObjectHandle parent = reader.find("q5");
    std::vector<StartupStatus> told; // of the upload's phase
    const StartupObserver observer{.callback = [&](const StartupEvent& event) {
        if (event.phase == StartupPhase::WeightsMaterialize) { told.push_back(event.status); }
    }};
    const auto start = [&] {
        Binder binder(reader);
        (void)binder.parameter("matrix", {2, 130});
        told.clear();
        return materialize(reader, std::move(binder).finish(), device, &observer, Upload::Beside);
    };
    {
        MaterializedArtifact begun = start();
        require(begun.has_device(parent) && begun.stats().h2d_bytes == 528,
                "an upload beside the caller lacks its objects' places");
        MaterializedArtifact backing = std::move(begun);
        backing.finish_upload();
        std::vector<std::byte> downloaded(528);
        CUDA_CHECK(cudaMemcpy(downloaded.data(), backing.device_parent(parent).data,
                              downloaded.size(), cudaMemcpyDeviceToHost));
        require(std::equal(downloaded.begin(), downloaded.end(), fixture.payload.begin() + 256),
                "an upload beside the caller changed bytes");
        const std::uint64_t read = backing.stats().read_bytes;
        require(read >= 528 && backing.stats().upload_seconds > 0,
                "a finished upload did not tell what it took");
        backing.finish_upload();
        require(backing.stats().read_bytes == read, "a second finish_upload did something");
        require(told.front() == StartupStatus::Begin && told.back() == StartupStatus::Complete,
                "the upload's phase did not complete");
    }
    { const MaterializedArtifact dropped = start(); }
    require(told.back() == StartupStatus::Complete || told.back() == StartupStatus::Failed,
            "a dropped upload left its phase open");

    std::filesystem::resize_file(fixture.directory / "weights-second.bin", 0);
    MaterializedArtifact cut = start();
    rejects([&] { cut.finish_upload(); }, "an upload of a cut file finished");
}

// Residency::Mapped: the cross-file parent is read into pinned host memory and bound at a device
// address, without a device arena or an upload; one object is never both copied and mapped.
void mapped_residency(DeviceContext& device) {
    Fixture fixture;
    fixture.write(true);
    std::optional<MaterializedArtifact> backing;
    ParameterReference row;
    ObjectHandle quantized;
    {
        Reader reader(fixture.entry);
        Binder binder(reader);
        row       = binder.parameter("row", {1, 130}, Residency::Mapped);
        quantized = reader.find("q5");
        backing.emplace(materialize(reader, std::move(binder).finish(), device));
    }
    const auto& stats = backing->stats();
    require(stats.device_capacity_bytes == 0 && stats.h2d_bytes == 0 &&
                stats.device_object_count == 0 && stats.mapped_object_count == 1 &&
                stats.mapped_host_bytes == 528,
            "a mapped parent was placed in the device arena");
    const auto native = native_weight(bind_view(row, *backing));
    require(backing->has_device(quantized) &&
                native.payload == backing->device_parent(quantized).data,
            "the mapped row does not address its parent");
    std::vector<std::byte> read(528);
    CUDA_CHECK(cudaMemcpy(read.data(), backing->device_parent(quantized).data, read.size(),
                          cudaMemcpyDefault));
    require(std::equal(read.begin(), read.end(), fixture.payload.begin() + 256),
            "mapped bytes differ from the cross-file parent");
    std::array<std::byte, 1> code{};
    CUDA_CHECK(cudaMemcpy(code.data(), native.qdata, 1, cudaMemcpyDefault));
    require(code[0] == std::byte{0x52}, "mapped row pointer addressed a different row");

    Reader reader(fixture.entry);
    Binder binder(reader);
    (void)binder.parameter("matrix", {2, 130});
    (void)binder.parameter("row", {1, 130}, Residency::Mapped);
    rejects([&] { (void)std::move(binder).finish(); },
            "one object was demanded both in the arena and mapped");
}

void failure_and_host_only(DeviceContext& device) {
    Fixture fixture;
    fixture.write();
    {
        std::fstream part(fixture.directory / "weights-second.bin",
                          std::ios::binary | std::ios::in | std::ios::out);
        part.seekp(16);
        part.put(0);
    }
    {
        Reader reader(fixture.entry);
        Binder binder(reader);
        (void)binder.parameter("matrix", {2, 130});
        rejects([&] { (void)materialize(reader, std::move(binder).finish(), device); },
                "invalid required continuation was uploaded");
    }
    fixture.write();
    Reader reader(fixture.entry);
    Binder binder(reader);
    const auto resource = binder.resource("text", "tokenizer.json");
    auto backing        = materialize(reader, std::move(binder).finish(), device);
    require(backing.stats().device_capacity_bytes == 0 && backing.stats().h2d_bytes == 0 &&
                backing.host_bytes(resource).size() == 5,
            "Host-only demand allocated device weights");
    materialization(device);
}

void file_roundtrip(DeviceContext& device, const std::filesystem::path& path, bool writer_fixture) {
    std::optional<MaterializedArtifact> storage;
    std::map<std::size_t, std::vector<std::byte>> expected;
    std::vector<ParameterReference> parameters;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> placements; // arena offset, bytes
    {
        Reader reader(path);
        require(reader.file_bytes() < 32ULL * 1024 * 1024,
                "this complete-byte fixture check is limited to small artifacts");
        Binder binder(reader);
        for (const auto& [name, binding] : reader.directory().bindings) {
            auto shape = binding.whole_object
                             ? reader.directory().tensor(binding.parts.front().object).shape
                             : Shape{binding.elements};
            parameters.push_back(binder.parameter(name, std::move(shape)));
        }
        for (const auto& [key, use] : reader.directory().uses) {
            for (const auto& [name, auxiliary] : use.auxiliaries) {
                (void)binder.values(auxiliary);
            }
        }
        for (const auto& [name, component] : reader.directory().components) {
            for (const auto& [role, object] : component.resources) {
                (void)binder.resource(name, role);
            }
        }
        auto plan = std::move(binder).finish();
        placements.clear();
        for (const auto& placement : plan.device_objects) {
            placements.emplace_back(placement.offset, placement.bytes);
        }
        for (const auto& placement : plan.device_objects) {
            auto bytes = reader.read_object(placement.object);
            if (writer_fixture && reader.directory().tensor(placement.object).id == "matrix") {
                require(bytes.size() == 130 * 130 * 2, "Python writer changed tensor dimensions");
                for (std::size_t i = 0; i < bytes.size(); ++i) {
                    require(bytes[i] == std::byte((i * 37 + 11) % 251),
                            "C++ reading differs from known Python writer input bytes");
                }
            }
            expected.emplace(placement.object.index, std::move(bytes));
        }
        storage.emplace(materialize(reader, std::move(plan), device));
    }
    for (const auto& [index, bytes] : expected) {
        std::vector<std::byte> actual(bytes.size());
        CUDA_CHECK(cudaMemcpy(actual.data(), storage->device_parent({index}).data, actual.size(),
                              cudaMemcpyDeviceToHost));
        require(actual == bytes, "small artifact upload differs from source bytes");
    }
    for (const auto& parameter : parameters) {
        const auto view        = bind_view(parameter, *storage);
        std::uint64_t elements = 0;
        for (const auto& part : view.parts) {
            elements += part.end - part.begin;
            require(part.parent->data != nullptr, "resolved view lost its parent");
        }
        require(elements == weight_element_count(view.shape),
                "resolved view lost logical coverage");
    }
    // Under --debug-poison the arena starts as poison: every byte outside the objects (the
    // alignment gaps) must still hold it, which shows the poison was there for the upload to
    // overwrite - so the byte-exact comparison above also proves no object byte was left unwritten
    // (no NaN in parameters after load, whatever the buffer held).
    if (const auto poison = debug_poison_byte(); poison && !expected.empty()) {
        const auto first             = expected.begin()->first;
        const std::byte* object_base = storage->device_parent({first}).data;
        std::uint64_t first_offset   = 0;
        std::uint64_t extent         = 0;
        for (std::size_t i = 0; i < placements.size(); ++i) {
            extent = std::max(extent, placements[i].first + placements[i].second);
        }
        std::size_t index = 0;
        for (const auto& [index_key, bytes] : expected) {
            if (index_key == first) { first_offset = placements[index].first; }
            ++index;
        }
        std::vector<std::byte> arena(extent);
        CUDA_CHECK(cudaMemcpy(arena.data(), object_base - first_offset, arena.size(),
                              cudaMemcpyDeviceToHost));
        std::vector<bool> covered(extent, false);
        for (const auto& [offset, bytes] : placements) {
            std::fill(covered.begin() + static_cast<std::ptrdiff_t>(offset),
                      covered.begin() + static_cast<std::ptrdiff_t>(offset + bytes), true);
        }
        std::uint64_t gaps = 0, unpoisoned = 0;
        for (std::uint64_t i = 0; i < extent; ++i) {
            if (covered[i]) { continue; }
            ++gaps;
            unpoisoned += arena[i] != std::byte(*poison) ? 1 : 0;
        }
        std::cout << path.filename().string() << ": poisoned arena, " << placements.size()
                  << " objects, " << gaps << " gap bytes, " << unpoisoned
                  << " of them not poison\n";
        require(gaps > 0 && unpoisoned == 0, "the weight arena was not poisoned before the upload");
    }
    std::cout << path.filename().string() << ": all bound parent bytes and logical views passed\n";
}

void staging_reuse(DeviceContext& device) {
    // More than one full staging ring, with distinct pages and a partial final block.
    constexpr std::size_t bytes = 5ULL * 64 * 1024 * 1024 + 1024;
    Fixture fixture;
    fixture.payload.clear();
    fixture.root    = {{"components", {{"text", {{"config", Json::object()}}}}},
                       {"objects", Json::array({{{"id", "large"},
                                                 {"kind", "tensor"},
                                                 {"shape", {bytes / 2}},
                                                 {"format", "bf16"},
                                                 {"layout", "contiguous_le_v1"},
                                                 {"offset", 0},
                                                 {"bytes", bytes}}})},
                       {"bindings", {{"large", {{"object", "large"}}}}},
                       {"uses", Json::array()},
                       {"files", Json::array({{{"path", nullptr}, {"payload_bytes", bytes}}})}};
    const auto text = fixture.root.dump();
    std::array<std::byte, 4096> header{};
    const std::array<unsigned char, 8> magic{'N', 'I', 'n', 'f', 'e', 'r', 'n', 'o'};
    for (std::size_t i = 0; i < magic.size(); ++i) { header[i] = std::byte(magic[i]); }
    put_word(header, 8, text.size(), 8);
    std::memcpy(header.data() + 32, text.data(), text.size());
    std::ofstream file(fixture.entry, std::ios::binary | std::ios::trunc);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char*>(header.data()), header.size());
    std::array<std::byte, 4096> page{};
    for (std::size_t offset = 0; offset < bytes; offset += page.size()) {
        for (std::size_t i = 0; i < page.size(); ++i) {
            page[i] = std::byte(((offset + i) * 17 + (offset / 4096) * 13) % 251);
        }
        file.write(reinterpret_cast<const char*>(page.data()),
                   std::min(page.size(), bytes - offset));
    }
    file.close();
    Reader reader(fixture.entry);
    Binder binder(reader);
    (void)binder.parameter("large", {bytes / 2});
    auto backing     = materialize(reader, std::move(binder).finish(), device);
    const auto* base = backing.device_parent(reader.find("large")).data;
    std::vector<std::byte> chunk(1024 * 1024);
    for (std::size_t offset = 0; offset < bytes; offset += chunk.size()) {
        const auto count = std::min(chunk.size(), bytes - offset);
        CUDA_CHECK(cudaMemcpy(chunk.data(), base + offset, count, cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < count; ++i) {
            const auto position = offset + i;
            require(chunk[i] == std::byte((position * 17 + (position / 4096) * 13) % 251),
                    "staging slot reuse overwrote an in-flight or later block");
        }
    }
}

// An act-order u4 plane (row_group_zp_ordered_v1) binds only when its column order is a
// permutation of K: a kernel gathers input column order[j] for every j.
void column_order(DeviceContext& device) {
    constexpr std::size_t bytes = 1024; // u4_g32 [1, 64]: codes, zeros @256, scales @512, order @768
    const auto artifact = [&](Fixture& fixture, bool valid) {
        fixture.payload.clear();
        fixture.root = {{"components", {{"text", {{"config", Json::object()}}}}},
                        {"objects", Json::array({{{"id", "ordered"},
                                                  {"kind", "tensor"},
                                                  {"shape", {1, 64}},
                                                  {"format", "u4_g32_zp_fp16"},
                                                  {"layout", "row_group_zp_ordered_v1"},
                                                  {"offset", 0},
                                                  {"bytes", bytes}}})},
                        {"bindings", {{"ordered", {{"object", "ordered"}}}}},
                        {"uses", Json::array()},
                        {"files", Json::array({{{"path", nullptr}, {"payload_bytes", bytes}}})}};
        const auto text = fixture.root.dump();
        std::array<std::byte, 4096> header{};
        const std::array<unsigned char, 8> magic{'N', 'I', 'n', 'f', 'e', 'r', 'n', 'o'};
        for (std::size_t i = 0; i < magic.size(); ++i) { header[i] = std::byte(magic[i]); }
        put_word(header, 8, text.size(), 8);
        std::memcpy(header.data() + 32, text.data(), text.size());
        std::vector<std::byte> payload(bytes);
        for (std::size_t j = 0; j < 64; ++j) {
            put_word(payload, 768 + 4 * j, valid ? 63 - j : j / 2, 4); // reversed, or repeats
        }
        std::ofstream file(fixture.entry, std::ios::binary | std::ios::trunc);
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.write(reinterpret_cast<const char*>(header.data()), header.size());
        file.write(reinterpret_cast<const char*>(payload.data()), payload.size());
    };
    {
        Fixture fixture;
        artifact(fixture, true);
        Reader reader(fixture.entry);
        Binder binder(reader);
        (void)binder.parameter("ordered", {1, 64});
        auto backing        = materialize(reader, std::move(binder).finish(), device);
        const auto& parent  = backing.device_parent(reader.find("ordered"));
        std::array<std::uint32_t, 64> order{};
        CUDA_CHECK(cudaMemcpy(order.data(), parent.data + parent.geometry.order_offset,
                              sizeof(order), cudaMemcpyDeviceToHost));
        require(parent.geometry.order_offset == 768 && order[0] == 63 && order[63] == 0,
                "the column order plane did not reach the device");
    }
    Fixture fixture;
    artifact(fixture, false);
    rejects(
        [&] {
            Reader reader(fixture.entry);
            Binder binder(reader);
            (void)binder.parameter("ordered", {1, 64});
            (void)materialize(reader, std::move(binder).finish(), device);
        },
        "a column order that is not a permutation of K was bound");
}

// Binder::join_rows: four matrices of 130 columns in three row-scaled FP8 objects, the middle one
// (two matrices) with BF16 multipliers and its neighbours with FP32 ones, become one parent: the
// codes as stored, every multiplier the FP32 word of the same value.
void joined_rows(DeviceContext& device) {
    struct Object {
        const char* id;
        std::uint64_t rows;
        QType format;
        std::size_t offset = 0;
    };

    constexpr std::uint64_t kColumns = 130;
    // BF16 words: ordinary values, the smallest subnormal and normal, the largest, zero.
    const std::vector<std::uint32_t> narrow{0x3c12, 0x3a7f, 0x0001, 0x0080, 0x7f7f, 0x0000};
    const std::vector<std::uint32_t> wide{0x3c123457, 0x3a7fffff, 0x00000001,
                                          0x3f800000, 0x3d00ff01, 0x3b012345};
    const auto fixture_of = [&](Fixture& fixture, std::array<Object, 3>& objects) {
        std::size_t n = 0, w = 0;
        for (auto& object : objects) {
            const auto g  = weight_geometry(object.format, QuantLayout::RowScale,
                                            std::array{object.rows, kColumns});
            object.offset = (fixture.payload.size() + 255) / 256 * 256;
            fixture.payload.resize(object.offset + g.bytes);
            for (std::size_t i = 0; i < g.code_bytes; ++i) {
                fixture.payload[object.offset + i] = std::byte((i * 7 + object.offset / 256) & 127);
            }
            for (std::size_t r = 0; r < object.rows; ++r) {
                const bool f32 = object.format == QType::FP8_E4M3FN_ROW_F32;
                put_word(fixture.payload, object.offset + g.scale_offset + r * (f32 ? 4 : 2),
                         f32 ? wide[w++ % wide.size()] : narrow[n++ % narrow.size()], f32 ? 4 : 2);
            }
            fixture.root["objects"].push_back({{"id", object.id},
                                               {"kind", "tensor"},
                                               {"shape", {object.rows, kColumns}},
                                               {"format", format_name(object.format)},
                                               {"layout", "row_scale_v1"},
                                               {"offset", object.offset},
                                               {"bytes", g.bytes}});
        }
        const auto part = [](const char* id, std::uint64_t first, std::uint64_t last) {
            return Json{{"parts", Json::array({{{"object", id},
                                                {"range", {first * kColumns, last * kColumns}}}})}};
        };
        fixture.root["bindings"]["a"] = {{"object", objects[0].id}};
        fixture.root["bindings"]["b"] = part(objects[1].id, 0, 4);
        fixture.root["bindings"]["c"] = part(objects[1].id, 4, 6);
        fixture.root["bindings"]["d"] = {{"object", objects[2].id}};
        // The last file holds what is new, so that the codes come from past a file's boundary too.
        fixture.root["files"][2]["payload_bytes"] = fixture.payload.size() - 1280;
        fixture.write();
    };
    constexpr auto kBf16 = QType::FP8_E4M3FN_ROW_BF16;
    constexpr auto kFp32 = QType::FP8_E4M3FN_ROW_F32;
    // The parent of `names` in that order after a load, null where they stay apart.
    const auto load = [&](const Reader& reader, std::initializer_list<const char*> names,
                          std::optional<MaterializedArtifact>& backing, WeightView& all) {
        const std::map<std::string, std::uint64_t> rows{{"a", 3}, {"b", 4}, {"c", 2}, {"d", 3}};
        Binder binder(reader);
        std::vector<ParameterReference> references;
        for (const char* name : names) {
            references.push_back(binder.parameter(name, {rows.at(name), kColumns}));
        }
        std::vector<const ParameterReference*> pointers;
        for (const auto& reference : references) { pointers.push_back(&reference); }
        binder.join_rows(pointers);
        backing.emplace(materialize(reader, std::move(binder).finish(), device));
        all = {{0, kColumns}, {}};
        for (const auto& reference : references) {
            const auto view = bind_view(reference, *backing);
            all.shape[0] += view.shape[0];
            all.parts.insert(all.parts.end(), view.parts.begin(), view.parts.end());
        }
        for (const auto& part : all.parts) {
            if (part.parent != all.parts.front().parent) { return false; }
        }
        return true;
    };
    std::optional<MaterializedArtifact> backing;
    WeightView all;
    {
        Fixture fixture;
        std::array<Object, 3> objects{
            {{"wide", 3, kFp32}, {"narrow", 6, kBf16}, {"last", 3, kFp32}}};
        fixture_of(fixture, objects);
        {
            const Reader reader(fixture.entry);
            require(load(reader, {"a", "b", "c", "d"}, backing, all),
                    "FP8 rows with both scale words stayed apart");
        }
        const auto& parent = *all.parts.front().parent;
        const auto expected =
            weight_geometry(kFp32, QuantLayout::RowScale, std::array{std::uint64_t{12}, kColumns});
        require(parent.geometry.format == kFp32 && parent.geometry.bytes == expected.bytes &&
                    parent.geometry.shape == expected.shape && is_complete_weight(all),
                "joined rows are no complete parent with FP32 multipliers");
        require(native_weight(all).n == 12, "joined rows are no native weight");
        if (weight_has_peak(parent.geometry)) {
            // The bound of the joined codes reaches the matrix a kernel is handed.
            DeviceArena again(sizeof(float));
            launch_weight_reach(parent.data, 12, kColumns, static_cast<float*>(again.base()),
                                nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            const float* const bound = native_weight(all).peak;
            float found = 0.0F, counted = 0.0F;
            require(bound != nullptr, "a row-scaled FP8 matrix lost its bound");
            CUDA_CHECK(cudaMemcpy(&found, bound, sizeof found, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&counted, again.base(), sizeof counted, cudaMemcpyDeviceToHost));
            require(found > 0.0F && found == counted, "the bound is not the joined rows' own");
        }
        std::vector<std::byte> want(expected.bytes), got(expected.bytes);
        std::size_t at = 0;
        for (const auto& object : objects) {
            std::copy_n(fixture.payload.begin() + static_cast<std::ptrdiff_t>(object.offset),
                        object.rows * kColumns, want.begin() + static_cast<std::ptrdiff_t>(at));
            at += object.rows * kColumns;
        }
        std::vector<std::uint32_t> words(wide.begin(), wide.begin() + 3);
        for (const auto word : narrow) { words.push_back(word << 16); }
        words.insert(words.end(), wide.begin() + 3, wide.end());
        for (std::size_t r = 0; r < words.size(); ++r) {
            put_word(want, expected.scale_offset + 4 * r, words[r], 4);
        }
        CUDA_CHECK(cudaMemcpy(got.data(), parent.data, got.size(), cudaMemcpyDeviceToHost));
        require(got == want, "joining changed a code, a multiplier's value or the padding");
        require(backing->stats().h2d_bytes == expected.bytes &&
                    backing->stats().device_capacity_bytes == expected.bytes,
                "joined rows took more device memory than their parent");
        const Reader reader(fixture.entry);
        require(!load(reader, {"a", "b"}, backing, all), "a part of an object was joined");
        require(!load(reader, {"b", "c", "a", "c"}, backing, all), "an object was joined twice");
        require(load(reader, {"d", "b", "c"}, backing, all) && is_complete_weight(all),
                "rows were not joined in the order they were asked for");
    }
    for (const auto format : {kBf16, kFp32}) {
        Fixture fixture;
        std::array<Object, 3> objects{{{"x", 3, format}, {"y", 6, format}, {"z", 3, format}}};
        fixture_of(fixture, objects);
        const Reader reader(fixture.entry);
        require(!load(reader, {"a", "b", "c", "d"}, backing, all),
                "objects of one scale word were joined");
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        int count         = 0;
        const auto result = cudaGetDeviceCount(&count);
        if (result == cudaErrorNoDevice || result == cudaErrorInsufficientDriver ||
            (result == cudaSuccess && count == 0)) {
            return 77;
        }
        CUDA_CHECK(result);
        DeviceContext device;
        // --debug-poison BYTE before the file arguments: the weight arena starts as that poison.
        if (argc >= 3 && std::string_view(argv[1]) == "--debug-poison") {
            ninferno::set_debug_poison(ninferno::parse_debug_poison(argv[2]), {});
            argc -= 2;
            argv += 2;
        }
        if (argc == 3 && (std::string_view(argv[1]) == "--artifact" ||
                          std::string_view(argv[1]) == "--writer-fixture")) {
            file_roundtrip(device, argv[2], std::string_view(argv[1]) == "--writer-fixture");
            return 0;
        }
        if (argc != 1) {
            throw std::invalid_argument(
                "expected [--debug-poison BYTE] [--artifact|--writer-fixture PATH]");
        }
        materialization(device);
        leading_rows(device);
        failure_and_host_only(device);
        upload_beside(device);
        mapped_residency(device);
        ninferno::test::materialization_cuda_errors(device);
        staging_reuse(device);
        column_order(device);
        joined_rows(device);
        std::cout << "artifact materialization checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
