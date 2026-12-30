#include "artifact/binder.h"

#include "artifact/framing.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>
#include <string>

namespace ninferno::artifact {

float HostValues::scalar_f32() const {
    if (format != QType::FP32 || elements != 1 || data.size() != 4) {
        throw ArtifactError("auxiliary requires one represented FP32 value");
    }
    return std::bit_cast<float>(read_u32_le(data.data()));
}

std::vector<std::int32_t> HostValues::integers() const {
    if (format != QType::INT32 || data.size() != checked_mul(elements, 4, "integer values")) {
        throw ArtifactError("semantic table requires INT32 values");
    }
    std::vector<std::int32_t> out;
    out.reserve(static_cast<std::size_t>(elements));
    for (std::size_t i = 0; i < elements; ++i) {
        out.push_back(std::bit_cast<std::int32_t>(read_u32_le(data.data() + i * 4)));
    }
    return out;
}

Binder::Binder(const Reader& reader)
    : reader_(reader), demands_(reader.directory().objects.size()) {}

ParameterReference Binder::parameter(std::string_view name, Shape shape, Residency residency,
                                     std::optional<QType> exact_format) {
    const auto found = reader_.directory().bindings.find(name);
    if (found == reader_.directory().bindings.end()) {
        throw ArtifactError("missing logical parameter " + std::string(name));
    }
    bound_.insert(std::string(name));
    return binding(std::string(name), found->second, std::move(shape), residency, exact_format);
}

ParameterReference Binder::binding(std::string name, const Binding& binding, Shape shape,
                                   Residency residency, std::optional<QType> exact_format) {
    if (weight_element_count(shape) != binding.elements ||
        (binding.whole_object &&
         reader_.directory().tensor(binding.parts.at(0).object).shape != shape)) {
        throw ArtifactError(name + ": logical shape differs from Binding coverage");
    }
    for (const auto& part : binding.parts) {
        const auto& geometry = reader_.geometry(part.object);
        if (exact_format && geometry.format != *exact_format) {
            throw ArtifactError(name +
                                ": representation does not match its mathematical value type");
        }
        if (residency == Residency::Device) {
            require_device(part.object);
        } else if (residency == Residency::Host) {
            (void)host_object(part.object);
        } else if (residency == Residency::Mapped) {
            require_mapped(part.object);
        } else if (residency == Residency::Remote) {
            require_remote(part.object);
        }
    }
    return {std::move(name), std::move(shape), binding, residency};
}

ParameterReference Binder::leading_rows(std::string_view name, Shape shape, std::uint64_t rows,
                                        std::optional<QType> exact_format) {
    // Residency::File demands nothing yet: how much of the object goes to the device is told below.
    auto out          = parameter(name, std::move(shape), Residency::File, exact_format);
    out.residency     = Residency::Device;
    const auto object = out.binding.parts.at(0).object;
    if (!out.binding.whole_object || !weight_row_prefix(reader_.geometry(object), rows)) {
        for (const auto& part : out.binding.parts) { require_device(part.object); }
        return out;
    }
    auto& demand             = demands_.at(object.index);
    const bool all           = demand.device && demand.rows == 0;
    const auto asked         = std::max(demand.rows, rows);
    out.shape[0]             = rows;
    out.binding.elements     = weight_element_count(out.shape);
    out.binding.parts        = {{object, 0, out.binding.elements}};
    out.binding.whole_object = false;
    require_device(object);
    if (!all) { demand.rows = asked; }
    return out;
}

const Use& Binder::use(std::string_view parameter, std::string_view input) const {
    const auto found = reader_.directory().uses.find({std::string(parameter), std::string(input)});
    if (found == reader_.directory().uses.end()) {
        throw ArtifactError("missing Use " + std::string(parameter) + "@" + std::string(input));
    }
    return found->second;
}

bool Binder::contains(std::string_view parameter) const {
    return reader_.directory().bindings.contains(parameter);
}

void Binder::require_device(ObjectHandle object, std::uint64_t alignment) {
    const auto& geometry = reader_.geometry(object);
    if (!alignment || (alignment & (alignment - 1))) {
        throw ArtifactError("device alignment must be a power of two");
    }
    auto& demand     = demands_.at(object.index);
    demand.device    = true;
    demand.rows      = 0;
    demand.alignment = std::max({demand.alignment, alignment, geometry.alignment});
}

void Binder::join_rows(std::span<const ParameterReference* const> rows) {
    std::vector<ObjectHandle> objects;
    std::uint64_t end = 0; // of what is covered of the last one
    bool bf16 = false, fp32 = false;
    for (const auto* reference : rows) {
        if (reference->residency != Residency::Device) { return; }
        for (const auto& part : reference->binding.parts) {
            const auto& geometry = reader_.geometry(part.object);
            if (objects.empty() || part.object != objects.back()) {
                // Whole objects, each once, of one width.
                if (part.begin != 0 || geometry.layout != QuantLayout::RowScale ||
                    std::ranges::find(objects, part.object) != objects.end() ||
                    (!objects.empty() &&
                     (end != reader_.geometry(objects.back()).elements ||
                      geometry.shape.at(1) != reader_.geometry(objects.back()).shape.at(1)))) {
                    return;
                }
                objects.push_back(part.object);
                bf16 = bf16 || geometry.format == QType::FP8_E4M3FN_ROW_BF16;
                fp32 = fp32 || geometry.format == QType::FP8_E4M3FN_ROW_F32;
            } else if (part.begin != end) {
                return;
            }
            end = part.end;
        }
    }
    if (!bf16 || !fp32 || end != reader_.geometry(objects.back()).elements) { return; }
    for (const auto& join : joins_) {
        for (const auto object : objects) {
            if (std::ranges::find(join, object) != join.end()) { return; }
        }
    }
    joins_.push_back(std::move(objects));
}

void Binder::require_mapped(ObjectHandle object) {
    (void)reader_.geometry(object);
    demands_.at(object.index).mapped = true;
}

void Binder::require_remote(ObjectHandle object) {
    (void)reader_.geometry(object);
    demands_.at(object.index).remote = true;
}

std::span<const std::byte> Binder::host_object(ObjectHandle object) {
    reader_.validate_object(object);
    auto& demand = demands_.at(object.index);
    if (!demand.host) {
        demand.host_data = reader_.read_object(object);
        read_bytes_      = checked_add(read_bytes_, demand.host_data.size(), "Host read bytes");
        demand.host      = true;
    }
    return demand.host_data;
}

ObjectHandle Binder::resource(std::string_view component, std::string_view role) {
    const auto& resources = reader_.directory().component(component).resources;
    const auto found      = resources.find(role);
    if (found == resources.end()) {
        throw ArtifactError(std::string(component) + ": missing resource " + std::string(role));
    }
    (void)host_object(found->second);
    return found->second;
}

HostValues Binder::values(const Binding& binding, std::optional<QType> format) {
    HostValues out;
    out.elements = binding.elements;
    if (binding.parts.empty()) { throw ArtifactError("value Binding is empty"); }
    const auto& first = reader_.directory().tensor(binding.parts.front().object).id;
    out.format = format.value_or(reader_.geometry(binding.parts.front().object).format);
    std::uint64_t word_bytes = 0;
    if (out.format == QType::BF16) {
        word_bytes = 2;
    } else if (out.format == QType::FP32 || out.format == QType::INT32) {
        word_bytes = 4;
    } else {
        throw ArtifactError("Host values of " + first +
                            " need a direct numeric format (BF16, FP32 or INT32)");
    }
    const auto total_bytes = checked_mul(out.elements, word_bytes, "Host value bytes");
    if (total_bytes > std::numeric_limits<std::size_t>::max()) {
        throw ArtifactError("Host values exceed size_t");
    }
    out.data.resize(static_cast<std::size_t>(total_bytes));
    std::size_t destination = 0;
    for (const auto& part : binding.parts) {
        const auto& geometry = reader_.geometry(part.object);
        if (geometry.layout != QuantLayout::Contiguous || geometry.format != out.format ||
            part.begin >= part.end || part.end > geometry.elements) {
            throw ArtifactError("Host values of " + reader_.directory().tensor(part.object).id +
                                " have an incompatible representation or range");
        }
        const auto bytes = checked_mul(part.end - part.begin, word_bytes, "value range");
        if (bytes > out.data.size() - destination) {
            throw ArtifactError("Host values of " + first + " cover more than the declared " +
                                std::to_string(out.elements) + " elements");
        }
        const auto source = checked_mul(part.begin, word_bytes, "value offset");
        auto target = std::span(out.data).subspan(destination, static_cast<std::size_t>(bytes));
        const auto& cached = demands_[part.object.index];
        if (cached.host) {
            std::memcpy(target.data(), cached.host_data.data() + source, target.size());
        } else {
            const auto& object = reader_.directory().tensor(part.object);
            reader_.read_into(checked_add(object.offset, source, "value file offset"), target);
            read_bytes_ = checked_add(read_bytes_, bytes, "Host read bytes");
        }
        destination += target.size();
    }
    if (destination != out.data.size()) {
        throw ArtifactError("Host values of " + first + " cover fewer than the declared " +
                            std::to_string(out.elements) + " elements");
    }
    owned_value_bytes_ = checked_add(owned_value_bytes_, out.data.size(), "owning value bytes");
    return out;
}

WeightGeometry device_geometry(const Reader& reader, const DevicePlacement& placement) {
    const auto& own = reader.geometry(placement.object);
    if (placement.rows != 0) { return weight_row_prefix(own, placement.rows).value(); }
    if (placement.joined.empty()) { return own; }
    std::uint64_t rows = own.shape.at(0);
    for (const auto object : placement.joined) {
        rows = checked_add(rows, reader.geometry(object).shape.at(0), "joined rows");
    }
    return weight_geometry(QType::FP8_E4M3FN_ROW_F32, QuantLayout::RowScale,
                           std::array{rows, own.shape.at(1)});
}

MaterializationPlan Binder::finish(UnusedBindings unused) && {
    MaterializationPlan plan;
    const auto component = [](std::string_view name) {
        return std::string(name.substr(0, std::min(name.find('/'), name.size())));
    };
    std::set<std::string> loaded;
    for (const auto& name : bound_) { loaded.insert(component(name)); }
    std::vector<std::string> ignored;
    for (const auto& [name, binding] : reader_.directory().bindings) {
        if (bound_.contains(name)) { continue; }
        (loaded.contains(component(name)) ? ignored : plan.unbound_bindings)
            .push_back(std::string(name));
    }
    if (unused == UnusedBindings::RefuseInLoadedComponents && !ignored.empty()) {
        std::string names;
        for (std::size_t i = 0; i < ignored.size() && i < 8; ++i) {
            names += (i ? ", " : "") + ignored[i];
        }
        throw ArtifactError(std::to_string(ignored.size()) +
                            " artifact binding(s) of a loaded component that the model never " +
                            "binds: " + names + (ignored.size() > 8 ? ", ..." : ""));
    }
    plan.source            = &reader_;
    plan.object_count      = demands_.size();
    plan.prior_read_bytes  = read_bytes_;
    plan.owned_value_bytes = owned_value_bytes_;
    // An object of joined rows is placed with the first of them.
    std::vector<const std::vector<ObjectHandle>*> joined(demands_.size(), nullptr);
    for (const auto& join : joins_) {
        for (const auto object : join) { joined[object.index] = &join; }
    }
    for (std::size_t i = 0; i < demands_.size(); ++i) {
        auto& demand = demands_[i];
        if (demand.device && demand.mapped) {
            // One object has one device address: the arena copy or the mapped host bytes.
            throw ArtifactError(reader_.directory().tensor(ObjectHandle{i}).id +
                                ": demanded both in device memory and mapped from the host");
        }
        if (demand.remote && (demand.device || demand.mapped)) {
            throw ArtifactError(reader_.directory().tensor(ObjectHandle{i}).id +
                                ": demanded both in memory and left in the file");
        }
        if (demand.mapped) { plan.mapped_objects.push_back(ObjectHandle{i}); }
        if (demand.remote) { plan.remote_objects.push_back(ObjectHandle{i}); }
        if (demand.device && (!joined[i] || joined[i]->front().index == i)) {
            DevicePlacement placement{
                .object = ObjectHandle{i}, .alignment = demand.alignment, .rows = demand.rows};
            if (joined[i]) {
                placement.joined.assign(joined[i]->begin() + 1, joined[i]->end());
                for (const auto object : placement.joined) {
                    placement.alignment =
                        std::max(placement.alignment, demands_[object.index].alignment);
                }
            }
            placement.bytes = device_geometry(reader_, placement).bytes;
            placement.offset =
                align_up(plan.device_capacity_bytes, placement.alignment, "device offset");
            plan.device_capacity_bytes =
                checked_add(placement.offset, placement.bytes, "device capacity");
            plan.device_objects.push_back(std::move(placement));
        }
        if (demand.host) {
            plan.host_objects.push_back({ObjectHandle{i}, std::move(demand.host_data)});
        }
    }
    return plan;
}

} // namespace ninferno::artifact
