#include "models/qwen3_5/load/bindings.h"

#include "artifact/views.h"
#include "models/common/weight_use.h"

#include <cmath>
#include <vector>

namespace ninferno::models::qwen3_5::loading {

WeightUseId Bindings::use(WeightId id, std::string_view input) const {
    const auto& parameter = at(id);
    for (std::size_t i = 0; i < parameter.uses.size(); ++i) {
        if (parameter.uses[i].input == input) { return {id, i}; }
    }
    throw artifact::ArtifactError(parameter.reference.name + ": unresolved Use " +
                                  std::string(input));
}

WeightId Bindings::parameter(std::string name, artifact::Shape shape,
                             std::vector<std::string> inputs, std::optional<QType> exact_format,
                             artifact::Residency residency) {
    auto reference = binder.parameter(name, std::move(shape), residency, exact_format);
    return add(std::move(name), std::move(reference), inputs);
}

WeightId Bindings::leading_rows(std::string name, artifact::Shape shape, std::uint64_t rows,
                                std::vector<std::string> inputs,
                                std::optional<QType> exact_format) {
    auto reference = binder.leading_rows(name, std::move(shape), rows, exact_format);
    return add(std::move(name), std::move(reference), inputs);
}

WeightId Bindings::add(std::string name, artifact::ParameterReference reference,
                       const std::vector<std::string>& inputs) {
    if (parameters_.contains(name)) {
        throw artifact::ArtifactError(name + ": duplicate model parameter declaration");
    }
    PendingWeight pending;
    pending.reference = std::move(reference);
    for (const auto& input : inputs) {
        const auto use = read_weight_use(binder, name, input);
        WeightUse result;
        result.input                    = input;
        result.policy                   = use.policy;
        result.activation_input_divisor = use.activation_input_divisor;
        pending.uses.push_back(std::move(result));
    }
    for (const auto& part : pending.reference.binding.parts) {
        pending.source_objects.push_back(
            artifact::object_id(binder.reader().directory().object(part.object)));
    }
    const WeightId id{weights.size()};
    parameters_.emplace(std::move(name), id);
    weights.push_back(std::move(pending));
    return id;
}

WeightId Bindings::mapped(std::string name, artifact::Shape shape) {
    if (parameters_.contains(name)) {
        throw artifact::ArtifactError(name + ": duplicate model parameter declaration");
    }
    PendingWeight pending;
    pending.reference = binder.parameter(name, std::move(shape), artifact::Residency::Mapped);
    for (const auto& part : pending.reference.binding.parts) {
        pending.source_objects.push_back(
            artifact::object_id(binder.reader().directory().object(part.object)));
    }
    const WeightId id{weights.size()};
    parameters_.emplace(std::move(name), id);
    weights.push_back(std::move(pending));
    return id;
}

WeightId Bindings::file(std::string name, artifact::Shape shape) {
    if (parameters_.contains(name)) {
        throw artifact::ArtifactError(name + ": duplicate model parameter declaration");
    }
    PendingWeight pending;
    pending.reference = binder.parameter(name, std::move(shape), artifact::Residency::File);
    for (const auto& part : pending.reference.binding.parts) {
        pending.source_objects.push_back(
            artifact::object_id(binder.reader().directory().object(part.object)));
    }
    const WeightId id{weights.size()};
    parameters_.emplace(std::move(name), id);
    weights.push_back(std::move(pending));
    return id;
}

WeightId Bindings::direct(std::string name, artifact::Shape shape, QType format) {
    return parameter(std::move(name), std::move(shape), {}, format);
}

void Bindings::join_rows(std::initializer_list<WeightId> rows) {
    std::vector<const artifact::ParameterReference*> references;
    for (const auto id : rows) { references.push_back(&at(id).reference); }
    binder.join_rows(references);
}

std::vector<BoundWeight> resolve_weights(std::vector<PendingWeight>&& pending,
                                         const artifact::MaterializedArtifact& materialized,
                                         const artifact::Reader& reader) {
    std::vector<BoundWeight> out;
    out.reserve(pending.size());
    for (auto& item : pending) {
        if (item.reference.residency == artifact::Residency::File) {
            auto rows     = artifact::table_rows_layout(reader, item.reference);
            auto geometry = reader.geometry(item.reference.binding.parts.at(0).object);
            BoundWeight bound{std::move(item.reference.name),
                              std::move(item.source_objects),
                              {},
                              std::move(item.uses)};
            bound.file_rows     = std::move(rows);
            bound.file_geometry = std::move(geometry);
            out.push_back(std::move(bound));
            continue;
        }
        auto view = artifact::bind_view(item.reference, materialized);
        out.push_back({std::move(item.reference.name), std::move(item.source_objects),
                       std::move(view), std::move(item.uses)});
    }
    return out;
}

} // namespace ninferno::models::qwen3_5::loading
