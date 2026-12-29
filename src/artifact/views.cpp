#include "artifact/views.h"

namespace ninferno::artifact {

WeightView bind_view(const ParameterReference& reference,
                     const MaterializedArtifact& materialized) {
    if (reference.residency == Residency::Values) {
        throw ArtifactError(reference.name + ": owning values do not have parent backing");
    }
    if (reference.residency == Residency::File) {
        throw ArtifactError(reference.name +
                            ": a file-resident table is read from its file (table_rows_layout)");
    }
    WeightView out;
    out.shape             = reference.shape;
    std::uint64_t covered = 0;
    for (const auto& part : reference.binding.parts) {
        WeightRegion object;
        if (reference.residency != Residency::Host) {
            object = materialized.device_region(part.object);
        } else {
            const auto& parent = materialized.host_parent(part.object);
            object             = {&parent, 0, parent.geometry.elements};
        }
        if (part.begin >= part.end || part.end > object.end - object.begin) {
            throw ArtifactError(reference.name + ": invalid materialized region");
        }
        covered = checked_add(covered, part.end - part.begin, reference.name);
        out.parts.push_back({object.parent, object.begin + part.begin, object.begin + part.end});
    }
    if (covered != weight_element_count(out.shape)) {
        throw ArtifactError(reference.name + ": materialized coverage differs from logical shape");
    }
    return out;
}

} // namespace ninferno::artifact
