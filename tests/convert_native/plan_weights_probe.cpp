// What the plan counts for a GGUF, read from its header, and for the file it was converted to, as
// one JSON line (plan_weights_test.py):
//   plan_weights_probe MODEL.gguf MODEL.ninferno
#include "convert/mtp_sidecar.h"
#include "product/plan/plan_facts.h"

#include <nlohmann/json.hpp>

#include <exception>
#include <filesystem>
#include <iostream>

namespace {

nlohmann::json counted(const ninferno::product::PlanSourceFacts& facts) {
    const auto& m = facts.model;
    return {{"weights", m.weight_bytes},
            {"host_table", m.host_table_bytes},
            {"mtp", m.mtp_bytes},
            {"routed", m.routed_expert_bytes},
            {"other", m.own_drafter_bytes + m.proposal_bytes}};
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: plan_weights_probe MODEL.gguf MODEL.ninferno\n";
        return 2;
    }
    try {
        const std::filesystem::path gguf(argv[1]);
        std::cout << nlohmann::json{{"header", counted(ninferno::product::plan_facts_of_gguf(
                                                   ninferno::convert::read_model_header(gguf),
                                                   std::filesystem::file_size(gguf)))},
                                    {"file",
                                     counted(ninferno::product::plan_facts_of_artifact(argv[2]))}}
                  << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
