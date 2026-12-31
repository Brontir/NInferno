// fetch_gguf_head() for fetch_test.py: the first bytes of the GGUF file a fetch would choose.
//
//     fetch_head_probe SPEC QUANT BYTES CACHE [BEGIN]
//
// (BEGIN: the window from that offset, as gguf_quants_head_bytes reads it; "first" then holds its
// first 8 bytes in hex.)
// Prints {"commit", "path", "size", "bytes", "cached", "offline", "parts"} as one JSON line (QUANT
// "--include=GLOB,GLOB": the files those globs choose instead of a quantization); an error on
// stderr, exit 1. With QUANT --list, prints list_quants(SPEC) instead: [{"quant", "format",
// "bytes", "mtp_bytes", "drafter", "files"}]. With QUANT --holds or --holds-vision (BYTES the
// quantization, CACHE a snapshot directory), prints whether snapshot_holds_model() finds the model
// there (with its Vision projector). With QUANT --commit or --commit-fresh (BYTES ignored), prints
// current_commit(SPEC): the kept answer of a branch, or (fresh) the hub's own. With QUANT
// --headers=Q,Q (BYTES ignored), reads their headers as a plan does (read_gguf_headers, then
// fetch_gguf_header of each) and prints {quant: {"path", "file_bytes", "tensors", "tokens",
// "keys"}}; with QUANT --model-header (BYTES the quantization), its header as the conversion reads
// it (fetch_model_header): {"tensors", "joined_bytes", "blocks", "mtp_layers"}; with --config,
// fetch_config(SPEC). With QUANT --tensors, the safetensors files list_quants(SPEC) names as
// visit_safetensors reads them: {name: [dtype, bytes]}.
#include "convert/fetch.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <set>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 5 && argc != 6) {
        std::fprintf(stderr, "usage: fetch_head_probe SPEC QUANT BYTES CACHE\n");
        return 2;
    }
    try {
        ninferno::convert::FetchOptions options;
        options.cache = argv[4];
        if (std::string(argv[2]) == "--list") {
            nlohmann::json rows = nlohmann::json::array();
            for (const auto& q : ninferno::convert::list_quants(argv[1], options).quants) {
                rows.push_back({{"quant", q.quant},
                                {"format", q.format},
                                {"bytes", q.bytes},
                                {"mtp_bytes", q.mtp_bytes},
                                {"drafter", q.drafter},
                                {"files", q.paths()}});
            }
            std::printf("%s\n", rows.dump().c_str());
            return 0;
        }
        // --heads=Q,Q TABLE_END CACHE HIDDEN:VOCAB[:tied]: gguf_quants_head_bytes as {quant: bytes}.
        if (const std::string heads = argv[2]; heads.rfind("--heads=", 0) == 0 && argc == 6) {
            std::vector<std::string> quants;
            for (std::size_t at = 8; at <= heads.size();) {
                const std::size_t comma = heads.find(',', at);
                const std::size_t end   = comma == std::string::npos ? heads.size() : comma;
                quants.push_back(heads.substr(at, end - at));
                at = end + 1;
            }
            const std::string shape = argv[5];
            const auto colon        = shape.find(':');
            const auto hidden       = std::stoull(shape.substr(0, colon));
            const auto vocab        = std::stoull(shape.substr(colon + 1));
            const bool tied         = shape.find(":tied") != std::string::npos;
            std::set<std::string> ties;
            nlohmann::json out = ninferno::convert::gguf_quants_head_bytes(
                argv[1], options, quants, std::stoull(argv[3]), hidden, vocab, tied, &ties);
            for (const auto& q : ties) { out[q + "#tied"] = true; }
            std::printf("%s\n", out.dump().c_str());
            return 0;
        }
        const auto listed = [](const std::string& text) {
            std::vector<std::string> out;
            for (std::size_t at = 0; at <= text.size();) {
                const std::size_t end = std::min(text.find(',', at), text.size());
                out.push_back(text.substr(at, end - at));
                at = end + 1;
            }
            return out;
        };
        if (const std::string headers = argv[2]; headers.rfind("--headers=", 0) == 0) {
            const std::vector<std::string> quants = listed(headers.substr(10));
            ninferno::convert::read_gguf_headers(argv[1], options, quants);
            nlohmann::json out = nlohmann::json::object();
            for (const auto& quant : quants) {
                options.quant          = quant;
                const auto header      = ninferno::convert::fetch_gguf_header(argv[1], options);
                const auto tokens      = header.file.metadata.find("tokenizer.ggml.tokens");
                nlohmann::json tensors = nlohmann::json::array();
                for (const auto& t : header.file.tensors) { tensors.push_back({t.name, t.offset}); }
                out[quant] = {{"path", header.path},
                              {"file_bytes", header.file_bytes},
                              {"tensors", tensors},
                              {"tokens", tokens != header.file.metadata.end()
                                             ? *tokens
                                             : nlohmann::json(nullptr)},
                              {"keys", header.file.metadata.size()}};
            }
            std::printf("%s\n", out.dump().c_str());
            return 0;
        }
        if (std::string(argv[2]) == "--tensors") {
            const auto listing = ninferno::convert::list_quants(argv[1], options);
            ninferno::convert::FetchPlan plan;
            plan.repo          = argv[1];
            plan.commit        = listing.commit;
            plan.files         = listing.quants.at(0).paths();
            nlohmann::json out = nlohmann::json::object();
            ninferno::convert::visit_safetensors(
                plan, options,
                [&](const std::string& name, const std::string& dtype, std::uint64_t bytes) {
                    out[name] = {dtype, bytes};
                });
            std::printf("%s\n", out.dump().c_str());
            return 0;
        }
        if (std::string(argv[2]) == "--model-header") {
            options.quant        = argv[3];
            const auto file      = ninferno::convert::fetch_model_header(argv[1], options).file;
            const auto arch      = file.metadata.value("general.architecture", std::string());
            nlohmann::json names = nlohmann::json::array();
            for (const auto& t : file.tensors) { names.push_back(t.name); }
            const nlohmann::json out{
                {"tensors", names},
                {"joined_bytes", file.joined_bytes},
                {"blocks", file.metadata.value(arch + ".block_count", 0)},
                {"mtp_layers", file.metadata.value(arch + ".nextn_predict_layers", 0)}};
            std::printf("%s\n", out.dump().c_str());
            return 0;
        }
        if (std::string(argv[2]) == "--config") {
            std::printf("%s\n", ninferno::convert::fetch_config(argv[1], options).dump().c_str());
            return 0;
        }
        if (std::string(argv[2]) == "--commit" || std::string(argv[2]) == "--commit-fresh") {
            const auto commit = ninferno::convert::current_commit(
                argv[1], options, std::string(argv[2]) == "--commit-fresh");
            std::printf("%s\n", commit.value_or("").c_str());
            return 0;
        }
        if (std::string(argv[2]) == "--holds" || std::string(argv[2]) == "--holds-vision") {
            options.quant    = argv[3];
            const bool holds = ninferno::convert::snapshot_holds_model(
                argv[4], options, argv[1], std::string(argv[2]) == "--holds-vision");
            std::printf("%s\n", holds ? "true" : "false");
            return 0;
        }
        if (const std::string quant = argv[2]; quant.rfind("--include=", 0) == 0) {
            std::string globs = quant.substr(10);
            for (std::size_t at = 0; at <= globs.size();) {
                const std::size_t comma = globs.find(',', at);
                const std::size_t end   = comma == std::string::npos ? globs.size() : comma;
                options.include.push_back(globs.substr(at, end - at));
                at = end + 1;
            }
        } else {
            options.quant = quant;
        }
        const std::uint64_t begin = argc == 6 ? std::stoull(argv[5]) : 0;
        const auto head =
            ninferno::convert::fetch_gguf_head(argv[1], options, std::stoull(argv[3]), 0, begin);
        std::string first;
        for (std::size_t i = 0; i < head.bytes.size() && i < 8; ++i) {
            char hex[3];
            std::snprintf(hex, sizeof hex, "%02x", static_cast<unsigned char>(head.bytes[i]));
            first += hex;
        }
        const nlohmann::json out{{"commit", head.commit},        {"path", head.path},
                                 {"size", head.size},            {"bytes", head.bytes.size()},
                                 {"cached", head.cached},        {"offline", head.offline},
                                 {"parts", head.parts},          {"first", first}};
        std::printf("%s\n", out.dump().c_str());
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "fetch_head_probe: %s\n", error.what());
        return 1;
    }
}
