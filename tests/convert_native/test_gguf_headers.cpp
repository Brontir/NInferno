// Reading GGUF headers (convert/gguf_headers.h): the walk that finds a header's end at any cut of
// the bytes, a header read by its two ends beside another, what is kept on disk, and a parse that
// leaves the long arrays out, with the tokenizer files' roles told from what it keeps.

#include "convert/gguf.h"
#include "convert/gguf_headers.h"
#include "convert/gguf_resources.h"
#include "gguf_writer.h"
#include "support/temp_dir.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace ninferno::convert;
using ninferno::convert::testing::GgufWriter;
namespace fs = std::filesystem;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

struct Vocabulary {
    int tokens = 60000;
    int longer = -1; // this token is two bytes longer
    int merges = 30000;
};

// A quantization of the model: its own keys before the tokenizer, `after` more of them behind it,
// and two tensors of `type` (1: F16, 0: F32).
struct Quant {
    std::string name      = "Q4";
    int before            = 1;
    int after             = 1;
    std::uint32_t type    = 1;
    Vocabulary vocabulary = {};
};

struct File {
    std::string bytes;
    std::size_t header = 0; // where the tensors' data starts
};

File file_of(const Quant& q) {
    GgufWriter w;
    w.kv_str("general.architecture", "qwen35");
    for (int i = 0; i < q.before; ++i) { w.kv_str("general.before." + std::to_string(i), q.name); }
    std::vector<std::string> tokens;
    std::vector<std::int32_t> kinds;
    for (int i = 0; i < q.vocabulary.tokens; ++i) {
        tokens.push_back("tok" + std::to_string(i) + (i == q.vocabulary.longer ? "!!" : ""));
        kinds.push_back(i % 5);
    }
    w.kv_arr_str("tokenizer.ggml.tokens", tokens);
    w.kv_arr_i32("tokenizer.ggml.token_type", kinds);
    tokens.resize(static_cast<std::size_t>(q.vocabulary.merges));
    w.kv_arr_str("tokenizer.ggml.merges", tokens);
    w.kv_arr_i32("tokenizer.ggml.stops", {1, 2, 3});
    for (int i = 0; i < q.after; ++i) { w.kv_str("quantize.after." + std::to_string(i), q.name); }
    const std::vector<std::uint8_t> data(64 * (q.type == 1 ? 2 : 4), 7);
    w.tensor("token_embd.weight", {8, 8}, q.type, data);
    w.tensor("blk.0.attn_norm.weight", {64}, q.type, data);
    const auto bytes = w.finish();
    File out{std::string(bytes.begin(), bytes.end()), 0};
    GgufHeaderScan scan;
    check(scan.reach(out.bytes), "a whole file holds its header");
    out.header = scan.end();
    return out;
}

GgufFile parsed(const std::string& bytes, std::uint64_t file_bytes,
                GgufArrays arrays = GgufArrays::All) {
    return parse_gguf_head(reinterpret_cast<const std::byte*>(bytes.data()), bytes.size(),
                           file_bytes, "test.gguf", arrays);
}

bool same_header(const GgufFile& a, const GgufFile& b) {
    const auto same_tensor = [](const GgufTensor& x, const GgufTensor& y) {
        return x.name == y.name && x.ne == y.ne && x.type == y.type && x.offset == y.offset;
    };
    return a.metadata == b.metadata && a.types == b.types &&
           std::equal(a.tensors.begin(), a.tensors.end(), b.tensors.begin(), b.tensors.end(),
                      same_tensor);
}

// The walk stops at the same place whatever pieces the bytes come in, and never before it.
void test_every_cut() {
    const File file = file_of({});
    check(file.bytes.size() - file.header == 256, "the header ends where the data starts");
    std::vector<std::size_t> cuts;
    for (std::size_t at = 0; at < 1200; ++at) { cuts.push_back(at); }
    for (std::size_t at = 1200; at + 1200 < file.header; at += 9973) { cuts.push_back(at); }
    for (std::size_t at = file.header - 1200; at < file.header; ++at) { cuts.push_back(at); }
    bool early = false, wrong = false, arrays = false;
    for (const std::size_t cut : cuts) {
        GgufHeaderScan scan;
        // (The padding before the data holds nothing to read.)
        early |= scan.reach(std::string_view(file.bytes).substr(0, cut)) && cut + 32 <= file.header;
        // On from the first byte it has yet to see: those before it are gone.
        const std::size_t next = scan.next();
        wrong |= next > cut;
        wrong |= !scan.reach(std::string_view(file.bytes).substr(next), next) ||
                 scan.end() != file.header || scan.data_end() != file.bytes.size();
        arrays |= !scan.first_large() || scan.first_large()->key != "tokenizer.ggml.tokens" ||
                  scan.large_end() <= scan.first_large()->begin;
    }
    check(!early, "no header before its end");
    check(!wrong, "a walk resumed at any cut ends where one over the whole file does");
    check(!arrays, "the large arrays are found at any cut");

    GgufHeaderScan pieces;
    std::size_t have = 0;
    while (!pieces.whole() && have < file.bytes.size()) {
        have = std::min(have + 4099, file.bytes.size());
        (void)pieces.reach(std::string_view(file.bytes).substr(0, have));
    }
    check(pieces.end() == file.header, "a walk in small pieces");

    bool refused = false;
    try {
        GgufHeaderScan scan;
        (void)scan.reach(std::string(4096, 'x'));
    } catch (const std::runtime_error&) { refused = true; }
    check(refused, "bytes of another format are refused");
}

// What header_by_ends reads of `file` beside `other`, from its first `start` bytes; the header it
// then has, "" where it gives up.
struct ByEnds {
    std::string header;
    std::uint64_t read = 0;
};

ByEnds by_ends(const File& other, const File& file, std::size_t start,
               std::uint64_t file_bytes = 0) {
    ByEnds out;
    const std::string whole = other.bytes.substr(0, other.header);
    const auto ends         = header_by_ends(whole, std::string_view(file.bytes).substr(0, start),
                                     file_bytes != 0 ? file_bytes : file.bytes.size(),
                                             [&](std::uint64_t begin, std::uint64_t bytes) {
                                         out.read += bytes;
                                         return begin < file.bytes.size()
                                                            ? file.bytes.substr(begin, bytes)
                                                            : std::string();
                                     });
    if (!ends) { return out; }
    GgufHeaderScan scan;
    (void)scan.reach(whole);
    out.header =
        ends->front +
        whole.substr(scan.first_large()->begin, scan.large_end() - scan.first_large()->begin) +
        ends->back;
    return out;
}

void test_by_ends() {
    const File other = file_of({});
    // Another quantization: more of its own keys on either side of the arrays, other tensors.
    const File file = file_of({.name = "UD-Q6_K_XL", .before = 3, .after = 9, .type = 0});
    for (const std::size_t start : {std::size_t{600}, std::size_t{9000}, std::size_t{60000}}) {
        const ByEnds read = by_ends(other, file, start);
        check(read.header == file.bytes.substr(0, file.header),
              "a header by its ends is the header, from " + std::to_string(start) + " bytes");
        check(read.read < file.header / 4, "and most of it is not read");
    }
    // Where the arrays are others', the two do not line up.
    const std::vector<std::pair<std::string, Quant>> others = {
        {"a token fewer", {.vocabulary = {.tokens = 59999}}},
        {"a merge fewer", {.vocabulary = {.merges = 29999}}},
        {"a longer token", {.vocabulary = {.longer = 100}}},
    };
    for (const auto& [what, quant] : others) {
        check(by_ends(other, file_of(quant), 9000).header.empty(), what + ": read whole instead");
    }
    check(by_ends(other, file, 9000, file.bytes.size() - 1).header.empty() &&
              by_ends(other, file, 9000, file.bytes.size() + (1u << 20)).header.empty(),
          "tensors that do not fill the file: read whole instead");
}

std::string slurp(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void spill(const fs::path& path, const std::string& bytes) {
    std::ofstream(path, std::ios::binary | std::ios::trunc) << bytes;
}

void test_store(const fs::path& dir) {
    const File first  = file_of({});
    const File second = file_of({.name = "UD-Q6_K_XL", .before = 3, .after = 9, .type = 0});
    const auto kept   = GgufHeaders::of(dir / "a");
    check(kept.get() == GgufHeaders::of(dir / "a").get(), "one object a directory");
    check(!kept->reference().whole && !kept->find("m-Q4.gguf", 0, 0, 100), "nothing kept yet");
    kept->keep("m-Q4.gguf", first.bytes.size(), first.bytes.substr(0, first.header));
    const auto reference = kept->reference();
    check(reference.whole && *reference.whole == first.bytes.substr(0, first.header),
          "the first header read whole is the others' reference");
    auto ends = header_by_ends(*reference.whole, std::string_view(second.bytes).substr(0, 9000),
                               second.bytes.size(), [&](std::uint64_t begin, std::uint64_t bytes) {
                                   return second.bytes.substr(begin, bytes);
                               });
    check(ends.has_value(), "the second header by its ends");
    if (!ends) { return; }
    kept->keep("sub/m-Q6.gguf", second.bytes.size(), std::move(*ends));

    const auto holds = [](GgufHeaders& headers, const std::string& path, const File& file) {
        const std::string whole = file.bytes.substr(0, file.header);
        bool ok = headers.find(path, file.bytes.size(), 0, file.bytes.size()) == whole;
        for (std::size_t begin = 0; begin < whole.size(); begin += 7919) {
            for (const std::size_t bytes :
                 {std::size_t{1}, std::size_t{5000}, std::size_t{400000}}) {
                ok &= headers.find(path, file.bytes.size(), begin, bytes) ==
                      whole.substr(begin, bytes);
            }
        }
        return ok;
    };
    check(holds(*kept, "m-Q4.gguf", first) && holds(*kept, "sub/m-Q6.gguf", second),
          "any window of a kept header");
    check(!kept->find("m-Q4.gguf", first.bytes.size() + 1, 0, 100), "a file of another size: none");

    // A second reader of the reference's own file, by its ends beside itself or whole: it stays.
    auto own = header_by_ends(
        *reference.whole, std::string_view(first.bytes).substr(0, 9000), first.bytes.size(),
        [&](std::uint64_t begin, std::uint64_t bytes) { return first.bytes.substr(begin, bytes); });
    check(own.has_value(), "the reference's own file by its ends");
    if (own) { kept->keep("m-Q4.gguf", first.bytes.size(), std::move(*own)); }
    check(kept->reference().whole == reference.whole, "the reference stays whole");
    kept->keep("m-Q4.gguf", first.bytes.size(), first.bytes.substr(0, first.header));
    check(kept->reference().whole == reference.whole && holds(*kept, "m-Q4.gguf", first) &&
              holds(*kept, "sub/m-Q6.gguf", second),
          "and the others with it");

    // Another process reads them from the disk.
    const auto copied = [&](const char* name) {
        fs::copy(dir / "a", dir / name, fs::copy_options::recursive);
        std::map<std::string, fs::path> out;
        for (const auto& entry : fs::recursive_directory_iterator(dir / name)) {
            const std::string file = entry.path().filename().string();
            if (file.ends_with(".header")) { out[file.substr(0, file.size() - 7)] = entry.path(); }
        }
        return out;
    };
    auto files = copied("b");
    check(files.size() == 2, "a file a header");
    check(fs::file_size(files["sub#m-Q6.gguf"]) < second.header / 4,
          "the second takes the room of its ends");
    const auto again = GgufHeaders::of(dir / "b");
    check(holds(*again, "m-Q4.gguf", first) && holds(*again, "sub/m-Q6.gguf", second),
          "read back from the disk");

    // A damaged file is none: read again; the others stand.
    files                    = copied("cut");
    const std::string stored = slurp(files["sub#m-Q6.gguf"]);
    spill(files["sub#m-Q6.gguf"], stored.substr(0, stored.size() - 1));
    const auto cut = GgufHeaders::of(dir / "cut");
    check(!cut->find("sub/m-Q6.gguf", 0, 0, 100) && holds(*cut, "m-Q4.gguf", first),
          "a file cut short is not read");
    files = copied("text");
    spill(files["sub#m-Q6.gguf"], "not a header\n");
    const auto text = GgufHeaders::of(dir / "text");
    check(!text->find("sub/m-Q6.gguf", 0, 0, 100) && holds(*text, "m-Q4.gguf", first),
          "nor one of another format");
    files = copied("lone");
    fs::remove(files["m-Q4.gguf"]);
    const auto lone = GgufHeaders::of(dir / "lone");
    check(!lone->find("sub/m-Q6.gguf", 0, 0, 100) && !lone->reference().whole,
          "ends without their reference are not read");
    // Nor beside another header that took the reference's place.
    const File third = file_of({.name = "Q8", .vocabulary = {.longer = 100}});
    lone->keep("m-Q8.gguf", third.bytes.size(), third.bytes.substr(0, third.header));
    fs::copy(dir / "lone", dir / "other", fs::copy_options::recursive);
    const auto beside = GgufHeaders::of(dir / "other");
    check(holds(*beside, "m-Q8.gguf", third) && !beside->find("sub/m-Q6.gguf", 0, 0, 100),
          "ends beside another reference are not read");
}

// The long arrays left out: everything else as a whole parse has it.
void test_short_arrays() {
    const File file    = file_of({});
    const auto header  = file.bytes.substr(0, file.header);
    GgufFile all       = parsed(header, file.bytes.size());
    const GgufFile few = parsed(header, file.bytes.size(), GgufArrays::Short);
    std::map<std::string, std::uint64_t> left;
    for (const auto& [key, array] : few.left_out) { left[key] = array.count; }
    check(left == std::map<std::string, std::uint64_t>{{"tokenizer.ggml.merges", 30000},
                                                       {"tokenizer.ggml.token_type", 60000},
                                                       {"tokenizer.ggml.tokens", 60000}},
          "the arrays left out and their lengths");
    check(all.left_out.empty(), "a whole parse leaves none out");
    check(!same_header(all, few), "they are not in the metadata");
    for (const auto& [key, array] : few.left_out) { all.metadata.erase(key); }
    check(same_header(all, few), "the rest is the same");

    GgufWriter twice;
    const std::vector<std::int32_t> many(5000, 1);
    twice.kv_arr_i32("a", many);
    twice.kv_arr_i32("a", many);
    const auto bytes = twice.finish();
    bool refused     = false;
    try {
        (void)parsed(std::string(bytes.begin(), bytes.end()), bytes.size(), GgufArrays::Short);
    } catch (const std::exception&) { refused = true; }
    check(refused, "an array named twice is refused, left out or not");
}

void test_local_file(const fs::path& dir) {
    const File file     = file_of({});
    const fs::path path = dir / "m-Q4.gguf";
    spill(path, file.bytes);
    check(read_header_bytes(path, 1u << 30) == file.bytes.substr(0, file.header),
          "a file here is read to its header's end");
    check(read_header_bytes(path, 1000) == file.bytes.substr(0, 1000), "or as far as asked");
    check(same_header(read_gguf_header(path), parsed(file.bytes, file.bytes.size())),
          "its header parsed");
    spill(path, std::string(100000, 'x'));
    bool refused = false;
    try {
        (void)read_gguf_header(path);
    } catch (const std::exception&) { refused = true; }
    check(refused, "a file of another format is refused");
}

// The tokenizer files rebuilt from a header whose long arrays are read in place are those rebuilt
// from it parsed whole, and their roles are told without writing them.
void test_frontend_roles() {
    struct Case {
        std::string name, kind, pre = "qwen2";
        bool stop = true, chat = true, add_bos = false, bos = false;
    };

    for (const Case& c : std::vector<Case>{
             {"gpt2", "gpt2"},
             {"no token that ends a text", "gpt2", "qwen2", false},
             {"no template", "gpt2", "qwen2", true, false},
             {"a BOS token to add and none named", "gpt2", "qwen2", true, true, true},
             {"a BOS token to add", "gpt2", "qwen2", true, true, true, true},
             {"another pre-tokenizer", "gpt2", "nobody's"},
             {"Gemma 4", "gemma4"},
             {"a kind that is not rebuilt", "bert"},
             {"SentencePiece", "llama", ""},
             {"SentencePiece without scores", "llama", "none"},
         }) {
        GgufWriter w;
        w.kv_str("general.architecture", "qwen35");
        w.kv_str("tokenizer.ggml.model", c.kind);
        w.kv_str("tokenizer.ggml.pre", c.pre);
        std::vector<std::string> tokens, merges;
        std::vector<std::int32_t> kinds;
        std::vector<float> scores;
        for (int i = 0; i < 6000; ++i) {
            tokens.push_back("tok" + std::to_string(i));
            merges.push_back("to k" + std::to_string(i));
            kinds.push_back(i < 5990 ? 1 : 3);
            scores.push_back(static_cast<float>(-i));
        }
        if (c.kind == "llama" && c.pre.empty()) { w.kv_arr_f32("tokenizer.ggml.scores", scores); }
        w.kv_arr_str("tokenizer.ggml.tokens", tokens);
        w.kv_arr_i32("tokenizer.ggml.token_type", kinds);
        w.kv_arr_str("tokenizer.ggml.merges", merges);
        if (c.stop) { w.kv_u32("tokenizer.ggml.eos_token_id", 5995); }
        if (c.bos) { w.kv_u32("tokenizer.ggml.bos_token_id", 5994); }
        if (c.add_bos) { w.kv_bool("tokenizer.ggml.add_bos_token", true); }
        if (c.chat) { w.kv_str("tokenizer.chat_template", "{{ messages }}"); }
        w.tensor("token_embd.weight", {8, 8}, 0, std::vector<std::uint8_t>(256, 7));
        const auto written = w.finish();
        const std::string bytes(written.begin(), written.end());
        const GgufFile whole = parsed(bytes, bytes.size());
        const GgufFile place = parsed(bytes, bytes.size(), GgufArrays::InPlace);
        for (const char* key : {"tokenizer.ggml.tokens", "tokenizer.ggml.merges"}) {
            check(!place.has(key) && place.holds_array(key) && place.array_length(key) == 6000 &&
                      place.array<std::string>(key) == whole.array<std::string>(key),
                  c.name + ": " + key + " is read in place");
        }
        check(place.array<int>("tokenizer.ggml.token_type") == kinds &&
                  whole.array<int>("tokenizer.ggml.token_type") == kinds,
              c.name + ": the types too");
        check(!place.holds_array("tokenizer.ggml.nothing") &&
                  place.array<int>("tokenizer.ggml.nothing").empty() &&
                  !place.array_length("tokenizer.ggml.model"),
              c.name + ": there is no other array");
        const RebuiltResources files = gguf_frontend_resources(whole);
        const RebuiltResources again = gguf_frontend_resources(place);
        check(again.files == files.files && again.notes == files.notes,
              c.name + ": the same files either way");
        std::set<std::string> roles;
        for (const auto& [role, text] : files.files) { roles.insert(role); }
        check(gguf_frontend_roles(place) == roles, c.name + ": the roles are the files'");
    }
}

} // namespace

int main() {
    const TempDir dir("ninferno_test_gguf_headers");
    test_every_cut();
    test_by_ends();
    test_store(dir.path());
    test_short_arrays();
    test_local_file(dir.path());
    test_frontend_roles();
    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::puts("ok");
    return 0;
}
