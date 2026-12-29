// The copies of a request's own context (program/planning/copy_finder.h) and what the frontend says
// of its listings (frontend/copy_hints.h), on the host.

#include "models/qwen3_5/program/planning/copy_finder.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

namespace q35 = ninferno::models::qwen3_5;
using ninferno::TokenId;
using q35::CopyHints;
using q35::detail::CopyFinder;
using q35::detail::CopyProposal;
using V = std::vector<TokenId>;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAILED: " << what << '\n';
        ++failures;
    }
}

// A source of `count` tokens without a repeat of three: names drawn from 200, all above 100.
V source_text(std::size_t count, std::uint32_t seed) {
    V out;
    std::uint32_t x = seed;
    for (std::size_t i = 0; i < count; ++i) {
        x = x * 1664525U + 1013904223U;
        out.push_back(static_cast<TokenId>(100 + (x >> 16U) % 200U));
    }
    return out;
}

struct Run {
    std::size_t rounds   = 0;
    std::size_t proposed = 0;
    std::size_t taken    = 0;
};

// An answer written in rounds that verify up to `limit` copied tokens and bring one more.
Run run(const V& prompt, const V& answer, const CopyHints& hints, std::size_t limit = 15) {
    CopyFinder finder;
    V text = prompt;
    std::array<TokenId, 63> out{};
    Run r;
    for (std::size_t at = 0; at < answer.size(); ++r.rounds) {
        const CopyProposal copy =
            finder.propose(text, hints, 3, std::min(limit, answer.size() - at), out.data());
        std::size_t held = 0;
        while (held < copy.tokens && at + held < answer.size() && out[held] == answer[at + held]) {
            ++held;
        }
        r.proposed += copy.tokens;
        r.taken += held;
        const std::size_t end = std::min(at + held + 1, answer.size());
        text.insert(text.end(), answer.begin() + static_cast<std::ptrdiff_t>(at),
                    answer.begin() + static_cast<std::ptrdiff_t>(end));
        at = end;
    }
    return r;
}

V joined(std::initializer_list<V> parts) {
    V out;
    for (const V& part : parts) { out.insert(out.end(), part.begin(), part.end()); }
    return out;
}

CopyHints digit_hints() {
    CopyHints hints;
    hints.digits.emplace();
    for (int d = 0; d < 10; ++d) { (*hints.digits)[static_cast<std::size_t>(d)] = 10 + d; }
    return hints;
}

V number(int value) {
    V out;
    for (const char c : std::to_string(value)) { out.push_back(10 + (c - '0')); }
    return out;
}

// The search by blocks finds what a search place by place does.
void test_search() {
    std::uint32_t x   = 17;
    const auto random = [&](std::uint32_t below) {
        x = x * 1664525U + 1013904223U;
        return static_cast<TokenId>((x >> 16U) % below);
    };
    int wrong = 0, found = 0;
    for (int round = 0; round < 3000; ++round) {
        V text(static_cast<std::size_t>(1 + random(150)));
        const std::uint32_t names = 2 + static_cast<std::uint32_t>(random(6));
        for (TokenId& token : text) { token = random(40) == 0 ? -1 : random(names); }
        const auto min_match   = static_cast<std::size_t>(1 + random(5));
        const std::size_t last = text.size() - 1;
        q35::detail::CopyPlace want;
        for (std::size_t next = last; next >= min_match; --next) {
            const std::size_t n = q35::detail::copy_match(text, next, text);
            if (n >= min_match && n > want.match && text[next] >= 0) {
                want = {.next = next, .match = n};
            }
        }
        const auto got = q35::detail::copy_place(text, last, text, min_match);
        found += want.match != 0 ? 1 : 0;
        wrong += got.match != want.match || (want.match != 0 && got.next != want.next) ? 1 : 0;
    }
    check(wrong == 0 && found > 1000, "the search by blocks (" + std::to_string(wrong) + " of " +
                                          std::to_string(found) + " wrong)");
}

void test_places() {
    const V file = source_text(600, 7);
    const CopyHints none;
    std::array<TokenId, 63> out{};
    // The first call is copy_proposal's.
    {
        const V text = joined({file, {1, 2}, V(file.begin() + 40, file.begin() + 45)});
        std::array<TokenId, 63> plain{};
        const auto a = CopyFinder{}.propose(text, none, 3, 20, out.data());
        const auto b = q35::detail::copy_proposal(text, 3, 20, plain.data());
        check(a.tokens == 20 && a.tokens == b.tokens && a.match == 5 && a.match == b.match &&
                  out == plain,
              "a first copy is the last place of the longest match");
        check(CopyFinder{}.propose(text, none, 3, 0, out.data()).tokens == 0 &&
                  CopyFinder{}.propose(V{1, 2, 3}, none, 3, 9, out.data()).tokens == 0 &&
                  CopyFinder{}.propose(V{}, none, 3, 9, out.data()).tokens == 0,
              "no copy without a limit, a match or a text");
    }
    // After a changed token two equal ones are enough, though the same two stand elsewhere later.
    {
        V text =
            joined({file, {file[101], file[102], 5, 6}, V(file.begin() + 60, file.begin() + 100)});
        CopyFinder finder;
        check(finder.propose(text, none, 3, 15, out.data()).match == 32 && out[0] == file[100],
              "the copy runs");
        text.insert(text.end(), {9});
        check(finder.propose(text, none, 3, 15, out.data()).tokens == 0, "a break ends it");
        text.insert(text.end(), {file[101], file[102]});
        const auto on = finder.propose(text, none, 3, 15, out.data());
        check(on.tokens == 15 && on.match == 6 && out[0] == file[103],
              "two equal tokens behind the edit take it up");
        // Another text starts anew.
        const V other = joined({file, {1}, V(file.begin(), file.begin() + 4)});
        check(finder.propose(V(other.begin(), other.end()), none, 3, 5, out.data()).tokens == 5 &&
                  out[0] == file[4],
              "a shorter text is another one");
    }
    // Lines left out and lines put in.
    const V added = source_text(30, 99);
    const Run less =
        run(file, joined({V(file.begin(), file.begin() + 300), V(file.begin() + 330, file.end())}),
            none);
    const Run more =
        run(file,
            joined({V(file.begin(), file.begin() + 300), added, V(file.begin() + 300, file.end())}),
            none);
    check(less.rounds <= 45 && more.rounds <= 75, "a copy goes on behind lines left out or put in");
}

void test_edits() {
    // A name of two tokens every 20 tokens becomes one of three.
    V file = source_text(800, 3), answer;
    const V was{31, 32}, now{33, 34, 35};
    for (std::size_t i = 0; i < 800; i += 20) {
        std::copy(was.begin(), was.end(), file.begin() + static_cast<std::ptrdiff_t>(i) + 9);
    }
    const auto rewrite = [&](const V& to) {
        V out;
        for (std::size_t i = 0; i < file.size(); ++i) {
            if (file[i] == was[0]) {
                out.insert(out.end(), to.begin(), to.end());
                ++i;
            } else {
                out.push_back(file[i]);
            }
        }
        return out;
    };
    const Run renamed = run(file, rewrite(now), {});
    check(renamed.rounds <= 62, "a name changed once is changed at the next places too (" +
                                    std::to_string(renamed.rounds) + " rounds)");
    const Run dropped = run(file, rewrite({}), {});
    check(dropped.rounds <= 60, "tokens left out once are left out at the next places too (" +
                                    std::to_string(dropped.rounds) + " rounds)");
    // An edit made once and never again costs its rounds and is dropped.
    V once                = file;
    once[409]             = 40;
    const Run kept_as_was = run(file, once, {});
    check(kept_as_was.rounds <= 58,
          "an edit that misses is dropped (" + std::to_string(kept_as_was.rounds) + " rounds)");
}

void test_numbers() {
    // Lines "2 number 3 text": the numbers move by two.
    const V body       = source_text(1200, 5);
    const auto listing = [&](int first) {
        V out;
        for (int line = 0; line < 120; ++line) {
            const auto at = body.begin() + line * 10;
            out           = joined({out, {2}, number(first + line), {3}, V(at, at + 10)});
        }
        return out;
    };
    const V prompt = joined({listing(100), {4}}), answer = listing(102);
    const std::size_t moved = run(prompt, answer, digit_hints()).rounds;
    const std::size_t plain = run(prompt, answer, {}).rounds;
    check(moved <= answer.size() / 16 + 12 && plain > 2 * moved,
          "line numbers that all move by two are written (" + std::to_string(moved) + " and " +
              std::to_string(plain) + " rounds)");
    // The numbers move and the token before them goes.
    V bare_numbers;
    for (int line = 0; line < 120; ++line) {
        const auto at = body.begin() + line * 10;
        bare_numbers  = joined({bare_numbers, number(102 + line), {3}, V(at, at + 10)});
    }
    const std::size_t alone = run(prompt, bare_numbers, digit_hints()).rounds;
    check(alone <= bare_numbers.size() / 16 + 12,
          "line numbers are written without their spaces (" + std::to_string(alone) + " rounds)");
    // The same file without its numbers.
    CopyHints hints = digit_hints();
    hints.listings  = body;
    hints.listings.push_back(-1);
    const Run bare = run(prompt, body, hints, 63);
    check(bare.rounds <= 24 && bare.proposed <= body.size() + 63,
          "a listing is copied without its numbers (" + std::to_string(bare.rounds) + " rounds)");
}

void test_listings() {
    using L       = std::vector<std::string>;
    const auto of = [](std::string_view text) { return q35::frontend::numberless_listings(text); };
    check(of("Read:\n     9\tint a;\n    10\t\n    11\t\tb();\nEnd 12\t") ==
              L{"int a;\n\n\tb();\n"},
          "a listing with tabs");
    check(of("1\u2192x\n2\u2192  y\n3\u2192z</result>") == L{"x\n  y\nz</result>\n"},
          "a listing with arrows");
    check(of("00001| x\n00002|   y\n00003|\n") == L{"x\n  y\n\n"} &&
              of("7:a\n8: b\n9:c\n") == L{"a\n b\nc\n"},
          "a space behind a bar or a colon belongs to the number where every line has it");
    check(of("1\ta\n2\tb\n").empty() && of("1\ta\n3\tb\n5\tc\n").empty() &&
              of("1. a\n2. b\n3. c\n").empty() && of("").empty() &&
              of("1\ta\n2:b\n3\tc\n4\td\n").empty(),
          "two lines, numbers that jump and lists are none");
    check(of("4\ta\n5\tb\n6\tc\n1\td\n2\te\n3\tf\n") == L{"a\nb\nc\n", "d\ne\nf\n"},
          "a listing ends where another begins");
}

// What a round pays at 200,000 tokens of context. The bound is loose: a loaded machine runs it too.
void test_price() {
    const V file = source_text(200000, 11);
    V text       = joined({file, {1}, V(file.begin() + 50000, file.begin() + 50003)});
    text.reserve(text.size() + 4000);
    CopyFinder finder;
    std::array<TokenId, 63> out{};
    const auto time = [&](int rounds, bool copies) {
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < rounds; ++i) {
            const auto copy = finder.propose(text, {}, 3, 15, out.data());
            if (copies) {
                text.insert(text.end(), out.begin(),
                            out.begin() + static_cast<std::ptrdiff_t>(copy.tokens));
            } else {
                text.push_back(static_cast<TokenId>(1000 + i));
            }
        }
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
                   .count() /
               rounds;
    };
    const double copying = time(200, true), searching = time(200, false);
    std::cout << "a round at 200,000 tokens: " << copying << " us in a copy, " << searching
              << " us looking for one\n";
    check(searching < 5000.0, "a round's search is short");
}

} // namespace

int main() {
    test_search();
    test_places();
    test_edits();
    test_numbers();
    test_listings();
    test_price();
    if (failures == 0) { std::cout << "copy finder: all checks passed\n"; }
    return failures == 0 ? 0 : 1;
}
