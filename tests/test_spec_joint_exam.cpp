// The speculation price against the stands (#1471, DECISIONS 118 and 117): the lab registry's
// pairs priced for each stand's card as a plan prices them (spec::pair_choice on the card's key,
// the joint verify by spec::price_load on its rates), beside what the stand measured
// (tests/fixtures/spec_load/joint_exam.json, written by tools/fits/round_cost/joint_exam.py from
// the stands' lx sweeps and server logs; no number here is typed by hand):
//   - a round's price at one request R_1 within 5 % of the stand's (E x plain decode's tok/s a
//     request over the configuration's);
//   - the joint verify's R_1 / R_C within 8 % of the stand's at every count the sweep ran (C x
//     (k + 1) rows: past kPricedVerifyRows too, DECISIONS 119);
//   - at each count the depth the price ranks first (plain decode among them) runs within 3 % of
//     the fastest the stand measured among the depths the card's profile prices;
//   - at each count from two streams what the priced load table runs (the depth of its bound
//     there for a choice as deep as the sweep's deepest priced configuration, at most that depth;
//     plain past its last bound) within 3 % of the fastest the stand measured there, plain decode
//     and every forced depth among them; not judged where the sweep forced no such depth;
//   - a model priced from its siblings (no pair of its own weights): its one-request gain within
//     15 % of the stand's (its rounds are priced on a sibling's facts, so R_1 is not examined).
// A sweep's configuration is the profile's of its label, or of the label with the proposal head
// toggled where the profile prices only that (a DFlash pair measured with or without it: the
// depth the engine runs).
// A cell the law does not yet meet is listed in kKnown with its cause (strict: a listed cell that
// passes fails the test, so the list shrinks as the law does). No GPU.
#include "core/hub_revision.h"
#include "core/machine_facts.h"
#include "core/ascii.h"
#include "core/format_facts.h"
#include "ops/generic/kernel_facts.h"
#include "ops/generic/route_analyzer.h"
#include "spec/analyzer_price.h"
#include "spec/pairs.h"
#include "spec/registry.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace sp = ninferno::spec;

namespace {

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

// The cells the law does not meet yet, each with its cause (#1471's audits; key: the row's name,
// then the configuration or count and the check). A key with '*' names a family of cells of one
// cause (each '*' any run of characters): its cells that fail report the cause, and it fails once
// none of them does (the list is then stale). A key without one is one cell: it fails once that
// cell is met.
struct Known {
    const char* key;
    const char* cause;
};

// The cells #1471 step 2 leaves open (DECISIONS 119).
constexpr const char* kStep2 =
    "R_1 / R_C past 8 rows priced as whole 8-token tiles x the small-T eta (#1471 step 2: the one "
    "law waits for the analyzer's trunk prices, #1474)";

// The 9-row step the analyzer's linears price against the served round's (#1526's per-depth
// oracles, the same draft passes): GB203 2.11 against 1.20 ms, TU102 3.01 against 5.09.
constexpr const char* kStepGb203 =
    "the 9-row step on the RTX 5070 Ti priced 2.11 ms where the served round steps 1.20 (the "
    "analyzer's T 9 prices of the trunk's calls, #1537): the table runs mtp:1 at 3-4 streams where "
    "mtp:3 is 8-10 % faster";
constexpr const char* kStepTu102 =
    "the 9-row step on the RTX 2080 Ti priced 3.01 ms where the served round steps 5.09 (#1474, "
    "#1537): the table runs mtp:3 at 3-4 streams where mtp:1 is 5-8 % faster, as master's does";

constexpr const char* kStep17 =
    "the 17-row step's price picks the depth at 5-6 streams (C5: depth 2 at 15 rows against 3 at "
    "20 on the RTX 4070 Ti, 5.3 % slower; on the RTX 5070 Ti 2.4 %; C6: depth 4 at 30 rows on the "
    "RTX 4090, 1.6-2.8 %): the analyzer's prices past 16 rows (#1474, #1537)";

constexpr const char* kQ8Curve =
    "the analyzer's curve prices the model's verify past 8 rows since its Q8_0 matrices have a "
    "price (format_of_facts), and the depth it picks is 3 to 6 % slower than the sweep's fastest: "
    "#1537's per-chip step at 9-32 verify rows";

constexpr const char* kExactRounds =
    "the tile's law of 16-bit activations is up to 15 % off at 48 columns (a round's matrices of "
    "Gemma 4 12B at 24 tokens: RTX 5070 Ti +15 %, RTX 5090 +7, RTX 4090 -8), and the two depths "
    "lie 4 % apart";

// The ring tile's price against the tuner past 32 columns (#1668: a round's matrices of Gemma 4
// 12B, the tuner's medians over the price), by the term that moves the cell.
constexpr const char* kTile256 =
    "#1668, item 3: on Ada the 16-bit tile of 256 threads takes more over its price than the tile "
    "of 56 to 64 columns does (RTX 4090: 11 % more at 20 tokens, 5 % at 30; RTX 4070 Ti SUPER: "
    "7 % at 24, 2 % at 36), so the price puts mtp:3 first where mtp:5 leads by 3.3 % (RTX 4090, "
    "five streams) and by 4.2 % (RTX 4070 Ti SUPER, six)";
constexpr const char* kAda48Columns =
    "#1668, item 1: an Ada int8 tile of 48 columns takes 2 to 3 us a call more than its price "
    "(41 to 48 tokens: 1.1 ms a round, priced 0.5), so the table keeps mtp:5 at seven and eight "
    "streams of Qwen3.8 27B on the RTX 4090 where its rounds' own runs mtp:3: 6.1 and 6.4 %";
constexpr const char* kBlackwellColumns =
    "#1668, item 2: a Blackwell int8 tile's price grows with the columns faster than its calls "
    "(RTX 5070 Ti: a round's linears take 9 % less than their price at 36 to 40 tokens, 13 % "
    "less at 42 to 48), so the price keeps mtp:3 at six and seven streams where mtp:5 and mtp:4 "
    "lead by 3.2 and 3.0 %";
constexpr const char* kLeastGain3060 =
    "the least gains of depths 3 and 4 lie 2.3 % apart by the price (a round of 28 tokens is "
    "priced 16.6 % over its time, one of 35 tokens 14.0 %) and the table takes the least gain's "
    "depth: mtp:4 at seven and eight streams of the RTX 3060 where its rounds' own runs mtp:3, "
    "8.5 and 7.9 % (#1668)";

constexpr Known kKnown[] = {
    // Families: a host's sweeps of one model share the cell's name, and only the per-depth
    // oracle's rows force the depth these cells miss.
    {"l5070 unsloth/Qwen3.5-9B-MTP-GGUF Q4_K_M C3 *", kStepGb203},
    {"l5070 unsloth/Qwen3.5-9B-MTP-GGUF Q4_K_M C4 *", kStepGb203},
    {"l2080 unsloth/Qwen3.5-9B-MTP-GGUF Q4_K_M C3 *", kStepTu102},
    {"l2080 unsloth/Qwen3.5-9B-MTP-GGUF Q4_K_M C4 *", kStepTu102},
    // The fresh C 5-8 oracles (k1526b): past 16 rows the 17-row step's price decides the depth
    // at 5-6 streams within a few per cent (#1474, #1537).
    {"l4070 unsloth/Qwen3.5-9B-MTP-GGUF Q4_K_M C5 *", kStep17},
    // The older sweep's C6 cell (an older engine's row); the fresh oracle meets it.
    {"l2080 unsloth/Qwen3.5-9B-MTP-GGUF Q4_K_M C6 *", kStep2},
    {"l4090 unsloth/Qwen3.5-9B-MTP-GGUF Q4_K_M C6 *", kStep17},
    {"l5070 unsloth/Qwen3.5-9B-MTP-GGUF Q4_K_M C2 *",
     "the price's table runs depth 4 at two streams on the RTX 5070 Ti where the k1526 oracle "
     "has mtp:3 faster; the law's own server serves C2 at master's rate (A/B q5070x: 492.1 "
     "against 491.9 tok/s), so its run table cuts the priced depth there and the exam's model "
     "of that cut is the open part (#1526)"},
    {"l5070 Q4_K_M mtp pr1471 mtp:5+head R_1",
     "the facts +6 % over the stand at 6 rows on the RTX 5070 Ti (gb20x's one small-T eta; the "
     "audit's item 1 exception): step 2's route times"},
    {"l5090 Q4_K_M fast start rounds C4 table",
     "the least gains of depths 3 and 5 are 0.35 % apart by the price, and the table takes the "
     "least gain's depth: a tie of a hundredth meets this cell and opens five others (RTX 4070 Ti "
     "SUPER dflash C2, the RTX 3090's 35B-A3B C6-C8)"},
    {"l3060 Q4_K_M mtp pr1471 mtp:3+head C2 R1/RC",
     "the stand's plain step at C2 (1.12 one-request steps) above its C3's (1.11): R_1 / R_C 1.03 "
     "measured, a noisy cell"},
    {"l2080 Q4_K_M mtp pr1471 C1 pick",
     "the tokens a round of the lab's section mix rise slower with depth than the chat's (the "
     "audit's item 4): mtp:3 priced first, mtp:4 4 % faster"},
    // #1471 step 2 (DECISIONS 119): past kPricedVerifyRows the joint verify is priced as whole
    // 8-token tiles x the small-T eta and the plain step by the rows share. The one law (every
    // pass from the trunk's route time S(T)) meets the stands only with S measured (#1474's
    // audit: 2 / 0 / 0 of 19 cells out of 8 % on the RTX 2080 Ti / 3060 / 5090); the analyzer's S
    // misprices the trunk (mmq -22 % on TU102, -12 % on GA106; on GB202 S(2..8) / S(1) 1.16-1.26
    // against 1.04-1.10 measured), so these cells wait for #1474.
    {"l2080 Q4_K_M mtp pr1471 * R1/RC past 8 rows", kStep2},
    {"l3090 Q4_K_M dflash f1q9d * R1/RC past 8 rows", kStep2},
    {"l3090 Q4_K_M dflash pr1471d * R1/RC past 8 rows", kStep2},
    {"l3090 Q4_K_M mtp pr1471 * R1/RC past 8 rows", kStep2},
    {"l4070 Q4_K_M mtp pr1471 * R1/RC past 8 rows", kStep2},
    {"l4070s Q4_K_M dflash f1q9 * R1/RC past 8 rows", kStep2},
    {"l4070s Q4_K_M dflash pr1471d * R1/RC past 8 rows", kStep2},
    {"l4070s Q4_K_M mtp pr1471 * R1/RC past 8 rows", kStep2},
    {"l4090 Q4_K_M dflash pr1471d * R1/RC past 8 rows", kStep2},
    {"l5070 Q4_K_M dflash pr1471d * R1/RC past 8 rows", kStep2},
    {"l5070 Q4_K_M mtp f1q9mtp * R1/RC past 8 rows", kStep2},
    {"l5070 Q4_K_M mtp pr1471 * R1/RC past 8 rows", kStep2},
    {"l5090 Q4_K_M dflash pr1471d * R1/RC past 8 rows", kStep2},
    {"l5090 Q4_K_M mtp f1q9mtp * R1/RC past 8 rows", kStep2},
    {"l5090 Q4_K_M mtp pr1471 * R1/RC past 8 rows", kStep2},
    {"l2080 Q4_K_M mtp pr1471 C1 pick", kStep2},
    {"l2080 Q4_K_M mtp pr1471 C6 pick", kStep2},
    {"l3060 Q4_K_M mtp pr1471 C8 pick", kStep2},
    {"l3060 Q4_K_M mtp pr1471 C8 table", kStep2},
    {"l3090 Q4_K_M mtp pr1471 C5 pick", kStep2},
    {"l3090 Q4_K_M mtp pr1471 C5 table", kStep2},
    {"l4070 Q4_K_M mtp pr1471 C4 pick", kStep2},
    {"l4070 Q4_K_M mtp pr1471 C4 table", kStep2},
    {"l4070 Q4_K_M mtp pr1471 C5 pick", kStep2},
    {"l4070 Q4_K_M mtp pr1471 C5 table", kStep2},
    {"l4070s Q4_K_M dflash f1q9 C2 pick", kStep2},
    {"l4070s Q4_K_M dflash f1q9 C4 pick", kStep2},
    {"l4070s Q4_K_M dflash f1q9 C4 table", kStep2},
    {"l4070s Q4_K_M dflash f1q9 C8 pick", kStep2},
    {"l4070s Q4_K_M dflash f1q9 C8 table", kStep2},
    {"l4070s Q4_K_M mtp pr1471 C5 pick", kStep2},
    {"l4070s Q4_K_M mtp pr1471 C5 table", kStep2},
    {"l4090 Q4_K_M dflash pr1471d C6 pick", kStep2},
    {"l4090 Q4_K_M dflash pr1471d C6 table", kStep2},
    {"l4090 Q4_K_M dflash pr1471d C8 pick", kStep2},
    {"l4090 Q4_K_M dflash pr1471d C8 table", kStep2},
    // #1526: past 8 rows at the analyzer's linears, the price ranks mtp:3 first at 6 streams on the
    // RTX 3060 (2.1 % under the sweep's fastest, mtp:4), but the table runs mtp:2 there.
    {"l3060 Q4_K_M mtp pr1471 C6 table",
     "the load table runs mtp:2 at 6 streams where the price ranks mtp:3 first and the sweep's "
     "mtp:4 is 9.3 % faster: the bound serves the sections' least gain (leximin), which the "
     "17-row step on GA106 pulls to depth 2 for one section (#1526)"},
    // 10.12: the night's served oracles (gemma-4 12B, DFlash windows, the one-stream pick).
    {"l2080 unsloth/Qwen3.5-9B-MTP-GGUF Q4_K_M C1 pick*",
     "the resolver's one-stream pick (#1523, E2): the served configuration against the fastest "
     "the sweep forced at C1 (dflash:7+head ahead on Ada and GA106 by 4-6 %, mtp:4 ahead of "
     "mtp:3 / mtp:5 on TU102 and GB202); the price moves no C1 choice"},
    {"l2080 unsloth/Qwen3.5-9B-MTP-GGUF Q4_K_M C2 *",
     "the mode the sweep's server served (an older build's DFlash default) against MTP forced "
     "faster under load: the resolver's mode (#1523, E2), not the price's depth"},
    {"l2080 unsloth/Qwen3.5-9B-MTP-GGUF Q4_K_M C8 *",
     "the mode the sweep's server served (an older build's DFlash default) against MTP forced "
     "faster under load: the resolver's mode (#1523, E2), not the price's depth"},
    {"l2080 unsloth/gemma-4-12b-it-GGUF Q4_K_M C4 *",
     "gemma-4 12B (10.12 oracles): the price's depth at C3-C6 against the assistant's forced "
     "depths; law and master run the same depth here (A/Bs i2080, i3090, i4070, i4070s): "
     "#1537's per-chip step at 9-32 verify rows"},
    {"l3060 unsloth/Qwen3.5-9B-MTP-GGUF Q4_K_M C1 pick*",
     "the resolver's one-stream pick (#1523, E2): the served configuration against the fastest "
     "the sweep forced at C1 (dflash:7+head ahead on Ada and GA106 by 4-6 %, mtp:4 ahead of "
     "mtp:3 / mtp:5 on TU102 and GB202); the price moves no C1 choice"},
    {"l3060 unsloth/gemma-4-12b-it-GGUF Q4_K_M C4 *",
     "gemma-4 12B (10.12 oracles): the price's depth at C3-C6 against the assistant's forced "
     "depths; law and master run the same depth here (A/Bs i2080, i3090, i4070, i4070s): "
     "#1537's per-chip step at 9-32 verify rows"},
    {"l3060 unsloth/gemma-4-12b-it-GGUF Q4_K_M C5 *",
     "gemma-4 12B (10.12 oracles): the price's depth at C3-C6 against the assistant's forced "
     "depths; law and master run the same depth here (A/Bs i2080, i3090, i4070, i4070s): "
     "#1537's per-chip step at 9-32 verify rows"},
    {"l3090 unsloth/Qwen3.5-9B-MTP-GGUF Q4_K_M C2 *",
     "the mode the sweep's server served (an older build's DFlash default) against MTP forced "
     "faster under load: the resolver's mode (#1523, E2), not the price's depth"},
    {"l3090 unsloth/Qwen3.5-9B-MTP-GGUF Q4_K_M C4 *",
     "the mode the sweep's server served (an older build's DFlash default) against MTP forced "
     "faster under load: the resolver's mode (#1523, E2), not the price's depth"},
    {"l3090 unsloth/Qwen3.5-9B-MTP-GGUF Q4_K_M C8 *",
     "the mode the sweep's server served (an older build's DFlash default) against MTP forced "
     "faster under load: the resolver's mode (#1523, E2), not the price's depth"},
    {"l3090 unsloth/gemma-4-12b-it-GGUF Q4_K_M C5 *",
     "gemma-4 12B (10.12 oracles): the price's depth at C3-C6 against the assistant's forced "
     "depths; law and master run the same depth here (A/Bs i2080, i3090, i4070, i4070s): "
     "#1537's per-chip step at 9-32 verify rows"},
    {"l3090 unsloth/gemma-4-12b-it-GGUF Q4_K_M C6 *",
     "gemma-4 12B (10.12 oracles): the price's depth at C3-C6 against the assistant's forced "
     "depths; law and master run the same depth here (A/Bs i2080, i3090, i4070, i4070s): "
     "#1537's per-chip step at 9-32 verify rows"},
    {"l4070 unsloth/Qwen3.5-9B-MTP-GGUF Q4_K_M C1 pick*",
     "AD104's one-stream depth (#1542, a regression against v0.1.0-beta.3): the facts-alone rounds "
     "(#1469) serve mtp:5+head at depth 4 where depth 3 is 2.5 % faster (beta.3 served 3); "
     "dflash:7+head 2.6 % ahead of both (#1523, E2)"},
    {"lgv100 unsloth/Qwen3.5-9B-GGUF Q4_K_M C*",
     "GV100's measured class table (#1527, no rates): dflash:7 at one stream where dflash:3 is "
     "4.4 % faster, dflash:3 at C4 where plain is 11.5 % faster, plain at C5 behind dflash:2 "
     "(sweeps v100d, v100e)"},
    {"lgv100 unsloth/Qwen3.5-9B-MTP-GGUF Q4_K_M C*",
     "GV100's 9B-MTP start (#1527, no rates): the class table runs plain from two streams where "
     "mtp:1+head is faster at C2 and C4 (sweep v100m)"},
    {"l4090 unsloth/Qwen3.8-27B-GGUF UD-Q4_K_XL C*",
     "Qwen3.8-27B on AD102 (oracle kdr_l4090): z-lab's DFlash2 ahead of the default MTP at one "
     "and two streams (+8.8 / +8.9 %); the resolver's mode (#1523, E2), not the price's depth"},
    {"l3090 unsloth/Qwen4-35B-A3B-GGUF UD-IQ3_XXS C2 *",
     "Qwen4-35B-A3B on GA102 (oracle oq4_3090, #1561): the facts-priced table runs mtp:2 at two "
     "streams where mtp:3 is 3.8 % faster; the price's routed share (kMoeRoutedShare 0.30 against "
     "~0.5 in the routing traces) is open, and 0.50 alone moves other cells (#1561)"},
    {"l5090 unsloth/Qwen3.8-27B-GGUF UD-Q4_K_XL C*",
     "Qwen3.8-27B on GB202 (oracle kdr_l5090): DFlash2 ahead of the default MTP at one and two "
     "streams (+5.0 / +6.4 %); the resolver's mode (#1523, E2), not the price's depth"},
    {"l5090 unsloth/Qwen3.6-35B-A3B-GGUF UD-Q4_K_M C8 *",
     "Qwen3.6-35B-A3B on GB202 (oracle km35c_l5090): the table's DFlash window 3 at C8 where "
     "window 2 is 3.6 % faster; #1537's per-chip step at 9-32 verify rows"},
    {"l4070 unsloth/gemma-4-12b-it-GGUF Q4_K_M C3 *",
     "gemma-4 12B (10.12 oracles): the price's depth at C3-C6 against the assistant's forced "
     "depths; law and master run the same depth here (A/Bs i2080, i3090, i4070, i4070s): "
     "#1537's per-chip step at 9-32 verify rows"},
    {"l4070 unsloth/gemma-4-12b-it-GGUF Q4_K_M C4 *",
     "gemma-4 12B (10.12 oracles): the price's depth at C3-C6 against the assistant's forced "
     "depths; law and master run the same depth here (A/Bs i2080, i3090, i4070, i4070s): "
     "#1537's per-chip step at 9-32 verify rows"},
    {"l3090 unsloth/Qwen3.8-27B-GGUF UD-Q4_K_XL C1*",
     "Qwen3.8-27B on GA102 (10.12 oracle kdr_l3090): z-lab's DFlash2 at one stream ahead of the "
     "default MTP (dflash2:7 +5.4 %); the resolver's mode at C1 (#1523, E2), not the price's "
     "depth"},
    {"l5070 unsloth/Qwen3.5-9B-MTP-GGUF Q4_K_M C5 *",
     "the exam's model, not the product (#1544): it prices the pair's round facts with the tune's "
     "head rows where the server prices the artifact's own; at master dc86dd1f7 its table runs "
     "mtp:4 at C5 where that build's server ran depth 2 (k58_l5070)"},
    {"l5070 unsloth/Qwen3.5-9B-MTP-GGUF Q4_K_M C7 *",
     "the exam's model, not the product (#1544): its table runs mtp:4 at C7 where master "
     "dc86dd1f7's server ran depth 3, the sweep's fastest (k58_l5070)"},
    {"l5070 unsloth/Qwen3.5-9B-MTP-GGUF Q4_K_M C8 *",
     "the exam's model, not the product (#1544): its table runs mtp:4 at C8 where master "
     "dc86dd1f7's server ran depth 3, the sweep's fastest (k58_l5070)"},
    {"l5090 unsloth/Qwen3.5-9B-MTP-GGUF Q4_K_M C5 *",
     "the exam's model, not the product (#1544): its table runs mtp:3 at C5 where master "
     "dc86dd1f7's server ran its own table within 2.4 % of the sweep's fastest (k58_l5090)"},
    {"l4070s unsloth/Qwen3.5-9B-MTP-GGUF Q4_K_M C1 pick*",
     "the resolver's one-stream pick (#1523, E2): the served configuration against the fastest "
     "the sweep forced at C1 (dflash:7+head ahead on Ada and GA106 by 4-6 %, mtp:4 ahead of "
     "mtp:3 / mtp:5 on TU102 and GB202); the price moves no C1 choice"},
    {"l4070s unsloth/gemma-4-12b-it-GGUF Q4_K_M C4 *",
     "gemma-4 12B (10.12 oracles): the price's depth at C3-C6 against the assistant's forced "
     "depths; law and master run the same depth here (A/Bs i2080, i3090, i4070, i4070s): "
     "#1537's per-chip step at 9-32 verify rows"},
    {"l4070s unsloth/gemma-4-12b-it-GGUF Q4_K_M C5 *",
     "gemma-4 12B (10.12 oracles): the price's depth at C3-C6 against the assistant's forced "
     "depths; law and master run the same depth here (A/Bs i2080, i3090, i4070, i4070s): "
     "#1537's per-chip step at 9-32 verify rows"},
    {"l4090 unsloth/Qwen3.5-9B-GGUF Q4_K_M C4 *",
     "the DFlash window under load (10.12 oracles): the price cuts or keeps the window against "
     "the fastest forced one, both ways by chip (GA102/GB202/GA106 want 3 at C2, AD102 7 at "
     "C4-C8, GB203 7 at C2): #1537's per-chip step at 9-32 verify rows"},
    {"l4090 unsloth/Qwen3.5-9B-GGUF Q4_K_M C8 *",
     "the DFlash window under load (10.12 oracles): the price cuts or keeps the window against "
     "the fastest forced one, both ways by chip (GA102/GB202/GA106 want 3 at C2, AD102 7 at "
     "C4-C8, GB203 7 at C2): #1537's per-chip step at 9-32 verify rows"},
    {"l4090 unsloth/Qwen3.5-9B-MTP-GGUF Q4_K_M C1 pick*",
     "the resolver's one-stream pick (#1523, E2): the served configuration against the fastest "
     "the sweep forced at C1 (dflash:7+head ahead on Ada and GA106 by 4-6 %, mtp:4 ahead of "
     "mtp:3 / mtp:5 on TU102 and GB202); the price moves no C1 choice"},
    {"l5070 unsloth/Qwen3.5-9B-MTP-GGUF Q4_K_M C6 *",
     "GB203 / GB202 at C6: the price runs depth 4 where the forced depth 3 runs faster (k1526b "
     "oracle): #1537's GB20x step at 9-32 verify rows"},
    {"l5090 unsloth/Qwen3.5-9B-MTP-GGUF Q4_K_M C1 pick*",
     "the resolver's one-stream pick (#1523, E2): the served configuration against the fastest "
     "the sweep forced at C1 (dflash:7+head ahead on Ada and GA106 by 4-6 %, mtp:4 ahead of "
     "mtp:3 / mtp:5 on TU102 and GB202); the price moves no C1 choice"},
    {"l3090 unsloth/Qwen3.5-9B-GGUF Q4_K_M C6 *",
     "the DFlash window under load (10.12 oracles): the price cuts or keeps the window against "
     "the fastest forced one, both ways by chip (GA102/GB202/GA106 want 3 at C2, AD102 7 at "
     "C4-C8, GB203 7 at C2): #1537's per-chip step at 9-32 verify rows"},
    {"l4070 unsloth/Qwen3.5-9B-GGUF Q4_K_M C5 *",
     "the DFlash window under load (10.12 oracles): the price cuts or keeps the window against "
     "the fastest forced one, both ways by chip (GA102/GB202/GA106 want 3 at C2, AD102 7 at "
     "C4-C8, GB203 7 at C2): #1537's per-chip step at 9-32 verify rows"},
    {"l4070 unsloth/Qwen3.5-9B-GGUF Q4_K_M C6 *",
     "the DFlash window under load (10.12 oracles): the price cuts or keeps the window against "
     "the fastest forced one, both ways by chip (GA102/GB202/GA106 want 3 at C2, AD102 7 at "
     "C4-C8, GB203 7 at C2): #1537's per-chip step at 9-32 verify rows"},
    {"l4070 unsloth/gemma-4-12b-it-GGUF Q4_K_M C2 *",
     "a regression of the merged law (#1526): it runs depth 5 at two streams on the RTX 4070 "
     "Ti, where master ran 3 and mtp:3 is the fastest; measured -6.2 % (A/B i4070, 225.9 "
     "against 240.7 tok/s). Two streams at depth 5 are 12 verify rows: AD104's A(12) - A(8) is "
     "priced at 0.8-0.95 of the route-tune step (#1537)"},
    // The exam's older sweeps, whose engine priced these models' verify past 8 rows by the tiles:
    // their Q8_0 matrices had no price of the analyzer's.
    {"l4070s Q4_K_M dflash pr1471d C3 pick", kQ8Curve},
    {"l4090 Q4_K_M dflash pr1471d C3 pick", kQ8Curve},
    {"l2080 unsloth/Qwen3.5-9B-GGUF Q4_K_M C8 *", kQ8Curve},
    {"l4070s unsloth/Qwen3.5-9B-GGUF Q4_K_M C2 *", kQ8Curve},
    {"l4070s unsloth/gemma-4-26B-A4B-it-GGUF UD-IQ4_NL C5 *", kQ8Curve},
    {"l5070 Q4_K_M exact start rounds C4", kExactRounds},
    {"l5090 Q4_K_M exact start rounds C4", kExactRounds},
    // The rounds timed anew with the 16-bit tile of 96 columns (DECISIONS 134).
    {"l4090 Q4_K_M exact start rounds C5", kTile256},
    {"l4070s Q4_K_M exact start rounds C6", kTile256},
    {"l4090 UD-Q4_K_S fast start rounds C7 table", kAda48Columns},
    {"l4090 UD-Q4_K_S fast start rounds C8 table", kAda48Columns},
    {"l5070 Q4_K_M fast start rounds C6", kBlackwellColumns},
    {"l5070 Q4_K_M fast start rounds C6 table", kBlackwellColumns},
    {"l5070 Q4_K_M fast start rounds C7", kBlackwellColumns},
    {"l5070 Q4_K_M fast start rounds C7 table", kBlackwellColumns},
    {"l3060 Q4_K_M fast start rounds C7 table", kLeastGain3060},
    {"l3060 Q4_K_M fast start rounds C8 table", kLeastGain3060},
};
int known_open = 0;
std::map<std::string, int> known_family_open; // a family's failing cells

bool glob(std::string_view pattern, std::string_view text) {
    const auto star = pattern.find('*');
    if (star == std::string_view::npos) { return pattern == text; }
    if (!text.starts_with(pattern.substr(0, star))) { return false; }
    const std::string_view rest = pattern.substr(star + 1);
    for (std::size_t at = star; at <= text.size(); ++at) {
        if (glob(rest, text.substr(at))) { return true; }
    }
    return false;
}

// expect() for the cell `key`: a known cell reports its cause instead of failing; a known single
// cell fails once it is met.
void check(bool ok, const std::string& key, const std::string& what) {
    for (const Known& k : kKnown) {
        if (!glob(k.key, key)) { continue; }
        const bool family = std::string_view(k.key).find('*') != std::string_view::npos;
        if (family) { known_family_open[k.key] += ok ? 0 : 1; }
        if (ok && !family) {
            std::cerr << "FAIL: a known cell is met, drop it from kKnown: " << key << '\n';
            ++failures;
        } else if (!ok) {
            std::cout << "   known: " << key << ": " << k.cause << '\n';
            ++known_open;
        }
        return;
    }
    expect(ok, what);
}

constexpr double kRoundTolerance = 0.05; // R_1
constexpr double kJointTolerance = 0.08; // R_1 / R_C
constexpr double kPickRegret     = 0.03; // the depth the price ranks first, the table's run
constexpr double kSiblingGain    = 0.15; // a sibling-priced model's one-request gain

// A stand's card as a plan keys it: its class, chip and arch, its rates (the board's facts row).
sp::GpuKey key_of_board(std::uint32_t pci) {
    const ninferno::GpuFactsRow* row = ninferno::find_gpu_facts(pci);
    sp::GpuKey g;
    if (row == nullptr) { return g; }
    const int cc         = row->major * 10 + row->minor;
    g.chain              = {row->chip + ":" + std::to_string(row->sms) + "sm", row->chip,
                            "sm" + std::to_string(cc), "*"};
    g.own_keys           = 3;
    g.memory_bytes       = static_cast<std::uint64_t>(row->vram_gib * double(1ull << 30));
    g.sms                = row->sms;
    g.compute_capability = cc;
    g.sm_clock_khz       = row->boost_mhz * 1000;
    g.dram_gbps          = row->bus_bits / 8.0 * row->gbps;
    g.nvfp4              = cc >= 120;
    g.mma_slow           = row->mma_slow;
    return g;
}

std::string pct(double a, double b) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%+.1f %%", 100 * (a / b - 1));
    return buf;
}

// The depth a load table runs at `streams` streams for a choice of depth `own`: the last bound at
// or below the count (one request: the choice's own), at most `own`.
int depth_at(const std::vector<sp::LoadBound>& table, int streams, int own) {
    int depth = own;
    for (const auto& b : table) {
        if (streams >= 2 && b.lanes <= streams) { depth = b.depth; }
    }
    return std::min(depth, own);
}

// A sweep's name of what a choice runs at a depth ("mtp:3", "plain").
std::string run_label(sp::SpecConfig c, int depth) {
    if (depth == 0 || !c.enabled()) { return "plain"; }
    c.k = depth;
    return std::string(sp::mode_name(c.mode)) + ":" + std::to_string(depth);
}

// The fastest of a count's measured rates (by the sweep's names) and what the table's run
// forgoes against it; nullopt where the sweep has no rate for the run.
struct Regret {
    std::string best;
    double best_rate = 0;
    double regret    = 0;
};

std::optional<Regret> regret_of(const std::map<std::string, double>& rates,
                                const std::string& run) {
    const auto at = rates.find(run);
    if (at == rates.end()) { return std::nullopt; }
    Regret r;
    for (const auto& [cfg, rate] : rates) {
        if (rate > r.best_rate) {
            r.best_rate = rate;
            r.best      = cfg;
        }
    }
    r.regret = 1 - at->second / r.best_rate;
    return r;
}

// The rounds a start of this engine timed itself (fixtures/spec_load/start_rounds.json), by card,
// model and activations: at each count of streams the depth the price ranks first and the one the
// load table runs against the fastest by those times, all at the profile's tokens a round, and the
// price of the round itself.
// A row is judged by the build of its card's own architecture. Past eight rows the price asks the
// dispatch which kernel a call gets (analyzer_price.cpp), and a build's dispatch answers for the
// kernels it compiles: of a card that runs another build's it names what this one would run
// there. Over the rows' 68,564 priced calls the builds for sm_75, sm_86 and sm_89 agreed on every
// one and the build for sm_120a named another route for 482, the small matrices the tile leaves
// to the ranking from nine tokens on (an RTX 4070 Ti SUPER's 512x3840 at 10 to 16 tokens: 4.8 us
// in its own build, 27.9 us there).
int judge_start_rounds(const sp::Registry& registry) {
    std::ifstream in(std::string(NINFERNO_SOURCE_DIR) +
                     "/tests/fixtures/spec_load/start_rounds.json");
    const nlohmann::json rounds = nlohmann::json::parse(in);
    sp::register_analyzer_linear_price();
    int cells = 0;
    for (const auto& row : rounds.at("rows")) {
        const auto& model             = row.at("model");
        const std::string quant       = model.at("quant");
        const std::string activations = row.at("activations");
        const std::string name =
            row.at("host").get<std::string>() + " " + quant + " " + activations + " start rounds";
        sp::GpuKey gpu  = key_of_board(static_cast<std::uint32_t>(
            std::stoul(row.at("board").get<std::string>(), nullptr, 16)));
        gpu.activations = activations == "exact" ? ninferno::ActivationMode::Exact
                                                 : ninferno::ActivationMode::Fast;
        const auto card = sp::card_rates(gpu);
        namespace kf    = ninferno::ops::detail::generic::kernel_facts;
        if (kf::release_arch(card.compute_capability / 10, card.compute_capability % 10) !=
            kf::build_arch()) {
            std::printf("%s: not judged, its card runs another build's kernels\n", name.c_str());
            continue;
        }
        // The proposal head of the artifact timed, where it had one: its drafts read those rows.
        sp::SelectOptions options;
        if (row.contains("proposal_rows")) {
            row.at("proposal_rows").get_to(options.proposal_rows.emplace().rows);
        }
        const auto choice =
            sp::pair_choice(registry.pairs(), model.at("weights").get<std::string>(),
                            model.at("engine").get<std::string>(),
                            model.at("kinds").get<std::vector<std::string>>(),
                            sp::label_bits(quant), sp::gpu_generation(gpu), options, {},
                            ninferno::HubRevision{model.at("repo"), model.at("commit")}.id(), &gpu);
        expect(choice.has_value() && choice->facts.has_value(), name + ": the registry prices it");
        if (!choice || !choice->facts) { continue; }
        sp::Profile profile = choice->profile;
        sp::price_load(profile, *choice->facts, card,
                       options.proposal_rows ? &*options.proposal_rows : nullptr);
        const auto plain_ms = [&](int streams) {
            return sp::plain_step_cost(*choice->facts, card.kappa(), 1, card.generation) *
                   profile.plain_step_scale.at(streams) / card.dram_bytes_per_s * 1e3;
        };
        sp::Profile of_rounds = profile; // its load table's prices are the rounds timed
        for (const auto& [cfg, ms] : row.at("ms").items()) {
            const auto label = sp::SpecConfig::parse(cfg).label();
            const auto one   = profile.round_price_one.find(label);
            if (one == profile.round_price_one.end()) { continue; }
            for (int streams = 2; streams <= sp::kPricedStreams; ++streams) {
                of_rounds.joint_scale[label][streams] =
                    one->second * plain_ms(streams) / ms.at(streams - 1).get<double>();
            }
        }
        const auto by_rounds = sp::facts_load(of_rounds);
        double error         = 0;
        int timed            = 0;
        for (int streams = 2; streams <= sp::kPricedStreams; ++streams) {
            const double plain = plain_ms(streams);
            std::map<std::string, double> rate; // by the times: tokens a round over the round
            std::string pick;
            double pick_price = 0;
            for (const auto& [cfg, ms] : row.at("ms").items()) {
                const auto config = sp::SpecConfig::parse(cfg);
                const auto one    = profile.round_price_one.find(config.label());
                const auto scale  = profile.joint_scale.find(config.label());
                const auto gain   = sp::measured_gain(profile, config, std::nullopt);
                if (one == profile.round_price_one.end() || !gain) { continue; }
                const double time = ms.at(streams - 1);
                rate[cfg]         = *gain * one->second / time;
                if (*gain * scale->second.at(streams) > pick_price) {
                    pick_price = *gain * scale->second.at(streams);
                    pick       = cfg;
                }
                error += std::abs(one->second / scale->second.at(streams) * plain / time - 1);
                ++timed;
            }
            if (rate.size() < 2) { continue; }
            const auto r = regret_of(rate, pick);
            std::printf("%s C%d: priced first %s, the fastest %s: regret %.1f %%\n", name.c_str(),
                        streams, pick.c_str(), r->best.c_str(), 100 * r->regret);
            check(r->regret <= kPickRegret, name + " C" + std::to_string(streams),
                  name + " C" + std::to_string(streams) + ": the priced " + pick +
                      " within 3 % of the fastest " + r->best);
            // What a start serves: the depth of its load table, against that of the table the same
            // rule makes of the rounds timed.
            auto deepest    = sp::SpecConfig::parse(rate.rbegin()->first);
            const auto runs = [&](const std::vector<sp::LoadBound>& table) {
                auto at = deepest;
                at.k    = depth_at(table, streams, deepest.k);
                return rate.find(at.label());
            };
            const auto run = runs(profile.load), should = runs(by_rounds);
            if (run != rate.end() && should != rate.end()) {
                const double regret = 1 - run->second / should->second;
                std::printf("%s C%d: the table runs %s, by the rounds %s: regret %.1f %%\n",
                            name.c_str(), streams, run->first.c_str(), should->first.c_str(),
                            100 * regret);
                check(regret <= kPickRegret, name + " C" + std::to_string(streams) + " table",
                      name + " C" + std::to_string(streams) + ": the table's " + run->first +
                          " within 3 % of " + should->first + ", its rounds' own");
            }
            ++cells;
        }
        expect(timed > 0, name + ": the profile prices the configurations timed");
        if (timed > 0) {
            std::printf("%s: the price of %d rounds %.1f %% off on the mean\n", name.c_str(), timed,
                        100 * error / timed);
        }
    }
    return cells;
}

} // namespace

int main() {
    std::ifstream in(std::string(NINFERNO_SOURCE_DIR) +
                     "/tests/fixtures/spec_load/joint_exam.json");
    const nlohmann::json exam = nlohmann::json::parse(in);
    const auto& registry      = sp::Registry::builtin();
    int r1_cells = 0, joint_cells = 0, pick_cells = 0, table_cells = 0;
    // The joint verify past 8 rows as a start of the row's build prices it (#1526): by the ring
    // tile where the build ran it (the row's `ring`), else by the ranked routes.
    const auto price_as_built = [](const nlohmann::json& row) {
        sp::register_analyzer_linear_price(row.value("ring", false));
    };
    for (const auto& row : exam.at("rows")) {
        price_as_built(row);
        const std::string host  = row.at("host");
        const auto& model       = row.at("model");
        const std::string quant = model.at("quant");
        // Host, quantization, drafter kind and sweep: "l5090 Q4_K_M mtp f1q9mtp".
        const std::string name = host + " " + quant + " " +
                                 model.at("kinds").at(0).get<std::string>() + " " +
                                 row.at("sweep").get<std::string>();
        const auto pci =
            static_cast<std::uint32_t>(std::stoul(row.at("board").get<std::string>(), nullptr, 16));
        const sp::GpuKey gpu     = key_of_board(pci);
        const sp::CardRates card = sp::card_rates(gpu);
        expect(card.known(), name + ": the card's rates are known");
        const std::string repo = ninferno::HubRevision{model.at("repo"), model.at("commit")}.id();
        const auto choice =
            sp::pair_choice(registry.pairs(), model.at("weights").get<std::string>(),
                            model.at("engine").get<std::string>(),
                            model.at("kinds").get<std::vector<std::string>>(),
                            sp::label_bits(quant), sp::gpu_generation(gpu), {}, {}, repo, &gpu);
        expect(choice.has_value() && choice->facts.has_value(), name + ": the registry prices it");
        if (!choice || !choice->facts) { continue; }
        sp::Profile profile = choice->profile;
        // The joint verify as a plan prices it: the resolved facts on the card's rates.
        sp::price_load(profile, *choice->facts, card, nullptr);
        if (const auto curve = sp::verify_linears(choice->facts->target, card)) {
            std::cout << name << ": verify past 8 rows by the analyzer's linears (ms";
            for (const int t : {1, 8, 9, 16, 17, 32}) {
                std::cout << " " << t << ":" << curve->seconds[t - 1] * 1e3;
            }
            std::cout << ")\n";
        } else {
            std::cout << name << ": verify past 8 rows by the tiles\n";
        }
        // NINFERNO_EXAM_LINEARS=1: each dense linear group's cheapest route and its price (us) at
        // the verify widths, beside route-tune's timing of the same call on the stand (#1526).
        if (std::getenv("NINFERNO_EXAM_LINEARS") != nullptr) {
            namespace ra     = ninferno::ops::route_analyzer;
            const auto board = ra::card_of(card.compute_capability, card.sms, card.clock_hz * 1e-6,
                                           card.dram_bytes_per_s * 1e-9);
            for (const auto& g : choice->facts->target.linears) {
                if (g.expert || !board) { continue; }
                std::cout << "   linear " << g.format << " n " << g.n << " k " << g.k << " x"
                          << g.count << (g.head ? " head" : "");
                std::string fmt = ninferno::ascii_lower(g.format);
                if (fmt.starts_with("gguf:")) {
                    fmt = fmt.substr(5);
                    fmt = fmt == "f32" || fmt == "f16" || fmt == "bf16" ? "bf16" : "ggml_" + fmt;
                }
                const auto q = ninferno::find_format(fmt);
                for (const int t : {1, 8, 9, 12, 16, 17}) {
                    if (!q) { break; }
                    const auto ranked = ra::rank(
                        *board, ra::Call{*q, ninferno::ops::detail::generic::Epilogue::Store,
                                         std::int32_t(g.n), std::int32_t(g.k), t});
                    if (ranked.empty()) { continue; }
                    std::printf(" | T%d %s %.2f", t, ranked.front().route.c_str(),
                                ranked.front().ns * 1e-3);
                }
                std::cout << '\n';
            }
        }
        const bool own   = choice->step == sp::PairStep::Own;
        const auto costs = sp::profile_round_costs(profile);
        std::cout << name << ": " << choice->source << " | priced table "
                  << sp::load_label(profile.load) << " runs " << profile.overall.config.label()
                  << '\n';
        const auto gain = [&](const sp::SpecConfig& c) -> std::optional<double> {
            if (const auto g = sp::measured_gain(profile, c, std::nullopt)) { return g; }
            if (profile.overall.config == c) { return profile.overall.speedup(); }
            return std::nullopt;
        };
        const auto scale = [&](const std::string& label, int streams) -> std::optional<double> {
            const auto by = profile.joint_scale.find(label);
            if (by == profile.joint_scale.end()) { return std::nullopt; }
            const auto at = by->second.find(streams);
            return at == by->second.end() ? std::nullopt : std::optional<double>(at->second);
        };
        // The profile's configuration of a sweep's label (the proposal head toggled where the
        // profile prices only that); nullopt where it prices neither.
        const auto priced_label = [&](const std::string& label) -> std::optional<std::string> {
            const auto priced = [&](const std::string& l) {
                return gain(sp::SpecConfig::parse(l)).has_value() ||
                       profile.joint_scale.contains(l);
            };
            if (priced(label)) { return label; }
            const std::string other =
                label.ends_with("+head") ? label.substr(0, label.size() - 5) : label + "+head";
            if (priced(other)) { return other; }
            return std::nullopt;
        };
        for (const auto& [cfg, m] : row.at("configs").items()) {
            const auto resolved = priced_label(m.at("label").get<std::string>());
            if (!resolved) {
                std::cout << "   " << m.at("label").get<std::string>()
                          << ": not priced on this card, no cell\n";
                continue;
            }
            const std::string label = *resolved;
            const auto config       = sp::SpecConfig::parse(label);
            const auto g            = gain(config);
            std::cout << "   " << label << ": gain " << (g ? std::to_string(*g) : "-") << " stand "
                      << m.at("gain").get<double>();
            if (own && m.contains("r1")) {
                const double stand = m.at("r1");
                const auto priced  = costs.find(label);
                const bool ok      = priced != costs.end() &&
                                std::abs(priced->second / stand - 1) <= kRoundTolerance;
                std::cout << " | R_1 "
                          << (priced != costs.end() ? std::to_string(priced->second) : "-")
                          << " stand " << stand
                          << (priced != costs.end() ? " " + pct(priced->second, stand) : "");
                check(ok, name + " " + label + " R_1",
                      name + " " + label + ": R_1 within 5 % of the stand's");
                ++r1_cells;
            }
            if (!own) {
                const double stand = m.at("gain");
                expect(g && std::abs(*g / stand - 1) <= kSiblingGain,
                       name + " " + label +
                           ": a sibling's one-request gain within 15 % of the stand's" +
                           (g ? " (" + pct(*g, stand) + ")" : " (not priced)"));
            }
            for (const auto& [c, stand] : m.at("r1_rc").items()) {
                const int streams = std::stoi(c);
                const auto priced = scale(label, streams);
                std::cout << " | R1/RC C" << streams << " "
                          << (priced ? std::to_string(*priced) : "-") << " stand "
                          << stand.get<double>()
                          << (priced ? " " + pct(*priced, stand.get<double>()) : "");
                // Past kPricedVerifyRows the verify's rows are #1471 step 2's (DECISIONS 119).
                const bool wide = streams * (config.k + 1) > sp::kPricedVerifyRows;
                check(priced && std::abs(*priced / stand.get<double>() - 1) <= kJointTolerance,
                      name + " " + label + " C" + c + (wide ? " R1/RC past 8 rows" : " R1/RC"),
                      name + " " + label + " C" + c + ": R_1 / R_C within 8 % of the stand's");
                ++joint_cells;
            }
            std::cout << '\n';
        }
        // The deepest configuration of the sweep the profile prices: the table's bound is judged
        // as it runs for a choice of that depth (a server's choice may be deeper than the
        // profile's overall one: the product weighs the loads, #1412), min(bound, its depth).
        std::optional<sp::SpecConfig> deepest;
        for (const auto& [cfg, m] : row.at("configs").items()) {
            if (const auto l = priced_label(m.at("label").get<std::string>())) {
                const auto config = sp::SpecConfig::parse(*l);
                if (!deepest || config.k > deepest->k) { deepest = config; }
            }
        }
        // The depth each count's price ranks first, against the stand's fastest among the same;
        // and what the load table runs there, against the fastest of all the stand measured.
        for (const auto& [c, plain_rate] : row.at("plain_rate").items()) {
            const int streams = std::stoi(c);
            std::string best = "plain", pick = "plain";
            double best_rate = plain_rate.get<double>(), pick_price = 1.0;
            std::map<std::string, double> rate{{"plain", best_rate}};
            std::map<std::string, double> measured{{"plain", best_rate}};
            for (const auto& [cfg, m] : row.at("configs").items()) {
                if (!m.at("rate").contains(c)) { continue; }
                const double r      = m.at("rate").at(c);
                measured[cfg]       = r;
                const auto resolved = priced_label(m.at("label").get<std::string>());
                if (!resolved) { continue; }
                const auto config = sp::SpecConfig::parse(*resolved);
                const auto g      = gain(config);
                if (!g) { continue; } // no gain of its own on this card: not among the picks
                rate[cfg] = r;
                if (r > best_rate) {
                    best_rate = r;
                    best      = cfg;
                }
                const auto s =
                    streams == 1 ? std::optional<double>(1.0) : scale(*resolved, streams);
                if (s && *g * *s > pick_price) {
                    pick_price = *g * *s;
                    pick       = cfg;
                }
            }
            if (rate.size() >= 2) {
                const double regret = 1 - rate.at(pick) / best_rate;
                char line[160];
                std::snprintf(line, sizeof line,
                              "   C%d: priced first %s, the stand's fastest %s: regret %.1f %%\n",
                              streams, pick.c_str(), best.c_str(), 100 * regret);
                std::cout << line;
                check(regret <= kPickRegret, name + " C" + c + " pick",
                      name + " C" + c + ": the priced pick " + pick +
                          " within 3 % of the stand's fastest " + best);
                ++pick_cells;
            }
            if (streams < 2 || !deepest) { continue; }
            const std::string runs =
                run_label(*deepest, depth_at(profile.load, streams, deepest->k));
            const auto r = regret_of(measured, runs);
            if (!r) {
                std::printf("   C%d: the load table runs %s (not forced in the sweep)\n", streams,
                            runs.c_str());
                continue;
            }
            std::printf("   C%d: the load table runs %s, the stand's fastest %s: regret %.1f %%\n",
                        streams, runs.c_str(), r->best.c_str(), 100 * r->regret);
            check(r->regret <= kPickRegret, name + " C" + c + " table",
                  name + " C" + c + ": the load table's " + runs +
                      " within 3 % of the stand's fastest " + r->best);
            ++table_cells;
        }
    }
    // The automatic choice's cells (load_rows): at each C of a sweep the configuration the priced
    // load table runs (its depth at C, at most the choice's own; 0 plain rows) is no slower than
    // what the sweep's build ran there (its own table, logged), within 2 %, and within 3 % of the
    // fastest the sweep forced there (plain decode among them). A cell the new table runs as the
    // old one keeps the old rate (plain rows in a speculative server are not a plain server's);
    // one it runs otherwise is the forced configuration's rate in the sweep, or not judged where
    // the sweep forced no such configuration. The price moves the table only: the configuration
    // (mode, drafter, depth k) is the one the sweep's server served, which the resolver picks
    // (product served_speculation; the A/Bs of #1526 serve the same one on both sides), and the
    // resolver's pick is judged at one stream (C1 pick: the served configuration within 3 % of the
    // fastest the sweep forced there, #1523). A sweep whose server's table was not logged whole
    // is judged against the forced configurations alone.
    int load_cells = 0;
    for (const auto& row : exam.at("load_rows")) {
        price_as_built(row);
        const std::string host = row.at("host");
        const auto& model      = row.at("model");
        const std::string name = host + " " + model.at("repo").get<std::string>() + " " +
                                 model.at("quant").get<std::string>();
        const auto pci =
            static_cast<std::uint32_t>(std::stoul(row.at("board").get<std::string>(), nullptr, 16));
        const sp::GpuKey gpu = key_of_board(pci);
        const std::string logged = row.at("auto_table");
        const auto old_table     = sp::parse_load(logged);
        sp::Profile profile;
        if (!sp::card_rates(gpu).known()) {
            // A card whose rates the facts do not know (Volta: no small-T eta) is priced by
            // nothing here; its start takes its class's measured table (product
            // attach_class_load), which no price moves. Its cells judge the table its server ran
            // (the sweep's logged one) against the forced configurations: the class table's
            // regret (#1527), not the price's.
            if (logged.empty()) {
                std::cout << name << ": no rates for this card and no logged table\n";
                continue;
            }
            std::cout << name << ": no rates for this card, its class's measured table answers\n";
            profile.load = old_table;
        } else {
            const auto choice = sp::pair_choice(
                registry.pairs(), model.at("weights").get<std::string>(),
                model.at("engine").get<std::string>(),
                model.at("kinds").get<std::vector<std::string>>(),
                sp::label_bits(model.at("quant").get<std::string>()), sp::gpu_generation(gpu), {},
                {}, ninferno::HubRevision{model.at("repo"), model.at("commit")}.id(), &gpu);
            expect(choice.has_value(), name + ": the registry prices it");
            if (!choice) { continue; }
            profile = choice->profile;
            if (choice->facts) {
                sp::price_load(profile, *choice->facts, sp::card_rates(gpu), nullptr);
            }
        }
        std::cout << name << ": table " << sp::load_label(profile.load) << " (the sweep's "
                  << (logged.empty() ? std::string("not logged") : logged) << ")\n";
        for (const auto& [c, rates] : row.at("rates").items()) {
            const int streams = std::stoi(c);
            if (!rates.contains("auto") || !row.at("auto_served").contains(c)) { continue; }
            const auto old_choice =
                sp::SpecConfig::parse(row.at("auto_served").at(c).get<std::string>());
            const auto new_choice = old_choice;
            const int old_depth =
                old_choice.enabled() ? depth_at(old_table, streams, old_choice.k) : 0;
            const int new_depth =
                new_choice.enabled() ? depth_at(profile.load, streams, new_choice.k) : 0;
            const std::string old_run = run_label(old_choice, old_depth);
            const std::string new_run = run_label(new_choice, new_depth);
            const double old_rate     = rates.at("auto");
            std::map<std::string, double> forced;
            for (const auto& [cfg, rate] : rates.items()) {
                if (cfg != "auto") { forced[cfg] = rate.get<double>(); }
            }
            std::optional<double> new_rate;
            if (!logged.empty() && new_run == old_run && old_choice.mode == new_choice.mode) {
                new_rate = old_rate;
            } else if (forced.contains(new_run)) {
                new_rate = forced.at(new_run);
            }
            std::printf("   C%d: the sweep ran %s at %.1f, the price runs %s at %s\n", streams,
                        logged.empty() ? "its table" : old_run.c_str(), old_rate, new_run.c_str(),
                        new_rate ? std::to_string(*new_rate).c_str() : "(not forced in the sweep)");
            if (!new_rate) { continue; }
            if (!logged.empty()) {
                check(*new_rate >= 0.98 * old_rate, name + " C" + c + " load",
                      name + " C" + c + ": the priced table's " + new_run +
                          " no slower than the sweep's " + old_run);
                ++load_cells;
            }
            if (forced.size() >= 2) {
                forced[new_run] = *new_rate;
                const auto r    = regret_of(forced, new_run);
                std::printf("   C%d: the price runs %s, the sweep's fastest %s: regret %.1f %%\n",
                            streams, new_run.c_str(), r->best.c_str(), 100 * r->regret);
                if (streams == 1) {
                    check(r->regret <= kPickRegret, name + " C1 pick",
                          name + " C1: the served " + new_run +
                              " within 3 % of the sweep's fastest " + r->best);
                } else {
                    check(r->regret <= kPickRegret, name + " C" + c + " table",
                          name + " C" + c + ": the priced table's " + new_run +
                              " within 3 % of the sweep's fastest " + r->best);
                    ++table_cells;
                }
            }
        }
    }
    expect(load_cells >= 10, "the automatic choice's cells judged: " + std::to_string(load_cells));
    const int start_cells = judge_start_rounds(registry);
    // Seven counts of streams a row of the build's own cards: six rows on sm_120a, nine on sm_89,
    // five on sm_86, two on sm_75.
    const std::string_view arch = ninferno::ops::detail::generic::kernel_facts::build_arch();
    const int own_rows          = arch == "120a" ? 6
                                  : arch == "89" ? 9
                                  : arch == "86" ? 5
                                  : arch == "75" ? 2
                                                 : 0;
    std::printf("the start's own rounds judged: %d cells, %d rows of sm_%s cards\n", start_cells,
                own_rows, std::string(arch).c_str());
    expect(start_cells >= 7 * own_rows,
           "the start's own rounds judged: " + std::to_string(start_cells));
    expect(r1_cells >= 20 && joint_cells >= 10 && pick_cells >= 14 && table_cells >= 30,
           "the exam covers the stands' cells (" + std::to_string(r1_cells) + " R_1, " +
               std::to_string(joint_cells) + " R_1 / R_C, " + std::to_string(pick_cells) +
               " picks, " + std::to_string(table_cells) + " table runs)");
    for (const Known& k : kKnown) {
        const std::string_view key = k.key;
        if (key.find('*') != std::string_view::npos && known_family_open[k.key] == 0) {
            std::cerr << "FAIL: no cell of a known family fails, drop it from kKnown: " << key
                      << '\n';
            ++failures;
        }
    }
    std::cout << "known cells open: " << known_open << " (kKnown " << std::size(kKnown)
              << " entries)\n";
    std::cout << (failures == 0 ? "spec joint exam: ok\n" : "spec joint exam: FAILED\n");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
