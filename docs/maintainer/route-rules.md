# Route rules: the literals of the generic path

`src/ops/generic/route_rules.h` declares one descriptor for each literal threshold of the generic
path's route selection that this list covers (the next section says what it does not): the
thresholds `rules_r8` compares a call against (the verify branch's two-token edge, the Blackwell
branch's gate and its rules, the Turing and Volta rules), `w4a8_ws_wins` and its neighbour,
`kVecRuleMaxTokens` (its generation caps are `format_rules.h` rows, below) and the R8 and
vector verify edges, the speed profile's width bands (`kRmmaMidMinTokens`, `kTiledSpeedMinTokens`,
`kStagedSpeedMinTokens`, `kW4a8WideMinTokens`, `kSpeedFill`), the literals inside
`heuristic_rmma` (its speed ladder included), `rmma_k_split_fit`, `rmma_wide_rule`, `heuristic_w4a8`, `heuristic_w4a4`, `staged_speed_route`,
`tiled_speed_pays`, `nvfp4_tiled_route`, the two of a prompt's small BF16 matrices (`kFewRows`,
`kStagedMinK`), the half-the-L2 rule for NVFP4 (`nvfp4_half_l2` in
`route_authorities.cpp`, with its weight-bytes factor) and, in the same file, the R8 table's
one-token gate, the narrow register-MMA fallback tiles, the source of the lane count and
the width, instruction and row budgets for ranking short int8 ring grids (`rank_short_ring`),
the cache budget for logical traffic (`short_ring_alternative`) and the depth, saved
launch and useful bytes of a narrow grid (`narrow_ring`). For a streaming vector,
`streaming_ring` checks the read budget and the share of tiles that can split K.
It also checks the number of row groups the persistent vector runs in a second traversal.
For a ruled tile of little work,
`rank_small_ring` compares the parallelism and the warp work. The register also covers
`spread_smem` with its table of measured boards, the verify widths (`kR8VerifyTokens`,
`kMmqMinTokens`; `kMmqVerifyMinTokens` is in format_rules.h), Volta's routes, the byte thresholds of the register
MMA and the three constants of the ring tile's CTAs an SM (`kRingBankShare`, `kRingRichBytes`,
`kRingHeavyInstructions`; their law has its own section below). Each entry says what the rule is (its literal, as written in the source), what it rests on
(a basis class and the boards and cards it was measured on, as device class ids and products) and
how much margin the record gives (the tolerance). Where the source gives no record the entry says
`unknown` or `none recorded`, it never invents one. The kernel hash is empty, because the
repository records one digest per kernel-facts file, not one per kernel, and no rule records the
tree it was timed on.

The basis is a typed field (`Basis`, as `route_cost_constants.h` types its `Provenance`), read from
the source comments, `decisions.md` and `deterministic-decisions.md` by a person, and `Unknown`
where they do not say. `Structural`: follows from a kernel's shape, a contract, the hardware's
layout or another constant, not from a timing. `Measured`: a timing or product run in the record
names the value or the margin it was held to, on the boards the entry names.
`PlacedBetweenMeasured`: the record has measured points on both sides and the value was put
between them, so the line itself has no measurement. `Fitted`: chosen to make a rule match
timings of several boards, not derived from a fact; the entry names those boards.
`ScaledFromOneBoard`: one board's measured margin carried to other boards by a stated model, no
second board measured (`kVoltaCopyMinDramGbps`). `Unknown`: the record does not say what the edge
rests on (the rule's action may still be measured); a choice nobody timed is `Unknown`, not
`Structural`. The class is judgement and the test cannot check it is right: where an edge is only
the widest speculative verify (16 tokens) while the timings sit inside it, the tolerance says so. A
`Measured` rule may rest on one board and still apply to every board: 19 of the 34 `Measured`
entries name a single card (count them from `--list`), and for example `kR8MaxTokens` and
`kR8DecodeTokens` (RTX 5080), the single-sequence rule of mmq verify (RTX 5070 Ti), the
narrow-through-16 rule (RTX 5090) and `w4a8_ws_wins: ampere` (RTX 3090, taken for sm_80 and sm_86)
decide on every card. The class says what the timing was, not how far the rule reaches; the
`boards` field is where to look. A step that holds fitted or placed constants out of a derivation
reads this field, not the prose; `--list` prints it and the test prints the count per class.
Where a descriptor only says where a value comes from (the engine's round width at the call, the
Ask's lane count handed on), it is `Structural` with unknown boards and its tolerance names the
entry that holds the timing; several descriptors then share one record, and none of them is a
second measurement.

It is a record, not a mechanism. The code keeps its own literals and nothing reads the descriptor
at run time. `ninferno_route_rules_test` (`--list` prints the table) holds the two to each other:

- every descriptor has a basis class (the field has no default, so a missing one does not compile);
  a `Measured` one names a board (a class id such as `gb202:170sm`); a `Fitted`,
  `PlacedBetweenMeasured` or `ScaledFromOneBoard` one names its boards (class ids) or says none are
  recorded; a `Structural` constant that is a bare number in the code is defined from another
  constant, is named in a `static_assert` of the scanned sources, or is in the test's
  `structural_roots` list with its reason (a comment that calls a number structural is not enough);
- every literal text must stand in its source file, outside comments and outside the contents of
  string and character literals (the reader blanks them, quotes kept, and has a self-check),
  exactly as many times as the descriptor says, whole (a number is not the prefix of a longer
  number, a name not the tail of a longer one); whitespace between tokens does not matter (a
  space between two identifier characters stays one), nor a trailing comma before a `}`; a
  literal that opens with `if (` is not found behind an `else`; a comparison's literal carries its
  action where the action matters, and where a rule is one statement of a cascade (`rules_r8`,
  `w4a8_ws_wins`) the literal carries the end of the statement before it, so moving the statement
  or putting a case label above it breaks the match;
- a literal that defines a constant is the whole definition (to its `;`; an array with every
  element), defines the descriptor's name, is that name's only definition in its file (the test
  reads text, not the preprocessor, so a second definition under `#if` fails), and its number is
  computed by the test's own evaluator (integers stay integers; `0b`, octal, `'` separators and
  qualified names are read; what the evaluator does not implement is refused, never skipped; the
  conversion to the constant's declared type is not applied, and no constant in the sources needs
  it) and
  must equal the descriptor's `value`; a condition's `value` is 0 or a number its literal writes;
- the boards, cards and tolerance fields are never empty;
- every definition under `src/ops/generic` (subdirectories; `.h`, `.hpp`, `.hh`, `.cpp`, `.cc`,
  `.cxx`, `.inc`, `.inl`, `.ipp`, `.tpp`, `.cu`, `.cuh`), in the files directly in `src/ops` (route
  pins, route table, prefill routes, a selector header put there) and in
  `src/core/measured_boards.h` of a name `kX` that says it bounds something (`Min`, `Max`,
  `Tokens`, `Fill`, `Distance`, `Values`, `Bytes`, `Gbps`, `Margin`, `Slack`, `Columns`, `Rows`,
  `Limit`, `Measured`, `Threshold`), as a `const`, `constexpr`, `static` or `inline` variable or
  array (initialised by `=`, braces or parentheses, later declarators of one declaration included)
  or a `#define`, has a descriptor or an entry of the test's list of non-rules, keyed by file and
  name, with the reason and the number of definitions the file holds, so a second definition of a
  listed name fails.

## What is not covered

The guard is a text scan, and the list is not every literal comparison in `generic_select.cpp`,
`generic_gemm.cpp` or in `route_authorities.cpp` (the authority cascade: `nvfp4_half_l2`, `r8_schedule`,
`rmma_narrow_fallback` and the rest). Left out knowingly:

- the comparators at the uses of a named constant: the constant's value is held, but whether a
  site writes `>=` or `<=` against it, or a bare 17 or 33 in its place, is not: for example the
  prefill-band sites in `route_authorities.cpp` and `route_authorities.h` (`kPrefillBandMinTokens`,
  `kPrefillPinMinTokens`), `<= measured::kCarryDistance` and `kStagedSpeedMinTokens` there;
- the order of the three authority arrays in `route_authorities.cpp` (`kSelectAuthorities`,
  `kAutoAuthorities`, `kRuleAuthorities`): the first authority that answers wins, so swapping two
  entries changes decisions, and only the selector goldens (`test_selector_golden`) hold the
  order, not this record;
- a rule switched off by an early return, and a new bare-literal gate added inside an authority;
- what an authority does with a route after it has built it (whether it admits it, which of two
  it returns) and the token argument it hands to a rule: a change there moves decisions that only
  the selector goldens hold;
- the format membership of the measured rules: `heuristic_w4a8: 65..127 formats` holds the
  `tokens < kW4a8WideMinTokens` edge, not the `wide_format` switch in `generic_select.cpp` that says
  which formats take the wider tile. The format sets of the measured per-format rules
  (`light_step`, `tall_tile`, `mmq_verify`, `w4a8_ws_tuned`, `r8_verify`, `vec_cap_ga10x_gb20x`,
  `r8_verify_emulated_off`, `r8_verify_two_rows_turing`, `vec_cap_turing`, `vec_cap_ga10x`,
  `vec_cap_ada`,
  `mmq_verify_turing_low`, `ring_verify`, `ring_verify_by_work`) are not this record's:
  they are `format_rules.h`'s rows (below), held by `ninferno_format_rules_test` and
  `ninferno_format_traits_test`;
- the bare kernel counts of the cost model in `generic_cost.cpp` (the 384, 128 and 256 threads a
  CTA, the stage factors 3 and 2): they are not constants the guard names, and the cost model's
  constants registered in `route_cost_constants.h` are not these;
- names that are not camel-case `kX` constants or carry none of the words above (snake_case
  variables, `kMmqPrefillSlice` in `generic_ggml_internal.h`), enumerators and template
  parameters: found only where a descriptor's literal names them;
- thresholds written as a bare literal in an expression that no descriptor names. Known ones: the
  decode block of `heuristic_rmma` (`tokens <= 8`, `ctas <= 2 * sms`, `ctas > 2 * sms`; the
  one-wave edge `ctas <= sms` at its two sites is described, and `split == 4` / `split == 8`
  dispatch on the K split's own result and are not thresholds), which shares one comment with the
  K-split rule; the `tokens >= 2` and `max_tokens >= 2` edges in `generic_workspace.cpp`, which
  mirror the verify edge described for `r8_verify_tunable` (its descriptor says so); the shape
  tables' own bands, which are data (`routes/`); other literal `17`s outside the generic path's
  selection (the bare prefill-band 17s in `src/ops/moe/moe.cpp`, `src/ops/wrapper/linear_swiglu.cpp`
  and `gdn_input_proj.cpp`, `src/ops/sparse_moe/prefill/sparse_moe_prefill.h` and the NVFP4 and FP8
  input plans, the shape-owned linear plans, the Qwen prefill planner's own `kPrefillMinTokens`,
  `PREFILL_MIN` in `tools/bench/mmq_transfer_audit.py`) and `kVoltaCutlassMinTokens` in
  `src/product/choice` (a model's copy of Volta's rule): they are not defined from the one
  constant and equal it today;
- values that are data or admission, not a selection threshold: the per-board tables in
  `r8_decode_table.h` (data, keyed by board), `ggml_mmq::kRowMultiple` and `kKMultiple` (the
  alignment the ggml matrix kernel requires of N and K: a call that fails it cannot take the
  route), and `generic_cost.cpp`'s `s.n_tiles == 8` (the cost model skips the eight-tile
  schedules where the BF16 MMA is emulated; the cost model's own constants are registered in
  `route_cost_constants.h`);
- the capability predicates in `src/core/generation.h` (`turing_cc`, `ampere_cc`, `ada_cc`,
  `gb20x_cc`, `consumer_blackwell_major`): they name which cards a rule applies to (a reach, not a
  threshold on a quantity), and what the rule was measured on is said by the descriptor of each
  rule that calls them (for example `w4a8_ws_wins: ampere`: measured on the RTX 3090 only, taken
  for sm_80 and sm_86 alike). Widening one of them moves a rule onto cards nobody measured, and
  the test does not see it;
- a launch bound in a form the scan cannot place: the only two found are described (`kVecWarps`,
  `kVecBoundedBlocks`); the conservative rule that decides when the bounded twin is taken
  (`kVecHasBoundedTwin` and the launch's round count in `ggml_vec.cu`) is not described;
- the preprocessor: two definitions of a name under `#if` / `#else` count as two definitions;
- the text scan's own limits: a macro that expands to a comment or to a declaration is not seen,
  and a declaration whose type text holds a `=`, `;`, `{`, `(` or `[` other than `decltype(...)`
  is read from the first of them;
- scope: constants are looked for in `src/ops/generic`, in the files directly in `src/ops` and in
  `src/core/measured_boards.h`. A selector rule put in another directory (`src/ops/<op>/`,
  `src/core`, `src/product`) is not scanned, and the walk does not follow an `#include` from a
  scanned file into one.

What a described literal's guard does not catch (each was run against the test and passes it, or
follows from how the test reads text):

- arithmetic or logic added at a token boundary of a condition literal: `&& false &&` after a
  literal that ends in `&&`, `>= kSpeedFill * 2`, a factor written in front of a literal that
  starts mid-expression;
- a use of a named constant: the constants' values are held, and the use sites are held only where
  a descriptor's literal contains the use (`volta_copy_pays`, the uses of `kRmmaMidMinTokens` and
  `kSpeedFill` inside the `heuristic_rmma` literals). A comparison changed at any other use (`>=` to
  `<=`), a use scaled or replaced by a bare literal, or a wrapper function of the constant
  changed, passes. A variable shadowed or changed before a described condition passes;
- a described statement moved, or an enclosing gate changed, where the descriptor's literal does
  not carry the neighbour that pins it: the cascades named above do, the rest of
  `heuristic_rmma`, `heuristic_w4a8` and `staged_speed_route` do not (a moved `if` or an inverted
  enclosing `if` there passes);
- `if (false)` before, or `#if 0` around, a described statement;
- a threshold in a form the scan does not read: a function (`constexpr ... kNewFnMaxTokens()
  { return 96; }`, the form `vec_rule_max_tokens()` already has), a function-like macro, a default
  argument, `constinit`, a global without `const` / `constexpr` / `static` / `inline`, a member's
  default initialiser;
- a descriptor deleted together with its literal: the doc says a derivation PR does that, and the
  test only requires that the scan finds enough constants;
- the class of a descriptor: nothing checks that `Measured` is true, only that a board is named.

A literal is also frozen against harmless edits it cannot tell from changes: a renamed local inside
a described condition, `8` written `0x8`, and one more layout `kMin` in a file whose count is
listed all fail the test and are updated with the descriptor.

The width of the prefill band is one definition: `kPrefillPinMinTokens` in `ops/route_pins.h`
(the widest speculative verify, `kDecodePinMaxTokens` = 16, plus one), which is below the generic
path in the include order. `kPrefillBandMinTokens` (`generic_gemm.h`), `kQ8PrefillA8Tokens`,
`kVoltaCutlassMinTokens` and `route_table.cpp`'s `kPrefillMinTokens` are defined from it because
their comments name the same width; the tuner's band grid and the selector facts' token grid start
at it, held by `static_assert`s, and the tune tool and the workspace plan read it by name. Other
constants equal to 16 or 8 (`kDenseTuneMaxTokens`, `kPdlPrefetchMaxTokens`, `kMmqMaxTokens`) are
not defined from it, and each descriptor says so: `kMmqMaxTokens`' comment names its own timings,
the comments of the other two name none (`kDenseTuneMaxTokens` and `kPdlPrefetchMaxTokens` call
the same decode and speculative-verify band, but nothing ties them to it).

## The rule that follows

A literal stays until its derivation PR replaces it with a law: a rule over the card's facts
(SMs, DRAM and L2 rates, the generation's tensor rates), checked against the boards the descriptor
names and held out on the others (`test_selector_golden`, the regret tools of #614). When that PR
lands it deletes the descriptor with the literal; it does not edit the numbers. A literal is never
retuned in place on one board's timings: a new measurement is a new descriptor field (more boards,
a tighter tolerance) or a derivation, not a new number. A descriptor whose boards say `unknown` is
the first candidate for a derivation or a re-measurement, because nothing can be held out against
it, and a `Fitted` one is a fit, not a derivation; a `PlacedBetweenMeasured` one is the same
question about a line nobody measured.

Where the provenance of a rule was found: the comments at its use in `generic_select.cpp`,
`generic_gemm.cpp`, `generic_gemm.h` and `route_authorities.cpp` (quoted in the tolerance where they state a margin),
`decisions.md` 58 for the verify widths, and `deterministic-decisions.md` for the rules that rest
on few boards (the R8 rule's SM-count edge, placed between the two measured boards, 84 and 170
SMs). The history before the 0.1.0 squash is not in the repository.

## Format rules (`format_rules.h`)

The measured per-format rules of the selection are rows of `src/ops/generic/format_rules.h`
(#615 F6): `light_step` (`light_ggml_step`), `tall_tile` (`tall_tile_format`), `mmq_verify`
(`mmq_verify_format`), `w4a8_ws_tuned` (`w4a8_ws_extra`'s formats), `r8_verify`
(`r8_verify_supports`), `vec_cap_ga10x_gb20x` (the vector kernel's caps on GA10x and consumer
Blackwell), `r8_verify_emulated_off` (the K-quants `r8_verify_takes` leaves to
the register MMA on Turing), `r8_verify_two_rows_turing` (the formats whose Turing verify R8 takes two
rows a warp from T = 3), `vec_cap_turing` (the vector kernel's caps on Turing), `vec_cap_ga10x`
(its caps on GA10x alone), `vec_cap_ada` (its caps on Ada), `mmq_verify_turing_low` (the formats Turing keeps on mmq below
`kMmqVerifyMinTokens`), `ring_verify` (the first width the ring tile takes a format whole, a width a row),
`ring_verify_by_work` (the formats whose band asks the tile's work an SM from its first width, the others past eight tokens),
and the two thresholds `kR8VerifyQ40MinValues` and `kMmqVerifyMinTokens`,
which are defined there. The four `vec_cap_*` rules are one table: a rule a generation scope
(`kVecCapScopes`, an `ArchRequires` each), a cap a row (`value`, the widest T the vector kernel
keeps for the row's formats); `vec_rule_max_tokens` takes the least cap of the rows naming the
call's format under the scopes its card meets, else `kVecRuleMaxTokens`. A new cap is a row, a new
scope a rule and a line. The code reads the rows (`format_rules::holds`, `value_of`) and the two
constants;
nothing else holds these format sets. A rule has one row per group of formats whose evidence
differs, each with its formats, a basis, the boards and cards, an evidence tag, the source and a
date. The tag says how many cards stand behind the row (principle 4): `TwoCards`, `SingleCard`
(the rule still decides on every card) or `Carried` (no timing of the format's own: the record
says it follows its family, and the row names no card). `ninferno_format_rules_test` checks the
tags against the cards, one row per format and rule, that every rule has a row with cards, and that
each threshold's row and its descriptor here (`kRouteRules`, file `format_rules.h`) agree on value,
basis, boards and cards; `--list` prints the rows, and the test prints the `single_card` ones,
the list a two-card measurement works from. Most evidence predates the public history (the
comments stand in its first commit, 54ef5203, 2026-10-20); such a row says so and is dated "before
2026-10-20". `decode_heavy` (RTX 2080 Ti, `rules_r8`) is still a bit of `format_traits.h`.

## The ring tile's CTAs an SM (`ring_running_ctas`)

`src/ops/generic/generic_ring_shape.h` decides how many CTAs of the ring tile (`Family::RingMma`)
an SM runs at once. It is a law over the card's facts, not a table of cards, and it chooses no
route: a call's bytes do not depend on the count (the cut test of `test_generic_linear.cpp` runs
each tile on grids of several counts and compares the bytes). An SM runs the least of three counts:

1. the CTAs it holds (`ring_held_ctas`): its shared memory over the tile's, as the driver rounds
   it (`ring_room`), and sixteen warps at most;
2. 0.8 of its share of the board's DRAM banks (`kRingBankShare`, `ring_dram_banks`);
3. where the DRAM brings an SM up to six bytes a clock (`kRingRichBytes`; the board's DRAM rate
   over its SMs and its SM clock), eight warps of a tile heavy in instructions and twelve of a
   light one (`ring_fed_warps`). Heavy is more than 0.3 instructions a byte of weight
   (`kRingHeavyInstructions`, counted from the codec's `RingWork`): every format but Q4_K, Q5_K,
   Q6_K, Q4_0 and Q8_0.

The launch pads a CTA's shared memory so that an SM has room for exactly that count, and of a grid
of fewer CTAs than the board runs for the grid's even share (`ring_block_bytes`), because the
hardware does not spread a grid evenly over room it does not fill. The padding is the least that
keeps one CTA more off the SM: 33 KiB for two of 100. Where the weight walk's companion is on an
SM, the SM keeps one split of its memory through the round, and CTAs begin beside what is left of
the launches before their own. Of 48 KiB each the second then found no room until the first had
ended: some 20 of the 340 CTAs of each call behind a norm in a round of Qwen3.8-27B UD-Q4_K_S on an
RTX 5090, 13.82 ms against 13.59.

### The banks

A CTA reads one piece of the weight at a time, and a DRAM bank holds one row open. With more
pieces than banks the rows are opened again and again and the memory gives less of its rate. The
evidence is indirect, no DRAM counter was read: with the same warps and the same bytes in flight
the share of the bus depends on the number of CTAs alone (register-MMA kernels, RTX 4090, 384
banks: 0.94 of the bus with 256 CTAs, 0.82 with 512, 0.45 with 1024; an RTX 5070 Ti, 512 banks,
hardly falls).

The count of banks is sixteen a channel:

| memory | channels | banks | read in |
|---|---|---|---|
| GDDR6 | one each 16 bits of the bus (two a chip) | 16 x bus bits / 16 | Micron TN-ED-04, "GDDR6 Design Guide": "two independent x16 channels", "GDDR6 has 16 banks", and the x8 mode of two devices back to back on one channel |
| GDDR6X | as GDDR6 | 16 x bus bits / 16 | Micron's data sheet "8Gb: 2 Channels x16/x8 GDDR6X SGRAM": two channels, a bank address of four bits (BA[3:0]) |
| GDDR7 | one each 8 bits of the bus (four a chip) | 16 x bus bits / 8 | JEDEC JESD239 as retold, not the standard itself: its abstract ("x8 quad channel") and Cadence's summary of JESD239F ("four fully independent byte-wide channels", a channel of 16 banks) |

What the sources do not say and the law takes: that the sixteen banks are a channel's and not a
chip's is read from each channel having its own command and address bus; that two chips on one
channel (the x8 mode: the RTX 3090's 24 chips, the RTX 4060 Ti 16 GB) open the same row together
and so count as one chip follows from their sharing that bus. The width of a channel is the
memory's, which a board's row names (`memory_type` in `gpu_facts.json`, `dram_channel_bits`): a
pin rate does not tell it, two GDDR7 boards are clocked at 18 Gbit/s, and one of them, the RTX PRO
4000 Blackwell SFF Edition (70 SMs), would run two CTAs of a light tile for three by its rate
(`ninferno_generic_routes_host_test` holds every board of the table to its count). Of GDDR5 and
HBM nothing was read: they keep the 16 bits a channel they had, which bound no board of the table.
A board off the table has no memory named and is taken for GDDR7 from 24 Gbit/s a pin.

### The measurement

The rounds of Gemma 4 12B and Qwen 3.8 27B: the Q4_K and Q6_K matrices of each, as often as the
model has them, whole calls from DRAM, at 1 and 6 tokens, with int8 and with 16-bit activations
(the kernel's round harness, forced counts, 2026-12-23). Percent a round is over the better of two
and three CTAs an SM; the law's count is starred. The eight-column tile of Q4_K has room for three
CTAs, Q6_K's for two.

| board | class | banks | 0.8 banks an SM | bytes a clock | with two | with three | with one |
|---|---|---|---|---|---|---|---|
| RTX 4090 | ad102:128sm | 384 | 2.4 | 3.1 | 0 * | 0.7 to 2.5 | 1.1 to 2.4 |
| RTX 4070 Ti | ad104:60sm | 192 | 2.6 | 3.2 | 0 * | 0.5 to 1.7 | 2.3 to 7.1 |
| RTX 4060 Ti 16 GB | ad106:34sm | 128 | 3.0 | 3.3 | 0 | 0.0 to 0.5 * | 1.0 to 1.7 |
| RTX 4070 Ti SUPER | ad103:66sm | 256 | 3.1 | 3.9 | 0.0 to 0.4 | 0.0 to 0.4 * | 3.7 to 8.0 |
| RTX 3090 | ga102:82sm | 384 | 3.7 | 6.7 | 0.0 to 1.7 | 0.0 to 1.7 * | 13 to 45 |
| RTX 5090 | gb202:170sm | 1024 | 4.8 | 4.4 | 0.0 to 3.0 | 0.0 to 0.2 * | 4.4 to 6.3 |
| RTX 3060 | ga106:28sm | 192 | 5.5 | 7.2 | 0.0 to 3.8 | 0.0 to 0.3 * | 18 to 55 |
| RTX 5070 Ti | gb203:70sm | 512 | 5.9 | 5.2 | 0.8 to 1.7 | 0 * | 7.4 to 8.7 |

Three CTAs an SM are 1.0 CTAs a bank on the RTX 4090 and 0.94 on the RTX 4070 Ti, where they
lose, and 0.80 on the RTX 4060 Ti and 0.77 on the RTX 4070 Ti SUPER, where they do not: 0.8 is
placed between, and the RTX 4060 Ti stands on the line. No matrix sets its K apart, 3840 to 17408
take the same side on a board, though the register-MMA head lost more of the bus at a longer row.

A heavy tile is bounded with banks to spare, by its own work: a warp the DRAM does not feed stands
in the way of the others (RTX 4090, Q3_K 5120x17408 at eight tokens, four CTAs an SM for two, by
ncu: the warps wait 185 000 clocks a scheduler on the SM's shared-memory queue for 3 000, and the
call takes 61.7 us for 52.7). To the RTX 5070 Ti's 5.2 bytes a clock two CTAs of an eight-column
heavy tile are faster than four (Q3_K 2 to 19 %, IQ1_S 33 % on the RTX 5090); at the RTX 3060's
7.2 four are (IQ3_XXS 8 to 12 %). The tables are in `ring_fed_warps`' comment.

Twelve warps of a light tile, not sixteen: four CTAs are held of one light tile alone, the
eight-column 16-bit tile of Q4_K and Q4_0, the fourth is worth nothing (below), and four CTAs of
its 120 registers (sm_120) leave no room for the kernel the weight walk runs beside the tile
(`kRingCompanionRegisters`, held by the cut test against the kernels as built).

### What the law does not meet

Every row above is within 0.5 % of a round of its better count but two:

- RTX 5090, the 16-bit tile of one token, with room for four: three CTAs are best for Gemma's
  round and lose 1.7 % of Qwen's to four, which lose 1.5 % of Gemma's. No one count has both; the
  law runs three.
- RTX 3090: Gemma's rounds are best with two (three lose 1.0 to 1.7 %), Qwen's of 1 and 6 tokens
  with three (two lose 0.3 to 1.7 %), and the 16-bit tile of 12 tokens, 24 columns, with two in
  both (three lose 3.2 and 2.7 %). The law runs three. On the RTX 3060 the same tile is best with
  three (two lose 2.2 and 1.7 %), and no fact of the two boards read so far tells them apart.

Tried and left out: starting each CTA a random time late (no call faster, so the CTAs do not lose
by running in step), and a grid of more CTAs than an SM runs at once (2 to 23 % faster on Ada,
nothing on the RTX 3060, slower on the RTX 5090; the cause is not known, and on an RTX 5090 its
counts pass the 1000 marks of the weight walk's companion).

## The wide tile's plan (`wide_grid`)

`src/ops/generic/generic_wide_shape.h` decides how a prefill call is cut for the wide tile
(`Family::WideMma`): how many tokens a unit has, and how the SMs share the last wave. It is a law over
the call and three facts of the board (`WideBoard`: its SMs, its L2 and the DRAM's bytes a clock), not
a table of cards, and it changes no byte: each part of K is summed from zero and the parts are added in
their order, whoever sums them. `test_generic_linear.cpp` (`check_wide_widths`) compares a token's bytes
over widths and over boards of 1 to 170 SMs, and `ninferno_generic_routes_host_test` holds the grids of
twelve boards to every part once.

A unit is 256 rows by 32, 64 or 96 tokens by the whole K. A CTA takes a unit, and an SM runs one CTA:
its registers fill the SM. Whole waves run first. The units of the last wave are shared in one of two
ways:

- the CTA that stores a unit sums the first `own` parts of its K and waits for the others, which the
  SMs that would stand idle sum and hand over through the workspace;
- every SM sums parts (`own` 0), and a second kernel, `wide_collect_kernel`, adds them up.

`wide_clocks` prices a plan in clocks of the SM and `wide_grid` takes the cheapest of all widths and
all values of `own`:

| clocks | 32 tokens | 64 | 96 |
|---|---:|---:|---:|
| a superblock of 256 values (its products alone: 128 a token) | 6 470 | 9 680 | 13 600 |
| a CTA's start and its outputs | 9 820 | 16 060 | 22 300 |
| a part handed over | 2 350 | 2 350 | 2 350 |
| a part added by the CTA that waited | 1 612 | 2 444 | 3 276 |

- The second kernel reads the parts at 12 bytes a clock an SM.
- Sums handed over stay in the L2 while they take a quarter of it or less. What is over goes to the DRAM
  and back, and takes 1.1 times its bytes at the DRAM's rate: a part of 64 tokens is 36 KB, and 240 of
  them fill the 6 MB of an RTX 3090.
- A width of 96 tokens spreads a weight's decoding over the most products and 32 over the fewest, but 32
  leave less of a unit empty and give a small call more units to spread over the SMs.

### The measurement

Every plan of 440 calls, 10 094 times (the kernel's harness, 2026-12-24): matrices of 2048x3840,
2560x2560, 3840x3840, 3840x15360 and 15360x3840 in Q4_K at 32 to 1 024 tokens, the weight read from the
DRAM as a prompt finds it. How much slower the plan the law takes is than the best plan of the call. The
constants are the fit of seven boards; the RTX 5090 was not among them. The last two columns are of the
constants fitted again without the row's board:

| board | mean | worst | fitted without it: mean | worst |
|---|---:|---:|---:|---:|
| RTX 3060 | 0.5 % | 5.8 % | 0.6 % | 5.8 % |
| RTX 3090 | 0.3 % | 8.8 % | 0.7 % | 15.2 % |
| RTX 4060 Ti | 0.4 % | 4.8 % | 0.6 % | 8.5 % |
| RTX 4070 Ti | 0.4 % | 5.2 % | 0.4 % | 5.2 % |
| RTX 4070 Ti SUPER | 0.2 % | 3.7 % | 0.2 % | 3.7 % |
| RTX 4090 | 0.6 % | 5.2 % | 0.6 % | 5.2 % |
| RTX 5070 Ti | 0.4 % | 6.7 % | 0.3 % | 6.7 % |
| RTX 5090 (not in the fit) | 0.4 % | 8.1 % | 0.4 % | 8.1 % |

- By the call's length the mean is 0.1 to 0.5 % from 192 tokens on and 0.9 % at worst, at 96 and 160.
- One width for all calls, each at its best plan, would cost 6.0 % (64 tokens), 17 % (96) or 19 % (32). A
  CTA for every unit of the last wave would cost 17 %, and three times a call's best at worst. Without the
  second kernel the mean call would take 2.6 % longer and the worst 54 %: a small matrix on a board of many
  SMs.
- Without the L2's term an RTX 3090 loses 2.0 % on the mean and 25 % at worst.
- The boards differ in the clocks they reach, not in the counts: against the law's clocks at the
  registry's rate a call of 256 tokens or more takes 0.90 and 0.83 of the time on an RTX 3060 and 3090,
  0.91 to 1.00 on RTX 40, 0.89 and 0.95 on an RTX 5070 Ti and 5090.
- A prompt runs hundreds of them one after another, and the FP16 products meet the board's power limit: an
  RTX 4090 falls from 2,730 to 2,430 MHz, an RTX 4060 Ti from 2,775 to 2,480. The plan's price of a prefill
  therefore takes its share of the law's clocks from whole prompts (`kWideTileCost`): 0.94 and 0.98 on an RTX
  3060 and 3090, 0.96 to 1.10 on RTX 40, 0.93 and 1.12 on an RTX 5070 Ti and 5090, and 1.06 times that in a
  format whose codes are not nibbles. With one number a generation it is 5.3 % off in the root mean square
  over 114 prompts of the eight boards that run the tile, 14.9 % at worst.

### Asking ahead (`wide_asks_ahead`)

A CTA asks the L2 for the next superblock of its weights while it multiplies one. That pays where the DRAM
takes longer to bring a superblock to every SM than the products take: a call of two units a row or fewer
and a matrix that gives every SM four superblocks or more. It is on for those on sm_89 alone, in the
formats that gain by it (`kAhead` of their codec). All such calls of up to 128 tokens on an RTX 4060 Ti,
4070 Ti, 4070 Ti SUPER and 4090, their times together with it against without, and the range of a call:

| Q6_K | Q5_K | Q4_K | Q3_K | IQ3_XXS | IQ3_S | Q2_K | IQ4_NL | Q4_0 | IQ4_XS | Q8_0 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -16.1 % | -7.9 | -4.1 | -2.3 | -1.5 | -0.6 | +3.8 | +3.8 | +3.9 | +4.4 | +5.9 |
| -23.5 to +0.4 | -19.1 to +0.1 | -17.0 to +2.9 | -8.6 to +6.3 | -5.3 to +6.5 | -6.7 to +4.2 | off | to +17.1, off | to +20.0, off | to +15.2, off | to +12.3, off |

- An RTX 50 loses by it from 72 tokens on: 2 to 6 % on a 5070 Ti, 3 to 11 on a 5090 and 25 at worst. To 64
  tokens, where it won, the ring tile takes the call.
- A board of 6 MB of L2 or less has lost the superblock by its turn: an RTX 3060 took 13 % longer.
- Left out: two or four superblocks at a time (3 to 14 % and 7 to 30 % slower), steps of 64 or 32 bytes for
  128, the last line of a superblock too, one request a run of the loop and not all at once, two superblocks
  ahead (none faster), and the first superblock of a CTA's next piece (no gain).

Tried and left out of the plan: two CTAs of four warps an SM (386 us for 354 on the RTX 5090: each asks the
L2 for the activation), loads of a superblock's weights in one place (8 % slower), weights decoded ahead of
the products (18 % slower on the RTX 5090), the units of the same tokens run together (15 % slower on the
RTX 3060, which then reads the weights again), the parts of three CTAs collected at a time (no gain), and
K cut into 32 or 64 parts (1 to 12 % slower on an RTX 3060, 4060 Ti and 5090).
