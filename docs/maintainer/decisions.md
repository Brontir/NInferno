# Decision log

The configuration choice (`src/product/choice`, `src/spec`, the route selector in `src/ops/generic`)
follows rules derived from chip facts; measurements check those rules rather than set them. Where a rule
needed a judgement call, or a measurement disagreed with the model, the reasoning is recorded here under
a stable number. Source comments cite these entries as `DECISIONS <n>`.

Entries 29-53 are summaries; 54 onwards are kept as written at the time, including the open questions.
Dates are 2026. Card names refer to the lab's own GPUs (see [docs/performance](../performance/README.md)).
The fit scripts these entries mention live in [`tools/fits`](../../tools/fits/). Measurement scripts named
here without a path (`mpref.sh`, `mbatch.sh`, `census.sh`, `sm_bench.py` and similar) are the lab's own
stand scripts and are not shipped; the rows they produced are in `tests/fixtures/choice/` and `tools/fits/data/`.

## 29. A moved branch whose original commit still exists: the same rule as a deleted one (25.10)

When the Hugging Face branch a model was converted from moves to a new commit, the server keeps serving
the converted weights and says so: a console notice, `--refetch` downloads the new commit,
`--accept-converted` remembers the choice. An unreachable hub is a warning, not an error, so the weights
served never depend on the network. The GUI never starts a download by itself: it marks the model as
updated and offers the download. A new commit is downloaded and converted in the background while the old
build keeps serving; the new one is picked up at the next start (a running model restarts once, after its
current work). The old build is deleted only after the new one has started. At most one automatic restart
per commit change: if the new build fails to start, the server returns to the old one and logs it.

## 45. GGUF models in the GUI pick a separate drafter like any other axis (25.10-26.10)

Without `--with-drafters` the GUI used to start a GGUF model with no separate drafter, so Gemma 4 GGUF ran
without its assistant (x1.96-2.44 decode in the drafter campaign) and Qwen GGUF without built-in MTP layers
ran without DFlash (x2.2-2.6, x3.7 with reasoning). Decision: a separate drafter is an ordinary axis of the
choice. It is attached, and downloaded, when the choice finds it worth it at the requested context, stream
count and memory; `--with-drafters` / `--no-drafters` pin the axis. Measured on Qwen3.5-9B MTP GGUF
(RTX 4070 Ti and 4090): DFlash is 24-34 % faster than the built-in MTP on the task mix and ~45 % faster
with reasoning, at the cost of a 1.28 GiB drafter; on 12 GB at 64K context the choice keeps MTP, at 32K it
takes DFlash.

## 48. An unmeasured quant of measured weights takes its sibling's profile (26.10)

A quant of a repository whose other quants have measured drafter pairs used to get the conservative group
profile, which often came out as plain decode. Measured on the RTX 4070 Ti (Qwen3.5-9B MTP GGUF): the
nearest sibling by bits per weight predicts a new quant within 0-4 % (Q4_K_S, Q5_K_M, Q6_K); across three
families the error is -7..+4 %, mostly on the low side. Rule: between "own pair" and "group" sits the sibling
pair: same repository and commit, same bit class (< 4 / >= 4 bits), nearest bits per weight, measured with
the same drafter version. A sibling counts only from the same commit, since another commit may hold other
weights. (Since DECISIONS 118: the same commit first, else the repository's other commits, the one measured
last; a commit changes the repository's files, not its model.)

## 49. Unmeasured is not plain: the group's gain at a fine-tune's acceptance (26.10)

A target with neither its own pair nor a sibling is priced by its group (same engine, drafter kind and bit
class, at least two cards). The old group rule vetoed speculation whenever the weakest pair did not pay off,
which left 102 of 165 leave-one-out cases on plain decode. New rule: every depth measured on at least two
cards is scored by the group's mean gain at a fine-tune's acceptance (0.535 of the measured); the best is
taken, and plain only if no depth reaches x1.05. Leave-one-out over the shipped registry (51 pairs): plain
cases 102 -> 0, mean gain x1.63 -> x2.19, 98 % of each pair's own best.

## 50. Speculation gains are weighted by our benchmark task mix (26.10-27.10)

The Qwen3.8-27B + DFlash2 pair on the RTX 4090 measured x3.30 without reasoning, but an eight-task mix gave
x2.25: prose gains far less than code and math (x1.86 against x4.6-5.5). Decision: each section of a
speculation measurement weighs by its share in the project's benchmark prompts (`examples/cli/messages`):
code 7, math 4, prose 8, reasoning 1 (`spec::section_weight`). The weights apply to the default choice, its
speed estimate and the guard threshold; whether a drafter is accepted at all still weighs every section
equally, since a drafter that only loses on prose is still worth it for reasoning.

## 53. The round cost of speculation from facts; only acceptance is measured (27.10)

Configuration speed = decode x E(k) / R(k). E(k), the tokens per round, is a property of the pair
(registry, `spec-tune`). R(k), the round's cost in plain steps, comes from facts (`src/spec/round_cost.h`):

    R(k) = [C_t(k+1) + n * C_d] / C_t(1),   C(r) = B(r) + kappa * F(r),   kappa = BW / (eta * int8 peak)

B is the bytes of weights the pass reads (an MoE reads experts per row), F = 2 x rows x active parameters,
n = k for MTP and 1 for DFlash (one block). Only eta, the share of the int8 peak small-T kernels reach, is
fitted (`tools/fits/round_cost/fit_eta.py`), and a generation's constant needs two cards of that
generation. Against measurement (R measured / R facts, k <= 7): Qwen dense within -5..+1 % on six cards,
Qwen MoE and Muse within 1 %, gpt-oss +12.5 %. It does not hold for Gemma 4 (+10..23 %), Nemotron MTP
(+18 %), Q8_0 (+23..25 %) and k > 7 (up to +60 %): there a lab measurement more than 5 % dearer than the
facts raises the estimate (only upward). Held-out checks: the RTX 4070 Ti with eta from the 4090 -3..+4 %,
the 4090 from the 4070 Ti +1..+9 %, the 5090 (outside the registry) from the 5070 Ti -8..+3 %.

## 54. Small-T eta (kSmallTEta 0.148): no fact derivation found yet, the value stays (28.10, revision)

The maintainer (28.10): rules come from architecture facts, and measurements only check them.
`kSmallTEta` (`src/spec/round_cost.h`) is the one fitted constant in the round cost: the share of
the int8 peak that small-T kernels reach. Two fact hypotheses were checked (`tools/fits/round_cost/eta_facts.py`,
the master 9c2d8c91 registry, Qwen rounds at k 4..7, each card's own eta):

| card | rounds | eta | 4 x eta = share of the dp4a peak (512 ops a SM-clock) | excess over the bytes, ms a round (9B DFlash, k 5 -> 7) |
|---|---|---|---|---|
| RTX 2080 Ti | 2 | 0.099 | 0.40 | 8.5 -> 7.7 |
| RTX 3060 | 6 | 0.197 | 0.79 | 7.4 -> 8.0 |
| RTX 4070 Ti | 48 | 0.149 | 0.60 | 3.9 -> 4.0 |
| RTX 4090 | 12 | 0.144 | 0.57 | 1.7 -> 1.8 |
| RTX 5070 Ti | 18 | 0.130 | 0.52 | (27B MTP 4.9 -> 4.9) |
| Quadro GV100 | 6 | 0.651 (Volta's peak is dp4a's) | 0.65 | 6.4 -> 6.8 |

1. **The small-T compute runs at the dp4a peak, at one share on every generation.** No: 0.40 to 0.79,
   and the order follows neither the peak nor the DRAM bytes per SM-clock. Caveats: the 2080 Ti has
   two rounds; Blackwell's dp4a rate (unified INT32/FP32 lanes) is not checked against the
   Programming Guide's table (at 1024 the 5070 Ti's share is 0.26). The two Ada cards agree (0.57
   and 0.60), which is why the Ada row stands.
2. **The excess over the bytes is a fixed cost a round** (excess = (R measured - R bytes) x the
   measured plain step). Partly. Of the 46 series (one pair and mode each), one is below its bytes (4070 Ti 4B AWQ MTP,
   -0.7 .. -1.0 ms: no relative growth). In 33 of the other 45 it moves by 10 % or
   less from the smallest k to the largest (median +2 %), it grows with the model (4B about 1.3 ms,
   9B about 4 ms on the 4070 Ti) and falls with the card (9B DFlash: 4070 Ti 3.9 ms, 4090 1.8 ms):
   not launch time (that would not follow the card), but a pass that k does not change, the DFlash
   drafter's block (16 rows at every k, q8 since #156). The other 12 series do depend on k
   (4070 Ti 4B AWQ DFlash +40 %, 9B NVFP4 DFlash +25 %, several 5070 Ti series +19..+30 %; the
   small MTP residuals swing widely in relative terms): a row-dependent part remains.
   kappa F today spreads both over the verify and drafter rows at one eta.

The missing facts: the drafter pass's cost (a 16-row block on its q8 MMA route) from the
generation's tensor rate and the route's tiles, apart from the verify, and the verify's own
per-row compute where it is not bound by bytes (NVFP4, AWQ). That is a study of the kernels, not
cleanup. Until then eta stays the Ada row fitted on two cards (principle 4); the value and the
behaviour do not change. Other generations keep no estimate (as in 53).

## 55. Tuners only in maintainer tools; the shipped dense-tuner measurements stay as data, with a plan to remove (28.10, cleanup)

**Tuners.** `--dense-tune`, `--moe-tune` and `--tune-cache` time kernels on the machine and keep
their choices per machine. Under principle 3 (no timing at startup) they belong to the lab. Until
now `ninferno` and `ninferno-serve` accepted them, and both tuners ran if a user passed `on`. Now
both refuse them (`product::is_tuner_flag`, `TunerFlags::Refused`). The tuner hosts are:
- `ninferno-perplexity`: both tuners. It is an Engine, so the MoE tuner runs at its model load and
  the dense one at the warm-up and the scored prefills.
- `ninferno-dense` and `ninferno-gemma4`: the dense tuner.

Nothing changes for a user. The defaults were already `off`, and the GUI never passed the flags.

**`routes/tuner/dense_tune.json`, the shipped tuner measurements.** It is read at every load, even
with `--dense-tune off` (`model_instance.cpp` `enable_dense_tune(true)`). Each entry is keyed by the
board's exact class id: 356 problems, and in 347 of them the tuned route differs from what the
selector picked when it was timed (`prefill_base`):

| class | problems | with an override | override points (T bands) |
|---|---|---|---|
| ad102:128sm (RTX 4090) | 10 | 8 | 40 |
| ad104:58sm | 45 | 45 | 462 |
| ad106:34sm (RTX 4060 Ti) | 102 | 99 | 1006 |
| ga100:108sm (A100) | 14 | 14 | 192 |
| gb206:36sm (RTX 5060 Ti) | 102 | 101 | 1191 |
| gv100:80sm (Quadro GV100) | 12 | 9 | 88 |
| tu102:68sm (RTX 2080 Ti) | 71 | 71 | 823 |

These are per-board decisions, which principle 1 ("copy facts, never decisions") rules out. They
also carry nothing over: a board of another SM count (the RTX 4070 Ti is ad104 with 60 SMs) gets
none of them.

No rule over facts that reproduces them exists yet. Dropping the file would change routes on these
seven classes, so this PR keeps it and documents it as measured data.

Plan to remove it:
1. For each class, compare its overrides with the selector's rules (T-band edges against SMs,
   DRAM bytes per SM-clock, tile waves). This is work for the selector maintainers in
   `src/ops/generic`.
2. Move every override that a rule explains into the selector, and regenerate the selector golden.
3. Drop those entries.
4. A/B-measure what is left on its card. Turn it into a rule or drop it.
5. Once the file is empty, remove the read path (`generic_tune.cpp` `load_cache_locked` under Off).

## 56. Blackwell's eta from two lab cards: gb20x 0.165 (28.10)

53 left Blackwell without a small-T eta: one lab card (RTX 5070 Ti) had registry pairs. The RTX 5090
(gb202, 170 SMs, 1792 GB/s) now has pairs of the same targets as the 5070 Ti (gb203, 70 SMs, 896
GB/s): Qwen3.5-9B GGUF and MTP GGUF Q4_K_M, Gemma 4 12B Q4_K_M, gpt-oss-20b MXFP4 (spec-tune at
325f95ff, the built-in corpus, the pairs' usual settings). The 5070 Ti got the 9B and Gemma 4 12B
Q4_K_M pairs the same way. Registry 173 -> 180.

**Hold-out first (principle: measurements verify).** `fit_eta.py` item 3 fits each card's eta on
the generation's other card only and predicts the held-out card's rounds (Qwen, k <= 7):

| held-out card | eta of the other card | R measured / R facts | rms |
|---|---|---|---|
| RTX 5070 Ti | 0.184 (5090) | +4.3 % | 8.4 % |
| RTX 5090 | 0.162 (5070 Ti) | +1.4 % | 4.4 % |
| (Ada, for scale: 4070 Ti / 4090) | 0.144 / 0.149 | +0.1 % / +0.2 % | 3.7 % / 2.0 % |

The plan's pick for each target the other card measured (its tokens a round, this card's R from
facts, the mix weights, the conservative raise) against this card's measured best (k <= 7):
9B and 9B MTP dflash:7 = dflash:7 on both cards; Gemma 4 12B mtp:5 = mtp:5 on the 5090, mtp:4
against mtp:5 on the 5070 Ti (-1.5 %); gpt-oss dflash:5 against dflash:7 on the 5090 (equal,
x1.22), dflash:3 against dflash:5 on the 5070 Ti (-4 %, its MoE rounds are dearer than their
facts on both cards and are raised from the other card's measurement).

**Decision.** The row `{"gb20x", 0.165, 2}` (both cards' rounds fitted together). No fact formula
for eta exists yet (54); the two cards' own fits differ (0.162 / 0.184, Ada's 0.144 / 0.149), so
the row is a two-card constant under AGENTS.md, not a derived one. What it buys: a Blackwell card
or target without its own pair is priced by the facts instead of taking the 5070 Ti's raw
measurement.

**hard50 (no flags, the branch against master; explicit depths for the measured best).** Served =
measured best everywhere, to within 1 %:

| card | model | served on this branch | tok/s | measured best | tok/s | predicted x / measured x of the served |
|---|---|---|---|---|---|---|
| RTX 5090 | 9B Q4_K_M | dflash:7 | 714 | dflash:7 | 713 | 2.65 / 2.71 |
| RTX 5090 | 9B MTP Q4_K_M | dflash:7 | 738 | dflash:7 | 738 | 2.66 / 2.76 |
| RTX 5090 | Gemma 4 12B Q4_K_M | mtp:5 | 564 | mtp:5 | 564 | 3.02 / 3.04 |
| RTX 5090 | gpt-oss-20b | dflash:5 | 754 | dflash:7 | 761 | 1.77 / 1.64 |
| RTX 5090 | Qwen3.8-27B UD-Q4_K_S (no 5090 pair: facts) | mtp:3 (non-thinking; mtp:5 thinking) | 226 | mtp:5 | 236 | 2.39 / 2.41 |
| RTX 5070 Ti | 9B Q4_K_M | dflash:7 | 431 | dflash:7 | 431 | 2.61 / 2.91 |
| RTX 5070 Ti | 9B MTP Q4_K_M | dflash:7 | 441 | dflash:7 | 441 | 2.61 / 2.94 |
| RTX 5070 Ti | Gemma 4 12B Q4_K_M | mtp:5 | 325 | mtp:5 | 325 | 2.96 / 3.13 |
| RTX 5070 Ti | gpt-oss-20b | dflash:7 / 5 by thinking | 429 | dflash:7 | 434 | 1.75 / 1.59 |

Predicted = the run's own tokens a round / R(facts, eta 0.165). The 27B on the 5090 is the real
hold-out (only the 5070 Ti measured it): R from facts is within -1..+2 % at every depth (mtp:2..5
x2.14/2.39/2.49/2.51 predicted, x2.10/2.41/2.45/2.52 measured). Its non-thinking pick (mtp:3,
-4 % against mtp:5 on hard50) comes from the corpus' acceptance, not R: hard50's math rounds
accept more than the corpus' prose (50). Master served the same (the 5070 Ti's profile).

**Mismatches (the missing facts, open).**
1. The 5070 Ti's 9B DFlash rounds of 6 and 8 verify rows cost 7-12 % less than the facts (its 9B
   alone fits eta 0.29); the 5090's agree (-4..+6 %). On both cards dflash:5 and dflash:7 rounds
   cost no more than dflash:3 (5070 Ti 1.67-1.73, 5090 1.70-1.76 plain steps): the verify of 4
   rows is dearer per row than of 6-8, a route fact (the T=4 verify kernel), not a byte fact. The
   plan's speedup on the 5070 Ti is predicted low (x1.89 against x2.16 for the 9B MTP pair held
   out; the test bounds it at 15 %), its pick is right.
2. gpt-oss rounds are 6-10 % dearer than their facts on both cards (MoE routing: 53's +12.5 %).
3. MTP at depth 3 is 7-9 % dearer than its facts on both cards (the 9B, Gemma 4 12B).

## 57. Turing's MTP rounds 12 % dearer than the R(k) the plan transfers to it (29.10, open, measured)

The user kit's first run on a card without its own pair of the target (#210; RTX 2080 Ti Rev. A,
tu102, build 5ab1c936; Qwen3.5-9B MTP GGUF Q4_K_M, spec-tune on the lab pairs' menu,
414 s, plain decode 92.8-93.0 tok/s across the sections). Acceptance agrees with the six lab
pairs at every configuration (within 0.7 %). The round cost does not, at shallow MTP depths:

| configuration | R measured here | R the plan uses | measured / plan |
|---|---|---|---|
| mtp:2 | 1.626 | 1.449 | x1.122 |
| mtp:3 | 1.867 | 1.661 | x1.124 |
| mtp:4 | 1.987 | 1.884 | x1.055 |
| mtp:5 | 2.201 | 2.077 | x1.060 |
| dflash:3 | 1.726 | 1.676 | x1.030 |
| dflash:5 | 1.743 | 1.718 | x1.015 |
| dflash:7 | 1.846 | 1.735 | x1.063 |
| dflash:11 | 2.687 | (not priced: deeper than the portable depth) | |

R in plain decode steps a round, `spec::profile_round_costs` of the tune and of the plan's resolved
profile (`plan.speculation.round_cost`).

**What the plan's R is.** Not the facts: since 53 / #161 the facts price only Ada (two lab cards
give its eta); Turing has one lab card and no eta, so `round_cost_estimate` is unknown there. With
no Turing pair of this target and no estimate, `profile_for_target` takes a lab pair's measurement
raw: the plan's R equals the RTX 4070 Ti's measured R to the third digit (mtp:2 1.449, mtp:3
1.661, mtp:4 1.884, dflash:7 1.735). The source says "registry pair ... (6 lab card(s))", nothing
of a transfer.

**What it shows.** An Ada card's rounds are the cheapest of the lab's (the 4090: mtp:2 1.450,
mtp:3 1.654); Ampere, Volta and Blackwell measure 1.53-1.59 and 1.80-1.86 at mtp:2/3, Turing
1.63 / 1.87. Off Ada the shallow MTP rounds cost relatively more; why is not measured yet (the
MTP head's launches and the T=3-4 verify route are candidates, compare 56's mismatches 1 and 3). The
plan's speedup on Turing is predicted high by up to 12 % at mtp:2/3; its pick (dflash:7) is
unaffected here, dflash rounds agree within 6.4 %. Most of the 12 % is the source being an Ada
card: against the other non-Ada lab cards (mtp:2 1.53-1.59) Turing is about 5 % dearer.

**For comparison, the facts path (Ada).** The same kit run on the RTX 4060 Ti 16GB (ad106,
build 11388484; no lab pair of ad106, so the plan prices the rounds from the facts, ada, eta 0.148;
591 s). Acceptance confirms the six lab pairs at all 8 configurations. R measured / R facts: mtp:2
x0.998, mtp:3 x0.995, mtp:4 x0.972, mtp:5 x0.961, dflash:3 x0.949, dflash:5 x0.911, dflash:7 x0.884
(1.559 against 1.764: contradicts at ±10 %); dflash:11 not priced. The MTP rounds hold the
facts; the DFlash rounds of 6 and 8 verify rows are 9-12 % cheaper than their facts, the same sign
and size as the 5070 Ti's in 56 (mismatch 1). Open with it: the facts overprice the T=6-8 verify
on cards with few SMs (34 here, 70 there), a route fact not yet in the bytes model.

**Open.** Nothing changes from one card: a Turing eta needs a second Turing card in the registry
(53). Until then two things are wrong in the transfer, not in Turing: the source pair is the first
current pair in the registry's order (`profile_for_target`'s fallback, `current.front()`), against
the rule that the registry's order never decides; and the source says "registry pair ... (6 lab
card(s))" where it should say another generation's raw measurement and name the card. The gap
stays recorded here. Rerun: `tools/kit/measure.py --spec-tune 900` on the RTX 2080 Ti (result
`ninferno-user-run/1.1`, validate.py verdicts S5/S6).

**Resolved in the transfer (29.10).** `profile_for_target` no longer lets the registry's order pick
the card: the records are ordered by GPU class id; two or more lab cards of the card's generation
give their median R per configuration; with none and no facts, the median R of every lab card that
measured the target, said in the source as "transferred: median of N lab cards of other
generations (no facts for turing)". The generation ratios (`generation_round_costs`, off in the
shipped registry since #161 (entry 53): they needed two cards of each generation) are gone. The same RTX 2080 Ti tune
against the new prediction (the six lab cards' median): mtp:2 x1.062, mtp:3 x1.021, mtp:4 x1.019,
mtp:5 x1.023, dflash:3 x1.011, dflash:5 x1.020, dflash:7 x1.061: every configuration within the
kit's ±10 %. Still open: Turing's own eta (a second Turing card), and the T=6-8 DFlash verify the
facts overprice on Ada (above).

## 58. Verify widths stay on the band rule: the register MMA priced as its best one-tile schedule is wrong for the schedule that runs (29.10, #209)

**Decision.** The selector keeps the band rule at verify widths. On the native-MMA boards measured
here (Ampere, Ada, Blackwell) the K-quant and legacy formats take the vector kernel at T <= 4 and
the register MMA from 5. This is the fast-activation route with no saved dense route: under
`--activations exact` `select_route` returns the register-MMA invariant route at every width before
the band is consulted, and in fast mode a saved `tuned_dense_route` replaces the vector kernel at
T = 2..4 where one exists (`generic_select.cpp`, `select_route`). Other boards keep their own rules: Volta's vector route extends past T = 4
for formats `volta_hmma_route` does not take (`vec_rule_max_tokens`), and Turing sends codebook
formats at T = 5..8 to the MMQ kernel (`mmq_verify_rule`; since decision 100 IQ4_XS / IQ4_NL only). `verify_route_seconds` (bytes at 0.93 of DRAM and counted warp instructions at
0.6 of the issue rate, combined as sqrt(tb^2 + ti^2), plus 1.5 us a launch) was never used and is
removed; it and its instruction counts are in the history before that removal.

- Variants: pick the cheaper of the vector kernel and the register MMA by that price / the band rule.
- The price of the vector kernel holds (RTX 4070 Ti, Q6_K 3840x15360, T = 5: 117 us predicted,
  119 measured). The register MMA's price is its best one-tile schedule (w1x4 / w1x8 / w1x16), but
  heuristic_rmma's schedule is what runs: scored against it (T = 2..4, 889 calls where master takes
  the vector kernel, six boards) the priced pick moved 556 calls for a geomean time over master's of
  1.0001, with regressions to 1.55x the time (4070 Ti IQ1_M 4096x4096 T = 3: 13.0 -> 20.1 us on w1x8). The hard50 gains
  on the 5070 Ti / 5090 / 3060 (+5..9 % dflash:3 and mtp:3, Qwen3.5-9B) did not carry to other shapes.
- The missing fact: the running schedule's DRAM efficiency. Q6_K 3840x15360 T = 5 on the 4070 Ti
  streams 57 / 66 / 77 % of DRAM on w1x4 / w1x8 / w1x16 at 16 warps per SM each, 4.2 KB of loads in
  flight per warp in every schedule (13x the bytes in flight that
  DRAM bandwidth x latency / SMs asks): not latency. Study open: DRAM row locality
  (bytes per row activation from each schedule's K interleave) and wave quantization.
- The Gemma 4 12B MTP round's excess on the 4070 Ti (+1.0..1.3 ms of a 21.07 ms round) is this: its Q6_K down
  projection on w1x8 (149 us, 96 us of bytes; the vector kernel 119, w1x16 121). It waits for that fact
  (no dense-tuner stopgap: 55).

## 59. Vector kernel: loads in flight per warp is the fact, source-level hints do not hold it (29.10)

**Decision.** No change to the vector kernel now: neither hints nor a source-level load() /
convert() split hold loads in flight (kern/vec-prefetch keeps attempts 1-2, kern/vec-raw-split
attempt 3, for reference).

- The fact: RTX 5070 Ti, Q4_K 4096x4096, T = 2..8 vector 14.6 / 15.2 / 21.0 / 18.2 / 16.7 / 23.0 /
  26.1 us (repeats within 0.5 %); registers -> CTAs per SM -> rounds does not order them (T = 6, 5
  CTAs per SM and two rounds, is the fastest from T = 4 on; a rounds term fitted to 3204 calls gains nothing), the
  stalls are long-scoreboard (77-85 %), and the slice loop's SASS issues 2 / 1 / 2 / 2 / 5 / 2 / 3
  global loads before the first IDP: the instance the compiler batched most is the fast one.
- Attempt 1, the next step's slices fetched into registers before this step's products: geomean
  time over master's 1.043 (5070 Ti) and 1.096 (3060), instances 0.62..1.50.
- Attempt 2, the next step's codes prefetched to L2 (`prefetch.global.L2`, no registers): geomean time
  over master's 1.010 on the 5070 Ti, instances 0.68..1.44 (IQ2_S T = 4 22.9 -> 16.1 us, Q5_K T = 8 24.6 -> 35.3).
- Both re-roll the compiler's per-instance schedule rather than fix it.
- Attempt 3, the loads batched in source (kern/vec-raw-split, 29.10): every decoder split into `load()`
  (all of a slice's global loads, written together) and `convert()` (none), the kernel loading slice
  it + 1 before slice it's products. Output byte-identical. Geomean time over master's 0.99 on the
  RTX 5070 Ti (instances 0.67..1.52), 0.99 on the RTX 5090 (0.72..1.29), 1.01 on the RTX 4090
  (0.85..1.20) and 1.00 on the RTX 2080 Ti (0.80..1.24): the same re-roll. Measured with `ninferno_r8_schedule_bench --shapes
  tools/fits/data/vec/raw_split.shapes --tokens 2,3,4,5,6,7,8 --samples 7 --launches 30 --rmma 1`, the vector route's
  time at T = 2..8 on the 44 of the file's 46 shapes the vector kernel takes (each of the 18 ggml
  formats at 4096x4096 store and 12288x4096 SwiGLU, Q6_K add 3840x15360 / 5120x17408 / 4096x12288 /
  2048x6144 / 4096x4096, Q4_K add 3840x15360 / 5120x17408, Q5_K add 5120x17408): 308 instances,
  master and branch builds interleaved twice, the median of each instance's two runs.
  ptxas still places the loads: Q4_K's runtime-K slice loop issued 1..8 loads before its first
  IDP against master's 1..5, and the instances that gained loads ahead were the faster ones (T = 7,
  8 loads ahead against 2, Q4_K add 3840x15360 -28 %; T = 4, 1 against 2, +32 %). Source order
  does not hold them either. Untried: loads fixed in PTX / inline asm, or more warps per SM.
- A trap on the way: a raw slice that kept the 12 Q4_K / Q5_K scale bytes as a register array,
  indexed by the lane's sub-block at run time, put the whole slice in local memory (96-112 bytes of
  stack per thread on sm_120, Q4_K 53 % slower than master). The raw slice keeps only the bytes it
  uses, loaded by index from memory; check `cuobjdump -res-usage` STACK before timing a kernel
  change.

## 60. Decode speed from the bytes and the kernels of a step; a generation's one card prices only its own boards (28.10)

The dense decode estimate (src/product/choice, PR #184) had one fitted term, kDenseDecode's share of
the int8 peak. It is replaced by measured per-generation efficiencies of the kernels a step runs. A
step of C rows takes:

    t(C) = W / (eta_rows(C, class) * BW) + C * row_bytes / (eta_dram * BW) + N_gemv * t_gemv + N_small(C) * t_small

- W: the weights the step reads. The input table, the MTP layers and the own drafter are left out.
- N_gemv and N_small: the kernels the family's graph launches a step (nsys, a fact of the graph:
  `kDecodeLaunches`). They are the same on every card:
  - Qwen3.5-9B Q4_K_M: 145 + 167 (9.75 a layer);
  - Q8_0: 177 + 191 (11.5 a layer);
  - Gemma 4 12B: 213 + 249 (9.6 a layer).

  The output head, the gather, the final norm and the sampling run once a step. They do not scale
  with another size's layers.
- t_gemv and t_small (`kKernelCost`): the census's measured residual, a kernel's time beyond its
  bytes. Where the census explains it:
  - Ada's plain R8: 1.5 us launch plus the 0.29 us graph gap;
  - Blackwell: PDL hides the plain projections' launch (0.2 us median).
- eta_rows: the share of DRAM a weight class's routes reach, by generation:
  - K-quants: vec at 2-4 rows, rmma/MMQ at 5-8;
  - Q8: R8 at every width.

`fit_decode.py` derives every row from two fixtures: `decode_measured.json` and `decode_census.json`.

**IQ4 (IQ4_XS, IQ4_NL) is its own class**, measured on two Ada cards (RTX 4060 Ti, 4070 Ti, 29.10):
its graph launches 161 + 167 kernels a step (R8 IQ4 GEMVs), and its rows are 0.927 / 0.885 / 0.773 at
2 / 4 / 8 rows. At one row (kDramEta and Ada's kernel cost, not fitted on it) it comes within 1.6 %.

**A weight class without a census** (`WeightClass::Other`: other IQ*, Q4_0/1, Q2_K/Q3_K, FP4)
takes the K-quant rows, marked transferred. It does not win by worth while a measured class is in
the tier (even one that does not fit); then the rule's pick stands.

**The tie band between quantizations** is the model's measured error on the generation:
`kDecodePredictionError`, rms of ln(estimate/measured), Ada 2.8 %, recomputed by the test.
- The error is in-sample. Out of the fixture, Q5_K_M, UD-Q5_K_XL, Q6_K, IQ4_NL and UD-Q4_K_XL come
  within 2.1 %.
- Only Ada's row is read, because only Ada has a reference card.
- Inside the band the lower KLD wins: a speed difference smaller than the estimate's error is no
  argument against accuracy.

**One-card rows** (Turing 2080 Ti, Ampere 3060) stay:
- They price only their own boards and are marked transferred.
- No decision reads them: the choice prices on the reference card (Ada only).
- A second card of the generation in the census and the decode campaign removes the mark: any TU10x
  for Turing, a second GA10x (RTX 3070/3080/3090, A4000/A5000) for Ampere.
- The 3060 census (29.10) gives t_gemv 4.55 us and t_small 2.61 us, and 1.8 % rms on its 12 points
  (up to +18 % on Ada's rows).
- Volta takes Turing's rows, transferred (decode: its own rows since DECISIONS 72).

**The defaults this changes against master 8bbf2e72.** Ada; plan without load, 7 models x 3 cards
x {default, 4 streams, 128K}. The measurements are on the RTX 4060 Ti:
- speed: plain decode per stream at 1 / 4 streams;
- KLD: `--quick` against a fresh Q8_0 reference that gives Q4_K_M 0.0192, as kQuantKld has it.

| model, ask | master | this PR | why |
|---|---|---|---|
| Qwen3.5-9B, 128K | Q4_1 | Q4_K_M | Q4_1 is unmeasured (Other) |
| Qwen3.5-9B-MTP, 128K | Q4_0 mtp:3 | Q4_K_S mtp:4 | Q4_0 is unmeasured (Other) |
| Qwen3.5-9B / -MTP, 4 streams | UD-Q4_K_XL nvfp4 | Q4_K_S k8v4 / IQ4_NL k8v4 | worth with the measured KLDs and IQ4 rows |
| Qwen3.5-9B-MTP, default | UD-Q4_K_XL int8 mtp:3 (40,640) | Q5_K_S nvfp4 mtp:5 (34,176) | worth with the measured KLDs, plus the one-stream plan fix below |

The measured numbers behind those rows (KLD on the RTX 4060 Ti and 4070 Ti, each against its own
Q8_0 reference under the exact route: the same file gives the same KLD to six digits on both):

| quant | KLD (curve before) | 1 / 4 streams, tok/s |
|---|---|---|
| Q4_1 | 0.0242 | 50.5 / 45.9 |
| Q4_K_M | 0.0192 | 51.1 / 45.7 |
| Q4_0 | 0.0509 | 54.4 / 49.3 |
| Q4_K_S | 0.0225 (0.028) | 54.0 / 47.9 |
| IQ4_NL | 0.0287 | 53.2 / 47.9 |
| UD-Q4_K_XL | 0.0183 (0.0160) | 48.5 / 43.6 |
| Q5_K_S | 0.0110 (about 0.013) | 46.4 / 41.7 |

**The default row** goes from an estimated 98 to 113 tok/s.
- Measured on essays at one stream: UD-Q4_K_XL mtp:3 71 tok/s, Q5_K_S mtp:5 62. The worth still
  favours Q5_K_S: ln(71/62) = 0.14 < 25 x 0.0073 = 0.18.
- The one-stream plan fix: a one-stream pick by worth was scored at the target context with its
  drafter, then launched at the longest context that fits. On 8 GB that context drops the drafter
  (Q5_K_S plain, 46 tok/s). The launch now keeps the scored context where the drafter returns there.

**Qwen3.8-27B on the 4090** changes too:
- 128K: UD-Q4_K_XL to UD-Q5_K_S;
- 4 streams: UD-Q4_K_XL to UD-Q4_K_M.

Both follow from the measured KLD points moving the curve. They are not measured on 27B: the 4090
stand's disk has 4.7 GB free.

IQ4_XS on the 4060 Ti is a measured class now: plain 55.0 / 49.4 tok/s, KLD 0.0286, and dflash:7 on
essays 85.8 tok/s.

## 61. The decode K split of one-tile calls: the ring fact holds, the last round's cost is open (29.10, open, measured)

**Rule now (`rmma_k_split_fit`).** A one-tile store / add call of more CTAs than SMs (T <= 8) keeps
its K split where the CTA's longest warp walks more K steps than its two-step load ring holds
(steps / warps rounded up, at least three; a step is four decoder runs, `rmma_k_step`: 32 values
for BF16 / Q8, 64 for FP8 / NVFP4 / the 16-value groupwise runs, 128 for the 32-value decoders);
an eight-warp split that breaks it takes four warps where four keep it and the grid fills their
CTA slots (CTAs x 4 >= 16 x SMs), else it stands. The split's one-tile store / add kernels (one
warp along M) are capped at 128 registers a thread (`kRmmaMinBlocks`), so `w` K warps hold 16 / w
CTAs a SM as a fact (ptxas gave Q2_K w1x4 146-152 registers and Q5_K w1x4 129 on sm_120 before the
cap; capped, no rmma kernel gains stack or local memory on sm_75 / sm_89 / sm_120 — the cap first
reached the two-warp-M U4Zp w2x2 too, 159 registers to 128 and 16 bytes of stack on sm_75, and was
narrowed to one warp along M).

**Verified.** Q4_K K = 4096 on sixteen warps (two steps each): 57-70 % of DRAM peak on five lab
boards against 71-74 % for the best split. Q6_K 4096x2560 on eight warps (three steps for half the
warps) against four: RTX 4070 Ti 19.6 against 21.1 us, RTX 3060 32.4 against 32.9 (the shortest
warp's count would have taken four). Against it: the RTX 5070 Ti and RTX 2080 Ti ran four warps
faster on the same shape (10.1 against 11.3 us; 22.5 against 23.9), so at K = 2560 the rounded-up
count keeps master's eight warps without the boards agreeing on it (two each way).

**Open: what a grid's partly filled last round costs.** Pricing it by its empty slots (the fill
CTAs / (slots x rounds), the better fill winning) was wrong on two of four boards and right on
two, measured with `ninferno_r8_schedule_bench` against master 8e7db18c:
- wrong: RTX 4090 Q6_K 3840x15360 add, four warps in one half-filled round 65.3 us, eight warps
  in a full round 79.0 (x1.21); RTX 3060 Q4_K 4096x2560 / 4096x3072 store, eight warps 4-10 %
  slower although they fill more;
- right: RTX 4070 Ti Q4_K 4096x3072 / 5120x5120 store, eight warps 5-8 % faster; RTX 5070 Ti Q4_K
  5120x5120 store and Q5_K 5120x17408 add, eight warps 6-12 % faster; RTX 2080 Ti Q4_K / Q5_K
  5120x17408 add, eight warps 19 % faster (135.3 -> 109.5 us, 161.0 -> 130.8).
The light K-quants' four-warp start (`light_ggml_step`, measured on one board, the RTX 5080) is
itself what these rows question: eight warps won on four of five boards past two CTAs a SM.
The slot model predicted 17-25 % where the boards showed -10..+8 %: a round with fewer resident
warps is slow only below the warps that keep DRAM busy, which depends on the bytes each warp has
in flight (its ring) and the DRAM latency under load. That latency is not a fact we hold; until it
is, the tail stays out of the rule (no fitted band).

**K = 1024: the ring fact alone was wrong on the boards it moved (29.10, measured).** Against master
the rule above changed one shape on every golden board with more CTAs than SMs: 2048x1024 groupwise
Q4 / Q5 / Q6, FP8 and NVFP4 store / add (128 CTAs, 16 steps of 64 values), eight warps (two steps
each, the ring never refills) to four. Four against eight, every rmma one-tile route timed at
T = 1..8, three repeats (`ninferno_r8_schedule_bench`):
- RTX 5070 Ti (70 SMs, 1.8 CTAs a SM): four warps 20-37 % slower (Q4 x1.20, Q5 x1.22, Q6 x1.37);
- RTX 5090 (170, 0.75): 18-38 % slower; RTX 4070 Ti (60, 2.1): within 3 % (Q6 3.5 % slower);
- RTX 2080 Ti (68, 1.9): mixed, NVFP4 8 % slower, Q4 within 1 %, Q5 2 % and Q6 6 % faster;
- RTX 4060 Ti (34, 3.8): four warps 2-16 % faster (Q4 x0.98, Q5 x0.90, Q6 x0.93, NVFP4 x0.84).
With the 128-register cap a SM holds two eight-warp CTAs or four four-warp ones, so on a grid of
fewer than four CTAs a SM the split halves the warps a SM holds, and the loads in flight with them;
the refilled ring does not buy that back. The rule now takes fewer warps only where the grid fills
their slots (CTAs x warps >= 16 x SMs), which moves no golden board's pick (the 4060 Ti, at 3.8,
stays on eight and leaves its 2-16 % there). What a nearly full grid gains from the refilled ring
is the same open question as the tail above.

## 62. A prefill request's fixed cost is the prompt's split passes, not a per-card constant (29.10, open, measured)

**What the kits showed.** The user kits on master ac3a9859 (prompt 2048, chunk 1024) measured the
prefill under the product's estimate on every lab board but the GV100: Qwen3.5 9B Q4_K_M x0.79
(RTX 2080 Ti) .. x0.96 (RTX 5070 Ti), Gemma 4 12B Q4_K_M x0.72 .. x0.89, Gemma always 5-9 % below
Qwen on the same board.

**Why the estimate is high.** `fit_prefill.py` fits a fixed time `c0` per card next to the linears'
and the attention's rates and the product leaves `c0` out. The fitted `c0` is not a fact: 189 ms on
the RTX 2080 Ti and 144 ms on the RTX 3060, where the 2080 Ti kit's server log shows one rate from
1.7K to 8K tokens (2.44k .. 2.51k tok/s). With `c0` dropped from the fit the attention's share of
the BF16 peak comes out above 1 (Ada 1.09, gb20x 1.40): the fit form misses a term.

**The missing fact (server nsys, RTX 4070 Ti, the kit's flags; prompts of 962 / 1912 / 2862 tokens).**
The server's `prompt_ms` equals the request's GPU window within 2.5 ms, so the request is GPU-bound.
Against the prompt length it is a line: Qwen 9B 5880 tok/s plus 25 ms, Gemma 12B 3496 tok/s plus
16 ms; the same requests give Qwen 12.5k tok/s plus about 30 ms on the RTX 4090 and 7.1k plus
about 17 ms on the RTX 5070 Ti (Gemma's shortest request varies by 50 % between repeats there).
The intercept is whole-model passes over a few tokens each:
- Qwen 9B: the prefill splits at the generation prompt's execution boundaries
  (`inspect_prompt_layout`: the assistant turn's begin and its body's begin; the boundary after the
  reasoning open falls inside the `"

"` token with thinking off and is dropped), so after the
  prompt's chunks two more calls run: `<|im_start|>assistant
` (T = 3) and the empty reasoning block
  (T = 4). Each reads every weight
  (`vec_kernel` per linear: 20 ms of the 25), and each boundary copies the GDN states to the host
  (24 x 1 MiB, about 2 ms a boundary).
- Gemma 4 12B: after the prompt's chunks, a host pause of about 21 ms and one call of about 50
  tokens (25 ms, `mul_mat_q` on 60 CTAs: a weight read): about 45 ms a request in the timeline, 8 %
  of a 2048-token prefill on the 4070 Ti, which is the gap between Gemma and Qwen above. The line's
  16 ms intercept understates it: the 963-token request took 291 and 353 ms in its two repeats.
  The pause is the boundary's checkpoint: 161 device-to-host copies, 340.6 MB of the sliding layers'
  KV rings, at about 17 GB/s, the stream waiting on them (PCIe 3 on the RTX 2080 Ti's host halves
  that rate).
Kernels only (the difference of two prompts, warm-up and the split passes cancelling) the
product's linear and attention terms land within 1 % on the 4070 Ti for both models (Qwen 6142
measured against 6204, Gemma 3911 against 3908). For Gemma that total hides two errors that cancel:
its attention runs below its share (51.5 ms over 1900 tokens against 37.4 at
`kPrefillAttentionEta`, about 2 % of the request) and its linears about as much above theirs.

**Not the cause.** The prefill route: `ninferno_r8_schedule_bench --tokens 512,1024,2048` with the
W4A8 tiles and ggml's matrix kernel offered (bench/route-bench-w4a8) puts ggml's kernel 4-20 %
ahead of the best W4A8 tile on the RTX 5090 and the RTX 4090 for every 9B shape but one, where
`kMmqPrefillPays` sends them. That one picks the W4A8 tile on the 4090 at T = 1024 (Q4_K store
4096 x 4096: the W4A8 tile 171 us against ggml's 153), about 1 % of a prefill.

**Open.**
1. The product's prefill: a request's split passes as a term (passes x the weights over the DRAM
   rate, plus the boundary copies), the count read from the chat template's execution boundaries
   after the last message, and `fit_prefill.py` refit with that term in place of `c0`.
2. The engine: the split passes are there so that a restored checkpoint and a cold prefill sum the
   GDN recurrence alike. Each costs one decode step's weight read; on a short prompt two of them are
   a large share of the time to the first token. A pass that reads the weights once for the tail's
   few tokens whatever its boundaries, or the boundary states taken from the chunk that crosses them,
   would keep the restore exact without the extra reads. **Done (24.12): DECISIONS 129.**
3. Gemma's ring checkpoint stalls the stream for the whole copy. The capture takes
   `CaptureStatePlacement::HostSnapshot` (qwen3_5/program/transactions/capture.cpp,
   `capture_prefers_device`) because no Device state image is free: a run of distinct requests
   leaves the cached images holding earlier requests' checkpoints, and the policy counts only free
   images, not ones it could evict. The continuing request then writes the very replica being
   copied, so it waits for the 340 MB to reach the host. A Device fork into an evictable image
   (a copy at the DRAM rate, under 1 ms, released to the host in the background) or only the ring's
   filled rows for a prompt shorter than the window would take it off the request; which
   checkpoint to evict is the cache policy's call.

**Item 1 done (30.10).** `ModelFacts::prompt_tail_calls` is read at start from the artifact's own
frontend (`runtime::prompt_tail_calls`: the execution boundaries a one-message prompt's tail
carries, the same at two prompt lengths); the choice prices each as one decode step of the
candidate without its drafter, in the prefill rate and in a task's time, and its line says
`prefill (3 tail calls)`. The calls of the RTX 4070 Ti profiles (the embedding's grid gives each
call's tokens; 962 / 1912 / 2862-token requests):
- Qwen 9B: 896 | 59 | 3 | 4, 1024 + 832 | 49 | 3 | 4, 1024 + 1024 + 768 | 39 | 3 | 4.
- Gemma 12B (2863 tokens): 1024 + 1024 + 768 | 40 | 3 | 3 | 1.

The last two (Qwen) or three (Gemma) are the generation prompt's: Qwen 3.5 counts 2 with thinking
on or off (`<|im_start|>assistant\n` and the reasoning block; the boundary after `<think>\n` falls
at the end or inside a token), Gemma 4 counts 3 (its template renders an empty thought channel when
thinking is off, its default: `<|turn>model\n`, `<|channel>thought\n`, `<channel|>`). The call
before them is the cache's: the automatic shared prefix at the last message's end (the frontend's
EngineObserved candidate, OpenAI's default automatic boundary) is captured at the 64-token grid
point below it (`neutral_frontier.h`: a capture off the grid would change the bytes after it), so
the prompt's last chunk stops there and the 17 .. 80 tokens to the message's end are a call of
their own, a weight read like the tail's (24 ms for Qwen 9B, 26 ms for Gemma 12B with its ring
checkpoint's pause before it, item 3). The count adds it where a probe's opportunity is off the
grid: Qwen 3.5 3, Gemma 4 4. The UI does not link the engine, so it prices none: its estimate of a
request is short of the server's by those calls (10 .. 60 ms), and a near tie between candidates can
fall the other way there (a later step: the count written into the artifact at conversion, where
the UI reads its facts). Clean server sweeps (`prompt_ms` at 962 .. 7612 tokens, three repeats, the
kit's flags) against two weight reads over the DRAM rate:

| card | model | slope tok/s | intercept ms | 2 x weights / DRAM ms |
|---|---|---|---|---|
| RTX 2080 Ti | Qwen 9B Q4_K_M | 2583 | 24 | 18 |
| RTX 3060 | Qwen 9B Q4_K_M | 2110 | 46 | 32 |
| RTX 4070 Ti | Qwen 9B Q4_K_M | 5973 | 33 | 23 |
| RTX 4060 Ti | Qwen 27B Q4_K_XL | 1081 | 123 | 104 |
| RTX 5070 Ti | Qwen 27B Q4_K_XL | 2195 | 59 | 34 |
| RTX 5090 | Qwen 27B Q4_K_XL | 4906 | 35 | 17 |
| RTX 2080 Ti | Gemma 12B Q4_K_M | 1389 | 41 | 23 |
| RTX 3060 | Gemma 12B Q4_K_M | 1246 | 77 | 39 |
| RTX 4090 | Qwen 35B-A3B Q4_K_M | 20906 | 27 | (MoE: active share) |
| RTX 5090 | Qwen 35B-A3B Q4_K_M | 25362 | 16 | (MoE: active share) |
| RTX 5090 | gpt-oss 20B MXFP4 | 29882 | 7 | |

The two reads are the floor of every dense intercept; the rest (1.2 .. 2.1 x) is the small GEMMs'
and the matrix kernels' partial waves at T = 3 and 4 (item 2 removes both). The GV100's Qwen
intercept (113 ms against 13) is under a server profile.

`fit_prefill.py` now takes the tail as that fact instead of a fitted `c0` (its rows ran with `--no-prefix-reuse`: Qwen 2 calls, Gemma 3). The attention's share
becomes physical on Ada (0.75) and ga10x (0.71); not on gb20x (1.07), where the RTX 5090 runs 4 ..
14 % below the fit on the dense models and the RTX 5070 Ti 3 .. 8 % above it: one card size's
partial waves at chunk 1024 (170 SMs against 70) that one rate per generation cannot hold. On Turing
and Volta one attention share cannot hold Gemma and Qwen together (GV100 Gemma 12B 1476 tok/s at
1.9K tokens and 738 at 21K, Qwen 9B 2950 and 2864): Gemma's 256- and 512-wide heads on the pre-Ampere
attention path are the missing fact. The product's constants stay as they are until those two facts
are in; the refit is the diagnosis.

**The big boards' shortfall is not the tiles' waves (30.10, predicted against measured).** The
partial-wave reading above does not hold for the RTX 5090. After DECISIONS 63 the user kits measure the 2048-token prefill at x0.97 of the estimate on the RTX 5070 Ti
(Qwen 9B and Gemma 12B) but x0.85 / x0.81 on the RTX 5090 and x0.91 / x0.83 on the RTX 4090. The
first prediction was the W4A8 producer-warp tile's partial waves (one CTA a SM, ceil(N / tile rows) x
ceil(T / 128) tiles: the 5070 Ti's 70 SMs fill them to 0.91 .. 0.99, the 5090's 170 to 0.75 .. 0.90).
It does not hold, for three measured reasons:

- The 5090 does not run that tile. Under the route profile (`NINFERNO_BENCH_PREFILL_ROUTES=1`) its
  Q4_K A8 linears, like Ada's, sm_86 Ampere's and Turing's (not the A100's), take ggml's MMQ (`kMmqPrefillPays`); only the
  5070 Ti (and the 5060 Ti) prefill on the tiles.
- Where the tile runs it costs the same per wave: ~104k SM cycles a wave at K = 4096 on the 5070 Ti
  and the 5090 alike (`linear_route_sweep_bench --w4a8-schedules`); a 5090 wave is slower only in the
  bench's long loops, where the power limit holds the clock at 2.45 GHz. The kits' windows run above
  boost (their `sm_clock_mhz`: the kit's clocks, user-measurement-kit.md).
- Against MMQ the tiles lose on the big boards: every board on the tiles (`exp/mmq-prefill-off-all`,
  A/B/A at 312 .. 22K tokens, Qwen 9B and Gemma 12B Q4_K_M) is 3 .. 8 % slower on the 5090,
  8 .. 13 % on the 4090, 9 .. 11 % on the RTX 4070 Ti, 6 .. 8 % on the RTX 4060 Ti, 2 .. 5 % on
  the RTX 3060 and 7 .. 15 % on the RTX 2080 Ti. The gate stays as it is.

MMQ's side kernels are not the gap either. Under PDL (sm_90 on) a dependent kernel starts early and
waits, so nsys's kernel durations overstate it: their sum puts the stream-K fixup, the epilogue
(FP32 plane to BF16) and the Q8_1 quantization at 17 % of the 5090's Qwen 9B prefill, but the time
they add to the union of the kernels' intervals is 9.7 % (fixup 4.4, quantize 2.9, epilogue 2.4),
against 7.9 % on the 4090 (no PDL: the durations are exact). The main kernel takes 0.805 of the 4090's
time where the SMs times the boost clocks predict 0.723 (the same int8 rate a SM and clock), and 468 of its 480 Q4_K calls run stream-K with a fixup, against 140 on the 4090 (ggml's
rule: whole waves only at 90 % wave efficiency). Stream-K is not the loss: whole waves instead
(`exp/mmq-no-streamk`, A/B/A) are 11 .. 15 % slower on the 5090 (Qwen 9B; Gemma 12B 7 .. 12 %), 7 %
on the 4070 Ti (Qwen; Gemma 1.5 %) and even on the 4060 Ti and the 3060. What the 5090 loses
depends on the shape: one Q4_K call at 2048 tokens (route sweep bench, prefill profile) takes 0.71
.. 0.74 of the 4090's time on the large matrices (15360x3840, 3840x15360) but 0.87 .. 0.90 on the
small ones (4096x4096, 3840x3840, 8192x3840: 512 .. 1024 output tiles, three to six a SM), while
both boards' MMQ reaches 27 .. 31 % of the int8 tensor peak. The prefill estimate's rate per
generation does not see the shape: a Qwen 9B or Gemma 12B layer is mostly small matrices for 170
SMs. The nsys ratio above (0.805) mixed both and the profile's clocks, which were not recorded.

**Volta's own prefill rows (30.10, predicted against measured).** The Quadro GV100's kits measured
its 2048-token prefill at x1.28 (Qwen 9B) and x1.21 (Gemma 12B) of the estimate: Volta had no row
and took Turing's (`prefill_stand_in`: the same 1536 BF16 rate a SM), but Turing's int8 row is
ggml's MMQ on the int8 MMA, which Volta does not have. Volta's prefill linears dequantize each
chunk's weights to FP16 (`decode_rows_kernel`, 17 % of the step) and multiply on the HMMA tiles
(CUTLASS sm70: 0.70 of the m8n8k4 rate at the 1.28 GHz the board holds at its power limit). Its
census (server nsys, master 59933708, prompts of 962 .. 2862 tokens twice; kernel time without the
attention kernels and the tail calls) gives the linears 0.235 (Qwen) and 0.261 (Gemma) of
`peak(Int8)` at the board's 1627 MHz boost, and the attention 0.139 (Qwen's sm70_d256 kernels) and
0.097 (Gemma's m8n8k4 kernel). The rows: 0.248 and 0.100 (Gemma's: the attention is 8 % of its
prefill against Qwen's 2 %). Predicted at 2048 tokens: Qwen 2977 tok/s against 3002 measured
(x1.01), Gemma 1825 against 1807 (x0.99). One card: transferred.

The same census shows item 3 three times larger on a PCIe 3 host: each Gemma request waits twice
on about 670 MB of copies to the host (52 and 80 ms on the GV100, 6 % of a 2048-token prefill
each; twice the 340 MB the RTX 4070 Ti's profile copied, the KV storage the GV100's plan took not
yet broken down), against 19 ms on the RTX 4090 and 7 ms on the RTX 5090 (340 MB at 17 and 48
GB/s: the intercepts' excess over the tail calls on those boards).

**Item 3, the bytes (30.10, predicted against measured).** The pause is the copy, and half of it
was dead rows: a sliding ring holds window + chunk - 1 rows (Gemma 4 12B: 1024 + 1023), while a
call from a checkpoint's frontier reads keys from frontier - window + 1 on (the Gemma kernels stage
no key below a row's window and zero-fill what they skip). A checkpoint's Host transfers now move
only its last `window` positions' rows (`StateImageStore` records the frontier at freeze;
`StateImageDevicePool::copy_to_host` / `copy_from_host`), 1024 of 2047: half the bytes, so half the
pause. Predicted on the RTX 4090 (six distinct 1721-token prompts, the default pool, from the third
request on): 307 - 27 = 280 ms; measured 280-281 (master 306-309; with 16 cached Device states, no
Host copy at all, 250-255). RTX 4060 Ti: 907-916 against 936-940. What remains is the other half,
a Device fork's call: the policy's, not the bytes'.

## 63. OpenAI's automatic cache boundary is taken at the closed turn's end (30.10, measured)

**What the profiles showed.** Every chat request on the RTX 4070 Ti ran one whole-model call more
than the prompt's chunks and the generation prompt's tail (DECISIONS 62): the embedding's grid gives
Qwen 9B's calls as 896 | 59 | 3 | 4 for 962 tokens, 1024 + 832 | 49 | 3 | 4 for 1912, and
1024 + 1024 + 768 | 39 | 3 | 4 for 2862; Gemma 12B the same with 40 tokens. The 39 .. 59-token call
costs 24 ms (Qwen) and 26 ms (Gemma, its ring checkpoint's copy waiting before it), two decode
steps' time for a weight read and a few tokens; on the GV100 the same call ran on the FMA tile
(125 ms).

**Why.** `ninferno-serve` gives an OpenAI chat request a shared-prefix candidate after the last
message's last part (`openai_common.cpp`, its default automatic boundary). That point lies inside
the turn, before `<|im_end|>`, off every execution frontier, so the program moves the capture down
to the 64-token grid point below it (`neutral_frontier.h`: a capture elsewhere would change the
bytes after it), and the last chunk stops there; the tokens up to the turn's end are a call of
their own.

**The change.** A boundary after a message's last part (a message without tool calls) resolves to
the closed turn's end (`message_boundaries`: the layout's closed block, or a rendered prefix), as a
message boundary does. Before the generation prompt or an assistant turn the turn's end is where
the next turn opens, an execution frontier of the prompt (`prompt_layout.cpp`), so the capture
needs no split; for the last message it is the turn closure checkpoint's frontier, and the shared
candidate and the private capture become one group where the cache takes both
(`select_shared_captures`). Where the turn's end is no execution frontier (a tool result followed
by another tool turn, an assistant turn followed by a user one) the planner moves it down to the
grid as before, from a point at or above the old one. A
continuation of the conversation renders the turn closed the same way, so it matches the prefix as
before; a sibling prompt that differs only after the content and before the close could not have
followed the same messages.

**Measured** (`prompt_ms` of the server at 312 .. 7612 tokens, three repeats, the kit's flags; slope
and intercept over 962 .. 7612, the best of three at about 960 tokens):

| card | model | master: tok/s + ms | this: tok/s + ms | 960 tokens, ms |
|---|---|---|---|---|
| RTX 4090 | Qwen 9B Q4_K_M | 12282 + 29.1 | 12339 + 17.1 | 107.1 -> 92.9 |
| RTX 4090 | Gemma 12B Q4_K_M | 7458 + 91.9 | 7383 + 60.1 | 216.8 -> 177.0 |
| RTX 5070 Ti | Qwen 9B Q4_K_M | 7209 + 19.9 | 7182 + 10.9 | 153.2 -> 148.8 |
| RTX 5070 Ti | Gemma 12B Q4_K_M | 4400 + 34.3 | 4364 + 12.8 | 243.7 -> 244.3 |

The intercept falls by the one call on every row; the rate is the same within 1 %.

**Checked.** `ninferno_qwen3_5_frontend_test`: the boundary after the last part lands on the turn
closure's frontier, one between parts stays at its part's end. `ninferno_qwen3_5_prefix_real_test`
(Qwen3.5 9B MTP Q4_K_M, RTX 5070 Ti): every restore case byte-exact against its cold prefill. The prefill tail count (`prompt_tail.cpp`,
DECISIONS 62) reads where the program places the capture, so it drops the call without a change.

## 64. Served speculation = the tune's round cost × the requests' acceptance; acceptance is the model's and the text's, not the card's (30.10, measured)

**Question.** The plan's speculation gain is above the gain measured on the hard question set
(hard50, `--spec auto`, one request at a time) on every card. Is the round cost model wrong
(DECISIONS 53), or is the text different?

**Prediction.** A served round costs what the tune measured (same kernels, same depth), and plain
decode costs what the tune measured; only the tokens a round keeps depend on the text. So
gain on hard50 = tune plain ms/token × hard50 tokens per round / tune ms per round, with hard50's
tokens per round one number per model for every card (greedy decoding, same drafter).

**Measured** (hard50 with the #244 registry, 30.10; tokens per round from the server's per-request
`accepted` counts; the prediction uses the mean of the cards, 4.758 Qwen, 4.360 Gemma, except GV100
Gemma which served mtp:3 by the thinking flag):

| card | model, served | tokens/round: corpus math, hard50 | ms/round: tune, hard50 | gain: predicted, measured |
|---|---|---|---|---|
| RTX 5090 | Qwen 9B Q4_K_M, dflash:7+head | 5.51, 4.71 | 6.40, 6.27 | ×2.79, ×2.81 |
| RTX 4090 | Qwen 9B Q4_K_M, dflash:7+head | 5.41, 4.74 | 9.68, 9.67 | ×3.01, ×2.99 |
| RTX 5070 Ti | Qwen 9B Q4_K_M, dflash:7+head | 5.46, 4.75 | 10.77, 10.66 | ×2.97, ×2.97 |
| RTX 2080 Ti | Qwen 9B Q4_K_M, dflash:7+head | 5.39, 4.81 | 19.23, 19.18 | ×2.65, ×2.65 |
| GV100 | Qwen 9B Q4_K_M, dflash:7 | 5.34, 4.77 | 22.83, 20.89 | ×2.49, ×2.43 |
| RTX 5090 | Gemma 12B Q4_K_M, mtp:5 | 4.87, 4.34 | 7.37, 7.63 | ×3.12, ×3.06 |
| RTX 4090 | Gemma 12B Q4_K_M, mtp:5 | 4.97, 4.35 | 11.69, 11.85 | ×3.21, ×3.21 |
| RTX 5070 Ti | Gemma 12B Q4_K_M, mtp:5 | 4.97, 4.29 | 13.16, 13.35 | ×3.13, ×3.09 |
| RTX 2080 Ti | Gemma 12B Q4_K_M, mtp:5 | 4.97, 4.46 | 24.93, 27.39 | ×2.66, ×2.60 |
| GV100 | Gemma 12B Q4_K_M, mtp:3 | 3.60, 3.37 | 22.24, 23.83 | ×2.35, ×2.33 |

Every gain within 2.5 % of the prediction. The served round costs the tune's round within 2 % on the
RTX 5090, 4090 and 5070 Ti and the 2080 Ti's Qwen; the 2080 Ti's Gemma (+9.9 %) and the GV100's rows
(-8.5 %, +7.1 %) move with the plain decode of the same run (clock; the GV100's older tune), and
their round over their plain step agrees with the tune's within 5 % (+4.6, +2.4, +0.7 %): the
prediction takes that ratio. hard50's tokens per round agree across cards within ±1.1 % (Qwen) and
±2.2 % (Gemma at mtp:5). The gap to the tune's math gain is the text: hard50's math keeps fewer tokens per
round than the tune corpus's math section, 11–15 % for Qwen at dflash:7(+head), 10–14 % for Gemma at
mtp:5 (6 % at the GV100's mtp:3); the gap to the plan is the same against the thinking section the
plan prices (below).

**Decision.** The round cost model stands; nothing is fitted. Acceptance is a property of the model,
the drafter and the text, so one card's measurement of a text transfers to every card. The plan
keeps pricing the tune corpus by the benchmark mix (DECISIONS 50); a mix of harder text is a new
corpus section measured once per model, not a per-card factor. The GV100 Gemma row is the mix at
work: by the thinking flag the non-thinking requests get mtp:3, the best on the corpus mix (prose
weighs 8 of 19), while math alone would take mtp:5 (predicted ×2.78 on hard50).

**What the plan shows.** A server started without a flag takes thinking on (`enable_thinking`
defaults to true), so the plan prices the served configuration on the corpus's thinking section:
on the RTX 4090 with the #244 registry Qwen 9B serves dflash:7+head fixed and the plan says 580 tok/s
(x3.54 of 163.7), Gemma 12B serves mtp:5 and the plan says 395 (x3.41 of 115.9); hard50 measured x2.99
and x3.21, its requests asking with thinking off (a fixed server serves both flags the same
configuration). Same configuration, same round cost: the difference is the text alone. The
corpus's thinking section keeps 5.57 tokens a round for Qwen (dflash:7+head) and 4.64 for Gemma
(mtp:5) against hard50's 4.74 and 4.35, so hard50's measured gains price the plan's text at
x2.99 x 5.57 / 4.74 = x3.51 and x3.21 x 4.64 / 4.35 = x3.42, within 1 % of the plan's x3.54 and x3.41.
An earlier reading of this gap as the plan pricing a configuration the server does not run was
wrong: the plan's and the server's choice come from the same `served_speculation`, and a pricing
of the served configuration (`config_gain`) equalled the pick's speedup on every profile checked.

## 65. An MoE's decode from facts: concurrent rows route apart (30.10, measured)

The MoE decode estimate had its own fit (`kMoeDecode`: a share of the int8 peak and two terms,
`kMoeExactFactor` for the exact route), apart from the dense model's facts (DECISIONS 60). It is
replaced by the same step:

    t(C) = (W_rest + R (1 - (1 - k/E)^C)) / (eta * BW) + C * row_bytes / (eta_dram * BW) + launches

- W_rest: the weights outside the routed banks (not the input table): the attention, the shared
  expert, the router, the output head. R: the routed banks as the GGUF stores them
  (`ffn_*_exps`, `routed_expert_bytes` of the plan facts).
- Concurrent rows are separate requests and route independently: a step reads the experts any of
  them routes to, 1 - (1 - k/E)^C of the banks, each expert at the C k / E-th of the rows it was
  picked for (its read at that many rows' rate). `kMoeRoutedShare` (0.30, DECISIONS 53) was
  fitted on the speculation round, whose rows are consecutive tokens of one text and route
  together; it stays there (`spec/round_cost.cpp`).
- Launches: the census of the family's graph (nsys, RTX 5070 Ti, one row): Qwen3.6-35B-A3B 311
  weight-reading + 267 small kernels a step, gpt-oss-20b 97 + 199; Gemma 4 26B-A4B (RTX 4090)
  181 + 219, its dense MLP beside the experts in each of 30 layers; at Ada's and Blackwell's
  `kKernelCost`.

**How a step is measured.** Two traps:
- The fixture's short-chat rows of 2-8 streams are wave aggregates (their prompts, ramp and
  stragglers in), not a step: the dense check never used them.
- Concurrent requests with the same text route the same experts (at temperature 0 they write
  the same tokens): eight copies of one story ran Qwen3.6 Q4_K_M on the RTX 4090 at 128.9 tok/s a
  stream, eight different tasks at 108.1, and the copies' step would read the routed banks at
  1056 GB/s, above the board's 1008.

The step rows (`"step": true` in `speed_measured.json`) are the server's own 5-second throughput
windows whose mean batch is exactly C, eight different tasks (code, math, translation, prose),
3000 tokens each, the median (`mbatch.sh`); at 1-8 rows they agree with the difference of 320- and
64-token waves within 3 % where both batch fully (on the 16 GB cards short waves of eight do not).

**The routed banks' share of the DRAM rate.** The census of Ada's step (RTX 4090, no PDL: kernel
times are the kernels' own) puts the routed kernels (`moe_gemm`, `moe_r8`) at 0.68 / 0.83 / 0.81
of the DRAM rate at 1 / 4 / 8 rows once their launches are off: the experts the rows route to are
many small reads, one or two rows each, not the dense GEMVs kRowsEta measures. Their share is a
measured row of its own (`kMoeRoutedEta`), derived like kRowsEta: the step rows less every other
term of the step, the mean over the generation's cards and quantizations
(`tools/fits/speed_model/fit_moe_decode.py`):

| generation | 2 rows | 4 rows | 8 rows | cards |
|---|---|---|---|---|
| Ada | 0.928 | 0.911 | 0.806 (4090 only) | RTX 4090, 4060 Ti |
| Blackwell | 0.918 | 0.740 | 0.634 | RTX 5070 Ti, 5090 |

Ada's are its K-quant rows within 0.035; Blackwell's are lower from four rows on (0.74 against the
K-quants' 0.80, 0.63 against 0.73).

**Predicted / measured** (tok/s a stream at C rows, Qwen3.6-35B-A3B, master kit build):

| card | quant | C: predicted / measured |
|---|---|---|
| RTX 4090 | UD-Q4_K_M | 1: 244 / 254, 2: 203 / 205, 4: 156 / 158, 8: 101 / 107 |
| RTX 4090 | UD-Q3_K_S | 1: 259 / 263, 2: 223 / 219, 4: 180 / 175, 8: 125 / 119 |
| RTX 5070 Ti | UD-IQ3_XXS | 1: 271 / 270, 2: 235 / 218, 4: 168 / 153, 6: 135 / 119 |
| RTX 5070 Ti | UD-Q3_K_S | 1: 241 / 245, 2: 209 / 207, 4: 149 / 150, 7: 108 / 106, 8: 99 / 98 |
| RTX 5090 | UD-Q3_K_S | 1: 375 / 383, 2: 334 / 348, 4: 252 / 265, 8: 176 / 177 |
| RTX 4060 Ti | UD-Q3_K_S | 1: 96 / 96, 2: 80 / 81, 4: 61 / 63, 7: 44 / 45 |
| RTX 4090 | Gemma 4 26B-A4B UD-Q4_K_M (check only) | 1: 217 / 210, 2: 173 / 164, 4: 128 / 124, 8: 82 / 90 |

33 points with the four one-row points of 2026-10-23: rms 4.4 %, worst 13 %
(`ninferno_choice_test`). The Gemma rows check the table and do not make it (below). The old fit's check ran on the wave aggregates and missed by 68 % at
eight rows once its constants were gone.

**Open.**
- UD-IQ3_XXS on the RTX 5070 Ti, 7-13 % slow at 2-6 rows: its banks are IQ3_XXS throughout (a
  codebook decode a weight), UD-Q3_K_S's a mix. The census without PDL (a lab build with
  `pdl::supported()` false, so the kernels' times are their own) puts its routed kernels at 6.1 /
  6.9 / 6.9 weights a SM-clock at 1 / 4 / 8 rows: the same rate whatever the rows, compute-bound
  on the 70-SM board (0.45-0.51 of its DRAM rate), where the RTX 4090's 128 SMs at that rate reach
  their DRAM rate. A format's decode rate a SM-clock against the bytes is the candidate fact for
  the routed share (Blackwell's lower row with it); the next decision.
- Gemma 4 26B-A4B (UD-Q4_K_M, RTX 4090, KV and ring fp8 as the server chose): its routed share
  measured as above rises with the rows, 0.81 / 0.79 / 0.85 / 0.95 at 1 / 2 / 4 / 8, where Qwen3.6's
  falls (0.93 / 0.91 / 0.81 at 2 / 4 / 8): the estimate is 3-6 % fast at 1-4 rows and 9 % slow at
  eight. Its experts are 4 MB each (Qwen3.6's 1.3 MB), 30 MB a layer at one row, and a dense MLP
  runs beside them; which of these the step's census shows is the next measurement. Until then its
  rows are kept out of the table (`CHECK_ONLY` in the fit).
- gpt-oss-20b (MXFP4): decode and prefill take format routes of their own on every generation;
  the next decision. What the censuses show (nsys, master kit build):
  - Blackwell's prefill runs the experts on the block-scaled MMA (`moe_w4a8_kernel<W4a8Mxfp4Mx>`,
    `kind::mxf8f6f4`, 71 % of the RTX 5070 Ti's prefill), the weights entering as stored: 1.29 x
    (5090) and 1.57 x (5070 Ti) the MoE row's estimate. Ada converts them to int8
    (`W4a8Mxfp4`) and stays on its row (4090 x1.03, 4060 Ti x1.14).
  - The GV100's prefill runs the same int8 kernel (83 % of it) with no int8 MMA, on dp4a: 512
    operations a SM-clock against the table's 1536, a third, and it measured 0.34 of the estimate.
  - Its decode under this model (the server's windows, as above): one row within 1-5 % on the
    RTX 4090, 4060 Ti, 5070 Ti and 5090; at 4-8 rows 3-26 % slow, the estimate the slower. Its
    experts are ten times Qwen3.6's reads (about 13 MB a layer against 1.3 MB): the routed share
    measured on Qwen's small reads is low for them. The read's size is the candidate fact.
  - The GV100's decode reads its dense Q8 linears at 0.44 of the DRAM rate and the routed MXFP4
    banks at 0.28: about 3-4 weights a SM-clock unpacked on the CUDA cores, not bytes (79.7 tok/s,
    the estimate 185).

## 66. Prefill linears from a tile's cost (30.10, open, measured)

A prefill linear runs as a grid of tiles: a tile of the int8 kernels (the dense `w4a8_kernel`, the
MoE experts' `moe_w4a8_kernel`) is 64 tokens x 64 output rows, the whole K deep. The census (nsys of
one ~1.8K-token prompt after a warm-up, master kit build; the RTX 4090 without PDL, the RTX 5070 Ti
on a lab build with `pdl::supported()` false, so a kernel's time is its own) gives one law for every
such call:

    t(call) = waves * (c0 + K * c1),   waves = CTAs / SMs,   CTAs = ceil(T / 64) * N / 64

| kernel | generation | c0 | c1 (a K step) | calls it was read from |
|---|---|---|---|---|
| int8 tile (W4A8) | Ada | 1.33 us | 4.82 ns | Qwen3.6 experts K 2048 / 512, gpt-oss K 2880; dense K 2048 |
| int8 tile (W4A8) | Blackwell | 0.5 us | 4.74 ns | dense K 2048 / 2880 / 4096 |
| block-scaled MX (MXFP4 experts) | Blackwell | ~0.5 us | ~3.4 ns | gpt-oss experts K 2880 |
| 16-bit register MMA (A16 experts) | Ada | 0.93 us | 7.1 ns | Qwen3.6 UD-Q3_K_S experts K 2048 (IQ3_XXS) / 512 (IQ3_S), a 64 x 64 tile's share |
| 16-bit register MMA (A16 experts) | Blackwell | 0.32 us | 6.1 ns | the same |

On the RTX 4090 the law gives the dense calls of Qwen3.6-35B-A3B within 1-6 % (the Gated DeltaNet
in-projection 11.2 against 11.5 us a CTA, attention's qkv 370 against 375 us, the shared expert's
gate/up 45 against 47 us) and gpt-oss's experts from Qwen's (15.2 against 15.0 / 13.6 us a CTA).
In SM-clocks a K step of the int8 tile is one number across generations: 12.1 on the RTX 4090
(4.82 ns at 2520 MHz), 12.8 on the 4070 Ti and 12.5 on the RTX 3060 (Ampere: 7.05 ns at 1777 MHz;
both read from Qwen3.5 9B Q8_0's calls at K 4096 and 12288 once the grid runs token-major,
PR #249), about 11.6 on the RTX 5070 Ti: the tile's cost is a count of clocks, the card's clock
gives its time. Between the two K the line puts c0 slightly below zero on the Ampere and the
4070 Ti (the down projection at K 12288 has fewer CTAs a SM): c0 stays the 4090's read until a
third K is read. c1 is the same in nanoseconds on both generations at their different clocks: 1.7 int8 TOPS a SM,
a third of the tensor peak, in every call. The 16-bit register MMA's K step costs only 1.5x the int8 tile's at a quarter of
its tensor peak: both are bound by decoding the weights on the CUDA cores, not by the MMA (the
same bound the decode census found for IQ3_XXS's routed kernels, DECISIONS 65); the int8 tile's
step is the same for Q8_0, Q4_K and MXFP4 weights, the 16-bit one's is read on IQ3 weights only.

An MoE's expert grid counts jobs, not tokens: a job is an expert's run of up to 64 of the chunk's
slots (token x pick). The host launches the bound before the routing is known (`ops/moe`
`max_jobs`): ceil(slots / 64) + min(slots, experts) rows of tiles, every expert's partial job
counted; the rows past the device's job total exit at once. The census's grids are that bound
exactly: Qwen3.6-35B-A3B 356 / 384 / 484 rows at chunks of 795 / 1024 / 1819 tokens (256 experts,
8 picks), gpt-oss-20b 96 at 1024 (32, 4), Gemma 4 26B-A4B 342 at 1714 (128, 8). With K and the
jobs the law gives the RTX 4090's Qwen3.6 experts at 0.61 of gpt-oss's efficiency; measured 0.62.
Gemma 4 26B-A4B UD-Q4_K_M on the RTX 4090 (1714 tokens): its experts' gate/up (K 2816) 879 against
955 us a layer, the down (K 704) 557 against 584; its dense int8 calls 402 / 209 / 211 against
411 / 225 / 203 us (N 8192 / 4224 / 2816).

What this replaces: the per-generation prefill efficiencies (kPrefillEta's rows, kPrefillTilesEta,
the MoE rows and kMoeChunkShare) are one number a generation for every shape; a narrow model's
linears (Qwen3.6's 2048 hidden) are 11 % (Ada) to 31 % (Blackwell) slower than its row says, and
an MoE's expert route (int8, the 16-bit register MMA, MXFP4) changes the kernel, not a share.

**Checked whole** (every linear of the model from its geometry, the waves per call rounded up,
against the census's kernel time): Qwen3.6-35B-A3B UD-Q4_K_M on the RTX 4090, the experts 45.7
against 50.5 ms, the dense int8 calls 28.2 against 30.0 ms; gpt-oss-20b's experts 67.9 against
68.6 ms (RTX 4090) and 83.7 against 80.0 ms (RTX 5070 Ti, MX). Not yet priced: the activations'
quantization, attention, the recurrence, the MoE's routing kernels (about a quarter of the
prompt's kernel time) and the prompt's tail calls (DECISIONS 62).

**The prototype against the MoE campaign** (GEMMs by the tile law with these jobs, the routing's
gather and scatter at T k hidden 2 bytes twice a layer over the DRAM rate, attention as
before; not yet the recurrence, the small kernels and the prompt's tail calls): gpt-oss-20b -7 ..
+10 % on the RTX 4090 and 5070 Ti at 2K .. 21K tokens; Qwen3.6-35B-A3B +0 .. +31 % on the RTX 4090
(the missing terms, a fifth of a 2K prompt there), +24 .. +75 % on Blackwell before the jobs
bound (at chunk 1024 the bound's 384 rows hold 21 slots a job, the 4090's 2048-token chunk 30).

Done: the plan's linear shapes from the geometry it reads (`runtime::PlanLinear`: attention,
recurrent, FFN, shared expert, experts) reach the choice, and `prefill_linears_seconds` prices
an MoE's linears by these tiles (`kTileCost`, the jobs bound; Qwen3.6 UD-Q4_K_M on the RTX 4090:
79 against the census's 86.4 ms), not yet in the estimate. What the rest of a prompt is (the
RTX 4090's Qwen3.6 UD-Q4_K_M, one 1819-token prompt, the window from the 2-second pause: 103.3 ms
of a 106 ms request): the experts 45.1 ms (the law 45.9), the int8 dense calls 29.9 (28.2), the
routing's gather and scatter 4.3 (5.0); not yet priced: the Gated DeltaNet's recurrence,
convolution, preparation and gating 7.6, the prompt's tail calls about 7, the router, plan and
selection 2.8, the norms and the activations' quantization about 3, attention 2.4.

A dense model's Q8 linears by the same law (Qwen3.5 9B Q8_0, one 1819-token prompt in chunks of
1024 and 795, token-major grid since PR #249; its linears qkv 10240 x 4096 and o 4096 x 4096 in 8
layers, the Gated DeltaNet's 12288 x 4096 and 4096 x 4096 in 24, the FFN's 24576 x 4096 and
4096 x 12288 in 32; the int8 row in SM-clocks): predicted / measured kernel time RTX 3060 808 /
767 ms, 4060 Ti 467 / 440, 4070 Ti 257 / 246, 4090 125 / 127, 5070 Ti 217 / 212 (-2 .. +6 %,
three generations, from the SMs and the clock alone). The rest of that prompt: the two tail
calls (DECISIONS 62, `r8_kernel` at a decode step's reads: 16.7 ms on the 4090, two weights over
the DRAM rate 18.6), attention 2.6 ms, and the small kernels (the recurrence 3.5, the activations'
quantization 3.3, the convolution 1.4, the norms 1.7, the preparation 0.9: about 10 % of the
prompt on the 4090, 8 % on the RTX 3060). The small kernels read activations a few times a layer:
on the 4090 from its 72 MB L2 (the quantization 4.7 us a call against 12.5 at the DRAM rate),
on the RTX 3060 from DRAM (26 against 35); their bytes against the L2 is the next term.

The small kernels split by what bounds them (Qwen3.5 9B Q8_0, the 1819-token prompt, the census
outside the linears, the tail calls and attention; seven cards):

| card | Gated DeltaNet scan ms | x SMs x GHz | the rest ms | x DRAM TB/s |
|---|---|---|---|---|
| RTX 3060 | 23.4 | 1165 | 40.4 | 14.6 |
| RTX 4060 Ti | 13.0 | 1121 | 22.3 | 6.4 |
| RTX 4070 Ti | 9.3 | 1457 | 12.3 | 6.2 |
| RTX 4090 | 4.4 | 1419 | 7.1 | 7.2 |
| RTX 5070 Ti | 5.3 | 909 | 8.8 | 7.9 |
| RTX 5090 | 3.2 | 1309 | 4.7 | 8.4 |
| RTX 2080 Ti | 42.7 | 4483 | 34.2 | 21.1 |

The chunked scan is a count of SM-clocks (about 1.1-1.5 G on Ampere and Ada, 0.9-1.3 G on
Blackwell, three times that on Turing, whose scan has no tensor path): about 30 K SM-clocks a
token a recurrent layer. The rest (the activations' quantization, the norms, the convolution,
the gates) is bytes: about 7 GB on Ada and Blackwell, some 15 passes over a token's 8 KB hidden
row a layer; the RTX 3060's 3 MB L2 and Turing's kernels double it.

`prefill_small_seconds` prices them so (`kSmallKernelCost`: the scan's SM-clocks a token and state
element, 0.058 Ada / 0.048 Blackwell / 0.051 Ampere / 0.196 Turing; the rest's bytes a token, layer
and hidden element, 30 / 30 / 60 / 88), within -16 .. +14 % of the seven points it was read from.
**Checked on another model**, predicted before reading (Gemma 4 12B Q4_K_M, no recurrence, hidden
3840 in 48 layers, a 1714-token prompt; the census's norms, the q/k/v preparation and the
activations' quantization, MMQ's epilogue left with its linears): RTX 4090 9.4 against 12.9 ms,
4070 Ti 18.8 / 23.9, 4060 Ti 33.0 / 43.7, 5070 Ti 10.6 / 12.5 (its K-quant runs the int8 tiles),
RTX 3060 52.4 / 53.5, 2080 Ti 45.0 / 35.8: -27 .. +26 %. Ada's shortfall is MMQ's quantization
(q8_1 of every linear's input, 5.9 of the 4090's 12.9 ms against the Q8 tiles' 3.3 on Qwen): the
quantization's bytes follow the route's codec and the linears' input widths, the next refinement.
At 5-10 % of a prompt the term's error is 1-3 % of it.

**In the estimate** (`linear_prefill` through `tiled_chunk_seconds`): a chunk on the int8 route
whose linears have a tile row (a dense model's Q8_0, an MoE's banks with Q8_0 beside them) costs its
linears by the tiles plus the small kernels; attention and the tail calls as before; every other
route keeps its generation's share. On the choice test's Q8_0 points (Qwen3.5 9B on seven cards,
Gemma 4 12B on three, the fixture's models now carrying their linears): rms 7.6 % (worst 18 %),
against 8.9 % (worst 25 %) for the clock-count share of DECISIONS 67. What closed most of the RTX
5090's gap is the grid's rounds: the int8 tile holds two CTAs a SM (128 threads at 177-255
registers, 40 KB), so a grid runs in rounds of SMs x 2, each two tiles' time; the 5090's N 4096
calls at a 1024-token chunk (1024 CTAs) take 4 rounds of 340, 8 tiles' time, where 6.02 waves of
170 said 7 (`TileCost::resident`; the other cards move 0-3 %). The 5090 is now +6 .. +17 %, the
RTX 4090's Gemma +10 .. +18 %; its clock is not the cause (2546 MHz on average over the prompt
against its reference 2407). The MoE campaign's 16-GB quants (UD-IQ3_XXS on the
RTX 4060 Ti and 5070 Ti, master f8d4399d) keep the shares: their linears beside the experts are
Q6_K (`w4a8_ws_kernel` on Blackwell, 55-66 ms of a 230 ms prompt; the Q6_K tile and MMQ on Ada),
a tile without a clock count yet.
An MoE's whole prefill through the tiles (the choice test's `prefills_moe_by_tiles`, master
f8d4399d's rows at 2K / 7K / 22K tokens): Qwen3.6-35B-A3B UD-Q4_K_M on the RTX 4090 +7 / +7 / +0 %,
the RTX 5090 +13 / +8 / -1 %; Gemma 4 26B-A4B UD-Q4_K_M on the RTX 4090 +12 / +13 / +11 % with its
two tail calls (the census: two decode steps' kernels after the chunk, 13 ms). Not yet priced: the
router and the selection (1.7-2.8 ms), Gemma's heavier norms (its small kernels ran 21-27 % over the
term on Ada, DECISIONS 66 above).
Measured clocks (nsys GPU metrics over the prefill window): the RTX 4090 runs Qwen3.5 9B Q8_0's
prompt at 2422 MHz on average (2225-2535) against its reference 2520; the RTX 2080 Ti board at
1860 MHz (power-capped) against 1545: the "power-limited clock" reading of the 2080 Ti's Q8 gap is
refuted (its clock is above the reference); its int8 tile takes 30-34 SM-clocks a K step at that
clock, 2.5-2.8x Ada's, not the 2x of half the CUDA cores a SM.

**Gemma 4 12B on the RTX 5090** (added after, sm_bench.py prefill at 3K-14K, master f8d4399d):
Q8_0 +17 .. +26 %, Q4_K_M +12 .. +17 % (MMQ's share, not the tiles): the shared term is attention.
The census at 1714 tokens: Gemma's attention kernel 14.2 ms against the term's 7.7 on the 5090,
18.3 / 9.7 on the 4090, 29.1 / 20.0 on the 4070 Ti, 51.4 / 36.4 on the 4060 Ti, 23.4 / 18.3 on the
5070 Ti, 87.4 / 94.1 on the RTX 3060: kPrefillAttentionEta's Ada and Blackwell rows (0.74) are Qwen's
kernels', and Gemma's falls further below them the more SMs the card has (the RTX 3060's own row
holds): a grid's quantization, its sliding layers' 352 CTAs (44 query blocks x 8 KV heads) two a
SM, 2 rounds on the 4090 and on the 5090 (whose second holds 12), 6 on the 4060 Ti, about 190-214 K
SM-clocks a round on Ada and 156 K on Blackwell. Next: attention by its own tiles. Q8_0 points: rms
9.5 %, worst 26 %.

Next: a dense K-quant's prefill runs
ggml's MMQ (stream-K: on the RTX 4070 Ti one wave of 60 CTAs, or waves of 71.9 us at K 4096 for
grids of 216-384 CTAs, the same a wave within 1 %), the Gated DeltaNet's recurrence and the small
kernels, Volta's dp4a route; then the estimate, checked against data/prefill/rows.json and the
MoE campaign.

## 67. A dense model's Q8 prefill from the int8 tile's clock count (30.10, measured)

**What changed.** Since PR #249 the 64-token W4A8 tiles (the Q8 codec of `q8_prefill_a8` among
them) run token-major, so a call no longer streams a matrix larger than L2 from DRAM once per 64
tokens. Qwen3.5 9B Q8_0's prefill (sm_bench.py prefill, 3K-14K-token prompts, the choice test's
`prefill_measured.json` points) rose 1.65x on the RTX 4060 Ti, 1.46x on the 4070 Ti, 1.35x on the
4090 and 1.18x on the 5070 Ti, and the fitted `kPrefillTilesEta` rows (master 03afc418 points)
priced it 25-40 % slow.

**The fact instead of a fit.** A call bound by its tiles' own work takes, per 64 x 64 tile,
c0 + K c1 SM-clocks. The census (nsys, the token-major grid) reads c1 at 12.1 SM-clocks a K step on
the RTX 4090, 12.8 on the 4070 Ti, 12.5 on the RTX 3060 (Ampere) and 11.6 on the 5070 Ti
(Blackwell): the same count on every generation with an int8 MMA, a third of its tensor peak
(decoding the weights on the CUDA cores bounds it). The share of the int8 peak a dense model's Q8
linears reach is then 2 x 64 x 64 / ((c0 / K + c1) x s8) at a hidden width of 4096: Ada 0.308 (c0
3352, c1 12.15), Blackwell 0.336 (1226, 11.62), Ampere 0.300 (the RTX 3060's c1 12.5 with Ada's c0:
one card, so transferred). Turing's int8 tile is another kernel with no clock count read: its row
stays the 03afc418 fit (its points rose 1.11x and it lands within 4 % of them).

**Predicted / measured** (`ninferno_choice_test`, `prefill_measured.json`: sm_bench.py prefill on
master f8d4399d, 3K-14K-token prompts, estimate / measured - 1):

| card | Qwen3.5 9B Q8_0 | Gemma 4 12B Q8_0 |
|---|---|---|
| RTX 2080 Ti (Turing, its measured row) | -1 .. -4 % | |
| RTX 3060 (Ampere, transferred) | -7 .. -15 % (it ran 1.82 GHz against the table's 1.78) | |
| RTX 4060 Ti | -1 .. -9 % | 0 .. +5 % |
| RTX 4070 Ti | +2 .. -7 % | |
| RTX 4090 | +10 .. -1 % | +7 .. +15 % |
| RTX 5070 Ti | -1 .. -9 % | -3 .. +1 % |
| RTX 5090 | +14 .. +26 % | |

60 points, rms 8.9 %; the fitted rows they replace priced the same points 25-40 % slow on Ada. The
error falls with the prompt on most cards (attention's term, the same as Q4_K_M's).

**Open: the RTX 5090.** Its census (nsys, token-major) runs the tiles at the law's time at its
reference clock (2407 MHz: about 20 us a wave at K 4096, the law 20.3), yet a call of 1024 CTAs
(the N 4096 projections at a 1024-token chunk) is 6.02 waves of 170 SMs and takes 7: about 14 % of
the linears, which one share a generation cannot see. The tile law by linear with its waves
(DECISIONS 66, `prefill_linears_seconds` on the prefill branch) prices it; it replaces these rows
when the rest of a prompt (the small kernels) is priced too.

## 68. A prompt's attention from its CTAs (30.10, measured)

**What changed.** `kPrefillAttentionEta` priced attention as one share of the BF16 peak a
generation, read on Qwen's points; Gemma 4's kernel ran 1.3-1.9x that term on the cards with most
SMs (DECISIONS 66), and Qwen's own grid leaves SMs idle on a large card. `prefill_attention_tiled_seconds`
prices the INT8-KV prompt kernel (int8/prompt_fast.cuh: sm_80 on, head width 256, Qwen 3.5's full
layers at `--kv-dtype int8`, the default) from its grid, the way the kernel issues it:

- a CTA is 128 query rows of one head over every key before its last row; one CTA a SM (98 KiB of
  shared memory); the grid is ceil(chunk / 128) row blocks x the heads, issued longest first (the
  last row block of every head, then the one before) to the SM that frees first;
- a CTA takes `in_chunk` SM-clocks a key of its own chunk and `prefix` a key before it
  (`kAttentionTileCost`): Ada 304 / 194, Ampere 374 / 188, Blackwell 210 / 154;
- a prompt is its chunks in turn, each over the keys of the chunks before.

**Read** on the census of a 7K-token prompt (seven 1024-token chunks, a layer's median a chunk; the
RTX 5090 on a lab build without PDL): RTX 4060 Ti and 4090 (its 1.8K prompt) -4 .. +2 %, RTX 3060
-1 .. 0 %, RTX 5090 -1 .. +1 %. **Checked** where it was not read: a 21K prompt's 21 chunks on the
RTX 3060 -1 .. 0 %, 4060 Ti -1 .. +2 %, 5090 -1 .. +2 %; the RTX 5070 Ti's 7K prompt -10 .. +1 %
(its first chunk, where the kernel's half-height slots fill the last wave, is the -10 %).

What it showed on the way: issued in plain launch order the same constants missed the 70-SM and
34-SM cards' first chunk by +10 .. +30 %; the kernel issues longest first, and with that order one
pair of constants holds on both Ada cards. On a 170-SM card the grid of 128 CTAs (16 heads x 8
blocks at a 1024-token chunk) is one round with 42 SMs idle: the RTX 5090's attention is the
longest CTA's time, not the work over the SMs.

A call of 256 tokens or fewer (a short prompt, a short last chunk, a chunk pinned that narrow) takes
the grouped kernels (int8/plan.cpp, the keys split over the SMs), not this one: it keeps the share.
Not modelled at first: the kernel's narrow layouts (four-warp CTAs, or half-height leading slots
where they shorten the last wave), and the invariant route profile (every width on ParallelGrouped:
exact activations keep the share).

**The kernel's layout and a CTA's own cost** (21K-token prompts, 21 chunks, on five cards). The 21K
census showed the RTX 4070 Ti +12 .. +17 % past the first chunks: its 60 SMs take two half-height
leading slots (grid 9 x 16, int8_prompt_fast_layout), which the law dealt as full CTAs. The law now
runs the kernel's own layout choice (its makespan in hundredths of a CTA, half-height at the
kernel's figure 0.72) and deals those CTAs last. Then a constant a CTA (`cta`) besides its keys:
Blackwell's two cards agree on 20800 SM-clocks (the RTX 5070 Ti's first chunk, 128 CTAs over 70
SMs, was its -10 %), Ampere's one card cannot tell it from zero. Read on both cards of a generation
at once: Blackwell 195 / 152 / 20800 (5090 -1 .. +2 %, 5070 Ti -1 .. +2 %), Ampere 378 / 190 / 0
(3060 -0.4 .. +0.8 %), Ada 328 / 188 / 0 (4060 Ti -3 .. +9 %, 4070 Ti -8 .. +4 %). Open on Ada: the
two cards' first chunks want opposite CTA costs (the 4060 Ti none, the 4070 Ti 28500 SM-clocks;
each alone fits within 1 %); a clock ramp after the pause is refuted (the chunk's linears run their
steady time from the first chunk on).

In the estimate (Qwen3.5 9B's points): Q8_0 rms 7.6 -> 7.1 %, Q4_K_M 6.0 -> 6.4 % (MMQ's shares were
read with the old attention term beside them). Not yet: Gemma 4's kernel (sliding layers: 2 CTAs a SM,
a round of 352-520 CTAs about 160-177 K SM-clocks on Ada and Blackwell; full layers a persistent grid
on the RTX 5090), the BF16 and FP8 KV kernels, Turing and Volta's kernels (no row: the shares stand).

**Gemma 4's kernel by its CTAs** (`kGemmaAttentionCost`, ops/softmax_attention/gemma4): a CTA is a
row block of one KV head (32 packed rows: 16 tokens of the sliding layers' group 2, 2 tokens of the
12B full layers' group 16), the grid one block more than the rows need, issued longest first within
a head. The sliding layers' D=256 tile holds two CTAs a SM, each over at most the window's keys; the
full layers' D=512 tile one, over every key before its rows; on Blackwell (`attention_chain`) a full
layer whose grid fills its last wave under 90 % runs persistent, its work over the SMs. SM-clocks a
key of a CTA, sliding / full: Ada 186 / 250 (RTX 4060 Ti), Ampere 180 / 255 (RTX 3060), Blackwell
157 / 222 (RTX 5070 Ti, 5090). Read on 7K and 21K prompts' 1024-token chunks: sliding -8 .. +7 %,
full -13 .. +9 % a layer; a chunk's whole attention on the 4060 Ti -3 .. -1 %, the 5090 -9 .. +2 %.
A short last chunk whose last round holds one CTA a SM runs faster than dealt (the lone CTA,
kLoneTile's effect: +14 .. +80 % on that chunk, not modelled). A group-8 model's full layers (26B,
31B) take the wide tile from 1024 tokens: not read, their share stands.

In the estimate: Gemma 4 12B on the RTX 5090 Q8_0 +17 .. +26 % -> +12 .. +22 %, Q4_K_M +12 .. +17 %
-> +7 .. +14 %; Q8_0 points rms 9.2 -> 8.0 %. What is left on Gemma is not attention: its small
kernels (four norms a layer, GELU) ran 21-27 % over the term on Ada (DECISIONS 66).

**BF16 keys by their kernel's CTAs** (`kBf16AttentionTileCost`, bf16/tiled_mma.cuh at `--kv-dtype
bf16`): a CTA is 64 query rows of one head (98 KiB, one a SM), issued in plain launch order (a head's
row blocks first to last, then the next head) — the opposite of the INT8 kernel's longest first, and
with it the same deal holds. SM-clocks a key of a CTA, in its chunk / before it: RTX 5090 144 / 120
(-1 .. +2 %), RTX 4060 Ti 168 / 144 (-2 .. +1 %), RTX 3060 168 / 142 (0 %); checked where not read,
the RTX 5070 Ti's 7K prompt: 0 .. +1 %.

**FP8 keys by their kernel's CTAs and its merge** (`kFp8AttentionTileCost`, common/mxfp8_tiled_mma.cuh
at `--kv-dtype fp8`, a call wider than 80 tokens). The grid is 128-row tiles x heads x splits in
launch order (one CTA a SM, 99 KiB). The split count is the kernel's own (mxfp8_tiled_partition: the
fewest waves a split, 1 .. 8), capped at one split a 512 keys the call's last row sees; split s owns
the 64-key tiles [s T / a, (s + 1) T / a), a CTA those up to its last row. A CTA takes `cta` SM-clocks
(its query rows' load and Hadamard rotation, which a CTA left with no keys pays too: that reading fits
every card better than a free empty CTA) and `key` a key. Read on 7K and 21K prompts, each generation's
cards together: Ada 182 / 35000 (4060 Ti and 4070 Ti -3 .. +3 %), Blackwell 138 / 30000 (-6 .. +6 %:
the 5090 runs slower and the 5070 Ti faster than one pair gives; open), Ampere 284 / 75000 (3060 -2 ..
+3 %, one card). The merge after every call (one split too) reads each row's FP32 partial of every
active split, 256 x 4 + 8 bytes, whether that split held keys or not (a CTA with no keys stores an
empty one), and writes the BF16 row: 0.85 .. 1.04 of the DRAM rate where those bytes outgrow the
board's L2 (`kAttentionMergeDramShare` 0.9), 2.4 .. 4.7 of it where the L2 holds them
(`kAttentionMergeL2Share` 3.0: the RTX 5090 at 7K, the 4070 Ti's and 5070 Ti's first chunk). The
L2 is the board table's (gpu_facts.json `l2_mib`, MachineFacts, `CardFacts::l2_bytes`), the same for
a live device and a named board; a board whose row does not give it takes the DRAM rate. Kernel and
merge together on the 7K and 21K prompts' chunks: RTX 5090 -6 .. +2 %, 4060 Ti -3 .. +13 % (its first
chunk: 40 MiB over its 32 MiB L2, which still holds a part, 1.27x the DRAM rate), 3060 -2 .. +2 %,
5070 Ti +3 .. +7 %, 4070 Ti -2 .. +8 %. Open: the 5090's 21K chunks hold the partials in its L2 only
partly (1.6x, not 3x): the merge of a long prompt there is under-priced.

**Turing's row for Gemma 4's kernel** (31.10): the RTX 2080 Ti's census of Gemma 4 12B Q4_K_M at 7K
tokens. Its sliding layers' grid (65 x 8 CTAs of 128 threads at 230 registers, 20 KiB) runs two CTAs
a SM as on the other generations (one a SM misses the first chunk by -22 % and the rest by +5 %), its
full layers' (513 CTAs of 256 threads at 229 registers) one: 430 / 575 SM-clocks a key (sliding -9 ..
+4 %, the first chunk the -9 %; full -2 .. +5 %), about 2.3x Ada's (Turing's HMMA without the int8
and BF16 paths Ada's kernel takes). One card: transferred. The prefill estimate of Gemma 4 12B on the
RTX 2080 Ti had +16 .. +25 % from its attention's share (DECISIONS 69's open point).

**Volta's row for Gemma 4's kernel** (31.10): the Quadro GV100's census of Gemma 4 12B Q4_K_M at 7K
tokens (Volta's m8n8k4 route of the kernel, `kGemma4VoltaHmma`, same grids: sliding 65 x 8 CTAs of 128
threads at 255 registers and 44 KiB, two a SM by both; full 513 CTAs of 256 threads, 89 KiB, one).
615 / 805 SM-clocks a key (sliding -16 .. +3 %, the first chunk the -16 %; full -1 .. +1 %), 1.4x
Turing's. The first chunk, where a CTA holds 16 .. 1024 keys, runs slower than its keys say on Turing
(-9 %) and Volta (-12 % of the chunk): open, not a per-CTA constant (two levels of data, one
unknown each). One card: transferred.

## 69. A dense K-quant's prefill linears from ggml's matrix kernel's tiles (31.10, measured)

**What changed.** A dense model's K-quant linears (Q4_K_M ... Q6_K: `WeightClass::KQuant`) were priced
by a share of the int8 peak a generation. Where the product prefills them on ggml's matrix kernel
(ops/generic `mmq_prefill_wins`: the nearest measured board of the card's instruction set pays,
`measured::kMmqPrefillPays`, which now lives in core/measured_boards.h so the ops and the estimate
read one table) `prefill_linears_seconds` prices them by MMQ's tiles:

- a call runs 512 tokens at a time (`kMmqPrefillSlice`); a tile is 128 weight rows x 128 tokens over
  the whole K, one CTA a SM (256 threads at 254 registers); a slice of fewer tokens takes ggml's
  narrowest column tile with the fewest tiles (16, 32, 64, 128), its K step 0.43 + 0.57 J / 128 of
  a 128-column tile's (the RTX 4060 Ti's 64-column Q4_K tiles: 0.716);
- a gated FFN's gate and up run as two grids of half the rows (`LinearShape::gated`), each with its
  own rounds or stream-k;
- a slice's grid of ceil(N / 128) x ceil(t / 128) tiles runs a tile a CTA in rounds of SMs where it
  fills its last wave to 90 %, else stream-k: the SMs share the tiles' K steps evenly, and a fixup
  kernel adds the split tiles (ggml mmq.cuh);
- a tile takes c0 + K c1 SM-clocks, c1 by the weights' format: Q3_K's decode (its high-bit mask and
  6-bit scales) costs as much as Q6_K's, Q4_K the least. A hub row names no tensor's format, so a mix
  takes its label's format (Q4_K_M: Q4_K), its bits a weight past that format's moving it toward
  Q6_K's (the mixes raise ffn_down, attn_v and the like to Q5_K / Q6_K); Q2_K and the IQ formats are
  not read (the share);
- beside the tiles, every grid's quantization of its input to q8_1 (3.125 bytes an input element: the
  census runs one a grid, a gated pair's two each), the epilogue's FP32 -> 16-bit output (4 bytes read
  an output element, 2 written an element of the call's output: a SwiGLU pair writes one row of the
  two), and a stream-k call's fixup (a tile's FP32 partial a SM, written and read), all at the DRAM
  rate. The small kernels' passes, read on the int8 route, also count that route's one quantization an
  input, which MMQ does not run: not taken out (without MMQ's own quantization the fixture's points ran
  +2 .. +5 % faster than measured).

**Read** on Qwen3.5 9B's Q3_K_M, Q4_K_M (the MTP file: Q4_K / Q5_K / Q6_K by tensor), Q5_K_M and Q6_K
at 7K tokens (nsys; the calls by ggml type and grid against the GGUF's tensor types and the runtime's
fusions — a Gated DeltaNet layer's qkv and gate fuse when their formats match, a full layer's q, k
and v likewise; gate and up run apart), each generation's cards together; checked on Q4_K_S, which
they were not read on:

| generation | cards | c0 | Q3_K / Q4_K / Q5_K / Q6_K | read | Q4_K_S |
|---|---|---|---|---|---|
| Ada | RTX 4060 Ti, 4070 Ti | 2000 | 51.5 / 42.75 / 45.25 / 50.75 | -5 .. +3 % | -3 .. +8 % |
| Ampere | RTX 3060 | 4000 | 49.25 / 41.5 / 43.5 / 48.75 | -1 .. +1 % | 0 % |
| Turing | RTX 2080 Ti | 0 | 91.75 / 71.75 / 74.5 / 77.75 | -8 .. +4 % | -2 .. +2 % |
| Blackwell | RTX 5090 (stream-k throughout) | 3000 | 60.5 / 45.5 / 49.5 / 59 | -7 .. +7 % | -5 .. +7 % |

A first reading by bits a weight alone (c1 = a + b x bits, from Q4_K / Q5_K / Q6_K) missed Q3_K by
-32 %: its decode is not its bits'.
Checked where not read: Gemma 4 12B Q4_K_M on the RTX 2080 Ti, its calls by grid -4 .. -3 %, the
stream-k mixture +2 %. The bytes beside the tiles: RTX 3060, 2080 Ti and 5090 within 8 %; Ada's L2
holds part of them (0.65 .. 0.77 of the bytes' time). A card whose nearest measured board keeps the
tiles (the RTX 5070 Ti, as the 5060 Ti: `w4a8_ws` for Q4_K / Q6_K on Blackwell, the classic tiles
for the rest) keeps the share: those tiles are not read yet (the 5070 Ti's Q6_K `w4a8_ws` tile:
about 20000 + 24.1 K SM-clocks, 128 tokens x 64 rows, one CTA a SM). An MoE keeps its rows.

In the estimate (the fixture's prefill points): Q4_K_M rms 6.9 -> 6.7 %; Qwen3.5 9B's points within
-3 .. +5 % but the RTX 4090's +4 .. +12 % (no 4090 census of MMQ), Gemma 4 12B's -7 .. +7 % on six
cards. Open: Gemma 4 12B on the RTX 2080 Ti +19 .. +25 % (its MMQ priced right, its attention is the
share's: Turing's Gemma kernel runs one CTA a SM, DECISIONS 66); the stream-k fixup on the RTX 5090
runs at 1.7x its bytes' time; Q3_K mixes (below: Q3_K mixes on MMQ); the
bits a weight are the whole file's.

**Where MMQ does not pay: the W4A8 tiles** (`kW4a8KquantCost`, 31.10). A card whose nearest measured
board keeps the tiles (the RTX 5070 Ti, as the 5060 Ti) prefills a dense K-quant on the W4A8 tiles:
on Blackwell Q4_K and Q6_K the producer-warp 128 x 64 tile (`w4a8_ws_wins`), Q5_K the classic one. A
tile is 128 tokens x 64 weight rows (a gated pair's 32 gate and 32 up rows) over the whole K, one CTA
a SM, a call's grid ceil(N / 64) x ceil(t / 128) in rounds of SMs; the activations' quantization and
the epilogue are the small kernels' (the int8 route's own). Read on the RTX 5070 Ti's census of
Qwen3.5 9B's Q4_K_M, Q4_K_S, Q5_K_M and Q6_K at 7K tokens: c0 within a few K steps, Q4_K 23, Q5_K 28,
Q6_K 29.5 SM-clocks a K step, the K-4096 and K-12288 calls within 2 % — a 128 x 128 MMQ tile's on the
RTX 5090 per element (Q4_K 45.5 = 2 x 22.75). One card: transferred. In the estimate the 5070 Ti's
Q6_K and Q5_K_M rows went from +14 .. +16 % to 0 .. +4 %, its Q4_K_M from 0 .. +4 % to +2 .. +6 %;
every K-quant point of the fixture rms 4.5 -> 3.5 %, worst 16.4 -> 12.1 % (Qwen3.5 9B Q4_K_M on the
RTX 4090's 3K prompt).

**Gemma 4 12B's Q5_K_M and Q6_K** (31.10, DECISIONS 69's law, predicted before the measurement):
mpref.sh rows at 7K and 22K on the seven cards (master f8d4399d): 26 of 27 points within -3 .. +11 %
(rms with the outlier 6 %). Open: the RTX 2080 Ti's Q6_K at 7K runs +27 % slower than the estimate
(1150 prompt tokens a second; its Q5_K_M 1353, +11 %), where every other card's Q6_K runs 0.92 .. 0.96
of its Q5_K_M and the 2080 Ti's 0.85; 1.4 GiB free after 9.1 GiB of weights (its 22K row did not
fit). A census is queued.

**Q3_K mixes on MMQ** (31.10): a Q3_K mix stays `WeightClass::Other` (its decode keeps the Other
row), but its prefill linears take DECISIONS 69's law where MMQ pays: the label's format Q3_K
(3.4375 bits a weight) with its own K step read on the census's Q3_K_M calls (Ada 51.5, Ampere
49.25, Turing 91.75, Blackwell 60.5: Q6_K's within 3 % but on Turing, 18 % above it), toward Q6_K by
the file's bits as the other formats. Another Other label (a K-quant label whose file holds another
format) keeps the share. Predicted for
Qwen3.5 9B's Q3_K_M (Q3_K gate, up, q, k and attention gate; Q4_K the rest; 4.176 bits a weight) at 7K
and 22K on six cards: -9 .. -3 %, rms 6.6 % (slower than measured throughout: the mix's Q4_K
calls, cheaper than Q3_K's, priced on the label's one step toward Q6_K). Open: where MMQ does not pay (the RTX 5070 Ti) Q3_K runs
the classic W4A8 64 x 64 tile (two CTAs a SM, about 31.5 us a tile at K 4096) and the mix's Q4_K the
producer-warp one: one label, two tiles, so the share prices it (+22 .. +24 %) until a model's
linears carry their own formats. Another engine's repacked layouts (Q4_K_R4) stay out.

**Linears by their tensors' formats** (31.10): a GGUF's plan facts tag each linear with its role
(attention in and out, a recurrent mixer's in and out, FFN up and down: `gguf_role`, a recurrent
layer's attn_qkv and attn_gate its mixer's input) and split a role whose tensors differ in format
into one linear a format, its layers at the format's share of the role's elements
(`split_linears_by_format`: a Q4_K_M's FFN down half Q6_K). MMQ and the W4A8 tiles price each by its
format's K step; a linear of no named K format (a role without tensors, Q8_0's ssm_out in a Q6_K
file) keeps the label's. On the fixture (the GGUFs' role shares, a one-off lab script): Qwen3.5 9B's
Q3_K_M -9 .. -3 % -> -4 .. +3 % (rms 6.6 -> 2.5 %); the K-quants together (167 points) rms 4.9 % with
the two RTX 5070 Ti Q3_K_M points still the share's (+22, +24 %: Q3_K's 64 x 64 W4A8 tile not read).
Gemma 4 12B's sliding attention input was marked a gated pair in the fixture: fixed.
A table's rows each take their own file's formats (their GGUF tensor table's linears) and a row without
its own keeps the label's step, never the read file's (a repository's smallest file is the
shape); a split part's head names no shares. Where the file names formats, a linear of none (Q8_0,
16-bit) takes the label's format's own step, not its bits toward Q6_K (the Q6_K parts priced as
theirs already).

**Q3_K on the W4A8 tiles** (31.10): where MMQ does not pay (the RTX 5070 Ti) a named Q3_K linear
runs the classic W4A8 tile (W4a8Q3K, `W4a8Schedule<64, 64, 2, 2>`: 64 tokens x 64 rows, 128 threads
at 185 registers and 40 KiB, two CTAs a SM), a grid of ceil(N / 64) x ceil(t / 64) tiles in rounds
of 2 x SMs, a round 37.4 SM-clocks a K step (the census's three grids' rounds 62.2 .. 64.3 us at K
4096); its Q4_K and Q6_K parts keep the producer-warp tile. Qwen3.5 9B's Q3_K_M on the RTX 5070 Ti:
+24, +22 % (the share) -> +3, +2 %; the K-quants together rms 4.9 -> 4.2 %. A Q3_K label whose
linears are not named keeps the share there (two tiles, no split). Open: the dense tuner's shipped bands
(routes/tuner/dense_tune.json) move some gb206 (RTX 5060 Ti) Q3_K problems of a 27B's shapes (hidden
5120, FFN 17408) from the 64 x 64 tile to the classic 128 x 64 at 128 .. 2048 tokens; the estimate
prices them on the 64 x 64 (the census card, the 5070 Ti, has no Q3_K band).

**IQ4_XS on MMQ and the W4A8 tiles** (31.10): an IQ4_XS file (`WeightClass::IQ4`) prefills its
dense linears on MMQ where MMQ pays, its K step read on the census of Qwen3.5 9B's IQ4_XS at 7K
(the calls by grid, c0 the generation's): Ada 38.3, Ampere 36.6, Turing 59.6, Blackwell 42.9 SM-clocks
(each card's call groups within 2 %), below Q4_K's (the IQ4_XS block's lookup decode is cheaper
than Q4_K's scale unpacking); where it does not (the RTX 5070 Ti) the producer-warp 128 x 64 tile
as Q4_K, 20.2 a K step (the four grids' rounds 20.0 .. 20.4). Its Q5_K linears (attention values,
the GDN output) by their own format. Predicted against mpref.sh rows at 7K and 22K on six cards:
-4 .. +4 %, rms 2.5 %. IQ4_NL: not read (the share): an IQ4_NL label, and a file whose linears name
another ggml block format (an IQ4_XS file's iq4_nl FFN down, where the FFN is no multiple of 256:
the W4A8 64 x 64 tile there). Open: the dense tuner's shipped gb206 (RTX 5060 Ti) IQ4_XS bands move a
27B's shapes to the 64 x 64 tile at 128 .. 1024 tokens; the estimate prices the producer-warp one. A file whose linears name their
formats is priced by them whatever its class: unsloth's UD-Q4_K_XL (Q4_K, Q5_K, Q6_K, IQ4_XS and Q8_0
linears; the IQ4 class by its iq4_xs tensors, its label Q4_K's) on Qwen3.5 9B, 7K and 22K on seven
cards: -1 .. +9 % (the RTX 4090 the +9, +7), rms 3.6 %. A named format the laws do not read (IQ4_NL,
MXFP4, NVFP4) keeps the share. Open: a named file's Q8_0 and 16-bit linears (UD-Q4_K_XL's GDN output)
take the label's K step, where the runtime runs them on the int8 tile and the 16-bit GEMM; a split
UD file names no linears and its IQ4 class keeps the share.

## 70. Volta's dense prefill from its CUTLASS route (31.10, measured)

**What changed.** Volta has no int8 or FP16-accumulate mma.sync path the other generations' tiles take:
a dense prefill casts the activation to FP16, decodes each linear's weight rows to FP16 in chunks
(`kChunkWeightBytes`, 17408 rows at K 4096, a gated pair's gate and up together), multiplies each
chunk on CUTLASS's sm_70 GEMM (128 x 128 x 32 tiles of tokens x weight rows, two CTAs a SM) and stores
through its epilogue (generic_volta_cutlass.cu). Its prefill was a share of the peak (no tiles row,
no small-kernel row: `tiled_chunk_seconds` gave up). `volta_linears_seconds` prices the route:

- the GEMM: a chunk's tiles in rounds of SMs x 2, each two tiles' time, a tile's K step 52.4 SM-clocks
  (format-blind: one GEMM after the decode);
- the decode: a weight element's SM-clocks by format — Q8_0 0.69, Q4_K 0.99, Q5_K 1.11, Q6_K 0.94 (the
  K-quants' decode is compute, Q8_0's near its bytes), a mix by its label's format;
- the cast (4 bytes an input element) and the epilogue (6 bytes an output, a SwiGLU pair 10; a plain
  projection of the hidden width is stored by the GEMM) at Volta's DRAM rate.

and `kSmallKernelCost` takes a Volta row: the scan 0.381 SM-clocks a token and state element (the
chunk recurrence and its preparation), the rest 56 bytes a token, layer and hidden element.

**Read** on the Quadro GV100's census of Qwen3.5 9B's Q8_0, Q6_K and Q4_K_M (the MTP file) at 7K
tokens (nsys 2025.1: the system's 2026.3 records no kernel on Volta): the GEMM's calls -4 .. 0 %, the
decode -2 .. +1 %, the cast and epilogue at 0.75 of the DRAM rate (-21 .. -27 % on a tenth of the
time); the linears together Q8_0 -2.3 %, Q6_K +1.2 %. One card: transferred (DECISIONS 52: an
architecture's facts). Not read: Qwen's attention (its sm70 flash kernel) keeps its share; Gemma 4's is Volta's row of
DECISIONS 68.

**Where the route is not CUTLASS** (the review): CUTLASS is built for sm_70 alone, so an sm_72 board
(Jetson Xavier) keeps the share, as does a call under 17 tokens (the HMMA band); a tiled format's call (Q8_0, Q4_K, Q5_K) under 256 tokens on a board
below 770 GB/s (the Titan V) runs its own tile (`volta_copy_pays`), not read: the share prices it.
Open: the epilogue's bytes follow Qwen3.5's fused calls (its qkv and GDN input projections of 2 .. 4
segments, its gate and up as `linear_swiglu`); Gemma 4 and the generic dense pass store their q / k /
v and gate-up calls directly (a separate `gelu_tanh_mul` after the gate-up) and cast once a call, a few
per cent of their linears' time. A grid of at most SMs CTAs (a short call of few rows) is priced at two
tiles' time, not a lone tile's.


**The Quadro GV100 end to end** (31.10): mpref.sh rows (the Quadro GV100's kit build fd6e572c) of Qwen3.5 9B's
Q6_K, Q5_K_M, Q4_K_S and Gemma 4 12B's Q4_K_M, Q5_K_M, Q6_K at 7K and 22K against the estimate with
DECISIONS 70's linears and Gemma's Volta row: rms 6.4 %, -6 .. +13 %. Open: Qwen's Q4_K_S and Q5_K_M
at 7K (+13, +11 %) where its Q6_K is +4 %: the GV100 runs Qwen's Q6_K faster than both (3017 against
2737 and 2742 prompt tokens a second), the decode costs read on the Q4_K_M file give them the other
order.

**Dense decode steps by quantization** (31.10, verification): mbatch.sh steps at 1, 2, 4 and 8 rows of
Qwen3.5 9B's Q3_K_M, IQ4_XS, Q4_K_S, Q5_K_M, Q6_K and Gemma 4 12B's Q4_K_M, Q5_K_M, Q6_K on seven
cards, the non-MTP GGUFs (speed_measured.json, 200 points: Gemma's 4 and 8 rows missing for four card
and quantization pairs whose windows never held them) against the decode estimate as it stood (predicted before the
measurement): rms 6.0 %, one row 3.0 %; by card 3.2 .. 9.7 % (the RTX 2080 Ti the 9.7). Open: at 8 rows
the estimate is 6 % slower on average (Gemma 4 12B on the RTX 4060 Ti -16 .. -18 %); the RTX 2080 Ti's
Qwen3.5 9B Q6_K at 2 and 4 rows +25, +20 % (the estimate faster).

**Qwen3.5 4B's prefill** (31.10, verification): another geometry of the same family (hidden 2560, FFN
9216, the 9B's heads, KV and GDN, tied embeddings), its Q4_K_M by its linears' formats, mpref.sh rows at
7K and 22K on eight cards predicted before the measurement: -6 .. +9 % on the seven (the RTX 5070 Ti the
+9, +7), the Quadro GV100 +13, +1 %. Facts as plan_facts derives them from the GGUF's metadata (prefill_measured.json).

**Long prompts** (31.10, verification): mprefl.sh rows at 41K and 82K tokens (the median of three
slices, master f8d4399d; the Quadro GV100 fd6e572c) of Qwen3.5 9B's Q4_K_M and Q8_0 and Gemma 4 12B's
Q4_K_M on seven cards against the estimate as it stood (the attention laws of DECISIONS 68 read up to
22K): 42 points, rms 5.1 %; the consumer cards -6 .. +10 % (the RTX 5090's Q8_0 the +10), the GV100's
Qwen -5 .. -14 % (its attention the share's, DECISIONS 70), its Gemma +3, -1 %.

**Long-context decode** (31.10, verification): mdecl.sh rows (one stream, 513 tokens after 7K, 41K and
82K-token prompts less the first token's time, the median of three; master f8d4399d, the Quadro GV100
fd6e572c) of Qwen3.5 9B's Q4_K_M and Q8_0 (KV int8) and Gemma 4 12B's Q4_K_M (KV and rings FP8 on
sm_89 and up, BF16 below, as the servers' logs state on the RTX 5090, 3060 and 2080 Ti) on eight cards
against the decode estimate as it stood (decode_measured.json, rows marked long, the context the
prompt + 256): Ada, Blackwell and Ampere 54 points, rms 3.1 %; an extra KV byte costs them 1.0 .. 1.16
of its time at the full DRAM rate (the estimate's 1 / kDramEta, 1.06). Open: the RTX 4070 Ti at 82K,
+6, +10, +15 % (measured twice; its 7K and 41K within 5 %). Turing reads int8 KV at 1.70 of its time
at the full DRAM rate (Qwen, both files, all spans: 1.62 .. 1.81) and Gemma's BF16 at 2.16, where the
estimate takes 1.0 and 3.38 (kKvReadFactor's BF16 row, read on Qwen at 22K): 9 points -12 .. +9 %.
The GV100 is +6 .. +24 % at 7K already (no decode row measured on it beyond the HBM2 share,
kDramEtaOf) and its spans are not monotonic (Qwen 4.4 then 0.9): 9 points +6 .. +35 %. The campaign
rows of 28.10 price Gemma on the RTX 3060 and 2080 Ti with FP8 KV, which the server no longer picks
below sm_89 (open).

## 71. Turing's decode attention bound by its SMs (31.10, measured)

**Decision.** A decode attention kernel that reads its KV below the DRAM rate on a generation has a row
of kKvSmRate (choice_constants.h): the bytes it reads a SM-clock at the board's reference clock, for
the family's kernel and the codec. A row's KV then costs the longer of its DRAM time and SMs x clock x
that rate, in place of kKvReadFactor's codec factor (read on another family's kernel). Rows: Turing,
Qwen3.5's int8 grouped kernel 3.58 B a SM-clock, Gemma 4's BF16 full-layer kernel 2.67, each for
the geometry it was read on (a full layer's head width, query and KV heads: 256 / 16 / 4 on Qwen3.5
9B, 512 / 16 / 1 on Gemma 4 12B; the grouped kernels' rows and tiles follow the group): another
geometry keeps the codec's factor.

**Why.** The long-context decode rows (DECISIONS 70's verification, Long-context decode) put the RTX 2080 Ti's KV at 1.70 of
its DRAM time on int8 and 2.16 on Gemma's BF16 where the estimate took 1.0 and 3.38. The nsys census of
one stream's decode at 7K and 82K (mdcen.sh) reads the kernels directly: per call, the 75K tokens
between add 423 us for 159 MB on Qwen's int8_kv_grouped_mma (376 GB/s) and 545 us for 153 MB on
Gemma's 512-wide full layer (281 GB/s): 61 and 46 % of the card's 616 GB/s, at the 1770 MHz the board
holds (sampled). The same kernels on the RTX 3060 and 4070 Ti reach 92 .. 94 % of their DRAM: the SMs,
not the DRAM, bound Turing's (68 SMs of 64 FP32 lanes; the 3060's 128 lanes a SM read 6.6 B a SM-clock
there, still DRAM-bound). The rate a reference SM-clock carries to Turing boards of other SM counts and
buses whose held clock is the same share of their reference (the 2080 Ti's 1.15; a power-capped board
such as the T4 holds less: its KV priced cheap); one card: transferred. That the SMs and not one row's
CTAs bound it is read on one stream only.

**Check.** The 9 Turing long rows -12 .. +9 % before, -4 .. +2 % after; Turing, Ada, Blackwell and
Ampere's 63 long rows rms 3.0 %. Turing's 12 short-context rows keep their stated rms (the KV term is
small there). speed_measured.json now names Qwen3.5 9B's and Gemma 4 12B's head geometry (as
choice_model_of does): its one-stream rows rms 4.73 -> 4.71 % (prefill 6.18 -> 5.67 %, DECISIONS 68's
tiles now read there), its dense steps 6.03 -> 6.05 %. Open: kKvReadFactor's Turing
rows were read on Qwen at 22K against int8 taken at the DRAM rate (now 1.55 of it on a 2080 Ti): its
BF16 3.38 for Qwen is that much low; Qwen3.5's MoE family (qwen3_5_moe_text) keeps 1.0 (its kernel
not censused on Turing); Volta's kernels (the GV100's census queued).

**The RTX 4070 Ti at 82K** (31.10, the long-context decode's open rows): the server's own decode rate
(mdecl2.sh, timings.predicted_per_second) repeats them (Qwen Q4_K_M 64.9, Gemma 51.1), while the nsys
census puts its attention kernel at the estimate's KV time (+2.67 ms a step against 2.66). Its clocks
sampled through the run: power-capped at 284 W in the 82K prefill, then 2760 MHz in the decode's first
seconds and 210 .. 825 MHz under a thermal slowdown (reason 0x20) for the rest, the GPU at 57 .. 65 C
(the memory's heat, not read): the board's cooling, not a law.

**Steps at a long context** (31.10, verification of DECISIONS 71 and the rows' KV term): mbatchl.sh
steps at 1, 2, 4 and 8 rows, each row its own ~18K-token prompt and 6000 tokens (the server's 5-second
windows whose mean batch is C, the median; such windows pool the C-row phase with the ends of the later
phases, so the context, the rows' mean prompt + 3000, holds within about 3000 tokens; row counts with
fewer than 4 windows left out), Qwen3.5 9B's Q4_K_M and Q8_0 on seven cards and Gemma 4 12B's Q4_K_M on
the five of sm_89 and up, predicted before the measurement (decode_measured.json, rows marked long from
mbatchl): 72 points, rms 3.2 %. The nsys census of the same steps (mdcenb.sh, 3000 tokens, Qwen
Q4_K_M, the int8 grouped kernel per call against every row's KV bytes) reads the KV term directly: the
RTX 2080 Ti 294, 322, 307, 308 GB/s at 1, 2, 4, 8 rows (78 .. 86 % of the 376 DECISIONS 71 reads at
82K: the rate holds at every row count, its gap at 18K not a fixed per-call cost, open), the RTX 5090
1256 .. 1496 GB/s and the 5070 Ti 697 .. 760 (74 .. 88 % and 82 .. 90 % of 0.946 of their DRAM rate).
Open: the 8-row steps where the estimate is slow (the 2080 Ti's Qwen Q4_K_M -9 %, the 5070 Ti's -8 %,
the 4060 Ti's -6 %): the rest of the step, not the KV (the 2080 Ti's 8-row step less its attention
kernels 13.1 ms against the estimate's 16.8; its K-quant weights at 8 rows reach 0.74 of the DRAM rate
against kRowsEta's 0.628, read 28.10 on an older build: the campaign is being measured again on master
f68eca34); the RTX 3060's Qwen Q4_K_M at 8 rows +14 % (its 4 rows +1 %). Gemma 4 12B at 8 rows on the
12 GB RTX 3060 and 11 GB 2080 Ti plans an 8,192-token KV and refuses the ~18K prompts (HTTP 400); its
server then segfaulted at exit (being reproduced).

**Volta's decode attention** (31.10, DECISIONS 71's census on the Quadro GV100, mdcenv.sh with the
cuda129x nsys that records Volta's kernels): Qwen3.5 9B's int8 kernel (int8_kv_key_major_kt) adds 247 us
a call for the 159 MB the 75K tokens between 7K and 82K add, 643 GB/s, 97 % of the 660 its HBM2 with
ECC holds (kDramEtaOf): the estimate's DRAM time, no row. Gemma 4 12B's BF16 full layer adds 707 us for
153 MB, 216 GB/s (25 % of 870): kKvSmRate's Volta row, 1.66 B a reference SM-clock (it took Ada's 1.06
BF16 factor before, a third of the time): the GV100's Gemma long rows +23, +35 % at 41K, 82K -> +8,
+8 %. Open: the GV100's step without its attention, +16 .. +19 % at
7K (its decode census 12.0 ms a step against the estimate's 10.1; its launches priced at Turing's
kKernelCost): the speed-model campaign at master f68eca34 runs on it too, for its own kKernelCost and
kRowsEta rows.

**The decode campaign at master f68eca34** (31.10, the constants measured again): sm_run.sh on eight
cards (plain decode at 1 / 2 / 4 / 8 streams of Qwen3.5 9B's Q4_K_M and Q8_0 and Gemma 4 12B's Q4_K_M,
the 28.10 method; IQ4_XS and IQ4_NL on the RTX 4060 Ti and 4070 Ti) and census.sh's nsys of one step at
1 / 2 / 8 streams on six (the RTX 4070 Ti's census rows and the IQ4 ones stay those of 28.10) in place
of the 28.10 rows; fit_decode.py derives kDecodeLaunches, kKernelCost, kRowsEta and
kDecodePredictionError from them (it now reads each generation's DRAM share, kDramEtaOf). Since 28.10:
the RTX 2080 Ti 3.5 .. 9 % faster (Turing's K-quant 8-row share 0.628 -> 0.691), IQ4_NL at 8 rows +14
and +10 % on the 4060 Ti and 4070 Ti (Ada's IQ4 8-row share 0.773 -> 0.824), the rest within 3 %;
Gemma's rows on the RTX 3060 and 2080 Ti now name the KV the server picks there (BF16, not FP8). The
RTX 4070 Ti's first campaign run was 4 .. 12 % slow under its thermal slowdown (reason 0x20, as the
82K rows above): measured again on a cooled board (thchk.sh, a 120-second rest, the throttle reasons
sampled) and those rows taken. The 4090's 8-row Q4_K_M step adds 16 mul_mat_q_stream_k_fixup launches:
small kernels, not weight reads. The estimate against the new rows: decode_measured.json's 100 rms
2.43 % (from 3.06), Ada 0.0226 and Blackwell 0.0170 stated; the long-context steps 2.97 % (from 3.19);
the 200 dense steps 5.81 % (from 6.05), their worst the 2080 Ti's Q6_K at 2 rows +27 % and the 3060's
long-context Q4_K_M at 8 rows +16 % (open). The Quadro GV100's 12 points stay out of the fit and its
census out of decode_census.json: its one-stream repeats spread 9 .. 11 % and its Q8_0 runs one stream
slower than two (open: measured again before Volta gets rows).

**The big models' steps at a long context** (31.10, verification): mbatchl.sh steps (each row its own
~18K-token prompt and 6000 tokens; the context the rows' mean prompt + 3000, within about 3000 tokens;
row counts with fewer than 4 windows left out) of Qwen3.6 35B-A3B's UD-Q3_K_S and UD-Q4_K_M and Qwen3.8
27B's UD-Q4_K_XL at 1, 2, 4 and 8 rows on the RTX 5090 and 4090 (the 5090's 35B 1- and 2-row phases
under 4 windows), and the 35B's UD-Q3_K_S at 1 and 2 rows on the 5070 Ti (its pool held three; the
others refused there), each row under the KV the server picked (its capacity line: the 4090's 35B
UD-Q4_K_M K8V4 and 27B NVFP4 to hold their context, int8 elsewhere), predicted before the measurement
(speed_measured.json, rows marked long): 22 points, rms 4.8 %, -13 .. +7 %. Open: the 35B's UD-Q4_K_M
at 4 and 8 rows on the 5090, -11 and -13 % (the estimate slower; the 4090's -1, -5 %): Blackwell's
kMoeRoutedEta was read on UD-IQ3_XXS and UD-Q3_K_S only. The fixture's older rows of these two models
on the 4090: its 35B UD-Q4_K_M steps of 30.10 (mbatch.sh) ran under K8V4 too (the server's capacity
line), now so named; kMoeRoutedEta's Ada rows refitted on them (fit_moe_decode.py, which now leaves the
long rows out): 0.928 / 0.911 / 0.806 -> 0.926 / 0.909 / 0.803 at 2 / 4 / 8 rows.

## 72. Volta's decode weight reads bound by its SMs (31.10, measured)

**Decision.** A weight class whose decode routes the SMs bound below the DRAM rate has rows of
kWeightSmRate (choice_constants.h): the bytes its reads reach a SM-clock (the reference clock) at 1, 2, 4
and 8 rows. Its weights then take the longer of their time at the generation's DRAM share and at SMs x
clock x that rate, in place of kRowsEta. Rows: Volta's K-quants, 4.41 / 3.90 / 3.15 / 2.45 B a SM-clock;
a class without its own row on Volta (IQ4, the codebook formats) takes them, transferred. Volta's Q8_0
keeps kRowsEta (its own rows, 0.952 / 0.871 / 0.730 in kDramEta's units) and Volta its own kKernelCost
(a weight-reading kernel 6.37 us beyond its bytes, a small one 5.06 us). One card: transferred, an
estimate only (Volta has no kReferenceCards row).

**Why.** Volta has no int8 MMA: its K-quants decode on the SMs at every width (R8's dp4a at one row,
ggml's vector kernel at 2-4, the HMMA tiles from five). The Quadro GV100's nsys census of one row
(80 SMs, 1627 MHz reference) reads it: Qwen3.5 9B Q4_K_M's and Gemma 4 12B's weight-reading kernels
527 and 523 GB/s, 80 % of the 660 its HBM2 with ECC holds, its Q8_0's 607 (92 %); per kernel R8's
Q4_K 86 %, its Q6_K 69 % (more decode a byte). The RTX 2080 Ti's reads, with an int8 MMA, hold
83-85 % of its DRAM in every format alike. Priced by kernels the GV100's residual came out by format
(Q8_0 6.4 us a kernel, the K-quants 13.3), and the Turing rows Volta took put its K-quant steps at
+6 .. +48 % (8 rows: Qwen +32, Gemma +48), Q8_0 within -6 .. 0.

**Measurements.** The GV100 runs hot under sustained load: 82-83 C, its clock 1447 -> 1140-1300 MHz
(reason 0x20, a software thermal slowdown) and its campaign points 8-17 % slow at random. Its rows are
a cool board's (thchk.sh: sm_bench.py decode after a 120-second rest, the clocks sampled; two runs
repeat within 1 %). Volta's node-level trace (the cuda129x nsys; the system one records no kernels
there) lengthens a one-row step by 2.7-3.7 us a kernel against the untraced step (Qwen Q4_K_M, Q8_0,
Gemma: 3.70, 2.71, 3.32); the census rows are taken less their own run's delta (the census gives the
split, the untraced step the total), one row only (at 2-8 rows the traced step departs unevenly).
Volta's graph appends Qwen3.5's int8 KV in a kernel of its own a full-attention layer (8 more small
kernels at one row; the launches keep the family's count). fit_decode.py derives every Volta row
(SM_BOUND: the class's census rows give no launch cost, its rates come from the cool steps).

**Check.** The GV100's 12 short-context points rms 3.4 %, worst 5.8 % (the Turing rows: up to +48 %);
the other generations' 100 points unchanged (rms 2.4 %). Open: the long-context rows (a cool re-measure,
mdecl3.sh, queued); a rate for V100 boards transfers by SMs x reference clock; Volta's MoE: its rest
by its own linears' class (rest_weights), its routed banks at kMoeRoutedEta's Ada shares capped by the
file's class rate (the same SMs decode them; no census); the 8 extra small
kernels a Qwen step are not launches the model counts (about 40 us, 0.3 %).

## 73. The worth prices the benchmark's request mix (#507, 08.11, measured)

**Decision.** A configuration's worth is -[(20/26) ln T(short) + (6/26) ln T(long)] - 25 KLD
(choice.cpp request_seconds; choice_constants.h kMixShortRequests, kMixLongRequests, kLongPrompt).
Short is the request the worth priced alone before: a 2048-token prompt and a 512-token answer. Long
is a prompt of the asked context less the answer, up to the benchmark's 24576 tokens, and the same
answer; where the ask leaves no prompt longer than 2048 (a context of 2560 or less), the long request
is dropped and the short one stands. The asked context is the largest of the task's contexts (the
scorer prices every candidate once, for the contexts in turn). The plan's `choice.task` carries
`long_prompt` and the two weights; its `why` reads "N s on the request mix: 20 of 2048+512, 6 of
L+512 tokens"; the quant rows' `estimate.request_seconds` is the same mix for the asked context.

**Why.** On the RTX 4060 Ti with Qwen3.6-35B-A3B UD-IQ3_XXS, one stream, the choice kept BF16 KV
and an FP32 state, and the user who asked for 32K of context got the default that is 1.58 ms a step
slower there than INT8 KV and an F16 state (issue #507: KV 1.270 -> 2.611 ms and the state 0.242 ->
0.484 ms a step at 32K against 0.089 -> 0.184 ms and the same state at 2304 tokens; decode 97.8 against
84.7 tok/s at 32K, 110.6 against 106.7 at 2304). The speed model is right (on the RTX 4090 it runs
10-20 % over the measured difference at 2.3K and 22K); the request it priced is the gap: one
2048 + 512 request decodes at a depth of 2304 whatever the context asked, and there BF16 / FP32
wins by 0.0025 worth (INT8 / F16 wins by +0.018 at 8192 and +0.025 at a 32K request). The asked
context is the only statement the user makes about their requests.

**The weights.** 20 and 6 are the request counts of the project's published benchmark
(docs/performance/methodology.md, tools/bench/perf_matrix.py: twenty short chats answered with up to
512 tokens, six prompts of about 24K tokens), the mix DECISIONS 50 takes the weights of our
decisions from. A convention from the benchmark, not a fit. The mean is geometric, as the worth is
in ln T: a configuration 10 % faster on either request gains the same, whatever the request's
length.

**Not A, not B** (the study of 11 models x 7 cards x {8K, 32K, 131K} x C {1, 4}):
- A, the short request decoded at a depth of max(2304, asked / 4): not a request anyone sends (the
  prefill of 2048 and a decode at the depth of a prompt it never read). It changed one decision of the
  grid (the one C changes at 32K below), and only by the depth it was given.
- B, one request whose prompt is half the asked context (at least 2048): at 131K it prices a prompt of
  65536 for every chat. Qwen3.6-35B-A3B on the 4060 Ti at 131K dropped its DFlash drafter (decode at
  the plan's displayed depth, a quarter of the asked context, 244.6 -> 97.3 tok/s, a plain FP8 KV in its place); at C = 4 it took the larger
  quantization where the benchmark's chats do not need it (Qwen3.5-9B on the 4070 Ti at 8192: Q6_K ->
  Q8_0, decode 60.1 -> 49.6 tok/s, KLD 0.0104 -> 0.0042; on the 4060 Ti at 131K UD-Q5_K_XL -> Q8_0);
  and it moved Qwen3.5-4B / 9B at 131K from INT8 to FP8 KV, on the cost of a 65536-token prompt no
  chat sends.

**Scope.** The worth decides only where a generation has a reference card and the constants behind the
accuracy terms rest on two cards: the Ada reference card (RTX 4090) today. Every other board keeps the
family's defaults; the worth is still computed there for the estimate it shows (`request_seconds`
changes everywhere, the choice only on Ada).

**Changed defaults** (all 462 groups of the study, 26 decisions change; the rest are the same). The
4060 Ti 32K row of Qwen3.6 is the quant of the grid (UD-Q3_K_S), whose default is INT8 already;
the issue's UD-IQ3_XXS case is pinned in tests/test_choice.cpp
(prices_the_request_mix) on the Ada reference card's facts (the RTX 4090, whose decision every Ada board
takes; not on a 4060 Ti board): a 32K ask chooses KV int8 / state f16 / chunk 4096, a 2560 ask keeps
BF16 / FP32. A 4060 Ti's `--plan` for it gives the same (checked on 08.11).

| Model | Card | Context | C | Before | After |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B | 4090 | 32768 | 1 | KV bf16, state f32, chunk 2048 | KV int8, state f16, chunk 4096 |
| Qwen3.6-35B-A3B | 4070 Ti | 32768 | 4 | KV int8, chunk 1024 | KV fp8, chunk 2048 (a near tie, below) |
| Qwen3.6-35B-A3B | 4060 Ti | 8192 / 32768 / 131072 | 1 | chunk 2048 | chunk 4096 |
| Qwen3.6-35B-A3B | 4060 Ti | 131072 | 4 | chunk 2048 | chunk 4096 |
| Qwen3.6-35B-A3B | 4070 Ti | 8192 | 1, 4 | chunk 2048 | chunk 4096 |
| Qwen3.6-35B-A3B | 4070 Ti | 32768 / 131072 | 1 | chunk 2048 | chunk 4096 |
| Qwen3.6-35B-A3B | 4090 | 8192 | 1, 4 | chunk 2048 | chunk 4096 |
| Qwen3.6-35B-A3B | 4090 | 32768 | 4 | chunk 2048 | chunk 4096 |
| Qwen3.6-35B-A3B | 4090 | 131072 | 1 | chunk 2048 | chunk 4096 |
| gemma-4-26B-A4B | 4060 Ti | 8192 / 32768 / 131072 | 1 | chunk 2048 | chunk 4096 |
| gemma-4-26B-A4B | 4070 Ti | 8192 / 32768 | 1 | chunk 2048 | chunk 4096 |
| gemma-4-26B-A4B | 4090 | 8192 / 32768 / 131072 | 1 | chunk 2048 | chunk 4096 |
| Nemotron-3.5-30B-A3B | 4090 | 131072 | 1 | chunk 2048 | chunk 4096 |
| gpt-oss-20b | 4060 Ti | 8192 | 1 | chunk 1024 | chunk 2048 |
| gpt-oss-20b | 4090 | 8192 | 1, 4 | chunk 1024 | chunk 2048 |

The chunk changes are the MoE chunk shares (kMoeChunkShare): a 24K prompt fills the wide chunk
that a 2048-token prompt only half fills, so the prefill of the long request picks it by speed (worth
+0.0001 .. +0.0055; a chunk has no accuracy term). Their decode at the plan's displayed depth and KLD do not
change. The KV and state changes: the 4090 at 32K, decode at the plan's displayed depth (a quarter of the asked context, 8192 here) 484.0 -> 502.2 tok/s for
KLD 0.0238 -> 0.0250 (the speed gain is worth more at lambda 25); the 4070 Ti at 32K with four
streams (UD-IQ1_M), 127.1 -> 126.8 tok/s and KLD 0.8898 -> 0.8903, is a near tie, checked on
08.11 with `--plan` (resolution 0.0226 in worth): the chunk 2048 wins by speed on the long prompt, but
INT8 KV with a 2048 chunk (and with 4096) does not hold 32768 tokens for four streams (`no_fit`, own
context 0: the wider chunk's workspace), so FP8's bytes buy the chunk. Against the pick, INT8 alone
(chunk 2048, does not fit) is +0.0165, the chunk 1024 with FP8 -0.0173 (`within_resolution`), K8V4
-0.0451; the old pick, INT8 with chunk 1024, is about -0.001 (the sum of the two single-axis gaps; not
scored on its own): inside the resolution, the point estimate decides. Dense models, the other families and every card without a reference card keep their
defaults (Qwen3-8B, Qwen3.5-4B / 9B, Qwen3.8-27B, gemma-4-31B and -12b, Muse-Glimmer: no change).

## 74. ggml's matrix kernel takes the column tile of least work where the generation row says so (#524, 08.11, measured)

**Decision.** Where the generation row has `mmq_work_tiles` (GA10x: RTX 3060, 3090; Ada: RTX
4070 Ti, 4090; GB20x: RTX 5090), a prefill product on ggml's matrix kernel of a format the grids ran (Q4_K and Q6_K, the
linears of the Q4_K_M model measured: `mmq_columns::work_tiles_format`) takes, among J = 16, 32, 64, 80, 96, 128, the width
whose tiles cost least, ceil(t / J) x (f + (1 - f) J / 128) of a 128-column tile's K steps, the
narrower on a tie; f is the row's `mmq_tile_fixed` (GA10x and Ada 0.20, GB20x 0.10). Every other generation,
and every other format there, keeps J = 16, 32, 64, 128 and the fewest tiles. The kernel's `select_launch`, the estimate's
`mmq_linears_seconds` and cost_route's MMQ term (generic_cost.cpp, which priced continuous 8-column
steps: 144 tokens as two 128-column tiles) read the one table (core/mmq_columns.h). J = 112 is not
instantiated.

**Why.** A tile is 128 weight rows x J tokens over the whole K; the rows' decode is the same for every
J and the MMA, the y tile's loads and its share of the epilogue are in J, so a tile costs a fixed
part plus a part in J. A slice of 144 columns on two 128-column tiles pays for 256; two 80-column
tiles pay f + 0.625 (1 - f) of each. The part in J is no fixed fraction of a card: the int8 MMA alone
is 4096 of a GA10x Q4_K tile's 10600 SM-clocks a 256-value K step (1024 MMAs of 4096 MACs at 1024
MACs a clock), a generation with a higher MMA rate (ga100) has a smaller part in J and a larger
fixed share, so the share is measured per generation on its cards, not carried: the forced-J grids
(8 widths x 21 slice sizes, N = 16..512, Qwen3-8B Q4_K_M, `--no-prefix-reuse`, four requests a
point) give the regret of the model's picks against the best width of the set as a function of f:
RTX 3060 0.00 % at 0.25-0.30 (0.21 % at 0.15-0.20), RTX 3090 0.00 % at 0.15-0.20 (0.28 % at
0.25-0.30), RTX 5090 0.06 % at 0.10 (0.31 % at 0.05, 0.45 % at 0.15-0.20); 0.43 (the RTX 4060 Ti's
point, DECISIONS 69) costs 0.28 %, 0.70 %, 1.0 %. GA10x takes 0.20 (the two cards' common best
range), GB20x 0.10 (one card: the RTX 5070 Ti was busy). Ada joined on 09.11 by its own grid
(RTX 4070 Ti, the same 8 widths x 21 slices): 0.07 % at 0.15-0.20 (0.14 % at 0.25-0.30, 0.90 % at
0.10, 1.72 % at 0.05, 0.17 % at 0.43): Ada takes 0.20, GA10x's value; its best widths are 80 for
144..160 and 320 tokens, 96 for 176..192, 288 and 448, 128 for 208..256 (so Ada gains less than
GA10x there: predicted -14 % at 144..160, -10 % at 176..192, -5.9 % over the 144..256 mix). A second
Ada card, the RTX 4090, confirms it: 0.18 % at 0.15-0.20, 0.01 % at 0.25-0.30, 0.47 % at 0.10, 1.23 %
at 0.05, 0.34 % at 0.43, the same best widths. Measured on the RTX 4070 Ti (A B A B, master against
the work table, three rounds of four requests): 136..160 tokens 58.8..59.1 -> 50.2..50.6 ms
(-14.5 %), 176..192 -9.7..-9.9 %, 200 -4.9 %, 208..256 within 0.2 %, 264..288 -11 %, 96 -7.1 %,
128 and 320..512 within 1.1 %; the 144..256 mix -4.4 % (predicted -5.9 %). Turing
(RTX 2080 Ti) was not run over the widths: it keeps the fewest tiles, a row joins by its own grid.
The RTX 5070 Ti prefills Q4_K / Q6_K on W4A8 tiles, never on ggml's matrix kernel: GB20x's row
changes nothing there (A B within 0.3 %).

**Measured** (A B A B, three rounds of four requests, the same binary with `old` and `new` tables):
RTX 5090 (f 0.10) 144..160-token prompts 25.1..25.3 -> 20.9..21.0 ms (-17 %), 136 -13 %, 176..192
-11 %, 264..288 -13 %, 320 -8 %, 96 -8 %; 200..224 -2 %, 256, 384, 512 unchanged; the 136..256 mix
25.3 -> 23.2 ms (-8.3 %). RTX 3090 (f 0.20, the final table): 144..160 59.8..59.9 -> 48.5..48.6 ms
(-18.8 %), 136 -15.8 %, 176..192 -12.5..-12.9 %, 264..288 -13.3 %, 320 -5.6 %, 96 -10.5 %, 448
-2.9 %; 128, 200..256, 384, 512 unchanged; the 136..256 mix 60.4 -> 55.1 ms (-8.7 %). RTX 3060
(against master, f 0.43 and without J = 112, whose picks differ from f 0.20 only at 289..320 and
448): 136..160 tokens 141.9..143.0 -> 114.4..115.6 ms (-19 %), 168..192 -14..-12.6 %, 264 / 288
-11 / -13.6 %, mix 145.1 -> 133.2 ms (-8.2 %, predicted -7.8 % before the measurement).

**Widths.** 80 and 96 carry the gain. J = 112 was 6 % slower than 128 for one tile of 97..112 columns
on the RTX 3060 (99.8 against 93.8 ms) while the model priced it cheaper, and the 5090's grid shows
it no better than 128 for 97..128 columns: not instantiated. 48 adds 0.1 %. The 80- and 96-column
kernels are compiled only for the architectures whose row takes them (`work_tiles_arch` in
ggml_mmq_internal.cuh, checked against the table by a static_assert; the skip is the kernel's own
unused-specialization exit in mmq.cuh), so Turing, Hopper and the others keep their code size.
A width costs about 0.2 MB and 1.1 s of compile a format and architecture it is built for.

**Numerics.** A product's sums depend on the column tile count (stream-k splits the K steps
differently), as they already did between a prefill chunk of 128 and 1024: on natural text the mean
|logprob| difference old vs new is 0.000-0.03, old build's chunks 128 vs 1024 0.003-0.026.

**Not done.** Turing, Volta and Thor rows (own grids); the A10; other formats than Q4_K and
Q6_K (the Q4_0 and IQ decodes give other fixed shares: they keep the fewest tiles until their
grids; IQ4_XS and Q2_K joined some generations by their own grids, DECISIONS 90); the RTX 5070 Ti
and 5060 Ti prefill Q4_K / Q6_K
on the W4A8 tiles, not this kernel, which steps the same way (RTX 5060 Ti 104 -> 107 ms from 144 to
256 tokens): its 64 x 64 against 128 x 64 tile steps need their own grid.

**Turing, predicted, to verify (#524).** RTX 2080 Ti (sm_75, 68 SMs, 64 KiB of shared memory): f 0.20,
best range 0.15-0.25. This is an assumption, not a derivation: 0.20 is a value measured on other cards,
assumed for Turing because its int8 tensor rate per SM is theirs (2048 ops a clock, `s8` 2048 on both
rows) and the K-quant decode runs on the same 64 int32 lanes. The measured ones split two against two:
RTX 3090 and RTX 4070 Ti are best at 0.15-0.20 (0.28 and 0.07 pp less regret than at 0.25-0.30), RTX
3060 and RTX 4090 are best at 0.25-0.30 (0.21 and 0.17 pp less than at 0.15-0.20), so the neighbouring
buckets around 0.20 differ by 0.07-0.28 pp of mean regret and the regret of one visit cannot separate
them. The two facts do not fix f either: GB20x has the same `s8` and the same Q4_K / Q6_K tile
configuration and was best at 0.10 alone (0.06 % against 0.31 % at 0.05 and 0.45 % at 0.15-0.20). The
grid therefore MEASURES f: a least-squares fit of the work law, T = C_N + a x tiles x (1 - J / 128) +
b x tiles x J / 128 with one constant per size, over all its cells gives f = a / b with a bootstrap
interval over the width runs (every width is measured twice, 16..128 then 128..16, so a drift in time
does not line up with J), printed beside the predicted range 0.15-0.25: an interval wholly outside it
refutes 0.20, wholly inside it stands, across an edge it is undecided, and a lack-of-fit ratio (the
residual, after one fitted offset per server run that takes the drift between the runs, against the
cells' own request noise) above 3 means the law does not describe the card and gives no verdict on f.
These criteria are fixed in the kit's header before the run (`tools/bench/mmq_width_grid.py`,
`CRITERIA`). The regret per bucket of the table of picks is printed
as a report only: on the kit's own sizes it cannot tell 0.10 from 0.30, and the regret is taken
against the six widths the table picks from (J 48 and J 112 are measured too, and shown apart: they
win some sizes by padding whatever f is). Turing holds one block per SM at every width where
sm_86's 100 KiB holds two up to J 64 (shared memory only; registers per thread are not checked),
which can raise the fixed share of the narrow tiles. The Q4_K / Q6_K tile is 42 048 B (J 16) to
57 856 B (J 128), 38 912 B of weight rows plus the y tile and ids (`tile_shared_bytes`; the J 128
values are pinned in `tests/test_choice.cpp`): all eight widths fit 64 KiB (Q2_K's 128-column tile,
70 144 B, does not: `widest_tile` 64, it keeps the fewest tiles). On 68 SMs a 4096-row product (32 row
tiles) with two column tiles is 64 CTAs, 94 % of one wave, for 2 x 128 and for 2 x 80 / 96 alike, so
at 129..192 columns the saving is padding, not waves. The grid's sizes are prompt tokens and the
kernel sees tokens - k columns (k assumed 7, to be measured by the kit's `kprobe`); the older grids'
N were columns. The predicted A/B below is in columns, the bracket of the measured cards, not a
derivation: 144..160 columns -14..-19 %, 176..192 -9..-13 %, 208..256 within 0.5 %. The A/B's new arm
does not move the host cost model: route choice stays on the production table. The Turing row keeps
the fewest tiles until `tools/bench/run_524_turing_grid.sh` (forced-width grid, then the A/B; the
widths come from a bench-only patch that is never merged into the kernel) has run on an RTX 2080 Ti
and the grid agrees. Nothing is changed by this note. (The grid ran on 10.11: the work law does not
fit this card, and Turing takes the launch law of DECISIONS 78 instead of an f.)

## 75. Inside the speed estimate's resolution the more accurate candidate wins (#301, 09.11, rule; not yet run on the stands)

**Decision.** `choose()` finds the best worth (the anchor). A candidate whose request time on the
reference card is longer by no more than the resolution of their comparison (the generation's
decode rms, `ln` of the time ratio; since #618 the band of the wider basis of the two estimates,
`resolution_of`: own, the measured carry for a generation without its own error, or the largest
carry, assumed, where no carry onto those estimates was measured; resolved at its full width where
it decides, else at its own floor, `resolution_width`; `Choice::resolution` reports the best
worth's band) is indistinguishable from it in speed, so the speed term does not rank them; the
accuracy term does. The order is the one of the cross-quantization band (DECISIONS 60): a candidate
wins only if its modelled KLD is lower than the anchor's by more than `kWorthTie`; the lowest KLD
first, then the fewer seconds (beyond `kWorthTie`; equal KLD: the drafters of one set of storages,
#918), then the lowest canonical index; otherwise the anchor stays (`resolve_within_resolution`).
Context beyond what was asked is headroom (DECISIONS 73) and does not count, so an equal-KLD
sibling (a narrower chunk, plain against a drafter, BF16 against INT8 at 8K) never moves the pick.
A NaN KLD never wins. Without a reference card the resolution is 0 and nothing changes.

Only a band that rests on two or more lab cards decides (`Resolution::decides`: an own row today;
Ada's three cards, Blackwell's two). The carries onto GA10x, Turing and Volta are each the
residuals of one lab card (RTX 3060, RTX 2080 Ti, Quadro GV100), and the largest carry stands in,
assumed, where nothing was measured. Such a band is never narrower than the own one it widens, but
widening is not conservative here: a wider band lets a more accurate and slower candidate displace
the best worth, up to 72 % slower at the largest carry. Nor is falling back to the best worth: the
estimates are indistinguishable at least within the own band, so a pick below it would rest on a
one-card point estimate. So each comparison the rule weighs, the best worth against a candidate,
takes the band of the wider basis of the two estimates: where either is not own (on Ada: an
unmeasured weight class, the exact route's prefill or the BF16-KV prompt kernel, rows of one Ada
card), the band does not decide and the comparison is resolved at its own floor (2.26 % on Ada),
never beyond. On a compute capability with no generation row the floor is the lent generation's
own band (cc 13.0, priced from Blackwell's rows: 0.0170), not the lender's. A moved pick is never
dominated on both axes by an eligible candidate: among those no slower and strictly more accurate
than it, or as accurate and faster (#918), the lowest KLD, then the fewer seconds, then the lowest
index, takes it, which may lie beyond its own comparison's width (`explain` says so; with equal
widths, as today, it moves nothing). The index alone had handed an equal-KLD pick to the earliest
listed drafter, often plain decode (#918). The worth itself still
ranks by point estimates (their error per basis is the cost model's work, #613). With
`Gates::typed_resolution` closed, the old single number weighs every comparison as before (#618).

`Choice::resolved_within_resolution`, `anchor` and `anchor_worth` record the move; the `why` line
says it, and `explain` lists the anchor as `within_resolution` with a positive `worth_delta`. The
cross-quantization band (plan_quants.cpp) sorts and bounds the rows by `anchor_worth` (the band's
top is the best anchor) and admits and ties them by the worth of the configuration each serves, so a
moved row trails the top by at most one band in all. Candidates that can
move: a KV codec or activation mode of the same worth class with a strictly lower KLD that is less
than the resolution slower; the chunk and the drafter carry no KLD term and never move.

Regret against recorded measurements: `tools/bench/selection_regret.py` and `regret_collect.py`
(held-out observed regret). Left: run them over the stands' route sweeps for the moved picks.

## 76. The vector kernel's T = 4 loss on Ampere: an instruction count orders the cards but does not reproduce the size; the gated pairs stay on the band (#521, 09.11, analysis; gated pair not measured)

**Decision.** No route change and no rule. #560's bounded twin took the part of the loss that has a
counted saving; by elimination the rest is expected in the gated gate/up launches, but that is not
measured: the issue's data has no gated-shape row. A rule would move calls nobody timed, and the
only gated-shape timings at hand (earlier tuner files, below) say the sign depends on the shape, so
the candidate rule is not supported as stated. The measurement that is missing is a kit,
`tools/bench/run_521_gateup.sh`, not run on a card yet (run on seven cards since: DECISIONS 91).

**Where the numbers come from.** The measured numbers of this entry (the gains and losses, the 47 %,
the end-to-end +1.6 % and +2.8 %, the per-T slopes) and the SASS count "105 + 37 T" are the ones
recorded in the text of issue #521. They are not committed as rows: no route-tune table, fixture or
log holding them is in the repository, and the SASS count has no tool output here either. They have
no reproduction path in the repository; the kit above measures only the missing gated-pair timings
(two shapes, T = 2..4). The ratios and rho below are computed from
`src/core/data/gpu_facts.json`: ratio = SMs x boost GHz / (gbps x bus bits / 8) and rho = 37 / (1152
x 4 x ratio). Reading of the constants, which reproduces the table's rho: 1152 is the bytes of one
2048-weight Q4_K slice (2048 x 4.5 bits / 8) and 4 the warp instructions an SM issues per clock
(four schedulers), so rho is the added instruction time per T as a share of the DRAM time of the
same slice. The instruction count 37 per T is the sm_86 / sm_89 one.

**Candidate cause.** The vector kernel's slice loop is 105 + 37 T warp instructions per 2048 weights
(SASS, sm_86 and sm_89 alike; no other architecture was counted); 16 T of them are dp4a, which the
issue puts on the half-rate INT pipe (not verified here); the register MMA's loop has no T term. If
the instruction cost per weight is the same on every GA10x/AD10x card, what differs is the DRAM time
it hides behind: per T the kernel adds rho of the DRAM time. This is a candidate, not an established
cause.

| card | SMs x GHz / (GB/s) | rho per T | a16 gain, T = 4, pre-#560 | against measurement |
|---|---|---|---|---|
| RTX 3060 | 0.138 | 5.8 % | +5.4..6.9 % | same order; not the same quantity |
| RTX 3090 | 0.148 | 5.4 % | +4.6..7.9 % | same order; not the same quantity |
| RTX 5060 Ti | 0.207 | 3.9 % | +0.9..1.9 % | 2 to 4 times too high (see below) |
| RTX 4090 | 0.320 | 2.5 % | -1.3..-2.3 % (vector wins) | wrong sign: gain predicted, loss seen |

What the table shows. "Same order; not the same quantity": rho is a per-T kernel increment, the
measured column an end-to-end gain at C = 4 that included the CTA-residency step (below), so the
rows compare a term with a level. Ordered by the ratio the four cards come in the order of the
measured gains (3060 and 3090 high and not separated, 5060 Ti low, 4090 negative), so the count
ranks them. It does not reproduce the size: the 5060 Ti is predicted two to four times above what
was measured. rho is positive for every card, so it predicts no sign by itself; on the 4090 the
measurement is the opposite sign. The sign comes from the crossover with the register MMA and from
the CTA-residency term (below), which are in issue #521 and not in this entry. The 5060 Ti row
applies the sm_86 / sm_89 instruction count to an sm_120 card, which was not counted.

The per-T slope: the measured slope is 1.41 times the count on the 3090 (2.7 us measured / 1.92 us
counted) and 1.33 or 1.21 times on the 4090 (1.1 or 1.0 us measured / 0.83 us counted), with rho
from the registry ratios above (an earlier version said "1.4-1.6 times on both"; that came from
older, wrong ratios). So the model under-predicts the slope by 41 % on the 3090 and by 33 or 21 % on
the 4090. An account made after the measurements, and untested: counting the 16 T dp4a as double (53
per T instead of 37) gives 2.75 us on the 3090 (measured 2.7) and 1.18 us on the 4090 (measured 1.1
or 1.0). It is not used in rho, and it should be checked on a card not yet looked at before anyone
relies on it. These are mismatches: the model is wrong there until a term explains them; nothing
here smooths them.

A second term, CTA residency (85 registers: 5 CTAs of 128 threads per SM against 7 at 72), explained
the 3090's jump at T = 4 and was taken in #560 for the plain non-gated instance. On the 3060 the
end-to-end prediction before the measurement was +5..6 % at C = 4; after #560 it measured +2.8 % on
Gemma 4 12B and +1.6 % on Qwen3.5-9B: a miss by about two on the first (5..6 / 2.8 = 1.8-2.1) and
three to four on the second (5..6 / 1.6 = 3.1-3.8). An account made afterwards, 47 % of Gemma's
decode parameters x 6 % = 2.8 %, gives the first figure; it is not a prediction, and it does not
give the second model's 1.6 % (its share of the twinned shapes was not split per shape).

**Open.** The gated launches (about half the weight bytes) keep the unbounded instance; a bound
there costs registers (110 for 3 columns) or spills. The candidate rule was "T <= 3 for a gated pair
where SMs x clk / BW is under a threshold". It is a candidate, not adopted, and the data at hand do
not support it as stated. Its threshold lies between two measured cards (3090 loses at 0.148, 5060
Ti ties at 0.207), so it is anywhere in that bracket, and the bracket holds the RTX 2080 Ti 0.171,
3070 0.177, 5070 0.179 and 5070 Ti 0.192 among others. Both boards that lose are Ampere and both
that do not are Ada or Blackwell, so on four cards the ratio and the generation cannot be told
apart.

Earlier route-tune files for the RTX 3060 (route files of 08.11, rows labelled a8; the build and
provenance were not verified, and they hold no twin rows for these shapes) time the gated vector
launch and the register-MMA schedules, so gated against the best register-MMA schedule can be read
over 8 files:

| shape (n x k) | T = 2 | T = 3 | T = 4 |
|---|---|---|---|
| 12288 x 4096 | -4.7..-5.7 % | -3.9..-4.2 % | -0.9..-1.8 % (gated wins throughout) |
| 15360 x 3840 | +0.5..+0.9 % (about one tick) | +2.9..+3.4 % | +4.4..+6.2 % (gated loses from T = 3) |

(gated / register MMA - 1; the tuner's r8 schedule is faster than both at T = 2 on both shapes.)

What these files can carry. The tuner's event timer ticks at 1.024 us (source:
`src/ops/generic/route_tune_tool.cpp`, comment at the sample loop) and a decode-width median is
divided by the number of weight copies (3 on these shapes' swiglu rows), so one median moves in
steps of 0.34 us, and a gated-minus-register-MMA difference of about one tick (1.024 us) or less is
not a result. In microseconds the differences over the 8 files are: 12288 x 4096 -8.9 .. -10.6
(T = 2), -7.2 .. -7.9 (T = 3), -1.7 .. -3.4 (T = 4); 15360 x 3840 +1.0 .. +1.8 (T = 2), +6.1 ..
+7.2 (T = 3), +9.2 .. +13.0 (T = 4). So the T = 2 sign of 15360 x 3840 is not supported: three of
the eight files differ by exactly one tick and a fourth by 1.045 us. The T = 4 cell of 12288 x 4096
(1.7 us at the least) is under two ticks, so its sign is weakly supported. What stands: at T = 3 and
T = 4 the two shapes have opposite signs, by 1.7 us or more in every file. The table's earlier
note, "gated loses from T = 2", is withdrawn: on 15360 x 3840 gated loses from T = 3, and at
T = 2 the difference is at the timer's resolution. These files are 8 runs, not paired passes, and
their build and provenance were not verified. A single per-card ratio with a cut at T <= 3 fits
neither shape in the same way: the sign depends on the shape. The candidate needs a shape term, and
no rule is adopted here; the kit prints the shapes side by side on a known build and its criterion is a verdict pattern per shape, not a threshold.
Nothing is fitted to these files.

What the candidate would move, over all 113 rows of the registry (`gpu_facts.json`): at 0.17 it is
57 rows, about half the registry, of which two boards were measured (the RTX 3060 and 3090); the
other 55 would be moved on the strength of a ratio alone. By family: 19 GA10x (cc 86: RTX 3050,
3060, 3060 Ti, 3070 Ti, 3080, 3080 Ti, 3090, 3090 Ti and the laptop 3060 rows, A2, RTX A4000,
A5000), 13 Turing (GTX 1650 / 1660 variants, T400 / T600 / T1000, RTX 2060 / 2070 / 2060 SUPER /
2070 SUPER), 8 GA100 (A30, A100, A800), 7 Hopper (H100, H200, H800), 6 Volta (V100, GV100), 3
consumer Blackwell (RTX 5060 and the 5080 Laptop rows) and 1 data-center Blackwell (B200); 8 of the
57 rows are `target: false` (the 7 Hopper and B200). Across the bracket the count runs from 42 rows
(a threshold just above the 3090) to 76 (just below the 5060 Ti). The instruction count was taken on
sm_86 and sm_89 only, so the domain of any such rule is GA10x (cc 86) until another generation is
counted and measured; the 38 rows of other families under 0.17 are outside what any number here
supports.

Whether the gated pair at T = 4 is better as two non-gated launches or as the register MMA is
untimed. Next: the kit on the 3060 (both shapes, T = 2, 3, 4) before any code, with a 3090 and a
4090 or 5060 Ti as controls. Its limit: for gate and up of one format production runs one gated
launch (`ggml_vec_gated_pair`; StoreF32 then GateProduct is the mixed-format path only), so the
two-launch alternative has no production sequence to time. The kit prints 2 x a single launch as an
estimate of it: expected high by about one activation quantisation, and it omits the FP32 plane
write and read of the real two-launch form. Its verdicts name which alternative carries a result
(`alt(rmma)` is measured, `alt(twin)` rests on the estimate). The kit's verdict floor is the timer's
raw tick, 1.024 us (observed on the consumer boards and GV100 and recorded in a comment of the
tuner's source; used as the bound on one median step, and a difference of exactly one tick gets no
verdict). Two passes are two samples, not a confidence range: a cell within a few microseconds of
zero (12288 x 4096 at T = 4, 15360 x 3840 at T = 2 on the old files) needs more passes before it is
read as a verdict.

## 77. Small-T eta re-read from the fit of the shipped registry: ada 0.160, gb20x 0.160 (#688, 10.11, fitted)

54 and 56 recorded ada 0.148 and gb20x 0.165. `tools/fits/round_cost/fit_eta.py` on the shipped
registry now fits ada 0.160 (64 rounds on three cards: RTX 4070 Ti, RTX 4090, RTX 4060 Ti) and gb20x
0.160 (30 rounds on RTX 5070 Ti and RTX 5090); the rows of `kSmallTEta` were not re-read when the
registry grew. Both values stay fitted constants: no fact derivation has been found (54).

**Decision.** The rows are the tool's fit at 3 decimals, and `tests/test_round_cost_eta_fit.py`
fails when the shipped registry and the rows disagree, so a registry refresh re-reads them.

Leave one card out: ada 0.152 .. 0.180 (without the RTX 4070 Ti, which carries 48 of the 64
rounds), gb20x 0.159 .. 0.163. The hold-out in the header comment: ada -3.9 / +2.0 / +1.2 %, gb20x
+3.2 / +3.8 %. The third decimal is a near-tie of the 1 % grid, and the fit is sensitive: every Ada
measurement scaled by 1.005 or 0.995 moves it to 0.154 or 0.167.

What moves: over every board of `gpu_facts.json` and every registry target with round facts
(about 10 400 chosen pairs), 53 picks on 33 boards change. The mode (MTP or DFlash) never changes;
the depth does (Ada deeper, Blackwell shallower), and 4 cases switch speculation on or off where a
section's speed-up sits near 1.0 (L40 and L40S with an IQ3_M MoE target, an AD107 board with
gpt-oss-20b, RTX 5060 with a Gemma 4 MTP target).

**Re-read 2026-12-07 (#1452).** #1441 re-tuned the Qwen3.6 RTX 5070 Ti pair; the fit is now gb20x 0.157 (leave one card out: 0.155 .. 0.163; hold-out +3.5 % RTX 5090, +3.4 % RTX 5070 Ti; the plan's pick on the other card's pairs within 2.7 % of the measured best). The row and `fitted_holdouts.h` follow it.

## 78. Turing's column tiles priced by the launch they run (#524, 11.11, measured)

**Decision.** On Turing (the generation row's `mmq_launch_law`, `core/generation.h`) ggml's matrix
kernel takes the widths of the work table (16, 32, 64, 80, 96, 128; the 80- and 96-column kernels
are now built for sm_75) for Q4_K and Q6_K and ranks them by the launch each one runs, not by its
tile count:

    cost(J) = U(J) x u(J) x (stream-k ? s : 1) + F(J) x (fixup bytes / DRAM rate + L)

U(J) is the longest CTA's units (a unit: one 128-row x J-column tile over 256 K values) by the
kernel's own partition: a tile a CTA where the grid fills its last wave of SMs to 90 %, `waves x
K / 256`; else stream-k over min(SMs, units) CTAs, `ceil(tiles x K / 256 / CTAs)`. F(J) is 1 where
the CTAs do not divide the tiles (the fixup kernel runs). The fixup's bytes are counted from the
partition: every partial tile (128 x J FP32) read once, and every output tile they land in read
and written once (the CTA's own write of its partial is the tile kernel's, inside s). The DRAM rate
is the board's facts (352 bits at 14 Gbps: 616 GB/s on the RTX 2080 Ti). `core/mmq_columns.h`
holds the rule (`launch_of`, `fixup_bytes`, `launch_seconds`, `width_cost`); `select_launch` ranks
by it and takes its CTA count and fixup from `launch_of`, and the estimate (`mmq_linears_seconds`)
prices the same launch, the format's 128-column K step (`kMmqTileCost`) scaled by the law's unit
share. `test_route_classes` holds the kernel's width to the table's on 4096- and 12288-row
products of 1..512 columns, `test_choice` pins the Turing picks. A Turing board whose facts give no
roofline (an unknown id without the driver's clocks) cannot price the law and keeps the fewest
tiles of 16, 32, 64 and 128, as before. GA10x, Ada and GB20x keep the
tile law of DECISIONS 74 (their grids fit it); the generic cost model's MMQ term is computed only
where the MMA reads BF16 (sm_80 on), so it never prices a Turing call and is unchanged.

**Why the tile law misfits this card.** On 68 SMs a 4096-row product is 32 row tiles: one
128-column tile is 32 CTAs (47 % of a wave: stream-k, 68 CTAs, a fixup), two 64-column tiles are 64
CTAs (94 %: a tile a CTA, no fixup); the 12288-row linears likewise (96 tiles 70 %, 192 tiles 94 %).
So at 97..128 columns the fewest tiles is also the launch that splits every linear and runs a fixup,
and the narrower width is the one that does not. On the other measured cards (82, 128, 28, 170 SMs)
both widths run stream-k and the difference cancels: the RTX 2080 Ti is the one card where the mode
flips between the candidates. That is the launch rule and the SM count, not Turing's ISA. The tile
law fitted to this card's grid (10.11, Qwen3-8B Q4_K_M, 8 widths x 21 sizes x 2 visits) left 2.87 %
rms (3.04 % beyond the request noise) and a lack-of-fit ratio of 20, so its f (0.213) is no
measurement.

**Facts read (cuobjdump of the hooked sm_75 build, nvcc 13.4; CPU only).** Registers / stack bytes of
`mul_mat_q` at J = 16, 32, 48, 64, 80, 96, 112, 128: Q4_K 128, 195, 246, 254, 250, 255, 255, 255 / 48
(stack only at 128); Q5_K 140 .. 255, stack at 112 (48) and 128 (56); Q6_K 147 .. 255, stack at 96
(40), 112 (16), 128 (64). The prediction made beforehand, 255 registers and a stack from J 80 on,
holds for Q6_K, not for Q4_K (J 80 250, no stack). sm_86 Q4_K (the same source): 112 .. 248, at
most 221 at J 128, no stack at any width. SASS counts of Q4_K on sm_75 (static; the kernel holds the unit's loop
twice, with and without the fixup write): IMMA 8 J, I2F 8 J + 19, FFMA 16 J, FMUL 8 J, exactly
linear in J; LDL / STL 16 / 15 at J 128 only. sm_86: IMMA 2 J (one m16n8k32 where Turing issues four
m8n8k16), I2F 19 at every J. So no issue count steps between J 64 and J 80.

**Measured (the microbench `tools/bench/mmq_launch_microbench.cu` against the hooked build, RTX
2080 Ti at 1.93-1.97 GHz, the medians of two passes of 9 x 1000 back-to-back calls, pass to pass
0.8 % median, 2.9 % at most; nsys for the kernels apart).**
- The unit by width (the time of one unit: 16 more units, k 4096 -> 8192, over 16, us): a tile a
  CTA on 64 CTAs (two column tiles of a 4096-row product) 3.40, 4.56, 5.36, 6.28, 7.23, 8.50, 9.30, 11.60 at J 16 .. 128
  (48 and 112 included); the same on 32 CTAs (one column tile) 2.90, 3.96, 4.76, 5.50, 6.22, 7.37,
  8.53, 9.87; stream-k on 68 CTAs over one column tile 4.06, 5.04, 6.00, 7.53, 9.05, 10.65, 12.04,
  12.80. Per 16 columns the 64-CTA unit grows 0.8-1.3 us from 32 to 112, then 2.3 us to 128 (the
  spill); not the step at 80 the grid fit had. The units are about three times the issue
  bound of their SASS counts. `unit_clocks` are the 64-CTA ones at the 1545 MHz reference clock;
  `stream_k_unit` 1.18 is the mean ratio of the stream-k unit to them over the six table widths
  (1.10 .. 1.25). Both are MEASURED constants of the generation's row, read on the launches the
  law prices (a production launch of these products runs 64-68 CTAs; the 32-CTA unit, 15 % cheaper,
  is not one).
- V2, J 128 at 121 columns, 4096 x 4096: stream-k on 68 CTAs with the fixup 129.3 us a call, a tile
  a CTA on 32 CTAs 161.5 us. Kernels apart: the 68-CTA tile kernel 111.3 us, the fixup 17.5 us, the
  32-CTA kernel 162.6 us; the fixup's launch adds 0.7 us of gap. Predicted beforehand: 8 / 16 of
  the 32-CTA kernel plus 28 us of fixup bytes and a gap; measured: the 8 stream-k units take 111 us,
  not 81 (a unit on 68 CTAs costs more than on 32), and the fixup 17.5 us, not 28: the prediction's 4x the
  partial bytes (17.4 MB) counted the CTA's own write, which is in the tile kernel; the bytes the
  fixup kernel moves (60 partials read, 32 output tiles read and written: 8.1 MB) take 13.2 us at
  616 GB/s.
- V3, J 64 at 121 columns: a tile a CTA (64 CTAs) 105.6 us, stream-k forced (68 CTAs, the same 16
  units on the longest CTA) 123.8 us: tile kernel 104.4, stream-k kernel 112.7 (+8 %), its fixup
  10.3 us (5.9 MB: 9.6 us) and 0.8 us of gap. So the stream-k unit penalty of the grid fit is real,
  not zero: 8 % at equal units and column tiles, 10-25 % where the stream-k call has one column tile
  and the tile-a-CTA call two (its weight tile is read by two CTAs, the second from the L2: a
  candidate cause, not separated).
- `launch_seconds` 3.3 us: the fixup kernel's time beyond its bytes at 616 GB/s plus its launch
  gap, 5.0 us (J 128) and 1.6 us (J 64), their mean. MEASURED.
The first window's numbers (one pass of 7 x 200 calls, each process from an idle clock) were up to
33 % off on the first configurations and are not used.

**Verification on the grid (V4: the 10.11 run re-read by the kit's reader with the law's constants,
no refit; one C_N per size and one D_r per run fitted as in its FIT).** The law picks the measured
best of the six table widths at 20 of 21 sizes, mean regret 0.11 % (miss: 281 columns, J 96 for
J 80, +2.3 %), against 1.56 % for the tile law at f 0.20 and 13.75 % for the fewest tiles; predicted
beforehand: at least 19 and 0.44 %. Residual 2.05 % rms of the size's time over the 252 cells of the
table widths (2.19 % beyond the request noise; the tile law's two fitted constants left 2.87 and
3.04 %); 57 of 126 size x width medians within 1 %. Of the 14 cells predicted beforehand to lie
within 1 %, 7 are (25 columns J 64, 105 J 64 and J 128, 121 J 64, 137 J 80, 313 J 128, 377
J 128); the others are off by -1.5 .. -3.9 % (121 and 137 J 128, 201 J 128, 313 J 80, 377 J 96, 25 J 32) and +3.4 % (25
J 128): the law's units are the microbench's Q4_K at 1.95 GHz, the grid's are Qwen3-8B's Q4_K / Q6_K
mix in a server run. The refit of the law's form (units by mode, a + b J each, and the fixup
launches free: a FITTED diagnosis) leaves 1.77 %, so about 1.7 % of structure is in neither law.
Picks of the 4096-row products (`test_choice`): 64 at 97..128 columns, 80 at 129..160 and 257..320,
96 at 161..192 and 321..384, 128 at 193..256.

**Numerics.** As DECISIONS 74: a different width changes the stream-k split and the sums. The
logprob check for the Turing picks is in V5 below.

**V5 (12.11, RTX 2080 Ti, measured).** The production ranking against the fewest tiles, the kit's
`ab` with `AB_ARM=law` (Qwen3-8B Q4_K_M, k 7, three counterbalanced visits, 204 requests an arm),
predicted from the tree's constants before the run (no refit). The mix 144..256: -12.0 % measured
(per visit -12.1 .. -11.7 %) against -12.0 % predicted, inside the pre-registered +-2 pp (-14.0 ..
-10.0 % on this run's old mean): R4 (law) not met, the law stands on this card. All 17 sizes:
-12.7 % against -14.0 %. Five sizes lie more than 2 pp from their prediction, all on the
optimistic side: 96 tokens (+3.9 pp; J 96 on every linear) and 270..384 (+3.6 .. +4.5 pp, where the
law picks several widths a layer); the per-size gap is recorded, not fitted. Logprobs (8 natural
prompts, 24 greedy tokens, the mean |dlogprob| over the common prefix of the two generations): the
law against the fewest tiles at chunk 1024 differ by 0.0000 .. 0.0400 and in the text of 3 of 8;
the fewest tiles at chunk 128 against 1024 differ by 0.0000 .. 0.0063 and in 2 of 8. Another column
tile is another accumulation order (fast mode, not exact), the same kind of change as another chunk
but up to six times larger here at its largest (DECISIONS 74's old-against-new: 0.000 .. 0.03).
The logprob tool and its rows are not committed.

**Open.** The unit's cost from facts (it is about three times the issue bound
of its counts: the serialized load phases of a CTA a SM are a latency, not counted here); what makes
a stream-k unit dearer beyond the 8 % of V3; the 1.7 % of the grid that neither law holds (441
columns J 80, 505 columns J 128, the J 16 cells); a second Turing card; Q6_K's own unit
(it takes Q4_K's measured u(J), though Q6_K spills from J 96 and Q4_K only at J 128: a format
transfer, not measured). The constants are one
card's, the RTX 2080 Ti's (the lab's one Turing card), carried by the generation row to every
Turing board as a transfer, as `kMmqTileCost`'s Turing row and GB20x's `mmq_tile_fixed` (the RTX
5090's) are; a constant fitted on two cards of a generation is the standard (AGENTS.md) and this
row does not meet it. What depends on the board is taken from its facts: the launch mode and the
fixup follow its SM count and DRAM rate (`launch_of`, `fixup_bytes`); the measured part is the
unit's cost on the SM (the same TU10x SM on every Turing board).

## 79. The MoE decode step reads the op's route; kMoeRoutedEta keyed by the kernel pair (#616 step 7, 12.11, rule; no new measurement)

**Decision.** The configuration choice's MoE decode step asks the MoE op which kernels its two
grouped stages run at the step's rows, on the planned board: `moe_route_query`
(`ops/moe/moe_route_query.h`) is `moe()`'s own decision as a pure query (the cascade of
`moe_plan_query`: the route tables, the class's A8 route, the R8 token limits; and Volta's split
of a wide call, now one function, `moe_split_tokens`, that `moe()` calls too) over descriptor
banks on the board's class. The plan facts keep the trunk's routed layers by kind
(`PlanModelFacts::expert_layers`: each weight bank's format, stored layout and K, a
floating-point bank's too (a GGUF's F16 and F32 experts as bf16, as `moe_published` and
`gemma4_published` keep them; a Qwen 3.5/3.6 MoE GGUF's float experts are re-quantized by
`choose_recipe` only under `--maintainer-quantize`; a bank's float scales and biases are not
banks; each quantization row's from its own tensor table, none for a row whose header was not
read, never another row's), and the experts'
activation policy: an artifact's the one its uses record, `Use::activation_policy`, which a start
reads; a GGUF's where its tensor table tells it (`gguf_expert_policy`: a ggml block or MXFP4
bank as stored, `kept_block_policy`; an NVFP4 bank without an activation divisor A16); unknown
where a use records none, or where the recipe or the weights' bytes decide (a GGUF NVFP4 bank with
`<stem>.input_scale`: AllowA4 under the Qwen 3.5 and Gemma 4 published recipes, A16 under
`moe_recipe`; Gemma 4's MXFP4 experts, which the GGUF decoder maps onto NVFP4 only where their
block exponents fit E4M3, `probe_mx` on the weights, and the recipe re-quantizes otherwise). An
unknown policy is no answer under fast activations, the measured pair's share transferred, never
the optimistic case; under int8 and exact the query asks at the policy the start runs
(`models::effective_policy`: AllowA8, A16 under the invariant profile) whatever was recorded.
The MTP layer's banks are apart on both paths, as the runtime keeps them). The engine registers
the query for the plan (`runtime::register_plan_moe_route_query`, as it registers the workspace
queries); `product::with_moe_routes` asks it per kind and rows and hands the choice the routed
bytes by kernel pair (`ModelFacts::moe_routes`). The class the plan asks on is the board's
class built from its facts (`runtime::plan_device_class`: core `board_class` with an empty driver
view, the board's machine facts, no L2 size, clocks or bus, its features not intersected with the
build's), so the answer is `moe()`'s on that class,
not exactly the real card's; it labels the estimate's basis only and moves no number. `kMoeRoutedEta`'s rows are keyed by the pair their
steps ran: R8 on the gate/up bank over the register MMA on the down bank. A step whose layers the op
runs on another pair takes its generation's measured pair's share, transferred past one row; one
row reads at kDramEta whatever the pair (as before).

**Why not a share per kernel kind.** Every MoE step row of `speed_measured.json` ran one pair: the
query's answer for those layers at 2-8 rows on the RTX 4090, 4060 Ti, 5070 Ti and 5090 (plan
goldens, `decode-r8`; the 5070 Ti's IQ2_S layers of UD-IQ3_XXS take the gb206 table's R8 gate/up
over the register-MMA down from T = 2; UD-Q3_K_S's bank formats are not in the repository, only
its bytes). So the rows give no second pair to tell apart, and within the one pair the share still
falls with the rows (Ada 0.926 / 0.909 / 0.803, Blackwell 0.918 / 0.740 / 0.634 at 2 / 4 / 8): the
kernel kind does not replace the rows key, it is added to it. The register-MMA pair (both stages:
the op's route above the R8 limit, for FP4-element banks from five rows, and under --activations
exact) would need a step measured on it: gpt-oss-20b's MXFP4 steps at 5-8 rows are that pair, but
their windows are not on disk (DECISIONS 65 keeps only "3-26 % slow"), and their expert reads are
ten times Qwen3.6's, so a share read off them would mix the kernel with the read size. The stage
price (`price_moe_stage`, step 4) has no compute term for R8 (dp4a issue), so a calibration per
kind against it is not derivable either. No value is set for a pair no step measured.

**What it changes.** No speed estimate moves (every pair takes the measured pair's share); the
basis does where the op runs another pair past one row: on Ada and Blackwell, gpt-oss's MXFP4
banks at 2 rows on the RTX 4090 and 4060 Ti (their route-table band: R8 on both stages) and from 5
rows (the register MMA on both), any MoE above 8 rows, IQ2_S gate/up banks the tables put on R8
on both stages at 2-4 rows, every MoE under --activations exact; elsewhere the estimate was
transferred already.
`ninferno-serve --plan --no-load --json` on five local MoE GGUFs (gpt-oss-20b Q4_K_M, Qwen3.6
35B-A3B MXFP4_MOE and UD-IQ2_XXS, Gemma 4 26B-A4B UD-IQ2_M, Nemotron 3.5 Lightning UD-Q4_K_XL)
on the RTX 4090, 5090, 5070 Ti, 3090 and 4060 Ti at 1, 2, 4, 6 and 8 streams, before and after: 125
plans, 64 with a choice, one changed: gpt-oss-20b on the RTX 4090 at 2 streams, its estimate
Transferred (was Own), resolution 0.5447 (was 0.0226, no longer deciding); its choice (FP8 KV,
fast activations) and its estimate (228.6 tok/s a stream) the same. The others the rule names did
not move: gpt-oss-20b on the RTX 4060 Ti at 2 streams has no candidate that fits (no choice to
label); Qwen3.6 UD-IQ2_XXS's banks are IQ2_XXS gate/up over IQ2_S (37 layers) or IQ3_S (3) down,
which the RTX 4090 runs on the measured pair at 2 and 4 rows (still own); the 64 exact-activation
alternatives the plans list were transferred before and stay so; gpt-oss-20b on the RTX 4090 at 6
and 8 streams (the register MMA on both stages) was transferred already, and at 4 it runs the
measured pair; on the 5090, 5070 Ti and 3090 every gpt-oss estimate was transferred already; 16
streams give no plan (`--max-concurrency` takes 1-8). The comparison read each plan's chosen candidate, its worth,
resolution and its basis, the rung, and the speed basis of every alternative the JSON lists
(one per axis, not every candidate the choice scored).

**Verification.** `ninferno_moe_plan_golden_test`: the query equals the cascade (plan, authority,
stage kernels, evidence kind, the call moe() runs) at every board, layer, policy, profile and width
of the goldens, on its own descriptors. `ninferno_choice_test`: MoE decode 33 points rms 4.48 %,
worst 13.5 %; the long steps 22 points rms 4.85 %, worst 13.2 % (the same numbers: an unasked step
and one on the measured pair price alike, `moe_step_reads_the_route`). The RTX 5090's UD-Q4_K_M
long steps at 4 and 8 rows (-11, -13 %) run the measured pair (R8 on the Q4_K / Q5_K gate/up over
the register-MMA down there): the kernel pair does not explain them; Blackwell's share, read on
IQ3_XXS and Q3_K banks only, stays the open cause. `ninferno_plan_dry_run_test`: gpt-oss's MXFP4
banks on the RTX 4090 through the registered query: R8 gate/up over the register-MMA down at four
rows, the register MMA on both stages at eight, the invariant profile's under exact activations.

**Open.** A step on the register-MMA pair (gpt-oss-20b, or Qwen3.6 at 16 rows) on two cards of a
generation would give that pair its own share; the gpt-oss step rows as regression rows once their
windows are re-measured; ninferno-ui links no Ops and registers neither this query nor the
workspace ones (the #620 host split: either query pulls the Ops' kernels into the UI). Its plan
of a local artifact (#843) is ninferno-serve's own, both queries asked; online on Hugging Face,
so is a GGUF repository's idle plan (#766: one serve run a plan key, kept, a failure for three
minutes; `now` replayed in the UI at serve's pick and the free memory, its workspace by the
formula; where serve's chosen configuration is another, `now` is serve's own when just measured,
else none until the plan is asked again). serve's refusal is the plan's answer, as for an
artifact. Offline, on ModelScope, with no serve, a serve that could not reach the hub or answer
in time, or a native or mixed repository, the plan there answers, its `planner` saying why; the
quantization rows' fits (`/api/quants`) and the catalog are always planned there. Its MoE steps keep the measured pair's
share, but an estimate no query was asked for is Transferred past one row, `speed_why` "MoE route
not queried" (`ModelFacts::moe_route_unqueried`), never Own; a kind the query gives no kernels for
says "MoE route not answered". An MoE whose facts list no routed layers (a hub row priced from
another quantization's header, a split GGUF part without expert banks, a `--plan-weight-bytes`
estimate) is marked the same way (#799): nobody asked which pair runs its banks.

## 80. The pool rule prices the MTP head's pool over the benchmark's mix where the facts price it (#777, 12.11, rule)

**Decision.** Where `--spec auto`'s drafter leaves the automatic KV pool fewer whole contexts than
`--max-concurrency` while plain decode holds more (`product::pool_rule`, unchanged), the rule has
two branches (`product::pool_head_price`):
- **Priced**: where the facts price every part of the trade (the head's gain and a plain step's
  price at every number of active streams either pool runs), the model's own MTP head runs where its
  pool decodes DECISIONS 73's mix at least as fast as plain decode's pool, else plain decode.
- **Unpriced**: where any part is not priced, the rule before #777 stays verbatim: the head runs
  where 5 x its contexts >= 4 x min(plain decode's contexts, C). The four fifths are a literal with
  no derivation, basis Unknown (`kUnpricedHeadShare` / `kUnpricedHeadOf`), kept only until the
  facts exist. Today it decides on the lab boards whose head the facts do not price (below):
  Ampere, Turing and Volta, which have no round-cost row ("no facts for ampere": the RTX 3090, 3060
  and A100; "no facts for turing": the RTX 2080 Ti; "no facts for volta": the Quadro GV100), so
  their rounds are transferred from other generations' lab cards, unpriced; the RTX 5070 Ti, the
  pair's own lab card, whose measured record carries a literal load table and no step prices; and
  wherever the head's load table is a literal (`pool_head_gain` prices only a table the facts
  derived or the lab measured, `ServedSpeculation::load_basis` "facts" or "measured").

The bare four fifths had decided every case before. With the facts tables of #759 (2:2,3:0 or
2:3,3:0) they gave up a fifth of the contexts for a gain that applies only at one or two active
streams; where the facts price that, the price decides now.

**The mix.** DECISIONS 73's (and DECISIONS 50's; `tools/bench/perf_matrix.py`), from C clients,
client k sending requests k, k + C, ...:
- 20 short requests (`choice::kMixShortRequests`), DECISIONS 73's short request as the user's chat:
  `choice::kRequestPrompt` + `choice::kRequestAnswer` = 2048 + 512 tokens. A request holds its
  pages, not a whole context, so a pool of T tokens and n whole contexts holds max(n, floor(T /
  2560)) of them (`product::pool_slots`; a context shorter than a request holds one, cut to it) and
  serves w = min(C, that) streams; a request that does not fit waits for pages.
- 6 long requests (`choice::kMixLongRequests`) at the asked context, where it holds DECISIONS 73's
  long prompt (`choice::Task::long_prompt()`, min(asked - 512, `choice::kLongPrompt` = 24,576)).
  A long request holds its pages too: the prompt and the 512-token answer, 25,088 tokens at 32K
  and beyond, a whole context at 8K and below; so the pool holds max(n, floor(T / that)) of them
  (`pool_slots(pool, request)`) and serves min(C, that). Counted by whole contexts (the review's
  case: 4 of 5 contexts of 32K at C = 8, the facts table 2:3,3:0) the head's pool would serve 4
  long requests against plain decode's 5 and keep the head; by pages it serves 5 against 6, and
  plain decode runs (pinned in (v)).
Each part runs in turns of w streams until fewer requests are left (`product::mix_turns`: 8 slots
8, 8, 4; 4 slots five turns of 4; 3 slots six of 3 and one of 2), and the parts weigh by their
counts, 20 : 6 (`product::mix_parts`). The first version of this rule counted a whole context as a
stream; the RTX 3090 run below refuted it.

**The price.** A turn of s streams decodes each answer at G(s) / P(s) tokens a one-stream plain step,
so a part takes the sum over its turns of P(s) / G(s) (`product::mix_steps`). The mix combines the
parts' ln ratios of the head's time over plain decode's, weighted 20/26 and 6/26; the head is kept
where that is no more than 0, and its speed over plain decode's is exp(-ln ratio)
(`HeadPrice::over_plain`, printed in the plan's step and the server's reason). G(s) is the head's
gain under its load table (`product::pool_head_gain`): the depth d the table runs at s streams, 1
where d is 0, else d's one-request gain (`spec::measured_gain`) times the joint verify's price R_1 /
R_s (`Profile::joint_scale`, #303). P(s) is a plain step of s streams over one stream's
(`Profile::plain_step_scale`, new: `spec::plain_step_cost` with a plain step's launches, priced
beside `joint_scale` on the same rates in `price_joint`). `price_joint` runs for every profile
`priced_by_facts_for` builds, so P(s) is priced for a card without its own record too, wherever its
architecture has the round-cost facts. No constant enters the priced branch: the request counts and
tokens are DECISIONS 73's, the rest are the pair's facts and the card's rates. The head is priced at
the table its build runs: the server's build sets it (a `--spec-load` table, bounds moved to
captured depths) before the price is taken (Codex on #791). Only the table is replaced, not its
basis (`ServedSpeculation::load_basis` stays the head's own table's): a `--spec-load` over a head
whose own table the facts derived or the lab measured is priced at the given depths (each capped
at the head's own depth, and unpriced where the measurements or the joint verify's scales have no
row for it), and the same flag over a head with a literal table stays unpriced, so the four
fifths decide there (#804). The offline plan (`--plan --no-load`, `plan_speculation.cpp`) prices
the head at its own table: it models neither
`--spec-load` nor the captured-depth move, so where the server's build moves the table, the
server's verdict can differ from the plan's.

**The head's resolution.** The head is priced from the model's own measurement of it
(`product::head_priced_profile`): the subject's profile where it measured MTP, else its MTP
resolution among `ResolvedSpeculation::other_kinds`. Of #777's two changes, one makes that
resolution exist; the other never did and is removed (#804):
- `subject_of_mode` (a server drafting with DFlash2) keeps the kinds it does not draft with: the
  resolution it switches to carries the original one and the rest as its other kinds.
- A published profile's other kinds are not resolved from the lab's pairs. A published profile
  is read only where `pair_choice` over every kind the target carries found nothing (its own
  pair, a sibling's, a group's), or where the pairs are skipped (an empty registry, a bundle
  declaration). One kind's query is a subset of that one, so it finds nothing either: the
  `same_model` lookup (and its `pricing_only` mark) never set a kind and was removed. The head
  beside a published profile that measured no MTP is therefore unpriced: the four fifths
  decide.

**The head fallback's table, kept.** `served_head_fallback` derives the head's load table from the
facts where the profile that prices it (`head_priced_profile`) has a facts table and prices the
head's configuration, as before; that profile is now the model's own MTP measurement, not only the
subject's own profile. So a server drafting with DFlash2 (`subject_of_mode`), whose DFlash2
profile measured no MTP, serves its fit fallback's Head step (`fit_fallbacks`) and the pool rule's
head with the facts table where master served the built-in literal: on the RTX 4090 the 27B's
head runs 2:3,3:0 (facts) where master ran the built-in table; on the RTX 3090 (unpriced) it stays
the literal. It is kept: the table follows the model's own measurement and this card's facts, as a
shallower depth's and the fit fallback's do (`load_for`). Pinned in `test_plan_drafter_kinds`
(the head fallback's table with and without the MTP resolution, on both boards).

**Verified against the lab's runs** (`test_plan_drafter_kinds`, the shipped registry, Qwen3.8 27B
GGUF UD-Q4_K_M with its DFlash2 drafter at `--max-context 32768` on the card's own board; a pool of
n whole contexts taken at its least, n x 32768 tokens; where the drafter's own count was not
recorded, every count that enters the rule). The rule's price is the head's speed over plain
decode's, in each part and at the mix:

| Card, C | Measured, tok/s a request | Branch | Rule | Chats part | Long part | Mix | Measured ratio |
|---|---|---|---|---|---|---|---|
| RTX 3090, 8 | plain 38.3 in 5 contexts, MTP 3 51.1 in 4 | unpriced ("no facts for ampere") | the head (4 of 5: four fifths) | - | - | - | x1.334 |
| RTX 4090, 4 | plain 48.9, MTP 3 88.8, the head in every context plain decode has | priced | the head | x1.000 | x1.367 | x1.075 | x1.816 |
| RTX 4090, 8 | plain 46.2, MTP 3 69.4, as above | priced | the head | x1.000 | x1.000-2.239 | x1.000-1.204 | x1.502 |

At C = 8 the range runs over the drafter's unrecorded count, 2 to 8 contexts each (the long part
x2.239 at 2 contexts, x1.000 at 3, x1.374 at 4, x1.000 at 5-8). The 3090's pools hold 5 and 6 long
requests of 25,088 tokens; unpriced, they do not enter its verdict.

The verdicts match the runs; the magnitudes do not. On the RTX 4090 the priced chats part, the one
the runs measured, is x1.000 against x1.816 at C = 4 and x1.502 at C = 8: the predicted speed of
the head is 1 / 1.816 = 0.55 and 1 / 1.502 = 0.67 of the measured. The priced branch underprices the
head beyond `spec::kPricedVerifyRows` verify rows: MTP 3 verifies 4 rows a stream, so from 3 streams
its joint verify passes the 8 rows the facts price and its load table (2:3,3:0) runs plain decode
there; the head's measured gain at 3-8 streams is not priced. Where the head and plain decode serve
the same streams that only ties the price (the head kept), but where plain decode serves more it can
refuse a head the lab would measure faster. (DECISIONS 81 prices those rows: the chats part is now
x2.017 at C = 4 and x1.681 at C = 8, 1.11 and 1.12 of the measured.)

**Moves** (the shipped registry, the same 27B with its DFlash2 server and the sibling's MTP pair, on
the twelve lab boards the plan knows). Of (C, drafter, plain, head) whole contexts, from the four
fifths to the rule:
- Priced (RTX 4090, 4080 SUPER, 4070 Ti, 4060 Ti, 5090, L4):
  - contexts of one request (2560): (2,1,2,1) and (3,2,3,2) move to the head; (8,4,5,4) moves to
    plain decode, and on the 4070 Ti and 5090 (8,5,8,7) too;
  - contexts of 4096: (2,1,2,1), (3,2,3,2), (4,3,5,3) and (4,2,4,3) move to the head; (8,4,5,4)
    and (8,4,6,5) move to plain decode;
  - contexts of 8192: the same four move to the head; (8,4,6,5) moves to plain decode;
  - contexts of 32768: the same four move to the head; (8,4,5,4) moves to plain decode (5 long
    requests against 6); (8,4,6,5) stays the head (6 long requests against 7: one turn of 6 on
    both, a tie);
  - contexts of 65536: the same four move to the head; nothing moves to plain decode.
  The rest stay.
- Unpriced (RTX 5070 Ti, 3090, 3060, 2080 Ti, Quadro GV100, A100): the four fifths decide, as
  before; nothing moves.

Pinned in `test_product_speculation` (v), the facts table 2:3,3:0 and mtp:3 at x2:
- at contexts of one request the issue's case (4 of 5 contexts at C = 8, five turns of 4 head
  streams against four of 5 plain) moves to plain decode, priced x0.82;
- at 32K contexts (the review's case) it moves to plain decode too: the short requests tie (8
  streams each), the long ones run 5 on the head's pool, turns of 5 and 1 (1.08 + 1 / 2), against
  one turn of 6 on plain decode's (1.10), priced (1.10 / 1.58)^(6/26);
- at 64K contexts it keeps the head: 10 and 13 long requests, both serving 8 streams, a tie;
- unpriced (no joint price, no step prices, or a literal head table) the same case keeps the head
  by the four fifths.

**Properties** (`test_product_speculation` (vi), 4000 random tables, profiles, step prices,
concurrencies and pools at contexts of 1024 to 65536 tokens, the head's table a literal in a tenth
of them): in the priced branch a head the rule keeps never decodes the mix slower than plain
decode's pool, the mix simulated as the benchmark sends it (clients, a queue, a pool admitting each
request while its KV tokens hold the request's: 2560 tokens, or the long prompt and answer), the
rule keeps exactly the heads that are no slower, and its price is the simulated one; in the
unpriced branch (a literal table among them) the decision is master's four fifths and no price is
claimed; a head faster at every depth is never refused where the slower one is kept. Last run:
2586 kept (1065 unpriced), 1414 refused.

**Open.**
- The four fifths stay for unpriced boards until the facts exist: round-cost rows for Ampere,
  Turing and Volta, and step prices for a lab card's own measured record (the RTX 5070 Ti).
- The joint verify past `kPricedVerifyRows` rows was not priced, so the priced branch underpriced
  the head at 3-8 streams (the RTX 4090: 0.55-0.67 of the measured gain). Priced since DECISIONS 81
  (1.11-1.12 of the measured).
- The step price leaves out the KV and attention bytes that grow with s, as R_s does, so it errs
  low at more streams, towards plain decode where the pools differ in streams.
- The plan sizes the pool from its rung, kv_pages x 64 tokens unclamped (`pool_size_of`); the
  server from the pages it allocated, clamped to the pool (`pool_size` in generation_service). The
  two can differ in tokens and so in short requests held, where the server's pool is clamped.
- Not run on the stands.

**Any drafter (#1337, 04.12).** The rule priced the running drafter's own pool only where it was
the model's MTP; a separate DFlash that left fewer contexts went plain without a price. RTX 3060
(ga10x has a round-cost row since #794), Qwen3.5-9B Q4_K_M at 32K x 8: dflash K=7 leaves 4.7 of 8
contexts, which hold every short chat, and the server decoded plainly: 192.6 tok/s at C4 and 278.6
at C8 against forced dflash:7's 255.4 and 308.7. Its depth does not change the pool (K=3 and K=7
both leave 4.7 contexts: the drafter's weights take the room). The running drafter of any mode is
now priced as the head is, over its own pool, from the profile that measured its mode
(`product::drafter_priced_profile`; `head_priced_profile` is its MTP case), and stays where that
pays. Unpriced, the four fifths decide for an MTP as before, and a drafter of another mode gives
way as it did before: the four fifths are the MTP head's literal, and a built-in DFlash's load table
is a literal too (Opus on #1341). The plain-decode reason names whose pool was
priced (`PoolDecision::priced`). Measured on the RTX 3060 (short chats, master's rc build against
the branch, M F F M): C1 61.1 -> 117.6 tok/s, C2 109.0 -> 110.0, C4 192.2 -> 192.0, C8 277.7 ->
274.7. Beyond one stream the kept DFlash runs its load table, 2:0: `spec::load_gain` leaves the
drafter's 16-row block unpriced at two or more streams (DECISIONS 54), so the C4 gap to forced
dflash:3 (262.4) is that price, not this rule (#1337, open). On the RTX 4090 the start's decision
is unchanged for gpt-oss-20b at 131K x 4 and Qwen3.5-9B, Qwen3.6-35B-A3B and Qwen3.8-27B at 32K x 8.

## 81. The joint verify past 8 rows is priced at its tiles' rows (#795, 13.11, rule)

`spec::load_gain` refused a joint verify of more than `kPricedVerifyRows` = 8 rows (C streams x
(k + 1)). So the facts priced the MTP head only at 2 streams for depth 3, ran it plain from 3, and
the pool rule (DECISIONS 80) underpriced it at 3-8 streams: on the RTX 4090 (Qwen3.8 27B, 32K) 0.55
of the measured gain a request at C = 4 and 0.67 at C = 8.

**Rule.** A joint verify of R rows is priced as the round cost prices a pass, bytes + kappa x
operations (53), with its dense operations at the rows its tiles compute
(`spec::verify_tile_rows`):
- Within 8 rows, the rows themselves: the measured range, where `kSmallTEta` counts them. Every
  round of up to 8 verify rows is `round_cost`'s to the bit (`test_spec_round_cost` checks every
  registry pair and depth), so no price, table or golden moves there.
- Past them, on a card whose verify GEMMs run mma.sync's tiles, every route computes whole 8-token
  tiles (`kVerifyTokenTile`, mma.sync's n):
  - At 9-16 tokens the route tables or the register MMA's rules (`heuristic_rmma`: two 8-token
    tiles in one column, the tile the DFlash drafter's 16-row block runs inside the fit;
    `mmq_verify_rule` for the codebook formats).
  - From 17 tokens the route tables and the cost model (`cost_route`). Their picks in the selector
    goldens are the register MMA's columns of 8 to 32 tokens and ggml's MMQ (a column of a multiple
    of 8 tokens). Q4_K's 128x32 tile applies only from `kRmmaMidMinTokens` (33).
  - The price takes 8 x the power of two of tiles that covers the rows: 16, 32 or 64 rows of
    operations, one column of the register MMA's widest fitting tile, at least what a narrower
    column or MMQ computes. The weights are priced as read once.
- Past `kVerifyColumnRows` = 64 (the register MMA's widest column, eight tiles): not priced.
- **Only on mma.sync cards** (`CardRates::mma_tiles`: sm_75 on, not a board whose mma.sync has no
  tensor cores). Volta's verify of 17 tokens or more takes the tiled route's 128-token blocks
  (`volta_tiled_route`; tiled.128x128 in the V100 golden), and Pascal has no MMA. There a joint
  verify past 8 rows stays unpriced. `load_gain` and `joint_round_cost` take the flag, false by
  default. The asked card's flag comes from its `GpuKey`, which carries the board's `mma_slow` from
  the facts table (`product::gpu_key_of`, `gpu_identity`), so a GTX 16 board has none. Today
  Volta and Turing also have no small-T eta, so their pairs are not priced at any count. The four
  GV100 registry pairs are checked to stay within 8 rows.
- A routed expert bank's operations stay counted by rows: the expert kernels' tiles are not the
  verify's.

**Where the law errs** (the selector goldens, RTX 4090, Q4_K 6144x5120). The price reads each
weight once, but a call of several token columns reads it once a column:
- small linears (n up to about 2048 rows: K/V, gates) take the register MMA's one 8-token tile at
  17-96 tokens, ceil(T / 8) columns;
- under A16 the large linears take 16-token columns from 24 tokens (rmma.m1.n2: two columns at
  T = 32, three at 48).
There the operations are priced high (the power of two over the columns' rows) and the bytes low.
So from 17 rows (C x (k + 1) >= 17: mtp:3 from 5 streams, mtp:4 from 4) the price errs both ways,
and the bytes' side is not counted.

R_1 and R_C both come from `spec::joint_round_cost`, so their ratio is over one pricing.
`price_joint`, `facts_load` and the plan's joint scales (`plan_choice`, now up to 8 streams, not
4) read it. The counts stay C = 2..`kPricedStreams` (8, a plain step of up to 8 rows, the same
value as `kPricedVerifyRows`), so a facts table still ends at plain decode by 9 streams.

**DFlash's block stays unpriced at 2 streams and more** (superseded by DECISIONS 107: priced since #1337). Its tiles are those the verify is now
priced at (32 rows at C = 2: a 32-token column). But its one-stream cost is an excess over
kappa F that does not depend on k (54: a compute-bound q8 block on its own MMA route). Its
operations at 32 rows would scale a term the round cost does not model.

**No fitted constant.** `kVerifyTokenTile` (8) is the instruction's shape; `kVerifyColumnRows` (64)
is counted from the schedule table (`generic_schedules.h`, n_tiles 1, 2, 4, 8); `kPricedStreams`
names `kPricedVerifyRows` as stream counts.

**Predicted, then measured.** RTX 4090 rates, the 27B's facts (the sibling UD-Q4_K_S pair, RTX
5070 Ti). R_1 / R_C of mtp:3 was written down from the facts before the consumers changed, and the
product computes the same:

| C | verify rows | of tiles | R_1 / R_C (mtp:3) |
|---|---|---|---|
| 2 | 8 | 8 | 0.9395 |
| 3 | 12 | 16 | 0.8240 |
| 4 | 16 | 16 | 0.8463 |
| 5 | 20 | 32 | 0.6730 |
| 8 | 32 | 32 | 0.7253 |

The head's facts table becomes 2:3,5:2,9:0, against 2:3,3:0 before. At 5 streams depth 3's 20 rows
compute 32, and depth 2's 15 rows (16 of tiles) gain more. The pool rule's chats part
(`test_plan_drafter_kinds`, the head's one-request gain x2.383 as the product prices it on the
4090):

| C | predicted (depth) | measured (MTP 3) | predicted / measured | before (#791) |
|---|---|---|---|---|
| 4 | x2.017 (3) | x1.816 | 1.11 | 0.55 |
| 8 | x1.681 (2); depth 3 would be x1.728 | x1.502 | 1.12 (1.15) | 0.67 |

The verdicts are unchanged (the head, every count). The price now errs high by 11-15 %, which is
reported, not fitted. Candidates, none measured:
- the requests' turnover between steps (each new chat's 2048-token prefill), which a load cell's
  tok/s holds and R_C leaves out (53): it dilutes both arms alike and pulls the measured ratio
  towards 1;
- the one-request gain itself, transferred from the RTX 5070 Ti's acceptance and priced on the
  4090's rates (no one-request 4090 run of this pair).

Both C = 4 and C = 8 verify whole tiles (16 and 32 rows), so these runs check the bytes + kappa F
extension past 8 rows, not the padding. The padded counts (3, 5-7 streams) are not measured.

**What moves for users.** Every load table the facts derive for a card other than the lab's can
now speculate past 2 streams, and at 2 streams up to the deepest depth of 8 rows a stream count
allows (a depth of 5 at 2 streams verifies 12 rows). Before, every depth ran plain from 3 streams.
That moves the Engine's depths at 3-8 streams and the plan's gains at those counts (its
at_concurrency and joint scales). `test_spec_round_cost` prints every move. Over the registry's
targets and every card of the facts table with round-cost rates (Ada and Blackwell, laptops
included), 767 of 1991 facts-priced (target, card) tables move, on 19 targets (the MTP ones;
DFlash keeps plain from 2 streams):

| before | after | (target, card) |
|---|---|---|
| 2:3,3:0 | 2:3,5:2,9:0 | 502 |
| 2:2,3:0 | 2:2,9:0 | 80 |
| 2:3,3:0 | 2:3,5:2,6:0 | 60 |
| 2:3,3:0 | 2:5,3:4,4:3,5:2,9:0 | 39 |
| 2:2,3:0 | 2:2,6:0 | 38 |
| 2:3,3:0 | 2:3,9:0 | 27 |
| 2:3,3:0 | 2:5,3:4,5:2,9:0 | 21 |

The two rows that start 2:5 (Gemma 4 26B A4B NVFP4, NVIDIA's on every card and RedHat's on 13,
and the Gemma 4 12B Q4_K_M, unsloth's on 2 cards and HauhauCS's QAT on 4) speculate deeper at 2
streams too: a depth of 5 is 12 rows there.

**Goldens.** The selector, MoE plan and choice goldens on the host are unchanged. Two tests pinned
the old head table and now pin 2:3,5:2,9:0 (`test_spec_round_cost`'s Gemma 4 12B facts table,
`test_plan_drafter_kinds`'s head fallback on the RTX 4090).

**Open.** A measurement at a padded count (C = 3, 5-7) on an Ada or Blackwell card would check the
tiles. DFlash's block at C >= 2 waits for 54's drafter-pass facts.

## 82. The decode KV read from the attention kernel's census: Blackwell's reference card decides the KV codec (#618 step 1, 13.11, measured)

**Decision.** A KV codec's decode read cost is the law

    KV time = max(bytes / (kDramEta x DRAM rate), bytes / (SMs x reference clock x r_codec))

read per generation from the nsys census of its decode attention kernel, never fitted: a codec the
DRAM bounds has a read factor against INT8 (kKvReadFactor), one the SMs bound a rate in bytes a
reference SM-clock for the family's kernel and geometry (kKvSmRate, DECISIONS 71's form). A row is
written as two cards' only where two lab cards of the generation agree within 6 %, in the row's own
form (factor, or bytes a reference SM-clock: the clock it prices at), and its comment names the
census; a pair further apart is a row of one card (`cards` 1: it prices the estimate, never a
decision). With those rows Blackwell gb20x
gets a reference card (kReferenceCards: the mean of the RTX 5070 Ti and 5090, 120 SMs, 2429.5 MHz,
4.80 DRAM bytes a SM-clock), whose KV factors rest on two cards (`kv_two_cards`) and whose
exact-route factor does not (`exact_two_cards` false): there the worth decides the KV codec, and the
activations keep the family's default (`--activations fast`). Two gates follow:
- `Reference::decides` is the KV factors alone; `Reference::activations_decide` (and
  `Choice::activations_by_worth`) needs the exact-route factor too. Ada has both; gb20x the first.
- Under the worth a KV codec is taken only where its own read cost on the generation rests on two
  cards (`kv_decides`: its kKvSmRate row for the model's family and geometry, else its own
  kKvReadFactor row, except for a codec the SMs bound on the generation, which has a kKvSmRate row
  there and decides only at a geometry of its own row (#863); INT8 is the reference codec). A codec
  priced on a row carried from Ada stays the default or a pin (`Choice::kv_not_decided`), and so
  does one priced on a row of one card: on gb20x NVFP4, whose Qwen3.5 SM rate is one card's (below)
  and whose other geometries carry Ada's factor. On Ada every codec decides but NVFP4 away from
  Qwen3.5's geometry; on gb20x every codec but NVFP4.

**The census** (mcb.sh on each card: Qwen3.5-9B Q4_K_M, one stream, 128 decode steps at 7.8K and
21.9K tokens of context; per step the attention kernel's time between the sampling kernels, 8 full
layers; INT8, NVFP4 and K8V4 from the slope between the depths, BF16 and FP8 at 21.9K after INT8's
fixed part; the SM clock sampled during the decode; bytes from plan_kv_bytes_per_token). B/rclk is
bytes a reference SM-clock (the rate over SMs x the board's boost clock):

| Card | INT8 of DRAM | BF16 | FP8 | K8V4 | NVFP4 |
|---|---|---|---|---|---|
| RTX 3090 | 90.7 % | 3.58 B/rclk (53 %) | 4.45 B/rclk | 3.46 B/rclk | 2.50 B/rclk |
| RTX 3060 | 91.7 % | 3.59 B/rclk (50 %) | 4.57 B/rclk | 3.44 B/rclk | 2.45 B/rclk |
| RTX 4070 Ti | 94.5 % | factor 1.011 | 1.010 | 0.988 | 2.58 B/rclk (80 %) |
| RTX 4090 | 92.5 % | factor 1.018 | 0.987 | - | 2.54 B/rclk (81 %) |
| RTX 5070 Ti | 92.8 % | factor 0.990 | 0.965 | 1.053 (88 %) | 3.00 B/rclk (57 %) |
| RTX 5090 | 90.0 % | factor 0.976 | 0.956 | 1.041 (87 %) | 2.82 B/rclk (64 %) |

Each prediction was written before its card's data (#618): the RTX 4070 Ti's NVFP4 0.40 TB/s at
about 2.5 B a held SM-clock (measured 0.404), Ampere's FP8 and NVFP4 SM-bound (both held), Ampere's
BF16 DRAM-bound (wrong: 53 %, the kernel's finding #856).

**The rows** (the mean of the two cards):

| Generation | Codec | Row | Was | Spread |
|---|---|---|---|---|
| Ada | BF16 | factor 1.0145 | 1.06 (end-to-end, the old 0.90 DRAM share) | 0.7 % |
| Ada | FP8 | factor 0.9985 | 1.055 | 2.3 % |
| Ada | NVFP4, Qwen3.5 256/16/4 | 2.56 B/rclk (1.171 on the reference card) | factor 1.235 | 1.6 % |
| gb20x | BF16 | factor 0.983 | Ada's 1.06, carried | 1.4 % |
| gb20x | FP8 | factor 0.9605 | Ada's 1.055 | 0.9 % |
| gb20x | K8V4 | factor 1.047 | Ada's 1.025 | 1.2 % |
| gb20x | NVFP4, Qwen3.5 256/16/4 | 2.91 B/rclk (1.560 on the reference card), one card's: does not decide | Ada's 1.235 | 6.4 % |
| ga10x | BF16, FP8, K8V4, NVFP4, Qwen3.5 | 3.585, 4.51, 3.45, 2.48 B/rclk | Ada's factors, carried | 0.4, 2.7, 0.7, 1.9 % |

Kept: Ada's K8V4 1.025 (the census has K8V4 on the 4070 Ti only) and Ada's NVFP4 factor 1.235 for
the geometries the SM rate was not read on (the Qwen 3.5 MoE family and Qwen3.8-27B's 256/24/4; the
other families run BF16 and FP8 KV only). Since #863 that factor only prices the estimate there: an
SM-bound codec decides only at a geometry of its own kKvSmRate row. Turing's and Volta's rows are
unchanged. Ampere has no reference card: its rows move its estimates only (an RTX 3090's Qwen3.5
BF16 KV at 1.78 of its DRAM time, the 3060's at 1.91, where Ada's 1.06 stood). Ampere's BF16 row is
today's kernel: #856 is open, and the row is measured again when that kernel changes.

**The gb20x NVFP4 spread.** Per held SM-clock the two cards read 2.60 (5090, 2610 MHz) and 2.74
(5070 Ti, 2685 MHz), 5.4 % apart; per reference SM-clock, the table's form, 2.82 and 3.00, 6.4 %
apart (the 5090 holds 1.08 of its 2407 MHz, the 5070 Ti 1.10 of its 2452). The row prices at the
reference clock, so 6.4 % is the carry error between the two cards: past the tolerance, the row is
written as one card's (`cards` 1). It prices gb20x's NVFP4 estimate (Own no longer: transferred) and
does not decide (`kv_decides` false) until a re-census or a third card brings the two within 6 %.

**The exact route on gb20x.** Its extra is about 1.3 ms a step on both cards while their int8
tensor peaks differ 2.4x: not the flops law kExactComputeEta prices (#851). No row; the
activations do not decide on gb20x.

**Check.** ninferno_choice_test's fits: decode from facts 100 points rms 2.430 -> 2.431 %, Ada's
own error 0.02261 -> 0.02262 and gb20x's 0.01704 -> 0.01706 (stated 0.0226, 0.0170), the carries
onto ga10x, Turing and Volta unchanged in their stated digits; the long-context decode rows 2.96 ->
3.04 % (Gemma 4 12B's long rows on the 4090, 5070 Ti and 5090, which read BF16 and FP8 KV through
Gemma's own kernel at the codec's factor, 0.1-0.7 % faster: the census's factors are Qwen's
kernels'), the long-context steps 2.97 -> 3.02 %.

**Moved picks** (the offline study grid: tests/fixtures/plan/bench_models.json's 17 recipes x the
RTX 4060 Ti 16GB, 4070 Ti, 4090, 5070 Ti, 5090, 3090, 3060 and 2080 Ti x contexts 8K, 32K, 131K x
1 and 4 streams, `choose_at_weights` as `--plan --no-load --plan-device` plans it, before and after;
816 cases, 44 moved; every pick keeps `--activations fast`; none takes NVFP4 or exact):
- Ada (the same on the 4060 Ti, 4070 Ti and 4090: one reference card): Qwen3.5-9B Q4_K_M, one
  stream, at 32K and 131K: KV int8 / state f16 -> BF16 / state f32 (BF16's factor 1.06 -> 1.0145:
  its 0.0009 lower KLD is now worth its bytes). 6 cases.
- Blackwell gb20x (from the family's defaults to the worth; 27 cases on the 5090, 11 on the 5070 Ti):
  - dense decoders (Qwen3-8B Q4_K_M, Muse-Glimmer-30B UD-IQ3_XXS and UD-Q4_K_XL): KV fp8 -> BF16,
    one stream at every context (Qwen3-8B on the 5070 Ti to 32K), and Muse-Glimmer at four streams
    where BF16 holds the context;
  - Qwen 3.5 dense and MoE (Qwen3.5-9B Q4_K_M, Qwen3.6-35B-A3B UD-IQ3_XXS and UD-Q4_K_M, Qwen3.8-27B
    UD-IQ3_XXS and UD-Q4_K_XL), one stream: KV int8 / state f16 -> BF16 / state f32 where BF16
    holds the context (the 9B and the 35B UD-IQ3_XXS at 8K; on the 5090 the 35B UD-Q4_K_M and the
    27B at every context);
  - Qwen3.8-27B at four streams, where the family's int8 held nothing: UD-IQ3_XXS at 32K on the
    5070 Ti and UD-Q4_K_XL at 131K on the 5090 now hold the context with K8V4 (no fit -> K8V4 /
    state f16).
- Ampere, Turing: no move (no reference card: the rows move their estimates only). Gemma 4,
  gpt-oss and Nemotron: no move on any board (their families' terms or defaults).

The quantization trade (plan_quants, Qwen3.5-9B's curve) opens on gb20x with the switches
(`weighs_quantizations`); the study's recipes carry one quantization each, so it moves nothing
there. The drafter axis decides on gb20x where the profile's own drafter's gain is measured at the asked
streams (`drafter_by_worth`; an unmeasured drafter is left out on its own, #1330), as on Ada.

**Open.**
- gb20x's NVFP4 row: 6.4 % apart per reference SM-clock (5.4 % per held SM-clock), one card's
  until a re-census or a third Blackwell card brings it within 6 %.
- kMoeRoutedEta was fitted (tools/fits/speed_model/fit_moe_decode.py) with the KV factors before
  this entry (BF16 1.06, FP8 1.055, K8V4 1.025, NVFP4 1.235 on Ada and Blackwell); the script now
  mirrors the new rows, and a refit would move it (not run).
- Ada's K8V4 row is the end-to-end one: the RTX 4090's K8V4 census is not run.
- The exact route on gb20x: #851 (a kernel-rate law for the exact trunk's A16 linears).
- Ampere's BF16 row is the current kernel's (#856).
- The census factors are Qwen's kernels'; Gemma 4's own BF16 / FP8 kernel takes them as a codec
  factor (its long rows 0.1-0.7 % faster than before, already the estimate's direction).
- No gate code says that gb20x's activations, or a carried codec, stayed the default: the
  alternatives say it (`why_code` default) and `activations_by_worth` is in the plan's JSON; the
  UI shows the decision as made on the Blackwell reference card.

## 83. A reference card decides for its lab cards' compute capability only; a board's bound form stays an estimate (#863, 13.11, rule)

**The question** (the review of #861). A generation's reference card decides the KV codec for every
board of the generation. Some boards read a codec in another bound form than the reference card:
the KV law is max(bytes / DRAM, bytes / (SMs x clock x r)), and a codec flips from DRAM-bound to
SM-bound where the board's DRAM bytes a SM-clock, b, cross r / kDramEta. Per gpu_facts.json (boost
clock):
- Ada's lab cards read b = 3.13 (RTX 4090) and 3.22 (RTX 4070 Ti), the reference 3.17. Qwen 3.5's
  NVFP4 rate 2.56 crosses at b = 2.56 / 0.946 = 2.71: the L40S (2.41), L40 (2.44) and L4 (2.54) read
  it DRAM-bound, the reference SM-bound; the RTX 6000 Ada (2.70) sits at the crossover. The RTX 4080 (3.77), 4070 (4.43) and 4060 (4.61) lie above the span the
  factor rows were read over.
- gb20x's lab cards read 4.38 (RTX 5090) and 5.22 (RTX 5070 Ti); the RTX 5070 (5.57) and 5060 (5.98)
  lie above. The GB10 (12.1: 48 SMs, 273 GB/s, about 2.3) lies far below, and is another chip with
  memory shared with the host.

**A rule on b was written and not taken.** Gating each codec on the board's bound form (an SM-rate
row where b lies on the reference's side of r, within 6 %; a factor row up to the higher lab card's
b, within 6 %) held every prediction written before it ran (14 boards, test_choice). It reads the
board's clock and DRAM rate, continuous facts, into the KV codec: the byte class (B1,
deterministic-decisions.md) reads only discrete device facts, so that a generation's boards write the
same bytes. It is not merged.

**Rule.** A reference card decides only for the compute capability its lab cards share
(`ReferenceCard::minor`, a discrete fact): Ada's 8.9, gb20x's 12.0. A board of the generation with
another minor (the GB10, 12.1) runs and estimates on the generation's rows, and its reference
decides nothing (`Reference::other_capability`; gate `reference_other_capability`, opened by the KV
read factors on two lab cards of its own capability, `capability_lab_cards`). This is the rule the
selector's measured rules already keep (generation.h: a rule measured on one capability's boards
keeps that capability exactly).

**What stays.** Within one capability every board decides as its reference card. Where a board's b
puts a codec in another bound form, the decision may not be that board's fastest; the estimate,
priced on the board, shows its own time, and the choice says the decision was made on the reference
card. The L4 / L40 / L40S NVFP4 case and the boards above the span are named here, not gated.

**What moves.** The GB10's plan, where gb20x's reference card decided before: the KV codec keeps the
engine's automatic one; the quantization goes by the quant rule (the largest that fits, gate
`quant_switches_closed`) instead of by worth; the drafter is the speculation profile's. Its
activations stay `fast`, as on gb20x already (no exact-route factor there). The MoE prefill chunk is
withdrawn too (`chunk_decides`), which changes nothing today: only Ada's chunk curve is its own. The
GB10 has no row in gpu_facts.json's boards, so no plan golden moves, and no lab board moves: every
lab card's minor is its reference card's. A reference row of the GB10's own (12.1) would need the
lookup keyed by the minor, not only the generation (`reference_of`, `kv_decides`).

## 84. The MoE R8 token limits are declared rules with their cards; Ampere measured, keeps four (#616 step 5, 13.11, measured)

(Superseded by DECISIONS 136: the limits by generation are gone: R8 decodes an expert at every decode width by one rule of the shape.)

**Decision.** The widest R8 call of a MoE expert bank (`r8_token_limit`) is read from records in
`src/ops/moe/moe_regime_rules.h` instead of a compute-capability literal and two predicates whose
evidence lived in comments. Each record names what it decides, its predicate (a generation of
`core/generation.h`, or a bank's format and layout and the board's DRAM bytes per SM cycle), the
cards it was measured on, the margin and the source, and a label: measured (two or more cards),
single_card or unmeasured. One rule per generation: Ada and consumer Blackwell eight tokens
(RTX 4090 and 4060 Ti; RTX 5090 and 5070 Ti), Ampere four (RTX 3090 and 3060, below), Turing four
(RTX 2080 Ti only), Volta, the A100, Hopper, datacenter Blackwell and Thor four, unmeasured. A
generation the table does not know takes the unknown rule: four, labelled unmeasured. The bank
rules (FP4 elements; frag Q4_K, Q4_0, no roofline, many DRAM bytes per SM cycle) keep their order
and limits. The RTX 2080 Ti's Q6_K at four tokens (R8 +25 % in two runs) is recorded, not
applied: the lab has one Turing card. `test_moe_regime_rules` holds the labels against the cards,
that only a measured rule widens the limit past four, and the limits of substituted boards. No
limit moves: the MoE plan goldens are byte-equal.

**Prediction, written before the Ampere runs.** The law put to the sweep: R8 decodes on the SM's
INT32 lanes (dp4a), the register MMA on its tensor cores, so R8's margin above four tokens follows
x = INT32 lanes per SM / DRAM bytes per SM cycle (bandwidth over SMs times the boost clock). It
orders the five boards swept on 2026-11-03: RTX 2080 Ti x 10.9 (T = 5..8: Q6_K +38..+45 %, Q3_K
+15..+19 %), RTX 4060 Ti 19.2 and 4090 20.5 (-0.4..-7 %), RTX 5070 Ti 24.5 and 5090 29.2
(-5..-15 %, 128 INT32 lanes a SM). The RTX 3090 (9.5) and 3060 (8.8) sit below the 2080 Ti.

**Measured.** `moe_bench`, H 2048, F 512, E 128, k 8, published layout, the gate/up stage on R8
w4r1 against the A16 register MMA (auto plan), T = 1..8, two passes on each card (within 2 %); on
the RTX 3090 the medians of Q4_K and Q6_K at T = 4 and 8 are within 3 us of their nsys kernel sums.
R8 against the register MMA:

| | predicted T = 5..8 | RTX 3090 T = 5..8 | RTX 3060 T = 5..8 | RTX 3090 T = 1..4 | RTX 3060 T = 1..4 |
|---|---|---|---|---|---|
| Q6_K | +40..+60 % | +3..+6 % | +8..+11 % | +4..+7 / +4..+7 / +1..+3 / -1..-2 % | -2..0 / -2..-1 / +1 / +1 % |
| Q3_K | +15..+30 % | -5..-8 % | -3..-7 % | -11..-15 % | -17..-19 % |
| Q4_K | 0..+15 % | -3..-5 % | +1..+8 % | -14..-17 % | -13..-19 % |
| Q5_K | -10..+5 % | -5..-9 % | -1..+6 % | -16..-20 % | -12..-20 % |
| IQ3_XXS | -5..+10 % | -8..-10 % | -6..-10 % | -20..-25 % | -21..-28 % |

At T = 1..4 the prediction (R8 ahead by 10..25 % on Q4_K, Q5_K and IQ3_XXS) held; it missed Q6_K at
four tokens (predicted +15..+35 %, measured -1 / +1 %) and Q3_K at three and four (predicted within
10 %, measured -11..-18 %). Above four tokens the law is refuted: both Ampere cards, below the
2080 Ti in x, are near Ada, a quarter of Turing's Q6_K loss and R8 ahead on Q3_K. Within Ampere the
order holds (the RTX 3060, lower x, loses more on Q6_K, Q4_K and Q5_K and wins less on Q3_K). The
2080 Ti's T = 5..8 cells were timed on the eight-token experiment branch (be7fa880), not on the
kernels the 3090 and 3060 ran; whether the cross-generation miss is Turing's (no cp.async, a
register MMA on f16) or that tree's is open. No rule reads the law.

**Why Ampere keeps four.** Above four tokens the two cards disagree on Q4_K and Q5_K and both lose
Q6_K (up to +11 %); a limit wider than the narrow one needs both cards of the generation. Q3_K and
IQ3_XXS win on both (-3..-10 %): a per-format widening is a rule kind the table does not have yet,
and would want an end-to-end check at C = 5..8 first.

**Open.** Re-time the RTX 2080 Ti's T = 5..8 cells on current kernels; the per-format widening for
Q3_K and IQ3_XXS on Ampere; the A100, Hopper and datacenter Blackwell stay unmeasured.

## 85. The choice's prefill prices the route the selector runs (#613 PR-9, 12.11, rule; no new measurement)

**Decision.** The configuration choice's prefill estimate asks the generic selector which kernel
each trunk linear's prefill call runs (`route_query`, `prefill = true`, on the planned board's
class), instead of assuming it from the file's class. The engine registers the query for the plan
(`runtime::register_plan_prefill_route_query`, beside the MoE op's); `product::with_prefill_routes`
hands the choice the answer per linear, width and activations (`ModelFacts::prefill_routes`:
ggml's matrix kernel, the W4A8 tiles, another 8- or 4-bit kernel, a 16-bit kernel). The choice
then prices each linear on that route. A linear the selector runs on the kernel the file's tile
law assumes (MMQ's tiles, `kMmqTileCost`, on a board where MMQ pays; the K-quant W4A8 tiles,
`kW4a8KquantCost`, elsewhere; the int8 tile for a Q8_0 file) keeps that law. A Q8_0 linear the
selector runs on the W4A8 tiles takes its int8 tile (`kTileCost`, DECISIONS 67), not the K step of
the file's format. Every other answer goes to its activations' share of the generation's peak
(a 16-bit kernel's at the BF16 share, `prefill_eta`), Transferred: that includes a K-quant
linear answered on the other tile kernel than the file's branch assumes (W4A8 where the branch
prices MMQ, or MMQ where it prices the K-quant W4A8 tiles), although a law for that kernel exists
(no such answer occurs at a 7K prompt on any registry board). The basis of a linear priced by another
law is that law's (its row's cards), as the int8 tiles' own path reads it: the selector's answer
never makes an estimate more precise than the law it is priced by, whatever authority answered.
Not asked: exact activations (the 16-bit route, priced as such), NVFP4, an expert's bank (its
route is the plan's `expert_banks`), Volta (its CUTLASS route and rows, DECISIONS 70), a linear
whose format neither the file nor the label names, and a program that registers no query
(ninferno-ui): there the tile laws' kernels stand, as before. The class the plan asks on is the
board's synthetic one (`synthetic_device_class` with the board's machine facts), as for the MoE
query (DECISIONS 79), and a host's plan asks it too (`choose_for_artifact`): the answer reads the
default route tables of that class, never the host's own tables nor an explicit `--route-table`.

**Why not the selector's price.** #613's plan prices the selector's route with its own cost model
(`price_routes`) at this step, but the shared MMQ and W4A8 terms (PR-5, PR-6) are not in yet: on
the lab's boards the selector's price of a dense Q8_0 linear's W4A8 tile is 1.2-2.2x the int8
tile's clock count the choice prices it by (Qwen3.5 9B's linears at a 1024-token chunk: RTX 3060
and 3090 1.2x, 5070 Ti 1.5x, 5090 1.7-1.8x, 4060 Ti 2.0x, 4090 2.1-2.2x; the census holds the
choice's law within -2 .. +6 % on five cards, DECISIONS 66), and its MMQ term is format-blind
(`kMmqEfficiency` for every format: Q4_K and Q6_K the same 864.8 us for the 2 x 12288 x 4096
gate/up where the choice's per-format K steps give 994 and 1150 us on the RTX 4090; the RTX 2080
Ti's MMQ at 0.53-0.59x the choice's). Taking it would move every K-quant and Q8_0 prefill
estimate and lose the per-format information the choice was measured on. The route is shared now;
the price follows when PR-5 and PR-6 make the selector's terms the counted per-format ones, and
the choice's tables become their fixtures.

**What it changes** (`ninferno_choice_prefill_routes_test`, the selector of this tree on every
board): on master's routes the selector runs every trunk linear on the kernel the tile laws
assumed but one kind, a Q8_0 linear in a K-quant file (Qwen3.5 9B's Gated DeltaNet
out-projection in its Q6_K and UD-Q4_K_XL files), which it runs on the W4A8 int8 tile where the
choice priced it on MMQ's (or the K-quant W4A8) tile at the file's step. Of the 329 measured
prefill points (`prefill_measured.json`) 28 move, those two files on seven cards at 7K and 22K
tokens: rms of all points 5.09 % -> 5.10 %, of the moved ones 3.00 % -> 3.24 % (the Q6_K file
+0.9 .. +1.2 % faster on Ada and Blackwell: further from the RTX 4090's, 5090's and 5070 Ti's
measurements, which it already priced fast, closer to the RTX 4060 Ti's and 4070 Ti's; the
UD-Q4_K_XL file -0.4 .. +0.4 %). Over every registry board with tensor cores at the fixtures' models and
quantizations (1326 estimates at a 7K prompt), 158 move, the same two files only: Ada -0.5 .. +1.5 %,
Ampere -1.0 .. +0.6 %, Blackwell -0.2 .. +2.3 %, Turing -0.5 .. +0.2 %; no basis changes. The
datacenter rows (A100, H100, B200) do not move: no tile law reads them, and the selector runs
their linears on A8 kernels as the share assumed. Once Hopper and GB100 carry no fitted route
scales (#821), the selector runs their linears at 16 bits under int8 activations and their
estimate moves to the BF16 share (#822; `prefill_prices_the_selectors_route` in
`ninferno_choice_test` checks that case on the H100 with a stand-in answer).

**Open.**
- The price itself (PR-5, PR-6, then this client prices by `price_routes`).
- A 16-bit linear inside a K-quant file (a GGUF's F16 or BF16 projections) is priced at the BF16
  share where the selector answers A16, a coarse price.
- A K-quant linear the selector answers on the other tile kernel than the file's branch (W4A8 on
  the MMQ branch, MMQ on the K-quant W4A8 branch) takes the int8 share, not `kW4a8KquantCost` or
  `kMmqTileCost`: latent (no such answer at a 7K prompt on any registry board), to price by that
  law when one appears.
- The RTX 4090's and 5090's Qwen3.5 9B Q6_K estimates are now over the measured points by +6.3 and
  +4.8 % at 7K tokens (+4.1 and +3.3 % at 22K): with the route the selector runs, another term
  over-predicts the speed on Ada and Blackwell. It is to be found from the facts, not refitted.
- Volta's prefill is not asked (its CUTLASS gates mirror the selector's `volta_cutlass_takes`, a
  second copy); ninferno-ui registers no query (#766).
- Not run on the stands.

## 86. The Qwen3.5 curve transfers to an unmeasured size where every measured size agrees within the answer noise (#618 step 9, 14.11, rule)

**The question.** #914 gave five Qwen3.5 sizes (0.8B, 2B, 4B, 9B, 27B) their own quantization
curves. A model of the family that is none of them (another size, a fine-tune's own weights) read
the 9B's curve as an estimate, which never decides (#368). When may it decide?

**Rule.** The 9B curve's point of a label decides for such a model (`QualityAuthority::Transfer`,
weighed as a measurement in `plan_quants`) where every measured size's point of that label lies
within the family's answer noise of the 9B's, and the model's weights lie within the measured
sizes (no extrapolation in size). The noise is the answer scale's (`kAnswerScales`: 0.2 points of
MMLU-Pro over 40 points per KLD = 0.005 KLD), declared before these curves were measured: two
quantizations closer than that cannot be told apart by their answers. It is not read off the
curves.

The value transferred is the 9B label's own point: the row's bits within 0.05 of it (as the
family's label proxy, #299), never an interpolation; a label at other bits, or a mislabelled file,
stays an estimate. The size range is that of the sizes that measured the label. The tolerance is
absolute KLD, not log KLD as #618's plan row says: the answer scale is linear in KLD (40 points per
KLD), so the noise it cannot resolve is a fixed KLD, not a ratio. In the trade, though, 0.005 KLD is
not small: at the worth's lambda of 25 it weighs as 12.5 % of a request's time, wider than the 9B's
own Q6_K to Q5_K_S gap (0.0047). A transfer is a value the answers cannot tell from the truth, not
one the worth cannot tell; a tighter rule waits for a worth-side resolution (#915).

**What moves.** The labels that pass, where the file's bits match the 9B label's within 0.05 (a
label's bits shift with the model's size: Q6_K at every measured size, 6.649 to 6.686; UD-Q5_K_XL
only near 9B to 27B, 6.016 to 5.997 against the 0.8B's 6.333; Q5_K_S near 5B to 25B; elsewhere the
label stays an estimate): Q6_K, UD-Q5_K_XL and Q5_K_S (the largest gap, the 2B's
Q5_K_S, 0.00443; the 2B's points are one card's, so their margin is inside that card's spread).
Q5_K_M just fails (the 2B's lies 0.00503 below the 9B's), and every 4-bit and lower label fails (the
2B's UD-Q4_K_XL 0.006 below, the 0.8B's Q4_K_M 0.007 above). A model outside the sizes that measured
a label transfers nothing. No plan golden moves: no fixture model is an unmeasured size of the
family.

## 87. The drafter is priced on the board by its own round cost; the storages stay the reference card's (#618 step 6, 15.11, rule; no new measurement)

**The question.** A generation's reference card decides the storages (KV codec, activations, state
dtype, chunk), so that a generation's boards write the same bytes (B1, deterministic-decisions.md).
The drafter writes no other bytes for a given chip type and request schedule and carries no accuracy
term: it is B2, which may read the board's canonical facts. Step 6 asked that it be priced on the
board.

**What the code already does.** The drafter's gain that `choose()` weighs is the speculation profile
resolved for the plan's own board (`inputs.gpu`, plan_choice.cpp `drafter_axis`), never re-resolved
for the reference card. On the registry's path (`profile_for_target`, spec/pairs.cpp) that is:
- a board whose rates match none of the target's lab boards, in a generation whose rates the round
  cost knows (`kSmallTEta`: Ada, GB20x): the pair's tokens a round over R(k) priced on the board's
  own DRAM rate, SMs, clock and launch facts (`priced_by_facts_for`, DECISIONS 53);
- a lab board itself: its own record, or, where two or more lab cards of the generation measured
  the target, their median round cost (`generation_median`), not its own alone;
- a generation without those rates (Volta, Turing, Ampere and the others): the generation's lab
  cards' measurement (their median, or the one card's), whatever the board's rates, else a
  transfer said as one.
Outside that path the gain is not the board's own either: a published manifest profile is picked
along the board's similarity chain (a similar chip's, or the `"*"` profile under its stand-in load
cap), and the built-in default's load table is a literal. So the board's rates reach the drafter's
order through R(k) on Ada and GB20x boards the lab did not measure; the plain decode seconds the gain
scales are the reference card's, the same factor for every drafter.

**Rule.** No pass in `choose()`: a first version (#910's draft) re-priced the chosen storages'
candidates on the board's rates, but a drafter only scales the decode by its gain, which reads no
card fact there, so the pass could not move a drafter by the board's rates; where it moved one, it
changed the equal-KLD tie of `resolve_within_resolution` instead (a separate question). The step is
closed by the property, not by new pricing.

**Property.** test_spec_round_cost, on the registry's path: every registry target's profile for
every target board of the facts table, its key built from the board's row (its memory, L2, laptop
clock and mma_slow included), is the same for boards that share the chip, SMs and rates whatever
their memory or name; and every (target, board) whose rates match none of the target's lab boards,
in a generation with the round cost's rates, is priced by its own facts (`load_basis` "facts").
The published profiles' memory ranges (`"mem"`) are outside it: they select by memory.

**What moves.** Nothing: no code path changes, no plan golden moves.

## 88. The GB20x MoE chunk is decided by the carried curve, verified on two of its cards (#618 step 2, 15.11, rule from an A/B)

**Before.** #659 typed the chunk's basis: Ada decides by its own measured shares (`Own`); another
generation whose own MoE prefill rate rests on two lab cards carries the shares' slope to estimate
its best chunk (`CarriedCurve`, `chunk_estimate` in the plan) and keeps the default 1024 (#300:
another generation's rows estimate, they do not decide). The estimate was a prediction for an A/B.

**Measurement (verifies, fits nothing).** RTX 5090 and RTX 5070 Ti at master 49cacc619, prefill
tok/s, median of 3 (perf_matrix), chunks 1024 / 2048 / 4096. The plan's estimate: 4096 for all
three models (the 5070 Ti's Q3_K_S: 2048).

| card | model | prompt | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|
| RTX 5090 | Qwen3.6-35B-A3B UD-IQ3_XXS | ~1.8K | 14289 | 16816 | 16789 |
| RTX 5090 | Qwen3.6-35B-A3B UD-IQ3_XXS | ~21K | 15272 | 17626 | 19061 |
| RTX 5090 | Qwen3.6-35B-A3B UD-Q3_K_S | ~1.8K | 16217 | 19955 | 19797 |
| RTX 5090 | Qwen3.6-35B-A3B UD-Q3_K_S | ~21K | 17082 | 20002 | 22101 |
| RTX 5090 | gemma-4-26B-A4B UD-Q4_K_M | ~1.8K | 18452 | 20882 | 20524 |
| RTX 5090 | gemma-4-26B-A4B UD-Q4_K_M | ~7.8K | 19266 | 21631 | 22740 |
| RTX 5070 Ti | Qwen3.6-35B-A3B UD-IQ3_XXS | ~1.8K | 7380 | 8879 | 8890 |
| RTX 5070 Ti | Qwen3.6-35B-A3B UD-IQ3_XXS | ~21K | 7557 | 8871 | 9692 |
| RTX 5070 Ti | Qwen3.6-35B-A3B UD-Q3_K_S | ~1.8K | 8604 | 10141 | 10168 |
| RTX 5070 Ti | Qwen3.6-35B-A3B UD-Q3_K_S | ~21K | 8546 | 9904 | 10859 |

Where the estimate is 4096 it held at every point: 4096 is the fastest at the long prompts (+5 to
+11 % over 2048) and ties 2048 at the short ones (within 2 %, inside the runs' spread). The 5070
Ti's Q3_K_S estimate is 2048, against a measured 4096 faster by 9.6 % at 21K: the one point where
the board-priced estimate missed (its cause is open, #926; the deciding price, below, is the
reference card's).
1024, today's pick, is the slowest everywhere (12 to 23 % below the best). Decode does not move
with the chunk (within 1 %).
#659's own written prediction for gemma (2048 at every ask) was wrong at 7.8K; the plan's estimate
(4096) was right. gemma does not start on the 16 GB 5070 Ti (15.78 GiB of weights), so its chunk
has no point there.

**Rule.** A generation whose carried curve a sweep on two of its own cards verified decides its
chunk by speed (`ChunkBasis::VerifiedCurve`, `kMoeChunkVerified`: gb20x, 2 cards; the Qwen MoE on
both cards, gemma on the RTX 5090 alone, since it does not start on the 5070 Ti). The decision is
priced as Ada's is, on the generation's reference card (`decision_seconds`), with the same
`request_seconds` the estimate prices on the board; a wider chunk must still hold the settled
context on the board. The record is the sweep, not a constant: no rate is refitted, the curve and the
generation's prefill rows are unchanged. A capability the sweep's cards do not have (12.1, the
GB10: its reference row does not decide) and a lent generation keep `CarriedCurve`.

**The deciding prediction against the measurement.** The picks of this rule's build (`--plan`,
the plan's own ask and context), against the fastest measured:

| card | model | picked (context) | fastest measured |
|---|---|---|---|
| RTX 5090 | Qwen3.6-35B-A3B UD-IQ3_XXS | 4096 (262144) | 4096 at 21K, 2048 = 4096 at 1.8K |
| RTX 5090 | Qwen3.6-35B-A3B UD-Q3_K_S | 4096 (262144) | 4096 at 21K, 2048 = 4096 at 1.8K |
| RTX 5090 | gemma-4-26B-A4B UD-Q4_K_M | 4096 (262144) | 4096 at 7.8K, 2048 = 4096 at 1.8K |
| RTX 5070 Ti | Qwen3.6-35B-A3B UD-IQ3_XXS | 4096 (149248) | 4096 at 21K, 2048 = 4096 at 1.8K |
| RTX 5070 Ti | Qwen3.6-35B-A3B UD-Q3_K_S | 2048 (81344) | 4096 at 21K (+9.6 %), 2048 = 4096 at 1.8K |

Four of the five picks are the fastest at every prompt. The 5070 Ti's Q3_K_S pick is tied at the
short prompt and 9.6 % slower than 4096 at 21K, though a plan pinned to 4096 holds a larger
context there (88704): the price ranks 2048 inside the tie at the plan's ask, where the
measurement says 4096 wins at long prompts. That is a miss of the model, recorded as one, not fitted
(#926); the pick is still 16-18 % faster than today's 1024 at both prompts.

**What moves.** The chunk of an MoE plan on a gb20x board (5060 Ti, 5070, 5070 Ti, 5080, 5090 and
the laptop parts of 12.0) moves from 1024 to the curve's fastest (2048 or 4096 by the ask and the
memory). The choice test's Blackwell case: 2048 picked for a 2048-token prompt, the estimate gone.
No selector golden moves (the chunk is the plan's, not a route's).

## 89. Volta MoE prefill: the expert stages run on the HMMA kernel, at about a fifth of the tensor peak (#616 step 8, 15.11, census; no rule change)

**Question.** #616's review counted "Volta MoE prefill 3x behind llama.cpp" as open: gpt-oss-20b at
26K tokens did 996 tok/s against llama.cpp's 2888 on the V100, two thirds of the time in the
grouped W4A8 MXFP4 stages on dp4a (`moe_volta_hmma.cu`'s header). That figure predates the HMMA
expert kernel. The census decides between widening `volta_hmma_admitted` and an f16-decode
cuBLAS stage.

**Census.** Quadro GV100 (80 SMs) at master 7515f7512. One timed prefill per point, nsys 2025.1.3
with CUDA graph nodes traced, the kernels' time in the request's window (attention includes the
d256 flash path):

| model | prompt | tok/s | HMMA experts | attention | W4A8 dp4a | other |
|---|---|---|---|---|---|---|
| gpt-oss-20b MXFP4 | 3711 | 4169 | 77.0 % | 9.9 % | 0.7 % | 12.5 % |
| gpt-oss-20b MXFP4 | 23701 | 2889 | 52.1 % | 39.4 % | 0.1 % | 8.5 % |
| Qwen3.6-35B-A3B UD-Q4_K_M | 3912 | 3245 | 55.2 % | 2.7 % | 0.9 % | 41.3 % |
| Qwen3.6-35B-A3B UD-Q4_K_M | 25596 | 2976 | 49.6 % | 14.6 % | 0.1 % | 35.7 % |

On the Qwen MoE the "other" is mostly the dense projections on CUTLASS sm70 (14.4 % at 3.9K, 12.7 %
at 25.6K) and the gated delta net's chunk recurrence (11.8 %, 10.6 %).

**Reading.**
- The 3x is gone: gpt-oss-20b at 23.7K runs at 2889 tok/s, against llama.cpp's 2888 recorded at
  26K (not measured again).
- Widening `volta_hmma_admitted` gains at most the dp4a share left, under 1 % for these formats
  (it admits MXFP4, Q8, Q4_K / Q5_K / Q6_K, Q4_1, Q5_0 / Q5_1). Q4_0 experts, left out on purpose,
  still run on dp4a; no Q4_0 MoE was measured.
- The HMMA kernel is not at its limit. gpt-oss-20b's experts are about 4.78 GFLOP a token, so the
  kernel does 26 TFLOP/s at 3.7K and 27 at 23.7K, against the GV100's tensor peak of about 133
  (80 SMs x 8 tensor cores x 128 FLOP x 1.627 GHz): about a fifth.
- An f16-decode stage on cuBLAS / CUTLASS is therefore not ruled out by the census. It is one of
  the two options #928 predicts from counts, the other being a wider tile or a decode out of the
  K loop.

**Decision.** No rule change from the census. #616 step 8 closes on it. The expert kernel below
its limit is #928 (#619's process: counts, a prediction, then an A/B on the GV100).

## 90. IQ4_XS and Q3_K take the column tile of least work where their own grids ran (#619 step 13, 15-16.11, measured)

**Revised 16.11 (supersedes the Decision paragraph below for Q2_K, Q3_K and Turing).** The rule is: IQ4_XS on Turing, GA10x, Ada and GB20x; Q3_K on GA10x, Ada and GB20x; **Q2_K on no generation**.
- **Q2_K fails the frozen 0.5 % bound on each generation's large chip,** at the row's f: RTX 3090 1.77 %, RTX 4090 3.83 % (R2 met), RTX 5090 1.81 %. The small chips pass: 3060 0.16 %, 4060 Ti 0.03 %, 4070 Ti 0.26 %.
  - The bound is not narrowed, so Q2_K keeps the fewest tiles until #941's term for its 70 144-byte tile is predicted and verified.
  - The table would gain 13 pp on the 3090, measured −11.7 % in its A/B. That is the price of the missing term, recorded in #941.
- **Q3_K: grids on six cards** at the row's f, against the fewest tiles:

  | card | at the row's f | fewest tiles |
  |---|---|---|
  | RTX 3060 | 0.08 % | 8.06 % |
  | RTX 3090 | 0.05 % | 8.37 % |
  | RTX 4060 Ti | 0.05 % | 6.60 % |
  | RTX 4070 Ti | 0.00 % | 6.29 % |
  | RTX 4090 | 0.29 % | 6.44 % |
  | RTX 5090 | 0.22 % | 7.82 % |

  - A/Bs over 144..256 tokens: 3060 −8.6 %, 4070 Ti −7.1 %, 5090 −9.4 % (predicted −8, −6 and −6). The 448-token tie is +1.6 % on the 3060; no other size is slower.
  - The 3090's 0.05 % shows the large-chip cost is Q2_K's tile, not the chip.
- **IQ4_XS on Turing.**
  - Grid on the 2080 Ti: 0.64 % at f 0.20 (my 0.5 % bound refuted), least 0.31 % in (0.20, 0.33], fewest tiles 7.82 %.
  - Turing ranks by its launch law, not by f, so the A/B decides: the production ranking against the fewest tiles is −9.0 % (predicted −6 %), and no size is more than 0.3 % slower.
  - Further IQ4_XS grids: the 4090 0.19 % against 5.02 %.
- **Not joined yet, a follow-up:**
  - IQ3_XXS: grids pass on four cards, but the 5090's A/B is +5.5 % at 448 tokens, which is not named yet.
  - Q5_K: grids running.

**Decision.** `mmq_columns::work_tiles_format` takes the generation as well as the format. Q4_K and Q6_K are unchanged: every generation with `mmq_work_tiles` (DECISIONS 74, 78). IQ4_XS joins on GA10x, Ada and GB20x, and Q2_K on GA10x and Ada. Q2_K stays off GB20x: its grid there (RTX 5090) leaves 1.81 % regret at f 0.10 against the 0.5 % bound written before the run, with the 128-column tile 8-11 % slower than two 64-column ones (one 70 144-byte CTA a SM against two), a term the tile law lacks (#941). On those generations ggml's matrix kernel ranks the widths 16, 32, 64, 80, 96, 128 by the least work at the row's own `mmq_tile_fixed` (GA10x and Ada 0.20, GB20x 0.10), as it does for Q4_K. Every other format, and these two on every other generation, keep the fewest tiles. Turing's launch law was fitted on the Q4_K / Q6_K grid, so IQ4_XS and Q2_K wait for a Turing grid of their own. The 80- and 96-column kernels are already built for those architectures for every format (`work_tiles_arch`), so no kernel is added.

**Grids** (the DECISIONS 74 kit, `tools/bench/run_524_turing_grid.sh` with `ARCH_CC` and `PRED`; Qwen3-8B IQ4_XS and Q2_K, 8 widths × 21 slice sizes × 2 visits, 4 requests a point, k = 7 probed exact, request noise 0.3 %):

| card | format | predicted f (range) | regret at the row's f | least bucket | fewest tiles |
|---|---|---|---|---|---|
| RTX 3060 | IQ4_XS | 0.30 (0.22..0.40) | 0.12 % (0.20) | 0.00 % (0.200..0.333) | 6.75 % |
| RTX 4070 Ti | IQ4_XS | 0.30 (0.22..0.40) | 0.00 % (0.20) | 0.00 % (0.111..0.200) | 4.88 % |
| RTX 4060 Ti | Q2_K | 0.15 (0.10..0.25) | 0.03 % (0.20) | 0.02 % (0.200..0.333) | 9.02 % |
| RTX 5090 | IQ4_XS | 0.15 (0.10..0.25) | 0.21 % (0.10) | 0.21 % (0.059..0.111) | 6.53 % |
| RTX 4060 Ti | IQ4_XS | 0.20 (0.11..0.33) | 0.07 % (0.20) | in #619 | 5.35 % |
| RTX 3060 | Q2_K | 0.20 (0.11..0.33) | 0.16 % (0.20) | in #619 | 10.17 % |
| RTX 4070 Ti | Q2_K | 0.20 (0.11..0.33) | 0.26 % (0.20) | in #619 | 9.53 % |
| RTX 5090 | Q2_K | 0.10 (0.06..0.20) | 1.81 % (0.10), refuted | 1.81 % (0.059..0.111) | 16.39 % |

The last four rows were predicted after the first IQ4_XS grids refuted 0.30: the row's own f, range its bucket and the next. Their least buckets and the law's fit are in #619. The work law does not fit any of the first four (lack-of-fit 3.8 to 16, above the a priori 3), so R5 gives no verdict and the fit's f is not a measurement. The decision rests on the regret buckets, as DECISIONS 74's did.

The prediction was wrong for IQ4_XS on GA10x and Ada. It put the fixed share at 0.30, on the reasoning that IQ4_XS's table decode costs 1.5-2× Q4_K's per weight and the decode is the fixed part. The grids' least regret lies in or next to Q4_K's bucket. So the decode is not what sets the share (or the J part grows with it). The row's f is kept, not a new one fitted: 0.20 is within 0.12 % of the best width on both cards.

**Measured** (A B A B, three rounds of four requests, the same hooked binary; old = the fewest tiles, new = the work table at the row's f):
- **RTX 4070 Ti, IQ4_XS at f 0.20.**
  - By prompt size: 136..160 tokens −14.3..−14.4 %, 176..192 −9.5..−9.6 %, 264..288 −10.9..−11.0 %, 96 −6.3 %, 448 −1.3 %; 128, 200..256, 320..512 within 0.6 %.
  - The 144..256 mix is 53.76 → 50.58 ms (**−5.9 %**). The prediction from the grid was the regret difference, about −4.9 % over the grid's sizes, and the Q4_K bracket was −8.2..−5.4 %.
- **RTX 5090, IQ4_XS at f 0.10.**
  - By prompt size: 136..160 −16.2..−16.5 %, 176..192 −10.6..−10.7 %, 200..240 −2.1..−2.5 %, 264..288 −12.6..−13.0 %, 320 −8.0 %, 96 −6.7 %; 128, 256, 384, 512 unchanged.
  - The mix is 22.96 → 21.23 ms (**−7.5 %**); about −6.3 % was predicted from the grid.

- **RTX 4060 Ti, Q2_K at f 0.20.**
  - By prompt size: 136..160 −23.3..−23.6 %, 176..192 −14.6 %, 264..288 −15.0..−15.2 %, 96 −12.2 %, 320 −7.7 %; 128, 200..256, 384..512 within 0.1 %.
  - The mix is 111.89 → 101.45 ms (**−9.3 %**); about −9 % was predicted from the grid.

- **RTX 3060, IQ4_XS at f 0.20.**
  - By prompt size: 136..160 −18.5..−18.7 %, 176..192 −11.8..−12.2 %, 264..288 −12.9..−13.1 %, 96 −9.1 %, 320 −4.0 %; 128, 200..256, 384, 512 within 0.4 %.
  - 448 tokens is **+2.4 %** (228.1 → 233.6 ms). At f 0.20 five 96-column tiles tie four 128-column ones (4.0 against 4.0 tile steps), the rule takes the narrower, and the card runs it slower. Q4_K has the same tie, so this is the rule's tie, not the format's; it stays until a tie term is counted.
  - The mix is 129.34 → 119.64 ms (**−7.5 %**).

- **RTX 3060, Q2_K at f 0.20.** 136..160 −24.6..−24.8 %, 176..192 −14.2..−14.5 %, 264..288 −15.1..−15.2 %, 96 −16.8 %, 320 −8.8 %; 448 **+2.6 %** (the same tie as above); the mix 169.08 → 152.60 ms (**−9.7 %**).

No other size is slower on any card.

**Route choice.** The selector's MMQ term now prices the tile the kernel runs for these formats: the work table's width, not 8-column steps. `route-tune` at the branch head (RTX 4070 Ti, 4060 Ti, 5090) has every cell the change moves onto ggml_mmq at 192 tokens as the fastest timed route. One direction got worse, on the RTX 4060 Ti, Q2_K at 48 tokens:
- 4096x4096: W4A8 64x64 at 76.8 µs against ggml_mmq's 69.6 (+10 %);
- 1024x4096: rmma at 36.4 against 29.3 (+24 %).

At 48 columns the kernel runs a 64-column tile either way. The old term priced 48 columns and so cancelled #785's error (MMQ priced high and W4A8 low at T 17-64 on Ada); the new term prices the 64 the kernel runs and exposes it. Over the cells timed on both builds on that card the change is −5.3 %. The two regressed cells are #785's, recorded there, and not fitted here.

**Numerics.** As DECISIONS 74: a different width changes the stream-k split and so the sums' order.

## 91. The gated gate/up pairs keep T 2-4 on every measured card; DECISIONS 76's candidate rule is not taken (#613 PR-11, 16.11, measured on seven cards)

**Decision.** No route change and no rule. The vector rule's band (`kVecRuleMaxTokens` 4) and the
gated gate/up kernel at T 2-4 stay. DECISIONS 76 lacked the gated pair's own timings. The kit
`tools/bench/run_521_gateup.sh` has now run on seven cards: q4k 12288x4096 and 15360x3840 at T 2,
3 and 4, two passes each. It compares the gated kernel with the register MMA (rmma) and with the
twin estimate (two single launches; no production sequence runs it, DECISIONS 76).

The summaries, the kit's own table one file a card, are committed in
`tools/bench/data/gateup_521/`. They come from master 9761e792b (3060, 3090, 5070 Ti, GV100),
754e4b8c9 (4070 Ti) and d2e8b1eab (2080 Ti); the 4060 Ti's build is not recorded.

**Count.** 42 cells. The kit's d is gated minus min(twin, rmma), in µs. Its spread is max(|d1 -
d2|, 1.024 µs); a verdict needs both passes beyond it.

| card | gated wins | within spread | another wins |
|---|---|---|---|
| Quadro GV100 | 6 | 0 | 0 |
| RTX 2080 Ti | 5 | 1 | 0 |
| RTX 3060 | 3 | 1 | 2: rmma, 15360x3840 T 3-4, by 5.8-9.9 µs (2.7-4.7 %) |
| RTX 3090 | 3 | 3 | 0 |
| RTX 4060 Ti | 2 | 3 | 1: rmma, 15360x3840 T 3, by 1.7-1.8 µs (0.7 %) |
| RTX 4070 Ti | 3 | 1 | 2: the twin estimate, 15360x3840 T 2-3, by 2.7-4.2 µs (1.8-2.8 %) |
| RTX 5070 Ti | 4 | 2 | 0 |

- Gated wins or ties in 37 of 42 cells.
- The five losses are on three cards and one shape, and point two ways: rmma on GA106 and AD106,
  the twin estimate (not a production route) on AD104.
- No board fact found separates them. The 3060 and the 3090 are one generation with the same
  per-T issue term (DECISIONS 76's ρ, 5.8 % against 5.4 %), and only the 3060 loses.
- A rule that moved these cells would be a per-card literal, which the pillar forbids. The losses
  stay recorded here until a counted term names them. Candidates, for the 3060 and 4060 Ti only:
  the wave quantisation of the 15360-row grid over 28 and 34 SMs. The 4070 Ti's 60 SMs are not
  covered by that candidate.

**Seen in passing.** The kit's "fastest other" column (the route-tune winner) is the R8 pair
`r8.w4r1` / `r8.w4r2`, faster than all three kernels in some cells: 5 of 6 on the 4060 Ti, 3 of 6 on the 4070 Ti (by
1.4-1.7 %), 3 on the 3090, 2 on the 3060, 2 on the GV100. That ranking belongs to #613 PR-10
(`rules_r8` priced), not to the vector rule.

## 92. Q5_K takes the column tile of least work on GA10x and Ada (#619, 16.11, measured)

**Decision.** `work_tiles_format` adds Q5_K on GA10x and Ada. GB20x waits: there, its A/B leaves
448 tokens +3.5 % on the 64-column tile, which the law predicted at −3.7 %. Q4_K's A/B on the
same card gives −1.4 % at that cell, so the miss is Q5_K's tile, not the rule at f 0.10. The
predictions were posted in #619 before each run (f 0.20, range 0.11..0.33, bound 0.5 %).

| card | at the row's f | fewest tiles | A/B, 144..256 tokens |
|---|---|---|---|
| RTX 4060 Ti (Ada) | 0.05 % | 5.11 % | −6.2 % (predicted −5) |
| RTX 4070 Ti (Ada) | 0.00 % | 4.73 % | −5.7 % (predicted −4.5) |
| RTX 3090 (GA10x) | 0.00 % | 6.81 % | −7.4 % (predicted −6.5) |
| RTX 3060 (GA10x) | 0.07 % | 6.87 % | grid only (second GA10x card, review) |
| RTX 5090 (GB20x) | 0.17 % | 5.82 % | −7.0 %, 448 +3.5 %: not joined |

No size is more than 0.9 % slower in the three GA10x and Ada A/Bs. IQ3_XXS waits too: its grids pass on four
cards, but its A/Bs miss at single sizes (5090 448 +5.5 %, 4070 Ti 320 +1.4 % on a repeat). A
term for those tiles comes first.

## 93. The route policy is evidence by default (#614 F2, 17.11, rule from an A/B)

(Superseded by DECISIONS 122: the release's policy is `relative`. The walk below answers the calls
the ranking leaves.)

**Decision.** `--route-policy evidence` (#614 F1, `docs/maintainer/environment.md#route-policy`)
is the release's selection: a route-table answer that is `borrowed` or `transferred` (measured on
another board) yields to the ranker, which prices the call from the board's facts. `legacy`, the
first answering authority, stays an A/B setting and is taint by name.

**Evidence.** F1's predictions were posted in #614 before each run. Under evidence over legacy, the
RTX 5090 (the #502 shape), 4070 Ti and 3090 came out within τ of every prediction. The end-to-end
A/B on the RTX 5070 Ti, 3060 and 4060 Ti lost in one cell family only: q4_K A8 SwiGLU 12288x4096
at T 12 and 16, where the table's `ggml_mmq` went to the register MMA. Time went up 45 to 75 % on
the 5070 Ti, 35 % on the 3060 and 4 % on the 4060 Ti. Every other moved cell was within 1.1 % or
gained.

**The guard.** At 9 to 16 tokens a demoted `ggml_mmq` answer keeps the call when the ranker would
answer `rmma` (`keeps_mmq_boundary`, `src/ops/generic/route_authorities.cpp`). The cost model does
not price the MMA kernels at those widths: that is the missing term the loss names. This guard is
a measured boundary, not a fact-derived rule. It goes when that term is priced.

**Replay.** A manifest whose options record no policy predates F1 and is refused
(`route_policy_of` throws; `replay-routes` reports it and exits 2). The serve corpus runner refuses a
`server_start` record, a `route_pins.json` marker or a campaign directory without every route pin in
the same way: project-owned formats keep no fallback.

## 94. The MoE expert-call law ships as an estimating tool, not as the expert-plan authority (#619 step 11, 17-18.11, sealed grids on four boards)

(Superseded by DECISIONS 136: the law, its tool and `routes/moe_pick` are gone; the measured calls stay as the price's exam.)

**Question.** Can a grouped MoE layer's expert plan be ranked from facts alone? The plan is a
gate/up schedule and a down schedule, the 12 x 12 plans of `ninferno_moe_bench --plans sweep`. The
facts are the kernels' counted SASS (the kernel-facts `moer8` and `moegemm` sections), the
warp_inflight probe, and gpu_facts.json. #619 step 11 also asks per format: R8 or the register MMA?

**The law** (`tools/bench/moe_expert_law.py`, no GPU and no fitted constant). A stage takes
`max(t_dram, waves x c, t_issue) + c`:
- `t_dram`: the touched experts' weight bytes over the lesser of the bus and the SMs' rate at the
  bytes their warps keep in flight;
- `c`: one CTA's chain of K-loop iterations, each its static stalls plus one fetch latency;
- `waves`: the grid over the CTAs the SMs hold (registers, shared memory, threads, the CTA limit);
- `t_issue`: the busiest SM's warp instructions over four schedulers.

Only the plans the bank admits are priced (`r8_admits`' token limit). Each board's picks were
frozen in a CSV (`tools/bench/data/moe_law/frozen_<board>_*.csv`) before its sealed moe11 /
moe11b grids (E256 F512 and E128 F768, Q3_K..Q6_K, T 1..8; the grids stay on the stands, their
scores are #619's comments of 17-18.11) were read. The 5070 Ti's files predate the admission filter,
which its Q6_K miss led to (022bc4e33): its Q6_K cells were scored again after that change, not
frozen.

**Score.** A pass is a pick at most 12 % slower than the grid's best at every T, per format and
grid (max regret <= 12 %):

| board (facts) | law passes | against the route the bank runs today |
|---|---|---|
| RTX 5070 Ti (sm_120a) | 5 of 8 as frozen (both Q6_K grids missed; Q4_K E128 at exactly 12.0 %) | better on E256 Q3/Q4 (Q4_K mean 0.6 % against 6.6 %), equal on E128 |
| RTX 4070 Ti (sm_89) | 8 of 8 | the route closer still on E256 (its tables were tuned on Ada), equal on E128 |
| RTX 3060 (sm_86) | 5 of 8 | better on E256 Q3/Q4/Q5 (means 5.7-7.6 % against 12.5-15.4 %), equal on E128 |
| RTX 2080 Ti (sm_75) | 3 of 8 | about equal |

**Reading.**
- It beats today's route on the E256 F512 grid (256 experts, F 512) on the 5070 Ti and the
  3060, is behind it on the 4070 Ti's E256 grid (whose tables were tuned on its own generation),
  and equals it on the E128 grids.
- **The misses are one term.** On the 3060 E128 grid and the 2080 Ti, the grids' best down plan is
  rmma w4x1 at every T, which the law ranks below w1x4 / w2x2 (#987: why is not read yet).
- On the 5070 Ti's E128 Q3/Q4 the law and the route pick the same plans, and both sit at 12-14 %.
- R8 against the register MMA, per format: the law takes R8 for gate/up up to T 8 on Ada and
  GB20x and T 1..4 on GA10x and Turing, wherever the bank admits it, but for Q6_K on the 4070 Ti
  and the 3060, where it switches to rmma at T 3..4 though R8 is admitted. With the defects below
  pricing R8 low, its R8 picks are mostly the admission filter's.
- **Known defects of the tool** (Opus review of #988, found after the scores; the frozen files
  record the law as it was): it prices the R8 kernel of the mean tokens per job, where the runtime
  takes the next power of two at or above T; its R8 iterations assume 32 lanes a row (`r8_lanes`
  steps by fewer); the occupancy leaves out R8's dynamic shared memory; the quantizer's global
  waits are counted once, not per iteration. All four make R8 look cheaper. They are #987's,
  fixed with fresh holdouts.

**Decision.** The law does not replace the bank's expert-plan selection for v0.1.0: it beats it on
too few grids, and it misses the same term on two generations. It ships as the estimating tool,
with the frozen predictions and the moer8 / moegemm facts for sm_75, 80, 86, 89, 90 and 120a
(sm_100's six W4a8Nvfp4 GateUp rows read as unknown flow, so it has none yet). Its estimates carry
the defects above until #987, part of the block-ranking work after the release. #619 step 11
closes on this entry as a negative result for the selection: the counted law does not yet rank
the expert plans better than the bank.

## 95. Ampere's small-T eta from two lab cards: ga10x 0.258 (#794, 18.11, fitted)

Until now Ampere had one lab card (RTX 3060; its two board names are one ga106 chip). So it had no
`kSmallTEta` row: its round costs were not priced from facts, and #791's pool rule could not decide
on an Ampere board (#794). The RTX 3090 now has the 3060's three pairs (Qwen3.5-9B GGUF Q4_K_M with
DFlash, Qwen3.5-9B MTP GGUF Q4_K_M, Gemma 4 12B Q4_K_M with its assistant). Each has its own
spec-tune at master 2c544e2ad, and the round facts of the 3060 pair with the same target and
drafters.

**Prediction, frozen on #794 before the 3090's rounds were read.** Its Qwen rounds (k ≤ 7,
fit_eta.py's hold-out) priced at the 3060's one-card fit (0.269): mean of R measured / R facts
within ±5 %, rms at most 7 %, the bands of the Ada hold-outs. Result: **+4.4 %, rms 6.1 %: held.**
The other direction, the 3060 at the 3090's fit (0.248): +1.7 %, rms 5.9 %. On the other card's
pairs, the plan picks that card's measured best or a configuration within 2.7 % of it (the 3090:
Qwen MTP its best, Gemma 12B 1.6 % short).

**Decision.** `kSmallTEta` gets `{"ga10x", 0.258, 2}`: `fit_eta.py`'s fit over both cards, at 3
decimals, like the ada and gb20x rows. It is a **fitted constant** (no fact derivation exists,
DECISIONS 54), recorded in `fitted_holdouts.h` with the hold-out above. The registry carries the
3090's pairs (version 205), so `tests/test_round_cost_eta_fit.py` reads the row from them.

What moves: Ampere boards' speculation plans are now priced from facts. Before, they took the lab
card's measured profile or a transfer. The deep Qwen rounds (k 8-16) run about +25 % over their
facts on both cards, as on every other generation; the eta fit (k 4..7) and the hold-out (k ≤ 7)
leave them out.

**Supersedes** the RTX 3090 rows of DECISIONS 80 that say "unpriced (no facts for ampere)": the
pool rule's priced branch now decides on Ampere. Its first case, Qwen3.8 27B at 32K and C = 8
(MTP 3 in 4 contexts measured 51.1 tok/s a request against plain decode's 38.3 in 5), is the
check frozen on #794 before the plan priced it: the priced branch keeps the head
(`test_plan_drafter_kinds`, `test_pool_rule_lab_runs`). Held on the stand run: the priced
branch keeps the head with the mix at x1.443 (the chats on 8 streams either way x1.556; the long
requests on 5 against 6 x1.123), measured x1.334 a request. `test_spec_round_cost`'s pairs held
out of their own card: the RTX 3060's Qwen3.5-9B MTP pair predicted x2.138 against x2.242 measured
(-4.7 %), the RTX 3090's x2.292 against x2.169 (+5.7 %), each picking its card's measured best.

## 96. The vec rule stops at three tokens on GA10x and consumer Blackwell; Ada keeps four (#998, 19.11, measured)

**The question.** `vec_rule` sends T 2..4 calls of the ggml block formats to ggml's vector kernel
on every board (`kVecRuleMaxTokens = 4`). In isolated route_tune grids, vec at T 4 lost on Ada in
3 of 21 cells only. End to end, does T 4 on vec cost decode throughput, and on which boards?

**Measurement.** End-to-end A/B, Qwen3.5-9B Q4_K_M (Q6_K where named), `--spec off`, so T = C;
8 alternating server starts, warm-up cache off (`NINFERNO_WARMUP_CACHE=0`: the cache is keyed
without the lab switches). Lab switch `NINFERNO_LAB_VEC_MAX_T=3` (lab/vec-minn): T 4 leaves vec and
takes the next authority's route. Lab / shipped, C4 (C2 and C3 tie within 0.1 % everywhere):

| board | SMs x ref clock / bus (cycles a byte) | C4 |
|---|---|---|
| RTX 3060 (ga106) | 0.138 | +6.5 % |
| RTX 3090 (ga102) | 0.149 | +3.6 % |
| RTX 5070 Ti (gb203) | 0.191 | +11.1 % |
| RTX 5090 (gb202), Q4_K_M / Q6_K | 0.228 | +5.3 % / +7.3 % |
| RTX 4060 Ti (ad106) | 0.299 | +2.5 % |
| RTX 4070 Ti (ad104) | 0.311 | -2.0 % |
| RTX 4090 (ad102) | 0.320 | -1.4 % |

Under MTP (Qwen3.5-9B-MTP, rounds/s, which a greedy route change cannot move through the text),
the cap never lost more than 1.3 % (4090 C1) and gained up to +5.3 % (5090 C1).

**Decision.** `kVecRuleMaxTokensGa10xGb20x = 3`: `vec_rule_max_tokens(qtype)` returns 3 on sm_86
(`ga10x_cc`; not the A100, sm_87 or sm_88, none measured) and on consumer Blackwell (`gb20x_cc`) for
the K-quants (`format_rules.h` `vec_cap_ga10x_gb20x`: Q4_K on four cards; Q6_K on the RTX 5090, 5070
Ti and 3060, +7.27 / +4.52 / +15.3 %; Q3_K / Q5_K on the RTX 5070 Ti, +15.7 / +6.74 %, and the RTX
3060, +0.63 / +10.76 %; Q2_K carried), 2 on Turing for the K-quants (decision 97), 4 elsewhere;
boards whose vec kernel reaches past eight
columns keep their widest. This is a **measured constant** keyed by generation (`route_rules.h`
records it, `Basis::Measured`, with the four boards). It is not derived from chip facts: the
cycles-a-byte column above does not split the boards by itself (the 4060 Ti gains at 0.299 while the
4070 Ti loses at 0.311, and a cap at T 2 would cost the 3090 2.0 % at C3 where it gains the 3060 1.5
%). A counted bound needs the integer issue rate of a vec token per arch (isa_probe rows), the
analyzer's next round.

**What moves.** The goldens move only T = 4 ggml_vec rows of the K-quants on the GA10x and GB20x
boards, to the register MMA: in most rows the T = 5.. range's tile, in 40 of 13,460 keys (a few
p1 shapes) the T = 1 range's rmma tile. Ada and Volta keep their selections; Turing's
move in decision 97.

**Not moved: every other format.** The formats R8 verifies (the codebook formats, Q4_0) would send T
4 to R8 (IQ2 r8.w4r2, IQ3 and large Q4_0 r8.w4r1). The vector rule's first case was one of them: the
RTX 5090's ISTA IQ3_S MTP3 4-token verify, where vec beat the tuner's R8 and A16 schedules (C1 166
-> 174 tok/s). With the cap on all formats, a 9B UD-IQ3_XXS on the RTX 5070 Ti gained 2.7 % at C4
and UD-IQ2_M under MTP did not move (rounds a second within 0.7 %), but its UD mix holds K-quant
tensors too, so that is no IQ evidence. IQ4_XS, which goes to the register MMA, split the two GB20x
cards: RTX 5070 Ti +4.45 %, RTX 5090 -3.27 % at C4; the RTX 3060 lost 11.3 %. IQ1 and the legacy
formats (Q4_1, Q5_0, Q5_1) are not measured. All of them keep four.

The product estimate's launch counts for 2-4 rows (`choice_constants.h`, `format_facts.h`) stay
Ada's routes (vec at 2-4, labelled transferred): on GA10x and GB20x a K-quant T 4 now launches the
register MMA without the activation quantize, a small error on the transferred side.

**Not taken.** The register MMA at T 2..4 (`NINFERNO_LAB_RMMA_SMALLT`) wins some of the same cells
(RTX 5090 Q6_K +1.7 / +3.6 / +5.5 %) and loses others (RTX 5090 Q4_K_M T 2 -5.9 %, RTX 3090 T 2
-5.8 %, RTX 4090 -1.0 .. -2.1 %): its edge depends on the board and the format. It needs the
counted bound above, not another per-generation constant.

## 97. Turing's verify widths: the K-quants keep the register MMA, vec stops at two tokens, four codebook formats take two R8 rows a warp (#1038, 19.11, measured on one card)

**The question.** On Turing (RTX 2080 Ti, sm_75 build) the BF16 MMA is emulated, so R8 takes the
verify widths (T 2..4) of every compiled format, and vec takes T 2..4 of the ggml block formats
first. Are those the fastest routes at T 3..4 there?

**Measurement.** route_tune on the RTX 2080 Ti with the vec rule off (`selcheck.sh`), then
end-to-end A/Bs (Qwen3.5-9B, `--spec off`, 8 alternating starts):

- R8 against the register MMA (rmma n1) at T = 3 / 4: Q4_K 4096x4096 30.7 / 33.3 against 23.2 /
  23.5 us, Q6_K 12288x4096 126.1 / 150.5 against 87.0 / 88.1, Q3_K 4096x4096 41.9 / 43.8 against
  23.9 / 24.8. R8's time grows with T; the register MMA's does not.
- vec at T = 2 and the register MMA at T = 3..4 against vec at T = 2..4, end to end, the branch
  against master: Q4_K_M C2 +0.08 %, C3 +2.57 %, C4 +3.44 %; Q6_K +0.05 %, +28.5 %, +33.4 % (the lab
  switches gave Q6_K C2 -2.35 %, a cell both arms run the same: noise). IQ4_XS capped at T = 2:
  -0.05 / +0.93 / -0.74 % (not moved).
- R8 one row a warp against two at T = 3 / 4: IQ3_S 12288x4096 83.1 / 93.9 against 67.5 / 72.9 us,
  IQ3_XXS 4096x4096 30.8 / 34.5 against 25.5 / 27.4, IQ4_XS 24.6 / 27.0 against 24.5 / 25.3, Q4_0
  12288x4096 60.2 / 68.6 against 57.9 / 59.9; at T = 2 within 1 %.

**Decision.** Three format rules (`format_rules.h`), all keyed on one declared requirement,
`format_requires::kR8VerifyTuring` (compute capability 7.5 and tensor mma.sync in the build: an
sm_75 tree on a Turing board; Volta, and an sm_70 tree on a Turing board, were not timed and keep
their routes):

- `r8_verify_emulated_off`: `r8_verify_takes` refuses R8 at the verify widths for Q3_K, Q4_K,
  Q6_K (Q5_K carried); the register MMA takes them.
- `vec_cap_turing`: `kVecRuleMaxTokensTuring = 2` for Q4_K and Q6_K (end to end), Q3_K and Q5_K
  carried.
- `r8_verify_two_rows_turing`: `rules_r8` takes r8.w4r2 at T = 3..4 for IQ3_S, IQ3_XXS, IQ4_XS, Q4_0.
  The shipped picks do not move: vec takes these formats' T 2..4 calls. The rule decides where vec
  declines a call and in the dense tuner's R8 candidate.

These are **measured rules on one card** (`Evidence::SingleCard`, tu102:68sm), not counted from
chip facts: a known gap of the deterministic-decisions page until a second Turing card (TU104 / TU106
or a T4) times them. The R8 rules compare the same compiled code on every sm_75 board with large
margins (R8 1.3-1.8x behind rmma at T 3-4). The vec cap is the weak part: the vec-against-rmma edge
split two GA10x cards (cap at T = 2: RTX 3090 C3 -2.0 %, RTX 3060 +1.5 %), so its Q4_K row, and the
carried Q3_K / Q5_K, may differ on a TU104 / TU106. Q6_K's +28.5 / +33.4 % is not near an edge.

**What moves.** The selector goldens move only the 2080 Ti board's Q3_K..Q6_K rows at T = 3..4,
from ggml_vec to the register MMA, in every build set: the sm70 set moves too, because its
substituted boards carry their architecture's features, while a real sm_70 tree on a Turing card
lacks tensor mma.sync and does not meet `kR8VerifyTuring`. The atlas sets move the Turing
tensor-core boards (RTX 2060 / 2070 / 2080, TITAN RTX, T4). The V100 boards, the GTX 16 boards
(slow tensor cores, `mma_slow`) and every other card keep their selections.

## 98. GA10x's Q3_K banks take R8 to eight tokens; a measured cell can widen its generation (#860, 20.11, measured)

(Superseded by DECISIONS 136: no token limit by generation or cell is left.)

**Decision.** A `Regime::Cell` of `moe_regime_rules.h` may be Applied: two cards of its generation measured it, and it widens that generation's R8 limit for the banks it names (at most to a bank rule's own limit; a narrowing bank rule still wins). `ga10x_q3k_r8_wide` is the first: Q3_K banks on GA10x take R8 to eight tokens instead of the generation's four. `ga10x_q5k_r8_wide` is recorded beside it.

**Evidence.** `moe_bench` at Qwen3.6-35B's shape (H 2048, F 512, E 256, k 8), the best plan with R8 gate/up and register-MMA down against the register MMA on both stages, T 5..8:
- Q3_K: RTX 3090 -9.0..-11.5 %, RTX 3060 -3.2..-8.6 %;
- Q5_K: RTX 3090 -8.6..-13.7 %, RTX 3060 -1.1..-4.5 %.

End to end on the RTX 3090, Qwen3.6-35B-A3B re-quantized to Q3_K_M (gate/up Q3_K), eight tokens against four: C8 +4.02 %, C6 +4.07 %. The heuristic asks the bank's limit for the gate/up stage only: `heuristic_r8` admits R8 by the gate/up bank, and `down_r8_rule` puts the down on R8 only without tensor MMA. The down is where R8 loses (+34..+50 % at T 5..8 on both cards). A Q3_K down bank's wider limit reaches only measured plans (table bands and tuned plans, `r8_stages_admitted`). The cell is measured against the tensor mma.sync register MMA, so a build without it (sm_70) keeps the generation's four. Where a bank rule caps the cell below eight, the bank rule is the answer's authority.

**Not taken.**
- Frag Q4_K: the cards disagree. The 3090 wins 4-10 % at the kernel level and +3.8..+4.7 % end to end; the 3060 loses 6-9 %, with the same DRAM bytes per SM cycle.
- Q5_K: the same sign on both cards, but no release quantization has Q5_K gate/up banks to check it end to end on.
- IQ3_XXS: `r8_frag_dram_bound` holds (3090 ties, 3060 loses).
- Turing: one card.

## 99. The vec rule stops at two tokens on GA10x for Q5_K and Q6_K (#1152, 21.11, measured on two cards)

**The question.** Decision 96 capped ggml's vector kernel at three tokens on GA10x for the K-quants. A route_tune check on the RTX 3090 (#1152) found the register MMA ahead at T 3 for Q5_K and Q6_K in 29-47 % of cells. End to end, does a cap of two pay on those formats?

**Measurement.** End-to-end A/B, Qwen3.5-9B, `--spec off` (T = C), 8 alternating server starts. First with a lab switch (vec at T = 1 only against master's T = 2..3), then with this branch against master (`abref`). Lab / shipped (C3 also branch / master where named):

| card | model | C2 | C3 | C4 |
|---|---|---|---|---|
| RTX 3060 | Q6_K | +4.0 % | +10.7 % | 0 |
| RTX 3060 | Q5_K_M | +1.4 % | +10.3 % | 0 |
| RTX 3090 | Q6_K | -2.3 % | +5.0 % | 0 |
| RTX 3090 | Q5_K_M | -4.3 % | +5.2 % | 0 |

The lab switch also moved T 2. The branch moves only T 3: branch / master at C3 RTX 3060 Q6_K +10.7 %, Q5_K_M +10.3 %, RTX 3090 Q6_K +5.0 %, with C2 and C4 within 0.1 %.

The rule applies per tensor, while the models above mix formats. The quantizations that carry Q5_K / Q6_K tensors beside others were therefore measured with the branch too (#1158 review):

| card | model | C2 | C3 | C4 |
|---|---|---|---|---|
| RTX 3060 | Q3_K_M | -0.1 % | +0.1 % | -0.1 % |
| RTX 3090 | Q4_K_M | 0.0 % | +1.8 % | 0.0 % |

**Decision.** `kVecRuleMaxTokensGa10xTwo = 2`: on sm_86 (`ga10x_cc`) `vec_rule_max_tokens` returns 2 for the formats of `format_rules.h` `vec_cap_ga10x_two` (Q5_K, Q6_K: two cards each, TwoCards), ahead of decision 96's three. T 3 of those formats goes to the route table or the next authority, as Q4_K's T 4 already does. A **measured constant** keyed by generation and format (`route_rules.h`, `Basis::Measured`).

**Not taken.**
- Q4_K: the cap on every tensor gave only +1.5 % on the RTX 3060 at C3, and the older #998 run (T = 2 on the 3090) lost 2.0 % at C3.
- Q3_K: far behind without vec (RTX 3060 -11.6 % at C2, -5.7 % at C3).
- T 2: the cards split (Q6_K C2: RTX 3060 +4.0 %, RTX 3090 -2.3 %), so vec keeps it.
- Ada (RTX 4090 Q5_K_M: vec ahead at T 2..4), Turing (its own cap, decision 97) and Volta (vec 7-18 % ahead at T 3..4, #1153) keep theirs.
- No MTP run. With `--spec off`, C3's T = 3 linear calls have the shapes of an MTP2 verify.

## 100. Turing keeps mmq below nine tokens for IQ4_XS and IQ4_NL only (#1040, 22.11, measured on one card)

**The question.** `mmq_verify_rule`'s Turing branch (no native BF16 MMA) sent every `mmq_verify_format` codebook format to ggml's matrix kernel at T 5..8 (`mmq_call` from five tokens, vec below). Only IQ4_XS stood behind that (#159). Does it hold for the grid codebooks (IQ1, IQ2, IQ3)?

**Measurement.** RTX 2080 Ti, route_tune on `routes/tu102.json` at decode T 1-8, every route timed (master caf0d85b7). At T 5-8, 49 of the 51 mmq-verify cells were more than 10 % behind the fastest route:

| format | cells | ggml_mmq / fastest, median | fastest |
|---|---|---|---|
| IQ1_S | 32 | 1.31x | R8 (r8.w4r2) or the register MMA |
| IQ2_S / IQ2_XS / IQ2_XXS | 14 | 1.45-1.58x | the register MMA |
| IQ3_S / IQ3_XXS | 3 | 1.5x | R8 or the register MMA |
| IQ4_XS | 2 | | mmq (1), R8 (1) |

End to end (lab/1040-mmq-verify-turing, `--spec off`, C = T, 8 alternating starts, the lab switch leaving every codebook format off mmq below nine tokens), lab / master:

| model | C5 | C6 | C8 |
|---|---|---|---|
| Qwen3.8-27B UD-IQ2_XXS | +5.4 % | +2.5 % | +1.7 % |
| Qwen3.5-9B IQ4_XS | -22.1 % | -22.4 % | -22.1 % |

The IQ4_XS row is mmq ahead by 28.4 / 28.9 / 28.3 %.

**Decision.** Below `kMmqVerifyMinTokens`, Turing keeps mmq for `format_rules.h` `mmq_verify_turing_low`: IQ4_XS, measured on one card, and IQ4_NL, carried from it (one 16-entry table value a 4-bit code, as IQ4_XS decodes). The grid codebooks go to the next authority, R8 or the register MMA as the tables and the dense tuner answer. From nine tokens the branch is unchanged.

**Not taken.** A counted edge: the decode instructions per value of the grid codebooks against IQ4_XS's table lookup (kernel_facts sm_75) would derive the split without a format list. It is the follow-up; this decision is the measured set it must reproduce.

## 101. GA10x takes R8 to eight tokens for Q5_K and published IQ2_XXS gate/up banks (#1166, 23.11, measured on two cards)

(Superseded by DECISIONS 136: no token limit by generation or cell is left.)

**The question.** On GA10x the MoE stage-1 R8 band stops at four tokens (the generation's rule), so a decode call of five to eight streams switches its gate/up stage to the register MMA. A lab switch (`lab/1166-r8-wide`, `NINFERNO_LAB_R8_TOKENS`) raised every R8 limit to eight. Which banks gain end to end?

**Measurement.** One build, the switch off against on, `--spec off`, C = 5 / 6 / 8, 8 alternating starts (MoE noise at most 0.31 %). The gate/up banks were read from each GGUF:

| board | model (gate/up banks) | C 5 | C 6 | C 8 |
|---|---|---|---|---|
| RTX 3090 | Gemma 4 26B-A4B UD-Q5_K_XL (Q5_K) | +3.1 % | +2.8 % | +2.6 % |
| RTX 3090 | Qwen3.6-35B-A3B UD-IQ2_XXS (IQ2_XXS) | +3.9 % | +3.9 % | +2.8 % |
| RTX 3060 | Qwen3.6-35B-A3B UD-IQ2_XXS (IQ2_XXS) | +4.2 % | +2.8 % | +1.2 % |
| RTX 3090 | Gemma 4 26B-A4B UD-IQ2_M (IQ2_XXS) | +3.2 % | +2.3 % | +2.7 % |
| RTX 3090 | Qwen3.6-35B-A3B UD-Q4_K_XL (frag Q4_K) | +4.7 % | +5.1 % | +3.7 % |
| RTX 3090 | Qwen3.6-35B-A3B UD-Q3_K_S (frag IQ3_XXS) | -0.9 % | -0.4 % | +1.2 % |
| RTX 3090 | Qwen3.6-35B-A3B UD-IQ3_XXS (frag IQ2_S) | -0.2 % | +0.2 % | +1.7 % |
| RTX 3090 | Gemma 4 26B-A4B UD-IQ3_S | -4.6 % | -5.3 % | -2.8 % |
| RTX 3090 | Qwen3.6-35B-A3B MXFP4_MOE | -2.0 % | -3.2 % | -4.9 % |

At the kernel (`moe_bench --plans sweep --a8 1`, E 256, H 2048, F 512, the lab limit eight), the best R8 plan against the best register-MMA plan at T 5..8 is 0.92-0.94 for IQ2_XXS on the 3090 and 0.95-0.97 on the 3060. Q5_K was already recorded on both cards (`ga10x_q5k_r8_wide`, R8 -8.6..-13.7 % / -1.1..-4.5 %).

**Decision.** Two Applied cells, both on a tensor mma.sync build:
- `ga10x_q5k_r8_wide`, Recorded until now: Q5_K at the kernel on both cards, and now end to end on the RTX 3090.
- `ga10x_iq2xxs_r8_wide` (new): a published-layout IQ2_XXS bank, at the kernel and end to end on both cards.

`moe_expert_law.py` admits the same, and `routes/moe_pick`'s Q5_K layers move to R8 at T 1..8 (`pick --rebands`).

Three limits of the evidence:
- The pick change is an admission change, not a new law. `pick --rebands` moved the Q5_K layers of ga102 (E40, E256, q5k/q6k) and ga106 (q5k/q6k) to R8 `w2r1` gate/up with the register-MMA down at T 5..8, priced by the law, with no new sealed grid of those layers.
- The RTX 3060's Q5_K is measured at the kernel only. No Q5_K MoE model fits its 12 GB. Outside a pick key the decode heuristic runs `w4r1`, not the sweep's best R8 plan, and the generation record has the 3060's forced `w4r1` at -1..+6 % against the register MMA at T 5..8 (Qwen3.6-35B's shape). The sweep at the published layout on both cards (PR 1167 review, Qwen3.6-35B's shape; Gemma 4 26B-A4B's width 704 is not a whole number of superblocks for moe_bench) put the heuristic's `w4r1` behind the register MMA from T = 6 on the RTX 3060 (+1.6 / +5.2 / +7.2 % at T = 6 / 7 / 8) and `w4r2` ahead of it on both cards (RTX 3060 -4.2 / -4.5 / -1.9 / -0.7 %, RTX 3090 -9.1 / -8.3 / -10.1 / -7.7 % at T = 5..8). On the RTX 3090 `w4r1` itself is ahead of `w4r2` at T = 5 / 6 (136.2 / 156.7 against 142.3 / 158.7 us) and level at 7 / 8. So the class A8 route's per-format gate/up rows (`A8Route::kRowFormats`, the 2-bit codebooks until now) take Q5_K, the RTX 3060's row gives it `w4r2` at T = 5..8, and the RTX 3090's entry keeps `w4r1` (measured, all rows w4r1). Their down stays as the fallback's. The rows reach the GA10x cards within the carry distance of either card (table-dispositions.md); the RTX 3070 and 3070 Ti, 3060 Ti, 3050, A4000, A4500, A2 and A1000 keep the fallback's `w4r1` on the widened band, unmeasured.
- Under an A16-only activation policy (no R8), a moved pick band no longer applies. On the RTX 3090 the granite Q5_K plan golden loses its T 5..8 pick (`rmma.m1.n1.w1x8|rmma.m1.n1.w2x2`) and takes the decode heuristic's `w1x8|w1x4` at T 1..32. The A8 policy, which decode uses by default, keeps the pick.

**Not taken.**
- Frag Q4_K: the cards still disagree, as before. The 3090 gains +3.7..+5.1 % end to end (repeated +3.9..+4.9 %); the 3060's kernel sweep has the register MMA 6-8 % ahead, and no frag Q4_K model fits its 12 GB for an end-to-end check.
- The 3-bit codebooks (frag IQ3_XXS, IQ3_S) and MXFP4 lose or tie.
- Volta: one R8 call of five to eight tokens beats the split into calls of four end to end on the GV100 (+2.8..+8.1 %, repeated). The lab has one Volta card, so `volta_q4k_r8_t8` is recorded, not applied.
- Turing: MXFP4 R8 is 1.5x the register MMA at the kernel, but no MXFP4 model fits the RTX 2080 Ti. Its IQ2_XXS loses end to end (-2.3..-4.5 %).

## 102. The vector kernel's generation caps are one table of format_rules.h rows (#1160, 23.11, structural)

**The question.** Decisions 96, 97 and 99 each capped the vector kernel for some formats on one generation: three `Rule`s, three constants in `generic_select.cpp` (`kVecRuleMaxTokensGa10xGb20x = 3`, `kVecRuleMaxTokensTuring = 2`, `kVecRuleMaxTokensGa10xTwo = 2`), three `route_rules.h` descriptors and three branches in `vec_rule_max_tokens`, with their precedence written as the order of the branches. #1160 found a fourth case (Q4_0). Each new cap would add a constant, a descriptor and a branch.

**Decision.** One table. A `vec_cap_*` rule is a generation scope, listed once in `format_rules.h` `kVecCapScopes` with its `ArchRequires` (GA10x and consumer Blackwell: sm_86 / sm_120; Turing: `format_requires::kR8VerifyTuring`; GA10x alone: sm_86). A row's `value` is its cap: the widest T the vector kernel keeps for the row's formats. `vec_rule_max_tokens` takes the least cap of the rows that name the call's format under the scopes the card meets, else `kVecRuleMaxTokens` (4). The least cap is the old precedence (GA10x's two ahead of three), so no selection moves: the selector goldens and the decision atlas are unchanged. `vec_cap_ga10x_two` is renamed `vec_cap_ga10x` (the cap is the row's, not the rule's). The three constants and their descriptors go; the rows' records hold their A/Bs. `ninferno_format_rules_test` holds the shape: a vec cap row's value is a width below four, each scope names a rule of its own that `kAllRules` lists, and `vec_cap` reads every row back.

**Not taken.** A cap field on every `FormatRule` row (most rules have no generation), and a counted bound from the cards' integer issue per DRAM byte (#998: the edge in T still differs by card within a generation, so the rows stay measured).

## 103. The vector kernel stops at two tokens for Q4_0 on GA10x, Turing and Ada (#1160, 23.11, measured)

**The question.** The decode grids of #1160 (master, T 1-8, every route timed) put Q4_0's vector kernel 1.1-1.5x behind the register MMA n1.w1x4 at T 3..4 on most Q4_0 shapes of the RTX 3060, 3090 and 4090. No Q4_0 model had been run end to end on the stands, so the rule had never been checked for Q4_0. Does a cap at two pay end to end? (With the cap, T 3..4 goes to the register MMA on GA10x and Ada, and to R8 `r8.w4r2` on Turing, `r8_verify_two_rows_turing`.)

**Measurement.** google's Gemma 4 QAT Q4_0 (12B, or 31B where it fits), `--spec off`, default activations, 4 alternating server starts, vec at T = 2 only (lab/vec-max8, `NINFERNO_LAB_VEC_MAX=2`) against master's T = 2..4:

| card | model | C2 | C3 | C4 |
|---|---|---|---|---|
| RTX 3060 | 12B | 0.0 % | +1.4 % | +8.6 % |
| RTX 3090 | 31B (four streams) | 0.0 % | +5.3 % | +12.3 % |
| RTX 2080 Ti | 12B | 0.0 % | +1.4 % | +3.7 % |
| RTX 4070 Ti | 12B | 0.0 % | +1.4 % | +1.5 % |
| RTX 4060 Ti | 12B | 0.0 % | +0.7 % | +0.9 % |
| RTX 4090 | 31B (four streams) | 0.0 % | +0.9 % | +0.5 % |
| RTX 5070 Ti | 12B | 0.0 % | +1.4 % | +1.1 % |
| RTX 5090 | 31B | 0.0 % | -2.1 % | -4.0 % |

A cap at three keeps the C4 part (RTX 3060 +8.5 %, 4070 Ti +1.4 %, 5070 Ti +1.1 %) and gives up C3's. The real branch against master: RTX 3060 C4 +8.8 %, C3 +1.4 %; RTX 2080 Ti C4 +3.5 %, C3 +1.3 %.

**Decision.** Rows of decision 102's table, cap 2 for Q4_0: `vec_cap_ga10x` (two cards), `vec_cap_turing` (one card) and a new scope `vec_cap_ada` (sm_89, three cards, small gains). The new scope is one rule and one line in `kVecCapScopes`.

**Not taken.** Consumer Blackwell: the two cards split (RTX 5070 Ti +1.1 %, RTX 5090 -4.0 %), so vec keeps T 3..4 there. Volta: not measured for Q4_0, and vec leads at T 3..4 there for the K-quants (#1153). The Turing row rests on one card (the lab's only Turing board), as the other `vec_cap_turing` rows do: a second Turing card re-checks it.

## 104. Past T = 64 a route table answers by one class, 65 up; through 64 at the measured widths (01.12, measured)

**Question.** The product targets one card with one to eight sequences. The analyzer decides T 1-8. Wider calls are
speculative verify rounds (C x (drafts + 1): MTP3 C8 = 32, DFlash7 C8 = 64) and prefill chunks. The route tables held a
band for every width the tuner had timed up to 512 and finer slices left from older grids: 3.8k speed bands past T = 64
over 13 tables, outside any width the target runs.

**Tried first: four tile-width classes (9-16, 17-32, 33-64, 65 up), each read at its top.** The edges are the kernels'
column tiles (MMQ's J of 16 / 32 / 64 / 128; rmma's n1 / n2 / n4 of 8 / 16 / 32), so a class looked like one route. End
to end (ABBA, Qwen3.5-9B MTP3, the widths between the tops) it held on GA106, AD103, GB202 and GV100 (-0.7 to +1.0 %) and
**lost 2.9 % on the RTX 4070 Ti at C3 (T 12)**: the 4070 Ti table measures rmma n2 / n1 at T 9-15 and ggml_mmq or n4 only
at T 16 (q4k 12288x4096 and 9216x4096, the q6k lm_head 248320x4096 n2 -> n4). The measured winners turn inside a tile
class; refuted.

**Decision.** Through T = 64 a speed band answers at the call's own width, as measured. Past T = 64 one class: a call
takes the route its table holds at T = 128, else the band that reaches widest into 65-128 (`route_table.h
width_class_top`, `route_table.cpp speed_band`); a claiming entry keeps its exact widths. The tuner times T 1-8, 12, 16,
24, 32, 48, 64 and 128 (no 96, 192, 256, 512) and writes one band for the class. The tables were rewritten by
`tools/bench/route_table_classes.py` (a ctest keeps the form): every width through 64 answers as on master, the widths
past it by the class, 3.8k -> 0.96k speed bands past T = 64.

**Not changed.** The prefill profile's bands and routes; R8 and MoE plan bands; the dense tuner's entries; the rules and
the cost model at T >= 17 (its constants listed as Fitted in `route_cost_constants.h`). routes/pick (pick.py's fitted
law): decision 105.

## 105. The analyzer's T 9-32 bands are read nowhere; routes/pick removed (#1229, 01.12, measured)

**Question.** The engine read `routes/pick/<class>.json`, the T 9-32 bands of `tools/route_pick/pick.py` (fitted
constants: `FAMILY_W`, `P`), over its route tables' gaps, ahead of a table past `kCarryDistance`, and for the int8 calls
of T 17-32 ahead of the cost model. The product targets T 1-8, which the engine analyzer prices from facts (#1227).
GB202 missed the release bar by its bands: auto against legacy -1.0 % at q4km MTP3 C8, of which the lm_head (Q6_K
248320x4096) band at T 9-32 took m2.n4.w4x1 (698-805 us) where the table's m1.n4.w4x1 runs 610-674 us (#1282).

**Measured.** The bands never read (exp/nobands-m), ABBA against master e61797793, Qwen3.5-9B Q4_K_M MTP 3, aggregate
tok/s:

| Board | C8 | C4 |
|---|---|---|
| RTX 5090 (GB202) | 2250.1 -> 2270.9 (+0.9 %) | 1684.2 -> 1704.9 (+1.2 %) |
| RTX 4090 (AD102) | 1517.1 -> 1521.5 (+0.3 %) | |
| RTX 3090 (GA102) | 1097.4 -> 1092.4 (-0.5 %, master's two runs 1.4 % apart) | |
| RTX 3060 (GA106) | 474.4 -> 476.3 (+0.4 %) | |

On the GB202 the auto selection without the bands is +0.4 % over legacy (2270.9 against 2261.9).

**Decision.** Past T = 8 the route tables, the dense tuner and the ranker answer, as under `--route-policy legacy`; an
int8 call goes past the table to the cost model and its own tuned W4A8 band. `routes/pick/` and `tools/route_pick/`
are deleted, and with them the loader, the tuner's path over a band and their tests. The selector goldens move at
T 9-32 only (none at T <= 8).

## 106. One load table for every speculation profile: the joint verify priced on the card (#1315, 03.12, measured)

**Question.** The load table (how deep `--spec auto` drafts at C concurrent requests) came from six sources: a
measured table at home, a published table of another GPU capped at ceil(SMs / 10) rows (`stand_in_load`), another
profile's table (`select_load_fallback`), a facts table for a pair transferred with facts, and literal tables: 2:0
for a transferred pair, a generation median whose cards disagree and a fine-tune group, 8:2 and 2:3 for a built-in
drafter. Gemma 4 31B UD-Q4_K_XL on the RTX 5090 ran 2:0 (one request speculates, C >= 2 plain): auto 252 tok/s at
C4 and 369 at C8 against 490 and 623 with the drafter forced.

**Measured.** The joint verify's scale R1/R4 (gain at four requests over the gain at one), short chat, forced
`mtp:4` against plain: RTX 5090 Gemma 31B 0.791; Qwen3.5-9B MTP Q4_K_M: RTX 4090 0.803, RTX 5070 Ti 0.713, RTX 4060
Ti 0.857, RTX 4070 Ti 0.855, RTX 3060 0.691. The round cost priced the 5090's at 0.579 and the 5070 Ti's at 0.604:
a 20-row verify was priced as a 32-row tile column (power of two), where it computes three 8-token tiles (0.676 and
0.699 with whole tiles).

**Decision.** Every profile's table is `spec::price_load`: the joint verify priced on this card's rates from round
facts, and `facts_load` over it. At a start the facts are the artifact's own (`spec::artifact_round_facts`: its target,
its built-in drafter components and the drafter artifacts beside it, from the converted tensors' formats and bytes);
in a plan before the artifact exists, the nearest registry pair's (`ResolvedSpeculation::planned_facts`). A named local
tune that measured its own table keeps it. A table this GPU class measured for the profile (published for this
class, never another class's, whichever source resolved the profile: `ResolvedSpeculation::class_load`) bounds it
where the price cannot bound every choice: the facts do not price the joint verify at two streams of each choice the
Engine runs, at some depth up to its own (the served choices where the profile has them, as `facts_load` bounds them:
`spec::prices_two_streams`; a DFlash block at C >= 2, 54: its one-stream excess is not in the facts, its 32+ rows are
the T 17-32 band the analyzer does not price yet). One unpriced choice is enough: `facts_load`'s one bound serves every
choice, so an unpriced DFlash2 thinking choice beside a priced MTP default made it 2:0 and the server decoded plainly
(#1321: 5070 Ti Qwen3.8 27B UD-IQ3_XXS at C4, 203 tok/s against 270 forced mtp:3). Also where
the card has no rates, the artifact no facts, or no one-request gain is known (`price_or_measured`,
`measured_or_unpriced`). Where both exist the price decides, the tables being its exam: the A/B found a class table
3 % ahead (5070 Ti Gemma 4 26B, #1321) and one 17 % behind (3060 Gemma 4 12B: its 2:3,5:1, measured on an older
engine, 249 tok/s at C8 against the priced 2:3,5:2,9:0's 301). The exam
(`spec-load-exam`, 77 published tables, 32 with a lab board and a pair's facts): every DFlash table priced 2:0
against 2-7 measured deep (20), the Gemma 4 MTP ones priced deeper than measured (12: 2:5 or 2:4 against 2:3).
Without facts or the card's rates one rule (`spec::set_unpriced_load`): one request speculates, two or more decode
plainly. `stand_in_load` (another class's table capped at ceil(SMs / 10)), `select_load_fallback` (another profile's
table), the literal tables and the basis "literal" are deleted; a published table is read for its own class only, and
`ninferno-serve spec-load-exam` prints every one beside its price. The
verify's compute is priced over whole 8-token tiles (`spec::verify_tile_rows`). Where the same weights have no
same-bit-class sibling, a lower-bit sibling's profile serves in place of the fine-tune group's (its gain a floor:
lower bits draft cheaper). A default whose one-request gain nobody measured (a built-in drafter's untuned default,
formerly 8:2 or 2:3) has no gain to scale: the class's table, else 2:0. The drafter kinds a profile does not draft
with (`other_kinds`) are priced by the same rule. A plan prices a target with the registry facts of that model
only (another size's facts would price another round); none there, the class's table or 2:0, and the start prices
it from the artifact. A built-in MTP of an MoE reads the target's expert split (its own config records none).

**A/B** (new auto / old auto, tok/s at C1 / C2 / C4 / C8, short chat; few/gate/exam1315.sh):

| Card | Model | New | Old | Plain |
|---|---|---|---|---|
| RTX 5090 | Gemma 4 31B UD-Q4_K_XL | 218 / 342 / 500 / 675 | - / - / 252 / 369 | |
| RTX 5070 Ti | Gemma 4 12B UD-Q6_K_XL | 189 / 311 / 469 / 573 | 189 / 130 / 237 / 357 | 72 / 130 / 236 / 359 |
| RTX 5070 Ti | Qwen3.5-9B-MTP Q4_K_M | 337 / 561 / 910 / 1268 | 154 / 287 / 548 / 824 (plain) | 154 / 287 / 548 / 824 |
| RTX 4070 Ti | Qwen3.5-4B-MTP | 332 / 585 / 982 / 1344 | 156 / 286 / 541 / 830 (plain) | 156 / 285 / 533 / 832 |
| RTX 5070 Ti | Gemma 4 26B UD-IQ3_XXS, priced 2:4,9:0 | 353 / 531 / 700 / 924 | 353 / 551 / 722 / 949 (measured 2:3,3:2,5:3) | 247 / 388 / 565 / 660 |

The last row is #1321 (the price drafts deeper than the class measured); the 3060's Gemma 4 12B the other way
(class table 2:3,5:1 249 tok/s at C8, the price 301). Pairs that decode plainly in both (memory,
no drafter, no rates: Turing) or ran the same table matched within noise.

## 107. DFlash's block is priced at two streams and more (#1337, 04.12, measured)

`spec::load_gain` refused a joint round whose drafter pass was wider than both `kPricedVerifyRows`
and its own one-stream pass: a DFlash block of 16 rows a stream from C = 2 (DECISIONS 81). Two
outcomes followed, and both cost real speed:
- Where no class table stood, the load table was `2:0`. The server ran the drafter for one request
  only, and above that decoded plainly.
- Where a class table stood, it decided in place of the analyzer.

**Rule.** The drafter is priced at C streams at the width the engine drafts there
(`program::dflash_draft_width`): its whole block for one stream, and from two streams the anchor and
the k drafts the round verifies, k + 1 columns a stream (at most the block). Its bytes count once,
its operations by those rows (`round_price`). The first form of this rule priced the 16-row block at
every count. That overpriced the drafter at C >= 2 by 16 / (k + 1) and drew the bounds below
(RTX 5090 2:7,8:0; RTX 5070 Ti 2:7,7:0; RTX 3060 2:7,4:3,7:0), plain or shallow at 7-8 streams
where dflash:3 measured +20-39 %. `load_gain` now refuses only what any joint verify is refused: past
`kVerifyColumnRows`, or past `kPricedVerifyRows` without mma.sync tiles. Without the tiles the
drafter's wider pass stays refused too (an unmeasured route; no such card carries a price today). No constant is added.
`kPricedStreams` still ends the table by 9 streams.

**Why the excess of DECISIONS 54 does not stop it.** The block's one-stream cost carries an excess
over kappa F that does not depend on k. Pricing C x 16 rows by operations scales that term, which
the round cost does not model. That was a reason to doubt the price, not a measurement against
it. The exam measured it.

**Exam (predicted, then measured).** The price's R_1 / R_C at depth 7 was printed by the start log,
built with the refusal skipped (exp/dflash-joint-price). The measured ratio is forced dflash:7 over
`--spec none`, short chats, Qwen3.5-9B Q4_K_M 32K x 8, normalised to C = 1:

| card | C2 price / measured | C4 price / measured | C8 price / measured |
|---|---|---|---|
| RTX 4090 (AD102) | 0.86 / 0.90 | 0.69 / 0.73 | 0.51 / 0.73 |
| RTX 3090 (GA102) | 0.83 / 0.80 | 0.64 / 0.70 | 0.47 / 0.59 |

The price is within 6 % at C = 2..4. At C = 8 it errs low, and on GA102 at C = 2 slightly high
(0.83 against 0.80).

End to end, auto with the price (bounds 2:7,4:5,6:3,9:0 on both) against master's `2:0`:

| card | C1 | C2 | C4 | C8 |
|---|---:|---:|---:|---:|
| RTX 4090 | x2.00 | x1.82 | x1.47 | x1.35 |
| RTX 3090 | x0.99 | x1.46 | x1.27 | x1.15 |

The RTX 4090's C1 gain over master is master serving plain there (#1344). Against the best forced
depth per load, the price is behind in two places, both depth-ranking errors inside a large gain
over plain:
- RTX 3090, C2: 382.3 against dflash:3's 436.7 (the price ranks depth 7 above 3 there);
- RTX 4090, C8: 1029.0 against dflash:7's 1120.4 (the low C8 price).

**Where it is not shown yet.**
- **12 GB cards.** On the RTX 3060 the price bounds 2:7,4:3,7:0 and ran C8 at 232-246, against plain
  279 and the forced dflash:7's 308.7 (#1341's measurement). The low price drops the drafter at 7
  streams on a card where it still gains. The pool rule decides there under `--spec auto`, and its
  inputs now include this price. An auto run of this rule on the RTX 3060 decides whether it stands
  there.
- **A profile with an MTP default beside a DFlash2 thinking choice** (#1321's RTX 5070 Ti Qwen3.8
  27B). `facts_load` gives every choice one bound, and a choice priced at or below plain vetoes the
  count. A low DFlash2 price can therefore cut the MTP's depth.
- **An MoE target** (Qwen3.6-35B-A3B): its measured class table 2:5,5:3 gives way to the price.

**The class tables' fallback no longer runs where the price runs.** `price_or_measured` fell back
to a class's measured table only where a choice was unpriced at two streams, and a DFlash block was
the only such choice on the cards that carry a price (ada, ga10x, gb20x: all with mma.sync tiles).
The analyzer is the one decision source (DECISIONS 106), and the tables are its exam.

**The first form's high-load error, measured** (forced depths, short chats, Qwen3.5-9B Q4_K_M 32K x
8, master 605e1f5c5). Best K, with its gain over plain at that load:

| card | C1 | C2 | C4 | C8 |
|---|---|---|---|---|
| RTX 3090 | K6 x1.89 | K3 x1.68 | K3 x1.34 | K3 x1.19 |
| RTX 5070 Ti | K7 x1.96 | K7 x1.81 | K3 x1.53 | K3 x1.39 |

The first form's auto (#1345 + this rule) on the RTX 5090: 496 / 805 / 1160 / 1149 against master
266 / 492 / 877 / 1249. C8 was -8 %: bounds 2:7,8:0, so the rows past the bound turned plain beside
rows still drafting 7. On the RTX 3060 (bounds 2:7,4:3,7:0): 117.7 / 171.6 / 263 / 247 against
master's 2:0, 117.8 / 110.2 / 195.7 / 280, so C8 was -12 %. The k + 1 width is the derivation's
correction. Its bounds and end-to-end numbers follow below once measured.

## 109. Without a per-request choice the load table judges the one configuration the Engine runs (#1350, 04.12, measured)

**Question.** `facts_load` bounds every choice the Engine runs and lets each run min(bound, its own
depth) at its own sections' gain: the thinking choice on the thinking section, the non-thinking
choice on math, code and prose. That holds where the Engine picks per request (`--spec-select
thinking`, `per_request`). Without that, it runs one configuration, the primary (`spec::pick` at the
server's thinking flag), for every request and every section of it. On the RTX 5090 (Qwen3.6-35B-A3B
UD-Q4_K_M, 32K, DFlash) the primary is dflash:7+head, picked for the thinking section (x2.38 against
x1.96 at depth 3). Over every section its depths gain alike (x1.650 / 1.638 / 1.639 at 3 / 5 / 7), and
so does the forced-depth grid at one request (663 / 663 / 655 tok/s). The table judged depth 7 on the
thinking section, ran it from two streams (2:7,6:3,9:0), and lost 7-11 % to depth 3 at C2-C4
(970.6 / 1355.1 tok/s at depth 3, 902.5 / 1209.7 at depth 7).

The price is not the error there. R_1 / R_2 from the grid at depths 3 / 7 is 0.85 / 0.80, and the
round cost prices 0.95 / 0.87: it ranks depth 7 below depth 3 more steeply than measured (0.91
against 0.94), and still the table ran 7.

**Rule.** One table for what the server runs (`product::served_load`), read by `served_of` (the
Engine's `load`) and by the configuration choice's drafter axis (`plan_choice`: its gains under
load, joint price and plain-from count), so the choice weighs the table the server runs:
- With a per-request choice, the profile's table (`facts_load`), as before.
- Without one, where the table is priced from the facts, `spec::facts_load_one`: the same leximin
  over the depths, over the primary's measured gain on each group of sections the server's
  requests decode, times R_1 / R_C. The groups are the answers (math, code and prose) and, where the
  server thinks (its thinking flag), the thinking section. A group the profile did not measure the
  primary on is left out; where it measured none, the profile's table stays.
- **The worst group vetoes a depth.** A depth where any group's gain times R_1 / R_C is at most 1
  is not run, though another group gains there: that group's requests would decode slower than
  plainly. So a configuration that wins the thinking section but loses the answers at a depth is
  bounded shallower, or decodes plainly, as `facts_load` does for a choice that loses.
- A profile whose every choice the Engine runs is one configuration already keeps its table: a
  shallower draft, a fit fallback (by its own step and as `subject_of_mode`'s profile of another
  drafter alike), the model's MTP head (`load_for` priced their tables for that configuration).

**This release (v0.1.0-beta.2): two limits.** A scan of every registry pair priced on its lab
board, thinking on and off, found which tables the rule moves:
- MTP defaults move with no grid to judge them: Nemotron 3.5 Lightning 30B GGUF (pair 17, AD102,
  thinking off) 2:3,9:0 -> 2:2,9:0, and its NVFP4 (pair 22) 2:3,9:0 -> 2:3,5:2,9:0. No Gemma 4 pair
  moves. So the rule applies to DFlash and DFlash2 defaults only; an MTP default keeps the
  profile's table.
- Where the one table is deeper than the profile's, the closest grid says it is worse: the
  Qwen3.5-9B-MTP GGUF's GA106 and GB202 pairs (53, 58, thinking on) go 2:3,9:0 -> 2:7,4:5,6:3,9:0,
  and the RTX 3060 9B grid measured depth 3 12 % faster than depth 7 at C2. The profile's table
  there had run depth 3 for a reason that does not hold (its non-thinking choice is an MTP
  configuration the Engine does not run without a per-request choice); the one table's depth 7
  rests on the law's price of a 16-row verify, which is too low on GA106 (R_1 / R_2 0.87 against
  0.82 measured). So the one table is never deeper than the profile's at any count: the rule only
  makes a table shallower, the direction the 35B grids measured.
The other pairs it moves get shallower: the 9B-MTP GGUF's AD102 and AD104 pairs (27, 30, 49, 50,
thinking off; 2:11,3:7,8:3,9:0 -> 2:7,4:5,6:3,9:0 and alike) and the 35B's GB203 pairs (45, 46,
thinking on; 2:7,4:3,9:0 -> 2:3,9:0).

The plan reports which table `load` is (`load_rule`: `per_choice` or `one_configuration`) and, for
the latter, the gains it takes per group (`section_gains`), with a note naming both tables, of
the step served last (a fit fallback, a shallower draft or the head keeps `per_choice`). The
configuration choice's drafter axis weighs the same table per drafter mode, deciding per request as
that mode's server does (`per_request_of` on the mode's subject), and under a one table its
bounded gains are the worst group's, as the table weighs them.

**Exam (computed tables, measured grids).** The plan's table (`--plan --no-load --json
--plan-device '<card>,headless,linux'`, concurrency 8), the depth it runs at C1 / C2 / C4 / C8, and
that depth's regret against the best forced depth of the grid at that load (r1297 grids, 04.12):

| card, model | master table | regret C1/C2/C4/C8 | this table | regret C1/C2/C4/C8 |
|---|---|---|---|---|
| RTX 5090, 35B UD-Q4_K_M 32K | 2:7,6:3,9:0 | 1.3 / 7.0 / 10.7 / 0.0 % | 2:3,9:0 | 1.3 / 0.0 / 0.0 / 0.0 % |
| RTX 5070 Ti, 35B UD-IQ3_XXS 16K | plain (served none) | 36.5 / 22.6 / 16.2 / 12.4 % | 2:3,9:0 | 7.7 / 0.0 / 0.0 / 0.0 % |
| RTX 4090, 35B UD-Q4_K_M 16K | 2:3,9:0 | 1.0 / 0.0 / 0.0 / 0.6 % | 2:3,9:0 | unchanged |
| RTX 3060, 9B Q4_K_M 32K | 2:7,4:3,9:0 | 1.1 / 12.2 / 0.0 / 0.0 % | 2:7,4:3,9:0 | unchanged |
| RTX 4070 Ti SUPER, 9B Q4_K_M 32K | 2:7,4:3,9:0 | 0.3 / 2.5 / 3.4 / 2.8 % | 2:7,4:3,9:0 | unchanged |
| RTX 4090, 9B Q4_K_M 32K | 2:7,4:3,9:0 | 0.0 / 0.0 / 1.9 / 5.6 % | 2:7,4:3,9:0 | unchanged |

On the 5070 Ti, master's table (deep from two streams) made the configuration choice decode
plainly at concurrency 8; the new one serves the drafter. Its C1 is the one-request choice, not the
table: dflash:7, picked on the thinking section, 7.7 % below depth 3. The 9B rows do not move:
the Engine's choices there are all dflash:7, so the profile's table bounds it already. Their misses are the round cost's: the 3060's C2 is a 16-row verify
the law prices at R_1 / R_2 0.87 where 0.82 was measured, and the 4090's C8 and the 4070 Ti
SUPER's C4 are the greedy order (a table never deepens once depth 3 is best). The GV100 (rates not
in the facts: 2:0), the RTX 2080 Ti and the RTX 4070 Ti (35B served plain) do not change.
tests/test_plan_drafter_kinds.cpp asserts the 5090 35B's and the 3060 9B's tables from the shipped
registry, both rules, and that the drafter axis weighs the served tables.

**Not measured yet.** No end-to-end A/B of the new tables has run: auto at C1 / C2 / C4 / C8 on the
RTX 5090 and the RTX 5070 Ti 35B against the forced-depth grids decides whether it stands.

## 110. Turing's small-T eta from two lab cards: turing 0.162 (#1331, 05.12, fitted)

**Question.** Turing had one lab card (RTX 2080 Ti; its two board names are one tu102 chip), so no
`kSmallTEta` row: `card_rates` was not known there and every load table was `set_unpriced_load`'s
2:0 (one request speculates, two or more decode plainly). On beta.2 that cost the RTX 2080 Ti 30 %
at C4 and 15 % at C8 against forced mtp:3 (Qwen3.5-4B-MTP Q4_K_M, short chats, #1331). Every Volta
board is GV100 at 80 SMs, one card; Turing can have a second one: a TU104 board.

**Measured.** An RTX 2070 SUPER (tu104, 40 SMs, PCI 0x1E84, stock 215 W, SM about 1875 MHz under
load; rented on Vast), the user kit's spec-tune (`tools/kit/measure.py`) with the published
v0.1.0-beta.2 binary: Qwen3.5-9B-MTP Q4_K_M twice (every configuration's round within 0.2 % between
the runs) and Qwen3.5-4B-MTP Q4_K_M. The kit's validator marked the 9B runs' round costs "rejected:
S3 sw_thermal_slowdown during the tune": a momentary reason bit, the telemetry samples show it Not
Active; taken anyway, the repeat agreeing. It accepted the 4B run's. The RTX 2080 Ti re-measured
both targets with the same kit and binary the same day.

**The 2080 Ti's 9B pair: replaced.** Its 30.10 Qwen3.5-9B MTP pair against the beta.2 tune, R
measured (rounds in plain steps): at the fitted depths k 4..7 -0.8..-1.3 % (dflash:5+head 1.698 ->
1.684, dflash:7+head 1.796 -> 1.772, mtp:4+head 1.533 -> 1.518, mtp:5+head 1.630 -> 1.609), at k 2-3
-4..-8 % (dflash:3+head 1.741 -> 1.601, the old one non-monotone in k), dflash:11 -11 %. The RTX
3060's beta.2 tune of the same pair moves alike (k 4..7 within 1 %, k 2-3 -4..-6 %): the engine's
change, not the card. So the pair is replaced (`registry_add.py --pair`, same target, generation and
class), like for like with the 2070 SUPER's. The 4B-MTP target is new to the registry on both cards;
its round facts are `round_facts.py`'s (the tables read from the hub) for those two pairs only.
Kept: the 2080 Ti's Qwen3.5-9B DFlash pair (26.10) and Gemma 4 12B pair (no beta.2 re-measurement).
Registry 324 -> 327 (the 2070 SUPER's pairs carry lab board 0x1E84, `LAB_BOARDS["tu104:40sm"]`).

**Hold-out (fit_eta.py item 3).** Qwen rounds k <= 7, R measured / R facts, with the 4B pairs and
(in brackets) without:

| held-out card | eta of the other card | rounds | mean | rms |
|---|---|---|---|---|
| RTX 2070 SUPER | 0.157 (2080 Ti) [0.139] | 14 [7] | +0.8 % [+0.1 %] | 4.8 % [5.5 %] |
| RTX 2080 Ti | 0.170 (2070 SUPER) [0.162] | 17 [10] | +2.8 % [+3.9 %] | 7.2 % [8.3 %] |

The 2080 Ti's rms is mostly its 26.10 DFlash pair's (+9..+21 % at 0.170, dflash:5 dearer than
dflash:7); its MTP pairs alone are within -5..+7 %. All four beta.2 pairs show one signature: MTP
rounds at k 2-3 dearer than their facts (+3..+8 %), DFlash rounds cheaper (-3..-7 %). The plan's
pick on the other card's pairs: the 2080 Ti 9B mtp:5+head (x2.07 measured) against its best
mtp:4+head (x2.11, 1.9 % short), 4B mtp:3+head = its best (x2.12); the 2070 SUPER 9B mtp:3+head
(x2.04) against mtp:4+head (x2.05, 0.5 % short), 4B mtp:3+head = its best (x2.09). Within the bars
ga10x (95) and gb20x (56) met (mean within 5 %, rms up to 8.3-8.4 % for gb20x; picks within 2.7 %).

**Decision.** `kSmallTEta` gets `{"turing", 0.162, 2}`, `fit_eta.py`'s fit over both cards (18
rounds; the one-card fit was 0.135; 0.148 without the 4B pairs, 0.180 without the 26.10 DFlash
pair), recorded in `fitted_holdouts.h`. The GTX 16 boards (TU116 / TU117, `mma_slow`: mma.sync
without tensor cores) take no eta: it was fitted on the tensor cores' s8 rate, which they do not
reach. Their rounds stay unpriced, as every Turing board's were.

What moves: Turing boards with tensor cores price their rounds from facts (a board that is not a
lab board) and their load tables from the joint verify (`price_load`) instead of 2:0; the pool
rule's priced branch decides there. `test_spec_round_cost` holds each Turing card's pairs out of
the registry (as it does Ada's, Blackwell's and Ampere's) and moves the transfer check (no eta, the
median of other generations' lab cards) from the RTX 2080 Ti to the Quadro GV100.

**Not measured yet.** #1331's A/B on the branch: the RTX 2080 Ti, Qwen3.5-4B-MTP Q4_K_M, auto
against forced mtp:3 and plain at C4 / C8.

## 111. Volta's load tables measured on the Quadro GV100 (#1331, 07.12, measured)

**Question.** Every discrete Volta board is the GV100 chip at 80 SMs, so no second lab card can
ever fit Volta a `kSmallTEta` row (DECISIONS 110 fitted Turing's from a TU104): `card_rates` stays
unknown there, no load table is priced, and `measured_or_unpriced` serves the GPU class's measured
table (`attach_class_load`: the gv100 profile `select_published` picks over the resolution's
drafters, of its mode and proposal head), else `set_unpriced_load`'s 2:0, plain decode from two
streams. On master a Quadro GV100 or a Tesla V100 decoded Qwen3.8-27B, Qwen3.5-9B, Nemotron 3.5
Lightning and Qwen4-35B-A3B plainly from two streams; Gemma 4 26B and 31B ran tables of 27.10.

**Measured.** Quadro GV100, master 015c5bb51 (sm_70): `ninferno spec-tune <artifact>
--max-context 8192 --load 2,4,8` over the speculation each artifact serves under `--spec auto`
(thinking on, temperature 1.0, the built-in corpus), the GGUF quantizations below:

| model | served | C=2 | C=4 | C=8 | table |
|---|---|---|---|---|---|
| Qwen3.8-27B UD-Q4_K_XL | sibling pair, mtp:5 | depth 3, x1.646 | 1, x1.252 | plain | 2:3,3:1,5:0 |
| Gemma 4 26B UD-Q4_K_XL | sibling pair, mtp:3 | none, x1.469 | 1, x1.145 | none, x1.170 | 3:1,5:3 |
| Gemma 4 31B UD-Q4_K_XL | sibling pair, mtp:5 | 3, x2.034 | 1, x1.415 | 1, x1.078 | 2:3,3:1 |
| Qwen3.5-9B Q4_K_M | its pair, dflash:7 | 3, x1.594 | 3, x1.092 | plain | 2:3,5:0 |
| Nemotron Lightning UD-Q4_K_XL | ga102 profile, mtp:3 | 1, x1.097 | plain | plain | 2:1,3:0 |
| Qwen4-35B-A3B UD-Q4_K_M | sibling pair, mtp:2+head | 1, x1.266 | plain | plain | 2:1,3:0 |

(x: over plain decode at that concurrency; "none": the served depth unbounded.)

**Where each table goes** (`registry_add.py --load`; a table attaches only to a gv100 profile of
the served mode and proposal head):

- Gemma 4 26B and 31B: their gv100 profiles' tables are replaced.
- Qwen4-35B-A3B: `--create --requires mtp`, a gv100 profile with the `*` fallback's mtp:2+head.
- Qwen3.8-27B: the sibling pair (UD-Q4_K_S, RTX 5070 Ti) serves the MTP layers without the
  proposal head, while every published profile of the model drafts with it, so a profile made
  from `*` (mtp:5+head) never attached: a `--plan` on the converted artifact still served 2:0.
  `--create-from pair:gb203:70sm --target unsloth/Qwen3.8-27B-GGUF@4ca72078... --quant
  UD-Q4_K_S` (new) makes the gv100 profile from that pair's choices (mtp:3, thinking mtp:5).
- Nemotron 3.5 Lightning: the model has no `*` profile; the GV100 ran the ga102 profile as the
  most similar class. `--create-from ga102` (new) makes the gv100 profile from its choices.
- Qwen3.5-9B: its registry pair, whose cards include this GV100 (28.10), serves dflash:7, and no
  published profile of the model drafts with DFlash. `--create-from pair:gv100:80sm` makes the
  gv100 profile from that pair's GV100 tune (requires dflash).

A made profile keeps only each choice's configuration, drafter and floor: none of the template's
one-request speeds (the Nemotron's were the RTX 3090's, the Qwen3.8's the RTX 5070 Ti's), so none
of them is presented as a GV100 measurement. Its floors are the template's copies, and it names
them (`"floors_from"`). `collect_floors` (src/spec/manifest.cpp) now counts no floor of such a
profile in a model's floor ceiling or the registry median: the copies would have moved other cards'
watchdogs. Without the rule, Qwen3.5-9B's dflash:7 ceiling on the RTX 3090, RTX A6000 and A100 went
from the registry median 2.08 to the GV100's 1.99, and the mtp:2, mtp:2+head, mtp:5 and dflash:7
medians moved, because a duplicate is one more sample. The record the floors came from is counted
where it was measured (a pair's never was). Registry 327 -> 328.

**Effect.** `ninferno-serve <repo> --quant Q --with-drafters --plan --json --no-load --plan-device
<board>`, context 8192, concurrency 8, this branch's binary over master's registry and this one
(`--drafter-registry` both): on 11 other boards (RTX 5090, 5080, 5070 Ti, 4090, 4070 Ti SUPER,
4060 Ti 16GB, 3090, RTX A6000, A100 PCIe 80GB, RTX 3060, RTX 2080 Ti Rev. A) the six models' plans
are identical, field for field. On the Quadro GV100 and the Tesla V100 PCIe 32GB the six tables
serve, load basis `measured`; plain decode starts at 5 streams (Qwen3.8, Qwen3.5-9B), 3 (Nemotron,
Qwen4) or never (the Gemmas) instead of 2 (the Gemmas: 5). Besides graph and workspace bytes for
the wider rounds, only the Nemotron's plan moves further: its source is the gv100 profile instead
of the ga102 one standing in, its floors are no longer raised as a foreign profile's (thinking
mtp:3 2.12 -> 2.11 tokens a round), and its one-request gain, which was the RTX 3090's x1.656, is
unknown on Volta (`by_thinking` speedups 0, the configuration choice counts the drafter at x1.0);
it still serves mtp:3 under the table. The converted Qwen3.8 artifact itself (`--plan` on the
.ninferno) serves 2:3,3:1,5:0 too. tests/test_plan_drafter_kinds.cpp asserts all six tables on
both boards.

**Not changed.** The pool rule's price needs the joint verify's R_1 / R_C, which only the facts
give, so on Volta a pool that leaves fewer whole contexts than C with the drafter still takes
DECISIONS 80's literal branch (the MTP head holds by four fifths, another drafter gives way). A
model with no gv100 table of its served mode keeps 2:0 on Volta until one is measured. A Qwen3.8
resolution with the proposal head (a group pair) does not take the table measured without it.

**Not measured yet.** An end-to-end A/B of auto against master on the GV100 at C2 / C4 / C8.

## 112. Qwen4 pairs for unsloth's MTP re-upload; the RTX 4070 Ti SUPER (ad103) as a lab board (#1438, #1447, 07.12, measured)

**What happened.** unsloth re-uploaded every `unsloth/Qwen4-35B-A3B-GGUF` quant on 2026-12-07 (main
`85a51187` -> `400b9113`, "Official Qwen4 MTP update"). Only shard 1 changed, and only the `blk.40.*`
byte range (the MTP block, about 0.5 GB). The old shard with the new range spliced in hashes to the new
LFS sha256 for UD-IQ3_XXS, UD-IQ2_XXS and UD-Q4_K_M, and the header is byte-identical. Greedy plain
output is identical on 5/5 prompts (RTX 5090). A fresh download no longer matched the pairs, which are
keyed by sha256 and `repo@commit`, and fell to the group step.

**Decision.** New pairs for the new files sit beside the old ones (a host with the old download keeps
serving it). They are `spec-tune` at master 0f2804439, with round facts from `round_facts.py`, equal to
the old pairs':
- UD-IQ3_XXS on the RTX 3090, 4090 and 5090 (the old pairs' cards);
- UD-IQ2_XXS on the RTX 4070 Ti SUPER and 5070 Ti (new: the 16 GB pick had no pair).

The thinking family is tuned on the #1441 chat-thinking corpus (`--corpus`) wherever a gate on
`short_chat_20req` with thinking on showed a win (#1447). The old corpus chose mtp:5+head for thinking,
and the chat corpus chooses mtp:3+head. Gate, auto C1 ABBA:
- 4090: 351.4/351.3 -> 376.5/372.5;
- 4070 Ti SUPER: 270.9/271.1 -> 308.2/307.8;
- 5070 Ti: 324.9/324.8 -> 375.4/375.3;
- 5090: 496.0/495.4 -> 533.7/533.6.

C4 is within ±1 %. On the 3090 the chat corpus keeps mtp:3+head, so its old-corpus pair stays.

**LAB_BOARDS gets ad103:66sm -> 0x2705** (the l4070s stand). A pair without a lab board left every board
without lab rates at load basis `none`, not `facts` (tests/test_spec_round_cost.cpp, "no lab board
of its rates"). With the board, the 4070 Ti SUPER's own plan is unchanged (load 2:2,9:0). The board
changes the basis that other boards' plans for this target price from: the 4090's IQ2_XXS plan goes
from 2:3,5:2,9:0 to 2:2,9:0. The pair also had `lab_board: null` for a moment, which stopped every
start (json type_error.302). tests/test_registry_add.py now refuses a null pair field.

**Measured, not changed:** RTX 3090, new files, `spec-tune --load 2,4,8`: no depth cap wins at C=2/4
and depth 1 wins at C=8 (`5:1`). The model-level ga102 table (old MTP) says depth 1 from 2 lanes. Pairs
price their load from round facts, so this table does not serve the new files.

## 113. The automatic quantization keeps speculation, at most a bit per weight down (#1437, 07.12, plan matrix)

**Question.** With no `--quant` and `--spec auto` the quantization rule took the largest that fits
whatever its decode: on an RTX 5090, Qwen3.6-35B-A3B landed on UD-Q6_K_XL decoding plainly (327
tok/s planned) where UD-Q6_K drafts dflash:7 (793). Speculation is the default (owner, 04.12), so
the pick should be the largest that fits with the speculation auto would run at the asked load;
but not at any precision, and not on rows whose speculation nobody measured.

**Rule** (`plan_quants`, after the worth's step). Where the rule's largest decodes plainly at the
asked streams, the pick is the largest quantization that drafts there (`quant_row_drafts`), with:
- the same tier and a target context no shorter (no shared pool, shorter context, floor quality
  or desktop reserve given up for a drafter);
- at most `kPlanDraftingBitsDrop` = 1.0 bit per weight below the plain largest, measured (the
  weights' bytes over the parameters, both known), bits above Q8_0's counting as
  `kPlanDraftingBitsSaturation` = 8.5: past 8 bits the quality is saturated (Q8_0 against BF16
  KLD ~0.001), so a file keeping 16-bit tensors beside Q8_0 gives up no real precision;
- no row on the way down, the largest included, plain only by what nobody measured
  (`quant_row_plain_unknown`: a preliminary resolution, a sibling's or the group's pair,
  drafting at depth 0 or choosing plain decode; a drafter at depth 0 under the placeholder load
  table, basis none): its speculation is unknown, not off;
- no verdict of the worth (it weighed the rows against a measured rule pick: its choice stands,
  whichever row it kept).

Otherwise the largest plain one stays. `rule_code` `largest_drafting`, `rule_params.plain_largest`.
A start with cached files keeps a cached one that drafts before a plain one where the pick moved
(`cached_quant_to_keep`).

**Effect.** The beta.3 sweep's 1,100 cells without `--quant` (25 repositories x 18 boards x C1 /
C4 / C8, `--plan --no-load --json --plan-device <board>,headless,linux`), master f1baaa9bb against
this rule (c417af289): 43 picks move, every one from plain decode to a drafter (C1 24, C4 12, C8
7), 0.16-0.96 bits per weight down after the saturation; none loses a drafter. Every move with an
estimate both ways is faster (Qwen3.6-35B-A3B on the 5090 327 -> 793 tok/s at C1; Qwen3.8-27B on
the 5090 52 -> 201 at C1, UD-Q8_K_XL -> Q8_0; Qwen3.5-9B on 16 GB cards UD-Q8_K_XL -> Q8_0
dflash:7, 24-77 -> 106-321 at C1, 11.58 -> 8.50 bits per weight measured, 0 after the
saturation). Of the 54 moves the rule made without the last guards, 11 are held as unknown
(Qwen3.8-27B on the A100 at C4/C8, Q8 -> UD-Q3_K_XL: the large rows' 2:0 placeholder, #1448; on
the RTX PRO 6000 and the 5090 at C8 the large rows' preliminary group pair, #1449; Qwen3.6-27B
Q6_K, Qwen3.5-9B on Turing, Qwen3.6-35B-A3B on the 2080 Ti). One cell changes otherwise:
Qwen3.8-27B on the 5070 Ti at C4, UD-Q3_K_XL plain 16,384 each -> UD-IQ3_S plain 32,768 each
(49.6 -> 53.9 tok/s): the moved pick's tensor table is read (`plan_quants_read`), UD-IQ3_S then
fits each stream's 32,768 by its tensors, the better tier, where it decodes plainly; the row
that drafts there (UD-IQ3_XXS) is below the quality floor, another tier.

**Not changed.** One stream at an automatic context: a row's plan takes the longest context,
which may leave its drafter out (#1428); the rule then reads it as plain. (Superseded for a
measured profile by 114: a one-stream start attaches the drafter its class's profile measured on
these weights, and says what that costs the automatic context.) #1416 / #1429 / #1389
make speculation unknown on many large quantizations; fixed there, the largest drafts itself and
this rule leaves it in place.

## 114. A pair gives way to the profile measured on these very weights, at one stream; the drafter's context cost is said (#1508, 09.12, measured)

**Question.** A GGUF hub start resolves its speculation through the lab's pairs first. For
`unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL` the pair is preliminary: the RTX 5070 Ti tune of
the UD-Q4_K_S sibling (MTP only, its DFlash2 untested) or the `qwen3_5 + mtp` group prior. The
lab measured exactly this repository and quantization with DFlash2 on the 5090, 4090 and 3090
(the registry's gb202, ad102 and ga102 profiles), yet those served only as another kind for the
configuration choice to weigh, and on the 3090 the start served the sibling's MTP without the
drafter. Which measurement should a start serve, and what may the drafter cost?

**Rule** (`spec::gives_way`, `own_class_published`, `published_measured_here`). At one stream
(`GpuKey::streams` <= 1, from `--max-concurrency`), a sibling's or the group's choice gives way to
the profile published for one of the card's own class keys measured on the served repository's
very quantization (its `quant` and `measured_repo`, else an `applies_to` naming that repository
alone) when that profile drafts with a drafter the pair measured nothing of; its drafters must
be available. That very profile is served (never selected again over the whole chain), and the
pair's own kinds stay weighed beside it. The target's own pair, a sibling that measured the same
drafter, another quantization's profile, a fine-tune's base model's and every start of several
streams keep master's resolution. At one stream a start never downloads nor attaches a drafter
the served speculation does not run: where the resolved profile drafts with it, it does not fit
at the planned context (DFlash2 with the 27B UD-IQ4_XS on 16 GB) and a start without it serves
the same configuration, it is left out, and without it the profile measured on these weights
serves its measured fit fallback (mtp:3, 125.8 tok/s on the RTX 5080), not the group's prior.
Where a start without it serves another configuration (a choice reached only with it, as #1462,
or ad103's non-thinking mtp:3+head of a profile whose thinking choice drafts with DFlash2), it is
attached. Where attaching the drafter shrinks the automatic context, the
plan and the start say so: `drafters | automatic context W with the drafter (N without)`, and
`start_drafters_context` in `--plan --json`.

**Measured** (ABBA, C = 1, 12 chat prompts x 256 tokens, greedy, manifest set aside per arm):
RTX 3090 dflash2:7 105.2 tok/s against the sibling's mtp:5 99.2 (+6.0 %), automatic context
131072 with the drafter (162752 without); RTX 5090 209.8 against 202.1 (+3.8 %); RTX 4090 (its
profile: dflash2:11 thinking, dflash2:7 without, run per request) 132.4 against 120.5 with
thinking on (+9.9 %; 28.6 ms a round at depth 11 against 26.3, 4.01 tokens a round against 3.33)
and 132.8 against 120.7 with it off (+10.0 %), master c63aafff0's start serving the sibling's
mtp:5 without the drafter. The 4090's automatic context, 65536, is depth 11's (81344 without
the drafter; dflash2:7 planned 68416). Under load the pair's load-bounded MTP
measured faster (RTX 3090, the rule at every concurrency: -7.3 % at C = 2, -12.8 % at C = 8), so
the rule stops at one stream: a load table bounds one drafter's depth and cannot switch kinds.

**Context.** The drafter's weights and its state take memory the KV pool had. On the RTX 3090 a
one-stream start of the 27B UD-Q4_K_XL plans 131072 tokens with DFlash2 instead of 162752: the
measured faster drafter at one stream, still 128K. This replaces 113's "Not changed" note for a
measured profile (#1428): the start no longer leaves the measured drafter out to keep the longest
context; it says the cost.

## 115. spec-tune --load: greedy, the fastest bound over two timed passes, a depth that never rises with load (#1514, 09.12, measured)

**Question.** `spec-tune --load` timed one corpus pass per cell (temperature 1, thinking on) and took
per load the shallowest bound within 3 % of the fastest. Its tables rose and fell with load
(2:2,3:1,5:3 on an RTX 3090 for Qwen3.8-27B UD-Q4_K_XL mtp:5) and lost up to 9 % against the best
fixed depth (#1511). Is the rule or the sampling at fault, and what makes a table follow the load?

**Evidence** (#1511's six lab cells; regret against the best fixed depth of the table's backend,
the fixed arms 12 prompts x 256 tokens, temperature 0, thinking off, two passes):
- The 3 % rule fires on noise at any temperature: at temperature 0 it took bound 1 within 0.7 %
  of 3 on an RTX 2080 Ti (27B UD-IQ2_XXS dflash2:7: 2:1, served 10-13 % slower) and 2 within 3 %
  of 3 at C=4 on an RTX 3060 (Qwen3.5-9B Q4_K_M dflash:7: 2:3,3:2,5:3, 7.8 % slower there).
- At temperature 1 with thinking on the ranking itself moves (9B: depth 7 measured fastest at
  C=4, 2.6 % slower served; the corpus's thinking family is math-like, #1367).
- At temperature 0 a cell's two passes agree within 0.0-0.5 % (RTX 3090, 27B).

**Rule** (`spec::decide_load`, `apps/cli/spec_tune.cpp`).
- Defaults `--temperature 0`, `--thinking off`, `--tolerance 0` (the fastest bound),
  `--passes 2` (pooled; their spread is the cell's noise; a load whose fastest cell leads the
  next by no more than the widest spread there is reported unclear).
- The depth never rises with load: a verify of more rows costs more per draft. Choices that rise
  are replaced by the non-increasing sequence of measured bounds with the least summed shortfall
  beyond the tolerance (plain at its min_gain handicap), ties to the shallower; the tune names the
  replaced choices. (Revised below for #1521: at an unclear load the spread is a tolerance, and
  ties go to the fewest depth changes first.)

**Effect.** Replayed on the #1511 cells measured at temperature 0, every table is within 0.3 % of
the best fixed configuration at C=2/4/8 where a fixed arm ran its depth (9B/3060 2:3,3:2,5:3 ->
2:3; 27B IQ2_XXS/2080 Ti 2:1 -> 2:3; 35B-A3B/4070 Ti 2:2,5:3 -> none; 27B Q4_K_XL/3090 and 27B
IQ3_XXS/5070 Ti mtp:3+head unchanged), but one: 35B-A3B at C=8, 2.5 % behind plain decode, where
the corpus measured dflash:3 20 % ahead of it (a workload gap, not the rule).
On the RTX 3090 (27B UD-Q4_K_XL, mtp:5, master c63aafff0 against this rule): the old tune wrote
2:3,3:1,5:3 again (bound 1 at C=4, 1.9 % behind 3), the new one 2:3 (C=4 reported unclear: bound 3
leads "none" by 0.5 %), in 1,447 s against 1,015. Served ABBA x3 (`--spec mtp --draft-tokens 5
--spec-load T`), regret against the best fixed depth (mtp:3) at C=2/4/8: old 0.3 / 6.9 / 0.5 %,
new 0.3 / 1.7 / 0.4 %; new/old 0.999 / 1.055 / 1.001 (the passes within 1 %). Replayed on the old
tune's own cells (temperature 1, one pass) the new rule also gives 2:3.

**Not changed.** The shipped tables (26 of 91 rise with load somewhere) wait for a re-measure on
each card. A tune without the lab manifest measures the registry's speculation by the artifact's
shape, which may not be what a start serves (#1511: dflash2:7 on the 5070 Ti, whose start serves
mtp:3+head or plain).

**Revised (#1521, 09.12, served exam).** A step down on noise lost: on an RTX 3060 (Qwen3.5-9B
Q4_K_M, dflash:7, two passes) the tune flagged C=4 and C=8 unclear (bound 2 led 3 by 0.5 % at C=8,
inside the spread) and published 2:3,5:2; served (short chats, ABBA) depth 3 ran 7 % faster at C=8
(399.2 against 373.2 tok/s), regret 6.5 % against the law's 3.8 %. Now, at an unclear load, a cell
within the widest spread of passes there costs nothing, and among equal sums the sequence with the
fewest depth changes wins (then the shallower). The rule also runs where the per-load choices are
already monotone but a load is unclear. Those 3060 cells give 2:3, the best served arm at C=2, 4
and 8; the earlier cases (the 3090's noisy cells, the falling-depth case, #1511's 9B cells, the
2080 Ti's IQ2_XXS cells) keep their tables.

## 116. Plain decode against a drafter at the same context: priced at every load, on any rung (#1389, #1459, 08.12, plan matrix; oracle pending)

**Question.** With an explicit `--max-context`, `--spec auto` served plain decode where the oracle
sweeps (master 8be6cb806, short_chat_20req, forward and reversed) measured a drafter that fits
20-36 % faster: the RTX 4070 Ti with Qwen3.6-35B-A3B UD-IQ2_XXS at 32K x 1 (plain 215 tok/s,
dflash:3 320) and 16K x 4 (C1/2/4 regret 35/24/17 %), the RTX 2080 Ti with Qwen3.5-9B Q4_K_M at
16K and 32K x 8 (C2/4/8 regret 36/22/3 %), the RTX 3060 with Qwen3.8-27B UD-IQ2_XXS at 32K x 8
(20/13.5/29 %).

**Causes** (base 131965e06):
- The pool rule priced the pool at C = `--max-concurrency` alone (`pool_head_price`). A server of
  C streams runs every load up to C; at the lighter loads the drafter's pool holds every request
  and its gain is all there (the 2080 Ti: x0.948-0.988 at eight streams, while two and four
  streams lost 36 % and 22 %). The pool was already priced by the requests its tokens hold
  (`pool_slots`, #777), not by whole contexts.
- A literal gave a pool on a survival rung away beside plain decode's floor-quality rung, priced
  or not (`pool_rule`, #1337): the 3060's dflash2:3 priced x1.237, the 4070 Ti's dflash:3+head
  x1.250, both plain.
- The configuration choice admitted a drafter of no own context only from an automatic pool on a
  rung that is not a survival one (`pool_kept`, #1349): one stream has no automatic pool, and a
  rung below the floor quality was refused by its name, so the drafter was `no_fit` ("does not
  hold the asked context ... though it decodes x1.71 as fast").
- The server's rebuild after plain decode's trial gave way where it fell to a survival rung
  (#1337), a literal too.

**Rule.** One comparison of plain decode and a drafter at the same asked context:
- `pool_head_price` takes DECISIONS 73's mix at each load of `pool_loads(C)`: 1, 2, 4, ... below
  C, and C (the doubling loads the benchmark and the oracle sweeps run), each load weighing the
  same in ln; the price is the geometric mean of the loads'. A load the facts do not price leaves
  the trade unpriced, as a part did before (DECISIONS 80's literal branch).
- `pool_rule` prices a pool on a survival rung as any pool (the head's and the running drafter's).
  The log names the rung.
- The server prices a rebuild's smaller pool again by the same rule against plain decode's trial
  pool.
- The choice admits a drafter whose start plan at its mode (the pool rule included) serves it at
  the asked context on any rung; at one stream the context is its own. The candidate is priced at
  the prefill chunk that rung runs where it is narrower (`OwnContext::chunk`, `Scored::
  served_chunk`): a survival rung's chunk (128 to 512) costs its prefill in the worth, it is not a
  refusal. The replay record keeps the chunk in its `pool` entry.
- The quantization rule (`plan_quants`) tiers its rows as before: a row's choice
  (`choose_at_weights(..., row_tier)`) admits a drafter of no own context only on an automatic pool
  above the floor quality. A drafter only a start admits (below the floor quality, one stream's
  plan) does not move a row's tier; the row the rule chooses is then planned at the start's own
  choice, so the plan shown and the start agree. Two forms were tried and refused on the matrix.
  With the admission in the rows, Qwen3.6-35B-A3B on the RTX 4070 at 8K x 4 went from UD-IQ2_XXS
  plain in four own contexts to UD-IQ2_M in one shared pool. With every pool-kept row put in plain
  decode's tier, 172 cells moved, among them Qwen3.5-9B on the 5080 at 16K x 1 from Q8_0
  dflash:7 (319 tok/s planned) to UD-Q8_K_XL dflash:7 on a survival rung (254).

No constant is added: the loads are the benchmark's, the mix and its weights DECISIONS 73's, the
chunk's price the choice's prefill model.

**Not priced.** A survival rung's fewer cached states (prefix reuse is not in the mix), and in the
pool rule its narrower chunk (priced in the choice's worth at C, not in the pool's price over the
loads). The #1337 measurement (RTX 3090, Qwen3.6-35B-A3B UD-Q4_K_M, DFlash on survival rung 66 at
32K x 8: C8 550 tok/s against plain decode's 643) is the case this leaves open: the rule now keeps
the drafter there if its price over the loads pays. The oracle decides it. The mix's demand stays
DECISIONS 73's (a chat of 2048 + 512 tokens, six long requests at the asked context), while the
benchmark's chats are about 600 + 512 tokens: on the RTX 3060 with Qwen3.8-27B UD-IQ2_XXS at 8K x 8
the drafter's 8,192-token pool holds 3 of the rule's chats and about 7 of the benchmark's (priced
x0.771 at C8 alone, measured +25..41 % at C2-C8); whether the loads carry it is the start's
price to read, and the demand itself is open.

**Effect** (plan matrix, `--plan --no-load --json --plan-device <board>,headless,linux`, base
131965e06 against this rule). The beta.3 sweep's 1,100 cells at the automatic context: 1,097
unchanged; 3 `no_fit` cells of Qwen3.6-35B-A3B on the RTX 3060 (C4, C8) and gpt-oss-20b on the T4
(C8) change their shared pool through the quantization rule's probes. The same jobs at
`--max-context` 8K, 16K and 32K plus the evidence cells (3,313): 56 move from plain decode to a
drafter, none to plain decode, 15 otherwise (4 the same configuration with an estimate now, 2 a
drafter for another, 9 a quantization the pool's drafter moves out of the own tier, #1460's
conflict). The cells are listed in the pull request. Not measured on the stands: the oracle
measures the evidence cells, the #1337 cell and one RedHatAI Qwen3.6-35B-A3B-NVFP4 C8 cell (dflash:7
in one survival context) before this lands.

## 117. Under load: each count ranks every depth, and the server's drafter is the one that gains most over its loads (#1412, epic E1, 08.12, oracle and plan matrix)

**Question.** `--spec auto` with several requests (C > 1) ran the wrong depth or the wrong drafter in
the oracle sweeps (short_chat_20req, forward and reversed pass, 32K x 8 unless noted):
- **Kind.** RTX 3090, Qwen3.5-9B-MTP Q4_K_M: auto dflash:7+head 330 / 482 / 726 / 976 tok/s at
  C1 / C2 / C4 / C8, mtp:3 303 / 554 / 791 / 1105 (auto right at C1, 8-13 % behind from C2). RTX
  2080 Ti, Qwen3.5-4B-MTP Q4_K_M: auto dflash:7+head 336 / 501 / 675 / 841, mtp:3 - / 531 / 764 / 937.
- **Depth held shallow by the table's order.** RTX 3060, Qwen3.5-9B-MTP: the table `2:2,9:0` ran
  depth 2 at C4 where the price itself ranks depth 3 first and depth 3 measured 8 % faster. RTX
  4090, Gemma 4 26B UD-Q4_K_XL (`2:3,5:2,9:0`): depth 2 at C8, 1041 against mtp:3's 1107.

**Causes** (base b758d95a3, the pool law of DECISIONS 116):
- `spec::load_over` took the counts in order, each within the bound of the count before (a table
  never rose). The depth that serves a count best is the one whose C x (depth + 1) rows fill the
  verify's tiles there, and that need not fall as C grows: once a shallower depth won a count, a
  deeper one was never run at a higher count, though the price ranked it first there (DECISIONS
  109 named two such misses, the RTX 4090's C8 and the RTX 4070 Ti SUPER's C4).
- Nothing compared the drafters under load. The profile fixes the drafter at one request; the load
  table bounds only its depth; the configuration choice's drafter axis weighs the drafters only
  where the worth decides (a GPU generation with a reference card), else the profile's drafter
  stands (`ga10x has no reference card`). Each drafter's joint verify is priced on the card
  (`joint_scale` for every configuration it measured), so the price of the MTP option at C2 to C8
  was there and never read.

**Rule.**
- **Each count on its own.** `load_over` ranks every priced depth at each count by the same
  leximin over the choices it serves, and the table (`spec::banded_load`) writes a bound wherever
  the depth changes. A row turned plain does not resume, so the table still ends at the first count
  where no depth serves every choice. The Engine already reads a table by its last bound at or
  below a step's rows and captures each bound's depth from its lanes on, so it runs a rising table
  as written; `served_load` and the plan's `depth_at_concurrency` read it the same way.
- **The drafter over the server's loads.** The drafter axis's default (what stands where the worth
  does not decide) is, at two streams or more, the option with the highest `product::load_price`:
  DECISIONS 116's price over `pool_loads(C)` (1, 2, 4, ... and C, each load weighing the same in ln,
  DECISIONS 73's mix) with both pools holding every request, so only the gains decide: at each load
  the depth the option's own served table runs there, that depth's one-request gain over every
  section (the pool rule's basis) times R_1 / R_C. This holds where every option is priced at every
  load; else the profile's own drafter stays, as it does where no option is strictly faster. Where
  the worth decides the axis (a generation with a reference card) it decides plain decode against
  drafting, its memory and context priced, and among the drafters that beat plain decode by worth
  the load price decides: the worth prices a drafter at the asked streams alone, and two rules for
  one choice of drafter would disagree (the RTX 5090's Qwen3.5-9B-MTP flipped to dflash:7+head by
  the worth at C8 while it priced lower over the loads). A first form let the worth weigh plain
  decode against the load price's first drafter only: AxionML Qwen3.5-9B-NVFP4 on the RTX 4070,
  5070 Ti and 5080 then decoded plainly where the worth kept mtp:2 (its DFlash lost to plain
  decode on memory). The others are listed `lower_over_loads`. At one
  stream the profile's one-request choice stands: it is the measurement there, and the price over
  every section would undo it (RTX 3090 9B-MTP: x2.21 for mtp:4+head against x2.18 for
  dflash:7+head over every section, while dflash:7 measured 330 against 312).
- The plan shows each option's price and the default (`choice.drafter_load_price`,
  `drafter_default`, `drafter_default_by_load`).

No constant is added: the loads, the mix and its weights are DECISIONS 116's and 73's, the gains and
R_1 / R_C the price's own.

**Not done here: a drafter per load band.** The Engine runs one drafter for the whole server (one
`SpeculativeBackend`, its CUDA graphs and drafter state per request). Switching the drafter at a load
bound needs both drafters resident and each request's drafter state kept for both (a DFlash drafter
reads the target's features of every token it has not ingested), an Engine change. The rule ranks
(kind, depth) per load band with one price; the server takes the kind whose bands win over its loads.

**Exam (oracle sweeps, computed plans).** For each oracle cell, the plan (`--plan --no-load --json
--plan-device <board>,headless,linux` at the cell's context and streams) gives the drafter and the
depth it runs at C, read from the forced run of that configuration at C; regret against the best
configuration measured at C. 173 (cell, C) pairs both plans map (24 run a configuration the sweep
did not force): median 0.83 % -> 0.72 %, mean 6.71 % -> 6.47 %, the worst tenth 33.5 % both (it is
plain decode against a drafter, DECISIONS 116's cells, not moved here). 21 (cell, C) move, none to
a worse measured configuration: the RTX 3090 9B-MTP C4 9.4 -> 0 % (C2 / C8 9.2 / 9.7 -> 8.3 / 8.8 %:
mtp:2 where mtp:3 is best), the RTX 3060 9B-MTP and RTX 5090 9B-MTP C4 7.7 / 7.8 -> 0 %, the RTX 4090
Gemma 4 26B C8 6.1 -> 1.7 %, Gemma 4 31B 16K x 4 C4 9.8 -> 0 %, the RTX 2080 Ti Qwen3.5-4B-MTP from
dflash:7+head to MTP (C2 / C4 at the best, C8 6 %). The kind switch costs its one-request regret
at C1: the RTX 2080 Ti 4B-MTP 4.4 %, the RTX 3090 9B-MTP about 5 % (mtp:4 312 against dflash:7
330; mtp:5 not forced there).

**Plan matrix** (beta.3's 1,100 automatic-context jobs and the 3,313 explicit-context ones, base
b758d95a3): no cell moves between plain decode and a drafter. Automatic: 989 the same, 102 another
table (the depth at the asked streams the same in 92, deeper in 10), 1 another drafter (AxionML
Qwen3.5-9B-NVFP4 on the RTX 4070 Ti SUPER at C8, mtp:2 -> dflash:7 by worth and the load price), 5
another quantization or context. Explicit: 2,992 the same, 316 another table (36 deeper at the asked
streams), 1 another drafter (the same NVFP4 cell at 32K), 4 another quantization. Rising tables:
34 -> 142 (automatic), 96 -> 417 (explicit).

**Where the price, not this rule, errs** (oracle against the plan's price; this rule leaves them):
- One-request gains: mtp:3 on the RTX 5090 9B-MTP priced x1.96 against x2.15 measured, so mtp:2
  stays first at C2 and C8 (7.4 %); Qwen4-35B-A3B UD-IQ1_S mtp:2+head priced x1.22 against x1.62
  (RTX 4070 Ti) and x1.43 (RTX 3060): its table turns plain from 3 streams (the start's 2:3,3:0;
  measured C4 auto 420 against mtp:3's 552), while R_1 / R_C there is priced 10 % above measured.
- R_1 / R_C past 8 rows: deep MTP on Gemma 4 31B (depth 5 priced 13-26 % below measured at C2-C8),
  dflash:7 at C8 on Ada and Blackwell (22-26 % below), mtp:2 at C8 on GA102 / GA106 (10-11 %
  above). Ranking each count on its own exposes them where the greedy order hid them: a depth that
  wins one odd count alone (2:3,3:7,4:3 on the Qwen3.5-9B DFlash tables of Turing; the h3090 grid
  measured depth 3 best at C3) is that price showing. Such a bound also captures the deeper
  window's graphs for every batch up to its lanes: four Turing cells (RTX 2070 SUPER and 2080 Ti,
  Qwen3.5-4B / 9B at 32K) plan one quantization lower for it.
- A cut inside the server's streams: the RTX 2080 Ti Qwen3.5-9B at 8-32K x 8 runs the artifact's
  2:3,7:0 at C8 at 353-358 tok/s, below plain decode's 412 and dflash:3's 430; rows turned plain
  in a speculative server run slower than a plain server. Not priced; this rule does not move it.

**Not measured yet.** The evidence cells at C1 / C2 / C4 / C8 on the stands (predictions in the
pull request), and one odd count (C3) on a table that rises there.

## 118. The round's price from the facts on every card; the same model at another commit; the plain step's rows share (#1471, epic E1, 08.12, stand exam)

**Question.** The fact audit of #1471 held the speculation price E(k) / R_C(k) to the stands
(short_chat_20req, 32K x 8, Qwen3.5-9B-MTP Q4_K_M, mtp:2..5 on the RTX 5090, 5070 Ti, 3090, 3060,
4070 Ti, 4070 Ti SUPER and 2080 Ti; Qwen4-35B-A3B UD-IQ1_S 16K on the 4070 Ti; sweeps of 131965e06,
E per depth from the server logs, the tail of fewer streams corrected). Three of its wrong facts
are this step's:
- **R_1 on the lab cards was the lab's measurement, and the measurement was a stale engine's.**
  The 9B pairs of 30.10 (and the RTX 3090's of 18.11) verified up to 4 rows by another route, ~100
  kernels a round more than the engine runs now: their graphs' kernels a round fall with the
  depth (mtp:3+head 518, mtp:4+head 413; the 05.12 Turing tunes 377 / 403 / 428 / 452). The lab
  card took its own measured R (or its generation's median), and every other card the facts
  raised by the lab card's measured excess (`cost *= excess`): RTX 5090 mtp:3+head priced 1.533
  where the stand measures 1.322 and the facts give 1.332; R_1 3-17 % high on gb20x and ga10x.
- **A script fix sent a model to its group.** unsloth/Qwen4-35B-A3B-GGUF moved to 252c8a4e ("Fix
  script", the weights of 400b9113 unchanged); the sibling rung took siblings of the same commit
  only, so UD-IQ1_S fell to the group rung and its fine-tune acceptance (0.535 of the drafts past
  the first) on the model's own MTP layers: x1.22 priced, x1.62 / x1.67 / x1.55 measured at
  mtp:2 / 3 / 4, auto plain on the 4070 Ti.
- **The plain step of C streams read the weights at one row's share of the DRAM rate.** The plain
  decode law itself has the rows' step (kRowsEta: one row's R8 GEMV near the DRAM rate, two rows'
  vec / MMQ kernels less of it); the joint verify's denominator did not, so R_1 / R_C at two
  streams was low on every card (RTX 3060: a step of two requests 1.041 priced).

**Rule.**
- **R from the facts on every card whose rates are known, the lab card's own record included**
  (spec::profile_for_target: the card's own record first in priced_by_facts_for; its tokens a
  round are its own). The lab's measured excess over the facts still raises the price where the
  measurement is the engine's own: Gemma 4's verify, Q8_0 targets, gpt-oss and Qwen4's 07.12 MoE
  tunes cost 10-30 % over their bytes at every depth, which the facts do not price until the
  joint numerator reads the routes' times (step 2). A tune whose kernels a round fall somewhere
  with the depth within one drafter mode and head is a stale engine's (spec::stale_rounds): its
  rounds raise nothing, on its own card neither; they are the facts' exam. Past kPortableDepth the
  facts price no round: the lab card keeps its own measured rounds there. A card without rates, or
  an own record without facts, keeps the measurement as before.
- **The repository is the model, a commit its files.** Where the target's commit measured no
  sibling, the repository's quantizations measured at another commit answer (the commit measured
  last among the nearest in bits; `source` says "at the repository's commit ..."), without the
  fine-tune's guard. A fine-tune is another repository and keeps its group's guard.
- **The plain step of C >= 2 streams at the rows share.** spec::plain_step_cost with the card's
  generation: the dense weights' bytes at kRowsEta's share of that many rows (the weight class of
  the target's linears, as choice::weight_class_of classes a file), compute at one row, where that
  is dearer than the facts' pass of those rows (the routed experts as moe_read_fraction reads
  them). One request's step is unchanged. On gb20x the facts' pass stays the dearer at two rows
  (0.924 of the DRAM rate there), on ga10x and Ada the share's.

No constant is added: kRowsEta is the plain decode law's, the staleness test reads the tunes'
own kernel counts.

**Exam** (`tests/test_spec_joint_exam.cpp` on `tests/fixtures/spec_load/joint_exam.json`, written by
`tools/fits/round_cost/joint_exam.py` from the sweeps and logs; R_1 within 5 %, R_1 / R_C within
8 % where the joint verify is at most 8 rows, the depth priced first within 3 % of the stand's
fastest at C1 and among the depths of at most 8 rows at C2, a sibling-priced model's gain within
15 %):
- before (17b6e4d80): 10 of 28 R_1 cells out (RTX 5090 mtp:3+head +15.9 %, 5070 Ti +17.3 %, 3060
  +10.0 %, 3090 +7.8 %), C2 picks 7-8 % behind on the 5090, 5070 Ti, 3090 and 3060 (mtp:2 priced
  first, mtp:3 faster), Qwen4 UD-IQ1_S x1.22 against x1.62 (-25 %) with mtp:3 and mtp:4 unpriced;
- after: every R_1 cell within -3.3..+4.9 % but one, every C1 / C2 pick within 2.7 % but one,
  Qwen4 UD-IQ1_S x1.70 / 1.70 / 1.59 against x1.62 / 1.67 / 1.55, mtp:3 priced first as measured.
  Three cells stay open, listed with their causes in the test (it fails when one closes): the 5070
  Ti's mtp:5+head R_1 (+6.1 %: gb20x's one small-T eta at 6 rows), the 3060's mtp:3+head R_1 / R_C
  at C2 (-8.6 %: the stand's plain C2 step above its C3's), the 2080 Ti's C1 pick (mtp:3 priced
  first, mtp:4 4 % faster: the section mix's E, the audit's item 4).
- The lab's own hold-outs (`fit_eta.py` item 3, the pair-removal check of
  `test_spec_round_cost.cpp`) score a pick against the lab card's measurement; on the stale 9B
  pairs that measurement carries the stale route (the RTX 5090 and 5070 Ti: mtp:3+head now picked,
  their 30.10 tunes 6.6-10.6 % behind their best there, the stands 1.1 % and 2.7 %). Those cards are
  examined by the stands' sweeps, not their stale tunes.

**The automatic choice's cells** (`load_rows` of the exam: what `auto` ran under its build's table
beside the forced configurations; a cell must not get slower than that, within 2 %):
- RTX 2080 Ti, Qwen3.5-9B Q4_K_M + DFlash 16K (branch E1: `2:3,3:7,4:3,7:0`, plain rows at C8
  346 tok/s against plain decode's 407 and dflash:3's 422): now `2:3,9:0`, dflash:3 at C8 (422).
  The rows share of the plain step fixes it (Turing's two-row step 1.087), not the numerator.
- RTX 4070 Ti, Qwen4-35B-A3B UD-IQ1_S 16K (`2:3,3:0`, plain rows at C4 421 against mtp:3's 556):
  now `2:2,3:3,4:2,9:0`, mtp:2 at C4 (549).
- RTX 2080 Ti, Qwen3.5-9B-MTP Q4_K_M 32K (`2:7,8:5,9:0`, mtp:3+head at every count): now
  `2:3,3:4,4:3,5:2,6:3,7:2,9:0`; mtp:2 at C8 571 against 583 (-2.1 %, an open cell: the
  numerator of 24-32 rows, step 2), C5 536 against 542.
- Quadro GV100 (no small-T eta): unpriced as before; its start takes its class's measured table.

**Plans** (`--plan --no-load`, 17b6e4d80 -> this rule):
- Qwen3.5-9B-MTP Q4_K_M 32K x 8: RTX 5090 `2:2,3:4,4:3,5:2,6:3,7:2,9:0` -> `2:3,3:4,4:5,5:2,6:3,7:2,9:0`
  (mtp:3 at C2, as measured; depth 5 at C4, 25 rows, the numerator's sawtooth: step 2), one-request
  gains mtp:2..5+head 2.04 / 1.96 / 2.13 / 2.09 -> 2.19 / 2.26 / 2.20 / 2.12 (stand 1.95 / 2.15 /
  2.13 / 2.17); RTX 3060 `2:2,...` -> `2:3,3:4,...` (2.03 / 2.04 / 2.20 / 2.14 -> 2.18 / 2.24 / 2.28 /
  2.17, stand 1.98 / 2.12 / 2.16 / 2.21); RTX 4070 Ti unchanged (`2:3,3:4,4:3,5:2,6:3,7:2,9:0`).
- Qwen4-35B-A3B UD-IQ1_S 16K x 8: RTX 4070 Ti plain -> mtp:3, `2:2,3:3,4:2,9:0`, mtp:2 / 3+head x1.70
  / 1.70 (stand x1.62 / 1.67); RTX 3060 x1.22 -> x1.69 / 1.68 (stand x1.43 at C1, old sweep),
  `2:3,7:0` -> `2:2,3:3,5:2,9:0`.

**Not done here (step 2 of #1471).** The joint verify's numerator past 8 rows (whole 8-token tiles
x kSmallTEta): its sign differs by generation (Ampere rounds 3-18 % dearer than priced, Blackwell
3-26 % cheaper past a tile edge), and the load tables keep the tile sawtooth. The section mix of E
(the audit's item 4) and the DFlash drafter's price (item 5).

## 119. The joint verify past 8 rows: the exam of every count and of what the load table runs; the one law waits for the analyzer's trunk prices (#1471 step 2, #1474, epic E1, 08.12)

**Question.** DECISIONS 118 examined R_1 / R_C only where the joint verify is at most 8 rows and the
depth pick only among those depths; past them the price is whole 8-token tiles x kSmallTEta and the
load tables keep its sawtooth. The #1474 audit (an1474) proposed one law for every pass: the plain
step of C rows, the verify of C (k + 1), the drafter's passes and the 1-row anchor all read one
trunk time S(T), the routes the selector runs at T. Its exam (R_1 / R_C at T 9-32, 19 cells a card)
met 8 % with S measured (2 / 0 / 0 cells out on the RTX 2080 Ti / 3060 / 5090) and missed it with
the analyzer's own S (19 / 17 / 0).

**Exam** (`tests/test_spec_joint_exam.cpp`, `tools/fits/round_cost/joint_exam.py`):
- The sweeps past 8 rows join the fixtures: the RC's DFlash sweeps (`pr1471d_*`: RTX 5090, 5070 Ti,
  3090, 4090, 4070 Ti SUPER; dflash:3 / 5 / 7 at C 1-4, 6, 8) and the 08.12 branch sweeps (`f1*`:
  RTX 5090 and 5070 Ti MTP, RTX 3090 and 4070 Ti SUPER DFlash, RTX 2080 Ti DFlash 16K as a load
  row), the tail of fewer streams corrected as before. A sweep's label carries the proposal head
  as its header says (`head 0/1`; before 08.12 MTP with it, DFlash without); the test takes the
  profile's configuration of that depth with or without the head, whichever it prices.
- R_1 / R_C is examined at every count (past 8 rows too), the depth pick among every depth the
  profile prices, and a new check: **what the load table runs at each count** (its bound there for
  a choice as deep as the sweep's deepest priced depth, at most that depth) within 3 % of the
  fastest the stand measured there, plain decode among them; on the load rows too.
- On 8e4a6c64d: R_1 / R_C out of 8 % in 1 of 29 cells within 8 rows and 116 of 270 past them (max
  33.6 % on the RTX 2080 Ti, 24-25 % on the 3090 and 4070 Ti SUPER, 19.5 % on the 5090); the table
  runs 27 cells of 101 more than 3 % behind the stand's fastest, among them the RTX 5090
  Qwen3.5-9B-MTP C4 (bound 4:5: mtp:5 7.9-9.9 % behind mtp:3) and the 4070 Ti SUPER Qwen3.5-9B
  DFlash C2 / C4 / C8 (dflash:7 / 3 / 3: 4.9 / 4.5 / 3.8 % behind). These cells are listed in the
  test's known list with their cause (the R_1 / R_C cells past 8 rows as one family a row); a
  cell that closes, or a family none of whose cells fails, fails the test.

**The one law with the analyzer's S** (prototype, not committed:
`few/rcref/an1471/s2b/one_law_analyzer_S.patch`; the route time query asks route_query for the
route the selector runs on the board, at the analyzer's price_ns of it, graph launches):
- R_1 / R_C out of 8 % in 21 of 29 cells within 8 rows and 200 of 270 past them (the analyzer's
  cheapest route for S instead: 22 / 29 and 227 / 270); table runs more than 3 % behind: 23 of 101
  (18 with the cheapest). Worse than the tip on R_1 / R_C everywhere, on the table runs a little
  better but the RTX 5090 MTP table falls to 2:2 (mtp:2 at every count, 7-10 % behind mtp:3).
- Cause, measured on the grids (`cvk*`, `m9b*`, copies; the analyzer's trunk S(T) / S(1) against
  the measured best): GB202 1.16 / 1.24 / 1.26 priced at T 2 / 4 / 8 against 1.04 / 1.05 / 1.10;
  TU102 and GA106 within 2-4 % at T <= 8, and past 8 rows the audit's mmq unit (-22 % TU102, -12 %
  GA106, +10 % GB202) and rmma past 8 rows. The plain step's ratio S(C) / S(1) and the verify's
  S(C (k + 1)) / S(1) carry those errors straight into R_1 / R_C.
- The selector's route is not knowable at plan time where the engine tunes on the device (the dense
  tuner: q6k 4096 x 12288 at T 2 on the 2080 Ti runs rmma by its measurement, the selector query
  answers ggml_vec, priced 1.8x), and the round facts name no epilogue (SwiGLU and residual adds
  are asked as stores). The route tables carry no times to read instead (evidence_us is sparse:
  none on GB202's trunk past 8 rows).
- So the law is right in form (the audit's exam with measured S) and its S is #1474's: the
  analyzer's mmq unit, rmma past 8 rows, and its T 1-8 curve on GB20x. Step 2 waits for that.

**Rule.** No price change. The exam of every count and of what the load table runs is the gate any
law past 8 rows passes; its open cells are the list a law must shrink.

## 120. The pool rule prices the prompts' prefill at each pool's chunk (#1531, epic E3, 09.12, oracle and plan matrix)

**Question.** DECISIONS 116 priced a pool on a survival rung like any other pool, by the requests its tokens hold at every load. It left the rung's narrower prefill chunk out of the rule's mix ("Not priced ... The oracle decides it"). With #1469's prices (80dd426e9) the rule kept DFlash on such a rung. On an RTX 4070 Ti, Qwen3.6-35B-A3B UD-IQ2_XXS at 8K x 8 ran dflash:3+head on survival rung 68: one context of 8,192 tokens for eight lanes, prefill chunk 128. Plain decode holds eight contexts at chunk 1024 there.

**Oracle** (same stand, master 80dd426e9):
- The nightly's short chats: decode +56 / +33 / +21 / +15 % at C 1 / 2 / 4 / 8 against be369cc49's plain start, prefill at 512 / 4096 tokens -55 / -66 %.
- Documents of 6,000 tokens: the default start (the drafter) 96.1 / 96.0 / 96.6 / 95.8 tok/s, `--spec none` 135.0 / 180.5 / 223.5 / 252.3. That is x0.71 / 0.53 / 0.43 / 0.38: the default start's regret is 29-62 %.

**Rule.**
- A prompt token prefilled in chunks of c tokens is priced in one request's plain decode steps, as the configuration choice prices both on the card (`product::prefill_token_price_of`): its prefill rate at DECISIONS 73's short prompt and chunk c, over its plain decode rate at one stream.
- `PoolSize::chunk` is the rung's prefill chunk, read by the plan (`pool_size_of`) and by the server (`pool_size`, from the plan's rung where no Program exists yet).
- `pool_rule(..., prefill)` passes the price to `pool_head_price`. Each part of DECISIONS 73's mix then costs its answers' steps times the answer's tokens, plus its requests' prompts at that pool's chunk. A chunk the choice does not price leaves the answers alone, as before.

**Why the choice's prefill and not the round facts'.** The round facts' pass over c rows (`kSmallTEta`'s compute rate at every width) put chunk 128 at 1.46x chunk 1024 per token on this cell. The choice's route-and-tile prefill puts it at 1.93x (4675 against 9008 tok/s). The stand measured 2.24x at 512 tokens and 2.9x at 4096. With the card's own step and joint prices (`plain_step_scale` 8:2.28, a MoE's step reading more experts per row), the rule's price over the loads comes out as:

| prefill price | rule's price |
|---|---|
| answers alone | x1.22 |
| the round facts' | x1.03 |
| the choice's | **x0.987: plain decode** |
| the measured rates | x0.78 |

The choice's estimate of a narrow chunk is itself high (4675 against about 2500 tok/s measured at chunk 128); that is the prefill law's to close (#1531).

The prompt's attention is left out: it grows with the prompt, not with the chunk, and costs both pools alike. No constant is added: the chunks are the ladders', the prompts and answers DECISIONS 73's, the rates the choice's.

## 121. Under the expert offload a start prices the cache's misses into the depth and the load table (#1570, #1584, epic E1, 16-17.12, stand exam on six cards)

**Question.** Under `--expert-offload`, a round first copies over PCIe the routed experts that the Device cache does not hold. The profile's depths were priced as if every expert were on the Device, so a small cache kept drafting 3 deep where shallower or plain decode pays. On an RTX 5090, Qwen4-35B-A3B UD-Q4_K_M with an 8 GiB cache served 197 / 183 / 169 / 174 tok/s at C 1 / 2 / 4 / 8; plain decode runs 187 / 217 / 221 / 201 there.

**Measured.** The decode counters are split from prefill's (#1584) and read after each stream count of one server that takes C = 1, 2, 4, 8 in turn, as it serves; a fresh server per count put a deep verify's misses 15-30 % low. Data: 150 cells on six cards, Qwen4 and Gemma 4 26B-A4B, depths 0-3, cache fractions 0.21-0.45.
- **The distinct routed experts a call reads.** Over experts_used this is g(C (1 + 0.649 (rows - 1))), with g(n) = (1 - (1 - v)^n) / v and v = min(0.99, 0.719 u^0.577), u = experts_used / experts. Routing is skewed: rows and requests share the popular experts. rms 4.1 %.
- **The share of those a decode call misses.** This is 0.377 (1 - c)^2.883 (32 u)^0.477 C^0.336 rows^0.148. It is 1.177x that when the drafter reads routed experts of its own (Qwen4's MTP layer takes slots of the same cache; Gemma 4's assistant is dense). Misses rms 6.7 %; a deep call's misses over a plain call's rms 7.7 %. One residual is reproducible run to run: at C 2 that ratio sits 10-20 % above the law on Qwen4.
- **The link rate.** A miss copies at the link's rate from its facts, 0.75 of its generation's lane rate times its width (`pcie_copy_bytes_per_s`): 23.6 GB/s on PCIe 4 x16, 11.8 on PCIe 3 x16. Nothing is timed on the user's machine. The staging copy's own shape (one CTA an SM) reads idle hosts at 21-23 GB/s on PCIe 4 x16 (RTX 3090, 3060, 5070 Ti, 5090) and 12.3-13.1 on PCIe 3 x16 (Quadro GV100, RTX 4070 Ti SUPER). One host is below its link: the RTX 4090's reads 12 GB/s on PCIe 4 x16, so its misses are priced about 2x too cheap (a known gap).
- **The time model holds once its misses are right.** Fed the measured misses, the joint verify's price gives the measured gain: RTX 5090, d1 at C 2, 1.906 against 1.90. At C 2 a step is about 80 % copies, so an 18 % miss error is a 19 % gain error. That is why the rules below hold a margin at load.

**Rule** (`spec::price_expert_offload`, spec/offload_price.h):
- **Measurements.** Every measurement gains its rounds' misses in the profile's seconds: its verify's 1 + drafted rows and each drafter pass.
- **Joint verify.** Its scale at C = 2-8 gains the misses of C requests. It uses R_1 as one round in plain steps; `price_joint` now averages R_1 over the sections it is priced on. Summed, a depth-1 round cost 4.7 plain steps on the RTX 4090, and the joint gain then grew with the requests.
- **Depth selection.** Each depth is weighed at the mean of its gain over 1-8 requests (`SelectOptions::load_mean`), never below its one-request gain. Gemma 4 on RTX 5090 and 4090 gains 1.09-1.11 at one request and 1.3-1.4 at eight. Judged at one request, its answer sections turned plain, and since load bounds only cap, every C ran plain (-6..-30 %).
- **Load bounds.** They keep a depth at two streams or more only at a 10 % gain (`Profile::load_min_gain`). The price errs towards the deeper verify there on every card (8-35 %).
- **Cap.** Load bounds are never deeper than the profile's own table without the offload (`Profile::load_cap`). Uncapped, the thinking section's choice alone picked its depth once the others turned plain: RTX 3090, 2:3 against 2:2.
- **Logging.** The server's start applies all of this with the cache it sizes and the measured link. It logs every choice moved, the load bounds and each depth's gain at one request and at every stream count.

**Exam** (default start, tok/s at C 1 / 2 / 4 / 8; base = master without the price; best = the fastest fixed depth 0-3, same protocol):

| Cell | Base | Best fixed depth | Law | Law vs best, % | Law vs base, % |
|---|---|---|---|---|---|
| RTX 5090, Qwen4 Q4_K_M, 8 GiB | 197 / 180 / 167 / 176 | 204 / 217 / 221 / 201 | 206 / 212 / 210 / 198 | +1 / -3 / -5 / -2 | +5 / +17 / +26 / +12 |
| RTX 5090, Qwen4 Q4_K_M, 4 GiB | 105 / 90 / 83 / 90 | 114 / 110 / 102 / 98 | 114 / 112 / 102 / 95 | +0 / +2 / +0 / -2 | +9 / +24 / +22 / +6 |
| RTX 5090, Qwen4 IQ3_XXS, 6 GiB | 266 / 257 / 268 / 265 | 275 / 303 / 329 / 324 | 281 / 292 / 322 / 310 | +2 / -3 / -2 / -4 | +6 / +14 / +20 / +17 |
| RTX 5090, Gemma 4 Q4_K_XL, 3 GiB | 82 / 71 / 72 / 87 | 84 / 72 / 73 / 88 | 84 / 72 / 72 / 86 | -1 / -0 / -1 / -1 | +1 / +1 / -0 / -1 |
| RTX 5090, Gemma 4 Q4_K_XL, 2 GiB | 61 / 55 / 58 / 74 | 62 / 56 / 58 / 72 | 62 / 55 / 58 / 73 | -2 / -0 / -0 / +1 | +0 / +0 / -0 / -1 |
| RTX 4090, Qwen4 IQ3_XXS, 6 GiB | 179 / 159 / 158 / 157 | 189 / 209 / 218 / 198 | 193 / 204 / 212 / 190 | +2 / -3 / -3 / -4 | +8 / +28 / +34 / +21 |
| RTX 4090, Qwen4 IQ3_XXS, 4 GiB | 117 / 92 / 88 / 91 | 128 / 134 / 122 / 104 | 130 / 130 / 116 / 101 | +1 / -3 / -5 / -3 | +11 / +40 / +33 / +11 |
| RTX 4090, Gemma 4 Q4_K_XL, 3 GiB | 45 / 37 / 37 / 42 | 49 / 38 / 37 / 42 | 46 / 38 / 37 / 42 | -6 / -0 / -1 / +1 | +1 / +1 / +0 / +1 |
| RTX 5070 Ti, Qwen4 Q4_K_M, 6 GiB | 126 / 115 / 114 / 115 | 132 / 134 / 135 / 131 | 133 / 130 / 133 / 126 | +1 / -3 / -2 / -4 | +6 / +13 / +17 / +10 |
| RTX 5070 Ti, Qwen4 Q4_K_M, 4 GiB | 92 / 81 / 80 / 84 | 98 / 98 / 95 / 90 | 99 / 95 / 93 / 90 | +1 / -3 / -2 / -1 | +7 / +17 / +16 / +6 |
| RTX 5070 Ti, Qwen4 IQ3_XXS, 4 GiB | 153 / 142 / 144 / 148 | 160 / 165 / 175 / 167 | 161 / 161 / 170 / 161 | +1 / -2 / -3 / -3 | +5 / +13 / +18 / +9 |
| RTX 5070 Ti, Gemma 4 IQ3_XXS, 2 GiB | 112 / 101 / 108 / 122 | 112 / 103 / 108 / 122 | 111 / 101 / 107 / 123 | -0 / -1 / -1 / +0 | -0 / +1 / -1 / +0 |
| RTX 5070 Ti, Gemma 4 IQ3_XXS, 4 GiB | 224 / 213 / 223 / 241 | 224 / 221 / 224 / 246 | 224 / 215 / 223 / 244 | -0 / -3 / -1 / -1 | +0 / +1 / +0 / +1 |
| RTX 4070 Ti SUPER, Qwen4 Q4_K_M, 4 GiB | 59 / 54 / 52 / 56 | 63 / 62 / 59 / 57 | 63 / 62 / 59 / 56 | +0 / +0 / +0 / -1 | +7 / +15 / +12 / +1 |
| RTX 4070 Ti SUPER, Qwen4 Q4_K_M, 2.5 GiB | 43 / 40 / 40 / 43 | 49 / 46 / 43 / 44 | 49 / 46 / 43 / 41 | +0 / +0 / +0 / -6 | +13 / +15 / +8 / -5 |
| RTX 4070 Ti SUPER, Gemma 4 IQ3_XXS, 2 GiB | 71 / 64 / 68 / 80 | - | 71 / 64 / 68 / 79 | - | -0 / +0 / -0 / -1 |
| RTX 3090, Qwen4 Q4_K_M, 4 GiB | 86 / 80 / 72 / 73 | 89 / 94 / 91 / 82 | 88 / 80 / 75 / 76 | -1 / -15 / -18 / -8 | +2 / -0 / +4 / +3 |
| RTX 3090, Qwen4 IQ3_XXS, 4 GiB | 139 / 137 / 136 / 131 | 146 / 153 / 161 / 155 | 139 / 138 / 135 / 130 | -5 / -10 / -16 / -16 | -0 / +1 / -1 / -0 |
| RTX 3090, Qwen4 IQ3_XXS, 3 GiB | 115 / 110 / 104 / 102 | 122 / 125 / 124 / 117 | 116 / 108 / 107 / 102 | -5 / -13 / -14 / -13 | +0 / -1 / +3 / +0 |
| RTX 3090, Gemma 4 Q4_K_XL, 3 GiB | 69 / 59 / 56 / 63 | 71 / 60 / 57 / 64 | 68 / 57 / 56 / 65 | -3 / -5 / -2 / +2 | -0 / -3 / +0 / +4 |
| RTX 3060, Qwen4 Q4_K_M, 5 GiB | 71 / 68 / 72 / 72 | 75 / 77 / 84 / 85 | 72 / 71 / 74 / 70 | -3 / -8 / -12 / -18 | +2 / +4 / +2 / -4 |
| RTX 3060, Qwen4 IQ3_XXS, 3 GiB | 82 / 81 / 87 / 89 | 83 / 89 / 97 / 97 | 81 / 82 / 87 / 92 | -2 / -8 / -11 / -6 | -1 / +1 / +0 / +3 |
| RTX 3060, Gemma 4 IQ3_XXS, 2 GiB | 75 / 72 / 77 / 88 | - | 75 / 72 / 77 / 90 | - | +0 / -0 / -1 / +3 |
| Quadro GV100, Qwen4 IQ3_XXS, 8 GiB | 94 / 126 / 152 / 157 | 100 / 128 / 157 / 162 | 95 / 128 / 152 / 156 | -6 / +1 / -3 / -4 | +0 / +1 / +0 / -0 |
| Quadro GV100, Gemma 4 Q4_K_XL, 4 GiB | 53 / 42 / 39 / 52 | 53 / 48 / 42 / 49 | 53 / 42 / 39 / 52 | -0 / -12 / -5 / +7 | -0 / -1 / +1 / +0 |

Law vs best: 92 cells, mean -3.3 %, worst -18 %. Law vs base: 100 cells, mean +5.9 %, worst -5 %.

The served protocol is the same everywhere: one server per arm, C = 1, 2, 4, 8 in turn, short chats. Base is master c84f5f944 with no price. Law is this rule at 86c65a7ef, with the link's rate from its facts; an earlier run with a start-time read probe gave the same rows within 3 % except the RTX 4090's 4 GiB cell (C 2-4, its host's gap above). The branch head was checked against the measured patch on the RTX 5070 Ti and 2080 Ti. The cells with no best ran no fixed depths.

**Open.**
- **Ampere at C 2-8.** On the RTX 3090 and 3060 the rule keeps a depth that plain decode beats by 9-16 % (Qwen4 IQ3_XXS: 3090 -10 / -16 / -16 %, 3060 -9 / -11 / -7 % at C 2 / 4 / 8). There it equals base, never worse. What was ruled out:
  - the profile without offload is right there: no offload, the default start is at the best depth at every C (3090, Qwen4 IQ3_XXS and Gemma 4);
  - the miss counts are right: d2 over plain at C 2, 2.97 measured against 3.11 priced;
  - the staging copy runs at the priced rate on the RTX 3090 (21-22 GB/s against 23.6).

  - a deep call's copy is not dearer per miss on Ampere as such: nsys at C 2 (plain against mtp:2, stage_copy per call over misses per call) gives 1.00 on the RTX 3060, 1.02 on the RTX 4090, 0.97 and 1.05 on the RTX 5070 Ti and 5090, but 1.20 on the RTX 3090, one card.

  - a section may run at 0.90 of plain decode under the price (`SelectOptions::section_floor`, the price's own margin), because the every-section veto cost one request 22 %. Measured with misses, the prose section's mtp:2 gain is 1.21-1.30; priced, it falls below plain, and the veto then drops mtp for the answers and the overall default. On real chats the mix still wins 1.27x at C 1. Tok/s at C 1/2/4/8, before and after the floor:

    | Card, cache, requests | law before | law with the floor | master | plain |
    |---|---|---|---|---|
    | RTX 3090, 6 GiB, `--no-thinking` | 141.0 / 183.2 / 206.5 / 204.6 | 183.7 / 195.7 / 204.2 / 201.5 | 180.6 / 189.1 / 194.1 / 187.8 | 142.2 / 186.7 / 210.1 / 208.1 |
    | RTX 3090, 6 GiB, thinking | 184.4 / 198.9 / 217.4 / 215.9 | 184.3 / 205.5 / 224.6 / 234.4 | 184.1 / 198.1 / 211.8 / 212.2 | 149.6 / 205.0 / 240.0 / 246.5 |
    | RTX 3060, 3 GiB, `--no-thinking` | 66.1 / 81.8 / 90.9 / 89.1 | 82.1 / 86.1 / 90.1 / 88.4 | | 66.6 / 83.5 / 91.8 / 90.5 |
    | RTX 3090, 3 GiB, `--no-thinking` | 104.5 / 114.4 / 113.5 / 103.9 | 104.5 / 115.6 / 114.5 / 104.8 | | 105.8 / 117.4 / 116.6 / 104.2 |

    No cell loses more than 2 % to the law before the floor; with the floor the law is at or above master in every measured cell.
  - the largest Ampere gaps are a section's acceptance, not the miss price. At a 3 GiB cache (RTX 3090 and 3060, UD-IQ3_XXS), the price moves the overall and answer sections to plain and keeps thinking at mtp:3, because the profile's thinking section accepts 0.76 at mtp:2 against 0.60 for answers. On the exam's chats the two accept alike (server log, token-weighted: thinking 63.8 %, answer 64.9 % at mtp:2). With `--no-thinking` the rule serves plain, equal to plain within 3 % on both cards, and the thinking requests lose 12-16 % at C 2-8, as master does (#1570, #1557).

  What is left is the section acceptance of the profile's text against the served text, a profile question (#1557), and the RTX 3090's dearer deep-call misses (priced scale 0.88 at C 2, measured 0.78).
- **Turing.** There is no round-cost row, so the offload is not priced and the load table is 2:0 (RTX 2080 Ti, Gemma 4: -14..-18 % at C 4-8, #1331), whatever this rule says. That stand's host link is degraded (2.7-3.8 GB/s), so it is left out of the fit.
- **Quadro GV100.** It serves about four lanes at once, so its C 8 cells are C 4 plus a queue.

## 122. The route policy is relative by default: a ranking fitted to timed races picks the kernel (#1610, 19-23.12, races on ten boards, held-out boards and shapes, end-to-end A/B on eight)

**Question.** The kernel of a dense projection came from the evidence walk (DECISIONS 93): the analyzer's price at T 1-8,
route tables, the dense tuner's entries, the cost model, rules. On the races of the fit the walk loses 5.6 to 15.3 % of the summed
time, by architecture, to the fastest route each race found. Can one ranking of the admitted kernels, fitted offline, decide better?

**Decision.** `--route-policy relative` is the release's selection (`kReleaseRoutePolicy`, `include/ninferno/option_enums.h`).
The admitted schedules of a decode or verify call are ordered by trees fitted to timed races
([relative kernel selection](route-regret.md#relative-kernel-selection)), and the first one takes the call. The walk of
DECISIONS 93 answers every call the ranking leaves, each with one named reason. `--route-policy evidence` is the walk
alone: deprecated, taint by name, kept until the next minor release at the least.

**What the ranking may decide is measured, not assumed.**
- Its scope (formats, widths, boards) is written by the fitter from the races and stored beside the trees. No list of
  formats, widths or boards stands in the code.
- A board without races is ranked only at the width bands where every raced board of its architecture, held out of the
  fit, beat the walk. That leaves out widths 9-16 on Ada and every Turing board but the RTX 2080 Ti.
- A change of kernel family needs a lead over the walk's route, read off races no tree of the scoring fit saw. In a round
  of several sequences the walk's ggml matrix kernel stands.

**Exam.** Summed time over the fastest route of each race, for races the scoring fit never saw:

| Held out of the scoring fit | Races | Ranking | Evidence walk |
|---|---:|---:|---:|
| projection shapes, SM75 | 16,457 | 2.9 % | 15.3 % |
| projection shapes, SM86 | 32,914 | 1.5 % | 5.6 % |
| projection shapes, SM89 | 49,371 | 2.1 % | 10.6 % |
| projection shapes, SM120 | 36,306 | 1.6 % | 5.7 % |
| every geometry of Muse-Glimmer-1.5-30B UD-Q4_K_XL | 320 | 2.1 % | 7.1 % |
| every geometry of Qwen3.8-27B UD-IQ3_XXS | 11,848 | 2.1 % | 4.5 % |
| every geometry of Qwen3.8-27B UD-Q4_K_S | 7,512 | 2.7 % | 4.8 % |
| every geometry of Qwen4-35B-A3B UD-Q4_K_M | 4,000 | 3.2 % | 43.9 % |
| every geometry of gemma-4-12b-it Q4_K_M | 2,208 | 0.9 % | 3.7 % |
| every geometry of gemma-4-26B-A4B-it UD-Q4_K_XL | 1,600 | 3.6 % | 18.9 % |
| a board never raced, RTX 3080 | 800 | 0.7 % | 5.5 % |
| a board never raced, RTX 3070 | 800 | 4.0 % | 7.3 % |
| a board never raced, RTX 4060 Ti | 800 | 1.2 % | 4.2 % |

End to end (default speculation, 200 prompts of 128 tokens, greedy, arms ev-rel-rel-ev, milliseconds a token):
Of 68 cells 44 are faster, 23 are not resolved and 1 is slower (RTX 3090, Qwen3.8-27B UD-Q4_K_S at eight streams, +1.4 %). The mean is -2.1 %, the best cell -13.0 %. The cells are in the [release notes](../release-notes/v0.1.0.md).
On the RTX 3090 at eight streams the difference of -1 to +1 % a round comes from the state of the CUDA graph, which is equally
possible under either policy.

**Quality.** Among the kernels a policy admits the ranking goes by time alone, and `--activations fast` admits kernels that keep
16-bit activations beside kernels that round them to 8 bits. At 8 tokens it takes more of the latter than the walk did. KLD
against exact activations in nats a token, top-1 agreement in brackets, over the 32,004 positions of the accuracy gate's slice
with the gate's INT8 KV and f16 state (`ninferno-perplexity --step-tokens`):

| KLD (top-1) | 8 tokens a call | 4 | 2 | The same start's prefill |
|---|---:|---:|---:|---:|
| Qwen3.5-9B Q4_K_M, RTX 4070 Ti, ranking | 0.00112 (98.80 %) | 0.00136 (98.54 %) | 0.00140 (98.49 %) | 0.00154 (98.54 %) |
| the same, evidence walk | 0.00071 (98.97 %) | 0.00129 (98.69 %) | 0.00140 (98.49 %) | 0.00154 (98.54 %) |
| Qwen3.8-27B UD-IQ3_XXS, RTX 5070 Ti, ranking | 0.00075 (98.83 %) | 0.00107 (98.62 %) | 0.00108 (98.61 %) | 0.00111 (98.70 %) |
| the same, evidence walk | 0.00061 (99.05 %) | 0.00104 (98.58 %) | 0.00099 (98.63 %) | 0.00111 (98.70 %) |

Every figure is under the KLD of the same start's prefill, and `--activations exact` is not touched. The accuracy gate (#1482)
scores its verify arm on the decode kernels now, and its two cells are rewritten.

**What would reverse it.** A served cell that loses 1 % or more against `--route-policy evidence` in the paired protocol, twice, with
the round's kernels as the cause. The remedy is a race the fit lacks and a refit, not a table row.

## 123. A projection runs under the precision its artifact records, in every form of its op (23.12, launch records, KLD and an A/B on an RTX 3090)

**Question.** An artifact records, for every input of a matrix, the activation precision its projection may use. The Q8 GDN input projection has four forms: alone, with the convolution's snapshot, with its record, and either of them for several sequences at once. The forms that project apart from the convolution called the projection by an overload that names no policy. That overload meant 16-bit activations. What the artifact allowed was dropped there, and nothing failed.

**Rule.** Every op between the model and the kernels hands the recorded policy on. No overload of a projection has a precision of its own, and a workspace query reserves what the routes of the policy take. `tools/audit/projection_policy_lint.py` reads every projection call in `src/` and fails on one that leaves its weight's policy out or names a constant. A call that has to compute in one precision stands in its list with the reason (29 calls).

**What changes in a served round.** Nothing today. From two tokens on, the Q8 shape table answers a decode or verify round, and its kernels compute 16-bit activations under either policy. Int8 belongs to a prefill, and a prefill reaches the projection through the form that always had the policy. The dropped policy was waiting for the first round or table that would read it.

**Measured.** RTX 3090, Qwen4-35B-A3B UD-Q4_K_M, whose GDN input projection is Q8_0 of 12288 x 2048. KLD against exact activations in nats a token, top-1 agreement in brackets, over the 32,004 positions of the accuracy gate's slice:

| | Before | After | Launches that differ |
|---|---:|---:|---:|
| Prefill, INT8 KV and f16 state (the gate's) | 0.016224 (94.816 %) | 0.016224 (94.816 %) | 0 of 44 |
| Prefill, INT8 KV and f32 state | 0.016396 (95.022 %) | 0.016396 (95.022 %) | 0 of 44 |
| 8 tokens a call | 0.011279 (95.722 %) | 0.011279 (95.722 %) | 0 of 134 |

The server at 1 and 8 streams records the same 3,572 launches before and after. Milliseconds a round in the order before, after, after, before: 9.370, 9.367, 9.401, 9.377 at one stream and 28.576, 28.321, 28.686, 28.395 at eight.

**What would reverse it.** Nothing reverses handing the policy on. If int8 costs a round accuracy or time, the shape's table or the recorded policy is the place to say so.

## 124. The exact profile adds in integers of one place: the same bytes at every width and cut (23.12, byte tests on three architectures, two models on seven boards)

**Question.** Under `--activations exact` a token must get the same bytes whatever call it runs in. The kernels of that
profile held it by one order of additions per problem (register MMA, `invariant_rmma`), and a kernel that keeps an order
cannot be cut freely over the SMs. The ring tile (`Family::RingMma`) cuts a weight into even shares, a tile between two
CTAs included. What arithmetic lets it?

**Decision.** `ring.exact` adds integers, whose sum has no order (`ExactSums` in `generic_ring.cuh`,
`quantize_wide_block` in `generic_ring_quantize.cuh`; `tests/ops/linear/ring_exact_reference.h` is the same on the
host):
- An activation is a 16-bit code. The scale is per 256 values: with m the largest |x| of them, S = trunc(m 2^24 / 32639)
  + 1, a whole number of 2^-24, and the code is x 2^24 / S rounded to even.
- A superblock's product c is worked out in units of 2^-6 from the exact integer sums of its codes and rounded to an
  int32 once. The output is the int64 sum of rint(c) S, turned to FP32 once.
- Two int8 columns carry a code (256 h + l), so the kernel is the int8 tile with twice the columns.
- The route is chosen once a matrix: the ring at every width where it reads the weight (every GGUF K-quant and IQ
  format, Q4_0 and Q8_0; K a multiple of 256, from 512), else the former kernels at every width.

**Bounds.** A NaN, never another number, is
- an output of a token with an |x| of 4e6 or more (S is an int32), an infinity or a NaN;
- one with a c of 2^31 or more, weights of 4 in the mean over a superblock;
- one whose largest |c| times the token's largest S times K / 256 is 2^62 or more: the int64 holds any sum below that,
  whatever the order. By 4e6 and a K of 25600 it takes weights of 0.04 in the mean, all of the activations' signs;
- one of 2^21 or more.

A lane checks two rows at once, and a call may cut K: where one row is past a bound the other may be a NaN too, and
where only a part of K is, a call gives the exact output or a NaN. On the matrices below |x| reaches 3.7e3 and the sum
2^39. The projections that read the residual stream itself (`ple_gate` of Gemma 4 E2B and E4B, `feature_projection` of
a DFlash drafter) see its largest values, 1e5 to 8e5 for the Gemma 3 models
([2503.22329](https://arxiv.org/abs/2503.22329), figure 10).

**Accuracy.** Error of an output relative to the outputs' RMS, against the FP64 product, before BF16; activations of a
run:

| 4 formats each | RMS (geometric mean) | Worst token | Outputs whose BF16 differs from the exact product's |
|---|---:|---:|---:|
| 21 matrices of Qwen 3.8 27B | 6.4e-5 | 2.3e-4 | 5.0 % |
| 18 matrices of Gemma 4 12B | 7.1e-5 | 3.2e-4 | 6.3 % |

The exact sum of the same codes gives 6.4e-5 and 7.0e-5: what is lost is lost in the codes, not in the additions. BF16
outputs carry 1.6e-3 of their own.

KLD in nats a token against the former exact kernels (BF16 activations), top-1 agreement in brackets, BF16 KV, over the
accuracy gate's slice (33,518 positions of Gemma, 32,004 of Qwen; `ninferno-perplexity`, RTX 5070 Ti):

| Model | `ring.exact` | int8, prompt | int8, 6 tokens a call | The former kernels, two generations of GPU |
|---|---:|---:|---:|---:|
| Gemma 4 12B Q4_K_M | 0.109 (91.4 %) | 0.243 (85.0 %) | 0.203 (86.5 %) | 0.098 (92.5 %) |
| Qwen 3.8 27B IQ3_XXS | 5.2e-4 (99.1 %) | 1.1e-3 (98.6 %) | 9.4e-4 (98.7 %) | 5.6e-4 (99.1 %) |

The last column is the same BF16 kernels against themselves: an RTX 3090 (Gemma) and a 4070 Ti SUPER (Qwen) against the
RTX 5070 Ti. The 16-bit ring is no further from them. Gemma's row says how two arithmetics compare, not what a user
sees: raw text is foreign to an instruction-tuned model (perplexity 257), its logits there are nearly flat, and any
rounding shows.

As a decode, FP8 KV, against the ring's own exact decode of 16 tokens a call (RTX 5090). The dialogues are 200 answers
of each model in the exact mode, its chat template around them:

| | Qwen 3.8 27B Q4_K_S, text (261,167 positions) | its dialogues (82,606) | Gemma 4 12B Q4_K_M, its dialogues (84,159) |
|---|---:|---:|---:|
| The former exact kernels, 16 tokens a call | 8.6e-4 (98.83 %) | 7.0e-4 (99.25 %) | 5.4e-3 (98.47 %) |
| The int8 ring, 16 tokens | 1.39e-3 (98.48 %) | 1.13e-3 (99.05 %) | 5.1e-3 (98.17 %) |
| The former default, 16 tokens | 1.26e-3 (98.53 %) | 1.12e-3 (99.04 %) | 4.3e-3 (98.43 %) |
| The int8 ring, 6 tokens | 1.48e-3 (98.47 %) | 1.14e-3 (99.06 %) | 5.4e-3 (98.19 %) |
| The former default, 6 tokens | | 9.5e-4 (99.15 %) | 3.6e-3 (98.52 %) |

The former default kept 16 bits in more of its calls, half the weights of Gemma at 6 tokens. All of it is small beside
the weights' own four bits: Q4_K_M against Q8_0 is 6.5e-2 (92.83 %) on the same dialogues, int8 against exact
activations on Q8_0 3.5e-3 (98.61 %) (RTX 5070 Ti).

**The same bytes on whole models.** Log-probabilities of the top 64 tokens, bit for bit:
- Gemma 4 12B Q4_K_M, a prompt of 1,983 tokens in calls of 1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64 and 100 tokens against
  its prefill (RTX 5090, RTX 3060); the slice in calls of 6 and 12 tokens and in chunks of 256 (RTX 5070 Ti).
- Qwen 3.8 27B IQ3_XXS, a prompt of 2,002 tokens in the same calls (RTX 4070 Ti SUPER).
- One request and eight at once: 2,560 of 2,560 tokens (RTX 5070 Ti, RTX 4060 Ti); the texts are the same with
  speculation.
- The slice on an RTX 3060, a 3090, a 4060 Ti and a 4070 Ti, and on an RTX 5070 Ti and a 5090.

Those two groups of boards differ from each other, and not by the ring. The attention multiplies BF16 matrices, and the
hardware of sm_120 rounds that product otherwise than sm_86 and sm_89 (PTX leaves the order of its additions and their
rounding unspecified). Of 1,048,576 random products (16 terms an output, exponents over 2^8) 23.5 % differ between an
RTX 3060 and an RTX 5070 Ti, by one unit in the last place as a rule. FMA, division, reciprocal, exp2, log2, sin, exp
and tanh agree on an RTX 3060, 3090, 4070 Ti, 5070 Ti and 5090.

**Price.** Time of a round's matrices against the int8 ring, %, Gemma 4 12B / Qwen 3.8 27B in Q4_K_M:

| Board | 1 token | 6 | 12 | 24 | 32 |
|---|---:|---:|---:|---:|---:|
| RTX 3060 | -0.5 / -0.9 | +1.6 / +1.1 | +5.7 / +5.0 | +19.3 / +19.3 | +37.8 / +44.9 |
| RTX 3090 | -1.3 / -1.1 | +2.4 / +2.1 | +7.6 / +8.9 | +14.5 / +14.5 | +33.9 / +38.8 |
| RTX 4060 Ti | -0.2 / -0.2 | +0.3 / +0.4 | -0.4 / +0.1 | +2.8 / +5.5 | +3.3 / +8.1 |
| RTX 4070 Ti | -0.2 / -0.3 | +0.4 / +0.4 | -0.4 / +1.6 | +9.3 / +11.0 | +9.5 / +15.2 |
| RTX 4070 Ti SUPER | -0.6 / -0.7 | +0.6 / +0.5 | 0.0 / +1.1 | +8.6 / +13.4 | +11.6 / +16.3 |
| RTX 4090 | -0.6 / -0.6 | +0.7 / +0.7 | +0.3 / 0.0 | +9.1 / +12.4 | +9.1 / +10.1 |
| RTX 5070 Ti | -0.6 / -0.3 | +0.6 / +0.7 | +1.3 / +2.1 | +8.2 / +5.7 | +16.8 / +18.2 |
| RTX 5090 | -1.6 / -1.4 | 0.0 / +0.3 | +1.2 / +3.3 | +7.4 / +6.5 | +12.0 / +13.3 |

Against the former exact kernels, three formats and five matrices from 1024x5120 to 17408x5120, summed time of a call:

| Board | 1 token | 6 | 8 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3060 | -14.8 % | -8.5 % | -10.0 % | -60.9 % | -53.0 % | -52.9 % | -50.2 % |
| RTX 4070 Ti | -6.7 % | -8.6 % | -9.2 % | -40.5 % | -39.1 % | -39.5 % | -38.3 % |
| RTX 5070 Ti | -9.4 % | -8.1 % | -9.3 % | -54.2 % | -59.6 % | -57.2 % | -55.7 % |

**What the matrices do not show.** In this profile Gemma 4's attention ran the prefill kernel at every width, one CTA a
KV head, so that a token's keys are folded in one order: 65 us a layer on an RTX 5090 at 1,000 to 2,000 keys, against 13
us for the decode kernel and its combine. A plain step of Gemma 4 12B was 28 % slower than under `fast` there, 18 % on
the RTX 5070 Ti and 13 % on the RTX 3060. DECISIONS 130 shares a head's keys in the same order. Qwen's attention cuts
its keys at absolute places and folds the parts in one order, and its plain step costs 8 % (RTX 5070 Ti).

**Tried first.** Two int32 words an output, their unit taken from the token's largest scale. As accurate, and slower:
the unit needs the whole token before the first product, so a quantizer had to run before every tile and K had a limit.
The int64 law lets a tile quantize what it multiplies, and lets shares add to one word in memory. Against that first
form a round is 0.1 to 11.2 % faster over T = 1, 6, 12, 24, 32 on eight boards, and slower in two of the 80 cells (RTX
4060 Ti +0.2 %, RTX 4070 Ti +1.4 %, both Qwen at 32 tokens).

**Not taken: a second int8 plane in the default profile.** Much of what int8 activations lose sits in the few blocks of
32 whose largest value dwarfs the rest: a tenth of the blocks holds 88 and 90 % of the error's energy at the inputs of
Qwen's attention and GDN, 52 to 78 % at the other matrices of both models. Such a block could carry 16-bit codes and the
tile a second MMA for it. On an RTX 5090 at 16 tokens, over seven matrices with their own activations, that tile took 25
to 35 % more time than the int8 one, in every case more than the exact one, for 12 to 67 % less error. The answers have
little to gain by it (the KLD table above).

**The form is the architecture's, the bytes are not.** Which tile takes a width, whether it quantizes its own activation
and how many CTAs an SM runs (`RingExactForm`, `ring_running_ctas`) follow the board. `ninferno_linear_ring_exact_test`
compares every format, width, epilogue and random cut with the host, byte for byte, on sm_86, sm_89 and sm_120, and
holds one number of the arithmetic's own values: a change of the law fails it.

**What would reverse it.** An activation past the limit in a served model (its answers turn to NaN), or a kernel of FP32
sums that keeps one order at the ring's speed.

## 125. The ranking is fitted to calls timed as a round runs them, and a start duels its first few (#1610, 22-23.12, races on eight boards, recorded rounds of four models, boards held out one at a time)

**Question.** The ranking of DECISIONS 122 was fitted to rows of one kernel's launches: its code and constants stay in the
caches, while a round runs a kernel once and then thirty others. A board outside the fit lost up to 7.8 % of a round's
dense time. The NVFP4 checkpoints people download were not ranked at all.

**Decision.**
- *The races are timed as a round runs a call* ([protocol](route-regret.md#a-launch-as-a-round-runs-it)): behind as many
  other bytes as the L2 holds, other kernels' code, and the kernel that writes the call's activations. The archives of
  `rounds/` replace the earlier times of the calls they hold.
- *The shapes of the published checkpoints are raced*: NVFP4, FP8, AWQ and GPTQ, MXFP4 and Q4_G64 had made-up shapes
  alone. A call whose checkpoint admits 4-bit activations (`AllowA4`) is ranked as one of 8-bit activations where no
  4-bit kernel can take it. The evidence walk served all of those.
- *Two inputs count the pieces of weight the CTAs read at once*: for a bank of the video memory, and by the CTAs an SM
  holds. The four inputs that named the board (its SMs, bandwidth, clock and L2) are out.
- *A start times what the ranking leaves close* ([the duel](route-regret.md#the-duel)), on its own board and weights,
  once: `--start-timing`, on by default, three seconds at most.

**Exam.** The loss of a round's dense time to the best routes, in %: four models at one and eight streams, without the
calls a rule gives to the ring tile. The mean of seven boards from the RTX 3060 to the 5090 (the worst board):

| Kernels from | Board in the fit | Board held out of it | RTX 2080 Ti, in | RTX 2080 Ti, out |
|---|---:|---:|---:|---:|
| the evidence walk | 5.48 (9.41) | 5.48 (9.41) | 5.21 | 5.21 |
| the fit of DECISIONS 122 | 0.47 (1.01) | 3.38 (7.83) | 0.43 | 4.34 |
| this fit | 0.31 (0.78) | 2.20 (7.90) | 0.11 | 4.53 |
| this fit and the duels of a start | 0.20 (0.42) | 1.17 (2.85) | 0.06 | 1.09 |

The published NVFP4 checkpoints of Gemma 4 12B and Qwen3.8-27B, calls of 6 to 16 tokens: the walk lost 14 to 35 % on an
RTX 4090 and up to 15 % on an RTX 5090, this fit 0.9 and 0.6 % at most. On another set of timings of the two models, rows
of one kernel's launches that no fit saw, the RTX 4090 loses 1.2 % at most, and the RTX 5090 0.3 % on Gemma and 3.7 % on
Qwen, all of it in a shape timed there as a store (5120 x 17408), which the model runs as an add.
Over all formats a held-out board loses 1.9 % of the summed time of its races (the worst 2.3 %), and lost 2.5 % (3.6 %).
On the three boards of the stored replay, whose times are rows of one kernel, the fit is 0.1 to 0.2 points behind the one
before it.

**What was tried and left out.**
- A price that charges the code outside the K loop less past a CTA's first round. It is nearer to 40,928 launches, and a
  held-out board lost 1.41 % with the duels either way.
- The fit without the calls the ring tile's rule takes: 2.59 % on a held-out board against 2.47 %.

**What would reverse it.** First starts that take more than three seconds longer, or a served cell that loses 1 % or more
to `--start-timing off`, twice, in the paired protocol.

## 126. The ring tile takes the verify calls from five tokens, and a round is priced at the kernels its dispatch takes (23.12, races on eight boards, rounds of eight cards)

**Question.** The tile's arithmetic is DECISIONS 124, its kernel and races are proposal AM. Which calls does a server that computes on int8 activations give it, and what does the speculation's price say of a round that runs on it?

**Rule.**

- From five tokens on the tile takes the K-quants and the codebook formats (`ring_verify`). To eight tokens the board's own duel can take the call back.
- At two to four tokens a call keeps its ranked route, and the tile is one more candidate of the duel. The schedule is the one the call would run.
- Past eight rows a round's linears are priced at the route the dispatch takes and at the activations each matrix keeps: its recorded policy under the server's mode. The output head is recorded at BF16 in every artifact, so past 32 rows it leaves the tile under `--activations fast` too.

**Measured, two to four tokens.** The summed time of a model's calls on the tile against the ranked routes, percent at 2 / 3 / 4 tokens:

| | Gemma 4 12B Q4_K_M | Qwen3.8 27B UD-Q4_K_S |
|---|---|---|
| RTX 3060 | -1.5 / -2.8 / -2.8 | +3.5 / -1.4 / -5.6 |
| RTX 4070 Ti SUPER | -1.0 / -2.2 / -1.6 | +1.3 / 0.0 / +0.9 |
| RTX 5070 Ti | -1.7 / -2.0 / -1.9 | -1.2 / -1.8 / -2.2 |
| RTX 5090 | -0.7 / -4.3 / -1.0 | +1.2 / -1.5 / +1.1 |

The sign changes with the board and the format: no rule takes these widths, and a duel may.

**Measured, served.** RTX 4070 Ti SUPER, Gemma 4 12B Q4_K_M, eight streams at depth 5, 200 requests of 256 tokens:

| | tok/s | ms a round | drafts accepted |
|---|---:|---:|---:|
| the engine before the tile | 697.0 | 31.46 | 0.3843 |
| the tile, `--activations fast` | 830.3 | 26.35 | 0.3853 |
| the tile, `--activations exact` | 535.5 | 41.60 | 0.3852 |

**Measured, the price.** Against the rounds a start times itself (`tests/fixtures/spec_load/start_rounds.json`: Gemma 4 12B on eight cards and Qwen3.8 27B on the RTX 3090, 4090 and 5090, two to eight streams, depths 2 to 5, both modes, 140 cells). A cell's loss is the throughput its first depth forgoes against the fastest:

| | mean loss | worst | cells over 3 % |
|---|---:|---:|---:|
| the former price | 1.81 % | 14.5 % | 33 |
| this one | 0.23 % | 4.4 % | 5 |

- The five are all of the exact mode, whose price is off in two places. The tile's law of 16-bit activations is up to 21 % off at 48 columns (a round's matrices at 24 tokens: Gemma's on the RTX 5070 Ti +15 %, Qwen's +21, on the RTX 4070 Ti -10 and -11). What those activations add beside the tile is not priced: the norms of Qwen's recurrent layers leave their fused kernel, and the two 48-row projections of each run alone, 96 calls of 8.8 us in a round of 18 rows on the RTX 5090. The round takes 1.4 ms more than under int8, by the price 0.2.
- On the 28 cells timed after the price was set (Qwen3.8 27B on the RTX 3090, 4090, 4060 Ti and 4070 Ti SUPER, int8) the mean loss is 0.39 % and the worst 4.3 %: UD-IQ3_XXS on the RTX 4070 Ti SUPER at two streams, whose round at depth 5 is priced 8 % low, at depth 3 2 %.
- A draft pass reads the output head at the rows of the artifact's proposal head, and so do these prices (Qwen's is 90,112 rows, 36 % of the head; the RTX 4090's artifact has none). With the whole head a draft step of Qwen on the RTX 3090 is priced at 1.6 times its time.
- The tile is priced at the forms of the board's architecture, whichever build asks. A build of one architecture priced the others' 16-bit tiles by its own forms, up to 13 % off, and its answers about another board were not that board's.

**What would reverse it.** A served cell that loses 1 % or more against the engine without the tile, twice, with the round's linears as the cause. For the price: a card or a model whose loss is above these.

## 127. Side drafts: a round's free columns hold the drafter's next choices (23.12, rounds recorded on three models, servers on six boards)

**Question.** On the ring tile a verify of sixteen columns takes the linears 2 to 6 % longer than one of six. A deeper chain does
not use the room: at five drafts Gemma 4 12B breaks its chain in 79 % of its rounds, and what stands after the break is lost. What
should the free columns verify?

**Measured first.** Where the chain breaks, the target's token is the drafter's second choice for that place in 33 to 40 % of the
cases, its third in 13 to 17 %, its fourth in 7 %. The share of the breaks that the likeliest such choices hold, in %, by their
number:

| Model and drafts a round (its breaks) | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gemma 4 12B Q4_K_M, assistant, 5 (0.79) | 19.8 | 32.8 | 40.0 | 46.6 | 52.4 | 55.5 | 57.0 | 59.3 | 61.4 | 63.0 |
| Qwen3.8 27B UD-Q4_K_S, MTP head, 5 (0.86) | 19.9 | 30.6 | 37.3 | 42.4 | 46.2 | 49.7 | 52.5 | 54.7 | 56.6 | 58.0 |
| the same, 3 (0.68) | 24.1 | 36.5 | 44.1 | 49.1 | 53.6 | 56.8 | 59.5 | 62.1 | 64.1 | 65.5 |
| Qwen4-35B-A3B, MTP head, 3 (0.75) | 18.7 | 28.2 | 34.5 | 38.9 | 42.8 | 45.1 | 47.4 | 49.9 | 51.4 | 52.7 |

**Decision.**

- An MTP round of Gemma 4 verifies side drafts beside its chain ([the round](gemma4-model.md#side-drafts)).
- `--side-drafts auto` takes, for every depth and number of rows, the count whose rounds take the least time over the sections the
  pair was measured on (`spec::priced_side_drafts`): the tokens of a section's round and its breaks from the profile, the first row
  above, the round from its price.
- A further column costs what the linears take more on the routes the dispatch gives both widths, as launches of a graph, and the
  share of a row's rest of DECISIONS 126 (`spec::verify_columns_cost`).
- A mixture of experts takes none: a further column decodes experts of its own, and the facts price their bytes and not that work.

**Measured.** Gemma 4 12B Q4_K_M, five drafts, greedy, 20 requests a stream of 128 tokens: tok/s and ms a round by the number of
side drafts, the arms in the order given and back.

| Board | Streams | none | 2 | 5 | 10 |
|---|---:|---:|---:|---:|---:|
| RTX 5090 | 1 | 428.9, 6.74 | **468.1**, 6.79 | 455.1, 7.16 | 462.2, 7.25 |
| RTX 5090 | 2 | 655.8, 7.69 | 701.6, 7.73 | **714.0**, 8.07 | 684.2, 8.63 |
| RTX 4090 | 1 | 258.1, 11.00 | 277.2, 11.05 | 282.2, 11.43 | **287.5**, 11.52 |
| RTX 4070 Ti SUPER | 1 | 178.2, 15.76 | 191.0, 15.91 | 196.5, 16.34 | **202.7**, 16.37 |
| RTX 4070 Ti SUPER | 2 | 292.9, 17.67 | 307.3, 18.03 | 311.6, 18.83 | **313.3**, 19.09 |
| RTX 5070 Ti | 1 | 238.6, 11.98 | 257.4, 12.04 | 255.2, 12.62 | **260.3**, 12.77 |
| RTX 5070 Ti | 2 | 371.1, 13.72 | 399.6, 13.87 | **408.9**, 14.29 | 398.4, 15.07 |
| RTX 5070 Ti | 4 | 616.2, 16.52 | **632.3**, 17.36 | 591.1, 19.66 | 537.5, 22.43 |
| RTX 3090 | 1 | 217.1, 13.02 | 231.2, 13.18 | 231.2, 13.78 | **235.4**, 14.02 |
| RTX 2080 Ti | 1 | 128.2, 22.04 | **133.2**, 22.73 | 106.5, 30.95 | 105.7, 31.66 |
| RTX 2080 Ti | 2 | 159.8, 33.13 | **171.1**, 33.96 | 146.6, 41.06 | 145.6, 42.50 |
| RTX 2080 Ti | 4 | 226.2, 46.10 | **236.1**, 47.86 | 191.1, 63.02 | 186.4, 67.60 |

The price said +0.4, +3.7 and +4.7 % for one stream on the RTX 4090, and the rounds took +0.4, +3.9 and +4.7. Of the twelve
cells `auto` loses 0.7 % to the fastest count on the mean. The most is 2.3 %, at two streams on the RTX 5070 Ti: five side
drafts are priced at +7.9 % there and took +4.2, so it stops at two.

What a side draft is worth on a server: 200 chats of 192 tokens each on an RTX 2080 Ti, an RTX 4070 Ti SUPER and a Quadro GV100, by
the server's own counters. The likeliest 2, 3, 5 and 10 mend 31, 38, 48 and 60 % of the breaks, and a mended round brings 1.07 tokens,
not one: the next round starts past the place the drafter got wrong. Together that is 0.32, 0.42, 0.51 and 0.66 tokens for a round
that breaks, the first row of the table above within 0.03.

Default starts with `--side-drafts auto` against `off`, chats of 256 tokens, the arms in the order off, auto, auto, off: tok/s gained in %,
by the number of requests at once.

| Board | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| RTX 5090 | +10.2 | +6.2 | +2.2 | +1.0 |
| RTX 4090 | +13.0 | +12.8 | +6.0 | +0.2 |
| RTX 4070 Ti SUPER | +11.8 | +8.3 | +3.7 | +0.1 |
| RTX 5070 Ti | +8.6 | +8.3 | +1.9 | +0.2 |
| RTX 3090 | +8.2 | +3.8 | +0.6 | 0.0 |
| RTX 2080 Ti | +5.8 | +5.2 | +3.4 | +0.2 |

At eight no start has side drafts: that column is the scatter. On the RTX 5090 two equal starts lie up to 3.5 % apart at four and eight, so
its +2.2 there is not a gain shown.

Gemma 4 26B-A4B UD-Q4_K_XL, tok/s. Priced by the bytes of its experts it took one side draft, and default starts lost by it. An RTX
3090 starts with three drafts for one request and went from 314 to 276: a verify of five rows instead of four moves the layers to
other kernels (R8 to the register MMA, 63 to 89 us a layer, and the experts' plan to a launch of its own, 13 us), 1.7 ms of an 8.6 ms
round priced at +4.7 %. An RTX 5090 starts with five: 595 against 592, and 865 against 862 for two requests, its round 7 % longer where
the price said 3.4. At five drafts on the RTX 3090 one side draft gained 1.4 and 0.7 % and two 2.6 and 1.4, so there is little to win
until a column's experts have a price.

**Rejected.**

- A deeper chain in the same columns. Replayed on 3,636 recorded rounds the best fixed chain is six drafts, and six with five side
  drafts yield 9.1 % more.
- A count that fills a tile of eight columns: the price finds it where it pays.
- One round for all sections. Most of the time and of the breaks are the hard text's (prose 2.4 tokens a round and 0.92 breaks, code
  5.1 and 0.29), so the pooled round says two side drafts save 5.3 %, the sections 8.3 %, and chats took 8.6 to 9.7 %.
- The probabilities as the drafter gives them. A draft it gives 0.85 holds in 48 % of the rounds that reach it. Weighing each draft
  before a place with the cube of its probability mends one to two and a half more breaks in a hundred.

**What would reverse it.** A served cell that loses 1 % or more against `--side-drafts off`, twice, in the paired protocol. The remedy
is the round's price, not a count in a table.

## 129. One prefill call runs over the execution boundaries and over two captures of a turn (23.12, byte tests of three families, first tokens on five cards, load on one)

**Question.** A prefill call ended at every execution boundary of the chat template and at every point the context cache captures. Each such end was a whole read of the weights for a few tokens (DECISIONS 62, "Open" 2). A lone request of 21 tokens read a Gemma 4 12B three times, a turn of a conversation four to five times, a cold conversation of 24 messages about fifty times. What does the engine need so that one call reads them once, and a restored state still continues to the same bytes?

**Rule.**

- A call runs over all execution boundaries of a prompt. The recurrence of a Gated DeltaNet starts its scan anew at each of them (`cut_prefill_parts`), as the calls that ended there did, so a state restored at a boundary meets the same scan.
- It also runs over up to `kPassedCaptures` = 2 captures of a turn when no more than `kPassedColumns` = 255 columns lie past the first. The widest chunk still bounds it.
- The sequence then stands at each stop in turn while the cache captures it. What was computed past the stop waits beside it (`PrefillAhead`): the hidden row, the recurrent and convolution states of each stop, a DFlash drafter's features. The KV pages past the frontier stay the writer's: a snapshot shares the pages before it and leaves the later ones alone.
- One lane at a time is ahead. Another lane that reaches a capture meanwhile ends its call there, as before.
- What is left of a prompt for its last call can be 1 to 16 tokens. Such a call takes its routes as one of 17 (`prefill_route_tokens`), so that its tokens are computed as in the wide call that would have held them; its workspace is that of its own width. A few kernels keep the narrow call, for they compute it at 16 bits and faster: Qwen's attention but over INT8 keys, the Gated DeltaNet's norm and control (until DECISIONS 152), the router of a fused NVFP4 MoE, and those 16-bit kernels of registered shapes that choose their split of K by the width. The head's one column and the drafts a prompt starts run on decode's kernels.
- The same in every activation mode. Under `exact` a restored state continues to the bytes of a cold prefill. Under `fast` a token's bytes may depend on the size of the call that carries it, and a prompt read in one call and one resumed from the cache are now more often calls of different sizes: the answer may differ in its last bits, as the reference has always said of this mode.
- A family states whether its calls join (`models::family_joins_prefill`): Qwen 3.5 and later, the dense decoders and Gemma 4. Qwen4 does not (its n-gram and indexer states would have to be left twice), nor do Nemotron-H and Inkling 2, whose recurrent states run in one piece a call. Only these have tail calls in a plan (`prompt_tail_calls`).

**What it costs.** Two spare recurrent slots a program: 157 MB on Qwen3.8 27B, 48 MB on Qwen3.5 9B, none on Gemma and the dense decoders. The 27B's UD-IQ3_XXS on 16 GB plans 142,912 tokens of context instead of 149,248 at one stream.

**Measured, one request at a time.** Milliseconds to the first token, `--activations exact`; the answers of both engines were the same bytes, 37 of 37:

| | the engine before | one capture passed | two passed |
|---|---:|---:|---:|
| RTX 4060 Ti, Gemma 4 12B Q4_K_M: a prompt of 21 tokens | 117.6 | 40.5 | 40.3 |
| the next turn of a conversation | 168.7 | 99.1 | 80.4 |
| a cold conversation of 24 messages | 794 | 393 | 380 |
| eight requests at once | 159 | 85.7 | 84.1 |
| a prompt of some thousand tokens | 443 | 378 | 373 |

RTX 4070 Ti, one capture passed: Gemma 73.6 to 27.4, 105.0 to 61.3 and 486 to 236 in the first three rows, Qwen3.5 9B Q4_K_M 44.2 to 24.1, 67.1 to 47.7 and 338 to 175.

The master of 24.12 against this change, the mean of each kind of prompt, no drafter. Under `exact` the answers were the same bytes again, 37 of 37 on every board:

| | RTX 3090, Gemma 4 12B | RTX 4070 Ti SUPER, the same | RTX 5090, the same | RTX 4070 Ti SUPER, Qwen3.5 9B |
|---|---:|---:|---:|---:|
| `fast`: a prompt of 21 to 32 tokens | 55.0 to 28.3 | 60.2 to 24.6 | 27.5 to 12.5 | 36.3 to 21.4 |
| the next turn of a conversation | 72.1 to 38.9 | 76.5 to 32.3 | 36.0 to 17.3 | 49.3 to 27.1 |
| a cold conversation of 12 to 24 messages | 372 to 134 | 368 to 109 | 175 to 49.8 | 287 to 80.4 |
| eight requests at once | 63.1 to 36.9 | 75.8 to 39.1 | 33.1 to 17.8 | 42.2 to 31.4 |
| a prompt of 68 to 1 513 tokens | 157 to 130 | 141 to 107 | 63.6 to 49.2 | 87.4 to 72.1 |
| `exact`: a prompt of 21 to 32 tokens | 50.0 to 20.2 | 55.0 to 19.4 | 24.9 to 9.6 | 31.9 to 15.8 |
| the next turn of a conversation | 75.9 to 43.3 | 80.8 to 38.6 | 36.9 to 18.3 | 51.3 to 30.9 |
| a cold conversation of 12 to 24 messages | 391 to 219 | 384 to 190 | 169 to 77.9 | 262 to 136 |
| eight requests at once | 59.1 to 29.7 | 68.3 to 34.0 | 30.0 to 15.0 | 41.7 to 26.2 |
| a prompt of 68 to 1 513 tokens | 244 to 215 | 220 to 187 | 91.9 to 77.6 | 141 to 127 |

**Measured, under load.** RTX 4070 Ti, Gemma 4 12B Q4_K_M, the paired protocol of DECISIONS 122, tok/s before and after:

| streams | `--activations fast` | `--activations exact` |
|---|---:|---:|
| 1 | 141.6 to 147.0, +3.8 % | 138.8 to 143.6, +3.5 % |
| 2 | 225.8 to 245.6, +8.8 % | 224.7 to 240.5, +7.0 % |
| 4 | 387.2 to 436.5, +12.7 % | 355.3 to 398.8, +12.2 % |
| 8 | 581.9 to 733.7, +26.1 % | 512.1 to 623.0, +21.7 % |

The gain grows with the streams because a prefill call stops every stream that decodes.

**Not taken.** Anchoring the reuse point at the first capture instead of keeping two: a restored state has to stand at a boundary the template's rewrite can reach, and the first capture of a turn need not be one.

**What it cost to find.** A plan and its workspace query have to widen a narrow call alike. Where one did and the other did not, the call ran a slower kernel with other bytes (Q6_K and NVFP4 on Volta) or threw (NVFP4 34816x5120). `ninferno_prefill_narrow_calls_test` runs every format, the gate and up of two weights, eighteen registered shapes and the fused input projections in the workspace of the call's exact width.

**What would reverse it.** A prompt whose restored continuation differs from its cold prefill under `--activations exact`, or a served cell that loses 1 % or more, twice.

## 130. The exact profile's decode attention of Gemma 4 shares a head's keys and keeps the order of its additions (24.12, byte tests on five architectures, layers, steps and served rounds on four boards)

**Question.** Under `--activations exact` a decode step of Gemma 4 ran its attention in the prefill kernel, one CTA a KV
head (DECISIONS 124): on an RTX 5090 about 3.1 of the 7.9 ms of a plain step. Which of its orders do the bytes need?

**Two.** A key tile's weights are taken against the largest score of the tiles before it, and the value sums are FP32
additions, a tile after another. The scores themselves need none.

**Decision.** A call of 1 to 16 tokens runs two kernels (`gemma4/narrow.cuh`), whose bytes are the prefill kernel's:

- `gemma4_weigh_kernel`: a warp a key tile. CTAs take their units by a ticket and leave one another their tiles' largest
  scores as signals; with those of the tiles before its own a warp has the base of its weights. A unit waits only for
  units of smaller tickets, which have begun, so the wait ends whatever else holds the board.
- `gemma4_stream_kernel`: the value sums stay a chain, one of eight head dims a warp. A key tile is two MMAs of it, and
  helper warps keep the next tiles' values and weights in shared memory. From sm_90 on it starts under the first kernel
  and waits before it reads what that one writes.
- The signals and the ticket are the arena page's (DECISIONS 124); a call leaves them as it found them. Without the room
  for its weights in the workspace a call runs the prefill kernel. So do boards below sm_80, whose builds have no
  `cp.async`, and calls of one request in the decode graph of up to 128 keys, where two launches cost more than one CTA
  a KV head takes.
- The rows of a call share row tiles from the call's first token on. Only where a sliding window has filled do its key
  tiles move with the prefill kernel's row blocks, 32 rows on the grid of positions, and a call across two of them takes
  a row tile more.

**Measured, a layer.** BF16 rows in buffers larger than the L2, us, the prefill kernel and the two:

| Board | Layer, keys | 1 token | 6 tokens | 6 tokens of 4 requests |
|---|---|---:|---:|---:|
| RTX 5090 | sliding, 1,000 | 48.3 / 11.9 | 48.5 / 12.6 | 194 / 28.0 |
| | full, 1,500 | 117 / 11.6 | 118 / 13.1 | 472 / 41.0 |
| | full, 14,000 | 1074 / 47.6 | 1077 / 85.5 | 4307 / 328 |
| RTX 4070 Ti SUPER | sliding, 1,000 | 62.2 / 19.0 | 59.4 / 19.0 | 238 / 61.0 |
| RTX 3060 | sliding, 1,000 | 84.0 / 45.3 | 84.2 / 46.3 | 337 / 152 |
| | full, 1,500 | 206 / 21.9 | 207 / 87 | 828 / 300 |
| | full, 14,000 | 1894 / 152 | 1893 / 688 | 7572 / 2720 |

**Measured, a step.** Gemma 4 12B Q4_K_M, RTX 5090, tokens a second over 14,337 positions of its dialogues, the same
logits before and after:

| Tokens a step | Before | After | `fast` |
|---|---:|---:|---:|
| 1 | 125.8 | 180.5 | 188 |
| 6 | 587 | 842 | 905 |
| 16 | 1229 | 1536 | 1803 |

**Measured, served.** `ninferno-serve --activations exact` with the model's drafter, answers of 128 tokens, ms a round,
before and after, two starts of each in turns (with prompts of 2,000 tokens a round also carries the prefill of others):

| Board | Prompts | 1 request | 4 | 8 |
|---|---|---:|---:|---:|
| RTX 5090 | short | 7.15 / 7.14 | 10.65 / 9.46 | 13.68 / 11.21 |
| | 2,000 tokens | 11.82 / 7.45 | 46.9 / 30.3 | 81.6 / 53.2 |
| RTX 4090 | short | 11.22 / 11.21 | 15.63 / 14.37 | 19.67 / 16.94 |
| | 2,000 tokens | 16.62 / 11.84 | 54.0 / 35.9 | 98.0 / 62.8 |
| RTX 4070 Ti | short | 20.52 / 20.50 | 27.80 / 26.78 | |
| RTX 3060 | short | 29.79 / 29.81 | 44.12 / 43.68 | 49.38 / 48.46 |
| | 2,000 tokens | 37.21 / 33.00 | 115.6 / 101.0 | 97.0 / 78.7 |

**What was wrong on the way.**

- The forecast for the one CTA was that it waits for keys and values to load. It waits for its own MMAs: with everything
  in the L2 the layer was under 2 % faster.
- Rows tiled on the grid of positions, as the prefill kernel tiles them, put a call of six tokens into two row tiles
  three times out of eight and cost it up to 40 % of the layer. The rows of an MMA do not touch one another, so the grid
  is needed for the keys alone.
- Integer divisions (a unit's chunk, head and row tile, a slot of the KV ring) took 2 us of a layer on the RTX 3060, a
  sixth of it at short contexts. Shifts and one reciprocal took their place.
- The bench put the two kernels 5 us a layer behind the one at 40 keys on the RTX 3060 and level at 150: half a percent
  of a chat's first rounds. Served chats lost 1.3 % over whole answers there, 0.5 on the RTX 4070 Ti and 0.7 on the RTX
  5090. Hence the rule for 128 keys, which gives all three back.
- The device pass of a build alone knows whether the kernels are compiled: its host pass launched them on Turing and
  Volta, where they are not. The device's features decide now, and the operation's tests run on both.

**What would reverse it.** FP32 sums that need no order, or a kernel whose one chain outruns a share of the board.

## 131. A token's rows share the blocks the SMs hold, not one from 32 tokens on; on Ada an int8 ring tile reads its short rows two at a time, and one alone on its SM copies past L1 (24.12, one kernel's times on eight boards, rounds of eight boards)

**Question.** A round grew by more than its tokens in two places. From 30 to 36 tokens Gemma 4's preparation of the queries, keys and values took up to 2.5 times as long (31B on an RTX 5090), 0.1 ms of a 12B round on an RTX 5070 Ti. From 36 to 42 tokens a round of Gemma 4 31B on an RTX 4090 took 11 % longer, though its weight is read once at either width.

**The preparation.** `gemma4_qkv_prepare` and `dense_qkv_prepare` gave a token one block from 32 tokens on, whatever the board. The block's eight warps then work through 12 to 64 rows, while an RTX 5090 has 134 of its 170 SMs idle at 36 tokens. Now a token's rows share as many blocks as the SMs hold at once, three each by the 72 to 80 registers of Gemma's kernels (`qkv_blocks_a_token`). What a call loses against the best count of blocks, in the mean over Gemma 4's shapes and heads of 64 and 128, and at worst:

| Tokens | One block from 32 on | Three an SM |
|---|---:|---:|
| 1 to 24 | 0.6 % (30) | 0.1 % (8) |
| 30 to 64 | 38 % (157) | 1.6 % (28) |
| 96 and 128 | 17 % (88) | 4.7 % (32) |
| 256 to 1024 | 3.6 % (41) | 3.6 % (41) |

Eight boards, RTX 3060 to RTX 5090. Two an SM lose 7.8 % at 30 to 64 tokens, four 3.5, a warp a row at every width 5.4. The heads of 64 and 128 have 64 registers and an SM holds four of their blocks: with four they lose 1.4 %, with three 3.9, some 0.1 us of a call. A prefill chunk of 512 tokens keeps its one block a token. Qwen's own preparation has no such step.

**The tile.** To 40 columns a unit of Q4_K is a pair of superblocks, 288 bytes of a row in one read. At 48 a block's shared memory does not hold the pair, its rows are split, and a read is 144 bytes. An RTX 4070 Ti's round of Gemma 4 12B spends 12.7 ms on its 168 Q4_K tiles at 32 columns, 13.1 at 40 and 14.7 at 48.

- *Two units a read, int8 on Ada.* Where a unit of an int8 tile reads less than 256 bytes of a row (`kRingRowRead`) and the read takes longer than its warps' instructions, every other unit asks the L2 for the next one's weight with its own (`ring_reads_ahead`, by the board's bandwidth and SM clock). It is a prefetch and can change no byte. The 168 tiles take 13.8 ms. A pair kept to 48 columns, one read of 288 bytes, wins as much on Ada (below): it is the length of the read that counts.
- *Past L1, from Ada on.* An int8 tile alone on its SM shares its activation with no other and copies it past L1 (`ring_past_l1`). It leaves out the columns past the last token.

**Measured.** ms a round before and after at depth 5, six tokens a stream; four starts a board, before, after, after, before:

| Board | Model | 6 | 18 | 30 | 36 | 42 | 48 |
|---|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | Gemma 4 12B Q4_K_M | 28.58, 28.49 (-0.3 %) | 32.20, 32.22 (+0.1 %) | 36.05, 36.16 (+0.3 %) | 44.03, 44.06 (+0.1 %) | 48.08, 48.11 (+0.1 %) | 48.96, 49.04 (+0.2 %) |
| RTX 3090 | Gemma 4 12B Q4_K_M | 12.63, 12.69 (+0.5 %) | 14.63, 14.67 (+0.3 %) | 15.62, 15.72 (+0.7 %) | 18.77, 18.77 (0.0 %) | 20.37, 20.35 (-0.1 %) | 20.44, 20.52 (+0.4 %) |
| RTX 4060 Ti | Gemma 4 12B Q4_K_M | 33.39, 33.38 (0.0 %) | 35.12, 35.11 (0.0 %) | 35.94, 35.93 (0.0 %) | 39.03, 38.83 (-0.5 %) | 40.30, 40.27 (-0.1 %) | 40.72, 40.69 (-0.1 %) |
| RTX 4070 Ti | Gemma 4 12B Q4_K_M | 20.16, 20.17 (0.0 %) | 21.48, 21.48 (0.0 %) | 22.15, 22.18 (+0.1 %) | 24.26, 24.13 (-0.6 %) | 26.13, 25.26 (-3.3 %) | 26.39, 25.53 (-3.2 %) |
| RTX 4070 Ti SUPER | Gemma 4 12B Q4_K_M | 15.58, 15.59 (0.0 %) | 16.85, 16.86 (0.0 %) | 17.44, 17.47 (+0.2 %) | 19.49, 19.27 (-1.1 %) | 20.62, 20.37 (-1.2 %) | 20.85, 20.63 (-1.1 %) |
| RTX 4070 Ti SUPER | Qwen3.8 27B UD-IQ3_XXS | 25.98, 25.94 (-0.2 %) | 33.43, 33.34 (-0.2 %) | 36.24, 35.90 (-1.0 %) | 43.43, 42.02 (-3.3 %) | 46.76, 44.60 (-4.6 %) | 47.94, 45.29 (-5.5 %) |
| RTX 4090 | Gemma 4 31B Q4_K_M | 23.85, 23.88 (+0.1 %) | 25.68, 25.68 (0.0 %) | 26.26, 26.32 (+0.2 %) | 28.36, 27.83 (-1.9 %) | 31.57, 29.58 (-6.3 %) | 31.82, 29.86 (-6.2 %) |
| RTX 5070 Ti | Gemma 4 12B Q4_K_M | 11.57, 11.57 (0.0 %) | 12.72, 12.74 (+0.2 %) | 13.47, 13.41 (-0.5 %) | 15.22, 14.89 (-2.2 %) | 15.46, 15.29 (-1.1 %) | 15.78, 15.52 (-1.6 %) |
| RTX 5090 | Gemma 4 12B Q4_K_M | 6.61, 6.61 (-0.1 %) | 7.44, 7.45 (+0.2 %) | 7.90, 7.85 (-0.7 %) | 8.90, 8.64 (-2.9 %) | 9.09, 8.91 (-2.0 %) | 9.20, 9.01 (-2.0 %) |
| RTX 5090 | Qwen3.8 27B UD-Q4_K_S | 13.85, 13.88 (+0.2 %) | 15.06, 15.03 (-0.2 %) | 16.66, 16.24 (-2.5 %) | 18.21, 17.62 (-3.2 %) | 18.81, 18.64 (-0.9 %) | 19.23, 18.97 (-1.4 %) |
| RTX 4070 Ti | Gemma 4 12B Q4_K_M, `--activations exact` | 20.14, 20.15 (0.0 %) | 22.98, 22.98 (0.0 %) | 24.80, 24.80 (0.0 %) | 34.26, 34.19 (-0.2 %) | 38.14, 38.07 (-0.2 %) | 39.24, 39.19 (-0.1 %) |
| RTX 4070 Ti SUPER | Gemma 4 12B Q4_K_M, `--activations exact` | 15.62, 15.63 (0.0 %) | 17.79, 17.79 (0.0 %) | 19.92, 19.94 (+0.1 %) | 27.80, 27.73 (-0.3 %) | 31.35, 31.26 (-0.3 %) | 32.44, 32.39 (-0.1 %) |
| RTX 5070 Ti | Gemma 4 12B Q4_K_M, `--activations exact` | 11.98, 11.98 (0.0 %) | 13.44, 13.44 (0.0 %) | 15.60, 15.60 (0.0 %) | 21.88, 21.77 (-0.5 %) | 25.04, 24.91 (-0.5 %) | 26.24, 26.15 (-0.3 %) |
| RTX 5090 | Gemma 4 12B Q4_K_M, `--activations exact` | 6.79, 6.79 (0.0 %) | 7.90, 7.91 (+0.1 %) | 9.06, 9.06 (0.0 %) | 12.14, 12.02 (-1.0 %) | 13.49, 13.37 (-0.9 %) | 14.34, 14.23 (-0.7 %) |

- On Ampere the tile, its quantizer and the preparation are the same machine code (662 kernels of 662). The first two rows show the preparation's blocks and what two starts of one kernel differ by.
- The 16-bit tiles are the same machine code as before on every architecture (sm_89: 320 kernels of 320), so the last four rows are the preparation's: 0.1 ms from 36 tokens on.
- The step from 36 to 42 tokens is now 4.7 % on an RTX 4070 Ti and 6.3 % on an RTX 4090, for 7.7 and 11.3 before. The law that prices a round (`spec/round_cost`) asks 3.2 and 3.7.
- The bytes are the same everywhere: `ninferno_linear_ring_exact_test`, and the preparations' tests at 40 and 520 tokens.

**Tried and left out.**

- Two units a read on Blackwell: RTX 5090 +0.6 to +1.6 % at 36 to 48 tokens, under `--activations exact` +2.4 and +2.6 at 18 and 24 (RTX 5070 Ti +0.9 and +1.8).
- Two units a read for a 16-bit tile on Ada. It has no registers to spare for the next unit's addresses and pays about 1 us a call for them, whatever the matrix. Time with them against without, by the values of the matrix (495 calls a board, twice):

  | Tile | RTX 4090: 15 to 17 million | 31 to 34 | 59 | 89 | 252 | RTX 4070 Ti: 15 to 17 | 31 to 34 | 59 | 89 | 252 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Q4_K, 64 columns | +6.0 % | +3.3 | -0.4 | -5.5 | -9.1 | +3.7 % | -5.0 | -9.2 | -9.8 | -11.7 |
  | Q4_K, 48 columns | +7.3 % | +4.9 | +0.1 | -3.1 | -9.4 | +6.2 % | +1.2 | -6.8 | -3.3 | -5.8 |
  | Q6_K, 64 columns | +4.7 % | +2.0 | +0.3 | -1.9 | -5.6 | +1.7 % | -1.2 | -1.9 | -3.5 | -1.8 |
  | IQ4_XS, 64 columns | +6.6 % | +3.8 | +1.7 | -3.6 | -7.2 | +3.3 % | -4.1 | -3.0 | -6.3 | -4.9 |
  | IQ3_XXS, 40 columns, split rows | +17.1 % | +15.3 | -13.8 | -20.7 | -27.8 | +14.9 % | -1.1 | -16.4 | -8.4 | -18.4 |
  | IQ3_XXS, 32 columns, pairs | +19.3 % | +15.4 | +8.7 | +7.3 | +1.8 | +12.8 % | +9.7 | +7.2 | +8.0 | +5.5 |
  | Q3_K, 32 columns, pairs | +12.6 % | +8.6 | +3.3 | +1.8 | +0.4 | +8.6 % | +5.3 | +2.6 | -3.8 | -0.6 |

  Beside the marks of a kernel that reads the weights ahead of the round the tile of 64 columns also keeps 13 values a unit in local memory: the head of Gemma 4 12B at 30 tokens takes 1548 us for 1116 on an RTX 4070 Ti SUPER. A rule by size, split rows alone from half a million values an SM on (`rows x superblocks x tiles x steps >= 2000 x ctas`), would keep what it wins: 23 of 26 such calls on the RTX 4090, 60 of 91 on the RTX 4070 Ti. It is not in the code.
- More units ahead on Ada: two or three +1 to +2 % on an RTX 4070 Ti; four units a read -1.5 % where two give -3.2. The next unit with every unit: as good. On an RTX 3090, whose L2 has 6 MB, +17 to +38 %.
- The pair kept to 48 columns, one half's sums in the place of its activation: RTX 4090 -6.0 and -6.2 % at 42 and 48 tokens, RTX 4070 Ti -3.0 and -3.3, but RTX 5070 Ti +3.4 and +2.6.
- Split rows below 48 columns on Blackwell, whose rounds of 36 tokens take 13 % longer than of 30: from 40 columns -0.8 % at 36 tokens, from 32 +0.6 at 30, from 24 +1.5 and +1.3 at 18 and 24. Two thirds of that step is the output head, which leaves the tile past 32 tokens (RTX 5070 Ti, 0.94 and 2.02 ms).
- Past L1 for a 16-bit tile: RTX 5070 Ti +3.1 % at 30 tokens and +1.2 to +2.2 at 36 to 48, RTX 4070 Ti +0.1. On Ampere: RTX 3060 +0.6 % at 12 to 24.
- Another loop over a thread's copies, one for the weight and one for the activation, or one that skips every missing copy: +3.3 and +3.0 % at 30 tokens on the RTX 5070 Ti, all of it in the 16-bit tile of 64 columns, where one CTA of four warps has the SM to itself. A tile that copies through L1 keeps the loop it had.

**What would reverse it.** A round 0.5 % slower or more than before on a measured board, twice, with the tile or the preparation as its cause.

## 132. A companion kernel reads the next weights into the L2 while a round's light kernels run (24.12, A/B on eight boards)

**Question.** At one sequence the DRAM is busy for about 60 % of a round (Gemma 4 12B Q4_K_M: 4.0 of 7.1 ms on an RTX 5090, 6.8 of
11.4 on an RTX 4090), and the int8 ring tile already reads as fast as the DRAM goes. What can the DRAM do in the rest?

**Decision.** Beside each replay of a decode graph runs a companion (`core/weight_walk.h`), a kernel on a stream of its own. The
ring's CTAs leave a mark for every unit of work they begin, and the companion reads the units they will come to, of each CTA in
turn, up to 40 % of the L2 ahead. It writes nothing a graph reads.
- **Boards:** an L2 of 32 MiB or more on compute capability 8.9 and up. On an RTX 3090 (6 MiB) one call's weight does not fit, and
  the lab's round grew. The tiles of a build for an earlier architecture leave no marks: there they took registers of a unit.
- **Shape:** one CTA an SM on 9/16 of the SMs, the last by their numbers, four warps each, one per register partition.
- **Trial:** a graph's first 96 replays, half without the companion. It stays where the median replay is 0.5 % shorter with it. Graphs
  of 28 and 32 tokens make the same calls among as many kernels, and have a trial each.
  Tiles heavy in instructions wait for their SMs more than for the DRAM: Qwen3.8-27B UD-IQ3_XXS on an RTX 4070 Ti SUPER, one
  sequence, took 26.90 ms a round without it, 27.39 with it, and 26.87 with the trial.
- **What other kernels read in between**, a dense call of another kernel or attention its keys and values, counts as still to come
  until the next followed call begins. The L2 keeps what was read until about its own size has come after it, so a weight is read
  ahead only where it fits 80 % of the L2 with all that comes before its use. Qwen3.8-27B at 28 000 tokens on an RTX 4090 reads
  115 MB of keys and values a layer through 72 MB of L2: weights read past them were gone and read twice, attention took 660 us a
  round longer, and of 24.57 ms a round the companion saved 0.14, not 0.86.
- **A call that leaves it no place** on its SMs, by the call's registers and shared memory, ends it. That is most often the head,
  a graph's last call: on an RTX 4070 Ti SUPER its 16-bit tiles of 40 and 48 columns.
- **The last call of a graph** has nothing behind it to read. The companion leaves when its window is full or when the call begins:
  beside it a head of 56 columns took 57 us longer on an RTX 4070 Ti SUPER.
- **The duel of a start** ([the duel](route-regret.md#the-duel)) times its rows beside the companion, and counts what it gives the
  tile, which no row shows.
- `--weight-walk on` skips the trial, `off` runs none.

**What it needs, each found by a run that failed without it.**
- Few registers. At 151 a thread only two of the ring's three CTAs fitted beside it on an SM, and an RTX 4070 Ti SUPER gained 0.3 %
  of a round; at 128 or fewer it gains 5 %.
- One CTA an SM, by its own count (`take_place`). The hardware put several on one SM beside a fold kernel, and Qwen3.8-27B took 28 %
  longer a round on an RTX 4090.
- The board's last SMs. The hardware gives a kernel the free SMs in the order of their numbers, and the CTAs left over to the first
  SMs again, a companion there or not. There they wait behind its loads: 39 CTAs that read the L2 took 23 us on the 70 SMs of an RTX
  5070 Ti with a reader on the last 39, where none of them met it, and 165 us with it on the first or spread evenly, where four to
  eight did. At first the companion took the SMs it came to, others each time, and a third to a half of the rounds of Gemma 4 E4B on
  an RTX 5090 were 3 to 12 % longer than the rest: an RTX 50 fills one GPC after another, and the more companions sat in the first,
  the longer the round (correlation 0.60 over 114 rounds). On the last SMs no round is. The mean replay at 1 to 8 sequences, its
  calls on the ring tile, us on the SMs it came to / on the last: 2,491 / 2,471, 2,676 / 2,637, 2,788 / 2,725, 2,842 / 2,763,
  2,639 / 2,571, 2,765 / 2,623, 2,854 / 2,721, 2,888 / 2,806. An RTX 40 spreads a small kernel over the whole chip. There the place
  changes a round by 0.3 % at most.
- To begin with its graph, by an event. Launched behind the graph it found the SMs taken.
- The whole of an SM's split as shared memory. A kernel starts on an SM another one holds only if its CTAs there fit the split
  already set. With the driver's own split no kernel with shared memory started beside the companion.
- Idle SMs to come to. Beside a kernel under a smaller split it keeps that split as long as it stays. A duel's rows first let it
  come beside a small waiting kernel: two of the 66 SMs of an RTX 4070 Ti SUPER were closed to the ring tile so, and an IQ3_S
  17408x5120 call of eight tokens took 94 us instead of 69.
- The split of an SM's memory stays as it is, the companion at 100 % shared: on an RTX 5070 Ti (Qwen3.5-9B UD-Q4_K_XL, the companion
  on the last SMs, a round of 10.02 ms) 50 and 10 % for the companion change a round by +0.2 and -0.1 %; a preference of 10 or 25 %
  shared for every kernel but the tiles over weights costs 4.4 and 0.8 %, of 10 % for the recurrent record, the norms and the
  quantizer alone 3.0 %.
- A nap of a microsecond between two looks at the marks. Without it a companion that waits holds up the loads of the others on its
  SM all the same. With it the rounds of Gemma 4 E4B are 0.1 to 0.8 % shorter on an RTX 5090 and 0.1 to 0.3 % on a 4070 Ti, those of
  12B 0.7 % on a 4090 and up to 0.4 % on a 5070 Ti. Naps of 0.5 and 2 us came within 0.4 % of that.
- Real loads. An SM drops up to a third of `prefetch.global.L2` instructions that follow one another closely.
- Marks that take no registers where the ring's tile has none left. Written ahead of a unit's loads they left the 16-bit tile of 64
  columns none for the loads' addresses, and eight of them came from local memory a unit (sm_89, Q4_K): calls of 30 and 32 tokens
  took 5 to 27 % longer on an RTX 4090, 4070 Ti and 4070 Ti SUPER, beside a companion or not. The 16-bit tiles write them behind the
  loads, those that quantize at a unit's end, and the 8-bit ones, which have registers to spare, ahead of the loads.

**Exam.** Gemma 4 12B Q4_K_M with its drafter, a server of eight lanes, milliseconds a round without the companion / with the trial
at 1, 2, 4 and 8 sequences. Servers in the order off, auto, auto, off, 20 requests of 128 tokens a sequence; zero is 0.5 % or less:

| Board | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| RTX 5090 | 6.77 / 6.50 (-4.0 %) | 7.72 / 7.57 (-2.0 %) | 8.37 / 8.19 (-2.1 %) | 11.35 / 11.18 (-1.5 %) |
| RTX 5070 Ti | 11.72 / 11.55 (-1.5 %) | 13.38 / 13.05 (-2.5 %) | 15.62 / 15.44 (-1.1 %) | 18.97 / 18.95 (zero) |
| RTX 4090 | 10.99 / 10.32 (-6.1 %) | 12.28 / 11.53 (-6.1 %) | 14.38 / 13.71 (-4.6 %) | 17.21 / 16.62 (-3.4 %) |
| RTX 4070 Ti SUPER | 15.66 / 14.97 (-4.4 %) | 17.45 / 16.86 (-3.4 %) | 20.65 / 20.25 (-2.0 %) | 24.65 / 24.48 (-0.7 %) |
| RTX 4070 Ti | 20.16 / 19.46 (-3.5 %) | 22.31 / 21.42 (-4.0 %) | 25.89 / 25.28 (-2.3 %) | 30.83 / 30.26 (-1.9 %) |
| RTX 4060 Ti | 33.53 / 32.60 (-2.8 %) | 36.81 / 35.89 (-2.5 %) | 42.47 / 41.86 (-1.5 %) | 50.10 / 49.40 (-1.4 %) |
| RTX 3090 | 12.99 / 12.99 (zero) | 13.36 / 13.36 (zero) | 16.08 / 16.15 (zero) | 22.16 / 22.14 (zero) |
| RTX 3060 | 28.71 / 28.70 (zero) | 33.07 / 32.99 (zero) | 40.78 / 40.90 (zero) | 51.22 / 51.24 (zero) |

A long conversation, one sequence, its prompts after short ones on which the trial had fallen:
- Gemma 4 12B at 12 000 to 14 000 tokens keeps most of its gain: 7.23 / 7.02 ms on an RTX 5090, 11.57 / 10.98 on an RTX 4090,
  12.44 / 12.32 on an RTX 5070 Ti, 16.55 / 15.88 on an RTX 4070 Ti SUPER.
- Qwen3.8-27B UD-Q4_K_S on an RTX 4090: 23.49 / 22.96 at 12 000 tokens, 24.65 / 24.03 at 28 000, and 22.20 / 21.51 on the short
  prompts.
- **Open:** the same model on an RTX 5090 keeps little of it, 13.97 / 13.46 on the short prompts, 14.54 / 14.46 at 14 000 tokens, and
  takes 0.7 % longer at 29 000, 14.87 / 14.98, until the graph's next trial sends the companion away. Its keys and values are int8
  there, and two CTAs of their attention, 192 threads of 168 registers each, fill an SM's register file. Beside the companion the
  second one waits for the first to end: at 29 000 tokens a round's 16 calls take 1.46 ms, not 0.80, and the matrix calls give back
  0.50. At 136 registers a thread both would fit beside it.

**What it costs.** An RTX 5090 is at its 575 W limit with it at one sequence and runs 4 % lower clocks; the gain above is after that.

**What would reverse it.** A served cell that loses 1 % or more against `--weight-walk off`, twice.

## 133. A round's linears are priced at the route the dispatch gives, and on Turing a tile of ggml's matrix kernel in two parts (24.12, rounds of an RTX 2080 Ti, the joint exam on four builds)

**Question.** Gemma 4 12B Q4_K_M on an RTX 2080 Ti served four requests 7.3 % slower after the ring tile's change (DECISIONS 126). The machine code there is the same. What changed is the load table a first start makes: five drafts at two to four requests, where the rounds put three first.

**Cause.** The price of a verify past eight tokens. The time of a model's linears, raced as a round runs them, against the price, in milliseconds:

| | 8 tokens | 10 | 16 | 20 | step 8 to 10 | step 16 to 20 |
|---|---:|---:|---:|---:|---:|---:|
| Gemma 4 12B, raced | 16.18 | 24.94 | 25.33 | 32.02 | 8.76 | 6.69 |
| priced before | 14.25 | 18.09 | 18.16 | 22.10 | 3.84 | 3.94 |
| priced now | 14.25 | 23.25 | 22.51 | 29.26 | 9.00 | 6.76 |
| Qwen3.5 9B, raced | 11.24 | 16.94 | 17.29 | 22.77 | 5.71 | 5.48 |
| priced before | 10.51 | 13.43 | 13.47 | 16.03 | 2.92 | 2.56 |
| priced now | 11.19 | 16.52 | 16.39 | 21.91 | 5.33 | 5.51 |

A second tile of eight columns was half price, so a deeper draft looked free. Two things were wrong:

- *The route.* The price took the cheapest of the analyzer's routes, not the one the call gets. The dispatch is asked now (`dispatched_route`): the ring tile's rule, the exact profile's schedule, else the selector.
- *ggml's matrix kernel, which runs these calls on Turing.* A tile's loads and its multiplications were priced as overlapping in part (their hypotenuse). On Turing they follow one another: the sum. The ranker's own input keeps the hypotenuse, on which its trees were grown (`Settings::mmq_apart`).

**Measured, served.** RTX 2080 Ti, Gemma 4 12B Q4_K_M, the same engine with the former price and with this one, servers in the order former, new, new, former, tok/s:

| Requests | former | this price | |
|---|---:|---:|---:|
| 1 | 137.9 | 137.7 | -0.1 % |
| 2 | 178.9 | 205.8 | +15.0 % |
| 4 | 252.4 | 270.0 | +7.0 % |

Qwen3.5 9B Q4_K_M keeps its table there, and its speed.

**Measured, the exam.** The rounds of both models on the RTX 2080 Ti at 1 to 8 requests and depths 2 to 5 joined `tests/fixtures/spec_load/start_rounds.json`. The exam also judges what a start serves now, the depth of its load table, against the table the same rule makes of the rounds timed (100 cells of nine boards):

| | mean loss | worst | cells over 3 % | price against the rounds, RTX 2080 Ti |
|---|---:|---:|---:|---:|
| the former price | -0.26 % | 19.4 % | 2 | 28.7 and 25.0 % off |
| this one | -0.46 % | 4.8 % | 1 | 19.5 and 17.2 % off |

A negative loss is a table faster than the rounds' own: the rule spreads its choice over the counts of requests. The first depth by price loses 0.23 % on the mean over 154 cells, as before. The cell left is Gemma 4 12B on the RTX 5090 at four requests, where depths 3 and 5 are 0.35 % apart by the price.

The selector takes a millisecond a question, and a start asks for up to 64 widths of every linear, so each question is asked once. A plan of Gemma 4 12B on the RTX 2080 Ti takes 4.9 s, as before.

**What would reverse it.** A board whose rounds put the former price's depth first by 3 % or more, or a Turing board where the matrix kernel's loads and multiplications overlap.

## 134. A 16-bit ring tile takes a call of up to 48 tokens in one pass, past eight tokens the rule gives the tile a call by the work its SMs get, and a kernel's reads of its frame are listed (24.12, races on four boards, rounds on eight)

**Question.** With 16-bit activations the ring tile had 64 columns, 32 tokens: a call of 33 to 48 tokens read its weight twice. Such calls come from six to eight sequences with five drafts, or from three with a verify 16 columns wide, in every matrix under `--activations exact` and in the ones a model keeps at 16 bits under the other modes. And the rule of DECISIONS 126 gave the tile every verify call from five tokens whatever the matrix: what does a small matrix lose on it?

**The tile.** `kRingMaxExactColumns = 96`: twelve tiles of eight columns, whose sums are 108 of a lane's 255 registers. The int8 tile keeps its 64 columns.
- *One pass to 48 tokens* (`ring_next_pass`). A longer call takes tiles of 64 columns and ends on one of up to 96, so 65 to 80 and 97 to 112 tokens save a pass too. The law asks nothing of the matrix: a law by its size was fitted and lost (below).
- *Past L1.* A tile wider than 64 columns has more than 64 KiB of shared memory, which leaves L1 28 of the SM's 128 KiB, and a unit's activation is 512 bytes a column: 37 KB at 72 columns. It copies the activation past L1 (`ring_past_l1`). Q4_K at 36 / 40 / 44 tokens against two passes, through L1 and past it: RTX 3090 -25 / -20 / -13 % and -35 / -29 / -28 %, RTX 4090 -19 / -22 / -18 and -21 / -24 / -24, RTX 5070 Ti -19 / -19 / -3 and -31 / -29 / -18.
- *No marks where its CTA has 256 threads* (`ring_marks`). With 232 to 255 registers a thread no companion (DECISIONS 132) reads beside it, and the mark took registers the unit has not: Q4_K's tile of 96 columns kept 29 and 30 values a unit in the frame for 17 and 20, 14 to 26 % of a call of 48 tokens on an RTX 3090.
- *The gather stays the narrow tiles'.* Parked in shared memory, or with loads that wait, a wide tile was up to 20 % faster or slower kernel by kernel, and no form led at every width.

**The rule.** From nine tokens on `ring_verify_schedule` takes a call for the tile where it pays (`ring_verify_pays`), by the board's SMs and the tile its architecture compiles:
- 16 bits: the first pass's grid gives a CTA 1.75 units of work or more (`kRingVerifyQuarters`);
- int8: the call has 700,000 weights times tokens an SM or more (`kRingVerifyWork`).

To eight tokens the tile keeps every call and a start's duel has the word, as before. A call the law refuses is ranked like any other, the tile among its routes. The mean of what the choice takes over the faster of the tile and the ranking's first other route, calls timed alone, 9 to 48 tokens, RTX 3090 / RTX 4090 / RTX 5070 Ti:

| | the tile for every call | by the work |
|---|---:|---:|
| 16 bits, 20 matrices of 0.5 to 59 M weights in seven formats | 17.8 / 20.2 / 5.5 % | 0.7 / 2.3 / 1.3 % |
| int8, the same matrices in four formats | 8.3 / 13.0 / 2.8 % | 1.2 / 1.9 / 1.5 % |

The law refuses small matrices only: an int8 call at nine tokens under 6.4 M weights on an RTX 3090, 10.0 M on an RTX 4090 and 5.4 M on an RTX 5070 Ti, at 16 tokens under 3.6, 5.6 and 3.1 M. The dense matrices under 10 M weights, by the GGUF files: Gemma 4 12B Q4_K_M has eight of 2.0 M (512x3840) and eighty of 7.9 M (2048x3840), Qwen3.5-4B Q4_K_M eighteen of 2.6 M, Gemma 4 26B-A4B UD-Q4_K_XL five of 2.9 M and 140 of 5.8 to 5.9 M, Qwen3.6-35B-A3B UD-Q4_K_M 140 of 1.0 M and 70 of 8.4 M. An RTX 4090's ranking gives Gemma 4 12B's matrices of 7.9 M the tile again at every width, and those of 2.0 M `rmma.m1.n1.w1x16` at 9 to 32 tokens, `rmma.m1.n1.w1x8` at 33 to 40 and the tile from 41. Served rounds do not move with the law: Qwen3.5-4B Q4_K_M with three drafts at one to eight sequences is within 0.6 % on an RTX 4090 and an RTX 3090, and Gemma 4 26B-A4B UD-Q4_K_XL's rounds on an RTX 4090 beside the weight walk (five drafts, one to eight sequences, the two builds in four arms) are the same within 0.1 %: 7.59 ms at 12 tokens and 10.70, 11.69, 12.69 ms at 36, 42 and 48.

The law's shares are those of the tile the board's own architecture compiles, whatever build asks (`ring_verify_takes` hands the board's compute capability on, as `heuristic_ring` does). A golden set serves several builds: with the asking build's tile the builds for sm_86 and sm_89 named different routes for the Ampere boards of the base set, and 20 rows of the atlas differed.

**Beside the weight walk a call off the tile costs more than the call.** The companion (DECISIONS 132) follows the marks the tile's CTAs leave. Another kernel's call leaves none, and what comes after it is not read ahead. The law was first set from five tokens. On an RTX 4090 it then took Gemma 4 12B's 3840x4096 matrices off the tile at five tokens (78.6 M weight-tokens, the board's 128 SMs ask 89.6 M) for `rmma.m1.n1.w1x8`: 13.3 us a call alone for the tile's 12.4, 8 %. The plain round of five sequences, ms:

| | every call on the tile | 3840x4096 off it | |
|---|---:|---:|---:|
| `--weight-walk off` | 9.02 | 9.09 | +0.06, the calls' own |
| with the companion | 8.34 | 8.73 | +0.39 |

The walk gave the round 0.36 ms where it had given 0.68. A law fitted on calls alone is therefore not to be set where a companion follows the stream, and the duel, which times its rows beside the companion, keeps those widths. Past eight tokens no round timed here shows the law beside a companion, for or against it (above). A call it refuses is ranked by the calls' prices, which count no companion.

**The wait.** A 16-bit tile of Q4_K, Q5_K or Q4_0 that quantizes its own activation loads it four column tiles at a time from 48 columns on (`kRingWaitColumns`, `kRingWaitTiles`): left alone the compiler issued a block pair's loads at once and kept in the frame what the unit carries. RTX 4070 Ti SUPER, a 3840x15360 matrix: Q4_K at 30 and 32 tokens -7.4 and -7.9 %, Q4_0 at 28 and 32 -6.9 and -6.0 %; an RTX 4090 -3 %. A tile with nothing in the frame loses 3 to 5 % to the wait, so a codec asks for it.

**The frame.** ptxas keeps a value in a thread's frame once its registers are all taken, and only the loop's SASS shows it. A read of it inside the unit loop costs 2 to 5 % of a call (below). `tools/kernel_facts/frame_reads.py` counts them for the kernel families that `src/ops/generic/data/frame_reads/families.txt` names, a line a family, and `ninferno_frame_reads_test` holds every kernel to none but those the architecture's list names, each with the most it may have and why. Ring kernels with such reads, before this change and after:

| | 8-bit | 16-bit to 64 columns | 16-bit, 72 to 96 columns |
|---|---:|---:|---:|
| sm_86 | 7 -> 7 | 35 -> 35 | 21 of 128 |
| sm_89 | 0 -> 0 | 9 -> 2 | 21 of 128 |
| sm_120a | 18 -> 18 | 14 -> 14 | 116 of 128 |

**Measured, calls.** One tile against the two passes before it, `ninferno_route_tune`, 20 matrices of 0.5 to 59 M weights in seven formats at 36, 40, 44 and 48 tokens, 560 cells a board, three alternating rounds in one hold:

| | mean | median | slower cells | worst | matrices of 50 M weights and more |
|---|---:|---:|---:|---:|---|
| RTX 3090 | -24.6 % | -22.9 % | 0 | -1.9 % | -20 to -45 % |
| RTX 4070 Ti SUPER | -17.8 % | -19.3 % | 31 | +13.5 % | -20 to -42 % |
| RTX 4090 | -12.6 % | -14.0 % | 69 | +23.7 % | -19 to -30 % |
| RTX 5070 Ti | -14.4 % | -16.3 % | 104 | +31.4 % | -13 to -47 %, Q6_K at 36 tokens +2 % |

The slower cells are matrices that give a CTA fewer than three units of work, and on the RTX 5070 Ti Q6_K's tile of 72 columns (below). The mean of what a pass law takes over the faster of one tile and two passes, RTX 3090 / RTX 4090 / RTX 5070 Ti: one tile always 0.0 / 1.0 / 1.6 %, one tile from 1.5 units a CTA 5.4 / 3.3 / 0.9 %, two passes always 34 / 17 / 22 %.

The calls of 1 to 32 tokens keep their kernels. Of the ring kernels both trees have, the SASS is the same for 653 of 654 on sm_86 (the other has the same instructions in other registers), 590 of 608 on sm_89 and 538 of 544 on sm_120a (the others are the wait's own tiles of 48 to 64 columns). 16 formats, four matrices and eight widths, 512 cells a board: the mean -0.15 % on the RTX 3090, -0.10 on the RTX 4070 Ti SUPER, +0.07 on the RTX 4090 and on the RTX 5070 Ti.

**Measured, rounds.** Gemma 4 12B Q4_K_M with its drafter, five drafts (`--draft-tokens 5 --spec-load none`), ms a round at six / seven / eight sequences, 36 / 42 / 48 tokens, four starts a board, before, after, after, before.

| | `--activations exact` | the default activations |
|---|---|---|
| RTX 3090 | 30.27 -> 21.45 (-29 %), 31.95 -> 24.48 (-23 %), 32.27 -> 27.94 (-13 %) | 18.82 -> 17.44 (-7 %), 20.06 -> 18.98 (-5 %), 20.57 -> 19.55 (-5 %) |
| RTX 4090 | 17.29 -> 14.21 (-18 %), 18.66 -> 15.44 (-17 %), 19.42 -> 16.16 (-17 %) | at six, eight columns a sequence: 13.16 -> 12.66 (-4 %) |
| RTX 5070 Ti | 21.48 -> 16.28 (-24 %), 25.41 -> 18.29 (-28 %), 27.00 -> 19.75 (-27 %) | at seven and eight: 15.32 -> 14.42 (-6 %), 15.54 -> 14.69 (-5 %) |

Under the default activations only the head is a 16-bit matrix here. One to five sequences are within 0.8 % in either mode, but for an RTX 4090's plain rounds of one to three sequences, which move by 1 to 3 % either way with the start's duel.

**The plan follows the price.** With five drafts the plan of side drafts (DECISIONS 127) takes other widths where one pass is cheaper. An RTX 4090 under the default activations verifies five sequences eight columns wide (40 tokens, 12.11 ms a round) where it took six (30 tokens, 11.54), and seven and eight sequences six wide (42 and 48 tokens, 12.58 and 12.71 ms) where it took eight and seven (56 tokens, 13.84 and 13.87). An RTX 5070 Ti verifies six sequences six wide (36 tokens, 13.66 ms) for eight (48 tokens, 15.47).

A default start's load table (DECISIONS 133; `requests:drafts`, each from that count of requests on) follows too. Gemma 4 12B Q4_K_M on an RTX 4090 under the default activations: `2:5,6:4,7:3` where master's price gave `2:5,3:4,4:5,6:4,7:3`. The tables that stay: an RTX 4090's under `--activations exact` (`2:5,4:4,5:3`), both of an RTX 5070 Ti (`2:5,6:3` and `2:5,3:4,4:3`) and an RTX 4070 Ti's under `--activations exact` (`2:5,6:4,7:3`).

**Measured, served.** 20 requests of 128 tokens a sequence, tokens a second, servers in the order before, after, after, before.
- *A default start under the default activations*, five / six / seven / eight requests, master against this change: RTX 4090 838 -> 861, 957 -> 973, 1029 -> 1049 and 1113 -> 1126 (+2.7, +1.7, +2.0 and +1.2 %); RTX 5070 Ti, whose table is the same, 732 -> 737, 835 -> 842, 906 -> 915 and 967 -> 964 (+0.7, +0.9, +0.9 and -0.3 %). The same change on an earlier base: RTX 4090 +2.5, +1.3, +1.2 and +1.1 % (four requests the same), RTX 3090 +0.5, +1.2, +1.4 and +0.3 % (627 -> 629, 695 -> 703, 735 -> 745, 784 -> 786), RTX 5070 Ti -0.2 to -1.0 %.
- *Five drafts under `--activations exact`*, six / seven / eight sequences: RTX 3090 480 -> 585, 493 -> 598 and 523 -> 605 (+22, +21 and +16 %); RTX 4090 759 -> 856, 792 -> 913 and 830 -> 951 (+13, +15 and +15 %); RTX 5070 Ti 646 -> 759, 646 -> 794 and 668 -> 819 (+18, +23 and +23 %). Five sequences, 30 tokens, are within 1.3 %.
- *A default start under `--activations exact`* is unchanged: its table is the same and its verify is 32 tokens at most, so it does not reach the wide tile. Three drafts stay the best depth there with the tile. Tokens a second at six / seven / eight sequences with three drafts, four and five: RTX 4090 869 / 966 / 1032, 875 / 956 / 1005 and 856 / 913 / 951; RTX 5070 Ti 800 / 863 / 909, 764 / 838 / 882 and 759 / 794 / 819; RTX 3090 665 / 700 / 738, 601 / 638 / 658 and 585 / 598 / 605. Before the tile four drafts gave an RTX 4090 861 and 880 at seven and eight, five 792 and 830.

**The exam's rounds.** The rows of `tests/fixtures/spec_load/start_rounds.json` were an older engine's, their rounds of 33 to 48 tokens two passes. The rows of the eight boards with the tile are timed again by this engine the way they were made (`--weight-walk off --side-drafts off`, the line whose width is the depth + 1, the least of the repeats' medians): with five drafts the exact rows' rounds of seven sequences are 21 to 35 % shorter, the default rows' rounds of 33 to 48 tokens 5 to 11 %.

`ninferno_spec_joint_exam_test` now judges a row in the build of its card's architecture. Past eight rows the price asks the dispatch for a call's kernel (DECISIONS 133), and a build's dispatch ranks the kernels it compiles. Of the rows' 68,564 priced calls the builds for sm_75, sm_86 and sm_89 name one route for every call, and the build for sm_120a another for 482 of them, the small matrices the law leaves to the ranking: an RTX 4070 Ti SUPER's 512x3840 at 10 to 16 tokens is `rmma.m1.n2.w4x1` at 27.9 us there, where its own build runs `rmma.m1.n1.w1x16` at 4.8 us. Judged so the exam passes in the four builds: 42 cells of Blackwell's rows, 63 of Ada's, 35 of Ampere's, 14 of Turing's. Three known cells are met and leave the list; eight miss by 3.0 to 8.5 % and enter it (below).

**Not taken.**
- *A pass law by the matrix's size.* One tile from 1.5 units a CTA saves an RTX 5070 Ti 0.7 % and costs an RTX 3090 5.4 %.
- *A stage's scale joined to the token's largest after the products* (6acbff46a). It changes every tile that quantizes its own activation. On the 512 cells above: the RTX 5070 Ti gains 1 to 2 % in the mean (Q6_K at 16 tokens 11 to 14 %), an RTX 4070 Ti SUPER 0.5 % with Q4_K at 8 tokens 4 to 6 % slower, and on an RTX 3090 five formats move by 14 to 38 % either way with the frame. A change of its own, after the next item.
- *Two units a read for 16-bit tiles* (DECISIONS 131's law). It pays from 0.5 M weights an SM with one superblock a unit and loses below: +5.9 to -9.1 % by the matrix on an RTX 4090 for Q4_K at 64 columns. Left for a change of its own.
- *The law left out where a companion runs.* Six lines, and no round timed here asks for them (above).

**Known and open.**
- *Ampere's own-quantizing tiles of 24 columns* are compiled for four CTAs an SM, 128 registers a thread (`ring_bound_ctas`), and read the frame 0 to 13 times a unit by the allocator's draw, which any edit of the kernel moves. RTX 3090 at 12 tokens, the same tree with and without 6acbff46a: Q2_K 4 reads to none, -15 to -23 %; Q5_K 8 to none, -14 to -17 %; IQ3_S none to 7, +19 to +38 % (#1660).
- *Q6_K's tile of 72 columns on Blackwell* reads the frame 20 times a unit: an RTX 5070 Ti is 8 % behind two passes at 36 tokens (the median of the 20 matrices), where the tile of 80 columns, 5 reads, is 14 % ahead at 40. Q8_0, whose rows are longer, has one read at 72 columns and leads by 26 %; on sm_86 and sm_89 Q6_K's tile has none. The same cause as the item above (#1660).
- *Under `--activations exact` a matrix too small for the rule's law still takes the tile*: the profile takes it at every width, and a duel is not held there.
- *The tile's price against the tuner past 32 columns* (#1668: Gemma 4 12B's matrices at 12 to 48 tokens, both tiles, four boards). An Ada int8 tile of 48 columns takes 2 to 3 us a call more than its price, 6 to 9 % of a round's linears at 42 to 48 tokens. A Blackwell int8 tile's price grows with the columns faster than its calls: an RTX 5070 Ti's linears take 9 to 13 % less than their price from 36 tokens. The 16-bit tiles of 256 threads take 5 to 12 % more than their price on an RTX 4090 and 7 to 17 % more on an RTX 5090. The exam's eight cells come from these: an RTX 4090 and an RTX 4070 Ti SUPER under `--activations exact` at five and six sequences (3.3 and 4.2 %), an RTX 4090's Qwen3.8 27B at seven and eight (6.1 and 6.4 %), an RTX 5070 Ti at six and seven (3.2 and 3.0 %), an RTX 3060 at seven and eight (8.5 and 7.9 %). One term a generation was not found, and a change of `price_ring_pass` moves every board's ranking: a change of its own.
- *An RTX 4070 Ti's table under `--activations exact`* drafts five tokens at four and five requests where three serve about 6 and 3 % faster (392 and 429 tokens a second for 368 and 418). Master's table is the same and no call of it is wider than 32 tokens, so this change does not cause it; its cause is not found here (#1670).
- *An int8 tile of 96 columns.* The int8 tile's two passes at 72, 80 and 96 tokens are level with ggml's matrix kernel on an RTX 5090 (-1 to +11 %) and behind it on an RTX 4070 Ti SUPER (+4 to +46 %). One pass of the 16-bit tile over as many columns, half the tokens, takes 19 to 47 % less than that kernel on an RTX 3090, an RTX 4070 Ti SUPER and an RTX 5090: what a pass of 96 columns is worth there. A change of its own.

**What would reverse it.** A served round of 36 to 48 tokens that takes 1 % longer than with two passes, twice, on a board; for the rule, a board whose loss by the work is above its loss with the tile for every call, or a served round that loses 1 % to a call the law took off the tile.

## 135. A prompt's call waits for its weights to 64 tokens and for its products past that, and each has its kernel: the int8 ring tile, and a tile that multiplies in FP16 from registers alone (24.12, every plan of 440 calls on eight boards, whole prompts on eight, KL divergence on three boards)

**Question.** A prompt's linears ran ggml's int8 matrix kernel or the W4A8 tiles at every length from 17 tokens. What holds them up?

**Answer.** Shared memory, at both ends.
- A call of some tens of tokens lasts as long as its weights take to come from the DRAM. These kernels stage them: read, meet at a barrier, unpack, multiply. The ring tile of the verify calls (DECISIONS 126) never stops reading.
- A longer one lasts as long as its products, and the matrix kernel reaches 20 to 38 % of the tensor cores' int8 rate on them. It unpacks codes, sums and scales through shared memory, and every stage waits for the one before.
- Sixteen bits need not cost twice as much as eight. The half rate of a 16-bit MMA is that of its FP32 sum. One that adds to an FP16 runs at the full rate of 16-bit products: 128 clocks a token for a superblock of 256 rows.

**Decision.** Under `fast` and `int8` on RTX 30, 40 and 50:
- A call that one pass of the int8 ring tile holds, 64 tokens, runs on it (`ring-prefill-rule`), in every GGUF block format but Q4_1, Q5_0, Q5_1 and the ternary and two-bit TQ1_0, TQ2_0, Q1_0 and Q2_0, which have none. One of fewer than 17 tokens takes the schedule of 17.
- A longer one runs on a new family, the wide tile (`Family::WideMma`, `generic_wide.cuh`), in Q4_0, Q8_0, Q2_K to Q6_K, IQ4_NL, IQ4_XS, IQ3_XXS and IQ3_S (`wide-prefill-rule`). So does a call of any length whose weight may not take int8 activations.
- The other formats' longer calls, and every one on RTX 20, keep ggml's matrix kernel.

An answer under `fast` or `int8` still depends in its last bits on where its prompt was cut, as the reference says: on which side of 64 tokens a call lies now, on the matrix kernel's slices before. `exact` is as it was.

**The wide tile.**
- *The arithmetic.* Weights and activations are FP16, each in a power of two of its row or its token that keeps every sum inside FP16. An output adds sixteen products of an MMA, sixteen MMAs a superblock, the superblocks of a part, and the parts. The error is 2.0e-3 of a sum's size, for the 1.6 to 1.7e-3 its rounding to BF16 costs anyway. A token one of whose values is 3 000 times the others loses more: 2.2e-3 at a K of 2 816, 6.7e-3 at 15 360, and up to 4 % of single outputs. The int8 kernels lose more there.
- *The cut.* K is cut into at most sixteen parts by K alone. A token's bytes are those of its row, its activation and the parts, whatever the call's length, the unit's width, the number of SMs or how they share the work. Between generations they are not: the FP16 MMA of RTX 30 and 40 rounds after eight of its products and after the other eight, that of RTX 50 once, and on the same inputs an RTX 4070 Ti SUPER and a 5070 Ti differ in 29 % of the outputs. The tests compare them over widths, passes, boards of 1 to 170 SMs and calls beside other kernels.
- *The memory.* A warp keeps 32 rows by 32, 64 or 96 tokens in registers. Codes and activations come straight from global memory, a step ahead, between the products, and the eight warps of a CTA meet in L1. There is no stage of shared memory and no barrier.
- *The last wave.* Its units are shared by all SMs: each sums parts of K and hands them over, and the unit's own CTA, or a second kernel, adds them in their order. A law of ten constants picks the width and the shares ([route rules](route-rules.md)): 0.4 % slower than the best plan on the mean of eight boards, 8.8 at worst.
- *Asking ahead.* On RTX 40 a CTA of a call of up to 128 tokens asks the L2 for its next weights while it multiplies, in the formats that gain by it: Q6_K 16 %, Q5_K 8, Q4_K 4.
- *Workspace.* The activation in FP16 and the parts handed over. A call of more than 1 024 tokens runs in passes, so that it does not grow with the chunk.

**Measured, the kernels.** The projections of a Gemma 4 12B layer (gate and up, down, attention's four in and one out) by the rule, against the fastest of the kernels before, per cent, from the least gain to the most on eight boards (RTX 3060, 3090, 4060 Ti, 4070 Ti, 4070 Ti SUPER, 4090, 5070 Ti and 5090):

| | 32 tokens | 64 | 128 | 256 | 1 024 |
|---|---:|---:|---:|---:|---:|
| Q3_K | -24 to -37 | -14 to -27 | -15 to -27 | -16 to -30 | -22 to -31 |
| Q4_K | -13 to -33 | -14 to -32 | -3 to -16 | 0 to -16 | -11 to -19 |
| Q5_K | -10 to -25 | -8 to -33 | +2 to -11 | +2 to -17 | -12 to -22 |
| Q6_K | -12 to -33 | -7 to -31 | 0 to -21 | -5 to -28 | -20 to -30 |
| IQ4_XS | -13 to -26 | -6 to -23 | +4 to -6 | +6 to -4 | +1 to -4 |
| Q8_0 | | | +16 to -3 | +14 to -9 | -1 to -10 |

**Measured, whole prompts.** Milliseconds to the first token under `fast`, the engine of DECISIONS 129 and with this one, the mean of each kind, no drafter:

| | RTX 3090, Gemma 4 12B Q4_K_M | RTX 4070 Ti SUPER, the same | RTX 5090, the same | RTX 4070 Ti SUPER, Qwen3.5 9B Q4_K_M |
|---|---:|---:|---:|---:|
| a prompt of 21 to 32 tokens | 28.3 to 18.0 | 24.6 to 18.1 | 12.5 to 9.0 | 21.4 to 19.6 |
| the next turn of a conversation | 38.9 to 32.8 | 32.3 to 26.3 | 17.3 to 14.7 | 27.1 to 26.3 |
| a cold conversation of 12 to 24 messages | 134 to 102 | 109 to 83.5 | 49.8 to 39.6 | 80.4 to 67.1 |
| eight requests at once | 36.9 to 26.7 | 39.1 to 32.2 | 17.8 to 14.4 | 31.4 to 29.4 |
| a prompt of 68 to 1 513 tokens | 130 to 112 | 107 to 87.0 | 49.2 to 41.5 | 72.1 to 63.7 |

Both decisions against the engine before them, one prompt of so many tokens, Gemma 4 12B Q4_K_M:

| tokens | RTX 3060 | RTX 4060 Ti | RTX 4070 Ti | RTX 4070 Ti SUPER | RTX 4090 | RTX 5070 Ti | RTX 5090 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 27 | 112 to 32.8, -71 % | 116 to 32.2, -72 % | 69.9 to 19.9, -71 % | 57.1 to 15.9, -72 % | 39.6 to 11.8, -70 % | 47.1 to 12.5, -73 % | 25.9 to 7.8, -70 % |
| 56 | 129 to 46.2, -64 % | 121 to 35.7, -70 % | 72.8 to 22.5, -69 % | 61.3 to 18.5, -70 % | 41.5 to 13.7, -67 % | 50.1 to 13.6, -73 % | 28.2 to 9.0, -68 % |
| 84 | 140 to 75.1, -46 % | 126 to 47.7, -62 % | 75.6 to 30.4, -60 % | 64.6 to 26.3, -59 % | 43.2 to 18.0, -58 % | 60.5 to 22.6, -63 % | 30.0 to 14.3, -52 % |
| 144 | 201 to 116, -42 % | 161 to 73.9, -54 % | 92.9 to 42.7, -54 % | 82.6 to 40.1, -52 % | 51.8 to 26.2, -49 % | 80.4 to 35.4, -56 % | 36.9 to 20.1, -46 % |
| 254 | 256 to 156, -39 % | 193 to 98.5, -49 % | 110 to 54.6, -50 % | 99.8 to 52.7, -47 % | 61.5 to 33.2, -46 % | 84.0 to 46.9, -44 % | 45.0 to 25.4, -44 % |
| 524 | 468 to 327, -30 % | 336 to 198, -41 % | 189 to 110, -42 % | 173 to 105, -39 % | 100 to 60.2, -40 % | 160 to 94.5, -41 % | 74.8 to 50.4, -33 % |
| 1 024 | 811 to 608, -25 % | 543 to 364, -33 % | 298 to 201, -33 % | 281 to 191, -32 % | 156 to 109, -30 % | 239 to 170, -29 % | 122 to 86.8, -29 % |
| 3 024 | 2391 to 1906, -20 % | 1514 to 1142, -25 % | 831 to 631, -24 % | 780 to 597, -24 % | 431 to 337, -22 % | 680 to 531, -22 % | 346 to 271, -22 % |
| 8 024 | 6570 to 5380, -18 % | 4048 to 3189, -21 % | 2232 to 1770, -21 % | 2095 to 1661, -21 % | 1146 to 934, -18 % | 1837 to 1479, -19 % | 933 to 754, -19 % |

**Measured, the answers.** KL divergence from `exact`, the int8 kernels and now, and the tokens scored a second; the Qwen models over a text of 261 to 273 thousand positions, Gemma 4 over 33 thousand of its own answers:

| | mean | median | 99th percentile | the same first token | tok/s |
|---|---:|---:|---:|---:|---:|
| Gemma 4 12B Q4_K_M, 48 answers of its own, RTX 3090 | 0.00275 to 0.00076 | 0.00001 to 0.00000 | 0.0382 to 0.0101 | 98.6 to 99.3 % | 2 828 to 3 423 |
| Qwen3.5 9B Q4_K_M, RTX 4070 Ti SUPER | 0.00582 to 0.00261 | 0.00063 to 0.00029 | 0.0137 to 0.0069 | 98.2 to 98.7 % | 2 992 to 3 527 |
| Qwen3.5 4B Q8_0, the same | 0.00591 to 0.00265 | 0.00069 to 0.00036 | 0.0150 to 0.0077 | 98.1 to 98.5 % | 4 536 to 4 910 |
| Qwen3.8 27B UD-IQ3_XXS, the same | 0.00184 to 0.00123 | 0.00047 to 0.00029 | 0.0141 to 0.0088 | 98.4 to 98.7 % | 975 to 1 011 |

What an int8 activation costs an answer is most of what `fast` loses to `exact`, and a long call no longer has one. (Gemma 4 is tuned to talk, and plain text says nothing of its answers: on that same text its perplexity is 250, 390 to 1 940 by llama.cpp in three of its four parts, and `exact` with FP8 keys is 0.20 from `exact` with BF16 ones where its own answers move by 0.002.)

**What it loses.** A Q8_0 matrix has a byte a weight: its products by int8 are few enough that the matrix kernel's stages do not hold them up. Prompts of 65 to 112 tokens start up to 14 % later on an RTX 4060 Ti (65 tokens +14, 79 +12, 95 +7, 127 +1, 159 -7, 191 -8 %) and within 3 % on an RTX 3090; on an RTX 5090 they start 15 to 32 % sooner. The int8 ring tile of 72 to 128 columns is to take them.

**What it cost to find.** Two things made the same code 1.6 to 1.9 times slower in the engine than in its harness:
- *A launch beside the one before it takes that one's split of L1.* On sm_120 the tile was launched as the next kernel's dependent (PDL) beside a kernel with 60 KB of shared memory a CTA, and kept that split: its activations no longer fitted L1. It is launched after the kernel before it has ended.
- *Relocatable device code spills.* Built with `-rdc` on sm_86 and 89 the loop kept values in local memory (1.74 times the time). Its files are in the archive that compiles whole programs (DECISIONS 140).

**Tried and left out.**
- An int8 tile of the wide one's shape: 2 to 5 % faster at 32 and 64 tokens on some boards, slower from 128 on, and its answers depend on the quantizer.
- Weights decoded ahead of the products: 18 % slower on an RTX 5090. Loads in one place of the loop: 8 %. More registers for loads and fewer for tokens: 15 to 40 %.
- One read of the codes for all of a superblock: a word shifted right at its load makes the whole warp wait for it. Q6_K and Q8_0 read 8 and 16 bytes a load, in an order of the values made for it: 13.4 to 15.6 thousand clocks a superblock of 96 tokens for 14.7 to 18.6 before.
- A loop unrolled sixteen steps: its speed changed by up to 40 % with any edit. Four steps, two runs of codes a turn, do not.
- The ring's `exact` schedule for prompts of a `fast` engine, so that every call gave one call's bytes: 1.3 to 1.9 times the time of a long call.
- More in [route rules](route-rules.md).

**What would reverse it.** A served prompt that starts 3 % later than with the int8 kernels on a measured board, twice, but for those named above; or a KL divergence from `exact` above the int8 kernels'.

## 136. A routed expert decodes on R8 at every decode width, on one schedule and from no table; its down stage gives a warp at most six steps of the K loop (24.12, a layer's times on eight boards, a model on two)

**Question.** A mixture of experts reads the weights of the experts its tokens chose and little else, so a decode or verify call is as fast as the kernel that turns those weights into sums. R8 (int8 activations, dot products) was ahead of the register MMA there by 10 to 50 % and yet ran only up to four tokens on Ampere, Turing and Volta and up to eight on Ada and Blackwell, on one of four schedules chosen by a table of boards (`a8_default_route`), beside bands measured on three boards and plans predicted for others (`routes/moe_pick`). A round of four drafts is five tokens a stream.

**Why the limits were there.** Costs of the kernel, none of them R8's.

- *Eight slots a job.* A job is an expert and the tokens that chose it, and at five tokens or more a CTA held eight tokens' activation and sums: 176 registers a thread for a Q4_K gate/up on Ampere against 118 at four, two CTAs an SM instead of four. But at 5 to 8 tokens most experts hold one or two (E 128, k 8: 1.2 on average at eight tokens). Now the first four slots are held as before (`kR8NearSlots`) and the others are read from the router's quantized rows where they are summed, their sums in local memory: the kernel of eight slots has the registers of the kernel of four.
- *The activation, quantized by every CTA.* The router's CTAs quantize x once a call, into rows the gate/up CTAs copy.
- *The loop's body twice.* The first group's weights are loaded before the activation is staged, and the code of that group stood in the kernel beside the loop's own. Q3_K at eight slots was 64 KB of code, and on an RTX 2080 Ti its warps waited for instructions three times as long as at four slots, the stage 20 to 25 % longer. The loop now begins with the first group and loads each later one behind the group before it: the stage at eight tokens is 24 % shorter for it.
- *Decoding while the activation waited.* A shift or a division in a codec's load made every thread wait for its weights before it staged the activation (Q3_K, IQ3_S, NVFP4); it is done now when the block is summed. An E2M1 nibble (MXFP4, NVFP4) becomes its int8 code by byte permutes, five instructions a word in place of twelve.
- *A CTA fewer an SM.* On Turing ptxas gave Q6_K at eight slots 133 registers, three CTAs an SM, 7 to 20 % of the stage. Below sm_80 the R8 kernels are compiled for at least four CTAs. From sm_80 on they stay within 128 registers by themselves, and on sm_120a such a bound costs registers: ptxas uses what it allows (IQ2_S at eight slots 80 without it, 93 with).
- *Dependents* (`GemmArgs::pdl`) start behind the K loop. Started at the head, their CTAs sat resident and idle where the grid's later ones could have run.

**What runs now.**

- *Gate/up.* R8 wherever the bank admits it: at every call of up to eight tokens (the widths whose tokens the SIMT router routes, so a verify token's bytes are a decode call's), and past them while an expert has few slots on average, `T x top_k <= N x E` with N 2.5, 1.25 for Q4_0 and 4 for Q4_K, Q5_K and Q5_1. No board is named. Volta, whose register MMA is emulated, takes R8 at every width its tensor cores do not (they start at 17 tokens) and on the down stage.
- *One schedule*, four warps of a row each. No format ran 3 % faster on one of the other three on two boards (seven formats, T = 1 to 8, RTX 3090, 4060 Ti, 4070 Ti SUPER, 5070 Ti, 5090). A quarter of the kernels to compile.
- *The down stage* stays on the register MMA: R8 is behind it there on Q6_K by 3 to 48 % and on IQ3_XXS by 0 to 26 %, level on Q4_0, Q4_K and Q8, ahead on Q5_0 by 2 to 10 %. Its four warps split a row by the steps of the K loop, not by K: the fewest warps on a row that leave each at most six steps (`kDownWarpSteps`), so 4 x 1, 2 x 2, 1 x 4 or 1 x 8. A step is 128 values for the ggml formats and MXFP4, 64 for FP8, NVFP4 and the native Q4 to Q6, 32 for Q8 and BF16. Below sm_80, where there is no BF16 MMA, a step of the formats whose weights become floats by an exponent, a zero point or a table counts twice. Volta splits by K as before.

**Slots.** A register-MMA tile multiplies eight columns for one decode of the weights; R8 decodes them cheaper and pays each slot's dot products. So R8's lead shrinks slot by slot, and it ends the sooner the less the register MMA's decode costs: first at Q4_0, a nibble under one scale, last at the formats of a min beside a second plane of codes or of scales. A call at 10 to 62 tokens, E 32 to 256, on an RTX 2080 Ti, 3060, 4060 Ti and 5070 Ti (`tools/fits/moe/expert_slots.py`):

| Formats | N | the rule loses to the better of two, mean | R8 to eight tokens only | R8 to 62 | R8 behind the register MMA, at most |
|---|---:|---:|---:|---:|---:|
| 17 formats, 770 cells | 2.5 | 1.9 % | 10.0 % | 3.2 % | 5.0 % |
| Q4_0, 76 | 1.25 | 0.2 % | 0.6 % | 11.7 % | 0.0 % |
| Q4_K, Q5_K, Q5_1, 264 | 4 | 0.7 % | 12.4 % | 1.3 % | 3.0 % |

The least mean loss is at 3.5 slots or 4 for most formats, and on each board the other three choose the same. The limits stay below it: at 2.5 no call is more than 5 % behind the kernel it had, at 3.5 some are 11 %.

**Six steps.** What a call loses against the best of the four splits, in %, by the steps of a row: 41 formats and K (512 to 2880), calls of 1 to 32 tokens, on an RTX 2080 Ti, 3060, 3090, 4060 Ti, 4070 Ti SUPER, 4090, 5070 Ti and 5090 (`tools/fits/moe/down_steps.py` prints the tables from the committed rows). The mean of the calls to eight tokens, then of the wider ones:

| Steps of a row | 4 x 1 | 2 x 2 | 1 x 4 | 1 x 8 |
|---|---:|---:|---:|---:|
| 4 | 0.3, 0.0 | 2.2, 3.1 | 4.1, 8.6 | 23.0, 34.4 |
| 5 to 6 | 1.4, 0.8 | 0.3, 0.8 | 4.0, 6.8 | 10.0, 15.4 |
| 7 to 8 | 1.6, 1.3 | 0.8, 0.7 | 1.9, 2.6 | 5.9, 8.5 |
| 9 to 12 | 6.8, 6.9 | 0.7, 0.4 | 1.3, 1.6 | 4.8, 5.5 |
| 13 to 16 | 11.5, 11.7 | 1.2, 1.0 | 0.7, 1.0 | 3.0, 3.7 |
| 17 to 24 | 30.7, 32.0 | 6.7, 6.4 | 0.4, 0.6 | 0.9, 1.6 |
| 25 to 32 | 42.5, 46.1 | 10.2, 10.8 | 0.7, 0.7 | 0.5, 0.5 |
| 48 | 12.1, 6.8 | 7.2, 5.4 | 7.6, 7.1 | 0.0, 0.0 |

| Limit | to 8 tokens, mean (worst) | wider |
|---|---:|---:|
| by K (before) | 3.3 % (23.4) | 4.9 % (24.7) |
| four or five steps | 0.7 % (11.4) | 0.8 % (10.4) |
| six or seven | 0.7 % (6.7) | 0.6 % (6.3) |
| eight to ten | 1.0 % (17.9) | 0.8 % (15.1) |
| twelve | 2.1 % (23.2) | 1.9 % (21.3) |

- Each board, judged by the limit the other seven choose, loses 0.2 to 1.3 %. All eight choose six.
- The loss is the same at every width (0.8 % on average at one token, 0.6 at two and more). Few CTAs an SM do not ask for another split: one step finer won 0.8 % at most in any band of CTAs an SM, and lost in most.
- *Timed to 0.2 us.* A CUDA event sees the end of a call in steps of 1 us on RTX 20 and 30 and of 2 us on RTX 40 and 50, counted from the event before the call, so the median of any number of samples is up to a step too long: 4 % of a call of 50 us. `moe_bench --waits 1` puts a wait of 0 to 15 sixteenths of 2 us in front of each sample and takes the mean. The first limit, eight steps, was fitted to medians. By it a call of five tokens of an NVFP4 layer of Qwen 35B was 5.8 % longer than before on an RTX 5090, by six steps it is as long as before.
- *Where the splits differ.* A format that decodes slowly (ggml's) gains the most from fewer warps a row, a native one less. On an RTX 4060 Ti, where the memory is the bound, the rule and the split by K are 1.6 % apart.
- *Where the rule loses.* At K 512 and up to eight tokens 1 x 4 is 1 to 2 % ahead of 4 x 1 on an RTX 4090 and, for Q6_K, on an RTX 5070 Ti and 5090. For the other ggml formats the same split is 5 to 16 % behind on an RTX 3060 and 3090, and past eight tokens it is 2 to 5 % behind for Q6_K too. A limit of bytes beside the steps gains 0.1 % on average.
- *An RTX 2080 Ti* has no BF16 MMA, and the float formats' decode takes two to six times the instructions of a step (`kernel_facts`, sm_75 against sm_86: FP8 1,631 and 280 per 128 values). Their steps count twice there: 1.2 % lost on average, 2.6 % counted once.
- *On a Quadro GV100* every step is FP32 FMAs, and 1 x 8 led by 8 % at FP8 and K 1024: Volta keeps the split by K.
- A limit by bytes alone, 640 of a row a warp, fitted the formats whose step is 128 values and lost 10 to 27 % at Q8 and K 704, the down stage of Gemma 4 26B UD-Q4_K_XL.
- A register-MMA gate/up (past the slots' limit, and under `--activations exact`) keeps its split by K. By at most eight steps it lost 10 % on average to the best split on an RTX 2080 Ti, by K 2.

**IQ2_S, two causes found by the counters.**

- *Turing: +9 to +35 % behind the register MMA.* Below sm_80 a CTA copies the codebook's 8 KiB grid to its shared memory. The copy tested the grid's end at every load, ptxas put each store behind its own load, and the copy was sixteen round trips one after another, 24 % of the stage's samples. Without the test they are in flight together: IQ2_S is 17 to 46 % ahead at T = 1 to 8 (RTX 2080 Ti).
- *RTX 5090: 14 to 35 % behind another schedule of the same kernel.* The grid is read through L1 there, its lines are evicted, and 170 SMs fetch them again from the few L2 slices that hold 8 KiB: one slice took 82 % of its peak of tag requests at an average of 24 % (27.5 at most on the other schedule). The three IQ2 grids hold only the levels 8, 25 and 43, so an entry is now a word of eight nibbles, the sign goes into the nibble, and two byte permutes give the eight signed codes: half the bytes, one load an entry. The gate/up of IQ2_S (E 256, H 2048, F 512) at T = 4 and 8: 31.2 and 56.0 us before, 20.5 and 32.8 after.

**Measured, a layer.** The whole call of `moe_bench` (`--a8 1 --graph 1 --waits 1`, L2 flushed), master against this, %; each column is one board, the median of four processes, each the mean of 32 calls (the Quadro GV100: medians of 20 calls):

| Layer | tokens | RTX 2080 Ti | RTX 3060 | RTX 3090 | RTX 4060 Ti | RTX 4090 | RTX 5070 Ti | RTX 5090 | Quadro GV100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen 35B, Q4_K_M | 1 | -0.9 | +1.3 | -2.1 | -0.1 | -0.9 | -2.8 | -1.1 | -3.5 |
|  | 4 | +0.0 | -4.7 | -1.2 | +0.0 | +1.7 | +1.8 | +0.9 | -16.5 |
|  | 5 | -19.4 | -17.5 | -17.4 | +0.2 | +1.0 | +1.2 | +0.5 | -75.0 |
|  | 8 | -20.8 | -18.6 | -17.9 | -0.4 | +0.7 | -0.1 | +0.3 | -75.2 |
|  | 16 | -19.0 | -20.6 | -18.9 | -2.2 | -3.7 | -13.5 | -12.3 | -75.4 |
|  | 32 | -19.5 | -21.1 | -19.9 | -2.9 | -4.3 | -15.1 | -14.5 | -0.1 |
| Qwen 35B, UD-IQ3_XXS | 1 | -27.9 | -15.0 | -9.0 | -3.0 | -9.7 | -7.4 | -8.3 | -20.9 |
|  | 4 | -33.7 | -23.8 | -18.9 | -5.9 | -6.7 | -6.4 | -7.1 | -24.5 |
|  | 5 | -27.6 | -34.5 | -31.0 | -15.1 | -11.4 | -20.4 | -19.0 | -79.9 |
|  | 8 | -28.3 | -34.5 | -31.1 | -18.8 | -12.6 | -23.3 | -22.5 | -79.0 |
|  | 16 | -27.4 | -34.3 | -31.9 | -22.6 | -22.4 | -34.0 | -30.4 | -78.9 |
|  | 32 | -23.8 | -33.2 | -29.7 | -22.5 | -21.7 | -34.0 | -30.7 | -78.1 |
| Qwen 35B, NVFP4 | 1 | -4.3 | -8.3 | -2.4 | -0.3 | -0.6 | -0.2 | -0.6 | - |
|  | 4 | -5.0 | -20.1 | -12.6 | +0.3 | +0.2 | -0.1 | +0.3 | - |
|  | 5 | -46.9 | -15.9 | -10.5 | -0.7 | -3.8 | -0.5 | -0.5 | - |
|  | 8 | -46.9 | -15.0 | -10.1 | -0.5 | -2.7 | -0.4 | -0.1 | - |
|  | 16 | -47.1 | -14.7 | -9.5 | -0.5 | -2.1 | -2.0 | -3.1 | - |
|  | 32 | -46.3 | -13.5 | -8.5 | -0.3 | -1.3 | -3.1 | -5.5 | - |
| Gemma 4 26B, UD-Q4_K_XL | 1 | -1.4 | -3.0 | -2.0 | -0.4 | -0.4 | -0.3 | -0.0 | -8.2 |
|  | 4 | -1.6 | -2.9 | -1.7 | -0.0 | -0.1 | -0.2 | +0.2 | -4.4 |
|  | 5 | -16.5 | -21.4 | -17.7 | -0.1 | -0.2 | -0.9 | +0.2 | -80.8 |
|  | 8 | -15.8 | -21.9 | -16.7 | -1.1 | -0.7 | -1.3 | -0.0 | -80.5 |
|  | 16 | -13.8 | -21.7 | -17.0 | -1.2 | -2.6 | -9.1 | -7.9 | -80.0 |
|  | 32 | -13.0 | -20.8 | -15.6 | -0.4 | -1.5 | -8.1 | -5.0 | -4.4 |
| Gemma 4 26B, NVFP4 | 1 | -1.8 | -7.6 | -4.4 | +0.4 | -2.1 | -0.1 | -1.4 | - |
|  | 4 | -5.0 | -18.8 | -11.1 | +0.0 | +2.4 | +1.1 | +0.1 | - |
|  | 5 | -47.4 | -12.8 | -9.1 | -0.2 | -4.0 | +0.7 | +1.2 | - |
|  | 8 | -47.0 | -12.6 | -8.7 | -0.2 | -1.7 | -0.3 | -0.2 | - |
|  | 16 | -46.5 | -11.9 | -8.5 | -0.2 | -0.8 | -1.8 | -3.2 | - |
|  | 32 | -44.2 | -4.8 | -2.1 | +1.5 | +2.2 | -0.6 | -1.2 | - |
| gpt-oss 20B | 1 | -1.3 | -4.6 | -2.0 | +0.6 | +1.4 | -2.6 | -0.8 | -8.7 |
|  | 4 | -1.1 | -8.3 | -4.2 | -0.3 | +0.5 | -0.1 | -1.6 | -12.6 |
|  | 5 | -38.3 | -20.8 | -15.8 | -0.3 | -1.5 | -2.2 | -0.8 | -63.1 |
|  | 8 | -37.9 | -21.3 | -15.9 | -0.4 | -0.6 | -2.2 | -1.5 | -60.2 |
|  | 16 | -33.4 | -18.7 | -14.3 | +0.4 | +0.9 | -0.8 | -0.0 | -54.6 |
|  | 32 | -0.2 | -2.9 | -0.0 | -0.5 | +0.1 | -0.6 | -0.0 | +0.2 |
| Nemotron 3 Nano, Q5 | 1 | -4.3 | -4.4 | -3.7 | -0.4 | -1.4 | -2.4 | -0.6 | -5.3 |
|  | 4 | -0.8 | -7.1 | -2.5 | -0.2 | -0.7 | -3.1 | -0.0 | -4.8 |
|  | 5 | -12.6 | -14.3 | -7.9 | -1.0 | -1.5 | -12.7 | -6.6 | -71.2 |
|  | 8 | -12.6 | -14.8 | -7.4 | -1.3 | -1.6 | -13.7 | -8.7 | -70.5 |
|  | 16 | -13.3 | -14.7 | -8.4 | -1.0 | -1.1 | -8.7 | -5.3 | -68.9 |
|  | 32 | -10.0 | -12.7 | -6.3 | -0.5 | -1.3 | -7.0 | -3.0 | +0.1 |

**Measured, a model.** Gemma 4 26B A4B UD-Q4_K_XL with its MTP drafter, four drafts a round, 192 tokens a request, servers in the order before, after, after, before:

| Board | requests | tok/s before | after | | ms a round before | after | | drafts accepted before | after |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 3090 | 1 | 264 | 297 | +12.8 % | 10.92 | 9.66 | -11.5 % | 49.5 % | 49.4 % |
|  | 2 | 379 | 422 | +11.3 % | 14.57 | 13.21 | -9.3 % | 49.7 % | 50.4 % |
|  | 4 | 516 | 575 | +11.6 % | 20.13 | 18.12 | -10.0 % | 46.6 % | 47.6 % |
|  | 8 | 711 | 756 | +6.4 % | 29.05 | 27.54 | -5.2 % | 45.8 % | 46.2 % |
| RTX 5090 | 1 | 560 | 557 | -0.6 % | 5.10 | 5.09 | -0.2 % | 49.2 % | 48.7 % |
|  | 2 | 792 | 823 | +4.0 % | 6.96 | 6.60 | -5.3 % | 49.9 % | 48.7 % |
|  | 4 | 1161 | 1234 | +6.3 % | 9.03 | 8.46 | -6.2 % | 47.3 % | 47.1 % |
|  | 8 | 1545 | 1639 | +6.1 % | 13.37 | 12.62 | -5.6 % | 45.5 % | 45.6 % |

At one request on the RTX 5090 nothing changes: R8 ran there to eight tokens already.

**Quality.** The int8 activation now covers more widths and the down stage adds in another order, so the bytes moved. Gemma 4 26B UD-Q4_K_XL on an RTX 3090, 57,224 tokens scored in calls of 5, 8 and 20 against the same server under `--activations exact`:

| Tokens a call | KLD before | KLD after | same first token before | after |
|---|---:|---:|---:|---:|
| 5 | 0.00753 | 0.00785 | 98.17 % | 98.16 % |
| 8 | 0.00700 | 0.00704 | 98.23 % | 98.18 % |
| 20 | 0.00743 | 0.00678 | 98.23 % | 98.26 % |

The server before differs from itself by as much between the widths.

**What went.** The table of board classes and its schedules, `routes/moe_pick` and the expert-call law that wrote it (DECISIONS 94), the decode bands of five route tables, the token limits by generation, and the kernel-facts sections only that law read (`moer8`, `moegemm`). The measured calls of the bands stay as the price's exam (`tests/ops/moe_decode_times.json`). GB206's table had a row of decode bands for gpt-oss 20B, which hid the prefill row measured on GB203: under `--activations exact` that layer now takes it there (a tile of 32 columns, not 64), as GB202 did.

**Tried and left out.**

- R8 on the down stage by format. At one or two tokens it won 1 to 12 % of a call on seven of nine layers, all but Q5_0's by adding a row's experts itself.
- That sum in the register MMA's down stage too, in place of the combine kernel: RTX 5070 Ti and 5090 0 to -2 % of a call, RTX 4060 Ti -0.4 to +1.5, RTX 3090 +2 to +4 % on MXFP4.
- Dense decode with the late start of the dependents: Qwen3.5 9B Q4_K_M on an RTX 5090 -0.4 to +0.1 % at 1 to 4 streams, on an RTX 5070 Ti +0.2 to -1.7 % of a round. Set aside.
- Eight slots in registers and shared memory at every width (the kernel before), and jobs of four slots at every width: an expert of five to eight tokens then takes two jobs and reads its weights twice.

**What would reverse it.** A model's round 1 % slower than before on a measured board, twice, with an expert stage as its cause; or a down split that beats six steps by 1 % on the cells of `down_steps.py`.

## 137. Beside its companion a round gives the ring tile all the calls that can take it or none, and a start asks the rounds before it holds duels (24.12, rounds of five models on four boards, A/B on seven boards)

**Question.** The companion of [132](#132-a-companion-kernel-reads-the-next-weights-into-the-l2-while-a-rounds-light-kernels-run-2412-ab-on-eight-boards)
reads the ring tile's next weight ahead. From five tokens on a rule gives the tile most calls. Below that
[the duels of a start](route-regret.md#the-duel) decided, a call at a time, each kernel in a row of its own launches. On an RTX 5090
their winners made the rounds of Gemma 4 E4B at one sequence 3.3 % longer than the ranking's kernels did. What does a row not see, and
who should decide?

**What the calls of a round do to one another.** E4B Q4_K_M on an RTX 5090, us a round without the companion and beside it, the better of
two runs. The tile took the calls the duels had timed, eight at one sequence and five at two:

| The ring tile runs | 1 sequence | 2 sequences |
|---|---:|---:|
| none of the calls | 2,812 / - | 2,935 / - |
| the gate and up alone | 2,783 / 2,640 | 2,958 / 3,196 |
| one of the others alone | 2,809 to 2,875 / 2,750 to 2,875 | 2,917 to 2,949 / 3,185 to 3,345 |
| all of them | 2,866 / 2,397 | 2,917 / 2,559 |

For one call the tile gains little or loses, and for all of them it takes 13 to 15 % off the round. What costs is the companion's place
on its SMs, not what it reads: one that sits there and reads nothing makes the rounds of the middle rows at two sequences 3,210 to 3,357
us. By kernels (`nsys`, graph nodes) a register MMA took 0.96 us longer a launch beside it, for some of its CTAs find their SM taken and
run in a second wave. What it reads takes 456 us off a round whose calls all follow. It cannot leave before a kernel it does not serve
and come back: a CTA does not get its SM again, so each return would be one more launch, for pauses of 3 to 8 us.

**What else a row did not see: its neighbours.** The row's norm held the next kernel back, and the round's lets it start. R8 reads its
weight under the norm, and ggml's vector kernel waits for its own quantizer. In a round it lost 1.9 to 2.8 us a launch of the gate and
up, in the rows it led by 0.3. The rows have the round's neighbours now, and say 0.5 to 2.0 us against it.

**Decision.**
- *The rounds decide, for all their calls at once* (`rounds_tile`, `give_tiles` in `route_duel.h`). Before the duels a start captures
  each kind of round, by its sequences and the tokens of each, that has calls of up to eight tokens no rule gives to the tile. It does
  so twice, as the round is and with the tile for all of them, and replays both. The tile stays where the round is 0.5 % quicker.
- *A kind of round, not a width.* One sequence of five tokens and five of one make the same calls among other kernels.
- *From one token on.* No duel had set the tile against others there. That is where it brings most.
- *Also for the calls that a kernel made for their shape runs* (`DuelCall::own`), which stand among the others.
- *No duel sets the tile against another kernel beside a companion.* Nor does one where the rule gives the tile the call. In four
  first starts of E4B on the RTX 5090 the duels of five to eight tokens gave four to six such calls a start to another kernel, and each
  made its round 0.3 to 1.6 % longer.
- *Without a companion nothing changes*: the rows decide. There they stand for the rounds. On an RTX 3060 the rounds of two models were
  replayed with one winner of the duels after another, 19 of 67 calls of E4B and 2 of 12 of Gemma 4 12B: none made its round more than
  0.2 % longer, and those of the large matrices made it 0.3 to 0.9 % shorter.
- *A second is the bound*, before the three of the duels. A call that no timed round has takes the word on its matrix at the nearest
  width, and the next start times what is left.

**Tried and dropped.** Every winner of the duels before the rounds, one after another, then the tile: 0.3 to 2.7 s more a start, for the
same kernels but for differences of 0.3 % of a round. And the tile only for the calls whose duels seemed worth their time: at two to four
tokens that left six of the eleven matrices on kernels the companion slows, and cost 4 to 5 % of the tokens on the RTX 5090.

**Exam.** Rounds of E4B at a first start, without the tile and with it for its eleven matrices, us:

| Board | 1 sequence | 2 | 3 | 4 |
|---|---:|---:|---:|---:|
| RTX 5090 | 2,813 / 2,436 (-13.4 %) | 3,054 / 2,624 (-14.1 %) | 3,047 / 2,512 (-17.6 %) | 2,955 / 2,554 (-13.6 %) |
| RTX 4090 | 4,265 / 3,674 (-13.9 %) | 4,512 / 3,702 (-18.0 %) | 4,530 / 3,726 (-17.7 %) | 4,498 / 3,740 (-16.9 %) |
| RTX 4070 Ti | 7,201 / 6,694 (-7.0 %) | 7,602 / 6,733 (-11.4 %) | 7,575 / 6,761 (-10.7 %) | 7,587 / 6,778 (-10.7 %) |
| RTX 4060 Ti | 11,728 / 10,993 (-6.3 %) | 12,086 / 11,034 (-8.7 %) | 12,045 / 11,078 (-8.0 %) | 12,065 / 11,113 (-7.9 %) |

Larger models have less to win, for a rule gives the tile their verify rounds already. At one sequence of one token Qwen3.5 9B Q4_K_M
gains 6.3 % on an RTX 5090, Muse Glimmer 1.5 30B 4.4 % there and 1.7 % on an RTX 4090, Qwen3.8 27B 4.0 %. The latter's round of five
tokens takes 1.5 % longer with the tile and keeps its kernels.

E4B served, tok/s before and after, starts in turns (A B B A A B), zero under 0.5 %:

| Board | 1 request | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| RTX 5090 | 329.7 / 392.3 (+19.0 %) | 720.2 / 755.4 (+4.9 %) | 1,352 / 1,405 (+3.9 %) | 2,432 / 2,433 (zero) |
| RTX 4090 | 230.4 / 264.1 (+14.7 %) | 501.3 / 514.0 (+2.5 %) | 954.4 / 969.3 (+1.6 %) | 1,768 / 1,764 (zero) |
| RTX 5070 Ti | 215.8 / 235.4 (+9.1 %) | 439.3 / 455.6 (+3.7 %) | 817.1 / 839.5 (+2.7 %) | 1,484 / 1,478 (zero) |
| RTX 4070 Ti | 137.4 / 147.1 (+7.0 %) | 277.5 / 286.2 (+3.1 %) | 531.2 / 545.8 (+2.8 %) | 1,013 / 1,015 (zero) |
| RTX 4060 Ti | 84.8 / 90.0 (+6.2 %) | 172.8 / 175.2 (+1.4 %) | 331.7 / 334.8 (+0.9 %) | 624.0 / 625.9 (zero) |
| RTX 3060, no companion | 95.9 / 95.8 (zero) | 185.3 / 184.5 (zero) | 348.3 / 348.1 (zero) | 645.3 / 641.2 (-0.6 %) |

Gemma 4 12B with its drafter is within 0.7 % at one, two and four requests on these boards but the RTX 4060 Ti, and on an RTX 2080 Ti.

**What it costs.** One to six rounds take 0.1 to 0.8 s of a first start. The duels of the calls that are left take 0.3 to 0.5 s, those of
all took 0.5 to 1.2. From the launch of a server to its first answer, s, before / after: E4B 15.0 / 13.7 on an RTX 4090 and 16.4 / 16.1 on
an RTX 5070 Ti, 12B 23.4 / 23.0 and 27.8 / 27.2, Qwen3.8 27B 35.0 / 34.6 on the RTX 4090, Qwen3.5 9B 20.9 / 21.6 on the RTX 5070 Ti. A
second start times nothing.

**Tried and left: warm code.** The rows run every kernel with its code read from memory, for in a round other kernels take its place on
the SMs. That is not so for a kernel that the round's other calls run too. On the RTX 3060 the attention's output matrix of E4B
(2560x2048) goes to the register MMA at two to eight tokens, for 0.4 us a launch. With its code left on the SMs the ring tile is 0.4 to
0.6 us ahead, and at eight requests this call is all that differs in the table's last row. Timed at every place of a round, for one, four
and eight requests, the picks of cold rows cost 0.52, 0.15 and 0.15 % of it over the best kernel everywhere on the RTX 3060 and those of
warm rows 0.13, 0.11 and 0.01, on an RTX 2080 Ti 0.23, 0.01 and 0.01 against 0.17, 0.01 and 0.01. At most 0.39 % of a round does not pay
for a second kind of row.

**What would reverse it.** A served cell that loses 1 % or more against `--start-timing off`, twice, or a board whose rounds with the
tile for some of the calls are quicker than with it for all.

## 138. A prefill chunk is one call of a sliding layer of Gemma 4, over the ring and its own rows (24.12, byte tests on five architectures, prompts on four boards)

**Question.** A lane's sliding ring holds `window + 255` rows (#1252), so a chunk of 1,024 tokens went through a sliding
layer's preparation and attention in four calls of 256 columns, each with 34 key tiles to start on. A ring that takes the
whole chunk is 60 % longer in every lane. Can the chunk be one call without it?

**Decision.** Yes. The call's own keys and values go to the workspace, in slot storage of one chunk. `gemma4_attention`
takes them as `call_rows`: a row of a position before the call comes from the lane's ring, one of the call from there. After
the attention `gemma4_kv_copy` takes the last of them to the ring. The ring keeps its size and its bytes, and the workspace
grows by the keys and values of one chunk, 32 MiB at most (31B, BF16 rows). It is a bound of the arena, not an addition to
it, where another op is wider.

A call goes this way by its own width, not the envelope's: where its columns fit the ring beside the window, it writes them
there as before. Vision models kept long rings, because a block of image tokens sees its own later rows. With the call's rows
beside the ring that reason is gone, and their lanes are as short now: 37 % less of the sliding rings at a chunk of 1,024.

**Bytes.** A call over the ring and its own rows gives the outputs and the planes of the calls of 256 columns, in both
profiles and under both masks, for codes and BF16 rows, whatever the ring held before.

**Measured.** Gemma 4 12B Q4_K_M, milliseconds to the first token, four calls a chunk and one, two starts of each in turns:

| Board | 1,424 tokens | 6,024 | 12,024 |
|---|---:|---:|---:|
| RTX 5090 | 184.8 / 179.2 (-3.0 %) | 697.8 / 684.7 (-1.9 %) | 1430 / 1409 (-1.5 %) |
| RTX 4090 | 248.8 / 244.3 (-1.8 %) | 884.7 / 862.1 (-2.6 %) | 1791.8 / 1741.3 (-2.8 %) |
| RTX 4070 Ti | 431.6 / 429.5 (-0.5 %) | 1675.9 / 1646.1 (-1.8 %) | 3469.4 / 3401.1 (-2.0 %) |
| RTX 4070 Ti SUPER | 413.8 / 413.5 (zero) | 1582.0 / 1581.9 (zero) | 3253.8 / 3251.9 (zero) |

A server with `--vision` for two conversations of 16,384 tokens on the RTX 5090 takes 4.76 GiB beside the weights of 31B, for
6.55 before, and 1.89 GiB for 4.08 with 26B, whose chunk is 4,096 tokens. The calls of an answer (1 to 16 tokens) keep their
time: -5 to +1.6 % on the RTX 5090, -1.8 to +1.2 % on the RTX 4070 Ti SUPER, about zero in sum. Their kernels are compiled anew,
so the kernel facts of all architectures change (registers alone); no tile of a head of 256 or 512 changes its CTAs an SM.

On the RTX 4070 Ti SUPER 128 CTAs of a call of 256 columns fill 66 SMs twice to within four places, so the four calls
wasted nothing there. The larger reason is the next kernel: one that walks the keys once for many rows is worth its start
only over a whole chunk (DECISIONS 139).

**What was wrong on the way.** The first form kept one ring of `window + chunk` rows in the workspace, brought the window in
before the call and took the rows back after it. The two copies cost half of what the single call gave (7.5 of 15 ms on the
RTX 4070 Ti SUPER at 12,000 tokens): the attention can read two places as easily as one.

**What would reverse it.** Rings as long as a chunk for another reason.

## 139. Under `fast` a Gemma 4 prompt's attention multiplies the KV cache's own codes, a warp sixteen rows over all keys (24.12, byte tests on five architectures, KL divergence on four boards, prompts on three)

**Question.** The prompt kernel stages 32 keys at a time as BF16 tiles, decoded from their one-byte codes, and scores 32 rows on
them: 46 TFLOP/s of an RTX 5090. The attention is a fifth of a long prompt there. Can a call work on the codes as they lie?

**Decision.** Yes, in the default profile, for a prompt's calls over FP8 rows (`gemma4/prompt.cuh`, from sm_89 on): of more than 16 tokens
at first, of any width since DECISIONS 155, which also cut the keys of the full layers.

- A warp owns 16 rows and walks all of their keys, 32 at a time. Every product is E4M3 by E4M3, m16n8k32, nothing widened.
- Q goes in two digits: its rounded code and the code of the rest. The scores are summed in FP16, in a unit no K row can
  overflow.
- The weights are E4M3 codes too, by V's codes. The heaviest weight of a row is a code exactly, for its rounding would weigh the
  most, and the row's sum runs over the rounded weights.
- Blackwell keeps one FP32 sum a row. Ada's E4M3 products lose the low bits of an FP32 sum (#1662), so there a tile of keys is
  summed in FP16 and joins the row's FP32 sum.
- Half of the warps score first, half fold first, so one of a scheduler's two has products to run while the other prepares.
- The caller promises V rows of one length (`Gemma4AttentionEnvelope::unit_values`; Gemma 4 norms them). Other models, the exact
  profile, the drafters' heads of 128 and boards below sm_89 keep the kernel they had.

**Bytes.** A prompt cut anywhere into calls of 17 to 1,024 tokens gives one call's bytes, as the kernel before it did.

**Measured, a call.** FP8 rows, us, the kernel before and this one:

| Layer, 1,024 tokens | Keys | RTX 5090 | RTX 4090 |
|---|---:|---:|---:|
| sliding of 12B and 26B | the window | 150.3 / 62.3 | 169.5 / 82.1 |
| sliding of 31B | the window | 274.4 / 123.2 | 328.3 / 161.3 |
| full of 12B | 2K | 412.7 / 175.2 | 480.4 / 219.9 |
|  | 8K | 1855 / 848 | 2346 / 1035 |
|  | 24K | 5566 / 2642 | 7319 / 3198 |
| full of 31B | 2K | 765.0 / 325.1 | 946.8 / 445.6 |
|  | 8K | 3638 / 1648 | 4608 / 2097 |
|  | 24K | 11227 / 5159 | 14304 / 6411 |

A short call gains less: 17 tokens after 3,000 take 41.5 us for 53.9 on the RTX 5090 in a sliding layer, and 53.1 for 61.7 on
the RTX 4070 Ti SUPER, where 256 tokens take 55.6 for 139.4.

**Measured, a prompt.** Milliseconds to the first token, the better of two starts in turns: master, with DECISIONS 138, with
both (31B: master and both):

| Board, model | 1,424 tokens | 6,024 | 12,024 |
|---|---:|---:|---:|
| RTX 5090, 12B | 182.1 / 178.8 / 173.8 (-4.6 %) | 699.8 / 681.3 / 640.5 (-8.5 %) | 1437 / 1406 / 1288 (-10.3 %) |
| RTX 4090, 12B | 247.8 / 244.6 / 239.9 (-3.2 %) | 885.2 / 862.2 / 812.7 (-8.2 %) | 1793 / 1745 / 1604 (-10.5 %) |
| RTX 4070 Ti, 12B | 431.3 / 430.7 / 418.9 (-2.9 %) | 1673 / 1647 / 1545 (-7.7 %) | 3475 / 3405 / 3079 (-11.4 %) |
| RTX 4090, 31B | 621.8 / 608.8 (-2.1 %) | 2205 / 2085 (-5.4 %) | 4530 / 4177 (-7.8 %) |

**Measured, quality.** KL divergence from the exact profile, Gemma 4 12B Q4_K_M, mean / median of all positions. Over all pairs
the new kernel stands at -1.6 % by the mean and -1.6 % by the median, over the windows of 32,768 at +0.2 and -0.4 %. A single
mean scatters by 20 %, for a few positions of 7 to 15 nats carry it:

| Text, positions, window | Board | Before | After |
|---|---|---:|---:|
| the model's own dialogues, 84 K, 4,096 | RTX 5090 | 0.00523 / 0.000113 | 0.00525 / 0.000109 |
|  | RTX 4060 Ti | 0.00544 / 0.000120 | 0.00494 / 0.000107 |
|  | RTX 4070 Ti SUPER | 0.00596 / 0.000120 | 0.00498 / 0.000112 |
| the same, 32,768 | RTX 5090 | 0.00594 / 0.000139 | 0.00672 / 0.000134 |
|  | RTX 5070 Ti | 0.00710 / 0.000137 | 0.00543 / 0.000132 |
|  | RTX 4060 Ti | 0.00602 / 0.000130 | 0.00600 / 0.000139 |
|  | RTX 4070 Ti SUPER | 0.00605 / 0.000133 | 0.00733 / 0.000134 |
| another model's dialogues, 88 K, 4,096 | RTX 4070 Ti SUPER | 0.0537 / 0.000965 | 0.0519 / 0.000970 |
| another's, 32,768 | RTX 4070 Ti SUPER | 0.0120 / 0.000602 | 0.0121 / 0.000647 |
| technical English, 267 K, 32,768 | RTX 5090 | 0.397 / 0.00173 | 0.397 / 0.00168 |
| technical English, 246 K, 32,768 | RTX 5090 | 0.361 / 0.00214 | 0.375 / 0.00216 |
| source code, 141 K, 32,768 | RTX 5090 | 0.481 / 0.0349 | 0.467 / 0.0336 |
|  | RTX 4070 Ti SUPER | 0.482 / 0.0361 | 0.503 / 0.0371 |
|  | RTX 4060 Ti | 0.489 / 0.0362 | 0.498 / 0.0363 |
|  | RTX 5070 Ti | 0.520 / 0.0390 | 0.487 / 0.0363 |
| source code, 156 K, 32,768 | RTX 5090 | 0.349 / 0.00418 | 0.352 / 0.00409 |
|  | RTX 4070 Ti SUPER | 0.357 / 0.00406 | 0.347 / 0.00403 |

**Tried and dropped.**

- Q in one digit: 0.0106 / 0.000257 on the first text, twice the kernel before.
- A unit of the weights that is a power of two: the heaviest weight is then rounded like the others, and an RTX 4070 Ti stood at
  0.0066 / 0.000131.
- Q's digits in shared memory instead of registers: past the 99 KiB a CTA may take at heads of 512, and one CTA an SM fewer at
  256.
- Relocatable device code: ptxas kept half of the loop's state on the stack, and an RTX 4070 Ti gained nothing (361 us a call
  for 200). The kernel is compiled whole on every build.
- FP16 in the exact profile. Q K in FP16 products and sums, carried to FP32 every 16 of the head dims, the most often of the
  four steps planned, stands at 0.0049 / 0.000090 from a near-exact reference (weights in two BF16 digits), today's exact
  arithmetic at 0.0032 / 0.000044. Twice the noise at the median: the exact profile keeps BF16 products with FP32 sums.

**The estimate.** `--plan` prices the kernel by its CTAs (`kGemmaPromptCost`, DECISIONS 155).

**Not done.** sm_75 to 88 have no FP8 products and keep their kernel.

**What would reverse it.** A model whose fast profile loses more than 5 % of its KL divergence to this kernel, on two texts.

## 140. The attention, the recurrent state and the small kernels compile whole-program on every tree (24.12, compiled code of three architectures, the ops' times on seven boards)

**Question.** The builds below 120a compile the kernels as relocatable device code (RDC), the 120a build each file whole. Which kernels
need RDC, and what does it cost them?

**Decision.** None needs it: no file calls or reads another's device code. The attention over a KV cache (but Gemma 4's), the
recurrent state, the KV append and the small kernels of `launcher/` move to `ninferno_ops_non_rdc`, the archive that held the NVFP4
kernels of `setmaxnreg`, and compile whole on every tree. The projections, the mixtures and Gemma 4's attention stay as they are.

**Why.** In relocatable code a warp's shuffle is a call, and the registers around it are allocated for one. Attention fills an SM's
register file, so its tiles kept values in local memory inside their loops. Whole, by the compiled code for sm_86 and sm_89:

| Kernel | Registers | Local memory accesses in the loop, all instances | Instructions of the loop |
|---|---:|---:|---:|
| INT8 prompt tile | 253 | 1672 -> 48 | -2 % |
| INT8 prompt tile of Qwen4's sparse attention | 253 | 700 -> 4 | -23 % |
| INT8 verify tiles | 126 | 3718 -> 2552 | 0 % |
| FP8 verify tiles, sm_89 | 197 -> 153 | 1948 -> 0 | -2 % |
| FP8 verify tiles, sm_86 | 253 | 4653 -> 2760 | -1 % |
| K8V4 verify tiles, sm_89 | 207 -> 159 | 2328 -> 0 | +1 % |
| K8V4 verify tiles, sm_86 | 253 | 5937 -> 2772 | -2 % |
| NVFP4 prompt tile | 253 -> 233 | 248 -> 0 | -2 % |
| Merge of a row's split keys | 108 -> 67 | 0 | -17 % |
| A drafter's attention over its context | 253 -> 180 | 4491 -> 12 | -5 .. +223 % |
| Recurrent state, a chunk's steps | 94 -> 60 | 0 | -51 .. -61 % |
| RMSNorm | 48 -> 32 | 0 | -7 % |

**What stays.** Whole, the projections' and the mixtures' 14 000 kernels keep their loops within 1 % by the median and their times: the
best decode route of a cell on an RTX 4070 Ti -0.3 to +2.4 %, by the median 0.0, the ring tile within 0.4 %. A prompt's was slower on
Ada and Ampere when the 120a build was chosen (`ninferno_cuda_archive`). Their compiled facts, route grids and fits are read from
relocatable code, and would all be read again. Gemma 4's attention: -1.6 to +0.8 %.

**Volta's exception.** There prompts over FP8, K8V4 and NVFP4 keys took 46, 51 and 22 % longer whole, and calls of 1 to 64 tokens over
NVFP4 keys 21 %, so on sm_70 these three codecs' kernels stay relocatable. The compiled code does not say why. A warp's shuffle is a call
there in both modes, 301 in the loop of the FP8 prompt tile; whole, that loop has the same 253 registers, 2 % fewer instructions, 137
accesses to local memory for 489 and 13 % fewer cycles in its schedule. What differs is the called routine: the relocatable one yields
before the warp waits for its lanes, the whole one does not. No profile was taken.

**Exam.** The time of a call whole against relocatable, per cent: the median over the cells, and the least and the most. Prompts of 512
to 2048 tokens after 0 to 32K, verify calls of 1 to 64 over 1K to 32K, 16 heads over 4 and over 2:

| Board | Prompt, INT8 keys | Prompt, NVFP4 keys | 1 to 64 tokens, INT8 | FP8 | K8V4 | NVFP4 | BF16 | A drafter's context | Recurrent state |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 4090 | -13.9 (-30 .. -7) | +0.4 (-6 .. +1) | -2.8 (-16 .. +2) | -2.7 (-17 .. +3) | -3.4 (-16 .. +3) | -0.7 (-5 .. +2) | 0.0 (-7 .. +3) | -3.1 (-12 .. -2) | -5.1 (-8 .. -2) |
| RTX 4070 Ti | -10.1 (-13 .. -9) | -2.4 (-6 .. 0) | -3.3 (-15 .. 0) | -5.8 (-21 .. +1) | -4.8 (-17 .. 0) | -1.0 (-7 .. +3) | -0.5 (-9 .. 0) | -1.7 (-7 .. 0) | -3.3 (-4 .. -3) |
| RTX 4060 Ti | -11.4 (-13 .. -10) | -4.6 (-6 .. -3) | -3.7 (-20 .. 0) | -4.3 (-25 .. +1) | -4.0 (-19 .. 0) | -0.8 (-10 .. +1) | -0.3 (-10 .. +4) | -1.9 (-10 .. -1) | -3.2 (-4 .. -3) |
| RTX 3090 | -14.0 (-18 .. -10) | +1.1 (-4 .. +2) | -4.7 (-21 .. 0) | -5.0 (-16 .. +1) | -5.1 (-10 .. +5) | -0.8 (-7 .. +2) | -0.1 (-8 .. +6) | -6.9 (-9 .. -4) | -11.5 (-15 .. -8) |
| RTX 3060 | -11.3 (-14 .. -10) | +1.8 (-4 .. +2) | -6.0 (-19 .. -1) | -5.7 (-18 .. 0) | -6.1 (-12 .. 0) | -1.8 (-8 .. +1) | -0.8 (-9 .. +2) | not read | -3.0 (-4 .. -2) |
| RTX 2080 Ti | -8.1 (-11 .. -6) | +0.5 (-7 .. +1) | -2.4 (-14 .. 0) | -4.1 (-17 .. 0) | -4.4 (-20 .. 0) | -0.3 (-3 .. +2) | -0.4 (-4 .. +1) | not read | -8.2 (-9 .. -8) |
| Quadro GV100 | 0.0 (-1 .. +1) | as before | 0.0 (-4 .. +2) | as before | as before | as before | -1.0 (-10 .. +10) | not read | -12.9 |

BF16, FP8 and K8V4 prompts within 1 % by the median. Whole models over INT8 keys, a prompt of 24 576 tokens in tok/s: Qwen3.8-27B
UD-Q4_K_S 3611 -> 3662 on an RTX 4090 (+1.4 %) and 1670 -> 1692 on an RTX 3090 (+1.3 %), Qwen3.5-9B Q4_K_M 5617 -> 5691 on an RTX 4070 Ti
(+1.3 %). A decode step of one token takes the same time there: the DRAM bounds its attention.

**The choice's numbers** read from the old code are read again, by scripts now, from rows in the repository. The prompt attention's costs
(`fit_attention_tiles.py`) and how fast a token's call reads each KV codec (`fit_kv_read.py`), the op's bench on seven and nine boards; a
census of a whole prompt on an RTX 4070 Ti has the same calls within 2 %, but the first of a prompt. The reading rates had aged by more
than this change: they were read a day before the BF16 kernel's repair on Ampere (#856) and NVFP4's new kernel (#849). The choice held that
an RTX 3090 reads the two at 53 and 36 % of the DRAM's rate; it reads them at 95 and 92 %, and every board from Ampere on does so. Over the
start choices of every board in `gpu_facts.json`, fifteen quantizations of five models, 8K, 32K and 128K of context and 1, 4 and 8 streams
(22 545 cells) one configuration moves: Qwen3.5-9B Q4_K_S at 8K and one stream takes BF16 keys and an FP32 state on Blackwell, as Q4_K_M
does there, for INT8 and FP16: 1.6 % less decode by the estimate, inside the choice's band of 1.7 %, and the more accurate of the two.

**What it costs.** The compile time is the same within 1 % (seven files, 1009 CPU-seconds against 1002). An executable grows by 11 %, 40
MB: whole code is stored uncompressed.

**What would reverse it.** A compiler that keeps relocatable code's shuffles inline: then one mode serves all.

## 141. An INT8 prompt call folds blocks of 2048 keys, so a token's bytes do not follow its call (24.12, the call's time on seven boards)

**Question.** A prompt's end may run beside the decodes of other requests, in one pass over the weights, a few tokens at a time. Its INT8
attention then runs in calls of other widths than a prompt's chunks. How do its keys and values stay the same bytes?

**Decision.** From sm_80 on the prompt kernel folds a row's keys in blocks of 2048, cut by their position in the context alone
(`Int8PromptCuts`), at every width. Two schedules share the blocks: a wide call sweeps them one after another in a CTA, a narrow one runs
them side by side and merges. The cost of both (`kInt8PromptScheduleCost`) picks one; the bytes are the same.
`prefill_attention_ignores_width` says so to the planner.

**Why blocks.** One sweep over all keys, the wide call's order before, gives a narrow call no work to share: 16 tokens over 32K keys took
1395 us for the verify kernel's 72 on an RTX 5090. The verify kernels split the keys by the call's width and the board.

**Exam.** A prompt's call of 1024 tokens after 0 to 20K, against the kernel before, by the median: -0.1 % on an RTX 3060 (-0.8 to +1.9),
-0.4 % on an RTX 3090 (-2.5 to +5.8), -1.1 % on an RTX 4070 Ti (-2.8 to +3.1), -0.9 % on an RTX 4090 (-15.7 to -0.2), +1.0 % on an RTX 5070
Ti (-0.8 to +2.4), +0.5 % on an RTX 5090 (-18.4 to +2.7). The two largest boards run a prompt's first chunk side by side, a sixth sooner. A
narrow call in the prompt profile against the verify kernels of the same width, us, 16 heads over 4:

| Tokens | RTX 4070 Ti, 8K keys | 32K | RTX 5070 Ti, 8K | 32K |
|---:|---:|---:|---:|---:|
| 1 | 46 -> 107 | 156 -> 179 | 31 -> 111 | 96 -> 119 |
| 8 | 57 -> 114 | 166 -> 196 | 39 -> 113 | 104 -> 123 |
| 16 | 68 -> 116 | 197 -> 206 | 49 -> 113 | 139 -> 121 |
| 32 | 116 -> 118 | 389 -> 291 | 80 -> 111 | 260 -> 158 |
| 64 | 240 -> 157 | 877 -> 442 | 143 -> 137 | 502 -> 299 |
| 256 | 1091 -> 514 | 4117 -> 2014 | 533 -> 375 | 1987 -> 1365 |

Up to 8K keys a call of a few tokens pays 40 to 80 us for its bytes, in the exact mode and beside a decode alone: a decode's own calls keep
the verify kernels. From 64 tokens on the prompt profile is the faster one.

**The launch** chooses its CTAs' heights by dealing them to the SMs on paper, once for its own form and once to weigh the two schedules.
Dealt one CTA at a time that took the host a tenth of a millisecond on 170 SMs, at every eager call; the SMs that free together are moved
together now. An eager call of 1024 tokens after 1024 on an RTX 5090 with a warm L2: 382 us before, 144 now, as in a graph.

**The choice's numbers** for an INT8 prompt call (`kAttentionTileCost`) are read again by their script from seven boards' calls of the new
kernel. A key before the chunk keeps its price within 3 %; a CTA's own cost rose to 61 and 68 thousand clocks on Ada and Blackwell, and the
chunk's own keys fell by a third. A board's error by the fit of its generation's others: 13.2 %, from 15.3. None of 22 545 start choices
moves (every board in `gpu_facts.json`, fifteen quantizations, 8K, 32K and 128K of context, 1, 4 and 8 streams).

**What it costs.** Scratch: a sweep's state between two blocks or a narrow call's partials, whichever is more, 26 MB at most for 2048
tokens of 16 heads.

**What would reverse it.** A wide call 2 % slower than one sweep, twice, on two boards.

## 142. Qwen4 in the exact mode: every row of the sparse attention reads its own blocks, and the hyper-connections have one arithmetic at every width (24.12, eight boards, a real Qwen4 on four)

**Question.** With `--activations exact` a token's bytes must not depend on the call that carries it. Qwen4's did (#1652), in two places. A
row of its sparse attention sees at most 513 blocks of four keys, its own choice, and the kernel read the union of its neighbours' choices.
And its hyper-connection mixers (`qwen4_hc_mix`) ran two fused kernels in FP32 at decode widths, a chain through `linear()` with BF16
between the steps at a prompt's. What gives the same bytes at every width, and what does it cost?

**The attention.** Over INT8 keys, from sm_80 on, one kernel at every width and in both activation modes (`row_attention.cuh`): a CTA reads
the blocks of one row for the query heads of one KV head. The kernel that read the union of 8 or 16 rows' blocks no longer runs there; it
stays for BF16 and FP8 keys and for Volta and Turing, which lack the integer MMA. In the default mode a prompt's wide calls over short
contexts keep the dense prompt kernel with the selection as a mask.

**How.** The keys are the MMA's 16 rows and the query heads its 8 columns, so eight heads fill it. The query is encoded as the cache's rows
are, and scores are integer products; a value enters as its code, exactly, and its scale goes with the probabilities. A row's blocks run in
tiles of 32 keys, four tiles a split, and the splits fold in order. A call of a few rows gives each split a CTA, a wide call folds a row's
splits in one: the same sums, the same bytes. Four CTAs share an SM and wait for the memory by turns. The union kernel spent its time on
what a row does not see, in BF16 products: the union of six rows holds 2.3 to 2.8 times the blocks of one.

**Exam, exact mode.** One call with the append, cold L2, us, a row a group in the old kernel (the first repair of #1652) -> now:

| Board | Tokens | 2K keys | 14K | 40K |
|---|---:|---:|---:|---:|
| RTX 5090 | 1 | 24.6 -> 18.3 | 22.6 -> 18.2 | 24.5 -> 18.4 |
| | 6 | 40.9 -> 20.6 | 26.8 -> 20.5 | 27.8 -> 21.9 |
| | 64 | 201 -> 54 | 169 -> 54 | 178 -> 57 |
| | 1024 | 2457 -> 304 | 2586 -> 415 | 2717 -> 423 |
| RTX 4070 Ti SUPER | 1 | 25.7 -> 19.0 | 23.8 -> 19.2 | 24.8 -> 19.3 |
| | 6 | 57.8 -> 24.0 | 57.2 -> 27.5 | 58.8 -> 30.0 |
| | 64 | 472 -> 85 | 415 -> 88 | 457 -> 90 |
| | 1024 | 6208 -> 642 | 6517 -> 884 | 6791 -> 903 |
| RTX 3090 | 1 | 34.6 -> 20.8 | 31.9 -> 21.1 | 33.5 -> 21.3 |
| | 6 | 78.8 -> 28.1 | 75.0 -> 28.0 | 78.0 -> 29.8 |
| | 64 | 580 -> 116 | 516 -> 117 | 538 -> 118 |
| | 1024 | 7091 -> 734 | 7624 -> 1154 | 7963 -> 1179 |

`ninferno_qwen4_qsa_test` holds the bytes: 1200 rows in one call, in calls of 1, 6, 64, 1024, 3 and 17, by the decode Op, and cut in two,
for 16 and 24 heads after 2040, 8000 and 33000 keys, INT8 and FP8.

**Exam, default mode.** Before (the union, or the dense kernel with the mask) -> now, us:

| Board | Tokens | 14K keys | 40K |
|---|---:|---:|---:|
| RTX 5090 | 1 | 18.4 -> 18.2 | 18.8 -> 18.4 |
| | 8 | 32.8 -> 21.2 | 34.8 -> 22.6 |
| | 64 | 706 -> 54 | 119 -> 57 |
| | 1024 | 974 -> 415 | 1328 -> 423 |
| RTX 4090 | 1 | 20.4 -> 17.1 | 21.1 -> 17.1 |
| | 8 | 34.6 -> 25.5 | 35.9 -> 27.2 |
| | 64 | 731 -> 65 | 164 -> 69 |
| | 1024 | 1050 -> 535 | 1615 -> 551 |
| RTX 4070 Ti SUPER | 1 | 25.7 -> 19.2 | 27.2 -> 19.3 |
| | 8 | 57.4 -> 28.9 | 62.4 -> 31.4 |
| | 64 | 707 -> 88 | 262 -> 90 |
| | 1024 | 1897 -> 884 | 3203 -> 903 |
| RTX 3090 | 1 | 30.1 -> 21.1 | 31.2 -> 21.3 |
| | 8 | 51.9 -> 31.0 | 86.2 -> 32.2 |
| | 64 | 994 -> 117 | 312 -> 118 |
| | 1024 | 2781 -> 1154 | 3864 -> 1179 |

With 24 heads (Qwen3.8-Flash-Next) 1024 tokens over 14K keys take 1223 us for 3751 on the RTX 4070 Ti SUPER, one token 23.0 for 25.4. Of
the measured cells one is slower, 8 tokens over 2K keys on an RTX 4060 Ti, 58.5 us for 48.8. How much the rows' choices overlap moves the
new time by up to a third at 128K keys, the old one's threefold; the new one is shorter at each overlap measured.

**The hyper-connections.** The exact mode runs the fused kernels at every width, but on Turing. Two things had made their sums follow the
call: the other form, and the order in which a warp's lanes were added, which went by the number of columns. The order is one now. From 17
columns on tensor cores have tiles of their own, with the same sums in the same order: a CTA takes every row of the down weight by 32
columns of one 512-value slice (`down_wide_kernel`), `down_reduce_kernel` adds the slices up, and the up projection takes 64 channels by 32
columns a CTA. A call of a few dozen columns would leave most SMs of a large board idle so. There the rows go in four bands, a CTA each, and
four warps take the quarters of a slice at the same time where one took them in turn: at 32 columns 23 us for 40 on the RTX 5090. Volta runs
passes of 16 columns side by side: 4499 us a mix of 1024 for the chain's 2277, but 17.7 for 93.7 at one column. Turing keeps the chain at
every width, its `linear()` has tensor cores and the fused kernels have not: 678 us for 6566 at 1024 columns, 35 for 19 at one. The default
mode keeps its form by width. One mix of the exact mode, us, before -> now:

| Board | 1 column | 8 | 32 | 64 | 128 | 1024 |
|---|---:|---:|---:|---:|---:|---:|
| RTX 5090 | 6.9 -> 6.9 | 9.7 -> 9.7 | 16 -> 23 | 24 -> 29 | 41 -> 47 | 279 -> 209 |
| RTX 4090 | 10.9 -> 10.9 | 13.5 -> 13.5 | 20 -> 27 | 29 -> 34 | 50 -> 56 | 408 -> 291 |

**A real Qwen4.** Qwen4-35B-A3B over INT8 keys, before -> now, tokens a second, two starts each way about:

| Board, weights | Mode | Prompt of 24 576 | 40 960 | Decode |
|---|---|---:|---:|---:|
| RTX 5090, UD-IQ3_XXS | exact | 6749 -> 7314 (+8.4 %) | | 275.6 -> 275.5 |
| | default | 14164 -> 15081 (+6.5 %) | | 312.9 -> 312.8 |
| RTX 4090, UD-IQ3_XXS | exact | 5141 -> 5679 (+10.5 %) | | 193.0 -> 195.2 |
| | default | 11223 -> 11774 (+4.9 %) | 10920 -> 11706 (+7.2 %) | 212.0 -> 215.2 |
| RTX 5070 Ti, UD-IQ2_XXS | default | 7196 -> 7681 (+6.7 %) | 6891 -> 7553 (+9.6 %) | 222.7 -> 225.8 |
| RTX 4060 Ti, UD-IQ2_XXS | default | +6.2 % | +8.3 % | +1.7 % |

Those prompts went in chunks of 1024 tokens. In the 4096 that a server's start chooses: RTX 5090 17185 -> 18369 (+6.9 %) and in the exact
mode 7202 -> 8018 (+11.3 %), RTX 4090 13058 -> 13781 (+5.5 %) and 5425 -> 6132 (+13 %). Several conversations in the exact mode with MTP,
512 tokens each: the RTX 5090 goes from 715 to 723 tokens a second at four and from 857 to 898 at eight, a round from 17.5 to 16.8 ms and
from 27.5 to 26.4; the RTX 4090's rounds from 22.3 to 21.8 and from 34.6 to 34.0. From the server's launch to its first answer nothing
moves: 35.6 s and 35.9 on the RTX 5090 at an install's first two starts, 20.0 and 19.9 from the third; 134 and 133 on the RTX 4060 Ti, 75
and 72.

**What got slower.** A prompt's last piece of 17 to about 150 tokens in the exact mode, by its mixes; a prompt has one such call or none.
After 2048 tokens, ms, before -> now:

| Board | 24 tokens | 32 | 64 | 96 | 128 | 256 | A whole chunk of 1024 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 5090 | 13.3 -> 13.6 | 15.0 -> 15.8 | 20.6 -> 20.9 | 26.6 -> 27.4 | 31.4 -> 31.4 | 50.1 -> 47.9 | 152 -> 140 |
| RTX 4090 | 15.8 -> 16.5 | 17.6 -> 18.5 | 25.0 -> 25.5 | 32.3 -> 33.3 | 38.4 -> 38.5 | 62.3 -> 60.9 | 199 -> 180 |

The bytes, on the RTX 5070 Ti in the exact mode: 64 tokens after 2100, scored 1, 6, 17, 64, 128 to a call and in a prompt's chunk, have the
same 545 intermediates of every layer; two to eight conversations at once, greedy and sampled, with MTP, 70 answers of up to 96 tokens, are
those each gives alone. KLD against the exact mode over FP8 keys, 261 161 tokens: the default mode over INT8 keys 0.0061 before and after,
the exact one 0.0041 before and 0.0040 after. `ninferno_qwen4_exact_calls_test` holds the promise on a small Qwen4 of random weights that it
makes and converts: the same log-probabilities at six widths over INT8 and FP8 keys, and the same answers alone, four and eight at once,
plain and with MTP. The exact mode refuses BF16 keys, as before.

**The forecast and the model.** The attention call of a layer in the default mode, us, before -> now: the median over the ten sparse layers
of a real Qwen4 (nsys, a prompt of 22 528 tokens in chunks of 1024, then 48 steps). The last column is the time the whole prompt lost: as
the kernel's bench (`ninferno_qwen4_qsa_test --bench`) foretold it, as the calls sum up, as the clock shows it.

| Board | A chunk at 8K keys | at 22K | A step after 7K | after 22K | Prompt, ms: bench, calls, clock |
|---|---:|---:|---:|---:|---:|
| RTX 5090 | 584 -> 448 | 1441 -> 459 | 14.9 -> 14.9 | 15.5 -> 15.7 | 95, 86, 84 |
| RTX 4090 | 590 -> 515 | 1528 -> 531 | 19.6 -> 14.4 | 20.1 -> 15.0 | 87, 81, 83 |
| RTX 4060 Ti | 2163 -> 1664 | 5675 -> 1683 | 32.8 -> 18.8 | 33.6 -> 19.4 | 358, 348, 334 |

**Where the dense kernel stays** (`dense_masked_takes`). Its launch is a makespan of sweeps, S, that its own layout gives
(`int8_prompt_fast_layout`: CTAs of 128 rows, one an SM), each over the N visible keys, N - W / 2 on average in a chunk of W rows. The row
kernel's time follows the rows an SM and a row's own keys, 2052 at most. So the dense kernel runs while 2.65 x S x (N - W / 2) < W / SMs x
min(N, 2052), up to about 6K keys; both times follow the SM's clock, and the board enters by its SMs alone. The bench of seven boards gives
2.8 for the one number: over its 237 cells of 64 to 2048 tokens and 3K to 14K keys the rule then loses 0.16 % to the better kernel by the
mean and 9 % at worst; the law before it, of two numbers, a key's cost and a wave's keys, lost 0.21 % and 24 %, the row kernel alone 15 %.
In the model's calls the rows are 3 to 8 % dearer against a sweep than in the bench (the table's three boards), and at 2.8 the RTX 5090 left
the dense kernel a chunk too soon, 437 us for 378 at 5K keys. With the cells corrected so, 2.65 loses 0.26 % and 17 %, 2.8 loses 0.31 % and
17 %.

**What was tried and lost.** Tiles of 64 keys at fixed places, the dense kernel's, for all rows, those no row admits skipped: byte-equal
too, but on an RTX 4070 Ti 49 to 123 us for one token and 4559 us for 1024 over 14K keys. A split's four tiles loaded at once: one token +7
%, 16 tokens twice as long, for one CTA an SM. The query heads as the MMA's rows: 8 heads fill half of it, 1024 tokens +18 %. For the
hyper-connections, the chain at every width: the exact mode's decode fell from 278 to 237 tokens a second on the RTX 5090 (to 256 with its
small kernels launched early), from 193 to 185 on the RTX 4090. The narrow tiles in passes side by side: 514 us a mix of 1024 columns on the
RTX 5090, 503 on the RTX 4090.

**What is open.** The wide tiles are not the default mode's: its chain takes 145 us a mix of 1024 columns on the RTX 5090 and 235 on the RTX
4090, a fifth of a prompt's time. On the RTX 4090 the tiles issue 0.9 of 4 instructions a clock; the pipes they need are busy a sixth of the
time.

**What would reverse it.** A row whose bytes follow the call, or a call at a measured width 2 % slower than the union kernel's, twice.

## 143. A decode graph's INT8 attention has one CTA an SM, which reads its rows at once (24.12, the call's time and bytes on ten boards, rounds of two models on three)

**Question.** At 512 keys a decode call of eight tokens over an INT8 cache took 26 us on an RTX 5090, one of 8000 keys 39. The keys are a
tenth of the first. What is the rest, and who needs it?

**Decision.** The call of a decode graph (1 to 8 tokens) has as many CTAs as SMs, one on each, and a CTA has all it reads before its first
key on its way at once: Q's rows, the new keys and values, the pages, the first key tile. The build keeps the tile of two CTAs an SM for the
calls that would not fill the SMs so: several sequences whose KV heads do not divide them (`causal_wave_fills`, `kUnevenWaveKeyTiles`), and
on Ampere a window too deep for the SMs (`kOneCtaKeyTiles`). Wider calls and the invariant route profile keep that tile everywhere: the
order of its sums is in the profile's bytes. Volta keeps it, Turing never had room for two.

**Why.** Before it reads a key, every CTA brings Q into the cache's codes and writes the new keys and values into the cache. Its warps did
so row by row: a read, the transform's shuffles, four maxima over the warp, a store, then the next row. At eight tokens that is eight rows
and six pairs of a new token and a group in turn, each with its own wait for the L2, and the first key tile was asked for after the last of
them. Two CTAs an SM did it twice an SM; on Turing, whose 64 KiB hold one, in two waves.

- A warp now issues all its loads, then the shuffles of all its rows step by step, and the first key tile is on its way before Q's rows are
  back (not where the call writes into that tile).
- One CTA an SM of 8, 16, 12 and 16 warps for one to four row tiles does the work once, and has the tile behind the one on its way come to
  the L2 (32-key tiles; of 64 keys from GDDR7 on: on an RTX 4060 Ti 3 % slower, on an RTX 5070 Ti 4 % faster at 28 thousand keys).
- It leaves the weight walk's companion its registers (`launch_threads_beside_companion`): two CTAs an SM of 126 registers a thread fill the
  register file, and beside the companion one of them waited for the other.

**Exam.** One call with its merge, us, before / after, 24 heads over 4, one sequence:

| Board, 1 token | 512 keys | 2000 | 8000 | 28 000 |
|---|---:|---:|---:|---:|
| RTX 5090 | 10.2 / 10.2 | 12.3 / 10.2 | 20.5 / 18.4 | 47.1 / 47.1 |
| RTX 5070 Ti | 10.2 / 10.2 | 14.3 / 12.3 | 30.7 / 28.7 | 81.9 / 79.9 |
| RTX 4090 | 12.3 / 10.2 | 15.4 / 12.3 | 28.7 / 26.6 | 73.7 / 70.7 |
| RTX 4070 Ti SUPER | 12.3 / 10.2 | 17.4 / 14.3 | 36.9 / 35.8 | 105.5 / 104.4 |
| RTX 4070 Ti | 12.3 / 10.2 | 19.5 / 17.4 | 46.1 / 44.0 | 135.2 / 135.2 |
| RTX 4060 Ti | 13.3 / 12.3 | 25.6 / 23.6 | 71.7 / 71.7 | 227.3 / 228.4 |
| RTX 3090 | 14.3 / 12.3 | 18.4 / 16.4 | 35.8 / 31.7 | 87.0 / 82.9 |
| RTX 3060 | 16.4 / 14.3 | 27.6 / 24.6 | 64.5 / 63.5 | 192.5 / 189.4 |
| RTX 2080 Ti | 22.4 / 15.7 | 30.1 / 23.7 | 67.6 / 54.3 | 168.4 / 155.7 |
| Quadro GV100 | 26.6 / 21.5 | 31.7 / 28.7 | 54.3 / 52.2 | 117.8 / 117.8 |

| 5 tokens | 512 keys | 2000 | 8000 | 28 000 |
|---|---:|---:|---:|---:|
| RTX 5090 | 16.4 / 12.3 | 18.1 / 14.3 | 26.6 / 22.5 | 55.3 / 49.2 |
| RTX 5070 Ti | 16.4 / 14.3 | 20.5 / 16.4 | 38.9 / 32.8 | 90.1 / 84.0 |
| RTX 4090 | 19.5 / 15.4 | 23.6 / 19.5 | 37.9 / 31.7 | 82.9 / 77.8 |
| RTX 4070 Ti SUPER | 19.5 / 15.4 | 24.6 / 21.5 | 47.1 / 41.0 | 113.7 / 108.5 |
| RTX 4070 Ti | 18.4 / 15.4 | 28.7 / 22.5 | 53.2 / 49.2 | 144.4 / 140.3 |
| RTX 4060 Ti | 22.5 / 18.4 | 33.8 / 28.7 | 79.9 / 77.8 | 235.5 / 235.5 |
| RTX 3090 | 24.6 / 19.5 | 31.7 / 25.6 | 50.2 / 47.1 | 107.5 / 102.4 |
| RTX 3060 | 32.8 / 24.6 | 44.0 / 38.9 | 90.1 / 90.1 | 249.9 / 249.9 |
| RTX 2080 Ti | 36.9 / 24.6 | 52.5 / 36.7 | 102.2 / 73.7 | 238.2 / 196.1 |
| Quadro GV100 | 47.1 / 38.9 | 51.2 / 47.2 | 82.9 / 77.8 | 154.6 / 153.6 |

| 8 tokens | 512 keys | 2000 | 8000 | 28 000 |
|---|---:|---:|---:|---:|
| RTX 5090 | 26.6 / 16.4 | 28.7 / 18.4 | 38.9 / 26.6 | 67.6 / 55.0 |
| RTX 5070 Ti | 26.3 / 16.4 | 30.7 / 22.5 | 51.2 / 38.9 | 104.4 / 96.3 |
| RTX 4090 | 22.5 / 19.5 | 30.7 / 26.6 | 56.3 / 39.9 | 100.4 / 84.0 |
| RTX 4070 Ti SUPER | 27.6 / 20.5 | 33.8 / 27.6 | 57.3 / 51.2 | 126.0 / 126.0 |
| RTX 4070 Ti | 27.6 / 20.5 | 36.9 / 28.7 | 65.5 / 55.3 | 156.7 / 146.4 |
| RTX 4060 Ti | 32.8 / 23.6 | 43.0 / 33.8 | 90.1 / 85.0 | 247.8 / 238.6 |
| RTX 3090 | 35.8 / 25.6 | 46.1 / 33.8 | 72.2 / 58.4 | 141.8 / 141.3 |
| RTX 3060 | 47.1 / 32.8 | 58.4 / 50.2 | 119.8 / 120.8 | 325.7 / 331.3 |
| RTX 2080 Ti | 57.3 / 34.8 | 85.7 / 50.9 | 159.6 / 98.3 | 354.3 / 254.4 |
| Quadro GV100 | 79.9 / 64.5 | 139.3 / 128.0 | 227.3 / 225.3 | 534.5 / 534.5 |

The mean over 1 to 8 tokens and these windows, per cent, by geometry: 24 heads over 4 -29 on an RTX 2080 Ti, -16 on an RTX 4090, -15 on an
RTX 5070 Ti, -13, -9 and -6 on an RTX 4070 Ti, 4060 Ti and 3060; 16 over 2, 16 over 4 and 8 over 2 -17 to -27, -14, -8 to -11, -8 to -11, -6
and -6 to -9 there. Of 768 cells the most any lost is 1 to 3 %: 6 to 8 tokens past 8 thousand keys on the RTX 3060, which keeps two CTAs an
SM there.

Several sequences of eight tokens, 24 heads over 4: on an RTX 5090 four of 512 keys each 28.7 -> 20.2 us and of 28 thousand 182 -> 164,
eight 34.8 -> 24.6 and 336 -> 317; on an RTX 4090 four 43.0 -> 27.6 and 299 -> 274, eight 57.3 -> 34.8 and 548 -> 527. The boards whose SMs
such a call does not fill keep two CTAs an SM and gain from the start alone: up to 15 % on an RTX 4070 Ti, 4060 Ti, 3090 and 3060, and never
more than 1.5 % the other way.

A wave that leaves SMs idle pays for them where its CTAs are busy to the end: three and four row tiles over a deep window. On an RTX 5070 Ti
the wave of two, four or eight sequences takes 64 of 70 SMs. Eight tokens of 512 keys each gain by it all the same (28.7 -> 20.5, 34.8 ->
26.3 and 46.8 -> 36.9 us); of 28 thousand keys each they lost 2, 2 and 5 %. So past 75 key tiles an SM such a call takes a wave that leaves
no more than a fifteenth of the SMs, or two CTAs an SM (`kUnevenWaveKeyTiles`): 184 -> 184, 354 -> 352 and 678 -> 680 us.

**Bytes.** The invariant profile's outputs and caches are the same in 144 of 144 cells on every board (four geometries, 1 to 8 and 12
tokens, 40 to 9000 keys). In the default profile the caches are the same, and an output differs where the count of splits did, as it does
between boards. A further token of the window takes the time it took (RTX 4090 2.25 -> 2.23 ns, RTX 5090 1.30 -> 1.29, RTX 2080 Ti 5.03 ->
5.04): the choice's reading rates stay.

**Quality.** Qwen3.5-9B Q4_K_M by calls of 8, 5 and 1 tokens over an INT8 cache, against its exact prompt pass over a BF16 cache, four texts
of 33 KB (9 KB at one token): the mean KLD is 0.00152 -> 0.00165, 0.00183 -> 0.00180 and 0.00157 -> 0.00151, the paired difference below its
standard error or as large (0.00016, 0.00040 and 0.00005); the medians stay at 0.0004, as many positions are better as worse, and the first
token agrees at 98.5 % of them both ways.

**Rounds**, ms, one conversation, speculation as chosen. Qwen3.8-27B UD-Q4_K_S on an RTX 5090: short chats 14.00 -> 13.90 (-0.7 %), 7.8
thousand tokens 14.44 -> 14.20 (-1.7 %), 28 thousand 14.87 -> 14.63 (-1.6 %); on an RTX 4090 over an INT8 cache 22.00 -> 21.99, 22.90 ->
22.51 (-1.7 %) and 23.69 -> 23.41 (-1.2 %). Qwen3.5-9B UD-Q4_K_XL on an RTX 2080 Ti: 18.06 -> 18.06 and at 6.6 thousand 19.92 -> 19.71 (-1.1
%). Four short conversations at once take the same time on both boards, 18.7 and 28.6 ms.

**Tried and left.**
- The new start in the tile of two CTAs an SM. Beside the companion they have 96 registers a thread: 1 to 3 % slower at 28 thousand keys on
  Ada. On Turing two waves with a start of twice the code: 2 to 8 % slower at 2 to 5 tokens.
- One CTA an SM everywhere on Ampere: a quarter slower at 28 thousand keys on an RTX 3060.
- Two tiles ahead in the L2: nothing. The tile ahead in the tile of two CTAs an SM: 1 to 3 us slower on Ada.
- The rows in one short loop: half the code, 1 to 2 us slower at 6 to 8 tokens on Ada and Ampere.
- More splits than one wave's for several sequences: slower at every window but on 60 SMs with 8.

The rule that gave three row tiles twelve warps on the boards nearest an RTX 4090, an A100 and an A10 (`kWideGroupedPays`) goes: from sm_75
on that is the tile. No A100 and no A10 was at hand.

**What it costs.** The code of a tile, 40 to 70 KB on sm_75. The server grows by 5.5 MB of 1366 on Blackwell and by 2 of 423 on Ada.

**What would reverse it.** A board on which two CTAs an SM serve a decode's window 2 % faster, twice: it takes a bound as Ampere's.

## 144. RTX 30 multiplies Gemma 4's one-byte rows as they lie, in int8, and keeps them by default (24.12, calls on two boards, requests, answers at 1 to 8 streams, memory, KL divergence)

**Question.** RTX 30 has no FP8 product. A prompt's attention over Gemma 4's rows ran in BF16 there, and over int8 rows (`--kv-dtype fp8`)
too, each code widened first: 1,024 tokens after 7K took 17.5 ms a full layer of the 12B on an RTX 3060, and a prompt of 20K tokens 15.7 s.
RTX 40 and 50 multiply E4M3 codes as they lie since DECISIONS 139. Can RTX 30 do that with int8 ones, and should it then keep them?

**Decision.** Yes and yes.

1. *The prompt's kernel*, `gemma4/prompt_int8.cuh`, in the walk, the blocks and the two forms of DECISIONS 155 and 170. The scores are exact
   int32 sums of Q's codes by K's. The weights are codes of eight bits, a tile's largest is 255, and their products with V's codes are exact as
   well: a tile's sums join its row's FP32 ones in the order of the text. A row's bytes depend on its text alone, on every board and in every call.
2. *The answer's.* A decode or verify call over these rows runs on the narrow form of the same kernel, items of 16 rows, an SM each, over splits of
   the keys whose sums the decode kernel's combine joins. The decode kernel widens every code before it multiplies: a tile of 32 keys takes it 7.5
   to 9.3 thousand clocks at 512 values a head, the line of stages 1.44. With it alone a verify round after 20K tokens was 1.5 % longer over
   one-byte rows than over BF16 ones on an RTX 3060. Now no width of either layer is slower than over BF16.
3. *The rows.* A row has one scale. Q's and K's rows hold a few values of 5 to 19 times their root mean square, and one scale rounds all the
   others by those. So K is stored in the Walsh-Hadamard basis (`Gemma4KvLayer::turned`) and Q is taken there too. The transform is orthogonal,
   every score stays what it is, and the codes are two to three times closer to the rows. Every reader of the rows gets Q in the same basis.
4. *The default.* One-byte rows are the default of the family, E2B and E4B among it, on every board whose engine has a kernel that multiplies
   their codes as they lie, that is from sm_80 on. "BF16 where the hardware has no FP8" was an exception to that, and it goes. `--activations exact` keeps BF16 on
   RTX 30, and so does Turing, which has no such kernel. The common rule of choice does not weigh Gemma 4 on any board: it has no accuracy
   terms for the family, so `--plan` names the family's defaults on an RTX 4090 and 5090 too. #1700 is to measure them.

**The width rule** of a prompt's call is DECISIONS 170's but for a full layer, where a wave of items of 16 rows takes three fifths of the time of
one of 64, not two. In 56 calls timed both ways on the RTX 3060 and 3090 the rule picks the faster form of all.

**The splits of an answer's call** (`gemma4_step_splits`). As many as let the items of the whole call, over its KV heads and requests, run at once,
one an SM, but

- a sliding layer's have two tiles at least;
- a full layer's first items, one of each KV head and request, read at the DRAM's rate from 9/20 of the SMs on. The best counts for one token of the
  12B were 11 to 13 of 28 on the RTX 3060 and 28 to 42 of 82 on the 3090, after 1K tokens as after 64K. Every split past them is 32 KB of sums to
  write and to join: all 28 SMs took 38.3 us after 8K where 12 take 35.2;
- where a full layer's items would fill less than 7/10 of the SMs over the waves they take, an item is cut into up to three.

Over 231 calls of 1 to 8 requests, 1 to 6 tokens after 128 to 16K, timed on both boards at up to eight counts each, the rule is 1.9 % off the best on
average. The first version gave each request the splits of all the SMs: 25 % off on average, 42 % at eight requests, which then took eight waves of
CTAs of one or two tiles. The calls of eight requests were still faster than over BF16, but 192 short requests with drafts wrote 1.7 % fewer
tokens a second on the RTX 3090 than over BF16 rows; now they write 4.8 % more.

**Measured, a call.** us, over BF16 rows with the kernels before → over one-byte rows with these. The 12B's full layer (512 values a head, 16
query heads on one KV head) and the 26B-A4B's sliding one, whose shape the 12B's has:

| Layer, tokens after | RTX 3060 | RTX 3090 |
|---|---:|---:|
| sliding, 1,024 after 4,096 | 1,059 → 377 | 428 → 162 |
| sliding, 64 after 4,096 | 117 → 54.6 | 87.9 → 23.0 |
| sliding, 17 after 4,096 | 91.2 → 23.7 | 88.4 → 21.8 |
| full, 1,024 at the start | 1,198 → 387 | 428 → 147 |
| full, 1,024 after 1,024 | 3,529 → 978 | 1,290 → 389 |
| full, 1,024 after 7,168 | 17,547 → 4,526 | 6,732 → 1,723 |
| full, 1,024 after 23,552 | 54,906 → 13,845 | 21,254 → 5,211 |
| full, 256 after 8,192 | 5,732 → 1,306 | 2,205 → 539 |
| full, 64 after 8,192 | 2,225 → 388 | 1,089 → 138 |
| full, 17 after 8,192 | 1,136 → 126 | 1,087 → 70.8 |
| full, 17 after 24,576 | 3,397 → 379 | 3,248 → 132 |
| *an answer's:* sliding, 1 after 256 | 11.7 → 9.2 | 7.8 → 7.5 |
| sliding, 1 after 4,096 | 30.4 → 19.8 | 15.2 → 11.3 |
| sliding, 6 after 4,096 | 35.0 → 23.6 | 17.7 → 12.2 |
| sliding, 16 after 4,096 | 41.5 → 32.6 | 22.6 → 14.8 |
| full, 1 after 1,024 | 14.1 → 10.4 | 9.2 → 8.5 |
| full, 1 after 8,192 | 59.4 → 35.2 | 29.0 → 20.7 |
| full, 6 after 8,192 | 138 → 81.3 | 53.8 → 35.0 |
| full, 16 after 8,192 | 395 → 227 | 126 → 75.3 |
| full, 1 after 24,576 | 159 → 84.9 | 70.1 → 41.1 |
| full, 6 after 24,576 | 387 → 212 | 139 → 83.2 |
| *eight requests at once:* sliding, 1 after 1,024 | 222 → 121 | 94.9 → 46.9 |
| sliding, 4 after 1,024 | 241 → 131 | 111 → 50.9 |
| full, 1 after 1,024 | 87.1 → 41.6 | 44.4 → 21.0 |
| full, 4 after 1,024 | 159 → 93.2 | 112 → 31.7 |
| full, 1 after 8,192 | 462 → 215 | 207 → 89.4 |
| full, 4 after 8,192 | 751 → 451 | 322 → 146 |

One token of the 12B's full layer after 64K takes 209 and 91.1 us, 339 and 837 GB/s: 94 and 89 % of the DRAM's rate.

**Measured, a request.** Gemma 4 12B Q4_K_M, ms to the first token, BF16 → one-byte rows, plain decode, the least of
three or four servers a side in turns (both boards' hosts had other work):

| Prompt | RTX 3060 | RTX 3090 |
|---|---:|---:|
| 1,223 | 800 → 754 | 328 → 301 |
| 5,623 | 3,686 → 3,323 | 1,421 → 1,262 |
| 11,223 | 7,952 → 6,782 | 3,013 → 2,539 |
| 20,023 | 15,733 → 12,447 | 6,037 → 4,677 |
| 47 new after 7,016 cached | 104 → 85 | 90 → 63 |
| 143 new after 7,016 | 197 → 157 | 119 → 85 |
| 47 new after 20,016 | 137 → 105 | 128 → 75 |
| 143 new after 20,016 | 265 → 191 | 157 → 107 |

**Measured, the answer.** Tokens a second over all streams, plain decode, prompts of 1,000 tokens (2,000 for one stream):

| Model, streams, room | RTX 3060 | RTX 3090 |
|---|---:|---:|
| 12B, 1 | 42.4 → 42.5 | 97.7 → 99.1 |
| 12B, 4, a server for 4 of 4,096 tokens | 136.9 → 145.8 | |
| 12B, 4, a server for 8 of 4,096 | 76.8 → 147.6 | 310.7 → 346.2 |
| 12B, 8, the same | 96.3 → 256.9 | 518.4 → 600.3 |
| 26B-A4B UD-Q4_K_XL, 1 / 4 / 8, for 8 of 8,192 | | 182.5 / 437.0 / 636.9 → 184.3 / 469.7 / 701.9 |

E4B Q4_K_M on the RTX 3060, a server for 8 of 8,192 tokens with its own settings, prompts of about 1,000 tokens and answers of 200, the reading of
the prompts included: 86.1 / 231.7 / 324.4 → 86.7 / 242.4 / 346.8 for 1 / 4 / 8 streams, and 5,697 → 4,479 MiB of the card.

With the default speculation (`mtp:5`), one stream, ms a round: 27.8 → 27.7 after a short text and 32.8 → 30.5 after 20K tokens on the RTX 3060,
12.6 → 12.5 and 14.5 → 13.5 on the RTX 3090. Eight streams, 192 different requests of a line each, answers of 256: 490.0 → 506.5 tokens a second and
1,099 → 1,152. Accepted drafts: 56.7 → 56.8 % on both.

- *Where 96 → 257 comes from.* Mostly not from the kernel but from memory. Beside the 12B's weights an RTX 3060 has 5 GiB. Every stream holds the window
  of the 40 sliding layers, 0.39 GiB in BF16, and so does every cached state. Eight and three of them leave BF16 room for the full layers' rows of
  one context of 4,096 tokens, so three requests of 1,174 tokens run and the others wait; four streams on that server write 77. One-byte rows
  take half: all eight contexts fit, with 13 cached states. On a server for four, where BF16 fits too, four streams gain 6.5 %, on the RTX
  3090 four gain 11 % and eight 16 %: that is the kernel.
- *Why one stream gains nothing on the RTX 3060.* It writes at the board's power limit, 170 W. Under nsys, which spreads the kernels out, a token's
  kernels take 28.97 ms and not 29.55, and the answer is 2.2 % faster; without it the board gives the time back in clocks.

**Measured, memory.** Tokens of KV cache in all, by `--plan` on a card with nothing else on it, master `ced0722ec` → this change. The weights leave
4.86 GiB of the RTX 3060 free, and of the RTX 3090 16.7 (12B), 7.5 (26B-A4B) and 5.8 GiB (31B):

| Model, streams | RTX 3060 (12 GB) | RTX 3090 (24 GB) |
|---|---:|---:|
| 12B Q4_K_M, 1 | 251,008 → 262,144, the model's limit | 262,144, both |
| 4 | 162,752 → 311,680 | 808,512 → 1,048,576 |
| 8 | 50,496 → 262,144 | 623,424 → 1,617,088 |
| 26B-A4B UD-Q4_K_XL, 1 | | 262,144, both |
| 4 | | 262,144 → 596,992 |
| 8 | | 240,384 → 460,352 |
| 31B UD-Q4_K_XL, 1 | | 52,736 → 115,072 |
| 4 | | 13,184 → 74,624 |
| 8 | | 21,184 → 20,288, one-byte rows on both |

One stream of the 12B leaves 1.65 GiB of the RTX 3060 free, not 0.06. For eight streams of the 31B master takes one-byte rows by itself. The
servers started on that RTX 3060 for one, four and eight streams hold 251,008 → 262,144, 155,840 → 339,904 and 40,640 → 262,144 tokens. A
stream's own context, as an automatic start counts it before it loads the weights (`--plan --no-load`, which reckons with 0.3 to 0.9 GiB less):
for four streams 8,192 → 65,536 (12B, RTX 3060), 196,608 → 262,144 (12B, RTX 3090) and 49,152 → 131,072 (26B-A4B); for eight 65,536 → 131,072
and 12,288 → 49,152 on the RTX 3090.

**Measured, the start.** Launch to the first answer, 12B Q4_K_M, in turns: 53.1 and 55.7 → 51.1 s on the RTX 3060, 22.8 to 23.3 → 21.8 to 22.5 s on
the RTX 3090.

**Measured, quality.** KL divergence from the exact profile, mean / median of all positions, windows of 4,096 tokens but the third. A single mean
scatters by 20 % (DECISIONS 155).

| Model, text | Board | fast, BF16 rows | fast, one-byte rows |
|---|---|---:|---:|
| 12B Q4_K_M, its own dialogues | RTX 3060 | 0.0028 / 0.000026 | 0.0039 / 0.000043 |
| 12B, another model's dialogues | RTX 3060 | 0.0265 / 0.00024 | 0.0368 / 0.00042 |
| 12B, its own, windows of 32,768 | RTX 3060 | 0.0025 / 0.000024 | 0.0035 / 0.000040 |
| E4B Q4_K_M, the same dialogues | RTX 3060 | 0.00064 / 0.000089 | 0.00068 / 0.000105 |
| 26B-A4B UD-Q4_K_XL, its own | RTX 3090 | 0.0064 / 0.000075 | 0.0071 / 0.000084 |
| 26B-A4B, another model's | RTX 3090 | 0.0219 / 0.00039 | 0.0224 / 0.00042 |
| *for comparison, E4M3 rows:* 12B, its own | RTX 4090 | 0.0028 / 0.000026 | 0.0068 / 0.000057 |
| 12B, another model's | RTX 4090 | 0.0265 / 0.00024 | 0.0432 / 0.00055 |
| 26B-A4B, its own | RTX 4090 | 0.0064 / 0.000075 | 0.0074 / 0.000095 |
| 26B-A4B, another model's | RTX 4090 | 0.0219 / 0.00039 | 0.0228 / 0.00044 |

One scale a row and eight bits in the turned basis lose about half of what E4M3 loses in the basis the rows came in: by the median 0.45 to 0.6 of it on the
four texts of the 12B and the 26B-A4B. RTX 40 and 50, where E4M3 rows are the default since DECISIONS 139, multiply int8 codes as fast; #1700 is to compare the two there.

**Tried and dropped.**

- The products over rows in the basis they came in: the codes are two to three times farther from the rows, and the products of two such
  codes add up both errors.
- ptxas's default optimization for this kernel: it hoists the loads over the 128 registers of the rows' sums and spills. `sources.cmake` builds
  it with `-O1` on sm_80 to sm_88.
- E4M3's rule of the width, one wave of 16 rows for two and a half of 64: 32 tokens after 8K took 399 us instead of 254 on an RTX 3060.
- A split for every SM: above.

**The estimate.** `kGemmaPromptCost` has a ga10x row, fitted to 76 calls on the two boards. On the calls it was fitted to it is off by 3.8 % in the
root mean square for the sliding layers and 4.7 % for the full ones. By the other board's calls alone (`fit_gemma_prompt.py --holdout`) the RTX
3060 is off by 5.8 and 4.6 %, the RTX 3090 by 6.7 and 6.4 %, the furthest calls by -12.9 and +16.3 %; there is no third RTX 30 board. Each board
of the seven by the fit of its generation's others: 6.9 %, -16 to +22 %. `kKvSmRate` has these rows at the DRAM's rate for the family's three
geometries; the old decode kernel's 4.43 bytes a clock stands for `--activations exact`, which keeps that kernel.

**BF16 rows.** What the kernels of coded rows take of the workspace is asked for only where the rows are coded
(`Gemma4AttentionEnvelope::coded_rows`): the partial sums of a round of 16 tokens over the 12B's full layer are 6.1 MB on an RTX 3060 and 17.4 on
an RTX 3090, over BF16 rows 1.8 and 5.4. Asked for always, they cost a start with `--kv-dtype bf16` on the RTX 3060 a rung: 220,416 tokens for one
request of the 12B instead of 230,144, both by `--plan --no-load`.

**The walk's key.** The prompt kernels of both formats share `prompt_walk.cuh`, and nvcc 13.4 orders a kernel's instructions by how the first key of
a tile is written there. Through a member function the sliding layers of the 26B-A4B and 31B took 3 to 7 % longer over E4M3 rows (RTX 4060 Ti and
4090); written out, the full layers took 0.4 to 0.9 % longer over int8 rows and 64 tokens of a sliding one 5 % on the RTX 3090 (0.9 % less on the RTX
3060). Each format has its own form. The kernels of sm_89 are the ones before this change, instruction by instruction.

**What it costs.** The keys and queries go through the transform: 0.5 to 0.6 us a layer (`qkv_prepare`), 28 us a token of the 12B on the RTX 3090,
less than the attention gives back at any length. A kernel of 770 lines, compiled for RTX 30 alone. The last bits of an answer follow the
board's SMs and the number of requests in the step, as the splits do; a prompt's rows do not, and `exact` keeps the kernels it had.

**What would reverse it.** Accuracy terms (#1700) by which the rows lose more in answers than they save, on RTX 40 as well as here; or an
answer that is slower with them.

## 145. The exact profile's decode attention sums its values in sixteen chains side by side (24.12, the call's time and bytes on eight boards, rounds of two models on four)

**Question.** Under `--activations exact` an attention call of a few hundred keys took 50 to 80 us on every board, four to six times what
the default profile needs. Its keys are read in 2. What is the rest?

**Decision.** There a call of 1 to 16 tokens, a decode's or a verify's, takes a kernel of its own, `causal_cache/narrow_split.cuh`, which
gives the bytes of the tile that wider calls keep. That tile keeps some of the narrow calls as well, those with its CTAs full of rows and a
deep window: over INT8 keys where the call takes the new kernel more than 4.5 turns of the card (3 on Blackwell) for each turn of the other
tile, over BF16 keys on sm_89 past twenty turns.

**Why.** The profile splits a window every 512 keys at least, wherever the call comes from. So a short window is one split a KV head, and
the tile works through its sixteen key tiles one after another, each with its reads, its barriers and its waits. It has to: a key tile's
weights are taken against the largest score so far, the value sums are FP32 additions in the order of the keys, and both orders are in the
bytes.

But few of its operations need the ones before. Scores depend on no order. The largest score so far is that of the tiles before and one's
own. And the value sums of different head dims never meet. The new kernel has sixteen query rows of a split a CTA, and in it sixteen warps:

- Each takes the scores of 32 of 512 keys, all at the same time, and leaves its largest for the others.
- Each finds the base of its own keys from those, and leaves their weights, the rescale factor and their sum.
- Each then sums sixteen of the 256 head dims over the 512 keys, in their order. The chain is still one of the split's length, but of four
  MMAs a step of 32 keys, with the values on their way eight steps (BF16: four) ahead.

A call over INT8 keys also writes its new keys itself, in every CTA that reads them, the same bytes. The append's own kernel before it cost
3 us.

**Exam.** One call with its merge, us, exact before → after, and the default profile in brackets, 24 heads over 4, one sequence:

INT8 keys, 1 token:

| Board | 512 keys | 2 000 keys | 8 000 keys | 28 000 keys |
|---|---:|---:|---:|---:|
| RTX 5090 | 55 → 16 (8) | 55 → 16 (10) | 55 → 20 (18) | 68 → 47 (45) |
| RTX 5070 Ti | 55 → 16 (8) | 55 → 16 (12) | 57 → 29 (29) | 121 → 82 (79) |
| RTX 4090 | 52 → 15 (10) | 52 → 16 (12) | 53 → 26 (27) | 85 → 73 (70) |
| RTX 4070 Ti SUPER | 52 → 16 (10) | 53 → 17 (14) | 55 → 36 (35) | 135 → 105 (102) |
| RTX 4070 Ti | 51 → 15 (10) | 52 → 17 (16) | 62 → 48 (43) | 156 → 135 (133) |
| RTX 4060 Ti | 51 → 15 (12) | 51 → 23 (23) | 82 → 71 (70) | 291 → 231 (226) |
| RTX 3090 | 71 → 20 (12) | 71 → 20 (17) | 72 → 31 (33) | 154 → 84 (81) |
| RTX 3060 | 72 → 20 (15) | 73 → 25 (24) | 156 → 67 (62) | 352 → 198 (187) |

INT8 keys, 8 tokens:

| Board | 512 keys | 2 000 keys | 8 000 keys | 28 000 keys |
|---|---:|---:|---:|---:|
| RTX 5090 | 55 → 16 (16) | 55 → 18 (18) | 57 → 31 (27) | 72 → 71 (53) |
| RTX 5070 Ti | 55 → 16 (16) | 55 → 18 (22) | 57 → 45 (39) | 127 → 127 (96) |
| RTX 4090 | 56 → 17 (20) | 57 → 18 (29) | 60 → 35 (39) | 95 → 94 (83) |
| RTX 4070 Ti SUPER | 57 → 18 (20) | 58 → 19 (28) | 65 → 49 (50) | 154 → 155 (125) |
| RTX 4070 Ti | 56 → 17 (19) | 57 → 19 (28) | 72 → 60 (53) | 173 → 174 (143) |
| RTX 4060 Ti | 57 → 19 (24) | 57 → 35 (34) | 90 → 90 (83) | 342 → 342 (237) |
| RTX 3090 | 78 → 23 (27) | 78 → 25 (36) | 82 → 60 (61) | 183 → 173 (139) |
| RTX 3060 | 82 → 27 (33) | 83 → 48 (49) | 183 → 144 (120) | 430 → 430 (329) |

INT8 keys, 16 tokens:

| Board | 512 keys | 2 000 keys | 8 000 keys | 28 000 keys |
|---|---:|---:|---:|---:|
| RTX 5090 | 55 → 18 (27) | 55 → 20 (33) | 57 → 43 (47) | 123 → 123 (94) |
| RTX 5070 Ti | 55 → 18 (27) | 55 → 33 (37) | 67 → 68 (70) | 221 → 221 (180) |
| RTX 4090 | 57 → 17 (28) | 58 → 20 (47) | 65 → 48 (57) | 152 → 152 (123) |
| RTX 4070 Ti SUPER | 59 → 19 (32) | 60 → 36 (43) | 84 → 84 (79) | 270 → 269 (206) |
| RTX 4070 Ti | 58 → 19 (31) | 59 → 36 (43) | 115 → 98 (83) | 291 → 290 (216) |
| RTX 4060 Ti | 60 → 29 (37) | 63 → 50 (52) | 147 → 147 (128) | 490 → 489 (374) |
| RTX 3090 | 79 → 25 (38) | 80 → 44 (55) | 106 → 106 (99) | 316 → 315 (234) |
| RTX 3060 | 87 → 42 (54) | 108 → 88 (81) | 284 → 284 (204) | 827 → 828 (613) |

BF16 keys, 1 token:

| Board | 512 keys | 2 000 keys | 8 000 keys | 28 000 keys |
|---|---:|---:|---:|---:|
| RTX 5090 | 66 → 16 (10) | 68 → 16 (14) | 70 → 27 (29) | 90 → 76 (78) |
| RTX 5070 Ti | 66 → 16 (12) | 67 → 18 (18) | 76 → 45 (47) | 195 → 147 (145) |
| RTX 4090 | 57 → 16 (11) | 58 → 18 (17) | 67 → 42 (43) | 135 → 129 (129) |
| RTX 4070 Ti SUPER | 58 → 16 (12) | 59 → 20 (23) | 70 → 59 (60) | 224 → 191 (189) |
| RTX 4070 Ti | 57 → 16 (12) | 60 → 24 (26) | 85 → 80 (77) | 282 → 252 (248) |
| RTX 4060 Ti | 56 → 17 (15) | 63 → 37 (38) | 132 → 126 (128) | 468 → 437 (426) |
| RTX 3090 | 78 → 22 (13) | 78 → 23 (20) | 85 → 46 (49) | 269 → 142 (141) |
| RTX 3060 | 79 → 23 (17) | 84 → 34 (35) | 195 → 111 (108) | 634 → 356 (346) |

BF16 keys, 8 tokens:

| Board | 512 keys | 2 000 keys | 8 000 keys | 28 000 keys |
|---|---:|---:|---:|---:|
| RTX 5090 | 68 → 16 (14) | 68 → 16 (20) | 72 → 37 (39) | 109 → 82 (90) |
| RTX 5070 Ti | 66 → 16 (16) | 68 → 18 (27) | 78 → 51 (57) | 240 → 168 (158) |
| RTX 4090 | 58 → 17 (14) | 59 → 18 (23) | 69 → 45 (50) | 178 → 139 (138) |
| RTX 4070 Ti SUPER | 58 → 17 (15) | 60 → 23 (29) | 77 → 62 (68) | 254 → 216 (198) |
| RTX 4070 Ti | 58 → 17 (17) | 61 → 25 (32) | 87 → 82 (83) | 307 → 282 (258) |
| RTX 4060 Ti | 58 → 19 (22) | 66 → 43 (44) | 162 → 133 (136) | 516 → 496 (436) |
| RTX 3090 | 79 → 23 (18) | 80 → 24 (31) | 97 → 69 (69) | 496 → 196 (167) |
| RTX 3060 | 84 → 27 (31) | 91 → 51 (53) | 298 → 169 (134) | 1101 → 574 (394) |

BF16 keys, 16 tokens:

| Board | 512 keys | 2 000 keys | 8 000 keys | 28 000 keys |
|---|---:|---:|---:|---:|
| RTX 5090 | 67 → 16 (14) | 68 → 18 (23) | 74 → 49 (43) | 174 → 131 (108) |
| RTX 5070 Ti | 66 → 18 (18) | 70 → 32 (31) | 96 → 82 (75) | 327 → 266 (223) |
| RTX 4090 | 59 → 18 (15) | 60 → 20 (27) | 72 → 54 (54) | 196 → 177 (145) |
| RTX 4070 Ti SUPER | 60 → 19 (20) | 63 → 36 (33) | 98 → 94 (82) | 321 → 308 (238) |
| RTX 4070 Ti | 60 → 19 (22) | 63 → 36 (36) | 120 → 101 (89) | 342 → 342 (270) |
| RTX 4060 Ti | 62 → 24 (29) | 69 → 54 (51) | 170 → 173 (153) | 605 → 605 (479) |
| RTX 3090 | 80 → 25 (22) | 82 → 45 (40) | 157 → 114 (95) | 680 → 350 (266) |
| RTX 3060 | 89 → 39 (40) | 103 → 95 (77) | 438 → 306 (229) | 1631 → 1014 (739) |

**Bytes.** Outputs and caches are those of the build before in all 896 cells on each of the RTX 5090, 5070 Ti, 4090, 4070 Ti SUPER, 4070 Ti,
4060 Ti and 3090: four geometries, both caches, one sequence and two, 1 to 16 tokens, 40 to 33 thousand keys. The op's test holds narrow
calls to those of 130 and 300 tokens up to 70 thousand keys, with masked columns, several sequences, and rows whose own splits are finer
than the call's; it passes on the RTX 5070 Ti, 4070 Ti, 4060 Ti and 3090.

**Rounds**, `--activations exact`, one conversation, ms before → after, the texts the same:

| Board, model, cache | short chats | 7 to 8 thousand tokens | 23 to 28 thousand |
|---|---:|---:|---:|
| RTX 5090, Qwen3.8-27B UD-Q4_K_S, BF16 | 14.80 → 14.52 (-1.9 %) | 15.67 → 14.98 (-4.4 %) | 16.65 → 16.00 (-3.9 %) |
| RTX 4090, Qwen3.8-27B UD-Q4_K_S, INT8 | 22.86 → 22.59 (-1.2 %) | 23.40 → 23.18 (-1.0 %) | 24.27 → 24.28 (0.0 %) |
| RTX 5070 Ti, Qwen3.5-9B UD-Q4_K_XL, BF16 | 11.00 → 10.85 (-1.4 %) | 11.67 → 11.42 (-2.2 %) | 12.27 → 12.13 (-1.1 %) |
| RTX 4070 Ti SUPER, Qwen3.5-9B Q4_K_M, BF16 | 13.44 → 13.31 (-0.9 %) | 14.17 → 14.03 (-1.0 %) | 15.39 → 15.22 (-1.1 %) |

**The rule.** A CTA of the other tile has the rows of eight tokens (BF16: 32 rows) over a split and takes 50 to 60 us for 512 keys, however
few its rows. The new kernel's has sixteen rows, for a fifth to a third of that. A call that fills the card many times over is the same work
for both. So what decides is whether the other tile's CTAs are full, and how many turns of the card either needs. Over INT8 keys, on 1792
calls (eight boards, four geometries, 3 to 16 tokens, 1 to 28 thousand keys), the other tile alone takes 42 % more than the better one of
each call, the rule 0.3 %. Each board left out of the fit in turn gives the same constant, but for one: without the RTX 4070 Ti SUPER it is
5 for 4.5, and one call of that board 6 % slower than with the other tile. Over BF16 keys the new kernel is the faster one at every depth
but on an RTX 4060 Ti and in one call of an RTX 4070 Ti: on 1792 such calls the rule costs 0.04 % over the better one of each, the other
tile alone 51 %.

**Worst.** Of 2352 cells (one to eight sequences) one is 5 % slower than before: 16 heads over 4, sixteen tokens at 28 thousand INT8 keys on
an RTX 5090, 84 → 88 us. Three are 3 % slower: sixteen tokens of two and of four sequences at two thousand BF16 keys on an RTX 4060 Ti, 99 →
102 and 188 → 195, and of four at 512 INT8 keys on an RTX 3060, 144 → 148. Four are 2 % slower, all others 1 % at most.

**Tried and left.**
- All reads of a block asked for ahead, into the L2: 1 to 4 us slower in short windows, a tenth in deep ones with several row tiles.
- Each warp refilling its own part of the ring, two steps between barriers, the next block's keys on their way during the value sums, a CTA
  over two or four splits: 1 to 3 % in short windows and 5 to 8 % in deep ones for twice the ways through the code.
- A quarter fewer instructions in the value loop: nothing. Without the widening of the codes, the reads of the weights, the rescale and the
  barriers, all four left out at once, a call would take 16 % less.
- Two CTAs an SM of eight warps each: 1.1 of the time on an RTX 4060 Ti, 1.3 on an RTX 5070 Ti.

**Not covered.** Turing and Volta keep the other tile: they have no asynchronous copies into shared memory, and a CTA on Turing has 64 KB of
it where the kernel takes 84 to 98. So do caches of FP8, K8V4 and NVFP4 keys, and calls of 17 to 64 tokens, which the new kernel would
shorten below a thousand keys only. No board of sm_80, sm_90 or sm_100 was at hand: they take the constants of sm_86.

**What it costs.** The server grows by 2.0 MB of 1374 on Blackwell. On Ada and Ampere it shrinks, by 7.7 of 426 and of 434: the file of the
BF16 kernels now holds more than 10 MB of device code, and nvcc compresses only what is larger. The INT8 file compiles in 121 s for 117.

**What would reverse it.** A board on which the other tile serves a window of up to 2000 keys faster.

## 146. A prompt's attention folds blocks of keys cut by their position over every KV codec (24.12, the call's time and bytes on eight boards)

**Question.** In the default mode the bytes of a prompt's tokens follow the division of the prompt into calls, so an answer that starts from
a cached prefix is not the answer from scratch: on an RTX 4070 Ti SUPER, Qwen3.5-9B Q4_K_M over BF16 keys, 20 of 24 conversations part.
Decision 141 took the INT8 attention out of the causes. BF16 and FP8 keys still had one of three kernels by the call's width, and a split of
the keys by its width and the board. Can they have one order of sums too, and what does it cost?

**Decision.** From sm_80 on a call of the prompt profile takes one kernel at every width, `causal_cache/prompt/kernel.cuh`, for BF16, FP8 and
INT8 keys alike. What a codec has of its own, how a row of keys comes to shared memory and what a warp multiplies, is in its
`prompt_codec.cuh`. A row's keys are cut in blocks by their position in the context alone (`CausalPromptCuts`): eight of 1024 keys, then of
2048. Each sums from an empty state and the blocks fold in order, the state in FP16 after every fold. `prefill_attention_ignores_width` says
so to the planner for the three.

Which CTA takes a block is not in the bytes, so the call is free to choose:

- a **sweep**: a CTA takes 64 rows (BF16) or 128 of one query head through all their blocks in turn. The rows' state waits in the workspace
  between two blocks;
- a **parallel launch**: a CTA takes 64 rows of a KV head over one block, all blocks side by side or a few at a time, and
  `causal_prompt_merge_kernel` folds what they leave;
- both: a call's first tokens are swept and the last ones run in parallel.

**Why both in one call.** A sweep fills the SMs in whole waves only. 1024 tokens of 24 heads are 192 CTAs over INT8 keys: on an RTX 5090 with
170 SMs a wave and 22 CTAs more, so that the second one leaves 148 SMs idle. Now 896 tokens are swept, a wave of 168, and the last 128 are
spread by their blocks over the whole board. After 24 576 keys the call takes 1985 us, not 2639.

**Why eight short blocks.** A call of a few tokens lasts as long as one block. With blocks of 2048 from the start a token after 2048 INT8 keys
took 106 us on an RTX 5090, with short ones first 68. A wide call pays for each block with a round trip of its state: this is why 1024 tokens
over INT8 keys take 1 to 10 % more than before after 2048 keys and as much or less after 24 576.

**The rule** (`causal_prompt_schedule`) prices every split of the call's tokens and takes the cheapest. Its unit is the time of a sweep's CTA
over 2048 keys, so a board enters by its SMs alone:

- a sweep takes the waves of its CTAs, longest first;
- the parallel launches take their load, the CTAs that an SM gets, and each no less than one CTA alone;
- beside its keys a launch of either kind costs 11 % of that unit, and a CTA of a parallel launch 6 %: it writes its partials, which the
  merge reads. These two are fitted, one pair for the three codecs and the eight boards;
- a prompt's first call has one block and nothing to hand on: all its CTAs side by side.

Over 1163 calls that were timed under several forced schedules, 3601 in all, the rule's take 0.15 % more than the fastest on average and 22 % at
worst (FP8 keys, 256 tokens after 2048 on an RTX 4070 Ti: 192 us, not 158), a chunk of 1024 tokens over BF16 or INT8 keys 5 % at most. Without any one board the fit gives the same pair six times, (15, 5) without the RTX
3090 and (10, 6) without the RTX 5090, and that board then loses 0.0 to 0.3 %.

**Room for the partials**: eight waves of parallel CTAs, 15 MB on an RTX 3060 and 90 on a 5090. With four, 1024 tokens of 16 heads over INT8
keys came in three launches on a 5090 and Qwen3.5-9B read 23 000 tokens 1.5 % slower than before. With eight the call after 8192 keys takes
565 us; it took 644, and 592 with the kernel before. A model's arena grows by less than that: Qwen3.5-9B at 32K takes
147.2 MB on a 5090, not 105.8, over BF16 and INT8 keys alike, and no more than before on a 5070 Ti, a 5060 Ti or a 3090, where another
operation holds the peak.

**Exam.** One call with its merge, us, before → after, 24 heads over 4 KV heads (Qwen3.8-27B), eager calls with a cold L2, A B B A.

BF16 keys:

| Tokens | Keys before | RTX 5090 | RTX 5070 Ti | RTX 4090 | RTX 4070 Ti SUPER | RTX 4070 Ti | RTX 4060 Ti | RTX 3090 | RTX 3060 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 10 → 8 | 8 → 8 | 9 → 9 | 9 → 10 | 8 → 9 | 9 → 9 | 11 → 12 | 11 → 12 |
| 1 | 2 048 | 14 → 55 | 18 → 55 | 19 → 56 | 24 → 56 | 27 → 56 | 40 → 56 | 23 → 77 | 37 → 80 |
| 1 | 8 192 | 31 → 57 | 49 → 57 | 45 → 58 | 63 → 65 | 80 → 81 | 132 → 137 | 51 → 80 | 112 → 167 |
| 1 | 24 576 | 70 → 111 | 127 → 141 | 116 → 133 | 169 → 178 | 220 → 225 | 377 → 383 | 127 → 163 | 306 → 343 |
| 64 | 0 | 24 → 10 | 29 → 10 | 25 → 11 | 32 → 12 | 32 → 12 | 42 → 13 | 37 → 14 | 65 → 16 |
| 64 | 2 048 | 41 → 59 | 74 → 63 | 47 → 60 | 80 → 69 | 81 → 77 | 163 → 106 | 95 → 84 | 246 → 174 |
| 64 | 8 192 | 94 → 115 | 217 → 170 | 122 → 117 | 230 → 186 | 228 → 208 | 535 → 326 | 270 → 233 | 786 → 564 |
| 64 | 24 576 | 240 → 223 | 612 → 469 | 325 → 269 | 633 → 483 | 623 → 530 | 1 543 → 906 | 735 → 566 | 2 218 → 1 572 |
| 256 | 0 | 49 → 23 | 86 → 27 | 57 → 24 | 96 → 28 | 100 → 29 | 150 → 45 | 114 → 31 | 243 → 70 |
| 256 | 2 048 | 129 → 102 | 324 → 201 | 187 → 117 | 346 → 211 | 347 → 222 | 520 → 356 | 463 → 262 | 952 → 653 |
| 256 | 8 192 | 373 → 283 | 1 040 → 637 | 563 → 354 | 1 101 → 674 | 1 095 → 732 | 1 638 → 1 278 | 1 508 → 792 | 3 074 → 2 373 |
| 256 | 24 576 | 1 049 → 756 | 3 018 → 1 804 | 1 571 → 983 | 3 161 → 1 945 | 3 130 → 2 114 | 4 652 → 3 708 | 4 291 → 2 234 | 8 693 → 6 762 |
| 1 024 | 0 | 119 → 84 | 221 → 178 | 148 → 109 | 241 → 190 | 260 → 208 | 418 → 355 | 275 → 212 | 709 → 614 |
| 1 024 | 2 048 | 413 → 352 | 809 → 797 | 497 → 429 | 886 → 831 | 979 → 921 | 1 631 → 1 585 | 1 008 → 957 | 2 802 → 2 769 |
| 1 024 | 8 192 | 1 296 → 1 067 | 2 562 → 2 544 | 1 432 → 1 367 | 2 757 → 2 712 | 3 147 → 2 909 | 5 305 → 5 094 | 3 151 → 3 066 | 8 999 → 8 976 |
| 1 024 | 24 576 | 3 644 → 2 915 | 7 264 → 7 192 | 3 919 → 3 828 | 7 750 → 7 559 | 8 929 → 8 131 | 15 120 → 14 411 | 9 175 → 8 982 | 25 519 → 25 340 |

INT8 keys:

| Tokens | Keys before | RTX 5090 | RTX 5070 Ti | RTX 4090 | RTX 4070 Ti SUPER | RTX 4070 Ti | RTX 4060 Ti | RTX 3090 | RTX 3060 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 29 → 29 | 29 → 29 | 21 → 22 | 22 → 23 | 20 → 22 | 20 → 21 | 28 → 29 | 28 → 28 |
| 1 | 2 048 | 111 → 68 | 109 → 68 | 108 → 60 | 108 → 60 | 106 → 59 | 105 → 59 | 146 → 81 | 151 → 83 |
| 1 | 8 192 | 113 → 70 | 111 → 70 | 108 → 61 | 110 → 61 | 108 → 61 | 109 → 86 | 148 → 84 | 155 → 90 |
| 1 | 24 576 | 113 → 111 | 113 → 115 | 111 → 104 | 114 → 119 | 135 → 135 | 219 → 219 | 152 → 143 | 197 → 202 |
| 64 | 0 | 27 → 27 | 27 → 26 | 26 → 26 | 26 → 26 | 26 → 25 | 26 → 26 | 33 → 34 | 34 → 34 |
| 64 | 2 048 | 111 → 68 | 109 → 68 | 117 → 71 | 118 → 72 | 117 → 75 | 118 → 111 | 159 → 94 | 176 → 182 |
| 64 | 8 192 | 115 → 90 | 152 → 158 | 120 → 91 | 161 → 169 | 162 → 168 | 288 → 268 | 219 → 203 | 561 → 475 |
| 64 | 24 576 | 170 → 178 | 399 → 338 | 290 → 234 | 450 → 364 | 504 → 379 | 853 → 682 | 459 → 447 | 1 628 → 1 157 |
| 256 | 0 | 35 → 35 | 39 → 37 | 35 → 34 | 40 → 39 | 40 → 39 | 67 → 58 | 52 → 48 | 92 → 86 |
| 256 | 2 048 | 118 → 90 | 170 → 160 | 124 → 123 | 185 → 172 | 184 → 190 | 329 → 306 | 243 → 215 | 497 → 513 |
| 256 | 8 192 | 268 → 240 | 524 → 463 | 309 → 304 | 553 → 509 | 548 → 538 | 1 053 → 1 005 | 792 → 606 | 1 542 → 1 571 |
| 256 | 24 576 | 692 → 578 | 1 475 → 1 245 | 927 → 771 | 1 532 → 1 382 | 1 519 → 1 479 | 3 012 → 2 697 | 2 319 → 1 649 | 4 330 → 4 338 |
| 1 024 | 0 | 100 → 82 | 178 → 160 | 120 → 93 | 197 → 166 | 213 → 186 | 340 → 304 | 244 → 193 | 733 → 511 |
| 1 024 | 2 048 | 307 → 325 | 543 → 561 | 373 → 403 | 570 → 580 | 664 → 674 | 1 074 → 1 086 | 707 → 726 | 1 996 → 2 043 |
| 1 024 | 8 192 | 938 → 778 | 1 606 → 1 649 | 1 118 → 1 059 | 1 686 → 1 702 | 1 992 → 1 971 | 3 263 → 3 263 | 2 042 → 2 084 | 5 645 → 5 751 |
| 1 024 | 24 576 | 2 621 → 1 973 | 4 474 → 4 572 | 3 109 → 2 803 | 4 697 → 4 683 | 5 584 → 5 341 | 9 296 → 9 120 | 5 845 → 6 023 | 15 532 → 15 754 |

FP8 keys:

| Tokens | Keys before | RTX 5090 | RTX 4070 Ti | RTX 3090 |
|---:|---:|---:|---:|---:|
| 1 | 0 | 8 → 18 | 9 → 15 | 16 → 51 |
| 1 | 2 048 | 10 → 55 | 18 → 56 | 23 → 133 |
| 1 | 24 576 | 39 → 98 | 117 → 129 | 90 → 233 |
| 64 | 0 | 18 → 20 | 32 → 18 | 43 → 63 |
| 64 | 2 048 | 37 → 59 | 110 → 68 | 151 → 148 |
| 64 | 24 576 | 238 → 157 | 874 → 353 | 1 150 → 687 |
| 256 | 0 | 37 → 29 | 45 → 32 | 91 → 79 |
| 256 | 2 048 | 96 → 81 | 200 → 181 | 375 → 334 |
| 256 | 24 576 | 436 → 520 | 1 371 → 1 388 | 2 258 → 2 495 |
| 1 024 | 0 | 115 → 74 | 351 → 161 | 526 → 302 |
| 1 024 | 2 048 | 375 → 293 | 1 158 → 676 | 1 688 → 1 182 |
| 1 024 | 24 576 | 1 788 → 1 864 | 5 828 → 5 407 | 9 734 → 9 889 |

Over the eight boards and both head counts (24 and 16 over 4):

- BF16: 1 to 64 tokens take at most 57 us more (one token after 2048 keys on an RTX 3090), 256 tokens 14 to 73 % less, 1024 from 37 % less to
  0.2 % less, 4096 from 14 % less to 1.8 % more;
- INT8: 1 to 64 tokens take at most 8 us more, after 2048 keys up to 45 % less. 1024 tokens take 8 to 30 % less as a prompt's first call,
  -8 to +10 % after 2048 keys, -17 to +3 % after 8192, -25 to +3 % after 24 576. 4096 tokens in one call take from 12 % less to 8.7 % more (RTX
  3090, 16 heads, after 8192: 6395 us, not 5881);
- FP8: 1024 tokens take 24 to 60 % less as a prompt's first call, -42 to +5 % after 2048 keys. The cells that lose are under "What is open".

On calls that the fit has not seen, 32 to 1500 tokens after 1000 to 50 000 keys on an RTX 3060 (48 calls, BF16 and INT8 keys, 16 heads), its
choices written down before the run, the rule loses 0.17 % to the fastest of eleven forced schedules, 2.3 % at most.

**In the server**, Qwen3.5-9B-MTP Q4_K_M, `--max-context 32768`, against master, A B B A:

| INT8 keys, ms to the first token | 1017 tokens | 8017 | 23 017 |
|---|---:|---:|---:|
| RTX 5090 | 65.3 → 65.2 | 472.7 → 471.9 | 1462 → 1477 (+1.0 %) |
| RTX 4070 Ti | 144.8 → 144.5 | 1084 → 1086 | 3362 → 3335 (-0.8 %) |
| RTX 4060 Ti | 259.0 → 253.7 | 1950 → 1954 | 5959 → 5958 |
| RTX 3090 | 164.1 → 164.3 | 1264 → 1267 (+0.2 %) | 3903 → 3916 (+0.3 %) |
| RTX 3060 | 421.5 → 417.4 | 3235 → 3227 (-0.2 %) | 9917 → 9886 (-0.3 %) |

| BF16 keys, ms to the first token | 1017 tokens | 8017 | 23 017 |
|---|---:|---:|---:|
| RTX 4070 Ti | 148.1 → 146.4 | 1117 → 1106 (-1.0 %) | 3571 → 3507 (-1.8 %) |
| RTX 3090 | 172.7 → 169.4 | 1267 → 1266 | 3916 → 3905 (-0.3 %) |

Other prompts on an RTX 5070 Ti, 8508 and 24 480 tokens: 1005 → 1002 and 3056 → 3050 ms over INT8 keys, 1022 → 1020 and 3207 → 3198 over BF16.

A start takes 5.7 s to ready and 20 ms to the first answer on an RTX 5090, before and after.

**An RTX 5090 reads a long prompt at its power limit.** Over INT8 keys the change loses 1.0 % at 23 017 tokens, and 0.7 and 0.2 % in two more
pairs at 24 480. In a profile the attention is level, 163.0 → 164.1 ms of 1580, and every compute kernel takes 0.5 to 1.5 % longer, before the
attention as behind it. The board stands at 575 W through 70 to 80 % of the prompt and its clock falls from 2.8 to 2.4 GHz, so a prompt's time is
its energy over the limit. A parallel launch takes fewer clocks than a sweep and more energy: over INT8 keys its CTAs have half the rows and read a key
twice as often, and the partials go to memory and back. Below the limit the loss is gone:

| RTX 5090, 24 480 tokens, order A B B A | before | after |
|---|---:|---:|
| INT8 keys, free clock, ms | 1575 | 1586 (+0.7 %) |
| INT8 keys, clock held at 2100 MHz, ms | 1868 | 1848 (-1.1 %) |
| the same, joules a prompt with a second of pause | 880 | 903 (+2.7 %) |
| BF16 keys, free clock, ms | 1645 | 1623 (-1.3 %) |

Sweeps alone save nothing there: 1587 ms over INT8 keys, 1650 over BF16. Nor does a merge that drops each line of the partials from the L2 once it
is folded (PTX `discard.global.L2`): 1477 ms at 23 017 tokens, as without.

**Quality.** KL divergence of the default mode's prompt pass from the exact one over BF16 keys, four texts of 60 KB in windows of 8192 tokens,
without the hundredth of the positions with the largest: 0.000382 before and 0.000386 after on Qwen3.5-9B,
0.000397 and 0.000399 on the 4B. INT8 keys: 0.000411 and 0.000406, 0.000433 and 0.000441. FP8: 0.000706 and 0.000704, 0.000793 and 0.000791.

The choice prices a prompt's attention by the same function (`kAttentionPromptCost`, that CTA's clocks a generation). Its error on a prompt of
3 to 22 thousand tokens on Ada stays 4.9 % (rms, 70 points).

**What was tried and lost.**

- A rule with one figure, the launch's 20 % and half of its longest CTA. With room for four waves it lost 0.2 % as this one. With eight it ran
  whole chunks side by side, whose partials pass the L2: 847 us, not 725, on an RTX 3090 for 1024 tokens of 24 heads after 2048 INT8 keys.
- The tile's keys and values in four parts instead of two: a sweep takes 1 to 6 % less, a parallel launch 3 to 8 % more. Each has its own.
- A sweep's state back in one round trip, not two: INT8 2 to 3 % less, BF16 4 % more, whose tile loop loses the registers.
- Every KV head's longest rows first in a parallel launch over several blocks: 5 to 10 % more at 256 tokens. A KV head's CTAs start together
  and share what they read. Over one block, whose rows differ most, the longest first takes 9 to 18 % less.
- An L2 full of the next keys ahead of the kernel: 1 to 5 % on an RTX 5090, nothing on an RTX 3060. The tile loop waits inside its SM.

**What it costs.** Scratch: the state of the rows or that room, whichever is more. INT8 had 7 to 45 MB. BF16 had none at 1024 tokens and up
to 22 MB at 64, FP8 127 to 203 MB.

**What is open.**

- An answer from a cached prefix still parts for causes outside the attention. By itself this
  leaves 21 of 24 conversations of Qwen3.5-9B parted over BF16 keys. With decision 152 (the Gated DeltaNet's control at every width) and one tile
  for calls of any width in place of decision 135's two, 0 of 24 part over each of the three caches, and no log-probability differs.
  Qwen3.8-27B UD-Q4_K_S still parts with all three: its FFN has formats that only ggml's matrix kernel reads, whose split of K follows the call.
- FP8 keys: 256 tokens after a prefix take up to 46 % more (RTX 5090, 16 heads, 25 us). 1024 tokens take up to 6 % more after 8192 keys and
  17 % after 24 576 (the same call shape: 1391 us, not 1194; 14 % on an RTX 5070 Ti), 4096 up to 9 %. On RTX 30, which have no FP8 MMA, a call
  of a token takes up to 143 us more. No choice takes FP8 keys for Qwen by itself.
- The rule counts clocks, not joules. Under a steady load of one call over and over at the 575 W of an RTX 5090, 1024 tokens of 16 heads over INT8
  keys take 5 to 7 % longer by the rule's schedule than by sweeps alone (1699 and 1621 us after 24 576 keys), over BF16 keys 17 % less. In the
  server, where other kernels run between two calls, the two schedules come out level.
- INT8 keys have one exception to equal bytes: a tile of 64 keys with a value past 1016 divides its scales before it sums in FP16. Where such a key
  is the first one that a call does not hold, up to 63 tokens before it can differ in the last place. A test pins it.
- sm_70 and sm_75 keep their kernels, whose bytes follow the width.

**What would reverse it.** A wide call over BF16 keys 2 % slower than the kernels before, twice, on two boards.

---
For the hand that appends this section. Three lines of the older ones change with it:

- under the heading of 68: "(Superseded by DECISIONS 146 for Qwen's BF16, FP8 and INT8 keys: one kernel took the place of those below, the choice prices
  a prompt by that kernel's own schedule, and `fit_prompt_attention.py` fits both.)"
- under the heading of 141: "(Superseded by DECISIONS 146: BF16 and FP8 keys fold in blocks too, in one kernel for the three codecs, and the first
  eight blocks are of 1024 keys.)"
- in 142, "(`int8_prompt_fast_layout`: CTAs of 128 rows, one an SM)" becomes "(`masked_sweeps.h` since DECISIONS 146: CTAs of 128 rows, one an SM)".

## 148. A short expert call routes by counting, in code an SM holds when the kernel starts (24.12, a layer's times on seven boards, a model's rounds on three)

**Question.** Between the router's last logit and the first expert's weights a MoE call picks the top-k experts of each token and writes the job list, and the memory waits. On an RTX 4090 that took 9.5 us of a call of 105 us at five tokens (Qwen 35B, Q4_K_M). Why so long?

**Two causes, neither of them the work.**

- *A chain.* `select_token` takes a warp's maximum once a pick, `plan_body` scans the experts twice, and a warp mostly waits for the step before. Eight tokens, 256 experts: 9 to 10 thousand clocks on every board, with the code on the SM.
- *Code the SM did not have.* A launch brings the first 64 KB of a kernel's code to the SM (32 KB on Turing), whatever ran there before. The rest comes as the warps reach it. A KB of straight code, 64 instructions, takes 95 to 190 clocks on the SM, 280 to 370 from the L2, 670 to 840 from the DRAM (RTX 3060 to 5090). `select_plan_kernel` held three selections by the number of experts and two plans, 105 KB of code on Blackwell and 156 to 165 on Ada and Ampere, and between two calls a layer's weights push it out of the L2.

Clocks from the first instruction to the finished plan, eight tokens, 256 experts, top-8, in thousands (a harness over the tree's own headers):

| Board | before: code in the DRAM, as in a layer | code in the L2 | logits in the DRAM only | run again at once | now: as in a layer | run again |
|---|---:|---:|---:|---:|---:|---:|
| RTX 2080 Ti | 21.7 | 13.9 | 20.7 | 13.3 | 5.5 | 5.4 |
| RTX 3060 | 20.5 | 11.6 | 10.7 | 10.0 | 4.9 | 4.8 |
| RTX 3090 | 21.8 | 12.7 | 10.7 | 10.1 | 5.2 | 4.9 |
| RTX 4060 Ti | 25.1 | 13.0 | 11.1 | 10.3 | 5.2 | 5.0 |
| RTX 4090 | 24.7 | 13.5 | 11.0 | 10.3 | 5.2 | 4.9 |
| RTX 5070 Ti | 15.0 | 10.6 | 9.9 | 9.4 | 5.4 | 5.0 |
| RTX 5090 | 16.2 | 10.7 | 10.0 | 9.4 | 5.5 | 5.0 |

On the RTX 2080 Ti flushing the L2 takes the SM's copy of the code too, so its third column is the first again.

**What runs now** (`moe_route_short.cuh`, at most 256 experts and top-k 8).

- *A rank is a count.* An expert that fewer than k others precede is a pick, and how many precede it is its place. The sign of a difference, collected by a funnel shift, says who precedes whom: two instructions a comparison, no predicate, and the comparisons of a lane go side by side. All pairs of 256 experts would be 2048 comparisons a lane, so groups go first: 32 heads of eight consecutive experts (four up to 128), of the eight groups left 32 heads of pairs, of the eight pairs left 16 experts. Equal values go by the lower id at each step, as before.
- *A slot is a population count.* Ballots give the 32 lanes' expert ids bit by bit, so a lane compares its expert with 32 others at once. The assignments of lower experts and its own expert's earlier ones are its slot, the lower experts' jobs its job.
- *Where.* Up to four tokens in the router's last CTA, a warp a token. From five to sixteen in a launch of its own, 16 warps, a dependent launch on Blackwell. A kernel for each group size, 21 to 32 KB of code; the routers that select stay at 64 KB or below. No board is named.

**Exact.** The ids, weights, slots and job lists are those of the old form bit for bit: 9600 cases on each of the seven boards (1 to 16 tokens, 32 to 256 experts, k 1 to 8, both scorings, bias, scale, ties, NaN and infinities), `check_short_plan` and `check_router_route` in the tests, and the output of every layer below.

**Forecast.** The clocks saved over the board's clock: 7.5 us a call at five to eight tokens on the RTX 4090, 8.5 on the RTX 3090, 4.0 on the RTX 5090. The measured times below are within 15 % of it.

**Measured, a layer.** The whole call of `moe_bench` (`--a8 1 --graph 1 --waits 1`, L2 flushed), after less before, us and %; medians of four processes:

| Qwen 35B, Q4_K_M (256 experts) | 1 token | 2 tokens | 4 tokens | 5 tokens | 8 tokens | 16 tokens |
|---|---:|---:|---:|---:|---:|---:|
| RTX 2080 Ti | -3.5 (-6.0) | -3.5 (-4.0) | -3.3 (-2.3) | -8.5 (-4.9) | -8.6 (-3.8) | -8.3 (-2.2) |
| RTX 3060 | -1.8 (-2.6) | -2.0 (-1.7) | -1.4 (-0.7) | -9.0 (-3.4) | -9.6 (-2.7) | -8.6 (-1.4) |
| RTX 3090 | -2.1 (-5.8) | -1.8 (-3.2) | -1.6 (-1.7) | -8.3 (-7.1) | -8.3 (-5.4) | -7.9 (-3.2) |
| RTX 4060 Ti | -0.9 (-1.2) | -1.9 (-1.4) | -1.3 (-0.5) | -7.5 (-2.4) | -8.1 (-1.9) | -6.9 (-0.9) |
| RTX 4090 | -1.4 (-4.5) | -1.4 (-2.8) | -1.1 (-1.4) | -7.8 (-7.4) | -8.1 (-5.8) | -6.9 (-3.1) |
| RTX 5070 Ti | -1.8 (-5.4) | -2.1 (-4.0) | -1.6 (-1.7) | -3.4 (-3.1) | -4.0 (-2.7) | -3.8 (-1.5) |
| RTX 5090 | -1.4 (-6.2) | -1.4 (-4.0) | -2.0 (-3.7) | -3.6 (-5.6) | -4.0 (-4.8) | -3.8 (-2.8) |

| Gemma 26B (128 experts) | 1 token | 2 tokens | 4 tokens | 5 tokens | 8 tokens | 16 tokens |
|---|---:|---:|---:|---:|---:|---:|
| RTX 2080 Ti | -5.6 (-6.3) | -5.2 (-3.6) | -4.5 (-1.8) | -6.8 (-2.2) | -6.6 (-1.5) | -5.5 (-0.8) |
| RTX 3060 | -1.9 (-1.5) | -2.0 (-0.9) | -1.9 (-0.5) | -7.6 (-1.5) | -7.0 (-1.0) | -5.3 (-0.5) |
| RTX 3090 | -2.1 (-3.5) | -2.7 (-2.8) | -2.2 (-1.3) | -7.2 (-3.4) | -7.3 (-2.5) | -4.9 (-1.1) |
| RTX 4060 Ti | -1.4 (-1.0) | -1.4 (-0.6) | -1.3 (-0.3) | -5.8 (-1.0) | -5.6 (-0.7) | -4.7 (-0.3) |
| RTX 4090 | -1.3 (-2.6) | -1.4 (-1.7) | -1.3 (-0.9) | -5.9 (-3.1) | -5.5 (-2.1) | -4.3 (-1.0) |
| RTX 5070 Ti | -0.9 (-1.7) | -1.2 (-1.3) | -1.3 (-0.8) | -3.2 (-1.6) | -3.4 (-1.2) | -3.2 (-0.7) |
| RTX 5090 | -1.9 (-5.4) | -1.0 (-1.9) | -0.6 (-0.7) | -4.2 (-3.8) | -4.1 (-2.7) | -3.3 (-1.3) |

**Measured, a model.** Tokens a second of all requests together and milliseconds a round, servers in the order before, after, after, before (the mean of the two passes; 20 to 80 chats of 192 tokens a pass, drafts as the server chooses them for Qwen 35B, four by MTP for Gemma 26B):

| Board, file | requests | tok/s before | after | | ms a round before | after | |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 5090, Qwen 35B UD-IQ3_XXS | 1 | 493 | 499 | +1.2 % | 4.68 | 4.62 | -1.2 % |
|  | 2 | 783 | 800 | +2.1 % | 5.72 | 5.60 | -2.1 % |
|  | 4 | 1067 | 1091 | +2.2 % | 5.93 | 5.79 | -2.3 % |
|  | 8 | 1408 | 1410 | +0.1 % | 11.80 | 11.83 | +0.2 % |
| RTX 4060 Ti, Qwen 35B UD-IQ3_XXS | 1 | 171 | 170 | -0.5 % | 14.39 | 14.41 | +0.1 % |
|  | 2 | 256 | 263 | +2.7 % | 18.52 | 18.16 | -2.0 % |
|  | 4 | 364 | 362 | -0.6 % | 25.42 | 25.45 | +0.1 % |
|  | 8 | 468 | 467 | -0.2 % | 37.77 | 37.90 | +0.4 % |
| RTX 5090, Gemma 26B UD-Q4_K_XL | 1 | 557 | 567 | +1.8 % | 5.09 | 4.99 | -1.9 % |
|  | 2 | 833 | 844 | +1.4 % | 6.58 | 6.48 | -1.5 % |
|  | 4 | 1243 | 1246 | +0.3 % | 8.50 | 8.49 | -0.1 % |
|  | 8 | 1634 | 1638 | +0.3 % | 12.65 | 12.62 | -0.2 % |
| RTX 3090, Gemma 26B UD-Q4_K_XL | 1 | 298 | 299 | +0.1 % | 9.63 | 9.62 | -0.2 % |
|  | 2 | 420 | 423 | +0.7 % | 13.35 | 13.26 | -0.7 % |
|  | 4 | 579 | 580 | +0.3 % | 18.23 | 18.13 | -0.5 % |
|  | 8 | 756 | 756 | +0.1 % | 27.63 | 27.52 | -0.4 % |

- Calls of more than 16 tokens keep their two launches: eight requests of Qwen 35B, four and eight of Gemma 26B.
- *Gemma 26B on an RTX 3090 gains nothing*, though its experts start 16 us sooner. A trace of 21,456 layers before and as many after: 222.8 and 222.9 us a layer. Its dense MLP runs beside the router, on a stream of its own, and while the route was late the SMs worked on that. Now the experts' first stage takes the SMs at 17 us, not at 33, and the MLP's second matrix waits behind it, at 78 us and not at 22. The board has more work than SMs either way.
- On the RTX 4060 Ti two requests (eight tokens a call) gain 2 %; one and four are within the spread of the passes.
- From the start of the server to its first answer, Qwen 35B, seconds: 45.5 and 45.9 before, 44.5 and 44.0 after on the RTX 5090; 25.9, 26.7 and 34.7 before, 25.9 and 27.7 after on the RTX 4060 Ti (the file in the host's memory).

**What went.** `select_warps`, `plan_warp` and `select_plan_warp_kernel`: the selection on four warps a token of #1403 and the plan of one warp. A layer of more than 256 experts or a larger k keeps `select_plan_kernel`, with the counted plan up to 128 assignments.

**Tried and left out.**

- Every expert against every other by 31 rotations of the warp: three dependent instructions a comparison. RTX 4060 Ti, one token: 4.5 thousand clocks at 128 experts and 11.4 at 256, the chain before 2.4.
- The old code in the router at five to eight tokens, two tokens a warp (#1558): RTX 5090 1.0 % fewer tokens a second at five.
- The new code there, two tokens a warp: its code lay behind the router's own, past the first 64 KB. RTX 3090, 256 experts, 4.5 to 6.6 us a call; 128 experts 0.0 to 0.5. In a launch of its own 8.3 to 9.1 and 7.2.
- Relocatable against whole-program compilation of the same code: the same clocks.
- Spare drafts beside the chain (decision 127) for a mixture of experts, now that five to eight tokens cost less: from four to nine tokens a layer grows by 72 to 75 us on an RTX 3090, 3 ms on a round of 9.6, for 14 % more tokens a round. They pay below 1.3 ms.

**What would reverse it.** A board on which a layer of `moe_bench` takes 1 % longer than with `select_plan_kernel` at any width to sixteen tokens.

## 149. A ring tile is compiled to the registers its SM has for it, leaves its loop some of them, and writes its outputs in one path (24.12, races on eight boards, rounds of three models on four, three compilers)

**Question.** The ring tile (DECISIONS 126) runs most of a round's matrices. Its kernels were 33 to 38 MB of code an architecture, a quarter of them past the 64 KB a launch brings to an SM, and #1660 had found that some of them read their thread's frame in the loop over the units: which ones was the compiler's draw, and any edit moved it. What do the tiles lose to their own code, and how is it kept from coming back?

**Decision.**
- *One path writes a tile's outputs* (`store_rows`). It was compiled twice, for a call of one output segment and for the rest, about 45 instructions an output. Now a row's segment is found once and the residuals of a tile are asked for together, one trip to the L2 for the tile and not one a token. What only a tile's end needs is worked out there: the addresses of the other shares' sums, and a residual that a load may leave as it was, had held registers through the whole loop.
- *A tile's registers are said in one place* (`ring_registers`): an SM's 65,536 over the threads of the CTAs that its boards run there at once, less the companion's where the tile leaves it room (`ring_marks`). The kernel is compiled to that number (`__maxnreg__`), a launch runs no more CTAs than it leaves room for (`ring_resident_ctas`), and `ninferno_linear_generic_test` holds every ring kernel of the build to it. Which CTAs those are is the architecture's most boards' (`ring_rich_boards`): six bytes a clock and fewer from RTX 40 on, more on Ampere and on H100, H200 and B200. An int8 tile of RTX 40 and 50 leaves room for twelve warps, one CTA more than those boards run of a heavy format.
- *The loop of a 16-bit tile leaves some of them free* (`SpareRegisters`, `ring_spare_registers`): a tenth where the values fill a thread's registers, an eighth past 64 columns on Blackwell.
- *The widest tiles work out their copies' addresses* from one address and the columns between them. Four registers a copy were more than they have.
- *On Ampere the wide 16-bit tiles run fewer CTAs with more registers* (`ring_fed_warps`): twelve warps an SM at 24 and 32 columns, eight from 40, sixteen below.
- *A lone warp's clocks* (`ring_lone_clocks`): it waits for each of its codec's instructions, and its columns' products do not wait for one another. The law that cuts a small int8 matrix over fewer CTAs had counted every instruction twice.
- *Split rows on Ampere* run one CTA an SM, two where each has a whole tile and the first leaves the SM waiting (`ring_running_ctas`), and take an int8 call by the units of 128 rows by 256 values an SM has, times the eights of columns past 16; to 32 columns also by what the DRAM leaves them (`ring_splits_rows`).
- *A 16-bit verify on Ampere and on HBM's boards* goes to the tile by the units an SM has, not a CTA (`ring_verify_pays`, `kRingVerifyUnits`): one row of numbers for the codecs without a table, one for those with, one for Q8_0.
- *A shape's own kernels* keep a call that the tile leaves only where a start's duel found them the fastest (`ranked_over_own`). Until a duel the ranking has it, on every board.

The bytes are the same, but where an int8 call runs another number of CTAs or the other tile, or a 16-bit one the other kernel.

**Why the frame.** ptxas orders a loop's instructions first and gives its values their registers after. It starts as many loads and MMAs ahead of their use as the kernel's registers hold by its count, and the count comes out short: a load of 128 bits wants four registers from a multiple of four on, and between those that come and go some stay empty. What finds none goes to the thread's frame, and that is what the loop only reads: its addresses, one load each, every unit. The frame is not in L1 beside the tile's shared memory, and the weights stream through the L2, so a read waits for the DRAM as they do: 42 clocks a read on an RTX 5090, where the tile's loads hide most of it, and 31 % of a SwiGLU call of Q2_K at 20 tokens for five of them on an RTX 3090.

A thread's spare values are live through the loop as ptxas counts, for they are used behind it, and nothing in it reads them, so it starts that much less ahead. They cost the loop nothing. Each is a number of the thread that ptxas works out anew where it is used, and the code holds no register and no place in the frame for them (read in the SASS of the three architectures). The use stands behind a test that is false in every call.

**Why the registers.** Blackwell's tiles asked for nothing, and ptxas gave them 77 to 128 a thread to 32 columns and ordered their loops for those, with fifteen clocks of waiting behind an MMA for what it leaves there. With the SM's share said and the code unchanged a unit issues in 15 % fewer clocks at 24 to 40 columns of int8, 7 % fewer at 48 to 64, and 11 and 7 % fewer of 16 bits. On Ampere the bound of the CTAs an SM holds gave 128 registers to tiles that need 168 to 255.

**Boards that bring an SM more memory than the rest of their kind.** The law counts the warps of an SM by the bytes a clock its DRAM brings it, and a build's kernels have the registers of the most boards' CTAs. An RTX 5050 (6.2 bytes), the laptops' RTX 4060 (7.3) and 50 series (6.8 to 12.8) asked for three or four CTAs of kernels compiled for two: over all boards of `gpu_facts.json`, formats and widths 2,037 of 35,520 launches asked for more than there is room for. The CTA without a place starts when another ends. With as many as fit, and with an int8 kernel that has room for a third, on boards slowed to those bytes, against master, the mean and the worst call:

| board, bytes a clock | calls | |
|---|---|---:|
| RTX 5070 Ti at 10.1 | int8, 5 and 8 tokens, eleven formats, 44 calls | -1.2 % (+1.7) |
| | 16 bits, 6 and 8 tokens, Q4_K, Q6_K and IQ3_XXS | -1.9 % (+2.3) |
| at 6.5 | int8, the same 44 | -1.6 % (+1.1) |
| | 16 bits, the same | -1.9 % (+1.6) |
| RTX 4070 Ti SUPER at 7.3 | int8, six formats, 24 calls | -2.5 % (+1.1) |

With all the CTAs the law asks for the 16-bit calls took 3.3 and 2.8 % more than master on the slowed RTX 5070 Ti, up to 24. An int8 kernel with room for two CTAs and not three is as fast in the mean and has the worse worst calls (+3.3, +2.5 and +4.5), SwiGLU's. On the boards as they are the third CTA's room costs nothing: 44 calls on an RTX 5070 Ti -1.5 % against -1.6, 24 on an RTX 5090 0.2 % less than with room for two, RTX 4060 Ti, 4070 Ti, 4070 Ti SUPER and 4090 level.

H100, H200 and B200 bring an SM 10 to 20 bytes a clock, and no such board was here to time. Their wide int8 tiles run two CTAs, as before, and are compiled for two, as Ampere's are, without the companion's registers: with them 146 int8 kernels of sm_90 read their frame, eight times a unit.

**The compilers.** Reads and writes of the frame a unit, all loops of an architecture, before and after:

| nvcc | sm_86, 782 kernels | sm_89, 736 | sm_120a, 672 |
|---|---:|---:|---:|
| 12.8.93 | 588 -> 11 | 318 -> 0 | 2363 -> 5 |
| 13.4.92 | 525 -> 8 | 222 -> 0 | 1129 -> 45 |
| 13.5.37 | 525 -> 8 | 222 -> 0 | 1002 -> 39 |

`ninferno_frame_reads_test` holds a build of the lists' nvcc to 14 listed kernels, for 234 before. Under another nvcc it was skipped. Now it holds the family to a quarter of a read a kernel in the mean there, which the kernels before this change pass on no architecture, so a compiler that counts its registers otherwise fails the test.

**The code.** Ring kernels, before and after:

| | MB | past 64 KB | the largest, KB |
|---|---:|---:|---:|
| sm_86 | 38.0 -> 27.7 | 184 -> 4 | 101 -> 66 |
| sm_89 | 38.3 -> 28.3 | 229 -> 4 | 101 -> 66 |
| sm_120a | 33.5 -> 24.0 | 166 -> 5 | 108 -> 69 |

**The calls.** The new kernels against the ones before, percent, the mean and the worst call: sixteen formats, a matrix of 4096x3840 that adds and SwiGLU of 15360x3840, the weight from DRAM, 5 to 48 tokens of 16 bits and 5 to 64 of int8. Every number is of two passes, there and back, in one hold of the board, behind a run that is not counted: the build that runs first in a hold is up to 3 % faster (RTX 4090, 5070 Ti and 5090).

| | 16 bits, 8 to 32 columns | 40 to 64 | 72 to 96 | int8, 8 to 32 | 40 to 64 |
|---|---:|---:|---:|---:|---:|
| RTX 3060 | -2.4 (+1.9) | -7.2 (+2.2) | -11.0 (+2.1) | -7.0 (+3.1) | -9.2 (+2.9) |
| RTX 3090 | -2.6 (+1.7) | -9.2 (+1.1) | -15.5 (+0.7) | -5.5 (+6.7) | -12.8 (+1.8) |
| RTX 4060 Ti | -2.0 (+1.6) | -4.7 (+4.7) | -11.0 (+1.1) | -3.9 (+0.8) | -9.1 (+2.6) |
| RTX 4070 Ti | -2.9 (+2.4) | -6.4 (+3.8) | -14.8 (-0.5) | -5.7 (+1.7) | -13.3 (+1.8) |
| RTX 4070 Ti SUPER | -2.5 (+2.1) | -5.9 (+5.4) | -14.8 (+0.6) | -4.5 (+0.5) | -13.2 (+2.0) |
| RTX 4090 | -2.1 (+3.3) | -7.0 (+4.4) | -18.5 (+0.5) | -4.7 (+4.9) | -16.2 (+2.0) |
| RTX 5070 Ti | -4.4 (+0.9) | -9.5 (+0.4) | -18.3 (-0.0) | -7.4 (+0.1) | -14.1 (+1.6) |
| RTX 5090 | -5.2 (+1.8) | -13.2 (+0.5) | -22.0 (+0.2) | -8.7 (+9.1) | -19.1 (+0.4) |

Past +2 %: RTX 3060: Q5_K SwiGLU at 24 (int8) +3.1, Q4_0 SwiGLU at 48 (int8) +2.9, IQ3_S SwiGLU at 24 (int8) +2.7, IQ3_XXS SwiGLU at 32 +2.2, IQ3_XXS SwiGLU at 48 +2.1, IQ2_XXS SwiGLU at 48 +2.1; RTX 3090: Q4_K SwiGLU at 32 (int8) +6.7; RTX 4060 Ti: IQ1_S SwiGLU at 32 +4.7, Q2_K SwiGLU at 48 (int8) +2.6, IQ3_S SwiGLU at 48 (int8) +2.4; RTX 4070 Ti: IQ1_S SwiGLU at 32 +3.8, Q3_K SwiGLU at 24 +2.8, Q3_K SwiGLU at 5 +2.4; RTX 4070 Ti SUPER: IQ1_S SwiGLU at 32 +5.4, Q3_K SwiGLU at 16 +2.1, Q2_K SwiGLU at 48 (int8) +2.0; RTX 4090: Q5_K that adds at 5 (int8) +4.9, IQ1_S SwiGLU at 32 +4.4, Q2_K that adds at 5 (int8) +3.7, Q4_K that adds at 16 +3.3, IQ1_M that adds at 5 (int8) +3.3; RTX 5090: IQ2_S that adds at 5 (int8) +9.1, IQ1_S that adds at 5 (int8) +2.1. The two of Q2_K and of IQ2_XS on Blackwell are SwiGLU's alone; the same matrices that store take 0.3 to 5 % less. Q2_K's 1.1 us on the RTX 5090 and 1.8 on the RTX 5070 Ti are the same at K 2048, 3840 and 7680, so they lie at the tiles' ends, whose code has as many instructions as in a build that does not lose them, and no frame. IQ2_XS's grow with K: its loop over the units is 4 % longer.

**IQ2_XS and IQ2_XXS on Ampere.** Their shorter decodes of #1689 filled the 128 registers that their tiles of 24, 40 and 48 columns had, and calls of 20 and 24 tokens took up to 6.5 % (RTX 3060) and 8.6 % (RTX 3090) longer than before it. With the registers of fewer CTAs none does. 60 calls of 5 to 48 tokens of 16 bits take 11.2 % less in the mean on the RTX 3060 (the worst -1.7) and 13.7 % on the RTX 3090 (-1.0) than on master before either change; than with #1689 alone 7.6 (the worst +2.3) and 11.6 % (+1.7), and as many of int8 6.5 and 7.6 %.

**The rounds.** Milliseconds a round, two passes of each server in the order before, after, after, before:

| Board, file | requests | ms a round before | after | |
|---|---:|---:|---:|---:|
| RTX 5090, Qwen3.8 27B UD-Q4_K_S | 1 | 13.29 | 13.17 | -0.9 % |
|  | 4 | 18.43 | 17.90 | -2.9 % |
|  | 8 | 26.91 | 26.21 | -2.6 % |
| RTX 5090, Qwen3.5 9B Q4_K_M | 1 | 5.28 | 5.26 | -0.4 % |
|  | 4 | 7.65 | 7.55 | -1.3 % |
|  | 8 | 8.52 | 7.95 | -6.6 % |
| RTX 5090, Gemma 4 12B Q4_K_M, `--activations exact` | 1 | 6.56 | 6.49 | -1.0 % |
|  | 4 | 8.70 | 8.55 | -1.7 % |
|  | 8 | 9.78 | 9.48 | -3.1 % |
| RTX 5070 Ti, Qwen3.8 27B UD-IQ3_XXS | 1 | 18.79 | 18.86 | +0.3 % |
|  | 4 | 26.40 | 25.64 | -2.9 % |
|  | 8 | 36.04 | 34.17 | -5.2 % |
| RTX 5070 Ti, Gemma 4 12B Q4_K_M, `--activations exact` | 1 | 11.67 | 11.50 | -1.4 % |
|  | 4 | 13.68 | 13.13 | -4.0 % |
|  | 8 | 16.78 | 16.34 | -2.6 % |
| RTX 4090, Qwen3.8 27B UD-Q4_K_S | 1 | 20.93 | 20.82 | -0.5 % |
|  | 2 | 22.97 | 22.76 | -0.9 % |
|  | 4 | 27.87 | 26.76 | -4.0 % |
|  | 8 | 39.00 | 37.18 | -4.7 % |
| RTX 4090, Qwen3.5 9B Q4_K_M | 1 | 8.46 | 8.42 | -0.5 % |
|  | 2 | 9.88 | 9.82 | -0.6 % |
|  | 4 | 12.02 | 11.91 | -0.9 % |
|  | 8 | 13.68 | 13.35 | -2.4 % |
| RTX 4090, Gemma 4 12B Q4_K_M | 1 | 10.65 | 10.64 | -0.1 % |
|  | 2 | 11.62 | 11.60 | -0.2 % |
|  | 4 | 12.81 | 12.77 | -0.3 % |
|  | 8 | 13.39 | 13.32 | -0.5 % |
| RTX 4090, Gemma 4 12B Q4_K_M, `--activations exact` | 1 | 10.10 | 10.08 | -0.2 % |
|  | 2 | 11.08 | 11.05 | -0.3 % |
|  | 4 | 13.33 | 13.23 | -0.7 % |
|  | 8 | 14.18 | 14.02 | -1.1 % |
| RTX 4090, Gemma 4 12B Q4_K_M, `--activations exact`, five drafts | 4 | 13.96 | 14.23 | +2.0 % |
|  | 8 | 18.55 | 16.91 | -8.9 % |
| RTX 4070 Ti, Qwen3.5 9B Q4_K_M | 1 | 15.91 | 15.91 | +0.0 % |
|  | 2 | 18.18 | 18.17 | -0.1 % |
|  | 4 | 20.06 | 20.00 | -0.3 % |
|  | 8 | 22.09 | 21.77 | -1.5 % |
| RTX 4070 Ti, Gemma 4 12B Q4_K_M | 1 | 20.06 | 20.08 | +0.1 % |
|  | 2 | 21.59 | 21.56 | -0.1 % |
|  | 4 | 23.40 | 23.38 | -0.1 % |
|  | 8 | 26.45 | 26.26 | -0.7 % |
| RTX 3090, Qwen3.8 27B UD-Q4_K_S | 1 | 27.13 | 26.99 | -0.5 % |
|  | 2 | 30.56 | 30.16 | -1.3 % |
|  | 4 | 31.38 | 31.02 | -1.2 % |
| RTX 3090, Qwen3.5 9B Q4_K_M | 1 | 10.87 | 10.92 | +0.4 % |
|  | 2 | 12.65 | 12.59 | -0.5 % |
|  | 4 | 15.18 | 14.38 | -5.2 % |
|  | 8 | 17.29 | 16.22 | -6.2 % |
| RTX 3090, Gemma 4 12B Q4_K_M | 1 | 14.00 | 13.84 | -1.1 % |
|  | 2 | 13.66 | 13.58 | -0.6 % |
|  | 4 | 15.04 | 14.95 | -0.6 % |
|  | 8 | 18.25 | 17.94 | -1.7 % |

From the start of a server to its first answer, seconds, each start listed:

| Board, Gemma 4 12B Q4_K_M | before | after |
|---|---:|---:|
| RTX 5090 | 9.8, 9.7, 9.7, 9.7 | 9.9, 9.7, 9.7, 9.7 |
| RTX 4070 Ti | 14.1, 14.2, 14.2, 14.2 | 14.1, 14.1, 14.1, 14.2, 14.1 |

The first start of a new binary takes longer than these, before and after alike: it times its routes and warms its kernels anew. A prompt of 64 tokens starts answering after 22.8 ms for 23.7 on the RTX 4070 Ti and after 9.1 for 9.4 to 10.2 on the RTX 5090, one of 27 tokens after 21.5 for 21.6 and 10.2 for 10.4 to 11.4; one of 512 tokens takes the same (the median of 40 prompts, four starts of each server or more).

**Ampere's CTAs.** The calls whose tile an SM has room for four of (24 columns) or two of (from 40), formats of one to four bits, 4096x3840 that adds and that stores and 15360x3840 of SwiGLU, fewer CTAs against as many, both with the new store, mean and worst:

| columns | formats | RTX 3090 | RTX 3060 |
|---|---:|---:|---:|
| 24 | 9 | -6.0 %, -0.2 | -3.5 %, +3.8 |
| 40 | 7 | -18.8 %, -2.7 | -11.9 %, +6.8 |
| 48 | 4 | -20.1 %, -11.6 | -14.2 %, -3.9 |
| 56 | 1 | -23.6 %, -17.3 | -12.7 %, -7.3 |

The other formats' tiles are as many as before: their shared memory has room for no more.

**The cut of a small int8 matrix.** The calls whose CTAs the law changes, in every width it changes them, the new count against the old one, both with the new kernels:

| | format | matrices | calls | mean | worst |
|---|---|---:|---:|---:|---:|
| RTX 4090 | Q8_0 | 2 | 48 | -10.5 % | -5.2 |
| RTX 5090 | Q8_0 | 9 | 224 | -3.5 % | +3.4 |
| | Q4_0, Q4_K, Q5_K | 7 | 112 | -0.3 % | +6.2 |
| RTX 3090 | Q8_0 | 5 | 144 | -1.4 % | +1.9 |
| RTX 4070 Ti | Q8_0 | 1 | 32 | -1.0 % | +1.8 |
| RTX 4060 Ti | Q8_0 | 2 | 48 | -0.9 % | -0.2 |

The calls of the second row last 6 to 8 us.

**Split rows on Ampere: one CTA.** The first law of this change took split rows by the square of the columns past 16, fitted on matrices of up to 5120 values a row. Nine formats of a 2048x1024 matrix at 48 tokens then lost 3 to 19 % on an RTX 3090 to pairs of superblocks, at 64 tiles for 82 SMs, and the loss shrank with K: +11.0 % at 1024, +3.4 at 2048, -3.0 at 3072, -11.2 at 8192. The number was not the border's fault. The light formats ran two CTAs an SM, and the second cut each tile of 128 rows into twice the parts, whose sums go through memory. Two CTAs against one, percent, the mean and the worst call, by the units of 128 rows by 256 values an SM has:

| units an SM | RTX 3060 | RTX 3090 |
|---|---:|---:|
| to 4 | +4.3 (+8) | |
| 4 to 16 | +13.9 (+26) | +10.2 (+21) |
| 16 to 97 | +2.7 (+24) | +12.1 (+57) |

With one CTA the border is smooth and the same on both boards, and a law of one number holds it. All of an SM's registers for the one CTA (255 a thread, not 128) change its calls by 0.1 to 0.9 %, so the kernels stay as they are.

Where a call has a whole tile for each of the two, nothing is cut, and the second CTA may fill what the first leaves of its SM. It does on the RTX 3060 in the codecs whose warps have few instructions a unit, and not on the RTX 3090, whose SMs have fewer of the DRAM's banks. Two against one, percent in the mean, 113 calls of 64 to 272 tiles for the RTX 3060's 28 SMs and 14 of 224 for the RTX 3090's 82, by a warp's instructions a unit at 24 columns:

| | IQ2_XXS 960 | IQ1_S 990 | Q2_K 1096 | IQ3_XXS 1110 | IQ4_XS 1170 | IQ3_S 1180 | Q3_K 1206 | IQ2_XS 1336 | IQ1_M 1376 | IQ2_S 1536 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 3060 | -3.6 | -4.8 | -6.4 | -2.8 | +5.5 | -2.2 | +12.7 | +4.0 | +2.0 | +3.9 |
| RTX 3090 | -1.2 | | | +9.6 | | | +46.1 | | +4.3 | |

So an SM runs two below 1140 instructions, on a board of six banks an SM, of a call with two tiles for each. Against master 80 calls of ten formats on the RTX 3060 (SwiGLU of 15360x3840 and 17408x5120 and 8192x2048 that stores, 24 to 48 tokens) take 3.3 % less in the mean and 3.2 more at worst; with one CTA in all of them they took 1.2 % less and 7.0 more.

What is left is the DRAM. Split rows read a row's bytes in pieces half as long, so a tile holds twice the DRAM's rows open. To 32 columns a call may wait for that and not for its warps: past 16 units an SM split rows were up to 42 % slower than pairs on the RTX 3090, whose SMs have 4.7 banks each, and in no format slower in the mean on the RTX 3060 with 6.9. So there they ask for six banks an SM, or for a unit that runs twice as long as it is read, or for a codec that decodes long (IQ4_XS and IQ3_S), which waits for its decode in pairs. What is picked against the faster of the two, 397 calls on the RTX 3060 and 602 on the RTX 3090, thirteen formats, 17 to 48 tokens, mean and worst:

| | RTX 3060 | RTX 3090 |
|---|---:|---:|
| pairs everywhere | 8.7 (36) | 5.9 (37) |
| split rows everywhere, one CTA | 0.6 (14) | 3.3 (42) |
| this law | 0.3 (11) | 0.2 (13) |

On 220 and 236 of these calls the two CTAs were timed as well. Against the fastest of the three master's law with its two CTAs took 3.2 and 4.3 % more, the first law of this change 3.9 and 3.9, this one 0.8 and 0.1. The number of units that is best for the RTX 3060 alone (5) leaves 0.4 % on the RTX 3090, the RTX 3090's (8) 0.3 % on the RTX 3060. Two groups of a board's decisions lie on the border itself and move to the slower side: matrices of 1024x4096 at 32 and 33 tokens on the RTX 3060 (32 decisions, 1.4 % in the mean, 9.1 at worst) and at 33 on the boards of 46 to 48 SMs (16, 3.0 % by their neighbours); a term of its own for them saves 0.05 % over 1247 calls. Of the decisions that change on the RTX 3090 a review drew 90 at random and timed both tiles on the new kernels: 7.0 % less in the mean. Eight take 2.0 to 3.4 % more in split rows (Q2_K of 5120x17408 that stores at 17 and 24 tokens, IQ2_XXS, IQ3_S and Q2_K of 4096x4096 at 32, IQ2_XXS of 6144x5120 that adds at 17), and one 6.3 % more in pairs (IQ3_XXS of 17408x5120 that stores at 32): the price of a law of few numbers. The calls of 28672x8192 at 17 and 24 tokens that a review had found 7 to 10 % slower in pairs (IQ1_M, and IQ2_XXS of SwiGLU) stay with split rows, 6 and 8 % faster than pairs with one CTA.

**The 16-bit tile's border on Ampere and HBM's boards.** `ring_verify_pays` counted quarters of a unit a CTA. With the registers its columns ask for a CTA is one of fewer, so the count let through calls of half the work: Q3_K of 2560x2560 at 18 to 20 tokens +11 % and of 2048x1024 +15 % on an RTX 3060, Q2_K of 1024x2048 +8 %. The tile's cost is one start and end a tile row, its gain grows with the units an SM multiplies, and it loses less the more columns the matrix kernel makes separate passes for. So: units an SM, less 1.5 a tile row, at least 22 / tokens + 1.5, for a codec with a table 32 / tokens. The tokens count in whole tiles of eight, for from 5 to 8 and from 9 to 16 neither kernel's time moves, and to 24: past them the two keep their distance. The tile against the matrix kernel, what is picked over the faster of the two, mean and worst:

| | RTX 3060, 722 calls | RTX 3090, 758 calls |
|---|---:|---:|
| the tile everywhere | 13.9 (71) | 13.8 (81) |
| never | 6.3 (67) | 6.6 (69) |
| master | 5.3 (52) | 4.3 (45) |
| the quarters of a CTA, with fewer CTAs | 3.7 (52) | 2.3 (45) |
| units an SM, the tokens as they are, the best numbers | 1.1 | 0.9 |
| this law | 0.6 (22) | 0.6 (21) |

Six matrices the fit did not have, 3 to 9 M weights in seven formats at 6 to 48 tokens, were told before they were timed: 2.2 % (33) on the RTX 3060 and 1.0 (17) on the RTX 3090, 216 calls a board, where master's rule leaves 11.8 (60) and 9.8 (63). They also chose between 22 and 20 for the first row, which the fit could not tell apart: 20 leaves 3.3 and 1.8.

**Q8_0, and a format the fit did not have.** The fit had fourteen of the sixteen formats. Q8_0 was timed with them, but the script that joined the times to the codecs did not know its name and left it out without a word; a review found its calls slower. IQ4_NL had not been timed at all. On the new kernels, against the matrix kernel that the ranking picks (not the shape's own, which the first records of Q8_0 had for some shapes), three epilogues, 5 to 48 tokens, what is picked over the faster of the two, mean and worst:

| | RTX 3060, 480 calls | RTX 3090, 480 calls |
|---|---:|---:|
| the tile everywhere | 12.2 (75) | 11.9 (55) |
| never | 10.1 (150) | 10.7 (183) |
| master | 9.4 (55) | 7.1 (53) |
| the numbers of the other codecs without a table | 2.4 (32) | 3.4 (55) |
| Q8_0's own | 0.7 (17) | 1.1 (33) |

Q8_0 has nothing to decode, and its unit is read for longer than either kernel computes on it, so to 16 tokens the tile only adds its launch, its quantizer and its ends: 4 us, at any size. Past them the matrix kernel reads the weight a second time or computes for longer, and the tile gains by the tokens. So its row has no term without the tokens, 100 / tokens, and counts them to 48. And a matrix kernel takes a row's K whole: on an RTX 3090 a matrix of 1024 rows gives work to 8 or 16 of the 82 SMs, and the tile, which cuts K, leads there from fewer units, so an eighth of a row of tiles an SM counts for it whatever the rows. In the mean over the other formats that term moves nothing. The number that is best for one board leaves 1.3 and 1.1 % on the other.

The first form of this row took the tokens as they are. Its mean was the same, but 5120x5120 and 8192x4096 of SwiGLU went to the matrix kernel at 5 to 8 tokens on the RTX 3090 for 27 to 41 % more; in whole tiles of eight 8192x4096 stays with the tile. What is left there, 5120x5120 at 27 to 33 %, is the matrix kernel's schedule: the ranking picks one CTA of eight warps, 55 us, where one of sixteen takes 41.5, as long as the tile.

Three matrices of Q8_0 left out of the fit (1536x4096, 1024x6144 and 6144x1536, 99 calls a board): 1.1 and 0.3 %, by the first row 3.8 and 8.3, master 3.8 and 11.0. The same row, not fitted there, leaves 0.8, 1.2 and 0.5 % on an RTX 4070 Ti, 4070 Ti SUPER and 4090 (single calls that store, 63 to 144 a board), where the quarters of a CTA leave 4.8, 12.0 and 5.2, 1.8 for 2.4 on an RTX 5090, and 4.4 for 9.5 on an RTX 4060 Ti. Those boards' border is decision 186's.

IQ4_NL by the numbers of the codecs without a table: 3.4 and 2.0 % (90 calls a board), master 4.5 and 1.5. Half of its loss is the other kernel's. At 9 to 16 tokens the ranking picks two token tiles of four warps for it, where one is 7 to 17 % faster (1024x2048 and 1024x2560 on an RTX 3060); IQ4_XS, whose decode costs the same, has the right one there and loses 7 to 14 % at 24 and 32 tokens of 2048x2048. The ranking's schedules are a finding of their own.

**Who has a shape's calls that the tile leaves.** Q8_0 has kernels of its own for fifty shapes. They were made on the RTX 5090, and a call of such a shape that no rule claimed ran on them until a duel said otherwise. What each of the three takes over the fastest, the calls that the tile's rule leaves, 16 bits, 5 to 48 tokens, mean and worst:

| | calls | own kernel | the ranking's | the tile |
|---|---:|---:|---:|---:|
| RTX 3060 | 31 | 52 (150) | 0.3 (8) | 22 (55) |
| RTX 3090 | 64 | 53 (321) | 1.3 (24) | 20 (43) |
| RTX 4070 Ti | 7 | 77 (101) | 0 | 45 (61) |
| RTX 4070 Ti SUPER | 7 | 50 (61) | 0 | 41 (50) |
| RTX 4090 | 30 | 45 (420) | 0 | 36 (68) |
| RTX 5090 | 47 | 38 (432) | 5.2 (40) | 19 (52) |

With int8, 5 to 48 tokens: RTX 4060 Ti 6 calls, own +30 %, the ranking's +2, the tile +19; RTX 4070 Ti 19, +44, 0, +23; RTX 4070 Ti SUPER 19, +32, 0, +27; RTX 4090 34, +28, 0, +28; RTX 5090 40, +32, +8.7, +8.0. On an RTX 5070 Ti, without a duel, 16 bits +11.6 own and +7.2 the ranking's, int8 +20.6 and +2.8, but 23 of 52 calls take more than 2 % longer than on the own kernel (1024x2048 that stores at 24 tokens, 5.83 us and 7.45).

So the ranking has them, and the start still times the shape's kernel with the rest: on the RTX 5090 it is faster than the ranking's in a quarter of the calls, by up to 28 % (2048x4096 at 24 tokens).

What a call of Q8_0 takes now over what master's route took, on the same kernels, the timed calls whose route changes, in the mean and at worst: RTX 3060 246 calls, -14.2 % (+10.0, 4096x1024 that adds at 20 tokens); RTX 3090 315, -13.5 (+32.5, 5120x5120 of SwiGLU at 5); RTX 4070 Ti 7, -43 (-40); RTX 4070 Ti SUPER 7, -33 (-30); RTX 4090 30, -25 (-1.5); RTX 5090 47, -12 (+39.8, the 2048x4096 above). On the RTX 4060 Ti no route changes.

The two worst have causes of their own. 5120x5120 of SwiGLU is the ranking's pick of a schedule, 55 us where another takes 41.5 (#1717); no model file we have carries it. 2048x4096 is a schedule the generic kernels lack: its own kernel runs two tiles of eight tokens with K over eight warps, and the best of theirs takes 13.7 us (#1540). Where that matrix is met: in the trunks of the 35B mixtures its calls may take int8, and `--activations exact` has the tile run it at every width, so a call of 16 bits is left in the DFlash drafter of Qwen3.6-35B-A3B alone, six a draft. In real starts on an RTX 5090 (UD-IQ3_XXS, `--spec dflash --draft-tokens 7`) a duel gave the call of 16 tokens back to the shape's own kernel (10.9 us for 11.3), and none was held for the 24 tokens of three requests: `duel_order` drops the calls that together would save less than a quarter of a percent of the rounds. There the ranking's kernel runs it, 25 us of a round of 8.0 ms.

**The border on RTX 40 and 50.** The same form is better on Ada and Blackwell too, but their tiles leave the weight walk's companion its marks, and a call beside it is not a call alone. The border there is decided by rounds (decision 186). Until then it is the quarters of a CTA, counted for the CTAs that an SM's memory and its banks have room for (`ring_shares_of`), as on master, and not for those its kernels leave registers for: the laptops' RTX 5070 Ti and 5080 had moved 40 choices to the tile by the smaller count alone, IQ2_S at 5 and 8 tokens among them, which takes longer in it on the RTX 5070 Ti and the RTX 5090.

**Not taken.**
- *The launch bound with the same number of CTAs.* It cannot say the room of a kernel beside them, and on Ampere ptxas orders the loops in 2 % more clocks with it.
- *`--register-usage-level`.* Every value but the default leaves more of the frame in the loops (sm_120a: 1861 reads and writes).
- *The addresses themselves as the spare values, or the copies' addresses as 32-bit offsets.* The loop reads them, so ptxas moves others out.
- *No registers free on Blackwell, or a twentieth.* With none the calls of 28 and 32 tokens take 1.7 % more than with a tenth (RTX 5090, 72 calls). With a twentieth as long on an RTX 5090 (168 calls of 20 to 32 tokens) and 1.6 % more on an RTX 5070 Ti (72 calls).
- *Spare registers in the int8 tiles.* Their values do not fill a thread's registers, and the loops come out longer.
- *Two CTAs of split rows by the units alone.* Past 30 units an SM at 40 and 48 columns the second CTA is level on the RTX 3060 (-0.8 and +1.6 % in the mean over the formats) and 8.5 % slower on the RTX 3090.
- *Tiles an SM without K* for either border: it leaves 1.1 % on the RTX 3060 and 3.2 on the RTX 3090 in int8.
- *A higher bar for the cut of a small int8 matrix* (`kRingCutSaves` 0.965 for 0.97): the 142 cells it moves on an RTX 4060 Ti are 2.4 % slower in the mean.

**What would reverse it.** A compiler under which the loops of a build read the frame again (`ninferno_frame_reads_test` says so); a board on which a served round takes 1 % longer than before.

## 151. The rounds of the Qwen family verify side drafts too (24.12, two models, servers on three boards)

**Question.** A round of Gemma 4 verifies the drafter's next choices in the columns its chain leaves free
([127](#127-side-drafts-a-rounds-free-columns-hold-the-drafters-next-choices-2312-rounds-recorded-on-three-models-servers-on-six-boards)).
The tables there say that they mend as many breaks of Qwen3.8 27B. But its layers are of two kinds. An attention layer can read around a
column. A GDN layer has a state that every column changes for the next. What does a side column cost there?

**Decision.** `--side-drafts auto` gives them to every MTP round of Qwen 3.5, 3.6 and 3.8, by the price of 127.

- *The recurrence walks the chain once.* A side column starts from the state its parent leaves and nothing starts from it: the kernel takes
  it beside the chain's next column, from a copy of the state in the same registers, and drops the copy. So `m` side columns are `m` columns
  of arithmetic and no pass over the state. The convolution before it reads the three tokens of the column's own path.
- *What an accepted one leaves* is what a chain would have left, bit for bit. The record of a round keeps every column's transition. The
  fold replays the chain up to the parent and then the side column's.
- *Its keys and values* stand past the chain, and move to their place in all attention layers in one launch.
- *The MTP layer* reads the target's hidden of the accepted column at its place, and the round goes on as one without side drafts.

**Measured, rounds.** Greedy prompts of the real-model test (`ninferno_speculation_side_drafts_real_test`), Qwen3.8 27B with three drafts,
rounds until all answers are written, no side drafts / 2 / 10:

| Board and quantization | rounds | breaks mended |
|---|---|---|
| RTX 5090, UD-Q4_K_S | 250 / 231 / 219 | - / 52 / 84 |
| RTX 3090, UD-Q4_K_S | 255 / 226 / 212 | - / 45 / 78 |
| RTX 4070 Ti SUPER, UD-IQ3_XXS | 261 / 245 / 234 | - / 48 / 120 |

**Measured, served.** `unsloth/Qwen3.5-9B-MTP-GGUF` Q4_K_M, whose default start drafts with its MTP layer, `--side-drafts auto` against `off`, 20
chats of 256 tokens a stream, the arms in the order off, auto, auto, off: tokens a second and ms a round.

| Board | requests | off | auto | |
|---|---:|---:|---:|---:|
| RTX 4070 Ti SUPER | 1 | 221.1, 11.74 | 252.1, 12.14 | +14.0 % |
|  | 2 | 386.9, 12.27 | 431.6, 12.62 | +11.6 % |
|  | 4 | 696.4, 13.65 | 732.8, 14.63 | +5.2 % |
| RTX 5090 | 1 | 531.8 | 586.1 | +10.2 % |
|  | 2 | 947.1 | 981.8 | +3.7 % |
|  | 4 | 1610.9 | 1667.9 | +3.5 % |
| RTX 3090 (off once) | 1 | 265.3, 9.78 | 289.2, 10.04 | +9.0 % |
|  | 2 | 444.7, 10.81 | 480.8, 11.35 | +8.1 % |
|  | 4 | 803.8, 11.25 | 793.5, 11.47 | -1.3 % |

- *Four requests on the RTX 3090 lose 1.3 %.* The load table takes the depth by the chain's price alone and the side drafts after it;
  the two want one price.

**Not covered.**

- *The choice of a drafter* rests on pairs measured without side drafts. The plain `unsloth/Qwen3.5-9B-GGUF` starts with DFlash, which has none:
  234 and 651 tokens a second at one and four requests on an RTX 4070 Ti SUPER, less than MTP gives there now.
- *Qwen4.* Its PLE history and its QSA tails advance along a chain. Three drafts with five side drafts would give 14 % more tokens a round,
  and a column of a mixture of experts costs more than that yet (127).
- *Mixtures of experts* of this family take none by default, for the same reason. `--side-drafts N` gives them.

**What would reverse it.** A served cell that loses 1 % or more against `--side-drafts off`, twice, in the paired protocol.

## 152. A prompt's Gated DeltaNet control splits K at every width, and so does a BF16 matrix of few rows (24.12, byte tests on five architectures, the call's time on four boards, prompts of three models on seven)

**Question.** The control of a Gated DeltaNet is a norm, two matrices of a row a head (32 x 4096 in Qwen3.5 9B, 48 x 5120 in Qwen3.8 27B)
and two gates. A prompt's call of up to 16 tokens ran it as one kernel and a longer one as four launches. So a token's g and beta, and the
recurrent state after it, followed the size of the call that carried it. And with BF16 rows the four launches took 250 us on an RTX 4090 at
any width: 6 ms of the 15 to the first token of a prompt of 27 tokens. Which form gives a token the same bytes in every call, and why does a
matrix of 131 thousand weights take as long as one of a hundred times as many?

**Why.** A prompt's BF16 matrices run on the staged tile: 128 rows by 128 tokens, one chain of sums over K. A matrix of 32 rows is one such
tile, so to 128 tokens one CTA goes through all of K, 64 columns after 64, while the other SMs wait: 120 us for each of the two. NVFP4 and
FP8 rows had tiles of the same kind. Gemma 4 E4B has two matrices like these in each of its 42 layers, 256 x 2560 and 2560 x 256.

**Decision.** For the prefill profile. Decode, verify and the exact profile keep their forms.

- *The control of BF16 and Q8_0 rows is the kernel split in K at every width* (`gdn_norm_gating_split_k`), the one a verify takes. A CTA has
  64 columns of K for a tile of tokens. The splits follow D alone and are added in one order, so a token's bytes are the same in every call
  and on every board. Past 32 tokens the tiles are of 64 tokens, 1,024 a pass, and a CTA takes every sixteenth split, one after another with
  the next one's operands on their way, in the order a narrow call adds them. So a call leaves 16 partial sums an output and not 64, and the
  chains fill the SMs: 256 CTAs at 1,024 tokens.
- *The control of NVFP4 and FP8 rows stays composed, on the routes of the invariant profile*, whose bytes are the same in every call too.
- *A BF16 matrix of up to 256 rows, two of the staged tile's, splits K among the warps of a register-MMA CTA* (`few_rows_route`) at every
  width, eight ways from a K of 1,024 on and four from 512. K alone decides, so these bytes hold as well.
- *A BF16 matrix with a K under 512* leaves the staged tile for the register MMA's tiles, which add the same sums in the same order.

**The control's time**, us a call, before / after, at 1, 27, 64, 256, 1,024 and 4,096 tokens:

| Board | Rows | 1 token | 27 | 64 | 256 | 1,024 | 4,096 |
|---|---|---:|---:|---:|---:|---:|---:|
| RTX 5090 | Q8_0, 32 x 4096 | 2.2 / 4.2 | 14.6 / 5.8 | 15.3 / 10.2 | 26.4 / 10.3 | 52.9 / 15.8 | 203 / 64.4 |
| | BF16, 32 x 4096 | 2.1 / 4.2 | 236 / 5.9 | 235 / 10.0 | 235 / 10.2 | 238 / 14.3 | 249 / 57.4 |
| | Q8_0, 48 x 5120 | 2.3 / 5.2 | 15.4 / 6.2 | 16.1 / 12.3 | 29.3 / 14.3 | 59.8 / 22.7 | 230 / 90.2 |
| | NVFP4, 32 x 4096 | 61.0 / 6.2 | 62.3 / 10.0 | 63.7 / 10.5 | 66.9 / 11.9 | 72.6 / 16.4 | 92.3 / 44.2 |
| | FP8, 32 x 4096 | 25.4 / 6.0 | 29.8 / 10.1 | 31.0 / 10.5 | 52.7 / 11.9 | 55.0 / 16.5 | 64.2 / 44.8 |
| RTX 5070 Ti | Q8_0, 32 x 4096 | 2.2 / 4.2 | 14.4 / 5.9 | 17.4 / 10.0 | 33.0 / 10.3 | 81.4 / 26.7 | 397 / 118 |
| | BF16, 32 x 4096 | 2.0 / 4.2 | 237 / 5.9 | 236 / 10.0 | 237 / 10.3 | 242 / 26.6 | 294 / 115 |
| | Q8_0, 48 x 5120 | 2.4 / 5.9 | 15.5 / 6.2 | 18.5 / 12.3 | 40.6 / 14.4 | 98.1 / 40.8 | 508 / 172 |
| | NVFP4, 32 x 4096 | 62.2 / 6.2 | 63.2 / 9.9 | 63.7 / 10.3 | 68.3 / 12.1 | 79.4 / 23.4 | 173 / 114 |
| | FP8, 32 x 4096 | 25.8 / 6.0 | 29.9 / 9.9 | 30.5 / 10.3 | 51.1 / 12.1 | 56.2 / 24.2 | 128 / 115 |
| RTX 4090 | Q8_0, 32 x 4096 | 2.9 / 4.3 | 22.0 / 4.7 | 22.9 / 10.0 | 33.6 / 10.9 | 76.0 / 20.8 | 330 / 86.3 |
| | BF16, 32 x 4096 | 2.7 / 4.1 | 250 / 4.4 | 249 / 9.3 | 250 / 10.6 | 254 / 21.3 | 267 / 91.2 |
| | Q8_0, 48 x 5120 | 3.0 / 4.3 | 21.6 / 4.9 | 23.5 / 13.7 | 37.5 / 15.6 | 89.0 / 30.2 | 404 / 132 |
| | NVFP4, 32 x 4096 | 78.7 / 12.4 | 80.0 / 19.3 | 72.8 / 19.6 | 74.1 / 20.6 | 85.3 / 26.8 | 164 / 57.1 |
| | FP8, 32 x 4096 | 50.5 / 12.3 | 57.9 / 18.9 | 60.2 / 19.7 | 99.0 / 21.1 | 103 / 26.3 | 115 / 56.9 |
| RTX 3060 | Q8_0, 32 x 4096 | 4.6 / 5.7 | 28.2 / 7.5 | 30.4 / 13.9 | 113 / 44.5 | 316 / 148 | 1257 / 590 |
| | BF16, 32 x 4096 | 4.1 / 5.4 | 360 / 6.9 | 361 / 14.7 | 368 / 45.5 | 409 / 157 | 919 / 631 |
| | Q8_0, 48 x 5120 | 4.5 / 5.9 | 29.5 / 9.7 | 33.8 / 20.3 | 124 / 64.0 | 383 / 210 | 1524 / 839 |
| | NVFP4, 32 x 4096 | 125 / 15.4 | 127 / 25.6 | 130 / 29.1 | 158 / 41.8 | 267 / 138 | 836 / 442 |
| | FP8, 32 x 4096 | 65.7 / 14.5 | 76.9 / 25.3 | 79.6 / 28.5 | 157 / 41.5 | 210 / 139 | 561 / 447 |

A call of one to seven tokens pays 0.1 to 2 us a layer for the one form (to 3 on an RTX 2080 Ti, 3 to 5 on a Quadro GV100), a chat's prompt has none since DECISIONS 129.

**Prompts**, ms to the first token, `--spec none`, the two servers in turns (A B B A):

| Board | Model | 27 tokens | 128 | 512 | 1,024 | 4,096 |
|---|---|---:|---:|---:|---:|---:|
| RTX 5090 | Qwen3.5 9B Q4_K_M | 11.8 / 6.2 | 17.4 / 11.7 | 34.5 / 30.9 | 56.1 / 54.6 | 228 / 219 |
| | Qwen3.8 27B UD-Q4_K_S | 18.5 / 18.3 | 33.0 / 32.7 | 102.4 / 102.3 | 189.7 / 190.0 | 768 / 768 |
| | Gemma 4 E4B Q4_K_M | 8.4 / 5.2 | 11.9 / 8.6 | 24.5 / 21.3 | 38.2 / 36.0 | 150 / 143 |
| RTX 5070 Ti | Qwen3.5 9B Q4_K_M | 15.1 / 9.6 | 24.3 / 19.0 | 61.8 / 57.9 | 111.7 / 108.4 | 451 / 437 |
| | Qwen3.8 27B UD-IQ3_XXS | 31.3 / 31.4 | 69.8 / 69.6 | 236.1 / 235.4 | 454.7 / 453.4 | 1831 / 1824 |
| | Gemma 4 E4B Q4_K_M | 10.2 / 7.1 | 17.0 / 14.1 | 41.5 / 39.0 | 72.7 / 70.8 | 290 / 283 |
| RTX 4090 | Qwen3.5 9B Q4_K_M | 14.9 / 9.1 | 20.9 / 15.0 | 41.6 / 36.0 | 72.2 / 68.5 | 289 / 275 |
| | Qwen3.8 27B UD-Q4_K_S | 28.5 / 27.8 | 44.5 / 43.7 | 127.5 / 126.5 | 241.3 / 238.6 | 972 / 964 |
| | Gemma 4 E4B Q4_K_M | 10.2 / 6.9 | 15.4 / 11.8 | 29.2 / 26.4 | 47.5 / 45.6 | 187 / 178 |
| RTX 4070 Ti | Qwen3.5 9B Q4_K_M | 20.9 / 15.0 | 28.8 / 23.5 | 72.9 / 68.1 | 131.4 / 126.8 | 530 / 511 |
| | Gemma 4 E4B Q4_K_M | 13.2 / 10.0 | 19.4 / 16.3 | 46.0 / 43.5 | 81.8 / 80.4 | 332 / 326 |
| RTX 3060 | Qwen3.5 9B Q4_K_M | 31.8 / 23.7 | 63.3 / 56.3 | 203.1 / 198.2 | 386.7 / 382.9 | 1559 / 1544 |
| | Qwen3.8 27B UD-IQ2_XXS | 96.7 / 95.9 | 216.2 / 213.2 | 803.6 / 798.4 | 1588 / 1579 | |
| | Gemma 4 E4B Q4_K_M | 20.3 / 14.9 | 40.4 / 36.7 | 125.7 / 124.7 | 240.7 / 243.9 | 1025 / 1033 |
| RTX 2080 Ti | Qwen3.5 9B Q4_K_M | 31.8 / 25.5 | 68.1 / 56.5 | 201.4 / 191.2 | 389.1 / 378.3 | 1576 / 1534 |
| | Gemma 4 E4B Q4_K_M | 21.7 / 17.9 | 51.7 / 43.4 | 133.5 / 130.1 | 262.2 / 258.4 | 1100 / 1085 |
| Quadro GV100 | Qwen3.5 9B Q4_K_M | 120.0 / 118.3 | 134.0 / 132.8 | 219.1 / 217.3 | 348.1 / 344.9 | 1406 / 1392 |

The 27B's shortest prompt here has 53 tokens. Its control has Q8_0 rows, whose former form was the quicker one: on an RTX 5090 the 48
layers' took 0.94 ms of such a prompt, and take 0.58 now. Qwen3.5 9B in NVFP4 (AxionML), RTX 4070 Ti: 28.0 / 26.5, 41.5 / 40.1, 117.8 /
116.7, 223.0 / 222.2 and 889 / 886 ms.

The two points that lose are E4B's long prompts on the RTX 3060, 1.3 and 0.8 %. There the staged tile's 16 CTAs nearly fill the 28 SMs, and
the split costs energy, not time: a layer's two matrices take 223 us for 230 at 1,024 tokens, but every warp reads its own rows and tokens,
230 MB from the L2 for 42. The board is at its 170 W all along a long prompt, and its clock falls from 1,847 to 1,837 MHz. The long calls
cannot keep the staged tile, for they would add up otherwise than the short ones.

**Bytes.** `ninferno_gdn_gating_proj_test` cuts one call of 4,096 tokens into calls of 1, 2, 7, 16, 17, 32, 33, 64, 65, 128, 1,024 and 1,025
at four offsets, BF16, Q8_0, NVFP4 and FP8 rows: h, g and beta are the same words on an RTX 5090, 5070 Ti, 4070 Ti, 4060 Ti, 3090, 3060,
2080 Ti and a Quadro GV100. `ninferno_prefill_narrow_calls_test` does so for BF16 matrices of 256 x 2560, 2560 x 256, 32 x 4096, 48 x 5120,
256 x 640 and 256 x 448.

**A conversation continued from the cache.** 24 conversations of four questions with Qwen3.5 9B Q4_K_M under `fast`, each answered from the
cache and from nothing, 96 greedy tokens, RTX 4070 Ti: the answers part in 20 of 24 before, in 21 with this, in 20 with the attention of
DECISIONS 146 as well. The last cause is the int8 ring tile, which takes a prompt's calls of up to 64 tokens (DECISIONS 135): what follows a
restored state is such a call, and a cold prompt has the same tokens in a long one, whose products are FP16. With the wide tile for those
calls too, 0 of 24 part and all 2,054 log-probabilities are the same. It would cost a prompt of 27, 40, 56 and 64 tokens 2.0, 2.9, 1.6 and
1.2 ms of 15.0, 15.6, 16.8 and 17.4 there.

**Decode.** The narrow form keeps its machine code, word for word, on sm_86, sm_89 and sm_120a; on sm_75 some instructions stand in another
order. It took care: written with helpers shared with the wide form it was 0.1 to 0.2 us a call slower at first. ptxas gives another order
of instructions when a helper reads `threadIdx.x` or the rows anew, or when a fold finds its part before its line. `cuobjdump -sass` of the
file before and after a change says it at once.

**What it costs.** The control's workspace is 4.2 MB with 32 heads and 6.3 MB with 48, that of a pass of 1,024 tokens. No plan of Qwen3.5 9B
or Qwen3.8 27B on an RTX 4090 changes at 1 to 8 requests. The server grows by 0.05 MB on Ada and Ampere and by 0.5 of 1,241 on Blackwell. A
server's start takes the time it took or a little less, from its launch to the first answer, before / after, the first start and the next:
Qwen3.5 9B 12.7 / 11.7 and 11.9 / 10.9 s on an RTX 4090, 14.6 / 13.6 and 13.2 / 12.3 on an RTX 5070 Ti, 31.7 / 30.4 and 31.0 / 30.0 on an
RTX 3060; Gemma 4 E4B 11.2 / 10.7 and 10.4 / 9.8, 11.8 / 11.2 and 10.9 / 10.3, 22.5 / 21.8 and 22.1 / 22.0; Qwen3.8 27B 26.2 / 26.1 and 25.7
/ 25.4 on the RTX 4090, 37.7 / 37.8 and 37.2 / 37.7 on the RTX 5070 Ti (the mean of two).

**Tried and left.**

- *A CTA a head and tile of tokens* (`gdn_norm_gating_simt`) at every width: 7 us for the split's 4.5 at 27 tokens on an RTX 4090 and 163
  for its 21 at 1,024, for each head reads all of x. Qwen3.5 9B took 3 to 4 % longer at 1,024 and 4,096 tokens than with the split on an RTX
  4090, 5070 Ti and 3060.
- *The composed form on the invariant profile's routes for BF16 rows too*: 19 us for 4.5 at 27 tokens on the RTX 4090. It wins from 2,048
  tokens a call on there and from 256 on the RTX 3060, a quarter of a per cent of a prompt. Q8_0 rows take 460 us so at 1,024.
- *Larger tiles for the split of 256 x 2560*, 32 rows by 32 tokens and 16 by 64: 114 and 128 us for 137 on the RTX 3060, whose long prompts
  took 0.4 % less with the first, and no difference on an RTX 4090. Not worth a schedule in every format.

**What would reverse it.** A prompt that starts its answer 1 % later on two boards.

## 153. The ring tile takes the verify calls of the 1- and 2-bit formats, Q4_0 and Q8_0 by the work an SM gets, and IQ2_XXS and IQ2_XS decode by one byte permute (24.12, races on eight boards, servers on five boards)

**Question.** The ring tile reads the weight of a verify call once, by every SM, to the end ([126](#126-the-ring-tile-takes-the-verify-calls-from-five-tokens-and-a-round-is-priced-at-the-kernels-its-dispatch-takes-2312-races-on-eight-boards-rounds-of-eight-cards)).
Its band had the K-quants from Q3_K on and the codebook formats from IQ3_XXS on. It reads Q2_K, IQ2, IQ1, Q4_0 and Q8_0 too, and there the
ranking and the start's duel decided call by call. What do these formats run past eight tokens, where no duel is held?

**Measured, a call.** One call after an L2 flush, the ring tile against the best other int8 route, three matrices of 3840×3840 to 15360×3840:
17 to 45 % shorter over nine to thirty-two tokens in the 1- and 2-bit formats on all eight boards (56 % at most), 7 to 38 in Q4_0, 2 to 36 in
Q8_0 ([the table](kernel-proposals.md#am-the-ring-tile-a-verifys-weight-read-once-by-every-sm-to-the-end-pr-b-built-before-its-entry)).
The register MMA reads the weight once a 16 columns, and a small format's rows are short: its tile spends the call on products the DRAM waits for.
A default start mostly ran that one there, with 16-bit activations: on an RTX 4090 a 4096×4096 matrix at 8 to 32 tokens in IQ2_XXS, IQ1_M,
Q2_K, Q4_0 and Q8_0 alike. On the tile these calls round their activations to int8, as the larger formats' do since 126 and as the calls of up to
eight tokens did where a duel chose the tile. `fast` allows that; `--activations exact` ran the tile's 16-bit form before and does now.

**Decision.** These formats join `ring_verify` from five tokens, and ask the work at every width of the band (`ring_verify_by_work`):

- Past eight tokens the law of [134](#134-a-16-bit-ring-tile-takes-a-call-of-up-to-48-tokens-in-one-pass-past-eight-tokens-the-rule-gives-the-tile-a-call-by-the-work-its-sms-get-and-a-kernels-reads-of-its-frame-are-listed-2412-races-on-four-boards-rounds-on-eight)
  (`ring_verify_pays`) stands as it is.
- At five to eight tokens the formats already in the band leave a small matrix to the duel. These do not: 1024×3840 at eight tokens takes the
  tile 53 to 57 % longer than the register MMA on an RTX 5090 (IQ2_S, IQ1_S, IQ1_M), and a start that holds no duel would run it. Over the
  boards and shapes at 5, 6 and 8 tokens a choice without the tile takes 16.4 % more than the better of the two, the tile everywhere 3.4, the
  same law 0.9.

- A Q8 matrix of a shape with kernels of its own (the drafters we convert) goes to the tile in the band as well. A call without a workspace, which
  the tile needs for its sums, keeps the shape's own kernel (`linear_pair`'s two).

**The IQ2 decodes.** A magnitude of the IQ2 grids is 8, 25 or 43, so a value with its sign is one of six bytes, and one byte permute makes
four of them. The tables of IQ2_XXS and IQ2_XS now hold a nibble a value, of a grid index the magnitudes and of a ksigns index the signs, and
their OR is the permute's selector. The bytes are the same. The tile's call, its activation quantized before it, two CTAs an SM, 1024×3840 to
15360×3840:

| | RTX 3090 | RTX 4070 Ti SUPER | RTX 5070 Ti |
|---|---:|---:|---:|
| IQ2_XXS, 8 columns | −4.6 to −6.4 % | −0.7 to −2.4 % | −3.2 to −8.6 % |
| 32 columns | −5.1 to −8.5 | −4.1 to −6.2 | −4.7 to −8.0 |
| IQ2_XS, 8 columns | −2.6 to −6.9 | −1.7 to −4.4 | −9.4 to −11.9 |
| 32 columns | +1.7 to −5.2 | −2.4 to −3.7 | −8.0 to −17.9 |

- The two lanes of an IQ2_XS group read the halves of one word. With a table a half they met in a bank, and the tile of eight columns took 5 to
  10 % longer than before instead.
- With no decode at all, the staged words as codes, the IQ2_XXS call (3840×15360, eight columns) takes 1 to 2 % less on the RTX 4070 Ti SUPER
  and the 5070 Ti and 14 % less on the RTX 3090. What is left there is the memory and the products.
- Tried and left: the same selectors for IQ2_S, whose signs are bits and need no table (+3 to +5 % on the RTX 3090); magnitudes beside what a
  sign flips in them, entries of eight and sixteen bytes (+12 to +36 %: a wide random load meets in more banks); one load of a chunk instead of
  four small ones in the other i-quants (−5 to +15 %).

**Measured, served.** Default starts, 20 requests of 256 tokens a stream, tokens a second, the arms in the order before, after, after, before
(the mean of the two passes):

| Board, model | 1 request | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| RTX 4090, Qwen3.8 27B UD-IQ2_XXS | 218 → 217 (−0.3 %) | 363 → 367 (+0.9 %) | 441 → 604 (+36.8 %) | 740 → 977 (+32.1 %) |
| RTX 4070 Ti SUPER, the same | 144 → 148 (+3.0 %) | 228 → 230 (+1.2 %) | 285 → 389 (+36.3 %) | 446 → 590 (+32.1 %) |
| RTX 3090, the same | 136 → 136 (+0.7 %) | 213 → 222 (+4.6 %) | 259 → 347 (+33.8 %) | 391 → 498 (+27.3 %) |
| RTX 5070 Ti, the same (before once) | 159 → 161 (+1.7 %) | 282 → 289 (+2.6 %) | 332 → 458 (+37.9 %) | 506 → 673 (+32.9 %) |
| RTX 4070 Ti, Gemma 4 12B Q4_0 | 134 → 134 (−0.6 %) | 182 → 199 (+9.7 %) | 381 → 427 (+12.0 %) | 660 → 714 (+8.1 %) |

At one and two requests a round is of four to eight tokens. There the duel of a start had mostly found the tile without the rule (two starts of
Gemma's gave 171 and 193 tokens a second at two requests).

**What it costs.** The 16-bit tiles of `--activations exact` decode the same way. A call, the new decode against the old, three matrices:

| | 12 tokens | 20 | 24 | 32 | 40 to 48 |
|---|---:|---:|---:|---:|---:|
| RTX 3090, IQ2_XXS | +1 to +1 % | +3 to +3 | +1 to +3 | | −4 to +2 |
| RTX 3090, IQ2_XS | +2 to +6 | +3 to +6 | +10 to +13 | | −5 to +2 |
| RTX 4070 Ti SUPER, IQ2_XXS | | | −5 to −4 | −5 to −2 | −1 to +4 |
| RTX 4070 Ti SUPER, IQ2_XS | | | −4 to −1 | −6 to 0 | −6 to −1 |
| RTX 5070 Ti, IQ2_XXS | | | | −4 to −1 | −11 to +1 |
| RTX 5070 Ti, IQ2_XS | | | | −2 to 0 | −20 to −2 |

Ampere's 16-bit tile of up to 48 columns is compiled for the CTAs an SM holds, 128 registers a thread. The permute's two constants and the lane's
two table addresses are four more that live through the loop, and what they push out is read back from the frame at every step
(`frame_reads/sm_86.txt`: 5 reads became 19 in IQ2_XS's tile of 48 columns). Seven forms of the decode were compiled for it: the tables' place known
at compile time, one address for both tables, two words of a chunk at a time, loads that keep their order, and their pairs. They move the count by 1
to 8 and leave the tile of 48 columns at 20 to 22. A form of the kernel that carries fewer registers through the loop has to give them back.

**What would reverse it.** A served cell that loses 1 % or more, twice, in the paired protocol, or a board whose race table puts the tile behind
another route on a matrix the law gives it by 5 % or more.

## 154. An idle conversation is worth the turns expected of it, and a request takes from the cache what is cheapest to lose (24.12, streams and random caches on the host, servers on three boards)

**Question.** Three chats begin with one system prompt and wait for their next turn. A long request needs more memory than is free. Four
conversations were thrown out for it, where moving pages to Host would have done, and the chats' next turns began after 168, 187 and 103 ms
on an RTX 4070 Ti. Does the search miss the better plan, or does the price prefer the worse one?

**Decision.** Both did, and they are mended together.

- *What a loss is worth.* An idle conversation counts by the turns expected of it among the next 32 requests, `32 / max(g, n)`: `g` is its
  usual pause and `n` its silence, both in requests (`conversation_pace.h`). `g` is the mean of its own pauses, begun with the one the
  server measures on the conversations that come back, four times that without a session key. Nothing is expected of a one-time request:
  1/65536 of a use. A session a router keeps is never late; the branch a session has left begins again.
- *What was asked for.* The last turn of a conversation is a request for the system prompt it began with, not for the conversation's own
  checkpoints: the next turn is expected of them already (`own_demand`).
- *How a plan is found.* A lost checkpoint is forecast from the nearest one its owner keeps, not from the root. A checkpoint can go beside
  pages that are on their way to Host. A target changes a page once, whoever holds it. What several owners hold comes free with the last of
  them. A target that is short of room is completed by forecasts before it is assessed, and one that cannot beat the best plan so far is not
  assessed. A search is extended a second time only where its last window found a better plan.

**Why.** The weights were 16 with a session key, 4 without, 1 for a one-time request, whatever the silence. The dearest conversations to
rebuild are the long ones, so those stayed long after they were over and a short live one went. The better the search, the more surely:
better plans at the old price computed 3, 6 and 9 % more prompt tokens in three sequences on an RTX 4090. The window of 32 is the one the
uses of a shared prefix are counted over already, so a private and a shared use weigh the same, and the only number left is where the
measured pause starts (8). A conversation counts in full until it is late: where six take turns and five fit, the one silent for longest is
the next to speak.

**Exam.** Random small caches, 1000 of each kind, the plan against the best there is by trying all of them
(`ninferno_qwen3_5_pressure_plan_test`):

| | the best plan found | over the best, mean | worst | assessed a search |
|---|---:|---:|---:|---:|
| private conversations, before / after | 81.6 / 98.7 % | 4.23 / 0.01 % | 137 / 3 % | 18.4 / 3.7 |
| with a shared system prompt | 60.7 / 84.1 % | 22.7 / 0.22 % | 2000 / 6 % | 19.9 / 5.1 |
| and one-time requests | 73.3 / 89.2 % | 8.59 / 0.09 % | 635 / 7 % | 19.4 / 5.5 |

Streams of 300 requests served with the planner, 16 of each kind, the prompt tokens computed against before:

| | the search alone | with the price | sd of a stream | the first 32 requests, 1,000 streams | the first 64 |
|---|---:|---:|---:|---:|---:|
| a mix of sessions and one-time requests | +2.3 % | -17.4 % | 2.7 | -0.01 % | -0.19 % |
| six conversations in strict turn, five fit | -0.5 % | -0.5 % | 2.4 | +0.38 ± 0.15 % | -0.18 ± 0.13 % |
| bursts of one-time requests over four conversations | -0.1 % | -22.5 % | 5.4 | -16.2 ± 0.4 % | -28.5 % |
| forty short conversations under one system prompt | -4.1 % | -20.5 % | 2.7 | 0.00 % | -0.84 % |

Servers, Qwen3.5 4B Q4_K_M, before / after. The case of the question, RTX 4070 Ti, five runs: conversations thrown out 4 / 0, the chats'
next turns 168, 187, 103 / 7, 7, 5 ms, the long request 582 / 588 ms. Eight chats that come back at random, with long one-time requests
between them, four sequences of 160 requests:

| | tokens computed | turns that found their conversation, of 432 | their first token, mean |
|---|---:|---:|---:|
| RTX 4070 Ti | 1,078,780 / 912,688 | 348 / 403 | 84 / 57 ms |
| RTX 2080 Ti | 1,023,908 / 915,836 | 372 / 401 | 219 / 165 ms |

**One conversation, one server.** Forty turns on a server of default sizes (16K context, two Device and eight Host states), with regenerated
and edited questions and a new chat among them, before / after:

| | RTX 4070 Ti, tokens computed | the first token, mean | RTX 2080 Ti | the first token |
|---|---:|---:|---:|---:|
| with a session key | 9,458 / 9,458 | 39.1 / 39.2 ms | 9,463 / 9,466 | 98.9 / 100.5 ms |
| without | 15,429 / 9,732 | 43.6 / 33.4 ms | 11,695 / 9,723 | 101.8 / 91.6 ms |

With a key all 40 answers are the same bytes in both modes, and as many owners go; which of its own older checkpoints the conversation gives
up differs in 8 and 10 of the 40 requests. In the exact mode the 40 answers without a key are the same bytes too; under `fast` a prompt that
resumes elsewhere is cut into other calls.

**Tried and left.**
- `1 / (1 + n / 16)`, a value that falls from the first request of silence on: 17 % more tokens where six take turns.
- `32 / (g + n)`: 19 and 34 % more there.
- The server's pause for all, without a conversation's own: the bursts keep 8 % of their 22.
- The pause started at 2 or 32: the four within 2 %.
- Better plans at the old price: above.
- The last turn of a conversation left out for the system prompt too: a prompt that is still asked for loses its slot to an equal newcomer.

**What it costs.** Time to plan a request on the host, RTX 4070 Ti, median / worst of 256 requests, before and after: with 64 idle
conversations and a Host tier 4.4 / 16.0 and 1.8 / 4.9 ms, without one 2.3 / 9.3 and 0.9 / 6.8; with 40 conversations 1.8 / 8.2 and 1.8 /
4.3, 1.3 / 2.9 and 0.9 / 8.0; with eight 0.60 / 1.2 and 0.81 / 1.8, 0.36 / 1.0 and 0.64 / 1.5. Without the rule for the second extension the
worst was 26 ms: 49,216 units for ten targets.

**What would reverse it.** A recorded day of a server's requests on which the class weights compute fewer prompt tokens: the streams here
are made up. Streams of other kinds go into the test's four.

## 155. A Gemma 4 prompt sums its keys in blocks of 2,048: a few tokens after a long context share the whole board and get the bytes of a long call (24.12, byte tests on five architectures, calls on six boards, a session, KL divergence on two boards)

**Question.** In the prompt kernel of DECISIONS 139 a warp takes 16 rows over all of their keys. A turn of a few tokens then has work
for a few SMs only: 17 tokens after 24K keys took 1.2 ms a full layer on an RTX 5090, as long as 128 did. Up to 16 tokens ran on the exact
profile's kernels (DECISIONS 130), with other bytes. Can a call of any width share its keys among the SMs and keep one arithmetic?

**Decision.** Yes. In a full layer a row's sums start from zero at every 2,048th key of the text, are rounded to FP16 and join in the order
of the text (`gemma4/prompt_cut.h`, `Gemma4PromptBlockSums`). Neither the places of the cuts nor the one way to join knows the call, so
the schedule is free:

- A *sweep* is a CTA over all blocks of 64 rows, which joins them as it goes. A call sweeps as many items as fill whole waves of the board.
- *Parts* are the blocks of the items left over, a CTA each, side by side; a second kernel joins them.
- Where the call has a few tokens an item is 16 rows. Half of its warps score, half fold, in a little over half the time of 64 rows.

Every call of a prompt runs on this kernel, one of a single token too. The one column of its head and the decode keep theirs. The sliding
layers see 1,024 keys and are not cut.

**The unit of the sums.** A row's sums are in units of its largest weight so far, and a larger one rescales 128 sums of every row the warp
has. After each cut that begins anew. On Ada, whose codes are in a unit of their tile's, the sums' is a multiple of 2^32 now and seldom
changes. On Blackwell the codes are in the sums' unit, and it stays the largest weight itself: whatever weighs the most is a code.

**Bytes.** `test_gemma4_kv_bindings` holds the rows of one text equal over calls of 1 to 4,096 tokens, dealt to 1, 7, 50, 1,000 CTAs and to
the board's number. In a session of the 12B on an RTX 5090, texts of 2,300 and 8,700 tokens were read whole and with a stop 1 to 1,500
tokens before the end, over FP8 and over BF16 rows. Where the linears have one arithmetic at every width, all keys, values, logits and 24
greedy tokens are the same in 40 of 40 cases.

They do not have it yet: under `fast` a GGUF weight takes the int8 ring tile up to 64 tokens and the wide tile past that (DECISIONS 135).
So 22 of 24 dialogues answered from the context cache still part from the same dialogues read whole. With the wide tile at every width none
does. The attention no longer stands in the way.

**Measured, a call.** A full layer of the 12B over FP8 rows, us. Before: the kernels of DECISIONS 130 up to 16 tokens, the kernel of DECISIONS
139 past that.

| Tokens | RTX 5090, after 8K | after 24K | RTX 4070 Ti SUPER, after 8K | after 24K |
|---:|---:|---:|---:|---:|
| 1 | 30.7 → 58.6 | 75.5 → 62.2 | 37.3 → 78.5 | 96.3 → 82.3 |
| 4 | 37.1 → 58.5 | 93.1 → 62.2 | 54.4 → 78.8 | 148 → 82.9 |
| 8 | 49.0 → 58.6 | 128 → 66.6 | 96.0 → 79.5 | 283 → 130 |
| 16 | 82.1 → 60.8 | 233 → 110 | 184 → 127 | 551 → 132 |
| 17 | 402 → 59.6 | 1196 → 109 | 500 → 127 | 1488 → 135 |
| 32 | 402 → 62.4 | 1184 → 112 | 498 → 128 | 1475 → 258 |
| 64 | 403 → 107 | 1186 → 234 | 501 → 134 | 1482 → 423 |
| 128 | 411 → 113 | 1201 → 360 | 509 → 277 | 1496 → 836 |
| 256 | 419 → 237 | 1214 → 637 | 551 → 550 | 1613 → 1609 |
| 1,024 | 942 → 917 | 2708 → 2554 | 2294 → 2296 | 6575 → 6565 |
| 4,096 | 4054 → 4122 | | 10812 → 10633 | |

A sliding layer's call of 1 to 16 tokens is slower: 12.7 to 16.4 us became 39 to 40 on the RTX 5090, 18 to 23 became 53 to 54 on the RTX
4070 Ti SUPER. It is one CTA of 64 rows a KV head, alone on its SM. Over the 48 layers of the 12B a request whose last call is that short
pays 0.8 to 1.3 ms on the RTX 5090 after 8K tokens and 0.8 to 1.8 ms on the RTX 4070 Ti SUPER. After 24K the full layers give some of it
back: a single token pays 1.0 and 1.3 ms, 16 tokens gain.

A sliding layer's 1,024 tokens take 62.1 us for 62.0 and 149 for 157. On an RTX 5070 Ti 1,024 tokens after 1K to 24K take 2 % less to 0.6 %
more, 4,096 tokens 2 % more. On an RTX 4090 calls of 512 to 4,096 tokens after 7K and 24K are within 0.4 % of the kernel before, on an RTX
4060 Ti 1,024 after 7K take 4 % less. The kernels of RTX 30 are untouched.

**Measured, a request.** Gemma 4 12B Q4_K_M, a turn of a few tokens after a text that is in the context cache, ms from the request to its
first token, means of two (RTX 4070 Ti SUPER) or four servers' medians in turns:

| Tokens of the turn | RTX 5090, after 7,000 | after 21,000 | RTX 4070 Ti SUPER, after 7,000 | after 21,000 |
|---:|---:|---:|---:|---:|
| 24 | 45.4 → 43.1 | 64.9 → 60.6 | 64.8 → 62.2 | 96.0 → 86.4 |
| 47 | 45.3 → 44.5 | 66.9 → 60.4 | 69.1 → 65.5 | 98.6 → 90.2 |
| 123 | 47.9 → 45.3 | 75.4 → 69.6 | 79.3 → 77.7 | 112 → 106 |
| 423 | 73.6 → 72.4 | 96.4 → 94.1 | 139 → 138 | 180 → 177 |

A prompt of 1,324 to 22,024 tokens read whole takes no longer than it did on either board. (The RTX 5090's rows are of the kernel with a
unit to spare, see below. Its calls differ from the final one's by 1 %.)

**Measured, quality.** KL divergence from the exact profile, Gemma 4 12B Q4_K_M, mean / median of all positions. A single mean scatters by
20 %:

| Text, positions, window | Board | Before | After |
|---|---|---:|---:|
| the model's own dialogues, 84 K, 4,096 | RTX 5090 | 0.00343 / 0.000040 | 0.00385 / 0.000043 |
|  | RTX 4070 Ti SUPER | 0.00464 / 0.000054 | 0.00415 / 0.000049 |
| the same, 32,768 | RTX 5090 | 0.00386 / 0.000046 | 0.00307 / 0.000039 |
|  | RTX 4070 Ti SUPER | 0.00312 / 0.000039 | 0.00322 / 0.000044 |
| another model's dialogues, 88 K, 4,096 | RTX 5090 | 0.0373 / 0.000492 | 0.0362 / 0.000434 |
|  | RTX 4070 Ti SUPER | 0.0399 / 0.000473 | 0.0360 / 0.000455 |
| technical English, 267 K, 32,768 | RTX 5090 | 0.264 / 0.000780 | 0.266 / 0.000800 |
| source code, 141 K, 32,768 | RTX 5090 | 0.367 / 0.0220 | 0.369 / 0.0227 |

**Tried and dropped.**

- Blocks of 4,096 keys: half as many joins, and twice the time of a call of a few tokens.
- On Blackwell a unit with a factor of four to spare, so that it seldom changes: 1 to 1.5 % less for a long call, 2 to 3 % for a sliding
  layer's. But the heaviest weight of a row was no code any more: the root mean square error of the weights of 300 tokens after 1,100 rose
  from 0.0169 to 0.0214 in a sliding layer, from 0.0219 to 0.0254 in a full one.
- Cuts four or eight tiles apart for neighbouring CTAs, so that not all SMs move their sums at once: 1 to 2 % slower on an RTX 5090, for
  its SMs then read the keys at different times. On an RTX 4070 Ti SUPER it is no change.
- CTAs that draw their item from a counter in memory: the grid's own order is as good.
- The sums of the blocks before in shared memory: a CTA has 18 KB left of the 70 they take.

**The estimate.** `--plan` prices a call by the CTAs the launch deals (`kGemmaPromptCost`): 160 calls of five boards, 4.5 % in the root mean
square and none off by 15 %; each board by the fit of its generation's others 6.3 %. An SM runs a CTA of 64 rows in 21,660 clocks and 152.1 a
key on Ada, 16,030 and 120.3 on Blackwell, one of 16 rows in 0.56 and 0.50 of that.

**What it costs.** Scratch for the sums of a call's items and of three waves of parts. A plan's first rung grows by 5 MB for the 12B,
15 MB for the 26B at 4,096 tokens a chunk and 30 MB for the 31B on an RTX 5090. A call that is exactly one wave of a large board, 680
tokens on an RTX 5090, takes 4 % longer than uncut.

**Not done.** RTX 20 and 30 have no FP8 products and keep their kernels. Blocks in the exact profile: it has kernels of its own for a few
tokens (DECISIONS 130).

**What would reverse it.** A long prompt 2 % slower than without the cuts, twice, on two boards.

## 156. A round's verify columns go to the likeliest places of its draft tree, and a DFlash2 round chooses them itself (24.12, 92,000 rounds recorded on five models, servers on five boards)

**Question.** A round behind an MTP drafter verifies its whole chain and, in the columns left, the drafter's next choices
([127](#127-side-drafts-a-rounds-free-columns-hold-the-drafters-next-choices-2312-rounds-recorded-on-three-models-servers-on-six-boards),
[151](#151-the-rounds-of-the-qwen-family-verify-side-drafts-too-2412-two-models-servers-on-three-boards)). Behind DFlash2 it verifies its
seven drafts and nothing else, though the round reaches the seventh in one case of twelve. Which places of the tree of drafts are worth a
column, and who can choose them when the drafter and the target run in one graph?

**Measured first.** Rounds of 200 greedy chats a model, with the drafter's eight likeliest choices for every place and their probabilities `p`,
and the text that came of them. How often a choice holds at a place the round reaches:

    chance(c) = 0.93 p_c^0.7 / sum over j of p_j^0.7

A drafter is surer than it is right, and all of them by nearly the same law. Fitted alone, exponent and cover: Qwen3.5 9B MTP 1.00 and 0.89,
Qwen3.8 27B MTP 0.65 and 0.90 to 0.91 (two quantizations), its DFlash2 0.75 and 0.94, Gemma 4 12B 0.50 and 0.92, 26B-A4B 0.50 and 0.93. The one
law loses 0.8 % of the tokens a round at most against a model's own.

A round reaches a place with the product of the chances before it. The columns with the largest products, a draft of the chain and a choice
beside it alike, bring these tokens a round:

| Model, drafter and drafts | rounds | the whole chain | as many columns, chosen | 2 more | 4 more | 8 more, to 15 | 15 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5 9B Q4_K_M, MTP, 4 | 13,790 | 2.523 | 2.639 (+4.6 %) | 2.821 | 2.912 | 3.008 | 3.051 |
| Qwen3.8 27B UD-Q4_K_S, MTP, 5 | 12,105 | 2.878 | 3.044 (+5.8 %) | 3.199 | 3.278 | 3.377 | 3.406 |
| the same UD-IQ3_XXS, DFlash2, 7 | 12,205 | 3.061 | 3.333 (+8.9 %) | 3.459 | 3.533 | 3.626 | 3.626 |
| Gemma 4 12B Q4_K_M, assistant, 5 | 11,954 | 2.932 | 3.057 (+4.3 %) | 3.228 | 3.319 | 3.420 | 3.451 |
| Gemma 4 26B-A4B, assistant, 3 | 13,449 | 2.621 | 2.659 (+1.4 %) | 2.877 | 2.960 | 3.039 | 3.075 |

The second of these columns costs the target nothing: the verify is as wide as before. 127 kept the whole chain and put the choices beside it.
Against that rule the same columns bring, with two and with four more: Qwen3.8 27B with DFlash2 3.6 and 2.3 % more tokens, with MTP 1.6 and
1.0, Qwen3.5 9B 1.9 and 2.0, Gemma 4 12B 0.6 and none.

**Decision.**

- *Every round behind MTP or DFlash2* in Qwen 3.5, 3.6 and 3.8 and Gemma 4 gives each row its columns so (`choose_draft_columns`), also where no
  column more than the chain's length pays, and also in a mixture of experts. A row under a token mask or at a depth its request names, and
  every row under `--activations exact` and `--side-drafts off`, verifies its chain.
- *A DFlash2 round chooses on the device.* Its drafter's pass and the target's are one graph, so the host sees the drafts after both. One launch
  between them ranks a row's places in one warp and writes the columns, their places in the text and their parents
  (`ops::speculative_prepare_draft_columns`, 8.5 us of a round of 22 ms on an RTX 5070 Ti). The accepted side draft's features take its place
  for the drafter's next pass.
- *Such a round drafts its likeliest tokens at every temperature*, and the answer is corrected for a draft that is no draw: accepted with its own
  probability under the target. At temperature 0.7 seven drawn drafts bring 3.019 tokens a round and the seven likeliest 3.004, but chosen
  among the likeliest seven columns bring 3.229 and fifteen 3.52. Columns chosen among drawn drafts by their chance would bias the answer.
- *What `m` more columns bring* is one law of the depth `k` for every drafter (`spec::mended_share`), as a share of the chain's breaks:

      1 - (1 + 0.047 (k - 1)^1.5 + (0.11 + 0.89 / k) m)^-0.69

  It gives the tokens of a round within 0.7 % (rms) over all the records, depths to ten and columns to fifteen, where one drafter differs from
  the mean of the others by 0.8.
- *The load table stays the whole chain's* (`spec::facts_load`), and the columns are counted after it. See below.
- *A published profile's choices are enough.* The count needed the pair's sections, and a profile of the registry keeps a choice's tokens a round
  alone, so those models had no side drafts at all (Qwen3.8 27B on an RTX 5070 Ti among them). The choice's own number serves now.

**Measured, served.** A server for four requests with the drafter named in the row, 20 greedy chats of 256 tokens a request at once, tokens a second:
`--side-drafts off` → now.

| Board, model, drafter | 1 request | 2 | 4 |
|---|---:|---:|---:|
| RTX 3090, Qwen3.5 9B Q4_K_M (the MTP GGUF), MTP | 265 → 292 (+9.9 %) | 445 → 486 (+9.4 %) | 793 → 810 (+2.0 %) |
| RTX 4070 Ti SUPER, the same | 221 → 256 (+16.0 %) | 387 → 436 (+12.7 %) | 696 → 742 (+6.5 %) |
| RTX 4070 Ti, Gemma 4 12B Q4_K_M, assistant | 161 → 181 (+12.3 %) | 270 → 298 (+10.6 %) | 486 → 525 (+8.1 %) |
| RTX 4090, Qwen3.8 27B UD-Q4_K_S, DFlash2, seven drafts | 163 → 180 (+10.8 %) | 261 → 290 (+10.9 %) | 423 → 461 (+9.1 %) |
| RTX 5070 Ti, Qwen3.8 27B UD-IQ3_XXS, MTP | 138 → 148 (+6.8 %) | 235 → 241 (+2.5 %) | 370 → 376 (+1.7 %) |
| the same, DFlash2, seven drafts | 158 → 169 (+7.2 %) | 226 → 250 (+10.4 %) | 331 → 361 (+9.1 %) |

The rows with DFlash2 verified no side draft before this change, nor did the RTX 5070 Ti's with MTP, for its published profile. Against the rule of 127 and 151,
by request: the RTX 3090's row +2.2, +1.1 and +1.6 %, the RTX 4070 Ti SUPER's +1.5, +0.4 and +1.0, Gemma 4 12B on that board +0.8, +0.1 and +1.0.

One column more than the chain and its price takes: on the RTX 5070 Ti a verify of five tokens moves to the ring tile, which the i-quants make
heavy, and the round goes from 18.96 to 19.96 ms where the price says 0.5 %. The count that pays there, four, is still the best of 0 to 12
(138.5, 141.4, 143.9, 146.8 tokens a second at 0, 1, 2 and 4; 128.5 at 5, where the verify is wider than eight tokens).

**Tried and left out.**

- *Depth and columns priced together.* By the law, a deeper chain has more places worth a column, so a table weighed by the chosen columns asked
  for deeper chains at several requests. The boards say no, on two models: Qwen3.5 9B Q4_K_M on an RTX 4070 Ti SUPER at eight requests 1,258
  tokens a second at depth 3 and 1,195 at the depth 5 it asked for, at seven 1,103 and 1,061; Qwen3.8 27B UD-Q4_K_S on an RTX 3090 at five
  367.7 at depth 3 and 353.0 at the depth 5 it asked for (one run each). Choosing the columns brought the same 4 % at either depth of the
  first. The rounds the profiles hold are half reasoning about mathematics, whose drafts hold more often than a chat's (0.66 against 0.58 at
  depth 5), and that error grows with depth.
- *A deeper DFlash2 block, verified in part.* With fifteen drafts and seven columns 3.25 tokens a round, with seven drafts 3.33: a longer block
  makes the first drafts worse, and a round of `c` columns cannot use a place deeper than `c`.
- *An exponent for every drafter.* 0.8 % at most, and a number to fit for each new one.
- *The probabilities as the drafter gives them*, without the law: 0.5 % more tokens for Qwen3.5 9B, 0.4 to 1.5 % fewer for the others and
  1.3 to 1.8 fewer behind DFlash2.

**What would reverse it.** A served cell that loses 1 % or more against `--side-drafts off`, twice, in the paired protocol, or a drafter whose own
law gains 2 % over the one here.

## 158. The drafters' head is NInferno's own Q4 of its ranked rows, for DFlash2 too, and the Qwen companions are stored in Q4 (24.12, five models, servers on five boards)

**Question.** Of a round of one request the output head took 9.5 to 11.6 % (Qwen3.8 27B UD-Q4_K_S with its DFlash2 drafter, nsys on an RTX 5090
and a 4090): the target reads it once, the drafter once more. An MTP drafter reads it once a draft. MTP and DFlash read a restricted head, the
rows of the token ids a ranking puts first (`spec/draft_head.h`). Those rows kept the blocks of the file, Q6_K in most GGUFs, and DFlash2 read
the whole head. A DFlash or DFlash2 companion was another 8 to 10 %, in Q8. None of it changes an answer: a drafter proposes, the target
decides.

**Decision.**

- *The rows are stored in Q4* (`Q4_G64_FP16`, 4.25 bits a value) where that saves a fifth of the file's bytes: Q5_K, Q6_K, Q8_0 and wider
  (`proposal_requantized`). A checkpoint's rows were Q4 from the first. Q4_K's blocks stay, at 4.5 bits a second rounding buys nothing.
- *The law counts a kept row at what it costs.* A round saves (1 − q N/V) of the full head's share of its bytes, q a kept row's bytes over a
  full one's. A cheaper row lets more of them pay: Qwen3.5 9B Q4_K_M keeps 73,728 for MTP (57,344 before) and 155,648 for DFlash (147,456).
- *DFlash2 asks its rows too*, 180,224 of 248,320 for Qwen3.8 27B UD-Q4_K_S. It reads all rows of the head, whichever drafter asked for the
  most, since its selector takes 16 candidates of the whole of it.
- *The Qwen companions are converted to Q4* (the registry's `quant`): the DFlash2 of Qwen3.8 27B and the DFlash of
  Qwen3.5 4B and 9B and Qwen3.6 27B and 35B-A3B. Qwen4 35B-A3B's DFlash2 stays in Q8: in Q4 its drafts are
  accepted 8 % less often (0.170 → 0.157) and an RTX 4070 Ti SUPER loses 0.9, 2.5 and 2.6 % at 1, 4 and 8 requests. A companion the registry does not name takes the Q8 of every recipe.
- A cached conversion whose head or companion is wider than that, or whose head does not serve its DFlash2 companion, is made again once, at
  the first start (cache revision 11): 15 s for Qwen3.5 9B, 80 s for Qwen4 35B-A3B in UD-IQ3_XXS. Without the download it serves as it is.

**Measured, the head.** MTP at three drafts, 20 greedy chats of 256 tokens a stream, the arms in the order before, after, after, before:

| Board, model | 1 request | 4 requests | drafts accepted |
|---|---:|---:|---|
| RTX 4070 Ti SUPER, Qwen3.5 9B Q4_K_M, the same 57,344 rows | 253.7 → 261.0 (+2.9 %) | 764 → 777 (+1.6 %) | 0.668 → 0.678, 0.650 → 0.647 |

**Measured, the DFlash2 drafter.** Qwen3.8 27B, seven drafts, the head's rows still in the file's blocks:

| | RTX 5090, UD-Q4_K_S, 1 / 4 requests | RTX 5070 Ti, UD-IQ3_XXS |
|---|---:|---:|
| Q8, the whole head | 283.0 / 681.4 | 174.4 / 360.7 |
| Q8, 131,072 rows | 293.1 / 700.1 | 176.6 / 365.1 |
| Q4, the whole head | 284.5 / 712.4 | 178.9 / 371.0 |
| Q4, 131,072 rows | 297.9 / 722.0 | 180.6 / 376.9 |

The share of drafts accepted falls by 0.015 with Q4 (0.598 to 0.583 on the RTX 5090) and the round is 0.3 to 1 ms shorter. (One pass for the
rows with Q4, two for those with Q8.)

**Measured, both together**, the file a cache held against the one converted now, a server for eight requests or fewer, 20 greedy chats of 256
tokens a request at once, the arms in the order before, after, after, before, tokens a second:

| Board, model, drafter | 1 request | 4 requests | 8 | GPU memory, MiB |
|---|---:|---:|---:|---:|
| RTX 4090, Qwen3.8 27B UD-Q4_K_S, DFlash2, seven drafts | 177.6 → 188.0 (+5.9 %) | 460 → 485 (+5.4 %) | | 19,808 → 19,368 |
| RTX 3090, the same | 138.1 → 141.6 (+2.5 %) | 312 → 317 (+1.6 %) | | 19,714 → 19,272 |
| RTX 5070 Ti, Qwen3.8 27B UD-IQ3_XXS, DFlash2, seven | 175.4 → 182.8 (+4.2 %) | 407 → 420 (+3.3 %) | | 15,378 → 14,940 |
| RTX 4070 Ti SUPER, Qwen3.5 9B Q4_K_M, DFlash, seven | 240.0 → 260.1 (+8.4 %) | 638.5 → 660.7 (+3.5 %) | | 9,016 → 8,334 |
| the same, MTP, three | 246.6 → 251.5 (+2.0 %) | 776 → 776 | 1,272 → 1,284 (+0.9 %) | |
| the same board, Qwen3.6 35B-A3B UD-IQ2_XXS, DFlash, five, the head in Q4 in both | 378.4 → 389.5 (+2.9 %) | 683 → 678 (−0.7 %) | | 12,844 → 12,651 |
| RTX 3090, Qwen4 35B-A3B UD-IQ3_XXS, MTP, two; the old file has no rows, its drafter read the whole head | 252.2 → 269.5 (+6.9 %) | 532 → 546 (+2.7 %) | | 18,035 → 18,272 |

On the RTX 4090 the round takes 19.56 ms where it took 20.97, at four requests 26.35 where 27.6. The mixture of experts gains least: at four
requests its round is 1.6 % shorter and its drafts are accepted 3.3 % less often (0.320 → 0.309), which is even, the two runs in Q8 being
0.7 % apart themselves. Twenty greedy answers of 128 tokens behind
DFlash are the same from the old file, the new one and the build before.

**Tried and left out.**

- *The drafter in NVFP4.* Its context keys are read beside its queries and values as one packed matrix, and an NVFP4 matrix has no part to read:
  the server refuses the file.
- *Rows by a cheaper test than the ranking.* 26,000 draft steps of Gemma 4 12B's assistant: clusters of rows hold the best token in 83 to 89 % of
  steps, a coarse pass of 256 dimensions and an exact one of 256 rows in 98 to 99 %, for 1.5 % of a round. Not worth a kernel.

**What would reverse it.** A model whose drafts are accepted less often with the head in Q4 by enough to lose tokens a second, twice, in the
paired protocol.

## 160. A verify's Gated DeltaNet layer past its projection is one launch (24.12, byte tests on five architectures, the call's time on four boards, servers of two models on seven)

**Question.** A round's Gated DeltaNet layer was four launches: the projection, the causal convolution of its rows, the recurrence, and
the gated norm. The middle two and the last hold 3 % of the layer's arithmetic, and 17.5 us of its 45 on an RTX 4090. Three formats had a
projection of their own that did the convolution too (NVFP4, FP8 and Q8_0), one for each width. What do the three need?

**Found.** The recurrence reads its state: 3.1 MB a request in FP32, 1.8 us of an RTX 5090's memory. That read is the call's
floor, and it needs nothing of this round. The convolution needs only the projection's rows and is done within the time of the read. The
norm needs the recurrence's output, 128 values a head, which one CTA of the recurrence has whole in its hands when the head is done.

**Decision.** `gated_delta_net_mix_record`: one kernel for every format, behind the plain projection.

- *The grid's first CTAs* convolve queries and keys and count themselves in a ticket. *The others* hold some rows of a value head's state
  each. They load them first, convolve their own value rows meanwhile, wait for the ticket, run the tokens, and the last of a head's
  norms its output. Nothing is launched between the parts, so nothing waits for the slowest CTA of the part before.
- *On RTX 50* it starts beside the projection, as its programmatic dependent, and loads the state before the wait. The loads that stand
  before it are in `tools/pdl_prewait_loads.txt`, and the wait inside is in `tools/cta_waits.txt`: both audits read the machine code.
- *The bytes* are those of the three launches: a column's output, its state and what the round's fold reads. Side drafts' columns
  (151) take their parent's state in the same registers.
- *The projection is the plain one* for all formats, with the routes the analyzer picks for a round. The kernels with a convolution
  inside are gone (three formats, 2 to 16 tokens), and so are the two launches of the replay and the fold's separate pass for
  side columns: 1,468 lines for 3,092.
- *One row may be 64 columns wide*, for a round that checks a long copied passage alone, with side columns or without; 16 before.

**Measured, the call.** Microseconds of what follows the projection, one request, four side columns beside a chain of four, state and
code cold; and the same in a round of Qwen3.8 27B, from its trace:

| Board | alone, three launches / one | in a round |
|---|---:|---:|
| RTX 4090 | 14.7 / 12.8 | 17.5 / 14.7 |
| RTX 5090 | 15.7 / 11.1 | 17.7 / 14.8 |

- *Why a layer takes 14.7 us in a round and 12.8 alone.* The companion of 139 reads the next layer's weights beside it. With
  `--weight-walk off` it takes 12.7 us on the RTX 4090. It gets the 2 us back in the next tile, 21.9 us without it and 18.2 with
  it, and the round 18.7 ms without it and 17.5 with it.

**Measured, served.** Milliseconds a round, before / after, servers in turns (before, after, after, before), 8 to 20 greedy chats a
request slot:

| Card | Model | 1 request | 2 | 4 | 8 |
|---|---|---:|---:|---:|---:|
| RTX 5090 | Qwen3.8 27B UD-Q4_K_S | 13.67 / 13.65 | 15.58 / 15.48 | 17.13 / 17.03 | 19.18 / 19.10 |
| RTX 4090 | Qwen3.8 27B UD-Q4_K_S | 23.05 / 22.96 | 25.17 / 24.90 | 28.37 / 28.08 | 34.27 / 33.87 |
| RTX 4090 | Qwen3.8 27B NVFP4 | 25.52 / 25.31 | 30.18 / 29.97 | 41.03 / 40.65 | |
| RTX 4090 | Qwen3.5 9B Q4_K_M | 8.51 / 8.47 | 9.50 / 9.47 | 10.55 / 10.52 | |
| RTX 3090 | Qwen3.8 27B UD-Q4_K_S | | | | 41.24 / 40.64 |
| RTX 5070 Ti | Qwen3.8 27B UD-IQ3_XXS | 19.62 / 19.39 | 20.30 / 20.25 | 24.10 / 23.95 | |
| RTX 5070 Ti | Qwen3.5 9B Q4_K_M | 9.17 / 9.14 | 10.15 / 10.09 | 10.88 / 10.81 | |
| RTX 3060 | Qwen3.8 27B UD-IQ2_XXS | 51.44 / 50.81 | 53.51 / 52.88 | | |
| RTX 3060 | Qwen3.5 9B Q8_0 | 36.17 / 35.92 | 43.07 / 42.64 | 41.71 / 41.34 | |
| RTX 3060 | Qwen3.5 9B Q4_K_M | 22.86 / 22.60 | 25.46 / 25.01 | 28.64 / 28.07 | |
| RTX 2080 Ti | Qwen3.5 9B Q4_K_M | 15.52 / 15.36 | 16.11 / 16.03 | 23.72 / 23.66 | |
| Quadro GV100, held at 1,102 MHz | Qwen3.5 9B Q4_K_M | 24.03 / 23.65 | 14.26 / 14.27 | 15.52 / 15.50 | |

- *The answers* are the same, byte for byte, in every pair whose servers chose the same tiles. In two pairs (RTX 5070 Ti with the 9B,
  RTX 3090) the duel at the start timed some calls differently; with one file of choices for both servers they are the same there too.
- *The GV100* is held at 1,102 MHz. Left free it warmed to 80 C and its clock fell from 1,267 to 1,162 MHz between the arms: the same pair
  then read +0.5, +2.9 and +0.5 %. Its rounds at two and four requests check no drafts, so nothing of them changed.
- *The start.* The program grows by 0.4 MB of 1,243 on RTX 50 and shrinks by 0.45 of 392 on RTX 40. The first answer after an update comes
  as soon as before (RTX 5090 24.5 s and 24.5, RTX 4090 41.2 and 41.2, RTX 3060 133 and 119).

**Measured, more requests and wider rows.** Microseconds of the call, 48 value heads. First eight requests with a 16-bit state, three
launches / one, then one row with an FP32 state, one launch:

| Board | 8 x 4 | 8 x 5 | 8 x 6 | 8 x 8 | 1 x 16 | 1 x 32 | 1 x 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 5090 | 20.5 / 17.6 | 24.4 / 19.4 | 28.2 / 20.8 | 36.3 / 24.2 | 10.8 | 17.0 | 40.4 |
| RTX 4090 | 27.1 / 21.4 | 32.2 / 23.4 | 37.0 / 25.2 | 46.8 / 29.0 | 11.7 | 22.4 | 44.5 |
| RTX 3090 | 54.8 / 42.1 | 67.3 / 47.3 | 78.7 / 51.7 | 101.8 / 60.7 | 17.1 | 29.6 | 81.6 |
| RTX 3060 | 141.4 / 120.3 | 173.1 / 136.1 | 205.0 / 144.5 | 272.2 / 166.4 | 40.3 | 70.6 | 194.0 |

- *The floor* is the state's read: 12.6 MB for eight requests, 7 us on the RTX 5090, 14 on the 4090 and the 3090, 39 on the 3060. The rest
  is the tokens, one after another.
- *Tried: a stage of 32 tokens in shared memory at a time*, so that 64 columns need one wave of CTAs, not two. The RTX 3090 gains
  (81.6 to 62.9 us), but the loop around the recurrence costs rounds of 8 to 16 columns 3 to 14 % on three boards. Left out.
- *Tried: 32 rows of the state in a CTA, not 16*, for fewer instructions a value. Eight requests gain 11 % on the RTX 5090 and 5 to 8 % on
  the 3060, and lose up to 6 % on the 4090; one request loses 1 to 6 % on both large boards. Left out.

**Measured, a layer whole.** Microseconds of a verify's layer with its projection, before / after, on the review's cards. NVFP4, FP8 and
Q8_0 lost the projection with the convolution inside it (NVFP4 and Q8_0 one a width of 2 to 16, FP8 one each for 2 and 3):

| Board | Format | 1 request x 2 columns | x 4 | x 6 | x 16 | 4 requests x 2 | x 4 | x 8 | x 16 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 5070 Ti | Q8_0 | 39.6 / 39.1 | 41.5 / 40.1 | 43.2 / 41.4 | 54.3 / 46.8 | 46.1 / 48.3 | 52.4 / 50.1 | 65.5 / 55.7 | 92.2 / 66.6 |
| RTX 5070 Ti | FP8 | 109 / 111 | 113 / 112 | 120 / 118 | 135 / 124 | 123 / 128 | 131 / 131 | 148 / 136 | 184 / 150 |
| RTX 5070 Ti | NVFP4 | 68.0 / 73.2 | 81.3 / 74.2 | 85.3 / 75.6 | 99.2 / 80.5 | 80.0 / 85.5 | 88.2 / 87.0 | 106 / 94 | 159 / 124 |
| RTX 4060 Ti | Q8_0 | 108 / 110 | 112 / 110 | 113 / 114 | 137 / 120 | 123 / 128 | 133 / 133 | 161 / 145 | 220 / 171 |
| RTX 4060 Ti | FP8 | 329 / 326 | 332 / 329 | 339 / 332 | 372 / 347 | 349 / 355 | 369 / 369 | 410 / 382 | 500 / 421 |

- *Two columns, a round of one draft, cost up to 7 us more* (at most 8 %): the recurrence waits for the first groups of its own launch,
  and NVFP4 at one request projects two and three columns in W4A4 now, as every wider call, where the fused kernel took BF16 (5 us a layer
  on the RTX 5070 Ti). The engine's choice for these models is three to five drafts. From four columns on no layer is more than 1.3 %
  longer, from eight all are shorter.

**Tried and left out: other ways to start early on RTX 50.** The kernel hides its state's read behind the projection. Does the same
help elsewhere in a round? Milliseconds a round at one, two and four requests, four servers in turns:

| Board, model | as it is | no early start | the signal at the producer's end | the board filled evenly |
|---|---:|---:|---:|---:|
| RTX 5090, Qwen3.8 27B | 13.50, 14.83, 16.76 | 13.53, 15.10, 17.37 | 13.58, 15.09, 17.40 | 14.65, 16.32, 20.02 |
| RTX 5090, Gemma 4 12B | 6.47, 7.20, 7.26 | 6.58, 7.26, 7.36 | 6.61, 7.29, 7.37 | 6.58, 7.65, 8.09 |
| RTX 5070 Ti, Qwen3.8 27B | 18.65, 20.13, 26.16 | 18.51, 20.32, 26.12 | 18.52, 20.35, 26.03 | |
| RTX 5070 Ti, Gemma 4 12B | 12.12, 12.70, 14.50 | 12.30, 12.78, 14.77 | 12.43, 12.94, 14.87 | 13.28, 13.80, 17.19 |

- A producer that keeps CTAs back so that its dependent finds room on every SM costs 2 to 19 %.
- A signal at the end of the producer wins nowhere.
- One pair lost more than 1 % of a round to its early start: the state's record behind the convolution on the RTX 5090, 120 us. It is
  gone with this kernel. So there is no rule for early starts, and no code.

**Follows.** The widths 2 to 16 of `gdn_input_proj_conv_snapshot`, which nothing in the engine calls any more, go in a change of their own.

**What would reverse it.** A round of one of the three models that is 0.5 % slower with it, twice, on a board of the table; or a format whose
plain projection costs more than its old kernel with the convolution did.

## 162. A Qwen4 prompt's hyper-connection mix runs on int8 tiles in two passes, one arithmetic at every width (24.12, a mix's time on nine boards, whole prompts of a real Qwen4 on four)

**Question.** A chunk of 4096 tokens takes an RTX 4090 293 ms, and its mixes are 90 of them: two a layer and the head's,
81, and two more in the MTP block where the model has one. The mix was a chain of five kernels at those
widths: the norm, `linear()` for the down projection, SiLU, `linear()` for the up projection, the gate. The residual of the chunk is 134 MB
and lies outside every L2, so the board reads it for the norm, writes the normalized copy, reads that for the projection, writes the gate,
reads the gate and the residual again: 790 MB a mix. And a call of a few tokens ran the FP32 kernels of decode, so that a token's bytes
followed the call that carried it: an answer from the context cache could differ from one computed anew.

**Decision.** A prompt's mix (`ScopedPrefillRoutes`, a policy that admits int8 activations) is two tiles and a small kernel between them, at
every width from 1 token to 4096 (`src/ops/qwen4_hc/int8_mix.cu`). A down CTA takes the 260 rows by up to 32 tokens by 512 channels: it
combines the residual, squares it for the norm, multiplies it by gamma, rounds it to int8 with a scale a group of 32 values and multiplies.
The reduce kernel adds the slices up, takes SiLU and rounds to 16 bits, two int8 operands. An up CTA takes 64 channels of each stream: the
gate, the new residual, the mean. Neither the normalized residual nor the gate leaves the chip: 490 MB a mix. Down is Q8_0 in every
published quantization but BF16; up is Q8_0, Q4_K, Q5_K or Q6_K, each with its own reader and the same sums. BF16 weights go to the FP32
kernels of [decision 142](#142-qwen4-in-the-exact-mode-every-row-of-the-sparse-attention-reads-its-own-blocks-and-the-hyper-connections-have-one-arithmetic-at-every-width-2412-eight-boards-a-real-qwen4-on-four)
at every width, where the tensor cores take BF16: an RTX 20 with those weights keeps the choice by width, and a Quadro GV100 with any, so
there a token's bytes still follow the call. Decode, verification and the MTP block's mixes keep their forms.

**Bytes.** The order of a sum is fixed by the token alone: slices of 512 channels each by itself, then the slices in order, whatever a CTA
takes in turn and however many tokens stand beside. `ninferno_qwen4_hc_test` holds one call of 150 and of 1100 tokens against calls of 1, 6,
16, 17, 40 and the rest, for each format of up and at twice the model's hidden size, and the values against an oracle that rounds as the
tiles do. In a real prompt of 8192
tokens cut at random places (UD-IQ2_XXS, RTX 4060 Ti) every row of the 81 mixes is the same bytes in calls of 1 token to 4096. Before, every
row of a call of up to 16 tokens was another.

**Exam.** A mix, us, before -> now (`ninferno_qwen4_hc_bench --prefill`, 83 mixes in a graph, the residual outside the L2):

| Tokens | 1 | 8 | 17 | 64 | 150 | 1024 | 4096 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 5090 | 6.8 -> 7.3 | 11.2 -> 7.9 | 18.7 -> 11.9 | 22.9 -> 14.9 | 37.9 -> 19.7 | 158 -> 98 | 698 -> 389 |
| RTX 5070 Ti | 11.4 -> 8.7 | 16.7 -> 9.5 | 20.7 -> 15.0 | 26.8 -> 18.7 | 63.2 -> 45.0 | 316 -> 198 | 1377 -> 770 |
| RTX 4090 | 11.4 -> 11.7 | 15.2 -> 12.3 | 22.9 -> 17.2 | 29.3 -> 20.6 | 49.2 -> 35.1 | 241 -> 142 | 1092 -> 580 |
| RTX 4070 Ti SUPER | 13.9 -> 13.4 | 18.1 -> 14.4 | 26.6 -> 19.1 | 36.8 -> 25.4 | 74.6 -> 56.3 | 396 -> 233 | 1715 -> 896 |
| RTX 4060 Ti | 22.8 -> 22.6 | 30.3 -> 24.3 | 36.2 -> 29.7 | 53.9 -> 48.7 | 127 -> 89 | 841 -> 508 | 3516 -> 1946 |
| RTX 3090 | 13.2 -> 13.4 | 20.7 -> 14.2 | 30.0 -> 20.5 | 43.7 -> 26.3 | 77.7 -> 49.2 | 393 -> 256 | 1550 -> 909 |
| RTX 3060 | 23.7 -> 24.5 | 36.2 -> 27.1 | 46.9 -> 40.4 | 80.9 -> 77.0 | 194 -> 126 | 979 -> 649 | 3919 -> 2471 |
| RTX 2080 Ti | 23.4 -> 21.2 | 137 -> 22.9 | 141 -> 33.3 | 163 -> 41.0 | 207 -> 94 | 795 -> 435 | 2850 -> 1706 |

One token alone is slower on four boards: 7 % on the RTX 5090, 3 on the RTX 4090 and the RTX 3060, 2 on the RTX 3090. A prompt's call is
that narrow only as the last piece of a cut one. From 8 tokens on every board gains.

The forecast by bytes over the measured read rate was 304, 609, 524, 761 and 1824 us at 4096 tokens on the first five.

A Quadro GV100 has no tensor cores: there the tiles take twice the chain's time from 1024 tokens on, and any one form would cost its narrow
calls or its wide ones two to fifteen times the other's time. It keeps the choice by width, and with it a prompt's bytes that follow the
call; the FP32 kernels now stand to 32 tokens there, not 8 (16 tokens 286 -> 129 us), since `linear()` plans a prompt's narrow call as a wide
one.

**Prompts.** Tokens a second, before -> now, chunks of 4096, INT8 keys:

| Prompt | 17 | 64 | 150 | 1024 | 4096 | 24 576 |
|---|---:|---:|---:|---:|---:|---:|
| RTX 5090, UD-IQ3_XXS | 1321 -> 1395 | 3694 -> 3869 | 6497 -> 6913 | 16 496 -> 18 027 | 19 728 -> 22 308 | 18 774 -> 21 048 |
| RTX 4090, UD-IQ3_XXS | 1017 -> 1081 | 2699 -> 2938 | 4889 -> 5381 | 12 050 -> 13 272 | 13 979 -> 16 430 | 13 436 -> 15 653 |
| RTX 5070 Ti, UD-IQ2_XXS | 984 -> 1032 | 2490 -> 2541 | 3964 -> 4126 | 8169 -> 8802 | 9890 -> 11 213 | 9448 -> 10 647 |
| RTX 4060 Ti, UD-IQ2_XXS | 526 -> 544 | 1275 -> 1303 | 2058 -> 2152 | 3765 -> 4166 | 4437 -> 5078 | 4344 -> 4963 (8192) |

**Quality.** The mean KLD of the default mode from the exact one over FP8 keys, 261 161 tokens in two halves: UD-IQ2_XXS (RTX 4060 Ti)
0.00528 and 0.00412 before, 0.00533 and 0.00409 now; UD-IQ3_XXS (RTX 5090) 0.00773 and 0.00650 before, 0.00771 and 0.00633 now. It took a
step: with both operands in one int8 the two were 0.0065 and 0.0097 on the first half, a quarter worse. All of it was the up projection's
input, 256 numbers that decide 8192 gates. In two int8 it costs a second MMA a chunk and no memory. The residual in two changes nothing
(0.0052 and 0.0076) and takes 5 to 10 % of the mix's time, so it stays in one.

**Answers and the start.** Decode runs the kernels it ran: without drafts 245.0 tokens a second before on an RTX 5070 Ti and 244.9 now, with
them a round as long as it was (12.71 ms at one request, 18.96 at four, RTX 4060 Ti). In conversations of three turns on the RTX 5070 Ti the
first token comes after 103 ms for 107 at one request and 2637 for 2730 at eight. A server's first two starts warm up on prompts of 288
widths, and that takes 63.5 and 66.1 s for 67.6 and 71.6 (RTX 4060 Ti, UD-IQ2_XXS). A later start keeps its warm-up and is ready in 10.6 s,
as before.

**The price: a BF16 up projection.** UD-Q8_K_XL has one, the BF16 file has both in BF16, and the tiles take neither. Their prompts run the FP32
kernels of decision 142 at every width, where a wide call ran the chain. A mix, us, before -> now:

| Tokens | 17 | 64 | 150 | 1024 | 4096 |
|---|---:|---:|---:|---:|---:|
| RTX 4060 Ti | 51 -> 55 | 68 -> 75 | 158 -> 173 | 923 -> 953 | 3813 -> 3699 |
| RTX 3090 | 40 -> 52 | 56 -> 87 | 98 -> 112 | 434 -> 680 | 1669 -> 2575 |

On the RTX 3090 a chunk of 4096 tokens takes 9 % longer. Neither file fits 24 GB. Its counters say why: the down kernel writes 366 MB for the
134 of the residual. It adds the squares up by shuffles and divides once a column, both are calls on sm_8x, and what lives across a call goes
to memory: 50 to 82 calls and up to 125 stores in its code. The up kernel reads the weight again for every 32 columns, 1.1 GB out of the L2.
The int8 tiles have neither. The exact mode runs the same down kernel for every quantization.

**What the tiles taught.**

- On sm_8x a division, a shuffle inside a loop and `__syncwarp` become calls, and the registers live across a call go to local memory. On an
  RTX 3060, whose L2 is 3 MB, the first form's spills were 720 MB of DRAM traffic a call and made it 1.6 times as slow as the chain. The
  loops have none of the three: lanes meet in shared memory across the barriers that are there anyway.
- Sixteen warps an SM leave a thread 128 registers, seventeen 96. The four inject rows go to warps that hold rows already.
- A load of 4 bytes a lane costs L1 the same tag time as one of 8: 870 us for 763 at 4096 tokens on an RTX 5070 Ti.
- The next step's residual loads leave as the last one's arrive, before anything is computed: the memory never waits for the tensor cores.
- A narrow call has 16 down CTAs for 128 SMs. Cut into two bands of rows it takes 1.5 to 4 us less at 1 to 64 tokens; into four, each
  thread stages four pieces and an RTX 5090 gives all of it back.
- A block of an RTX 2080 Ti has 64 KB of shared memory: its tiles are 16 tokens wide. In one that takes several tiles in turn half of the
  threads then have no column, and wrote past the stage until the test on that board said so.
- A build now has the FP32 kernels of its own architecture alone. For sm_75 the assembler spent 7 to 33 minutes on MMA kernels that no board
  of that build runs; the file takes 24 seconds.

**What was tried and lost.** A wide mix in portions of tokens that fit the L2. With the chain, portions of 256 took 26 % off a mix of 4096 on
an RTX 4060 Ti (a prompt +5.5 %) but cost an RTX 5090 92 % and an RTX 4090 38 %, and the best portion of each other board won 0 to 7 %. With
the two tiles nothing is left to keep in the L2: 4096 tokens in portions of 1024 take 762 us for 770 on an RTX 5070 Ti, 386 for 393 on an
RTX 5090 and 2041 for 1951 on an RTX 4060 Ti.

## 163. Over INT8 keys a Qwen4 prompt's row has its attention kernel by its place in the context, not by the call that carries it (24.12, the kernels' times on eight boards, whole prompts on an RTX 5090, an RTX 4090 and an RTX 4060 Ti, a real Qwen4's bytes)

**Question.** Up to 2051 keys a row of Qwen4's sparse attention selects them all, and the dense prompt kernels serve it. Past that a prompt's
call took one of two kernels by its shape: the dense one with the selection as a mask, whose time follows all the keys, or the row kernel,
whose time follows a row's own 2052. A wide chunk had the first up to about 6 thousand keys, a narrow one the second, and a call that began
before key 2052 and ended after it took one of them for all of its rows. The two add in different orders. So a token's bytes followed the
call, and an answer from the context cache could differ from one computed anew.

**Decision.** The place decides. The rows that see up to 2051 keys go to the dense causal kernels, whose INT8 bytes do not follow the call
([decision 141](#141-an-int8-prompt-call-folds-blocks-of-2048-keys-so-a-tokens-bytes-do-not-follow-its-call-2412-the-calls-time-on-seven-boards)),
the rows past that to the row kernel, whose bytes follow the row alone. A call with rows on both sides is cut in the attention and nowhere
else: two launches of the same step (`TextContext::qwen4_dense_rows`). The dense kernel with the mask is gone for INT8, and with it the
rule that weighed its sweeps against the SMs: for INT8 keys this replaces *Where the dense kernel stays* of
[decision 142](#142-qwen4-in-the-exact-mode-every-row-of-the-sparse-attention-reads-its-own-blocks-and-the-hyper-connections-have-one-arithmetic-at-every-width-2412-eight-boards-a-real-qwen4-on-four).
FP8 and BF16 keys keep theirs. A round of decode or verification keeps its kernels, and the MTP block's attention goes as verification, so
the cut is not its. What changed for them is the order: up to key 2051 the attention now runs before the call's rows go into the index.

**Why there.** The boundary has to be one for calls of every width, so it costs either the wide calls or the narrow ones. One attention, us,
the dense kernel with the mask -> the row kernel:

| Board | 2048 tokens to key 4096 | to key 6144 | 64 tokens to key 4096 | to key 6144 |
|---|---:|---:|---:|---:|
| RTX 5090 | 436 -> 756 | 708 -> 769 | 228 -> 54 | 326 -> 54 |
| RTX 4090 | 503 -> 998 | 778 -> 1062 | 223 -> 62 | 314 -> 63 |
| RTX 4070 Ti SUPER | 951 -> 1707 | 1503 -> 1689 | 233 -> 87 | 329 -> 87 |
| RTX 4060 Ti | 1821 -> 3172 | 2905 -> 3179 | 228 -> 108 | 319 -> 109 |
| RTX 3090 | 1198 -> 2092 | 1943 -> 2123 | 300 -> 117 | 458 -> 116 |
| RTX 3060 | 3385 -> 5522 | 5342 -> 5680 | 314 -> 272 | 450 -> 272 |

At key 2052 the wide chunk that ends at 4096 pays, once a prompt. At 6144 every turn of a conversation between the two would, two to six
times its attention each on the larger boards. And 2051 is the model's number, not a board's: nothing to fit.

**The price.** A cold prompt in chunks of 4096, tokens a second, before -> now:

| Prompt | 2112 | 2304 | 3072 | 4096 | 6144 | 8192 |
|---|---:|---:|---:|---:|---:|---:|
| RTX 5090, UD-IQ3_XXS | 18 552 -> 18 489 | 18 742 -> 18 650 | 19 599 -> 19 308 | 19 843 -> 19 501 | 19 312 -> 19 064 | 19 401 -> 19 218 |
| RTX 4090, UD-IQ3_XXS | 13 308 -> 13 274 | 13 461 -> 13 405 | 13 978 -> 13 802 | 14 128 -> 13 874 | 13 900 -> 13 661 | 13 910 -> 13 741 |
| RTX 4060 Ti, UD-IQ2_XXS | 4169 -> 4169 | 4206 -> 4191 | 4343 -> 4295 | 4410 -> 4343 | 4293 -> 4234 | 4316 -> 4282 |

Those are from before the prompt kernels became one (PR 1695). On top of that one, before -> now at 1024, 4096 and 8192 tokens: RTX 4060 Ti
3757 -> 3769, 4399 -> 4346 and 4302 -> 4293, RTX 3090 (UD-IQ3_XXS) 5945 -> 5932, 7521 -> 7378 and 7366 -> 7291.

A turn that crosses the boundary runs the dense kernel for some of its rows and the row kernel for the others, where it ran the row kernel
alone: by the two kernels' times about 0.1 ms an attention more at 64 tokens, 1 ms once in a conversation. Calls on one side of the boundary
cost what they did.

An RTX 2080 Ti and a Quadro GV100 have no row kernel: past the boundary they run the union of eight rows' keys, as before, and there a
row's bytes still follow its neighbours in the call. The rows before it gain by the dense kernel: the first 4096 tokens of a prompt take 8.3
ms an attention for 9.5 and 46.1 for 49.7, summed from the two kernels' times.

**Bytes.** `ninferno_qwen4_qsa_test` holds 1200 rows of the default mode in one call against calls of 1, 6, 64, 1024, 3 and 17, after 2052
and 5000 keys, for 16 and 24 heads. In a real prompt of 8192 tokens cut at random places every row of every attention is the same bytes in
calls of 1 token to 4096 (UD-IQ2_XXS on an RTX 4060 Ti); before, 8 to 100 % of the rows past key 2052 differed by the width. The cut itself
is held by `ninferno_qwen4_exact_calls_test`: a small Qwen4 scores a prompt of 2760 tokens in calls of 4096, 1024, 640 and 128, and no
log-probability differs, where 711 of 2759 did before. An answer from the context cache can still differ from one computed anew for another
reason: calls of up to 64 tokens multiply their projections on a tile of their own (decision 168).

## 164. A narrow FP16 tile for a prompt's calls of a few tokens, built, measured and left (24.12, calls on four boards)

**Tried and left: a narrow FP16 tile.** A kernel of the wide tile's arithmetic in the ring's frame, for a prompt's calls of a few tokens: one launch, the weights by asynchronous copies into a ring of two slots, so that the DRAM and the tensor units work side by side. Its bytes are the wide tile's by construction, and were in every check (396 over calls of 1, 5, 8 and 16 tokens on 1 to 60 CTAs, then 60 a board on four boards).

- *The form.* A CTA takes a group of weight rows over the whole of K, so a row's sums never leave it. Its eight warps are 1, 2, 4 or 8 streams of K by 8, 4, 2 or 1 warps of rows; a stream sums every eighth, fourth .. part of K, and after a round the parts are added in their order through shared memory. The more streams, the fewer rows a tile has and the more SMs a matrix of few rows gives work to.
- *The activation* has no launch and no memory of its own. A step's values come with its weights as the call has them, 512 bytes a token and stream, and a lane turns its 128 bytes a token into the MMA's operands in registers. The CTAs find only a token's largest value together: each scans a slice of K, stores what it found and asks for the others' behind its first copies; a slice that is not there, it scans itself and waits for no one.
- *Parts across CTAs*, the first form (a tile's parts dealt to the CTAs in turn, their sums through memory, as the wide tile's last wave), was no faster than the wide tile: the sums of a part are 20 KiB at 32 columns, stored and read back, as many bytes as the part's weights at a K of 3 840.

A layer's projections of Gemma 4 12B in Q4_K (q, k, v, o, down, gate and up), one call each, cold weights, us. The gate and up of the wide and the narrow tile are two calls of 15360x3840 without the gate, the ring's is its SwiGLU call. The last column is the share of the wide tile's loss to the ring that the narrow tile takes back.

| Board | Tokens | int8 ring | wide tile | narrow tile | taken back |
|---|---:|---:|---:|---:|---:|
| RTX 5090 | 1 | 89.6 | 156.4 | 114.0 | 63 % |
| RTX 4090 | 1 | 146.6 | 223.5 | 174.6 | 64 % |
| RTX 3090 | 1 | 167.5 | 357.9 | 209.8 | 78 % |
| RTX 4070 Ti | 1 | 273.9 | 348.2 | 297.2 | 69 % |
| RTX 5090 | 8 | 92.9 | 158.9 | 142.9 | 24 % |
| RTX 4090 | 8 | 147.1 | 224.9 | 192.9 | 41 % |
| RTX 3090 | 8 | 170.2 | 355.7 | 244.3 | 60 % |
| RTX 4070 Ti | 8 | 276.2 | 348.6 | 308.4 | 56 % |

One token, by the matrix, ring / wide / narrow:

| Board | 1024x3840 | 4096x3840 | 3840x4096 | 3840x15360 | 15360x3840 |
|---|---:|---:|---:|---:|---:|
| RTX 5090 | 3.4 / 9.9 / 6.5 | 8.0 / 16.0 / 10.9 | 7.8 / 16.2 / 10.2 | 23.1 / 37.0 / 26.7 | - / 33.7 / 26.6 |
| RTX 4090 | 4.8 / 12.6 / 8.6 | 11.9 / 21.6 / 15.2 | 11.7 / 21.8 / 14.9 | 38.9 / 53.1 / 42.9 | - / 50.9 / 42.2 |
| RTX 3090 | 6.1 / 15.8 / 11.1 | 14.3 / 36.7 / 18.6 | 13.8 / 37.3 / 18.3 | 43.6 / 87.9 / 52.3 | - / 82.2 / 49.2 |
| RTX 4070 Ti | 7.3 / 14.3 / 10.2 | 21.1 / 30.0 / 24.6 | 20.4 / 30.4 / 23.4 | 73.5 / 88.6 / 76.8 | - / 85.3 / 76.0 |

Over 48 layers an RTX 5090 would start a call of one token 0.9 to 1.2 ms after the ring, for the wide tile's 3.2.

*Why it is left.* It serves 1 to 8 tokens and nothing past 16. A step's values lie beside two slots of weights in the 99 KiB of a CTA, so streams by tokens are at most 32: eight streams to 4 tokens, four to 8, two at 16, where a matrix of 3 840 rows is 30 tiles for 60 to 170 SMs. At 32 and 64 columns a lane's operands no longer fit its registers, a group of rows gives too few SMs work on every matrix but the gate and up, and the values a CTA takes in are streams by tokens / 72 of its weights' bytes. A request's call of 1 to 4 tokens is what the cache leaves of a prompt, and rare. The gated and the residual epilogue, the codecs whose values do not follow one another in K, the choice of streams by the board, the rule and the tests were still to do.

**What the boards do, found on the way.** Probes in the lab branch `a6/wide-deep`, `tools/lab_wide`; each is one kernel and prints its table.

- *An SM's requests to memory are answered in their order* (`fifo.cu`). A load of a word that lies in the L2 waits for every copy from the DRAM that its SM asked for before it, 36 KiB a round: 5 550 clocks of a round of 6 500 on an RTX 3090 (3.5 us) and 11 100 of 12 300 on an RTX 4070 Ti (4.7 us); 3 770 and 10 300 when another warp asked for the copies. So what a step needs is asked for at the start of the step before and comes with that step's weights; a load in the middle of a step waits for the next step's weights. The narrow tile's lanes first loaded their own operands a run ahead: 38 us of 89 on an RTX 3090 and 13 of 40 on an RTX 5090 (3840x15360, one token). The same holds for a residual read at a tile's end and for a flag. The L2 may read the word when it is asked for and not when the answer is let through: on an RTX 5090 a CTA in ten read others' words before they were stored, behind 37 KiB of copies.
- *What comes from the L2 is not free* (`pipe.cu`, the kernel without its copies). Asynchronous copies of bytes the L2 holds: 2 520 to 2 615 GB/s for all of an RTX 3090, 30.7 GB/s an SM with 82 CTAs and 50 with 41; the DRAM gives 891. Sixteen KiB of them beside 16 KiB from the DRAM cost nothing (879 GB/s of the latter), 32 beside 8 take 2 065 and leave 516. Lanes' own loads of 16 bytes, 32 KiB a step of a CTA and no copy on its way: 1.5 us a step on an RTX 3090 (1 300 GB/s for the board) and 0.7 to 1.7 us on an RTX 5090 (2 300 to 2 600). An SM of an RTX 5090 takes in about 25 GB/s whatever the source, so 60 CTAs take 1 500 GB/s of weight where 120 take the DRAM's 1 700 to 1 900. A byte stored to a line not yet in the L2 costs the DRAM as much as a byte read: 32 KiB read and 20 stored a round gave 506 and 316 GB/s. Where the L2 no longer has an activation (6 MiB on an RTX 3090, 2 MiB of weight a step through it), it comes from the DRAM again: asked for behind a step's weights it cost 5 to 9 us of 55 (3840x15360, one token), before them 2 us less.
- *Shared memory is 32 banks of four bytes, and where the lanes' bytes lie decides what a warp's load costs* (`bank.cu`, `bank2.cu`, `ldm.cu`). A chain of loads of 16 bytes a lane, each one's place through the value before it, eight warps at once on an RTX 4070 Ti: 71 clocks a load where the lanes' bytes follow one another (70 for a warp alone, whatever the CTA's shared memory), 121 where four lanes share each of eight groups of banks, every lane in a line of its own, and 242 where all 32 lanes' addresses are equal modulo 128 (123 alone). Loads of 8 bytes: 64, and 71 with eight lanes a bank; of 4 bytes: 51 and 64. An ldmatrix of 32 rows that waits for none before it: 31 clocks of a warp among eight at the ring tile's places (`bank_shift`: the eight rows of a chunk in eight groups of banks), as many as with a chunk's rows side by side, and 242 with the eight rows in one group (241 on an RTX 3090). So the ring tile's planes have nothing to gain by another order. A token's 128 bytes of a lane column follow one another in the activation, which put all 32 lanes of the narrow tile in the same banks: a step of 1.2 us took 1.9 at 8 tokens.
- *FP16 is no slower on subnormal values* (`sub.cu`). Most of a token's values are subnormal once they are below a power of two by its largest. An MMA m16n8k16 with FP16 sums takes 30.6 clocks of a warp among eight whatever its operands and sums: zero, normal, subnormal, the least FP16, not a number, infinite. A conversion of two FP32 products to FP16 takes 19.1 in a chain.
- *An RTX 5090 gives a CTA 99 KiB of shared memory* (`attr.cu`: 101 376 bytes on request, 102 400 an SM, an L2 of 96 MiB), as RTX 30 and 40. The 227 KiB are the data-centre Blackwell's.

**What would reverse it.** A request whose calls of 1 to 8 tokens count, as a decode step in the wide tile's arithmetic would; or a board that gives a CTA the memory for eight streams by 64 tokens (a step's values are then 256 KiB).

**Tried and left: the wide tile's activation in a CTA's shared memory (decision 171).** A CTA's eight warps each load the activation they multiply, sixteen bytes a lane: 32 of a K step's 49 load instructions at 64 tokens, and an SM's L1 takes the same bytes from the L2 2.15 times over (`ncu`, an RTX 4090, Q6_K 131072x5120). One copy by `cp.async` into shared memory, half a superblock ahead of the warps, was built in the lab branch (`ACT_SHARED`): with a barrier a half, and with the warps' marks in its place (`ACT_MARKS`: four halves held, a copy two halves ahead, a warp goes on when none is more than a half behind it; the bytes are the kernel's, also with one warp made 20 000 clocks late a half, where copies without an order give other bytes in 22 comparisons of 24).

- *What it gave*, a cold call, us, the kernel and then the copy by marks. A matrix of an output head's size, one unit a row: on an RTX 4090 Q4_K at 64 tokens 574 and 495, Q6_K 745 and 691, Q4_K at 96 tokens 685 and 553 (by the barrier); on an RTX 5090 Q4_K 400 and 399, Q6_K 505 and 536. Two units side by side (128 tokens): 711 and 840, 525 and 657. A model's matrices (15360x3840 and 3840x15360, 56 tokens): 4 to 13 % slower. Copies with no order at all, a wrong answer in principle, bound what an order could give: 17 % less on the head's Q4_K matrix of an RTX 4090, between 5 % less and 4 % more on a model's matrices.
- *Why so little.* A barrier a half costs 2 to 17 %: the warps start every half at once and wait for the latest. The marks let a warp run a half ahead, and a late warp still holds the other seven. A touch of the next half into L1 by one warp, with no shared memory (`ACT_L1`), was slower than the copy everywhere.
- *A cold superblock takes the DRAM's time for its weights and then the time its SM takes the activation in from the L2, one after the other*, as the order of an SM's requests has it (above): about 44 clocks a line of 128 bytes of weight for each of an RTX 4090's 128 SMs, and 12.6 a line of the activation, ten bytes a clock an SM. Q4_K and Q6_K at 64 columns: 19.8 and 25.8 thousand clocks a superblock by it, 19.7 and 25.5 measured; with the one copy 16.1 and 22.1, 16.3 and 23.4 measured; at 96 columns 23.3 and 29.3, 23.3 and 30.8 measured. The plan's law had no term for the weights' bytes: decision 172 gives it one.

It comes back if a round has the head's call at 33 to 64 columns for more than a percent of its time: at 64 columns the copy saves about 80 us of a round of 15 to 27 ms.

## 168. Tried and left: one arithmetic for a prompt's calls of every width under `fast` (24.12, the first token on an RTX 4070 Ti SUPER, the kernels' calls on it and an RTX 4090)

**Question.** Under `fast` a prompt's call of up to 64 tokens runs the int8 ring tile where its weight may take int8 activations, and a longer one the wide tile ([decision 135](#135-a-prompts-call-waits-for-its-weights-to-64-tokens-and-for-its-products-past-that-and-each-has-its-kernel-the-int8-ring-tile-and-a-tile-that-multiplies-in-fp16-from-registers-alone-2412-every-plan-of-440-calls-on-eight-boards-whole-prompts-on-eight-kl-divergence-on-three-boards)). The two add differently, so a token's last bits follow the cut of its prompt: of 24 conversations answered whole and again from the context cache at another cut, 7 part on Gemma 4 12B and 22 on Qwen3.5 9B (Q4_K_M, RTX 4070 Ti SUPER). Can every width have one arithmetic?

**What was built.** The wide tile for every call of a format it reads, one token on (`wide_prefill_takes`; branch `a6/prompt-one`, not merged). With the prompt attention of PR 1695 beside it, 0 of the 24 part on both models, on an RTX 4070 Ti SUPER and an RTX 5090, and the log-probabilities move by exactly nothing. A file with weights the tile does not read keeps parting: Qwen3.8 27B UD-IQ3_XXS has 80 in IQ2_S, IQ2_XXS, IQ2_XS, IQ1_S and IQ1_M, and 16 of its 24 part.

**What it costs.** Milliseconds to the first token on an RTX 4070 Ti SUPER, the engine before and with the rule, builds of one tree, no drafter:

| | Gemma 4 12B Q4_K_M, `fast` | Qwen3.5 9B Q4_K_M, `fast` | Qwen3.8 27B UD-IQ3_XXS, `fast` | the same, `int8` |
|---|---:|---:|---:|---:|
| a prompt of 27 tokens | 16.03 to 18.37 (+14.6 %) | 12.05 to 13.83 (+14.8 %) | 39.89 to 44.84 (+12.4 %) | 37.81 to 44.00 (+16.4 %) |
| 56 | 18.43 to 20.92 (+13.5 %) | 14.07 to 15.59 (+10.8 %) | 40.19 to 44.55 (+10.8 %) | 38.14 to 44.38 (+16.4 %) |
| 84 | 26.09 to 26.04 | 19.26 to 19.17 | 63.92 to 63.68 | 62.90 to 62.93 |
| 128 | 30.83 to 30.74 | 21.52 to 21.48 | 76.47 to 80.28 (128 to 130 tokens) | 74.73 to 74.97 |
| the next turn of a conversation, 33 new tokens | 31.62 to 35.06 (+10.9 %) | 20.62 to 22.98 (+11.4 %) | 31.52 to 36.95 (+17.2 %) | 29.29 to 36.96 (+26.2 %) |

A server starts and gives its first answer as soon with the rule as without (Qwen3.5 9B: 15.7 s both).

**Why it is left.** The next turn of a conversation is the most frequent request, and equal bytes are not worth a tenth of its first token. A boundary by width is no way out: any width at which the kernel changes is a cut again. And the ring cannot add as the tile does:

- *The tile's bytes are the rounding of the FP16 MMA itself.* On Q4_K:

  | | the int8 ring tile | the wide tile |
  |---|---|---|
  | the activation | int8 codes of blocks of 32 values, a scale a block (its largest value over 127) | FP16: a token's values times a power of two of the token, by its largest value over all K |
  | a weight | its integer code; the scale and the minimum of its group of 16 apart | FP16: code times scale less minimum, in a power of two of its row |
  | a product | an int8 MMA: a group's 16 products, an exact 32-bit integer | an FP16 MMA: 16 products added to an FP16 inside the instruction, which rounds after eight and after sixteen on RTX 30 and 40 and once on RTX 50 |
  | where an integer becomes a fraction | once a group: the sum as FP32 times the two scales, by an FMA | nowhere: it has no integer |
  | the sum | FP32, the groups in the order of K; the minimums by a second product | FP16: 16 MMAs a superblock, the superblocks of a part, the parts by an FMA in their order |

  No integer MMA gives the tile's bytes; a kernel has them only by running the same instruction on the same operands in the same order.
- *An FP16 kernel in the ring's frame* was built once for calls of 1 to 8 tokens (the narrow tile of [decision 164](#164-a-narrow-fp16-tile-for-a-prompts-calls-of-a-few-tokens-built-measured-and-left-2412-calls-on-four-boards)): its bytes were the tile's, and it ran 9 to 28 % behind the int8 ring at one token and 12 to 54 % at eight. For 17 to 64 tokens, on paper: its instructions are fewer than the ring's (a product is the MMA alone, where the ring's is an MMA, four conversions and four FMAs); its activation, 512 bytes a token and superblock for 324, rides free beside the weights on RTX 40 (an SM takes in 25 to 31 GB/s, the DRAM's share is 7 to 10); but two slots of it fit a CTA only as 128 rows by one superblock, where the ring runs pairs of superblocks to 40 tokens, and it needs a token's largest value over all K before its first product, a launch of 3.7 to 5.0 us for the quantizer's 1 to 2. A layer of Gemma 4 12B would take 7 to 8 % longer than on the ring at 27 and 33 tokens and 3 to 4 % at 56, between none and 17 %.

One call of Q4_K, us, the int8 ring and the wide tile (the tuner, each call with its weights from the DRAM):

| | RTX 4090, 27 tokens | 33 | 56 | RTX 4070 Ti SUPER, 27 | 33 | 56 |
|---|---:|---:|---:|---:|---:|---:|
| 15360x3840 | 41.0 and 53.5 | 41.6 and 53.9 | 46.3 and 52.4 | 59.8 and 71.7 | 60.8 and 79.9 | 66.8 and 75.2 |
| 3840x15360 | 42.4 and 53.0 | 43.6 and 61.8 | 49.6 and 61.2 | 62.3 and 76.6 | 64.1 and 88.5 | 69.2 and 89.1 |
| 4096x3840 | 15.2 and 20.9 | 15.8 and 24.4 | 21.1 and 24.9 | 19.8 and 27.7 | 20.7 and 32.8 | 25.9 and 33.3 |
| 3840x4096 | 15.4 and 21.2 | 15.8 and 24.7 | 21.0 and 25.1 | 19.8 and 27.3 | 20.7 and 32.8 | 25.3 and 33.3 |
| 2048x3840 | 10.9 and 15.2 | 11.4 and 16.6 | 17.3 and 16.5 | 12.8 and 18.1 | 13.5 and 21.8 | 18.0 and 22.3 |

The tile is 4 to 6 us behind on every small call (it has two or three launches and its CTA starts in 9 820 clocks) and 13 to 42 % on the large ones.

The formats the tile does not read part for a reason of their own: their short calls run the ring and their long ones ggml's matrix kernel. Both have the same int8 codes and exact integer sums, and part in FP32: the ring multiplies the two scales and adds a group by one FMA in the order of K, and ggml's kernel adds a tile's pieces of K as its stream-k split deals them to the CTAs, which follows the call's tiles, so that it differs from itself between widths.

**What would reverse it.** An FP16 kernel for calls of 17 to 64 tokens within 2 % of the int8 ring, which wants the activation's FP16 preparation at the price of the ring's quantizer; and, for the files that have them, a wide tile that reads IQ2 and IQ1. `exact` has equal bytes at every width today.

**Where equality holds.** RTX 4070 Ti, 24 conversations whose last turn is answered once from the context cache (120 to 1,015 tokens of it) and once from nothing, 96
tokens greedy, no drafter. Under `--activations exact` every token's log-probability is the same bytes and no answer parts, for Qwen3.5 9B (2,052 tokens
compared) and Gemma 4 12B (2,282). In the default mode 21 and 22 of the 24 part somewhere, at a place where the two likeliest tokens were at most 1.25 apart, nearly
always 0.25 or less; up to there a token's log-probability moves by 0.019 and 0.033 on average.

## 169. A state is worth the turns that would go on from it: one person on a card without host memory finds the conversation at every turn (25.12, streams on the host, a simulation of people, servers on two boards)

**Question.** A server without host memory keeps two states beside the one of the running request. One person chats with it, and in twelve
turns the whole conversation is read again from its first token at every second one or so: 217 ms to the first token on an RTX 2080 Ti
where 75 would do. Three images, one conversation. Which two are worth keeping, and why does the cache keep others?

**Decision.** A conversation has several points it may go on from: the end of the last answer, the end of the question before it, the
anchor before that question, and a beginning that it shares with others. What a state is worth is the turns to come that would go on from
it, times what each of them saves over the next best state that stays.

- *Which point the next turn goes on from.* The server measures it on every turn, by the text: the last question and the last answer as it
  was generated, the last question alone, or only an earlier one (`TurnPoints`, `tell_where_it_begins`). An answer's end begins at a half, an
  edit at one turn in sixteen, one more sixteenth for each question further back.
- *A capture without room* may take the place of the conversation's own anchor, by the same prices, as it may that of another's state.
- *A request that goes on from an anchor* keeps the branch it leaves while there is room for both. Without room it takes the conversation
  over, its own only. No point past the anchor stays then, the end of the last question neither, though the prompt may read up to it again:
  its keys are cut, and a page closed on the way there would leave a point without them.
- *A waiting state is needed only by turns that come after another's request.* The uses of 154 are multiplied by the share of the
  conversation's turns that did, begun with the server's usual share. Ten questions in a row and then a new chat: no state had to wait.
- *An idle conversation counts as long as it is after its next turn* where the running one asks for its place: its uses times 1 + d/L, d what
  its last turn added, L its length. The running one has just had the turn that the others are still to have. Weighed as they are, each new
  state was the longest, and among people in strict turns, more than there are places, it took the place of the one whose turn was next.
- *A shared beginning* is worth one use for each conversation begun with it in the window, and the next turns of the idle ones, as often as
  they are expected. Their own states stand in for it while they are there. What two conversations have asked for word for word is a
  beginning too, behind their question: no number of requests is needed to tell, so it holds for the first request of a server as for the
  thousandth.
- *Whose next turn a request is* the cache knows by the session key, or by the questions the prompt begins with, also when none of the
  conversation's states is left.
- *A request lets go of what it went on from* at its first capture, when it has a state of its own. Only a conversation's first turn holds
  its beginning to the end: another conversation has just asked for it.
- *What a request holds is counted when asked*, at an admission and at a capture. The program kept a tally of each running request's pages and
  images beside the pages, and it had to be told wherever another owner let go of what the two share; where that was missed, a later step
  stopped the engine («resource subtraction underflow»). Now that conversations are taken over and prefixes go while a request runs, such
  places are many, and random servers (#1729) found them one after another.
- *A capture in the image of an old checkpoint* writes the drafter's sliding rows, which live in that image too, when it is published and not
  when it begins: a cancel gives the checkpoint back with the rows it had.

**Why.** After turn 1 the three images hold the answer's end, the question's end and the anchor. Turn 2 goes on from the question's end, and
its own capture finds no room: only other conversations could give way, and there are none. Turn 3 finds the anchor, and an anchor's owner
was always kept beside the request, so it needed a fourth image, did not fit, and began at the root. Each half alone leaves every third turn
at the root. The rest of the decision is what came up once a conversation's own states were priced: a system prompt that the running
request held for the whole turn kept the image which the next turn needed; a prefix counted by all the requests that began with it pushed
out the states of the very conversations that asked for it; counted by the conversations alone, it was lost under three people who share it.

**Exam.** Simulated people over an engine that is nothing but its state, tokens computed, before / after (the least possible):

| | before | after | least |
|---|---:|---:|---:|
| 20 mixes: one, two and three people, with and without keys, edits, a system prompt | 2,549,907 | 1,248,528 | 410,632 |
| 12 long ones behind a system prompt of 4,000 tokens | 3,131,573 | 1,754,861 | 534,294 |
| 64 others: answers handed back, one and four states, two lanes, host memory, bursts | 5,919,868 | 3,669,865 | 1,548,940 |
| 36 of two to four people in strict turns, two and four images, a system prompt of 300 to 6,000 tokens | 2,070,545 | 1,088,615 | |

One of the 96 mixes got worse, by 2.1 %: three people whose prompts carry no cache marks. Of the 36 none did. Three and four people in turns
over two images, twelve questions each:

| in turns | system prompt | before | without the rule for idle conversations | after |
|---|---:|---:|---:|---:|
| three | 300 / 1,500 / 4,000 | 63,900 / 65,100 / 67,600 | 70,766 / 84,906 / 50,899 | 38,414 / 43,969 / 50,899 |
| four | 300 / 1,500 / 4,000 | 86,023 / 87,223 / 89,723 | 91,371 / 82,134 / 72,596 | 63,922 / 73,018 / 71,840 |

The last question sent again while somebody else's answer runs, two lanes: of a prompt of 1,966 tokens 1,266, 520 and 198 are computed
before with two, three and four kept states, 535, 109 and 66 after (384 conversations each).

The four streams of 154, prompt tokens computed against before that decision: −17.4, −0.5, −21.6 and −20.4 % (with 154: −17.4, −0.5, −22.5
and −20.5 %).

Servers, twelve turns, no host memory, one lane, before / after:

| | | found before | first token, mean / worst | found after | first token, mean / worst |
|---|---|---:|---:|---:|---:|
| Qwen3.5 4B Q4_K_M, RTX 2080 Ti | one person | 4 of 11 | 217 / 578 ms | 11 of 11 | 74 / 120 ms |
| | two in turns | 2 of 22 | 314 / 686 ms | 22 of 22 | 80 / 121 ms |
| | four chats behind 2,950 tokens | 2 of 12 | 232 / 905 ms | 9 of 12 | 96 / 141 ms |
| | three people behind them | 1 of 12 | 219 / 367 ms | 2 of 12 | 194 / 367 ms |
| the same, RTX 4070 Ti | one person | 4 of 11 | 70 / 145 ms | 11 of 11 | 32 / 50 ms |
| | two in turns | 3 of 22 | 107 / 231 ms | 22 of 22 | 34 / 52 ms |
| Gemma 4 12B Q4_K_M, RTX 4070 Ti | one person | 4 of 11 | 176 / 366 ms | 11 of 11 | 79 / 135 ms |
| | two in turns | 3 of 22 | 273 / 598 ms | 22 of 22 | 86 / 141 ms |
| Qwen3 8B Q4_K_M, RTX 4070 Ti | one person | 8 of 11 | 58 / 114 ms | 11 of 11 | 45 / 80 ms |
| | two in turns | 11 of 22 | 134 / 455 ms | 22 of 22 | 59 / 151 ms |

**Tried and left.**
- A system prompt as a floor under what a conversation's own states save: 3 % more tokens in the 20 mixes.
- Uses counted over the requests a new server has seen so far, instead of 32: 7 % more.
- As many turns to come as a conversation has had, at most: 5 % more in the mix of sessions, 2 % where six take turns, 3 % fewer in the
  bursts; with twice or four times as many the gain is gone and the loss stays.
- The waiting share begun with one: 4 % more in the bursts.
- The growth of an idle conversation taken from the running one's last turn and not from its own: 0.3 % more over the 132 cases.
- A first turn that lets its beginning go like any other: the system prompt is read again in every new chat.
- Where a turn goes on from, told by the state it was given: a conversation without states tells nothing, and the ends of answers that a
  template never hands back kept their images.

**What it costs.** Of two people who each have one state, one edits a lot: with a system prompt of 4,000 tokens and 15 % of the turns edits,
the prompt loses its image to the anchor, by price, and a new chat reads it again more often than before (4,605 tokens in the first turn on
average for one person, before 2,604), while all the turns together compute 70 % less. The bursts of 154 compute 1.1 % more. Planning takes
no longer: 40 idle conversations, the host of a Quadro GV100, median / worst of 160 requests, before and after: 1.8 / 4.4 and 1.5 / 4.0 ms
with a host tier, 0.9 / 8.2 and 0.8 / 8.6 without one.

**What is open.** A plan is not charged for the points that it takes from its own conversation: one that begins at the anchor in place, and
so gives up the end of the last question, costs the same as one that keeps it. And a request may go on from the end of a question only while
that state is kept beside it. Offered in place too, a question sent again would never begin at the root (80 of 384 times now with two states,
none with three): issue #1738.

**What would reverse it.** A client whose edits go further back than one question as a rule, or a model whose states are so small that
three images are no limit.

## 170. A few tokens of a Gemma 4 prompt go to CTAs of 16 rows whose warps are the stages of a line (24.12, calls on five boards, byte tests, sessions through the server)

**Question.** DECISIONS 155 gave a prompt's calls of every width one arithmetic, and those of 1 to 16 tokens paid for it. A sliding layer's
took 39 us instead of 13 on an RTX 5090: one CTA of 64 rows a KV head, alone on its SM, with 2 to 32 rows of work. A full layer's CTAs of 16
rows took half the time of 64, for one warp folded what another had scored. How fast can a CTA of a few rows be with the same bytes?

**Decision.** About as fast as its keys come from memory, once every warp has a part of a tile's work. `gemma4_prompt_line_kernel` takes items
of 16 rows, of the sliding layers too. Its warps are the stages of a line (`Gemma4PromptStage`). Between two barriers

- two warps score tile p, half of its keys each (heads of 512: four, by halves of the dims as well);
- two turn the scores of tile p - 1 into weights, eight rows each;
- two (four) add the values of tile p - 2 up, 128 dims each.

So a tile takes as long as the slowest stage, not as long as all of them: six warps for heads of 256, ten for 512. A step is shorter than a
read of memory, so the keys are sent for two steps ahead, and so are the values of heads of 256. Those of 512 go one step ahead: shared
memory has no room for a third tile of them.

What a row gets is made in one place for both kernels, `prompt_tile.cuh`. `test_gemma4_kv_bindings` holds the rows of a text equal over calls
of 1 to 4,096 tokens in CTAs of 16 rows, of 64 and in any mix, and finds each of five errors planted in how the line reads the cache. A
comparison of 6,264 calls in both forms on three boards differs in no bit.

A call takes items of 16 rows where their waves of the board, at two fifths of the time each, end before those of items of 64 rows
(`gemma4_prompt_schedule`, for both kinds of layers). In 55 calls timed both ways on three boards, of the 26B-A4B's sliding layer after 4K
tokens and the 12B's full one after 8K and 24K, the rule picks the faster form of 54. Over 4,140 more (seven layers of the E4B, 12B, 26B-A4B
and 31B, 1 to 512 tokens after 0 to 24,000, on an RTX 4060 Ti, 4070 Ti SUPER and 5070 Ti) its form takes 0.3 % more than the faster one in the
mean and loses over 10 us in 23. The worst: 64 tokens after 3,000, 29 to 34 % (37 to 40 us), where the second block of keys is 49.6 % full and
counts as none; 17 to 20 tokens after 24,000 on the RTX 5070 Ti, 17 to 31 % (28 to 86 us). To count a block from a third of one on, or to
take a wave of 16 rows for 9/20, changes the mean by 0.03 %: the rule stays.

**The session.** 24 dialogues of `lp.py` with Gemma 4 12B Q4_K_M, each answered whole and again from the context cache. The attention has done
its part. The two tiles of the linears (DECISIONS 135) part 21 of the 24, as many and by the same figures as with the kernels of DECISIONS 155.
With one tile at every width, by a lab switch, 0 of 24 part, 2,304 of 2,304 tokens are the same and every logprob is, on an RTX 5090 and an
RTX 4070 Ti SUPER. So it is with the 26B-A4B UD-Q4_K_XL on the RTX 5090, 1,889 tokens. DECISIONS 168 closes the rest.

**Measured, a call.** us, over FP8 rows: before DECISIONS 155 (the kernels of DECISIONS 130 up to 16 tokens, the kernel of DECISIONS 139 past
that) → 155 → now. Two numbers: 155 did not change those calls; on the RTX 4060 Ti the ones before it were not measured. A sliding layer of the
26B-A4B, as of the 12B, after 4,096 tokens:

| Tokens | RTX 5090 | RTX 4070 Ti SUPER | RTX 4060 Ti |
|---:|---:|---:|---:|
| 1 | 13.0 → 39.3 → 16.4 | 17.6 → 53 to 54 → 16.6 | 52.6 → 19.1 |
| 8 | 14.5 → 40.0 → 16.8 | 20.0 → 53 to 54 → 17.2 | 53.1 → 19.4 |
| 16 | 16.6 → 40.4 → 16.9 | 23.1 → 53 to 54 → 17.1 | 53.3 → 19.4 |
| 32 | 41.5 → 16.8 | 52.5 → 17.2 | 52.9 → 19.6 |
| 64 | 41.4 → 16.9 | 52.6 → 17.7 | 53.2 → 35.4 |
| 128 | 41.5 → 17.3 | 53.1 → 36.2 | 54.5 → 53.8 |
| 256 | 41.8 → 34.1 | 54.6 → 52.2 | 74.5 → 72.5 |

A full layer of the 12B:

| Tokens | RTX 5090, after 8K | after 24K | RTX 4070 Ti SUPER, after 8K | after 24K |
|---:|---:|---:|---:|---:|
| 1 | 31.1 → 58.6 → 48.2 | 76.7 → 62.2 → 51.7 | 37.2 → 78.5 → 47.0 | 96.1 → 82.3 → 53.6 |
| 8 | 49.4 → 58.6 → 49.9 | 128 → 66.6 → 56.3 | 95.9 → 79.5 → 47.1 | 280 → 130 → 101 |
| 16 | 82.6 → 60.8 → 50.2 | 234 → 110 → 106 | 183 → 127 → 55.2 | 545 → 132 → 142 |
| 17 | 406 → 59.6 → 49.9 | 1206 → 109 → 107 | 502 → 127 → 96.2 | 1495 → 135 → 133 |
| 32 | 404 → 62.4 → 58.3 | 1192 → 112 → 111 | 500 → 128 → 111 | 1482 → 258 → 261 |
| 64 | 406 → 107 → 107 | 1194 → 234 → 236 | 502 → 134 → 139 | 1485 → 423 → 418 |
| 128 | 414 → 113 → 115 | 1211 → 360 → 361 | 509 → 277 → 275 | 1497 → 836 → 832 |

The 142 and the 139 of the RTX 4070 Ti SUPER are scatter: those two calls go in items of 64 rows there with either kernel. Timed again in
turns, three times each, they take 131 to 132 → 129 us and 132 to 139 → 130 to 137.

On an RTX 4060 Ti, 155 → now: 1 token after 8K 82.9 → 46.5, after 24K 104 → 102; 8 tokens 124 → 51.6 and 129 → 127; 17 tokens 126 → 112 and
265 → 268. A single token after 8K still takes 17 us more on an RTX 5090 than before 155 and 10 us more on an RTX 4070 Ti SUPER, after 24K 25
and 42 us less.

Long calls against 155, the two in turns:

| | RTX 5090 | RTX 5070 Ti | RTX 4070 Ti SUPER | RTX 4060 Ti |
|---|---:|---:|---:|---:|
| full layer, 1,024 tokens after 1K to 24K | -0.5 to +0.2 % | -0.5 to -1.3 % | -1.2 to +0.1 % | 0.0 to +0.2 % |
| full layer, 4,096 tokens after 8K | +0.2 % | -1.6 % | -0.2 % | |
| sliding layer, 1,024 tokens after 4K | 0.0 % | -0.2 % | -2.8 % | -2.9 % |
| sliding layer, 300 tokens | -18 % | -0.8 % | -4.3 % | -4.5 % |

By these times the last call of a prompt of the 12B, 40 sliding and 8 full layers, takes 1.0 ms less than with 155 on an RTX 5090, up to 128
tokens after 8K; 1.4 to 1.7 ms less on an RTX 4070 Ti SUPER, up to 64 tokens; 1.3 to 1.6 ms on an RTX 4060 Ti, up to 32.

Through the server a new message of 31 to 34 tokens after 8,047 cached ones has its first token in 56.3 ms, not 58.7, with the 12B Q4_K_M on
an RTX 5090, in 63.1, not 64.1, on an RTX 4070 Ti SUPER, and in 39.1, not 40.5, with the 26B-A4B UD-Q4_K_XL on an RTX 5090; one of 83 to 86
tokens in 66.5, 75.6 and 41.7 ms, not 67.5, 76.2 and 43.9. The start to the first answer does not change (servers in turns there and back).

**Where the time goes.** A sliding layer's token on an RTX 4070 Ti SUPER, with parts of the kernel left out: nothing but barriers 5.9 us, the
copies alone 12.3, the scores 13.3, the sums 13.4, the weights 15.8, all of it 18.8. In a full layer the copies alone take 49.6 of 52.4 us:
the values, sent for one step ahead.

**Tried and dropped.**

- The stages in one loop, each behind its branch: the digits of Q and the sums of V are then alive together and spill. Slower.
- One warp for the scores and one for the weights: slower, a tile waits for them. No times are on record of these two.
- Prefetches of the keys into the L2 two or four tiles ahead: 21.0 us for 18.8. Every thread pays the instructions.
- The weights in one step in the shared file: the call of 64 rows took 2 to 3 % more on an RTX 4070 Ti SUPER. In three steps, exponents, unit,
  codes, it takes what it took.

**The estimate.** `kGemmaPromptCost` has the share of a CTA of 16 rows for both kinds of layers: 0.35 of the clocks of 64 rows on Ada, 0.41 on
Blackwell. A CTA of 64 rows of a sliding layer with an SM to itself takes 1.34 times the share of two there and 1.25 on Ada. No call is priced
below the reads of its keys and values at nine tenths of the DRAM's rate: a few tokens over the four KV heads of the 31B are bound by them. Fitted
to 190 calls on five boards, 38 a board: 5.3 % off in the root mean square, no call by more than 15 %. A board by the fit of the
others of its generation: 7.3 %, -16 to +22 %. Against 2,556 calls that are not in the fit, on three boards after 1,000 tokens and more: 10.8 %,
-28 to +34 %; without the bound and the call that sets the share of a lone CTA 16.4 %, -80 to +56 %.

**What it costs.** A kernel more in the build (heads of 256), 1,485 lines in place of 1,098 for the files of both of them. No memory: the sums of four items of
16 rows take what those of one of 64 take. After 8K tokens a call of up to 4 tokens is slower than decode's kernels on an RTX 5090, by 0.3 ms
over the 48 layers of the 12B. A decode step does not come here.

**What would reverse it.** A call of 1 to 16 tokens slower than with items of 64 rows on any board, or a prompt's row whose bytes depend on
the call.

## 172. Tried and left: a term of the weight format in the wide tile's plan law (24.12, the plans of 312 calls of four real files on an RTX 4090, an RTX 5090 and an RTX 3090)

**Question.** The law that picks the wide tile's plan ([decision 135](#135-a-prompts-call-waits-for-its-weights-to-64-tokens-and-for-its-products-past-that-and-each-has-its-kernel-the-int8-ring-tile-and-a-tile-that-multiplies-in-fp16-from-registers-alone-2412-every-plan-of-440-calls-on-eight-boards-whole-prompts-on-eight-kl-divergence-on-three-boards), *The last wave*; `wide_grid`) was fitted on Q4_K. A format with more bytes or a longer decoding should move the choice of the unit's width. Does one term of the format, with nothing kept a board, make the law pick better?

**The exam.** The linear weights of Gemma 4 12B Q4_K_M, Qwen3.5 9B Q4_K_M, Qwen3.8 27B UD-Q4_K_XL and UD-IQ3_XXS by their GGUF headers: 52 kinds of matrix (Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS, IQ3_S, IQ3_XXS; K of 3 840 to 17 408) at 27, 56, 84, 128, 256 and 1 024 tokens, 312 calls, each with its weights from the DRAM, at the three widths and every way to share the last wave: about 7 500 plan timings a board, with the 46 to 55 calls of `plans.csv` beside them. A loss is what the law's plan takes over the best plan.

**What was tried.**
- *A constant a format, fitted on the RTX 4090.* Clocks a superblock over Q4_K, the same at every width: IQ3_XXS 6 155, Q8_0 2 430, Q5_K and Q6_K 2 230, IQ3_S 2 200, IQ4_XS 355. The mean loss falls from 0.93 to 0.56 %, the worst from 16.4 to 8.1 %, and 26 calls change their plan. One piece of a request is slower: Qwen3.8 27B UD-Q4_K_XL at 256 tokens by 0.25 ms, where Q5_K and Q6_K 17408x5120 go from 64 columns (272 units, two waves and 16) to 96 (204 units, a wave and 76): 226.5 to 229.7 us and 230.6 to 241.8.
- *Law A: the counted instructions.* `wide_counts.py` counts a superblock's instructions in the compiled kernels, as `ring_counts.py` does for the ring (Q4_K 395 / 468 / 533 at 32 / 64 / 96 columns on sm_89, IQ3_S 862 / 942 / 941). One coefficient for all formats does not exist: a format alone asks for 0.8 (IQ4_XS), 2.3 (IQ3_S), 7.9 (IQ3_XXS), 8.3 (Q5_K) and 12.5 (Q6_K) clocks an instruction.
- *The kernel's loop, timed warm* (RTX 4090, 8192x3840, clocks a superblock at 64 columns over Q4_K's 9 426): Q5_K +77, Q6_K −44, Q8_0 −31, IQ4_XS +355, IQ4_NL +404, IQ3_S +1 763, IQ3_XXS +2 638. Q5_K, Q6_K and Q8_0 decode behind the products for nothing, and what they cost on a cold call is their bytes; IQ3 pays for a chain of loads from its tables, which the count of instructions does not see (IQ3_S has more instructions than IQ3_XXS and fewer clocks).
- *Law B: the larger of the two.* A format's term is the larger of its loop's clocks over Q4_K's and of its extra bytes of a unit's superblock at 0.098 clocks a byte, an SM's intake (12.6 clocks a line of 128 bytes, decision 164). Nothing is fitted to plan timings. On the RTX 4090 no call is slower than under the stated law, and the coefficient is flat from 0.06 to 0.12.
- *The DRAM shared by the units of the same rows* (a format's extra bytes by the SMs over the DRAM's rate and the units that read one row block): wrong, it sends Q6_K 5120x17408 to 32 columns, 22 and 38 % slower. A whole law with terms of the DRAM and the L2, fitted on the RTX 4090 alone, describes the times better (the spread of the logarithm 0.099 against 0.135) and picks no better (0.60 % against 0.56 to 0.68 %).

**What it gives.** Mean loss / worst call / calls over 3 %, 358 calls a board, and the calls a law makes slower than the stated one by 1 % or more:

| | the stated law | law A, 4 clocks an instruction | law B |
|---|---|---|---|
| RTX 4090 | 0.93 % / 16.4 % / 45 | 0.63 / 16.4 / 32, 2 slower | 0.60 / 8.9 / 31, none slower |
| RTX 5090 | 1.13 / 35.5 / 38 | 0.98 / 35.5 / 36, 19 slower | 0.64 / 12.3 / 28, 9 slower (to +10.7 %) |
| RTX 3090 | 1.69 / 60.7 / 54 | 2.56 / 42.5 / 74, 26 slower | 2.25 / 38.8 / 70, 23 slower (to +34 %) |

The forecast written before the two other boards were read was "law B: a mean of at most 0.7 % and no call slower". It failed on both: the RTX 5090 has the mean and nine calls slower, with the pieces of 1 024 tokens 1.5 to 1.9 ms longer, and the RTX 3090 is worse than the stated law.

**Why it is left.**
- The stated law's loss sits in a different place on each board. By the call's tokens, 27 / 56 / 84 / 128 / 256 / 1 024: RTX 4090 0.3 / 1.1 / 0.9 / 0.6 / 0.6 / 2.2 %, RTX 5090 0.3 / 1.5 / 3.9 / 0.7 / 0.4 / 0.6 %, RTX 3090 1.0 / 3.6 / 3.6 / 2.3 / 0.8 / 0.2 %. A term of the format mends the RTX 4090's calls of 1 024 tokens by sending them to 96 columns. At 1 024 tokens the other two boards are right already, and the same push is wrong there (64 to 96 columns: 5 to 34 % slower).
- On the RTX 3090 a fit of one format alone asks for a term of zero for IQ3_S, IQ4_XS and Q5_K: 1.71 % with the fits, 1.69 % without.
- A format's price is real and differs by the width. On 17408x5120 at 1 024 tokens, over Q4_K at 32 / 64 / 96 columns: IQ4_XS 0 / 3 / 9 % on the RTX 4090 and 2 / 1 / 16 % on the RTX 3090, IQ3_S 22 / 19 / 19 and 26 / 15 / 31 %, Q6_K 40 / 9 / 7 and 18 / 7 / 10 %. But the plan is decided by the board's side of the law, whose error is larger than a format's term.

**What would reverse it.** A plan law whose superblock is priced by its memory as well as by its products (decision 182): then a format's bytes and its decoding are data of that term, at each width, and the exam above decides whether they enter.

## 173. Copies from the context are one more drafter of the tree, behind MTP and DFlash2 (24.12, 13,407 rounds recorded on two models, servers on six boards)

**Question.** A round could verify a copy, the tokens that followed an earlier occurrence of the text's last ones, only in place of the drafter's
chain: behind MTP, where the last twelve tokens or more recurred and the copy began with the drafter's own first draft. DFlash2 had none, though
it is what Qwen3.8 27B and Qwen4 start with. [156](#156-a-rounds-verify-columns-go-to-the-likeliest-places-of-its-draft-tree-and-a-dflash2-round-chooses-them-itself-2412-92000-rounds-recorded-on-five-models-servers-on-five-boards)
gives a round's columns to the likeliest places of the drafter's tree. What is a copied token worth among them?

**Measured first.** Twenty requests to change a file of Python (a rename through the whole of it, docstrings for every function, one function
rewritten, a diff, an explanation) and 28 chats, greedy, with the drafter's eight likeliest choices for every place, the copy and the text that
came: 39,203 copied tokens of Qwen3.8 27B behind five MTP drafts and 47,250 of Qwen3.5 9B behind four.

With `M` equal tokens behind it a copied token misses, given that the copy held up to it, with the chance

    h = miss / (M + 1.79)

where `miss` belongs to the request: 0.1 for a file written again, 3 and more in a chat. The copies of a request that came before say which:
`miss = (missed + 2) / (reached + 1)`, `missed` the tokens that failed and `reached` the sum of `1 / (M + 1.79)` over those its text got to. Where
the drafter names the same token, both have to miss. Where it names another with the chance `s`, the odds decide: 0.112 (1 - h) / h for the copy,
s / (1 - s) for the draft, 1 for neither. Fitted by likelihood on the 27B's 5,612 rounds, and as good on the 9B's 7,795.

**Decision.**

- *A row verifies the likeliest places of both drafters* (`choose_draft_columns`, on the device for DFlash2). Where they agree the chain is one;
  where they fork the likelier goes on as the chain, with the other's token beside it, and past the drafter's depth the copy goes on alone.
- *From three equal tokens on* (`--ngram-min-match`, twelve before), since the law knows how little three are worth.
- *A window of 15 drafts of its own* where the copies of the launch promise a token and a half more than its own window holds at one request, two
  at two, eight at four: the wider verify is dearer for every row, at one request by 4 to 15 % of a round, a mixture of experts' by 44 to 61 %.
  Over the prices of eleven pairs of a board and a model a token and a half loses 1.9 % at most against each one's own best number, one token
  3.9 %. Past four requests there is no such window: it would pay only where most of them copy at once, and its graphs and workspace cost every
  start their memory. The drafter's own window holds copies there too.
- *What a request's copies did ends with the request.*
- A round whose chain holds copied drafts still feeds no watchdog.

**Measured, served.** The twenty requests to change a file, greedy, tokens a second from a request's first token to its last, before → now:

| Board, model, drafter | a rename | docstrings | one function | a diff | an explanation | all |
|---|---:|---:|---:|---:|---:|---:|
| RTX 4090, Qwen3.8 27B UD-Q4_K_S, DFlash2, seven drafts, 1 request | 349 → 675 | 335 → 591 | 288 → 360 | 265 → 289 | 169 → 167 | 251 → 330 |
| the same, MTP, five | 649 → 661 | 530 → 569 | 254 → 266 | 228 → 239 | 156 → 156 | 289 → 301 |
| RTX 4070 Ti SUPER, Qwen3.5 9B Q4_K_M, MTP, three, 1 | 1,187 → 1,237 | 939 → 1,053 | 520 → 643 | 302 → 396 | 237 → 245 | 473 → 542 |
| the same, 4 at once, a request | 541 → 734 | 495 → 591 | 302 → 261 | 216 → 227 | 180 → 161 | 1,196 → 1,281 |
| RTX 4070 Ti, Gemma 4 12B Q4_K_M, assistant, five, 1 | 597 → 668 | 628 → 665 | 627 → 658 | 251 → 293 | 185 → 186 | 328 → 358 |
| the same, 4 at once, a request | 324 → 383 | 315 → 415 | 419 → 384 | 174 → 190 | 132 → 125 | 815 → 873 |

"All" is all their tokens over the time of the whole run. Behind MTP the row before had copies of twelve tokens and more. At four at once a row
that copies nothing waits for the wider rounds of the others.

Chats of 256 tokens, 20 a request at once, lose nothing:

| Board, model, drafter | 1 request | 2 | 4 |
|---|---:|---:|---:|
| RTX 4090, Qwen3.8 27B UD-Q4_K_S, DFlash2, seven drafts | 189.4 → 191.8 | 305.7 → 306.6 | 488.2 → 489.8 |
| RTX 4070 Ti, Gemma 4 12B Q4_K_M, assistant, five | 191.1 → 191.9 | 315.1 → 317.4 | 559.4 → 557.1 |
| RTX 4070 Ti SUPER, Qwen3.5 9B Q4_K_M, MTP, three | 254.3 → 251.6 | 449.3 → 449.0 | 791.5 → 786.6 |
| RTX 4090, the same, 160 to 200 chats | 367.2 → 368.2 | 676.4 → 677.7 | 1,161 → 1,164 |

By pairs of the same text (Qwen3.5 9B on an RTX 4090, the same server with `--ngram-draft-tokens 0` and without, 160 chats at one request, 152 with
the same answer): 0.07 % fewer rounds with the copies, 90 % between 0.02 % more and 0.19 % fewer. The 254.3 → 251.6 of the RTX 4070 Ti SUPER are
two runs, 248.7 and 254.4: which of twenty chats part at a near tie decides a run by more than that.

**The memory of a round.** The frame, the logits and the replay records of a round were as wide as its widest window for every request: sixteen
columns for each of eight, where one row alone runs so many. They hold what the launches have now, all rows together (`frame_columns`), and each
window lays its rows out in them. A DFlash2 engine kept six executables a batch and window, one a range of the context; one that is updated in
place serves, as behind MTP. And what a DFlash row still has to append of a wider round goes in a launch of its own, half a millisecond, once where
the step's rounds narrow, so no round needs a window its batch has no graph for: `ungraphed_rounds` is gone. On an RTX 5070 Ti (Qwen3.8 27B
UD-IQ3_XXS behind DFlash2, seven drafts) the context a server plans for goes from 77,888, 71,424, 57,536 and 34,176 tokens at 1, 2, 4 and 8
requests to 84,928, 81,344, 92,672 and 65,536; without the copies it would be 92,672, 84,928, 101,056 and 71,424. Behind MTP, three drafts:
120,192, 115,072, 101,056 and 84,928 → 105,536, 101,056, 96,768 and 81,344, without the copies 115,072, 110,208, 101,056 and 88,704.

**Tried and left out.**

- *The likeliest `miss` as the first guess*, 0.61. A chat's copies miss three times as often, and chats lost up to 0.9 % at two requests. With 2.0
  they lose nothing and the requests that change a file keep all but 0.9 %.
- *Learning `miss` by how long the match is*, six bins each on its own: 1.8 % more likelihood a run of tokens, nothing in tokens a round.
- *Copies that run into themselves*, for text that repeats with a short period: nothing on these requests.
- *A copy as its own round, today's rule, from three tokens on:* a chat's copies then displace the drafter's better chain.

**What would reverse it.** A served cell of chats that loses 1 % or more against `--ngram-draft-tokens 0`, twice, in the paired protocol.

## 174. A Qwen4 prompt leaves the MTP block its keys, and only the last token goes through it (24.12, whole prompts on an RTX 4060 Ti and an RTX 5090)

**Question.** With MTP on, a chunk of a Qwen4 prompt went through the whole MTP block: `eh_proj` over the four streams, two mixes, the sparse
attention and the experts, for every token of it. The next draft reads one column of that, the prompt's last. The others matter to the block
only as keys and values. Qwen 3.5 has long done it so (`TextContext::mtp_prefill_chunk`).

**Decision.** A chunk's tokens before the read one take `TextContext::qwen4_mtp_append`: `eh_proj`, the first mix, the key and value slices of
the attention's projection into the cache, the indexer's keys into its pools and tail. No queries, no attention, no experts, no second mix.
The prompt's last token then goes through the whole block in a call of one, as a decode step's does. A chunk that is not the prompt's last
has no such token. `ops::qwen4_qsa_index_prepare` takes a call without queries and leaves the pools alone.

**Measured.** Prompts with two MTP drafts, tokens a second, before -> now, chunks of 4096, runs in the order before, after, after, before:

| Prompt | 64 | 1024 | 4096 | 8192 |
|---|---:|---:|---:|---:|
| RTX 4060 Ti, UD-IQ2_XXS | 1266 -> 1298 | 4039 -> 4141 | 4802 -> 4942 | 4724 -> 4869 |
| RTX 5090, UD-IQ3_XXS | 3876 -> 3929 | 17 443 -> 17 816 | 20 691 -> 21 153 | 20 380 -> 20 849 |

The forecast, written before the code, was 2.3 % at 4096 tokens and nothing at 64. It took the block for 27 ms of a chunk and the keys for 8.
Against the same prompt without MTP the RTX 4060 Ti gives 37 ms and 12, the RTX 5090 6.6 and 2.3.

**Memory.** The workspace no longer holds the block's experts at a chunk's width. A start plans 0.5 GB less, and the context gets it: with
UD-IQ2_XXS a 16 GB board goes from 202 112 to 240 384 tokens, an RTX 4090 from 844 352 to 920 768.

**The answer.** The block only proposes, so no token of the answer hangs on it. In the exact mode the texts are the same. The drafts can
move: the keys of a prompt's tokens come from the same kernels as before, the last column from a call of one instead of a chunk's. On the
RTX 4060 Ti 64.0 % of the drafts were taken for 63.1 (256 tokens after 1024), on the RTX 5090 59.8 % both times. In conversations of three
turns on the RTX 4060 Ti the first token comes after 190 ms for 195 at one request, 2014 for 2049 at four, and the server is ready after 76 s
for 78 (two starts each, 75 to 80).

**Checked by** `ninferno_qwen4_qsa_test` (in every case the pools of a call without queries are the bytes of the whole call's) and
`ninferno_qwen4_exact_calls_test` (generation with MTP).

## 175. Where one request copies a long passage, a round verifies up to 63 copied tokens and runs no drafter (24.12, three models of the Qwen family and Gemma 4, servers on seven boards)

**Question.** [173](#173-copies-from-the-context-are-one-more-drafter-of-the-tree-behind-mtp-and-dflash2-2412-13407-rounds-recorded-on-two-models-servers-on-six-boards) lets a round verify 15 drafts where the copies of the context promise more than the drafter's depth. A file written again
with a new name in it repeats thousands of tokens, and the round still ends after the sixteenth. What does a wider one cost, and when does it pay?

**Measured first.** A verify of 64 columns without a drafter, over a round of the drafter's own, one request, from the rounds' own clocks:

| Board | Qwen3.8 27B, DFlash2, seven drafts | Qwen3.5 9B, MTP, three | Gemma 4 12B, assistant, five |
|---|---:|---:|---:|
| RTX 5090 | 12.9 → 24.1 ms (x1.87) | 4.8 → 9.4 (x1.97) | |
| RTX 4090 | 20.0 → 32.1 (x1.60) | | |
| RTX 4070 Ti SUPER | | 11.5 → 18.0 (x1.56) | 15.3 → 22.6 (x1.47) |
| RTX 4070 Ti | | 15.0 → 21.0 (x1.40) | 19.3 → 25.3 (x1.31) |
| RTX 5070 Ti (UD-IQ3_XXS) | 19.9 → 41.5 (x2.09) | | |
| RTX 3090 | 26.3 → 59.6 (x2.26) | | |
| RTX 3060 | | 21.8 → 50.3 (x2.31) | |

A round of 15 drafts beside the drafter costs 1.04 to 1.15 of the same. Mixtures of experts are dearer: Gemma 4 26B-A4B on an RTX 4090 1.44 and 2.58,
Qwen4 35B-A3B UD-IQ3_XXS on an RTX 3090 1.61 and 5.10. Behind DFlash2 the round after a copy alone waits half a millisecond more: the drafter's
context takes the 64 columns first.

**Decision.**

- *A second window of the copies*, up to 63 drafts, for one request at a time (`--ngram-draft-tokens`, now 63 at most and by default). It verifies the
  copy as a chain and runs no drafter; the window of 15 beside the drafter stays for copies that are shorter or less sure, and for two requests and more.
- *It is taken where the copy promises 2.5 times what the narrower round brings*, and 2.5 times five tokens at least:

      1 + (the copied tokens that hold, by 173's law) >= (1 + 1.5 T / 64) max(what 15 of them promise, 5), T the columns

  One number for every board and model: walked over the recorded rounds at the prices of eleven pairs of them, it is within 0.6 % of the best
  number of each one.
- *The features of all 64 columns* go to a DFlash2 drafter's context before its next pass, in a launch of their own.
- Not under a token mask or a depth the request names, as every copy round. Under `--activations exact` DFlash2 has no copies, as it has no side drafts;
  behind MTP they stay, and the text is the one without them (Qwen3.5 9B on an RTX 5070 Ti, eight rewritten files, 12,411 tokens, 8 of 8 equal for
  one request and for four at once).

**Measured, served.** Twenty requests to change a file of Python, greedy, one at a time, tokens a second from a request's first token to its last. 15 drafts at
most → 63:

| Board, model, drafter | a rename | docstrings | one function | a diff | an explanation |
|---|---:|---:|---:|---:|---:|
| RTX 5090, Qwen3.8 27B UD-Q4_K_S, DFlash2, seven drafts | 1,047 → 2,458 | 922 → 1,574 | 485 → 591 | 448 → 449 | 270 → 272 |
| the same board, Qwen3.5 9B Q4_K_M, MTP, three | 2,722 → 5,786 | 2,332 → 3,283 | 1,444 → 1,593 | 881 → 844 | 585 → 583 |
| RTX 4090, Qwen3.8 27B UD-Q4_K_S, DFlash2, seven | 717 → 1,829 | 627 → 1,125 | 281 → 317 | 298 → 294 | 178 → 178 |
| the same board, Gemma 4 26B-A4B UD-Q4_K_XL, assistant | 1,452 → 2,989 | 1,243 → 1,816 | 1,238 → 1,863 | 609 → 573 | 376 → 376 |
| RTX 5070 Ti, Qwen3.8 27B UD-IQ3_XXS, DFlash2, seven | 447 → 576 | 650 → 1,218 | 557 → 703 | 297 → 297 | 177 → 177 |
| the same board, Qwen3.5 9B, MTP, three | 1,577 → 2,825 | 1,280 → 1,935 | 782 → 874 | 481 → 484 | 306 → 306 |
| RTX 4070 Ti SUPER, Qwen3.5 9B, MTP, three | 1,219 → 2,380 | 1,018 → 1,572 | 613 → 694 | 363 → 358 | 234 → 235 |
| the same board, Gemma 4 12B Q4_K_M, assistant, five | 845 → 1,299 | 853 → 1,247 | 839 → 1,257 | 367 → 355 | 229 → 223 |
| RTX 4070 Ti, Qwen3.5 9B, MTP, three | 984 → 2,783 | 841 → 1,424 | 501 → 569 | 298 → 312 | 198 → 197 |
| the same board, Gemma 4 12B, assistant, five | 670 → 1,118 | 673 → 1,224 | 662 → 1,118 | 283 → 286 | 186 → 184 |
| RTX 3060, Qwen3.5 9B, MTP, three | 642 → 927 | 520 → 648 | 320 → 337 | 189 → 188 | 125 → 125 |
| RTX 3090, Qwen4 35B-A3B UD-IQ3_XXS, MTP, two | 950 → 1,133 | 820 → 741 | 451 → 439 | 392 → 386 | 249 → 250 |

(The runs of a cell are one binary, in the order 63, 15, 15, 63.) A round of 64 columns settles a near tie otherwise, so a third of the texts part
somewhere. Over the answers that are the same in both, the wide window gives a rename 1.2 to 2.6 times the speed, docstrings 1.4 to 2.1, one
function 1.05 to 1.7, a diff 0.98 to 1.07, an explanation 0.98 to 1.01. Only Qwen4 on an RTX 3090 loses on docstrings (0.88), its wide round being
five times its usual one: 476 tokens a second over the twenty requests either way.

Chats keep their speed ([173](#173-copies-from-the-context-are-one-more-drafter-of-the-tree-behind-mtp-and-dflash2-2412-13407-rounds-recorded-on-two-models-servers-on-six-boards)): their copies almost never promise 2.5 times what a round brings.

**Tried and left out.**

- *31 drafts instead, or as well.* Alone it is worse on the fast boards (Qwen3.8 27B on an RTX 5090 708 tokens a second against 773) and even on the RTX 3090
  and 3060; as a third window it is worth 0.4 % at most in the walk.
- *A rule by the price of the board's own round.* Under 0.5 % better than the one number, for a price measured at every start.
- *Copies that run into themselves* (text of a short period) and *a match counted past 32 tokens*: nothing, and under 1 %.

**What would reverse it.** A served cell of requests that copy that is slower than `--ngram-draft-tokens 15`, twice, in the paired protocol. A mixture of
experts whose wide round gets cheaper ([184](#184-a-verifys-expert-tiles-go-by-the-work-of-an-expert-not-by-the-calls-64-tokens-2412-a-layers-times-on-six-boards-servers-on-four)) gains more from this window, not less.

## 176. The wide tile begins under its preparation where each of the two has a CTA an SM, and only its first CTAs ask for their weights early (24 and 25.12, RTX 5090 and RTX 5070 Ti; requests of Gemma 4 12B, Qwen3.5 9B and Qwen3.8 27B)

**Question.** A call of the wide tile ([decision 135](#135-a-prompts-call-waits-for-its-weights-to-64-tokens-and-for-its-products-past-that-and-each-has-its-kernel-the-int8-ring-tile-and-a-tile-that-multiplies-in-fp16-from-registers-alone-2412-every-plan-of-440-calls-on-eight-boards-whole-prompts-on-eight-kl-divergence-on-three-boards)) is three kernels: the preparation of the activation, the tile, and a second kernel that adds the parts up where no CTA of the tile stores them. A prompt of 65 to 128 tokens is a few hundred such calls of 17 to 60 us each. How much of a call is not the products, and can the kernels overlap?

**Where a small call's time goes.** Stamps of the device's timer in the three kernels, Q4_K 4096x3840 with its weights from the DRAM. RTX 5090, 27 tokens, 17.0 us: the preparation 2.0, the gap to the tile's first instruction 0.8 to 1.1, from there to its first weights 1.3 to 1.8, the loop 4 to 8, the gap to the second kernel 1.0, its sums 2.1, its store 0.5 to 0.7. RTX 4090, 84 tokens, 34.1 us: 2.0, 1.1 to 2.1, 2 to 4, about 17, 1 to 2, 4.1, 2.0. So a third to a half of a small call is waiting: for the kernel before to end, and for the first weights.

**What was tried first**, RTX 5090, a cold call, us (the harness of decision 172, four runs a variant in alternating order, medians; a variant's runs lie within 0.5 us).
- *The tile launched under the preparation, every kernel with the split of an SM's memory the driver gives it.* Slower by 23 to 69 %: 27.2 → 33.8 (4096x3840, 84 tokens), 51.5 → 87.2 (15360x3840), 94.1 → 155.8 (3840x3840, 1 024 tokens). A kernel that begins on an SM before the one ahead has left it keeps that one's split, and the preparation's is all shared memory: the tile's eight warps find no L1 for the activation they read together. This is why the tile was launched behind the preparation.
- *One split for the three kernels* (`cudaFuncAttributePreferredSharedMemoryCarveout`), the tile under the preparation, its first two superblocks of weights asked of the L2 before it waits for the activation. With 12 % shared the loss is gone and the overlap pays on the short calls. With 20 % the calls of many rows lose it again (15360x3840 at 84 tokens 53.0 for 51.5), with 50 % every call is slower (27.4 → 30.1, 52.0 → 69.3).
- *The split alone, the tile still behind the preparation*: nothing on the RTX 5090 (one call of eight −3.0 %, the others within 0.7 %), and with the preparation left on the driver's split 5 % slower on the RTX 5070 Ti (2048x3840 at 84 tokens). The gain is the overlap, and the split is what allows it.

That first version went under the preparation at every width. It lost on the long passes (2048x3840 at 1 024 tokens +6.1 % and 4096x3840 +4.1 % on the RTX 5070 Ti) and on four short calls of the RTX 5090 (Q6_K 1024x4096 at 128 tokens +2.3 %). Two probes say why.

**The law of the split** (`tools/sm_split_probe.cu`; an RTX 5090 and an RTX 5070 Ti print the same table). CTAs of 256 threads an SM runs at once, six by its threads, by the shared memory of a CTA and the split asked for:

| shared bytes a CTA | the driver's split | 12 % shared | 20 % | 25 % | 33 % | 50 % | 100 % |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 048 | 6 | 6 | 6 | 6 | 6 | 6 | 6 |
| 5 000 | 6 | 2 | 5 | 5 | 6 | 6 | 6 |
| 9 216 (the tile) | 6 | 1 | 3 | 3 | 6 | 6 | 6 |
| 15 424 (the preparation of K 3840) | 6 | 1 | 1 | 1 | 3 | 3 | 6 |
| 24 640, 32 832 (K 8192) | 3 | 1 | 1 | 1 | 2, 1 | 2, 1 | 3 |
| 42 048, 49 216 (K 12288) | 2 | 1 | 1 | 1 | 1 | 1 | 2 |
| 58 432 and more (K 15360: 61 504) | 1 | 1 | 1 | 1 | 1 | 1 | 1 |

Under the 12 % the tile needs, an SM holds one CTA at a time, of the tile or of the preparation. Two consequences.

1. *A kernel of more CTAs than SMs runs in turns.* The preparation has a CTA for two tokens. 1 024 tokens of K 3840 were prepared in 18.4 us for 12.0 on the RTX 5070 Ti and in 9.9 for 8.3 on the RTX 5090; K 12288 in 48.5 for 38.5; K 15360, one CTA an SM under any split, the same. Of the plans of five calls timed both ways, those with a CTA of the tile an SM took 1.2 to 4.1 % less under the preparation on the RTX 5070 Ti and 3.4 to 6.7 % less on the RTX 5090 (the median plan of a call), and those with two CTAs an SM 0.8 to 1.1 % and 0.0 to 1.3 % more.
2. *A CTA of the tile does not begin on an SM while a CTA of the preparation holds it.* The probe's second table: a kernel with a CTA an SM, launched as a dependent of a kernel that has CTAs on some of the SMs, both at 12 %. Its CTAs that begin while the first kernel runs are as many as the SMs that kernel leaves free, and they are the first block numbers, in three launches of three at every size:

| the kernel ahead: CTAs of 15 424 or 61 504 bytes | SMs free | began under it | the others began, us after its first CTA ended | the early ones went on |
| ---: | ---: | --- | ---: | ---: |
| RTX 5070 Ti: 17 of 70 | 53 | 53, blocks 0 to 52 | 0.4 | 0.5 to 0.6 |
| 43 | 27 | 27, blocks 0 to 26 | 0.4 | 0.5 to 0.6 |
| 64 | 6 | 6, blocks 0 to 5 | 0.4 | 0.6 |
| 70 | 0 | none | 0.4 to 0.5 | |
| RTX 5090: 42 of 170 | 128 | 128, blocks 0 to 127 | 0.3 to 0.4 | 0.5 |
| 106 | 64 | 64, blocks 0 to 63 | 0.4 | 0.6 |
| 153 | 17 | 17, blocks 0 to 16 | 0.7 | 0.9 |
| 170 | 0 | none | 0.4 to 0.6 | |

   So the tile's first CTAs wait on the SMs the preparation has none on, and the others begin when its CTAs leave. Only the first have time for their weights. A CTA that asks for two superblocks and reads at once is the slower for it: master's launch with every CTA asking costs a call 3 to 12 % (RTX 5090: Q4_K 1024x4096 at 128 tokens +3.2 %, Q5_K 8192x4096 at 256 +5.0 %, Q6_K 1024x4096 +11.6 %, Q6_K 2048x3840 at 84 +12.2 %).

**Decision.** On a device that launches a kernel under the one before (`pdl::supported`, sm_90 and up), a pass whose preparation and whose tile each have a CTA an SM at most (`wide_begins_under`: tokens up to twice the SMs and the grid's CTAs up to the SMs) asks one split for its three kernels, 12 % shared (`wide::kCarveout`; a hint: the preparation of a long K gets the memory it needs), and launches the tile as a dependent of the preparation. Of that tile the first CTAs, as many as the SMs less the preparation's CTAs (`wide_early_ctas`, `WideGrid::early`), ask for the first two superblocks of their first piece (`wide::kAskedUnder`), a row a thread, before they wait. Every other pass launches as before with the driver's split, and below sm_90 nothing changes: the kernels compile to the same code.

**Single calls**, the 57 calls of Gemma 4 12B and Qwen3.5 9B at 84, 128 and 256 tokens and 12 of six matrices of the 27B file, each by the law's plan, against master's launch (mean and worst call):

| the calls the rule sends under the preparation | RTX 5090, 67 of 69 | RTX 5070 Ti, 44 of 69 |
| --- | ---: | ---: |
| the first CTAs ask (the decision) | −3.4 %, worst +0.9 % | −3.9 %, worst +2.0 % |
| every CTA asks | −2.7 %, worst +2.3 %, four calls slower by 1 % | −3.2 %, worst +1.6 % |
| no CTA asks | −2.0 %, worst +1.0 % | −2.9 %, worst +0.4 % |

By format on the RTX 5090 with the first CTAs asking: Q4_K −3.9 % (37 calls, worst −0.4), Q5_K −2.7 (6, +0.8), Q6_K −3.9 (12, −1.1; with every CTA asking −2.4 and +2.3), IQ4_XS −3.8, IQ3_S −1.5 (4, +0.9), IQ3_XXS −1.2 (6, +0.6). A model's pass of the calls: Gemma 4 12B −2.9 % at 84 tokens, −3.5 at 128, −1.7 at 256 on the RTX 5090 and −4.9, −0.8, behind at 256 on the RTX 5070 Ti; Qwen3.5 9B −2.6, −3.1, −3.1 and −3.3, −1.2, behind.

How many of the first CTAs should ask, one kernel on the RTX 5070 Ti (26 SMs free at 84 tokens): Q4_K 4096x3840 takes 34.8 us with all 70 asking, 34.1 with 13 to 26, 34.5 with 6; Q6_K 3840x15360 125.0 with all, 127.1 with 26, 127.5 with 6: a long K gains from late asks as well, 1.7 %, and the rule does not take that.

The one call slower by 1 %, Q4_K 3840x15360 at 128 tokens on the RTX 5070 Ti (115.5 → 117.8 us), is not the launch: the kernel with the asks compiled in takes 1.2 to 1.9 % longer there however many CTAs ask, and 0.0 to 0.4 % without them. The tile's kernels of 64 and 96 columns are at 255 registers with 128 to 496 bytes a thread in local memory, and a block that never runs moves single calls by −3.6 to +2.4 % (#1714).

**Behind another op's kernel.** In a model the preparation itself begins under the kernel before it, which has a split of its own. With a kernel of 96 KiB of shared memory on every SM launched before the call (the time includes it): 4096x3840 at 84 tokens 38.7 behind and 34.5 under, at 128 tokens 37.1 and 32.9, 3840x15360 68.2 and 65.8, 15360x3840 61.3 and 58.8; behind a kernel ten times longer 101.6 and 97.0, 100.1 and 95.4, 133.9 and 130.3, 125.7 and 122.3. The gain holds and is larger than on a free board.

**What it gives a request.** `--activations fast`, the server's own time of the prompt (`timings.prompt_ms`), ms, master 26aa844fb → the branch. RTX 5090: both servers up on the board in one hold, the same prompt asked of each in turn, twenty pairs a width in two rounds with the order of the starts swapped (in brackets the median of a round's pairs).

| RTX 5090, prompt tokens | Gemma 4 12B Q4_K_M | Qwen3.5 9B Q4_K_M | Qwen3.8 27B UD-IQ3_XXS |
| ---: | ---: | ---: | ---: |
| 27 (the ring tile: no change of code) | 6.61 → 6.59 (−0.5, −0.3 %) | 5.30 → 5.29 (−0.1, −0.2 %) | 17.07 → 17.09 (+0.1, 0.0 %) |
| 56 (the ring tile) | 7.42 → 7.41 (−0.2, −0.3 %) | 6.08 → 6.07 (−0.5, −0.5 %) | 17.31 → 17.33 (0.0, −0.1 %) |
| 84 | 13.02 → 12.54 (−3.7, −3.6 %) | 9.32 → 8.96 (−3.5, −4.0 %) | 30.79 → 30.26 (−1.7, −1.8 %) |
| 100 | 14.54 → 13.98 (−3.9, −3.7 %) | 11.03 → 10.67 (−3.4, −3.5 %) | 35.04 → 34.57 (−1.3, −1.4 %) |
| 128 | 14.64 → 14.12 (−3.7, −3.4 %) | 11.19 → 10.84 (−3.1, −3.2 %) | 35.45 → 35.22 (−0.8, −0.7 %) |
| 256 | 24.56 → 23.93 (−2.5, −2.6 %) | 17.71 → 17.35 (−2.0, −1.8 %) | 62.55 → 62.13 (−0.7, −0.6 %) |
| 340 | +0.2, −0.2 % | −0.2, −0.2 % | +0.1, +0.1 % |
| 512 | −0.6, −0.1 % | 0.0, −1.0 % | +0.1, +0.1 % |
| 1 024 | +0.2, +0.6 % | +0.1, −0.6 % | −0.5, −0.3 % |
| 2 048 | −0.1, −0.4 % | +0.1, −0.3 % | +0.1, 0.0 % |
| 4 096 | −0.4, −0.2 % | −0.2, −0.4 % | −0.1, −0.1 % |
| 8 000 | −0.4, −0.5 % | −0.3, −0.3 % | +0.1, +0.1 % |

RTX 5070 Ti: the 9B model (UD-Q4_K_XL) the same way; the board does not hold two servers of the 12B model, so there one server a hold in the order A B B A twice, twenty requests a width a hold (a server's holds within 0.9 % of each other).

| RTX 5070 Ti, prompt tokens | Gemma 4 12B Q4_K_M | Qwen3.5 9B UD-Q4_K_XL |
| ---: | ---: | ---: |
| 27, 56 (the ring tile) | −0.1 %, 0.0 % | −0.2 to +0.2 % |
| 84 | 21.49 → 21.25 (−1.1 %) | 15.69 → 15.37 (−2.3, −1.9 %) |
| 100 | 26.37 → 25.27 (−4.2 %) | 17.94 → 17.63 (−1.7, −1.7 %) |
| 128 | 26.70 → 25.58 (−4.2 %) | 18.20 → 17.96 (−1.3, −1.4 %) |
| 256 | 45.00 → 43.93 (−2.4 %) | 30.56 → 30.45 (−0.3, −0.3 %) |
| 512 | 86.21 → 84.24 (−2.3 %) | 0.0, 0.0 % |
| 1 024 | −0.5 % | +0.1, 0.0 % |
| 2 048 | −0.5 % | 0.0, 0.0 % |

No width is slower by 1 % on either board, and the widths of the ring tile, where no code changed, lie within 0.5 %: the method's own error. From the launch of a server to its answer to `/v1/models`, master and the branch: 3.95 and 3.88 s against 3.89 and 4.01 (12B, RTX 5090), 3.68 and 3.63 against 3.64 and 3.69 (9B), 5.16 against 5.08 (27B); 4.61 and 4.75 against 4.67 and 4.78 (12B, RTX 5070 Ti).

**What of it is the launch.** The totals above hold a second thing at 100 to 512 tokens of the Q4_K_M files: the tile's compiled code, which the block before its loop changed (#1714). The requests in two steps, master → a build of the head in which no pass begins under its preparation (the same kernels, master's launches) → the head, % of the prompt time:

| | 84 tokens | 100 | 128 | 256 | 512 |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX 5090, Gemma 4 12B: the kernel's code | −0.1, +0.1 | −1.8, −1.6 | −1.7, −1.5 | −1.3, −1.3 | −0.4, −0.1 |
| the launch | −3.6, −3.7 | −1.9, −1.8 | −1.9, −1.8 | −1.1, −1.4 | −0.2, +0.1 |
| RTX 5090, Qwen3.5 9B Q4_K_M: the kernel's code | +0.2, −0.3 | −1.2, −1.3 | −1.2, −1.2 | −0.6, −0.5 | −0.3, −0.7 |
| the launch | −3.7, −3.9 | −2.2, −2.3 | −2.3, −2.2 | −1.5, −1.5 | +0.1, −0.2 |
| RTX 5090, Qwen3.8 27B UD-IQ3_XXS: the kernel's code | −0.1, −0.1 | +0.1, 0.0 | +0.2, +0.1 | +0.1, −0.1 | −0.1, 0.0 |
| the launch | −1.6, −1.9 | −1.5, −1.4 | −0.8, −0.9 | −0.7, −0.7 | −0.2, −0.2 |
| RTX 5070 Ti, Gemma 4 12B: the kernel's code | +0.7 | −2.5 | −2.0 | −2.0 | −1.8 |
| the launch | −0.2 | −0.9 | −1.6 | +0.4 | +0.5 |
| RTX 5070 Ti, Qwen3.5 9B UD-Q4_K_XL: the kernel's code | +0.1, +0.7 | −0.3, −0.6 | −0.2, −0.4 | −0.1, −0.3 | +0.2, +0.1 |
| the launch | −1.7, −1.3 | −1.2, −1.6 | −0.7, −1.0 | −0.3, −0.1 | +0.3, 0.0 |

So the launch gives 0.7 to 3.8 % of a prompt of 84 to 256 tokens on the RTX 5090 and 0.2 to 1.6 % of one of 84 to 128 on the RTX 5070 Ti, and the kernel's code another 1.2 to 2.5 % of the Q4_K_M files from 100 tokens. The second is where the RTX 5070 Ti's 2.4 and 2.3 % at 256 and 512 tokens come from, with master's launches. The review timed the calls one by one there (head against master, the bytes equal in 126 cells of 126): the fused gate-and-up call of Q4_K, 30720x3840, is 7.7 % faster at 100 tokens, 6.7 at 128, 7.3 at 200, 6.7 at 256, 6.0 at 512 and the same at 84, 134 and 1 024; 24576x4096 gains 5.3 to 7.5 % at the same widths; single calls lose up to 3.0 % (3840x15360 at 256 tokens). That fused call has more CTAs than an RTX 5070 Ti has SMs at every width and stays behind its preparation, which is why the launch gives Gemma 4 12B least on that board. The lab harness times plain calls and did not see the fused one. The kernel's part is this build's and not the design's: a later change of the kernel may take it back.

**What is left of the question.** The preparation is still a launch of its own a call: 2 to 3 us that the tile's wait hides only in part. One preparation for the calls that read the same activation (q, k and v; gate and up) and a preparation inside the tile's first CTAs are not tried. A long K gains from asks of its late CTAs too (Q6_K 3840x15360: 1.7 % on the RTX 5070 Ti), which needs a rule by K. And the tile's local memory, which decides 5 to 8 % of a fused call (#1714).

## 177. Qwen4's FP32 mixes divide without the compiler's function call, and the wide one stages without a shuffle: both made it spill on RTX 30 and 40 (24.12, the mix's time on five boards, whole prompts and answers on four)

**Question.** On an RTX 3090 the FP32 kernels of a wide mix took 2603 us at 4096 tokens with a BF16 up projection, where the chain before
[decision 162](#162-a-qwen4-prompts-hyper-connection-mix-runs-on-int8-tiles-in-two-passes-one-arithmetic-at-every-width-2412-a-mixs-time-on-nine-boards-whole-prompts-of-a-real-qwen4-on-four) had taken 1669. The counters: the down kernel wrote 366 MB to memory, and 202 of them are its output.

**Why.** The compiler has two function calls of its own for sm_80 to sm_89: the slow path of a division, and a shuffle that it cannot prove
to be run by a whole warp. Neither is ever taken here. But a kernel that may take one has to keep whatever lives across it in the few
registers that a function preserves, and spills the rest. The wide down kernel had 48 such places (40 shuffles in its staging loop, 8
divisions in the sigmoid) and wrote 29 registers a thread to memory, some of them in every round of the loop.

**When a shuffle is a call.** Eighteen small kernels, compiled for sm_86, sm_89 and sm_120 both ways:

| A shuffle of a whole warp on sm_86 and sm_89 | relocatable object | whole program |
|---|---|---|
| outside loops, after a condition on the thread or an early exit | no | no |
| in a loop whose bounds are the same for every thread | call | no |
| after a division or a square root | call | no |
| in a loop or under a condition that depends on the warp's number | call | call |

For sm_120 it is never one. A division or a square root is one everywhere; `expf` is not.

**Decision.** The sigmoid takes the division's fast path alone: an approximate reciprocal and a Newton step, which rounds as the division does
for every x above -83; below that it gives 2^-120 where there was less. In the wide down kernel a warp stages a whole column. A lane takes
every fourth pair of 64 values and adds up alone what the shuffles added, in their order; the last two steps follow the barrier. The bytes
stay: the answers and the drafts taken are the same on three boards. A listing of the wide down kernel for Q8_0 now has no such call for 48 and
6 spilled registers for 29. The exchange that ends an up kernel stays a shuffle, and so do the sums of minima in a round's down kernels for
Q4_K and Q5_K, which no published quantization has there.

**Measured.** A mix, us, before -> now:

| | exact mode, 17 tokens | 150 | 1024 | 4096 | an answer's round of 1 | 3 | 8 | 16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 5070 Ti | 27.5 -> 26.9 | 95.0 -> 93.0 | 470 -> 447 | 1756 -> 1686 | 11.4 -> 10.8 | 13.6 -> 11.5 | 16.8 -> 13.7 | 33.8 -> 21.5 |
| RTX 3090 | 49.3 -> 44.9 | 118 -> 100 | 707 -> 630 | 2625 -> 2352 | 13.2 -> 12.7 | 15.5 -> 14.8 | 20.7 -> 19.2 | 23.6 -> 22.5 |
| RTX 3060 | 88.3 -> 78.9 | 288 -> 253 | 1687 -> 1488 | 6565 -> 5733 | 24.6 -> 23.3 | 30.1 -> 26.0 | 30.6 -> 29.6 | 34.6 -> 32.7 |
| RTX 4060 Ti | 52.0 -> 47.0 | 175 -> 164 | 959 -> 894 | 3745 -> 3440 | 22.9 -> 22.6 | 25.2 -> 23.8 | 27.4 -> 26.7 | 30.0 -> 29.2 |

For the RTX 3060 the forecast before the run was 13 % at 150 tokens, 11 at 1024 and 10 at 4096, 4 at a round of 3 and 7 at 8. It came to 12, 12 and
13, and to 14 and 3. (For the RTX 3090 and the RTX 4060 Ti none had been written.) An RTX 2080 Ti has other kernels, of which only the sigmoid
changed: a round of 3 to 32 tokens is 1 to 4 % shorter, a call of 8 to 150 tokens 4 to 6 %.

Whole prompts in the exact mode and answers in the default one, tokens a second:

| | exact, 64 | 1024 | 4096 | answer, no drafts | two MTP drafts |
|---|---:|---:|---:|---:|---:|
| RTX 3090, UD-IQ3_XXS | 1425 -> 1481 | 2885 -> 2919 | 3120 -> 3159 | 183.5 -> 184.7 | 233.2 -> 236.1 |
| RTX 4060 Ti, UD-IQ2_XXS | 932 -> 937 | 1981 -> 1980 | 2168 -> 2174 | 104.9 -> 105.3 | 117.0 -> 117.5 |
| RTX 3060, UD-IQ1_S, chunks of 128 | 578 -> 588 | 721 -> 727 (896) | | | 137.0 -> 139.1 |
| RTX 5070 Ti, UD-IQ2_XXS | 1726 -> 1731 | 3916 -> 3935 | 4361 -> 4401 | 245.5 -> 249.4 | 301.1 -> 308.4 |

Answers in the exact mode with two drafts: 237.2 -> 242.2 on the RTX 3090, 249.2 -> 255.5 on the RTX 5070 Ti.

The forecast from the mix's time gave the exact prompts 2 to 3 %. They gained 1 to 4 on the RTX 3090, 1 to 2 on the RTX 3060, 0.3 to 0.9 on the
RTX 5070 Ti and at most 0.6 on the RTX 4060 Ti; what takes the rest there is not known. Conversations of three turns on an RTX 4060 Ti:
123.3 -> 123.8 tokens a second at one request, 123.4 -> 124.2 at four, 108.2 -> 108.5 at eight, the same texts. The server is ready after 76 s
for 76, and the first token comes after 191 ms both times.

**The up kernel.** What an RTX 3090 still loses to the chain is this kernel's: 1.26 to 1.34 of the mix's 2.35 ms at 4096 tokens, where its
products alone would take 0.43 (a GeForce accumulates them in FP32 at half the rate of its tensor cores). A CTA loads and decodes the
weights of 64 channels, stages 32 columns, multiplies and ends. It has 128 registers for each of 512 threads, so an SM holds one, and nobody
multiplies while it loads: 13 of 48 warps are active, an instruction is issued in 17 % of the cycles, and the DRAM is 14 to 22 % busy. On an
RTX 3060 the DRAM is 53 to 73 % busy as well, because the weights, read again for every 32 columns, do not fit its 3 MB L2. Smaller CTAs and
fewer weights ahead made it 2.5 % shorter to 7 % longer there. So it is the order of the work that has to change, and that is decision 189.

**The other kernels.** The same scan over every kernel of the engine for sm_89 finds a call in a loop of 5967 of 18 886, and a register written to
memory in a loop of 1439. That looks like more than the mix, and is not. Time on an RTX 4060 Ti, a prompt of 4096 tokens and an answer of
192, in kernels with a call in a loop and in those with a spill in one:

| | prompt: calls | spills | answer: calls | spills |
|---|---:|---:|---:|---:|
| Qwen3.8-27B UD-IQ3_XXS | 5 % | 60 % | 13 % | 2 % |
| Muse Glimmer 30B UD-IQ3_XXS | 1 % | 78 % | 98 % | 9 % |
| Gemma 4 12B Q4_K_M | 3 % | 82 % | 90 % | 0 % |
| Gemma 4 26B UD-IQ3_XXS | 5 % | 60 % | 85 % | 20 % |
| Qwen3.6-35B UD-IQ3_XXS | 6 % | 61 % | 85 % | 19 % |
| gpt-oss-20b | 2 % | 7 % | 58 % | 1 % |
| Qwen4-35B UD-IQ2_XXS | 12 % | 39 % | 41 % | 17 % |

What they execute, by the counters:

| Kernel | its share of the time | loads and stores of spilled registers among its instructions |
|---|---|---:|
| wide prompt tile, IQ3_S | 19 % of Qwen3.8's prompt, 76 % of Glimmer's | 0.35 % (RTX 5070 Ti 1.7 %) |
| wide prompt tile, IQ3_XXS | 25 % of Qwen3.8's prompt | 0.66 % (0.76 %) |
| wide prompt tile, Q4_K and Q5_K | 9 % of Qwen4's prompt | 0.00 % |
| experts' prompt tile, IQ2_S | 33 % of Qwen3.6's prompt, 34 % of Gemma 26B's | 0.45 % |
| the head, Q6_K | 19 % of Gemma 26B's answer | 0.33 % |
| Qwen4's int8 mix, down | 6 % of its prompt | 0.00 to 0.35 % |
| this mix's wide down kernel, before -> now | the exact mode's prompts | 2.3 -> 1.1 % (RTX 3060) |

Their spills stand in the outer loops, once a chunk of K, and the calls are the way out of a shuffle or a barrier that no warp takes. What
decides is what the kernel executes, which a counter gives (`smsp__inst_executed_op_local_ld` and `_st`), and whether it waits for memory:
in this mix the 2.3 % were 150 of the 500 MB that a launch wrote, in a kernel that waits for the DRAM. In the wide tiles on an RTX 3060, whose
L2 has 3 MB, they are 50 to 130 MB a launch beside 1060 MB read from the L2, and the DRAM moves 270 to 300 MB in 3.1 to 3.8 ms, a quarter of
what it can. So there is no rule here for other kernels. The wide tile over Q8_0 (5 % of gpt-oss's prompt) was not counted.

## 184. A verify's expert tiles go by the work of an expert, not by the call's 64 tokens (24.12, a layer's times on six boards, servers on four)

**Question.** A round of 64 columns of a model with experts took much more than a round of 56. Qwen4 35B-A3B in UD-IQ2_XXS on an RTX 4070 Ti SUPER,
with a drafter of seven tokens: 25.4 ms for seven requests, 40.9 for eight, so that eight requests together were slower than four. One request that
copies a file it edits meets the same width: on an RTX 3090 its round of 64 columns lasted 49.5 ms, 5.1 times a plain one, and long copies paid
nothing over short ones. Why does the price jump there?

**Cause.** The plan of a layer took a call for a prompt from 64 tokens on, whatever its profile: `plan_for` chose the tiles of 64 slots an expert.
Such a tile reads the expert's weights once and multiplies its 64 columns whether they hold anything or not. A prompt of a thousand tokens fills
them. A verify of 64 tokens gives each of 256 experts two. In the trace of the round above the experts take 12.4 ms at 56 columns and 27.0 at 64,
and everything else grows as it did before; at 56 columns the gate/up stage already runs at the speed of the memory.

**Decision.** The profile says whether a call is a prompt's (`ScopedPrefillRoutes`), and outside it the tiles go by the work of an expert, in the
time of reading so many bytes a weight (`narrow_mean_slots`, moe_internal.h; `wide_call`, moe.cpp):

    the streaming tiles, eight slots each   (slots + 3.5) / 8 x max(b, 0.7)
    a wide tile, 64 slots                   1.05

`b` is what a weight of the layer takes, `slots` what an expert has on average (T × top_k / E). The first line counts the readings: one for each
eight slots. The second is the multiplication of 64 columns, whatever they hold. So a layer in Q4 streams to 8.5 slots, one in Q6_K to 6.7. Weights
heavier than 1.05 bytes (Q8) keep both tiles waiting for the memory, and the wide one reads them once: such a layer never streams from 64 tokens
on. Prompts keep their plans, and so do calls of up to 63 tokens.

**Measured, a layer.** moe_bench, graph replays after an L2 flush, 39 layers of 32 to 256 experts in 15 formats, 17 to 512 tokens, six boards from
the RTX 3060 to the 5090. The streaming tiles against the wide ones, %, best and worst board; bold where the rule takes the streaming ones:

| Layer | 64 tokens | 128 | 256 | 512 |
|---|---:|---:|---:|---:|
| Qwen 35B-A3B, IQ2_XXS | **−61 to −58** | **−48 to −43** | **−30 to −24** | +15 to +21 |
| Qwen 35B-A3B, IQ3_XXS | **−71 to −61** | **−66 to −56** | **−56 to −44** | −28 to −18 |
| Qwen 35B-A3B, Q4_K | **−65 to −32** | **−57 to −29** | **−38 to −18** | −6 to +7 |
| Qwen 35B-A3B, Q8 | −20 to −1 | −11 to 0 | −5 to +9 | +7 to +49 |
| Qwen 35B-A3B, NVFP4 | **−67 to −39** | **−65 to −40** | **−54 to −34** | −27 to −17 |
| Gemma 4 26B-A4B, Q4_K and Q4_0 | **−56 to −24** | **−37 to −15** | −10 to +8 | +45 to +81 |
| Gemma 4 26B-A4B's form, Q8 | −15 to +4 | −9 to +10 | | |
| 64 experts of 1024, Q5_K | **−38 to −14** | −10 to +27 | +47 to +121 | +93 to +161 |
| gpt-oss-20b, MXFP4 | **−32 to −9** | 0 to +55 | +62 to +166 | +127 to +242 |

- From 33 tokens on the time grows smoothly through 64 to 128: IQ2_XXS on an RTX 4090 takes 196, 227 and 258 us at 33, 48 and 63 tokens, 261, 307
  and 353 at 64, 96 and 128.
- None of the 1,074 calls of 64 tokens and more that the rule leaves on the streaming tiles is behind the wide ones.
- The fit (`tools/fits/moe/wide_slots.py`) asks for that first and for the least mean loss second. Five of the boards find the same pair from the
  others alone. The RTX 4060 Ti is the board that sets the limit: without it the pair would stream to 10.5 slots, where its gpt-oss loses 12.6 %.
- An RTX 2080 Ti, which the fit did not see: all 27 calls the rule moves are faster, by 37 to 82 %. The wide tile's 16-bit products are emulated
  there, so its streaming tiles lead far past the limit as well (Q4_K at 512 tokens, −49 %). A Quadro GV100 keeps its plans: Volta has tiles of its
  own from 17 tokens on.
- What the limit leaves: 318 calls of 8.5 to 16 slots would be faster on the streaming tiles, up to 57 % (Q4_K in A16 on an RTX 3090). The most of it
  lies with 16-bit activations, whose wide tile is the slower one: layers of 32 to 64 experts gain there to 25 slots. No served model has such a
  layer.

**Predicted first.** The first form was one number, eight slots. With Q8 experts it lost up to 8.7 %, on seven cells of 426. The form by bytes was
fitted on the same 1,386 rows and asked about 1,428 it had not seen, layers and widths next to its limits. The first half broke it in one place:
1.2 bytes in place of 1.05 left Q8 experts of Gemma's form on the streaming tiles, 3 to 5 % behind on the RTX 4090 and the 4060 Ti. The second half
held.

**Measured, served.** Tokens a second over all requests, old → new; the servers ran with the limit of eight slots, which gives every one of these
calls the same plan:

| Card, model, drafts a round | Four requests | Eight | A round of eight, ms |
|---|---:|---:|---:|
| RTX 4070 Ti SUPER, Qwen4 35B-A3B UD-IQ2_XXS, DFlash2, 7 | 405 → 405 | 367 → 484 | 41.3 → 31.2 |
| RTX 4090, Gemma 4 26B-A4B UD-Q4_K_XL, MTP, 7 | 798 → 797 | 1,042 → 1,155 | 23.3 → 20.9 |
| RTX 4060 Ti, Qwen3.6 35B-A3B UD-IQ3_XXS, DFlash, 7 | 304 → 304 | 265 → 358 | 76.8 → 55.3 |

One request that edits files on an RTX 3090, with copies of up to 63 tokens: 781 → 1,024 tokens a second. Start and first answer do not move
(29.2 s, 162 ms on the RTX 4070 Ti SUPER). A round of 64 columns was forecast at 26 to 27 ms for the first row, and came to 31.2. The trace of it:
experts 14.4 ms of 29.0, their gate/up at the speed of the memory; the rest holds more than the forecast had, first of all the output head in two
calls of 16-bit activations (2.5 ms, decision 186) and the recurrent layers' records (1.6).

**What stays.**

- A wide tile still multiplies empty columns where a prompt's experts have few slots, 17 to 512 tokens. That is the next change.
- R8 decodes a gate/up up to 2.5 slots an expert (136). For the codebook formats it stays ahead of the register MMA to about four, by 3 to 18 %
  at three; a verify of 96 to 128 tokens would gain it.
- `kR8Tokens`, 63 before, bounds the workspace of the R8 route and a route table's bands. It is 256 now and chooses nothing.

## 185. The kernel warm-up records its prompts instead of running them (24.12, starts of three models on three boards, a real-model test on seven)

**Question.** A kernel's code goes to the device at the kernel's first launch and stays, and so does the local memory behind the largest
stack frame. The plan must know both before it sizes the pool, so construction ran one request of every class of prompt widths, about 190
of them: 5 to 31 s of a first start. A record of what they left (#1484) let later starts skip them, and those starts had other faults: the
code was not loaded, so the first request waited for it, and the plan reserved bytes a file named. What does the warm-up need?

**Found.** It needs the names of the kernels, not their work. `cudaFuncGetAttributes` loads a kernel's code as its first launch does and
says its frame; both leave the same free memory. And the names come from the same host code that serves: put the stream under a capture,
send the request, read the graph's kernel nodes.

**Decision.** `core/kernel_recording.h`: a stretch of stream work captured, its kernels read, the graph thrown away without an instance.

- *The probe Program* runs one request of one token with its decode round, for real, so that the decode kernels' modules lie before the
  served Program's buffers (#1299: 3.5 % of a round on the RTX 5070 Ti otherwise). Then a request of every class of widths passes the
  same path, and its prefill is recorded. The stack limit is raised to the largest frame found.
- *What cannot be recorded throws*: CUDA refuses a wait for the stream and a graph's launch under a capture, and a node of an unknown kind
  is an error here. A wait whose error the caller drops still fails the recording's end.
- *Code that asks whether its stream is captured* could choose other kernels for a recording than for a call. There are six such files, each
  listed with what a recording meets there; an audit fails when the list and the source differ. Two of them ask
  `KernelRecording::on`: a staged MoE call prestages the next layer's experts as an eager one does, and the duel's recorder passes by.
- *No record and no zero expert.* The file of an earlier start (`warmup_cache.{h,cpp}`), its key and `NINFERNO_WARMUP_CACHE` are gone. So is
  the expert of zeros that offloaded layers read while the requests ran: a recorded copy moves nothing.
- *The plan* keeps what the card's kernels take, without a file: 64 MiB of code and the driver's stack. The stack is the law of ten
  boards: the driver takes the largest frame x every thread the card can hold when the limit is set (SMs x 1536; Volta 2048, Turing 1024),
  to 2 MiB. The frame is 512 bytes (the plans' kernels ask for 48 to 496), and on Turing 128, or 336 where experts are routed: 22 MiB on an
  RTX 3060, 52 on a 5070 Ti, 62 on a 3090, 80 on a GV100, 96 on a 4090, 128 on a 5090, 9 or 22 on a 2080 Ti. The code is the largest
  seen, 58 MiB for the 27B on an RTX 4090; 18 for it on a 5090, 6 to 36 for smaller models. So #304's rule, that boards of one memory and
  generation plan alike, now reads: but for the stack of their SMs. `tools/audit/plan_frames.sh` reads the limit starts end at.
- *The rung is chosen again, once, when everything is measured.* The allowances are bounds, and what they keep too much was lost: the check
  after the warm-up could only go down. Now the first check with the rung's own graphs measured starts from the highest rung of the same
  prefill chunk, whose widths the warm-up covered. A longer context gets graphs of its own (0.1 to 0.4 s on an RTX 2080 Ti), and from there
  the plan only goes down. `selected_rung` stays the rung before it, which `--plan` names.
- *The last rung keeps nothing back.* A plan that fits nothing else is taken on its held bytes (`warm_up`), and its check does not subtract
  the allowance's rest: an explicit 246,784 tokens of the 9B on an RTX 2080 Ti with 224 MiB held by others would be refused otherwise.
- *The first probe's graphs count once.* The driver keeps their memory for the rung's own graphs. The check after the warm-up counted it
  in what the warm-up kept and again in the rung's graph allowance, which moved plans down for nothing.
- *Two Engines that start at once* record in turn, by a mutex.

**Measured.** Seconds from launch to ready, before / after, the caches empty before the first start:

| Board | Model | first start | second | third |
|---|---|---:|---:|---:|
| RTX 4090 | Qwen3.8 27B UD-Q4_K_S | 29.9 / 13.5 | 28.7 / 12.6 | 11.7 / 12.3 |
| RTX 4090 | Qwen3.5 9B Q4_K_M | 15.0 / 10.2 | 13.1 / 8.3 | 8.1 / 8.3 |
| RTX 5070 Ti | Qwen3.8 27B UD-IQ3_XXS | 39.4 / 10.8 | 38.5 / 9.8 | 9.4 / 9.8 |
| RTX 4070 Ti SUPER | Qwen3.8 27B UD-IQ3_XXS | 54.5 / 23.4 | 52.8 / 21.6 | 21.3 / 21.6 |
| RTX 4070 Ti SUPER | Qwen3.5 9B Q4_K_M | 23.8 / 15.4 | 22.7 / 14.2 | 14.0 / 14.2 |
| RTX 4070 Ti SUPER | Gemma 4 12B Q4_K_M | 30.8 / 18.7 | 28.0 / 16.2 | 15.6 / 16.2 |

The recording takes 2 to 3 ms a width. Of a third start's 4.0 s of warm-up with the 27B on the RTX 4090, 0.5 are the recording, 1.0 the
probe Program, 2.1 the pin of the Host tier (183) and 0.3 the graphs at the rung's context.

- *The first request* no longer loads code. Its first token on a third start, before / after: 103 / 77 ms (RTX 4090, 27B), 69 / 22 (9B),
  137 / 118 (RTX 4070 Ti SUPER, 27B), 46 / 39 (Gemma 12B).
- *Memory.* The plans of master and of this change were compared for 272 configurations of ten boards (six to eight models each, 1 to 8
  requests), and both servers started wherever they differ (43). 34 starts hold more tokens (Gemma 4 26B-A4B with eight requests on the RTX 3060 18,624 -> 65,536,
  gpt-oss 20B with eight on the RTX 4060 Ti 8,192 -> 131,072), 7 the same, and 2 fewer a request, both on the RTX 5070 Ti: gpt-oss 20B with
  four requests keeps four contexts of 16,384 where it kept 3.2 of 24,576, and Qwen3.8 27B UD-IQ4_XS with eight keeps its MTP drafter
  (8,192 tokens, 145 tok/s for one request and 610 for eight, against 37,312 plain tokens at 56 and 361).
  The real-model test then sends all 192 widths with their rounds, and none takes a byte: Qwen3.8 27B, Qwen3.5 9B, Gemma 4 12B, 26B-A4B (its
  experts on the GPU and in host memory), 31B and E4B, Qwen4 35B-A3B, Muse Glimmer 1.5 with DFlash 2, gpt-oss 20B and Nemotron 3.5 with their
  drafters, on nine boards. Nor does a serving load: 15,540 MiB before and after 29 stages of 1 to 8 requests of the 27B with DFlash 2 on the
  RTX 5070 Ti; and on an RTX 2080 Ti a prompt of nearly the whole context, log probabilities, JSON by a schema, penalties, tools and eight
  requests at once leave the 38 to 150 MiB that were free.
- *The frames of the plans' kernels on an RTX 2080 Ti*, in bytes, and the limit the start ends at (steps of 16):

  | Model | limit | largest frame |
  |---|---:|---|
  | Qwen3.5 9B Q4_K_M, every KV format, plain, MTP and DFlash | 112 | 104, `gdn_norm_gating_split_k_kernel`; 104, `int8_kv_grouped_mma_kernel` under exact |
  | the same in NVFP4, AWQ, Q6_K, UD-IQ2_M; Q8_0 | 112; 80 | 104, the format's tile |
  | Qwen3.8 27B UD-IQ2_XXS | 112 | 104, `mul_mat_q` of the IQ2 grid |
  | Gemma 4 12B Q4_K_M; E4B | 128; 64 | 120, `gemma4_kv_copy_kernel` |
  | Gemma 4 26B-A4B UD-IQ2_XXS, experts in host memory; on the card | 128; 320 | 120, the same; the experts' tile |
  | Qwen3.6 35B-A3B UD-IQ1_M; UD-IQ2_XXS | 304; 336 | 304, `int8_kv_grouped_mma_kernel`; 336, `moe_gemm_kernel` of the IQ2 grid |

- *Not measured.* Qwen4 on an RTX 20: its sparse attention over one-byte keys is compiled there with frames of 2 KiB, so a start would
  measure 136 MiB of stack where the plan has 22 and take a lower rung. Qwen3.8-Flash-Next UD-IQ3_XXS on a Quadro GV100 asks for 656 bytes
  where the plan has 512: 22 MiB more.

**Tried and left out.**

- *Writing the old record in the background* after the server is ready: it saves nothing now, and a third start would again have its code to
  load.
- *Recording the decode round too*: its kernels are loaded by the round that runs, and that round must run (#1299).
- *Loading everything eagerly* (`CUDA_MODULE_LOADING=EAGER`): the code of every format and width, not the plan's. It took as long as the
  requests.

## 188. An automatic start does not give up its drafter for a longer own context (24.12, plans of ten boards, servers on three)

**Question.** Qwen3.8 27B UD-IQ3_XXS on an RTX 5070 Ti, four or eight requests, nothing named by the user: the server decodes without a drafter, 239 tokens
a second in all where the same start with `--max-context 16384` serves MTP at 424. Why does it matter whether the context is named?

**Cause.** Two things, each enough on some boards.

- *The choice settled on the longest step anything holds.* An automatic start tries 32K, 16K and 8K tokens of every stream's own (Auto's steps). It took
  the first step ANY candidate holds and weighed the candidates that hold it. Plain decode needs no memory for a drafter, so on 16 GB it holds 32K where no
  drafter does, and is then the only one weighed. The step was meant to rank contexts, and it decided about speculation.
- *A published profile knows one depth.* The registry keeps the choices of a tune, not its measurements. Where the load table takes a shallower depth for
  several streams, the plan looked for that depth's measured gain, found none and counted 1: a drafter that gains nothing. On an RTX 4090 the 27B's
  DFlash2 ("2:7,7:5") weighed as plain decode at eight streams, on an RTX 5090 it lost to MTP.

**Decision.**

- A start goes past a step that plain decode holds alone to the first shorter one a drafter holds, and serves the drafter from there if it beats plain
  decode there; else it returns to the longest step. The reason it gives names both: "every stream holds 16384 tokens beside the drafter (32768 only
  without one)".
- What it may cost is bounded. The streams share the pool, and the pool is what one long request can take: a start does not go down for a drafter that
  leaves neither 64K tokens there nor half of what plain decode has (`kDrafterKeepsRequest`). An RTX 4060 with the 9B at four requests would have had 38,912
  tokens of 169,920; it takes the narrower KV codec and keeps 71,424.
- Where no drafter has that room on any step, the walk is taken once more with the drafters at prefill chunks of 512, 256 and 128 tokens
  (`kNarrowChunks`): their working memory is smaller, and the worth prices the slower prompts. Measured on an RTX 5070 Ti with the 27B UD-IQ3_XXS a
  prompt of 6,017 tokens is read 3.6, 7.4 and 15.2 % slower there; the plan says 3.0, 3.5 and 6.1. The error weighs 0.1 s of the 5.2 of the request mix. One request beside the 27B UD-IQ4_XS on 16 GB: MTP at a chunk
  of 1,024 leaves 16,384 to 21,184 tokens, a third of plain decode's 48,384; at 512 it leaves 26,368 to 27,520 and is served.
- A pool the user pinned (`--kv-capacity`) is the streams' whatever context each takes, so there is no step to go down to: the worth is between the
  candidates whose plan fits beside it. Before, the own contexts were probed as if the pool were automatic, and the start could take a candidate that does
  not fit beside the pinned one. Where only survival rungs fit, plain decode is taken on its own (`Task::pool_pinned`): nothing smaller can be fitted after
  the choice, so a start without one is refused. Of 81 pinned pools (three models, one, four and eight requests) 71 come up, 40 did.
- A context the user asks for is held as before.
- The rule that picks a quantization still compares its rows by the longest step each holds (`Task::first_step`): a smaller file never wins for the
  drafter's sake. The file it picks is planned at the start's own choice.
- The gain at a shallower depth comes from the profile's own (`spec::priced_gain`): the tokens a round at that depth, by the acceptance the published
  tokens a round imply, at the two depths' round prices. The load table reads the same function, so tables of published profiles move too: the 27B
  UD-IQ3_XXS behind DFlash2 drafts five tokens from seven requests on on an RTX 4090 (2:7 before), four from six on an RTX 5090. Measured there with the
  UD-Q4_K_S at eight requests: 1,008 tokens a second at depth 7, 1,065 at 5, 1,088 at 3.
- *A load table leaves the depth of the count before only for a lead of more than 1 %* (`spec::kDepthTie`). Each count ranked every depth on its
  own, and half a percent decided: the 27B UD-IQ3_XXS behind DFlash2 on an RTX 3090 would have drafted three tokens a request at four requests, two at
  five, three at six. Measured there, depth 3 is the faster at four, five, six and eight, by 8.7, 2.2, 6.1 and 0.3 %. The price of a round is right
  within a percent until the deeper draft opens one more tile: 15 columns against 20 are 17 % apart by the price and 11 % measured, 24 against 32
  17 and 12. Every further depth also costs a start its graphs and their memory.

**What moves.** Plans of all-automatic starts on ten boards of 8 to 32 GB at 1, 2, 4 and 8 requests. From 23 converted files (1,120 plans) 21 go
from plain decode to a drafter, at 1.4 to 3.7 times the tokens a second of a request by the plan; 50 show another speed for the same start, 6 keep the
drafter and divide the memory in another way (the largest change is 8 % fewer tokens); none loses its drafter. From 13 files by name on a machine that has converted nothing (468 plans) 18
go from plain decode to a drafter. They are the 27B at four and eight requests on 16 GB and at eight on 12 GB and on an RTX 4090 with the UD-Q4_K_S, at one and two
with the UD-IQ4_XS on 16 GB, the Qwen3.6 35B at four and eight on 16 GB, the 9B at four on an RTX 4060 and at four and eight on an RTX 4070 Ti. Thirteen of
the 468 still decode plainly: eleven have no room for a drafter at any chunk, two (Muse-Glimmer 1.5 on an RTX 4090) are a tie the start resolves once it reads the
converted file.

**Measured, served.** Servers started with nothing but the model, the quantization and the number of requests, in the order old, new, new, old. Chats: 256
tokens an answer, 20 a request place. Long: prompts of 4,600 tokens, answers of 256.

| Board, model, requests | chats, tok/s in all | long, tok/s | long, seconds a request | tokens of the pool |
|---|---:|---:|---:|---:|
| RTX 4090, 27B UD-Q4_K_S, 8 | 415 → 725 | 142 → 159 | 14.0 → 12.6 | 311,680 → 177,472 |
| RTX 4070 Ti SUPER, 27B UD-IQ3_XXS, 4 | 192 → 370 | 70.5 → 80.5 | 14.4 → 12.6 | 149,248 → 105,536 |
| the same, 8 | 340 → 550 | 83.6 → 90.3 | 24.1 → 22.0 | 177,472 → 92,672 |
| RTX 5070 Ti, 27B UD-IQ3_XXS, 4 | 239 → 424 | 79.6 → 89.3 | 12.8 → 11.2 | 149,248 → 105,536 |
| the same, 8 | 431 → 641 | 93.4 → 97.8 | 21.6 → 20.5 | 177,472 → 92,672 |
| RTX 4070 Ti SUPER, Qwen3.6 35B UD-IQ3_XXS, 4 | 567 → 709 | 306 → 313 | 3.4 → 3.2 | 211,072 → 115,072 |
| the same, 8 | 815 → 998 | 368 → 339 | 5.5 → 5.7 | 193,536 → 101,056 |
| RTX 4060 Ti, Qwen3.6 35B UD-IQ3_XXS behind DFlash, 8 | 417 → 469 | 171 → 157 | 11.8 → 12.5 | 311,680 → 142,912 |
| RTX 5070 Ti, Qwen3.8 27B UD-IQ4_XS, 1 | 56 → 138 | 40 → 61 | 6.4 → 4.2 | 60,096 → 42,432 |
| the same, 2 | 106 → 233 | 60 → 78 | 8.6 → 6.6 | 57,536 → 35,712 |

A first token after a long prompt to the 27B comes as before for the same place in the queue (2.1, 4.3, 6.5 and 8.8 s for the four of an RTX 5070 Ti):
the prompt is read at 2.22k tokens a second against 2.23k. With eight long prompts to the 35B every place waits longer: 0.41 → 0.46 s the first, 3.4 →
4.4 s the last.

**What it costs.** Eight long prompts with short answers to a mixture of experts: there is no room for the wider prefill chunk beside the drafter, and a
request of 4,600 tokens in and 256 out takes 5 to 6 % longer. Then the longest request. Where a drafter now serves, one request alone can take fewer tokens than before, 39 % of them at the least. A server for longer
texts names the context: `--max-context`.

**Tried and left**, on the 440 table cells of the stands' sweeps (`ninferno_spec_joint_exam_test`), the mean regret of the depth a table runs: 1.73 % by the
least gain of the groups a server decodes (as before), 1.69 with the table's depth kept for a lead of up to 1 % (the rule), 1.77 for 2 %, 2.09 for 3 %, 1.70
where the depth of one request is kept too; 1.87 by the
mean gain of the groups, 1.68 to 1.72 by the mean where the least gains are within 1 to 3 %, which made Qwen4 35B on an RTX 3090 4 % slower at six requests.
Pricing the whole round on the analyzer's curves in place of the weights' bytes brings the price closer (9.7 → 7.8 % on 544 rounds) and chooses no better
(0.40 → 0.45 %).

**Not solved here.** The profile of the RTX 5070 Ti is of 7 December and names MTP; DFlash2 is 20 % faster there today. A new tune of every
board follows once the round's changes of this train are in. A plan made before the first conversion of a file has no price of the round for a model
without a measured pair in the registry; the start that follows reads it from the converted file.

## 189. A wide call's up projection keeps its weights and lets the columns pass (25.12, the kernel on five boards, the mix on seven, whole prompts of the exact mode on two)

**Question.** In the exact mode a Qwen4 prompt's mix runs in FP32. On an RTX 3090 its up kernel took 1.26 to 1.34 of the mix's 2.35 ms at 4096
tokens ([decision 177](#177-qwen4s-fp32-mixes-divide-without-the-compilers-function-call-and-the-wide-one-stages-without-a-shuffle-both-made-it-spill-on-rtx-30-and-40-2412-the-mixs-time-on-five-boards-whole-prompts-and-answers-on-four)), and the products alone take 0.43: m16n8k16 of BF16 accumulated in FP32 goes at 254 multiply-adds a clock and
SM on RTX 30 and 40, half of the tensor cores' rate (measured on an RTX 3060 and an RTX 4070 Ti).

**Why.** A CTA loaded and decoded the weights of 64 channels, staged 32 columns, multiplied and ended. One fits an SM, so nobody multiplied
while it loaded. A call of 4096 tokens did that 4096 times.

**Decision.** `up_wide_kernel`: a CTA an SM, which has the weights of its 64 channels decoded in registers and takes units of 16 columns one
after another. The next unit's columns are loaded and staged in a second buffer while this one is multiplied. The CTAs share the units of the
call evenly, in one row: channels by columns. So each reads its weights once or twice in a call, no SM waits for another, and a call of 17
columns and one of 4096 have the same kernel. The products, their order and the sums are `up_mma_kernel`'s, and so are the bytes. It replaces
both cuts of that kernel for wide calls, 16 warps a CTA and 4.

**What it took**, each found by a run that was slower without it (RTX 4070 Ti, Q8_0, 4096 tokens, us):
- The residual goes through shared memory too. Loaded by the lanes that need it, a tile ahead, it arrived late: 688 -> 554.
- What a warp does beside its products, the outputs of the unit before, the first tile's gates, the next unit's columns, falls into other
  quarters of the unit for each of the four warps on a register file: the others keep its tensor core busy. 554 -> 530.
- No register is spilled. 512 threads have 128 each, and 64 of them are weights. Scales and mins wait in shared memory, and there is no
  `__syncwarp`: for sm_80 to sm_89 it is a function call, and everything that lived across it was spilled. 625 with one, 497 without.

**Shares.** An even share over the SMs gives the busiest CTA the fewest units, and units of two groups of channels, whose weights it loads one
after another. On an RTX 4060 Ti (34 SMs) a call of 17 to 32 columns was 11 to 13 % slower than before with it. Now a CTA stays with its
channels where the busiest one gets no unit more by that: 32 CTAs there, 60 or 32 on an RTX 4070 Ti, two or four a group on larger boards.

**One tile on 32 to 63 SMs keeps the older kernel** (`up_in_a_tile`). A board with an SM a group but not two gives a CTA of the new kernel two
units, and that CTA waits for all its weights before the first product. The older one multiplies while they arrive. On the RTX 4060 Ti the new kernel took
50.0 to 53.6 us at 17 to 32 columns with Q8_0 against 46.9 to 50.8; with this rule 46.2 to 50.8.

**The kernel explains the whole.** 83 times 0.66 ms is 4.3 % of the 1.28 s that an RTX 3090 took for 4096 exact tokens, 83 times 0.48 ms 2.1 %
of an RTX 4060 Ti's 1.87 s. Whole prompts gained 4.1 and 2.3 %.

**Measured.** The up kernel alone, us, before -> now (the better of the two older cuts):

| up kernel, 4096 columns | Q8_0 | BF16 |
|---|---:|---:|
| RTX 5090 | 358 -> 186 | 414 -> 203 |
| RTX 3090 | 1255 -> 593 | 1307 -> 585 |
| RTX 4070 Ti | 852 -> 498 | 927 -> 532 |
| RTX 4060 Ti | 1346 -> 865 | 1411 -> 921 |
| RTX 3060 | 2503 -> 1583 | 2666 -> 1656 |

One mix of the exact mode, us, before -> now, by its columns:

| up in Q8_0 | 17 | 24 | 32 | 40 | 64 | 128 | 4096 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 5090 | 23.0 -> 18.0 | 24.7 -> 21.0 | 23.7 -> 20.9 | 29.4 -> 21.2 | 31.0 -> 23.7 | 47.6 -> 40.9 | 834 -> 595 |
| RTX 5070 Ti | 26.7 -> 21.1 | 28.4 -> 24.1 | 29.8 -> 24.9 | 42.9 -> 39.2 | 47.7 -> 40.1 | 63.5 -> 50.5 | 1678 -> 1345 |
| RTX 4090 | 27.1 -> 25.8 | 28.1 -> 28.5 | 27.6 -> 29.0 | 35.5 -> 31.1 | 38.2 -> 35.0 | 53.9 -> 50.8 | 1114 -> 910 |
| RTX 4070 Ti SUPER | 30.9 -> 28.4 | 32.5 -> 31.4 | 31.9 -> 32.1 | 49.5 -> 48.3 | 52.9 -> 50.1 | 72.5 -> 61.9 | 1834 -> 1597 |
| RTX 4070 Ti | 41.8 -> 39.4 | 44.8 -> 44.0 | 46.1 -> 45.8 | 53.8 -> 52.0 | 60.0 -> 57.6 | 106 -> 97.5 | 2051 -> 1832 |
| RTX 4060 Ti | 46.9 -> 46.2 | 50.2 -> 49.7 | 50.8 -> 50.8 | 62.6 -> 58.3 | 67.8 -> 65.5 | 124 -> 117 | 3436 -> 3070 |
| RTX 3060 | 75.5 -> 74.0 | 79.8 -> 78.2 | 81.9 -> 80.5 | 125 -> 114 | 144 -> 133 | 230 -> 209 | 5694 -> 5078 |

| up in Q4_K | 17 | 24 | 32 | 40 | 64 | 128 | 4096 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 5090 | 24.0 -> 18.5 | 25.3 -> 21.4 | 24.1 -> 21.3 | 29.8 -> 21.7 | 30.4 -> 23.9 | 47.9 -> 40.8 | 848 -> 605 |
| RTX 5070 Ti | 26.1 -> 21.2 | 27.8 -> 24.3 | 28.7 -> 25.3 | 43.4 -> 39.0 | 46.8 -> 39.1 | 63.0 -> 50.4 | 1666 -> 1361 |
| RTX 4090 | 25.9 -> 23.6 | 27.6 -> 26.2 | 26.8 -> 26.6 | 35.0 -> 28.2 | 36.6 -> 31.4 | 54.6 -> 47.9 | 1192 -> 924 |
| RTX 4070 Ti SUPER | 29.9 -> 25.6 | 31.3 -> 28.5 | 31.4 -> 29.1 | 49.3 -> 45.6 | 53.1 -> 47.0 | 75.5 -> 59.4 | 1971 -> 1629 |
| RTX 4070 Ti | 41.4 -> 39.6 | 44.5 -> 44.1 | 45.5 -> 46.3 | 55.9 -> 48.0 | 62.2 -> 53.9 | 111 -> 94.1 | 2247 -> 1862 |
| RTX 4060 Ti | 46.1 -> 45.2 | 49.2 -> 48.7 | 49.9 -> 49.9 | 63.0 -> 54.4 | 68.1 -> 62.0 | 129 -> 114 | 3588 -> 3134 |
| RTX 3060 | 78.6 -> 69.7 | 82.3 -> 73.4 | 85.7 -> 75.2 | 130 -> 108 | 150 -> 128 | 245 -> 206 | 6294 -> 5197 |

Of 165 shapes with Q8_0, Q4_K and BF16 154 are faster. An RTX 4090 loses 0.4 and 1.4 us at 24 and 32 columns with Q8_0.
It has four SMs a group, and the older cut gave each a quarter of the weights and half of the products of a CTA of the new kernel, which leaves half
of the SMs idle there. Tried and not taken: a CTA for every 8 columns of the call where the SMs hold them all (up to 32 columns on that board, 40 on an
RTX 5090). 24 columns came out 3 % faster than before, 32 stayed 4 % slower: 128 CTAs each read the weights of their 64 channels, 8.4 MB from the L2
for 2.1. On the RTX 5090 Q8_0 stayed as it was, Q4_K gained up to 5 %, BF16 lost 4 to 10 %.

Whole prompts of the exact mode, INT8 keys, chunks of 4096, tokens a second, the order before, after, after, before:

| Prompt | 64 | 1024 | 4096 |
|---|---:|---:|---:|
| RTX 3090, UD-IQ3_XXS | 1496 -> 1532 | 2956 -> 3068 | 3202 -> 3333 |
| RTX 4060 Ti, UD-IQ2_XXS | 902 -> 934 | 1991 -> 2029 | 2194 -> 2244 |

## 191. A Qwen4 round of 64 columns costs 3.3 usual ones, and the step after it half of what it did (24.12, kernels of real rounds on an RTX 3090, the step's time on five boards)

**Question.** A copy out of the context makes a round of one request up to 64 columns wide ([decision 160](#160-a-verifys-gated-deltanet-layer-past-its-projection-is-one-launch-2412-byte-tests-on-five-architectures-the-calls-time-on-four-boards-servers-of-two-models-on-seven)). Of Qwen4 35B-A3B UD-IQ3_XXS on
an RTX 3090 such a round took 49.1 ms and a usual one, of four columns, 10.4 (nsys over a server that answers renames in a file). By their
bytes a wide round is worth 16 ms: 14.2 GB of experts, of which 64 tokens touch about four fifths, at the board's rate. The aim was 2.5 usual
rounds.

**Where it stands.** The seventh batch took it to 31.7 ms, 3.3 usual rounds of 9.5: the experts of 64 tokens
([decision 184](#184-a-verifys-expert-tiles-go-by-the-work-of-an-expert-not-by-the-calls-64-tokens-2412-a-layers-times-on-six-boards-servers-on-four)), one kernel for the recurrent layer's convolution, record and recurrence (decision 180), the row attention at
every width ([decision 163](#163-over-int8-keys-a-qwen4-prompts-row-has-its-attention-kernel-by-its-place-in-the-context-not-by-the-call-that-carries-it-2412-the-kernels-times-on-eight-boards-whole-prompts-on-an-rtx-5090-an-rtx-4090-and-an-rtx-4060-ti-a-real-qwen4s-bytes)). The aim is now 3.0. Of the 31.7 ms:

| Kernels | ms |
|---|---:|
| the experts of 41 layers | 16.8 |
| the other Q8_0 and Q6_K matrices | 3.6 |
| the hyper-connection mixes, in the chain of five kernels | 3.2 |
| the recurrent layers (30 of 65 us) | 2.0 |
| the head, over 64 columns and over one | 1.9 |
| the sparse attention (10 of 120 us) | 1.2 |
| routes: the router, their choice, the rounding for int8 | 1.8 |
| sampling | 0.75 |

and 1.0 ms between two such rounds, 0.79 of it one kernel, the fold.

**What the fold does.** A verify call does not know which of its columns will stay. It runs the recurrent layers from a copy of the state and
leaves of each column the key, the value and the two gates, 12 KB a layer; when the drafts are judged, one launch runs the accepted columns
again, all layers at once, over the states themselves. The records hold what the fold reads and nothing else: 23.5 MB for 64 columns, 1 % of
the round. The fold replays every accepted column, since each changes the state.

**The fold's change.** A CTA has sixteen rows of a head's state of 128 by 128. It read a column's key, value and gates when it came to the
column: two waits for the L2 a column, one after another. Now it asks for its part of all accepted columns together with the state and keeps them
in shared memory, 304 bytes each (`fold.cuh`). A lane holds two rows by eight columns of the state instead of four by four, as in the verify
call's own kernel: a row's product with the key then takes its first two sums within the lane, and a transition six exchanges for 29. The key's
norm is taken once, as the key is stored. No sum changes its order, so the states keep their bytes.

The step alone, us, before -> after, one request that accepts all columns (`ninferno_gdn_replay_bench`):

| | 4 columns | 8 | 16 | 64 |
|---|---:|---:|---:|---:|
| 48 layers of 48 heads (27B), RTX 5090 | 209 -> 207 | 214 -> 211 | 287 -> 217 | 834 -> 428 |
| RTX 3090 | 376 -> 374 | 418 -> 379 | 556 -> 389 | 2136 -> 1092 |
| RTX 4070 Ti | 727 -> 724 | 729 -> 731 | 778 -> 750 | 2043 -> 1076 |
| RTX 2080 Ti | 588 -> 588 | 627 -> 594 | 771 -> 608 | 3011 -> 1910 |
| Quadro GV100 | 542 -> 530 | 595 -> 581 | 774 -> 663 | 3026 -> 1659 |
| 30 layers of 32 heads (35B-A3B), RTX 5090 | 86 -> 86 | 92 -> 90 | 135 -> 90 | 383 -> 188 |
| RTX 3090 | 170 -> 168 | 185 -> 171 | 256 -> 178 | 899 -> 456 |
| RTX 4070 Ti | 310 -> 306 | 313 -> 310 | 352 -> 317 | 865 -> 461 |
| RTX 2080 Ti | 273 -> 271 | 285 -> 275 | 357 -> 286 | 1257 -> 805 |
| Quadro GV100 | 258 -> 256 | 286 -> 264 | 365 -> 305 | 1099 -> 713 |

To eight columns the step is the states' way through the memory, 2 x 151 MB in 27B, and little changes. Eight requests of sixteen columns take
3.24 ms for 4.74 on the RTX 3090 (27B), 5.21 for 6.84 on the RTX 2080 Ti, and the same on the RTX 4070 Ti (5.95 for 5.88), whose memory is the
limit there too. On the RTX 2080 Ti four and eight requests of two to four columns take 0.2 to 1.6 % longer,
5 to 55 us a round. The step is the memory's there: the same bytes and fewer instructions. It lost 1 to 2.6 % while the kernel wrote the
convolution's history before the transitions, among the reads of the states; written after the states, as before, most of that is gone.

**In real rounds** of 64 columns on the RTX 3090 the fold takes 438 us for 786; the forecast was 320. With it and the int8 mixes of
[decision 194](#194-a-qwen4-rounds-hyper-connection-mixes-run-on-the-int8-tiles-of-a-prompts-2512-a-mixs-time-on-seven-boards-kl-divergence-over-two-quants-rounds-of-a-real-qwen4-on-three-boards) such a round takes 30.8 ms for 31.7, the step after it 0.63 for 1.0, and a usual round 9.1 for 9.5: the ratio stays at 3.4.

**The records' width, asked and answered.** The windows of more than sixteen columns once read their inputs token by token in the verify call
too; its new kernel stages them (decision 180), and the fold was the last place that did not.

**What is open.** The recurrent layers' 65 us at 64 columns and the attention's 120: 0.9 and 0.4 ms by forecast. Then the experts, 16.8 ms
against 12 to 13 by their bytes.

**What would reverse it.** A fold of up to eight columns 1 % slower than before on any board, twice.

## 192. A start chooses its file and its settings in a second or two, not in minutes, and one with its file named is at the weights after 0.4 s (24.12 to 25.12, `--plan --no-load` of 20 repositories on 10 boards at 1, 2, 4 and 8 requests, every document byte for byte; starts on an RTX 4060 Ti, i7-14700KF)

**Question.** Without `--quant` a start plans every quantization a repository has and takes the best. That took 76 s of one core for
unsloth/Qwen3.8-27B-GGUF (26 files) and 625 s for unsloth/Qwen4-35B-A3B-GGUF, before a byte was downloaded. A start with its file named spent
two to four seconds before the first weight. The plan is arithmetic over some hundred numbers. What takes the time, and can the same answer be
had at once?

**Decision.** Nothing about the rules changes; the same work is done once, and none that nobody reads.

1. *The headers.* A GGUF's header is 11 to 17 MB, nearly all of it the tokenizer, and the same tokenizer in every quantization of a repository.
   Each was read twice, 8 MiB and then 32 MiB more. Now the first is read whole, in one request that ends where the header does
   (`GgufHeaderScan` walks the bytes as they come). The others are read by their two ends, some 100 KB each, eight at a time, and take the arrays
   between from the first (`header_by_ends`). The ends have to meet the first one's arrays byte for byte over their last 4 KB and describe a file
   of the listed size, else the header is read whole.
2. *What was read is kept* beside the repository's conversions (`<cache>/models--org--name/ninferno/<commit>/gguf_headers.v1`, 13 MB a
   repository), and a drafter's `config.json` at its pinned commit too. A commit's files do not change, so the next plan asks the hub for nothing
   and needs no network.
3. *Ladders.* A plan lays out some hundred rungs of memory, and a choice plans every drafter, codec, chunk and context: 1,300 ladders of 2.6
   million layouts for the 35B-A3B, most of them asked for again and again. One planning scope (`ScopedPlanWorkspaceMemo`) keeps every ladder by
   all it follows from; the free memory and the weights' bytes are not among it, they only pick the rung. And a choice asks of a plan the rung it
   serves (`ScopedPlanProbe`), so a rung whose keys and values alone do not fit is passed over without sizing its workspace, which takes twenty
   times as long as the rest of it (`Ladder::select`).
4. *Speeds and choices.* `choice()` keeps the prefill rates it worked out (`PrefillRates`), `plan_quants_read` a row's choice until the row's own
   tensor table is read (`RowChoices`), the registry its floors.
5. *Small readers.* A kernel's routes are named once from the snapshot's rows, not at every price; a snapshot is parsed for the architecture asked
   for; an artifact's directory is parsed once a start. The long arrays of a GGUF are read where they lie (`GgufArrays::InPlace`), and only by who
   wants them.
6. *A named file.* The start built the GGUF's tokenizer three times, a third of a second each, to learn that the converted artifact is still the
   right one: now it tells which files the tokenizer would give without writing them (`gguf_frontend_roles`). The plan needs how many ids the
   artifact's tokenizer has: they are counted in one pass over the file (`tokenizer_id_count`, 10 ms). The tokenizer itself is built beside the
   choice and the weights, and the card is opened beside the first reads.

`NINFERNO_PLAN_MEMO_CHECK=1` works out afresh whatever a scope's memo answers and every rung a probe passes over, and stops at the first
difference.

**Measured.** `--plan --no-load --plan-device "RTX 5070 Ti"`, four requests, the median of three:

| | before | nothing of the hub here | headers kept |
|---|---:|---:|---:|
| Qwen3.8-27B, 26 files | 75.8 s | 6.7 s | 1.2 s |
| Qwen4-35B-A3B, 24 files | 625 s | 7.2 s | 1.9 s |

All 800 plans, twelve at a time on the same processor: 1.0 s on average and 4.0 at most, where they took 41 and 2,047. 690 more, of 23 converted
artifacts on the same boards at 1, 4 and 8 requests, are the same documents too.

A start with the file named, unsloth/Qwen3.8-27B-GGUF UD-IQ3_XXS, downloaded and converted before, on the RTX 4060 Ti (nothing else running, the
median of five):

| from the launch until | before | now |
|---|---:|---:|
| the drafter is chosen | 15.3 s | 0.23 s |
| the converted file is found to be the right one | 16.3 s | 0.33 s |
| the settings are chosen | 17.4 s | 0.38 s |
| the weights begin to load | 17.6 s | 0.41 s |
| the weights are loaded | 20.0 s | 2.3 s |

The first 15 s were 40 MB of the file's header, read from the hub at every start; the rest was the processor's. Of the 0.23 s that remain before the
first line, 0.2 are the driver opening the card.

**Without a network** (`unshare -n`) the second plan is the same document. **A hub whose storage ignores ranges** sends each file from its start:
the header is still read once, and the read ends with it.

**What was tried and left.**
- Growing requests (1, 8, 32 MiB): each waits for the storage again, 0.3 to 1.8 s.
- Eight whole headers at once: 280 MB for the 27B's repository.
- The plan split over cores: with the work done once there is nothing left to split.

**What it costs.** 13 MB of disk a repository, 2,000 lines of code and 740 of tests, and a memo's key has to name everything an answer reads: a field that a layout
begins to read has to join `LadderOptions` or `ladder_facts`. The check above and `test_scope_answers_as_afresh` are there for that. A Qwen's
tokenizer that cannot be built is refused after the weights are read, not before, as the other families' was.

**What would reverse it.** A repository whose quantizations share the length and the last 4 KB of their tokenizers and differ inside: the plan
would count a prompt's tail calls by the first one's words. The conversion reads the file itself, so nothing served would change.

## 194. A Qwen4 round's hyper-connection mixes run on the int8 tiles of a prompt's (25.12, a mix's time on seven boards, KL divergence over two quants, rounds of a real Qwen4 on three boards)

**Question.** [Decision 162](#162-a-qwen4-prompts-hyper-connection-mix-runs-on-int8-tiles-in-two-passes-one-arithmetic-at-every-width-2412-a-mixs-time-on-nine-boards-whole-prompts-of-a-real-qwen4-on-four) gave the mixes of a prompt an int8 form, one arithmetic at every width. A round of an answer kept the FP32
kernels to 8 or 16 columns and the chain of five kernels past them. In a round of 64 columns, a copy out of the context
([decision 191](#191-a-qwen4-round-of-64-columns-costs-33-usual-ones-and-the-step-after-it-half-of-what-it-did-2412-kernels-of-real-rounds-on-an-rtx-3090-the-steps-time-on-five-boards)), that was 3.2 of 31.7 ms on an RTX 3090. And a token of an answer had other bytes than the same token in a prompt, so
that a conversation continued from its own answer and one sent anew differed. Why did the rounds not take the int8 form, when it was the
faster one from two or three columns on?

**Why not before.** At one to four columns an RTX 5090 lost 0.1 to 1.3 us of 6.5 to 7.9 a mix, 83 mixes a round, and an RTX 4090 half a
microsecond at one. The kernels there wait, they do not compute: three launches in a chain, each behind the last one's memory, and a down
CTA that asks for four chunks of weights, multiplies, asks for four more.

**Decision.** Under `fast` every call of a mix takes the int8 form, a prompt's and a round's, wherever its weights and the board allow the form
at all (Q8_0 down, an integer up, int8 tensor cores). Nothing chooses between it and FP32 by the board or the width. The narrow call got
another shape, by two facts of the board, its SMs and the early launch of dependent kernels:

- *With the early launch* (programmatic dependent launch, RTX 50) a down CTA stands on its SM long before its input is there. It now asks for all
  of its weights at once and has them when the input comes. The launch that adds the slices up costs nothing there and stays.
- *Without it* (RTX 20 to 40) a launch costs its start and a trip to memory and back, so up to four columns there are two: the up CTAs add up the
  slices of the down projection themselves, each for itself. 512 threads hold the 256 rows of four columns two apiece. The weights stay four
  chunks ahead: all at once, the input would queue behind them, 0.2 to 0.9 us.
- *Four bands of rows.* A narrow call has 16 down CTAs. They were cut into two bands where the board has the SMs, now into four where it has 64:
  to eight columns, on RTX 50 to four (at eight 7.4 us against 6.8 in two bands on an RTX 5090).
- *No division and no shuffle behind a condition* in what the up CTAs took over: either becomes a function call on sm_80 to sm_89
  ([decision 177](#177-qwen4s-fp32-mixes-divide-without-the-compilers-function-call-and-the-wide-one-stages-without-a-shuffle-both-made-it-spill-on-rtx-30-and-40-2412-the-mixs-time-on-five-boards-whole-prompts-and-answers-on-four)), and the first version had 11 calls and 17 spilled registers.

**Measured.** A mix, us, before -> now; before is the FP32 kernels to 16 columns on RTX 50, to 8 on the RTX 3090 and 4090 and 4 on the others,
the chain past that. Up in Q8_0, as in UD-IQ3_XXS and UD-Q4_K_M:

| columns | 1 | 2 | 3 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 5090 | 6.5 -> 6.6 | 7.2 -> 6.2 | 7.9 -> 6.7 | 7.7 -> 6.5 | 9.1 -> 6.8 | 14.2 -> 8.0 | 17.7 -> 11.6 | 20.5 -> 13.6 |
| RTX 4090 | 10.5 -> 10.0 | 10.8 -> 10.2 | 11.4 -> 10.4 | 11.4 -> 10.8 | 13.3 -> 11.5 | 18.7 -> 13.6 | 20.1 -> 17.5 | 25.0 -> 19.4 |
| RTX 4070 Ti SUPER | 13.2 -> 12.3 | 13.4 -> 12.6 | 14.2 -> 12.8 | 14.3 -> 13.0 | 17.5 -> 13.9 | 21.0 -> 15.9 | 25.0 -> 20.4 | 30.8 -> 24.7 |
| RTX 4070 Ti | 15.5 -> 14.7 | 15.9 -> 15.0 | 16.6 -> 15.3 | 16.7 -> 15.5 | 21.4 -> 16.5 | 22.6 -> 18.8 | 27.2 -> 23.8 | 33.8 -> 35.2 |
| RTX 4060 Ti | 22.5 -> 21.5 | 22.9 -> 21.8 | 23.8 -> 22.1 | 23.9 -> 22.3 | 26.6 -> 23.7 | 30.1 -> 26.7 | 38.4 -> 32.6 | 54.1 -> 47.2 |
| RTX 3090 | 13.1 -> 11.9 | 14.3 -> 12.2 | 15.6 -> 12.5 | 15.2 -> 12.9 | 19.7 -> 13.7 | 22.6 -> 16.9 | 28.7 -> 22.7 | 35.9 -> 26.2 |
| RTX 2080 Ti | 21.1 -> 15.8 | 25.7 -> 16.2 | 30.8 -> 16.6 | 30.7 -> 17.1 | 28.8 -> 18.6 | 31.4 -> 21.8 | 39.2 -> 28.3 | 63.7 -> 40.3 |

Up in Q4_K, as in UD-IQ2_XXS:

| columns | 1 | 2 | 3 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 5090 | 6.9 -> 5.1 | 7.3 -> 5.4 | 7.5 -> 5.5 | 7.5 -> 5.6 | 8.7 -> 5.7 | 14.5 -> 7.4 | 17.9 -> 12.1 | 20.4 -> 13.8 |
| RTX 4090 | 9.6 -> 9.3 | 10.0 -> 9.5 | 10.5 -> 9.7 | 10.5 -> 10.1 | 12.2 -> 10.6 | 18.1 -> 12.7 | 20.0 -> 17.6 | 24.5 -> 19.9 |
| RTX 4070 Ti SUPER | 12.2 -> 10.9 | 12.4 -> 11.2 | 13.1 -> 11.5 | 13.2 -> 11.8 | 16.2 -> 12.4 | 20.3 -> 14.5 | 24.7 -> 20.0 | 32.3 -> 24.6 |
| RTX 4070 Ti | 13.8 -> 12.7 | 14.2 -> 13.1 | 14.8 -> 13.4 | 14.9 -> 13.7 | 19.9 -> 14.4 | 22.6 -> 16.6 | 28.2 -> 22.6 | 36.4 -> 34.5 |
| RTX 4060 Ti | 19.3 -> 18.0 | 19.7 -> 18.3 | 20.5 -> 18.7 | 20.7 -> 19.0 | 24.0 -> 20.1 | 28.6 -> 23.2 | 37.8 -> 30.1 | 51.8 -> 44.2 |
| RTX 3090 | 12.1 -> 11.2 | 12.7 -> 11.5 | 14.4 -> 11.8 | 14.5 -> 12.2 | 18.4 -> 12.7 | 22.7 -> 15.9 | 29.2 -> 22.7 | 42.5 -> 25.4 |
| RTX 2080 Ti | 18.2 -> 15.0 | 22.0 -> 15.5 | 31.6 -> 16.2 | 30.7 -> 16.8 | 26.7 -> 17.3 | 30.9 -> 20.7 | 40.2 -> 26.5 | 66.8 -> 40.0 |

**Rounds of an answer.** Qwen4 35B-A3B, three MTP drafts a round, answers of 640 tokens, ms a round, before -> now ([decision 191](#191-a-qwen4-round-of-64-columns-costs-33-usual-ones-and-the-step-after-it-half-of-what-it-did-2412-kernels-of-real-rounds-on-an-rtx-3090-the-steps-time-on-five-boards)'s fold is in the
second server too, under 0.1 ms here):

| | 1 request | 4 requests | 8 requests |
|---|---:|---:|---:|
| RTX 5070 Ti, UD-IQ2_XXS | 6.92 -> 6.82 | 11.76 -> 11.10 | 15.84 -> 15.20 |
| RTX 4060 Ti, UD-IQ2_XXS | 13.93 -> 13.72 | 23.70 -> 23.60 | 34.88 -> 34.41 |
| RTX 3090, UD-IQ3_XXS | 9.15 -> 9.02 | 15.37 -> 15.02 | 21.85 -> 21.68 |

The RTX 4060 Ti ran before, now, now, before, the other two once each. In a round of 64 columns on the RTX 3090 the mixes take 2.2 ms for 3.2. From the
start of the server to its first answer nothing changes: 28 and 38 s before, 29 and 44 now on the RTX 4060 Ti, the spread is the disk's.

**Quality.** Tokens fed four at a time, as a round does, INT8 keys, against the exact mode over FP8 keys on the RTX 3090:

| | tokens | mean KL divergence, before -> now | same first choice | perplexity to the exact mode's |
|---|---:|---:|---:|---:|
| UD-IQ3_XXS | 49 001 | 0.00801 -> 0.00812 | 95.61 -> 95.70 % | 1.0001 -> 1.0002 |
| UD-Q4_K_M | 31 965 | 0.01337 -> 0.01382 | 94.76 -> 94.67 % | 0.9990 -> 0.9997 |

A whole prompt, which took the int8 mixes already, stands at 0.00839 with UD-IQ3_XXS: a round is now as far from the exact mode as a prompt.

**FP8 keys: one law, no least width.** The sparse attention of Qwen4 over FP8 keys (`--kv-dtype fp8`; INT8 keys have one kernel) took the dense
prompt kernel from 64 columns on and the union-sparse one below. The 64 came with the model's first commit as the edge between a prompt and a
round; since copies out of the context a round has up to 64 columns. Neither kernel turns there. The dense one costs the same from 1 to 64
rows and hardly more to 128, whatever they choose; the sparse one grows with every eight rows. `dense_masked_takes` now compares the products of
a row and a key: max(W, 64) x (N - W / 2) of the dense kernel against 1.5 times the sparse one's, W in groups of eight by the keys that eight
rows choose together, taken as independent. Over 244 shapes on an RTX 4070 Ti and an RTX 4060 Ti (16 to 2048 rows, 1.5K to 24K keys, rows
that choose nearly alike and far apart) it loses 5.4 % to the better kernel by the mean; the rule before lost 17.7 %, the sparse kernel alone 33.
Any ratio from 1.4 to 1.6 gives the same; 2.2, fitted on chunks of 2048 rows alone, sent 12K keys to the dense kernel where close rows take
half the time. Rounds of up to 40 columns stay sparse as they were, a round of 41 to 63 columns is dense to 8.6K to 16K keys (RTX 4070 Ti, 48
columns at 3K keys: 109 to 133 us -> 104 to 110; 64 at 12K: 292 as before). In whole prompts of real text, chunks of 2048, 28 672 tokens are read
9.8 % faster on an RTX 3090 (5838 -> 6412 tokens a second) and 5.0 % on an RTX 4060 Ti (4004 -> 4203), 20 480 tokens 3.3 and 1.1 %.

**What was tried and lost.**

- *The whole mix in one launch*: the down CTAs count themselves in a ticket, and the up CTAs of the same grid wait for it. 24.0 us for 21.4 on an
  RTX 4060 Ti at one column, 19.5 for 15.0 on an RTX 4070 Ti at two, 11.7 for 6.2 on an RTX 5090: the waiting CTAs hold the SMs, and with early
  launch the next mix cannot come in beside them.
- *Eight chunks ahead* instead of four or all: 0.1 to 0.5 us slower than four on every board.
- *Four bands with four chunks ahead* on the RTX 5090: 9.9 us for 7.8. Not explained; with the whole slice ahead four bands are as good as two.
- *The slices added up by the up CTAs on an RTX 5090*: level at one column, worse from two on. With the early launch the kernel between costs
  nothing, and the up CTAs would each read what it reads once.

**What is open.** At 64 columns with Q8_0 up an RTX 4070 Ti takes 35.2 us where the chain took 33.8, the one shape of all that got slower: 32 CTAs
leave half of its 60 SMs idle and 64 do not fit. At 48 and at 96 columns it takes 0.99 and 0.80 of the chain's time. Of an RTX 5090's 6.2 us at two columns the bytes take 2.3; the rest is launches in a chain.

**What would reverse it.** A round 1 % longer than with the FP32 kernels on any board, twice, or a KL divergence from the exact mode a tenth above
theirs.

## 195. An expert's few slots take a narrower int8 tile, and an SM holds as many of its CTAs as the memory feeds (25.12, a layer's times on eight boards, prompts on seven)

**Question.** A prompt's experts ran on one int8 tile: 64 slots by 64 rows of weights. It reads an expert's weights once and multiplies 64 columns
whatever they hold. A prompt of 1,024 tokens gives each of 256 experts 32 slots on average, one of 128 tokens four. Decision 184 took this tile away
from verifies of few slots and left it to the prompts. What should a prompt's expert of 4 to 32 slots run on?

**Decision.**

- *The tile goes by the slots an expert has on average* (T × top_k / E): 16 slots by 32 rows up to 12, 32 by 64 up to 32, 64 by 64 past it, on
  every board (`w4a8_columns`, moe.cpp). The two limits are the same on eight boards.
- *How many CTAs of a narrower tile an SM holds goes by the clocks in which its share of the memory brings a weight, for every sum a block of 32
  weights closes* (`moe_w4a8_ctas`, moe_internal.h). Up to 0.083 as many as fit, six of 16 slots or three of 32; then as many as fit in half of the
  SM's 128 KiB, four or two; and three of 16 slots past 0.15 on a board whose DRAM has fewer than 3.5 banks an SM. NVFP4 closes two sums a block, Q2_K
  four, every other format one. Each stage of a layer asks for itself.
- *Loads only load.* The codecs of IQ3_S, IQ2_XXS, IQ2_XS, IQ2_S, Q3_K, Q4_0, Q5_0 and NVFP4 permuted what they had just loaded, so every thread
  waited there for its weights. The work moved to the decode step, as the R8 kernels have it (136). The source rows of a stage's slots are read once,
  before the K loop, and a K-quant's loop asks for the next tile's activation before the weights of the tile after it.

**Cause: too many CTAs.** The narrow tile alone was slower than it should have been. On an RTX 4070 Ti SUPER six CTAs of 16 slots take 100 KB of the
SM's 128 for shared memory and leave 28 KB of L1 cache. A Q4_K layer of 128 tokens then read 513 MB from the L2 cache in 660 us; four CTAs with 64 KB
of cache read 401 MB in 523 us. Fewer is not better either: a light format waits for its arithmetic, and there more CTAs overlap more of it. Hence the
rule by the clocks of a weight. One layer on the 16-slot tile at four slots an expert, us:

| | clocks a sum | DRAM banks an SM | as many as fit | four | three |
|---|---:|---:|---:|---:|---:|
| IQ2_XXS, RTX 5070 Ti | 0.05 | 7.3 | **532** | 631 | 784 |
| NVFP4, RTX 5090 | 0.06 | 6.0 | **379** | 440 | 530 |
| IQ3_S, RTX 5090 | 0.10 | 6.0 | 393 | **348** | 408 |
| Q4_0, RTX 4060 Ti | 0.17 | 3.8 | 3,546 | **2,854** | 2,878 |
| MXFP4, RTX 4070 Ti | 0.17 | 3.2 | 1,665 | 1,518 | **1,318** |
| Q4_0, RTX 4090 | 0.18 | 3.0 | 1,498 | 1,192 | **930** |

The last two lines are why the DRAM's banks are in the rule. A bank holds one of its rows open at a time, and each CTA walks 32 rows of weights at
once: a fourth CTA makes an SM's banks close rows they still need. The int8 ring counts the same banks (132). Three CTAs of 16 slots against four, the
experts' time where both stages are past 0.15 clocks, up to 12 slots an expert:

| | DRAM banks an SM | layers | three against four, mean | from | to | the rule takes |
|---|---:|---:|---:|---:|---:|---|
| RTX 4090 | 3.0 | 11 | **-8.6 %** | -20.6 | -3.8 | three |
| RTX 4070 Ti | 3.2 | 11 | **-4.3 %** | -12.1 | +5.0 | three |
| *the limit* | *3.5* | | | | | |
| RTX 4060 Ti | 3.8 | 6 | +1.9 % | -1.1 | +4.2 | four |
| RTX 4070 Ti SUPER | 3.9 | 3 | +1.7 % | -2.4 | +3.9 | four |
| RTX 5090 | 6.0 | 3 | +5.4 % | +2.8 | +10.2 | four |

The RTX 4060 Ti gets as many bytes a clock as the 4070 Ti (3.3 and 3.2) and has the more banks: the banks decide, not the rate. A line through the first
four means crosses zero at 3.6.

*Boards that are not on the stands*, by `gpu_facts.json`:

| | DRAM banks an SM | clocks of a Q4 weight | CTAs of 16 slots for heavy weights |
|---|---:|---:|---|
| RTX 4080 SUPER | 3.20 | 0.156 | three, from Q4 on |
| RTX 4080 | 3.37 | 0.149 | three, from Q5_K on |
| RTX 4070 SUPER | 3.43 | 0.155 | three, from Q4 on |
| RTX 4070 | 4.17 | 0.127 | four |
| RTX 3080 | 4.71 | 0.086 | four (only Q8 is heavy there) |
| RTX 5080 | 6.10 | 0.129 | four |
| RTX 5070 | 8.00 | 0.101 | four (only Q8 is heavy there) |

Two of them lie within 0.2 of the limit, the RTX 4080 and the 4070 SUPER (and with them the RTX 4090 D, 3.37, and the laptops' 4080, 4090 and 4070, 3.31 to
3.56). The line promises them 2 to 3 % by three CTAs. If they behave like the RTX 4060 Ti instead, three cost them 1.9 % of the experts' time on average and
4.2 % at most. If the limit left them on four and they behave like the RTX 4070 Ti, that would cost 4.8 % on average and 13.7 % at most. So the limit
stands above them. All of it is the experts' time in calls of up to 12 slots, a prompt of 384 tokens in a layer of 256 experts.

**Measured, a layer.** moe_bench, graph replays after an L2 flush, 18 layers of 32 to 256 experts in 15 formats, 1 to 64 slots an expert. Every byte
is the one the 64-slot tile gives (2,185 calls compared, every tile and every count). The layer's time against the 64-slot tile's of 184, by slots an expert:

| | to 3 | 3 to 6 | 6 to 12 | 12 to 20 | 20 to 32 | 32 to 48 | 48 to 64 | mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 3060 (5 layers) | 0.47 | 0.47 | 0.51 | 0.60 | 0.73 | | | 0.58 |
| RTX 3090 | 0.57 | 0.58 | 0.59 | 0.64 | 0.75 | 0.96 | 0.97 | 0.67 |
| RTX 4060 Ti (11 layers) | 0.71 | 0.72 | 0.75 | 0.76 | 0.83 | 0.96 | 0.96 | 0.77 |
| RTX 4070 Ti | 0.74 | 0.77 | 0.79 | 0.81 | 0.86 | 0.98 | 0.95 | 0.82 |
| RTX 4070 Ti SUPER | 0.66 | 0.69 | 0.70 | 0.72 | 0.80 | 0.96 | 0.95 | 0.75 |
| RTX 4090 | 0.76 | 0.80 | 0.81 | 0.85 | 0.88 | 0.99 | 0.96 | 0.84 |
| RTX 5070 Ti | 0.64 | 0.64 | 0.66 | 0.71 | 0.81 | 0.95 | 0.95 | 0.73 |
| RTX 5090 | 0.71 | 0.71 | 0.73 | 0.76 | 0.84 | 0.96 | 0.96 | 0.78 |

- Slower than before by more than 1 %: 4 calls of 1,278. Q4_0 experts of 2,688 × 1,856 on the RTX 4090 at 14 and 16 slots (+2.9, +2.0 %), MXFP4 on the
  RTX 4070 Ti at 32 (+2.2 %), Q8 on the RTX 5070 Ti at 32 (+1.2 %).

- The tile rule is 0.5 % behind the best of the three tiles on average over 1,917 calls, at most 14 %: Q4_0 experts of 2,688 × 1,856 on the
  RTX 4090, just past 32 slots.
- The counts are 0.8 % behind the best ones, at most 11 % (IQ4_XS over Q5_K on the RTX 5070 Ti, which wants a third CTA of 32 slots). As many as fit
  everywhere would lose 3.2 % on average and 61 % at worst.
- The rows, the fit and the boards left out in turn: `tools/fits/moe/w4a8_tiles.py`.

**Predicted first.** The RTX 4070 Ti and two formats, IQ4_NL and Q5_1, were forecast from the other boards before they were timed. The board: 0.81 of
the old tile's time forecast, 0.819 measured, 1.9 % off a cell on average over 103. The formats, seven boards, 98 cells: 2.6 % off, no bias. The forecast
broke in one place: it gave the RTX 4070 Ti four CTAs for MXFP4, and three are 15 % faster. Its two stages, timed apart, both want three, so it was not
a mean of two different matrices but the board: that brought the DRAM's banks into the rule. The worst layer of the tile rule, Q4_0 on the RTX 4090 at 14
slots, is a limit and not a kernel: three CTAs of 32 rows and two of 64 meet later there than elsewhere. Moving the limit for heavy formats was
tried on paper and refused by the RTX 4070 Ti, whose tiles meet before 12 slots.

**Measured, prompts.** One request, a prompt of real text, the server's prompt time in ms, before → after:

| Card, model | 24 | 64 | 128 | 256 | 512 | 1,024 | 4,096 | 20,000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 3060, Gemma 4 26B-A4B UD-IQ2_XXS | 54.9 → 32.5 | 77.3 → 50.5 | 95.4 → 70.9 | 126 → 110 | 198 → 197 | 331 → 331 | 1,258 → 1,220 | 7,840 → 7,578 |
| RTX 3090, Qwen3.6 35B-A3B UD-Q4_K_M | 27.7 → 18.4 | 41.2 → 27.9 | 50.9 → 36.0 | 66.0 → 50.4 | 85.2 → 70.6 | 125 → 112 | 386 → 384 | 2,124 → 2,121 |
| RTX 3090, Qwen4 35B-A3B UD-IQ3_XXS | 53.0 → 38.7 | 73.8 → 49.7 | 87.9 → 60.8 | 110 → 80.9 | 138 → 107 | 202 → 163 | 583 → 514 | 2,890 → 2,584 |
| RTX 4060 Ti, Qwen4 35B-A3B UD-IQ2_XXS | 67.1 → 53.0 | 96.8 → 74.0 | 115 → 89.5 | 143 → 119 | 186 → 164 | 276 → 256 | 842 → 815 | 4,235 → 4,139 |
| RTX 4070 Ti SUPER, Qwen3.6 35B-A3B UD-IQ3_XXS | 28.1 → 18.2 | 42.2 → 29.4 | 48.4 → 35.1 | 61.6 → 52.9 | 79.9 → 67.7 | 116 → 106 | 350 → 345 | 1,898 → 1,879 |
| RTX 4070 Ti SUPER, gpt-oss-20b MXFP4 | 30.1 → 27.5 | 29.3 → 27.0 | 33.5 → 30.1 | 40.4 → 39.4 | 57.2 → 55.0 | 92.6 → 88.7 | 333 → 318 | 2,077 → 2,008 |
| RTX 4090, Gemma 4 26B-A4B UD-Q4_K_XL | 16.6 → 15.3 | 22.4 → 20.8 | 26.6 → 25.5 | 32.6 → 31.4 | 43.4 → 41.7 | 75.1 → 73.0 | 225 → 222 | 1,152 → 1,139 |
| RTX 5070 Ti, Qwen4 35B-A3B UD-IQ2_XXS | 37.1 → 30.2 | 51.8 → 40.1 | 61.0 → 47.1 | 75.0 → 60.9 | 94.0 → 80.2 | 133 → 121 | 384 → 372 | 1,920 → 1,883 |
| RTX 5070 Ti, Qwen3.6 35B-A3B UD-IQ3_XXS | 25.9 → 17.0 | 38.9 → 26.0 | 45.6 → 34.5 | 59.2 → 48.8 | 75.2 → 60.9 | 109 → 95.3 | 321 → 318 | 1,736 → 1,724 |
| RTX 5090, Qwen4 35B-A3B UD-IQ3_XXS | 27.6 → 22.5 | 34.1 → 27.0 | 38.2 → 31.4 | 45.9 → 39.0 | 55.1 → 48.2 | 73.0 → 66.7 | 202 → 198 | 990 → 982 |

**Measured, rounds.** A verify of 1 to 128 tokens has the plan it had on every board (goldens). Qwen4 35B-A3B, default drafter, before, after, after, before: RTX 3090
(UD-IQ3_XXS) four requests 16.8, 17.1, 16.7, 16.7 ms a round, eight 25.7, 25.3, 24.9, 25.4; RTX 5070 Ti (UD-IQ2_XXS) 8.7, 8.6, 8.6, 8.7 and 16.0, 15.9,
15.7, 15.8.

**What stays.**

- A verify keeps the streaming tiles as long as 184 says, 8.5 slots in Q4. The narrower tiles overtake them sooner: on five boards at 3 to 5 slots for the
  two-bit formats and at 4 to 8 for most others, on the RTX 4090 and 5090 at 6 to 11. Rounds of four and eight requests with eight columns each (one to four
  slots) are on the right side everywhere. A limit that moves by board would gain rounds of 128 to 272 columns 5 to 40 % of the experts' time on the smaller
  boards; none of the laws tried did it without a call getting slower on the RTX 4090 or 5090. Timing the two at start would.
- The register MMA keeps its 64 columns for a wide call: on fewer FP8, BF16 and NVFP4 lose up to 46 %. The codebook formats in fragment order would gain
  there; they go to int8 instead (198).
- Relocated and offloaded experts, and MXFP4 on the block-scaled products of RTX 50, have the 64-slot tile alone.

## 197. A start goes back to the usual prefill chunk where its memory allows it (25.12, plans on the host, servers on an RTX 5070 Ti)

**Question.** Decision 188 lets a start narrow the prefill chunk to 512, 256 or 128 tokens before it gives up the drafter. Qwen3.8 27B UD-IQ4_XS on an
RTX 5070 Ti with `--kv-capacity 40960` then served MTP and read prompts in chunks of 128, at 2.22k tokens a second, although the card had the memory for
1024 and 2.54k. Why does the start not see it?

**Cause.** Two parts look at two memories. The choice plans on an estimate of an idle card, 15.06 GiB of this one. The start measures the memory beside the
loaded weights and has 15.44. The narrowed chunk went from the first to the second as if it had been the widest there is, so the plan ladder could only go
down from it.

**Decision.** The choice says what it narrowed the chunk from (`EngineOptions::prefill_chunk_narrowed_from`), and the plan ladder begins with that chunk,
then its halves down to the narrowed one, each with the context and the pool of the ladder's first rung and with fewer and fewer cached states. Below stands
the ladder of the narrowed chunk as it was.

- Context and pool are those of the narrowed chunk's own ladder at every free memory. The test sweeps sixteen kinds of starts: one and four requests,
  a named and an automatic pool, with and without a Host tier, dense and MoE. There is no case where the context a start promises changes.
- What gives way is a cached Device state, as it does for the usual chunk of any other start.
- A chunk the user named stays (`--prefill-chunk`), and so does an automatic pool under pressure: it takes the spare memory for its context.
- `--plan` on the card and the start read the same ladder, so they agree where their memory is the same. The log names it: "prefill | chunk 1,024
  tokens (auto: the plan rung's; the choice had narrowed it to 128 for the drafter, and the memory free beside the weights holds both)".

**Measured.** RTX 5070 Ti, servers in the order old, new, three requests with a prompt of 4,323 tokens each, the medians:

| 27B UD-IQ4_XS | chunk | prompt, tok/s | answer, tok/s | cached states | planned in |
|---|---:|---:|---:|---:|---:|
| `--kv-capacity 36864`, one request | 256 → 1024 | 2,435 → 2,543 | 143 → 149 | 2 → 2 | 18 → 22 ms |
| `--kv-capacity 40960`, one | 128 → 1024 | 2,221 → 2,539 | 149 → 150 | 2 → 1 | 27 → 23 ms |
| `--kv-capacity 36864`, two | 128 → 1024 | 2,236 → 2,547 | 148 → 150 | 3 → 0 | 25 → 39 ms |
| `--kv-capacity 32768`, four | 128 → 128 | 2,232 → 2,223 | 149 → 149 | 0 → 0 | 34 → 81 ms |
| automatic, one | 256 → 256 | 2,431 → 2,430 | 143 → 143 | 0 → 0 | 66 → 97 ms |
| automatic, two | 256 → 256 | 2,434 → 2,433 | 144 → 144 | 0 → 0 | 145 → 188 ms |

The fourth plans 512 and falls back to 128 when the kernel warm-up keeps more than its allowance. The automatic ones, narrowed by naming a larger
`--kv-auto-headroom-mib`, have 38,912 and 37,312 tokens of context before and after.

Of the 45 pinned pools planned for this card (two files, one to eight requests) the estimate narrows 14. Planned on the card itself two of those are served
without a drafter, eight get the usual chunk back and four get 512.

**What it costs.** The states: prompts 14 % faster for one to three cached states on the card. With a Host tier, the default on Linux, WSL 2 and native
Windows, they are on the host; without one a cached state per lane stays. And in `--activations fast` a prompt cut in other places may be answered in other
words, as with any other `--prefill-chunk`: one prompt of the three was.

**Tried and left.**

- The wider chunks as far down as they hold the request and the pool the choice counted on. An automatic pool then paid for the chunk with context: 62,720 →
  57,536 tokens beside 13,750 MB of weights at four requests, 19,456 → 13,760 beside 15,250 MB at one.
- The wider chunks at every step of an automatic context. Of 22 such starts on eight boards, at 41 sizes of free memory each, eight ever had a wider chunk,
  mostly 256 for 128 and at a tenth of the sizes, for planning in 176 ms and not 97.

## 203. A conversation ends in a state of its own or not at all, and an evicted owner may free more than a plan counted (25.12, a model that is nothing but its state, random servers on two boards)

**Question.** A server with a full context cache reset its engine now and then, and every request in flight was answered 503. The messages were
`checkpoint summary has a stale StateImage`, `materialization victim is not strictly releasable` and `shared capture preparation release changed`. Which
requests lead there, and which rule was broken?

**Causes.** Two, with nothing in common but the place where they show.

- *An end in somebody else's state.* A capture saves the state at the end of a system prompt for the others who begin with it, and the running request goes
  on from that very image: it writes the next one. Closed before its next call, the request had no other image, so its conversation was kept with its end in
  the shared one. An end holds no reference, because it is always its owner's own image, so nothing said that somebody ended there. When the prefix was
  evicted its image was freed, and the next look at the conversation found it gone. #1675 opened this way: before it such a request reset the engine at once.
- *A plan that counted owners one by one.* A new system prompt takes an old one's place in a full catalog. Short of memory, the plan also evicts the last
  conversation that went on from the old prompt. What the two shared is freed with the second of them, and the plan had counted for the prompt only what it
  held alone at that moment. The check asked for exactly the planned amount.

**Decision.**

- `finish_terminal` keeps an end only in an image that is the conversation's alone. In any other the conversation is kept without an end. Nothing is
  lost: the request had read nothing past the saved prefix, and the same prompt sent again goes on from there.
- A replaced prefix must free at least what the plan counted (`prepare_active_capture`), not exactly that. More memory than planned hurts nobody.

*Why not a reference for the end.* It would keep the image alive, but the prefix would then be freed without its image: the plans count an image as freed
with its last checkpoint, and one more kind of holder means one more case in each of them. An end that says nothing new is not worth that.

**The test.** `ninferno_qwen3_5_engine_drops_test` runs the whole engine over a model that is nothing but its state: a state holds the text it was made of,
and a call on a wrong one fails. After every call it looks at who holds which image: no owner in a freed one, no end in somebody else's, none without an
owner. That look finds the first fault where it is made; the reset comes many requests later or never.

- 27 requests closed right after a capture: without the first fix 18 fail, 9 of them with a reset.
- 4 system prompts replaced together with their conversation: without the second fix all four reset.
- 30 random servers, 1,147 requests, a third of them closed at a random call. The whole test takes 13 s.

With a time and a seed the same test runs servers of up to 400 steps, long enough to fill their catalogs. 150 to 170 s a run:

| First seed | Board | Without the fixes: servers, requests, failures | With them |
|---:|---|---:|---:|
| 1 | RTX 2080 Ti | 53, 22,997, 1* | 53, 22,997, 1* |
| 100 | RTX 3060 | 45, 18,318, 7 | 40, 18,412, 1* |
| 200 | RTX 3060 | 54, 21,137, 2 | 47, 18,966, 0 |
| 300 | RTX 3060 | 40, 17,109, 6 | 42, 20,526, 0 |
| 500 | RTX 2080 Ti | 53, 21,091, 3 | 50, 20,319, 0 |
| 600 | RTX 2080 Ti | 30, 9,971, 7 | 30, 11,955, 0 |

\* A third fault, `resource subtraction underflow`, in one person's long conversation: a count kept beside the pages it counts. #1718 counts them when asked
instead.

**What it costs.** Nothing on the way of an answer: the look at the image is made once, when a request ends.

**What would reverse it.** A capture that gives the running request an image of its own at once. The end would be the request's again, for one image more
while the request runs.

## 209. What a closed request leaves is told by where its drafter stands, and a prompt keeps the hidden state of its last token (25.12, a model that is nothing but its state, servers on two boards)

**Question.** A person presses stop while a long prompt is read and sends it again. Without a drafter the server goes on from what it had read. With MTP
heads, which `--spec auto` gives most models that have them, it began anew. What is missing, and what does it cost to keep it?

**Cause.** An MTP head's key for a token is made of the hidden state of that token and of the token after it. A prompt that goes on from token *n* brings
another token *n*, so the key of token *n* - 1 is made again, and that takes its hidden state (`MtpBridgeMode::BeforeSuffix`). A prompt left it in the
sequence's image only at a capture and at its end. Closed between two other calls, `finish_terminal` found keys without the hidden state and dropped the
sequence with all it had read.

The same rule dropped more than that. It asked whether the request drafted and whether the drafter stood right at the lane's frontier, and threw away the
whole sequence, checkpoints included, where one of them failed:

| Closed | On a server with | What was lost |
|---|---|---|
| between two calls of the prompt | MTP heads | what was read |
| the same, by a request that does not draft (it asks for log-probabilities, or for no drafts) | MTP heads or DFlash | what was read |
| before the first call, with a conversation taken over | MTP heads | the conversation |
| in an answer decoded plainly (the watchdog, a load bound of 0, log-probabilities) | MTP heads | the conversation |

The last two show little on a server with its defaults: the shared prefix that an OpenAI request saves at its last question stands in for the
conversation while it is in the catalog. Without shared prefixes (`--max-shared-prefixes 0`, or a full catalog) everything was read again.

**Decision.**

- A unit that does not end its prompt copies the hidden column of its last token into the sequence's image (`advance_prefill`).
- A resumed sequence knows from its first moment whether its image holds that column: the checkpoint it goes on from says so (`start_sequence`). Before,
  only a prompt that ended right there was told.
- `finish_terminal` goes by the place the drafter has come to, not by whether the request drafts. A drafter level with the lane (MTP heads: at most one
  token behind, with the hidden state) keeps the end. One further behind keeps the checkpoints it has reached. Nothing is dropped any more for want of a
  drafter.

*Why not read the last token once more at the resume,* which would cost a prompt nothing? The recurrent state at the end has taken that token in, and the
state before it is gone. It would do for a model of keys and values alone.

*Why not go on without making the key again,* since a prompt sent again brings the same token? It would, but a prompt that differs from there on would
not, and which one comes is not known when the request is closed.

**Measured.** Qwen4 35B, a prompt closed when a third or two thirds of its reading time had passed, and sent again: tokens from the cache, and ms to the
first token. The answers are those of a cold run in all 24 runs, with MTP the drafts taken too.

| | 18,773 tokens, closed at a third | cold | 19,947 tokens, closed at two thirds | cold |
|---|---:|---:|---:|---:|
| RTX 3090, UD-IQ3_XXS, MTP, before | 0, 3,211 | 3,213 | 0, 3,366 | 3,364 |
| now | **7,168, 2,037** | | **14,336, 1,017** | |
| the same, `--activations exact`, before | 0, 6,672 | 6,653 | 0, 7,086 | 7,025 |
| now | **7,168, 4,172** | | **14,336, 2,063** | |
| the same, no drafter, before | 7,168, 1,960 | 3,080 | 14,336, 976 | 3,231 |
| now | 7,168, 1,962 | | 14,336, 976 | |
| RTX 5070 Ti, UD-IQ2_XXS, MTP, before | 0, 1,861 | 1,847 | 0, 1,976 | 1,957 |
| now | **8,192, 1,083** | | **16,384, 390** | |
| the same, `--activations exact`, before | 0, 4,355 | 4,338 | 0, 4,724 | 4,630 |
| now | **8,192, 2,488** | | **16,384, 940** | |
| the same, no drafter, before | 8,192, 1,039 | 1,777 | 16,384, 372 | 1,879 |
| now | 8,192, 1,040 | | 16,384, 377 | |

DFlash kept the end before and keeps it now (Qwen3.5 4B, RTX 3090: 7,168 and 14,336 tokens from the cache, 1,248 and 647 ms before, 1,256 and 650 now).

**What it costs.** One copy on the card of a column of a few KB a unit. A prompt of one unit copies nothing. Eight prompts of 13,055 to
15,232 tokens that nobody closes, Qwen4 on an RTX 3090 with MTP, two starts of each server in turns, their first tokens together: 19,318 and 19,324 ms
with the copy, 19,331 and 19,316 without.

**The test.** `ninferno_qwen3_5_engine_drops_test` has MTP heads now: their row of a token holds the text up to the token after it, and a resume compares
the hidden state it is given with the text it belongs to. A prompt closed after one, two and five calls, a question closed before its first call and an
answer closed halfway, each by the five kinds of request there are (no drafter; DFlash and MTP heads, drafting and not): without the change 17 cases
fail. With the flag set and the column not copied 12 of them fail, and one of the thirty random servers, a fifth of which have MTP heads.
`ninferno_qwen4_exact_calls_test` closes eight prompts of a small Qwen4 a sixth of the way: the prompts sent again give a cold run's tokens and
log-probabilities.

**What would reverse it.** Nothing foreseen. A drafter that needs more of the last token than one column would add it to the image.

## 211. A DFlash2 drafter in a file of its own is priced as one (25.12, servers on the RTX 3090 and 4090)

**Question.** Muse Glimmer 1.5 with two or more requests decodes without its drafter on every board: "load bounds 2:0: no round facts of its drafter
kinds". With one request the same start drafts and gives 2.5 to 3 times the tokens. Why?

**Cause.** A drafter in a file of its own is read by its model type, and a DFlash2 drafter has a DFlash one's, "dflash"; only its architecture says
`DFlash2DraftModel`. `artifact_round_facts` filed its facts under "dflash". The profile drafts with "dflash2", found no facts, so no round of several requests
had a price, and a table without a price is plain decode from two requests on. A drafter inside the target's file is read by the component's name, so Qwen's
DFlash2 was never touched. A board with a measured table of its own (the RTX 4090 with the UD-Q5_K_L) hid the fault: #1315 found the same model plain
there, took it for a missing measurement and put the measured table in.

**Decision.** The architecture decides, "dflash2" for `DFlash2DraftModel`.

**Measured, served.** UD-Q4_K_XL, servers started with nothing but the model, the quantization and eight requests, three an arm, in turns; tokens a second
of a request (`steady_rounds.py`):

| requests at once | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| RTX 3090, before | 126 | 51 | 48 | 49 |
| RTX 3090, after | 125 | 118 | 98 | 83 |
| RTX 4090, before | 152 | 59 | 59 | 58 |
| RTX 4090, after | 151 | 150 | 122 | 116 |

The price said 135, 99 and 74 on the RTX 3090 at 2, 4 and 8 requests with the depths 7, 5 and 3 (the new law of a step, DECISIONS 193).

**Cost.** The start captures the graphs of its drafting rounds as every other model's does: 16.0 s instead of 12.3 on the RTX 3090, 18.1 instead of 12.4 on the RTX 4090 to the first answer.
