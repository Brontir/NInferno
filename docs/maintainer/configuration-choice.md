# The configuration choice

One rule picks how a model is served when the user leaves an axis to the engine, and the same code
says what any other value would change. It is used everywhere such a pick is made: `ninferno-serve`
without the flags, `ninferno-serve --plan --no-load`, and ninferno-ui's `/api/plan`. Code:
`src/product/choice/` (`choice.h`, the constants in `choice_constants.h`), test `tests/test_choice.cpp`.

## Inputs

| Kind | What | Where from |
|---|---|---|
| Model facts | layers by kind, KV heads and widths, window, recurrent state, experts, active parameters, weight bytes per quantization | config.json / GGUF header / artifact (`product/plan/plan_facts.h`) |
| Card facts | compute capability, SMs, reference clock, DRAM rate, FP4 tensor cores, free memory | PCI-ID facts (`core/data/gpu_facts.json`), `core/generation.h`; the clock and the DRAM rate feed only the estimates shown, never a decision (below) |
| Task | context each stream holds of its own, streams, the request mix: a short request (2048 + 512 tokens) and a long one (the asked context less 512, up to 24576), weighted 20 : 6 as the benchmark's chats and long prompts (DECISIONS 73) | the user (defaults 32K, 1, 2048 + 512) |
| Pins | `--quant`, `--kv-dtype`, `--activations`, `--state-dtype`, `--sliding-kv-dtype`, `--prefill-chunk` | the user's flags |
| Constants | decode and prefill efficiencies per generation and kind, KV read and exact-route factors, KLD terms, the accuracy weight | measured once on the lab's stands (`choice_constants.h` names each source) |

Nothing is measured on the user's machine.

## Where it runs

One function decides the automatic axes everywhere: `product::choose_at_weights` (#89's
`product/plan/plan_choice`) over `choice::choose`. `ninferno-serve`'s start (`choose_served_axes`), the
`ninferno` CLI's start and `--plan`, `--plan --no-load`, the quantization rule's worth ranking
(`plan_quants`) and ninferno-ui's `/api/plan` all call it; none keeps a rule of its own for the KV
codec, the activations, the state, the ring or the chunk. The quantization is most often the user's
(`--quant`, the UI's row); the other axes are almost never pinned, so their default is the one that
serves. Where the choice cannot run (a model whose shape the plan cannot read), the engine takes the
family's defaults through `runtime::plan_family_storage`, the same function the choice takes its
defaults from. The measuring tools (`ninferno-perplexity`, the spec tuner, the maintainer apps) take
their options as given.

## The three estimates

- **Memory.** The plan without the weights (`runtime/engine/plan_dry_run.h`): the family planner's own
  bytes for the asked options, the start's ladder. A candidate fits when each stream holds the asked
  context of its own.
- **Speed.** A decode step of C rows at context n:
  `t0 + (W(C) + C n b_kv k_kv + 2 C s + C min(n, window) b_ring) / (eta_dram BW) + C 2 P / (eta_compute peak_s8) f_route`,
  peak_s8 the int8 MMA's rate; on a generation without one (Volta) the int8 route's is dp4a's (512
  operations a SM-clock) and the exact route's its BF16 tensor path's. A prompt of n tokens takes `n 2 P / (eta_prefill share peak_route) + F_att(n) /
  (eta_attention peak_bf16)`: the linears at their route's rate (share: an MoE chunk's share of the
  saturated rate, below; 1 for a dense model), and attention over the prompt, F_att(n) its flops
  (full layers over every earlier token, sliding ones over their window; Qwen 3.5, Gemma 4 and Qwen4
  by their prompt kernels' own schedule and keys, `prefill_attention_tiled_seconds`). A request of P prompt and G
  answer tokens takes the prompt so (its linears as whole chunks and a final partial one, each at
  its own rate) plus `G / decode(P + G/2)`. Decode: fitted on 49 points over four cards and three
  models, 5.2 % rms (`tests/fixtures/choice/speed_measured.json`; the test holds the code to it).
  Prefill: fitted on 82 points, six models at ~2K / 7K / 21K-token prompts on seven cards
  (`tools/fits/prefill/fit_prefill.py`, `tools/fits/data/prefill/rows.json`): from 7K tokens
  on, dense 6.4 % rms (worst 18.7 %), MoE 8.3 % (18.9 %); a request's fixed time (10-190 ms) is not
  modeled. A generation without its own prefill rows takes those of one with its BF16 tensor rate
  per SM (Volta: Turing's), else Ada's.
- **Accuracy.** KLD against the exact reference (`--activations exact`, BF16 KV, FP32 state) per
  switch, measured with `ninferno-perplexity`; the switches' terms combine as the root of the sum
  of squares (the product default: measured 0.0040, root sum square 0.0044, plain sum 0.0067), and
  the quantization's own term adds on top: how it combines with them is not measured, and under a
  root sum square a coarse quantization (0.2) made a KV codec's error look free. A value with no
  measurement takes its axis's worst measured term, never zero (an FP8 ring takes the FP8 KV
  codec's term as a stand-in).

## The rule

A candidate fits where each stream holds the asked context of its own. A drafter whose KV pool holds
fewer whole contexts than streams holds none of its own; it fits where the pool rule keeps it
(`product::pool_rule`, DECISIONS 73: that pool priced against plain decode's over the request mix),
planned as the start plans it and with plain decode at the same storages holding the context (#1349:
the RTX 4070's 12 GB hold 4 of 8 32K contexts beside DFlash, which decodes a request at 2.1x). Its
`own_context` stays 0 and `pool_contexts` says how many it holds; the pool rule, not the worth,
decides whether it is offered, and the worth only ranks it. In the ties below it holds the asked
context: the pool rule has already priced its fewer contexts. The rung that plan lands on is
priced, never a refusal by its name (DECISIONS 116): a survival rung admits the drafter too, one
stream's plan (no automatic pool) admits it at the context as its own, and the candidate's speed
and seconds are priced at the prefill chunk that rung runs where it is narrower (`served_chunk`).

**The price of context** (DECISIONS 295). On Auto's steps a start takes what its drafter leaves, so the
drafters are compared with that context, and with plain decode's. Each has a start of its own beside
plain decode, with the KV codec and the chunk DECISIONS 216 gives it (`choose_beside`); the best is
what a drafter gains over the loads, less the codec's error, less the time the request mix waits for
context (`context_wait`, in ln of the mix's time):

- six of the mix's 26 requests fill Auto's first step of 32K. Where a stream has less they take turns
  in the pool: 6/26 x ln(32K / what a stream has);
- where the pool has less for each stream than the mix's requests hold on average, every request
  waits: ln(that average / what a stream has), if it is more.

The KV codec of one drafter is not weighed against context: DECISIONS 216 orders them. An asked
context, a pinned pool and the quantization rule's rows (`Task::first_step`) have no such price.

A request's context and the drafter come before the means (DECISIONS 216). Where the candidates the
rule weighs leave a request short, every KV codec, every drafter and every prompt chunk up to the
default one is a candidate (the one exception to the gates listed below; the activations stay). Short
is: none holds the asked context at the asked streams (#1599: RTX 3090, gemma-4-31B UD-Q4_K_XL at
`--max-concurrency 8`, bf16 window rings with no rung; FP8 rings serve it), each stream gets a
shorter step than Auto's first, or no drafter has room. The steps of the quantization rule order
them (`runtime/engine/quant_rule.h`):

1. the longest asked step each stream holds of its own;
2. the longest step one request holds of the pool they share, past the asked ones by halves;
3. the storages, then the drafter, the rule weighs;
4. the worth, which prices the rougher codec's error against the narrower chunk's prompts (512, 256
   or 128 tokens, DECISIONS 197); without a reference card on the board's own estimate.

The best of them replaces the rule's own pick for a longer step of each stream, or for the drafter.
An MoE's prompts lose the most at a narrow chunk, an expert's tokens being fewer (Gemma 4 26B on an
RTX 3060: 2,600 tokens a second at 1024, 1,742 at 256, 1,125 at 128): below 256 only a drafter
without room otherwise takes one, where it still answers the usual request sooner than plain decode.

A drafter counts as on Auto's steps (DECISIONS 188): while it leaves the longest request 65,536
tokens or half of what the best plain decode has at the default chunk. Where none does, plain decode
is served (`Choice::drafterless`), and the quantization rule takes a smaller file that keeps its
drafter with half of that request in its place, at most one bit down by the label and never from 3
bits per weight to less. So it does where the larger file keeps its drafter only beside a shorter
step, or over a rougher KV cache. A file that holds its step only over a rougher KV cache gives way to
a smaller one there over a finer one that is as exact in all. More tokens within a step are no reason
to give up speed: Qwen3.8 27B UD-IQ2_XS for four requests on an RTX 3060 ran in the exact mode, 8.7
tokens a second for 31.4, when the most tokens decided. A
candidate's context is its own, else the context of the survival rung its plan serves (`OwnContext::survival`, which `holds()` never
reads), priced at that rung's narrower prefill chunk. The choice settles on the largest asked step the
pick holds, else on its served context, and scores the candidates again at the step before the worth
breaks ties. The why says which case it was ("the candidates the rule weighs hold no ...: the best that
does beyond them", or "no candidate holds ...: the best of those with the longest request"), and calls
a pool the streams share "one request holds up to ..."; below the asked context the plan's survival
rung warns as before.

Among the candidates that fit, the largest worth `-ln(T) - lambda * KLD` wins (`T` the seconds of the
request mix, the geometric mean of the short and the long request weighted 20 : 6, DECISIONS 73;
`lambda` 25: 0.001 KLD is worth 2.5 % of a request's time). Where two candidates cost about the same, the more accurate
one wins; where one is much faster, it wins. Ties: the longer own context, then the listing's order.

A server of several streams runs every load up to them, so `T` with a drafter is plain decode's over the mean of what the drafter saves at
one, two, four ... and the asked streams, the asked ones for half of ln and the others for the other half (`server_loads`, `load_weight`, 390; `load_price` ranks the drafters so).
A drafter that its load table turns plain at the asked streams is worth what it saves below them. One that answers the mix sooner than plain
decode's best is served over whatever KV codec it has room for: each request's own context comes first, then speculation, then the codec's
error. Within the speed estimate's resolution (below) the more accurate one still wins, plain decode's too.

`choose` decides at one quantization: a listing row's weights. Which row a listing serves is the
quant rule's (`runtime/engine/quant_rule.h`), weighed by worth where the quantization curve decides
(`product/plan/plan_quants.cpp`, below): one place, the product's, for every caller.

**What λ means in answers.** A first calibration of KLD against lost answers (Qwen3.5-9B GGUF,
2026-10-25): full MMLU-Pro (12,032 questions) and GSM8K (1,319) runs at temperature 0, two runs a
quantization (Q8_0 on the RTX 5070 Ti and 4090, Q4_K_M on the 4090 and 5070 Ti, UD-IQ2_M twice on
the 4090), `ninferno_eval` through `ninferno-serve`. The mean reproduces within 0.2 points (MMLU-Pro
Q8_0 60.88 / 60.67, Q4_K_M 60.13 / 59.97, UD-IQ2_M 56.32 / 56.28), single answers do not (two runs of
one configuration differ on 10-11 % of MMLU-Pro questions: the batch order of 8 concurrent requests
moves the bytes under fast). Against Q8_0, with the quantization terms above: Q4_K_M loses 0.73
points for 0.0172 KLD (0.042 a 0.001), UD-IQ2_M 4.48 points for 0.114 (0.039): about **0.04
MMLU-Pro points per 0.001 KLD**. At `lambda` 25, 0.001 KLD is worth 2.5 % of a request's time, so
one MMLU-Pro point (about 0.025 KLD) is worth about x1.87 of it. One family and one model so far:
the KLD of another family is not on the same scale (Gemma 4's terms are two orders larger for the
same switches), and its calibration is measured before its terms decide.

**Gates.** A constant decides only once it rests on two lab cards (principle 4); until then the
choice falls back and says why. `choice_constants.h` holds the gates:

| Gate | Holds | Closed: what stands |
|---|---|---|
| `kReferenceCards` row's `kv_two_cards`, `exact_two_cards`; each `kKvReadFactor` and `kKvSmRate` row's `cards` (`kv_decides`) | the generation's KV read factors (the KV codec, each codec by its own row) and exact-route factor (the activations) | the family's defaults; under `kv_two_cards` alone the KV codec is decided and the activations stay `fast`, and a codec whose own row rests on one card (or is carried from Ada) stays only as the default or a pin |
| each `kKldTerms` row's `cards`, `kQuantKldCards` (`accuracy_decides`) | the KV codecs' and the int8 activations' terms (model constants, or a generation's own row), the quantization curve | the quant rule's largest and the family's defaults (automatic KV codec, `--activations fast`) |
| `KldTerm::family`, `kQuantKldFamily` | the families the switches' terms (Qwen 3.5 dense and MoE; dense decoders: FP8 KV and fast, Qwen3-8B on two Ada cards and a Blackwell one) and the quantization curve (Qwen 3.5 dense) were measured on | another family (Gemma 4, gpt-oss, Nemotron-H) keeps its defaults; a family with switch terms but no curve (Qwen 3.5 MoE, dense decoders) keeps the quant rule's largest |
| `kMoeChunkTwoCards` | the MoE chunk shares | the default chunk (1024) |
| `Gates::typed_resolution` (default true), `kDecodePredictionError` (`cards`), `kTransferredDecodeError` (`cards`, `card`) | the resolution of a comparison the resolution rule weighs (the best worth against a candidate), typed by the wider of the two estimates' bases (`resolution_of(board, estimates)`, #618; each candidate's `Scored::decision_basis` on the reference card): `own` where both are Own and the board's generation has a `kDecodePredictionError` row (Ada, Blackwell gb20x); `transferred` where either is Transferred: the generation's `kTransferredDecodeError` row where it has one (ga10x, Turing, Volta: Ada's rows carried onto it), else (a generation with its own error, an estimate on a weight class or a row not measured on two of its cards) the largest measured carry, assumed; `unmeasured`, the same assumed number (`kUnmeasuredCarryDecodeError`, a label, not a bound), for lent estimates (a compute capability with no generation row) and for a known generation with neither row (ga100, Thor; Hopper and GB100 are lent rows). It is never narrower than the Own band its estimates rest on or are carried from. A band decides (`Resolution::decides`) only on a row of two or more lab cards: Ada's own rests on three, gb20x's on two, each carry on one (RTX 3060, RTX 2080 Ti, Quadro GV100: one board's residual, the basis of a `route_rules.h` `ScaledFromOneBoard` rule), the assumed number on none. A comparison whose band does not decide is resolved at its Own floor (`Resolution::floor`, `resolution_width`; `Scored::weighed_at` records the width each candidate was weighed at), never beyond: widening alone would not be conservative (a wider band lets a slower, more accurate candidate displace the best worth, up to 72 % slower at the largest carry), and falling back to the best worth would let a one-card point estimate decide below the floor, within which the estimates are indistinguishable. A moved pick is never dominated on both axes by an eligible candidate. `Choice::resolution` and `resolution_basis` report the best worth's own band, `resolution_decides` whether it decides at full width, `resolution_floor` its floor; the worth still ranks by point estimates. `choose()` sets it only when `reference_of()` finds a reference card (`kReferenceCards` holds Ada and Blackwell GB20x; a compute capability with no generation row is given a lent one). So the served `resolution_basis` is `own` (Ada 0.0226, GB20x 0.0170) or, where the best worth reads a one-card row, a carried row or an unmeasured class, `transferred` (0.5447, not deciding: resolved at the generation's Own floor) on Ada and GB20x, `unmeasured` on a compute capability with no generation row, and `none` with resolution 0 on every other board, whatever its generation | closed (`false`, a test switch): the one number of the reference card's generation (`worth_band`: its `kDecodePredictionError`, 0 where it has none), basis `own` for a known generation, `transferred` for a lent one, weighing every comparison whatever its estimates rest on |

The switches' terms are per family: Qwen 3.5 MoE (Qwen3.6-35B-A3B) loses 3.4 times dense's KLD
to INT8 KV (0.0033 against 0.00095) and more to fast (0.0049 against 0.0039), so one family's terms
never decide for another (they are shown, marked as borrowed). The MoE terms rest on the RTX 4090
and 5070 Ti (within 6 %); it has no quantization curve, so its quantization stays the quant rule's.

The KV codecs' terms, the int8 activations' term and the quantization curve agree across the two
generations measured (RTX 5070 Ti and RTX 4070 Ti / 4090: KV within 13 %, the curve within 2 %,
activations 0.0039 / 0.0040) and are model constants on two cards. The activations' term became
one only with ggml's MMQ prefill summing its q8_1 blocks from the codes: before, the boards that
prefill on it (RTX 4090, 4070 Ti, 2080 Ti) lost 0.030 KLD (top-1 95.8 %) on the min-term formats of
Qwen3.5-9B Q4_K_M, 7.6 times the W4A8 tiles' 0.0039. A generation's own row (`KldTerm::generation`)
overrides the constant where a generation's routes differ. The state's and the ring's terms only
price the candidates they follow (they are not decided), so they do not gate.

Today Ada decides (its reference card's factors and every term above rest on two cards); Blackwell
GB20x decides the KV codec (its BF16, FP8 and K8V4 factors rest on the RTX 5070 Ti and 5090; NVFP4,
whose SM rate the two cards read 6.4 % apart, stays the default or a pin) and keeps
`--activations fast` (its exact-route cost is not the flops law kExactComputeEta prices, #851); Turing keeps the family's defaults (its
factors rest on one card). On Qwen3.5-9B Q4_K_M fast's
0.004 KLD is worth less than exact's time (+34 % on the RTX 4090's mixed workload; `lambda` 25 sets
the break-even at 0.012): fast. The chunk shares rest on two Ada cards, so an MoE's chunk is decided
on Ada too.

**What a decision reads.** The KV codec and the activation precision change the output bytes (tier
B1 of [Deterministic decisions](deterministic-decisions.md)): they may not read a board's clock or
bandwidth. So T is priced on the generation's *reference card* (`kReferenceCards`: the mean of the
generation's lab cards), never on the board itself: every board of a generation decides the same,
and a board's own facts feed only the estimates a caller shows. The reference is a declared mean,
not a PCI board: its prefill uses the generation's tile laws and its MoE decode the measured kernel
pair. The planned board's route queries and their availability affect only the displayed board
estimates, never the reference prices or their uncertainty (#930). No donor PCI identity or route
table is assigned to the mean. The reference card decides only
where the KV read factors and the exact-route factor were measured on two lab cards of the
generation (principle 4); elsewhere the family's defaults stand (the automatic KV codec,
`--activations fast`), and the choice says so. Ada has them (RTX 4070 Ti and 4090: KV factors within
6 %, exact within 20 %); Blackwell GB20x has the KV factors on two cards (RTX 5070 Ti and 5090,
DECISIONS 82) but no exact-route factor; Turing has one lab card. A reference card decides only for
the compute capability its lab cards share (DECISIONS 83): the GB10 (12.1) lies in gb20x's row,
whose lab cards are 12.0, and keeps the family's defaults (gate `reference_other_capability`: the
KV codec, the quantization by the rule, the drafter by the profile, and no MoE chunk decided there).
Within one capability every board decides the same, even where its own DRAM bytes a SM-clock lie
outside the lab cards' span (the RTX 4060 and 4070 above it): the byte class reads no continuous fact
(B1), and the estimate, priced on the board, shows the difference.

**Auto's steps.** Each own-context step (`quant_own_targets`: min(native, 32K), 16K, 8K) is tried
above the quality floor before any quantization below it. The steps are the rule's own, not the
user's ask, so a start does not settle on one that plain decode holds alone: it goes on to the first
shorter step a drafter holds, and serves the drafter from there where it beats plain decode there
(DECISIONS 188; RTX 5070 Ti, Qwen3.8 27B UD-IQ3_XXS, four streams: 32K each without a drafter, 16K
beside one that decodes 1.9 times as fast). The pool stays shared, so one long request may still take
most of it: a start does not go down for a drafter whose pool holds neither a request of 64K tokens
nor half of the longest one without it (`kDrafterKeepsRequest`). A pool the user pinned (`--kv-capacity`) is the
streams' whatever context each takes, so there is no step to go down to: the worth is between the
candidates whose plan fits beside it. Where no drafter has room on any step, the
walk is taken once more with the drafters at narrower prefill chunks (`kNarrowChunks`: 512, 256 and
128 tokens a call, whose working memory is smaller), and the worth prices their slower prompts. That
chunk rests on the estimate of an idle card, so the start takes a wider one where the memory it
measures beside the weights has room for it (`chunk_narrowed_from`, DECISIONS 197). The
quantization rule compares its rows by the longest step each holds, whatever holds it
(`Task::first_step`), and the row it picks is planned at its start's choice. Where the worth decides, a narrower KV
codec is a memory lever of its own: at a step where the largest quantization fits only with it,
that pair is taken before the next step; under the family's defaults only the automatic codec
counts.

The quantization's own term is the measured curve `kQuantKld` (Qwen3.5-9B GGUF against Q8_0:
Q6_K 0.0063, Q5_K_M 0.0106, Q4_K_M 0.0193, IQ4_XS 0.0285, Q3_K_M 0.068, UD-IQ3_XXS 0.107, UD-IQ2_M
0.161, UD-IQ2_XXS 0.334), interpolated in log KLD over bits per weight for other quantizations
(marked as not measured); above Q6_K it falls on a straight line to 0 at Q8_0's bits, and any
model's Q8_0 is its own reference (0). Since #618 step 9 it holds one curve per measured model:
Qwen3.5-0.8B, 2B, 4B and 27B beside the 9B's, each point keyed by the model's weights
(`ModelFacts::params`). A model reads its own curve (`kQuantKldModels`); a model of the family with
none, and another family, read the 9B's. The 9B's points rest on two cards; the others on one,
where `kQuantKldModels` records the model's Q8_0 reference NLL (KLD is a model constant: the 4B on
two cards within 0.1 %). `ninferno-perplexity --reference-model NAME` checks a new run against it
under the curves' protocol, within `kQuantKldReferenceNllTolerance` (1.2e-4 nats per token, one
measured card-to-card pair of the exact route), and exits 3 beyond it (#915). GB20x lies beyond it
against the 4B's GA10x row (+1.8e-4; Ada gives GA10x's bits on the dumped window): the card computes
the same Q8_0 product otherwise, by its tensor cores or its compiler's sm_120 lowering of the same PTX
(the sm_89 PTX JIT-compiled on an RTX 5090 gives the RTX 5090 build's bits, #921). Volta lies beyond
it too (the 9B against its Ada row, -1.5e-4, not traced). A GB20x run is expected to pass only
against a row recorded on GB20x (today the 27B's; not yet measured). The check covers the Q8_0 forward
alone, so a one-card model's quantized points are its card's arch until another arch re-measures
them. A model of the family with no curve of its own, within the measured sizes, takes the 9B's
label as a transfer where every measured size agrees within the answer noise (0.005 KLD: Q6_K,
UD-Q5_K_XL, Q5_K_S; DECISIONS 86), and a transfer decides as a measurement does. The answer scale
stays the 9B's:
another model's measured file is not calibrated on it. A point is the measurement of one file
(the 9B's: `unsloth/Qwen3.5-9B-GGUF` revision 3885219b, each point's SHA-256): a quantization's term says
`measured` only on those files at its bits (`QuantOption::files`, spec::weights_identity of a hub row's
digests, an artifact's recorded base inputs or a fetched GGUF's); the same family's label at the same
bits on other or unknown files takes the same value as a `proxy` (#299: another repository's
Q4_K_M is another quantization). The value, and so every decision, is the same either way; the term's
`evidence` (`measured`, `proxy`, `interpolated`, `stand-in`, `reference`: any Q8_0 is 0 against itself) says what it rests on. Where the worth decides, the plan weighs the quantizations
of the quant rule's tier (`runtime/engine/quant_rule.h`: the own context per stream it reached, the
same side of the 3.5-bit floor, `below_quality_floor`) by the worth of each one's own choice, a tie
to the rule's order (more bits, then more bytes, then the smaller label), and the rule line says
which was the largest (`rule_code` `best_worth`). Only where every supported row's bits are known:
a row of unknown bits has no place on the curve and would look exact. With the gate open, on the RTX 4090 and 4070 Ti
Qwen3.5-9B takes UD-Q5_K_XL where the largest that fits is UD-Q8_K_XL or Q8_0: Q8_0 costs about
26 % more time per request than Q6_K for 0.003 KLD, and Q4_K_M saves 20 % for 0.012 more. Elsewhere
the rule's largest stands, but of two files with the same estimate, UD-Q8_K_XL and Q8_0 on every
curve, `fast` takes the smaller (DECISIONS 364).

The ring and the recurrent state follow the KV codec and the activations (`coupled_storages`, the
owner's rule): the sliding rings in the KV cache's kind (FP8 under any narrower KV codec where the
family's rings take FP8: Gemma 4 and the dense decoders; else BF16), the recurrent state one step
finer than the KV cache (FP32 under BF16 KV, FP16 under a narrower one, FP32 under exact). A flag
(`--sliding-kv-dtype`, `--state-dtype`) pins either. Their other values are scored beside the
chosen candidate (never chosen) so that `explain` can show them.

**The prefill chunk.** An MoE's prefill grows with the tokens each expert takes from a chunk
(chunk x experts per token / experts), along one curve across models and cards: Gemma 4 26B-A4B on
the RTX 4070 Ti and 4090 and Qwen3.6-35B-A3B on the 4090 lie within 6 % of `kMoeChunkShare`
(0.635, 0.813, 0.952, 1.0 at 16, 32, 64, 128 tokens per expert; 1.055 at 256 and 1.08 at 512 by
Inkling 2 and Nemotron, DECISIONS 439); decode does not move. A dense
model's prefill moves under 5 % from 512 tokens on. So an MoE's candidates take the chunks 1024,
2048 and 4096 (the widest: the ladder may still narrow it); a prompt fills only its own tokens of
a chunk, so with a 2048-token request alone the 2048 chunk is the widest that pays, and a
wider one only costs workspace; the request mix's 24K prompt fills 4096 (a 32K ask on the Ada
reference card takes it). A chunk has no accuracy term (under `--activations fast` where a
prompt is cut may move the answer's bytes, not its error), so it is decided by speed on the
reference card alone, behind its own gate, not the accuracy one.

**The drafter.** Speculative decoding is one more axis: plain decode, or each drafter the model
carries and the serving Engine runs (an MTP head, a DFlash drafter), each at the configuration its
speculation profile chose (the lab's measured pair for these weights on this card's generation, the
pair group's, or a published profile: `src/spec/`). Its memory, the drafter's weights and a DFlash
drafter's state, enters the plan (`product::attached_drafter_memory`), and its measured gain
multiplies the decode speed while its load table lets the asked streams speculate
(`DrafterOption::plain_from_streams`). Where the load table bounds the depth below the
configuration's at the asked streams, the gain is the bounded depth's, one request measured
(`DrafterOption::load`, `spec::measured_gain`; #303); a depth the profile did not measure (a
published profile lists only its choice's) counts none, and at such a load the drafter is not
weighed (`DrafterOption::measured_at`), as for a gain published without its speeds. Under load the
verify of the streams' rows together costs more than one request's, and the round cost prices it
where a profile carries the price (`Profile::joint_scale`, R_1 / R_C of the depth in force at C
streams, each the lab's sections averaged as the estimate averages a round; `DrafterOption::joint`,
`price_source_at`): the gain counted at C streams is the bound's one-request gain times that scale,
held to the least gain priced at a smaller count (the gain never climbs back as the load grows), and
an entry whose bound or whose option is unmeasured supplies nothing (the estimate does not count the
drafter there, and the plan says the same). The plan's `chosen.drafter_gain` names the supplying
count and its scale, or says the gain is a ceiling. Reach, stated plainly: a count is priced at
C = 2..`spec::kPricedStreams` (8) streams where `streams x (depth + 1) <= spec::kMostPricedRows`
(64), so any depth up to 7 at 8 streams. The price is the law of a step (`spec/round_cost.h`,
DECISIONS 193): the matrices of every pass at the route analyzer's price over the rows it decodes,
the experts its rows read, a shared expert beside them and not after them (DECISIONS 327), and a few
constants that are the same for every card and model. It is
taken on the asking card's rates and the target's own facts, whatever card and quantization the
profile was measured on, so a profile selected on another card's record carries it too. A card whose
rates are not known, or one without tensor cores (the GTX 16 boards), has no price, and there the
gain under load is a ceiling. `tests/test_spec_step_exam.cpp` holds the law against the lab cards'
steps of one to eight requests. Known gap: re-selection
for another mode keeps no price. It changes no output (greedy
verification), so it has no accuracy term: between plain decode and a drafter the worth weighs the
drafter's speed against the context its memory takes. The drafter is weighed
(`Choice::drafter_by_worth`) only where the worth decides, the profile's own drafter's gain is
measured at the asked streams (`DrafterOption::measured_at`) and something else is left to weigh. A
drafter whose gain is not measured there (the `*` profile, or a load bound measured at no depth)
would weigh a gain of 1 and lose to plain decode on memory alone: it is left out of the worth on
its own (`Choice::drafter_not_measured`, `why_code` `unmeasured`), and where it is the profile's own
choice, that choice stands (#1330: one unmeasured DFlash2 no longer keeps a measured MTP from
being weighed). A faster drafter the asked context leaves out is listed with its gain. `--spec` pins
the axis. The axis's default (what stands where the worth does not decide it) is the drafter whose price
over the server's loads is highest (`product::load_price`: the pool rule's price at 1, 2, 4, ...
and C streams, C for half of it (390), with every request held, each option at its own served table, over the whole mix;
DECISIONS 117, 334, #1412), where every option is priced at every load. Under `--expert-offload` each
option's price has the misses of the expert cache a start with that drafter has (`product::offload_price`,
DECISIONS 341). Without the flag both starts, the whole model on the card and the offload, are
chosen and planned by themselves, and `product::offload_reason` takes one (DECISIONS 469). Where the worth decides the axis, it decides plain decode against
drafting (its memory priced), and among the drafters that beat plain decode by worth the load price
decides (`why_code` `lower_over_loads` for the others). None is served that is priced more than 1 %
slower at the C streams asked for than another one or than plain decode, whatever it wins below them
(`spec::first_over_loads`, 390; `slower_as_asked`). On Auto's steps the context each leaves is
weighed too ("The price of context" below). The profile's own stays where an option is
not priced and where none is strictly faster.

Where the chosen configuration does not fit at the start (a DFlash drafter's workspace, a deeper
round's graphs), the server, the CLI and the plan without the weights take one order
(`product::fit_fallbacks`): the profile's fit fallback, then the deepest shallower draft, then the
model's own MTP head, else plain decode; with an automatic KV pool, `product::pool_rule` keeps a
drafter while it leaves as many whole contexts as the streams asked or its own pool prices at
least plain decode's over the benchmark's mix at every load the server runs (DECISIONS 80, 114),
else the MTP head where its pool does, or, where the facts do not price it, where it holds four
fifths of plain decode's contexts (DECISIONS 80), else plain decode. A drafter that leaves an
automatic context below 8,192 tokens gives way wherever the head or plain decode holds that much,
whatever its price (DECISIONS 353).
Plain decode that serves in a drafter's place is the start `--spec none` makes: the KV codec, the sliding
rings' one, the recurrent state and the prefill chunk the same choice takes without a drafter
(`StartAxes::plain`, #2376), and the pool rule weighs it so. The ones chosen beside the drafter paid for its
memory. Only the activations stay. Where that start does not fit at all, plain decode keeps the drafter's axes.
The plan is drawn again at the
choice's drafter (`product::plan_at_choice`), so the plan, the CLI and the server start the same
configuration. The server thinks by default; each request runs its own thinking flag's
configuration (`--spec-select thinking`) only where the profile's measurements say the other
flag's requests gain at least 3 % from it (`product::per_request_pays`; a pair's tokens per round
agree within 1.8 % across cards and 2.3 % across quantizations of 4 bits or more), else every
request runs the default's.

## Explaining

`explain` lists, for each axis, every other value with the chosen candidate's other axes kept: its
own context, decode and prefill speed, KLD, worth, and why it lost:

| `why_code` | Meaning |
|---|---|
| `no_fit` | it does not hold the asked context per stream |
| `lower_worth` | it fits and its worth is lower |
| `outside_resolution` | under a pick moved by the resolution rule: its worth is above the chosen, but it is slower than the best worth by more than the resolution, the width of its own comparison with the best worth (#618: a band that does not decide at its Own floor), so the rule does not weigh it (it may even be more accurate) |
| `within_resolution` | it fits and loses by no more than the estimate's uncertainty about the two: the smaller of the worth's resolution (`Choice::resolution`, typed by `Choice::resolution_basis`, #618, the band of the best worth's estimate: the board generation's own decode error, `kDecodePredictionError`, basis `own`, where it is Own; else the measured error of carrying Ada's rows onto it, `kTransferredDecodeError`, basis `transferred`; else the largest of those carries, `kUnmeasuredCarryDecodeError`, assumed; see `resolution_of`. A comparison with a Transferred or lent estimate on either side does not decide and is resolved at its Own floor; `explain` labels an alternative by its own comparison's band. `choose()` applies it only where a reference card exists, so today `own` on Ada, `unmeasured` on a compute capability with no generation row, and 0 with basis `none` on every other board; see the gates table) and their speed difference (configurations running nearly the same kernels err alike). Indistinguishable within the estimate, the point estimate decides (#301); a gap of accuracy beyond their speeds' difference stays `lower_worth`. The one exception is the best worth itself: when a strictly more accurate candidate lies inside the resolution of it, that one is chosen (DECISIONS 75), and the best worth and any other candidate inside its band are `within_resolution` with a positive `worth_delta`. The best worth is always listed: where it differs from the chosen on several axes, once, under the first, its `value` naming each differing value joined by ` + ` |
| `tie_context` | the same worth; the chosen keeps more context per stream |
| `tie_order` | the same in every respect; the listing's order |
| `default` | a gate is closed: the family's default (or the default chunk, the profile's drafter) stands |
| `unmeasured` | a drafter's gain is not measured on this card: the speculation profile's choice stands |
| `lower_over_loads` | it beats plain decode by worth, and another drafter that does prices higher over the loads the server runs (1, 2, 4, ... and C streams, DECISIONS 117) |
| `less_context` | it gains more than the chosen drafter, and not enough for the context its start leaves the requests or for the rougher KV codec it needs (DECISIONS 295) |
| `slower_as_asked` | it gains more than the chosen drafter over the loads, and is priced more than 1 % slower at the streams asked for (DECISIONS 390) |
| `coupled` | a ring or state value: it follows the KV codec and the activations |

A caller re-runs `choose` with another task (context, streams, request shape) to show what an input
changes.

`record_choice` records the inputs to one choice for `replay_choice` to evaluate without a device,
model file or registered selector. Schema `ninferno-choice-replay/6` includes the longest request a
candidate's start takes and whether the task is a row of the quantization rule (`pool.longest`,
`task.first_step`, DECISIONS 188), since /5 the pool the pool rule
keeps for a drafter of no own context (`pool`, #1349; with the admitting plan's narrower `chunk`
where it has one, DECISIONS 116, absent in older records), and since /4 the prefill and MoE
route answers for every query made, as well as the storage and capacity answers. An absent callback
is `null`; an installed callback that was not asked has an empty list. `Unknown` kernels and empty
MoE answers are recorded answers. The prefill key includes every linear field, token count and
activation mode; the MoE key includes row count and activation mode. A repeated query whose answer
changes cannot be recorded. Missing answers raise `ReplayIncomplete`; malformed records and older
schemas are refused, so an older record must be captured again. Constants remain those of the
replaying build; the replay never fills a missing route from that build's selector (#931).
