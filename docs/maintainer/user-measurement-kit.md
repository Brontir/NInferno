# User measurement kit

The lab measures a few cards, and the plan prices every card from its facts
(`docs/maintainer/gpu-facts.md`). The kit lets a user check those prices on a card we do not have. One
command measures what our stands measure and records it beside what the plan predicts for the same
start, in one file the user can send us. Nothing in the kit feeds a decision. A submission is
evidence that a maintainer reviews: the validator says which estimates it confirms or contradicts.
A contradiction is fixed in the model from facts, after it is reproduced, and never by fitting a
constant.

## The command (user side)

From a release, one command measures everything this card can run, for hours:

    ninferno-kit            # = measure.py --full on the release's own ninferno-serve

`ninferno-kit` passes its options on, and adds `--full` unless one of `--budget-minutes`, `--models` or `--max-models` asks for a shorter run (`--models-file` does not: it names another set). It is the Linux release's; on Windows, from the unpacked release: `python share\ninferno\kit\tools\kit\measure.py --bin bin --full`.

From a source tree or with options:

    python tools/kit/measure.py --bin DIR [--full] [--budget-minutes 30] [--models auto|ID,...] [--models-file PATH]
        [--device N] [--passes 2] [--hard50] [--spec-tune SECONDS] [--routes] [--route-passes 2]
        [--switch-factors] [--kld] [--no-prefetch] [--out FILE] [--yes]

- **`--bin DIR`** holds `ninferno-serve`: a release or a build. `ninferno-serve spec-tune` and `ninferno-serve route-tune` are the speculation tune and the route tuner, run through the dispatcher on this GPU's engine. A build's own `ninferno` beside it is used for the spec tune.
- **`--full`**: every model of the set whose plan fits the card, plain passes, `--hard50`, `--spec-tune 1200` and `--routes`, under a 24-hour budget. The options given beside it keep their values (spelt in full: the kit takes no abbreviated option).
- **`--routes`**: the route sweep, below.
- **`--switch-factors`** and **`--kld`**: the quantities the configuration choice is gated on, below. Neither is part of `--full`; a lab card of a new generation runs `--full --switch-factors` ([validation-protocol.md](validation-protocol.md)).
- **Requirements:** Python 3.9+ standard library only, on Windows or Linux. `CUDA_DEVICE_ORDER=PCI_BUS_ID` is set and `CUDA_VISIBLE_DEVICES` dropped, so `--device N` is the N-th card by PCI bus id. Every `nvidia-smi` call names that card by its bus id, never by nvidia-smi's own index, which can follow another order.
- **Downloads:**
  - The models are fetched through `ninferno-serve --prepare-only` into the user's hub cache, one after another in the set's order. They are measured with the ones already in the cache first, so with a finite budget the cache decides which chosen model is left out.
  - A model is measured once its own fetch ended, while the next ones download. `--no-prefetch` fetches all of them first.
  - A conversion is the host's work. Each plain, hard50 and spec run records `fetch_beside`, whether a fetch was running beside it (R8 notes it). The route sweeps run after the last fetch, since their small widths time the host's launches.
  - A fetch needs free on the hub cache's disk what it writes: the source weights where the hub does not hold them, the converted artifact (about the weights' bytes again) where it is not there, and 4 GiB. Else it is not started (a full disk would break the runs beside it).
  - The fetch runs on the measured card (`--device`). When the run ends, for any reason, the queued fetches are cancelled and every running one (the background fetch, a spec tune's drafter fetch) is killed.
  - The kit states what it will fetch and asks first (`--yes` skips the question).
  - A model whose fetch fails is not measured; the others are.
  - Downloads are outside the budget.
- **Budget:** it counts GPU time only. A model's passes run whole or not at all, and what the budget skips is recorded.
- **Progress:** each step prints as `[step i/N, used of budget] what`.

## What it runs

1. **Card facts.**
   - From `nvidia-smi`: name, PCI bus id, driver and driver model (WDDM/TCC), VBIOS, memory, power limits (current, default, maximum, enforced), maximum and application clocks, PCIe link, pstate, the clock event reasons now.
   - Fields are probed through `--help-query-gpu`: `clocks_event_reasons.*` on drivers 535 and newer, `clocks_throttle_reasons.*` before. An N/A value is kept as unknown, never as a pass.
   - The plan's `device` block.
   - The OS, the CPU, the RAM, and AC or battery (Windows `GetSystemPowerStatus`, Linux `/sys/class/power_supply`; a host without a battery is on AC). An unknown power source gives no verdict.
2. **Model set.**
   - `tools/kit/models.json` (versioned; its hash goes in the result) lists `{id, repo, quant, context}` in priority order. The last entry is small, so every supported card yields a row.
     A lab run can pass its own set with `--models-file` (the same format; its hash goes in the result, and in place of its file name only `"custom"`), e.g. the largest checkpoints and their small quantizations on one card. Such a set promises neither a small last entry nor lab hard50 references (a model without one is judged "no reference").
   - Each entry is planned on this card with `--plan --no-load --json` and the exact flags of the start (`--max-context C --max-concurrency 1 --spec none`).
   - The first `--max-models` (2) whose plan fits are measured.
3. **Per model, plain** (`--spec none`): `--passes` starts (2, a restart each, so a pass never reuses another's cache). Each start:
   - Records its `choice |` line and `/v1/models` (decision fingerprint, speculation).
   - Records the compute processes before and after.
   - Holds a 5 s idle window under telemetry.
   - Sends a warm-up request.
   - Measures the chat template's overhead, then sizes each timed prompt on its own slice of text: up to two
     probes per slice, each led by its own nonce line so nothing of a probe is reused.
   - **Decode:** `--prompts` (3) requests at the plan's decode depth (`choice.chosen.depth`), each answering `depth/8` tokens (32..256). Decode = `(predicted_n - 1) / predicted_ms`, from the server's own `timings` (serving.md).
   - **Prefill:** `--prompts` requests at the choice's typical prompt (`choice.task.prompt`, the length `prefill_tok_s` is priced at). Prefill = `prompt_n / prompt_ms`.
   - Every prompt is a distinct slice of the long text `tools/bench/perf_matrix.py` uses. A request with a reused prefix (`cache_n > 0`), or a decode request whose answer ended before half its tokens, is kept but excluded.
4. **Telemetry:** `nvidia-smi --query-gpu=... -lms=500` for the whole start, columnar:
   - SM and memory clocks, temperature, power, utilization, memory used, pstate and the clock event reasons;
   - a mark per window (idle, warm-up, `decode i`, `prefill i`).
5. **Optional:**
   - `--hard50` runs `tools/bench/hard_set.py` against the plain start (as the lab's `q_hard`). With 50 items, the binomial standard error is about 7 points: it can show a gross failure, never a quality difference. Its budget estimate is 50 answers of about 1100 tokens at the plan's decode. Qwen3.5-9B Q4_K_M on an RTX 4060 Ti took 18 minutes. The run records the question set's SHA-256.
   - `--spec-tune S` runs `ninferno spec-tune <artifact> --budget-seconds S --publish ... --measured-on "<card> user-kit"`, the run our stands publish registry entries from, under telemetry (one window, `spec-tune`, and the compute processes while it runs and after). Where the registry has lab pairs of the repository and quantization, it runs their configurations (`--configs`), so the pairs' acceptance and the plan's round costs can be held to it: they draft through the proposal head (`+head`) as the default menu does, where the model has one. Beside the tune the run records:
     - the `--spec auto` plan's `plan.speculation` (`basis`, `source`, `served`, `by_thinking`, `fallbacks`, `notes`, and `round_cost`: what a round of each configuration costs in the resolved profile, in plain decode steps; serving.md);
     - the drafter manifest beside the artifact (`<artifact>.speculation.json`): the engine family and each drafter's kind and status, its repo@revision only when the registry declares that repository (else `other`); no profiles, no paths;
     - the target's identity: the hub revision and the SHA-256 of its weight files, hashed from their bytes (about 10 s per 5 GB; `blob_matches` says whether the hub's blob name agrees), the key of the registry's pairs.

6. **Route sweep** (`--routes`), per model, after every model's other runs: what route each of the model's projections takes on this card, and what every other route would cost there.
   - A start with `NINFERNO_ROUTE_RECORD` records the problems the engine runs for the model, every problem that reaches the generic path once. It serves one decode and one prefill request.
   - `ninferno-serve route-tune` then runs over them `--route-passes` times (2), on this card alone.
   - Each pass keeps:
     - every timed (problem, T, route), with its median in microseconds;
     - the route the production path selects there (`--selected-out`), under the problem's own compute class: an `a16` problem is judged on the 16-bit path (the exact mode's, or a format kept A16), never on int8 routes;
     - the route table the tuner would write;
     - telemetry (one window, `route-tune`).
   - About two minutes a problem a pass; a model records ten to twenty problems.

7. **Switch factors** (`--switch-factors`), after every model's other runs: the lab's switch-factor
   run on Qwen3.5-9B Q4_K_M (the set's `qwen35-9b-q4km`).
   - Six configurations, each a `switch` run: INT8, BF16, FP8, K8V4 and NVFP4 KV under `--activations fast`, and INT8 KV under `--activations exact`.
   - Each is planned and started with `--kv-dtype` and `--activations` pinned, at `--max-context 90112`: the plan decodes at a quarter of it, the lab's 22K-token depth. When a configuration's plan does not fit there, all six run at the model's own context.
   - Each is measured as a plain run: `--passes` starts, decode at the plan's depth and prefill at its typical prompt, under telemetry.
   - About 40 minutes.
8. **KLD terms** (`--kld`), per measured model: `ninferno-perplexity` on the lab's corpus (`eval/corpora/perplexity-1m`, `--quick`, context 4096, stride 2048).
   - The reference is the exact route with BF16 KV and an FP32 state (`--kld-out`).
   - Each switch alone is scored against it (`--kld`): INT8, FP8, K8V4 and NVFP4 KV under exact, and the fast activations with BF16 KV.
   - Then the pair a default start of the model takes on this card, where it switches both (`pair`, e.g. `int8+fast`): the terms above never score the two together.
   - Every term reports its worst token beside the mean: how far the token the measured model likes best lies under the reference's best (`worst_token`: nats, stream, position). One wrong product among thousands of tokens does not show in a mean. In a repository build `ninferno_fast_against_exact_real_test` asks the same of whole answers, for every KV format with fast.
   - Beside each term the run records the plan's term for the same switch (`--plan` with the switch pinned: its KLD, and whether a lab measured it).
   - It needs `ninferno-perplexity` beside `ninferno-serve` and the source tree's corpus: a build, not a release. The reference's logits file is deleted after the run.
   - Lab-only for now: a build's file is refused by P1, so a `--kld` file passes the validator only with `--any-build`, never the CI job of `docs/performance/user-runs/` ([validation-protocol.md](validation-protocol.md)).

## The result file: `ninferno-user-run/1.minor`

One JSON object. An additive change bumps the minor version. The validator accepts the minors of
major 1 it knows (0 to 5) and refuses a newer one, and any key `measure.py` does not write.

| Field | What |
|---|---|
| `schema` | `"ninferno-user-run/1.5"` (1.1 added the spec and hard50 runs' fields below and `pci.device_id`; 1.2 the `routes` runs and `fetch_beside`; 1.3 `kit.models_file`; 1.4 `ninferno.build`, `ninferno.engine` and the `switch` and `kld` runs; 1.5 a `kld` run's `pair` term and `worst_token`) |
| `kit` | `{version, models_version, models_sha256, models_file}`: `models_file` `"custom"` for a `--models-file` set (its name is not recorded: a file name can name the user; `models_sha256` identifies the set), `null` for the built-in set |
| `created` | UTC time |
| `ninferno` | `{version, build, engine}`: `version` the first line of `ninferno-serve --version`; `build` the build section of `ninferno-serve --build-manifest` from the engine that runs on the card (`version, git_commit, arch, arch_specific, cuda_architectures, embed_ptx, nvfp4, cudart`); `engine` `{tag, sha256}`, the SHA-256 of that engine's executable (validate.py's P1) |
| `host` | `{os, machine, cpu, cpus, ram_bytes, on_battery}` |
| `card` | `{smi: the nvidia-smi facts, plan_device: the plan's device block}` |
| `budget` | `{asked_s, used_s, skipped}` |
| `runs[]` | one per model and mode |

A plain run holds the following fields.

| Field | What |
|---|---|
| `id`, `repo`, `quant`, `mode` | the entry, `mode` `plain` |
| `flags` | the plan's and the start's flags |
| `plan` | `chosen` (the plan's `choice.chosen`); `prompt` (`choice.task.prompt`); `document` (the plan JSON's `schema, ask, device, choice, estimate, pick, rule`, `model` without `source`, and `plan`'s scalar fields) |
| `passes[]` | `start_s`; `served` `{id, fingerprint, speculation, choice}`; `processes_before` and `processes_after` `{listed, others, informative}`; `requests[]` (each with `prompt_tokens, cache_n, prompt_n, prompt_ms, predicted_n, predicted_ms, excluded?`); `measured` `{decode, prefill: {median, min, max, n, prompt_tokens}}`; `telemetry` `{period_ms (100; 500 before), t, columns, marks, reason_fields}`; `error` |
| `error` | why a run was not measured (fetch, budget) |

A `hard50` run holds `hard50` (hard_set.py's summary and `wrong`, the ids answered wrong),
`set_sha256` and `served.choice`. A `spec` run holds `plan` `{chosen, error, speculation}`,
`configs` (the lab pairs' menu it ran; empty: spec-tune's default), `manifest`, `target`
`{revision, weights: [{sha256, bytes, blob_matches?}]}`, `profile` (spec-tune `--out`), `publish`,
`processes_before`, `processes_after` and `telemetry`.

**Privacy.**
- Every string is scrubbed before writing: the home, the working directory and the hub cache become `<local>`, and other absolute paths become `<path>`.
- Keys that hold file paths are dropped.
- Under WDDM only process counts are kept, never PIDs or names.
- No host name, user name, GPU UUID or serial is collected.

A `switch` run holds a plain run's fields and `kv`, `activations` and `context`, the configuration
it pinned. A `kld` run holds `reference` `{activations, kv, state, context, stride, corpus,
perplexity}` and `terms[]`, each `{axis, value, kld, top1, p99_kld, worst_token, perplexity, plan, error?}`,
`plan` the plan's term for the switch `{value, kld, measured, transferred, evidence, source}`.

A `routes` run holds `shapes`, the recorded problems. Its `passes[]` each hold:
- `rows`: `[format, compute, epilogue, n, k, T, route, median_us]`;
- `selected`: `[format, compute, epilogue, n, k, T, asked, selected]`;
- `table`: the `ninferno-route-table/1` the pass would write;
- `seconds`, `processes_after`, `telemetry`, or `error`.

## Submitting (never automatic)

The kit writes `FILE.json` and `FILE.md`. The `.md` file is a ready PR or issue body with:
- the validator's report on this machine;
- the `git`/`gh` commands for a PR adding the JSON under `docs/performance/user-runs/`;
- the issue alternative.

The kit never runs them: the user sends it.

## The validator (our side)

    python tools/kit/validate.py RUN.json [RUN.json ...] [--json] [--tolerance 0.10] [--releases FILE] [--any-build]

A submitted file is untrusted input, read as JSON only under a size cap
([validation-protocol.md](validation-protocol.md)). The validator holds the build that measured to
the release manifest `tools/kit/releases.json` (P1); `--any-build` skips that for a lab's own
build, never for a submission. The kit's own report on the user's machine does not apply P1. It
exits 1 when any file is rejected.

It applies the rules below in order, then gives per run and per metric **accepted** or **rejected**
with the rule. Each accepted metric gets its predicted and measured value and the ratio, and a
verdict:
- **confirms**: within the tolerance (±10 %);
- **contradicts**: outside it;
- **not used**: the card is capped, or R3 could not be checked.

Each metric also gives the median SM clock and power draw over its windows (`sm_clock_mhz`;
`power_w` from `power.draw.instant` where the driver has it, since `power.draw` averages over a
second). The sampler reads every 100 ms (files before this change: 500 ms; the spec tune keeps
500 ms), so a 2K-token prefill, 0.1-0.4 s on the fast cards, has samples of its own. The R3
reasons then see brief events that a 500 ms period missed. The model prices a card at its reference
clock. A short prefill can end before the power limiter acts: the RTX 5090 ran its kit prefill at
2.82 GHz, while a sustained int8 GEMM loop holds it at its 575 W limit and 2.45 GHz. A speed
measured over a long window therefore states the clock it was measured at.

A verdict covers **this board** only: this quant, length and C=1. A card name's other boards (OEM,
laptop) are not covered. When the estimate was `speed_transferred` from another card, the verdict
tests the transfer rule, not this card's facts. Speculation and hard50 runs have their own rules
(below).

### Rejection rules (stated, applied in order)

| Rule | Rejects | When |
|---|---|---|
| R0 the file | the file | over the size cap (64 MiB) or not a regular file; not UTF-8 or not JSON, nested too deep, `NaN`, `Infinity` or a number too large to be finite, a key given twice |
| R0 schema | the file | not `ninferno-user-run/1.N` with a minor the validator knows (0 to 5), or `card` not an object, or `runs` not a list of objects; a key `measure.py` does not write (the file's, `kit`'s, `ninferno`'s, a run's by its mode, an unknown mode); a value of another type where a rule reads it |
| P1 provenance | the file | with the release manifest: the build's version, its commit and the engine's SHA-256 are not one release's entry (a build of one's own, a modified engine, a file before 1.4) |
| R1 identity | the file | the plan's device name differs from `nvidia-smi`'s |
| R1 identity | the run | a start's `choice \|` line names KV or activations other than the plan's, or the passes started with different decision fingerprints. A start that reports no choice line or fingerprint is *unknown*: no verdict |
| R2 other load | the pass | another compute process listed on the card (TCC/Linux only: under WDDM the list holds the desktop's processes and says nothing); the median utilization of the idle window above 5 %; memory used growing more than 256 MiB across it |
| R3 thermal and slowdown | the pass, for that metric | a sample in the metric's windows with hardware slowdown, hardware or software thermal slowdown, or power brake. A software power cap is recorded only: under load it is the card's stock behaviour, which the model must price. No reason fields, or no sample in a window, is *unknown*: the metric is kept, but no verdict |
| R4 caps | the file is marked `capped`: kept, never used to confirm | the enforced power limit below the default; application clocks below the default; the applications-clocks event reason active; on battery. Fields N/A on the card are listed as "R4 could not check" |
| R5 repeats | the metric | the passes' medians more than 5 % apart, or one pass's min..max more than 10 % of its median |
| R6 completeness | the metric | fewer than 2 usable passes (a pass with an error is not usable) |
| R8 host load | the run, noted | the run was measured while the kit fetched a model (`fetch_beside`): a host-bound time (TTFT, a small decode step) may be low. Kept |
| R7 length | the metric | a contributing request's prompt tokens more than 5 % from the length the plan priced (decode: the depth; prefill: the task's prompt), or no token count |

These numbers (5 %, 256 MiB, 5 %, 10 %, 5 %, ±10 %) are set at the top of `validate.py`. A change
goes through this page first.

## Judging switch factors (`switch` runs)

Each `switch` run is judged as a plain run (R1 to R7, the same verdict for its own decode and
prefill). Then the configurations of one model are held to the base, INT8 KV under fast:

| Rule | Rejects | When |
|---|---|---|
| W1 the ratio | the configuration's ratio | no base configuration measured, or the configuration's or the base's decode not accepted |

Verdict: the configuration's decode over the base's, measured, against the same ratio of the plan's
estimates. Within the tolerance (±10 %) it **confirms**, outside it **contradicts**, the KV read
factor of that codec on the card's generation, or the exact route's compute factor for exact
activations (`kKvReadFactor`, `kExactComputeEta`). When either side's verdict was "not used" (a
capped card, unknown slowdown reasons or power source), so is the ratio's.

## Judging KLD terms (`kld` runs)

A KLD term is a model constant: no card rule applies.

| Rule | Rejects | When |
|---|---|---|
| K1 the reference | the run | the reference is not the exact route with BF16 KV and an FP32 state at context 4096 and stride 2048, or the corpus is not the lab's: `<corpus_id>/quick`, the `corpus_id` of `eval/corpora/perplexity-1m/manifest.json` as `ninferno-perplexity` reports it |
| K1 the term | the term | the scoring failed, or the KLD is not in 0..10 or the top-1 agreement not in 0..1 |

A term whose worst token lies more than 3 nats under the reference's best (`WORST_TOKEN_NATS`) stays
accepted with a note: the text there is to be read first, because a model may lose the thread under
exact too (#2274). The `pair` term has no plan term to be held to.

Verdict: against the plan's term of the same switch. A term a lab measured: within ±15 %
(`KLD_TOLERANCE`, just above the up to 13 % two lab cards' terms of one switch differ by) it
**confirms** the model's term, outside it **contradicts** it. These are reporting words only. A term no lab measured for the family (the plan borrows one, or has none) gives
**no lab term**: the user's value is a candidate model constant, proxy evidence until a maintainer
reproduces it.

## Judging route sweeps (`routes` runs)

A case is one problem at one width. Its candidates are the routes timed there in every pass, an `a16` case's only those of its own activation class: `route_tune` also times ggml's int8 matrix kernel under an `a16` key.

| Rule | Rejects | When |
|---|---|---|
| RT1 the passes | the run | fewer than 2 passes that completed, after dropping a pass with another compute process on the card (the R2 gate: a steady competitor slows some kernels more than others, alike in both passes) or with a hardware slowdown, hardware thermal or power-brake sample in its `route-tune` window. A software thermal slowdown is noted and kept: a consumer card sits at its thermal target through a tune of many minutes (an RTX 4070 Ti, every pass), and a problem's routes are timed within seconds of each other; RT3 holds the passes to each other |
| RT2 the selection | the run | the passes selected different routes for some case (the selection is a function of the card's facts and tables, never of a timing) |
| RT3 repeats | the case | the selected or the fastest route's times across the passes more than 5 % apart (the R5 threshold) |

Verdict:
- **contradicts the route selection**: in a kept case the selected route is more than the tolerance (10 %) slower than the fastest. The worst cases are listed. `route-tune` times the routes and never checks their results, so the passes' tables are timings only (`qualified: false`): they become a route table candidate for this chip once a maintainer runs the route correctness tests (`ninferno_linear_generic_test`, `ninferno_route_classes_test`) on a card of it, and merges them after reading them.
- **confirms**: no kept case is over the tolerance.

The geometric mean of the selected route's time over the fastest is reported either way, as in `selection_regret.py`.

## Judging speculation (`spec` runs)

A spec-tune measures two things, and they are judged apart:
- **Acceptance**, the tokens a round per configuration and corpus section: a property of the target, its drafter and the corpus, not of the card (the six lab cards of Qwen3.5-9B Q4_K_M agree within 3 % per section). It is held to the registry's lab pairs of the same target.
- **Round cost**, what a round costs in plain decode steps: R(k). The user's is computed from the tune's own measurements as `spec::profile_round_costs` computes it (per section a round's seconds over plain decode's seconds a token, the mean over the sections). It is held to the plan's `round_cost` for the same configuration.

What the plan's round cost is, from its `source`, is said in every verdict, and only the first is a test of the facts:
- **the facts' R(k)**: the source says the rounds were priced from the weights' bytes and this card's rates;
- **the facts raised to a lab card's measurement**: a configuration the source lists after "conservative where the lab card measured rounds dearer" (part measurement);
- **a lab measurement, not the facts**: any other source, quoted (this class's own pair, the median of a generation's lab cards, a sibling quantization, the median of other generations' lab cards: "transferred: ..."). The verdict then tests that a lab measurement carries to this board.

The round costs are the resolved profile's: a configuration of a drafter whose profile the plan did not resolve, or deeper than the portable depth, has no prediction.

| Rule | Rejects | When |
|---|---|---|
| S1 the tune | the run | no profile or publish (spec-tune failed); a configuration with a section without a round. A tune that left a drafter `untested` or skipped configurations is judged on what it measured, but is no registry candidate |
| S2 identity | no reference | the target's weights not recorded (no pair can be named); the lab pairs of the target (by the weights' SHA-256) of another engine key (`key.engine`); settings other than the pairs' (context, chunk, KV, sampling; the wait mode moves the clock, never a token); a separate drafter of the configuration's mode other than the pair's (repo@revision; an `mtp:K` label drafts with a Gemma 4 assistant or a NemotronH sidecar where the target has one) |
| S3 load and slowdown | round cost | another compute process listed on the card during or after the tune (TCC/Linux); a slowdown, thermal or power-brake sample in the `spec-tune` window. Unknown reasons, a capped card (R4) or an unknown power source: kept, no verdict. Acceptance is token counts and survives all of these |
| S4 steady plain | round cost | the tune's plain decode across its sections more than 5 % apart (the card's speed moved during the tune) |
| S5 acceptance | the configuration | the tokens a round pooled over the sections ((accepted + rounds) / rounds) more than 10 % from the median of the lab cards' over the same sections (lab pairs of another menu, other sections or another drafter are left out, each said): **contradicts** the registry pairs' acceptance (a broken drafter, conversion or kernel on this card); within: **confirms**. The worst section is reported beside it. No lab card with the configuration: no reference. One is enough: the tokens a round are the pair's, not the card's |
| S6 round cost | the configuration | the measured R(k) more than 10 % from the plan's `round_cost`: **contradicts** that prediction (of the kind said above); within: **confirms**. A configuration the plan does not price (deeper than the portable depth): no prediction |

A spec run is a **registry candidate** when the file and the run are accepted, every drafter was tested and no configuration was skipped or ran a section without a round, every measured separate drafter is one the registry declares, the target's identity and the manifest are recorded, no configuration's acceptance contradicts the lab pairs, and the settings are the pairs' (when there are pairs). Being a candidate says only that `registry_add.py --from-user-run` will take it.

## Judging hard50 (`hard50` runs)

`tools/kit/hard50_reference.json` holds the lab's hard50 runs of each model (plain decode, one per lab card, the campaign and date, and the ids each answered wrong) and the question set's SHA-256. The kit's run records the same: its count, its wrong ids, the set's SHA-256 and the start's `choice |` line (its KV and activations).

| Rule | Rejects | When |
|---|---|---|
| H1 the run | the run | not 50 questions, or a request that failed (`errors` above 0) |
| H2 the set | no verdict | the run's question set differs from the reference's, or was not recorded; or the reference has no run of this repository and quantization |
| H3 below the lab | the verdict | either: fewer correct than the lab's lowest card minus two binomial standard deviations at the lab's median (`2 * sqrt(50 p (1 - p))`, p the median over 50); or, with 3 lab cards or more, more questions that every lab card answered right answered wrong here than `2 m + 2`, m the most any lab card has against the others (greedy decoding: the cards differ by numerics on a fixed set, and Qwen3.5-9B's seven cards differ by at most one such question). **Below the lab**: a gross failure (a broken kernel, a wrong template, a corrupted download); otherwise **consistent with the lab**. Never "better": 50 items cannot show it |

The reference is refreshed by hand from the stands' `q_hard` runs after a change that moves answers, never to fit a submission.

## A user's tune into the registry (maintainer)

    python tools/spec/registry_add.py --from-user-run RUN.json --accept-user [--run ID] [--registry PATH]

It validates the file again (the same `validate.py`, against `--registry`) and refuses unless the spec run is a registry candidate, or without `--accept-user`: a submission is evidence, and an entry is made only by a maintainer who read the validator's report. It builds the pair as `--pair` does, from what the run recorded (the tune, the manifest, the target's revision and weights), and:
- marks it `user_kit` `{kit, schema, created, ninferno, card, measured_on}`, and gives it the user's `board` (the PCI device id) instead of a `lab_board`;
- puts it into `tools/spec/user_pairs.json` (`--user-pairs FILE`), not the registry: the engine embeds the registry, and its hash is in every manifest, so a user's pair there would make every manifest stale. A user's pair is recorded, never served. Served, it would count as a lab card wherever the selector counts cards (a generation's median, the facts' template card, a transfer's median, a group's choice), so serving it waits for the selector to tell user pairs apart (serving its own board only, after the lab's);
- refuses a target the lab measured on the same chip in the registry (the lab's measurement stands); a second run of the same class and board replaces the first.

The tool changes the file in the working tree (and its `version`); the change reaches the main branch only through a maintainer's PR, never automatically.

## Not yet (later PRs)

- Detecting an overclock against the gpu-facts boost clock (record the clocks now; judge later).
- Multi-GPU selection beyond `--device`.
