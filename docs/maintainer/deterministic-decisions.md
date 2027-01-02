# Deterministic decisions

Every runtime decision must be derived from the chip's specification, the artifact and the user's
explicit options. Nothing may be measured on the user's machine, with one exception. Measurements
happen in the lab and reach the runtime only as facts or as constants.

The exception is a start's own timing, at a model's first start on a board. [The
duel](route-regret.md#the-duel) times the few kernels the ranking finds equally good for a decode
or verify call, and where a kernel reads the weights ahead of a decode graph, [whole
rounds](route-regret.md#the-companions-tile-is-for-whole-rounds) are timed with the ring tile and
without it. The starts after it read the winners and the verdicts; `--start-timing off` takes both
out (`--round-tiles off` the rounds' alone). Both choose among the kernels the artifact's
activations allow the call, never the activations, the plan or the speculation. Without the duel a
board of an architecture the lab has raced loses 1 to 2 % of a round's dense time to the best
kernels, a board of another about 5 %.

Decisions are deterministic per commit, not per binary. The register-MMA price on sm_86 and sm_120
reads the registers and spill the compiler made of the kernels (nvcc 12.8 and 13.x differ, #556),
and the launch's latency and wide variants read their occupancy and spill; both read them from the
kernel-facts snapshots committed per architecture (`src/ops/generic/data/kernel_facts/sm_<arch>.txt`,
`ops/generic/kernel_facts.h`, #612), never from the running GPU's kernels, so every machine decides
as the release does whatever its nvcc or driver, any board is priced on a CPU, and the selector
goldens are one file per board. The snapshots are written from the release toolchain's binaries
(`tools/kernel_facts/kernel_facts.py`, `cuobjdump --dump-resource-usage` for the resources and
`cuobjdump -sass` for the K loop's instruction counts per iteration, the counted facts of #613:
`tools/kernel_facts/sass_counts.py`; no GPU); every build
asserts its own kernels equal its snapshot (`ninferno_kernel_facts_test`), and the release runs the
live check on a GPU of the generation (`ninferno-serve selector-facts`). A device that runs PTX the
driver compiled has no facts: it is priced by threads alone and takes no variant.

This page states the rule and its target. The engine does not meet all of it yet. Known gaps:

- under `exact`, the DFlash drafter's attention over its context (`context_softmax_attention`)
  still takes its split count from the free-memory-sized context, so the drafts and how many are
  accepted can follow free memory; under greedy decoding the emitted bytes do not (the target's
  verify decides them). The target's causal attention splits follow each token's position only;
- the decode wait (spin or block) follows measured host lag; the wait cannot change bytes or
  batches;
- the constrained-decoding mask times are declared, not fitted (`runtime/contract/token_mask.h`):
  1 ms a mask row for a grammar the engine shapes or a regex, the samplers' whole 1.5 s wait bound
  for a client's EBNF grammar (also a `grammar` format in a client's structural tag), against the
  187.5 ms a step may compute while its kernels run. A step that holds an EBNF row fills its masks
  before its launch and its constrained DFlash rows verify without drafts, so under sampling or
  `fast` a constrained DFlash row's bytes follow the constraints of its step's other rows and where
  their committed tokens stand (under greedy `exact` decoding the target's verify decides them
  either way). Inside a reasoning section an EBNF row copies a fixed mask and counts as shaped: a
  round whose drafts cross the terminator computes up to 15 grammar rows while its kernels run, as
  the measured rule's first slow round did. The Engine's tool-call markup counts as shaped, Gemma
  4's argument grammar included. The two times await calibration against the responses'
  `constraint_mask_ms` over `constraint_masked_n` on lab hosts;
- a token mask the device does not see released within its wall-clock wait bound ends the request;
- wall-clock bounds decide whether a request or the server goes on (outcome, not bytes): a queued
  request expires after `--pending-timeout-ms` (also during media preparation), a DFlash round
  whose drafts do not reach the host within 30 s fails, and a second transient CUDA error within
  5 minutes restarts the server;
- `tools/audit/decision_inputs.sh` reads each listed decision file's own text, not what it includes:
  the Qwen3.5 planning files still reach the Program's CUDA event timers through `program_impl.h`;
- MMQ prefill bytes depend on where a chunk is cut;
- Turing's A8 routes (W4A8 and ggml MMQ, `generic_cost.cpp` `a8_candidates`) are priced with
  efficiencies fitted on Ampere and Ada (`kW4a8Efficiency`, `kMmqEfficiency`, its row's
  `w4a8_eff_scale` 1.0): no Turing card is in the fit, so they are a transfer. #613 PR-5 adds
  a counted unit for ggml MMQ on Q4_K, Q5_K and Q6_K (`mmq_unit.h`), scored on sm_86, sm_89 and
  sm_120a only and off (`kMmqCountedUnit`) until the selector's pick regret falls with it (#973);
  Turing keeps the fit either way. On the RTX 2080 Ti
  A5 sweep they read 0.58-0.75 of the measured time (MMQ) and 0.70-0.74 (W4A8), in the right
  order. Without them Turing took the register MMA at up to 4.7x the fastest route's time (#781).
  The gap closes with the chip fact they lack, MMQ's dequantize on 64 CUDA-core lanes a SM against
  128 on Ampere and Ada, or with a fit on a second Turing card (#789);
- a speculation round's cost from facts (`spec/round_cost.h`) has its small-T tensor share (eta)
  for Ada, Blackwell, Ampere and Turing, each fitted on two lab cards (DECISIONS 53, 56, 110);
  Volta (every board is GV100 with 80 SMs, one card) cannot get a second, so its cards keep the
  lab-measured profiles until a second card of the generation measures registry pairs: the
  generation's lab card's own rounds, else the median round cost of every lab card that measured
  the target, said as a transfer (`spec::profile_for_target`; the records' order never decides,
  DECISIONS 57);
- the plan ladder's rungs are declared, but under `--spec auto` each Engine build the server tries
  (the profile's choice, its fit fallback, shallower drafts, plain decode) picks its own rung from
  its own free reading, and the kernel warm-up may still move the plan to a lower rung when it took
  more than its declared allowance (recorded as `selected_rung` in the plan summary, and as
  `observed.rung_selected` in the fingerprint's manifest);
- the dry run (`ninferno-serve --plan`) uploads the weights to size the rungs: the planner reads
  the bound model. `--plan --no-load` (and ninferno-ui's `/api/plan`, and the quantization a GGUF
  hub repository is fetched at) builds the same ladder with the same seams
  (`runtime/engine/plan_dry_run.h`), but it sizes each rung from the shape (`plan_rung_estimate`),
  not from the family's SequencePlanner. It is an estimate, and the start stays the authority;
  no family plans its exact bytes from the artifact alone yet;
- `ninferno-gemma4`'s session fit (a maintainer tool) still bisects the context on the free memory;
- without NVML the chip is guessed from its SM count, and an unknown PCI ID still has
  speed estimates where it should have *no estimate*;
- under `fast`, the Qwen Gated DeltaNet prefill scan counts its 16-token chunks from each call's
  start, so a prefix restored off the chunk grid of its segment (a private endpoint restore) or a
  KV-lease re-prefill of decoded tokens gives other bytes than the run it replaces; `exact` runs the
  scan token by token and is free of this;
- launch counts stand as constants, the same on every board but not yet fitted on two lab cards
  or hashed with their kernels: the BF16 GDN gating split bands (byte-neutral) and the Gemma 4
  decode attention's 64-key split floor on the RTX 5090 alone; the rope 256-thread bound (1020
  tokens), the RMSNorm prefetch bound (170 blocks) and the sparse-MoE prefill grid bound (5440
  CTAs) on the RTX 5090 and 5080, where an SM-count rule lost on the 5080;
- SM-count rules rest on few boards: the literals that were the RTX 5090's 170 SMs and decided a
  grid (the FP8 TMA split wave, the NVFP4 2048x5376 TMA route) are rules over the device's SM
  count (`src/ops/common/sm_wave_rules.h`), the NVFP4 crossing fitted on the RTX 5090 and checked
  on the RTX 5070 Ti only; the generic R8 rule's IQ3 edge at 96 SMs (`generic_select.cpp`,
  `rules_r8`) is a bound placed between the two measured boards (84 and 170);
- the Gemma 4 Q8 5376x16384 projection keeps a literal tuned on the RTX 5090 that no device fact
  explains: the 256-token tile at T a multiple of 1024, on every board
  (`q8/shapes/n5376_k16384.cu`). Against the 128-token tile at those widths it wins on 60, 108
  and 170 SMs (RTX 4070 Ti 2-6 %, A100 17-34 % at 2048..4096, RTX 5090 2.6-5.7 %) and loses on
  70 and 128 (RTX 5070 Ti 4-20 %, RTX 4090 9-30 %), also where both grids fill their waves alike.
  Whole waves, a wave-cost comparison, L2 per SM and DRAM bytes per SM clock do not order the
  five boards, and neither fixed tile is conservative (always 128 costs the A100 up to a third,
  always 256 at those widths the 4090 up to 30 %);
- choices measured on one board still carry to others by board distance (`core/measured_boards.h`:
  `measured_gate`, the small-T bands, the R8 decode tables, the MMQ prefill and spread gates, the context-cost machine of a class no compiled machine names): the nearest
  measured board, not a rule over facts. The context-cost machine is found by the device's class
  chain (`gb202:170sm`, never the driver's name), carried as measured within the carry distance
  (no SM-count ratio rescales it) and otherwise the declared generic defaults; the fingerprint
  names which (`sources.context_cost.machine`: `own <key>`, `carried from <key>`, `generic`; the
  logs add a carried machine's distance) and where each component came from
  (`sources.context_cost.transfer`, `.prefill`), and a carried machine that still prices one of
  them is the taint `carried_context_cost`;
- the Turing verify-width rules (`format_requires::kR8VerifyTuring`: the K-quants keep the register
  MMA, vec stops at two tokens, four codebook formats take two R8 rows a warp; DECISIONS 97) rest on
  one lab card, the RTX 2080 Ti (tu102). The R8 rules compare the same compiled code on every
  full-rate sm_75 board by wide margins; the vec cap's Q4_K row (and the carried Q3_K / Q5_K) sits
  near an edge that split two GA10x cards. Turing's T 5..8 mmq set (`mmq_verify_turing_low`:
  IQ4_XS kept, the grid codebooks off it; DECISIONS 100) rests on the same card. No TU104 / TU106 /
  T4 has timed them. A second Turing card closes the gap;
- `fp32acc_full_rate` still stands in for per-segment instruction rates;
- decode/verify parity is unverified for 18 formats;
- the batch dependence of `fast` bytes at T ≤ 16 is not documented yet;
- no CI property checks invariance yet;
- the PCI-ID reference table has no per-SKU instruction rates yet (the L40's half-rate
  FP32-accumulate HMMA is still the generation row's `fp32acc_full_rate`);
- the speed labels and the kernel hash on constants do not exist yet;
- model constants (speculative acceptance) record their keys, corpus hash and tolerance, but no
  decision reads them yet, and the shipped ones name no complete source identity yet;
- the admission planner's work units (1 an option, 200 an assessment or expansion, 10 000 / 50 000 a
  boundary, 1 us an option assumed) and the capture search's 10 us a target and 50 targets a
  decision are declared estimates sized for a worst case of about 200 us an assessment; they await calibration against the request log's
  `search_elapsed_ns` / `search_units` and `planning_elapsed_ns` / `planning_units` on lab hosts;
- run-ahead under a CPU quota is a declared rule not yet calibrated: a round runs 16 steps when the
  process's CPU bandwidth quota is below min(4, logical cores) CPUs, else 1 (both numbers await
  measurements on lab containers). Nothing measures the host, so a host stalled by other
  processes without a quota, or one whose stall 16 steps do not hide, is not detected; its
  operator sets `--decode-steps N` (1..32) explicitly;
- under `--spec auto`, a capacity refusal makes the server retry with snapped load bounds, the
  profile's fit fallback, shallower drafts, the model's MTP head or plain decode, so the free
  memory picks the speculation; the fingerprint only records it, as the taint
  `spec_fit_fallback=<steps>`;
- the fingerprint below exists as v1 (`ninferno-fingerprint/1`,
  `src/runtime/engine/decision_fingerprint.h`): it hashes the device facts (of the clocks, the
  reference facts the decisions read: source, reference and memory clock, bus width, share and
  `mma_slow`; the driver's clocks only where they fed a fact, an unknown id, a laptop row without
  the bottom of its range or a whole board on another memory than its id's row (another bus
  width, a slower memory clock), and as observed otherwise, so an overclocked board fingerprints as
  a stock one and two laptops of one name from two OEMs alike), the host's
  logical CPU count, RAM class and CPU bandwidth quota, the build (the git commit is read at every
  build, not at configure), the requested options (the decode pacing and the maintainer options
  among them; no environment variable decides), the route table, dense- and MoE-tune files,
  context-cost presets, a `--chat-template` file, speculation profile and drafter registry by
  content, the compiled context-cost machine the device's class resolved to (own, carried or
  generic) and the source of its transfer and prefill, the artifact and a
  separate drafter by their source identity (their artifact ids are observed), the plan startup resolved without the free memory (KV and state storage,
  speculative windows, route breakpoints, decode steps per round) and the violations of this page
  present (taint). The RAM class is `bit_floor` of the whole GiB the host reports (64 for 64 to
  127 GiB; 0 below 1 GiB or unknown), so the few hundred MiB a kernel keeps do not move it. What
  startup sized from the Host memory (the Host tier), the rung the selection picked before the
  kernel warm-up and the tier it admitted it at are observed and enter only the manifest; the
  plan ladder's rung and its sizes (context, chunk, KV tokens, cached states) are the plan, so two
  starts that serve the same rung have one `nf1`, and one `nm1` too when they also picked it
  before the warm-up at the same tier and sized the same Host tier. An input
  that cannot be read makes the fingerprint `unreadable` without stopping the start. It does not
  yet cover the reference facts no decision reads yet (TDP, VRAM, segment), the constants and the
  kernel hash, nor the
  route each shape took: two runs with equal fingerprints read the same inputs, which is not yet
  proof of the same decisions.

The PCI-ID reference table is [`src/core/data/gpu_facts.json`](gpu-facts.md). The cost model and
the board distance read its facts (`DeviceClass::facts`). For a listed board that is the table's
reference (boost) clock, a chip fact. An unknown PCI id, and a laptop row without the bottom of its
boost range, take the driver's clock (on the 2^(1/16) grid).

Each gap is closed in its own change, which updates this list.

What the design guarantees once complete:

- No timing, tuning or calibration at startup.
- The same decisions on every machine with the same chip type, changing only with a release.
- Any decision can be reproduced on a CPU from the fingerprint the engine prints.

## Principles

1. **Copy facts, never decisions.** A reference table may say what a chip *is*: its clocks, memory
   bus, TDP, segment and nominal VRAM. It never says what a chip *should run*.
2. **The more a decision changes the output bytes, the fewer facts it may read.** Decisions fall
   into three tiers:
   - **B1, the byte class.** Activation precision, summation class, KV codec, decode/verify parity,
     placement and plan level. It reads only discrete device facts, the artifact and the options.
     `--activations exact` must read nothing else, so that its bytes are the same across a
     generation.
   - **B2, routes and depth under `fast`.** It may also read canonical continuous facts from the
     PCI-ID reference table. Its bytes are the same for the same chip type and the same request
     schedule.
   - **S, byte-neutral choices.** These may read any canonical fact.
3. **No timings, clocks or hidden state in decisions.** That rules out a cache left by an earlier
   run, an environment variable that changes a choice, and a budget in milliseconds. The monitor is
   write-only: timings, step latencies, throughput and NVML readings (clocks, temperature, power)
   may be logged and exported, never read back by a decision. Counts that follow from the request
   schedule (drafts accepted, rounds run, requests runnable) are not observations of the machine.
   A planner reports the points of its search to a caller that times them, and reads nothing back
   (the stopwatch, `planning_stopwatch.h`, is included only by the ResourceManager).
   The CTest `ninferno_decision_inputs_test` keeps clock and timing headers, clock reads, timers,
   environment reads and free-memory queries out of the text of the decision files it lists (the
   plan ladder and the projection selector among them; one lab dump of the problems reached is
   allowed by name); what those files include is not checked (see the known gaps and
   [Runtime observations](#runtime-observations)).
4. **Constants are fitted on at least two lab cards.** A constant about the hardware and its
   kernels (a cost, an efficiency, a rate) is fitted on two cards of its generation and records
   the hash of the kernels it was fitted on. When those kernels change and nobody refits, the
   generation's speed estimates become "no estimate".
   A constant about a model, such as a drafter's acceptance on its target, records instead
   what it depends on:
   - the target and drafter by their source identity (below), never by artifact id;
   - the whole B1 byte class it was measured under (activation precision, summation class, KV
     codec, decode/verify parity, placement and plan level);
   - the sampling settings and the draft depth;
   - the corpus, by hash;
   - under `fast`, the lane count, because the bytes at T ≤ 16 depend on the batch.

   Every card runs the same request schedule. The cards must come from two generations, or
   take different routes, so that their agreement means something. The constant records the
   relative tolerance its cards must agree within. When they disagree, the constant depends on
   the hardware: it is fitted per generation like a cost, and until then the forecasts that use
   it are "no estimate".

   **The source identity** (`src/artifact/source_identity.h`) is how a constant and the decision
   fingerprint name an artifact. The artifact id is a random UUID drawn at each conversion, so two
   conversions of the same model differ in id and a constant keyed by it applies to one file only.
   The source identity is the SHA-256 of a record of everything that can change the converted
   bytes (schema `ninferno-source/1`, compact JSON with sorted keys):
   - the inputs, which the converter records in the provenance (`"inputs"`): every checkpoint the
     conversion opened, by role (sorted by role), with the weight files it read, each by the
     `sha256` of its content alone (sorted). No path, repository or file name enters the inputs,
     so the same files typed as a relative or an absolute path, in another directory or under
     another name give the same inputs (a GGUF's name still reaches the identity through its
     quant label, below), and no side file enters: what a config, tokenizer or template gives the
     artifact is in its bytes and structure, which the content digests and the structure hash
     cover, and a file beside the weights that the conversion does not read cannot move it. An
     LFS snapshot file takes its blob name, the sha256 the fetch verified at download; any other
     file is hashed when it is converted (a source-consuming conversion keeps the inputs beside
     its journal, written durably before its first punch, so a resumed run never hashes a file it
     punched, and refuses to resume a journal without them);
   - the quant: a GGUF's label, read from its file name (`...-UD-IQ3_XXS.gguf`), so renaming
     the file moves the identity only when the label changes; a name without a label gives an
     empty quant, another identity, the safe side;
   - the converter format version (`"converter"`, `ninferno-v3`) and the recipe (an official
     name, or a custom recipe file by its sha256 and function name);
   - the byte-changing choices the provenance records (drafter quantization, vocabulary, GGUF
     mapper, a proposal head's token ranking by its file's sha256, `--round-tiny-scales`,
     `--maintainer-quantize`, and the Python converter's
     `--override` by its file's sha256 and function name). No path enters;
   - the structure: the SHA-256 of the directory's components, bindings, uses and metadata (but
     the public instance name, `--name`: a label, not bytes);
   - the tensor index: every object's id, format, layout, shape, size and divisor count (every
     resource's encoding and size) and its **content digest**, the SHA-256 of its payload bytes.
     The converter computes the digests once every byte is written, reading the output back, and
     seals them into the directory (provenance `"content_sha256"`) before it publishes the
     artifact; the Python converter does the same. So the identity changes exactly when the bytes
     change: a quantizer or rounding fix that keeps every shape moves it, and a byte-identical
     reconversion keeps it. The converter's build commit does not enter (it would void every
     constant at every commit). Startup reads the stored digests; it never hashes the weights.
     Reading back costs one sequential read of the output, hashed on the conversion's threads
     (the conversion logs it as `content digests: ...`).

   A run stopped after the directory was sealed and before the files were published resumes:
   the partial entry is compared with its digests masked and sealed again. A relayout to a new
   artifact (`ninferno-convert --relayout --out`) seals the digests again; one in place drops
   them (it moves the bytes): that artifact has no identity until it is converted again, nor has
   one converted before the converter recorded its inputs and digests. While an in-place
   relayout's journal is pending the artifact cannot be read at all, so its stale digests are
   never taken. The fingerprint names such an artifact
   `none:<artifact id>`, so two of them still differ, and every constant keyed by an identity
   reads as unknown for it. `ninferno-serve` logs the identity when it prepares a model
   (`source identity <hex>`).
   An embedded component (an MTP head, a DFlash companion) is keyed by the target's identity and
   its name (`component:<name>`); a separate drafter by its own identity. A constant measured
   before its identity could be computed records the parts it can prove and names the missing
   ones (`"target": {"source_identity": null, "proven": {...}, "missing": [...]}`); it is never
   known. The artifact id stays in the fingerprint's observed section, as the name of the file.
5. **Capabilities decide what is admissible; speeds decide what pays.**
6. **Decisions compare ratios, not absolute times.**
7. **The unknown is conservative and labelled.** This covers an unknown PCI ID, MIG, laptops, JIT
   PTX and a generation without a lab card.
8. **Every decision is reproducible on a CPU.** The rules may not read CUDA, clocks, the
   environment or files. They get their facts passed in.

## Layers of rules

Rules apply in this order:

1. **Capability gates:** what can run at all (tensor MMA, BF16, FP8, FP4, TMA).
2. **B1.**
3. **B2.**
4. **S.**
5. **Speed estimates.** The kernel of a dense decode or verify call is the first of a ranking
   fitted to lab races (DECISIONS 122), else the analyzer's cheapest (#1227). Both read the board's
   SM count and clocks, and both are held to races of the lab's boards. The other estimates use a
   per generation x mechanism efficiency measured in the lab. There a law relating SM count and
   clock to speed serves only as a prior, and only for a generation with no lab card.

## Facts

| Kind | Source | Examples |
|---|---|---|
| Discrete | driver | generation and instruction set, SM count, L2, shared memory per block and SM, registers, VRAM class, driver model, MIG, display attached |
| Discrete | kernel-facts snapshot (committed per architecture) | a compiled kernel's registers, stack and static shared memory, the occupancy computed from them (`core/kernel_occupancy.h`), and its K loop's instruction counts per iteration (MMAs by shape, loads by space and bytes, ALU work; #613) |
| Discrete | PCI ID | segment (GeForce / pro / datacenter), exceptions (TU116/117: no fast tensor MMA; L40: half rate) |
| Discrete | OS, once at startup | the process's CPU bandwidth quota: the tightest along its cgroup and the cgroup's parents (v2 `cpu.max`, v1 `cpu.cfs_quota_us` / `cpu.cfs_period_us`), and the logical CPU count |
| Continuous | PCI-ID reference table only | reference clock, bus width x memory clock, TDP, nominal VRAM, source |

- An unknown PCI ID takes the driver's values rounded to a 2^(1/16) grid, and its facts are
  labelled *extrapolated*. Its speed estimate is *no estimate*.
- PCIe is the highest generation the link supports, never the current one.
- A board is named by its identity, the PCI address (domain:bus:device.function) and the UUID
  (`core/device_identity.h`), never by its CUDA ordinal. See [Device identity](#device-identity).
- Free memory must be the only observation made while running. It selects one rung of a declared
  plan ladder ([Plan levels](#plan-levels)), and the chosen rung goes into the fingerprint.

## Plan levels

The startup memory plan (context, KV pool, cached Device states, prefill chunk) is one rung of a
declared ladder (`src/runtime/engine/plan_ladder.h`). The ladder comes from the artifact (the
model's own context), the options and the planner's bytes for each rung (the model's shapes, the
KV and state codecs, the device's discrete facts). The free Device memory after the weights is the
one observation: it picks the first rung that fits and sizes nothing itself. The same card class,
options and artifact give the same ladder; two starts whose free memory picks the same rung make
the same plan and have the same fingerprint.

### The ladder

N is the context ceiling (the model's own, under an automatic context's cap and an explicit
`--kv-capacity`), C the concurrency, g = 2^(-1/16) and F = min(N, 8192). The **floor quality** is
the poorest plan admitted with the class reserve kept: the context F (or the pinned one), chunk
1024 (the configured chunk when narrower or pinned), and a cached Device state per lane without a
Host tier, none with one. From the top:

1. **top:** N tokens for every lane, a pool of C whole contexts, two cached states per lane, the
   configured chunk; at C = 1 an MoE's automatic chunk starts at its widest (`plan_widest_chunk`,
   #1483: the narrowest power of two from 1024 at which each routed expert takes 256 tokens, at
   most 4096; a dense model's prefill hardly grows past 1024, so it keeps it, but on Volta, whose
   calls decode their matrix first, it starts at 4096 too) and halves down to
   the configured one before any other axis steps: the width is prefill speed alone, worth less
   than the context, the pool, the cached states and the drafter (at C > 1 a wider call would also
   stall the other lanes' decode longer);
2. **extra states:** the second cached state of each lane gives way, one at a time, down to one per
   lane, min(C, default) (an agent's turn closure goes before any KV);
3. **pool:** the pool steps down by g from C contexts to one;
4. **states,** with a Host tier only: the cached Device states step down to none (the Host tier
   keeps the StateImages, so a Device state is worth less than a step of context). Before the pool
   where N is asked for each lane, by `--max-context` or an automatic context's cap, not the model's
   own: the pool so holds every lane's context the longest (DECISIONS 216);
5. **rings,** on a model whose requests can share the pages of their sliding rings (Gemma 4 without
   shared keys, under `--kv-lease-window`), once the context would go below 32,768 tokens
   (`kPlanUsefulContext`, the one the choice of quantization aims at): a dense model's automatic
   chunk goes to 512, which reads prompts as fast; then, beside a drafter, the pages a request has
   step from a whole ring's 17 down to twelve, one at a time. Without a drafter they do so below
   16,384 tokens (`kPlanSteppedContext`): an answer of a thousand tokens takes a whole ring, and
   context alone is not worth the preemptions of shorter ones (DECISIONS 294);
6. **context:** the context steps down by g from N to F, the pool one context; at F the ring pages
   step on to five;
7. **chunk:** a configured chunk wider than 1024 halves down to it, at F;
8. **survival,** below the floor quality and admitted without the class reserve: with a class
   reserve, first the floor quality itself (the same content for less memory); then the chunk
   halves down to 128, the remaining cached states go (down to 1 without a Host tier), and, with an
   automatic context, the context steps on by g below F to min(N, 1024) and no shorter (a 64-token
   last rung without speculation was dropped, #1442). A survival rung keeps the axis it
   stepped in its label (`survival chunk`, `survival states`, `survival context`).

A chunk the configuration choice narrowed for a drafter (512, 256 or 128 in place of 1024,
`EngineOptions::prefill_chunk_narrowed_from`) has the top's context and pool at 1024 tokens above
this ladder, then at each half of that down to the narrowed chunk, each with fewer and fewer cached
states. An explicit pool so gets the widest chunk that fits beside it, and an automatic one under
pressure keeps its context at the narrowed chunk: every start has the context and the pool it had
without the wider rungs, and the cached states alone give way to them (DECISIONS 197).

Every step lowers one axis and keeps the others, so the content (context, KV tokens, cached states,
chunk) never grows down the ladder, but for the cached states a narrower chunk just named gets back.
With the selection's first fit, more free memory never selects less context, pool or chunk, nor
fewer states but for those. The warm-up's check may then move the rung by what the warm-up kept for
good, which differs per rung, so the served content is monotone only as far as that is; what holds at
every check is that a free size served is never followed by a larger one refused (the check falls
back to the last rung on its held bytes, as the selection does). That holds while the probe's
lasting graph memory does not grow with the probed rung's context; when it does, a refusal band of
a few MiB can appear at the very bottom of the ladder: a startup refusal, never an out-of-memory. `tests/test_plan_ladder.cpp`
sweeps the free memory in 2 MiB steps over pinned and automatic contexts, with and without a class
reserve and a Host tier, and checks both, also with a warm-up that kept more than its allowance. Nothing
poorer than the floor quality is admitted with the reserve kept, and nothing richer without it.
Master's narrower chunk at a longer context than the floor (the chunk's context grid) is gone: it
made a smaller plan serve more context than a larger one.

Without a Host tier a cached state per lane stays down to the floor quality, as master fitted the
context with one per lane; with one the Device states go first. `ninferno-serve` configures a Host
tier by default on Linux, WSL 2 and native Windows: max(8, 2 x the private conversations)
StateImages (18, 24 and 32 at `--max-concurrency` 1, 4 and 8) and 8 GiB of KV, scaled down to what
the host can pin. It has none on a GPU sharing the host's memory (GB10, Jetson), with
`--no-prefix-reuse` or `--host-state-slots 0`; the one-request CLI has no context cache. The ladder
follows what is configured, not what the host can pin at the start: the fit to the host's free
memory sizes the tier (observed) and never moves a rung, so the fingerprint does not follow host
memory pressure.

With `--max-context` (or an explicit `--kv-capacity`) the context is pinned: the ladder steps the
pool and the states, and its survival range the chunk and the states (Qwen 27B at
`--max-context 32768 --max-concurrency 4` on a 16 GB card with a display and 2.8 GiB free: chunk
1024, a state per lane without a Host tier as master, none with one).

Then every candidate no cheaper than a rung above it is dropped (`prune_plan_ladder`), so the bytes
fall strictly down the ladder and a step that saves nothing is no rung. The survival range is
pruned on its own: its first rung, the floor quality without the reserve, has the bytes of the rung
above and needs less beside them. A step keeps about 95.7 % of the
axis it moves (less the rounding to whole pages): a fixed grid of g is as deterministic as four levels and loses at most
one step to master's continuous fit, where halving lost up to 50 %. The steps are integer
arithmetic (`plan_scaled`), the same on every host.

An explicit option pins its axis in every rung: `--max-context` the context (an explicit
`--kv-capacity` too: it bounds one request), `--kv-capacity` the pool, `--device-state-slots` the
states, `--prefill-chunk` the chunk. With every axis pinned the ladder has one rung. Pinned plans
that fit no rung are a `CapacityError` (`ninferno-serve`'s `--spec auto` fallbacks recover by that
type) that names the last rung's need and the free memory in GiB and what fits instead: the longest
context at this concurrency and at each lower one, and the narrower chunk when `--prefill-chunk` was
the reason.

### The selection

A rung needs its Program reservation (KV, states, workspace and the planner's CUDA-graph
allowance), the Host tier's pinning (declared: 2 MiB per pinned GiB), the kernel warm-up's
allowance and a margin:

| Part | Value | Source |
|---|---|---|
| Weights | not in the need: the free memory is read after the target's and a separate drafter's weights are uploaded, and the plan reports their sum | the family load |
| Base margin | 32 MiB (`--kv-auto-headroom-mib`), 0 with an explicit `--kv-capacity` | option |
| Class reserve | under WDDM (native Windows, WSL 2) an 8th of the VRAM class, at most 4 GiB, on a card driving the display, a 32nd, at most 1 GiB, headless; an 8th, at least 4 GiB, on a GPU sharing the host's memory; else 0. The VRAM class is the total memory rounded down to 256 MiB | driver model, display, integrated: discrete facts |
| Warm-up allowance | the card's stack, SMs x threads an SM x 512 bytes (128 MiB on an RTX 5090, 96 on a 4090, 53 on a 5070 Ti, 21 on a 3060; on Turing 128 bytes, 336 with routed experts: 9 and 22 on a 2080 Ti), and 64 MiB for the kernels' code; 0 when nothing is automatic | the card's facts and a declared size; a start chooses its rung again, up or down, once the warm-up has measured what it takes |

- Boards of one memory and one generation plan alike (#304), but for the stack: it follows from the
  SMs, a discrete fact of the board like its memory. `tests/test_plan_dry_run.cpp` checks both.
- The class reserve covers what Windows will add beyond what the free memory shows. Under WDDM
  `cudaMemGetInfo` may not see the desktop's use at all (the driver pages the card's memory), so
  the reserve is kept whole beside the measured free memory, never reduced by a declared desktop
  share: on the owner's RTX 5090 desktop 0.55 GiB left stalled the screen for 1.8 s, 4 GiB left
  0.29 s, 5.5 GiB 51 ms. The dry run's idle card takes the desktop's declared share out of the
  free memory and keeps the same whole reserve beside it: the conservative side of a start.
- The class reserve is given up in three cases only: a survival rung (below the floor quality), a
  `warm_up` admission (nothing else fits), and the options that keep none (below). Down to the
  floor quality it is kept, so a desktop on a small card gets the floor before the reserve is given
  up (master gave it up for a longer context and let Windows page the pool out). Once it is given
  up the plan does not drop to the bottom: the floor quality comes first (an 8 GB card with a
  display and 1.0-1.3 GiB free: 8,192 tokens at chunk 1024), then the chunk, the states and
  shorter contexts.
- The reserve applies to an automatic pool only. An explicit `--kv-capacity` keeps none, and so
  does an explicit `--max-context` at `--max-concurrency 1`, which makes the pool that one context
  (an explicit `--kv-capacity`). When the rung above the chosen one fits without the reserve, the
  startup warns and names the override: `the 1.00 GiB kept for the Windows desktop limits the
  context to <k>; --max-context <n> (or --kv-capacity <n>) gives it up, and the desktop
  may stall when Windows pages the card out` (at more lanes, `--max-context` with `--kv-capacity`).
- The selection is one pass with one need per rung, so more free memory never picks a lower rung,
  and never selects less.
  When no rung fits with the allowance, the last rung is taken if it fits on the warm-up's
  measurement alone (`reserve warm_up`): an asked plan the graph bound alone would refuse.
- The rungs are not set at a budget's edge: they come from the model's context and the options,
  never from the free memory, so the free memory always has the slack between the rung that fits
  and the one above it.

### The warm-up

The kernel warm-up runs at the chosen rung and measures what it took for good: kernel code, stack,
the probe's graphs, the Host tier's pinning. Then the rung is chosen again, once, on the free memory
left and with no allowance kept, since all they stood for is measured. The plan takes the first rung
of the same prefill chunk that fits (the warm-up covered the prompt widths of that chunk alone):
above the selected one where the allowances kept too much, below it where they kept too little. A
longer context gets graphs of its own, measured in turn, and from there the plan only moves down.
Until the rung's graphs are made, the first probe's count as part of their allowance: the driver
keeps them for the rung's own. The plan summary (`meta.plan`, the server-start record) has
`selected_rung`, the rung before the warm-up and the one `--plan` names, beside `rung`. When no rung
fits on the margins, the last rung is taken on its held bytes (`warm_up`), as the selection would
have taken it with that free memory.

The chosen rung keeps the tier it was admitted at. A `warm_up` rung was admitted on its held bytes
(no graph allowance, no warm-up allowance, no class reserve), so the plan holds the graphs from the
warm-up's first pass, as master did, and every check needs the held bytes beside the base margin:
what the prefill probe keeps never refuses it before a graph is measured (Gemma 4 31B IQ3_XXS + MTP
at 4 x 4,096 on an RTX 5080; an explicit `--max-context` at C > 1 under WDDM with a display, where
not even the survival rungs fit on the planner's graph bound). `plan_graphs_held` and `plan_warm_up_check` are
the pure steps the Engine runs; `tests/test_plan_ladder.cpp` replays the selection and the first
check, and the shortfall that moves a rung down.

### What the user sees

- The startup log: `plan | rung k of N: <context> tokens x <pool> contexts (<KV tokens>), <states>
  cached states, chunk <c> for <C> lanes (step <axis>, reserve kept|soft|warm_up) | free <GiB>
  after <GiB> of weights | <GiB> more would serve rung k-1, <GiB> the top | planned in <ms> ms`
  (`rung k-1 fits but for the <GiB> class reserve` when the reserve alone keeps the rung above
  out).
- A warning when the rung is below what the options ask for: a pool below every lane's asked
  `--max-context`, a survival rung, the class reserve not kept or limiting the plan, or a rung the
  warm-up moved down.
  It names the shortfall in GiB and the options that get more (`--max-concurrency`, a shorter
  `--max-context`).
- `/v1/models` `meta.plan_level` and `meta.plan` (the rung, the ladder's length, its sizes, the free
  and weight bytes, the shortfalls and the advice); every request record has `plan_level`, and the
  server-start record the whole plan summary.
- `ninferno-serve --plan` (`--plan --json`) prints the ladder with every rung's bytes and need, the
  rung the free memory picks now and the advice, then exits without serving. The weights are
  uploaded to size the rungs (the planner reads the bound model) and released; no tuner, warm-up
  or Program runs, so it takes the load's time (seconds from the page cache). A real start runs the
  load-time route tuner before it reads the free memory, and the code of the kernels it launched
  stays loaded, so `--plan` can read a little more free memory than the start; the start may then
  land a rung lower, and once its warm-up is measured the rung is chosen again, up or down.

### Without the weights

`runtime/engine/plan_dry_run.h` builds the ladder of a start from facts alone. Those facts are:
- the model's shape, from a GGUF header, a config.json or an artifact's text config;
- its weight bytes, from the tensor table or the listed file sizes;
- the device's VRAM class, compute capability, SMs (for the stack of its kernels) and class-reserve
  facts, from the CUDA device or a named board of `gpu_facts.json`.

It uses the functions a start uses: `plan_axes`, `plan_ladder_inputs`, `plan_margins` and
`plan_advice_margins`, then `plan_ladder`, `prune_plan_ladder` and `select_plan_rung`.
`construct_or_plan` calls the same seams. `tests/test_plan_dry_run.cpp` checks that the two
build the same rungs for the same options, and that every family the Engine serves has its row in
the one table of automatic storages the dry run and the Engine read (`family_storage`).

Only the rung bytes differ: a declared estimate of KV pages, states, rings, workspace and a graph
allowance.

Known gap, on the conservative side (principle 7): the dry prefill workspace is an upper estimate
(about chunk·(12·hidden + 3·ffn)·2 bytes plus the logits). A start sizes it from the family's
activation layout and the bound weights' route scratch (`build_workspace_plan`). For Qwen 3.5 9B
Q8_0 the dry workspace is 169 MiB where a start takes about 77 MiB at chunk 1024 (22 against about
17.5 MiB at chunk 128). On a card where the free memory sits near a rung boundary, the dry plan
(and so the quant rule and the planned context ceiling) can land one rung below the start: the
RTX 4070 Ti Q8_0 row of 21.10. It never lands higher. The fix (the dry workspace from the
family's layout plus each format's route scratch, tested equal to a start's) is separate work.

The free memory is either the device's now, less the weights, or that of an idle card of the class:
the VRAM less a declared driver share and a desktop share. It still only selects a declared rung.

The quantization rule (`largest_fitting_quant`, `runtime/engine/quant_rule.h`) is a pure function
of the listing, the shape and those facts, through declared constants: the own context per stream
it aims for (an asked one, or min(the model's own, 32K), stepping to 16K and 8K under Auto), the
quality floor (3.5 bits per weight) and the low-quality mark (3). Its tiers: own at or above the
floor, shared at or above it, then the same below it, then a survival rung (the desktop's reserve
given up). Within a tier the most bits per weight, then the bytes, then the label (a strict order).
The own context is probed at declared pinned contexts with the same plan, never measured. The rule
reads the idle-card free memory, so the same card type gets the same quantization.

### The configuration choice

The KV codec and the activation mode a start leaves automatic, and the speeds the plan shows, come
from `src/product/choice` ([Configuration choice](configuration-choice.md)). The decision (B1)
prices its candidates on the generation's reference card, a declared constant per generation,
never on the board: the board's clock and bandwidth enter only the estimates shown. It decides only
where its constants rest on two lab cards of the generation; elsewhere the family's defaults stand.
The drafter is B2 (depth under `fast`: its bytes are the same for the same chip type and request
schedule) and carries no accuracy term. Its gain is the speculation profile resolved for the board
(DECISIONS 87): on Ada and GB20x boards the lab did not measure, the round cost R(k) on the board's
own facts; on a lab board, its record or its generation's median; elsewhere the generation's lab
measurement or a published profile of a similar chip, whatever the board's rates. On the
registry's path the same chip type and rates get the same drafter (#618 step 6); the storages stay
the reference card's.
The quantization stays the rule above until a measured KLD curve over the quantizations exists.

### The fingerprint

The plan section records `rung`, `rungs` and the rung's `max_context`, `prefill_chunk`, `kv_tokens`
and `cached_device_states`, and `ring_tokens` where the requests share their sliding rings. The rung
the selection picked before the warm-up (`rung_selected`) and
the tier it was admitted at (`rung_reserve`) are the warm-up's measurement, recorded in the observed
section: they move `nm1` only, so a warm-up move that ends on the same rung keeps `nf1`. The free
memory itself is not recorded: two starts whose free memory picks the same rung have the same `nf1`.

The facts section also records `kernel_facts_sha256`, the digest of the committed kernel-facts
snapshot the prices read (the label the device's kernels run, `sass_arch`: "none" where it runs PTX
the driver compiled and the prices read none, or no snapshot is committed for it; ops/generic/kernel_facts.h), and `arch_row`, the
architecture table's row of the device's capability (core/arch_registry.h: its capability range and
every limit; row 0, the unlisted capability's, for one the table lacks). Two builds whose decisions
read the same facts then say so in their facts sections whatever their nvcc (their `nf1` values
differ by the build section all the same); a snapshot or table edit shows in it (#612 step 10).

### Against master's continuous fit

`tests/test_plan_ladder.cpp` replays the plan-levels review's scenarios (cards of 8 to 80 GB,
Linux headless or with a desktop, WSL with a display; Qwen 9B, 27B, 35B-A3B and gpt-oss) and four
RTX 5070 Ti rows measured on 21.10, with the review's byte arithmetic, against an emulation of
master's fit, the later reviews' rows where the reserve is given up and a 35B-A3B on a 32 GB card
with a display. With a Host tier (the review's rows) the delivered context is within 3 % of
master's or longer (no cached Device states give it more), the KV within 6 % at
`--max-concurrency` 4 and 8; the one exception is an 8 GB card under WSL with a display and
1.39 GiB free, where the 1 GiB reserve does not fit beside the floor quality: the ladder serves
8,192 tokens at chunk 1024 without the reserve (a warning), where master served 50,816 with none
left for Windows.

## Device identity

A CUDA ordinal is a position in one process's enumeration. `CUDA_VISIBLE_DEVICES` filters and
reorders it, and `CUDA_DEVICE_ORDER` defaults to `FASTEST_FIRST`, CUDA's own speed guess, so the
same cards get other ordinals on another run or machine. The rules:

- A choice among GPUs reads only the set of identities, sorted by PCI address and then UUID (the
  UUID separates MIG instances, which share their parent's address). The same cards give the same
  choice whatever the enumeration order.
- `--device N` counts the visible GPUs in that order, from 0, as nvidia-smi numbers them when
  `CUDA_VISIBLE_DEVICES` hides none; `--device pci:0000:01:00.0` and `--device GPU-<uuid>` name
  one board (`DeviceSelector`). Without `--device` the engine runs on GPU 0 of that order. The
  dispatcher finds the same GPU the same way and starts the engine build for it. The UI starts a
  process on a GPU with `CUDA_VISIBLE_DEVICES=<its UUID>`. `EngineOptions::device` stays a CUDA
  ordinal of the calling process (-1: GPU 0 of that order).
- Caches inside one process may be indexed by ordinal, which stays bound to its board for the
  process's life. Anything that outlives the process is keyed by the GPU class or, when it belongs
  to one board, by the identity, never by the ordinal.
- Logs name the board by PCI bus id and UUID beside the ordinal (the request log's `environment`).
- The identity is not hashed into the fingerprint: two boards of one chip type make the same
  decisions. It is printed beside the hash, to name the board the facts were read from: the
  startup line ends `| device 0000:01:00.0 GPU-…`, and `/v1/models` carries
  `meta.device_pci_bus_id` and `meta.device_uuid`.

MIG instances are not selectors: CUDA reports a MIG instance's UUID in the same 16 bytes as a
GPU's, and telling the two apart needs NVML's MIG handles, which no lab card here exercises.
`--device` therefore takes `GPU-` UUIDs only and prints every UUID with that prefix; a MIG
instance is chosen with `CUDA_VISIBLE_DEVICES=MIG-<uuid>`, after which it is the only visible
device and the default.

NInferno runs one GPU per process; there is no layout across GPUs. A future one must follow the
first rule.

## Fingerprint

The fingerprint is a hash of the following, plus a digest of the decision manifest:

- the facts and their sources;
- the build;
- the options;
- the plan level;
- the constants;
- the kernel hash.

The engine prints it at startup (`fingerprint | nf1-… | manifest nm1-… | ninferno-fingerprint/1 |
device <PCI bus id> <UUID>`, the board beside the hash;
the canonical text and the taint at debug level), exports it in `/metrics`
(`ninferno_decision_fingerprint_info`) and `/v1/models` (`meta.decision_fingerprint`,
`meta.decision_manifest`), writes it into the server-start record of the request log, and
`tools/bench/perf_matrix.py` writes it into every bench row. Two runs with the same fingerprint
must make the same decisions. The manifest, `nm1-…`, hashes the plan, the route lines and the
observed sizes: an option change moves the fingerprint only, a plan change both, a route or an
observed size the manifest only.

The route lines (`routes.*`, `src/runtime/engine/decision_routes.h`, #304) are the routes the
generic projection path's selector selects for this start, a bounded set: one line per distinct
problem the start ran before its fingerprint (format, policy, epilogue, N×K, the stored rows and
layout, the route profile: `invariant` for an exact start), with the route at every decode and
verify width 1..16 as runs of one route and the route at the prefill chunk, and a `problems` count
line. A call's own layout can still take it off the selected route (alignment, workspace), and a
problem first run after startup (a path the warm-up does not take) is not listed; a start whose
sizes are all pinned runs no warm-up and its count line says so. A line holds what its
replay needs besides the board's class and the route tables, so `replay_routes` asks the selector
again from the text alone, on a CPU against a board's class and a release's tables: the same lines,
or the lines that moved. They are in the startup log at debug level after the canonical text, and in
the request log's server-start record (`decision.routes`).

The `route_evidence` section (#614) has the same keys and a line of the same runs, each run naming
beside the route the authority that answered and the evidence it rests on:
`<route> authority=<name> evidence=<kind>`, and for an answer taken from another board
`donor=<board or class> d=<distance>`. A line carries a `one lane` or
`several lanes` clause where that round's runs (route and evidence) differ from the width-alone
runs.
Kinds: `pin`, `measured` (this board's own), `ranker` (the cost model, or a rule: a derivation from
the card's facts, or a literal fitted on one or more measured cards and applied to every board;
the evidence does not tell the two apart, and names no donor), `carried` (a board within the carry
distance), `transferred` (a donor beyond it, or a board with a quantity its driver did not report,
such as L2 or bandwidth: that quantity drops out of the distance, so the distance can read 0 and the
answer is still a transfer), `borrowed`, `predicted` (no table: the analyzer's price from the
board's facts, or under `authority=relative` the ranking fitted to lab races). Each section asks
the same deterministic selector, so the two name the same route at every width;
`replay_route_evidence` asks again from the text like `replay_routes`. It is in the manifest text
(the startup log at debug level, the server-start record's `decision.route_evidence`) and in no
hash: not in the fingerprint and not in the manifest's `nm1-` id, so every earlier fingerprint and
manifest id holds. The same fields end a
`describe_call` description (`ninferno_route_tune --describe 1`:
` authority=<name> evidence=<kind>[ donor=<board> d=<distance>]` after the kernel fields; a
described explicit route has none), and they name the route the call asked for: for a call without
workspace that takes the A16 heuristic's route, that heuristic's authority. `ninferno_route_tune
--selected-out` rows end with the `authority,evidence` columns, which describe the asked route
(the `selected` column is the route that ran after resolve_route), and `ranker`, the route the call
takes without a table or tuner entry.

## What will be promised

- Same fingerprint: same decisions.
- `--activations exact`: the same bytes on every card of a generation.
- `fast`: the same bytes for the same request schedule on the same chip type. At T ≤ 16 the bytes
  may depend on the batch's composition, and this is documented.
- Speed: a forecast with one of these labels:
  - *verified*: a lab card;
  - *covered*: within the lab's bounds for the generation;
  - *extrapolated*: laptops, MIG, the smallest chips;
  - *no estimate*: no lab card for the generation, an unknown ID, JIT, or a model constant whose
    lab cards disagree.

## Not allowed

- Any measurement on the user's machine: startup grids, tuning, calibration.
- A reference table that stores decisions.
- A law that turns SM count and clock into speed, used inside a decision without lab races it is
  held to. Such a law may only serve as a prior for UI estimates.
- Corrections by enforced over default power limit.
- 5 % clock buckets: they move the discontinuity, they do not remove it.
- Memory type (HBM/GDDR) as an input to a decision.
- An MMQ gate on `!fp32acc_full_rate`: it only works on wrong rates.
- A decision tree per generation: it overfits. The ranking's trees (DECISIONS 122) are one fit of
  every generation, and what they may decide on a board or shape without races is what boards and
  shapes held out of the fit showed.
- Batch-invariant `fast` by default: its cost is too high.
- A per-site profile (`--site-profile`). It is deferred until more than 10 % of covered cards leave
  their band.
- Promises of a confidence level that two lab cards per generation cannot support, such as "at
  least 90 %" or n/(n+1).

## Runtime observations

Where the engine observes the machine while it runs, and whether a decision reads it. Classes: (a)
logged or exported only; (b) moves only scheduling or latency, not the bytes of a fixed schedule
(S tier); (c) changes routes, bytes or depth.

| Observation | Where | Class |
|---|---|---|
| Context-cache planning search | `src/runtime/engine/context_cache/materialization_planner.h`, `src/runtime/engine/context_cache/capture_planner.h` | counted work units, no clock; the ResourceManager times the reported points (a) |
| Concurrent-prefill interleave | `src/runtime/engine/engine_core.h`, `src/runtime/engine/interleave_cost.h` | priced by shape, no clock |
| Decode run-ahead | `src/models/qwen3_5/program/round_pacing.h` | from the CPU-quota fact, no clock |
| Decode wait, spin or block | `src/models/qwen3_5/program/round_pacing.h` | (b), measured host lag |
| Grammar compile timeout | `src/structured/constraint.cpp` | (b), fails a request, no bytes |
| Queue expiry (`--pending-timeout-ms`) | `src/runtime/engine/engine_core.h` (submit, admission head and backfill), `src/models/qwen3_5/frontend/media_cache.cpp` | (b), expires a waiting request, no bytes |
| DFlash draft arrival, 30 s | `src/models/qwen3_5/program/decode.cpp` (`fill_dflash_draft_masks`) | (b), fails a stuck round, no bytes |
| Second transient CUDA error within 5 minutes | `src/runtime/engine/engine_core.h` (`kTransientCudaErrorWindow`) | (b), restarts the server instead of going on |
| Mask fill order, constrained DFlash drafting | `src/runtime/contract/token_mask.h` → `src/models/qwen3_5/program/decode.cpp` | declared mask time by constraint class, reasoning gate and draft shape, no clock |
| Device mask-release wait bound | `src/ops/kernel/sampling_device.cuh` | (c), open: ends a request |
| Load-time MoE and dense tuners | `src/ops/moe/moe_tune.cpp`, `src/ops/generic/generic_tune.cpp` | (c), maintainer tools only (`ninferno-perplexity`, `ninferno-dense`, `ninferno-gemma4`: `--dense-tune`, `--moe-tune`), off by default; `ninferno` and `ninferno-serve` refuse them. Off still reads the shipped measurements `routes/tuner/dense_tune.json` (DECISIONS 55) |
| A start's own timing: the duel and the rounds' word on the companion's tile | `src/ops/generic/route_duel_run.cpp`, `src/ops/generic/round_timer.cpp` | (c), the one measurement a release makes on the user's machine (above): times kernels and rounds at a model's first start on a board and keeps the winners and the verdicts in the cache directory for the starts after it. They enter the fingerprint (`sources.route_duel`, `sources.round_tiles`), and `--start-timing off` or `retune`, or `--round-tiles` given otherwise than `auto`, is taint |
| Local speculation tune (`ninferno spec-tune`, `ninferno-ui`'s calibrate action) | `src/spec/manifest.cpp` (`resolve_speculation`), `src/ui/app.cpp` (`make_launch`) | (c), opt-in: read only when named (`--spec-profile`; `ninferno-ui` names it only for a start that asks, `spec_profile`, never by itself), taint `local_spec_tune` |
| Free memory after warm-up | `src/runtime/engine/model_instance.cpp` | (c), open (gaps above) |
| Acceptance watchdog | `src/spec/watchdog.h` | counts of the request's own drafts, not a timing |
| Planning, transfer, phase, request and mask-host timings; CUDA event profiling; NVML in the UI | `src/runtime/engine/context_cache/resource_manager.h`, `src/runtime/contract/timing.h`, `src/runtime/engine/engine_core.h`, `src/structured/request_constraint.cpp`, `src/models/speculation/decoder.cu`, `src/serve/`, `src/ui/gpu_stats.cpp` | (a) |

## Review checklist

When a change adds or alters a decision, its PR states:

1. The decision's tier (B1, B2 or S).
2. The facts it reads, and that each is a device fact, the artifact, an option or a reference-table
   fact.
3. Which of the following it reads, and why; the answer must be none:
   - a timing;
   - a clock;
   - free memory, outside the plan level;
   - an environment variable;
   - a file written by an earlier run.
4. The lab cards that set its constants, and for a model constant its keys and tolerance.
5. A property test showing invariance where the tier requires it.

Route tables (`routes/*.json`, `routes/tuner/dense_tune.json`) and speculation profiles keyed by GPU
class remain only as a transition. They must be deterministic per chip type, and no new decision
keyed by card identity may be added. Once the lab experiments show what they are worth end to end,
they move out of the runtime into lab tools, replaced by rules over facts.
