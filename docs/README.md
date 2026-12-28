# NInferno documentation

Start with the [project README](../README.md): install NInferno for your GPU, then pick a model in
the [local page](ui.md) or serve one straight from its Hugging Face checkpoint.

## User guides

| Document | Purpose |
|---|---|
| [Release notes 0.1.0-beta.3](release-notes/v0.1.0-beta.3.md) | **the newest release**: Inkling-2-Mini measured, Qwen4-35B-A3B from the official FP8 checkpoint, speculation under load on Turing and Volta, how to update |
| [Release notes 0.1.0-beta.2](release-notes/v0.1.0-beta.2.md) | Qwen4-35B-A3B, faster speculation at several requests |
| [Release notes 0.1.0-beta.1](release-notes/v0.1.0-beta.1.md) | the first public beta: what is in it, how to install, known limitations, how to report a problem |
| [0.1.0: what to know](release-notes/v0.1.0.md) | not a release yet: the running notes of the 0.1.0 line (its betas and the 0.1.0 release to come), what changed and what to expect if you come from another server |
| [Performance](performance/README.md) | measured prefill and decode speed for every GPU × model, with a page per GPU, per model and per GPU × model |
| [The local page](ui.md) | `ninferno-ui`: pick, download and run models in the browser, its options |
| [Windows](windows.md) | install, updates, which version runs, the engine folder and its command line |
| [Building from source](building.md) | your own build, Docker images and release archives |
| [Methodology](performance/methodology.md) | how the performance numbers are measured and how to reproduce them |
| [HTTP serving](serving.md) | start a server, the main options, endpoints and examples, speculation, memory, authentication |
| [Serving reference](reference/serving.md) | every request field, compatibility rule, state, log line and error code |
| [CLI](cli.md) | text, chat history, image and video input, sampling, speculative decoding, runtime options |
| [Weight conversion](weight-conversion.md) | official recipes per architecture, custom formats and sources, drafters, artifact output |
| [Perplexity](perplexity.md) | fixed-corpus and custom-text causal perplexity, comparison rules and reports |
| [CLI examples](../examples/cli/) | committed text, multimodal, thinking, long-decode and long-context inputs |

The executable `--help` output is the exact source for option spelling and defaults.

## Words used here

- **Token:** the piece of text a model reads and writes, a word or part of one. Speeds are in
  tokens per second (tok/s).
- **Prefill and decode:** prefill reads the prompt; decode writes the answer, one token after
  another.
- **Context:** how many tokens one request can hold: system prompt, history, documents and the
  answer together. `--max-context` caps it.
- **KV cache:** the memory where the model keeps what it has read of each request, so it does not
  read it again for every new token. It grows with the context and is, after the weights, the
  largest use of GPU memory. `--kv-dtype` sets how many bits each entry takes.
- **Stream, request:** one answer being written. `--max-concurrency N` lets N of them run at
  once (1 to 8); "8 streams", "C=8" and "8 requests" mean the same. More wait in a queue. A user
  is not a stream: one person's app may send several requests at once (an agent, a chat that
  writes a title beside the answer), and each takes a stream.
- **Speculative decoding:** a small, fast drafter guesses the next few tokens, and the model checks
  all of them in one step and keeps the ones it agrees with. The answer is the model's own; it only
  comes faster ([how](serving.md#speculative-decoding)).
- **Drafter:** what makes those guesses. Some are inside the model (MTP), some are a separate
  download (DFlash, DFlash2, the Gemma 4 assistant): [separate drafters](serving.md#separate-drafters).
- **MTP** (multi-token prediction): extra layers, trained with the model, that guess the tokens
  after the next one. Qwen3.5 to Qwen4 carry them in their own weights.
- **DFlash, DFlash2:** separate drafters that guess a whole block of tokens in one pass. DFlash2
  is the newer kind (Qwen3.8, Qwen4).
- **Depth, draft tokens:** how many tokens the drafter guesses per step (`--draft-tokens`). "mtp ×3"
  in the tables means MTP, 3 tokens deep. Deeper pays when the guesses are often right; with more
  requests at once the depth drops.
- **`--spec auto`:** the default. It runs the drafter and depth measured for this model on this
  kind of GPU, with its load table. `--spec none` turns speculation off.
- **Load table:** how deep to draft by how many requests decode at once, as `L:D` pairs: from `L`
  requests, at most `D` tokens; `D` = 0 turns drafting off. `2:3,9:0` drafts fully for one
  request and 3 deep from two. The startup log prints it (`load ...`); `--spec-load` replaces it.
- **Quant names:** labels of a GGUF file's compression, from its publisher. The number is about the
  bits per weight: `Q4_K_M` is a 4-bit "K" quant, medium mix; `IQ3_XXS` a 3-bit "i-quant", the
  smallest of its kind. `UD-` marks Unsloth's Dynamic files, which keep more bits where the model
  is sensitive. Fewer bits: a smaller file, a little less accurate.
- **MoE, A3B:** a mixture-of-experts model uses only part of its weights for each token:
  `35B-A3B` has 35 billion weights, about 3 billion active per token. It runs much faster than a
  dense model of the same size, which uses all of them.
- **KLD** (KL divergence): how far a model's next-token probabilities drift from a reference run of
  the same model, such as 16-bit weights or another engine. 0 means identical; smaller is closer.

## Repository guides

- [Benchmarks](../bench/README.md)
- [Tests](../tests/README.md)
- [Tools](../tools/README.md)
- [Capability evaluation](../eval/README.md)

## Maintainer references

The references under [`maintainer/`](maintainer/) record the architecture, model, artifact and
maintenance contracts. [Engine architecture](maintainer/engine-architecture.md) is the top-level
reference; the others own narrower contracts:

| Document | Responsibility |
|---|---|
| [Deterministic decisions](maintainer/deterministic-decisions.md) | the pillar: decisions from chip facts, the artifact and options; tiers B1/B2/S, the fingerprint, what is promised and forbidden |
| [Configuration choice](maintainer/configuration-choice.md) | the KV codec, activations and quantization the engine picks when left automatic: memory, speed and accuracy from facts, the trade, what a decision reads, the explanation |
| [GPU facts table](maintainer/gpu-facts.md) | the PCI-ID reference table: fields, the reference clock, how facts are derived, adding a SKU |
| [Gap map](maintainer/gap-map.md) | measured kernel times against the counted DRAM and tensor laws: what `tools/bench/gap_map.py` computes and what it finds |
| [Kernel proposals](maintainer/kernel-proposals.md) | the register of proposed kernels: regime, counted law, the prediction frozen before the build, the A/B and the decision |
| [Kernel proposals of December 2026](maintainer/kernel-proposals-2026-12.md) | the entries of the drafts merged that month, on a page of their own |
| [Engine architecture](maintainer/engine-architecture.md) | model/config/weight ownership, loading-to-execution flow, requests, scheduling, transactions and graphs |
| [Making a release](maintainer/release.md) | the pinned build machine (Ubuntu 24.04, CUDA 13.4.92 and 12.8.93), the checklist from the tag to the release server and the GitHub release |
| [Serving a router from behind NAT](connect.md) | experimental, built from source only, not in the release: `ninferno-connect` dials a router of your own (not published), which sends its requests back over that connection |
| [Branches, tags and builds](maintainer/branches.md) | `master` for development and nightly builds, `main` for the released code, version labels (beta, rc), fixing a release |
| [Build system](maintainer/build-system.md) | CMake targets, source ownership, CUDA compilation boundaries, presets and developer configuration |
| [Artifact container](maintainer/artifact-container.md) | the `.ninferno` directory, objects, logical bindings, uses, resources and file framing |
| [Numeric formats](maintainer/tensor-formats.md) | represented values, codes and scales, conversion arithmetic |
| [Storage layouts](maintainer/storage-layouts.md) | packing, plane offsets, padding, encoded sizes and view addressing |
| [Qwen3.5 model](maintainer/qwen3_5-model.md) | dense/MoE mathematics, instance config, logical parameters, MTP, Vision and state |
| [Gemma 4 model](maintainer/gemma4-model.md) | Gemma 4 units, mathematics, KV pools, fused ops, drafters and the verify rule |
| [Qwen4 model](maintainer/qwen4-model.md) | hyper-connections, QSA indexer, PLE engram, conversion (GGUF and HF FP8), state and the speculation state contract |
| [DFlash and DFlash2](maintainer/dflash.md) | conditioning, masked draft computation, proposal distributions and backend state |
| [Resource scheduling and context cache](maintainer/resource-scheduling-and-context-cache.md) | candidate selection, retention, materialization and device/host checkpoint policy |
| [Paged KV context store](maintainer/paged-kv-cache.md) | typed pools, pages, replicas, address spaces, reservations and consumer views |
| [ReplaySSM GDN](maintainer/replayssm-gdn.md) | raw transition records and commitment of the verified state prefix |
| [Op development](maintainer/op-development.md) | semantic boundaries, source ownership, numerical qualification and performance evidence |
| [Operational logging](maintainer/logging.md) | log ownership, presentation, severity and data policy |
| [Maintainer options and environment variables](maintainer/environment.md) | route tables, lab tuners and debug options; the output-only variables for numerics dumps and fault injection |
| [Linear benchmark](maintainer/linear-benchmark.md) | pure Linear measurement, metrics and suites |
| [Linear tuning and reports](maintainer/linear-tuning.md) | tuning ranges, priority points, dispatch trade-offs and report format |
| [Route rules](maintainer/route-rules.md) | the literal thresholds of the generic path's route selection: what each rule is, what it rests on and its margin |
