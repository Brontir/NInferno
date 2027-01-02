# Tests

The retained tests protect `.ninferno` artifact framing and conversion, numerical Op contracts, model
frontends and Programs, runtime transactions, serving protocols and benchmark reports. They run
under CTest (C++ and Python) and are grouped by observable risk, not by mirroring source files.
Repository verification principles are in [AGENTS.md](../AGENTS.md); Op contract and CUDA guidance is
in [op-development.md](../docs/maintainer/op-development.md); performance checks belong to
[bench/README.md](../bench/README.md), not here.

## Quick start

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build build -j
ctest --test-dir build --output-on-failure
```

`cmake --preset dev` enables products, tests and benchmarks together and `ctest --preset dev` runs
the suite (see [Build system](../docs/maintainer/build-system.md)). Run GPU integration tests
serially. A focused run:

```bash
cmake --build build --parallel --target ninferno_sampling_test
ctest --test-dir build -R ninferno_sampling_test --output-on-failure
```

## Labels

Every test carries labels, and `tools/audit/ctest_labels.sh build` (the `ninferno_ctest_labels_test`
test) fails on a test without one. A test added with `ninferno_add_test(<name> LABELS ...)` or
`ninferno_add_op_test` (labeled `gpu` unless it says otherwise) gets them there; a test added with a
bare `add_test()` calls `ninferno_label_tests(<name> LABELS ...)` next to it. With a multi-config
generator pass the configuration: `tools/audit/ctest_labels.sh build Release` (or `CTEST_CONFIG`).
Choose `host` only when no path of the test needs a device: a CUDA runtime call whose failure is not
handled, a device allocation or a kernel launch (a test may probe for a device and skip its device
sections without one). A test that runs under a substituted device class and never touches the
device is `host`, one whose rows reach the device's properties is `gpu`. A test added with
`ninferno_add_op_test` and no `LABELS` is `gpu`; a host-capable op test says `LABELS host`.

| Label | Meaning |
|---|---|
| `host` | Runs and passes with no visible device: `CUDA_VISIBLE_DEVICES= ctest -L host` (checked with the driver installed; many host tests link the CUDA driver library, so a machine without one is not covered). Never combined with `gpu` or `real`. The tests that need an optional Python package (`torch`, `gguf`) or a build for sm_90+ still exit 77 where it is missing, and `ninferno_kernel_facts_test` (`host`, `slow`) fails without the CUDA toolkit's `cuobjdump`. |
| `gpu` | Needs a CUDA device; exits 77 (skipped) or fails without one. |
| `real` | Needs a model artifact, tokenizer fixtures or another input the checkout does not carry, and skips (77) without it. A real test that also runs the engine is `real` and `gpu`; a `real` test without `gpu` (a tokenizer or chat-template parity test) is in neither `-L host` nor `-L gpu`. |
| `golden` | Compares against a committed golden: the decision fingerprint, selector, choice and plan goldens (including the MoE plan). |
| `slow` | Over 60 s on one development GPU board. Add it to other labels: `ctest -L host -LE slow`. |
| `accuracy` | The accuracy dial (`tools/bench/accuracy_dial.py`, #1482): KLD of the numerics knobs and the NIAH fixtures against `tests/data/accuracy_dial_baselines.json`. The merge gate is `ctest -L accuracy -LE nightly --no-tests=error` (an empty selection fails). |
| `nightly` | Too long for a merge gate (the dial's nightly set); the nightly run takes it. |

```bash
ctest --test-dir build -L host -N                         # list what runs without a GPU
CUDA_VISIBLE_DEVICES= ctest --test-dir build -L host -j8  # run it
ctest --test-dir build -LE slow                           # everything but the slow ones
```

Plain `ctest` still runs every test.

## Build options

| Option | Default | Meaning |
|---|---|---|
| `BUILD_TESTING` | `OFF` | Build and register the tests. |
| `Python3_EXECUTABLE` | CMake's Python 3 | Interpreter for interop and frontend tests (Python 3.11 is the maintained version; the chat-template reference test uses Jinja2). |
| `NINFERNO_CONVERT_PYTHON` | `Python3_EXECUTABLE` | Interpreter with `torch` (and `transformers` for the oracle) for the converter-parity and Hugging Face oracle tests; they skip without it. |
| `NINFERNO_SHARED_OP_TESTS` | `OFF` | Link every test with device code against one shared library of the CUDA archives (`ninferno_ops_shared`) instead of each statically linking its own copy; the apps link as without it. Linux test trees only; see `docs/maintainer/build-system.md`. |

## Layout

| Path | Covers |
|---|---|
| `artifact/` | v3 framing, directory and binding records, codecs, sharding, selected-object materialization, Python-writer / C++-reader interoperability, poisoned-arena upload. |
| `convert/` | Python converter: source interpretation, Qwen and Gemma 4 logical mapping, recipe overrides and sharing, optional components, resources, proposals, numerical methods. |
| `convert_native/` | `ninferno-convert` (native): GGUF and Hugging Face inputs against Python twins, quantization numerics, format and recipe detection, fetch, drafter attachment. |
| `models/qwen3_5/` | Config and binding, frontend, state and context stores, workspace, MTP alignment, opt-in real Engine integration. |
| `models/gemma4/`, `models/dense/` | Loading, speculation, exact-output, window and CLI checks of those families; most need real artifacts. |
| `models/speculation/` | Draft depth, DFlash split, n-gram lookup (no GPU). |
| `ops/` | Semantic Op qualification against independent mathematical or state-transition oracles; Linear, LinearAdd, LinearSwiGLU and LinearPair suites are split by weight and activation path. |
| `chat/`, `text/` | Chat templates and tokenizer/Jinja behavior, including parity with `transformers`. |
| `oracle/` | Differential check of synthetic checkpoints against Hugging Face in FP32. |
| root `test_*.cpp` | Core storage, admission and resource policy, public API, serving protocols (OpenAI, Anthropic, HTTP), logging, request log, benchmark support, causal scoring. |
| `test_serve_corpus.py`, `test_registry_add.py` | Serving request-log schema versus its measurement consumer; the drafter-registry tool. |

`CMakeLists.txt` includes manifests from `cmake/`, `artifact/`, `convert_native/`, `models/*/`,
`oracle/` and `ops/`; registration helpers live in `cmake/NInfernoTests.cmake` and executables and
CTest working directories stay under `build/tests/`. `ops/op_tester.h` and `ops/op_check.h` own only
reusable device, guard and comparison mechanics; numerical tolerances are named by each semantic Op
suite (no cross-Op presets). `ops/quantized_weight.h` is the shared packed-weight fixture
(Q4/Q5/Q6/Q8, FP8, NVFP4): deterministic payloads, device `Weight` views, row views and independent
logical decoding.

A test that cannot run one case on this build or GPU (for example NVFP4 below the `120a` build, FP8
MMA below `sm_89`) prints `SKIP <case>: <reason>` and still passes; a test skipped as a whole exits
77, which CTest reports as skipped. A full pass on an older card is therefore not full coverage:
`tools/audit/ctest_skips.sh build` counts the last run's skipped cases by reason and by test. A
check that runs but cannot compare what it guards prints a line with `NOT CHECKED: `
(`ninferno_kernel_facts_test` built with another nvcc than its snapshot's: `KERNEL FACTS NOT
CHECKED: build nvcc X, snapshot nvcc Y (sm_NN): resources not compared`, #1509). CTest shows that
test only as `***Skipped` inside `100% tests passed` (and `LastTest.log` as `Test Passed.`), so
`ctest_skips.sh` lists those lines with their tests and exits 1: a merge gate runs it after the full
ctest and counts them as not run, not as passed.

A test that lacks what it compares with prints `NOT PREPARED: ` and what is missing: the chat
templates, tokenizers and the small GGUF that `python tests/prepare_references.py OUT` writes, or the
packages of `tests/convert_native/requirements.txt` in `NINFERNO_CONVERT_PYTHON`. `. OUT/env.sh`
names the files to the tests and sets `NINFERNO_TEST_REFERENCES`, with which `ctest_skips.sh` exits 1
over such a line; elsewhere it only lists it. A test that wants a model's artifact stays a plain
skip.

## Opt-in tests

Tests that need model artifacts or reference data skip (exit 77) when their variable is unset.
Artifacts are `.ninferno` files converted from Hugging Face checkpoints
(see the [conversion guide](../docs/weight-conversion.md)).

| Variable | Used by | Meaning |
|---|---|---|
| `NINFERNO_TEST_ACCURACY_ARTIFACT` | `ninferno_accuracy_gate_real_test` | The artifact the accuracy merge gate measures (Qwen3.5-9B Q4_K_M on the Ada stand whose card has a cell); the test skips only while it is unset, and fails when the file is missing or has no cell for this card. |
| `NINFERNO_TEST_ACCURACY_NIGHTLY_ARTIFACTS` | `ninferno_accuracy_nightly_real_test` | Artifacts of the nightly set, joined by the path separator (`:` on Linux; the 9B and Qwen3.6-35B-A3B UD-IQ2_XXS); each is judged, one failure fails the test. |
| `NINFERNO_TEST_ARTIFACT` | `ninferno_qwen3_5_prefix_real_test`, `_score_real_test`, `_moe_real_test`, `_dflash_real_test`, `_dflash2_real_test`, `_dflash_prefill_real_test`, `_speculative_invariants_real_test`, `_left_folds_real_test`, `_determinism_real_test`, `_plan_gate_real_test`, `_two_programs_real_test`, `_warmup_record_real_test`, `_vision_workspace_real_test` | Artifact to run the real Engine against. |
| `NINFERNO_TEST_ACTIVATIONS` | `_speculative_invariants_real_test` | `exact` (default), `fast` or `int8`: the activation mode of every engine the test builds, the scorer included. Only `exact` promises width invariance, so there a decisive log-probability gap fails. Under `fast` and `int8` (the ctest entry `..._fast` runs `fast`) a decisive gap is a WARN only: an NVFP4 projection takes A4 or A16 by call width (#440), and the scorer, at a third width, cannot tell which side a route favours. |
| `NINFERNO_TEST_PROBE_TOKENS`, `NINFERNO_TEST_PROBE_AT` | `_speculative_invariants_real_test` | Ids (`96719,95826`): print the scorer's log-probability of each after the prompt and the plain reference's first `PROBE_AT` (default 1) tokens, then end without the cases. |
| `NINFERNO_PREFIX_REAL_SCENARIO` | `_prefix_real_test` | Scenario; default `all`. Others: `attention`, `vision`, `concurrent`, `host-restore`, `last-alias-eviction`, `rewrite-branch`, `host-tier-wave`, `lone-conversation`, `crowded-conversations`, `late-request`, `shared-prompt-last-image`, `branched-conversation`, `anthropic-prefix-regression`, `shared-rewrite-materialization`, `pressure-resume`, `shared-prompt-pressure`, `private-checkpoint-pressure`, `source-pressure-protection`, `shared-replacement`, `private-long-anchor`, `rewrite-checkpoint-shared`, `rewrite-checkpoint`, `stream-observations`, `truncated-endpoint` (also part of `all`; needs no MTP: a dense artifact takes the truncated-endpoint path, a hybrid or sliding-window one reuses nothing), `cancel-after-capture` (also part of `all`; needs no MTP). The others need an artifact with MTP. |
| `NINFERNO_TEST_KV_DTYPE` | `attention` scenario | `bf16` (default), `int8`, `fp8`, `nvfp4`, `k8v4`. |
| `NINFERNO_TEST_SPECULATIVE` | `attention` scenario | `none`, `mtp` (default), `dflash`, `dflash2`; the artifact must carry the component. |
| `NINFERNO_TEST_BATCH` | `attention` scenario | Concurrent rows; default 2. |
| `NINFERNO_TEST_DRAFT_TOKENS` | `attention` scenario | Draft window; default 3 for MTP, 7 otherwise. |
| `NINFERNO_TEST_RUN_AHEAD_ARTIFACTS` | `_ordinary_run_ahead_real_test` | Artifacts for the decode run-ahead equivalence test. |
| `NINFERNO_TEST_SPEC_WAIT_ARTIFACT` (+ `_BACKEND`, `_K`, `_DRAFTER`) | `_speculative_wait_real_test` | Artifact (DFlash K=3 unless overridden) for the blocking-versus-spinning round-end equivalence test. |
| `NINFERNO_TEST_SUPPRESS_ARTIFACT` (+ `_BACKEND`, `_K`, `_DRAFTER`) | `ninferno_suppress_tokens_real_test` | Artifact (no drafts unless a backend is named) whose best-liked tokens are held back as `suppress_tokens` are. |
| `NINFERNO_TEST_CACHE_PATHS_ARTIFACTS` (+ `_ACTIVATIONS`, `_CONVERSATIONS`) | `ninferno_cache_paths_real_test` | Artifacts joined by `:`, one a family. Each conversation goes down four paths: computed, from the cache on the card, back from the host, after a preemption. `exact`, `fast` or `both` (default); only the conversations named. |
| `NINFERNO_TEST_FAST_PAIRS_ARTIFACTS` (+ `_KV`) | `ninferno_fast_against_exact_real_test` | Artifacts joined by `:`. The token fast would take at every place of exact's answers, with each KV format the model takes (or those of `_KV`: `bf16:int8:fp8:nvfp4:k8v4`), scored under exact. A release run names the current model of each family. |
| `NINFERNO_TEST_GEMMA4_DIR` | `ninferno_gemma4_loading_real_test`, `_speculation_real_test`, `_prompt_lookup_real_test` | Directory holding `gemma4_26b_a4b_nvfp4.ninferno`, `gemma4_26b_assistant_q8_sl98304r2.ninferno`, `gemma4_26b_dflash_q8.ninferno` and `gemma4_31b_nvfp4.ninferno` (config only); the loading test checks that both drafters refuse the 31B target. |
| `NINFERNO_TEST_GEMMA4_EXACT_ARTIFACT`, `NINFERNO_TEST_NARROW_ARTIFACT`, `NINFERNO_TEST_NARROW_DRAFTER` | `ninferno_gemma4_engine_exact_real_test`, `_narrowed_chunk_real_test` | Artifacts of the exact-output and narrowed-chunk tests. |
| `NINFERNO_TEST_GEMMA4_SIDE_ARTIFACT`, `NINFERNO_TEST_GEMMA4_SIDE_DRAFTER`, `NINFERNO_TEST_QWEN3_5_SIDE_ARTIFACT`, `NINFERNO_TEST_QWEN3_5_DFLASH2_SIDE_ARTIFACT`, `NINFERNO_TEST_QWEN3_5_DFLASH_SIDE_ARTIFACT` (each + `_DRAFTER`), `NINFERNO_TEST_DENSE_DFLASH2_SIDE_ARTIFACT`, `NINFERNO_TEST_DENSE_DFLASH2_SIDE_DRAFTER`, `NINFERNO_TEST_DENSE_DFLASH_SIDE_ARTIFACT`, `NINFERNO_TEST_DENSE_DFLASH_SIDE_DRAFTER` | `ninferno_speculation_side_drafts_real_test` | A Gemma 4 target and its MTP assistant, a Qwen 3.5/3.6/3.8 with its MTP layer, a DFlash2 or a DFlash drafter, a Muse Glimmer 1.5 and its DFlash2 drafter, and a gpt-oss and its DFlash one, for the side drafts' and copies' test: any of them. |
| `NINFERNO_TEST_GEMMA4_EVERY` | `ninferno_gemma4_loading_real_test` | When set, also loads every `.ninferno` found in `NINFERNO_TEST_GEMMA4_DIR` (each target and each drafter against the target of its size), one at a time. |
| `NINFERNO_TEST_GEMMA4_TEXT` (+ `_TARGET`, `_MTP`, `_DFLASH`, `_PROFILE`, `_DIAG`) | `ninferno_gemma4_window_real_test` | Token ids of ordinary text (with `NINFERNO_TEST_GEMMA4_DIR`), the target and drafters, the activation profile; listed at the head of `tests/models/gemma4/test_window_real.cpp`. |
| `NINFERNO_TEST_GEMMA4_WINDOW_STRICT=1` | `ninferno_gemma4_window_real_test` | Assert the decode-against-verify checks of a known-open window discrepancy; without it they are reported (KNOWN-OPEN), not asserted. |
| `NINFERNO_TEST_GEMMA4_REF` | `ninferno_gemma4_*_score_real_test` | Reference scores the Gemma 4 E2B/E4B score tests compare against (with `NINFERNO_TEST_GEMMA4_DIR`). |
| `NINFERNO_TEST_TOKENIZER_FIXTURES` | `ninferno_tokenizer_real_test` | Directory `tools/text/tokenizer_fixtures.py` writes: real tokenizers and the Hugging Face library's ids. |
| `NINFERNO_TEST_DENSE_ARTIFACTS`, `_TOKENS`, `_EXACT_ARTIFACT`, `_REUSE_ARTIFACT`, `_LONGROPE_ARTIFACT`, `_LONGROPE_TOKENS`, `_DFLASH_ARTIFACT`, `_DFLASH_DRAFTER`, `_DFLASH_DEPTH` | `ninferno_dense_*_real_test` | Artifacts and token files of the dense-model real tests. |
| `NINFERNO_TOKENIZER_PARITY_DIR` | `ninferno_qwen3_5_tokenizer_parity_test` | Directory written by `hf_tokenizer_parity.py` with a checkpoint's tokenizer files and expected ids. |
| `NINFERNO_CHAT_TEMPLATE_PARITY_DIR`, `_ROOT` | chat-template parity tests | `_DIR`: the directory `tests/models/qwen3_5/hf_chat_template_parity.py` writes (Qwen 3.5 test); `_ROOT`: the one `tests/chat/hf_chat_template_parity.py` writes (every template). |
| `NINFERNO_DET_*` (`_PHASES`, `_KV`, `_SPEC`, `_K`, `_GRAPHS`, `_HEAD`, `_ACTIVATIONS`, `_DRAFTER`, `_DUMP`, `_COMPARE`, ...) | `ninferno_qwen3_5_determinism_real_test` | Phases, configuration matrix and references of the determinism contracts; each is listed at the head of `tests/models/qwen3_5/test_engine_determinism_real.cpp`. |
| `NINFERNO_TEST_FORMATS=iq3xxs,q6k,...` | generic Linear test | Run only the listed formats (quick check of what a change touches); unset runs all; fails if nothing matches. |
| `NINFERNO_GGUF_CASES=frag,kquant,...` | `synthetic_gguf.py` | Run only those case groups. |
| `NINFERNO_OP_REPORT_STATS=1` | Op suites | Print one `OP_ERROR_STATS` record per comparison (case label, actual error, active limit, ratio). Reporting only; the verdict is unchanged. |

Examples:

```bash
NINFERNO_TEST_ARTIFACT=$PWD/out/qwen3_8_27b_nvfp4.ninferno \
  ctest --test-dir build -R ninferno_qwen3_5_score_real_test --output-on-failure

NINFERNO_TEST_ARTIFACT=$PWD/out/qwen3_6_27b.ninferno \
NINFERNO_PREFIX_REAL_SCENARIO=attention NINFERNO_TEST_KV_DTYPE=fp8 \
NINFERNO_TEST_SPECULATIVE=mtp NINFERNO_TEST_BATCH=2 \
  ./build/tests/ninferno_qwen3_5_prefix_real_test

NINFERNO_TEST_GEMMA4_DIR=/path/to/gemma4/artifacts \
  ctest --test-dir build -R ninferno_gemma4_loading_real_test --output-on-failure

NINFERNO_OP_REPORT_STATS=1 \
  ctest --test-dir build -V -R '^ninferno_(rmsnorm|softmax_attention)_test$'
```

The real Engine tests check behavior and state accounting, not another numerical path's generated
tokens as a golden. `ninferno_qwen3_5_score_real_test` checks a full 1,024-column score tile,
overlapping target suffixes and repeated-window State/KV isolation.

### Real loading test

`ninferno_qwen3_5_loading_real_test` takes explicit arguments instead of an environment variable:

| Option | Meaning |
|---|---|
| `--artifact PATH` | Artifact; without it the test skips. |
| `--vision` | Load the Vision component. |
| `--speculative B` | `none`, `mtp`, `dflash` or `dflash2`. |
| `--proposal H` | `full` or `optimized`. |
| `--scoring` | Causal-scoring purpose. |
| `--host-only` | Check semantic binding without uploading weights (does not build a Program). |

```bash
./build/tests/ninferno_qwen3_5_loading_real_test \
  --artifact out/qwen3_6_27b.ninferno --vision --speculative mtp --proposal optimized
```

### DFlash and DFlash2 Engine integration

`ninferno_qwen3_5_dflash_prefill_real_test [dflash|dflash2]` (default `dflash2`) checks KV contents
after a StateImage fork and a conflicting decode binding, including shortened chunks and oversized
local/full KV appends, with `NINFERNO_TEST_ARTIFACT` pointing at an artifact that carries the draft
component:

```bash
NINFERNO_TEST_ARTIFACT=out/qwen3_8_27b_nvfp4.ninferno \
  build/tests/ninferno_qwen3_5_dflash_prefill_real_test dflash2
```

`ninferno_qwen3_5_dflash2_real_test` takes positional arguments:

| Position | Default | Meaning |
|---|---|---|
| 1 `K` | 15 | Draft tokens. |
| 2 | 1 | CUDA Graph enabled. |
| 3 | 1 | Optimized head enabled. |
| 4 | 8 | Maximum batch `B`. |
| 5 | `bf16` | Target KV dtype (any of `bf16`, `int8`, `fp8`, `nvfp4`, `k8v4`). |
| 6 | 0 | Vision enabled. |
| 7 | 3 | Extra Device StateImage slots (0 exercises Host snapshot/restore). |

```bash
NINFERNO_TEST_ARTIFACT=out/qwen3_8_27b.ninferno \
  build/tests/ninferno_qwen3_5_dflash2_real_test 7 1 0 2 bf16 1 0
```

It checks output budgets, speculative activity, forced thinking-control append, penalty-enabled
sampling, compact batches with unequal budgets, same-route same-seed replay, retained and fresh
prefix behavior and the absence of a full backend KV pool. A fixture shared with DFlash starts
decode at token 63, verifies across the page boundary, stops after one target column at token 64 and
checks the retained frontier and subsequent generation with and without reuse. `K>=7` also
exercises a stop inside a licensed block; `K=15` adds oversized prefill, local ring wrap and the
logical capacity tail. Exact floating-point route parity is not asserted; the Op suites are the
numerical oracle.

## Numerical suites

**Softmax attention.** `ninferno_softmax_attention_test` runs under CTest as separate tests: the base
test (`--other-only`: plain, packed and context attention), one test per causal KV dtype
(`ninferno_softmax_attention_{bf16,int8,fp8,nvfp4,k8v4}_test`, `--kv-dtype T`) and
`ninferno_softmax_attention_unwritten_test` (`--unwritten-only`). Run the executable directly with
`--causal-only` (all KV types) or `--kv-dtype bf16|int8|fp8|nvfp4|k8v4|all`. The causal suite covers
prefill, decode and speculative widths, batched prefixes, cache effects, and Graph replay with
changing live lengths, with small, unit-RMS and RMS1.8 Q/K inputs. The FP64 oracle keeps internal Q
quantization error, which the INT8 and FP8 compute budgets account for. Large reference calculations
use at most eight CPU workers while preserving each output's FP64 accumulation order; the runner
prints elapsed time per KV type.

**Linear.** Suites are independent per weight and activation path:

```bash
cmake --build build --parallel --target \
  ninferno_linear_q4_a16_test ninferno_linear_q5_a16_test \
  ninferno_linear_q6_a16_test ninferno_linear_q8_a16_test
ctest --test-dir build -R '^ninferno_linear_(q4|q5|q6|q8)_a16_test$' --output-on-failure
```

All Linear files use `ops/linear/linear_test_common.{h,cpp}` and the shared weight fixture, which
produces the complete packed GPU payload and exact-decodes the logical rows for the single
`cpu_linear_gemm_fp64()` reference. That reference accumulates naively in double and never
reproduces a route's activation quantization, staging, reduction tree or BF16 rounding. Each
activation compute path has one centrally defined tolerance for its whole suite, and test files call
only public `linear()`. The Linear, LinearAdd and LinearSwiGLU common sources compile once into a
support library; libraries and Op test executables receive `-fno-fast-math` and
`-ffp-contract=off` on GNU/Clang.

## Python suites

```bash
python3 -m pytest tests/artifact tests/convert tests/test_serve_corpus.py
```

They exercise conversion and encoded output without running inference (Python 3.11 with the
suites' dependencies); C++ binding and Engine tests cover consumption of the result. The evaluation
coordinator has its own environment and tests ([eval/README.md](../eval/README.md#verification)).

## Serving smoke checks

These need a running server and a real artifact, so they are not CTest tests. Start a server, then
run the clients from [tools/README.md](../tools/README.md#serving-smoke-checks):

```bash
./build/apps/ninferno-serve out/qwen3_6_27b.ninferno --host 127.0.0.1 --port 18080
python3 -m tools.smoke.serve_contract --base-url http://127.0.0.1:18080 --model qwen3.6-27b
```

`serve_thinking_preservation.py` starts and stops its own server, submits a fixed two-step tool
history (messages in
[`fixtures/serve/qwen3_6_thinking_preservation.json`](fixtures/serve/qwen3_6_thinking_preservation.json)),
compares stripped and preserved closed-turn prompt lengths and verifies compatible prefix reuse,
speculative execution, frontier bounds and Responses inheritance:

```bash
python3 tools/smoke/serve_thinking_preservation.py --artifact out/qwen3_6_27b.ninferno --backend mtp
python3 tools/smoke/serve_thinking_preservation.py \
  --artifact out/qwen3_6_35b_a3b.ninferno --backend dflash
```

## What belongs here

A permanent test protects one current risk: exact artifact bytes, geometry, binding or conversion
transforms; a numerical Op contract with an independent oracle; model frontend or Program behavior
(frontier, prefix, MTP, multimodal); token commit, stop and cancel consistency; observable public
benchmark or OpenAI/Anthropic behavior; or a reproduced supported bug. Performance-only assertions
belong in benchmarks. Source scans, implementation-shape assertions, trivial getters, retired
command surfaces and broad additions without a concrete regression risk do not.
