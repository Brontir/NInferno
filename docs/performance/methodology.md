# How the performance numbers are measured

Every number in the [performance matrix](README.md) and on the GPU, model and per-pair pages comes from one
protocol, run the same way on every GPU by [`tools/bench/perf_matrix.py`](../../tools/bench/perf_matrix.py).
The pages are generated from [`data/bench.jsonl`](data/bench.jsonl) by
`tools/docs/gen_performance.py`; nothing in them is edited by hand.

## Setup

- **Model.** Converted by `ninferno-serve` from the Hugging Face repository named in the row
  (`recipe`: the repository and its `--quant` label, or, for NInferno's own conversion of a
  checkpoint, its `--recipe` name, e.g. `Qwen/Qwen4-35B-A3B-FP8 --recipe qwen4_q4`), exactly as the
  [quick start](../../README.md#quick-start) does. The model page links the original checkpoint.
- **Server.** A Release build for the GPU's architecture, started fresh for each workload with the
  flags listed on the pair's page and `--max-concurrency` equal to the workload's concurrency (1 for
  the long prompts and C=1, 4 for C=4, 8 for C=8), so the server is sized for its load as a user
  would size it: more concurrent slots leave less memory for a drafter, and `--spec auto` then
  decodes without speculation. The startup log's `speculation |` line is kept with the row.
- **GPU.** One GPU at stock clocks and power limit; the driver, CUDA version and power limit are
  recorded with every row (`machine`). The rows record no operating system, but every driver
  version they record has three parts, such as 615.71.09, as Linux drivers report it; Windows and
  WSL 2 report a two-part version, such as 581.57. So the machines ran Linux, and no row is from
  Windows or WSL 2.
- **Release.** Each page's footer names the NInferno builds its rows were measured with:
  `0.1.0-beta.1`, `0.1.0-beta.2` are those releases; `0.1.0-beta.2-rc` is the candidate build of
  beta.2 before its tag; a commit hash (`d0846d74f`) is a build of `master` at that commit; `0.1.0`
  marks rows measured in October 2026, before the betas were numbered. Some short-chat rows of
  2026-12-03 carry no label (the run did not record its build); a footer lists only the labels
  it finds, so they add none. A page that names only an
  older release has not been measured again since.
- **Sampling.** Greedy (temperature 0) for every number, so repeated runs generate the same tokens.
  Each workload starts with one untimed warm-up request.

## Long prompt: prefill and single-stream decode

Six different English prompts of about 24,000 tokens: slices of Federal Register documents published
in September and October 2026 (public domain, new to every model measured, so no model has
memorized them; [`long_niah_256k.json`](../../examples/cli/messages/long_niah_256k.json)), each
followed by a request to summarize the text section by section.

- **Prefill** is prompt tokens divided by the wall time of a request with `max_tokens=1`.
- **Decode @24K** is the same prompt with `max_tokens=512`, streamed: the tokens after the first
  divided by the time from the first token to the last. The prompt's cost never enters it, so a
  server that recomputes the prompt and one that reuses it from a prefix cache measure the same
  decode after a 24K-token context. (Rows before 2026-11-05 divided the completion by the whole
  request with the prefix cached, which counted the cached request's small prefill too.)
- Each value is the median over the six prompts; the row records min..max (`spread`).

## Short chat: aggregate decode at C=1, 4 and 8

Twenty fixed short prompts (code, SQL, writing, translation, reasoning; listed in the tool), each
answered with up to 512 tokens. C client workers send them concurrently, worker *k* taking prompts
*k*, *k+C*, ….

- **C=n** is all completion tokens of the wave divided by its wall time: the throughput a
  server with *n* concurrent users delivers. **One stream** is C=1; **all streams** is the
  fastest C above 1 (up to 8).

## Reading the numbers

- Prefill and decode are never mixed in one number.
- Decode includes speculative decoding when the setting uses it (MTP, DFlash, DFlash2): tokens
  counted are decoded output tokens, so speculation shows up as more tokens per second. The text
  that closes the thinking at its budget is committed without a decode and is not counted. (Rows
  before 2026-12-31 count it, 25 tokens an answer on Qwen: where every answer of 512 tokens reached
  the budget, they are 4.9 % too high. The engine comparisons run with thinking off and never had
  it.)
- A matrix cell shows one stream / all streams, each at its own best setting. The GPU and model
  pages give one row per pair (weights, one stream, all streams with its concurrency, prefill and
  decode after 24K tokens), every column at its own best setting. The pair's page lists every
  setting measured (weights, speculation, KV format, every workload, the date), the commands of
  the best ones and the server flags.
- A blank matrix cell means the pair was not measured; a dash, that one workload was not, for
  example because the model does not fit.
- Quality rows (`perplexity`, `acceptance`, `greedy_match`; see [perplexity](../perplexity.md)) are
  shown where the data has them and never enter the speed tables. Other engines' rows are in
  [`data/compare.jsonl`](data/compare.jsonl) and appear only in the
  [engine comparisons](compare/README.md).

## Speculation under load

`--spec auto` runs its load table. Until DECISIONS 106 a pair that was not measured stopped drafting from two
requests at once; since then every table is priced on the card from the round's facts. For C=4 and C=8 the speculative setting was therefore also run with the startup's own
choice forced (`--spec X --draft-tokens D`), and the page shows the faster of the two for each cell. Only
that faster row is kept in `bench.jsonl`; the slower runs are in the measurement logs, not in the data.
A cell with a footnote marker explains a result that needs one.

## Engine comparisons

[NInferno against other engines](compare/README.md) compares engines only on identical inputs. Every
row of [`data/compare.jsonl`](data/compare.jsonl) is taken by `perf_matrix.py` against each engine's
OpenAI-compatible server with the protocol above, and a comparison holds the rows of one group:

- **The same weights file**: repository, revision and sha256 in the row's `weights` (a GGUF for
  NInferno, llama.cpp, ik_llama.cpp and Ollama; the same Hugging Face checkpoint for NInferno, vLLM
  and SGLang; for ninfer-all, the source GGUF its published artifact keeps byte for byte).
- **The same speculation method and depth**: none against none, MTP ×3 against MTP ×3, drafting the
  full depth every round (llama.cpp `--spec-draft-n-min = --spec-draft-n-max`, ik_llama.cpp
  `mtp:n_max=K,n_min=K,p_min=0`, NInferno `--draft-tokens K --ngram-draft-tokens 0`, vLLM and SGLang
  their MTP with K speculative tokens).
- **The same KV-cache width**: 16 bits (F16 or BF16, whichever the engine runs: NInferno, vLLM and
  SGLang BF16, llama.cpp, ik_llama.cpp and Ollama F16), and in their own groups 8 and 4 bits.
- **The same prefill batch**, 2048 tokens: llama.cpp and ik_llama.cpp `-b 2048 -ub 2048`, NInferno
  `--prefill-chunk 2048`, vLLM `--max-num-batched-tokens 2048`, SGLang `--chunked-prefill-size 2048`,
  Ollama `num_batch 2048`.
- **The same server shape**: one slot per stream (`-np C`, `--max-concurrency C`, `--max-num-seqs C`,
  `--max-running-requests C`, `OLLAMA_NUM_PARALLEL=C`), a fresh server for each concurrency, a context
  of 32768 tokens for one stream and 8192 per slot for C=4 and C=8.
- **The same requests**: greedy, thinking off (`chat_template_kwargs.enable_thinking=false`; Ollama
  `reasoning_effort: none`), every answer exactly 512 tokens (`ignore_eos`). Ollama cannot ignore its
  stop tokens, so its groups use the long-answer chat prompts (`perf_matrix.py --long-answers`, prompt
  set `short_chat_20req_long`) for every engine of the group.

A group is shown only when every engine's prompt token counts are identical and every answer has
exactly 512 tokens; a group measured otherwise is listed as not comparable with the reason. What an
engine does inside (kernels, activation precision, CUDA graphs, prefix caching, memory fractions) is
its own choice. A combination that does not fit an engine on a GPU has no row. Ratios divide
NInferno's tokens per second by the other engine's. A looser second level, on the model pages,
compares one model's different weight formats of the same nominal width (a GGUF Q4 against AWQ
4-bit or NVFP4).

## Reproducing a row

```bash
./build/apps/ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_XL --with-drafters \
  --max-context 32768 --max-concurrency 1 > serve.log 2>&1 &
python3 tools/bench/perf_matrix.py --port 8080 --concurrency 1 --server-log serve.log \
  --jsonl docs/performance/data/bench.jsonl --model Qwen/Qwen3.6-35B-A3B \
  --recipe "unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_XL" --spec dflash --kv auto \
  --flags "--max-context 32768 --max-concurrency 1"
# --server-log: with --kv auto each row records the KV format the server runs (kv_chosen), and the
# page's KV column reads "auto (bf16)"
# then a fresh server with --max-concurrency 4 and --skip-long --concurrency 4, and with 8
python3 tools/docs/gen_performance.py          # rewrites docs/performance/** and the README blocks
python3 tools/docs/gen_performance.py --check  # fails when a page differs from the data
```

To measure a whole GPU again on a new build (before a release), `tools/bench/perf_refresh.py plan
--gpu "RTX 4090" --version <VERSION>` writes the script that starts the server with each setting
bench.jsonl holds for that GPU and runs `perf_matrix.py` on it, the README's rows first;
`perf_refresh.py merge --new <its rows>` then replaces each row measured again, faster or slower.
