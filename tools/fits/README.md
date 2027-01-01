# Fits

Each constant the configuration choice could not derive from chip facts alone comes from one of these scripts, run on the measurement rows in `data/` and in `tests/fixtures/choice/` (cards are named by board). Rerun a script after new rows land to see whether its constant still holds. [`docs/maintainer/decisions.md`](../../docs/maintainer/decisions.md) records why each one exists.

| Script | Constant | Inputs |
|---|---|---|
| `speed_model/fit_decode.py` | decode rows per generation (`src/product/choice/choice_constants.h`) | `tests/fixtures/choice/decode_measured.json`, `decode_census.json` |
| `speed_model/fit_moe_decode.py` | the routed-expert share of an MoE decode step (decision 65) | `tests/fixtures/choice/speed_measured.json` |
| `prefill/fit_prefill.py` | prefill linears and attention per generation (needs NumPy) | `data/prefill/rows.json` |
| `prefill/fit_gemma_prompt.py` | the calls of Gemma 4's prompt kernel, `kGemmaPromptCost` (decision 155) | `data/prefill/gemma_prompt.json` |
| `moe/expert_slots.py` | `kR8MeanSlots`, `kR8MeanSlotsCheap`, `kR8MeanSlotsDear`, up to how many slots an expert R8 decodes a routed gate/up (`src/ops/moe/moe_internal.h`, decision 136) | `data/moe/expert_slots.csv` |
| `moe/wide_slots.py` | `kMoeWideReadBytes`, `kMoeStreamReadBytes`: up to how many slots an expert a verify keeps the streaming tiles, by the bytes a weight takes (the same file, decision 184) | `data/moe/wide_slots.csv` |
| `moe/w4a8_tiles.py` | `kMoeNarrowTileSlots`, `kMoeMiddleTileSlots`: the int8 expert tile of a wide call by the slots an expert has; `kMoeLightReadClocks`, `kMoeHeavyReadClocks`: how many CTAs of it an SM holds, by the clocks its share of the memory takes for a weight (the same file, decision 195) | `data/moe/w4a8_tiles.csv`, `src/core/data/gpu_facts.json` |
| `moe/down_steps.py` | `kDownWarpSteps`, the steps of the K loop a warp of the routed down stage makes (the same file and decision) | `data/moe/down_steps.csv` |
| `prefill/fit_prompt_attention.py` | the prompt attention's schedule and its price: `kCausalPromptLaunchPercent`, `kCausalPromptParallelPercent` (`src/ops/softmax_attention/dense/causal_cache/prompt/schedule.h`), `kAttentionPromptCost` (decision 146) | `data/prefill/prompt_attention.json`, `src/core/data/gpu_facts.json` |
| `prefill/fit_qwen4_prompt.py` | what a row of Qwen4's sparse attention costs a prompt over each KV format: `kQwen4PromptCost`, `kQwen4UnionKey` (decision 348) | `data/prefill/qwen4_prompt_attention.json`, `src/core/data/gpu_facts.json` |
| `kv_read/fit_kv_read.py` | how fast one token's attention reads each KV codec: `kKvReadFactor`, `kKvSmRate`'s Qwen3.5 rows (decision 140) | `data/kv_read/rows.json`, `src/core/data/gpu_facts.json` |
| `wide_tile/fit_plan.py` | the wide tile's law of a prefill call's plan (`wide_clocks_of`, `kWideCollectBytes`, `kWideSpillTenths`, `src/ops/generic/generic_wide_shape.h`) | `data/wide_tile/plans.csv` |
| `qwen4_hc/fit_cut.py` | `kDownStart`, `kSliceLoad`, `kUpStart`, `kRead`, `kReadAgain`, `kLateStart`, how a call of Qwen4's int8 mix is cut into CTAs (`src/ops/qwen4_hc/int8_cut.h`, decision 207) | `data/qwen4_hc/cuts.csv`, `src/core/data/gpu_facts.json` |
| `volta_hmma/fit_form.py` | `kVoltaAloneSteps`, `kVoltaAroundSteps`, `kVoltaConvertSteps`, the form in which Volta's tile runs a call of up to eight columns (`src/ops/generic/volta_hmma_form.cpp`, decision 217); `data/volta_hmma/calls.csv` holds 132 later calls no constant was fitted to, the check of their price (decision 337) | `data/volta_hmma/forms.csv`, `src/ops/generic/data/kernel_facts/sm_70.txt` |

Run each from the repository root, for example `python tools/fits/speed_model/fit_decode.py`. A script whose constant has a **Checked** holdout record (`src/core/fitted_holdouts.h`) also takes `--holdout`: it then prints the held-out score on its last line as `holdout: <the record's error>`, rounded to the record's own digits (the test compares the text), on stdout, and `ninferno_fitted_holdouts_test` runs it with the Python CMake found and compares (#715). They need Python 3 and the repository, no GPU; `prefill/fit_prefill.py` also needs NumPy (`pip install numpy`).
