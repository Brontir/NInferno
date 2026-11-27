# NInferno against other engines

[All GPUs and models](../README.md) · strict comparisons on identical inputs, measured 2026-11-27.

- Every engine of a comparison runs the **same weights file** (repository, revision and sha256), the same **speculation method and depth** (MTP ×3 against MTP ×3, none against none), the same **KV-cache width** (16 bits: F16 or BF16 by the engine; 8 against 8, 4 against 4), the same **prefill batch** (2048 tokens: llama.cpp `-b/-ub`, NInferno `--prefill-chunk`, vLLM `--max-num-batched-tokens`, SGLang `--chunked-prefill-size`, Ollama `num_batch`), one server slot per stream, the same context (32768 for one stream, 8192 per slot for C=4 and C=8) and the same prompts.
- Greedy decoding, thinking off (`enable_thinking: false`), one untimed warm-up, every answer exactly 512 tokens (`ignore_eos`). Ollama cannot ignore its stop tokens, so it is compared on the long-answer chat prompts (each asks for at least 1500 words), which NInferno and llama.cpp also run (*long answers*).
- An engine enters a comparison only when its prompt token counts are NInferno's and every answer it wrote is 512 tokens long; the engines left out are listed under *Not comparable*, with the reason. What an engine does inside (kernels, activation precision, CUDA graphs, prefix caching, memory fractions) is its own.
- Ratio = NInferno's tokens per second over the other engine's: above 1 NInferno is faster; **bold**, slower. A combination that does not fit an engine on a GPU (out of memory, unsupported format) has no row.
- Protocol and measurements: [methodology](../methodology.md).

465 comparisons (one engine against NInferno in one measurement).

## Summary

Each cell: the median ratio over all comparisons of that measurement, the lowest and highest, and how many NInferno wins of all.

| Against | Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---:|---:|---:|---:|---:|
| [llama.cpp](engines/llama.cpp.md) | off | ×1.11 (0.36–1.41) · 28/31 | ×1.21 (1.03–1.69) · 31/31 | ×1.15 (1.04–1.86) · 31/31 | ×1.44 (1.14–1.97) · 29/29 | ×1.62 (1.14–2.58) · 22/22 |
| [llama.cpp](engines/llama.cpp.md) | mtp ×3 | ×1.20 (0.38–1.51) · 20/22 | ×1.48 (0.77–1.78) · 20/22 | ×1.46 (1.16–1.80) · 22/22 | ×1.56 (1.09–2.43) · 22/22 | ×2.00 (0.54–3.08) · 18/20 |
| [ik_llama.cpp](engines/ik_llama.cpp.md) | off | ×1.35 (1.08–2.41) · 23/23 | ×1.22 (1.05–1.74) · 23/23 | ×1.19 (1.06–1.46) · 20/20 | ×2.51 (1.69–3.71) · 20/20 | ×3.76 (2.28–5.20) · 17/17 |
| [ik_llama.cpp](engines/ik_llama.cpp.md) | mtp ×3 | ×2.09 (1.43–3.64) · 16/16 | ×1.74 (1.38–2.26) · 16/16 | ×1.91 (1.42–2.40) · 16/16 | – | – |
| [Ollama](engines/ollama.md) | off | ×1.13 (0.38–1.41) · 28/31 | ×1.12 (1.03–1.66) · 31/31 | – | – | – |

## By GPU

Median ratio over every comparison on the GPU, all measurements (number of comparisons).

| GPU | [llama.cpp](engines/llama.cpp.md) | [ik_llama.cpp](engines/ik_llama.cpp.md) | [Ollama](engines/ollama.md) |
|---|---:|---:|---:|
| [RTX 5090](gpus/rtx5090.md) | ×1.39 (35) | ×1.86 (26) | ×1.20 (8) |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | ×1.37 (31) | ×1.67 (22) | ×1.15 (8) |
| [RTX 4090](gpus/rtx4090.md) | ×1.38 (34) | ×1.79 (26) | ×1.21 (8) |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | ×1.31 (28) | ×1.53 (20) | ×1.13 (8) |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | ×1.22 (24) |  | ×1.09 (6) |
| [RTX 3090](gpus/rtx3090.md) | ×1.27 (29) | ×1.83 (21) | ×1.07 (6) |
| [RTX 3060](gpus/rtx3060.md) | ×1.22 (24) | ×1.50 (20) | ×1.07 (6) |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | ×1.61 (24) | ×1.81 (16) | ×1.08 (6) |
| [Quadro GV100](gpus/quadro-gv100.md) | ×1.15 (23) |  | **×0.78** (6) |

## Where NInferno is slower

| Ratio | Against | GPU | Model | Weights | Speculation | Measurement | NInferno | Other |
|---:|---|---|---|---|---|---|---:|---:|
| **×0.36** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | Prefill 24K | 1,546 | 4,350 |
| **×0.38** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | Prefill 24K | 1,499 | 3,964 |
| **×0.38** | [Ollama](engines/ollama.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | Prefill 24K | 1,546 | 4,077 |
| **×0.44** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | Prefill 24K | 1,284 | 2,939 |
| **×0.46** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | Prefill 24K | 410 | 895 |
| **×0.46** | [Ollama](engines/ollama.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | Prefill 24K | 1,284 | 2,782 |
| **×0.47** | [Ollama](engines/ollama.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | Prefill 24K | 410 | 881 |
| **×0.49** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | Prefill 24K | 1,235 | 2,530 |
| **×0.54** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | C=8 | 168 | 310 |
| **×0.59** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | C=8 | 246 | 415 |
| **×0.77** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | Decode @24K | 111 | 144 |
| **×0.91** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | Decode @24K | 97.5 | 107 |

## Engines

| Engine | Version |
|---|---|
| [NInferno](https://github.com/Brontir/NInferno) | `f48e9962` |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | `v1.1.0` |
| [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) | `b945c312` |
| [Ollama](https://github.com/ollama/ollama) | `0.40.18` |
