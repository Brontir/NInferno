# NInferno against other engines

[All GPUs and models](../README.md) · strict comparisons on identical inputs, measured 2026-11-27 – 2026-11-30.

- Every engine of a comparison runs the **same weights file** (repository, revision and sha256), the same **speculation method and depth** (MTP ×3 against MTP ×3, none against none), the same **KV-cache width** (16 bits: F16 or BF16 by the engine; 8 against 8, 4 against 4), the same **prefill batch** (2048 tokens: llama.cpp `-b/-ub`, NInferno `--prefill-chunk`, vLLM `--max-num-batched-tokens`, SGLang `--chunked-prefill-size`, Ollama `num_batch`), one server slot per stream, the same context (32768 for one stream, 8192 per slot for C=4 and C=8) and the same prompts.
- Greedy decoding, thinking off (`enable_thinking: false`), one untimed warm-up, every answer exactly 512 tokens (`ignore_eos`). Ollama cannot ignore its stop tokens, so it is compared on the long-answer chat prompts (each asks for at least 1500 words), which NInferno and llama.cpp also run (*long answers*).
- An engine enters a comparison only when its prompt token counts are NInferno's and every answer it wrote is 512 tokens long; the engines left out are listed under *Not comparable*, with the reason. What an engine does inside (kernels, activation precision, CUDA graphs, prefix caching, memory fractions) is its own.
- Ratio = NInferno's tokens per second over the other engine's: above 1 NInferno is faster; **bold**, slower. A combination that does not fit an engine on a GPU (out of memory, unsupported format) has no row.
- Protocol and measurements: [methodology](../methodology.md).

7021 comparisons (one engine against NInferno in one measurement).

Out of the box, NInferno drafting (its default) against engines without speculation (theirs): [every pair](out-of-the-box.md), the project README's first table.

## Summary

Each cell: the median ratio over all comparisons of that measurement, the lowest and highest, and how many NInferno wins of all.

| Against | Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---:|---:|---:|---:|---:|
| [NInferno exact](engines/ninferno-exact.md) | off | ×2.73 (0.40–12.56) · 134/135 | ×2.09 (1.03–15.66) · 135/135 | ×1.15 (1.01–6.68) · 135/135 | ×1.13 (1.01–4.48) · 114/114 | ×1.12 (1.00–3.44) · 111/111 |
| [NInferno exact](engines/ninferno-exact.md) | off, long answers | – | – | ×1.18 (1.03–5.04) · 61/61 | ×1.17 (1.02–4.54) · 59/59 | ×1.15 (1.03–3.52) · 56/56 |
| [NInferno exact](engines/ninferno-exact.md) | mtp ×3 | ×3.30 (1.72–5.77) · 45/45 | ×1.13 (1.02–3.19) · 45/45 | ×1.15 (1.01–4.63) · 45/45 | ×1.48 (0.90–4.32) · 35/39 | ×1.56 (0.72–2.20) · 32/39 |
| [NInferno int8](engines/ninferno-int8.md) | off | **×1.00** (0.57–2.31) · 40/115 | **×1.00** (0.99–1.08) · 34/115 | ×1.00 (0.99–1.10) · 37/115 | **×1.00** (0.98–1.06) · 29/100 | **×1.00** (0.98–1.05) · 46/100 |
| [NInferno int8](engines/ninferno-int8.md) | off, long answers | – | – | ×1.00 (0.99–1.02) · 28/75 | **×1.00** (1.00–1.00) · 15/71 | **×1.00** (0.99–1.01) · 27/71 |
| [NInferno int8](engines/ninferno-int8.md) | mtp ×3 | **×1.00** (0.99–2.29) · 32/89 | **×1.00** (0.95–1.06) · 24/89 | **×1.00** (0.98–1.06) · 30/89 | ×1.00 (0.95–1.18) · 41/78 | ×1.00 (0.96–1.60) · 47/78 |
| [llama.cpp](engines/llama.cpp.md) | off | ×1.09 (0.36–1.41) · 126/149 | ×1.12 (0.86–1.69) · 144/149 | ×1.13 (1.01–1.86) · 149/149 | ×1.32 (0.93–1.97) · 143/146 | ×1.51 (0.93–2.58) · 128/130 |
| [llama.cpp](engines/llama.cpp.md) | off, KV 4 bits | **×0.95** (0.38–1.15) · 7/20 | ×1.24 (0.94–1.82) · 19/20 | ×1.18 (1.07–1.84) · 20/20 | ×1.47 (1.19–1.92) · 20/20 | ×1.68 (1.32–2.47) · 20/20 |
| [llama.cpp](engines/llama.cpp.md) | off, KV 8 bits | ×1.13 (0.89–1.34) · 25/27 | ×1.22 (1.01–1.91) · 27/27 | ×1.16 (1.05–1.85) · 27/27 | ×1.42 (1.10–1.93) · 27/27 | ×1.64 (1.09–2.52) · 25/25 |
| [llama.cpp](engines/llama.cpp.md) | off, batch 512 | – | – | – | – | ×1.25 (1.01–1.45) · 4/4 |
| [llama.cpp](engines/llama.cpp.md) | off, context 2048 | – | – | – | – | ×1.61 (1.32–2.27) · 10/10 |
| [llama.cpp](engines/llama.cpp.md) | off, context 8192 | – | – | ×1.18 (1.01–1.80) · 16/16 | – | – |
| [llama.cpp](engines/llama.cpp.md) | off, long answers | – | – | ×1.12 (1.01–1.82) · 149/149 | ×1.32 (0.93–1.93) · 144/146 | ×1.55 (0.99–2.52) · 129/130 |
| [llama.cpp](engines/llama.cpp.md) | off, long answers, KV 4 bits | – | – | ×1.18 (1.07–1.83) · 20/20 | ×1.46 (1.19–1.91) · 20/20 | ×1.60 (1.21–2.49) · 20/20 |
| [llama.cpp](engines/llama.cpp.md) | off, long answers, KV 8 bits | – | – | ×1.16 (1.06–1.84) · 27/27 | ×1.42 (1.09–1.92) · 27/27 | ×1.57 (1.27–2.75) · 25/25 |
| [llama.cpp](engines/llama.cpp.md) | off, long answers, batch 512 | – | – | – | – | ×1.17 (1.02–1.72) · 4/4 |
| [llama.cpp](engines/llama.cpp.md) | off, long answers, context 2048 | – | – | – | – | ×1.48 (1.04–2.16) · 10/10 |
| [llama.cpp](engines/llama.cpp.md) | off, long answers, context 8192 | – | – | ×1.17 (1.01–1.80) · 16/16 | – | – |
| [llama.cpp](engines/llama.cpp.md) | mtp ×3 | ×1.18 (0.38–1.61) · 75/86 | ×1.34 (0.73–1.78) · 76/86 | ×1.42 (1.11–1.87) · 86/86 | ×1.45 (0.74–2.43) · 85/87 | ×1.79 (0.39–3.08) · 66/76 |
| [llama.cpp](engines/llama.cpp.md) | mtp ×3, batch 512 | – | – | – | – | ×1.80 (1.59–2.18) · 5/5 |
| [llama.cpp](engines/llama.cpp.md) | mtp ×3, context 2048 | – | – | ×1.31 · 1/1 | – | ×1.49 (1.20–1.91) · 9/9 |
| [llama.cpp](engines/llama.cpp.md) | mtp ×3, context 8192 | – | – | ×1.40 (1.19–1.65) · 8/8 | – | – |
| [ik_llama.cpp](engines/ik_llama.cpp.md) | off | ×1.28 (0.97–11.09) · 128/131 | ×1.18 (0.96–6.69) · 130/131 | ×1.15 (1.02–1.76) · 106/106 | ×2.20 (1.17–4.03) · 104/104 | ×3.03 (1.21–5.20) · 91/91 |
| [ik_llama.cpp](engines/ik_llama.cpp.md) | off, KV 4 bits | ×1.08 (0.91–1.47) · 12/18 | ×1.28 (1.13–1.87) · 18/18 | ×1.19 (1.08–1.83) · 17/17 | ×2.50 (1.80–3.09) · 17/17 | ×3.23 (2.41–4.52) · 16/16 |
| [ik_llama.cpp](engines/ik_llama.cpp.md) | off, KV 8 bits | ×1.24 (0.84–2.78) · 22/24 | ×1.26 (1.07–1.98) · 24/24 | ×1.19 (1.07–1.83) · 22/22 | ×2.41 (1.31–3.10) · 20/20 | ×3.16 (1.56–4.59) · 19/19 |
| [ik_llama.cpp](engines/ik_llama.cpp.md) | off, context 2048 | – | – | – | – | ×2.40 (1.48–2.89) · 6/6 |
| [ik_llama.cpp](engines/ik_llama.cpp.md) | off, context 8192 | – | – | ×1.37 (1.13–1.80) · 4/4 | – | – |
| [ik_llama.cpp](engines/ik_llama.cpp.md) | mtp ×3 | ×1.77 (1.19–3.64) · 77/77 | ×1.65 (0.92–2.51) · 75/77 | ×1.74 (1.24–3.20) · 72/72 | – | – |
| [ik_llama.cpp](engines/ik_llama.cpp.md) | mtp ×3, context 8192 | – | – | ×1.28 (1.26–1.65) · 3/3 | – | – |
| [Ollama](engines/ollama.md) | off | ×1.09 (0.38–1.72) · 128/148 | ×1.12 (0.86–2.13) · 143/148 | – | – | – |
| [Ollama](engines/ollama.md) | off, KV 4 bits | **×0.96** (0.40–1.17) · 8/20 | ×1.25 (0.95–1.84) · 19/20 | – | – | – |
| [Ollama](engines/ollama.md) | off, KV 8 bits | ×1.13 (0.89–1.39) · 25/27 | ×1.23 (1.00–1.93) · 26/27 | – | – | – |
| [Ollama](engines/ollama.md) | off, long answers | – | – | ×1.13 (1.01–2.21) · 141/141 | ×1.96 (0.93–7.15) · 135/137 | ×2.45 (1.05–10.62) · 123/123 |
| [Ollama](engines/ollama.md) | off, long answers, KV 4 bits | – | – | ×1.19 (1.08–1.84) · 17/17 | ×2.17 (1.36–5.20) · 18/18 | ×2.86 (1.64–7.66) · 15/15 |
| [Ollama](engines/ollama.md) | off, long answers, KV 8 bits | – | – | ×1.18 (1.06–1.84) · 27/27 | ×1.96 (1.22–5.22) · 22/22 | ×2.62 (1.37–7.61) · 19/19 |
| [Ollama](engines/ollama.md) | off, long answers, context 8192 | – | – | ×1.25 (1.02–1.80) · 13/13 | – | – |
| [vLLM](engines/vllm.md) | off | ×1.10 (0.50–3.77) · 26/40 | ×1.10 (0.99–1.75) · 39/40 | ×1.10 (0.98–1.57) · 39/40 | ×1.00 (0.91–1.29) · 23/44 | **×0.98** (0.58–1.18) · 16/44 |
| [vLLM](engines/vllm.md) | off, KV 8 bits | ×1.23 (0.49–1.35) · 8/10 | ×1.04 (0.99–1.10) · 9/10 | ×1.06 (0.99–1.13) · 9/10 | ×1.01 (1.00–1.07) · 7/10 | **×0.99** (0.96–1.06) · 3/10 |
| [vLLM](engines/vllm.md) | off, context 2048 | – | – | ×1.06 (1.00–1.10) · 5/6 | **×0.73** · 0/1 | – |
| [vLLM](engines/vllm.md) | off, context 8192 | – | – | ×1.08 (1.00–1.53) · 16/16 | – | – |
| [vLLM](engines/vllm.md) | dflash ×7 | ×1.13 (0.67–1.29) · 15/18 | ×2.44 (1.67–3.59) · 18/18 | ×1.21 (0.97–1.36) · 17/18 | **×0.95** (0.54–2.12) · 5/20 | **×0.94** (0.65–3.16) · 7/19 |
| [vLLM](engines/vllm.md) | mtp ×3 | **×0.97** (0.61–1.53) · 5/11 | ×2.10 (1.13–3.93) · 11/11 | ×1.37 (1.15–1.53) · 11/11 | ×1.07 (0.92–1.48) · 10/11 | **×0.96** (0.74–2.14) · 4/11 |
| [vLLM](engines/vllm.md) | mtp ×3, context 8192 | – | – | ×1.38 (1.15–1.53) · 6/6 | – | – |
| [SGLang](engines/sglang.md) | off | ×1.07 (0.44–11.41) · 22/35 | ×1.05 (0.98–1.78) · 31/35 | ×1.06 (0.98–1.85) · 30/35 | ×1.00 (0.91–3.44) · 20/40 | ×1.00 (0.90–5.43) · 20/40 |
| [SGLang](engines/sglang.md) | off, KV 8 bits | ×1.23 (0.58–1.36) · 9/11 | ×1.03 (0.99–1.10) · 8/11 | ×1.03 (0.99–1.10) · 8/11 | ×1.02 (0.96–1.84) · 9/12 | ×1.01 (0.95–2.94) · 7/12 |
| [SGLang](engines/sglang.md) | off, context 2048 | – | – | ×1.01 (0.98–1.10) · 6/9 | ×1.14 (0.96–1.79) · 3/5 | ×1.53 (0.95–2.81) · 3/5 |
| [SGLang](engines/sglang.md) | off, context 8192 | – | – | ×1.01 (0.98–1.10) · 6/9 | – | – |
| [SGLang](engines/sglang.md) | dflash ×7 | ×1.10 (0.67–11.15) · 11/13 | ×1.30 (1.12–3.98) · 13/13 | ×1.32 (1.19–1.54) · 13/13 | ×1.16 (0.87–1.98) · 11/14 | ×1.36 (0.90–2.60) · 13/14 |
| [SGLang](engines/sglang.md) | mtp ×3 | **×0.71** (0.67–0.75) · 0/2 | ×1.42 (1.41–1.42) · 2/2 | ×1.54 (1.51–1.56) · 2/2 | ×3.17 (1.39–4.96) · 2/2 | ×4.02 (1.22–6.82) · 2/2 |
| [ninfer-all](engines/ninfer-all.md) | off | **×0.96** (0.53–1.16) · 5/16 | ×1.03 (0.91–1.22) · 12/16 | ×1.02 (0.94–1.23) · 12/16 | ×1.01 (0.93–1.22) · 8/12 | ×1.09 (0.85–1.41) · 8/10 |
| [ninfer-all](engines/ninfer-all.md) | mtp ×3 | **×0.95** (0.52–0.96) · 0/4 | ×1.04 (0.81–1.08) · 3/4 | ×1.03 (1.03–1.07) · 4/4 | ×1.01 (0.61–1.03) · 3/6 | **×0.93** (0.30–0.99) · 0/4 |

## By GPU

Median ratio over every comparison on the GPU at the protocol's KV, batch and context, all measurements (number of comparisons).

| GPU | [NInferno exact](engines/ninferno-exact.md) | [NInferno int8](engines/ninferno-int8.md) | [llama.cpp](engines/llama.cpp.md) | [ik_llama.cpp](engines/ik_llama.cpp.md) | [Ollama](engines/ollama.md) | [vLLM](engines/vllm.md) | [SGLang](engines/sglang.md) | [ninfer-all](engines/ninfer-all.md) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [RTX 5090](gpus/rtx5090.md) | ×1.23 (171) | **×1.00** (162) | ×1.42 (250) | ×1.80 (120) | ×1.38 (115) | ×1.15 (118) | ×1.14 (75) | ×1.04 (19) |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | ×1.23 (117) | **×1.00** (137) | ×1.30 (169) | ×1.50 (86) | ×1.23 (79) | ×1.04 (32) | ×1.05 (35) | ×1.04 (9) |
| [RTX 4090](gpus/rtx4090.md) | ×1.16 (151) | **×1.00** (147) | ×1.36 (239) | ×1.63 (114) | ×1.31 (112) | ×1.08 (70) | ×1.23 (45) | ×1.01 (18) |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | ×1.13 (77) | ×1.00 (127) | ×1.23 (108) | ×1.36 (60) | ×1.12 (41) | ×1.08 (12) | ×1.01 (16) |  |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | ×1.11 (117) | ×1.00 (137) | ×1.16 (175) | ×1.26 (91) | ×1.14 (77) | ×1.02 (35) | ×1.00 (27) | ×1.02 (9) |
| [RTX 3090](gpus/rtx3090.md) | ×1.20 (151) | **×1.00** (147) | ×1.31 (239) | ×1.55 (114) | ×1.28 (109) | ×1.03 (70) | ×1.07 (45) | ×1.04 (18) |
| [RTX 3060](gpus/rtx3060.md) | ×1.14 (77) | **×1.00** (127) | ×1.18 (108) | ×1.42 (60) | ×1.09 (42) | ×1.06 (12) | ×1.02 (19) |  |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | ×1.78 (64) | **×1.00** (116) | ×1.44 (97) | ×1.67 (51) | ×1.23 (41) | **×0.96** (7) |  |  |
| [Quadro GV100](gpus/quadro-gv100.md) | ×4.56 (94) | **×1.00** (85) | ×1.11 (184) | ×1.27 (93) | ×1.12 (81) |  |  | **×0.93** (19) |

## NInferno's exact preset

`--activations exact` with a BF16 KV cache (the UI's *exact* precision): every quantized linear keeps 16-bit activations, so an answer does not depend on the load. These rows are of builds that kept them in BF16 everywhere, before [the ring kernel](../../cli.md#activation-precision). Its tokens per second over each other engine's; the *NInferno exact* rows of the summary above give the default's speed over it.

| Against | Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---:|---:|---:|---:|---:|
| [llama.cpp](engines/llama.cpp.md) | off | **×0.36** (0.08–0.68) · 0/70 | **×0.57** (0.06–1.27) · 17/70 | **×0.96** (0.16–1.26) · 28/70 | ×1.10 (0.37–1.56) · 41/59 | ×1.35 (0.50–2.13) · 39/47 |
| [llama.cpp](engines/llama.cpp.md) | off, long answers | – | – | **×0.97** (0.22–1.25) · 27/61 | ×1.09 (0.36–1.49) · 38/59 | ×1.34 (0.48–2.07) · 37/47 |
| [llama.cpp](engines/llama.cpp.md) | mtp ×3 | **×0.35** (0.08–0.64) · 0/30 | ×1.26 (0.28–1.63) · 25/30 | ×1.32 (0.30–1.52) · 26/30 | **×0.92** (0.29–1.54) · 11/27 | ×1.22 (0.37–1.94) · 17/21 |
| [ik_llama.cpp](engines/ik_llama.cpp.md) | off | **×0.40** (0.20–2.42) · 2/55 | **×0.80** (0.07–1.38) · 16/55 | **×0.97** (0.18–1.33) · 18/43 | ×1.67 (0.66–3.00) · 37/38 | ×2.56 (1.00–4.39) · 28/29 |
| [ik_llama.cpp](engines/ik_llama.cpp.md) | mtp ×3 | **×0.51** (0.22–1.40) · 2/25 | ×1.43 (0.34–2.05) · 21/25 | ×1.59 (0.35–2.08) · 20/23 | – | – |
| [Ollama](engines/ollama.md) | off | **×0.35** (0.08–0.69) · 0/68 | **×0.57** (0.06–1.30) · 13/68 | – | – | – |
| [Ollama](engines/ollama.md) | off, long answers | – | – | **×0.98** (0.22–1.29) · 26/57 | ×1.64 (0.36–5.74) · 52/57 | ×2.40 (0.49–8.87) · 39/43 |
| [vLLM](engines/vllm.md) | off | **×0.45** (0.19–0.88) · 0/39 | **×0.86** (0.18–1.08) · 5/39 | **×0.98** (0.44–1.27) · 15/39 | **×0.92** (0.38–1.14) · 8/43 | **×0.91** (0.36–1.08) · 6/43 |
| [vLLM](engines/vllm.md) | mtp ×3 | **×0.43** (0.20–0.49) · 0/7 | ×2.04 (1.61–3.42) · 7/7 | ×1.36 (1.07–1.51) · 7/7 | ×1.11 (0.80–1.34) · 4/7 | ×1.03 (0.69–1.28) · 4/7 |
| [SGLang](engines/sglang.md) | off | **×0.42** (0.19–5.62) · 2/34 | **×0.65** (0.17–1.06) · 2/34 | **×0.98** (0.88–1.51) · 13/34 | **×0.95** (0.73–1.74) · 12/39 | **×0.92** (0.61–2.70) · 11/39 |
| [SGLang](engines/sglang.md) | mtp ×3 | **×0.22** (0.22–0.23) · 0/2 | ×1.34 (1.33–1.35) · 2/2 | ×1.44 (1.44–1.45) · 2/2 | ×2.83 (1.31–4.35) · 2/2 | ×3.73 (1.21–6.25) · 2/2 |
| [ninfer-all](engines/ninfer-all.md) | off | **×0.36** (0.11–0.38) · 0/4 | **×0.44** (0.12–0.49) · 0/4 | **×0.91** (0.16–0.94) · 0/4 | **×0.80** · 0/1 | – |

## NInferno's int8 activations

`--activations int8` (Qwen families): int8 activations also on the sites the artifact kept BF16. On GGUF K-quants the default (`fast`) already takes int8 activations on its wide calls, so the two mostly run at one speed there (the ×1.00 of the summary); they part on checkpoints whose artifact kept BF16 or 4-bit activations (AWQ, NVFP4). Its tokens per second over each other engine's; the *NInferno int8* rows of the summary above give the default's speed over it.

| Against | Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---:|---:|---:|---:|---:|
| [llama.cpp](engines/llama.cpp.md) | off | ×1.08 (0.36–1.41) · 68/80 | ×1.11 (1.02–1.71) · 80/80 | ×1.12 (1.03–1.86) · 80/80 | ×1.37 (1.07–1.98) · 71/71 | ×1.60 (1.14–2.61) · 64/64 |
| [llama.cpp](engines/llama.cpp.md) | off, long answers | – | – | ×1.11 (1.00–1.83) · 75/75 | ×1.36 (1.07–1.93) · 71/71 | ×1.62 (1.15–2.56) · 64/64 |
| [llama.cpp](engines/llama.cpp.md) | mtp ×3 | ×1.18 (0.38–1.61) · 64/74 | ×1.33 (0.73–1.78) · 65/74 | ×1.43 (1.11–1.86) · 74/74 | ×1.49 (1.08–2.44) · 66/66 | ×1.89 (1.28–3.04) · 57/57 |
| [ik_llama.cpp](engines/ik_llama.cpp.md) | off | ×1.26 (0.98–2.41) · 74/76 | ×1.16 (1.04–1.74) · 76/76 | ×1.15 (1.03–1.57) · 70/70 | ×2.24 (1.60–3.71) · 62/62 | ×3.12 (2.07–5.18) · 55/55 |
| [ik_llama.cpp](engines/ik_llama.cpp.md) | mtp ×3 | ×1.77 (1.20–3.64) · 67/67 | ×1.61 (0.92–2.43) · 65/67 | ×1.71 (1.24–2.40) · 65/65 | – | – |
| [Ollama](engines/ollama.md) | off | ×1.08 (0.38–1.39) · 66/78 | ×1.11 (1.03–1.67) · 78/78 | – | – | – |
| [Ollama](engines/ollama.md) | off, long answers | – | – | ×1.12 (1.02–1.59) · 68/68 | ×2.18 (1.35–7.15) · 65/65 | ×2.92 (1.57–10.63) · 57/57 |
| [vLLM](engines/vllm.md) | off | ×1.12 (0.27–3.78) · 14/21 | ×1.08 (0.99–1.75) · 19/21 | ×1.09 (0.98–1.40) · 19/21 | **×0.99** (0.93–1.23) · 9/21 | **×0.97** (0.62–1.18) · 5/21 |
| [vLLM](engines/vllm.md) | mtp ×3 | **×0.81** (0.29–0.97) · 0/7 | ×2.32 (1.72–3.94) · 7/7 | ×1.39 (1.14–1.53) · 7/7 | ×1.15 (0.85–1.30) · 6/7 | **×0.87** (0.62–1.22) · 1/7 |
| [SGLang](engines/sglang.md) | off | ×1.11 (0.27–1.24) · 12/16 | ×1.04 (0.97–1.20) · 13/16 | ×1.03 (0.95–1.21) · 12/16 | **×0.99** (0.93–1.79) · 7/18 | **×0.99** (0.92–2.81) · 8/18 |
| [SGLang](engines/sglang.md) | mtp ×3 | **×0.32** (0.32–0.33) · 0/2 | ×1.47 (1.44–1.50) · 2/2 | ×1.51 (1.48–1.54) · 2/2 | ×3.11 (1.29–4.93) · 2/2 | ×2.93 (0.77–5.10) · 1/2 |

## Where NInferno is slower

| Ratio | Against | GPU | Model | Weights | Speculation | Measurement | NInferno | Other |
|---:|---|---|---|---|---|---|---:|---:|
| **×0.30** | [ninfer-all](engines/ninfer-all.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | mtp ×3 | C=8 | 50.9 | 168 |
| **×0.36** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | Prefill 24K | 1,546 | 4,350 |
| **×0.38** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | Prefill 24K | 1,499 | 3,964 |
| **×0.38** | [Ollama](engines/ollama.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | Prefill 24K | 1,546 | 4,077 |
| **×0.38** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, KV 4 bits | Prefill 24K | 1,131 | 2,970 |
| **×0.39** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | C=8 | 50.5 | 130 |
| **×0.40** | [NInferno exact](engines/ninferno-exact.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Nemotron 3.5 Lightning 30B-A3B](models/nemotron-3.5-lightning-30b-a3b.md) | NVFP4 | off | Prefill 24K | 234 | 592 |
| **×0.40** | [Ollama](engines/ollama.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, KV 4 bits | Prefill 24K | 1,131 | 2,814 |
| **×0.42** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | mtp ×3 | C=8 | 50.9 | 120 |
| **×0.43** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | Prefill 24K | 1,300 | 3,015 |
| **×0.43** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | Prefill 24K | 1,290 | 2,988 |
| **×0.43** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | Prefill 24K | 1,196 | 2,757 |
| **×0.44** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | Prefill 24K | 1,284 | 2,939 |
| **×0.44** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | Prefill 24K | 1,290 | 2,937 |
| **×0.44** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | Prefill 24K | 1,297 | 2,948 |
| **×0.44** | [SGLang](engines/sglang.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off | Prefill 24K | 4,240 | 9,609 |
| **×0.45** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | Prefill 24K | 1,363 | 3,029 |
| **×0.45** | [Ollama](engines/ollama.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | Prefill 24K | 1,300 | 2,859 |
| **×0.45** | [Ollama](engines/ollama.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | Prefill 24K | 1,290 | 2,835 |
| **×0.46** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | Prefill 24K | 1,289 | 2,829 |
| **×0.46** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | Prefill 24K | 410 | 895 |
| **×0.46** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | Prefill 24K | 1,198 | 2,613 |
| **×0.46** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | Prefill 24K | 1,243 | 2,702 |
| **×0.46** | [Ollama](engines/ollama.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | Prefill 24K | 1,284 | 2,782 |
| **×0.46** | [Ollama](engines/ollama.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | Prefill 24K | 1,290 | 2,789 |
| **×0.46** | [Ollama](engines/ollama.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | Prefill 24K | 1,297 | 2,803 |
| **×0.46** | [Ollama](engines/ollama.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | Prefill 24K | 1,363 | 2,931 |
| **×0.47** | [Ollama](engines/ollama.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | Prefill 24K | 410 | 881 |
| **×0.47** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | Prefill 24K | 410 | 877 |
| **×0.47** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | mtp ×3 | Prefill 24K | 398 | 848 |
| **×0.47** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | Prefill 24K | 1,301 | 2,768 |
| **×0.47** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | Prefill 24K | 412 | 869 |
| **×0.48** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | Prefill 24K | 1,287 | 2,694 |
| **×0.48** | [Ollama](engines/ollama.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | Prefill 24K | 1,289 | 2,696 |
| **×0.48** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | mtp ×3 | Prefill 24K | 1,361 | 2,819 |
| **×0.49** | [Ollama](engines/ollama.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | Prefill 24K | 410 | 844 |
| **×0.49** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | Prefill 24K | 1,235 | 2,530 |
| **×0.49** | [vLLM](engines/vllm.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off, KV 8 bits | Prefill 24K | 3,448 | 7,007 |
| **×0.50** | [vLLM](engines/vllm.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off | Prefill 24K | 7,255 | 14,494 |
| **×0.52** | [ninfer-all](engines/ninfer-all.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | mtp ×3 | Prefill 24K | 398 | 770 |
| **×0.53** | [ninfer-all](engines/ninfer-all.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | Prefill 24K | 410 | 780 |
| **×0.53** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | C=8 | 175 | 327 |
| **×0.54** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | C=8 | 168 | 310 |
| **×0.54** | [vLLM](engines/vllm.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | dflash ×7 | C=4 | 344 | 632 |
| **×0.56** | [SGLang](engines/sglang.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off | Prefill 24K | 3,337 | 5,978 |
| **×0.57** | [SGLang](engines/sglang.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off | Prefill 24K | 1,506 | 2,652 |
| **×0.57** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | AWQ | off | Prefill 24K | 656 | 1,154 |
| **×0.58** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | C=8 | 142 | 247 |
| **×0.58** | [vLLM](engines/vllm.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | off | Prefill 24K | 6,102 | 10,602 |
| **×0.58** | [SGLang](engines/sglang.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off | Prefill 24K | 7,255 | 12,595 |
| **×0.58** | [vLLM](engines/vllm.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | Prefill 24K | 10,467 | 17,998 |
| **×0.58** | [vLLM](engines/vllm.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3-8B](models/qwen3-8b.md) | AWQ | off | C=8 | 271 | 465 |
| **×0.58** | [SGLang](engines/sglang.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | Prefill 24K | 10,467 | 17,971 |
| **×0.58** | [SGLang](engines/sglang.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off, KV 8 bits | Prefill 24K | 3,448 | 5,905 |
| **×0.59** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | C=8 | 163 | 276 |
| **×0.59** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | C=8 | 246 | 415 |
| **×0.59** | [ninfer-all](engines/ninfer-all.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Gemma 4 26B-A4B](models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off | Prefill 24K | 1,718 | 2,892 |
| **×0.59** | [SGLang](engines/sglang.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | off | Prefill 24K | 6,102 | 10,263 |
| **×0.61** | [ninfer-all](engines/ninfer-all.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | mtp ×3 | C=4 | 78.3 | 128 |
| **×0.61** | [vLLM](engines/vllm.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | mtp ×3 | Prefill 24K | 6,062 | 9,886 |
| **×0.62** | [vLLM](engines/vllm.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off | Prefill 24K | 4,240 | 6,891 |
| **×0.62** | [vLLM](engines/vllm.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | C=8 | 402 | 653 |
| **×0.64** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | C=8 | 174 | 274 |
| **×0.64** | [vLLM](engines/vllm.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | Prefill 24K | 23,028 | 36,105 |
| **×0.65** | [vLLM](engines/vllm.md) | [RTX 3090](gpus/rtx3090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | dflash ×7 | C=8 | 543 | 831 |
| **×0.66** | [vLLM](engines/vllm.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | dflash ×7 | C=4 | 529 | 806 |
| **×0.66** | [vLLM](engines/vllm.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | Prefill 24K | 10,315 | 15,665 |
| **×0.67** | [vLLM](engines/vllm.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | dflash ×7 | C=8 | 518 | 778 |
| **×0.67** | [SGLang](engines/sglang.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | Prefill 24K | 23,028 | 34,587 |
| **×0.67** | [vLLM](engines/vllm.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | dflash ×7 | Prefill 24K | 21,869 | 32,797 |
| **×0.67** | [SGLang](engines/sglang.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | Prefill 24K | 10,315 | 15,365 |
| **×0.67** | [SGLang](engines/sglang.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | dflash ×7 | Prefill 24K | 21,869 | 32,489 |
| **×0.67** | [SGLang](engines/sglang.md) | [RTX 4090](gpus/rtx4090.md) | [Nemotron 3.5 Lightning 30B-A3B](models/nemotron-3.5-lightning-30b-a3b.md) | NVFP4 | off | Prefill 24K | 11,463 | 17,007 |
| **×0.69** | [vLLM](engines/vllm.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | dflash ×7 | C=8 | 1,465 | 2,122 |
| **×0.69** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Gemma 4 26B-A4B](models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off | Prefill 24K | 1,718 | 2,479 |
| **×0.70** | [vLLM](engines/vllm.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off, KV 8 bits | Prefill 24K | 11,369 | 16,209 |
| **×0.71** | [vLLM](engines/vllm.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | Prefill 24K | 22,640 | 32,066 |
| **×0.71** | [SGLang](engines/sglang.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off, KV 8 bits | Prefill 24K | 11,369 | 16,092 |
| **×0.72** | [NInferno exact](engines/ninferno-exact.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | C=8 | 833 | 1,159 |
| **×0.72** | [SGLang](engines/sglang.md) | [RTX 5090](gpus/rtx5090.md) | [Nemotron 3.5 Lightning 30B-A3B](models/nemotron-3.5-lightning-30b-a3b.md) | NVFP4 | off | Prefill 24K | 15,616 | 21,696 |
| **×0.73** | [vLLM](engines/vllm.md) | [RTX 5090](gpus/rtx5090.md) | [Gemma 4 31B](models/gemma-4-31b-it.md) | NVFP4 | off, context 2048 | C=4 (context 2048) | 192 | 263 |
| **×0.73** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | Decode @24K | 85.7 | 117 |
| **×0.73** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | C=8 | 192 | 261 |
| **×0.74** | [vLLM](engines/vllm.md) | [RTX 5090](gpus/rtx5090.md) | [Nemotron 3.5 Lightning 30B-A3B](models/nemotron-3.5-lightning-30b-a3b.md) | NVFP4 | off | Prefill 24K | 15,616 | 21,187 |
| **×0.74** | [vLLM](engines/vllm.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | C=8 | 570 | 771 |
| **×0.74** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | mtp ×3 | C=4 | 78.3 | 105 |
| **×0.75** | [SGLang](engines/sglang.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | Prefill 24K | 22,640 | 30,050 |
| **×0.76** | [vLLM](engines/vllm.md) | [RTX 3090](gpus/rtx3090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | dflash ×7 | C=4 | 434 | 571 |
| **×0.76** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | Decode @24K | 84.2 | 111 |
| **×0.76** | [vLLM](engines/vllm.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | dflash ×7 | C=8 | 851 | 1,118 |
| **×0.77** | [vLLM](engines/vllm.md) | [RTX 4090](gpus/rtx4090.md) | [Nemotron 3.5 Lightning 30B-A3B](models/nemotron-3.5-lightning-30b-a3b.md) | NVFP4 | off | Prefill 24K | 11,463 | 14,965 |
| **×0.77** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3-8B](models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | Prefill 24K | 1,738 | 2,259 |
| **×0.77** | [Ollama](engines/ollama.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Gemma 4 26B-A4B](models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off | Prefill 24K | 1,718 | 2,233 |
| **×0.77** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | Decode @24K | 111 | 144 |
| **×0.77** | [llama.cpp](engines/llama.cpp.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | Prefill 24K | 1,858 | 2,405 |
| **×0.77** | [NInferno exact](engines/ninferno-exact.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | C=8 | 570 | 736 |
| **×0.78** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | Decode @24K | 94.7 | 121 |
| **×0.78** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | mtp ×3 | C=8 | 219 | 280 |
| **×0.78** | [vLLM](engines/vllm.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | Prefill 24K | 3,393 | 4,325 |
| **×0.79** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | mtp ×3 | Decode @24K | 114 | 145 |
| **×0.79** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | Decode @24K | 93.1 | 118 |
| **×0.79** | [vLLM](engines/vllm.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | dflash ×7 | Prefill 24K | 3,333 | 4,228 |
| **×0.79** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | Decode @24K | 100 | 126 |
| **×0.79** | [vLLM](engines/vllm.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | dflash ×7 | C=4 | 1,062 | 1,337 |
| **×0.81** | [ninfer-all](engines/ninfer-all.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | mtp ×3 | Decode @24K | 45.6 | 56.5 |
| **×0.81** | [vLLM](engines/vllm.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off | Prefill 24K | 2,620 | 3,243 |
| **×0.81** | [vLLM](engines/vllm.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | dflash ×7 | C=4 | 537 | 665 |
| **×0.81** | [Ollama](engines/ollama.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3-8B](models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | Prefill 24K | 1,738 | 2,148 |
| **×0.81** | [vLLM](engines/vllm.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | dflash ×7 | C=4 | 1,119 | 1,377 |
| **×0.81** | [NInferno exact](engines/ninferno-exact.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | mtp ×3 | C=8 | 371 | 457 |
| **×0.81** | [vLLM](engines/vllm.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | dflash ×7 | C=8 | 1,518 | 1,863 |
| **×0.82** | [vLLM](engines/vllm.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | Prefill 24K | 3,382 | 4,136 |
| **×0.82** | [vLLM](engines/vllm.md) | [RTX 3090](gpus/rtx3090.md) | [Gemma 4 26B-A4B](models/gemma-4-26b-a4b-it.md) | NVFP4 | mtp ×3 | C=8 | 801 | 978 |
| **×0.82** | [vLLM](engines/vllm.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | NVFP4 | dflash ×7 | C=4 | 1,072 | 1,309 |
| **×0.82** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | Decode @24K | 41.9 | 51.0 |
| **×0.83** | [vLLM](engines/vllm.md) | [RTX 4090](gpus/rtx4090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | dflash ×7 | C=8 | 855 | 1,030 |
| **×0.84** | [SGLang](engines/sglang.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off | Prefill 24K | 2,620 | 3,120 |
| **×0.84** | [llama.cpp](engines/llama.cpp.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, KV 4 bits | Prefill 24K | 2,842 | 3,382 |
| **×0.84** | [Ollama](engines/ollama.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, KV 4 bits | Prefill 24K | 2,842 | 3,381 |
| **×0.84** | [ik_llama.cpp](engines/ik_llama.cpp.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3-8B](models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, KV 8 bits | Prefill 24K | 1,529 | 1,816 |
| **×0.84** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | mtp ×3 | Decode @24K | 45.6 | 54.2 |
| **×0.84** | [NInferno exact](engines/ninferno-exact.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | C=8 | 528 | 626 |
| **×0.85** | [llama.cpp](engines/llama.cpp.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, KV 4 bits | Prefill 24K | 2,487 | 2,940 |
| **×0.85** | [Ollama](engines/ollama.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, KV 4 bits | Prefill 24K | 2,487 | 2,932 |
| **×0.85** | [ninfer-all](engines/ninfer-all.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | C=8 | 100.0 | 117 |
| **×0.86** | [vLLM](engines/vllm.md) | [RTX 5090](gpus/rtx5090.md) | [Gemma 4 31B](models/gemma-4-31b-it.md) | NVFP4 | off | Prefill 24K | 5,073 | 5,919 |
| **×0.86** | [Ollama](engines/ollama.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3-8B](models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | Decode @24K | 51.8 | 60.3 |
| **×0.86** | [llama.cpp](engines/llama.cpp.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3-8B](models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | Decode @24K | 51.8 | 60.1 |
| **×0.86** | [SGLang](engines/sglang.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | AWQ | off | Prefill 24K | 19,289 | 22,311 |
| **×0.87** | [vLLM](engines/vllm.md) | [RTX 5090](gpus/rtx5090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | dflash ×7 | C=8 | 1,353 | 1,562 |
| **×0.87** | [SGLang](engines/sglang.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | dflash ×7 | C=4 | 537 | 619 |
| **×0.87** | [vLLM](engines/vllm.md) | [RTX 3090](gpus/rtx3090.md) | [Nemotron 3.5 Lightning 30B-A3B](models/nemotron-3.5-lightning-30b-a3b.md) | NVFP4 | off | C=8 | 598 | 687 |
| **×0.87** | [SGLang](engines/sglang.md) | [RTX 5090](gpus/rtx5090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | dflash ×7 | Prefill 24K | 23,889 | 27,384 |
| **×0.88** | [vLLM](engines/vllm.md) | [RTX 3090](gpus/rtx3090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | off | C=8 | 492 | 560 |
| **×0.88** | [SGLang](engines/sglang.md) | [RTX 5090](gpus/rtx5090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | off | Prefill 24K | 24,697 | 28,078 |
| **×0.88** | [vLLM](engines/vllm.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | C=8 | 833 | 944 |
| **×0.88** | [Ollama](engines/ollama.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | Prefill 24K | 1,858 | 2,103 |
| **×0.89** | [llama.cpp](engines/llama.cpp.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3-8B](models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, KV 8 bits | Prefill 24K | 1,529 | 1,727 |
| **×0.89** | [ninfer-all](engines/ninfer-all.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | mtp ×3 | C=4 | 231 | 260 |
| **×0.89** | [SGLang](engines/sglang.md) | [RTX 3090](gpus/rtx3090.md) | [Nemotron 3.5 Lightning 30B-A3B](models/nemotron-3.5-lightning-30b-a3b.md) | NVFP4 | off | Prefill 24K | 6,089 | 6,855 |
| **×0.89** | [vLLM](engines/vllm.md) | [RTX 3090](gpus/rtx3090.md) | [Gemma 4 26B-A4B](models/gemma-4-26b-a4b-it.md) | NVFP4 | off | C=8 | 560 | 628 |
| **×0.89** | [vLLM](engines/vllm.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | Prefill 24K | 8,369 | 9,376 |
| **×0.89** | [llama.cpp](engines/llama.cpp.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, KV 4 bits | Prefill 24K | 1,668 | 1,868 |
| **×0.89** | [Ollama](engines/ollama.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3-8B](models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, KV 8 bits | Prefill 24K | 1,529 | 1,712 |
| **×0.90** | [ninfer-all](engines/ninfer-all.md) | [RTX 3090](gpus/rtx3090.md) | [Gemma 4 31B](models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off | Prefill 24K | 1,162 | 1,298 |
| **×0.90** | [vLLM](engines/vllm.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | dflash ×7 | Prefill 24K | 8,150 | 9,104 |
| **×0.90** | [llama.cpp](engines/llama.cpp.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, KV 4 bits | Prefill 24K | 4,337 | 4,841 |
| **×0.90** | [vLLM](engines/vllm.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | C=8 | 589 | 657 |
| **×0.90** | [Ollama](engines/ollama.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, KV 4 bits | Prefill 24K | 1,668 | 1,859 |
| **×0.90** | [Ollama](engines/ollama.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, KV 4 bits | Prefill 24K | 2,016 | 2,243 |
| **×0.90** | [Ollama](engines/ollama.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, KV 4 bits | Prefill 24K | 4,337 | 4,825 |
| **×0.90** | [llama.cpp](engines/llama.cpp.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, KV 4 bits | Prefill 24K | 2,016 | 2,242 |
| **×0.90** | [vLLM](engines/vllm.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | dflash ×7 | C=4 | 971 | 1,079 |
| **×0.90** | [NInferno exact](engines/ninferno-exact.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | C=4 | 715 | 794 |
| **×0.90** | [SGLang](engines/sglang.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | dflash ×7 | C=8 | 1,465 | 1,625 |
| **×0.90** | [NInferno exact](engines/ninferno-exact.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | C=8 | 275 | 305 |
| **×0.90** | [vLLM](engines/vllm.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | NVFP4 | mtp ×3 | C=8 | 1,574 | 1,744 |
| **×0.90** | [vLLM](engines/vllm.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | dflash ×7 | C=8 | 1,050 | 1,164 |
| **×0.90** | [vLLM](engines/vllm.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | dflash ×7 | C=4 | 1,684 | 1,862 |
| **×0.90** | [SGLang](engines/sglang.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3-8B](models/qwen3-8b.md) | AWQ | off | C=8 | 785 | 868 |
| **×0.91** | [ik_llama.cpp](engines/ik_llama.cpp.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, KV 4 bits | Prefill 24K | 2,842 | 3,132 |
| **×0.91** | [ninfer-all](engines/ninfer-all.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Gemma 4 26B-A4B](models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off | Decode @24K | 101 | 111 |
| **×0.91** | [vLLM](engines/vllm.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | C=4 | 378 | 415 |
| **×0.91** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | Decode @24K | 97.5 | 107 |
| **×0.91** | [SGLang](engines/sglang.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | dflash ×7 | C=4 | 1,062 | 1,165 |
| **×0.91** | [llama.cpp](engines/llama.cpp.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, KV 4 bits | Prefill 24K | 504 | 553 |
| **×0.91** | [SGLang](engines/sglang.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3-8B](models/qwen3-8b.md) | AWQ | off | C=4 | 491 | 538 |
| **×0.91** | [Ollama](engines/ollama.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, KV 4 bits | Prefill 24K | 504 | 551 |
| **×0.92** | [llama.cpp](engines/llama.cpp.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | Prefill 24K | 1,863 | 2,035 |
| **×0.92** | [vLLM](engines/vllm.md) | [RTX 5090](gpus/rtx5090.md) | [Gemma 4 26B-A4B](models/gemma-4-26b-a4b-it.md) | NVFP4 | mtp ×3 | C=8 | 1,601 | 1,748 |
| **×0.92** | [llama.cpp](engines/llama.cpp.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off, KV 4 bits | Prefill 24K | 2,283 | 2,491 |
| **×0.92** | [ik_llama.cpp](engines/ik_llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | Decode @24K | 84.2 | 91.7 |
| **×0.92** | [ninfer-all](engines/ninfer-all.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | mtp ×3 | C=8 | 338 | 367 |
| **×0.92** | [vLLM](engines/vllm.md) | [RTX 3090](gpus/rtx3090.md) | [Gemma 4 26B-A4B](models/gemma-4-26b-a4b-it.md) | NVFP4 | mtp ×3 | C=4 | 648 | 703 |
| **×0.92** | [NInferno exact](engines/ninferno-exact.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | mtp ×3 | C=8 | 276 | 300 |
| **×0.92** | [vLLM](engines/vllm.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | dflash ×7 | C=8 | 2,241 | 2,432 |
| **×0.92** | [SGLang](engines/sglang.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | C=8 | 447 | 485 |
| **×0.92** | [llama.cpp](engines/llama.cpp.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3-8B](models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, KV 8 bits | Prefill 24K | 1,331 | 1,442 |
| **×0.92** | [NInferno exact](engines/ninferno-exact.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | C=4 | 396 | 429 |
| **×0.92** | [vLLM](engines/vllm.md) | [RTX 3090](gpus/rtx3090.md) | [Nemotron 3.5 Lightning 30B-A3B](models/nemotron-3.5-lightning-30b-a3b.md) | NVFP4 | off | Prefill 24K | 6,089 | 6,590 |
| **×0.92** | [Ollama](engines/ollama.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off, KV 4 bits | Prefill 24K | 2,283 | 2,470 |
| **×0.92** | [vLLM](engines/vllm.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | Prefill 24K | 8,300 | 8,973 |
| **×0.93** | [SGLang](engines/sglang.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | C=8 | 722 | 780 |
| **×0.93** | [Ollama](engines/ollama.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | Prefill 24K | 1,863 | 2,012 |
| **×0.93** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Gemma 4 31B](models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off | C=4 | 81.4 | 87.8 |
| **×0.93** | [SGLang](engines/sglang.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3-8B](models/qwen3-8b.md) | AWQ | off | C=8 | 353 | 380 |
| **×0.93** | [SGLang](engines/sglang.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | C=8 | 658 | 708 |
| **×0.93** | [vLLM](engines/vllm.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | C=8 | 722 | 776 |
| **×0.93** | [ninfer-all](engines/ninfer-all.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Gemma 4 31B](models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off | Decode @24K | 23.6 | 25.4 |
| **×0.93** | [llama.cpp](engines/llama.cpp.md) | [RTX 3090](gpus/rtx3090.md) | [Muse Glimmer 30B](models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off | C=8 | 250 | 269 |
| **×0.93** | [Ollama](engines/ollama.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3-8B](models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, KV 8 bits | Prefill 24K | 1,331 | 1,430 |
| **×0.93** | [vLLM](engines/vllm.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | Prefill 24K | 2,406 | 2,585 |
| **×0.93** | [vLLM](engines/vllm.md) | [RTX 3090](gpus/rtx3090.md) | [Gemma 4 26B-A4B](models/gemma-4-26b-a4b-it.md) | NVFP4 | off | C=4 | 418 | 450 |
| **×0.93** | [Ollama](engines/ollama.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Gemma 4 31B](models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off | C=4 long answers | 81.1 | 87.2 |
| **×0.93** | [SGLang](engines/sglang.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | C=4 | 295 | 316 |
| **×0.93** | [ninfer-all](engines/ninfer-all.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | mtp ×3 | C=8 | 518 | 556 |
| **×0.93** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Gemma 4 31B](models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off | C=4 long answers | 81.1 | 87.0 |
| **×0.93** | [NInferno exact](engines/ninferno-exact.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | mtp ×3 | C=4 | 285 | 305 |
| **×0.93** | [ninfer-all](engines/ninfer-all.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Gemma 4 31B](models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off | C=4 | 81.4 | 87.1 |
| **×0.93** | [SGLang](engines/sglang.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off | C=8 | 526 | 562 |
| **×0.94** | [llama.cpp](engines/llama.cpp.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, KV 4 bits | Prefill 24K | 619 | 662 |
| **×0.94** | [vLLM](engines/vllm.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | C=8 | 700 | 747 |
| **×0.94** | [SGLang](engines/sglang.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | C=8 | 700 | 747 |
| **×0.94** | [vLLM](engines/vllm.md) | [RTX 3090](gpus/rtx3090.md) | [Nemotron 3.5 Lightning 30B-A3B](models/nemotron-3.5-lightning-30b-a3b.md) | NVFP4 | off | C=4 | 490 | 522 |
| **×0.94** | [ninfer-all](engines/ninfer-all.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | Prefill 24K | 3,420 | 3,639 |
| **×0.94** | [vLLM](engines/vllm.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | dflash ×7 | C=8 | 1,142 | 1,215 |
| **×0.94** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, KV 4 bits | Decode @24K | 56.8 | 60.4 |
| **×0.94** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Gemma 4 31B](models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off | Prefill 24K | 573 | 609 |
| **×0.94** | [vLLM](engines/vllm.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | C=4 | 411 | 436 |
| **×0.94** | [Ollama](engines/ollama.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, KV 4 bits | Prefill 24K | 619 | 657 |
| **×0.94** | [vLLM](engines/vllm.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | dflash ×7 | C=4 | 868 | 921 |
| **×0.94** | [ninfer-all](engines/ninfer-all.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | C=1 | 33.4 | 35.4 |
| **×0.94** | [NInferno exact](engines/ninferno-exact.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | C=8 | 371 | 393 |
| **×0.94** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3-8B](models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | Decode @24K | 59.4 | 62.9 |
| **×0.94** | [SGLang](engines/sglang.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off | C=4 | 326 | 345 |
| **×0.94** | [ik_llama.cpp](engines/ik_llama.cpp.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, KV 4 bits | Prefill 24K | 504 | 534 |
| **×0.95** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | NVFP4 | mtp ×3 | C=4 | 1,312 | 1,388 |
| **×0.95** | [ik_llama.cpp](engines/ik_llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | Decode @24K | 111 | 117 |
| **×0.95** | [ik_llama.cpp](engines/ik_llama.cpp.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, KV 4 bits | Prefill 24K | 2,016 | 2,132 |
| **×0.95** | [Ollama](engines/ollama.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3-8B](models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | Decode @24K | 59.4 | 62.7 |
| **×0.95** | [SGLang](engines/sglang.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off | C=8 | 300 | 316 |
| **×0.95** | [SGLang](engines/sglang.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3-8B](models/qwen3-8b.md) | AWQ | off | C=4 | 224 | 237 |
| **×0.95** | [vLLM](engines/vllm.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | C=8 | 700 | 738 |
| **×0.95** | [ninfer-all](engines/ninfer-all.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | Prefill 24K | 4,300 | 4,537 |
| **×0.95** | [llama.cpp](engines/llama.cpp.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, KV 4 bits | Prefill 24K | 2,776 | 2,928 |
| **×0.95** | [ninfer-all](engines/ninfer-all.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | Prefill 24K | 1,558 | 1,643 |
| **×0.95** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | Decode @24K | 393 | 414 |
| **×0.95** | [SGLang](engines/sglang.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off, context 2048 | C=8 (context 2048) | 299 | 315 |
| **×0.95** | [SGLang](engines/sglang.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off, KV 8 bits | C=8 | 302 | 318 |
| **×0.95** | [Ollama](engines/ollama.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, KV 4 bits | Decode @24K | 56.8 | 59.8 |
| **×0.95** | [vLLM](engines/vllm.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | C=8 | 447 | 471 |
| **×0.95** | [ik_llama.cpp](engines/ik_llama.cpp.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, KV 4 bits | Prefill 24K | 2,487 | 2,617 |
| **×0.95** | [ninfer-all](engines/ninfer-all.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | Prefill 24K | 962 | 1,011 |
| **×0.95** | [vLLM](engines/vllm.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | C=4 | 447 | 469 |
| **×0.95** | [ninfer-all](engines/ninfer-all.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | mtp ×3 | Prefill 24K | 3,402 | 3,576 |
| **×0.95** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Muse Glimmer 30B](models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off | Prefill 24K | 970 | 1,019 |
| **×0.95** | [Ollama](engines/ollama.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3-8B](models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | Prefill 24K | 1,367 | 1,436 |
| **×0.95** | [Ollama](engines/ollama.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, KV 4 bits | Prefill 24K | 2,776 | 2,910 |
| **×0.95** | [vLLM](engines/vllm.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off | C=8 | 526 | 551 |
| **×0.95** | [llama.cpp](engines/llama.cpp.md) | [RTX 3090](gpus/rtx3090.md) | [Muse Glimmer 30B](models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off | C=4 long answers | 163 | 171 |
| **×0.95** | [llama.cpp](engines/llama.cpp.md) | [RTX 3090](gpus/rtx3090.md) | [Muse Glimmer 30B](models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off | C=4 | 163 | 171 |
| **×0.95** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Gemma 4 26B-A4B](models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-Q4_K_XL | off | Prefill 24K | 2,376 | 2,489 |
| **×0.95** | [ninfer-all](engines/ninfer-all.md) | [RTX 3090](gpus/rtx3090.md) | [Gemma 4 26B-A4B](models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off | Prefill 24K | 6,328 | 6,629 |
| **×0.95** | [Ollama](engines/ollama.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3-8B](models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | Prefill 24K | 1,571 | 1,645 |
| **×0.96** | [vLLM](engines/vllm.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | C=8 | 658 | 689 |
| **×0.96** | [vLLM](engines/vllm.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | dflash ×7 | C=8 | 1,275 | 1,334 |
| **×0.96** | [vLLM](engines/vllm.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off | C=8 | 602 | 630 |
| **×0.96** | [SGLang](engines/sglang.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | C=8 | 696 | 728 |
| **×0.96** | [SGLang](engines/sglang.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | C=4 | 445 | 465 |
| **×0.96** | [vLLM](engines/vllm.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | C=8 | 696 | 727 |
| **×0.96** | [ninfer-all](engines/ninfer-all.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | mtp ×3 | Prefill 24K | 4,281 | 4,475 |
| **×0.96** | [vLLM](engines/vllm.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | C=8 | 245 | 256 |
| **×0.96** | [SGLang](engines/sglang.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off | C=4 | 185 | 193 |
| **×0.96** | [vLLM](engines/vllm.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3-8B](models/qwen3-8b.md) | AWQ | off | C=4 | 296 | 309 |
| **×0.96** | [SGLang](engines/sglang.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off, context 2048 | C=4 (context 2048) | 185 | 193 |
| **×0.96** | [llama.cpp](engines/llama.cpp.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, KV 4 bits | Prefill 24K | 7,430 | 7,753 |
| **×0.96** | [ninfer-all](engines/ninfer-all.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | mtp ×3 | Prefill 24K | 1,552 | 1,620 |
| **×0.96** | [SGLang](engines/sglang.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | C=8 | 245 | 256 |
| **×0.96** | [llama.cpp](engines/llama.cpp.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3-8B](models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | Prefill 24K | 1,367 | 1,425 |
| **×0.96** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Gemma 4 31B](models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off | Decode @24K | 23.6 | 24.6 |
| **×0.96** | [ninfer-all](engines/ninfer-all.md) | [RTX 4090](gpus/rtx4090.md) | [Gemma 4 31B](models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off | Prefill 24K | 2,560 | 2,669 |
| **×0.96** | [vLLM](engines/vllm.md) | [RTX 4090](gpus/rtx4090.md) | [Gemma 4 26B-A4B](models/gemma-4-26b-a4b-it.md) | NVFP4 | mtp ×3 | C=8 | 1,132 | 1,180 |
| **×0.96** | [SGLang](engines/sglang.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | AWQ | off | C=4 | 793 | 826 |
| **×0.96** | [llama.cpp](engines/llama.cpp.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, KV 4 bits | Prefill 24K | 4,855 | 5,060 |
| **×0.96** | [Ollama](engines/ollama.md) | [RTX 3090](gpus/rtx3090.md) | [Gemma 4 31B](models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off | Prefill 24K | 1,162 | 1,210 |
| **×0.96** | [Ollama](engines/ollama.md) | [RTX 3090](gpus/rtx3090.md) | [Muse Glimmer 30B](models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off | C=4 long answers | 163 | 170 |
| **×0.96** | [SGLang](engines/sglang.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | C=4 | 423 | 441 |
| **×0.96** | [vLLM](engines/vllm.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off | C=4 | 326 | 339 |
| **×0.96** | [SGLang](engines/sglang.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off, KV 8 bits | C=4 | 186 | 193 |
| **×0.96** | [vLLM](engines/vllm.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off | C=8 | 195 | 203 |
| **×0.96** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | C=8 | 399 | 414 |
| **×0.96** | [vLLM](engines/vllm.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | C=4 | 295 | 306 |
| **×0.96** | [Ollama](engines/ollama.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Gemma 4 31B](models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off | Decode @24K | 23.6 | 24.5 |
| **×0.96** | [vLLM](engines/vllm.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off, KV 8 bits | C=8 | 576 | 598 |
| **×0.96** | [ik_llama.cpp](engines/ik_llama.cpp.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3-8B](models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | Decode @24K | 51.8 | 53.8 |
| **×0.96** | [vLLM](engines/vllm.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | C=4 | 445 | 462 |
| **×0.96** | [SGLang](engines/sglang.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | C=8 | 1,082 | 1,123 |
| **×0.96** | [vLLM](engines/vllm.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | dflash ×7 | C=4 | 1,140 | 1,181 |
| **×0.97** | [ik_llama.cpp](engines/ik_llama.cpp.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, KV 4 bits | Prefill 24K | 619 | 641 |
| **×0.97** | [llama.cpp](engines/llama.cpp.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3-8B](models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | Prefill 24K | 1,571 | 1,627 |
| **×0.97** | [SGLang](engines/sglang.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off | C=8 | 226 | 234 |
| **×0.97** | [ik_llama.cpp](engines/ik_llama.cpp.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3-8B](models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | Prefill 24K | 1,571 | 1,627 |
| **×0.97** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Nemotron 3.5 Lightning 30B-A3B](models/nemotron-3.5-lightning-30b-a3b.md) | NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_XL | off | Decode @24K | 113 | 117 |
| **×0.97** | [vLLM](engines/vllm.md) | [RTX 3090](gpus/rtx3090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | dflash ×7 | C=1 | 208 | 215 |
| **×0.97** | [Ollama](engines/ollama.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, KV 4 bits | Prefill 24K | 7,430 | 7,682 |
| **×0.97** | [Ollama](engines/ollama.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, KV 4 bits | Prefill 24K | 4,855 | 5,017 |
| **×0.97** | [vLLM](engines/vllm.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | C=4 | 464 | 479 |
| **×0.97** | [SGLang](engines/sglang.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off, KV 8 bits | C=8 | 755 | 780 |
| **×0.97** | [NInferno exact](engines/ninferno-exact.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | C=4 | 260 | 268 |
| **×0.97** | [vLLM](engines/vllm.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off, KV 8 bits | C=8 | 755 | 780 |
| **×0.97** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | NVFP4 | mtp ×3 | C=8 | 1,574 | 1,625 |
| **×0.97** | [SGLang](engines/sglang.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off | C=8 | 195 | 202 |
| **×0.97** | [vLLM](engines/vllm.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | dflash ×7 | C=4 | 788 | 813 |
| **×0.97** | [SGLang](engines/sglang.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | C=4 | 464 | 479 |
| **×0.97** | [vLLM](engines/vllm.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | C=8 | 1,082 | 1,116 |
| **×0.97** | [ik_llama.cpp](engines/ik_llama.cpp.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3-8B](models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, KV 8 bits | Prefill 24K | 1,331 | 1,372 |
| **×0.97** | [vLLM](engines/vllm.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3-8B](models/qwen3-8b.md) | AWQ | off | C=8 | 353 | 364 |
| **×0.97** | [vLLM](engines/vllm.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3-8B](models/qwen3-8b.md) | AWQ | off | C=8 | 785 | 808 |
| **×0.97** | [SGLang](engines/sglang.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off, context 2048 | C=8 (context 2048) | 228 | 235 |
| **×0.97** | [SGLang](engines/sglang.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | C=8 | 398 | 409 |
| **×0.97** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | C=8 | 344 | 353 |
| **×0.97** | [SGLang](engines/sglang.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3-8B](models/qwen3-8b.md) | AWQ | off | C=8 | 958 | 985 |
| **×0.97** | [vLLM](engines/vllm.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | Prefill 24K | 2,389 | 2,457 |
| **×0.97** | [Ollama](engines/ollama.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Muse Glimmer 30B](models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off | Prefill 24K | 970 | 997 |
| **×0.97** | [vLLM](engines/vllm.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3-8B](models/qwen3-8b.md) | AWQ | off, KV 8 bits | C=8 | 897 | 922 |
| **×0.97** | [ninfer-all](engines/ninfer-all.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Gemma 4 26B-A4B](models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off | C=8 | 302 | 310 |
| **×0.97** | [vLLM](engines/vllm.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | C=8 | 398 | 408 |
| **×0.97** | [ik_llama.cpp](engines/ik_llama.cpp.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, KV 4 bits | Prefill 24K | 1,668 | 1,711 |
| **×0.97** | [SGLang](engines/sglang.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3-8B](models/qwen3-8b.md) | AWQ | off | C=8 | 537 | 551 |
| **×0.97** | [vLLM](engines/vllm.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3-8B](models/qwen3-8b.md) | AWQ | off | C=4 | 491 | 504 |
| **×0.98** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | C=8 | 609 | 625 |
| **×0.98** | [SGLang](engines/sglang.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | C=4 | 259 | 266 |
| **×0.98** | [vLLM](engines/vllm.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | C=4 | 156 | 160 |
| **×0.98** | [SGLang](engines/sglang.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | C=4 | 156 | 160 |
| **×0.98** | [ninfer-all](engines/ninfer-all.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Gemma 4 26B-A4B](models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off | C=4 | 265 | 272 |
| **×0.98** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | C=8 | 892 | 914 |
| **×0.98** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | C=4 | 378 | 387 |
| **×0.98** | [llama.cpp](engines/llama.cpp.md) | [RTX 3090](gpus/rtx3090.md) | [Gemma 4 31B](models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off | Prefill 24K | 1,162 | 1,190 |
| **×0.98** | [ninfer-all](engines/ninfer-all.md) | [RTX 5090](gpus/rtx5090.md) | [Gemma 4 31B](models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off | Prefill 24K | 3,533 | 3,617 |
| **×0.98** | [vLLM](engines/vllm.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3-8B](models/qwen3-8b.md) | AWQ | off | C=8 | 323 | 330 |
| **×0.98** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | Decode @24K | 221 | 226 |
| **×0.98** | [vLLM](engines/vllm.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | C=4 | 437 | 446 |
| **×0.98** | [llama.cpp](engines/llama.cpp.md) | [RTX 3090](gpus/rtx3090.md) | [Muse Glimmer 30B](models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off | Prefill 24K | 1,546 | 1,580 |
| **×0.98** | [vLLM](engines/vllm.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | C=4 | 698 | 713 |
| **×0.98** | [Ollama](engines/ollama.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Nemotron 3.5 Lightning 30B-A3B](models/nemotron-3.5-lightning-30b-a3b.md) | NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_XL | off | Decode @24K | 113 | 115 |
| **×0.98** | [ik_llama.cpp](engines/ik_llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | Prefill 24K | 1,546 | 1,579 |
| **×0.98** | [SGLang](engines/sglang.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | C=1 | 42.5 | 43.4 |
| **×0.98** | [vLLM](engines/vllm.md) | [RTX 5090](gpus/rtx5090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | dflash ×7 | C=4 | 1,061 | 1,083 |
| **×0.98** | [SGLang](engines/sglang.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | C=1 | 120 | 123 |
| **×0.98** | [SGLang](engines/sglang.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | C=4 | 698 | 712 |
| **×0.98** | [SGLang](engines/sglang.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | C=8 | 1,017 | 1,037 |
| **×0.98** | [SGLang](engines/sglang.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3-8B](models/qwen3-8b.md) | AWQ | off | C=4 | 335 | 342 |
| **×0.98** | [vLLM](engines/vllm.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | C=4 | 259 | 265 |
| **×0.98** | [vLLM](engines/vllm.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off | C=4 | 376 | 384 |
| **×0.98** | [vLLM](engines/vllm.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | dflash ×7 | C=4 | 387 | 395 |
| **×0.98** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | mtp ×3 | C=1 | 86.8 | 88.4 |
| **×0.98** | [vLLM](engines/vllm.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off | C=4 | 121 | 124 |
| **×0.98** | [SGLang](engines/sglang.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3-8B](models/qwen3-8b.md) | AWQ | off, KV 8 bits | C=8 | 546 | 556 |
| **×0.98** | [llama.cpp](engines/llama.cpp.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | Prefill 24K | 1,850 | 1,883 |
| **×0.98** | [vLLM](engines/vllm.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | C=8 | 1,254 | 1,277 |
| **×0.98** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | C=4 | 1,034 | 1,053 |
| **×0.98** | [SGLang](engines/sglang.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3-8B](models/qwen3-8b.md) | AWQ | off | C=8 | 323 | 328 |
| **×0.98** | [SGLang](engines/sglang.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off, KV 8 bits | C=8 | 733 | 746 |
| **×0.98** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Muse Glimmer 30B](models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off | Decode @24K | 31.8 | 32.4 |
| **×0.98** | [SGLang](engines/sglang.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off, context 2048 | C=4 (context 2048) | 142 | 144 |
| **×0.98** | [SGLang](engines/sglang.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off | C=4 | 142 | 144 |
| **×0.98** | [vLLM](engines/vllm.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | C=8 | 249 | 253 |
| **×0.98** | [vLLM](engines/vllm.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | C=1 | 42.5 | 43.3 |
| **×0.98** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | C=8 | 589 | 599 |
| **×0.98** | [SGLang](engines/sglang.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off, context 8192 | C=1 (context 8192) | 72.8 | 74.0 |
| **×0.98** | [Ollama](engines/ollama.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Muse Glimmer 30B](models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off | Decode @24K | 31.8 | 32.3 |
| **×0.98** | [ninfer-all](engines/ninfer-all.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | Prefill 24K | 2,140 | 2,174 |
| **×0.98** | [SGLang](engines/sglang.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off | C=1 | 88.0 | 89.4 |
| **×0.98** | [SGLang](engines/sglang.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off, context 2048 | C=1 (context 2048) | 51.4 | 52.2 |
| **×0.98** | [SGLang](engines/sglang.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off | Decode @24K | 66.2 | 67.3 |
| **×0.98** | [Ollama](engines/ollama.md) | [RTX 3090](gpus/rtx3090.md) | [Muse Glimmer 30B](models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off | Prefill 24K | 1,546 | 1,570 |
| **×0.99** | [SGLang](engines/sglang.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | Decode @24K | 38.3 | 38.9 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | off | C=8 | 214 | 218 |
| **×0.99** | [SGLang](engines/sglang.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off | C=4 | 121 | 123 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | C=8 | 812 | 824 |
| **×0.99** | [SGLang](engines/sglang.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off, context 8192 | C=1 (context 8192) | 51.5 | 52.2 |
| **×0.99** | [vLLM](engines/vllm.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | Decode @24K | 38.3 | 38.9 |
| **×0.99** | [ninfer-all](engines/ninfer-all.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | C=1 | 68.2 | 69.1 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | mtp ×3 | C=4 | 647 | 655 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=8 long answers | 711 | 721 |
| **×0.99** | [SGLang](engines/sglang.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off, context 8192 | C=1 (context 8192) | 48.0 | 48.6 |
| **×0.99** | [vLLM](engines/vllm.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off, KV 8 bits | C=8 | 724 | 733 |
| **×0.99** | [SGLang](engines/sglang.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3-8B](models/qwen3-8b.md) | AWQ | off, KV 8 bits | C=4 | 337 | 342 |
| **×0.99** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | mtp ×3 | C=4 | 245 | 249 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | Prefill 24K | 3,459 | 3,502 |
| **×0.99** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | C=8 long answers | 99.9 | 101 |
| **×0.99** | [SGLang](engines/sglang.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off, KV 8 bits | C=1 | 42.9 | 43.4 |
| **×0.99** | [SGLang](engines/sglang.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | C=1 | 74.8 | 75.7 |
| **×0.99** | [SGLang](engines/sglang.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | C=4 | 668 | 677 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | C=8 | 728 | 736 |
| **×0.99** | [vLLM](engines/vllm.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off, KV 8 bits | C=8 | 733 | 742 |
| **×0.99** | [vLLM](engines/vllm.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | C=8 | 1,017 | 1,029 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | Prefill 24K | 7,826 | 7,918 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | C=1 | 257 | 260 |
| **×0.99** | [SGLang](engines/sglang.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off, KV 8 bits | C=4 | 459 | 464 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | mtp ×3 | Prefill 24K | 401 | 405 |
| **×0.99** | [SGLang](engines/sglang.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off, context 2048 | C=1 (context 2048) | 48.1 | 48.6 |
| **×0.99** | [ninfer-all](engines/ninfer-all.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | mtp ×3 | C=8 | 851 | 861 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | mtp ×3 | C=1 | 39.1 | 39.6 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | Decode @24K | 204 | 206 |
| **×0.99** | [vLLM](engines/vllm.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off, KV 8 bits | Decode @24K | 40.6 | 41.1 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | C=8 | 570 | 576 |
| **×0.99** | [SGLang](engines/sglang.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off, KV 8 bits | C=1 | 121 | 123 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | C=1 | 28.7 | 29.0 |
| **×0.99** | [vLLM](engines/vllm.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | C=8 | 1,161 | 1,173 |
| **×0.99** | [ninfer-all](engines/ninfer-all.md) | [RTX 4090](gpus/rtx4090.md) | [Gemma 4 31B](models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off | Decode @24K | 44.2 | 44.6 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | off | C=4 | 134 | 135 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | C=4 | 902 | 911 |
| **×0.99** | [llama.cpp](engines/llama.cpp.md) | [Quadro GV100](gpus/quadro-gv100.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off | C=4 | 257 | 260 |
| **×0.99** | [ninfer-all](engines/ninfer-all.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | C=1 | 58.6 | 59.2 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | NVFP4 | off | Prefill 24K | 1,009 | 1,019 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | C=8 | 496 | 501 |
| **×0.99** | [SGLang](engines/sglang.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off, KV 8 bits | C=8 | 724 | 731 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | C=8 | 705 | 712 |
| **×0.99** | [vLLM](engines/vllm.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off, KV 8 bits | C=1 | 42.9 | 43.3 |
| **×0.99** | [vLLM](engines/vllm.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | C=4 | 158 | 160 |
| **×0.99** | [vLLM](engines/vllm.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3-8B](models/qwen3-8b.md) | AWQ | off | C=4 | 201 | 203 |
| **×0.99** | [SGLang](engines/sglang.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | Decode @24K | 110 | 111 |
| **×0.99** | [vLLM](engines/vllm.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | dflash ×7 | C=8 | 796 | 803 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | C=8 | 988 | 998 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | C=8 | 371 | 374 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | C=8 | 2,013 | 2,032 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=8 | 719 | 726 |
| **×0.99** | [SGLang](engines/sglang.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off, KV 8 bits | Decode @24K | 40.6 | 41.0 |
| **×0.99** | [llama.cpp](engines/llama.cpp.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Muse Glimmer 30B](models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off | C=8 | 122 | 123 |
| **×0.99** | [SGLang](engines/sglang.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | dflash ×7 | C=4 | 1,119 | 1,129 |
| **×0.99** | [SGLang](engines/sglang.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3-8B](models/qwen3-8b.md) | AWQ | off | C=4 | 201 | 203 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | C=4 | 632 | 638 |
| **×0.99** | [vLLM](engines/vllm.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | C=4 | 423 | 427 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | mtp ×3 | Decode @24K | 91.3 | 92.1 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | Prefill 24K | 13,704 | 13,822 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | Prefill 24K | 663 | 668 |
| **×0.99** | [SGLang](engines/sglang.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | C=1 | 122 | 123 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | C=8 | 514 | 517 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | off | Prefill 24K | 414 | 417 |
| **×0.99** | [vLLM](engines/vllm.md) | [RTX 3090](gpus/rtx3090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | off | C=4 | 397 | 400 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | Prefill 24K | 412 | 415 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | Decode @24K | 40.3 | 40.6 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | Prefill 24K | 1,284 | 1,294 |
| **×0.99** | [vLLM](engines/vllm.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3-8B](models/qwen3-8b.md) | AWQ | off | Prefill 24K | 9,472 | 9,542 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | Prefill 24K | 2,296 | 2,313 |
| **×0.99** | [ninfer-all](engines/ninfer-all.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Gemma 4 31B](models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off | C=1 | 28.9 | 29.1 |
| **×0.99** | [SGLang](engines/sglang.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off, KV 8 bits | C=1 | 73.4 | 74.0 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | C=8 | 467 | 470 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | C=4 | 1,542 | 1,553 |
| **×0.99** | [llama.cpp](engines/llama.cpp.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | Prefill 24K | 1,774 | 1,786 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | NVFP4 | mtp ×3 | Prefill 24K | 1,007 | 1,014 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | C=4 | 396 | 399 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | Decode @24K | 119 | 120 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | C=8 | 734 | 739 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | Prefill 24K | 3,085 | 3,106 |
| **×0.99** | [vLLM](engines/vllm.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3-8B](models/qwen3-8b.md) | AWQ | off, KV 8 bits | C=8 | 546 | 550 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | C=4 | 681 | 686 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | C=8 long answers | 979 | 985 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | C=1 | 28.3 | 28.5 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | Prefill 24K | 1,300 | 1,308 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | Prefill 24K | 410 | 413 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | Decode @24K | 25.6 | 25.7 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=1 | 150 | 151 |
| **×0.99** | [SGLang](engines/sglang.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3-8B](models/qwen3-8b.md) | AWQ | off | C=4 | 604 | 608 |
| **×0.99** | [vLLM](engines/vllm.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3-8B](models/qwen3-8b.md) | AWQ | off | C=8 | 958 | 963 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | Prefill 24K | 13,571 | 13,651 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | Prefill 24K | 4,216 | 4,241 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | Prefill 24K | 1,205 | 1,213 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=8 | 1,116 | 1,123 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | Prefill 24K | 21,106 | 21,229 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | Prefill 24K | 1,235 | 1,242 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | Prefill 24K | 1,196 | 1,203 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | C=8 | 844 | 849 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | C=1 | 178 | 179 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | C=8 | 907 | 911 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | Prefill 24K | 5,952 | 5,984 |
| **×0.99** | [ninfer-all](engines/ninfer-all.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | C=4 | 77.4 | 77.8 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | C=4 | 293 | 295 |
| **×0.99** | [SGLang](engines/sglang.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | C=4 | 437 | 439 |
| **×0.99** | [vLLM](engines/vllm.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | C=8 | 662 | 666 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | C=1 long answers | 28.3 | 28.4 |
| **×0.99** | [SGLang](engines/sglang.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | Decode @24K | 62.6 | 62.9 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | C=4 | 798 | 802 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | Prefill 24K | 570 | 573 |
| **×0.99** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | C=4 | 431 | 433 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | C=4 | 430 | 432 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | Prefill 24K | 1,290 | 1,296 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | Prefill 24K | 4,541 | 4,564 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | C=4 | 119 | 119 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | C=8 | 960 | 965 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | mtp ×3 | C=8 | 1,137 | 1,142 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=4 | 305 | 307 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | Prefill 24K | 10,743 | 10,794 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | C=8 long answers | 300 | 301 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | NVFP4 | mtp ×3 | Decode @24K | 645 | 648 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | Prefill 24K | 21,291 | 21,391 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=8 long answers | 277 | 278 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | C=8 | 129 | 129 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | C=4 | 264 | 266 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | C=8 long answers | 1,475 | 1,482 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | C=8 | 302 | 303 |
| **×1.00** | [vLLM](engines/vllm.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | C=8 | 1,694 | 1,701 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | C=8 | 788 | 792 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | Prefill 24K | 11,558 | 11,611 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | Prefill 24K | 1,546 | 1,553 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | C=4 | 368 | 370 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | Decode @24K | 454 | 457 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | C=4 | 605 | 607 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | Prefill 24K | 1,499 | 1,506 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | C=8 long answers | 1,056 | 1,061 |
| **×1.00** | [SGLang](engines/sglang.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | C=8 | 662 | 665 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | C=8 | 1,482 | 1,489 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | C=4 | 983 | 987 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=4 | 485 | 488 |
| **×1.00** | [SGLang](engines/sglang.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off, KV 8 bits | Decode @24K | 116 | 116 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | Prefill 24K | 942 | 946 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | Prefill 24K | 1,282 | 1,287 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | Prefill 24K | 2,047 | 2,056 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | C=8 | 546 | 549 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | C=4 | 94.5 | 94.9 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | C=8 long answers | 318 | 320 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | NVFP4 | off | C=8 | 1,308 | 1,313 |
| **×1.00** | [llama.cpp](engines/llama.cpp.md) | [RTX 5090](gpus/rtx5090.md) | [Muse Glimmer 30B](models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off | Prefill 24K | 4,227 | 4,244 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | Prefill 24K | 2,329 | 2,339 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | Prefill 24K | 1,917 | 1,925 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | C=8 long answers | 490 | 492 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | C=8 | 298 | 299 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=8 long answers | 504 | 506 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | C=4 | 375 | 376 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | C=8 | 1,254 | 1,259 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | Prefill 24K | 11,109 | 11,153 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | Prefill 24K | 13,392 | 13,444 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | C=8 | 222 | 222 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | C=8 | 1,364 | 1,369 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | C=4 | 567 | 569 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | Prefill 24K | 12,315 | 12,361 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | Prefill 24K | 2,792 | 2,803 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | Decode @24K | 149 | 149 |
| **×1.00** | [vLLM](engines/vllm.md) | [RTX 4090](gpus/rtx4090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | dflash ×7 | C=4 | 649 | 652 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | Prefill 24K | 10,557 | 10,596 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | C=8 | 696 | 698 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | C=8 | 819 | 822 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | Prefill 24K | 3,115 | 3,126 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | C=8 long answers | 108 | 108 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | Decode @24K | 210 | 211 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | C=4 | 245 | 246 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | C=8 | 397 | 398 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | mtp ×3 | Prefill 24K | 2,047 | 2,054 |
| **×1.00** | [Ollama](engines/ollama.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3-8B](models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | Prefill 24K | 3,493 | 3,505 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | Prefill 24K | 1,555 | 1,560 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | C=1 | 46.4 | 46.5 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | Prefill 24K | 3,130 | 3,140 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | C=4 | 512 | 514 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | C=8 | 108 | 109 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | mtp ×3 | Decode @24K | 402 | 403 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | Prefill 24K | 4,588 | 4,603 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | C=8 | 436 | 437 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | Prefill 24K | 3,268 | 3,279 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | Prefill 24K | 1,181 | 1,185 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=8 | 465 | 466 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | Prefill 24K | 7,818 | 7,843 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | C=8 long answers | 291 | 292 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | C=4 | 750 | 752 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | C=8 | 686 | 688 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | C=1 | 273 | 274 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | C=8 long answers | 347 | 348 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | Prefill 24K | 1,363 | 1,367 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | C=8 | 1,161 | 1,164 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | Prefill 24K | 3,456 | 3,467 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | C=4 | 651 | 653 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | Prefill 24K | 5,078 | 5,093 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | C=8 | 1,205 | 1,208 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | C=8 | 319 | 320 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | C=8 | 669 | 671 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=8 long answers | 739 | 741 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | Prefill 24K | 1,290 | 1,294 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | C=8 | 228 | 228 |
| **×1.00** | [ik_llama.cpp](engines/ik_llama.cpp.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | Prefill 24K | 1,863 | 1,868 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | Prefill 24K | 10,113 | 10,143 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | C=4 | 552 | 553 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | C=8 | 1,785 | 1,791 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | Prefill 24K | 1,932 | 1,938 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | Prefill 24K | 6,647 | 6,666 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | Prefill 24K | 10,690 | 10,720 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | C=8 | 275 | 275 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | C=8 long answers | 480 | 481 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | mtp ×3 | Prefill 24K | 15,542 | 15,585 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | Prefill 24K | 3,112 | 3,120 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | C=8 | 351 | 352 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | Decode @24K | 329 | 330 |
| **×1.00** | [ninfer-all](engines/ninfer-all.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | Decode @24K | 62.1 | 62.3 |
| **×1.00** | [SGLang](engines/sglang.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off, KV 8 bits | Decode @24K | 69.7 | 69.8 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | C=8 | 274 | 275 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | Prefill 24K | 13,595 | 13,631 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | Prefill 24K | 11,678 | 11,709 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | C=4 | 641 | 643 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | C=1 long answers | 64.5 | 64.7 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | C=4 | 451 | 452 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | C=8 | 746 | 748 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=8 long answers | 314 | 314 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | C=8 long answers | 907 | 909 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | Prefill 24K | 13,464 | 13,498 |
| **×1.00** | [vLLM](engines/vllm.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off, KV 8 bits | C=4 | 459 | 460 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=8 long answers | 462 | 463 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | C=8 long answers | 129 | 129 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | Prefill 24K | 11,252 | 11,280 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | Decode @24K | 361 | 362 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | C=1 | 207 | 207 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | Prefill 24K | 1,564 | 1,568 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | C=4 | 1,578 | 1,582 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | Prefill 24K | 11,087 | 11,114 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | Prefill 24K | 10,212 | 10,237 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | Prefill 24K | 10,671 | 10,696 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | Prefill 24K | 13,280 | 13,311 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | mtp ×3 | Prefill 24K | 1,361 | 1,364 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=1 | 89.7 | 89.9 |
| **×1.00** | [vLLM](engines/vllm.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3-8B](models/qwen3-8b.md) | AWQ | off, KV 8 bits | C=4 | 556 | 557 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | Prefill 24K | 15,752 | 15,788 |
| **×1.00** | [SGLang](engines/sglang.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off, context 2048 | C=1 (context 2048) | 72.8 | 73.0 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | Prefill 24K | 2,714 | 2,721 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | C=4 long answers | 118 | 118 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | C=8 | 585 | 587 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | C=8 | 339 | 340 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | Prefill 24K | 9,086 | 9,106 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | Prefill 24K | 3,300 | 3,307 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | C=8 long answers | 653 | 654 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | Prefill 24K | 5,436 | 5,448 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | C=8 | 1,229 | 1,232 |
| **×1.00** | [SGLang](engines/sglang.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off | C=8 | 571 | 572 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | Prefill 24K | 1,658 | 1,662 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=4 long answers | 484 | 485 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | Prefill 24K | 8,983 | 9,002 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | C=1 | 169 | 169 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | C=8 | 706 | 707 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | Prefill 24K | 4,874 | 4,885 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | Prefill 24K | 4,953 | 4,963 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | Prefill 24K | 4,576 | 4,586 |
| **×1.00** | [llama.cpp](engines/llama.cpp.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, KV 4 bits | Prefill 24K | 1,492 | 1,495 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | Prefill 24K | 2,823 | 2,829 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=4 | 339 | 339 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | C=8 long answers | 1,182 | 1,184 |
| **×1.00** | [SGLang](engines/sglang.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | C=4 | 431 | 432 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | C=8 long answers | 213 | 213 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | C=4 long answers | 94.0 | 94.1 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | Prefill 24K | 5,495 | 5,506 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | Prefill 24K | 4,910 | 4,920 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | Prefill 24K | 2,852 | 2,857 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | Prefill 24K | 1,243 | 1,246 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | C=8 | 314 | 314 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | C=8 long answers | 143 | 143 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | Prefill 24K | 10,692 | 10,713 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | Prefill 24K | 6,043 | 6,054 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | Decode @24K | 718 | 719 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=8 long answers | 1,409 | 1,412 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | Decode @24K | 141 | 142 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | Prefill 24K | 1,767 | 1,770 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | C=1 | 181 | 181 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | Prefill 24K | 1,300 | 1,303 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | C=1 | 219 | 219 |
| **×1.00** | [vLLM](engines/vllm.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off, KV 8 bits | C=4 | 481 | 482 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | Prefill 24K | 9,077 | 9,094 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | C=4 | 232 | 232 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | Prefill 24K | 5,102 | 5,111 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | Prefill 24K | 4,911 | 4,920 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | Prefill 24K | 11,400 | 11,421 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | C=8 | 1,082 | 1,084 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | C=4 | 581 | 583 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | C=4 | 521 | 522 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | Decode @24K | 196 | 197 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | Decode @24K | 281 | 281 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=1 | 94.2 | 94.4 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | C=1 | 119 | 119 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | C=8 long answers | 181 | 181 |
| **×1.00** | [Ollama](engines/ollama.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3-8B](models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, KV 8 bits | Decode @24K | 48.8 | 48.9 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | C=8 | 292 | 293 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | C=8 long answers | 584 | 585 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | Prefill 24K | 5,119 | 5,128 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | Decode @24K | 81.2 | 81.3 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | C=4 long answers | 325 | 325 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | C=8 | 144 | 144 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=8 long answers | 778 | 780 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | C=8 | 526 | 527 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=4 long answers | 304 | 305 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | C=4 long answers | 261 | 261 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | Prefill 24K | 11,564 | 11,582 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | Prefill 24K | 3,106 | 3,111 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | Decode @24K | 222 | 222 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | Decode @24K | 111 | 111 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | Prefill 24K | 4,295 | 4,301 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | C=8 long answers | 512 | 513 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | Decode @24K | 202 | 202 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | Decode @24K | 172 | 173 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | C=1 | 77.4 | 77.5 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | C=1 | 64.9 | 65.0 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | Prefill 24K | 3,091 | 3,096 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | Prefill 24K | 5,074 | 5,081 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | C=8 | 613 | 614 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | Prefill 24K | 11,220 | 11,235 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | C=8 | 756 | 757 |
| **×1.00** | [ninfer-all](engines/ninfer-all.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | mtp ×3 | C=4 | 603 | 604 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | Decode @24K | 159 | 159 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | Decode @24K | 152 | 153 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=8 | 315 | 315 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | C=8 | 748 | 749 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | C=1 long answers | 46.2 | 46.3 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | Decode @24K | 109 | 109 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | C=1 | 101 | 102 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | Prefill 24K | 3,359 | 3,364 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | Decode @24K | 510 | 510 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | C=4 | 260 | 260 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | Prefill 24K | 1,561 | 1,563 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | C=8 | 722 | 723 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | Prefill 24K | 5,041 | 5,047 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=4 | 205 | 205 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | C=1 | 131 | 132 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | C=8 | 463 | 463 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=1 long answers | 150 | 150 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | Prefill 24K | 4,210 | 4,215 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | C=1 | 325 | 326 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | C=4 | 225 | 226 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | Decode @24K | 394 | 394 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | C=4 | 378 | 378 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | C=1 | 135 | 135 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | mtp ×3 | Prefill 24K | 942 | 943 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | Prefill 24K | 5,064 | 5,070 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=4 long answers | 472 | 473 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | Prefill 24K | 10,942 | 10,955 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | C=4 long answers | 745 | 746 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | Prefill 24K | 11,690 | 11,704 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | mtp ×3 | C=1 | 446 | 447 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | Decode @24K | 229 | 229 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | Decode @24K | 70.8 | 70.9 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | Prefill 24K | 6,856 | 6,863 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | C=4 | 2,287 | 2,290 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | mtp ×3 | C=1 | 145 | 145 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | C=8 | 514 | 514 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | C=4 | 258 | 258 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | C=1 long answers | 113 | 113 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | AWQ | off | C=1 | 84.7 | 84.8 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | Decode @24K | 113 | 113 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | Decode @24K | 114 | 114 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=4 | 865 | 866 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | C=4 | 1,074 | 1,076 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | C=1 | 106 | 106 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | Decode @24K | 361 | 361 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | C=1 | 195 | 196 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | Decode @24K | 88.8 | 88.9 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | C=1 | 129 | 129 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | C=4 | 536 | 537 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | Decode @24K | 293 | 293 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | C=8 | 926 | 927 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | C=4 | 237 | 237 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | mtp ×3 | C=4 | 751 | 751 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | C=8 long answers | 751 | 752 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | C=8 long answers | 283 | 284 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | C=4 long answers | 536 | 536 |
| **×1.00** | [vLLM](engines/vllm.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off, context 2048 | C=1 (context 2048) | 31.6 | 31.6 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | Decode @24K | 94.7 | 94.8 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | C=8 | 1,373 | 1,375 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | Prefill 24K | 6,524 | 6,531 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | C=1 | 75.6 | 75.7 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | C=4 | 903 | 904 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | mtp ×3 | C=1 | 434 | 434 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | C=4 long answers | 214 | 214 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=4 | 757 | 758 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | Decode @24K | 475 | 475 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | Decode @24K | 227 | 227 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | C=4 | 994 | 994 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | Decode @24K | 57.6 | 57.6 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | C=1 | 473 | 473 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | C=4 long answers | 335 | 335 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | C=4 | 1,297 | 1,298 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=1 long answers | 93.9 | 94.0 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | C=8 long answers | 298 | 299 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | C=4 long answers | 1,071 | 1,072 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | Decode @24K | 84.8 | 84.9 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | C=8 long answers | 328 | 328 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | C=1 long answers | 220 | 220 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | Prefill 24K | 4,547 | 4,551 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=8 | 780 | 780 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | C=4 | 335 | 336 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | C=4 | 292 | 293 |
| **×1.00** | [ninfer-all](engines/ninfer-all.md) | [RTX 5090](gpus/rtx5090.md) | [Gemma 4 31B](models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off | C=4 | 293 | 293 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | C=8 long answers | 298 | 298 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | C=4 | 906 | 906 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | Decode @24K | 263 | 263 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | C=4 | 746 | 746 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | Decode @24K | 120 | 120 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | Decode @24K | 93.4 | 93.4 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | C=4 | 215 | 215 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=4 | 894 | 894 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | Decode @24K | 123 | 123 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | C=1 | 151 | 151 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | Decode @24K | 82.2 | 82.3 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | C=4 | 758 | 758 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | C=4 | 455 | 455 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | C=4 long answers | 594 | 594 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | Prefill 24K | 5,645 | 5,649 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | Decode @24K | 280 | 280 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | Decode @24K | 98.5 | 98.6 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=4 long answers | 338 | 338 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | C=1 | 199 | 199 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | mtp ×3 | Prefill 24K | 8,711 | 8,717 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | C=1 | 287 | 287 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | Decode @24K | 230 | 230 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | C=4 | 504 | 505 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=1 | 232 | 232 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | C=8 long answers | 623 | 623 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | Prefill 24K | 8,770 | 8,776 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=4 long answers | 1,463 | 1,464 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | C=1 | 134 | 134 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | C=8 long answers | 254 | 254 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | Prefill 24K | 2,192 | 2,193 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | C=4 | 590 | 590 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | C=4 long answers | 530 | 531 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | Prefill 24K | 2,104 | 2,105 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=1 | 253 | 253 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | Prefill 24K | 5,590 | 5,593 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | C=1 | 258 | 258 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | C=1 | 242 | 243 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | C=8 long answers | 811 | 811 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | C=4 | 182 | 183 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | Decode @24K | 83.2 | 83.3 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | Decode @24K | 66.7 | 66.8 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | Prefill 24K | 2,920 | 2,922 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | C=1 | 168 | 168 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | C=1 | 154 | 154 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | C=4 | 154 | 154 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | C=8 long answers | 580 | 581 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=1 | 103 | 103 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | C=1 | 104 | 104 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | Prefill 24K | 8,369 | 8,373 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | mtp ×3 | Decode @24K | 401 | 402 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | C=1 | 515 | 515 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | C=4 | 411 | 411 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | C=4 | 375 | 375 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | C=4 long answers | 394 | 394 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | C=8 | 581 | 581 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | C=1 | 546 | 547 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | Prefill 24K | 1,699 | 1,700 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | C=1 | 73.9 | 74.0 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | C=1 | 185 | 185 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | C=4 long answers | 375 | 375 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | C=4 long answers | 450 | 450 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | C=1 | 285 | 285 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | C=8 | 1,188 | 1,188 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | C=1 long answers | 155 | 155 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | Decode @24K | 425 | 426 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | mtp ×3 | Prefill 24K | 4,203 | 4,205 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=8 long answers | 1,115 | 1,116 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | Decode @24K | 59.0 | 59.0 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | C=1 long answers | 296 | 296 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | Decode @24K | 199 | 199 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | C=4 long answers | 636 | 637 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | Decode @24K | 99.5 | 99.6 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | Decode @24K | 120 | 120 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | mtp ×3 | C=1 | 163 | 163 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | C=1 | 427 | 428 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | C=4 | 551 | 551 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=4 long answers | 204 | 204 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | Prefill 24K | 6,607 | 6,611 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | C=1 long answers | 266 | 266 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | C=1 | 785 | 786 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | Decode @24K | 41.9 | 41.9 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | C=4 long answers | 484 | 484 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | C=4 | 339 | 339 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | C=4 long answers | 236 | 236 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | Decode @24K | 21.8 | 21.9 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | C=1 | 219 | 219 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | C=8 | 985 | 986 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | C=4 long answers | 593 | 593 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | C=4 | 595 | 595 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | Decode @24K | 135 | 135 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | C=4 long answers | 338 | 338 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | C=4 | 1,443 | 1,444 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | C=1 | 91.3 | 91.3 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | Decode @24K | 68.6 | 68.6 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | C=1 | 165 | 165 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | Decode @24K | 166 | 166 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | C=4 | 237 | 238 |
| **×1.00** | [vLLM](engines/vllm.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3-8B](models/qwen3-8b.md) | FP8 | off | C=8 | 571 | 571 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | C=4 long answers | 748 | 749 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | Decode @24K | 97.3 | 97.4 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | Decode @24K | 97.5 | 97.6 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | C=1 | 514 | 514 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | Prefill 24K | 1,863 | 1,864 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | C=1 long answers | 172 | 172 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | C=1 | 124 | 124 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | C=8 long answers | 451 | 451 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | Prefill 24K | 1,289 | 1,289 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=4 long answers | 941 | 942 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | C=4 long answers | 153 | 153 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | Decode @24K | 281 | 281 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=4 | 563 | 563 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | C=1 | 309 | 309 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | C=1 long answers | 129 | 129 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | C=1 | 340 | 341 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | mtp ×3 | C=4 | 341 | 341 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | C=4 | 395 | 395 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | Prefill 24K | 1,301 | 1,301 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | C=1 long answers | 187 | 187 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | C=4 | 668 | 669 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | C=4 | 750 | 750 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | C=1 long answers | 242 | 242 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=4 | 512 | 512 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | C=1 | 329 | 329 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | C=4 long answers | 165 | 165 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=4 | 474 | 474 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=1 | 141 | 141 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | C=4 long answers | 454 | 454 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | C=1 long answers | 202 | 202 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | C=1 | 202 | 202 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | C=1 | 498 | 498 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=1 | 414 | 415 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | C=1 long answers | 150 | 150 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | Decode @24K | 240 | 241 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | C=8 | 482 | 482 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=8 | 1,246 | 1,246 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | Decode @24K | 93.1 | 93.2 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | C=4 long answers | 377 | 377 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | C=4 long answers | 410 | 410 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | mtp ×3 | C=4 | 285 | 285 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | Decode @24K | 127 | 127 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | C=4 | 986 | 986 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | Decode @24K | 128 | 128 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | C=4 long answers | 902 | 902 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | C=1 | 129 | 129 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | C=1 | 65.2 | 65.2 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | Decode @24K | 263 | 263 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | Prefill 24K | 17,164 | 17,169 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | Prefill 24K | 1,198 | 1,198 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | Decode @24K | 66.7 | 66.7 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | C=1 | 236 | 236 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=4 long answers | 306 | 306 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | Decode @24K | 139 | 139 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=4 | 944 | 944 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | C=4 | 141 | 141 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | C=4 | 252 | 252 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=8 | 1,334 | 1,334 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | C=1 | 144 | 144 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | C=1 long answers | 181 | 181 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | C=4 | 327 | 327 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | Decode @24K | 221 | 221 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | Prefill 24K | 20,979 | 20,985 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | Decode @24K | 187 | 187 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | Decode @24K | 193 | 193 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | C=1 | 38.6 | 38.7 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | C=1 | 155 | 155 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | C=1 | 194 | 194 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | Prefill 24K | 7,565 | 7,567 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | C=4 | 158 | 158 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | C=8 | 2,048 | 2,048 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | Decode @24K | 205 | 205 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | AWQ | off | C=4 | 793 | 793 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | C=4 long answers | 630 | 630 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | C=1 | 126 | 126 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | Decode @24K | 85.7 | 85.7 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | C=1 long answers | 259 | 259 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | C=1 | 174 | 174 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | C=4 | 437 | 437 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | C=1 | 356 | 356 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | C=8 | 402 | 402 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | Decode @24K | 44.8 | 44.8 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | C=4 long answers | 499 | 499 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=4 long answers | 864 | 864 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | NVFP4 | mtp ×3 | Decode @24K | 93.5 | 93.5 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | Decode @24K | 46.9 | 46.9 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | C=8 | 330 | 330 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | C=1 | 94.4 | 94.4 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | C=4 long answers | 992 | 992 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | Decode @24K | 47.8 | 47.8 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | C=1 long answers | 48.1 | 48.2 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | C=1 | 289 | 289 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | mtp ×3 | Decode @24K | 146 | 146 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | Decode @24K | 147 | 147 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=1 | 150 | 150 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | Decode @24K | 100 | 100 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | C=4 long answers | 302 | 302 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=1 | 50.6 | 50.6 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | C=4 | 156 | 156 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | Decode @24K | 260 | 260 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | C=1 | 104 | 104 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | C=1 long answers | 105 | 105 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | C=1 | 105 | 105 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | Decode @24K | 106 | 106 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | C=1 long answers | 106 | 106 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | C=1 | 267 | 267 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | Decode @24K | 161 | 161 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | Decode @24K | 54.5 | 54.6 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | mtp ×3 | C=8 | 276 | 276 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | C=1 long answers | 110 | 110 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | C=8 long answers | 279 | 279 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | C=1 | 172 | 172 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | C=4 | 115 | 115 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | C=1 long answers | 58.3 | 58.3 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | C=4 | 532 | 532 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=4 long answers | 179 | 179 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | C=4 | 240 | 240 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | C=4 | 180 | 180 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | C=4 | 302 | 303 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=1 | 61.3 | 61.3 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | Decode @24K | 308 | 308 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | C=4 | 246 | 247 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | Prefill 24K | 6,844 | 6,845 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | Decode @24K | 124 | 125 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | C=8 | 249 | 249 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | Prefill 24K | 8,044 | 8,045 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | C=8 long answers | 818 | 818 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | Decode @24K | 189 | 189 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=8 long answers | 2,208 | 2,208 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | Decode @24K | 65.8 | 65.9 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | C=8 | 265 | 265 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | Decode @24K | 67.8 | 67.8 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | C=1 | 137 | 137 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | C=4 long answers | 137 | 137 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=4 long answers | 562 | 562 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | NVFP4 | off | Decode @24K | 70.4 | 70.4 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | C=4 | 926 | 926 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=1 long answers | 143 | 143 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | NVFP4 | off | C=1 | 72.0 | 72.0 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | Decode @24K | 217 | 217 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | Decode @24K | 146 | 146 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | Decode @24K | 73.1 | 73.1 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | C=1 | 75.5 | 75.5 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | Decode @24K | 75.8 | 75.8 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | Decode @24K | 75.9 | 75.9 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | C=1 | 233 | 233 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | C=4 long answers | 237 | 237 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | Decode @24K | 162 | 162 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | AWQ | off | Decode @24K | 81.8 | 81.8 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | C=1 | 82.1 | 82.1 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | C=1 long answers | 83.8 | 83.8 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=4 long answers | 755 | 755 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | C=1 | 83.9 | 83.9 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | C=4 long answers | 84.2 | 84.2 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | C=4 | 338 | 338 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=1 long answers | 85.3 | 85.3 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=1 | 85.3 | 85.3 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | C=1 | 172 | 172 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | Decode @24K | 88.0 | 88.0 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=1 long answers | 90.2 | 90.2 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=1 long answers | 271 | 271 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | C=4 long answers | 552 | 552 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | C=1 | 185 | 185 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | C=1 long answers | 93.2 | 93.3 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | C=1 | 93.3 | 93.3 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | C=4 | 189 | 189 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | C=4 long answers | 195 | 195 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | C=1 long answers | 199 | 199 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=4 | 500 | 500 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | Decode @24K | 100 | 100 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | C=1 | 101 | 101 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=4 | 306 | 306 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=4 long answers | 511 | 511 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | C=1 | 106 | 106 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | C=4 long answers | 322 | 322 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | C=1 | 118 | 118 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | Decode @24K | 118 | 118 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | Decode @24K | 122 | 122 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | C=1 | 375 | 375 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | C=1 | 125 | 125 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | C=1 | 126 | 126 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | Decode @24K | 255 | 255 |
| **×1.00** | [vLLM](engines/vllm.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off, KV 8 bits | C=8 | 257 | 257 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | C=1 | 265 | 265 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | C=1 | 267 | 267 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=1 | 134 | 134 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | C=1 long answers | 137 | 137 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | C=1 | 141 | 141 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | C=8 | 572 | 572 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | C=8 long answers | 436 | 436 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | C=1 | 150 | 150 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | C=1 | 303 | 303 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | Decode @24K | 153 | 153 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | Prefill 24K | 5,198 | 5,198 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=4 | 1,468 | 1,468 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | C=4 | 165 | 165 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | Decode @24K | 168 | 168 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | C=1 long answers | 172 | 172 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=4 | 179 | 179 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | off | Decode @24K | 181 | 181 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | Prefill 24K | 3,177 | 3,177 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | C=8 long answers | 456 | 456 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | C=1 | 234 | 234 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | C=4 | 485 | 485 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | off | C=8 | 245 | 245 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | Decode @24K | 255 | 255 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | Prefill 24K | 4,997 | 4,997 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | Decode @24K | 354 | 354 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | C=4 | 411 | 411 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | off | C=4 | 447 | 447 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | C=8 long answers | 448 | 448 |
| **×1.00** | [NInferno int8](engines/ninferno-int8.md) | [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | C=4 long answers | 588 | 588 |

## Engines

| Engine | Version |
|---|---|
| [NInferno](https://github.com/Brontir/NInferno) | `f48e9962` |
| [NInferno exact](https://github.com/Brontir/NInferno/blob/master/docs/cli.md) | `f48e9962` |
| [NInferno int8](https://github.com/Brontir/NInferno/blob/master/docs/cli.md) | `f48e9962` |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | `v1.1.0` |
| [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) | `b945c312` |
| [Ollama](https://github.com/ollama/ollama) | `0.40.18` |
| [vLLM](https://github.com/vllm-project/vllm) | `v0.34.0` |
| [SGLang](https://github.com/sgl-project/sglang) | `v0.5.23` |
| [ninfer-all](https://github.com/iamwavecut/ninfer-all) | `2026-11-27.3+2e43aad` |
| [NInfer](https://github.com/Neroued/ninfer) | `40dec5ff` |
