# Qwen3.5-4B: NInferno against other engines

[`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) · [all comparisons](../README.md) · [NInferno with this model](../../models/qwen3.5-4b.md)

Tokens per second; beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower). Inputs identical within a table ([rules](../README.md)).

| Against | Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---:|---:|---:|---:|---:|
| [NInferno exact](../engines/ninferno-exact.md) | off | ×3.27 (2.78–4.31) · 18/18 | ×1.18 (1.04–6.17) · 18/18 | ×1.19 (1.05–5.01) · 18/18 | ×1.10 (1.02–4.48) · 17/17 | ×1.08 (1.02–3.44) · 17/17 |
| [NInferno exact](../engines/ninferno-exact.md) | off, long answers | – | – | ×1.21 (1.09–5.04) · 9/9 | ×1.15 (1.06–4.54) · 9/9 | ×1.12 (1.04–3.52) · 9/9 |
| [NInferno exact](../engines/ninferno-exact.md) | mtp ×3 | ×3.31 (3.11–3.93) · 9/9 | ×1.16 (1.03–2.65) · 9/9 | ×1.15 (1.05–4.18) · 9/9 | ×1.66 (1.36–4.32) · 9/9 | ×1.59 (1.35–1.76) · 9/9 |
| [NInferno int8](../engines/ninferno-int8.md) | off | **×1.00** (0.99–1.00) · 5/18 | **×1.00** (0.99–1.00) · 5/18 | ×1.00 (0.99–1.00) · 7/18 | **×1.00** (1.00–1.00) · 3/16 | **×1.00** (0.99–1.00) · 8/16 |
| [NInferno int8](../engines/ninferno-int8.md) | off, long answers | – | – | ×1.00 (1.00–1.00) · 6/9 | **×1.00** (1.00–1.00) · 2/8 | **×1.00** (0.99–1.01) · 2/8 |
| [NInferno int8](../engines/ninferno-int8.md) | mtp ×3 | **×1.00** (0.99–1.00) · 0/9 | **×1.00** (1.00–1.00) · 0/9 | **×1.00** (1.00–1.00) · 1/9 | **×1.00** (0.99–1.01) · 2/8 | **×1.00** (0.98–1.01) · 3/8 |
| [llama.cpp](../engines/llama.cpp.md) | off | ×1.14 (0.36–1.25) · 8/9 | ×1.28 (1.10–1.55) · 9/9 | ×1.23 (1.11–1.30) · 9/9 | ×1.64 (1.28–1.93) · 9/9 | ×1.77 (1.34–2.58) · 9/9 |
| [llama.cpp](../engines/llama.cpp.md) | off, KV 4 bits | **×0.90** (0.84–1.10) · 1/4 | ×1.32 (1.21–1.40) · 4/4 | ×1.22 (1.17–1.28) · 4/4 | ×1.56 (1.41–1.82) · 4/4 | ×1.84 (1.57–2.47) · 4/4 |
| [llama.cpp](../engines/llama.cpp.md) | off, KV 8 bits | ×1.17 (1.10–1.27) · 4/4 | ×1.30 (1.19–1.32) · 4/4 | ×1.22 (1.17–1.27) · 4/4 | ×1.57 (1.41–1.84) · 4/4 | ×2.16 (1.93–2.52) · 4/4 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers | – | – | ×1.23 (1.11–1.30) · 9/9 | ×1.59 (1.25–1.86) · 9/9 | ×1.93 (1.30–2.52) · 9/9 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, KV 4 bits | – | – | ×1.22 (1.17–1.29) · 4/4 | ×1.56 (1.42–1.81) · 4/4 | ×1.67 (1.58–2.45) · 4/4 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, KV 8 bits | – | – | ×1.22 (1.17–1.28) · 4/4 | ×1.56 (1.42–1.84) · 4/4 | ×1.84 (1.57–2.75) · 4/4 |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3 | ×1.24 (0.38–1.51) · 8/9 | ×1.62 (0.77–1.78) · 8/9 | ×1.61 (1.40–1.80) · 9/9 | ×1.73 (1.22–2.43) · 9/9 | ×2.14 (0.59–3.08) · 8/9 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off | ×1.37 (0.98–1.88) · 8/9 | ×1.23 (1.10–1.43) · 9/9 | ×1.27 (1.11–1.46) · 9/9 | ×2.94 (1.85–3.71) · 9/9 | ×3.82 (2.40–5.20) · 9/9 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off, KV 4 bits | ×1.07 (0.91–1.37) · 2/4 | ×1.41 (1.26–1.61) · 4/4 | ×1.24 (1.19–1.29) · 4/4 | ×2.97 (2.19–3.09) · 4/4 | ×4.14 (3.00–4.52) · 4/4 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off, KV 8 bits | ×1.40 (1.20–1.58) · 4/4 | ×1.36 (1.21–1.79) · 4/4 | ×1.24 (1.19–1.31) · 4/4 | ×2.99 (2.20–3.10) · 4/4 | ×4.12 (2.99–4.59) · 4/4 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | mtp ×3 | ×2.20 (1.19–3.64) · 9/9 | ×1.93 (0.95–2.26) · 8/9 | ×2.16 (1.57–2.40) · 9/9 | – | – |
| [Ollama](../engines/ollama.md) | off | ×1.15 (0.38–1.27) · 8/9 | ×1.15 (1.10–1.28) · 9/9 | – | – | – |
| [Ollama](../engines/ollama.md) | off, KV 4 bits | **×0.91** (0.84–1.11) · 1/4 | ×1.33 (1.23–1.41) · 4/4 | – | – | – |
| [Ollama](../engines/ollama.md) | off, KV 8 bits | ×1.18 (1.11–1.28) · 4/4 | ×1.32 (1.21–1.35) · 4/4 | – | – | – |
| [Ollama](../engines/ollama.md) | off, long answers | – | – | ×1.23 (1.12–1.32) · 9/9 | ×2.64 (1.62–7.15) · 9/9 | ×3.41 (1.71–10.62) · 9/9 |
| [Ollama](../engines/ollama.md) | off, long answers, KV 4 bits | – | – | ×1.23 (1.18–1.28) · 4/4 | ×2.57 (1.91–5.00) · 4/4 | ×3.56 (2.86–6.69) · 4/4 |
| [Ollama](../engines/ollama.md) | off, long answers, KV 8 bits | – | – | ×1.24 (1.18–1.28) · 4/4 | ×2.59 (1.93–4.91) · 4/4 | ×3.57 (2.91–7.28) · 4/4 |
| [vLLM](../engines/vllm.md) | off | ×1.16 (1.06–3.77) · 8/8 | ×1.09 (1.00–1.75) · 8/8 | ×1.09 (1.00–1.23) · 8/8 | **×0.99** (0.94–1.18) · 4/8 | **×0.98** (0.62–1.15) · 1/8 |
| [vLLM](../engines/vllm.md) | off, KV 8 bits | ×1.33 (1.31–1.35) · 2/2 | ×1.07 (1.04–1.10) · 2/2 | ×1.09 (1.05–1.13) · 2/2 | ×1.03 (1.01–1.05) · 2/2 | ×1.04 (1.02–1.06) · 2/2 |
| [vLLM](../engines/vllm.md) | off, context 8192 | – | – | ×1.08 · 1/1 | – | – |
| [vLLM](../engines/vllm.md) | dflash ×7 | ×1.16 (1.06–1.24) · 7/7 | ×2.52 (1.75–3.59) · 7/7 | ×1.22 (1.14–1.28) · 7/7 | **×0.96** (0.90–1.13) · 2/7 | ×1.01 (0.90–1.25) · 4/7 |
| [SGLang](../engines/sglang.md) | off | ×1.13 (1.06–1.21) · 7/7 | ×1.06 (0.99–1.20) · 6/7 | ×1.06 (0.99–1.21) · 6/7 | **×0.99** (0.93–1.24) · 2/7 | **×0.98** (0.92–1.23) · 2/7 |
| [SGLang](../engines/sglang.md) | off, KV 8 bits | ×1.36 (1.36–1.36) · 2/2 | ×1.06 (1.03–1.08) · 2/2 | ×1.06 (1.03–1.09) · 2/2 | ×1.04 (1.03–1.05) · 2/2 | ×1.04 (1.02–1.06) · 2/2 |
| [SGLang](../engines/sglang.md) | dflash ×7 | ×1.12 (1.05–1.18) · 6/6 | ×1.27 (1.18–1.52) · 6/6 | ×1.28 (1.19–1.51) · 6/6 | ×1.33 (1.02–1.98) · 7/7 | ×1.75 (1.08–2.60) · 7/7 |

## [RTX 5090](../gpus/rtx5090.md)

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 22,039 | 7,884 ×2.80 | 21,942 ×1.00 | 20,866 ×1.06 | 20,700 ×1.06 |
| Decode @24K | 321 | 284 ×1.13 | 321 ×1.00 | 270 ×1.19 | 269 ×1.20 |
| C=1 | 372 | 311 ×1.19 | 371 ×1.00 | 303 ×1.23 | 308 ×1.21 |
| C=4 | 1,315 | 1,130 ×1.16 | 1,314 ×1.00 | 1,115 ×1.18 | 1,058 ×1.24 |
| C=8 | 2,048 | 1,806 ×1.13 | 2,048 **×1.00** | 1,775 ×1.15 | 1,661 ×1.23 |

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation dflash ×7 · KV 16 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 21,398 | 20,134 ×1.06 | 20,325 ×1.05 |
| Decode @24K | 664 | 185 ×3.59 | 438 ×1.52 |
| C=1 | 747 | 582 ×1.28 | 496 ×1.51 |
| C=4 | 1,684 | 1,862 **×0.90** | 1,270 ×1.33 |
| C=8 | 2,241 | 2,432 **×0.92** | 1,166 ×1.92 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 21,291 | 6,409 ×3.32 | 21,391 **×1.00** | 17,485 ×1.22 | 11,640 ×1.83 | 17,157 ×1.24 |
| Decode @24K | 354 | 298 ×1.19 | 354 **×1.00** | 276 ×1.28 | 248 ×1.43 | 276 ×1.28 |
| C=1 | 414 | 331 ×1.25 | 415 **×1.00** | 318 ×1.30 | 284 ×1.46 |  |
| C=1 long answers | 414 | 329 ×1.26 | 414 ×1.00 | 319 ×1.30 |  | 313 ×1.32 |
| C=4 | 1,468 | 1,187 ×1.24 | 1,468 **×1.00** | 759 ×1.93 | 396 ×3.71 |  |
| C=4 long answers | 1,463 | 1,176 ×1.24 | 1,464 **×1.00** | 787 ×1.86 |  | 205 ×7.15 |
| C=8 | 2,217 | 1,871 ×1.18 | 2,210 ×1.00 | 880 ×2.52 | 426 ×5.20 |  |
| C=8 long answers | 2,208 | 1,843 ×1.20 | 2,208 **×1.00** | 890 ×2.48 |  | 208 ×10.62 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 21,106 | 6,378 ×3.31 | 21,229 **×0.99** | 14,412 ×1.46 | 6,808 ×3.10 |
| Decode @24K | 718 | 617 ×1.16 | 719 **×1.00** | 404 ×1.78 | 317 ×2.26 |
| C=1 | 785 | 647 ×1.21 | 786 **×1.00** | 436 ×1.80 | 327 ×2.40 |
| C=4 | 2,287 | 1,360 ×1.68 | 2,290 **×1.00** | 940 ×2.43 |  |
| C=8 | 2,901 | 1,826 ×1.59 | 2,864 ×1.01 | 941 ×3.08 |  |

## [RTX 5070 Ti](../gpus/rtx5070ti.md)

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 10,942 | 3,686 ×2.97 | 10,955 **×1.00** | 9,310 ×1.18 | 9,189 ×1.19 |
| Decode @24K | 181 | 161 ×1.12 | 181 **×1.00** | 165 ×1.10 | 170 ×1.07 |
| C=1 | 213 | 182 ×1.17 | 213 ×1.00 | 190 ×1.12 | 199 ×1.07 |
| C=4 | 698 | 651 ×1.07 | 697 ×1.00 | 713 **×0.98** | 712 **×0.98** |
| C=8 | 1,082 | 1,025 ×1.06 | 1,084 **×1.00** | 1,116 **×0.97** | 1,123 **×0.96** |

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation off · KV 8 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 11,772 | 8,979 ×1.31 | 8,681 ×1.36 |
| Decode @24K | 197 | 179 ×1.10 | 182 ×1.08 |
| C=1 | 216 | 191 ×1.13 | 198 ×1.09 |
| C=4 | 726 | 720 ×1.01 | 707 ×1.03 |
| C=8 | 1,154 | 1,130 ×1.02 | 1,135 ×1.02 |

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation dflash ×7 · KV 16 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 10,623 | 8,995 ×1.18 | 8,992 ×1.18 |
| Decode @24K | 377 | 150 ×2.52 | 302 ×1.25 |
| C=1 | 418 | 365 ×1.14 | 342 ×1.22 |
| C=4 | 971 | 1,079 **×0.90** | 900 ×1.08 |
| C=8 | 1,275 | 1,334 **×0.96** | 951 ×1.34 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 10,743 | 2,977 ×3.61 | 10,794 **×1.00** | 9,373 ×1.15 | 7,254 ×1.48 | 9,289 ×1.16 |
| Decode @24K | 205 | 176 ×1.16 | 205 **×1.00** | 170 ×1.21 | 168 ×1.22 | 168 ×1.22 |
| C=1 | 247 | 202 ×1.22 | 247 ×1.00 | 201 ×1.23 | 195 ×1.27 |  |
| C=1 long answers | 247 | 201 ×1.23 | 247 ×1.00 | 200 ×1.23 |  | 197 ×1.25 |
| C=4 | 865 | 717 ×1.21 | 866 **×1.00** | 519 ×1.67 | 295 ×2.94 |  |
| C=4 long answers | 864 | 710 ×1.22 | 864 **×1.00** | 546 ×1.58 |  | 185 ×4.66 |
| C=8 | 1,246 | 1,103 ×1.13 | 1,246 **×1.00** | 616 ×2.02 | 309 ×4.03 |  |
| C=8 long answers | 1,244 | 1,083 ×1.15 | 1,239 ×1.00 | 639 ×1.95 |  | 187 ×6.66 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 11,585 | 9,538 ×1.21 | 7,601 ×1.52 | 9,478 ×1.22 |
| Decode @24K | 226 | 171 ×1.32 | 166 ×1.36 | 168 ×1.35 |
| C=1 | 251 | 197 ×1.27 | 195 ×1.29 |  |
| C=1 long answers | 250 | 195 ×1.28 |  | 195 ×1.28 |
| C=4 | 912 | 547 ×1.67 | 294 ×3.10 |  |
| C=4 long answers | 909 | 550 ×1.65 |  | 185 ×4.91 |
| C=8 | 1,338 | 634 ×2.11 | 326 ×4.10 |  |
| C=8 long answers | 1,335 | 634 ×2.10 |  | 183 ×7.28 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 10,654 | 9,673 ×1.10 | 7,757 ×1.37 | 9,619 ×1.11 |
| Decode @24K | 237 | 169 ×1.40 | 168 ×1.41 | 168 ×1.41 |
| C=1 | 250 | 196 ×1.28 | 194 ×1.29 |  |
| C=1 long answers | 250 | 194 ×1.29 |  | 194 ×1.28 |
| C=4 | 911 | 551 ×1.65 | 295 ×3.09 |  |
| C=4 long answers | 909 | 545 ×1.67 |  | 182 ×5.00 |
| C=8 | 1,343 | 771 ×1.74 | 323 ×4.16 |  |
| C=8 long answers | 1,338 | 766 ×1.75 |  | 200 ×6.69 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 10,690 | 2,963 ×3.61 | 10,720 **×1.00** | 8,276 ×1.29 | 4,868 ×2.20 |
| Decode @24K | 425 | 373 ×1.14 | 426 **×1.00** | 256 ×1.66 | 216 ×1.97 |
| C=1 | 473 | 405 ×1.17 | 473 **×1.00** | 294 ×1.61 | 222 ×2.13 |
| C=4 | 1,297 | 716 ×1.81 | 1,298 **×1.00** | 690 ×1.88 |  |
| C=8 | 1,739 | 986 ×1.76 | 1,721 ×1.01 | 845 ×2.06 |  |

## [RTX 4090](../gpus/rtx4090.md)

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 17,218 | 6,192 ×2.78 | 17,176 ×1.00 | 15,051 ×1.14 | 15,690 ×1.10 |
| Decode @24K | 199 | 180 ×1.10 | 199 **×1.00** | 184 ×1.08 | 187 ×1.06 |
| C=1 | 233 | 200 ×1.17 | 233 **×1.00** | 213 ×1.09 | 219 ×1.06 |
| C=4 | 758 | 700 ×1.08 | 758 **×1.00** | 754 ×1.00 | 733 ×1.03 |
| C=8 | 1,161 | 1,085 ×1.07 | 1,164 **×1.00** | 1,173 **×0.99** | 1,125 ×1.03 |

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation dflash ×7 · KV 16 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 16,684 | 14,746 ×1.13 | 15,366 ×1.09 |
| Decode @24K | 427 | 156 ×2.74 | 319 ×1.34 |
| C=1 | 475 | 390 ×1.22 | 354 ×1.34 |
| C=4 | 1,140 | 1,181 **×0.96** | 776 ×1.47 |
| C=8 | 1,590 | 1,576 ×1.01 | 910 ×1.75 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 17,426 | 5,262 ×3.31 | 17,374 ×1.00 | 13,942 ×1.25 | 9,247 ×1.88 | 13,681 ×1.27 |
| Decode @24K | 226 | 197 ×1.14 | 226 ×1.00 | 185 ×1.22 | 175 ×1.29 | 185 ×1.22 |
| C=1 | 271 | 224 ×1.21 | 271 ×1.00 | 215 ×1.26 | 204 ×1.33 |  |
| C=1 long answers | 271 | 224 ×1.21 | 271 **×1.00** | 214 ×1.27 |  | 213 ×1.27 |
| C=4 | 894 | 783 ×1.14 | 894 **×1.00** | 532 ×1.68 | 320 ×2.79 |  |
| C=4 long answers | 894 | 777 ×1.15 | 893 ×1.00 | 535 ×1.67 |  | 204 ×4.38 |
| C=8 | 1,334 | 1,203 ×1.11 | 1,334 **×1.00** | 684 ×1.95 | 349 ×3.82 |  |
| C=8 long answers | 1,331 | 1,190 ×1.12 | 1,323 ×1.01 | 691 ×1.93 |  | 203 ×6.56 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 17,164 | 5,225 ×3.29 | 17,169 **×1.00** | 11,391 ×1.51 | 4,710 ×3.64 |
| Decode @24K | 454 | 426 ×1.07 | 457 **×1.00** | 261 ×1.74 | 227 ×2.00 |
| C=1 | 514 | 448 ×1.15 | 514 **×1.00** | 294 ×1.75 | 233 ×2.21 |
| C=4 | 1,434 | 1,021 ×1.40 | 1,426 ×1.01 | 665 ×2.16 |  |
| C=8 | 1,919 | 1,396 ×1.38 | 1,906 ×1.01 | 788 ×2.43 |  |

## [RTX 4070 Ti](../gpus/rtx4070ti.md)

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 9,077 | 3,169 ×2.86 | 9,094 **×1.00** | 7,361 ×1.23 | 7,479 ×1.21 |
| Decode @24K | 107 | 99.6 ×1.07 | 107 ×1.00 | 104 ×1.03 | 105 ×1.02 |
| C=1 | 127 | 116 ×1.10 | 127 ×1.00 | 122 ×1.04 | 126 ×1.01 |
| C=4 | 431 | 411 ×1.05 | 431 ×1.00 | 430 ×1.00 | 432 **×1.00** |
| C=8 | 662 | 631 ×1.05 | 662 ×1.00 | 666 **×0.99** | 665 **×1.00** |

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation off · KV 8 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 9,659 | 7,178 ×1.35 | 7,124 ×1.36 |
| Decode @24K | 117 | 113 ×1.04 | 114 ×1.03 |
| C=1 | 129 | 122 ×1.05 | 125 ×1.03 |
| C=4 | 453 | 432 ×1.05 | 432 ×1.05 |
| C=8 | 711 | 671 ×1.06 | 670 ×1.06 |

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation dflash ×7 · KV 16 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 8,825 | 7,121 ×1.24 |  |
| Decode @24K | 234 | 114 ×2.05 |  |
| C=1 | 278 | 221 ×1.26 |  |
| C=4 | 744 | 661 ×1.13 | 376 ×1.98 |
| C=8 | 1,002 | 799 ×1.25 | 385 ×2.60 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 9,086 | 2,755 ×3.30 | 9,106 **×1.00** | 7,532 ×1.21 | 5,958 ×1.53 | 7,481 ×1.21 |
| Decode @24K | 122 | 110 ×1.11 | 122 **×1.00** | 109 ×1.13 | 108 ×1.14 | 108 ×1.13 |
| C=1 | 150 | 131 ×1.14 | 150 **×1.00** | 131 ×1.15 | 127 ×1.18 |  |
| C=1 long answers | 150 | 131 ×1.15 | 150 ×1.00 | 129 ×1.16 |  | 129 ×1.16 |
| C=4 | 500 | 456 ×1.10 | 500 **×1.00** | 359 ×1.39 | 243 ×2.06 |  |
| C=4 long answers | 500 | 453 ×1.10 | 500 ×1.00 | 366 ×1.36 |  | 189 ×2.64 |
| C=8 | 742 | 696 ×1.07 | 741 ×1.00 | 495 ×1.50 | 272 ×2.73 |  |
| C=8 long answers | 739 | 686 ×1.08 | 741 **×1.00** | 428 ×1.72 |  | 217 ×3.41 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 9,698 | 7,664 ×1.27 | 6,125 ×1.58 | 7,576 ×1.28 |
| Decode @24K | 136 | 114 ×1.19 | 113 ×1.21 | 112 ×1.21 |
| C=1 | 152 | 130 ×1.18 | 128 ×1.19 |  |
| C=1 long answers | 152 | 129 ×1.18 |  | 128 ×1.19 |
| C=4 | 530 | 361 ×1.47 | 241 ×2.20 |  |
| C=4 long answers | 529 | 362 ×1.46 |  | 187 ×2.83 |
| C=8 | 813 | 368 ×2.21 | 272 ×2.99 |  |
| C=8 long answers | 808 | 513 ×1.57 |  | 202 ×4.00 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 7,430 | 7,753 **×0.96** | 6,278 ×1.18 | 7,682 **×0.97** |
| Decode @24K | 143 | 115 ×1.25 | 114 ×1.26 | 113 ×1.26 |
| C=1 | 152 | 129 ×1.18 | 128 ×1.19 |  |
| C=1 long answers | 152 | 128 ×1.19 |  | 128 ×1.19 |
| C=4 | 529 | 362 ×1.46 | 242 ×2.19 |  |
| C=4 long answers | 529 | 362 ×1.46 |  | 187 ×2.82 |
| C=8 | 813 | 420 ×1.94 | 271 ×3.00 |  |
| C=8 long answers | 810 | 510 ×1.59 |  | 216 ×3.75 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 8,983 | 2,746 ×3.27 | 9,002 **×1.00** | 6,752 ×1.33 | 3,963 ×2.27 |
| Decode @24K | 255 | 234 ×1.09 | 255 **×1.00** | 157 ×1.62 | 158 ×1.62 |
| C=1 | 287 | 263 ×1.09 | 287 **×1.00** | 189 ×1.51 | 166 ×1.73 |
| C=4 | 833 | 601 ×1.39 | 831 ×1.00 | 480 ×1.73 |  |
| C=8 | 1,205 | 856 ×1.41 | 1,208 **×1.00** | 639 ×1.88 |  |

## [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md)

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 5,104 | 1,830 ×2.79 | 5,093 ×1.00 | 4,272 ×1.19 | 4,293 ×1.19 |
| Decode @24K | 62.6 | 60.0 ×1.04 | 62.6 ×1.00 | 62.5 ×1.00 | 62.9 **×0.99** |
| C=1 | 74.8 | 71.2 ×1.05 | 74.8 ×1.00 | 74.5 ×1.00 | 75.7 **×0.99** |
| C=4 | 259 | 253 ×1.02 | 259 ×1.00 | 265 **×0.98** | 266 **×0.98** |
| C=8 | 398 | 390 ×1.02 | 398 ×1.00 | 408 **×0.97** | 409 **×0.97** |

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation dflash ×7 · KV 16 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 4,970 | 4,136 ×1.20 | 4,208 ×1.18 |
| Decode @24K | 146 | 83.7 ×1.75 | 113 ×1.30 |
| C=1 | 170 | 135 ×1.25 | 128 ×1.33 |
| C=4 | 444 | 393 ×1.13 | 362 ×1.23 |
| C=8 | 632 | 524 ×1.21 | 410 ×1.54 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 5,078 | 1,628 ×3.12 | 5,093 **×1.00** | 4,468 ×1.14 | 3,711 ×1.37 | 4,431 ×1.15 |
| Decode @24K | 73.1 | 68.3 ×1.07 | 73.1 **×1.00** | 66.6 ×1.10 | 66.7 ×1.10 | 66.7 ×1.10 |
| C=1 | 90.2 | 83.1 ×1.09 | 90.2 ×1.00 | 81.2 ×1.11 | 81.1 ×1.11 |  |
| C=1 long answers | 90.2 | 82.9 ×1.09 | 90.2 **×1.00** | 80.9 ×1.11 |  | 80.6 ×1.12 |
| C=4 | 306 | 289 ×1.06 | 306 **×1.00** | 239 ×1.28 | 165 ×1.85 |  |
| C=4 long answers | 306 | 286 ×1.07 | 306 **×1.00** | 244 ×1.25 |  | 152 ×2.01 |
| C=8 | 449 | 435 ×1.03 | 448 ×1.00 | 336 ×1.34 | 187 ×2.40 |  |
| C=8 long answers | 448 | 431 ×1.04 | 448 **×1.00** | 344 ×1.30 |  | 180 ×2.49 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 5,041 | 1,622 ×3.11 | 5,047 **×1.00** | 4,077 ×1.24 | 2,590 ×1.95 |
| Decode @24K | 152 | 148 ×1.03 | 153 **×1.00** | 98.9 ×1.54 | 108 ×1.42 |
| C=1 | 177 | 168 ×1.05 | 177 ×1.00 | 125 ×1.42 | 113 ×1.57 |
| C=4 | 512 | 376 ×1.36 | 514 **×1.00** | 325 ×1.58 |  |
| C=8 | 728 | 537 ×1.35 | 736 **×0.99** | 325 ×2.24 |  |

## [RTX 3090](../gpus/rtx3090.md)

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 8,044 | 2,683 ×3.00 | 8,045 **×1.00** | 7,119 ×1.13 | 7,238 ×1.11 |
| Decode @24K | 178 | 141 ×1.26 | 178 ×1.00 | 160 ×1.11 | 166 ×1.08 |
| C=1 | 207 | 174 ×1.19 | 207 ×1.00 | 186 ×1.11 | 193 ×1.07 |
| C=4 | 668 | 612 ×1.09 | 669 **×1.00** | 665 ×1.00 | 677 **×0.99** |
| C=8 | 1,017 | 939 ×1.08 | 1,015 ×1.00 | 1,029 **×0.99** | 1,037 **×0.98** |

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation dflash ×7 · KV 16 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 7,826 | 6,975 ×1.12 | 7,098 ×1.10 |
| Decode @24K | 345 | 118 ×2.92 | 282 ×1.22 |
| C=1 | 400 | 343 ×1.17 | 326 ×1.23 |
| C=4 | 868 | 921 **×0.94** | 851 ×1.02 |
| C=8 | 1,050 | 1,164 **×0.90** | 977 ×1.08 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 7,826 | 2,266 ×3.45 | 7,918 **×0.99** | 7,344 ×1.07 | 5,788 ×1.35 | 7,301 ×1.07 |
| Decode @24K | 196 | 153 ×1.28 | 197 **×1.00** | 126 ×1.55 | 155 ×1.27 | 160 ×1.23 |
| C=1 | 232 | 193 ×1.20 | 232 **×1.00** | 183 ×1.27 | 178 ×1.30 |  |
| C=1 long answers | 232 | 192 ×1.21 | 232 ×1.00 | 186 ×1.25 |  | 182 ×1.28 |
| C=4 | 757 | 669 ×1.13 | 758 **×1.00** | 467 ×1.62 | 239 ×3.17 |  |
| C=4 long answers | 755 | 660 ×1.14 | 755 **×1.00** | 474 ×1.59 |  | 220 ×3.43 |
| C=8 | 1,116 | 1,014 ×1.10 | 1,123 **×0.99** | 629 ×1.77 | 257 ×4.34 |  |
| C=8 long answers | 1,115 | 997 ×1.12 | 1,116 **×1.00** | 536 ×2.08 |  | 211 ×5.28 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 7,818 | 2,244 ×3.48 | 7,843 **×1.00** | 6,621 ×1.18 | 3,852 ×2.03 |
| Decode @24K | 394 | 322 ×1.22 | 394 **×1.00** | 230 ×1.71 | 188 ×2.10 |
| C=1 | 422 | 376 ×1.12 | 422 ×1.00 | 260 ×1.62 | 186 ×2.26 |
| C=4 | 983 | 650 ×1.51 | 987 **×1.00** | 624 ×1.58 |  |
| C=8 | 1,364 | 912 ×1.50 | 1,369 **×1.00** | 637 ×2.14 |  |

## [RTX 3060](../gpus/rtx3060.md)

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 2,977 | 958 ×3.11 | 2,972 ×1.00 | 2,579 ×1.15 | 2,626 ×1.13 |
| Decode @24K | 75.9 | 60.8 ×1.25 | 75.9 **×1.00** | 71.0 ×1.07 | 75.1 ×1.01 |
| C=1 | 89.9 | 81.8 ×1.10 | 89.9 ×1.00 | 85.3 ×1.05 | 89.7 ×1.00 |
| C=4 | 295 | 284 ×1.04 | 295 ×1.00 | 306 **×0.96** | 316 **×0.93** |
| C=8 | 447 | 433 ×1.03 | 447 ×1.00 | 471 **×0.95** | 485 **×0.92** |

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation dflash ×7 · KV 16 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 2,914 | 2,514 ×1.16 | 2,580 ×1.13 |
| Decode @24K | 151 | 74.8 ×2.02 | 128 ×1.18 |
| C=1 | 181 | 151 ×1.20 | 152 ×1.19 |
| C=4 | 387 | 395 **×0.98** | 264 ×1.47 |
| C=8 | 521 | 469 ×1.11 | 270 ×1.93 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 3,112 | 814 ×3.82 | 3,120 **×1.00** | 2,923 ×1.06 | 2,561 ×1.22 | 2,903 ×1.07 |
| Decode @24K | 84.8 | 67.8 ×1.25 | 84.9 **×1.00** | 56.6 ×1.50 | 74.8 ×1.13 | 75.0 ×1.13 |
| C=1 | 103 | 94.6 ×1.08 | 103 **×1.00** | 88.8 ×1.16 | 88.0 ×1.17 |  |
| C=1 long answers | 103 | 94.1 ×1.09 | 103 ×1.00 | 89.2 ×1.15 |  | 88.4 ×1.16 |
| C=4 | 339 | 323 ×1.05 | 339 **×1.00** | 250 ×1.35 | 124 ×2.73 |  |
| C=4 long answers | 338 | 317 ×1.06 | 338 **×1.00** | 256 ×1.32 |  | 155 ×2.18 |
| C=8 | 508 | 481 ×1.06 | 508 ×1.00 | 340 ×1.50 | 134 ×3.80 |  |
| C=8 long answers | 504 | 470 ×1.07 | 506 **×1.00** | 290 ×1.74 |  | 153 ×3.30 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,293 | 2,927 ×1.13 | 2,595 ×1.27 | 2,909 ×1.13 |
| Decode @24K | 93.6 | 72.6 ×1.29 | 69.2 ×1.35 | 71.7 ×1.30 |
| C=1 | 104 | 89.0 ×1.17 | 87.6 ×1.19 |  |
| C=1 long answers | 104 | 89.1 ×1.17 |  | 88.1 ×1.18 |
| C=4 | 359 | 254 ×1.41 | 124 ×2.89 |  |
| C=4 long answers | 357 | 253 ×1.42 |  | 152 ×2.35 |
| C=8 | 551 | 286 ×1.93 | 133 ×4.13 |  |
| C=8 long answers | 549 | 350 ×1.57 |  | 175 ×3.14 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,487 | 2,940 **×0.85** | 2,617 **×0.95** | 2,932 **×0.85** |
| Decode @24K | 98.5 | 71.1 ×1.39 | 70.2 ×1.40 | 70.2 ×1.40 |
| C=1 | 104 | 88.9 ×1.17 | 87.3 ×1.19 |  |
| C=1 long answers | 104 | 88.7 ×1.17 |  | 88.1 ×1.18 |
| C=4 | 357 | 254 ×1.41 | 124 ×2.87 |  |
| C=4 long answers | 356 | 252 ×1.42 |  | 154 ×2.31 |
| C=8 | 551 | 352 ×1.57 | 134 ×4.13 |  |
| C=8 long answers | 548 | 347 ×1.58 |  | 163 ×3.36 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 3,085 | 813 ×3.79 | 3,106 **×0.99** | 2,660 ×1.16 | 1,964 ×1.57 |
| Decode @24K | 172 | 143 ×1.21 | 173 **×1.00** | 136 ×1.27 | 89.3 ×1.93 |
| C=1 | 195 | 185 ×1.05 | 196 **×1.00** | 140 ×1.40 | 89.1 ×2.19 |
| C=4 | 431 | 259 ×1.66 | 433 **×0.99** | 352 ×1.22 |  |
| C=8 | 609 | 361 ×1.69 | 625 **×0.98** | 359 ×1.70 |  |

## [RTX 2080 Ti](../gpus/rtx2080ti.md)

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,852 | 662 ×4.31 | 2,857 **×1.00** | 756 ×3.77 |
| Decode @24K | 109 | 46.0 ×2.37 | 109 **×1.00** | 62.5 ×1.75 |
| C=1 | 134 | 54.2 ×2.47 | 134 **×1.00** | 123 ×1.09 |
| C=4 | 411 | 201 ×2.04 | 411 **×1.00** | 436 **×0.94** |
| C=8 | 402 | 317 ×1.27 | 402 **×1.00** | 653 **×0.62** |

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 133 | 123 ×1.08 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 3,459 | 1,068 ×3.24 | 3,502 **×0.99** | 3,270 ×1.06 | 2,931 ×1.18 | 3,267 ×1.06 |
| Decode @24K | 119 | 80.8 ×1.47 | 120 **×0.99** | 82.6 ×1.44 | 89.9 ×1.32 | 106 ×1.12 |
| C=1 | 150 | 111 ×1.35 | 151 **×0.99** | 121 ×1.23 | 116 ×1.29 |  |
| C=1 long answers | 150 | 110 ×1.36 | 150 **×1.00** | 122 ×1.23 |  | 121 ×1.23 |
| C=4 | 485 | 387 ×1.25 | 488 **×1.00** | 275 ×1.77 | 162 ×2.99 |  |
| C=4 long answers | 484 | 383 ×1.26 | 485 **×1.00** | 273 ×1.77 |  | 275 ×1.76 |
| C=8 | 719 | 589 ×1.22 | 726 **×0.99** | 279 ×2.58 | 168 ×4.27 |  |
| C=8 long answers | 711 | 576 ×1.23 | 721 **×0.99** | 282 ×2.52 |  | 276 ×2.57 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,683 | 3,345 ×1.10 | 3,079 ×1.20 | 3,319 ×1.11 |
| Decode @24K | 134 | 103 ×1.31 | 75.0 ×1.79 | 101 ×1.33 |
| C=1 | 154 | 121 ×1.27 | 118 ×1.31 |  |
| C=1 long answers | 153 | 121 ×1.26 |  | 120 ×1.28 |
| C=4 | 513 | 278 ×1.84 | 166 ×3.09 |  |
| C=4 long answers | 511 | 278 ×1.84 |  | 264 ×1.93 |
| C=8 | 782 | 311 ×2.52 | 170 ×4.59 |  |
| C=8 long answers | 773 | 282 ×2.75 |  | 266 ×2.91 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,842 | 3,382 **×0.84** | 3,132 **×0.91** | 3,381 **×0.84** |
| Decode @24K | 123 | 102 ×1.21 | 76.7 ×1.61 | 100 ×1.23 |
| C=1 | 151 | 120 ×1.26 | 117 ×1.29 |  |
| C=1 long answers | 151 | 120 ×1.26 |  | 119 ×1.27 |
| C=4 | 506 | 278 ×1.82 | 165 ×3.07 |  |
| C=4 long answers | 504 | 278 ×1.81 |  | 263 ×1.91 |
| C=8 | 767 | 311 ×2.47 | 170 ×4.52 |  |
| C=8 long answers | 760 | 310 ×2.45 |  | 265 ×2.86 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 3,456 | 1,062 ×3.26 | 3,467 **×1.00** | 2,936 ×1.18 | 1,335 ×2.59 |
| Decode @24K | 210 | 172 ×1.23 | 211 **×1.00** | 142 ×1.48 | 123 ×1.71 |
| C=1 | 273 | 220 ×1.24 | 274 **×1.00** | 158 ×1.73 | 126 ×2.16 |
| C=4 | 632 | 307 ×2.06 | 638 **×0.99** | 334 ×1.90 |  |
| C=8 | 788 | 457 ×1.73 | 792 **×1.00** | 354 ×2.22 |  |

## [Quadro GV100](../gpus/quadro-gv100.md)

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,555 | 403 ×3.86 | 1,560 **×1.00** |
| Decode @24K | 117 | 20.9 ×5.60 | 117 ×1.00 |
| C=1 | 132 | 29.4 ×4.48 | 132 ×1.00 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 1,546 | 383 ×4.04 | 1,553 **×1.00** | 4,350 **×0.36** | 1,579 **×0.98** | 4,077 **×0.38** |
| Decode @24K | 120 | 19.5 ×6.17 | 120 **×1.00** | 83.3 ×1.44 | 97.8 ×1.23 | 105 ×1.15 |
| C=1 | 134 | 26.8 ×5.01 | 134 **×1.00** | 119 ×1.13 | 116 ×1.15 |  |
| C=1 long answers | 134 | 26.6 ×5.04 | 134 ×1.00 | 120 ×1.11 |  | 118 ×1.13 |
| C=4 | 453 | 101 ×4.48 |  | 277 ×1.64 | 154 ×2.94 |  |
| C=4 long answers | 452 | 99.7 ×4.54 |  | 280 ×1.61 |  | 279 ×1.62 |
| C=8 | 558 | 162 ×3.44 |  | 324 ×1.72 | 163 ×3.42 |  |
| C=8 long answers | 556 | 158 ×3.52 |  | 329 ×1.69 |  | 326 ×1.71 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,499 | 381 ×3.93 | 1,506 **×1.00** | 3,964 **×0.38** | 1,258 ×1.19 |
| Decode @24K | 111 | 41.9 ×2.65 | 111 **×1.00** | 144 **×0.77** | 117 **×0.95** |
| C=1 | 236 | 56.5 ×4.18 | 236 **×1.00** | 162 ×1.46 | 134 ×1.77 |
| C=4 | 423 | 97.8 ×4.32 |  | 339 ×1.25 |  |
| C=8 | 246 | 155 ×1.59 |  | 415 **×0.59** |  |

<sub>Measured 2026-11-27 – 2026-11-30 · [methodology](../../methodology.md)</sub>
