# Qwen3-8B: NInferno against other engines

[`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B) · [all comparisons](../README.md) · [NInferno with this model](../../models/qwen3-8b.md)

Tokens per second; beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower). Inputs identical within a table ([rules](../README.md)).

| Against | Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---:|---:|---:|---:|---:|
| [NInferno exact](../engines/ninferno-exact.md) | off | ×2.34 (1.36–7.20) · 23/23 | ×4.05 (1.54–15.66) · 23/23 | ×1.10 (1.01–5.67) · 23/23 | ×1.21 (1.03–2.55) · 23/23 | ×1.31 (1.06–1.81) · 23/23 |
| [NInferno exact](../engines/ninferno-exact.md) | off, long answers | – | – | ×1.16 (1.05–1.33) · 8/8 | ×1.31 (1.09–1.57) · 8/8 | ×1.45 (1.14–1.86) · 8/8 |
| [llama.cpp](../engines/llama.cpp.md) | off | ×1.03 (0.77–1.19) · 6/9 | ×1.05 (0.86–1.14) · 7/9 | ×1.07 (1.03–1.10) · 9/9 | ×1.14 (1.04–1.42) · 9/9 | ×1.32 (1.07–1.61) · 6/6 |
| [llama.cpp](../engines/llama.cpp.md) | off, KV 8 bits | **×0.96** (0.89–1.03) · 2/4 | ×1.26 (1.01–1.44) · 4/4 | ×1.09 (1.05–1.11) · 4/4 | ×1.15 (1.10–1.42) · 4/4 | ×1.51 (1.46–2.33) · 4/4 |
| [llama.cpp](../engines/llama.cpp.md) | off, context 2048 | – | – | – | – | ×1.41 (1.36–2.27) · 3/3 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers | – | – | ×1.07 (1.03–1.10) · 9/9 | ×1.14 (1.03–1.37) · 9/9 | ×1.36 (1.07–1.62) · 6/6 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, KV 8 bits | – | – | ×1.09 (1.06–1.11) · 4/4 | ×1.16 (1.09–1.41) · 4/4 | ×1.50 (1.46–2.10) · 4/4 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, context 2048 | – | – | – | – | ×1.41 (1.04–2.04) · 3/3 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off | ×1.14 (0.97–3.00) · 8/9 | ×1.07 (0.96–1.20) · 8/9 | ×1.09 (1.03–1.17) · 9/9 | ×1.66 (1.17–1.96) · 9/9 | ×1.99 (1.44–2.38) · 6/6 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off, KV 8 bits | ×1.01 (0.84–1.10) · 2/4 | ×1.13 (1.07–1.42) · 4/4 | ×1.11 (1.07–1.13) · 4/4 | ×1.72 (1.31–1.82) · 4/4 | ×2.30 (1.56–2.42) · 4/4 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off, context 2048 | – | – | – | – | ×2.31 (1.48–2.36) · 3/3 |
| [Ollama](../engines/ollama.md) | off | ×1.04 (0.81–1.19) · 5/9 | ×1.03 (0.86–1.10) · 7/9 | – | – | – |
| [Ollama](../engines/ollama.md) | off, KV 8 bits | **×0.98** (0.89–1.05) · 2/4 | ×1.26 (1.00–1.41) · 3/4 | – | – | – |
| [Ollama](../engines/ollama.md) | off, long answers | – | – | ×1.08 (1.03–1.11) · 9/9 | ×1.79 (1.17–3.62) · 9/9 | ×3.23 (1.17–5.20) · 6/6 |
| [Ollama](../engines/ollama.md) | off, long answers, KV 8 bits | – | – | ×1.09 (1.06–1.11) · 4/4 | ×1.73 (1.53–2.53) · 4/4 | ×2.53 (2.41–3.64) · 3/3 |
| [vLLM](../engines/vllm.md) | off | ×1.02 (0.50–1.15) · 4/8 | ×1.07 (1.01–1.16) · 8/8 | ×1.11 (1.01–1.20) · 8/8 | ×1.00 (0.96–1.06) · 7/13 | **×0.98** (0.58–1.03) · 4/13 |
| [vLLM](../engines/vllm.md) | off, KV 8 bits | ×1.12 (0.49–1.22) · 2/3 | ×1.04 (1.03–1.04) · 3/3 | ×1.07 (1.06–1.09) · 3/3 | ×1.01 (1.00–1.01) · 2/3 | **×0.97** (0.96–0.99) · 0/3 |
| [vLLM](../engines/vllm.md) | off, context 2048 | – | – | ×1.06 (1.00–1.10) · 5/6 | – | – |
| [vLLM](../engines/vllm.md) | off, context 8192 | – | – | ×1.07 (1.00–1.10) · 5/5 | – | – |
| [SGLang](../engines/sglang.md) | off | ×1.03 (0.44–1.17) · 7/12 | ×1.02 (0.98–1.41) · 11/12 | ×1.04 (0.98–1.55) · 11/12 | **×0.99** (0.91–1.26) · 5/14 | **×0.97** (0.90–1.23) · 4/14 |
| [SGLang](../engines/sglang.md) | off, KV 8 bits | ×1.15 (0.58–1.23) · 2/3 | ×1.07 (1.01–1.07) · 3/3 | ×1.08 (1.03–1.10) · 3/3 | ×1.00 (0.96–1.05) · 2/4 | **×1.00** (0.95–1.03) · 2/4 |
| [SGLang](../engines/sglang.md) | off, context 2048 | – | – | ×1.02 (0.99–1.07) · 5/6 | **×0.97** (0.96–0.98) · 0/2 | **×0.96** (0.95–0.97) · 0/2 |
| [SGLang](../engines/sglang.md) | off, context 8192 | – | – | ×1.02 (0.99–1.07) · 5/6 | – | – |

## [RTX 5090](../gpus/rtx5090.md)

**AWQ** ([`Qwen/Qwen3-8B-AWQ`](https://huggingface.co/Qwen/Qwen3-8B-AWQ)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 9,472 | 4,401 ×2.15 | 9,542 **×0.99** | 9,042 ×1.05 |
| Decode @24K | 177 | 27.1 ×6.53 | 153 ×1.16 | 159 ×1.11 |
| C=1 | 271 | 242 ×1.12 | 225 ×1.20 | 233 ×1.16 |
| C=4 | 942 | 689 ×1.37 | 891 ×1.06 | 881 ×1.07 |
| C=8 | 1,492 | 917 ×1.63 | 1,454 ×1.03 | 1,435 ×1.04 |

**FP8** ([`Qwen/Qwen3-8B-FP8`](https://huggingface.co/Qwen/Qwen3-8B-FP8)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 7,255 | 4,564 ×1.59 | 14,494 **×0.50** | 12,595 **×0.58** |
| Decode @24K | 130 | 25.9 ×5.04 | 117 ×1.11 | 114 ×1.14 |
| C=1 | 179 | 168 ×1.06 | 154 ×1.16 | 148 ×1.21 |
| C=4 | 647 | 521 ×1.24 | 621 ×1.04 | 584 ×1.11 |
| C=8 | 1,033 | 728 ×1.42 | 1,021 ×1.01 | 964 ×1.07 |

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 9,277 | 3,748 ×2.48 | 8,101 ×1.15 | 6,714 ×1.38 | 8,152 ×1.14 |
| Decode @24K | 177 | 26.9 ×6.60 | 161 ×1.10 | 154 ×1.15 | 161 ×1.10 |
| C=1 | 272 | 223 ×1.22 | 247 ×1.10 | 232 ×1.17 |  |
| C=1 long answers | 272 | 221 ×1.23 | 247 ×1.10 |  | 245 ×1.11 |
| C=4 | 967 | 645 ×1.50 | 778 ×1.24 | 493 ×1.96 |  |
| C=4 long answers | 965 | 633 ×1.52 | 769 ×1.25 |  | 266 ×3.62 |
| C=8 | 1,473 | 867 ×1.70 | 919 ×1.60 | 618 ×2.38 |  |
| C=8 long answers | 1,464 | 845 ×1.73 | 905 ×1.62 |  | 281 ×5.20 |

## [RTX 5070 Ti](../gpus/rtx5070ti.md)

**AWQ** ([`Qwen/Qwen3-8B-AWQ`](https://huggingface.co/Qwen/Qwen3-8B-AWQ)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 4,786 | 2,047 ×2.34 | 4,171 ×1.15 | 4,101 ×1.17 |
| Decode @24K | 95.8 | 25.2 ×3.80 | 89.7 ×1.07 | 91.0 ×1.05 |
| C=1 | 153 | 144 ×1.07 | 137 ×1.11 | 141 ×1.09 |
| C=4 | 554 | 458 ×1.21 | 535 ×1.04 | 539 ×1.03 |
| C=8 | 889 | 652 ×1.36 | 872 ×1.02 | 874 ×1.02 |

**AWQ** ([`Qwen/Qwen3-8B-AWQ`](https://huggingface.co/Qwen/Qwen3-8B-AWQ)) · speculation off · KV 8 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 4,974 | 4,087 ×1.22 | 4,042 ×1.23 |
| Decode @24K | 116 | 111 ×1.04 | 108 ×1.07 |
| C=1 | 153 | 140 ×1.09 | 139 ×1.10 |
| C=4 | 556 | 557 **×1.00** | 531 ×1.05 |
| C=8 | 897 | 922 **×0.97** | 869 ×1.03 |

**FP8** ([`Qwen/Qwen3-8B-FP8`](https://huggingface.co/Qwen/Qwen3-8B-FP8)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,337 | 2,324 ×1.44 |  | 5,978 **×0.56** |
| Decode @24K | 68.9 | 22.9 ×3.01 |  | 65.8 ×1.05 |
| C=1 | 94.4 | 91.8 ×1.03 |  | 88.2 ×1.07 |
| C=4 | 353 | 315 ×1.12 | 351 ×1.01 | 350 ×1.01 |
| C=8 | 571 | 468 ×1.22 | 571 **×1.00** | 572 **×1.00** |

**FP8** ([`Qwen/Qwen3-8B-FP8`](https://huggingface.co/Qwen/Qwen3-8B-FP8)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 94.5 | 88.3 ×1.07 | 88.1 ×1.07 |
| C=1 (context 2048) | 94.3 | 88.3 ×1.07 | 88.1 ×1.07 |

**FP8** ([`Qwen/Qwen3-8B-FP8`](https://huggingface.co/Qwen/Qwen3-8B-FP8)) · speculation off · KV 8 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 3,448 | 7,007 **×0.49** | 5,905 **×0.58** |
| Decode @24K | 78.9 | 76.2 ×1.04 | 74.1 ×1.07 |
| C=1 | 94.5 | 88.5 ×1.07 | 87.6 ×1.08 |
| C=4 | 354 | 352 ×1.01 | 348 ×1.02 |
| C=8 | 576 | 598 **×0.96** | 571 ×1.01 |

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 4,635 | 1,618 ×2.86 | 4,423 ×1.05 | 3,951 ×1.17 | 4,424 ×1.05 |
| Decode @24K | 97.0 | 25.0 ×3.88 | 91.5 ×1.06 | 90.9 ×1.07 | 91.9 ×1.06 |
| C=1 | 157 | 138 ×1.13 | 147 ×1.07 | 143 ×1.10 |  |
| C=1 long answers | 157 | 137 ×1.14 | 146 ×1.07 |  | 146 ×1.08 |
| C=4 | 551 | 438 ×1.26 | 487 ×1.13 | 331 ×1.66 |  |
| C=4 long answers | 549 | 429 ×1.28 | 484 ×1.14 |  | 223 ×2.46 |
| C=8 | 848 | 618 ×1.37 | 734 ×1.16 | 401 ×2.11 |  |
| C=8 long answers | 844 | 602 ×1.40 | 593 ×1.42 |  | 242 ×3.49 |

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 4,819 | 4,693 ×1.03 | 4,400 ×1.10 | 4,595 ×1.05 |
| Decode @24K | 118 | 89.3 ×1.32 | 105 ×1.13 | 87.1 ×1.35 |
| C=1 | 157 | 143 ×1.10 | 139 ×1.13 |  |
| C=1 long answers | 157 | 142 ×1.10 |  | 141 ×1.11 |
| C=4 | 553 | 474 ×1.17 | 319 ×1.73 |  |
| C=4 long answers | 551 | 467 ×1.18 |  | 218 ×2.53 |
| C=8 | 856 | 561 ×1.53 | 392 ×2.19 |  |
| C=8 long answers | 852 | 561 ×1.52 |  | 234 ×3.64 |

## [RTX 4090](../gpus/rtx4090.md)

**AWQ** ([`Qwen/Qwen3-8B-AWQ`](https://huggingface.co/Qwen/Qwen3-8B-AWQ)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 7,581 | 3,597 ×2.11 | 7,305 ×1.04 | 7,425 ×1.02 |
| Decode @24K | 106 | 23.7 ×4.48 | 98.8 ×1.08 | 103 ×1.03 |
| C=1 | 168 | 157 ×1.07 | 151 ×1.12 | 159 ×1.06 |
| C=4 | 604 | 487 ×1.24 | 591 ×1.02 | 608 **×0.99** |
| C=8 | 958 | 679 ×1.41 | 963 **×0.99** | 985 **×0.97** |

**FP8** ([`Qwen/Qwen3-8B-FP8`](https://huggingface.co/Qwen/Qwen3-8B-FP8)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 4,240 | 3,122 ×1.36 | 6,891 **×0.62** | 9,609 **×0.44** |
| Decode @24K | 74.2 | 21.7 ×3.41 | 72.8 ×1.02 | 52.8 ×1.41 |
| C=1 | 100 | 97.3 ×1.03 | 97.4 ×1.03 | 64.5 ×1.55 |
| C=4 | 376 | 329 ×1.14 | 384 **×0.98** | 300 ×1.26 |
| C=8 | 602 | 482 ×1.25 | 630 **×0.96** | 491 ×1.23 |

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 7,703 | 3,155 ×2.44 | 6,489 ×1.19 | 5,403 ×1.43 | 6,487 ×1.19 |
| Decode @24K | 109 | 23.6 ×4.62 | 103 ×1.06 | 99.0 ×1.10 | 103 ×1.06 |
| C=1 | 175 | 149 ×1.17 | 159 ×1.10 | 155 ×1.12 |  |
| C=1 long answers | 175 | 149 ×1.18 | 159 ×1.10 |  | 158 ×1.10 |
| C=4 | 614 | 464 ×1.32 | 503 ×1.22 | 391 ×1.57 |  |
| C=4 long answers | 612 | 456 ×1.34 | 500 ×1.22 |  | 224 ×2.74 |
| C=8 | 944 | 650 ×1.45 | 587 ×1.61 | 508 ×1.86 |  |
| C=8 long answers | 945 | 635 ×1.49 | 732 ×1.29 |  | 240 ×3.93 |

## [RTX 4070 Ti](../gpus/rtx4070ti.md)

**AWQ** ([`Qwen/Qwen3-8B-AWQ`](https://huggingface.co/Qwen/Qwen3-8B-AWQ)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,975 | 1,849 ×2.15 |  | 3,519 ×1.13 |
| Decode @24K | 55.7 | 21.2 ×2.62 |  | 55.3 ×1.01 |
| C=1 | 90.8 | 87.7 ×1.04 |  | 89.1 ×1.02 |
| C=4 | 335 | 299 ×1.12 | 329 ×1.02 | 342 **×0.98** |
| C=8 | 537 | 438 ×1.23 | 535 ×1.01 | 551 **×0.97** |

**AWQ** ([`Qwen/Qwen3-8B-AWQ`](https://huggingface.co/Qwen/Qwen3-8B-AWQ)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 90.8 | 85.2 ×1.07 | 89.1 ×1.02 |
| C=1 (context 2048) | 90.8 | 85.4 ×1.06 | 89.0 ×1.02 |

**AWQ** ([`Qwen/Qwen3-8B-AWQ`](https://huggingface.co/Qwen/Qwen3-8B-AWQ)) · speculation off · KV 8 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 3,992 | 3,556 ×1.12 | 3,471 ×1.15 |
| Decode @24K | 68.4 | 66.2 ×1.03 | 67.5 ×1.01 |
| C=1 | 90.9 | 85.5 ×1.06 | 88.5 ×1.03 |
| C=4 | 337 | 335 ×1.01 | 342 **×0.99** |
| C=8 | 546 | 550 **×0.99** | 556 **×0.98** |

**FP8** ([`Qwen/Qwen3-8B-FP8`](https://huggingface.co/Qwen/Qwen3-8B-FP8)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [SGLang](../engines/sglang.md) |
|---|---:|---:|
| C=1 (context 8192) | 48.0 | 48.6 **×0.99** |
| C=1 (context 2048) | 48.1 | 48.6 **×0.99** |
| C=4 (context 2048) | 185 | 193 **×0.96** |
| C=8 (context 2048) | 299 | 315 **×0.95** |

**FP8** ([`Qwen/Qwen3-8B-FP8`](https://huggingface.co/Qwen/Qwen3-8B-FP8)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| C=4 | 185 | 174 ×1.06 | 193 **×0.96** |
| C=8 | 300 | 266 ×1.12 | 316 **×0.95** |

**FP8** ([`Qwen/Qwen3-8B-FP8`](https://huggingface.co/Qwen/Qwen3-8B-FP8)) · speculation off · KV 8 bits

| Measurement | NInferno | [SGLang](../engines/sglang.md) |
|---|---:|---:|
| C=4 | 186 | 193 **×0.96** |
| C=8 | 302 | 318 **×0.95** |

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 3,865 | 1,514 ×2.55 | 3,744 ×1.03 | 3,390 ×1.14 | 3,725 ×1.04 |
| Decode @24K | 56.4 | 20.9 ×2.69 | 49.3 ×1.14 | 46.8 ×1.20 | 55.0 ×1.03 |
| C=1 | 92.8 | 82.6 ×1.12 | 87.5 ×1.06 | 85.2 ×1.09 |  |
| C=1 long answers | 92.8 | 82.2 ×1.13 | 88.1 ×1.05 |  | 89.1 ×1.04 |
| C=4 | 337 | 278 ×1.21 | 304 ×1.11 | 263 ×1.28 |  |
| C=4 long answers | 337 | 274 ×1.23 | 303 ×1.11 |  | 189 ×1.79 |
| C=8 | 520 | 411 ×1.27 |  |  |  |
| C=8 long answers | 518 | 403 ×1.28 |  |  |  |

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| C=8 (context 2048) | 521 | 369 ×1.41 | 351 ×1.48 |
| C=8 long answers (context 2048) | 517 | 366 ×1.41 |  |

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,885 | 3,871 ×1.00 | 3,682 ×1.06 | 3,806 ×1.02 |
| Decode @24K | 69.5 | 58.2 ×1.19 | 65.2 ×1.07 | 60.0 ×1.16 |
| C=1 | 92.9 | 88.2 ×1.05 | 86.6 ×1.07 |  |
| C=1 long answers | 92.9 | 87.9 ×1.06 |  | 87.7 ×1.06 |
| C=4 | 340 | 298 ×1.14 | 261 ×1.31 |  |
| C=4 long answers | 340 | 296 ×1.15 |  | 187 ×1.82 |
| C=8 | 531 | 355 ×1.49 | 339 ×1.56 |  |
| C=8 long answers | 529 | 357 ×1.48 |  | 209 ×2.53 |

## [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md)

**AWQ** ([`Qwen/Qwen3-8B-AWQ`](https://huggingface.co/Qwen/Qwen3-8B-AWQ)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,251 | 1,075 ×2.09 | 2,012 ×1.12 | 2,025 ×1.11 |
| Decode @24K | 32.6 | 18.4 ×1.77 | 32.2 ×1.01 | 32.4 ×1.01 |
| C=1 | 53.4 | 52.7 ×1.01 | 52.5 ×1.02 | 52.8 ×1.01 |
| C=4 | 201 | 190 ×1.06 | 203 **×0.99** | 203 **×0.99** |
| C=8 | 323 | 292 ×1.11 | 330 **×0.98** | 328 **×0.98** |

**FP8** ([`Qwen/Qwen3-8B-FP8`](https://huggingface.co/Qwen/Qwen3-8B-FP8)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,506 | 957 ×1.57 |  | 2,652 **×0.57** |
| Decode @24K | 22.9 | 14.9 ×1.54 |  | 22.9 ×1.00 |
| C=1 | 31.6 | 31.4 ×1.01 |  | 31.5 ×1.00 |
| C=4 | 121 | 117 ×1.03 | 124 **×0.98** | 123 **×0.99** |
| C=8 | 195 | 184 ×1.06 | 203 **×0.96** | 202 **×0.97** |

**FP8** ([`Qwen/Qwen3-8B-FP8`](https://huggingface.co/Qwen/Qwen3-8B-FP8)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 31.6 | 31.6 ×1.00 | 31.5 ×1.01 |
| C=1 (context 2048) | 31.6 | 31.6 **×1.00** | 31.4 ×1.00 |

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 2,235 | 883 ×2.53 | 2,168 ×1.03 | 2,036 ×1.10 | 2,145 ×1.04 |
| Decode @24K | 33.4 | 18.5 ×1.81 | 32.5 ×1.03 | 32.5 ×1.03 | 32.4 ×1.03 |
| C=1 | 55.4 | 52.8 ×1.05 | 53.9 ×1.03 | 53.6 ×1.03 |  |
| C=1 long answers | 55.4 | 52.6 ×1.05 | 53.9 ×1.03 |  | 53.6 ×1.03 |
| C=4 | 202 | 187 ×1.08 | 192 ×1.05 | 173 ×1.17 |  |
| C=4 long answers | 201 | 184 ×1.09 | 192 ×1.05 |  | 139 ×1.45 |
| C=8 | 319 | 285 ×1.12 | 298 ×1.07 | 221 ×1.44 |  |
| C=8 long answers | 318 | 280 ×1.14 | 297 ×1.07 |  | 186 ×1.71 |

## [RTX 3090](../gpus/rtx3090.md)

**AWQ** ([`Qwen/Qwen3-8B-AWQ`](https://huggingface.co/Qwen/Qwen3-8B-AWQ)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,472 | 1,721 ×2.02 | 3,318 ×1.05 | 3,252 ×1.07 |
| Decode @24K | 93.5 | 17.5 ×5.35 | 85.0 ×1.10 | 93.0 ×1.01 |
| C=1 | 144 | 131 ×1.10 | 131 ×1.10 | 141 ×1.01 |
| C=4 | 491 | 390 ×1.26 | 504 **×0.97** | 538 **×0.91** |
| C=8 | 785 | 533 ×1.47 | 808 **×0.97** | 868 **×0.90** |

**FP8** ([`Qwen/Qwen3-8B-FP8`](https://huggingface.co/Qwen/Qwen3-8B-FP8)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,620 | 1,749 ×1.50 | 3,243 **×0.81** | 3,120 **×0.84** |
| Decode @24K | 66.2 | 16.3 ×4.05 | 64.3 ×1.03 | 67.3 **×0.98** |
| C=1 | 88.0 | 85.1 ×1.03 | 87.3 ×1.01 | 89.4 **×0.98** |
| C=4 | 326 | 279 ×1.17 | 339 **×0.96** | 345 **×0.94** |
| C=8 | 526 | 403 ×1.31 | 551 **×0.95** | 562 **×0.93** |

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 3,493 | 1,443 ×2.42 | 3,493 ×1.00 | 3,162 ×1.10 | 3,505 **×1.00** |
| Decode @24K | 96.5 | 17.5 ×5.51 | 92.0 ×1.05 | 90.2 ×1.07 | 91.8 ×1.05 |
| C=1 | 150 | 126 ×1.19 | 138 ×1.08 | 137 ×1.09 |  |
| C=1 long answers | 150 | 125 ×1.20 | 139 ×1.08 |  | 138 ×1.09 |
| C=4 | 501 | 383 ×1.31 | 440 ×1.14 | 266 ×1.88 |  |
| C=4 long answers | 500 | 374 ×1.34 | 444 ×1.13 |  | 238 ×2.10 |
| C=8 | 782 | 524 ×1.49 | 532 ×1.47 | 332 ×2.36 |  |
| C=8 long answers | 777 | 507 ×1.53 | 686 ×1.13 |  | 261 ×2.97 |

## [RTX 3060](../gpus/rtx3060.md)

**AWQ** ([`Qwen/Qwen3-8B-AWQ`](https://huggingface.co/Qwen/Qwen3-8B-AWQ)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,299 | 614 ×2.11 |  | 1,191 ×1.09 |
| Decode @24K | 39.3 | 14.8 ×2.66 |  | 39.0 ×1.01 |
| C=1 | 63.3 | 60.7 ×1.04 |  | 62.1 ×1.02 |
| C=4 | 224 | 203 ×1.10 | 224 ×1.00 | 237 **×0.95** |
| C=8 | 353 | 299 ×1.18 | 364 **×0.97** | 380 **×0.93** |

**AWQ** ([`Qwen/Qwen3-8B-AWQ`](https://huggingface.co/Qwen/Qwen3-8B-AWQ)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 63.2 | 59.6 ×1.06 | 62.1 ×1.02 |
| C=1 (context 2048) | 63.2 | 59.6 ×1.06 | 62.2 ×1.02 |

**FP8** ([`Qwen/Qwen3-8B-FP8`](https://huggingface.co/Qwen/Qwen3-8B-FP8)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 37.8 |  | 37.3 ×1.01 |
| C=1 (context 2048) | 37.8 | 37.0 ×1.02 | 37.3 ×1.01 |
| C=4 (context 2048) | 142 |  | 144 **×0.98** |
| C=8 (context 2048) | 228 |  | 235 **×0.97** |

**FP8** ([`Qwen/Qwen3-8B-FP8`](https://huggingface.co/Qwen/Qwen3-8B-FP8)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| C=4 | 142 | 134 ×1.06 | 144 **×0.98** |
| C=8 | 226 | 205 ×1.10 | 234 **×0.97** |

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,367 | 508 ×2.69 | 1,425 **×0.96** | 1,329 ×1.03 | 1,436 **×0.95** |
| Decode @24K | 40.5 | 14.7 ×2.76 | 39.6 ×1.02 | 39.2 ×1.03 | 39.4 ×1.03 |
| C=1 | 66.4 | 58.9 ×1.13 | 63.2 ×1.05 | 62.8 ×1.06 |  |
| C=1 long answers | 66.3 | 58.5 ×1.13 | 63.3 ×1.05 |  | 63.0 ×1.05 |
| C=4 | 223 | 200 ×1.11 | 215 ×1.04 | 126 ×1.78 |  |
| C=4 long answers | 222 | 196 ×1.13 | 215 ×1.03 |  | 150 ×1.48 |
| C=8 | 352 | 293 ×1.20 |  |  |  |
| C=8 long answers | 348 | 284 ×1.23 |  |  |  |

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| C=8 (context 2048) | 353 | 260 ×1.36 | 153 ×2.31 |
| C=8 long answers (context 2048) | 350 | 336 ×1.04 |  |

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,331 | 1,442 **×0.92** | 1,372 **×0.97** | 1,430 **×0.93** |
| Decode @24K | 45.2 | 31.4 ×1.44 | 39.8 ×1.14 | 32.1 ×1.41 |
| C=1 | 66.4 | 61.8 ×1.08 | 61.2 ×1.09 |  |
| C=1 long answers | 66.3 | 61.7 ×1.07 |  | 61.6 ×1.08 |
| C=4 | 224 | 205 ×1.10 | 123 ×1.82 |  |
| C=4 long answers | 223 | 205 ×1.09 |  | 146 ×1.53 |
| C=8 | 354 | 243 ×1.46 | 147 ×2.42 |  |
| C=8 long answers | 352 | 240 ×1.46 |  | 146 ×2.41 |

## [RTX 2080 Ti](../gpus/rtx2080ti.md)

**AWQ** ([`Qwen/Qwen3-8B-AWQ`](https://huggingface.co/Qwen/Qwen3-8B-AWQ)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 97.4 | 88.4 ×1.10 |
| C=1 (context 2048) | 97.5 | 88.6 ×1.10 |

**AWQ** ([`Qwen/Qwen3-8B-AWQ`](https://huggingface.co/Qwen/Qwen3-8B-AWQ)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [vLLM](../engines/vllm.md) |
|---|---:|---:|---:|
| C=4 | 296 | 116 ×2.55 | 309 **×0.96** |
| C=8 | 271 | 166 ×1.63 | 465 **×0.58** |

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,571 | 670 ×2.35 | 1,627 **×0.97** | 1,627 **×0.97** | 1,645 **×0.95** |
| Decode @24K | 51.8 | 7.3 ×7.13 | 60.1 **×0.86** | 53.8 **×0.96** | 60.3 **×0.86** |
| C=1 | 99.8 | 75.8 ×1.32 | 91.0 ×1.10 | 90.4 ×1.10 |  |
| C=1 long answers | 99.9 | 75.1 ×1.33 | 91.5 ×1.09 |  | 91.4 ×1.09 |
| C=4 | 318 | 207 ×1.53 | 224 ×1.42 | 188 ×1.69 |  |
| C=4 long answers | 316 | 202 ×1.57 | 230 ×1.37 |  | 196 ×1.61 |
| C=8 | 490 | 270 ×1.81 |  |  |  |
| C=8 long answers | 486 | 261 ×1.86 |  |  |  |

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| C=8 (context 2048) | 490 | 216 ×2.27 | 207 ×2.36 |
| C=8 long answers (context 2048) | 484 | 238 ×2.04 |  |

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,529 | 1,727 **×0.89** | 1,816 **×0.84** | 1,712 **×0.89** |
| Decode @24K | 48.8 | 48.4 ×1.01 | 34.3 ×1.42 | 48.9 **×1.00** |
| C=1 | 99.8 | 89.7 ×1.11 | 87.9 ×1.13 |  |
| C=1 long answers | 99.6 | 89.9 ×1.11 |  | 89.6 ×1.11 |
| C=4 | 317 | 224 ×1.42 | 185 ×1.72 |  |
| C=4 long answers | 315 | 223 ×1.41 |  | 192 ×1.64 |
| C=8 | 488 | 210 ×2.33 | 201 ×2.42 |  |
| C=8 long answers | 483 | 230 ×2.10 |  |  |

## [Quadro GV100](../gpus/quadro-gv100.md)

**AWQ** ([`Qwen/Qwen3-8B-AWQ`](https://huggingface.co/Qwen/Qwen3-8B-AWQ)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) |
|---|---:|---:|
| Prefill 24K | 1,757 | 280 ×6.28 |
| Decode @24K | 60.2 | 3.9 ×15.36 |
| C=1 | 99.9 | 20.3 ×4.93 |

**FP8** ([`Qwen/Qwen3-8B-FP8`](https://huggingface.co/Qwen/Qwen3-8B-FP8)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) |
|---|---:|---:|
| Prefill 24K | 1,738 | 292 ×5.96 |
| Decode @24K | 26.2 | 4.0 ×6.61 |
| C=1 | 32.0 | 21.8 ×1.47 |

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,738 | 242 ×7.20 | 2,259 **×0.77** | 580 ×3.00 | 2,148 **×0.81** |
| Decode @24K | 59.4 | 3.8 ×15.66 | 62.9 **×0.94** | 54.3 ×1.09 | 62.7 **×0.95** |
| C=1 | 98.1 | 17.3 ×5.67 | 93.0 ×1.05 | 94.2 ×1.04 |  |
| C=1 long answers | 98.1 |  | 93.0 ×1.06 |  | 92.0 ×1.07 |
| C=4 | 312 |  | 267 ×1.17 | 193 ×1.61 |  |
| C=4 long answers | 311 |  | 268 ×1.16 |  | 265 ×1.17 |
| C=8 | 402 |  | 342 ×1.17 | 228 ×1.76 |  |
| C=8 long answers | 399 |  | 258 ×1.55 |  | 341 ×1.17 |

<sub>Measured 2026-11-27 – 2026-11-30 · [methodology](../../methodology.md)</sub>
