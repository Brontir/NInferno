# Gemma 4 26B-A4B: NInferno against other engines

[`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) · [all comparisons](../README.md) · [NInferno with this model](../../models/gemma-4-26b-a4b-it.md)

Tokens per second; beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower). Inputs identical within a table ([rules](../README.md)).

| Against | Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---:|---:|---:|---:|---:|
| [NInferno exact](../engines/ninferno-exact.md) | off | ×1.91 (1.36–4.59) · 10/10 | ×3.64 (1.80–7.96) · 10/10 | ×1.19 (1.11–3.60) · 10/10 | ×1.29 (1.13–1.89) · 8/8 | ×1.35 (1.32–2.08) · 6/6 |
| [NInferno exact](../engines/ninferno-exact.md) | off, long answers | – | – | ×1.19 (1.11–1.26) · 5/5 | ×1.31 (1.13–1.40) · 5/5 | ×1.35 (1.34–1.54) · 3/3 |
| [llama.cpp](../engines/llama.cpp.md) | off | ×1.17 (0.69–1.34) · 12/14 | ×1.47 (1.12–1.66) · 14/14 | ×1.42 (1.14–1.65) · 14/14 | ×1.35 (1.03–1.66) · 13/13 | ×1.56 (1.02–1.92) · 11/11 |
| [llama.cpp](../engines/llama.cpp.md) | off, KV 8 bits | ×1.17 · 1/1 | ×1.63 · 1/1 | ×1.38 · 1/1 | ×1.35 · 1/1 | – |
| [llama.cpp](../engines/llama.cpp.md) | off, batch 512 | – | – | – | – | ×1.25 (1.24–1.27) · 2/2 |
| [llama.cpp](../engines/llama.cpp.md) | off, context 8192 | – | – | ×1.32 (1.14–1.42) · 4/4 | – | – |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers | – | – | ×1.42 (1.14–1.66) · 14/14 | ×1.35 (1.04–1.70) · 13/13 | ×1.72 (1.12–1.99) · 11/11 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, KV 8 bits | – | – | ×1.39 · 1/1 | ×1.35 · 1/1 | – |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, batch 512 | – | – | – | – | ×1.17 (1.10–1.23) · 2/2 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, context 8192 | – | – | ×1.32 (1.14–1.42) · 4/4 | – | – |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off | ×2.72 (1.54–11.09) · 9/9 | ×1.59 (1.41–6.69) · 9/9 | ×1.58 (1.32–1.76) · 3/3 | ×2.05 (1.94–2.15) · 2/2 | – |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off, context 8192 | – | – | ×1.37 (1.30–1.44) · 2/2 | – | – |
| [Ollama](../engines/ollama.md) | off | ×1.26 (0.77–1.72) · 14/15 | ×1.48 (1.14–2.13) · 15/15 | – | – | – |
| [Ollama](../engines/ollama.md) | off, KV 8 bits | ×1.22 · 1/1 | ×1.67 · 1/1 | – | – | – |
| [Ollama](../engines/ollama.md) | off, long answers | – | – | ×1.44 (1.15–2.21) · 15/15 | ×2.09 (1.04–3.81) · 13/13 | ×2.96 (1.13–4.89) · 11/11 |
| [Ollama](../engines/ollama.md) | off, long answers, KV 8 bits | – | – | ×1.42 · 1/1 | ×2.92 · 1/1 | – |
| [Ollama](../engines/ollama.md) | off, long answers, context 8192 | – | – | ×1.50 (1.25–1.80) · 4/4 | – | – |
| [vLLM](../engines/vllm.md) | off | ×1.14 (1.04–1.35) · 3/3 | ×1.37 (1.34–1.62) · 3/3 | ×1.17 (1.12–1.57) · 3/3 | ×1.11 (0.93–1.29) · 2/3 | ×1.03 (0.89–1.13) · 2/3 |
| [vLLM](../engines/vllm.md) | off, context 8192 | – | – | ×1.17 (1.12–1.53) · 3/3 | – | – |
| [vLLM](../engines/vllm.md) | mtp ×3 | ×1.25 (1.14–1.53) · 3/3 | ×1.52 (1.36–1.55) · 3/3 | ×1.37 (1.18–1.47) · 3/3 | ×1.04 (0.92–1.07) · 2/3 | **×0.92** (0.82–0.96) · 0/3 |
| [ninfer-all](../engines/ninfer-all.md) | off | ×1.06 (0.59–1.16) · 4/6 | ×1.10 (0.91–1.22) · 5/6 | ×1.13 (1.02–1.23) · 6/6 | ×1.15 (0.98–1.22) · 3/4 | ×1.19 (0.97–1.41) · 3/4 |

## [RTX 5090](../gpus/rtx5090.md)

**NVFP4** ([`RedHatAI/gemma-4-26B-A4B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [vLLM](../engines/vllm.md) |
|---|---:|---:|---:|
| Prefill 24K | 31,287 | 14,825 ×2.11 | 23,199 ×1.35 |
| Decode @24K | 321 | 66.0 ×4.87 | 199 ×1.62 |
| C=1 | 359 | 197 ×1.83 | 228 ×1.57 |
| C=4 | 843 | 446 ×1.89 | 655 ×1.29 |
| C=8 | 1,111 | 533 ×2.08 | 980 ×1.13 |

**NVFP4** ([`RedHatAI/gemma-4-26B-A4B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-NVFP4)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 360 | 234 ×1.53 |

**NVFP4** ([`RedHatAI/gemma-4-26B-A4B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| Prefill 24K | 31,198 | 20,332 ×1.53 |
| Decode @24K | 514 | 332 ×1.55 |
| C=1 | 572 | 390 ×1.47 |
| C=4 | 1,203 | 1,160 ×1.04 |
| C=8 | 1,601 | 1,748 **×0.92** |

**gemma-4-26B_q4_0-it** ([`google/gemma-4-26B-A4B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) | [ninfer-all](../engines/ninfer-all.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 19,313 | 14,446 ×1.34 | 6,160 ×3.14 | 12,950 ×1.49 | 17,840 ×1.08 |
| Decode @24K | 397 | 239 ×1.66 | 221 ×1.80 | 232 ×1.71 | 326 ×1.22 |
| C=1 | 458 | 277 ×1.65 |  |  | 372 ×1.23 |
| C=1 long answers | 456 | 275 ×1.66 |  | 266 ×1.71 |  |
| C=4 | 1,014 | 611 ×1.66 |  |  | 833 ×1.22 |
| C=4 long answers | 1,026 | 605 ×1.70 |  | 280 ×3.66 |  |
| C=8 | 1,290 | 747 ×1.73 |  |  | 1,033 ×1.25 |
| C=8 long answers | 1,321 | 662 ×1.99 |  | 299 ×4.42 |  |

**gemma-4-26B-A4B-it-UD-IQ3_XXS** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 16,192 | 12,938 ×1.25 | 5,973 ×2.71 | 12,039 ×1.34 |
| Decode @24K | 364 | 225 ×1.62 | 210 ×1.74 | 222 ×1.64 |
| C=1 | 414 | 258 ×1.60 | 236 ×1.76 |  |
| C=1 long answers | 414 | 257 ×1.61 |  | 255 ×1.62 |
| C=4 | 913 | 615 ×1.49 |  |  |
| C=4 long answers | 919 | 614 ×1.50 |  | 241 ×3.81 |
| C=8 | 1,149 | 676 ×1.70 |  |  |
| C=8 long answers | 1,150 | 667 ×1.72 |  | 235 ×4.89 |

**gemma-4-26B-A4B-it-UD-Q4_K_XL** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 18,019 | 8,731 ×2.06 | 13,640 ×1.32 | 6,092 ×2.96 | 12,859 ×1.40 |
| Decode @24K | 308 | 73.5 ×4.20 | 205 ×1.51 | 194 ×1.59 | 202 ×1.52 |
| C=1 | 343 | 288 ×1.19 | 233 ×1.47 | 218 ×1.58 |  |
| C=1 long answers | 343 | 286 ×1.20 | 234 ×1.47 |  | 230 ×1.49 |
| C=4 | 833 | 604 ×1.38 | 545 ×1.53 | 387 ×2.15 |  |
| C=4 long answers | 839 | 599 ×1.40 | 550 ×1.53 |  | 284 ×2.95 |
| C=8 | 1,112 | 739 ×1.51 | 589 ×1.89 |  |  |
| C=8 long answers | 1,128 | 732 ×1.54 | 613 ×1.84 |  | 298 ×3.78 |

## [RTX 5070 Ti](../gpus/rtx5070ti.md)

**gemma-4-26B_q4_0-it** ([`google/gemma-4-26B-A4B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits

| Measurement | NInferno | [Ollama](../engines/ollama.md) | [ninfer-all](../engines/ninfer-all.md) |
|---|---:|---:|---:|
| Prefill 24K | 9,224 | 5,352 ×1.72 | 8,388 ×1.10 |
| Decode @24K | 233 | 109 ×2.13 | 207 ×1.12 |
| C=1 | 275 |  | 239 ×1.15 |
| C=1 long answers | 274 | 124 ×2.21 |  |

**gemma-4-26B-A4B-it-UD-IQ3_XXS** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| C=1 (context 8192) | 249 | 188 ×1.33 | 173 ×1.44 |  |
| C=1 long answers (context 8192) | 249 | 187 ×1.33 |  | 139 ×1.80 |

**gemma-4-26B-A4B-it-UD-IQ3_XXS** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 7,536 | 3,859 ×1.95 | 6,489 ×1.16 | 6,282 ×1.20 |
| Decode @24K | 215 | 66.2 ×3.25 | 154 ×1.40 | 152 ×1.42 |
| C=1 | 250 | 199 ×1.25 | 189 ×1.32 |  |
| C=1 long answers | 249 | 198 ×1.26 | 187 ×1.33 | 184 ×1.35 |
| C=4 | 570 | 411 ×1.39 | 439 ×1.30 |  |
| C=4 long answers | 571 | 409 ×1.40 | 442 ×1.29 | 209 ×2.74 |

**gemma-4-26B-A4B-it-UD-IQ3_XXS** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits · prefill batch 512

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| C=8 | 669 | 541 ×1.24 |
| C=8 long answers | 675 | 547 ×1.23 |

**gemma-4-26B-A4B-it-UD-IQ3_XXS** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| Prefill 24K | 7,643 | 6,538 ×1.17 | 6,241 ×1.22 |
| Decode @24K | 231 | 142 ×1.63 | 138 ×1.67 |
| C=1 | 249 | 181 ×1.38 |  |
| C=1 long answers | 248 | 179 ×1.39 | 175 ×1.42 |
| C=4 | 580 | 430 ×1.35 |  |
| C=4 long answers | 580 | 431 ×1.35 | 199 ×2.92 |

## [RTX 4090](../gpus/rtx4090.md)

**NVFP4** ([`RedHatAI/gemma-4-26B-A4B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [vLLM](../engines/vllm.md) |
|---|---:|---:|---:|
| Prefill 24K | 11,454 | 7,773 ×1.47 | 10,037 ×1.14 |
| Decode @24K | 197 | 60.7 ×3.25 | 148 ×1.34 |
| C=1 | 225 | 198 ×1.13 | 192 ×1.17 |
| C=4 | 558 | 434 ×1.29 | 501 ×1.11 |
| C=8 | 739 | 546 ×1.35 | 721 ×1.03 |

**NVFP4** ([`RedHatAI/gemma-4-26B-A4B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-NVFP4)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 225 | 192 ×1.17 |

**NVFP4** ([`RedHatAI/gemma-4-26B-A4B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| Prefill 24K | 11,439 | 9,169 ×1.25 |
| Decode @24K | 361 | 237 ×1.52 |
| C=1 | 413 | 302 ×1.37 |
| C=4 | 892 | 831 ×1.07 |
| C=8 | 1,132 | 1,180 **×0.96** |

**gemma-4-26B_q4_0-it** ([`google/gemma-4-26B-A4B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) | [ninfer-all](../engines/ninfer-all.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 13,965 | 11,223 ×1.24 | 5,132 ×2.72 | 10,369 ×1.35 | 13,351 ×1.05 |
| Decode @24K | 249 | 165 ×1.51 | 167 ×1.49 | 164 ×1.52 | 232 ×1.07 |
| C=1 | 296 | 201 ×1.47 |  |  | 263 ×1.13 |
| C=1 long answers | 295 | 200 ×1.47 |  | 200 ×1.48 |  |
| C=4 | 646 | 433 ×1.49 |  |  | 594 ×1.09 |
| C=4 long answers | 655 | 436 ×1.50 |  | 265 ×2.47 |  |
| C=8 | 821 | 444 ×1.85 |  |  | 720 ×1.14 |
| C=8 long answers | 843 | 451 ×1.87 |  | 285 ×2.96 |  |

**gemma-4-26B-A4B-it-UD-IQ3_XXS** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 12,209 | 10,365 ×1.18 | 5,009 ×2.44 | 9,727 ×1.26 |
| Decode @24K | 228 | 155 ×1.47 | 158 ×1.44 | 155 ×1.47 |
| C=1 | 265 | 187 ×1.42 |  |  |
| C=1 long answers | 264 | 187 ×1.41 |  | 186 ×1.42 |
| C=4 | 652 | 431 ×1.51 | 336 ×1.94 |  |
| C=4 long answers | 651 | 432 ×1.51 |  | 224 ×2.90 |
| C=8 | 831 | 532 ×1.56 |  |  |
| C=8 long answers | 835 | 453 ×1.84 |  | 242 ×3.45 |

**gemma-4-26B-A4B-it-UD-Q4_K_XL** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 213 | 162 ×1.31 |  |
| C=1 long answers (context 8192) | 213 | 162 ×1.31 | 147 ×1.45 |

**gemma-4-26B-A4B-it-UD-Q4_K_XL** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 13,113 | 7,002 ×1.87 | 10,778 ×1.22 | 10,212 ×1.28 |
| Decode @24K | 188 | 60.0 ×3.13 | 137 ×1.37 | 137 ×1.37 |
| C=1 | 213 | 189 ×1.12 | 162 ×1.31 |  |
| C=1 long answers | 213 | 188 ×1.13 | 162 ×1.31 | 161 ×1.32 |
| C=4 | 507 | 409 ×1.24 | 375 ×1.35 |  |
| C=4 long answers | 510 | 407 ×1.25 | 379 ×1.35 | 248 ×2.06 |
| C=8 | 679 | 510 ×1.33 | 354 ×1.92 |  |
| C=8 long answers | 689 | 509 ×1.35 | 401 ×1.72 | 233 ×2.96 |

## [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md)

**gemma-4-26B_q4_0-it** ([`google/gemma-4-26B-A4B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) | [ninfer-all](../engines/ninfer-all.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 4,012 | 3,287 ×1.22 | 2,898 ×1.38 | 3,472 ×1.16 |
| Decode @24K | 84.1 | 66.9 ×1.26 | 59.1 ×1.42 | 82.7 ×1.02 |
| C=1 | 102 | 88.0 ×1.16 |  | 95.1 ×1.07 |
| C=1 long answers | 101 | 88.1 ×1.15 | 74.7 ×1.36 |  |

**gemma-4-26B-A4B-it-UD-IQ3_XXS** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 92.3 | 81.0 ×1.14 |  |
| C=1 long answers (context 8192) | 92.1 | 80.8 ×1.14 | 73.5 ×1.25 |

**gemma-4-26B-A4B-it-UD-IQ3_XXS** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,515 | 2,057 ×1.71 | 3,149 ×1.12 | 3,092 ×1.14 |
| Decode @24K | 77.5 | 43.1 ×1.80 | 62.6 ×1.24 | 62.3 ×1.24 |
| C=1 | 92.3 | 83.5 ×1.11 | 81.1 ×1.14 |  |
| C=1 long answers | 92.1 | 83.2 ×1.11 | 80.8 ×1.14 | 80.2 ×1.15 |
| C=4 | 221 | 196 ×1.13 | 195 ×1.13 |  |
| C=4 long answers | 221 | 195 ×1.13 | 196 ×1.13 | 146 ×1.52 |

**gemma-4-26B-A4B-it-UD-IQ3_XXS** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits · prefill batch 512

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| C=8 | 273 | 215 ×1.27 |
| C=8 long answers | 275 | 250 ×1.10 |

## [RTX 3090](../gpus/rtx3090.md)

**NVFP4** ([`RedHatAI/gemma-4-26B-A4B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [vLLM](../engines/vllm.md) |
|---|---:|---:|---:|
| Prefill 24K | 4,896 | 3,607 ×1.36 | 4,699 ×1.04 |
| Decode @24K | 165 | 45.3 ×3.64 | 120 ×1.37 |
| C=1 | 182 | 160 ×1.14 | 162 ×1.12 |
| C=4 | 418 | 342 ×1.23 | 450 **×0.93** |
| C=8 | 560 | 418 ×1.34 | 628 **×0.89** |

**NVFP4** ([`RedHatAI/gemma-4-26B-A4B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-NVFP4)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 182 | 163 ×1.12 |

**NVFP4** ([`RedHatAI/gemma-4-26B-A4B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| Prefill 24K | 4,909 | 4,307 ×1.14 |
| Decode @24K | 285 | 210 ×1.36 |
| C=1 | 312 | 263 ×1.18 |
| C=4 | 648 | 703 **×0.92** |
| C=8 | 801 | 978 **×0.82** |

**gemma-4-26B_q4_0-it** ([`google/gemma-4-26B-A4B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) | [ninfer-all](../engines/ninfer-all.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 6,328 | 5,846 ×1.08 | 3,738 ×1.69 | 5,634 ×1.12 | 6,629 **×0.95** |
| Decode @24K | 209 | 131 ×1.60 | 142 ×1.47 | 129 ×1.62 | 181 ×1.16 |
| C=1 | 240 | 154 ×1.55 |  |  | 211 ×1.14 |
| C=1 long answers | 239 | 154 ×1.55 |  | 151 ×1.58 |  |
| C=4 | 527 | 379 ×1.39 |  |  | 430 ×1.22 |
| C=4 long answers | 534 | 378 ×1.41 |  | 255 ×2.09 |  |
| C=8 | 672 | 448 ×1.50 |  |  | 478 ×1.41 |
| C=8 long answers | 686 | 384 ×1.78 |  | 267 ×2.57 |  |

**gemma-4-26B-A4B-it-UD-IQ3_XXS** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 5,536 | 5,325 ×1.04 | 3,591 ×1.54 | 5,103 ×1.08 |
| Decode @24K | 184 | 124 ×1.49 | 131 ×1.41 | 122 ×1.51 |
| C=1 | 206 | 144 ×1.43 |  |  |
| C=1 long answers | 206 | 145 ×1.42 |  | 141 ×1.46 |
| C=4 | 445 | 363 ×1.22 |  |  |
| C=4 long answers | 447 | 361 ×1.24 |  | 222 ×2.01 |
| C=8 | 553 | 429 ×1.29 |  |  |
| C=8 long answers | 559 | 428 ×1.31 |  | 209 ×2.67 |

**gemma-4-26B-A4B-it-UD-Q4_K_XL** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| C=1 (context 8192) | 182 | 128 ×1.42 | 140 ×1.30 |  |
| C=1 long answers (context 8192) | 182 | 128 ×1.42 |  | 117 ×1.56 |

**gemma-4-26B-A4B-it-UD-Q4_K_XL** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 6,193 | 3,308 ×1.87 | 5,487 ×1.13 | 5,441 ×1.14 |
| Decode @24K | 164 | 45.0 ×3.64 | 111 ×1.48 | 111 ×1.48 |
| C=1 | 182 | 154 ×1.18 | 125 ×1.46 |  |
| C=1 long answers | 182 | 152 ×1.19 | 128 ×1.42 | 126 ×1.44 |
| C=4 | 406 | 314 ×1.29 | 328 ×1.24 |  |
| C=4 long answers | 409 | 313 ×1.31 | 331 ×1.24 | 244 ×1.68 |
| C=8 | 508 | 385 ×1.32 | 343 ×1.48 |  |
| C=8 long answers | 513 | 383 ×1.34 | 401 ×1.28 | 244 ×2.10 |

## [Quadro GV100](../gpus/quadro-gv100.md)

**NVFP4** ([`RedHatAI/gemma-4-26B-A4B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) |
|---|---:|---:|
| Prefill 24K | 1,404 | 527 ×2.67 |
| Decode @24K | 82.5 | 10.7 ×7.68 |
| C=1 | 99.3 | 29.2 ×3.40 |

**gemma-4-26B_q4_0-it** ([`google/gemma-4-26B-A4B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) | [ninfer-all](../engines/ninfer-all.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,718 | 2,479 **×0.69** | 208 ×8.26 | 2,233 **×0.77** | 2,892 **×0.59** |
| Decode @24K | 101 | 88.7 ×1.14 | 15.1 ×6.69 | 87.3 ×1.16 | 111 **×0.91** |
| C=1 | 128 | 104 ×1.23 |  |  | 125 ×1.02 |
| C=1 long answers | 127 | 104 ×1.23 |  | 102 ×1.25 |  |
| C=4 | 265 | 244 ×1.09 |  |  | 272 **×0.98** |
| C=4 long answers | 265 | 244 ×1.08 |  | 243 ×1.09 |  |
| C=8 | 302 | 271 ×1.11 |  |  | 310 **×0.97** |
| C=8 long answers | 302 | 269 ×1.12 |  | 267 ×1.13 |  |

**gemma-4-26B-A4B-it-UD-Q4_K_XL** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 2,376 | 518 ×4.59 | 2,489 **×0.95** | 214 ×11.09 | 2,184 ×1.09 |
| Decode @24K | 86.2 | 10.8 ×7.96 | 76.8 ×1.12 | 14.7 ×5.88 | 75.7 ×1.14 |
| C=1 | 108 | 29.9 ×3.60 | 87.6 ×1.23 | 81.6 ×1.32 |  |
| C=1 long answers | 107 |  | 87.7 ×1.22 |  | 85.3 ×1.26 |
| C=4 | 231 |  | 225 ×1.03 |  |  |
| C=4 long answers | 232 |  | 224 ×1.04 |  | 222 ×1.04 |
| C=8 | 276 |  | 272 ×1.02 |  |  |
| C=8 long answers | 276 |  | 240 ×1.15 |  | 239 ×1.16 |

## Not comparable

Measured, but left out of the comparison:

- Quadro GV100, gemma-4-26B_q4_0-it, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- Quadro GV100, gemma-4-26B_q4_0-it, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- Quadro GV100, gemma-4-26B_q4_0-it, speculation off, C=8: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- Quadro GV100, gemma-4-26B-A4B-it-UD-Q4_K_XL, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.
- RTX 3090, gemma-4-26B_q4_0-it, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- RTX 3090, gemma-4-26B_q4_0-it, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- RTX 3090, gemma-4-26B-A4B-it-UD-IQ3_XXS, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- RTX 3090, gemma-4-26B-A4B-it-UD-IQ3_XXS, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.
- RTX 4060 Ti 16 GB, gemma-4-26B-A4B-it-UD-IQ3_XXS, speculation off, C=1 (context 8192): ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- RTX 4090, gemma-4-26B_q4_0-it, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- RTX 4090, gemma-4-26B_q4_0-it, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- RTX 4090, gemma-4-26B-A4B-it-UD-IQ3_XXS, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.
- RTX 4090, gemma-4-26B-A4B-it-UD-Q4_K_XL, speculation off, C=1 (context 8192): ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.
- RTX 5090, gemma-4-26B_q4_0-it, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- RTX 5090, gemma-4-26B_q4_0-it, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- RTX 5090, gemma-4-26B_q4_0-it, speculation off, C=8: ik_llama.cpp wrote other than 512 tokens in 4 of 20 answers.
- RTX 5090, gemma-4-26B-A4B-it-UD-IQ3_XXS, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.
- RTX 5090, gemma-4-26B-A4B-it-UD-IQ3_XXS, speculation off, C=8: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.

<sub>Measured 2026-11-27 – 2026-11-30 · [methodology](../../methodology.md)</sub>
