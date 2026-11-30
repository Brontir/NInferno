# gpt-oss-20b: NInferno against other engines

[`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b) · [all comparisons](../README.md) · [NInferno with this model](../../models/gpt-oss-20b.md)

Tokens per second; beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower). Inputs identical within a table ([rules](../README.md)).

| Against | Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---:|---:|---:|---:|---:|
| [NInferno exact](../engines/ninferno-exact.md) | off | ×2.37 (1.97–4.89) · 12/12 | ×2.37 (1.26–6.68) · 12/12 | ×1.11 (1.03–2.99) · 12/12 | ×1.10 (1.02–1.19) · 10/10 | ×1.11 (1.02–1.19) · 10/10 |
| [NInferno exact](../engines/ninferno-exact.md) | off, long answers | – | – | ×1.11 (1.03–1.17) · 5/5 | ×1.10 (1.02–1.17) · 5/5 | ×1.11 (1.03–1.22) · 5/5 |
| [llama.cpp](../engines/llama.cpp.md) | off | ×1.25 (1.05–1.36) · 6/6 | ×1.17 (1.08–1.27) · 6/6 | ×1.17 (1.06–1.26) · 6/6 | ×1.20 (0.99–1.42) · 5/6 | ×1.47 (1.03–1.66) · 6/6 |
| [llama.cpp](../engines/llama.cpp.md) | off, KV 8 bits | ×1.20 · 1/1 | ×1.45 · 1/1 | ×1.22 · 1/1 | ×1.26 · 1/1 | ×1.53 · 1/1 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers | – | – | ×1.16 (1.08–1.25) · 6/6 | ×1.21 (1.01–1.42) · 6/6 | ×1.41 (1.05–1.71) · 6/6 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, KV 8 bits | – | – | ×1.21 · 1/1 | ×1.27 · 1/1 | ×1.57 · 1/1 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off | ×1.63 (1.21–2.25) · 6/6 | ×1.23 (1.07–1.38) · 6/6 | ×1.15 (1.04–1.31) · 6/6 | ×1.50 (1.17–1.80) · 6/6 | ×1.67 (1.21–2.13) · 5/5 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off, KV 8 bits | ×1.56 · 1/1 | ×1.47 · 1/1 | ×1.21 · 1/1 | ×1.55 · 1/1 | ×1.79 · 1/1 |
| [Ollama](../engines/ollama.md) | off | ×1.26 (1.07–1.38) · 6/6 | ×1.18 (1.08–1.29) · 6/6 | – | – | – |
| [Ollama](../engines/ollama.md) | off, KV 8 bits | ×1.22 · 1/1 | ×1.49 · 1/1 | – | – | – |
| [Ollama](../engines/ollama.md) | off, long answers | – | – | ×1.18 (1.07–1.29) · 6/6 | ×1.52 (1.01–2.32) · 6/6 | ×1.91 (1.05–3.12) · 6/6 |
| [Ollama](../engines/ollama.md) | off, long answers, KV 8 bits | – | – | ×1.25 · 1/1 | ×1.53 · 1/1 | ×1.90 · 1/1 |
| [vLLM](../engines/vllm.md) | off | ×1.27 (1.23–1.30) · 3/3 | ×1.12 (1.11–1.18) · 3/3 | ×1.08 (1.04–1.21) · 3/3 | ×1.08 (0.99–1.19) · 2/3 | ×1.07 (0.88–1.14) · 2/3 |
| [vLLM](../engines/vllm.md) | dflash ×7 | ×1.28 (1.22–1.29) · 3/3 | ×1.71 (1.67–2.09) · 3/3 | ×1.18 (0.97–1.36) · 2/3 | **×0.98** (0.76–1.00) · 0/3 | **×0.83** (0.65–0.87) · 0/3 |
| [SGLang](../engines/sglang.md) | off | ×11.32 (0.88–11.41) · 2/3 | ×1.52 (1.35–1.54) · 3/3 | ×1.31 (1.30–1.45) · 3/3 | ×1.39 (1.14–1.60) · 4/4 | ×1.46 (1.29–1.60) · 4/4 |
| [SGLang](../engines/sglang.md) | off, context 2048 | – | – | ×1.10 · 1/1 | ×1.14 · 1/1 | ×1.53 · 1/1 |
| [SGLang](../engines/sglang.md) | off, context 8192 | – | – | ×1.10 · 1/1 | – | – |
| [SGLang](../engines/sglang.md) | dflash ×7 | ×11.07 (0.87–11.15) · 2/3 | ×3.23 (3.18–3.98) · 3/3 | ×1.42 (1.32–1.54) · 3/3 | ×1.29 (1.09–1.52) · 3/3 | ×1.27 (1.07–1.37) · 3/3 |

## [RTX 5090](../gpus/rtx5090.md)

**gpt-oss-20b-MXFP4** ([`ggml-org/gpt-oss-20b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 25,349 | 10,883 ×2.33 | 19,656 ×1.29 | 11,254 ×2.25 | 19,178 ×1.32 |
| Decode @24K | 401 | 128 ×3.13 | 315 ×1.27 | 297 ×1.35 | 312 ×1.29 |
| C=1 | 454 | 395 ×1.15 | 360 ×1.26 | 346 ×1.31 |  |
| C=1 long answers | 453 | 394 ×1.15 | 363 ×1.25 |  | 353 ×1.29 |
| C=4 | 948 | 828 ×1.14 | 669 ×1.42 | 525 ×1.80 |  |
| C=4 long answers | 980 | 848 ×1.16 | 692 ×1.42 |  | 423 ×2.32 |
| C=8 | 1,281 | 1,072 ×1.19 | 843 ×1.52 | 602 ×2.13 |  |
| C=8 long answers | 1,347 | 1,104 ×1.22 | 787 ×1.71 |  | 432 ×3.12 |

**MXFP4** ([`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 24,697 | 10,450 ×2.36 | 20,092 ×1.23 | 28,078 **×0.88** |
| Decode @24K | 316 | 119 ×2.66 | 267 ×1.18 | 205 ×1.54 |
| C=1 | 347 | 317 ×1.10 | 286 ×1.21 | 265 ×1.31 |
| C=4 | 816 | 724 ×1.13 | 687 ×1.19 | 606 ×1.35 |
| C=8 | 1,129 | 964 ×1.17 | 991 ×1.14 | 809 ×1.40 |

**MXFP4** ([`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b)) · speculation dflash ×7 · KV 16 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 23,889 | 19,657 ×1.22 | 27,384 **×0.87** |
| Decode @24K | 373 | 178 ×2.09 | 93.7 ×3.98 |
| C=1 | 465 | 342 ×1.36 | 326 ×1.42 |
| C=4 | 1,061 | 1,083 **×0.98** | 823 ×1.29 |
| C=8 | 1,353 | 1,562 **×0.87** | 1,062 ×1.27 |

## [RTX 5070 Ti](../gpus/rtx5070ti.md)

**gpt-oss-20b-MXFP4** ([`ggml-org/gpt-oss-20b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 12,622 | 4,803 ×2.63 | 10,330 ×1.22 | 7,472 ×1.69 | 10,246 ×1.23 |
| Decode @24K | 233 | 107 ×2.18 | 197 ×1.18 | 192 ×1.21 | 192 ×1.21 |
| C=1 | 267 | 241 ×1.11 | 228 ×1.17 | 226 ×1.18 |  |
| C=1 long answers | 267 | 240 ×1.11 | 228 ×1.17 |  | 220 ×1.21 |
| C=4 | 531 | 485 ×1.10 | 436 ×1.22 | 351 ×1.51 |  |
| C=4 long answers | 554 | 502 ×1.10 | 450 ×1.23 |  | 314 ×1.76 |
| C=8 | 684 | 626 ×1.09 | 453 ×1.51 |  |  |
| C=8 long answers | 727 | 655 ×1.11 | 523 ×1.39 |  | 332 ×2.19 |

**gpt-oss-20b-MXFP4** ([`ggml-org/gpt-oss-20b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 12,465 | 10,420 ×1.20 | 7,985 ×1.56 | 10,252 ×1.22 |
| Decode @24K | 249 | 172 ×1.45 | 170 ×1.47 | 167 ×1.49 |
| C=1 | 267 | 219 ×1.22 | 221 ×1.21 |  |
| C=1 long answers | 267 | 221 ×1.21 |  | 213 ×1.25 |
| C=4 | 532 | 421 ×1.26 | 344 ×1.55 |  |
| C=4 long answers | 548 | 432 ×1.27 |  | 358 ×1.53 |
| C=8 | 683 | 446 ×1.53 | 381 ×1.79 |  |
| C=8 long answers | 719 | 457 ×1.57 |  | 378 ×1.90 |

**MXFP4** ([`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) |
|---|---:|---:|
| Prefill 24K | 11,612 | 4,468 ×2.60 |
| Decode @24K | 176 | 93.7 ×1.88 |
| C=1 | 195 | 182 ×1.07 |
| C=4 | 451 | 416 ×1.09 |
| C=8 | 612 | 554 ×1.11 |

## [RTX 4090](../gpus/rtx4090.md)

**gpt-oss-20b-MXFP4** ([`ggml-org/gpt-oss-20b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 17,120 | 8,512 ×2.01 | 12,554 ×1.36 | 9,143 ×1.87 | 12,428 ×1.38 |
| Decode @24K | 253 | 105 ×2.40 | 213 ×1.19 | 204 ×1.25 | 212 ×1.19 |
| C=1 | 290 | 264 ×1.10 | 244 ×1.19 | 246 ×1.18 |  |
| C=1 long answers | 290 | 264 ×1.10 | 244 ×1.19 |  | 243 ×1.19 |
| C=4 | 576 | 539 ×1.07 | 459 ×1.26 | 383 ×1.50 |  |
| C=4 long answers | 599 | 559 ×1.07 | 480 ×1.25 |  | 343 ×1.74 |
| C=8 | 772 | 699 ×1.10 | 464 ×1.66 | 437 ×1.77 |  |
| C=8 long answers | 811 | 733 ×1.11 | 577 ×1.40 |  | 334 ×2.43 |

**MXFP4** ([`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 16,379 | 6,885 ×2.38 | 12,567 ×1.30 | 1,436 ×11.41 |
| Decode @24K | 194 | 92.7 ×2.10 | 174 ×1.12 | 144 ×1.35 |
| C=1 | 216 | 195 ×1.11 | 200 ×1.08 | 166 ×1.30 |
| C=4 | 496 | 451 ×1.10 | 460 ×1.08 | 311 ×1.60 |
| C=8 | 682 | 606 ×1.13 | 640 ×1.07 | 425 ×1.60 |

**MXFP4** ([`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b)) · speculation dflash ×7 · KV 16 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 15,928 | 12,383 ×1.29 | 1,438 ×11.07 |
| Decode @24K | 230 | 134 ×1.71 | 72.3 ×3.18 |
| C=1 | 277 | 235 ×1.18 | 180 ×1.54 |
| C=4 | 649 | 652 **×1.00** | 428 ×1.52 |
| C=8 | 855 | 1,030 **×0.83** | 623 ×1.37 |

## [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md)

**gpt-oss-20b-MXFP4** ([`ggml-org/gpt-oss-20b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 4,925 | 2,434 ×2.02 | 3,872 ×1.27 | 4,078 ×1.21 | 3,840 ×1.28 |
| Decode @24K | 83.3 | 62.0 ×1.34 | 77.2 ×1.08 | 77.9 ×1.07 | 76.9 ×1.08 |
| C=1 | 97.1 | 94.3 ×1.03 | 91.6 ×1.06 | 92.2 ×1.05 |  |
| C=1 long answers | 97.1 | 94.2 ×1.03 | 90.2 ×1.08 |  | 90.6 ×1.07 |
| C=4 | 188 | 183 ×1.02 | 166 ×1.13 | 149 ×1.26 |  |
| C=4 long answers | 195 | 192 ×1.02 | 173 ×1.13 |  | 154 ×1.27 |
| C=8 | 245 | 239 ×1.02 | 193 ×1.27 | 165 ×1.49 |  |
| C=8 long answers | 261 | 253 ×1.03 | 186 ×1.41 |  | 161 ×1.63 |

**MXFP4** ([`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 4,690 | 1,977 ×2.37 |  |
| Decode @24K | 62.0 | 49.2 ×1.26 |  |
| C=1 | 69.2 | 67.5 ×1.03 |  |
| C=4 | 157 | 153 ×1.02 | 138 ×1.14 |
| C=8 | 212 | 206 ×1.03 | 139 ×1.53 |

**MXFP4** ([`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [SGLang](../engines/sglang.md) |
|---|---:|---:|
| C=1 (context 8192) | 69.2 | 62.7 ×1.10 |
| C=1 (context 2048) | 69.2 | 62.7 ×1.10 |
| C=4 (context 2048) | 157 | 139 ×1.14 |
| C=8 (context 2048) | 214 | 140 ×1.53 |

## [RTX 3090](../gpus/rtx3090.md)

**gpt-oss-20b-MXFP4** ([`ggml-org/gpt-oss-20b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 7,799 | 3,963 ×1.97 | 6,818 ×1.14 | 5,606 ×1.39 | 6,844 ×1.14 |
| Decode @24K | 210 | 78.4 ×2.68 | 180 ×1.17 | 179 ×1.17 | 181 ×1.16 |
| C=1 | 235 | 201 ×1.17 | 202 ×1.16 | 208 ×1.13 |  |
| C=1 long answers | 235 | 201 ×1.17 | 204 ×1.15 |  | 202 ×1.17 |
| C=4 | 451 | 378 ×1.19 | 380 ×1.19 | 300 ×1.50 |  |
| C=4 long answers | 463 | 394 ×1.17 | 387 ×1.20 |  | 358 ×1.29 |
| C=8 | 547 | 483 ×1.13 | 381 ×1.44 | 327 ×1.67 |  |
| C=8 long answers | 580 | 510 ×1.14 | 402 ×1.44 |  | 396 ×1.46 |

**MXFP4** ([`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 7,480 | 3,713 ×2.01 | 5,884 ×1.27 | 661 ×11.32 |
| Decode @24K | 167 | 71.4 ×2.33 | 150 ×1.11 | 110 ×1.52 |
| C=1 | 181 | 161 ×1.12 | 174 ×1.04 | 125 ×1.45 |
| C=4 | 397 | 339 ×1.17 | 400 **×0.99** | 278 ×1.43 |
| C=8 | 492 | 441 ×1.12 | 560 **×0.88** | 381 ×1.29 |

**MXFP4** ([`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b)) · speculation dflash ×7 · KV 16 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 7,347 | 5,733 ×1.28 | 659 ×11.15 |
| Decode @24K | 180 | 108 ×1.67 | 55.8 ×3.23 |
| C=1 | 208 | 215 **×0.97** | 158 ×1.32 |
| C=4 | 434 | 571 **×0.76** | 397 ×1.09 |
| C=8 | 543 | 831 **×0.65** | 509 ×1.07 |

## [Quadro GV100](../gpus/quadro-gv100.md)

**gpt-oss-20b-MXFP4** ([`ggml-org/gpt-oss-20b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 3,133 | 640 ×4.89 | 2,996 ×1.05 | 2,003 ×1.56 | 2,925 ×1.07 |
| Decode @24K | 127 | 19.1 ×6.68 | 118 ×1.08 | 92.4 ×1.38 | 117 ×1.09 |
| C=1 | 150 | 50.2 ×2.99 | 131 ×1.14 | 144 ×1.04 |  |
| C=1 long answers | 150 |  | 131 ×1.15 |  | 128 ×1.16 |
| C=4 | 257 |  | 260 **×0.99** | 220 ×1.17 |  |
| C=4 long answers | 263 |  | 261 ×1.01 |  | 260 ×1.01 |
| C=8 | 282 |  | 275 ×1.03 | 234 ×1.21 |  |
| C=8 long answers | 292 |  | 277 ×1.05 |  | 277 ×1.05 |

**MXFP4** ([`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) |
|---|---:|---:|
| Prefill 24K | 3,111 | 652 ×4.77 |
| Decode @24K | 106 | 19.5 ×5.42 |
| C=1 | 120 | 52.5 ×2.29 |

<sub>Measured 2026-11-27 – 2026-11-30 · [methodology](../../methodology.md)</sub>
