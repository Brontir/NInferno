# Nemotron 3.5 Lightning 30B-A3B: NInferno against other engines

[`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16) · [all comparisons](../README.md) · [NInferno with this model](../../models/nemotron-3.5-lightning-30b-a3b.md)

Tokens per second; beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower). Inputs identical within a table ([rules](../README.md)).

| Against | Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---:|---:|---:|---:|---:|
| [NInferno exact](../engines/ninferno-exact.md) | off | ×1.68 (0.40–5.61) · 7/8 | ×2.95 (2.58–6.17) · 8/8 | ×1.04 (1.01–2.93) · 8/8 | ×1.04 (1.03–1.10) · 6/6 | ×1.05 (1.04–1.07) · 6/6 |
| [NInferno exact](../engines/ninferno-exact.md) | off, long answers | – | – | ×1.06 (1.03–1.09) · 3/3 | ×1.08 (1.04–1.10) · 3/3 | ×1.07 (1.04–1.08) · 3/3 |
| [llama.cpp](../engines/llama.cpp.md) | off | ×1.07 (1.05–1.15) · 5/5 | ×1.18 (0.97–1.25) · 4/5 | ×1.19 (1.09–1.29) · 5/5 | ×1.38 (1.11–1.46) · 5/5 | ×1.50 (1.16–1.59) · 5/5 |
| [llama.cpp](../engines/llama.cpp.md) | off, context 8192 | – | – | ×1.18 (1.08–1.29) · 4/4 | – | – |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers | – | – | ×1.20 (1.12–1.32) · 5/5 | ×1.39 (1.11–1.45) · 5/5 | ×1.55 (1.15–1.60) · 5/5 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, context 8192 | – | – | ×1.17 (1.09–1.27) · 4/4 | – | – |
| [Ollama](../engines/ollama.md) | off | ×1.09 (1.07–1.20) · 5/5 | ×1.18 (0.98–1.26) · 4/5 | – | – | – |
| [Ollama](../engines/ollama.md) | off, long answers | – | – | ×1.19 (1.10–1.29) · 5/5 | ×2.46 (1.13–3.47) · 5/5 | ×2.89 (1.17–4.37) · 5/5 |
| [Ollama](../engines/ollama.md) | off, long answers, context 8192 | – | – | ×1.35 (1.11–1.43) · 4/4 | – | – |
| [vLLM](../engines/vllm.md) | off | **×0.77** (0.74–0.92) · 0/3 | ×1.12 (1.02–1.21) · 3/3 | ×1.14 (1.05–1.29) · 3/3 | ×1.07 (0.94–1.21) · 2/3 | ×1.01 (0.87–1.12) · 2/3 |
| [vLLM](../engines/vllm.md) | off, context 8192 | – | – | ×1.09 (1.05–1.14) · 2/2 | – | – |
| [SGLang](../engines/sglang.md) | off | **×0.72** (0.67–0.89) · 0/3 | ×1.12 (1.03–1.18) · 3/3 | ×1.14 (1.05–1.23) · 3/3 | ×1.28 (1.13–1.43) · 3/3 | ×1.45 (1.14–1.77) · 3/3 |

## [RTX 5090](../gpus/rtx5090.md)

**NVFP4** ([`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 15,616 | 10,548 ×1.48 | 21,187 **×0.74** | 21,696 **×0.72** |
| Decode @24K | 439 | 129 ×3.41 | 363 ×1.21 | 372 ×1.18 |
| C=1 | 463 | 452 ×1.02 | 357 ×1.29 | 377 ×1.23 |
| C=4 | 1,021 | 966 ×1.06 | 846 ×1.21 | 797 ×1.28 |
| C=8 | 1,288 | 1,198 ×1.07 | 1,151 ×1.12 | 1,133 ×1.14 |

**NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS** ([`unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| Prefill 24K | 19,431 | 18,111 ×1.07 | 17,459 ×1.11 |
| Decode @24K | 416 | 333 ×1.25 | 329 ×1.26 |
| C=1 | 437 | 339 ×1.29 |  |
| C=1 long answers | 436 | 331 ×1.32 | 338 ×1.29 |
| C=4 | 975 | 666 ×1.46 |  |
| C=4 long answers | 976 | 673 ×1.45 | 281 ×3.47 |
| C=8 | 1,164 | 738 ×1.58 |  |
| C=8 long answers | 1,171 | 742 ×1.58 | 268 ×4.37 |

**NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_XL** ([`unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 18,750 | 8,153 ×2.30 | 17,442 ×1.08 | 17,254 ×1.09 |
| Decode @24K | 388 | 121 ×3.20 | 313 ×1.24 | 311 ×1.25 |
| C=1 | 406 | 372 ×1.09 | 320 ×1.27 |  |
| C=1 long answers | 405 | 370 ×1.09 | 317 ×1.28 | 316 ×1.28 |
| C=4 | 864 | 787 ×1.10 | 609 ×1.42 |  |
| C=4 long answers | 864 | 785 ×1.10 | 613 ×1.41 | 344 ×2.51 |
| C=8 | 1,016 | 956 ×1.06 | 721 ×1.41 |  |
| C=8 long answers | 1,021 | 955 ×1.07 | 657 ×1.55 | 348 ×2.94 |

**NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_XL** ([`unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 406 | 314 ×1.29 |  |
| C=1 long answers (context 8192) | 404 | 319 ×1.27 | 282 ×1.43 |

## [RTX 4090](../gpus/rtx4090.md)

**NVFP4** ([`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 11,463 | 8,050 ×1.42 | 14,965 **×0.77** | 17,007 **×0.67** |
| Decode @24K | 281 | 104 ×2.70 | 252 ×1.12 | 250 ×1.12 |
| C=1 | 288 | 280 ×1.03 | 253 ×1.14 | 252 ×1.14 |
| C=4 | 628 | 608 ×1.03 | 587 ×1.07 | 438 ×1.43 |
| C=8 | 784 | 749 ×1.05 | 775 ×1.01 | 444 ×1.77 |

**NVFP4** ([`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 287 | 253 ×1.14 |

**NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS** ([`unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 15,832 | 7,364 ×2.15 | 13,739 ×1.15 | 13,196 ×1.20 |
| Decode @24K | 261 | 101 ×2.58 | 222 ×1.18 | 222 ×1.18 |
| C=1 | 270 | 263 ×1.03 | 226 ×1.19 |  |
| C=1 long answers | 269 | 262 ×1.03 | 225 ×1.20 | 227 ×1.19 |
| C=4 | 610 | 590 ×1.03 | 442 ×1.38 |  |
| C=4 long answers | 611 | 590 ×1.04 | 440 ×1.39 | 249 ×2.46 |
| C=8 | 758 | 731 ×1.04 | 475 ×1.59 |  |
| C=8 long answers | 762 | 733 ×1.04 | 477 ×1.60 | 264 ×2.89 |

**NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS** ([`unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 271 | 225 ×1.20 |  |
| C=1 long answers (context 8192) | 271 | 226 ×1.20 | 190 ×1.42 |

## [RTX 3090](../gpus/rtx3090.md)

**NVFP4** ([`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 6,089 | 4,050 ×1.50 | 6,590 **×0.92** | 6,855 **×0.89** |
| Decode @24K | 225 | 78.7 ×2.85 | 220 ×1.02 | 218 ×1.03 |
| C=1 | 231 | 229 ×1.01 | 220 ×1.05 | 221 ×1.05 |
| C=4 | 490 | 475 ×1.03 | 522 **×0.94** | 435 ×1.13 |
| C=8 | 598 | 574 ×1.04 | 687 **×0.87** | 412 ×1.45 |

**NVFP4** ([`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 231 | 220 ×1.05 |

**NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS** ([`unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 7,421 | 3,993 ×1.86 | 7,095 ×1.05 | 6,953 ×1.07 |
| Decode @24K | 219 | 77.2 ×2.84 | 196 ×1.12 | 196 ×1.12 |
| C=1 | 227 | 215 ×1.06 | 198 ×1.15 |  |
| C=1 long answers | 227 | 214 ×1.06 | 198 ×1.15 | 199 ×1.14 |
| C=4 | 485 | 453 ×1.07 | 373 ×1.30 |  |
| C=4 long answers | 486 | 452 ×1.08 | 371 ×1.31 | 274 ×1.77 |
| C=8 | 589 | 551 ×1.07 | 393 ×1.50 |  |
| C=8 long answers | 592 | 550 ×1.08 | 393 ×1.51 | 277 ×2.14 |

**NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS** ([`unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 227 | 195 ×1.16 |  |
| C=1 long answers (context 8192) | 226 | 198 ×1.14 | 176 ×1.28 |

## [Quadro GV100](../gpus/quadro-gv100.md)

**NVFP4** ([`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) |
|---|---:|---:|
| Prefill 24K | 234 | 592 **×0.40** |
| Decode @24K | 54.1 | 17.8 ×3.04 |
| C=1 | 54.6 | 41.7 ×1.31 |

**NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_XL** ([`unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,363 | 600 ×5.61 | 3,184 ×1.06 | 3,111 ×1.08 |
| Decode @24K | 113 | 18.2 ×6.17 | 117 **×0.97** | 115 **×0.98** |
| C=1 | 130 | 44.2 ×2.93 | 119 ×1.09 |  |
| C=1 long answers | 129 |  | 116 ×1.12 | 117 ×1.10 |
| C=4 | 256 |  | 230 ×1.11 |  |
| C=4 long answers | 256 |  | 229 ×1.11 | 226 ×1.13 |
| C=8 | 285 |  | 247 ×1.16 |  |
| C=8 long answers | 285 |  | 247 ×1.15 | 243 ×1.17 |

**NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_XL** ([`unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 129 | 119 ×1.08 |  |
| C=1 long answers (context 8192) | 130 | 119 ×1.09 | 117 ×1.11 |

<sub>Measured 2026-11-27 – 2026-11-30 · [methodology](../../methodology.md)</sub>
