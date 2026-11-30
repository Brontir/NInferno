# Gemma 4 31B: NInferno against other engines

[`google/gemma-4-31B-it`](https://huggingface.co/google/gemma-4-31B-it) · [all comparisons](../README.md) · [NInferno with this model](../../models/gemma-4-31b-it.md)

Tokens per second; beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower). Inputs identical within a table ([rules](../README.md)).

| Against | Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---:|---:|---:|---:|---:|
| [NInferno exact](../engines/ninferno-exact.md) | off | ×2.73 (2.33–9.03) · 6/6 | ×2.43 (2.01–7.83) · 6/6 | ×1.12 (1.10–6.19) · 6/6 | ×1.24 · 1/1 | – |
| [NInferno exact](../engines/ninferno-exact.md) | off, long answers | – | – | ×1.12 (1.11–1.13) · 3/3 | ×1.26 · 1/1 | – |
| [llama.cpp](../engines/llama.cpp.md) | off | ×1.05 (0.94–1.21) · 2/4 | ×1.14 (0.96–1.17) · 3/4 | ×1.08 (1.01–1.12) · 4/4 | ×1.09 (0.93–1.26) · 1/2 | – |
| [llama.cpp](../engines/llama.cpp.md) | off, batch 512 | – | – | – | – | ×1.01 · 1/1 |
| [llama.cpp](../engines/llama.cpp.md) | off, context 8192 | – | – | ×1.07 (1.01–1.11) · 4/4 | – | – |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers | – | – | ×1.09 (1.01–1.11) · 4/4 | ×1.09 (0.93–1.25) · 1/2 | – |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, batch 512 | – | – | – | – | ×1.02 · 1/1 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, context 8192 | – | – | ×1.07 (1.01–1.11) · 4/4 | – | – |
| [Ollama](../engines/ollama.md) | off | ×1.09 (0.96–1.19) · 3/4 | ×1.14 (0.96–1.18) · 3/4 | – | – | – |
| [Ollama](../engines/ollama.md) | off, long answers | – | – | ×1.08 (1.01–1.12) · 4/4 | ×1.25 (0.93–1.56) · 1/2 | – |
| [Ollama](../engines/ollama.md) | off, long answers, context 8192 | – | – | ×1.10 (1.02–1.16) · 4/4 | – | – |
| [vLLM](../engines/vllm.md) | off | **×0.86** · 0/1 | ×1.18 · 1/1 | ×1.07 · 1/1 | – | – |
| [vLLM](../engines/vllm.md) | off, context 2048 | – | – | – | **×0.73** · 0/1 | – |
| [vLLM](../engines/vllm.md) | off, context 8192 | – | – | ×1.07 · 1/1 | – | – |
| [ninfer-all](../engines/ninfer-all.md) | off | **×0.97** (0.90–1.00) · 1/4 | **×1.00** (0.93–1.07) · 2/4 | ×1.02 (0.99–1.04) · 3/4 | **×0.97** (0.93–1.00) · 0/2 | – |

## [RTX 5090](../gpus/rtx5090.md)

**NVFP4** ([`RedHatAI/gemma-4-31B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-31B-it-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [vLLM](../engines/vllm.md) |
|---|---:|---:|---:|
| Prefill 24K | 5,073 | 1,858 ×2.73 | 5,919 **×0.86** |
| Decode @24K | 66.0 | 28.1 ×2.35 | 55.8 ×1.18 |
| C=1 | 72.5 | 64.9 ×1.12 | 67.9 ×1.07 |

**NVFP4** ([`RedHatAI/gemma-4-31B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-31B-it-NVFP4)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 72.4 | 68.0 ×1.07 |
| C=4 (context 2048) | 192 | 263 **×0.73** |

**gemma-4-31B_q4_0-it** ([`google/gemma-4-31B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 83.6 | 75.4 ×1.11 |  |
| C=1 long answers (context 8192) | 83.5 | 75.2 ×1.11 | 71.7 ×1.16 |

**gemma-4-31B_q4_0-it** ([`google/gemma-4-31B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) | [ninfer-all](../engines/ninfer-all.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 3,533 | 1,293 ×2.73 | 2,926 ×1.21 | 2,977 ×1.19 | 3,617 **×0.98** |
| Decode @24K | 75.0 | 30.0 ×2.50 | 64.3 ×1.17 | 63.8 ×1.18 | 74.5 ×1.01 |
| C=1 | 83.6 | 75.8 ×1.10 | 75.0 ×1.12 |  | 82.3 ×1.02 |
| C=1 long answers | 83.5 | 75.4 ×1.11 | 75.0 ×1.11 | 74.2 ×1.12 |  |
| C=4 | 293 | 236 ×1.24 | 233 ×1.26 |  | 293 **×1.00** |
| C=4 long answers | 292 | 231 ×1.26 | 234 ×1.25 | 187 ×1.56 |  |

## [RTX 4090](../gpus/rtx4090.md)

**gemma-4-31B_q4_0-it** ([`google/gemma-4-31B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) | [ninfer-all](../engines/ninfer-all.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 2,560 | 992 ×2.58 | 2,277 ×1.12 | 2,273 ×1.13 | 2,669 **×0.96** |
| Decode @24K | 44.2 | 22.0 ×2.01 | 38.6 ×1.14 | 38.6 ×1.15 | 44.6 **×0.99** |
| C=1 | 49.5 | 44.0 ×1.13 | 45.9 ×1.08 |  | 48.8 ×1.02 |
| C=1 long answers | 49.4 | 43.8 ×1.13 | 45.2 ×1.09 | 45.8 ×1.08 |  |

**gemma-4-31B_q4_0-it** ([`google/gemma-4-31B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 49.4 | 45.9 ×1.08 |  |
| C=1 long answers (context 8192) | 49.4 | 45.9 ×1.08 | 44.5 ×1.11 |

## [RTX 3090](../gpus/rtx3090.md)

**gemma-4-31B_q4_0-it** ([`google/gemma-4-31B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) | [ninfer-all](../engines/ninfer-all.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,162 | 498 ×2.33 | 1,190 **×0.98** | 1,210 **×0.96** | 1,298 **×0.90** |
| Decode @24K | 39.6 | 17.7 ×2.24 | 34.9 ×1.13 | 35.0 ×1.13 | 37.1 ×1.07 |
| C=1 | 44.0 | 39.6 ×1.11 | 41.1 ×1.07 |  | 42.3 ×1.04 |
| C=1 long answers | 44.0 | 39.3 ×1.12 | 40.6 ×1.08 | 41.0 ×1.07 |  |

**gemma-4-31B_q4_0-it** ([`google/gemma-4-31B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 44.0 | 41.3 ×1.06 |  |
| C=1 long answers (context 8192) | 44.0 | 41.2 ×1.07 | 40.3 ×1.09 |

## [Quadro GV100](../gpus/quadro-gv100.md)

**NVFP4** ([`RedHatAI/gemma-4-31B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-31B-it-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) |
|---|---:|---:|
| Prefill 24K | 542 | 67.8 ×8.01 |
| Decode @24K | 19.9 | 3.0 ×6.69 |
| C=1 | 22.7 | 4.6 ×4.93 |

**gemma-4-31B_q4_0-it** ([`google/gemma-4-31B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 28.9 | 28.8 ×1.01 |  |
| C=1 long answers (context 8192) | 28.9 | 28.6 ×1.01 | 28.2 ×1.02 |

**gemma-4-31B_q4_0-it** ([`google/gemma-4-31B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) | [ninfer-all](../engines/ninfer-all.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 573 | 63.5 ×9.03 | 609 **×0.94** | 547 ×1.05 | 571 ×1.00 |
| Decode @24K | 23.6 | 3.0 ×7.83 | 24.6 **×0.96** | 24.5 **×0.96** | 25.4 **×0.93** |
| C=1 | 28.9 | 4.7 ×6.19 | 28.7 ×1.01 |  | 29.1 **×0.99** |
| C=1 long answers | 28.9 |  | 28.6 ×1.01 | 28.5 ×1.01 |  |
| C=4 | 81.4 |  | 87.8 **×0.93** |  | 87.1 **×0.93** |
| C=4 long answers | 81.1 |  | 87.0 **×0.93** | 87.2 **×0.93** |  |

**gemma-4-31B_q4_0-it** ([`google/gemma-4-31B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits · prefill batch 512

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| C=8 | 98.2 | 97.4 ×1.01 |
| C=8 long answers | 97.8 | 96.3 ×1.02 |

## Not comparable

Measured, but left out of the comparison:

- Quadro GV100, gemma-4-31B_q4_0-it, speculation off, C=1 (context 8192): ik_llama.cpp wrote other than 512 tokens in 4 of 20 answers.
- RTX 5090, gemma-4-31B_q4_0-it, speculation off, C=1 (context 8192): ik_llama.cpp wrote other than 512 tokens in 4 of 20 answers.

## Same weight width, different formats

A looser comparison: NInferno on one weights file against engines on another file of the same model and nominal width (a GGUF Q4 against AWQ 4-bit or NVFP4), everything else as above. The formats differ in what they keep, so these numbers also measure the format.

| GPU | Width | Speculation | Measurement | Engine and weights: tok/s |
|---|---:|---|---|---|
| RTX 5090 | 4 | off | C=4 | NInferno gemma-4-31B_q4_0-it 293; NInferno exact gemma-4-31B_q4_0-it 236; llama.cpp gemma-4-31B_q4_0-it 233; vLLM NVFP4 253; ninfer-all gemma-4-31B_q4_0-it 293 |

<sub>Measured 2026-11-27 – 2026-11-30 · [methodology](../../methodology.md)</sub>
