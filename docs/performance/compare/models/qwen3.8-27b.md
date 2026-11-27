# Qwen3.8-27B: NInferno against other engines

[`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) · [all comparisons](../README.md) · [NInferno with this model](../../models/qwen3.8-27b.md)

Tokens per second; beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower). Inputs identical within a table ([rules](../README.md)).

| Against | Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---:|---:|---:|---:|---:|
| [llama.cpp](../engines/llama.cpp.md) | off | ×1.13 (0.46–1.16) · 8/9 | ×1.13 (1.03–1.69) · 9/9 | ×1.13 (1.04–1.86) · 9/9 | ×1.30 (1.16–1.97) · 8/8 | ×1.23 (1.14–1.59) · 3/3 |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3 | ×1.21 (1.12–1.22) · 4/4 | ×1.17 (1.13–1.34) · 4/4 | ×1.24 (1.16–1.38) · 4/4 | ×1.28 (1.09–1.35) · 4/4 | ×1.60 (1.58–1.62) · 2/2 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off | ×1.23 (1.08–1.47) · 6/6 | ×1.14 (1.05–1.29) · 6/6 | ×1.17 (1.06–1.30) · 6/6 | ×2.30 (1.83–2.79) · 6/6 | ×3.05 (2.42–3.13) · 3/3 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | mtp ×3 | ×1.78 (1.76–1.79) · 2/2 | ×1.46 (1.38–1.54) · 2/2 | ×1.52 (1.42–1.63) · 2/2 | – | – |
| [Ollama](../engines/ollama.md) | off | ×1.13 (0.47–1.15) · 8/9 | ×1.09 (1.03–1.66) · 9/9 | – | – | – |

## [RTX 5090](../gpus/rtx5090.md)

**Qwen3.8-27B-UD-Q4_K_XL** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 4,216 | 3,705 ×1.14 | 2,876 ×1.47 | 3,714 ×1.13 |
| Decode @24K | 78.6 | 67.8 ×1.16 | 69.2 ×1.14 | 72.8 ×1.08 |
| C=1 | 83.9 | 77.0 ×1.09 | 72.8 ×1.15 |  |
| C=1 long answers |  | 77.6 |  | 76.7 |
| C=4 | 302 | 252 ×1.20 | 136 ×2.22 |  |
| C=4 long answers |  | 252 |  | 108 |
| C=8 | 453 | 368 ×1.23 | 149 ×3.05 |  |
| C=8 long answers |  | 372 |  | 116 |

**Qwen3.8-27B-UD-Q4_K_XL** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 4,210 | 3,451 ×1.22 | 2,397 ×1.76 |
| Decode @24K | 202 | 173 ×1.17 | 131 ×1.54 |
| C=1 | 204 | 164 ×1.24 | 125 ×1.63 |
| C=4 | 567 | 428 ×1.33 |  |
| C=8 | 844 | 519 ×1.62 |  |

## [RTX 5070 Ti](../gpus/rtx5070ti.md)

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,047 | 1,762 ×1.16 | 1,666 ×1.23 | 1,783 ×1.15 |
| Decode @24K | 59.0 | 53.3 ×1.11 | 51.2 ×1.15 | 53.9 ×1.09 |
| C=1 | 65.2 | 57.8 ×1.13 | 55.2 ×1.18 |  |
| C=1 long answers |  | 58.3 |  | 58.5 |
| C=4 | 225 | 154 ×1.46 | 91.5 ×2.46 |  |
| C=4 long answers |  | 159 |  | 99.1 |

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| Prefill 24K | 2,047 | 1,689 ×1.21 |
| Decode @24K | 146 | 109 ×1.34 |
| C=1 | 145 | 105 ×1.38 |
| C=4 | 325 | 263 ×1.23 |

## [RTX 4090](../gpus/rtx4090.md)

**Qwen3.8-27B-UD-Q4_K_XL** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,374 | 2,928 ×1.15 | 2,328 ×1.45 | 2,964 ×1.14 |
| Decode @24K | 47.8 | 44.5 ×1.07 | 43.5 ×1.10 | 44.5 ×1.07 |
| C=1 | 51.3 | 47.3 ×1.09 | 46.0 ×1.12 |  |
| C=4 | 182 | 153 ×1.20 | 99.8 ×1.83 |  |
| C=8 | 280 | 176 ×1.59 | 116 ×2.42 |  |

**Qwen3.8-27B-UD-Q4_K_XL** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 3,359 | 2,796 ×1.20 | 1,872 ×1.79 |
| Decode @24K | 123 | 105 ×1.17 | 88.7 ×1.38 |
| C=1 | 126 | 101 ×1.25 | 89.0 ×1.42 |
| C=4 | 368 | 272 ×1.35 |  |
| C=8 | 565 | 358 ×1.58 |  |

## [RTX 4070 Ti](../gpus/rtx4070ti.md)

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,658 | 1,473 ×1.13 | 1,357 ×1.22 | 1,468 ×1.13 |
| Decode @24K | 48.7 | 40.4 ×1.21 | 37.8 ×1.29 | 44.7 ×1.09 |
| C=1 | 56.9 | 49.6 ×1.15 | 47.0 ×1.21 |  |
| C=1 long answers |  | 50.2 |  | 51.2 |
| C=4 | 189 | 136 ×1.39 | 84.3 ×2.25 |  |
| C=4 long answers |  | 134 |  | 109 |

## [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md)

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| Prefill 24K | 942 | 826 ×1.14 | 835 ×1.13 |
| Decode @24K | 21.8 | 20.7 ×1.05 | 20.7 ×1.05 |
| C=1 | 24.5 | 23.1 ×1.06 |  |
| C=4 | 84.4 | 70.4 ×1.20 |  |

## [RTX 3090](../gpus/rtx3090.md)

**Qwen3.8-27B-UD-Q4_K_XL** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,564 | 1,449 ×1.08 | 1,288 ×1.21 | 1,473 ×1.06 |
| Decode @24K | 41.2 | 39.9 ×1.03 | 39.3 ×1.05 | 39.9 ×1.03 |
| C=1 | 44.0 | 42.3 ×1.04 | 41.3 ×1.06 |  |
| C=4 | 154 | 132 ×1.16 | 65.1 ×2.36 |  |
| C=8 | 222 | 194 ×1.14 | 70.7 ×3.13 |  |

**Qwen3.8-27B-UD-Q4_K_XL** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| Prefill 24K | 1,561 | 1,393 ×1.12 |
| Decode @24K | 106 | 93.6 ×1.13 |
| C=1 | 104 | 89.0 ×1.16 |
| C=4 | 262 | 241 ×1.09 |

## [RTX 3060](../gpus/rtx3060.md)

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 570 | 544 ×1.05 | 527 ×1.08 | 550 ×1.04 |
| Decode @24K | 25.6 | 22.5 ×1.13 | 20.1 ×1.27 | 22.8 ×1.12 |
| C=1 | 28.3 | 24.5 ×1.15 | 21.7 ×1.30 |  |
| C=1 long answers |  | 24.8 |  | 24.7 |
| C=4 | 94.5 | 54.4 ×1.74 | 33.9 ×2.79 |  |
| C=4 long answers |  | 54.9 |  | 50.0 |

## [RTX 2080 Ti](../gpus/rtx2080ti.md)

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| Prefill 24K | 663 | 637 ×1.04 | 650 ×1.02 |
| Decode @24K | 40.3 | 23.8 ×1.69 | 24.3 ×1.66 |
| C=1 | 46.4 | 25.0 ×1.86 |  |
| C=4 | 119 | 60.1 ×1.97 |  |
| C=4 long answers |  | 61.2 | 46.7 |

## [Quadro GV100](../gpus/quadro-gv100.md)

**Qwen3.8-27B-UD-Q4_K_XL** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| Prefill 24K | 410 | 895 **×0.46** | 881 **×0.47** |
| Decode @24K | 27.9 | 20.1 ×1.39 | 25.6 ×1.09 |
| C=1 | 28.7 | 25.0 ×1.15 |  |

## Not comparable

Measured, but the inputs or outputs differed, so no ratio is given:

- RTX 2080 Ti, Qwen3.8-27B-UD-IQ2_XXS, speculation off, C=1 long answers: Ollama ended 1 of 20 answers before 512 tokens.

<sub>Measured 2026-11-27 · [methodology](../../methodology.md)</sub>
