# Muse Glimmer 30B: NInferno against other engines

[`meta-models/Muse-Glimmer-30B`](https://huggingface.co/meta-models/Muse-Glimmer-30B) · [all comparisons](../README.md) · [NInferno with this model](../../models/muse-glimmer-30b.md)

Tokens per second; beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower). Inputs identical within a table ([rules](../README.md)).

| Against | Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---:|---:|---:|---:|---:|
| [NInferno exact](../engines/ninferno-exact.md) | off | ×3.36 (2.92–12.56) · 6/6 | ×2.15 (1.38–8.55) · 6/6 | ×1.22 (1.09–6.68) · 6/6 | ×1.23 (1.14–1.39) · 5/5 | ×1.32 (1.13–1.47) · 5/5 |
| [NInferno exact](../engines/ninferno-exact.md) | off, long answers | – | – | ×1.19 (1.10–1.33) · 5/5 | ×1.24 (1.14–1.40) · 5/5 | ×1.33 (1.14–1.48) · 5/5 |
| [llama.cpp](../engines/llama.cpp.md) | off | ×1.02 (0.95–1.15) · 6/9 | ×1.06 (0.98–1.13) · 8/9 | ×1.07 (1.01–1.14) · 9/9 | ×1.14 (0.95–1.41) · 8/9 | ×1.32 (0.93–1.48) · 7/9 |
| [llama.cpp](../engines/llama.cpp.md) | off, KV 8 bits | ×1.14 · 1/1 | ×1.16 · 1/1 | ×1.06 · 1/1 | ×1.21 · 1/1 | ×1.09 · 1/1 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers | – | – | ×1.05 (1.01–1.14) · 9/9 | ×1.13 (0.95–1.41) · 8/9 | ×1.23 (1.00–1.48) · 9/9 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, KV 8 bits | – | – | ×1.06 · 1/1 | ×1.21 · 1/1 | ×1.35 · 1/1 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off | ×1.12 (1.02–2.71) · 9/9 | ×1.15 (1.03–1.27) · 9/9 | – | – | – |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off, KV 8 bits | ×1.15 · 1/1 | ×1.18 · 1/1 | – | – | – |
| [Ollama](../engines/ollama.md) | off | ×1.02 (0.97–1.13) · 7/9 | ×1.06 (0.98–1.13) · 8/9 | – | – | – |
| [Ollama](../engines/ollama.md) | off, KV 8 bits | ×1.15 · 1/1 | ×1.18 · 1/1 | – | – | – |
| [Ollama](../engines/ollama.md) | off, long answers | – | – | ×1.06 (1.01–1.15) · 9/9 | ×1.26 (0.96–1.42) · 8/9 | ×1.35 (1.07–1.72) · 9/9 |
| [Ollama](../engines/ollama.md) | off, long answers, KV 8 bits | – | – | ×1.08 · 1/1 | ×1.22 · 1/1 | ×1.37 · 1/1 |

## [RTX 5090](../gpus/rtx5090.md)

**Muse-Glimmer-30B-UD-IQ3_XXS** ([`unsloth/Muse-Glimmer-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 4,227 | 4,244 **×1.00** | 3,946 ×1.07 | 4,163 ×1.02 |
| Decode @24K | 99.1 | 94.8 ×1.04 | 84.7 ×1.17 | 93.7 ×1.06 |
| C=1 | 102 | 99.4 ×1.03 |  |  |
| C=1 long answers | 102 | 99.8 ×1.02 |  | 96.9 ×1.05 |
| C=4 | 357 | 307 ×1.16 |  |  |
| C=4 long answers | 357 | 306 ×1.17 |  | 264 ×1.35 |
| C=8 | 521 | 459 ×1.14 |  |  |
| C=8 long answers | 522 | 456 ×1.14 |  | 305 ×1.71 |

**Muse-Glimmer-30B-UD-Q4_K_XL** ([`unsloth/Muse-Glimmer-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 4,439 | 1,327 ×3.35 | 4,331 ×1.02 | 3,952 ×1.12 | 4,438 ×1.00 |
| Decode @24K | 91.8 | 38.6 ×2.38 | 83.7 ×1.10 | 77.8 ×1.18 | 83.6 ×1.10 |
| C=1 | 94.3 | 79.6 ×1.19 | 87.8 ×1.07 |  |  |
| C=1 long answers | 94.3 | 79.4 ×1.19 | 87.9 ×1.07 |  | 87.3 ×1.08 |
| C=4 | 355 | 255 ×1.39 | 313 ×1.14 |  |  |
| C=4 long answers | 355 | 253 ×1.40 | 313 ×1.13 |  | 269 ×1.32 |
| C=8 | 534 | 364 ×1.47 | 371 ×1.44 |  |  |
| C=8 long answers | 533 | 360 ×1.48 | 483 ×1.10 |  | 311 ×1.71 |

## [RTX 5070 Ti](../gpus/rtx5070ti.md)

**Muse-Glimmer-30B-UD-IQ3_XXS** ([`unsloth/Muse-Glimmer-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 2,296 | 611 ×3.76 | 1,995 ×1.15 | 1,959 ×1.17 | 2,024 ×1.13 |
| Decode @24K | 59.2 | 28.4 ×2.09 | 52.9 ×1.12 | 49.3 ×1.20 | 54.1 ×1.09 |
| C=1 | 60.0 | 45.1 ×1.33 | 55.5 ×1.08 |  |  |
| C=1 long answers | 60.0 | 45.0 ×1.33 | 57.0 ×1.05 |  | 56.6 ×1.06 |
| C=4 | 201 | 153 ×1.31 | 166 ×1.21 |  |  |
| C=4 long answers | 200 | 152 ×1.32 | 169 ×1.19 |  | 155 ×1.29 |
| C=8 | 290 | 224 ×1.30 | 220 ×1.32 |  |  |
| C=8 long answers | 289 | 223 ×1.30 | 272 ×1.06 |  | 238 ×1.21 |

**Muse-Glimmer-30B-UD-IQ3_XXS** ([`unsloth/Muse-Glimmer-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,307 | 2,027 ×1.14 | 2,012 ×1.15 | 2,003 ×1.15 |
| Decode @24K | 58.9 | 50.5 ×1.16 | 50.0 ×1.18 | 50.0 ×1.18 |
| C=1 | 59.8 | 56.4 ×1.06 |  |  |
| C=1 long answers | 59.8 | 56.3 ×1.06 |  | 55.1 ×1.08 |
| C=4 | 200 | 165 ×1.21 |  |  |
| C=4 long answers | 200 | 165 ×1.21 |  | 163 ×1.22 |
| C=8 | 289 | 265 ×1.09 |  |  |
| C=8 long answers | 289 | 214 ×1.35 |  | 211 ×1.37 |

## [RTX 4090](../gpus/rtx4090.md)

**Muse-Glimmer-30B-UD-IQ3_XXS** ([`unsloth/Muse-Glimmer-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,485 | 3,260 ×1.07 | 3,108 ×1.12 | 3,224 ×1.08 |
| Decode @24K | 65.6 | 62.7 ×1.05 | 58.5 ×1.12 | 62.5 ×1.05 |
| C=1 | 66.9 | 65.7 ×1.02 |  |  |
| C=1 long answers | 67.0 | 65.7 ×1.02 |  | 65.1 ×1.03 |
| C=4 | 240 | 218 ×1.10 |  |  |
| C=4 long answers | 240 | 217 ×1.10 |  | 190 ×1.26 |
| C=8 | 369 | 255 ×1.45 |  |  |
| C=8 long answers | 368 | 253 ×1.46 |  | 217 ×1.70 |

**Muse-Glimmer-30B-UD-Q4_K_XL** ([`unsloth/Muse-Glimmer-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 3,611 | 1,071 ×3.37 | 3,399 ×1.06 | 3,135 ×1.15 | 3,386 ×1.07 |
| Decode @24K | 57.0 | 29.9 ×1.91 | 52.4 ×1.09 | 49.8 ×1.14 | 52.4 ×1.09 |
| C=1 | 58.0 | 53.0 ×1.09 | 54.4 ×1.07 |  |  |
| C=1 long answers | 58.0 | 52.9 ×1.10 | 54.3 ×1.07 |  | 54.2 ×1.07 |
| C=4 | 217 | 178 ×1.22 | 193 ×1.12 |  |  |
| C=4 long answers | 216 | 177 ×1.22 | 193 ×1.12 |  | 171 ×1.26 |
| C=8 | 343 | 260 ×1.32 | 231 ×1.48 |  |  |
| C=8 long answers | 342 | 258 ×1.33 | 231 ×1.48 |  | 199 ×1.72 |

## [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md)

**Muse-Glimmer-30B-UD-IQ3_XXS** ([`unsloth/Muse-Glimmer-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 950 | 325 ×2.92 | 928 ×1.02 | 886 ×1.07 | 922 ×1.03 |
| Decode @24K | 21.2 | 15.4 ×1.38 | 20.4 ×1.04 | 19.9 ×1.07 | 20.4 ×1.04 |
| C=1 | 21.6 | 19.5 ×1.10 | 21.4 ×1.01 |  |  |
| C=1 long answers | 21.6 | 19.5 ×1.11 | 21.3 ×1.01 |  | 21.3 ×1.01 |
| C=4 | 80.0 | 70.3 ×1.14 | 76.1 ×1.05 |  |  |
| C=4 long answers | 79.9 | 70.1 ×1.14 | 76.1 ×1.05 |  | 73.0 ×1.10 |
| C=8 | 122 | 108 ×1.13 | 123 **×0.99** |  |  |
| C=8 long answers | 122 | 107 ×1.14 | 122 ×1.00 |  | 114 ×1.07 |

## [RTX 3090](../gpus/rtx3090.md)

**Muse-Glimmer-30B-UD-IQ3_XXS** ([`unsloth/Muse-Glimmer-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,546 | 1,580 **×0.98** | 1,521 ×1.02 | 1,570 **×0.98** |
| Decode @24K | 53.8 | 47.6 ×1.13 | 42.3 ×1.27 | 47.5 ×1.13 |
| C=1 | 55.0 | 48.2 ×1.14 |  |  |
| C=1 long answers | 55.0 | 48.4 ×1.14 |  | 47.8 ×1.15 |
| C=4 | 183 | 130 ×1.41 |  |  |
| C=4 long answers | 184 | 130 ×1.41 |  | 130 ×1.42 |
| C=8 | 240 | 215 ×1.12 |  |  |
| C=8 long answers | 240 | 178 ×1.35 |  | 177 ×1.35 |

**Muse-Glimmer-30B-UD-Q4_K_XL** ([`unsloth/Muse-Glimmer-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,625 | 491 ×3.31 | 1,610 ×1.01 | 1,480 ×1.10 | 1,618 ×1.00 |
| Decode @24K | 49.6 | 22.4 ×2.21 | 46.8 ×1.06 | 43.2 ×1.15 | 46.9 ×1.06 |
| C=1 | 50.8 | 40.5 ×1.25 | 47.6 ×1.07 |  |  |
| C=1 long answers | 50.7 | 40.4 ×1.26 | 47.9 ×1.06 |  | 47.5 ×1.07 |
| C=4 | 163 | 133 ×1.23 | 171 **×0.95** |  |  |
| C=4 long answers | 163 | 132 ×1.24 | 171 **×0.95** |  | 170 **×0.96** |
| C=8 | 250 | 189 ×1.32 | 269 **×0.93** |  |  |
| C=8 long answers | 251 | 187 ×1.34 | 203 ×1.23 |  | 200 ×1.25 |

## [Quadro GV100](../gpus/quadro-gv100.md)

**Muse-Glimmer-30B-UD-Q4_K_XL** ([`unsloth/Muse-Glimmer-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 970 | 77.2 ×12.56 | 1,019 **×0.95** | 358 ×2.71 | 997 **×0.97** |
| Decode @24K | 31.8 | 3.7 ×8.55 | 32.4 **×0.98** | 30.8 ×1.03 | 32.3 **×0.98** |
| C=1 | 34.8 | 5.2 ×6.68 | 33.2 ×1.05 |  |  |
| C=1 long answers | 34.8 |  | 33.2 ×1.05 |  | 33.0 ×1.06 |
| C=4 | 109 |  | 90.3 ×1.21 |  |  |
| C=4 long answers | 109 |  | 89.7 ×1.22 |  | 89.5 ×1.22 |
| C=8 | 156 |  | 115 ×1.35 |  |  |
| C=8 long answers | 155 |  | 114 ×1.36 |  | 132 ×1.17 |

## Not comparable

Measured, but left out of the comparison:

- Quadro GV100, Muse-Glimmer-30B-UD-Q4_K_XL, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- Quadro GV100, Muse-Glimmer-30B-UD-Q4_K_XL, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- Quadro GV100, Muse-Glimmer-30B-UD-Q4_K_XL, speculation off, C=8: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- RTX 3090, Muse-Glimmer-30B-UD-IQ3_XXS, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- RTX 3090, Muse-Glimmer-30B-UD-IQ3_XXS, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- RTX 3090, Muse-Glimmer-30B-UD-IQ3_XXS, speculation off, C=8: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- RTX 3090, Muse-Glimmer-30B-UD-Q4_K_XL, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- RTX 3090, Muse-Glimmer-30B-UD-Q4_K_XL, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- RTX 3090, Muse-Glimmer-30B-UD-Q4_K_XL, speculation off, C=8: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- RTX 4060 Ti 16 GB, Muse-Glimmer-30B-UD-IQ3_XXS, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- RTX 4060 Ti 16 GB, Muse-Glimmer-30B-UD-IQ3_XXS, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- RTX 4090, Muse-Glimmer-30B-UD-IQ3_XXS, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- RTX 4090, Muse-Glimmer-30B-UD-IQ3_XXS, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- RTX 4090, Muse-Glimmer-30B-UD-IQ3_XXS, speculation off, C=8: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- RTX 4090, Muse-Glimmer-30B-UD-Q4_K_XL, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- RTX 4090, Muse-Glimmer-30B-UD-Q4_K_XL, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- RTX 4090, Muse-Glimmer-30B-UD-Q4_K_XL, speculation off, C=8: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- RTX 5070 Ti, Muse-Glimmer-30B-UD-IQ3_XXS, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- RTX 5070 Ti, Muse-Glimmer-30B-UD-IQ3_XXS, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- RTX 5070 Ti, Muse-Glimmer-30B-UD-IQ3_XXS, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- RTX 5070 Ti, Muse-Glimmer-30B-UD-IQ3_XXS, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- RTX 5070 Ti, Muse-Glimmer-30B-UD-IQ3_XXS, speculation off, C=8: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- RTX 5090, Muse-Glimmer-30B-UD-IQ3_XXS, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- RTX 5090, Muse-Glimmer-30B-UD-IQ3_XXS, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- RTX 5090, Muse-Glimmer-30B-UD-IQ3_XXS, speculation off, C=8: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- RTX 5090, Muse-Glimmer-30B-UD-Q4_K_XL, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- RTX 5090, Muse-Glimmer-30B-UD-Q4_K_XL, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- RTX 5090, Muse-Glimmer-30B-UD-Q4_K_XL, speculation off, C=8: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.

<sub>Measured 2026-11-27 – 2026-11-29 · [methodology](../../methodology.md)</sub>
