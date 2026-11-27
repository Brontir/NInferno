# Qwen3.5-9B: NInferno against other engines

[`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) · [all comparisons](../README.md) · [NInferno with this model](../../models/qwen3.5-9b.md)

Tokens per second; beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower). Inputs identical within a table ([rules](../README.md)).

| Against | Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---:|---:|---:|---:|---:|
| [llama.cpp](../engines/llama.cpp.md) | off | ×1.09 (0.44–1.18) · 8/9 | ×1.10 (1.05–1.34) · 9/9 | ×1.11 (1.06–1.17) · 9/9 | ×1.38 (1.14–1.70) · 9/9 | ×1.56 (1.30–2.44) · 9/9 |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3 | ×1.18 (0.49–1.36) · 8/9 | ×1.48 (0.91–1.64) · 8/9 | ×1.45 (1.31–1.66) · 9/9 | ×1.54 (1.22–2.07) · 9/9 | ×1.97 (0.54–2.45) · 8/9 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off | ×1.29 (1.14–1.59) · 7/7 | ×1.18 (1.10–1.26) · 7/7 | ×1.17 (1.12–1.26) · 7/7 | ×2.41 (1.69–2.83) · 7/7 | ×3.37 (2.28–3.95) · 7/7 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | mtp ×3 | ×1.85 (1.43–2.87) · 7/7 | ×1.74 (1.40–1.89) · 7/7 | ×1.89 (1.53–1.98) · 7/7 | – | – |
| [Ollama](../engines/ollama.md) | off | ×1.08 (0.46–1.20) · 8/9 | ×1.10 (1.06–1.16) · 9/9 | – | – | – |

## [RTX 5090](../gpus/rtx5090.md)

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 13,595 | 12,204 ×1.11 | 9,092 ×1.50 | 11,890 ×1.14 |
| Decode @24K | 230 | 198 ×1.16 | 182 ×1.26 | 198 ×1.16 |
| C=1 | 253 | 220 ×1.15 | 200 ×1.26 |  |
| C=1 long answers |  | 217 |  | 216 |
| C=4 | 944 | 555 ×1.70 | 333 ×2.83 |  |
| C=4 long answers |  | 560 |  | 188 |
| C=8 | 1,414 | 671 ×2.11 | 358 ×3.95 |  |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 13,464 | 10,505 ×1.28 | 5,469 ×2.46 |
| Decode @24K | 487 | 298 ×1.64 | 258 ×1.89 |
| C=1 | 515 | 310 ×1.66 | 260 ×1.98 |
| C=4 | 1,542 | 745 ×2.07 |  |
| C=8 | 2,013 | 823 ×2.45 |  |

## [RTX 5070 Ti](../gpus/rtx5070ti.md)

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 6,647 | 6,141 ×1.08 | 5,146 ×1.29 | 6,131 ×1.08 |
| Decode @24K | 128 | 117 ×1.10 | 113 ×1.13 | 116 ×1.10 |
| C=1 | 143 | 130 ×1.10 | 125 ×1.14 |  |
| C=1 long answers |  | 130 |  | 129 |
| C=4 | 512 | 374 ×1.37 | 227 ×2.25 |  |
| C=4 long answers |  | 382 |  | 159 |
| C=8 | 780 | 532 ×1.46 | 247 ×3.16 |  |
| C=8 long answers |  | 551 |  | 177 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 6,607 | 5,540 ×1.19 | 3,588 ×1.84 |
| Decode @24K | 280 | 183 ×1.53 | 160 ×1.75 |
| C=1 | 289 | 199 ×1.45 | 165 ×1.76 |
| C=4 | 862 | 529 ×1.63 |  |
| C=8 | 1,195 | 624 ×1.91 |  |

## [RTX 4090](../gpus/rtx4090.md)

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 11,400 | 9,626 ×1.18 | 7,154 ×1.59 | 9,528 ×1.20 |
| Decode @24K | 146 | 126 ×1.15 | 121 ×1.20 | 126 ×1.16 |
| C=1 | 163 | 140 ×1.17 | 135 ×1.21 |  |
| C=1 long answers |  | 140 |  | 139 |
| C=4 | 563 | 385 ×1.46 | 257 ×2.19 |  |
| C=8 | 854 | 439 ×1.95 | 286 ×2.98 |  |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 11,252 | 8,262 ×1.36 | 3,921 ×2.87 |
| Decode @24K | 308 | 193 ×1.60 | 181 ×1.70 |
| C=1 | 329 | 212 ×1.55 | 184 ×1.79 |
| C=4 | 977 | 523 ×1.87 |  |
| C=8 | 1,358 | 661 ×2.05 |  |

## [RTX 4070 Ti](../gpus/rtx4070ti.md)

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 5,495 | 4,935 ×1.11 | 4,177 ×1.32 | 4,920 ×1.12 |
| Decode @24K | 75.8 | 70.9 ×1.07 | 64.0 ×1.18 | 70.7 ×1.07 |
| C=1 | 85.3 | 79.6 ×1.07 | 75.4 ×1.13 |  |
| C=1 long answers |  | 78.2 |  | 78.8 |
| C=4 | 302 | 243 ×1.25 | 179 ×1.69 |  |
| C=4 long answers |  | 244 |  | 152 |
| C=8 | 457 | 352 ×1.30 | 201 ×2.28 |  |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 5,436 | 4,514 ×1.20 | 2,943 ×1.85 |
| Decode @24K | 168 | 113 ×1.48 | 120 ×1.40 |
| C=1 | 174 | 128 ×1.36 | 113 ×1.53 |
| C=4 | 521 | 352 ×1.48 |  |
| C=8 | 794 | 392 ×2.03 |  |

## [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md)

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| Prefill 24K | 3,130 | 2,866 ×1.09 | 2,879 ×1.09 |
| Decode @24K | 44.8 | 42.5 ×1.05 | 42.3 ×1.06 |
| C=1 | 50.6 | 47.8 ×1.06 |  |
| C=4 | 179 | 157 ×1.14 |  |
| C=8 | 277 | 186 ×1.49 |  |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| Prefill 24K | 3,106 | 2,639 ×1.18 |
| Decode @24K | 98.9 | 79.5 ×1.24 |
| C=1 | 104 | 79.7 ×1.31 |
| C=4 | 329 | 238 ×1.39 |
| C=8 | 481 | 304 ×1.58 |

## [RTX 3090](../gpus/rtx3090.md)

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 4,953 | 4,763 ×1.04 | 4,016 ×1.23 | 4,739 ×1.05 |
| Decode @24K | 127 | 95.2 ×1.34 | 110 ×1.16 | 113 ×1.12 |
| C=1 | 141 | 124 ×1.13 | 120 ×1.17 |  |
| C=4 | 474 | 338 ×1.40 | 178 ×2.67 |  |
| C=8 | 720 | 482 ×1.49 | 192 ×3.76 |  |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 4,911 | 4,352 ×1.13 | 2,843 ×1.73 |
| Decode @24K | 263 | 173 ×1.52 | 144 ×1.83 |
| C=1 | 265 | 185 ×1.43 | 138 ×1.92 |
| C=4 | 681 | 442 ×1.54 |  |
| C=8 | 960 | 486 ×1.97 |  |

## [RTX 3060](../gpus/rtx3060.md)

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,932 | 1,849 ×1.05 | 1,690 ×1.14 | 1,859 ×1.04 |
| Decode @24K | 54.5 | 50.8 ×1.07 | 49.4 ×1.10 | 50.6 ×1.08 |
| C=1 | 61.3 | 56.5 ×1.09 | 54.8 ×1.12 |  |
| C=1 long answers |  | 56.5 |  | 56.3 |
| C=4 | 205 | 172 ×1.19 | 85.0 ×2.41 |  |
| C=4 long answers |  | 172 |  | 120 |
| C=8 | 315 | 202 ×1.56 | 93.4 ×3.37 |  |
| C=8 long answers |  | 203 |  | 131 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,917 | 1,705 ×1.12 | 1,341 ×1.43 |
| Decode @24K | 114 | 92.1 ×1.23 | 65.4 ×1.74 |
| C=1 | 119 | 91.0 ×1.31 | 63.3 ×1.89 |
| C=4 | 307 | 252 ×1.22 |  |
| C=8 | 424 | 278 ×1.52 |  |

## [RTX 2080 Ti](../gpus/rtx2080ti.md)

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,329 | 2,138 ×1.09 | 2,039 ×1.14 | 2,201 ×1.06 |
| Decode @24K | 81.2 | 73.7 ×1.10 | 65.8 ×1.23 | 73.9 ×1.10 |
| C=1 | 94.2 | 80.8 ×1.17 | 78.6 ×1.20 |  |
| C=1 long answers |  | 81.0 |  | 80.5 |
| C=4 | 305 | 191 ×1.60 | 120 ×2.55 |  |
| C=4 long answers |  | 195 |  | 195 |
| C=8 | 465 | 190 ×2.44 | 123 ×3.76 |  |
| C=8 long answers |  | 214 |  | 212 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 2,296 | 1,949 ×1.18 | 1,069 ×2.15 |
| Decode @24K | 149 | 110 ×1.35 | 93.0 ×1.60 |
| C=1 | 178 | 107 ×1.66 | 93.5 ×1.90 |
| C=4 | 430 | 266 ×1.61 |  |
| C=8 | 546 | 248 ×2.20 |  |

## [Quadro GV100](../gpus/quadro-gv100.md)

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,284 | 2,939 **×0.44** | 2,782 **×0.46** |
| Decode @24K | 83.2 | 62.7 ×1.33 | 74.0 ×1.12 |
| C=1 | 89.7 | 80.7 ×1.11 |  |
| C=4 | 297 | 215 ×1.38 |  |
| C=8 | 386 | 233 ×1.65 |  |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| Prefill 24K | 1,235 | 2,530 **×0.49** |
| Decode @24K | 97.5 | 107 **×0.91** |
| C=1 | 165 | 109 ×1.52 |
| C=4 | 312 | 246 ×1.27 |
| C=8 | 168 | 310 **×0.54** |

## Not comparable

Measured, but the inputs or outputs differed, so no ratio is given:

- RTX 4070 Ti, Qwen3.5-9B-Q4_K_M, speculation off, C=8 long answers: Ollama ended 1 of 20 answers before 512 tokens.
- RTX 5090, Qwen3.5-9B-Q4_K_M, speculation off, C=8 long answers: Ollama ended 1 of 20 answers before 512 tokens.

<sub>Measured 2026-11-27 · [methodology](../../methodology.md)</sub>
