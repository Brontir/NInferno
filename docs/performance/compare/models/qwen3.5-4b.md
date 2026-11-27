# Qwen3.5-4B: NInferno against other engines

[`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) · [all comparisons](../README.md) · [NInferno with this model](../../models/qwen3.5-4b.md)

Tokens per second; beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower). Inputs identical within a table ([rules](../README.md)).

| Against | Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---:|---:|---:|---:|---:|
| [llama.cpp](../engines/llama.cpp.md) | off | ×1.14 (0.36–1.25) · 8/9 | ×1.28 (1.10–1.55) · 9/9 | ×1.23 (1.11–1.30) · 9/9 | ×1.64 (1.28–1.93) · 9/9 | ×1.77 (1.34–2.58) · 9/9 |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3 | ×1.24 (0.38–1.51) · 8/9 | ×1.62 (0.77–1.78) · 8/9 | ×1.61 (1.40–1.80) · 9/9 | ×1.73 (1.22–2.43) · 9/9 | ×2.14 (0.59–3.08) · 8/9 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off | ×1.48 (1.18–1.88) · 7/7 | ×1.27 (1.13–1.43) · 7/7 | ×1.29 (1.17–1.46) · 7/7 | ×2.94 (2.06–3.71) · 7/7 | ×4.03 (2.73–5.20) · 7/7 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | mtp ×3 | ×2.27 (1.57–3.64) · 7/7 | ×1.97 (1.62–2.26) · 7/7 | ×2.19 (1.73–2.40) · 7/7 | – | – |
| [Ollama](../engines/ollama.md) | off | ×1.15 (0.38–1.27) · 8/9 | ×1.15 (1.10–1.28) · 9/9 | – | – | – |

## [RTX 5090](../gpus/rtx5090.md)

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 21,291 | 17,485 ×1.22 | 11,640 ×1.83 | 17,157 ×1.24 |
| Decode @24K | 354 | 276 ×1.28 | 248 ×1.43 | 276 ×1.28 |
| C=1 | 414 | 318 ×1.30 | 284 ×1.46 |  |
| C=1 long answers |  | 319 |  | 313 |
| C=4 | 1,468 | 759 ×1.93 | 396 ×3.71 |  |
| C=4 long answers |  | 787 |  | 205 |
| C=8 | 2,217 | 880 ×2.52 | 426 ×5.20 |  |
| C=8 long answers |  | 890 |  | 208 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 21,106 | 14,412 ×1.46 | 6,808 ×3.10 |
| Decode @24K | 718 | 404 ×1.78 | 317 ×2.26 |
| C=1 | 785 | 436 ×1.80 | 327 ×2.40 |
| C=4 | 2,287 | 940 ×2.43 |  |
| C=8 | 2,901 | 941 ×3.08 |  |

## [RTX 5070 Ti](../gpus/rtx5070ti.md)

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 10,743 | 9,373 ×1.15 | 7,254 ×1.48 | 9,289 ×1.16 |
| Decode @24K | 205 | 170 ×1.21 | 168 ×1.22 | 168 ×1.22 |
| C=1 | 247 | 201 ×1.23 | 195 ×1.27 |  |
| C=1 long answers |  | 200 |  | 197 |
| C=4 | 865 | 519 ×1.67 | 295 ×2.94 |  |
| C=4 long answers |  | 546 |  | 185 |
| C=8 | 1,246 | 616 ×2.02 | 309 ×4.03 |  |
| C=8 long answers |  | 639 |  | 187 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 10,690 | 8,276 ×1.29 | 4,868 ×2.20 |
| Decode @24K | 425 | 256 ×1.66 | 216 ×1.97 |
| C=1 | 473 | 294 ×1.61 | 222 ×2.13 |
| C=4 | 1,297 | 690 ×1.88 |  |
| C=8 | 1,739 | 845 ×2.06 |  |

## [RTX 4090](../gpus/rtx4090.md)

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 17,426 | 13,942 ×1.25 | 9,247 ×1.88 | 13,681 ×1.27 |
| Decode @24K | 226 | 185 ×1.22 | 175 ×1.29 | 185 ×1.22 |
| C=1 | 271 | 215 ×1.26 | 204 ×1.33 |  |
| C=1 long answers |  | 214 |  | 213 |
| C=4 | 894 | 532 ×1.68 | 320 ×2.79 |  |
| C=4 long answers |  | 535 |  | 204 |
| C=8 | 1,334 | 684 ×1.95 | 349 ×3.82 |  |
| C=8 long answers |  | 691 |  | 203 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 17,164 | 11,391 ×1.51 | 4,710 ×3.64 |
| Decode @24K | 454 | 261 ×1.74 | 227 ×2.00 |
| C=1 | 514 | 294 ×1.75 | 233 ×2.21 |
| C=4 | 1,434 | 665 ×2.16 |  |
| C=8 | 1,919 | 788 ×2.43 |  |

## [RTX 4070 Ti](../gpus/rtx4070ti.md)

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 9,086 | 7,532 ×1.21 | 5,958 ×1.53 | 7,481 ×1.21 |
| Decode @24K | 122 | 109 ×1.13 | 108 ×1.14 | 108 ×1.13 |
| C=1 | 150 | 131 ×1.15 | 127 ×1.18 |  |
| C=1 long answers |  | 129 |  | 129 |
| C=4 | 500 | 359 ×1.39 | 243 ×2.06 |  |
| C=4 long answers |  | 366 |  | 189 |
| C=8 | 742 | 495 ×1.50 | 272 ×2.73 |  |
| C=8 long answers |  | 428 |  | 217 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 8,983 | 6,752 ×1.33 | 3,963 ×2.27 |
| Decode @24K | 255 | 157 ×1.62 | 158 ×1.62 |
| C=1 | 287 | 189 ×1.51 | 166 ×1.73 |
| C=4 | 833 | 480 ×1.73 |  |
| C=8 | 1,205 | 639 ×1.88 |  |

## [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md)

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| Prefill 24K | 5,078 | 4,468 ×1.14 | 4,431 ×1.15 |
| Decode @24K | 73.1 | 66.6 ×1.10 | 66.7 ×1.10 |
| C=1 | 90.2 | 81.2 ×1.11 |  |
| C=4 | 306 | 239 ×1.28 |  |
| C=8 | 449 | 336 ×1.34 |  |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| Prefill 24K | 5,041 | 4,077 ×1.24 |
| Decode @24K | 152 | 98.9 ×1.54 |
| C=1 | 177 | 125 ×1.42 |
| C=4 | 512 | 325 ×1.58 |
| C=8 | 728 | 325 ×2.24 |

## [RTX 3090](../gpus/rtx3090.md)

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 7,826 | 7,344 ×1.07 | 5,788 ×1.35 | 7,301 ×1.07 |
| Decode @24K | 196 | 126 ×1.55 | 155 ×1.27 | 160 ×1.23 |
| C=1 | 232 | 183 ×1.27 | 178 ×1.30 |  |
| C=4 | 757 | 467 ×1.62 | 239 ×3.17 |  |
| C=8 | 1,116 | 629 ×1.77 | 257 ×4.34 |  |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 7,818 | 6,621 ×1.18 | 3,852 ×2.03 |
| Decode @24K | 394 | 230 ×1.71 | 188 ×2.10 |
| C=1 | 422 | 260 ×1.62 | 186 ×2.26 |
| C=4 | 983 | 624 ×1.58 |  |
| C=8 | 1,364 | 637 ×2.14 |  |

## [RTX 3060](../gpus/rtx3060.md)

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,112 | 2,923 ×1.06 | 2,561 ×1.22 | 2,903 ×1.07 |
| Decode @24K | 84.8 | 56.6 ×1.50 | 74.8 ×1.13 | 75.0 ×1.13 |
| C=1 | 103 | 88.8 ×1.16 | 88.0 ×1.17 |  |
| C=1 long answers |  | 89.2 |  | 88.4 |
| C=4 | 339 | 250 ×1.35 | 124 ×2.73 |  |
| C=4 long answers |  | 256 |  | 155 |
| C=8 | 508 | 340 ×1.50 | 134 ×3.80 |  |
| C=8 long answers |  | 290 |  | 153 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 3,085 | 2,660 ×1.16 | 1,964 ×1.57 |
| Decode @24K | 172 | 136 ×1.27 | 89.3 ×1.93 |
| C=1 | 195 | 140 ×1.40 | 89.1 ×2.19 |
| C=4 | 431 | 352 ×1.22 |  |
| C=8 | 609 | 359 ×1.70 |  |

## [RTX 2080 Ti](../gpus/rtx2080ti.md)

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,459 | 3,270 ×1.06 | 2,931 ×1.18 | 3,267 ×1.06 |
| Decode @24K | 119 | 82.6 ×1.44 | 89.9 ×1.32 | 106 ×1.12 |
| C=1 | 150 | 121 ×1.23 | 116 ×1.29 |  |
| C=1 long answers |  | 122 |  | 121 |
| C=4 | 485 | 275 ×1.77 | 162 ×2.99 |  |
| C=4 long answers |  | 273 |  | 275 |
| C=8 | 719 | 279 ×2.58 | 168 ×4.27 |  |
| C=8 long answers |  | 282 |  | 276 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 3,456 | 2,936 ×1.18 | 1,335 ×2.59 |
| Decode @24K | 210 | 142 ×1.48 | 123 ×1.71 |
| C=1 | 273 | 158 ×1.73 | 126 ×2.16 |
| C=4 | 632 | 334 ×1.90 |  |
| C=8 | 788 | 354 ×2.22 |  |

## [Quadro GV100](../gpus/quadro-gv100.md)

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,546 | 4,350 **×0.36** | 4,077 **×0.38** |
| Decode @24K | 120 | 83.3 ×1.44 | 105 ×1.15 |
| C=1 | 134 | 119 ×1.13 |  |
| C=4 | 453 | 277 ×1.64 |  |
| C=8 | 558 | 324 ×1.72 |  |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| Prefill 24K | 1,499 | 3,964 **×0.38** |
| Decode @24K | 111 | 144 **×0.77** |
| C=1 | 236 | 162 ×1.46 |
| C=4 | 423 | 339 ×1.25 |
| C=8 | 246 | 415 **×0.59** |

<sub>Measured 2026-11-27 · [methodology](../../methodology.md)</sub>
