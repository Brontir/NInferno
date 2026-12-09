# Qwen3.5-4B on the RTX 2080 Ti

[RTX 2080 Ti](../../gpus/rtx2080ti.md) · [Qwen3.5-4B](../../models/qwen3.5-4b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 255 tok/s:

```bash
ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --with-drafters --spec dflash --draft-tokens 7
```

8 concurrent chats, 654 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --spec none --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen3.5-4B-GGUF` Q4_K_M | dflash ×7 | auto (int8) | fast | 3,507 | 218 | 255 | 449 | 525 | 2026-12-07 |
| `unsloth/Qwen3.5-4B-GGUF` Q4_K_M | off | auto (int8) | fast | 3,608 | 129 | 150 | 436 | 654 | 2026-12-07 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [vLLM](../../compare/engines/vllm.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,852 | 662 ×4.31 | 2,857 **×1.00** | 756 ×3.77 |
| Decode @24K | 109 | 46.0 ×2.37 | 109 **×1.00** | 62.5 ×1.75 |
| C=1 | 134 | 54.2 ×2.47 | 134 **×1.00** | 123 ×1.09 |
| C=4 | 411 | 201 ×2.04 | 411 **×1.00** | 436 **×0.94** |
| C=8 | 402 | 317 ×1.27 | 402 **×1.00** | 653 **×0.62** |

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../../compare/engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 133 | 123 ×1.08 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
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

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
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

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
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

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 3,456 | 1,062 ×3.26 | 3,467 **×1.00** | 2,936 ×1.18 | 1,335 ×2.59 |
| Decode @24K | 210 | 172 ×1.23 | 211 **×1.00** | 142 ×1.48 | 123 ×1.71 |
| C=1 | 273 | 220 ×1.24 | 274 **×1.00** | 158 ×1.73 | 126 ×2.16 |
| C=4 | 632 | 307 ×2.06 | 638 **×0.99** | 334 ×1.90 |  |
| C=8 | 788 | 457 ×1.73 | 792 **×1.00** | 354 ×2.22 |  |

All engines on this GPU: [comparisons](../../compare/gpus/rtx2080ti.md).

## Measurement

- NVIDIA GeForce RTX 2080 Ti: driver 615.71.09, power limit 260 W.
- NInferno 0.1.0-beta.3.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 --spec dflash --draft-tokens 7
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 --spec dflash --draft-tokens 7
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 --spec dflash --draft-tokens 7
--max-context 32768 --max-concurrency 8 --spec none
```
