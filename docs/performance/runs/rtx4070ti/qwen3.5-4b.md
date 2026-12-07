# Qwen3.5-4B on the RTX 4070 Ti

[RTX 4070 Ti](../../gpus/rtx4070ti.md) · [Qwen3.5-4B](../../models/qwen3.5-4b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 278 tok/s:

```bash
ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --with-drafters --spec dflash --draft-tokens 7
```

8 concurrent chats, 906 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --with-drafters --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen3.5-4B-GGUF` Q4_K_M | dflash ×7 | auto (int8) | fast | 9,275 | 273 | 278 | 668 | 906 | 2026-12-07 |
| `unsloth/Qwen3.5-4B-GGUF` Q4_K_M | off | auto (int8) | fast | 9,562 | 137 | 153 | 459 | 661 | 2026-12-07 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [vLLM](../../compare/engines/vllm.md) | [SGLang](../../compare/engines/sglang.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 9,077 | 3,169 ×2.86 | 9,094 **×1.00** | 7,361 ×1.23 | 7,479 ×1.21 |
| Decode @24K | 107 | 99.6 ×1.07 | 107 ×1.00 | 104 ×1.03 | 105 ×1.02 |
| C=1 | 127 | 116 ×1.10 | 127 ×1.00 | 122 ×1.04 | 126 ×1.01 |
| C=4 | 431 | 411 ×1.05 | 431 ×1.00 | 430 ×1.00 | 432 **×1.00** |
| C=8 | 662 | 631 ×1.05 | 662 ×1.00 | 666 **×0.99** | 665 **×1.00** |

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation off · KV 8 bits

| Measurement | NInferno | [vLLM](../../compare/engines/vllm.md) | [SGLang](../../compare/engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 9,659 | 7,178 ×1.35 | 7,124 ×1.36 |
| Decode @24K | 117 | 113 ×1.04 | 114 ×1.03 |
| C=1 | 129 | 122 ×1.05 | 125 ×1.03 |
| C=4 | 453 | 432 ×1.05 | 432 ×1.05 |
| C=8 | 711 | 671 ×1.06 | 670 ×1.06 |

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation dflash ×7 · KV 16 bits

| Measurement | NInferno | [vLLM](../../compare/engines/vllm.md) | [SGLang](../../compare/engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 8,825 | 7,121 ×1.24 |  |
| Decode @24K | 234 | 114 ×2.05 |  |
| C=1 | 278 | 221 ×1.26 |  |
| C=4 | 744 | 661 ×1.13 | 376 ×1.98 |
| C=8 | 1,002 | 799 ×1.25 | 385 ×2.60 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 9,086 | 2,755 ×3.30 | 9,106 **×1.00** | 7,532 ×1.21 | 5,958 ×1.53 | 7,481 ×1.21 |
| Decode @24K | 122 | 110 ×1.11 | 122 **×1.00** | 109 ×1.13 | 108 ×1.14 | 108 ×1.13 |
| C=1 | 150 | 131 ×1.14 | 150 **×1.00** | 131 ×1.15 | 127 ×1.18 |  |
| C=1 long answers | 150 | 131 ×1.15 | 150 ×1.00 | 129 ×1.16 |  | 129 ×1.16 |
| C=4 | 500 | 456 ×1.10 | 500 **×1.00** | 359 ×1.39 | 243 ×2.06 |  |
| C=4 long answers | 500 | 453 ×1.10 | 500 ×1.00 | 366 ×1.36 |  | 189 ×2.64 |
| C=8 | 742 | 696 ×1.07 | 741 ×1.00 | 495 ×1.50 | 272 ×2.73 |  |
| C=8 long answers | 739 | 686 ×1.08 | 741 **×1.00** | 428 ×1.72 |  | 217 ×3.41 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 9,698 | 7,664 ×1.27 | 6,125 ×1.58 | 7,576 ×1.28 |
| Decode @24K | 136 | 114 ×1.19 | 113 ×1.21 | 112 ×1.21 |
| C=1 | 152 | 130 ×1.18 | 128 ×1.19 |  |
| C=1 long answers | 152 | 129 ×1.18 |  | 128 ×1.19 |
| C=4 | 530 | 361 ×1.47 | 241 ×2.20 |  |
| C=4 long answers | 529 | 362 ×1.46 |  | 187 ×2.83 |
| C=8 | 813 | 368 ×2.21 | 272 ×2.99 |  |
| C=8 long answers | 808 | 513 ×1.57 |  | 202 ×4.00 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 7,430 | 7,753 **×0.96** | 6,278 ×1.18 | 7,682 **×0.97** |
| Decode @24K | 143 | 115 ×1.25 | 114 ×1.26 | 113 ×1.26 |
| C=1 | 152 | 129 ×1.18 | 128 ×1.19 |  |
| C=1 long answers | 152 | 128 ×1.19 |  | 128 ×1.19 |
| C=4 | 529 | 362 ×1.46 | 242 ×2.19 |  |
| C=4 long answers | 529 | 362 ×1.46 |  | 187 ×2.82 |
| C=8 | 813 | 420 ×1.94 | 271 ×3.00 |  |
| C=8 long answers | 810 | 510 ×1.59 |  | 216 ×3.75 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 8,983 | 2,746 ×3.27 | 9,002 **×1.00** | 6,752 ×1.33 | 3,963 ×2.27 |
| Decode @24K | 255 | 234 ×1.09 | 255 **×1.00** | 157 ×1.62 | 158 ×1.62 |
| C=1 | 287 | 263 ×1.09 | 287 **×1.00** | 189 ×1.51 | 166 ×1.73 |
| C=4 | 833 | 601 ×1.39 | 831 ×1.00 | 480 ×1.73 |  |
| C=8 | 1,205 | 856 ×1.41 | 1,208 **×1.00** | 639 ×1.88 |  |

All engines on this GPU: [comparisons](../../compare/gpus/rtx4070ti.md).

## Measurement

- NVIDIA GeForce RTX 4070 Ti: driver 615.71.09, power limit 285 W.
- NInferno 0.1.0-beta.3.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 --spec dflash --draft-tokens 7
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 
--max-context 32768 --max-concurrency 8 --spec none
```
