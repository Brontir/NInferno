# Qwen3.5-4B on the RTX 4070 Ti

[RTX 4070 Ti](../../gpus/rtx4070ti.md) · [Qwen3.5-4B](../../models/qwen3.5-4b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 286 tok/s:

```bash
ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --with-drafters --spec dflash --draft-tokens 7
```

8 concurrent chats, 649 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --spec none --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen3.5-4B-GGUF` Q4_K_M | dflash ×7 | auto | fast | 9,302 | 275 | 286 | – | – | 2026-11-08 |
| `unsloth/Qwen3.5-4B-GGUF` Q4_K_M | off | auto | fast | 9,627 | 135 | 151 | 437 | 649 | 2026-11-08 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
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

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 8,983 | 6,752 ×1.33 | 3,963 ×2.27 |
| Decode @24K | 255 | 157 ×1.62 | 158 ×1.62 |
| C=1 | 287 | 189 ×1.51 | 166 ×1.73 |
| C=4 | 833 | 480 ×1.73 |  |
| C=8 | 1,205 | 639 ×1.88 |  |

All engines on this GPU: [comparisons](../../compare/gpus/rtx4070ti.md).

## Measurement

- NVIDIA GeForce RTX 4070 Ti: driver 615.71.09, power limit 285 W.
- NInferno 0.1.0.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 
--max-context 32768 --max-concurrency 1 --spec none 
--max-context 32768 --max-concurrency 4 --spec none 
--max-context 32768 --max-concurrency 8 --spec none 
```
