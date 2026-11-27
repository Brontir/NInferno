# Qwen3.8-27B on the RTX 5090

[RTX 5090](../../gpus/rtx5090.md) · [Qwen3.8-27B](../../models/qwen3.8-27b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 190 tok/s:

```bash
ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 5
```

8 concurrent chats, 593 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 5 --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_XL | mtp ×5 | auto | fast | 4,318 | 202 | 190 | 437 | 593 | 2026-11-08 |
| `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_XL | off | auto | fast | 4,328 | 85.9 | 86.9 | 264 | 410 | 2026-11-08 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**Qwen3.8-27B-UD-Q4_K_XL** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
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

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 4,210 | 3,451 ×1.22 | 2,397 ×1.76 |
| Decode @24K | 202 | 173 ×1.17 | 131 ×1.54 |
| C=1 | 204 | 164 ×1.24 | 125 ×1.63 |
| C=4 | 567 | 428 ×1.33 |  |
| C=8 | 844 | 519 ×1.62 |  |

All engines on this GPU: [comparisons](../../compare/gpus/rtx5090.md).

## Measurement

- NVIDIA GeForce RTX 5090: driver 615.71.09, power limit 575 W.
- NInferno 0.1.0.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 
--max-context 32768 --max-concurrency 1 --spec none 
--max-context 32768 --max-concurrency 4 --spec mtp --draft-tokens 5 
--max-context 32768 --max-concurrency 4 --spec none 
--max-context 32768 --max-concurrency 8 --spec mtp --draft-tokens 5 
--max-context 32768 --max-concurrency 8 --spec none 
```
