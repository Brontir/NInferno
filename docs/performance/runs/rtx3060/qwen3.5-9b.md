# Qwen3.5-9B on the RTX 3060

[RTX 3060](../../gpus/rtx3060.md) · [Qwen3.5-9B](../../models/qwen3.5-9b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 120 tok/s:

```bash
ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --with-drafters --spec dflash --draft-tokens 7
```

8 concurrent chats, 264 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --spec none --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen3.5-9B-GGUF` Q4_K_M | dflash ×7 | auto | fast | 1,934 | 118 | 120 | 179 | – | 2026-11-08 |
| `unsloth/Qwen3.5-9B-GGUF` Q4_K_M | off | auto | fast | 1,999 | 57.3 | 60.9 | 179 | 264 | 2026-11-08 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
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

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,917 | 1,705 ×1.12 | 1,341 ×1.43 |
| Decode @24K | 114 | 92.1 ×1.23 | 65.4 ×1.74 |
| C=1 | 119 | 91.0 ×1.31 | 63.3 ×1.89 |
| C=4 | 307 | 252 ×1.22 |  |
| C=8 | 424 | 278 ×1.52 |  |

All engines on this GPU: [comparisons](../../compare/gpus/rtx3060.md).

## Measurement

- NVIDIA GeForce RTX 3060: driver 615.71.09, power limit 170 W.
- NInferno 0.1.0.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 
--max-context 32768 --max-concurrency 1 --spec none 
--max-context 32768 --max-concurrency 4 
--max-context 32768 --max-concurrency 4 --spec none 
--max-context 32768 --max-concurrency 8 
```
