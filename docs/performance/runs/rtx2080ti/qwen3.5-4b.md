# Qwen3.5-4B on the RTX 2080 Ti

[RTX 2080 Ti](../../gpus/rtx2080ti.md) · [Qwen3.5-4B](../../models/qwen3.5-4b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 254 tok/s:

```bash
ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --with-drafters --spec dflash --draft-tokens 7
```

8 concurrent chats, 631 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --spec none --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen3.5-4B-GGUF` Q4_K_M | dflash ×7 | auto | fast | 3,343 | 220 | 254 | 424 | 624 | 2026-11-08 |
| `unsloth/Qwen3.5-4B-GGUF` Q4_K_M | off | auto | fast | 3,657 | 133 | 152 | 427 | 631 | 2026-11-08 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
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

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 3,456 | 2,936 ×1.18 | 1,335 ×2.59 |
| Decode @24K | 210 | 142 ×1.48 | 123 ×1.71 |
| C=1 | 273 | 158 ×1.73 | 126 ×2.16 |
| C=4 | 632 | 334 ×1.90 |  |
| C=8 | 788 | 354 ×2.22 |  |

All engines on this GPU: [comparisons](../../compare/gpus/rtx2080ti.md).

## Measurement

- NVIDIA GeForce RTX 2080 Ti: driver 615.71.09, power limit 260 W.
- NInferno 0.1.0.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 
--max-context 32768 --max-concurrency 1 --spec none 
--max-context 32768 --max-concurrency 4 
--max-context 32768 --max-concurrency 4 --spec none 
--max-context 32768 --max-concurrency 8 
--max-context 32768 --max-concurrency 8 --spec none 
```
