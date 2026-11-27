# Qwen3.5-9B on the RTX 2080 Ti

[RTX 2080 Ti](../../gpus/rtx2080ti.md) · [Qwen3.5-9B](../../models/qwen3.5-9b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 165 tok/s:

```bash
ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --with-drafters --spec dflash --draft-tokens 7
```

8 concurrent chats, 397 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --spec none --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen3.5-9B-GGUF` Q4_K_M | dflash ×7 | auto | fast | 2,127 | 151 | 165 | 279 | 189‡ | 2026-11-08 |
| `unsloth/Qwen3.5-9B-GGUF` Q4_K_M | off | auto | fast | 2,363 | 87.0 | 95.0 | 279 | 397 | 2026-11-08 |

‡ explicit --spec dflash bypasses the load table; on this 11 GB card eight contexts do not fit beside the drafter (KV pool 88,704 of 262,144 tokens), so requests wait for space; --spec auto serves plain here

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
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

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 2,296 | 1,949 ×1.18 | 1,069 ×2.15 |
| Decode @24K | 149 | 110 ×1.35 | 93.0 ×1.60 |
| C=1 | 178 | 107 ×1.66 | 93.5 ×1.90 |
| C=4 | 430 | 266 ×1.61 |  |
| C=8 | 546 | 248 ×2.20 |  |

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
--max-context 32768 --max-concurrency 8 --spec dflash --draft-tokens 7 
--max-context 32768 --max-concurrency 8 --spec none 
```
