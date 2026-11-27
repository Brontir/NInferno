# Qwen3-8B on the RTX 2080 Ti

[RTX 2080 Ti](../../gpus/rtx2080ti.md) · [Qwen3-8B](../../models/qwen3-8b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 92.9 tok/s:

```bash
ninferno-serve Qwen/Qwen3-8B-GGUF --quant Q4_K_M --spec none
```

8 concurrent chats, 386 tok/s over all streams:

```bash
ninferno-serve Qwen/Qwen3-8B-GGUF --quant Q4_K_M --spec none --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `Qwen/Qwen3-8B-GGUF` Q4_K_M | off | auto | fast | 1,436 | 42.1 | 92.9 | 272 | 386 | 2026-10-19 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 16 bits

| Measurement | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|
| Prefill 24K | 1,627 | 1,627 |
| Decode @24K | 60.1 | 53.8 |
| C=1 | 91.0 | 90.4 |
| C=4 | 224 | 188 |

All engines on this GPU: [comparisons](../../compare/gpus/rtx2080ti.md).

## Measurement

- NVIDIA GeForce RTX 2080 Ti: driver 580.178.04, CUDA 13.0, power limit 240 W.
- NInferno 0.1.0.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 --spec none
```
