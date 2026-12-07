# Qwen3.6-35B-A3B on the RTX 2080 Ti

[RTX 2080 Ti](../../gpus/rtx2080ti.md) · [Qwen3.6-35B-A3B](../../models/qwen3.6-35b-a3b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 158 tok/s:

```bash
ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ2_XXS --spec none
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | Measured |
|---|---|---|---|---:|---:|---:|---|
| `unsloth/Qwen3.6-35B-A3B-GGUF` UD-IQ2_XXS | off | auto (int8) | fast | 2,410 | 145 | 158 | 2026-12-07 |

## Measurement

- NVIDIA GeForce RTX 2080 Ti: driver 615.71.09, power limit 260 W.
- NInferno 0f2804439.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1
```
