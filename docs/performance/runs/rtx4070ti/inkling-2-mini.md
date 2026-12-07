# Inkling-2-Mini on the RTX 4070 Ti

[RTX 4070 Ti](../../gpus/rtx4070ti.md) · [Inkling-2-Mini](../../models/inkling-2-mini.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 87.8 tok/s:

```bash
ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-IQ2_XXS --spec none
```

8 concurrent chats, 239 tok/s over all streams:

```bash
ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-IQ2_XXS --spec none --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---|
| `unsloth/Inkling-2-Mini-GGUF` UD-IQ2_XXS | off | auto (bf16) | fast | 872 | 70.8 | 87.8 | 239 | 2026-12-07 |

## Measurement

- NVIDIA GeForce RTX 4070 Ti: driver 615.71.09, power limit 285 W.
- NInferno 0f2804439.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1
--max-context 32768 --max-concurrency 8
```
