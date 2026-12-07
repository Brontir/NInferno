# Inkling-2-Mini on the RTX 4060 Ti 16 GB

[RTX 4060 Ti 16 GB](../../gpus/rtx4060ti.md) · [Inkling-2-Mini](../../models/inkling-2-mini.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 56.2 tok/s:

```bash
ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-IQ3_XXS --spec none
```

8 concurrent chats, 157 tok/s over all streams:

```bash
ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-IQ3_XXS --spec none --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---|
| `unsloth/Inkling-2-Mini-GGUF` UD-IQ3_XXS | off | auto (bf16) | fast | 486 | 45.1 | 56.2 | 157 | 2026-12-07 |

## Measurement

- NVIDIA GeForce RTX 4060 Ti: driver 615.71.09, power limit 165 W.
- NInferno 0f2804439.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1
--max-context 32768 --max-concurrency 8
```
