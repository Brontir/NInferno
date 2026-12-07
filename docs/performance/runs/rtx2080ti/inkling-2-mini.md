# Inkling-2-Mini on the RTX 2080 Ti

[RTX 2080 Ti](../../gpus/rtx2080ti.md) · [Inkling-2-Mini](../../models/inkling-2-mini.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 55.5 tok/s:

```bash
ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-IQ2_XXS --spec none
```

4 concurrent chats, 116 tok/s over all streams:

```bash
ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-IQ2_XXS --spec none --max-concurrency 4
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | Measured |
|---|---|---|---|---:|---:|---:|---:|---|
| `unsloth/Inkling-2-Mini-GGUF` UD-IQ2_XXS | off | auto (bf16) | fast | 440 | 46.4 | 55.5 | 116 | 2026-12-07 |

## Measurement

- NVIDIA GeForce RTX 2080 Ti: driver 615.71.09, power limit 260 W.
- NInferno 0f2804439.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1
--max-context 32768 --max-concurrency 4
```
