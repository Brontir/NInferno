# Qwen4-35B-A3B on the RTX 4060 Ti 16 GB

[RTX 4060 Ti 16 GB](../../gpus/rtx4060ti.md) · [Qwen4-35B-A3B](../../models/qwen4-35b-a3b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 159 tok/s:

```bash
ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ2_XXS --with-drafters
```

8 concurrent chats, 392 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ2_XXS --with-drafters --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---|
| `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ2_XXS | mtp ×2 | auto (int8) | fast | 3,446 | 170 | 159 | 392 | 2026-12-07 |

## Measurement

- NVIDIA GeForce RTX 4060 Ti: driver 615.71.09, power limit 165 W.
- NInferno 0f2804439.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1
--max-context 32768 --max-concurrency 8
```
