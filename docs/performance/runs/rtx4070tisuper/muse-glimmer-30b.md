# Muse Glimmer 30B on the RTX 4070 Ti SUPER

[RTX 4070 Ti SUPER](../../gpus/rtx4070tisuper.md) · [Muse Glimmer 30B](../../models/muse-glimmer-30b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 90.7 tok/s:

```bash
ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-IQ3_XXS --with-drafters
```

8 concurrent chats, 225 tok/s over all streams:

```bash
ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-IQ3_XXS --spec none --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---|
| `unsloth/Muse-Glimmer-30B-GGUF` UD-IQ3_XXS | dflash ×3 | auto (bf16) | fast | 1,812 | 91.5 | 90.7 | – | 2026-12-07 |
| `unsloth/Muse-Glimmer-30B-GGUF` UD-IQ3_XXS | off | auto (fp8) | fast | – | – | – | 225 | 2026-12-07 |

## Measurement

- NVIDIA GeForce RTX 4070 Ti SUPER: driver 615.71.09, power limit 285 W.
- NInferno 0f2804439.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1
--max-context 32768 --max-concurrency 8
```
