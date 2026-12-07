# Qwen4-35B-A3B on the RTX 4070 Ti SUPER

[RTX 4070 Ti SUPER](../../gpus/rtx4070tisuper.md) · [Qwen4-35B-A3B](../../models/qwen4-35b-a3b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 307 tok/s:

```bash
ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ2_XXS
```

8 concurrent chats, 707 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ2_XXS --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ2_XXS | dflash2 ×7 | auto (int8) | fast | 7,141 | 202 | 204 | – | – | 2026-12-04 |
| `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ2_XXS | mtp ×3 | auto (int8) | fast | 6,917 | 352 | 307 | 574 | 707 | 2026-12-07 |
| `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ2_XXS | off | auto (int8) | fast | 7,222 | 186 | 190 | 466 | 590 | 2026-12-07 |

## Measurement

- NVIDIA GeForce RTX 4070 Ti SUPER: driver 615.71.09, power limit 285 W.
- NInferno 0.1.0-beta.2-rc, 0f2804439.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1
--max-context 32768 --max-concurrency 1 --spec dflash2 --draft-tokens 7
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8
--max-context 32768 --max-concurrency 8 --spec none
```
