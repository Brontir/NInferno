# Gemma 4 26B-A4B on the RTX 3060

[RTX 3060](../../gpus/rtx3060.md) · [Gemma 4 26B-A4B](../../models/gemma-4-26b-a4b-it.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 133 tok/s:

```bash
ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ2_XXS --with-drafters
```

4 concurrent chats, 232 tok/s over all streams:

```bash
ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ2_XXS --with-drafters --max-concurrency 4
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | Measured |
|---|---|---|---|---:|---:|---:|---:|---|
| `unsloth/gemma-4-26B-A4B-it-GGUF` UD-IQ2_XXS | mtp ×5 | auto (bf16) | fast | 2,159 | 117 | 133 | 232 | 2026-12-07 |

## Measurement

- NVIDIA GeForce RTX 3060: driver 615.71.09, power limit 170 W.
- NInferno 0f2804439.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1
--max-context 32768 --max-concurrency 4
```
