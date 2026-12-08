# Qwen4-35B-A3B on the RTX 4090

[RTX 4090](../../gpus/rtx4090.md) · [Qwen4-35B-A3B](../../models/qwen4-35b-a3b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 377 tok/s:

```bash
ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ3_XXS --spec mtp --draft-tokens 3
```

8 concurrent chats, 992 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ3_XXS --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ3_XXS | dflash2 ×7 | auto (int8) | fast | 12,149 | 256 | 285 | – | – | 2026-12-07 |
| `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ3_XXS | mtp ×3 | auto (int8) | fast | 11,771 | 420 | 377 | 775 | 992 | 2026-12-07 |
| `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ3_XXS | off | auto (int8) | fast | 12,274 | 214 | 218 | 588 | 763 | 2026-12-07 |

## Measurement

- NVIDIA GeForce RTX 4090: driver 615.71.09, power limit 450 W.
- NInferno 0.1.0-beta.3.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 --spec dflash2 --draft-tokens 7
--max-context 32768 --max-concurrency 1 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8
--max-context 32768 --max-concurrency 8 --spec none
```
