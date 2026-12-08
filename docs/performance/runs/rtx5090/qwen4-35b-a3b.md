# Qwen4-35B-A3B on the RTX 5090

[RTX 5090](../../gpus/rtx5090.md) · [Qwen4-35B-A3B](../../models/qwen4-35b-a3b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 535 tok/s:

```bash
ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ3_XXS
```

8 concurrent chats, 1,328 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ3_XXS --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ3_XXS | dflash2 ×7 | auto (int8) | fast | 16,945 | 349 | 369 | – | – | 2026-12-07 |
| `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ3_XXS | mtp ×3 | auto (int8) | fast | 16,505 | 576 | 535 | 1,039 | 1,328 | 2026-12-08 |
| `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ3_XXS | off | auto (int8) | fast | 17,040 | 325 | 334 | 868 | 1,102 | 2026-12-07 |
| `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_M | dflash2 ×7 | auto (int8) | fast | 18,135 | 341 | 368 | – | – | 2026-12-07 |
| `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_M | mtp ×3 | auto (int8) | fast | 17,482 | 566 | 505 | 992 | 1,235 | 2026-12-07 |
| `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_M | off | auto (int8) | fast | 18,245 | 307 | 315 | 808 | 1,052 | 2026-12-07 |

## Measurement

- NVIDIA GeForce RTX 5090: driver 615.71.09, power limit 575 W.
- NInferno 0.1.0-beta.3.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1
--max-context 32768 --max-concurrency 1 --spec dflash2 --draft-tokens 7
--max-context 32768 --max-concurrency 1 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8
--max-context 32768 --max-concurrency 8 --spec none
```
