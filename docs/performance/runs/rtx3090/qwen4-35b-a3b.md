# Qwen4-35B-A3B on the RTX 3090

[RTX 3090](../../gpus/rtx3090.md) · [Qwen4-35B-A3B](../../models/qwen4-35b-a3b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 279 tok/s:

```bash
ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ3_XXS --spec mtp --draft-tokens 3
```

8 concurrent chats, 646 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ3_XXS --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ3_XXS | dflash2 ×7 | auto (int8) | fast | 4,978 | 184 | 193 | – | – | 2026-12-07 |
| `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ3_XXS | mtp ×3 | auto (int8) | fast | 4,790 | 312 | 279 | 528 | 646 | 2026-12-07 |
| `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ3_XXS | off | auto (int8) | fast | 4,975 | 174 | 177 | 425 | 516 | 2026-12-07 |
| `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_M | dflash2 ×7 | auto (int8) | fast | 5,398 | 171 | 185 | – | – | 2026-12-07 |
| `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_M | mtp ×3 | auto (int8) | fast | 5,158 | 297 | 273 | 503 | – | 2026-12-07 |
| `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_M | off | auto (int8) | fast | 5,387 | 164 | 167 | 417 | 511 | 2026-12-07 |

## Measurement

- NVIDIA GeForce RTX 3090: driver 615.71.09, power limit 390 W.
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
