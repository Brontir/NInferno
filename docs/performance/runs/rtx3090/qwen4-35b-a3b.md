# Qwen4-35B-A3B on the RTX 3090

[RTX 3090](../../gpus/rtx3090.md) · [Qwen4-35B-A3B](../../models/qwen4-35b-a3b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 251 tok/s:

```bash
ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters
```

8 concurrent chats, 625 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ3_XXS | dflash2 ×7 | auto (int8) | fast | 4,872 | 182 | 191 | – | – | 2026-12-04 |
| `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ3_XXS | mtp ×2 | auto (int8) | fast | 4,777 | 264 | 251 | 489 | 625 | 2026-12-04 |
| `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ3_XXS | mtp ×3 | auto (int8) | fast | 4,732 | 256 | 235 | 441 | – | 2026-12-04 |
| `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ3_XXS | off | auto (int8) | fast | 4,927 | 167 | 170 | 423 | 512 | 2026-12-04 |
| `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_M | dflash2 ×7 | auto (int8) | fast | 5,306 | 169 | 184 | – | – | 2026-12-04 |
| `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_M | mtp ×2 | auto (int8) | fast | 5,159 | 261 | 243 | – | – | 2026-12-04 |
| `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_M | mtp ×3 | auto (int8) | fast | 5,123 | 248 | 231 | 434 | – | 2026-12-04 |
| `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_M | off | auto (int8) | fast | 5,356 | 158 | 161 | 407 | 507 | 2026-12-04 |

## Measurement

- NVIDIA GeForce RTX 3090: driver 615.71.09, power limit 390 W.
- NInferno 0.1.0-beta.2-rc.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 
--max-context 32768 --max-concurrency 1 --spec dflash2 --draft-tokens 7
--max-context 32768 --max-concurrency 1 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 
--max-context 32768 --max-concurrency 4 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 
--max-context 32768 --max-concurrency 8 --spec none
```
