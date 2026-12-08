# Qwen4-35B-A3B on the Quadro GV100

[Quadro GV100](../../gpus/quadro-gv100.md) · [Qwen4-35B-A3B](../../models/qwen4-35b-a3b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 113 tok/s:

```bash
ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-Q4_K_M
```

8 concurrent chats, 224 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-Q4_K_M --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ3_XXS | dflash2 ×7 | auto (int8) | fast | 902 | 63.6 | 68.7 | – | – | 2026-12-07 |
| `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ3_XXS | mtp ×2 | auto (int8) | fast | 880 | 109 | 109 | 185 | 204 | 2026-12-07 |
| `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ3_XXS | mtp ×3 | auto (int8) | fast | 878 | 108 | 107 | 148 | – | 2026-12-07 |
| `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ3_XXS | off | auto (int8) | fast | 902 | 83.3 | 88.8 | 185 | 205 | 2026-12-07 |
| `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_M | dflash2 ×7 | auto (int8) | fast | 1,592 | 60.2 | 67.8 | – | – | 2026-12-07 |
| `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_M | mtp ×2 | auto (int8) | fast | 1,518 | 111 | 113 | 199 | 224 | 2026-12-07 |
| `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_M | mtp ×3 | auto (int8) | fast | 1,521 | 109 | 110 | 157 | – | 2026-12-07 |
| `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_M | off | auto (int8) | fast | 1,599 | 82.2 | 89.8 | 199 | 221 | 2026-12-07 |

## Measurement

- Quadro GV100: driver 580.178.04, CUDA 13.0, power limit 250 W.
- NInferno 0.1.0-beta.3.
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
