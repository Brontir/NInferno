# Gemma 4 31B on the A10

[A10](../../gpus/a10.md) · [Gemma 4 31B](../../models/gemma-4-31b-it.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 59.1 tok/s:

```bash
ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | Measured |
|---|---|---|---|---:|---:|---:|---|
| `unsloth/gemma-4-31B-it-GGUF` UD-Q4_K_XL | mtp ×5 | auto (bf16) | fast | 680 | 50.7 | 59.1 | 2026-12-03 |
| `unsloth/gemma-4-31B-it-GGUF` UD-Q4_K_XL | off | auto (bf16) | fast | 670 | 20.9 | 23.0 | 2026-12-03 |

## Measurement

- NVIDIA A10: driver 595.91.07, CUDA 13.2, power limit 150 W.
- NInferno d0846d74f.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 
--max-context 32768 --max-concurrency 1 --spec none
```
