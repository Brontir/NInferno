# Qwen3.8-27B on the L4

[L4](../../gpus/l4.md) · [Qwen3.8-27B](../../models/qwen3.8-27b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 35.0 tok/s:

```bash
ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters
```

8 concurrent chats, 66.0 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --spec none --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_XL | dflash2 ×7 | auto (bf16) | fast | 782 | 37.1 | 35.0 | – | – | 2026-12-03 |
| `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_XL | off | auto (bf16/int8) | fast | 775 | 13.7 | 14.4 | 43.9 | 66.0 | 2026-12-03 |

## Measurement

- NVIDIA L4: driver 595.91.07, CUDA 13.2, power limit 72 W.
- NInferno d0846d74f.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 --spec none
```
