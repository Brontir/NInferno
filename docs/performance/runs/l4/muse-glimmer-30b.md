# Muse Glimmer 30B on the L4

[L4](../../gpus/l4.md) · [Muse Glimmer 30B](../../models/muse-glimmer-30b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 26.8 tok/s:

```bash
ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters
```

8 concurrent chats, 83.0 tok/s over all streams:

```bash
ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --spec none --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Muse-Glimmer-30B-GGUF` UD-Q4_K_XL | dflash ×7 | auto (bf16) | fast | 780 | 33.4 | 26.8 | – | – | 2026-12-03 |
| `unsloth/Muse-Glimmer-30B-GGUF` UD-Q4_K_XL | off | auto (bf16) | fast | 782 | 15.8 | 16.0 | 57.3 | 83.0 | 2026-12-03 |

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
