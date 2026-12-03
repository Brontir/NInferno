# gpt-oss-20b on the A10

[A10](../../gpus/a10.md) · [gpt-oss-20b](../../models/gpt-oss-20b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 120 tok/s:

```bash
ninferno-serve openai/gpt-oss-20b --with-drafters
```

8 concurrent chats, 271 tok/s over all streams:

```bash
ninferno-serve openai/gpt-oss-20b --spec none --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `openai/gpt-oss-20b` | dflash ×7 | auto (bf16) | fast | 4,336 | 95.5 | 120 | 223 | 271 | 2026-12-03 |
| `openai/gpt-oss-20b` | off | auto (bf16) | fast | 4,384 | 96.4 | 105 | 223 | 271 | 2026-12-03 |

## Measurement

- NVIDIA A10: driver 595.91.07, CUDA 13.2, power limit 150 W.
- NInferno d0846d74f.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 
--max-context 32768 --max-concurrency 8 --spec none
```
