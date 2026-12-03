# gpt-oss-20b on the L4

[L4](../../gpus/l4.md) · [gpt-oss-20b](../../models/gpt-oss-20b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 74.5 tok/s:

```bash
ninferno-serve openai/gpt-oss-20b --with-drafters
```

8 concurrent chats, 168 tok/s over all streams:

```bash
ninferno-serve openai/gpt-oss-20b --spec none --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `openai/gpt-oss-20b` | dflash ×7 | auto (fp8) | fast | 3,755 | 61.8 | 74.5 | 129 | – | 2026-12-03 |
| `openai/gpt-oss-20b` | off | auto (fp8) | fast | 3,829 | 57.4 | 60.1 | 130 | 168 | 2026-12-03 |

## Measurement

- NVIDIA L4: driver 595.91.07, CUDA 13.2, power limit 72 W.
- NInferno d0846d74f.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 --spec none
```
