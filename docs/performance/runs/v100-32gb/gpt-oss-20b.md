# gpt-oss-20b on the Tesla V100 32 GB

[Tesla V100 32 GB](../../gpus/v100-32gb.md) · [gpt-oss-20b](../../models/gpt-oss-20b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 145 tok/s:

```bash
ninferno-serve openai/gpt-oss-20b --spec none
```

8 concurrent chats, 278 tok/s over all streams:

```bash
ninferno-serve openai/gpt-oss-20b --with-drafters --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `openai/gpt-oss-20b` | dflash ×7 | auto (bf16) | fast | 3,181 | 66.5 | 106 | 258 | 278 | 2026-12-05 |
| `openai/gpt-oss-20b` | off | auto (bf16) | fast | 3,222 | 126 | 145 | 259 | 278 | 2026-12-05 |

## Measurement

- Tesla V100-SXM2-32GB: driver 580.65.06, CUDA 13.0, power limit 300 W.
- NInferno 0.1.0-beta.2.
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
