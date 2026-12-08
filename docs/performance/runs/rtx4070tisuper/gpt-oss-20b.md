# gpt-oss-20b on the RTX 4070 Ti SUPER

[RTX 4070 Ti SUPER](../../gpus/rtx4070tisuper.md) · [gpt-oss-20b](../../models/gpt-oss-20b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 226 tok/s:

```bash
ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters
```

8 concurrent chats, 575 tok/s over all streams:

```bash
ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---|
| `ggml-org/gpt-oss-20b-GGUF` | dflash ×7 | auto (fp8) | fast | 9,497 | 183 | 226 | 575 | 2026-12-07 |

## Measurement

- NVIDIA GeForce RTX 4070 Ti SUPER: driver 615.71.09, power limit 285 W.
- NInferno 0.1.0-beta.3.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1
--max-context 32768 --max-concurrency 8
```
