# Inkling-2-Mini on the Quadro GV100

[Quadro GV100](../../gpus/quadro-gv100.md) · [Inkling-2-Mini](../../models/inkling-2-mini.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 24.3 tok/s:

```bash
ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-Q4_K_M
```

8 concurrent chats, 50.1 tok/s over all streams:

```bash
ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-Q4_K_M --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---|
| `unsloth/Inkling-2-Mini-GGUF` UD-Q4_K_M | off | auto (bf16) | fast | 300 | 23.0 | 24.3 | 50.1 | 2026-12-07 |

## Measurement

- Quadro GV100: driver 580.178.04, CUDA 13.0, power limit 250 W.
- NInferno 0.1.0-beta.3.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1
--max-context 32768 --max-concurrency 8
```
