# gpt-oss-20b on the Quadro GV100

[Quadro GV100](../../gpus/quadro-gv100.md) · [gpt-oss-20b](../../models/gpt-oss-20b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 117 tok/s:

```bash
ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters
```

8 concurrent chats, 274 tok/s over all streams:

```bash
ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---|
| `ggml-org/gpt-oss-20b-GGUF` | dflash ×5 | auto (bf16) | fast | 2,816 | 68.6 | 117‡ | 274 | 2026-12-07 |

‡ auto picks DFlash ×5; plain is about 20 % faster here ([#1367](https://github.com/Brontir/NInferno/issues/1367))

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**gpt-oss-20b-MXFP4** ([`ggml-org/gpt-oss-20b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 3,133 | 640 ×4.89 | 2,996 ×1.05 | 2,003 ×1.56 | 2,925 ×1.07 |
| Decode @24K | 127 | 19.1 ×6.68 | 118 ×1.08 | 92.4 ×1.38 | 117 ×1.09 |
| C=1 | 150 | 50.2 ×2.99 | 131 ×1.14 | 144 ×1.04 |  |
| C=1 long answers | 150 |  | 131 ×1.15 |  | 128 ×1.16 |
| C=4 | 257 |  | 260 **×0.99** | 220 ×1.17 |  |
| C=4 long answers | 263 |  | 261 ×1.01 |  | 260 ×1.01 |
| C=8 | 282 |  | 275 ×1.03 | 234 ×1.21 |  |
| C=8 long answers | 292 |  | 277 ×1.05 |  | 277 ×1.05 |

**MXFP4** ([`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) |
|---|---:|---:|
| Prefill 24K | 3,111 | 652 ×4.77 |
| Decode @24K | 106 | 19.5 ×5.42 |
| C=1 | 120 | 52.5 ×2.29 |

All engines on this GPU: [comparisons](../../compare/gpus/quadro-gv100.md).

## Measurement

- Quadro GV100: driver 580.178.04, CUDA 13.0, power limit 250 W.
- NInferno 0f2804439.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1
--max-context 32768 --max-concurrency 8
```
