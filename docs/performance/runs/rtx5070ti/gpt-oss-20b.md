# gpt-oss-20b on the RTX 5070 Ti

[RTX 5070 Ti](../../gpus/rtx5070ti.md) · [gpt-oss-20b](../../models/gpt-oss-20b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 288 tok/s:

```bash
ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters
```

8 concurrent chats, 863 tok/s over all streams:

```bash
ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `ggml-org/gpt-oss-20b-GGUF` | dflash ×7 | auto (fp8) | fast | 12,564 | 243 | 288 | 590 | 863 | 2026-12-08 |
| `ggml-org/gpt-oss-20b-GGUF` | off | auto (fp8) | fast | 12,819 | 250 | 267 | 510 | 657 | 2026-12-07 |
| `openai/gpt-oss-20b` | dflash ×7 | auto (fp8) | fast | 10,390 | 194 | 253 | 559 | 712 | 2026-12-07 |
| `openai/gpt-oss-20b` | off | auto (fp8) | fast | 10,647 | 184 | 193 | 429 | 578 | 2026-12-07 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**gpt-oss-20b-MXFP4** ([`ggml-org/gpt-oss-20b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 12,622 | 4,803 ×2.63 | 10,330 ×1.22 | 7,472 ×1.69 | 10,246 ×1.23 |
| Decode @24K | 233 | 107 ×2.18 | 197 ×1.18 | 192 ×1.21 | 192 ×1.21 |
| C=1 | 267 | 241 ×1.11 | 228 ×1.17 | 226 ×1.18 |  |
| C=1 long answers | 267 | 240 ×1.11 | 228 ×1.17 |  | 220 ×1.21 |
| C=4 | 531 | 485 ×1.10 | 436 ×1.22 | 351 ×1.51 |  |
| C=4 long answers | 554 | 502 ×1.10 | 450 ×1.23 |  | 314 ×1.76 |
| C=8 | 684 | 626 ×1.09 | 453 ×1.51 |  |  |
| C=8 long answers | 727 | 655 ×1.11 | 523 ×1.39 |  | 332 ×2.19 |

**gpt-oss-20b-MXFP4** ([`ggml-org/gpt-oss-20b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 12,465 | 10,420 ×1.20 | 7,985 ×1.56 | 10,252 ×1.22 |
| Decode @24K | 249 | 172 ×1.45 | 170 ×1.47 | 167 ×1.49 |
| C=1 | 267 | 219 ×1.22 | 221 ×1.21 |  |
| C=1 long answers | 267 | 221 ×1.21 |  | 213 ×1.25 |
| C=4 | 532 | 421 ×1.26 | 344 ×1.55 |  |
| C=4 long answers | 548 | 432 ×1.27 |  | 358 ×1.53 |
| C=8 | 683 | 446 ×1.53 | 381 ×1.79 |  |
| C=8 long answers | 719 | 457 ×1.57 |  | 378 ×1.90 |

**MXFP4** ([`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) |
|---|---:|---:|
| Prefill 24K | 11,612 | 4,468 ×2.60 |
| Decode @24K | 176 | 93.7 ×1.88 |
| C=1 | 195 | 182 ×1.07 |
| C=4 | 451 | 416 ×1.09 |
| C=8 | 612 | 554 ×1.11 |

All engines on this GPU: [comparisons](../../compare/gpus/rtx5070ti.md).

## Measurement

- NVIDIA GeForce RTX 5070 Ti: driver 615.71.09, power limit 300 W.
- NInferno 0.1.0-beta.3.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 
--max-context 32768 --max-concurrency 1 --spec dflash --draft-tokens 7
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 1 --spec none 
--max-context 32768 --max-concurrency 4 --spec dflash --draft-tokens 7 
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 
--max-context 32768 --max-concurrency 8 --spec dflash --draft-tokens 7 
--max-context 32768 --max-concurrency 8 --spec none
--max-context 32768 --max-concurrency 8 --spec none 
```
