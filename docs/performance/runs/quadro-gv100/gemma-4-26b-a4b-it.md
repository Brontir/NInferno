# Gemma 4 26B-A4B on the Quadro GV100

[Quadro GV100](../../gpus/quadro-gv100.md) · [Gemma 4 26B-A4B](../../models/gemma-4-26b-a4b-it.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 170 tok/s:

```bash
ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3
```

8 concurrent chats, 263 tok/s over all streams:

```bash
ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/gemma-4-26B-A4B-it-GGUF` UD-Q4_K_XL | mtp ×3 | auto (bf16) | fast | 2,149 | 142 | 170 | 259 | 263 | 2026-12-04 |
| `unsloth/gemma-4-26B-A4B-it-GGUF` UD-Q4_K_XL | off | auto (bf16) | fast | 2,149 | 86.5 | 108 | 221 | 263 | 2026-12-04 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**NVFP4** ([`RedHatAI/gemma-4-26B-A4B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) |
|---|---:|---:|
| Prefill 24K | 1,404 | 527 ×2.67 |
| Decode @24K | 82.5 | 10.7 ×7.68 |
| C=1 | 99.3 | 29.2 ×3.40 |

**gemma-4-26B_q4_0-it** ([`google/gemma-4-26B-A4B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) | [ninfer-all](../../compare/engines/ninfer-all.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,718 | 2,479 **×0.69** | 208 ×8.26 | 2,233 **×0.77** | 2,892 **×0.59** |
| Decode @24K | 101 | 88.7 ×1.14 | 15.1 ×6.69 | 87.3 ×1.16 | 111 **×0.91** |
| C=1 | 128 | 104 ×1.23 |  |  | 125 ×1.02 |
| C=1 long answers | 127 | 104 ×1.23 |  | 102 ×1.25 |  |
| C=4 | 265 | 244 ×1.09 |  |  | 272 **×0.98** |
| C=4 long answers | 265 | 244 ×1.08 |  | 243 ×1.09 |  |
| C=8 | 302 | 271 ×1.11 |  |  | 310 **×0.97** |
| C=8 long answers | 302 | 269 ×1.12 |  | 267 ×1.13 |  |

**gemma-4-26B-A4B-it-UD-Q4_K_XL** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 2,376 | 518 ×4.59 | 2,489 **×0.95** | 214 ×11.09 | 2,184 ×1.09 |
| Decode @24K | 86.2 | 10.8 ×7.96 | 76.8 ×1.12 | 14.7 ×5.88 | 75.7 ×1.14 |
| C=1 | 108 | 29.9 ×3.60 | 87.6 ×1.23 | 81.6 ×1.32 |  |
| C=1 long answers | 107 |  | 87.7 ×1.22 |  | 85.3 ×1.26 |
| C=4 | 231 |  | 225 ×1.03 |  |  |
| C=4 long answers | 232 |  | 224 ×1.04 |  | 222 ×1.04 |
| C=8 | 276 |  | 272 ×1.02 |  |  |
| C=8 long answers | 276 |  | 240 ×1.15 |  | 239 ×1.16 |

All engines on this GPU: [comparisons](../../compare/gpus/quadro-gv100.md).

## Measurement

- Quadro GV100: driver 580.178.04, CUDA 13.0, power limit 250 W.
- NInferno 0.1.0-beta.2.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 
--max-context 32768 --max-concurrency 8 --spec none
```
