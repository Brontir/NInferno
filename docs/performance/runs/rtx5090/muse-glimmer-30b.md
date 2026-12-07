# Muse Glimmer 30B on the RTX 5090

[RTX 5090](../../gpus/rtx5090.md) · [Muse Glimmer 30B](../../models/muse-glimmer-30b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 211 tok/s:

```bash
ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash --draft-tokens 7
```

8 concurrent chats, 765 tok/s over all streams:

```bash
ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Muse-Glimmer-30B-GGUF` UD-Q4_K_XL | dflash ×3 | auto (bf16) | fast | 4,283 | 203 | 196 | 473 | 765 | 2026-12-07 |
| `unsloth/Muse-Glimmer-30B-GGUF` UD-Q4_K_XL | dflash ×7 | auto (bf16) | fast | 4,270 | 221 | 211 | 513 | 658 | 2026-12-07 |
| `unsloth/Muse-Glimmer-30B-GGUF` UD-Q4_K_XL | off | auto (bf16) | fast | 4,312 | 93.7 | 96.0 | 348 | 531 | 2026-12-07 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**Muse-Glimmer-30B-UD-IQ3_XXS** ([`unsloth/Muse-Glimmer-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 4,227 | 4,244 **×1.00** | 3,946 ×1.07 | 4,163 ×1.02 |
| Decode @24K | 99.1 | 94.8 ×1.04 | 84.7 ×1.17 | 93.7 ×1.06 |
| C=1 | 102 | 99.4 ×1.03 |  |  |
| C=1 long answers | 102 | 99.8 ×1.02 |  | 96.9 ×1.05 |
| C=4 | 357 | 307 ×1.16 |  |  |
| C=4 long answers | 357 | 306 ×1.17 |  | 264 ×1.35 |
| C=8 | 521 | 459 ×1.14 |  |  |
| C=8 long answers | 522 | 456 ×1.14 |  | 305 ×1.71 |

**Muse-Glimmer-30B-UD-Q4_K_XL** ([`unsloth/Muse-Glimmer-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 4,439 | 1,327 ×3.35 | 4,331 ×1.02 | 3,952 ×1.12 | 4,438 ×1.00 |
| Decode @24K | 91.8 | 38.6 ×2.38 | 83.7 ×1.10 | 77.8 ×1.18 | 83.6 ×1.10 |
| C=1 | 94.3 | 79.6 ×1.19 | 87.8 ×1.07 |  |  |
| C=1 long answers | 94.3 | 79.4 ×1.19 | 87.9 ×1.07 |  | 87.3 ×1.08 |
| C=4 | 355 | 255 ×1.39 | 313 ×1.14 |  |  |
| C=4 long answers | 355 | 253 ×1.40 | 313 ×1.13 |  | 269 ×1.32 |
| C=8 | 534 | 364 ×1.47 | 371 ×1.44 |  |  |
| C=8 long answers | 533 | 360 ×1.48 | 483 ×1.10 |  | 311 ×1.71 |

All engines on this GPU: [comparisons](../../compare/gpus/rtx5090.md).

## Measurement

- NVIDIA GeForce RTX 5090: driver 615.71.09, power limit 575 W.
- NInferno 0.1.0-beta.3.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 
--max-context 32768 --max-concurrency 1 --spec dflash --draft-tokens 7
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 
--max-context 32768 --max-concurrency 4 --spec dflash --draft-tokens 7
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 
--max-context 32768 --max-concurrency 8 --spec dflash --draft-tokens 7
--max-context 32768 --max-concurrency 8 --spec none
```
