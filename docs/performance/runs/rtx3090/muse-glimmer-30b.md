# Muse Glimmer 30B on the RTX 3090

[RTX 3090](../../gpus/rtx3090.md) · [Muse Glimmer 30B](../../models/muse-glimmer-30b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 94.5 tok/s:

```bash
ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash --draft-tokens 7
```

8 concurrent chats, 335 tok/s over all streams:

```bash
ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Muse-Glimmer-30B-GGUF` UD-Q4_K_XL | dflash ×3 | auto (bf16) | fast | 1,559 | 91.7 | 87.1 | 234 | 335 | 2026-12-07 |
| `unsloth/Muse-Glimmer-30B-GGUF` UD-Q4_K_XL | dflash ×7 | auto (bf16) | fast | 1,545 | 99.2 | 94.5 | 224 | 270 | 2026-12-07 |
| `unsloth/Muse-Glimmer-30B-GGUF` UD-Q4_K_XL | off | auto (bf16) | fast | 1,598 | 50.4 | 51.6 | 157 | 242 | 2026-12-07 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**Muse-Glimmer-30B-UD-IQ3_XXS** ([`unsloth/Muse-Glimmer-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,546 | 1,580 **×0.98** | 1,521 ×1.02 | 1,570 **×0.98** |
| Decode @24K | 53.8 | 47.6 ×1.13 | 42.3 ×1.27 | 47.5 ×1.13 |
| C=1 | 55.0 | 48.2 ×1.14 |  |  |
| C=1 long answers | 55.0 | 48.4 ×1.14 |  | 47.8 ×1.15 |
| C=4 | 183 | 130 ×1.41 |  |  |
| C=4 long answers | 184 | 130 ×1.41 |  | 130 ×1.42 |
| C=8 | 240 | 215 ×1.12 |  |  |
| C=8 long answers | 240 | 178 ×1.35 |  | 177 ×1.35 |

**Muse-Glimmer-30B-UD-Q4_K_XL** ([`unsloth/Muse-Glimmer-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,625 | 491 ×3.31 | 1,610 ×1.01 | 1,480 ×1.10 | 1,618 ×1.00 |
| Decode @24K | 49.6 | 22.4 ×2.21 | 46.8 ×1.06 | 43.2 ×1.15 | 46.9 ×1.06 |
| C=1 | 50.8 | 40.5 ×1.25 | 47.6 ×1.07 |  |  |
| C=1 long answers | 50.7 | 40.4 ×1.26 | 47.9 ×1.06 |  | 47.5 ×1.07 |
| C=4 | 163 | 133 ×1.23 | 171 **×0.95** |  |  |
| C=4 long answers | 163 | 132 ×1.24 | 171 **×0.95** |  | 170 **×0.96** |
| C=8 | 250 | 189 ×1.32 | 269 **×0.93** |  |  |
| C=8 long answers | 251 | 187 ×1.34 | 203 ×1.23 |  | 200 ×1.25 |

All engines on this GPU: [comparisons](../../compare/gpus/rtx3090.md).

## Measurement

- NVIDIA GeForce RTX 3090: driver 615.71.09, power limit 390 W.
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
