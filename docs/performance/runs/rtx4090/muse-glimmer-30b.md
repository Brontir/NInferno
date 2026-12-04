# Muse Glimmer 30B on the RTX 4090

[RTX 4090](../../gpus/rtx4090.md) · [Muse Glimmer 30B](../../models/muse-glimmer-30b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 137 tok/s:

```bash
ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash --draft-tokens 7
```

8 concurrent chats, 489 tok/s over all streams:

```bash
ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Muse-Glimmer-30B-GGUF` UD-Q4_K_XL | dflash ×3 | auto (bf16) | fast | 3,478 | 128 | 122 | 308 | 489 | 2026-12-04 |
| `unsloth/Muse-Glimmer-30B-GGUF` UD-Q4_K_XL | dflash ×7 | auto (bf16) | fast | 3,495 | 134 | 137 | 342 | 462 | 2026-12-02 |
| `unsloth/Muse-Glimmer-30B-GGUF` UD-Q4_K_XL | off | auto (bf16) | fast | 3,568 | 57.5 | 58.5 | 212 | 331 | 2026-12-04 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**Muse-Glimmer-30B-UD-IQ3_XXS** ([`unsloth/Muse-Glimmer-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,485 | 3,260 ×1.07 | 3,108 ×1.12 | 3,224 ×1.08 |
| Decode @24K | 65.6 | 62.7 ×1.05 | 58.5 ×1.12 | 62.5 ×1.05 |
| C=1 | 66.9 | 65.7 ×1.02 |  |  |
| C=1 long answers | 67.0 | 65.7 ×1.02 |  | 65.1 ×1.03 |
| C=4 | 240 | 218 ×1.10 |  |  |
| C=4 long answers | 240 | 217 ×1.10 |  | 190 ×1.26 |
| C=8 | 369 | 255 ×1.45 |  |  |
| C=8 long answers | 368 | 253 ×1.46 |  | 217 ×1.70 |

**Muse-Glimmer-30B-UD-Q4_K_XL** ([`unsloth/Muse-Glimmer-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 3,611 | 1,071 ×3.37 | 3,399 ×1.06 | 3,135 ×1.15 | 3,386 ×1.07 |
| Decode @24K | 57.0 | 29.9 ×1.91 | 52.4 ×1.09 | 49.8 ×1.14 | 52.4 ×1.09 |
| C=1 | 58.0 | 53.0 ×1.09 | 54.4 ×1.07 |  |  |
| C=1 long answers | 58.0 | 52.9 ×1.10 | 54.3 ×1.07 |  | 54.2 ×1.07 |
| C=4 | 217 | 178 ×1.22 | 193 ×1.12 |  |  |
| C=4 long answers | 216 | 177 ×1.22 | 193 ×1.12 |  | 171 ×1.26 |
| C=8 | 343 | 260 ×1.32 | 231 ×1.48 |  |  |
| C=8 long answers | 342 | 258 ×1.33 | 231 ×1.48 |  | 199 ×1.72 |

All engines on this GPU: [comparisons](../../compare/gpus/rtx4090.md).

## Measurement

- NVIDIA GeForce RTX 4090: driver 615.71.09, power limit 450 W.
- NInferno 0.1.0-beta.1, 0.1.0-beta.2-rc.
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
