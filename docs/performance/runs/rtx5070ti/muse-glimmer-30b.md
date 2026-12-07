# Muse Glimmer 30B on the RTX 5070 Ti

[RTX 5070 Ti](../../gpus/rtx5070ti.md) · [Muse Glimmer 30B](../../models/muse-glimmer-30b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 107 tok/s:

```bash
ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-IQ3_XXS --with-drafters --spec dflash --draft-tokens 3
```

8 concurrent chats, 269 tok/s over all streams:

```bash
ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-IQ3_XXS --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Muse-Glimmer-30B-GGUF` UD-IQ3_XXS | dflash ×3 | auto (bf16/fp8) | fast | 2,194 | 109 | 107 | 243 | – | 2026-12-07 |
| `unsloth/Muse-Glimmer-30B-GGUF` UD-IQ3_XXS | off | auto (bf16/fp8) | fast | 2,241 | 58.0 | 58.3 | 194 | 269 | 2026-12-07 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**Muse-Glimmer-30B-UD-IQ3_XXS** ([`unsloth/Muse-Glimmer-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 2,296 | 611 ×3.76 | 1,995 ×1.15 | 1,959 ×1.17 | 2,024 ×1.13 |
| Decode @24K | 59.2 | 28.4 ×2.09 | 52.9 ×1.12 | 49.3 ×1.20 | 54.1 ×1.09 |
| C=1 | 60.0 | 45.1 ×1.33 | 55.5 ×1.08 |  |  |
| C=1 long answers | 60.0 | 45.0 ×1.33 | 57.0 ×1.05 |  | 56.6 ×1.06 |
| C=4 | 201 | 153 ×1.31 | 166 ×1.21 |  |  |
| C=4 long answers | 200 | 152 ×1.32 | 169 ×1.19 |  | 155 ×1.29 |
| C=8 | 290 | 224 ×1.30 | 220 ×1.32 |  |  |
| C=8 long answers | 289 | 223 ×1.30 | 272 ×1.06 |  | 238 ×1.21 |

**Muse-Glimmer-30B-UD-IQ3_XXS** ([`unsloth/Muse-Glimmer-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,307 | 2,027 ×1.14 | 2,012 ×1.15 | 2,003 ×1.15 |
| Decode @24K | 58.9 | 50.5 ×1.16 | 50.0 ×1.18 | 50.0 ×1.18 |
| C=1 | 59.8 | 56.4 ×1.06 |  |  |
| C=1 long answers | 59.8 | 56.3 ×1.06 |  | 55.1 ×1.08 |
| C=4 | 200 | 165 ×1.21 |  |  |
| C=4 long answers | 200 | 165 ×1.21 |  | 163 ×1.22 |
| C=8 | 289 | 265 ×1.09 |  |  |
| C=8 long answers | 289 | 214 ×1.35 |  | 211 ×1.37 |

All engines on this GPU: [comparisons](../../compare/gpus/rtx5070ti.md).

## Measurement

- NVIDIA GeForce RTX 5070 Ti: driver 615.71.09, power limit 300 W.
- NInferno 0.1.0-beta.3.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 --spec dflash --draft-tokens 3
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 
```
