# Muse Glimmer 30B on the RTX 4060 Ti 16 GB

[RTX 4060 Ti 16 GB](../../gpus/rtx4060ti.md) · [Muse Glimmer 30B](../../models/muse-glimmer-30b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 45.8 tok/s:

```bash
ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-IQ3_XXS --with-drafters --spec dflash --draft-tokens 7
```

8 concurrent chats, 118 tok/s over all streams:

```bash
ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-IQ3_XXS --spec none --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Muse-Glimmer-30B-GGUF` UD-IQ3_XXS | dflash ×3 | auto (bf16) | fast | 925 | 42.3 | 42.8 | – | – | 2026-12-03 |
| `unsloth/Muse-Glimmer-30B-GGUF` UD-IQ3_XXS | dflash ×7 | auto (bf16) | fast | 927 | 45.4 | 45.8 | – | – | 2026-12-02 |
| `unsloth/Muse-Glimmer-30B-GGUF` UD-IQ3_XXS | off | auto (bf16/fp8) | fast | 945 | 21.4 | 21.7 | 77.6 | 118 | 2026-12-02 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**Muse-Glimmer-30B-UD-IQ3_XXS** ([`unsloth/Muse-Glimmer-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 950 | 325 ×2.92 | 928 ×1.02 | 886 ×1.07 | 922 ×1.03 |
| Decode @24K | 21.2 | 15.4 ×1.38 | 20.4 ×1.04 | 19.9 ×1.07 | 20.4 ×1.04 |
| C=1 | 21.6 | 19.5 ×1.10 | 21.4 ×1.01 |  |  |
| C=1 long answers | 21.6 | 19.5 ×1.11 | 21.3 ×1.01 |  | 21.3 ×1.01 |
| C=4 | 80.0 | 70.3 ×1.14 | 76.1 ×1.05 |  |  |
| C=4 long answers | 79.9 | 70.1 ×1.14 | 76.1 ×1.05 |  | 73.0 ×1.10 |
| C=8 | 122 | 108 ×1.13 | 123 **×0.99** |  |  |
| C=8 long answers | 122 | 107 ×1.14 | 122 ×1.00 |  | 114 ×1.07 |

All engines on this GPU: [comparisons](../../compare/gpus/rtx4060ti.md).

## Measurement

- NVIDIA GeForce RTX 4060 Ti: driver 615.71.09, power limit 165 W.
- NInferno 0.1.0-beta.1.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 
--max-context 32768 --max-concurrency 1 --spec dflash --draft-tokens 7
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 
```
