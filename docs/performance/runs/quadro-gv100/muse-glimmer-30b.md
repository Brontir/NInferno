# Muse Glimmer 30B on the Quadro GV100

[Quadro GV100](../../gpus/quadro-gv100.md) · [Muse Glimmer 30B](../../models/muse-glimmer-30b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 59.2 tok/s:

```bash
ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters
```

8 concurrent chats, 151 tok/s over all streams:

```bash
ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Muse-Glimmer-30B-GGUF` UD-Q4_K_XL | dflash ×3 | auto (bf16) | fast | 844 | 60.0 | 59.2 | 107 | 151 | 2026-12-05 |
| `unsloth/Muse-Glimmer-30B-GGUF` UD-Q4_K_XL | off | auto (bf16) | fast | 841 | 32.1 | 35.0 | 107 | 151 | 2026-12-05 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**Muse-Glimmer-30B-UD-Q4_K_XL** ([`unsloth/Muse-Glimmer-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 970 | 77.2 ×12.56 | 1,019 **×0.95** | 358 ×2.71 | 997 **×0.97** |
| Decode @24K | 31.8 | 3.7 ×8.55 | 32.4 **×0.98** | 30.8 ×1.03 | 32.3 **×0.98** |
| C=1 | 34.8 | 5.2 ×6.68 | 33.2 ×1.05 |  |  |
| C=1 long answers | 34.8 |  | 33.2 ×1.05 |  | 33.0 ×1.06 |
| C=4 | 109 |  | 90.3 ×1.21 |  |  |
| C=4 long answers | 109 |  | 89.7 ×1.22 |  | 89.5 ×1.22 |
| C=8 | 156 |  | 115 ×1.35 |  |  |
| C=8 long answers | 155 |  | 114 ×1.36 |  | 132 ×1.17 |

All engines on this GPU: [comparisons](../../compare/gpus/quadro-gv100.md).

## Measurement

- Quadro GV100: driver 580.178.04, CUDA 13.0, power limit 250 W.
- NInferno 0.1.0-beta.2.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 
--max-context 32768 --max-concurrency 8 --spec none
```
