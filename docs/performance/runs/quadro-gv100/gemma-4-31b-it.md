# Gemma 4 31B on the Quadro GV100

[Quadro GV100](../../gpus/quadro-gv100.md) · [Gemma 4 31B](../../models/gemma-4-31b-it.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 63.5 tok/s:

```bash
ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters
```

8 concurrent chats, 123 tok/s over all streams:

```bash
ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/gemma-4-31B-it-GGUF` UD-Q4_K_XL | mtp ×3 | auto (bf16) | fast | 513 | 51.1 | 59.0 | 110 | – | 2026-12-07 |
| `unsloth/gemma-4-31B-it-GGUF` UD-Q4_K_XL | mtp ×5 | auto (bf16) | fast | 513 | 51.7 | 63.5 | 112 | 123 | 2026-12-08 |
| `unsloth/gemma-4-31B-it-GGUF` UD-Q4_K_XL | off | auto (bf16) | fast | 515 | 21.9 | 26.2 | 72.2 | 102 | 2026-12-08 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**NVFP4** ([`RedHatAI/gemma-4-31B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-31B-it-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) |
|---|---:|---:|
| Prefill 24K | 542 | 67.8 ×8.01 |
| Decode @24K | 19.9 | 3.0 ×6.69 |
| C=1 | 22.7 | 4.6 ×4.93 |

**gemma-4-31B_q4_0-it** ([`google/gemma-4-31B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 28.9 | 28.8 ×1.01 |  |
| C=1 long answers (context 8192) | 28.9 | 28.6 ×1.01 | 28.2 ×1.02 |

**gemma-4-31B_q4_0-it** ([`google/gemma-4-31B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) | [ninfer-all](../../compare/engines/ninfer-all.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 573 | 63.5 ×9.03 | 609 **×0.94** | 547 ×1.05 | 571 ×1.00 |
| Decode @24K | 23.6 | 3.0 ×7.83 | 24.6 **×0.96** | 24.5 **×0.96** | 25.4 **×0.93** |
| C=1 | 28.9 | 4.7 ×6.19 | 28.7 ×1.01 |  | 29.1 **×0.99** |
| C=1 long answers | 28.9 |  | 28.6 ×1.01 | 28.5 ×1.01 |  |
| C=4 | 81.4 |  | 87.8 **×0.93** |  | 87.1 **×0.93** |
| C=4 long answers | 81.1 |  | 87.0 **×0.93** | 87.2 **×0.93** |  |

**gemma-4-31B_q4_0-it** ([`google/gemma-4-31B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits · prefill batch 512

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) |
|---|---:|---:|
| C=8 | 98.2 | 97.4 ×1.01 |
| C=8 long answers | 97.8 | 96.3 ×1.02 |

All engines on this GPU: [comparisons](../../compare/gpus/quadro-gv100.md).

## Measurement

- Quadro GV100: driver 580.178.04, CUDA 13.0, power limit 250 W.
- NInferno 0.1.0-beta.3.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 
--max-context 32768 --max-concurrency 1 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 
--max-context 32768 --max-concurrency 4 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 
--max-context 32768 --max-concurrency 8 --spec none
```
