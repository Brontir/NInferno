# Qwen3.6-35B-A3B on the RTX 4060 Ti 16 GB

[RTX 4060 Ti 16 GB](../../gpus/rtx4060ti.md) · [Qwen3.6-35B-A3B](../../models/qwen3.6-35b-a3b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 174 tok/s:

```bash
ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --spec dflash --draft-tokens 7
```

8 concurrent chats, 361 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ3_XXS --spec none --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen3.6-35B-A3B-GGUF` UD-IQ3_XXS | dflash ×7 | auto (int8) | fast | 4,469 | 170 | 174 | 327 | 320 | 2026-12-02 |
| `unsloth/Qwen3.6-35B-A3B-GGUF` UD-IQ3_XXS | off | auto (int8/k8v4) | fast | 4,556 | 105 | 115 | 284 | 361 | 2026-12-02 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**Qwen3.6-35B-A3B-UD-IQ2_XXS** ([`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 4,519 | 3,636 ×1.24 | 3,028 ×1.49 | 3,585 ×1.26 |
| Decode @24K | 104 | 83.5 ×1.24 | 87.7 ×1.18 | 83.0 ×1.25 |
| C=1 | 125 | 96.8 ×1.29 | 102 ×1.23 |  |
| C=1 long answers | 124 | 96.8 ×1.29 |  | 95.5 ×1.30 |
| C=4 | 292 | 235 ×1.24 | 139 ×2.11 |  |
| C=4 long answers | 294 | 237 ×1.24 |  | 185 ×1.59 |
| C=8 | 356 | 243 ×1.47 | 149 ×2.39 |  |
| C=8 long answers | 363 | 282 ×1.29 |  | 172 ×2.11 |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 4,238 | 1,875 ×2.26 | 4,237 ×1.00 | 3,487 ×1.22 | 2,942 ×1.44 | 3,453 ×1.23 |
| Decode @24K | 91.2 | 83.9 ×1.09 | 91.2 ×1.00 | 74.1 ×1.23 | 78.6 ×1.16 | 73.7 ×1.24 |
| C=1 | 107 | 96.0 ×1.11 | 107 ×1.00 | 84.0 ×1.27 |  |  |
| C=1 long answers | 106 | 95.7 ×1.11 | 106 **×1.00** | 83.8 ×1.27 |  | 83.3 ×1.28 |
| C=4 | 258 | 236 ×1.09 | 258 **×1.00** | 206 ×1.25 |  |  |
| C=4 long answers | 261 | 239 ×1.09 | 261 **×1.00** | 209 ×1.25 |  | 157 ×1.66 |
| C=8 | 339 | 303 ×1.12 | 340 **×1.00** | 220 ×1.54 |  |  |
| C=8 long answers | 347 | 311 ×1.12 | 348 **×1.00** | 254 ×1.37 |  | 169 ×2.05 |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) |
|---|---:|---:|
| C=1 (context 8192) | 185 | 129 ×1.43 |
| C=8 (context 2048) | 427 | 319 ×1.34 |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 4,203 | 1,857 ×2.26 | 4,205 **×1.00** | 3,260 ×1.29 |
| Decode @24K | 169 | 155 ×1.09 | 169 ×1.00 | 122 ×1.38 |
| C=1 | 185 | 172 ×1.08 | 185 ×1.00 | 129 ×1.44 |
| C=4 | 341 | 219 ×1.56 | 341 **×1.00** | 264 ×1.29 |
| C=8 | 450 | 265 ×1.70 | 443 ×1.02 |  |

All engines on this GPU: [comparisons](../../compare/gpus/rtx4060ti.md).

## Measurement

- NVIDIA GeForce RTX 4060 Ti: driver 615.71.09, power limit 165 W.
- NInferno 0.1.0-beta.1.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 
--max-context 32768 --max-concurrency 1 --spec none 
--max-context 32768 --max-concurrency 4 --spec dflash --draft-tokens 7 
--max-context 32768 --max-concurrency 4 --spec none 
--max-context 32768 --max-concurrency 8 --spec dflash --draft-tokens 7 
--max-context 32768 --max-concurrency 8 --spec none 
```
