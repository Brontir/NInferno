# RTX 5070 Ti: NInferno against other engines

GB203, sm_120, 16 GB · [all comparisons](../README.md) · [NInferno on this GPU](../../gpus/rtx5070ti.md)

Tokens per second; beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower). Inputs identical within a table ([rules](../README.md)).

| Against | Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---:|---:|---:|---:|---:|
| [NInferno exact](../engines/ninferno-exact.md) | off | ×2.91 (1.44–4.08) · 14/14 | ×1.64 (1.05–3.88) · 14/14 | ×1.13 (1.03–1.47) · 14/14 | ×1.15 (1.04–1.41) · 14/14 | ×1.11 (1.04–1.37) · 13/13 |
| [NInferno exact](../engines/ninferno-exact.md) | off, long answers | – | – | ×1.20 (1.11–1.47) · 8/8 | ×1.25 (1.10–1.42) · 8/8 | ×1.15 (1.11–1.40) · 7/7 |
| [NInferno exact](../engines/ninferno-exact.md) | mtp ×3 | ×3.61 (2.57–4.09) · 5/5 | ×1.13 (1.06–1.30) · 5/5 | ×1.16 (1.05–1.35) · 5/5 | ×1.81 (1.14–1.91) · 5/5 | ×1.82 (1.09–1.95) · 5/5 |
| [NInferno int8](../engines/ninferno-int8.md) | off | **×1.00** (1.00–2.14) · 4/12 | **×1.00** (1.00–1.02) · 2/12 | ×1.00 (0.99–1.03) · 4/12 | **×1.00** (1.00–1.02) · 3/12 | **×1.00** (1.00–1.02) · 2/12 |
| [NInferno int8](../engines/ninferno-int8.md) | off, long answers | – | – | **×1.00** (1.00–1.00) · 1/9 | **×1.00** (1.00–1.00) · 1/9 | ×1.00 (1.00–1.00) · 6/9 |
| [NInferno int8](../engines/ninferno-int8.md) | mtp ×3 | **×1.00** (0.99–2.13) · 4/10 | **×1.00** (0.98–1.00) · 3/10 | **×1.00** (1.00–1.02) · 2/10 | **×1.00** (0.99–1.01) · 4/10 | ×1.01 (0.98–1.34) · 9/10 |
| [llama.cpp](../engines/llama.cpp.md) | off | ×1.12 (1.04–1.22) · 16/16 | ×1.10 (1.05–1.41) · 16/16 | ×1.10 (1.05–1.44) · 16/16 | ×1.32 (1.13–1.67) · 16/16 | ×1.49 (1.16–2.02) · 13/13 |
| [llama.cpp](../engines/llama.cpp.md) | off, KV 4 bits | ×1.11 (1.06–1.15) · 4/4 | ×1.32 (1.20–1.70) · 4/4 | ×1.20 (1.12–1.50) · 4/4 | ×1.52 (1.40–1.65) · 4/4 | ×1.68 (1.43–1.84) · 4/4 |
| [llama.cpp](../engines/llama.cpp.md) | off, KV 8 bits | ×1.18 (1.03–1.27) · 8/8 | ×1.32 (1.16–1.64) · 8/8 | ×1.17 (1.06–1.51) · 8/8 | ×1.37 (1.17–1.67) · 8/8 | ×1.53 (1.09–2.11) · 7/7 |
| [llama.cpp](../engines/llama.cpp.md) | off, batch 512 | – | – | – | – | ×1.24 · 1/1 |
| [llama.cpp](../engines/llama.cpp.md) | off, context 2048 | – | – | – | – | ×1.34 · 1/1 |
| [llama.cpp](../engines/llama.cpp.md) | off, context 8192 | – | – | ×1.33 · 1/1 | – | – |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers | – | – | ×1.10 (1.05–1.46) · 16/16 | ×1.33 (1.14–1.58) · 16/16 | ×1.54 (1.06–1.95) · 13/13 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, KV 4 bits | – | – | ×1.21 (1.12–1.49) · 4/4 | ×1.51 (1.39–1.67) · 4/4 | ×1.61 (1.41–1.75) · 4/4 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, KV 8 bits | – | – | ×1.17 (1.06–1.51) · 8/8 | ×1.36 (1.18–1.65) · 8/8 | ×1.57 (1.35–2.10) · 7/7 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, batch 512 | – | – | – | – | ×1.23 · 1/1 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, context 2048 | – | – | – | – | ×1.57 · 1/1 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, context 8192 | – | – | ×1.33 · 1/1 | – | – |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3 | ×1.20 (1.15–1.33) · 10/10 | ×1.34 (1.21–1.66) · 10/10 | ×1.41 (1.27–1.61) · 10/10 | ×1.51 (1.23–1.88) · 10/10 | ×1.91 (1.53–2.24) · 7/7 |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3, batch 512 | – | – | – | – | ×1.63 · 1/1 |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3, context 2048 | – | – | – | – | ×1.58 (1.49–1.68) · 2/2 |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3, context 8192 | – | – | ×1.49 (1.36–1.61) · 2/2 | – | – |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off | ×1.29 (1.11–1.69) · 15/15 | ×1.14 (1.07–1.42) · 15/15 | ×1.14 (1.10–1.47) · 13/13 | ×2.24 (1.51–2.94) · 12/12 | ×2.99 (2.11–4.03) · 10/10 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off, KV 4 bits | ×1.30 (1.17–1.47) · 4/4 | ×1.32 (1.19–1.55) · 4/4 | ×1.19 (1.16–1.29) · 3/3 | ×2.50 (2.33–3.09) · 3/3 | ×3.30 (3.06–4.16) · 3/3 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off, KV 8 bits | ×1.31 (1.10–1.65) · 7/7 | ×1.21 (1.13–1.52) · 7/7 | ×1.19 (1.13–1.29) · 5/5 | ×2.33 (1.55–3.10) · 5/5 | ×3.04 (1.79–4.10) · 5/5 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off, context 2048 | – | – | – | – | ×2.89 · 1/1 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off, context 8192 | – | – | ×1.44 · 1/1 | – | – |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | mtp ×3 | ×1.83 (1.60–2.20) · 7/7 | ×1.68 (1.35–1.97) · 7/7 | ×1.76 (1.39–2.13) · 7/7 | – | – |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | mtp ×3, context 8192 | – | – | ×1.65 · 1/1 | – | – |
| [Ollama](../engines/ollama.md) | off | ×1.13 (1.05–1.72) · 17/17 | ×1.10 (1.06–2.13) · 17/17 | – | – | – |
| [Ollama](../engines/ollama.md) | off, KV 4 bits | ×1.12 (1.06–1.17) · 4/4 | ×1.33 (1.20–1.73) · 4/4 | – | – | – |
| [Ollama](../engines/ollama.md) | off, KV 8 bits | ×1.20 (1.05–1.30) · 8/8 | ×1.35 (1.17–1.68) · 8/8 | – | – | – |
| [Ollama](../engines/ollama.md) | off, long answers | – | – | ×1.11 (1.06–2.21) · 17/17 | ×2.62 (1.29–4.66) · 15/15 | ×3.49 (1.21–6.66) · 13/13 |
| [Ollama](../engines/ollama.md) | off, long answers, KV 4 bits | – | – | ×1.21 (1.13–1.53) · 4/4 | ×3.22 (2.38–5.00) · 4/4 | ×4.24 (2.84–6.69) · 4/4 |
| [Ollama](../engines/ollama.md) | off, long answers, KV 8 bits | – | – | ×1.19 (1.08–1.56) · 8/8 | ×2.53 (1.22–4.91) · 7/7 | ×3.55 (1.37–7.28) · 7/7 |
| [Ollama](../engines/ollama.md) | off, long answers, context 8192 | – | – | ×1.80 · 1/1 | – | – |
| [vLLM](../engines/vllm.md) | off | ×1.16 (0.58–1.23) · 3/4 | ×1.05 (1.01–1.10) · 4/4 | ×1.08 (1.01–1.12) · 4/4 | **×0.98** (0.96–1.04) · 2/5 | **×0.97** (0.95–1.02) · 1/5 |
| [vLLM](../engines/vllm.md) | off, KV 8 bits | ×1.22 (0.49–1.31) · 3/5 | ×1.04 (1.01–1.10) · 5/5 | ×1.07 (1.02–1.13) · 5/5 | ×1.00 (1.00–1.01) · 3/5 | **×0.99** (0.96–1.02) · 1/5 |
| [vLLM](../engines/vllm.md) | off, context 2048 | – | – | ×1.07 · 1/1 | – | – |
| [vLLM](../engines/vllm.md) | off, context 8192 | – | – | ×1.07 · 1/1 | – | – |
| [vLLM](../engines/vllm.md) | dflash ×7 | ×1.18 · 1/1 | ×2.52 · 1/1 | ×1.14 · 1/1 | **×0.90** · 0/1 | **×0.96** · 0/1 |
| [vLLM](../engines/vllm.md) | mtp ×3 | **×0.66** · 0/1 | ×2.10 · 1/1 | ×1.47 · 1/1 | ×1.27 · 1/1 | ×1.12 · 1/1 |
| [vLLM](../engines/vllm.md) | mtp ×3, context 8192 | – | – | ×1.48 · 1/1 | – | – |
| [SGLang](../engines/sglang.md) | off | ×1.17 (0.56–1.24) · 3/5 | ×1.05 (0.99–1.07) · 4/5 | ×1.07 (0.98–1.09) · 4/5 | **×0.99** (0.96–1.03) · 2/5 | **×0.96** (0.94–1.02) · 1/5 |
| [SGLang](../engines/sglang.md) | off, KV 8 bits | ×1.23 (0.58–1.36) · 3/5 | ×1.07 (1.00–1.08) · 4/5 | ×1.08 (0.99–1.10) · 4/5 | ×1.03 (0.99–1.05) · 4/5 | ×1.01 (0.98–1.03) · 3/5 |
| [SGLang](../engines/sglang.md) | off, context 2048 | – | – | ×1.07 · 1/1 | – | – |
| [SGLang](../engines/sglang.md) | off, context 8192 | – | – | ×1.07 · 1/1 | – | – |
| [SGLang](../engines/sglang.md) | dflash ×7 | ×1.18 · 1/1 | ×1.25 · 1/1 | ×1.22 · 1/1 | ×1.08 · 1/1 | ×1.34 · 1/1 |
| [SGLang](../engines/sglang.md) | mtp ×3 | **×0.67** · 0/1 | ×1.41 · 1/1 | ×1.51 · 1/1 | ×4.96 · 1/1 | ×6.82 · 1/1 |
| [ninfer-all](../engines/ninfer-all.md) | off | ×1.04 (0.98–1.10) · 1/2 | ×1.08 (1.04–1.12) · 2/2 | ×1.08 (1.01–1.15) · 2/2 | ×1.01 · 1/1 | ×1.11 · 1/1 |
| [ninfer-all](../engines/ninfer-all.md) | mtp ×3 | – | – | – | ×1.02 · 1/1 | – |

## [Qwen3.8-27B](../models/qwen3.8-27b.md)

**Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp** ([`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) | [ninfer-all](../engines/ninfer-all.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 2,140 | 1,821 ×1.18 | 1,661 ×1.29 | 1,818 ×1.18 | 2,174 **×0.98** |
| Decode @24K | 54.6 | 51.1 ×1.07 | 49.4 ×1.11 | 51.0 ×1.07 | 52.5 ×1.04 |
| C=1 | 59.9 | 55.6 ×1.08 | 53.1 ×1.13 |  | 59.4 ×1.01 |
| C=1 long answers | 59.8 | 54.8 ×1.09 |  | 55.4 ×1.08 |  |
| C=4 | 213 | 160 ×1.33 |  |  | 210 ×1.01 |
| C=4 long answers | 211 | 159 ×1.33 |  | 122 ×1.74 |  |
| C=8 | 294 |  |  |  | 264 ×1.11 |

**Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp** ([`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ninfer-all](../engines/ninfer-all.md) |
|---|---:|---:|---:|
| Prefill 24K | 2,129 | 1,736 ×1.23 |  |
| Decode @24K | 138 | 107 ×1.29 |  |
| C=1 | 142 | 102 ×1.39 |  |
| C=4 | 332 | 255 ×1.30 | 325 ×1.02 |

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,886 | 1,789 ×1.05 | 1,705 ×1.11 | 1,781 ×1.06 |
| Decode @24K | 77.0 | 66.0 ×1.17 | 60.8 ×1.27 | 64.5 ×1.19 |
| C=1 | 88.3 | 73.6 ×1.20 | 66.6 ×1.33 |  |
| C=1 long answers | 88.1 | 73.5 ×1.20 |  | 71.6 ×1.23 |
| C=4 | 270 | 175 ×1.54 | 99.8 ×2.71 |  |
| C=4 long answers | 269 | 175 ×1.54 |  | 121 ×2.22 |
| C=8 | 321 | 213 ×1.51 | 108 ×2.97 |  |
| C=8 long answers | 319 | 213 ×1.50 |  | 128 ×2.50 |

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 2,047 | 502 ×4.08 | 2,056 **×1.00** | 1,762 ×1.16 | 1,666 ×1.23 | 1,783 ×1.15 |
| Decode @24K | 59.0 | 42.0 ×1.40 | 59.0 **×1.00** | 53.3 ×1.11 | 51.2 ×1.15 | 53.9 ×1.09 |
| C=1 | 65.2 | 44.5 ×1.47 | 65.2 **×1.00** | 57.8 ×1.13 | 55.2 ×1.18 |  |
| C=1 long answers | 65.1 | 44.3 ×1.47 | 65.1 ×1.00 | 58.3 ×1.12 |  | 58.5 ×1.11 |
| C=4 | 225 | 160 ×1.41 | 226 **×1.00** | 154 ×1.46 | 91.5 ×2.46 |  |
| C=4 long answers | 225 | 158 ×1.42 | 224 ×1.00 | 159 ×1.41 |  | 99.1 ×2.26 |
| C=8 | 302 | 245 ×1.23 | 303 **×1.00** |  |  |  |
| C=8 long answers | 300 | 241 ×1.24 | 301 **×1.00** |  |  |  |

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| C=8 (context 2048) | 289 | 216 ×1.34 | 100 ×2.89 |
| C=8 long answers (context 2048) | 287 | 183 ×1.57 |  |

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,127 | 1,801 ×1.18 | 1,722 ×1.24 | 1,795 ×1.18 |
| Decode @24K | 62.8 | 52.2 ×1.20 | 53.9 ×1.16 | 51.5 ×1.22 |
| C=1 | 66.2 | 58.7 ×1.13 | 55.8 ×1.19 |  |
| C=1 long answers | 66.0 | 58.6 ×1.13 |  | 58.2 ×1.13 |
| C=4 | 236 | 160 ×1.47 | 92.6 ×2.54 |  |
| C=4 long answers | 234 | 159 ×1.47 |  | 98.2 ×2.39 |
| C=8 | 305 | 182 ×1.67 | 100 ×3.04 |  |
| C=8 long answers | 303 | 182 ×1.66 |  | 115 ×2.62 |

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,037 | 1,806 ×1.13 | 1,735 ×1.17 | 1,804 ×1.13 |
| Decode @24K | 64.4 | 51.6 ×1.25 | 54.3 ×1.19 | 51.3 ×1.26 |
| C=1 | 66.1 | 58.6 ×1.13 | 55.6 ×1.19 |  |
| C=1 long answers | 66.0 | 58.5 ×1.13 |  | 58.2 ×1.13 |
| C=4 | 235 | 160 ×1.47 | 94.1 ×2.50 |  |
| C=4 long answers | 234 | 159 ×1.47 |  | 98.3 ×2.38 |
| C=8 | 305 | 214 ×1.43 | 99.8 ×3.06 |  |
| C=8 long answers | 302 | 213 ×1.41 |  | 106 ×2.84 |

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation mtp ×3 · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 145 | 106 ×1.36 | 87.5 ×1.65 |
| C=8 (context 2048) | 445 | 299 ×1.49 |  |

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,047 | 501 ×4.09 | 2,054 **×1.00** | 1,689 ×1.21 |
| Decode @24K | 146 | 112 ×1.30 | 146 **×1.00** | 109 ×1.34 |
| C=1 | 145 | 107 ×1.35 | 145 **×1.00** | 105 ×1.38 |
| C=4 | 325 | 179 ×1.81 | 324 ×1.00 | 263 ×1.23 |
| C=8 | 468 | 240 ×1.95 | 466 ×1.00 |  |

## [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md)

**Qwen3.6-35B-A3B-UD-IQ2_XXS** ([`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 9,331 | 7,756 ×1.20 | 5,731 ×1.63 | 7,705 ×1.21 |
| Decode @24K | 251 | 185 ×1.36 | 177 ×1.42 | 182 ×1.38 |
| C=1 | 290 | 206 ×1.41 | 197 ×1.47 |  |
| C=1 long answers | 289 | 204 ×1.42 |  | 199 ×1.45 |
| C=4 | 679 | 472 ×1.44 | 238 ×2.85 |  |
| C=4 long answers | 688 | 475 ×1.45 |  | 262 ×2.62 |
| C=8 | 781 | 595 ×1.31 | 254 ×3.07 |  |
| C=8 long answers | 800 | 515 ×1.55 |  | 271 ×2.95 |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 8,770 | 3,420 ×2.56 | 8,776 **×1.00** | 7,230 ×1.21 | 5,505 ×1.59 | 7,148 ×1.23 |
| Decode @24K | 229 | 206 ×1.11 | 229 **×1.00** | 163 ×1.41 | 165 ×1.38 | 159 ×1.44 |
| C=1 | 257 | 224 ×1.15 | 260 **×0.99** | 178 ×1.44 |  |  |
| C=1 long answers | 259 | 222 ×1.17 | 259 **×1.00** | 177 ×1.46 |  | 172 ×1.50 |
| C=4 | 630 | 533 ×1.18 | 630 ×1.00 | 428 ×1.47 |  |  |
| C=4 long answers | 636 | 539 ×1.18 | 637 **×1.00** | 425 ×1.50 |  | 207 ×3.08 |
| C=8 | 746 | 670 ×1.11 | 748 **×1.00** | 463 ×1.61 |  |  |
| C=8 long answers | 777 | 692 ×1.12 | 776 ×1.00 | 465 ×1.67 |  | 200 ×3.88 |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 9,351 | 7,339 ×1.27 | 5,671 ×1.65 | 7,214 ×1.30 |
| Decode @24K | 247 | 151 ×1.64 | 163 ×1.52 | 147 ×1.68 |
| C=1 | 264 | 175 ×1.51 |  |  |
| C=1 long answers | 263 | 174 ×1.51 |  | 169 ×1.56 |
| C=4 | 654 | 426 ×1.53 |  |  |
| C=4 long answers | 662 | 430 ×1.54 |  | 211 ×3.14 |
| C=8 | 746 | 459 ×1.63 |  |  |
| C=8 long answers | 778 | 529 ×1.47 |  | 219 ×3.55 |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 8,466 | 7,381 ×1.15 | 5,742 ×1.47 | 7,263 ×1.17 |
| Decode @24K | 254 | 150 ×1.70 | 165 ×1.55 | 147 ×1.73 |
| C=1 | 263 | 175 ×1.50 |  |  |
| C=1 long answers | 262 | 176 ×1.49 |  | 171 ×1.53 |
| C=4 | 653 | 417 ×1.57 |  |  |
| C=4 long answers | 662 | 429 ×1.54 |  | 214 ×3.10 |
| C=8 | 749 | 462 ×1.62 |  |  |
| C=8 long answers | 774 | 465 ×1.66 |  | 225 ×3.44 |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 8,711 | 3,390 ×2.57 | 8,717 **×1.00** | 6,561 ×1.33 |
| Decode @24K | 401 | 356 ×1.13 | 402 **×1.00** | 258 ×1.56 |
| C=1 | 434 | 374 ×1.16 | 434 **×1.00** | 270 ×1.60 |
| C=4 | 751 | 393 ×1.91 | 751 **×1.00** | 492 ×1.53 |
| C=8 | 912 | 479 ×1.90 | 908 ×1.00 |  |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| C=1 (context 8192) | 433 | 269 ×1.61 |
| C=8 (context 2048) | 871 | 519 ×1.68 |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits · prefill batch 512

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| C=8 | 912 | 561 ×1.63 |

## [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md)

**gemma-4-26B_q4_0-it** ([`google/gemma-4-26B-A4B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits

| Measurement | NInferno | [Ollama](../engines/ollama.md) | [ninfer-all](../engines/ninfer-all.md) |
|---|---:|---:|---:|
| Prefill 24K | 9,224 | 5,352 ×1.72 | 8,388 ×1.10 |
| Decode @24K | 233 | 109 ×2.13 | 207 ×1.12 |
| C=1 | 275 |  | 239 ×1.15 |
| C=1 long answers | 274 | 124 ×2.21 |  |

**gemma-4-26B-A4B-it-UD-IQ3_XXS** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| C=1 (context 8192) | 249 | 188 ×1.33 | 173 ×1.44 |  |
| C=1 long answers (context 8192) | 249 | 187 ×1.33 |  | 139 ×1.80 |

**gemma-4-26B-A4B-it-UD-IQ3_XXS** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 7,536 | 3,859 ×1.95 | 6,489 ×1.16 | 6,282 ×1.20 |
| Decode @24K | 215 | 66.2 ×3.25 | 154 ×1.40 | 152 ×1.42 |
| C=1 | 250 | 199 ×1.25 | 189 ×1.32 |  |
| C=1 long answers | 249 | 198 ×1.26 | 187 ×1.33 | 184 ×1.35 |
| C=4 | 570 | 411 ×1.39 | 439 ×1.30 |  |
| C=4 long answers | 571 | 409 ×1.40 | 442 ×1.29 | 209 ×2.74 |

**gemma-4-26B-A4B-it-UD-IQ3_XXS** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits · prefill batch 512

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| C=8 | 669 | 541 ×1.24 |
| C=8 long answers | 675 | 547 ×1.23 |

**gemma-4-26B-A4B-it-UD-IQ3_XXS** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| Prefill 24K | 7,643 | 6,538 ×1.17 | 6,241 ×1.22 |
| Decode @24K | 231 | 142 ×1.63 | 138 ×1.67 |
| C=1 | 249 | 181 ×1.38 |  |
| C=1 long answers | 248 | 179 ×1.39 | 175 ×1.42 |
| C=4 | 580 | 430 ×1.35 |  |
| C=4 long answers | 580 | 431 ×1.35 | 199 ×2.92 |

## [gpt-oss-20b](../models/gpt-oss-20b.md)

**gpt-oss-20b-MXFP4** ([`ggml-org/gpt-oss-20b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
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

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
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

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) |
|---|---:|---:|
| Prefill 24K | 11,612 | 4,468 ×2.60 |
| Decode @24K | 176 | 93.7 ×1.88 |
| C=1 | 195 | 182 ×1.07 |
| C=4 | 451 | 416 ×1.09 |
| C=8 | 612 | 554 ×1.11 |

## [Muse Glimmer 30B](../models/muse-glimmer-30b.md)

**Muse-Glimmer-30B-UD-IQ3_XXS** ([`unsloth/Muse-Glimmer-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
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

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,307 | 2,027 ×1.14 | 2,012 ×1.15 | 2,003 ×1.15 |
| Decode @24K | 58.9 | 50.5 ×1.16 | 50.0 ×1.18 | 50.0 ×1.18 |
| C=1 | 59.8 | 56.4 ×1.06 |  |  |
| C=1 long answers | 59.8 | 56.3 ×1.06 |  | 55.1 ×1.08 |
| C=4 | 200 | 165 ×1.21 |  |  |
| C=4 long answers | 200 | 165 ×1.21 |  | 163 ×1.22 |
| C=8 | 289 | 265 ×1.09 |  |  |
| C=8 long answers | 289 | 214 ×1.35 |  | 211 ×1.37 |

## [Qwen3.5-9B](../models/qwen3.5-9b.md)

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 10,467 | 3,356 ×3.12 | 4,882 ×2.14 | 17,998 **×0.58** | 17,971 **×0.58** |
| Decode @24K | 110 | 105 ×1.05 | 107 ×1.02 | 109 ×1.01 | 111 **×0.99** |
| C=1 | 120 | 114 ×1.06 | 117 ×1.03 | 119 ×1.01 | 123 **×0.98** |
| C=4 | 445 | 424 ×1.05 | 436 ×1.02 | 462 **×0.96** | 465 **×0.96** |
| C=8 | 700 | 675 ×1.04 | 689 ×1.02 | 738 **×0.95** | 747 **×0.94** |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation off · KV 8 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 11,369 | 16,209 **×0.70** | 16,092 **×0.71** |
| Decode @24K | 116 | 115 ×1.01 | 116 **×1.00** |
| C=1 | 121 | 119 ×1.02 | 123 **×0.99** |
| C=4 | 459 | 460 **×1.00** | 464 **×0.99** |
| C=8 | 733 | 742 **×0.99** | 746 **×0.98** |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 10,315 | 3,306 ×3.12 | 4,844 ×2.13 | 15,665 **×0.66** | 15,365 **×0.67** |
| Decode @24K | 221 | 208 ×1.06 | 226 **×0.98** | 105 ×2.10 | 156 ×1.41 |
| C=1 | 233 | 221 ×1.05 | 228 ×1.02 | 158 ×1.47 | 154 ×1.51 |
| C=4 | 736 | 646 ×1.14 | 731 ×1.01 | 580 ×1.27 | 148 ×4.96 |
| C=8 | 1,012 | 928 ×1.09 | 756 ×1.34 | 905 ×1.12 | 148 ×6.82 |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation mtp ×3 · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 233 | 157 ×1.48 |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 6,856 | 2,325 ×2.95 | 6,863 **×1.00** | 5,570 ×1.23 | 5,536 ×1.24 |
| Decode @24K | 113 | 104 ×1.09 | 113 ×1.00 | 108 ×1.04 | 109 ×1.03 |
| C=1 | 125 | 112 ×1.11 | 125 ×1.00 | 119 ×1.05 | 121 ×1.03 |
| C=4 | 437 | 418 ×1.04 | 437 **×1.00** | 446 **×0.98** | 439 **×0.99** |
| C=8 | 696 | 667 ×1.04 | 698 **×1.00** | 727 **×0.96** | 728 **×0.96** |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation off · KV 8 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 7,144 | 5,448 ×1.31 | 5,334 ×1.34 |
| Decode @24K | 119 | 114 ×1.04 | 115 ×1.04 |
| C=1 | 125 | 119 ×1.05 | 121 ×1.03 |
| C=4 | 449 | 449 ×1.00 | 437 ×1.03 |
| C=8 | 724 | 733 **×0.99** | 731 **×0.99** |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 6,647 | 1,710 ×3.89 | 6,666 **×1.00** | 6,141 ×1.08 | 5,146 ×1.29 | 6,131 ×1.08 |
| Decode @24K | 128 | 116 ×1.10 | 128 **×1.00** | 117 ×1.10 | 113 ×1.13 | 116 ×1.10 |
| C=1 | 143 | 126 ×1.13 | 143 ×1.00 | 130 ×1.10 | 125 ×1.14 |  |
| C=1 long answers | 143 | 126 ×1.13 | 143 **×1.00** | 130 ×1.10 |  | 129 ×1.11 |
| C=4 | 512 | 462 ×1.11 | 512 **×1.00** | 374 ×1.37 | 227 ×2.25 |  |
| C=4 long answers | 511 | 456 ×1.12 | 511 **×1.00** | 382 ×1.34 |  | 159 ×3.21 |
| C=8 | 780 | 712 ×1.10 | 780 **×1.00** | 532 ×1.46 | 247 ×3.16 |  |
| C=8 long answers | 778 | 700 ×1.11 | 780 **×1.00** | 551 ×1.41 |  | 177 ×4.40 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 6,941 | 6,208 ×1.12 | 5,303 ×1.31 | 6,184 ×1.12 |
| Decode @24K | 136 | 117 ×1.16 | 113 ×1.21 | 116 ×1.17 |
| C=1 | 144 | 129 ×1.12 | 125 ×1.15 |  |
| C=1 long answers | 144 | 128 ×1.12 |  | 127 ×1.13 |
| C=4 | 529 | 380 ×1.39 | 227 ×2.33 |  |
| C=4 long answers | 528 | 382 ×1.38 |  |  |
| C=8 | 820 | 560 ×1.46 | 249 ×3.29 |  |
| C=8 long answers | 817 | 458 ×1.78 |  | 178 ×4.59 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 6,616 | 6,252 ×1.06 | 5,372 ×1.23 | 6,252 ×1.06 |
| Decode @24K | 140 | 116 ×1.20 | 113 ×1.23 | 116 ×1.20 |
| C=1 | 144 | 129 ×1.12 | 125 ×1.16 |  |
| C=1 long answers | 144 | 128 ×1.12 |  | 127 ×1.13 |
| C=4 | 529 | 378 ×1.40 | 227 ×2.33 |  |
| C=4 long answers | 528 | 379 ×1.39 |  | 158 ×3.35 |
| C=8 | 818 | 444 ×1.84 | 248 ×3.30 |  |
| C=8 long answers | 818 | 527 ×1.55 |  | 162 ×5.05 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 6,607 | 1,704 ×3.88 | 6,611 **×1.00** | 5,540 ×1.19 | 3,588 ×1.84 |
| Decode @24K | 280 | 258 ×1.09 | 280 **×1.00** | 183 ×1.53 | 160 ×1.75 |
| C=1 | 289 | 263 ×1.10 | 289 **×1.00** | 199 ×1.45 | 165 ×1.76 |
| C=4 | 862 | 465 ×1.85 | 861 ×1.00 | 529 ×1.63 |  |
| C=8 | 1,195 | 658 ×1.82 | 1,188 ×1.01 | 624 ×1.91 |  |

**Qwen3.5-9B-Q4_K_S** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 6,906 | 6,899 ×1.00 | 6,382 ×1.08 | 5,352 ×1.29 | 6,321 ×1.09 |
| Decode @24K | 133 | 133 ×1.00 | 123 ×1.08 | 119 ×1.12 | 121 ×1.10 |
| C=1 | 150 | 150 **×1.00** | 138 ×1.09 | 132 ×1.13 |  |
| C=1 long answers | 150 | 150 **×1.00** | 137 ×1.09 |  | 136 ×1.10 |
| C=4 | 532 | 532 **×1.00** | 404 ×1.32 | 238 ×2.23 |  |
| C=4 long answers | 530 | 531 **×1.00** | 401 ×1.32 |  | 196 ×2.71 |
| C=8 | 808 | 807 ×1.00 | 487 ×1.66 | 257 ×3.15 |  |
| C=8 long answers | 805 | 803 ×1.00 | 488 ×1.65 |  | 199 ×4.04 |

**Qwen3.5-9B-Q4_K_S** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 6,844 | 6,845 **×1.00** | 5,747 ×1.19 | 3,670 ×1.86 |
| Decode @24K | 286 | 286 ×1.00 | 213 ×1.34 | 171 ×1.68 |
| C=1 | 303 | 303 **×1.00** | 210 ×1.44 | 169 ×1.79 |
| C=4 | 906 | 906 **×1.00** | 558 ×1.62 |  |
| C=8 | 1,264 | 1,260 ×1.00 | 617 ×2.05 |  |

**Qwen3.5-9B-Q6_K** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 5,785 | 5,784 ×1.00 | 5,418 ×1.07 | 4,554 ×1.27 | 5,408 ×1.07 |
| Decode @24K | 101 | 101 ×1.00 | 96.5 ×1.05 | 93.0 ×1.09 | 95.7 ×1.06 |
| C=1 | 111 | 111 ×1.00 | 105 ×1.05 | 101 ×1.10 |  |
| C=1 long answers | 110 | 110 **×1.00** | 105 ×1.05 |  | 104 ×1.06 |
| C=4 | 395 | 395 **×1.00** | 312 ×1.26 | 201 ×1.96 |  |
| C=4 long answers | 394 | 394 **×1.00** | 311 ×1.27 |  | 170 ×2.31 |
| C=8 | 613 | 614 **×1.00** | 460 ×1.33 | 232 ×2.64 |  |
| C=8 long answers | 612 | 612 ×1.00 | 331 ×1.85 |  | 195 ×3.14 |

**Qwen3.5-9B-Q6_K** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 5,752 | 5,744 ×1.00 | 4,925 ×1.17 | 3,270 ×1.76 |
| Decode @24K | 224 | 224 ×1.00 | 180 ×1.25 | 154 ×1.45 |
| C=1 | 234 | 234 **×1.00** | 177 ×1.33 | 155 ×1.52 |
| C=4 | 731 | 730 ×1.00 | 490 ×1.49 |  |
| C=8 | 1,028 | 1,018 ×1.01 | 574 ×1.79 |  |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 7,036 | 7,033 ×1.00 | 6,737 ×1.04 | 5,440 ×1.29 | 6,697 ×1.05 |
| Decode @24K | 86.8 | 86.8 ×1.00 | 81.2 ×1.07 | 79.3 ×1.09 | 80.3 ×1.08 |
| C=1 | 93.3 | 93.3 **×1.00** | 87.8 ×1.06 | 85.1 ×1.10 |  |
| C=1 long answers | 93.2 | 93.3 **×1.00** | 87.4 ×1.07 |  | 86.4 ×1.08 |
| C=4 | 339 | 339 **×1.00** | 297 ×1.14 | 171 ×1.98 |  |
| C=4 long answers | 338 | 338 **×1.00** | 294 ×1.15 |  |  |
| C=8 | 526 | 527 **×1.00** | 353 ×1.49 | 195 ×2.70 |  |
| C=8 long answers | 526 | 525 ×1.00 | 353 ×1.49 |  | 255 ×2.06 |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 6,978 | 6,977 ×1.00 | 6,085 ×1.15 | 3,814 ×1.83 |
| Decode @24K | 196 | 196 ×1.00 | 161 ×1.21 | 145 ×1.35 |
| C=1 | 196 | 196 ×1.00 | 155 ×1.27 | 141 ×1.39 |
| C=4 | 605 | 607 **×1.00** | 450 ×1.34 |  |
| C=8 | 892 | 914 **×0.98** | 582 ×1.53 |  |

**Qwen3.5-9B-UD-IQ2_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 6,043 | 6,054 **×1.00** | 5,490 ×1.10 | 5,368 ×1.13 | 5,460 ×1.11 |
| Decode @24K | 162 | 162 **×1.00** | 148 ×1.09 | 142 ×1.14 | 146 ×1.11 |
| C=1 | 187 | 187 ×1.00 | 170 ×1.10 | 161 ×1.17 |  |
| C=1 long answers | 187 | 187 **×1.00** | 168 ×1.11 |  | 168 ×1.11 |
| C=4 | 590 | 590 **×1.00** | 409 ×1.44 | 252 ×2.35 |  |
| C=4 long answers | 588 | 588 **×1.00** | 413 ×1.42 |  | 181 ×3.25 |
| C=8 | 819 | 822 **×1.00** | 480 ×1.71 | 277 ×2.96 |  |
| C=8 long answers | 818 | 818 **×1.00** | 533 ×1.54 |  | 182 ×4.50 |

**Qwen3.5-9B-UD-IQ2_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 5,952 | 5,984 **×0.99** | 4,951 ×1.20 | 3,728 ×1.60 |
| Decode @24K | 293 | 293 **×1.00** | 215 ×1.36 | 174 ×1.68 |
| C=1 | 325 | 326 **×1.00** | 208 ×1.56 | 176 ×1.84 |
| C=4 | 750 | 752 **×1.00** | 516 ×1.45 |  |
| C=8 | 1,056 | 1,050 ×1.01 | 471 ×2.24 |  |

**Qwen3.5-9B-UD-Q4_K_XL** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 6,524 | 6,531 **×1.00** | 6,180 ×1.06 | 5,153 ×1.27 | 6,158 ×1.06 |
| Decode @24K | 123 | 123 ×1.00 | 113 ×1.09 | 109 ×1.12 | 112 ×1.10 |
| C=1 | 137 | 137 ×1.00 | 125 ×1.09 | 120 ×1.14 |  |
| C=1 long answers | 137 | 137 **×1.00** | 125 ×1.10 |  | 124 ×1.10 |
| C=4 | 485 | 485 **×1.00** | 370 ×1.31 | 224 ×2.17 |  |
| C=4 long answers | 484 | 484 **×1.00** | 373 ×1.30 |  | 143 ×3.38 |
| C=8 | 748 | 749 **×1.00** | 540 ×1.38 | 249 ×3.00 |  |
| C=8 long answers | 745 | 744 ×1.00 | 450 ×1.65 |  | 150 ×4.96 |

**Qwen3.5-9B-UD-Q4_K_XL** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 6,477 | 6,472 ×1.00 | 5,587 ×1.16 | 3,585 ×1.81 |
| Decode @24K | 266 | 266 ×1.00 | 204 ×1.30 | 164 ×1.62 |
| C=1 | 276 | 276 ×1.00 | 201 ×1.37 | 163 ×1.69 |
| C=4 | 798 | 802 **×0.99** | 504 ×1.58 |  |
| C=8 | 1,138 | 1,138 ×1.00 | 597 ×1.91 |  |

## [Qwen3.5-4B](../models/qwen3.5-4b.md)

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 10,942 | 3,686 ×2.97 | 10,955 **×1.00** | 9,310 ×1.18 | 9,189 ×1.19 |
| Decode @24K | 181 | 161 ×1.12 | 181 **×1.00** | 165 ×1.10 | 170 ×1.07 |
| C=1 | 213 | 182 ×1.17 | 213 ×1.00 | 190 ×1.12 | 199 ×1.07 |
| C=4 | 698 | 651 ×1.07 | 697 ×1.00 | 713 **×0.98** | 712 **×0.98** |
| C=8 | 1,082 | 1,025 ×1.06 | 1,084 **×1.00** | 1,116 **×0.97** | 1,123 **×0.96** |

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation off · KV 8 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 11,772 | 8,979 ×1.31 | 8,681 ×1.36 |
| Decode @24K | 197 | 179 ×1.10 | 182 ×1.08 |
| C=1 | 216 | 191 ×1.13 | 198 ×1.09 |
| C=4 | 726 | 720 ×1.01 | 707 ×1.03 |
| C=8 | 1,154 | 1,130 ×1.02 | 1,135 ×1.02 |

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation dflash ×7 · KV 16 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 10,623 | 8,995 ×1.18 | 8,992 ×1.18 |
| Decode @24K | 377 | 150 ×2.52 | 302 ×1.25 |
| C=1 | 418 | 365 ×1.14 | 342 ×1.22 |
| C=4 | 971 | 1,079 **×0.90** | 900 ×1.08 |
| C=8 | 1,275 | 1,334 **×0.96** | 951 ×1.34 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 10,743 | 2,977 ×3.61 | 10,794 **×1.00** | 9,373 ×1.15 | 7,254 ×1.48 | 9,289 ×1.16 |
| Decode @24K | 205 | 176 ×1.16 | 205 **×1.00** | 170 ×1.21 | 168 ×1.22 | 168 ×1.22 |
| C=1 | 247 | 202 ×1.22 | 247 ×1.00 | 201 ×1.23 | 195 ×1.27 |  |
| C=1 long answers | 247 | 201 ×1.23 | 247 ×1.00 | 200 ×1.23 |  | 197 ×1.25 |
| C=4 | 865 | 717 ×1.21 | 866 **×1.00** | 519 ×1.67 | 295 ×2.94 |  |
| C=4 long answers | 864 | 710 ×1.22 | 864 **×1.00** | 546 ×1.58 |  | 185 ×4.66 |
| C=8 | 1,246 | 1,103 ×1.13 | 1,246 **×1.00** | 616 ×2.02 | 309 ×4.03 |  |
| C=8 long answers | 1,244 | 1,083 ×1.15 | 1,239 ×1.00 | 639 ×1.95 |  | 187 ×6.66 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 11,585 | 9,538 ×1.21 | 7,601 ×1.52 | 9,478 ×1.22 |
| Decode @24K | 226 | 171 ×1.32 | 166 ×1.36 | 168 ×1.35 |
| C=1 | 251 | 197 ×1.27 | 195 ×1.29 |  |
| C=1 long answers | 250 | 195 ×1.28 |  | 195 ×1.28 |
| C=4 | 912 | 547 ×1.67 | 294 ×3.10 |  |
| C=4 long answers | 909 | 550 ×1.65 |  | 185 ×4.91 |
| C=8 | 1,338 | 634 ×2.11 | 326 ×4.10 |  |
| C=8 long answers | 1,335 | 634 ×2.10 |  | 183 ×7.28 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 10,654 | 9,673 ×1.10 | 7,757 ×1.37 | 9,619 ×1.11 |
| Decode @24K | 237 | 169 ×1.40 | 168 ×1.41 | 168 ×1.41 |
| C=1 | 250 | 196 ×1.28 | 194 ×1.29 |  |
| C=1 long answers | 250 | 194 ×1.29 |  | 194 ×1.28 |
| C=4 | 911 | 551 ×1.65 | 295 ×3.09 |  |
| C=4 long answers | 909 | 545 ×1.67 |  | 182 ×5.00 |
| C=8 | 1,343 | 771 ×1.74 | 323 ×4.16 |  |
| C=8 long answers | 1,338 | 766 ×1.75 |  | 200 ×6.69 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 10,690 | 2,963 ×3.61 | 10,720 **×1.00** | 8,276 ×1.29 | 4,868 ×2.20 |
| Decode @24K | 425 | 373 ×1.14 | 426 **×1.00** | 256 ×1.66 | 216 ×1.97 |
| C=1 | 473 | 405 ×1.17 | 473 **×1.00** | 294 ×1.61 | 222 ×2.13 |
| C=4 | 1,297 | 716 ×1.81 | 1,298 **×1.00** | 690 ×1.88 |  |
| C=8 | 1,739 | 986 ×1.76 | 1,721 ×1.01 | 845 ×2.06 |  |

## [Qwen3-8B](../models/qwen3-8b.md)

**AWQ** ([`Qwen/Qwen3-8B-AWQ`](https://huggingface.co/Qwen/Qwen3-8B-AWQ)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 4,786 | 2,047 ×2.34 | 4,171 ×1.15 | 4,101 ×1.17 |
| Decode @24K | 95.8 | 25.2 ×3.80 | 89.7 ×1.07 | 91.0 ×1.05 |
| C=1 | 153 | 144 ×1.07 | 137 ×1.11 | 141 ×1.09 |
| C=4 | 554 | 458 ×1.21 | 535 ×1.04 | 539 ×1.03 |
| C=8 | 889 | 652 ×1.36 | 872 ×1.02 | 874 ×1.02 |

**AWQ** ([`Qwen/Qwen3-8B-AWQ`](https://huggingface.co/Qwen/Qwen3-8B-AWQ)) · speculation off · KV 8 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 4,974 | 4,087 ×1.22 | 4,042 ×1.23 |
| Decode @24K | 116 | 111 ×1.04 | 108 ×1.07 |
| C=1 | 153 | 140 ×1.09 | 139 ×1.10 |
| C=4 | 556 | 557 **×1.00** | 531 ×1.05 |
| C=8 | 897 | 922 **×0.97** | 869 ×1.03 |

**FP8** ([`Qwen/Qwen3-8B-FP8`](https://huggingface.co/Qwen/Qwen3-8B-FP8)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,337 | 2,324 ×1.44 |  | 5,978 **×0.56** |
| Decode @24K | 68.9 | 22.9 ×3.01 |  | 65.8 ×1.05 |
| C=1 | 94.4 | 91.8 ×1.03 |  | 88.2 ×1.07 |
| C=4 | 353 | 315 ×1.12 | 351 ×1.01 | 350 ×1.01 |
| C=8 | 571 | 468 ×1.22 | 571 **×1.00** | 572 **×1.00** |

**FP8** ([`Qwen/Qwen3-8B-FP8`](https://huggingface.co/Qwen/Qwen3-8B-FP8)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 94.5 | 88.3 ×1.07 | 88.1 ×1.07 |
| C=1 (context 2048) | 94.3 | 88.3 ×1.07 | 88.1 ×1.07 |

**FP8** ([`Qwen/Qwen3-8B-FP8`](https://huggingface.co/Qwen/Qwen3-8B-FP8)) · speculation off · KV 8 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 3,448 | 7,007 **×0.49** | 5,905 **×0.58** |
| Decode @24K | 78.9 | 76.2 ×1.04 | 74.1 ×1.07 |
| C=1 | 94.5 | 88.5 ×1.07 | 87.6 ×1.08 |
| C=4 | 354 | 352 ×1.01 | 348 ×1.02 |
| C=8 | 576 | 598 **×0.96** | 571 ×1.01 |

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 4,635 | 1,618 ×2.86 | 4,423 ×1.05 | 3,951 ×1.17 | 4,424 ×1.05 |
| Decode @24K | 97.0 | 25.0 ×3.88 | 91.5 ×1.06 | 90.9 ×1.07 | 91.9 ×1.06 |
| C=1 | 157 | 138 ×1.13 | 147 ×1.07 | 143 ×1.10 |  |
| C=1 long answers | 157 | 137 ×1.14 | 146 ×1.07 |  | 146 ×1.08 |
| C=4 | 551 | 438 ×1.26 | 487 ×1.13 | 331 ×1.66 |  |
| C=4 long answers | 549 | 429 ×1.28 | 484 ×1.14 |  | 223 ×2.46 |
| C=8 | 848 | 618 ×1.37 | 734 ×1.16 | 401 ×2.11 |  |
| C=8 long answers | 844 | 602 ×1.40 | 593 ×1.42 |  | 242 ×3.49 |

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 4,819 | 4,693 ×1.03 | 4,400 ×1.10 | 4,595 ×1.05 |
| Decode @24K | 118 | 89.3 ×1.32 | 105 ×1.13 | 87.1 ×1.35 |
| C=1 | 157 | 143 ×1.10 | 139 ×1.13 |  |
| C=1 long answers | 157 | 142 ×1.10 |  | 141 ×1.11 |
| C=4 | 553 | 474 ×1.17 | 319 ×1.73 |  |
| C=4 long answers | 551 | 467 ×1.18 |  | 218 ×2.53 |
| C=8 | 856 | 561 ×1.53 | 392 ×2.19 |  |
| C=8 long answers | 852 | 561 ×1.52 |  | 234 ×3.64 |

## Not comparable

Measured, but left out of the comparison:

- Muse Glimmer 30B, Muse-Glimmer-30B-UD-IQ3_XXS, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- Muse Glimmer 30B, Muse-Glimmer-30B-UD-IQ3_XXS, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- Muse Glimmer 30B, Muse-Glimmer-30B-UD-IQ3_XXS, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- Muse Glimmer 30B, Muse-Glimmer-30B-UD-IQ3_XXS, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- Muse Glimmer 30B, Muse-Glimmer-30B-UD-IQ3_XXS, speculation off, C=8: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- Qwen3.5-9B, Qwen3.5-9B-Q4_K_M, speculation off, C=4 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- Qwen3.5-9B, Qwen3.5-9B-Q8_0, speculation off, C=4 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- Qwen3.6-35B-A3B, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.
- Qwen3.6-35B-A3B, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.
- Qwen3.6-35B-A3B, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.
- Qwen3.6-35B-A3B, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.
- Qwen3.6-35B-A3B, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.
- Qwen3.6-35B-A3B, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- Qwen3.6-35B-A3B, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation off, C=8: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.

<sub>Measured 2026-11-27 – 2026-11-29 · [methodology](../../methodology.md)</sub>
