# NInferno ggml CPU dot products

The x86 AVX2 row dot products and activation quantizers of ggml's block formats
(`src/ggml_cpu_dots.c`), the reference quantizers and format table (`src/ggml_quants.c`) and the
headers they read (`include/basalt/ggml/`), as extracted from
[llama.cpp](https://github.com/ggml-org/llama.cpp) commit
`3cf03257f219afbe7334045ff7c6a06ac68c627d` (`ggml/src/ggml-cpu/arch/x86/quants.c`,
`ggml/src/ggml-cpu/quants.c`, `ggml/src/ggml-quants.c`, `ggml/src/ggml.c`, `ggml/include`) by
[Basalt](https://github.com/jesdga95/basalt) (`src/kernels/cpu/ggml/`, `include/basalt/ggml/`),
copied unchanged. ggml: MIT, Copyright (c) 2023-2026 The ggml authors (LICENSE). Basalt's
extraction: MIT, Copyright (c) 2026 Jesús Gulfo (LICENSE.basalt).

NInferno compiles them in `ninferno_ggml_cpu` (src/ops/host_moe/), with AVX2, FMA and F16C, for the
expert offload's CPU experts; the engine calls them only on a CPU that has those instructions.
