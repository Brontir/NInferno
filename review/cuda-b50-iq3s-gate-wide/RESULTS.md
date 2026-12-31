## Grouped W4A8 IQ3_S GateUp for 64-slot prompt jobs

Keep the held weight loads. Share the 512-word IQ3_S grid in the existing 40 KiB by using adjacent scale planes. Every magnitude in the grid is odd, so XOR with 254 negates a signed byte exactly. One CTA-uniform branch picks the 32-slot body when the actual job fits it. The integer MMA, FP32 accumulation order, epilogue and output bytes stay unchanged.

This is the fast activation path. It leaves R8, A16, Up, Half, Down, 16/32-slot jobs, relocation and explicit positive CTA overrides alone. Build guard requires native BF16 MMA. No model or board names enter dispatch. The first paired decoder was insufficient on short jobs. I also rejected the related Down change after a 7.1% loss vs the best control on the RTX 5070 Ti balanced T=2048 case.

### Confirmation

Five boards, seven ABBA/BAAB quartets per arm, one-node graph timed by CUDA events. A is the deployed held decoder. W and P are its 32/16-slot variants on the same job list without replanning or alternate carveouts. Use the fastest measured control for each cell. The 36,864-token and synthetic calls include A and W. The spread, uniform and balanced routes and activations are generated.

| GPU | Qwen4 T=2048 us before -> after | Gemma 4 T=2048 us before -> after | Qwen4 T=36864 us before -> after | All real banks vs best, GM / worst |
|---|---:|---:|---:|---:|
| RTX 3090 | 1582.6 -> 1291.8 | 2386.3 -> 1984.0 | 18967.5 -> 16653.7 | 1.188 / 1.133 |
| RTX 4080 SUPER | 1030.1 -> 860.2 | 1614.3 -> 1369.6 | 12238.8 -> 10762.8 | 1.153 / 1.092 |
| RTX 4090 | 655.4 -> 546.8 | 993.8 -> 809.0 | 7641.1 -> 6608.4 | 1.185 / 1.093 |
| RTX 5070 Ti | 2219.4 -> 1757.6 | 3412.9 -> 2738.7 | 27917.4 -> 22961.9 | 1.209 / 1.102 |
| RTX 5080 | 1018.1 -> 830.1 | 1566.2 -> 1306.9 | 12464.0 -> 10836.3 | 1.175 / 1.110 |

Absolute medians shown for the spread route. Geometric means use per-cell paired medians normalized by the strongest applicable control.

- 115/115 real-weight cells above 1.05x, GM 1.203x over A, 1.182x over best. The spread subset alone measured 1.197x vs best across 50 cells. Four synthetic K=512, T=640 cases missed 5% against W, worst 1.001x. All synthetic cases beat A by at least 9%.
- 740 complete BF16 buffer comparisons across the five proof runs including alternate controls, boundary and bias checks. Zero byte differences. Additional raw GGUF CPU spot checks and negative dispatch tests. The production CUDA translation unit compiled locally for SM89 and SM120a. The added full MoE regression tests passed host syntax checks only.
- Public Qwen4 35B-A3B UD-IQ3_XXS blk.8 represents 32 of 40 trunk GateUp banks. Gemma 4 26B-A4B-it UD-IQ3_XXS blk.29 represents one of 30. These numbers measure GateUp alone. End-to-end prompt gains depend on its actual time share and routing.
