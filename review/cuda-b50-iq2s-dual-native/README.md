### Non-RDC follow-up for #2426 and the #2436 compiler question

Both the original proof and my first paired compiler comparison used RDC. This rerun uses `-rdc=false` for the native SM120 build. Same source, pinned expert weights for Qwen3.6 35B A3B, Gemma 4 26B A4B and Inkling 2 Mini, generated activation and expert choices. Each compiler clears +5% vs the fastest measured control in 63/63 spread cases, with seven mirrored trials per arm.

| RTX | Spread GM 12.8.93 | Spread GM 13.4.59 | Qwen T=36864, 12.8 µs | Same, 13.4 µs |
|---|---:|---:|---:|---:|
| 5070 Ti | 1.386× | 1.338× | 42316 → 33246 | 40631 → 33315 |
| 5080 | 1.433× | 1.420× | 18954 → 14018 | 18462 → 13673 |
| 5090 | 1.341× | 1.321× | 9854 → 8722 | 9608 → 8678 |

On the 5090 at 36864 tokens the measured ratio moves from 1.130× to 1.107×. At 8192 it moves from 1.230× to 1.182×. This is closer to the 1.08× observation in review. It does not isolate the remaining difference. The faster baseline on 13.4 matters more than the small shift in the candidate at 36864. Each GPU used the same host for both compilers but the run order was fixed, 12.8 before 13.4. GPU clocks and thermals can differ. The measurements isolate GateUp only. The 5070 Ti absolute times are unusually high in both builds. Please use within-machine ratios.

## Reproduce

On x86_64 Linux with a compatible CUDA driver, a CUDA 12.8.93
development image, GNU g++, Python 3 and internet access, unpack
kits/both.tgz into an empty folder. It contains the unchanged
kits/proof.tgz sources plus compare.sh, pins.json and setup.py.
The setup reads hash-pinned NVIDIA packages into a private
subdirectory. The three weight fetchers download only the indicated
ranges from public GGUF files and check SHA-256 digests. Nothing
is installed globally. Only successfully validated runs are present.

```sh
bash compare.sh 120a 7 28463 >run.csv 2>test.log
```

cuda128.csv and cuda134.csv hold all timings. From this archive
directory, run the following offline check with Python 3.10+.

```sh
python3 verify.py > rebuilt.csv
cmp cells.csv rebuilt.csv
```

The check compares each original source to this non-RDC proof,
verifies the compiler reports, wheel installation digests, tensor
pins, logged check counts and the complete case and quartet grid.
The primary ratio is the median of seven ABBA ratios divided by the
best control ratio (A, W and P where measured). Absolute times are
medians of each arm's two samples averaged within a quartet. See
[the original experiment](../cuda-b50-iq2s-prompt/README.md)
for workload details and the kernel source mapping.
