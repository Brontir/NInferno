# Exact ring activation quantization

The patch changes the separate two-plane BF16 quantizer used by Ring MMA. It leaves the direct path, the single-plane fast quantizer, matmul kernels, pass boundaries, CTA count, signal storage and L2 budget in place. There is no model, device or width whitelist. The compatibility target is the current exact code's **bytes**. The qualification "exact" here names the engine mode. It makes no claim that quantization is lossless relative to real numbers.

The tested base for `audit` and `projection` is `e7ff9926d2dc953d8dc74d63ad4d5d0d086f2f38`. The initial prediction and exploratory arms used #2460 at `e3e744887b7e1683cbeea6c329a3c07067662d1f`. The quantizer header was identical between the bases. The source change also applies over #2460. The projection trial uses the master's batching law, which leaves a last pass separate. The #2460 host batching change was not timed here.

## Review result

| Linux CUDA | Measured boards | Modeled quantizer cells | Median vs stock | Median vs faster control | At least +5% vs stock | Losses | Worst | Q4_K projection median on separate path |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12.8.93 | 3090, 4070 Ti, 4090, 5080 | 1907 | +17.15% | +16.12% | 1787 | 8 | -3.52% | +0.27% over 200 |
| 13.4.59 | 5080, 5090 | 980 | +14.28% | +12.25% | 733 | 26 | -0.83% | +0.05% over 108 |

[Results](results.md) breaks this down by board, width and layout including absolute times, negative cells and alternate prototypes. [cells.csv](cells.csv) includes **every** timing cell, even direct controls, synthetic widths and strides. The two 5080 runs differ in host setup and compiler. They are separate strata. Medians give equal weight to configurations, not user traffic. A win at this kernel rarely survives at the same scale in a complete projection. There is no end-to-end inference claim. The lowest paired gains across the full projection controls were -0.71% and -0.24%. All 26 negative modeled quantizer cells with CUDA 13.4 occurred on the 33 to 48 token signal-heavy path. Its median there was +2.53%. Throughput at 128 to 256 tokens was stronger than predicted.

## Implementation and limits

- The stock exact CTA has 64 threads, each loading 32 BF16. The candidate uses 256 threads with eight values each. A full warp handles a 256-value superblock and reduces the unsigned absolute float bits of its BF16 inputs. NaNs sort above infinity and trigger the existing invalid scale. All participants of any warp own valid input or none do.
- Eight-value sums are contributions to the original 16- or 32-value groups. The same code rounding, split sums and layout are retained. The kernel specializes on 0, 8 or 16 groups. The value-order swap uses the partner two lanes away when needed. A thread can clear one 16-byte missing marker because `ring_quantizer_ctas` already provisions capacity for 256 markers per CTA. Only 64-column tiles have multiple passes.
- `base` is the previous exact kernel and `tree` retains that ownership while shortening the local maximum dependency chain. `packet` is the submitted dispatch from `generic_ring_quantize.cuh`. `sp128` and `sp256` are alternative implementations of this same warp idea with their own grids and signal loops. On modeled CUDA 12.8 cells, `sp128` had +17.50% median but lost 21 cells, worst -8.50%, versus eight for the submitted version. On 13.4 it had +19.04%, with 27 losses down to -5.41%. The submission prioritizes preserving the existing grid, reusing conversion code and limiting losses. No per-cell winner table is deployed.
- Earlier `wing` explores 64/128/256 thread packets with repeat stock for noise, reporting `p128`. `zoom` compares `tree`, `p128` and the two split prototypes, reporting `sp256`. These are exploratory runs and excluded from final counts.
- `profiles.csv` uses `reach.cpp` with `geometry.inc` from the compiled codec schedule, eight hardware profiles, 17 codec geometries and 112 shape pairs, plus 30,720 CTA count boundaries. For standalone timings `modeled=1` requires contiguous data and at least one non-NVFP4 profile of this layout to admit the recorded width and exact number of signals with the external quantizer. We model N=24576 physical rows. For grouped passes, we allow an additional 32-token last pass outside the group. This is possible exposure, not observed traffic or proof that a particular codec wins selection. For projections `modeled=1` means the test launch uses the separate quantizer. The 16 direct controls on Ada have no changed work. The projection schedule is checked against the pinned shapes in `verify.py`.

## Correctness and method

Each retained `audit` run measures 560 contiguous cells across five codec layouts, seven K and sixteen widths plus 15 strided cells with 131072 signals. It checks another 285 untimed raw BF16 cases including NaNs, signed zeros, infinities, small values, invalid scales, stride, signal boundaries and partial passes. The host checks scales for all inputs and codes plus sums on the timed finite data. All five arms must agree on every output byte, guards and inactive slots included. Input uploads are fenced and checked. Each CUDA graph contains eight calls. After warmup, each turn shuffles the arms and measures `max(2, 32768 / (K / 8 * T))` graph replays with CUDA events divided by the number of calls. This is repeated-buffer throughput, without a cache scrub.

Each `projection` run captures the real Q4_K kernels and PDL launch wrappers in a scoped graph with the production schedule, including grouped passes, with `base`, `tree` and `packet`. It invokes Ring directly. Six matrices at nine widths use generated BF16 activations and actual quantized layer 8 GGUF tensors. Gate/up is paired, down adds a residual, and the raw attention gate is a standalone Store without model conversion or reordering. The CPU decodes raw Q4_K and computes reference projections at three rows, sampling first and last of each full 32-token group and every tail token. The last scalar activation, residual and BF16 cast run on device. The complete GPU outputs are compared bytewise. Another 21 untimed cases cover offsets, four output segments, stride, GELU, unusual BF16 values and padding. Held signals are checked except for 47 tokens where the 96-column launch uses explicit signal setup. Timings use a warmup replay before each arm, followed by `max(2, 512 / T)` timed replays, with residual reset outside the interval.

Each cell's speedup is `100 * (median_i(stock_us[i] / candidate_us[i]) - 1)`. The faster control uses `min(stock_us[i], tree_us[i])` in each paired turn, or the second stock launch for `wing`. Absolute times use separate medians, so their ratio need not equal the paired gain. Tables use the medians of cell statistics from `cells.csv`. Synthetic and negative outcomes remain visible.

An earlier unfenced screen at seed 591007 was discarded in full. Stock and tree disagreed at different first bytes on three boards. Host reconstruction of those bytes agreed with tree (3090 at 234496 expected 251, 4090 at 312576 expected 127, 5080 at 42497 expected 202). A pageable H2D upload on the default stream followed by immediate use on a nonblocking stream was a possible race. This attribution is not proven. The replacement kits explicitly wait for the transfer. The `zoom` rerun at the original seed on all three GPUs passed. The larger `audit` adds an independent CPU reference and explicit input round trip.

## Offline verification

Run in this directory with Python 3.10+ and a C++20 compiler for the optional schedule replay.

```sh
sha256sum --quiet -c SHA256SUMS
python3 -B verify.py > replay.csv
cmp cells.csv replay.csv
python3 -B summary.py > replay.md
cmp results.md replay.md
mkdir -p geometry
tar xzf kits/projection.tgz -C geometry
c++ -std=c++20 -O2 -Igeometry/inc/ops/generic reach.cpp -o reach
./reach > replay-profiles.csv
cmp profiles.csv replay-profiles.csv
```

`runs.json` pins kits, seeds and turn counts. `verify.py` checks digests, archive membership, sample coverage, oracle markers, arm names, turn completeness, finite timings and projection schedules. The scripts rebuild timing summaries from raw samples. They cannot reconstruct GPU buffers from CSV.

## Linux reproduction

Use a fresh work directory per kit. `wing` and `zoom` use 9 turns and seed 591007, `audit` and `projection` use 11 turns and seed 591043. The default runs used Linux CUDA 12.8.93. Choose 86 for 3080/3090, 89 for 4070 Ti/4090 or 120a for 5080/5090. The runners verify the source archive manifest and invoke nvcc with `-O3 -std=c++20 -lineinfo -DNDEBUG`, native `-arch=sm_...`, `NINFERNO_BUILD_ARCH` and architecture label. Earlier targets use `-rdc=true -DNINFERNO_WITHOUT_NVFP4`. SM120 uses `-rdc=false -DNINFERNO_BUILD_ARCH=120 -DNINFERNO_BUILD_ARCH_SPECIFIC -arch=sm_120a`. No fast math.

```sh
for kit in audit projection; do
    mkdir "stock-$kit"
    tar xzf "kits/$kit.tgz" -C "stock-$kit"
    (cd "stock-$kit" && bash run.sh 89 11 591043 >run.csv 2>test.log)
done
```

For `audit134` and `projection134` the same kits and native SM120 flags were compiled with NVIDIA CUDA 13.4.59. The setup in [cuda134](cuda134) reproduces the pinned Linux x86-64 toolchain locally in the extraction folder. The CUDA 13 logs include `nvcc --version`. The initializer may download the wheels again if used independently for each kit.

```sh
for kit in audit projection; do
    mkdir "native-$kit"
    tar xzf "kits/$kit.tgz" -C "native-$kit"
    cp cuda134/new.sh cuda134/pins.json cuda134/setup.py "native-$kit/"
    (cd "native-$kit" && bash new.sh 120a 11 591043 >run.csv 2>test.log)
done
```

Source URLs and SHA-256 values are pinned by [pins.json](cuda134/pins.json).

| Wheel source | Bytes | SHA-256 |
| --- | ---: | --- |
| [nvidia_cuda_nvcc-13.4.59](https://files.pythonhosted.org/packages/7e/0b/bb5524ad9150724bc7e39e5154381608c57e893c14e25fd14c56c56d9716/nvidia_cuda_nvcc-13.4.59-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl) | 47672583 | `5a02c4a5beb1cc19a56148c0384c2ef7c2699259308ae41fc32ddab3976b51ce` |
| [nvidia_cuda_crt-13.4.59](https://files.pythonhosted.org/packages/11/05/713f261d923d0bac58d583fd248348df289393592d1fe95f74366ed0d198/nvidia_cuda_crt-13.4.59-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl) | 160870 | `32a48e6b08d1c00f10068edd2e212b9c0e9a1a784a0403cdd715fa81551759f9` |
| [nvidia_nvvm-13.4.59](https://files.pythonhosted.org/packages/d4/21/5e264712bb67d28a4efed123e077e18037d06d3eade9457383e101085c51/nvidia_nvvm-13.4.59-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl) | 72604481 | `5b21e81ca57ca15b13d75866de7d45e524eaba2fb418738d2bac5509e9a0e502` |
| [nvidia_cuda_runtime-13.4.49](https://files.pythonhosted.org/packages/e6/cb/b5959bff298d114338aaf4bface538ca9f2a721c439618fb252162f6192e/nvidia_cuda_runtime-13.4.49-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl) | 2495545 | `0b228cc646acda27e9b512b8b94417c3ff8b3d24a0ad9b1d6603dc6c2a908046` |
| [nvidia_cuda_cccl-13.3.4.2.1](https://files.pythonhosted.org/packages/56/ba/2b58d42178e8afb386cf9e841a388a897116be93312b2a7ed7b62003b5e1/nvidia_cuda_cccl-13.3.4.2.1-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl) | 3919426 | `4a78adf03982c941708aa9cc7967d73370a9c59ad1ac4e63a1ca7509bc54e392` |

Only `projection` requests weights. Its `manifest.json` pins the shard URL, byte ranges, tensor dimensions and SHA-256 for each range and each tensor. The manifest SHA-256 is `e31b90eed129efc7ee108d0000808f69ab242514da0c29f77e544da101a811ff`. `fetch_public.py` checks identity encoding, exact HTTP 206 ranges and digests before using 262471680 bytes in total from the public Q4_K_M files. Sources are [Qwen3.5 9B](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/tree/3885219b6810b007914f3a7950a8d1b469d598a5) and [Qwen3.6 27B](https://huggingface.co/unsloth/Qwen3.6-27B-GGUF/tree/82d411acf4a06cfb8d9b073a5211bf410bfc29bf). No weights, compiler binaries or runtime libraries are bundled.

## Device code checks

The recorded object comparisons used Windows CUDA 13.4.59 and MSVC. `generic_ring.cu` compiled locally for SM86, 89 and 120a, and under CUDA 12.8 for SM70, 75, 86, 89 and 120a. Compiling a unit does not establish runtime support on those older GPUs.

```sh
mkdir comparison
(cd comparison && python3 -B ../check_words.py)
```

`check_words.py` builds the Q4_K ring unit twice using `projection` headers and the old quantizer header from `zoom`. The 52 common SM89 and 45 common SM120a device text sections were byte-identical in the recorded builds. `rebuilt89.csv` and `rebuilt120a.csv` give their digests. `check_quantizer.py` compares pre- and post-change `src/ops/generic/generic_ring.cu` objects with a compile-only object for `audit/main.cu`. Rebuild those objects with the same arch/RDC definitions as above, `-c`, and the project's generated registry includes for the deployment units. On Windows also use `-Xcompiler=/utf-8,/Zc:preprocessor`. The original and all three submitted quantizer sections matched their measured counterparts on each target. See `quantizer89.csv` and `quantizer120a.csv`. Exact hashes depend on compiler and target.

```sh
python3 -B check_quantizer.py 89 legacy-89.obj actual-89.obj measure-89.obj
python3 -B check_quantizer.py 120a legacy-120a.obj actual-120a.obj measure-120a.obj
```

The checked-in exact host test changes were compile-checked locally. The complete project CTest suite was not run here. In an enabled CUDA project build, the targeted integration check is

```sh
cmake --build build --target ninferno_linear_ring_exact_test
ctest --test-dir build -R ninferno_linear_ring_exact_test --output-on-failure
```
