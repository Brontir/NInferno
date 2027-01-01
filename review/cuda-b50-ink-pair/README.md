# Inkling 2 grouped attention, decode and invariant profiles

This packet covers one exact scheduling change on D128 G3, the A to U comparison. All other arms are ablations or alternative compiler controls. It measures the key walk **and the existing split join** on CUDA graphs. All activities other than the relative bias table are synthetic. This measures neither a generated token nor output quality on text. There is no end-to-end speed claim.

## Review without a GPU

Run `python3 verify.py` from this folder. Python 3.9 or later, standard library only. It checks the source archive hashes, shared stock source, public model manifest, raw timing format, all automatic or fixed split counts, GPU test exits and probe SASS matches. It reconstructs `cells.csv`, `summary.csv` and `controls.csv` byte for byte, and runs an independent enumeration over ring and permuted page addresses and the staged key walks. It consumes logs from completed runs and does not execute CUDA or contact a service.

The pinned source was 77c8ee1c0. The affected production unit is unchanged through 0fce1a31c. The public model is [Inkling 2 Mini UD-IQ3_XXS](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1). With that GGUF or the first 11,979,968 bytes run `python3 audit/inventory.py path/to/file`. It hashes the header and verifies the 24 queries, eight KV heads, D128, 16 relative channels, 1024 bias distances, and the five sliding layers per global layer. Three passes through blocks 6–17 give 40 sliding and eight full visits. Benchmark timing only requires the small public ranges requested by the scripts in the kits.

## Reproduce the GPU probes

Use a separate empty directory per kit. Example commands from the packet root on Linux, using a local CUDA device.

```sh
mkdir first hold
tar xzf kits/first.tgz -C first
tar xzf kits/hold.tgz -C hold
(cd first && bash run.sh 86 7 61407 >run.csv 2>test.log)
(cd hold && bash run.sh 86 9 61493 >run.csv 2>test.log)
```

Use 89 on Ada or 120a on the full SM120a build. Each kit contains its generator and generated sources. Running `python3 gen.py` in the extracted kit regenerates the units without timing anything. The builds use C++20, O3 and NDEBUG. Generic SM86/89 runs used CUDA 12.8.93, RDC enabled as in the ninferno_ops archive. SM120a used the full-build no-RDC configuration with pinned nvcc 13.4.59, shown at the start of those test logs. The recorded version.log is the system compiler, not the override. The extra holdout compiler control uses a second object compiled with -rdc=false. Its explicit override causes a benign redefinition warning on the RDC build. Unused constants are from the extracted source. No weights, binaries or credentials are included.

The fetchers verify public GGUF range metadata and SHA-256. Layer 0 supplies the screen. The full-mask screen on that sliding-layer bias is a stress case. Held-out layers 14 and 17 supply sliding and global biases respectively. Each filter contains 16,384 FP32 values. Queries, KV caches, relative inputs, positions and sinks are generated. An independent double reference checks one randomly sampled head's last live query in every case, 128 coordinates each. The tolerance for the final rounded BF16 output is 1e-5 + 0.0045 times the absolute reference. Every arm must also reproduce **all** output bytes and every FP32 partial with bit equality to A, after distinct fills. Split count one writes the output and has no partial storage. The checks run on the first KV image. Timed repetitions rotate other images. Cases with short history do not access a slot beyond their allocations. The short ring cases exercise the address helper before filling a full window and are not measurements of a complete serving cache reservation.

## What was measured

- A is shipping attention_kernel<3,true> plus the shipping fan-in join, using the same launch geometry. Graphs are captured after checking. T is tokens per request. Batch may be two. Length is the first column's visible length before the mask. Window zero means global. Mode r uses contiguous images with true remainder rings when sliding. Mode p uses permuted 64-key pages.
- B changes shared indexing only. L groups loads in the raw-pair helper. C adds adjacent addressing. P stages the following raw pair before the warp reductions. U combines P and C. F adds B to U. Of these only U is submitted. The initial hypothesis, counts and acceptance are frozen in the first kit. The exploratory L control isolates the cost of the new helper.
- The holdout retests P, U and F. J maps the warp exchange directly to PTX with the same XOR order. D is stock and X is F in a separate non-RDC object. On a full SM120a build this is also a negative control because A and F there already use non-RDC. No build flags change in the submission. F and X can outperform U on SM8x. U was stronger on the measured SM120a cards and does not require the shared transpose or moving the TU to another archive. The initial estimate for J did not hold. Static fallback branches do not imply dynamically taken calls.
- Each paired sample averages the A measurements and the candidate measurements independently. The row fields a0,b0,b1,a1 identify the arms even on odd repetitions when order is reversed. Ratios are per-cell medians over alternating ABBA/BAAB repetitions. The summary equally weights cells by geometric mean. The absolute µs medians are reported separately. US controls take the fastest other absolute median, which includes experimental combinations, or just A and D if present. The order-gap field is the absolute distance of median ABBA ratio divided by median BAAB ratio from 1. No trimming, no clock normalization. The perturbation of different launches and possible cache reuse remain limitations.
- T34 selects batch one T3/T4 and 8192 initial context with automatic splits, both bindings and both masks. Short selects the two 128-key cases. Window and full omit those two. Fixed selects forced 16 splits. Automatic uses min(16,ceil(2 SMs / (8 groups times T times batch))). A full-build fast prompt at 32 or more tokens takes the separate tile implementation. The shape tested here corresponds to the large-context decode and invariant path.
- Three local C++ cases for page boundaries, odd windows and longer full-layer walks are in audit/sources.tgz as test.patch. They exercise the existing repository FP64 reference. They are separate from the recorded isolated CUDA runs.

## Instruction comparison

Extract `audit/sources.tgz` next to the extracted hold directory. It contains the stock source closure, the submitted TU under safe and the optional F comparison under F. The probe uses the original unpack idiom. Production uses a value bit cast for the two packed BF16 pairs. Matching machine code was checked locally on Windows with nvcc 13.4.59 and MSVC, including the complete TU. This is separate from Linux performance measurements.

Use `nvcc -std=c++20 -O3 -DNDEBUG -arch=sm_86 -DNINFERNO_BUILD_ARCH=86 -DNINFERNO_BUILD_ARCH_LABEL=\"86\" -DNINFERNO_WITHOUT_NVFP4 -rdc=true -Istock/include -Istock/src -Istock/generated -c` plus the input source and output object below. MSVC also used -Xcompiler=/Zc:preprocessor. For SM120a change the arch, label and architecture number, omit WITHOUT_NVFP4 and use -DNINFERNO_BUILD_ARCH_SPECIFIC -rdc=false -lineinfo. For that group remove the 86 suffix from the object names.

| Input | Object on SM86 |
|---|---|
| stock/src/ops/inkling2/inkling2.cu | cpo86stock.obj |
| safe/src/ops/inkling2/inkling2.cu | cpo86safe.obj |
| F/src/ops/inkling2/inkling2.cu | cpo86F.obj |
| hold/main.cu | cpe86hold.obj |

Run `python3 audit/audit.py 86 120` from that directory with cuobjdump in PATH. The tables store instruction bytes and SHA-256 of every 64-bit instruction word pair as emitted by cuobjdump. All 24 attention symbols including generic and specialized joins were compared. Only D128 G3 changed. Both timed kernels and 15 join variants matched the respective production instructions on both builds. SM86 code size 18,816 → 21,632 bytes. SM120a 20,352 → 24,576 bytes. Byte hashes depend on compiler and compilation environment.
