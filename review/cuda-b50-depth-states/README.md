# Inkling 2 depth mixes with bounded active states

Run `python3 integrity.py` to check the archived sources, manifests, probe hashes and compiler-audit totals. Run `python3 verify.py` in this directory to regenerate the four tables from the CSV and log files. Python 3.9+ standard library only. Use `python3 verify.py cells` to print the same data as `cells.csv`. The script rejects missing timing groups or repetitions, inconsistent seeds and rotation counts, a failing correctness run, and register spills.

## Inputs and scope

The producer and output kernel bodies came from `src/ops/inkling2/inkling2.cu` (unit SHA-256 `452a89913182077fd8a1f68d5685c8c6ca7bded5be4dd42ffbc9580f8f0cdbe7`, unchanged through 572d3240f). The figures time individual CUDA kernels and their two-launch chain on generated BF16 states and public trained FP32 queries. They do not measure text generation or a full model. The real-weight rows use width 2304. Each query count uses its corresponding representative bank from one layer. The 1-query block feeds the FFN bank to all 1-query shapes, including attention-like and final shapes.

The public [Inkling 2 Mini UD-IQ3_XXS checkpoint](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) supplies three arrays per study. Each kit contains an offset and hash manifest, an on-demand range reader and no weights. Run `python3 audit/inventory.py path/to/GGUF` to check the GGUF metadata and tensor offsets. The first 11,979,968 bytes suffice. The model executes blocks 0–5, blocks 6–17 three times, then 18–23. A visit can issue a bank mix, attention mix and FFN mix. One final pre-normalization mix gives 120 calls across nine state/query shapes. The counts in `audit/counts.py` follow `src/models/inkling2/pass.cu`. No test crosses the wide 1-query threshold of two tokens per SM.

## Replay

From the packet root on Linux with a compatible CUDA toolkit, use one empty directory per kit. The examples target SM86. Substitute 89 or 120a as required. SM86/89 use relocatable device code. SM120a uses whole-program compilation with line information. See each test.log and version.log for actual compilers and flags in build.sh. Where CUDA 13.4.59 was supplied by a wrapper the explicit test.log override supersedes the version.log default.

```bash
for suite in first live rep
do
  mkdir -p "$suite"
  (cd "$suite" && tar xzf "../kits/$suite.tgz" && python3 gen.py && bash run.sh 86 >result.csv)
done
```

- **first** uses block 11 query weights, seed 61793 and seven repetitions. B preloads state values. C replaces the first CTA barrier with query-warp reductions. P combines them. U unrolls the chunk loop. N assumes nine chunks and R splits a warp between the square and dot reductions. No arm reached a 5% mean gain on the chain on any of the three GPUs. The best isolated output gain on 3090/4080 SUPER/5080 was 1.011×/1.007×/1.052×.
- **live** uses the same block with seed 61827 and seven repetitions. All arms retain both barriers. L caps output work at six states. F adds early state loads. E caps the output at 2, 4, 6, or 12 depending on live states. J makes 2–5 exact compile-time counts. W reduces only the producer widths to 2/4/6/12. H combines E and W. T gives the exact-count upper control for both. The output of H is the E kernel, so only E runs in isolation. For 7–12 states all variants use stock. Scratch still holds all 60 totals per chunk.
- **rep** repeats the compact-state experiment with block 17, seed 61837 and nine repetitions. It rotates up to 48 separate input, output and scratch planes with 12 MiB of BF16 states as a target. Synthetic rows use T4 at widths 256, 1024, 2312 and 4096. Six additional correctness tests construct tiny negative final terms and a trailing inactive positive-zero addition.

Each suite begins with a 160-case synthetic and real-query correctness grid covering states 1, 2, 6, 7, 12 and every query count at eight widths, including partial last chunks. All timed shapes also undergo GPU and CPU checks. All candidate BF16 outputs and the entire FP32 scratch allocation must match stock bytes after distinct poison fills. The first experiment reuses one output plane while varying activations. The second and third compare every rotated output plane. A double-precision reference compares all channels at the last token of the first image with tolerance 0.00005 + 0.0045 × |reference|. See checks.csv for maxima.

## Interpretation

Each measurement times two graph replays of 48 operations per arm with CUDA events. Four warm-up graphs precede timing. Arm pairs are shuffled and run in alternating ABBA and BAAB order. Raw a0/a1 are always the stock timings. Chain 0 measures output only, chain 1 includes both kernels. The paired statistic is the median of (a0+a1)/(b0+b1), one per shape and GPU. Summary rows use equal-cell geometric means, separate synthetic cases, and count cells at 1.05× and below 1.0×. The additional fastest-control ratio uses the smallest absolute median among stock and all other experimental arms, including the much larger exact-state control T. It is not a paired measurement.

The price table multiplies each shape's independent median by its number of visits and sums these microseconds across 120 calls. Such a number is a model of exposure to this operation only. Scheduling, other work and end-to-end effects have not been measured. A sustained GPU clock or bandwidth is not assumed.

## Verify the code under test

Run `bash audit/proof.sh` from the packet root with nvcc and cuobjdump supporting SM86, SM89 and SM120a. This unpacks the source closure, regenerates the measured kernels from the included stock file and builds the stock and production objects beside both probes. The script compares complete encoded instruction streams including schedule words, matching every timed kernel in the proposed route and checking the unchanged token kernels. Included comparison tables come from local CUDA 13.4.59 builds with MSVC, SM86/89 RDC and SM120a non-RDC. Rebuild on the exact Linux toolchain of interest to check compiler-dependent scheduling. The printed object sizes cover only the depth-mix kernels. The GPU timings use extracted CUDA launches with the same shape selection as the production patch. Host-side dispatch and other operations are outside the timed interval. The separate control.csv sums unique depth-mix entry points reached by A, H or T in the rep probe, excluding the two untouched wide token kernels. These are estimates of incremental SASS size, not executable file size.
