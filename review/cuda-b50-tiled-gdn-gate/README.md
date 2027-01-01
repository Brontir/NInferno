Run python3 verify.py here to validate the archived data and reproduce cells.csv.
Extract replay.tgz and copy kits/ beside its contents for the original file layout. The following
instructions refer to the extracted files.

# D128 Gated DeltaNet output gate

Run `python3 -B verify.py` from the directory containing this file to
check digests, controls, order pairs, dimensions and exactness markers.
This regenerates cells.csv and results.md with the standard library.
The report splits calls at the production cutoff of 170 original CTAs
(2,720 rows). The prefetch column in raw data denotes this original
decision. The tested implementation uses prefetch on every admitted
call and sets the dependent launch attribute at the same old cutoff
when the GPU supports it.

## Reach and limits

Source at 0fce1a31c. For Qwen-family GGUFs, src/convert/gguf_model.cpp
keeps an ssm_out matrix in tiled input order if a superblock spans
more than one value head. The Qwen3.5-family TextContext in
src/models/qwen3_5/execution/text.cpp invokes gated_rmsnorm_regrouped
when output_heads_tiled is set, layout permits, and the GDN mixer is
outside the recorded verification route. The input X is an already
rounded BF16 recurrent output. The op writes the tiled projection input.
The fast prompt route reaches this kernel. Recorded verification has
a different path. Other widths, partial four-warp bundles, oversized
grid axes and untiled output use the old kernels.

The two public GGUFs checked are pinned in route_check.py. This script
does not fetch data. Supply a local pinned file, or its first 12 MiB in
order. It verifies the prefix SHA-256, parses every GGUF metadata entry
and walks the tensor directory. Use shard 1 for Qwen4.

```bash
python3 route_check.py q36 Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf
python3 route_check.py q4 Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
```

Qwen3.6 35B-A3B has 30 ssm_out [4096,2048] type 14 Q6_K tensors,
so the converter selects tiled order. Qwen4 35B-A3B has 30 of type
8 Q8_0 and remains on the original ordinary path for this file.
Other quantizations can differ. The measurements use generated BF16
data. They establish kernel timings on the listed shapes. The cache
experiments cannot establish server throughput.

## Replay

Linux, CUDA 12.8 or newer for SM86/89 or CUDA 13.4.59 for SM120a,
Bash, sha256sum. The launch flags use -rdc=false as in
src/ops/basic_sources.cmake. Choose 86, 89 or 120a for the actual GPU.

```bash
arch=89
for phase in pilot tiled final public
do
  mkdir "$phase"
  tar -xzf "kits/$phase.tgz" -C "$phase"
done
(cd pilot  && bash run.sh "$arch" 8 100673 >run.csv 2>test.log)
(cd tiled  && bash run.sh "$arch" 8 100891 >run.csv 2>test.log)
(cd final  && bash run.sh "$arch" 12 101093 >run.csv 2>test.log)
(cd public && bash run.sh "$arch" >run.csv 2>test.log)
```

The timing harness extracts the exact candidate function from the
proposed header in the final kit and changes only its name. It models
the launch explicitly, including dimensions, threads and PDL. The
ordinary fallback is modeled by taking the reference twice. Such calls
are excluded from the final timing table. The separate public kit runs
the proposed launcher and wrapper, comparing to the same build's
untiled gated RMSNorm followed by CPU reordering. Device capabilities
come from cudaGetDeviceProperties via support.cpp. This is a scoped
build, separate from the full engine.

Each candidate is compared byte for byte with the entire old output
twice with different fill patterns, with guard checks. Untimed stress
inputs include nonfinites, subnormals, signed zeros and irregular heads.
The public-op test uses fresh data from a producer, changes the gates,
compares eager calls and graph replay, covers 65,535 and 65,536 tokens,
other widths, partial and full bundles, SiLU and sigmoid.

## Reading the numbers

Cold scrubs at least twice L2 and at least 128 MiB before a single graph.
Fresh scrubs then regenerates only X on the same stream before the
single measured graph. The producer and scrub are outside events.
Warm primes before reuse. The pilot repeats graph launches from the
host. This exposed quantization on very short calls, hence subsequent
kits capture 32 short, 12 medium or 4 long kernel calls inside one
graph for warm measurements. Individual cold/fresh event ticks can
still be coarse. Do not mix the pilot and final tables.

Each randomized arm order is reversed for the next repetition. Within
a pair take the geometric mean of each arm's two samples. Report the
median time and the median of within-pair speed ratios (old / tested),
or differences (old − tested) separately. Accumulate equal-weight
geometric means across shapes. In cells.csv arm_over_ship is the paired
median of that experimental arm's time divided by the final candidate's
time. Values below one there indicate a faster ablation.

- **stock** is the deployed, dynamic-width 512-thread kernel.
- **fixed** is the existing width-specialized template, four warps.
- **br** implements the unsigned division approach of proposal BR13,
  still using dynamic width. **uint** also specializes D128 and uses
  four warps. **row** keeps a 32-bit division within a token grid.
- **grid** walks the entire token dimension for each position in a
  group. Its cold regressions motivated a different block order.
- **tile128/256/512** put the position in the fastest grid dimension
  and use the original prefetch choice. **early** also keeps prefetch
  at every length. **ship** is the proposed source in the final kit.

The timing data are all included, including raw and neutral controls.
The saved codegen summaries compare complete launcher translation units
on Windows with CUDA 12.8 for SM70/75/86/89 and 13.4.59 for SM120a.
sass.py compares the encoded SASS of two compiled objects after matching
the default value of the new template parameter. Run with a matching
cuobjdump on PATH, e.g. `python3 sass.py old.obj new.obj 89`. Identical
machine code on older targets is a static check only. No runtime test
on SM70 or SM75 was performed.
