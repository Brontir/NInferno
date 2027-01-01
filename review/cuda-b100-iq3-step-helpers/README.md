# Reproduce the exact split-K helper comparison

Use a fresh directory, a CUDA toolkit for the target SM, GNU C++20 with NVCC, Bash and Python 3.10+. Everything needed to compile the probes is in the kits. No model bytes, binaries, GPU leases or private machine identifiers are in this packet. The public GGUF ranges require about 260 MB of incoming data per unpacked kit. Input fetches check the expected size, inclusive Content-Range, per-chunk digest and final digests. CUDA-event samples use the same set of jobs and tensors for both kernels. Only the GateUp invocation is timed.

## First reproduce the result with converted weights

~~~sh
mkdir folded
tar -xzf kits/folded.tgz -C folded
(cd folded && bash run.sh 86 9 64293 > run.csv 2> test.log)
python3 verify.py > rebuilt.csv
cmp cells.csv rebuilt.csv
~~~

Use 89 on Ada or 120a on Blackwell. The tested Linux builds used CUDA 12.8.93 with relocatable device code on SM86 and SM89 and CUDA 13.4.59 whole-program on SM120a. When a log includes an explicit later compiler version in test.log, this is the compiler actually used instead of the default version.log. The verification script recomputes cells.csv from the supplied raw data. To verify an additional device, put run.csv, test.log and test.rc containing the process exit code under raw/folded/DEVICE and rerun verify.py. A different GPU or clock state will produce different wall times.

- The primary input is unsloth/Inkling-2-Mini-GGUF, Inkling-2-Mini-UD-IQ3_XXS.gguf, revision 8078d149286eec7193795413b9e0643da6d11fa1. Block 9 stores 128 experts, each with 1152 Gate rows followed by 1152 Up rows of K=2304. The merged tensor begins at 4719958208, occupies 260112384 bytes and has SHA-256 a0da5516d2a047525be147bfdd3871c275d97bece59d47e665dd43b58b86a0e8. The 512 preceding bytes are the F32 expert scales. Their digest is ee345d2a3a5e07dc0bc75e8b3ab5eee285b99ea0d8735a7961e629449a3f3db6.
- Each block's binary16 d is multiplied by its expert scale in binary32 then rounded once to binary16, following decision 306. The raw d values alone do not describe the converted model. Host verification against src/convert/numerics.cpp matched every byte of both complete scaled files. The absolute folded d minima were 8.65459e-5 and 8.69632e-5. The kernel fixture rearranges IQ3_XXS codes in ggml_frag_v1 order and places signs and scales in their separate planes.
- To cross-check the actual tensor table, run python3 coverage.py PATH_TO_GGUF. Only the 11,979,968-byte header is read and its SHA-256 is checked. IQ3_XXS GateUp layers are 9–11, 13–17 and 19–23. Layers 6–17 run three times, giving 29 of 48 visits. This is eligibility under the narrow A16 plan. It is not a time fraction. Other quantizations may have different coverage.
- To cross-check the scale conversion after running folded, set SRC to the source root, then run the following.

~~~sh
c++ -std=c++20 -O2 -I"$SRC/src" fold_verify.cpp "$SRC/src/convert/numerics.cpp" -o fold_verify
./fold_verify folded/ink
python3 source.py "$SRC"
python3 sign_cpu.py
~~~

source.py compares the exact original loop to commit 67c01e161 and the final kit to the proposed working tree. It checks all included headers and the full dispatch translation unit. The stock kernel body is extracted with just its entry name changed. The probe includes the changed production CU, uses the regular schedule macro and stubs the build/device facts needed by the host path. CUDA graph inspection checks the selected function pointer, CTA size and grid at K2304 through the real dispatcher. Negative captures exercise K2048, 2560, 2080, partial rows, multiple subtiles, two other schedules and Down, Up and Half. On SM120a the guard must select the original 256-thread step. The extra helper specialization is absent from that object.

## Method and coverage

The gate has 18 whole steps of 128 values. Stock uses eight warps and accumulates each of two projections in each warp. H gives the Up slices of the two three-step streams to two additional warps. The sixteen logical accumulator streams are each written exactly once. Their K order, eight input positions to each reduction, activation, bias, row stride, output conversion, scratch layout, staging and barriers stay the same. The barrier before reduction is executed by all warps. Extra warps cannot index the reduction scratch on read because their column is ≥16 for jobs of width at most eight.

Each width uses synthetic BF16 inputs and top-8 plans. Scatter samples 128 possible experts, skew samples 30 and repeat uses eight. The additional relocated route reverses the live experts through all three pointer planes and uses the 30-expert pool. Timed jobs compact live identities to rotate through disjoint segments of the real bank. Repeated routes reuse the selection pattern, with physical expert subsets rotating. Large active counts can leave only one subset. Correctness separately includes sparse original IDs, a repeated set, the last bank, direct and relocated layouts, every slot and guarded output borders. A random F128 bank exercises alternated Gate and Up rows, bias and GeGLU. The optional CPU FP64 dot checks six rows on sampled slots. Every timed comparison checks the full outgoing BF16 buffer against A. No server, tokenizer, full forward pass, CUDA profiler or live user request trace is involved.

A graph holds at least five kernel launches for the selected width. After warm-up, alternate ABBA and BAAB. Each raw row has both event observations for A and both for the arm. For each device/route/width/arm, take the median of the paired A/B ratios, and report the two medians in microseconds separately. Geometric means use equal weight per cell across the 27 direct combinations of three route patterns and nine widths (1, 2, 3, 4, 6, 8, 12, 16, 32). The nine relocated cells are reported separately. Paired ratio MAD and number of event-pair wins are in cells.csv. Neither the timing nor the case weights represent end-to-end throughput.

## Exploratory history and caveats

All pre-fold screens used the pinned raw code bytes and the original block scales, before accounting for the additional F32 plane. Treat these as diagnostic controls only. Use folded for timing with the converted model. The same source and launch in certified and folded allow an independent check of the effect of this correction.

| raw group | kit | scope |
|---|---|---|
| sign | pilot.tgz | Old A, unpaired B, signed operand variants D/E/X/P/Z and scale-only S |
| tail | both.tgz | Ten warps W, one-CTA bound V, scale control K, all streams split F/U, eight-warp remap R, speculative two-step G, sign controls and pre-biased Q |
| discard | confirm.tgz | Failed input validation on synthetic F64 after the real direct checks passed. No timings. |
| confirm | confirm2.tgz | Corrected only the synthetic width to 128. Full unguarded H, W, V, S, Q and combined Y. |
| certified | certified.tgz | Guarded H vs A, fresh seed, 256-thread fallback on SM120a |
| folded | folded.tgz | Same final C++ sources as certified, including the guard. Corrected GGUF scaling and a fresh seed. |

The initial control choice predicted 5–17% speedup for the ten-warp geometry if issue and memory costs allowed. The one-CTA launch bound V was close to H on Ampere/Ada and substantially slower on SM120a. Q gains on Ada failed to carry to other builds. No extra sign table or scale transformation is shipped. The unguarded result on the RTX 5080 was 0.997× and reached 0.955× in its weakest cell. In the local SM120a object H needed 8 bytes of spill stores and 8 bytes of spill loads in the direct call. SM90+ consequently keeps the original eight-warps path. The guarded probe checks the actual function address on 5080. SM80 and SM87 share the architecture class but were not measured.

## Object audit

The local CUDA 13.4.59 object audit uses SM86 and SM89 with -rdc=true and SM120a with -rdc=false -lineinfo. Each -c compilation uses the arch, preprocessor and include switches in build.sh. The Windows host additionally needs -Xcompiler=/Zc:preprocessor. Compile the exact production moe_gemm_ggml_iq3xxs_frag.cu from 67c01e161 as prod86stock.obj, the same source from confirm2 as prod86confirm.obj, the unguarded main.cu as probe86.obj, the guarded production CU as final86.obj and its main.cu as cert86.obj. Repeat with suffix 89. Use an empty suffix for 120a. In the object directory run the following.

~~~sh
python3 audit/audit_obj.py 86 89 120
python3 audit/audit_final.py 86 89 120
~~~

The supplied audit tables hash the SASS instruction words from cuobjdump in those unlinked objects. Relocation addresses in linked executables can differ. The final comparison retained every existing step body in that TU (10 SM86, eight SM89, eight SM120a). All 30 final entries, including the two new direct/relocated instantiations on each enabled architecture, match their probe objects. No other translation unit has been measured by this audit. The change to the shared header warrants normal full-build review. The added full-block test compiles locally and extends the existing K2304 relocation case, which already uses 64 experts.
