# Mixed A16 gate and Up, static shared-memory ownership

Review of the change to 19bff7ab9fe22782052c99f8d16d7570db1b0295. This is a build correction and regression check for the six kernels from #2475. There is no additional performance finding claimed.

The previous decoder helpers each declared a static shared table outside the kernel. The reviewer's device link reported 0xf500 bytes against a 0xc000 limit on SM86 and SM89 with CUDA 13.4.92. A local Windows build with nvcc 13.4.59 did not reproduce that failure. It did assign the largest shared footprint to all six specializations in the original production unit. The revised kernel owns one local shared object. The first two fields are 8-byte aligned tables. The last field is the unchanged 8 × 2 × 4 × 33 FP32 reduction scratch. The per-run adapter carries the selected pointers into the existing MMA loop. Plain single-codec callers still request their existing shared tables. The existing FP16 decoder path is unchanged.

| Gate | Gate bytes | Up bytes | Part bytes | Linked SM86/89 bytes |
|---|---:|---:|---:|---:|
| IQ2_XXS | 3072 | 5120 | 8448 | 16640 |
| IQ1_S | 8192 | 5120 | 8448 | 21760 |
| IQ1_M | 16384 | 5120 | 8448 | 29952 |

The same direct and relocated numbers were found on both generic builds. The compiled SM120a full build lists a further 1024 bytes per CTA, so the largest is 30976. No launch requests dynamic shared memory. The static assertion bounds the source-level storage. It cannot replace the device-link check.

## Verify the record offline

Run `python3 verify.py` from this folder. It checks all raw logs and re-creates the CSV tables, verifies source and fixture hashes, checks that the intermediate audit copy is generated from the same kernel and that the V dispatch is built from the same production function. It also checks the resource and instruction summaries. Requires Python 3.9 or later.

## Reproduce the link

Extract `audit/units.tgz` in a fresh directory. It contains the six affected production translation units, their headers, a minimal generated architecture include, the four old files under before/ and the proposed diff. Device linking does not require a live GPU.

```sh
bash linkcheck.sh 86
bash linkcheck.sh 89
```

The script compiles with RDC and device-links all six translation units together. It reports the mixed kernels via `cuobjdump --dump-resource-usage`. For a minimal one-unit check device-link only after86iq2xxs.obj or after89iq2xxs.obj. To compare the old unit add -Ibefore/src before -Isrc and compile before/src/ops/moe/moe_gemm_ggml_iq2xxs.cu. The archived local checks with nvcc 13.4.59 and MSVC were as follows.

- SM86 generic RDC before and after the patch on the full IQ2_XXS unit, plus separate links of the other five patched units and one combined device link of all six patched units.
- SM89 generic RDC full IQ2_XXS unit and device link after the patch.
- SM75 generic RDC full IQ2_XS unit and device link to exercise the FP16 compile path. Mixed kernels are not built for that architecture.
- SM120a full no-RDC IQ2_XXS compile. Also all three timing probes compiled and linked on SM86.

These checks are separate from a complete engine link. The archived SM86 old object matched all 88 instruction hashes in the initial PR packet. The old SM120a hashes are from that packet. The 82 other kernels in the updated IQ2_XXS unit retain their prior instruction streams on both builds. SM86 mixed instruction lengths did not change. Six SM120a mixed entries together grew by 1152 bytes. All six patched V kernels in the xxs probe matched the updated production instruction words on SM86 and SM120a, including direct and relocated paths. The original shared pointers and the local fields do not have the same encoded offsets.

To recheck instruction identity compile the xxs timing main.cu with the flags from its build.sh and -c, then use `python3 audit/compare_words.py 86 full.obj probe.obj` with that object and the complete patched IQ2_XXS object. For SM120a pass 120 and use -arch=sm_120a, NINFERNO_BUILD_ARCH=120, build label 120a, -DNINFERNO_BUILD_ARCH_SPECIFIC -lineinfo -rdc=false without -DNINFERNO_WITHOUT_NVFP4. On Windows include -Xcompiler=/Zc:preprocessor. Absolute hashes are compiler-dependent. The raw instruction check compares each 64-bit half of every 128-bit instruction as printed by cuobjdump.

## Reproduce the GPU checks

The three source kits each instantiate the six production paths, exercise one gate with IQ2_XS Up and download only the two ranges declared by their public digest-pinned manifests. No model contents or machine configuration are in the packet.

| Kit | Model | Layer | Gate | Up |
|---|---|---:|---|---|
| xxs | Qwen4 35B-A3B UD-IQ2_XXS | 23 | IQ2_XXS | IQ2_XS |
| iqm | Qwen4 35B-A3B UD-IQ1_S | 24 | IQ1_M | IQ2_XS |
| iqs | Qwen4 35B-A3B UD-IQ1_S | 23 | IQ1_S | IQ2_XS |

```sh
mkdir xxs iqm iqs
for k in xxs iqm iqs; do
  tar xzf "kits/$k.tgz" -C "$k"
  (cd "$k" && bash run.sh 86 7 61745 >run.csv 2>test.log)
done
```

Select 89 for Ada and 120a for the full Blackwell build. The compiler override in the test log takes precedence over version.log when present. The old packet used different seeds and sample counts. Use the paired same-run comparisons instead of comparing absolute times across machines.

A is independent generic half launches. B is the previous split production route from #2471. D or E is an alternate split. V is the integrated dispatch after the build fix. The acceptance check compares V with B and the faster split control for the same cases. No prior V performance is counted as another optimization. The initial hypothesis and safeguards are in each kit's forecast.md.

Weights are from the pinned public GGUF files. Activations and expert routing are generated. Each run checks the BF16 intermediate and final bytes against A for 16 patterns per width, including relocated storage, activation variants, job gaps and biases. It also uses the original sampled CPU oracle and unsupported-shape checks. The extra audit kernel only observes the BF16 gate intermediate. Timed V calls use the patched production kernel. Graph times measure both short projections or the joined kernel, excluding model orchestration. Seeds, widths and timing order are in the CSVs. The representative cell value is the median paired ratio from seven alternating ABBA/BAAB repetitions. Summary ratios are equal-cell geometric means, with timing order gaps retained. No end-to-end speed claim.
