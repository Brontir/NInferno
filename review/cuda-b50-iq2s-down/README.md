# Reproduce IQ2_S fragment Down for wide prompt jobs

The implementation extends the single-step Down loop from #2428 at
7164def4aff7f5592756b77663471148ad9a788b. This changes neither the
published-order decoder nor the 8-slot or relocated pathways. A native
BF16 MMA build is required. The IQ3_XXS helper remains callable under
its original name.

## Offline audit

From this directory on Linux with Python 3.10+ and coreutils, run

    sha256sum --quiet -c SHA256SUMS
    python3 check_selectors.py
    python3 verify.py > rebuilt.csv
    cmp cells.csv rebuilt.csv

The selector check emulates byte permutations on all 32,768 combinations
of a grid index, half and sign nibble. It compares all four returned BF16
values with independently signed GGUF magnitudes. The verifier checks
every kit file and manifest hash, exact tensor load
sizes and counts, sample, seed, geometry, job bound, arm and comparison
count. It writes one row per cell and summaries to stderr. See cells.csv
for separate absolute medians, paired ratios, individual sample losses,
and worst quartets. The offline checks validate the recorded runs. A
new device run requires CUDA, public data and an empty extraction path.

## CUDA run

Use nvcc with C++20, Bash, GNU coreutils and Python 3.10+. Unpack each
kit into a separate directory. Example on SM89 with one GPU visible.

    mkdir proof
    tar -xf kits/proof.tgz -C proof
    (cd proof && bash run.sh 89 7 28471 > run.csv 2> test.log)
    mkdir screen
    tar -xf kits/screen.tgz -C screen
    (cd screen && bash run.sh 89 5 18859 > run.csv 2> test.log)

Substitute 86 on RTX 30 and 120a on RTX 50. The fetchers check chunk and
tensor hashes, lengths and range responses at a pinned public revision.
No weights, executables or credentials are included. Run on a quiet GPU.
The initial 4090 screen and first 4090 repeat attempt could not validate
the public data range and produced no usable timing. The confirmation
ran successfully on 4090.

## Scope

The proof reads the raw Down banks of unsloth/Qwen4-35B-A3B-GGUF revision
e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda, UD-IQ2_XS blk.12 and UD-IQ2_XXS
blk.28. Each is 85,983,232 bytes for 256 experts, hidden width 2048 and
intermediate K=512. Residual shapes at K=256 and 768, width 1536 and 128
experts use generated weights and FP32 bias. The harness packs the same
IQ2_S codes, high bytes and scales into fragment order. Activations and
top-eight assignments are generated. Spread picks from the first quarter
or all experts with equal probability. Uniform draws from all experts.
Balanced cycles through the experts. Within a token the experts are unique.

A is the original generic schedule 4 (32 slots) or 5 (64 slots) for the
original job list. W runs the other tile on the same list, splitting a
64-slot job in two when needed. P runs the 8-slot generic tile with more
subtiles. S and T additionally test the IQ2_S selector in the original
two-visit schedule 5 and 4 respectively. These last two controls are
experimental. The long call includes A, W and T. No replanning, split-K
reduction or full-model execution is timed.

The screen compares the new 32-slot kernel with a minimum 3, 1, 2 or 4
resident CTA target (B, C, D or E). F removes the staged selector, G and
H keep a full 64 columns in one CTA. E was faster on the two Ampere
boards but showed spill stores and loads there and gave a lower minimum
than B on the RTX 5090. The proof uses B on every card and calls the
actual launch helper, including rejection checks on unsupported shapes.

Test each arm against every output byte of A with different poison values
and buffer guards. Additional checks include nonzero bias, partial slots
and a delayed job count producer on SM90+ in check mode. A second check
decodes raw GGUF bytes on the CPU for a sample of boundary positions.
The BF16 reference bound is 1e-5 + 0.0042 times the reference magnitude.
It never applies to GPU comparisons.

A sample is a quartet of one-node CUDA graph calls measured with CUDA
events. The test warms both graphs twice, alternates ABBA and BAAB, and
shuffles the order of control pairs for each shape. Use the median of
the paired ratios (a1+a2)/(b1+b2), divided by the largest observed
control median or 1.0, whichever is greater. The separate median of each
two-launch average can disagree with the paired statistic. All aggregates
are unweighted geometric means across cells. The primary subset uses the
spread route on the two real banks, excluding the separate long call.
An independently repeated run is labeled separately and excluded from
the primary comparison to avoid weighting one GPU twice.

## Optional IQ3_XXS code generation comparison

With both the parent and PR trees available, use the same CUDA toolkit
and generated architecture rows for both builds. Set parent and pr to
the respective source directories. Example from this directory after
extracting proof.tgz, using Bash on Linux.

    for side in parent pr; do
      src="${!side}"
      nvcc -std=c++20 -O3 -DNDEBUG -lineinfo -arch=sm_89 -rdc=true \
        -DNINFERNO_BUILD_ARCH=89 -DNINFERNO_BUILD_ARCH_LABEL='"89"' \
        -DNINFERNO_WITHOUT_NVFP4 -I"$src/include" -I"$src/src" \
        -Iproof/generated -c "$src/src/ops/moe/moe_gemm_ggml_iq3xxs_frag.cu" \
        -o "$side.o"
    done
    python3 compare_sm89.py parent.o pr.o

The local Windows build also used -Xcompiler=/Zc:preprocessor. This
comparison checks each function's instruction words after mapping the
two renamed prompt kernels and the compiler-generated internal prefixes
of moe_soft_cap and moe_situ. It does not compare the host
dispatcher. Different toolchains can make different compiler choices.
