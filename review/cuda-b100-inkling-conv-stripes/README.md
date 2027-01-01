# Static K/V convolution and attention preparation together

This comparison is stacked on db7fdd6079722cc7a0edc26c441dff154e45e5f5. A already has the short paired-filter improvement. J retains that recurrence, rounds the intermediate to BF16, converts the exact BF16 number back to FP32 for the shared tile, and computes the original attention preparation in the same grid. The state transition retains the raw convolution inputs. The combined launch is eligible for static local layers at T1–7 with D128 and relative width 16. The normal Inkling 2 Mini pass has 40 such visits among 48. Eight full-attention visits still make their dynamic taps and use the original two launches.

## Reproduce

Run from the extracted evidence directory with Python 3, nvcc and the CUDA target of the board. The kit downloads exactly eight range-checked and digest-pinned public GGUF tensors per pair of layers (91 KiB). It never needs a complete checkpoint.

    python3 source.py /path/to/this/pr
    python3 verify.py > fresh.csv
    diff -u cells.csv fresh.csv
    mkdir fresh
    tar -xf kits/recheck.tgz -C fresh
    cd fresh
    bash run.sh 89 9 65241 > run.csv 2> test.log

For the initial screen use joint.tgz with 7 samples and seed 65011. The production follow-up uses combination.tgz with 11 samples and seed 65103. The scheduling experiment uses order.tgz with 9 samples and seed 65153. The final confirmation uses recheck.tgz with 9 samples and seed 65241. Reproducers may substitute 86, 89 or 120a. CUDA 12.8.93 with RDC on 86/89, CUDA 13.4.59 with line info and no RDC on 120a. The compiler reported in test.log takes precedence over version.log when the machine image provides another toolkit. Initial clock snapshots are not clocks locked throughout each run.

## Scope and controls

- Pilot weights are from blocks 9 and 12 of Inkling 2 Mini UD-IQ3_XXS, revision 8078d149286eec7193795413b9e0643da6d11fa1. A uses the pending short look-ahead and ordinary attention preparation. O uses the original one-step static pair. S keeps two launches but compiles out log scaling. J joins the operations. The comparison includes every Q, K, V, relative and ring byte and an independent CPU ring oracle.
- The production comparison holds out fresh weights from blocks 15 and 20. Both sides include the actual check functions, schedule selection, CUDA launchers, device code and production Tensor construction. The extractor isolates the relevant source regions under separate namespaces and replaces only the CUDA error macro. The verifier checks the final confirmation sources against the branch and its parent.
- The static workload uses 24 Q heads, 8 K/V heads, a 128-element head, a 16-element relative row, real FP32 K and V four-tap filters and Q/relative clip weights. Activations and ring contents are deterministic synthetic BF16 values. A and J run T1–7 with B1/4/8 in the early studies. The final comparison expands to B1/2/3/4/6/8/12/16. The test captures the expected grid, block, function pointer and one or two nodes per invocation. It verifies fallback at T8 and T13 and checks seven unsupported cases leave an empty graph. A separate CPU calculation uses FP64 on the first, middle and last heads of each of the four planes for every token and batch element. It checks every ring entry exactly. The complete device outputs and histories match byte for byte, including untouched regions, short wrapping rings, partially stored prefixes and reversed slot maps.
- CUDA events bound 24 independent visits for the pilot and final rerun, 32 for the two intermediate studies, per graph, disjoint activation and ring storage and a shared set of weights. Input reset is outside the event. The measured positions never read the rows written in that pass. The event harness alternates ABBA/BAAB. Each leg pair is averaged and the cell ratio is the median across repetitions. The timing columns use each side's own median. Aggregate with geometric means. A timing is the entire pair or the entire combined operation. It excludes other model work, allocations, graph construction, weight loading and validation. There is no model-level throughput claim.

## Why the CTA ordering changed

The first production version (combination) lost twice at T7 B4 on RTX 4060 Ti, 0.785× and 0.787×. It placed long filter CTAs and shorter stripes in per-sequence groups, so the final wave could leave most SMs waiting on a few filters. This scheduling explanation is a hypothesis. The order study tested a simpler epilogue (R), moving the longer work to the first coordinates across batches (G), and both (S). On this shape R still reached only about 0.77×. G reached 1.258× and 1.256×, S reached 1.244× and 1.246×. G kept the same stripe helper and was above 1.149× throughout the order study. Neither correctness nor fallback depends on how CTAs are scheduled.

The final confirmation uses G, labeled J in the paired CSV. All 560 timed cells beat the parent by at least 1.129×. The 740 full output comparisons and CPU checks passed. Across all four kits, verify.py reconstructs 1652 timing rows and checks logs for 2696 full comparisons. The earlier unselected controls and losses remain included.

## Build and static cost

Local full translation units for the operator and model pass built with CUDA 13.4.59 and MSVC for 86/89 RDC and 120a without RDC, the updated test compiled with C++20. No local GPU was used. To reproduce the instruction-count audit from pairs of before/after Inkling 2 operator objects, run

    python3 joint_sass.py 86 old86.obj new86.obj 89 old89.obj new89.obj 120a old120.obj new120.obj > joint_sass.csv

The static counts for the prior 19 convolution and preparation entries match. Three new kernels add 3336 padded instruction slots on 86/89 (53,376 bytes) and 3200 on 120a (51,200 bytes). The largest shared tile is 7 × 128 FP32 values (3584 bytes). The extra space is per block. There is no allocation or change to the stored state format.
