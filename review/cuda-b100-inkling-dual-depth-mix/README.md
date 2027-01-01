# Pair two depth mixes on repeated Inkling 2 core visits

A current core visit after the first pass has two independent inputs. The previous loop's residual bank plus its output form a two-state, four-query message mix. The present pass's residual blocks and current stream form a two-, three- or four-state mix with one sliding or three full queries. The controller needs both. The paired kernels put the request index in blockIdx.z so it never differs inside one block. The ordinary partial reduction, 60 FP32 totals per chunk, state-ordered denominator and BF16 rounding remain the same for each request.

## Review

From this directory run the following with a checkout containing 897e956dfb39aa746932b33f602dbe876ecdab43 and the proposed code at HEAD.

```sh
python3 verify.py > fresh.csv
cmp fresh.csv cells.csv
python3 summary.py
python3 check.py /path/to/checkout
```

The verification script checks the kit digests, pinned source revision, every layer/width/arm and sample index, successful checks and positive finite timings. check.py compares the exact old and new launcher and CUDA sections, the borrowed-arena implementation and core tensor headers, then checks the SASS report. To generate another instruction report from the two sets of full operations object files under the same compiler and flags, run

```sh
python3 dual_sass.py 86 old86.obj new86.obj 89 old89.obj new89.obj 120a old120.obj new120.obj > local.csv
```

The final table ready_sass.csv is from CUDA 13.4.59 on Windows. The 86 and 89 objects use relocatable device code, the 120a build whole program and line info. The full-unit comparison covers 62 parent symbols plus three new entries. No CUDA runtime support symbols are counted.

## GPU runs

Extract into an empty working directory per run. Use SM 86 for Ampere or 89 for Ada with CUDA 12.8.93. Use 120a with CUDA 13.4.59 for Blackwell. A compiler overlay appears in the run log on 120a. The image's base version is recorded separately. Select a board with more than 16 SMs for the pilot and more than eight for the confirmation, to keep single-query cases below their separate one-block token threshold.

```sh
sm=89
for setup in 'dual 7 66541' 'dcheck 9 66631' 'dfinal 9 66891'
do
    set -- $setup
    mkdir "$1" && tar -xzf "kits/$1.tgz" -C "$1" || exit 1
    (cd "$1" && bash run.sh "$sm" "$2" "$3" > run.csv 2> test.log) || exit 1
done
```

The public range script checks SHA-256 and exact sizes for ten FP32 query tensors from unsloth Inkling-2-Mini UD-IQ3_XXS, revision 8078d149286eec7193795413b9e0643da6d11fa1. The H2304 inputs use these weights and simulated BF16 states. Shorter widths use generated query weights as well. The signed-zero edge checks also replace the real query vectors. No weights are bundled.

## RDC link and final replay

dcheck passed an isolated compile and device link. The full application link on Ada assigned static shared memory from unrelated entry points to functions whose forced-inline helpers declared shared storage. This exceeded the 48 KiB static limit. dfinal moves all shared declarations to the kernels and passes their addresses to the inlined bodies. The checks repeat the same grid on a fresh seed. The two tables dual_sass.csv and ready_sass.csv describe the intermediate and final builds. check.py checks the final sources and table. The original symbols retain identical code in both builds. A single added symbol, depth_pair_sums_kernel with four queries, changed on SM120a.

## Arms and measurements

- A is shipping behavior after #2498. In the pilot it uses the four original kernels with their exact live-state and query buckets. In dcheck and dfinal it invokes the parent launcher twice.
- T implements the earlier, unshipped exact-state-count control. R issues both independent sums first and keeps four launches. V uses a single four-state output implementation in the two-grid design.
- P is the proposal. In dcheck and dfinal the actual try function runs with a borrowed arena sized to two scratch regions. The harness checks the arena peak and rewind, the grid dimensions and both kernel identities. F runs the two separate calls from the new branch.
- Pilot timings cover T1, 3, 4, 8, 16 and 32. The confirmed dispatch covers T1â€“16 and one to nine complete 256-channel chunks. The T32 pilot is outside the proposed selection. The parent token shortcut stays ahead of the pair when it is eligible.
- In the complete T1â€“16 series, layers 6, 10, 11, 16 and 17 represent the five state/query combinations. The pilot used 7 and 13 for the two common sliding cases. Each pair includes a message mix and an attention mix. The independent layer counts per repeated pass are 1, 5, 1, 4 and 1, giving 24 opportunities across two passes. summary.py uses this distribution only for the estimates labeled 24-pair. They are sums of observed isolated times. Model throughput was not measured.
- Both arms start with disjoint banks and produce full BF16 outputs and complete FP32 scratch totals. Poison patterns differ between parents and alternatives. A reference checks one token of each request against FP64 from its represented values. The test probes rounded negative zero. Rejection checks leave the arena untouched.

Each event observation averages two graph executions of 24 visits in dual and 12 in dcheck and dfinal. ABBA and BAAB order alternates by round. Each reported row holds median A time, median candidate time and the independent median of within-round speedup ratios. The comparison to the strongest prior alternative divides the lowest median time of A, T and R or F by P's median. V is a paired implementation from the same experiment and is reported as an ablation. All cells receive equal weight within each population.
