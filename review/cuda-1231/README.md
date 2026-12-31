# CUDA kernel review data · 31 December 2026

This directory accompanies the PR conversations in Brontir/NInferno. It is a review snapshot on a separate branch. Keep these captures out of product merges. The numbers are isolated operation timings on generated inputs. Kernel speedups do not establish throughput gains for a served model.

| Review | Measured code | Table and scope |
|---|---|---|
| [#2374](https://github.com/Brontir/NInferno/pull/2374) | `eb71908b3` | [FP8 KV](analysis/fp682-ratios.csv) · 684 active calls ≥1.05× against the stronger control, GM 1.1071×. 86 fallback calls, GM 1.0007× vs stock. |
| [#2375](https://github.com/Brontir/NInferno/pull/2375) | `c92c2f09c` | [Expert placement](analysis/paired.csv) · 168/168 at 32 or 64 assignments ≥1.05×, GM 1.3925×. See also [edge cases](analysis/edges.csv). |
| [#2379](https://github.com/Brontir/NInferno/pull/2379) | `656a72f8f` on #2375 | [Slot ranking](analysis/slot_pairs.csv) · phase verify, arm V, mode 0. GM 1.6730× at 256–1001 slots, 165/165 ≥1.05×. At 1–255 slots 35/150 slower, worst 0.9510×. |
| [#2377](https://github.com/Brontir/NInferno/pull/2377) | `8eaa2ddd5` | BF16 Down at H=2048, T=9–16, serial. [3090](raw/pilot689/RTX_3090/hd/rank.csv) and [4090](raw/check692/RTX_4090/hd/rank.csv). No Q8 Down result here. |
| [#2378](https://github.com/Brontir/NInferno/pull/2378) | `f9c39b1f8` | Closed. BF16 Up [3090](raw/pilot689/RTX_3090/hc/rank.csv) and [4090](raw/pilot684/RTX_4090/hc/rank.csv). The [Q8 serving trace](https://github.com/Brontir/NInferno/pull/2378#issuecomment-8256465066) does not call this kernel. |
| [#2164](https://github.com/Brontir/NInferno/pull/2164) | `8887af5e8` | [Two-wave GDN](analysis/wavehold.csv) · 456 routed out of 1152, median 1.0961× vs faster stock/packed, 334 ≥1.05×, one 0.999745×. [318 public calls](analysis/wavepub.csv). |
| [#2380](https://github.com/Brontir/NInferno/pull/2380) | `a483f5a2f` | Merged. [Windows instruction comparison](checks/win718-sass.txt) against the explicit binary32 reference and [independent Linux comparison](https://github.com/Brontir/NInferno/pull/2380#issuecomment-8256529218). |

GM denotes the geometric mean across cases. Times in the tables are microseconds unless the column says otherwise. Measured speedup is baseline divided by candidate. The ratio of separately aggregated time columns can differ from an aggregate of per-case ratios. See the PR bodies for selection rules, dispatch limits and rejected variants.

## Verify from the repository root

Use a separate checkout at this evidence commit. Python 3.10+ and the standard library suffice for the CPU checks.

```sh
cd review/cuda-1231
python3 -B verify.py
python3 -B slot/audit_results.py
python3 -B stack.py > replay.csv
diff -u analysis/stack.csv replay.csv
python3 -B kits/pilot.py raw/pilot689 hd
python3 -B kits/pilot.py raw/check692 hd
python3 -B kits/pilot.py raw/pilot689 hc
python3 -B kits/pilot.py raw/pilot684 hc
python3 -B kits/rank-chain.py raw/check696
python3 -B kits/rank-chain.py raw/check692
```

[verify.py](verify.py) checks the SHA256 manifest, table aggregates, both 83-pair HC chains and the primary raw intervals via [recheck.py](recheck.py). The MoE check also compares the sorted multisets of primary ratios. [wave_report.py](wave_report.py) comes from the final GDN timing kit. [GitHub checks](checks/github.csv) refer to the product commits at submission. The host checks do not run the CUDA measurements.

## Expert offload

[Stack comparison](analysis/stack.csv) contains **all 525 graphs** of the independent confirmation. A is the upstream planner including #2358, B is #2375, V is #2375 plus #2379. Times are medians after averaging the two mirrored visits in each of 11 samples. Mode 0 is normal admission, 1 all hits, 2 oversubscription, 3 prefetch. Miss counts are totals across the calls in the graph. Use the same row for both changes. Multiplying the standalone speedups mixes workloads.

The [served A/B for #2375 alone](https://github.com/Brontir/NInferno/pull/2375#issuecomment-8256463975) found negligible effect. The planner graphs omit the transfer time. To check the stack, record actual slot count, assignments, misses per call, copy bytes and the fraction of time spent planning. A graph with 511 slots is weak evidence for a deployment with only 32. The 5090 at 17 slots and 8 assignments lost 4.522 to 4.752 µs. An early Turing multi-kernel screen also lost on full hits. Keep both the independent confirmation and the separate-process [all-hit test](raw/solo713/RTX_2070/solo/run.csv) in view.

## Scope of the captures

- [Raw measurements](raw/) are grouped by batch, GPU and operation. The return code accompanies usable captures. For integration harnesses, checks.txt retains the matching PASS or oracle output. Timings use synthetic activations and weights. Excluded runs include the misaligned Down baseline in pilot684/hd, a failed even-round heat run and incomplete launches. Device inventory, access, billing and unrelated system logs are excluded.
- FP8 compares arm 1 against the lower of flat arm 0, page arm 3 when valid, and two-warp scalar arm 2. Arm 4 is diagnostic. [Earlier matched replays](legacy/fp673-matched.csv) cover 15 comparable groups of 20 on Qwen3.8 27B. The whole-step difference stayed below 0.5%. The legacy directory holds earlier screen data on the prior base, with GPU labels substituted for machine names. No prompt text, model files or server traces.
- The [3090](raw/check696/RTX_3090/chain/data.csv) and [4090](raw/check692/RTX_4090/chain/data.csv) chains include stock, Down alone, Up alone and both. The 1.379× and 1.284× combined figures require both BF16 changes. They cannot be attributed to #2377 alone. The availability of that format is a separate constraint.
- GDN history runs from the [first screen](analysis/mx31-t.csv) through the [first comparison](analysis/mx31-packedhead.csv) and [deep grids](analysis/stress.csv). Use wavehold with selected=1 for the frozen check. For sigmoid B4 T3, Hq16/Hv32 full, on 4090 and 5090, the median is 1.0475× vs the better forced entry and 1.2836× vs engine dispatch. The former misses a 5% target. The integration harness does not include an upstream PDL projection.

## Replay a kit on a free GPU

Use Linux with nvcc and a compatible C++20 toolchain. Each [kit](kits/) is independent. Extract one per empty directory. The headers in the kits freeze the measured implementation. The sources are distributed under the project [license](../../LICENSE) and [notice](../../NOTICE). The example uses RTX 4090. Use 75 for Turing, 86 for RTX 3090, 89 for RTX 4090 and 120a for RTX 5090 where the kit admits that device. The submitted serial HC comparison is limited to 3090 and 4090.

```sh
work=$(mktemp -d)
tar -xzf kits/confirm.tgz -C "$work"
(cd "$work" && bash build.sh 89 && ./heatcheck 945763 11 >run.csv && python3 report.py run.csv)
```

| Raw run | Kit | Command after extraction |
|---|---|---|
| fp, oracle | fp682, oracle685 | `bash run.sh` for fp682, `bash run.sh 89` for oracle685 |
| heat, edge | heat, edge | `bash build.sh 89 && ./heatcheck 861053 11 >run.csv`. Pilot heat uses 493217 9. Edge uses 927114 7. |
| stage | stage_integration, stage_plus | `bash run.sh 89`. The latter includes 30 additional integration cases. |
| slots, compact, lean, confirm, confirm2 | same as run | As in the example with seed and sample pairs 807151 7, 798313 9, 101353 9, 945763 11, 517119 9 respectively. V means T in confirm and M in confirm2. In lean use the actual arm names B C M N R S T. |
| slotint, slotint2, solo | slot_int, slot_int2, solo | `bash run.sh 89` for integration. For solo on 2070 use `bash run.sh 75 >run.csv` then `python3 report.py run.csv`. |
| hc, hd, chain, hci | hc31, hd31, chain31, hci31 | `bash run.sh 89` in the individual kit. hci runs a scoped public invocation with FP64 checks. |
| mx, hold, stress, wavehold | mx31, mx31-packedhead, mx31-stress, mx31-wavehold | `bash build.sh 89 && ./mix-89 907623 24 >data.csv 2>data.log` for wavehold. Earlier seeds 31941, 879531, 547931 respectively, 24 turns. For the final kit run `python3 report.py 128 data.csv` on 4090. The number here is the SM count. |
| public, wavepub | mx31-public, mx31-wavepub | `bash run.sh 89 >public.csv 2>public.log` |

For the CPU rank checks compile [verify_rank.cpp](kits/verify_rank.cpp) or [slot_proof.cpp](slot/slot_proof.cpp) with a C++20 compiler and run the resulting executable. The integration builds and time trials are separate from the full engine CTest suite.
