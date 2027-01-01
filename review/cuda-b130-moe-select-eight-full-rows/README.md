Run python3 verify.py here to validate the archived data and reproduce cells.csv.
Extract replay.tgz and copy kits/ beside its contents for the original file layout. The following
instructions refer to the extracted files.

# Full standalone MoE rows with eight picks

The candidate and test patches are relative to a441c49ca. The replay contains source, original predictions, unfiltered timing rows and filtered compiler and test logs. There are no model weights, executables or external downloads. The timing covers one standalone selection kernel. It excludes expert logits, planning, other expert stages and host code. Generated logits are not traces from a serving session.

## Replay

From the extracted archive

```sh
sha256sum --quiet -c files.sha256
python3 verify.py > replay.csv
cmp replay.csv cells.csv
mkdir full58 && tar -xzf kits/full58.tgz -C full58
cd full58
bash run.sh 86 12 58631 > run.csv 2> test.log
```

Use 89 on Ada or 120a on Blackwell. The launchers build with Linux CUDA 12.8.93 on SM86 and SM89 with relocatable device code and CUDA 13.4.59 on SM120a in whole-program mode. Extract each kit in a separate empty directory. For the earlier `rank58` screen use 8 samples and seed 58573. For the shape comparison `shape58` use 8 samples and seed 58591.

Each sample launches one graph per arm in a shuffled order and then the reverse. Graphs contain eight copies of their kernel. The four durations in each row are in microseconds per call. The paired statistic is median(A/P) using the mean of the two visits for each. The strict ratio is the smaller of the paired statistic and min(median(R), median(B)) / median(P), counting both current controls. The prototype column includes the non-shipping arms in the minimum. The rows of `tables.txt` give arm, GPU, width, profile or T, count, A and candidate means in μs, geometric mean paired, strict and prototype ratios, worst strict ratio, count at or above 1.05× and count below 1.0×. The individual rows in `cells.csv` include all comparable candidates, not just the chosen one. The final rows of `tables.txt` list GPU, E, T, profile, median before and after, control and strict ratio for losses and the T4096 E256 plain profile.

## Reach and numerical checks

At T>16, the standalone selector in moe.cpp is reached before launch_plan. The SIMT router stops at eight tokens and the fused plan stops at 16. The externally routed sequence can call launch_select earlier on its own tiles. Eight picks from 256 experts include the ordinary Qwen4 35B and Qwen3.6 35B MoE geometry. A separate 128-expert shape covers e.g. Inkling 2 Mini with sigmoid and selection bias. The synthetic scaled sigmoid profile also exercises an optional expert multiplier. This change assumes neither model identity nor a specific score distribution.

Every test compares every ID, weight and guard against the current selector. The final kit checks the actual captured kernel symbol and block size. Besides 96 timed cells on each card, six special-input rows check the new branch, including ties, nonfinite data, signed zero, sigmoid with no bias and biased softmax. Another 18 rows check the neighboring old branches at other fan-ins, partial E and short T. The in-tree test adds unscaled softmax and checks against a CPU stable ranking.

| Timed profile | Input |
|--|--|
| 0 | Standard normal logits with plain softmax |
| 1 | BF16-rounded logits, unnormalized selected softmax probabilities and expert scale |
| 2 | Sigmoid, selection bias, routed multiplier and expert scale |
| 3 | Wide tied integer logits with plain softmax |

## Comparisons

The first screen used exact high-key windows and certified rank prefixes. Its best candidate V gave only 1.047× and a 0.821× minimum. A second screen retained scoring and the original winner network. Fixing both constants, arm F, gave 1.190×, increasing to 1.216× with 128 threads, H. The final release keeps that shape and also specializes plain softmax. See the proposal in each kit for the full arm map.

In `full58`, A/R are the current select_kernel and repeat, B the wider 16-value selector, H the new shape without the plain specialization, O an unpublished variant gathering scales after selection, P the candidate including the production host launcher. The ratio for P against the strongest experimental arm is 1.035× overall. O can be faster on optional-scale profiles, by about 2–3% on average. Its extra changes to the common scoring code are outside this patch.

All 480 release cells are included. Five cards passed all bitwise comparisons and all 600 dispatch checks. The geometric mean is 1.314× over the stronger current control, minimum 0.929×. At E256 every case exceeded 1.11×. The two slower cases were E128 T17 on a 4070 Ti, profiles 1 and 3. In the first of those cells the baseline changed from about 2.2 μs to over 5 μs during the timing pass. The original measurements are retained. The separate repeat uses the same kit, seed 58631 and sample count on an independent 4070 Ti run. Neither its rows nor its summary are counted in the main totals. Inside `repeat`, run `python3 verify.py > fresh.csv` and compare against `cells.csv` there. Its P arm reached 1.3739× overall (minimum 1.1316×), with E128 T17 profiles 1 and 3 at 1.2273× and 1.3502× respectively.
