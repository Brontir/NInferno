# RTX 3090 addendum for #2444

Identical release kit, SHA256 1b276a2aa11be7065153198381981aa527b5168b6193b08291f53a80f5bfa04f. Part 1 only, 24/4 and 16/2. Reproduce in this directory.

```sh
python3 verify.py >recomputed.csv
diff -u cells.csv recomputed.csv
python3 analysis.py
mkdir rerun
tar -xzf kits/release.tgz -C rerun
(cd rerun && KIT_PART=1 bash run.sh 86 9 91337 >run.csv 2>test.log)
```

A is #2437 at 6a3f5211a. B overlays #2434 on it. C is #2444. F and K are FP8 and K8V4. Graph replay includes merge. Report ratios as medians over nine randomized forward/reverse pairs and geometric means across cells. Stronger control uses min(A,B) per pair.

| Prompt | Timed | A to C (us) | vs A | vs stronger | min vs stronger |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP8 | 48 | 506.55 to 387.39 | 1.3083x | 1.2826x | 1.05084x |
| K8V4 | 48 | 549.39 to 436.99 | 1.2557x | 1.2544x | 1.08950x |

All 232 full-output, scratch and guard comparisons match. All numeric checks pass including 4,294,967,296 float patterns. Kernel-stage tests use generated input data.
