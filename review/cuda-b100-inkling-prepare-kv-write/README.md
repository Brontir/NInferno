# Inkling 2 BF16 cache write review

Run these checks in this directory with Python 3 and a git checkout that contains the base #2541 and the new sources at HEAD.

```sh
python3 verify.py > fresh.csv
cmp fresh.csv cells.csv
python3 summary.py
python3 audit.py
python3 source.py /path/to/checkout
```

Use a fresh subdirectory per source archive. A public range fetch downloads only the small FP32 kernels and clip vectors. Each manifest pins the URL, revision, offsets, types and SHA-256 values for unsloth Inkling-2-Mini UD-IQ3_XXS. All activation, history and page map inputs are generated. No model file is included.

```sh
sm=89
for setup in 'append1 7 66041' 'append2 7 66119' 'append3 9 66213' 'append4 7 66321' 'append5 9 66449'
do
    set -- $setup
    mkdir "$1" && tar -xzf "kits/$1.tgz" -C "$1" || exit 1
    (cd "$1" && bash run.sh "$sm" "$2" "$3" > run.csv 2> test.log) || exit 1
done
```

For the sampled Ampere and Ada GPUs use 86 or 89 with CUDA 12.8.93, relocatable code. On Blackwell use 120a with CUDA 13.4.59, whole program and line info. The 120a log contains the overlaid compiler version. The host version log describes the base image. A single initial clock readout in the 5080 append2 run is physically implausible. No samples were dropped because of clock reporting. Compare adjacent measurements on one device.

## What is timed

The base at 13a59c9cea915de1329013d993ae3e7b5a88a052 includes the combined static sliding filter and preparation. The release pilot uses block 16 for sliding and block 17 for full layers. D is 128, relative width 16, Q heads 24 and K/V heads 8. Kind 0 times short sliding filtering, normalization, clipping and append. Kind 1 times ring preparation and append, kind 2 paged preparation and append. For ordinary preparation, input K/V are simulated after filtering. Excludes model execution, the separate filter, graph capture and all host allocations.

- append1 is a block 15 screen. I keeps K/V temporaries, D omits them. On the first Blackwell build a modified argument block led to 168 bytes of stack per thread and a large regression on the combined path.
- append2 repeats on block 20. F and P use grid-constant arguments, a compile-time sliding path and a known sequence index. F leaves the intermediate planes unstored and P retains them. N and Z exercise the corresponding null destinations and separate append. The proposal keeps both K/V planes available.
- append3 is the short-path confirmation on independent blocks. P enables the cache and Z omits it and retains the original separate append. A and Z issue the existing 128-thread BF16 column append, one block per column. Source checks cover the live implementation of both preparation paths, launchers, binding and the short append kernel. The harness directly invokes the append specialization after binding. It validates captured node counts, function pointers and geometry before timing. A null destination still incurs some instruction overhead on observer paths.
- append4 covers T129 through T2048 and uses the shipping 256-thread chunk append. Z is the initial behavior above the 128-column cutoff. Enabling P there is a separate counterfactual. Do not mix its numbers with append3.

- append5 tests the final implementation after the append4 null path cost was found. The ordinary null path now keeps the original parameter layout and machine code. A second entry handles ordinary appends with the same SASS as the append3 active arm. The three combined filter entries are unchanged from append3. All ten T129–2048 cases per GPU time A and Z only, using four independent visits. The active T1–128 cases use 12. The two timing populations are reported separately in the proposal.

All comparisons run on the same inputs. Equality checks include Q/R, the intermediate planes where retained, ring history and the entire cache. The CPU address check verifies untouched memory, reversed rows, wrapped rings and paged crossings. Masked three-sequence cases cover skipped writes in the short test and have no timings. Combined sliding cases add a floating-point reference for filtering. In append3 each GPU must pass 208 byte comparisons and 104 address checks.

The four event values in run.csv use alternating ABBA and BAAB order. Each graph contains independent visits, 16 in the screens, 12 for append3 and 4 for append4. Per-round base and candidate times average their two readings. The report uses median base, median candidate and median of paired ratios independently. Geometric means give each timing cell equal weight. No full-inference percentages follow from the graph timings.

## Translation unit check

kv_sass.csv compares the append3 stage and kv_sass2.csv compares the append5 release. Both use full CUDA objects for the entire Inkling 2 operations file, built under Windows with CUDA 13.4.59. Hashes cover instruction words incl. padding. To repeat with object files from the same compiler and flags for the parent and candidate, run

```sh
python3 kv_sass2.py 86 old86.obj new86.obj 89 old89.obj new89.obj 120a old120.obj new120.obj > local.csv
```

Check the changed entry names as well as total slots. Separate compiler builds may differ. The public parameter structure grew. Rebuild consumers including the model target before linking a hand-assembled capture test.
