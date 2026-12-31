## QSA merge for short calls with more than 32 splits

Following the signed maximum question in #2433 and #2434, replacing five shuffles with a signed order key and REDUX gave **1.0087×** in 180 merge measurements and **1.0009×** for producer plus merge. None of the 180 merge cases reached 5%. I left the maximum alone.

The expensive part that can overlap is the second pass over denominator terms. Each thread already visits every split to read its own numerator column. Add the denominator product on that pass as well. Each sum keeps its original order, including empty splits. Keep the wide merge and the short kernel for capacities ≤32. The additional short specialization is selected only at widths ≤8 with capacity >32. Inside it, the two passes only combine if the **live** split count exceeds 32. The invariant 16-split grid keeps its existing path.

### Final comparison against current dispatch

The data below uses the unchanged BF16 sparse producer and the candidate merge on generated paged K/V, positions, gates and top-512 bitmaps for 16 and 24 heads. A and B have identical split ranges, partials and launch geometry. Linux CUDA 12.8.93, non-RDC, 13 paired randomized forward/reverse rounds. Times in µs are geometric means of cell medians. Ratios use the median paired ratio per cell. The two-kernel column measures the BF16 producer and merge, excluding selection, KV append and host work.

| GPU | Cells >32 | Merge A → B | Merge ratio | Producer + merge A → B | Ratio |
|---|---:|---:|---:|---:|---:|
| 3060 | 21 | 5.638 → 5.361 | 1.0517× | 44.592 → 44.326 | 1.0059× |
| 3090 | 37 | 6.712 → 6.336 | 1.0592× | 40.099 → 39.677 | 1.0107× |
| 4090 | 37 | 3.889 → 3.655 | 1.0639× | 18.087 → 17.840 | 1.0138× |
| 5070 Ti | 37 | 8.081 → 7.553 | 1.0697× | 48.058 → 47.401 | 1.0136× |
| 5090 | 41 | 4.102 → 3.856 | 1.0638× | 17.445 → 17.157 | 1.0166× |
| All | 173 | 5.414 → 5.095 | **1.0626×** | 29.237 → 28.864 | **1.0128×** |

- 173/173 long-list medians improved for both measurements. 135/173 reached ≥5% for the merge. The smallest merge gain was 1.28%. No two-kernel cell gained 5%.
- 217 control cells with ≤32 splits gave 1.0005× for the merge, 0.9998× for both. The worst merge ratio was 0.9794×, with 75 medians below parity. In the first confirmation a shared implementation lost up to 13% in this group. Limiting the new code to the short, high-capacity variant and retesting with a fresh seed removed this large loss.
- One more short kernel instantiation. No extra launch or scratch and no change to dispatch by card name. No extrapolation to served throughput. The same merge can be called for FP8 caches, but only the BF16 producer was timed. One range-count experiment stopped on an invalid BF16 value on 3060. It is archived as a failed run and excluded in full. An explicit synchronization after initializing allocations fixed the replay. The precise cause of that failed run is unproven.

### Checks

470 final full-output BF16 byte comparisons with guards, including empty unions, padding, invariant grouping, 32/33 splits, batches up to eight and shuffled pages. The compared merge functions are extracted from the source with the B symbols renamed. Added BF16 and FP8 boundary cases to the repository test. The changed translation unit and test compiled for sm_75/86/89/120a on Windows CUDA 13.4.59. The complete linked GPU test suite has not run.

## Reproduce

From the evidence directory use Python 3.10+ and coreutils.

```sh
sha256sum --quiet -c SHA256SUMS
python3 verify.py > rebuilt.csv
cmp cells.csv rebuilt.csv
# Also compare the candidate merge function to a checkout of the PR.
python3 verify.py /path/to/checkout > checked.csv
cmp checked.csv rebuilt.csv
mkdir reproduce
tar xzf kits/final.tgz -C reproduce
(cd reproduce && bash run.sh 89 13 35047 >run.csv 2>test.log)
```

The last step needs Linux with a CUDA development environment and g++. Use 86 on RTX 30, 89 on RTX 40, and 120a on RTX 50. No model download. The header in each kit contains the original producer and merge from 7764028b4 and separate merge alternatives. The test drives those kernels at the BF16 geometries of the stock launcher. It sets the dynamic shared memory attribute, uses allocated arrays and derives the split limit from the device and requested shape. The driver reseeds each case, poisons unused partials, checks output guards and compares complete BF16 bytes. It times both an isolated merge of the same partials and repeated producer + merge graphs. A graph batches 48 or 10 calls respectively. No hardware counters were collected.

### What was tested

All phases use A as stock. Full=0 means merge alone, full=1 both. Styles 0,1,2,3 are highly shared, shifted by 512, shifted by 38 without gate, and invariant one-row groups. Styles 4 and 5 exercise padding and empty masks outside the timings. The masks simulate sparse selections with a tail. Scores, page contents, query vectors, gates and routing are generated. All sequences of a timed cell share its shape and union size.

| Phase | Samples | Seed | Builds and arms |
|---|---:|---:|---|
| signed | 9 | 16633 | RDC. B signed REDUX, C interleaved sums, D arithmetic tail trim |
| ranges | 9 | 17719 | RDC. B interleaves, C counts live ranges at the barrier, D combines them, E/F unroll D by four/sixteen |
| fenced | 9 | 17719 | Same arms with synchronization before launching and additional diagnostics |
| conditional | 9 | 28911 | Non-RDC. B interleaves above 32, C/D add counts at the maximum or weight barrier, E rounds the count, F changes the short unroll |
| shortlist | 13 | 35025 | Non-RDC. B uses the conditional loop for all merge variants |
| final | 13 | 35047 | Non-RDC. B uses it on the short high-capacity variant only |

A fresh timing only compares against the A arm on the same board in the same phase. Absolute times between different rentals can differ substantially. Inspect the failed ranges run separately in samples/ranges/RTX_3060. The final rows include controls below the threshold.
