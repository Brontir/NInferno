# #2459 final scope after the CUDA 13.4 replay

Use the paired-byte decoder in complete eight-warp GateUp rounds, single
Up and four-warp Down. Keep the eight-warp Down decoder unchanged. A
short K=512 Down on this schedule is a stress case with four idle warps.
Eight of the ten losses on the second compiler came from its fragment
layout on Ada, with T1 losing all thirteen comparisons on both boards.
This change does not add a schedule or a symbol.

The [12.8 experiments](https://github.com/Brontir/NInferno/tree/5c37dbea6c972ba41ea64aa00ab60f4dfedcaf8a/review/cuda-b50-iq2s-pairs) and
[13.4 replay](https://github.com/Brontir/NInferno/tree/f52c88d2a653bf6ab3b0f7fa6a47f5dde4267e3f/review/cuda-b50-iq2s-134)
have the raw pairs, original domain, excluded samples and controls.
The input CSVs here are exactly the cell lists from those revisions.
Run `python -B verify.py > rebuilt.csv` for the final domain.
These are the existing timing cells selected after the experiment,
with the fallback verified by code identity. No new timing claim.

| Linux CUDA | Active | Faster | At least 5% | Geomean | Minimum |
|---|---:|---:|---:|---:|---:|
| 12.8.93 | 540 | 539 | 362 | 1.06914× | 0.99471× |
| 13.4.59 | 540 | 538 | 352 | 1.06424× | 0.99563× |

### Patches and machine code

[Download the patches](patches.tgz). Use standalone.patch on e7ff9926d.
To combine with #2445, use iq2-w-2442-with-proposal.patch on the same base
and then after-2445.patch. Both produce the identical IQ2_S header.
For an integration that already contains the first #2459 revision,
down4.patch is only the latest delta. Choose one of these paths.

On CUDA 13.4.59 for Windows we compared grouped device code in the three
production translation units before and after the delta. Build both with
the same flags, native 75, 86 and 89 with RDC, 120a without. Run
`python compare.py 89 f old.obj new.obj` and substitute p for plain and xs
for IQ2_XS. The CSVs named audit-ARCH combine those three results.
On 75 all 149 grouped symbols are identical. On each other target
exactly four symbols change, the direct and relocated eight-warp Down in
each layout. The IQ2_XS path did not change. On 89 and 120a the supplied
tARCH files from the original audit also match every retained IQ2_S
body against the reference or the measured candidate. Compared with
the first revision the grouped code grows 3,840 bytes on 86 and 89,
3,456 on 120a. No full CTest or served run is implied.
