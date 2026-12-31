# CUDA 13.4 replay of #2459

The same holdout harness as the [first series](https://github.com/Brontir/NInferno/tree/5c37dbea6c972ba41ea64aa00ab60f4dfedcaf8a/review/cuda-b50-iq2s-pairs) with new inputs and CUDA 13.4.59.
Measure the IQ2_S BF16 step tile against the same production decoder.
The candidate is forced for the experiment even on Gemma. Exclude bank g4 from
the proposed domain because the shipping change keeps the original GateUp for
a partial eight-warp round. The standalone Up uses gate rows. Input activations
and top-eight assignments are generated. No full model or server run.

For each device unpack kits/hold.tgz into a clean directory, use Python 3 and
an NVIDIA driver supporting CUDA 13. The installer uses a private directory
with the five NVIDIA wheels pinned by URL and SHA-256. The base image's
compiler in version.log does not build the experiment. See test.log for
the actual compiler and the seven verified checkpoint tensor digests.

```sh
bash new.sh 86 13 59641 >run.csv 2>test.log
```

Use 89 on Ada, 120a on SM120. Each timing cell is the median of 13 mirrored
ABBA/BAAB pairs. Microseconds are separate medians for the two arms. The
geometric means are unweighted. From this directory run
`python -B verify.py > rebuilt.csv` and compare against [cells.csv](cells.csv).
The verifier checks all expected shapes and sample IDs, output checks,
compiler version, distributions, and input hashes. The original matrix and
ablations remain available in the first series.

### Combining #2445 with #2459

[Integration archive](integration.tgz) contains two source patches against
e7ff9926d2dc953d8dc74d63ad4d5d0d086f2f38. Apply iq2-w-2442-with-proposal.patch
first to get the #2445 adaptation to #2442, then after-2445.patch for #2459.
This avoids repeating the dependent Schedule hunk. The resulting IQ2_S header
matches #2459 byte for byte. Tested patch application locally. A combined
served build was not run.
