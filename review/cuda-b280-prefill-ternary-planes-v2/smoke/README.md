# Embedding cross-check after moving the ternary kernel

A separate revision check used master e438689e3 and seed 16547 with eleven pairs per cell on
RTX 3060, RTX 3080, RTX 4060 Ti, RTX 5080, RTX 5090. Each GPU passed all 407 cases twice, once
against clean master and once against the same staged combination of other embedding proposals
with and without this patch. Isolated measured 19.922 to 7.222 us, 2.742x strict across 1060
primary cells (4 slower, minimum 0.980x). TQ1 was 4.443x and TQ2 1.314x. Combined measured
19.958 to 7.233 us, 2.742x strict across 1060 primary cells (7 slower, minimum 0.930x). TQ1
was 4.430x and TQ2 1.320x. The two comparisons share the same kernel and inputs. They are
separate from the primary table.

Isolated is the dispatcher from e438689e3 with and without the ternary patch.
Combined holds the review-time integration snapshot of the other embedding proposals
fixed. The combined comparison checks ternary inputs only. It does not time the
other codecs. Both dispatchers retain their full host branching. The harness limits
the packed template fold to the two codecs under test, matching the original bench.

The snapshot includes the launcher fragments in kernels.cuh, with namespaces
separated, the CUDA kernel from the new header inlined verbatim and the same
nonblocking test stream as before. The host wrappers for shape validation are
outside these measurements. The replay script checks the hashes of the extracted
sources and obtains every other header directly from the master commit. The input
tree and the repository checkout are left untouched.

    python3 replay.py /path/to/checkout 89 > smoke.csv
    python3 ../summarize.py isolated.csv > check.csv
    diff -u isolated-summary.csv check.csv
    python3 ../summarize.py combined.csv > check.csv
    diff -u combined-summary.csv check.csv

The case encoding, CPU oracle, graph repetition and statistics are identical to the
parent report. Raw data and by-codec summaries for the two comparisons are separate.

### Isolated

| GPU | CUDA | Stock us | Proposed us | Paired | Strict | >=1.05x | <1x | Floor |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 12.8.93 | 71.018 | 19.945 | 3.561x | 3.555x | 212/212 | 0 | 1.295x |
| RTX 3080 | 12.8.93 | 20.379 | 8.084 | 2.521x | 2.511x | 208/212 | 0 | 1.002x |
| RTX 4060 Ti | 12.8.93 | 26.578 | 7.502 | 3.546x | 3.532x | 212/212 | 0 | 1.520x |
| RTX 5080 | 12.8.93 | 11.209 | 4.347 | 2.582x | 2.556x | 208/212 | 0 | 1.000x |
| RTX 5090 | 12.8.93 | 7.279 | 3.736 | 1.948x | 1.925x | 183/212 | 4 | 0.980x |
| Pooled | - | 19.922 | 7.222 | 2.760x | 2.742x | 1023/1060 | 4 | 0.980x |

Isolated measured 19.922 to 7.222 us, 2.742x strict across 1060 primary cells (4 slower,
minimum 0.980x). TQ1 was 4.443x and TQ2 1.314x. Controls were short 1.001x paired, transition
1.000x paired, offset 1.000x paired.

### Combined

| GPU | CUDA | Stock us | Proposed us | Paired | Strict | >=1.05x | <1x | Floor |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 12.8.93 | 71.026 | 19.961 | 3.560x | 3.553x | 212/212 | 0 | 1.297x |
| RTX 3080 | 12.8.93 | 20.495 | 8.108 | 2.529x | 2.517x | 208/212 | 0 | 1.003x |
| RTX 4060 Ti | 12.8.93 | 26.464 | 7.438 | 3.560x | 3.547x | 212/212 | 0 | 1.543x |
| RTX 5080 | 12.8.93 | 11.233 | 4.368 | 2.572x | 2.546x | 211/212 | 0 | 1.012x |
| RTX 5090 | 12.8.93 | 7.317 | 3.766 | 1.946x | 1.919x | 190/212 | 7 | 0.930x |
| Pooled | - | 19.958 | 7.233 | 2.761x | 2.742x | 1033/1060 | 7 | 0.930x |

Combined measured 19.958 to 7.233 us, 2.742x strict across 1060 primary cells (7 slower,
minimum 0.930x). TQ1 was 4.430x and TQ2 1.320x. Controls were short 1.000x paired, transition
1.001x paired, offset 0.999x paired.
