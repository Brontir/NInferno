# Mark long prestaged prompt routes across 32 blocks

Use a clean checkout of NInferno at **5860d1f0203847c7fbde28cd0f57d7e5bf802da5** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash rounds/build.sh "$sm" "$repo" 7 43931 > repeated-rounds.csv
bash once/build.sh "$sm" "$repo" 7 72529 > repeated-once.csv
bash tails/build.sh "$sm" "$repo" 11 47593 > repeated-tails.csv
bash screen/build.sh "$sm" "$repo" 7 21613 > repeated-screen.csv
bash confirm/build.sh "$sm" "$repo" 11 82613 > repeated-confirm.csv
python3 report.py
```

Choose the architecture matching the GPU, 75, 86, 89 or 120a.
The report script recomputes cells.csv in each folder from raw/*.csv. The reproduction
commands write separate files and leave the archived data unchanged. The screen and
confirmation used different seeds. checks.json records CUDA version and last check per
successful recording. Every measured regression is included in the exported cells.

Each sample compares two CUDA graphs in ABBA or BAAB order. The sample time of
each side is the mean of its two event times per launch. The paired speedup is
the median of the per-sample ratios. The absolute comparison divides the fastest
control median by the candidate median. Controls include the pooled stock side
and an independent identical repeat R. The strict ratio takes the lower of the
paired and absolute ratios. The table gives geometric means over shapes. All
timings use generated integer metadata. These are isolated kernel timings.

The CPU independently determines active experts and the correct
original, cached or prestaged address for every active plane. Check
the output tables including inactive experts, zero copy count,
statistics, input buffers, header padding and exterior guards.
In grid variants the plan body is scratch until publication.

K is the expert count and rows the number of assignments.
Labels encode use with the plane count, hit probability h and
shape s. Profile 0 draws eight distinct IDs uniformly per token.
Profile 1 repeatedly uses the same eight. Profile 2 uses half
the experts. Profile 3 reaches the final expert only in the
last assignment. Profiles 4 and 5 keep three or seven common
picks per token and spread the rest among the remaining experts.
Each graph contains eight consume calls over the same read-only
metadata, accumulating counters. A and R repeat master.

- rounds checks for complete coverage repeatedly. B marks directly,
  D votes and V replicates marks.
- once checks after 8/16/32 rounds (B, D and V).
- tails compares one check (V) and a vectorized tail (D).
- screen tries 32/64/128 marking blocks (B, D and X). Here W is
  the earlier check. The strict ratio in that folder also takes
  the per-cell minimum over W, providing an oracle comparison.
- confirm compares B against stock on every shape. F uses 16 blocks.
  E repeats the single test as a standalone experimental alternative.
  The timer includes both launches for B and F.

The initial table and slot map are supplied. Prestaging DMA, the
router and downstream expert GEMMs are outside the timer.
