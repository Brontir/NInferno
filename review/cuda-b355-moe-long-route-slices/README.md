# Build long MoE route maps from 64 disjoint slices

Use a clean checkout of NInferno at **5860d1f0203847c7fbde28cd0f57d7e5bf802da5** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash serial/build.sh "$sm" "$repo" 7 54407 > repeated-serial.csv
bash jobs/build.sh "$sm" "$repo" 7 54101 > repeated-jobs.csv
bash resident/build.sh "$sm" "$repo" 7 21103 > repeated-resident.csv
bash tails/build.sh "$sm" "$repo" 9 61601 > repeated-tails.csv
bash screen/build.sh "$sm" "$repo" 7 71597 > repeated-screen.csv
bash confirm/build.sh "$sm" "$repo" 9 27193 > repeated-confirm.csv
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

One invocation builds both route maps, the expert job list,
job total and zero tickets. K is the top-k count, rows the
token count. Labels encode expert count E, job width w and
distribution d. Profile 0 selects different experts uniformly.
Profile 1 picks the same K IDs and resets 513 tickets. Profile
2 draws from a pool of four times K. The CPU buckets every
token into expert lists in assignment order, constructs its
own runs and verifies all integer outputs, untouched job
capacity, guard bytes and the ticket reset.

A and R repeat the existing windowed plan. Early serial, jobs
and resident sweeps include W, the earlier vote-window
candidate where eligible, stock otherwise. That proposal
ends at 32768 assignments. All retained calls have at least
131072 and go through the same stock windowed dispatcher in
the measured tree and in the combined pending proposals.
The early sweeps use eight planner calls per graph. Tails,
screen and confirm use four.

- serial stores local prefixes but publishes jobs in a
  per-expert loop. B and D use 1024- and 2048-ID spans.
- jobs assigns the first slot of each job as its writer.
  B uses a smaller span at ≤65536. D uses 2048 throughout.
- resident extends B to 524288 IDs. D tries a balanced
  partition up to 64 blocks.
- tails is the full-width test of B. The last CTA can take
  nearly two spans. Register spilling motivated another split.
- screen balances exactly 64 segments. D also packs a rank
  and ID into one register. B keeps them separate.
- confirm rechecks B, drops the now unused prefix parameter,
  adds E384 and checks more uneven boundaries. The event
  comparison includes all three new kernels. Routing scores
  and expert matrix multiplication are outside the timer.
