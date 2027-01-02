# Form ordered file-backed MoE requests from compact counters

Use a clean checkout of NInferno at **5860d1f0203847c7fbde28cd0f57d7e5bf802da5** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash bitmap/build.sh "$sm" "$repo" 7 89221 > repeated-bitmap.csv
bash bitmap_live/build.sh "$sm" "$repo" 7 23677 > repeated-bitmap_live.csv
bash ordered/build.sh "$sm" "$repo" 11 73141 > repeated-ordered.csv
bash ordered_live/build.sh "$sm" "$repo" 9 54221 > repeated-ordered_live.csv
bash screen/build.sh "$sm" "$repo" 7 21103 > repeated-screen.csv
bash live/build.sh "$sm" "$repo" 11 57761 > repeated-live.csv
bash confirm/build.sh "$sm" "$repo" 11 37367 > repeated-confirm.csv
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

Setup and interpretation

The mapped mailbox receives real device writes. An independent CPU
histogram stable-sorts the expected missing expert IDs. Check every
request, index, mapped source address, staging destination, table
entry, counters, guards, all-held lists, sequence rollover and
progressive and done-only protocol selection. K is expert count.
Rows is the assignment count. Metadata labels give plane count p,
distribution s (0 uniform, 1 frequent hot picks, 3 same active
set), unused job-width field w and hit probability h in percent.
A and R repeat the existing planner. Each graph in the planner
tests runs eight calls, with mapped request publication and no
active responder. The isolated test has no host reads in flight.

- bitmap, ordered and their live controls are a rejected strategy.
  They changed copy order to ascending ID when every miss fits.
  The first attempt at the bitmap test incorrectly expected two
  parts just above 256 KiB. It stopped before collecting times.
  The harness was corrected to use the two-range boundary at
  512 KiB. The bitmap and screen sweeps test B/D/V at 16/32/64
  blocks. D is 32 blocks in all other folders.
- screen and confirm retain the exact frequency and ID order.
  The 32-block counter design is the code in the patch.
- Live tests use the project ExpertFetch implementation with
  four readers and the actual GPU fetch/copy kernel. Standalone
  adapters replace the file wrapper with buffered pread on a
  generated temporary file and allocate mapped pinned buffers
  through the CUDA runtime. The file is warm, split into two
  pieces within one file descriptor. No cold disk throughput
  or model throughput claim. One graph is one completed call.
  Check all copied bytes, slot padding, mapped table addresses,
  the ordered mailbox, guards and total transferred bytes.
  Each slot label gives byte size and mode m (0 all missed,
  1 two of three resident, 2 partial route to one quarter
  of the pool). In ordered_live, ordered-prefixed rows with Q
  replay identical valid plans, only varying sequence order.
  A/R replay by priority, Q replays ascending ID. The live
  folder for the accepted version keeps priority in every arm.

