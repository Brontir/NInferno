# Assemble Gemma 4 A16 down fragments in registers

Use a clean checkout of NInferno at **016320005cffdffbe23c87a0277f0f85c59404f3** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 5 74017 > repeated-screen.csv
bash direct/build.sh "$sm" "$repo" 5 79583 > repeated-direct.csv
bash convert/build.sh "$sm" "$repo" 5 46337 > repeated-convert.csv
bash boundary/build.sh "$sm" "$repo" 9 92783 > repeated-boundary.csv
bash guard/build.sh "$sm" "$repo" 9 46511 > repeated-guard.csv
bash confirm/build.sh "$sm" "$repo" 11 10913 > repeated-confirm.csv
python3 report.py
```

Choose the architecture matching the GPU, 86, 89 or 120a.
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
timings use generated BF16 data. These are isolated kernel timings.

Two launches per graph. Rows counts tokens. The suffix on gate
or down is the expert pool. Each token samples eight distinct
experts from that pool, which is itself shuffled across the 128
experts. Group by expert with the production 64-column job size,
the 16/32/64 column specializations and max_route_jobs grid
bound. Generate actual-sized NVFP4 planes with random E2M1 nibbles,
E4M3 scales in {1/8, 1/4, 1/2}, per-expert divisors in {1,2,4,8}
and repeated dense BF16 inputs. These are isolated projection
measurements. The down input is generated independently. Selection,
packing, final reduction and end-to-end effects are outside the test.

A and R are stock. Boundary tests changed all down tiles and
short gate/up. The guard test restored the 16-column down tile.
Confirmation D includes the final edit, with stock gate/up and
the entire 16-column down specialization unchanged.
B and D in the first two screens have two and three stages. V in
the direct-store screen uses four stages at widths through 32 and
three thereafter. In the conversion screen B/D use a byte permutation
to construct BF16 pairs with two/three stages, V multiplies in
half2 with three stages. All schedules require unchanged BF16
output bytes and both guard regions on every shape. The independent
CPU check uses a single nonzero value of 1/4 at a different K index
per activation row. Decode that nibble and scale from their offsets
and apply the divisor, plus the double precision tanh expression
for gate/up. Compare to the stored output at 0.4% plus 1e-7 absolute
error. Test T=1,16,19,33,65 with pools of 8 and 128 experts.

Run `python3 fragment-proof.py` for the CPU enumeration of finite E2M1 and E4M3
pairs, weight fragment indexing, output coverage and static storage requirements.
See `rejected.md` for the gate/up and narrow down negative results.
`fixed-widths.csv` lists the full-pool down medians on selected widths.
