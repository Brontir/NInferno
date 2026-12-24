# Disposition of the sparse MoE frontier (#616 step 3)

One answer of the MoE ops rests on a table of boards where something was measured, carried to other
boards by `board_distance`. The rule of this project is that a decision comes from the card's
published facts and the kernels' counted facts, and a measurement only verifies it. So the table
gets a disposition: **derived** from facts, or **declared** (a literal with its provenance, labelled
as such in every answer). This note records it and why. Sourcing a missing board fact can change its
answer under the existing rule; those changes are recorded below. A new derivation stays a proposal
until it is predicted and then verified. (A second table, the default R8 schedules of a board class,
`a8_default_route`, is gone: one schedule is within 3 % of the best everywhere, DECISIONS 136.)

## The mechanism (code)

`measured::table_answer` (`core/measured_boards.h`) is the one lookup of a measured value table by
board. It answers in the words the measured gates use (`measured::Disposition`,
`core/measured_disposition.h`, shared with `GateAnswer`):

- `Measured`: the board's facts are a table row's (distance 0, every quantity known). It does not say
  that this very SKU was run: an RTX 5090 D has the 5090's SMs, L2 and bandwidth and takes the 5090's
  row, though only the 5090 was measured.
- `Carried`: a row within `measured::kCarryDistance`, every compared quantity known. The reach (1.0)
  is a threshold placed between measurements, not a chip fact: it is meant to cover the variants
  and near neighbours (0.14 to 0.57), and the RTX 4090's R8 decode entries fail on the RTX 4080
  SUPER at 1.2. The farthest `Carried` row is the L20 at 0.91 from the RTX 4090, the nearest row out
  of reach the RTX PRO 5000 Blackwell at 1.043 from the RTX 5090.
- `Incomplete`: no row with every quantity known is within the distance, but the nearest row by plain
  distance is, with its L2 or bandwidth unknown on either side. The distance could then understate
  the difference, so the table's literal answers (as a bounded gate takes the unmeasured default for
  an Incomplete donor), and the label says the facts could not tell.
- `None`: no row is within the distance; the table's declared literal, no donor.

It selects the donor with `nearest_known_measured`, exactly as the lookups did before, so a
disposition cannot disagree with the value. Every row of the table knows its facts (the table
asserts `measured_boards_known`), so an unknown is the board's own: no row is complete for it, and
the answer is `Incomplete` or `None`. Only a table with an incomplete row could answer `Measured` or
`Carried` from a complete row while a nearer row is `Incomplete`.

- `sparse_moe_q4_groupwise_frontier_answer(Board)` (`ops/sparse_moe/prefill`): the first T of the
  grouped prefill route for Q4/Q5 and Q4/Q6 groupwise banks, with its disposition.
- `tests/ops/test_table_dispositions.cpp` checks it against the production lookup, checks sixteen rows against answers written by hand from the
  measurement comments and the published-facts distances (with their donor where known), checks a
  board at exactly the reach (`Carried`) and one with its bandwidth unknown (`Incomplete`), checks
  the counts below, and pins the disposition of every
  target SKU of `core/data/gpu_facts.json` (keyed by PCI id) in
  `tests/ops/table_dispositions/dispositions.txt` (host only; `--update` rewrites it from the code
  under test, so that file pins behaviour, it is not an independent expectation).

**What the counts below are over.** They are over the published-facts table: each SKU's board is
built from its `gpu_facts.json` row (`measured::table_board`), whose L2 is the row's `l2_mib`.
The 2026-11-13 L2 audit completes six formerly incomplete PCI rows (five SKUs): A10G and
GeForce RTX 3080 12GB, L40S, RTX PRO 6000 Blackwell Server Edition and the two RTX 5080 Laptop GPU
rows. The first four now answer `Carried` at distances 0.677 / 0.266 / 0.580 / 0.353 from their
respective donors, under the unchanged distance rule. This is transfer evidence, not a measurement
on those cards. The remaining target with unknown L2, GTX 1660 SUPER on TU106, has no donor and
answers `None`.

Counts over the 156 target SKUs (measured / carried / incomplete / none): 4 / 22 / 0 / 130.

## The sparse MoE Q4/Q5 groupwise frontier

**What it decides.** The first T from which a Q4/Q5 or Q4/Q6 groupwise MoE layer leaves the per-token
small-T kernels for the grouped prefill kernels in the speed profile: 47 on RTX 5090 and 4090, 17 on
the RTX 3090. (Under the prefill route profile the frontier is 17 anyway; the invariant profile
takes the prefill kernels at every T.)

**What can be derived.** The frontier is a crossover of two kernels' costs: the small-T kernel's
per-token weight re-reads against the grouped kernel's setup, scaled by the card's bandwidth and
compute. Deriving it needs both kernels' priced terms; no cost model for the sparse MoE kernels
exists yet.

**What cannot be derived now.** The only candidate fact is the card's ridge T* (int8 ops per byte,
`docs/maintainer/mmq-transfer-audit.md`): GA10x 80-86, Ada 172-227, GB20x 110-132. It orders the 3090
below the other two but not the 4090 (184) against the 5090 (132), which share the value 47. The data
are three points of a two-valued step (Qwen3.6-35B DFlash7 C4 tok/s at frontier 47 / 25 / 17 / 13:
5090 843 / 812 / 815 / 802, 4090 636 / 536 / 520 / 528, 3090 292 / 389 / 403 / 411); any rule with two
parameters fits them exactly, which is a fit, not a derivation.

**Disposition: declared.** Rows RTX 5090, 4090 (`kSparseMoePrefillQ4Q5Min` = 47) and RTX 3090 (17),
measured ABBA as above; `Carried` within 1.0 (RTX PRO 6000 0.35, 4090 D 0.17, 6000 Ada 0.43, L40
0.58; 3090 Ti 0.14, 3080 0.70, 3080 Ti 0.07, A6000 0.32, A5000 0.64, A40 0.46, A10 0.83).
The L2 audit (#895) adds A10G (0.677) and RTX 3080 12GB (0.266), which carry the 3090's frontier
of 17 instead of the fallback 47; L40S (0.580) and RTX PRO 6000 Server (0.353) carry 47.
Fallback literal: 47, the Blackwell/Ada edge. The literal answers 130 of 156 rows (`None` 130,
`Incomplete` 0).

**Open risk.** Ampere cards outside the 3090's reach take the 47 literal: the RTX 3060, 3060 Ti,
3070, 3070 Ti, A1000, A2000, A4000, A4500, 3050, A2 and the two RTX 3060 Laptop GPU rows (24 rows,
with their LHR, memory and alternate-chip variants). So do the cards of the generations with no
row at all: the 8 GA100 rows (A100, A30, A800), the 32 Turing rows and the 11 Volta rows. The only Ampere measurement (3090) lost 28 % at C4
with 47 against 17, so the step may carry to the whole generation. A C4 sweep at frontier 47 / 25 /
17 on an RTX 3060 would show whether it does; if it does, a generation-keyed rule (a frontier of 17
for a board without Ada's tensor-core rate) would turn those SKUs into a measured-and-labelled
answer. That is a behaviour change and needs the GPU run; nothing here changes the default.

## Verified and not verified

The host test and the production-equality checks run without a GPU. The production-equality checks
cover the sixteen boards the selector goldens are kept for (`generic::kFactsBoards`, each under
`ScopedDeviceClass`), not the 156 rows. The tie rule of the donor lookup (`nearest_known_measured`;
two rows at equal distance: the earlier answers) is pinned by a local two-row case in the test, not
by any row; the tie of `nearest_measured` is not pinned. Not verified: the
dispositions' meaning on a GPU (no kernel runs in the test), and the open Ampere frontier risk above
(it needs the sweep on an Ampere card).
