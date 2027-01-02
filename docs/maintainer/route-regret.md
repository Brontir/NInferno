# Route selection regret (#614 A5)

How far the selector's pick is from the fastest route measured, per board and band, on the nine
lab boards. Master f24d0079 (#768). The summaries are in `tools/bench/data/route_regret/<board>.json`:
the band tables of `tools/bench/regret_bands.py` for the production pick and for the cost model's
own pick, and the `selection_regret.py` report by board x regime x authority, with the per-case
rows left out.

## Relative kernel selection

The release's route policy, `--route-policy relative`, runs the host ranker in the inference
engine. `--route-policy evidence` selects without it and is deprecated. The ranker reads
canonical board facts and compiled schedules.
It does no startup benchmarking, online learning, model-name lookup or network access.
Use a build matching the GPU. The scope is not written in the selection code. The fitter
stores it with the trees in `relative_model.inc`: one cell per build architecture and weight
format with the widest width its races measured. The selector scores no call outside those
cells and serves every call inside them, so a new board generation, format or width enters
with its races and a refit. The host tool reports a format's widest raced width as
`fit_tokens`.

The fit also says which boards it serves. It lists the boards its races timed, each by the
facts a candidate's inputs are made of (multiprocessors, DRAM bandwidth, reference clock, L2
a multiprocessor, and whether the BF16 MMA is emulated or slow; `relative_board`), and ranks
those at every width of its cells (`fit_board`). The trees read the first four only through
what they do to a call (waves, tiles, weight over the cache and over the bus), never as the
board's own numbers, which would name the board. Two boards equal in these are one board to
the trees whatever their PCI id; a variant of a chip with another memory bus is another
board. Whether the fit ranks a board without races is measured, not assumed. The fitter
holds every raced board out in turn and ranks it with the fit of the others. A band of
widths (1 to 4, 5 to 8, 9 to 16, 17 to 32, wider) is carried to the other boards of an
architecture (`fit_carried`) where every held-out board of it with at least 100 races in
the band beat the evidence walk on the races that timed the walk's route, by more than
0.1 % of the summed time: the fastest route of one pass of a race loses 0.05 to 0.06 % in
its repeat pass, and two regrets are compared. A board held out at either end of its
architecture's range is ranked from one side only, so the same votes measure the carry
below the smallest and above the largest raced board, and no bound on the multiprocessor
count is added.

With the stored races every band of SM86, SM89 and SM120 is carried: a held-out board lost
0.5 to 3.7 % by band, the evidence walk 1.8 to 30.7 %. Three boards the fit never raced
agree on the calls of the [replay](#reproducing-the-ranker) that the ranking serves: the RTX
3080 loses 0.6 % of the summed time against 2.6 %, the RTX 3070 1.3 % against 1.7 % and the
RTX 4060 Ti 0.4 % either way. Turing has one raced board, the RTX 2080 Ti. Held out, nothing
of SM75 is left in the fit, so the validation measured no carry within the architecture and
none is stored: the ranking serves the RTX 2080 Ti alone, and another Turing board keeps the
evidence walk (`board`) until a second SM75 board is raced. Ranked by other architectures
alone the RTX 2080 Ti lost more than the evidence walk at 5 to 16 tokens (10.4 and 8.0 %
against 8.2 and 3.5 %) and no more elsewhere. A held-out board's figure in one band moves by
one to three points between fits, so a band near the line may change sides with a refit; the
fitter prints every vote.

The stored fit covers generic speed-profile decode and verification with verified reference
facts, under the A16 or AllowA8 policy, and under AllowA4 where no 4-bit kernel can take the
call. A16 excludes kernels requiring quantized activations. Volta stays outside: without
tensor `mma.sync` the launch replaces a register-MMA route with the HMMA or GEMV kernel, so
a route name does not identify the kernel a race would time, and its fixed routes keep the
selection. The speed profile can change reduction order and generated tokens. The invariant
profile, prefill, explicit pins, protected multi-lane MMQ cases and unsupported calls retain
their existing path. Grouped experts and attention use their existing selectors. The lab dense
tuner's shared cache keeps the Evidence policy under the ranking and under a shortlist. A gate and
an up weight that the walk runs as a pair on one of ggml's kernels stay a pair, whatever the
ranking, a duel or a shortlist says of one alone: isolated Store timings do not see the
quantization and the product of planes a pair saves. Only the time of whole rounds [beside a
companion](#the-companions-tile-is-for-whole-rounds) sends its halves to the tile.

The host tool accepts the same per-projection query as below with `"relative":true`.
For example, send this line to `ninferno_route_analyzer_host route-analyzer --execution --launch graph`.

```jsonl
{"pci_id":10114,"format":"q4k","policy":"a8","n":2048,"k":6144,"tokens":12,"relative":true}
```

`executed` is the route resolved for the described call. `authority` names its selection
source. `relative_fit` reports `active`, `stale` or `unsupported` for the build, and
`relative_fit_raced` whether the fit's races timed this build's kernels. `relative_fit_reviewed`
says whether what changed since is listed as reordering nothing.
`relative_abstain` names the one reason the engine leaves the call to Evidence, or `none`:
`policy`, `profile` (prefill and invariant calls, and an NVFP4 A16 call of 17 tokens or
more outside a round that the prefill profile's route takes: such a call keeps one summation order
at every width, so that a prompt's bytes do not follow the size of its chunks; a round, whose
`lanes` are set, is ranked at these widths too; where the half-L2 rule gives it a register MMA, its menu is the schedules of that
K split alone, which write the same bytes), `call` (a
shape or layout the ranker does not describe, or a call a kernel of 4-bit activations can take:
NVFP4 under AllowA4 on SM120 from 17 tokens outside a round; every other call under AllowA4 is ranked as under
AllowA8), `pin` (a maintainer's probe; a route pin answers ahead
of the ranking where its family can take the call and leaves every other call ranked),
`device`, `facts`, `architecture` (no races for the build's architecture), `stale`,
`format`, `width` (past the format's widest race: 128 tokens for BF16, Q8_0 and the K and IQ
formats, 64 for the rest),
`board` (the races do not hold this board, and the held-out boards of its architecture did
not carry this width),
`lanes` (a round of several sequences where the walk runs ggml's matrix kernel: the
measured MMQ verify boundary, or a first candidate that would leave that kernel), `menu` (no scored candidate),
`unverified` (ranked for diagnosis only: the board's facts are not its reference row),
`tuned` (the dense tuner of a `--dense-tune` start timed the call on this board) and
`margin` (the evidence walk's route is a kernel of another family than the first candidate
and ranks within the fit's margin of it).
A coverage report of a model is the tally of this field over its calls. `shortlist`
contains ranked legal candidates with a parallel `relative_scores` array, lowest first.
An active fit can still abstain on an individual call. Scores compare candidates of one
call only.

The first candidate takes the call. Where it is a kernel of another family than the
evidence walk's route, it needs a lead over that route of `fit_margin` score units. A
schedule of the walk's own family needs none, and neither does a walk's route the ranking
does not hold. A race times a kernel alone, over rotated weights, and what it leaves out
belongs to the family: the kernel a round runs before it, and the activation preparation a
family shares across the projections of a round. On an RTX 4090 (Qwen3.8-27B UD-Q4_K_S,
one sequence) every register-MMA schedule ran in the round as raced, while ggml's vector
kernel ran as raced on most projections and 7 to 17 % slower on those of K = 17408. On
races scored out of fold, changes of schedule inside a family carry most of the time the
ranking gains over the walk, so the margin costs little: projection shapes the fit never
saw lose 2.0 % of their summed time to the best route with the margin on family changes,
1.9 % without a margin, and 2.5 % with the margin on every change.

One change of family has no margin at all: in a round of several sequences the walk's ggml
matrix kernel stands. On an RTX 3090 (Qwen3.8-27B UD-Q4_K_S, eight sequences) the register
MMA raced level with it or 12 % ahead on the 1024x5120 projections at T 32. Inside the
round it took 14 to 16 % longer than in its race, where the matrix kernel ran as raced, at
score leads no margin separates from the changes towards the matrix kernel that gain 8 to
13 % of a round on an RTX 4090. Over the recorded calls of four models on six boards the
rule gives up at most 0.6 % of raced time.

The fitter reads the margin off races no tree of the scoring fit saw. It scores every race
with a fit that left the race's projection shape out, keeps the races whose first candidate
changes the family of the evidence route, and takes the lead at which that route is
typically `--margin-percent` (5) slower. One margin serves every architecture and width:
read per architecture and width band the same lead came out within the windows' noise, and
a table of them moved no held-out figure.

The evidence walk's route is the release's own and the same at every start. A maintainer's
`--dense-tune` start is the exception: the walk then reads the dense tuner's entry, so its
route and the margin's outcome follow what the tuner timed. Such a start is tainted and
stays out of a comparison of policies.
The existing `rank_ns` and `rank_first` still describe the earlier cost model. Explicit
workspace constraints can demote the selection and filter the list. When both the registry
and driver lack L2 capacity, `relative_l2_imputed` marks the median cache per SM of the
same architecture used for ranking.
Memory planning never uses this estimate. For diagnostic queries the order is also
available on extrapolated boards, where the reported execution follows evidence even if the
diagnostic list has entries.

A fit has two identities for each build architecture. The kernel identity combines the
architecture label, selected dense projection CUDA sources and the dense sections of the
kernel-facts snapshot embedded for that build: it is what a timing belongs to, and races
stay valid for as long as it does. The feature identity combines the architecture label
and a fixed set of native probes, which record admitted route names and the float32
feature values presented to the trees: it is what the trees belong to. A fit is active
when the feature identity matches the build, so a change of the inputs needs a refit on the
stored races and no new measurement. The trainer and CMake share the source manifest, using
repository-relative paths and normalized line endings. Unrelated expert sections and the
snapshot's aggregate source tag are outside the identity. So are the ring tile's sources
(`generic_ring*`), although the fit ranks the tile. They have an identity of their own, which
[`relative_fit_aged.txt`](../../src/ops/generic/relative_fit_aged.txt) lists, so that a change of
the tile is seen: it brings races of its calls, or a line that says why no order moves. The winners of
[the duel](#the-duel) are kept under this identity and one of the tile's
sources together. Platform-specific snapshots can produce different identities for the same
architecture.
See the [CUDA input list](../../src/ops/generic/relative_fit_inputs.txt).

A build whose feature identity differs from the fit's reports `stale`. An architecture
outside the fit's scope reports `unsupported`. Both states suppress the relative scores and
use Evidence for route selection. Startup reports the inactive fit, and the host test fails on
a `stale` one. The analyzer can still
export raw features and list admitted schedules for lab measurement.

A build whose kernels changed since the races keeps ranking. Every route the fit can name
is still admitted by the build, the order is that of the earlier kernels, as the order of
a measured route table would be, and falling back to Evidence would replace it with
tables of the same age. The fitter stores the kernel identity of the races it was given, never
the one of the build that exports the features. A build that `relative_fit_aged.txt` lists was
reviewed: what changed reorders nothing the fit ranks. Its start says so in the debug log alone,
and `--plan` names it (`kernel ranking: ...`). On any other build the start says that a refit is
due, and the host test fails. Race a change that does move an order, and review the list before a
release tag. The guard checks embedded facts and probe output. Verification of locally compiled CUDA kernels is a separate check.

The score is the sum of a pairwise tree ranker, the same sum the fitter validates and reads
its margin from. The features encode tile geometry, work per warp, row and token tails, grid waves, encoded weight size,
cache pressure, bandwidth per SM clock and cost relative to one reference tile.
For register MMA a cluster of CTAs shares the output tile. Count the CTAs in
the launch grid, split the K work per CTA and expose both full-cluster waves
and a reduction-work proxy. The same scoring path handles one CTA.
Two inputs count the pieces of weight that the CTAs held by all multiprocessors read at once: how
many there are for a bank of the video memory, and the grid's waves by the CTAs an SM holds. A bank
keeps one row of the memory open, and a second piece in it closes the first. Nothing else told the
trees why a head of 248320 x 5120 in Q4_G64 takes twice as long on an RTX 4070 Ti SUPER with seven
CTAs an SM as with four. A board held out of the fit loses 1.84 % of a round with them and 2.04 %
without (mean of seven boards, four models and five seeds). A change of the price input was tried
beside them and left out. The analyzer charges the code outside the K loop in full for every round
of CTAs an SM runs, and 40,928 launches on eight boards show about half of it past the first, so a
short K split among sixteen warps looks 1.5 to 1.8 times too dear. The trees make up for it
themselves: with the price put right a held-out board lost 2.40 % against 2.47 %, and 1.41 % either
way with the duels of a start.
A missing analytical price remains distinguishable from a zero cost. The score is evaluated only after policy, build, width,
layout, workspace and launch-variant checks. The host caches at most 512 lists per thread
and clears the cache on a device change.

### The duel

The ranking leaves the slow kernels out well and orders its first few less well: they lie a
few percent apart. So a start times those few against each other on its own board and its own
weights, once (`--start-timing`). The recorded rounds of four models say what that is worth: the
duels are played with the races of eight boards. The table gives the loss of a round's dense time
to the best routes in %, the mean of the models at one and at eight streams, for the calls no rule
gives to the ring tile. An unseen board's own races are out of the fit that ranks it.

| Kernels from | RTX 3090 | 3060 | 4090 | 4070 Ti S | 4070 Ti | 5090 | 5070 Ti | 2080 Ti |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| the evidence walk | 3.99 | 6.57 | 5.73 | 1.98 | 4.16 | 9.41 | 6.55 | 5.21 |
| the fit of DECISIONS 122 | 0.38 | 0.12 | 0.37 | 0.13 | 0.27 | 1.01 | 0.98 | 0.43 |
| the stored fit | 0.28 | 0.14 | 0.18 | 0.13 | 0.10 | 0.57 | 0.78 | 0.11 |
| the stored fit and duels | 0.18 | 0.11 | 0.12 | 0.07 | 0.13 | 0.42 | 0.40 | 0.06 |
| unseen: the fit of DECISIONS 122 | 0.92 | 2.63 | 7.83 | 5.60 | 3.11 | 2.02 | 1.58 | 4.34 |
| unseen: the stored fit | 0.84 | 0.86 | 7.90 | 0.37 | 2.64 | 1.12 | 1.66 | 4.53 |
| unseen: the stored fit and duels | 0.49 | 0.49 | 2.85 | 0.28 | 2.55 | 0.71 | 0.80 | 1.09 |

First starts with the duels spent 0.4 to 1.1 seconds on 19 to 75 calls: Gemma 4 12B Q4_K_M and
Qwen3.8-27B UD-IQ3_XXS on an RTX 5070 Ti, Qwen3.8-27B UD-Q4_K_S and Qwen4-35B-A3B UD-Q4_K_M on an
RTX 3090.

A start under `--route-policy relative` captures its rounds once into graphs that never run
and records the dense calls they launch, with the weights of the first layers that make them.
The duels are held before the served graphs are captured:

- *What is timed.* For a call, the route it takes without a duel, the ranking's first six
  within three points of score, and the evidence walk's. A board the fit is not carried to
  takes the first eight within six: the ranking knows its kernels from other boards only. Up
  to eight tokens every width is a call of its own; past eight a width stands for its tile of
  eight, and its upper edge is timed. A round of several sequences keeps the walk's ggml
  matrix kernel here too. The ring tile is one of the ranking's routes, and to eight tokens it
  stands in every duel, however far back it scores
  ([DECISIONS 484](decisions/484.md)). Its rule (`ring_verify`)
  has the call only where the ranking leaves it: a board, a format or a width the fit does not
  hold, or a lead inside the margin. A duel then starts with the tile. Beside a companion [the
  rounds decide](#the-companions-tile-is-for-whole-rounds).
- *A shape's own kernel.* The ops with kernels of their own for some shapes of a format launch
  those, not a route. A Q8_G32 one is timed with the routes as the kernel the call takes, and
  the route that beats it gets the call (`registered_decision` in
  `src/ops/generic/registered_claim.h`, which every such op asks). Without a duel it keeps the
  calls of up to four tokens; from five on the ring tile has them, and what the tile's rule
  leaves goes to the ranking, unless the shape's kernel won the duel. Where the ranking has no
  word on the call (a build without a fit, as sm_70), the kernel is timed against the one route
  the evidence walk gives. On a board without a BF16
  MMA (Turing) there is nothing to time: past one token these kernels take 2 to 5 times the
  best route's time there, and the generic path has their decode and verify calls outright.
- *Which calls.* The time a duel is expected to save over what it costs. The saving is a share
  of the call's time in the rounds that falls with the score gap between the ranking's first
  two, and rises with how far behind the first the walk's route scores where that one serves.
  Once the ring tile has won a duel from a route the scores had before it, they are wrong about
  the tile of that format, and its other calls of up to eight tokens count as 5 % of themselves,
  as a shape's own kernel does. The start times them behind the first ones.
  The best ratio goes first. The calls left out are, for each width, those that together would
  save less than 0.25 % of its rounds, or of an even share of all rounds where that is more: a
  width that few rounds run is not worth the time of a start. Three seconds are the bound.
- *How.* A row is four launches of a route, on another layer's weights each time (twelve of a
  weight under 8 MiB, one of a model's head), [as a round launches
  it](#a-launch-as-a-round-runs-it), and is launched once untimed: a graph's first launch copies
  it to the device. Two turns time a row of every route, two more those within
  5 % of the best and the route the call takes without a duel, each turn with another route
  first.
- *Who wins.* The route with the least time, if it gains at least 2 % on the one the call takes
  without a duel: more than its lead moves between two starts
  ([below](#what-a-starts-rows-repeat-to)). A route's time is the mean of its rows within 2 us
  of the fastest: the events
  of the device tick every 1.024 us, and a row of four launches is a few dozen ticks. The call then
  answers with the authority `duel`.

#### The companion's tile is for whole rounds

The kernel that reads weights ahead of the ring tile ([DECISIONS 132](decisions.md)) pays where it
follows all the large calls of a round. Where it follows a few it costs more than it brings, for the
others wait for its places on the SMs ([DECISIONS 137](decisions.md)). The row of one call shows
neither. So on a board that has it no duel sets the tile against another kernel. Where the tile's
rule gives it a call it keeps the call, and for the other calls of up to eight tokens the rounds
decide before the duels are held (`--round-tiles auto`, the default; `on` gives every such round
the tile and `off` none, without timing). This is no duel, and it has its own key, file and
authority. A start that times nothing (`--start-timing off`) times no round either and reads no
verdict: one key gives the same kernels on every board of a class.

1. The recorded graphs say which kinds of round have such calls, by the sequences and the tokens of
   each. The rounds with the most to save come first: a tenth of the time of those calls, by how
   often a model runs the round (one of a single sequence and a full one count twice, a plain one of
   a model that speculates a tenth). Those that would save less than 0.25 % of all rounds together
   are not timed.
2. A Program like the one that warmed the kernels up captures a round twice, with the kernels its
   calls have and with the tile for all of them, and replays each graph: once to load its kernels,
   then until the quickest two of four agree within 0.25 %.
3. Where the round is at least 2 % quicker with the tile, one of a single token 1 %, all those calls
   keep it. Otherwise none does, and the duels choose among the other kernels. A smaller lead may
   be none in service: on a board at its power limit a round of two tokens and more runs up to
   2.2 % slower with the tile than while the board is cool, and without it as fast
   ([DECISIONS 199](decisions.md)).
4. A second is the bound, and what it leaves out the next start times. A call that no timed round has
   takes the word on its matrix at the nearest width.

The verdicts are kept in a file of their own, and `--plan` prints them:

```
round tiles: a round of 1 x 1 takes 2436 us with the companion's tile for 11 calls, 2813 without
```

A call that has the tile from its rounds answers with the authority `round-tiles`.

A call on the tile needs no duel. A first start of Gemma 4 E4B, whose rounds have eleven such
matrices, spends 0.1 s on four rounds and 0.3 s on duels on an RTX 5090, where the duels of all its
calls took 1.0 s.

#### What a start's rows repeat to

Six starts of one build timed every call again, each with a cache of its own, on two boards of the
fit. The lead of a rival over the route the call takes without a duel, in one start against the
same lead in another:

| Board, model, calls with a rival | Median | 95 of 100 pairs under |
| --- | ---: | ---: |
| RTX 3090, Qwen3.8-27B UD-Q4_K_S, 76 | 0.6 % | 2.5 % |
| RTX 4070 Ti, Qwen3.8-9B Q4_K_M without the companion, 27 | 0.3 % | 1.6 % |

A rival that leads by less in one start can trail in the next. What the lead asked of a winner
leaves, a start: the winners, those of them that the other five starts put behind the route they
replaced, and the share of the time all winners save by the mean of the six starts.

| Lead | RTX 3090 | RTX 4070 Ti |
| --- | --- | --- |
| 1 % | 33.5 winners, 0.33 of them wrong, 100 % | 7.3, 0.17 wrong, 100 % |
| 1.5 % | 30.8, 0.17 wrong, 99 % | 6.0, none wrong, 94 % |
| 2 % | 28.3, none wrong, 96 % | 5.5, none wrong, 89 % |
| 3 % | 20.3, none wrong, 82 % | 4.2, none wrong, 75 % |

A winner has to lead by 2 %. On real steps the lead between 1 and 2 % does not tell (the same
RTX 3090 and model, the winners of one start kept at each lead, three servers an arm in turn:
58.8, 58.7 and 58.4 tokens a second for one request at 1, 2 and 3 %, 57.9 with no winner): 2 %
buys the same routes from one start to the next, not speed.

A board the fit has races of holds its duels like any other, though they time again what those
races timed. Qwen3.8-27B UD-Q4_K_S on an RTX 3090, three servers an arm in turn, ms a decode step:

| The start duels | One request | Four requests |
| --- | --- | --- |
| nothing | 19.470 | 21.905 |
| the ring tile alone, against the ranking's route (48 calls, 19 on the tile) | 19.475 (+0.0 %) | 21.387 (-2.4 %) |
| the ranking's first routes (76 calls, 28 on another route) | 19.215 (-1.3 %) | 21.475 (-2.0 %) |

The ranking alone loses 1.3 % of one request there. Where it does not follow the races of its
own board the fit is what to mend, and until it is, the start's duels stand in for it.

#### The board's pace

A board does not run at one pace, and a row timed while the pace changes says nothing of its
kernel.

- *It raises its clocks.* An RTX 2080 Ti runs the same row of launches 14 % shorter from its 36th
  millisecond of work on (975 us, then 835, in one step); an RTX 4090 202, 187 and then 184 us
  within 20 ms.
- *A hot one slows down.* A model's first start takes 48 s of measures on the RTX 2080 Ti of the
  lab, at the limit of the board's power (255 W of 260; the driver names the power cap as its
  reason for lowering the clocks through all of the start). In the duels behind them the board
  fell into its hardware's thermal slowdown, at 80 degrees by the driver's reading: the driver's
  count of it (`clocks_event_reasons_counters.hw_thermal_slowdown` of `nvidia-smi`) rose by 0.13 to
  0.40 s a start, in stretches of 2 to 50 ms. In a stretch a row takes 1.5 times as long, one
  kernel more than another, and a sixth to a third of a start's turns met one. The same board
  counted 0.017 s of it in 12 s of serving one request, and none in a start that found the
  measures of an earlier one (11 to 20 s).
- *It lowers its clocks while it has little to do.* A board keeps the clocks of its work only
  while it works for about half of the time or more: a third does not hold them, a half does.
  After two seconds of less it runs at the clocks it idles at, and stays there through the first
  80 to 300 ms of the work that follows, however much of it there is. By a kernel of register
  arithmetic and one that reads 64 MB, timed around rests and around work for a part of the time
  (`tools/bench/board_wake/board_wake.cu`; an RTX 5090 and an RTX 5070 Ti kept their clocks
  through ten seconds of rest):

  | | RTX 2080 Ti | RTX 4090 | RTX 3060 | RTX 3090 | RTX 4070 Ti | RTX 4070 Ti SUPER |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | arithmetic at the clocks it idles at | 1.43 | 1.09 | 1.09 | 1.06 to 1.08 | 1.06 | 1.05 |
  | a read of memory there | 1.01 | | 1.00 | 1.00 | 1.00 | 1.00 |
  | work until it is back, ms | 150 to 300 | 125 to 250 | 100 to 200 | 100 to 300 | 80 to 200 | 150 to 250 |

  A start gives its board nothing between the warm-up's first request and its duels: the host
  captures the graphs of the prefill widths meanwhile, for 1.0 to 1.1 s with Gemma 4 12B on a host
  with nothing else to do, 1.3 to 2.8 s beside twenty busy threads and 2 to 5 s where they move
  memory as well. On the RTX 2080 Ti, beside sixteen busy threads, eight first starts of ten timed
  their first calls at the clocks the board idles at: the timer's row took 24 % longer there than
  later, the routes of those calls 1 to 21 % longer, one more than another, and the SwiGLU call of
  four tokens went to the register MMA, 5.6 % slower on the board at its work than the vector
  kernel it has there. Beside twenty threads that move memory a start timed all of its calls so:
  the host launched too slowly for the board to come back at all.

With a timer that knew none of this, six such starts of Gemma 4 12B put 26 of 109 route times more
than 10 % from their median over the six, at worst 50 to 80 % over, or under the time the weights
take on the bus where the filler's rows fell into a stretch and a route's last row did not. Seven
of the 21 calls did not get the same route in every start. A route's fastest row does not mend
that: the stretches outlast every turn of a call, or take the same route's row in two.

So the timer knows the pace (`round_timer.h`, `Pace` in `route_duel.h`). A row of its own, the same
for every call (what a round leaves of a kernel's traces, as many of them as last 200 us), tells
it:

- A board that may be at the clocks it idles at is woken before anything is timed
  (`wake_board`, `core/tune_timer.h`): one thread holds the stream for 0.4 s, and the rows queue
  behind it. A single thread is enough to bring a board back (the RTX 2080 Ti in 150 to 250 ms of
  such a hold, an RTX 4090 in 250 to 300) and takes no place from what is timed: beside one thread
  that spins on a stream of its own, a kernel whose blocks fill every multiprocessor took 23 %
  longer, one block waiting for the place of a warp. The timers know when to do it: a board is at
  its work for 1.5 s behind a hold, and for as long as the samples timed on it keep it working
  half of the time. So a start that times pays 0.4 s once, and one on a host too busy to launch
  for half of the time every 1.9 s. The load-time tuners and the race tool wake the board the same
  way, before their samples. The rounds that say whether a companion's tile takes their calls are
  replayed behind a wake as well: without the tile first and with it second, they would be timed
  at two clocks. Ten first starts of the RTX 2080 Ti beside sixteen busy threads gave the SwiGLU
  call to the vector kernel in every one (eight of ten went to the register MMA before), in duels
  of 0.8 s for 0.4 to 0.8.
- Before a call's first turn, and after 50 ms of rest, the timer launches that row and the call's
  in turn until the row has taken the same for 50 ms, each quarter of them within 1 % of the
  whole: 82 ms on the RTX 2080 Ti and 52 to 63 on an RTX 4090 and an RTX 5090, where it launched
  for 150 before.
- In a turn the row goes before each of the turn's rows and behind the last, and the turn counts
  when all of them kept the pace within 12 %. The row itself wanders by 5 % on a quiet RTX 3090,
  with the calls timed between (their rows do not move with it: 0.3 % where it rose by 5.4), and
  it is 19 % over at the edge of a slow stretch.
- Behind a turn that does not count the timer waits for the pace to come back, three of its rows
  in a row, and takes the turn again, four times at most. Where the row lies level at another
  pace instead, that is the pace from then on.
- A pace faster than the one before by more than the 12 % says that the board was on its way to
  its work until then, the wake notwithstanding (`woke_since`): the calls timed at the slower
  pace, and the one the board came to its pace in, are timed again, the worthiest first, while
  the start's seconds last, and are left to the next start past them. The start's line says how
  many (`the board was still coming to its pace under 3 calls, timed again`). The step shows on a
  board whose clocks fall far, as the RTX 2080 Ti's, whose row is 24 % longer there; on the others
  it is 4 to 5 % of the row and the wake alone stands for the clocks. With the wake left out, the
  rule alone gave the SwiGLU call its kernel in ten starts of ten beside the busy threads, and
  timed 2 to 14 calls again in five of them.
- A wait ends after 0.3 s whatever the board does, and a timer whose waits have taken a second,
  and a fifth of its life, times the board as it comes: a start does not hang on a board that
  other work loads.
- A duel in which a turn stayed off the pace, or the pace changed behind its first turn, decides
  nothing: the call keeps its route, no winner is kept for it, and the next start times it again.
  The start's line says how many (`the board left its pace in the timing of 2 calls, left to the
  next start`).
- A start that lost the pace in more than a fifth of its duels keeps no winner at all, as one
  whose rows other work lengthened. Beside another program's copies that took half of the RTX
  2080 Ti's time, 14 to 18 of a start's 21 duels lost the pace, and the three or four that kept
  one were timed 1.4 to 1.9 times too long, one route more than another: the pace they kept was
  the other program's, and two of them had another winner than on the quiet board. The hot board
  alone lost the pace in two duels of 21 at most.

Six first starts of Gemma 4 12B on the hot RTX 2080 Ti, each on a cache of its own:

| | Route times over 10 % from their median | Calls not on one route in all six | Two starts differ in | A start's duels |
| --- | --- | --- | --- | --- |
| before | 26 of 109 | 7 of 21 | 3.4 calls, 5 at most | 0.4 s |
| with the pace | none of 75 | 5 of 15 | 2.7 calls, 4 at most | 0.7 to 1.0 s, with 14 to 39 waits of 0.16 to 0.35 s together |

A start left none to two calls to the next one (eight in the six starts), so 15 calls were timed
in all six. The calls that still differ are no errors of the timer. Two starts on the quiet board
(the measures kept, 0.4 s of duels, no wait) differ in four of the 21 calls as well: their routes
lie within 1 to 2 % of each other, and a lead of 2 % over the call's own route does not order
rivals among themselves. The two routes of the model's head are such a pair: 2 % apart in a
start's rows, and no different under a load (below).

On an RTX 3090 the pace costs 0.3 s (76 calls of Qwen3.8-27B in 1.1 s, 0.8 before; one turn of 288
taken again in two starts of four, no call left), on an RTX 4090 and an RTX 5090 no turn was taken
again.

The races the fit is grown on are timed by the same timer (`--round 1`), each turn between rows
that kept the pace as well; a turn that stayed off it is one sample of a race's median there.

What the timer does not choose is the clocks of service. A board at the limit of its power serves
at lower ones than a start's duels run at, whose rows draw less: the RTX 2080 Ti at 0.85 to 0.91
of the clock its duels have, an RTX 3090 at 1,725 to 1,755 MHz for 1,950 to 1,995 by the driver.
The driver's reading is coarse under a load: at one reading of 1,710 MHz a kernel of register
arithmetic timed behind the calls took 5 % longer as the RTX 2080 Ti heated from 75 to 79
degrees, and the calls went with it. On the RTX 3090 the rows took the same at either: 17 calls
that a first start timed at a reading of 1,710 MHz lie within 2 % of the same calls at 1,965,
most within 0.5.

On the RTX 2080 Ti the winners of the duels won under the load in a first check, by less than
their rows say. Gemma 4 12B Q4_K_M, the winners of two calls replaced in the file by hand, three servers an
arm in turn, ms a decode step (the three arms that differ at four tokens alone agree within
0.05 % at one request):

| The head, 262144x3840 | SwiGLU 15360x3840 at four tokens, once a layer | One request | Four requests |
| --- | --- | --- | --- |
| `rmma.m1.n1.w1x8`, 2.5 % ahead in the rows | `ggml_vec`, the winner | 15.167 | 18.148 |
| `rmma.m1.n1.w1x4` | `ggml_vec` | 15.179 (+0.08 %) | 18.139 (-0.05 %) |
| `rmma.m1.n1.w1x4` | `rmma.m1.n1.w1x4`, 5 % behind in the rows | 15.181 | 18.164 (+0.14 % on the line above) |
| `rmma.m1.n1.w1x4` | `r8.w4r1`, the call's route without a duel, 6 % behind | 15.174 | 18.256 (+0.65 %) |

By the rows the head's winner would save 0.16 % of a step, and it saves 0.08 %. The SwiGLU call's
would save 2.3 % of one over `r8.w4r1` and 1.8 % over `rmma.m1.n1.w1x4` in the model's 48 layers,
and saves 0.65 % and 0.14 %. Of a lead in the rows service kept a half at best there and under a
tenth at worst.

The clock is what takes most of it. The SwiGLU call timed inside the graph it runs in (two events
of the graph around its launches, in a duel's rows and in the served rounds), with a gauge behind
it (5,000 turns of register arithmetic, a warp a multiprocessor, 35.6 us at the board's top
clock), us a call:

| Where the call runs | Gauge, us | `ggml_vec` | `rmma.m1.n1.w1x4` | `r8.w4r1` |
| --- | --- | ---: | ---: | ---: |
| a duel's row, the board at its top clock | 35.6 | 130.6 | 137.8 | 139.3 |
| one round of service at a start | 37.1 to 37.7 | 132.1 | 135.6 | 136.5 |
| service under a steady load of four requests | 39.5 | 137.0 | 137.9 | 140.2 |
| | 40.5 | 140.5 | 139.8 | 143.2 |
| | 41.5 | 143.8 | 142.3 | 146.7 |
| a duel's row at the clocks the board idles at | 45 to 49 | 155 to 170 | 153 to 164 | 167 to 176 |

A kernel takes the longer of what its memory allows and what its arithmetic does, and the
second goes with the gauge: `ggml_vec` 130.6 us and 3.47 times the gauge, in rows and in rounds
alike. At four tokens it waits for its arithmetic from 6 % under the top clock on, and a duel at
the top clock times its memory's part alone. So the rows' winner leads the register MMA by 7.1 us
a call in the rows, and over the clocks of service lies between 0.9 us ahead of it and 1.5
behind. A third of the rows' lead is the row's own: the register MMA and `r8.w4r1` run 2 to 3 us
shorter in a round at about the same clock than in a row, and `ggml_vec` the same. At one token,
a quarter of the dot products for the same bytes, the rows' lead arrives whole: `r8.w4r1` is 3.7
to 4.3 us ahead of `ggml_vec` in the rows and 3.7 us a call in service (1.18 % of a step).

A load of the duel's own rows does not show this: launched back to back for 3 or 8 ms before each
turn they hold the board at its limit (247 to 267 W, the limit named in every sample of the
driver) at 1,850 MHz, where the routes of the SwiGLU call take under 1 % longer than at 1,935
(`ggml_vec` 134.1 us for 133.3, `rmma.m1.n1.w1x4` 140.6 for 140.0) and the vector kernel still
waits for the memory. A start does not time at the clock of service; for a kernel that waits for
its arithmetic there, the lead of its rows is not the lead service keeps.

#### What a start keeps

The winners are kept in `route_duel.json` and the rounds' verdicts in `round_tiles.json` of
NInferno's cache directory, under the board, the display driver and the build's projection
kernels, for every model the board runs. A file's `schema` stands for the rules that judged its
entries: a build that would judge the same times otherwise raises it, and its first start times
them again. A later start takes them from there and times only what is still worth it: nothing,
unless the seconds ended before the list did. `--start-timing retune` times all of them again,
calls and rounds. The decision fingerprint names the winners and the verdicts of the model's
calls (`sources.route_duel`, `sources.round_tiles`).

The start's log has a line on each: `round tiles: 4 rounds timed in 0.1 s gave 44 calls the tile a
companion reads ahead for` and `route duel: 7 calls timed in 0.3 s, 5 took another route`. A start
with nothing to time says nothing, and one whose calls with another kernel to try are not worth
their timing says that: `route duel: no call timed: the 48 calls with another kernel to try would
save too little together` (Qwen3.8-27B with its drafter on an RTX 5090, whose rounds gave 145 calls
the tile).
What can go wrong leaves the calls with the routes they had, and never stops a start:

- *Other work on the board* only lengthens a row, which is why the fastest counts, and why rows
  are short. In races on an RTX 4070 Ti SUPER beside desktop frames of 0.4 and 1.7 ms or
  another program's bursts of 24 ms, 5 to 15 % of the rows were lengthened and the winners lost
  0.3 % at most to the best routes. Beside a program that never rested it was 26 %, and one
  winner in ten was slower than the route it replaced. A start that finds more than a fifth of
  its rows more than 3 % over the fastest of their kind therefore keeps no winner and writes
  none. The next start times them again. Work that waits for the board can fall into step with
  the turns and lengthen the row of one place in each, which is why the order changes with the
  turn. A start with fewer than 16 calls to time holds their duels again until it has held 16,
  so that the rows are enough to tell. The duels of a call count together, since a route can meet
  the other work in every turn of one, which then has no quiet row to show it. Beside copies that
  took about half of the board's time, 36 to 96 % of the rows of such starts were lengthened, and
  without them 13 % at most (RTX 2080 Ti, RTX 3060, RTX 5070 Ti). A call with a row no longer than
  the filler's alone keeps its route, and all its rows count as lengthened.
- *A board that leaves its pace*, hot or at the limit of its power, lengthens whole stretches of
  rows, a call's every turn among them. [The timer knows the pace](#the-boards-pace): it takes
  such turns again, and a call whose duel it could not time at one pace keeps its route, is not
  written, and is counted in the line (`the board left its pace in the timing of 2 calls, left to
  the next start`).
- *Too little memory.* The duels run while the memory of the sequences is still free. A call
  whose rows need more than that is left out and counted in the line. The code of the routes
  that lost stays loaded: 4 MiB for the 96 calls of Qwen3.8-27B UD-IQ3_XXS, inside the plan's
  warm-up allowance.
- *Starts at once* time nothing wrong, by the first point, and add to the file one after
  another, so that none loses what the other found. Where the file cannot be written the
  winners serve this start alone, and the line says why.

A start whose context, KV capacity, prefill chunk and device states are all given runs no warm-up
and holds no duels. It takes the winners the file has.

On a board the fit is not carried to the ranking alone leaves a call to the walk. With the
duels its order only names the routes to time, and the timing decides. They are the cure for
an architecture of one raced board, whose other boards the fit knows nothing certain of. No
duel is held for a call a route pin decides or in an `--activations exact` start, and prefill
is not dueled.

#### A launch as a round runs it

A kernel timed in a row of its own launches finds its code in the caches. In a round it does
not: more bytes than the L2 holds pass between two launches of one kernel, and its
instructions come from video memory each time. The large kernels pay most. The races for
the fit (`route_race.py --round`, eight launches a row and the median of three) and the duels
therefore time a launch behind

1. a read of as many other bytes as the L2 holds, and four kernels of 33 KB of code nobody
   else runs;
2. what runs before it in the round: a projection of as many bytes as the round's own one
   there, which reads the memory to its last moment, and before a Store or SwiGLU projection
   the layer's norm, which lets the launch start under it.

In the lab, `ninferno-serve route-tune --measure-only PLAN --routes-out FILE.csv --round 1`
uses each measured weight's size for the preceding projection. Add `--round-before-bytes N`
to try the same preceding read for every call in the plan. Give an unsigned decimal byte
count. The projection reads whole turns up to half the timer's buffer. The eviction reads
the rest. Zero keeps the producer and its activation writes but gives it no weight to read.
Only runs with the option append `round_before_bytes` to the CSV, recording the requested
count before rounding. Keep these diagnostic rows separate from ordinary fit races. The
option has no effect on a model's startup duels.

The row is timed once more without the launch, in the same turn, and the difference is the
launch's time: what the launch hides under the kernel before it is not counted, what it
waits for is. The second point matters where a launch may start under the one before it
(sm_90 and up). With a kernel that only wrote the activations in its place, thirty calls on
an RTX 5090 put another route first than a round of their neighbours in seven cases, and
that route lost 1.0 % of their time. Behind the norm or the long projection it was three
cases and 0.14 %. On an RTX 4070 Ti either writer agreed with the round to 0.01 %.

That norm held the launch back, and the projection was a short one, until a round showed what
it cost (24.12). ggml's vector kernel led the rows of the gate and up of Gemma 4 E4B on an
RTX 5090 by 0.3 us and lost 1.9 to 2.8 us a launch in the rounds, which grew by 3.3 %. R8
begins to read its weight under the norm, and the vector kernel cannot: its weight waits for
its own quantizer. A round whose norms held the next kernel back put the two in the order of
the old rows. With the neighbours above four runs of the row say 0.5 to 2.0 us against it.

### Using a measured shortlist in the engine

Use the [calibration tool](../../tools/bench/shortlist/README.md) to prepare a separate route
directory on the lab GPU. `--route-policy shortlist` loads its `tuner/shortlist.json`.
Startup refuses a table for a different compute capability, SM count, PCI product or chip
than the bound CUDA device. The table is keyed to that board class and projection shapes.

A table prepared by the current tool has the schema `ninferno-shortlist/2` and carries an
identity object as its fourth element. `kernels` is the build's dense kernel identity, the
same digest that gates the `relative` fit: the dense kernel-facts sections, the dense CUDA
sources and the native admission and feature probes. Startup refuses a table whose `kernels` differs
from the loading binary, since its timings belong to other kernels. `model`, present when
the startup log named one, is the source identity of the artifact the table was prepared
with. The Engine refuses another artifact before it loads weights, because a table is
qualified on one model's answers while its rows are matched by shape. A `ninferno-shortlist/1`
table has neither field and still loads. The startup line then says it is bound to the
board alone, and keeping it with its model and build is the operator's job.

The engine applies a winner only after rechecking the call's layout, lanes and launch
legality. Uncovered calls follow Evidence. The startup banner counts distinct table rows
applied to launches and graph captures on the loading thread. This excludes inventory
queries and subsequent service requests. The startup fingerprint records the SHA-256
digest of the loaded bytes and the selection authority in the inventory. Establish actual
dispatch with launch records from the timed workload. A planned Store projection can be
absorbed into a fused operation, and a resolved launch can use different activation
preparation under the same route name. Measure answer quality and service speed separately
from projection costs.

### Measuring a shortlist in the lab

For an explicit GPU experiment put the projection above without the `relative` field in
`calls.jsonl`. Use the host and tuner from the same architecture and build.

```sh
python3 tools/bench/route_race.py --input calls.jsonl --output run-01 \
  --relative --analyzer build/tests/ninferno_route_analyzer_host \
  --tuner build/bench/ninferno_route_tune --stable --samples 15 -k 6
```

The tool checks the measured device, protocol, requested schedules and unique run identifiers.
Frozen GPU plans require native tensor MMA. Volta can replace schedules after resolution.
The tuner rejects weights over 2 GiB and tensors over 128 MiB before filling host buffers.
It screens the list and rechecks close finalists. In stable mode it repeats each phase with
reversed order and measures a third time on disagreement above 5%. An unresolved comparison
keeps the first static candidate. `choices.jsonl` is written before independent verification.
Read `unstable_choices` and `unstable_checks` alongside the loss. All rows remain in the report.
`summed_time_regret_pct` weighs each call by its time, where `mean_regret_pct` weighs a
microsecond call like a millisecond one. Lead with the summed figure. In stable mode
`noise_floor` compares the two verification passes: each route against itself, and the
regret charged to the fastest route of one pass when scored in the other. A loss at or
below that oracle figure is not a measured loss. Without `--stable` the field is `null`.
Verification here covers the list only. An exhaustive admitted sweep is needed to evaluate
candidates left off the list. The race writes lab artifacts only and cannot install a route table.

For a new schedule, add `--explore` to an unfrozen `--relative` run. It keeps the first
`-k` choices, adds a representative of each remaining scored family and includes additional
resolved register, staged and tiled schedules from the native comparison. This can include
admitted variants without a trained score. The extra probes cost time and the list can
exceed `-k`. The tuner still checks the actual GPU and rejects an invalid plan.

### Reproducing the ranker

The fit uses one group per device, format, policy, epilogue, N, K and token count. A candidate
with latency ratio `r = median_us / best_us` receives relevance `round(8 * exp(-6 * log(min(r, 2.5))))`.
A common multiplicative timing error cancels. The native feature exporter accepts an independent
`features_for` array of at most 256 names. An unsupported descriptor yields null. A feature vector
alone grants no permission to launch. The trainer checks the admitted candidates against the
measurement set and obtains the features from the matching host executable.
With `relative: true`, `features_for` and `fit_candidates: true`, the exporter returns
the unordered set of admitted routes with supported features. This set is independent
of the stored trees. It remains available for a new fit when stale scores are disabled.
The exporter returns `fit_arch`, `fit_source_sha256` for the source checkout and
`fit_kernel_sha256` for the build's projection identity. Record the latter with each
new race at measurement time and retain the measuring tuner's build and protocol metadata.
The fitter rejects missing identities, mixed identities within one architecture, or an
exporter whose architecture, source digest or projection identity differs from its inputs.
It checks the source tree and archive again before writing. These comparisons depend on the
recorded measurement provenance. Collect fresh timings when the measured kernels change.

The projections a fit is raced on are the [census](../../tools/bench/data/relative/census.jsonl):
weight format, activation policy, epilogue, N and K, one line a shape. A served shape gets
the common grid of widths even before any rounds are recorded. Shapes added for geometry
alone get a smaller grid. A served shape names its models, each with its layers: the
weights of that shape in the model, which is how many calls of it one round makes. The
record alone cannot say that, since it names a shape once a graph capture. To bring a model
in, run it once with `NINFERNO_PROJECTION_RECORD` and merge its generic decode shapes with
the `conversion.json` of its artifact.

```sh
python3 tools/bench/relative_census.py add --model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_S \
  --conversion Qwen3.8-27B-UD-Q4_K_S.qwen3_5_bf16.ninferno.conversion.json record.txt
```

One command races a board. Build the analyzer host and the tuner of the board's architecture
from one checkout, leave the GPU idle, and give the board's PCI device id:

```sh
python3 tools/bench/relative_board.py --pci-id 0x2684 --run fit-run-01 \
  --analyzer build/tests/ninferno_route_analyzer_host --tuner build/bench/ninferno_route_tune
```

It asks the host for the menu of every census call on that board, races them 250 at a time
and ends with `tools/bench/data/relative/races/<arch>-<chip>-<pci>.jsonl.gz` and its SHA-256.
That file is the contribution: it names the chip and its SM count, never the GPU's UUID. An
archive of the board that is already there is not written over. A full census can take
many hours on one GPU. Each chunk's races are written when it ends. After an interruption
the same command keeps the finished chunks and goes on with the next one. Calls the
frozen `train.jsonl.gz` holds of the board are left out, since a fit takes a query once.

- `--plan` stops after the menus and needs neither a GPU nor a tuner. It fails where the host
  has no facts of the board (add its row to `src/core/data/gpu_facts.json` first), where the
  host is a build for another architecture, and on SM70, whose launch replaces the kernel a
  route names.
- `--calls 250` races one chunk as a trial, prints its time and writes no archive.
- A fit takes the races of one kernel build an architecture. The command says so at its start
  where the stored races of the architecture timed other kernels than this build's: such an
  archive enters a fit only when every stored board of the architecture is raced again.

The ranking serves the board after a refit with its archive. Until then it is ranked at the
widths the fit is carried to, or keeps the evidence walk.

`relative_board.py` runs `route_race.py --fit-races`, which also takes a call list of your own
(`relative_census.py calls --pci-id 0x2684` writes a board's). A wide NVFP4 A16 call that its
summation contract keeps from the ranking has no menu, and is counted instead of raced.

A fit race times the full native menu to 128 tokens. It times a graph over rotated weights or
a single L2-flushed call when one weight already fills the rotation budget. With `--round` it
times each launch [as a round runs it](#a-launch-as-a-round-runs-it) instead, up to 128
tokens too; the protocol is in every row, and an archive holds one of them. It rejects warm
timings and changes of protocol between passes. Every route is timed in a forward and a
reverse pass, a route whose passes disagree by more than 5 % once more, and one that still
disagrees is listed as `unstable` in its row: it was raced, and the fitter leaves its time
out. The run checks the identity reported by the measuring tuner against the analyzer and
writes the medians, protocol, sample and call counts, and identity to
`fit-races.jsonl.gz` in its output directory. Each run covers one GPU. A fit takes any number of
archives with distinct queries and a matching feature exporter for each architecture.

To test sensitivity to the preceding projection, run the **same calls** a second time
in a separate directory. For example, append `--round-before-bytes 8388608` to the
`--fit-races --round` command for an 8 MiB request. The usual request is the size
of the weight being timed. A smaller request moves part of the read from the
projection to the earlier eviction. The projection uses at most half the timer
buffer and reads whole turns of 32 KiB per SM (`filler_step`, `TuneTimer::filler`).
Zero still launches the producer and keeps the eviction. An explicit size is
recorded as `round_before_bytes` in the summary and each race. The collector
checks the tuner's response on every pass.

Use this as a sensitivity check. The fitter refuses these diagnostic rows in both
`--races` and `--rounds`. The same geometry can follow a normalization or a much
smaller projection in a captured graph. When the measured order flips, time the
actual round before promoting either schedule.

The [reproduction data](../../tools/bench/data/relative/README.md) hold the archives whose
SHA-256 digests head `src/ops/generic/relative_model.inc`: one archive a board under `races/` and
`rounds/`, all of one build's kernels; under `earlier/` those of the fit before; and the frozen
`train.jsonl.gz` of 10,176 groups from six development GPUs, which predates per-row identities and
is known by its bytes. The archives under `held/` are a board no fit has seen. Each JSON object has an integer `arch`,
an execution `query` and a `times_us` object keyed by route. For the byte comparison, use
Linux x86-64 Release host builds of each architecture with LightGBM 4.7.0 and NumPy, and
name the archives in the order of the header.

```sh
data=tools/bench/data/relative
python3 tools/bench/fit_relative_selector.py \
  $(printf -- '--races %s ' $data/races/*.jsonl.gz) \
  $(printf -- '--rounds %s ' $data/rounds/*.jsonl.gz) \
  --earlier $data/train.jsonl.gz \
  $(printf -- '--earlier %s ' $data/earlier/races/*.jsonl.gz) \
  $(printf -- '--earlier-rounds %s ' $data/earlier/rounds/*.jsonl.gz) \
  --host 75=build-75/tests/ninferno_route_analyzer_host \
  --host 86=build-86/tests/ninferno_route_analyzer_host \
  --host 89=build-89/tests/ninferno_route_analyzer_host \
  --host 120=build-120a/tests/ninferno_route_analyzer_host \
  --out reproduced.inc
cmp reproduced.inc src/ops/generic/relative_model.inc
```

The header also names a digest of the inputs the trees were grown on, an architecture each: those of
one race of every format, policy, width and kernel family. The probe of a start asks eight calls, so
a change of an input, a kernel's price for one, can leave the fit active on inputs it was not grown
on. The host test computes the digests again. Where one moved it replays the stored races
([`relative_replay.py`](../../tools/bench/relative_replay.py), half a minute) against the first
candidates of the fit, which `firsts/` beside the races holds, and says what to do:

- No group of a board, a band of widths, a format and a policy is over 1 % slower by the stored times:
  list the new digest in `relative_fit_aged.txt` with the reason.
- Some group is: fit again from the stored races, 40 minutes of a CPU and no GPU, and write the first
  candidates of the new fit (`relative_replay.py --write`).
- The change made a kernel faster or slower, so that the stored times are not its own: race those
  calls, and list the digest with what they say.

A fit holds the races of one build's kernels. After a change of some of them the calls of the
changed kernels are raced again, on every board, and `--earlier` and `--earlier-rounds` name the
archives of the former fit: they fill in the calls the new races do not hold, and the header of
the result says which archives these were. A time of an earlier build stays true of a kernel that
did not change, and the ranking compares the routes of one race, which were timed together.

The scope table of the result is the races' own: a format or width enters the fit by being
raced, and `--max-tokens` leaves wider races out, of every format or of the one it names. A
format needs races of the shapes its models have, under the policy they record. NVFP4 had
races of made-up shapes under 16-bit activations alone, no int8 kernel among them. Such a
fit lost 1 to 12 % by board to the best route on the calls of two to eight tokens of the
published checkpoints, 46 to 70 % on an RTX 2080 Ti. The stored one loses 0.1 to 1.4 % and
2 to 8 %.
A race of a shape served models run weighs
twice one that only spreads the geometry, and once more for every doubling of its layers, so
the fixed-size trees keep the order of the calls a server makes most. A race also weighs by
the square root of its best time (1 at 50 us, within 0.5 and 8): regret is summed time, and a
hundredth of the races holds a third of it. The races of the calls the ring tile takes before
the ranking count like the others: at a fifth of their weight the other calls lost as much on
seven boards held out one at a time (1.24 to 1.30 % of the served shapes' time against 1.23 %,
2.05 to 2.11 % of all against 2.15 %). Before a fit replaces
the stored one, the same command with `--validate board` or `--validate shape` scores every race with a fit that
never saw its board, or its projection shape at any width, and writes the summed-time regret
by architecture and width band beside the regret of the evidence choice on the same races.
`--validate model` holds out one served model of the census at a time: its projections are
scored by a fit that saw no race of their geometries (N and K), whatever the format, so
neither another quantization of the model nor the weight of its served shapes teaches the
fit its own examination. A race's time counts once a layer of its shape in the model, as
a round of the model makes the call, times the share of the race's width among the model's
calls of the shape where the census row carries `widths`. A model without them is named,
and its rounds count every raced width alike. This is the figure to quote for a model the
fit has not met; the regret on the fit's own races is not. The stored fit's tables are in
[DECISIONS 122](decisions.md).
`--test tools/bench/data/relative/held/races/89-ad106-2805.jsonl.gz` fits the given races and scores
the RTX 4060 Ti, a board none of them holds. `--test tools/bench/data/relative/holdout.jsonl.gz` does
so for the holdout's boards, by board.

The widths come from the served model itself: one server run a load, each with
`NINFERNO_PROJECTION_RECORD` and `NINFERNO_GRAPH_RECORD`, then

```sh
python3 tools/bench/relative_census.py widths --model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_S \
  projections-c1.txt graphs-c1.txt projections-c8.txt graphs-c8.txt
```

Both `relative_census.py calls` and `relative_board.py` append the recorded widths missing
from the grid. A positive share in any model of the shape adds one query for that shape and
width. The fit accepts 1 through 128 tokens. Widths outside that range are reported on stderr
and skipped. The original grid stays first so the collector can reuse complete chunks of an
earlier run. The host still checks admission and the collector skips frozen queries. New
queries only contribute to a fit once their timings are collected.

To time just the recorded widths missing from the base grid, generate the input for
`route_race.py --fit-races` with
`python3 tools/bench/relative_census.py calls --pci-id 0x2684 --extra-widths > extra.jsonl`.
This filters by width alone. Check for duplicate queries before combining timing archives.

Every load counts alike. The shares are the speculation profile's and the load's, not the
board's: at one, two, four and eight sequences an RTX 5090 and an RTX 4090 agreed to 3 % of
the calls (Qwen3.8-27B UD-Q4_K_S, Gemma 4 12B Q4_K_M), while one sequence puts 87 % of the
calls at 6 tokens and eight put half at 32.

Run `python3 tools/bench/check_relative_selector.py tools/bench/data/relative/holdout.jsonl.gz` for the frozen decisions
of the first fit. With `--host ARCH=PATH` for 86, 89 and 120 it scores the present builds: the
route each serves under `relative` first, which is the evidence walk's where the ranking leaves
the call, then the rest of its ranking. The held-out records add `board`, `group`, the executed
baseline `stock`, and the ordered candidate list `order`. Each `times_us` value contains three
independent medians. The lab replay uses the first two for selection and the third for scoring.
`top6_bound` is the best possible result within the six suggestions, computed with hindsight. The
`relative` column scores the first route of the order. In the frozen order that is the first ranked
candidate of every held case, calls outside the serving scope of its day included. These figures do
not measure service throughput.

With `--host`, read `coverage` before the losses in `groups`. A served route without an old
timing counts in `total` and `untimed` for its board, format and width, even on a board with
zero scored calls. `untimed_routes` counts them by schedule. `--require-complete` makes any such
gap a nonzero exit after the report. At be4cf0f8b, 2,488 of 4,000 calls use untimed ring
schedules. On the remaining 1,512 the route served loses 1.85% on average, Evidence 6.91%.
Two boards, RTX 5090 and RTX 5070 Ti, contributed races to the fit. On the others the scored
counts out of 800 each and mean losses are 296 and 1.37% (3080), 283 and 2.66% (3070), 278 and
1.04% (4060 Ti). A change in the scored subset can change these numbers on its own.

Add `--missing-dir gaps` to the host replay to write a new directory of inputs by PCI device ID.
For example, to check the plan on an RTX 4060 Ti build:

```sh
python3 tools/bench/route_race.py --fit-races --round --input gaps/2805.jsonl \
    --analyzer build/tests/ninferno_route_analyzer_host --output plan-2805 --plan-only
```

A fit race takes the launch-admitted menu from the native analyzer, including new families.
Frozen lists must still match that menu (a subset for a round). The tuner checks the actual
launch and the collector checks the build identity. Keep any new [round timings](#a-launch-as-a-round-runs-it)
separate from the original three passes. A fresh comparison needs all contenders under the same
protocol. Keep these examination queries out of the fit.

The stored order predates the cluster features. Preserve it as a control.
The cluster-aware fit of #1610 used 217,466 candidates from the same training groups.
On the unchanged 4,000 development replay cases it changed 3,921 lists.
The first choice's mean loss went from 1.8406% to 1.7508%. The two-pass
race among six choices went from 0.1661% to 0.0549%, with 3,994 cases
within 3% of the fastest measured schedule. The recorded Evidence mean loss
was 7.0261%. These replay results informed the design, so assess generalization
on separate, newly acquired runs.

Measure new kernel families before adding a descriptor. A future tile of a known family
can use its existing geometry descriptor when its launch and decoder semantics agree.
Hold out entire GPUs and shape groups, keep the same reference set for every policy, and
report both the mean per-case loss and the ratio of summed times. Record changes to greedy
outputs and check end-to-end workloads separately.

### Which calls cost one model the most

Use [relative_trace.py](../../tools/bench/relative_trace.py) with the exact model and
quantization whose width shares you recorded. This replays the current host without fitting
anything. The first command restricts collection to that model's observed calls.

```sh
model=unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_S
host=build/tests/ninferno_route_analyzer_host
python3 tools/bench/relative_trace.py --model "$model" --pci-id 0x2684 --calls > calls.jsonl
python3 tools/bench/route_race.py --input calls.jsonl --output measured \
  --fit-races --round --samples 15 --analyzer "$host" --tuner build/bench/ninferno_route_tune
python3 tools/bench/relative_trace.py --model "$model" --pci-id 0x2684 --analyzer "$host" \
  --races measured/fit-races.jsonl.gz > loss.json
```

Pass `--census FILE` to both trace commands for a local profile. To reuse an incomplete
collection, run the report with `--missing-input missing.jsonl`, race that file if nonempty
and repeat the report with a second `--races`. Use disjoint round archives of the same board
and kernel build. The initial call list uses only width shares. The report asks the host
about all in-range calls, including absent races. A profile that reserves a call for its own
kernel leaves no fit menu. Such calls count as `no_menu` and stay out of the retry file.
The host must match the recorded architecture, fit digest and timed menu.
Keep the source revision with the data. The fit digest excludes the ring tile's sources, so a
change to that kernel requires fresh timing even when the digest matches. Replace an incomplete
race for a given call before including a new one for that same call.

Each call weighs its layer count times its observed width share. Coverage divides the
scored weight by all known weight, including widths beyond the tuner's range. Shapes without
shares are listed separately. Missing times never count as wins. The report shows the scored
slice and the subset with no unstable routes. Within each, `within_3pct` is the share of
weight within 3% of the fastest timed candidate. Regret divides total weighted lost time by
total weighted best time.

Read `ranked` in descending weighted microseconds lost. `inside_us` is what choosing perfectly
among the initial route and the analyzer's static duel menu could save. `outside_us` is the
remaining loss to the fastest candidate. These are isolated projection times before startup.
A server can also time whole rounds, skip comparisons or reuse cached choices. Verify changes
on a live workload before drawing conclusions about throughput.

#### Does the preceding projection change the winner?

The report's `round_before_bytes` labels the [preceding projection](#a-launch-as-a-round-runs-it).
A null value means the archive omitted the override and used the usual weight size.
An explicit zero is a separate context. To check a second collection, for example one
made with `--round-before-bytes 0`, reuse the same host decisions:

```sh
python3 tools/bench/relative_trace.py --model "$model" --pci-id 0x2684 --analyzer "$host" \
  --races measured/fit-races.jsonl.gz --control-races control/fit-races.jsonl.gz
```

Repeat either archive option for disjoint calls in that context. Both sets must name the
same device and kernel build. The primary ranking, retry file and any capture costs use
only `--races`. In the host report, `contexts` compares complete menus on both sides.
`missing` gives each side's reason for exclusion (null for a complete side). Coverage uses
all known profile weight. `stable` excludes a pair if either menu has an unstable route.

In `scored` and `stable`, each side's `excess_us` sums weighted time lost by the host
choice against that side's fastest route. `other_winner_excess_us` instead prices the other
side's winner. Exact ties favour the cheapest transfer. `different_winners` counts calls
without a shared winner. `reversals_over_3pct` counts those where the other winner costs
over 3% more **in both directions**. See `pairs` for the individual times in microseconds.

#### Which routes actually ran

For each load and each build, start the server with fresh paths for
`NINFERNO_PROJECTION_RECORD` and `NINFERNO_GRAPH_RECORD`. The files append and graph
numbers restart in every process. Keep model, board, kernels, settings and prompts fixed.
Record the cache state and the timing and companion settings alongside each run. These
files identify the executed route, including decisions made at startup, but carry no
board, model or build identity and do not say why that route won.

Pass one pair of files per load, in the same order on both sides. A single set of
`--capture` arguments also works. The reader counts every graph replay in each supplied
file. For a serving-only experiment, save the measured window's start and stop with
`time.monotonic_ns()` on the Linux server. After clean shutdown, filter the graph file by
its first column in nanoseconds to exclude startup trials and warm-up. For example, with
two matched loads and a common census and race archive:

```sh
python3 tools/bench/relative_trace.py --model "$model" --pci-id 0x2684 --analyzer "$host" \
  --census live.jsonl --races measured/fit-races.jsonl.gz \
  --capture a/1/projections a/1/graphs --capture a/4/projections a/4/graphs \
  --compare b/1/projections b/1/graphs --compare b/4/projections b/4/graphs
```

With captures, `host` holds the offline prediction and menu analysis. The separate
`captured.before` and optional `captured.after` use generic decode routes in replayed
graphs only. The reader divides each fixed shape and width weight among its observations
by replay frequency. Each replay contributes the reciprocal of its load's replay count,
as in `relative_census.py widths`. The record lists distinct launches, so layer counts
still come from the census. A fused pair, ambiguous routes within one graph, unknown
lanes and untimed choices retain their share in `missing_by_reason`. Replayed calls
with no profile weight appear in `outside_profile`.

`captured.common` compares the smaller scored weight on each side at each matching
load, shape, width and recorded lane count. Within that weight each side retains its
observed route frequencies. Check coverage and the weight unique to each side before
reading `scored.saved_pct`, the reduction relative to the first arm. No overlap gives
a null percentage. `changes` lists gains and losses by absolute weighted microseconds.
These costs come from the same isolated projection races. They cannot price overlap,
companion prefetch or whole-round effects. Measure throughput separately.

### Held field measurements

Across 1,064 held generic projection calls, summed times exceeded the sum of the fastest
admitted routes by 1.91% for Evidence, 1.73% for the ranked head with Evidence fallback,
0.51% for the frozen service choice, and 0.01% for the measured table. Each distinct shape
per profile enters the sum once, without weighting by invocation frequency. The separate
paired service measurements below estimate throughput for the tested requests.

The field study ran with speculation **off** (`--spec none`) at decode widths 1 and 4, with
matching lane counts. The throughput results apply to those non-speculative workloads.
The measured table is not a default: its setup cost, occasional answer changes and
uncovered workloads make automatic rollout premature.

The primary engine build was `0f8a3c73c` with GCC 15.2, CUDA 13.4.92, Linux Release and native
architectures 80, 86, 89 and 120a. Of 59 assigned profiles, 57 completed on
22 physical devices across 13 GPU models and 24 weight sets from 17 repositories.
A profile fixes a physical device, server binary, exact source weights and concurrency (1 or 4).
Two downloads on one RTX 4090 failed SHA-256 verification. Those attempts have no timing.
Both model configurations completed on a different RTX 4090. Repeated devices and shapes
are correlated. The devices were a convenience sample of available single-GPU rentals.

Run the following command at the repository root to replay the aggregate projection
and held service results. The [archive](../../tools/bench/data/relative/README.md) contains complete
primary profiles, including rejected tables and unchanged decisions.

```sh
python3 -B tools/bench/shortlist/replay.py tools/bench/data/relative/field.jsonl.gz
```

For new runs follow the [service collector instructions](../../tools/bench/shortlist/README.md).
The inventory comes from real model startups. Isolated generic projections use generated
data and the graph or flushed protocol recorded per shape. Each timing pass uses seven
samples. The adaptive search screens the ranked head, Evidence and unscored admissions,
then expands uncertain calls. The table and service choice are frozen before four fresh
passes over the **entire admitted menu**. Regret is the route's median divided by the best
route median for that call, minus one. The minimum over noisy estimates can be optimistic.
The summed-time gap compares summed route medians with summed per-call minima.
Mean regret gives the same weight to each percentage loss.

| Policy | Calls | Summed time gap | Mean | P95 | Worst | Within 3% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Evidence | 1064 | 1.91% | 4.084% | 19.88% | 159.46% | 777 |
| Ranked head with Evidence fallback | 1064 | 1.73% | 2.518% | 13.13% | 159.46% | 862 |
| Frozen service choice | 1064 | 0.51% | 1.088% | 5.56% | 63.44% | 976 |
| Measured table | 1064 | 0.01% | 0.018% | 0.00% | 2.16% | 1064 |
| Evidence on scored calls | 690 | 1.38% | 3.782% | 17.90% | 128.34% | 511 |
| First ranked schedule on scored calls | 690 | 1.14% | 1.367% | 7.68% | 53.53% | 596 |

The scored subset excludes 374 calls without a ranked candidate. On the same
690 comparable calls, replaying the pre-cluster ranker (`1e03b5935`) gave
3.260% mean regret against 1.367% for the new head. The change improved
81 calls and worsened 39. Both used the same held times. The old ranker comparison is a separate analysis.
Scores apply only within a call. A new kernel still needs a legal descriptor, and a new family
needs measurements before its score can be trusted.

**Retrospective noise check.** Append `--audit-margin` to the replay command to keep
Evidence unless the table winner beat it in both directions of the calibration pair.
The log-time gain must exceed the larger of `log(1.02)` and three median absolute
deviations of the paired log shifts. This uses the full first sweep where available
and the initial probe pair for early exits. The comparison uses the archived winner
before service qualification. Each choice is fixed before scoring the four held passes.

This filter reduced changes from 479 to 313 and slower choices from 11 to zero in
these measurements. It retained 82.87% of the table's summed time savings over Evidence.
The gap to the fastest measured routes increased from 0.0095% to 0.3353%. The rule was
proposed after the study. It has no paired service or answer-quality result. The replay
keeps the original qualification and dispatch decisions unchanged.

**Noise floor.** The replay's `noise_floor` field holds two controls that compare a route
with itself. Neither changes a decision or a figure above.

* `projection` splits the four held passes into two halves. Evidence against Evidence
  differs by 0.09% in summed time (median 0.16% per call, 95th percentile 1.68%).
  A split-half oracle, the fastest route of one half scored against the fastest of the
  other, is charged a summed gap of 0.008% and a mean of 0.017% by noise alone. The measured
  table's 0.009% and 0.018% are therefore at the floor of this protocol, not a measured loss.
* `service` pairs the outer and the inner Evidence arms of the held blocks (EA, AE, AE, EA)
  in opposite time order, as the real comparison does. Across the 57 profiles the geometric
  mean is 0.9998 and the median absolute shift 0.06% (95th percentile 0.91%, worst 2.54%).
  One of the 29 accepted tables has a held gain no larger than its own Evidence shift.
  The placebo uses two pairs where the comparison uses four, and its arms are further
  apart in time, so it overstates the noise of the comparison somewhat.

**Service with speculation off.** Each qualification phase used two pairs of fresh processes,
with the arm order reversed between pairs. Screen and confirmation each used 16 distinct prompts.
The checks require an actual changed graph route, no lost correct answer, at least eight
correct Evidence answers in each pair, four speed wins and at least 0.5% geometric mean
gain in each phase. We then disabled trace collection, used another 16 prompts in four
paired blocks (EA, AE, AE, EA) and kept all complete profiles. Each arm warmed up for
24 tokens and timed 80 generated tokens per request. The server used greedy generation,
4,096 context, no speculation and no prefix reuse. Natural answers were scored separately
with limits of 80 tokens in qualification and 160 on the held panel.

The gate accepted 29 of 57 tables. On the untraced held set, with profiles weighted equally,
the geometric mean throughput change was +1.28% using every table and +1.07% using the frozen
choice. The frozen choice gained +0.85% across 54 profiles after excluding A100 SXM4 and +0.59%
across 47 profiles after excluding A100 SXM4 and RTX 3090. Giving each physical GPU equal weight
in the full cohort yielded +0.98% for the frozen choice. An Evidence fallback contributes a
ratio of one. To reproduce the exclusions, append `--exclude-gpu 'A100 SXM4'` to the replay
command, then also append `--exclude-gpu 'RTX 3090'` for the smaller cohort.

Estimated median table preparation time was 30.7 seconds, excluding validation and model loading.
Of 57 tested profiles, 29 saved time in the four-pair basket.
Among those, the median projected payback including timed qualification was
77.6 minutes of baseline service under the same mix.
This lower bound omits cold starts and grading. Rejected tables also incur setup costs.

| GPU | Profiles | Tables accepted | Calls | Mean Evidence gap | Mean table gap | Chosen service throughput change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A100 SXM4 | 3 | 3 | 64 | 13.07% | 0.072% | +5.08% |
| RTX 3060 | 2 | 0 | 13 | 1.32% | 0.015% | +0.00% |
| RTX 3070 | 3 | 1 | 24 | 3.12% | 0.065% | +0.79% |
| RTX 3080 | 3 | 1 | 30 | 0.71% | 0.000% | +0.30% |
| RTX 3090 | 7 | 7 | 142 | 7.24% | 0.025% | +2.65% |
| RTX 4060 Ti | 2 | 1 | 72 | 1.70% | 0.000% | +0.44% |
| RTX 4090 | 6 | 0 | 147 | 2.43% | 0.012% | +0.00% |
| RTX 5060 Ti | 2 | 1 | 69 | 2.55% | 0.010% | +0.92% |
| RTX 5070 | 3 | 1 | 52 | 1.28% | 0.001% | +0.29% |
| RTX 5070 Ti | 6 | 6 | 168 | 3.85% | 0.005% | +1.37% |
| RTX 5080 | 6 | 1 | 100 | 4.83% | 0.018% | +0.17% |
| RTX 5090 | 12 | 6 | 172 | 2.91% | 0.022% | +0.90% |
| RTX PRO 6000 WS | 2 | 1 | 11 | 1.48% | 0.000% | +0.32% |

For example, Qwen3.8 27B with one request changed by +9.33% on A100 SXM4 and
+4.16% on RTX 3090. On RTX PRO 6000 WS, gpt-oss 120B already had the best
measured schedules for all three eligible calls. That does not cover grouped experts.
Llama 3.3 70B on the same board changed by +0.64% at concurrency one.

**Quality and limits.** Across 3,648 paired held answers, the selected policy lost
0 and gained 0 correct answers. Longer tests exposed disagreements.
Of 8,712 additional paired short-answer observations it lost
4 and gained 7. The baseline was correct on
1,431 of these under strict grading. These trials include repetitions and length limits.

The separate public checks used all 1,172 ARC-Challenge test items and a preselected
128-item GSM8K test subset. Two repeats per policy used exact matches with natural stops.
Counts below reflect the frozen choice compared with Evidence. A persistent change requires
both repeats to agree within each policy. Variable-length generation is excluded from
the throughput claims. These additional checks are summarized separately from the compact replay.

| Test | Profiles | Profile-item pairs | Repeat 1 lost / gained | Repeat 2 lost / gained | Persistent lost / gained |
| --- | ---: | ---: | ---: | ---: | ---: |
| ARC-Challenge | 24 | 28,128 | 8 / 10 | 10 / 6 | 1 / 1 |
| GSM8K | 24 | 3,072 | 3 / 4 | 0 / 1 | 0 / 0 |

On Qwen4 35B at concurrency four, ARC item `Mercury_7221620` changed from correct to
a 64-token cutoff in both measured-table runs on one RTX 3090. On another RTX 3090
the accuracy change went the other way in both repeats. Even a repeat-stable disagreement
on one device does not establish a general quality effect. Keep exact mode for invariants.

### Models that do not fit the card (expert offload)

Under `--expert-offload auto` a MoE model keeps its routed experts in host memory and the most used of them
in a GPU cache. The ranking picks the dense projections of such a round. The grouped expert calls keep their
own selectors, and the copies of the missed experts over PCIe are outside any route policy, so the gain is
diluted. Two models were served on an RTX 4070 Ti SUPER (16 GB) with the engine of
[#1643](https://github.com/Brontir/NInferno/pull/1643): `--max-concurrency 4 --max-context 8192`, default
speculation, 80 prompts with 128 tokens generated for each, greedy, fresh servers in the order evidence,
relative, relative, evidence. The last column is the change of milliseconds a token against
`--route-policy evidence` on the same prompts, with its 95 % interval.

| Model | Experts in VRAM | Streams | Evidence, tok/s | Relative, tok/s | Milliseconds a token |
|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B UD-Q4_K_M | 5,121 of 10,496 | 1 | 95.3, 95.3 | 98.5, 98.5 | -2.6 % (-3.6 to -1.4) |
| the same, no speculation from 2 streams | | 4 | 141.3, 142.0 | 147.5, 147.6 | -4.2 % (-4.9 to -3.6) |
| Gemma 4 26B-A4B UD-Q4_K_XL | 2,944 of 3,840 | 1 | 169.6, 169.5 | 172.3, 172.4 | -1.8 % (-3.1 to -0.4) |
| the same | | 4 | 290.5, 289.6 | 290.2, 290.2 | +0.3 % (-0.6 to +1.2), not resolved |

## Checking the time of the route that runs

The ranking and the execution answer different questions. A policy can exclude the cheapest
candidate. A table can win the selection, and a workspace limit can change the launch again.
Use `ninferno_route_analyzer_host --execution --launch graph` (or
`ninferno-serve route-analyzer --execution --launch graph`) for one JSON object per line.
The host binary needs no CUDA device. The default launch mode is `stream`. Use the same build,
route tables and launch protocol as the run being checked.

```jsonl
{"pci_id":10114,"format":"q4k","n":4096,"k":4096,"tokens":24,"lanes":4}
{"pci_id":10114,"format":"q4k","n":4096,"k":4096,"tokens":24,"lanes":4,"workspace_bytes":0}
{"cc":89,"sms":60,"driver":{"sm_clock_khz":2610000,"memory_clock_khz":10501000,"memory_bus_bits":192,"l2_bytes":50331648},"format":"q4k","n":4096,"k":4096,"tokens":24}
```

* `pci_id` is a JSON integer (10114 is 0x2782). Optional `subsystem_id` and `global_bytes`
  describe board variants and memory slices. An unknown or absent id requires `cc` and `sms`.
  Supply nominal driver attributes as in the third line. The core class builder resolves registry
  facts and quantizes unknown clocks on the normal facts grid. The memory clock is half the pin
  data rate. No live clocks or user timings enter the calculation.
* `format` accepts a route-table spelling or a canonical format name. Defaults are
  `epilogue="store"` (also `add`, `swiglu`), `policy="a8"` (also `a16`, `a4`),
  `lanes=0` (unscoped, like route-tune), `prefill=false`, `parent_rows=0` (no parent) and
  ample workspace. Explicit `null` means no workspace object, zero means an exhausted workspace.
  SwiGLU takes the output row count. The stored weight has twice as many rows. The model assumes
  aligned contiguous activations and the converter's default weight layout.
* `asked` and its evidence come from the selector after the no-workspace rule. `executed` is
  what the launch resolver returns, including any `demotion`. For an analyzer-priced MMQ call,
  `mmq_columns` is the width picked by the launch table, which can differ from T.
  This is a prediction of the path,
  before a possible device launch failure. `rank_first` and `rank_ns` are the unconstrained
  ranking under the same launch mode. They never fill a missing execution price.
* `ns` is a single projection estimate. `source=analyzer` uses the resolved route's model at
  T <= 32. `selector` is a separate graph-only planning estimate for that schedule. It can
  include fitted terms and omit launches. `unavailable` gives a null price and a reason.
  A malformed row gives an error object, the batch continues and the process returns 2.
* `facts` describes the board inputs only. `latency_transferred` indicates an inferred chip or
  borrowed DRAM curve. `sm_rate_transfer_refuted` flags a failed warp-inflight ring check on
  another board of this architecture. False includes untested architectures.
  `cold_weight_ns` assumes one read of the stored payload at nominal bandwidth. Cache reuse,
  rereads and preparation can change this. Unknown architectures retain that reference when
  the bus is known, without a route or a point prediction.

### Comparing admitted alternatives

Set `"compare":true` on a projection. For example, try both of these with `--launch graph`.

```jsonl
{"pci_id":10114,"format":"q4k","n":4096,"k":4096,"tokens":24,"compare":true}
{"pci_id":10114,"format":"q4k","n":4096,"k":4096,"tokens":24,"compare":true,"workspace_bytes":0}
```

`comparison.candidates` joins offers from the unconstrained ranker, the selector's cost model
and the resolved execution. It does not enumerate every compiled kernel. Each offer goes
through admission and launch resolution with the query's policy, layout and workspace. A
demoted offer names its actual launch and has no price. Prefill also requires the same
summation order. For decode, `same_summation` is null across routes. Register MMA can change
the way it adds min terms with tile width. The prefill equivalence test would be unsafe there.

`minimum_route` and `minimum_ns` compare only the `priced` offers. A graph comparison may mix
the two price sources. The minimum need not preserve arithmetic, be numerically qualified or
have a measured time. Check those separately. An empty comparison with a top-level reason
means the execution itself lacked a prerequisite. Nothing in this report changes dispatch.

The optional `residency` on a classic W4A8 candidate is an independent timing hypothesis.
It requires the standalone A8 case, whole row tiles, one token tile, one resident block per
SM, matching loop counts, no spills and an SM rate whose transfer has not been refuted.
It counts activation quantization and both launches once. For each full wave and the tail,
it takes the larger of the estimated critical path and the sum of the memory and compute
bottlenecks. The two constituent maxima use bus vs. SM time and issue vs. tensor time.
The model assumes cold weights, cached quantized activations and serialized waves. It can
overstate boundary jumps. It never replaces `ns` or participates in the minimum.

### Forecasting a selected projection

Use `"finite_launch":true` for the experimental offline forecast. Pass the serving
policy explicitly. The output head can use A16 while the rest of the model allows A8.

```sh
echo '{"pci_id":10114,"format":"q6k","policy":"a16","n":248320,"k":2048,"tokens":4,"finite_launch":true}' |
  ninferno_route_analyzer_host --execution --launch graph
```

* `ns` remains the execution price. `finite_launch_ns` reports a second physical
  estimate rounded to nanoseconds. Both are available for the selected route and,
  with `compare`, for eligible alternatives. The minimum uses only `ns`.
* `forecast_ns` is for the selected call only. `forecast_method` indicates
  `transfer`, `finite_launch`, `execution` or `unavailable`. Without a supported
  fit the estimate falls back to the physical model, or the execution price if
  unchanged. Missing timing inputs still produce null. No forecast changes the
  selector, a route table, speculation or the separate request estimate in `--plan`.
* Non-clustered register MMA exposes a prologue and drain. It accounts for 32-byte
  sectors in a row visit and tries partial overlap of the memory dependence and the
  bus wave with one warp on K. R8 adds the exposed single-round drain. Classic W4A8
  counts partial overlap across waves, outside-loop stalls and possible header and
  plane-stride pressure. The sector, overlap and alias rules are hypotheses. They
  do not measure physical cache transactions. An explicit full parent and enough
  workspace preserve the W4A8 wave estimate after resolving the actual lanes.
* The transfer step fits log(measured / finite) by family. Its 42 inputs include
  relative weight time, grid and tile sizes, epilogue, format, nominal bandwidth
  per SM clock and reference frequency. The fit has no PCI or checkpoint key.
  The correction is capped at a factor of 1.6 in either direction. It is an
  empirical duration, with no guaranteed floor or error bound. See `transfer.inputs`
  and `transfer.family` when applicable. It can extrapolate on a new architecture,
  unusual geometry or operating point. Unsupported variants, including prefill,
  sliced parents, lab profiles, cluster schedules and widths over 32, keep the
  underlying estimate. For an unimplemented launch use the work or prototype
  interface below. It provides only the bounds justified by the declared work.

Replay a server's last startup decisions with the recorded PCI id and intended
round lanes. Omitting `--analyzer` emits JSONL queries. An audit checks the requested
route at each recorded width and reports demotions or missing prices separately.

```sh
python3 tools/bench/execution_trace.py --log samples.jsonl --pci-id 0x2782 \
  --tokens 1,4,8,16 --lanes 1 --launch graph --analyzer "$HOST89" --finite-launch
python3 tools/bench/check_execution_prices.py --analyzer "$HOST89" --policy a16 \
  --launch recorded --finite-launch --details --shapes heads.txt --points 1,4,8,16,24,32 \
  --selected s1.csv s2.csv s3.csv --routes r1.csv r2.csv r3.csv
```

Use a matching release build. Host-only builds can omit dense tuning authorities.
`check_execution_prices.py` prices passes selected under `--route-policy evidence` only.
The tuner names its policy in every run id (`-policy.<name>`); for passes of an earlier
tuner, whose run ids name none, say which policy selected them with `--unlabelled-policy`.
A warm-up inventory gives unique problems and selector answers. It does not record
the number of times a projection ran or prove the launched schedule. A timing
sweep can also flush a large weight and use a stream even when the server uses
a graph. Report those cases separately. Compare the same policies, protocols
and executed schedules. WAPE divides the sum of absolute time errors by total observed
time on that same intersection. The checker uses nearest-rank p95.

#### Reproducing the transfer fit

The [training table](../../tools/bench/data/execution/transfer.csv) contains
8,412 synthetic observations on RTX 3060, 3090, 4060 Ti, 4070 Ti, 4090, 5060 Ti and
5080. Each row groups the token widths, matched selections and median nanoseconds
for one problem, policy and launch. The development sweep used 285 shapes on two
Ada boards, plus 60 body and 20 output-size probes on all seven boards. Exact
duplicates use the development sweep. Each pass took nine samples per selection,
with two passes on the local 4070 Ti development sweep and one elsewhere in this fit.
No model timings or decisions on the user's GPU enter inference. The fit uses
8,194 supported observations and skips 218 without transfer features.

Use host binaries built for SM 89, 86 and 120a. Cluster schedules in particular
require matching build support. The fitter verifies every recorded selection,
then runs eight reweighted ridge solves with a 0.1 log-residual threshold and
diagonal penalty 3. It reads the feature vector and physical estimate, ignoring
the current fitted prediction. Regenerate and compare before replacing the header.

```sh
python3 tools/bench/fit_execution_transfer.py --analyzer "$HOST89" \
  --for-cc 86="$HOST86" --for-cc 120="$HOST120A" > /tmp/execution_transfer.h
cmp /tmp/execution_transfer.h src/ops/generic/execution_transfer.h
```

#### Checking transfer on held-out GPUs

The [evaluation table](../../tools/bench/data/execution/holdout.csv) uses the same
schema as the fit. Run the following check on the matching builds. It rejects
overlap in PCI id or (N, K), a different executed schedule and missing prices.

```sh
python3 tools/bench/validate_execution_transfer.py --analyzer "$HOST86" \
  --for-cc 120="$HOST120A"
```

The test used 38 projections at widths 2, 3, 6, 9, 12, 15, 20 and 28 per GPU.
Twelve keys came from a Qwen3.5 2B server startup. The other 26 came from tensor
headers for Qwen3.5 4B and 9B, Qwen3.8 27B and Gemma 4 12B and 31B. Gemma gates
use the SiLU benchmark as a geometry proxy for GeGLU. The same projection sets
were examined in development on other boards and widths. The evaluation GPUs
were held out until the fit was frozen.

A selected-only route-tune sweep used random weights, evidence policy, no round
lanes and three separately shuffled passes of nine samples per case. The table
stores the median of the three medians. These are isolated projection times.
A request can repeat a projection, slice the output head or skip it entirely.

| Cases | Count | Median APE, ns → forecast | WAPE, ns → forecast |
|---|---:|---:|---:|
| All | 912 | 11.25% → 7.25% | 64.28% → 12.44% |
| Graph, body | 768 | 9.89% → 7.01% | 12.35% → 8.66% |
| Flushed stream, head | 144 | 26.22% → 8.33% | 77.02% → 13.37% |
| RTX 3070 | 304 | 11.65% → 7.87% | 71.98% → 16.10% |
| RTX 3080 | 304 | 14.68% → 7.55% | 56.56% → 11.96% |
| RTX 5070 Ti | 304 | 8.72% → 5.55% | 58.95% → 5.63% |
| W4A8 subset | 18 | 7.94% → 15.38% | 10.11% → 12.00% |

Nearest-rank p95 fell from 48.36% to 27.97%. Large output heads dominate WAPE.
All 18 W4A8 cases were Qwen3.5 2B at widths 20 and 28. Eight retained the old
price. Keep this regression visible when comparing further versions. A new
fit informed by this table needs a fresh test on other hardware.

### Measuring a missing timing profile

An identified GPU can have a matching kernel snapshot and still return `missing_timing_facts`.
To investigate it offline, collect the existing ISA, launch, warp-inflight, row, loaded-latency
and line probes on **one whole board**. Keep the six original text files together. For example,
the A100 SXM4 40 GB (PCI 0x20b0) uses `isa_probe_80.txt`, `launch_probe_80.txt`,
`warp_inflight_80.txt`, `rowprobe_80.txt`, `latload_ga100.txt` and `lineprobe_ga100.txt`.

The example inputs are from one 300 W, non-MIG board, CUDA 13.4.92, driver 615.71.09.
The PCI bus address was normalized consistently across the three probe headers. The
optional PDL node timer did not establish a queued series. The example uses ordinary
launches. The files are offline test inputs outside the production facts tables.

```sh
python3 tools/bench/execution_profile.py --pci-id 0x20b0 \
  --inputs tools/bench/data/execution/ga100-20b0 --output profile.json
echo '{"pci_id":8368,"format":"q4k","n":4096,"k":4096,"tokens":24,"compare":true}' |
  ninferno_route_analyzer_host --execution --launch graph --lab-timing profile.json
```

The importer checks board identity, probe grids and units before deriving the curves.
Preserve any reported probe waivers with the results. The header alone cannot authenticate
a run or establish the PCI product id. Use only a profile generated from trusted lab data.
The reader checks the registry, architecture, SM count and snapshot, rejects board overrides
and partial devices, and refuses to replace existing timings. Only projections on that
stock SKU can use the profile. The output says `timing_source=lab`. Selector fallback is
disabled. Without independently established narrow-load facts, R8 and GGML vector prices
remain absent. No profile is installed, discovered automatically or consulted by the engine.

### A kernel before it exists

Add a `prototype` to a projection to compare a proposed tile with the resolved `product`.
Or supply a list of serialized launches as `work` to study a different computation.

```jsonl
{"pci_id":10114,"format":"q4k","n":4096,"k":4096,"tokens":24,"prototype":{"rows":96,"tokens":20,"step_k":192,"pipe":"s8","warp_instructions_per_step":400}}
{"pci_id":10114,"work":[{"dram_bytes":504000},{"ctas":61,"bf16_ops":6100000,"warp_instructions":122000}]}
```

The first example is hypothetical. The tile specifies output rows, token columns, K per step
and native `bf16` or `s8` arithmetic. Edge tiles issue in full. An optional warp instruction
count covers all warps of one CTA per K step. The same geometry calculation reads declared
tiles from supported schedules. For W4A8 and I8, unambiguous snapshots supply loop counts,
including producer warps and additional integer MMAs. Unsupported variants omit the product
or individual counts. These terms cover only the main product. The top-level price always
refers to the selected execution, independent of the prototype.

For `work`, give **totals per launch**. Count a tensor multiply-add as two operations and
an `fp32_fma` as one. `dram_bytes` must describe DRAM traffic. A logical load can hit in cache.
The nominal rate uses the busiest SM's share of a uniform grid, including its last partial wave.
Omit `ctas` for ample parallelism. `ideal_ns` is the maximum of the supplied terms in a launch,
summed across launches. A missing rate leaves the total null and preserves independent terms.
This calculation omits launch cost, stalls, spills and scheduling losses. It cannot certify
kernel legality, numerical accuracy or a speedup. It never changes production selection.

Supply `resources` on a prototype or a work item to check a proposed launch before coding it.
`threads` counts threads per block and `registers` is the compiler's register count per thread.
Static and dynamic shared memory are bytes per block and default to zero. Set
`dynamic_shared_opt_in` only for a kernel that opts in to the larger limit.

```jsonl
{"pci_id":10114,"work":[{"ctas":61,"s8_ops":2000000,"resources":{"threads":256,"registers":112,"dynamic_shared_bytes":65536,"dynamic_shared_opt_in":true}}]}
```

`geometry.sm_rounds` gives one block per SM per round. `waves` uses the full resident capacity,
and `last_wave_fill` is the occupied fraction of the final wave, including 1 for a full wave.
Residency never multiplies an SM's throughput. Hard resource violations and unknown limits
both suppress the aggregate work estimate. Inspect `geometry.status`, its `reason` and
`missing_rates` for the individual constraints. Independent arithmetic and traffic terms
remain available even when the kernel could not launch as specified.

### Comparing with a real run

Collect three passes on the same board with `--decode-only 1 --a8-candidates 1 --graph 1
--route-policy evidence --points 9,16,24,32 --samples 9` and an AllowA8 shapes file.
The checker keeps Store, residual addition and SwiGLU separate even at identical sizes.
Use `--routes-out r1.csv --selected-out s1.csv` and distinct paths on subsequent passes.
Time single-copy weights separately with `--graph 0` and score them with `--launch stream`.

```sh
python3 tools/bench/check_execution_prices.py --analyzer build/tests/ninferno_route_analyzer_host \
  --selected s1.csv s2.csv s3.csv --routes r1.csv r2.csv r3.csv \
  --shapes grid.txt --points 9,16,24,32 --launch recorded --residency --details
```

Use full, stock boards. The checker verifies the chip and SM count, but the CSV lacks memory
partitions and subsystem ids. It joins each selection to its measured route, takes the median across passes and
reports coverage and absolute relative error by source. Paired errors use the intersection
of priced cells. `disagreements` isolates cells where the first ranked route differs from the
one measured. Missing cells, protocol changes within a cell and execution mismatches fail
the comparison. `--launch recorded` groups cells by the actual timer. It uses graph prices
for graph replays and stream prices for copies, flushed and warm timings. Even a graph sweep
can flush a large weight when the timer cannot rotate a second copy.

`--residency` compares alternative estimates only for the selected route. `paired_execution`
and `paired_residency` use the intersection. `trial_on_priced` retains every originally
priced case, substituting the wave estimate where available. `all_estimates` also counts
estimates outside the intersection. To check a missing board profile instead, replace
`--residency` with `--lab-timing profile.json`. This disables selector-price fallback.
These are timing errors. Selection regret still requires the qualified alternatives below.

## How it was measured

- `ninferno-serve route-tune` (the `ninferno_route_tune` tool) `--shapes tools/bench/data/route_regret/shapes.txt --samples 7
  --a8-candidates 1 --out /dev/null --routes-out routes_pN.csv --selected-out sel_pN.csv`, three
  passes (N = 1, 2, 3), on a release build of the commit. Each pass writes every candidate's
  median and the production pick. The ten shapes are the golden shapes of the two lab models'
  q4_K and q6_K matrices (store and SwiGLU), at the tool's default widths: 190 scored cases per
  board, T 1..512 (1-8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512; the default widths since decision 104
  are 1-8, 12, 16, 24, 32, 48, 64 and 128). The 1024-8192 rows
  belong to the prefill profile and are left out of the scoring. A decode or verify
  sample (T <= 16) is one call on each of ceil(max(2 x L2, 128 MiB) / the shape's weight bytes)
  weight copies (`--rotate`, on by default), clamped to 1..64, so the count differs by shape; the
  q6_K 248320 x 4096 weight, larger than that span, runs from one copy. A wider sample is one call
  after the tuners' L2 read flush.
- No other job on the GPU during the passes (a queue holder, the stand lock, no compute process).
- Regret is the extra time of the pick over the best observed route, summed over a band's cases
  (time-weighted). "Best observed" is the best qualified candidate in the sweep, not a global
  optimum.
- Bands (T): decode 1-8, verify 9-16, narrow 17-32, wide 33-128, batch129 129+ (batch129 is empty in a run at the tool's
  default widths since decision 104: the widest is 128).
- Scoring, per board:
  - `regret_bands.py --routes routes_p1.csv routes_p2.csv routes_p3.csv --selected sel_p1.csv
    --board <board> --qualified <text> --pick selected|model --json ...` gives the band tables;
  - `regret_collect.py --selected sel_p1.csv sel_p2.csv sel_p3.csv --routes routes_p1.csv
    routes_p2.csv routes_p3.csv --board <board> --model qwen3.5-9b+gemma4-12b-dense
    --selector-revision f24d0079 --build-id a5-f24d0079-<board> --holdout board --qualified <text>
    --pci-id <id> > regret.json`, then `selection_regret.py regret.json > report.json`, gives the
    report by regime x authority. The ridge comes from the board's PCI id.
- The summary JSON is those two outputs with the per-case rows and the GPU UUIDs left out.

## Qualification and holdout

- The candidates are qualified by a full ctest of master on each build set, not at f24d0079
  itself (the summaries' `legacy_qualification`). For sm_70, sm_86 and sm_120a that run is
  752bae56, and 752bae56..f24d0079 is #768 alone, which changes kernel-facts data, no kernel
  source: the candidates measured are the code that was qualified. For sm_89 it is f24d0079.
  **For sm_75 (RTX 2080 Ti) it is 65e573fd, and the commits after it change kernel sources
  (ggml_mmq, ggml_vec): its candidates were not qualified at the measured revision.** Its regret
  is dominated by the cost-model error of #781 either way, but read its per-route numbers with
  that caveat until a sweep at a qualified revision replaces them.
- `holdout: board` is the tools' default label, and no `fit_boards` were declared, so `passed`
  does not establish a board holdout. Production answers here include route-table and dense-tune
  entries measured on the board itself, and the selector carries constants fitted on named lab
  boards. These are regrets of the selector as shipped, not out-of-sample results.

## Scope, and what it does not cover

Narrower than #614's PR-A5 plan:
- Only q4_K and q6_K, and only the AllowA8 decisions are scored. The A16-policy and other-format
  regret is not here.
- No shapes recorded from the lab models (`NINFERNO_ROUTE_RECORD`).
- T to 512 only: the plan asks for `--points` covering 17..2048.
- The commands above are now one script, `tools/bench/regret_job.sh` ([below](#the-regret-job)).
- The per-case rows, which `route_table_prune.py` (PR-F3) reads, are not committed. They stay in
  the sweep's CSVs on the stands (`docs/maintainer/sweep-archive.md`).

Each is a follow-up box on #614.

## Production pick (S)

| board | decode | verify | narrow | wide | batch129 |
|---|---:|---:|---:|---:|---:|
| RTX 2080 Ti | +19.6% | +1.0% | +179.7% | +297.8% | +343.2% |
| Quadro GV100 | +11.9% | +3.6% | +41.5% | +3.8% | +0.0% |
| RTX 3060 | +4.8% | +1.5% | +0.0% | +0.2% | +0.1% |
| RTX 3090 | +2.9% | +2.6% | +0.8% | +1.2% | +0.1% |
| RTX 4060 Ti | +1.0% | +2.6% | +2.3% | +1.1% | +0.4% |
| RTX 4070 Ti | +1.6% | +1.1% | +8.0% | +0.2% | +0.7% |
| RTX 4090 | +1.1% | +1.8% | +7.5% | +1.4% | +0.2% |
| RTX 5070 Ti | +3.9% | +2.1% | +9.2% | +2.6% | +1.9% |
| RTX 5090 | +3.1% | +2.2% | +2.0% | +0.4% | +1.2% |

## The cost model's own pick (M, T >= 17)

| board | narrow | wide | batch129 |
|---|---:|---:|---:|
| RTX 2080 Ti | +179.7% | +297.8% | +343.2% |
| Quadro GV100 | +67.5% | +221.4% | +853.4% |
| RTX 3060 | +0.0% | +0.2% | +0.1% |
| RTX 3090 | +0.8% | +1.2% | +0.1% |
| RTX 4060 Ti | +2.3% | +1.1% | +0.4% |
| RTX 4070 Ti | +8.0% | +0.2% | +0.7% |
| RTX 4090 | +7.5% | +1.4% | +0.2% |
| RTX 5070 Ti | +9.2% | +2.6% | +1.9% |
| RTX 5090 | +2.0% | +0.4% | +1.2% |

At T >= 17 the cost model is the authority for these A8 cases on every board but the GV100, so M
equals S there. On the GV100 the `volta-tiled` rule decides, and it is what keeps S far below M.

## By regime and authority

`median`, `p95` and `max` are per-case regrets of the production pick within each group.
`evidence` says where the authority's choice came from (`ranker`: the selector's own ranking;
`measured` / `borrowed`: a table entry measured on this board or another).

| board | regime | authority | cases | evidence | median | p95 | max |
|---|---|---|---:|---|---:|---:|---:|
| RTX 2080 Ti | decode T<=4 | dense-tune | 2 | measured 2 | +0.0% | +0.0% | +0.0% |
| RTX 2080 Ti | decode T<=4 | r8-rules | 9 | ranker 9 | +0.0% | +3.3% | +3.3% |
| RTX 2080 Ti | decode T<=4 | vec-rule | 29 | ranker 29 | +9.1% | +70.8% | +71.3% |
| RTX 2080 Ti | verify T5-16 | mmq-verify-rule | 20 | ranker 20 | +0.0% | +42.8% | +42.9% |
| RTX 2080 Ti | verify T5-16 | rmma-rule | 20 | ranker 20 | +0.0% | +17.5% | +18.4% |
| RTX 2080 Ti | verify T5-16 | route-table | 20 | measured 20 | +0.0% | +0.0% | +0.0% |
| RTX 2080 Ti | T>=17 below ridge | cost-model | 50 | ranker 50 | +121.4% | +352.9% | +389.8% |
| RTX 2080 Ti | T>=17 above ridge | cost-model | 40 | ranker 40 | +219.8% | +442.1% | +470.1% |
| Quadro GV100 | decode T<=4 | r8-rules | 10 | ranker 10 | +0.7% | +6.3% | +6.3% |
| Quadro GV100 | decode T<=4 | vec-rule | 30 | ranker 30 | +3.5% | +34.5% | +37.4% |
| Quadro GV100 | verify T5-16 | volta-hmma | 60 | ranker 60 | +0.2% | +20.2% | +40.8% |
| Quadro GV100 | T>=17 ridge unknown | volta-tiled | 90 | ranker 90 | +0.0% | +118.2% | +163.5% |
| RTX 3060 | decode T<=4 | r8-rules | 10 | ranker 10 | +0.0% | +8.7% | +8.7% |
| RTX 3060 | decode T<=4 | vec-rule | 30 | ranker 30 | +4.6% | +23.9% | +25.1% |
| RTX 3060 | verify T5-16 | rmma-rule | 36 | ranker 36 | +0.0% | +17.1% | +18.3% |
| RTX 3060 | verify T5-16 | route-table | 24 | measured 24 | +0.0% | +0.0% | +0.0% |
| RTX 3060 | T>=17 below ridge | cost-model | 40 | ranker 40 | +0.0% | +2.0% | +15.4% |
| RTX 3060 | T>=17 above ridge | cost-model | 50 | ranker 50 | +0.0% | +4.5% | +7.8% |
| RTX 3090 | decode T<=4 | r8-rules | 10 | ranker 10 | +0.0% | +8.4% | +8.4% |
| RTX 3090 | decode T<=4 | vec-rule | 30 | ranker 30 | +2.9% | +32.5% | +56.1% |
| RTX 3090 | verify T5-16 | rmma-rule | 36 | ranker 36 | +6.0% | +28.3% | +28.7% |
| RTX 3090 | verify T5-16 | route-table | 24 | borrowed 12, measured 12 | +0.0% | +19.6% | +20.6% |
| RTX 3090 | T>=17 below ridge | cost-model | 40 | ranker 40 | +0.3% | +29.6% | +42.9% |
| RTX 3090 | T>=17 above ridge | cost-model | 50 | ranker 50 | +0.0% | +15.2% | +22.0% |
| RTX 4060 Ti | decode T<=4 | r8-rules | 10 | ranker 10 | +0.0% | +1.0% | +1.0% |
| RTX 4060 Ti | decode T<=4 | vec-rule | 30 | ranker 30 | +3.1% | +12.1% | +13.8% |
| RTX 4060 Ti | verify T5-16 | rmma-rule | 30 | ranker 30 | +2.0% | +14.0% | +21.1% |
| RTX 4060 Ti | verify T5-16 | route-table | 30 | borrowed 12, measured 18 | +0.0% | +24.5% | +25.2% |
| RTX 4060 Ti | T>=17 below ridge | cost-model | 60 | ranker 60 | +0.0% | +10.1% | +26.3% |
| RTX 4060 Ti | T>=17 above ridge | cost-model | 30 | ranker 30 | +0.0% | +4.1% | +4.5% |
| RTX 4070 Ti | decode T<=4 | r8-rules | 10 | ranker 10 | +0.0% | +1.7% | +1.7% |
| RTX 4070 Ti | decode T<=4 | vec-rule | 30 | ranker 30 | +0.4% | +11.5% | +14.2% |
| RTX 4070 Ti | verify T5-16 | rmma-rule | 30 | ranker 30 | +4.7% | +26.7% | +28.2% |
| RTX 4070 Ti | verify T5-16 | route-table | 30 | measured 30 | +0.0% | +0.0% | +0.1% |
| RTX 4070 Ti | T>=17 below ridge | cost-model | 60 | ranker 60 | +0.0% | +47.5% | +60.4% |
| RTX 4070 Ti | T>=17 above ridge | cost-model | 30 | ranker 30 | +0.0% | +6.2% | +10.6% |
| RTX 4090 | decode T<=4 | r8-rules | 10 | ranker 10 | +0.0% | +1.6% | +1.6% |
| RTX 4090 | decode T<=4 | vec-rule | 30 | ranker 30 | +3.2% | +15.7% | +30.1% |
| RTX 4090 | verify T5-16 | rmma-rule | 30 | ranker 30 | +0.0% | +25.9% | +26.7% |
| RTX 4090 | verify T5-16 | route-table | 30 | borrowed 12, measured 18 | +0.0% | +31.4% | +32.6% |
| RTX 4090 | T>=17 below ridge | cost-model | 60 | ranker 60 | +0.0% | +34.8% | +68.0% |
| RTX 4090 | T>=17 above ridge | cost-model | 30 | ranker 30 | +0.0% | +11.0% | +14.7% |
| RTX 5070 Ti | decode T<=4 | r8-rules | 10 | ranker 10 | +2.6% | +9.3% | +9.3% |
| RTX 5070 Ti | decode T<=4 | vec-rule | 30 | ranker 30 | +10.3% | +58.7% | +76.1% |
| RTX 5070 Ti | verify T5-16 | rmma-rule | 30 | ranker 30 | +6.4% | +32.1% | +32.1% |
| RTX 5070 Ti | verify T5-16 | route-table | 30 | measured 30 | +0.0% | +0.0% | +0.0% |
| RTX 5070 Ti | T>=17 below ridge | cost-model | 50 | ranker 50 | +0.0% | +26.7% | +61.5% |
| RTX 5070 Ti | T>=17 above ridge | cost-model | 40 | ranker 40 | +0.0% | +5.5% | +8.5% |
| RTX 5090 | decode T<=4 | r8-rules | 10 | ranker 10 | +0.0% | +13.8% | +13.8% |
| RTX 5090 | decode T<=4 | vec-rule | 30 | ranker 30 | +10.4% | +53.1% | +97.4% |
| RTX 5090 | verify T5-16 | rmma-rule | 30 | ranker 30 | +0.0% | +26.9% | +36.3% |
| RTX 5090 | verify T5-16 | route-table | 30 | borrowed 6, measured 24 | +0.0% | +0.4% | +0.4% |
| RTX 5090 | T>=17 below ridge | cost-model | 60 | ranker 60 | +0.0% | +33.3% | +50.0% |
| RTX 5090 | T>=17 above ridge | cost-model | 30 | ranker 30 | +0.0% | +5.8% | +11.1% |

## Table exit metric (#616 step 9)

The report's `table_exit` gives one entry per board. It is the number to watch over releases for
whether the measured tables are still needed.
- `answered_by` and `share` count the board's cases by the kind of answer. The kind comes from
  the case's evidence:
  - `table`: measured on this board;
  - `carried`: borrowed, carried or transferred from another board;
  - `priced`: the cost model's ranking;
  - `rules`: any other rule or fallback of the selector;
  - `pin`;
  - `unknown`: a collection without the columns, or an evidence name the tool does not know.
- Of the board's measured overrides (`route-table`, `dense-tune`, `dense-tune-prefill-band`, the
  ones `route_table_prune.py` prunes), the report splits them three ways:
  - `caught_up`: the ranker's route is within the resolution of the override's (5 % by default,
    `--resolution` there, `exit_resolution` here);
  - `holds`: the ranker's route is still slower;
  - `unscored`: the case has no ranker time.
- `exit_share = caught_up / (caught_up + holds)`. It counts cases, not table entries.

As the cost model improves, `exit_share` rises toward 1. `route_table_prune.py` may then delete
an entry whose cases all caught up; it keeps one for its other reasons too (a claim, a borrower,
a prefill range, an uncovered segment). A route table keys its entries by compute class, not by
policy (`route_table.cpp` `compute_class`): a k-quant's `a16` entry answers both the fast mode's
calls (AllowA8, the `a8` cases of `regret_job.sh`'s default `A8_CANDIDATES=1`) and the exact
mode's (A16Only, `a16` cases, `A8_CANDIDATES=0`). The tool reads a case against the entry of its
class and prunes the entry only when the cases of both policies clear it, so it takes the two
jobs' reports of one build together (`route_table_prune.py fast.json exact.json --table ...`).
Every entry of the board's own table is a measured override, with `tuned_on` (a dense tuner
cache's) or without it (a `route_tune` sweep on that board): the selector reports both as
measured evidence. A board whose `table` share stays high while its `exit_share` is low still
rests on its own measurements. The committed reports above were collected before the metric
existed. They carry no per-case rows, so the first numbers come with the next regret run (#620
step 10).

## What it found

- **Turing (#781, #786):** the A8 routes were never priced (the gate read BF16-native MMA, not
  int8 MMA), and Turing's BF16 rate was a fitted 1536 against the spec's 512. With the fix, the
  host prediction of the 2080 Ti's A8 regret is at most +0.3 %. Open items: #789.
- **Volta (#787):** the register MMA is priced 5-11x low, and tiled and W4A8 are not priced. In
  the narrow band the `volta-tiled` rule's pick costs +41.5 % band-weighted, with worst cases
  2.2-2.6x slower than the dp4a W4A8 tile.
- **Ada and consumer Blackwell, narrow band (#785):** MMQ is priced about 11-16 % high there. On
  Ada the W4A8 32x128 tile is also priced low, so the pick flips (q4_K +30 % on the RTX 4070 Ti).
  On the RTX 5070 Ti that tile is priced high instead.
- **Borrowed route-table entries in the verify regime:** on the RTX 3090, 4060 Ti and 4090 the
  `route-table` authority's p95 is +20-31 %. Per case, all of it is in the 12 entries each board
  borrows from another board (worst +33 % on the 4090, +25 % on the 4060 Ti, +21 % on the 3090);
  the entries measured on the board itself are at most +0.1 %. The boards whose verify entries are
  all their own (RTX 3060, 4070 Ti, 5070 Ti, 2080 Ti) are at about 0. The RTX 5090 also borrows 6
  verify entries, and they lose at most +0.4 %. This is PR-F3's input: an entry that carries to
  another board without a law can lose there.
- **Decode T 2-4 (#788):** the vec rule's bound of 4 loses to the register MMA where a board's
  DRAM bytes per SM-clock are high (q6_K most). The counted SASS refutes an issue-rate crossover;
  an L1-sector law fits 6 of 8 boards for each format and waits for its facts.

## The route policy's moved decisions (#614 F1)

`--route-policy evidence` (`docs/maintainer/environment.md#route-policy`) demotes a route-table
answer that is `borrowed` or `transferred` below the ranker. Which cells of this sweep's grid move,
read on a CPU before any GPU run: `tools/bench/data/route_regret/policy_evidence_moves.json`,
written by `ninferno_route_policy_test --write <file>` (each board from its own build set: run it in
a base, a full (sm_120a) and an sm_75 tree; a run keeps the boards of the other sets). The grid is
this sweep's shapes at route_tune's points (T 1..512) under A16Only and AllowA8, and the prefill
chunk (T 1024) under the prefill profile, 400 cells a board. Each board is asked twice: under the
shipped tables (`own`), and under them without its own table (`without own`: its nearest table is
another board's, as on a card the tables do not hold; `--route-dir` to a copy of `routes/` without
that file runs it). The Quadro GV100 needs an sm_70 tree (CUDA 12.x) and is not in the file; in the
other build sets it has no route-table answer in the grid, so nothing of it moves. The RTX 2080 Ti
without its own table has no other sm_75 table, so the rules decide there under both policies.

| board | tables | build set | borrowed | transferred | moved | a8 verify T5-16 | a16 decode T<=4 | a16 verify T5-16 | a16 T>=17 | a16 prefill | demoted, same route | model ratio (median) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 5090 | own | full | 26 | 0 | 16 | 4 | 4 | 4 | 3 | 1 | 10 | 0.81 |
| RTX 5090 | without own | full | 124 | 0 | 75 | 20 | 15 | 14 | 25 | 1 | 49 | 0.85 |
| RTX 5070 Ti | own | full | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | - |
| RTX 5070 Ti | without own | full | 98 | 0 | 64 | 16 | 9 | 10 | 29 | 0 | 34 | 0.92 |
| RTX 4090 | own | base | 50 | 0 | 31 | 8 | 4 | 6 | 13 | 0 | 19 | 0.64 |
| RTX 4090 | without own | base | 0 | 128 | 61 | 15 | 8 | 13 | 25 | 0 | 67 | 0.70 |
| RTX 4070 Ti | own | base | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | - |
| RTX 4070 Ti | without own | base | 50 | 0 | 32 | 8 | 4 | 6 | 14 | 0 | 18 | 0.93 |
| RTX 4060 Ti | own | base | 52 | 0 | 38 | 11 | 8 | 11 | 8 | 0 | 14 | 0.93 |
| RTX 4060 Ti | without own | base | 52 | 76 | 66 | 19 | 12 | 17 | 18 | 0 | 62 | 0.93 |
| RTX 3090 | own | base | 48 | 0 | 18 | 4 | 0 | 0 | 14 | 0 | 30 | 0.90 |
| RTX 3090 | without own | base | 0 | 100 | 36 | 8 | 0 | 4 | 24 | 0 | 64 | 0.94 |
| RTX 3060 | own | base | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | - |
| RTX 3060 | without own | base | 0 | 50 | 27 | 6 | 4 | 4 | 13 | 0 | 23 | 0.96 |
| RTX 2080 Ti | own | sm75 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | - |
| RTX 2080 Ti | without own | sm75 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | - |

`borrowed` and `transferred` count the cells whose legacy answer is a route-table entry of that
kind. No AllowA8 cell outside verify moves: there the route table stands aside (the vector kernel,
R8, the MMQ verify rule and the W4A8 calls from 17 tokens). Every moved cell's evidence answer is
the register-MMA rule's (T <= 16, and the prefill chunk) or the cost model's (T >= 17). The RTX
5090's own-table moves are all the q6_K 248320 x 4096 output projection, whose entry it borrows from
the RTX 5070 Ti's table. Without their own tables the RTX 5090, 5070 Ti and 4070 Ti find a nearest
table within the carry distance (`carried`, kept) and move only on the entries it lacks
(`borrowed`); the RTX 4090, 3090, 3060 and part of the 4060 Ti's grid are `transferred`. The A16Only
moves are outside this sweep's scoring (AllowA8 only): the A/B measures them for the first time.

Each move carries two ratios of the evidence route's time over the legacy route's, stated before any
run: `model_ratio`, the cost model's own prices of the two routes (`priced_routes_query`; below 17
tokens a figure of the formula, which the selector does not rank by there), and `a5_ratio`, the
two routes' medians in this sweep's routes CSVs, which stay on the stands: filled by
`tools/bench/policy_moves_predict.py --moves <file> --board <board> --routes routes_p1.csv
routes_p2.csv routes_p3.csv --write` (it touches only the moves of the compute classes the CSVs
hold, so this sweep's AllowA8 CSVs fill the a8 cells and leave the a16 ones null). A rewrite by
`ninferno_route_policy_test --write` keeps a move's `a5_ratio` while its cell and both routes are
unchanged. A ratio below 1 predicts the evidence pick faster.

The measured prediction, committed before any A/B run (f24d0079's sweeps, three passes; the median
over the moved cells this sweep timed):

| board | own tables (cells timed) | without own table: median, worst |
|---|---|---|
| RTX 5090 | 0.996 (4 of 16) | 0.954, worst 1.693 |
| RTX 5070 Ti | no move | 1.061, worst 1.759 |
| RTX 4090 | 0.821 (8 of 31) | 0.897, worst 1.077 |
| RTX 4070 Ti | no move | 1.026, worst 1.093 |
| RTX 4060 Ti | 1.002 (11 of 38) | 1.005, worst 1.061 |
| RTX 3090 | 1.126 (4 of 18) | 1.032, worst 1.186 |
| RTX 3060 | no move | 0.981, worst 1.358 |

The evidence policy wins on the RTX 4090's borrowed verify entries and loses on the RTX 3090's:
there the borrowed entries are ggml's MMQ at T 12-16, and the register MMA the evidence walk hands
the call to runs 1.07-1.19x their time. At these widths the register-MMA rule decides, not the cost
model. The cost model orders the two the measured way but prices the gap wrong (the register MMA at
1.25-1.76x the MMQ against a measured 1.07-1.19x), and a ranker that is to stand in for borrowed
MMQ entries needs MMQ priced right over the verify and narrow widths, which is #785's question.
**F2 (evidence as the default) is blocked on #785, the narrow-band MMQ price:** a blanket default
would regress the RTX 3090 as the tables stand.

A new sweep is the same commands on a later master. The summaries are rewritten by board, and the
per-case CSVs stay on the stands (`docs/maintainer/sweep-archive.md`).

## The regret job

`tools/bench/regret_job.sh BUILD_DIR [OUT_DIR]` (#620 step 10) runs the sweep above on one board,
with the GPU idle. It takes about 25 minutes on a lab board.

**The build must be fresh from this checkout.** A build records no revision of its own, so the job
ties the build to the checkout in two ways:
- `CMAKE_HOME_DIRECTORY` in its `CMakeCache.txt` must be this checkout, else it refuses;
- it builds the job's three targets (`ninferno-serve`, `ninferno_linear_generic_test`,
  `ninferno_route_classes_test`) before measuring, which does nothing on a fresh build. A dry run
  (`ninja -n`) cannot tell freshness: CMake's glob check reruns on every invocation.

The report's `revision` is then the checkout's HEAD. `nvcc` is the version of the CUDA compiler
the cache names. When the cache names none, `nvcc` is `unknown`: the job never reads the `nvcc`
on PATH, which can be another toolkit than the build's (a 13.x on PATH beside a 12.8 sm_70 build).

1. **Qualify.** ctest in `BUILD_DIR` runs `ninferno_linear_generic_test` (with
   `NINFERNO_TEST_FORMATS` set to the formats of the grid) and `ninferno_route_classes_test`. Both
   must pass and neither may be skipped. Their names become the `--qualified` statement, so the
   candidates are qualified at the measured build itself.
2. **Sweep.** Three passes of `ninferno-serve route-tune --shapes
   tools/bench/data/route_regret/shapes.txt --samples 7 --a8-candidates 1`, plus `--route-policy`
   when `ROUTE_POLICY` is set. `A8_CANDIDATES=0` sweeps the exact mode's calls instead (a16 cases);
   its report has no previous one (`PREVIOUS=auto` becomes `none`: the committed reports are the
   fast mode's).
3. **Score.** `regret_collect.py --pci-id` (the board label and card name come from the card's PCI id
   in `gpu_facts.json`), then `selection_regret.py` and `regret_bands.py --doc`.
4. **Report.** `regret_report.py build` writes `OUT_DIR/<stamp>-<rev12>.json` and a `.md` summary.
   `<stamp>` is the report's UTC date, `YYYYMMDDTHHMMSSZ`, so the file names sort by time. The
   maintainer commits the JSON as `tools/bench/data/route_regret/runs/<board>/<stamp>-<rev12>.json`;
   the per-case CSVs stay on the stand.

The job refuses to start if another compute process is on the card. That check is a snapshot at
the start only: the job takes no lock. On a stand it runs through the stand's own queue lock, which
keeps other GPU work off the card for the whole run. During the passes it samples the SM clock once
a second.

**The report, `ninferno-regret-run/1`.** `regret_report.py check FILE...` validates it.
- **Provenance:** `revision` (the checkout's HEAD, `-dirty` with uncommitted edits), `board`,
  `card`, `device` (route_tune's class id), `pci_device_id`, `date` (UTC), `nvcc` and
  `nvcc_source` (`CMAKE_CUDA_COMPILER`, or `none` with `nvcc` `unknown`), `driver`, `qualification`
  and `sweep` (grid file and its sha256, passes, samples, route policy).
- **`gpu`:** name, power limit, max SM clock, application graphics clock, persistence mode, and
  the SM clock sampled during the sweep (`min`, `max`, `samples`).
- **Scores:** `summary` (selection_regret's `by_board` row), `by_board_regime_authority` (this
  board's groups) and `bands` (regret_bands' `overall`, the production pick).
- **Table exit:** `table_exit` is the metric of #616 step 9. `overrides` holds the case ids behind
  its counts (`caught_up`, `holds`, `unscored`). Both are null when selection_regret.py predates
  the metric.
- **`delta`:** a comparison with the board's previous committed report, which is the newest
  `runs/<board>/*.json` at HEAD, else the A5 summary `<board>.json`.
  - `sweep_matches` says whether both runs swept the same grid (sha256), samples, passes and route
    policy: `true`, `false`, or `unknown` against an A5 summary, which does not record them. When
    it is not `true`, the moves are not the selector's alone, and the `.md` labels them not
    comparable.
  - The figures compared, all as slowdown factors:
    - per regime x authority group and for the board: the geomean and the p95;
    - per band: the time-weighted factor.
  - A factor that grew by more than `threshold` (5 %, the table exit's resolution) is listed under
    `regressions`, with both values and the case counts. One that shrank by as much is listed under
    `improvements`.
  - `new_groups` and `gone_groups` are the regime x authority groups found in only one of the two
    reports.
  - `new_holds` and `new_caught_up` are the override cases whose state changed. They are null
    against an A5 summary, which keeps no per-case rows.

The narrowest decode cases sit within a few ticks of the 1.024 us event timer. A move there below
the threshold is not read as a change.

**When it runs.**
- **After a merge:** `tools/audit/regret_due.py OLD..NEW` exits 0 when the range touches any of:
  - a decision-path file (`tools/audit/decision_paths.txt`, the golden gate's list);
  - the grid (`shapes.txt`) or the job that runs it (`regret_job.sh`: its passes, samples,
    qualification and route-tune flags);
  - a route kernel: a `.cu` or `.cuh` under `src/ops/generic`, or any file a `.cu` there includes,
    transitively (`src/ops/common/mma.cuh`, ...), at either end of the range.

  It also names the boards:
  - a route table (`routes/<class>.json`) moves only the boards of its own compute capability;
    a table of an architecture no lab board has moves the boards of its major, since a sibling
    minor may borrow it;
  - the grid and the job move every board;
  - any other file is read by `affected_arches.py`, each file on its own. An arch-guarded file
    names its arch's boards;
    every other answer, host code included (the selector runs on the host for every board), names
    every board.

  If only the scoring tools changed, the job is not due: re-score the archived CSVs instead. The
  script exits 1 when the job is not due and 2 on an error. `--json` prints the answer with a
  reason for each file.
- **Weekly:** on each lab stand, one run of master. A cron line, not installed:

  ```
  # m h dom mon dow: Sundays 03:00, a Release build of origin/master (the job's three targets) in build-regret
  0 3 * * 0  cd "$HOME/ninferno" && mkdir -p profiles/bench/regret && { git fetch -q origin && git checkout -q --detach origin/master && cmake -S . -B build-regret -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DCMAKE_CUDA_ARCHITECTURES=ARCH && cmake --build build-regret -j8 --target ninferno-serve ninferno_linear_generic_test ninferno_route_classes_test && tools/bench/regret_job.sh build-regret; } >> profiles/bench/regret/cron.log 2>&1
  ```

  `ARCH` is the stand's own build set: 70, 75, 86, 89 or 120a (the card's compute capability; the
  job refuses a build of another, whose selector would read that build's features). The job reads
  the previous report at HEAD, so after a run is committed, the next one compares against it.

  On a stand whose GPU work goes through a queue, put the same command into the queue at that
  hour instead.
