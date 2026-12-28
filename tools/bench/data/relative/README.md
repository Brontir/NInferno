# Relative projection races

These are the compressed benchmark inputs for the [fit and its validation](../../../../docs/maintainer/route-regret.md#relative-kernel-selection).
Keep the original file bytes when reproducing the generated C++ include: its header names
every archive of the fit by SHA-256. The data contain projection geometry, device facts,
schedule names and timings in microseconds. The holdout also contains the original ranking,
control and grouping labels. No file contains model weights or customer prompts.

| Input | Races | SHA-256 |
| --- | --- | --- |
| holdout.jsonl.gz | 4,000 | `d3a2d70b3b48d5bb2d1814f894669050e446dec2a43a82015cf5845f27f1e5ce` |
| train.jsonl.gz | 10,176 | `4d144326364025bbb35407c4bf52c70498883243f5f469e193dc06f83d3dba7d` |
| races/120-gb202-2b85.jsonl.gz | 16,673 | `a7996a15bc1cc559c0545c925d1a67f3146a9ab8b3485365d0f5c90a8b6bbed9` |
| races/120-gb203-2c05.jsonl.gz | 16,673 | `ec5f1dba5a19778a4b8b15a742f8e54bd64bd8db58532d41dbc025292970f7e3` |
| races/75-tu102-1e07.jsonl.gz | 16,673 | `e7dc27a4c33fe7d607fff3d2de4caaa628dec4b3b996be6ea4557a576f648b26` |
| races/86-ga102-2204.jsonl.gz | 14,977 | `a68e774008cf2ac93d6fb0396ef00377efeb4e952f24ef5306457b70513d7a6a` |
| races/86-ga106-2504.jsonl.gz | 14,977 | `dec6e4697425f86ee783d501b7a828de25c4f747fff8fc5dfdfc580e4ec2d572` |
| races/89-ad102-2684.jsonl.gz | 14,977 | `44ecd057e35d0aec6d71cb6ee5c1b671efe10733c8b7eaa2aa563de75619e25c` |
| races/89-ad103-2705.jsonl.gz | 16,673 | `b7e0cfc03822278104c4a8806a134245826c208f518bcf750a99ff90bce31e24` |
| races/89-ad104-2782.jsonl.gz | 14,977 | `c248fae2bc8723ec82c84e225c0ccb0b85f895e1632e87e35151906d63f801ba` |
| rounds/120-gb202-2b85.jsonl.gz | 22,112 | `92450e6dac786a86f93ec5bed7234dcf7e4592aa15d01f99d087b5c8466d08d9` |
| rounds/120-gb203-2c05.jsonl.gz | 22,042 | `ccfc1afccfa225fabf9532cd426c96dcd85ab813b8e5095e7a2e2eefbf6550ef` |
| rounds/75-tu102-1e07.jsonl.gz | 22,142 | `acd3fc5c0ea6ea4edcf56508f0ebac100376b912ee84f91e63f443e35d5b8523` |
| rounds/86-ga102-2204.jsonl.gz | 21,907 | `e3eb0a611c57f4ae2db5d1c4ba24691abefb3484716cb17200cf068bf437c1bc` |
| rounds/86-ga106-2504.jsonl.gz | 21,892 | `6cabf6f32f86d1ca1aa1de407efc2ac10ceab1680766acdd94063e6d81624392` |
| rounds/89-ad102-2684.jsonl.gz | 22,087 | `03ebf473034bc55bbb7ddc053dd3342e6d5abd6ee7c24cefa3730f0d0df54939` |
| rounds/89-ad103-2705.jsonl.gz | 22,042 | `adaefb3191eecaaecb4a4a236e6faa4ee10f27d564f1554cea9a1082f3186ad6` |
| rounds/89-ad104-2782.jsonl.gz | 22,042 | `9a6d384d79c7ca3642f884579a875e48025db224bd47b6dfd0b12cc991ca519e` |

`train.jsonl.gz` is the frozen archive of the first fit: six development GPUs, seven weight
formats, widths 1 to 32. It predates per-row identities and is known by its bytes.

`races/` holds one archive a board, named by build architecture, chip and PCI device id, the
way [`relative_board.py`](../../../../docs/maintainer/route-regret.md#reproducing-the-ranker)
packs it, of the calls of [`census.jsonl`](census.jsonl): 1,132 projection shapes, 151 of them
recorded from served models. These archives used the base grid. They predate collection of
extra widths from the recorded shares, including 80 and 112 tokens. A row carries its
`query`, the median `times_us` of every admitted route, the routes whose repeated passes
disagreed (`unstable`), the protocol, sample and call counts, the chip with its SM count as
`device`, and the kernel identity of the measuring build as `fit_kernel_sha256`. A query is
raced once: a board's archive holds none of the frozen archive's queries. The races were
timed when the kernel identity covered the sources of the first fit's families only. The
rows state the identity of the same checkout over the full list of
[`relative_fit_inputs.txt`](../../../../src/ops/generic/relative_fit_inputs.txt), which names the same kernels.

`rounds/` holds the calls timed [as a round runs them](rounds/README.md). The fit takes these times
instead of those above.

Run the tools from the repository root. The reference fit used CPython 3.14.4, NumPy 2.5.5
and LightGBM 4.7.0 with native Linux feature exporters of each architecture. A fit records
the kernel identity of its races. The fitter checks that the exporter was built from the
current checkout, and a build of other kernels reports that a refit is due. Keep the
original tuner build and measurement provenance with new race data. Verifying the CUDA
binary that ran the measurements requires separate evidence.

The original holdout order is the pre-cluster reference. Supply the native hosts to
evaluate the current fit against the same timings. The holdout was held from the first fit
only. Two of its five boards, the RTX 5090 (`0x2b85`) and the RTX 5070 Ti (`0x2c05`), have
archives under `races/` now, 1,120 of their held queries among them, so their rows examine
nothing the fit has not seen. The RTX 3080 (`0x2206`), RTX 3070 (`0x2484`) and RTX 4060 Ti
(`0x2805`) are in no archive of the fit: `fit_relative_selector.py --test holdout.jsonl.gz`
scores exactly the boards no `--races` archive holds, and those three are the external
examination of a fit. Its times are rows of one kernel's launches, a kernel racing itself, and
not what a round takes: the fit to `rounds/` scores a little worse there than the fit to such
rows did (1.5, 2.8 and 1.0 % on average against 1.3, 2.6 and 1.0 %). Do not tune a fit to it.
Changing fit inputs requires independent evaluation:
`fit_relative_selector.py --validate` scores every race with a fit that never saw its board,
its projection shape, or its served model (`census.jsonl` names the models of a shape; a
model leaves the fit with every race of its geometries). Keep the final sweep out of the
selection rule.

## Held service profiles

`field.jsonl.gz` is a separate evaluation set. Keep it out of the fit and the selection rule.
Its SHA-256 is `5d069e4b7f7557c45a069da0f5c264db5ffbacdbb9e952a22b8fd6ba1515c2b6`.

Each JSON line records a completed profile with model revision and weight file hashes,
calibration probes, the frozen table and decision, four full-menu validation passes,
paired qualification observations and four held service blocks. The 57 profiles include
all rejections. Two failed weight downloads produced no profile. Device identifiers
are local ordinals in UUID syntax. The file contains hashes and recorded answer grades.
It omits weight contents, prompt and answer text, and rental details.

Run this CPU replay with Python 3.11 or later from the repository root.

```sh
python3 -B tools/bench/shortlist/replay.py tools/bench/data/relative/field.jsonl.gz
```

The replay checks the choice and reports aggregate regret, throughput ratios and changed
grades. It cannot independently grade the missing text. See the [field study](../../../../docs/maintainer/route-regret.md#held-field-measurements)
for sampling, limitations and separate follow-up experiments.
