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
| races/120-gb202-2b85.jsonl.gz | 10,363 | `6fc77ab665c8602af30e13a372dc22375efd435e8199c5a050a2ec00d3e1f26e` |
| races/120-gb203-2c05.jsonl.gz | 11,367 | `cbd89724b2cb0931b8d505c3302d986649cd074c68501345763a69eaee87817f` |
| races/75-tu102-1e07.jsonl.gz | 5,827 | `c70191c86c47300f021f71c4142c26f6223ab7faaea297319ee8cf6edb7cd8b6` |
| races/86-ga102-2204.jsonl.gz | 8,917 | `7f2ed4febcd0f07106e8d2a9ebcd5d0b943ed4065ed600974b8d841c3721a642` |
| races/86-ga106-2504.jsonl.gz | 9,167 | `6ce8cf0e563de4aeee75ed796c9a281db573e6a2a184643a84f6fc49288fcfdb` |
| races/89-ad102-2684.jsonl.gz | 9,421 | `0c233545db5bdfba065f81d06f8699a571a8578f8accb68f2b085a8e000d4717` |
| races/89-ad103-2705.jsonl.gz | 13,133 | `7f52afab23bca395b5de853cdbf80d3a5e3254b21befc5670820f44fbdcc02c7` |
| races/89-ad104-2782.jsonl.gz | 11,437 | `db3ec26d4608175429474ba19324eac06a4b60ab19d2dcaa13da5d589eeba846` |

`train.jsonl.gz` is the frozen archive of the first fit: six development GPUs, seven weight
formats, widths 1 to 32. It predates per-row identities and is known by its bytes.

`races/` holds one archive a board, named by build architecture, chip and PCI device id, as
written by the [fit-race collector](../../../../docs/maintainer/route-regret.md#reproducing-the-ranker)
from the calls of [`census.jsonl`](census.jsonl): 854 projection shapes, 131 of them
recorded from served models and raced at every width a round takes. A row carries its
`query`, the median `times_us` of every admitted route, the routes whose repeated passes
disagreed (`unstable`), the protocol, sample and call counts, the chip with its SM count as
`device`, and the kernel identity of the measuring build as `fit_kernel_sha256`. A query is
raced once: a board's archive holds none of the frozen archive's queries. The races were
timed when the kernel identity covered the sources of the first fit's families only. The
rows state the identity of the same checkout over the full list of
[`relative_fit_inputs.txt`](../../../../src/ops/generic/relative_fit_inputs.txt), which names the same kernels.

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
examination of a fit. Changing fit inputs requires independent evaluation:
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
