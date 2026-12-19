# Relative projection races

These are the frozen compressed benchmark inputs for the [fit and replay](../../../../docs/maintainer/route-regret.md#relative-kernel-selection).
Keep the original file bytes when reproducing the generated C++ include. The data contain
projection geometry, device facts, schedule names and timings in microseconds. The holdout
also contains the original ranking, control and grouping labels. Neither file contains
model weights or customer prompts.

| Input | SHA-256 |
| --- | --- |
| holdout.jsonl.gz | `d3a2d70b3b48d5bb2d1814f894669050e446dec2a43a82015cf5845f27f1e5ce` |
| train.jsonl.gz | `4d144326364025bbb35407c4bf52c70498883243f5f469e193dc06f83d3dba7d` |

Run the tools from the repository root. The reference fit used CPython 3.14.4, NumPy 2.5.5
and LightGBM 4.7.0. Reproduce the checked-in fit with `--replay-historical` and the matching
native Linux feature exporters for SM 86, 89 and 120a. This flag accepts only the exact frozen
training archive and the recorded projection identities for those exporters. The archived
races predate per-row identity records.

Collect new training data with the [fit-race collector](../../../../docs/maintainer/route-regret.md#reproducing-the-ranker).
New races must carry a `fit_kernel_sha256` recorded at collection and consistent across all
rows for each architecture. The fitter checks it against the native exporter's identity,
which covers selected CUDA sources, embedded dense kernel facts, and admission and feature
probes for that architecture. Keep the original tuner build and measurement provenance with
the race data. The exporter identifies the inputs it uses. Verifying the CUDA binary that
ran the measurements requires separate evidence.

The original holdout order is the pre-cluster reference. Supply the three native hosts to
evaluate the current fit against the same timings. Changing fit inputs requires independent
evaluation. Keep the final sweep out of the selection rule.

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
