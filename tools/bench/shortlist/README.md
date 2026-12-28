# Calibrating generic decode kernels

Use this opt-in experiment on one idle GPU with the same native binary and route data
you will serve with. It needs Python 3.11 or newer and only the standard library.
The service never runs the benchmark on a user request. Keep `evidence` as a control.

1. Run the stock server on the desired model, wait for readiness and stop it cleanly.
   Use your production context, concurrency and activation policy for all runs. For example,

   ```sh
   NINFERNO_UPDATE_CHECK=0 "$SERVER" "$MODEL" --route-policy evidence --route-dir "$STOCK" \
       --max-concurrency 4 --spec none --request-log-jsonl "$PWD/stock.jsonl"
   ```

2. Use a fresh directory outside the original route tree. Supply the original repository ID
   so the recommender can exclude examples from that model repository.

   ```sh
   python3 -B tools/bench/shortlist/prepare.py --server "$SERVER" --log stock.jsonl \
       --repo "$OWNER_REPO" --routes "$STOCK" --out "$PWD/calibrated" --widths 1 4 > audit.json
   ```

3. Use the same options and weights with the new directory.

   ```sh
   NINFERNO_UPDATE_CHECK=0 "$SERVER" "$MODEL" --route-policy shortlist --route-dir "$PWD/calibrated" \
       --max-concurrency 4 --spec none --request-log-jsonl "$PWD/selected.jsonl"
   ```

4. Verify the loaded table digest, board and inventoried route choices using the two output files.

   ```sh
   PYTHONPATH=tools/bench/shortlist python3 -B -c 'import json, prepare as p
   p.verify_loaded(p.startup(p.Path("selected.jsonl")), json.loads(p.Path("audit.json").read_bytes()))'
   ```

Use a new log for each startup. The verification expects a single server_start event.
Each calibration pass must report the same physical GPU UUID as the inventory startup.
The portable table retains the board class, the dense kernel identity of the binary and the
model's source identity (a content digest, no path). The raw startup log and local tuner output
contain identifiers and should stay on the lab machine.

The startup inventory reports selector answers. To inspect what ran, set
`NINFERNO_PROJECTION_RECORD` to an empty log file. The generic entries include the actual
route after the workspace check, the phase and the sequence count.
The `.table` suffix records an accepted shortlist authority at launch. An R8 fallback
can have the same route name and use different activation preparation.
The records describe distinct calls, including graph capture, and omit repeated graph
replay launches. For timing-window verification use the collector's matching of captured
routes to successful graph launches.

## Collect a service comparison

Use one idle Linux machine, a local GGUF, the matching server and a fresh output directory.
For a split GGUF pass the first part and keep all parts together. The collector converts
weights as needed. Allow disk space for the result and RAM for the model. The collector
runs one inventory startup and eight fresh local servers in sequence. It binds to
loopback with a separate random bearer credential per process and stops each process
before advancing.

From the repository root, run

```sh
python3 -B tools/bench/shortlist/measure.py --server "$SERVER" --model "$MODEL" \
  --routes "$STOCK" --width 4 --strategy adaptive --out "$PWD/service-review" \
  --workload tools/bench/shortlist/workload.json
python3 -B tools/bench/shortlist/qualify.py service-review/observations.json --minimum-correct 8
```

The [sample workload](workload.json) has disjoint `screen` and `confirm` arrays. Each entry
provides a plain user `prompt`, a list of exact `accepted` strings after trimming outer
whitespace, and a positive `max_tokens` for answer grading. Both arrays must contain
complete batches of width 1 or 4. Set `minimum_correct` before collecting observations.
Test on your own representative prompts. Keep a third set untouched until after selection.

The collector uses greedy, non-speculative generation, a 4,096-token context and no prefix
reuse. Each arm warms up for 24 tokens, times fixed 80-token completions with EOS ignored,
then grades natural answers separately. A length cutoff never passes. Batch time is the
wall interval from the first request start to the last response, including prefill and
transport. The collector reconciles the server's completed request counts and token usage
with the client. It hashes the executable and all source parts before and after the run
and checks startup fingerprints and the loaded native artifact ID between arms.
Keep converted artifacts and sidecars fixed.
A source digest alone cannot authenticate a pre-existing conversion cache.

The `audit.json` file describes the calibrated table in `selected/`. Timing windows include
only the fixed-length batches. The collector matches distinct captured routes against
successful graph launches in those windows using the Linux monotonic clock. It drops
ambiguous startup keys, eager-only calls, and captures that were never replayed in a
timing window. It cannot certify unobserved or eager-only launches. For an observed
covered decode shape, a missing `.table` marker in the shortlist arm vetoes the arm
even when the startup key is ambiguous. If a timed key ran more than one route or
failed this check, the collector writes the reason to that arm's `unverified_routes.json` and
discards its entire route comparison. That pair cannot qualify. Missing route changes
also retain Evidence. Invalid input identities and request counts still abort the run.
Logs can contain prompt content, paths and hardware identifiers. Store them privately.

The collector writes `decision.json` and leaves the original route tree unchanged. It does
not install a policy. Review both phase results and run a fresh, **untraced** paired test
on the third set before deploying a table. Logging has a cost and a small apparent win can
disappear. The JSON replayer checks internal consistency and the decision rule. It assumes
the observations, clocks and grades come from a trusted lab.

## Qualify with service observations

Measure Evidence (E) and the prepared shortlist (A) in two phases. Within each
phase, repeat the same ordered fixed-budget performance requests and separately
graded application tasks in all four arms. Reserve fresh QA tasks for confirmation.
Run the pairs in order EA, AE for screening and AE, EA for confirmation. Record
the two arms of each pair in execution order.

```sh
python3 -B tools/bench/shortlist/qualify.py observations.json --minimum-correct 4
```

The JSON has four fields. Set `schema` to `ninferno-shortlist-qualification/2`,
set `table_sha256` to the prepared table's SHA-256, and set each of `screen`
and `confirm` to an array of two pairs. Each pair is an array of two arm
objects. An example shortlist arm with placeholder SHA-256 values follows.

```json
{
  "policy": "shortlist",
  "identity": {
    "model_sha256": "1111111111111111111111111111111111111111111111111111111111111111",
    "server_sha256": "2222222222222222222222222222222222222222222222222222222222222222",
    "device": "GPU-00000000-0000-0000-0000-000000000001",
    "width": 1
  },
  "table_sha256": "3333333333333333333333333333333333333333333333333333333333333333",
  "tokens": 80,
  "seconds": 2.8,
  "workload": {
    "timed": [
      {
        "prompt_sha256": "4444444444444444444444444444444444444444444444444444444444444444",
        "request_sha256": "8888888888888888888888888888888888888888888888888888888888888888",
        "prompt_tokens": 44,
        "max_tokens": 80,
        "completion_tokens": 80
      }
    ],
    "qa": [
      {
        "prompt_sha256": "4444444444444444444444444444444444444444444444444444444444444444",
        "request_sha256": "9999999999999999999999999999999999999999999999999999999999999999",
        "prompt_tokens": 44,
        "max_tokens": 16,
        "accepted_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
      }
    ]
  },
  "answers": {
    "4444444444444444444444444444444444444444444444444444444444444444": true
  },
  "routes": {
    "5555555555555555555555555555555555555555555555555555555555555555": "ggml_vec"
  }
}
```

For Evidence, set `policy` to `evidence` and `table_sha256` to `null`.
Use the same model digest, server binary digest, GPU UUID and width in every arm.
List equal numbers of timed and QA requests in the same prompt order. Each
consecutive group of `width` entries represents one complete batch. At each
position the two records must have the same prompt and actual prompt token
count. Use SHA-256 of the UTF-8 prompt as `prompt_sha256` and as the key in
`answers`, which holds the independently graded pass flag. Use the same
elapsed-time boundary in each arm.
Timed completion counts must equal the corresponding request budgets and add up
to the arm's `tokens`. QA completion lengths may vary.

Compute `request_sha256` over the canonical JSON request body, keeping prompt
and generation parameters and omitting the per-process model alias. The built-in
collector computes `accepted_sha256` over the sorted unique list of accepted
answers. Canonical JSON uses Python
`json.dumps(value, separators=(',', ':'), sort_keys=True, allow_nan=False)`
with a trailing newline and UTF-8 encoding. Use the same grading rules and
serving settings in every arm. In `routes`, use SHA-256 keys for the same
canonical projection identifiers in both arms. Record only unambiguous actual
decode routes at the measured token width and lane count.

The command prints a JSON decision. It selects shortlist only if every pair
has enough correct Evidence answers, preserves each of those answers, shows a
route change on a shared projection and improves throughput. Each phase must
show at least a 0.5% geometric mean throughput gain. The decision includes
`workload_sha256` for each phase, computed over its canonical workload object.
Invalid records, including v1 observations, exit with status 2. The command
reads the operator's observations and leaves route
installation to the operator. The threshold is an operating rule for these
paired observations. Keep the underlying request logs, grading and dispatch
traces, and repeat the check when the deployment or workload changes.

## Scope and fallback

* The active profiles are ordinary single-token decode and four tokens from four independent
  sequences. A four-token verification of one sequence is a different workload. A profile
  prepared for only one width leaves other widths under the normal evidence policy.
* The measured path accepts only launch-admitted schedules on a matching native
  SM 80, 86, 89 or 120 build with the same PCI product, SM count and chip. The experiment covers
  aligned full projections in the default layout with A16 or AllowA8 and speed mode.
  Prefill, invariant mode, pins, unsupported layouts, attention and grouped experts keep
  their existing paths. Calls that lack an admissible table entry use Evidence.
  Startup rejects a missing or malformed table and checks the table's compute capability,
  SM count, PCI product and chip against the bound CUDA device.
  SM80 supports measured tables without a relative ranker. Use `--adaptive` or `--race`
  to visit all admitted schedules when the relative fit is inactive.
* A gate and an up weight that the evidence walk runs as a pair on one of ggml's kernels stay a
  pair: the measurement of a Store projection alone does not part them, and where it names that
  kernel for both halves it makes them one. Startup inventory alone cannot establish whether a
  separate Store call actually ran.
* The table is keyed to a board class and projection shapes. A `ninferno-shortlist/2`
  table also names the dense kernel build that timed it and the model it was prepared with.
  Startup refuses it on a binary with other dense kernels and for another model's artifact.
  Prepare a new table after either changes. Clock settings and the driver are not part of the
  identity: keep the table with the audited GPU and repeat calibration if they change.
  A `ninferno-shortlist/1` table states no kernel build or model, loads on any build of its
  board and reports that in the startup line. The tool still writes one when the binary
  reports no dense kernel identity. Going back to the release's selection requires no file
  edits: serve without `--route-policy` and `--route-dir`.
* Speed kernels may change floating-point results, including the generated tokens. Validate
  both accuracy and end-to-end throughput on your own workload before enabling a table.
  This tool does not certify numerical equivalence or guarantee a faster service.

## Candidate generation

The stock startup inventory describes the projection choices. The execution analyzer enumerates
admitted alternatives without timing them. For an eligible call, benchmark the relative
winner, the stock choice and at most one different recommendation. Duplicate choices
collapse. The donor-assisted search skips rows without a shared admitted list containing
both the relative and stock choices. Use a native search for calls without a relative
ranking. When the build's relative fit is stale or unsupported it ranks nothing, and the
donor-assisted search stops with that reason. `audit.json` records the state as
`relative_fit` and the table's `identity`. Each candidate is timed in two independent tuner runs with seven samples per run.
Choose the smallest sum, keeping
the original order on a tie. Inspect skipped rows, timing protocol and prices in `audit.json`.

`shiprank.db` is a deterministic gzipped JSON snapshot of normalized costs for 753 donor
points in 59 cohorts. Its keys describe the architecture, width, format, policy and
epilogue. Donors with the same PCI product, SM count, matrix shape or repository are
excluded. The recommendation uses up to three distinct remaining SM counts. Missing
support removes the extra candidate. The engine does not read the donor file.
The output table is `tuner/shortlist.json` in a new copy of the stock JSON tree. Files use
the schema in `src/ops/generic/shortlist.cpp`. SHA-256 binds the logged source to the
loaded bytes. It does not authenticate the author of the table.

## Native search without a donor archive

Replace the repository argument in step 2 with exactly one of these flags.

* `--five` measures at most five routes twice. It puts the first admitted ranked
  route and the stock choice first, then fills remaining slots from the ranking.
  When the ranked part ends, any remaining slots use native schedule order.
  When nothing is ranked, stock is first and the other slots follow native order.
  This bounds calibration work. A fast unranked route can still be missed.
  Prefer `--race` when `scored_count` is zero or coverage is uncertain. An absent
  relative score is recorded as `null`, never as a prediction for the first schedule.
* `--adaptive` starts with up to five ranked/stock choices plus **every**
  unscored native schedule. Stop after two opposing passes only if the
  same top-two ranked route wins both by at least 1% and each route's
  log time ratio is within log(1.03) of the common median shift. Otherwise
  time the full menu (reuse the initial pair only when it was complete).
  Confirm the race finalists plus both individual pass winners. With no
  ranking, always measure the full menu and confirm. These thresholds
  are engineering heuristics. Discarding lower ranked schedules can still
  miss a better route. The audit reports `stable`, `expanded` or `confirmed`.
* `--exhaustive` measures the full admitted menu twice and keeps the lowest sum.
* `--race` times the full menu in two opposite orders, then repeats the comparison
  on the two leaders and every schedule close to the observed lead. This includes
  a newly compiled schedule with no relative score if it passes native admission.
  Both rounds use seven samples per route per pass. The second round has a new
  permutation. It can cost more than an exhaustive two-pass sweep.

For example, after stopping the stock server from step 1, run

```sh
python3 -B tools/bench/shortlist/prepare.py --race --server "$SERVER" \
    --log stock.jsonl --routes "$STOCK" --out "$PWD/calibrated" --widths 1 4 > audit.json
```

Race scores are median log times centred on the median of each shared pass.
The confirmation radius is the larger of log(1.02) and three median absolute
deviations of the per-route log ratios between passes. Finalists are compared
over their four common observations, with route name as the final tie-breaker.
The radius is a screening heuristic. It is not a confidence interval.

The analyzer's optional execution query field `shortlist_candidates: true`
returns the native menu in schedule order. Request `relative: true` in the
same query to get the scored order and the build's `relative_fit` status separately.
An inactive fit leaves the native measurement menu available. Admission checks speed width,
the build, features, weight layout, pins, alignment, workspace and actual
resolved kernel. A supported cluster RMMA schedule is now scored using
its K split and reduction geometry. Admission is independent of model coverage,
so an unscored schedule can still be measured. The measured
path currently covers register MMA, R8 and GGML vector schedules only.
An entirely new kernel family still needs an admission rule, schedule enumeration,
name parsing, a correct workspace contract and tuner support. Keep the analyzer,
tuner and server on the same build. Check the logged digest and actual dispatch.
The default serving policy does not change.

Calibration uses individual synthetic projections. It cannot reproduce the actual
sequence of layers, shared activation preparation, device-side launch dependencies,
Mixture-of-Experts routing or request queueing. Recheck natural answers and speed
on separate inputs. Only the explicit lab command times kernels. No calibration
or exploration occurs in the request path.
