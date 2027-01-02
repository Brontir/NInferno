# Optional dispatch variant for #2783 and #2835

Keep the original dispatch for review. We evaluated the alternative in a standalone harness
and left the PR branches unchanged. It reduces overhead for wide lists on the RTX 5090 at a
small cost on other GPUs. The table for the combined case is the closest proxy for #2835. See
[per-GPU control costs](controls.md) for all measurements and the comparison method.

## Comparing both merge variants

Across 6 GPUs, two seeds and 576 cases per GPU, the combined #2783 and #2784 paired ratio
changed from 1.0853x to 1.0818x against db862efbe. The alternative improves the RTX 5090 full
grid to 1.0115x relative to the original pair. It costs up to 1.01% on RTX 3080 on the full
grid across both repeats. These are synthetic inputs with equal case weights.

The worst latency cost on any tested GPU and either seed changed from 1.35% to 0.92% on wide
supports, 1.63% to 1.16% at support 33 and 1.50% to 0.87% at 64. With #2784 singleton
performance changed from 1.1181x to 1.1110x paired. Without #2784 the worst singleton cost
changed from 0.85% to 1.85%. See controls.md for the two seeds and the largest loss reproduced
on each GPU.

On the measured RTX 5090, the combined variant at support 33 changed from 0.9869x to 0.9970x
paired. The original implementation in this run already lost less than in the earlier tests.
The alternative uses one uniform dispatch for both merge levels without a GPU filter.

## Standalone and combined checks

With #2783 alone on the first post-#2778 RTX 5090 runs, support 33 fell to 0.966x and 0.964x
paired. In the new paired runs the original implementation gave 0.986x / 0.987x before this
change. Compare the variants within this run because the size of the original loss did not
repeat.

The alternative chooses the merge width once for the group and terminal merge. A local generic
lambda specializes both calls, with the ticket and barrier sequence shared in source.
Singleton handling stays outside both specializations. No device or model check, new launch,
workspace change or host read. Both apply orders with #2784, including tests, were checked
against db862efbe.

Standalone short groups on seed 937 went from 8.824 to 7.206 us, 1.215x strict, 1152/1152 at
or above 1.05x, 0 slower and 1.095x minimum. Seed 16547 gave 8.831 to 7.205 us, 1.216x strict,
1152/1152 at or above 1.05x, 0 slower and 1.100x minimum.

On RTX 5090 the alternative at support 33 gives 0.994x / 0.998x paired. Support 64 gives
0.993x / 0.995x. The original forecast of 2 to 4% recovery exceeded the difference between
concurrent arms. The tradeoff on RTX 3080 is 1.199x / 1.201x strict for the short grid against
1.215x / 1.216x for the first implementation. Its singleton control is 0.982x / 0.986x paired.
In the five-pair screen that control was below 0.98x on RTX 3080 and RTX 4060 Ti. On RTX 4060
Ti the singleton repeat gave 0.984x / 0.985x paired.

With #2784, short groups give 1.216x / 1.217x strict and singletons give 1.111x / 1.111x
paired. The two versions were measured separately. Each comparison here uses its own
interleaved original kernel. The group code before and after a local patch on a copy of #2835
at ba9aa862e matched the two combined cases in a local sm_120a build.

The alternative with #2784 passed 8867 checks per GPU on RTX 2080 Ti, RTX 3080, RTX 4060 Ti,
RTX 5090, including 7936 CPU-verified correction and bonus draws per GPU. Timings cover the
complete non-sparse group kernel from synthetic sorted partials, with no projection or model
throughput claim. The repository test edits from #2783 and #2784 applied in both orders. The
standalone harnesses ran on the listed GPUs. Full CTest was outside this run.

## Paired and strict results

Each entry shows seed 937 with eleven pairs followed by seed 16547 with nineteen pairs. Short
is strict on supports 2, 5 and 8. Singleton, wide, 33 and 64 use the paired metric. Wide
includes all supports above eight. Floors and slower cells include every timed case. See
summary.csv for per-support and launch-size splits.

### Original #2783

| GPU | Short strict | Short floor | Singleton | Wide | Support 33 | Support 64 |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3080 | 1.215x / 1.216x | 1.120x / 1.127x | 0.995x / 0.997x | 1.002x / 1.002x | 1.000x / 0.999x | 1.001x / 1.001x |
| RTX 4060 Ti | 1.225x / 1.226x | 1.111x / 1.111x | 0.992x / 0.993x | 1.002x / 1.002x | 1.002x / 1.001x | 1.001x / 1.002x |
| RTX 4070 Ti | 1.208x / 1.209x | 1.105x / 1.128x | 0.997x / 0.996x | 1.000x / 1.001x | 0.999x / 0.999x | 1.000x / 1.001x |
| RTX 4090 | 1.167x / 1.165x | 1.100x / 1.104x | 0.996x / 0.997x | 1.001x / 1.000x | 0.997x / 0.998x | 1.000x / 0.998x |
| RTX 5080 | 1.275x / 1.275x | 1.153x / 1.162x | 0.998x / 0.998x | 0.984x / 0.984x | 0.988x / 0.983x | 0.991x / 0.991x |
| RTX 5090 | 1.235x / 1.235x | 1.110x / 1.112x | 0.999x / 1.001x | 0.990x / 0.991x | 0.986x / 0.987x | 0.983x / 0.983x |
| Pooled | 1.220x / 1.221x | 1.100x / 1.104x | 0.996x / 0.997x | 0.996x / 0.997x | 0.995x / 0.994x | 0.996x / 0.996x |

### Alternative for #2783

| GPU | Short strict | Short floor | Singleton | Wide | Support 33 | Support 64 |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3080 | 1.199x / 1.201x | 1.103x / 1.120x | 0.982x / 0.986x | 0.993x / 0.994x | 0.994x / 0.993x | 0.993x / 0.994x |
| RTX 4060 Ti | 1.208x / 1.210x | 1.111x / 1.111x | 0.984x / 0.985x | 0.993x / 0.994x | 0.992x / 0.995x | 0.993x / 0.993x |
| RTX 4070 Ti | 1.192x / 1.194x | 1.100x / 1.100x | 0.982x / 0.989x | 0.993x / 0.994x | 0.993x / 0.994x | 0.993x / 0.994x |
| RTX 4090 | 1.151x / 1.151x | 1.095x / 1.100x | 0.986x / 0.990x | 0.994x / 0.994x | 0.995x / 0.994x | 0.994x / 0.994x |
| RTX 5080 | 1.290x / 1.291x | 1.174x / 1.185x | 0.989x / 0.995x | 0.995x / 0.995x | 0.997x / 0.998x | 0.997x / 0.997x |
| RTX 5090 | 1.253x / 1.256x | 1.153x / 1.158x | 0.996x / 0.997x | 0.996x / 0.997x | 0.994x / 0.998x | 0.993x / 0.995x |
| Pooled | 1.215x / 1.216x | 1.095x / 1.100x | 0.986x / 0.990x | 0.994x / 0.995x | 0.994x / 0.995x | 0.994x / 0.995x |

### Original #2783 with #2784

| GPU | Short strict | Short floor | Singleton | Wide | Support 33 | Support 64 |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3080 | 1.210x / 1.210x | 1.120x / 1.120x | 1.112x / 1.115x | 1.001x / 1.002x | 1.000x / 0.999x | 1.002x / 1.003x |
| RTX 4060 Ti | 1.220x / 1.220x | 1.105x / 1.111x | 1.092x / 1.093x | 1.001x / 1.001x | 0.999x / 0.999x | 1.002x / 1.002x |
| RTX 4070 Ti | 1.203x / 1.202x | 1.100x / 1.100x | 1.103x / 1.105x | 1.000x / 1.001x | 0.997x / 0.999x | 1.002x / 1.002x |
| RTX 4090 | 1.159x / 1.158x | 1.100x / 1.101x | 1.121x / 1.118x | 1.000x / 1.001x | 0.998x / 1.000x | 1.001x / 1.001x |
| RTX 5080 | 1.281x / 1.280x | 1.167x / 1.179x | 1.136x / 1.140x | 0.987x / 0.988x | 0.986x / 0.988x | 0.992x / 0.991x |
| RTX 5090 | 1.233x / 1.236x | 1.109x / 1.113x | 1.141x / 1.144x | 0.991x / 0.991x | 0.984x / 0.990x | 0.986x / 0.985x |
| Pooled | 1.217x / 1.217x | 1.100x / 1.100x | 1.117x / 1.119x | 0.997x / 0.997x | 0.994x / 0.996x | 0.997x / 0.998x |

### Alternative for #2783 with #2784

| GPU | Short strict | Short floor | Singleton | Wide | Support 33 | Support 64 |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3080 | 1.196x / 1.195x | 1.115x / 1.115x | 1.102x / 1.106x | 0.991x / 0.992x | 0.989x / 0.989x | 0.992x / 0.993x |
| RTX 4060 Ti | 1.205x / 1.206x | 1.111x / 1.111x | 1.084x / 1.082x | 0.992x / 0.992x | 0.991x / 0.992x | 0.992x / 0.993x |
| RTX 4070 Ti | 1.190x / 1.191x | 1.100x / 1.100x | 1.093x / 1.095x | 0.991x / 0.992x | 0.992x / 0.991x | 0.991x / 0.992x |
| RTX 4090 | 1.148x / 1.148x | 1.095x / 1.096x | 1.106x / 1.106x | 0.991x / 0.992x | 0.990x / 0.990x | 0.992x / 0.993x |
| RTX 5080 | 1.296x / 1.295x | 1.184x / 1.184x | 1.137x / 1.138x | 0.995x / 0.995x | 0.997x / 0.997x | 0.997x / 0.996x |
| RTX 5090 | 1.265x / 1.269x | 1.160x / 1.167x | 1.143x / 1.143x | 0.996x / 0.997x | 0.996x / 0.997x | 0.994x / 0.994x |
| Pooled | 1.216x / 1.217x | 1.095x / 1.096x | 1.111x / 1.111x | 0.993x / 0.993x | 0.993x / 0.993x | 0.993x / 0.994x |

## Screening

Five paired samples per case, seed 17. Narrow checks support at both merge levels. Largefirst
reverses the branches. Shortcold marks the short branch unlikely. Scalar passes a list pointer
and returns one key. Coldcall outlines the scalar helper. Coldhint also marks it unlikely.
Once chooses a specialization covering both levels. The final choice favored recovery of the
weak wide controls while keeping the short-list gain.

| Variant | Short strict | Singleton paired | Wide paired | RTX 5090 support 33 paired | RTX 5090 support 64 paired |
|---|---:|---:|---:|---:|
| narrow | 1.215x | 0.994x | 0.997x | 0.985x | 0.982x |
| largefirst | 1.210x | 0.987x | 0.993x | 0.979x | 0.977x |
| shortcold | 1.211x | 0.987x | 0.995x | 0.985x | 0.984x |
| scalar | 1.204x | 0.983x | 0.993x | 0.983x | 0.981x |
| coldcall | 1.168x | 0.992x | 0.986x | 0.983x | 0.981x |
| coldhint | 1.167x | 0.992x | 0.985x | 0.983x | 0.978x |
| once | 1.213x | 0.983x | 0.992x | 0.994x | 0.991x |

Local compilation for sm_120a with CUDA 12.8.93 produced identical machine code for narrow and
shortcold in the 1024-thread instantiation. The same held for coldcall and coldhint. Treat
differences within each of those two pairs as measurement variation. The alternate layout
changes generated code without introducing a hardware predicate.

## Method

All three harnesses reconstruct the source at db862efbeede8ae8f0748396842a24928414847f. The
case key encodes token domain, rows, draft count, score mode, support. The same 576-case grid
spans 131072 through 524288 tokens, 1 or 4 rows, 1, 7 or 15 drafts, raw and adjusted scores
and ties. A grid of 256 or more group CTAs uses 512 threads, otherwise 1024. The CPU ranks the
input lists. The harness checks every group key above singleton, untouched storage, emitted
state and reset counters. The separate oracle checks sparse and ordinary sampling, including
full partial launches and acceptance.

CUDA events time graphs with four launches. Each arm gets two times per randomized ABBA or
BAAB pair. Paired is the median ratio of arm means. Strict uses the faster stock repeat
divided by the proposed mean, then takes the median. The floor is the minimum strict case.
Times are medians. Summaries give equal weight to cases using geometric means. Variant order
within a case stays fixed. The confirmation seeds revisit the control regression and are not a
fresh-model holdout.

The compact archive stores per-case medians in cells.csv. summary.csv is reproduced by
summarize.py. Full individual timings can be regenerated with replay.py and reduced with the
same script. Each replay uses a temporary directory, verifies all compiled inputs and leaves
the checkout unchanged. Use screen, confirm or oracle with no further arguments to check the
hashes only.

~~~sh
python3 replay.py /path/to/NInferno screen 89 17 5 > screen.csv
python3 replay.py /path/to/NInferno confirm 89 937 11 > first.csv
python3 replay.py /path/to/NInferno confirm 89 16547 19 > second.csv
python3 replay.py /path/to/NInferno oracle 89 937 1
python3 summarize.py RTX_4090 12.8.93 first.csv > first-cells.csv
python3 summarize.py > check.csv
diff -u summary.csv check.csv
~~~
