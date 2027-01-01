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
| earlier/races/120-gb202-2b85.jsonl.gz | 16,673 | `a7996a15bc1cc559c0545c925d1a67f3146a9ab8b3485365d0f5c90a8b6bbed9` |
| earlier/races/120-gb203-2c05.jsonl.gz | 16,673 | `ec5f1dba5a19778a4b8b15a742f8e54bd64bd8db58532d41dbc025292970f7e3` |
| earlier/races/75-tu102-1e07.jsonl.gz | 16,673 | `e7dc27a4c33fe7d607fff3d2de4caaa628dec4b3b996be6ea4557a576f648b26` |
| earlier/races/86-ga102-2204.jsonl.gz | 14,977 | `a68e774008cf2ac93d6fb0396ef00377efeb4e952f24ef5306457b70513d7a6a` |
| earlier/races/86-ga106-2504.jsonl.gz | 14,977 | `dec6e4697425f86ee783d501b7a828de25c4f747fff8fc5dfdfc580e4ec2d572` |
| earlier/races/89-ad102-2684.jsonl.gz | 14,977 | `44ecd057e35d0aec6d71cb6ee5c1b671efe10733c8b7eaa2aa563de75619e25c` |
| earlier/races/89-ad103-2705.jsonl.gz | 16,673 | `b7e0cfc03822278104c4a8806a134245826c208f518bcf750a99ff90bce31e24` |
| earlier/races/89-ad104-2782.jsonl.gz | 14,977 | `c248fae2bc8723ec82c84e225c0ccb0b85f895e1632e87e35151906d63f801ba` |
| earlier/rounds/120-gb202-2b85.jsonl.gz | 22,112 | `92450e6dac786a86f93ec5bed7234dcf7e4592aa15d01f99d087b5c8466d08d9` |
| earlier/rounds/120-gb203-2c05.jsonl.gz | 22,042 | `ccfc1afccfa225fabf9532cd426c96dcd85ab813b8e5095e7a2e2eefbf6550ef` |
| earlier/rounds/75-tu102-1e07.jsonl.gz | 22,142 | `acd3fc5c0ea6ea4edcf56508f0ebac100376b912ee84f91e63f443e35d5b8523` |
| earlier/rounds/86-ga102-2204.jsonl.gz | 21,907 | `e3eb0a611c57f4ae2db5d1c4ba24691abefb3484716cb17200cf068bf437c1bc` |
| earlier/rounds/86-ga106-2504.jsonl.gz | 21,892 | `6cabf6f32f86d1ca1aa1de407efc2ac10ceab1680766acdd94063e6d81624392` |
| earlier/rounds/89-ad102-2684.jsonl.gz | 22,087 | `03ebf473034bc55bbb7ddc053dd3342e6d5abd6ee7c24cefa3730f0d0df54939` |
| earlier/rounds/89-ad103-2705.jsonl.gz | 22,042 | `adaefb3191eecaaecb4a4a236e6faa4ee10f27d564f1554cea9a1082f3186ad6` |
| earlier/rounds/89-ad104-2782.jsonl.gz | 22,042 | `9a6d384d79c7ca3642f884579a875e48025db224bd47b6dfd0b12cc991ca519e` |
| held/races/89-ad106-2805.jsonl.gz | 17,813 | `2f81dcd4f66bc305bdffde60793f0da32bd6eb5a580fb6e66db9a5e71d607f7d` |
| held/ring64/120-gb202-2b85.jsonl.gz | 106 | `10ba684e72e9381903490ca85f333a79b00a93e9f1e3de1371eaa317ede6cbf5` |
| held/ring64/120-gb203-2c05.jsonl.gz | 116 | `9cf09599dba760da89d7a12a4719c756364073bc19171ac0a1dbae0a1378ef83` |
| held/ring64/86-ga102-2204.jsonl.gz | 104 | `b80733dee2b428af0b664971fdc49a0fb600941c85bb585c8ef53332e97f9a8a` |
| held/ring64/86-ga106-2504.jsonl.gz | 136 | `25e76f2d6b17d2fa95fda965b915304eef68513ef70e09bf54428f02d8f1f869` |
| held/ring64/89-ad102-2684.jsonl.gz | 110 | `7fef02f8f4070e941ae295e23283fd53fccd21552455a0f55ebe66e6140acdd4` |
| held/ring64/89-ad103-2705.jsonl.gz | 84 | `ae96d835621d76138dbc69db43eef306329df0a621664f838e154ad51a9a0323` |
| held/ring64/89-ad104-2782.jsonl.gz | 134 | `5950ed165b70a8e46cda21fd747a816164daa315400b2b8be7aab1d7d54f29c9` |
| held/ring64/89-ad106-2805.jsonl.gz | 118 | `fa40fe894d68d5b1f26a8e6e4223ff89a5c1433108ef96440ab11922b07e6c41` |
| held/rounds/89-ad106-2805.jsonl.gz | 17,763 | `81b5236d4cee3d4bc9664321f70b403cb6d87349a07cea777c0fd03781e7d959` |
| races/120-gb202-2b85.jsonl.gz | 19,239 | `b1b51d40726d9296fd6f57d14a246f9424e1aa26d1a6d35a1b5dc2791a44214e` |
| races/120-gb203-2c05.jsonl.gz | 19,739 | `cbb6ac0297e6e8dae568d01f3f4b123f7a973b33d4e112e02bba0d41a699d04c` |
| races/75-tu102-1e07.jsonl.gz | 15,080 | `fa24f6f3f4538f22022e966a408cfff838d86949ced989d404d1c82c94637cad` |
| races/86-ga102-2204.jsonl.gz | 17,263 | `10c9b134877fb604fef8f80e318672d4b015b250854d8fd24a16d4710c230f13` |
| races/86-ga106-2504.jsonl.gz | 18,799 | `8ede201893229c8d2bd310d9bce34f2f6eaf0b47f51283f36f1518c420c0a6e6` |
| races/89-ad102-2684.jsonl.gz | 18,265 | `6c8d09c104a0b36a706c9c84aaac49a15a430325745c8c94d12f9f33cdf2275f` |
| races/89-ad103-2705.jsonl.gz | 17,569 | `7de0397fd6b88091eea4da4817376676cdf22deea9a14dc739091ebbc7b11857` |
| races/89-ad104-2782.jsonl.gz | 19,041 | `50c22a87de26d862764181a80fcb68f3f5fd7416425d458320f7efc1c92e2d2e` |
| rounds/120-gb202-2b85.jsonl.gz | 19,103 | `4ec26584026a7eb09f3116871de1b246d3106ac834652d89e53a6c7b2f76c73d` |
| rounds/120-gb203-2c05.jsonl.gz | 19,739 | `e1dea758d8c09ad05581b7e93feb03c81cf96f3e1995f84f13b324dc4eef6f53` |
| rounds/86-ga102-2204.jsonl.gz | 17,021 | `53e6581993775d7ea96ea8335cf0986a8e918a561ed250e70f06be99fbe677f6` |
| rounds/86-ga106-2504.jsonl.gz | 18,449 | `7eb1ab84f7aa0ce817ec941437b7bdba4dfe33e8b2ac9b6c2fca03913791897e` |
| rounds/89-ad102-2684.jsonl.gz | 17,915 | `dee8eb9bf0aba3494d7c938b5a699d489b83de95335b8827f811954b5f3016f7` |
| rounds/89-ad103-2705.jsonl.gz | 16,693 | `692a8058207b9356381d2fe8a66dea615a56c1504f0be874e3f7b32d7b24abd6` |
| rounds/89-ad104-2782.jsonl.gz | 18,691 | `3dfaa06048cc124356c44f3411df53c5023c7b986c42c28789bce89e258fc6af` |

`train.jsonl.gz` is the frozen archive of the first fit: six development GPUs, seven weight
formats, widths 1 to 32. It predates per-row identities and is known by its bytes.

`races/` holds one archive a board, named by build architecture, chip and PCI device id, the
way [`relative_board.py`](../../../../docs/maintainer/route-regret.md#reproducing-the-ranker)
packs it. All were raced in December 2026 by one build of the kernels, the ring tile among them,
in this order: the heads, the calls of [`census.jsonl`](census.jsonl) (1,132 projection shapes, 151 of
them recorded from served models), and 425 matrices that 38 served starts read and no archive had:
drafters, assistants and other formats of the same models, at 1 to 8, 12, 16, 24, 32, 48 and 64
tokens. The last list was cut into chunks in random order and shared among the boards of an
architecture, so a board holds a part of it; the RTX 2080 Ti has the smallest, and lacks a part of
the widest calls. A row carries its `query`, the median `times_us` of every admitted route, the
routes whose repeated passes disagreed (`unstable`), the protocol, sample and call counts, the chip
with its SM count as `device`, and the kernel identity of the measuring build as
`fit_kernel_sha256`.

`rounds/` holds the calls of `races/` timed [as a round runs them](rounds/README.md). The fit takes
these times instead of those above.

`firsts/` holds the ranking's first candidate of every call of `rounds/` (of `races/` for the RTX
2080 Ti) as the stored fit gave it, a line a call in the order of the archives.

`earlier/` holds the archives of the fit before this one, races and rounds of older kernels. They
fill in the calls the new ones do not hold (`--earlier`, `--earlier-rounds`), and all the rounds of
the RTX 2080 Ti. In them a board's archive holds none of the frozen archive's queries, and the races
state the identity of their checkout over the full list of
[`relative_fit_inputs.txt`](../../../../src/ops/generic/relative_fit_inputs.txt).

`held/` holds the RTX 4060 Ti's races and rounds of the same calls. No fit takes them: they examine
it on a board it has not seen.
`held/ring64/` holds 16-bit calls of 56 and 64 tokens that the ring tile can take, raced on nine
boards on 1 January 2027, the whole menu of each as a round runs it. No fit takes them either: a rule
gives the tile those calls ([462](../../../../docs/maintainer/decisions/462.md)).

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
scores exactly the boards no `--races` archive holds, and those three are an external
examination of a fit, of the kernels of its day. Its times are rows of one kernel's launches, a kernel racing itself, and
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
