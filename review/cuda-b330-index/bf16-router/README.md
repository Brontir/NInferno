## Follow-up on the BF16 router

The primary result remains runs 077 and 082. Here are all additional
recordings with the same seed 35539, the same dispatch and the same
11 paired samples per cell. All ran CUDA 12.8.93. Every FP32 output
matched the deployed dispatcher and the alternate register MMA.
The dyadic CPU reference and buffer guards passed on each run.

| Run | GPU | Stock us | Proposed us | Paired | Strict | >=1.05x | <1x | Floor |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 085 | RTX 5080 | 8.039 | 4.766 | 1.687x | 1.684x | 792/792 | 0 | 1.168x |
| 085 | RTX 5090 | 8.203 | 5.096 | 1.609x | 1.607x | 803/819 | 0 | 1.007x |
| 086 | RTX 3060 | 19.095 | 10.802 | 1.767x | 1.766x | 567/567 | 0 | 1.146x |
| 086 | RTX 3080 | 12.077 | 6.889 | 1.753x | 1.751x | 756/756 | 0 | 1.146x |
| 086 | RTX 4060 Ti | 8.640 | 5.072 | 1.703x | 1.701x | 621/621 | 0 | 1.138x |
| 086 | RTX 5090 | 8.088 | 4.984 | 1.623x | 1.620x | 791/819 | 11 | 0.951x |

### What happened near the limit

The first 5090 run had 11 losses, mostly at K=5120 and 6144 and
the last two token widths in the selected half-wave. Look at those
two K values and token widths only below. With E experts and S SMs,
the last width is 8 × floor(S / (2 × ceil(E / 64))). Each GPU uses
its own last width and the preceding one for this comparison.

| Run | GPU | Stock us | Proposed us | Paired | Strict | >=1.05x | <1x | Floor |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 077 | RTX 3060 | 28.245 | 19.587 | 1.439x | 1.436x | 28/28 | 0 | 1.292x |
| 077 | RTX 3080 | 26.413 | 20.639 | 1.279x | 1.278x | 28/28 | 0 | 1.195x |
| 082 | RTX 5080 | 16.742 | 11.963 | 1.400x | 1.398x | 28/28 | 0 | 1.201x |
| 082 | RTX 5090 | 18.193 | 17.291 | 1.053x | 1.052x | 9/28 | 10 | 0.955x |
| 085 | RTX 5080 | 17.096 | 12.102 | 1.412x | 1.411x | 28/28 | 0 | 1.208x |
| 085 | RTX 5090 | 18.248 | 16.712 | 1.092x | 1.091x | 15/28 | 0 | 1.007x |
| 086 | RTX 3060 | 44.158 | 29.083 | 1.516x | 1.516x | 28/28 | 0 | 1.343x |
| 086 | RTX 3080 | 27.216 | 21.363 | 1.273x | 1.272x | 28/28 | 0 | 1.156x |
| 086 | RTX 4060 Ti | 18.939 | 13.153 | 1.439x | 1.438x | 28/28 | 0 | 1.264x |
| 086 | RTX 5090 | 18.158 | 17.278 | 1.051x | 1.050x | 9/28 | 10 | 0.951x |

On the other GPUs this subset gave 1.390x, 196/196 at 1.05x or better, 0 below 1.0x, minimum 1.156x. On
the 5090 the same subset gave 1.064x, 33/84 at 1.05x or better, 20 below 1.0x, minimum 0.951x.
The 5090 losses recurred in 086. The 085 run also had a much
smaller gain near the boundary than in the body of the grid.
The dispatch keeps the shared half-wave rule. These results do
not establish a universal 5% per-cell improvement.

### All selected cells at K=3072

| Run | GPU | Stock us | Proposed us | Paired | Strict | >=1.05x | <1x | Floor |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 077 | RTX 3060 | 15.292 | 8.407 | 1.813x | 1.811x | 63/63 | 0 | 1.330x |
| 077 | RTX 3080 | 14.704 | 7.992 | 1.839x | 1.837x | 84/84 | 0 | 1.160x |
| 082 | RTX 5080 | 9.848 | 5.607 | 1.756x | 1.754x | 88/88 | 0 | 1.244x |
| 082 | RTX 5090 | 10.133 | 6.049 | 1.674x | 1.672x | 84/91 | 1 | 0.976x |
| 085 | RTX 5080 | 9.996 | 5.701 | 1.754x | 1.751x | 88/88 | 0 | 1.239x |
| 085 | RTX 5090 | 10.195 | 6.090 | 1.675x | 1.671x | 89/91 | 0 | 1.045x |
| 086 | RTX 3060 | 24.261 | 13.069 | 1.853x | 1.852x | 63/63 | 0 | 1.376x |
| 086 | RTX 3080 | 15.193 | 8.257 | 1.840x | 1.838x | 84/84 | 0 | 1.157x |
| 086 | RTX 4060 Ti | 10.831 | 5.998 | 1.805x | 1.804x | 69/69 | 0 | 1.301x |
| 086 | RTX 5090 | 10.110 | 6.037 | 1.674x | 1.672x | 84/91 | 1 | 0.977x |

### All selected cells at K=5120

| Run | GPU | Stock us | Proposed us | Paired | Strict | >=1.05x | <1x | Floor |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 077 | RTX 3060 | 24.166 | 13.399 | 1.800x | 1.799x | 63/63 | 0 | 1.263x |
| 077 | RTX 3080 | 23.034 | 12.262 | 1.877x | 1.876x | 84/84 | 0 | 1.205x |
| 082 | RTX 5080 | 15.028 | 8.673 | 1.732x | 1.731x | 88/88 | 0 | 1.187x |
| 082 | RTX 5090 | 15.403 | 9.367 | 1.644x | 1.643x | 82/91 | 7 | 0.955x |
| 085 | RTX 5080 | 15.380 | 8.791 | 1.749x | 1.747x | 88/88 | 0 | 1.189x |
| 085 | RTX 5090 | 15.420 | 9.327 | 1.654x | 1.652x | 86/91 | 0 | 1.018x |
| 086 | RTX 3060 | 38.248 | 20.379 | 1.875x | 1.874x | 63/63 | 0 | 1.343x |
| 086 | RTX 3080 | 23.794 | 12.631 | 1.883x | 1.882x | 84/84 | 0 | 1.202x |
| 086 | RTX 4060 Ti | 17.008 | 9.157 | 1.857x | 1.856x | 69/69 | 0 | 1.264x |
| 086 | RTX 5090 | 15.368 | 9.356 | 1.642x | 1.640x | 82/91 | 7 | 0.951x |

### All selected cells at K=6144

| Run | GPU | Stock us | Proposed us | Paired | Strict | >=1.05x | <1x | Floor |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 077 | RTX 3060 | 29.283 | 16.279 | 1.795x | 1.794x | 63/63 | 0 | 1.247x |
| 077 | RTX 3080 | 27.818 | 14.558 | 1.909x | 1.907x | 84/84 | 0 | 1.195x |
| 082 | RTX 5080 | 17.364 | 10.045 | 1.729x | 1.726x | 88/88 | 0 | 1.221x |
| 082 | RTX 5090 | 17.730 | 10.808 | 1.641x | 1.639x | 81/91 | 3 | 0.967x |
| 085 | RTX 5080 | 17.694 | 10.164 | 1.740x | 1.738x | 88/88 | 0 | 1.235x |
| 085 | RTX 5090 | 17.768 | 10.803 | 1.645x | 1.643x | 83/91 | 0 | 1.007x |
| 086 | RTX 3060 | 46.391 | 24.300 | 1.908x | 1.907x | 63/63 | 0 | 1.380x |
| 086 | RTX 3080 | 28.715 | 15.089 | 1.902x | 1.901x | 84/84 | 0 | 1.156x |
| 086 | RTX 4060 Ti | 19.936 | 10.447 | 1.908x | 1.906x | 69/69 | 0 | 1.322x |
| 086 | RTX 5090 | 17.701 | 10.792 | 1.640x | 1.638x | 81/91 | 3 | 0.968x |

Run the following from the evidence folder with an unmodified
checkout of 016320005cffdffbe23c87a0277f0f85c59404f3 as the header tree. Use 86, 89 or 120a
according to the target GPU.

~~~bash
sm=86
bash confirm/build.sh "$sm" "$repo" 11 35539 > new.csv
python3 report.py
~~~

Here is the complete harness for these repeats. Each graph contains
twelve launches. The sample time is the mean of two CUDA event times
per launch in ABBA or BAAB order. The strict ratio is the minimum
of the median paired ratio and the fastest control median divided
by the proposed median. Controls A and R are the original staged
router, W the register MMA fallback. D uses the proposed dispatcher.
Results above are geometric means. All repeated calls use generated
BF16 inputs and the same weight buffer. The isolated timing covers
only logits, excluding expert selection and execution.
