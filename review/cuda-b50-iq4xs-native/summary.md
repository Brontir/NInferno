# Native 120a supplementary test

Matched quartets. A = current launch. Strong = maximum of 1 and available normalized control speedups per cell. Ratios above 1 favor the candidate.

Timing forces the bandwidth guard to the boundary. The 5080 is an exclusion check. Direct rows compare R, U and A. Relocated and misaligned rows compare A only.

| Board | Subset | Cells | Over A | Over strong | Min over A | Min over strong | 5% over A | 5% over strong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX_5070_Ti | rotating T3,4 | 2 | 1.0663 | 0.9866 | 1.0461 | 0.9763 | 1 | 0 |
| RTX_5070_Ti | relocated T3,4 | 2 | 1.0480 | 1.0480 | 1.0447 | 1.0447 | 1 | 1 |
| RTX_5070_Ti | rotating direct | 14 | 1.0572 | 0.9909 | 1.0149 | 0.9763 | 5 | 0 |
| RTX_5070_Ti | warm direct | 4 | 1.2714 | 1.0672 | 1.2604 | 1.0541 | 4 | 4 |
| RTX_5070_Ti | direct | 18 | 1.1015 | 1.0074 | 1.0149 | 0.9763 | 9 | 4 |
| RTX_5070_Ti | relocated | 6 | 1.0323 | 1.0323 | 0.9957 | 0.9957 | 1 | 1 |
| RTX_5070_Ti | shifted | 6 | 1.0740 | 1.0740 | 1.0095 | 1.0095 | 4 | 4 |
| RTX_5070_Ti | all real | 30 | 1.0818 | 1.0254 | 0.9957 | 0.9763 | 14 | 9 |
| RTX_5070_Ti | synthetic | 8 | 1.0818 | 1.0818 | 1.0359 | 1.0359 | 6 | 6 |
| RTX_5080 | rotating T3,4 | 2 | 1.0842 | 1.0086 | 1.0731 | 0.9991 | 2 | 0 |
| RTX_5080 | relocated T3,4 | 2 | 1.0750 | 1.0750 | 1.0657 | 1.0657 | 2 | 2 |
| RTX_5080 | rotating direct | 14 | 1.0577 | 0.9991 | 1.0221 | 0.9874 | 6 | 0 |
| RTX_5080 | warm direct | 4 | 1.2971 | 1.0499 | 1.2856 | 1.0280 | 4 | 1 |
| RTX_5080 | direct | 18 | 1.1068 | 1.0102 | 1.0221 | 0.9874 | 10 | 1 |
| RTX_5080 | relocated | 6 | 1.0480 | 1.0480 | 1.0187 | 1.0187 | 3 | 3 |
| RTX_5080 | shifted | 6 | 1.0805 | 1.0805 | 1.0371 | 1.0371 | 4 | 4 |
| RTX_5080 | all real | 30 | 1.0895 | 1.0314 | 1.0187 | 0.9874 | 17 | 8 |
| RTX_5080 | synthetic | 8 | 1.0786 | 1.0786 | 1.0550 | 1.0550 | 8 | 8 |

## Microseconds


| Board | Case | T | A us | X us | Over A | Over strong | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX_5070_Ti | spread | 3 | 16.2313 | 14.9330 | 1.0868 | 0.9971 | 9 |
| RTX_5070_Ti | spread | 4 | 18.0208 | 17.2171 | 1.0461 | 0.9763 | 9 |
| RTX_5070_Ti | relocated | 3 | 16.1243 | 15.4290 | 1.0447 | 1.0447 | 9 |
| RTX_5070_Ti | relocated | 4 | 18.2016 | 17.3285 | 1.0513 | 1.0513 | 9 |
| RTX_5080 | spread | 3 | 14.4544 | 13.1954 | 1.0955 | 1.0183 | 9 |
| RTX_5080 | spread | 4 | 16.5253 | 15.3989 | 1.0731 | 0.9991 | 9 |
| RTX_5080 | relocated | 3 | 14.6578 | 13.7545 | 1.0657 | 1.0657 | 9 |
| RTX_5080 | relocated | 4 | 17.1397 | 15.8080 | 1.0844 | 1.0844 | 9 |

## Cautions

- RTX_5070_Ti maximum median baseline drift 1.0121 (uniform T3 R).
  - Below A in relocated T32 0.9957.
  - Below strong in relocated T32 0.9957, spread T2 0.9983, spread T3 0.9971, spread T4 0.9763, spread T6 0.9848, spread T8 0.9824, spread T12 0.9835, spread T16 0.9877, spread T24 0.9943, spread T32 0.9982, uniform T3 0.9976, uniform T4 0.9830, uniform T8 0.9817, uniform T16 0.9930.
- RTX_5080 maximum median baseline drift 1.0054 (uniform T16 X).
  - Below A in zero cells.
  - Below strong in spread T4 0.9991, spread T6 0.9905, spread T8 0.9995, spread T12 0.9913, spread T16 0.9880, spread T24 0.9959, spread T32 0.9972, uniform T3 0.9874, uniform T4 0.9997, uniform T8 0.9916, uniform T16 0.9977.
