# Native 120a supplementary test

Matched quartets. A = current launch. Strong = maximum of 1 and available normalized control speedups per cell. Ratios above 1 favor the candidate.

| Board | Subset | Cells | Over A | Over strong | Min over A | Min over strong | 5% over A | 5% over strong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX_5070_Ti | rotating T3,4 | 2 | 1.1688 | 1.1683 | 1.1500 | 1.1494 | 2 | 2 |
| RTX_5070_Ti | relocated T3,4 | 2 | 1.2641 | 1.1500 | 1.2528 | 1.1346 | 2 | 2 |
| RTX_5070_Ti | rotating direct | 14 | 1.1534 | 1.1531 | 1.0227 | 1.0219 | 13 | 13 |
| RTX_5070_Ti | warm direct | 4 | 1.0348 | 1.0345 | 1.0253 | 1.0246 | 0 | 0 |
| RTX_5070_Ti | direct | 18 | 1.1260 | 1.1256 | 1.0227 | 1.0219 | 13 | 13 |
| RTX_5070_Ti | relocated | 6 | 1.2558 | 1.1324 | 1.1832 | 1.0385 | 6 | 5 |
| RTX_5070_Ti | hotrel | 4 | 1.1113 | 1.0301 | 1.0769 | 1.0174 | 4 | 0 |
| RTX_5070_Ti | all real | 28 | 1.1504 | 1.1129 | 1.0227 | 1.0174 | 23 | 18 |
| RTX_5070_Ti | synthetic | 20 | 1.2244 | 1.2244 | 1.0312 | 1.0312 | 19 | 19 |
| RTX_5080 | rotating T3,4 | 2 | 1.1349 | 1.1349 | 1.1166 | 1.1166 | 2 | 2 |
| RTX_5080 | relocated T3,4 | 2 | 1.2331 | 1.1162 | 1.2295 | 1.1067 | 2 | 2 |
| RTX_5080 | rotating direct | 14 | 1.1515 | 1.1514 | 1.0168 | 1.0166 | 13 | 13 |
| RTX_5080 | warm direct | 4 | 1.0348 | 1.0345 | 1.0287 | 1.0287 | 0 | 0 |
| RTX_5080 | direct | 18 | 1.1245 | 1.1244 | 1.0168 | 1.0166 | 13 | 13 |
| RTX_5080 | relocated | 6 | 1.2477 | 1.1176 | 1.1781 | 1.0254 | 6 | 5 |
| RTX_5080 | hotrel | 4 | 1.1373 | 1.0401 | 1.0777 | 1.0324 | 4 | 0 |
| RTX_5080 | all real | 28 | 1.1517 | 1.1105 | 1.0168 | 1.0166 | 23 | 18 |
| RTX_5080 | synthetic | 20 | 1.1860 | 1.1860 | 1.0287 | 1.0287 | 18 | 18 |

## Microseconds


| Board | Case | T | A us | W us | Over A | Over strong | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX_5070_Ti | spread | 3 | 13.5309 | 11.3937 | 1.1879 | 1.1874 | 11 |
| RTX_5070_Ti | spread | 4 | 14.8280 | 12.8860 | 1.1500 | 1.1494 | 11 |
| RTX_5070_Ti | relocated | 3 | 15.2803 | 11.9820 | 1.2755 | 1.1656 | 11 |
| RTX_5070_Ti | relocated | 4 | 16.7610 | 13.3783 | 1.2528 | 1.1346 | 11 |
| RTX_5080 | spread | 3 | 11.5754 | 10.0383 | 1.1534 | 1.1534 | 11 |
| RTX_5080 | spread | 4 | 12.7393 | 11.3950 | 1.1166 | 1.1166 | 11 |
| RTX_5080 | relocated | 3 | 13.0406 | 10.5543 | 1.2367 | 1.1257 | 11 |
| RTX_5080 | relocated | 4 | 14.6587 | 11.9263 | 1.2295 | 1.1067 | 11 |

## Cautions

- RTX_5070_Ti maximum median baseline drift 1.0098 (uniform T16 W).
  - Below A in zero cells.
  - Below strong in zero cells.
  - W over alternative X = 1.0164.
- RTX_5080 maximum median baseline drift 1.0041 (synth768 T8 W).
  - Below A in zero cells.
  - Below strong in zero cells.
  - W over alternative X = 1.0091.
