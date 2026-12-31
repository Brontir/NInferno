## Qwen4 whole-row INT8 attention

The production proposal groups consecutive keys by pool. One half warp
keeps one 16-byte stripe and loads it from four consecutive keys.
This changes which worker moves a stripe into shared memory. The
original MMA inputs, scale layout, split order and output stay
fixed. Four warps serve eight query heads per KV head from sm_120.
The earlier architectures retain two warps on that shape.

The production launcher starts a whole CTA per (row, KV head) when
width × batch exceeds floor(22 × SMs / 34). Short split grids and
24-head grids stay as before. In fast, single-sequence prefill on
INT8 KV the first 2,051 rows use dense attention. Only rows after
that cutoff enter the modeled 8K sweep below.

### Fresh production-launcher holdout

CUDA 12.8 with -rdc=false. A is #2449 at 20db25429. B uses the
original code and launches four warps on 16-head whole CTAs.
C includes the proposed changes. This first table includes only
architectures selected for the new path. Ratios are geometric means
of paired medians on generated paged caches. Columns in µs use
geometric means of cell medians. Seven trials per shape. Each
mirrored order was repeated with its first permutation reversed.

| RTX | A → C, µs | C vs A | C vs min(A,B) | ≥5% vs A | Losses | Worst vs A |
|---|---:|---:|---:|---:|---:|---:|
| 4070 Ti | 603.52 → 555.35 | 1.0865× | 0.9853× | 39/43 | 0 | 1.0052× |
| 4090 | 357.76 → 344.75 | 1.0381× | 1.0014× | 7/43 | 0 | 1.0086× |
| 5080 | 431.38 → 373.11 | 1.1562× | 1.0551× | 41/43 | 0 | 1.0455× |
| 5090 | 288.73 → 262.06 | 1.1017× | 1.0378× | 29/43 | 0 | 1.0120× |

Over 172 calls across boards and shapes C gave 1.0948× over A. 116 reached 5%, 0 lost.
C against the per-trial faster of A and B gave 1.0195×, minimum 0.9159×.
Sibling paths, 12 cases, 1.0003×, minimum 0.9985×.
All 1,584 output, workspace and guard comparisons passed on the production launchers.

### By mask family, comparing both controls

| RTX | Shape family | Cells | vs A | vs min(A,B) | ≥5% vs min(A,B) | Worst vs min(A,B) |
|---|---|---:|---:|---:|---:|---:|
| 4070 Ti | 8K chunks | 21 | 1.0865× | 0.9955× | 0 | 0.9791× |
| 4070 Ti | mixed | 4 | 1.0590× | 0.9480× | 0 | 0.9159× |
| 4070 Ti | rotated | 7 | 1.0926× | 0.9713× | 0 | 0.9174× |
| 4070 Ti | random | 4 | 1.0537× | 0.9588× | 0 | 0.9241× |
| 4070 Ti | earliest | 4 | 1.1296× | 1.0148× | 0 | 0.9762× |
| 4070 Ti | latest | 3 | 1.0975× | 0.9948× | 0 | 0.9709× |
| 4090 | 8K chunks | 21 | 1.0273× | 1.0074× | 0 | 0.9890× |
| 4090 | mixed | 4 | 1.0272× | 0.9831× | 0 | 0.9791× |
| 4090 | rotated | 7 | 1.0865× | 0.9728× | 1 | 0.9316× |
| 4090 | random | 4 | 1.0185× | 0.9788× | 0 | 0.9750× |
| 4090 | earliest | 4 | 1.0536× | 1.0530× | 3 | 1.0290× |
| 4090 | latest | 3 | 1.0243× | 1.0146× | 0 | 0.9979× |
| 5080 | 8K chunks | 21 | 1.1476× | 1.0523× | 13 | 1.0306× |
| 5080 | mixed | 4 | 1.1621× | 1.0457× | 1 | 1.0320× |
| 5080 | rotated | 7 | 1.1767× | 1.0758× | 4 | 1.0348× |
| 5080 | random | 4 | 1.1581× | 1.0466× | 1 | 1.0310× |
| 5080 | earliest | 4 | 1.1511× | 1.0497× | 3 | 1.0280× |
| 5080 | latest | 3 | 1.1661× | 1.0580× | 3 | 1.0549× |
| 5090 | 8K chunks | 21 | 1.0669× | 1.0270× | 1 | 1.0120× |
| 5090 | mixed | 4 | 1.1237× | 1.0325× | 0 | 1.0303× |
| 5090 | rotated | 7 | 1.1390× | 1.0494× | 2 | 1.0144× |
| 5090 | random | 4 | 1.1224× | 1.0293× | 0 | 1.0200× |
| 5090 | earliest | 4 | 1.1236× | 1.0855× | 4 | 1.0722× |
| 5090 | latest | 3 | 1.1802× | 1.0428× | 0 | 1.0383× |

### Kernel time for an 8,192-token prompt

The table sums the median times of actual sparse caller widths
for ten independent layer sets. Groups of neighboring rows
share up to 384 older pools and select recent and random pools.
Each partition after the initial dense prefix comprises 6,141
rows across 12, 6 or 3 calls per layer for 512, 1024 or 2048.
The rows include partial final pools. No append, index scoring,
selection, other kernels or serving overhead are included.

| RTX | Chunk | A → C, ms | Speedup | vs min(A,B) | Saved, ms |
|---|---:|---:|---:|---:|---:|
| 4070 Ti | 512 | 57.851 → 52.854 | 1.0946× | 0.9922× | 4.998 |
| 4070 Ti | 1024 | 54.645 → 50.799 | 1.0757× | 1.0017× | 3.847 |
| 4070 Ti | 2048 | 54.017 → 50.149 | 1.0771× | 0.9956× | 3.867 |
| 4090 | 512 | 32.753 → 31.987 | 1.0240× | 1.0032× | 0.766 |
| 4090 | 1024 | 32.448 → 31.380 | 1.0340× | 1.0113× | 1.068 |
| 4090 | 2048 | 31.416 → 30.720 | 1.0226× | 1.0133× | 0.696 |
| 5080 | 512 | 42.910 → 36.383 | 1.1794× | 1.0614× | 6.527 |
| 5080 | 1024 | 38.910 → 34.596 | 1.1247× | 1.0446× | 4.314 |
| 5080 | 2048 | 37.086 → 34.640 | 1.0706× | 1.0328× | 2.446 |
| 5090 | 512 | 26.873 → 25.397 | 1.0581× | 1.0261× | 1.477 |
| 5090 | 1024 | 25.481 → 23.022 | 1.1068× | 1.0317× | 2.458 |
| 5090 | 2048 | 23.633 → 23.144 | 1.0211× | 1.0211× | 0.489 |

### Lowest stock ratio on each device

| RTX | Width | Keys | Mask | A → C, µs | Ratio |
|---|---:|---:|---:|---:|---:|
| 4070 Ti | 1024 | 65536 | 0 | 1401.60 → 1394.50 | 1.0052× |
| 4090 | 256 | 8192 | 1 | 127.55 → 126.46 | 1.0086× |
| 5080 | 168 | 8192 | 1 | 95.75 → 91.65 | 1.0455× |
| 5090 | 2048 | 6144 | 6 | 801.38 → 792.12 | 1.0120× |

### Excluded architectures

The following data cover unselected candidates only. Their deployed
route remains A in the source patch.

| RTX | Candidate vs A | vs min(A,B) | Worst vs A | Losses | Worst W/K/mask |
|---|---:|---:|---:|---:|---|
| 3060 | 1.0360× | 0.9920× | 0.8575× | 7/43 | 1024/8192/0 |
| 3090 | 1.0722× | 0.9948× | 0.9447× | 2/43 | 1024/65536/0 |

### Exploratory arms

Each screen used a fresh seed. Both earlier confirmations include
two split controls and one 24-head control per device. Ratios against A include all
tested geometries. See README for the individual arm definitions.

| Screen | RTX | Arm | Mean | Min | Losses |
|---|---|---|---:|---:|---:|
| pilot | 3090 | B | 1.0491× | 0.7573× | 4/22 |
| pilot | 3090 | C | 1.0071× | 0.7868× | 5/22 |
| pilot | 3090 | D | 0.9262× | 0.6844× | 19/22 |
| pilot | 3090 | E | 1.0149× | 0.7793× | 5/22 |
| pilot | 3090 | F | 0.7516× | 0.6898× | 22/22 |
| pilot | 3090 | G | 0.9297× | 0.8420× | 20/22 |
| pilot | 4090 | B | 1.0343× | 0.9504× | 4/22 |
| pilot | 4090 | C | 0.9803× | 0.7894× | 13/22 |
| pilot | 4090 | D | 0.9334× | 0.8056× | 20/22 |
| pilot | 4090 | E | 0.9887× | 0.7936× | 8/22 |
| pilot | 4090 | F | 0.8414× | 0.7607× | 21/22 |
| pilot | 4090 | G | 0.9717× | 0.8821× | 20/22 |
| pilot | 5080 | B | 1.0769× | 0.9715× | 2/22 |
| pilot | 5080 | C | 1.0107× | 0.7781× | 4/22 |
| pilot | 5080 | D | 0.8406× | 0.6170× | 22/22 |
| pilot | 5080 | E | 1.0014× | 0.7774× | 5/22 |
| pilot | 5080 | F | 0.6513× | 0.6200× | 22/22 |
| pilot | 5080 | G | 0.8471× | 0.7873× | 22/22 |
| pilot | 5090 | B | 1.0385× | 0.9421× | 6/22 |
| pilot | 5090 | C | 1.0183× | 0.8178× | 7/22 |
| pilot | 5090 | D | 0.9206× | 0.7034× | 20/22 |
| pilot | 5090 | E | 1.0035× | 0.8245× | 9/22 |
| pilot | 5090 | F | 0.8327× | 0.7369× | 22/22 |
| pilot | 5090 | G | 0.9662× | 0.8556× | 18/22 |
| second | 3090 | B | 1.0520× | 0.7693× | 3/23 |
| second | 3090 | C | 0.9870× | 0.9282× | 17/23 |
| second | 3090 | D | 1.0384× | 0.8810× | 2/23 |
| second | 3090 | E | 0.9964× | 0.9893× | 21/23 |
| second | 3090 | F | 1.0501× | 0.7699× | 4/23 |
| second | 3090 | G | 1.0380× | 0.9598× | 4/23 |
| second | 3090 | H | 1.0601× | 0.7290× | 4/23 |
| second | 3090 | I | 1.0087× | 0.9461× | 7/23 |
| second | 3090 | J | 1.0512× | 0.8697× | 2/23 |
| second | 4090 | B | 1.0361× | 0.9536× | 3/23 |
| second | 4090 | C | 0.9762× | 0.8874× | 16/23 |
| second | 4090 | D | 1.0192× | 0.9101× | 7/23 |
| second | 4090 | E | 0.9951× | 0.9753× | 21/23 |
| second | 4090 | F | 1.0355× | 0.9532× | 3/23 |
| second | 4090 | G | 1.0233× | 0.9858× | 2/23 |
| second | 4090 | H | 1.0461× | 0.9669× | 3/23 |
| second | 4090 | I | 0.9910× | 0.9038× | 10/23 |
| second | 4090 | J | 1.0224× | 0.9182× | 6/23 |
| second | 5080 | B | 1.0435× | 0.9670× | 2/23 |
| second | 5080 | C | 1.0109× | 0.9806× | 5/23 |
| second | 5080 | D | 1.0629× | 1.0113× | 0/23 |
| second | 5080 | E | 0.9976× | 0.9922× | 20/23 |
| second | 5080 | F | 1.0417× | 0.9705× | 2/23 |
| second | 5080 | G | 1.0710× | 1.0246× | 0/23 |
| second | 5080 | H | 1.0721× | 0.9760× | 2/23 |
| second | 5080 | I | 1.0730× | 1.0436× | 0/23 |
| second | 5080 | J | 1.0816× | 1.0432× | 0/23 |
| second | 5090 | B | 1.0632× | 0.9764× | 4/23 |
| second | 5090 | C | 0.9742× | 0.8607× | 16/23 |
| second | 5090 | D | 1.0363× | 0.9142× | 5/23 |
| second | 5090 | E | 0.9967× | 0.9900× | 18/23 |
| second | 5090 | F | 1.0607× | 0.9719× | 4/23 |
| second | 5090 | G | 1.0759× | 1.0099× | 0/23 |
| second | 5090 | H | 1.0891× | 0.9961× | 2/23 |
| second | 5090 | I | 1.0255× | 0.9022× | 7/23 |
| second | 5090 | J | 1.0589× | 0.9283× | 5/23 |
| third | 3090 | B | 1.0529× | 0.7617× | 2/23 |
| third | 3090 | C | 1.0107× | 0.9409× | 15/23 |
| third | 3090 | D | 1.0476× | 0.9707× | 5/23 |
| third | 3090 | E | 0.9549× | 0.6322× | 21/23 |
| third | 3090 | F | 1.0035× | 0.4987× | 4/23 |
| third | 3090 | G | 0.9761× | 0.8047× | 18/23 |
| third | 3090 | H | 0.9938× | 0.6935× | 9/23 |
| third | 3090 | I | 0.9771× | 0.7993× | 17/23 |
| third | 3090 | J | 0.9901× | 0.6623× | 9/23 |
| third | 4090 | B | 1.0379× | 0.9595× | 3/23 |
| third | 4090 | C | 1.0210× | 0.9759× | 10/23 |
| third | 4090 | D | 1.0222× | 0.9697× | 5/23 |
| third | 4090 | E | 0.9777× | 0.9504× | 23/23 |
| third | 4090 | F | 1.0236× | 0.9517× | 5/23 |
| third | 4090 | G | 0.9817× | 0.9510× | 19/23 |
| third | 4090 | H | 1.0060× | 0.9486× | 13/23 |
| third | 4090 | I | 0.9844× | 0.9560× | 18/23 |
| third | 4090 | J | 1.0081× | 0.9551× | 11/23 |
| third | 5080 | B | 1.0668× | 0.9750× | 2/23 |
| third | 5080 | C | 0.9932× | 0.9680× | 17/23 |
| third | 5080 | D | 1.0506× | 0.9590× | 2/23 |
| third | 5080 | E | 0.9635× | 0.9558× | 23/23 |
| third | 5080 | F | 1.0330× | 0.9511× | 4/23 |
| third | 5080 | G | 0.9494× | 0.9158× | 23/23 |
| third | 5080 | H | 1.0176× | 0.9370× | 7/23 |
| third | 5080 | I | 0.9510× | 0.9210× | 23/23 |
| third | 5080 | J | 1.0194× | 0.9376× | 7/23 |
| third | 5090 | B | 1.0732× | 0.9873× | 3/23 |
| third | 5090 | C | 1.0167× | 0.9748× | 4/23 |
| third | 5090 | D | 1.0731× | 0.9626× | 2/23 |
| third | 5090 | E | 0.9840× | 0.9554× | 21/23 |
| third | 5090 | F | 1.0499× | 0.9812× | 6/23 |
| third | 5090 | G | 0.9924× | 0.9554× | 15/23 |
| third | 5090 | H | 1.0457× | 0.9663× | 5/23 |
| third | 5090 | I | 0.9951× | 0.9545× | 14/23 |
| third | 5090 | J | 1.0504× | 0.9692× | 5/23 |
| fourth | 3090 | B | 1.0541× | 0.7720× | 4/23 |
| fourth | 3090 | C | 1.0422× | 0.9716× | 4/23 |
| fourth | 3090 | D | 1.0638× | 0.7281× | 4/23 |
| fourth | 3090 | E | 1.0560× | 0.9361× | 4/23 |
| fourth | 3090 | F | 1.0659× | 0.7516× | 2/23 |
| fourth | 3090 | G | 1.0424× | 0.9452× | 1/23 |
| fourth | 3090 | H | 1.0639× | 0.7521× | 2/23 |
| fourth | 3090 | I | 1.0561× | 0.9346× | 3/23 |
| fourth | 3090 | J | 1.0644× | 0.7604× | 2/23 |
| fourth | 3090 | K | 1.0522× | 0.9721× | 1/23 |
| fourth | 3090 | L | 1.0667× | 0.7738× | 2/23 |
| fourth | 4090 | B | 1.0392× | 0.9685× | 3/23 |
| fourth | 4090 | C | 1.0266× | 1.0000× | 0/23 |
| fourth | 4090 | D | 1.0496× | 0.9741× | 3/23 |
| fourth | 4090 | E | 1.0371× | 1.0134× | 0/23 |
| fourth | 4090 | F | 1.0574× | 1.0155× | 0/23 |
| fourth | 4090 | G | 1.0307× | 1.0095× | 0/23 |
| fourth | 4090 | H | 1.0597× | 1.0110× | 0/23 |
| fourth | 4090 | I | 1.0360× | 1.0107× | 0/23 |
| fourth | 4090 | J | 1.0548× | 1.0106× | 0/23 |
| fourth | 4090 | K | 1.0350× | 1.0094× | 0/23 |
| fourth | 4090 | L | 1.0577× | 1.0142× | 0/23 |
| fourth | 5080 | B | 1.0669× | 0.9787× | 2/23 |
| fourth | 5080 | C | 1.0809× | 1.0120× | 0/23 |
| fourth | 5080 | D | 1.1008× | 0.9844× | 2/23 |
| fourth | 5080 | E | 1.0915× | 1.0360× | 0/23 |
| fourth | 5080 | F | 1.1237× | 1.0080× | 0/23 |
| fourth | 5080 | G | 1.0841× | 1.0319× | 0/23 |
| fourth | 5080 | H | 1.1119× | 1.0080× | 0/23 |
| fourth | 5080 | I | 1.0831× | 1.0197× | 0/23 |
| fourth | 5080 | J | 1.1115× | 0.9883× | 1/23 |
| fourth | 5080 | K | 1.0733× | 1.0340× | 0/23 |
| fourth | 5080 | L | 1.1232× | 1.0243× | 0/23 |
| fourth | 5090 | B | 1.0703× | 0.9692× | 4/23 |
| fourth | 5090 | C | 1.0773× | 1.0068× | 0/23 |
| fourth | 5090 | D | 1.0992× | 0.9744× | 1/23 |
| fourth | 5090 | E | 1.0852× | 1.0115× | 0/23 |
| fourth | 5090 | F | 1.1167× | 1.0091× | 0/23 |
| fourth | 5090 | G | 1.0780× | 1.0099× | 0/23 |
| fourth | 5090 | H | 1.1089× | 1.0171× | 0/23 |
| fourth | 5090 | I | 1.0801× | 1.0099× | 0/23 |
| fourth | 5090 | J | 1.1098× | 0.9778× | 1/23 |
| fourth | 5090 | K | 1.0697× | 1.0122× | 0/23 |
| fourth | 5090 | L | 1.1160× | 1.0295× | 0/23 |
| confirm | 3090 | B | 1.0617× | 0.7647× | 3/46 |
| confirm | 3090 | C | 1.0219× | 0.9976× | 2/46 |
| confirm | 4070 Ti | B | 1.0959× | 0.9984× | 2/46 |
| confirm | 4070 Ti | C | 1.0972× | 0.9990× | 1/46 |
| confirm | 4090 | B | 1.0346× | 0.8452× | 3/46 |
| confirm | 4090 | C | 1.0443× | 0.9375× | 1/46 |
| confirm | 5060 Ti | B | 1.0575× | 0.9999× | 1/46 |
| confirm | 5060 Ti | C | 1.0690× | 0.9981× | 2/46 |
| confirm | 5080 | B | 1.0841× | 0.9972× | 3/46 |
| confirm | 5080 | C | 1.0927× | 0.9976× | 2/46 |
| confirm | 5090 | B | 1.0490× | 0.9658× | 9/46 |
| confirm | 5090 | C | 1.0578× | 0.9834× | 4/46 |
| refined | 3090 | B | 1.0594× | 0.7348× | 4/46 |
| refined | 3090 | C | 1.0663× | 0.9074× | 3/46 |
| refined | 4070 Ti | B | 1.0962× | 0.9984× | 1/46 |
| refined | 4070 Ti | C | 1.1214× | 0.9992× | 3/46 |
| refined | 4090 | B | 1.0343× | 0.8521× | 4/46 |
| refined | 4090 | C | 1.0570× | 0.9163× | 3/46 |
| refined | 5080 | B | 1.0600× | 0.9975× | 3/46 |
| refined | 5080 | C | 1.1104× | 0.9994× | 1/46 |
| refined | 5090 | B | 1.0537× | 0.9432× | 8/46 |
| refined | 5090 | C | 1.0936× | 0.9993× | 1/46 |
