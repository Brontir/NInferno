## Additional generation check for #2850 and #2851

Use bash run.sh 75 1789 7 on Turing, substituting 86, 89 or 120a on the other generations. The same harness runs both. These data are additional repeats and a Turing extension. They are outside the primary counts.

### #2850, random scores

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 2080 Ti | 6.508 | 5.125 | 1.270× | 280/280 | 0 | 1.055× |
| RTX 3080 | 3.111 | 2.598 | 1.198× | 223/280 | 0 | 1.006× |
| RTX 4060 Ti | 2.721 | 2.214 | 1.229× | 212/280 | 0 | 1.000× |
| RTX 5080 | 2.186 | 1.873 | 1.167× | 218/280 | 0 | 1.000× |
| RTX 5090 | 2.243 | 1.932 | 1.161× | 221/280 | 10 | 0.998× |
| All | 3.064 | 2.544 | 1.204× | 1154/1400 | 10 | 0.998× |

### #2851, entry replication

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 2080 Ti | 3.570 | 3.092 | 1.154× | 340/396 | 19 | 0.977× |
| RTX 3080 | 2.284 | 1.986 | 1.150× | 339/396 | 0 | 1.003× |
| RTX 4060 Ti | 2.088 | 1.818 | 1.148× | 362/396 | 3 | 0.975× |
| RTX 5080 | 1.671 | 1.464 | 1.142× | 337/396 | 1 | 0.966× |
| RTX 5090 | 1.627 | 1.425 | 1.141× | 356/396 | 6 | 0.997× |
| All | 2.153 | 1.877 | 1.147× | 1734/1980 | 29 | 0.966× |
