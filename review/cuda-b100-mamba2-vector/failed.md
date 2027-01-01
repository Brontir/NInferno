# Discarded attempts

The first production comparison had the default stream upload
the device buffers with a pageable host copy. A second nonblocking
stream performed the initial state reset with no synchronization
between streams. At the no-store check, the unmodified stock side
had zeros where the initialization had finite values. The offsets
varied, including addresses inside slots the scan never writes.
No candidate speedup was calculated from these runs.

| Attempt | GPU | Stock no-store mismatch at state element |
|---|---|---:|
| Complete tiles | RTX 3090 | 123264 |
| Complete tiles | RTX 4070 Ti | 65920 |
| Expanded | RTX 3090 | 16192 |
| Expanded | RTX 4070 Ti | 47040 |
| Expanded | RTX 4080S | 50944 |

The changed harness calls cudaDeviceSynchronize after setup and checks
the entire initial device copy before the untimed launches. Both
operations happen outside timing events. The independent public C++
tests from the earlier round are retained separately in fulltest and
exptest. They do not use that benchmark initialization code.
