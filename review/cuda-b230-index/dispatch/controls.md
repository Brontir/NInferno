# Dispatch tradeoffs

Seeds 937 and 16547 are confirmations from the same GPU set. Each column gives the geometric
mean of paired speedups over the indicated cases. The denominator for both versions is its own
interleaved db862efbe arm. The ratio of updated to original speedups estimates the change
after normalizing for the separate stock arms. A value below one means the update loses time.
The raw before and after variants did not run as a direct randomized pair. The direct columns
in controls.csv divide their separate geometric means of median kernel times.

Worst GPU selects the lowest paired ratio on either seed. Sustained cost selects the GPU with
the largest latency increase on its better seed. It therefore requires both seeds to show a
loss. Latency cost is 100 times the reciprocal of the speed ratio minus 100. The pooled
columns weight each of the 576 cases equally. Supports 33 and 64 already belong to wide and
are not counted twice.

## Standalone #2783

| Grid | Comparison | Pooled | Worst GPU, seeds 937 / 16547 | Worst cost | Sustained cost | Sustained GPU |
|---|---|---:|---|---:|---:|---|
| all | original | 1.0691x | RTX 4090 1.0554 / 1.0547 | 0.00% | 0.00% | none |
| all | updated | 1.0651x | RTX 4090 1.0455 / 1.0456 | 0.00% | 0.00% | none |
| all | updated / original | 0.9962x | RTX 3080 0.9889 / 0.9900 | 1.13% | 1.01% | RTX 3080 |
| short | original | 1.2305x | RTX 4090 1.1768 / 1.1746 | 0.00% | 0.00% | none |
| short | updated | 1.2249x | RTX 4090 1.1605 / 1.1593 | 0.00% | 0.00% | none |
| short | updated / original | 0.9954x | RTX 4070 Ti 0.9857 / 0.9859 | 1.45% | 1.43% | RTX 4070 Ti |
| singleton | original | 0.9965x | RTX 4060 Ti 0.9916 / 0.9926 | 0.85% | 0.75% | RTX 4060 Ti |
| singleton | updated | 0.9884x | RTX 4070 Ti 0.9818 / 0.9892 | 1.85% | 1.49% | RTX 4060 Ti |
| singleton | updated / original | 0.9919x | RTX 4070 Ti 0.9847 / 0.9929 | 1.56% | 1.08% | RTX 3080 |
| wide | original | 0.9966x | RTX 5080 0.9844 / 0.9844 | 1.58% | 1.58% | RTX 5080 |
| wide | updated | 0.9945x | RTX 3080 0.9932 / 0.9943 | 0.69% | 0.62% | RTX 4060 Ti |
| wide | updated / original | 0.9979x | RTX 3080 0.9911 / 0.9921 | 0.90% | 0.81% | RTX 4060 Ti |
| cap33 | original | 0.9948x | RTX 5080 0.9876 / 0.9834 | 1.69% | 1.35% | RTX 5090 |
| cap33 | updated | 0.9947x | RTX 4060 Ti 0.9923 / 0.9947 | 0.77% | 0.65% | RTX 3080 |
| cap33 | updated / original | 0.9998x | RTX 4060 Ti 0.9905 / 0.9941 | 0.96% | 0.60% | RTX 3080 |
| cap64 | original | 0.9960x | RTX 5090 0.9830 / 0.9831 | 1.73% | 1.72% | RTX 5090 |
| cap64 | updated | 0.9942x | RTX 3080 0.9929 / 0.9944 | 0.72% | 0.69% | RTX 4060 Ti |
| cap64 | updated / original | 0.9982x | RTX 4060 Ti 0.9918 / 0.9916 | 0.85% | 0.83% | RTX 4060 Ti |

### Updated relative to original after baseline normalization

| GPU | All | Short | Singleton | Wide | Support 33 | Support 64 |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3080 | 0.9889 / 0.9900 | 0.9860 / 0.9869 | 0.9873 / 0.9893 | 0.9911 / 0.9921 | 0.9940 / 0.9940 | 0.9918 / 0.9930 |
| RTX 4060 Ti | 0.9900 / 0.9900 | 0.9862 / 0.9858 | 0.9924 / 0.9927 | 0.9918 / 0.9920 | 0.9905 / 0.9941 | 0.9918 / 0.9916 |
| RTX 4070 Ti | 0.9895 / 0.9907 | 0.9857 / 0.9859 | 0.9847 / 0.9929 | 0.9931 / 0.9933 | 0.9934 / 0.9950 | 0.9934 / 0.9931 |
| RTX 4090 | 0.9905 / 0.9914 | 0.9862 / 0.9869 | 0.9904 / 0.9930 | 0.9933 / 0.9937 | 0.9979 / 0.9956 | 0.9942 / 0.9952 |
| RTX 5080 | 1.0082 / 1.0100 | 1.0113 / 1.0135 | 0.9901 / 0.9970 | 1.0111 / 1.0112 | 1.0096 / 1.0148 | 1.0059 / 1.0067 |
| RTX 5090 | 1.0078 / 1.0083 | 1.0148 / 1.0171 | 0.9972 / 0.9961 | 1.0063 / 1.0060 | 1.0081 / 1.0112 | 1.0106 / 1.0118 |
| Pooled | 0.9958 / 0.9967 | 0.9949 / 0.9959 | 0.9903 / 0.9935 | 0.9978 / 0.9980 | 0.9989 / 1.0007 | 0.9979 / 0.9985 |

## Including #2784 on both arms

| Grid | Comparison | Pooled | Worst GPU, seeds 937 / 16547 | Worst cost | Sustained cost | Sustained GPU |
|---|---|---:|---|---:|---:|---|
| all | original | 1.0853x | RTX 4090 1.0701 / 1.0696 | 0.00% | 0.00% | none |
| all | updated | 1.0818x | RTX 4090 1.0597 / 1.0604 | 0.00% | 0.00% | none |
| all | updated / original | 0.9968x | RTX 3080 0.9900 / 0.9896 | 1.05% | 1.01% | RTX 3080 |
| short | original | 1.2263x | RTX 4090 1.1685 / 1.1666 | 0.00% | 0.00% | none |
| short | updated | 1.2254x | RTX 4090 1.1577 / 1.1573 | 0.00% | 0.00% | none |
| short | updated / original | 0.9993x | RTX 4060 Ti 0.9875 / 0.9890 | 1.27% | 1.11% | RTX 4060 Ti |
| singleton | original | 1.1181x | RTX 4060 Ti 1.0919 / 1.0926 | 0.00% | 0.00% | none |
| singleton | updated | 1.1110x | RTX 4060 Ti 1.0836 / 1.0820 | 0.00% | 0.00% | none |
| singleton | updated / original | 0.9937x | RTX 4090 0.9867 / 0.9894 | 1.35% | 1.08% | RTX 4090 |
| wide | original | 0.9969x | RTX 5080 0.9867 / 0.9876 | 1.35% | 1.26% | RTX 5080 |
| wide | updated | 0.9929x | RTX 4070 Ti 0.9909 / 0.9919 | 0.92% | 0.82% | RTX 3080 |
| wide | updated / original | 0.9960x | RTX 3080 0.9899 / 0.9900 | 1.02% | 1.01% | RTX 3080 |
| cap33 | original | 0.9950x | RTX 5090 0.9840 / 0.9899 | 1.63% | 1.18% | RTX 5080 |
| cap33 | updated | 0.9927x | RTX 3080 0.9889 / 0.9886 | 1.16% | 1.13% | RTX 3080 |
| cap33 | updated / original | 0.9977x | RTX 3080 0.9889 / 0.9895 | 1.12% | 1.06% | RTX 3080 |
| cap64 | original | 0.9975x | RTX 5090 0.9859 / 0.9852 | 1.50% | 1.43% | RTX 5090 |
| cap64 | updated | 0.9932x | RTX 4070 Ti 0.9913 / 0.9919 | 0.87% | 0.81% | RTX 4070 Ti |
| cap64 | updated / original | 0.9957x | RTX 3080 0.9893 / 0.9895 | 1.08% | 1.06% | RTX 3080 |

### Updated relative to original after baseline normalization

| GPU | All | Short | Singleton | Wide | Support 33 | Support 64 |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3080 | 0.9900 / 0.9896 | 0.9894 / 0.9883 | 0.9912 / 0.9916 | 0.9899 / 0.9900 | 0.9889 / 0.9895 | 0.9893 / 0.9895 |
| RTX 4060 Ti | 0.9900 / 0.9901 | 0.9875 / 0.9890 | 0.9924 / 0.9903 | 0.9910 / 0.9908 | 0.9925 / 0.9928 | 0.9896 / 0.9903 |
| RTX 4070 Ti | 0.9908 / 0.9909 | 0.9901 / 0.9903 | 0.9910 / 0.9913 | 0.9912 / 0.9912 | 0.9944 / 0.9919 | 0.9894 / 0.9898 |
| RTX 4090 | 0.9903 / 0.9913 | 0.9907 / 0.9920 | 0.9867 / 0.9894 | 0.9910 / 0.9914 | 0.9921 / 0.9895 | 0.9909 / 0.9916 |
| RTX 5080 | 1.0083 / 1.0074 | 1.0117 / 1.0117 | 1.0006 / 0.9983 | 1.0083 / 1.0070 | 1.0116 / 1.0088 | 1.0056 / 1.0052 |
| RTX 5090 | 1.0115 / 1.0116 | 1.0256 / 1.0261 | 1.0019 / 0.9997 | 1.0052 / 1.0057 | 1.0127 / 1.0076 | 1.0081 / 1.0093 |
| Pooled | 0.9968 / 0.9968 | 0.9991 / 0.9995 | 0.9940 / 0.9934 | 0.9961 / 0.9960 | 0.9987 / 0.9967 | 0.9954 / 0.9959 |

Run python3 controls.py to regenerate controls.csv from cells.csv.
