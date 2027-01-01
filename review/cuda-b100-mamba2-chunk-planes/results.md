# Scaled planes in the tensor-core Mamba2 scan

Every reference uses the single B plane from #2523. The long ratios are geometric means across T≥256 for H64 G8 B1. Counts and minima also include every transfer shape. Ratios above 1 are faster than the reference.

| Probe | GPU | Arm | Long cold | Long warm | ≥1.05× | Below parity | Minimum |
|---|---|---|---:|---:|---:|---:|---:|
| pilot | RTX 3090 | padded | 0.9979× | 0.9999× | 0/26 | 14/26 | 0.9701× |
| pilot | RTX 3090 | sep | 1.0300× | 1.0310× | 0/26 | 1/26 | 0.9851× |
| pilot | RTX 3090 | factor | 0.9864× | 0.9860× | 0/26 | 18/26 | 0.9701× |
| pilot | RTX 3090 | mix | 1.0142× | 1.0159× | 0/26 | 0/26 | 1.0000× |
| pilot | RTX 3090 | sep_factor | 0.9943× | 0.9976× | 0/26 | 19/26 | 0.9526× |
| pilot | RTX 3090 | sep_mix | 1.0323× | 1.0334× | 1/26 | 0/26 | 1.0153× |
| pilot | RTX 3090 | sep_factor_mix | 1.0733× | 1.0757× | 18/26 | 0/26 | 1.0000× |
| pilot | RTX 4070 Ti | padded | 1.0002× | 0.9996× | 0/26 | 11/26 | 0.9867× |
| pilot | RTX 4070 Ti | sep | 1.0209× | 1.0167× | 0/26 | 1/26 | 0.9747× |
| pilot | RTX 4070 Ti | factor | 1.0013× | 1.0072× | 0/26 | 8/26 | 0.9740× |
| pilot | RTX 4070 Ti | mix | 1.0202× | 1.0126× | 0/26 | 2/26 | 0.9747× |
| pilot | RTX 4070 Ti | sep_factor | 1.0209× | 1.0211× | 0/26 | 4/26 | 0.9873× |
| pilot | RTX 4070 Ti | sep_mix | 1.0309× | 1.0283× | 0/26 | 0/26 | 1.0000× |
| pilot | RTX 4070 Ti | sep_factor_mix | 1.0522× | 1.0399× | 6/26 | 0/26 | 1.0130× |
| pilot | RTX 5070 Ti | padded | 1.0009× | 0.9994× | 0/26 | 13/26 | 0.9690× |
| pilot | RTX 5070 Ti | sep | 0.9922× | 0.9890× | 1/26 | 22/26 | 0.9601× |
| pilot | RTX 5070 Ti | factor | 0.9974× | 0.9920× | 0/26 | 20/26 | 0.9634× |
| pilot | RTX 5070 Ti | mix | 1.0048× | 1.0027× | 0/26 | 4/26 | 0.9655× |
| pilot | RTX 5070 Ti | sep_factor | 0.9973× | 0.9907× | 1/26 | 16/26 | 0.9366× |
| pilot | RTX 5070 Ti | sep_mix | 1.0160× | 1.0096× | 0/26 | 4/26 | 0.9438× |
| pilot | RTX 5070 Ti | sep_factor_mix | 1.0211× | 1.0143× | 0/26 | 4/26 | 0.9410× |
| pairs | RTX 3090 | sep_factor_mix | 1.0737× | 1.0748× | 19/26 | 0/26 | 1.0235× |
| pairs | RTX 3090 | factor_mix | 1.0155× | 1.0132× | 1/26 | 0/26 | 1.0052× |
| pairs | RTX 3090 | pair | 1.0541× | 1.0597× | 11/26 | 1/26 | 0.9991× |
| pairs | RTX 3090 | mix_pair | 1.0289× | 1.0270× | 1/26 | 0/26 | 1.0076× |
| pairs | RTX 3090 | factor_mix_pair | 1.0641× | 1.0682× | 16/26 | 0/26 | 1.0303× |
| pairs | RTX 3090 | sep_factor_mix_pair | 1.0928× | 1.1021× | 24/26 | 0/26 | 1.0208× |
| pairs | RTX 3090 | x | 1.0235× | 1.0232× | 1/26 | 0/26 | 1.0022× |
| pairs | RTX 3090 | factor_mix_x | 1.0107× | 1.0119× | 2/26 | 1/26 | 0.9996× |
| pairs | RTX 3090 | sep_factor_mix_x | 1.0230× | 1.0204× | 3/26 | 0/26 | 1.0123× |
| pairs | RTX 4070 Ti | sep_factor_mix | 1.0497× | 1.0385× | 4/26 | 0/26 | 1.0137× |
| pairs | RTX 4070 Ti | factor_mix | 1.0215× | 1.0271× | 2/26 | 0/26 | 1.0036× |
| pairs | RTX 4070 Ti | pair | 1.0317× | 1.0318× | 1/26 | 1/26 | 0.9988× |
| pairs | RTX 4070 Ti | mix_pair | 1.0370× | 1.0487× | 5/26 | 1/26 | 0.9993× |
| pairs | RTX 4070 Ti | factor_mix_pair | 1.0482× | 1.0409× | 8/26 | 0/26 | 1.0101× |
| pairs | RTX 4070 Ti | sep_factor_mix_pair | 1.0683× | 1.0734× | 24/26 | 0/26 | 1.0037× |
| pairs | RTX 4070 Ti | x | 1.0271× | 1.0335× | 1/26 | 1/26 | 0.9952× |
| pairs | RTX 4070 Ti | factor_mix_x | 1.0345× | 1.0292× | 0/26 | 0/26 | 1.0029× |
| pairs | RTX 4070 Ti | sep_factor_mix_x | 1.0485× | 1.0426× | 6/26 | 0/26 | 1.0101× |
| pairs | RTX 5070 Ti | sep_factor_mix | 1.0192× | 1.0156× | 0/26 | 4/26 | 0.9502× |
| pairs | RTX 5070 Ti | factor_mix | 1.0015× | 0.9997× | 0/26 | 9/26 | 0.9937× |
| pairs | RTX 5070 Ti | pair | 0.9941× | 0.9900× | 0/26 | 21/26 | 0.9557× |
| pairs | RTX 5070 Ti | mix_pair | 1.0129× | 1.0128× | 0/26 | 3/26 | 0.9679× |
| pairs | RTX 5070 Ti | factor_mix_pair | 1.0115× | 1.0112× | 0/26 | 3/26 | 0.9714× |
| pairs | RTX 5070 Ti | sep_factor_mix_pair | 1.0441× | 1.0416× | 5/26 | 3/26 | 0.9704× |
| pairs | RTX 5070 Ti | x | 1.0004× | 1.0006× | 0/26 | 8/26 | 0.9979× |
| pairs | RTX 5070 Ti | factor_mix_x | 1.0220× | 1.0220× | 0/26 | 4/26 | 0.9762× |
| pairs | RTX 5070 Ti | sep_factor_mix_x | 1.0324× | 1.0304× | 3/26 | 3/26 | 0.9618× |
| pairs | RTX 5080 | sep_factor_mix | 1.0292× | 1.0134× | 0/26 | 2/26 | 0.9354× |
| pairs | RTX 5080 | factor_mix | 1.0113× | 1.0005× | 1/26 | 4/26 | 0.9931× |
| pairs | RTX 5080 | pair | 1.0004× | 0.9894× | 0/26 | 17/26 | 0.9500× |
| pairs | RTX 5080 | mix_pair | 1.0149× | 1.0119× | 1/26 | 2/26 | 0.9354× |
| pairs | RTX 5080 | factor_mix_pair | 1.0141× | 1.0082× | 1/26 | 1/26 | 0.9500× |
| pairs | RTX 5080 | sep_factor_mix_pair | 1.0453× | 1.0407× | 6/26 | 2/26 | 0.9677× |
| pairs | RTX 5080 | x | 1.0214× | 1.0065× | 1/26 | 1/26 | 0.9988× |
| pairs | RTX 5080 | factor_mix_x | 1.0286× | 1.0220× | 1/26 | 2/26 | 0.9354× |
| pairs | RTX 5080 | sep_factor_mix_x | 1.0421× | 1.0298× | 3/26 | 2/26 | 0.9354× |
| confirm | RTX 3090 | ship | 1.1033× | 1.1022× | 36/40 | 1/40 | 0.9775× |
| confirm | RTX 4070 Ti | ship | 1.0713× | 1.0718× | 31/40 | 0/40 | 1.0243× |
| confirm | RTX 5070 Ti | ship | 1.0456× | 1.0398× | 9/40 | 3/40 | 0.9669× |
| confirm | RTX 5080 | ship | 1.0464× | 1.0369× | 9/40 | 3/40 | 0.9604× |
