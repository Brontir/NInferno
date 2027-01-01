# Initial screens

The full-head kernel differs slightly from the final implementation,
which uses MixRecurrence. A full grid here includes both gates, full
and uneven rows and all tested head counts in that range. The final
selector is applied below to these earlier cases only for analysis.

| Phase | GPU | Grid | Cache | Arm | Cells | vs base | vs best | Min vs best |
|---|---|---|---|---|---:|---:|---:|---:|
| early | RTX 3090 | under half | cold | full | 8 | 1.060× | 1.018× | 0.964× |
| early | RTX 3090 | under half | cold | early | 8 | 1.071× | 1.031× | 0.956× |
| early | RTX 3090 | under half | cold | reg | 8 | 1.051× | 1.011× | 0.961× |
| early | RTX 3090 | under half | warm | full | 8 | 1.073× | 1.024× | 0.960× |
| early | RTX 3090 | under half | warm | early | 8 | 1.062× | 1.015× | 0.948× |
| early | RTX 3090 | under half | warm | reg | 8 | 1.062× | 1.014× | 0.948× |
| early | RTX 3090 | half to full | cold | full | 12 | 1.337× | 1.122× | 1.059× |
| early | RTX 3090 | half to full | cold | early | 12 | 1.348× | 1.132× | 1.072× |
| early | RTX 3090 | half to full | cold | reg | 12 | 1.336× | 1.123× | 1.062× |
| early | RTX 3090 | half to full | warm | full | 12 | 1.441× | 1.159× | 1.060× |
| early | RTX 3090 | half to full | warm | early | 12 | 1.429× | 1.150× | 1.048× |
| early | RTX 3090 | half to full | warm | reg | 12 | 1.422× | 1.146× | 1.054× |
| early | RTX 3090 | over one | cold | full | 12 | 0.989× | 0.902× | 0.861× |
| early | RTX 3090 | over one | cold | early | 12 | 1.002× | 0.913× | 0.851× |
| early | RTX 3090 | over one | cold | reg | 12 | 0.988× | 0.900× | 0.857× |
| early | RTX 3090 | over one | warm | full | 12 | 1.065× | 0.926× | 0.889× |
| early | RTX 3090 | over one | warm | early | 12 | 1.063× | 0.923× | 0.876× |
| early | RTX 3090 | over one | warm | reg | 12 | 1.051× | 0.913× | 0.883× |
| early | RTX 4090 | under half | cold | full | 12 | 1.018× | 0.991× | 0.929× |
| early | RTX 4090 | under half | cold | early | 12 | 1.034× | 1.007× | 0.926× |
| early | RTX 4090 | under half | cold | reg | 12 | 1.019× | 0.991× | 0.920× |
| early | RTX 4090 | under half | warm | full | 12 | 1.050× | 0.995× | 0.914× |
| early | RTX 4090 | under half | warm | early | 12 | 1.039× | 0.983× | 0.895× |
| early | RTX 4090 | under half | warm | reg | 12 | 1.041× | 0.986× | 0.905× |
| early | RTX 4090 | half to full | cold | full | 28 | 1.208× | 1.076× | 1.032× |
| early | RTX 4090 | half to full | cold | early | 28 | 1.214× | 1.081× | 1.036× |
| early | RTX 4090 | half to full | cold | reg | 28 | 1.197× | 1.067× | 1.018× |
| early | RTX 4090 | half to full | warm | full | 28 | 1.453× | 1.201× | 1.058× |
| early | RTX 4090 | half to full | warm | early | 28 | 1.437× | 1.189× | 1.042× |
| early | RTX 4090 | half to full | warm | reg | 28 | 1.435× | 1.187× | 1.056× |
| early | RTX 4090 | over one | cold | full | 12 | 0.995× | 0.932× | 0.900× |
| early | RTX 4090 | over one | cold | early | 12 | 1.009× | 0.945× | 0.893× |
| early | RTX 4090 | over one | cold | reg | 12 | 0.991× | 0.930× | 0.890× |
| early | RTX 4090 | over one | warm | full | 12 | 1.080× | 0.981× | 0.931× |
| early | RTX 4090 | over one | warm | early | 12 | 1.076× | 0.978× | 0.916× |
| early | RTX 4090 | over one | warm | reg | 12 | 1.071× | 0.973× | 0.926× |
| early | RTX 5090 | under half | cold | full | 20 | 1.057× | 1.039× | 0.935× |
| early | RTX 5090 | under half | cold | early | 20 | 1.095× | 1.076× | 0.935× |
| early | RTX 5090 | under half | cold | reg | 20 | 1.045× | 1.027× | 0.906× |
| early | RTX 5090 | under half | warm | full | 20 | 1.096× | 1.091× | 0.963× |
| early | RTX 5090 | under half | warm | early | 20 | 1.096× | 1.093× | 0.985× |
| early | RTX 5090 | under half | warm | reg | 20 | 1.051× | 1.047× | 0.988× |
| early | RTX 5090 | half to full | cold | full | 32 | 1.317× | 1.218× | 1.112× |
| early | RTX 5090 | half to full | cold | early | 32 | 1.348× | 1.248× | 1.137× |
| early | RTX 5090 | half to full | cold | reg | 32 | 1.300× | 1.203× | 1.084× |
| early | RTX 5090 | half to full | warm | full | 32 | 1.398× | 1.247× | 1.016× |
| early | RTX 5090 | half to full | warm | early | 32 | 1.432× | 1.279× | 1.027× |
| early | RTX 5090 | half to full | warm | reg | 32 | 1.388× | 1.238× | 0.999× |
| early | RTX 5090 | over one | cold | full | 4 | 1.070× | 1.046× | 1.015× |
| early | RTX 5090 | over one | cold | early | 4 | 1.105× | 1.082× | 1.015× |
| early | RTX 5090 | over one | cold | reg | 4 | 1.065× | 1.043× | 1.000× |
| early | RTX 5090 | over one | warm | full | 4 | 1.123× | 1.121× | 1.025× |
| early | RTX 5090 | over one | warm | early | 4 | 1.125× | 1.121× | 1.032× |
| early | RTX 5090 | over one | warm | reg | 4 | 1.116× | 1.116× | 1.025× |
| pilot | RTX 3090 | under half | cold | full | 6 | 1.035× | 1.008× | 0.970× |
| pilot | RTX 3090 | under half | cold | full_trace | 6 | 0.977× | 0.952× | 0.902× |
| pilot | RTX 3090 | under half | warm | full | 6 | 1.038× | 0.997× | 0.954× |
| pilot | RTX 3090 | under half | warm | full_trace | 6 | 0.971× | 0.932× | 0.876× |
| pilot | RTX 3090 | over one | cold | full | 18 | 0.992× | 0.953× | 0.756× |
| pilot | RTX 3090 | over one | cold | full_trace | 18 | 0.939× | 0.903× | 0.712× |
| pilot | RTX 3090 | over one | warm | full | 18 | 1.016× | 0.975× | 0.756× |
| pilot | RTX 3090 | over one | warm | full_trace | 18 | 0.957× | 0.919× | 0.719× |
| pilot | RTX 4090 | under half | cold | full | 6 | 0.994× | 0.976× | 0.934× |
| pilot | RTX 4090 | under half | cold | full_trace | 6 | 0.947× | 0.930× | 0.884× |
| pilot | RTX 4090 | under half | warm | full | 6 | 1.006× | 0.961× | 0.917× |
| pilot | RTX 4090 | under half | warm | full_trace | 6 | 0.943× | 0.901× | 0.842× |
| pilot | RTX 4090 | half to full | cold | full | 12 | 1.213× | 1.091× | 1.051× |
| pilot | RTX 4090 | half to full | cold | full_trace | 12 | 1.170× | 1.053× | 1.007× |
| pilot | RTX 4090 | half to full | warm | full | 12 | 1.452× | 1.272× | 1.179× |
| pilot | RTX 4090 | half to full | warm | full_trace | 12 | 1.372× | 1.202× | 1.127× |
| pilot | RTX 4090 | over one | cold | full | 6 | 0.994× | 0.987× | 0.951× |
| pilot | RTX 4090 | over one | cold | full_trace | 6 | 0.960× | 0.952× | 0.920× |
| pilot | RTX 4090 | over one | warm | full | 6 | 1.241× | 1.195× | 1.156× |
| pilot | RTX 4090 | over one | warm | full_trace | 6 | 1.168× | 1.125× | 1.092× |
| pilot | RTX 5080 | under half | cold | full | 6 | 1.086× | 1.068× | 1.030× |
| pilot | RTX 5080 | under half | cold | full_trace | 6 | 1.025× | 1.010× | 0.951× |
| pilot | RTX 5080 | under half | warm | full | 6 | 1.007× | 1.000× | 0.998× |
| pilot | RTX 5080 | under half | warm | full_trace | 6 | 0.994× | 0.989× | 0.967× |
| pilot | RTX 5080 | over one | cold | full | 18 | 1.059× | 1.022× | 0.830× |
| pilot | RTX 5080 | over one | cold | full_trace | 18 | 1.014× | 0.978× | 0.780× |
| pilot | RTX 5080 | over one | warm | full | 18 | 1.130× | 1.082× | 0.896× |
| pilot | RTX 5080 | over one | warm | full_trace | 18 | 1.057× | 1.012× | 0.857× |
