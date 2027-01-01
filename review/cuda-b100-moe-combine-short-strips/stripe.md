## Share an asynchronous strip across parts of one warp

One output warp per token was too wide for larger grids and blocks.
Stage one 16-, 32- or 64-feature strip of every physical slot per CTA.
Group 2 or 4 short tokens in the same warp to eliminate a block-wide
join. Check packed metadata, overlapping 4- or 16-byte requests, and
reversing the issue order. Independently test exact two-wide FP32 FMA
on supported devices. Prediction: 5-12% above the best pair gather at
T2-4, risk of bank conflicts and excessive loads above that. Keep
the previous asynchronous controls and all exactness checks.
