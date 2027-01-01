## Preserve coalescing for displaced addresses

In the first confirmation all 495 aligned calls beat dispatch on five
GPUs. The proposed source also had per-lane scalar fallback for displaced
addresses. That path lost 12.4 percent to dispatch on a 5060 Ti. Keep
the prior coalesced warp body for any displaced input or code output
and compile alignment into the packet helper. Use a fresh seed and eight
rotating buffers. Include two independent batch-1 metadata modes and
offset one of K, V, K codes or V codes separately in addition to the
joint displacement. Predict 10 to 40 percent on aligned calls, less at
4096, parity at displaced addresses. Preserve the current grids. Check all
four planes against stock, plus a separate scalar CPU oracle.
