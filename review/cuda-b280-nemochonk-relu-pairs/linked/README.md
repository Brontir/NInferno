## Linked regression test

I also linked the actual engine test for the wide residual and the exhaustive BF16 check against a local integration of #2875 at dd537cf9f plus the later drafts through #2886 and this change. It passed on RTX 3080, RTX 4060 Ti, RTX 5080, RTX 5090. The first build kit omitted the vendored JSON header. These runs include it and use the repository test file, production translation unit, and required core sources. The linked test is separate from the timing harness.

From the combined checkout run bash run.sh 86 (89 on Ada, 120a on Blackwell). The script links only the code needed for this fixture. The same test can also run on this branch alone, which lacks the extra initialization tests from #2851.
