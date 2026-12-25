# NInferno Jinja source base

This maintained implementation originates from [llama.cpp](https://github.com/ggml-org/llama.cpp),
commit [`7609846557c50f9d984719a9e1e8c5f3d02f807b`](https://github.com/ggml-org/llama.cpp/commit/7609846557c50f9d984719a9e1e8c5f3d02f807b),
`common/jinja/`, under the MIT license; see [LICENSE](LICENSE).

NInferno maintains this fork for chat-template rendering and adopts upstream fixes selectively.

Unicode case data is generated from Unicode 17.0.0 `SpecialCasing.txt` and
`DerivedCoreProperties.txt`, under [UNICODE-LICENSE](UNICODE-LICENSE):

```bash
python3 tools/generate_jinja_unicode.py /path/to/unicode-17.0.0
```

Adopted and local fixes, each pinned by `tests/text/test_jinja.cpp`:

- llama.cpp #20782 (GHSA-q9j6-4hhc-rq9p, GHSA-2q4c-9gq5-5vfp) and #20913 are part of the base.
- llama.cpp #30533 (a `{% set %}` in a loop body stays in its iteration), #30941 (a namespace has
  no dict methods), #31059 (`select`/`reject` take a test, `selectattr`/`rejectattr` an attribute
  and a test), #30819 (`unique`; here strings fold case unless `case_sensitive`, as jinja2) and
  #30929 (`\xHH` escapes), ported by hand to this fork's layout. #30362 and #30483 (`tojson`
  floats, NaN and Infinity as Python writes them) were already this fork's behaviour.
- llama.cpp #29244 (a sign before a name: `-n`, `x[:-n]`), read in the parser wherever an operand is
  expected, so a number after `else` keeps its sign too (`a if b else -1`: the chat template of the
  Mistral 5 Nano GGUF files, #1608).
- Local: a test of one argument may drop its parentheses (`x is sameas false`, `x is eq 3`), as
  jinja2's `parse_test` reads it (upstream kept a FIXME), and the `sameas` test (Python's `is`:
  `0 is sameas false` is false). Muse Glimmer 1.5's chat template uses both (#1617).
- Local: `lstrip_blocks` no longer drops a template's first character when only blanks separate
  it from the first block tag (`lexer.cpp`; upstream master still has the off-by-one).
- Local: `raise_exception()` throws `template_raised_exception`, which `statement::execute` passes
  through untraced, and `src/text/jinja.cpp` hands its message on without the source name, so a
  template's refusal ("No user query found in messages.") reaches the client as written; genuine
  template errors keep the source name and the source-location trace.
