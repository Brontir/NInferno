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
- Local: templates nested too deep are refused (400 levels and 10,000 tokens a tag in the parser,
  3,000 statements inside one another at a render); a macro that calls itself without end took the
  process down (#1782).
- llama.cpp #29776 and #32396 (a scope holds what it sets and looks outward for the rest; a loop
  opens one for its filter only where it has a filter) and #32023 (a value is as large as its kind
  needs, literals and names are made once, a lookup copies no builtin table), ported by hand. Here a
  macro reads the scope it was defined in, which may have ended by then, so scopes are shared nodes
  and not pointers into the caller's stack.
- Local: an iteration makes its `loop` object only where the loop's body names `loop`, which the
  parser knows.
- Local: a loop whose body is one `if` ends before an iteration that would run an empty branch by
  tests that name nothing of the loop, as nothing can change behind it. Templates look for something
  among all messages so, once for each of them, and jinja has no `break`: Gemma 4's took 20 times
  as long for 301 messages (`for_statement::over`).
- Local: a float prints as Python's `repr` and `json.dumps` write it (`python_float` in `json.cpp`;
  `tests/text/python_float_cases.inc` is a table made with Python). nlohmann's writer gives some
  decimals 17 digits (0.37747) and changes to an exponent at 1e15 and not at 1e16.
