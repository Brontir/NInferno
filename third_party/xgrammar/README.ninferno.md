# Vendored XGrammar

NInferno vendors the C++ core of XGrammar for constrained decoding (structured output):

- upstream: <https://github.com/mlc-ai/xgrammar>
- tag: `v0.2.7`
- commit: `82505d0d987c36a4209fb3d8571cf6b0f28b5acd`
- license: Apache-2.0; see `LICENSE` and `NOTICE`

Bundled third-party headers, unchanged:

- `3rdparty/picojson/picojson.h`: picojson (as carried by XGrammar v0.2.7), BSD 2-Clause; the
  license text is at the top of the header.
- `3rdparty/dlpack/include/dlpack/dlpack.h`: DLPack commit
  `bbd2f4d32427e548797929af08cfe2a9cbb3cf12` (the XGrammar v0.2.7 submodule pin), Apache-2.0;
  see `3rdparty/dlpack/LICENSE`.

The committed `include/` and `cpp/` files (including `cpp/support/`) are upstream files, unchanged
but for the local changes below.
Python bindings (`python/`, `cpp/tvm_ffi/`), the web and Swift packages, documentation, tests,
googletest and cpptrace are intentionally omitted. The local `CMakeLists.txt` builds the same
static library source set as upstream's `xgrammar` target, without network access at configure
time.

The only integration point is upstream's own `XGRAMMAR_LOG_CUSTOMIZE` hook: the NInferno-owned
`ninferno/log_hook.{h,cc}` defines `LogFatalImpl` and `LogMessageImpl`. Fatal diagnostics still
throw `xgrammar::LogFatalError`; warnings raised while a request grammar is compiled are collected
and turned into a request error, because every such warning in the JSON Schema, regex and EBNF
converters reports a constraint that XGrammar would otherwise weaken silently.

Local change: `cpp/json_schema_converter.cc`, `JSONSchemaConverter::GetPartialRuleForProperties`,
one block marked "NInferno local change". Upstream compiles the properties of an object in schema
order with each optional one skippable, so once a model writes a later optional key, no earlier
optional key can be written any more: the output stays valid JSON and fields silently vanish. The
block lets an object's optional properties and additional keys come in any order, an optional
property at most once (tracked up to 256 rule states per object, none with patternProperties; past
that, the remaining optional properties may repeat), while its required properties keep their
schema order. An object with minProperties/maxProperties counts its entries in the state when all
its optional properties are tracked and it admits no other key (a repeatable key would count twice
for one property); any other counted object keeps upstream's rules, as does an object with
only required properties and no other keys. `any_order` (non-strict Qwen XML tool arguments) is
untouched. When updating, re-apply the block and run `ninferno_structured_output_test` and
`ninferno_chat_test` (their key-order contracts fail without it).

Local change: `JSONSchemaToGrammarWithConverter` (declared in `cpp/json_schema_converter.h`, defined
after `JSONSchemaToGrammar` in `cpp/json_schema_converter.cc`, both marked "NInferno local change")
parses a schema as `JSONSchemaToGrammar` does and converts it with a converter the caller makes.
The NInferno-owned `ninferno/tool_syntax_grammars.{h,cc}` uses it for the tool-call argument formats
XGrammar has no style for (Gemma 4, Pythonic, ATEM), with converters derived from
`JSONSchemaConverter` and `XMLToolCallingConverter`; they rely on the converter's protected hooks.
When updating, re-apply the function and run `ninferno_chat_test` and, with a tokenizer,
`ninferno_tool_grammar_budget_test`.

Local change: `cpp/support/container.h`, `List::Erase`, marked "NInferno (xgrammar #1003)": the
erased value is reset before its slot returns to the free list, so a token mask evicted from the
rule-level cache frees its memory then (upstream kept it alive until the slot was reused, past the
cache's byte budget). Upstream fixed it after v0.2.8 (mlc-ai/xgrammar#1003); drop the line when
updating past that fix.

Local change: `cpp/tokenizer_info.cc`, the token trie's subtree ranges, marked "NInferno (xgrammar
#1006)": a token is in a subtree when the subtree's token is its prefix (upstream tested
containment, so a rejected "ab" masked "cab" with it). The same change as the open upstream PR
mlc-ai/xgrammar#1006 (which also bumps the serialization version; nothing here persists a
TokenizerInfo); drop it once that is merged and released.

Local change: `cpp/fsm.cc`, `FSMWithStartEnd::Optional`, marked "NInferno (xgrammar #1032)": a
fresh accepting start enters the group at its head, so an optional group's tail is not reachable
without its head (v0.2.7 admitted "1.2rc" for `^[0-9]+\.[0-9]+(-[a-z]+)?$` and "a" for `(a+b)?`).
The form of the open upstream PR mlc-ai/xgrammar#1032; drop it once that is merged and released.

Local change: `cpp/grammar_compiler.cc`, `GrammarCompilerSub::MultiThreadCompileGrammar`, marked
"NInferno local change": the compile asks the cancel check of the NInferno-owned
`ninferno/compile_cancel.{h,cc}` scope active on its thread before each token-mask computation,
skips the remaining ones once it answers true and throws `CompileCancelled` after the workers are idle. Upstream has
no way to stop a compile, and a pattern with nested bounded repetitions keeps all of a compile's
threads busy for minutes. Checkpoints sit after the optimizer and the tag-dispatch step and
in the mask loop; a build step itself runs to its end (about 26 ms of a 62 s compile for the
issue's pattern). `src/structured/constraint.cpp` supplies the check. When updating, re-apply the checks and run
`ninferno_structured_output_test` (`cancel_contract`).

To update: replace `include/`, `cpp/`, the two bundled headers and the license files from the new
tag, keep this file and `CMakeLists.txt`, and re-run the structured-output unit tests
(`ninferno_structured_output_test`).

Local change: `cpp/fsm_builder.cc` and `cpp/fsm_builder.h`, marked "NInferno (xgrammar #949)": a
JSON-string regex whose counted repeat exceeds the unroll threshold (128) compiles the repeated body
as a JSON-string regex too, so the subrule keeps the filter of `"`, `\` and control bytes (upstream
v0.2.7 dropped it: a `{1,900}` pattern inside a strict string could end the string early). The same
change as mlc-ai/xgrammar#949 (merged 2026-11-07); drop it when updating past that fix.

Local change: `cpp/earley_parser.cc`, `UTF8CodepointRange` and its four callers, marked "NInferno
(xgrammar #1207)": a character class outside an automaton (a lookahead) no longer keeps a UTF-8 lead
that can only spell an overlong code point, so a mask does not admit a token (" " and the byte E0
before a run of whitespace) that the matcher then refuses. The same change as the open upstream PR
mlc-ai/xgrammar#1207; drop it once that is merged and released.

Local change: `cpp/grammar_functor.cc`, `LookaheadAssertionAnalyzerImpl`, `DetectLookaheadAssertion`
marked "NInferno local change": a rule's lookahead is what follows it at all its occurrences, and a
rule that ends another one takes that one's (upstream v0.2.7: only a rule that occurs once and ends
no other). The rules a counted repetition expands to are of both kinds; without a lookahead every
token that reaches past the end of such a rule is checked at run time, 40 to 70 ms per token of a
Qwen XML argument with a `maxLength`. The open upstream PRs mlc-ai/xgrammar#1073 and #1090 do parts
of this; compare when updating past them.

Local change: `cpp/grammar_matcher.cc`, `FillBitmaskForStates`, `widest_mask` marked "NInferno local
change": a token that a mask stored as rejected tokens accepts is not checked again in the other
states (upstream skips only those of the other two storage types: 80 ms at the start of such an
argument, where a run of whitespace and the text itself are both possible).

Local change: `cpp/grammar_functor.cc`, `RepetitionRangeExpanderImpl`, `SharedRules` marked
"NInferno local change": counted repetitions of one element with different bounds share the rules
that hold their states ("at most n more", the counted step, the last 128 elements). Upstream shares
only repetitions with equal bounds, so each `maxLength` of a schema cost its own 256 token masks:
2 s of a compile on a 248k vocabulary, and a strict tool with five of them passed the 10 s limit.
What stays per pair of bounds is the count itself and the elements of a `minLength` (up to 127).
When updating, re-apply it and run `ninferno_structured_output_test` (`length_bounds_contract`).

Local change: three limits on what a client's definition nests, marked "NInferno local change", where
upstream calls itself once a level and a request of 60 KB ended the process (8 MiB of stack; 1 MiB
took 4 KB): `cpp/json_schema_converter.cc`, `GenerateFromSpec`, 256 types and references inside one
another (a reference counts where it is first followed, so a recursive type is one level), and
`ParseObject`, 256 bytes of a property name in an object that admits other keys, whose pattern nests
once a byte; `cpp/fsm_builder.cc`, `ParseRegexToIR`, 200 groups and quantifiers (a deeper pattern
takes upstream's fallback, whose parser stops at its own limit). When updating, re-apply them and run
`ninferno_structured_output_test` (`deep_definitions_contract`).

Local change: `cpp/grammar_functor.cc`, `SingleElementExprEliminator::MergeCharacters`, marked "NInferno
local change": a choice whose every alternative is one character or one character class becomes one
class. Upstream keeps `(.|\n){20,80}` as a counted rule, which every token of two characters leaves, so
each mask tries the vocabulary at run time: 40 to 300 ms. When updating, re-apply it and run
`ninferno_structured_output_test` (`character_choices_contract`).

Local change: `GrammarMatcher::SetMaskDeadline` and `MaskDeadlineError` (`include/xgrammar/matcher.h`,
`cpp/grammar_matcher.cc`), marked "NInferno local change": a mask still being computed at the deadline
throws. Upstream computes it to the end, 12 s and more for `([a-z]+|,| ){10,200}`. When updating,
re-apply it and run `ninferno_structured_output_test` (`mask_time_contract`).

Local change: `cpp/grammar_matcher.cc`, `FillNextTokenBitmask`, `MaskTriesManyTokens` and `SignState`,
and `cpp/compiled_grammar_impl.h`, `TokenMaskMemo`, marked "NInferno local change": a mask that tries a
64th of the vocabulary or more token by token is kept with the compiled grammar, by a signature of
what the parser still reads of its past (the latest states, and the states that wait for their rules
to end). Upstream computes it again each time: the start of a free key in a Gemma 4 call, 20 to 30 ms
on 262 thousand tokens, comes back at every argument. Grammars with token or character budgets keep
nothing. When updating, compare the fields of `ParserState` with those `SignState` reads, and run
`ninferno_structured_output_test` (`kept_masks_contract`).
