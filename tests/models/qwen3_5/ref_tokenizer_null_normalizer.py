r"""Writes tokenizer_null_normalizer_fixture.h for ninferno_qwen3_5_tokenizer_null_normalizer_test.

    python tests/models/qwen3_5/ref_tokenizer_null_normalizer.py QWEN4_DIR OUT_HEADER

QWEN4_DIR is a Qwen/Qwen4-35B-A3B(-FP8) snapshot: the reference tokenizer (tiktoken.model through
tokenization_qwen4.py, loaded with trust_remote_code as the model card says; needs transformers,
tokenizers and tiktoken) and tokenizer-compat/tokenizer.json, whose "normalizer" is null.

For every text of TEXTS (non-NFC ones among them) the reference ids are the reference tokenizer's
tokenize_segment, the path its chat encoding takes for message text. The script runs the compat
tokenizer.json through the `tokenizers` library twice, as shipped (normalizer null: identity) and
with the normalizer set to NFC, and reports which one equals the reference on every text; it
refuses to write the header unless identity does and NFC does not. The header embeds what the
reference encodings and the NFC ones touch: the 256 byte symbols, the merges BPE applies (in rank
order) and their results, with the checkpoint's ids, plus each text's reference and NFC ids.
"""

from __future__ import annotations

import copy
import importlib
import importlib.machinery
import importlib.util
import json
import sys
import unicodedata
from pathlib import Path

import tiktoken
import tokenizers
from tokenizers import Tokenizer
from transformers import AutoTokenizer

TEXTS = [
    "Hello world",
    "def add(a, b):\n    return a + b  # sum\n",
    "你好，世界！ 東京は晴れ。",
    "안녕하세요",
    # Decomposed accents: e + U+0301, a + U+0308, Vietnamese o + U+0302 + U+0301.
    "café",
    "é",
    "Häuser und Bücher",
    "Tiếng Việt",
    # Hangul as conjoining jamo (NFC composes them to precomposed syllables).
    "각 안녕",
    # Singletons NFC replaces: Angstrom sign, Ohm sign, a CJK compatibility ideograph.
    "Å Ω 豈",
    # A stray combining mark, and marks in NFC's reordering (canonical order) case.
    " ́abc",
    "ậ ậ",
]

ADDED = [(248044, "<|endoftext|>"), (248045, "<|im_start|>"), (248046, "<|im_end|>")]


def bpe(word: str, ranks: dict[tuple[str, str], int], used: set[tuple[str, str]]) -> list[str]:
    symbols = list(word)
    while len(symbols) > 1:
        best = None
        for i in range(len(symbols) - 1):
            rank = ranks.get((symbols[i], symbols[i + 1]))
            if rank is not None and (best is None or rank < best[0]):
                best = (rank, i)
        if best is None:
            break
        i = best[1]
        used.add((symbols[i], symbols[i + 1]))
        symbols[i:i + 2] = [symbols[i] + symbols[i + 1]]
    return symbols


def c_string(text: str) -> str:
    out = []
    for byte in text.encode("utf-8"):
        ch = chr(byte)
        if ch == "\\" or ch == '"':
            out.append("\\" + ch)
        elif 0x20 <= byte < 0x7F:
            out.append(ch)
        else:
            out.append("\\%03o" % byte)
    return '"' + "".join(out) + '"'


def load_reference(snapshot: Path):
    """The snapshot's Qwen4Tokenizer, as AutoTokenizer(trust_remote_code=True) builds it.

    transformers' remote-code import check also demands xgrammar (imported only inside
    init_xgrammar, which needs torch), so without it the snapshot's modules load as a package.
    """
    try:
        return AutoTokenizer.from_pretrained(str(snapshot), trust_remote_code=True)
    except ImportError:
        spec = importlib.machinery.ModuleSpec("qwen4_reference", None, is_package=True)
        spec.submodule_search_locations = [str(snapshot)]
        sys.modules[spec.name] = importlib.util.module_from_spec(spec)
        module = importlib.import_module("qwen4_reference.tokenization_qwen4")
        return module.Qwen4Tokenizer.from_pretrained(str(snapshot))


def main() -> int:
    snapshot, out = Path(sys.argv[1]), Path(sys.argv[2])
    reference = load_reference(snapshot)
    compat_root = json.loads((snapshot / "tokenizer-compat" / "tokenizer.json").read_text(encoding="utf-8"))
    assert compat_root["normalizer"] is None, compat_root["normalizer"]
    nfc_root = copy.deepcopy(compat_root)
    nfc_root["normalizer"] = {"type": "NFC"}
    as_shipped = Tokenizer.from_str(json.dumps(compat_root))
    as_nfc = Tokenizer.from_str(json.dumps(nfc_root))

    ref_ids, nfc_ids = [], []
    identity_matches, nfc_matches = 0, 0
    for text in TEXTS:
        ref = reference.tokenize_segment(text, allow_special=False)
        identity = as_shipped.encode(text, add_special_tokens=False).ids
        nfc = as_nfc.encode(text, add_special_tokens=False).ids
        identity_matches += identity == ref
        nfc_matches += nfc == ref
        print(json.dumps({"text": text, "nfc_changes": unicodedata.normalize("NFC", text) != text,
                          "reference": ref, "identity_equal": identity == ref, "nfc_equal": nfc == ref},
                         ensure_ascii=True))
        ref_ids.append(ref)
        nfc_ids.append(nfc)
    non_nfc = sum(unicodedata.normalize("NFC", t) != t for t in TEXTS)
    print(json.dumps({"texts": len(TEXTS), "non_nfc_texts": non_nfc, "identity_equals_reference":
                      identity_matches, "nfc_equals_reference": nfc_matches}))
    if identity_matches != len(TEXTS) or nfc_matches == len(TEXTS):
        print("the reference is not null = identity on this corpus; header not written")
        return 1

    # The same ids by hand (Split + ByteLevel + BPE on the merges), collecting the merges applied.
    model = compat_root["model"]
    vocab = model["vocab"]
    pair = lambda m: tuple(m) if isinstance(m, list) else tuple(m.split(" "))
    merges = [pair(m) for m in model["merges"]]
    ranks = {m: r for r, m in enumerate(merges)}
    byte_symbols = [s for s, _ in sorted(vocab.items(), key=lambda kv: kv[1]) if len(s) == 1]
    used: set[tuple[str, str]] = set()
    for i, text in enumerate(TEXTS):
        for ids, normalized in ((ref_ids[i], text), (nfc_ids[i], unicodedata.normalize("NFC", text))):
            mine = []
            for word, _ in as_shipped.pre_tokenizer.pre_tokenize_str(normalized):
                mine += [vocab[s] for s in bpe(word, ranks, used)]
            assert mine == ids, (text, mine, ids)

    kept = sorted(used, key=lambda m: ranks[m])
    symbols = set(byte_symbols) | {a + b for a, b in kept}
    small_vocab = {s: vocab[s] for s in symbols}
    # The reduced vocabulary (merges applied, no whole-word lookup) gives the same ids.
    small = dict(compat_root)
    small["model"] = dict(model, vocab=small_vocab, merges=[list(m) for m in kept], ignore_merges=False)
    small["added_tokens"] = []
    small["truncation"] = None
    small_nfc = dict(small, normalizer={"type": "NFC"})
    for root, expected in ((small, ref_ids), (small_nfc, nfc_ids)):
        tok = Tokenizer.from_str(json.dumps(root))
        for i, text in enumerate(TEXTS):
            got = tok.encode(text, add_special_tokens=False).ids
            assert got == expected[i], (text, got, expected[i])

    lines = [
        "// Generated by tests/models/qwen3_5/ref_tokenizer_null_normalizer.py (tiktoken "
        + tiktoken.__version__ + ",",
        "// tokenizers " + tokenizers.__version__ + ") from Qwen/Qwen4-35B-A3B-FP8: its reference tokenizer",
        "// (tiktoken.model through tokenization_qwen4.py)",
        "// and tokenizer-compat/tokenizer.json (normalizer null). The merges the texts below use, their",
        "// symbols with the checkpoint's ids, each text's reference ids and the ids the compat file gives",
        "// with an NFC normalizer. Do not edit.",
        "#pragma once",
        "",
        "#include <string_view>",
        "#include <utility>",
        "#include <vector>",
        "",
        "namespace null_normalizer_fixture {",
        "",
        "inline constexpr std::string_view kSplit = "
        + c_string(compat_root["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]) + ";",
        "",
        "struct Symbol {",
        "    std::string_view text;",
        "    int id;",
        "};",
        "",
        "inline const std::vector<Symbol> kVocab = {",
    ]
    for s in sorted(symbols, key=lambda s: vocab[s]):
        lines.append("    {" + c_string(s) + ", " + str(vocab[s]) + "},")
    lines += ["};", "", "inline const std::vector<std::pair<std::string_view, std::string_view>> kMerges = {"]
    for a, b in kept:
        lines.append("    {" + c_string(a) + ", " + c_string(b) + "},")
    lines += ["};", "", "inline const std::vector<Symbol> kAdded = {"]
    for id, content in ADDED:
        lines.append("    {" + c_string(content) + ", " + str(id) + "},")
    lines += ["};", "",
              "// text, the reference tokenizer's ids, the ids under an NFC normalizer.",
              "struct Case {", "    std::string_view text;", "    std::vector<int> reference;",
              "    std::vector<int> nfc;", "};", "",
              "inline const std::vector<Case> kCases = {"]
    for i, text in enumerate(TEXTS):
        lines.append("    {" + c_string(text) + ",")
        lines.append("     {" + ", ".join(map(str, ref_ids[i])) + "},")
        lines.append("     {" + ", ".join(map(str, nfc_ids[i])) + "}},")
    lines += ["};", "", "} // namespace null_normalizer_fixture", ""]
    out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(json.dumps({"merges": len(kept), "symbols": len(symbols), "out": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
