"""What some tests compare NInferno with and the repository does not hold: tokenizers and chat
templates of published checkpoints with the ids `tokenizers` and transformers give for them, and a
small GGUF.

    python -m venv VENV && VENV/bin/pip install -r tests/convert_native/requirements.txt
    VENV/bin/python tests/prepare_references.py OUT
    . OUT/env.sh && ctest --test-dir build && tools/audit/ctest_skips.sh build

transformers belongs into an environment of its own; torch's CPU build will do. Without the files
these tests are skipped, and ctest_skips.sh names them. env.sh also sets NINFERNO_TEST_REFERENCES,
the machine's word that it has them: then ctest_skips.sh fails over a test that lacked one.

    ninferno_chat_template_parity_test, ninferno_qwen3_5_chat_template_parity_test,
    ninferno_qwen3_5_tokenizer_parity_test, ninferno_tool_grammar_budget_test,
    ninferno_readonly_cache_test

ninferno_hf_oracle_test needs the packages alone, in the build's NINFERNO_CONVERT_PYTHON.

The files come from the hub at pinned revisions, no weights among them; what the hub cache holds is
not fetched again. env.sh is written last: a run that broke off leaves none.
"""

from __future__ import annotations

import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QWEN = "qwen3_8_27b"  # of tests/chat/hf_chat_template_parity.py's MODELS: the current Qwen


def small_gguf(work: Path) -> Path:
    """A Llama of random weights, as llama.cpp's own writer writes it."""
    sys.path.insert(0, str(ROOT / "tests" / "convert_native"))
    import synthetic_gguf

    return synthetic_gguf.dense_case(work, "llama", None, 1, rebuilt=True)[0]


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = out / "env.sh"
    env.unlink(missing_ok=True)

    def run(script: str, *arguments: Path) -> None:
        subprocess.run([sys.executable, "-B", str(ROOT / script), *map(str, arguments)], check=True)

    templates, qwen = out / "chat_templates", out / "chat_templates" / QWEN
    run("tests/chat/hf_chat_template_parity.py", templates)
    run("tests/models/qwen3_5/hf_chat_template_parity.py", qwen, out / "qwen_chat")
    run("tests/models/qwen3_5/hf_tokenizer_parity.py", qwen, out / "qwen_tokenizer")
    shutil.rmtree(out / "gguf", ignore_errors=True)
    variables = {
        "NINFERNO_TEST_REFERENCES": out,
        "NINFERNO_CHAT_TEMPLATE_PARITY_ROOT": templates,
        "NINFERNO_CHAT_TEMPLATE_PARITY_DIR": out / "qwen_chat",
        "NINFERNO_TOKENIZER_PARITY_DIR": out / "qwen_tokenizer",
        "NINFERNO_GRAMMAR_TOKENIZER": qwen / "tokenizer.json",
        "NINFERNO_TEST_GGUF": small_gguf(out / "gguf"),
    }
    for path in variables.values():
        if not path.exists():
            raise SystemExit(f"{path} was not written")
    env.write_text("".join(f"export {name}={shlex.quote(str(path))}\n"
                           for name, path in variables.items()), encoding="utf-8")
    print(f"written: {env}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
