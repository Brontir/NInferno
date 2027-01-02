#!/usr/bin/env python3
"""How many tokens a round of drafts yields while a model thinks, on a running `ninferno-serve`.

    ninferno-serve MODEL --spec dflash --draft-tokens 7 --spec-load none --ngram-draft-tokens 0 \\
        --side-drafts off --lm-head-draft \\
        --no-answer-room --max-concurrency 8 --max-context 4096 --port 8080
    python tools/spec/thinking_rounds.py --port 8080 --lengths m.lengths.json --out m.dflash7.jsonl

192 texts (thinking_texts.json beside this file) are asked with the model's own sampling, eight at
once, and each is cut where its thinking ends, or at 1,000 tokens. The cuts are the texts' own: the
first run of a model writes them to --lengths, and the runs of its other configurations read them. A
sampled token depends on the seed and its place, not on the drafts, so every configuration drafts
the same thoughts. The server must hold one depth for every count of requests and write no copies
and no side drafts, as `spec-tune` does.

What a draft is accepted at depends on the model and the text and not on the board, so any board
does. One line a text: its number, tokens decoded, rounds, drafted and accepted tokens.
registry_thinking.py puts the runs into a record. Why 192: DECISIONS 346. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import threading
import urllib.request
from pathlib import Path

MOST = 1000  # tokens of one text's thinking


def ask(port: int, text: str, tokens: int, seconds: float) -> dict:
    body = {"model": "x", "messages": [{"role": "user", "content": text}], "seed": 1,
            "max_tokens": tokens, "chat_template_kwargs": {"enable_thinking": True}}
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                     json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=seconds) as reply:
        return json.load(reply)


def thinking(reply: dict) -> int:
    return (reply["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens", 0)


def row(index: int, reply: dict) -> list[int]:
    """A text's number, tokens decoded after the first, rounds, drafted and accepted tokens."""
    timings = reply["timings"]
    decoded = reply["usage"]["completion_tokens"] - timings.get("injected_n", 0) - 1
    accepted = timings.get("draft_n_accepted", 0)
    return [index, decoded, decoded - accepted, timings.get("draft_n", 0), accepted]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--texts", type=Path, default=Path(__file__).with_name("thinking_texts.json"))
    parser.add_argument("--lengths", type=Path, required=True, help="where each text's thinking ends")
    parser.add_argument("--out", type=Path, help="the runs; not given: only --lengths is written")
    parser.add_argument("--streams", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=600, help="seconds for one answer")
    args = parser.parse_args()
    texts = json.loads(args.texts.read_text(encoding="utf-8"))
    known = json.loads(args.lengths.read_text()) if args.lengths.exists() else {}
    done = set()
    if args.out and args.out.exists():
        done = {json.loads(line)[0] for line in args.out.read_text().splitlines()}
    todo = [i for i in range(len(texts))
            if (i not in done and str(i) in known if args.out else str(i) not in known)]
    lock, lost = threading.Lock(), []

    def stream() -> None:
        while True:
            with lock:
                if not todo:
                    return
                index = todo.pop(0)
            try:
                reply = ask(args.port, texts[index], known[str(index)] if args.out else MOST,
                            args.timeout)
                with lock:
                    if args.out:
                        with args.out.open("a") as out:
                            print(json.dumps(row(index, reply)), file=out)
                    else:
                        known[str(index)] = max(2, min(MOST, thinking(reply)))
                        args.lengths.write_text(json.dumps(known))
            except (OSError, KeyError, ValueError) as error:
                with lock:
                    lost.append(f"text {index}: {error}")

    threads = [threading.Thread(target=stream) for _ in range(args.streams)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    print(f"{len(lost)} lost" + "".join(f"\n{line}" for line in lost[:3]))
    # Gemma 4 thinks only when it is asked to: lengths of two tokens would make a run of nothing.
    if not args.out and sum(length > 2 for length in known.values()) * 2 < len(known):
        args.lengths.unlink()
        raise SystemExit("most of these texts have no thinking in the answer")


if __name__ == "__main__":
    main()
