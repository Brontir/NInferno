#!/usr/bin/env python3
"""How much of a chat's tokens is thinking, on a running `ninferno-serve`.

48 questions as a chat client sends them: no limit on the answer, no sampling given, and nothing said
about thinking. The share is of all tokens, so a long answer counts for more than a short one. It is
the weight of the thinking section in a start's choice of a drafter (src/spec/thinking_share.h,
DECISIONS 346); a new family's row there comes from here.

    ninferno-serve MODEL --port 8080 --max-concurrency 8
    python tools/bench/thinking_share.py --port 8080

`low` and `high`: 95 % of 400 draws of the questions. `unfinished` answers are left out: with more
than a few the share is that of the short ones, so give more --seconds. One JSON line.
Standard library only.
"""
from __future__ import annotations

import argparse
import json
import random
import threading
import time
import urllib.request

# Four dozens, each of code, prose, mathematics, advice and translation.
QUESTIONS = (
    ("Write a Python class for an LRU cache with tests.",
     "Write a short story about a lighthouse keeper and a storm.",
     "A train leaves at 9:10 at 72 km/h, another at 9:40 at 96 km/h on the same track. When does the second catch up? Show the steps.",
     "I slept badly for a week. What could I change in the evening?",
     "Write a SQL schema for a library with loans, and five queries.",
     "Explain to a curious teenager why the sky is blue and the sunset red.",
     "Prove that the sum of two odd numbers is even, then that the product of two odd numbers is odd.",
     "Compare buying and leasing a car for somebody who drives 8000 km a year.",
     "Rewrite this in Rust: def f(xs): return sorted(set(x*x for x in xs if x%2))",
     "Translate into German and French: The meeting was moved to Thursday because the room was taken.",
     "Plan three days in Lisbon in October with a small child.",
     "Summarize the causes of the First World War in eight sentences."),
    ("Write a bash script that finds duplicate files by content and prints them in groups.",
     "Describe how a refrigerator moves heat, for somebody without physics.",
     "My landlord wants to raise the rent by 12 percent. Which questions should I ask before I answer?",
     "Write a dialogue between two siblings who inherit a boat neither of them wants.",
     "Solve x^2 - 5x + 6 = 0 in three different ways and compare them.",
     "Write a TypeScript function that debounces another function, with types and a short example.",
     "List ten ideas for a team lunch where two people are vegan and one has a nut allergy.",
     "Explain what an index in a database does, and when it makes things slower.",
     "Write a polite mail that cancels a dinner on short notice and proposes two other days.",
     "What are the differences between Romanesque and Gothic churches?",
     "A tank is filled by one pipe in 6 hours and by another in 4. How long do both take, with a drain that empties it in 12?",
     "Write a poem of sixteen lines about the last tram of the night."),
    ("Write a Go program that serves a small key value store over HTTP.",
     "Give me a training plan for a first 10 km run in ten weeks.",
     "Explain the difference between correlation and causation with three examples.",
     "Write the opening of a detective novel set in a mountain hut.",
     "How do vaccines train the immune system? Use a comparison a child understands.",
     "Convert this to idiomatic Python: for (int i = 0; i < n; i++) { if (a[i] > m) { m = a[i]; k = i; } }",
     "Which plants grow on a shaded balcony facing north, and how much water do they need?",
     "Prove that there are infinitely many prime numbers.",
     "Write a product description for a wooden desk lamp made by hand.",
     "Summarize the rules of chess for somebody who plays draughts.",
     "What should be in a will, and what is better settled elsewhere?",
     "Translate into Spanish and Italian: The parcel arrived yesterday, but the box was open and one cup was broken."),
    ("Write a CSS grid layout for a photo gallery and explain each rule.",
     "How does a sourdough starter work, and why does mine smell of vinegar?",
     "Three friends share a bill of 86.40 with a tip of ten percent, and one pays only half a share. What does each pay?",
     "Write a speech of two minutes for a colleague who retires after 31 years.",
     "Explain how a hash table handles collisions, with a small example in C.",
     "Compare living in a small town with living in a large city for a family with two children.",
     "Write a regular expression for dates such as 2024-02-29 and say what it cannot check.",
     "What happened in Berlin in November 1989, and why then?",
     "Describe a morning on a fishing boat in the present tense.",
     "How can I find out why my laptop gets slow after an hour?",
     "Explain compound interest and work out 2000 at 3.5 percent over 12 years.",
     "Make a packing list for a week of hiking from hut to hut in September."),
)


def share_of(rows: list[tuple[int, int]]) -> float:
    """Thinking tokens over all tokens of (all, thinking) rows."""
    return sum(t for _, t in rows) / max(1, sum(n for n, _ in rows))


def spread(rows: list[tuple[int, int]], draws: int = 400) -> tuple[float, float]:
    """The share's 2.5th and 97.5th percentile over draws of the rows."""
    rng = random.Random(1)
    shares = sorted(share_of(rng.choices(rows, k=len(rows))) for _ in range(draws))
    return shares[draws // 40], shares[draws - 1 - draws // 40]


def ask(port: int, question: str, seed: int, timeout: float) -> tuple[int, int]:
    body = {"model": "x", "messages": [{"role": "user", "content": question}], "seed": seed}
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                     json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        usage = json.load(reply)["usage"]
    details = usage.get("completion_tokens_details") or {}
    return usage["completion_tokens"], details.get("reasoning_tokens", 0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--streams", type=int, default=8, help="chats at once")
    parser.add_argument("--seconds", type=float, default=600, help="no answer is waited for longer")
    args = parser.parse_args()
    # The first of every dozen, then the second: a run cut short still has asked all four alike.
    todo = [(12 * d + i, QUESTIONS[d][i]) for i in range(12) for d in range(4)]
    lock, rows, lost, end = threading.Lock(), [], [], time.monotonic() + args.seconds

    def stream() -> None:
        while True:
            with lock:
                if not todo or time.monotonic() >= end:
                    return
                seed, question = todo.pop(0)
            try:
                row = ask(args.port, question, seed, max(1.0, end - time.monotonic()))
                with lock:
                    rows.append(row)
            except (OSError, KeyError, ValueError) as error:
                with lock:
                    lost.append(str(error))

    threads = [threading.Thread(target=stream) for _ in range(args.streams)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if not rows:
        raise SystemExit(f"no answer: {lost[0] if lost else 'the server took none'}")
    low, high = spread(rows)
    print(json.dumps({"share": round(share_of(rows), 3), "low": round(low, 3), "high": round(high, 3),
                      "answers": len(rows), "unfinished": len(lost) + len(todo),
                      "tokens": sum(n for n, _ in rows)}))


if __name__ == "__main__":
    main()
