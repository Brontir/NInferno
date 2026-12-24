#!/usr/bin/env python3
"""Measures how fast this machine's card reads a prompt: rows of
tests/fixtures/choice/prefill_routes_measured.json.

One server a model file, without a drafter and without prefix reuse; requests of one answer token,
one after another, each with another text. A row's number is the prompt's tokens over the median time
of the whole request.

    python tools/fits/prefill/measure_rows.py --serve build/apps/ninferno-serve --card "RTX 4090" \\
        --source "master 0123abcd" gemma-4-12b=unsloth/gemma-4-12b-it-GGUF:Q4_K_M ...

A model file is NAME=REPOSITORY:QUANTIZATION, NAME as the fixture's `models` call it. Prints one JSON
row a line. Python 3 alone.
"""
import argparse
import json
import random
import statistics
import subprocess
import sys
import time
import urllib.request

WORDS = ("river stone music garden window paper bridge silver forest number winter engine market "
         "planet sailor kitchen pencil castle doctor thunder").split()


def ask(port, words, rng):
    """(prompt tokens, seconds) of one request of about `words` words."""
    text = " ".join(rng.choice(WORDS) for _ in range(words))
    body = {"model": "m", "max_tokens": 1, "temperature": 0.0,
            "messages": [{"role": "user", "content": f"Say one word about: {text}."}]}
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                     json.dumps(body).encode(), {"Content-Type": "application/json"})
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=600) as answer:
        usage = json.load(answer)["usage"]
    return usage["prompt_tokens"], time.monotonic() - start


def up(port, server):
    for _ in range(600):
        if server.poll() is not None:
            return False
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2).close()
            return True
        except OSError:
            time.sleep(1)
    return False


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--serve", required=True, help="the ninferno-serve to start")
    p.add_argument("--card", required=True, help="the card's name in the fixture")
    p.add_argument("--source", required=True, help="the commit measured")
    p.add_argument("--words", default="3100,7300,21800", help="the prompts' lengths")
    p.add_argument("--requests", type=int, default=5, help="of each length")
    p.add_argument("--port", type=int, default=18761)
    p.add_argument("files", nargs="+", metavar="NAME=REPOSITORY:QUANTIZATION")
    a = p.parse_args()
    lengths = [int(n) for n in a.words.split(",")]
    failed = 0
    for file in a.files:
        name, _, rest = file.partition("=")
        repository, _, quant = rest.rpartition(":")
        server = subprocess.Popen(
            [a.serve, repository, "--quant", quant, "--port", str(a.port), "--max-concurrency", "1",
             "--max-context", "24576", "--spec", "none", "--no-prefix-reuse"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            if not up(a.port, server):
                print(f"{file}: the server did not start", file=sys.stderr)
                failed += 1
                continue
            rng = random.Random(7)
            for _ in range(3):  # the clocks up, the first captures done
                ask(a.port, 1200, rng)
            for words in lengths:
                timed = [ask(a.port, words, rng) for _ in range(a.requests)]
                tokens = statistics.median_low(t for t, _ in timed)
                rate = statistics.median(t / s for t, s in timed)
                print(json.dumps({"card": a.card, "model": name, "quant": quant, "prompt": tokens,
                                  "prefill": round(rate, 1), "source": a.source}), flush=True)
        finally:
            server.terminate()
            try:
                server.wait(30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
