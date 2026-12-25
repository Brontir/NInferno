#!/usr/bin/env python3
"""The time of a decode step on a running `ninferno-serve` under a steady load.

C - 1 requests answer already when one more is sent, and they answer until it has finished: every
step of its decode has the same C requests in it and none reads its prompt meanwhile. Its decode time
over its rounds (plain decode: its steps) is the time of a step at C requests. What a server counts
under chats that come and go, or for requests sent at once, holds the prompts read between the steps
as well: 4 to 18 % more at eight requests (DECISIONS 193).

    ninferno-serve MODEL --port 8080 --max-concurrency 8 --max-context 4096 \\
        --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --side-drafts off
    python tools/bench/steady_rounds.py --port 8080

The prompts ask for code, whose drafts keep above the acceptance watchdog: a request that stops
drafting would leave the rounds of the others narrower (`plain`: such steps). One JSON line a count of
requests; tests/fixtures/round_cost/steady.json holds the lab cards'. Standard library only.

Other work on the machine shows in the steps: a build, or somebody's login by ssh, takes the CPU from
the server for a second and lengthens the steps of that time by 1 to 3 %. `cpu_waits` is the percent of
each run's time in which some task waited for a CPU. A quiet board has 0.0 to 0.3, and a line with a run
over BUSY_PERCENT says `busy`: take it again before comparing it.
"""
from __future__ import annotations

import argparse
import http.client
import json
import statistics
import subprocess
import threading
import time

PATH = "/v1/chat/completions"
TASKS = (
    "Write a Python function about {}, with comments and tests.",
    "Write a C++ class that models {}, with every method implemented.",
    "Write a SQL schema and ten queries for {}.",
    "Write a bash script useful for {}, with functions and error checks.",
    "Write a JSON document of twenty records about {}.",
    "Write a JavaScript module that manages {}, with comments.",
    "Write an HTML page with a table about {}.",
    "Write a Rust struct and its methods for {}, with tests.",
)
SUBJECTS = (
    "sorting algorithms", "mountain hiking", "the printing press", "public parks",
    "guitar practice", "train schedules", "prime numbers", "lighthouses", "bread baking",
    "weather forecasting",
)
NEIGHBOUR_TOKENS = 3072  # a neighbour's answer: it must not end before the measured one
BUSY_PERCENT = 2.0  # of a run's time with a task waiting for a CPU: past it the steps are longer


def prompt(turn: int) -> str:
    """The turn-th prompt: no two of the first 80 are the same."""
    subject = (turn // len(TASKS) + turn) % len(SUBJECTS)
    return TASKS[turn % len(TASKS)].format(SUBJECTS[subject])


def answer_of(reply: dict) -> dict:
    """What a chat completion says of its decode: milliseconds, steps, tokens and drafts."""
    timings = reply.get("timings") or {}
    drafting = timings.get("speculation") or {}
    tokens = (reply.get("usage") or {}).get("completion_tokens") or 0
    rounds = drafting.get("rounds") or 0
    plain = (drafting.get("plain_steps") or 0) + (drafting.get("fallback_steps") or 0)
    return {
        "ms": timings.get("predicted_ms") or 0.0,
        # A server without a drafter counts no steps: one a token after the prompt's.
        "steps": rounds + plain or max(1, tokens - 1),
        "plain": plain if rounds else 0,
        "tokens": tokens,
        "drafted": timings.get("draft_n") or 0,
        "accepted": timings.get("draft_n_accepted") or 0,
    }


def says_a_token(line: bytes) -> bool:
    """Whether a line of a streamed answer holds text of it."""
    if not line.startswith(b"data: {"):
        return False
    choices = json.loads(line[6:]).get("choices") or [{}]
    delta = choices[0].get("delta") or {}
    return bool(delta.get("content") or delta.get("reasoning_content"))


def post(port: int, text: str, tokens: int, stream: bool) -> http.client.HTTPConnection:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
    connection.request("POST", PATH, json.dumps({
        "model": "default", "messages": [{"role": "user", "content": text}], "max_tokens": tokens,
        "temperature": 0.0, "ignore_eos": True, "stream": stream,
        "chat_template_kwargs": {"enable_thinking": False},
    }), {"Content-Type": "application/json"})
    return connection


class Neighbour(threading.Thread):
    """A request that answers until it is told that it is enough."""

    def __init__(self, port: int, text: str, tokens: int) -> None:
        super().__init__(daemon=True)
        self.request = (port, text, tokens)
        self.answering = threading.Event()
        self.enough = threading.Event()
        self.ended_first = False

    def run(self) -> None:
        connection = post(*self.request, stream=True)
        try:
            for line in connection.getresponse():
                if not self.answering.is_set() and says_a_token(line):
                    self.answering.set()
                if self.enough.is_set():
                    return
            self.ended_first = True
        finally:
            self.answering.set()
            connection.close()


def beside(port: int, prompts: list[str], tokens: int) -> dict:
    """The answer to the last prompt, sent once each of the others is being answered."""
    neighbours = [Neighbour(port, text, NEIGHBOUR_TOKENS) for text in prompts[:-1]]
    for neighbour in neighbours:
        neighbour.start()
    for neighbour in neighbours:
        neighbour.answering.wait()
    connection = post(port, prompts[-1], tokens, stream=False)
    answer = answer_of(json.load(connection.getresponse()))
    connection.close()
    if any(neighbour.ended_first for neighbour in neighbours):
        raise RuntimeError("a request beside the measured one ended before it: does the server's "
                           "pool of keys and values hold every request whole?")
    for neighbour in neighbours:
        neighbour.enough.set()
    for neighbour in neighbours:
        neighbour.join()
    time.sleep(0.2)  # the server gives their places back
    return answer


def waited_us(pressure: str) -> int | None:
    """Microseconds since the boot in which a task waited for a CPU: the text of /proc/pressure/cpu."""
    for line in pressure.splitlines():
        if line.startswith("some "):
            return int(line.rsplit("total=", 1)[1])
    return None


class CpuWatch:
    """The percent of the time since the last look in which a task waited for a CPU, where the kernel
    says it."""

    def __init__(self, path: str = "/proc/pressure/cpu") -> None:
        self.path = path
        self.since, self.waited = time.monotonic(), self.read()

    def read(self) -> int | None:
        try:
            with open(self.path, encoding="ascii") as pressure:
                return waited_us(pressure.read())
        except OSError:
            return None

    def look(self) -> float | None:
        now, waited = time.monotonic(), self.read()
        share = None
        if waited is not None and self.waited is not None and now > self.since:
            share = round((waited - self.waited) / (now - self.since) / 1e4, 1)
        self.since, self.waited = now, waited
        return share


def clock_mhz(watch: subprocess.Popen) -> int | None:
    """The median SM clock a running nvidia-smi saw, its first fifth left out."""
    watch.terminate()
    seen = [int(line) for line in watch.stdout.read().split() if line.isdigit()]
    return round(statistics.median(seen[len(seen) // 5:])) if seen else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--streams", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--tokens", type=int, default=512, help="of the measured answer")
    parser.add_argument("--runs", type=int, default=2, help="a count; the median is reported")
    args = parser.parse_args()
    turn = 0

    def run(streams: int, tokens: int) -> dict:
        nonlocal turn
        prompts = [prompt(turn + i) for i in range(streams)]
        turn += streams
        return beside(args.port, prompts, tokens)

    run(max(args.streams), 48)
    for streams in args.streams:
        run(streams, 32)  # the graph of this width
        watch = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=clocks.sm", "--format=csv,noheader,nounits", "-lms", "200"],
            stdout=subprocess.PIPE, text=True)
        cpu = CpuWatch()
        answers, waits = [], []
        for _ in range(args.runs):
            answers.append(run(streams, args.tokens))
            waits.append(cpu.look())
        clock = clock_mhz(watch)
        times = [answer["ms"] / answer["steps"] for answer in answers]
        steps = sum(answer["steps"] for answer in answers)
        drafted = sum(answer["drafted"] for answer in answers)
        accepted = sum(answer["accepted"] for answer in answers)
        print(json.dumps({
            "streams": streams,
            "ms": round(statistics.median(times), 3),
            "runs": [round(ms, 3) for ms in times],
            "tokens_a_step": round(sum(answer["tokens"] for answer in answers) / steps, 3),
            "acceptance": round(accepted / drafted, 4) if drafted else None,
            "plain": sum(answer["plain"] for answer in answers),
            "mhz": clock,
            "cpu_waits": waits,
            "busy": any(wait is not None and wait > BUSY_PERCENT for wait in waits),
        }), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
