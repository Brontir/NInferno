#!/usr/bin/env python3
"""Measure one server setting the way docs/performance/ does, against a running ninferno-serve
(or, with --engine llama.cpp, a llama.cpp server on the same GGUF file: a reference row).

    python3 tools/bench/perf_matrix.py --port 8080 [--jsonl rows.jsonl --model ORG/NAME ...]

Two workloads, both greedy, each after one untimed warm-up request
(docs/performance/methodology.md):

- long24k_fr2026_6p: six ~24K-token slices of the Federal Register text (September-October 2026,
  new to every model measured) in examples/cli/messages/long_niah_256k.json, each followed by a
  request to summarize it. Prefill = prompt tokens / wall time of a max_tokens=1
  request; decode = the same prompt with 512 tokens, streamed: the tokens after the first over the
  time from the first token to the last, so the prompt's cost (recomputed, or reused from a prefix
  cache) never enters it. The medians are reported, with min..max.
- short_chat_20req: twenty fixed short prompts with up to 512 tokens each, sent by C concurrent
  workers (worker k takes prompts k, k+C, ...); aggregate = all completion tokens / wave wall time.

With --jsonl, one row per metric is appended in the schema of docs/performance/data/bench.jsonl.
"""
import argparse
import datetime
import json
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HAYSTACK = ROOT / "examples/cli/messages/long_niah_256k.json"
QUESTION = "\n\nSummarize the text above in detail, section by section."
CHAT_PROMPTS = [
    "Explain the difference between optimistic and pessimistic locking, with a short code example in SQL.",
    "Write a Python function that merges two sorted lists into one sorted list without using sort().",
    "A train leaves at 14:35 travelling 84 km/h; another at 15:10 at 96 km/h same direction from 40 km "
    "behind. When does it catch up?",
    "Summarize the trade-offs between REST and gRPC for internal microservices.",
    "Write a bash one-liner that finds the 10 largest files under /var excluding symlinks.",
    "Explain why attention scales quadratically with sequence length and what KV caching changes.",
    "Draft a polite email declining a meeting proposal but offering two alternative slots.",
    "What are the main causes of TCP retransmission storms and how do you diagnose them?",
    "Write a TypeScript type for a recursive directory tree with files and folders.",
    "Give a recipe for a quick tomato-basil pasta for two, with gram amounts.",
    "Explain the CAP theorem with a concrete example of choosing two properties.",
    "Write a Python script that watches a log file and prints new ERROR lines with timestamps.",
    "How does CUDA warp divergence reduce throughput? Give one mitigation.",
    "Translate to French: 'The server room must stay below 22 degrees at all times.'",
    "What is the difference between a mutex and a semaphore? One paragraph.",
    "Write a SQL query returning the top 5 customers by revenue in the last 90 days.",
    "Explain MoE routing: what is top-k routing and why do experts specialize?",
    "Write a JavaScript debounce function with cancel() and immediate options.",
    "A disk shows 98% util but low throughput. What are likely causes and checks?",
    "Explain what speculative decoding is and when it does not help.",
]


def is_commit(text):
    """True for a git commit id (7 to 40 hex digits), not a release version such as 0.1.0."""
    return bool(text) and 7 <= len(text) <= 40 and all(c in "0123456789abcdef" for c in text.lower())


def decoded(usage, timings):
    """The completion tokens the server decoded: the usage without those it says it committed itself to
    close the thinking at its budget (timings.injected_n), which took no decode."""
    return (usage.get("completion_tokens") or 0) - int((timings or {}).get("injected_n") or 0)


class Server:
    def __init__(self, host, port, model_id=None, extra=None):
        self.base = f"http://{host}:{port}"
        with urllib.request.urlopen(self.base + "/v1/models", timeout=30) as r:
            models = json.load(r)["data"]
        model = next((m for m in models if m["id"] == model_id), None) if model_id else models[0]
        if model is None:
            raise SystemExit(f"--served-model {model_id}: the server lists {[m['id'] for m in models]}")
        self.model = model["id"]
        # Fields every request carries beside the protocol's (ignore_eos: a fixed output length).
        self.extra = dict(extra or {})
        # The decision fingerprint the server started with (absent on other engines).
        meta = model.get("meta") or {}
        self.fingerprint = {key: meta[key] for key in ("decision_fingerprint", "decision_manifest")
                            if key in meta}
        # The speculation the server started with ("plain" or a drafter and depth, how it was
        # selected and any fallback). A request can run another (a menu entry, a context or load
        # fallback, the watchdog), so the rows carry what their measured requests ran
        # (take_speculation); tools/spec_gate.py judges that.
        served = meta.get("speculation") or {}
        self.startup_speculation = {key: served[key] for key in ("config", "selection", "fallback")
                                    if key in served}
        self._speculation = {}
        self._speculation_lock = threading.Lock()

    def _tally(self, timings):
        # The speculation this request ran: NInferno reports it in the response's timings when the
        # request drafted (a request that ran plain reports none).
        config = ((timings or {}).get("speculation") or {}).get("config") or None
        with self._speculation_lock:
            self._speculation[config] = self._speculation.get(config, 0) + 1

    def chat(self, prompt, max_tokens, top_p=None, tally=True):
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens, "temperature": 0.0, "stream": False, **self.extra}
        if top_p is not None:
            body["top_p"] = top_p
        request = urllib.request.Request(self.base + "/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        start = time.time()
        with urllib.request.urlopen(request, timeout=3600) as r:
            out = json.load(r)
        elapsed = time.time() - start
        usage = out.get("usage") or {}
        if tally:
            self._tally(out.get("timings"))
        return usage.get("prompt_tokens", 0), decoded(usage, out.get("timings")), elapsed

    def chat_stream(self, prompt, max_tokens):
        """One streamed request: (completion tokens, seconds from the first generated token to the
        last). The decode rate is then (completion - 1) / that time, whatever the prompt cost: a
        server that recomputes the prompt (no prefix cache, or one turned off) and one that reuses
        it measure the same decode."""
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens, "temperature": 0.0, "stream": True,
                "stream_options": {"include_usage": True}, **self.extra}
        request = urllib.request.Request(self.base + "/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        first = last = None
        usage, timings = {}, None
        with urllib.request.urlopen(request, timeout=3600) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                event = json.loads(data)
                if "error" in event:
                    raise RuntimeError(f"stream failed: {event['error']}")
                usage = event.get("usage") or usage
                timings = event.get("timings") or timings
                for choice in event.get("choices") or []:
                    delta = choice.get("delta") or {}
                    now = time.time()
                    if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                        first = now if first is None else first
                        last = now
                    if choice.get("finish_reason") and first is not None:
                        # The end is the finishing event: a stop or EOS token that is counted but
                        # never shown, and text held back to the end, are decoded before it.
                        last = now
        # The token count comes from the server (usage, else llama-server style timings); a count of
        # stream chunks would be wrong under speculation, where one chunk carries several tokens.
        completion = decoded(usage, timings) or int((timings or {}).get("predicted_n") or 0)
        self._tally(timings)
        if completion < 2 or first is None or last <= first:
            raise RuntimeError(f"stream gave no decode to time ({completion} tokens)")
        return completion, last - first

    def take_speculation(self):
        """What the requests since the last call ran, as a row's `served_speculation`: `config` is
        the drafter and depth most of the drafting requests ran ("plain" when none drafted),
        `requests` counts each configuration, and the startup selection and fallback stay beside
        them. When no request reported its speculation (another engine, or a build from before
        the report), the startup report stands for all of them, as before; None without one."""
        with self._speculation_lock:
            counts, self._speculation = self._speculation, {}
        reported = {config: n for config, n in counts.items() if config is not None}
        if not reported:
            return dict(self.startup_speculation) or None
        # A build that reports drafting requests leaves the plain ones without a report.
        requests = dict(reported)
        if None in counts:
            requests["plain"] = requests.get("plain", 0) + counts[None]
        drafted = {config: n for config, n in requests.items() if config != "plain"}
        config = max(sorted(drafted), key=lambda c: drafted[c]) if drafted else "plain"
        out = {"config": config, "requests": dict(sorted(requests.items()))}
        out.update({key: self.startup_speculation[key] for key in ("selection", "fallback")
                    if key in self.startup_speculation})
        return out


def long_context(server, chars, prompts, out_tokens):
    user = json.loads(HAYSTACK.read_text(encoding="utf-8"))[-1]["content"]
    blob = user.split("<document>\n", 1)[1].split("\n</document>", 1)[0]
    server.chat("Say hello in one short sentence.", 16)  # warm-up
    server.take_speculation()
    prefill, decode, lengths, completions = [], [], [], []
    for i in range(prompts):
        offset = (i * 7919 * 13) % max(1, len(blob) - chars)
        prompt = blob[offset:offset + chars] + QUESTION
        prompt_tokens, _, first = server.chat(prompt, 1, tally=False)
        completion, seconds = server.chat_stream(prompt, out_tokens)
        prefill.append(prompt_tokens / first)
        decode.append((completion - 1) / seconds)
        lengths.append(prompt_tokens)
        completions.append(completion)
    # Every request's own counts, in prompt order: two engines saw the same input only when their
    # prompt counts agree, and did the same work only when their completion counts do.
    return {"prompt_len": int(statistics.median(lengths)),
            "tokens": {"prompt": lengths, "completion": completions},
            "prefill": (statistics.median(prefill), [min(prefill), max(prefill)]),
            "decode": (statistics.median(decode), [min(decode), max(decode)])}


# Appended to every chat prompt by --long-answers: an engine that cannot ignore its stop tokens (Ollama)
# then still writes the whole --out-tokens, so it does the same work as the engines that can.
LONG_ANSWER = " Answer in detail, in at least 1500 words."


def short_chat(server, concurrency, out_tokens, suffix=""):
    """(aggregate tok/s, each prompt's prompt and completion token counts in prompt order)."""
    server.chat("Say hello.", 16)  # warm-up
    server.take_speculation()
    done, lock = {}, threading.Lock()

    def worker(indices):
        for i in indices:
            prompt_tokens, completion, _ = server.chat(CHAT_PROMPTS[i] + suffix, out_tokens, top_p=1.0)
            with lock:
                done[i] = (prompt_tokens, completion)

    threads = [threading.Thread(target=worker, args=(range(k, len(CHAT_PROMPTS), concurrency),))
               for k in range(concurrency)]
    start = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    seconds = time.time() - start
    order = sorted(done)
    tokens = {"prompt": [done[i][0] for i in order], "completion": [done[i][1] for i in order]}
    return sum(tokens["completion"]) / seconds, tokens


def machine(device):
    query = "name,compute_cap,memory.total,power.limit,driver_version"
    line = subprocess.run(["nvidia-smi", f"--id={device}", f"--query-gpu={query}",
                           "--format=csv,noheader,nounits"], capture_output=True, text=True,
                          check=True).stdout.strip()
    name, cap, mem, power, driver = [x.strip() for x in line.split(",")]
    cuda = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
    cuda = cuda.split("CUDA Version:")[1].split()[0] if "CUDA Version:" in cuda else None
    return {"gpu_name": name, "sm": cap.replace(".", ""), "vram_gb": round(float(mem) / 1024, 1),
            "power_limit_w": float(power), "driver": driver, "cuda": cuda}


def kv_chosen(log):
    """The KV format NInferno runs, from its startup log: the capacity line ("capacity | KV 32,768 tokens,
    bf16, ...", every start), else the automatic choice's ("choice | KV bf16, activations fast, ...");
    None where the log holds neither."""
    try:
        text = log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    m = re.search(r"capacity \| KV [^|]*? tokens, ([^,\s|]+)", text) or re.search(r"choice \| KV ([^,\s]+),", text)
    return m.group(1) if m else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--chars", type=int, default=95940, help="characters per long prompt (~24K tokens)")
    ap.add_argument("--prompts", type=int, default=6, help="long prompts")
    ap.add_argument("--out-tokens", type=int, default=512)
    ap.add_argument("--concurrency", default="1,4,8",
                    help="comma list for the short chat wave; the published rows run each "
                         "value on its own server with --max-concurrency equal to it")
    ap.add_argument("--skip-long", action="store_true")
    ap.add_argument("--skip-chat", action="store_true")
    ap.add_argument("--ignore-eos", action="store_true",
                    help="send ignore_eos with every request, so each answer is --out-tokens long "
                         "whatever the model would stop at (the same work on every engine)")
    ap.add_argument("--long-answers", action="store_true",
                    help="ask every short chat for a long answer (prompt set short_chat_20req_long), so an "
                         "engine without ignore_eos also writes --out-tokens tokens")
    ap.add_argument("--served-model", help="the model id to request (default: the first one listed)")
    ap.add_argument("--extra-body", default="{}",
                    help="JSON object merged into every request body (an engine's own switches)")
    rows = ap.add_argument_group("bench.jsonl rows (with --jsonl)")
    rows.add_argument("--jsonl", type=Path, help="append one row per metric to this file")
    rows.add_argument("--model", help="the Hugging Face checkpoint the setting was converted from")
    rows.add_argument("--recipe", help="the exact source: repository and --quant label or recipe")
    rows.add_argument("--spec", default="none", help="none, mtp, dflash or dflash2")
    rows.add_argument("--draft-tokens", type=int)
    rows.add_argument("--kv", default="auto", help="the server's --kv-dtype")
    rows.add_argument("--server-log", type=Path,
                      help="the NInferno server's log: with --kv auto the rows record the KV format it "
                           "runs (kv_chosen, from its capacity or choice line)")
    rows.add_argument("--activations", default="fast", help="the server's --activations mode")
    rows.add_argument("--flags", default="", help="the server flags, as on the pair's page")
    rows.add_argument("--version", help="the NInferno release or public commit (with --engine, that engine's build)")
    rows.add_argument("--commit", help="the NInferno git commit the server was built from (default: "
                      "--version when it is a commit id); tools/spec_gate.py compares it with the "
                      "speculation-decision code")
    rows.add_argument("--engine", default="ninferno",
                      help="the server measured: ninferno, or another engine for a reference row "
                           "(llama.cpp, ik_llama.cpp, ollama, vllm, sglang, ninfer, ninfer-all, ...), "
                           "each with as many slots as the concurrency")
    rows.add_argument("--weights", help="the weights' identity: repository@revision, file and sha256 "
                                        "(rows compare only on the same weights)")
    rows.add_argument("--drafter", help="the drafter's identity and format when --spec drafts with one")
    rows.add_argument("--device", type=int, default=0, help="CUDA device for the machine record")
    rows.add_argument("--repeat-of", help="this run repeats an earlier one to measure the noise (its rows say so and "
                                          "do not replace the earlier rows)")
    args = ap.parse_args()
    if args.jsonl and not (args.model and args.recipe):
        ap.error("--jsonl needs --model and --recipe")

    extra = json.loads(args.extra_body)
    if args.ignore_eos:
        extra["ignore_eos"] = True
    server = Server(args.host, args.port, args.served_model, extra)
    results = []
    if not args.skip_long:
        r = long_context(server, args.chars, args.prompts, args.out_tokens)
        long_speculation = server.take_speculation()
        print(f"long24k_fr2026_6p prompt_tokens~{r['prompt_len']} prefill={r['prefill'][0]:.0f} "
              f"({r['prefill'][1][0]:.0f}..{r['prefill'][1][1]:.0f}) decode={r['decode'][0]:.2f} "
              f"({r['decode'][1][0]:.2f}..{r['decode'][1][1]:.2f})", flush=True)
        for metric in ("prefill", "decode"):
            results.append({"metric": metric, "prompt_len": r["prompt_len"], "prompt_set": "long24k_fr2026_6p",
                            "concurrency": 1, "repeats": args.prompts, "value": round(r[metric][0], 2),
                            "spread": [round(x, 2) for x in r[metric][1]], "tokens": r["tokens"],
                            "served_speculation": long_speculation})
    if not args.skip_chat:
        for c in (int(x) for x in args.concurrency.split(",")):
            value, tokens = short_chat(server, c, args.out_tokens, LONG_ANSWER if args.long_answers else "")
            chat_speculation = server.take_speculation()
            prompt_set = "short_chat_20req_long" if args.long_answers else "short_chat_20req"
            print(f"{prompt_set} C={c} aggregate={value:.1f} prompt_tokens={sum(tokens['prompt'])} "
                  f"completion_tokens={sum(tokens['completion'])}", flush=True)
            results.append({"metric": "decode_aggregate", "prompt_len": None,
                            "prompt_set": prompt_set, "concurrency": c, "repeats": 1,
                            "value": round(value, 2), "spread": None, "tokens": tokens,
                            "served_speculation": chat_speculation})
    if args.jsonl:
        common = {"machine": machine(args.device), "model": args.model, "recipe": args.recipe,
                  "spec": args.spec, "draft_tokens": args.draft_tokens, "kv": args.kv,
                  "activations": args.activations,
                  "sampling": "greedy", "warmup": 1, "unit": "tok/s", "flags": args.flags,
                  "out_tokens": args.out_tokens,
                  "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        if args.version:
            common["version"] = args.version
        chosen = kv_chosen(args.server_log) if args.kv == "auto" and args.server_log else None
        if chosen:
            common["kv_chosen"] = chosen
        if args.ignore_eos:
            common["ignore_eos"] = True
        for key in ("weights", "drafter", "repeat_of"):
            if getattr(args, key):
                common[key] = getattr(args, key)
        if json.loads(args.extra_body):
            common["extra_body"] = json.loads(args.extra_body)
        # The NInferno build only: another engine's --version is its own (llama.cpp's is hex too).
        commit = args.commit or (args.version if is_commit(args.version) else None)
        if commit and args.engine == "ninferno":
            common["commit"] = commit
        if args.engine != "ninferno":
            common["engine"] = args.engine
        common.update(server.fingerprint)
        with args.jsonl.open("a", encoding="utf-8") as f:
            for row in results:
                # A row carries its own requests' speculation; none from an engine reporting none.
                row = {k: v for k, v in row.items() if k != "served_speculation" or v}
                f.write(json.dumps({**common, **row}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
