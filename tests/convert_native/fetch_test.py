"""ninferno-convert --fetch against a local hub (fetch_server.py).

    python fetch_test.py NINFERNO_CONVERT [REPOSITORY]

Checks the Hugging Face flow (listing, 302 + X-Linked-Etag, cache layout and reuse, file
choice), parallel range transfers, resume from another downloader's prefix and from this
downloader's own progress record, stall abort and resume, a digest mismatch (nothing published),
an expired signed URL, a server without ranges, a rate limit waited out, gated repositories ($HF_TOKEN sent to the hub
only and never printed), GGUF quantization choice, ModelScope, plain URLs, a fetched GGUF
converted without --out, its tokenizer files taken from the base model it names, an unsupported
architecture refused from config.json before any weight moves, and $HF_HUB_OFFLINE.
"""

from __future__ import annotations

import json
import struct
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_server  # noqa: E402

MIB = 1 << 20


def blob(size, seed):
    return random.Random(seed).randbytes(size)


def main() -> int:
    native = Path(sys.argv[1]).resolve()
    # A branch's answer is asked of the hub every time here (these cases move branches between
    # runs); 2c keeps it as a start does by default.
    os.environ["NINFERNO_HUB_REVISION_TTL"] = "0"
    repository = Path(sys.argv[2] if len(sys.argv) > 2 else Path(__file__).resolve().parents[2])
    hub = fetch_server.Hub()
    weights = blob(20 * MIB + 12345, 1)
    mtp = blob(MIB + 77, 21)
    tokenizer = json.dumps({"model": {"vocab": {f"t{i}": i for i in range(8)}}, "added_tokens": []}).encode()
    hub.add_repo("org/tiny", {
        "config.json": b'{"architectures": ["Qwen3_5ForCausalLM"]}',
        "model.safetensors": weights,
        # A part the index names in its own file (Qwen3.5's MTP layers in RedHatAI checkpoints).
        "model_mtp.safetensors": mtp,
        "tokenizer.json": tokenizer,
        "tokenizer_config.json": b"{}",
        "README.md": b"# tiny",
        "original/consolidated.safetensors": blob(2 * MIB, 2),
        # Mistral repositories ship a second, Mistral-format copy of the weights at top level.
        "consolidated.safetensors": blob(2 * MIB, 9),
    }, xet_small=True)
    stall = blob(6 * MIB, 3)
    corrupt = blob(3 * MIB, 4)
    expire = blob(3 * MIB, 5)
    norange = blob(3 * MIB, 6)
    for name, data, behavior in (("org/stall", stall, {"stall_once"}), ("org/corrupt", corrupt, {"corrupt"}),
                                 ("org/expire", expire, {"expire_once"}), ("org/norange", norange, {"no_range"})):
        hub.add_repo(name, {"config.json": b"{}", "model.safetensors": data})
        hub.behavior[hub.sha(data)] = behavior
    hub.add_repo("org/gated", {"config.json": b"{}", "model.safetensors": blob(2 * MIB, 7)}, gated=True)
    unsupported = blob(4 * MIB, 40)
    hub.add_repo("org/unsupported", {"config.json": b'{"architectures": ["Lfm2ForCausalLM"]}',
                                     "model.safetensors": unsupported})
    shared = blob(8 * MIB, 60)
    hub.add_repo("org/shared", {"config.json": b"{}", "model.safetensors": shared})

    def tensors(**named):  # a safetensors file of BF16 tensors: name=bytes
        header, at = {}, 0
        for name, size in named.items():
            header[name] = {"dtype": "BF16", "shape": [size // 2], "data_offsets": [at, at + size]}
            at += size
        text = json.dumps(header).encode()
        return len(text).to_bytes(8, "little") + text + bytes(at)

    hub.add_repo("org/parts", {"config.json": b"{}", **{
        f"model-{i:05}-of-00010.safetensors": tensors(**{f"layers.{i}.weight": 2 * MIB + 2 * i}) for i in range(1, 11)}})
    hub.behavior[hub.sha(shared)] = {"slow"}
    dropped = blob(12 * MIB, 8)
    hub.add_repo("org/drop", {"config.json": b"{}", "model.safetensors": dropped})
    hub.behavior[hub.sha(dropped)] = {"drop_once"}
    hub.add_repo("org/busy", {"config.json": b"{}", "model.safetensors": blob(2 * MIB, 61)})
    hub.repos["org/busy"]["busy_once"] = True
    # A rate limit whose window outlasts the short retries (1, 2 and 4 s).
    hub.add_repo("org/limited", {"config.json": b"{}", "model.safetensors": blob(2 * MIB, 62)})
    hub.repos["org/limited"]["rate_limit_window"] = 9
    ggufs = {name: blob(1536 + i, 10 + i) for i, name in enumerate(
        ["m-Q4_K_M.gguf", "m-Q8_0.gguf", "m-UD-Q4_K_XL.gguf", "mmproj-F16.gguf",
         "m-Q6_K-00001-of-00002.gguf", "m-Q6_K-00002-of-00002.gguf", "m-MTP-ONLY-Q8_0.gguf",
         "mtp-m-Q4_0.gguf"])}
    hub.add_repo("org/gguf", ggufs)
    hub.add_repo("org/gguf-twice", {"m-Q8_0.gguf": blob(1600, 30), "mtp-m-Q4_0.gguf": blob(1601, 31),
                                     "old/mtp-m-Q4_0.gguf": blob(1602, 32)})
    # Two builds without their second part, which is one of the n-gram tables kept beside them.
    ngram = {"m-Q4_K_M-00001-of-00002.gguf": blob(1700, 33), "m-Q6_K-00001-of-00002.gguf": blob(1701, 34),
             "ngram/m-ngram-BF16.gguf": blob(1900, 35), "ngram/m-ngram-Q8_0.gguf": blob(1800, 36)}
    hub.add_repo("org/gguf-ngram", ngram)
    ggufhead = {"m-Q4_K_M.gguf": blob(3 * MIB + 5, 50), "m-Q8_0.gguf": blob(2 * MIB, 51)}
    hub.add_repo("org/ggufhead", ggufhead)
    hub.repos["org/ggufhead"]["no_sizes"] = True
    # A split model whose output.weight lies in its second part (each part's header lists its own
    # tensors), part 0 holding the token embedding: the head is read from part 2, never the
    # embedding of an untied model.
    def tensor_info(name, ne, ggml_type):
        raw = name.encode()
        return (struct.pack("<Q", len(raw)) + raw + struct.pack("<I", len(ne)) +
                b"".join(struct.pack("<Q", n) for n in ne) + struct.pack("<IQ", ggml_type, 0))
    def with_info(data, at, info):
        return data[:at] + info + data[at + len(info):]
    ggufsplit = {
        "m-Q4_K_M-00001-of-00002.gguf": with_info(blob(2 * MIB, 53), 600 * 1024,
                                                  tensor_info("token_embd.weight", [256, 1024], 8)),
        "m-Q4_K_M-00002-of-00002.gguf": with_info(blob(2 * MIB, 54), 4096,
                                                  tensor_info("output.weight", [256, 1024], 14)),
    }
    hub.add_repo("org/ggufsplit", ggufsplit)
    # A model without its MTP block beside the block's own file (#1588), by architecture.
    def gguf_metadata(architecture, **counts):
        def key(name):
            return struct.pack("<Q", len(name)) + name.encode()
        value = architecture.encode()
        return (b"GGUF" + struct.pack("<IQQ", 3, 0, 1 + len(counts)) + key("general.architecture") +
                struct.pack("<IQ", 8, len(value)) + value +
                b"".join(key(f"{architecture}.{name}") + struct.pack("<II", 4, n) for name, n in counts.items()))
    for architecture in ("qwen35", "nemochonk"):
        hub.add_repo(f"org/beside-{architecture}", {
            "m-Q8_0.gguf": gguf_metadata(architecture, block_count=4),
            "mtp-m-Q8_0.gguf": gguf_metadata(architecture, block_count=5, nextn_predict_layers=1)})
    # A split model tying its head: no part names output.weight, part 0 holds the token table,
    # its later part a whole GGUF header (one F32 norm) the 1 MiB window holds.
    def gguf_part(size):
        header = b"GGUF" + struct.pack("<IQQ", 3, 1, 0) + tensor_info("blk.0.attn_norm.weight", [256], 0)
        header += bytes(-len(header) % 32)
        return header + bytes(size - len(header))
    ggufsplittied = {
        "m-Q4_K_M-00001-of-00002.gguf": with_info(blob(2 * MIB, 55), 600 * 1024,
                                                  tensor_info("token_embd.weight", [256, 1024], 14)),
        "m-Q4_K_M-00002-of-00002.gguf": gguf_part(2 * MIB),
    }
    hub.add_repo("org/ggufsplittied", ggufsplittied)
    # The same whose later part's table the window does not hold whole (no GGUF header there):
    # it may name output.weight past the window, so no tie (Opus on #202).
    hub.add_repo("org/ggufsplitpartial", {
        "m-Q4_K_M-00001-of-00002.gguf": ggufsplittied["m-Q4_K_M-00001-of-00002.gguf"],
        "m-Q4_K_M-00002-of-00002.gguf": blob(2 * MIB, 56),
    })
    # A CDN that ignores ranges (a 200 for any Range): a window's read drops the leading bytes.
    ggufnorange = {"m-Q4_K_M.gguf": blob(3 * MIB, 52)}
    hub.add_repo("org/ggufnorange", ggufnorange)
    hub.behavior[hub.sha(ggufnorange["m-Q4_K_M.gguf"])] = {"no_range"}
    # The quantizations of one model: a header of 0.9 MB each, nearly all of it the tokenizer they
    # share (Q8_0's is another: a token longer).
    def gguf_model(label, tensor="blk.0.attn_norm.weight", longer=""):
        def string(text):
            return struct.pack("<Q", len(text.encode())) + text.encode()
        def pair(key, kind, value):
            return string(key) + struct.pack("<I", kind) + value
        tokens = [f"token {i}" for i in range(40000)]
        tokens[7] += longer
        pairs = [pair("general.architecture", 8, string("qwen35")),
                 pair("general.name", 8, string("model " + label * 5)),
                 pair("tokenizer.ggml.tokens", 9,
                      struct.pack("<IQ", 8, len(tokens)) + b"".join(map(string, tokens))),
                 pair("tokenizer.ggml.token_type", 9,
                      struct.pack("<IQ", 5, len(tokens)) + struct.pack(f"<{len(tokens)}i", *range(len(tokens)))),
                 pair("quantize.label", 8, string(label))]
        header = b"GGUF" + struct.pack("<IQQ", 3, 1, len(pairs)) + b"".join(pairs) + tensor_info(tensor, [MIB // 2], 0)
        header += bytes(-len(header) % 32)
        return {"tokens": tokens, "tensors": [[tensor, 0]], "keys": len(pairs), "header": len(header),
                "data": header + blob(2 * MIB, 70 + len(label))}
    ggufmodels = {"Q2_K": gguf_model("Q2_K"), "Q4_K_M": gguf_model("Q4_K_M", tensor="blk.0.ffn_norm.weight"),
                  "UD-Q6_K_XL": gguf_model("UD-Q6_K_XL"), "Q8_0": gguf_model("Q8_0", longer=" longer")}
    for repo in ("org/ggufmodels", "org/ggufmodelsnorange"):
        hub.add_repo(repo, {"config.json": b'{"model_type": "qwen3_5"}',
                            **{f"m-{label}.gguf": m["data"] for label, m in ggufmodels.items()}})
    # Models without the MTP block and the sidecar that holds it (unsloth's MTP/mtp-*.gguf), beside
    # one that keeps its own block and one of an architecture whose block is a drafter's file.
    def gguf_blocks(arch, blocks, mtp, tensors):
        def string(text):
            return struct.pack("<Q", len(text)) + text.encode()
        def number(key, value):
            return string(f"{arch}.{key}") + struct.pack("<II", 4, value)
        pairs = [string("general.architecture") + struct.pack("<I", 8) + string(arch),
                 number("block_count", blocks), number("embedding_length", 64),
                 number("nextn_predict_layers", mtp)]
        header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(pairs)) + b"".join(pairs)
        for i, name in enumerate(tensors):  # F32 [64]: 256 bytes each
            header += (struct.pack("<Q", len(name)) + name.encode() +
                       struct.pack("<IQIQ", 1, 64, 0, 256 * i))
        return header + bytes(-len(header) % 32) + bytes(256 * len(tensors))
    trunk = ["token_embd.weight", "blk.0.attn_norm.weight"]
    mtp_block = ["token_embd.weight", "blk.1.attn_norm.weight", "blk.1.nextn.enorm.weight"]
    hub.add_repo("org/sidecar", {
        "m-Q2_K.gguf": gguf_blocks("qwen35", 1, 0, trunk),
        "m-Q8_0.gguf": gguf_blocks("qwen35", 2, 1, trunk + mtp_block[1:]),
        "MTP/mtp-m-Q8_0.gguf": gguf_blocks("qwen35", 2, 1, mtp_block)})
    hub.add_repo("org/sidecar-drafter", {
        "m-Q2_K.gguf": gguf_blocks("nemotron_h_moe", 1, 0, trunk),
        "mtp-m-Q8_0.gguf": gguf_blocks("nemotron_h_moe", 2, 1, mtp_block)})
    # A split model, its last part a table of its own (Qwen4's n-gram table).
    hub.add_repo("org/split", {
        "m-Q2_K-00001-of-00002.gguf": gguf_blocks("qwen35", 2, 1, trunk + mtp_block[1:]),
        "m-Q2_K-00002-of-00002.gguf": gguf_blocks("qwen35", 2, 1, ["per_layer_token_embd.weight"])})
    # A small vision projector without a quantization in its name, beside a model.
    hub.add_repo("org/smallproj", {"m-Q4_0.gguf": blob(MIB, 52), "mmproj-model.gguf": blob(MIB, 53)})
    # File roles by name: a model named iMatrix in the middle and one named DFlash2 are models; an
    # importance matrix is skipped; a drafter beside the model is a drafter.
    hub.add_repo("org/roles", {"M-iMatrix-NVFP4-MTP.gguf": blob(MIB, 54), "M-DFlash2-Q5_K_M.gguf": blob(MIB, 55),
                               "imatrix.gguf": blob(MIB, 56), "dflash-M-Q4_K_M.gguf": blob(MIB, 57),
                               "M-Q4_K_M.gguf": blob(MIB, 58)})
    hub.repos["files"] = {"files": {"plain.bin": blob(5 * MIB, 20)}, "lfs": set(), "commit": "", "gated": False}

    server, base = fetch_server.start(hub)
    errors = []
    with tempfile.TemporaryDirectory(prefix="ninferno-fetch-") as tmp:
        work = Path(tmp)

        def stats():
            return json.loads(urllib.request.urlopen(base + "/stats").read())

        def reset():
            urllib.request.urlopen(base + "/reset").read()

        def fetch(spec, *extra, cache="cache", env=None, check=True):
            environment = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
            environment.update({"HF_ENDPOINT": base, "MODELSCOPE_ENDPOINT": base, **(env or {})})
            command = [str(native), "--fetch", spec, "--fetch-only", "--cache", str(work / cache),
                       "--chunk-bytes", str(MIB), *extra]
            result = subprocess.run(command, cwd=repository, capture_output=True, text=True, env=environment)
            if check and result.returncode:
                errors.append(f"{spec} {extra}: failed\n{result.stderr[-2000:]}")
            return result

        def case(name, ok):
            print(f"{name}: {'ok' if ok else 'FAILED'}", flush=True)
            if not ok:
                errors.append(name)

        repo_dir = work / "cache" / "models--org--tiny"
        snapshot = repo_dir / "snapshots" / "c0ffee0123456789abcdef0123456789abcdef01"

        # 1. Listing, file choice, parallel ranges, digests, cache layout.
        reset()
        result = fetch("org/tiny", "--streams", "4")
        chosen = sorted(p.name for p in snapshot.iterdir()) if snapshot.exists() else []
        sha = hub.sha(weights)
        case("layout and choice",
             chosen == ["config.json", "model.safetensors", "model_mtp.safetensors", "tokenizer.json",
                        "tokenizer_config.json"]
             and (snapshot / "model_mtp.safetensors").read_bytes() == mtp
             and (snapshot / "model.safetensors").is_symlink()
             and (snapshot / "model.safetensors").read_bytes() == weights
             and (repo_dir / "blobs" / sha).exists()
             and (repo_dir / "refs" / "main").read_text(encoding="utf-8") == "c0ffee0123456789abcdef0123456789abcdef01"
             and "verified" in result.stdout)
        ranges = [r for r in stats()["requests"] if r[0].startswith("/cdn/")]
        case("parallel ranges", len(ranges) >= 21 and all(r[1] and r[1].startswith("bytes=") for r in ranges))

        # 2. Reuse: nothing transferred again.
        reset()
        fetch("org/tiny")
        case("reuse", not any(r[0].startswith("/cdn/") for r in stats()["requests"]))

        # 2c. A branch's answer (its commit and files) is kept beside the hub cache and reused for
        # a day without asking the hub. An older one is asked again with 3 s to answer: a hub that
        # does not answer in time leaves the kept answer standing, said in one line; one that
        # answers renews it. The file keeps no token.
        kept_env = {"NINFERNO_HUB_REVISION_TTL": ""}  # the default: a day
        revisions = work / "cache-rev" / ".ninferno-revisions"

        def listings():
            return [r for r in stats()["requests"] if r[0].startswith("/api/models/org/tiny/")]

        reset()
        first = fetch("org/tiny", cache="cache-rev", env=kept_env)
        first_listings = len(listings())
        kept = sorted(revisions.glob("*.json")) if revisions.exists() else []
        kept_files = [f for f in kept if not f.name.startswith("card-")]
        kept_cards = [f for f in kept if f.name.startswith("card-")]
        reset()
        second = fetch("org/tiny", cache="cache-rev", env=kept_env)
        case("revision answer kept a day",
             first.returncode == 0 and second.returncode == 0 and first_listings >= 1
             and len(kept_files) == 1 and not listings())
        if kept_files:
            document = json.loads(kept_files[0].read_text(encoding="utf-8"))
            case("revision answer as listed",
                 document.get("commit") == "c0ffee0123456789abcdef0123456789abcdef01"
                 and document.get("revision") == "main"
                 and {f["path"] for f in document.get("files", [])} >= {"config.json", "model.safetensors"}
                 and fetch_server.TOKEN not in kept_files[0].read_text(encoding="utf-8"))
            document["fetched_at"] -= 2 * 86400
            kept_files[0].write_text(json.dumps(document), encoding="utf-8")
            for card in kept_cards:  # the model card read before a download, kept the same way
                aged = json.loads(card.read_text(encoding="utf-8"))
                aged["fetched_at"] -= 2 * 86400
                card.write_text(json.dumps(aged), encoding="utf-8")
            hub.repos["org/tiny"]["slow_listing"] = 20
            started = time.monotonic()
            slow = fetch("org/tiny", cache="cache-rev", env=kept_env, check=False)
            took = time.monotonic() - started
            hub.repos["org/tiny"]["slow_listing"] = 0
            said = slow.stdout + slow.stderr
            case("a slow hub leaves the kept answer",
                 slow.returncode == 0 and took < 15 and "no answer in 3 s" in said
                 and "c0ffee012345" in said)
            # Fallen back once: the next start does not wait again for an hour.
            hub.repos["org/tiny"]["slow_listing"] = 20
            reset()
            started = time.monotonic()
            calm = fetch("org/tiny", cache="cache-rev", env=kept_env, check=False)
            took = time.monotonic() - started
            hub.repos["org/tiny"]["slow_listing"] = 0
            marked = json.loads(kept_files[0].read_text(encoding="utf-8"))
            case("after a fallback the next start does not wait",
                 calm.returncode == 0 and took < 2.5 and not listings()
                 and marked.get("retry_at", 0) > time.time())
            # The hour gone: asked again, and the answer renewed.
            marked["retry_at"] = 0
            kept_files[0].write_text(json.dumps(marked), encoding="utf-8")
            reset()
            renewed = fetch("org/tiny", cache="cache-rev", env=kept_env)
            after = json.loads(kept_files[0].read_text(encoding="utf-8"))
            case("an old answer asked again",
                 renewed.returncode == 0 and len(listings()) >= 1
                 and after.get("fetched_at", 0) > document["fetched_at"]
                 and after.get("retry_at", 1) == 0)
        # A commit's listing never changes: kept for good, so a second start naming it asks nothing.
        pinned_spec = "org/tiny@c0ffee0123456789abcdef0123456789abcdef01"
        reset()
        fetch(pinned_spec, cache="cache-rev", env=kept_env)
        reset()
        again_pinned = fetch(pinned_spec, cache="cache-rev", env=kept_env)
        case("a commit's listing kept for good", again_pinned.returncode == 0 and not listings())
        # A moved branch: a plain lookup takes the kept answer; a fresh one (--refetch, the local
        # page's check) asks the hub, and keeps what it says.
        if len(sys.argv) > 3:
            probe = Path(sys.argv[3]).resolve()
            probe_env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
            probe_env.update({"HF_ENDPOINT": base, **kept_env})

            def commit_of(mode):
                run = subprocess.run([str(probe), "org/tiny", mode, "0", str(work / "cache-rev")],
                                     capture_output=True, text=True, env=probe_env)
                return run.stdout.strip() if run.returncode == 0 else "error: " + run.stderr

            moved = "f" * 40
            hub.repos["org/tiny"]["history"] = {"c0ffee0123456789abcdef0123456789abcdef01"}
            hub.repos["org/tiny"]["commit"] = moved
            reset()
            plain = commit_of("--commit")
            plain_asked = len(listings())
            fresh = commit_of("--commit-fresh")
            fresh_asked = len(listings())
            after_fresh = commit_of("--commit")
            hub.repos["org/tiny"]["commit"] = "c0ffee0123456789abcdef0123456789abcdef01"
            case("a fresh lookup asks past the kept answer",
                 plain == "c0ffee0123456789abcdef0123456789abcdef01" and plain_asked == 0
                 and fresh == moved and fresh_asked == 1 and after_fresh == moved)

        # 2a. A hub that answers 503 once per file is asked again.
        case("busy hub retried", fetch("org/busy", check=False).returncode == 0)

        # 2a'. A rate-limited hub (429) is asked again when the window it names resets.
        started = time.monotonic()
        limited = fetch("org/limited", check=False)
        case("rate limit waited out",
             limited.returncode == 0 and time.monotonic() - started >= 9)

        # 2b. Two processes fetching one repository into one cache at once take turns on the
        # file's lock: both succeed and the blob is transferred once.
        reset()
        environment = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
        environment.update({"HF_ENDPOINT": base, "MODELSCOPE_ENDPOINT": base})
        both = [subprocess.Popen([str(native), "--fetch", "org/shared", "--fetch-only", "--cache",
                                  str(work / "cache-shared"), "--chunk-bytes", str(MIB), "--streams", "2"],
                                 cwd=repository, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                 env=environment) for _ in range(2)]
        outputs = [p.communicate(timeout=300) for p in both]
        shared_blob = work / "cache-shared" / "models--org--shared" / "blobs" / hub.sha(shared)
        served = stats().get("served", {}).get(hub.sha(shared), 0)
        # One of them waited on the other's lock (the transfer is slow enough that they overlap),
        # under huggingface_hub's lock path, so Python downloaders are excluded as well.
        waited = any("another process is fetching it; waiting" in o[1] + o[0] for o in outputs)
        hf_lock = work / "cache-shared" / ".locks" / "models--org--shared" / (hub.sha(shared) + ".lock")
        case("two processes, one cache",
             all(p.returncode == 0 for p in both) and shared_blob.exists()
             and shared_blob.read_bytes() == shared and served <= len(shared) + MIB
             and waited and hf_lock.exists())
        if not all(p.returncode == 0 for p in both):
            errors.append("concurrent fetch: " + " | ".join(o[1][-500:] for o in outputs))

        # 3. Resume from another downloader's prefix (a single-stream .incomplete).
        (repo_dir / "blobs" / sha).unlink()
        (snapshot / "model.safetensors").unlink()
        (repo_dir / "blobs" / (sha + ".incomplete")).write_bytes(weights[: 7 * MIB])
        reset()
        result = fetch("org/tiny", "--streams", "2")
        served = stats()["served"].get(sha, 0)
        case("resume from a prefix",
             (snapshot / "model.safetensors").read_bytes() == weights
             and served == len(weights) - 7 * MIB and "resuming" in result.stdout)

        # 3b. Resume from this downloader's own record: a dropped connection with no retries
        # fails the run, which leaves the partial file and its per-chunk progress; the next run
        # transfers only what is missing.
        drop_sha = hub.sha(dropped)
        first = fetch("org/drop", "--streams", "1", "--retries", "0", "--chunk-bytes", str(3 * MIB),
                      check=False)
        blobs = work / "cache" / "models--org--drop" / "blobs"
        left = (blobs / (drop_sha + ".incomplete.progress")).exists()
        reset()
        second = fetch("org/drop", "--streams", "2", "--chunk-bytes", str(3 * MIB))
        served = stats()["served"].get(drop_sha, 0)
        case("resume from the progress record",
             first.returncode != 0 and left and second.returncode == 0
             and (blobs / drop_sha).read_bytes() == dropped and 0 < served <= len(dropped) - MIB)

        # 4. Stall: one stream stops sending; it is aborted by the speed floor and resumed.
        reset()
        begin = time.monotonic()
        result = fetch("org/stall", "--streams", "2", "--stall-seconds", "2", "--min-speed", "100000",
                       "--chunk-bytes", str(3 * MIB))
        stalled = work / "cache" / "models--org--stall" / "snapshots" / "c0ffee0123456789abcdef0123456789abcdef01"
        case("stall abort and resume",
             (stalled / "model.safetensors").exists() and (stalled / "model.safetensors").read_bytes() == stall
             and "interrupted" in result.stdout and time.monotonic() - begin < 25)

        # 5. A digest mismatch publishes nothing.
        result = fetch("org/corrupt", check=False)
        corrupt_dir = work / "cache" / "models--org--corrupt"
        case("sha256 mismatch",
             result.returncode != 0 and "sha256 mismatch" in result.stderr
             and not (corrupt_dir / "blobs" / hub.sha(corrupt)).exists()
             and not (corrupt_dir / "blobs" / (hub.sha(corrupt) + ".incomplete")).exists())

        # 6. An expired signed URL is resolved again.
        result = fetch("org/expire", "--streams", "1")
        case("expired URL renewed", result.returncode == 0 and "renewed" in result.stdout)

        # 7. A server without ranges: one stream.
        result = fetch("org/norange", "--streams", "4")
        norange_file = work / "cache" / "models--org--norange" / "snapshots" / "c0ffee0123456789abcdef0123456789abcdef01" / "model.safetensors"
        case("no ranges", result.returncode == 0 and norange_file.exists() and norange_file.read_bytes() == norange)

        # 8. Gated: refused without a token; with one, the hub gets it, the CDN never, logs never.
        result = fetch("org/gated", check=False)
        refused = result.returncode != 0 and "HF_TOKEN" in result.stderr
        reset()
        result = fetch("org/gated", env={"HF_TOKEN": fetch_server.TOKEN})
        requests = stats()["requests"]
        case("gated repository",
             refused and result.returncode == 0
             and fetch_server.TOKEN not in result.stdout + result.stderr
             and not any(r[0] == "CREDENTIALS SENT TO CDN" for r in requests)
             and any(r[2] for r in requests if r[0].startswith("/api/")))

        # 9. GGUF choice: preference (Q8_0), a named quantization with its split parts, ambiguity,
        # a width.
        # An MTP-only sidecar (m-MTP-ONLY-Q8_0.gguf, first by name among the Q8_0 files) is never
        # the model.
        gguf_snapshot = work / "cache" / "models--org--gguf" / "snapshots" / "c0ffee0123456789abcdef0123456789abcdef01"
        fetch("org/gguf")
        default_pick = sorted(p.name for p in gguf_snapshot.iterdir())
        fetch("org/gguf", "--quant", "q6_k", cache="cache-q6")
        q6 = sorted(p.name for p in (work / "cache-q6" / "models--org--gguf" / "snapshots" /
                                      "c0ffee0123456789abcdef0123456789abcdef01").iterdir())
        fetch("org/gguf", "--quant", "Q8_0", cache="cache-q8")
        q8 = sorted(p.name for p in (work / "cache-q8" / "models--org--gguf" / "snapshots" /
                                      "c0ffee0123456789abcdef0123456789abcdef01").iterdir())
        ambiguous = fetch("org/gguf", "--quant", "Q4_K", cache="cache-q4", check=False)
        # A sidecar named whole (a drafter's "gguf" in the registry: mtp-<model>-Q4_0) is that file.
        fetch("org/gguf", "--quant", "mtp-m-Q4_0", cache="cache-mtp")
        sidecar = sorted(p.name for p in (work / "cache-mtp" / "models--org--gguf" / "snapshots" /
                                          "c0ffee0123456789abcdef0123456789abcdef01").iterdir())
        # A projector named whole is still not a model (it comes with the model, as its projector).
        projector = fetch("org/gguf", "--quant", "mmproj-F16", cache="cache-mmproj", check=False)
        # The same sidecar name in two directories is ambiguous, not the first listed.
        twice = fetch("org/gguf-twice", "--quant", "mtp-m-Q4_0", cache="cache-twice", check=False)
        # A width: the largest model of that many bits (UD-Q4_K_XL over Q4_K_M), never the
        # MTP-only sidecar (8-bit and larger than Q8_0).
        picked = {}
        for width in ("4bit", "8-bit"):
            fetch("org/gguf", "--quant", width, cache=f"cache-{width}")
            picked[width] = sorted(p.name for p in (work / f"cache-{width}" / "models--org--gguf" / "snapshots" /
                                                     "c0ffee0123456789abcdef0123456789abcdef01").iterdir())
        # A build's missing second part is the smaller table, under the part's own name; the other
        # build takes the one that is there, and both start again without the hub.
        shared = work / "cache-ngram" / "models--org--gguf-ngram"
        fetch("org/gguf-ngram", "--quant", "Q6_K", cache="cache-ngram")
        fetch("org/gguf-ngram", "--quant", "Q4_K_M", cache="cache-ngram")
        offline = fetch("org/gguf-ngram", "--quant", "Q4_K_M", cache="cache-ngram", check=False,
                        env={"HF_HUB_OFFLINE": "1"})
        snapshot = next((shared / "snapshots").iterdir())
        table = ngram["ngram/m-ngram-Q8_0.gguf"]
        case("gguf shared n-gram table",
             sorted(p.name for p in snapshot.rglob("*.gguf")) ==
             ["m-Q4_K_M-00001-of-00002.gguf", "m-Q4_K_M-00002-of-00002.gguf",
              "m-Q6_K-00001-of-00002.gguf", "m-Q6_K-00002-of-00002.gguf"]
             and (snapshot / "m-Q6_K-00002-of-00002.gguf").read_bytes() == table
             and (snapshot / "m-Q4_K_M-00002-of-00002.gguf").read_bytes() == table
             and len(list((shared / "blobs").iterdir())) == 3 and offline.returncode == 0)
        case("gguf quantization choice",
             default_pick == ["m-Q8_0.gguf"]
             and q6 == ["m-Q6_K-00001-of-00002.gguf", "m-Q6_K-00002-of-00002.gguf"]
             and q8 == ["m-Q8_0.gguf"]
             and sidecar == ["mtp-m-Q4_0.gguf"] and projector.returncode != 0
             and twice.returncode != 0 and "old/mtp-m-Q4_0.gguf" in twice.stderr
             and picked == {"4bit": ["m-UD-Q4_K_XL.gguf"], "8-bit": ["m-Q8_0.gguf"]}
             and ambiguous.returncode != 0 and "m-UD-Q4_K_XL.gguf" in ambiguous.stderr
             and "MTP-ONLY" not in ambiguous.stderr)

        # 9b. The MTP block's own file comes with a model that lacks the block, unless the converter
        # does not read that architecture's (Mistral 5 Nano, #1608: 3.5 GB for nothing).
        beside = {}
        for architecture in ("qwen35", "nemochonk"):
            fetch(f"org/beside-{architecture}", cache=f"cache-{architecture}")
            beside[architecture] = sorted(
                p.name for p in (work / f"cache-{architecture}" / f"models--org--beside-{architecture}" /
                                 "snapshots" / "c0ffee0123456789abcdef0123456789abcdef01").iterdir())
        case("the MTP block's file beside a model without the block",
             beside == {"qwen35": ["m-Q8_0.gguf", "mtp-m-Q8_0.gguf"], "nemochonk": ["m-Q8_0.gguf"]})

        # 10. ModelScope.
        result = fetch("org/tiny", "--hub", "modelscope", "--streams", "3", cache="cache-ms")
        ms = work / "cache-ms" / "modelscope" / "models--org--tiny" / "snapshots" / "master" / "model.safetensors"
        case("modelscope", result.returncode == 0 and ms.exists() and ms.read_bytes() == weights)
        # Pinned to a commit: ModelScope lists each file's own last revision, not the resolved
        # commit, so the pin is not checked against it (Hugging Face resolves it, and is checked).
        pinned = "0123456789abcdef0123456789abcdef01234567"
        hub.repos["org/tiny"]["file_revision"] = "f" * 40
        result = fetch(f"org/tiny@{pinned}", "--hub", "modelscope", cache="cache-ms-pinned", check=False)
        hub.repos["org/tiny"].pop("file_revision")
        case("modelscope pinned commit", result.returncode == 0)
        result = fetch(f"org/tiny@{pinned}", cache="cache-hf-pinned", check=False)
        case("hugging face pinned commit checked", result.returncode != 0 and "resolved the pinned commit" in result.stderr)

        # A GGUF file's first bytes (fetch_head_probe) from a hub that does not say how large the
        # file is: the size from the answer's Content-Range; a file shorter than asked for, whole.
        if len(sys.argv) > 3:
            probe = Path(sys.argv[3]).resolve()

            def head(quant, count, repo="org/ggufhead", begin=None, cache="cache-head"):
                environment = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
                environment["HF_ENDPOINT"] = base
                result = subprocess.run([str(probe), repo, quant, str(count), str(work / cache)]
                                        + ([str(begin)] if begin is not None else []),
                                        capture_output=True, text=True, env=environment)
                return json.loads(result.stdout) if result.returncode == 0 else {"error": result.stderr}

            reset()
            first = head("Q4_K_M", MIB)
            ranges = [r[1] for r in stats()["requests"] if r[0].startswith("/cdn/")]
            case("gguf head", first.get("path") == "m-Q4_K_M.gguf" and first.get("size") == len(ggufhead["m-Q4_K_M.gguf"])
                 and first.get("bytes") == MIB and ranges == [f"bytes=0-{MIB - 1}"])
            whole = head("Q8_0", 8 * MIB)
            case("gguf head of a short file", whole.get("size") == 2 * MIB and whole.get("bytes") == 2 * MIB)
            # A read the connection ends inside is asked again (a hub's CDN closes one on which many
            # reads were stopped early).
            sha = hub.sha(ggufhead["m-Q4_K_M.gguf"])
            hub.behavior[sha] = {"cut_once"}
            reset()
            again = head("Q4_K_M", MIB, cache="cache-head-cut")
            hub.behavior.pop(sha)
            ranges = [r[1] for r in stats()["requests"] if r[0].startswith("/cdn/")]
            case("gguf head cut short: asked again", again.get("first") == first.get("first") and
                 again.get("bytes") == MIB and ranges == [f"bytes=0-{MIB - 1}"] * 2)
            # A window from an offset (gguf_quants_head_bytes): the slice asked for, also from a CDN
            # that ignores the range and answers 200 with the whole file (Codex on #170).
            data = ggufhead["m-Q4_K_M.gguf"]
            window = head("Q4_K_M", MIB, begin=MIB + 3)
            case("gguf window", window.get("bytes") == MIB and window.get("first") == data[MIB + 3:MIB + 11].hex())
            # A split model's head from its later part (Q6_K: 210 bytes a 256-value block), not
            # the Q8_0 embedding in part 0; a tied model's, the embedding.
            def heads(shape, repo="org/ggufsplit", cache=None):
                environment = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
                environment["HF_ENDPOINT"] = base
                cache = cache or f"cache-{repo.split('/')[1].split('@')[0]}-{shape.replace(':', '-')}"
                result = subprocess.run([str(probe), repo, "--heads=Q4_K_M", str(600 * 1024),
                                         str(work / cache), shape],
                                        capture_output=True, text=True, env=environment)
                return json.loads(result.stdout) if result.returncode == 0 else {"error": result.stderr}
            case("split gguf head from its later part", heads("256:1024") == {"Q4_K_M": 210 * 1024})
            case("split gguf tied head: the embedding", heads("256:1024:tied")
                 == {"Q4_K_M": 8 * 34 * 1024, "Q4_K_M#tied": True})
            # Kept per commit: a head read as tied (a sibling of a tied model) stays tied when a
            # later read (an explicit --quant) is not told so (Codex on #202).
            pinned = "org/ggufsplit@c0ffee0123456789abcdef0123456789abcdef01"
            first = heads("256:1024:tied", pinned, cache="cache-pinned")
            again = heads("256:1024", pinned, cache="cache-pinned")
            case("a cached tied head stays tied", first == again == {"Q4_K_M": 8 * 34 * 1024, "Q4_K_M#tied": True})
            # Not told it ties (part 0 cannot say): every part read, no output.weight, the token
            # table is the head (Codex on #199).
            case("split gguf found tied", heads("256:1024", "org/ggufsplittied")
                 == {"Q4_K_M": 210 * 1024, "Q4_K_M#tied": True})
            case("a later part not read whole: no tie", heads("256:1024", "org/ggufsplitpartial")
                 == {"Q4_K_M": 0})
            data = ggufnorange["m-Q4_K_M.gguf"]
            window = head("Q4_K_M", MIB, repo="org/ggufnorange", begin=MIB + 3)
            case("gguf window from a server without ranges",
                 window.get("bytes") == MIB and window.get("first") == data[MIB + 3:MIB + 11].hex())
            # --include matching two standalone GGUFs: the model conversion opens (the first) is one
            # part, not a split of both.
            both = head("--include=*.gguf", MIB)
            case("gguf head of an --include choosing two models", both.get("path") == "m-Q4_K_M.gguf"
                 and both.get("parts") == 1)

            # The headers a plan reads of every quantization (read_gguf_headers, fetch_gguf_header):
            # one read whole, in a request that ends with it, the others beside it by their two ends;
            # one whose tokenizer is another, whole too. Kept beside the conversions: the next plan
            # asks the hub for nothing, so it needs no network.
            def models(repo, cache, mode="--headers=" + ",".join(ggufmodels)):
                environment = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
                environment.update({"HF_ENDPOINT": base, **kept_env})
                reset()
                result = subprocess.run([str(probe), repo, mode, "0", str(work / cache)],
                                        capture_output=True, text=True, env=environment)
                asked = [r for r in stats()["requests"] if r[0] != "/reset" and r[0] != "/stats"]
                return (json.loads(result.stdout) if result.returncode == 0 else {"error": result.stderr}), asked

            def right(answer):
                return answer == {label: {"path": f"m-{label}.gguf", "file_bytes": len(m["data"]),
                                          "tensors": m["tensors"], "tokens": m["tokens"], "keys": m["keys"]}
                                  for label, m in ggufmodels.items()}

            def spans(asked):  # the bytes each request asked for: (of a header's ends, of more)
                asked = [tuple(map(int, r[1][6:].split("-"))) for r in asked if r[0].startswith("/cdn/")]
                short = [last - first for first, last in asked if last - first < 100 * 1024]
                return len(short), len(asked) - len(short)

            _, first = models("org/ggufmodels", "cache-models", "--headers=Q4_K_M")
            answer, asked = models("org/ggufmodels", "cache-models")
            case("gguf headers: the first whole, the others by their ends",
                 right(answer) and spans(first) == (0, 1) and spans(asked) == (6, 1))
            # One file asked for twice at once: the second waits, and finds what the first has read.
            twice, asked = models("org/ggufmodels", "cache-models-twice", "--headers=Q4_K_M,Q4_K_M")
            case("one gguf header asked for by two threads: read once",
                 twice == {"Q4_K_M": answer.get("Q4_K_M")} and spans(asked) == (0, 1))
            again, asked = models("org/ggufmodels", "cache-models")
            case("gguf headers kept: no request at all", right(again) and asked == [])
            headers = sorted((work / "cache-models").glob("models--org--ggufmodels/ninferno/*/gguf_headers.v1/*.header"))
            sizes = sorted(f.stat().st_size for f in headers)
            case("gguf headers kept in the room of one or two",
                 len(headers) == 4 and sizes[0] < 200 * 1024 and sizes[1] < 200 * 1024)
            for file in headers[1:3]:
                file.write_bytes(file.read_bytes()[: 40 * 1024])
            mended, asked = models("org/ggufmodels", "cache-models")
            case("a damaged header read again", right(mended) and any(r[0].startswith("/cdn/") for r in asked)
                 and models("org/ggufmodels", "cache-models")[1] == [])
            for m in ggufmodels.values():
                hub.behavior[hub.sha(m["data"])] = {"no_range"}
            unranged, asked = models("org/ggufmodelsnorange", "cache-models")
            kept, later = models("org/ggufmodelsnorange", "cache-models")
            case("gguf headers from a server without ranges", right(unranged) and right(kept) and later == [])
            for m in ggufmodels.values():
                hub.behavior.pop(hub.sha(m["data"]))
            # A model without its MTP block and the sidecar a fetch takes beside it: the header a plan
            # reads is the one file's that holds both, from the hub and from the cached snapshot.
            def model_header(repo, quant, cache="cache-sidecar", env=None):
                environment = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
                environment.update({"HF_ENDPOINT": base, **kept_env, **(env or {})})
                result = subprocess.run([str(probe), repo, "--model-header", quant, str(work / cache)],
                                        capture_output=True, text=True, env=environment)
                return json.loads(result.stdout) if result.returncode == 0 else {"error": result.stderr}
            both = {"tensors": trunk + mtp_block[1:], "blocks": 2, "mtp_layers": 1}
            joined = model_header("org/sidecar", "Q2_K")
            fetch("org/sidecar", "--quant", "Q2_K", cache="cache-sidecar-here")
            offline = model_header("org/sidecar", "Q2_K", "cache-sidecar-here", {"HF_HUB_OFFLINE": "1"})
            case("a model's header with its MTP sidecar's block",
                 joined == {**both, "joined_bytes": 512} and offline == joined
                 and model_header("org/sidecar", "Q8_0") == {**both, "joined_bytes": 0}
                 and model_header("org/sidecar-drafter", "Q2_K")
                 == {"tensors": trunk, "joined_bytes": 0, "blocks": 1, "mtp_layers": 0})

            # A split model's header is that of all its parts, offline too; of the first alone where
            # another is not here.
            joined = model_header("org/split", "Q2_K")
            fetch("org/split", "--quant", "Q2_K", cache="cache-split")
            offline = model_header("org/split", "Q2_K", "cache-split", {"HF_HUB_OFFLINE": "1"})
            for part in (work / "cache-split").glob("models--org--split/snapshots/*/m-Q2_K-00002-of-00002.gguf"):
                part.unlink()
            first = model_header("org/split", "Q2_K", "cache-split", {"HF_HUB_OFFLINE": "1"})
            case("a split model's header offline",
                 joined.get("tensors") == trunk + mtp_block[1:] + ["per_layer_token_embd.weight"]
                 and offline == joined and first.get("tensors") == trunk + mtp_block[1:])

            # A small file of a commit (a drafter's config.json) is kept too; a branch's is asked for.
            pinned = "org/ggufmodels@c0ffee0123456789abcdef0123456789abcdef01"
            configs = [models(spec, "cache-models", "--config") for spec in (pinned, pinned, "org/ggufmodels")]
            case("a commit's config.json kept", all(c[0] == {"model_type": "qwen3_5"} for c in configs)
                 and [len(c[1]) for c in configs] == [1, 0, 1])

            # A checkpoint's tensors by its files' headers alone, kept as the GGUF ones are.
            parts = {f"layers.{i}.weight": ["BF16", 2 * MIB + 2 * i] for i in range(1, 11)}
            read, asked = models("org/parts", "cache-parts", "--tensors")
            files = [r for r in asked if r[0].startswith("/cdn/")]
            again, later = models("org/parts", "cache-parts", "--tensors")
            case("safetensors headers: two small reads a file", read == parts and len(files) == 20
                 and all(r[1] for r in files))
            case("safetensors headers kept", again == parts and not [r for r in later if "safetensors" in r[0] or r[0].startswith("/cdn/")])
            headers = sorted((work / "cache-parts").glob("models--org--parts/ninferno/*/safetensors_headers.v1/*.header"))
            headers[0].write_bytes(headers[0].read_bytes()[:20])
            mended, asked = models("org/parts", "cache-parts", "--tensors")
            case("a damaged safetensors header read again", len(headers) == 10 and mended == parts
                 and len([r for r in asked if r[0].startswith("/cdn/")]) == 2)

            # The listing a plan reads counts what the fetch takes: the Transformers-named weights with
            # their MTP part, not a second copy beside them (consolidated.safetensors); a small
            # projector is listed.
            def listed(spec):
                environment = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
                environment["HF_ENDPOINT"] = base
                result = subprocess.run([str(probe), spec, "--list", "0", str(work / "cache-list")],
                                        capture_output=True, text=True, env=environment)
                return json.loads(result.stdout) if result.returncode == 0 else []

            rows = listed("org/tiny")
            weights_row = [r for r in rows if r["format"] == "safetensors"]
            case("listed weights are the fetched ones",
                 len(weights_row) == 1 and "consolidated.safetensors" not in weights_row[0]["files"]
                 and sorted(weights_row[0]["files"]) == ["model.safetensors", "model_mtp.safetensors"]
                 and weights_row[0]["mtp_bytes"] == len(mtp))
            case("a small projector is listed",
                 any("mmproj-model.gguf" in r["files"] for r in listed("org/smallproj")))
            roles = {f: r for r in listed("org/roles") for f in r["files"]}
            case("file roles by name: iMatrix and DFlash2 models listed, the drafter marked, no imatrix",
                 roles.get("M-iMatrix-NVFP4-MTP.gguf", {}).get("drafter") is False
                 and roles.get("M-DFlash2-Q5_K_M.gguf", {}).get("drafter") is False
                 and roles.get("dflash-M-Q4_K_M.gguf", {}).get("drafter") is True
                 and "imatrix.gguf" not in roles and roles.get("M-Q4_K_M.gguf", {}).get("quant") == "Q4_K_M")

        # 11. A plain URL, then its cached copy.
        url = base + "/files/plain.bin"
        first = fetch(url)
        reset()
        second = fetch(url)
        case("plain URL", first.returncode == 0 and second.returncode == 0
             and "/files/plain.bin" not in [r[0] for r in stats()["requests"] if r[1]])

        # 11b. An architecture no recipe converts: refused from config.json, the weights untouched.
        reset()
        environment = {**os.environ, "HF_ENDPOINT": base}
        result = subprocess.run([str(native), "--fetch", "org/unsupported", "--cache", str(work / "cache-u")],
                                cwd=repository, capture_output=True, text=True, env=environment)
        case("unsupported architecture refused before the download",
             result.returncode != 0 and "cannot be converted" in result.stderr
             and "Lfm2ForCausalLM" in result.stderr
             and "supported architectures" in result.stderr
             and stats()["served"].get(hub.sha(unsupported), 0) == 0)

        # 11c. $HF_HUB_OFFLINE: a cached snapshot serves without asking the hub; an uncached one
        # is refused naming the cache.
        reset()
        result = fetch("org/tiny", env={"HF_HUB_OFFLINE": "1"})
        offline_ok = (result.returncode == 0 and "using the cached snapshot" in result.stdout
                      and not [r for r in stats()["requests"] if r[0] != "/stats"])
        result = fetch("org/norange", cache="cache-empty", env={"HF_HUB_OFFLINE": "1"}, check=False)
        case("HF_HUB_OFFLINE", offline_ok and result.returncode != 0
             and "has no snapshot in the cache" in result.stderr)

        # 11d. A hub that cannot be reached: a ref's cached snapshot is refused (the ref may have
        # moved), naming both ways out; the commit it was cached at serves.
        dead = {"HF_ENDPOINT": "http://127.0.0.1:9"}
        result = fetch("org/tiny", env=dead, check=False)
        commit = (work / "cache" / "models--org--tiny" / "refs" / "main").read_text().strip()
        pinned_result = fetch(f"org/tiny@{commit}", env=dead, check=False)
        case("unreachable hub: a ref is refused, its commit serves",
             result.returncode != 0 and "HF_HUB_OFFLINE=1" in result.stderr
             and f"org/tiny@{commit}" in result.stderr
             and pinned_result.returncode == 0 and "using the cached snapshot" in pinned_result.stdout)

        # 12. Fetch a GGUF model and convert it without --out: the recipe is chosen, and the
        # tokenizer files come from the base model the GGUF names (none travel with it).
        try:
            import synthetic_gguf
        except SystemExit:
            synthetic_gguf = None
        if synthetic_gguf is None:
            print("SKIP fetch and convert: no torch or gguf", flush=True)
        else:
            gguf_file, _, _ = synthetic_gguf.qwen_case(work / "qwen-src", False, None, 30,
                                                       base_model="https://huggingface.co/org/qwen-base",
                                                       files=False)
            hub.add_repo("org/qwen-gguf", {"model-Q8_0.gguf": gguf_file.read_bytes(), "README.md": b""})
            # 12a. Whether the engine runs a model, from what the hub shows before a download: a GGUF
            # of another architecture (its header, by a range request), MLX weights (the card's
            # library). Both refused, nothing in the cache.
            other_arch = gguf_file.read_bytes().replace(b"\x06\x00\x00\x00\x00\x00\x00\x00qwen35",
                                                        b"\x06\x00\x00\x00\x00\x00\x00\x00lfm2zz", 1)
            hub.add_repo("org/lfm-gguf", {"model-Q8_0.gguf": other_arch})
            hub.add_repo("org/mlx-model", {"config.json": (work / "qwen-src" / "twin" / "config.json").read_bytes()
                                           if (work / "qwen-src" / "twin" / "config.json").exists()
                                           else b'{"architectures": ["Qwen3ForCausalLM"]}',
                                           "model.safetensors": blob(MIB, 71)})
            hub.repos["org/mlx-model"]["card"] = {"library_name": "mlx", "pipeline_tag": "text-generation"}
            # A repository of supported safetensors and a GGUF of another architecture: --include
            # naming the GGUF is what the fetch takes, so its header decides.
            hub.add_repo("org/mixed-include", {"config.json": b'{"architectures": ["Qwen3ForCausalLM"]}',
                                               "model.safetensors": blob(MIB, 72),
                                               "other-Q8_0.gguf": other_arch})
            for spec, says, extra in (("org/lfm-gguf", "GGUF architecture 'lfm2zz'", []),
                                      ("org/mlx-model", "MLX", []),
                                      ("org/mixed-include", "GGUF architecture 'lfm2zz'", ["--include", "*.gguf"])):
                refused = subprocess.run([str(native), "--fetch", spec, *extra, "--cache", str(work / "cache-support")],
                                         cwd=repository, capture_output=True, text=True, env=environment)
                cached = list((work / "cache-support").glob(f"models--{spec.replace('/', '--')}/snapshots/*/*"))
                ok = (refused.returncode != 0 and "nothing was downloaded" in refused.stderr
                      and says in refused.stderr and not cached)
                if not ok:
                    errors.append(refused.stderr[-600:])
                case(f"{spec} refused before the download: {says}", ok)
            # Without --include the fetch takes its safetensors: the hub's summary of the GGUF
            # beside them is not what decides.
            hub.repos["org/mixed-include"]["card"] = {"gguf": {"architecture": "lfm2zz"}}
            mixed = subprocess.run([str(native), "--fetch", "org/mixed-include", "--cache", str(work / "cache-support")],
                                   cwd=repository, capture_output=True, text=True, env=environment)
            case("a mixed repository's safetensors judged by their config, not the GGUF beside them",
                 "GGUF architecture" not in mixed.stderr)
            synthetic_gguf.resources(work / "qwen-src" / "twin")
            base_files = {name: (work / "qwen-src" / "twin" / name).read_bytes()
                          for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                                       "generation_config.json", "config.json")}
            hub.add_repo("org/qwen-base", {**base_files, "model.safetensors": blob(2 * MIB, 31)})
            environment = {**os.environ, "HF_ENDPOINT": base}
            result = subprocess.run([str(native), "--fetch", "org/qwen-gguf", "--cache", str(work / "cache-e2e")],
                                    cwd=repository, capture_output=True, text=True, env=environment)
            out = (work / "cache-e2e" / "models--org--qwen-gguf" / "ninferno" /
                   "c0ffee0123456789abcdef0123456789abcdef01" / "model-Q8_0.qwen3_5_bf16.ninferno")
            report = json.loads(Path(str(out) + ".conversion.json").read_text(encoding="utf-8")) if out.exists() else {}
            case("fetch and convert",
                 result.returncode == 0 and out.exists() and "tokenizer files from the base model" in result.stdout
                 and "resource_notes" not in report and report.get("gguf", {}).get("architecture") == "qwen35")
            if result.returncode:
                errors.append(result.stderr[-2000:])

            # 12a. A conversion stopped before its report (a closed window, a kill) leaves the
            # artifact and its parts without it: a rerun converts again instead of refusing.
            if out.exists():
                Path(str(out) + ".conversion.json").unlink()
                Path(str(out) + ".part-0001").write_bytes(b"\0" * 4096)
                rerun = subprocess.run([str(native), "--fetch", "org/qwen-gguf", "--cache", str(work / "cache-e2e")],
                                       cwd=repository, capture_output=True, text=True, env=environment)
                case("an artifact left without its report is converted again",
                     rerun.returncode == 0 and "an earlier conversion did not finish" in rerun.stdout + rerun.stderr
                     and Path(str(out) + ".conversion.json").exists()
                     and not Path(str(out) + ".part-0001").exists())
                if rerun.returncode:
                    errors.append(rerun.stderr[-2000:])

            # 12b. Its download removed (as ninferno-ui does) and its branch moved on the hub: a
            # rerun keeps the converted weights with a notice; --accept-converted records them
            # (no notice after); a hub that cannot be reached leaves them; --refetch converts the
            # new commit and removes the old conversion.
            repo_dir = work / "cache-e2e" / "models--org--qwen-gguf"
            for sub in ("blobs", "snapshots"):
                shutil.rmtree(repo_dir / sub, ignore_errors=True)
            old, new = "c0ffee0123456789abcdef0123456789abcdef01", "d" * 40
            hub.repos["org/qwen-gguf"]["commit"] = new

            def again(*extra, env=environment):
                run = subprocess.run([str(native), "--fetch", "org/qwen-gguf", "--cache", str(work / "cache-e2e"),
                                      *extra], cwd=repository, capture_output=True, text=True, env=env)
                if run.returncode:
                    errors.append(f"--fetch org/qwen-gguf {extra}:\n{run.stderr[-1500:]}")
                return run.returncode, run.stdout + run.stderr

            notice = again()
            accepted = again("--accept-converted")
            after = again()
            unreachable = again(env={**environment, "HF_ENDPOINT": "http://127.0.0.1:9"})
            case("a moved branch keeps the converted weights, with a notice",
                 notice[0] == 0 and "org/qwen-gguf@main is now dddddddddddd" in notice[1]
                 and "--refetch downloads the new commit" in notice[1] and "converted earlier" in notice[1])
            case("--accept-converted keeps them without the notice",
                 accepted[0] == 0 and (repo_dir / "ninferno" / old / "accepted.json").exists()
                 and after[0] == 0 and "as accepted earlier" in after[1] and "warning:" not in after[1])
            dead_refetch = subprocess.run([str(native), "--fetch", "org/qwen-gguf", "--cache", str(work / "cache-e2e"),
                                           "--refetch"], cwd=repository, capture_output=True, text=True,
                                          env={**environment, "HF_ENDPOINT": "http://127.0.0.1:9"})
            case("an unreachable hub leaves the converted weights, said; --refetch then fails",
                 unreachable[0] == 0 and "could not ask the hub whether org/qwen-gguf@main moved" in unreachable[1]
                 and dead_refetch.returncode != 0 and "--refetch: cannot ask the hub" in dead_refetch.stderr)
            refetched = again("--refetch")
            case("--refetch converts the new commit and removes the old conversion",
                 refetched[0] == 0 and (repo_dir / "ninferno" / new / "model-Q8_0.qwen3_5_bf16.ninferno").exists()
                 and not (repo_dir / "ninferno" / old).exists() and "removed the old conversion" in refetched[1])
            # With tokenizer metadata in the GGUF, its own chat template and end-of-sequence ids
            # are kept; the base model supplies only the Hugging Face tokenizer files.
            gguf_file, _, _ = synthetic_gguf.qwen_case(work / "qwen-src2", False, None, 32, rebuilt=True,
                                                       base_model="https://huggingface.co/org/qwen-base")
            hub.add_repo("org/qwen-gguf2", {"model-Q8_0.gguf": gguf_file.read_bytes()})
            result = subprocess.run([str(native), "--fetch", "org/qwen-gguf2", "--cache", str(work / "cache-e2e")],
                                    cwd=repository, capture_output=True, text=True, env=environment)
            out = (work / "cache-e2e" / "models--org--qwen-gguf2" / "ninferno" /
                   "c0ffee0123456789abcdef0123456789abcdef01" / "model-Q8_0.qwen3_5_bf16.ninferno")
            report = json.loads(Path(str(out) + ".conversion.json").read_text(encoding="utf-8")) if out.exists() else {}
            notes = " ".join(report.get("resource_notes", []))
            # A GGUF repository with a config.json (unsloth's): further quantizations fetched into
            # the snapshot the first ones share are converted too. The preflight read the whole
            # directory and refused the third ("holds several GGUF models").
            twin_config = (work / "qwen-src" / "twin" / "config.json").read_bytes()
            hub.add_repo("org/qwen-gguf3", {"config.json": twin_config, "m-Q8_0.gguf": gguf_file.read_bytes(),
                                             "m-Q4_0.gguf": gguf_file.read_bytes(),
                                             "m-Q6_K.gguf": gguf_file.read_bytes()})
            third = [subprocess.run([str(native), "--fetch", "org/qwen-gguf3", "--quant", quant, "--cache",
                                     str(work / "cache-e2e")], cwd=repository, capture_output=True, text=True,
                                    env=environment) for quant in ("Q8_0", "Q4_0", "Q6_K")]
            base3 = work / "cache-e2e" / "models--org--qwen-gguf3" / "ninferno" / "c0ffee0123456789abcdef0123456789abcdef01"
            case("a third quantization of a cached GGUF repository",
                 all(r.returncode == 0 for r in third) and len(list(base3.glob("m-*.ninferno"))) == 3)
            for r in third:
                if r.returncode:
                    errors.append(r.stderr[-1500:])
            case("fetch and convert, the GGUF's template kept",
                 result.returncode == 0
                 and "base model org/qwen-base: tokenizer.json, tokenizer_config.json" in result.stdout
                 and "chat_template.jinja" in notes and "generation_config.json" in notes
                 and "tokenizer.json" not in notes)
            # A base snapshot with tokenizer_config.json but no tokenizer.json (#1218: a cache that
            # once fetched the base's config files only): the pair is not mixed with the GGUF's
            # rebuilt tokenizer.json; both are rebuilt from the GGUF metadata.
            gguf_half, _, _ = synthetic_gguf.qwen_case(work / "qwen-src4", False, None, 33, rebuilt=True,
                                                       base_model="https://huggingface.co/org/qwen-base-half")
            hub.add_repo("org/qwen-base-half", {"tokenizer_config.json": base_files["tokenizer_config.json"],
                                                "config.json": base_files["config.json"]})
            hub.add_repo("org/qwen-gguf4", {"model-Q8_0.gguf": gguf_half.read_bytes()})
            half = subprocess.run([str(native), "--fetch", "org/qwen-gguf4", "--cache", str(work / "cache-e2e")],
                                  cwd=repository, capture_output=True, text=True, env=environment)
            half_out = (work / "cache-e2e" / "models--org--qwen-gguf4" / "ninferno" /
                        "c0ffee0123456789abcdef0123456789abcdef01" / "model-Q8_0.qwen3_5_bf16.ninferno")
            half_report = (json.loads(Path(str(half_out) + ".conversion.json").read_text(encoding="utf-8"))
                           if half_out.exists() else {})
            half_notes = " ".join(half_report.get("resource_notes", []))
            case("a base without tokenizer.json gives neither tokenizer file (#1218)",
                 half.returncode == 0
                 and "base model org/qwen-base-half has no tokenizer.json" in half.stdout
                 and "tokenizer files from the base model" not in half.stdout
                 and "tokenizer.json: rebuilt" in half_notes and "tokenizer_config.json: rebuilt" in half_notes)
            if half.returncode:
                errors.append(half.stderr[-1500:])
            # Another model's tokenizer.json beside the GGUF (the convert drops it): the base gives
            # the pair, not tokenizer_config.json alone beside a rebuilt tokenizer.json.
            gguf_foreign, _, _ = synthetic_gguf.qwen_case(work / "qwen-src5", False, None, 34, rebuilt=True,
                                                          base_model="https://huggingface.co/org/qwen-base")
            foreign = json.dumps({"model": {"vocab": {f"x{i}": i for i in range(8)}}, "added_tokens": []}).encode()
            hub.add_repo("org/qwen-gguf5", {"model-Q8_0.gguf": gguf_foreign.read_bytes(), "tokenizer.json": foreign,
                                            "chat_template.jinja": b"{{ 'another model' }}"})
            beside = subprocess.run([str(native), "--fetch", "org/qwen-gguf5", "--cache", str(work / "cache-e2e")],
                                    cwd=repository, capture_output=True, text=True, env=environment)
            beside_out = (work / "cache-e2e" / "models--org--qwen-gguf5" / "ninferno" /
                          "c0ffee0123456789abcdef0123456789abcdef01" / "model-Q8_0.qwen3_5_bf16.ninferno")
            beside_report = (json.loads(Path(str(beside_out) + ".conversion.json").read_text(encoding="utf-8"))
                             if beside_out.exists() else {})
            beside_notes = " ".join(beside_report.get("resource_notes", []))
            case("another model's files beside the GGUF: the base gives the tokenizer pair, the GGUF the "
                 "template (#1218)",
                 beside.returncode == 0
                 and "base model org/qwen-base: tokenizer.json, tokenizer_config.json" in beside.stdout
                 and "chat_template.jinja: rebuilt" in beside_notes)
            if beside.returncode:
                errors.append(beside.stderr[-1500:])
            # tokenizer_config.json alone beside the GGUF (codex on #1225): the base gives both
            # members, its config replacing the one beside, so the pair is of one source.
            gguf_cfg, _, _ = synthetic_gguf.qwen_case(work / "qwen-src6", False, None, 34, rebuilt=True,
                                                      base_model="https://huggingface.co/org/qwen-base")
            hub.add_repo("org/qwen-gguf6", {"model-Q8_0.gguf": gguf_cfg.read_bytes(),
                                            "tokenizer_config.json": base_files["tokenizer_config.json"]})
            lone = subprocess.run([str(native), "--fetch", "org/qwen-gguf6", "--cache", str(work / "cache-e2e")],
                                  cwd=repository, capture_output=True, text=True, env=environment)
            case("tokenizer_config.json alone beside the GGUF: the base gives the pair (#1218)",
                 lone.returncode == 0
                 and "base model org/qwen-base: tokenizer.json, tokenizer_config.json" in lone.stdout)
            if lone.returncode:
                errors.append(lone.stderr[-1500:])
            # The same with a base that lacks tokenizer.json (Opus on #1225): the base gives neither,
            # and the lone config beside is not read either: both are rebuilt from the GGUF.
            gguf_cfg2, _, _ = synthetic_gguf.qwen_case(work / "qwen-src7", False, None, 34, rebuilt=True,
                                                       base_model="https://huggingface.co/org/qwen-base-half")
            hub.add_repo("org/qwen-gguf7", {"model-Q8_0.gguf": gguf_cfg2.read_bytes(),
                                            "tokenizer_config.json": base_files["tokenizer_config.json"]})
            lone2 = subprocess.run([str(native), "--fetch", "org/qwen-gguf7", "--cache", str(work / "cache-e2e")],
                                   cwd=repository, capture_output=True, text=True, env=environment)
            lone2_out = (work / "cache-e2e" / "models--org--qwen-gguf7" / "ninferno" /
                         "c0ffee0123456789abcdef0123456789abcdef01" / "model-Q8_0.qwen3_5_bf16.ninferno")
            lone2_notes = " ".join(json.loads(Path(str(lone2_out) + ".conversion.json").read_text(encoding="utf-8"))
                                   .get("resource_notes", []) if lone2_out.exists() else [])
            case("tokenizer_config.json alone beside the GGUF, a base without the pair: both rebuilt (#1218)",
                 lone2.returncode == 0 and "tokenizer_config.json alone in" in lone2_notes
                 and "tokenizer.json: rebuilt" in lone2_notes and "tokenizer_config.json: rebuilt" in lone2_notes)
            if lone2.returncode:
                errors.append(lone2.stderr[-1500:])

            # 12c. Its download still in the cache and its branch moved on the hub: the same rule as
            # 12b. A rerun serves the weights here, pinned to their commit (nothing is downloaded),
            # with a notice; an unreachable hub serves them too; --refetch converts the new commit
            # and removes the old conversion (the old download stays in the hub cache).
            old2 = "c0ffee0123456789abcdef0123456789abcdef01"
            hub.repos["org/qwen-gguf2"]["history"] = {old2}
            hub.repos["org/qwen-gguf2"]["commit"] = "e" * 40
            repo2 = work / "cache-e2e" / "models--org--qwen-gguf2"

            def again2(*extra, env=environment):
                run = subprocess.run([str(native), "--fetch", "org/qwen-gguf2", "--cache",
                                      str(work / "cache-e2e"), *extra], cwd=repository,
                                     capture_output=True, text=True, env=env)
                if run.returncode:
                    errors.append(f"--fetch org/qwen-gguf2 {extra}:\n{run.stderr[-1500:]}")
                return run.returncode, run.stdout + run.stderr

            reset()
            kept_notice = again2()
            downloads = [r for r in stats()["requests"] if r[0].startswith("/cdn/") or "/resolve/" in r[0]]
            case("a moved branch with its download kept: the weights here, pinned, with a notice",
                 kept_notice[0] == 0 and "org/qwen-gguf2@main is now eeeeeeeeeeee" in kept_notice[1]
                 and "(downloaded)" in kept_notice[1] and not downloads
                 and not (repo2 / "ninferno" / ("e" * 40)).exists())
            unreachable2 = again2(env={**environment, "HF_ENDPOINT": "http://127.0.0.1:9"})
            case("an unreachable hub serves the download kept, said",
                 unreachable2[0] == 0 and "could not ask the hub whether org/qwen-gguf2@main moved"
                 in unreachable2[1])
            # The same asked by width: the kept download is of that width, so it is held too.
            reset()
            by_width = again2("--quant", "8bit")
            downloads = [r for r in stats()["requests"] if r[0].startswith("/cdn/") or "/resolve/" in r[0]]
            case("a moved branch asked by width: the download kept holds it, pinned, with a notice",
                 by_width[0] == 0 and "org/qwen-gguf2@main is now eeeeeeeeeeee" in by_width[1]
                 and not downloads)
            # The old commit lists a larger model of that width too, not downloaded: the start
            # serves the one here (its exact label), not the one the width picks of the listing.
            wide = blob(len(gguf_file.read_bytes()) + MIB, 62)
            hub.repos["org/qwen-gguf2"]["files"]["model-Q8_K_XL.gguf"] = wide
            hub.repos["org/qwen-gguf2"]["lfs"].add("model-Q8_K_XL.gguf")
            hub.blobs[hub.sha(wide)] = wide
            reset()
            wider = again2("--quant", "8bit")
            downloads = [r for r in stats()["requests"] if r[0].startswith("/cdn/") or "/resolve/" in r[0]]
            case("asked by width, a larger one of that width listed: the model here, nothing downloaded",
                 wider[0] == 0 and "the weights here are of" in wider[1] and not downloads
                 and not (repo2 / "snapshots" / old2 / "model-Q8_K_XL.gguf").exists())
            del hub.repos["org/qwen-gguf2"]["files"]["model-Q8_K_XL.gguf"]
            hub.repos["org/qwen-gguf2"]["lfs"].discard("model-Q8_K_XL.gguf")
            # Another quantization of the moved ref than the download kept: the old snapshot does
            # not hold it, so nothing pins to the old commit; it is fetched at the new one.
            q4 = blob(MIB, 61)
            hub.repos["org/qwen-gguf2"]["files"]["model-Q4_0.gguf"] = q4
            hub.repos["org/qwen-gguf2"]["lfs"].add("model-Q4_0.gguf")
            hub.blobs[hub.sha(q4)] = q4
            other_quant = again2("--quant", "Q4_0", "--fetch-only")
            case("another quantization of a moved ref: fetched at the new commit, not pinned",
                 other_quant[0] == 0 and "the weights here are of" not in other_quant[1]
                 and (repo2 / "snapshots" / ("e" * 40) / "model-Q4_0.gguf").exists())
            del hub.repos["org/qwen-gguf2"]["files"]["model-Q4_0.gguf"]
            hub.repos["org/qwen-gguf2"]["lfs"].discard("model-Q4_0.gguf")
            # A split quantization whose download stopped after its first part: the old snapshot
            # holds one part of two, so nothing pins to the old commit; both parts are fetched at
            # the new one.
            parts = {f"model-Q5_K_M-0000{i}-of-00002.gguf": blob(MIB, 70 + i) for i in (1, 2)}
            for name, data in parts.items():
                hub.repos["org/qwen-gguf2"]["files"][name] = data
                hub.repos["org/qwen-gguf2"]["lfs"].add(name)
                hub.blobs[hub.sha(data)] = data
            first_part = repo2 / "snapshots" / old2 / "model-Q5_K_M-00001-of-00002.gguf"
            first_part.write_bytes(parts["model-Q5_K_M-00001-of-00002.gguf"])
            split_partial = again2("--quant", "Q5_K_M", "--fetch-only")
            case("a split quantization with one part kept: fetched whole at the new commit, not pinned",
                 split_partial[0] == 0 and "the weights here are of" not in split_partial[1]
                 and all((repo2 / "snapshots" / ("e" * 40) / name).exists() for name in parts))
            first_part.unlink()
            for name in parts:
                del hub.repos["org/qwen-gguf2"]["files"][name]
                hub.repos["org/qwen-gguf2"]["lfs"].discard(name)
            # The fetches at the new commit above moved the cache's ref to it: back to the commit
            # the kept download is of, as before them.
            (repo2 / "refs" / "main").write_text(old2)
            # A --vision start: the kept download holds the model, not its projector, so it does
            # not hold what is asked (nothing pins to it); with the projector beside it, it does.
            probe = Path(sys.argv[3]).resolve()
            kept_snapshot = repo2 / "snapshots" / old2
            def holds(mode):
                run = subprocess.run([str(probe), "org/qwen-gguf2", mode, "Q8_0", str(kept_snapshot)],
                                     capture_output=True, text=True)
                return run.stdout.strip()
            without = (holds("--holds"), holds("--holds-vision"))
            (kept_snapshot / "mmproj-model-BF16.gguf").write_bytes(b"projector")
            with_projector = holds("--holds-vision")
            (kept_snapshot / "mmproj-model-BF16.gguf").unlink()
            case("a --vision start pins only to a snapshot with the projector",
                 without == ("true", "false") and with_projector == "true")
            # Safetensors shards without an index: one part of two is no model held.
            shards = work / "shards-snapshot"
            shards.mkdir(exist_ok=True)
            (shards / "config.json").write_text('{"architectures": ["Qwen3ForCausalLM"]}')
            (shards / "model-00001-of-00002.safetensors").write_bytes(b"x")
            def holds_shards():
                run = subprocess.run([str(probe), "org/shards", "--holds", "", str(shards)],
                                     capture_output=True, text=True)
                return run.stdout.strip()
            one_part = holds_shards()
            (shards / "model-00002-of-00002.safetensors").write_bytes(b"x")
            case("unindexed safetensors shards: held only with every part",
                 one_part == "false" and holds_shards() == "true")
            # A --vision start: a text-only checkpoint does not hold what is asked.
            def holds_shards_vision():
                run = subprocess.run([str(probe), "org/shards", "--holds-vision", "", str(shards)],
                                     capture_output=True, text=True)
                return run.stdout.strip()
            text_only = holds_shards_vision()
            (shards / "config.json").write_text('{"architectures": ["Qwen3_5ForConditionalGeneration"], "vision_config": {}}')
            case("a --vision start pins only to a checkpoint with its Vision encoder",
                 text_only == "false" and holds_shards_vision() == "true")
            (repo2 / "refs" / "main").write_text(old2)
            # The old commit holds another conversion too (of a quantization not downloaded here):
            # the one --refetch replaces is the model the old snapshot serves, the other stays.
            other = repo2 / "ninferno" / old2 / "model-Q4_0.qwen3_5_bf16.ninferno"
            other.write_bytes(b"x")
            Path(str(other) + ".conversion.json").write_text("{}")
            refetched2 = again2("--refetch")
            case("--refetch with the download kept converts the new commit, removes the old conversion",
                 refetched2[0] == 0 and (repo2 / "ninferno" / ("e" * 40) / "model-Q8_0.qwen3_5_bf16.ninferno").exists()
                 and not (repo2 / "ninferno" / old2 / "model-Q8_0.qwen3_5_bf16.ninferno").exists()
                 and other.exists() and (repo2 / "snapshots" / old2).exists())
            if result.returncode:
                errors.append(result.stderr[-2000:])

    server.shutdown()
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
