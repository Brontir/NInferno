#!/usr/bin/env python3
"""A Mistral-native checkpoint (params.json, tekken.json, consolidated-*.safetensors) as a local
model directory the converter reads (#1608): config.json, tokenizer.json, tokenizer_config.json
and chat_template.jinja written beside links to the checkpoint's weight files.

Development bridge for Mistral 5 (NemoChonk): the repository ships no config.json or
tokenizer.json. config.json keeps params.json whole under "mistral_params" (the converter's
resolve_nemochonk reads it) with the HF fields every reader needs. tokenizer.json is the byte-level
BPE of tekken's ranks: token id = rank + the special-token count; merges rebuilt as tiktoken's
are (each token split by the lowest-rank merges among the ranks below its own).

usage: mistral_native.py CHECKPOINT_DIR OUT_DIR
"""
import base64
import json
import os
import sys


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
        list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def bpe_split(ranks, token, max_rank):
    parts = [token[i:i + 1] for i in range(len(token))]
    while True:
        best, best_rank = None, None
        for i in range(len(parts) - 1):
            r = ranks.get(parts[i] + parts[i + 1])
            if r is not None and (best_rank is None or r < best_rank):
                best, best_rank = i, r
        if best is None or best_rank >= max_rank:
            return parts
        parts = parts[:best] + [parts[best] + parts[best + 1]] + parts[best + 2:]


def tokenizer_json(tekken):
    specials = tekken["special_tokens"]
    nspecial = tekken["config"]["default_num_special_tokens"]
    nvocab = tekken["config"]["default_vocab_size"]
    regular = tekken["vocab"][: nvocab - nspecial]
    b2u = bytes_to_unicode()
    enc = lambda b: "".join(b2u[x] for x in b)
    ranks = {base64.b64decode(t["token_bytes"]): t["rank"] for t in regular}
    vocab, merges = {}, []
    for tok, rank in sorted(ranks.items(), key=lambda kv: kv[1]):
        vocab[enc(tok)] = rank + nspecial
        if len(tok) > 1:
            parts = bpe_split(ranks, tok, rank)
            if len(parts) != 2:
                raise SystemExit(f"rank {rank}: not a merge of two lower-rank tokens")
            merges.append(f"{enc(parts[0])} {enc(parts[1])}")
    added = []
    for s in specials:
        added.append({"id": s["rank"], "content": s["token_str"], "single_word": False,
                      "lstrip": False, "rstrip": False, "normalized": False, "special": True})
    for i in range(len(specials), nspecial):
        added.append({"id": i, "content": f"<SPECIAL_{i}>", "single_word": False, "lstrip": False,
                      "rstrip": False, "normalized": False, "special": True})
    # The specials in the vocabulary too, at their own ids, so it is dense 0..N-1 (as Transformers
    # writes a tokenizer.json; ninferno's tokenizer numbers a vocabulary by its ids).
    special_vocab = {a["content"]: a["id"] for a in added}
    vocab = {**special_vocab, **vocab}
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": tekken["config"]["pattern"]},
             "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True,
             "use_regex": False}]},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True,
                    "use_regex": True},
        "model": {"type": "BPE", "dropout": None, "unk_token": None,
                  "continuing_subword_prefix": None, "end_of_word_suffix": None,
                  "fuse_unk": False, "byte_fallback": False, "ignore_merges": True,
                  "vocab": vocab, "merges": merges},
    }


# Mistral tokenizer v15 chat format as mistral-common encodes it: [SYSTEM_PROMPT]...[/SYSTEM_PROMPT],
# [INST]user[/INST]assistant</s>; the reasoning effort as a model setting is not encoded here.
CHAT_TEMPLATE = (
    "{{- bos_token }}"
    "{%- for message in messages %}"
    "{%- if message['role'] == 'system' %}[SYSTEM_PROMPT]{{ message['content'] }}[/SYSTEM_PROMPT]"
    "{%- elif message['role'] == 'user' %}[INST]{{ message['content'] }}[/INST]"
    "{%- elif message['role'] == 'assistant' %}{{ message['content'] }}{{ eos_token }}"
    "{%- endif %}{%- endfor %}"
)


def main():
    src, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    os.makedirs(out, exist_ok=True)
    params = json.load(open(os.path.join(src, "params.json")))
    tekken = json.load(open(os.path.join(src, "tekken.json")))
    # The shards under Transformers' names (ninferno-convert reads model.safetensors or
    # model-NNNNN-of-NNNNN.safetensors and their index; a consolidated-* file reads as a second copy
    # in another layout), the index rewritten to them.
    rename = {}
    for f in sorted(os.listdir(src)):
        if f.startswith("consolidated") and f.endswith(".safetensors"):
            rename[f] = "model" + f[len("consolidated"):]
            if f == "consolidated.safetensors":
                rename[f] = "model.safetensors"
    for f, g in rename.items():
        dst = os.path.join(out, g)
        if not os.path.lexists(dst):
            os.symlink(os.path.realpath(os.path.join(src, f)), dst)
    for f in os.listdir(out):
        if f.startswith("consolidated") and os.path.islink(os.path.join(out, f)):
            os.remove(os.path.join(out, f))
    index = os.path.join(src, "consolidated.safetensors.index.json")
    if os.path.exists(index):
        data = json.load(open(index))
        data["weight_map"] = {k: rename.get(v, v) for k, v in data["weight_map"].items()}
        with open(os.path.join(out, "model.safetensors.index.json"), "w", newline="") as fh:
            json.dump(data, fh)
    if not os.path.lexists(os.path.join(out, "params.json")):
        os.symlink(os.path.realpath(os.path.join(src, "params.json")), os.path.join(out, "params.json"))
    arch = "NemoChonkForCausalLM" if "gdp" in params else "MistralNativeForCausalLM"
    config = {
        "architectures": [arch],
        "model_type": "nemochonk",
        "hidden_size": params["dim"],
        "vocab_size": params["vocab_size"],
        "max_position_embeddings": params.get("max_position_embeddings", 131072),
        "tie_word_embeddings": params.get("tied_embeddings", False),
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 11,
        "mistral_params": params,
    }
    json.dump(config, open(os.path.join(out, "config.json"), "w"), indent=1)
    json.dump(tokenizer_json(tekken), open(os.path.join(out, "tokenizer.json"), "w"),
              ensure_ascii=False)
    specials = {s["rank"]: s["token_str"] for s in tekken["special_tokens"]}
    json.dump({"bos_token": specials[1], "eos_token": specials[2], "unk_token": specials[0],
               "pad_token": specials[11], "add_bos_token": False, "add_eos_token": False,
               "model_max_length": config["max_position_embeddings"],
               "tokenizer_class": "PreTrainedTokenizerFast"},
              open(os.path.join(out, "tokenizer_config.json"), "w"), indent=1)
    open(os.path.join(out, "chat_template.jinja"), "w").write(CHAT_TEMPLATE)
    json.dump({"bos_token_id": 1, "eos_token_id": 2},
              open(os.path.join(out, "generation_config.json"), "w"))
    print("wrote", out)


if __name__ == "__main__":
    main()
