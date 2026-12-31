"""A Mistral 5 Nano (NemoChonk) GGUF through the native converter, against Mistral's own checkpoint.

    python synthetic_nemochonk.py NINFERNO_CONVERT [REPOSITORY]

A small checkpoint O in Mistral's names (tools/convert/mistral_native.py's directory: params.json
under "mistral_params", MXFP4 experts, everything else BF16) with every kind of block: a gated
delta product mixer with a dense MLP, a mixer alone, an attention with a MoE, a mixer with a MoE.
Two GGUF files are written the way llama.cpp's converter writes the architecture: mixer and FFN
folded into one block, the householder updates of k, v and beta moved in front of the heads, one
convolution tensor, the residual gains activated and the retention folded into a diagonal matrix,
-exp(A_log), stacked expert banks.

  bf16   O itself. The default recipe is nemochonk_published; every parameter must hold O's values
         (a residual gain, whose logit is recomputed from binary32, within 4e-6 of O's, one that
         rounded to 1 included) under the bindings, formats and uses O converts to, and the text
         config must differ from O's in max_forget alone. The tokenizer, rebuilt from
         tokenizer.ggml, splits as tekken.json, and the publisher's sampling is
         generation_config.json's.
  mixed  Random blocks in the formats unsloth's UD-IQ2_XXS mixes inside one mixer and one bank
         pair: every matrix is kept in the file's own format and decodes to the file's values, in
         O's row order.

Refused by name: a file with the MTP head alone, a retention matrix that mixes the streams, a gain
past 1, a decay bound the engine does not apply.
Exits 77 (skipped) without numpy, torch or gguf.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

try:
    import numpy as np
    import torch
    import gguf
    from gguf import GGMLQuantizationType as Q
except ImportError as missing:
    print(f"NOT PREPARED: {missing} (tests/convert_native/requirements.txt)")
    sys.exit(77)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from artifact_directory import directory  # noqa: E402
from tools.artifact.codecs.row_split import dequantize_row_split  # noqa: E402
from synthetic_gemma4 import VOCAB  # noqa: E402
from synthetic_gguf import (G, Hf, bf16_round, binding_parts, kquant_rows, mxfp4_raw,  # noqa: E402
                            words_to_f32)

H, HEADS, D = 256, 2, 128
GDP, DK, DV, UPDATES = 4, 128, 64, 3
EXPERTS, USED, LATENT, FE, FF = 4, 2, 256, 256, 512
IX_HEADS, IX_DIM, TOP_K = 2, 64, 32
PATTERN = "M-M*EME"
BLOCKS = re.findall(r"[M*][-E]?", PATTERN)
AT = [sum(len(b) for b in BLOCKS[:i]) for i in range(len(BLOCKS))]  # each block's mixer index
MAX_FORGET = 0.1
SPLIT = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
         r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
         r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+"
         r"|\s+(?!\S)|\s+")  # tekken.json's config.pattern

PARAMS = {
    "dim": H, "n_layers": len(PATTERN), "head_dim": D, "hidden_dim": FF, "n_heads": HEADS, "n_kv_heads": 1,
    "norm_eps": 1e-5, "vocab_size": VOCAB, "tied_embeddings": False, "max_position_embeddings": 4096,
    "nope": "nope", "hybrid_layer_pattern": PATTERN, "ffn_type": "squared_relu",
    "squared_relu_tanh_clamp_scale": 16.0,
    "dsa": {"topk": TOP_K, "n_heads": IX_HEADS, "head_dim": IX_DIM, "norm_eps": 1e-6},
    "moe": {"num_experts": EXPERTS, "num_experts_per_tok": USED, "num_expert_groups": 1, "routed_scale": 3.16,
            "expert_hidden_dim": FE, "num_shared_experts": 1, "expert_latent_dim": LATENT,
            "expert_latent_rms_norm": True, "shortcut_moe_pos1": True, "renorm_strategy": "NORMALIZED_SIGMOID",
            "router_bias_space": "score"},
    "gdp": {"n_qk_heads": GDP, "n_v_heads": GDP, "qk_head_dim": DK, "v_head_dim": DV, "conv_kernel_size": 4,
            "output_gate": "mamba2", "decay": {"activation": "softplus", "lower_bound": None},
            "num_householder": UPDATES},
    "residual": {"wide_residual": {"num_residuals": 3, "wide_embedding": False,
                                   "retention": {"init": 0.999, "max_forget": MAX_FORGET}}},
}

# llama.cpp's names of a block's matrices, the checkpoint's and the parameter's: (GGUF, O, artifact,
# rows, K, updates: the rows are heads x updates x dim).
GDP_MATRICES = [
    ("attn_q", "attention.wq", "gdp/query", GDP * DK, H, False),
    ("attn_k", "attention.wk", "gdp/key", GDP * UPDATES * DK, H, True),
    ("attn_v", "attention.wv", "gdp/value", GDP * UPDATES * DV, H, True),
    ("ssm_beta", "attention.w_beta", "gdp/beta", GDP * UPDATES, H, True),
    ("ssm_alpha", "attention.w_decay", "gdp/decay", GDP, H, False),
    ("attn_gate", "attention.wo_gate", "gdp/gate", GDP * DV, H, False),
    ("attn_output", "attention.wo", "gdp/output", H, GDP * DV, False),
]
ATTENTION_MATRICES = [
    ("attn_q", "attention.wq", "attention/query", HEADS * D, H, False),
    ("attn_k", "attention.wk", "attention/key", D, H, False),
    ("attn_v", "attention.wv", "attention/value", D, H, False),
    ("attn_output", "attention.wo", "attention/output", H, HEADS * D, False),
    ("indexer.attn_q_b", "attention.indexer.wq_b", "indexer/query", IX_HEADS * IX_DIM, H, False),
    ("indexer.attn_k", "attention.indexer.wk", "indexer/key", IX_DIM, H, False),
    ("indexer.proj", "attention.indexer.weights_proj", "indexer/weights", IX_HEADS, H, False),
]
MOE_MATRICES = [
    ("ffn_gate_inp", "gate", "moe/router", EXPERTS, H, False),
    ("ffn_latent_down", "routed_expert_down_proj", "moe/latent_down", LATENT, H, False),
    ("ffn_latent_up", "routed_expert_up_proj", "moe/latent_up", H, LATENT, False),
    ("ffn_up_shexp", "shared_experts.w1", "moe/shared_up", FE, H, False),
    ("ffn_down_shexp", "shared_experts.w2", "moe/shared_down", H, FE, False),
]
# UD-IQ2_XXS's formats, by tensor (its blk.0, blk.3 and blk.4); the rest F32 as published there.
MIXED = {
    "attn_q": Q.Q5_K, "attn_k": Q.Q4_K, "attn_v": Q.Q5_K, "attn_gate": Q.Q6_K, "ssm_alpha": Q.Q8_0,
    "ssm_beta": Q.Q8_0, "attn_output": Q.Q6_K, "indexer.attn_q_b": Q.Q6_K, "indexer.attn_k": Q.Q8_0,
    "ffn_latent_down": Q.Q8_0, "ffn_latent_up": Q.Q8_0, "ffn_up_shexp": Q.Q5_K, "ffn_down_shexp": Q.Q6_K,
    "ffn_up": Q.Q4_K, "ffn_down": Q.Q5_K, "ffn_up_exps": Q.IQ2_XXS, "ffn_down_exps": Q.IQ1_S,
    "token_embd": Q.Q4_K, "output": Q.Q5_K,
}


def tiled(rows: np.ndarray) -> np.ndarray:
    """llama.cpp's _reorder_updates: (heads, updates, dim) rows as (updates, heads, dim)."""
    return rows.reshape(GDP, UPDATES, -1, rows.shape[1]).transpose(1, 0, 2, 3).reshape(rows.shape)


def grouped(rows: np.ndarray) -> np.ndarray:
    return rows.reshape(UPDATES, GDP, -1, rows.shape[1]).transpose(1, 0, 2, 3).reshape(rows.shape)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, np.float64)))


def write(path: Path, seed: int, mixed: bool, twin: Path | None = None, mtp_only: bool = False,
          mixing: bool = False, past_one: bool = False, decay_min: bool = False) -> dict[str, np.ndarray]:
    """The GGUF (and with `twin` the checkpoint O it comes from); returns each parameter's values."""
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    g = G(path, "nemochonk", rng)
    g.q8_ggml = True
    o = Hf()
    expected: dict[str, np.ndarray] = {}
    w = g.writer
    w.add_block_count(len(BLOCKS) + (1 if mtp_only else 0))
    w.add_context_length(4096)
    w.add_embedding_length(H)
    w.add_head_count(HEADS)
    w.add_head_count_kv([1 if "*" in b else 0 for b in BLOCKS])
    w.add_feed_forward_length([FF if "-" in b else 0 for b in BLOCKS])
    w.add_key_length(D)
    w.add_value_length(D)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_layer_norm_eps(1e-6)
    w.add_expert_count(EXPERTS)
    w.add_expert_used_count(USED)
    w.add_expert_shared_count(1)
    w.add_expert_weights_scale(3.16)
    w.add_expert_weights_norm(True)
    w.add_uint32("nemochonk.expert_gating_func", 2)
    w.add_array("nemochonk.expert_feed_forward_length", [FE if "E" in b else 0 for b in BLOCKS])
    w.add_uint32("nemochonk.moe_latent_size", LATENT)
    w.add_uint32("nemochonk.attention.indexer.head_count", IX_HEADS)
    w.add_uint32("nemochonk.attention.indexer.key_length", IX_DIM)
    w.add_uint32("nemochonk.attention.indexer.top_k", TOP_K)
    w.add_ssm_conv_kernel(4)
    w.add_uint32("nemochonk.ssm.group_count", GDP)
    w.add_ssm_state_size(DK)
    w.add_ssm_time_step_rank(GDP)
    w.add_ssm_inner_size(GDP * DV)
    w.add_string("nemochonk.router_bias_space", "score")
    w.add_uint32("nemochonk.hyper_connection.count", 3)
    if decay_min:
        w.add_float32("nemochonk.ssm.decay_min", -4.0)
    if mtp_only:
        w.add_uint32("nemochonk.nextn_predict_layers", 1)
    tokens = [f"t{i}" for i in range(VOCAB)]
    tokens[6:12] = ["x", "9", "8", "x9", "98", "x8"]
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("tekken-num3")
    w.add_token_list(tokens)
    w.add_token_types([3] * 4 + [1] * (VOCAB - 4))
    w.add_token_merges(["x 9", "9 8", "x 8"])
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_add_bos_token(True)
    for key, value in (("temp", 1.0), ("top_p", 1.0), ("min_p", 0.005)):
        w.add_float32(f"general.sampling.{key}", value)
    w.add_chat_template("{{ bos_token }}{% for m in messages %}[INST]{{ m['content'] }}[/INST]{% endfor %}")

    def randn(*shape, scale=0.05, around=0.0):
        return bf16_round(rng.standard_normal(shape).astype(np.float32) * scale + np.float32(around))

    def matrix(name, native, parameter, rows, k, updates):
        kind = MIXED.get(re.sub(r"^blk\.\d+\.|\.weight$", "", name)) if mixed else None
        if kind is not None:
            g.quant(name, (rows, k), kind)
            expected[parameter] = grouped(g.values[name]) if updates else g.values[name]
            return
        values = randn(rows, k)
        g.f32(name, tiled(values) if updates else values) if mixed or "gate_inp" in name else \
            g.bf16(name, tiled(values) if updates else values)
        o.bf16(native, values)
        expected[parameter] = values

    def vector(name, native, parameter, values):
        g.f32(name, values)
        o.bf16(native, values)
        expected[parameter] = values

    def port(s, native, parameter):
        read, writes, keep = randn(3, scale=1.0), randn(3, scale=1.0, around=-2.0), randn(3, scale=1.0, around=4.0)
        read[1], writes[0], writes[2] = 21.0, 19.0, -36.0  # as the model has: 1 in binary32, and 2e-16
        gains = sigmoid(read)
        if past_one:
            gains[1] = 1.5
        mix = np.diag(1.0 - MAX_FORGET * sigmoid(-keep))
        if mixing:
            mix[0, 2] = 1e-3
        g.f32(s + "_read.weight", gains)
        g.f32(s + "_write.weight", 2.0 * sigmoid(writes))
        g.f32(s + "_mix.weight", mix)
        o.bf16(native + ".reader.read_logit", read)
        o.bf16(native + ".writer.write_logit", writes)
        o.bf16(native + ".writer.discount.retention_logit", keep)
        expected[parameter + "/read"], expected[parameter + "/write"] = read, writes
        expected[parameter + "/retention"] = keep

    if mtp_only:  # the block past the trunk, the embedding and the head: nothing of the trunk
        g.f32(f"blk.{len(BLOCKS)}.nextn.eh_proj.weight", randn(H, 2 * H))
    else:
        for i, block in enumerate(BLOCKS):
            s, n, p = f"blk.{i}.", f"layers.{AT[i]}.", f"text/layers/{AT[i]}/"
            port(s + "hc_attn", n + "attention_connection", p + "mixer_port")
            vector(s + "attn_norm.weight", n + "attention_norm.weight", p + "mixer_norm", randn(H, around=1.0))
            for name, native, parameter, *shape in GDP_MATRICES if "M" in block else ATTENTION_MATRICES:
                matrix(s + name + ".weight", n + native + ".weight", p + parameter, *shape)
            if "M" in block:
                taps = [randn(rows, 4) for rows in (GDP * DK, GDP * UPDATES * DK, GDP * UPDATES * DV)]
                g.f32(s + "ssm_conv1d.weight", np.concatenate([taps[0], tiled(taps[1]), tiled(taps[2])]))
                for name, values in zip("qkv", taps):
                    o.bf16(n + f"attention.{name}_conv1d.weight", values)
                expected[p + "gdp/conv_weight"] = np.concatenate(taps)
                a_log = randn(GDP, scale=0.5)
                g.f32(s + "ssm_a.weight", -np.exp(a_log.astype(np.float64)))
                o.bf16(n + "attention.decay.A_log", a_log)
                expected[p + "gdp/a_log"] = a_log
                vector(s + "ssm_dt.bias", n + "attention.decay.dt_bias", p + "gdp/dt_bias", randn(GDP))
                vector(s + "ssm_norm.weight", n + "attention.o_norm.weight", p + "gdp/output_norm",
                       randn(GDP * DV, around=1.0))
            else:
                for name, native, parameter, width in (
                        ("k_norm.weight", "k_norm.weight", "key_norm", IX_DIM),
                        ("k_norm.bias", "k_norm.bias", "key_norm_bias", IX_DIM),
                        ("q_norm.weight", "q_input_norm.weight", "query_input_norm", H),
                        ("q_norm.bias", "q_input_norm.bias", "query_input_norm_bias", H)):
                    vector(s + "indexer." + name, n + "attention.indexer." + native, p + "indexer/" + parameter,
                           randn(width))
            if len(block) == 1:
                continue
            f, fp = (f"layers.{AT[i] + 1}.", f"text/layers/{AT[i] + 1}/") if "-" in block else (n, p)
            port(s + "hc_ffn", f + "ffn_connection", fp + "ffn_port")
            vector(s + "ffn_norm.weight", f + "ffn_norm.weight", fp + "ffn_norm", randn(H, around=1.0))
            if "-" in block:
                matrix(s + "ffn_up.weight", f + "ffn.ffn.w1.weight", fp + "mlp/up", FF, H, False)
                matrix(s + "ffn_down.weight", f + "ffn.ffn.w2.weight", fp + "mlp/down", H, FF, False)
                continue
            read = randn(3, scale=1.0)
            g.f32(s + "hc_moe_read.weight", sigmoid(read))
            o.bf16(n + "shortcut_moe_reader.read_logit", read)
            expected[p + "shortcut_read"] = read
            vector(s + "ffn_pre_exp_norm.weight", n + "shortcut_moe_pre_norm.weight", p + "shortcut_norm",
                   randn(H, around=1.0))
            vector(s + "ffn_routed_norm.weight", n + "routed_expert_norm.weight", p + "moe/latent_norm",
                   randn(LATENT, around=1.0))
            vector(s + "exp_probs_b.bias", n + "router_biases", p + "moe/selection_bias", randn(EXPERTS))
            for name, native, parameter, *shape in MOE_MATRICES:
                matrix(s + name + ".weight", n + native + ".weight", p + parameter, *shape)
            for name, native, parameter, rows, k in (("ffn_up_exps", "w1", "up", FE, LATENT),
                                                     ("ffn_down_exps", "w2", "down", LATENT, FE)):
                if mixed:
                    g.quant(s + name + ".weight", (EXPERTS, rows, k), MIXED[name])
                    bank = g.values[s + name + ".weight"]
                else:
                    codes = rng.integers(0, 256, (EXPERTS, rows, k // 2), dtype=np.uint8)
                    exponents = rng.integers(118, 127, (EXPERTS, rows, k // 32), dtype=np.uint8)
                    w.add_tensor(s + name + ".weight", mxfp4_raw(codes, exponents), raw_dtype=Q.MXFP4)
                    bank = codes
                for e in range(EXPERTS):
                    expected[p + f"moe/experts/{e}/{parameter}"] = bank[e]
                    if not mixed:
                        o.put(n + f"experts.{e}.{native}.weight", "U8", codes[e])
                        o.put(n + f"experts.{e}.{native}.weight_scale", "U8", exponents[e])
        vector("output_norm.weight", "norm.weight", "text/final_norm", randn(H, around=1.0))
        read = randn(3, scale=1.0)
        g.f32("hc_head_read.weight", sigmoid(read))
        o.bf16("wide_residual_readout.read_logit", read)
        expected["text/readout"] = read
    matrix("token_embd.weight", "tok_embeddings.weight", "text/token_embedding", VOCAB, H, False)
    matrix("output.weight", "output.weight", "text/output_head", VOCAB, H, False)
    g.save(path.parent, files=False)
    if twin is not None:
        o.save(twin, {"architectures": ["NemoChonkForCausalLM"], "model_type": "nemochonk", "hidden_size": H,
                      "vocab_size": VOCAB, "max_position_embeddings": 4096, "tie_word_embeddings": False,
                      "mistral_params": PARAMS})
    return expected


def values_of(artifact, parameter: str) -> tuple[str, np.ndarray]:
    """A parameter's format, and its values (MXFP4: its codes)."""
    value, objects, data, offset = artifact
    formats, rows = set(), []
    for oid, begin, end in binding_parts(value, parameter):
        obj = objects[oid]
        kind, shape = obj["format"], obj["shape"]
        k = shape[-1] if len(shape) > 1 else 1
        begin, end = (0, int(np.prod(shape))) if begin is None else (begin, end)
        payload = data[offset + obj["offset"]:offset + obj["offset"] + obj["bytes"]]
        formats.add(kind)
        if kind == "bf16":
            rows.append(words_to_f32(np.frombuffer(payload, np.uint16)[begin:end]))
        elif kind == "fp32":
            rows.append(np.frombuffer(payload, np.float32)[begin:end])
        elif kind == "mxfp4":
            rows.append(np.frombuffer(payload, np.uint8)[begin // 2:end // 2])
        elif kind == "q8_g32_fp16":
            rows.append(dequantize_row_split(payload, kind, shape, dtype=torch.float32).numpy().reshape(-1)[begin:end])
        else:
            rows.append(kquant_rows(obj, payload, slice(begin // k, end // k)).reshape(-1))
    return "+".join(sorted(formats)), np.concatenate(rows)


def main() -> int:
    native = Path(sys.argv[1]).resolve()
    repository = Path(sys.argv[2] if len(sys.argv) > 2 else Path(__file__).resolve().parents[2])
    errors: list[str] = []

    def convert(model: Path, out: Path, *more: str):
        result = subprocess.run([str(native), f"--model={model}", f"--out={out}", *more], cwd=repository,
                                capture_output=True, text=True)
        return result.returncode, result.stdout + result.stderr

    def check(name: str, artifact, expected) -> dict[str, str]:
        """Every parameter against the values it was written from; returns the formats."""
        bound = set(artifact[0]["bindings"])
        if bound != set(expected):
            errors.append(f"{name}: bindings differ: {sorted(bound ^ set(expected))[:6]}")
        formats = {}
        for parameter in sorted(bound & set(expected)):
            formats[parameter], got = values_of(artifact, parameter)
            want = expected[parameter].reshape(-1)
            if formats[parameter] == "fp32" and got.shape == want.shape:
                if parameter.endswith(("read", "readout", "/write", "/retention")):
                    # A logit from its binary32 sigmoid: the gain must come back, whatever the logit.
                    got = sigmoid(got)
                    want = 1.0 - MAX_FORGET * sigmoid(-want) if parameter.endswith("/retention") else sigmoid(want)
                same = bool((np.abs(got.astype(np.float64) - want) < 4e-6 * np.abs(want)).all())
            else:
                same = got.shape == want.shape and np.array_equal(got, want)
            if not same:
                errors.append(f"{name}: {parameter} ({formats[parameter]}) does not hold the file's values")
        return formats

    with tempfile.TemporaryDirectory(prefix="ninferno-nemochonk-") as tmp:
        work = Path(tmp)
        # O's own words: the GGUF and the checkpoint convert to one model.
        expected = write(work / "bf16" / "model.gguf", 1, False, twin=work / "twin")
        code, said = convert(work / "bf16" / "model.gguf", work / "bf16.ninferno")
        twin_code, twin_said = convert(work / "twin", work / "twin.ninferno", "--recipe=nemochonk_published")
        if code or twin_code:
            print(said[-3000:], twin_said[-3000:], file=sys.stderr)
            return 1
        if "nemochonk_published" not in said:
            errors.append(f"bf16: the default recipe is not nemochonk_published: {said[-600:]}")
        ours, twin = directory(work / "bf16.ninferno"), directory(work / "twin.ninferno")
        mapper = ours[0].get("provenance", {}).get("gguf_mapper")
        if mapper != "nemochonk/1":
            errors.append(f"bf16: provenance gguf_mapper {mapper!r}, expected 'nemochonk/1'")
        formats = check("bf16", ours, expected)
        for parameter in expected:
            twin_kind, got = values_of(twin, parameter)
            if twin_kind != formats.get(parameter) or not np.array_equal(got, expected[parameter].reshape(-1)):
                errors.append(f"twin: {parameter} is {twin_kind} where the GGUF gives {formats.get(parameter)}, or "
                              "holds other values")
        for key in ("bindings", "uses"):
            if ours[0][key] != twin[0][key]:
                errors.append(f"bf16: {key} differ from the checkpoint's")
        config, reference = (a[0]["components"]["text"]["config"] for a in (ours, twin))
        if config["wide_residual"].pop("max_forget") != 1.0 or \
                reference["wide_residual"].pop("max_forget") != MAX_FORGET:
            errors.append("bf16: max_forget is not 1 (folded into the gains) against the checkpoint's 0.1")
        for c in (config, reference):  # binary32 in the metadata, decimal in params.json
            c["rms_norm_eps"] = float(np.float32(c["rms_norm_eps"]))
            c["indexer"]["norm_eps"] = float(np.float32(c["indexer"]["norm_eps"]))
            c["moe"]["routed_scaling_factor"] = float(np.float32(c["moe"]["routed_scaling_factor"]))
        if config != reference:
            errors.append(f"bf16: the text config differs from the checkpoint's:\n{config}\n{reference}")
        tokenizer, generation = (
            json.loads(ours[2][ours[3] + obj["offset"]:ours[3] + obj["offset"] + obj["bytes"]])
            for obj in (ours[1][f"resource/text/{name}"] for name in ("tokenizer.json", "generation_config.json")))
        sampling = {key: round(generation.get(key, -1.0), 6) for key in ("temperature", "top_p", "min_p")}
        if sampling != {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005} or generation.get("eos_token_id") != 2:
            errors.append(f"bf16: generation_config.json is {generation}")
        steps = tokenizer.get("pre_tokenizer", {}).get("pretokenizers", [])
        if not steps or steps[0].get("pattern", {}).get("Regex") != SPLIT or \
                tokenizer["model"].get("ignore_merges") is not True:
            errors.append(f"bf16: tokenizer.json does not split as tekken.json: {str(steps)[:400]}")

        # The formats of a small quantization: each matrix as the file has it.
        expected = write(work / "mixed" / "model.gguf", 2, True)
        code, said = convert(work / "mixed" / "model.gguf", work / "mixed.ninferno")
        if code:
            errors.append(f"mixed: conversion failed: {said[-1500:]}")
        else:
            formats = check("mixed", directory(work / "mixed.ninferno"), expected)
            for name, table in (("text/layers/0/", GDP_MATRICES), ("text/layers/3/", ATTENTION_MATRICES),
                                ("text/layers/5/", MOE_MATRICES + [("ffn_up_exps", "", "moe/experts/3/up"),
                                                                   ("ffn_down_exps", "", "moe/experts/0/down")])):
                for tensor, _, parameter, *_ in table:
                    kind = MIXED.get(tensor)
                    want = "bf16" if kind is None else "q8_g32_fp16" if kind == Q.Q8_0 else \
                        f"ggml_{kind.name.lower()}"
                    if formats.get(name + parameter) != want:
                        errors.append(f"mixed: {name}{parameter} is {formats.get(name + parameter)}, expected {want}")

        for name, options, word in (("mtp_only", {"mtp_only": True}, "MTP head alone"),
                                    ("mixing", {"mixing": True}, "mixes the streams"),
                                    ("past_one", {"past_one": True}, "not between 0 and 1"),
                                    ("decay_min", {"decay_min": True}, "decay_min")):
            write(work / name / "model.gguf", 3, False, **options)
            code, said = convert(work / name / "model.gguf", work / f"{name}.ninferno")
            if code == 0 or word not in said:
                errors.append(f"{name}: rc {code}, expected a refusal that says '{word}': {said[-400:]}")

    for error in errors:
        print("FAIL", error)
    print("nemochonk gguf:", "ok" if not errors else f"{len(errors)} failures")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
