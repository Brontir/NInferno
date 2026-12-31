#!/usr/bin/env python3
"""A small Hugging Face Qwen4 checkpoint (Qwen/Qwen4-35B-A3B-FP8's layout: BF16, block-scaled FP8
experts, the FP8 n-gram table in shards under one scale, int64 hash constants, the tokenizer in
tokenizer-compat/) converted by ninferno-convert: the artifact's names, its config, and the values
the conversion folds (norms 1 + w except the GDN norm, down / inject stacked, index_qk_proj split,
the MTP fc halves by columns, the table times its scale as q8_g32_fp16); and its llama.cpp twin
(a qwen4exp GGUF written as conversion/qwen4exp.py writes one: norms folded, value heads tiled,
merged and paired projections, -exp(A_log), the MTP block as block LAYERS) converted to the same
parameters, names, config and values. And the checkpoint in compressed-tensors NVFP4, its MTP block's
experts stacked in BF16 (kenwaylabs/Qwen4-35B-A3B-NVFP4's layout): run as published, word for word,
but for the MTP block, stored in Q8.

usage: synthetic_qwen4.py NINFERNO_CONVERT [REPOSITORY]   (exit 77: numpy/torch/gguf missing)
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

try:
    import numpy as np
    import torch
    import gguf  # noqa: F401
except ImportError as missing:
    print(f"NOT PREPARED: {missing} (tests/convert_native/requirements.txt)")
    sys.exit(77)

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from synthetic_gemma4 import VOCAB, resources  # noqa: E402
from artifact_directory import directory  # noqa: E402
from synthetic_gguf import G  # noqa: E402
import synthetic_scales as ss  # noqa: E402

H, LAYERS, HEADS, KV, HD = 128, 4, 2, 1, 64
NK, DK, NV, DV, TAPS = 2, 32, 4, 32, 4
EXPERTS, TOP, FFN, SHARED = 4, 2, 128, 128
STREAMS, RANK = 4, 32
IHEADS, IDIM, RATIO = 2, 32, 4
NGRAM, PER, PLE_TAPS = 3, 2, 4
PLE_HEADS = (NGRAM - 1) * PER
PLE_DIM = H // PLE_HEADS
SHARD_ROWS = (50, 50)
HC = STREAMS * H
TYPES = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]


def bf16(values):
    return torch.from_numpy(np.ascontiguousarray(values, np.float32)).to(torch.bfloat16)


class Checkpoint:
    def __init__(self, rng):
        self.rng = rng
        self.tensors = {}  # name -> (dtype, shape, bytes)
        self.values = {}   # name -> float32 values as the checkpoint stores them

    def put(self, name, dtype, shape, data):
        self.tensors[name] = (dtype, list(shape), data)

    def bf16(self, name, shape, scale=0.05):
        values = bf16(self.rng.normal(0, scale, shape)).float().numpy()
        self.put(name, "BF16", shape, bf16(values).view(torch.int16).numpy().tobytes())
        self.values[name] = values

    def f32(self, name, shape, scale=0.05):
        values = self.rng.normal(0, scale, shape).astype(np.float32)
        self.put(name, "F32", shape, values.tobytes())
        self.values[name] = values

    def fp8(self, name, shape):
        values = torch.from_numpy(self.rng.normal(0, 1, shape).astype(np.float32)).to(torch.float8_e4m3fn)
        self.put(name, "F8_E4M3", shape, values.view(torch.uint8).numpy().tobytes())
        self.values[name] = values.float().numpy()

    def i64(self, name, values):
        array = np.asarray(values, np.int64)
        self.put(name, "I64", array.shape, array.tobytes())

    def save(self, root: Path, config: dict):
        root.mkdir(parents=True)
        header, blobs, offset = {}, [], 0
        for name in sorted(self.tensors):
            dtype, shape, data = self.tensors[name]
            header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(data)]}
            blobs.append(data)
            offset += len(data)
        encoded = json.dumps(header).encode()
        encoded += b" " * (-len(encoded) % 8)
        (root / "model.safetensors").write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"".join(blobs))
        (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        # The tokenizers-library files under tokenizer-compat/, a tiktoken config at the top.
        compat = root / "tokenizer-compat"
        compat.mkdir()
        resources(compat)
        shutil.move(str(compat / "generation_config.json"), str(root / "generation_config.json"))
        (root / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "TikTokenTokenizer"}),
                                                    encoding="utf-8")


def mixer(c: Checkpoint, prefix: str, head: bool):
    c.bf16(prefix + "hc_norm.weight", [HC])
    c.bf16(prefix + "input_mix_weight_down.weight", [RANK, HC])
    c.bf16(prefix + "input_mix_weight_up.weight", [HC, RANK])
    if not head:
        c.bf16(prefix + "block_inject_weight.weight", [STREAMS, HC])


def block(c: Checkpoint, s: str, attends: bool, ple: bool):
    mixer(c, s + "attn_hyper_connection.", False)
    mixer(c, s + "mlp_hyper_connection.", False)
    if attends:
        a = s + "self_attn."
        c.bf16(a + "q_proj.weight", [2 * HEADS * HD, H])
        c.bf16(a + "k_proj.weight", [KV * HD, H])
        c.bf16(a + "v_proj.weight", [KV * HD, H])
        c.bf16(a + "o_proj.weight", [H, HEADS * HD])
        c.bf16(a + "q_norm.weight", [HD])
        c.bf16(a + "k_norm.weight", [HD])
        c.bf16(a + "indexer.index_qk_proj.weight", [(IHEADS + 1) * IDIM, H])
        c.bf16(a + "indexer.q_layernorm.weight", [IDIM])
        c.bf16(a + "indexer.k_layernorm.weight", [IDIM])
    else:
        l = s + "linear_attn."
        ch = 2 * NK * DK + NV * DV
        c.bf16(l + "in_proj_qkv.weight", [ch, H])
        c.bf16(l + "in_proj_z.weight", [NV * DV, H])
        c.bf16(l + "in_proj_a.weight", [NV, H])
        c.bf16(l + "in_proj_b.weight", [NV, H])
        c.bf16(l + "conv1d.weight", [ch, 1, TAPS])
        c.f32(l + "A_log", [NV])
        c.f32(l + "dt_bias", [NV])
        c.f32(l + "norm.weight", [DV])
        c.bf16(l + "out_proj.weight", [H, NV * DV])
    if ple:
        e = s + "ple."
        c.bf16(e + "key_proj.weight", [HC, H])
        c.bf16(e + "value_proj.weight", [H, H])
        for norm in ("norm_key", "norm_query", "norm_conv"):
            c.bf16(e + norm + ".weight", [HC])
        c.bf16(e + "conv1d.weight", [HC, 1, PLE_TAPS])
        t = e + "ple_embedding."
        for i, rows in enumerate(SHARD_ROWS):
            c.fp8(t + f"ngram_embedding.shard_{i}.weight", [rows, PLE_DIM])
        c.put(t + "ngram_embedding.weight_scale", "BF16", [1],
              bf16([0.0625]).view(torch.int16).numpy().tobytes())
        c.i64(t + "layer_multipliers", [1, 1000003, 999999937])
        c.i64(t + "ngram_heads_offsets", [25 * h for h in range(PLE_HEADS)])
        c.i64(t + "ngram_heads_vocab_sizes", [25] * PLE_HEADS)
    m = s + "mlp."
    c.bf16(m + "gate.weight", [EXPERTS, H])
    c.bf16(m + "shared_expert_gate.weight", [1, H])
    for e in range(EXPERTS):
        x = m + f"experts.{e}."
        for role, shape in (("gate_proj", [FFN, H]), ("up_proj", [FFN, H]), ("down_proj", [H, FFN])):
            c.fp8(x + role + ".weight", shape)
            c.put(x + role + ".weight_scale_inv", "F32", [1, 1], np.asarray([[0.01]], np.float32).tobytes())
    for role, shape in (("gate_proj", [SHARED, H]), ("up_proj", [SHARED, H]), ("down_proj", [H, SHARED])):
        c.bf16(m + "shared_expert." + role + ".weight", shape)


def build(root: Path) -> Checkpoint:
    c = Checkpoint(np.random.default_rng(7))
    t = "model.language_model."
    c.bf16(t + "embed_tokens.weight", [VOCAB, H])
    c.bf16("lm_head.weight", [VOCAB, H])
    mixer(c, t + "hyper_connection_mixer.", True)
    for i, kind in enumerate(TYPES):
        block(c, t + f"layers.{i}.", kind == "full_attention", i == 1)
    c.bf16("mtp.fc_embedding.weight", [H, H])
    c.bf16("mtp.fc_hidden.weight", [H, H])
    c.bf16("mtp.pre_fc_norm_embedding.weight", [H])
    c.bf16("mtp.pre_fc_norm_hidden.weight", [HC])
    mixer(c, "mtp.hyper_connection_mixer.", True)
    block(c, "mtp.layers.0.", True, False)
    text = {
        "model_type": "qwen4_moe_text", "hidden_size": H, "num_hidden_layers": LAYERS,
        "layer_types": TYPES, "num_attention_heads": HEADS, "num_key_value_heads": KV, "head_dim": HD,
        "max_position_embeddings": 65536, "vocab_size": VOCAB, "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
                            "mrope_section": [3, 3, 2], "mrope_interleaved": True},
        "linear_num_key_heads": NK, "linear_key_head_dim": DK, "linear_num_value_heads": NV,
        "linear_value_head_dim": DV, "linear_conv_kernel_dim": TAPS,
        "num_experts": EXPERTS, "num_experts_per_tok": TOP, "moe_intermediate_size": FFN,
        "shared_expert_intermediate_size": SHARED, "hidden_act": "silu", "attention_bias": False,
        "tie_word_embeddings": False, "output_gate_type": "sigmoid", "mtp_num_hidden_layers": 1,
        "hc_count": STREAMS, "hc_lowrank": RANK, "indexer_n_heads": IHEADS, "indexer_head_dim": IDIM,
        "indexer_budget": 64, "indexer_compress_ratio": RATIO, "ngram_size": NGRAM,
        "heads_per_ngram": PER, "ple_conv_kernel_size": PLE_TAPS, "ple_embed_dim": H,
        "ple_layer_ids": [2], "split_ngram_parts": len(SHARD_ROWS), "eos_token_id": 2,
    }
    config = {"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe",
              "image_token_id": 3, "tie_word_embeddings": False, "text_config": text,
              "quantization_config": {"quant_method": "fp8", "activation_scheme": "dynamic",
                                      "weight_block_size": [128, 128]}}
    c.save(root, config)
    return c


def pack_nvfp4(c: Checkpoint) -> dict[str, str]:
    """The trunk's GDN, attention and MoE projections of `c` as compressed-tensors NVFP4 words, a
    divisor a matrix, and the MTP block's experts as one BF16 tensor a role, gate rows above up
    rows. Returns the artifact's parameters by the prefixes they are read from."""
    pairs = {}
    leaves = ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj",
              *(f"self_attn.{x}_proj" for x in "qkvo"),
              *(f"mlp.{who}.{x}_proj" for who in ("shared_expert", *(f"experts.{e}" for e in range(EXPERTS)))
                for x in ("gate", "up", "down"))]
    number = 0
    for i in range(LAYERS):
        for leaf in leaves:
            stem = f"model.language_model.layers.{i}.{leaf}"
            if stem + ".weight" not in c.tensors:
                continue
            rows, k = c.tensors.pop(stem + ".weight")[1]
            c.tensors.pop(stem + ".weight_scale_inv", None)
            codes = c.rng.integers(0, 256, (rows, k // 2), dtype=np.uint8)
            scales = c.rng.integers(0, 0x7F, (rows, k // 16), dtype=np.uint8)
            c.put(stem + ".weight_packed", "U8", codes.shape, codes.tobytes())
            c.put(stem + ".weight_scale", "F8_E4M3", scales.shape, scales.tobytes())
            for name, value in (("weight", 2.0 ** (number % 5 + 1)), ("input", 2.0 ** (number % 3))):
                c.put(f"{stem}.{name}_global_scale", "F32", [1], np.float32(value).tobytes())
            number += 1
            parameter = f"text/layers/{i}/" + (
                leaf.replace("mlp.", "moe/").replace("shared_expert.", "shared/").replace("experts.", "experts/")
                .replace(".", "/").replace("_proj", ""))
            if leaf.startswith("mlp."):
                pairs[parameter] = stem
            elif leaf in ("linear_attn.in_proj_z", "linear_attn.out_proj"):
                pairs[f"text/layers/{i}/gdn/" + ("z" if leaf.endswith("z") else "output")] = stem
    m = "mtp.layers.0.mlp.experts."
    for e in range(EXPERTS):
        for role in ("gate_proj", "up_proj", "down_proj"):
            del c.tensors[f"{m}{e}.{role}.weight"], c.tensors[f"{m}{e}.{role}.weight_scale_inv"]
    c.bf16(m + "gate_up_proj", [EXPERTS, 2 * FFN, H])
    c.bf16(m + "down_proj", [EXPERTS, H, FFN])
    return pairs


def packed_case(native: Path, repository: Path, tmp: Path) -> list[str]:
    root, out, errors = tmp / "nvfp4", tmp / "nvfp4.ninferno", []
    c = build(tmp / "nvfp4-from")
    pairs = pack_nvfp4(c)
    config = json.loads((tmp / "nvfp4-from" / "config.json").read_text(encoding="utf-8"))
    config["quantization_config"] = {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"}
    c.save(root, config)
    run = subprocess.run([str(native), f"--model={root}", f"--out={out}", "--components=text,mtp"],
                         cwd=repository, capture_output=True, text=True)
    if run.returncode:
        return ["NVFP4 checkpoint: conversion failed\n" + run.stderr[-3000:]]
    value, objects, data, offset = directory(out)
    if value["provenance"]["recipe"] != "qwen4_published":
        errors.append(f"NVFP4 checkpoint: recipe {value['provenance']['recipe']}, not qwen4_published")
    errors += ss.same_values(ss.Artifact(out), c.tensors, "ct", pairs, "")
    # The MoE op reads a layer's bank, and the shared gate over its up, as one plane.
    for i in range(LAYERS):
        x = f"text/layers/{i}/moe/"
        for what, names in (("gate / up bank", [f"{x}experts/{e}/{r}" for e in range(EXPERTS) for r in ("gate", "up")]),
                            ("down bank", [f"{x}experts/{e}/down" for e in range(EXPERTS)]),
                            ("shared gate / up", [x + "shared/gate", x + "shared/up"])):
            planes = {p["object"] for n in names for p in value["bindings"][n].get("parts", [value["bindings"][n]])}
            if len(planes) != 1:
                errors.append(f"NVFP4 checkpoint: layer {i}'s {what} lies in {len(planes)} planes")
    stacked = c.values["mtp.layers.0.mlp.experts.gate_up_proj"]
    for e in range(EXPERTS):
        for role, want in (("gate", stacked[e, :FFN]), ("up", stacked[e, FFN:]),
                           ("down", c.values["mtp.layers.0.mlp.experts.down_proj"][e])):
            got, formats = values_of(value, objects, data, offset, f"mtp/layers/0/moe/experts/{e}/{role}")
            # Q8 in groups of 32: within half a step of each group's largest value (its scale in FP16).
            want = np.asarray(want, np.float32)
            groups = np.abs(want.reshape(want.shape[0], -1, 32)).max(axis=2, keepdims=True)
            step = np.broadcast_to(groups / 127, (want.shape[0], want.shape[1] // 32, 32)).reshape(-1)
            if formats != ["q8_g32_fp16"] or not np.all(np.abs(got - want.reshape(-1)) <= 0.52 * step + 1e-7):
                errors.append(f"NVFP4 checkpoint: MTP expert {e} {role} differs ({formats})")
    print(f"NVFP4 checkpoint: {len(pairs)} matrices, {'ok' if not errors else 'FAILED'}")
    return errors


def tiled(values, dim, head_dim):
    """llama.cpp's _reorder_v_heads: grouped-by-key-head value heads to tiled, along `dim`."""
    shape = list(values.shape)
    out = values.reshape(shape[:dim] + [NK, NV // NK, head_dim] + shape[dim + 1:])
    return np.ascontiguousarray(np.swapaxes(out, dim, dim + 1)).reshape(shape)


def build_gguf(c: Checkpoint, root: Path, apart: bool = False):
    """The checkpoint as llama.cpp's qwen4exp converter writes it, and what its tensors decode to.
    `apart`: the halves of a merged projection in two encodings, as unsloth ships
    Qwen3.8-Flash-Next's: every mixer's down and inject rows (BF16 / F32), a GDN's q, k, v and its
    z (BF16 / Q8_0); and a shared expert's gate and up (Q8_0 / BF16), as ISTA-DASLab does."""
    root.mkdir(parents=True)
    path = root / "qwen4.gguf"
    g = G(path, "qwen4exp", np.random.default_rng(3))
    g.q8_ggml = True
    v, t, a = c.values, "model.language_model.", "qwen4exp."
    w = g.writer
    for key, value in (("block_count", LAYERS + 1), ("context_length", 65536), ("embedding_length", H),
                       ("attention.head_count", HEADS), ("attention.head_count_kv", KV),
                       ("expert_count", EXPERTS), ("expert_used_count", TOP), ("attention.key_length", HD),
                       ("attention.value_length", HD), ("expert_feed_forward_length", FFN),
                       ("expert_shared_feed_forward_length", SHARED), ("nextn_predict_layers", 1),
                       ("ssm.conv_kernel", TAPS), ("ssm.state_size", DK), ("ssm.group_count", NK),
                       ("ssm.time_step_rank", NV), ("ssm.inner_size", NV * DV), ("full_attention_interval", 4),
                       ("rope.dimension_count", HD // 4), ("hyper_connection.count", STREAMS),
                       ("hyper_connection.low_rank", RANK), ("attention.indexer.head_count", IHEADS),
                       ("attention.indexer.key_length", IDIM), ("attention.indexer.top_k", 64),
                       ("ple.ngram_size", NGRAM), ("ple.heads_per_ngram", PER), ("ple.conv_kernel", PLE_TAPS),
                       ("ple.eos_token_id", 2), ("ple.image_token_id", 3),
                       ("embedding_length_per_layer_input", PLE_DIM)):
        w.add_uint32(a + key, value)
    w.add_float32(a + "rope.freq_base", 10000000.0)
    w.add_float32(a + "attention.layer_norm_rms_epsilon", 1e-6)
    w.add_array(a + "rope.dimension_sections", [3, 3, 2, 0])
    w.add_array(a + "attention.recurrent_layers", [k == "linear_attention" for k in TYPES] + [False])
    w.add_array(a + "attention.compress_ratios", [RATIO if k == "full_attention" else 0 for k in TYPES] + [RATIO])
    w.add_array(a + "ple.layers", [1])
    w.add_array(a + "ple.layer_multipliers", [1, 1000003, 999999937])
    w.add_array(a + "ple.head_offsets", [25 * h for h in range(PLE_HEADS)])
    w.add_array(a + "ple.head_vocab_sizes", [25] * PLE_HEADS)

    def norm(name, hf):  # llama.cpp folds 1 + w
        g.f32(name, (1 + v[hf]).astype(np.float32))

    def fp8_bank(prefix, role):
        return np.stack([v[prefix + f"experts.{e}.{role}.weight"] * np.float32(0.01) for e in range(EXPERTS)])

    def block(s, p, attends, ple, merged):
        for site, hf in (("hc_attn", "attn_hyper_connection."), ("hc_ffn", "mlp_hyper_connection.")):
            x = p + hf
            norm(s + site + "_norm.weight", x + "hc_norm.weight")
            down, inject = v[x + "input_mix_weight_down.weight"], v[x + "block_inject_weight.weight"]
            if apart:
                g.bf16(s + site + "_down.weight", down)
                g.f32(s + site + "_inject.weight", inject.astype(np.float32))
            elif merged:
                g.bf16(s + site + "_down_inject.weight", np.concatenate([down, inject]))
            else:
                g.bf16(s + site + "_down.weight", down)
                g.bf16(s + site + "_inject.weight", inject)
            g.bf16(s + site + "_up.weight", v[x + "input_mix_weight_up.weight"])
        if attends:
            x = p + "self_attn."
            for gname, role in (("attn_q", "q_proj"), ("attn_k", "k_proj"), ("attn_v", "v_proj"),
                                ("attn_output", "o_proj")):
                g.bf16(s + gname + ".weight", v[x + role + ".weight"])
            norm(s + "attn_q_norm.weight", x + "q_norm.weight")
            norm(s + "attn_k_norm.weight", x + "k_norm.weight")
            qk = v[x + "indexer.index_qk_proj.weight"]
            g.bf16(s + "indexer.q_proj.weight", qk[:IHEADS * IDIM])
            g.bf16(s + "indexer.k_proj.weight", qk[IHEADS * IDIM:])
            norm(s + "indexer.q_norm.weight", x + "indexer.q_layernorm.weight")
            norm(s + "indexer.k_norm.weight", x + "indexer.k_layernorm.weight")
        else:
            x = p + "linear_attn."
            kg = NK * DK
            qkv = v[x + "in_proj_qkv.weight"]
            qkv = np.concatenate([qkv[:2 * kg], tiled(qkv[2 * kg:], 0, DV)])
            z = tiled(v[x + "in_proj_z.weight"], 0, DV)
            beta, alpha = tiled(v[x + "in_proj_b.weight"], 0, 1), tiled(v[x + "in_proj_a.weight"], 0, 1)
            if merged and not apart:
                g.bf16(s + "attn_qkv_gate.weight", np.concatenate([qkv, z]))
                g.bf16(s + "ssm_beta_alpha.weight", np.concatenate([beta, alpha]))
            else:
                g.bf16(s + "attn_qkv.weight", qkv)
                if apart:
                    g.quant(s + "attn_gate.weight", z.shape, gguf.GGMLQuantizationType.Q8_0)
                else:
                    g.bf16(s + "attn_gate.weight", z)
                g.bf16(s + "ssm_beta.weight", beta)
                g.bf16(s + "ssm_alpha.weight", alpha)
            g.bf16(s + "ssm_out.weight", tiled(v[x + "out_proj.weight"], 1, DV))
            g.f32(s + "ssm_norm.weight", v[x + "norm.weight"])
            conv = v[x + "conv1d.weight"][:, 0]
            g.f32(s + "ssm_conv1d.weight", np.concatenate([conv[:2 * kg], tiled(conv[2 * kg:], 0, DV)]))
            g.f32(s + "ssm_a", tiled(-np.exp(v[x + "A_log"].astype(np.float64)).astype(np.float32), 0, 1))
            g.f32(s + "ssm_dt.bias", tiled(v[x + "dt_bias"], 0, 1))
        if ple:
            x = p + "ple."
            g.bf16(s + "ple_key.weight", v[x + "key_proj.weight"])
            g.bf16(s + "ple_value.weight", v[x + "value_proj.weight"])
            for n in ("norm_key", "norm_query", "norm_conv"):
                norm(s + "ple_" + n + ".weight", x + n + ".weight")
            # F16, as unsloth's files store it
            conv = v[x + "conv1d.weight"][:, 0].astype(np.float16)
            g.writer.add_tensor(s + "ple_conv1d.weight", conv)
            g.values[s + "ple_conv1d.weight"] = conv.astype(np.float32)
        x = p + "mlp."
        g.bf16(s + "ffn_gate_inp.weight", v[x + "gate.weight"])
        g.f32(s + "ffn_gate_inp_shexp.weight", v[x + "shared_expert_gate.weight"].reshape(-1))  # 1-D
        for gname, role in (("ffn_gate_shexp", "gate_proj"), ("ffn_up_shexp", "up_proj"),
                            ("ffn_down_shexp", "down_proj")):
            values = v[x + "shared_expert." + role + ".weight"]
            if apart and role == "gate_proj":
                g.quant(s + gname + ".weight", values.shape, gguf.GGMLQuantizationType.Q8_0)
            else:
                g.bf16(s + gname + ".weight", values)
        for gname, role in (("ffn_gate_exps", "gate_proj"), ("ffn_up_exps", "up_proj"),
                            ("ffn_down_exps", "down_proj")):
            g.bf16(s + gname + ".weight", fp8_bank(x, role))

    g.bf16("token_embd.weight", v[t + "embed_tokens.weight"])
    g.bf16("output.weight", v["lm_head.weight"])
    norm("output_hc_norm.weight", t + "hyper_connection_mixer.hc_norm.weight")
    g.bf16("output_hc_down.weight", v[t + "hyper_connection_mixer.input_mix_weight_down.weight"])
    g.bf16("output_hc_up.weight", v[t + "hyper_connection_mixer.input_mix_weight_up.weight"])
    table = np.concatenate([v[t + f"layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"]
                            for i in range(len(SHARD_ROWS))]) * np.float32(0.0625)
    g.bf16("per_layer_token_embd.weight", table)
    for i, kind in enumerate(TYPES):
        block(f"blk.{i}.", t + f"layers.{i}.", kind == "full_attention", i == 1, merged=i % 2 == 0)
    m = f"blk.{LAYERS}."
    block(m, "mtp.layers.0.", True, False, merged=False)
    g.bf16(m + "nextn.eh_proj.weight", np.concatenate([v["mtp.fc_embedding.weight"], v["mtp.fc_hidden.weight"]], 1))
    norm(m + "nextn.enorm.weight", "mtp.pre_fc_norm_embedding.weight")
    norm(m + "nextn.hnorm.weight", "mtp.pre_fc_norm_hidden.weight")
    norm(m + "nextn.hc_head_norm.weight", "mtp.hyper_connection_mixer.hc_norm.weight")
    g.bf16(m + "nextn.hc_head_down.weight", v["mtp.hyper_connection_mixer.input_mix_weight_down.weight"])
    g.bf16(m + "nextn.hc_head_up.weight", v["mtp.hyper_connection_mixer.input_mix_weight_up.weight"])
    g.save(root)
    return path, g.values


def values_of(value, objects, data, offset, parameter):
    from tools.artifact.codecs.direct import decode_direct
    from tools.artifact.codecs.row_split import dequantize_row_split
    b = value["bindings"][parameter]
    parts = b["parts"] if "parts" in b else [{"object": b["object"], "range": b.get("range")}]
    out = []
    for p in parts:
        o = objects[p["object"]]
        words = data[offset + o["offset"]:offset + o["offset"] + o["bytes"]]
        if o["format"] in ("bf16", "fp32"):
            full = decode_direct(words, o["format"], o["shape"]).float().numpy().reshape(-1)
        else:
            full = dequantize_row_split(words, o["format"], o["shape"], dtype=torch.float32).numpy().reshape(-1)
        begin, end = p.get("range") or (0, full.size)
        out.append(full[begin:end])
    return np.concatenate(out), [objects[p["object"]]["format"] for p in parts]


def main() -> int:
    native = Path(sys.argv[1]).resolve()
    repository = Path(sys.argv[2] if len(sys.argv) > 2 else Path(__file__).resolve().parents[2])
    errors = []
    with tempfile.TemporaryDirectory(prefix="ninferno-qwen4-") as tmp:
        root = Path(tmp) / "hf"
        c = build(root)
        out = Path(tmp) / "qwen4.ninferno"
        run = subprocess.run([str(native), f"--model={root}", f"--out={out}", "--components=text,mtp",
                              "--recipe=qwen4_published"],
                             cwd=repository, capture_output=True, text=True)
        if run.returncode:
            print("conversion failed\n" + run.stderr[-3000:])
            return 1
        value, objects, data, offset = directory(out)
        config = value["components"]["text"]["config"]
        for key, want in (("model_type", "qwen4_moe_text"), ("hc_low_rank", RANK), ("index_topk", 64),
                          ("compress_ratios", [0, 0, 0, RATIO, RATIO]), ("ple_layers", [1]),
                          ("ple_table_rows", sum(SHARD_ROWS)), ("ple_dim", PLE_DIM),
                          ("ple_eos_token_id", 2), ("ple_image_token_id", 3),
                          ("ple_head_offsets", [0, 25, 50, 75]),
                          ("ple_layer_multipliers", [1, 1000003, 999999937]),
                          ("linear_output_gate", "sigmoid")):
            if config.get(key) != want:
                errors.append(f"config {key}: {config.get(key)} != {want}")
        # --components=text drops the MTP block and its compress ratio with it (#1590, review).
        trunk_out = Path(tmp) / "qwen4-text.ninferno"
        run = subprocess.run([str(native), f"--model={root}", f"--out={trunk_out}", "--components=text",
                              "--recipe=qwen4_published"],
                             cwd=repository, capture_output=True, text=True)
        if run.returncode:
            errors.append("text-only conversion failed\n" + run.stderr[-3000:])
        else:
            tconfig = directory(trunk_out)[0]["components"]["text"]["config"]
            if tconfig.get("compress_ratios") != [0, 0, 0, RATIO] or "mtp_num_hidden_layers" in tconfig:
                errors.append(f"text-only: compress_ratios {tconfig.get('compress_ratios')}, "
                              f"mtp_num_hidden_layers {tconfig.get('mtp_num_hidden_layers')}")
        names = set(value["bindings"])
        for name in ("text/token_embedding", "text/output_head", "text/hc_head/down", "text/ple_table",
                     "text/layers/1/ple/convolution", "text/layers/3/indexer/query",
                     "text/layers/0/gdn/a_log", "text/layers/0/moe/experts/3/down",
                     "mtp/input_projection", "mtp/hc_head/up", "mtp/layers/0/indexer/key_norm"):
            if name not in names:
                errors.append(f"missing parameter {name}")
        if "text/ple_table_scale" in names:
            errors.append("an HF table keeps no scale parameter")

        def check(parameter, want, what, tolerance=0.0):
            got, formats = values_of(value, objects, data, offset, parameter)
            want = np.asarray(want, np.float32).reshape(-1)
            if got.shape != want.shape:
                errors.append(f"{what}: {got.shape} != {want.shape} ({formats})")
                return
            gap = float(np.abs(got - want).max())
            if gap > tolerance:
                errors.append(f"{what}: off by {gap} ({formats})")

        t = "model.language_model."
        v = c.values
        check("text/hc_head/norm", 1 + v[t + "hyper_connection_mixer.hc_norm.weight"], "hc norm 1 + w")
        check("text/layers/0/gdn/norm", v[t + "layers.0.linear_attn.norm.weight"], "gdn norm as stored")
        check("text/layers/3/attention/query_norm", 1 + v[t + "layers.3.self_attn.q_norm.weight"],
              "q_norm 1 + w")
        check("text/layers/1/ple/norm_conv", 1 + v[t + "layers.1.ple.norm_conv.weight"], "ple norm 1 + w")
        check("mtp/hidden_norm", 1 + v["mtp.pre_fc_norm_hidden.weight"], "mtp hidden norm 1 + w")
        check("text/layers/3/indexer/key_norm", 1 + v[t + "layers.3.self_attn.indexer.k_layernorm.weight"],
              "indexer norm 1 + w")
        a = t + "layers.3.attn_hyper_connection."
        check("text/layers/3/hc_attention/down_inject",
              np.concatenate([v[a + "input_mix_weight_down.weight"], v[a + "block_inject_weight.weight"]]),
              "down / inject stacked")
        qk = v[t + "layers.3.self_attn.indexer.index_qk_proj.weight"]
        check("text/layers/3/indexer/query", qk[:IHEADS * IDIM], "indexer query rows")
        check("text/layers/3/indexer/key", qk[IHEADS * IDIM:], "indexer key rows")
        halves = np.concatenate([v["mtp.fc_embedding.weight"], v["mtp.fc_hidden.weight"]], axis=1)
        check("mtp/input_projection", halves, "mtp fc halves by columns (in Q8)",
              0.52 / 127 * float(np.abs(halves).max()))
        check("text/layers/0/gdn/convolution",
              np.transpose(v[t + "layers.0.linear_attn.conv1d.weight"], (2, 0, 1)), "gdn conv taps-major")
        check("text/layers/1/ple/convolution",
              v[t + "layers.1.ple.conv1d.weight"][:, 0], "ple conv channel-major (conv[k + 4 c])")
        table = np.concatenate([v[t + f"layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"]
                                for i in range(len(SHARD_ROWS))]) * 0.0625
        groups = np.abs(table.reshape(-1, 32)).max(axis=1, keepdims=True)
        bound = float((groups * (1.0 / 127 + 2.0 ** -8)).max()) + 1e-6
        check("text/ple_table", table, "engram table times its scale (q8)", bound)
        _, formats = values_of(value, objects, data, offset, "text/ple_table")
        if formats != ["q8_g32_fp16"]:
            errors.append(f"engram table stored as {formats}, not q8_g32_fp16")
        resources_of = json.dumps(value["components"]["text"].get("resources", {}))
        if "tokenizer" not in resources_of:
            errors.append("no tokenizer resources")

        # The llama.cpp twin: the same parameters and config, the same values (the experts and the
        # table within the FP8 / Q8 encodings the checkpoint path keeps; A_log through -exp).
        gguf_file, _ = build_gguf(c, Path(tmp) / "gguf")
        twin = Path(tmp) / "qwen4-gguf.ninferno"
        run = subprocess.run([str(native), f"--model={gguf_file}", f"--out={twin}", "--components=text,mtp"],
                             cwd=repository, capture_output=True, text=True)
        if run.returncode:
            errors.append("GGUF twin conversion failed\n" + run.stderr[-3000:])
        else:
            gv, gobjects, gdata, goffset = directory(twin)
            gconfig = gv["components"]["text"]["config"]
            for key in ("layer_types", "compress_ratios", "hc_count", "hc_low_rank", "index_n_heads",
                        "index_head_dim", "index_topk", "ple_layers", "ple_ngram_size", "ple_heads_per_ngram",
                        "ple_conv_kernel", "ple_eos_token_id", "ple_image_token_id", "ple_dim",
                        "ple_layer_multipliers", "ple_head_offsets", "ple_head_vocab_sizes", "ple_table_rows",
                        "num_attention_heads", "num_key_value_heads", "head_dim", "linear_output_gate",
                        "mtp_num_hidden_layers", "tie_word_embeddings", "rope_parameters"):
                if gconfig.get(key) != config.get(key):
                    errors.append(f"GGUF twin config {key}: {gconfig.get(key)} != {config.get(key)}")
            gnames = set(gv["bindings"])
            if gnames != names:
                errors.append(f"GGUF twin parameters differ: only GGUF {sorted(gnames - names)[:6]}, "
                              f"only HF {sorted(names - gnames)[:6]}")
            plain = ("bf16", "fp32")
            compared = 0
            for name in sorted(names & gnames):
                theirs, tformats = values_of(gv, gobjects, gdata, goffset, name)
                if not all(f in plain for f in tformats):
                    continue
                if "/experts/" in name:
                    continue  # FP8 blocks kept on the checkpoint path, BF16 in the twin
                ours, oformats = values_of(value, objects, data, offset, name)
                if ours.shape != theirs.shape:
                    errors.append(f"GGUF twin {name}: {theirs.shape} != {ours.shape}")
                    continue
                gap = float(np.abs(ours - theirs).max()) if ours.size else 0.0
                if name == "text/ple_table":
                    limit = bound
                elif name.endswith("/ple/convolution"):
                    limit = 1e-4 * float(np.abs(ours).max())  # F16 in the twin
                elif name.endswith("/a_log"):
                    limit = 1e-5 * float(np.abs(ours).max() + 1)
                elif name.startswith("mtp/") and oformats == ["q8_g32_fp16"]:
                    # The checkpoint path stores the MTP block in Q8, the GGUF path keeps its BF16.
                    limit = 0.52 / 127 * float(np.abs(theirs).max())
                else:
                    limit = 0.0
                compared += 1
                if gap > limit:
                    errors.append(f"GGUF twin {name}: off by {gap} ({oformats} vs {tformats})")
            print(f"GGUF twin: {compared} of {len(gnames)} parameters compared by value")

        # The halves in two encodings (#1590): each kept as stored, down the low-rank rows alone and
        # the inject rows FP32 beside it, z in Q8 beside q, k and v, the shared gate in Q8 beside up.
        apart_file, stored = build_gguf(c, Path(tmp) / "gguf-apart", apart=True)
        apart = Path(tmp) / "qwen4-apart.ninferno"
        run = subprocess.run([str(native), f"--model={apart_file}", f"--out={apart}", "--components=text,mtp"],
                             cwd=repository, capture_output=True, text=True)
        if run.returncode:
            errors.append("apart GGUF conversion failed\n" + run.stderr[-3000:])
        else:
            av, aobjects, adata, aoffset = directory(apart)
            anames = set(av["bindings"])
            merged_left = sorted(n for n in anames if n.endswith("/down_inject"))
            if merged_left:
                errors.append(f"apart GGUF: merged projections left {merged_left[:4]}")
            a = t + "layers.3.attn_hyper_connection."
            q = v[t + "layers.0.linear_attn.in_proj_qkv.weight"]
            # NK == NV / NK: the tiled order is its own inverse.
            z = tiled(stored["blk.0.attn_gate.weight"], 0, DV)
            shared = t + "layers.0.mlp.shared_expert."
            for name, want, fmt in (("text/layers/3/hc_attention/down", v[a + "input_mix_weight_down.weight"], "bf16"),
                                    ("text/layers/3/hc_attention/inject", v[a + "block_inject_weight.weight"], "fp32"),
                                    ("text/layers/0/gdn/query", q[:NK * DK], "bf16"),
                                    ("text/layers/0/gdn/value", q[2 * NK * DK:], "bf16"),
                                    ("text/layers/0/gdn/z", z, "q8_g32_fp16"),
                                    ("text/layers/0/moe/shared/gate", stored["blk.0.ffn_gate_shexp.weight"],
                                     "q8_g32_fp16"),
                                    ("text/layers/0/moe/shared/up", v[shared + "up_proj.weight"], "bf16")):
                got, formats = values_of(av, aobjects, adata, aoffset, name)
                want = np.asarray(want, np.float32).reshape(-1)
                if formats != [fmt]:
                    errors.append(f"apart GGUF {name}: stored as {formats}, not {fmt}")
                if got.shape != want.shape or float(np.abs(got - want).max()) > 0.0:
                    errors.append(f"apart GGUF {name}: values differ from the checkpoint's")
            if "mtp/layers/0/hc_ffn/inject" not in anames:
                errors.append("apart GGUF: the MTP block's inject rows not kept apart")

        errors += packed_case(native, repository, Path(tmp))

        # The consumer recipes: the default for the checkpoint (qwen4_q4: the rest Q6), qwen4_q4_q8
        # and qwen4_nvfp4 (the rest Q8).
        for recipe in (None, "qwen4_q4_q8", "qwen4_nvfp4"):
            label = recipe or "default"
            own = Path(tmp) / f"qwen4-{label}.ninferno"
            args = [str(native), f"--model={root}", f"--out={own}", "--components=text,mtp"]
            run = subprocess.run(args + ([f"--recipe={recipe}"] if recipe else []), cwd=repository,
                                 capture_output=True, text=True)
            if run.returncode:
                errors.append(f"{label} conversion failed\n" + run.stderr[-3000:])
                continue
            ov, oobjects, odata, ooffset = directory(own)
            if ov.get("provenance", {}).get("recipe") != (recipe or "qwen4_q4"):
                errors.append(f"{label}: recipe {ov.get('provenance', {}).get('recipe')}")
            if not ov.get("provenance", {}).get("maintainer_quantize"):
                errors.append(f"{label}: not recorded as NInferno's own quantization")
            if set(ov["bindings"]) != names:
                errors.append(f"{label}: other parameters than qwen4_published's")

            def formats_of(parameter):
                b = ov["bindings"][parameter]
                parts = b["parts"] if "parts" in b else [{"object": b["object"]}]
                return {oobjects[p["object"]]["format"] for p in parts}

            expert = "nvfp4" if recipe == "qwen4_nvfp4" else "q4_g64_fp16"
            rest = "q8_g32_fp16" if recipe else "q6_g64_fp16"
            for parameter, want in (("text/layers/0/moe/experts/1/gate", expert),
                                    ("text/layers/3/moe/experts/0/down", expert),
                                    ("mtp/layers/0/moe/experts/2/up", expert),
                                    ("text/layers/0/gdn/query", rest),
                                    ("text/layers/3/attention/output", rest),
                                    ("text/layers/3/hc_ffn/down_inject", "q8_g32_fp16"),
                                    ("text/layers/1/ple/key", rest),
                                    ("text/layers/0/moe/shared/down", rest),
                                    ("text/token_embedding", rest),
                                    ("text/layers/3/hc_ffn/up", "q8_g32_fp16"),  # K 32: no Q6 groups
                                    ("text/output_head", "q6_g64_fp16"),
                                    ("text/ple_table", "q8_g32_fp16"),
                                    ("text/layers/0/moe/router", "bf16"),
                                    ("text/layers/0/gdn/a_projection", "bf16"),
                                    ("text/hc_head/norm", "fp32")):
                if formats_of(parameter) != {want}:
                    errors.append(f"{label}: {parameter} stored as {formats_of(parameter)}, not {want}")
            if recipe is None:
                # Values: the experts within a Q4 step of the FP8 decode, a Q8 projection within its.
                x = t + "layers.0.mlp.experts.1.gate_proj.weight"
                want = v[x] * np.float32(0.01)
                got, _ = values_of(ov, oobjects, odata, ooffset, "text/layers/0/moe/experts/1/gate")
                groups = np.abs(want.reshape(-1, 64)).max(axis=1, keepdims=True)
                limit = float((groups * (1.0 / 7 + 2.0 ** -8)).max()) + 1e-6
                if float(np.abs(got - want.reshape(-1)).max()) > limit:
                    errors.append(f"default: expert values off by {float(np.abs(got - want.reshape(-1)).max())}")
                a = t + "layers.3.attn_hyper_connection."
                want = np.concatenate([v[a + "input_mix_weight_down.weight"], v[a + "block_inject_weight.weight"]])
                got, _ = values_of(ov, oobjects, odata, ooffset, "text/layers/3/hc_attention/down_inject")
                groups = np.abs(want.reshape(-1, 32)).max(axis=1, keepdims=True)
                limit = float((groups * (1.0 / 127 + 2.0 ** -8)).max()) + 1e-6
                if float(np.abs(got - want.reshape(-1)).max()) > limit:
                    errors.append("default: down_inject Q8 values off")
                x = t + "layers.0.linear_attn.in_proj_qkv.weight"
                want = v[x][:NK * DK]
                got, _ = values_of(ov, oobjects, odata, ooffset, "text/layers/0/gdn/query")
                groups = np.abs(want.reshape(-1, 64)).max(axis=1, keepdims=True)
                limit = float((groups * (1.0 / 31 + 2.0 ** -8)).max()) + 1e-6
                if float(np.abs(got - want.reshape(-1)).max()) > limit:
                    errors.append("default: gdn query Q6 values off")
            print(f"{label}: {len(ov['bindings'])} parameters, recipe {ov['provenance']['recipe']}")

        # The ranked draft head (#1364): the MTP layer drafts from a proposal head of the ranking's
        # most frequent rows, the target's head rows gathered, Q4.
        ranking = Path(tmp) / "ranking.i64"
        counts = torch.randint(0, 1000, (VOCAB,), generator=torch.Generator().manual_seed(7))
        ranking.write_bytes(counts.to(torch.int64).numpy().tobytes())
        proposed = Path(tmp) / "qwen4-proposal.ninferno"
        run = subprocess.run([str(native), f"--model={root}", f"--out={proposed}", "--components=text,mtp",
                              "--proposal", "--proposal-rows=64", f"--ranking={ranking}"],
                             cwd=repository, capture_output=True, text=True)
        if run.returncode:
            errors.append("proposal conversion failed\n" + run.stderr[-3000:])
        else:
            pv, pobjects, pdata, poffset = directory(proposed)
            proposal = pv["components"]["text"].get("proposal", {})
            if proposal.get("rows") != 64 or proposal.get("domain") != "indexed":
                errors.append(f"proposal: {proposal}")
            if not {"proposal/head", "proposal/token_ids"} <= set(pv["bindings"]):
                errors.append("proposal: head or token ids missing")
            else:
                from tools.artifact.codecs.direct import decode_direct
                o = pobjects[pv["bindings"]["proposal/token_ids"]["object"]]
                ids = decode_direct(pdata[poffset + o["offset"]:poffset + o["offset"] + o["bytes"]],
                                    o["format"], o["shape"]).numpy().reshape(-1).astype(np.int64)
                if ids.shape != (64,) or len(set(ids.tolist())) != 64 or ids.min() < 0 or ids.max() >= VOCAB:
                    errors.append(f"proposal token ids: {ids.shape}, range {ids.min()}..{ids.max()}")
                else:
                    head, _ = values_of(pv, pobjects, pdata, poffset, "text/output_head")
                    rows, formats = values_of(pv, pobjects, pdata, poffset, "proposal/head")
                    want = head.reshape(VOCAB, H)[ids]
                    groups = np.abs(want.reshape(-1, 64)).max(axis=1, keepdims=True)
                    limit = float((groups * (1.0 / 7 + 2.0 ** -8)).max()) + 1e-6
                    if formats != ["q4_g64_fp16"] or rows.shape != (64 * H,) or \
                            float(np.abs(rows - want.reshape(-1)).max()) > limit:
                        errors.append(f"proposal head: {formats}, {rows.shape}, not the head's ranked rows")
            fed = {u.get("input") for u in pv.get("uses", []) if u.get("parameter") == "proposal/head"}
            if "mtp/final_hidden" not in fed:
                errors.append(f"proposal head inputs {fed}: not the MTP layer's final hidden")
            print(f"proposal: {proposal.get('rows')} rows for {sorted(fed)}")
    for e in errors:
        print(e)
    if not errors:
        print("synthetic qwen4 OK")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
