#!/usr/bin/env python3
"""Holds the engine's 4-bit prompts of a Gemma 4 NVFP4 file to the file's own scheme.

The scheme (compressed-tensors, nvfp4-pack-quantized) is written here as fake quantization in FP32 on
the CPU: FP4 values in groups of 16, a group's scale rounded to FP8 E4M3, one FP32 global scale a
matrix; an activation's group scales come from the group itself.

  matrices CHECKPOINT DUMP4 DUMP16   each layer's q, o_proj and MLP over the engine's own inputs
  model CHECKPOINT TEXT L4 L16       the whole model in transformers' code: KL divergence of the
                                     engine's logits and of the reference's, each from its 16 bits

CHECKPOINT is the Hugging Face directory (one safetensors file). The engine's side, over a text below
one window, --activations exact for the 16-bit files, a DUMP being a directory that exists and is
empty:

  NINFERNO_SCORE_LOGITS=L4 ninferno-perplexity MODEL --text TEXT
  NINFERNO_GEMMA4_DUMP=DUMP4 NINFERNO_GEMMA4_DUMP_ROWS=0:600 ninferno-perplexity MODEL --text TEXT

Needs torch; `model` also transformers and tokenizers, 16 GB of memory and minutes of a CPU.
What it found: docs/maintainer/gemma4-model.md, "The published NVFP4 scheme".
"""

import argparse
import json
import os
import struct

import numpy as np
import torch

FP4 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])
PREFIX = "model.language_model."


class Checkpoint:
    TYPES = {
        "BF16": (torch.uint16, torch.bfloat16),
        "F32": (torch.float32, torch.float32),
        "U8": (torch.uint8, torch.uint8),
        "F8_E4M3": (torch.uint8, torch.float8_e4m3fn),
    }

    def __init__(self, directory):
        self.file = np.memmap(os.path.join(directory, "model.safetensors"), np.uint8, "r")
        size = struct.unpack("<Q", bytes(self.file[:8]))[0]
        self.header, self.data = json.loads(bytes(self.file[8 : 8 + size])), 8 + size

    def __call__(self, name):
        entry = self.header[name]
        begin, end = (self.data + offset for offset in entry["data_offsets"])
        stored, value = self.TYPES[entry["dtype"]]
        raw = torch.frombuffer(bytearray(self.file[begin:end].tobytes()), dtype=torch.uint8)
        return raw.view(stored).view(value).reshape(entry["shape"])

    def weight(self, name):
        packed = self(name + ".weight_packed").long()
        values = torch.stack((FP4[packed & 15], FP4[packed >> 4]), -1).flatten(1)
        scales = self(name + ".weight_scale").float() / self(name + ".weight_global_scale")
        return (values.unflatten(1, (-1, 16)) * scales.unsqueeze(-1)).flatten(1)

    def input_scale(self, name):
        return self(name + ".input_global_scale").item()


def quantize_input(x, global_scale):
    groups = x.float().unflatten(-1, (-1, 16))
    scale = groups.abs().amax(-1, keepdim=True) / 6 * global_scale
    scale = scale.clamp(max=448).to(torch.float8_e4m3fn).float()
    scale = torch.where(scale == 0, 0.125, scale) / global_scale
    x = groups / scale
    a = x.abs()
    a = torch.where(a < 2, (2 * a).round() / 2, torch.where(a < 4, a.round(), 2 * (a / 2).round()))
    return (x.sign() * a.clamp(max=6) * scale).flatten(-2)


def bf16(x):
    return x.bfloat16().float()


def rmsnorm(x, weight):
    return x * (x.pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt() * weight


def error(a, b):
    return ((a - b).norm() / b.norm()).item()


def matrices(args):
    ckpt = Checkpoint(args.checkpoint)
    hidden = ckpt(PREFIX + "norm.weight").shape[0]
    layers = sum(name.endswith(".layer_scalar") for name in ckpt.header)

    def dump(directory, layer, kind, width):
        words = np.fromfile(os.path.join(directory, f"L{layer:02d}.{kind}.bin"), np.int16)
        return torch.from_numpy(words).view(torch.bfloat16).float().view(-1, width)

    def pairs(q, dim):  # the lengths of q's rotary pairs, which the rotation keeps
        q = q.reshape(q.shape[0], -1, 2, dim // 2)
        return q.pow(2).sum(2).sqrt()

    print("relative errors: engine to reference at 4 bits, 4 bits to 16 in the reference,")
    print("the same of the engine to the reference's 16, engine to reference at 16 bits")
    total = {}
    for i in range(layers):
        at = f"{PREFIX}layers.{i}."
        dim = ckpt(at + "self_attn.q_norm.weight").shape[0]
        out = {}
        for bits, directory in ((4, args.dump4), (16, args.dump16)):

            def run(name, x):
                name = at + name
                quantized = quantize_input(x, ckpt.input_scale(name))
                w = ckpt.weight(name).T
                return x @ w, quantized @ w

            x = dump(directory, 0, "in", hidden) if i == 0 else dump(directory, i - 1, "x", hidden)
            if i != 0:
                x = bf16(rmsnorm(x, ckpt(at + "input_layernorm.weight").float()))
            norm = ckpt(at + "self_attn.q_norm.weight").float()
            q = [
                pairs(rmsnorm(y.unflatten(-1, (-1, dim)), norm), dim)
                for y in run("self_attn.q_proj", x)
            ]
            rows = ckpt(at + "self_attn.q_proj.weight_packed").shape[0]
            out["q", bits] = (pairs(dump(directory, i, "q", rows), dim), *q)
            attention = dump(directory, i, "attn", rows)
            out["o_proj", bits] = (
                dump(directory, i, "ao", hidden),
                *run("self_attn.o_proj", attention),
            )
            x = dump(directory, i, "ffin", hidden)
            gate, up = run("mlp.gate_proj", x), run("mlp.up_proj", x)
            mlp = [
                run("mlp.down_proj", bf16(torch.nn.functional.gelu(g, approximate="tanh") * u))[k]
                for k, (g, u) in enumerate(zip(gate, up))
            ]
            out["mlp", bits] = (dump(directory, i, "mlp", hidden), *mlp)
        for part in ("q", "o_proj", "mlp"):
            engine, plain, quantized = out[part, 4]
            row = (
                error(engine, quantized),
                error(quantized, plain),
                error(engine, plain),
                error(*out[part, 16][:2]),
            )
            total.setdefault(part, []).append(row)
            print(f"{i:3d} {part:7s}" + "".join(f"{v:9.4f}" for v in row), flush=True)
    for part, rows in total.items():
        print(f"mean {part:7s}" + "".join(f"{sum(c) / len(c):9.4f}" for c in zip(*rows)))


def model(args):
    from tokenizers import Tokenizer
    from transformers import AutoConfig
    from transformers.models.gemma4_unified import modeling_gemma4_unified as gemma

    ckpt = Checkpoint(args.checkpoint)
    config = AutoConfig.from_pretrained(args.checkpoint).get_text_config()
    config._attn_implementation = "sdpa"
    mode = {"bits": 16, "round": False}

    class Matrix(torch.nn.Module):
        def __init__(self, name):
            super().__init__()
            self.name = name

        def forward(self, x):
            if mode["bits"] == 4:
                x = quantize_input(x, ckpt.input_scale(self.name))
            y = x @ ckpt.weight(self.name).T
            return bf16(y) if mode["round"] else y

    with torch.device("meta"):
        net = gemma.Gemma4UnifiedTextModel(config)
    net.rotary_emb = type(net.rotary_emb)(config)
    for name, module in list(net.named_modules()):
        if isinstance(module, torch.nn.Linear):
            parent, _, leaf = name.rpartition(".")
            setattr(net.get_submodule(parent), leaf, Matrix(PREFIX + name))
    net.embed_tokens = torch.nn.Identity()
    for name, tensor in [*net.named_parameters(), *net.named_buffers()]:
        if tensor.is_meta:
            parent, _, leaf = name.rpartition(".")
            owner, value = net.get_submodule(parent), ckpt(PREFIX + name).float()
            if leaf in owner._parameters:
                owner._parameters[leaf] = torch.nn.Parameter(value, requires_grad=False)
            else:
                owner._buffers[leaf] = value
    for layer in net.layers:
        for module in (layer, layer.input_layernorm, layer.pre_feedforward_layernorm):
            module.register_forward_hook(lambda _, __, out: bf16(out) if mode["round"] else out)

    engine = [
        np.memmap(path, np.float32, "r").reshape(-1, config.vocab_size)
        for path in (args.l4, args.l16)
    ]
    columns = engine[0].shape[0]
    tokenizer = Tokenizer.from_file(os.path.join(args.checkpoint, "tokenizer.json"))
    with open(args.text, encoding="utf-8") as text:
        ids = tokenizer.encode(text.read(), add_special_tokens=False).ids
    if len(ids) != columns + 1 or engine[1].shape != engine[0].shape:
        raise SystemExit(f"{len(ids)} tokens of text, {columns} columns of logits")
    ids[0] = config.bos_token_id  # as ninferno-perplexity starts a window
    embedded = ckpt(PREFIX + "embed_tokens.weight")[torch.tensor(ids[:-1])[None]].float()
    embedded *= config.hidden_size**0.5
    hidden = {}
    for key, bits, rounded in (("ref16", 16, False), ("ref4", 4, False), ("ref4r", 4, True)):
        mode.update(bits=bits, round=rounded)
        hidden[key] = net(inputs_embeds=embedded.clone(), use_cache=False).last_hidden_state[0]
        print("ran", key, flush=True)
    head, cap = ckpt("lm_head.weight").float().T, config.final_logit_softcapping
    wanted = (
        ("engine: 4 bits from 16", "our16", "our4"),
        ("reference: 4 bits from 16", "ref16", "ref4"),
        ("reference in BF16: 4 bits from 16", "ref16", "ref4r"),
        ("16 bits: engine from reference", "ref16", "our16"),
        ("4 bits: engine from reference", "ref4", "our4"),
        ("4 bits: reference in BF16 from reference", "ref4", "ref4r"),
    )
    divergence, same = {name: [] for name, *_ in wanted}, {name: [] for name, *_ in wanted}
    for begin in range(0, columns, 64):
        part = slice(begin, min(columns, begin + 64))
        logits = {key: cap * torch.tanh(h[part] @ head / cap) for key, h in hidden.items()}
        logits["our4"], logits["our16"] = (torch.from_numpy(e[part].copy()) for e in engine)
        logp = {key: torch.log_softmax(value.double(), -1) for key, value in logits.items()}
        for name, p, q in wanted:
            divergence[name].append((logp[p].exp() * (logp[p] - logp[q])).sum(-1))
            same[name].append((logp[p].argmax(-1) == logp[q].argmax(-1)).double())
    print(f"{columns} tokens: KL divergence, its standard error, the same first token")
    for name, *_ in wanted:
        d = torch.cat(divergence[name])
        agree = 100 * torch.cat(same[name]).mean()
        print(f"{name:42s} {d.mean():.5f} {d.std() / columns**0.5:.5f} {agree:.2f} %")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(required=True)
    for run, names in ((matrices, ("dump4", "dump16")), (model, ("text", "l4", "l16"))):
        command = commands.add_parser(run.__name__)
        for name in ("checkpoint", *names):
            command.add_argument(name)
        command.set_defaults(run=run)
    args = parser.parse_args()
    with torch.no_grad():
        args.run(args)


if __name__ == "__main__":
    main()
