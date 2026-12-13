"""Pack Voltron 1.2 or 1.3 Mini for the Rust engine, once per checkpoint.

Run in a conversion container with PyTorch, NumPy, safetensors and llama.cpp's
libggml-base.so on LD_LIBRARY_PATH. The inference image needs none of these.

    hf download Akahsizrr/voltron-1.3-mini --local-dir /weights
    python pack-voltron.py /weights --version 1.3

Pass /weights/voltron.gguf as the model and /weights as the tokenizer directory.
For 1.2, omit --version and include ngram_mmap/ with its six BF16 tables.
"""

import argparse
import ctypes as c, struct, torch
from pathlib import Path
from safetensors import safe_open

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("--version", choices=("1.2", "1.3"), default="1.2")
args = parser.parse_args()
root = args.root
d = root / "ngram_mmap"
banks = ()
if args.version == "1.2":
    meta = torch.load(d / "dense_meta.pt", weights_only=True)
    banks = zip(meta["configs"], meta["dense_state_dicts"])
torch.set_num_threads(3)
quant = c.CDLL("libggml-base.so").ggml_quantize_chunk
quant.argtypes = [
    c.c_int,
    c.c_void_p,
    c.c_void_p,
    c.c_int64,
    c.c_int64,
    c.c_int64,
    c.c_void_p,
]
quant.restype = c.c_size_t
out = open(root / "voltron.gguf", "xb")
base = 65536
out.seek(base)
entries = []


def string(s):
    return struct.pack("<Q", len(s)) + s.encode()


def put(name, x, t):
    x = x.contiguous()
    out.write(bytes(-out.tell() % 32))
    shape = list(reversed(x.shape))
    entries.append(
        string(name + ".weight")
        + struct.pack(
            "<I" + "Q" * len(shape) + "IQ", len(shape), *shape, t, out.tell() - base
        )
    )
    if t in (2, 14):
        for z in x.split(2048):
            z = z.float().contiguous()
            size = z.numel() // (32 if t == 2 else 256) * (18 if t == 2 else 210)
            dst = c.create_string_buffer(size)
            written = quant(t, z.data_ptr(), dst, 0, *z.shape, None)
            if written != size:
                raise ValueError("GGML quantization failed")
            out.write(dst.raw)
    else:
        x = x.to({0: torch.float32, 27: torch.int64, 30: torch.bfloat16}[t])
        x.view(torch.uint8).numpy().tofile(out)


names = dict(
    operator_norm="attn_norm",
    post_operator_norm="post_attention_norm",
    ffn_norm="ffn_norm",
    post_ffn_norm="post_ffw_norm",
)
names.update(
    {
        "feed_forward.w1": "ffn_gate",
        "feed_forward.w2": "ffn_down",
        "feed_forward.w3": "ffn_up",
        "conv.conv": "shortconv.conv",
        "conv.in_proj": "shortconv.in_proj",
        "conv.out_proj": "shortconv.out_proj",
    }
)
for a, b in zip(
    ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "q_norm", "k_norm"],
    ["q", "k", "v", "output", "gate", "q_norm", "k_norm"],
):
    names["self_attn." + a] = "attn_" + b
with safe_open(root / "model.safetensors", framework="pt") as f:
    for key in f.keys():
        x = f.get_tensor(key).squeeze()
        if key.startswith("model.layers."):
            _, _, i, k = key[:-7].split(".", 3)
            put(
                "blk." + i + "." + names[k],
                x,
                0 if x.ndim == 1 or k == "conv.conv" else 2,
            )
        else:
            name = {
                "lm_head.weight": "output",
                "model.embedding_norm.weight": "output_norm",
                "model.embed_tokens.weight": "token_embd",
            }[key]
            put(name, x, 0 if x.ndim == 1 else 14)
print("backbone", len(entries), flush=True)
for i, (cfg, w) in enumerate(banks):
    a = torch.load(d / f"layer_{i}_embed.pt", mmap=True, weights_only=True)
    p = f"blk.{cfg['inject_layer']}.ngram."
    put(
        p + "hash",
        torch.cat(
            [a[k] for k in ("layer_multipliers", "head_vocab_sizes", "head_offsets")]
        ),
        27,
    )
    put(p + "table", a["table.weight"], 30)
    put(p + "kv", torch.cat([w["key_proj.weight"], w["value_proj.weight"]]), 30)
    put(
        p + "gate",
        torch.cat(
            [
                w[k].flatten()
                for k in (
                    "norm_key.weight",
                    "norm_query.weight",
                    "domain_norm.weight",
                    "domain_gate.weight",
                    "domain_gate.bias",
                    "conv.weight",
                )
            ]
        ),
        30,
    )
    print(p, a["table.weight"].shape, flush=True)
arch = string("general.architecture") + struct.pack("<I", 8) + string("lfm3")
header = (
    struct.pack("<4sIQQ", b"GGUF", 3, len(entries), 3)
    + arch
    + string("general.name")
    + struct.pack("<I", 8)
    + string(f"Akahsizrr/voltron-{args.version}-mini")
    + string("voltron.padding")
    + struct.pack("<I", 8)
)
pad = base - len(header) - 8 - sum(map(len, entries))
out.seek(0)
out.write(header + struct.pack("<Q", pad) + bytes(pad) + b"".join(entries))
assert out.tell() == base
