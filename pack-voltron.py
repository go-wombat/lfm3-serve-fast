"""Pack Voltron Mini or Minico M2.1 for the Rust engine, once per checkpoint.

Run in a conversion container with PyTorch, NumPy, safetensors and llama.cpp's
libggml-base.so on LD_LIBRARY_PATH. The inference image needs none of these.

    hf download Akahsizrr/voltron-1.3-mini --local-dir /weights
    python pack-voltron.py /weights --version 1.3

Pass /weights/voltron.gguf as the model and /weights as the tokenizer directory.
For 1.2, omit --version and include ngram_mmap/ with its six BF16 tables.
For 1.4, use --version 1.4. To pack the optional memory separately, run
    python pack-voltron.py /weights --m85
Then set LFM3_M85=/weights/transmute_m85 when starting the engine.

    hf download Mincofficial/Minico-M2.1-1.7B model.safetensors tokenizer.json chat_template.jinja --local-dir /weights
    python pack-voltron.py /weights --minico

Use /weights/minico.gguf with the original Minico tokenizer and template.
"""

import argparse
import ctypes as c, struct, torch
import numpy as np
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file


def pack_memory(path):
    # Keep the large mmap tables in place. Convert only the learned tensors.
    def load(name):
        return torch.load(path / name, map_location="cpu", weights_only=True)

    router = load("zone_router_think16.pt")
    w = load("m8/m8_adapter.pt")
    w["router.weight"] = router["weight"].float()
    w["router.bias"] = router["bias"].float()
    w["classes"] = torch.from_numpy(np.load(path / "telem_base/student_vocab_class.npy")).to(torch.int8)
    with np.load(path / "m8/m8_morphisms.npz") as charts:
        for k in ("centroids", "u_q", "u_scale", "v_q", "v_scale", "bias"):
            w[k] = torch.from_numpy(charts[k])
        counts = torch.from_numpy(charts["chart_counts"]).float().log1p()
        w["chart_conf"] = counts / (counts + 3)
    sp = torch.nn.functional.softplus
    w["view"] = sp(w.pop("view_logit_weights")) * sp(w.pop("logit_temp_scale"))
    for k in ("loop_step_scales", "morphism_scale", "boundary_boost"):
        w[k] = sp(w[k])
    rho = w.pop("sheaf.rho_raw")
    w["rho"] = torch.eye(32) + 0.25 * torch.tanh(0.5 * (rho - rho.mT))
    w["eta"] = 0.25 * w.pop("sheaf.glue_eta_raw").sigmoid()
    for k in ("morph_to_lat.weight", "student_to_lat.weight", "refiner.w_gate_up.weight",
              "refiner.w_down.weight", "lat_to_hid.0.weight", "lat_to_hid.2.weight"):
        w[k] = w[k].bfloat16()
    save_file({k: v.contiguous() for k, v in w.items()}, path / "model.safetensors")


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
choice = parser.add_mutually_exclusive_group()
choice.add_argument("--version", choices=("1.2", "1.3", "1.4"), default="1.2")
choice.add_argument("--minico", action="store_true", help="pack Minico M2.1 1.7B")
parser.add_argument("--m85", action="store_true", help="pack only the Voltron 1.4 memory")
args = parser.parse_args()
root = args.root
if args.m85:
    if args.minico:
        parser.error("--m85 is only available for Voltron")
    pack_memory(root / "transmute_m85")
    raise SystemExit
d = root / "ngram_mmap"
banks = ()
if not args.minico and args.version == "1.2":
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
out = open(root / ("minico.gguf" if args.minico else "voltron.gguf"), "xb")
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
    + string("Mincofficial/Minico-M2.1-1.7B" if args.minico else f"Akahsizrr/voltron-{args.version}-mini")
    + string("minico.padding" if args.minico else "voltron.padding")
    + struct.pack("<I", 8)
)
pad = base - len(header) - 8 - sum(map(len, entries))
out.seek(0)
out.write(header + struct.pack("<Q", pad) + bytes(pad) + b"".join(entries))
assert out.tell() == base
