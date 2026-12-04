"""Merge a single-pass LFM3 adapter into a new Q4_0 GGUF."""

import argparse
import shutil
import gguf
import numpy as np
import torch
from safetensors import safe_open


def merge_blocks(raw, update):
    # Start at the original QAD codes. Refit their scales and round again.
    blocks = raw.reshape(-1, 18)
    scale = blocks[:, :2].copy().view(np.float16).astype(np.float32)
    packed = blocks[:, 2:]
    codes = np.concatenate((packed & 15, packed >> 4), axis=1).astype(np.float32) - 8
    original = codes * scale
    target = original + update.reshape(-1, 32)
    for _ in range(2):
        denom = (codes * codes).sum(1, keepdims=True)
        scale = (
            np.divide(
                (target * codes).sum(1, keepdims=True),
                denom,
                out=scale,
                where=denom != 0,
            )
            .astype(np.float16)
            .astype(np.float32)
        )
        codes = np.rint(target / np.where(scale == 0, 1, scale)).clip(-8, 7)
    merged = codes * scale
    blocks[:, :2] = scale.astype(np.float16).view(np.uint8)
    q = (codes + 8).astype(np.uint8)
    packed[:] = q[:, :16] | (q[:, 16:] << 4)
    return np.square(target - merged).sum(dtype=np.float64), np.square(update).sum(
        dtype=np.float64
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "adapter", "output"):
        parser.add_argument(name)
    args = parser.parse_args()
    with safe_open(args.adapter, framework="pt") as weights:
        if (weights.metadata() or {}).get("loop") != "none":
            raise ValueError("Expected a single-pass adapter")
        with open(args.base, "rb") as src, open(args.output, "xb") as dst:
            shutil.copyfileobj(src, dst)
        model = gguf.GGUFReader(args.output, mode="r+")
        tensors = {t.name: t for t in model.tensors}
        error = energy = 0.0
        for i in range(8, 12):
            op = "attn_output" if i % 2 == 0 else "shortconv.out_proj"
            for kind, name in (("op", op), ("ff", "ffn_down")):
                t = tensors[f"blk.{i}.{name}.weight"]
                if t.tensor_type != gguf.GGMLQuantizationType.Q4_0:
                    raise ValueError(f"Expected Q4_0 for {t.name}")
                a, b = [
                    weights.get_tensor(f"{i}.{kind}.{k}").float() for k in ("a", "b")
                ]
                for j in range(0, b.size(0), 256):
                    delta = (b[j : j + 256] @ a).numpy()
                    err, total = merge_blocks(t.data[j : j + 256], delta)
                    error += err
                    energy += total
        print(
            f"Squared merge error / squared update norm: {error / max(energy, 1e-30):.3f}"
        )


if __name__ == "__main__":
    main()
