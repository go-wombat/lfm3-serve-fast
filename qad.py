"""LiquidAI LFM3 QAD GGUF loader and single-token Q4_0 projection."""

import gguf
import torch
import triton
import triton.language as tl
from torch import nn

_NAMES = {
    "attn_norm": "operator_norm",
    "post_attention_norm": "post_operator_norm",
    "ffn_norm": "ffn_norm",
    "post_ffw_norm": "post_ffn_norm",
    "ffn_gate": "feed_forward.w1",
    "ffn_up": "feed_forward.w3",
    "ffn_down": "feed_forward.w2",
    "attn_output": "self_attn.o_proj",
    "attn_gate": "self_attn.gate_proj",
    **{"attn_" + s: "self_attn." + s + "_proj" for s in ("q", "k", "v")},
    **{"attn_" + s + "_norm": "self_attn." + s + "_norm" for s in ("q", "k")},
    **{"shortconv." + s: "conv." + s for s in ("conv", "in_proj", "out_proj")},
}


@triton.jit
def _mv(X, W, S, Out, K: tl.constexpr, BLOCK: tl.constexpr, COUNT: tl.constexpr = 1):
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    valid = j < K // 2
    col = (j // 16) * 32 + j % 16
    w = tl.load(W + row * (K // 2) + j, valid, 0).to(tl.int32)
    scale = tl.load(S + row * (K // 32) + j // 16, valid, 0).to(tl.float32)
    lo = (((w & 15) - 8) * scale).to(tl.bfloat16).to(tl.float32)
    hi = (((w >> 4) - 8) * scale).to(tl.bfloat16).to(tl.float32)
    # Reuse one unpacked row across the proposed tokens.
    for i in tl.static_range(COUNT):
        a = tl.load(X + i * K + col, valid, 0).to(tl.float32)
        b = tl.load(X + i * K + col + 16, valid, 0).to(tl.float32)
        tl.store(Out + i * tl.num_programs(0) + row, tl.sum(a * lo + b * hi, axis=0))


@triton.jit
def _peak(X, Out, N: tl.constexpr):
    i = tl.program_id(0) * 4096 + tl.arange(0, 4096)
    x = tl.load(X + i, i < N, 0).to(tl.float32)
    tl.store(Out + tl.program_id(0), tl.max(tl.abs(x), axis=0))


@triton.jit
def _cast_fp8(X, Peak, Out, N: tl.constexpr):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    x = tl.load(X + i, i < N, 0).to(tl.float32)
    scale = tl.load(Peak)
    tl.store(Out + i, tl.maximum(-448.0, tl.minimum(448.0, x / scale)), i < N)


@triton.jit
def _swiglu_peak(Gate, Up, Y, Peaks, N: tl.constexpr):
    j = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    a = tl.load(Gate + j, j < N, 0).to(tl.float32)
    b = tl.load(Up + j, j < N, 0)
    y = ((a * tl.sigmoid(a)).to(tl.bfloat16) * b).to(tl.bfloat16)
    tl.store(Y + j, y, j < N)
    tl.store(Peaks + tl.program_id(0), tl.max(tl.abs(y.to(tl.float32)), axis=0))


def project_mlp(x, mlp):
    """Collect FP8 scale candidates while writing the SwiGLU result."""
    gate, up = project_many(x, mlp.w1, mlp.w3)
    y = torch.empty_like(gate)
    peaks = torch.empty(
        triton.cdiv(y.numel(), 1024), device=x.device, dtype=torch.float32
    )
    _swiglu_peak[(peaks.numel(),)](gate, up, y, peaks, y.numel())
    return _project(y.view(-1, y.shape[-1]), y.shape, peaks, mlp.w2)[0]


def project_many(x, *layers):
    """Quantize a common activation once across sibling projections."""
    flat = x.reshape(-1, x.shape[-1]).contiguous()
    peaks = torch.empty(
        triton.cdiv(flat.numel(), 4096), device=x.device, dtype=torch.float32
    )
    _peak[(peaks.numel(),)](flat, peaks, flat.numel())
    return _project(flat, x.shape, peaks, *layers)


def _project(flat, shape, peaks, *layers):
    scale = peaks.amax().clamp_min_(1e-12).reshape(1) / 448
    packed = torch.empty_like(flat, dtype=torch.float8_e4m3fn)
    _cast_fp8[(triton.cdiv(flat.numel(), 1024),)](flat, scale, packed, flat.numel())
    return tuple(
        torch._scaled_mm(
            packed, layer.fp8_weight, scale, layer.weight_scale, out_dtype=flat.dtype
        ).view(*shape[:-1], layer.shape[0])
        for layer in layers
    )


class PackedGroup:
    """One Q4 launch for sibling projections. Individual layers alias the same storage."""

    def __init__(self, *layers):
        self.sizes = [layer.shape[0] for layer in layers]
        self.packed = torch.cat([layer.packed for layer in layers])
        self.scales = torch.cat([layer.scales for layer in layers])
        for layer, weights, scales in zip(
            layers,
            self.packed.split(self.sizes),
            self.scales.split(self.sizes),
            strict=True,
        ):
            layer.packed = weights
            layer.scales = scales

    def __call__(self, x):
        count, width = x.shape[1:]
        rows = sum(self.sizes)
        out = x.new_empty((1, count, rows))
        _mv[(rows,)](
            x.contiguous(),
            self.packed,
            self.scales,
            out,
            width,
            triton.next_power_of_2(width // 2),
            count,
            num_warps=1 if width <= 2048 else 4,
        )
        return out.split(self.sizes, dim=-1)


class Q4Linear(nn.Module):
    def __init__(self, weight, packed, scales):
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("packed", packed)
        self.register_buffer("scales", scales)
        self.shape = weight.shape
        self.decode = False
        self.fp8 = False

    def prepare_fp8(self, keep_reference=True):
        limit = self.weight.abs().amax().float().clamp_min_(1e-12) / 448
        self.register_buffer("weight_scale", limit.reshape(1))
        self.register_buffer(
            "fp8_weight",
            (self.weight.float() / limit).clamp_(-448, 448).to(torch.float8_e4m3fn).T,
        )
        self.fp8 = True
        if not keep_reference:
            self.weight = None

    def forward(self, x):
        n, k = self.shape
        if self.decode and x.numel() == k:
            out = x.new_empty((*x.shape[:-1], n))
            _mv[(n,)](
                x.contiguous(),
                self.packed,
                self.scales,
                out,
                k,
                triton.next_power_of_2(k // 2),
                num_warps=1 if k <= 2048 else 4,
            )
            return out
        if self.fp8 and self.decode and x.numel() > k:
            return project_many(x, self)[0]
        return torch.nn.functional.linear(x, self.weight)


def load(model, path):
    model.qad = True
    reader = gguf.GGUFReader(path)
    expected = dict(model.named_parameters())
    for t in reader.tensors:
        if t.name == "rope_freqs.weight":
            # Rotary frequencies come from the matching LiquidAI configuration.
            continue
        if t.name == "output_norm.weight":
            name = "model.embedding_norm"
        elif t.name == "token_embd.weight":
            name = "model.embed_tokens"
        else:
            _, index, part = t.name.removesuffix(".weight").split(".", 2)
            name = f"model.layers.{index}.{_NAMES[part]}"
        shape = expected.pop(name + ".weight").shape
        module = model.get_submodule(name)
        required = (
            "Q6_K"
            if name == "model.embed_tokens"
            else "Q4_0"
            if isinstance(module, nn.Linear)
            else "F32"
        )
        if t.tensor_type.name != required:
            raise ValueError(
                f"Expected LiquidAI QAD-Q4_0, got {t.tensor_type.name} for {t.name}"
            )
        if t.tensor_type == gguf.GGMLQuantizationType.Q4_0:
            n, k = shape
            raw = torch.from_numpy(t.data.copy()).cuda().reshape(n, k // 32, 18)
            scales = raw[:, :, :2].contiguous().view(torch.float16).reshape(n, -1)
            packed = raw[:, :, 2:].contiguous()
            values = torch.cat((packed & 15, packed >> 4), dim=-1).float() - 8
            dense = (values * scales[:, :, None]).reshape(n, k).bfloat16()
            parent, _, child = name.rpartition(".")
            setattr(model.get_submodule(parent), child, Q4Linear(dense, packed, scales))
        else:
            if name == "model.embed_tokens":
                weight = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
                for i in range(0, shape[0], 4096):
                    block = gguf.quants.dequantize(t.data[i : i + 4096], t.tensor_type)
                    weight[i : i + 4096].copy_(torch.from_numpy(block))
            else:
                weight = (
                    torch.from_numpy(t.data.copy())
                    .reshape(shape)
                    .to("cuda", torch.bfloat16)
                )
            module.weight = nn.Parameter(weight, requires_grad=False)
    expected.pop("lm_head.weight", None)
    if expected:
        raise ValueError(f"Missing GGUF tensors: {list(expected)}")
    model.lm_head.weight = model.model.embed_tokens.weight
    for layer in model.model.layers:
        mlp = layer.feed_forward
        mlp.packed_group = PackedGroup(mlp.w1, mlp.w3)
        if layer.is_attention_layer:
            attn = layer.self_attn
            attn.packed_group = PackedGroup(
                attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj
            )
