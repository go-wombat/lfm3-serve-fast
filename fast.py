"""Single-sequence LFM3 runtime with fixed KV storage and CUDA graph replay."""

from importlib import import_module
from time import perf_counter

import torch
import triton
import triton.language as tl
from torch.nn import functional as F


@triton.jit
def _rms(
    X,
    MeanSquare,
    Weight,
    Residual,
    Out,
    EPS: tl.constexpr,
    WIDTH: tl.constexpr,
    ADD: tl.constexpr,
):
    cols = tl.arange(0, WIDTH)
    offsets = tl.program_id(0) * WIDTH + cols
    x = tl.load(X + offsets).to(tl.float32)
    if MeanSquare is None:
        inv = tl.rsqrt(tl.sum(x * x, axis=0) / WIDTH + EPS)
    else:
        inv = tl.rsqrt(tl.load(MeanSquare + tl.program_id(0)) + EPS)
    # The checkpoint rounds before multiplying by the learned weight.
    y = (x * inv).to(tl.bfloat16) * tl.load(Weight + cols)
    if ADD:
        y = y.to(tl.bfloat16) + tl.load(Residual + offsets)
    tl.store(Out + offsets, y)


def rms(layer, x, residual=None, fused=False):
    width = x.shape[-1]
    if (
        width & (width - 1)
        or not x.is_contiguous()
        or (residual is not None and not residual.is_contiguous())
    ):
        y = layer(x)
        return y if residual is None else residual + y
    # Keep the checkpoint reduction order. A Triton tree reduction changed greedy output.
    mean_square = None if fused else x.float().square().mean(-1)
    out = torch.empty_like(x)
    _rms[(x.numel() // width,)](
        x,
        mean_square,
        layer.weight,
        residual,
        out,
        layer.variance_epsilon,
        width,
        residual is not None,
        num_warps=1 if width <= 128 else 4,
    )
    return out


@triton.jit
def _conv_step(B, C, V, State, W, Out, L: tl.constexpr):
    # Each lane owns a channel and its complete history.
    ch = tl.program_id(0) * 64 + tl.arange(0, 64)
    base = ch * L
    acc = tl.full((64,), 0.0, tl.float32)
    for j in tl.static_range(L):
        if j == L - 1:
            value = (tl.load(B + ch) * tl.load(V + ch)).to(tl.bfloat16)
        else:
            value = tl.load(State + base + j + 1)
        tl.store(State + base + j, value)
        acc += (value * tl.load(W + base + j)).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + ch, tl.load(C + ch) * acc.to(tl.bfloat16))


@triton.jit
def _rotated(X, Weight, Cos, Sin, Out, head, token, dest, EPS: tl.constexpr):
    # The two halves share one RMS factor. Preserve BF16 rounding before RoPE.
    j = tl.arange(0, 64)
    a = tl.load(X + head * 128 + j).to(tl.float32)
    b = tl.load(X + head * 128 + 64 + j).to(tl.float32)
    # Match PyTorch's 128-wide FP32 mean. Each warp lane first sums
    # four adjacent squares in order, then the warp reduces those sums.
    lane = tl.arange(0, 32)
    total = tl.full((32,), 0.0, tl.float32)
    for i in tl.static_range(4):
        z = tl.load(X + head * 128 + 4 * lane + i).to(tl.float32)
        total += z * z
    inv = tl.rsqrt(tl.sum(total, axis=0) / 128 + EPS)
    a = ((a * inv).to(tl.bfloat16) * tl.load(Weight + j)).to(tl.bfloat16).to(tl.float32)
    b = (
        ((b * inv).to(tl.bfloat16) * tl.load(Weight + 64 + j))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    c = tl.load(Cos + token * 128 + j).to(tl.float32)
    d = tl.load(Sin + token * 128 + j).to(tl.float32)
    tl.store(Out + dest * 128 + j, a * c - b * d)
    tl.store(Out + dest * 128 + 64 + j, b * c + a * d)


@triton.jit
def _prefill_qk(Q, K, QW, KW, Cos, Sin, OutQ, OutK, EPS: tl.constexpr):
    i = tl.program_id(0)
    token = i // 20
    h = i % 20
    if h < 16:
        row = token * 16 + h
        _rotated(Q, QW, Cos, Sin, OutQ, row, token, row, EPS)
    else:
        row = token * 4 + h - 16
        _rotated(K, KW, Cos, Sin, OutK, row, token, row, EPS)


@triton.jit
def _decode_qkv(
    Q,
    K,
    V,
    QW,
    KW,
    Cos,
    Sin,
    Out,
    Keys,
    Values,
    Pos,
    Lengths,
    EPS: tl.constexpr,
    WINDOW: tl.constexpr,
):
    i = tl.program_id(0)
    if i < 16:
        _rotated(Q, QW, Cos, Sin, Out, i, 0, i, EPS)
    else:
        pos = tl.load(Pos)
        slot = pos % WINDOW
        h = i - 16
        dest = slot * 4 + h
        _rotated(K, KW, Cos, Sin, Keys, h, 0, dest, EPS)
        j = tl.arange(0, 128)
        tl.store(Values + dest * 128 + j, tl.load(V + h * 128 + j))
        if h == 0:
            tl.store(Lengths, 0)
            tl.store(Lengths + 1, tl.minimum(pos + 1, WINDOW))


class Runner:
    def __init__(self, model, capacity, shortlist=False):
        self.shortlist = Shortlist(model.lm_head.weight) if shortlist else None
        self.model = model
        self.qad = getattr(model, "qad", False)
        self.capacity = capacity
        config = model.config
        # The fused kernels map one program to each of 16 query and 4 KV heads.
        if self.qad and (
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
        ) != (16, 4, 128):
            raise ValueError(
                "QAD kernels require 16 query heads, 4 KV heads and head dimension 128"
            )
        self.window = config.sliding_window
        self.rotate = import_module(type(model).__module__).apply_rotary_pos_emb
        self.position = torch.zeros(1, dtype=torch.long, device="cuda")
        self.token = torch.zeros((1, 1), dtype=torch.long, device="cuda")
        self.cu_query = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
        self.history = {}
        self.kv = {}
        for index, layer in enumerate(model.model.layers):
            if layer.is_attention_layer:
                size = (
                    self.window if layer.layer_type == "sliding_attention" else capacity
                )
                self.kv[index] = torch.empty(
                    (2, size, config.num_key_value_heads, config.head_dim),
                    dtype=torch.bfloat16,
                    device="cuda",
                )
            else:
                conv = layer.conv.layer
                self.history[index] = torch.zeros(
                    (1, config.hidden_size, conv.L_cache),
                    dtype=torch.bfloat16,
                    device="cuda",
                )
        self.graph = None

    def convolution(self, index, layer, x, decoding):
        state = self.history[index]
        b, c, v = layer.in_proj(x).transpose(1, 2).chunk(3, dim=1)
        if self.qad and decoding and not layer.bias:
            out = torch.empty_like(x)
            _conv_step[(x.shape[-1] // 64,)](
                b, c, v, state, layer.conv.weight, out, layer.L_cache, num_warps=2
            )
            return layer.out_proj(out)
        inputs = torch.cat((state[..., 1:], b * v), dim=-1)
        state.copy_(inputs[..., -layer.L_cache :])
        if decoding:
            y = (state * layer.conv.weight[:, 0, :]).sum(dim=-1, keepdim=True)
            if layer.bias:
                y = y + layer.conv.bias[:, None]
        else:
            y = F.conv1d(inputs, layer.conv.weight, layer.conv.bias, groups=v.shape[1])
        return layer.out_proj((c * y).transpose(1, 2).contiguous())

    def attention(self, index, layer, x, rotary, start, sliding):
        length = x.shape[1]
        shape = (1, length, -1, layer.head_dim)
        if self.qad and length > 1 and layer.q_proj.fp8:
            from qad import project_many

            q, k, v, gate = project_many(
                x, layer.q_proj, layer.k_proj, layer.v_proj, layer.gate_proj
            )
        else:
            q, k, v, gate = (
                layer.q_proj(x),
                layer.k_proj(x),
                layer.v_proj(x),
                layer.gate_proj(x),
            )
        keys, values = self.kv[index].unbind()
        if self.qad and start is None:
            rotated = torch.empty_like(q).view(shape)
            cu_key = torch.empty_like(self.cu_query)
            _decode_qkv[(20,)](
                q,
                k,
                v,
                layer.q_norm.weight,
                layer.k_norm.weight,
                *rotary,
                rotated,
                keys,
                values,
                self.position,
                cu_key,
                layer.q_norm.variance_epsilon,
                keys.shape[0],
                num_warps=1,
                enable_fp_fusion=False,
            )
            q = rotated
        elif self.qad:
            out_q = torch.empty_like(q).view(shape)
            out_k = torch.empty_like(k).view(shape)
            _prefill_qk[(20 * length,)](
                q,
                k,
                layer.q_norm.weight,
                layer.k_norm.weight,
                *rotary,
                out_q,
                out_k,
                layer.q_norm.variance_epsilon,
                num_warps=1,
                enable_fp_fusion=False,
            )
            q, k, v = out_q, out_k, v.view(shape)
        else:
            q = rms(layer.q_norm, q.view(shape))
            k = rms(layer.k_norm, k.view(shape))
            q, k = self.rotate(q, k, *rotary, unsqueeze_dim=2)
            v = v.view(shape)
        if start is None:
            if not self.qad:
                slot = (
                    self.position.remainder(self.window) if sliding else self.position
                )
                keys.index_copy_(0, slot, k[0])
                values.index_copy_(0, slot, v[0])
                end = (self.position + 1).clamp_max(keys.shape[0])
                cu_key = torch.cat((self.cu_query[:1], end.to(torch.int32)))
            out = torch.ops.aten._flash_attention_forward(
                q[0],
                keys,
                values,
                self.cu_query,
                cu_key,
                1,
                keys.shape[0],
                0.0,
                False,
                False,
            )[0]
        else:
            end = start + length
            if sliding:
                previous = torch.arange(
                    max(0, start - self.window + 1), start, device=x.device
                )
                previous = previous.remainder(self.window)
                k = torch.cat((keys.index_select(0, previous), k[0]))
                v = torch.cat((values.index_select(0, previous), v[0]))
                slots = torch.arange(max(0, end - self.window), end, device=x.device)
                slots = slots.remainder(self.window)
                keys.index_copy_(0, slots, k[-slots.numel() :])
                values.index_copy_(0, slots, v[-slots.numel() :])
            else:
                keys[start:end].copy_(k[0])
                values[start:end].copy_(v[0])
                k, v = keys[:end], values[:end]
            out = torch.ops.aten._flash_attention_forward(
                q,
                k[None],
                v[None],
                None,
                None,
                length,
                k.shape[0],
                0.0,
                True,
                False,
                window_size_left=self.window - 1 if sliding else -1,
                window_size_right=0,
            )[0]
        gate = gate.sigmoid().unsqueeze(-1)
        return layer.o_proj((out.view_as(q) * gate).flatten(2))

    def forward(self, tokens, positions, start, *, need_logits=True):
        body = self.model.model
        x = body.embed_tokens(tokens)
        rotary = {
            kind: body.rotary_emb(x, positions, layer_type=kind)
            for kind in body.rotary_emb.rope_type
        }
        fused = self.qad
        for index, layer in enumerate(body.layers):
            norm = rms(layer.operator_norm, x, fused=fused)
            if layer.is_attention_layer:
                y = self.attention(
                    index,
                    layer.self_attn,
                    norm,
                    rotary[layer.layer_type],
                    start,
                    layer.layer_type == "sliding_attention",
                )
            else:
                y = self.convolution(index, layer.conv.layer, norm, start is None)
            x = rms(layer.post_operator_norm, y, x, fused)
            mlp = layer.feed_forward
            norm = rms(layer.ffn_norm, x, fused=fused)
            if self.qad and norm.shape[1] > 1 and mlp.w1.fp8:
                from qad import project_mlp

                y = project_mlp(norm, mlp)
            else:
                y = mlp(norm)
            x = rms(layer.post_ffn_norm, y, x, fused)
        if not need_logits:
            return None
        hidden = body.embedding_norm(x[:, -1:])
        if self.shortlist is not None:
            return self.shortlist(hidden)
        logits = self.model.lm_head(hidden)
        return logits.argmax(dim=-1)

    def step(self):
        self.token.copy_(self.forward(self.token, self.position[None], None))
        self.position.add_(1)

    @torch.inference_mode()
    def capture(self):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.position.zero_()
                self.step()
            self.position.zero_()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.step()
        torch.cuda.current_stream().wait_stream(stream)

    @torch.inference_mode()
    def prefill(self, prompt, chunk_size):
        for state in self.history.values():
            state.zero_()
        for start in range(0, prompt.shape[1], chunk_size):
            chunk = prompt[:, start : start + chunk_size]
            positions = torch.arange(
                start, start + chunk.shape[1], device=prompt.device
            )
            token = self.forward(
                chunk,
                positions[None],
                start,
                need_logits=start + chunk.shape[1] == prompt.shape[1],
            )
            if token is not None:
                self.token.copy_(token)
        self.position.fill_(prompt.shape[1])

    @torch.inference_mode()
    def generate(self, prompt, output_tokens, chunk_size, stop_ids=()):
        if (
            prompt.shape[0] != 1
            or not prompt.shape[1]
            or min(output_tokens, chunk_size) < 1
        ):
            raise ValueError("Expected one nonempty sequence and positive lengths")
        if prompt.shape[1] + output_tokens - 1 > self.capacity:
            raise ValueError("Sequence exceeds the allocated KV cache")
        start = perf_counter()
        self.prefill(prompt, chunk_size)
        first = self.token.item()
        first_time = perf_counter()
        ids = [first]
        for _ in range(output_tokens - 1):
            if ids[-1] in stop_ids:
                break
            if self.graph is None:
                self.step()
            else:
                self.graph.replay()
            ids.append(self.token.item())
        return ids, first_time - start, perf_counter() - first_time


@triton.jit
def _score(X, W, Scale, Scores, D: tl.constexpr, ROWS: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, D // 2)
    x0 = tl.load(X + cols).to(tl.float32)
    x1 = tl.load(X + cols + D // 2).to(tl.float32)
    w = tl.load(W + rows[:, None] * (D // 2) + cols[None, :]).to(tl.int32)
    lo = (w & 15).to(tl.float32) - 8.0
    hi = (w >> 4).to(tl.float32) - 8.0
    scores = tl.sum(lo * x0[None, :] + hi * x1[None, :], axis=1) * tl.load(Scale + rows)
    tl.store(Scores + rows, scores)


class Shortlist:
    """Rank vocabulary rows in INT4, then rescore candidates with original weights."""

    @torch.inference_mode()
    def __init__(self, weight):
        self.weight = weight
        rows, width = weight.shape
        if rows % 4 or width != 2048:
            raise ValueError("Expected LFM3 vocabulary projection dimensions")
        self.packed = torch.empty(
            (rows, width // 2), device=weight.device, dtype=torch.uint8
        )
        self.scale = torch.empty(rows, device=weight.device, dtype=torch.float32)
        self.scores = torch.empty_like(self.scale)
        for i in range(0, rows, 4096):
            part = weight[i : i + 4096].float()
            scale = part.abs().amax(1).clamp_min_(1e-12) / 7
            self.scale[i : i + 4096].copy_(scale)
            q = ((part / scale[:, None]).round().clamp_(-7, 7) + 8).to(torch.uint8)
            self.packed[i : i + 4096].copy_(
                q[:, : width // 2] | (q[:, width // 2 :] << 4)
            )

    def __call__(self, x):
        rows, width = self.weight.shape
        _score[(rows // 4,)](
            x, self.packed, self.scale, self.scores, width, 4, num_warps=4
        )
        candidates = self.scores.topk(128, sorted=False).indices.sort().values
        scores = torch.mv(self.weight.index_select(0, candidates), x.flatten())
        return candidates.gather(0, scores.argmax().view(1)).view(1, 1)
