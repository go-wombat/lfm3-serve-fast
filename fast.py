"""Single-sequence LFM3 runtime with fixed KV storage and CUDA graph replay."""

from array import array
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
def _conv_prompt(B, C, V, State, W, Out, N, D: tl.constexpr, L: tl.constexpr):
    ch = tl.program_id(0) * 128 + tl.arange(0, 128)
    start = tl.program_id(1) * 16
    weights = ()
    history = ()
    for j in tl.static_range(L):
        weights += (tl.load(W + ch * L + j).to(tl.float32),)
    for j in tl.static_range(L - 1):
        src = start - (L - 1) + j
        off = src * (3 * D) + ch
        b = tl.load(B + off, src >= 0, 0.0)
        v = tl.load(V + off, src >= 0, 0.0)
        prev = tl.load(State + ch * L + j + 1, src < 0, 0.0)
        history += (tl.where(src < 0, prev, (b * v).to(tl.bfloat16)).to(tl.float32),)
    for i in tl.static_range(16):
        t = start + i
        off = t * (3 * D) + ch
        b = tl.load(B + off, t < N, 0.0)
        v = tl.load(V + off, t < N, 0.0)
        c = tl.load(C + off, t < N, 0.0)
        values = history + ((b * v).to(tl.bfloat16).to(tl.float32),)
        acc = tl.full((128,), 0.0, tl.float32)
        for j in tl.static_range(L):
            acc += values[j] * weights[j]
        tl.store(Out + t * D + ch, c * acc.to(tl.bfloat16), t < N)
        history = values[1:]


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
    def __init__(self, model, capacity, shortlist=False, reuse_prefix=False):
        self.reuse_prefix = reuse_prefix
        self._prefix = None
        self.shortlist = (
            Shortlist(model.lm_head.weight, 4 if shortlist is True else shortlist)
            if shortlist
            else None
        )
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
        self.short_graph = None
        self.short_limit = 0

    def convolution(self, index, layer, x, decoding):
        state = self.history[index]
        b, c, v = layer.in_proj(x).transpose(1, 2).chunk(3, dim=1)
        if self.qad and decoding and not layer.bias:
            out = torch.empty_like(x)
            _conv_step[(x.shape[-1] // 64,)](
                b, c, v, state, layer.conv.weight, out, layer.L_cache, num_warps=2
            )
            return layer.out_proj(out)
        if self.qad and not decoding and not layer.bias and x.shape[1] >= layer.L_cache:
            out = torch.empty_like(x)
            _conv_prompt[(x.shape[-1] // 128, triton.cdiv(x.shape[1], 16))](
                b,
                c,
                v,
                state,
                layer.conv.weight,
                out,
                x.shape[1],
                x.shape[-1],
                layer.L_cache,
            )
            state.copy_(b[..., -layer.L_cache :] * v[..., -layer.L_cache :])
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
        if self.qad and start is None and layer.q_proj.decode:
            q, k, v, gate = layer.packed_group(x)
        elif self.qad and length > 1 and layer.q_proj.fp8:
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
            if sliding and start % self.window == 0 and length % self.window == 0:
                # At a ring boundary the previous window is already chronological.
                # Copy the suffix only after taking the prefix for attention.
                k, v = k[0], v[0]
                if start:
                    k = torch.cat((keys[1:], k))
                    v = torch.cat((values[1:], v))
                keys.copy_(k[-self.window :])
                values.copy_(v[-self.window :])
            elif sliding:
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
                conv = layer.conv.layer
                if (
                    not need_logits
                    and index == len(body.layers) - 1
                    and norm.shape[1] >= conv.L_cache
                ):
                    # Only the convolution history survives this non-final chunk.
                    # Project the whole chunk to preserve its FP8 activation scale.
                    tail = conv.in_proj(norm)[:, -conv.L_cache :]
                    b, _, v = tail.chunk(3, dim=-1)
                    self.history[index].copy_((b * v).transpose(1, 2))
                    return None
                y = self.convolution(index, conv, norm, start is None)
            x = rms(layer.post_operator_norm, y, x, fused)
            mlp = layer.feed_forward
            norm = rms(layer.ffn_norm, x, fused=fused)
            if self.qad and start is None and mlp.w1.decode:
                gate, up = mlp.packed_group(norm)
                y = mlp.w2(F.silu(gate) * up)
            elif self.qad and norm.shape[1] > 1 and mlp.w1.fp8:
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
    def capture(self, short_limit=0):
        """Optionally capture a second decode graph over a shorter view of the same KV buffers."""
        if short_limit < 0 or short_limit > self.capacity:
            raise ValueError("Short graph limit must fit the allocated context")
        self.clear_prefix()
        self.short_graph = None
        self.short_limit = 0
        self.graph = self._capture_step()
        if short_limit and short_limit < self.capacity:
            full = self.kv
            try:
                # Keep the sliding ring intact. Only full attention changes its
                # scheduling bound. Both graphs write into the same allocation.
                self.kv = {
                    i: kv
                    if self.model.model.layers[i].layer_type == "sliding_attention"
                    else kv[:, :short_limit]
                    for i, kv in full.items()
                }
                self.short_graph = self._capture_step()
                self.short_limit = short_limit
            finally:
                self.kv = full

    def _capture_step(self):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.position.zero_()
                self.step()
            self.position.zero_()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self.step()
        torch.cuda.current_stream().wait_stream(stream)
        return graph

    def clear_prefix(self):
        self._prefix = None

    def _rolling_state(self):
        yield from self.history.values()
        for index, kv in self.kv.items():
            if self.model.model.layers[index].layer_type == "sliding_attention":
                yield kv

    def _restore_prefix(self, prompt, chunk_size):
        cached = self._prefix
        self._prefix = None
        if self.reuse_prefix and cached is not None:
            ids, size, saved = cached
            length = ids.shape[1]
            if (
                size == chunk_size
                and length < prompt.shape[1]
                and torch.equal(ids, prompt[:, :length])
            ):
                for dest, src in zip(self._rolling_state(), saved, strict=True):
                    dest.copy_(src)
                self._prefix = cached
                return length
        for state in self.history.values():
            state.zero_()
        return 0

    @torch.inference_mode()
    def prefill(self, prompt, chunk_size):
        # Full attention never overwrites the prefix. Save only rolling buffers
        # at a complete chunk boundary so FP8 scaling stays identical on replay.
        first = self._restore_prefix(prompt, chunk_size)
        boundary = ((prompt.shape[1] - 1) // chunk_size) * chunk_size
        for start in range(first, prompt.shape[1], chunk_size):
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
            if self.reuse_prefix and start + chunk.shape[1] == boundary:
                self._prefix = (
                    prompt[:, :boundary].clone(),
                    chunk_size,
                    tuple(x.clone() for x in self._rolling_state()),
                )
            if token is not None:
                self.token.copy_(token)
        self.position.fill_(prompt.shape[1])

    @torch.inference_mode()
    def generate(
        self, prompt, output_tokens, chunk_size, stop_ids=(), *, verifier=None, decoder=None
    ):
        if (
            prompt.shape[0] != 1
            or not prompt.shape[1]
            or min(output_tokens, chunk_size) < 1
        ):
            raise ValueError("Expected one nonempty sequence and positive lengths")
        if prompt.shape[1] + output_tokens - 1 > self.capacity:
            raise ValueError("Sequence exceeds the allocated KV cache")
        if verifier is not None and (
            verifier.runner is not self or self.short_graph is not None
        ):
            raise ValueError("Use the verifier with its original full-graph runner")
        if decoder is not None and (verifier is not None or self.graph is None):
            raise ValueError("Native decode requires a greedy CUDA graph")
        start = perf_counter()
        self.prefill(prompt, chunk_size)
        first = self.token.item()
        first_time = perf_counter()
        # Choose once using the largest position this request can write.
        graph = (
            self.short_graph
            if prompt.shape[1] + output_tokens - 1 <= self.short_limit
            else self.graph
        )
        ids = [first]
        if decoder is not None:
            if first not in stop_ids:
                ids.extend(decoder(graph, self.token, output_tokens - 1, stop_ids))
            return ids, first_time - start, perf_counter() - first_time
        history = None
        if verifier is not None:
            history = bytearray(array("I", prompt[0].tolist() + ids))
        while len(ids) < output_tokens and ids[-1] not in stop_ids:
            if verifier is not None and len(ids) + verifier.width <= output_tokens:
                draft = verifier.propose(history)
                if len(draft) == verifier.width - 1:
                    accepted = verifier.step(ids[-1], draft, stop_ids)
                    ids.extend(accepted)
                    history.extend(array("I", accepted).tobytes())
                    continue
            if graph is None:
                self.step()
            else:
                graph.replay()
            ids.append(self.token.item())
            if history is not None:
                history.extend(array("I", [ids[-1]]).tobytes())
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


@triton.jit
def _score2(X, W, Scale, Scores, D: tl.constexpr, ROWS: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, D // 4)
    w = tl.load(W + rows[:, None] * (D // 4) + cols[None, :]).to(tl.int32)
    accum = tl.full((ROWS, D // 4), 0.0, tl.float32)
    for i in tl.static_range(4):
        x = tl.load(X + cols + i * (D // 4)).to(tl.float32)
        accum += (((w >> (2 * i)) & 3).to(tl.float32) * 2.0 - 3.0) * x[None, :]
    scores = tl.sum(accum, axis=1) * tl.load(Scale + rows)
    tl.store(Scores + rows, scores)


def _pack2(part):
    # Alternate nearest-level assignment and least-squares fitting of
    # one scale per vocabulary row for the four levels -3, -1, 1, 3.
    scale = part.square().mean(1).sqrt().clamp_min_(1e-12) * 0.5
    for _ in range(3):
        q = ((part / scale[:, None] + 3) * 0.5).round().clamp_(0, 3)
        levels = q * 2 - 3
        scale = ((part * levels).sum(1) / levels.square().sum(1)).clamp_min_(1e-12)
    a, b, c, d = q.byte().chunk(4, dim=1)
    return a | (b << 2) | (c << 4) | (d << 6), scale


class Shortlist:
    """Rank vocabulary rows in INT2 or INT4, then rescore candidates with original weights."""

    @torch.inference_mode()
    def __init__(self, weight, bits=4):
        if bits not in (2, 4):
            raise ValueError("Expected 2 or 4 shortlist bits")
        self.score = _score2 if bits == 2 else _score
        self.weight = weight
        rows, width = weight.shape
        if rows % 4 or width != 2048:
            raise ValueError("Expected LFM3 vocabulary projection dimensions")
        self.packed = torch.empty(
            (rows, width * bits // 8), device=weight.device, dtype=torch.uint8
        )
        self.scale = torch.empty(rows, device=weight.device, dtype=torch.float32)
        self.scores = torch.empty_like(self.scale)
        for i in range(0, rows, 4096):
            part = weight[i : i + 4096].float()
            if bits == 2:
                packed, scale = _pack2(part)
                self.packed[i : i + 4096].copy_(packed)
                self.scale[i : i + 4096].copy_(scale)
                continue
            scale = part.abs().amax(1).clamp_min_(1e-12) / 7
            self.scale[i : i + 4096].copy_(scale)
            q = ((part / scale[:, None]).round().clamp_(-7, 7) + 8).to(torch.uint8)
            self.packed[i : i + 4096].copy_(
                q[:, : width // 2] | (q[:, width // 2 :] << 4)
            )

    def __call__(self, x):
        rows, width = self.weight.shape
        self.score[(rows // 4,)](
            x, self.packed, self.scale, self.scores, width, 4, num_warps=4
        )
        candidates = self.scores.topk(128, sorted=False).indices.sort().values
        scores = torch.mv(self.weight.index_select(0, candidates), x.flatten())
        return candidates.gather(0, scores.argmax().view(1)).view(1, 1)
