"""Experimental two-request greedy scheduling for LFM3 QAD on RTX PRO 2000."""

from collections import deque
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from torch.nn import functional as F

from fast import Runner, _conv_step, _decode_qkv, rms
from short_prefill import ShortPrefill
from suffix import _project


@triton.jit
def rank(X, W, S, O, N: tl.constexpr, R: tl.constexpr):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    j = tl.arange(0, 512)
    w = tl.load(W + rows[:, None] * 512 + j[None, :]).to(tl.int32)
    a = tl.full((R, 512), 0.0, tl.float32)
    b = tl.full((R, 512), 0.0, tl.float32)
    for i in tl.static_range(4):
        v = ((w >> (2 * i)) & 3).to(tl.float32) * 2.0 - 3.0
        a += v * tl.load(X + i * 512 + j)[None, :].to(tl.float32)
        b += v * tl.load(X + 2048 + i * 512 + j)[None, :].to(tl.float32)
    scale = tl.load(S + rows)
    tl.store(O + rows, tl.sum(a, 1) * scale)
    tl.store(O + N + rows, tl.sum(b, 1) * scale)


def finish(rs, body, x):
    shorts = rs[0].shortlist
    x = body.embedding_norm(x)
    n = shorts.scale.numel()
    scores = torch.empty((2, n), device=x.device, dtype=torch.float32)
    rank[(n // 4,)](x, shorts.packed, shorts.scale, scores, n, 4, num_warps=4)
    for j, r in enumerate(rs):
        ids = scores[j].topk(128, sorted=False).indices.sort().values
        vals = torch.mv(shorts.weight.index_select(0, ids), x[0, j])
        r.token.copy_(ids.gather(0, vals.argmax().view(1)).view(1, 1))
        r.position.add_(1)


def pair(rs):
    body = rs[0].model.model
    x = body.embed_tokens(torch.cat([r.token for r in rs], 1))
    rot = [
        {
            k: body.rotary_emb(x[:, :1], r.position[None], layer_type=k)
            for k in body.rotary_emb.rope_type
        }
        for r in rs
    ]
    for i, l in enumerate(body.layers):
        norm = rms(l.operator_norm, x, fused=True)
        if l.is_attention_layer:
            a = l.self_attn
            q, k, v, g = a.packed_group(norm)
            ys = []
            for j, r in enumerate(rs):
                keys, values = r.kv[i].unbind()
                o = q.new_empty((1, 16, 128))
                cu = torch.empty_like(r.cu_query)
                _decode_qkv[(20,)](
                    q[0, j],
                    k[0, j],
                    v[0, j],
                    a.q_norm.weight,
                    a.k_norm.weight,
                    *rot[j][l.layer_type],
                    o,
                    keys,
                    values,
                    r.position,
                    cu,
                    a.q_norm.variance_epsilon,
                    keys.shape[0],
                    num_warps=1,
                    enable_fp_fusion=False,
                )
                ys.append(
                    torch.ops.aten._flash_attention_forward(
                        o,
                        keys,
                        values,
                        r.cu_query,
                        cu,
                        1,
                        keys.shape[0],
                        0.0,
                        False,
                        False,
                    )[0]
                )
            y = _project(
                a.o_proj,
                (torch.cat(ys) * g[0].sigmoid().unsqueeze(-1)).reshape(1, 2, -1),
            )
        else:
            a = l.conv.layer
            b, c, v = _project(a.in_proj, norm)[0].chunk(3, -1)
            y = torch.empty_like(x)
            for j, r in enumerate(rs):
                _conv_step[(x.shape[-1] // 64,)](
                    b[j],
                    c[j],
                    v[j],
                    r.history[i],
                    a.conv.weight,
                    y[0, j],
                    a.L_cache,
                    num_warps=2,
                )
            y = _project(a.out_proj, y)
        x = rms(l.post_operator_norm, y, x, True)
        a = l.feed_forward
        gate, up = a.packed_group(rms(l.ffn_norm, x, fused=True))
        x = rms(l.post_ffn_norm, _project(a.w2, F.silu(gate) * up), x, True)
    finish(rs, body, x)


def capture(rs):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            pair(rs)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg, stream=s):
            pair(rs)
    torch.cuda.current_stream().wait_stream(s)
    return cg


@dataclass
class Request:
    key: object
    prompt: torch.Tensor
    remaining: int
    stops: frozenset
    offset: int = 0
    position: int = 0


class TwoSlot:
    """Single-owner scheduler. Call step until idle. Submit between steps."""

    def __init__(self, model, capacity, chunk=1024):
        if not getattr(model, "qad", False) or chunk < 1:
            raise ValueError("Expected QAD and a positive chunk size")
        if torch.cuda.get_device_name() != "NVIDIA RTX PRO 2000 Blackwell":
            raise RuntimeError(
                "This experiment is restricted to RTX PRO 2000 Blackwell"
            )
        self.capacity = capacity
        self.chunk = chunk
        self.queue = deque()
        self.live = [None, None]
        self.next_prompt = 0
        self.short_limit = 16384 if capacity > 16384 else 0
        self.runners = [
            Runner(model, capacity, 2, reuse_prefix=True),
            Runner(model, capacity, False, reuse_prefix=True),
        ]
        # Both streams use the same vocabulary and run on one CUDA stream.
        self.runners[1].shortlist = self.runners[0].shortlist
        for r in self.runners:
            r.capture(self.short_limit)
        with torch.inference_mode():
            self.short_prefill = None
            if capacity >= 128 and chunk >= 128 and model.model.layers[0].feed_forward.w1.fp8:
                self.short_prefill = ShortPrefill(self.runners[0])
            self.graph = capture(self.runners)
            if self.short_limit:
                original = [r.kv for r in self.runners]
                try:
                    for r in self.runners:
                        r.kv = {
                            i: (
                                v[:, : self.short_limit] if v.shape[1] > r.window else v
                            )
                            for i, v in r.kv.items()
                        }
                    self.short_graph = capture(self.runners)
                finally:
                    for r, kv in zip(self.runners, original):
                        r.kv = kv

    def _admit(self, i, job):
        r = self.runners[i]
        cached = r._prefix
        job.offset = r._restore_prefix(job.prompt, self.chunk)
        if job.offset:
            r._prefix = cached
        self.live[i] = job

    def submit(self, key, prompt, max_tokens, stops=()):
        if (
            prompt.ndim != 2
            or prompt.shape[0] != 1
            or not prompt.shape[1]
            or prompt.dtype != torch.long
            or not prompt.is_cuda
            or max_tokens < 1
            or prompt.shape[1] + max_tokens - 1 > self.capacity
        ):
            raise ValueError("Expected one nonempty CUDA int64 prompt within capacity")
        self.queue.append(Request(key, prompt, max_tokens, frozenset(stops)))

    def __bool__(self):
        return bool(self.queue or any(self.live))

    @torch.inference_mode()
    def step(self):
        free = [i for i, j in enumerate(self.live) if j is None]
        while free and self.queue:
            job = self.queue.popleft()

            def match(i, job=job):
                cached = self.runners[i]._prefix
                if cached is None:
                    return 0
                ids = cached[0]
                n = ids.shape[1]
                return (
                    n
                    if n < job.prompt.shape[1] and torch.equal(ids, job.prompt[:, :n])
                    else -1
                )

            i = max(free, key=match) if len(free) > 1 else free[0]
            free.remove(i)
            self._admit(i, job)
        ready = [
            i for i, j in enumerate(self.live) if j and j.offset == j.prompt.shape[1]
        ]
        emit = []
        longest = max((self.live[i].position for i in ready), default=0)
        short = 4096 <= longest < self.short_limit
        if len(ready) == 2:
            (self.short_graph if short else self.graph).replay()
        elif ready:
            r = self.runners[ready[0]]
            (r.short_graph if short else r.graph).replay()
        for i in ready:
            self.live[i].position += 1

        def collect(i):
            j = self.live[i]
            token = self.runners[i].token.item()
            j.remaining -= 1
            done = j.remaining == 0 or token in j.stops
            emit.append((j.key, token, done))
            if done:
                self.live[i] = None

        for i in ready:
            collect(i)
        # Consume one prompt chunk. Decode already active slots between chunks.
        for i in (self.next_prompt, 1 - self.next_prompt):
            j = self.live[i]
            if j is None or i in ready:
                continue
            r = self.runners[i]
            self.next_prompt = 1 - i
            start = j.offset
            length = j.prompt.shape[1]
            if (
                start == 0
                and self.short_prefill is not None
                and 2 <= length <= self.short_prefill.sizes[-1]
            ):
                self.short_prefill.run(r, j.prompt)
                j.offset = j.position = length
                collect(i)
                break
            end = min(start + self.chunk, j.prompt.shape[1])
            final = end == j.prompt.shape[1]
            positions = torch.arange(start, end, device=j.prompt.device)[None]
            token = r.forward(
                j.prompt[:, start:end], positions, start, need_logits=final
            )
            j.offset = end
            boundary = ((j.prompt.shape[1] - 1) // self.chunk) * self.chunk
            if end == boundary:
                r._prefix = (
                    j.prompt[:, :end].clone(),
                    self.chunk,
                    tuple(x.clone() for x in r._rolling_state()),
                )
            if final:
                j.position = end
                r.token.copy_(token)
                r.position.fill_(end)
                collect(i)
            break
        return emit
