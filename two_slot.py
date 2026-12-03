"""Experimental two-request greedy scheduling for LFM3 QAD on RTX PRO 2000."""

from collections import deque
from dataclasses import dataclass

import torch
from fast import Runner, _conv_step, _decode_qkv, rms
from suffix import _project
from torch.nn import functional as F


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
    for j, r in enumerate(rs):
        r.token.copy_(r.shortlist(body.embedding_norm(x[:, j : j + 1])))
        r.position.add_(1)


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
        self.runners = [Runner(model, capacity, 2) for _ in self.live]
        for r in self.runners:
            r.capture()
        with torch.inference_mode():
            self.graph = capture(self.runners)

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
        for i, r in enumerate(self.runners):
            if self.live[i] is None and self.queue:
                job = self.queue.popleft()
                r._restore_prefix(job.prompt, self.chunk)
                self.live[i] = job
        ready = [
            i for i, j in enumerate(self.live) if j and j.offset == j.prompt.shape[1]
        ]
        emit = []
        if len(ready) == 2:
            self.graph.replay()
        elif ready:
            self.runners[ready[0]].graph.replay()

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
            end = min(start + self.chunk, j.prompt.shape[1])
            final = end == j.prompt.shape[1]
            positions = torch.arange(start, end, device=j.prompt.device)[None]
            token = r.forward(
                j.prompt[:, start:end], positions, start, need_logits=final
            )
            j.offset = end
            if final:
                r.token.copy_(token)
                r.position.fill_(end)
                collect(i)
            break
        return emit
