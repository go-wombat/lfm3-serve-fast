"""Capture the first, complete short prompt with a separate zero padding segment."""

import copy

import torch

from fast import _prefill_qk, rms
from qad import project_many, project_mlp


class ShortPrefill:
    def __init__(self, source, sizes=(32, 48, 64, 80, 96, 112, 128)):
        self.r = copy.copy(source)
        self.sizes = sizes
        assert max(sizes) <= source.window
        self.r.history = {i: torch.zeros_like(x) for i, x in source.history.items()}
        self.r.kv = {
            i: torch.zeros_like(x[:, : max(sizes)]) for i, x in source.kv.items()
        }
        self.captured = {}
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        # The scheduler consumes each result before replaying another graph.
        pool = torch.cuda.graph_pool_handle()
        with torch.cuda.stream(side):
            for n in sizes:
                ids = torch.zeros((1, n), device="cuda", dtype=torch.long)
                pad = torch.tensor([1], device="cuda", dtype=torch.int32)
                for _ in range(2):
                    self.forward(ids, pad)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool, stream=side):
                    token = self.forward(ids, pad)
                self.captured[n] = (graph, ids, pad, token)
        torch.cuda.current_stream().wait_stream(side)

    def forward(self, ids, pad):
        r = self.r
        body = r.model.model
        n = ids.shape[1]
        pos = torch.arange(n, device=ids.device) - pad
        # Keep real tokens at their original KV offsets. Padding forms an
        # independent attention sequence and contributes zeros to convolution.
        dest = pos.remainder(n)
        cu = torch.cat((torch.zeros_like(pad), pad, torch.full_like(pad, n)))
        x = body.embed_tokens(ids) * (pos >= 0)[None, :, None]
        rot = {
            kind: body.rotary_emb(x, pos[None], layer_type=kind)
            for kind in body.rotary_emb.rope_type
        }
        for i, layer in enumerate(body.layers):
            h = rms(layer.operator_norm, x, fused=True)
            if layer.is_attention_layer:
                a = layer.self_attn
                q, k, v, gate = project_many(
                    h, a.q_proj, a.k_proj, a.v_proj, a.gate_proj
                )
                qo = torch.empty_like(q).view(n, 16, 128)
                ko = torch.empty_like(k).view(n, 4, 128)
                v = v.view(n, 4, 128)
                _prefill_qk[(20 * n,)](
                    q,
                    k,
                    a.q_norm.weight,
                    a.k_norm.weight,
                    *rot[layer.layer_type],
                    qo,
                    ko,
                    a.q_norm.variance_epsilon,
                    num_warps=1,
                    enable_fp_fusion=False,
                )
                keys, values = r.kv[i].unbind()
                keys.index_copy_(0, dest, ko)
                values.index_copy_(0, dest, v)
                y = torch.ops.aten._flash_attention_forward(
                    qo, ko, v, cu, cu, n, n, 0.0, True, False
                )[0]
                y = a.o_proj((y[None] * gate.sigmoid().unsqueeze(-1)).flatten(2))
            else:
                r.history[i].zero_()
                y = r.convolution(i, layer.conv.layer, h, False)
            x = rms(layer.post_operator_norm, y, x, True)
            h = rms(layer.ffn_norm, x, fused=True)
            x = rms(layer.post_ffn_norm, project_mlp(h, layer.feed_forward), x, True)
        return r.shortlist(body.embedding_norm(x[:, -1:]))

    def run(self, r, prompt):
        length = prompt.shape[1]
        n = next(n for n in self.sizes if n >= length)
        graph, ids, pad, token = self.captured[n]
        ids[:, n - length :].copy_(prompt)
        pad.fill_(n - length)
        graph.replay()
        for i, x in self.r.history.items():
            r.history[i].copy_(x)
        for i, x in self.r.kv.items():
            r.kv[i][:, :length].copy_(x[:, :length])
        r.position.fill_(length)
        r.token.copy_(token)
