"""Optional prompt lookup and greedy block verification for the QAD runner."""

from array import array

import torch
import triton
from torch.nn import functional as F

from fast import _conv_step, _decode_qkv, rms
from qad import _mv


def _project(layer, x):
    rows, width = layer.shape
    count = x.shape[1]
    out = x.new_empty((1, count, rows))
    _mv[(rows,)](
        x.contiguous(),
        layer.packed,
        layer.scales,
        out,
        width,
        triton.next_power_of_2(width // 2),
        count,
        num_warps=1 if width <= 2048 else 4,
    )
    return out


class SuffixVerifier:
    """Verify one linear draft against the same single-token Q4 arithmetic.

    Capture once before serving. One verifier belongs to one runner.
    """

    @torch.inference_mode()
    def __init__(self, runner, draft_tokens=4, min_match=None, example_ids=()):
        if not runner.qad or runner.shortlist is None or runner.graph is None:
            raise ValueError(
                "Suffix verification needs a captured QAD runner with a shortlist"
            )
        self.example = array("I", example_ids).tobytes()
        if min_match is None:
            min_match = 3 if self.example else 5
        if draft_tokens not in (1, 2, 4) or not 2 <= min_match <= 12:
            raise ValueError(
                "Expected 1, 2 or 4 draft tokens and a match length from 2 to 12"
            )
        self.runner = runner
        self.width = draft_tokens + 1
        if runner.capacity < self.width or runner.window < self.width:
            raise ValueError("Draft exceeds the available history")
        self.min_match = min_match
        runner.clear_prefix()
        self.ids = torch.zeros((1, self.width), device="cuda", dtype=torch.long)
        self.offset = torch.arange(self.width, device="cuda")
        self.history = {
            i: state.new_empty((self.width, *state.shape))
            for i, state in runner.history.items()
        }
        self.ring = {
            i: kv.new_empty((2, self.width, *kv.shape[2:]))
            for i, kv in runner.kv.items()
            if runner.model.model.layers[i].layer_type == "sliding_attention"
        }
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            runner.position.zero_()
            for _ in range(2):
                self._forward()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self._forward()
        torch.cuda.current_stream().wait_stream(stream)

    def propose(self, history):
        # Match whole token IDs. Search the most recent occurrence first.
        size = array("I").itemsize
        # An optional example supplies extra continuations without entering
        # the model context. Never match across the two independent sources.
        minimum = history[-self.min_match * size :]
        sources = [(history, len(history) - size)]
        if self.example:
            sources.append((self.example, len(self.example)))
        sources = [
            (data, end) for data, end in sources if data.rfind(minimum, 0, end) >= 0
        ]
        if not sources:
            return []
        for length in range(min(12, len(history) // size), self.min_match - 1, -1):
            suffix = history[-length * size :]
            for data, end in sources:
                while (at := data.rfind(suffix, 0, end)) >= 0:
                    if at % size == 0:
                        start = at + len(suffix)
                        return array(
                            "I", data[start : start + (self.width - 1) * size]
                        ).tolist()
                    end = at + len(suffix) - 1
        return []

    def _attention(self, index, layer, x, rotary, positions):
        runner = self.runner
        q, k, v, gate = (part[0] for part in layer.packed_group(x))
        keys, values = runner.kv[index].unbind()
        if index in self.ring:
            self.ring[index].copy_(runner.kv[index].index_select(1, self.slots))
        cos, sin = rotary
        heads = []
        # Update the ring in order and use the same attention reduction as decode.
        for j in range(self.width):
            rotated = q.new_empty((1, 16, 128))
            lengths = torch.empty_like(runner.cu_query)
            _decode_qkv[(20,)](
                q[j],
                k[j],
                v[j],
                layer.q_norm.weight,
                layer.k_norm.weight,
                cos[:, j],
                sin[:, j],
                rotated,
                keys,
                values,
                positions[j : j + 1],
                lengths,
                layer.q_norm.variance_epsilon,
                keys.shape[0],
                num_warps=1,
                enable_fp_fusion=False,
            )
            heads.append(
                torch.ops.aten._flash_attention_forward(
                    rotated,
                    keys,
                    values,
                    runner.cu_query,
                    lengths,
                    1,
                    keys.shape[0],
                    0.0,
                    False,
                    False,
                )[0]
            )
        gated = torch.cat(heads) * gate.sigmoid().unsqueeze(-1)
        return _project(layer.o_proj, gated.reshape(1, self.width, -1))

    def _convolution(self, index, layer, x):
        state = self.runner.history[index]
        b, c, v = _project(layer.in_proj, x)[0].chunk(3, dim=-1)
        out = torch.empty_like(x)
        for j in range(self.width):
            _conv_step[(x.shape[-1] // 64,)](
                b[j],
                c[j],
                v[j],
                state,
                layer.conv.weight,
                out[0, j],
                layer.L_cache,
                num_warps=2,
            )
            self.history[index][j].copy_(state)
        return _project(layer.out_proj, out)

    def _forward(self):
        runner = self.runner
        body = runner.model.model
        positions = runner.position + self.offset
        self.slots = positions.remainder(runner.window)
        x = body.embed_tokens(self.ids)
        rotary = {
            kind: body.rotary_emb(x, positions[None], layer_type=kind)
            for kind in body.rotary_emb.rope_type
        }
        for i, layer in enumerate(body.layers):
            norm = rms(layer.operator_norm, x, fused=True)
            if layer.is_attention_layer:
                y = self._attention(
                    i, layer.self_attn, norm, rotary[layer.layer_type], positions
                )
            else:
                y = self._convolution(i, layer.conv.layer, norm)
            x = rms(layer.post_operator_norm, y, x, True)
            norm = rms(layer.ffn_norm, x, fused=True)
            mlp = layer.feed_forward
            gate, up = mlp.packed_group(norm)
            y = _project(mlp.w2, F.silu(gate) * up)
            x = rms(layer.post_ffn_norm, y, x, True)
        self.predictions = torch.cat(
            [
                runner.shortlist(body.embedding_norm(x[:, j : j + 1]))
                for j in range(self.width)
            ],
            dim=1,
        )

    @torch.inference_mode()
    def step(self, last, draft, stop_ids):
        runner = self.runner
        self.ids.copy_(torch.tensor([[last, *draft]], device="cuda"))
        self.graph.replay()
        output = self.predictions[0].tolist()
        keep = 1
        while (
            keep < self.width
            and output[keep - 1] not in stop_ids
            and output[keep - 1] == draft[keep - 1]
        ):
            keep += 1
        if keep < self.width:
            # Global KV beyond the accepted prefix is masked by position.
            # Restore overwritten ring entries and the accepted convolution state.
            for i, states in self.history.items():
                runner.history[i].copy_(states[keep - 1])
            for i, old in self.ring.items():
                runner.kv[i].index_copy_(1, self.slots[keep:], old[:, keep:])
        runner.position.add_(keep)
        runner.token.fill_(output[keep - 1])
        return output[:keep]
