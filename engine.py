"""Run the LFM3 NVFP4 checkpoint with PyTorch and FlashInfer."""

import argparse
import importlib
import json
import sys
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter
from types import ModuleType

import torch
from flashinfer import fp4_quantize, mm_fp4
from flashinfer.quantization import block_scale_interleave
from safetensors.torch import safe_open
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer


class Nvfp4Linear(nn.Module):
    def __init__(self, checkpoint, name):
        super().__init__()
        weight = checkpoint.get_tensor(f"{name}.weight")
        scale = checkpoint.get_tensor(f"{name}.weight_scale")
        input_scale = checkpoint.get_tensor(f"{name}.input_scale").reshape(1)
        weight_scale = checkpoint.get_tensor(f"{name}.weight_scale_2").reshape(1)
        if scale.shape[0] % 128 or scale.shape[1] % 4:
            raise ValueError(f"Unaligned NVFP4 scale tensor for {name}")
        interleaved = (
            block_scale_interleave(scale.view(torch.uint8))
            .view(torch.float8_e4m3fn)
            .reshape(scale.shape)
        )
        self.register_buffer("weight", weight.T, persistent=False)
        self.register_buffer("scale", interleaved.T, persistent=False)
        self.register_buffer(
            "input_scale_inv", input_scale.reciprocal(), persistent=False
        )
        self.register_buffer("alpha", input_scale * weight_scale, persistent=False)

    def forward(self, inputs):
        packed, scale = fp4_quantize(
            inputs.flatten(0, -2).contiguous(), self.input_scale_inv
        )
        result = mm_fp4(
            packed,
            self.weight,
            scale,
            self.scale,
            self.alpha,
            inputs.dtype,
            backend="cutlass",
        )
        return result.reshape(*inputs.shape[:-1], self.weight.shape[1])


class ChunkedShortConv(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(
        self, hidden_states, past_key_values=None, attention_mask=None, seq_idx=None
    ):
        layer = self.layer
        if (
            hidden_states.shape[1] == 1
            or past_key_values is None
            or not past_key_values.has_previous_state(layer.layer_idx)
        ):
            return layer(hidden_states, past_key_values, attention_mask, seq_idx)
        if attention_mask is not None or seq_idx is not None:
            raise ValueError("Chunked convolution requires a single unpadded sequence")

        b, c, x = layer.in_proj(hidden_states).transpose(-1, -2).chunk(3, dim=-2)
        state = past_key_values.layers[layer.layer_idx].conv_states
        if isinstance(state, dict):
            state = state[0]
        window = torch.cat((state[..., 1 - layer.L_cache :], b * x), dim=-1)
        past_key_values.update_conv_state(
            window[..., -layer.L_cache :].contiguous(), layer.layer_idx
        )
        convolved = F.conv1d(
            window, layer.conv.weight, layer.conv.bias, groups=x.shape[-2]
        )
        return layer.out_proj((c * convolved).transpose(-1, -2).contiguous())


def load_model(path, gguf_path=None):
    # Import the two Python files shipped with the local checkpoint.
    package_name = "lfm3_checkpoint"
    package = ModuleType(package_name)
    package.__path__ = [str(path)]
    sys.modules[package_name] = package
    definition = importlib.import_module(f"{package_name}.modeling_lfm3")
    config = definition.Lfm3Config.from_pretrained(path, local_files_only=True)
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = definition.Lfm3ForCausalLM(config)
    model.model.rotary_emb = definition.Lfm3RotaryEmbedding(config, device="cuda")
    if gguf_path is not None:
        import qad

        qad.load(model, gguf_path)
    else:
        with safe_open(
            str(path / "model.safetensors"), framework="pt", device="cuda:0"
        ) as checkpoint:
            names = checkpoint.keys()
            packed_layers = {
                key.removesuffix(".input_scale")
                for key in names
                if key.endswith(".input_scale")
            }
            for name in sorted(packed_layers):
                parent, _, child = name.rpartition(".")
                setattr(
                    model.get_submodule(parent), child, Nvfp4Linear(checkpoint, name)
                )
            params = {
                key: checkpoint.get_tensor(key)
                for key in names
                if key.rpartition(".")[0] not in packed_layers
            }
            # The checkpoint stores the embedding once and ties it to the output head.
            params["lm_head.weight"] = params["model.embed_tokens.weight"]
            model.load_state_dict(params, assign=True)
            model.tie_weights()
    for layer in model.model.layers:
        if isinstance(getattr(layer, "conv", None), definition.Lfm3ShortConv):
            layer.conv = ChunkedShortConv(layer.conv)
    return model.eval()


@torch.inference_mode()
def generate(model, prompt, output_tokens, prefill_chunk=1024, stop_ids=()):
    start = perf_counter()
    cache = None
    for chunk in prompt.split(prefill_chunk, dim=1):
        output = model(
            input_ids=chunk, past_key_values=cache, use_cache=True, logits_to_keep=1
        )
        cache = output.past_key_values
    token = output.logits[:, -1].argmax(dim=-1, keepdim=True)
    first = token.item()
    first_time = perf_counter()
    generated = [token]
    for _ in range(output_tokens - 1):
        if stop_ids and generated[-1].item() in stop_ids:
            break
        output = model(
            input_ids=token,
            past_key_values=output.past_key_values,
            use_cache=True,
            logits_to_keep=1,
        )
        token = output.logits[:, -1].argmax(dim=-1, keepdim=True)
        generated.append(token)
    ids = torch.cat(generated, dim=1).flatten().tolist()
    finish = perf_counter()
    assert ids[0] == first
    return ids, first_time - start, finish - first_time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--lengths", type=int, nargs="+", default=[1024])
    parser.add_argument("--output-tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--prefill-chunk", type=int, default=1024)
    parser.add_argument(
        "--backend", choices=["graph", "eager", "reference"], default="graph"
    )
    parser.add_argument(
        "--short-graph",
        type=int,
        default=0,
        help="Optional second decode graph for requests fitting this token limit. Attention rounding may change.",
    )
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--prompt", help="Generate a chat answer instead of benchmarking"
    )
    parser.add_argument(
        "--shortlist",
        nargs="?",
        type=int,
        choices=(2, 4),
        const=4,
        help="Approximate vocabulary ranking (default 4 bits when enabled) and BF16 rescoring",
    )
    parser.add_argument(
        "--gguf", type=Path, help="LiquidAI LFM3-1.7B QAD-Q4_0 GGUF weights"
    )
    parser.add_argument("--fp8-prefill", action="store_true")
    parser.add_argument(
        "--draft-tokens",
        type=int,
        choices=(1, 2, 4),
        help="Try this many tokens from a previous matching suffix on repetitive text",
    )
    parser.add_argument(
        "--draft-example", help="Optional sample output used only for proposing tokens"
    )
    parser.add_argument(
        "--rust-decode", action="store_true", help="Replay greedy CUDA graphs in Rust"
    )
    args = parser.parse_args()
    if args.rust_decode and (args.backend != "graph" or args.draft_tokens):
        parser.error("--rust-decode requires greedy graph mode")
    if args.draft_example and not args.draft_tokens:
        parser.error("--draft-example requires --draft-tokens")
    if args.draft_tokens and (
        not args.gguf
        or not args.shortlist
        or args.backend != "graph"
        or args.short_graph
    ):
        parser.error("--draft-tokens requires QAD, --shortlist and the full graph only")
    if args.fp8_prefill and (not args.gguf or args.backend == "reference"):
        parser.error("--fp8-prefill requires --gguf and the graph or eager backend")
    if min(*args.lengths, args.output_tokens, args.repeats, args.prefill_chunk) < 1:
        parser.error(
            "lengths, output-tokens, repeats, and prefill-chunk must be positive"
        )
    tokenizer = AutoTokenizer.from_pretrained(
        args.checkpoint, local_files_only=True, trust_remote_code=True
    )
    chat = tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": args.prompt
                if args.prompt is not None
                else "What is the capital of France? Give a short answer.",
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prompt = tokenizer(chat, return_tensors="pt", add_special_tokens=False)[
        "input_ids"
    ].cuda()
    eos = json.loads((args.checkpoint / "generation_config.json").read_text())[
        "eos_token_id"
    ]
    stop_ids = set(eos if isinstance(eos, list) else [eos])
    model = load_model(args.checkpoint.resolve(), args.gguf)
    capacity = prompt.shape[1] + args.output_tokens
    if args.prompt is None:
        capacity = max(capacity + 16, max(args.lengths) + args.output_tokens)
    if capacity > model.config.max_position_embeddings:
        parser.error("Input and output exceed the checkpoint context length")
    run = partial(generate, model)
    packed = []
    if args.backend != "reference":
        from fast import Runner

        if args.gguf:
            from qad import Q4Linear

            for layer in model.modules():
                if isinstance(layer, Q4Linear):
                    packed.append(layer)
                    layer.decode = True
                    if args.fp8_prefill:
                        layer.prepare_fp8(keep_reference=args.verify)
        runner = Runner(model, capacity, shortlist=args.shortlist)
        if args.backend == "graph":
            runner.capture(short_limit=min(args.short_graph, capacity))
        run = runner.generate
        if args.rust_decode:
            from rust_decode import RustDecode

            run = partial(run, decoder=RustDecode())
        if args.draft_tokens:
            from suffix import SuffixVerifier

            example = (
                tokenizer.encode(args.draft_example, add_special_tokens=False)
                if args.draft_example
                else ()
            )
            run = partial(
                run,
                verifier=SuffixVerifier(runner, args.draft_tokens, example_ids=example),
            )
    failures = []

    def verify(prompt, ids, count, stops=()):
        if not args.verify:
            return
        for layer in packed:
            layer.decode = False
        try:
            reference, _, _ = generate(model, prompt, count, args.prefill_chunk, stops)
        finally:
            for layer in packed:
                layer.decode = True
        prefix = next(
            (i for i, pair in enumerate(zip(ids, reference)) if pair[0] != pair[1]),
            min(len(ids), len(reference)),
        )
        print(
            {
                "input_tokens": prompt.shape[1],
                "matching_prefix": prefix,
                "exact": ids == reference,
            },
            flush=True,
            file=sys.stderr,
        )
        if ids != reference:
            failures.append(prompt.shape[1])

    if args.prompt is not None:
        ids, _, _ = run(prompt, args.output_tokens, args.prefill_chunk, stop_ids)
        verify(prompt, ids, args.output_tokens, stop_ids)
        print(tokenizer.decode(ids, skip_special_tokens=True))
        return int(bool(failures))
    passage = (
        "In the quarterly project review, the engineering team documented milestones, risks, "
        "measurements, customer feedback, and next steps for the coming release. "
        "The notes list weekly status updates, open tickets, and the owners of each action. "
    )
    pattern = tokenizer.encode(passage, add_special_tokens=False)
    ids, _, _ = run(prompt, 16, args.prefill_chunk, stop_ids)
    print({"chat_smoke": tokenizer.decode(ids, skip_special_tokens=True)}, flush=True)
    for length in args.lengths:
        prompt = torch.tensor(
            [pattern * ((length + len(pattern) - 1) // len(pattern))], device="cuda"
        )[:, :length].contiguous()
        samples = []
        for _ in range(args.repeats + 1):
            ids, ttft, decode = run(prompt, args.output_tokens, args.prefill_chunk)
            samples.append((ttft, decode))
        verify(prompt, ids, args.output_tokens)
        print(
            {
                "input_tokens": length,
                "output_tokens": len(ids),
                "ttft_ms": round(median(s[0] for s in samples[1:]) * 1000),
                "decode_tokens_per_sec": round(
                    (len(ids) - 1) / median(s[1] for s in samples[1:]), 1
                ),
                "token_ids": ids[:16],
            },
            flush=True,
        )

    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
