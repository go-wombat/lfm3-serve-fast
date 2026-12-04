# LFM3 on Rust and CUDA

The native server reads LiquidAI LFM3-1.7B-QAD-Q4_0 directly. It needs the GGUF, tokenizer.json and chat_template.jinja. No Python model code runs.

Build in the existing CUDA 13 development environment with Rust 1.88 or newer. Run from this directory.

```sh
./compile-cuda.sh
cargo build --release --locked
cp liblfm.so target/release/
target/release/lfm3 /models/model.gguf /weights 127.0.0.1:8080
```

Set CUDA_ARCH=sm_120 for a build without a visible GPU. Keep liblfm.so beside the executable and cuBLASLt 13 on the library path. In Docker, bind to 0.0.0.0:8080 on the private network without publishing the port.

The server supports /health, /v1/models and /v1/chat/completions with greedy decoding, streaming, thinking and function calls. One request runs at a time.

## Layer looping

Add `layer_loop` to the JSON body of `POST /v1/chat/completions` to repeat a block for one request.

```json
{
  "model": "lfm3-1.7b",
  "messages": [{"role": "user", "content": "What is 17 times 23?"}],
  "layer_loop": {"start": 10, "end": 13, "passes": 2}
}
```

Layers are zero-based and both endpoints are included. The example runs 0–9, 10–13 twice, then 14–23. Choose layers 0–22. The final convolution keeps its short history optimization. Omit the field or set it to `false` for ordinary inference.

- `passes` counts total visits, defaults to 2 and accepts 2–8.
- `scale` defaults to `1 / passes`. Each pass returns `input + scale * (output - input)`. Set it to 1 for a plain repeat.
- Prompt and decode use the same order. Visits share GPU weights and keep independent KV and convolution state. Changing the setting clears the prefix cache and rebuilds the decode graph.

On the first 40 GSM8K test questions, ordinary inference scored 25/40, two passes over layers 10–13 scored 25/40 at scale 0.5 and 21/40 at scale 1. We appended “Show brief calculations. End with the final number after ####.” and scored the last number after the marker within 192 generated tokens. At 1K input, decode ran at 244, 211 and 212 tokens/s respectively. Short-request VRAM was 1,414, 1,424 and 1,420 MiB.

See [Inner Loop Inference](https://arxiv.org/abs/2602.14759) and [Training-Free Looped Transformers](https://arxiv.org/abs/2605.23872).

## Memory

All model weights and KV state stay on the GPU. For up to 32 tokens, Tensor Cores consume Q4 weights unpacked directly into BF16 registers. Larger chunks expand one projection at a time and release temporary buffers after prefill. Decode reads packed weights directly. INT2 ranking selects 128 candidates for rescoring from the original Q6_K vocabulary in VRAM.

The cache grows in 1,024-token increments and shrinks when a request needs less than half its capacity. Matching prompt chunks reuse global KV rows and a snapshot of the sliding windows and convolution history.

On RTX PRO 2000, a short request uses 1,414 MiB VRAM. At 131,007 input tokens plus 65 generated tokens, observed VRAM reached 3,034 MiB. The next short request returned to 1,414 MiB.

## Single request

Both builds keep all weights on the GPU. The 30-token invoice measurement is median warm HTTP latency for one output token. Longer prompts use local streaming HTTP, repeated project notes and 65 generated tokens.

| Input | First output before | First output now | Previous tok/s | Current tok/s |
|---:|---:|---:|---:|---:|
| 30 | 10.77 ms | 10.32 ms | — | — |
| 1,024 | 90.6 ms | 117.4 ms | 214.7 | 247.3 |
| 8,192 | 626 ms | 618 ms | 196.4 | 224.2 |
| 32,768 | 2.95 s | 2.93 s | 160.3 | 178.3 |
| 131,007 | 19.05 s | 18.95 s | 93.5 | 98.4 |

The baseline is the previous GPU-only release series through e25a737. A separate warm 1K request after a different prompt took 88.8 ms to first output and generated 246.9 tokens/s.

- Fusing adjacent residual and input normalizations removes 47 kernel launches per generated token. In isolation, those pairs took 64 µs combined versus 252 µs separately. See [Ada-MK](https://arxiv.org/abs/2605.11581) for related fusion work.
- Each warp now ranks four vocabulary rows using the same activations. Ranking fell from 571 to 290 µs. All 128,000 FP32 scores matched bit for bit on a synthetic input. The existing top-128 sort took only 27 µs, so we kept it after reviewing [Dr. Top-k](https://arxiv.org/abs/2109.08219).
- Convolution runs in parallel over 16-token tiles. At 1,024 tokens the kernel took 16.3 µs versus 176.6 µs, with identical output and history.
- Only seven positions reach the last convolution. Intermediate chunks skip the remaining projections in that layer.
- For full 1,024-token chunks the server prefers 256×128 or 128×128 tiles among the zero-workspace algorithms offered by cuBLASLt.
- Short prompts use a single warp per block and specialized Q4 loops for the two input widths. Transposing the MMA tile was slower.
- All 18 responses matched the previous GPU-only build, including eight boundary cases and two long-document lookups.

At global cache capacities of 4,096 tokens and above, one warp shares each KV row across four query heads. This raised 32K decode from 155.2 to 160.7 tokens/s with the RAM vocabulary. Short and sliding windows keep one head per warp. Alternate Q4 unpacking and unroll factors gave no meaningful gain. Grouping sibling projections saved less than 1%. Reading four KV rows ahead slowed 32K decode.

## Output comparison

With the same QAD weights, Python BF16 prefill and Rust agreed on seven of eight answers after removing special tags. The remaining difference was Python code wording. Changing only Python prefill to FP8 changed invoice formatting and the Spanish capital answer. Both precisions produced the wrong arithmetic answer and repeated Paris around a closing thinking tag. Streaming and a Madrid weather tool call worked.

The causal prompt kernel adapts [d1 text attention](https://github.com/go-wombat/d1-serve-fast/blob/main/rust/text.cu) for a sliding KV ring. See LICENSE.d1. Related work includes [FlashAttention](https://arxiv.org/abs/2205.14135), [HiRE](https://arxiv.org/abs/2402.09360) and [PowerInfer](https://arxiv.org/abs/2312.12456).
