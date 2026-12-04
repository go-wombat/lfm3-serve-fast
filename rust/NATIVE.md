# LFM3 on Rust and CUDA

The native server reads LiquidAI LFM3-1.7B-QAD-Q4_0 directly. It needs the GGUF, tokenizer.json and chat_template.jinja. No Python model code runs.

Build in the existing CUDA 13 development environment with Rust 1.88 or newer. Run from this directory.

```sh
./compile-cuda.sh
cargo build --release --locked
cp liblfm.so target/release/
target/release/lfm3 /models/model.gguf /weights 127.0.0.1:8080
```

Set CUDA_ARCH=sm_120 for a build without a visible GPU. Keep liblfm.so beside the executable and cuBLAS 13 on the library path. In Docker, bind to 0.0.0.0:8080 on the private network without publishing the port.

The server supports /health, /v1/models and /v1/chat/completions with greedy decoding, streaming, thinking and function calls. One request runs at a time.

## Memory

All model weights and KV state stay on the GPU. For up to 32 tokens, Tensor Cores consume Q4 weights unpacked directly into BF16 registers. Larger chunks expand one projection at a time and release temporary buffers after prefill. Decode reads packed weights directly. INT2 ranking selects 128 candidates for rescoring from the original Q6_K vocabulary in VRAM.

The cache grows in 1,024-token increments and shrinks when a request needs less than half its capacity. Matching prompt chunks reuse global KV rows and a snapshot of the sliding windows and convolution history.

On RTX PRO 2000, a short request uses 1,422 MiB VRAM and about 570 MiB host PSS. At 131,007 input tokens plus 65 generated tokens, observed VRAM peaked at 3,022 MiB and settled at 2,966 MiB. The previous Python server reserved two full windows and used 7,032 MiB VRAM.

## Single request

Local streaming HTTP, repeated project notes and 65 generated tokens. Both vocabulary placements use the same Q4 layers, INT2 ranking and BF16 cache.

| Input | GPU first output | GPU tok/s | RAM vocabulary tok/s |
|---:|---:|---:|---:|
| 1,024 | 113 ms | 215.2 | 214.3 |
| 8,192 | 809 ms | 197.5 | 197.5 |
| 32,768 | 3.69 s | 160.6 | 160.7 |
| 131,007 | 22.12 s | 93.4 | — |

Moving the Q6 table from RAM to VRAM preserved all eight short answers and both long document answers. The 30-token invoice prompt took 13.51 ms for one output token, compared with 13.60 ms with the table in RAM.

At global cache capacities of 4,096 tokens and above, one warp shares each KV row across four query heads. This raised 32K decode from 155.2 to 160.7 tokens/s with the RAM vocabulary. Short and sliding windows keep one head per warp. Alternate Q4 unpacking and unroll factors gave no meaningful gain. Grouping sibling projections saved less than 1%. Reading four KV rows ahead slowed 32K decode.

## Output comparison

With the same QAD weights, Python BF16 prefill and Rust agreed on seven of eight answers after removing special tags. The remaining difference was Python code wording. Changing only Python prefill to FP8 changed invoice formatting and the Spanish capital answer. Both precisions produced the wrong arithmetic answer and repeated Paris around a closing thinking tag. Streaming and a Madrid weather tool call worked.

The causal prompt kernel adapts [d1 text attention](https://github.com/go-wombat/d1-serve-fast/blob/main/rust/text.cu) for a sliding KV ring. See LICENSE.d1. Related work includes [FlashAttention](https://arxiv.org/abs/2205.14135), [HiRE](https://arxiv.org/abs/2402.09360) and [PowerInfer](https://arxiv.org/abs/2312.12456).
