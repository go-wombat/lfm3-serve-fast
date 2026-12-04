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

Q4 weights stay on the GPU. For up to 32 tokens, Tensor Cores consume Q4 weights unpacked directly into BF16 registers. Larger chunks expand one projection at a time and release temporary buffers after prefill. Decode reads packed weights directly. INT2 ranking selects 128 candidates for rescoring from the original Q6_K vocabulary in pinned RAM.

The cache grows in 1,024-token increments and shrinks when a request needs less than half its capacity. Matching prompt chunks reuse global KV rows and a snapshot of the sliding windows and convolution history.

On RTX PRO 2000, short requests used 1,216 MiB VRAM and about 787 MiB host PSS. The previous Python server reserved two full windows and used 7,032 MiB VRAM and about 2,080 MiB PSS. A repeated document took 185 ms after 4.215 s on the first request, with identical output.

## Single request

The native measurements use local streaming HTTP, repeated project notes and 65 generated tokens. Time to first output includes prompt processing. Python rates are the earlier single-sequence graph measurements at the same lengths, with a different prompt ending.

| Input | First output | Rust tok/s | Previous Python tok/s |
|---:|---:|---:|---:|
| 1,024 | 114 ms | 215 | 232 |
| 8,192 | 815 ms | 195 | 220 |
| 32,768 | 3.70 s | 155 | 176 |
| 131,007 (first native build) | 22.20 s | 86 | — |

On a 30-token invoice prompt, median warm HTTP time for one output token fell from 18.63 to 13.47 ms. All eight short responses matched the previous native build. Specializing Q4 projections for the two input widths and staging selected Q6 rows in shared memory improved decode. Grouping sibling projections saved less than 1%. Reading four KV rows ahead slowed 32K decode from 155 to 146 tokens/s. Both experiments were dropped.

## Output comparison

With the same QAD weights, Python BF16 prefill and Rust agreed on seven of eight answers after removing special tags. The remaining difference was Python code wording. Changing only Python prefill to FP8 changed invoice formatting and the Spanish capital answer. Both precisions produced the wrong arithmetic answer and repeated Paris around a closing thinking tag. Streaming and a Madrid weather tool call worked.

The causal prompt kernel adapts [d1 text attention](https://github.com/go-wombat/d1-serve-fast/blob/main/rust/text.cu) for a sliding KV ring. See LICENSE.d1. Related work includes [FlashAttention](https://arxiv.org/abs/2205.14135), [HiRE](https://arxiv.org/abs/2402.09360) and [PowerInfer](https://arxiv.org/abs/2312.12456).
