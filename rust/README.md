See [the standalone Rust and CUDA server](NATIVE.md) for native inference.

# Rust greedy decode experiment

The optional CLI flag `--rust-decode` runs the generation loop in a Rust shared library. Python still loads the weights, captures the graphs, processes the prompt and returns the first token. Rust borrows the executable CUDA graph and current stream for the remaining tokens. The HTTP scheduler is unchanged.

For an existing checkout with Rust and the CUDA toolkit, run `sh rust/build.sh`. For Docker, pass `--build-arg RUST_DECODE=1` to the normal build. The experiment was compiled directly inside the existing container with rustc 1.85.1. It uses the CUDA runtime ABI and Python ctypes with no Rust package dependencies.

Example inside the container with weights mounted at the usual chat paths:

```sh
python engine.py /weights --gguf /models/model.gguf --shortlist 2 --fp8-prefill \
  --rust-decode --prompt 'What is the capital of France?'
```

Use `python rust_bench.py` as the container command for the paired comparison. It loads a model and uses a single runner from the chat scheduler. Each pair shares weights, buffers, prompt IDs and CUDA graphs. The native loop copies each token to pinned host memory. With stop IDs it waits after each token so no extra graph runs after EOS. With a fixed output length it waits only at the end.

## RTX PRO 2000 Blackwell, QAD-Q4_0

Median tokens per second over three warm alternating pairs per row. Each response had a first token from prefill and 64 timed decode steps. Timings exclude prefill and HTTP.

| Input | Python with EOS | Rust with EOS | Python fixed | Rust fixed |
|---:|---:|---:|---:|---:|
| 1,024 | 231.79 | 231.86 | 231.63 | 231.59 |
| 8,192 | 219.88 | 219.81 | 219.63 | 219.64 |
| 32,768 | 176.54 | 176.45 | 176.48 | 176.40 |

Every paired output matched token for token. The one-token limit, stop on the first token and stop during replay also matched, including the final cache position. The difference stayed below 0.1% in every comparison. Keep the Python default for this workload.

The stripped library was 14,064 bytes. Its mapped pages occupied 16 KiB of RSS during the experiment. Whole-process RSS was 2,136 MiB before loading the library and 2,197 MiB after exercising both paths. This includes shared warmup allocations and cannot isolate a RAM difference between implementations. Both still require the same PyTorch model and CUDA buffers.
