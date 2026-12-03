# lfm3-serve-fast

Experimental single-GPU inference for [LiquidAI/LFM3-1.7B-NVFP4](https://huggingface.co/LiquidAI/LFM3-1.7B-NVFP4). Tested on an RTX PRO 2000 Blackwell with 16 GB. The runtime uses PyTorch, FlashInfer CUTLASS and the checkpoint's Python model definitions. It runs independently of SGLang.

## Run

Use Docker with NVIDIA GPU support and a CUDA 13 compatible driver. Download the complete checkpoint from a trusted revision. The loader executes its Python files. Weights stay outside the image.

```sh
hf download LiquidAI/LFM3-1.7B-NVFP4 --local-dir weights
docker build -t lfm3-fast .
run() {
  docker run --rm --gpus all --network none -v "$PWD/weights:/weights:ro" lfm3-fast "$@"
}
run --prompt 'What is the capital of France?' --verify
run --lengths 1024 8192 32768 --output-tokens 64 --verify
run --lengths 131008 --output-tokens 64 --repeats 1
```

The full-window run needs enough free VRAM for weights, cache and workspace. Verification also allocates a separate reference cache.

## Local chat API

```sh
docker run --rm --gpus all --network host -v "$PWD/weights:/weights:ro" \
  --entrypoint python lfm3-fast server.py --capacity 131072 --port 18085
```

On Linux the server listens on host loopback only. It has no authentication. Keep it private. Reduce capacity to allocate less KV memory.

```sh
curl http://127.0.0.1:18085/v1/models
curl http://127.0.0.1:18085/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"lfm3-1.7b","messages":[{"role":"user","content":"What is 7 times 9?"}],"temperature":0,"max_completion_tokens":32}'
```

This is a small subset of the OpenAI chat API. HTTP/1.1 connections support keep-alive. Requests share one runner and execute serially. Only text messages, greedy decoding and complete responses are supported. Thinking is disabled. Use either `max_tokens` or `max_completion_tokens` (default 128). Prompt and output share the context limit. There is no continuous batching, prefix reuse, streaming or tool calling.

## Execution

- `engine.py` reads the packed ModelOpt weights and rearranges block scales once. FlashInfer quantizes activations and runs NVFP4 matrix products. The reference path uses the checkpoint forward pass with the same linear layers and a chunk-aware convolution wrapper.
- `fast.py` keeps BF16 keys and values in fixed buffers. Global attention keeps the full history. Sliding layers use a ring, and short convolutions carry state across chunks. Prefill defaults to 1,024 tokens per chunk and projects logits only at the end.
- The default `--backend graph` captures one decode step. Token and position stay in GPU buffers between replays. Python reads each output ID. Use `--backend eager` to run the same path without capture or `--backend reference` for the checkpoint path. The private PyTorch FlashAttention operator is version-sensitive.

## Initial measurements

One sequence, repeated English passage, 64 greedy output tokens. Each length gets one discarded warmup. TTFT measures prefill through the first token on the host. Decode measures the remaining 63 tokens. Both exclude startup, tokenization and HTTP. The CLI reports medians. These early prototype runs used one or two timed samples per length, so treat them as indicative.

| Input tokens | First prototype TTFT | Graph TTFT | First prototype tok/s | Graph tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 54 ms | 56 ms | 61.2 | 113.4 |
| 8,192 | 574 ms | 474 ms | 60.6 | 109.2 |
| 32,768 | 3,673 ms | 2,271 ms | 61.2 | 97.3 |

These measurements preceded the final change that skips intermediate vocabulary projections. In a separate check the optimized path matched all 64 reference token IDs at each length. This tests the runtime against the same quantized weights. It does not measure general model quality. With `--verify`, a mismatch in the final sample gives a nonzero exit status.

A separate run filled the 131,072-token window with 131,008 input and 64 output tokens. TTFT was 26.47 s and decode was 35.9 tok/s while another workload shared the GPU. This was a capacity check without reference comparison.
