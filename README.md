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

## RMSNorm optimization

The Triton kernel combines inverse scaling, BF16 rounding, learned weights and the optional residual addition. PyTorch still computes the mean square. Moving that reduction into Triton reached 123.8 tok/s at 1K but changed token 43 at 8K, so that variant was discarded.

Same GPU and standalone Docker benchmark as above, comparing the graph runner immediately before and after this change.

| Input | TTFT before → after | Decode tok/s before → after |
| ---: | ---: | ---: |
| 1,024 | 58 → 54 ms | 111.8 → 117.6 |
| 8,192 | 475 → 441 ms | 108.2 → 113.9 |
| 32,768 | 2,290 → 2,144 ms | 96.5 → 101.0 |

Two timed repetitions per case except the final 32K result, which is a five-run median. An earlier two-run measurement there gave 2,148 ms and 88.6 tok/s. Long-context decode varied between runs. The selected kernel matched all 64 reference IDs at input lengths 255, 256, 257, 1,024, 8,192 and 32,768.

## Faster greedy output projection

Use `run --shortlist --lengths 1024 8192 32768 --output-tokens 64 --repeats 3 --verify` with the Docker function above.

The output projection normally reads the entire BF16 vocabulary matrix for every token. With `--shortlist`, a Triton kernel ranks tokens using a packed INT4 copy with one scale per vocabulary row. The runner recomputes the best 128 scores using the original weights. This follows the two-stage idea in [HiRE](https://arxiv.org/abs/2402.09360). Input embeddings and the body of the model are unchanged.

The extra copy costs about 126 MiB of VRAM. Search is approximate. A winning token can fall outside the shortlist, and the smaller projection can round differently. The option is off by default. Use the graph or eager backend.

Single-sequence measurements on the same RTX PRO 2000. Both shortlist variants used three timed repeats after warmup. The baseline comes from the preceding section.

| Input | Original head, tok/s | INT8 trial, tok/s | INT4 shortlist, tok/s | INT4 TTFT |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 117.6 | 132.3 | 140.5 | 52 ms |
| 8,192 | 113.9 | 127.6 | 135.2 | 434 ms |
| 32,768 | 101.0 | 111.6 | 117.3 | 2,111 ms |

The INT8 trial rescored 32 candidates. Only the faster INT4 variant is included. It matched 192 of 192 reference IDs across the three synthetic lengths and reproduced the original decoded answers on eight short prompts. These checks measure agreement, not general accuracy.
