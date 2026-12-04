# lfm3-serve-fast

See the [Rust decode experiment](rust/README.md) for build instructions and paired single-request timings.

Single-GPU greedy inference for LiquidAI LFM3-1.7B in QAD-Q4_0 or NVFP4. Tested on an RTX PRO 2000 Blackwell with 16 GB. The runtime uses PyTorch, FlashInfer CUTLASS and the checkpoint's Python model definitions. It runs independently of SGLang.

For two concurrent chat requests, streaming and function calls on RTX PRO 2000 Blackwell, see [the optional chat server](CHAT.md).

## QAD-Q4_0

Use the [official QAD GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) for all weights. The matching Python definitions, configuration and tokenizer come from the LiquidAI checkpoint. The loader executes those Python files, so use a trusted revision. No safetensors download is needed for this mode.

```sh
hf download LiquidAI/LFM3-1.7B-NVFP4 --include '*.py' '*.json' '*.jinja' --local-dir weights
hf download LiquidAI/LFM3-1.7B-GGUF LFM3-1.7B-QAD-Q4_0.gguf --local-dir weights
docker build -t lfm3-fast .
qad() {
  docker run --rm --network none --gpus all -v "$PWD/weights:/weights:ro" lfm3-fast \
    --gguf /weights/LFM3-1.7B-QAD-Q4_0.gguf --shortlist --fp8-prefill "$@"
}
qad --prompt 'What is the capital of France?'
qad --lengths 1024 8192 32768 --output-tokens 64 --repeats 3 --verify
```

Only the named GGUF layout is supported. The loader unpacks Q6_K embeddings and ties the output head to them. A Triton kernel reads Q4_0 blocks directly during single-token generation. Fused kernels handle normalization and convolution state updates. The model runs entirely in this engine.

During multi-token prefill, `--fp8-prefill` uses FP8 matrix products and shares input quantization across projections. Omit it for BF16 prefill. Both FP8 and the optional vocabulary shortlist can change greedy output. For QAD, `--verify` compares against the checkpoint forward pass with the same GGUF weights expanded to BF16. It keeps those extra weights resident and exits nonzero on a mismatch.

### Packed Q4 decode projections

The loader places the attention query, key, value and gate weights next to each other. It does the same for the two input projections of each MLP. The individual layers keep views into the same storage. Decode can now issue one Q4 kernel per group.

With capacity 33,024, FP8 prefill and INT2 ranking, median decode rates over four warm alternating runs changed from 217.7 to 223.5 tokens/s at 1K, 207.8 to 213.0 at 8K, and 168.9 to 172.4 at 32K. All 64 IDs matched at each length. These timings compare the previous separate launches and the grouped path within one process.

### Optional suffix proposals

For repetitive output, try `qad --draft-tokens 4 --prompt '...'`. The default is ordinary greedy decoding. This option requires QAD, a shortlist and the full decode graph. The example shell helper above already enables the shortlist. Use either suffix proposals or the optional short graph in a given runner.

Inspired by [SuffixDecoding](https://arxiv.org/abs/2411.04975), the runner looks for a previous occurrence of the latest 5 to 12 tokens in the same request. It can propose 1, 2 or 4 following tokens. One verification graph shares Q4 weight reads across those positions. The model checks every prediction. On disagreement, the runner keeps the matching prefix and the model's first correction, restores convolution state, and puts back overwritten sliding attention entries. The full attention cache ignores the rejected tail.

For Python, construct the verifier once after capture and before the first request.

```python
from suffix import SuffixVerifier

runner.capture()
verifier = SuffixVerifier(runner, draft_tokens=4)
ids, ttft, decode = runner.generate(prompt, 64, 1024, stop_ids, verifier=verifier)
```

For structured extraction, an optional example supplies additional candidate tokens. Supply a synthetic output in the expected format. The example stays outside the model prompt and consumes no KV slots. The verifier still computes the model prediction at each position. An example cannot enforce valid JSON. With an example, the minimum suffix length defaults to three tokens. In Python pass `example_ids=tokenizer.encode(example, add_special_tokens=False)` to `SuffixVerifier`.

```sh
qad --draft-tokens 2 --draft-example '{"city":"Example"}' \
  --prompt 'Return the capital of France as JSON with key city.'
```

A draft costs more than a single decode step. Copying a passage or repeating an output can pay for verification. Generating new prose or reformatting fields can be slower. The engine never collects previous answers for drafting. A caller-supplied example remains attached to its verifier.

On the RTX PRO 2000, two draft tokens gave the following totals for 24 requests per group. Each request generated up to 64 tokens. Timings include prefill, proposal lookup, verification and any rollback. Tokenization, graph capture and HTTP are excluded. The comparison alternated the order for each request, with prefix reuse off.

| Workload | Greedy | Two draft tokens, no example |
| --- | ---: | ---: |
| Mixed text | 4.32 s | 4.11 s |
| Copy an invoice line | 7.94 s | 6.37 s |
| Extract four fields as JSON | 6.78 s | 6.94 s |

The copy workload includes repeated output from the model, making it particularly favorable for lookup. Across draft lengths 1, 2 and 4, all 216 comparisons on these 72 prompts matched the greedy token IDs. Forced rejection tests covered every rollback position across a sliding ring boundary and a stop token inside a block. These are finite checks on the pinned stack.

With two draft tokens and a fixed synthetic example, format mattered. On the same 24 invoice prompts repeated three times, a generic example reduced total time from 20.14 to 19.99 seconds. An example matching the invoice number and date formats reduced it from 20.30 to 17.49 seconds (13.9%). In both comparisons all 72 outputs matched greedy generation, and all four parsed fields matched the synthetic records. Prefix reuse was disabled.

The repeated English passage in the CLI benchmark is unusually predictable. A single timed run after warmup at 1K, 8K and 32K gave 366.9, 345.8 and 246.9 tokens/s with four draft tokens, compared with 224.2, 214.1 and 173.3 for ordinary decode. All 64 IDs per length matched the expanded-weight reference. Use representative prompts when deciding whether to enable this option.

### Short requests in a long context window

With a large allocation, try `runner.capture(short_limit=16384)` or `--short-graph 16384`. This captures two decode graphs over the same KV storage. The shorter view gives FlashAttention a tighter bound for scheduling. The runner selects it only when the entire requested generation fits. Longer requests retain the full context. The default captures one graph.

On an RTX PRO 2000 with capacity 131,072, the additional graph used about 44 MiB in one run. Median decode rates across four warm alternating runs with 64 generated tokens, QAD, FP8 prefill and INT2 ranking were as follows.

| Input tokens | Full graph, tok/s | Automatic selection, tok/s |
| ---: | ---: | ---: |
| 1,024 | 224.2 | 224.3 |
| 6,144 | 199.6 | 217.7 |
| 8,192 | 192.5 | 213.4 |
| 14,336 | 188.1 | 201.6 |
| 16,321 | 187.5 | 198.1 |
| 16,322 | 187.5 | 187.4 |
| 32,768 | 172.2 | 172.1 |

The first generated token comes from prefill, so 16,321 input tokens plus 63 decode steps fit exactly. All seven comparisons and 24 text prompts matched at this setting. Attention reduction order can change with the bound. A separate sweep found differences at other limits, including 12,288 on a 6,144-token input. Keep the feature off when reproducing the full graph is essential.

### Reading a fresh prompt

The QAD prefill convolution now handles 16 positions per tile, keeping the seven filter weights and recent inputs in registers. Aligned sliding attention reads the ring in order. On intermediate chunks the final convolution layer only saves the history needed by the next chunk. Its input projection still sees the entire chunk so the FP8 scale stays the same.

Time to first token on an RTX PRO 2000 Blackwell, compared with commit `60def3d` in alternating order. Both runners used QAD-Q4_0, FP8 prefill, INT2 ranking, 1,024-token chunks and a 132,000-token allocation. Prefix reuse was disabled.

| Input tokens | Previous | Updated | Reduction |
| ---: | ---: | ---: | ---: |
| 1,024 | 48.35 ms | 44.77 ms | 7.4% |
| 8,192 | 405.24 ms | 366.78 ms | 9.5% |
| 32,768 | 2,018.24 ms | 1,855.44 ms | 8.1% |
| 101,422 | 9,752.11 ms | 9,264.69 ms | 5.0% |

Each input used random token IDs from 100 through 11,999 with a CUDA generator seeded by the length. Times are medians after one warmup, with five samples per runner for the first three lengths and three for the longest. All 16 generated IDs matched at each length. A separate comparison on 24 text prompts matched all 908 output IDs. These measurements cover prompt processing through the first token. The single-token decode kernel is unchanged.

The Docker build also matched all 384 reference IDs with `--verify` at lengths 255, 256, 257, 1,024, 8,192 and 32,768. In 14 additional boundary and prefix-reuse cases, generated IDs, convolution state and the populated KV entries matched the previous runner exactly.

### Smaller vocabulary ranking table

Use `--shortlist 2` for four-level ranking. Plain `--shortlist` still selects INT4. Both modes rescore 128 candidates with the original weights. INT2 saves 62.5 MiB and fits one scale per row by alternating level assignment and least-squares scale updates. Only the ranking table changes precision.

On the RTX PRO 2000, alternating the two runners in one process gave these median decode rates across three warm runs. Prefix reuse was off.

| Input | INT4 tok/s | INT2 tok/s |
| ---: | ---: | ---: |
| 1,024 | 221.1 | 226.4 |
| 8,192 | 210.9 | 215.6 |
| 32,768 | 171.1 | 173.9 |

All 908 generated IDs on the 24-prompt comparison matched. On a separate 44-prompt check, the INT4 winner ranked within the first 19 INT2 candidates at all 3,792 measured steps. A different prompt can still produce a different answer.

### Repeated questions about one document

Put the document before the changing question and keep one Python runner alive across calls. The optional cache reuses an exact token prefix up to the last complete chunk before the final chunk. It retains one snapshot of the rolling attention and convolution buffers. Full attention already keeps the prefix in place. A changed prefix, shorter input that cannot use the snapshot, or different chunk size triggers ordinary prefill. The CLI benchmark always runs without prefix reuse.

```python
from pathlib import Path
from engine import load_model
from fast import Runner
from qad import Q4Linear

model = load_model(Path("/weights"), Path("/weights/LFM3-1.7B-QAD-Q4_0.gguf"))
for layer in model.modules():
    if isinstance(layer, Q4Linear):
        layer.decode = True
        layer.prepare_fp8(keep_reference=False)

runner = Runner(model, capacity=131072, shortlist=2, reuse_prefix=True)
runner.capture()
# Pass successive [1, length] CUDA token tensors to this same runner.
# ids, ttft, decode = runner.generate(prompt, 64, 1024, stop_ids)
```

Use one runner per independent conversation or call `runner.clear_prefix()` to invalidate reuse. The runner is single-sequence and must not serve concurrent calls. Cache hits only reduce the time spent reading the prompt.

In a synthetic ledger test, the second question changed the invoice number at the end of the prompt. We compared its first-token time with and without the snapshot, using the same warm runner, INT2 ranking, FP8 prefill and 1,024-token chunks. Each row is one observation. All 16 output IDs matched the fresh pass for each pair.

| Input tokens | Fresh prefill | Matching prefix |
| ---: | ---: | ---: |
| 6,021 | 296 ms | 65 ms |
| 24,622 | 1,421 ms | 13 ms |
| 101,422 | 9,626 ms | 17 ms |

Hit time depends on how much remains after the saved boundary. A long document can have a very short uncached tail.

### Experiments left out

- Fast FP8 accumulation changed median prefill by less than 0.2% at 1K and 8K. The existing accumulation mode stays in place.
- Sharing Q4 scale loads across groups of 16 packed bytes and computing multiple output rows per program gave mixed isolated timings. Some reduction layouts also changed BF16 values.
- Storing global keys and values in FP8 during decode increased 32K throughput from 171 to 194 tok/s, but changed seven of 24 responses. The shipped cache stays BF16.
- A 2,048-token prefill chunk sometimes reduced prompt time by about 2% but changed FP8 scaling and output IDs. The default stays at 1,024.
- Changing the Q4 matrix-vector warp count gave small, shape-dependent differences in isolated tests. The existing launch configuration remains in place.
- A DP4A trial inspired by [cutlass-ysl](https://github.com/SRSWTI/cutlass-ysl) reached 114 tok/s at 1K on the earlier NVFP4 path, below the 118 tok/s baseline.

### Fused attention and SwiGLU

The QAD path combines query and key normalization with rotary embeddings. During decode the same kernel writes the KV cache. The reduction follows the order used by the pinned PyTorch build for 128-element heads. A different reduction order changed six of 24 test responses. During FP8 prefill, the SwiGLU kernel also collects the maxima needed to scale the next projection.

The table compares commit `8318e0c` with these changes on the same RTX PRO 2000. Both runners used the same weights, FP8 prefill, 1,024-token chunks and vocabulary shortlist. Runs alternated order in one process. Each entry is the median of three timed runs after warmup, with one sequence and 64 output tokens.

| Input | First token before | First token now | Decode before (tok/s) | Decode now (tok/s) |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 55.49 ms | 49.49 ms | 200.25 | 218.54 |
| 8,192 | 462.91 ms | 415.41 ms | 190.84 | 208.81 |
| 32,768 | 2,245.18 ms | 2,055.00 ms | 157.30 | 169.76 |

On 24 additional prompts covering extraction, arithmetic, prose, code and synthetic ledgers, the two runners produced identical sequences (908 tokens total, up to 64 per answer). This checks agreement with the previous optimized path. FP8 and vocabulary selection remain approximate.

A separate run at 131,008 input tokens and 64 output tokens measured 14.476 s to first token and 97.4 tok/s. This is one timed sample after warmup. The shorter synthetic cases also matched all 192 reference IDs with `--verify`.

### Earlier QAD measurements at `8318e0c`

RTX PRO 2000 Blackwell 16 GB, one sequence, identical repeated input token IDs, 64 greedy output tokens. Medians of three warm runs. The QAD command above used 1,024-token prefill chunks. The llama.cpp comparison used build b11960, full GPU offload, FlashAttention, one slot and prompt reuse disabled. Times exclude loading and network overhead. The engine measures time through the first token, while llama.cpp reports prompt processing time.

| Input | QAD first token | llama.cpp QAD prompt | QAD tok/s | llama.cpp QAD tok/s | Earlier NVFP4 shortlist tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 54 ms | 91 ms | 202.8 | 190.8 | 140.5 |
| 8,192 | 452 ms | 707 ms | 193.0 | 179.7 | 135.2 |
| 32,768 | 2,194 ms | 3,752 ms | 158.7 | 148.0 | 117.3 |

A separate capacity run with 131,008 input tokens and 64 output tokens took 14.993 s to first token and decoded at 93.5 tok/s. This was one timed run after warmup without reference verification.

All 192 synthetic output IDs matched the QAD BF16 reference. Repeated text is an easy continuation task. On eight short questions, FP8 prefill matched six reference answers verbatim. The other two preserved the numeric result but changed the surrounding text. These checks do not establish general accuracy or equivalence to llama.cpp.

## NVFP4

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

## NVFP4 execution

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
