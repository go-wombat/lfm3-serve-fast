# Two-slot QAD chat on RTX PRO 2000 Blackwell

The optional HTTP entry point is `python -u /app/chat.py`. Override the image entry point to use it. The CLI remains unchanged. Attach the container to a private network. The server listens on port 8080 and has no built-in authentication.

Mount the trusted LiquidAI tokenizer, configuration, generation configuration, chat template and Python model definitions at `/weights`. Mount the official LFM3-1.7B QAD-Q4_0 GGUF at `/models/model.gguf`. Only the GGUF supplies weights. The runner uses FP8 prompt processing, Q4 decode, INT2 vocabulary ranking with rescoring and BF16 KV storage.

## API

- GET `/health` returns the engine, slot count and capacity.
- GET `/v1/models` lists `lfm3-1.7b`.
- POST `/v1/chat/completions` accepts text messages, greedy decoding (omit temperature or use zero), max_tokens or max_completion_tokens, stream, stream_options.include_usage, tools, tool_choice and chat_template_kwargs.enable_thinking. Thinking defaults to off. Both prompt and answer fit within 131,072 tokens per slot. The default answer budget is at most 1,024 tokens.
- Use only the listed fields. Sampling, strict schema enforcement and the Responses API are outside this implementation.

```json
{
  "model": "lfm3-1.7b",
  "messages": [{"role":"user","content":"Get the weather in Madrid."}],
  "stream": true,
  "tools": [{"type":"function","function":{
    "name":"get_weather",
    "description":"Look up the current weather",
    "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}
  }}],
  "tool_choice":"auto"
}
```

For streaming, consume SSE events through `[DONE]`. Accumulate text from `delta.content`. When thinking is enabled, reasoning appears separately in `delta.reasoning_content`. Assemble tool calls by index. The name and ID arrive first, followed by the JSON argument string when the function closes. For ordinary responses, read `message.tool_calls`. Tool choice accepts auto, none, required or a named function. Required and named calls start with a forced tool prefix.

The client validates arguments and executes the function. Append the assistant message with its calls, then a tool message carrying the corresponding tool_call_id and result. Send that history to the same endpoint. Treat truncated or malformed calls as incomplete.

## Scheduling and measurements

One worker owns the model. Two independent slots share Q4 projection reads during decode. A free slot can accept another request while its peer continues. The worker alternates prompt chunks of at most 1,024 tokens with active decoding. Long prompts can still delay a token by one chunk. The suffix verifier is disabled here.

Internal measurements on RTX PRO 2000 Blackwell compared sequential and paired QAD decoding on the same model. Context lengths below refer to the first request. The other was 127 tokens shorter. Rates sum both streams, excluding prompt time and HTTP. All six 65-token outputs matched the sequential reference.

| Context | Sequential tokens/s | Paired tokens/s |
|---:|---:|---:|
| 1,024 | 230.3 | 340.9 |
| 8,192 | 218.9 | 314.0 |
| 32,768 | 176.4 | 232.6 |

A queue of 12 short prompts took 3.023 s sequentially and 2.102 s with two slots at an 80-token limit. All 682 generated tokens matched. With an 8,192-token incoming prompt, interleaving reduced the longest measured interruption of the active stream from 374 to 56 ms in the isolated scheduling test. The incoming prompt's first token took 403 instead of 369 ms. A separate arrival test through the scheduler measured a 96 ms maximum gap. Results depend on workload and exclude network overhead. The comparisons used the QAD runner on both sides. No comparison with SGLang or a full 131,072-token load test is implied.


## Faster paired decode and repeated prompts

The two slots now rank vocabulary candidates together, reading each packed row once. When the longest active decode position is between 4,096 and 16,383, a second CUDA graph sees a shorter view of the same KV allocation. The full 131,072-token capacity remains available.

Each idle slot can reuse one matching prompt prefix through the final complete 1,024-token boundary before the last chunk. This keeps prefix token IDs and model state in GPU memory between requests. When both slots are free, the scheduler prefers the longest exact match. A different document requires fresh processing.

With capacity fixed at 131,072, alternating warm graph replays on the same GPU gave the following aggregate decode rates. Each replay series generated 80 tokens per slot. The previous column already includes two-slot scheduling.

| Input | Slots | Previous tok/s | Updated tok/s |
|---:|---:|---:|---:|
| 1K | 2 | 337.2 | 352.5 |
| 8K | 1 | 196.7 | 217.7 |
| 8K | 2 | 277.0 | 322.9 |
| 32K | 2 | 228.3 | 236.5 |

For a 32,928-token synthetic prompt with only the last token changed, reusing 32,768 tokens reduced time to first token from 1,854 to 21 ms in one local comparison. Fresh prompt time was about 1.86 s. These measurements exclude HTTP.

The shorter attention graph can change greedy output through floating-point rounding. One synthetic 8K sequence diverged at token six. Disabling the shorter graph reproduced the original tokens even with prefix reuse enabled. No quality improvement is implied.

## Short prompt latency on RTX PRO 2000 Blackwell

The QAD FP8 scheduler captures prefill graphs for fresh prompts of 2–128 tokens when both the chunk and context allow at least 128 tokens. It isolates left padding in a separate attention sequence, then copies the real KV entries and convolution history into the active runner. Longer prompts use the existing path. Decode is unchanged.

For eight English prompts of 16–26 tokens, median time to the first token fell from 12.05 to 7.60 ms (37% lower). Each prompt used three warm measurements per path, alternating order, from scheduler submission through the first returned token. This excludes tokenization and HTTP. No prefix was reused. Other startup work on the GPU could affect these short timings.

All eight first tokens matched. Seven continuations matched through 64 greedy tokens. One first diverged at token 23. Changing padded matrix shapes can change greedy output. Seven synthetic inputs at graph boundaries from 32 through 128 tokens matched through 64 tokens. This is a small comparison, not a quality benchmark.
