# LFM3 on Rust and CUDA

The native server reads LiquidAI LFM3-1.7B-QAD-Q4_0 directly. It needs the GGUF, tokenizer.json and chat_template.jinja. No Python model code runs.

Build from this directory. Docker selects the desktop CUDA build on AMD64 and JetPack 6 on ARM64.

```sh
docker build -t wombat/lfm3-serve-fast:current .
docker run --rm --gpus all --network model-private \
  -v "$PWD/model.gguf:/models/model.gguf:ro" \
  -v "$PWD/weights:/weights:ro" wombat/lfm3-serve-fast:current
```

Use an existing private Docker network. The server listens on container port 8080. On Jetson Orin use `--runtime nvidia` in place of `--gpus all`.

The desktop image includes SM 80, 86, 87, 89, 90, 100 and 120 kernels plus PTX. Orin uses SM 87 and CUDA 12.6. At startup the engine measures Q4 block sizes across the loaded layers. On the first full prompt chunk it times cuBLASLt algorithms for each matrix shape and reuses the fastest choice.

To export both platforms under one tag with a multi-platform Buildx builder, run

```sh
docker buildx build --platform linux/amd64,linux/arm64 \
  -t wombat/lfm3-serve-fast:current --output type=oci,dest=lfm3.tar .
```

The server supports /health, /v1/models and /v1/chat/completions with greedy decoding, streaming, thinking and function calls. One request runs at a time.

## LFM3-Audio-2B

The same image serves LiquidAI's 32K audio model. The Q4 backbone runs on CUDA. ONNX Runtime runs the audio encoder, speech head and LiquidCodec on CPU.

```sh
sh fetch-audio.sh ./audio
docker run --rm --gpus all --network model-private \
  -v "$PWD/audio/model.gguf:/models/model.gguf:ro" \
  -v "$PWD/audio:/weights:ro" wombat/lfm3-serve-fast:current
```

Send this body to `POST /v1/chat/completions` for voice chat.

```json
{
  "model": "lfm3-audio-2b",
  "modalities": ["text", "audio"],
  "messages": [{"role":"user","content":[
    {"type":"input_audio","input_audio":{"format":"wav","data":"BASE64_WAV"}}
  ]}]
}
```

The reply contains text and a base64 WAV in `message.audio.data`. With `stream: true`, concatenate the decoded `delta.audio.data` chunks as 24 kHz mono PCM16.

* For transcription, omit `modalities` and use the system prompt `Perform ASR.`. For translation, questions or tools, supply the instruction and schemas as usual.
* For synthesis, send text with `"modalities":["audio"]` and optionally `"audio":{"language":"American English","voice":"female"}`.
* For microphone input, stream raw 16 kHz mono PCM16 little-endian in the HTTP request body. `POST /v1/audio/transcriptions/live` returns English text as it arrives. `POST /v1/audio/chat` processes incoming speech and starts replying when the upload ends. Both return SSE.

## Single-pass LoRA

Run `python train_loop.py --single` with the distillation inputs below. This trains rank-64 updates to the output and feed-forward down projections of layers 8–11. It uses the same teacher, hidden-state loss, batches and schedule as `--hidden`. All 24 layers run once.

Load the selected checkpoint with `--adapter /native/single.safetensors` at startup. To bake it into a standalone Q4_0 file, run the following command and serve the output as a regular GGUF.

```sh
python merge_single.py /models/model.gguf single.safetensors merged.gguf
```

The exporter refits each affected block's scale and rounds its codes twice. It leaves the source file untouched.

The best checkpoint was step 3,000. The run took 403 seconds. Each accuracy column below uses 100 questions. ARC accepts repeated labels such as BB. Decode uses a 1K prompt.

| Mode | GSM8K | ARC Easy | ARC Challenge | Decode | Mean math answer |
|---|---:|---:|---:|---:|---:|
| Default | 80 | 85 | 71 | 247 tok/s | 759 ms |
| Separate LoRA | 78 | 85 | 71 | 231 tok/s | 772 ms |
| Merged Q4_0 | 81 | 85 | 71 | 240 tok/s | 792 ms |

The merged model fixed five baseline math errors and lost four correct answers. Squared merge error was 0.948 times the squared update norm. Keep the default.

### Llama 3.1 405B as the teacher

Use the three `train_1M` shards of [NVIDIA OpenMathInstruct-2](https://huggingface.co/datasets/nvidia/OpenMathInstruct-2/tree/469216e3f46f4dacf476b382e192485ea51a143e/data) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) and the original GSM8K training file.

```sh
uv run --with duckdb python prepare_openmath.py gsm-train.jsonl train_1M-*.parquet > openmath.jsonl
python train_loop.py --openmath openmath.jsonl
```

The extractor keeps the shortest matching solution per original question, checks its boxed number against GSM8K and reformats the final answer. Of the examples fitting 256 tokens, 5,944 went to training and 48 to validation. The single-pass adapter learns directly from the published solutions using answer cross-entropy. Load it with `--adapter /native/openmath.safetensors`.

The best checkpoint was the last step (2,972). It scored 75/100 on GSM8K, 83/100 on ARC Easy and 69/100 on ARC Challenge with repeated labels accepted. Mean math response length fell from 175 to 146 tokens and mean latency fell from 759 to 657 ms. Decode ran at 228 tok/s. The run changed the data and training objective together. Keep the default for accuracy.

### DeepSeek V4 Pro corrections

Run `python train_loop.py --corrections corrections.jsonl` and load the selected checkpoint with `--adapter /native/corrected.safetensors`.

Each JSON line contains a training question, the teacher's answer and an optional rejected draft. Use keys `question`, `answer` and `rejected`. The trainer adds the same GSM8K prompt suffix as the evaluation harness.

The base model drafted answers once. DeepSeek received each draft, the question and the reference number. We kept completed solutions whose final number matched the reference. This checks the result only. For incorrect drafts we added [DPO](https://arxiv.org/abs/2305.18290) against the frozen base, with beta 0.05 and loss weight 0.2. Every example also contributes answer cross-entropy.

The rank-64 adapter trains for two epochs and selects the lowest loss on 48 held-out questions. Sequences can use 768 tokens, with the same 256-token local attention window as native inference. No teacher or external API is needed at inference.

OpenRouter reported $1.0313 for 480 drafts and 129 retries. Of 453 accepted solutions, 405 went into training, including 83 pairs with incorrect drafts. Step 810 won on validation. The teacher saw training questions only.

| Metric | Default | Corrected |
|---|---:|---:|
| GSM8K rows 900–999 | 80/100 | 79/100 |
| GSM8K rows 1100–1199 | 81/100 | 80/100 |
| Answers with the requested numeric ending | 187/200 | 198/200 |
| Mean generated tokens | 185 | 138 |
| Mean answer time | 799 ms | 620 ms |
| P95 answer time | 2,163 ms | 1,078 ms |
| Decode at 1K | 247 tok/s | 232 tok/s |
| ARC Easy / Challenge, repeated labels accepted | 85 / 71 | 83 / 69 |

Both GSM8K sets used greedy decoding with a 512-token limit. The adapter fixed 14 errors and lost 16 correct answers. Keep it optional for shorter math responses.

### More rejected drafts

For a follow-up run, mark new correction rows with `"train_only": true`. The trainer adds these after selecting the original validation questions. Use the same `--corrections` command and keep the original rows in their original order.

The base model missed 181 of 800 additional training questions. DeepSeek reviewed those drafts for $0.535. We added 160 checked pairs, bringing the training set to 565 examples with 243 rejected drafts. Step 1,130 won on validation.

| Metric | Default | 83 pairs | 243 pairs |
|---|---:|---:|---:|
| GSM8K correct / 200 | 161 | 159 | 158 |
| Mean math answer | 799 ms | 620 ms | 604 ms |
| P95 math answer | 2,163 ms | 1,078 ms | 1,032 ms |
| Decode at 1K | 247 tok/s | 232 tok/s | 228 tok/s |
| ARC Easy / Challenge | 85 / 71 | 83 / 69 | 81 / 70 |

The larger adapter training set fixed nine math errors from the previous run and introduced ten. Faster answers came from shorter outputs. Keep the original model as default.

## Layer looping

Start the engine with `--layer-loop` to run layers 8–11 twice for every request. Omit the flag for ordinary inference. The HTTP API stays unchanged.

```sh
target/release/lfm3 /models/model.gguf /weights 127.0.0.1:8080 --layer-loop
```

The preset follows [vaultpls/LFM3-1.7B-Looped](https://huggingface.co/vaultpls/LFM3-1.7B-Looped). At load time the engine halves both post-norm weights in the selected layers. The two visits share weights and keep independent KV and convolution state.

To customize the preset, pass `--layer-loop START END PASSES [SCALE]`. Layers are zero-based, inclusive, and limited to 0–22. Choose 2–8 passes. Scale defaults to `1 / PASSES`. Use 1 for a plain repeat.

For Docker Compose with the executable and positional arguments in `entrypoint`, set `command: ${LFM3_ARGS:-}` and start the service.

```sh
LFM3_ARGS=--layer-loop docker compose up -d lfm3
```

All loops below use two passes at scale 0.5 on our QAD Q4 build. The published vaultpls scores use LFM3-Base.

| Local test | Default | Loop 8–11 | Loop 8–9 | Loop 10–11 |
|---|---:|---:|---:|---:|
| GSM8K | 25/40 | 28/40 | 25/40 | 25/40 |
| ARC-Easy | 84/100 | 79/100 | 79/100 | 81/100 |
| ARC-Challenge | 60/100 | 57/100 | 53/100 | 61/100 |
| Decode at 1K, tok/s | 246 | 215 | 232 | 229 |

The GSM8K row uses the first 40 test questions, a 192-token limit and the final number after `####`. ARC uses the first five training examples and first 100 test questions per split. We scored the leading answer label in a 32-token chat completion. Missing labels counted as incorrect.

On the next 40 GSM8K questions with a 512-token limit, default inference scored 36/40 and averaged 692 ms per answer. The 8–11 preset scored 33/40 and averaged 809 ms. It fixed one answer and lost four. Raising the scale to 0.6 scored 35/40 at 726 ms. We keep looping off by default.

### Trained second pass

Use `--loop-adapter /native/loop.safetensors` at startup. This selects the same 8–11 preset and adds a rank-16 bridge from the original block input plus eight second-pass projection updates. Rust loads the BF16 weights directly. The adapter has 950,272 parameters.

| Mode | GSM8K /40 | ARC Easy /100 | ARC Challenge /100 |
|---|---:|---:|---:|
| Default | 36 | 84 | 60 |
| Loop | 33 | 79 | 57 |
| Trained loop | 23 | 83 | 71 |

GSM8K uses test rows 40–79. ARC uses the first 100 test rows per split with five training examples. Counting repeated labels such as BB as B gives Challenge scores of 71, 65 and 71. Keep the default for general use.

To reproduce, run `python train_loop.py` with CUDA PyTorch, gguf, tokenizers and safetensors. Mount the QAD Q4 GGUF at `/models/model.gguf` and the tokenizer at `/weights/tokenizer.json`. Put these inputs in the working directory.

- [gsm-train.jsonl](https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl)
- [train-easy.json](https://datasets-server.huggingface.co/rows?dataset=allenai%2Fai2_arc&config=ARC-Easy&split=train&offset=0&length=100)
- [train-arc.json](https://datasets-server.huggingface.co/rows?dataset=allenai%2Fai2_arc&config=ARC-Challenge&split=train&offset=0&length=100)

Training freezes the dequantized base and writes the best validation checkpoint to `loop.safetensors`. Step 160 of 320 won on 32 held-out math and 16 science training examples. Peak allocated training memory was 5,330 MiB.

### Longer run with distillation

Run `python train_loop.py --distill` with the same inputs plus `orca.jsonl`. The engine reads the rank from the adapter file. Use `--loop-adapter /native/distilled.safetensors` for the checkpoint selected on validation loss.

The rank-64 run uses 3,000 AdamW steps, two examples per step and a peak learning rate of 0.00008. Half the batches use GPT-4 Turbo solutions from [Orca-Math](https://arxiv.org/abs/2402.14830), three eighths use GSM8K and one eighth use ARC. The frozen single-pass model supplies next-token probabilities. The objective adds 0.15 times answer cross-entropy to forward KL divergence on sampled prompt and answer positions.

To prepare `orca.jsonl`, take the first 40,000 [Orca-Math rows](https://huggingface.co/datasets/microsoft/orca-math-word-problems-200k/tree/29255d1770cc4eac66e5e7fa378cba542c026350/data) in file order. Keep the first occurrence of each question and exclude questions found in GSM8K train or test. Compare lowercase questions with Python `re.sub(r"\W", "", question.lower())`. Write the original question and answer as JSON lines. The trainer keeps 12,495 examples that fit 256 tokens.

Step 3,000 had the lowest validation loss (0.222, down from 0.251 at step 320). The run took 423 seconds and peaked at 4,652 MiB of allocated training memory.

| Test | Default | Rank 64 at step 3,000 |
|---|---:|---:|
| GSM8K rows 40–79 | 36/40 | 37/40 |
| Fresh GSM8K rows 900–999 | 80/100 | 76/100 |
| Mean time per fresh answer | 759 ms | 827 ms |
| ARC Easy, repeated labels accepted | 85/100 | 86/100 |
| ARC Challenge, repeated labels accepted | 71/100 | 66/100 |
| Decode at 1K | 247 tok/s | 202 tok/s |

Step 320 scored 34/40 on the first set. On fresh questions the final adapter fixed ten errors and lost fourteen correct answers. Both runs used greedy decoding, a 512-token cap and the final number after `####` for GSM8K. Keep the single pass as default.

### Hidden-state distillation

Run `python train_loop.py --hidden` with the same data as `--distill`. Load the best validation checkpoint with `--loop-adapter /native/hidden.safetensors`.

The second pass starts from a learned mix of the block input and its first output. One scalar replaces the low-rank bridge. The eight rank-64 projection adapters remain. Training also matches the single-pass teacher after layer 11 and at the vocabulary head, using squared distance between unit vectors. This adapts the input mixing idea from [Closing the Loop](https://arxiv.org/abs/2610.00673) to a four-layer block.

At step 3,000 the learned mix was 69.4% block input and 30.6% first output. On the same tests as above, the adapter scored 77/100 on GSM8K, 86/100 on ARC Easy and 69/100 on ARC Challenge. It fixed six baseline math errors and introduced nine. Mean answer time was 813 ms and 1K decode reached 202 tok/s. Keep the single pass.






## Memory

All model weights and KV state stay on the GPU. For up to 32 tokens, Tensor Cores consume Q4 weights unpacked directly into BF16 registers. At 33–96 tokens the large projections still read Q4 directly. Smaller projections use cuBLASLt. This cuts temporary projection storage from 30 to 8 MiB. Longer chunks expand one projection at a time and release temporary buffers after prefill. Decode reads packed weights directly. INT2 ranking selects 128 candidates for rescoring from the original Q6_K vocabulary in VRAM.

The cache grows in 1,024-token increments and shrinks when a request needs less than half its capacity. Matching prompt chunks reuse global KV rows and a snapshot of the sliding windows and convolution history.

On RTX PRO 2000, a short request uses 1,414 MiB VRAM. At 131,007 input tokens plus 65 generated tokens, observed VRAM reached 3,034 MiB. The next short request returned to 1,414 MiB.

At 64 input tokens, peak process VRAM fell from 1,446 to 1,424 MiB. Idle usage stayed at 1,414 MiB.

## Single request

Median warm HTTP time for one output token on RTX PRO 2000, before and after extending direct Q4 prefill. All 26 comparison responses matched.

| Input tokens | Before | After |
|---:|---:|---:|
| 32 | 10.62 ms | 10.43 ms |
| 33 | 17.85 ms | 12.01 ms |
| 48 | 18.21 ms | 14.00 ms |
| 64 | 19.36 ms | 15.76 ms |
| 65 | 23.40 ms | 18.27 ms |
| 96 | 25.76 ms | 21.74 ms |
| 97 | 21.43 ms | 21.54 ms |

### Earlier decode measurements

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
