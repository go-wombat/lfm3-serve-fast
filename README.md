![lfm3-serve-fast · Rust + CUDA · Up to 1,427 tokens/s · Speech at 42.4× real time](docs/banner.png)

A fast Rust and CUDA inference server for [LiquidAI LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B),
[LFM3-Audio-2B](https://huggingface.co/LiquidAI/LFM3-Audio-2B),
[Minico M2.1 1.7B](https://huggingface.co/Mincofficial/Minico-M2.1-1.7B),
Voltron [1.2](https://huggingface.co/Akahsizrr/voltron-1.2-mini)/[1.3](https://huggingface.co/Akahsizrr/voltron-1.3-mini) Mini,
and [Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) on NVIDIA GPUs.

128K context on LFM3, 512K on Nanbeige, tool calls, live transcription and spoken replies. One Docker image. No Python or PyTorch at inference time.

**Up to 29× faster than Transformers. [Voltron at 1,187 tokens/s in 2.6 GiB of VRAM.](#gpu-memory)**

## Speed

Transformers BF16 → lfm3-serve-fast with [DSpark](#dspark).

| | RTX PRO 2000 |
| --- | :---: |
| LFM3-1.7B | **8.0×**<br><sub>61.7 → 491 tok/s</sub> |
| Voltron 1.2 Mini | **7.2×**<br><sub>56.9 → 407 tok/s</sub> |

**LFM3 peaked at 828 tokens/s. Voltron peaked at 704 tokens/s.** The table compares a single Transformers prompt with our 24-prompt average.

With 62K tokens already in context, LFM3 generates another **512 tokens in 1.63 seconds**.

Nanbeige4.3-3B averaged **247 tok/s** and peaked at **317 tok/s** on the RTX PRO 2000 with DFlash2 and NVFP4 verification.

LFM3-Audio-2B, time to first output over HTTP:

| | RTX PRO 2000 |
| --- | :---: |
| Text to speech | **18 ms** to first audio<br><sub>14.5× real time</sub> |
| Speech to speech | **44 ms** to first audio<br><sub>11.5× real time</sub> |
| Transcription | **17 ms** to first text |

LFM3-1.7B, how many times faster than llama.cpp on the same card, with the same GGUF:

| | H100 | A100 | L4 | RTX 5090 | RTX PRO 4000 | RTX A5000 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Writing | **1.3×**<br><sub>486 → 611 tok/s</sub> | **1.7×**<br><sub>264 → 446 tok/s</sub> | **1.4×**<br><sub>159 → 224 tok/s</sub> | **1.6×**<br><sub>598 → 983 tok/s</sub> | **1.4×**<br><sub>339 → 463 tok/s</sub> | **1.3×**<br><sub>268 → 360 tok/s</sub> |
| Writing with DSpark | **2.1×**<br><sub>486 → 1,000 tok/s</sub> | — | **3.3×**<br><sub>159 → 520 tok/s</sub> | **2.4×**<br><sub>598 → 1,427 tok/s</sub> | **2.4×**<br><sub>339 → 799 tok/s</sub> | — |
| Reading 6,200 words | **7.2×**<br><sub>637 → 88 ms</sub> | **17.8×**<br><sub>3,472 → 195 ms</sub> | **1.7×**<br><sub>1,012 → 586 ms</sub> | **1.2×**<br><sub>188 → 157 ms</sub> | **1.5×**<br><sub>470 → 314 ms</sub> | **3.2×**<br><sub>1,263 → 399 ms</sub> |

Voltron 1.2 Mini, how many times faster than Transformers BF16 on the same card:

| | H100 | A100 | L4 | RTX 5090 | RTX PRO 4000 | RTX A5000 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Writing | **14.8×**<br><sub>38.0 → 562 tok/s</sub> | **16.4×**<br><sub>24.8 → 407 tok/s</sub> | **8.4×**<br><sub>23.8 → 200 tok/s</sub> | **21.7×**<br><sub>38.9 → 846 tok/s</sub> | **13.4×**<br><sub>30.8 → 413 tok/s</sub> | **12.0×**<br><sub>27.6 → 330 tok/s</sub> |

LFM3-Audio-2B on the same cards, time to first audio over HTTP:

| | H100 | A100 | L4 | RTX 5090 | RTX PRO 4000 | RTX A5000 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Text to speech | **16 ms**<br><sub>33.4× real time</sub> | **16 ms**<br><sub>23.4× real time</sub> | **19 ms**<br><sub>12.8× real time</sub> | **11 ms**<br><sub>42.4× real time</sub> | **14 ms**<br><sub>24.6× real time</sub> | **23 ms**<br><sub>19.6× real time</sub> |
| Speech to speech | **31 ms**<br><sub>28.2× real time</sub> | **36 ms**<br><sub>19.8× real time</sub> | **52 ms**<br><sub>10.4× real time</sub> | **22 ms**<br><sub>36.7× real time</sub> | **32 ms**<br><sub>20.7× real time</sub> | **78 ms**<br><sub>16.0× real time</sub> |
| Live conversation | **29 ms**<br><sub>26.2× real time</sub> | **39 ms**<br><sub>18.2× real time</sub> | **47 ms**<br><sub>10.5× real time</sub> | **17 ms**<br><sub>35.6× real time</sub> | **26 ms**<br><sub>20.5× real time</sub> | **52 ms**<br><sub>16.0× real time</sub> |

## GPU memory

Voltron adds six lookup tables to LFM3. Set `VOLTRON_TABLES=ram` to free **5.7 GiB of VRAM** and keep **98% of the speed**.

| | H100 | A100 | L4 | RTX 5090 | RTX PRO 6000 | RTX PRO 4000 | RTX PRO 2000 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Tables on GPU | 8,067 MiB<br><sub>560 tok/s</sub> | 7,969 MiB<br><sub>405 tok/s</sub> | 7,736 MiB<br><sub>197 tok/s</sub> | 8,046 MiB<br><sub>845 tok/s</sub> | 8,097 MiB<br><sub>709 tok/s</sub> | 7,770 MiB<br><sub>417 tok/s</sub> | 7,570 MiB<br><sub>221 tok/s</sub> |
| Tables in RAM | **2,283 MiB**<br><sub>553 tok/s</sub> | **2,185 MiB**<br><sub>398 tok/s</sub> | **1,952 MiB**<br><sub>195 tok/s</sub> | **2,262 MiB**<br><sub>832 tok/s</sub> | **2,313 MiB**<br><sub>696 tok/s</sub> | **1,986 MiB**<br><sub>410 tok/s</sub> | **1,776 MiB**<br><sub>218 tok/s</sub> |
| Tables in RAM + DSpark | **2,739 MiB**<br><sub>851 tok/s</sub> | — | **2,442 MiB**<br><sub>396 tok/s</sub> | **2,592 MiB**<br><sub>1,187 tok/s</sub> | **2,643 MiB**<br><sub>1,036 tok/s</sub> | **2,444 MiB**<br><sub>619 tok/s</sub> | **2,086 MiB**<br><sub>404 tok/s</sub> |

Moving the tables to RAM gave identical answers on all 24 prompts. The tables stay in BF16 in both modes.

On the RTX PRO 2000, **LFM3-1.7B + DSpark** ran at **456 tok/s in 1,724 MiB** on the same prompts. The context cache grows with your input.

Voltron with its tables in RAM, how many times faster than Transformers with its tables in RAM:

| | H100 | A100 | L4 | RTX 5090 | RTX PRO 4000 |
| --- | :---: | :---: | :---: | :---: | :---: |
| Writing | **15.9×**<br><sub>34.8 → 553 tok/s</sub> | **15.9×**<br><sub>25.0 → 398 tok/s</sub> | **5.4×**<br><sub>36.0 → 195 tok/s</sub> | **20.2×**<br><sub>41.1 → 832 tok/s</sub> | **17.9×**<br><sub>22.9 → 410 tok/s</sub> |
| Writing with DSpark | **24.5×**<br><sub>34.8 → 851 tok/s</sub> | — | **11.0×**<br><sub>36.0 → 396 tok/s</sub> | **28.9×**<br><sub>41.1 → 1,187 tok/s</sub> | **27.0×**<br><sub>22.9 → 619 tok/s</sub> |
| VRAM | **2.5× less**<br><sub>5,785 → 2,283 MiB</sub> | **2.6× less**<br><sub>5,757 → 2,185 MiB</sub> | **2.8× less**<br><sub>5,480 → 1,952 MiB</sub> | **2.6× less**<br><sub>5,900 → 2,262 MiB</sub> | **2.8× less**<br><sub>5,558 → 1,986 MiB</sub> |

## Supported hardware

| Hardware | Support |
| --- | :---: |
| NVIDIA GeForce RTX 30 / 40 / 50 series | ✅ |
| NVIDIA RTX workstation GPUs, Ampere and newer | ✅ |
| NVIDIA data center GPUs, including L4, A100 and H100 | ✅ |

Linux, Docker with NVIDIA GPU support and an Ampere or newer GPU. The desktop image uses CUDA 13. DSpark needs FP8 Tensor Cores (SM 8.9 or newer).

## Quick start

From the repository root, download the weights with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) and build the image once.

```sh
hf download LiquidAI/LFM3-1.7B tokenizer.json chat_template.jinja --local-dir models/lfm3
hf download LiquidAI/LFM3-1.7B-GGUF LFM3-1.7B-QAD-Q4_0.gguf --local-dir models/lfm3
docker build -t lfm3-serve-fast .
```

Start LFM3 on localhost:

```sh
docker run --rm --gpus all -p 127.0.0.1:8080:8080 \
  -v "$PWD/models/lfm3:/weights:ro" \
  -v "$PWD/models/lfm3/LFM3-1.7B-QAD-Q4_0.gguf:/models/model.gguf:ro" \
  lfm3-serve-fast
```

In another terminal:

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' -d '{
    "model": "lfm3-1.7b",
    "messages": [{"role": "user", "content": "What is the capital of Portugal?"}],
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

### DSpark

DSpark uses a small draft model to predict several tokens ahead. LFM3 or Voltron checks them in one pass. The engine adjusts the draft length as it generates.

Download the [draft model](https://huggingface.co/rasyosef/LFM3-1.7B-DSpark) and restart with `--dspark`. The API stays the same.

```sh
hf download rasyosef/LFM3-1.7B-DSpark model.safetensors --local-dir models/lfm3/dspark

docker run --rm --gpus all -p 127.0.0.1:8080:8080 \
  -v "$PWD/models/lfm3:/weights:ro" \
  -v "$PWD/models/lfm3/LFM3-1.7B-QAD-Q4_0.gguf:/models/model.gguf:ro" \
  lfm3-serve-fast --dspark /weights/dspark
```

`LFM3_DSPARK_MODE` controls how the engine drafts and verifies tokens.

| Mode | What it does |
| --- | --- |
| `auto` | Default. Selects `fast` on supported Blackwell GPUs and `reference` elsewhere. |
| `fast` | Uses Tensor Cores for verification, tunes draft length for speed and shares KV reads across tokens. |
| `draft` | Accelerates the draft model while keeping the original target model calculations. |
| `reference` | Uses the original FP8 draft and verification kernels. |

In `fast` and `draft` modes, the engine packs the same draft checkpoint into NVFP4 on RTX 50 series and RTX PRO Blackwell GPUs. Other supported GPUs use FP8. The main model stays in Q4. Fast verification can change the generated text.

To force fast mode, add `-e LFM3_DSPARK_MODE=fast` before the Docker image name.

### Audio

```sh
sh fetch-audio.sh models/audio

docker run --rm --gpus all -p 127.0.0.1:8080:8080 \
  -v "$PWD/models/audio:/weights:ro" \
  -v "$PWD/models/audio/model.gguf:/models/model.gguf:ro" \
  lfm3-serve-fast
```

Turn text into a WAV file:

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' -d '{
    "model": "lfm3-audio-2b",
    "modalities": ["audio"],
    "messages": [{"role": "user", "content": "Your train leaves from platform four."}]
  }' | jq -r '.choices[0].message.audio.data' | base64 -d > reply.wav
```

### Voltron

Pack the [Voltron checkpoint](https://huggingface.co/Akahsizrr/voltron-1.2-mini) once with [pack-voltron.py](pack-voltron.py). The converter uses PyTorch, NumPy, safetensors and llama.cpp's `libggml-base.so` on `LD_LIBRARY_PATH`.

```sh
hf download Akahsizrr/voltron-1.2-mini --local-dir models/voltron
python pack-voltron.py models/voltron

docker run --rm --gpus all -p 127.0.0.1:8080:8080 -e VOLTRON_TABLES=ram \
  -v "$PWD/models/voltron:/weights:ro" \
  -v "$PWD/models/voltron/voltron.gguf:/models/model.gguf:ro" \
  lfm3-serve-fast
```

To use DSpark, add `-v "$PWD/models/lfm3/dspark:/draft:ro"` before the image name and `--dspark /draft` after it. On Voltron, enabling DSpark can change the generated text.

## API

Point an OpenAI client at `http://127.0.0.1:8080/v1`. Each server loads one model and processes one request at a time.

| Model ID | Context | Input | Output |
| --- | ---: | --- | --- |
| `lfm3-1.7b` | 128K | Text | Text, tool calls |
| `lfm3-audio-2b` | 32K | Text, speech | Text, speech, tool calls |
| `Akahsizrr/voltron-1.2-mini` | 128K | Text | Text, tool calls |
| `Akahsizrr/voltron-1.3-mini` | 128K | Text | Text, tool calls |
| `Nanbeige/Nanbeige4.3-3B` | 512K | Text | Text, tool calls |

| Endpoint | Description |
| --- | --- |
| `POST /v1/chat/completions` | Chat, streaming, tool calls and audio |
| `POST /v1/audio/transcriptions/live` | Stream speech in and receive the transcript as it arrives |
| `POST /v1/audio/chat` | Stream speech in and receive text and audio |
| `GET /v1/models` | Loaded model ID |
| `GET /health` | Server status, context size and slots |

Chat and model discovery also accept the `/openai/v1` prefix.

### Chat

- **Streaming.** Set `stream: true` for server-sent events.
- **Thinking.** Read `reasoning_content` separately from `content`. Thinking defaults to on for text models and off for Audio. Toggle it with `chat_template_kwargs.enable_thinking`.
- **Tools.** Pass OpenAI function definitions in `tools`. Use `tool_choice` to select a function.
- **Generation.** Omit `temperature` for model defaults or set it to `0` for greedy decoding. Limit output with `max_tokens` or `max_completion_tokens`.

### Speech

For recorded speech, include a content part with `type: "input_audio"` and `input_audio: {"format":"wav","data":"BASE64_WAV"}`.

Use `modalities: ["text", "audio"]` for a spoken reply with a transcript. Audio defaults to WAV for a complete response and 24 kHz mono PCM16 for streaming.

Both live endpoints accept raw 16 kHz mono PCM16, little-endian. For example, stream a recording to the transcriber:

```sh
ffmpeg -loglevel error -i call.wav -ac 1 -ar 16000 -f s16le - | \
  curl -sN -T - -X POST http://127.0.0.1:8080/v1/audio/transcriptions/live
```

## Options

Pass one startup flag after the Docker image name. Omit it for standard decoding.

| Flag | What it does |
| --- | --- |
| `--dspark DIR` | Enable [DSpark](#dspark) for LFM3-1.7B or Voltron. |
| `--dflash2 DIR` | Use the [DFlash2 draft](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2) with [Nanbeige4.3-3B Q6_K](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF). Set `NANBEIGE_VERIFY=nvfp4` for NVFP4 verification on RTX Blackwell. |
| `--layer-loop START END PASSES [SCALE]` | Repeat a range of layers. Bare `--layer-loop` runs layers 8–11 twice. |
| `--adapter FILE` | Load a single-pass adapter. |
| `--loop-adapter FILE` | Load an adapter for two passes through layers 8–11. |

Layer looping and adapters are unavailable on Voltron. Its tables default to GPU memory. Pass `-e VOLTRON_TABLES=ram` to Docker to keep them in system RAM.

## How it works

- **Rust + CUDA.** The same engine runs text generation, speech recognition and speech synthesis.
- **Packed weights.** CUDA kernels read Q4 blocks directly during generation.
- **DSpark.** The engine can generate several tokens per forward pass.
- **Long context.** Multiple attention heads and speculative tokens share the same KV reads, reducing memory traffic as the conversation grows.
- **Prefix caching.** Ask another question about the same document and the engine reuses the shared part of the prompt.
- **Voltron.** The GPU looks up only the rows it needs from each table, even when the tables live in RAM.
