![lfm3-serve-fast · Rust + CUDA · Up to 542 tokens/s · Speech at 14.5× real time](docs/banner.png)

A fast Rust and CUDA inference server for [LiquidAI LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B),
[LFM3-Audio-2B](https://huggingface.co/LiquidAI/LFM3-Audio-2B) and
[Voltron 1.2 Mini](https://huggingface.co/Akahsizrr/voltron-1.2-mini) on NVIDIA GPUs.

128K context, tool calls, live transcription and spoken replies. One Docker image. No Python or PyTorch at inference time.

**[Voltron at 318 tokens/s in 2.2 GiB of VRAM.](#gpu-memory)**

## Speed

LFM3-1.7B with [DSpark](#dspark). One request at a time, same QAD Q4 weights, thinking on.

| | RTX PRO 2000 |
| --- | :---: |
| Math | **1.91×**<br><sub>248 → 472 tok/s</sub> |
| Code | **1.45×**<br><sub>243 → 353 tok/s</sub> |
| Writing | **1.19×**<br><sub>243 → 288 tok/s</sub> |
| Overall | **1.51×**<br><sub>244 → 368 tok/s</sub> |

All 33,730 output tokens matched. Through the HTTP API, LFM3 averaged **371 tokens/s** and peaked at **542 tokens/s**.

LFM3-Audio-2B, time to first output over HTTP:

| | RTX PRO 2000 |
| --- | :---: |
| Text to speech | **18 ms** to first audio<br><sub>14.5× real time</sub> |
| Speech to speech | **44 ms** to first audio<br><sub>11.5× real time</sub> |
| Transcription | **17 ms** to first text |

## GPU memory

Voltron adds six lookup tables to LFM3. Set `VOLTRON_TABLES=ram` to free **5.7 GiB of VRAM** and keep **98% of the speed**.

| RTX PRO 2000 | Tables on GPU | Tables in RAM |
| --- | ---: | ---: |
| Voltron | 7,570 MiB · 222 tok/s | **1,776 MiB** · 218 tok/s |
| Voltron + DSpark | 8,012 MiB · 324 tok/s | **2,218 MiB** · 318 tok/s |

Moving the tables to RAM gave identical answers on all 24 prompts. The tables stay in BF16 in both modes.

On the same prompts, **LFM3-1.7B + DSpark** ran at **351 tok/s in 1,856 MiB**. The context cache grows with your input.

## Supported hardware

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

Download the [draft model](https://huggingface.co/rasyosef/LFM3-1.7B-DSpark) and restart with `--dspark`. The API stays the same.

```sh
hf download rasyosef/LFM3-1.7B-DSpark model.safetensors --local-dir models/lfm3/dspark

docker run --rm --gpus all -p 127.0.0.1:8080:8080 \
  -v "$PWD/models/lfm3:/weights:ro" \
  -v "$PWD/models/lfm3/LFM3-1.7B-QAD-Q4_0.gguf:/models/model.gguf:ro" \
  lfm3-serve-fast --dspark /weights/dspark
```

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
- **Generation.** Text models use greedy decoding. Omit `temperature` or set it to `0`. Limit output with `max_tokens` or `max_completion_tokens`.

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
| `--dspark DIR` | Enable speculative decoding for LFM3-1.7B or Voltron. |
| `--layer-loop START END PASSES [SCALE]` | Repeat a range of layers. Bare `--layer-loop` runs layers 8–11 twice. |
| `--adapter FILE` | Load a single-pass adapter. |
| `--loop-adapter FILE` | Load an adapter for two passes through layers 8–11. |

Layer looping and adapters are unavailable on Voltron. Its tables default to GPU memory. Pass `-e VOLTRON_TABLES=ram` to Docker to keep them in system RAM.

## How it works

- **Rust + CUDA.** The same engine runs text generation, speech recognition and speech synthesis.
- **Packed weights.** CUDA kernels read Q4 blocks directly during generation.
- **DSpark.** A small model proposes several tokens. LFM3 checks them in one pass.
- **Prefix caching.** Ask another question about the same document and the engine reuses the shared part of the prompt.
- **Voltron.** The GPU looks up only the rows it needs from each table, even when the tables live in RAM.
