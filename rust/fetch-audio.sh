#!/bin/sh
# Run on the Linux target with curl.
set -eu
mkdir -p "${1:?destination directory required}"
cd "$1"
mkdir -p audio_tokenizer
base=https://huggingface.co/LiquidAI/LFM3-Audio-2B
get() {
    test -s "$2" && return 0
    curl -fsSL --retry 2 "$1" -o "$2.part"
    mv "$2.part" "$2"
}
get "$base-GGUF/resolve/39670cb5c42e9c4bfe046519ba7ffbe47f9552ad/LFM3-Audio-2B-Q4_0.gguf" model.gguf
weights=$base/resolve/58b8831d765fdb2e68e67595b0ff638616c7f8ce
for f in config.json tokenizer.json chat_template.jinja model.safetensors audio_tokenizer/model.safetensors; do get "$weights/$f" "$f"; done
