#!/bin/sh
# Run on the Linux target with curl and sha256sum.
set -eu
mkdir -p "${1:?destination directory required}/onnx"
cd "$1"
base=https://huggingface.co/LiquidAI/LFM3-Audio-2B
onnx=$base-ONNX/resolve/ac6eed2a1d6b16c785bfc1edc06b623164a22477
get() {
    test -s "$2" && return 0
    curl -fsSL --retry 2 "$1" -o "$2.part"
    mv "$2.part" "$2"
}
get "$base-GGUF/resolve/39670cb5c42e9c4bfe046519ba7ffbe47f9552ad/LFM3-Audio-2B-Q4_0.gguf" model.gguf
for f in config.json tokenizer.json chat_template.jinja; do get "$onnx/$f" "$f"; done
for graph in audio_encoder depth_decoder codec_decoder; do
    for ext in onnx onnx_data; do
        f=onnx/$graph.$ext
        get "$onnx/$f" "$f"
    done
done
# Only the speech embedding table is needed from the pinned BF16 checkpoint.
if ! test -s codebook.bf16; then
    curl -fsSL --retry 2 -r 63464-99203047 "$base/resolve/58b8831d765fdb2e68e67595b0ff638616c7f8ce/model.safetensors" -o codebook.part
    echo '0dbf83de78806ba9216a812e875b77a08937226a027b05dd17d7e239d08f4821  codebook.part' | sha256sum -c -
    mv codebook.part codebook.bf16
fi
