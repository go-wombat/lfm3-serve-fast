#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
rustc --edition=2021 --crate-type cdylib -C opt-level=3 -C panic=abort -C strip=symbols \
    -L "${CUDA_HOME:-/usr/local/cuda}/lib64" rust/decode.rs -o libdecode.so
