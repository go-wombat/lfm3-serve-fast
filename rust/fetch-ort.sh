#!/bin/sh
set -eu
# Extract only the native runtime from Microsoft's Linux distribution.
case $(uname -m) in
    x86_64) path=a3/81/55845186c20cba59f614991f4065dea148e48eeb9749893768c85ce64327
        sha=99e1074c4b2197accd5073052a465361be17b89c093b8ffb6e6bd8f986c52df8 ;;
    aarch64) path=4a/8f/1e43fb994513c7c7a9c6965272ef89d963c1bd4080993a6267bf913701d1
        sha=e36c187006e7a7c8b8d6d57f1a209dd63f52430dca6c282b177718ad6b841054 ;;
    *) exit 1 ;;
esac
if ! test -s libonnxruntime.so; then
    curl -fsSL --retry 2 "https://files.pythonhosted.org/packages/$path/onnxruntime-1.32.0-cp312-cp312-manylinux_2_28_$(uname -m).whl" -o runtime.whl
    echo "$sha  runtime.whl" | sha256sum -c -
    unzip -p runtime.whl onnxruntime/capi/libonnxruntime.so.1.32.0 > runtime.part
    mv runtime.part libonnxruntime.so
    rm runtime.whl
fi
