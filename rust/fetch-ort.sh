#!/bin/sh
set -eu
# Only native shared libraries enter the runtime image.
fetch() {
    curl -fsSL --retry 2 "https://files.pythonhosted.org/packages/$1" -o runtime.whl
    echo "$2  runtime.whl" | sha256sum -c -
}

mkdir -p audio-libs
case $(uname -m) in
    x86_64)
        fetch 5c/ba/791cffd048fe5b044e620df55267e3e95c0e6e07d50b41e377c03dfc910f/nvidia_cudnn_cu13-9.24.0.43-py3-none-manylinux_2_27_x86_64.whl \
            71f181cd810e90f9b6023b01186fe82d13d65f0ec098581ee201d39fad769e4b
        unzip -jo runtime.whl 'nvidia/cudnn/lib/libcudnn*.so.9' -d audio-libs
        fetch ce/8b/c48e90baf9b9389c4c709dae202938e03a01c7ffc792888bafcf60e9a6b6/onnxruntime_gpu-1.32.0-cp312-cp312-manylinux_2_28_x86_64.whl \
            09637f3e38a1addc308dec5ef825a36eeb786e9615f45ec76aa29909df5cdd36
        unzip -jo runtime.whl 'onnxruntime/capi/libonnxruntime_providers_cuda.so' 'onnxruntime/capi/libonnxruntime_providers_shared.so' -d audio-libs ;;
    aarch64)
        fetch 4a/8f/1e43fb994513c7c7a9c6965272ef89d963c1bd4080993a6267bf913701d1/onnxruntime-1.32.0-cp312-cp312-manylinux_2_28_aarch64.whl \
            e36c187006e7a7c8b8d6d57f1a209dd63f52430dca6c282b177718ad6b841054 ;;
    *) exit 1 ;;
esac
unzip -p runtime.whl onnxruntime/capi/libonnxruntime.so.1.32.0 > audio-libs/libonnxruntime.so
rm runtime.whl
