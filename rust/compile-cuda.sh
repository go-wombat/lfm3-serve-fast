#!/bin/sh
set -eu
nvcc -std=c++17 -O3 -arch="${CUDA_ARCH:-native}" -Xcompiler=-fPIC --shared native.cu -lcublasLt -L"${CUDA_HOME:-/usr/local/cuda}/lib64/stubs" -lcuda -o liblfm.so
