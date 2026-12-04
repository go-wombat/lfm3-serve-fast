#!/bin/sh
set -eu
nvcc -std=c++17 -O3 -arch="${CUDA_ARCH:-native}" -Xcompiler=-fPIC --shared native.cu -lcublas -o liblfm.so
