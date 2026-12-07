#!/bin/sh
set -eu
# A desktop build carries native kernels plus PTX for newer devices.
case "${CUDA_ARCH:-portable}" in
  portable)
    supported=$(nvcc --list-gpu-code)
    set -- -gencode=arch=compute_80,code=compute_80 -gencode=arch=compute_89,code=compute_89
    for sm in 80 86 87 89 90 100 120; do
      if echo "$supported" | grep -qx "sm_$sm"; then
        if [ "$sm" = 120 ]; then sm=120a; fi
        set -- "$@" "-gencode=arch=compute_$sm,code=sm_$sm"
      fi
    done ;;
  sm_120|sm_120a) set -- -gencode=arch=compute_120a,code=sm_120a ;;
  *) set -- "-arch=$CUDA_ARCH" ;;
esac
nvcc -std=c++17 -O3 "$@" -Xcompiler=-fPIC --shared native.cu -lcublasLt -lcufft \
  -L"${CUDA_HOME:-/usr/local/cuda}/lib64/stubs" -lcuda -o liblfm.so
