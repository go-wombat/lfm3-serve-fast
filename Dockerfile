ARG DESKTOP_BUILD=nvidia/cuda:13.0.2-devel-ubuntu24.04
ARG DESKTOP_RUNTIME=nvidia/cuda:13.0.2-runtime-ubuntu24.04
ARG JETSON=nvcr.io/nvidia/l4t-jetpack:r36.4.0
ARG ARTIFACTS=build

FROM rust:1.95.0-bookworm AS rust
FROM ${DESKTOP_BUILD} AS build-amd64
ENV CUDA_ARCH=portable
FROM ${JETSON} AS build-arm64
ENV CUDA_ARCH=sm_87

FROM build-${TARGETARCH} AS build
COPY --from=rust /usr/local/rustup /usr/local/rustup
COPY --from=rust /usr/local/cargo/bin /usr/local/cargo/bin
ENV RUSTUP_HOME=/usr/local/rustup PATH=/usr/local/cargo/bin:${PATH}
RUN apt-get update && apt-get install -y --no-install-recommends build-essential ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY Cargo.toml Cargo.lock build.rs compile-cuda.sh native.cu prefill.cuh mx.cuh draft.cuh verify.cuh voltron.cuh m85.cuh nanbeige.cuh dflash.cuh ./
COPY src ./src
RUN sh compile-cuda.sh && cargo build --release --locked \
    && mkdir /out && cp target/release/lfm3 liblfm.so /out/

# Reuse binaries compiled in a CUDA container on offline builders.
FROM scratch AS packaged
ARG TARGETARCH
COPY dist/${TARGETARCH}/lfm3 dist/${TARGETARCH}/liblfm.so /out/
FROM ${ARTIFACTS} AS binaries

FROM ${DESKTOP_RUNTIME} AS runtime-amd64
ENV LD_LIBRARY_PATH=/native:${LD_LIBRARY_PATH}
FROM ${JETSON} AS runtime-arm64
FROM runtime-${TARGETARCH}
COPY --from=binaries /out/ /native/
ENTRYPOINT ["/native/lfm3", "/models/model.gguf", "/weights", "0.0.0.0:8080"]
CMD []
