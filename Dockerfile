FROM nvidia/cuda:13.0.2-devel-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends python3-venv ca-certificates ninja-build \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /venv
ENV PATH=/venv/bin:$PATH PYTORCH_ALLOC_CONF=expandable_segments:True
RUN pip install --no-cache-dir torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
RUN pip install --no-cache-dir transformers==5.19.0 safetensors==0.8.0 \
    flashinfer-python==0.7.4 apache-tvm-ffi==0.1.11 'nvidia-cutlass-dsl[cu13]==4.8.0' \
    && pip install --no-cache-dir --no-deps flashinfer-jit-cache-sm120f==0.7.4+cu130 \
        --index-url https://flashinfer.ai/whl/cu130/
RUN pip install --no-cache-dir --no-deps flashinfer-jit-cache==0.7.4+cu130 --index-url https://flashinfer.ai/whl/cu130/
RUN apt-get update && apt-get install -y --no-install-recommends python3-dev && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install --no-cache-dir gguf==0.19.0
COPY engine.py fast.py qad.py suffix.py chat.py two_slot.py short_prefill.py ./
COPY rust/ ./rust/
COPY rust_decode.py rust_bench.py ./
ARG RUST_DECODE=0
RUN if [ "$RUST_DECODE" = 1 ]; then \
        apt-get update && apt-get install -y --no-install-recommends rustc && \
        sh rust/build.sh && apt-get purge -y --auto-remove rustc && \
        rm -rf /var/lib/apt/lists/*; \
    fi
ENTRYPOINT ["python", "-u", "engine.py", "/weights"]
