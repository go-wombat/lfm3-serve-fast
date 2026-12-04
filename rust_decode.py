"""Borrow the runner's CUDA graph for one greedy continuation."""

import ctypes as C
from pathlib import Path

import torch


class RustDecode:
    def __init__(self):
        lib = C.CDLL(str(Path(__file__).with_name("libdecode.so")))
        self.run = lib.decode
        self.run.argtypes = [
            C.c_void_p,
            C.c_void_p,
            C.c_void_p,
            C.c_void_p,
            C.c_size_t,
            C.POINTER(C.c_int64),
            C.c_size_t,
            C.POINTER(C.c_size_t),
        ]
        self.run.restype = C.c_int

    def __call__(self, graph, token, count, stops):
        if not count:
            return []
        if (
            graph is None
            or not token.is_cuda
            or token.dtype != torch.int64
            or token.numel() != 1
        ):
            raise ValueError("Expected a captured graph and one CUDA int64 token")
        ids = torch.empty(count, dtype=torch.int64, pin_memory=True)
        stop_ids = (C.c_int64 * len(stops))(*stops)
        written = C.c_size_t()
        with torch.cuda.device(token.device):
            status = self.run(
                graph.raw_cuda_graph_exec(),
                torch.cuda.current_stream().cuda_stream,
                token.data_ptr(),
                ids.data_ptr(),
                count,
                stop_ids,
                len(stops),
                C.byref(written),
            )
        if status:
            raise RuntimeError(f"Rust decode failed with CUDA status {status}")
        return ids[: written.value].tolist()
