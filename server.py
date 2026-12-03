"""Private, single-sequence chat server. Bind loopback only."""

import argparse
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from transformers import AutoTokenizer

from engine import load_model
from fast import Runner

MODEL = "lfm3-1.7b"


class Chat:
    def __init__(self, path, capacity):
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=True
        )
        eos = json.loads((path / "generation_config.json").read_text())["eos_token_id"]
        self.stops = set(eos if isinstance(eos, list) else [eos])
        model = load_model(path.resolve())
        if not 1 <= capacity <= model.config.max_position_embeddings:
            raise ValueError("Invalid context capacity")
        self.runner = Runner(model, capacity)
        self.runner.capture()
        # Finish initialization before another thread uses the graph.
        torch.cuda.synchronize()
        self.lock = threading.Lock()

    def complete(self, data):
        if not isinstance(data, dict) or data.get("model", MODEL) != MODEL:
            raise ValueError("Expected a chat request for " + MODEL)
        unsupported = set(data) - {
            "model",
            "messages",
            "max_tokens",
            "max_completion_tokens",
            "temperature",
            "stream",
        }
        if (
            unsupported
            or data.get("temperature", 0) != 0
            or data.get("stream", False) is not False
        ):
            raise ValueError(
                "Only greedy non-streaming chat is supported. See README for accepted fields."
            )
        if "max_tokens" in data and "max_completion_tokens" in data:
            raise ValueError("Specify one output limit")
        limit = data.get("max_completion_tokens", data.get("max_tokens", 128))
        messages = data.get("messages")
        if (
            type(limit) is not int
            or limit < 1
            or not isinstance(messages, list)
            or not messages
        ):
            raise ValueError("Expected messages and a positive integer output limit")
        if any(
            not isinstance(m, dict)
            or m.get("role") not in ("system", "user", "assistant")
            or not isinstance(m.get("content"), str)
            for m in messages
        ):
            raise ValueError("Expected text messages")
        with self.lock:
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            prompt = self.tokenizer(
                text, return_tensors="pt", add_special_tokens=False
            )["input_ids"]
            n = prompt.shape[1]
            if n + limit > self.runner.capacity:
                raise ValueError(
                    f"{n} prompt tokens + {limit} output tokens exceed {self.runner.capacity}"
                )
            ids, _, _ = self.runner.generate(prompt.cuda(), limit, 1024, self.stops)
            answer = self.tokenizer.decode(ids, skip_special_tokens=True)
        return {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": MODEL,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": answer},
                    "finish_reason": "stop" if ids[-1] in self.stops else "length",
                }
            ],
            "usage": {
                "prompt_tokens": n,
                "completion_tokens": len(ids),
                "total_tokens": n + len(ids),
            },
        }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 60

    def reply(self, code, data):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/v1/models":
            self.reply(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": MODEL,
                            "object": "model",
                            "owned_by": "LiquidAI",
                            "created": 0,
                        }
                    ],
                },
            )
        else:
            self.reply(404, {"error": "Unknown route"})

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.close_connection = True
            return self.reply(404, {"error": "Unknown route"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if self.headers.get("Transfer-Encoding") or not 0 < size <= 8 * 1024 * 1024:
                raise ValueError("Expected Content-Length between 1 byte and 8 MiB")
            result = self.server.chat.complete(json.loads(self.rfile.read(size)))
        except ValueError as exc:
            self.close_connection = True
            return self.reply(400, {"error": {"message": str(exc)}})
        except Exception:  # noqa: BLE001 - isolate request failures at the HTTP boundary
            import traceback

            traceback.print_exc()
            self.close_connection = True
            return self.reply(500, {"error": {"message": "Generation failed"}})
        self.reply(200, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capacity", type=int, default=131072)
    parser.add_argument("--port", type=int, default=18085)
    args = parser.parse_args()
    chat = Chat(Path("/weights"), args.capacity)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.chat = chat
        print("Ready", server.server_address, flush=True)
        server.serve_forever()
