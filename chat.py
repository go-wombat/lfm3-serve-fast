"""Private two-slot greedy chat with SSE and Liquid's native function syntax."""

import json
import queue
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from transformers import AutoTokenizer

from engine import load_model
from qad import Q4Linear
from two_slot import TwoSlot

MODEL = "lfm3-1.7b"
CAP = 131072
ROOT = Path("/weights")
jobs = queue.Queue()


def encode(obj):
    return json.dumps(obj, ensure_ascii=False).encode()


def uid(prefix):
    return prefix + uuid.uuid4().hex


def prepare(d):
    if d.get("model", MODEL) != MODEL or d.get("temperature", 0) not in (0, None):
        raise ValueError("Use lfm3-1.7b with temperature 0")
    msgs = d["messages"]
    if not msgs:
        raise ValueError("Empty messages")
    for msg in msgs:
        for call in msg.get("tool_calls") or []:
            fn = call["function"]
            args = fn.get("arguments", "{}")
            if isinstance(args, str):
                fn["arguments"] = json.loads(args)
    tools = d.get("tools") or []
    choice = d.get("tool_choice", "auto")
    if choice == "none":
        tools = []
    if isinstance(choice, dict):
        tools = [
            v for v in tools if v["function"]["name"] == choice["function"]["name"]
        ]
    forced = choice == "required" or isinstance(choice, dict)
    if forced and not tools:
        raise ValueError("No matching tool")
    think = (
        bool((d.get("chat_template_kwargs") or {}).get("enable_thinking", False))
        and not forced
    )
    prefix = ""
    if forced:
        prefix = "<tool_call>\n"
        if len(tools) == 1:
            prefix += "<function=" + tools[0]["function"]["name"] + ">\n"
    text = (
        tok.apply_chat_template(
            msgs,
            tools=tools or None,
            tokenize=False,
            enable_thinking=think,
            add_generation_prompt=True,
        )
        + prefix
    )
    ids = tok.encode(text, add_special_tokens=False)
    limit = (
        d.get("max_completion_tokens")
        or d.get("max_tokens")
        or min(1024, CAP - len(ids))
    )
    if type(limit) != int or limit < 1 or not ids or len(ids) + limit > CAP:
        raise ValueError("Invalid token limit or context exceeded")
    return (
        ids,
        limit,
        think,
        prefix,
        {v["function"]["name"]: v["function"] for v in tools},
    )


def worker():
    while True:
        try:
            while True:
                try:
                    q, cancel, ids, limit = jobs.get(block=not bool(sched))
                except queue.Empty:
                    break
                if not cancel.is_set():
                    sched.submit(
                        (q, cancel), torch.tensor([ids], device="cuda"), limit, eos
                    )
            for i, j in enumerate(sched.live):
                if j and j.key[1].is_set():
                    sched.live[i] = None
            for (q, _), token, last in sched.step():
                q.put((token, last))
        except Exception:
            import traceback

            traceback.print_exc()
            for j in [*sched.live, *sched.queue]:
                if j:
                    j.key[0].put((None, True))
            sched.live[:] = [None, None]
            sched.queue.clear()


def arguments(body, schema):
    props = schema.get("parameters", {}).get("properties", {})
    args = {}
    for name, value in re.findall(r"<parameter=([^>]+)>(.*?)</parameter>", body, re.DOTALL):
        value = value.removeprefix("\n").removesuffix("\n")
        typ = props.get(name, {}).get("type")
        if typ in ("integer", "number", "boolean", "array", "object", "null"):
            value = json.loads(value)
        args[name] = value
    return json.dumps(args, ensure_ascii=False)


class Parser:
    def __init__(self, think, prefix, tools):
        self.buf = prefix
        self.think = think
        self.tools = tools
        self.calls = []
        self.current = None

    def feed(self, text, last):
        self.buf += text
        while self.buf:
            if self.current is not None:
                body, sep, rest = self.buf.partition("</function>")
                if not sep:
                    return
                fn = self.current["function"]
                fn["arguments"] = arguments(body, self.tools[fn["name"]])
                yield {
                    "tool_calls": [
                        {
                            "index": len(self.calls) - 1,
                            "function": {"arguments": fn["arguments"]},
                        }
                    ]
                }
                self.current = None
                self.buf = rest
                continue
            tags = (
                ["</think>"]
                if self.think
                else ["<think>", "<tool_call>", "</tool_call>", "<function="]
            )
            if self.buf.startswith("<function=") and not self.think:
                head, sep, rest = self.buf.partition(">")
                if not sep:
                    return
                name = head[10:].strip()
                if name not in self.tools:
                    raise ValueError("Model requested an undeclared function")
                self.current = {
                    "id": uid("call_"),
                    "type": "function",
                    "function": {"name": name, "arguments": ""},
                }
                self.calls.append(self.current)
                self.buf = rest
                yield {"tool_calls": [dict(self.current, index=len(self.calls) - 1)]}
                continue
            tag = next((s for s in tags if self.buf.startswith(s)), None)
            if tag:
                if tag in ("<think>", "</think>"):
                    self.think = tag == "<think>"
                self.buf = self.buf[len(tag) :]
                continue
            n = min(
                [self.buf.index(s) for s in tags if s in self.buf] or [len(self.buf)]
            )
            if n == len(self.buf) and not last:
                while (
                    n
                    and len(self.buf) - n < 12
                    and any(s.startswith(self.buf[n - 1 :]) for s in tags)
                ):
                    n -= 1
                # A partial marker can contain more than one character.
                for k in range(1, min(len(self.buf), 12) + 1):
                    if any(s.startswith(self.buf[-k:]) for s in tags):
                        n = min(n, len(self.buf) - k)
            if not n:
                return
            value, self.buf = self.buf[:n], self.buf[n:]
            if value.strip() or not self.calls:
                yield {"reasoning_content" if self.think else "content": value}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def reply(self, obj, status=200):
        body = encode(obj)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            return self.reply(
                {
                    "status": "ok",
                    "engine": "lfm3-serve-fast",
                    "slots": 2,
                    "context": CAP,
                }
            )
        if self.path == "/v1/models":
            return self.reply(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": MODEL,
                            "object": "model",
                            "created": 0,
                            "owned_by": "LiquidAI",
                            "max_model_len": CAP,
                        }
                    ],
                }
            )
        self.send_error(404)

    def event(self, obj):
        data = b"data: " + (encode(obj) if obj is not None else b"[DONE]") + b"\n\n"
        self.wfile.write(("%x\r\n" % len(data)).encode() + data + b"\r\n")

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.send_error(404)
        cancel = threading.Event()
        started = False
        try:
            n = int(self.headers.get("Content-Length", 0))
            if not 0 < n <= 16000000:
                self.close_connection = True
                raise ValueError("Invalid body length")
            d = json.loads(self.rfile.read(n))
            ids, limit, think, prefix, tools = prepare(d)
            parser = Parser(think, prefix, tools)
            stream = d.get("stream", False)
            meta = dict(
                id=uid("chatcmpl-"),
                created=int(time.time()),
                model=MODEL,
                object="chat.completion.chunk" if stream else "chat.completion",
            )

            def chunk(delta, finish=None):
                self.event(
                    dict(
                        meta, choices=[dict(index=0, delta=delta, finish_reason=finish)]
                    )
                )

            q = queue.Queue()
            jobs.put((q, cancel, ids, limit))
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                started = True
                chunk({"role": "assistant"})
            msg = {"role": "assistant", "content": ""}
            pending = []
            count = 0
            while True:
                token, last = q.get()
                if token is None:
                    raise RuntimeError("Inference failed")
                count += 1
                if token not in eos:
                    pending.append(token)
                text = tok.decode(
                    pending,
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                if not last and text.endswith("\ufffd"):
                    continue
                pending.clear()
                for delta in parser.feed(text, last):
                    if stream:
                        chunk(delta)
                    else:
                        for key in ("content", "reasoning_content"):
                            if key in delta:
                                msg[key] = msg.get(key, "") + delta[key]
                if last:
                    break
            finish = "stop" if token in eos else "length"
            if parser.calls and parser.current is None:
                finish = "tool_calls"
                msg["tool_calls"] = parser.calls
                if not msg["content"].strip():
                    msg["content"] = None
            usage = dict(
                prompt_tokens=len(ids),
                completion_tokens=count,
                total_tokens=len(ids) + count,
            )
            if stream:
                chunk({}, finish)
                if (d.get("stream_options") or {}).get("include_usage"):
                    self.event(dict(meta, choices=[], usage=usage))
                self.event(None)
                self.wfile.write(b"0\r\n\r\n")
            else:
                self.reply(
                    dict(
                        meta,
                        choices=[dict(index=0, message=msg, finish_reason=finish)],
                        usage=usage,
                    )
                )
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as exc:
            err = {"error": {"message": str(exc), "type": "request_error"}}
            if started:
                self.event(err)
                self.event(None)
                self.wfile.write(b"0\r\n\r\n")
            else:
                self.reply(err, 500 if isinstance(exc, RuntimeError) else 400)
        finally:
            cancel.set()


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    tok = AutoTokenizer.from_pretrained(
        ROOT, local_files_only=True, trust_remote_code=True
    )
    eos = set(json.loads((ROOT / "generation_config.json").read_text())["eos_token_id"])
    model = load_model(ROOT, Path("/models/model.gguf"))
    for layer in model.modules():
        if isinstance(layer, Q4Linear):
            layer.decode = True
            layer.prepare_fp8(False)
    sched = TwoSlot(model, CAP)
    torch.cuda.synchronize()
    threading.Thread(target=worker, daemon=True).start()
    print("Ready", flush=True)
    ThreadingHTTPServer(("0.0.0.0", 8080), Handler).serve_forever()
