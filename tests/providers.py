"""Loopback-only provider selection, fallback and streamed response tests."""
import contextlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import threading
import time

calls = []


class Upstream(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        assert self.path == "/v1/chat/completions"
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        model = body["model"]
        text = body["messages"][-1]["content"]
        calls.append((model, self.headers.get("Authorization"), body))
        first = model == "small/model"
        status = 200
        if first and text in ("unavailable", "limited", "invalid"):
            status = {"unavailable": 503, "limited": 429, "invalid": 400}[text]
        self.send_response(status)
        if body.get("stream") and status == 200:
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"id":"one"}\n\n')
            if text != "partial":
                self.wfile.write(b"data: [DONE]\n\n")
        else:
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            if first and text == "broken":
                self.wfile.write(b'invalid')
            else:
                reply = {"choices": [{"message": {"content": model}}]} if status == 200 else {"error": "failed"}
                self.wfile.write(json.dumps(reply).encode())


def call(port, text=None, status=200, route="/v1/chat/completions", raw=None, **extra):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    payload = {"model": "auto", "messages": [{"role": "user", "content": text}], **extra}
    if payload["model"] is None:
        del payload["model"]
    try:
        conn.request("POST" if text else "GET", route,
                     raw or (json.dumps(payload) if text else None),
                     {"Authorization": "Bearer client-only"})
        r = conn.getresponse()
        data = r.read()
        assert r.status == status, (r.status, data, payload)
        if not text:
            return json.loads(data)["data"]
        if extra.get("stream"):
            assert data.startswith(b"data: ") and (text == "partial" or data.endswith(b"[DONE]\n\n"))
        elif r.status == 200:
            assert json.loads(data)["choices"][0]["message"]["content"] == calls[-1][0]
        return r.getheader("X-CFLLM-Backend")
    finally:
        conn.close()


@contextlib.contextmanager
def router(strategy="priority", fallback=True, condition=""):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "router.toml"
        path.write_text(f'''[server]
port={port}
workers=2
max_body_bytes=65536
idle_seconds=10
[router]
strategy="{strategy}"
[[router.backends]]
name="small"
url="http://127.0.0.1:{backend.server_port}/v1"
model="small/model"
key_env="CF_TEST_KEY"
max_bytes=1024
drop_effort=true
{condition}
[[router.backends]]
name="target"
url="http://127.0.0.1:{backend.server_port}/v1"
model="full"
tools=true
fallback={str(fallback).lower()}
''')
        p = subprocess.Popen(["./cfllm", "-q", str(path)], env=dict(os.environ, CF_TEST_KEY="provider-only"))
        try:
            for i in range(500):
                assert p.poll() is None, p.returncode
                try:
                    models = call(port, route="/v1/models")
                    break
                except ConnectionRefusedError:
                    time.sleep(.01)
            else:
                raise TimeoutError
            assert [b["id"] for b in models] == ["auto", "cfllm-auto", "small", "target"]
            yield port
        finally:
            p.terminate()
            p.wait(timeout=10)


with ThreadingHTTPServer(("127.0.0.1", 0), Upstream) as backend:
    threading.Thread(target=backend.serve_forever, daemon=True).start()
    try:
        with router() as port:
            assert call(port, "hello", model="cfllm-auto", reasoning_effort="low") == "small"
            assert "reasoning_effort" not in calls[-1][2]
            assert call(port, "hello", model="target", reasoning_effort="low") == "target"
            assert calls[-1][2]["reasoning_effort"] == "low"
            assert call(port, "hello", model=None, seed=123) == "small"
            assert calls[-1][1] == "Bearer provider-only" and calls[-1][2]["seed"] == 123
            assert call(port, "hello", tools=[{"type": "function"}]) == "target"
            assert calls[-1][1] is None
            assert call(port, "x" * 1024) == "target"
            assert call(port, "hello", model="target", stream=True) == "target"
            before = len(calls)
            assert call(port, "partial", stream=True) == "small" and len(calls) == before + 1
            call(port, "hello", model="missing", status=404)
            call(port, "x", raw='{"model":"auto","model":"small","messages":[{}]}', status=400)
            assert call(port, "invalid", status=400) == "small"
            assert call(port, "unavailable") == "target"
            assert [c[0] for c in calls[-2:]] == ["small/model", "full"]
            assert call(port, "hello") == "target"
            assert call(port, "unavailable", model="small", status=503) == "small"
            stats = call(port, route="/v1/router/stats")
            assert stats[0]["failures"] == 2 and stats[1]["active"] == 0
        with router("round_robin", False) as port:
            assert [call(port, "hi") for i in range(4)] == ["small", "target"] * 2
        with router("adaptive", False) as port:
            assert [call(port, "hi") for i in range(2)] == ["small", "target"]
        with router(condition='match="function"') as port:
            assert call(port, "explain this") == "target"
            assert call(port, "write a function") == "small"
        for text in ("limited", "broken"):
            with router() as port:
                assert call(port, text) == "target"
                assert [c[0] for c in calls[-2:]] == ["small/model", "full"]
    finally:
        backend.shutdown()
print("Provider aliases, auto routing, fallback, SSE and credentials passed")
