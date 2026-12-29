"""Loopback and command fixtures. Keep test expectations independent of the runtime."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import struct
import subprocess
import threading

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from cfllm_local import binary, free_port, process, response, root, server


def cli(*args, ok=True, timeout=15, **kwargs):
    p = subprocess.run([binary, *args], capture_output=True, text=True, timeout=timeout, **kwargs)
    assert p.returncode >= 0 and (p.returncode == 0) == ok, (args, p.returncode, p.stdout, p.stderr)
    return p


def gguf_string(text):
    data = text.encode() if isinstance(text, str) else text
    return struct.pack("<Q", len(data)) + data


def story_fixture(folder):
    weights, tokenizer = folder/"model.bin", folder/"vocab.bin"
    weights.write_bytes(struct.pack("<7i", 64, 172, 5, 8, 4, 512, 512) + bytes(1056540 - 28))
    tokenizer.write_bytes(struct.pack("<i", 7) + struct.pack("<fi1s", 0, 1, b" ") * 512)
    return f'[local]\nweights="{weights}"\ntokenizer="{tokenizer}"'


def request(port, path, body=None, status=200, *, headers=None, timeout=600):
    with response(port, path, body, headers=headers, timeout=timeout) as reply:
        data = reply.read().decode()
        assert reply.status == status, (path, reply.status, data)
        return data


def events(raw):
    assert raw.endswith("data: [DONE]\n\n"), raw
    chunks = [line[5:].strip() for line in raw.splitlines() if line.startswith("data:")]
    assert chunks.pop() == "[DONE]"
    return [json.loads(chunk) for chunk in chunks]


def chat(port, body, status=200):
    raw = request(port, "/v1/chat/completions", body, status, timeout=1800)
    if status != 200:
        return raw
    if body.get("stream"):
        return [choice for event in events(raw) for choice in event["choices"]]
    return json.loads(raw)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def read(self):
        return self.rfile.read(int(self.headers["Content-Length"]))


@contextmanager
def mock(handler):
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as httpd:
        thread = threading.Thread(target=httpd.serve_forever, args=(.05,), daemon=True)
        thread.start()
        try:
            yield httpd
        finally:
            httpd.shutdown()
            thread.join()
