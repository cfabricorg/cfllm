"""A Strata request must bypass the Qwen4 reasoning rewrite."""
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import socket
import subprocess
import tempfile
import threading
import time

root = Path(__file__).resolve().parents[1]
body = b'{"model":"inkling-2-mini-sq-15-abliterated","messages":[],"reasoning_effort":"low","stream":true}'
reply = b'data: {"choices":[]}\n\ndata: [DONE]\n\n'


class Echo(BaseHTTPRequestHandler):
    def do_POST(self):
        self.server.received = (self.path, self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(reply)


with HTTPServer(("127.0.0.1", 0), Echo) as upstream, tempfile.TemporaryDirectory() as tmp:
    threading.Thread(target=upstream.handle_request, daemon=True).start()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    profile = Path(tmp)/"inkling-sq15.toml"
    profile.write_text((root/"etc/inkling-sq15.toml").read_text().replace("[8102]", f"[{upstream.server_port}]"))
    # A same-named custom profile still names its own upstream.
    err = subprocess.run([root/"cfllm", "--hip", profile], capture_output=True, timeout=5)
    assert err.returncode and b"Device selection requires a local model" in err.stderr
    proc = subprocess.Popen([root/"cfllm", "-p", str(port), profile])
    try:
        client = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        for _ in range(100):
            try:
                client.connect()
                break
            except ConnectionRefusedError:
                if proc.poll() is not None:
                    raise
                time.sleep(.02)
        path = "/v1/chat/completions"
        client.request("POST", path, body)
        response = client.getresponse()
        assert response.status == 200 and response.read() == reply
        assert upstream.received == (path, body)
        client.close()
    finally:
        proc.terminate()
        proc.wait(timeout=5)

# Keep server timings separate from the (much faster) local mock transport.
class Timed(BaseHTTPRequestHandler):
    samples = [90, 28, 35, 32]

    def do_POST(self):
        import json
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert req["temperature"] == 0 and req["model"] == "sq15"
        n = req["max_tokens"]
        timing = {"predicted_n": n, "predicted_ms": 1000*n/self.samples.pop(0)}
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"timings": timing, "usage": {"completion_tokens": n},
                                    "choices": [{"message": {"content": "test"}}]}).encode())


with HTTPServer(("127.0.0.1", 0), Timed) as upstream:
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    try:
        log = subprocess.check_output(["python3", root/"tools/inkling.py", "--running-port",
                                       str(upstream.server_port), "--model-id", "sq15"], text=True)
        assert "Median decode 32.00 tok/s (31.25 ms/token)" in log
    finally:
        upstream.shutdown()

# Exercise the launcher with a fresh process for every trial. The fastest
# fixture changes its output. The second fastest never actually drafts.
import runpy
ink = runpy.run_path(str(root/"tools/inkling.py"))
mock = """
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
cfg = json.load(open(sys.argv[sys.argv.index("--config")+1]))
width = int(os.getenv("STRATA_INK_DFLASH2_FIXED", "0")) if cfg["drafting"] != "off" else -1
assert ("--draft-adapt" in cfg["args"]) == (width >= 0)
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def reply(self, **data):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())
    def do_GET(self):
        if self.path == "/v1/models":
            self.reply(data=[dict(id=cfg["model_name"])])
        else:
            assert self.path == "/metrics"
            n = self.server.count
            offered = 0 if width in (-1, 2) else n*10
            self.reply(engine=dict(drafting=cfg["drafting"], backend=cfg.get("actual", cfg["backend"])),
                       totals=dict(requests=n,drafts_offered=offered,drafts_accepted=offered//2))
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if req.get("reasoning_effort") == "none":
            assert req["messages"] == [dict(role="user",content="--fetch")] and req["max_tokens"] == 2
            assert not req["stream"]
            self.reply(choices=[dict(message=dict(content=cfg["backend"]))])
            return
        self.server.count += 1
        self.reply(usage=dict(completion_tokens=64),
                   timings=dict(predicted_per_second={-1:32, 0:34, 2:59, 4:48, 7:61}[width]),
                   choices=[dict(message=dict(content="changed" if width == 7 else "same"))])
server = HTTPServer((cfg["host"],cfg["port"]),Handler)
server.count = 0
server.serve_forever()
"""
with tempfile.TemporaryDirectory() as tmp:
    home = Path(tmp)
    (home/"serve").mkdir()
    (home/"serve/__init__.py").touch()
    (home/"serve/server.py").write_text(mock)
    (home/"dflash2.safetensors").touch()
    seen = []

    def trial(width):
        seen.append(width)
        cfg = ink["config"](home/"test.strata", home, 8192, "fp8", "off" if width is None else "dflash2")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            cfg["port"] = sock.getsockname()[1]
        return ink["serve"](home, cfg, 64, width)

    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()) as log:
        assert ink["tune"](trial) == 4
    assert seen == [None, 0, 2, 4, 7, 4, None]
    assert "accepted 15/30" in log.getvalue()
    assert "changed, excluding" in log.getvalue()
    assert "No draft activity" in log.getvalue()

    for backend in ("cuda", "hip"):
        cfg = ink["config"](home/"test.strata", home, 8192, backend=backend)
        with contextlib.redirect_stdout(io.StringIO()) as log:
            ink["serve"](home, cfg, 0, prompt="--fetch", tokens=2)
        assert log.getvalue().strip() == backend
        assert not ink["ready"](cfg["port"])

    cfg["actual"] = "cpu"
    try:
        ink["serve"](home, cfg, 0, prompt="--fetch", tokens=2)
    except SystemExit as exc:
        assert "Strata loaded cpu" in str(exc)
    else:
        raise AssertionError("Wrong backend accepted")
    assert not ink["ready"](cfg["port"])
