"""A Strata request must bypass the Qwen4 reasoning rewrite."""
from pathlib import Path
import subprocess
import tempfile
from support import Handler, free_port, mock as upstream_server, request, root, server

body = b'{"model":"inkling-2-mini-sq-15-abliterated","messages":[],"reasoning_effort":"low","stream":true}'
reply = b'data: {"choices":[]}\n\ndata: [DONE]\n\n'


class Echo(Handler):
    def do_POST(self):
        self.server.received = (self.path, self.read())
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(reply)


with upstream_server(Echo) as upstream, tempfile.TemporaryDirectory() as tmp:
    profile = Path(tmp)/"inkling-sq15.toml"
    profile.write_text((root/"etc/inkling-sq15.toml").read_text().replace("[8102]", f"[{upstream.server_port}]"))
    # A same-named custom profile still names its own upstream.
    err = subprocess.run([root/"cfllm", "--hip", profile], capture_output=True, timeout=5)
    assert err.returncode and b"Device selection requires a local model" in err.stderr
    with server(profile) as port:
        path = "/v1/chat/completions"
        assert request(port, path, body).encode() == reply
        assert upstream.received == (path, body)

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
        self.reply(usage=dict(completion_tokens=req["max_tokens"]),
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
        cfg["port"] = free_port()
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
