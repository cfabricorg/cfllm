"""Loopback integration tests for the catalog, adaptive policy and worker lifecycle."""
from contextlib import contextmanager
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "cfllm"
CHAT = "/v1/chat/completions"
STATS = "/v1/router/stats"
DECIDE = "/v1/systemone"
AUTO = dict(model="auto", messages=[dict(role="user", content="write code")], max_tokens=6)


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def request(port, path, body=None, status=200, **headers):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=8)
    try:
        if body is not None and not isinstance(body, str):
            body = json.dumps(body)
        c.request("POST" if body is not None else "GET", path, body,
                  {"Authorization": "Bearer client-only", **headers})
        with c.getresponse() as r:
            data = r.read()
            assert r.status == status, (path, status, r.status, data[:256])
            stream = r.headers.get_content_type() == "text/event-stream"
            return (data if stream else json.loads(data)), r.headers
    finally:
        c.close()


def until(check):
    end = time.monotonic() + 8
    while time.monotonic() < end:
        if result := check():
            return result
        time.sleep(.04)
    raise AssertionError("timed out waiting for worker state")


@contextmanager
def serve(*args):
    port = free_port()
    proc = subprocess.Popen([BIN, *args, "-p", str(port)], cwd=ROOT,
                            env=dict(os.environ, ROUTER_TEST_KEY="provider-only"))
    try:
        def ready():
            assert proc.poll() is None, (args, proc.returncode)
            try:
                return request(port, "/health")
            except ConnectionRefusedError:
                return False
        until(ready)
        yield port
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise


class Provider(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, data, status=200):
        self.send_response(status)
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def do_GET(self):
        assert self.path == "/v1/models"
        if self.server.fail:
            return self.send({}, 503)
        self.send(dict(data=[dict(id=name) for name in self.server.names]))

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        model = body["model"]
        self.server.calls.append((self.path, body, self.headers.get("Authorization")))
        if self.path == DECIDE:
            if model == "tev1:0.8b":
                if self.server.fail:
                    return self.send({}, 503)
                return self.send(dict(answers=dict(route=dict(choice="t0"))))
            return self.send({}, 405)
        assert self.path == CHAT
        if model == "broken":
            return self.send(dict(error="overloaded"), 429)
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"choices":[]}\n\n')
            self.wfile.flush()
            if model == "hold":
                self.server.release.wait(5)
            self.wfile.write(b"data: [DONE]\n\n")
            return
        msg = dict(role="assistant", content="hello")
        choice = dict(message=msg, finish_reason="stop")
        if body.get("logprobs"):
            top = [dict(token="A", logprob=-.1), dict(token="B", logprob=-3)]
            choice["logprobs"] = dict(content=[dict(top_logprobs=top)])
        if body.get("tools"):
            msg.update(content=None, tool_calls=[dict(id="call", type="function",
                       function=dict(name="weather", arguments="{}"))])
            choice["finish_reason"] = "tool_calls"
        self.send(dict(model=model, choices=[choice]))


def discovery(tmp, mock):
    config = tmp/"router.toml"
    config.write_text(f'''[provider.test]
url="http://127.0.0.1:{mock.server_port}/v1"
discover=true
key_env="ROUTER_TEST_KEY"
models=[{{id="coder",name="qwen4"}}, "broken"]
[provider.remote]
url="https://invalid.invalid/v1"
models=["other"]
[router]
strategy="priority"
default="test::qwen4"
decision="test::tev1:0.8b"
history="stats.db"
[[router.tasks]]
name="coding"
description="Programming"
models=["test::broken", "test::qwen4"]
''')
    with serve("router", config) as port:
        def ids():
            return [x["id"] for x in request(port, "/v1/models")[0]["data"]]
        assert "test::tev1:0.8b" in ids() and "test::qwen4" in ids() and "test::coder" not in ids()
        assert "test::bad::name" not in ids()
        assert request(port, "/api/show", dict(model="test::tev1:0.8b"))[0]["capabilities"] == ["decision"]
        request(port, CHAT, dict(AUTO, model="test::unknown"), 404)
        request(port, CHAT, dict(AUTO, model="test::tev1:0.8b"), 400)
        request(port, CHAT, dict(AUTO, model="remote::other"), 403, **{"X-CFLLM-Local-Only": "true"})
        request(port, CHAT, dict(AUTO, model="remote::other", local_only=True), 403)
        request(port, CHAT, '{"model":"a","model":"b","messages":[{}]}', 400)
        assert not mock.calls
        output, headers = request(port, CHAT, AUTO)
        assert headers["X-CFLLM-Task"] == "coding" and headers["X-CFLLM-Backend"] == "test::qwen4"
        assert [x[1]["model"] for x in mock.calls] == ["tev1:0.8b", "broken", "coder"]
        assert all(auth == "Bearer provider-only" for _, _, auth in mock.calls)
        assert output["model"] == "coder"
        feedback = dict(request_id=headers["X-CFLLM-Request-ID"], score=.95)
        assert request(port, "/v1/router/feedback", feedback)[0]["quality"] == .95
        request(port, "/v1/router/feedback", feedback, 404)
        request(port, CHAT, dict(AUTO, model="test::broken"), 429)
        req = dict(model="test::qwen4", state="write code", questions=dict(route=dict(
            type="choice", instructions="Classify", criteria=dict(code="Coding", other="Other"))))
        result = request(port, DECIDE, req)[0]
        assert result["answers"]["route"]["choice"] == "code" and result["scoring"] == "top_logprobs"
        tool = dict(type="function", function=dict(name="weather"))
        result = request(port, CHAT, dict(AUTO, tools=[tool], model="test::qwen4"))[0]
        assert result["choices"][0]["message"]["tool_calls"] and mock.calls[-1][1]["tools"] == [tool]
        mock.fail = True
        assert request(port, "/v1/router/refresh", {})[0]["discovery_errors"]
        assert "test::tev1:0.8b" in ids()
        assert request(port, CHAT, AUTO)[1]["X-CFLLM-Task"] == "chat"
        mock.fail = False
        mock.names = ["new"]
        assert not request(port, "/v1/router/refresh", {})[0]["discovery_errors"]
        assert "test::new" in ids() and "test::tev1:0.8b" not in ids()
    with serve("router", config) as port:
        data = request(port, STATS)[0]["data"]
        assert any(r["task"] == "coding" and r["quality"] == .95 for r in data)
        assert any(r["model"] == "test::broken" and r["failures"] for r in data)
        assert b"write code" not in (tmp/"stats.db").read_bytes()


def balancing(tmp, mock):
    config = tmp/"balance.toml"
    config.write_text(f'''[provider.test]
url="http://127.0.0.1:{mock.server_port}/v1"
models=["hold","other"]
[router]
strategy="round_robin"
''')
    with serve("router", config) as port:
        assert [request(port, CHAT, AUTO)[0]["model"] for _ in range(3)] == ["hold", "other", "hold"]
    config.write_text(config.read_text().replace("round_robin", "adaptive"))
    with serve("router", config) as port:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        c.request("POST", CHAT, json.dumps(dict(AUTO, model="test::hold", stream=True)))
        try:
            with c.getresponse() as stream:
                assert stream.status == 200 and stream.readline().startswith(b"data:")
                assert request(port, STATS)[0]["workers"]["test::hold"]["active"] == 1
                assert request(port, CHAT, AUTO)[0]["model"] == "other"
                mock.release.set()
                assert stream.read().endswith(b"data: [DONE]\n\n")
        finally:
            mock.release.set()
            c.close()


def distill(tmp, mock):
    config = tmp/"learn.toml"
    config.write_text(f'''[provider.test]
url="http://127.0.0.1:{mock.server_port}/v1"
models=["teacher", "student"]
[[distill]]
teacher="test::teacher"
student="test::student"
path="turns.jsonl"
batch=1
trial_percent=50
max_percent=100
min_ratings=1
max_rows=4
''')
    with serve("router", config) as port:
        path = tmp/"turns.jsonl"
        request(port, CHAT, dict(AUTO, local_only=True))
        request(port, CHAT, dict(AUTO, stream=True))
        request(port, CHAT, dict(AUTO, tools=[dict(type="function")]))
        assert not path.exists()
        assert request(port, CHAT, AUTO)[0]["model"] == "teacher"
        until(lambda: path.exists() and path.stat().st_size)
        assert path.stat().st_mode & 0o777 == 0o600
        assert json.loads(path.read_text())["messages"][-1] == dict(role="assistant", content="hello")
        assert request(port, CHAT, AUTO)[0]["model"] == "teacher"
        for score, percent in ((1, 100), (0, 0)):
            data, headers = request(port, CHAT, AUTO)
            assert data["model"] == "student"
            request(port, "/v1/router/feedback", dict(request_id=headers["X-CFLLM-Request-ID"], score=score))
            assert request(port, STATS)[0]["distill"][0]["percent"] == percent
        assert request(port, CHAT, AUTO)[0]["model"] == "teacher"


def workers(tmp):
    weights, tokenizer = tmp/"model.bin", tmp/"vocab.bin"
    weights.write_bytes(struct.pack("<7i", 64, 172, 5, 8, 4, 512, 512) + bytes(1056540 - 28))
    tokenizer.write_bytes(struct.pack("<i", 7) + struct.pack("<fi1s", 0, 1, b" ") * 512)
    profile = tmp/"story.toml"
    profile.write_text(f'''[server]
port=8182
workers=1
max_body_bytes=65536
idle_seconds=30
[local]
weights="{weights}"
tokenizer="{tokenizer}"
''')
    config = tmp/"local.toml"
    config.write_text('''[provider.local]
type="cfllm"
models=[{name="first",profile="story.toml",memory_mb=4,autoload=true},
        {name="second",profile="story.toml",memory_mb=4}]
[workers]
memory_mb=6
start_seconds=6
idle_seconds=2
''')
    with serve("router", "--supervise", config) as port:
        def state(model):
            return request(port, STATS)[0]["workers"]["local::" + model]
        first = until(lambda: state("first")["pid"])
        assert not state("second")["pid"]
        os.kill(first, signal.SIGKILL)
        until(lambda: state("first")["starts"] == 2)
        assert state("first")["pid"] != first and state("first")["crashes"] == 1
        assert request(port, "/v1/models")[0]["data"]
        request(port, CHAT, dict(AUTO, model="local::first", stream=True))
        stream = request(port, CHAT, dict(AUTO, model="local::second", stream=True))[0]
        assert stream.endswith(b"data: [DONE]\n\n")
        assert not state("first")["pid"] and state("second")["pid"]
        until(lambda: not state("second")["pid"])
        request(port, CHAT, dict(AUTO, model="local::first", stream=True))
        pid = state("first")["pid"]
    assert not Path(f"/proc/{pid}").exists()
    with serve("serve", profile) as worker:
        profile.write_text(profile.read_text().replace("port=8182", f"port={worker}"))
        config.write_text('[provider.local]\ntype="cfllm"\nmodels=["story.toml"]\n')
        with serve("router", config) as port:
            assert request(port, CHAT, dict(AUTO, stream=True))[1]["X-CFLLM-Backend"] == "local::stories260K"
        assert request(worker, "/health")[0]["gateway"] == "ready"


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as mock:
            mock.calls, mock.names, mock.fail = [], ["coder", "tev1:0.8b", "bad::name"], False
            mock.release = threading.Event()
            threading.Thread(target=mock.serve_forever, daemon=True).start()
            try:
                discovery(tmp, mock)
                balancing(tmp, mock)
                distill(tmp, mock)
            finally:
                mock.shutdown()
        workers(tmp)
    print("router discovery, selection, decisions, streaming, learning and worker lifecycle passed")
