"""Loopback integration tests for the catalog, adaptive policy and worker lifecycle."""
import http.client
from support import Handler, binary, cli, free_port, mock as mock_server, process, response, root, story_fixture
import subprocess
import json
import os
from pathlib import Path
import signal
import tempfile
import threading
import time

CHAT = "/v1/chat/completions"
STATS = "/v1/router/stats"
DECIDE = "/v1/systemone"
AUTO = dict(model="auto", messages=[dict(role="user", content="write code")], max_tokens=6)


def request(port, path, body=None, status=200, **headers):
    with response(port, path, body, timeout=8,
                  headers={"Authorization": "Bearer client-only", **headers}) as r:
        data = r.read()
        assert r.status == status, (path, status, r.status, data[:256])
        stream = r.headers.get_content_type() == "text/event-stream"
        return (data if stream else json.loads(data)), r.headers


def until(check):
    end = time.monotonic() + 8
    while time.monotonic() < end:
        if result := check():
            return result
        time.sleep(.04)
    raise AssertionError("timed out waiting for worker state")


def serve(*args):
    port = free_port()
    return process([binary, *args, "-p", str(port)], port, timeout=8,
                   env=dict(os.environ, ROUTER_TEST_KEY="provider-only"))


class Provider(Handler):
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
        body = json.loads(self.read())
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
            if model == "teacher":
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"hello"},"finish_reason":"stop"}]}\n\n')
            else:
                self.wfile.write(b'data: {"choices":[]}\n\n')
            self.wfile.flush()
            if model == "truncate":
                return
            if model == "hold":
                self.server.release.wait(5)
            self.wfile.write(b"data: [DONE]\n\n")
            return
        msg = dict(role="assistant", content="hello")
        if model == "student" and hasattr(self.server, "block"):
            self.server.block.wait(5)
            if getattr(self.server, "wrong", False):
                msg["content"] = "wrong"
        choice = dict(message=msg, finish_reason="stop")
        if body.get("logprobs"):
            top = [dict(token="A", logprob=-.1), dict(token="B", logprob=-3)]
            choice["logprobs"] = dict(content=[dict(top_logprobs=top)])
        if body.get("tools"):
            msg.update(content=None, tool_calls=[dict(id="call", type="function",
                       function=dict(name="weather", arguments="{}"))])
            choice["finish_reason"] = "tool_calls"
        self.send(dict(model=model, choices=[choice]))


def flash_profiles(tmp):
    config = tmp/"flash.toml"
    models = ["bitnet:2b", "bonsai:8b", "falcon-e:1b", "falcon-e:3b",
              "gemma3:4b", "llama3.1:8b", "qwen3:8b", "qwen3:30b"]
    config.write_text('[provider.local]\ntype="cfllm"\nmodels=' + json.dumps(models))
    result = subprocess.run([binary, "router", "--check", config], text=True,
                            capture_output=True, check=True, timeout=10)
    for name in models:
        assert "local::" + name in result.stdout, result.stdout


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
        assert request(port, DECIDE, dict(req, model="auto"))[0]["scoring"] == "top_logprobs"
    with serve("router", config) as port:
        data = request(port, STATS)[0]["data"]
        assert any(r["task"] == "coding" and r["quality"] == .95 for r in data)
        assert any(r["model"] == "test::broken" and r["failures"] for r in data)
        assert b"write code" not in (tmp/"stats.db").read_bytes()


def privacy(tmp, mock):
    config = tmp/"privacy.toml"
    config.write_text(f'''[provider.cloud]
url="http://127.0.0.1:{mock.server_port}/v1"
remote=true
auto=true
models=["tev1:0.8b","cloud"]
[provider.here]
url="http://127.0.0.1:{mock.server_port}/v1"
models=["here"]
[router]
strategy="priority"
decision="cloud::tev1:0.8b"
default="cloud::cloud"
auto_remote=true
[[router.tasks]]
name="coding"
description="Coding tasks"
models=["cloud::cloud","here::here"]
''')
    with serve("router", config) as port:
        mock.calls.clear()
        assert request(port, CHAT, dict(AUTO, local_only=True))[0]["model"] == "here"
        assert [x[1]["model"] for x in mock.calls] == ["here"]
        assert "local_only" not in mock.calls[0][1]
        assert request(port, CHAT, AUTO)[0]["model"] == "cloud"
        assert [x[1]["model"] for x in mock.calls[1:]] == ["tev1:0.8b", "cloud"]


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


    config.write_text(config.read_text().replace('"hold"', '"truncate"'))
    with serve("router", config) as port:
        mock.calls.clear()
        data, _ = request(port, CHAT, dict(AUTO, stream=True))
        assert len(mock.calls) == 1 and data == b'data: {"choices":[]}\n\n'
        assert request(port, STATS)[0]["data"][0]["failures"] == 1
        assert request(port, CHAT, AUTO)[0]["model"] == "other"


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


def shadow(tmp, mock):
    config = tmp/"shadow.toml"
    config.write_text(f'''[provider.test]
url="http://127.0.0.1:{mock.server_port}/v1"
models=["teacher", "student"]
[[router.tasks]]
name="coding"
match="write code"
models=["test::teacher"]
[[distill]]
task="coding"
teacher="test::teacher"
student="test::student"
path="shadow.jsonl"
traces=true
shadow_percent=100
min_examples=1
min_checks=1
min_quality=1.0
max_slowdown=100
trial_percent=50
max_percent=50
''')
    with serve("router", config) as port:
        def stats():
            return request(port, STATS)[0]["distill"][0]

        mock.calls.clear()
        request(port, CHAT, dict(AUTO, local_only=True))
        request(port, CHAT, dict(AUTO, model="test::teacher"))
        assert stats()["examples"] == 0 and len(mock.calls) == 2
        mock.block = threading.Event()
        assert request(port, CHAT, dict(AUTO, stream=True))[0].endswith(b"[DONE]\n\n")
        until(lambda: mock.calls[-1][1]["model"] == "student")
        assert not mock.calls[-1][1]["stream"] and stats()["percent"] == 0
        mock.block.set()
        until(lambda: stats()["percent"] == 50)
        assert request(port, CHAT, AUTO)[0]["model"] == "teacher"
        until(lambda: stats()["shadow"]["completed"] == 2)
        assert request(port, CHAT, AUTO)[0]["model"] == "student"
        mock.wrong = True
        turns = [*AUTO["messages"], dict(role="assistant",content="hello"), dict(role="user",content="write code again")]
        request(port, CHAT, dict(AUTO, messages=turns))
        until(lambda: stats()["shadow"]["completed"] == 3)
        assert stats()["percent"] == 0 and stats()["shadow"]["agreement"] < 1
        mock.wrong = False
        tool = dict(type="function", function=dict(name="weather"))
        request(port, CHAT, dict(AUTO, tools=[tool]))
        until(lambda: stats()["shadow"]["completed"] == 4)
        lines = (tmp/"shadow.jsonl").read_text().splitlines()
        assert len(lines) == 4
        assert len(json.loads(lines[2])["messages"]) == 4
        assert json.loads(lines[3])["messages"][-1]["tool_calls"][0]["function"]["arguments"] == {}


def workers(tmp):
    profile = tmp/"story.toml"
    profile.write_text(f'''[server]
port=8182
workers=1
max_body_bytes=65536
idle_seconds=30
{story_fixture(tmp)}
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
    # Catalog profiles support direct inspection and supervised startup.
    result = cli("inspect", config)
    assert "local::first" in result.stdout and "local::second" in result.stdout
    with serve(config) as port:
        assert request(port, CHAT, dict(AUTO, model="local::first", stream=True))[0].endswith(b"data: [DONE]\n\n")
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
        assert state("first")["evictions"] == 1
        assert request(port, STATS)[0]["memory"]["estimated_loaded_mb"] == 4
        until(lambda: not state("second")["pid"])
        request(port, CHAT, dict(AUTO, model="local::first", stream=True))
        pid = state("first")["pid"]
    assert not Path(f"/proc/{pid}").exists()
    # Learn A -> B twice, then check B starts before the next B request.
    config.write_text(config.read_text().replace("memory_mb=6", "memory_mb=8\npredict_after=2"))
    with serve("router", "--supervise", config) as port:
        for name in ("first", "second", "first", "second"):
            request(port, CHAT, dict(AUTO, model="local::" + name, stream=True))
        until(lambda: not state("first")["pid"] and not state("second")["pid"])
        request(port, CHAT, dict(AUTO, model="local::first", stream=True))
        until(lambda: request(port, STATS)[0]["memory"]["prefetches"] == 1)
        assert state("second")["pid"] and not state("first")["evictions"]
        request(port, CHAT, dict(AUTO, model="local::second", stream=True))
        assert request(port, STATS)[0]["memory"]["prefetch_hits"] == 1
    with serve("serve", profile) as worker:
        config.write_text(f'[provider.local]\ntype="cfllm"\nmodels=[{{profile="story.toml",port={worker}}}]\n')
        with serve("router", config) as port:
            assert request(port, CHAT, dict(AUTO, stream=True))[1]["X-CFLLM-Backend"] == "local::stories260K"
        assert request(worker, "/health")[0]["gateway"] == "ready"


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        flash_profiles(tmp)
        for sample in (root/"etc").glob("router*.toml"):
            assert "Static models:" in cli("inspect", sample).stdout
        with mock_server(Provider) as mock:
            mock.calls, mock.names, mock.fail = [], ["coder", "tev1:0.8b", "bad::name"], False
            mock.release = threading.Event()
            discovery(tmp, mock)
            privacy(tmp, mock)
            balancing(tmp, mock)
            distill(tmp, mock)
            shadow(tmp, mock)
        workers(tmp)
    print("router discovery, selection, decisions, streaming, learning and worker lifecycle passed")
