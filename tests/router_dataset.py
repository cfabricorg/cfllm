"""Per-request routing data is editable, reloadable and independent of prompts."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

from support import root

sys.path.insert(0, str(root/"tools/router"))
from requests_data import Dataset
from similarity import describe, estimate, Estimate


def storage(folder):
    config = dict(path="routes.jsonl", mode="review", pending="review.jsonl")
    active = folder/"routes.jsonl"
    pending = folder/"review.jsonl"
    data = Dataset(config, folder)
    pattern = SimpleNamespace(task="chat", tags={"python"}, signature="0123456789abcdef")
    model = "local::qwen4"
    assert not active.exists() and not pending.exists()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda i: data.record(pattern, model, .2, request_id=f"{i:032x}"), range(12)))
    assert not data.predict(pattern, {model}) and data.stats()["pending"] == 12
    assert pending.stat().st_mode & 0o777 == 0o600
    assert data.rate("0"*32, .8)
    rows = [json.loads(line) for line in pending.read_text().splitlines()]
    assert len(rows) == 12 and len({r["id"] for r in rows}) == 12
    selected = next(r for r in rows if r["id"] == "0"*32)
    assert selected["score"] == .8 and selected["latency_ms"] == 200
    pending.write_text(json.dumps(selected))
    other = Dataset(config, folder)
    assert other.approve() == 1 and not other.approve()
    assert data.predict(pattern, {model})[model].quality == .8 and not pending.read_bytes()
    active.write_text("invalid\n")
    assert data.predict(pattern, {model})[model].quality == .8 and data.stats()["error"]
    try:
        Dataset(config, folder)
    except ValueError as e:
        assert "line 1" in str(e)
    else:
        raise AssertionError("accepted malformed data")
    active.unlink()
    assert not data.predict(pattern, {model}) and not data.stats()["error"]
    data = Dataset(dict(path="routes.jsonl", max_rows=2), folder)
    active.write_text(json.dumps(dict(model=model, task="chat", tags=["python"], score=1)))
    data.record(pattern, model, 1)
    data.record(pattern, model, 2)
    assert len(active.read_text().splitlines()) == 2 and data.stats()["dropped"] == 1
    original = active.read_bytes().splitlines()[0]
    assert data.rate(data.active.rows[-1]["id"], .8)
    assert active.read_bytes().splitlines()[0] == original
    data = Dataset(dict(path="routes.jsonl", mode="read_only"), folder)
    before = active.read_bytes()
    data.record(pattern, model, 3)
    assert not data.rate(data.active.rows[-1]["id"], 0) and before == active.read_bytes()


def neighbors():
    a, b = "local::qwen4", "local::gemma4:31b"

    def profile(text, **kw):
        return describe("chat", dict(messages=[dict(role="user", content=text)], **kw))

    cases = []
    for language, preferred in [("Python", a), ("Rust", b)]:
        pattern = profile(f"Fix a crash in my {language} code. PRIVATE_IDENTIFIER")
        for model in (a, b):
            cases.append(dict(task="chat", model=model, tags=sorted(pattern.tags), signature=pattern.signature,
                              latency_ms=300 if model == preferred else 10, score=int(model == preferred)))
    assert "private" not in json.dumps(cases).lower()
    for language, preferred in [("Python", a), ("Rust", b)]:
        query = profile(f"Debug this {language} exception")
        scores = estimate(query, {a,b}, cases)
        assert scores[preferred].quality == 1 and scores[preferred].matches == 1
        assert min(scores, key=lambda m: scores[m].rank(0,0,1)) == preferred
    assert not estimate(profile("Translate this into Spanish"), {a,b}, cases)
    assert not estimate(profile("Fix my Python code", tools=[{}]), {a,b}, cases)
    assert estimate(profile("custom phrase"), {a,b}, [dict(task="chat", model=b, tags=["size:short"],
                                                          score=1)])[b].quality == 1
    # Routine timing measurements must not evict the last explicit rating.
    query = profile("Fix my Python error")
    timing = dict(task="chat", model=a, tags=sorted(query.tags), signature=query.signature, latency_ms=20)
    rows = [dict(timing, score=0)] + [timing] * 100
    assert estimate(query, {a}, rows)[a].quality == 0
    rows.extend([dict(task="chat", model=a, tags=["lang:python"], score=0),
                 dict(task="chat", model=a, tags=["lang:python","intent:debug"], score=1)])
    assert estimate(query, {a}, rows)[a].quality == 1
    assert Estimate(3,0,5).rank(0,0,1) > Estimate().rank(0,0,1)
    assert Estimate(2,1,5).rank(0,0,1) < Estimate(1,None,10).rank(0,0,1)


def routing(folder):
    from router import CHAT, STATS, Provider, mock_server, serve, request
    from support import cli
    preview = "/v1/router/preview"
    active = folder/"active.jsonl"
    pending = folder/"pending.jsonl"
    config = folder/"rule.toml"
    python = dict(model="auto", messages=[dict(role="user",content="Fix a Python crash in PRIVATE_IDENTIFIER")])
    rust = dict(model="auto", messages=[dict(role="user",content="Fix a Rust crash in PRIVATE_IDENTIFIER")])
    with mock_server(Provider) as mock:
        mock.calls = []
        config.write_text(f'''[provider.test]
url="http://127.0.0.1:{mock.server_port}/v1"
models=["first","second"]
[router]
history="aggregates.sqlite"
[router.dataset]
path="active.jsonl"
pending="pending.jsonl"
mode="review"
''')
        with serve("router", config) as port:
            def pick(body):
                return request(port, preview, body)[0]["model"]

            assert pick(python) == pick(rust) == "test::first"
            assert not mock.calls and not active.exists() and not pending.exists()
            request(port, CHAT, dict(python, model="test::second"))
            request(port, CHAT, dict(python, local_only=True))
            assert not pending.exists()
            _, headers = request(port, CHAT, python)
            assert headers["X-CFLLM-Matches"] == "0"
            feedback = dict(request_id=headers["X-CFLLM-Request-ID"], score=0)
            assert request(port, "/v1/router/feedback", feedback)[0]["dataset_updated"]
            assert "PRIVATE_IDENTIFIER" not in pending.read_text() and "hello" not in pending.read_text()
            assert pick(python) == "test::first" and not active.exists()
            info = json.loads(cli("router", "--dataset", "status", config).stdout)
            assert info["pending"] == 1 and Path(info["pending_path"]) == pending
            curated = b'{"task": "chat","tags":["lang:sql"],"model":"test::first", "score":1}\n\n'
            active.write_bytes(curated)
            assert json.loads(cli("router", "--dataset", "approve", config).stdout)["approved"] == 1
            assert active.read_bytes().startswith(curated)
            assert pick(python) == "test::second" and pick(rust) == "test::first"
            assert pick(dict(python, local_only=True)) == "test::first"
            assert request(port, CHAT, dict(python,stream=True))[1]["X-CFLLM-Backend"] == "test::second"
            assert json.loads(pending.read_text())["model"] == "test::second"
            active.write_text("malformed")
            assert pick(python) == "test::second"
            assert request(port, STATS)[0]["dataset"]["error"]
            active.write_text(json.dumps(dict(model="test::second",task="chat",tags=["lang:rust"],score=1)))
            assert pick(python) == "test::first" and pick(rust) == "test::second"
            active.unlink()
            assert pick(python) == pick(rust) == "test::first"
        config.write_text(config.read_text().replace('pending="pending.jsonl"\nmode="review"', 'mode="live"'))
        with serve("router", config) as port:
            assert pick(python) == "test::first"
            _, headers = request(port, CHAT, python)
            feedback = dict(request_id=headers["X-CFLLM-Request-ID"], score=.1)
            request(port, "/v1/router/feedback", feedback)
            assert pick(python) == "test::second"
        with serve("router", config) as port:
            assert pick(python) == "test::second" and pick(rust) == "test::first"
            active.unlink()
            assert pick(python) == "test::first"


def compare(folder):
    from router import CHAT, STATS, Handler, mock_server, serve, request, until
    import time

    class Chat(Handler):
        def do_POST(self):
            body = json.loads(self.read())
            name = body["model"]
            self.server.calls.append(name)
            content = "reference answer"
            if name == "teacher":
                time.sleep(.075)
            elif "Rust" in body["messages"][-1]["content"]:
                content = "different"
            self.send_response(200)
            self.end_headers()
            msg = dict(role="assistant", content=content)
            self.wfile.write(json.dumps(dict(model=name, choices=[
                dict(message=msg, finish_reason="stop")])).encode())

    with mock_server(Chat) as mock:
        mock.calls = []
        config = folder/"compare.toml"
        config.write_text(f'''[provider.test]
url="http://127.0.0.1:{mock.server_port}/v1"
models=["teacher", "fast"]
[provider.remote]
url="http://127.0.0.1:{mock.server_port}/v1"
auto=true
remote=true
models=["other"]
[router]
auto_remote=true
[router.dataset]
path="compare.jsonl"
reference="test::teacher"
compare_percent=100
''')
        with serve("router", config) as port:
            def ask(lang, **extra):
                body = dict(messages=[dict(role="user",content=f"Debug this {lang} crash")], **extra)
                return request(port, CHAT, body)[0]["model"]

            def checks(n):
                until(lambda: request(port, STATS)[0]["comparisons"]["completed"] == n)

            ask("Python", local_only=True)
            ask("Python", model="test::fast")
            assert len(mock.calls) == 2 and not (folder/"compare.jsonl").exists()
            assert ask("Python") == "teacher"
            checks(1)
            assert ask("Python") == "fast"
            checks(2)
            assert ask("Rust") == "teacher"
            checks(3)
            assert ask("Rust") == "teacher"
            checks(4)
            assert len(mock.calls) == 10 and "other" not in mock.calls
            raw = (folder/"compare.jsonl").read_text()
            assert "reference answer" not in raw and "Debug this" not in raw
            rows = [json.loads(line) for line in raw.splitlines()]
            assert len(rows) == 8
            for row in rows:
                if row["model"] == "test::fast":
                    assert row["agreement"] == int("lang:python" in row["tags"])
                    assert row["against"] == "test::teacher"


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        storage(Path(d))
        routing(Path(d))
        compare(Path(d))
    neighbors()
    print("router dataset control and request similarity passed")
