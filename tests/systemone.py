"""Pass tev1:0.8b or gemma4:31b for live checks and a repetition count to time them."""
import contextlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time


@contextlib.contextmanager
def serve(config, *args):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "server.toml"
        path.write_text(f"""[server]
port={port}
workers=1
max_body_bytes=1048576
idle_seconds=120
{config}
""")
        if isinstance(config, Path):
            path = config
        proc = subprocess.Popen(["./cfllm", "-q", "-p", str(port), *args, path])
        try:
            for _ in range(3000):
                if proc.poll() is not None:
                    raise RuntimeError("cfllm failed to start")
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=1):
                        break
                except ConnectionRefusedError:
                    time.sleep(.1)
            else:
                raise TimeoutError
            yield port
        finally:
            proc.terminate()
            proc.wait(timeout=60)


def call(port, data=None, route="/v1/systemone", status=200):
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    body = json.dumps(data) if data is not None and not isinstance(data, str) else data
    try:
        client.request("GET" if data is None else "POST", route, body,
                       {"Content-Type": "application/json", "Authorization": "Bearer client-only"})
        r = client.getresponse()
        raw = r.read()
        assert r.status == status, (route, r.status, raw)
        return json.loads(raw)
    finally:
        client.close()


def ticket(model):
    return dict(model=model, state={"ticket": "I was billed twice. Please refund the duplicate payment."},
                questions={
                    "department": dict(type="choice", instructions="Which team handles this ticket?",
                                       criteria=dict(shipping="Delivery questions", billing="Payments and refunds")),
                    "refund": dict(type="noul", instructions="Does the customer ask for a refund?"),
                    "sentiment": dict(type="score", instructions="How happy is the customer?",
                                      criteria=["unhappy", "neutral", "happy"])})


def tool(model, i=0):
    city = ["London", "Rome", "Paris", "Madrid", "Beijing"][i % 5]
    return dict(model=model, state=f"Latest user request: What's the weather today in {city}? Request {i}",
                questions={"tool": dict(type="choice",
                    instructions="Select the single tool needed next. Select none when no tool is needed.",
                    criteria=dict(none="No tool required", tool_0="weather: Get the latest weather in a city",
                                  tool_1="calculator: Compute arithmetic expressions",
                                  tool_2="calendar: List scheduled events"))})


def benchmark(port, model, count):
    for single in (True, False):
        samples = []
        for i in range(count):
            request = tool(model, i) if single else ticket(model)
            if not single:
                request["state"]["order_id"] = i
            start = time.perf_counter()
            result = call(port, request)
            samples.append(1000 * (time.perf_counter() - start))
            if single:
                assert result["answers"]["tool"]["choice"] == "tool_0", result
            else:
                check(result)
        p95 = sorted(samples)[math.ceil(.95 * count) - 1]
        print(f"{model} {'tool' if single else 'ticket'} n={count} "
              f"median={statistics.median(samples):.2f}ms p95={p95:.2f}ms")


def gemma_checks(port, model):
    call(port, ticket("another-model"), status=404)
    call(port, {"model": "other"}, "/api/show", 404)
    for state in ("", "   ", None, 1, "too long " * 3000):
        call(port, dict(tool(model), state=state), status=400)
    call(port, dict(ticket(model), questions={}), status=400)
    call(port, dict(ticket(model), stream=True), status=400)
    for kind, criteria in (("bad", {}), ("choice", {"one": None}), ("noul", {"invalid": "yes"}),
                           ("score", [1, 2]), ("score", ["x"] * 11), ("choice", {str(i): "" for i in range(27)})):
        call(port, dict(model=model, state="abc",
             questions={"q": dict(type=kind, instructions="test", criteria=criteria)}), status=400)
    call(port, json.dumps(tool(model)).replace('"none":', '"none":null,"n\\u006fne":'), status=400)
    req = tool("gemma4")
    req["state"] = ["What is the capital of Italy?"]
    question = req["questions"].pop("tool")
    question["criteria"] = {'no "tool"': "No tool required", "weather": "Look up current weather"}
    req["questions"]['escaped "key"'] = question
    result = call(port, req)
    assert result["answers"]['escaped "key"']["choice"] == 'no "tool"', result
    chat = dict(model=model, messages=[dict(role="user", content="Hello")], max_tokens=2)
    assert call(port, chat, "/v1/chat/completions")["choices"]


def check(answer, semantic=True):
    fields = answer["answers"]
    assert list(fields) == ["department", "refund", "sentiment"]
    assert 0 <= fields["refund"]["noul"] <= 1
    assert fields["department"]["choice"] in ("billing", "shipping")
    if semantic:
        assert fields["department"]["choice"] == "billing" and fields["refund"]["noul"] > .5, fields
    for name in ("department", "sentiment"):
        a = fields[name]
        assert 0 <= a["confidence"] <= 1
        assert abs(sum(a["probabilities"].values()) - 1) < 1e-5
    score = fields["sentiment"]
    assert score["legend"]["2"] == "happy"
    assert abs(sum(int(i)*p for i, p in score["probabilities"].items()) - score["score"]) < 1e-5
    assert answer["usage"]["input_tokens"] > 0 and answer["usage"]["output_tokens"] >= 0


def local_checks(port):
    entry = call(port, route="/v1/models")["data"][0]
    name = entry["id"]
    assert "decision" in entry["capabilities"]
    info = call(port, {"model": name}, "/api/show")
    assert info == call(port, route="/api/tags")["models"][0]
    assert info["model"] == name and "decision" in info["capabilities"]
    call(port, ticket("wrong-model"), status=404)
    call(port, dict(ticket(name), stream=True), status=400)
    call(port, dict(ticket(name), questions={}), status=400)
    answer = call(port, ticket(name))
    check(answer, semantic=False)
    assert answer["model"] == name and answer["usage"]["output_tokens"] == 0
    chat = dict(model=name, messages=[dict(role="user", content="Hello")], max_tokens=2)
    assert call(port, chat, "/v1/chat/completions")["choices"]
    return answer


def fixture_checks():
    # A zero-weight Stories model has uniform candidate scores. Its tokenizer
    # supplies A..Z as byte tokens, with no external model files required.
    with tempfile.TemporaryDirectory() as tmp:
        weights = Path(tmp) / "model.bin"
        tokenizer = Path(tmp) / "vocab.bin"
        weights.write_bytes(struct.pack("<7i", 64, 172, 5, 8, 4, 512, 512) + bytes(1056540 - 28))
        tokenizer.write_bytes(struct.pack("<i", 7) + struct.pack("<fi1s", 0, 1, b" ") * 512)
        config = f'[local]\nweights="{weights}"\ntokenizer="{tokenizer}"'
        with serve(config) as port:
            answer = local_checks(port)
            assert answer["answers"]["refund"]["noul"] == .5
            assert answer["answers"]["sentiment"]["score"] == 1
            assert answer["answers"]["department"]["confidence"] == 0
            req = tool(answer["model"])
            req["questions"]["tool"]["criteria"] = {str(i): None for i in range(26)}
            req["state"] = "x"
            req["questions"]["tool"]["instructions"] = "Pick a letter"
            a = call(port, req)["answers"]["tool"]
            assert len(a["probabilities"]) == 26 and a["confidence"] < 1e-6
            call(port, dict(req, state="x"*800), status=400)


class Upstream(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"path": self.path}).encode())

    def do_POST(self):
        data = self.rfile.read(int(self.headers["Content-Length"]))
        assert not self.headers.get("Authorization")
        self.send_response(400 if data == b"bad" else 200)
        self.end_headers()
        if self.path.startswith("/router/"):
            request = json.loads(data)
            model = request["model"]
            if self.path == "/router/chat/completions":
                assert model == "chat-model" and "questions" not in request
                result = {"choices": [{"message": {"content": "chat"}}]}
            else:
                assert self.path == "/router/systemone" and "messages" not in request
                assert model in ("bad-model", "good-model")
                answers = dict(department={"choice": "billing"}, refund={"noul": .9}, sentiment={"score": 1})
                if model == "bad-model":
                    answers[request["state"].get("bad", "department")] = dict(choice="unknown", noul=2, score=-1)
                result = dict(model=model, answers=answers)
            self.wfile.write(json.dumps(result).encode())
            return
        self.wfile.write(json.dumps({"path": self.path, "data": data.decode()}).encode())


class ChatOnly(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert not self.headers.get("Authorization")
        status = 200
        if self.path == "/v1/systemone":
            status, result = 400, {"error": "model is not a llama.cpp decision model"}
        else:
            assert self.path == "/v1/chat/completions" and "state" not in req
            model = req["model"]
            msg = req["messages"][0]["content"]
            choice = {"message": {"content": "ordinary chat"}}
            if req.get("logprobs"):
                assert req["max_tokens"] == 1 and req["top_logprobs"] == 20
                letters = "ABCD" if model == "all" else "A"
                top = [dict(token=c, logprob=-.5 if c == "B" else -4) for c in letters]
                choice["logprobs"] = {"content": [{"top_logprobs": top}]}
                if model == "plain":
                    status = 400
            elif msg != "Hello":
                if "response_format" in req:
                    schema = req["response_format"]["json_schema"]["schema"]
                    assert schema["required"] == ["q0", "q1", "q2"]
                    if model == "plain":
                        status = 400
                scores = {"q0": [0, 100], "q1": [5, 95], "q2": [20, 30, 50]}
                if model == "broken":
                    scores["q1"] = [0, 0]
                choice["message"]["content"] = json.dumps(scores)
            result = {"choices": [choice], "usage": {"prompt_tokens": 10, "completion_tokens": 1}}
        self.send_response(status)
        self.end_headers()
        self.wfile.write(json.dumps(result).encode())


def chat_checks():
    with ThreadingHTTPServer(("127.0.0.1", 0), ChatOnly) as backend:
        threading.Thread(target=backend.serve_forever, daemon=True).start()
        try:
            with serve(f"[ollama]\nupstream_ports=[{backend.server_port}]") as port:
                a = call(port, ticket("all"))
                check(a)
                assert a["scoring"] == "top_logprobs" and a["usage"]["input_tokens"] == 30
                for model in ("missing", "plain"):
                    a = call(port, ticket(model))
                    check(a)
                    assert a["scoring"] == "model_reported"
                    assert a["usage"]["output_tokens"] == (2 if model == "missing" else 1)
                    assert a["answers"]["sentiment"]["score"] == 1.3
                call(port, ticket("broken"), status=502)
            with serve(f'''[router]
strategy="priority"
[[router.backends]]
name="both"
model="all"
url="http://127.0.0.1:{backend.server_port}/v1"
systemone="chat"
[[router.backends]]
name="pinned"
model="all"
url="http://127.0.0.1:{backend.server_port}/v1"
''') as port:
                assert call(port, tool("auto"))["answers"]["tool"]["choice"] == "tool_0"
                check(call(port, ticket("both")))
                check(call(port, ticket("pinned")))
                req = dict(model="both", messages=[dict(role="user", content="Hello")])
                assert call(port, req, "/v1/chat/completions")["choices"]
        finally:
            backend.shutdown()


def router_checks(upstream):
    url = f"http://127.0.0.1:{upstream}/router"
    with serve(f'''[router]
strategy="priority"
[[router.backends]]
name="chat"
model="chat-model"
url="{url}"
systemone=false
[[router.backends]]
name="first"
model="bad-model"
url="{url}"
systemone=true
[[router.backends]]
name="second"
model="good-model"
url="{url}"
systemone=true
fallback=true
''') as port:
        catalog = call(port, route="/v1/models")["data"]
        assert [x["id"] for x in catalog if "decision" in x.get("capabilities", [])] == ["first", "second"]
        assert call(port, ticket("auto"))["model"] == "good-model"
        stats = call(port, route="/v1/router/stats")["data"]
        assert [s["calls"] for s in stats] == [0, 1, 1] and stats[1]["failures"] == 1
        assert call(port, ticket("second"))["model"] == "good-model"
        for field in ("department", "refund", "sentiment"):
            req = ticket("first")
            req["state"]["bad"] = field
            call(port, req, status=502)
        call(port, ticket("chat"), status=404)
        call(port, dict(ticket("auto"), stream=True), status=400)
        call(port, dict(ticket("auto"), questions={}), status=400)
        call(port, dict(ticket("auto"), questions={"q": dict(type="choice", instructions="bad")}), status=400)
        chat = dict(model="auto", messages=[dict(role="user", content="Hello")])
        assert call(port, chat, "/v1/chat/completions")["choices"]
        call(port, dict(chat, model="second"), "/v1/chat/completions", 404)


def main():
    fixture_checks()
    chat_checks()
    with ThreadingHTTPServer(("127.0.0.1", 0), Upstream) as backend:
        threading.Thread(target=backend.serve_forever, daemon=True).start()
        try:
            with serve(f"[ollama]\nupstream_ports=[{backend.server_port}]") as port:
                for route in ("/v1/models", "/api/tags"):
                    assert call(port, route=route)["path"] == route
                for route in ("/v1/systemone", "/api/show", "/v1/chat/completions"):
                    body = json.dumps(dict(ticket("tev1"), reasoning_effort="off"), indent=2)
                    assert call(port, body, route) == {"path": route, "data": body}
                assert call(port, "bad", status=400)["data"] == "bad"
                call(port, route="/v1/systemone", status=404)
                call(port, "", "/api/pull", 404)
            router_checks(backend.server_port)
        finally:
            backend.shutdown()
    if sys.argv[1:2] == ["--profile"]:
        with serve(Path(sys.argv[2]), *sys.argv[3:]) as port:
            print(local_checks(port))
    elif len(sys.argv) > 1:
        model = sys.argv[1]
        gemma = model == "gemma4:31b"
        config = ('[gemma4]\nweights="gemma4:31b"\ndevice="cuda"\ncontext=4096'
                  if gemma else "[ollama]\nupstream_ports=[11434]")
        with serve(config) as port:
            assert model in [entry["name"] for entry in call(port, route="/api/tags")["models"]]
            assert "decision" in call(port, {"model": model}, "/api/show")["capabilities"]
            start = time.perf_counter()
            selected = call(port, tool(model))
            print(f"First tool request {(time.perf_counter()-start)*1000:.2f}ms")
            assert selected["answers"]["tool"]["choice"] == "tool_0", selected
            answer = call(port, ticket(model))
            check(answer)
            print(answer)
            if gemma:
                gemma_checks(port, model)
            if len(sys.argv) > 2:
                benchmark(port, model, int(sys.argv[2]))
    print("System One transport and discovery passed")


if __name__ == "__main__":
    main()
