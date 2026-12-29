"""Loopback System One transport tests. Pass a model ID to exercise real Ollama."""
import contextlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time


@contextlib.contextmanager
def serve(config):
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
        proc = subprocess.Popen(["./cfllm", "-q", path])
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


def check(answer):
    fields = answer["answers"]
    assert list(fields) == ["department", "refund", "sentiment"]
    assert fields["department"]["choice"] == "billing" and fields["refund"]["noul"] > .5, fields
    for name in ("department", "sentiment"):
        a = fields[name]
        assert 0 <= a["confidence"] <= 1
        assert abs(sum(a["probabilities"].values()) - 1) < 1e-5
    score = fields["sentiment"]
    assert score["legend"]["2"] == "happy"
    assert abs(sum(int(i)*p for i, p in score["probabilities"].items()) - score["score"]) < 1e-5
    assert answer["usage"]["input_tokens"] > 0 and answer["usage"]["output_tokens"] >= 0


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
        self.wfile.write(json.dumps({"path": self.path, "data": data.decode()}).encode())


def main():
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
                call(port, {}, "/api/pull", 404)
        finally:
            backend.shutdown()
    if len(sys.argv) > 1:
        model = sys.argv[1]
        with serve("[ollama]\nupstream_ports=[11434]") as port:
            assert model in [entry["name"] for entry in call(port, route="/api/tags")["models"]]
            assert "decision" in call(port, {"model": model}, "/api/show")["capabilities"]
            answer = call(port, ticket(model))
            check(answer)
            print(answer)
    print("System One transport and discovery passed")


if __name__ == "__main__":
    main()
