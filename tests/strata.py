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
    profile = Path(tmp)/"test.toml"
    profile.write_text((root/"etc/inkling-sq15.toml").read_text().replace("[8102]", f"[{upstream.server_port}]"))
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
