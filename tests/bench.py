"""Offline checks for cold runs, concurrent HTTP clients and benchmark validation."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
from support import Handler, cli, mock, root, story_fixture


def bench(*args):
    return [json.loads(line) for line in cli("bench", *args).stdout.splitlines()]


with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    profile = folder/"test.toml"
    profile.write_text("[server]\nport=8181\nworkers=1\nmax_body_bytes=1048576\nidle_seconds=120\n" +
                       story_fixture(folder))
    cli("bench", profile, "x", ok=False)  # zero weights produce no tokens
    # Make the tied embeddings and final norm predict a fixed 'x' token.
    with (folder/"model.bin").open("r+b") as f:
        for index in (64*(ord("x")+3), 259968):
            f.seek(28+4*index)
            f.write(struct.pack("<f", 1.0))
    rows = bench("--compare-draft", "--warmup", "--repeat", "2", "-n", "3", profile, "x")
    assert [row["mode"] for row in rows[:-2]] == ["auto", "off", "off", "auto"]
    assert all(row["sha256"] == hashlib.sha256(b"xxxx\n").hexdigest() for row in rows[:-2])
    assert all(row["matching_output"] and row["tokens"] == 6 for row in rows[-2:])
    automatic = bench("--auto", "--cpu", "-n", "3", profile, "x")
    assert automatic[0]["sha256"] == rows[0]["sha256"]
    leading = cli("--auto", "bench", "--cpu", "-n", "3", profile, "x")
    assert json.loads(leading.stdout.splitlines()[0])["sha256"] == rows[0]["sha256"]
    cli("bench", "--require-draft", profile, "x", ok=False)


class Model(Handler):
    def reply(self, **body):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def do_GET(self):
        assert self.path == "/v1/models"
        self.reply(data=[dict(id="test")])

    def do_POST(self):
        req = json.loads(self.read())
        assert req["temperature"] == 0
        mode, n = req["model"], req["max_tokens"]
        if "prompt" in req:
            assert self.path == "/v1/completions"
            if mode == "concurrent":
                self.server.barrier.wait(timeout=3)
            choice = dict(text=req["prompt"])
        else:
            assert self.path == "/v1/chat/completions"
            if mode == "qwen4" and req.get("stream"):
                self.send_response(200)
                self.end_headers()
                event = dict(choices=[dict(delta=dict(content="x"))],
                             usage=dict(prompt_tokens=5, completion_tokens=n))
                self.wfile.write(f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode())
                return
            text = req["messages"][0]["content"].split("\n")[-1]
            message = dict(content=text if mode != "empty" else "")
            if "tools" in req and mode == "fake":
                message["content"] = 'weather{"city":"Paris"}'
            elif "tools" in req:
                fn = dict(name="weather", arguments='{ "city": "Paris" }')
                message = dict(tool_calls=[dict(id=str(self.client_address), function=fn)])
            elif n == 158:
                message["content"] = "1. Inspect" if mode != "wrong" else "wrong"
            elif mode == "change":
                message["content"] = str(self.client_address)
            choice = dict(message=message)
        details = dict(cached_tokens=int(mode == "replay"))
        timing = {}
        if mode == "timed":
            timing = dict(predicted_n=n, predicted_ms=1000*n/next(self.server.rates))
        self.reply(timings=timing, usage=dict(completion_tokens=None if mode == "missing" else n,
                              completion_tokens_details=details), choices=[choice])


with mock(Model) as a, mock(Model) as b:
    ports = [str(server.server_port) for server in (a, b)]
    # Each distinct chat prompt should see both server orders over two passes.
    output = subprocess.check_output([sys.executable, root/"tools/bench-qwen4-chat.py",
                                      *ports, "--workload", "distinct", "--rounds", "2"], text=True)
    order = [line.split("\t")[2] for line in output.splitlines()[1:] if not line.startswith("median")]
    assert order == (ports + ports[::-1])*6 + (ports[::-1] + ports)*6, order
    for server in (a, b):
        server.barrier = threading.Barrier(2)
    data = root/"tests/data"
    base = ("-p", ports[0])
    rows = bench(*base, "-p", ports[1], "--raw", "--cases", data/"bench-qwen4.jsonl",
                 "-j", "2", "--warmup", "--repeat", "2", "concurrent")
    assert [row["port"] for row in rows[:-2:12]] == [b.server_port, a.server_port, a.server_port, b.server_port]
    assert all(r["tokens"] == 1152 and r["aggregate_tok_s"] > 0 for r in rows[-2:])
    # Use server decode timings independently of the faster loopback transport.
    a.rates = iter([90, 28, 35, 32])
    rows = bench(*base, "--warmup", "--repeat", "3", "timed")
    assert rows[-1]["median_decode_tok_s"] == 32
    gemma = ("--cases", data/"bench-gemma4.jsonl")
    rows = bench(*base, *gemma, "--repeat", "2")
    assert rows[-1]["tokens"] == 540
    for args in [("empty",), ("replay",), ("missing",), ("--repeat", "2", "change"),
                 (*gemma, "wrong"), (*gemma, "fake"), (*gemma, "--raw"), ("--compare-draft",), base, ("-j", "0")]:
        cli("bench", *base, *args, ok=False)
    with tempfile.NamedTemporaryFile() as f:
        for line in (b'{}', b'{"prompt":"x","expect":42}', b'{"prompt":"x","limit":0}', b'???'):
            f.seek(0)
            f.write(line)
            f.truncate()
            f.flush()
            cli("bench", *base, "--cases", f.name, "test", ok=False)
