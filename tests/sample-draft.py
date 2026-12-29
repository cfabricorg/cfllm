"""Opt-in seeded HTTP parity check for a local model that supports sampled lookup."""
import argparse
import http.client
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import tempfile
import time

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("profile", type=Path)
parser.add_argument("--binary", type=Path, default=root / "cfllm")
args = parser.parse_args()


def request(port, path, body=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        connection.request("POST" if body else "GET", "/v1/" + path,
                           json.dumps(body) if body else None)
        response = connection.getresponse()
        data = response.read()
        assert response.status == 200, (response.status, data)
        return json.loads(data)
    finally:
        connection.close()


def run(disabled):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, CFLLM_DRAFT_TRACE="1", CFLLM_NO_DRAFT=str(int(disabled)))
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen([args.binary.resolve(), "-p", str(port), "-j", "1",
                                 args.profile.resolve()], env=env, stderr=log)
        try:
            for _ in range(6000):
                if proc.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(log.read().decode(errors="replace"))
                try:
                    model = request(port, "models")["data"][0]["id"]
                    break
                except ConnectionRefusedError:
                    time.sleep(.05)
            else:
                raise TimeoutError("Model did not start")
            prompt = "List the integers from 1 to 50, separated by commas. No other words."
            answers = []
            for limit, seed in [(40, 6), (23, 19)]:
                body = dict(model=model, messages=[dict(role="user", content=prompt)],
                            enable_thinking=False, temperature=1.15, top_p=.97,
                            top_k=64, seed=seed, max_tokens=limit)
                reply = request(port, "chat/completions", body)
                answers.append((reply["choices"], reply["usage"]["completion_tokens"]))
        finally:
            proc.terminate()
            proc.wait(timeout=30)
        log.seek(0)
        trace = re.findall(rb"proposed=(\d+) matched=(\d+)", log.read())
        proposed = sum(int(p) for p, _ in trace)
        assert bool(proposed) != disabled, (disabled, trace)
        print(model, "disabled" if disabled else "automatic", "proposals", proposed,
              "matched", sum(int(m) for _, m in trace), flush=True)
        return answers


baseline = run(True)
automatic = run(False)
assert baseline == automatic, (baseline, automatic)
print("Seeded completions and token counts match")
