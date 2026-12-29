"""Offline end-to-end checks for the native masked denoiser."""
import http.client
import json
from pathlib import Path
import re
import socket
import subprocess
import tempfile
import time


def run(*args, fail=False):
    p = subprocess.run(["./cfllm", "diffusion", *map(str, args)], capture_output=True,
                       text=True, stdin=subprocess.DEVNULL, timeout=30)
    assert (p.returncode > 0 if fail else p.returncode == 0), (args, p)
    return p


def serve(model):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    proc = subprocess.Popen(["./cfllm", "diffusion", "serve", model, "-p", str(port),
                             "-n", "5", "--steps", "4", "-q"])

    def request(path, data=None, status=200):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            if data is None:
                c.request("GET", path)
            else:
                c.request("POST", path, json.dumps({"model": "diffusion", **data}))
            r = c.getresponse()
            body = r.read().decode()
            assert r.status == status, (r.status, body)
            if r.getheader("Content-Type") == "text/event-stream":
                lines = [s[6:] for s in body.splitlines() if s.startswith("data: ")]
                assert lines.pop() == "[DONE]"
                return list(map(json.loads, lines))
            return json.loads(body)
        finally:
            c.close()

    try:
        for _ in range(100):
            assert proc.poll() is None
            try:
                assert request("/health")["gateway"] == "ready"
                break
            except ConnectionRefusedError:
                time.sleep(.02)
        assert request("/v1/models")["data"][0]["id"] == "diffusion"
        path = "/v1/completions"
        r = request(path, {"prompt": "xt", "suffix": "y"})
        assert r["choices"][0]["text"] == "xxxxx"
        assert r["usage"]["prompt_tokens"] == 3 and r["usage"]["completion_tokens"] == 5
        request(path, {"prompt": "x", "max_tokens": 256}, 400)
        request(path, {"prompt": "x", "temperature": -1}, 400)
        for option in ({"steps": 0}, {"threshold": 1.1}, {"n": 2}):
            request(path, {"prompt": "x", **option}, 400)
        r = request(path, {"prompt": "x", "steps": 2, "threshold": .5})
        assert r["choices"][0]["text"] == "xxxxx"
        request(path, {"prompt": "", "model": "absent"}, 404)
        request(path, {"prompt": "x", "max_completion_tokens": 2.5}, 400)
        events = request("/v1/chat/completions", {
            "messages": [{"role": "user", "content": "x"}],
            "max_tokens": 7, "stream": True, "stream_options": {"include_usage": True}})
        parts = [c for e in events for c in e["choices"]]
        assert "".join(c["delta"].get("content", "") for c in parts) == "xxxxxxx"
        assert parts[-1]["finish_reason"] == "length"
        assert events[-1]["usage"]["completion_tokens"] == 7
    finally:
        proc.terminate()
        proc.wait(timeout=5)


with tempfile.TemporaryDirectory() as root:
    base = Path(root)
    text, model = base / "train.txt", base / "tiny.safetensors"
    chat, adapter = base / "chat.jsonl", base / "out.adapter"
    text.write_text("x" * 512)
    opts = ["--dim", 32, "--layers", 1, "--batch", 4, "--steps", 60, "-n", 8]
    p = run("train", text, model, *opts, "--eval", text)
    before, after = map(float, re.findall(r"eval_loss=([\d.]+)", p.stderr))
    assert 4 < before < 5 and 0 < after < 1.5
    copy = base / "copy"
    run("train", text, copy, *opts)
    assert model.read_bytes() == copy.read_bytes()
    run("train", text, model, *opts, fail=True)
    assert model.read_bytes() == copy.read_bytes()
    p = run("run", model, "x", "-n", 5, "--steps", 4, "--repeat", 2)
    assert p.stdout == "xxxxx\n" and p.stderr.count("generated=5 passes=4 ") == 2
    # The console keeps completed pairs, honors an initial message and
    # resets history on /clear and /system. Tiny models continue raw prose.
    p = subprocess.run(["./cfllm", "-q", "chat", "--json", "--timings", "--system", "s",
                        "-n", "3", "--steps", "2", "diffusion", model, "a"],
                       input="b\n/clear\na\n/system\na\n/bye\nignored\n",
                       capture_output=True, text=True, timeout=15, check=True)
    turns = list(map(json.loads, p.stdout.splitlines()))
    assert [t["content"] for t in turns] == ["xxx"] * 4
    assert [t["timings"]["prompt_n"] for t in turns] == [3, 8, 3, 1]
    assert all(t["timings"]["generated"] == 3 for t in turns)
    assert run("chat", model, "x", "-n", 3, "-q").stdout == "xxx\n"
    run("chat", model, "x", "extra", fail=True)
    run("chat", model, "--system", "x", "--system", "y", fail=True)
    p = run("run", model, "", "-n", 9, "--steps", 20, "--block-size", 4, "--threshold", .01)
    assert "generated=9 passes=3 " in p.stderr
    assert run("infill", model, "xy<mask>z", "-n", 7).stdout == "xxxxxxx\n"
    for args in (["infill", model, "xy<mask>z"], ["run", "diffusion", model, "x"]):
        assert subprocess.check_output(["./cfllm", *args, "-q", "-n", "7"]) == b"xxxxxxx\n"
    opts = ["run", model, "x", "--temperature", 1, "--seed", 82, "-n", 21]
    assert run(*opts).stdout == run(*opts).stdout
    for invalid in ("hole", "<mask><mask>", "x" * 250 + "<mask>", "x<mask>" + "x" * 250):
        run("infill", model, invalid, fail=True)
    run("run", model, "€", fail=True)
    run("run", model, "x", "--steps", 0, fail=True)
    run("run", model, "x", "--cuda", "--cpu", fail=True)
    assert run("run", model, "x", "--auto", "-n", 4).stdout == "xxxx\n"
    run("run", model, "x", "--temperature", "nan", fail=True)
    run("run", model, "x", "--block-size", 257, fail=True)
    copy.write_bytes(model.read_bytes()[:-1])
    run("run", copy, "x", fail=True)
    chat.write_text(json.dumps({"messages": [{"role": "user", "content": "A"},
                                             {"role": "assistant", "content": "xx"}]}) + "\n")
    run("tune", model, chat, adapter, "--epochs", 3)
    assert "masked=2 " in run("eval", model, chat, "--adapter", adapter).stderr
    run("run", model, "x", "--adapter", adapter, "-n", 3)
    adapter.write_bytes(adapter.read_bytes()[:-4])
    run("eval", model, chat, "--adapter", adapter, fail=True)
    # Exercise multiple heads, a partial token tile, uneven row bands and
    # both parallel gradient reductions. Thread counts preserve every bit.
    text.write_text("Test the derivative with an uneven window. " * 3)
    parallel = ["--dim", 128, "--layers", 2, "--batch", 2, "--steps", 2, "-n", 13]
    for threads in (1, 3):
        run("train", text, base / str(threads), *parallel, "--threads", threads)
    assert (base / "1").read_bytes() == (base / "3").read_bytes()
    profile = base / "train.toml"
    settings = Path("etc/diffusion-10m.toml").read_text().replace("../build/", "")
    profile.write_text(settings)
    subprocess.run(["./cfllm", "train", "diffusion", profile, text, "--steps", "2",
                    "--layers", "1", "--dim", "32", "--batch", "2", "-n", "13"],
                   timeout=15, check=True, capture_output=True)
    run("run", base / "diffusion-10m.safetensors", "x", "-n", "2")
    profile.write_text(settings + "typo = 1\n")
    run("train", profile, text, fail=True)
    serve(model)
    # Exercise the benchmark parser offline, including warmup exclusion,
    # separate answer text, and a prompt which looks like an option.
    stub = base / "cfllm"
    stub.write_text("""#!/bin/sh
echo answer
echo 'BD3LM CUDA-packed block=32 device_bytes=1234 load_ms=5' >&2
for elapsed in 900 10 30; do
    echo "diffusion sample=1 prompt=3 generated=4 passes=2 first_ms=2 elapsed_ms=$elapsed" >&2
done
""")
    stub.chmod(0o755)
    bench = Path("tools/bench-diffusion.py").resolve()
    records = subprocess.check_output(["python3", bench, "--prompt=--flag", "--repeat", "2",
                                       "--causal", "ar"], cwd=base, text=True)
    records = list(map(json.loads, records.splitlines()))
    assert [r["model"] for r in records] == ["causal", "mdlm", "block", "block-q4"]
    for row in records:
        assert row["median_ms"] == 20 and row["tokens_per_second"] == 200
        assert row["output"] == "answer" and row["joules_per_token"] is None
print("Diffusion training, sampling, adapters and HTTP passed")
