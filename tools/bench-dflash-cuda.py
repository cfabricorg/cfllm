#!/usr/bin/env python3
"""Measure warm, single-request DFlash2 CUDA throughput and check exact output."""
import argparse
from contextlib import contextmanager, ExitStack
import hashlib
from http.client import HTTPConnection
import json
import socket
import subprocess
import sys
import tempfile
import time

PROMPTS = {
    "fibonacci": "def fibonacci(n):",
    "max": "Write a C function that returns the larger of two integers.",
    "france": "The capital of France is",
    "poem": "Write a poem about the sea.",
    "planet": "What is the largest planet in our solar system?",
    "gcd": "def gcd(a, b):",
    "quicksort": "def quicksort(arr):",
    "main": "int main(int argc, char **argv) {",
    "arithmetic": "2 + 2 =",
    "translation": "Translate into Spanish: How far is the nearest train station?",
}


@contextmanager
def serve(binary, profile, flags):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [binary, "--cuda", "-j", "1", "-p", str(port), "--warmup", *flags, profile]
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(command, stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 180
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=.5):
                        break
                except OSError:
                    time.sleep(.1)
            else:
                log.seek(0)
                raise RuntimeError(f"server failed to start\n{log.read().decode(errors='replace')}")
            yield port
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        log.seek(0)
        used = b"DFlash2 blocks=" in log.read()
        if used != ("--dflash" in flags):
            raise RuntimeError(f"unexpected draft mode for {command}")


def request(port, prompt, limit):
    body = json.dumps(dict(model="qwen4", prompt=prompt, max_tokens=limit, temperature=0))
    conn = HTTPConnection("127.0.0.1", port, timeout=180)
    try:
        start = time.perf_counter()
        conn.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = response.read()
        elapsed = time.perf_counter() - start
        if response.status != 200:
            raise RuntimeError(data.decode(errors="replace"))
        result = json.loads(data)
        return result["usage"]["completion_tokens"], result["choices"][0]["text"], elapsed
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="etc/qwen4.toml")
    parser.add_argument("--baseline", help="also test an older cfllm binary with DFlash2")
    parser.add_argument("--baseline-vocab", type=int)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--prompt", action="append", help="replace the default suite, repeatable")
    parser.add_argument("-n", type=int, default=48)
    parser.add_argument("--tensor-cores", action="store_true")
    args = parser.parse_args()
    if args.repeat < 1 or args.n < 8 or (args.baseline_vocab and not args.baseline):
        parser.error("use positive repeats, at least eight tokens and --baseline with --baseline-vocab")
    prompts = {str(i): p for i, p in enumerate(args.prompt)} if args.prompt else PROMPTS
    common = ["--tensor-cores" if args.tensor_cores else "--no-tensor-cores"]
    modes = {"target": ("./cfllm", ["--no-dflash", "--no-mtp"])}
    if args.baseline:
        budget = ["--draft-vocab", str(args.baseline_vocab)] if args.baseline_vocab else []
        modes["previous"] = (args.baseline, ["--dflash", *budget])
    modes["dflash2"] = ("./cfllm", ["--dflash"])
    expected = {}
    totals = {name: [0, 0.] for name in modes}
    mismatch = False
    with ExitStack() as stack:
        ports = {name: stack.enter_context(serve(binary, args.model, common + flags))
                 for name, (binary, flags) in modes.items()}
        for run in range(args.repeat + 1):
            for case, prompt in prompts.items():
                for name in (reversed(ports) if run % 2 else ports):
                    count, output, seconds = request(ports[name], prompt, args.n)
                    digest = hashlib.sha256(output.encode()).hexdigest()
                    same = expected.setdefault(case, (count, digest)) == (count, digest)
                    mismatch |= not same
                    if run:
                        totals[name][0] += count
                        totals[name][1] += seconds
                    print(json.dumps(dict(case=case, mode=name, round=run, tokens=count,
                                          wall_s=round(seconds, 5), output_tps=round(count/seconds, 2),
                                          sha256=digest, matches_target=same)), flush=True)
    rates = {name: n / elapsed for name, (n, elapsed) in totals.items()}
    print(json.dumps(dict(warm_output_tps=rates, speedup=rates["dflash2"]/rates["target"],
                          matches_target=not mismatch)))
    return int(mismatch)


if __name__ == "__main__":
    sys.exit(main())
