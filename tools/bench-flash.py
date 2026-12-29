"""Benchmark Flash CLI launches or a running local Flash server with prefix reuse."""
import argparse
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model", nargs="?", default="glm-4.7-flash")
parser.add_argument("--binary")
parser.add_argument("--server-port", type=int, help="Reuse a running GLM Flash server on localhost")
parser.add_argument("--compare", help="Path to a second build with the same model shortcut")
parser.add_argument("--cpu", action="store_true")
parser.add_argument("--contexts", type=int, nargs="+", default=[1024, 4096, 8192])
parser.add_argument("--repeat", type=int, default=1)
parser.add_argument("--tokens", type=int, default=40)
parser.add_argument("--private-weights", action="store_true",
                    help="Charge a private in-memory copy of a local GGUF to this Linux cgroup")
parser.add_argument("--fill", action="store_true", help="Fill the requested context with GLM-4.7 chat input")
args = parser.parse_args()
if args.repeat < 1 or args.tokens < 1:
    parser.error("Use positive repetitions and token counts")
if args.tokens == 1 and args.server_port is None:
    parser.error("Use --server-port for one-token latency or at least two tokens for CLI decode")
if args.server_port is not None:
    if not 1 <= args.server_port <= 65535:
        parser.error("Invalid port")
    if args.binary or args.compare or args.cpu or args.private_weights or args.model != "glm-4.7-flash":
        parser.error("The server selects its own executable, backend and model")
    if not args.fill:
        parser.error("Use --fill to set the prompt length on the running server")
args.binary = args.binary or str(root / "cfllm")
question = "List the integers from 1 to 50, separated by commas. No other words."


def cgroup():
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            if line.startswith("0::/"):
                return Path("/sys/fs/cgroup") / line[4:]
    except OSError:
        pass
    return None


def private_copy():
    if not hasattr(os, "memfd_create") or not Path(args.model).is_file():
        parser.error("--private-weights requires Linux and a local model path")
    # Keep the copy alive across trials and release it on process exit.
    # This additional copy is only for measuring cold cgroup accounting.
    with open(args.model, "rb") as src:
        dst = os.fdopen(os.memfd_create("flash-weights"), "w+b")
        shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
        dst.seek(0)
        return dst


private = private_copy() if args.private_weights else None


def measure_server(context, prompt):
    body = dict(model="flash", max_tokens=args.tokens, temperature=0, enable_thinking=False,
                messages=[dict(role="user", content=prompt)])
    conn = http.client.HTTPConnection("127.0.0.1", args.server_port, timeout=1800)
    start = time.monotonic()
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = response.read()
        if response.status != 200:
            raise SystemExit(f"HTTP {response.status} {data[:512]!r}")
    finally:
        conn.close()
    elapsed = time.monotonic() - start
    result = json.loads(data)
    usage, timing = result["usage"], result["timings"]
    total, tokens = usage["prompt_tokens"], usage["completion_tokens"]
    if total + args.tokens != context:
        raise SystemExit("Unexpected GLM prompt length for --fill")
    record = dict(port=args.server_port, context=context, prompt=total, cached=total - timing["prompt_n"],
                  prompt_ms=timing["prompt_ms"], tokens=tokens, decode=timing["predicted_per_second"],
                  decode_tokens=timing["predicted_n"], elapsed_ms=round(elapsed * 1000, 3),
                  elapsed_s=round(elapsed, 4))
    print(json.dumps(record), flush=True)
    return result["choices"][0]["message"]["content"], tokens


def measure(binary, context, prompt):
    cmd = [binary, "--cpu" if args.cpu else "--cuda", "--no-think", "-c", str(context),
           "-n", str(args.tokens), "run", args.model, prompt]
    fds = ()
    if private:
        fds = (private.fileno(),)
        cmd[-2] = f"/proc/self/fd/{private.fileno()}"
    # wait4 reports the peak for this child only, including mapped weights.
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        with subprocess.Popen(cmd, stdout=out, stderr=err, pass_fds=fds) as proc:
            _, status, usage = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
        out.seek(0)
        err.seek(0)
        answer, log = out.read(), err.read().decode()
    numbers = re.search(r"(\d+) prompt tokens, estimated (\d+) bytes", log)
    timing = re.search(r"load ([\d.]+)s, first token ([\d.]+)s, prefill ([\d.]+) tok/s, "
                       r"decode ([\d.]+) tok/s \((\d+) tokens\)", log)
    if proc.returncode or not timing or not numbers:
        raise SystemExit(log or f"{binary} exited with {proc.returncode}")
    record = dict(binary=binary, context=context, prompt=int(numbers[1]), estimate=int(numbers[2]),
                  load_s=float(timing[1]), first_s=float(timing[2]), prefill=float(timing[3]),
                  decode=float(timing[4]), tokens=int(timing[5]), maxrss_kib=usage.ru_maxrss,
                  major_faults=usage.ru_majflt)
    if private:
        record["private_weights"] = os.fstat(private.fileno()).st_size
    group = cgroup()
    if group:
        for name in ("memory.max", "memory.peak", "memory.swap.peak", "memory.swap.max"):
            try:
                record[name] = (group / name).read_text().strip()
            except OSError:
                pass
    print(json.dumps(record), flush=True)
    if args.fill and record["prompt"] + args.tokens != context:
        raise SystemExit("Unexpected GLM prompt length for --fill")
    return answer, record["tokens"]


for context in args.contexts:
    if context > 1048576 or context < args.tokens + 23:
        parser.error("Invalid context for this prompt and completion")
    prompt = (" x" * (context - args.tokens - 23) if args.fill else "") + question
    expected = None
    for i in range(args.repeat):
        programs = [args.binary, args.compare] if args.compare else [args.binary]
        for binary in programs[::-1] if i % 2 else programs:
            result = measure_server(context, prompt) if args.server_port else measure(binary, context, prompt)
            if expected is not None and result != expected:
                raise SystemExit("Greedy continuation or token count changed across trials")
            expected = result
