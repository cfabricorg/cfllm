"""Measure one Flash process per trial. Use a fresh systemd scope for cgroup peaks."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model", nargs="?", default="glm-4.7-flash")
parser.add_argument("--binary", default=str(root / "cfllm"))
parser.add_argument("--compare", help="Path to a second build with the same model shortcut")
parser.add_argument("--cpu", action="store_true")
parser.add_argument("--contexts", type=int, nargs="+", default=[1024, 4096, 8192])
parser.add_argument("--repeat", type=int, default=1)
parser.add_argument("--tokens", type=int, default=40)
parser.add_argument("--fill", action="store_true", help="Fill the requested context with GLM-4.7 chat input")
args = parser.parse_args()
if args.repeat < 1 or args.tokens < 2:
    parser.error("Use positive repetitions and at least two generated tokens")
question = "List the integers from 1 to 50, separated by commas. No other words."


def cgroup():
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            if line.startswith("0::/"):
                return Path("/sys/fs/cgroup") / line[4:]
    except OSError:
        pass
    return None


def measure(binary, context, prompt):
    cmd = [binary, "--cpu" if args.cpu else "--cuda", "--no-think", "-c", str(context),
           "-n", str(args.tokens), "run", args.model, prompt]
    # wait4 reports the peak for this child only, including mapped weights.
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        with subprocess.Popen(cmd, stdout=out, stderr=err) as proc:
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
            result = measure(binary, context, prompt)
            if expected is not None and result != expected:
                raise SystemExit("Greedy continuation or token count changed across trials")
            expected = result
