#!/usr/bin/env python3
"""Compare the same greedy CUDA target, including byte parity and draft costs."""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("prompt", nargs="?", default="The capital of France is")
parser.add_argument("--model", default="etc/qwen4.toml")
parser.add_argument("--adapter", default="overtone")
parser.add_argument("-n", type=int, default=64)
parser.add_argument("--repeat", type=int, default=1)
parser.add_argument("--tensor-cores", action="store_true")
parser.add_argument("--all-experts", action="store_true")
args = parser.parse_args()
if args.n < 8 or args.repeat < 1:
    parser.error("use at least eight tokens and one repetition")
opts = ["--cuda", "-n", str(args.n)]
if args.tensor_cores:
    opts.append("--tensor-cores")
if args.all_experts:
    opts.append("--no-expert-mass")
modes = {"target": ["--no-dflash", "--no-mtp"], "dflash2": ["--dflash"]}
for width in (4, 8):
    modes[f"overtone-{width}"] = ["--diffusion", args.adapter, "--block-size", str(width)]

reference = None
mismatch = False
for repeat in range(args.repeat):
    for name in (reversed(modes) if repeat % 2 else modes):
        cmd = ["./cfllm", *opts, *modes[name], "run", args.model, args.prompt]
        start = time.monotonic()
        result = subprocess.run(cmd, capture_output=True)
        wall = time.monotonic() - start
        log = result.stderr.decode(errors="replace")
        rate = re.search(r"decode ([0-9.]+) tok/s, output [0-9.]+ tok/s \((\d+)\)", log)
        draft = re.search(r"(?:OVERTONE|DFlash2) blocks=.*", log)
        if result.returncode or not rate or (name != "target" and not draft):
            sys.exit(f"{name} did not run the requested decoder\n{log}")
        if reference is None:
            reference = result.stdout
        mismatch |= result.stdout != reference
        report = dict(mode=name, repeat=repeat, decode_tps=float(rate[1]), tokens=int(rate[2]),
                      wall_s=round(wall, 3), matches_target=result.stdout == reference,
                      sha256=hashlib.sha256(result.stdout).hexdigest())
        if draft:
            for field, value in re.findall(r"(\w+)=([0-9.]+)", draft[0]):
                report[field + "_ms" if "." in value else field] = float(value) if "." in value else int(value)
        print(json.dumps(report), flush=True)
sys.exit(int(mismatch))
