#!/usr/bin/env python3
"""Greedy output equivalence check between two CFLLM binaries.

Usage: python3 tools/check-greedy.py --baseline BIN --candidate BIN
                                       [--model NAME=PATH ...] [--length N ...]

Prefill changes (chunking, grouping, kernel swaps) must not move a single
greedy token. This runs a set of prompts at several lengths on every
model and compares the full generated text byte for byte. Any difference
is a failure, even when both answers look plausible: a faster engine
that answers differently is a regression, not a win.

The prompts are chosen to exercise different code paths:
  - short prompt: mostly single-position and small-tile paths
  - long prompt: the chunk prefill path and, for routed models, the
    grouped expert path (many positions spread over many experts)
  - counting prompt: the established correctness oracle
"""
import argparse, subprocess, sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]

MODELS = {
    "sophon": "e0ade5bb89b2715a135e09db63686bcfd5c9aeb1935c412246b5f1dc714d93fa.gguf",
    "qwen3coder": "7434494388e2130d301919ecc8317e30a58a2ae078fe2e4ff627f68f0d6db638.gguf",
    "gemma4": "1c1467ba6e7491f82efa35a0dc3b594f962ac5aec7e2c68e1e1fee234614b3b4.gguf",
}

PARA = (
    "The river carried silt from the mountains down to the plain, and the farmers along its banks learned "
    "to read the seasons by the colour of the water. In spring the snowmelt turned it pale and fast, "
    "while late summer left it low and clear between the stones. Their children grew up knowing every bend, "
    "the shallow ford below the mill, the deep pool where the herons stood at dusk. When the engineers came "
    "with their instruments and maps, the village elders told them stories instead of numbers, and the "
    "engineers wrote both down. ")

PROMPTS = [
    ("count", "List the integers from 1 to 50, separated by commas. No other words.", 32),
    ("code", "Write a Python function to compute the nth Fibonacci number iteratively. Code only.", 96),
    ("short", "What is the capital of France? Reply with one word.", 16),
    ("long7", PARA * 7, 24),
    ("long14", PARA * 14, 24),
]


def gen(binary, model, prompt, n):
    for extra in (["--no-think"], []):
        cmd = [str(binary), "--cpu"] + extra + ["-c", "8192", "-n", str(n), "run", str(model), prompt]
        p = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
        out = p.stdout + p.stderr
        if "require a Flash GGUF" in out and extra:
            continue
        break
    # Everything before the timing summary is model output.
    lines = [l for l in out.splitlines()
             if not l.startswith(("load ", "Qwen", "Sophon", "Gemma", "prompt (CPU)"))
             and "prompt tokens, estimated" not in l]
    return "\n".join(lines).strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", default=str(root / "cfllm"))
    ap.add_argument("--candidate", default=str(root / "cfllm"))
    ap.add_argument("--model", action="append", default=[])
    args = ap.parse_args()
    baseline, candidate = Path(args.baseline).resolve(), Path(args.candidate).resolve()
    if not baseline.is_file() or not candidate.is_file():
        sys.exit("baseline/candidate binary not found")

    wanted = {}
    for spec in args.model:
        name, _, path = spec.partition("=")
        wanted[name] = Path(path)
    if not wanted:
        for name, fn in MODELS.items():
            p = root / "build/models" / fn
            if p.is_file():
                wanted[name] = p

    bad = 0
    for name, model in sorted(wanted.items()):
        if not model.is_file():
            print(f"{name:11s} MISSING {model}")
            bad += 1
            continue
        for pname, prompt, n in PROMPTS:
            a = gen(baseline, model, prompt, n)
            b = gen(candidate, model, prompt, n)
            if a == b:
                print(f"{name:11s} {pname:7s} ok   ({len(b):4d} chars)")
            else:
                bad += 1
                print(f"{name:11s} {pname:7s} DIFFERENT")
                print(f"    baseline : {a[:200]!r}")
                print(f"    candidate: {b[:200]!r}")
    print("\nALL IDENTICAL" if not bad else f"\n{bad} MISMATCH(ES)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
