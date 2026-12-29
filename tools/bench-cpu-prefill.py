#!/usr/bin/env python3
"""CPU prefill benchmark: compare two CFLLM binaries on the same GGUF files.

Usage: python3 tools/bench-cpu-prefill.py [--baseline BIN] [--candidate BIN]
                                           [--repeat N] [--model NAME ...]

The point of this harness is the *gate*: a kernel change is only worth
keeping if it beats the baseline end to end, on a real prompt, in the
same session. It therefore alternates baseline/candidate runs so slow
drift in page cache and CPU frequency hits both sides equally, and
reports medians rather than bests.

Each run is `./cfllm --cpu --no-think -c 8192 -n 1 run MODEL PROMPT`, so
the reported "prefill tok/s" is exactly prompt tokens over time to first
token. The generated token is discarded: this measures ingestion only.

Models are looked up under build/models by their pinned sha256 file name
(the same names `cfllm pull SHORTCUT` prints). Override with --model
NAME=PATH, where NAME is one of sophon, qwen3coder, gemma4.

Correctness is checked separately and is not optional: use --oracle to
compare greedy output of the counting prompt between the two binaries.
A faster binary that answers differently is a regression.
"""
import argparse, os, re, statistics, subprocess, sys, time
from pathlib import Path

root = Path(__file__).resolve().parents[1]

# sha256 file names of the pinned GGUFs, as cached by `cfllm pull`.
MODELS = {
    "sophon": "e0ade5bb89b2715a135e09db63686bcfd5c9aeb1935c412246b5f1dc714d93fa.gguf",
    "qwen3coder": "7434494388e2130d301919ecc8317e30a58a2ae078fe2e4ff627f68f0d6db638.gguf",
    "gemma4": "1c1467ba6e7491f82efa35a0dc3b594f962ac5aec7e2c68e1e1fee234614b3b4.gguf",
}

PROMPT_1K = (
    "The river carried silt from the mountains down to the plain, and the farmers along its banks learned "
    "to read the seasons by the colour of the water. In spring the snowmelt turned it pale and fast, "
    "while late summer left it low and clear between the stones. Their children grew up knowing every bend, "
    "the shallow ford below the mill, the deep pool where the herons stood at dusk. When the engineers came "
    "with their instruments and maps, the village elders told them stories instead of numbers, and the "
    "engineers wrote both down. ")
COUNT_PROMPT = "List the integers from 1 to 50, separated by commas. No other words."
COUNT_EXPECT = "1,2,3,4,5,6,7,8,9,10,11,12,13,14"


def run(binary, model, prompt, tokens=1):
    # --no-think only exists for Flash GGUFs; other decoders reject it.
    # Try the flag, then retry without it when the binary says so.
    for extra in (["--no-think"], []):
        cmd = [str(binary), "--cpu"] + extra + ["-c", "8192", "-n", str(tokens),
                                                "run", str(model), prompt]
        t0 = time.perf_counter()
        p = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
        wall = time.perf_counter() - t0
        out = p.stdout + p.stderr
        if "require a Flash GGUF" in out and extra:
            continue
        break
    m = re.search(r"load ([\d.]+)s, first token ([\d.]+)s, prefill ([\d.]+) tok/s, decode ([\d.]+) tok/s \((\d+) tokens\)", out)
    pm = re.search(r"(\d+) prompt tokens", out)
    prompt_tokens = int(pm.group(1)) if pm else None
    if m:
        load_s, ttft_s, prefill = float(m.group(1)), float(m.group(2)), float(m.group(3))
    else:
        # Gemma4's timer includes prompt processing and has no separate
        # prefill field. With -n 1 the elapsed time is essentially the
        # prompt pass, so derive prefill from it.
        g = re.search(r"including prompt: (\d+) generated tokens in ([\d.]+) s \(([\d.]+) tok/s\)", out)
        if not g or not prompt_tokens:
            raise RuntimeError(f"{binary.name} failed (rc={p.returncode}): {out[-500:]}")
        load_s, ttft_s = 0.0, float(g.group(2))
        prefill = prompt_tokens / float(g.group(2))
    return {
        "wall_s": round(wall, 3),
        "prompt_tokens": prompt_tokens,
        "load_s": load_s,
        "ttft_s": ttft_s,
        "prefill_tok_s": prefill,
        "text": out,
    }


def oracle(binary, model):
    """Greedy counting prompt; returns True when the exact sequence is produced."""
    r = run(binary, model, COUNT_PROMPT, 32)
    ok = COUNT_EXPECT in r["text"]
    return ok, r["text"].strip().splitlines()[-1][:80]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", default=str(root / "cfllm"))
    ap.add_argument("--candidate", default=str(root / "cfllm"))
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--model", action="append", default=[],
                    help="NAME=PATH, repeatable; default: every model present")
    ap.add_argument("--length", type=int, default=7,
                    help="prompt repeats of the paragraph (1=~120 tokens, 7=~770, 14=~1520)")
    ap.add_argument("--oracle", action="store_true",
                    help="also verify greedy output matches between binaries")
    args = ap.parse_args()

    prompt = (PROMPT_1K * args.length).strip()
    baseline, candidate = Path(args.baseline).resolve(), Path(args.candidate).resolve()
    if not baseline.is_file() or not candidate.is_file():
        sys.exit("baseline/candidate binary not found; build them first")

    wanted = {}
    for spec in args.model:
        name, _, path = spec.partition("=")
        wanted[name] = Path(path)
    if not wanted:
        for name, fn in MODELS.items():
            p = root / "build/models" / fn
            if p.is_file():
                wanted[name] = p
    if not wanted:
        sys.exit("no GGUF found under build/models; pass --model NAME=PATH")

    print(f"prompt: {args.length}x paragraph, baseline={baseline.name} candidate={candidate.name}")
    print(f"repeat: {args.repeat} alternating per model\n")
    header = f"{'model':11s} {'prompt':>7s} {'base tok/s':>11s} {'cand tok/s':>11s} {'speedup':>8s} {'base ttft':>9s} {'cand ttft':>9s}"
    print(header)
    print("-" * len(header))

    results = {}
    for name, model in sorted(wanted.items()):
        if not model.is_file():
            print(f"{name:11s} MISSING {model}")
            continue
        base_runs, cand_runs = [], []
        for i in range(args.repeat):
            # Alternate order so neither side systematically gets the
            # warm page cache or the boost clock.
            if i % 2 == 0:
                base_runs.append(run(baseline, model, prompt))
                cand_runs.append(run(candidate, model, prompt))
            else:
                cand_runs.append(run(candidate, model, prompt))
                base_runs.append(run(baseline, model, prompt))
        b = statistics.median(r["prefill_tok_s"] for r in base_runs)
        c = statistics.median(r["prefill_tok_s"] for r in cand_runs)
        bt = statistics.median(r["ttft_s"] for r in base_runs)
        ct = statistics.median(r["ttft_s"] for r in cand_runs)
        ntok = base_runs[0]["prompt_tokens"]
        results[name] = (b, c, ntok)
        print(f"{name:11s} {ntok:7d} {b:11.2f} {c:11.2f} {c / b:7.2f}x {bt:9.2f} {ct:9.2f}")

    if args.oracle:
        print("\noracle (greedy counting prompt must be identical and correct):")
        for name, model in sorted(wanted.items()):
            if not model.is_file():
                continue
            ok_b, txt_b = oracle(baseline, model)
            ok_c, txt_c = oracle(candidate, model)
            same = "same" if txt_b == txt_c else "DIFFERENT"
            print(f"  {name:11s} baseline={'ok' if ok_b else 'BAD':4s} candidate={'ok' if ok_c else 'BAD':4s} {same}")
            if txt_b != txt_c:
                print(f"    baseline : {txt_b}")
                print(f"    candidate: {txt_c}")

    print("\nmedian prefill tok/s, higher is better; speedup = candidate/baseline")


if __name__ == "__main__":
    main()
