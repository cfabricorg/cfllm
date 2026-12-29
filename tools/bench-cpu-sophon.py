#!/usr/bin/env python3
"""CPU benchmark for Sophon-4B Q4_K_M: CFLLM CLI vs Ollama on the same GGUF.

Usage: python3 tools/bench-cpu-sophon.py [--repeat N] [--tokens N] [--long]

The model file is the pinned sophon:4b GGUF (see src/pull.c). Find it with
`./cfllm pull sophon:4b` (prints the cached path) or pass --model PATH.
Ollama must have a model created from the same file, e.g.:
  printf 'FROM %s\nPARAMETER temperature 0\nPARAMETER num_ctx 8192\n' "$model" > /tmp/Modelfile.sophon
  ollama create sophon4b-cmp -f /tmp/Modelfile.sophon
The default model name is sophon4b-cmp (--ollama-model to override).

Method: greedy (temperature 0), fixed token cap, 8192 context, one Ollama
warmup, then alternating CFLLM/Ollama measured runs. Medians are reported.
Oracle checks: the counting prompt must start with the exact sequence
below; the sky prompt must mention Rayleigh scattering.
"""
import argparse, json, re, resource, statistics, subprocess, sys, time, urllib.request
from pathlib import Path

root = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--model", help="path to Sophon-4B GGUF (default: largest build/models/*.gguf)")
ap.add_argument("--ollama-model", default="sophon4b-cmp")
ap.add_argument("--repeat", type=int, default=3)
ap.add_argument("--tokens", type=int, default=128)
ap.add_argument("--long", action="store_true", help="also run the 613-token prompt once per side")
args = ap.parse_args()

if args.model:
    model = Path(args.model)
else:
    cands = sorted((root / "build/models").glob("*.gguf"), key=lambda p: p.stat().st_size)
    if not cands:
        sys.exit("no GGUF under build/models; run ./cfllm pull sophon:4b first")
    model = cands[-1]
if not model.is_absolute():
    model = (root / model).resolve()

PROMPT = "Explain in simple terms why the sky is blue during the day and red at sunset."
COUNT_PROMPT = "List the integers from 1 to 50, separated by commas. No other words."
COUNT_EXPECT = "1,2,3,4,5,6,7,8,9,10,11,12,13,14"

def cfllm(n, prompt=PROMPT):
    t0 = time.perf_counter()
    p = subprocess.run(["./cfllm", "--cpu", "--no-think", "-n", str(n), "run", str(model), prompt],
                       cwd=root, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    out = p.stdout + p.stderr
    m = re.search(r"load ([\d.]+)s, first token ([\d.]+)s, prefill ([\d.]+) tok/s, decode ([\d.]+) tok/s \((\d+) tokens\)", out)
    if not m:
        raise RuntimeError(f"cfllm failed (rc={p.returncode}): {out[-400:]}")
    pm = re.search(r"CPU (\d+) prompt tokens", out)
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return {"wall_s": round(wall, 3), "prompt_tokens": int(pm.group(1)) if pm else None,
            "load_s": float(m.group(1)), "ttft_s": float(m.group(2)),
            "prefill_tok_s": float(m.group(3)), "decode_tok_s": float(m.group(4)),
            "tokens": int(m.group(5)), "peak_rss_mb": round(rss / 1024, 1),
            "text": out}

def ollama(n, prompt=PROMPT):
    body = json.dumps({"model": args.ollama_model, "prompt": prompt, "stream": False,
                       "options": {"temperature": 0, "num_ctx": 8192, "num_predict": n}}).encode()
    req = urllib.request.Request("http://127.0.0.1:11434/api/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1200) as r:
        d = json.load(r)
    wall = time.perf_counter() - t0
    pd = d.get("prompt_eval_duration") or 1
    ed = d.get("eval_duration") or 1
    return {"wall_s": round(wall, 3), "prompt_tokens": d.get("prompt_eval_count"),
            "load_s": round(d.get("load_duration", 0) / 1e9, 3),
            "ttft_s": round(pd / 1e9, 3),
            "prefill_tok_s": round(d.get("prompt_eval_count", 0) / (pd / 1e9), 2),
            "decode_tok_s": round(d.get("eval_count", 0) / (ed / 1e9), 2),
            "tokens": d.get("eval_count"), "text": d.get("response", "")}

def oracle():
    c = cfllm(32, COUNT_PROMPT)
    ok_count = COUNT_EXPECT in c["text"]
    s = cfllm(48)
    ok_sky = "Rayleigh" in s["text"]
    print(f"oracle counting={'OK' if ok_count else 'FAIL'} sky={'OK' if ok_sky else 'FAIL'}")
    return ok_count and ok_sky

print(f"model={model} bytes={model.stat().st_size}")
if not oracle():
    sys.exit("oracle failed; refusing to benchmark")
print("warmup ollama", {k: v for k, v in ollama(16).items() if k != "text"}, flush=True)
res = {"cfllm": [], "ollama": []}
for i in range(args.repeat):
    r = cfllm(args.tokens); print(f"cfllm {i}", {k: v for k, v in r.items() if k != "text"}, flush=True); res["cfllm"].append(r)
    r = ollama(args.tokens); print(f"ollama {i}", {k: v for k, v in r.items() if k != "text"}, flush=True); res["ollama"].append(r)
print("MEDIANS")
for k, v in res.items():
    med = {f: statistics.median([x[f] for x in v if isinstance(x.get(f), (int, float))])
           for f in v[0] if f != "text" and any(isinstance(x.get(f), (int, float)) for x in v)}
    print(k, med)
if args.long:
    lp = "The quick brown fox jumps over the lazy dog. " * 60
    print("long cfllm", {k: v for k, v in cfllm(16, lp).items() if k != "text"})
    print("long ollama", {k: v for k, v in ollama(16, lp).items() if k != "text"})
print(subprocess.run(["ollama", "ps"], capture_output=True, text=True).stdout)
