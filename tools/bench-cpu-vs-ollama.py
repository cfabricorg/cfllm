#!/usr/bin/env python3
"""CFLLM vs Ollama prefill on identical GGUF files, at several prompt lengths.

Usage: python3 tools/bench-cpu-vs-ollama.py [--repeat N] [--lengths 7,14]

Each Ollama model must already have been created from the same GGUF file
CFLLM loads (see doc/flash.md). The two engines are alternated within one
session so drift in page cache and CPU frequency hits both sides equally,
and medians are reported. Ollama warms up once per model because its
first request includes the weight load.

This measures prompt ingestion only: num_predict is 1 and CFLLM runs with
-n 1, so the reported rate is prompt tokens over time to first token.
"""
import argparse, json, re, statistics, subprocess, sys, time, urllib.request
from pathlib import Path

root = Path(__file__).resolve().parents[1]

MODELS = {
    "sophon": ("e0ade5bb89b2715a135e09db63686bcfd5c9aeb1935c412246b5f1dc714d93fa.gguf", "sophon4b-cmp"),
    "qwen3coder": ("7434494388e2130d301919ecc8317e30a58a2ae078fe2e4ff627f68f0d6db638.gguf", "qwen3coder-cmp"),
    "gemma4": ("1c1467ba6e7491f82efa35a0dc3b594f962ac5aec7e2c68e1e1fee234614b3b4.gguf", "gemma4-cmp"),
}

PARA = (
    "The river carried silt from the mountains down to the plain, and the farmers along its banks learned "
    "to read the seasons by the colour of the water. In spring the snowmelt turned it pale and fast, "
    "while late summer left it low and clear between the stones. Their children grew up knowing every bend, "
    "the shallow ford below the mill, the deep pool where the herons stood at dusk. When the engineers came "
    "with their instruments and maps, the village elders told them stories instead of numbers, and the "
    "engineers wrote both down. ")


def cfllm(model, prompt):
    for extra in (["--no-think"], []):
        cmd = [str(root / "cfllm"), "--cpu"] + extra + ["-c", "8192", "-n", "1", "run", str(model), prompt]
        p = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
        out = p.stdout + p.stderr
        if "require a Flash GGUF" in out and extra:
            continue
        break
    m = re.search(r"load ([\d.]+)s, first token ([\d.]+)s, prefill ([\d.]+) tok/s", out)
    pm = re.search(r"(\d+) prompt tokens", out)
    if m:
        return {"tok_s": float(m.group(3)), "prompt_tokens": int(pm.group(1)) if pm else None,
                "ttft": float(m.group(2))}
    g = re.search(r"including prompt: 1 generated tokens in ([\d.]+) s", out)
    if not g or not pm:
        raise RuntimeError(f"cfllm failed: {out[-400:]}")
    return {"tok_s": int(pm.group(1)) / float(g.group(1)), "prompt_tokens": int(pm.group(1)),
            "ttft": float(g.group(1))}


def ollama(name, prompt):
    body = json.dumps({"model": name, "prompt": prompt, "stream": False,
                       "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 1}}).encode()
    req = urllib.request.Request("http://127.0.0.1:11434/api/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.load(r)
    pd = d.get("prompt_eval_duration") or 1
    return {"tok_s": d.get("prompt_eval_count", 0) / (pd / 1e9),
            "prompt_tokens": d.get("prompt_eval_count"), "load_s": d.get("load_duration", 0) / 1e9}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--lengths", default="7,14", help="paragraph repeats, comma separated")
    ap.add_argument("--model", action="append", default=[], help="NAME=GGUF,OLLAMANAME")
    args = ap.parse_args()

    wanted = {}
    for spec in args.model:
        name, _, rest = spec.partition("=")
        gguf, _, oname = rest.partition(",")
        wanted[name] = (gguf, oname)
    if not wanted:
        for name, (fn, oname) in MODELS.items():
            p = root / "build/models" / fn
            if p.is_file():
                wanted[name] = (str(p), oname)

    lengths = [int(x) for x in args.lengths.split(",")]
    print(f"{'model':11s} {'tokens':>7s} {'cfllm tok/s':>12s} {'ollama tok/s':>13s} {'cfllm/ollama':>13s}")
    print("-" * 62)
    for length in lengths:
        prompt = (PARA * length).strip()
        print(f"-- prompt {length}x paragraph")
        for name, (gguf, oname) in sorted(wanted.items()):
            if not Path(gguf).is_file():
                print(f"{name:11s} MISSING {gguf}")
                continue
            try:
                ollama(oname, prompt)  # warm up the weight load
            except Exception as e:
                print(f"{name:11s} ollama unavailable: {e}")
                continue
            c_runs, o_runs = [], []
            for i in range(args.repeat):
                if i % 2 == 0:
                    c_runs.append(cfllm(gguf, prompt))
                    o_runs.append(ollama(oname, prompt))
                else:
                    o_runs.append(ollama(oname, prompt))
                    c_runs.append(cfllm(gguf, prompt))
            c = statistics.median(r["tok_s"] for r in c_runs)
            o = statistics.median(r["tok_s"] for r in o_runs)
            ntok = c_runs[0]["prompt_tokens"]
            print(f"{name:11s} {ntok:7d} {c:12.2f} {o:13.2f} {c / o:12.2f}x")
        subprocess.run(["ollama", "stop", oname], capture_output=True)
    print("\nprefill tok/s, higher is better; same GGUF file both sides, greedy")


if __name__ == "__main__":
    main()
