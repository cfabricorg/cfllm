#!/usr/bin/env python3
"""Cold-start measurement for CFLLM and Ollama on the same GGUF files.

Usage: python3 tools/bench-cold-start.py [--model NAME ...] [--rounds N]

Both engines are measured from a cold page cache, because that is the
case that differs between storage devices: CFLLM mmaps the weights and
faults them in during the first prefill, Ollama reads them eagerly at
load. Dropping caches needs root; without it the script reports warm
numbers and says so.

Reports, per engine and model:
  load_s    time until the model is ready to run
  first_s   time to first generated token on a short prompt
  total_s   wall time of the whole one-token run

The point of the measurement is the effect of where the model files
live, so run it once before and once after moving them and compare.
"""
import argparse, json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path

root = Path(__file__).resolve().parents[1]

MODELS = {
    "sophon": ("e0ade5bb89b2715a135e09db63686bcfd5c9aeb1935c412246b5f1dc714d93fa.gguf", "sophon4b-cmp"),
    "qwen3coder": ("7434494388e2130d301919ecc8317e30a58a2ae078fe2e4ff627f68f0d6db638.gguf", "qwen3coder-cmp"),
    "gemma4": ("1c1467ba6e7491f82efa35a0dc3b594f962ac5aec7e2c68e1e1fee234614b3b4.gguf", "gemma4-cmp"),
}
PROMPT = "What is the capital of France? Reply with one word."


def evict(path):
    """Drop this file's pages from the cache.

    Global /proc/sys/vm/drop_caches is read-only in a container, and it
    would evict unrelated data anyway. posix_fadvise(DONTNEED) evicts
    exactly one file, which makes the measurement cold and repeatable.
    Ollama's blobs live under a mode-700 directory, so evicting those
    needs the cfllm-evict helper (a one-line posix_fadvise call) run as
    root; without it the eviction silently does nothing and a small model
    such as sophon looks suspiciously warm. Returns True when the
    eviction was issued.
    """
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        r = subprocess.run(["sudo", "-n", "/usr/local/bin/cfllm-evict", path],
                           capture_output=True, text=True)
        return r.returncode == 0
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        return True
    except (AttributeError, OSError):
        return False
    finally:
        os.close(fd)


def ollama_blob(model):
    """Path of the blob backing an Ollama model, so its pages can be evicted too."""
    try:
        out = subprocess.run(["ollama", "show", model, "--modelfile"],
                             capture_output=True, text=True).stdout
    except OSError:
        return None
    m = re.search(r"^FROM\s+(\S+)", out, re.M)
    return m.group(1) if m else None


def cfllm(gguf):
    for extra in (["--no-think"], []):
        cmd = [str(root / "cfllm"), "--cpu"] + extra + ["-c", "8192", "-n", "1", "run", str(gguf), PROMPT]
        t0 = time.perf_counter()
        p = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
        wall = time.perf_counter() - t0
        out = p.stdout + p.stderr
        if "require a Flash GGUF" in out and extra:
            continue
        break
    m = re.search(r"load ([\d.]+)s, first token ([\d.]+)s, prefill ([\d.]+) tok/s", out)
    if m:
        return {"load_s": float(m.group(1)), "first_s": float(m.group(2)), "total_s": wall}
    g = re.search(r"including prompt: 1 generated tokens in ([\d.]+) s", out)
    if not g:
        raise RuntimeError(f"cfllm failed: {out[-300:]}")
    return {"load_s": 0.0, "first_s": float(g.group(1)), "total_s": wall}


def ollama(name):
    body = json.dumps({"model": name, "prompt": PROMPT, "stream": False,
                       "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 1}}).encode()
    req = urllib.request.Request("http://127.0.0.1:11434/api/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.load(r)
    wall = time.perf_counter() - t0
    pd = (d.get("prompt_eval_duration") or 0) + (d.get("eval_duration") or 0)
    return {"load_s": d.get("load_duration", 0) / 1e9, "first_s": pd / 1e9, "total_s": wall}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", default=[])
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--warm", action="store_true", help="do not evict model pages")
    args = ap.parse_args()

    wanted = {}
    for spec in args.model:
        name, _, path = spec.partition("=")
        wanted[name] = path
    if not wanted:
        for name, (fn, _) in MODELS.items():
            p = root / "build/models" / fn
            if p.is_file():
                wanted[name] = str(p)

    cold = not args.warm
    print(f"page cache: {'model pages evicted before each run (cold)' if cold else 'left warm'}")
    print(f"{'model':11s} {'engine':7s} {'load_s':>8s} {'first_s':>9s} {'total_s':>9s}")
    print("-" * 48)
    for name, gguf in sorted(wanted.items()):
        if not Path(gguf).is_file():
            print(f"{name:11s} MISSING {gguf}")
            continue
        oname = MODELS[name][1] if name in MODELS else name
        blob = ollama_blob(oname)
        for engine, fn in (("cfllm", lambda: cfllm(gguf)), ("ollama", lambda: ollama(oname))):
            for r in range(args.rounds):
                # Unload first. While Ollama holds the model mmapped its
                # pages cannot be evicted, so a second round would report a
                # warm load and the numbers would not be comparable.
                subprocess.run(["ollama", "stop", oname], capture_output=True)
                if cold:
                    evict(gguf)
                    if blob:
                        evict(blob)
                try:
                    d = fn()
                except Exception as e:
                    print(f"{name:11s} {engine:7s} ERROR {e}")
                    continue
                print(f"{name:11s} {engine:7s} {d['load_s']:8.2f} {d['first_s']:9.2f} {d['total_s']:9.2f}")
        subprocess.run(["ollama", "stop", oname], capture_output=True)


if __name__ == "__main__":
    main()
