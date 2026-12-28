"""Start SC117 Inkling SQ15 on a local Strata HIP engine behind CFLLM."""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
NAME = "Inkling-2-Mini-SQ-15-abliterated.strata"
REPO = "SC117/Inkling-2-Mini-abliterated-Strata"
REV = "06fd00259d5bd1cd6a4e6c233b3a62452d741116"
HEADER = "2e0416e4de6c8417959e3b96a665b21a8d1ccb45de8d4c83beff5d02caee8b90"
SHA256 = "b52a4827f9fef6a1bb2fc58bf55a2eff376646a6382447020ed54bf0d047925d"
FILES = {
    "chat_template.jinja": "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc",
    "merges.txt": "31adaca150ddf0854db8921fca2f55294a28fa149a12eb7cd763a878acda08a7",
    "token_type.json": "40bc8fac625623eab04a1645833e3f2f3aab0adeb581e8793e2350ca53922c3a",
    "tokenizer.json": "6dc20cc00088745b809be45a0b002150ccdb67de68d55bb47c21f7bc214815c5",
    "vocab.json": "e31303ccaacbe11b82275695f26c25515505210a379193a6336a760cf91888f6",
}
MODEL_ID = "inkling-2-mini-sq-15-abliterated"


def fetch(root, name):
    path = root/name
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix+".part")
    subprocess.run(["curl", "-fL", "--retry", "3", "-C", "-", "-o", str(part),
                    f"https://huggingface.co/{REPO}/resolve/{REV}/{name}"], check=True)
    if name == NAME:
        check_weights(part, True)
    elif hashlib.sha256(part.read_bytes()).hexdigest() != FILES[path.name]:
        raise SystemExit(f"Wrong tokenizer digest for {part}")
    part.rename(path)


def check_weights(model, full):
    if model.stat().st_size != 14348316672:
        raise SystemExit(f"Wrong SQ15 file size in {model}")
    with model.open("rb") as f:
        digest = hashlib.sha256(f.read(4096))
        if digest.hexdigest() != HEADER:
            raise SystemExit("Expected the SC117 abliterated SQ15 Strata header")
        if full:
            for chunk in iter(lambda: f.read(8 << 20), b""):
                digest.update(chunk)
            if digest.hexdigest() != SHA256:
                raise SystemExit("SQ15 SHA-256 mismatch")


def check_tokenizer(model):
    for name in FILES:
        path = model.parent/"strata-tokenizer"/name
        if not path.is_file() or not path.stat().st_size:
            raise SystemExit(f"Missing {path}. Run with --fetch-tokenizer")
        if hashlib.sha256(path.read_bytes()).hexdigest() != FILES[name]:
            raise SystemExit(f"Expected SC117 tokenizer file {path}")


def fetch_draft(root):
    path = root/"dflash2.safetensors"
    if path.exists():
        return
    part = path.with_suffix(".safetensors.part")
    url = ("https://huggingface.co/strata-engine/Inkling-2-Mini-DFlash2/resolve/"
           "04ecd36faef74e696f0a7b6b3c119264442a6234/Inkling-2-Mini-DFlash2-mix.safetensors")
    subprocess.run(["curl", "-fL", "--retry", "3", "-C", "-", "-o", str(part), url], check=True)
    digest = hashlib.sha256()
    with part.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != "cf7dbb08560dfd99544af0cdbab2915406fc571f516b19aff0fe113b9458d387":
        raise SystemExit(f"Wrong DFlash 2 digest for {part}")
    part.rename(path)


def config(model, home, context, kv="fp8", draft="off"):
    if draft == "dflash2" and not (model.parent/"dflash2.safetensors").is_file():
        raise SystemExit("Missing dflash2.safetensors beside SQ15. Use --fetch-draft")

    return dict(exe="component:strata-inkling", arch="inkling2_loop", backend="hip",
                args=["--native", str(model), "--max-context", str(context),
                      "--kv", kv, "--parallel", "1", "--draft", draft],
                cwd=str(home), tokenizer=str(model.parent/"strata-tokenizer"),
                model_name=MODEL_ID, log=str(ROOT/"build/inkling.log"),
                host="127.0.0.1", port=8102, gpu=[0], drafting=draft, parallel=1, lib_dirs=[])


def ready():
    conn = http.client.HTTPConnection("127.0.0.1", 8102, timeout=2)
    try:
        conn.request("GET", "/v1/models")
        response = conn.getresponse()
        return response.status == 200 and any(
            row.get("id") == MODEL_ID for row in json.load(response)["data"])
    except (OSError, http.client.HTTPException, ValueError, KeyError):
        return False
    finally:
        conn.close()


def benchmark(port, model_id, tokens):
    prompts = [
        "Write a Python program implementing a red-black tree with insertion and deletion.",
        "Explain how the tides work to a sailor. Include three worked examples.",
        "Write a detailed itinerary for a week in northern Spain using trains.",
    ]
    samples = []
    for i, prompt in enumerate(["Count upward from one.", *prompts]):
        body = json.dumps(dict(model=model_id, temperature=0, stream=False,
                               max_tokens=tokens if i else 16,
                               messages=[dict(role="user", content=prompt)]))
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
        try:
            start = time.monotonic()
            conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
            response = conn.getresponse()
            raw = response.read()
            wall = time.monotonic()-start
        finally:
            conn.close()
        if response.status != 200:
            raise SystemExit(f"HTTP {response.status}: {raw[:300]!r}")
        if not i:
            continue
        data = json.loads(raw)
        n = data["usage"]["completion_tokens"]
        timing = data.get("timings") or {}
        rate = timing.get("predicted_per_second")
        if not rate and timing.get("predicted_ms"):
            rate = 1000*timing.get("predicted_n", n)/timing["predicted_ms"]
        if not rate or rate <= 0 or n < min(32, tokens):
            raise SystemExit(f"Need Strata decode timings and a long answer, got {n} tokens and {timing}")
        message = json.dumps(data["choices"][0]["message"], sort_keys=True)
        signature = hashlib.sha256(message.encode()).hexdigest()[:12]
        print(f"prompt {i}: {n} completion tokens, {rate:.2f} decode tok/s, "
              f"{n/wall:.2f} end-to-end tok/s, message {signature}", flush=True)
        samples.append(rate)
    median = statistics.median(samples)
    print(f"Median decode {median:.2f} tok/s ({1000/median:.2f} ms/token), goal 50 tok/s")


def serve(home, cfg, bench_tokens):
    terminal = home/"terminal" if (home/"terminal/serve/server.py").is_file() else home
    if not (terminal/"serve/server.py").is_file():
        raise SystemExit("Set STRATA_DIR to the Strata checkout with terminal/serve/server.py")
    python = os.environ.get("STRATA_PYTHON", sys.executable)
    if not (ROOT/"cfllm").is_file():
        raise SystemExit("Build cfllm with make first")
    if ready():
        raise SystemExit("Inkling is already running. Use ./cfllm etc/inkling-sq15.toml")
    children = []
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"inkling.json"
        path.write_text(json.dumps(cfg))
        try:
            server = subprocess.Popen([python, "-m", "serve.server", "--engine", "strata",
                                       "--config", str(path), "--host", cfg["host"],
                                       "--port", str(cfg["port"])], cwd=terminal)
            children.append(server)
            deadline = time.monotonic()+600
            while not ready():
                if server.poll() is not None or time.monotonic()>deadline:
                    raise SystemExit("Strata failed to serve SQ15 on port 8102. Check build/inkling.log")
                time.sleep(.25)
            if bench_tokens:
                benchmark(cfg["port"], MODEL_ID, bench_tokens)
                return
            children.append(subprocess.Popen([ROOT/"cfllm", "etc/inkling-sq15.toml"], cwd=ROOT))
            while all(p.poll() is None for p in children):
                time.sleep(.5)
            raise SystemExit("Strata or CFLLM stopped")
        finally:
            for p in reversed(children):
                if p.poll() is None:
                    p.terminate()
                    try:
                        p.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        p.kill()
                        p.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", type=Path, default=ROOT/"build/models"/NAME)
    parser.add_argument("--kv", choices=["fp8", "fp16"], default="fp8")
    parser.add_argument("--draft", choices=["off", "dflash2"], default="off")
    parser.add_argument("--fetch-draft", action="store_true", help="Download the 552 MB DFlash 2 sidecar")
    parser.add_argument("--bench", action="store_true", help="Warm up, measure three greedy prompts and exit")
    parser.add_argument("--running-port", type=int, help="Benchmark an existing loopback Strata server")
    parser.add_argument("--model-id", default=MODEL_ID, help="Model name on the existing server")
    parser.add_argument("--tokens", type=int, default=192)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--fetch", action="store_true", help="Download SQ15 and tokenizer with curl")
    parser.add_argument("--fetch-tokenizer", action="store_true")
    parser.add_argument("--verify", action="store_true", help="Hash the entire checkpoint")
    parser.add_argument("--check", action="store_true", help="Print configuration without launching")
    args = parser.parse_args()
    if args.tokens < 32:
        parser.error("benchmark requires at least 32 tokens")
    if args.running_port is not None:
        if not 1 <= args.running_port <= 65535:
            parser.error("invalid port")
        return benchmark(args.running_port, args.model_id, args.tokens)
    if not 1 <= args.context <= 1048576:
        parser.error("context must be in 1..1048576")
    model = args.model.expanduser().absolute()
    if args.fetch and model.name != NAME:
        parser.error("--fetch requires the original SQ15 filename")
    if args.fetch or args.fetch_tokenizer:
        for name in FILES:
            fetch(model.parent, "strata-tokenizer/"+name)
    check_tokenizer(model)
    if args.fetch and not model.exists():
        fetch(model.parent, NAME)
    else:
        check_weights(model, args.verify or args.fetch)
    home = Path(os.environ.get("STRATA_DIR", ROOT.parent/"Strata")).expanduser().resolve()
    if args.fetch_draft:
        fetch_draft(model.parent)
    cfg = config(model, home, args.context, args.kv, args.draft)
    if args.check:
        print(json.dumps(cfg, indent=2))
    else:
        serve(home, cfg, args.tokens if args.bench else 0)


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
    except KeyboardInterrupt:
        sys.exit(130)
