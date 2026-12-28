"""Run SC117 Inkling SQ15 directly in CFLLM or compare against an optional Strata engine."""
import argparse
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import signal
import socket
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


def config(model, home, context, kv="fp8", draft="off", backend="hip"):
    if draft == "dflash2" and not (model.parent/"dflash2.safetensors").is_file():
        raise SystemExit("Missing dflash2.safetensors beside SQ15. Use --fetch-draft")

    binary = home/f"build-{backend}"/"strata-inkling"
    exe = os.environ.get("STRATA_INKLING", str(binary) if binary.is_file() else "component:strata-inkling")
    return dict(exe=exe, arch="inkling2_loop", backend=backend,
                args=["--native", str(model), "--max-context", str(context),
                      "--kv", kv, "--parallel", "1", "--draft", draft] +
                     (["--draft-beam", "1", "--draft-adapt"] if draft == "dflash2" else []),
                cwd=str(home), tokenizer=str(model.parent/"strata-tokenizer"),
                model_name=MODEL_ID, log=str(ROOT/"build/inkling.log"),
                host="127.0.0.1", port=8102, gpu=[0], drafting=draft, parallel=1, lib_dirs=[])


def ready(port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        conn.request("GET", "/v1/models")
        response = conn.getresponse()
        return response.status == 200 and any(
            row.get("id") == MODEL_ID for row in json.load(response)["data"])
    except (OSError, http.client.HTTPException, ValueError, KeyError):
        return False
    finally:
        conn.close()


def engine_metrics(port):
    """Keep only engine and aggregate counters, never Strata request history."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", "/metrics", headers={"Accept": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            return None
        data = json.load(response)
        return data["engine"], data["totals"]
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
        return None
    finally:
        conn.close()


def counters(port):
    metrics = engine_metrics(port)
    if metrics:
        engine, totals = metrics
        try:
            return (engine.get("drafting"), totals["requests"],
                    totals["drafts_offered"], totals["drafts_accepted"])
        except (AttributeError, KeyError, TypeError):
            return None


def benchmark(port, model_id, tokens):
    prompts = [
        "Write a Python program implementing a red-black tree with insertion and deletion.",
        "Explain how the tides work to a sailor. Include three worked examples.",
        "Write a detailed itinerary for a week in northern Spain using trains.",
    ]
    samples, outputs = [], []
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
            before = counters(port)
            continue
        data = json.loads(raw)
        n = data["usage"]["completion_tokens"]
        timing = data.get("timings") or {}
        rate = timing.get("predicted_per_second")
        if not rate and timing.get("predicted_ms"):
            rate = 1000*timing.get("predicted_n", n)/timing["predicted_ms"]
        if not rate or not math.isfinite(rate) or rate <= 0 or n < 32:
            raise SystemExit(f"Need decode timings and a long answer, got {n} tokens and {timing}")
        message = json.dumps(data["choices"][0]["message"], sort_keys=True)
        signature = hashlib.sha256(message.encode()).hexdigest()[:12]
        print(f"prompt {i}: {n} completion tokens, {rate:.2f} decode tok/s, "
              f"{n/wall:.2f} end-to-end tok/s, message {signature}", flush=True)
        outputs.append((n, message))
        samples.append(rate)
    after = counters(port)
    offered = None
    if before and after and after[1]-before[1] == len(samples):
        offered = after[2]-before[2]
        accepted = after[3]-before[3]
        if 0 <= accepted <= offered:
            print(f"Engine drafting {after[0]}, accepted {accepted}/{offered} draft tokens")
        else:
            offered = None
    if offered is None:
        print("Draft counters unavailable or concurrent traffic detected")
    median = statistics.median(samples)
    print(f"Median decode {median:.2f} tok/s ({1000/median:.2f} ms/token), goal 50 tok/s")
    return dict(outputs=outputs, median=median, offered=offered, drafting=after[0] if after else None)


def tune(trial):
    """Compare single-stream verification widths at fixed KV precision."""
    baseline = trial(None)
    if baseline["offered"] != 0:
        raise SystemExit("Need an idle Strata server with draft counters and drafting off for baseline")
    best, winner = baseline, None
    for width in (0, 2, 4, 7):
        result = trial(width)
        if width == 0 and result["drafting"] == "off" and result["offered"] == 0:
            print("Engine disabled drafting, skipping fixed widths")
            return None
        if not result["offered"]:
            print("No draft activity measured, excluding this run")
            continue
        if result["outputs"] != baseline["outputs"]:
            print("Greedy responses or token counts changed, excluding this run")
            continue
        if result["median"] > best["median"]:
            best, winner = result, width
    if winner is None:
        return None
    # Reverse the order for the deciding pair to reduce thermal bias.
    repeat = trial(winner)
    control = trial(None)
    if (not repeat["offered"] or control["offered"] != 0 or
            repeat["outputs"] != baseline["outputs"] or control["outputs"] != baseline["outputs"]):
        print("Confirmation failed the output or draft check")
        return None
    gain = min(best["median"]/baseline["median"], repeat["median"]/control["median"])
    print(f"Smaller of the two measured decode gains: {100*(gain-1):.1f}%")
    return winner if gain >= 1.03 else None


def complete(cfg, prompt, tokens):
    body = json.dumps(dict(model=cfg["model_name"], max_tokens=tokens, temperature=0,
                           messages=[dict(role="user", content=prompt)], stream=False,
                           reasoning_effort="none"))
    conn = http.client.HTTPConnection(cfg["host"], cfg["port"], timeout=600)
    try:
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = response.read()
        if response.status != 200:
            raise SystemExit(f"Inkling HTTP {response.status}: {data[:300]!r}")
        text = json.loads(data)["choices"][0]["message"]["content"]
        if not isinstance(text, str):
            raise ValueError("missing text")
        print(text)
    except (ValueError, KeyError, TypeError, IndexError, http.client.HTTPException) as exc:
        raise SystemExit(f"Invalid Inkling reply: {exc}") from exc
    finally:
        conn.close()


def serve(home, cfg, bench_tokens, width=None, prompt=None, tokens=64, gateway_port=None):
    terminal = home/"terminal" if (home/"terminal/serve/server.py").is_file() else home
    if not (terminal/"serve/server.py").is_file():
        raise SystemExit("Set STRATA_DIR to the Strata checkout with terminal/serve/server.py")
    venv = home/".venv/bin/python"
    python = os.environ.get("STRATA_PYTHON", str(venv) if venv.is_file() else sys.executable)
    if prompt is None and not (ROOT/"cfllm").is_file():
        raise SystemExit("Build cfllm with make first")
    with socket.socket() as probe:
        if prompt is not None:
            # One-shot requests get an isolated engine. Never reuse an
            # unrelated server or let it choose the device.
            probe.bind((cfg["host"], 0))
            cfg["port"] = probe.getsockname()[1]
            cfg["conversation_cache_gb"] = 0
        elif probe.connect_ex((cfg["host"], cfg["port"])) == 0:
            raise SystemExit("Port 8102 is occupied. Use --running-port 8102 to benchmark an existing server")
    env = os.environ.copy()
    if width is not None:
        env["STRATA_INK_DFLASH2_FIXED"] = str(width)
    children = []
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"inkling.json"
        path.write_text(json.dumps(cfg))
        try:
            server = subprocess.Popen([python, "-m", "serve.server", "--engine", "strata",
                                       "--config", str(path), "--host", cfg["host"],
                                       "--port", str(cfg["port"])], cwd=terminal, env=env,
                                      stdout=sys.stderr if prompt is not None else None)
            children.append(server)
            deadline = time.monotonic()+600
            while not ready(cfg["port"]):
                if server.poll() is not None or time.monotonic()>deadline:
                    raise SystemExit(f"Strata failed to serve SQ15 on port {cfg['port']}. Check build/inkling.log")
                time.sleep(.25)
            metrics = engine_metrics(cfg["port"])
            actual = metrics[0].get("backend") if metrics else None
            if actual and actual.split("-")[0] != cfg["backend"]:
                raise SystemExit(f"Requested {cfg['backend']}, but Strata loaded {actual}. Check STRATA_INKLING")
            if prompt is not None:
                return complete(cfg, prompt, tokens)
            if bench_tokens:
                return benchmark(cfg["port"], MODEL_ID, bench_tokens)
            gateway = [ROOT/"cfllm"]
            if gateway_port is not None:
                gateway.extend(["-p", str(gateway_port)])
            children.append(subprocess.Popen([*gateway, "etc/inkling-sq15.toml"], cwd=ROOT))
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
    parser.add_argument("--strata", action="store_true", help="Use the optional external reference engine")
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--cpu", action="store_true", help="Run the native decoder on CPU")
    device.add_argument("--cuda", action="store_true", help="Run the native decoder on NVIDIA CUDA")
    parser.add_argument("--download-only", action="store_true", help="Verify model files and exit")
    parser.add_argument("--backend", choices=["hip", "cuda"], help="Select the Strata backend")
    parser.add_argument("--prompt", help="Run one prompt and stop the local engine")
    parser.add_argument("--gateway-port", type=int, help="Override the CFLLM server port")
    parser.add_argument("--kv", choices=["fp8", "fp16"], default="fp8")
    parser.add_argument("--draft", choices=["off", "dflash2"], default="off")
    parser.add_argument("--draft-width", type=int, choices=range(1, 8),
                        help="Fix the number of proposed DFlash 2 tokens (default adaptive)")
    parser.add_argument("--tune", action="store_true",
                        help="Compare DFlash 2 widths, confirm the winner and serve it unless --bench")
    parser.add_argument("--fetch-draft", action="store_true", help="Download the 552 MB DFlash 2 sidecar")
    parser.add_argument("--bench", action="store_true", help="Warm up, measure three greedy prompts and exit")
    parser.add_argument("--running-port", type=int, help="Benchmark an existing loopback server")
    parser.add_argument("--model-id", default=MODEL_ID, help="Model name on the existing server")
    parser.add_argument("--tokens", type=int, default=192)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--fetch", action="store_true", help="Download SQ15 and tokenizer with curl")
    parser.add_argument("--fetch-tokenizer", action="store_true")
    parser.add_argument("--verify", action="store_true", help="Hash the entire checkpoint")
    parser.add_argument("--check", action="store_true", help="Print configuration without launching")
    args = parser.parse_args()
    if args.tune and (args.check or args.running_port is not None or args.draft_width is not None):
        parser.error("--tune needs its own engine and controls the draft width")
    if args.draft_width is not None and args.draft != "dflash2":
        parser.error("--draft-width requires --draft dflash2")
    if args.gateway_port is not None and (not 1 <= args.gateway_port <= 65535 or args.gateway_port == 8102):
        parser.error("gateway port must be 1..65535 and different from the engine port 8102")
    if args.prompt is not None and (args.bench or args.tune or args.running_port is not None or
                                    args.check or args.gateway_port is not None):
        parser.error("--prompt requires a single local run")
    if args.prompt is not None and not 1 <= args.tokens <= args.context:
        parser.error("tokens must be positive and fit the context")
    if args.prompt is None and args.tokens < 32:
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
    if args.download_only:
        return
    if not (args.strata or args.backend or args.prompt is not None or args.gateway_port is not None or
            args.tune or args.fetch_draft or args.draft != "off"):
        if args.context > 32768:
            parser.error("native context limit is 32768")
        cmd = [str(ROOT/"cfllm"), "inkling", "--cpu" if args.cpu else "--cuda" if args.cuda else "--hip",
               "--context", str(args.context), "--port", "8181", str(model)]
        if args.check:
            return print(json.dumps(cmd))
        if not args.bench:
            os.execv(cmd[0], cmd)
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", 8181)) == 0:
                parser.error("port 8181 in use, try --running-port 8181")
        proc = subprocess.Popen(cmd)
        try:
            deadline = time.monotonic()+600
            while not ready(8181):
                if proc.poll() is not None or time.monotonic()>deadline:
                    raise SystemExit("Native CFLLM failed to start")
                time.sleep(.2)
            return benchmark(8181, MODEL_ID, args.tokens)
        finally:
            proc.terminate()
            proc.wait()
    if args.cpu or args.cuda:
        parser.error("--cpu and --cuda require native inference")
    args.backend = args.backend or "hip"
    default = ROOT.parent/"Strata"
    if not default.is_dir() and (ROOT/"build/Strata").is_dir():
        default = ROOT/"build/Strata"
    home = Path(os.environ.get("STRATA_DIR", default)).expanduser().resolve()
    if args.fetch_draft:
        fetch_draft(model.parent)
    if args.tune:
        plain = config(model, home, args.context, args.kv, backend=args.backend)
        draft = config(model, home, args.context, args.kv, "dflash2", args.backend)

        def trial(width):
            label = {None: "off", 0: "adaptive"}.get(width, width)
            print(f"Testing --kv {args.kv}, draft width {label}", flush=True)
            return serve(home, plain if width is None else draft, args.tokens, width)

        width = tune(trial)
        flags = "--draft off" if width is None else "--draft dflash2"
        if width:
            flags += f" --draft-width {width}"
        print(f"Selected --context {args.context} --kv {args.kv} {flags}", flush=True)
        if args.bench:
            return
        return serve(home, plain if width is None else draft, 0, width, gateway_port=args.gateway_port)
    cfg = config(model, home, args.context, args.kv, args.draft, args.backend)
    if args.check:
        print(json.dumps(cfg, indent=2))
    else:
        serve(home, cfg, args.tokens if args.bench else 0, args.draft_width,
              args.prompt, args.tokens, args.gateway_port)


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
    except KeyboardInterrupt:
        sys.exit(130)
