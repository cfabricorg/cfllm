"""Launch and tune the optional Strata engine for Inkling SQ15."""
import argparse
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time

from cfllm_local import request, root as ROOT
MODEL_ID = "inkling-2-mini-sq-15-abliterated"


def config(model, home, context, kv="fp8", draft="off", backend="hip"):
    if draft == "dflash2" and not (model.parent/"dflash2.safetensors").is_file():
        raise SystemExit("Missing dflash2.safetensors beside SQ15. Use cfllm pull inkling:sq15 --draft")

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
    try:
        return any(row.get("id") == MODEL_ID for row in request(port, "/v1/models", timeout=2)["data"])
    except (OSError, RuntimeError, http.client.HTTPException, ValueError, KeyError, TypeError):
        return False


def engine_metrics(port):
    """Keep only engine and aggregate counters, never Strata request history."""
    try:
        data = request(port, "/metrics", timeout=5)
        return data["engine"], data["totals"]
    except (OSError, RuntimeError, http.client.HTTPException, ValueError, KeyError, TypeError):
        return None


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
    cmd = [ROOT/"cfllm", "bench", "-p", str(port)]
    subprocess.run([*cmd, "-n", "16", model_id, "Count upward from one."],
                   stdout=subprocess.DEVNULL, check=True)
    before = counters(port)
    log = subprocess.check_output([*cmd, "-n", str(tokens), "--cases",
                                   ROOT/"tests/data/bench-inkling.jsonl", model_id], text=True)
    samples, outputs = [], []
    for row in map(json.loads, log.splitlines()):
        if row.get("summary"):
            continue
        n, rate = row["tokens"], row["decode_tok_s"]
        if rate <= 0 or n < 32:
            raise SystemExit(f"Need decode timings and a long answer, got {row}")
        print(f"prompt {row['case']}: {n} completion tokens, {rate:.2f} decode tok/s, "
              f"{row['wall_tok_s']:.2f} end-to-end tok/s, answer {row['sha256'][:12]}", flush=True)
        outputs.append((n, row["sha256"]))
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
    body = dict(model=cfg["model_name"], max_tokens=tokens, temperature=0,
                messages=[dict(role="user", content=prompt)], stream=False, reasoning_effort="none")
    try:
        text = request(cfg["port"], "/v1/chat/completions", body)["choices"][0]["message"]["content"]
        if not isinstance(text, str):
            raise ValueError("missing text")
        print(text)
    except (RuntimeError, ValueError, KeyError, TypeError, IndexError, http.client.HTTPException) as exc:
        raise SystemExit(f"Invalid Inkling reply: {exc}") from exc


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
            raise SystemExit("Port 8102 is occupied. Use cfllm bench -p 8102 to benchmark an existing server")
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
    parser.add_argument("model", nargs="?", type=Path)
    parser.add_argument("--backend", choices=["hip", "cuda"], default="hip")
    parser.add_argument("--prompt", help="Run one prompt and stop the local engine")
    parser.add_argument("--gateway-port", type=int, help="Override the CFLLM server port")
    parser.add_argument("--kv", choices=["fp8", "fp16"], default="fp8")
    parser.add_argument("--draft", choices=["off", "dflash2"], default="off")
    parser.add_argument("--draft-width", type=int, choices=range(1, 8),
                        help="Fix the number of proposed DFlash 2 tokens (default adaptive)")
    parser.add_argument("--tune", action="store_true",
                        help="Compare DFlash 2 widths, confirm the winner and serve it unless --bench")
    parser.add_argument("--bench", action="store_true", help="Warm up, measure three greedy prompts and exit")
    parser.add_argument("--tokens", type=int, default=192)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--check", action="store_true", help="Print configuration without launching")
    args = parser.parse_args()
    if args.tune and (args.check or args.draft_width is not None):
        parser.error("--tune needs its own engine and controls the draft width")
    if args.draft_width is not None and args.draft != "dflash2":
        parser.error("--draft-width requires --draft dflash2")
    if args.gateway_port is not None and (not 1 <= args.gateway_port <= 65535 or args.gateway_port == 8102):
        parser.error("gateway port must be 1..65535 and different from the engine port 8102")
    if args.prompt is not None and (args.bench or args.tune or
                                    args.check or args.gateway_port is not None):
        parser.error("--prompt requires a single local run")
    if args.prompt is not None and not 1 <= args.tokens <= args.context:
        parser.error("tokens must be positive and fit the context")
    if args.prompt is None and args.tokens < 32:
        parser.error("benchmark requires at least 32 tokens")
    if not 1 <= args.context <= 1048576:
        parser.error("context must be in 1..1048576")
    check = [ROOT/"cfllm", "pull", "inkling:sq15"]
    if args.model:
        check.append(args.model.expanduser().absolute())
    if args.tune or args.draft == "dflash2":
        check.append("--draft")
    model = ROOT/subprocess.check_output([*check, "--check"], cwd=ROOT, text=True).strip()
    default = ROOT.parent/"Strata"
    if not default.is_dir() and (ROOT/"build/Strata").is_dir():
        default = ROOT/"build/Strata"
    home = Path(os.environ.get("STRATA_DIR", default)).expanduser().resolve()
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
