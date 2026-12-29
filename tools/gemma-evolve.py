#!/usr/bin/env python3
"""Build a Gemma subset from live activity, then grade it on independent local cases."""
import argparse
import contextlib
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import socket
import statistics
import signal
import struct
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "cfllm"


def grade(case, choice):
    message = choice["message"]
    if "tool" in case:
        calls = message.get("tool_calls", [])
        if choice["finish_reason"] != "tool_calls" or len(calls) != 1:
            return False
        fn = calls[0]["function"]
        return {"name": fn["name"], "arguments": json.loads(fn["arguments"])} == case["tool"]
    if choice["finish_reason"] != "stop" or message.get("tool_calls"):
        return False
    text = (message.get("content") or "").strip()
    if "json" in case:
        try:
            return json.dumps(json.loads(text), sort_keys=True) == json.dumps(case["json"], sort_keys=True)
        except ValueError:
            return False
    return text == case["text"]


def measure(port, case):
    body = case.get("request") or {"messages": [{"role": "user", "content": case["prompt"]}]}
    payload = dict(body, model="gemma4:31b", stream=False, temperature=0, max_tokens=case.get("limit", 48))
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    start = time.monotonic()
    try:
        client.request("POST", "/v1/chat/completions", json.dumps(payload), {"Content-Type": "application/json"})
        response = client.getresponse()
        data = response.read()
        elapsed = time.monotonic() - start
        if response.status != 200:
            return dict(ok=False, status=response.status, seconds=elapsed)
        reply = json.loads(data)
        choice, = reply["choices"]
        ok = grade(case, choice)
        timing = reply["timings"]
        return dict(ok=ok, seconds=elapsed, prompt_ms=timing["prompt_ms"], decoded=timing["predicted_n"],
                    tok_s=timing["predicted_per_second"])
    except (ValueError, KeyError, TypeError, OSError, http.client.HTTPException) as exc:
        return dict(ok=False, error=type(exc).__name__, seconds=time.monotonic()-start)
    finally:
        client.close()


@contextlib.contextmanager
def server(model, args, fixed_port=None, *, collect=False):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", fixed_port or 0))
        port = sock.getsockname()[1]
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "worker.toml"
        weights = str(model) if str(model) == "gemma4:31b" else str(Path(model).resolve())
        config = f"""[server]
port={port}
workers=1
max_body_bytes=4194304
idle_seconds=600
[gemma4]
device="cuda"
context={args.context}
weights={json.dumps(weights)}
"""
        if args.assistant:
            config += 'assistant="auto"\n'
        path.write_text(config)
        # Evaluation must never feed back into the calibration sample.
        env = dict(os.environ)
        env.pop("CFLLM_G4_PROFILE", None)
        env.pop("CFLLM_G4_LEARN", None)
        if not fixed_port:
            env.pop("CFLLM_G4_ADAPT", None)
        if collect:
            env["CFLLM_G4_PROFILE"] = str(args.profile.resolve())
            if args.distill:
                env["CFLLM_G4_LEARN"] = str(args.distill.resolve())
        elif fixed_port and args.distill:
            # Give each serving revision a private, initially empty history.
            env["CFLLM_G4_LEARN"] = ":memory:"
        proc = subprocess.Popen([BINARY, str(path)], cwd=ROOT, env=env)
        try:
            for i in range(3000):
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited for {model}")
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=1):
                        break
                except ConnectionRefusedError:
                    time.sleep(.1)
            else:
                raise TimeoutError("local model did not start")
            yield port
        finally:
            proc.terminate()
            proc.wait(timeout=120)


def compare(args, candidate, cases):
    runs = []
    with server(args.parent, args) as parent, server(candidate, args) as child:
        for port in (parent, child):
            measure(port, {"prompt": "What is 2+2? One digit.", "text": "4", "limit": 4})
        for i in range(args.repeat):
            for j, case in enumerate(cases):
                result = {"id": case["id"]}
                pair = [("parent", parent), ("candidate", child)]
                for name, port in pair[::1 if (i+j) % 2 == 0 else -1]:
                    result[name] = measure(port, case)
                runs.append(result)
                print(json.dumps(result), flush=True)
    ratio = statistics.median(r["parent"]["seconds"] / max(1e-6, r["candidate"]["seconds"]) for r in runs)
    passed = all(r["candidate"]["ok"] and r["parent"]["ok"] for r in runs)
    return dict(runs=runs, median_speedup=ratio, passed=passed, accepted=passed and ratio >= args.min_speedup)


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def training_sample(path, sample):
    # Match the bounded G4Replay format. The native reader validates every
    # ID before building. Avoid rebuilding until a prompt split is possible.
    header = struct.Struct("<8s32sii")
    record = struct.Struct("<ii512i")
    size = header.size + 64 * record.size
    with path.open("rb") as f:
        data = f.read(size + 1)
    if len(data) != size:
        raise ValueError("unexpected Gemma replay size")
    magic, parent, count, cursor = header.unpack_from(data)
    if (magic != b"CF4DATA1" or parent != sample or not 1 <= count <= 64
            or not 0 <= cursor < 64 or (count < 64 and cursor != count)):
        raise ValueError("invalid replay or mismatched parent")
    prompts = set()
    for i in range(count):
        prefix, n, *ids = record.unpack_from(data, header.size + record.size * i)
        if not 1 <= prefix <= 128 or not prefix < n <= 512 or any(not 0 <= t < 262144 for t in ids[:n]):
            raise ValueError("invalid Gemma replay entry")
        prompts.add(tuple(ids[:prefix]))
    if len(prompts) < 2:
        return None
    return data, dict(replay_sha256=hashlib.sha256(data).hexdigest(),
                      examples=count, unique_prompts=len(prompts))


def iteration(args, cases, key):
    state = args.directory / f"{key}.json"
    previous = json.loads(state.read_text()) if state.exists() else {}
    if args.candidate:
        candidate = args.candidate.resolve()
        metadata = {}
    else:
        with args.profile.open("rb") as f:
            snapshot = f.read(7258177)
        if len(snapshot) != 7258176:
            raise ValueError("unexpected profile size")
        magic, size, rows, width, layers, sample = struct.unpack_from("<8sQQII32s", snapshot)
        if magic != b"CF4STAT1" or layers != 60 or width <= args.width or not rows:
            raise ValueError("invalid calibration profile or target width")
        if previous.get("parent_sample", sample.hex()) != sample.hex():
            raise ValueError("profile changed parent, choose a new output directory")
        if rows - previous.get("rows", 0) < args.every:
            return None
        training = None
        if args.distill:
            training = training_sample(args.distill, sample)
            if training is None or training[1]["replay_sha256"] == previous.get("replay_sha256"):
                return None
        if shutil.disk_usage(args.directory).free < size + 2**30:
            raise OSError("reserve at least the parent size plus 1 GiB for another checkpoint")
        stem = f"{key}-{rows}-{time.time_ns()}"
        candidate = args.directory / (stem + ".gguf")
        metadata = dict(rows=rows, parent_sample=sample.hex(), profile_sha256=hashlib.sha256(snapshot).hexdigest(),
                        width=args.width, selection=args.selection)
        # Freeze the activity used for the manifest even if the server updates it during conversion.
        with tempfile.TemporaryDirectory(dir=args.directory) as tmp:
            profile = Path(tmp) / "activity"
            profile.write_bytes(snapshot)
            output = Path(tmp) / "model.gguf"
            command = [BINARY, "compact", args.parent, profile, output, str(args.width), args.selection]
            if training:
                replay = Path(tmp) / "replay"
                replay.write_bytes(training[0])
                metadata.update(training[1])
                command.extend(["--distill", replay])
            subprocess.run(command, cwd=ROOT, check=True)
            output.rename(candidate)
    report = compare(args, candidate, cases)
    report.update(metadata, parent=args.parent, candidate=str(candidate), bytes=candidate.stat().st_size,
                  assistant=args.assistant, checks=key, required_speedup=args.min_speedup)
    write(args.directory / f"{key}-{time.time_ns()}.json", report)
    if not args.candidate:
        # Keep the last passing checkpoint available after an unsuccessful trial.
        report["selected"] = str(candidate) if report["accepted"] else previous.get("selected")
        write(state, report)
    print(f"checks={report['passed']} median_speedup={report['median_speedup']:.3f} "
          f"accepted={report['accepted']} candidate={candidate}", flush=True)
    return report["accepted"]


def watch(args, cases, key):
    # Keep a passing specialist live while collecting and evaluating the next one.
    # An external cfllm router can use its parent during an intentional restart.
    state = args.directory / f"{key}.json"
    live = None
    with contextlib.ExitStack() as stack:
        while True:
            if args.serve_port and state.exists():
                selected = json.loads(state.read_text()).get("selected")
                if selected and selected != live:
                    path = Path(selected)
                    if path.parent != args.directory or not path.name.startswith(key + "-") or not path.is_file():
                        raise ValueError(f"invalid selection in {state}")
                    stack.close()
                    stack.enter_context(server(path, args, args.serve_port))
                    live = selected
                    print(f"Serving {live} on port {args.serve_port}", flush=True)
            if args.profile.exists() and (not args.distill or args.distill.exists()):
                try:
                    if iteration(args, cases, key):
                        continue
                except (OSError, subprocess.CalledProcessError, RuntimeError, ValueError) as exc:
                    # Keep serving through disk pressure or an invalid new snapshot.
                    print(f"Build deferred: {exc}", flush=True)
            time.sleep(30)


def terminate(signum, frame):
    raise SystemExit(128 + signum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--profile", type=Path)
    source.add_argument("--candidate", type=Path, help="evaluate an existing GGUF without rebuilding")
    parser.add_argument("--parent", default="gemma4:31b")
    parser.add_argument("--distill", type=Path, metavar="REPLAY",
                        help="fine-tune new GGUFs from the parent learner's private token replay")
    parser.add_argument("--parent-port", type=int,
                        help="also run a collecting parent server while watching (records tokens with --distill)")
    parser.add_argument("--directory", type=Path, default=ROOT / "build/specialists")
    parser.add_argument("--checks", type=Path, required=True, help="held-out JSONL checks")
    parser.add_argument("--width", type=int, default=16128)
    parser.add_argument("--selection", choices=["blocks", "channels"], default="channels")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--assistant", action="store_true", help="enable the optional local assistant on both workers")
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--min-speedup", type=float, default=1.05)
    parser.add_argument("--every", type=int, default=1, help="minimum additional evaluated rows per rebuild")
    parser.add_argument("--watch", action="store_true", help="poll every 30 seconds for another calibration window")
    parser.add_argument("--serve-port", type=int, help="serve the last passing candidate while watching")
    args = parser.parse_args()
    if args.distill:
        os.umask(0o077)
    if args.distill and (args.candidate or args.distill.resolve() == args.profile.resolve()):
        parser.error("--distill requires --profile and a separate replay file")
    if args.parent_port is not None and (not args.watch or not 1 <= args.parent_port <= 65535
                                         or args.parent_port == args.serve_port):
        parser.error("--parent-port requires --watch and a separate valid port")
    if args.serve_port is not None and (not args.watch or not 1 <= args.serve_port <= 65535):
        parser.error("--serve-port requires --watch and a valid port")
    if (args.repeat < 1 or args.every < 1 or not 1 <= args.context <= 262144 or
            not 0 < args.width < 21504 or args.width % 256 or not args.min_speedup >= 1 or
            (args.watch and (args.candidate or args.every < 2))):
        parser.error("check dimensions, repeat count, speed threshold and watch interval")
    if args.parent != "gemma4:31b":
        args.parent = str(Path(args.parent).resolve())
    args.directory = args.directory.resolve()
    args.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    raw = args.checks.read_bytes()
    cases = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if not cases or len({c["id"] for c in cases}) != len(cases):
        parser.error("checks must have unique IDs")
    for case in cases:
        if sum(k in case for k in ("text", "json", "tool")) != 1 or not (case.get("request") or case.get("prompt")):
            parser.error("each check needs prompt or request and one expected text, json or tool value")
    if args.distill:
        raw += b"\0distill-v1\0" + os.fsencode(args.distill.resolve())
    key = hashlib.sha256(raw + repr((args.parent, args.width, args.selection, args.assistant, args.context,
                                    args.repeat, args.min_speedup)).encode()).hexdigest()[:16]
    with (args.directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, terminate)
        if args.parent_port:
            with server(args.parent, args, args.parent_port, collect=True):
                return watch(args, cases, key)
        if args.watch:
            return watch(args, cases, key)
        result = iteration(args, cases, key)
        if result is None:
            print("Waiting for fresh calibration data and, for distillation, at least two distinct prompts")
        return 1 if result is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
