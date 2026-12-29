"""Time the same prompt across native Qwen3 modes. Print one JSON record per run."""
import argparse
import json
from pathlib import Path
import re
import statistics
import subprocess
import threading
import time


def measure(o, label, model, options):
    args = ["./cfllm", "diffusion", "run", model, *options, o.device,
            "--repeat", str(o.repeat+1), "-n", str(o.n), "--block-size", str(o.block_size),
            "--", o.prompt]
    power = []
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            try:
                power.append((time.monotonic(), int(o.power.read_text()) / 1e6))
            except (OSError, ValueError):
                return
            stop.wait(.02)

    if o.power:
        reader = threading.Thread(target=sample, daemon=True)
        reader.start()
    results = []
    diagnostic = []
    try:
        # Only the first answer is printed. The context limit bounds it to
        # 256 tokens for this benchmark. Drain stdout even for long pieces.
        with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as p:
            text = bytearray()
            drain = threading.Thread(target=lambda: text.extend(p.stdout.read()))
            drain.start()
            for raw in p.stderr:
                now = time.monotonic()
                line = raw.decode(errors="replace").strip()
                diagnostic.append(line)
                fields = dict(re.findall(r"(\w+)=([\d.]+)", line))
                if "device_bytes" in fields:
                    size = int(fields["device_bytes"])
                    load = float(fields["load_ms"])
                if "generated" in fields:
                    seconds = float(fields["elapsed_ms"])/1000
                    watts = [w for t, w in power if now-seconds <= t <= now]
                    results.append(dict(tokens=int(fields["generated"]), prompt=int(fields["prompt"]),
                                        passes=int(fields["passes"]), elapsed_ms=seconds*1000,
                                        first_ms=float(fields["first_ms"]),
                                        joules=statistics.mean(watts)*seconds if watts else None))
            drain.join()
            if p.wait() or len(results) != o.repeat+1:
                raise SystemExit("\n".join(diagnostic))
    finally:
        stop.set()
        if o.power:
            reader.join()
    warm = results[1:]
    tokens = sum(r["tokens"] for r in warm)
    ms = sum(r["elapsed_ms"] for r in warm)
    energy = [r["joules"] for r in warm]
    per_token = sum(energy)/tokens if tokens and all(e is not None for e in energy) else None
    return dict(model=label, device=o.device, device_bytes=size, load_ms=load,
                input=o.prompt, steps=None if label == "causal" else o.steps, block_size=o.block_size,
                output=text.decode(errors="replace").removesuffix("\n"), samples=warm,
                median_ms=statistics.median(r["elapsed_ms"] for r in warm),
                median_first_ms=statistics.median(r["first_ms"] for r in warm),
                tokens_per_second=tokens*1000/ms if ms else None,
                power_source=str(o.power) if o.power else None, joules_per_token=per_token)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--causal", help="local Qwen3-0.6B directory for a causal comparison")
    parser.add_argument("--power", type=Path, help="optional hwmon power input in microwatts")
    parser.add_argument("--prompt", default="Write a C function that returns the larger of two integers. Code only.")
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--repeat", type=int, default=4, help="timed repetitions after warmup")
    parser.add_argument("-n", type=int, default=64)
    parser.add_argument("--device", choices=["cpu", "cuda", "cuda-compact"], default="cuda")
    o = parser.parse_args()
    o.device = "--" + o.device
    if not 1 <= o.repeat <= 999 or not 1 <= o.n <= 256:
        parser.error("invalid sample count or length")
    if o.power:
        int(o.power.read_text())
    jobs = []
    if o.causal:
        jobs.append(("causal", o.causal, ["--mode", "ar"]))
    for label, model in (("mdlm", "qwen3-mdlm:0.6b"), ("block", "qwen3-bd3lm:0.6b"),
                         ("block-q4", "qwen3-diffusion:0.6b")):
        jobs.append((label, model, ["--steps", str(o.steps)]))
    for job in jobs:
        print(json.dumps(measure(o, *job)), flush=True)


if __name__ == "__main__":
    main()
