#!/usr/bin/env python3
"""Measure verified attention shapes locally. Write sourceable settings to stdout."""
import argparse
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys


def measure(binary, shape):
    env = dict(os.environ, CFLLM_Q4_MLX_TUNE="1", CFLLM_Q4_MLX_DECODE=shape,
               CFLLM_Q4_MLX_PREFILL=shape)
    output = subprocess.check_output([binary], env=env, text=True)
    samples = {}
    for line in output.splitlines():
        rows, length, us = line.split()
        samples[int(rows), int(length)] = float(us)
    return [statistics.geometric_mean(samples[n, length] for length in (512, 2048, 4096))
            for n in (1, 8)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", default=3, type=int)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Expected at least one round")
    binary = Path(__file__).resolve().parents[1] / "build/q4-mlx-test"
    if not binary.is_file():
        parser.error("Run make build/q4-mlx-test first")
    shapes = [f"{heads}x{span}" for heads in (1, 2, 4) for span in (16, 32, 64)]
    timings = {shape: [] for shape in shapes}
    rng = random.Random(17)
    for r in range(args.rounds):
        rng.shuffle(shapes)
        for shape in shapes:
            pair = measure(binary, shape)
            timings[shape].append(pair)
            print(f"round {r+1} {shape} decode {pair[0]:.1f} us prefill {pair[1]:.1f} us",
                  file=sys.stderr, flush=True)
    for i, stage in enumerate(("DECODE", "PREFILL")):
        scores = {shape: statistics.median(pair[i] for pair in runs)
                  for shape, runs in timings.items()}
        best = min(scores, key=scores.get)
        # Keep the existing reduction order for small or noisy differences.
        if scores[best] >= 0.95 * scores["2x32"]:
            best = "2x32"
        print(f"export CFLLM_Q4_MLX_{stage}={best}")


if __name__ == "__main__":
    main()
