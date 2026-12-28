#!/usr/bin/env python3
"""Summarize complete profile-waits traces without adding overlapping clocks."""
import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict

MODES = ("short", "prefill", "prefill8", "prefill16", "decode", "verify2", "verify3", "verify", "longer")
NORMAL = {"prepare_encode", "commit", "host_wait", "readback", "gpu", "wall"}
GROUPS = {
    "experts": {"gate", "down"},
    "dense": {"linear", "qkv", "qkvBatch", "outBatch", "outBias", "qkvBias"},
    "attention": {"attention", "attention2", "attention8", "windowAttention", "merge", "rope"},
    "head": {"vocab", "vocabBatch", "winners"},
    "norm_route": {"rms", "route"},
}


def load(path):
    trials = defaultdict(dict)
    with open(path, newline="") as stream:
        for row in csv.DictReader(stream):
            trial = trials[row["mode"], int(row["trial"])]
            key = row["scope"], row["name"]
            us, count = float(row["total_us"]), int(row["calls"])
            if key in trial or not math.isfinite(us) or us < 0 or count < 1:
                raise ValueError(f"{path}: invalid or duplicate measurement {row}")
            trial[key] = (us, count)
    # Older captures predate the eight- and sixteen-token prompt passes.
    modes = set(MODES)
    if not any(mode in ("prefill8", "prefill16") for mode, _ in trials):
        modes -= {"prefill8", "prefill16"}
    if set(trials) != {(mode, n) for mode in modes for n in range(5)}:
        raise ValueError(f"{path}: incomplete or unexpected trial set")
    for (mode, _), trial in trials.items():
        normal = {name for scope, name in trial if scope == "normal"}
        stages = {name for scope, name in trial if scope == "stage"}
        expected = {"gate", "down", "rms", "route", "rope"}
        if not mode.startswith("prefill"):
            expected.add("winners")
        if (normal != NORMAL or ("split", "gpu") not in trial or not expected <= stages
                or stages - set.union(*GROUPS.values()) or trial["stage", "gate"][1] != 24):
            raise ValueError(f"{path}: invalid {mode} counters")
        yield mode, trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+")
    groups = defaultdict(list)
    for path in parser.parse_args().traces:
        for mode, trial in load(path):
            groups[mode].append(trial)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["mode", "scope", "name", "calls", "samples", "median_us", "min_us",
                  "max_us", "stage_pct", "modeled_2x"])
    for mode in MODES:
        if mode not in groups:
            continue
        trials = groups[mode]
        keys = set(trials[0])
        if any(set(t) != keys for t in trials):
            raise ValueError(f"{mode}: inconsistent pipelines")
        for t in trials:
            for group, members in GROUPS.items():
                values = [t[s, k] for s, k in keys if s == "stage" and k in members]
                t["group", group] = (sum(x for x, _ in values), sum(n for _, n in values))
            t["normal", "outside_gpu"] = (t["normal", "wall"][0] - t["normal", "gpu"][0], 1)
        for scope, name in sorted(trials[0]):
            values, calls = zip(*(t[scope, name] for t in trials))
            if len(set(calls)) != 1:
                raise ValueError(f"{mode}: inconsistent dispatch counts for {name}")
            pct = speed = ""
            if scope in ("stage", "group"):
                shares = [v / sum(t[s, k][0] for s, k in keys if s == "stage")
                          for v, t in zip(values, trials)]
                pct = round(100 * statistics.median(shares), 2)
                # Assume sampled proportions hold inside a normal command.
                speed = round(statistics.median(1 / (1 - 0.5 * f * t["normal", "gpu"][0]
                              / t["normal", "wall"][0]) for f, t in zip(shares, trials)), 3)
            out.writerow([mode, scope, name, calls[0], len(values),
                          round(statistics.median(values), 3), round(min(values), 3), round(max(values), 3), pct, speed])


if __name__ == "__main__":
    main()
