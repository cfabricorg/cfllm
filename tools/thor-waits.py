#!/usr/bin/env python3
"""Attribute gaps between kernels in a single-worker Nsight Systems SQLite trace."""
import argparse
import collections
from pathlib import Path
import sqlite3


def report(rows, limit):
    busy = collections.Counter()
    gaps = collections.Counter()
    calls = collections.Counter()
    start = end = rows[0][0]
    last = None
    for a, b, name, grid in rows:
        if b < a or a < end:
            raise ValueError("expected ordered, non-overlapping kernels on one stream")
        if "prefill" in name or "bf16" in name:
            name += f"[{grid}]"
        elif name == "cf_tiled":
            # Asynchronous DeltaNet submits the two small projections
            # after mixing and before the packed weights.
            tag = grid
            if grid == 128 and last == "cf_hcdown":
                tag = "mixer-up"
            elif last in ("cf_hcmix", "cf_bf16[16]") or (
                    last and last.startswith("cf_prefill") and last.endswith("[16]")):
                tag = {128: "qkv", 192: "qkvz"}.get(grid, grid)
            elif grid == 64 and last == "cf_tiled[qkv]":
                tag = "z"
            name += f"[{tag}]"
        elif name == "cf_split8":
            # All split projections have the same grid. The last kernel
            # distinguishes the consumers in a Qwen4 decode trace.
            tag = {"cf_gate": "delta-out", "cf_attention": "attn-out",
                   "cf_attnmerge": "attn-out", "cf_swiglu": "draft-down",
                   "cf_replay": "draft-context"}.get(last, grid)
            name += f"[{tag}]"
        busy[name] += b - a
        if last:
            key = f"{last} -> {name}"
            gaps[key] += a - end
            calls[key] += 1
        last, end = name, b
    print(f"{len(rows)} kernels, {(end-start)/1e6:.3f} ms span, "
          f"{sum(busy.values())/1e6:.3f} ms running, {sum(gaps.values())/1e6:.3f} ms between kernels")
    for name, ns in busy.most_common(limit):
        print(f"{ns/1e6:9.3f} ms  {name}")
    print("Gaps include host work, faults, scheduling and any non-kernel device activity.")
    for key, ns in gaps.most_common(limit):
        print(f"{ns/1e6:9.3f} ms  {calls[key]:6d} gaps  {ns/1e3/calls[key]:8.2f} us mean  {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--skip", type=int, default=0, help="skip N initial kernels before locating prefill")
    parser.add_argument("--take", type=int, help="select N kernels after --skip and before --decode")
    parser.add_argument("--decode", action="store_true", help="start after the first greedy head reduction")
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()
    if args.skip < 0 or args.top < 1 or (args.take is not None and args.take < 1):
        parser.error("expected a nonnegative skip count and positive take and top counts")
    with sqlite3.connect(args.trace.resolve().as_uri() + "?mode=ro", uri=True) as db:
        streams = db.execute("""SELECT DISTINCT globalPid,deviceId,contextId,streamId
                                FROM CUPTI_ACTIVITY_KIND_KERNEL""").fetchall()
        if len(streams) != 1:
            parser.error("profile one worker on a single CUDA stream")
        rows = db.execute("""SELECT k.start,k.end,s.value,k.gridX FROM CUPTI_ACTIVITY_KIND_KERNEL k
                             JOIN StringIds s ON k.shortName=s.id ORDER BY k.start""").fetchall()
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='CUPTI_ACTIVITY_KIND_SYNCHRONIZATION'").fetchone():
            count, = db.execute("SELECT count(*) FROM CUPTI_ACTIVITY_KIND_SYNCHRONIZATION").fetchone()
            print(f"Whole trace has {len(rows)} kernels and {count} synchronization records")
    rows = rows[args.skip:][:args.take]
    if args.decode:
        first = next((i for i, row in enumerate(rows) if row[2] == "cf_peaks"), None)
        if first is None:
            parser.error("no cf_peaks found after skip, use a named greedy trace")
        rows = rows[first+1:]
    if not rows:
        parser.error("no kernels in the requested range")
    report(rows, args.top)


if __name__ == "__main__":
    main()
