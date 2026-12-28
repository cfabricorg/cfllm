#!/usr/bin/env python3
"""Attribute kernel gaps and host waits in a single-worker Nsight Systems SQLite trace."""
import argparse
import collections
from pathlib import Path
import sqlite3


def stream_waits(db):
    # A worker may submit several grids before waiting. Correlate by
    # submission order, even when the last grid starts after the wait.
    pending = {}
    waits = {}
    for tid, op, start, end, kernel in db.execute("""
            SELECT a.globalTid, s.value, a.start, a.end, k.start
            FROM CUPTI_ACTIVITY_KIND_RUNTIME a
            JOIN StringIds s ON s.id=a.nameId
            LEFT JOIN CUPTI_ACTIVITY_KIND_KERNEL k ON k.correlationId=a.correlationId
            WHERE s.value IN ('cuLaunchKernel','cuStreamSynchronize','cuGraphLaunch')
            ORDER BY a.start"""):
        if op == "cuLaunchKernel":
            pending[tid] = kernel
        elif op == "cuGraphLaunch":
            # A graph submission can represent many kernels.
            pending.pop(tid, None)
        else:
            last = pending.pop(tid, None)
            if last is not None:
                waits[last] = (start, end)
    return waits


def attention_intervals(rows):
    """Include any rotary and index kernels between target QKV and attention."""
    # Four outputs per block. The indexer can add just its pooled keys
    # (128 rows) or both the queries and keys (640 rows).
    grids = {(8192 + 512 + 512 + extra) // 4 for extra in (0, 128, 640)}
    start = None
    for a, b, name, grid in rows:
        if (name == "cf_bf16" or name.startswith("cf_prefill")) and grid in grids:
            start, busy = b, 0
        elif start is not None:
            if name in ("cf_qrope", "cf_qscore", "cf_qscore16", "cf_qscoretile"):
                busy += b - a
                continue
            if name == "cf_attention":
                yield a - start, busy
            start = None


def report(rows, limit, waits=None):
    busy = collections.Counter()
    gaps = collections.Counter()
    calls = collections.Counter()
    waiting = collections.Counter()
    counts = collections.Counter()
    tail = collections.Counter()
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
        if waits is not None and a in waits:
            enter, leave = waits[a]
            counts[name] += 1
            waiting[name] += leave - enter
            tail[name] += max(0, leave - max(b, enter))
        if last:
            key = f"{last} -> {name}"
            gaps[key] += a - end
            calls[key] += 1
        last, end = name, b
    print(f"{len(rows)} kernels, {(end-start)/1e6:.3f} ms span, "
          f"{sum(busy.values())/1e6:.3f} ms running, {sum(gaps.values())/1e6:.3f} ms between kernels")
    intervals = list(attention_intervals(rows))
    if intervals:
        elapsed = sum(total for total, _ in intervals)
        active = sum(work for _, work in intervals)
        print(f"{len(intervals)} target QKV to attention intervals, {elapsed/1e6:.3f} ms total, "
              f"{active/1e6:.3f} ms running, {(elapsed-active)/1e6:.3f} ms between kernels")
    for name, ns in busy.most_common(limit):
        print(f"{ns/1e6:9.3f} ms  {name}")
    print("Gaps include host work, faults, scheduling and any non-kernel device activity.")
    for key, ns in gaps.most_common(limit):
        print(f"{ns/1e6:9.3f} ms  {calls[key]:6d} gaps  {ns/1e3/calls[key]:8.2f} us mean  {key}")
    if waits is not None:
        print(f"{sum(counts.values())} matched stream waits, {sum(waiting.values())/1e6:.3f} ms "
              f"on host, {sum(tail.values())/1e6:.3f} ms after the final kernel")
        print("Host waits overlap device work. Grouped by last launch before the wait.")
        for name, ns in waiting.most_common(limit):
            print(f"{ns/1e6:9.3f} ms  {counts[name]:6d} waits  {tail[name]/1e6:8.3f} ms tail  {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--skip", type=int, default=0, help="skip N initial kernels before locating prefill")
    parser.add_argument("--take", type=int, help="select N kernels after --skip and before --decode")
    parser.add_argument("--decode", action="store_true", help="start after the first greedy head reduction")
    parser.add_argument("--waits", action="store_true", help="attribute cuStreamSynchronize calls to direct launches")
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
        if args.waits and not db.execute("SELECT 1 FROM sqlite_master WHERE name='CUPTI_ACTIVITY_KIND_RUNTIME'").fetchone():
            parser.error("--waits needs CUDA API events in CUPTI_ACTIVITY_KIND_RUNTIME")
        waits = stream_waits(db) if args.waits else None
    rows = rows[args.skip:][:args.take]
    if args.decode:
        first = next((i for i, row in enumerate(rows) if row[2] == "cf_peaks"), None)
        if first is None:
            parser.error("no cf_peaks found after skip, use a named greedy trace")
        rows = rows[first+1:]
    if not rows:
        parser.error("no kernels in the requested range")
    report(rows, args.top, waits)


if __name__ == "__main__":
    main()
