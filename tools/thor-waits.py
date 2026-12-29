#!/usr/bin/env python3
"""Attribute kernel gaps and host waits in a single-worker Nsight Systems SQLite trace."""
import argparse
import collections
from pathlib import Path
import sqlite3


def stream_waits(db, launches=None):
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
            if launches is not None and kernel is not None:
                launches[kernel] = (tid, start, end)
        elif op == "cuGraphLaunch":
            # A graph submission can represent many kernels.
            pending.pop(tid, None)
        else:
            last = pending.pop(tid, None)
            if last is not None:
                waits[last] = (start, end)
    return waits


def relaunch_gaps(rows, waits, launches):
    """Partition a gap only when the same thread waits then launches again."""
    for prev, current in zip(rows, rows[1:]):
        a, b = prev[:2]
        c = current[0]
        if a not in waits or a not in launches or c not in launches:
            continue
        enter, leave = waits[a]
        tid, submit, returned = launches[c]
        if tid != launches[a][0] or submit < leave:
            continue
        # A wait can begin before the previous kernel ends. The new
        # kernel can also start before its launch call returns.
        cuts = [b, *(min(c, max(b, t)) for t in (enter, leave, submit, returned)), c]
        yield tuple(end - start for start, end in zip(cuts, cuts[1:]))


def attention_intervals(rows):
    """Include any rotary and index kernels between target QKV and attention."""
    # Include the old four-output grids and the two-warp split8 grids.
    # The indexer adds pooled keys alone or both queries and keys.
    grids = {(8192 + 512 + 512 + extra) // width
             for extra in (0, 128, 640) for width in (2, 4)}
    start = None
    for a, b, name, grid in rows:
        if (name in ("cf_bf16", "cf_split4", "cf_split8") or name.startswith("cf_prefill")) and grid in grids:
            start, busy = b, 0
        elif start is not None:
            if name in ("cf_qrope", "cf_qscore", "cf_qscore16", "cf_qscoretile"):
                busy += b - a
                continue
            if name == "cf_attention":
                yield a - start, busy
            start = None


def ple_intervals(rows):
    """Include the optional convolution grid and both host gaps up to the mixer."""
    for i, (_, end, name, grid) in enumerate(rows):
        # 8192 key and 2048 value channels. Split8 covers each strip twice.
        if name == "cf_split8":
            if grid != 5120:
                continue
        elif grid != 2560 or (name not in ("cf_split4", "cf_bf16") and not name.startswith("cf_prefill")):
            continue
        next_grid = i + 1
        busy = 0
        if next_grid < len(rows) and rows[next_grid][2] == "cf_ple":
            start, stop = rows[next_grid][:2]
            busy = stop - start
            next_grid += 1
        if next_grid < len(rows) and rows[next_grid][2] in ("cf_hcdown", "cf_hcdown8", "cf_hcfull"):
            yield rows[next_grid][0] - end, busy


def report(rows, limit, waits=None, launches=None):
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
            if grid == 128 and last in ("cf_hcdown", "cf_hcdown8", "cf_hcfull"):
                tag = "mixer-up"
            elif last in ("cf_hcmix", "cf_hctiled", "cf_bf16[16]", "cf_split4[16]",
                          "cf_split8[32]", "cf_split8[64]") or (
                    last and last.startswith("cf_prefill") and last.endswith("[16]")):
                tag = {128: "qkv", 192: "qkvz"}.get(grid, grid)
            elif grid == 64 and last == "cf_tiled[qkv]":
                tag = "z"
            name += f"[{tag}]"
        elif name in ("cf_split4", "cf_split8"):
            # Use the producer to distinguish equal-sized output grids.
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
    for label, collect in (("target QKV to attention", attention_intervals),
                           ("PLE projection to mixer", ple_intervals)):
        intervals = list(collect(rows))
        if not intervals:
            continue
        elapsed = sum(total for total, _ in intervals)
        active = sum(work for _, work in intervals)
        print(f"{len(intervals)} {label} intervals, {elapsed/1e6:.3f} ms total, "
              f"{active/1e6:.3f} ms running, {(elapsed-active)/1e6:.3f} ms between kernels")
    for name, ns in busy.most_common(limit):
        print(f"{ns/1e6:9.3f} ms  {name}")
    print("Gaps include host work, faults, scheduling and any non-kernel device activity.")
    for key, ns in gaps.most_common(limit):
        print(f"{ns/1e6:9.3f} ms  {calls[key]:6d} gaps  {ns/1e3/calls[key]:8.2f} us mean  {key}")
    if waits is not None:
        print(f"{sum(counts.values())} matched stream waits, {sum(waiting.values())/1e6:.3f} ms "
              f"on host, {sum(tail.values())/1e6:.3f} ms after the final kernel")
        if launches:
            parts = list(relaunch_gaps(rows, waits, launches))
            if parts:
                labels = ("before wait", "in wait", "before launch", "in launch", "after launch returned")
                totals = [sum(column)/1e6 for column in zip(*parts)]
                print(f"{len(parts)} same-thread relaunch gaps, {sum(totals):.3f} ms total, " +
                      ", ".join(f"{ms:.3f} ms {label}" for ms, label in zip(totals, labels)))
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
        tables = {name for name, in db.execute("SELECT name FROM sqlite_master")}
        if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
            parser.error("no CUDA kernels in this export, check --trace=cuda and capture buffer flushing")
        streams = db.execute("""SELECT DISTINCT globalPid,deviceId,contextId,streamId
                                FROM CUPTI_ACTIVITY_KIND_KERNEL""").fetchall()
        if len(streams) != 1:
            parser.error("profile one worker on a single CUDA stream")
        if "PROCESSES" in tables:
            process = db.execute("SELECT pid FROM PROCESSES WHERE globalPid=?", (streams[0][0],)).fetchone()
            if process:
                print(f"CUDA process PID {process[0]}")
        rows = db.execute("""SELECT k.start,k.end,s.value,k.gridX FROM CUPTI_ACTIVITY_KIND_KERNEL k
                             JOIN StringIds s ON k.shortName=s.id ORDER BY k.start""").fetchall()
        if "CUPTI_ACTIVITY_KIND_SYNCHRONIZATION" in tables:
            count, = db.execute("SELECT count(*) FROM CUPTI_ACTIVITY_KIND_SYNCHRONIZATION").fetchone()
            print(f"Whole trace has {len(rows)} kernels and {count} synchronization records")
        if args.waits and "CUPTI_ACTIVITY_KIND_RUNTIME" not in tables:
            parser.error("--waits needs CUDA API events in CUPTI_ACTIVITY_KIND_RUNTIME")
        launches = {}
        waits = stream_waits(db, launches) if args.waits else None
    rows = rows[args.skip:][:args.take]
    if args.decode:
        first = next((i for i, row in enumerate(rows) if row[2] == "cf_peaks"), None)
        if first is None:
            parser.error("no cf_peaks found after skip, use a named greedy trace")
        rows = rows[first+1:]
    if not rows:
        parser.error("no kernels in the requested range")
    report(rows, args.top, waits, launches)


if __name__ == "__main__":
    main()
