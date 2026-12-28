#!/usr/bin/env python3
"""Summarize CFLLM_METAL_TRACE verification records by actual width."""
import csv
import fileinput
import sys
from collections import Counter, defaultdict


def summarize(lines):
    widths = defaultdict(Counter)
    for line in lines:
        if not line.startswith("Metal verify "):
            continue
        record = dict(field.split("=", 1) for field in line.split()[2:])
        rows, useful, offered, us = (int(record[k]) for k in ("rows", "useful", "offered", "us"))
        if not (1 <= useful <= rows <= offered + 1 and us >= 0):
            raise ValueError(f"invalid verification record: {line.strip()}")
        widths[rows].update(calls=1, useful=useful, us=us, accepted=useful-1,
                            rejected=rows-useful, skipped=offered+1-rows)
    if not widths:
        raise ValueError("no Metal verify records")
    for rows, s in sorted(widths.items()):
        yield (rows, s["calls"], s["useful"], s["accepted"], s["rejected"], s["skipped"],
               round(s["us"]/s["useful"]/1000, 3))


if __name__ == "__main__":
    writer = csv.writer(sys.stdout)
    writer.writerow(("rows", "calls", "useful", "accepted", "rejected", "skipped_guesses", "ms_per_useful"))
    try:
        writer.writerows(summarize(fileinput.input()))
    except (ValueError, KeyError) as error:
        sys.exit(str(error))
