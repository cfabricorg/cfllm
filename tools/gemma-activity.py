#!/usr/bin/env python3
"""Report Gemma calibration coverage using only aggregate counts."""
import argparse
import array
import math
import struct
import sys


def report(path, keep):
    header = struct.Struct("<8sQQII32s")
    with open(path, "rb") as f:
        magic, size, rows, width, layers, sample = header.unpack(f.read(header.size))
        if (magic != b"CF4STAT1" or not rows or layers != 60 or
                not 0 < width <= 21504 or width % 256):
            raise ValueError("invalid activity header")
        counts = array.array("Q")
        counts.fromfile(f, 262144)
        if sys.byteorder != "little":
            counts.byteswap()
        if sum(counts) != rows:
            raise ValueError("token counts differ from evaluated row count")
        total = min(width, max(256, round(width * keep / 256) * 256))
        print(f"parent sample {sample.hex()}  {size} bytes  {rows} evaluated rows")
        print(f"{sum(bool(x) for x in counts)} unique input IDs, "
              f"most frequent 1024 cover {sum(sorted(counts, reverse=True)[:1024])/rows:.2%}")
        channels, blocks = [], []
        for layer in range(layers):
            a = array.array("f")
            a.fromfile(f, 21504)
            if sys.byteorder != "little":
                a.byteswap()
            a = a[:width]
            energy = sum(a)
            if not math.isfinite(energy) or energy <= 0 or min(a) < 0:
                raise ValueError(f"invalid activity in layer {layer}")
            grouped = [sum(a[i:i+256]) for i in range(0, width, 256)]
            channels.append(sum(sorted(a, reverse=True)[:total]) / energy)
            blocks.append(sum(sorted(grouped, reverse=True)[:total//256]) / energy)
        if f.read(1):
            raise ValueError("unexpected trailing data")
        for label, scores in [("channels", channels), ("whole blocks", blocks)]:
            print(f"{total}/{width} by {label} retains mean {sum(scores)/layers:.2%}, "
                  f"worst layer {min(scores):.2%} of squared GeGLU activity")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile")
    parser.add_argument("--keep", type=float, default=.75)
    args = parser.parse_args()
    if not 0 < args.keep <= 1:
        parser.error("--keep must be in (0, 1]")
    report(args.profile, args.keep)
