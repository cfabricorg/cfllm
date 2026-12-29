"""Check wait attribution without a GPU or a saved Nsight Systems trace."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import runpy
import sqlite3

tools = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/thor-waits.py"))
stream_waits = tools["stream_waits"]
rows = [
    (0, 4, "cf_attention", 4),
    (5, 10, "cf_bf16", 2304), (25, 30, "cf_attention", 4),
    (33, 40, "cf_prefill8", 2336), (43, 48, "cf_qrope", 144),
    (50, 60, "cf_attention", 32),
    (62, 70, "cf_prefill", 2464), (72, 75, "cf_qscore16", 1),
    (76, 80, "cf_qscoretile", 2), (81, 85, "cf_qrope", 72),
    (90, 95, "cf_attention", 128),
    (95, 96, "cf_split8", 2336), (97, 98, "cf_attention", 32),
    # Unrelated work and partial trace windows break the chain.
    (98, 99, "cf_prefill", 2336), (99, 100, "cf_hcdown", 260),
    (101, 102, "cf_attention", 16), (103, 105, "cf_prefill", 2336),
]
assert list(tools["attention_intervals"](rows)) == [(15, 0), (10, 5), (20, 11), (1, 0)]
# Start at the end of the PLE key/value grid. Count a CPU-only update
# and a CUDA update including the wait and any host retries. Exclude
# interrupted chains, wrong grid sizes and incomplete captures.
ple = [
    (0, 2, "cf_split4", 2560), (9, 10, "cf_hcdown", 260),
    (11, 12, "cf_split8", 5120), (16, 18, "cf_ple", 64), (21, 22, "cf_hcfull", 130),
    (23, 24, "cf_prefill6", 2560), (25, 27, "cf_ple", 64), (28, 29, "cf_hcdown8", 260),
    (30, 31, "cf_split8", 2560), (32, 33, "cf_hcfull", 130),
    (34, 35, "cf_bf16", 2560), (36, 37, "cf_gate", 8), (38, 39, "cf_hcdown", 260),
    (40, 41, "cf_split8", 5120), (42, 43, "cf_ple", 64),
]
assert list(tools["ple_intervals"](ple)) == [(7, 0), (9, 2), (4, 2)]
# Paired four-token grids keep four channels per block. Eight-token
# grids cover the same channels twice, once per group of four tokens.
for kernel, grid, small in (("cf_split4", 2336, 16), ("cf_split8", 4672, 64)):
    trace = [(0, 2, kernel, grid), (3, 5, "cf_qrope", 72), (6, 8, "cf_attention", 16),
             (8, 9, "cf_hctiled", 128), (9, 10, kernel, small), (11, 12, "cf_tiled", 192)]
    assert list(tools["attention_intervals"](trace)) == [(4, 2)]
    with redirect_stdout(StringIO()) as output:
        tools["report"](trace, 10)
    assert "cf_tiled[qkvz]" in output.getvalue()
# The mixer up projection and QKV can both use a 128-block packed grid.
for producer in ("cf_hcdown", "cf_hcdown8", "cf_hcfull"):
    blocks = 130 if producer == "cf_hcfull" else 260
    trace = [(0, 1, producer, blocks), (2, 3, "cf_tiled", 128),
             (4, 5, "cf_hcmix", 128), (6, 7, "cf_split8", 32),
             (8, 9, "cf_tiled", 128), (10, 11, "cf_tiled", 64)]
    with redirect_stdout(StringIO()) as output:
        tools["report"](trace, 10)
    for label in ("mixer-up", "qkv", "z"):
        assert f"cf_tiled[{label}]" in output.getvalue()
    fused = [(0, 1, producer, blocks), (2, 3, "cf_hctiled", 128), (4, 5, "cf_tiled", 192)]
    with redirect_stdout(StringIO()) as output:
        tools["report"](fused, 10)
    assert "cf_tiled[qkvz]" in output.getvalue()
with sqlite3.connect(":memory:") as db:
    db.executescript("""
        CREATE TABLE StringIds(id, value);
        INSERT INTO StringIds VALUES
            (1, 'cuLaunchKernel'), (2, 'cuStreamSynchronize'), (3, 'cuGraphLaunch');
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(correlationId, start);
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
            (1, 10), (2, 30), (3, 60), (4, 90), (5, 120);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(globalTid, nameId, correlationId, start, end);
        INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES
            (1, 1, 1, 1, 3), (1, 1, 2, 4, 6),
            (2, 2, 6, 7, 9), (1, 2, 7, 8, 50), (1, 2, 8, 51, 53),
            (1, 1, 3, 55, 56), (1, 3, 4, 57, 59), (1, 2, 9, 61, 110),
            (1, 1, 5, 111, 114), (1, 2, 10, 142, 145);
    """)
    # Two queued launches, a different thread, a repeated wait, a graph
    # and a wait entered after its grid started.
    launches = {}
    waits = stream_waits(db, launches)
    assert waits == {30: (8, 50), 120: (142, 145)}
    assert launches[60] == (1, 55, 56)
    # First wait overlaps a kernel. The last wait starts late and its
    # next kernel starts while the host is still in the launch call.
    launches[150] = (1, 147, 155)
    launches[170] = (2, 165, 166)
    waits[150] = (156, 162)
    spans = [(30, 48), (60, 65), (90, 95), (120, 140), (150, 160), (170, 175)]
    assert list(tools["relaunch_gaps"](spans, waits, launches)) == [
        (0, 2, 5, 1, 4), (2, 3, 2, 3, 0)]
print("CUDA stream wait attribution passed")
