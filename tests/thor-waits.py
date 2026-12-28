"""Check wait attribution without a GPU or a saved Nsight Systems trace."""
from pathlib import Path
import runpy
import sqlite3

stream_waits = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/thor-waits.py"))["stream_waits"]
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
    assert stream_waits(db) == {30: (8, 50), 120: (142, 145)}
print("CUDA stream wait attribution passed")
