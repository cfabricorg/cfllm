"""Per-request routing data is editable, reloadable and independent of prompts."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

from support import root

sys.path.insert(0, str(root/"tools/router"))
from requests_data import Dataset


def storage(folder):
    config = dict(path="routes.jsonl", mode="review", pending="review.jsonl")
    active = folder/"routes.jsonl"
    pending = folder/"review.jsonl"
    data = Dataset(config, folder)
    pattern = SimpleNamespace(task="chat", tags={"python"}, signature="0123456789abcdef")
    model = "local::qwen4"
    assert not active.exists() and not pending.exists()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda i: data.record(pattern, model, .2, request_id=f"{i:032x}"), range(12)))
    assert not data.records() and data.stats()["pending"] == 12
    assert pending.stat().st_mode & 0o777 == 0o600
    assert data.rate("0"*32, .8)
    rows = [json.loads(line) for line in pending.read_text().splitlines()]
    assert len(rows) == 12 and len({r["id"] for r in rows}) == 12
    selected = next(r for r in rows if r["id"] == "0"*32)
    assert selected["score"] == .8 and selected["latency_ms"] == 200
    pending.write_text(json.dumps(selected))
    other = Dataset(config, folder)
    assert other.approve() == 1 and not other.approve()
    assert data.records() == [selected] and not pending.read_bytes()
    active.write_text("invalid\n")
    assert data.records() == [selected] and data.stats()["error"]
    try:
        Dataset(config, folder)
    except ValueError as e:
        assert "line 1" in str(e)
    else:
        raise AssertionError("accepted malformed data")
    active.unlink()
    assert data.records() == [] and not data.stats()["error"]
    data = Dataset(dict(path="routes.jsonl", max_rows=2), folder)
    active.write_text(json.dumps(dict(model=model, task="chat", tags=["python"], score=1)))
    data.record(pattern, model, 1)
    data.record(pattern, model, 2)
    assert len(active.read_text().splitlines()) == 2 and data.stats()["dropped"] == 1
    data = Dataset(dict(path="routes.jsonl", mode="read_only"), folder)
    before = active.read_bytes()
    data.record(pattern, model, 3)
    assert not data.rate(data.records()[-1]["id"], 0) and before == active.read_bytes()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        storage(Path(d))
    print("router dataset control passed")
