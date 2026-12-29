"""Cross-check deterministic router summaries against individual routes."""
import json
import subprocess
import sys

lines = subprocess.check_output([sys.argv[1]], text=True).splitlines()
reports = iter(map(json.loads, lines))
full, focus = next(reports), next(reports)
assert full["matched"] == 8 and full["positions"] == 4
assert [(r["position"], r["layer"], r["visit"]) for r in full["routes"]] == [
    (i, layer, visit) for i in range(4) for visit, layer in enumerate((1, 3))]
for r in full["routes"]:
    assert abs(sum(e["weight"] for e in r["experts"])-1) < 1e-6
    assert r["selected"] == (r["token"] != 2)
assert focus["matched"] == 3 and focus["routes"] == full["routes"][2:3]
decode = next(reports)
assert decode["routes"] == full["routes"][4:]
assert decode["generated_tokens"] == decode["prompt_tokens"] == 2
assert [g["id"] for g in decode["generated"]] == [1,2]
assert all(r["phase"] == "decode" for r in decode["routes"])
assert list(reports) == []
print("Expert trace ordering, weights and filters passed")
