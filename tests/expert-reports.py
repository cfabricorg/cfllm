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
usage, one = next(reports), next(reports)
layer = usage["layers"][0]
assert layer["active"] == [0,1,2] and layer["unobserved"] == [3] and layer["masked"] == [4]
assert layer["decisions"] == 4 and [e["expert"] for e in layer["experts"]] == [0,2,1]
assert one["layers"][0]["experts"] == layer["experts"][1:2]
for layer in usage["layers"]:
    assert abs(sum(e["share"] for e in layer["experts"])-1)<1e-6
    for e in layer["experts"]:
        routes = [r for r in full["routes"] if r["layer"] == layer["layer"]
                  and e["expert"] in [v["id"] for v in r["experts"]]]
        assert e["hits"] == len(routes) == e["prompt_hits"]+e["decode_hits"]
        assert e["first"] == sum(r["experts"][0]["id"]==e["expert"] for r in routes)
        assert e["coverage"] == len(routes)/layer["decisions"]
        assert e["selected"] == sum(r["selected"] for r in routes) == e["hits"]-e["discarded"]
        assert e["special"] == sum(r["group"]=="special" for r in routes)
pairs, anchored = next(reports), next(reports)
assert pairs["kind"] == "coactivation"
choices = pairs["layers"][0]["pairs"]
assert [(p["a"], p["b"], p["hits"]) for p in choices] == [(0,2,2),(0,1,1),(1,2,1)]
assert choices[0]["jaccard"] == 0.5 and abs(choices[0]["lift"]-8/9)<1e-6
assert abs(choices[1]["p_b_given_a"]-1/3)<1e-6 and choices[1]["p_a_given_b"] == 0.5
assert anchored["layers"][0]["matched"] == 1
assert [(p["a"],p["b"]) for p in anchored["layers"][0]["pairs"]] == [(2,0)]
transitions, anchored = next(reports), next(reports)
assert transitions["kind"] == "next_layer"
edge, = transitions["layers"]
assert (edge["layer"],edge["next_layer"],edge["decisions"]) == (1,3,4)
assert sum(p["hits"] for p in edge["pairs"]) == 4*2*2
assert any(p["a"] == p["b"] == 0 and p["hits"] == 3 for p in edge["pairs"])
assert anchored["layers"][0]["matched"] == 2
assert anchored["layers"][0]["pairs"][0]["a"] == 2
combined = next(reports)
for section, report in (("trace",full),("usage",usage),("pairs",pairs),("transitions",transitions)):
    assert all(report[k] == v for k,v in combined[section].items())
    assert combined["generated"] == report["generated"]
decode = next(reports)
assert decode["routes"] == full["routes"][4:]
assert decode["generated_tokens"] == decode["prompt_tokens"] == 2
assert [g["id"] for g in decode["generated"]] == [1,2]
assert all(r["phase"] == "decode" for r in decode["routes"])
loop = next(reports)
assert [(l["layer"],l["next_layer"],l["decisions"]) for l in loop["layers"]] == [
    (1,3,4),(3,1,2),(3,4,2)]
assert [sum(p["hits"] for p in l["pairs"]) for l in loop["layers"]] == [12,8,4]
assert list(reports) == []
print("Expert trace, normalized weights, usage and association scores passed")
