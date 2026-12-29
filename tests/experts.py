"""Metadata-only fixtures. Pass a Qwen4 profile to check live CUDA routing."""
import json
from pathlib import Path
import struct
import sys
import tempfile

from support import cli, gguf_string


def inspect(*args):
    return json.loads(cli("-j", "inspect", "--experts", *args, timeout=600).stdout)


with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    path = folder/"model.gguf"
    data = struct.pack("<4sIQQ", b"GGUF", 3, 2, 1)
    data += gguf_string("test.expert_used_count") + struct.pack("<II", 4, 2)
    for layer, width in ((1, 4), (3, 6)):
        data += gguf_string(f"blk.{layer}.ffn_gate_inp.weight") + struct.pack("<IQQIQ", 2, 32, width, 0, 0)
    path.write_bytes(data)
    expected = [dict(layer=l, count=w, experts=list(range(w))) for l,w in ((1,4), (3,6))]
    assert inspect(path) == dict(top_k=2, layers=expected)
    assert inspect("--layer", "3", path)["layers"] == expected[1:]
    for flags in (("--layer", "0"), ("--layer", "1", "--expert", "4"), ("--limit", "-1"),
                  ("--usage", "--trace"), ("--expert", "6"), ("--tool-calls",),
                  ("--chat", "-", "--cap", "tools", "--tool-calls"), ("--chat", "-", "--ids", "1"),
                  ("--chat", "-", "--file", "-"), ("--chat", "-"),
                  ("--min-hits", "1"), ("--pairs", "--min-hits", "0"), ("--pairs", "--sort", "bad"),
                  ("--phase", "decode"), ("--phase", "invalid"), ("--generate", "8192"),
                  ("-n", "0"), ("--generate", "2", "-n", "2"), ("--expert-mass", "80"),
                  ("--suggest-drop", "1"), ("--suggest-drop", "1", "--vocab", "han"),
                  ("--suggest-drop", "0", "--vocab", "han", "--prompt", "test")):
        cli("inspect", path, "--experts", *flags, ok=False)
    for spec in ("1:0-3", "1:2-1", "3:6", "0:1", "1:1,1:1", "1:1,", "-1", "2x"):
        assert "Invalid --drop-experts" in cli("inspect", "--experts", "--drop-experts", spec, path, ok=False).stderr
    path.write_bytes(data[:-1])
    cli("inspect", "--experts", path, ok=False)
    cfg = dict(num_hidden_layers=2, num_experts=8, num_experts_per_tok=2, exuo_experts_per_layer=[4,6])
    (folder/"config.json").write_text(json.dumps(dict(text_config=cfg)))
    assert [r["count"] for r in inspect(folder)["layers"]] == [4,6]
    (folder/"vocab.json").write_text(json.dumps({"A": 0, "B": 1, "C": 8192}))
    for spec in ("", "1-", "-2", "0x1", "0,1,", "9-3", "0-8192", "2", "8193"):
        assert "Use --ids" in cli("inspect", "--experts", "--ids", spec, folder, ok=False).stderr
    assert "No tools markers" in cli("inspect", "--experts", "--cap", "tools", folder, ok=False).stderr
    cli("inspect", "--experts", "--cap", "tools", folder, "--suggest-drop", "1",
        "--vocab", "han", "--ids", "1", ok=False)
    cfg["exuo_experts_per_layer"] = [3]
    (folder/"config.json").write_text(json.dumps(cfg))
    cli("inspect", "--experts", folder, ok=False)

if len(sys.argv)>1:
    request = "tests/data/qwen4-tool-history.json"
    args = ["--expert-trace", sys.argv[1], "--cuda", "--chat", request, "--layer", "1"]
    calls = inspect(*args, "--tool-calls")
    assert calls["chat_template"] == "qwen4"
    assert len(calls["routes"]) == calls["tool_positions"] > 2
    assert calls["prefix_tokens"] < calls["routes"][0]["position"]
    body = "".join(r["text"] for r in calls["routes"])
    assert body.startswith("<tool_call>") and body.endswith("</tool_call>")
    assert "<function=weather>" in body and "Paris" in body and "17 C" not in body
    assert body.count("<tool_call>") == 1
    whole = inspect(*args)
    assert sum(r["text"] == "<tool_call>" for r in whole["routes"]) == 2
    start = calls["routes"][0]["position"]
    assert whole["routes"][start:start+calls["tool_positions"]] == calls["routes"]
    tools = json.loads(cli("inspect", "--cap", "tools", "-j", sys.argv[1]).stdout)["capabilities"][0]
    auto = inspect("--cap", "tools", sys.argv[1], "--cuda", "--layer", "0")
    assert auto["synthetic"] and auto["marker_positions"] == tools["markers"] > 0
    assert sum(r["hits"] for r in auto["layers"][0]["experts"]) == tools["markers"] * auto["top_k"]
    ids = ",".join("32," + str(t["id"]) for t in tools["tokens"])
    args = ["--expert-trace", sys.argv[1], "--cuda", "--ids", ids, "--layer", "0"]
    filtered = inspect("--cap", "tools", *args)
    assert not filtered["synthetic"] and filtered["marker_positions"] == tools["markers"]
    assert filtered["routes"] == inspect(*args)["routes"][1::2]
    prompt="The capital of Spain is"
    trace = json.loads(cli("inspect", "-j", "--expert-report", sys.argv[1], "--cuda",
                           "--prompt", prompt, "-n", "4", timeout=600).stdout)
    assert 0 < trace["generated_tokens"] <= 4
    routes = trace["trace"]["routes"]
    assert len(routes) == trace["positions"]*40
    assert trace["positions"] == trace["prompt_tokens"]+len(trace["generated"])
    for i, row in enumerate(routes):
        assert row["position"] == i//40 and row["layer"] == row["visit"] == i%40
        assert abs(sum(e["weight"] for e in row["experts"])-1)<1e-6
        if row["phase"] == "decode":
            assert row["token"] == trace["generated"][i//40-trace["prompt_tokens"]]["id"]
    for l, layer in enumerate(trace["usage"]["layers"]):
        sizes = [len(row["experts"]) for row in routes[l::40]]
        assert sum(e["hits"] for e in layer["experts"]) == sum(sizes)
        pairs = trace["pairs"]["layers"][l]["pairs"]
        assert sum(p["hits"] for p in pairs) == sum(n*(n-1)//2 for n in sizes)
        if l<39:
            following = [len(row["experts"]) for row in routes[l+1::40]]
            edge = trace["transitions"]["layers"][l]
            assert edge["next_layer"] == l+1
            assert sum(p["hits"] for p in edge["pairs"]) == sum(a*b for a,b in zip(sizes,following))
    special = json.loads(cli("inspect", "-j", "--special", sys.argv[1]).stdout)["tokens"][0]["id"]
    probe = inspect(sys.argv[1], "--cuda", "--ids", f"{special},32-33,{special}", "--vocab", "id:35", "--layer", "0")
    assert sum(r["hits"] for r in probe["experts"]) == 4*probe["top_k"]
    assert sum(r["selected"] for r in probe["experts"]) == 2*probe["top_k"]
    report = inspect(sys.argv[1], "--cuda", "--prompt", "Hello 汉字 мир नमस्ते", "--vocab", "latin")
    hits = {}
    for row in report["experts"]:
        assert row["hits"] == sum(row["groups"].values()) == sum(t["hits"] for t in row["tokens"])
        assert row["selected"] == sum(t["hits"] for t in row["tokens"] if t["group"] in ("latin","special"))
        hits[row["layer"]] = hits.get(row["layer"],0)+row["hits"]
    assert len(hits)==40 and hits[0]>0 and len(set(hits.values()))==1
    pruned = inspect(sys.argv[1], "--cuda", "--prompt", "Hello 汉字 мир नमस्ते", "--expert-top", "4",
                     "--drop-experts", "0:0-127", "--layer", "0")
    assert pruned["top_k"]==4 and sum(t["hits"] for t in pruned["experts"])==hits[0]//2
    assert not any(t["hits"] for t in pruned["experts"][:128])
    assert hits[0]%report["top_k"]==0 and any(row["selected"]<row["hits"] for row in report["experts"])
    args = [sys.argv[1], "--cuda", "--prompt", "Hello 汉字 мир नमस्ते"]
    suggested = inspect(*args, "--vocab", "latin", "--suggest-drop", "1")
    expected = {f"{r['layer']}:{r['expert']}" for r in report["experts"] if r["hits"] and not r["selected"]}
    assert suggested["count"] == len(expected) > 0
    assert set(suggested["drop_experts"].split(",")) == expected
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"drop"
        path.write_text(suggested["drop_experts"]+"\n")
        masked = inspect(*args, "--drop-experts", "@"+str(path))
        assert not any(r["hits"] for r in masked["experts"] if f"{r['layer']}:{r['expert']}" in expected)
print("Expert inventory and layer selection passed")
