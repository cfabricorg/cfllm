"""Script decoding and stable ID selection without weights or a network."""
import json
from pathlib import Path
import struct
import tempfile

from support import cli, gguf_string


def read(*args):
    return json.loads(cli("inspect", *args, "-j").stdout)


with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    words = ["<s>", "▁Latin", "мир", "漢字", "भारत", "日本ご", "বাংলা", "?", "</s>", "<0x8A>"]
    types = [3, 1, 1, 1, 1, 1, 1, 1, 1, 6]
    data = struct.pack("<4sIQQ", b"GGUF", 3, 0, 3)
    data += gguf_string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(words))
    data += b"".join(map(gguf_string, words))
    data += gguf_string("tokenizer.ggml.eos_token_id") + struct.pack("<II", 4, 8)
    data += gguf_string("tokenizer.ggml.token_type") + struct.pack("<IIQ10i", 9, 5, 10, *types)
    model = folder/"test.gguf"
    model.write_bytes(data)
    profile = folder/"test.toml"
    profile.write_text('[server]\nport = 8182\nworkers = 1\nmax_body_bytes = 65536\nidle_seconds = 30\n'
                       '[local]\nweights = "test.gguf"\n')
    assert read(profile) == read(model)
    assert cli("inspect", profile).stdout == cli("inspect", model).stdout
    report = read("--vocab", model)
    assert json.loads(cli("inspect", "--vocab", "-j", profile).stdout) == report
    assert report["count"] == 10 and report["protected"] == 2
    assert [t["group"] for t in report["tokens"]] == [
        "special", "latin", "cyrillic", "han", "devanagari", "mixed", "bengali", "common", "special", "bytes"]
    assert report["tokens"][1]["text"] == " Latin"
    assert read("--special", model)["tokens"][1]["roles"] == ["eos"]
    for spec, ids in [("1-2,4,8", [0,1,2,4,8]), ("russian,chinese", [0,2,3,8]),
                      ("indic,!0-4", [0,6,8]), ("!0-9", [0,8]), ("id:3", [0,3,8])]:
        assert [x["id"] for x in read(model, "--vocab", spec)["tokens"]] == ids
        assert read("--vocab", spec, "--languages", model)["count"] == len(ids)
    assert len(read("--vocab", model, "--limit", "3")["tokens"]) == 3
    for spec in ("", "10", "0--1", "3-1", "1,", "1,,2", "unknown", "all,!"):
        cli("inspect", "--vocab", spec, model, ok=False)
    assert "cyrillic" in cli("inspect", "--languages", model).stdout
    # GPT-style bytes, including an incomplete UTF-8 character.
    visible = [*range(33,127), *range(161,173), *range(174,256)]
    mapping = {i: chr(i) for i in visible}
    mapping.update({b: chr(256+i) for i,b in enumerate(sorted(set(range(256))-set(visible)))})
    vocab = {"".join(mapping[b] for b in text): i for i,text in enumerate(
        [" 汉".encode(), "Я".encode(), b"\xe2", b"\n"])}
    (folder/"vocab.json").write_text(json.dumps(vocab))
    (folder/"tokenizer_config.json").write_text(json.dumps(dict(added_tokens_decoder={
        "4": dict(content="<think>", special=False)})))
    rows = read("--vocab", folder)["tokens"]
    assert [t["group"] for t in rows] == ["han", "cyrillic", "bytes", "common", "special"]
    assert rows[0]["text"] == " 汉" and rows[3]["text"] == "\n"
    assert read("--vocab", "1-1", folder)["protected"] == 1
    (folder/"tokenizer.json").write_text(json.dumps(dict(added_tokens=[
        dict(id=5, content="<stop>", special=True)])))
    (folder/"special_tokens_map.json").write_text(json.dumps(dict(
        eos_token="<stop>", pad_token=dict(content="<stop>"), additional_special_tokens=[list(vocab)[0]])))
    named = read("--vocab", "all,!0-5", folder)
    assert [r["id"] for r in named["tokens"]] == [0,4,5]
    assert named["tokens"][-1]["roles"] == ["eos","pad"]
    # A standalone tokenizer can exceed the parser's token limit in the
    # merge table. Brackets and quotes inside a BPE pair are ordinary data.
    (folder/"vocab.json").unlink()
    (folder/"tokenizer.json").write_text(json.dumps(dict(
        model=dict(vocab={"merges": 0, "test": 1}, merges=[["]", '"[']] * 175000),
        added_tokens=[dict(id=5, content="<stop>", special=True)])))
    assert [r["id"] for r in read("--vocab", folder)["tokens"]] == [0,1,4,5]
print("Vocabulary scripts, byte decoding, ranges and protected IDs passed")
