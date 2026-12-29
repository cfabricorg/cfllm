"""Small, independently readable Qwen4 shard fixture for the expert exporter."""
import json
from pathlib import Path
import struct
import tempfile

from support import cli

INDEX = "model.safetensors.index.json"
SHARD = "model.safetensors"
LAYER = "model.language_model.layers.0.mlp."


def fixture(src):
    (src/"profile.toml").write_text('[snapshot]\ntarget="."\ndraft="draft"\ntokenizer="."\ntoken=42\n'
                                    '[chat]\nsystem="Hello"\n')
    text = dict(num_hidden_layers=40, num_experts=10, num_experts_per_tok=8, model_type="qwen4_moe_text",
                hidden_size=2048, vocab_size=248320)
    (src/"config.json").write_text(json.dumps(dict(text_config=text)))
    for name in ("tokenizer.json", "vocab.json", "merges.txt", "tokenizer_config.json"):
        (src/name).write_text("{}")
    table, data = {}, bytearray()
    def add(name, dtype, shape, raw):
        table[name] = dict(dtype=dtype, shape=shape, data_offsets=[len(data), len(data)+len(raw)])
        data.extend(raw)
    for layer in range(40):
        prefix = f"model.language_model.layers.{layer}.mlp."
        add(prefix+"gate.weight", "BF16", [10, 2048], b"".join(bytes([i])*4096 for i in range(10)))
        for expert in range(10):
            for proj in ("gate", "up", "down"):
                for field in ("weight", "weight_scale", "weight_scale_2", "input_scale"):
                    add(f"{prefix}experts.{expert}.{proj}_proj.{field}", "U8", [1], bytes([expert]))
    add("mtp.layers.0.mlp.gate.weight", "U8", [4], b"keep")
    index = dict(weight_map=dict.fromkeys(table, SHARD), metadata=dict(total_size=len(data)))
    (src/INDEX).write_text(json.dumps(index))
    table["__metadata__"] = dict(format="pt")
    header = json.dumps(table).encode()
    return struct.pack("<Q", len(header))+header+data


def read(folder):
    index = json.loads((folder/INDEX).read_text())
    raw = (folder/SHARD).read_bytes()
    base = 8+struct.unpack("<Q", raw[:8])[0]
    table = json.loads(raw[8:base])
    assert len(raw)-base == index["metadata"]["total_size"]
    assert table.pop("__metadata__") == dict(format="pt")
    assert set(table) == set(index["weight_map"])
    return {k: raw[base+r["data_offsets"][0]:base+r["data_offsets"][1]] for k, r in table.items()}


with tempfile.TemporaryDirectory() as tmp:
    src = Path(tmp)
    first, second = src/"first", src/"second"
    original = fixture(src)
    (src/SHARD).write_bytes(original)
    args = ["compact", "--drop-experts", "1,0:4", src/"profile.toml", first]
    result = json.loads(cli("-j", *args).stdout)
    assert result["status"] == 0 and "Removed 41 experts" in result["output"]
    cli(*args, ok=False)
    assert (src/SHARD).read_bytes() == original
    assert "Hello" in (first/"profile.toml").read_text()
    layers = json.loads(cli("inspect", "-j", "--experts", first/"profile.toml").stdout)["layers"]
    assert [r["count"] for r in layers] == [8]+[9]*39
    tensors = read(first)
    assert tensors[LAYER+"gate.weight"] == b"".join(bytes([i])*4096 for i in [0,2,3,5,6,7,8,9])
    assert tensors[LAYER+"experts.3.up_proj.weight"] == bytes([5])
    assert LAYER+"experts.8.up_proj.weight" not in tensors
    assert tensors["mtp.layers.0.mlp.gate.weight"] == b"keep"
    cli("compact", "--drop-experts", "1:2", first/"profile.toml", second)
    assert json.loads((second/"experts.json").read_text())["new_to_old"][1] == [0,2,4,5,6,7,8,9]
    (src/SHARD).write_bytes(original[:-1])
    cli(*args[:-1], src/"bad", ok=False)
    assert not (src/"bad").exists()
print("Qwen4 router rows, expert renumbering and checkpoint export passed")
