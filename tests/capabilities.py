"""Inspect dedicated weights independently of markers and decoder support."""
import json
from pathlib import Path
import struct
import tempfile

from support import cli, gguf_string


def read(*args):
    rows = json.loads(cli("inspect", *args, "-j").stdout)["capabilities"]
    return {row["name"]: row for row in rows}


with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    markers = ["<|im_start|>", "</tool_call>", "<|tool_response>", "<|video_pad|>", "<tts_pad>",
               "<|begin_of_audio|>", "<|image|>", "<|vision_end|>", "<|imageable|>", "<think>"]
    (folder/"tokenizer.json").write_text(json.dumps(dict(model=dict(vocab={"tool": 0, "image": 1}),
        added_tokens=[dict(id=i, content=t, special=True) for i, t in enumerate(markers, 2)])))
    report = read("--caps", folder)
    assert report["chat"]["markers"] == 1
    assert report["image"]["markers"] == 1 and report["vision"]["tensors"] == 0
    assert all(report[k]["markers"] == 1 for k in ("video", "audio", "voice", "thinking"))
    assert [t["id"] for t in report["tools"]["tokens"]] == [3, 4]
    assert list(read(folder, "--cap", "tool")) == ["tools"]
    limited = read("--cap", "tools", folder, "--limit", "1")["tools"]
    assert limited["markers"] == 2 and len(limited["tokens"]) == 1
    assert "CAPABILITY" in cli("inspect", folder, "--capabilities").stdout
    for flags in (("--cap", "fake"), ("--cap", "chat", "--cap", "tools"), ("--caps", "--limit", "-1")):
        cli("inspect", folder, *flags, ok=False)
    # GGUF projector weights are optional and have no tokenizer of their own.
    projector = folder/"vision.gguf"
    data = struct.pack("<4sIQQ", b"GGUF", 3, 1, 0)
    data += gguf_string("v.patch_embd.weight") + struct.pack("<IQIQ", 1, 32, 0, 0)
    projector.write_bytes(data + bytes(-len(data) % 32 + 128))
    assert read("--caps", folder, "--mmproj", projector)["vision"]["bytes"] == 128
    # A config or tokenizer can keep mentioning video after its shared
    # encoder is gone. Count actual tensors once even on a shared shard.
    keys = ["model.visual.block", "model.visual.norm", "mtp.norm", "model.audio_encoder.weight",
            "model.tts.weight", "model.language_model.layers.0.mlp.experts.1.weight"]
    header = {name: dict(dtype="U8", shape=[3], data_offsets=[3*i, 3*i+3]) for i, name in enumerate(keys)}
    raw = json.dumps(header).encode()
    file = folder/"model.safetensors"
    file.write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(3*len(keys)))
    one = read("--caps", folder)
    assert one["vision"]["bytes"] == 6 and one["vision"]["tensors"] == 2
    assert all(one[k]["bytes"] == 3 for k in ("voice", "mtp", "audio"))
    index = folder/"model.safetensors.index.json"
    index.write_text(json.dumps(dict(weight_map=dict.fromkeys(keys, file.name))))
    assert one == read("--caps", folder)
    index.write_text(json.dumps(dict(weight_map={keys[0]: "../outside.safetensors"})))
    cli("inspect", "--caps", folder, ok=False)
print("Capability markers, projector and dedicated tensor sizes passed")
