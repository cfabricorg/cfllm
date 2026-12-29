"""Write a new Qwen4 target from cfllm's validated expert mask."""
import json
import math
from pathlib import Path
import re
import shutil
import struct
import sys
import tempfile
import tomllib

INDEX = "model.safetensors.index.json"
PREFIX = "model.language_model.layers."
EXPERT = re.compile(r"(model\.language_model\.layers\.(\d+)\.mlp\.experts\.)(\d+)\.(.+)")
GATE = re.compile(r"model\.language_model\.layers\.(\d+)\.mlp\.gate\.weight")
SIZE = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "U8": 1, "I64": 8}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def plan_shard(path, weights, widths, remap, output):
    with path.open("rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        require(0 < size <= 100_000_000, f"invalid header in {path}")
        header = json.loads(f.read(size))
    new = {}
    if "__metadata__" in header:
        new["__metadata__"] = header.pop("__metadata__")
    pieces = []
    pos = end = 0
    for name, row in sorted(header.items(), key=lambda item: item[1]["data_offsets"][0]):
        start, stop = row["data_offsets"]
        shape = row["shape"]
        require(weights.pop(name) == path.name and type(start) is int and type(stop) is int and start == end and
                all(type(n) is int and n > 0 for n in shape) and
                stop-start == math.prod(shape)*SIZE[row["dtype"]], f"invalid tensor {name}")
        end = stop
        runs = [(start, stop)]
        match = EXPERT.fullmatch(name)
        if match:
            prefix, layer, old, suffix = match.groups()
            layer, old = int(layer), int(old)
            require(old < widths[layer], f"invalid expert {name}")
            if old not in remap[layer]:
                continue
            name = f"{prefix}{remap[layer][old]}.{suffix}"
        elif match := GATE.fullmatch(name):
            layer = int(match[1])
            require(row["dtype"] == "BF16" and shape == [widths[layer], 2048], f"invalid router {name}")
            shape[0] = len(remap[layer])
            runs = [(start+i*4096, start+(i+1)*4096) for i in remap[layer]]
        require(name not in output, f"duplicate output tensor {name}")
        output[name] = path.name
        begin = pos
        for a, b in runs:
            if pieces and pieces[-1][1] == a:
                pieces[-1] = pieces[-1][0], b
            else:
                pieces.append((a, b))
            pos += b-a
        row["data_offsets"] = [begin, pos]
        new[name] = row
    require(path.stat().st_size == 8+size+end, f"unexpected size of {path}")
    data = json.dumps(new, separators=(",", ":")).encode()
    data += b" "*(-(8+len(data)) % 64)
    return 8+size, struct.pack("<Q", len(data))+data, pieces, pos


def write_shard(path, out, base, header, pieces):
    with path.open("rb") as src, (out/path.name).open("xb") as dst:
        dst.write(header)
        for start, end in pieces:
            src.seek(base+start)
            while start < end:
                chunk = src.read(min(end-start, 4 << 20))
                require(chunk, f"short read in {path}")
                dst.write(chunk)
                start += len(chunk)


def compact(profile, dest, mask):
    require(not dest.exists(), f"{dest} already exists")
    settings = tomllib.loads(profile.read_text())
    snap = settings["snapshot"]

    def resolve(name):
        return (profile.parent/Path(snap[name]).expanduser()).absolute()

    src, tokenizer = resolve("target"), resolve("tokenizer")
    snap["draft"] = str(resolve("draft"))
    if "learn_from" in snap:
        snap["learn_from"] = str(resolve("learn_from"))
    snap["target"] = snap["tokenizer"] = "."
    cfg = json.loads((src/"config.json").read_text())
    text = cfg["text_config"]
    require(text["model_type"] == "qwen4_moe_text" and text["num_hidden_layers"] == 40 and
            text["num_experts_per_tok"] == 8 and text["hidden_size"] == 2048, "expected Qwen4 NVFP4")
    widths = text.get("exuo_experts_per_layer", [text["num_experts"]]*40)
    require(len(widths) == 40 and all(8 <= w <= 256 for w in widths), "invalid expert counts")
    remap = []
    for layer, width in enumerate(widths):
        keep = [i for i in range(width) if mask[layer*256+i] == "0"]
        require(len(keep) >= 8, f"too few experts for layer {layer}")
        remap.append({old: new for new, old in enumerate(keep)})
    text["exuo_experts_per_layer"] = list(map(len, remap))
    removed = sum(widths)-sum(text["exuo_experts_per_layer"])
    require(removed > 0, "no experts selected")
    original = [list(range(w)) for w in widths]
    if (src/"experts.json").is_file():
        original = json.loads((src/"experts.json").read_text())["new_to_old"]
        require(list(map(len, original)) == widths, "inconsistent experts.json")
    ids = [[old[i] for i in keep] for old, keep in zip(original, remap)]
    index = json.loads((src/INDEX).read_text())
    weights, output, plans = index["weight_map"], {}, {}
    for layer, width in enumerate(widths):
        prefix = f"{PREFIX}{layer}.mlp."
        require(prefix+"gate.weight" in weights, f"missing router at layer {layer}")
        for i in range(width):
            for proj in ("gate", "up", "down"):
                key = f"{prefix}experts.{i}.{proj}_proj."
                for field in ("weight", "weight_scale", "weight_scale_2", "input_scale"):
                    require(key+field in weights, f"missing {key}{field}")
    for name in sorted(set(weights.values())):
        require(Path(name).name == name and name.endswith(".safetensors"), "invalid shard name")
        plans[name] = plan_shard(src/name, weights, widths, remap, output)
    require(not weights, "missing tensors in shards")
    before = sum((src/name).stat().st_size-plan[0] for name, plan in plans.items())
    require(before == index["metadata"]["total_size"], "payload size disagrees with index")
    total = sum(plan[3] for plan in plans.values())
    require(shutil.disk_usage(dest.parent).free >= total, f"need space for {total} bytes of weights")
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp)
        for folder, files in ((src, ["decn.json", "generation_config.json", "hf_quant_config.json"]),
                              (tokenizer, ["vocab.json", "merges.txt", "tokenizer.json",
                                           "tokenizer_config.json", "chat_template.jinja", "added_tokens.json",
                                           "special_tokens_map.json"])):
            for name in files:
                if (folder/name).is_file():
                    shutil.copyfile(folder/name, out/name)
        for name in ("tokenizer.json", "vocab.json", "merges.txt", "tokenizer_config.json"):
            require((out/name).is_file(), f"missing {name}")
        require(text["vocab_size"] == 248320 or (out/"decn.json").exists(), "missing compact token map")
        for name, (base, header, pieces, count) in plans.items():
            if count:
                write_shard(src/name, out, base, header, pieces)
        (out/INDEX).write_text(json.dumps(dict(metadata=dict(total_size=total), weight_map=output)))
        (out/"config.json").write_text(json.dumps(cfg, indent=2))
        (out/"experts.json").write_text(json.dumps(dict(layers=40, experts_per_layer=text["num_experts"],
            experts_per_token=8, new_to_old=ids)))
        with (out/"profile.toml").open("w") as f:
            for section, table in settings.items():
                print(f"[{section}]", file=f)
                for key, value in table.items():
                    print(f"{key} = {json.dumps(value, ensure_ascii=False)}", file=f)
        dest.mkdir()
        out.replace(dest)
    print(f"Removed {removed} experts, saved {before-total} payload bytes")
    print(dest/"profile.toml")


if __name__ == "__main__":
    try:
        compact(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
    except (OSError, ValueError, TypeError, IndexError, KeyError, AttributeError, struct.error) as error:
        sys.exit(f"Cannot compact Qwen4 profile: {error}")
