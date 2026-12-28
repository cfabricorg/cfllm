"""Small sparse GLM directory fixtures, no network, payloads or GPU."""
from pathlib import Path
import struct
import subprocess
import tempfile

cli = Path(__file__).resolve().parents[1] / "cfllm"


def string(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def fixture(path, hub, damage=""):
    arch = "deepseek2" if hub else "glm4moelite"
    kv = 1 if hub else 20
    attrs = {
        "embedding_length": 2048, "block_count": 47, "context_length": 202752,
        "attention.head_count": 20, "attention.head_count_kv": kv,
        "attention.key_length": 576 if hub else 256,
        "attention.value_length": 512 if hub else 256,
        "attention.key_length_mla": 256 if hub else 576,
        "attention.value_length_mla": 256 if hub else 512,
        "attention.q_lora_rank": 768, "attention.kv_lora_rank": 512,
        "attention.layer_norm_rms_epsilon": 1e-5, "rope.freq_base": 1e6,
        "rope.dimension_count": 64, "expert_count": 64, "expert_used_count": 4,
        "expert_feed_forward_length": 1536, "expert_gating_func": 2,
        "expert_weights_scale": 1.8, "expert_weights_norm": True,
        "expert_shared_count": 1, "leading_dense_block_count": 1,
        "feed_forward_length": 10240,
    }
    meta = {"general.architecture": arch, "tokenizer.ggml.pre": "glm4",
            "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.eos_token_id": 154820}
    meta.update({arch + "." + k: v for k, v in attrs.items()})
    if damage == "control":
        meta[arch + ".block_count"] = 27  # DeepSeek Coder V2 Lite
    fields = bytearray()
    for key, value in meta.items():
        fields += string(key)
        if isinstance(value, str):
            fields += struct.pack("<I", 8) + string(value)
        elif isinstance(value, float):
            fields += struct.pack("<If", 6, value)
        elif isinstance(value, bool):
            fields += struct.pack("<IB", 7, value)
        else:
            fields += struct.pack("<II", 4, value)
    for name, count in (("tokens", 154880), ("merges", 321649)):
        fields += string("tokenizer.ggml." + name) + struct.pack("<IIQ", 9, 8, count)
        fields += bytes(8 * count)  # Deliberately unusable for generation
    tensors = [
        ("output.weight", (2048, 154880)), ("output_norm.weight", (2048,)),
        ("token_embd.weight", (2048, 154880))]
    for layer in range(47):
        block = {"attn_norm": (2048,), "attn_q_a": (2048, 768),
                 "attn_q_a_norm": (768,), "attn_q_b": (768, 5120),
                 "attn_kv_a_mqa": (2048, 576), "attn_kv_a_norm": (512,),
                 "attn_k_b": (192, 512, 20), "attn_v_b": (512, 256, 20),
                 "attn_output": (5120, 2048), "ffn_norm": (2048,)}
        if layer:
            tensors.append((f"blk.{layer}.exp_probs_b.bias", (64,)))
            block["ffn_gate_inp"] = (2048, 64)
        for suffix, width, extra in ([("_shexp", 1536, ()), ("_exps", 1536, (64,))]
                                     if layer else [("", 10240, ())]):
            for op in ("up", "gate", "down"):
                dims = (width, 2048) if op == "down" else (2048, width)
                block["ffn_" + op + suffix] = dims + extra
        if layer == 1 and damage == "transpose":
            block["attn_k_b"] = (512, 192, 20)
        tensors.extend((f"blk.{layer}.{k}.weight", v) for k, v in block.items())
    assert len(tensors) == 844
    if damage == "duplicate":
        tensors[-1] = tensors[0]
    if damage == "missing":
        tensors.pop()
    with path.open("wb") as file:
        file.write(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(meta)+2))
        file.write(fields)
        offset = 0
        for i, (name, dims) in enumerate(tensors):
            q = 0 if len(dims) == 1 else 8 if dims[0] == 192 else 12
            if hub and "gate_shexp" in name:
                q = 13
            pos = offset
            if i == 1 and damage == "overlap":
                pos = 0
            if i == 2 and damage == "alignment":
                pos += 1
            if i == 0 and damage == "overflow":
                dims = (2048, 2**62)
            file.write(string(name) + struct.pack("<I", len(dims)))
            file.write(struct.pack("<" + "Q"*len(dims) + "IQ", *dims, q, pos))
            size = dims[0]*4 if not q else dims[0]//32*34 if q == 8 else dims[0]//256*(176 if q == 13 else 144)
            for d in dims[1:]:
                size *= d
            offset += (size+31)//32*32 if damage != "overflow" else 32
        file.truncate((file.tell()+31)//32*32 + offset - (damage == "eof"))


def run(*args, ok=False):
    p = subprocess.run([cli, *args], capture_output=True, text=True, timeout=15)
    assert (p.returncode == 0) == ok and p.returncode >= 0, (args, p.stdout, p.stderr)
    return p.stdout if ok else p.stderr


with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "flash.gguf"
    # Sharing a tokenizer with Sophon does not make a Qwen3 a 4B model.
    path.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 2)
                     + string("general.architecture") + struct.pack("<I", 8) + string("qwen3")
                     + string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 151936)
                     + bytes(8 * 151936))
    assert "architecture=qwen3" in run("inspect", path, ok=True)
    for hub in (False, True):
        fixture(path, hub)
        text = run("inspect", path, ok=True)
        assert "family=GLM-4.7-Flash" in text and "cache[8192]=443547648" in text
        assert ("Q5_K=46" in text) == hub
        assert "exceeds budget" in run("--cuda", "--memory-bytes", "1", "run", path, "x")
        assert "context" in run("-c", "4", "-n", "4", "run", path, "x")
        assert "BPE" in run("--cpu", "run", path, "x")
    for damage in ("control", "duplicate", "overlap", "alignment", "eof", "overflow",
                   "transpose", "missing"):
        fixture(path, True, damage)
        run("inspect", path)
        run("run", path, "x")
print("Flash layouts, invalid directories, cache, budget and prompt limits passed")
