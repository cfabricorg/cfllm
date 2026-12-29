"""Sparse GLM, Gemma and BitNet directory fixtures, no network, payloads or GPU."""
from pathlib import Path
import struct
import tempfile
from support import cli, gguf_string as string


def fields_for(meta, vocab, pairs):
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
    for name, count in (("tokens", vocab), ("merges", pairs)):
        fields += string("tokenizer.ggml." + name) + struct.pack("<IIQ", 9, 8, count)
        fields += bytes(8 * count)  # Deliberately unusable for generation
    return fields


def gemma3(path, vocab):
    """Gemma 3 4B has a 262208-row tied head and a SentencePiece tokenizer."""
    attrs = {"embedding_length": 2560, "block_count": 34, "context_length": 131072,
             "feed_forward_length": 10240, "attention.head_count": 8, "attention.head_count_kv": 4,
             "attention.key_length": 256, "attention.value_length": 256, "attention.sliding_window": 1024,
             "attention.layer_norm_rms_epsilon": 1e-6, "rope.freq_base": 1e6,
             "rope.scaling.type": "linear", "rope.scaling.factor": 8.0}
    meta = {"general.architecture": "gemma3", "tokenizer.ggml.model": "llama",
            "tokenizer.ggml.bos_token_id": 2, "tokenizer.ggml.eos_token_id": 106}
    meta.update({"gemma3." + k: v for k, v in attrs.items()})
    tensors = [("token_embd.weight", (2560, vocab)), ("output_norm.weight", (2560,))]
    block = {"attn_norm": (2560,), "ffn_norm": (2560,), "attn_q_norm": (256,), "attn_k_norm": (256,),
             "post_attention_norm": (2560,), "post_ffw_norm": (2560,), "attn_q": (2560, 2048),
             "attn_k": (2560, 1024), "attn_v": (2560, 1024), "attn_output": (2048, 2560),
             "ffn_gate": (2560, 10240), "ffn_up": (2560, 10240), "ffn_down": (10240, 2560)}
    for layer in range(34):
        tensors.extend((f"blk.{layer}.{k}.weight", v) for k, v in block.items())
    with path.open("wb") as file:
        file.write(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(meta)+4))
        file.write(fields_for(meta, vocab, 1))
        for key, kind in (("scores", 6), ("token_type", 5)):
            file.write(string("tokenizer.ggml."+key) + struct.pack("<IIQ", 9, kind, vocab))
            file.seek(4*vocab, 1)
        offset = 0
        for name, dims in tensors:
            file.write(string(name) + struct.pack("<I", len(dims)))
            q = 0 if len(dims) == 1 else 12
            file.write(struct.pack("<" + "Q"*len(dims) + "IQ", *dims, q, offset))
            offset += dims[0]//256*144*dims[1] if q else dims[0]*4
        file.truncate((file.tell()+31)//32*32 + offset)


def bitnet(path, damage=""):
    """Match the pinned I2_S geometry without downloading or allocating the weights."""
    arch = "bitnet-b1.58"
    attrs = {"embedding_length": 2560, "block_count": 30, "context_length": 4096,
             "attention.head_count": 20, "attention.head_count_kv": 5,
             "attention.layer_norm_rms_epsilon": 1e-5, "rope.freq_base": 5e5,
             "rope.dimension_count": 128, "feed_forward_length": 6912}
    meta = {"general.architecture": arch, "tokenizer.ggml.model": "gpt2",
            "tokenizer.ggml.bos_token_id": 128000, "tokenizer.ggml.eos_token_id": 128001}
    meta.update({arch + "." + k: v for k, v in attrs.items()})
    tensors = [("token_embd.weight", (2560, 128256)), ("output_norm.weight", (2560,))]
    block = {"attn_norm": (2560,), "attn_sub_norm": (2560,), "ffn_norm": (2560,),
             "ffn_sub_norm": (6912,), "attn_q": (2560, 2560), "attn_k": (2560, 640),
             "attn_v": (2560, 640), "attn_output": (2560, 2560), "ffn_gate": (2560, 6912),
             "ffn_up": (2560, 6912), "ffn_down": (6912, 2560)}
    for layer in range(30):
        tensors.extend((f"blk.{layer}.{k}.weight", v) for k, v in block.items())
    with path.open("wb") as file:
        file.write(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(meta)+2))
        file.write(fields_for(meta, 128256, 1))
        offset, scales = 0, []
        for i, (name, dims) in enumerate(tensors):
            q = 1 if not i else 0 if len(dims) == 1 else 36
            if i == 6 and damage == "width":
                dims = (2559, 2560)
            file.write(string(name) + struct.pack("<I", len(dims)))
            file.write(struct.pack("<" + "Q"*len(dims) + "IQ", *dims, q, offset))
            if q == 36:
                offset += dims[0]*dims[1]//4
                scales.append(offset)
                if i != 6 or damage != "overlap":
                    offset += 32
            else:
                offset += dims[0]*dims[1]*2 if q else dims[0]*4
        base = (file.tell()+31)//32*32
        for pos in scales:
            file.seek(base+pos)
            file.write(struct.pack("<f", 0.125))
        if damage == "scale":
            file.seek(base+scales[-1])
            file.write(struct.pack("<f", float("nan")))
        file.truncate(base+offset-(damage == "tail"))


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
    fields = fields_for(meta, 154880, 321649)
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
            if i == 4 and damage == "type36":
                q = 36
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
    p = cli(*args, ok=ok)
    return p.stdout if ok else p.stderr


with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "flash.gguf"
    # Sharing a tokenizer with Sophon does not make a Qwen3 a 4B model.
    path.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 2)
                     + string("general.architecture") + struct.pack("<I", 8) + string("qwen3")
                     + string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 151936)
                     + bytes(8 * 151936))
    assert "architecture=qwen3" in run("inspect", path, ok=True)
    gemma3(path, 262208)
    assert "family=Gemma 3" in run("inspect", path, ok=True)
    gemma3(path, 262209)
    run("inspect", path)
    bitnet(path)
    text = run("inspect", path, ok=True)
    assert "cache[4096]=314572800" in text and "I2_S=210" in text
    assert "maximum context 4096" in run("-c", "4097", "run", path, "x")
    for damage in ("width", "scale", "tail", "overlap"):
        bitnet(path, damage)
        run("inspect", path)
    for hub in (False, True):
        fixture(path, hub)
        text = run("inspect", path, ok=True)
        assert "family=GLM-4.7-Flash" in text and "cache[8192]=443547648" in text
        assert ("Q5_K=46" in text) == hub
        assert "exceeds budget" in run("--cuda", "--memory-bytes", "1", "run", path, "x")
        assert "context" in run("-c", "4", "-n", "4", "run", path, "x")
        assert "BPE" in run("--cpu", "run", path, "x")
    for damage in ("control", "duplicate", "overlap", "alignment", "eof", "overflow",
                   "transpose", "missing", "type36"):
        fixture(path, True, damage)
        run("inspect", path)
        run("run", path, "x")
print("Flash layouts, invalid directories, cache, budget and prompt limits passed")
