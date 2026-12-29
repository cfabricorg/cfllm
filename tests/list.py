"""Model discovery must work with no network, curl, GPU or real checkpoints."""
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile

from support import cli, gguf_string as string


def gguf(name):
    data = struct.pack("<4sIQQ", b"GGUF", 3, 1, 2)
    for k, v in (("general.architecture", "test"), ("general.name", name)):
        data += string(k) + struct.pack("<I", 8) + string(v)
    data += string("test.weight") + struct.pack("<IQIQ", 1, 1, 0, 0)
    return data + bytes(-len(data) % 32 + 4)


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)

    def run(*args, ok=True):
        return cli(*args, ok=ok, cwd=root, env=dict(os.environ, HOME=tmp, PATH="", HF_HOME=str(root/"hf"),
                                                   HF_HUB_CACHE="", OLLAMA_MODELS="")).stdout

    def models(*args):
        return json.loads(run("list", *args, "--json"))["models"]

    assert run("list", "--help") == run("help", "list")
    assert models() == models("--local") == []
    assert run("search", "--help") == run("help", "search")
    hits = json.loads(run("search", "GGML-org", "--json"))["models"]
    assert {m["shortcut"] for m in hits} == {"gpt-oss:20b", "stories260K"}
    assert all(m["url"].startswith("https://huggingface.co/ggml-org/") for m in hits)
    assert json.loads(run("-j", "search", "ggml-org", "mxfp4"))["models"] == [hits[0]]
    assert "cfllm pull gpt-oss:20b" in run("search", "gpt-oss")
    assert "No matching" in run("search", "absent")
    run("search", "--invalid", ok=False)
    run("list", "--all", "--local", ok=False)
    pins = models("--available")
    assert {m["name"] for m in pins} == {line.split()[0] for line in run("pull", "--list").splitlines()[1:]}
    assert all(m["status"] == "available" and not m["path"] for m in pins)
    assert not (root/"build").exists()
    run("list", "--unknown", ok=False)
    run("list", "--local", "--available", ok=False)
    run("list", "absent", ok=False)

    cache = root/"build/models"
    cache.mkdir(parents=True)
    url = "https://example.invalid/x.gguf?secret=private"
    path = cache/(hashlib.sha256(url.encode()).hexdigest()+".gguf")
    data = gguf('Tiny "Model"')
    path.write_bytes(data)
    assert run("pull", url).strip() == str(path.relative_to(root))
    (cache/"old.gguf.part").write_bytes(data)
    (cache/"truncated.gguf").write_bytes(data[:-1])
    (cache/"gemma4-31b-assistant.safetensors").write_bytes(b"partial")
    (cache/"alias.gguf").symlink_to(path)
    (cache/"cycle").symlink_to(cache)
    (root/"etc").mkdir()
    (root/"etc/local.toml").write_text(f'[flash]\nweights="{path}"\n')
    (root/"etc/download.toml").write_text('[flash]\nweights="bitnet:2b"\n')
    (root/"etc/invalid.toml").write_text("unrelated")
    (root/"etc/other.toml").write_text(f'[flash]\nweights="{url}"\n')
    (root/"models").mkdir()
    (root/"models/copy.GGUF").write_bytes(gguf("Local"))
    hub = root/".cache/huggingface/hub/models--test--model/snapshots/123"
    hub.mkdir(parents=True)
    (hub/"extra.gguf").write_bytes(gguf("Hub"))
    blobs = root/".ollama/models/blobs"
    blobs.mkdir(parents=True)
    (blobs/"sha256-example").write_bytes(gguf("Ollama"))
    (blobs/"other").write_bytes(b"manifest")
    extra = root/"outside"
    extra.mkdir()
    (extra/"another.gguf").write_bytes(gguf("Extra"))
    local = models("--local", extra)
    assert sorted(m["name"] for m in local) == ["Extra", "Hub", "Local", "Ollama", 'Tiny "Model"'], local
    cached = next(m for m in local if m["status"] == "cached")
    assert cached["profile"] == "etc/local.toml" and cached["architecture"] == "test"
    assert cached["bytes"] == len(data) and cached["path"] == str(path.relative_to(root))
    assert "secret" not in run("list") and "secret" not in run("--json", "list")
    assert "etc/local.toml" in run("list", "--local") and path.name in run("list", "--paths")
    entries = json.loads(run("-j", "list"))["models"]
    assert any(m["status"] == "incomplete" and m["shortcut"] == "gemma4:31b-assistant" for m in entries)
    assert all(m["status"] != "available" for m in entries)
    assert any(m["profile"] == "etc/download.toml" and m["status"] == "available" for m in models("--all"))
    custom = root/"hf/hub/models--custom--test/snapshots/123"
    custom.mkdir(parents=True)
    (custom/"test.gguf").write_bytes(gguf("Custom"))
    assert any(m["name"] == "Custom" for m in models())
    assert run("list") == run("list")

print("Offline catalog, cache, GGUF labels, profiles, paths and filters passed")
