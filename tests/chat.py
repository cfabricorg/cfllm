"""Offline checks for the terminal conversation and special token listings."""
import json
from pathlib import Path
import struct
import tempfile

from support import cli, gguf_string, root, story_fixture


def chat(*args, text="", ok=True):
    return cli("-q", "-n", "3", "chat", *args, input=text, ok=ok)


with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    profile = folder/"test.toml"
    settings = ("[server]\nport=8181\nworkers=1\nmax_body_bytes=1048576\nidle_seconds=120\n"
                + story_fixture(folder) + "\n")
    # The fixture has no merges. Each input byte costs one token and the
    # last 'x' predicts another 'x' until the output or context limit.
    with (folder/"model.bin").open("r+b") as f:
        for index in (64*(ord("x")+3), 259968):
            f.seek(28+4*index)
            f.write(struct.pack("<f", 1.0))
    profile.write_text(settings + '[chat]\nsystem = "xx"\n')
    assert "model=stories260K" in cli("inspect", profile).stdout
    for name, port in (("cfllm", 8000), ("inkling-sq15", 8102), ("systemone", 11434)):
        assert f"upstream_port={port}" in cli("inspect", root/"etc"/(name+".toml")).stdout
    assert "backend=full" in cli("inspect", root/"etc/auto.toml").stdout
    assert chat(profile, text="\n \t\n/exit\nx").stdout == ""
    assert chat(profile, text="x\r\nx\n/bye\nx").stdout == "xxx\nxxx\n"
    assert chat("--vocab", "id:123", profile, text="x\nx\n").stdout == "xxx\nxxx\n"
    assert cli("-q", "-n", "3", "run", "--system", "", "--vocab", "0-122,124-511", profile, "x").stdout == "x\n"
    chat("--vocab", "5-3", profile, text="x", ok=False)
    assert chat(profile, text="x\n" * 20).stdout == "xxx\n" * 20
    # 512 positions include BOS and a space. System + newline, then x,
    # three output bytes and a newline leave room for 502 more input bytes.
    tail = "x"*502
    assert chat(profile, "x", text=tail).stdout == "xxx\nx\n"
    assert chat(profile, text="x\n/clear\n"+tail).stdout == "xxx\nxxx\n"
    assert "context" in chat(profile, text="x\n"+tail+"x", ok=False).stderr
    assert chat(profile, text="/system\nx\n"+tail).stdout == "xxx\nxxx\n"
    assert chat(profile, "--system", "", text="x\n"+tail).stdout == "xxx\nxxx\n"
    assert chat("--system", "xxxx", profile, text="x"*505).stdout == "x\n"
    assert chat(profile, text="x\n/system xxxx\n"+"x"*505).stdout == "xxx\nx\n"
    assert chat(profile, text='x"\\\tx\n'+"x"*498).stdout == "xxx\nx\n"
    assert cli("-q", "-n", "3", "run", profile, "x"*507).stdout == "x\n"
    assert "NUL" in chat(profile, text="x\0x", ok=False).stderr
    for args in ((), (profile, "x", "y"), (profile, "--system"), ("--system", "x", "--system", "y", profile),
                 ("-p", "8999", profile), ("-j", "2", profile), (root/"etc/cfllm.toml",)):
        chat(*args, ok=False)
    for value in ("true", "1", '["text"]', '"text"\nother = 1'):
        profile.write_text(settings+"[chat]\nsystem = "+value)
        assert "Invalid settings" in chat(profile, ok=False).stdout

    # Synthetic GGUF with named IDs, non-special bytes, escaped controls,
    # a shared EOS/pad ID and out-of-order tokenizer metadata.
    model = folder/"tokens.gguf"
    words = ["abc", "<unk>", "BOS", '<end>\n"\\', "<tool>", "[PAD]", "<0x10>"]
    types = [1, 2, 1, 3, 4, 5, 6]

    def array(key, kind, n):
        return gguf_string("tokenizer.ggml."+key) + struct.pack("<IIQ", 9, kind, n)

    def write_model(kinds):
        data = struct.pack("<4sIQQ", b"GGUF", 3, 0, 5)
        data += array("tokens", 8, len(words)) + b"".join(map(gguf_string, words))
        for name, value in (("bos", 2), ("eos", 3), ("padding", 3)):
            data += gguf_string("tokenizer.ggml."+name+"_token_id") + struct.pack("<II", 4, value)
        data += array("token_type", 5, len(kinds)) + struct.pack(f"<{len(kinds)}i", *kinds)
        model.write_bytes(data)

    write_model(types)
    profile.write_text('[flash]\nweights = "tokens.gguf"\n[chat]\nsystem = "test"\n')
    listing = cli("inspect", "--special", profile).stdout
    assert listing == cli("inspect", model, "--special").stdout
    rows = [line.split("\t") for line in listing.splitlines()]
    assert [int(r[0]) for r in rows] == [1, 2, 3, 4, 5]
    assert [json.loads(r[2]) for r in rows] == words[1:6]
    assert rows[1][3:] == ["bos"] and rows[2][3:] == ["eos", "padding"]
    write_model(types[:-1])
    cli("inspect", "--special", model, ok=False)
    (folder/"tokenizer_config.json").write_text(json.dumps(dict(added_tokens_decoder={
        "26": dict(content="<think>", special=False), "27": dict(content="<|im_end|>", special=True)})))
    assert cli("inspect", "--special", "qwen3", folder).stdout.splitlines() == [
        '26\tadded\t"<think>"', '27\tspecial\t"<|im_end|>"']
    (folder/"tokenizer_config.json").unlink()
    (folder/"tokenizer.json").write_text(json.dumps(dict(added_tokens=[
        dict(id=14, content="<custom>", special=True)])))
    assert cli("inspect", folder, "--special").stdout == '14\tspecial\t"<custom>"\n'

    # JSON works before or after a command. Keep literal prompts intact.
    assert json.loads(cli("-j", "inspect", model).stdout)["vocab"] == len(words)
    assert json.loads(cli("inspect", model, "--json").stdout)["format"] == "GGUF"
    profile.write_text(settings)
    lines = chat("-j", profile, text="x\nx\n").stdout.splitlines()
    assert [json.loads(s) for s in lines] == [{"role": "assistant", "content": "xxx"}]*2
    lines = chat("--json", "--timings", profile, text="x\nx\n").stdout.splitlines()
    assert len(lines) == 2
    for line in lines:
        row = json.loads(line)
        assert row["content"] == "xxx"
        timing = row["timings"]
        assert timing["generated"] == 3 and timing["predicted_n"] == 2
        assert timing["prompt_n"] > 0 and timing["cached_n"] >= 0
        assert timing["wall_ms"] >= timing["predicted_ms"] >= 0
        assert timing["proposed"] == timing["accepted"] == 0
    shown = cli("-n", "3", "chat", "--json", "--timings", profile, input="x\n")
    speed = json.loads(shown.stdout)["timings"]["predicted_per_second"]
    assert f"decode {speed:.2f} tok/s, output " in shown.stderr
    one = cli("-n", "1", "chat", profile, input="x\n")
    assert "decode n/a, output " in one.stderr
    assert "decode " not in chat("--json", "--timings", profile, text="x\n").stderr
    chat("--timings", profile, text="x", ok=False)
    chat("--json", "--timings", "--timings", profile, text="x", ok=False)
    cli("--json", "--timings", "run", profile, "x", ok=False)
    for prompt in ("x", "-j", "--json", "--timings"):
        args = ("-q", "-n", "3", "run", profile, prompt)
        assert json.loads(cli("--json", *args).stdout) == dict(status=0, output=cli(*args).stdout)
    assert "Usage:" in json.loads(cli("-j", "help").stdout)["output"]
print("Chat history, resets, system prompts, context limits, special tokens and JSON output passed")
