"""Train a small output adapter using a local Falcon-E 1B GGUF."""
import argparse
import json
from pathlib import Path
import tempfile

from support import cli, request, root, server

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("gguf", type=Path, help="path to the local Falcon-E 1B GGUF")
parser.add_argument("--cuda", action="store_true")
args = parser.parse_args()
model = args.gguf.resolve(strict=True)
device = "--cuda" if args.cuda else "--cpu"
flags = [device, "--threads", "8"]


def run(*arguments, **kwargs):
    return cli(*arguments, timeout=1200, **kwargs).stdout


def label(text, answer):
    row = dict(messages=[dict(role="user", content=text), dict(role="assistant", content=answer)])
    return json.dumps(row) + "\n"


with tempfile.TemporaryDirectory() as work:
    folder = Path(work)
    train, dev, tools = (folder / f"{name}.jsonl" for name in ("train", "dev", "tools"))
    answer = "zebra"
    prompt = "Name our test runner. Reply with just its name."
    train.write_text(label(prompt, answer))
    dev.write_text(label("Which test runner does our project use?", answer))
    full, part, resumed, broken = [folder / f"{name}.adapter" for name in ("full", "part", "resume", "bad")]
    tune = ["tune", "flash", model, train]
    initial = run(device, "-q", "-n", "6", "run", model, prompt)
    metrics = json.loads(run(*tune, full, *flags, "--epochs", "64", "--eval", dev))
    assert metrics["train_loss"] < metrics["initial_loss"] and metrics["exact_turns"] == metrics["turns"] == 1, metrics
    assert full.stat().st_mode & 0o077 == 0
    evaluation = json.loads(run("eval", "flash", model, dev, *flags, "--adapter", full))
    assert abs(evaluation["base"]["loss"] - metrics["initial_eval_loss"]) < 1e-4
    assert abs(evaluation["adapter"]["loss"] - metrics["eval_loss"]) < 1e-4
    run(*tune, full, *flags, ok=False)
    run(*tune, part, *flags, "--epochs", "32")
    run(*tune, resumed, *flags, "--epochs", "32", "--resume", part)
    assert resumed.read_bytes() == full.read_bytes()
    run("tune", "flash", model, dev, broken, *flags, "--resume", part, ok=False)
    assert not broken.exists()
    corrupted = bytearray(full.read_bytes())
    corrupted[-9] ^= 1
    broken.write_bytes(corrupted)
    run(device, "--adapter", broken, "-n", "6", "run", model, prompt, ok=False)
    opts = [device, "--adapter", full, "-q", "-n", "6"]
    actual = run(*opts, "run", model, prompt).strip()
    assert actual != initial.strip() and actual == answer, (initial, actual)
    assert run(*opts, "chat", model, input=prompt+"\n").strip() == actual
    with server(device, "--adapter", full, "-j", "1", model) as port:
        body = dict(model="flash", temperature=0, max_tokens=6,
                    messages=[dict(role="user", content=prompt)])
        reply = json.loads(request(port, "/v1/chat/completions", body))
        assert reply["choices"][0]["message"]["content"].strip() == actual
    # Tool targets use the gateway's compact JSON language. Check
    # supervised batches that continue across tool call boundaries.
    tools.write_text((root / "tests/data/coding-tools.jsonl").read_text())
    tool = json.loads(run("tune", "flash", model, tools, folder / "tool.adapter", *flags, "--epochs", "3"))
    assert tool["turns"] == tool["calls"] == 6 and tool["targets"] > 32, tool
    assert tool["train_loss"] < tool["initial_loss"], tool
    print("Flash adapter loss, held-out scoring, resume, CLI, HTTP and coding tools passed")
