"""Optional head and Q/V parity and resume checks on a real Qwen3 NVFP4 model."""
import json
from pathlib import Path
from support import cli, root
import sys
import tempfile

model = Path(sys.argv[1]).resolve()


def run(*args, ok=True):
    p = cli(*args, ok=ok, cwd=root, timeout=600)
    return json.loads(p.stdout) if ok else p.stderr


def pair(prompt, label):
    return json.dumps({"messages": [{"role": "user", "content": prompt},
                                     {"role": "assistant", "content": label}], "stop_at_eos": True})+"\n"


with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    data, dev = work/"train", work/"dev"
    # Cross the short-prompt threshold for CUDA KV mirrors, then rewind.
    prefix = " ".join(["Use a single digit."]*15) + " "
    data.write_text(pair(prefix+"Two plus two?", "4") + pair(prefix+"Five plus two?", "7"))
    dev.write_text(pair("Two plus one? One digit.", "3"))
    tune = ("tune", "qwen3", model, data)
    evaluate = ("eval", "qwen3", model, dev)
    one, two, full = work/"one", work/"two", work/"full"
    run(*tune, one, "--cuda", "--cuda", ok=False)
    run(*tune, one, "--lora", "qv", "--tensor-cores", ok=False)
    for flags in (("--tensor-cores",), ("--cuda", "--tensor-cores", "--tensor-cores")):
        run(*tune, one, *flags, ok=False)
        run(*evaluate, *flags, ok=False)
    assert not one.exists()
    initial = run(*tune, one, "--cuda")
    assert initial["train_loss"] < initial["initial_loss"]
    run(*tune, two, "--cuda", "--resume", one)
    report = run(*tune, full, "--epochs", "2", "--cuda", "--eval", dev)
    assert two.read_bytes() == full.read_bytes()
    gpu = run(*evaluate, "--adapter", full, "--cuda")
    cpu = run(*evaluate, "--adapter", full)
    assert gpu["base"]["loss"] == report["initial_eval_loss"]
    assert gpu["adapter"]["loss"] == report["eval_loss"]
    for variant in ("base", "adapter"):
        assert abs(cpu[variant]["loss"] - gpu[variant]["loss"]) < 0.002, (cpu, gpu)
    run(*tune, work/"bad", "--resume", full, ok=False)
    tc = ("--cuda", "--tensor-cores")
    run(*tune, work/"bad", *tc, "--resume", full, ok=False)
    assert not (work/"bad").exists()
    run(*tune, work/"packed", *tc)
    run(*tune, work/"resumed", *tc, "--resume", work/"packed")
    tiled = run(*tune, work/"direct", *tc, "--epochs", "2", "--eval", dev)
    assert (work/"resumed").read_bytes() == (work/"direct").read_bytes()
    scores = run(*evaluate, *tc, "--adapter", work/"direct")
    assert scores["adapter"]["loss"] == tiled["eval_loss"]
    assert abs(scores["base"]["loss"] - gpu["base"]["loss"]) < 0.002, (gpu, scores)
    # Check GPU projections on both passes of a two-layer adapter. Keep
    # a shared prefix long enough to cross the KV mirror threshold.
    data.write_text(pair(prefix+"Two plus two?", "5") + pair(prefix+"Five plus two?", "8"))
    # Training and standalone evaluation must agree across the shared tiles.
    dev.write_text(pair(prefix+"Two plus one? One digit.", "3"))
    options = ("--lora", "qv", "--rank", "3", "--layers", "2", "--accum", "2")
    for mode, flags in (("cuda", ("--cuda",)), ("mma", tc)):
        one, two, full = [work/f"{mode}-{name}" for name in ("one", "two", "full")]
        cache = work/f"{mode}.cache"
        first = run(*tune, one, *options, *flags, "--eval", dev, "--prefix-cache", cache)
        assert cache.stat().st_mode & 0o077 == 0
        assert first["module"] == "qv" and first["train_loss"] < first["initial_loss"], first
        run(*tune, two, "--resume", one, *flags, "--eval", dev, "--prefix-cache", cache)
        other = tc if mode == "cuda" else ("--cuda",)
        run(*tune, work/"bad", *options, *other, "--eval", dev, "--prefix-cache", cache, ok=False)
        direct = run(*tune, full, *options, *flags, "--epochs", "2", "--eval", dev)
        assert two.read_bytes() == full.read_bytes()
        scores = run(*evaluate, "--adapter", full, *flags)
        assert scores["base"]["loss"] == direct["initial_eval_loss"]
        assert scores["adapter"]["loss"] == direct["eval_loss"]
        host = run(*evaluate, "--adapter", full)
        for key in ("base", "adapter"):
            assert abs(scores[key]["loss"] - host[key]["loss"]) < 0.002, (scores, host)
        run(*tune, work/"bad", "--resume", full, ok=False)
        run(*tune, work/"bad", "--resume", full, *(tc if mode == "cuda" else ("--cuda",)), ok=False)
        assert not (work/"bad").exists()
print("Qwen3 CUDA head and Q/V training, CPU parity and deterministic resume passed")
