"""Offline checks for the README benchmark and concurrent machine results."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

root = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("benchmark", root / "tools/ai-benchmark.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
subprocess.run([sys.executable, spec.origin, "--check"], check=True)


def expect_failure(function, *args):
    try:
        function(*args)
    except ValueError:
        return
    raise AssertionError("invalid result was accepted")


def sample(**changes):
    rows = [dict(round=i, tokens=48, decode_tokens=47, accepted=0, proposed=0,
                 sha256="d" * 64, decode_tok_s=rate)
            for i, rate in enumerate([8.1, 10.1, 9.1], 1)]
    rows[0].update(changes)
    rows.append(dict(summary=True, matching_output=True, median_decode_tok_s=9.1))
    return "\n".join(map(json.dumps, rows))


def record(output):
    return bench.record("gemma4:31b", "cuda", "GPU A", "abcdef012345", "2026-01-02", output)


for change in [dict(proposed=1), dict(sha256="b" * 64), dict(tokens=47),
               dict(decode_tokens=46), dict(round=2), dict(decode_tok_s=0)]:
    expect_failure(record, sample(**change))
expect_failure(record, sample().replace("9.1}", "9.2}", 1))
expect_failure(record, sample().replace("true", "false"))
expect_failure(record, "")
assert bench.command("gemma4:31b", "cuda")[-1] == bench.PROMPT
assert "--no-mtp" in bench.command("gemma4:31b", "cuda")
assert "--tensor-cores" in bench.command("qwen3-8b", "cuda")
assert "--tensor-cores" not in bench.command("qwen3-8b", "cpu")


def conversation(rate=9.1, **changes):
    rows = []
    for i, current in enumerate([99, 1, 200, rate, rate, rate]):
        timing = dict(generated=12, prompt_n=12, cached_n=i * 20, predicted_n=11,
                      predicted_ms=11000/current, predicted_per_second=current, prompt_ms=20,
                      wall_ms=11000/current+21, draft="other", accepted=3, proposed=7)
        if i == 5:
            timing.update(changes)
        rows.append(dict(role="assistant", content="sample", timings=timing))
    return "\n".join(map(json.dumps, rows))


def chat(data):
    return bench.chat_record("gemma4:31b", "cuda", "GPU A", "abcdef012345", "2026-01-02", data)


for bad in (dict(accepted=9), dict(predicted_ms=0), dict(predicted_per_second=0),
            dict(predicted_n=0), dict(cached_n=-1), dict(wall_ms=float("nan"))):
    expect_failure(chat, conversation(**bad))
expect_failure(chat, conversation().splitlines()[0])
assert bench.chat_command("qwen4-exuo", "cuda") == [
    "./cfllm", "chat", "--json", "--timings", "-n", "512", "--cuda", "etc/qwen4-exuo.toml"]
assert "--mtp" in bench.chat_command("qwen4-mtp", "cuda")
assert "--no-mtp" not in bench.chat_command("gemma4:31b", "cuda")

assert bench.default_model(["gemma4:31b", "falcon-e:1b", "qwen4-exuo"]) == "qwen4-exuo"
assert bench.default_model(["gemma4:31b", "falcon-e:1b"]) == "falcon-e:1b"
assert bench.default_model(["gpt-oss:20b"]) == "gpt-oss:20b"

with tempfile.TemporaryDirectory() as tmp:
    bench.RESULTS = Path(tmp) / "benchmarks"
    bench.README = Path(tmp) / "README.md"
    intro, tail = "Before\n" + bench.START, bench.END + "\nAfter\n"
    bench.README.write_text(intro + "\n" + tail)
    first = chat(conversation())
    same_gpu = dict(chat(conversation(8)), model="bonsai:8b")
    bench.save([record(sample()), first, same_gpu])
    other = dict(first, hardware="CPU B", backend="cpu", model="bitnet:2b")
    bench.save([other, dict(other, model="gemma4:31b")])
    second = bench.result_path("CPU B", "cpu", chat=True)
    untouched = second.read_bytes()
    # Only one model can complete on this GPU. Preserve its other model,
    # including the previous measurement when the subprocess exits early.
    failed = subprocess.CompletedProcess([], 1, stdout="")
    measured = subprocess.CompletedProcess([], 0, stdout=conversation(4))
    with patch.object(bench, "available", return_value=["gemma4:31b", "bonsai:8b"]), \
            patch.object(bench, "query", return_value="abcdef012345"), \
            patch.object(bench, "hardware", return_value="GPU A"), \
            patch.object(bench.subprocess, "run", side_effect=[measured, failed]) as run, \
            patch.object(sys, "argv", ["benchmark", "--backend", "cuda"]), \
            contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        assert bench.main() == 0
        assert run.call_count == 1
        run.reset_mock()
        run.side_effect = [measured, failed]
        sys.argv.append("--all")
        assert bench.main() == 1
        assert run.call_count == 2
        assert run.call_args_list[0].kwargs["input"] == bench.CHAT + "\n"
        assert "CFLLM_NO_DRAFT" not in run.call_args_list[0].kwargs["env"]
    bench.check()
    table = bench.README.read_text()
    assert second.read_bytes() == untouched
    assert bench.read_results(True)["GPU A", "cuda", "bonsai:8b"] == same_gpu
    assert table.startswith(intro) and table.endswith(tail)
    assert table.count("GPU A") == table.count("CPU B") == 1
    assert "| Model | CPU B (CPU) | GPU A (CUDA) |" in table
    assert "| — | 8.00 |" in table and "| 9.10 | — |" in table and "| 9.10 | 4.00 |" in table
    assert "Decode tokens" not in table and "make update-readme-benchmark" in table
    assert f"> {bench.PROMPT}" in table and "doc/ai-benchmark.md" in table and "ai-benchmark-chat.txt" in table
    assert bench.render(table, bench.read_results(True)) == table
    expect_failure(bench.save, [dict(first, hardware="GPU/A")])
    expect_failure(bench.save, [dict(first, hardware="GPU | A")])
    expect_failure(bench.save, [dict(first, prompt_sha256="b" * 64)])
    expect_failure(bench.render, tail, bench.read_results(True))
    assert bench.README.read_text() == table
    bench.README.write_text(intro + "\nStale results\n" + tail)
    expect_failure(bench.check)
    bench.save([])
    assert bench.README.read_text() == table
    second.write_bytes(untouched + untouched)
    expect_failure(bench.read_results, True)
print("README benchmark checks passed")
