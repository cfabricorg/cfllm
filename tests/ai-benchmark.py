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

with tempfile.TemporaryDirectory() as tmp:
    bench.RESULTS = Path(tmp) / "benchmarks"
    bench.README = Path(tmp) / "README.md"
    intro, tail = "Before\n" + bench.START, bench.END + "\nAfter\n"
    bench.README.write_text(intro + "\n" + tail)
    first = record(sample())
    bench.save([first])
    other = dict(first, hardware="CPU B", backend="cpu", model="stories260k")
    bench.save([other])
    second = bench.result_path("CPU B", "cpu")
    untouched = second.read_bytes()
    bench.save([dict(first, rates=[3, 5, 4])])
    table = bench.README.read_text()
    assert second.read_bytes() == untouched
    assert table.startswith(intro) and table.endswith(tail)
    assert table.count("GPU A") == table.count("CPU B") == 1
    assert "| Model | CPU B (CPU) | GPU A (CUDA) |" in table
    assert "| — | 4.00 |" in table and "| 9.10 | — |" in table
    assert "Decode tokens" not in table and "make update-readme-benchmark" in table
    both = bench.read_results()
    both["CPU B", "cpu", "gemma4:31b"] = dict(other, model="gemma4:31b")
    assert "| 9.10 | 4.00 |" in bench.render(table, both)
    assert f"> {bench.PROMPT}" in table and "doc/ai-benchmark.md" in table
    assert bench.render(table, bench.read_results()) == table
    expect_failure(bench.save, [dict(first, hardware="GPU/A")])
    expect_failure(bench.save, [dict(first, hardware="GPU | A")])
    expect_failure(bench.save, [dict(first, prompt_sha256="b" * 64)])
    expect_failure(bench.render, tail, bench.read_results())
    assert bench.README.read_text() == table
    failed = subprocess.CompletedProcess([], 1, stdout="")
    with patch.object(bench, "available", return_value=["gemma4:31b"]), \
            patch.object(bench, "query", return_value="abcdef012345"), \
            patch.object(bench.subprocess, "run", return_value=failed), \
            patch.object(sys, "argv", ["benchmark", "--backend", "cuda", "--hardware", "GPU A"]), \
            contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        assert bench.main() == 1
    assert bench.README.read_text() == table
    bench.README.write_text(intro + "\nStale results\n" + tail)
    bench.save([])
    assert bench.README.read_text() == table
    second.write_bytes(untouched + untouched)
    expect_failure(bench.read_results)
print("README benchmark checks passed")
