"""Parse GPU profiles without a checkpoint, GPU, external engine or network."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
gpu = root/"etc/gpu"


def invoke(*args, ok=False):
    result = subprocess.run([root/"cfllm", *args], cwd=work, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=10)
    assert (result.returncode == 0) == ok, (args, result.stdout)
    return result.stdout


with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    env = dict(os.environ, HOME=tmp, PATH=tmp)
    # Keep both help spellings in sync with literal runtime lookups, including
    # the Strata launcher. Each provider chooses its own key_env at runtime.
    help_text = invoke("-h", ok=True)
    assert help_text == invoke("--help", ok=True)
    assert "--auto" in help_text and "--auto" in invoke("help", "options", ok=True)
    assert "--json" in help_text and "--learn[=FILE]" in help_text
    index_names = set(re.findall(r"\b[A-Z][A-Z_0-9]+\b", help_text))
    assert len(help_text.splitlines()) <= 24
    for cmd in ("run", "chat", "diffusion", "pull", "list", "search", "inspect", "inkling", "bench", "compact", "quantize",
                "distill", "prepare", "tune", "eval", "split", "merge"):
        detail = invoke("help", cmd, ok=True)
        assert detail == invoke(cmd, "--help", ok=True) == invoke(cmd, "-h", ok=True)
        assert cmd in detail and detail != help_text
    invoke("help", "missing")
    help_text = invoke("help", "env", ok=True)
    assert help_text in invoke("help", "all", ok=True)
    documented = set(re.findall(r"^    ([A-Z][A-Z_0-9]+)(?=[ =])", help_text, re.M))
    variables = {"PATH"}
    sources = [p for p in (root/"src").rglob("*")
               if p.suffix in (".c", ".h", ".m", ".inc", ".chpl", ".hip", ".cu")]
    for source in [*sources, root/"tools/inkling.py"]:
        text = source.read_text()
        # Shared helpers can take the name as a parameter.
        variables.update(re.findall(r'"(CFLLM_[A-Z0-9_]+)"', text))
        variables.update(re.findall(r'(?:\bgetenv|os\.environ\.get)\s*\(\s*"([A-Z][A-Z0-9_]*)"', text))
    assert not variables - documented, sorted(variables - documented)
    assert not variables - index_names, sorted(variables - index_names)
    assert "key_env" in help_text
    assert "CFLLM_G4_LEARN=:memory:" in help_text and "CFLLM_G4_LEARN=FILE" in help_text

    profile = work/"local.toml"
    # Record the launcher's argv, without starting an engine.
    stub = work/"python3"
    stub.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    stub.chmod(0o755)
    for pack in ("inkling:sq15", "missing.strata"):
        assert "Expected SC117" in invoke("inspect", pack)
    template = (gpu/"inkling.toml").read_text().replace("../../build/models/", "packs/")
    profile.write_text(template)
    args = invoke("--hip", "-c", "2048", "-n", "3", "run", profile, "--fetch", ok=True).splitlines()
    assert args[1:-1] == ["--backend", "hip", "--context", "2048", "--tokens", "3",
                          "--prompt=--fetch", "--"]
    assert Path(args[-1]).parent == work/"packs"
    args = invoke("-p", "9501", "--dflash", profile, ok=True).splitlines()
    assert args[1:-1] == ["--backend", "cuda", "--context", "8192", "--gateway-port", "9501",
                          "--draft", "dflash2", "--"]
    for port in (8101, 8103, 8181, 65535):
        profile.write_text(template.replace("8181", str(port)))
        args = invoke(profile, ok=True).splitlines()
        assert args[args.index("--gateway-port")+1] == str(port)
    assert "--check" in invoke("inspect", gpu/"inkling.toml", ok=True)
    for model, before, after in [
        ("qwen3", "threads = 8", "threads = 0"),
        ("qwen3", "raw = false", "raw = 0"),
        ("gemma4", 'device = "cuda"', 'device = "hybrid"'),
        ("inkling", "context = 8192", "context = -1"),
        ("inkling", "port = 8181", "port = 8102"),
        ("inkling", "dflash = false", 'dflash = "no"'),
        ("gptoss", 'device = "cuda"', 'device = "cpu"'),
    ]:
        source = (gpu/(model+".toml")).read_text()
        assert before in source
        profile.write_text(source.replace(before, after).replace("gemma4:31b", "absent.gguf"))
        assert "Invalid settings" in invoke("inspect", profile)

    gemma = (root/"etc/gemma4.toml").read_text().replace("gemma4:31b", "missing.gguf")
    profile.write_text(gemma.replace('device = "cuda"', 'device = "metal"'))
    assert "Invalid settings" not in invoke("inspect", profile)
    assert 'assistant = "auto"' in gemma
    for value in ('"auto"', '"weights/draft.safetensors"', 'true', '1'):
        profile.write_text(gemma.replace('assistant = "auto"', 'assistant = ' + value))
        log = invoke("inspect", profile)
        assert ("Invalid settings" in log) == (value in ("true", "1")), log

    for value in ('true', 'false', '":memory:"', '"state/replay"', '"~/replay"'):
        profile.write_text(gemma + "\nlearn = " + value + "\n")
        log = invoke("inspect", profile)
        assert "Invalid settings" not in log, log
    for value in ('1', '""', '[]', '"' + 'x'*1024 + '"'):
        profile.write_text(gemma + "\nlearn = " + value + "\n")
        assert "Invalid settings" in invoke("inspect", profile)
    for flags in (("--learn=",), ("--learn", "--no-learn"), ("--learn=a", "--learn=b")):
        assert "Specify one" in invoke(*flags, profile)
    assert "requires Gemma 4" in invoke("--learn", "inspect", profile)
    assert "File replay requires Gemma 4" in invoke("--learn=state", gpu/"qwen3.toml")
    assert "File replay requires Gemma 4" in invoke("--learn=state", "run", "qwen3", "absent", "hi")
    qwen = (gpu/"qwen3.toml").read_text()
    for value in ("true", "false"):
        profile.write_text(qwen.replace("raw = false", "raw = false\ntensor_cores = " + value))
        assert "absent.json" in invoke("run", profile, "--chat", "absent.json")
    profile.write_text(qwen.replace("raw = false", "raw = false\ntensor_cores = 1"))
    assert "Invalid" in invoke("run", profile, "--chat", "absent.json")
    for model in ((gpu/"qwen3.toml",), ("qwen3", "absent")):
        assert "require CUDA" in invoke("--cpu", "--tensor-cores", "run", *model, "hi")
        for flag in ("--tensor-cores", "--no-tensor-cores"):
            assert "absent.json" in invoke("--cuda", flag, "run", *model, "--chat", "absent.json")
    for value in ('true', 'false', '":memory:"', '1', '[]', '""', '"state"'):
        profile.write_text(qwen.replace("raw = false", "raw = false\nlearn = " + value))
        log = invoke("inspect", profile)
        assert ("Invalid settings" in log) == (value not in ('true', 'false', '":memory:"')), log
    for source, table in ((gemma, "[gemma4]"), (qwen, "[qwen3]")):
        for value in ('true', '""', '1', '"training.jsonl"'):
            profile.write_text(source.replace(table, table + "\nlearn_from = " + value))
            log = invoke("inspect", profile)
            assert ("Invalid settings" in log) == (value != '"training.jsonl"'), log
    assert "requires Qwen3" in invoke("--learn-from", "x", "--no-learn", profile)
    assert "requires Qwen3" in invoke("--learn-from", "x", gpu/"stories.toml")
    assert "Specify --learn-from" in invoke("--learn-from", "x", "--learn-from", "y", profile)
    assert "absent.json" in invoke("--learn-from", "x", "run", "qwen3", "absent", "--chat", "absent.json")
    for flag in ("--learn", "--no-learn"):
        assert "absent.json" in invoke(flag, "run", gpu/"qwen3.toml", "--chat-stream", "absent.json")
        assert "absent.json" in invoke(flag, "run", "qwen3", "absent", "--chat-stream", "absent.json")
    assert "requires Gemma 4" in invoke("--learn=state", "run", gpu/"stories.toml", "hi")
    for path in (gpu/"gptoss.toml", gpu/"qwen4.toml", root/"etc/glm-flash.toml"):
        template = path.read_text().replace("../../build/models/", "missing/")
        template = template.replace('"glm-4.7-flash"', '"missing.gguf"')
        for value in ("true", "false", "1", '"state"', '":memory:"'):
            profile.write_text(template.replace('device = "cuda"', 'device = "cuda"\nlearn = ' + value))
            log = invoke("--learn=state", profile)
            if value in ("true", "false"):
                assert "File replay requires Gemma 4" in log, log
            else:
                assert "Invalid settings" in log, log
        for value in ("true", "1", '""', '"training.jsonl"'):
            profile.write_text(template.replace('device = "cuda"', 'device = "cuda"\nlearn_from = ' + value))
            log = invoke("run", profile, "hi")
            if value == '"training.jsonl"':
                assert "require a local server" in log, log
                assert "require a local server" not in invoke("--no-learn", "run", profile, "hi")
            else:
                assert "Invalid settings" in log, log
        assert "require a local server" in invoke("--learn-from", "x", "run", path, "hi")
    for option in ("--mtp", "--dflash", "--hip"):
        log = invoke("--learn-from", "x", option, gpu/"qwen4.toml")
        assert "Qwen4 learning requires CUDA without MTP or DFlash2" in log, log
    assert "learning requires local CUDA or HIP" in invoke("--learn-from", "x", "--cpu", gpu/"gptoss.toml")
    for option in ("--mtp", "--dflash", "--hip"):
        log = invoke("--learn", option, gpu/"qwen4.toml")
        assert "Qwen4 learning requires CUDA without MTP or DFlash2" in log, log
    assert "learning requires local CUDA or HIP" in invoke("--learn", "--cpu", gpu/"gptoss.toml")
    assert not (work/"state").exists()

    assert "one worker" in invoke("-j", "2", gpu/"qwen3.toml")
    assert "absent.json" in invoke("--hip", "run", gpu/"qwen3.toml", "--chat", "absent.json")
    for name in ("qwen3", "gemma4"):
        source = (gpu/(name+".toml")).read_text().replace("gemma4:31b", "missing.gguf")
        profile.write_text(source.replace('"cuda"', '"hip"'))
        log = invoke("inspect", profile)
        assert "Invalid settings" not in log
        if name == "qwen3":
            assert str(work/"tensorrt-edgellm-workspace/qwen3-8b") in log
    log = invoke("--hip", "-n", "1", "run", gpu/"qwen4.toml", "hi")
    assert "Cannot load Qwen4 target" in log
    for name in ("stories", "gptoss"):
        source = (gpu/(name+".toml")).read_text().replace("../../build/models/", "missing/")
        profile.write_text(source.replace('"cuda"', '"hip"'))
        assert "missing/" in invoke("run", profile, "hi")

    if sys.platform == "linux":
        env.update(CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1")
        # A GPU profile is portable with --auto. A forced device still wins
        # in either order, even when the host has no visible devices.
        exuo = root/"etc/qwen4-exuo.toml"
        for args in ((exuo,), ("run", exuo, "hi"), ("chat", exuo)):
            log = invoke("--auto", *args)
            assert "Auto device: CPU" in log and "Cannot load Qwen4 target" in log, log
            assert "Tensor Cores:" not in log and "82%" in log
        for flags in (("--auto", "--cuda"), ("--cuda", "--auto")):
            log = invoke(*flags, "--no-expert-mass", exuo)
            assert "Tensor Cores:" in log and "82%" not in log
            assert "Tensor Cores:" not in invoke(*flags, "--no-tensor-cores", exuo)
        assert "requires a local model" in invoke("--auto", root/"etc/cfllm.toml")
        assert "requires generation" in invoke("--auto", "inspect", exuo)
        assert "Specify --auto once" in invoke("--auto", "--auto", exuo)
        assert "device option" in invoke("--auto", "--cpu", "--cuda", exuo)
        for model in ((gpu/"qwen3.toml",), ("qwen3", "absent")):
            log = invoke("run", "--auto", *model, "--chat", "absent.json")
            assert "Auto device: CPU" in log and "absent.json" in log, log
        assert "Auto device: CPU" in invoke("inkling", "--auto", "missing.strata", "hi")
        assert "No CUDA or HIP GPU" in invoke("--auto", gpu/"gptoss.toml")
        source = (root/"etc/gptoss.toml").read_text().replace("../build/models/", "missing/")
        for setting in ("", 'device = "auto"'):
            profile.write_text(source + "\n" + setting + "\n")
            log = invoke(profile)
            assert "No CUDA or HIP GPU" in log and "dylib" not in log, log
            assert "missing/" in invoke("--cuda", profile)
        assert "requires macOS" in invoke("--metal", profile)
print("GPU profiles, relative weights, device overrides and launcher arguments passed")
