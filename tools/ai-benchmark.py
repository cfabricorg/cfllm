#!/usr/bin/env python3
"""Measure local CFLLM decode rates and refresh the README table."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import tomllib

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
RESULTS = ROOT / "doc/benchmarks"
PROMPT = (ROOT / "doc/ai-benchmark.txt").read_text().strip()
START = "<!-- ai-benchmark:start -->"
END = "<!-- ai-benchmark:end -->"
REPEAT, LIMIT = 3, 48
# The key is stable across machines. Only the local paths vary.
FILES = {
    "stories260k": "etc/gguf.toml",
    "gpt-oss:20b": "etc/gptoss.toml",
    "inkling:sq15": "etc/gpu/inkling-native.toml",
    "qwen3-8b": "etc/gpu/qwen3.toml",
    "qwen4-35b": "etc/gpu/qwen4.toml",
    "qwen4-exuo": "etc/qwen4-exuo.toml",
    "gemma4-code": "build/models/gemma4-code-16128.gguf",
    "gemma4-q4k": "build/models/gemma4-31b-q4_k.gguf",
}
NAMES = {
    "stories260k": "TinyStories 260K",
    "falcon-e:1b": "Falcon-E 1B",
    "falcon-e:3b": "Falcon-E 3B",
    "bitnet:2b": "BitNet 2B",
    "sophon:4b": "Sophon 4B",
    "bonsai:8b": "Bonsai 8B",
    "qwen3-8b": "Qwen3 8B NVFP4",
    "copaw-flash:9b": "CoPaw Flash 9B",
    "glm-4.6v-flash": "GLM-4.6V Flash",
    "glm-4.7-flash": "GLM-4.7 Flash",
    "gpt-oss:20b": "GPT-OSS 20B",
    "inkling:sq15": "Inkling 2 Mini SQ15",
    "gemma4:31b": "Gemma 4 31B Q4_K_M",
    "gemma4-q4k": "Gemma 4 31B Q4_K",
    "gemma4-code": "Gemma 4 compact, FFN 16128",
    "qwen4-35b": "Qwen4 35B A3B NVFP4",
    "qwen4-exuo": "Qwen4 ExUO, Latin vocabulary",
    "gemma3:4b": "Gemma 3 4B Q4_K_M",
    "llama3.1:8b": "Llama 3.1 8B Q4_K_M",
    "qwen3:8b": "Qwen3 8B Q4_K_M",
    "qwen3:30b": "Qwen3 30B A3B Q4_K_M",
    "qwen3-coder:30b": "Qwen3 Coder 30B A3B",
    "deepseek-v4-distill:9b": "DeepSeek V4 Flash distill 9B",
    "sky-t1-flash:32b": "Sky-T1 Flash 32B",
    "reka-flash:3": "Reka Flash 3",
    "reka-flash:3.1": "Reka Flash 3.1",
    "micius-flash": "Micius Flash",
    "salience-flash": "Salience 1.5 Flash",
    "sophon:32b": "Sophon 32B",
}
BACKENDS = ("cpu", "cuda", "hip", "metal")


def query(*command):
    try:
        lines = subprocess.check_output(command, cwd=ROOT, text=True, timeout=10,
                                        stderr=subprocess.DEVNULL).splitlines()
        return lines[0].strip() if len(lines) == 1 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def hardware(backend):
    if backend in ("cpu", "cuda"):
        board = Path("/proc/device-tree/model")
        if board.is_file():
            name = board.read_text().rstrip("\0\n").removesuffix(" Developer Kit")
            if backend == "cpu" or "Jetson" in name:
                return name
    if backend == "cuda":
        if os.getenv("CUDA_VISIBLE_DEVICES"):
            return ""
        return query("nvidia-smi", "--query-gpu=name", "--format=csv,noheader")
    if backend in ("cpu", "metal") and platform.system() == "Darwin":
        return query("sysctl", "-n", "machdep.cpu.brand_string")
    if backend == "cpu" and Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return ""


def available(backend):
    inventory = subprocess.check_output(["./cfllm", "list", "--local", "--json"], cwd=ROOT)
    local = {row["shortcut"] for row in json.loads(inventory)["models"] if row.get("shortcut")}
    for model in NAMES:
        if model == "qwen4-exuo" and backend != "cuda":
            continue
        if backend == "metal" and model != "gpt-oss:20b":
            continue
        if backend == "cpu" and model == "gpt-oss:20b":
            continue
        if model not in FILES:
            if model in local:
                yield model
            continue
        file = ROOT / FILES[model]
        if not file.is_file():
            continue
        if file.suffix == ".toml":
            cfg = tomllib.loads(file.read_text())
            section = next((cfg[k] for k in ("local", "gptoss", "inkling", "qwen3", "snapshot") if k in cfg), {})
            name = section.get("weights", section.get("target"))
            if not name:
                continue
            path = file.parent / Path(name).expanduser()
            if not path.exists():
                continue
        yield model


def command(model, backend):
    flags = []
    if model.startswith(("gemma4", "qwen4-")):
        flags.append("--no-mtp")
    if model == "qwen4-exuo":
        flags.extend(["--no-dflash", "--no-expert-mass"])
    if backend == "cuda" and model in ("qwen3-8b", "qwen4-35b", "qwen4-exuo"):
        flags.append("--tensor-cores")
    return ["./cfllm", "bench", "--" + backend, "--warmup", "--repeat", str(REPEAT),
            "-n", str(LIMIT), *flags, FILES.get(model, model), PROMPT]


def result_path(device, backend):
    slug = re.sub("[^a-z0-9]+", "-", device.lower()).strip("-")
    if (not slug or device != device.strip() or
            not re.fullmatch(r"[\w .()+,@/-]{1,100}", device)):
        raise ValueError("use a short hardware name without Markdown or private identifiers")
    return RESULTS / f"{slug}-{backend}.jsonl"


def validate(row):
    if (row["model"] not in NAMES or row["backend"] not in BACKENDS or
            not re.fullmatch(r"[0-9a-f]{12,40}|unknown", row["revision"]) or
            datetime.strptime(row["date"], "%Y-%m-%d").date().isoformat() != row["date"] or
            row["prompt_sha256"] != sha256(PROMPT.encode()).hexdigest() or
            not re.fullmatch(r"[0-9a-f]{64}", row["output_sha256"]) or
            type(row["decode_tokens"]) is not int or not 0 < row["decode_tokens"] < LIMIT or
            not isinstance(row["rates"], list) or len(row["rates"]) != REPEAT or
            not all(type(x) in (float, int) and math.isfinite(x) and x > 0 for x in row["rates"])):
        raise ValueError(f"invalid benchmark record for {row.get('model')}")
    result_path(row["hardware"], row["backend"])


def record(model, backend, device, revision, date, data):
    rounds = [json.loads(line) for line in data.splitlines()]
    summary = rounds.pop() if rounds else {}
    if (not isinstance(summary, dict) or summary.get("summary") is not True or
            summary.get("matching_output") is not True or
            [r["round"] for r in rounds] != list(range(1, REPEAT + 1)) or
            len({(r["sha256"], r["tokens"], r["decode_tokens"]) for r in rounds}) != 1 or
            any(r["proposed"] or r["accepted"] or r["decode_tokens"] != r["tokens"] - 1
                or not 1 < r["tokens"] <= LIMIT for r in rounds)):
        raise ValueError(f"{model} needs three matching runs without drafts")
    rates = [r["decode_tok_s"] for r in rounds]
    if statistics.median(rates) != summary["median_decode_tok_s"]:
        raise ValueError(f"{model} median differs from the bench summary")
    row = dict(model=model, backend=backend, hardware=device, date=date, revision=revision,
               prompt_sha256=sha256(PROMPT.encode()).hexdigest(), output_sha256=rounds[0]["sha256"],
               decode_tokens=rounds[0]["decode_tokens"], rates=rates)
    validate(row)
    return row


def key(row):
    return row["hardware"], row["backend"], row["model"]


def read_results():
    records = {}
    for path in sorted(RESULTS.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            validate(row)
            if result_path(row["hardware"], row["backend"]) != path:
                raise ValueError(f"hardware or backend does not match {path}")
            if key(row) in records:
                raise ValueError(f"duplicate result in {path}")
            records[key(row)] = row
    return records


def matrix(records):
    devices = sorted({k[:2] for k in records})
    models = sorted({k[2] for k in records}, key=NAMES.get)
    headers = [f"{name} ({'Metal' if backend == 'metal' else backend.upper()})"
               for name, backend in devices]
    yield "| Model | " + " | ".join(headers) + " |"
    yield "|---|" + "---:|" * len(devices)
    for model in models:
        cells = []
        for device, backend in devices:
            row = records.get((device, backend, model))
            cells.append(f"{statistics.median(row['rates']):,.2f}" if row else "—")
        yield f"| {NAMES[model]} | " + " | ".join(cells) + " |"


def render(markdown, records):
    if not records:
        raise ValueError("no measurements in doc/benchmarks")
    if markdown.count(START) != 1 or markdown.count(END) != 1:
        raise ValueError("expected one benchmark table in README.md")
    prefix, rest = markdown.split(START)
    _, suffix = rest.split(END)
    lines = ["Every model received this prompt from [`doc/ai-benchmark.txt`](doc/ai-benchmark.txt).", "",
             f"> {PROMPT}", "",
             "To update the table, follow the reusable prompt in [`doc/ai-benchmark.md`](doc/ai-benchmark.md)",
             "or run `make update-readme-benchmark`. Numbers are **tok/s**. A dash means unmeasured.", ""]
    lines.extend(matrix(records))
    return prefix + START + "\n" + "\n".join(lines) + "\n" + END + suffix


def replace(path, text):
    if path.exists() and path.read_text() == text:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
        out.write(text)
    tmp = Path(out.name)
    tmp.chmod(path.stat().st_mode & 0o777 if path.exists() else 0o644)
    tmp.replace(path)


def save(results):
    records = read_results()
    for row in results:
        validate(row)
        records[key(row)] = row
    updated = render(README.read_text(), records)
    for device, backend in sorted({key(row)[:2] for row in results}):
        path = result_path(device, backend)
        if path.exists() and any(json.loads(line)["hardware"] != device for line in path.read_text().splitlines()):
            raise ValueError(f"hardware name collision in {path}")
        lines = [json.dumps(records[k], ensure_ascii=False) for k in sorted(records) if k[:2] == (device, backend)]
        replace(path, "\n".join(lines) + "\n")
    replace(README, updated)


def default_backend():
    if platform.system() == "Darwin" and (ROOT / "build/gptoss.dylib").is_file():
        return "metal"
    if hardware("cuda"):
        return "cuda"
    return "cpu"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", help="model IDs from --list, default all locally available")
    parser.add_argument("--hardware", help="public hardware label, e.g. AMD Radeon RX 6800")
    parser.add_argument("--backend", choices=BACKENDS, help="override device detection")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="list available local models without downloading")
    mode.add_argument("--check", action="store_true", help="check the committed table offline")
    mode.add_argument("--render", action="store_true", help="rebuild the table from recorded results")
    args = parser.parse_args()
    if args.check or args.render:
        if args.models:
            parser.error("offline modes do not run models")
        if args.render:
            save([])
        elif README.read_text() != render(README.read_text(), read_results()):
            parser.error("README table is stale. Run tools/ai-benchmark.py --render")
        return 0
    args.backend = args.backend or default_backend()
    ready = list(available(args.backend))
    if args.list:
        for name in ready:
            print(name, NAMES[name], sep="\t")
        return 0
    if not ready or set(args.models) - set(ready):
        parser.error(f"choose a local model for {args.backend} from --list")
    device = args.hardware or hardware(args.backend)
    if not device:
        parser.error("specify the hardware with --hardware")
    result_path(device, args.backend)
    revision = query("git", "rev-parse", "--short=12", "HEAD") or "unknown"
    env = {k: v for k, v in os.environ.items() if not k.startswith("CFLLM_")}
    env.update(CFLLM_NO_DRAFT="1", CFLLM_FLASH_NO_DRAFT="1")
    if args.backend == "metal":
        env["CFLLM_GPT_NO_DRAFT"] = "1"
    failed = False
    for model in dict.fromkeys(args.models or ready):
        print(f"{model} on {device} ({args.backend})", flush=True)
        run = subprocess.run(command(model, args.backend), cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE)
        try:
            if run.returncode:
                raise ValueError(f"bench exited with status {run.returncode}")
            date = datetime.now(timezone.utc).date().isoformat()
            row = record(model, args.backend, device, revision, date, run.stdout)
        except (ValueError, KeyError, TypeError) as error:
            print(f"Skipped {model}. {error}", file=sys.stderr)
            failed = True
            continue
        save([row])
        print(f"Recorded {statistics.median(row['rates']):.2f} tok/s", flush=True)
    return int(failed)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, TypeError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
