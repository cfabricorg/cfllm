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
CHAT = (ROOT / "doc/ai-benchmark-chat.txt").read_text().strip()
CHAT_LIMIT = 512
if len(CHAT.splitlines()) != 6 or CHAT.splitlines()[0] != PROMPT:
    sys.exit("expected six coding turns starting with doc/ai-benchmark.txt")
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
CHAT_FILES = {**FILES, "qwen4-35b": "etc/qwen4.toml", "qwen4-mtp": "etc/qwen4.toml",
              "gemma4:31b": "etc/gemma4.toml"}
CHAT_NAMES = {k: v for k, v in NAMES.items() if k != "stories260k"}
CHAT_NAMES.update({"qwen4-exuo": "Qwen4 ExUO (DFlash2)", "qwen4-35b": "Qwen4 35B A3B (DFlash2)",
                   "qwen4-mtp": "Qwen4 35B A3B (MTP)"})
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


def available(backend, single=False):
    inventory = subprocess.check_output(["./cfllm", "list", "--local", "--json"], cwd=ROOT)
    local = {row["shortcut"] for row in json.loads(inventory)["models"] if row.get("shortcut")}
    files = FILES if single else CHAT_FILES
    variants = NAMES if single else CHAT_NAMES
    for model in variants:
        if model == "qwen4-exuo" and backend != "cuda":
            continue
        if backend == "metal" and model != "gpt-oss:20b":
            continue
        if backend == "cpu" and model == "gpt-oss:20b":
            continue
        if model not in files:
            if model in local:
                yield model
            continue
        file = ROOT / files[model]
        if not file.is_file():
            continue
        if file.suffix == ".toml":
            cfg = tomllib.loads(file.read_text())
            sections = ("local", "gptoss", "inkling", "qwen3", "snapshot", "gemma4")
            section = next((cfg[k] for k in sections if k in cfg), {})
            name = section.get("weights", section.get("target"))
            if not name:
                continue
            if not single and model in ("qwen4-exuo", "qwen4-35b"):
                draft = section.get("draft")
                if not draft or not (file.parent / Path(draft).expanduser()).is_dir():
                    continue
            path = file.parent / Path(name).expanduser()
            if name not in local and not path.exists():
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


def chat_command(model, backend):
    flags = []
    if model == "qwen4-mtp":
        flags.append("--mtp")
    if model == "qwen3-8b" and backend == "cuda":
        flags.append("--tensor-cores")
    if model in ("qwen4-35b", "qwen4-mtp") and backend == "cpu":
        flags.append("--no-expert-mass")
    return ["./cfllm", "chat", "--json", "--timings", "-n", str(CHAT_LIMIT),
            "--" + backend, *flags, CHAT_FILES.get(model, model)]


def validate_chat(row):
    model = row["model"]
    if (model not in CHAT_NAMES or row["prompt_sha256"] != sha256(CHAT.encode()).hexdigest() or
            row["limit"] != CHAT_LIMIT or len(row["turns"]) != len(CHAT.splitlines())):
        raise ValueError(f"{model} needs one complete coding conversation")
    for t in row["turns"]:
        if (not re.fullmatch(r"[0-9a-f]{64}", t["output_sha256"]) or
                t["draft"] not in ("mtp", "dflash2", "none", "other") or
                not all(type(t[k]) is int and t[k] >= 0 for k in
                        ("generated", "prompt_n", "cached_n", "predicted_n", "proposed", "accepted")) or
                not 0 < t["predicted_n"] < t["generated"] <= CHAT_LIMIT or
                not t["prompt_n"] + t["cached_n"] or t["accepted"] > t["proposed"] or
                not all(type(t[k]) in (float, int) and math.isfinite(t[k]) and t[k] >= 0 for k in
                        ("predicted_ms", "wall_ms", "prompt_ms", "predicted_per_second")) or
                not 0 < t["predicted_ms"] <= t["wall_ms"] or
                not math.isclose(t["predicted_per_second"], t["predicted_n"] * 1000 / t["predicted_ms"],
                                 rel_tol=1e-4, abs_tol=1e-5)):
            raise ValueError(f"invalid turn in {model} chat")
    if model.startswith("qwen4-"):
        method = "mtp" if model == "qwen4-mtp" else "dflash2"
        if not any(t["draft"] == method and t["proposed"] for t in row["turns"]):
            raise ValueError(f"{model} made no {method} proposals")
    if row["turns"][0]["cached_n"] != 0:
        raise ValueError("the first turn must start with an empty cache")


def chat_record(model, backend, device, revision, date, data):
    turns = []
    for line in data.splitlines():
        reply = json.loads(line)
        if reply["role"] != "assistant" or not reply["content"].strip():
            raise ValueError("expected an assistant reply on every turn")
        turns.append(dict(reply["timings"], output_sha256=sha256(reply["content"].encode()).hexdigest()))
    row = dict(model=model, backend=backend, hardware=device, date=date, revision=revision,
               prompt_sha256=sha256(CHAT.encode()).hexdigest(), limit=CHAT_LIMIT, turns=turns)
    validate(row)
    return row


def speed(row):
    if "turns" in row:
        return statistics.median(t["predicted_per_second"] for t in row["turns"][1:])
    return statistics.median(row["rates"])


def result_path(device, backend, chat=False):
    slug = re.sub("[^a-z0-9]+", "-", device.lower()).strip("-")
    if (not slug or device != device.strip() or
            not re.fullmatch(r"[\w .()+,@/-]{1,100}", device)):
        raise ValueError("use a short hardware name without Markdown or private identifiers")
    return (RESULTS / "chat" if chat else RESULTS) / f"{slug}-{backend}.jsonl"


def validate(row):
    if (row["backend"] not in BACKENDS or
            not re.fullmatch(r"[0-9a-f]{12,40}|unknown", row["revision"]) or
            datetime.strptime(row["date"], "%Y-%m-%d").date().isoformat() != row["date"]):
        raise ValueError("invalid backend, revision or date")
    result_path(row["hardware"], row["backend"])
    if "turns" in row:
        return validate_chat(row)
    if (row["model"] not in NAMES or
            row["prompt_sha256"] != sha256(PROMPT.encode()).hexdigest() or
            not re.fullmatch(r"[0-9a-f]{64}", row["output_sha256"]) or
            type(row["decode_tokens"]) is not int or not 0 < row["decode_tokens"] < LIMIT or
            not isinstance(row["rates"], list) or len(row["rates"]) != REPEAT or
            not all(type(x) in (float, int) and math.isfinite(x) and x > 0 for x in row["rates"])):
        raise ValueError(f"invalid benchmark record for {row.get('model')}")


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


def read_results(chat=False):
    records = {}
    folder = RESULTS / "chat" if chat else RESULTS
    for path in sorted(folder.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            validate(row)
            if result_path(row["hardware"], row["backend"], "turns" in row) != path:
                raise ValueError(f"hardware or backend does not match {path}")
            if key(row) in records:
                raise ValueError(f"duplicate result in {path}")
            records[key(row)] = row
    return records


def matrix(records, names):
    devices = sorted({k[:2] for k in records})
    models = sorted({k[2] for k in records}, key=names.get)
    headers = [f"{name} ({'Metal' if backend == 'metal' else backend.upper()})"
               for name, backend in devices]
    yield "| Model | " + " | ".join(headers) + " |"
    yield "|---|" + "---:|" * len(devices)
    for model in models:
        cells = []
        for device, backend in devices:
            row = records.get((device, backend, model))
            cells.append(f"{speed(row):,.2f}" if row else "—")
        yield f"| {names[model]} | " + " | ".join(cells) + " |"


def render(markdown, records):
    if not records:
        raise ValueError("no measurements in doc/benchmarks/chat")
    if markdown.count(START) != 1 or markdown.count(END) != 1:
        raise ValueError("expected one benchmark table in README.md")
    prefix, rest = markdown.split(START)
    _, suffix = rest.split(END)
    lines = ["Each cell shows **median decode tok/s on turns 2–6** of one `./cfllm chat` session.",
             "The six prompts in [`doc/ai-benchmark-chat.txt`](doc/ai-benchmark-chat.txt) start with this request.", "",
             f"> {CHAT.splitlines()[0]}", "",
             "Follow-ups ask for a streaming fix, a regression test, a new sort key, a review",
             f"and more tests. Each reply can use up to {CHAT_LIMIT} tokens. A dash means unmeasured.", "",
             "Run `make update-readme-benchmark` for one local model (prefers Qwen4 ExUO).",
             "Use `AI_BENCH_ARGS='--all'` for a full sweep. Find the reusable prompt in [`doc/ai-benchmark.md`](doc/ai-benchmark.md).",
             "A run updates only this machine’s column and keeps earlier results for skipped or failed models.",
             "[Detailed results](doc/benchmarks) include every turn, cache hits, draft acceptance and a",
             "single-prompt comparison.", ""]
    lines.extend(matrix(records, CHAT_NAMES))
    return prefix + START + "\n" + "\n".join(lines) + "\n" + END + suffix


def details(records, singles):
    lines = ["# CFLLM measurements", "",
             "Each row covers one [coding conversation](../ai-benchmark-chat.txt). "
             "See [how to reproduce it](../ai-benchmark.md).",
             "The [README](../../README.md#measured-generation-speed) uses the median decode rate of "
             "the five follow-ups. The first turn pays for a fresh context.", "",
             "## Chat by turn", "",
             "Turn rates are decode tok/s. Follow-up output tok/s divides all tokens on turns 2–6 by "
             "their combined wall time, including prompt processing. Cached counts include repeated "
             "prefixes across turns. Draft counts show accepted tokens over proposals. "
             "Capped counts include all six turns. The [JSONL files](chat) retain every timing and hash.",
             ""]
    for device, backend in sorted({k[:2] for k in records}):
        rows = [r for k, r in records.items() if k[:2] == (device, backend)]
        lines.extend([f"### {device} ({backend.upper()})", "",
                      "| Model | Turn 1 | 2 | 3 | 4 | 5 | 6 | Follow-up output tok/s | Cached | Drafts | Capped |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for row in sorted(rows, key=lambda r: CHAT_NAMES[r["model"]]):
            turns = row["turns"]
            rates = " | ".join(f"{t['predicted_per_second']:.2f}" for t in turns)
            follow = turns[1:]
            total = sum(t["generated"] for t in follow) * 1000 / sum(t["wall_ms"] for t in follow)
            cached = sum(t["cached_n"] for t in follow)
            drafts = sum(t["proposed"] for t in follow)
            accepted = sum(t["accepted"] for t in follow)
            capped = sum(t["generated"] == CHAT_LIMIT for t in turns)
            ratio = f"{accepted}/{drafts}" if drafts else "—"
            lines.append(f"| {CHAT_NAMES[row['model']]} | {rates} | {total:.2f} | {cached} | {ratio} | {capped}/6 |")
        lines.append("")
    lines.extend(["## Single prompt without drafting", "",
                  "This separate baseline runs the [first prompt](../ai-benchmark.txt) through "
                  f"`cfllm bench` with a {LIMIT}-token limit. Cells show median decode tok/s from three "
                  "matching runs after a warmup. Models without a chat template, including TinyStories, "
                  "can run here. Hardware files in this directory contain the samples.", ""])
    lines.extend(matrix(singles, NAMES))
    return "\n".join(lines) + "\n"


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
    singles = read_results()
    chats = read_results(True)
    outputs = {}
    for row in results:
        validate(row)
        device, backend, _ = key(row)
        chat = "turns" in row
        path = result_path(device, backend, chat)
        records = chats if chat else singles
        records[key(row)] = row
        outputs[path] = device, backend, records
    updated = render(README.read_text(), chats)
    report = details(chats, singles)
    for path, (device, backend, records) in outputs.items():
        if path.exists() and any(json.loads(line)["hardware"] != device for line in path.read_text().splitlines()):
            raise ValueError(f"hardware name collision in {path}")
        lines = [json.dumps(records[k], ensure_ascii=False) for k in sorted(records) if k[:2] == (device, backend)]
        replace(path, "\n".join(lines) + "\n")
    replace(RESULTS / "README.md", report)
    replace(README, updated)


def check():
    chats, singles = read_results(True), read_results()
    if (README.read_text() != render(README.read_text(), chats) or
            (RESULTS / "README.md").read_text() != details(chats, singles)):
        raise ValueError("benchmark tables are stale. Run python3 tools/ai-benchmark.py --render")


def default_backend():
    if platform.system() == "Darwin" and (ROOT / "build/gptoss.dylib").is_file():
        return "metal"
    if hardware("cuda"):
        return "cuda"
    return "cpu"


def default_model(ready):
    # Keep a routine refresh to one conversation, even with a large cache.
    for model in ("stories260k", "qwen4-exuo", "falcon-e:1b", "qwen4-mtp"):
        if model in ready:
            return model
    return ready[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", help="model IDs from --list, default one local model")
    parser.add_argument("--all", action="store_true", help="benchmark every available model on this backend")
    parser.add_argument("--hardware", help="public hardware label, e.g. AMD Radeon RX 6800")
    parser.add_argument("--backend", choices=BACKENDS, help="override device detection")
    parser.add_argument("--single", action="store_true", help="run the separate draft-disabled baseline")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="list available local models without downloading")
    mode.add_argument("--check", action="store_true", help="check the committed table offline")
    mode.add_argument("--render", action="store_true", help="rebuild the table from recorded results")
    args = parser.parse_args()
    if args.all and (args.models or args.check or args.render or args.list):
        parser.error("--all cannot be combined with model IDs or offline modes")
    if args.check or args.render:
        if args.models:
            parser.error("offline modes do not run models")
        if args.render:
            save([])
        else:
            check()
        return 0
    args.backend = args.backend or default_backend()
    ready = list(available(args.backend, args.single))
    if args.list:
        for name in ready:
            print(name, (NAMES if args.single else CHAT_NAMES)[name], sep="\t")
        return 0
    names = NAMES if args.single else CHAT_NAMES
    if set(args.models) - set(names) or not ready:
        parser.error(f"choose a local model for {args.backend} from --list")
    device = args.hardware or hardware(args.backend)
    if not device:
        parser.error("specify the hardware with --hardware")
    result_path(device, args.backend)
    check()
    revision = query("git", "rev-parse", "--short=12", "HEAD") or "unknown"
    env = {k: v for k, v in os.environ.items() if not k.startswith("CFLLM_")}
    if args.single:
        env.update(CFLLM_NO_DRAFT="1", CFLLM_FLASH_NO_DRAFT="1", CFLLM_GPT_NO_DRAFT="1")
    failed = False
    selected = args.models or (ready if args.all else [default_model(ready)])
    for model in dict.fromkeys(selected):
        if model not in ready:
            print(f"Skipped {model}. Unavailable for {args.backend} on this machine.", file=sys.stderr)
            failed = True
            continue
        print(f"{model} on {device} ({args.backend})", flush=True)
        cmd = command if args.single else chat_command
        run = subprocess.run(cmd(model, args.backend), input=None if args.single else CHAT + "\n",
                             cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE)
        try:
            if run.returncode:
                raise ValueError(f"cfllm exited with status {run.returncode}")
            date = datetime.now(timezone.utc).date().isoformat()
            collect = record if args.single else chat_record
            row = collect(model, args.backend, device, revision, date, run.stdout)
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            print(f"Skipped {model}. {error}", file=sys.stderr)
            failed = True
            continue
        save([row])
        print(f"Recorded {speed(row):.2f} tok/s", flush=True)
    return int(failed)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, TypeError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
