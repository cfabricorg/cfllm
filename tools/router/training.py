"""Private Qwen3 LoRA snapshots and independent promotion checks."""
from collections import deque
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
import threading
import time
import tomllib
import uuid

from catalog import NETWORK_ERRORS, number, read_json, require, table
from grading import INVALID, answer, training_row, unique
from workers import Busy


def prompts(row):
    return {m["content"].strip() for m in row["messages"] if m["role"] == "user"}


class Trainer:
    def __init__(self, lesson, student, config, base):
        table(config, "validation directory every window epochs max_tokens timeout_seconds")
        self.lesson = lesson
        self.pool = lesson.pool
        self.model = student
        require(student.kind == "qwen3" and student.name in self.pool.managed,
                "adapter training requires a supervised Qwen3 NVFP4 profile")
        require(lesson.shadow.percent and lesson.maximum < 100,
                "enable shadow checks and leave teacher traffic for rollback")
        self.every = number(config.get("every", lesson.batch), 1, lesson.limit)
        self.window = number(config.get("window", 128), 1, 4096)
        self.epochs = number(config.get("epochs", 1), 1, 100)
        self.tokens = number(config.get("max_tokens", 128), 1, 4096)
        self.timeout = number(config.get("timeout_seconds", 1800), 1, 86400)
        with student.profile.open("rb") as f:
            q = tomllib.load(f)["qwen3"]
        require(not q.get("raw") and q.get("device", "cpu") in ("cuda", "cpu"),
                "use a CPU or CUDA chat student")
        self.weights = (student.profile.parent / Path(q["weights"]).expanduser()).resolve()
        self.flags = ["--threads", str(number(q.get("threads", 8), 1, 16))]
        if q.get("device") == "cuda":
            self.flags.append("--cuda")
            if q.get("tensor_cores"):
                self.flags.append("--tensor-cores")
        self.directory = (base / config["directory"]).resolve()
        self.manifest = self.directory / "state.json"
        validation = (base / config["validation"]).resolve(strict=True)
        require(validation != lesson.path.resolve(), "use independent validation data")
        self.validation = validation.read_bytes()
        self.cases = []
        self.held = set()
        for line in self.validation.splitlines():
            row = json.loads(line, object_pairs_hook=unique)
            messages = row["messages"]
            require(len(messages) >= 2 and messages[-1]["role"] == "assistant", "expected held-out answer")
            body = dict(model=student.upstream, messages=messages[:-1], temperature=0,
                        stream=False, max_tokens=self.tokens)
            if row.get("tools"):
                body["tools"] = row["tools"]
            result = dict(choices=[dict(message=messages[-1], finish_reason="stop")])
            expected = answer(body, result, lesson.grader)
            require(expected and training_row(body, result), "invalid validation answer")
            require(not self.held.intersection(prompts(row)), "duplicate validation prompt")
            self.held.update(prompts(row))
            self.cases.append((body, expected))
        require(self.cases, "empty validation set")
        self.identity = hashlib.sha256(self.validation + student.profile.read_bytes() +
                                       str((student.name, lesson.task, lesson.path)).encode()).hexdigest()
        self.state = dict(identity=self.identity, active=None, previous=None, rows=0,
                          promotions=0, rollbacks=0, rejected=0, status="waiting")
        self.busy = False
        self.error = None
        self.thread = threading.Thread(target=self.loop, daemon=True)
        if self.manifest.exists():
            state = json.loads(self.manifest.read_text())
            require(state["identity"] == self.identity, "use a separate directory for each training experiment")
            for name in (state["active"], state["previous"]):
                if name:
                    require(re.fullmatch(r"[a-f0-9]{32}\.adapter", name) and
                            (self.directory/name).is_file(), "missing adapter revision")
            self.state = state
            self.pool.activate(student.name, self.active())

    def active(self):
        name = self.state["active"]
        return self.directory/name if name else None

    def snapshot(self):
        return dict(self.state, busy=self.busy, error=self.error)

    def publish(self, **updates):
        # Caller holds the lesson lock. Replace the manifest before scheduling
        # an idle-only switch, so a restart sees a complete generation.
        state = self.state | updates
        with tempfile.NamedTemporaryFile(mode="w", dir=self.directory, delete=False) as f:
            json.dump(state, f, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, self.manifest)
        old = self.state
        self.state = state
        if state["active"] != old["active"]:
            self.lesson.shadow.revision += 1
            self.lesson.shadow.results.clear()
            self.lesson.shadow.consecutive_errors = 0
            self.lesson.shadow.revision_checks = 0
            self.lesson.credit = 0
            self.pool.activate(self.model.name, self.active())
        obsolete = old["previous"]
        if obsolete and obsolete not in (state["previous"], state["active"]):
            (self.directory/obsolete).unlink(missing_ok=True)

    def rollback(self):
        shadow = self.lesson.shadow
        if not self.active():
            return False
        startup_error = self.pool.snapshot()[self.model.name]["adapter_error"]
        metrics = shadow.metrics()
        if startup_error:
            reason = "startup"
        elif shadow.consecutive_errors >= 3:
            reason = "shadow_errors"
        elif len(shadow.results) < shadow.minimum or shadow.approved():
            return False
        else:
            reason = "agreement" if metrics["agreement"] < self.lesson.quality else "latency"
        self.publish(active=self.state["previous"], previous=None, status="rolled_back",
                     last_rollback=dict(reason=reason, adapter=self.state["active"], **metrics),
                     rollbacks=self.state["rollbacks"] + 1)
        return True

    def command(self, *args):
        with tempfile.TemporaryFile() as out:
            with subprocess.Popen([self.pool.binary, *args, *self.flags], stdin=subprocess.DEVNULL,
                                  stdout=out, stderr=subprocess.DEVNULL) as proc:
                end = time.monotonic() + self.timeout
                while proc.poll() is None:
                    if self.pool.closed.wait(.1) or time.monotonic() >= end:
                        proc.kill()
                        raise TimeoutError("training stopped")
                require(proc.returncode == 0, f"{args[0]} failed")
            out.seek(0)
            return json.load(out)

    def benchmark(self, adapter):
        latencies, checks = [], []
        with self.pool.benchmark(self.model, adapter) as endpoint:
            for body, expected in self.cases:
                start = time.monotonic()
                with endpoint.request("chat/completions", self.timeout, body) as reply:
                    require(reply.status == 200, "validation request failed")
                    result = read_json(reply)
                latencies.append(time.monotonic() - start)
                checks.append(answer(body, result, self.lesson.grader) == expected)
        return checks, statistics.median(latencies)

    def evaluate(self, data, validation, candidate):
        prior = self.active()
        self.command("tune", "qwen3", self.weights, data, candidate, "--epochs", str(self.epochs))
        report = self.command("eval", "qwen3", self.weights, validation, "--adapter", candidate)
        current = report["base"]
        if prior:
            current = self.command("eval", "qwen3", self.weights, validation, "--adapter", prior)["adapter"]
        proposed = report["adapter"]
        metrics = dict(loss=proposed["loss"], prior_loss=current["loss"])
        if (not math.isfinite(proposed["loss"]) or proposed["loss"] >= current["loss"] or
                proposed["exact_turns"] < current["exact_turns"] or
                proposed["exact_call_turns"] < current["exact_call_turns"]):
            return False, metrics
        baseline, elapsed = self.benchmark(prior)
        passed, duration = self.benchmark(candidate)
        metrics.update(quality=sum(passed)/len(passed), slowdown=duration/max(elapsed, .001))
        accepted = (all(new or not old for old, new in zip(baseline, passed)) and
                    metrics["quality"] >= self.lesson.quality and
                    metrics["slowdown"] <= self.lesson.shadow.slowdown)
        return accepted, metrics

    def fit(self, count):
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        require(not self.directory.stat().st_mode & 0o077, "expected private training directory")
        with tempfile.TemporaryDirectory(dir=self.directory) as tmp:
            folder = Path(tmp)
            data, validation, candidate = folder/"train.jsonl", folder/"valid.jsonl", folder/"next.adapter"
            validation.write_bytes(self.validation)
            window = deque(maxlen=self.window)
            with self.lesson.path.open("rb") as f:
                for _ in range(count):
                    line = f.readline(65536)
                    require(line.endswith(b"\n"), "short training snapshot")
                    require(not self.held.intersection(prompts(json.loads(line))), "training/validation overlap")
                    window.append(line)
            data.write_bytes(b"".join(window))
            passed, metrics = self.evaluate(data, validation, candidate)
            with self.lesson.lock:
                if self.pool.closed.is_set():
                    return
                if self.rollback():
                    return
                if not passed:
                    self.publish(rows=count, status="rejected", rejected=self.state["rejected"]+1,
                                 validation=metrics)
                    return
                name = uuid.uuid4().hex + ".adapter"
                candidate.chmod(0o600)
                os.replace(candidate, self.directory/name)
                self.publish(rows=count, active=name, previous=self.state["active"], status="promoted",
                             promotions=self.state["promotions"]+1, validation=metrics)

    def loop(self):
        retry = 0
        while not self.pool.closed.wait(1):
            try:
                with self.lesson.lock:
                    if self.rollback() or time.monotonic() < retry:
                        continue
                    count = self.lesson.rows
                    pending = count - self.state["rows"]
                    if pending <= 0 or (pending < self.every and count < self.lesson.limit):
                        continue
                with self.pool.training(self.model):
                    self.busy = True
                    self.fit(count)
                    self.error = None
            except Busy:
                retry = time.monotonic() + 2
            except (*NETWORK_ERRORS, *INVALID, subprocess.SubprocessError) as e:
                self.error = type(e).__name__
                retry = time.monotonic() + 60
            finally:
                self.busy = False
