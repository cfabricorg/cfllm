"""Opt-in teacher collection and gradual student traffic per task."""
import json
import os
import threading
import time
import tomllib

from catalog import flag, number, require, table
from grading import INVALID, answer, training_row
from policy import qualified, task_name
from shadow import Shadow
from training import Trainer, prompts


def plain(messages):
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        return False
    roles = [m.get("role") for m in messages]
    return (roles in (["user"], ["system", "user"]) and
            all(isinstance(m.get("content"), str) and m["content"].strip() and
                "\0" not in m["content"] and not m.get("tool_calls") for m in messages))


class Lesson:
    def __init__(self, config, base, policy):
        table(config, "task teacher student path seed batch max_rows min_examples "
                      "trial_percent max_percent min_ratings min_quality traces grader "
                      "shadow_percent min_checks max_slowdown train")
        self.task = task_name(config.get("task", "chat"))
        self.teacher = qualified(config["teacher"], policy.catalog)
        self.student = qualified(config["student"], policy.catalog)
        student = policy.catalog.models.get(self.student)
        require(student and student.endpoint.local and not student.decision_only and
                self.teacher != self.student, "expected a separate static local student")
        require(self.task in ("chat", "tools") or self.task in policy.tasks, "unknown distillation task")
        if self.task in policy.tasks:
            require(self.teacher in policy.tasks[self.task]["models"], "task must include its teacher")
        self.path = (base / config["path"]).absolute()
        require(self.path.suffix == ".jsonl" and not self.path.is_symlink(),
                "use a dedicated private .jsonl path")
        self.pool = policy.pool
        self.dataset = policy.dataset
        self.history = policy.history
        self.grader = config.get("grader", "auto")
        require(self.grader in ("auto", "python", "json", "text"), "invalid grader")
        self.traces = flag(config, "traces")
        require(self.task != "tools" or self.traces, "tool lessons require traces=true")
        self.shadow = Shadow(self, config, student)
        self.seed = flag(config, "seed")
        self.allow_tools = student.tools and (not self.seed or student.kind not in ("flash", "gptoss"))
        if self.seed:
            require(self.student in self.pool.managed and student.kind in (
                "gemma4", "qwen3", "snapshot", "gptoss", "flash"),
                "seed requires --supervise and a student supporting --learn-from")
            with student.profile.open("rb") as f:
                settings = tomllib.load(f)[student.kind]
            if student.kind == "snapshot":
                require(settings.get("device") == "cuda", "Qwen4 drafts require CUDA")
            if student.kind == "gptoss":
                require(settings.get("device") in ("cuda", "hip"), "GPT-OSS drafts require CUDA or HIP")
            self.pool.seeds[self.student] = self.path
        self.limit = number(config.get("max_rows", 1024), 1, 100000)
        self.batch = number(config.get("batch", 16))
        self.minimum = number(config.get("min_examples", self.batch), 1, self.limit)
        self.trial = number(config.get("trial_percent", 5), 1, 100)
        self.maximum = number(config.get("max_percent", 75), self.trial, 100)
        self.min_ratings = number(config.get("min_ratings", 5))
        self.quality = config.get("min_quality", .8)
        require(type(self.quality) in (float, int) and 0 <= self.quality <= 1, "invalid min_quality")
        self.lock = threading.Lock()
        self.rows = self.credit = 0
        self.error = False
        self.trainer = Trainer(self, student, config["train"], base) if "train" in config else None
        if self.path.exists():
            require(self.path.is_file() and not self.path.stat().st_mode & 0o077,
                    "teacher data must be a private regular file (0600)")
            with self.path.open("rb") as f:
                for line in f:
                    require(line.endswith(b"\n") and len(line) <= 65536 and "messages" in json.loads(line),
                            "invalid teacher data")
                    if self.trainer:
                        require(not self.trainer.held.intersection(prompts(json.loads(line))),
                                "training/validation overlap")
                    self.rows += 1

    def share(self):
        if self.shadow.percent and not self.shadow.approved():
            return 0
        if self.rows < self.minimum:
            return 0
        with self.history.lock:
            r = self.history.records.get((self.student, self.task))
            if r and r.ratings and r.quality < self.quality:
                return 0
            ratings = r.ratings if r else 0
            if self.shadow.percent:
                ratings += max(0, self.shadow.revision_checks - self.shadow.minimum)
            return min(self.maximum, self.trial * (1 + ratings // self.min_ratings))

    def eligible(self, body):
        if body.get("n", 1) != 1 or (body.get("tools") and not self.allow_tools):
            return False
        if self.traces:
            return all(isinstance(m, dict) and isinstance(m.get("content") or "", str)
                       for m in body["messages"])
        return not body.get("tools") and plain(body.get("messages"))

    def delegate(self, models, body, catalog, evidence=None):
        if evidence and evidence.quality is not None and evidence.quality < self.quality:
            return
        student = catalog.models[self.student]
        unavailable, load, cold = self.pool.pressure(student)
        if (not self.eligible(body) or
                self.teacher not in (m.name for m in models) or
                (unavailable and not cold) or load >= 1):
            return
        with self.history.lock:
            if self.history.retry.get(self.student, 0) > time.monotonic():
                return
        with self.lock:
            share = self.share()
            if not share:
                return
            self.credit += share
            if self.credit >= 100:
                self.credit -= 100
                models.insert(0, student)

    def capture(self, body, result, elapsed, jobs, pattern=None):
        if not self.eligible(body) or not result:
            return
        reference = answer(body, result, self.grader)
        if reference is None:
            return
        try:
            row = training_row(body, result)
            if self.trainer and self.trainer.held.intersection(prompts(row)):
                return
            line = (json.dumps(row, ensure_ascii=True) + "\n").encode()
        except INVALID:
            return
        if len(line) >= 65536:
            return
        with self.lock:
            self.shadow.sample(jobs, body, reference, elapsed, pattern)
            if self.rows >= self.limit:
                return
            try:
                self.path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
                fd = os.open(self.path, os.O_CREAT | os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW, 0o600)
                with os.fdopen(fd, "ab") as f:
                    if os.fstat(fd).st_mode & 0o077:
                        raise PermissionError()
                    f.write(line)
                self.rows += 1
                if self.seed and (self.rows % self.batch == 0 or self.rows == self.limit):
                    self.pool.reseed(self.student)
            except OSError:
                self.error = True

    def stats(self):
        with self.lock:
            return dict(student=self.student, teacher=self.teacher, task=self.task,
                        examples=self.rows, percent=self.share(), write_error=self.error,
                        shadow=self.shadow.metrics(),
                        training=self.trainer.snapshot() if self.trainer else None)
