"""Opt-in teacher collection and gradual student traffic per task."""
import json
import os
import threading
import time
import tomllib

from catalog import flag, number, require, table
from policy import qualified, task_name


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
                      "trial_percent max_percent min_ratings min_quality")
        self.task = task_name(config.get("task", "chat"))
        self.teacher = qualified(config["teacher"], policy.catalog)
        self.student = qualified(config["student"], policy.catalog)
        student = policy.catalog.models.get(self.student)
        require(student and student.endpoint.local and not student.decision_only and
                self.teacher != self.student, "expected a separate static local student")
        require(self.task == "chat" or self.task in policy.tasks, "unknown distillation task")
        if self.task in policy.tasks:
            require(self.teacher in policy.tasks[self.task]["models"], "task must include its teacher")
        self.path = (base / config["path"]).absolute()
        require(self.path.suffix == ".jsonl" and not self.path.is_symlink(),
                "use a dedicated private .jsonl path")
        self.pool = policy.pool
        self.history = policy.history
        self.seed = flag(config, "seed")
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
        if self.path.exists():
            require(self.path.is_file() and not self.path.stat().st_mode & 0o077,
                    "teacher data must be a private regular file (0600)")
            with self.path.open("rb") as f:
                for line in f:
                    require(line.endswith(b"\n") and len(line) <= 65536 and "messages" in json.loads(line),
                            "invalid teacher data")
                    self.rows += 1

    def share(self):
        if self.rows < self.minimum:
            return 0
        with self.history.lock:
            r = self.history.records.get((self.student, self.task))
            if r and r.ratings and r.quality < self.quality:
                return 0
            if not r or r.ratings < self.min_ratings:
                return self.trial
            return min(self.maximum, self.trial * (1 + r.ratings // self.min_ratings))

    def delegate(self, models, body, catalog):
        student = catalog.models[self.student]
        unavailable, load, cold = self.pool.pressure(student)
        if (body.get("tools") or not plain(body.get("messages")) or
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

    def capture(self, body, result):
        msgs = body.get("messages")
        if body.get("tools") or not plain(msgs) or len(result["choices"]) != 1:
            return
        choice = result["choices"][0]
        msg = choice["message"]
        text = msg.get("content")
        if (choice.get("finish_reason") != "stop" or msg.get("tool_calls") or msg.get("refusal")
                or not isinstance(text, str) or not text.strip() or "\0" in text):
            return
        turns = [dict(role=m["role"], content=m["content"]) for m in msgs]
        turns.append(dict(role="assistant", content=text))
        line = (json.dumps(dict(messages=turns, stop_at_eos=True), ensure_ascii=True) + "\n").encode()
        if len(line) > 65536:
            return
        with self.lock:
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
                        examples=self.rows, percent=self.share(), write_error=self.error)
