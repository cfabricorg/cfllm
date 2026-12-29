"""One bounded background queue for local student comparisons."""
from collections import deque
import queue
import statistics
import threading
import time

from catalog import NETWORK_ERRORS, number, read_json, require
from grading import answer
from workers import Busy


class Shadow:
    def __init__(self, lesson, config, student):
        self.lesson = lesson
        self.student = student
        self.percent = number(config.get("shadow_percent", 0), 0, 100)
        self.minimum = number(config.get("min_checks", 8), 1, 1000)
        self.slowdown = config.get("max_slowdown", 1.25)
        require(type(self.slowdown) in (float, int) and 0 < self.slowdown <= 100, "invalid max_slowdown")
        self.results = deque(maxlen=max(32, self.minimum))
        self.credit = self.completed = self.skipped = self.errors = 0
        self.revision = self.consecutive_errors = self.revision_checks = 0

    # These methods run under lesson.lock.
    def sample(self, jobs, body, reference, elapsed):
        self.credit += self.percent
        if self.credit < 100:
            return
        self.credit -= 100
        try:
            jobs.put_nowait((self, self.revision, body, reference, elapsed))
        except queue.Full:
            self.skipped += 1

    def metrics(self):
        n = len(self.results)
        quality = sum(ok for ok, _ in self.results) / n if n else None
        ratio = statistics.median(x for _, x in self.results) if n else None
        return dict(checks=n, revision_checks=self.revision_checks, agreement=quality, median_slowdown=ratio,
                    completed=self.completed, skipped=self.skipped, errors=self.errors,
                    consecutive_errors=self.consecutive_errors)

    def approved(self):
        m = self.metrics()
        return (self.consecutive_errors < 3 and m["checks"] >= self.minimum and m["agreement"] >= self.lesson.quality and
                m["median_slowdown"] <= self.slowdown)

    def compare(self, version, body, reference, teacher_seconds):
        lesson = self.lesson
        payload = dict(body, stream=False, model=self.student.upstream)
        payload.pop("stream_options", None)
        try:
            with lesson.pool.acquire(self.student, wait=False, background=True) as endpoint:
                start = time.monotonic()
                with endpoint.request("chat/completions", 60, payload) as reply:
                    require(reply.status == 200, "student failed")
                    result = read_json(reply)
                ratio = (time.monotonic() - start) / max(.001, teacher_seconds)
                ok = answer(body, result, lesson.grader) == reference
        except Busy:
            with lesson.lock:
                self.skipped += 1
            return
        except NETWORK_ERRORS:
            with lesson.lock:
                self.errors += 1
                if version == self.revision:
                    self.consecutive_errors += 1
            return
        with lesson.lock:
            if version != self.revision:
                self.skipped += 1
                return
            self.consecutive_errors = 0
            self.results.append((ok, ratio))
            self.completed += 1
            self.revision_checks += 1


def compare_loop(pool, jobs):
    while not pool.closed.is_set():
        try:
            shadow, *args = jobs.get(timeout=.25)
        except queue.Empty:
            continue
        shadow.compare(*args)
        del args
