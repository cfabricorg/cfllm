"""Editable per-request routing evidence. No model weights or prompt text."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import threading
import uuid

from catalog import identifier, number, require, table
from grading import unique
from similarity import Index


def validate(row):
    table(row, "id task model tags signature latency_ms outcome score agreement against")
    require(re.fullmatch(r"[a-zA-Z0-9_.-]{1,64}", row["task"]), "invalid task")
    provider, sep, model = row["model"].partition("::")
    require(sep and re.fullmatch(r"[a-zA-Z0-9_.-]+", provider) and identifier(model), "invalid model")
    if "against" in row:
        provider, sep, model = row["against"].partition("::")
        require(sep and re.fullmatch(r"[a-zA-Z0-9_.-]+", provider) and identifier(model), "invalid reference")
    tags = row["tags"]
    require(isinstance(tags, list) and 1 <= len(tags) <= 64 and
            all(isinstance(t, str) and re.fullmatch(r"[a-z0-9_.:+-]{1,64}", t) for t in tags)
            and len(set(tags)) == len(tags), "invalid tags")
    if "id" in row:
        require(re.fullmatch("[a-f0-9]{32}", row["id"]), "invalid ID")
    if "signature" in row:
        require(re.fullmatch("[a-f0-9]{16}", row["signature"]), "invalid signature")
    else:
        require("score" in row, "manual examples need a score")
    require(row.get("outcome", "ok") in ("ok", "failed", "invalid"), "invalid outcome")
    for field in ("score", "agreement", "latency_ms"):
        if field in row:
            limit = 86400000 if field == "latency_ms" else 1
            require(type(row[field]) in (int, float) and 0 <= row[field] <= limit, f"invalid {field}")
    require(any(k in row for k in ("outcome", "score", "agreement", "latency_ms")), "missing evidence")
    return row


def encode(row):
    return json.dumps(row, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def stamp(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    require(stat.S_ISREG(info.st_mode), "expected a regular JSONL file")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


class Records:
    def __init__(self, path, limit):
        self.path = path
        self.limit = limit
        self.rows = []
        self.version = None
        self.refresh()

    def refresh(self):
        version = stamp(self.path)
        if self.version == version:
            return
        rows, ids = [], set()
        if version:
            with self.path.open("rb") as f:
                for i, line in enumerate(f, 1):
                    try:
                        require(len(line) <= 8192, "line too long")
                        if not line.strip():
                            continue
                        require(len(rows) < self.limit, "too many rows")
                        row = validate(json.loads(line, object_pairs_hook=unique))
                        if "id" in row:
                            require(row["id"] not in ids, "duplicate ID")
                            ids.add(row["id"])
                        rows.append(row)
                    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
                        raise ValueError(f"{self.path.name} has an invalid record at line {i}") from None
        require(version == stamp(self.path), "dataset changed while reading")
        self.rows, self.version = rows, version

    def append(self, row):
        require(stamp(self.path) == self.version, "dataset changed while saving")
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR | os.O_APPEND | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "a+b") as f:
            if f.tell():
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    f.write(b"\n")
            f.write(encode(row))
        self.rows.append(row)
        self.version = stamp(self.path)

    def replace(self, rows):
        require(len(rows) <= self.limit, "dataset full")
        with tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False) as f:
            temp = Path(f.name)
            try:
                # Preserve formatting and blank lines on untouched reviewed
                # records so approval creates a small, meaningful Git diff.
                position = 0
                if rows and self.version:
                    with self.path.open("rb") as old:
                        for line in old:
                            if line.strip():
                                require(position < len(self.rows) and position < len(rows),
                                        "dataset changed while saving")
                                if rows[position] is not self.rows[position]:
                                    line = encode(rows[position])
                                position += 1
                            f.write(line if line.endswith(b"\n") else line + b"\n")
                for row in rows[position:]:
                    f.write(encode(row))
                f.flush()
                os.fsync(f.fileno())
                require(self.version == stamp(self.path), "dataset changed while saving")
                os.replace(temp, self.path)
                self.rows, self.version = rows, stamp(self.path)
            finally:
                temp.unlink(missing_ok=True)


class Dataset:
    def __init__(self, config, base):
        table(config, "path mode pending max_rows reference compare_percent")
        self.compare_percent = number(config.get("compare_percent", 0), 0, 100)
        self.reference = config.get("reference")
        self.mode = config.get("mode", "live")
        require(self.mode in ("live", "review", "read_only"), "invalid dataset mode")
        require(not self.compare_percent or (self.mode != "read_only" and self.reference),
                "comparisons need a reference and writable dataset")
        self.limit = number(config.get("max_rows", 8192), 1, 100000)
        self.lock = threading.Lock()
        self.error = self.write_error = None
        self.dropped = 0

        def file(path):
            path = base / path
            require(path.suffix == ".jsonl", "expected a .jsonl routing dataset")
            return Records(path.parent.resolve() / path.name, self.limit)

        self.index = Index()
        self.active = file(config["path"])
        self.pending = None
        if self.mode == "review":
            self.pending = file(config.get("pending", str(self.active.path.with_suffix(".pending.jsonl"))))
            require(self.active.path != self.pending.path, "use separate active and pending files")
        else:
            require("pending" not in config, "pending requires review mode")
        self.target = self.pending or self.active

    @contextmanager
    def writer(self):
        # Serialize HTTP writers and offline approval without a separate lock file.
        directory = self.target.path.parent
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            self.target.refresh()
            yield
        finally:
            os.close(fd)

    def predict(self, pattern, models):
        with self.lock:
            try:
                self.active.refresh()
                self.error = None
            except (OSError, ValueError) as e:
                # The last complete snapshot remains usable during a bad edit.
                self.error = str(e)
            self.index.update(self.active.rows)
            return self.index.lookup(pattern, models)

    def record(self, pattern, model, elapsed, *, request_id=None, outcome="ok", agreement=None, against=None):
        if self.mode == "read_only" or pattern is None:
            return
        row = dict(id=request_id or uuid.uuid4().hex, task=pattern.task, model=model,
                   tags=sorted(pattern.tags), signature=pattern.signature,
                   latency_ms=round(elapsed * 1000, 3), outcome=outcome)
        if agreement is not None:
            row["agreement"] = int(agreement)
            row["against"] = against
        with self.lock:
            try:
                with self.writer():
                    if len(self.target.rows) >= self.limit:
                        self.dropped += 1
                        return
                    self.target.append(validate(row))
                    self.write_error = None
            except (OSError, ValueError) as e:
                self.write_error = str(e)
                self.dropped += 1

    def rate(self, request_id, score):
        return self.annotate(request_id, score=score)

    def annotate(self, request_id, **fields):
        if self.mode == "read_only":
            return False
        with self.lock:
            try:
                with self.writer():
                    rows = self.target.rows
                    for i in reversed(range(len(rows))):
                        if rows[i].get("id") == request_id:
                            updated = validate(rows[i] | fields)
                            self.target.replace(rows[:i] + [updated] + rows[i+1:])
                            self.write_error = None
                            return True
            except (OSError, ValueError) as e:
                self.write_error = str(e)
        return False

    def approve(self):
        require(self.pending, "approval requires review mode")
        with self.lock, self.writer():
            self.active.refresh()
            known = {r["id"]: r for r in self.active.rows if "id" in r}
            additions = []
            for row in self.pending.rows:
                require("id" in row, "pending observations need IDs")
                old = known.get(row["id"])
                require(not old or old == row, "conflicting observation ID")
                if not old:
                    additions.append(row)
            if additions:
                self.active.path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
                self.active.replace(self.active.rows + additions)
            if self.pending.rows:
                self.pending.replace([])
            return len(additions)

    def stats(self):
        with self.lock:
            try:
                self.active.refresh()
                if self.pending:
                    self.pending.refresh()
                self.error = None
            except (OSError, ValueError) as e:
                self.error = str(e)
            return dict(mode=self.mode, active=len(self.active.rows),
                        pending=len(self.pending.rows) if self.pending else 0,
                        max_rows=self.limit, dropped=self.dropped, error=self.error or self.write_error)
