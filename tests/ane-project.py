"""Check the streaming worker and optionally measure overlap with a local GPT-OSS server."""
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
import statistics
import subprocess
import sys
import threading
import time

import numpy as np


def check(command, vectors):
    result = subprocess.run(command, input=vectors.tobytes(), stdout=-1, check=True, timeout=60)
    outputs = np.frombuffer(result.stdout, dtype=np.float32).reshape(len(vectors), 4096)
    # Independent reference, with a small absolute budget for FP16 rounding.
    for start in range(0, 4096, 128):
        indices = np.arange(start*2880, (start+128)*2880, dtype=np.uint64)
        w = ((indices * 2654435761 % 2**32 >> 25).astype(np.int32) - 64) / 1024
        expected = vectors @ w.reshape(128, 2880).T
        np.testing.assert_allclose(outputs[:, start:start+128], expected, atol=.001, rtol=0)
    for bad in (b"\x00", np.full(2880, np.nan, np.float32).tobytes()):
        result = subprocess.run(command, input=bad, capture_output=True, timeout=60)
        if result.returncode != 1 or result.stdout or b"Incomplete or non-finite" not in result.stderr:
            raise RuntimeError("malformed input was not rejected cleanly")
    print("ANE streaming, reference, partial row and non-finite input checks passed")
    return [row.tobytes() for row in outputs]


def request(port, start):
    prompt = f"Starting at {start}, list 40 consecutive integers separated by commas. Output only the numbers."
    body = json.dumps(dict(model="gpt-oss:20b", temperature=0, reasoning_effort="none",
                           max_tokens=48, messages=[dict(role="user", content=prompt)]))
    conn = HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        begin = time.monotonic()
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        response = json.loads(conn.getresponse().read())
        end = time.monotonic()
    finally:
        conn.close()
    usage = response["usage"]
    if usage["completion_tokens_details"]["cached_tokens"]:
        raise RuntimeError("completion replay invalidates measurement")
    text = response["choices"][0]["message"]["content"]
    if usage["completion_tokens"] != 48 or not text.strip() or not ",".join(
            map(str, range(start, start+40))).startswith("".join(text.split())):
        raise RuntimeError(f"unexpected answer {text!r}")
    return begin, end, (text, usage["completion_tokens"])


def overlap(port, start, command, vectors, reference, gap):
    if gap < 0:
        begin, end, answer = request(port, start)
        return end-begin, answer, 0
    stop = threading.Event()
    with subprocess.Popen([*command, str(gap)], stdin=-1, stdout=-1) as proc:
        def project(i):
            proc.stdin.write(vectors[i])
            proc.stdin.flush()
            if proc.stdout.read(len(reference[i])) != reference[i]:
                raise RuntimeError("background projection changed")

        def loop():
            times = []
            while not stop.is_set():
                project(len(times) % len(vectors))
                times.append(time.monotonic())
            return times

        for i in range(len(vectors)):
            project(i)
        with ThreadPoolExecutor(1) as pool:
            worker = pool.submit(loop)
            try:
                begin, end, answer = request(port, start)
            finally:
                stop.set()
            count = sum(begin <= t <= end for t in worker.result())
        proc.stdin.close()
        if proc.wait(timeout=30):
            raise RuntimeError("worker failed")
        return end-begin, answer, count


def main():
    command = ["build/ane-project", sys.argv[1]]
    x = (np.arange(2880, dtype=np.float32) % 13 - 6)*.125
    vectors = np.stack([x, -x, np.zeros_like(x), x/2])
    reference = check(command, vectors)
    if len(sys.argv) == 2:
        return
    port = int(sys.argv[2])
    request(port, 0)
    # Rotate policies across prompts. No identical consecutive requests.
    gaps = (-1, 0, 4000)
    rates = {gap: [] for gap in gaps}
    answers = {}
    print("start,gap_us,tokens,seconds,tokens/s,background_vectors/s")
    for trial in range(3):
        for j in range(3):
            start = j + 1
            gap = gaps[(trial+j) % 3]
            sec, answer, done = overlap(port, start, command, vectors, reference, gap)
            if answers.setdefault(start, answer) != answer:
                raise RuntimeError("foreground answer changed")
            rates[gap].append((answer[1]/sec, done/sec))
            print(f"{start},{gap},{answer[1]},{sec:.4f},{answer[1]/sec:.2f},{done/sec:.2f}", flush=True)
    for gap, samples in rates.items():
        foreground, background = map(statistics.median, zip(*samples))
        print(f"gap {gap} us, median {foreground:.2f} tok/s and {background:.2f} vectors/s")


if __name__ == "__main__":
    main()
