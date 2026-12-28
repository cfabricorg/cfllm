#!/usr/bin/env python3
"""Compare aggregate loopback throughput with the same concurrent clients."""
import argparse
import concurrent.futures
import http.client
import json
import statistics
import time

PROMPTS = (
    "Here is a short poem about the sea:",
    "The largest planet in our solar system is",
    "int main(int argc, char **argv) {",
    "def fibonacci(n):",
    "def gcd(a, b):",
    "def quicksort(arr):",
    "The capital of France is",
    "Large language models can",
    "Once upon a time",
    "SELECT * FROM users WHERE",
    "def bytes_to_hex(data):",
    "Write a numbered list of the colors of the rainbow.",
)


def complete(port, prompt):
    data = json.dumps(dict(model="qwen4", prompt=prompt, max_tokens=48, temperature=0))
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    try:
        conn.request("POST", "/v1/completions", data, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Port {port} returned HTTP {response.status} for {prompt!r}")
        result = json.load(response)
        return result["usage"]["completion_tokens"], result["choices"][0]["text"]
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ports", nargs="+", type=int)
    parser.add_argument("--clients", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=1, help="measured rounds after warmup")
    args = parser.parse_args()
    if not 1 <= args.clients <= len(PROMPTS) or args.rounds < 1:
        parser.error("Use 1 to 12 clients and at least one measured round")
    if len(set(args.ports)) != len(args.ports) or not all(0 < p <= 65535 for p in args.ports):
        parser.error("Provide distinct loopback ports from 1 to 65535")
    rates = {port: [] for port in args.ports}
    reference = None
    print("round\tport\ttokens\tseconds\taggregate_tok/s")
    with concurrent.futures.ThreadPoolExecutor(args.clients) as pool:
        for i in range(args.rounds + 1):
            for port in args.ports if i % 2 == 0 else reversed(args.ports):
                start = time.monotonic()
                jobs = [pool.submit(complete, port, prompt) for prompt in PROMPTS]
                rows = [job.result() for job in jobs]
                elapsed = time.monotonic() - start
                if reference is None:
                    reference = rows
                for prompt, row, expected in zip(PROMPTS, rows, reference):
                    if row != expected or row[0] <= 0:
                        raise SystemExit(f"Empty or different completion on port {port} for {prompt!r}")
                tokens = sum(row[0] for row in rows)
                rate = tokens / elapsed
                if i:
                    rates[port].append(rate)
                print(f"{i}\t{port}\t{tokens}\t{elapsed:.3f}\t{rate:.2f}", flush=True)
    for port in args.ports:
        print(f"Port {port} warm median {statistics.median(rates[port]):.2f} aggregate tok/s")


if __name__ == "__main__":
    main()
