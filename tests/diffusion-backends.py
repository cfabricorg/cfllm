"""Opt-in generation checks. Supply an existing local snapshot directory."""
import argparse
import re
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument("--gemma")
parser.add_argument("--cpu", action="store_true")
args = parser.parse_args()
device = "--cpu" if args.cpu else "--cuda"


def check(backend, model, prompt, *extra):
    result = subprocess.run(["./cfllm", "diffusion", backend, model, prompt, device,
                             "-n", "24", "--repeat", "2", *extra],
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr
    lengths = re.findall(r"generated=(\d+)", result.stderr)
    assert len(lengths) == 2 and 0 < int(lengths[0]) <= 24 and lengths[0] == lengths[1]
    assert result.stdout.strip()
    return result.stdout


if args.gemma:
    print(check("gemma", args.gemma, "Once upon a time", "--steps", "16"))
