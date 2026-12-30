"""Fit a small bidirectional residual on frozen Qwen4 OVERTONE predictions."""
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tomllib

import torch
from torch.nn import functional as F
from safetensors import safe_open


def refine(x, params):
    q, k, v = (F.linear(x, params[key]) for key in ("q", "k", "v"))
    weights = (q @ k.T / math.sqrt(q.size(-1))).softmax(-1)
    return x + F.linear(v + weights @ v, params["out"])


def features(worker, dataset, width, context):
    for prefix, labels in dataset:
        if 248077 in prefix or 248077 in labels:
            raise ValueError("reserved mask token in text")
        clean = prefix[-context:]
        current = clean
        for offset in range(0, len(labels), width-1):
            reset = offset == 0 or len(clean) > context
            if reset:
                clean = clean[-context:]
                current = clean
            worker.stdin.write(struct.pack(f"={len(current)+2}i", reset, len(current), *current))
            worker.stdin.flush()
            size = (width-1)*2048*4
            data = worker.stdout.read(size)
            if len(data) != size:
                raise RuntimeError("native Qwen4 feature extraction failed, check the CUDA target and OVERTONE")
            h = torch.frombuffer(bytearray(data), dtype=torch.float32).view(width-1, 2048)
            block = labels[offset:offset+width-1]
            yield h.cuda(), torch.tensor(block, device="cuda")
            current = clean[-1:] + block
            clean.extend(block)


def train(args, tokenizer, examples, publish):
    if args.cpu or args.block_size not in (4, 8) or args.rank not in (4, 8, 16, 32, 64):
        raise ValueError("Qwen4 needs CUDA, --block-size 4 or 8, and a power-of-two rank from 4 to 64")
    snapshot = tomllib.loads(Path("etc/qwen4.toml").read_text())["snapshot"]
    root = Path(snapshot["target"]).expanduser()
    tok = tokenizer(Path(snapshot["tokenizer"]).expanduser())
    if not Path("build/models/overtone/diffusion_stream.safetensors").exists():
        raise ValueError("run cfllm pull overtone first")
    key = "lm_head.weight"
    index = json.loads((root / "model.safetensors.index.json").read_text())
    with safe_open(root / index["weight_map"][key], framework="pt") as src:
        head = src.get_tensor(key).cuda()
    if head.shape != (248320, 2048) or head.dtype != torch.bfloat16:
        raise ValueError("expected the full Qwen4 BF16 output head")
    params = {name: torch.randn(args.rank, 2048, device="cuda") / math.sqrt(2048) for name in "qkv"}
    params["out"] = torch.zeros(2048, args.rank, device="cuda")
    for tensor in params.values():
        tensor.requires_grad_(True)
    optim = torch.optim.AdamW(params.values(), lr=args.lr, weight_decay=0)
    step = 0
    cmd = [sys.argv[1], "diffusion", "overtone-features", str(args.block_size),
           "tiled" if args.tensor_cores else "plain"]
    # Reuse frozen features for short data sets. For larger sets stream
    # every epoch without retaining the corpus or an unbounded cache.
    cached = []
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
        while step < args.steps:
            before = step
            source = cached or features(worker, examples(args.data, tok), args.block_size, args.context)
            for hidden, labels in source:
                if not before and cached is not None:
                    if len(cached) < 512:
                        cached.append((hidden, labels))
                    else:
                        cached = None
                optim.zero_grad(set_to_none=True)
                y = refine(hidden, params)[:len(labels)]
                logits = F.linear(y.to(head.dtype), head).float()
                loss = F.cross_entropy(logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(params.values()), 1., error_if_nonfinite=True)
                optim.step()
                step += 1
                print(f"step={step} masked={len(labels)} loss={loss.item():.6f}", flush=True)
                if step == args.steps:
                    break
            if step == before:
                raise ValueError("empty training set")
        worker.stdin.close()
        if worker.wait():
            raise RuntimeError("native Qwen4 feature extraction failed")
    prefix = f"overtone.refine.{args.block_size}."
    publish({prefix+k: v for k, v in params.items()}, args.output,
            dict(format="cfllm-overtone-v1", rank=str(args.rank), width=str(args.block_size)))
