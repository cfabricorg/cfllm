"""Train preview-only low-rank and bidirectional DeltaNet parameters."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile

try:
    import torch
    from torch.nn import functional as F
    from safetensors.torch import save_file
    from safetensors import safe_open
    from block_diffusion import Hybrid
except ImportError as error:
    raise SystemExit(f"Install PyTorch, safetensors and Transformers for adapter training ({error})")


def initialize(model, rank):
    if model.clover:
        raise ValueError("use a dense Qwen3.5 text backbone for conversion")
    if not 1 <= rank <= 128:
        raise ValueError("rank must be 1..128")
    params = {}
    for i, layer in enumerate(model.layers):
        name = f"layers.{i}."
        if layer == "linear_attention":
            name += "linear_attn."
            targets = ("in_proj_qkv", "in_proj_z", "out_proj")
            conv = model.w[name+"conv1d.weight"]
            params[name+"conv_right_weight"] = torch.zeros_like(conv[..., 1:], dtype=torch.float32)
            heads = model.c["linear_num_value_heads"]
            for key, default in (("logit_scale", 10.), ("history_bias", 0.), ("history_c", 0.)):
                params[name+"bd_softmax_"+key] = torch.full((heads,), default, device=model.device)
        else:
            name += "self_attn."
            targets = ("q_proj", "k_proj", "v_proj", "o_proj")
        for target in targets:
            key = name + target
            rows, cols = model.w[key+".weight"].shape
            params[key+".A"] = torch.randn(rank, cols, device=model.device) / math.sqrt(cols)
            params[key+".B"] = torch.zeros(rows, rank, device=model.device)
    params["mask_offset"] = torch.zeros(model.c["hidden_size"], device=model.device)
    model.adapter = params
    return params


def restore(model, path):
    with safe_open(path, framework="pt", device="cpu") as src:
        meta = src.metadata() or {}
        if meta.get("format") != "cfllm-bd-gdn-v1" or int(meta["mask"]) != model.mask:
            raise ValueError("incompatible Qwen3.5 block adapter")
        expected = initialize(model, int(meta["rank"]))
        if set(src.keys()) != set(expected):
            raise ValueError("incomplete adapter")
        for key in expected:
            tensor = src.get_tensor(key)
            if tensor.shape != expected[key].shape or tensor.dtype != torch.float32:
                raise ValueError(f"invalid adapter tensor {key}")
            expected[key] = tensor.to(model.device)
        model.width = int(meta["width"])
        if model.width not in (2, 4, 8, 16, 32):
            raise ValueError("invalid adapter block width")


def examples(file, tokenizer):
    with file.open(encoding="utf-8") as data:
        for i, line in enumerate(data, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"expected a JSON object at line {i}")
            if "messages" in row:
                messages = row["messages"]
                if not messages or messages[-1]["role"] != "assistant":
                    raise ValueError("chat examples must end with an assistant message")
                prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
                text = messages[-1]["content"]
            else:
                prompt = row.get("prompt", "")
                text = row.get("completion", row.get("text", ""))
            if not isinstance(text, str) or not text or not isinstance(prompt, str):
                raise ValueError(f"missing text or completion at line {i}")
            prefix = tokenizer.encode(prompt, add_special_tokens=False)
            tokens = tokenizer.encode(text, add_special_tokens=False)
            if not prefix:
                prefix, tokens = tokens[:1], tokens[1:]
            if not prefix or not tokens:
                raise ValueError(f"need a prefix and at least one target at line {i}")
            yield prefix, tokens


def publish(tensors, path, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        name = Path(tmp) / "adapter.safetensors"
        save_file({k: t.detach().contiguous().cpu() for k, t in tensors.items()}, name, metadata=metadata)
        os.link(name, path)  # Atomic, refuses to overwrite an existing checkpoint.


def train(model, dataset, args):
    params = initialize(model, args.rank)
    for tensor in params.values():
        tensor.requires_grad_(True)
    optim = torch.optim.AdamW(params.values(), lr=args.lr, weight_decay=0)
    rng = random.Random(args.seed)
    width = args.block_size
    step = 0
    while step < args.steps:
        before = step
        for prefix, labels in dataset():
            current = torch.tensor(prefix[-args.context:], device=model.device)
            targets = torch.tensor(labels, device=model.device)
            if ((current == model.mask).any() or (targets == model.mask).any()):
                raise ValueError("reserved mask token in training data")
            # The cache sees only committed tokens. The noisy branch
            # receives no clean copy of its targets, including in the left halo.
            cache = None
            consumed = 0
            for block in targets.split(width):
                with torch.no_grad():
                    _, cache = model.commit(current, cache)
                noisy = torch.full((width,), model.mask, device=model.device, dtype=torch.long)
                pick = torch.rand(len(block), device=model.device) < (1. if step % 2 == 0 else rng.random())
                pick[rng.randrange(len(block))] = True
                noisy[:len(block)] = torch.where(pick, model.mask, block)
                optim.zero_grad(set_to_none=True)
                hidden, _ = model.forward(noisy, cache, True)
                logits = F.linear(hidden[:len(block)][pick], model.head).float()
                loss = F.cross_entropy(logits, block[pick])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(params.values()), 1., error_if_nonfinite=True)
                optim.step()
                step += 1
                print(f"step={step} masked={len(logits)} loss={loss.item():.6f}", flush=True)
                if step == args.steps:
                    publish(params, args.output, dict(format="cfllm-bd-gdn-v1", rank=str(args.rank),
                            mask=str(model.mask), width=str(width)))
                    return
                consumed += len(block)
                current = block
                if cache[0] + len(block) + width > args.context:
                    current = torch.tensor((prefix + labels[:consumed])[-args.context:], device=model.device)
                    cache = None
        if before == step:
            raise ValueError("empty training set")


def main(argv):
    from block_cli import location, tokenizer
    p = argparse.ArgumentParser(prog="cfllm train diffusion-adapter", allow_abbrev=False)
    p.add_argument("model")
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--tensor-cores", action="store_true", help="use packed Qwen4 projections")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--block-size", type=int, choices=[2, 4, 8, 16, 32], default=8)
    p.add_argument("--context", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    device = p.add_mutually_exclusive_group()
    device.add_argument("--cpu", action="store_true")
    device.add_argument("--cuda", action="store_true")
    args = p.parse_args(argv)
    if args.steps < 1 or not 0 < args.lr <= 1 or not args.block_size <= args.context <= 16384:
        p.error("invalid training settings")
    if args.output.exists() or not args.data.is_file():
        p.error("expected a training JSONL file and an unused output path")
    torch.manual_seed(args.seed)
    if args.cpu:
        torch.set_num_threads(min(8, torch.get_num_threads()))
    elif not torch.cuda.is_available():
        p.error("CUDA unavailable, use --cpu")
    try:
        if args.model == "qwen4":
            import overtone_train
            return overtone_train.train(args, tokenizer, examples, publish)
        if args.tensor_cores:
            p.error("--tensor-cores requires qwen4")
        root = location(args.model)
        tok = tokenizer(root)
        model = Hybrid(root, "cpu" if args.cpu else "cuda")
        train(model, lambda: examples(args.data, tok), args)
    except (OSError, RuntimeError, KeyError, ValueError, TypeError) as error:
        p.error(str(error))


if __name__ == "__main__":
    main(sys.argv[4:])
