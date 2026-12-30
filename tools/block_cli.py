"""CFLLM block diffusion CLI for local hybrid checkpoints."""
import argparse

from pathlib import Path
import sys
import time

try:
    import torch
    from transformers import PreTrainedTokenizerFast
    from block_diffusion import Hybrid
except ImportError as error:
    raise SystemExit(f"Install PyTorch, safetensors and Transformers for hybrid diffusion ({error})")

PATHS = {"clover:35b": "build/models/clover", "qwen3.5-base:0.8b": "build/models/qwen3.5-base"}


def location(name):
    root = Path(PATHS.get(name, name)).expanduser()
    if name in PATHS and not (root / "model.safetensors.index.json").exists():
        raise ValueError(f"run cfllm pull {name} or supply a snapshot directory")
    return root


def tokenizer(root):
    return PreTrainedTokenizerFast.from_pretrained(root, local_files_only=True)


def chat(args, model, tok, history, text):
    if not args.raw and tok.chat_template:
        history.append(dict(role="user", content=text))
        rendered = tok.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
        ids = tok.encode(rendered, add_special_tokens=False)
    else:
        ids = tok.encode(text)
    if not ids:
        raise ValueError("empty prompt")
    tokens = torch.tensor(ids, device=model.device)
    eos = model.c["eos_token_id"]
    stops = set(eos if isinstance(eos, list) else [eos])
    if tok.eos_token_id is not None:
        stops.add(tok.eos_token_id)
    for sample in range(args.repeat):
        start = time.perf_counter()
        output, passes = model.generate(tokens, args.n, args.block_size, args.threshold, stops,
                                        args.strategy, args.steps)
        elapsed = time.perf_counter() - start
        reply = tok.decode(output, skip_special_tokens=True)
        print(reply, flush=True)
        print(f"block sample={sample+1} prompt={len(ids)} generated={len(output)} passes={passes} "
              f"elapsed_ms={elapsed*1000:.2f} tokens/s={len(output)/elapsed:.2f}", file=sys.stderr)
    history.append(dict(role="assistant", content=reply))


def main(argv):
    p = argparse.ArgumentParser(prog="cfllm diffusion", allow_abbrev=False)
    p.add_argument("verb", choices=["clover", "hybrid", "run", "chat"])
    p.add_argument("model")
    p.add_argument("prompt", nargs="?")
    p.add_argument("--adapter", type=Path)
    p.add_argument("-n", type=int, default=128)
    p.add_argument("--block-size", type=int)
    p.add_argument("--steps", type=int)
    p.add_argument("--threshold", type=float, default=.95)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--strategy", choices=["block", "spec", "ar"], default="block")
    p.add_argument("--raw", action="store_true")
    p.add_argument("--system")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--cpu", action="store_true")
    group.add_argument("--cuda", action="store_true")
    args = p.parse_intermixed_args(argv)
    if args.prompt is None and args.verb != "chat":
        p.error("missing prompt")
    if (args.block_size not in (None, 2, 4, 8, 16, 32) or not 1 <= args.n <= 131072 or
            not 0 <= args.threshold <= 1 or not 1 <= args.repeat <= 1000 or
            (args.steps is not None and (not 1 <= args.steps <= 32 or args.strategy != "block"))):
        p.error("invalid block generation options")
    try:
        path = location(args.model)
        tok = tokenizer(path)
        if args.cpu:
            torch.set_num_threads(min(8, torch.get_num_threads()))
        elif not torch.cuda.is_available():
            p.error("CUDA unavailable, use --cpu")
        model = Hybrid(path, "cpu" if args.cpu else "cuda")
        if args.verb == "clover" and not model.clover:
            p.error("expected a Clover snapshot")
        if args.adapter:
            from block_train import restore
            restore(model, args.adapter)
        if args.block_size is None:
            args.block_size = model.width if args.adapter else min(model.width, 16)
        if args.steps and args.steps > args.block_size:
            p.error("--steps exceeds block width")
        history = []
        if args.system:
            if args.raw or not tok.chat_template:
                p.error("--system requires a chat template")
            history.append(dict(role="system", content=args.system))
        if args.prompt is not None:
            chat(args, model, tok, history, args.prompt)
        else:
            for line in sys.stdin:
                text = line.strip()
                if text in {"/quit", "/exit"}:
                    break
                if text == "/clear":
                    history[:] = history[:int(bool(args.system))]
                elif text:
                    chat(args, model, tok, history, text)
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as error:
        p.error(str(error))


if __name__ == "__main__":
    main(sys.argv[3:] if sys.argv[2] == "diffusion" else sys.argv[2:])
