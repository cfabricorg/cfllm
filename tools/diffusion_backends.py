"""Optional local-only text diffusion engines. Never import checkpoint code."""
import argparse
import json
from pathlib import Path
import sys
import time

try:
    import torch
    from transformers import PreTrainedTokenizerFast
except ImportError as exc:
    raise SystemExit(f"Install PyTorch, safetensors and transformers for this backend ({exc})")


class Gemma:
    def __init__(self, o, config, tokenizer):
        from transformers import (DiffusionGemmaForBlockDiffusion, DiffusionGemmaGenerationConfig,
                                  EntropyBoundSamplerConfig)
        if config["model_type"] != "diffusion_gemma":
            raise ValueError("expected a DiffusionGemma snapshot")
        dtype = torch.float32 if o.cpu or config.get("dtype") == "float32" else torch.bfloat16
        self.model = DiffusionGemmaForBlockDiffusion.from_pretrained(
            o.model, local_files_only=True, use_safetensors=True, dtype=dtype,
        ).to(o.device).eval()
        self.generation = DiffusionGemmaGenerationConfig(
            max_new_tokens=o.n, max_denoising_steps=o.steps or 64, return_dict_in_generate=True,
            sampler_config=EntropyBoundSamplerConfig(entropy_bound=o.entropy),
            t_min=.4, t_max=.8, stability_threshold=3, confidence_threshold=.05,
            cache_implementation="dynamic", bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)

    def generate(self, ids):
        result = self.model.generate(input_ids=ids[None], generation_config=self.generation)
        return result.sequences[0, len(ids):].tolist(), f"tokens/forward={float(result.tokens_per_forward):.2f}"


@torch.inference_mode()
def run(o):
    config = json.loads((o.model / "config.json").read_text())
    tokenizer = PreTrainedTokenizerFast.from_pretrained(o.model, local_files_only=True)
    if tokenizer.chat_template and not o.raw:
        text = tokenizer.apply_chat_template([dict(role="user", content=o.prompt)],
                                             add_generation_prompt=True, tokenize=False)
        tokens = tokenizer.encode(text, add_special_tokens=False)
    else:
        tokens = tokenizer.encode(o.prompt)
    if not tokens or len(tokens) + o.n > 4096:
        raise ValueError("expected a nonempty prompt, at most 4096 tokens including output")
    o.device = "cpu" if o.cpu else "cuda"
    if o.cpu:
        torch.set_num_threads(min(torch.get_num_threads(), 8))
    elif not torch.cuda.is_available():
        raise ValueError("CUDA unavailable, use --cpu")
    ids = torch.tensor(tokens, device=o.device)
    if o.backend == "nemotron":
        from diffusion_nemotron import Nemotron
        engine = Nemotron(o, config, tokenizer, len(ids))
    else:
        engine = Gemma(o, config, tokenizer)
    for sample in range(o.repeat):
        torch.manual_seed(o.seed)
        if not o.cpu:
            torch.cuda.synchronize()
        start = time.perf_counter()
        result, details = engine.generate(ids)
        elapsed = time.perf_counter() - start
        result = result[:o.n]
        if tokenizer.eos_token_id in result:
            result = result[:result.index(tokenizer.eos_token_id)]
        if not sample:
            print(tokenizer.decode(result, skip_special_tokens=True))
        print(f"{o.backend} sample={sample+1} prompt={len(ids)} generated={len(result)} "
              f"elapsed_ms={elapsed*1000:.3f} tokens/s={len(result)/elapsed:.2f} {details}", file=sys.stderr)


def main(args):
    p = argparse.ArgumentParser(prog="cfllm diffusion", allow_abbrev=False)
    p.add_argument("backend", choices=["gemma", "nemotron"])
    p.add_argument("model", type=Path)
    p.add_argument("prompt")
    p.add_argument("-n", type=int, default=64)
    p.add_argument("--steps", type=int)
    p.add_argument("--raw", action="store_true")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--entropy", type=float)
    p.add_argument("--strategy", choices=["ar", "spec", "block"])
    p.add_argument("--block-size", type=int)
    p.add_argument("--no-graph", action="store_true")
    device = p.add_mutually_exclusive_group()
    device.add_argument("--cpu", action="store_true")
    device.add_argument("--cuda", action="store_true")
    o = p.parse_args(args)
    if o.backend == "gemma" and (o.strategy or o.block_size is not None or o.no_graph):
        p.error("strategy, block size and graph settings apply to Nemotron")
    if o.backend == "nemotron" and o.entropy is not None:
        p.error("entropy applies to Gemma")
    if o.strategy == "ar" and (o.steps or o.block_size is not None):
        p.error("AR decoding uses one token per step")
    o.strategy = o.strategy or "spec"
    if o.entropy is None:
        o.entropy = 1.
    if o.block_size is None:
        o.block_size = 8 if o.strategy == "spec" else 32
    if (not 2 <= o.block_size <= 64 or not 1 <= o.n <= 4096 or not 1 <= o.repeat <= 1000 or
            not 0 <= o.seed < 2**31 or (o.steps is not None and not 1 <= o.steps <= 256) or
            not 0 < o.entropy <= 32):
        p.error("invalid denoising settings")
    try:
        run(o)
    except (OSError, ImportError, ValueError, RuntimeError, KeyError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main(sys.argv[3:])
