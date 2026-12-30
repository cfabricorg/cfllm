"""Small offline hybrid models exercise preview, replay, MoE routing and training."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import torch
from safetensors.torch import save_file
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from block_train import train, restore
from block_diffusion import Hybrid, route, experts


def fixture(path, clover):
    d = 128
    c = dict(model_type="clover_moe" if clover else "qwen3_5_text", block_size=8,
             num_hidden_layers=2, layer_types=["linear_attention", "full_attention"],
             head_dim=32, linear_num_key_heads=2, linear_num_value_heads=4,
             linear_key_head_dim=32, linear_value_head_dim=32, rms_norm_eps=1e-6,
             vocab_size=256, hidden_size=d, max_position_embeddings=128, eos_token_id=254,
             mask_token_id=255, num_experts_per_tok=2, moe_block_coreset_enabled=True,
             moe_block_coreset_top_p=.9, rope_parameters=dict(rope_theta=10000, partial_rotary_factor=.5))
    def rand(*shape):
        return .04 * torch.randn(*shape)
    w = {"model.embed_tokens.weight": rand(256, d), "lm_head.weight": rand(256, d), "model.norm.weight": rand(d)}
    for i in range(2):
        p = f"model.layers.{i}."
        for k in ("input_layernorm", "post_attention_layernorm"):
            w[p+k+".weight"] = rand(d)
        mlp = p+"mlp."
        if clover:
            w[mlp+"gate.weight"] = rand(8, d)
            w[mlp+"experts.gate_up_proj"] = rand(8, 2*d, d)
            w[mlp+"experts.down_proj"] = rand(8, d, d)
            w[mlp+"shared_expert_gate.weight"] = rand(1, d)
            mlp += "shared_expert."
        for j in ("gate", "up", "down"):
            w[mlp+j+"_proj.weight"] = rand(d, d)
    p = "model.layers.0.linear_attn."
    for k, size in (("qkv", 256), ("z", d), ("a", 4), ("b", 4)):
        w[p+"in_proj_"+k+".weight"] = rand(size, d)
    w[p+"conv1d.weight"] = rand(256, 1, 4)
    w[p+"out_proj.weight"] = rand(d, d)
    w[p+"norm.weight"] = torch.ones(32)
    w[p+"dt_bias"], w[p+"A_log"] = rand(4), rand(4)
    if clover:
        w[p+"conv_right_weight"] = rand(256, 1, 3)
        for key in ("history_bias", "history_c", "logit_scale"):
            w[p+"bd_softmax_"+key] = rand(4)
    p = "model.layers.1.self_attn."
    for k, size in (("q", 2*d), ("k", 64), ("v", 64), ("o", d)):
        w[p+k+"_proj.weight"] = rand(size, d)
    w[p+"q_norm.weight"], w[p+"k_norm.weight"] = rand(32), rand(32)
    (path/"config.json").write_text(json.dumps(c))
    save_file(w, path/"model.safetensors")


def check(path, device):
    fixture(path, True)
    model = Hybrid(path, device)
    prompt = torch.tensor([2, 5, 6, 8, 13], device=device)
    y, cache = model.forward(prompt)
    saved = [t.clone() for pair in cache[1] for t in pair]
    block = torch.tensor([255, 7, 255, 255], device=device)
    preview, _ = model.forward(block, cache, True)
    changed, _ = model.forward(block.flip(0), cache, True)
    assert not torch.equal(preview[0], changed[0])
    assert all(torch.equal(a, b) for a, b in zip(saved, (t for pair in cache[1] for t in pair)))
    continued, _ = model.forward(block, cache)
    whole, _ = model.forward(torch.cat((prompt, block)))
    torch.testing.assert_close(continued, whole[-len(block):], atol=.05 if device == "cuda" else 1e-5, rtol=.01)
    assert model.generate(prompt, 9, 4, .95, [], "spec")[0] == model.generate(prompt, 9, 4, .95, [], "ar")[0]
    for steps in (None, 1, 2):
        result, _ = model.generate(prompt, 9, 4, 1., [], steps=steps)
        assert len(result) == 9 and model.mask not in result
    scores = torch.randn(12, 8, device=device)
    ids, probs = route(scores, 2, .9)
    x = torch.randn(12, 128, device=device, dtype=model.head.dtype)
    w = model.w
    a, b = [w["layers.0.mlp.experts."+k] for k in ("gate_up_proj", "down_proj")]
    actual = experts(x, ids, probs, a, b)
    expected = experts(x.cpu().float(), ids.cpu(), probs.cpu(), a.cpu().float(), b.cpu().float())
    torch.testing.assert_close(actual.cpu().float(), expected, atol=.005, rtol=.01)


    fixture(path, False)
    dense = Hybrid(path, device)
    baseline = dense.forward(prompt)[0]
    args = SimpleNamespace(steps=2, seed=7, rank=4, block_size=4, context=16, lr=.002,
                           output=path/"adapter.safetensors")
    train(dense, lambda: [([2, 5, 6, 8, 13], [22, 23, 24, 25, 26])], args)
    assert dense.adapter["mask_offset"].abs().sum() > 0
    check_model = Hybrid(path, device)
    restore(check_model, args.output)
    assert check_model.width == 4 and torch.equal(baseline, check_model.forward(prompt)[0])
    assert torch.equal(dense.forward(block, None, True)[0], check_model.forward(block, None, True)[0])
    assert check_model.generate(prompt, 9, 4, .95, [], "spec")[0] == dense.generate(prompt, 9, 4, .95, [], "ar")[0]
    try:
        restore(check_model, path/"model.safetensors")
    except ValueError:
        pass
    else:
        raise AssertionError("accepted unrelated adapter")


if __name__ == "__main__":
    torch.manual_seed(77)
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as directory:
        check(Path(directory), "cuda" if "--cuda" in sys.argv else "cpu")
    print("Clover preview, prefix state, grouped experts and exact verification passed")
