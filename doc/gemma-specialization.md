# Workload-specific Gemma inference

## Goal and constraints

Make a faster candidate for a recurring workload while keeping the parent
checkpoint available. Track end-to-end correctness, time to first token,
decode tokens per second, memory, bytes read and fallback frequency. A faster
wrong answer counts as a failure. Keep the original file and profile separate
and require an explicit choice to route traffic to a new candidate.

For the pinned Gemma 4 31B Q4_K_M, the matrices read by a dense forward pass
including the tied head total 18,302,570,496 bytes. The entire tensor payload
is 18,307,899,264 bytes. Even removing all alignment gaps could save little.
At [Thor's 273 GB/s peak](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-thor/),
50 single-stream tokens/s would allow 5.46 GB per token, before KV reads and
other work. A physical reduction, multiple accepted tokens per pass, or
a smaller backend for some requests can address that gap.

## Experiments and rollout

1. Optimize the dense CUDA kernels while comparing every tested output with
   the existing FP32 projection. Repeat warmed HTTP requests in alternating
   order on the same host. Count generated tokens after the prompt separately.
2. Convert the 55 Q6_K tensors to Q4_K and measure the result. Keep the full
   tokenizer and head. Check a two-turn tool call with a fixed result.
3. Collect aggregate activity after GeGLU for each layer and channel during
   normal inference. Count token occurrences independently. Persist totals
   between runs, without prompt text or ordered token sequences. Treat even
   aggregate profiles as private and keep one per parent and workload.
4. Rank channels on calibration traffic. Physically gather matching gate and
   up rows and down columns. Compare selecting entire K blocks with selecting
   individual channels and re-encoding down rows. Preserve attention and the
   vocabulary, since a rare identifier can be essential in a tool argument.
   Evaluate multiple widths, including an unpruned control. This is a
   data-dependent pruning heuristic. It does not fine-tune surviving weights.
5. Serve separate candidates on separate ports. Give callers stable aliases
   and an explicit parent route. Select eligible providers before streaming,
   record latency and errors, and fail over only before delivering output.
   Pin tools and out-of-scope requests to backends tested for those cases.
6. Refit on fresh calibration traffic and replay separate held-out requests.
   Record expected outputs or executable checks, schema validity, failed
   attempts and absolute latency. Compare answers against independent checks
   before enabling a candidate. Keep a rollback path. Evaluate using a small
   candidate for verified proposals if it cannot reliably answer on its own.

## Reference implementations

The requested `../../vllmthor` tree was absent here. The local Thor experiments
are under `../../vllmqwen` at revision `f289bb3`. In `light/`,
`experiments/profile_expert_visits.py` measures ordered projection visits,
`experiments/build_code_vocab.py` separates fit data from held-out sources,
and `verified_vocab.py` restricts the draft head. `adaptive.py` checks proposed
tokens with the full model. `learn/router.py` limits specialists to eligible
requests and `learn/train.py` fits adapters from reviewed examples. Those
are distinct stages. A high token frequency by itself cannot justify
discarding part of the full model's output vocabulary.

Related approaches include [structured pruning](https://arxiv.org/abs/2305.11627),
[activation-based importance](https://arxiv.org/abs/2312.11983),
[verified speculative decoding](https://proceedings.mlr.press/v202/leviathan23a.html)
and [preference-based routing](https://arxiv.org/abs/2406.18665).

## Collect calibration activity

```sh
CFLLM_G4_PROFILE=build/coding.stats ./cfllm --cuda etc/gemma4.toml
# In another terminal, after representative requests
python3 tools/gemma-activity.py build/coding.stats --keep 0.75
```

The same environment variable works with `run` and `--chat-stream`.
Use a separate file per workload. The writer takes a lock, resumes a
matching profile and atomically replaces the snapshot after each request.
A size check and a SHA-256 digest of 1,024 sampled pages detect accidental
checkpoint mix-ups. Use a full file digest for integrity checks.

Each evaluated input row contributes one token count and the squared
GeGLU value of each channel, including verification rows. Cached prefix
rows contribute only when recomputed. The CUDA accumulator stays on the
device until a request finishes. Profiling adds work and about 7 MB of disk
writes per request. Leave the variable unset for production benchmarks.
Protect the profile as workload data. Rare token counts can be identifying.
Retained activity is a calibration statistic and cannot establish accuracy.

## Build and run a smaller GGUF

```sh
./cfllm compact gemma4:31b build/coding.stats build/models/gemma4-code-16128.gguf 16128
./cfllm --cuda -n 64 run build/models/gemma4-code-16128.gguf 'Write a C function to reverse a list.'
python3 tests/gemma4-tools.py cli build/models/gemma4-code-16128.gguf
```

The last number is the new feed-forward width. Choose a positive multiple
of 256 below the parent's width. 16,128 keeps 75% of the original 21,504
channels in each of 60 layers. Selection is independent for each layer.
The default `channels` mode copies gate and up rows, gathers the matching
down columns and re-encodes each down row in its original Q4_K or Q6_K
format. Append `blocks` to select whole groups of 256 channels and copy
the down blocks without any additional quantization error. Both modes are
lossy because they drop channels. Both preserve the full output vocabulary.

The builder reads a complete snapshot while the parent can continue
collecting activity. Use a fresh output name for every revision. Only
deploy after the command exits successfully and held-out checks pass.
Subsequent builds from the full model can bring back previously dropped
channels. A profile collected from a subset is specific to that subset.
