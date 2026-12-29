# GPT-OSS 20B on Apple silicon

This guide uses [native Metal](../etc/gptoss.toml) with one worker and
model ID `gpt-oss:20b` at `http://127.0.0.1:8184/v1`. For CUDA or HIP
use the [GPU profile](gpu.md#choose-a-profile). To leave inference in
Ollama, use the [forwarder](serving.md#forward-requests) on 8185.

For slow replies check [reasoning limits](#reasoning-and-output-limits),
[prompt reuse](#prompt-caching-and-replay) and [measured coding turns](parallelism.md#compare-coding-turns).

## Build and link the model

Start with a [sibling CFabric checkout](getting-started.md#build-cfllm).
From the CFLLM repository root, build the executable and Metal backend.
Download the [ggml-org MXFP4 GGUF](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF)
directly from Hugging Face and open it in the terminal.

```sh
make -C ../cfabric cfabric
make
model=$(./cfllm pull ggml-org/gpt-oss-20b-GGUF gpt-oss-20b-MXFP4.gguf)
./cfllm inspect "$model"
./cfllm -c 8192 chat "$model"
```

If you already downloaded the file, use `./cfllm list --paths` and pass
its exact path to `chat`. A wildcard can expand to several models. The
shortcut `./cfllm -c 8192 chat gpt-oss:20b` uses the same URL cache as the
pull command above. Each new download is checked against its SHA-256 digest.

The 12.1 GB GGUF stores MXFP4 experts and Q8_0 dense matrices. At load time
CFLLM expands the latter into 3.59 GB of BF16 memory for the GPU kernels.
The experts remain mapped from disk. GGUFs with BF16 dense matrices skip
this conversion. The original file stays unchanged.

To use the server profile below, link the cached model once.

```sh
make fetch-gpt-oss
./cfllm inspect etc/gptoss.toml
```

This target downloads the Hugging Face model if needed and preserves an
existing `build/models/gpt-oss-20b.gguf`. To explicitly link an Ollama
installation instead, use `make link-gpt-oss-ollama` with `jq` installed.
That link depends on the blob remaining in the Ollama store.

## Start the server

```sh
./cfllm etc/gptoss.toml
```

With `device` omitted or set to `"auto"`, CFLLM checks for CUDA, then HIP
with the plugin installed, then Metal on macOS. On Apple silicon, look for
`Native GPT-OSS 20B on Metal` in the startup message. [CUDA and HIP](gpu.md#choose-a-profile)
go straight to the final answer and do not support the reasoning options below.

Send a chat request from another terminal.

```sh
curl -sS http://127.0.0.1:8184/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gpt-oss:20b","messages":[{"role":"user","content":"What is 2+2?"}],"reasoning_effort":"low"}'
```

For a single prompt without starting a server, run
`./cfllm -n 256 run etc/gptoss.toml 'What is 2+2?'`.
To specify the backend and port and warm up before serving, use
`./cfllm --metal --warmup -p 9999 etc/gptoss.toml` instead of the default
server command. Match the client port to the one you choose.

## Context and sampling

The CLI and server default to greedy text generation with a 131,072-token context.
Use `-c 8192` for a smaller KV cache. The full context uses about 3 GiB
of KV storage, with 128 rolling positions on sliding-window layers.

The server uses one worker and supports chat completions with optional
SSE streaming. Set `temperature` from 0 to 2, `top_p` in (0, 1], `top_k`
from 0 to 512 (0 keeps all rows), and an optional nonnegative 31-bit
`seed` in chat requests. Sampling bypasses speculative decoding and
completion replay. Prompt KV reuse remains enabled.

See the [API guide](api.md#tool-calls) for tool calls and structured output.

## Reasoning and output limits

For `./cfllm -c 128k --auto chat etc/gptoss.toml`, 128k is the conversation
capacity. Each turn defaults to 512 output tokens. Metal chat defaults to
low effort and caps analysis at 64 tokens (256 for medium, 512 for high),
at most half the turn budget. Below 16 output tokens it starts directly
in the final channel. An explicit reasoning cap overrides these limits.
While the terminal waits for input, Metal prepares the visible reply and
next user header for reuse. A failed CLI turn with no visible answer is
discarded. The cache keeps the prompt for a retry. Near the end of the
context the console shortens the output budget to the remaining space.

The output budget includes reasoning. The CLI displays the final answer.
For HTTP requests without a token limit, explicit `low`, `medium` and
`high` reasoning levels allow up to 1,536 tokens. Other requests default
to 512. Both defaults fit within the remaining context. Set
`max_completion_tokens` or `max_tokens` to control latency. A small budget
can run out before the model produces any visible text.

Choose how much reasoning to request with `--effort low|medium|high`.
The model decides when to answer. For a hard ceiling, add
`--max-reasoning-tokens 128` to `run` or to the server command.
The HTTP fields `reasoning_effort` and `max_reasoning_tokens` override
the corresponding CLI defaults, which override the same keys in
`[gptoss]`. For `run` and HTTP there is no separate reasoning cap by default.

At the ceiling CFLLM closes analysis and starts the final answer. Allow
space in the total limit for six Harmony control tokens and the answer.
Zero, `--effort none` and `--effort off` start directly in the final
channel. Cutting reasoning short can reduce answer quality.
`usage.completion_tokens_details` reports `reasoning_tokens`,
`reasoning_budget_reached` and the number of newly inserted `forced_tokens`.
Decode throughput excludes these known tokens and replayed tokens.
Visible throughput includes time spent on the prompt and reasoning.

GPT-OSS streams analysis in `delta.reasoning_content` separately from
`delta.content` and `delta.tool_calls`. Non-streaming replies omit analysis.

## Chat with pmai

Keep a single model server resident and connect pmai to its port.
Running two large models at once can put substantial pressure on
unified memory even if one server is idle.

```sh
pmai --provider cfllm --base-url http://127.0.0.1:8184/v1 --model gpt-oss:20b --effort low
```

Use `--effort off` to skip reasoning or `/set ui.thinking full` for a live
preview. The `status` setting shows only the activity indicator.

For automatic selection in pmai, use a build with CFLLM budget support.

```sh
pmai --no-tools --provider cfllm --base-url http://127.0.0.1:8184/v1 \
  --model gpt-oss:20b --effort auto --thinking-budget 128 'Why can two threads lose counter updates?'
```

The provider name enables `max_reasoning_tokens`. Omit the budget to let
the model finish reasoning within the total output limit. For a separate
selector use `--effort-model PROVIDER::MODEL` with a configured pmai
provider. A fixed `--effort low` avoids the selection request and keeps
the effort header stable across follow-ups.

## Warmup

[Server warmup](serving.md#warm-up-a-local-server) is optional for GPT-OSS.

`--warmup` also uses idle time after a completed reasoning
reply to prepare the visible answer and the next user message header.
Clients usually omit hidden analysis from chat history. Reusing its KV state would
change the next answer. The worker checks for incoming requests between
tiles and reuses only the exact matching prefix of the returned token
IDs. This costs extra GPU work when the client never follows up.

On macOS 15 or newer, if the GGUF fits the GPU's recommended working
set, terminal chat and servers with `--warmup` ask Metal to keep the
mapped weights resident between turns. Terminal chat begins loading
weights in the background at the first prompt. This can hold about
12 GiB of unified memory for GPT-OSS 20B. Both stop renewing the request
after `idle_seconds` without inference (120 seconds in `etc/gptoss.toml`).
Health checks do not reset this timer. Run one copy of the weights at a time on a 32 GiB Mac.

## Prompt caching and replay

The single worker retains the previous prompt's KV state. Short direct
requests with at most 1,024 tokens including the output limit use a
separate slot so an effort decision can reuse its own prefix and preserve
the conversation. The slot allocates up to 60 MiB of KV on first use and
holds up to three 12 MiB local snapshots. Larger requests share the main
slot. If that slot is empty and still at its initial size, an expanding
direct conversation can take its place without copying KV. An exact
continuation can stay there if the output budget shrinks again.
Changing the effort header can invalidate most of a cached prompt.

For prompts over 128 tokens, a local KV snapshot (up to 12 MiB) lets a
changed question reuse a matching system or conversation prefix. With a single
long message the snapshot targets the start of the final 128-token chunk.
Check `usage.prompt_tokens_details.cached_tokens` for the actual count.
Global KV storage grows on demand from 1024 positions.

An exact prompt match can replay the previous greedy response or resume
it after a length limit. `usage.completion_tokens_details` reports replayed
tokens in `cached_tokens` and shows accepted and rejected predictions.
Exclude replays when measuring fresh throughput.

## Greedy decoding and verification

Prefill processes up to 16 known tokens per pass, including the tail.
Verification stays at up to four tokens per pass.
A Chapel predictor looks for recurring suffixes and periodic patterns.
Up to five recent matches of the longest suffix vote on the next token.
For suffixes of two to four tokens, the predictor skips the guess if
there is no majority. Matches shorter than eight tokens usually propose
one token. A suffix of at least three tokens can propose three when
multiple matches agree on the continuation. Longer matches and
arithmetic patterns can also propose up to three. The model checks
each against greedy decoding.

Only the matching prefix and the model's next token are emitted. Each
response tracks the time per useful prediction. If a batch size costs
more than single-token decoding, the predictor temporarily skips that
size and retries after 8, 16 or 48 tokens. During that interval it can
still verify a shorter prefix at a width that has saved time in this
response. See the [M1 Max coding benchmark](parallelism.md#compare-coding-turns)
for a comparison with drafting disabled and with Ollama. Set
`CFLLM_GPT_SERIAL=1` before launch to disable batching, drafting and
completion replay for comparison.

## Metal kernels

CFabric compiles the BF16 attention projections and vocabulary head from
Chapel to Metal. For one token, `src/kernels/gptoss.chpl` and
`src/kernels/gpt_vocab.chpl` share one activation vector across four
weight rows. For multiple tokens, `src/kernels/gpt_bias.chpl` adds QKV
bias before storing each result and `src/kernels/gpt_residual.chpl` adds
the output bias and residual in order. The vocabulary projection uses
`src/kernels/gpt_batch.chpl`. Each kernel shares activations and weights
across four rows and up to four input states at a time. Wider prompts use
consecutive blocks of four. Prefill handles up to 16 known tokens per
command, including partial batches. For example, 14 remaining tokens
share one pass through the layers and only the last needs a vocabulary
projection.
Only live rows update the KV cache or participate in winner selection.
The Metal tests retain `gpt_head.chpl` as a four-token reference.

CFabric also compiles `src/kernels/gpt_draft.chpl` to an ARM64 object.
The native Metal backend binds the GGUF buffers directly. It shares input
loads across four MXFP4 expert rows and reduces the vocabulary to one
candidate per 128 logits. Attention uses 128-position partitions. Each
threadgroup handles one query head through 128 positions, two through
512, and all eight heads sharing a KV head for longer contexts.

See [GPT-OSS tests](testing.md#gpt-oss), [Metal benchmarks](testing.md#benchmark-gpt-oss)
and the [Apple Neural Engine experiment](testing.md#independent-work-on-the-apple-neural-engine).
