# CFLLM

CFLLM uses C for the service and storage, Chapel for model math and CFabric for compilation.
Use [GPT-OSS on Metal](#gpt-oss-on-metal), run TinyStories 260K locally or [serve Qwen4 on CPU or NVIDIA Thor](#qwen4-on-thor). Qwen4 also supports [Metal index scoring on Apple silicon](#qwen4-index-scoring-on-apple-silicon).

## Run locally

Use sibling CFabric `5021dcea1` or later for packed Chapel Tensor Core
projections, BF16 mixer SIMD on ARM64 and CUDA E2M1 unpacking.
On Apple silicon, build `cfabric` and `libcfabric.dylib`
from the same checkout. The build uses the library's Chapel frontend to
generate C for CFabric's source-only Mach-O linker.

Run these commands from the CFLLM root.

```sh
../cfabric/cfpkg build
make fetch-gguf
./cfllm run build/models/stories260K.gguf 'Once upon a time'
./cfllm -p 9000 etc/gguf.toml
```

The last command starts the local server. In a second terminal try

```sh
curl -sS http://127.0.0.1:9000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"stories260K","prompt":"Once upon a time","max_tokens":64,"temperature":0.8,"top_k":40,"top_p":0.95}'
```

Use `"stream":true` for SSE. TinyStories accepts a single user message
and has a 512-token context. Local profiles never forward
a prompt. Running `./cfllm` alone loads [the gateway](etc/cfllm.toml) on
port 8181 and forwards requests to a separately running server on port 8000.

### Server workers

The server defaults to four workers. Set `workers` in `[server]` or use
`-j COUNT` to override the profile for one launch. Both accept 1 through
64. Each worker handles one request at a time. The flag applies only
to the server. Native GPT-OSS on Metal requires its single-worker profile.
TinyStories hybrid mode needs at least two workers.

```sh
./cfllm etc/qwen4-exuo.toml
./cfllm -j 1 -p 9999 etc/qwen4-exuo.toml
```

Use the first command for concurrent requests or the second to keep
one worker's prefix cache hot and limit memory for simultaneous sequences.
The [Thor worker benchmark](doc/qwen4-thor.md#concurrent-request-workers)
compares aggregate throughput and checks the text for every prompt.

### Warm up a local server

Set `warmup = true` in `[server]` to run a short inference before the server
starts listening. Both Qwen4 profiles enable it. Other profiles default
to off. The CLI flags `--warmup` and `--no-warmup` override the profile.
Warmup moves kernel initialization and initial weight reads to
startup. The first request still has to process its own prompt. Warmup
discards its output and leaves the conversation cache empty.

On Qwen4 CUDA, warmup also uses the configured CPU threads to read
the target's routed experts in parallel. This reads about 16 GiB on
Exuo before the server starts listening. The workers share the same
read-only mappings. Sparse embedding tables and the MTP expert banks
still load on demand.

The option works with native GPT-OSS, Qwen4 and TinyStories servers.
Proxies reject warmup. One-shot commands ignore the server setting
and reject explicit warmup flags. Wait for the listening message
or a successful `GET /health` before sending requests.

On GPT-OSS, `--warmup` also uses idle time after a completed reasoning
reply to prepare the visible answer and the next user message header.
Clients usually omit hidden analysis from chat history. Reusing its KV state would
change the next answer. The worker checks for incoming requests between
tiles and reuses only the exact matching prefix of the returned token
IDs. This costs extra GPU work when the client never follows up.

On macOS 15 or newer, if the GGUF fits the GPU's recommended working
set, `--warmup` also asks Metal to keep the mapped weights resident
between turns. This can hold about 12 GiB of unified memory for GPT-OSS
20B. The server stops renewing the request after `idle_seconds` without
inference (120 seconds in `etc/gptoss.toml`). Health checks do not reset
this timer. Run one copy of the weights at a time on a 32 GiB Mac.

### Limit the output vocabulary

Use `--vocab N` with a local server or `run` to score at most N output
rows per prediction. The default scores every row. Values at or above
the loaded vocabulary size select full scoring. The tokenizer still
accepts all input IDs. Unless `-q` is set, startup prints the effective
row count and the full size.

```sh
./cfllm --metal --warmup --vocab 32768 -p 9999 etc/gptoss.toml
./cfllm --vocab 65536 etc/qwen4-exuo.toml
```

**Smaller budgets are approximate.** Omitting one winning token can
change the rest of the answer, including code, tool calls and reasoning.
In a [five-prompt test](doc/rules/XP.md#profile-vocabulary-and-expert-reuse)
32,768 rows changed 59 of 320 next-token choices. Omit the flag to
keep every target token eligible.

- GPT-OSS on Metal and Qwen4 on CPU or CUDA accept budgets from 4,096.
  The shared Chapel selector drops whole 128-row pages until the head
  fits, retaining the final control pages. Half the budget normally goes
  to low merge ranks. The rest favors pages frequent in the prompt.
  The original weights stay in place. MTP uses the target pages. DFlash2
  can use a smaller draft budget. With Qwen4 Metal index scoring the
  output head runs on CPU.
- TinyStories on CPU or CUDA scores the first N rows. It needs at least
  259 to keep its control and byte tokens. Values above 512 use all rows.
- Forwarding profiles and `inspect` reject this local generation option.

### Limit DFlash2 proposals independently

```sh
./cfllm etc/qwen4-exuo.toml
```

Both Qwen4 profiles ship with `draft_vocab = 65536` under `[snapshot]`.
Override it with `--draft-vocab N` (minimum 4,096). The draft uses
the same page selection rule as `--vocab`, rebuilding its list from the
whole prompt on each request. The target still checks proposals against
its full vocabulary unless you also set `--vocab`. In that case the draft
budget cannot exceed the target budget. Omit the key and flag to share
the target list.

Exuo scores 65,430 draft rows and 142,742 target rows after page rounding.
Full Qwen4 scores 65,536 draft rows and 248,320 target rows.
A smaller draft saves projection work but can cause more rejections.
Measure accepted tokens and total output time on representative prompts.
A profile's `draft_vocab` has no effect with DFlash2 disabled.

### Measure prompt and decode time separately

Local generation responses include a top-level `timings` object alongside
`usage`. For streaming, request `stream_options.include_usage` and read
the final usage event. The server reports uncached input tokens in
`prompt_n` and prompt processing time in `prompt_ms`. Decode uses
`predicted_n`, `predicted_ms` and `predicted_per_second`. The first
prediction comes from prefill. Replayed tokens also contribute no new
decode work. The rate is zero when there is no timed decode interval.

The client also waits for prompt processing, hidden reasoning and delivery.
Measure time to the first visible token and total request time separately.
`usage.completion_tokens_details.reasoning_tokens` counts reasoning text
without exposing it. A zero value lets clients recognize direct answers.

With pmai installed, run a three-turn chat through any local OpenAI-compatible
server. Use its port and model name, for example

```sh
python3 tools/bench-pmai.py 9999 --model gpt-oss:20b --effort low
python3 tools/bench-pmai.py 9999 --provider cfllm --effort auto --thinking-budget 128
```

The script uses a temporary pmai home, disables tools and resumes the same
conversation after a four-second pause. Try `--pause 0` for immediate
follow-ups. Compare `wall_s` and `wall_tok_s` across servers. The latter
divides all reported output tokens, including reasoning, by the whole
request time. For a conversation divide total output by total request
time. The first streamed token (`first_s`) may be reasoning on some
servers. The client's `pmai_tok_s` can include prompt time when reasoning
is hidden. The `decode_tok_s` column is blank unless both pmai and the server support
decode timings. See the [three-turn measurements](doc/rules/XP.md#measure-resumed-chat-in-the-client).

With `--effort auto`, pmai can reuse a previous decision or ask a model to
choose the level. Add `--effort-model local` to estimate effort without
calling a selector. The script keeps the usual columns for the answer
and reports `selector_calls`, selector input, cached and output tokens
separately. Compare `turn_s` for the whole CLI invocation, including any
decision. A zero thinking budget disables the selector.

Use `--suite coding` for [twelve related C and Chapel questions](doc/rules/XP.md#time-a-twelve-turn-coding-conversation).
It records the size and checksum of each reply and fails on an empty answer. For
a controlled comparison, reserve the GPU for the benchmark server with
`CFLLM_METAL_BENCH=1 ./cfllm --metal --warmup -p 9999 etc/gptoss.toml`.
Metal tests and profiles use the same per-user advisory lock. Regular
GPT-OSS servers can share the GPU with each other. While a benchmark holds
the lock, another GPT-OSS Metal process exits before opening its weights.
Other programs such as Ollama do not check this lock, so unload their
weights before timing.

Set `CFLLM_METAL_TRACE=1` on the server to log per-command times and
system-wide memory counters. The queue interval includes the time spent
in commit. The gap between batches can include user idle time. Use
`CFLLM_GPT_NO_DRAFT=1` to test serial decoding with the same prompt
batching and history reuse. Leave tracing off for throughput measurements.

## Native tools and structured chat

Use `POST /v1/chat/completions` with OpenAI function definitions. The
agent executes calls and sends back the assistant message followed by a
`tool` message with the matching `tool_call_id` and text result. Keep
the tools in subsequent requests. Use the full vocabulary for code and
exact file contents. An abbreviated vocabulary can change identifiers.

```sh
curl -sS http://127.0.0.1:9999/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"gpt-oss:20b",
  "messages":[{"role":"user","content":"Check the build status."}],
  "tools":[{"type":"function","function":{"name":"build_status","strict":true,
    "parameters":{"type":"object","properties":{},"additionalProperties":false}}}],
  "tool_choice":"required"
}'
```

- `tool_choice` accepts `auto` (default), `none`, `required`, or a named
  function such as `{"type":"function","function":{"name":"build_status"}}`.
  The guided decoder emits one call per turn. Qwen4 retains its native
  multiple-call template for ordinary non-strict automatic requests.
- For JSON output set `response_format` to `{"type":"json_object"}` or
  `{"type":"json_schema","json_schema":{"name":"status","schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}}}`.
- GPT-OSS, Qwen4 and Stories share a token filter for guided requests.
  It enforces object roots, declared properties, required keys, nested
  arrays with `items`, primitive types, type lists, scalar `enum` and
  `const`. Objects with declared fields use only those fields. Limits
  are 64 fields or choices per rule (63 automatic tools plus the answer
  option), 32 JSON levels and two consecutive whitespace bytes outside
  strings. Strict tools and response schemas reject unsupported constraints
  such as references, patterns and numeric bounds. Non-strict tools may
  include extra hints that the decoder does not enforce.
- With automatic tools, native GPT-OSS can reason before choosing a
  function or answering. It defaults to low effort. Low, medium and high
  allow 128, 256 and 512 reasoning tokens respectively. An explicit
  `max_reasoning_tokens` overrides that allowance. Reasoning uses at most
  one third of the total output budget. Requests with an explicit limit
  below 64 tokens, zero reasoning budget or effort off skip this phase.
  Required calls and standalone JSON output start directly in the schema.
- SSE sends a complete validated call or answer before the finish event.
  A token limit reached mid-object yields `length` without a partial call.
  Allow room for the tool definitions, history and reply. Stories has
  only 512 tokens and is useful for testing the protocol. Model skill
  still determines which tool and argument values it chooses.
- Proxied requests depend on the upstream provider's capabilities.

With a running native server, run `python3 tests/guided.py 9999 gpt-oss:20b`
to check the protocol without executing a tool.

## GPT-OSS on Metal

From the repository root on Apple silicon, build the server and its Metal
backend, then link the GPT-OSS 20B GGUF and start the native server.

```sh
make -C ../cfabric cfabric libcfabric.dylib
make cfllm
make fetch-gpt-oss
./cfllm inspect etc/gptoss.toml
./cfllm etc/gptoss.toml
```

The native GPT-OSS profile selects Metal automatically. To specify the
backend and port and warm up first, run
`./cfllm --metal --warmup -p 9999 etc/gptoss.toml`.
The startup message confirms `Native GPT-OSS 20B on Metal`.

For a local pmai conversation, keep a single model server resident and
connect to the port selected above. For example, use
`pmai --provider cfllm --base-url http://127.0.0.1:9999/v1 --model gpt-oss:20b --effort low`.
Use `--effort off` to skip reasoning when appropriate. Running two large
models at once can put substantial pressure on unified memory even if
one server is idle.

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

The fetch target uses `jq` to find the model in `$OLLAMA_MODELS` (default
`~/.ollama/models`). It calls `ollama pull gpt-oss:20b` if missing. It links
the existing blob without copying it. Rerun after changing the tag.
Once linked, the [native profile](etc/gptoss.toml) maps the GGUF directly.
Ollama can be stopped. Keep the model in its store while the link is in use.

```sh
curl -sS http://127.0.0.1:8184/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gpt-oss:20b","messages":[{"role":"user","content":"What is 2+2?"}],"reasoning_effort":"low"}'
```

For a single prompt, use `./cfllm -n 256 run etc/gptoss.toml 'What is 2+2?'`.
Both paths default to greedy text generation with a 131072-token context.
Use `-c 8192` for a smaller KV cache. The full context uses about 3 GiB
of KV storage, with 128 rolling positions on sliding-window layers.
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
response. See the [coding benchmark](doc/parallelism.md#compare-coding-turns)
for a comparison with drafting disabled and with Ollama. Set
`CFLLM_GPT_SERIAL=1` before launch to disable batching, drafting and
completion replay for comparison.
The output budget includes reasoning. Only the final answer is displayed.
For HTTP requests without a token limit, explicit `low`, `medium` and
`high` reasoning levels allow up to 1,536 tokens. Other requests default
to 512. Both defaults fit within the remaining context. Set
`max_completion_tokens` or `max_tokens` to control latency. A small budget
can run out before the model produces any visible text.
The server uses one worker and supports chat completions with optional
SSE streaming. Set `temperature` from 0 to 2, `top_p` in (0, 1], `top_k`
from 0 to 512 (0 keeps all rows), and an optional nonnegative 31-bit
`seed` in chat requests. Sampling bypasses speculative decoding and
completion replay. Prompt KV reuse remains enabled.

Choose how much reasoning to request with `--effort low|medium|high`.
The model decides when to answer. For a hard ceiling, add
`--max-reasoning-tokens 128` to `run` or to the server command.
The HTTP fields `reasoning_effort` and `max_reasoning_tokens` override
the corresponding CLI defaults, which override the same keys in
`[gptoss]`. There is no separate reasoning cap by default.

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
In pmai, use `/set ui.thinking full` for a live preview. The `status` setting
shows only the activity indicator.

For automatic selection in pmai, use a build with CFLLM budget support.

```sh
pmai --no-tools --provider cfllm --base-url http://127.0.0.1:9999/v1 \
  --model gpt-oss:20b --effort auto --thinking-budget 128 'Why can two threads lose counter updates?'
```

The provider name enables `max_reasoning_tokens`. Omit the budget to let
the model finish reasoning within the total output limit. For a separate
selector use `--effort-model PROVIDER::MODEL` with a configured pmai
provider. A fixed `--effort low` avoids the selection request and keeps
the effort header stable across follow-ups.

Run `make profile-decode VOCAB=32768` to measure
how often the shortlist misses the full winner in five workloads. This
opt-in diagnostic defaults to 32,768 rows. It alternates both projections
at the same positions, feeds back the full winner, and records expert
reuse and activation sparsity. It measures single-token decoding after
the first prediction and excludes prompt time.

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

Use `make check-gpt-oss-cpu` for the CPU expert reference,
`make check-gpt-oss-metal` for projection timing and CPU/GPU comparisons,
`make check-gpt-oss-verify` for speculative rollback and KV reuse,
and `make check-gpt-oss` for native HTTP and streaming tests.

With upstream Chapel installed, `make check-chapel-reference` compares
CFabric and `chpl --fast` on drafting, verification and BF16 projections.
The test supplies a bit-preserving reference for the CFabric BF16 builtin.
On Apple silicon, `make inspect-chapel` writes ARM64 assembly, CUDA PTX
and Metal AIR to `build/asm/after`. Set `METAL` to select the Metal compiler.

Run `./tools/bench-gpt-oss.sh --only 8184` to check three integer
sequences and measure warm end-to-end throughput including prefill.
Use `./tools/bench-gpt-oss.sh --direct 8184` to measure CFLLM with
reasoning disabled. Keep these results separate from low reasoning.
Both modes reject completion replay and allow prompt reuse. Divide
total completion tokens by total seconds to compare rates. Compare
total seconds too, since reasoning length can differ between servers.
Run `./tools/bench-gpt-oss.sh` separately for the Ollama baseline.
Loading both models together can exhaust unified memory on an M1 Max.
Use `ollama stop gpt-oss:20b` to release Ollama's copy before native tests.

The optional `./cfllm etc/gptoss-ollama.toml` proxy listens on port 8185
and forwards to Ollama on port 11434. On machines with enough memory,
`./tools/bench-gpt-oss.sh 8184` compares the two servers directly.
The chat templates may produce different answers and reasoning lengths.

### Independent work on the Apple Neural Engine

On macOS 14.4+ with Xcode, use the optional worker for offline vector
projections, such as preparing retrieval features for later queries. It
runs in a separate process at background priority. Supply a compiled Core ML
neural network with one fixed-width FP32 vector input and one fixed-width
FP32 vector output. The worker checks that the compute plan prefers the
Neural Engine for every layer and disables GPU use.

```sh
make build/ane-project
xcrun coremlcompiler compile features.mlmodel build
build/ane-project build/features.mlmodelc < vectors.f32 > features.tmp && mv features.tmp features.f32
```

Files contain consecutive little-endian float32 rows without a header.
The worker reuses the loaded network and buffers, completes one row at a
time and flushes each result. A streaming caller should read each output
before sending the next row. Pass an optional minimum pause in microseconds
after the model path to reduce contention. If a row is incomplete or
non-finite, the worker fails and the output may contain earlier rows.
Validate precision before caching results. Keep this approximate computation
independent of target logits, KV and acceptance decisions.

With NumPy and coremltools installed, `python3.11 tools/bench-apple.py --worker`
checks a generated model. Use `python3.11 tools/bench-apple.py --overlap 8184`
to compare a running local GPT-OSS server with and without background work.
See [overlap measurements](doc/rules/XP.md#background-neural-engine-work).

## Choosing a device for TinyStories

```sh
make fetch-stories
./cfllm --cpu run etc/stories.toml hi
./cfllm --cuda run etc/stories.toml hi
./cfllm --hybrid -p 9000 etc/stories.toml
```

CPU is the default. The flags override `device = "cpu"`, `"cuda"` or
`"hybrid"` in `[local]`. CUDA uses device 0 with one stream per worker.
The hybrid server assigns one worker to CUDA and the rest to CPU, so it
needs at least two workers. Each worker handles a whole request.

CFabric embeds PTX in the executable. The build needs no CUDA toolkit or
NVIDIA link libraries. Selecting CUDA loads `libcuda.so.1` with `dlopen`
and the driver compiles the PTX. An unavailable device fails explicitly.
For a short one-off prompt CPU can be faster, especially with a cold GPU.

The GPU holds the FP32 weights and KV cache. Greedy generation runs in chunks
of up to eight tokens while the CPU emits the previous chunk. Sampling uses
the same CPU sampler on both paths. GPU reductions and hardware exponential
and reciprocal square root instructions can change rounding near a tie.
Use `make bench-stories` and `make bench-stories-cuda` to compare setup,
the first request and repeated requests on your machine.

## Sampling and timing

Edit the existing section of [etc/gguf.toml](etc/gguf.toml) or
[etc/stories.toml](etc/stories.toml) and restart the server. To use the same
defaults for a CLI prompt, run `./cfllm run etc/gguf.toml 'Once upon a time'`.

```toml
[sampling]
temperature = 0.8
top_k = 40
top_p = 0.95
# seed = 42
```

HTTP fields override the local profile for one request. Temperature ranges
from 0 to 2. Zero is the shipped greedy default and repeats the same answer.
Positive temperatures sample from the top K logits (0 keeps all 512), then
keep the smallest prefix reaching the selected probability mass
(`0 < top_p <= 1`). A fixed seed from 0 to 2147483647 makes sampling
repeatable. Without a seed each request starts with a fresh clock value.

Generated tokens per second go to stderr. Local elapsed time includes
prompt processing and excludes model loading. Forwarded requests include
upstream latency and require reported usage counts. For SSE, request
`"stream_options":{"include_usage":true}` if the provider supports it.
Use `-q` to suppress timing and startup output. Use `-p PORT` to override
the server profile's listening port.

## Model files

| Input | Native support |
|---|---|
| GGUF | Inspect v2/v3 metadata. Run the FP32 [stories260K fixture](https://huggingface.co/ggml-org/models/tree/main/tinyllamas) with embedded vocabulary and tied output. |
| SafeTensors | Inspect individual files. Run FP32 Stories with HF Llama names, split rotary pairs, tied output and adjacent `tok512.bin`. |
| Original TinyStories | `make fetch-stories` downloads the pinned checkpoint and tokenizer. Use `etc/stories.toml`. |
| Qwen4 NVFP4 | Generate text through all 40 layers on CPU or NVIDIA Thor. Verify greedy proposals from DFlash2 or the full target’s MTP layer. |

Paths inside profiles resolve relative to the TOML file. A leading `~/`
uses the current home directory. The package manifest stays at the root.

## Qwen4 index scoring on Apple silicon

Run `make` and use `./cfllm --metal -n 12 run etc/qwen4.toml 'Hello'`
or set `device = "metal"` under `[snapshot]` for the CLI or server.
This keeps the CPU decoder and offloads compressed key scoring from 65,536
tokens onward. Shorter scans stay on the CPU to avoid dispatch overhead.
Use `--cpu` to override the profile or run without Metal.

CFabric generates Metal source from the same Chapel `cf_qscore` used for
CPU and CUDA. The decoder writes pooled keys directly into shared Metal
buffers and selects the top 512 groups on the CPU. Floating-point reduction
order can change close rankings. Run `make check-qscore-metal` on a Mac
with GPU access to compare scores, selected rows and scan times through
1,048,576 tokens. No Python or MLX installation is required.

## Qwen4 on Thor

Use the existing weights and PCRE2 8-bit runtime. CFabric emits and embeds
PTX during the build. On CUDA the NVIDIA driver JITs it at startup.
This path requires coherent access to host page tables and was tested on
Jetson AGX Thor. Device initialization errors stop the request.

```sh
../cfabric/cfpkg build
./cfllm etc/qwen4-exuo.toml
```

Use `./cfllm etc/qwen4.toml` for the full checkpoint. Both profiles
serve on `127.0.0.1:9999` with CUDA, DFlash2 and a 65,536-row draft
budget. **Adaptive expert routing at 82% can change answers.** Pass
`--no-expert-mass` to use all eight experts. CLI options override TOML.
Use `-p PORT` to run a second server or `--cpu` for CPU inference.

Exuo enables `tensor_cores = true` under `[snapshot]`. CUDA packs 140
weight matrices once at model load, using an extra 1,760 MiB. Mixer up
projections and DeltaNet QKV and Z round their inputs to BF16 and
accumulate in FP32. **This can change answers.** Use `--no-tensor-cores`
to keep FP32 inputs or `--tensor-cores` to enable the same mode on the
full checkpoint. The full profile and profiles without the key default
to FP32 inputs. CPU and Metal ignore the TOML setting.

```sh
./cfllm -n 12 run etc/qwen4-exuo.toml 'The capital of France is'
./cfllm --cpu --no-dflash --no-expert-mass -p 8184 etc/qwen4.toml
```

Qwen4 workers share mapped weights, the CUDA context and packed tiles.
Each has its own CUDA stream, temporary buffers and template cache.
KV and recurrent state grow with the number of active sequences.
The `threads` setting under `[snapshot]` controls CPU lanes **per worker**
for parallel projections and expert evaluation. With CUDA,
`threads` controls CPU page preparation on first use of newly routed
experts. Warm routes skip the CPU worker pool. Set it to 1 to disable
parallel page preparation.

```sh
curl -sS -N http://127.0.0.1:9999/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"What is 2+2?"}],"max_tokens":12,"stream":true}'
```

`run` and `/v1/completions` take a raw continuation prompt. Chat accepts
text conversations with system, developer, user, assistant and tool roles.
The CLI and server print prefill, decode and total output tok/s on stderr.
See the [Thor benchmark and performance plan](doc/qwen4-thor.md) and
[ARM64 and CUDA disassembly with attention timings](doc/attention-cuda-thor.md).

### Chat with pmai

Start the server and run the client in another terminal.

```sh
./cfllm etc/qwen4-exuo.toml
pmai -q --base-url http://127.0.0.1:9999/v1 --model qwen4 --effort off 'What is 2+2? Answer with one digit.'
```

For interactive chat without project context or tools, run
`pmai -i --base-url http://127.0.0.1:9999/v1 --model qwen4 --effort off`.
Follow-up questions keep the chat history. Use `/new` to clear it.
Normal mode can send thousands of tokens of tool definitions and project
instructions before the first question. The target worker caches one
matching tool template of up to 8,192 tokens. It keeps user messages out
of this cache. DFlash2 reuses both models’ tool prefixes. MTP reuses its KV
rows and recomputes its last tile using the new request’s first uncached ID.

The chat endpoint supports function definitions with `tool_choice` set to
`auto` or `none`. CFLLM returns calls to the client for execution. Send the
assistant calls and subsequent tool results back with the next request.
Use `stream_options.include_usage` for a final SSE usage event. Chat defaults
to 512 output tokens and reasoning off. Set `max_tokens` for a longer answer.
Explicit reasoning levels are `none`, `off`, `low`, `high` and `xhigh`.

### Qwen4 context size

Both Qwen4 profiles default to 131,072 tokens. Set `context = 131072` in the
existing `[snapshot]` section. The `-c` or `--context` flag overrides that
value for either the server or a single `run`. Use a decimal token count up
to the checkpoint limit of 1,048,576.

```sh
./cfllm --context 1048576 etc/qwen4-exuo.toml
./cfllm -c 8192 -n 32 run etc/qwen4.toml 'The capital of France is'
```

The template, tool definitions and conversation all consume context. Oversize
prompts return HTTP 400. The separate `[server].max_body_bytes` limit applies
to the JSON request before tokenization and defaults to 16 MiB in these profiles.
The ten attention layers grow their FP32 key, value and index caches on demand.
They use about 5.2 GiB at 128K positions and 41.3 GiB at 1M, in addition to
weights and other state. Allow time for prefill even with sparse attention.
DFlash2 uses its own 2,048-token sliding window. MTP keeps one extra
attention layer, adding about 0.52 GiB of live KV and index storage at
128K or 4.13 GiB at 1M. The tokenizer and index tests cover both limits.
Full-length generation at those limits has yet to be verified.

```sh
./cfllm inspect etc/qwen4-exuo.toml
./cfllm inspect etc/qwen4.toml
```

The [Exuo profile](etc/qwen4-exuo.toml) reads the running container's
host files under `~/.cache/vllmqwen/qwen4-exuo/{target,draft}`. The
[full profile](etc/qwen4.toml) pins the two RadixArk snapshots from
`../../vllmqwen/run-qwen4-good.sh` in the Hugging Face cache. Exuo has its
own tokenizer and a smaller vocabulary. Set `token` to an ID from the
selected vocabulary. Inspection opens read-only mappings, validates index
membership, shapes and byte ranges, checks the tokenizer file is readable
and checks the draft projection shape. It leaves the running server alone.

The [decoder](src/models/qwen4.c) maps validated target shards and uses
the [local tokenizer](src/models/qtoken.c). CUDA handles BF16 projections,
the selected NVFP4 experts, attention, mixing and recurrent state updates.
The CPU handles tokenization, expert selection and sampling. On Thor,
CUDA scores compressed keys from position 2,052, preserving the ARM64
reduction order through 65,535 positions. Longer scans use the original
warp reduction. Each launch shares keys across up to eight queries.
The CPU selects the top 512 groups. See the [Thor timings](doc/thor-routing.md).
For the original target arithmetic and routing, use
`--no-tensor-cores --no-expert-mass`. Token choices can differ from vLLM.

For lower CPU use, set `cuda_blocking = true` under `[snapshot]` before
starting the CUDA server. By default the worker polls for GPU completion to
minimize latency. Blocking lets the worker sleep, which can reduce throughput.

### Greedy speculative decoding

Both profiles set `dflash = true` under `[snapshot]`. Pass `--no-dflash`
for target-only generation. The full checkpoint also supports its built-in
BF16 prediction layer. Use `--mtp` to switch to it, or replace
`dflash = true` with `mtp = true` in the full profile. Exuo has no MTP
layer. Enable just one method at a time. An explicit enable flag overrides
the other method in the profile. Both keys default to false when omitted.

```sh
./cfllm -n 32 run etc/qwen4-exuo.toml 'def fibonacci(n):'
./cfllm --mtp -n 32 run etc/qwen4.toml 'def fibonacci(n):'
./cfllm --mtp etc/qwen4.toml
```

CUDA normally checks four DFlash2 rows at a time. It can check the
entire seven-token draft plus its anchor in one pass. It chooses the
wider pass when estimated survival through four predictions reaches
30% with packed Tensor Core projections or 60% with FP32 inputs. Once
the draft cache is live, two or three remaining tokens can share one
verification pass. MTP uses two rows. CPU verification is serial.
The target decides every token. Sampled requests with multiple candidates
and short requests skip speculation. Packed DFlash2 switches to target-only
generation if a window of eight CUDA tiles commits at most 13 tokens.
With FP32 inputs DFlash2 checks every four tiles and stops at ten or fewer
tokens. MTP checks every four tiles and stops at five or fewer. These
counts include corrections and bonuses. The next request starts fresh.
Check the [paired timings and verification tests](doc/speculation-thor.md)
before choosing a mode for a workload.

Both shipped profiles set `expert_mass = 82` under `[snapshot]`. The
router keeps the shortest prefix of four, six or eight experts covering
at least 82% of the top-eight probability mass, then renormalizes their
weights. **This can change answers**, including with greedy decoding.
Use `--expert-mass P` to override the percentage (50 to 99) or
`--no-expert-mass` for the original eight-expert policy. A custom profile
without the key keeps all eight experts unless overridden.

## Tests

```sh
make check
make fetch-stories fetch-gguf
make check-local check-gguf check-safe
make check-stories-cuda  # requires a working NVIDIA driver and GPU
make check-qwen4 check-qwen4-inference  # requires both cached snapshots above
make check-qwen4-cuda  # numerical checks on Thor
make check-qwen4-verify  # forced rejections, with the Exuo snapshot on Thor
make check-qwen4-tiles  # packed Tensor Core projections, prefill and forced rejections
./tests/dflash.sh --cuda  # greedy text parity
make check-qwen4-mtp  # full snapshot, draft logits, greedy text and rejections on Thor
```

See the [implementation plan](doc/PLAN.md) and [documentation](doc/README.md).
