# Tests and benchmarks

Run from the repository root with [CFabric built](getting-started.md#build-cfllm)
in `../cfabric`. Start with `make check`. It builds CFLLM and exercises
kernels, routing, worker options, context limits, guided output and
speculative decoding without downloading model weights.

| Available resources | What to run |
|---|---|
| CPU and small fixtures | [TinyStories generation, HTTP and file formats](#tinystories) · [Chapel and numerical references](#chapel-and-numerical-references) |
| Cached model weights | [Gemma 4](#gemma-4-31b) · [GPT-OSS](#gpt-oss) · [Qwen3](#qwen3-8b) · [Qwen4](#qwen4) · [CUDA suite](#cuda-generation-across-local-models) |
| Running server | [Benchmark requests](#benchmark-generation) · [Tools and JSON](#tool-calls-and-json) · [Conversation latency](#measure-a-conversation) |

For a performance claim, [match the workload](PLAN.md#how-to-earn-a-performance-claim)
and [check what can change the answer](decisions.md#which-optimizations-change-the-answer).

## Benchmark generation

`./cfllm bench` starts a fresh process per local trial. To measure a
resident server, pass `-p PORT`. HTTP mode uses libcurl on loopback and
defaults to the first model in `/v1/models`. Start the servers separately
for the last two examples. The first example uses [TinyStories](#tinystories).

```sh
./cfllm bench -n 11 --repeat 3 etc/gguf.toml 'Once upon a time'
./cfllm bench --compare-draft --repeat 3 -n 40 --cuda --no-think sophon:4b
./cfllm bench -p 8181 --repeat 3 --cases tests/data/bench-gemma4.jsonl
./cfllm bench -p 19971 -p 19974 --raw -j 4 --warmup --cases tests/data/bench-qwen4.jsonl qwen4
```

`--compare-draft` alternates disabled and automatic drafting.
`--require-draft` also requires at least one measured proposal.
Use a deterministic profile. The command checks output hashes and
token counts for each case across rounds and modes, including warmup.
It excludes warmup from the JSON Lines report. Local hashes cover stdout.
Server hashes cover answer text or the function name and sorted arguments.

Each result includes wall time, token counts, throughput and a SHA-256 hash.
The final summaries report aggregate tokens per second and medians across
rounds. For multiple requests the latency and decode metrics use the mean
within each round. Decode speed excludes the first token and is zero if
the server provides no timing. Compare `wall_tok_s` in that case.

`--cases FILE` accepts up to 256 JSON Lines for HTTP benchmarks. Supply
a `prompt` string or a chat `request` object per line. The runner sets
the model, temperature zero and token limit.
An optional `limit` overrides `-n` for one case. `expect` requires an exact
answer. `prefix` requires the output to match the beginning of a reference
text and fill the token budget. Use `--raw` for completion prompts.
`-j` sets concurrent clients (1–64). Without a case file each client
sends the same prompt. Repeat `-p` to compare up to eight servers in
alternating order. See [Gemma chat](../tests/data/bench-gemma4.jsonl)
and [Qwen4 completions](../tests/data/bench-qwen4.jsonl) for case files.

## CUDA generation across local models

On Thor, run the following check with the three TinyStories fixtures,
both Qwen4 profiles, the linked GPT-OSS 20B weights and the two paths
below. Set `QWEN3_DIR` to the NVFP4 snapshot and `GEMMA4` to the 31B GGUF.

```sh
make cfllm
./tests/cuda-models.sh "$QWEN3_DIR" "$GEMMA4"
```

The script loads one model at a time, verifies the CUDA startup message
and checks the generated text. It runs offline. An optional third argument
selects another local GPT-OSS 20B GGUF or profile.

## TinyStories

Check offline generation and HTTP, then compare GGUF and SafeTensors
output against the original checkpoint.

```sh
make fetch-stories fetch-gguf
make check-local check-gguf check-safe
```

With a working NVIDIA driver and GPU, run `make check-stories-cuda`
to test CUDA and hybrid serving. Use `make bench-stories` and
`make bench-stories-cuda` to compare startup and repeated requests.

## Gemma 4 31B

`make check` exercises downloads against a local HTTP server and checks
the CPU math on synthetic rows. For the [18.32 GB instruction checkpoint](getting-started.md#gemma-4-31b),
compare fixed prompt tokens and run a complete offline generation.

```sh
model=$(./cfllm pull gemma4:31b)
make check-gemma4-load GEMMA4="$model"
make check-gemma4-chat GEMMA4="$model"
./tests/gemma4.sh "$model"
```

With an NVIDIA GPU, `make check-gemma4-cuda` compares the embedded CUDA
kernels with CPU reference rows without downloading any weights. It checks
both K formats, all 32 tile lengths, local and global KV heads and the last
context position. Run `./tests/gemma4.sh "$model" --cuda` for the offline
prompt and stop-token check with the same checkpoint.
With `gemma4:31b` cached, `python3 tests/gemma4-server.py` tests CUDA warmup,
model discovery, chat history, streaming and request validation on a
temporary loopback port.

Run `python3 tests/gemma4-tools.py` for the CUDA [tool calling example](api.md#gemma-4-tool-calls).
It checks the CLI and HTTP call, supplies a fixed weather result and checks
Gemma's reply. It also checks named tool selection, streaming and truncated
calls. Pass `cli` or `server` to test just one interface.

## GPT-OSS

[Link the GPT-OSS weights](gpt-oss.md#build-and-link-the-model) first.

Use `make check-gpt-oss-cpu` for the CPU expert reference,
`make check-gpt-oss-metal` for projection timing and CPU/GPU comparisons,
`make check-gpt-oss-verify` for speculative rollback and KV reuse,
and `make check-gpt-oss` for native HTTP and streaming tests.

## Qwen3-8B

Set `QWEN3` to the local two-shard ModelOpt NVFP4 directory used for
[Qwen3 training](tune.md#tune-qwen3-query-and-value-projections).

```sh
make check-qwen3 check-qwen3-tune QWEN3_DIR="$QWEN3"
make check-qwen3-grad check-qwen3-lora QWEN3_DIR="$QWEN3"
```

The first command checks decoding and output-head training. The second
compares Q/V gradients with central differences, checks the loss against
split-prompt inference and verifies that resumed training produces the
same checkpoint bytes as an uninterrupted run. Both use local weights.

## Qwen4

For the CPU and HTTP tests, prepare [both cached checkpoints](qwen4.md#check-the-model-files).

```sh
make check-qwen4 check-qwen4-inference
```

Run these CUDA checks on Thor.

```sh
make check-qwen4-cuda  # numerical checks on Thor
make check-qwen4-verify  # forced rejections, with the Exuo snapshot on Thor
make check-qwen4-tiles  # packed Tensor Core projections, prefill and forced rejections
python3 tests/qwen4-chat.py  # Exuo chat reuse with and without DFlash2
./tests/dflash.sh --cuda  # greedy text parity
python3 tests/sample-draft.py --dflash etc/qwen4-exuo.toml  # seeded CUDA parity
make check-qwen4-mtp  # full snapshot, draft logits, greedy text and rejections on Thor
```

On Apple silicon use `make check-qscore-metal` for
[Metal index scoring](qwen4.md#index-scoring-on-apple-silicon).

## Tool calls and JSON

With a [local server](serving.md#local-profiles) running, pass its port
and model ID to `tests/guided.py`. It checks the [chat protocol](api.md#tool-calls)
without executing a tool.

```sh
python3 tests/guided.py 8184 gpt-oss:20b
```

## Chapel and numerical references

With upstream Chapel installed, `make check-chapel-reference` compares
CFabric and `chpl --fast` on drafting, verification and BF16 projections.
The test supplies a bit-preserving reference for the CFabric BF16 builtin.
On Apple silicon, `make inspect-chapel` writes ARM64 assembly, CUDA PTX
and Metal AIR to `build/asm/after`. Set `METAL` to select the Metal compiler.

```sh
# Compile and check a Chapel ReLU in the sibling CFabric checkout.
../cfabric/cfabric --parallel=4 --explain-parallel ../cfabric/examples/chapel/relu.chpl

# Compare Chapel, C and Fab projections on Linux ARM64.
./cfab/bench/run.sh

# Check attention and packed arithmetic independently of the product build.
python3 cfab/tests/reference.py -v
```

See the [CPU measurements](cfab/bench/README.md#shared-vector-lowering-on-thor)
for the benchmark setup and before-and-after timings. The Python checks are a
mathematical reference. They do not execute the model examples.

## Measure a conversation

Compare [prompt and decode time](api.md#usage-and-timing) with the time
the client waits for a visible answer.

To test a resident Qwen4 Exuo server, run `./cfllm etc/qwen4-exuo.toml`
and use a second terminal. The default profile listens on port 9999.
The other commands below start their own temporary servers with local
weights and check streamed repeats, extensions and edits against fresh
generation.

```sh
python3 tools/bench-pmai.py 9999 --provider cfllm --model qwen4 --effort none --pause 0
WORKERS=4 sh tests/dflash-cache.sh
WORKERS=4 sh tests/dflash-cache.sh etc/qwen4.toml --mtp
python3 tests/prompt-reuse.py etc/gpu/qwen3.toml
python3 tests/prompt-reuse.py etc/gpu/gptoss.toml
python3 tests/prompt-reuse.py etc/gpu/gemma4.toml
python3 tests/prompt-reuse.py --cuda -j 4 -c 128 /path/to/CoPaw-Flash.gguf
```

See the [four-worker pmai run](rules/XP.md#measure-cache-hits-across-new-connections)
for a comparison of input work and time to first token.

With pmai installed, run a three-turn chat through any local OpenAI-compatible
server. These examples assume GPT-OSS on port 9999.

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
decode timings. See the [three-turn measurements](rules/XP.md#measure-resumed-chat-in-the-client).

With `--effort auto`, pmai can reuse a previous decision or ask a model to
choose the level. Add `--effort-model local` to estimate effort without
calling a selector. The script keeps the usual columns for the answer
and reports `selector_calls`, selector input, cached and output tokens
separately. Compare `turn_s` for the whole CLI invocation, including any
decision. A zero thinking budget disables the selector.

Use `--suite coding` for [twelve related C and Chapel questions](rules/XP.md#time-a-twelve-turn-coding-conversation).
The script records the size and checksum of each reply and fails on an
empty answer.

For a controlled comparison, reserve the GPU for the benchmark server with
`CFLLM_METAL_BENCH=1 ./cfllm --metal --warmup -p 9999 etc/gptoss.toml`.
Metal tests and profiles use the same per-user advisory lock. Regular
GPT-OSS servers can share the GPU with each other. While a benchmark holds
the lock, another GPT-OSS Metal process exits before opening its weights.
Other programs such as Ollama do not check this lock, so unload their
weights before timing.

## Benchmark GPT-OSS

For a quick answer check on a running server, use
`python3 tools/bench-gpt-decode.py --check cfllm` on port 8184 or
`--check ollama` on 11434. Set `--port` for a custom port.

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

On machines with enough memory, `./tools/bench-gpt-oss.sh 8184` compares
the two servers directly. The chat templates may produce different answers
and reasoning lengths. You can also [forward requests to Ollama](serving.md#forward-requests)
through port 8185.

### Profile Metal and vocabulary scoring

Set `CFLLM_METAL_TRACE=1` on the server to log per-command times and
system-wide memory counters. The queue interval includes the time spent
in commit. The gap between batches can include user idle time. Use
`CFLLM_GPT_NO_DRAFT=1` to test serial decoding with the same prompt
batching and history reuse. Leave tracing off for throughput measurements.

Run `make profile-decode VOCAB=32768` to measure
how often the shortlist misses the full winner in five workloads. This
opt-in diagnostic defaults to 32,768 rows. It alternates both projections
at the same positions, feeds back the full winner, and records expert
reuse and activation sparsity. It measures single-token decoding after
the first prediction and excludes prompt time.

## Independent work on the Apple Neural Engine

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
See [overlap measurements](rules/XP.md#background-neural-engine-work).
