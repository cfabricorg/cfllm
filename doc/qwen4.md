# Qwen4 on CPU, Radeon, Apple silicon and NVIDIA Jetson AGX Thor

## Run a local Qwen4 GGUF

For `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M`, point CFLLM at the first
shard in the existing Splash or Hugging Face snapshot. Keep both original
filenames together. Use the named snapshot links if the cache stores the
underlying files as hash-named blobs.

```sh
model=/path/to/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
./cfllm inspect "$model"
./cfllm -c 4096 -n 64 chat "$model" 'What is the capital of France?'
./cfllm -c 4096 -n 32 run "$model" 'The capital of France is'
```

The `qwen4exp` text loader checks both tensor directories and reads the
embedded BPE vocabulary and merges. It requires the PCRE2 8-bit runtime.
The CPU decoder maps the packed projections, routed experts and n-gram
table read-only. No conversion or duplicate checkpoint is needed. Apple
silicon uses NEON for Q3_K, Q4_K, Q5_K and Q8_0 CPU decode. GGUF generation
does not use CUDA, MTP or DFlash2.

For the single-file Q3_K_M checkpoint (28.6 GB), use the same commands
with `Qwen4-35B-A3B-Cyber-Q3_K_M.gguf` from
[`sergiogmn/Qwen4-35B-A3B-Cyber-GGUF`](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF).
On Apple silicon, `make mlx` builds the optional `--mlx` backend for
packed projections and routed experts.

### Radeon HIP for Q3_K_M

On Linux with ROCm and hipcc, set `HIP_ARCH` to the GPU architecture
reported by `rocminfo`. This example uses the RX 6800.

```sh
make -j4 check-q4-hip HIP_ARCH=gfx1030
model=/path/to/Qwen4-35B-A3B-Cyber-Q3_K_M.gguf
./cfllm --hip -c 4096 -n 64 chat "$model" 'What is the capital of France?'
```

The test builds the plugin and compares GPU projections and routed experts
with CPU results. `make check-q4-wave` simulates the kernels without ROCm.
With the plugin installed, `--auto` can also select HIP.

Rebuild the plugin with `make hip-plugin` when upgrading to the v2 HIP
interface. CFLLM reserves 1 GiB of VRAM plus worker buffers, budgets for
dense projections, then assigns whole Q3_K or IQ4_XS expert layers
(330 MiB or 408 MiB each). The Cyber checkpoint needs about 15.4 GiB
for all projected weights. Weights upload on first use.

If only some layers fit, CFLLM can cache individual experts from the
remaining layers. Set `CFLLM_HIP_EXPERT_CACHE_MIB` to change the default
512 MiB cache or set it to 0 to disable it. The startup count includes
layers served through this cache. The CPU handles any remaining experts,
sparse embedding lookups, routing, full attention and filtered vocabulary
pages. HIP keeps the DeltaNet recurrent state on the GPU.

### MLX Metal on Apple silicon

Install the MLX headers, library and Metal kernels from the repository
root. Inference runs without Python.

```sh
python3.12 -m pip install --only-binary=:all: --target build/mlx mlx==0.33.0
make -j4 mlx
make check-q4-mlx
./cfllm --mlx -c 4096 -n 64 chat "$model" 'What is the capital of France?'
CFLLM_Q4_MLX_PROFILE=1 ./cfllm --mlx -c 4096 -n 128 run "$model" 'Write a Python function that merges two sorted lists.'
```

For an offline Mac, copy the matching `build/mlx/mlx` directory including
`lib/mlx.metallib` before building. With an existing installation use
`make mlx MLX_ROOT=/path/to/mlx` pointing to the directory containing
`include/mlx` and `lib/libmlx.dylib`.

`--mlx` requires the plugin. For Qwen4 GGUF, `--metal` uses that plugin
when built and otherwise accelerates long-context index scoring only.
MLX reads packed weights from the mappings. It compiles each layer and
tile size on first use, then runs the attention output projection, both
residual updates, shared and routed experts and the next attention inputs
in one graph. Consecutive DeltaNet layers keep their convolution history
and recurrent matrices on the GPU. Prefix snapshots share these buffers
until a request advances. The CPU handles sparse embedding lookups and short attention
scans. MLX handles dense and indexed attention when the tile size times
the prefix length including the tile reaches 512. Chained single-token
decode switches at 256 positions because it skips the readback. The decoder writes
directly to the shared key and value buffers. When block chaining is
enabled, the output projection consumes attention on the GPU without a
host copy or intervening synchronization. The unrestricted vocabulary head runs with the last layer.
Explicit vocabulary pages use the CPU head. Expert policies that require
host routing keep the recurrent updates on the CPU.

Chained attention keeps the four residual streams and injection gates
on Metal while the host prepares queries, keys and sparse selection.
Block and attention graphs stay compiled for the life of the process.
With unrestricted greedy decoding the GPU returns the best score and ID
in each group of 512 vocabulary rows. The host checks these winners in
order. A bad score anywhere in a group invalidates that group. Use
`CFLLM_Q4_MLX_CPU_HEAD=1` to compare with a full logit readback and CPU
selection. Sampling that needs the distribution still gets all logits.

#### Verify prompt lookup and reuse

For repetitive greedy workloads, try `CFLLM_Q4_MLX_LOOKUP=1`. This
experimental mode proposes continuations from earlier tokens and verifies
up to eight rows on the GGUF target. It needs the chained recurrent path
and unrestricted vocabulary. It shares the committed DeltaNet arrays
until verification completes. On a rejection it restores those arrays
and the embedding history and reruns the accepted input rows without
the output head. Poor matches can cost more than serial generation.
Compare the same checkpoint and prompt before enabling this in a server.

```sh
CFLLM_Q4_MLX_LOOKUP=1 ./cfllm bench --mlx --compare-draft --repeat 3 -c 4096 -n 128 "$model" 'Repeat this sequence exactly ten times: red green blue yellow black white.'
```

The benchmark alternates ordinary and speculative runs and rejects
changed output. Check proposed and accepted counts. Use `--require-draft`
to fail when no proposals were tested. A different floating-point
reduction order can change a close greedy decision.

For repeated requests, keep one server running. The optional raw prefix
cache reuses the worker's conversation checkpoint for prompts longer
than 128 tokens. It matches token IDs exactly, keeps at most 8192 prompt
tokens in memory, and reruns the last prompt tile. Only enable this for
clients allowed to share a cache. Extending an MLX conversation takes
ownership of the earlier checkpoint to avoid a second KV copy. An
interrupted extension can lose the old cache entry.

```sh
CFLLM_Q4_MLX_CACHE_RAW=1 ./cfllm --mlx --warmup -j 1 -p 8187 -c 4096 "$model"
```

#### Compare local servers

For comparable raw completion endpoints, give each server the same
model alias, weights, quantization, context and token limit. Disable
prefix reuse on both for uncached comparisons. If a server uses a
converted model, report the conversion separately. Run one server at a
time if both models cannot stay resident in unified memory.

```sh
./cfllm bench --warmup --raw --cases tests/data/bench-qwen4.jsonl --repeat 3 -j 1 -n 128 -p 8187 -p 8188 qwen4
```

This checks generated text and token counts across both ports. Run once
per port with its own model name if the servers need different aliases.
Compare wall time and overall output rate when an endpoint omits decode
timings. Record cold startup separately from warm requests.

Compare decode separately from prefill. The optional profile counts
synchronous MLX evaluations, input rows and elapsed time by stage,
including first-use compilation and page faults. Use `--cpu` for a
reference run. Floating point reduction order can change close rankings.

#### Tune on each Mac

Run the optional attention sweep with the GPU otherwise idle. It checks
nine Metal configurations against CPU results and measures dense and sparse
attention at lengths 512, 2048 and 4096. The two numbers in each setting
are query heads per SIMD group and positions per partial reduction. The
default for both stages is `2x32`. The tuner keeps it unless the median
of three rounds improves by at least 5%. Each round uses the geometric
mean of the three latency medians. Recheck end-to-end throughput with
your own checkpoint before keeping the recommendations.

```sh
make -j4 mlx build/q4-mlx-test
python3 tools/tune-q4-mlx.py >build/q4-mlx.local && . ./build/q4-mlx.local
make check-q4-mlx
```

Source the file in the same shell before starting CFLLM. Rerun the sweep
on different hardware. Unset `CFLLM_Q4_MLX_DECODE` and
`CFLLM_Q4_MLX_PREFILL` to restore defaults.

To tune single-token decode on a different Mac, run
`CFLLM_Q4_MLX_BENCH=1 make check-q4-mlx`. The `attention + MLX block`
rows compare CPU attention followed by an MLX block with chained Metal
attention at lengths 32 through 512. The 2048 row compares two Metal paths.
Use the first length where chaining consistently wins across runs as a
candidate for `CFLLM_Q4_MLX_CHAIN_AT` (default 256). Confirm with a real
checkpoint on that Mac. For example, compare the default with an earlier
switch using the same prompt and context.

```sh
./cfllm bench --mlx -c 4096 -n 256 --repeat 3 "$model" 'Write a sorting tutorial.'
CFLLM_Q4_MLX_CHAIN_AT=128 ./cfllm bench --mlx -c 4096 -n 256 --repeat 3 "$model" 'Write a sorting tutorial.'
```

Set `CFLLM_Q4_MLX_CPU_DELTA=1` to compare CPU recurrent updates with the
same checkpoint. Use `CFLLM_Q4_MLX_SPLIT=1` to separate MLX evaluations
at projection boundaries. For a smaller test, run `CFLLM_Q4_MLX_BENCH=1 make check-q4-mlx`.
It compares MLX attention against the CPU implementation on matching
queries and caches, including the dense-to-sparse boundary. The timing
includes the MLX dispatch and result copy, with keys and values resident.
It alternates the two block paths with synthetic weights and reports median
microseconds per block over 51 trials. This excludes the CPU attention
step and vocabulary projection. The same test times 4096 by 4096 Q3_K,
Q6_K, IQ4_XS and Q8_0 projections at one, four and eight tokens after
five warmups. The eight-expert fixture uses IQ4_XS gates and up projections
with Q5_K down projections. For IQ4_XS and IQ4_NL each lane decodes
four packed bytes into two groups of four weights with one scale.
Each Metal SIMD group decodes 256 weights at a time. Q6_K shares
a four-byte load between two groups of four weights, 64 columns apart.
Q3_K shares sign bits across the two 128-column halves. A single dense
four-token Q3_K tile keeps the faster scalar loop.

## SafeTensors profiles

Choose a profile for `qwen4` on `http://127.0.0.1:9999/v1`. All three
start on CUDA and allow a 131,072-token context. Use `--cpu` for CPU
inference. Apple silicon can [score the index on Metal](#index-scoring-on-apple-silicon).

| Profile | Workers | Warmup | DFlash2 row budget | Expert routing | Projection inputs |
|---|---:|---|---:|---|---|
| [Exuo](../etc/qwen4-exuo.toml) | 4 | On | 32,768 | 82% mass | BF16 Tensor Cores |
| [Full](../etc/qwen4.toml) | 4 | On | 32,768 | 82% mass | FP32 |
| [Full GPU reference](../etc/gpu/qwen4.toml) | 1 | Off | Disabled | All eight | FP32 |

[Draft budgets](#limit-dflash2-proposals) affect proposals. The target
still scores its full vocabulary. **Adaptive routing and BF16 inputs can
change answers.** Use `--no-expert-mass --no-tensor-cores` for all eight
experts and FP32 inputs. See [routing and precision](#expert-routing-and-precision).

## Check the model files

[Build CFLLM](getting-started.md#build-cfllm) and install the PCRE2 8-bit
runtime. The profiles expect existing weights. Inspect the profile for
your checkpoint from the repository root.

```sh
./cfllm inspect etc/qwen4-exuo.toml
./cfllm inspect etc/qwen4.toml
```

The [Exuo profile](../etc/qwen4-exuo.toml) reads the running container's
host files under `~/.cache/vllmqwen/qwen4-exuo/{target,draft}`. The
[full profile](../etc/qwen4.toml) pins the two RadixArk snapshots from
`../../vllmqwen/run-qwen4-good.sh` in the Hugging Face cache. Exuo has its
own tokenizer and a smaller vocabulary. Set `token` to an ID from the
selected vocabulary. Inspection opens read-only mappings, validates index
membership, shapes and byte ranges, checks the tokenizer file is readable
and checks the draft projection shape. It leaves the running server alone.

## Start the server

For Exuo on Thor, run the following command.

```sh
./cfllm etc/qwen4-exuo.toml
```

For the full checkpoint, run `./cfllm etc/qwen4.toml` instead.
Send a request from another terminal.

```sh
curl -sS -N http://127.0.0.1:9999/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"What is 2+2?"}],"max_tokens":12,"stream":true}'
```

`run` and `/v1/completions` take a raw continuation prompt. Chat accepts
text conversations with system, developer, user, assistant and tool roles.
The CLI and server print prefill, decode and total output tok/s on stderr.

Chat defaults to 512 output tokens and reasoning off. Set `max_tokens` for
a longer answer. Explicit `reasoning_effort` levels are `none`, `off`, `low`,
`high` and `xhigh`. For [tool calls](api.md#tool-calls), send the assistant
calls and subsequent tool results back with the next request.
Use `stream_options.include_usage` for a final SSE usage event.

## Run a single prompt or switch to CPU

The first command runs a single prompt with Exuo. The second serves the
full model on CPU with all eight experts and no draft model. CLI settings
override TOML. Use `-p PORT` to run a second server on a different port.

```sh
./cfllm -n 12 run etc/qwen4-exuo.toml 'The capital of France is'
./cfllm --cpu --no-dflash --no-expert-mass -p 8184 etc/qwen4.toml
```

## Measure inference speed

Keep the model loaded for multiple prompts with `./cfllm --auto chat etc/qwen4-exuo.toml`
or start the API with `./cfllm serve qwen4 --auto`. With `--auto`, native
CUDA servers warm the expert weights before listening. Terminal runs
load experts on demand. CFLLM uses a compatible DFlash2 checkpoint
on native CUDA for eligible greedy generation and skips loading it
for short or sampled single prompts. Explicit overrides still apply.

To include the cost of starting and stopping the process, run

```sh
./cfllm bench --auto -n 16 etc/qwen4-exuo.toml 'The capital of France is'
```

`wall_tok_s` includes the whole process. `load_s` measures model setup
before prompt processing. `decode_tok_s` measures generation after the
first token. The [roughly 140 tok/s Thor result](rules/XP.md#compare-the-startup-thread-with-a-serving-thread-on-the-same-core)
measured decode for 48 greedy tokens after `def fibonacci(n):`, with
eight warmup requests. Draft acceptance varies by prompt. Sampling
can disable speculation, and other GPU jobs can slow decode.

## Chat with pmai

With the server running, open a second terminal.

```sh
pmai -q --base-url http://127.0.0.1:9999/v1 --model qwen4 --tool-agent - --effort off 'What is 2+2? Answer with one digit.'
```

For project work with tools, let Qwen4 read files and answer in the same
chat. If pmai also assigns Qwen4 to tool selection, the selector can read
a long tool result, then hand the result to the main model for another
pass with different instructions. `--tool-agent -` skips that separate
pass for this invocation. It leaves the main agent's tools available.

```sh
pmai --base-url http://127.0.0.1:9999/v1 --model qwen4 --tool-agent -
```

In the pmai REPL, `/model` shows the assignments. `/model -tool -` clears
the tool assignment in the active configuration. Keep a separate assignment
if you want a specialist to choose tools.

For interactive chat without project context or tools, run
`pmai -i --base-url http://127.0.0.1:9999/v1 --model qwen4 --effort off`.
Follow-up questions keep the chat history. Use `/new` to clear it.
Normal mode can send thousands of tokens of tool definitions and project
instructions before the first question. The target worker caches one
matching tool template of up to 8,192 tokens. Without tools, the same
slot can cache the leading system and developer messages across different
questions. This checkpoint normally starts at 128 tokens. CUDA HTTP chat
can also use an idle slot for a header of at least 16 tokens, through the
first user role marker. It excludes user text and keeps long instructions
across unrelated short questions.
DFlash2 reuses both models’ prefixes. MTP reuses its KV
rows and recomputes its last tile using the new request’s first uncached ID.

CUDA terminal and HTTP chat can also carry the committed Qwen4 and
DFlash2 state from one answer to the next turn, up to 8,192 tokens.
Each worker checks every cached token against the new prompt. If the
assistant text tokenizes differently, it falls back to a prompt checkpoint.
On an exact match, CUDA reuses the complete prompt, including its last
partial tile. Each checkpoint stores an extra 8 KiB for the final 2,048
FP32 values. The output head scores them with the current vocabulary and
the sampler starts with the current seed. Usage can show zero fresh
prompt tokens. MTP still replays the partial tile.

Each CUDA HTTP worker keeps up to three prompts on this path. It can
hold two short questions alongside a long document, or two long prompts
and a short question. The boundary is 128 tokens. When a size class
already occupies two slots, a new prompt replaces the least recently
used one of that size. The worker checks for the longest matching prompt
before trying the shared header. Changing an earlier token still
requires processing the following text again.

User prompts and replies are private to each worker. A request handled
by another worker can miss. With [warmup](#workers-and-warmup), packed
CUDA DFlash2 workers share a read-only checkpoint of the default chat
header. It never contains user text. Each additional 8,192-token
checkpoint costs about 415 MiB with DFlash2, including KV, recurrent
state and the draft window.
A CUDA worker can also reuse one idle decoder allocation. It keeps at
most 2,048 rows per target KV layer (82.5 MiB total) and one DFlash2
workspace. Larger KV allocations are released. No previous positions
are accessible when a fresh sequence starts.
The [Thor measurements](qwen4-thor.md#pmai-readme-latency) separate
the effect of fewer pmai calls from faster prompt processing.

## Context size

Set `context` under `[snapshot]` or pass `-c` or `--context` for one
launch. Use a decimal token count up to the checkpoint limit of 1,048,576.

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

## Workers and warmup

Qwen4 workers share mapped weights, the CUDA context and packed tiles.
Each has its own CUDA stream, temporary buffers and template cache.
KV and recurrent state grow with the number of active sequences.
The `threads` setting under `[snapshot]` controls CPU lanes **per worker**
for parallel projections and expert evaluation. With CUDA,
`threads` controls CPU page preparation on first use of newly routed
experts. Each decoder starts its CPU helpers on first parallel work.
Warm routes skip the CPU pool. Set `threads = 1` for one reader.

On ARM64 CUDA, the standard Exuo Tensor Core profile processes 9 to 96
prompt tokens together. Each block ends at a checkpoint, the prompt
end or the 96-token limit. The final block also predicts the first
output token. A 45-token prompt with no intermediate checkpoint takes
one pass through the layers. A 25-token suffix after 89 cached tokens
also takes one pass. Shorter suffixes of up to eight tokens use the
ordinary tile path. Verification and MTP keep the eight-row limit.
Precision and expert selection stay as configured.

Only the packed QKV and Z projection pads its input to a multiple of
eight. The convolution, recurrent update, attention, expert routing
and draft cache see only live rows.

The residual mixers, attention projections and shared expert process
the whole block. Each attention warp reuses a key and value across
four query heads. The scan still runs in eight-row tiles, with a separate
causal limit per query. Contiguous DFlash2 cache writes also use the
whole block. A ring wrap falls back to eight-row appends.

Each participating worker allocates 9.28 MiB of host workspace on first
use. Compared with the 24-row version, this adds 6.77 MiB of host memory
and 1.125 MiB of CUDA scratch per worker. The feature buffer grows by
2.8125 MiB per DFlash2 state. Batching the projections reuses that
workspace and adds 22,880 bytes per thread for cached rotary angles
and positions. See the [Thor replay](qwen4-thor.md#sharing-attention-and-batching-prompt-projections).

The four-worker profiles enable [warmup](serving.md#warm-up-a-local-server).
On CUDA, the calling thread reads the target's routed experts with one temporary
helper when `threads` exceeds one. The helper exits before the server
starts listening. This reads about 16 GiB on Exuo. The workers share the same
read-only mappings. Sparse embedding tables and the MTP expert banks
still load on demand. On CUDA, each block asks the OS to read the sixteen
128-byte sparse embedding rows per token before layer zero. Layer one
reads them in order using the committed token history.

With packed projections and DFlash2, warmup also runs the default chat
header through the target and exercises the draft and verifier. On Exuo
the first plain chat can report 16 cached tokens. A worker checks every
ID before copying this checkpoint. The first copies can claim three
preallocated states and a verifier buffer once across the whole server,
independent of which thread receives the connections. Each recurrent
buffer occupies about 63 MiB. Use `--no-warmup` for lazy startup.

The Exuo profile sets `cuda_blocking = "auto"` under `[snapshot]`.
On Linux each CUDA worker polls for GPU completion while it has a CPU
core available. If the worker gets less than 75% of a core for two
consecutive intervals of 32 waits, it sleeps during GPU waits for the
next half second, then retries polling. Drivers without per-stream wait
control keep polling. Use `true` for consistently low CPU use or `false`
to always poll. Profiles that omit the key default to polling.

## Expert routing and precision

See [Prune routed experts](expert-pruning.md) to measure which experts your
workload uses and export a smaller NVFP4 target.

With `expert_mass = 82` under `[snapshot]`, the router keeps the
shortest prefix of four, six or eight experts covering
at least 82% of the top-eight probability mass, then renormalizes their
weights. **This can change answers**, including with greedy decoding.
Use `--expert-mass P` to override the percentage (50 to 99) or
`--no-expert-mass` for the original eight-expert policy. A custom profile
without the key keeps all eight experts unless overridden.

On Thor, CFLLM automatically selects native FP4 weight and FP8 scale
conversion for grouped experts. Build with CFabric `550fb5132` or later
to also stream packed BF16 weights in four- and eight-row projections.
Older headers select ordinary loads. The portable expert kernels remain
available when the compiler lacks the conversion, the GPU is outside
compute capability 11.0 or the driver rejects PTX 9.0. Both paths use
the same FP32 dot products. The build needs no CUDA toolkit or NVIDIA
link libraries.

Exuo enables `tensor_cores = true` under `[snapshot]`. CUDA packs 140
weight matrices once at model load, using an extra 1,760 MiB. Mixer up
projections and DeltaNet QKV and Z round their inputs to BF16 and
accumulate in FP32. **This can change answers.** Use `--no-tensor-cores`
to keep FP32 inputs or `--tensor-cores` to enable the same mode on the
full checkpoint. The full profile and profiles without the key default
to FP32 inputs. CPU and Metal ignore the TOML setting.

With packed CUDA weights, `run` and servers started with `-j 1` compute
DeltaNet QKV and Z together. Servers configured for multiple workers
use separate launches, which gave higher
[four-client throughput on Thor](rules/XP.md#measure-packed-projections-at-serving-concurrency).
Both layouts use the same arithmetic and weight allocation.

## Speculative decoding

The four-worker profiles set `dflash = true` under `[snapshot]`. Pass
`--no-dflash` to disable the draft model. The full checkpoint also has
a built-in BF16 prediction layer. Use `--mtp` to switch to it, or replace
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
30% with packed Tensor Core projections or 60% with FP32 inputs. When
a short pass matches every prediction, the packed path uses the latest
target features to propose a fresh continuation. FP32 keeps the remaining
guesses. Once the draft cache is live, two or three remaining tokens
can share one verification pass. MTP uses two rows. CPU verification
is serial.

CUDA DFlash2 also accelerates ordinary sampling with a nonzero temperature.
The draft proposes greedy tokens. Only the target draws random numbers,
one per live row, stopping at the first mismatch or end token. It commits
the matching prefix and the correction or bonus, including the draft
features needed for the next block. This preserves seeded target sampling.

Guided requests skip DFlash2. CPU DFlash2 and MTP require greedy decoding.
Without an active draft, CUDA can [verify prompt matches](gpu.md#automatic-speculative-decoding)
when at least two more positions fit. Explicit `--no-dflash` or `--no-mtp` suppresses lookup
unless [learning or seed examples](tune.md#learn-from-completed-server-replies)
are enabled. Set `CFLLM_NO_DRAFT=1` to disable all speculation for a
target-only comparison.

DFlash2 can skip its five-layer draft for a long repeated continuation
already present in this request. On an immediate retry of an identical
chat prompt, it can also propose up to 1,024 committed IDs from the
worker's last retained turn. Each worker also keeps proposals for the
32 most recently used eligible prompts, independently of the three
full decoder checkpoints. This takes at most 1.3 MiB per worker.
Each entry holds the exact prompt IDs, a greedy draft and one seeded
draft of up to 1,024 IDs each. A shorter retry preserves the longer
draft if the committed prefix agrees.

When the full checkpoint is gone, the server processes the prompt
again. Proposal IDs never count as cached prompt tokens. Each block
requires an exact match through the latest emitted token. The CUDA
verifier checks every token and samples the target with the new
request's settings. After a mismatch, DFlash2 resumes with the
committed target features.

With packed CUDA projections, retries can verify 16 to 32 rows together.
Sampled retries require the same seed, temperature, top-k and top-p
for a large pass. The target runs the same causal layers as a prompt block,
then scores up to eight rows at a time. Each trial writes new KV rows
after the committed prefix and keeps separate recurrent state. A
mismatch discards the entire trial, restores the random stream and
resumes normal decoding at the original anchor. The 32-row limit bounds
the work between chunks. A reply finished in serial mode can still supply
proposal IDs. Its stale DFlash2 window is discarded.

DFlash2 switches to target-only generation if a window of eight CUDA
tiles commits at most 11 tokens. Both FP32 and packed inputs use this
window. MTP checks every four tiles and stops at five or fewer. These
counts include corrections and bonuses. The next request starts fresh.
Check the [paired timings and verification tests](speculation-thor.md)
before choosing a mode for a workload.

### Limit DFlash2 proposals

Set `draft_vocab` under `[snapshot]` or override the profile budget with
`--draft-vocab N` (minimum 4,096).
The draft starts with the same page selection rule as
[`--vocab`](serving.md#limit-the-output-vocabulary). It rebuilds the list
from the whole prompt on each request, including prefix cache hits.

On CUDA with a full target vocabulary and a smaller draft, the target
also suggests pages after prefill and each verification tile. The draft
favors pages containing high-scoring tokens and halves their influence
after each update. Frequent tokens and control pages stay available.
The target still checks proposals against its full vocabulary unless you
also set `--vocab`. In that case the draft budget cannot exceed the target
budget and both lists use prompt-based selection. Omit the key and flag
to share the target list.

Exuo scores 32,662 draft rows and 142,742 target rows after page rounding.
Full Qwen4 scores 32,768 draft rows and 248,320 target rows.
A smaller draft saves projection work but can cause more rejections.
Measure accepted tokens and total output time on representative prompts.
This budget also applies to OVERTONE. It has no effect on target-only generation.

## CUDA on Thor

CFabric emits and embeds PTX during the build. The NVIDIA driver compiles
it at startup. This path requires coherent access to host page tables and
was tested on Jetson AGX Thor. Device initialization errors stop the request.

The [decoder](../src/models/qwen4.c) maps validated target shards and uses
the [local tokenizer](../src/models/qtoken.c). CUDA handles BF16 projections,
the selected NVFP4 experts, attention, mixing and recurrent state updates.
The CPU handles tokenization, expert selection and sampling. On Thor,
CUDA scores compressed keys from position 2,052, preserving the ARM64
reduction order through 65,535 positions. Longer scans use the original
warp reduction. Each launch shares keys across up to eight queries.
The CPU selects the top 512 groups. See the [Thor timings](thor-routing.md).
Token choices can differ from vLLM.

See the [Thor benchmark and performance plan](qwen4-thor.md) and
[ARM64 and CUDA disassembly with attention timings](attention-cuda-thor.md).

## Index scoring on Apple silicon

Run `make metal` and use `./cfllm --metal -n 12 run etc/qwen4.toml 'Hello'`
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

See [Qwen4 tests](testing.md#qwen4) for CPU and CUDA checks.
