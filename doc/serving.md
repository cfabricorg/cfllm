# Serving models

Run `./cfllm PROFILE.toml` from the repository root. CFLLM listens on
`127.0.0.1`. Use `-p PORT` if another profile already uses the port.
Paths inside a profile are relative to its directory.

## Local profiles

These profiles run inference on your machine. After [fetching TinyStories](getting-started.md#generate-a-story),
start `./cfllm -p 9000 etc/gguf.toml`. In another terminal, check readiness
and get the model ID for your [API client](api.md).

```sh
curl -sS http://127.0.0.1:9000/health
curl -sS http://127.0.0.1:9000/v1/models
```

| Profile | Model ID | Port | Workers | Device | Weights |
|---|---|---:|---:|---|---|
| [etc/gguf.toml](../etc/gguf.toml) or [etc/stories.toml](../etc/stories.toml) | `stories260K` | 8182 | 4 | CPU | [TinyStories GGUF or original checkpoint](getting-started.md#model-files) |
| [etc/gemma4.toml](../etc/gemma4.toml) | `gemma4:31b` | 8181 | 1 | CUDA | [Full GGUF](getting-started.md#gemma-4-31b) |
| [etc/gemma4-code.toml](../etc/gemma4-code.toml) | `gemma4:31b` | 8182 | 1 | CUDA | [Build the compact candidate first](gemma-specialization.md#build-and-run-a-smaller-gguf) |
| [etc/glm-flash.toml](../etc/glm-flash.toml) or [etc/sophon-flash.toml](../etc/sophon-flash.toml) | `flash` | 8183 | 1 | CUDA | [Flash GGUF](flash.md) |
| [etc/gptoss.toml](../etc/gptoss.toml) | `gpt-oss:20b` | 8184 | 1 | Auto (CUDA, HIP, macOS Metal) | [Link the checkpoint](gpt-oss.md#build-and-link-the-model) |
| [etc/qwen4-exuo.toml](../etc/qwen4-exuo.toml) or [etc/qwen4.toml](../etc/qwen4.toml) | `qwen4` | 9999 | 4 | CUDA | [Exuo or full snapshots](qwen4.md#check-the-model-files) |

For `etc/gpu/` see the [GPU profile table](gpu.md#choose-a-profile).
It includes Inkling, Qwen3 and additional Flash models. Check that table
even when the filename matches a profile above. For example, the GPU
Gemma profile uses port 8186 and the GPU Qwen4 profile uses one worker.

## Forward requests

**Bare `./cfllm` loads `etc/cfllm.toml`** and expects a server on port
8000. Start the upstream services separately unless you enable supervision.

| Profile | Listen port | Destination |
|---|---:|---|
| [etc/cfllm.toml](../etc/cfllm.toml) | 8181 | Port 8000. Set `upstream_ports` under `[qwen4]` to balance equivalent servers. |
| [etc/gptoss-ollama.toml](../etc/gptoss-ollama.toml) | 8185 | Ollama on 11434 with `ollama pull gpt-oss:20b`. `./cfllm inspect etc/gptoss-ollama.toml` checks the linked weights. |
| [etc/inkling-sq15.toml](../etc/inkling-sq15.toml) | 8181 | A separate Strata server on 8102. |
| [etc/systemone.toml](../etc/systemone.toml) | 8191 | [Decisions and model discovery](api.md#system-one-decisions) via Ollama on 11434. |
| [etc/auto.toml](../etc/auto.toml) | 8180 | [Named backends](gemma-specialization.md#route-requests-with-the-auto-model) for chat and decisions. |
| [etc/router.toml](../etc/router.toml) | 8180 | [Supervise or attach to](#discover-or-supervise-providers) local Gemma and Qwen4 profiles plus models discovered from Ollama on 11434. |

For `etc/auto.toml`, start the `full` and `code` Gemma servers on 8181 and 8182.
Automatic decisions use Tev1 on Ollama if configured. Select `full` or
`code` explicitly to send a decision to a Gemma worker.

### Discover or supervise providers

The optional [catalog router](router.md) uses Python 3.11+
and the same default port as `etc/auto.toml`. Choose one or change the
port with `-p`. Validate the configuration offline, then choose one launch mode.

```sh
./cfllm inspect etc/router.toml
# Attach to existing model servers
./cfllm router etc/router.toml
# Or start and stop local model workers on demand
./cfllm etc/router.toml
```

Use `GET /v1/models` for names such as `local::qwen4`. Choose `auto` for
task routing or pin a provider and model by name. Check `GET /health`
for discovery errors and `GET /v1/router/stats` for worker state.
The sample supervision budget allows one loaded model. Adjust the memory
estimates for your weights, context and KV cache.

For just one local model, `./cfllm serve stories260K` uses the Python
shortcut resolver to launch `./cfllm etc/gguf.toml`. The direct profile
command works without the router.

## Server workers

For native inference, a direct [Flash GGUF](flash.md#server-and-images) starts on port 8187
with one worker. A `[flash]` profile without a server section defaults to
8183. Each worker handles one connection at a time. Set `workers` under
`[server]` or pass `-j COUNT` for one launch (1–64).

Gemma 4, local GPT-OSS and Qwen3 NVFP4 require one worker. TinyStories
hybrid mode needs at least two. Inkling rejects `-j`.

```sh
./cfllm etc/qwen4-exuo.toml
./cfllm -j 1 -p 9999 etc/qwen4-exuo.toml
```

Use the first command for concurrent requests or the second to keep
one worker's prefix cache hot and limit memory for simultaneous sequences.
The [Thor worker benchmark](qwen4-thor.md#concurrent-request-workers)
compares aggregate throughput and checks the text for every prompt.

## Warm up a local server

Set `warmup = true` in `[server]` or pass `--warmup` to run a short
inference before listening. The two four-worker Qwen4 profiles enable
it by default. Override with `--no-warmup`. Startup pays for kernel
initialization and initial weight reads. Packed CUDA Qwen4 with DFlash2
also prepares the default chat header. Matching header tokens count as
cached even on the first request. Wait for the listening message or
`GET /health`.

Flash, Qwen3 NVFP4, Gemma 4, native GPT-OSS, Qwen4 and TinyStories
support server warmup. Forwarders and Inkling do not. `run` and `inspect`
reject explicit warmup flags. [Benchmark warmup](testing.md#benchmark-generation)
runs a separate trial excluded from the measurements.

See the effects on [Qwen4 expert loading](qwen4.md#workers-and-warmup)
and [GPT-OSS memory and follow-ups](gpt-oss.md#warmup).

## Limit the output vocabulary

For explicit IDs and script groups, see [select output tokens](vocabulary.md#select-output-tokens).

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
In a [five-prompt test](rules/XP.md#profile-vocabulary-and-expert-reuse)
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
- GPT-OSS on CUDA or HIP scores a prefix and the Harmony control tail.
- Forwarding profiles reject local generation options. Use `inspect --vocab`
  to list tokens without running a model.

For Qwen4, you can [limit DFlash2 proposals](qwen4.md#limit-dflash2-proposals)
independently while keeping the full vocabulary for the target model.
