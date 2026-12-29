# Serving models

Run `./cfllm PROFILE.toml` from the repository root. The server listens
on `127.0.0.1`. Each local profile runs inference on your machine and
never forwards a prompt.

## Local profiles

| Model | Profile | Default port | Default device |
|---|---|---:|---|
| [Gemma 4 31B](getting-started.md#gemma-4-31b) | [etc/gemma4.toml](../etc/gemma4.toml) | 8181 | CUDA |
| [Gemma 3 text](flash.md) | [etc/gpu/gemma3.toml](../etc/gpu/gemma3.toml) | 8188 | Auto |
| [Llama 3](flash.md) | [etc/gpu/llama3.toml](../etc/gpu/llama3.toml) | 8189 | Auto |
| [Qwen3 MoE](flash.md) | [etc/gpu/qwen3-moe.toml](../etc/gpu/qwen3-moe.toml) | 8190 | Auto |
| [TinyStories 260K](getting-started.md#generate-a-story) | [etc/gguf.toml](../etc/gguf.toml) or [etc/stories.toml](../etc/stories.toml) | 8182 | CPU |
| [GPT-OSS 20B](gpt-oss.md) | [etc/gptoss.toml](../etc/gptoss.toml) | 8184 | Apple Metal |
| [Qwen4 Exuo](qwen4.md) | [etc/qwen4-exuo.toml](../etc/qwen4-exuo.toml) | 9999 | CUDA |
| [Qwen4 full](qwen4.md) | [etc/qwen4.toml](../etc/qwen4.toml) | 9999 | CUDA |

The [GPU profiles](gpu.md) for TinyStories, Qwen4 and GPT-OSS use
these same ports. They default to CUDA and accept `--hip` for AMD.
[Native Inkling](../etc/gpu/inkling-native.toml) and
[Inkling via Strata](../etc/gpu/inkling.toml) both default to 8181.
The Qwen3 NVFP4 and Gemma 4 GPU profiles listen on 8183 and 8186.
[Dense Qwen3 GGUF](../etc/gpu/qwen3-gguf.toml) listens on 8187 and
uses model ID `flash`. All support [tool calls](gpu.md#tool-calls).

Use `-p PORT` to change the listening port for one launch. For example,
after [downloading TinyStories](getting-started.md#generate-a-story),
run `./cfllm -p 9000 etc/gguf.toml`. Connect your client to
`http://127.0.0.1:9000/v1` and choose `stories260K`. See the
[API guide](api.md) for requests and model IDs.

## Forward requests

Running `./cfllm` alone loads [etc/cfllm.toml](../etc/cfllm.toml). The
gateway listens on port 8181 and forwards requests to a separately
running server on port 8000. Set `upstream_ports` under `[qwen4]` to
distribute requests across local servers offering the same models and API.

For Ollama, `./cfllm etc/gptoss-ollama.toml` uses the
[GPT-OSS proxy profile](../etc/gptoss-ollama.toml). It listens on 8185
and forwards to Ollama on 11434. Use `./cfllm inspect etc/gptoss-ollama.toml`
to inspect the [linked GPT-OSS weights](gpt-oss.md#build-and-link-the-model).

For [System One decisions](api.md#system-one-decisions), run
`./cfllm etc/systemone.toml` on port 8191. This profile relays decision
requests and model discovery to local Ollama. To share a single API base
between chat and decisions, run `./cfllm etc/auto.toml` on port 8180.
Its [named backends](gemma-specialization.md) send automatic decisions to
Tev1 on Ollama and automatic chat to the configured chat workers. Use
`model: "full"` or `model: "code"` to send a decision directly to one
of the same Gemma workers.

## Server workers

A direct GGUF server starts with one worker on port 8187. Flash uses
model ID `flash` and supports [shared prompt caching and staged GPU
batching](flash.md#server-and-images). Set `workers` in `[server]` or use
`-j COUNT` to override the profile for one launch. Both accept 1 through
64. Each worker handles one request at a time. The flag applies only
to the server. Gemma 4, local GPT-OSS and Qwen3 NVFP4 require one worker.
TinyStories hybrid mode needs at least two workers.

```sh
./cfllm etc/qwen4-exuo.toml
./cfllm -j 1 -p 9999 etc/qwen4-exuo.toml
```

Use the first command for concurrent requests or the second to keep
one worker's prefix cache hot and limit memory for simultaneous sequences.
The [Thor worker benchmark](qwen4-thor.md#concurrent-request-workers)
compares aggregate throughput and checks the text for every prompt.

## Warm up a local server

Set `warmup = true` in `[server]` to run a short inference before the server
starts listening. Both Qwen4 profiles enable it. Other profiles default
to off. The CLI flags `--warmup` and `--no-warmup` override the profile.
Warmup moves kernel initialization and initial weight reads to
startup. The first request still has to process its own prompt. Warmup
discards its output and leaves the conversation cache empty.

The option works with Gemma 4, native GPT-OSS, Qwen4 and TinyStories servers.
Proxies reject warmup. One-shot commands ignore the server setting
and reject explicit warmup flags. Wait for the listening message
or a successful `GET /health` before sending requests.

See the effects on [Qwen4 expert loading](qwen4.md#workers-and-warmup)
and [GPT-OSS memory and follow-ups](gpt-oss.md#warmup).

## Limit the output vocabulary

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
- Forwarding profiles and `inspect` reject this local generation option.

For Qwen4, you can [limit DFlash2 proposals](qwen4.md#limit-dflash2-proposals)
independently while keeping the full vocabulary for the target model.
