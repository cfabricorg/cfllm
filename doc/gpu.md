# CUDA and Radeon HIP inference

From the CFLLM root, [build with CFabric](getting-started.md#build-cfllm).
Most [GPU profiles](../etc/gpu) select CUDA by default. Change
`device = "cuda"` to `device = "hip"` or pass a flag for one invocation.
Both backends use the first visible GPU. CFLLM embeds PTX for the NVIDIA
driver. The native AMD plugin needs ROCm and hipcc. Use the architecture
reported by `rocminfo` for your card.

```sh
make
make fetch-gguf
./cfllm --cuda -n 8 run etc/gpu/stories.toml 'Once upon a time'

# Radeon RX 6800
make hip HIP_ARCH=gfx1030
./cfllm --hip -n 8 run etc/gpu/stories.toml 'Once upon a time'
```

## Automatic selection

Use `--auto` with local inference to override a profile's device choice.

```sh
./cfllm --auto run etc/gpu/stories.toml 'Once upon a time'
./cfllm --auto chat etc/qwen4-exuo.toml
./cfllm serve qwen4 --auto
```

CFLLM checks the first visible CUDA device, then HIP support for the
model. On macOS it can use Metal for GPT-OSS or a built Qwen4 index
scorer. Otherwise it falls back to CPU where supported. GPT-OSS and
external Strata engines still require an accelerator. Selection uses
hardware capabilities and the profile, without benchmarking each device.

For Qwen3 NVFP4, Qwen4 and native Inkling, automatic selection caps
CPU threads at the online CPU count and shares that budget across
Qwen4 CPU workers. It preserves the profile's sampling, expert routing
and target vocabulary. Explicit flags such as `--cpu`, `--no-dflash`
or `--no-warmup` win. See [Qwen4 timing](qwen4.md#measure-inference-speed)
for draft selection and startup costs.

## Choose a profile

The table covers `etc/gpu/`. For CPU defaults, Metal and four-worker
Qwen4, see [local profiles](serving.md#local-profiles). For Inkling,
choose [native inference or a Strata engine](radeon.md).

| Profile | Model ID | Port | Checkpoint and GPU work |
|---|---|---:|---|
| [stories.toml](../etc/gpu/stories.toml) | `stories260K` | 8182 | TinyStories 260K FP32 GGUF. Decoder, KV, optional output adapter and greedy selection |
| [qwen3.toml](../etc/gpu/qwen3.toml) | `qwen3-8b` | 8183 | Qwen3-8B ModelOpt NVFP4 directory. NVFP4 and BF16 projections |
| [qwen3-code.toml](../etc/gpu/qwen3-code.toml) | `qwen3-8b` | 8183 | Same NVFP4 directory with coding examples and in-memory learning for a single trusted client |
| [qwen3-gguf.toml](../etc/gpu/qwen3-gguf.toml) | `flash` | 8187 | `qwen3:8b` (5.03 GB). Dense GGUF with guided tools. Full CUDA or staged CUDA and HIP |
| [gemma3.toml](../etc/gpu/gemma3.toml) | `flash` | 8188 | `gemma3:4b` (2.49 GB). Text GGUF, automatic device, staged GPU projections |
| [llama3.toml](../etc/gpu/llama3.toml) | `flash` | 8189 | `llama3.1:8b` (4.92 GB). Dense GGUF, automatic device |
| [qwen3-moe.toml](../etc/gpu/qwen3-moe.toml) | `flash` | 8190 | `qwen3:30b` (18.56 GB). MoE GGUF, automatic device, eight experts per token |
| [qwen4.toml](../etc/gpu/qwen4.toml) | `qwen4` | 9999 | Qwen4-35B-A3B NVFP4 directory. BF16 matrices and routed NVFP4 experts. Coherent CUDA devices also run recurrent and attention kernels |
| [gemma4.toml](../etc/gpu/gemma4.toml) | `gemma4:31b` | 8186 | Gemma 4 31B Q4_K_M GGUF. Q4_K and Q6_K projections. Full CUDA runs all 60 decoder layers |
| [gptoss.toml](../etc/gpu/gptoss.toml) | `gpt-oss:20b` | 8184 | GPT-OSS 20B MXFP4 GGUF. BF16 attention matrices, head and selected MXFP4 experts |
| [inkling-native.toml](../etc/gpu/inkling-native.toml) | `inkling-2-mini-sq-15-abliterated` | 8181 | Native SQ15, CUDA or gfx1030, guided tools |
| [inkling.toml](../etc/gpu/inkling.toml) | `inkling-2-mini-sq-15-abliterated` | 8181 | Inkling 2 Mini SQ15 pack. Local Strata CUDA or HIP engine |

Replace `weights` or the Qwen4 snapshot paths with your files. Relative
paths start at the TOML file's directory. A leading `~/` uses your home.
The four Flash profiles download pinned Q4_K_M weights into `build/models/`
under the working directory on first use, including `inspect`. Allow 31 GB
for all four, or set `weights` to an existing file. Run `./cfllm pull --list`
to check download sizes or `./cfllm pull qwen3:8b` to fetch one in advance.
To cache a Flash model on another disk, start from that disk with absolute
paths to the binary and profile. Replace `/mnt/models` with a writable directory.

```sh
repo=$PWD
(cd /mnt/models && "$repo/cfllm" "$repo/etc/gpu/qwen3-moe.toml")
```

Gemma 4 has its own [pinned GGUF](getting-started.md#gemma-4-31b).
The Qwen3 NVFP4 profile uses the user chat template by default.
Set `raw = true` for completion.
The [Flash server](flash.md#server-and-images) also accepts a local GGUF
directly. The default port is 8187. Direct Flash files and `[flash]`
profiles with `device = "auto"` try CUDA, the HIP plugin and CPU in
that order. Use `--cpu`, `--cuda` or `--hip` to select a device explicitly.

```sh
./cfllm inspect ~/models/Llama-3.1-8B-Instruct-Q4_K_M.gguf
./cfllm -j 2 ~/models/Llama-3.1-8B-Instruct-Q4_K_M.gguf
```

The four Flash profiles in `etc/gpu/` use HTTP model ID `flash`. Set `tool_choice` to
`auto`, `required`, a named function or `none`. For multiple independent
calls, set `parallel_tool_calls` to `true` and return one result per call ID.

The full Qwen4 GPU profile uses all eight experts and can verify
prompt lookup guesses on CUDA without loading an assistant.
The existing [Exuo profile](../etc/qwen4-exuo.toml) uses compact token IDs
and has its own draft and routing settings. Both need PCRE2, as does GPT-OSS.

```sh
device=--cuda  # or --hip
./cfllm "$device" -n 12 run etc/gpu/qwen4.toml 'The capital of France is'
./cfllm "$device" -n 12 run etc/gpu/qwen3.toml 'What is 2+2?'
./cfllm "$device" -n 12 run etc/gpu/gemma4.toml 'What is 2+2?'
./cfllm "$device" -n 12 run etc/gpu/gptoss.toml 'What is 2+2?'
./cfllm "$device" -p 8184 etc/gpu/gptoss.toml
```

The GPT-OSS profile uses one worker and the direct Harmony final channel.
[Link the weights](gpt-oss.md#build-and-link-the-model) with `make fetch-gpt-oss`
or supply the GGUF. Omit reasoning options or use `reasoning_effort: "none"`.
The [Metal profile](gpt-oss.md) also supports reasoning channels.

## Automatic speculative decoding

Run the usual CLI command or HTTP request. With no extra model or
conversion, prompt lookup can propose a continuation from earlier
tokens in the request. The loaded target checks the guesses in one
causal batch. A miss emits the target's correction and discards the
remaining guesses. Weak matches, short tails and poor acceptance can
send the decoder back to ordinary steps.

For sampling, the worker draws from the target in order and stops at
the first miss. Discarded rows consume no random draws. Guided output
bypasses shared lookup. Batch arithmetic can affect close scores, so
compare outputs with your own weights and seed.

| Target | Available verification path |
|---|---|
| [Flash GGUF](flash.md#implementation-and-coverage) | Four positions on CUDA, CPU and staged GPU, including GLM, Llama, dense and MoE Qwen, Qwen3.5 hybrids with spare memory and staged Gemma 3 |
| Gemma 4 31B | CPU, Metal, staged GPU and full CUDA. Metal and compatible CUDA profiles can also use the Gemma assistant |
| Qwen3 8B NVFP4 | Up to eight prompt lookup positions on CPU or GPU, including the configured adapter when scoring. Optional learned continuations can use wider batches |
| Qwen4 | CUDA DFlash2 supports greedy and sampled requests. MTP requires greedy decoding. CUDA can use up to eight lookup positions without an active assistant. Explicit `--no-dflash` or `--no-mtp` suppresses the lookup fallback unless learning or seed examples are enabled |
| GPT-OSS 20B | Up to four prompt lookup positions or 32 learned positions on CUDA or HIP using grouped experts. Metal retains its own verifier |
| Native Inkling SQ15 | Two positions on CUDA for greedy decoding. Each position has its own convolution history and the local attention window stays at 1,024 tokens |
| TinyStories 260K | Two positions on CUDA for strong matches. Ordinary greedy chunks still overlap host output |

Use [`--learn`](tune.md#learn-from-completed-server-replies) to propose
from earlier greedy replies in a private local worker. This can help
on repeated tool calls with changing arguments. For ordinary prompt
lookup the worker needs only the current request.

Lookup operates on token IDs, so it works across the weight formats
supported by each target's loader and kernels. A new GGUF architecture
or unsupported quantization still needs a compatible decoder. GLM-4.6V
can draft text after the image. Inkling and TinyStories keep their
ordinary CPU and HIP paths. Forwarded requests depend on the upstream
engine.

Use `CFLLM_DRAFT_TRACE=1` for proposal counts and `CFLLM_NO_DRAFT=1`
to disable speculation on these local paths. Set them before starting
the server or CLI. Prompt caching and model loading are separate.
For a paired check with your own weights and prompt, run

```sh
./cfllm bench --repeat 3 --require-draft \
    --cuda --no-think -n 40 sophon:4b \
    'List the integers from 1 to 50, separated by commas. No other words.'
```

The [benchmark](testing.md#benchmark-generation) alternates launch order and
checks generated bytes across all runs. Use a deterministic prompt
and sampling profile. Use `--compare-draft` for prompts where lookup
may find nothing. Wall time includes startup, loading and prefill.
When available, the decode rate starts after the first token. Backends
that time the prompt and answer together report `including_prompt_tok_s`.

To compare sampled HTTP responses, run
`python3 tests/sample-draft.py etc/sophon-flash.toml` after pulling
`sophon:4b`. This starts a worker in each mode, checks two fixed seeds,
compares choices and completion lengths, and requires at least one
proposal in automatic mode.

On shared Jetson Thor hardware, three pairs of 40-token greedy CUDA
runs produced the following medians. GLM and CoPaw used the working
build with the timing check from `f8c95ea`. The other runs used `8bc5e0a`.
Output bytes matched within each comparison. Other GPU processes were
present, so small changes can reflect load. The sky question asked why
the sky appears blue in daylight and red at sunset.

| Model and task | Disabled tok/s | Automatic tok/s | Accepted per automatic run |
|---|---:|---:|---:|
| GLM-4.7-Flash counting | 42.14 | 50.36 | 12 of 12 |
| CoPaw Flash 9B counting | 19.46 | 26.18 | 12 of 12 |
| Sophon-4B counting | 27.26 | 36.06 | 14 of 15 |
| Llama 3.2 3B counting | 33.24 | 34.55 | 8 of 9 |
| Sophon-4B sky explanation | 25.63 | 26.33 | No proposals |

Speed depends on the number of predictions that can share each target
pass and the cost of checking rejected guesses. Median wall time
including startup fell from 2.94 to 2.71 seconds for GLM and from
4.50 to 3.82 seconds for CoPaw. With `--memory-bytes 10250000000`,
CoPaw kept ordinary decoding and matched the disabled output at 23
tokens. The sky runs also used ordinary decoding in both modes.

Sampled output and short pairs can cost more to verify than they save.
On a 24-token raw counting run, native Inkling accepted both guesses
but decoded at 0.28 tok/s against 0.34 tok/s disabled on the shared GPU.
See the [GLM and Qwen4 comparison](flash.md#why-qwen4-decodes-predictable-text-faster)
for the effect of a trained draft model.

## Tool calls

All listed profiles accept OpenAI function definitions at
`POST /v1/chat/completions`. Start a profile on a common port, then try
the example below from another terminal. Change the profile file or
device flag to switch models. `GET /v1/models` supplies the model ID.

```sh
./cfllm --cuda -p 9000 etc/gpu/qwen3.toml
```

```python
import json
from urllib.request import Request, urlopen

base = "http://127.0.0.1:9000/v1"
with urlopen(base + "/models") as response:
    model = json.load(response)["data"][0]["id"]
messages = [{"role": "user", "content": "Use weather to get the current temperature in Paris."}]
tool = {"type": "function", "function": {
    "name": "weather", "description": "Get current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"]}}}

def chat(choice):
    body = dict(model=model, messages=messages, tools=[tool], tool_choice=choice,
                max_tokens=96, temperature=0)
    if model in ("qwen4", "inkling-2-mini-sq-15-abliterated"):
        body["reasoning_effort"] = "none"
    req = Request(base + "/chat/completions", json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
    with urlopen(req) as response:
        return json.load(response)["choices"][0]["message"]

reply = chat({"type": "function", "function": {"name": "weather"}})
call, = reply["tool_calls"]
fn = call["function"]
if fn["name"] != "weather" or json.loads(fn["arguments"]) != {"city": "Paris"}:
    raise ValueError("Unexpected call")
# The client supplies a fixed example result here.
messages.extend([reply, {"role": "tool", "tool_call_id": call["id"],
                         "content": "17 degrees Celsius."}])
print(chat("none")["content"])
```

Validate each name and its arguments before your application runs an
allowed function. Keep the assistant message and reuse its call ID.
Use `auto` to let the model decide when to call another tool. See
[streaming and schema limits](api.md#schema-and-streaming-limits).

* Qwen3 uses its native template for automatic calls. Each turn can
  return several calls. Supply all corresponding results before the next
  step or set `parallel_tool_calls` to `false` for one at a time. Named, required and strict calls use guided JSON. The
  [CLI](tune.md#local-qwen3-8b-inference) accepts
  `./cfllm run etc/gpu/qwen3.toml --chat request.json`.
* GPU GPT-OSS uses guided JSON in the Harmony final channel.
* Qwen4 uses its native template for ordinary automatic calls and
  guided JSON for named or required calls.
* [Gemma](api.md#gemma-4-tool-calls) validates native calls and accepts
  sampling options. Its [configurable context](getting-started.md#choose-a-context-size)
  defaults to 8,192 tokens and includes the tool descriptions and transcript.
* The native Inkling server accepts automatic, required, named and strict
  tools and JSON response formats. It guides greedy text generation and
  supports parallel guided calls. Start it with
  `./cfllm inkling --hip --port 8181 MODEL` or substitute `--cuda`.
  Use `inkling-native.toml` for this path. The original `inkling.toml` launches Strata.
* TinyStories can demonstrate protocol handling with a short, forced
  zero-argument call. Its 512-token context and story training make it
  unreliable for selecting functions or supplying meaningful arguments.
  Use `make check-tools-cuda MODELS=stories` for that example.

## Memory and execution

Qwen3 NVFP4 and GPT-OSS use up to one sixteenth of free VRAM for the
GPU copy of the KV cache. The configured context sets the token limit.
Qwen4 and Gemma 4 can use up to one eighth for staged CUDA or HIP
attention. Qwen4 supports indexed rows and Gemma 4 supports both local
ring buffers and global layers. Short tiles ending before position 64
and layers that exceed their allocation use host attention. Qwen4
recurrent state stays on the host on these paths.

Set `CFLLM_GPU_KV=0` to disable these mirrors. To set a budget, use
`CFLLM_GPU_KV_MIB` with an integer MiB count. Values over one quarter
of available VRAM disable the mirror. The budget excludes the weight
cache and scratch buffers. Rebuild the HIP plugin with `make hip-plugin`
after upgrading to the new driver interface.

The staged GPU path keeps normalized rows, gate and up activations on
device through the down projection when the tile fits. Qwen4 groups
prompt rows by routed expert before projection. For Qwen3 output adapters,
[`tune` and `eval`](tune.md#tune-a-qwen3-output-adapter) can use CUDA
for the frozen forward pass. The optimizer runs on the CPU.

On integrated CUDA devices with coherent host page tables, the shared
projection backend can read aligned weights directly from the mapped
checkpoint, including the NVFP4 scale array. This avoids uploading the
large Qwen3 vocabulary matrix in chunks for every token. Greedy batches
can reduce scores on the device and return only token IDs. Set
`CFLLM_CUDA_STAGED=1` to test the explicit copy path. Discrete GPUs keep
the weight cache and staged transfers.

Qwen4 uses staged projections on NVIDIA GPUs without coherent host page
tables. Gemma switches to staged projections when its full CUDA workspace
or packed weights cannot be allocated. Force this mode for either model
with `CFLLM_CUDA_STAGED=1`. The startup log identifies the active path.

GPT-OSS processes prompt tiles of up to 32 tokens, groups rows routed to
the same expert and retains one exact token prefix for subsequent turns.
It replays the last matched prompt token when sampling a fresh response.
The KV allocation grows on demand up to the configured context.

Flash text profiles also accept `--hip` and `device = "hip"`. Staged
projections cover dense layers, attention projections, selected expert
slices and the vocabulary head. KV, attention, routing and sampling stay
on the host. Use `CFLLM_CUDA_STAGED=1` for the same split on NVIDIA GPUs.
The GLM image projector still requires full CUDA.

On Apple silicon, build with `make cfllm` and select Gemma Metal explicitly
with `--metal` or `device = "metal"` in the `[gemma4]` profile. The Metal
decoder uses Q4_K and Q6_K matrices directly from the mapped GGUF. It runs
all 60 layers and the tied vocabulary head on the GPU. Sampling stays on
the CPU. The FP32 KV cache uses about 4.38 GiB at 8192 tokens. Set
`CFLLM_G4_KV_HALF=1` to halve that allocation. Reduced precision can change
token choices. Activation profiling requires CPU, CUDA or HIP.

For speculative decoding on Metal, pull the assistant and request `--mtp`.
It reads the last local and global KV banks and proposes up to three
tokens. Gemma verifies them before emission. Speed depends on acceptance
and verification cost, so compare against `--no-mtp` on your workload.
The Metal assistant does not use the CUDA online adapter.

```sh
./cfllm --metal -c 2048 chat gemma4:31b
./cfllm pull gemma4:31b-assistant
./cfllm --metal --mtp -n 64 run gemma4:31b 'Explain how a compiler works.'
./cfllm bench --metal -n 64 gemma4:31b 'Explain how a compiler works.'
```

The dense Gemma 4 31B loader accepts mixed F32, F16, BF16, Q4_0, Q4_1,
Q5_0, Q5_1, Q8_0, IQ4_NL, IQ4_XS, Q4_K, Q5_K and Q6_K matrices with the same tensor shapes
and FP32 vectors. Only Q4_K and Q6_K use the full CUDA decoder. Other
mixtures use staged CUDA or HIP projections.

Greedy decoding on the shared projection path reduces vocabulary rows on
the device. Only slice winners return to the host. Guided tools, output
adapters and non-greedy sampling still receive full scores.

The shared projection cache holds immutable packed matrices up to half
the free memory measured at startup. Qwen4 HIP reserves separate budgets
for its grouped BF16 projections and the shared kernels. Uncached rows
transfer in slabs of up to 32 MiB. A smaller GPU can require substantial
host RAM and repeated transfers. The decoder stops on device errors.
No throughput guarantee follows from fitting the model.

## Inkling SQ15

Run `./cfllm pull inkling:sq15` once for the pack and tokenizer.
Direct `.strata` paths and `inkling:sq15` use the native decoder by default.
Select `--cuda` or `--hip` for GPU execution. With a custom profile, place `strata-tokenizer/` next to the SQ15 pack
and set `weights` in [inkling-native.toml](../etc/gpu/inkling-native.toml).
This server uses one worker and greedy decoding. Both profiles default
to port 8181. Use `-p` to change it.

```sh
./cfllm --cuda etc/gpu/inkling-native.toml
# Or on a Radeon RX 6800
./cfllm --hip etc/gpu/inkling-native.toml
```

### Strata engine

Install [Strata](https://github.com/Niko1221/Strata/blob/main/docs/MODELS.md#inkling-2-mini)
with its Python environment and the Inkling engine for the selected GPU.
CFLLM looks in `../Strata`, then `build/Strata`. Set `STRATA_DIR` to
override this. It uses `.venv/bin/python` when available and looks for
`build-cuda/strata-inkling` or `build-hip/strata-inkling` under that
checkout before requesting the installed component. You can point
`STRATA_PYTHON` and `STRATA_INKLING` at specific executables. An explicit
engine binary must match the backend. The native CFLLM HIP plugin is
unnecessary for Inkling.

```sh
./cfllm pull inkling:sq15
./cfllm inspect etc/gpu/inkling.toml
./cfllm --cuda -n 16 run etc/gpu/inkling.toml 'What is 2+2?'
./cfllm --hip -p 8181 etc/gpu/inkling.toml
```

The download verifies the SC117 checkpoint and tokenizer. For an existing
pack, point `weights` at it and keep `strata-tokenizer/` next to it.
A prompt uses an isolated loopback port and stops the engine on exit.
Serving starts Strata on 8102 and CFLLM on the profile port. For an
already running engine see [the forwarding profile](radeon.md).

## Checks

`make check-linear-cuda` and `make check-linear-hip` cover BF16, NVFP4,
MXFP4, Q4_K and Q6_K without a checkpoint.
`make check-profiles-cuda` and `make check-profiles-hip` exercise the original six
local profiles in sequence. Prepare the weights and Strata engine first.
`make check-gpt-oss-cuda` and `make check-gpt-oss-hip` test streaming and
non-streaming chat, context rejection and the model listing.

`make check-tools-cuda` or `make check-tools-hip` runs the call and
streamed follow-up against the original six profiles, one server at a time.
Select a subset with `MODELS="qwen3 gptoss"`. These checks require the
local weights, and Inkling needs port 8102 available.

The new HIP attention, reduction and projection paths still need hardware
validation on a ROCm host.
