# CFLLM documentation

[First run](getting-started.md) · [Optimization decisions](decisions.md#results-that-shaped-the-implementation)
· [Source map](decisions.md#where-to-change-code) · [Engineering rules](#engineering-rules)

Use `./cfllm run MODEL PROMPT` for one prompt and `./cfllm chat MODEL`
for a conversation. **Choose a profile when serving.** For example,
`./cfllm etc/gguf.toml` serves TinyStories on CPU. Bare `./cfllm` starts
a gateway that expects a separate server on port 8000.

## User guides

| Task | Start here |
|---|---|
| First run | [Build CFLLM](getting-started.md#build-cfllm) → [generate a story](getting-started.md#generate-a-story) → [chat](getting-started.md#chat-in-the-terminal) or [serve it](getting-started.md#serve-the-same-model) |
| Use your weights | [Supported layouts](getting-started.md#model-files) · [Download and cache a GGUF](getting-started.md#pull-a-gguf-or-use-a-local-file) · [Convert weights](getting-started.md#convert-a-gguf-for-the-packed-cuda-path) |
| Choose hardware | [CUDA and HIP profiles](gpu.md#choose-a-profile) · [Radeon and Inkling](radeon.md) · [GPT-OSS on Metal](gpt-oss.md) · [Qwen4 Metal index scoring](qwen4.md#index-scoring-on-apple-silicon) |
| Choose a model | [Recommended models and memory](models.md) · [Flash GGUFs](flash.md) · [Gemma 4](getting-started.md#gemma-4-31b) · [Qwen3 NVFP4](tune.md#local-qwen3-8b-inference) · [Qwen4 profiles](qwen4.md) |
| Connect an app | [Profiles, ports and workers](serving.md) · [Endpoints and model IDs](api.md) · [Streaming](api.md#stream-a-reply) · [Tools](api.md#tool-calls) · [JSON](api.md#structured-json) |
| Choose a backend | [Forwarding](serving.md#forward-requests) · [Discovery and supervision](serving.md#discover-or-supervise-providers) · [System One decisions](api.md#system-one-decisions) |
| Code with a local model | [Coding tools, edits and project-specific training](coding.md) |
| Speed up generation | [Draft verification](gpu.md#automatic-speculative-decoding) · [Learn from replies](tune.md#learn-from-completed-server-replies) · [Measure the difference](testing.md#benchmark-generation) |
| Change a model | [Distill chat examples](tune.md#distill-a-chat-teacher-into-a-smaller-model) · [Train a LoRA adapter](tune.md) · [Build and grade a smaller Gemma](gemma-specialization.md) |
| Prune routed experts | [Inspect tokens and routing](vocabulary.md) · [Choose experts and export a smaller Qwen4](expert-pruning.md) |

Use `./cfllm -h` for commands, `./cfllm help run` for one command, and
`./cfllm help options` or `./cfllm help env` for overrides. Run examples
from the repository root. Relative model paths in a profile start at the
directory containing that TOML file.

## Experiments you can run

Check [which optimizations can change an answer](decisions.md#which-optimizations-change-the-answer).
The original runs include hardware, revisions, commands and raw data.

- [Refresh the README speed table](ai-benchmark.md) on your hardware.
- [Run tests and benchmarks](testing.md), compare [Chapel references](testing.md#chapel-and-numerical-references)
  or measure [conversation latency](testing.md#measure-a-conversation).
- [Jetson AGX Thor](qwen4-thor.md) — Qwen4 [speculation](speculation-thor.md),
  [layer costs](thor-layers.md), [reuse](thor-reuse.md), [routing](thor-routing.md) and [attention](attention-cuda-thor.md).
- [Apple M1 Max](parallelism.md#compare-coding-turns) — GPT-OSS coding turns.

## Engineering rules

For contributors and coding agents, start with the [source map](decisions.md#where-to-change-code).
Check the relevant profile in [etc](../etc), then read [MUST](rules/MUST.md)
and [DONT](rules/DONT.md) before changing a kernel, compiler or runtime path.
Use the [parallelism audit](parallelism.md) to trace dependencies and
[experiment log](rules/XP.md) to find earlier attempts. Record the test,
hardware and any paths you could not exercise.

## Roadmaps

The [plan](PLAN.md) separates shipped behavior from [proposed milestones](PLAN.md#delivery-order).
Design notes cover [server scheduling](server.md), [runtime ownership](runtime.md),
[memory and numerics](safety.md), [Chapel kernels](chapel.md) and
[CFabric compiler work](cfabric.md). Use the [user guides](#user-guides)
for runnable commands.

## Earlier designs

[Fab design](cfab/README.md) · [Prototype status](cfab/IMPLEMENTATION.md) ·
[Language comparison](cfab/cfllm.md) · [Syntax proposal](cfab/fablang.md) ·
[CPU projection measurements](cfab/bench/README.md). See the
[current language choices](PLAN.md#language-choices) for CFLLM.
