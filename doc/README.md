# CFLLM documentation

## User guides

| I want to… | Guide |
|---|---|
| Build CFLLM and try a prompt on CPU | [Getting started with TinyStories](getting-started.md) |
| Choose a CUDA or AMD HIP profile | [GPU inference and model files](gpu.md) |
| Check whether drafting speeds up my model | [Automatic speculative decoding](gpu.md#automatic-speculative-decoding) |
| Train and reload a CPU output adapter | [Fine-tuning](tune.md) |
| Run GLM-4.7-Flash or choose a GGUF under 32 GB | [Flash models on CPU and CUDA](flash.md) |
| Run GPT-OSS 20B on a Mac | [GPT-OSS on Apple silicon](gpt-oss.md) |
| Run Qwen4 on CPU or NVIDIA Jetson AGX Thor | [Qwen4 setup and tuning](qwen4.md) · [Metal index scoring](qwen4.md#index-scoring-on-apple-silicon) |
| Choose a profile, port, worker count or upstream | [Serving models](serving.md) |
| Stream replies, call tools or request JSON | [HTTP API](api.md) |

## Experiments you can run

- [Run tests and benchmarks](testing.md), compare [Chapel implementations](testing.md#chapel-and-numerical-references)
  or measure [chat latency](testing.md#measure-a-conversation).
- [Apple M1 Max measurements](parallelism.md) cover GPT-OSS on Metal,
  [coding conversations](parallelism.md#compare-coding-turns) and CPU/GPU waits.
- [Jetson AGX Thor results](qwen4-thor.md) cover Qwen4 throughput,
  [layer costs](thor-layers.md), [routing](thor-routing.md), [reuse](thor-reuse.md),
  [attention](attention-cuda-thor.md) and [speculative decoding](speculation-thor.md).

## Engineering rules

Read [MUST](rules/MUST.md) and [DONT](rules/DONT.md) before implementing a
kernel, optimizing a hot path or refactoring the compiler or runtime.
[XP](rules/XP.md) records measured results and failed experiments.

The [parallelism audit](parallelism.md) also maps dependencies across
Metal, CUDA and CPU kernels.

## Roadmaps

The [implementation plan](PLAN.md) and [delivery order](PLAN.md#delivery-order)
describe intended behavior. Use the [user guides](#user-guides) for
current features.

| Where to start | What to build first |
|---|---|
| [C server and scheduling](server.md) | Route a request to one of two providers, stream tokens and handle cancellation. |
| [Chapel models and kernels](chapel.md) | Express one decoder block and verify both a portable and a tiled projection. |
| [Target-dependent parallelism](chapel.md#target-dependent-parallelism) | Compare CPU and GPU schedules for prompt processing and single-token generation. |
| [C99 runtime](runtime.md) | Connect the network loop, read-only model mappings and device workers through a small C ABI. |
| [Memory and numerical safety](safety.md) | Reject invalid byte ranges, protect in-flight buffers and define arithmetic per operation. |
| [CFabric compiler](cfabric.md) | Make mixed builds reproducible, check ownership and lower the same operations to CPU and GPU targets. |

The plan also covers [model acquisition](PLAN.md#from-a-model-id-to-a-token),
[hardware and the Thor migration](PLAN.md#hardware-and-kernel-roadmap),
[fine-tuning](PLAN.md#fine-tuning) and [performance criteria](PLAN.md#how-to-earn-a-performance-claim).

## Earlier designs

The [Fab inference proposal](cfab/README.md) and [implementation notes](cfab/IMPLEMENTATION.md)
describe experiments with indexed expressions and scheduling. The original
[language comparison](cfab/cfllm.md) and [Fab syntax proposal](cfab/fablang.md)
record the alternatives considered. The [current language choices](PLAN.md#language-choices)
take precedence for CFLLM.
