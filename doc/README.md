# CFLLM documentation

Start with the [implementation plan](PLAN.md) and its [delivery order](PLAN.md#delivery-order).
The gateway can stream requests to a remote pool or run TinyStories locally.
Local inference can replace additional routes as each model passes the same
API and correctness tests.

The roadmaps describe intended behavior. The [experiments](#experiments-you-can-run)
below can run independently from the CFLLM repository root with CFabric in
`../cfabric`.

## Engineering rules

Read [MUST](rules/MUST.md) and [DONT](rules/DONT.md) before implementing a
kernel, optimizing a hot path or refactoring the compiler or runtime.
[XP](rules/XP.md) records measured results and failed experiments.

See the [inference wait and parallelism audit](parallelism.md) for per-kernel
limits, measured Metal timings and the CUDA and CPU dependency maps.

## Roadmaps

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

## Experiments you can run

The [Thor routing and verification results](thor-routing.md) include
paired HTTP samples, warm CUDA traces and offline assembly comparisons.
The [Qwen4 speculation measurements](speculation-thor.md) compare DFlash2
and MTP with their respective targets. The [attention measurements](attention-cuda-thor.md)
cover Chapel scoring, emitted instructions and GPU attention.

```sh
# Build the gateway and check Qwen4 kernels, routing and greedy verification.
make check

# Fetch the pinned TinyStories weights and tokenizer, then test offline decoding and HTTP.
make fetch-stories
make check-local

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

## Earlier designs

The [Fab inference proposal](cfab/README.md) and [implementation notes](cfab/IMPLEMENTATION.md)
describe experiments with indexed expressions and scheduling. The original
[language comparison](cfab/cfllm.md) and [Fab syntax proposal](cfab/fablang.md)
record the alternatives considered. The [current language choices](PLAN.md#language-choices)
take precedence for CFLLM.
