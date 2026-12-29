# Qwen4 layer costs on Jetson Thor

This study follows the [DFlash2 and MTP comparison](speculation-thor.md).
Use [layer timings](#where-the-time-goes) to locate a cost, then
[compare generated instructions](#compare-generated-gpu-instructions).
The [next experiment](thor-reuse.md) tests eight-row verification and
overlapping CPU work with CUDA launches.

## Paired HTTP results

From CFLLM `73ea4dd` with CFabric `dbed521f` to `712bae5` with `dcbb7043`,
the final build won five of five rounds for each configuration. Every
CFLLM pair produced identical text. These are short, warm, single-request
measurements. Clocks, peak memory and sustained concurrency were not measured.

| Profile | Baseline median (range), tok/s | Final median (range), tok/s | Change |
|---|---:|---:|---:|
| Exuo DFlash2 | 35.98 (35.13–36.19) | 37.19 (36.79–37.52) | +3.4% |
| Full MTP | 36.72 (36.37–36.89) | 38.05 (37.92–38.37) | +3.6% |

Run the two builds in separate terminals, setting PORT to 19961 for
baseline and 19962 for candidate. Run one configuration at a time.

```sh
./cfllm --cuda --dflash -p "$PORT" etc/qwen4-exuo.toml
# Or for the full checkpoint
./cfllm --cuda --mtp -p "$PORT" etc/qwen4.toml
# In another terminal
./tools/bench-qwen4.sh --pairs 19961 19962
```

[Samples in request order](thor-layer-samples.csv) include round zero,
excluded from medians. Each request used greedy `def fibonacci(n):`, four
prompt tokens, 48 output tokens and eight active experts. Each row below
compares adjacent builds independently. Small differences vary across runs.

| Experiment | Candidate | DFlash2 tok/s | MTP tok/s |
|---|---|---:|---:|
| chain | `17e7186` queue projections after mixer | 35.65 → 36.33 | 36.40 → 37.05 |
| packedtest | `7f20ed6` packed CPU normalization | 36.23 → 36.48 | 36.94 → 37.83 |
| widetest | `8e89b1e` paired activation reads | 36.23 → 36.34 | 37.27 → 37.33 |
| down | `712bae5` fixed down projection | 36.73 → 36.70 | 37.12 → 37.35 |

CFabric `25a127ef` recognizes the scaled residual pattern in shared C and
Chapel lowering. On ARM64, inspect `objdump -d --disassemble=cf_gemma_bf16
build/qwen4.o` for SHLL, SHLL2 and FMLA. Direct BF16 reads avoid expanding
8192 weights into FP32 scratch at each of 80 mixers, saving 2.5 MiB of
scratch writes per target forward.

CFabric `dcbb7043` adds optional `--gpu-inline-args`. With all kernels
passing slots by value, port 19962 beat the pointer ABI on 19961 in only
1/10 DFlash2 and 4/10 MTP pairs across inlinerun and inlinerev. The
[later per-kernel measurements](rules/XP.md#choose-cuda-launch-arguments-per-kernel)
support passing selected Qwen4 arguments by value.

## Where the time goes

Profile the baseline and `17e7186` separately. Repeat with `--no-dflash`.

```sh
nsys profile --sample=none --cpuctxsw=none --trace=cuda --export=sqlite \
  --output=dflash ./cfllm --cuda --dflash -n 48 run etc/qwen4-exuo.toml 'def fibonacci(n):'
```

Current builds name the embedded PTX entries automatically. Use
`python3 tools/thor-waits.py dflash.sqlite --decode` to show the largest
kernel costs and gaps after the first greedy head reduction. This tool
expects one CUDA stream and reports synchronization counts for the whole
trace, including prefill. Omit `--decode` to include prompt kernels.
For a long-lived server, use `-j 1` and check that the export contains
`CUPTI_ACTIVITY_KIND_KERNEL`. If stopping the server loses buffered
events, try `nsys profile --cuda-flush-interval=1000` and leave the
server running for another interval after the last request. Periodic
flushing can affect timings.

For repeated requests in one trace, use `--skip` and `--take` to isolate
a request before removing prefill. For example, an Exuo Tensor Core trace
with 140 startup packing kernels and 8,086 kernels per request used
`--skip 8226 --take 8086 --decode` for the second request. Check the
sequence first. Acceptance and prompt length can change the counts.
The tool labels packed mixer up, separate QKV and Z, and joined QKVZ
using the preceding kernel and grid size. It recognizes the two small
projections that can run between mixing and QKV. It also distinguishes
`split8` projections after DeltaNet, attention, the draft MLP and verifier
replay. An unrecognized launch retains the grid size.

The target QKV interval runs from the end of the grouped projection
to the start of attention. It includes `qrope` and any index scoring
kernels, with their device time shown separately. Compare the total
when moving work between CPU and GPU. Partial intervals at the edges
of a trace window are omitted.

Add `--waits` to match each `cuStreamSynchronize` to the last direct
launch on the same host thread. This needs CUDA API events in the
Nsight Systems runtime table. The tool uses correlation IDs because
the host can enter a wait before the last grid starts. Filtering selects
waits by that last grid and includes the entire host call. Graph
submissions and waits without a matching launch are excluded.

For adjacent grids with a matched wait and a new direct launch on the
same host thread, the report also splits the device gap at four points.
These are entry to and return from the wait, then entry to and return
from the launch. Each interval is clipped to the gap. A large interval
after the launch returned means the host already submitted that grid.
Check other GPU activity and scheduling before changing host code.

Host wait time overlaps GPU execution. The tail column counts only
the part of the call after the last grid finished. A single wait
can cover several kernels. Inspect the chain before attributing the
cost to the last kernel. Run `python3 tests/thor-waits.py` to check
the matching logic without a GPU.

For the earlier measurements below the profiling build renamed each PTX
entry from `cf_k_0` to a six-character name before loading. Count all rows in
`CUPTI_ACTIVITY_KIND_KERNEL` and `CUPTI_ACTIVITY_KIND_SYNCHRONIZATION`.
Launch counts were unchanged. DFlash2 went from 5981 to 4141 waits for
15363 launches. Target-only went from 11715 to 7875 for 30531 launches.
That saves two waits per layer across 23 and 48 target calls respectively.

The GPU keeps up to four mixed rows (32 KiB) through the next grouped
projection, returning only selected DFlash taps to the host. The trace
showed no explicit CUDA copies. Normalization, decay, routing, residuals,
RoPE and sampling still involve host work and shared memory traffic.

Sum kernel durations after the first peaks reduction through the final
kernel. Separate the vocabulary head by its 35686-block grid and the
small expert mix by its grid of at most 64 blocks. Times below are ms.
These cold traces include instrumentation overhead. Gaps include CPU work.

| Mode | Span | Kernel sum | BF16 projections | Gate/up | Down | Head | HC down |
|---|---:|---:|---:|---:|---:|---:|---:|
| DFlash2 before | 1693 | 1150 | 484 | 252 | 162 | 116 | 81 |
| DFlash2 after | 1730 | 1158 | 474 | 253 | 162 | 118 | 82 |
| Target before | 2046 | 1477 | 756 | 229 | 143 | 119 | 166 |
| Target after | 2035 | 1503 | 756 | 234 | 152 | 122 | 170 |

## Compare generated GPU instructions

```sh
make cfllm build/bench-qgpu
python3 tools/thor-codegen.py > build/codegen.csv
build/bench-qgpu build/cfabric.bin
```

The optional tool uses CUDA 13 NVCC, ptxas and cuobjdump for sm_110.
The current report includes an NVCC comparison for the BF16 weight
packer and a static HMMA instruction count for Tensor Core kernels.
Aligned and shifted loads can each have an HMMA instruction in the
binary even though a given tile uses only one of those loops.
[Static SASS counts](thor-codegen.csv) cover 20 embedded kernels and
seven NVCC adapters. Inspect `build/thor-codegen/*.sass` and `*.stats`.
The driver JIT can differ from offline assembly. Counts include alternate
paths and exclude NOPs. No spills were reported. The fixed down projection
removed a single-trip loop and alignment branch, cutting total slots
including padding from 296 to 248 at 40 registers.

On the final expert sources CFabric used 48 registers for gate/up against
NVCC's 56. Both used 40 for down. NVCC emitted fewer non-NOP instructions
(547 and 195 against 582 and 233). To time the same bodies in an isolated
second checkout of the same revision, build the benchmark there, then
replace only its two PTX files and rebuild the embedded header.

```sh
cp build/thor-codegen/{experts,expertdown}.ptx "$SECOND/build/"
make -C "$SECOND" build/bench-qgpu
"$SECOND/build/bench-qgpu" build/nvcc.bin
cmp build/cfabric.bin build/nvcc.bin
```

The isolated test ran in CFabric, NVCC, NVCC, CFabric order. Each process
reported three medians of seven groups of 24 completed calls after warmup.
The four-row, eight-expert results matched across all 262144 output bytes.
CFabric took 617.54, 614.78, 614.81, 635.30, 623.53, 622.39 µs (median
619.97). NVCC took 676.48, 676.58, 676.54, 677.09, 674.31, 674.26 µs
(median 676.51). This comparison covers only these two kernels together.

## Closing the gap

The live pair on 19969 and 8000 measured 37.51 versus 143.83 tok/s.
Every completion differed. The checkpoint, cache state and routing policy
of the running vLLM service were not independently matched. Three separate
vLLM metrics deltas showed 41/63, 36/77 and 35/84 accepted proposals.
Counters are server-wide. CFLLM's traced request accepted 28/63 across
nine blocks with 12 verifier tiles and ten target tail steps. At 100 tok/s
the entire 48-token budget is 480 ms. BF16 projections alone approached
that budget in the trace.

The requested ../../vllmthor checkout was absent. The local ../../vllmqwen
launcher and kernels/qwen4/tuning/THOR_LESSONS.md describe full decode
graphs, seven proposals, GPU n-grams and optional adaptive expert counts.
Keep all eight experts for exact comparisons. Prioritize these experiments.

1. Test one eight-row verifier against the two four-row tiles. Reuse weights
   across [parallel speculative positions](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/dflash/).
   Measure accepted tokens per target call and register pressure. Check
   every partial commit, KV, recurrent state, taps and logits against serial.
2. Keep router results and per-layer expert address tables on device.
   Benchmark grouped gate/up and down with selected IDs following
   [FlashInfer fused MoE](https://docs.flashinfer.ai/api/fused_moe.html).
   Measure actual memory bandwidth before choosing another weight layout.
3. Give each tile width stable buffers and try [CUDA Graphs](https://developer.nvidia.com/blog/?p=86845)
   on one uninterrupted layer segment using optional driver symbols.
   Compare GPU gaps and warm request times. Consider a
   [persistent kernel](https://arxiv.org/abs/2505.22758) only after measuring
   occupancy and synchronization on that segment.
