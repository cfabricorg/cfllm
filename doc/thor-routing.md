# Qwen4 expert reuse and DFlash verification on Jetson AGX Thor

This follow-up to [the stream timing study](thor-reuse.md) compares
[grouped expert work and verification](#where-the-savings-came-from)
and [CUDA replay](#waits-and-replay). The runs used eight experts.
Check [current routing defaults](qwen4.md#expert-routing-and-precision)
before comparing a new build with these numbers.

## Results

A single loopback client sent a four-token prompt, `def fibonacci(n):`, and
requested 48 tokens at temperature zero. Both builds returned 48 tokens and
identical text in every completed CFLLM pair. The [raw HTTP samples](thor-routing-samples.csv)
include round zero for warmup. The table shows medians and ranges over
five subsequent pairs with alternating request order. Each candidate won
all five pairs. Timing includes prefill and HTTP delivery. Clocks and competing system activity were uncontrolled.

| Workload | Baseline | Candidate | Median change |
|---|---:|---:|---:|
| Exuo DFlash2 | 40.29 (39.09–40.51) tok/s | 53.35 (52.74–54.07) tok/s | +32.4% |
| Full MTP | 39.42 (38.58–40.03) tok/s | 42.60 (41.50–43.10) tok/s | +8.1% |
| Exuo, 128 input tokens and one output | 1,403 (1,383–1,410) ms | 1,064 (1,057–1,071) ms | −24.2% |

The `full` series compares `fe80007` with `4b39bf3`, both built with
CFabric from the `2d9dbc376` checkout. The `final128` prompt test used
`d292b11`, before the replay change. One output needs no verification.
One earlier `full` comparison stopped when the baseline reported CUDA
error 700 on a DFlash request. The cause remains unknown. The CSV keeps
the three completed pairs as `failed-original`. Both processes were
restarted for the complete series.

In a separate run against the existing vLLM service on port 8000, CFLLM
on 19969 delivered **53.15 tok/s** and vLLM delivered **136.08 tok/s**.
All six pairs had different text. Checkpoint, prefix reuse, output IDs
and routing policies were not controlled across services. The gap remains
large, including against the 100 tok/s target.

Build each revision with `make -j5 cfllm`. Start the same mode in each
checkout with `PORT=19961` for the baseline and `PORT=19962` for the
candidate. Run one pair of servers at a time.

```sh
./cfllm --cuda --dflash -p "$PORT" etc/qwen4-exuo.toml
# For the MTP comparison use this command instead
./cfllm --cuda --mtp -p "$PORT" etc/qwen4.toml

# From another terminal
./tools/bench-qwen4.sh --pairs 19961 19962
./tools/bench-qwen4.sh --pairs 19961 19962 1 "$(printf ' the%.0s' $(seq 1 128))"
```

## Where the savings came from

The following measurements isolate successive changes. Each series starts
fresh, so the gains do not add.

| Series | Change | Warm medians |
|---|---|---|
| widthrun | `ee07531` reads BF16 matrices once at widths 5, 6 and 7 | DFlash 40.15 → 39.72 tok/s |
| pairrun | `7c1b68b` shares packed weights across up to two matches | DFlash 41.04 → 43.98, MTP 39.73 → 42.91 tok/s |
| quadrun, quad128 | Four-slot prototype behind `600fb2f` | DFlash 43.36 → 44.30, MTP 42.96 → 42.99 tok/s, 128-input latency 1,139 → 1,076 ms |
| widepairs | `d292b11` chooses between one wide check and two short checks | DFlash 44.34 → 53.14 tok/s |
| final | Cumulative through `d292b11` | DFlash 39.65 → 53.95, MTP 39.74 → 42.54 tok/s |
| replayrun | `4b39bf3` stores recurrent updates on device | DFlash 52.95 → 52.40, MTP 41.52 → 41.63 tok/s |

### Route overlap

A separate instrumented run counted active IDs per layer before grouping.
Exclude the 40 prefill layers and any serial tail. For the four-row DFlash
verifier, 15,360 selections formed 6,217 singletons, 1,994 pairs, 877 triples
and 631 groups of four. One warp per group and output channel makes
9,719 weight traversals per channel, **36.7% fewer**. Two-row MTP had
8,736 singletons and 2,992 pairs, saving **20.3%** of 14,720 traversals.
These counts describe logical work. Caches and scheduling affect DRAM
traffic and elapsed time.

A host pass over at most 64 slots indexes the 256 experts. The resulting
32-bit descriptors live in the layer's launch storage through completion.
Each warp loads and unpacks a stripe once. A triple repeats its last input
in the fourth accumulator and suppresses that store. The down projection
uses the same descriptors. Each output goes to its original rank so the
mixture preserves FP32 accumulation order. Unaligned and serial inputs
retain their original paths. Tests compare all routed slots to independent
one-token results and poison skipped ranks.

### Draft confidence and fallback

DFlash already computes 16 corrected scores at each of seven positions.
The Chapel width kernel multiplies the maximum softmax share over the
first four positions. Only a match through the fourth would need another
pass. At a product of at least 0.6 a fresh full draft gets one eight-row
check, including the anchor. Other drafts use up to four rows per pass.
The target still chooses every token.

An instrumented six-prompt run allowed up to 96 outputs and disabled
serial fallback to observe later guesses. Of 147 blocks, 141 had all
seven proposals. The first four matched in 33 of 36 full blocks at or
above 0.6 and in 2 of 72 below 0.2. These are calibration samples from
one checkpoint. Confidence is a scheduling heuristic. It does not imply
a correctness guarantee or calibrated full-vocabulary probability.

The `wide` and `variable` rows in the CSV are exploratory pairs. Their
round numbers identify prompts in the list below. The first pair was
cold. A prototype that also capped uncertain checks at two rows cut the
counting case from 54.12 to 28.79 tok/s. Four short checks triggered the
serial fallback before the repetitive portion. The two-row cap was discarded.

1. `def fibonacci(n):`
2. `Here is a short poem about the sea:`
3. `Explain how a solar eclipse works in simple terms.`
4. `int main(int argc, char **argv) {`
5. `The largest planet in our solar system is`
6. `Print the numbers from one to one hundred, separated by commas.`
7. Repeat the first prompt.

## Waits and replay

[Three warm traces per build](thor-routing-traces.csv) follow the
[two-call profiling procedure](thor-reuse.md#where-the-stream-waits).
The earlier baseline `fe31ffd` has the same code as `fe80007`. The two
calls in each trace had identical kernel names and grid sizes. Counts
include prompt work. Times cover decode after the second request's first
greedy head reduction. Each column gives its own median in milliseconds.

| Build | Kernels | Synchronizations | Span | Kernel time | Gaps | BF16 excluding head | Head | Routed gate/up | Routed down | Delta convolution |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 16,884 | 2,332 | 1,137.1 | 1,046.1 | 91.4 | 425.5 | 106.1 | 249.1 | 110.0 | 9.0 |
| Adaptive verifier | 9,808 | 1,524 | 870.4 | 797.1 | 73.3 | 321.8 | 86.4 | 134.2 | 104.1 | 40.5 |
| Device replay | 9,808 | 1,524 | 874.1 | 773.2 | 88.9 | 331.4 | 88.3 | 134.3 | 104.1 | 2.5 |

The baseline needed nine draft blocks, 12 target tiles and ten serial
steps. Adaptive verification used eleven draft blocks and 12 target tiles
without serial steps. Most of the gain came from doing less kernel work.
The gaps include host computation, memory faults and scheduling.

With host replay, convolution time varied from 8.1 to 51.0 ms across
the three traces. The DeltaNet warp now writes its own decay alongside
the update, so the CUDA worker can keep all replay records on device.
The allocation grows on demand from 1.64 MiB for one tentative row to
11.51 MiB for seven across 30 layers. It stays allocated for reuse. The
PLE snapshot stays on the CPU. Convolution measured 2.51–2.65 ms after
the change. Overall HTTP throughput in the isolated comparison remained
close. One device-replay trace spent 295 ms in grouped gate/up and the
others spent about 134 ms. The outlier remains in the data.

## Assembly and remaining costs

Run `python3 tools/thor-codegen.py` after building. The [offline SASS
comparison](thor-routing-codegen.csv) uses the same kernel bodies and
launch ABI with CFabric or NVCC, then ptxas for SM 110. The grouped
gate/up path uses 72 versus 78 registers and the down path uses 56 in
both builds. Both have zero spill bytes. CFabric emits more static
instructions for the grouped paths. Static counts include mutually
exclusive branches and cannot measure execution time. These tools are
only for analysis. The executable links libc and libm and opens the
installed CUDA driver dynamically.

The isolated seven-row, 142,742-entry vocabulary benchmark
(`./build/qwen4-cuda-test --bench-head`) measured 5.145, 3.558, 3.481 and
5.079 ms in baseline, candidate, candidate, baseline order. The first
end-to-end comparison did not show a speedup for that change alone.

The final traces still spent about 420 ms on BF16 projections including
the head and 238 ms on routed weights. Even eliminating every gap would
leave more than the 480 ms budget for 48 outputs at 100 tok/s. The next
high-value comparison is a tiled BF16 projection with a separate check
of FP32 reduction order, followed by profiling grouped expert loads on
routes with few collisions. Track useful accepted rows and cold requests
alongside kernel times.

## Verification

The final build passed the following tests on Thor.

```sh
make check check-local check-stories-cuda check-qwen4 check-qwen4-cuda
make check-qwen4-verify check-qwen4-prefill check-dflash-window check-qwen4-mtp
./tests/dflash.sh --cuda
./tests/dflash.sh --cuda etc/qwen4-exuo.toml --expert-mass 82
./build/qwen4-prefill-test "$HOME/.cache/vllmqwen/qwen4-exuo/target" --cuda --boundary
python3 tests/check-parallelism.py
```

For the verifier, the replay allocation grows from two to four to eight
input rows. The test then shrinks the stride, checking every possible
commit length against serial logits, taps, convolution and recurrent
state, live KV and the PLE ring. At a 48-token limit, DFlash matched
target-only text on the code and counting prompts and on
`The scientist looked up and saw`. The last prompt stopped at 26 tokens.
A single fresh HTTP worker also completed 24 requests, cycling through
limits of 5, 48, 7, 32, 9 and 16 four times. Each repeated response
matched its first completion byte for byte.
