# Qwen4 speculative decoding on Thor

## Full Qwen4 with CUDA DFlash2

On Jetson AGX Thor, CFLLM `64abc5e` and CFabric `5655b109c`, one client
sent 48-token greedy completions to three warm servers, one worker each.
The full RadixArk target used FP32 projection inputs, 82% expert mass and
all 248,320 output tokens. The earlier DFlash2 binary at `1bc2143` used
its original 65,536-row draft budget. The new one used 32,768 rows.
Round zero warmed every prompt. The request order reversed between
measured rounds. Each mode returned the same text and token count for
every request, including warmup.

| HTTP output tokens/s | Plain Qwen4 | Earlier DFlash2 | Updated DFlash2 |
|---|---:|---:|---:|
| Round 1 | 32.06 | 42.30 | 68.10 |
| Round 2 | 21.05 | 28.44 | 49.26 |
| Both rounds | 25.42 | 34.01 | 57.17 |

Each combined rate divides 960 generated tokens by total request time,
including prompt processing. All modes slowed in the second round. Across
the suite the updated path achieved 2.25× plain Qwen4 and 1.68× the
earlier DFlash2. Gains varied by prompt. The C `main` continuation rose
from 24.75 to 54.25 tokens/s, while quicksort went from 87.82 to 84.38.

The largest gain came from waiting eight verifier tiles before switching
to serial generation. In a separate warm pass with the same 65,536-row
budget, the ten prompts took 11.11 seconds with the old fallback and
7.05 seconds with the updated schedule and queued output projections.
The smaller draft budget preserved 336 accepted proposals out of 863
and reduced drafting from 5.30 to 4.54 ms per block on that pass.
The verifier still took about 38 ms per tile. The budget can change
acceptance, especially when the prompt spans multiple languages.

Run the suite from the repository root. Omit the second command unless
you have saved a comparison binary. The script starts local servers,
checks the chosen decoder, emits per-request hashes and returns a
nonzero status on a mismatch. Add `--tensor-cores` to test packed inputs
for every server in the comparison.

```sh
python3 tools/bench-dflash-cuda.py
python3 tools/bench-dflash-cuda.py --baseline /path/to/old/cfllm --baseline-vocab 65536
make check-dflash-window check-qwen4-cuda check-qwen4-tiles
```

## Earlier code completions

These early greedy code-completion tests paired Exuo with DFlash2 and
the full checkpoint with MTP. Both [current four-worker profiles](qwen4.md)
use DFlash2. Each historical pair held the target, vocabulary, eight-expert
routing and prompt fixed. The two targets differ, so the results cannot
rank the draft algorithms independently.

See the [layer profile and compiler comparison](thor-layers.md) for subsequent
paired runs, GPU waits, disassembly and verification costs.

## Delivered tokens

CFLLM `e4c450a`, CFabric `17304c72`, Jetson Thor, one request in flight.
The prompt was `def fibonacci(n):` (four tokens). Each server produced
48 tokens at temperature zero. The servers alternated order on loopback.
Round zero warmed both processes. The following five rounds gave these
medians, with the HTTP minimum and maximum in parentheses.

| Target and mode | HTTP output tok/s | Server prefill tok/s | Server decode tok/s | Faster pairs |
|---|---:|---:|---:|---:|
| Exuo alone | 28.32 (27.65–28.67) | 61.91 | 28.81 | |
| Exuo with DFlash2 | 34.74 (34.00–35.56) | 57.70 | 35.86 | 5/5 |
| Full alone | 26.39 (25.46–26.98) | 61.44 | 26.81 | |
| Full with MTP | 35.97 (35.28–36.41) | 57.31 | 37.21 | 5/5 |

Text matched the respective target byte for byte in every pair. HTTP
throughput includes prompt processing and delivery. Server decode starts
after token one. The harness does not isolate first-byte latency, peak memory
or the time to load a process. These are short, warm completions on shared
hardware with clocks left under system control. At 100 tok/s the complete
request would have to finish in 480 ms. The median MTP verification time
alone was 1,087.7 ms.

The [raw samples](speculation-thor.csv) also include an earlier run at
`24c6bcf` with CFabric `a17eba43` (now `e039f0cc`) on a busier system.
Exuo went from 12.44 to 22.52 median HTTP tok/s (four wins) and full from
12.03 to 19.03 (three wins). Text matched in every pair. Compare modes
within each run. Load and code both changed between runs.

## What the verifier committed

- DFlash2 proposed 63 IDs in nine blocks. Twelve tiles yielded 28 matches,
  six corrections and three bonuses. The last group of four tiles triggered
  target-only fallback for ten steps. With the initial token this gives 48.
  Median draft, verification and serial times were 160.3, 787.3 and 350.7 ms.
- The full target has one trained MTP layer. It accepted all 23 single
  proposals on this prompt. Each two-row verification returned a bonus.
  Token one and the final serial step bring the count to 48. Median draft,
  verification and serial times were 138.1, 1,087.7 and 37.3 ms.
- Acceptance depends on the prompt. In a separate test, the shipped
  one-proposal strategy accepted 15/15 guesses on code and 8/11 on
  `One surprising thing about a warm ocean is`. An experimental recursive
  three-proposal version accepted 5/12 and 4/12 before fallback. Only the
  single-proposal strategy ships.
- CPU verification is serial. A six-token CPU check on the full profile
  matched exactly at 2.23 output tok/s for the target and 2.09 with MTP.
  Leave speculation off on CPU when latency matters.

MTP pairs four 2,048-component target streams before the final mixer with
the next token embedding. Prefill computes only the prediction layer's KV
rows. A tool prefix ends one tile before the shifted input would cross the
cache boundary. The cached state retains that tile's target streams. On
reuse the prediction layer finishes the tile with the current request's
token. The HTTP cache test reused 196 of 211 prompt tokens, then evaluated
15. Changing a tool name forced prefill of the entire template.

## Isolated CUDA measurements

The [kernel samples](speculation-kernels-thor.csv) use synthetic data.
Times in microseconds include projection, selection where applicable and
synchronization. Both paths use CUDA projection. The earlier head path
scans all scores on the CPU. The new path reduces 512-score slices on
CUDA and merges maxima on the CPU. DFlash2 uses these maxima to skip
slices that cannot improve its 16 candidates. The full logits remain
available to the sampler.

| Operation | Baseline median µs | Optimized median µs |
|---|---:|---:|
| Eight BF16 MTP gate/up matrices, 1024 × 2048 | 177.0 | 155.9 |
| Eight BF16 MTP down matrices, 2048 × 512 | 151.4 | 76.2 |
| Four head rows, 142742 scores each | 6814.4 | 2873.1 |
| Two head rows, 248320 scores each | 8589.5 | 5699.3 |

The bank test at `89f40fd` alternated order for 64 iterations per run,
five runs. It checks every output bit, the guard element and invalid expert
IDs. The head test at `add6716` alternated order for 16 iterations per run,
three runs. It checks tied maxima and invalid logits. Both used the sibling
compiler with the Chapel reduction changes.

Offline CUDA 13 assembly for `sm_110` at `e4c450a` used 39 registers for
`mtpbank` and 20 for `peaks`, with zero stack bytes and zero spills. The
bank loop contains eight FFMA instructions. The two warp reductions in
`peaks` use ten butterfly shuffles in total. The runtime driver can schedule
the embedded PTX differently. See [CPU and CUDA disassembly](attention-cuda-thor.md)
for the shared attention and scoring kernels.

## Reproduce

Run the two Exuo servers in separate terminals. Wait for both to listen
before invoking the benchmark from the third terminal. These commands
restore the eight-expert policy and full draft vocabulary used here.
Both shipped profiles now enable DFlash2, so the full model baseline
also needs `--no-dflash`.

```sh
./cfllm --no-tensor-cores --no-expert-mass --no-dflash -p 19901 etc/qwen4-exuo.toml
./cfllm --no-tensor-cores --no-expert-mass --draft-vocab 142742 -p 19902 etc/qwen4-exuo.toml
./tools/bench-qwen4.sh --pairs 19901 19902
```

Stop those two processes and repeat with the full model.

```sh
./cfllm --no-expert-mass --no-dflash -p 19901 etc/qwen4.toml
./cfllm --no-expert-mass --mtp -p 19902 etc/qwen4.toml
./tools/bench-qwen4.sh --pairs 19901 19902
```

Run the kernel and parity tests independently of the benchmark.

```sh
make check check-qwen4-cuda check-qwen4-verify check-dflash-window
./build/qwen4-cuda-test --bench-mtp
./build/qwen4-cuda-test --bench-head
./tests/dflash.sh --cuda
make check-qwen4-mtp
./tests/dflash-http.sh --cuda
./tests/dflash-http.sh --cuda etc/qwen4.toml --mtp
./tests/dflash-cache.sh
./tests/dflash-cache.sh etc/qwen4.toml --mtp
```

The optional offline inspection uses the CUDA toolkit. The application
build and runtime require no CUDA toolkit.

```sh
for k in mtpbank peaks
do
    ptxas -arch=sm_110 -v build/$k.ptx -o build/$k.cubin
    cuobjdump -sass build/$k.cubin >build/$k.sass
done
```

## Compiler and runtime retest

The [retest samples](speculation-retest-thor.csv) compare CFLLM `e4c450a`
with CFabric `17304c72` against CFLLM `73ea4dd` with CFabric `dbed521f`.
Use the same benchmark above with both servers speculating, then swap
the port arguments for the second pass. Exclude round zero in each pass.

| Method | Previous median tok/s | New median tok/s | New wins | Median paired change |
|---|---:|---:|---:|---:|
| DFlash2 | 35.37 | 35.57 | 6/10 | +0.55% |
| MTP | 35.835 | 36.14 | 8/10 | +0.76% |

These small changes overlap run-to-run variation. All 20 PTX files matched
byte for byte. ARM64 cf_qscore uses four vector accumulators per dot instead
of two, but this four-token prompt never activates sparse scoring.
A separate five-pair run on the new build measured 28.29 to 35.43 tok/s
for Exuo with DFlash2 and 26.47 to 36.51 for full with MTP. All paired
responses matched byte for byte.
