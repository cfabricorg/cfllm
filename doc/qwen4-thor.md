# Qwen4 throughput on Jetson AGX Thor

The [native decoder](../src/models/qwen4.c) executes all 40 target layers.
Its current fast path is one sequence using the Exuo snapshot, coherent
host mappings, CFabric-generated CUDA kernels and CPU control flow.
The live vLLM reference uses its own serving stack and DFlash2. CFLLM
uses the target alone by default. The optional greedy DFlash2 path can
commit up to four positions per CUDA verification pass.

## Reproduce

Build from the repository root with the sibling CFabric checkout. The
benchmark uses curl, jq and awk. It sends fixed prompts to the specified
loopback ports and leaves servers and caches running.

```sh
../cfabric/cfpkg build
make check-qwen4-cuda check-qwen4-prefill check-qwen4-verify
./tests/dflash.sh --cuda
./cfllm --cuda -p 8184 etc/qwen4-exuo.toml
# In another terminal, with an existing vLLM Qwen4 reference on 8000
./tools/bench-qwen4.sh 8184 8000
```

The client divides the actual completion token count by HTTP elapsed time.
The server also reports prompt tokens through the first generated token
(prefill) and subsequent generated tokens divided by the interval from first
to last generated token (decode). Decode is undefined for fewer than two
outputs. Use the client number for comparisons between servers.

## Native prefill and sampled decoding

On Thor with the Exuo snapshot, the following medians cover three trials
per path. Each row measures a separate change. Device load can affect results.

| Workload | Before, tok/s | After, tok/s |
|---|---:|---:|
| Warm 16-token prefill, serial vs four-row CUDA projections | 19.45 | 28.95 |
| Sampled decode, full sort vs bounded top-k | 13.05 | 17.08 |
| Same sampled run, output including prefill | 11.01 | 13.81 |

`make check-qwen4-prefill` compares consecutive prompt positions with
single-token teacher forcing in the same process. It times evaluation through
the final logits, excluding tokenization and state allocation. It compares all
logits and persistent state after each chunk, and checks draft features for
chunks of one to four positions. For CPU coverage, run
`./build/qwen4-prefill-test "$HOME/.cache/vllmqwen/qwen4-exuo/target"`.
The four-row kernel shares BF16 weights. Routed experts and recurrent
updates still run in sequence for each token.

The sampling comparison alternated builds of `1ff740c` and `c902941`.
Copy `etc/qwen4-exuo.toml` to `build/sample.toml` and set temperature to
0.8, seed to 42, top_k to 20 and top_p to 0.95 in the sampling section.
Run `./cfllm --cuda -n 32 run build/sample.toml 'The capital of France is'`.
All six continuations matched byte for byte. Greedy decoding skips this
selection step. Setting top_k to zero retains the full vocabulary sort.

## Earlier HTTP baseline before batched prefill

One warm sequential pass on 2026-12-28 with the Exuo profile on both
servers, temperature zero, no cache resets and no other benchmark clients
started by this script. The model was already loaded. These numbers include
prompt processing and transport. They describe this run only.

| Case | Input | Output | CFLLM output tok/s | vLLM output tok/s | CFLLM decode tok/s |
|---|---:|---:|---:|---:|---:|
| France | 5 | 12 | 11.91 | 66.05 | 18.44 |
| France repeated | 5 | 12 | 14.42 | 59.37 | 19.07 |
| Poem | 9 | 48 | 16.10 | 64.10 | 18.68 |
| Fibonacci | 4 | 48 | 17.35 | 129.06 | 18.37 |
| Planet | 8 | 48 | 16.32 | 86.76 | 18.68 |
| Fibonacci repeated | 4 | 48 | 17.20 | 135.24 | 18.18 |

Every pair of complete continuations differed. For the France case both
began with “ Paris. The capital of France is not” before choosing different
cities. This comparison measures throughput under the same request settings.
It does not establish model parity, isolate GPU kernel speeds or quantify
the benefit of speculation. Cold weights and unseen expert routes can reduce
throughput substantially. Repeat across fresh processes and report medians
before treating a difference as a regression.

## DFlash2 verification

The [draft](../src/models/dflash.c) uses the matching five-layer BF16
checkpoint, the target embedding and the target vocabulary head. The
configured target IDs 19, 23, 27, 31 and 35 supply the **next** attention
inputs at layers 20, 24, 28, 32 and 36. Each position contributes five
2,048-element streams to the context projection. Draft KV is per request.
The model sees one committed anchor followed by at most seven mask tokens.
Its grouped convolutions, causal attention and SwiGLU produce a candidate
set for each mask. The greedy selector scores the top 16 with the actual
predecessor token.

The [generation loop](../src/models/qgenerate.c) lets the target decide
every output ID. CPU verification and CUDA tails advance one position at
a time. Each full CUDA tile consumes an anchor and three guesses and
produces four predictions. At the first disagreement, emit the correction
and discard the unverified suffix. On a full match, the fourth prediction
can verify another guess or supply a bonus. The output budget, context
boundary and both stop tokens still apply.

One scratch state handles tentative DeltaNet steps across all 30 recurrent
layers. The anchor is committed immediately. A bounded record supplies the
accepted updates for replay. Rewind the PLE ring and previous token IDs on
rejection. KV slots beyond the committed length stay invisible and are
overwritten on reuse. Draft and target share four rows of logits. The
[forced-rejection test](../tests/qwen4-verify.c) checks predictions, logits,
taps, live KV, recurrence, convolution history and PLE against serial steps.

Use these commands for paired local measurements. The server accepts the
same flag. Positive temperatures with more than one candidate bypass the
greedy verifier.

```sh
./cfllm --cuda -n 32 run etc/qwen4-exuo.toml 'def fibonacci(n):'
./cfllm --cuda --dflash -n 32 run etc/qwen4-exuo.toml 'def fibonacci(n):'
./cfllm --cuda -n 24 run etc/qwen4-exuo.toml 'The capital of France is'
./cfllm --cuda --dflash -n 24 run etc/qwen4-exuo.toml 'The capital of France is'
```

### Paired results on Exuo

[Raw samples](dflash-thor.csv) cover one request at a time at CFLLM
`f7f4189` with CFabric `7a487ba8`. Each prompt had one discarded warmup
pair, followed by five pairs of fresh processes alternating which mode ran
first. Every pair produced identical output bytes. The table shows medians
in tokens/s. Output includes prefill. Both rates exclude model loading.
These are CLI measurements, separate from the server comparison above.

| Prompt | Generated | Decode, target | Decode, DFlash2 | Output, target | Output, DFlash2 |
|---|---:|---:|---:|---:|---:|
| Fibonacci | 32 | 16.95 | 19.65 | 14.19 | 16.14 |
| France | 24 | 11.28 | 13.45 | 9.21 | 11.04 |

The system was shared, clocks varied, and local checks overlapped the
last France pair. DFlash2 decode ranged from 5.80 to 19.93 tokens/s on
Fibonacci and 4.27 to 14.38 on France. It won three of five pairs per
prompt. Repeat on an idle device before using these differences for
dispatch decisions. The measurements predate further expert batching.

On Fibonacci, 25 of 36 proposals were accepted. Three corrections, three
bonuses and the token predicted at prefill account for the rest. The
median target verification time was 1,435.6 ms and the median draft time
was 148.1 ms, including accepted context updates. To reach 200 decode
tokens/s the entire 31-token interval after prefill must fit in 155 ms.
The current implementation misses that budget even with free drafting.

## What to do next

1. **Find the first divergent logit.** Feed identical token IDs to both
   decoders, including the shared France prefix. Record top logits, their
   margins, selected expert IDs and per-layer errors. Compare the FP32
   activation path with the reference rounding and quantization choices.
   Preserve the scalar and CPU comparisons when changing kernels.
2. **Share routed weights across rows.** Group expert assignments by ID.
   Test widths 1, 2, 4 and 8 against serial
   teacher-forced logits, attention masks and recurrent state. Measure
   committed tokens per second including cache rollback. A loop around
   the current single-token step repeats all weight reads.
3. **Keep the recurrent and residual paths on device.** Replace per-kernel
   synchronization with stream dependencies and stable argument storage.
   Fuse normalization, gate mixing and residual updates where measured.
   Keep the top-k selection and sampled ID on the GPU until needed.
4. **Choose verification width from measured costs.** Compare actual
   committed tokens per millisecond at each width. Include the draft,
   correction and replay costs. At a goal of 200 tokens/s, a four-row
   verification tile has at most 20 ms including its share of drafting
   and delivery. A typical tile with three commits has only 15 ms.
