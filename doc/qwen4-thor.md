# Qwen4 throughput on Jetson AGX Thor

The [native decoder](../src/models/qwen4.c) executes all 40 target layers.
Its current fast path is one sequence using the Exuo snapshot, coherent
host mappings, CFabric-generated CUDA kernels and CPU control flow.
The live vLLM reference uses its own serving stack and DFlash2. CFLLM
currently commits one target token per forward pass.

## Reproduce

Build from the repository root with the sibling CFabric checkout. The
benchmark uses curl, jq and awk. It sends fixed prompts to the specified
loopback ports and leaves servers and caches running.

```sh
../cfabric/cfpkg build
make check-qwen4-cuda check-qwen4-prefill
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

## What to do next

1. **Find the first divergent logit.** Feed identical token IDs to both
   decoders, including the shared France prefix. Record top logits, their
   margins, selected expert IDs and per-layer errors. Compare the FP32
   activation path with the reference rounding and quantization choices.
   Preserve the scalar and CPU comparisons when changing kernels.
2. **Verify multiple rows in a single pass.** Extend the four-row prefill
   path to emit logits for every proposal. Group expert assignments by ID. Test widths 1, 2, 4 and 8 against serial
   teacher-forced logits, attention masks and recurrent state. Measure
   committed tokens per second including cache rollback. A loop around
   the current single-token step repeats all weight reads.
3. **Keep the recurrent and residual paths on device.** Replace per-kernel
   synchronization with stream dependencies and stable argument storage.
   Fuse normalization, gate mixing and residual updates where measured.
   Keep the top-k selection and sampled ID on the GPU until needed.
4. **Batch DFlash2 verification.** The optional `--dflash` path already
   proposes draft tokens and checks each against the greedy target in turn.
   Pass proposed IDs to the batched target verifier once it supports rollback.
   Commit accepted state only. Restore convolution history, recurrent state,
   PLE history and KV lengths at the first rejection. Measure draft time,
   verification time, accepted length and end-to-end output tok/s together.
   Validate against CFLLM greedy target-only output before measuring sampling.
