# Qwen4 throughput on Jetson AGX Thor

The [native decoder](../src/models/qwen4.c) executes all 40 target layers.
Its current fast path is one sequence using the Exuo snapshot, coherent
host mappings, four CFabric-generated CUDA kernels and CPU control flow.
The live vLLM reference uses its own serving stack and DFlash2. CFLLM
currently commits one target token per forward pass.

## Reproduce

Build from the repository root with the sibling CFabric checkout. The
benchmark uses curl, jq and awk. It sends fixed prompts to the specified
loopback ports and leaves servers and caches running.

```sh
../cfabric/cfpkg build
make check-qwen4-cuda
./cfllm --cuda -p 8184 etc/qwen4-exuo.toml
# In another terminal, with an existing vLLM Qwen4 reference on 8000
./tools/bench-qwen4.sh 8184 8000
```

The client divides the actual completion token count by HTTP elapsed time.
The server also reports prompt tokens through the first generated token
(prefill) and subsequent generated tokens divided by the interval from first
to last generated token (decode). Decode is undefined for fewer than two
outputs. Use the client number for comparisons between servers.

## Measured output tok/s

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
2. **Verify multiple rows in a single pass.** Implement a bounded row batch
   for prefill and verification. Reuse dense weights across rows and group
   expert assignments by ID. Test widths 1, 2, 4 and 8 against serial
   teacher-forced logits, attention masks and recurrent state. Measure
   committed tokens per second including cache rollback. A loop around
   the current single-token step repeats all weight reads.
3. **Keep the recurrent and residual paths on device.** Replace per-kernel
   synchronization with stream dependencies and stable argument storage.
   Fuse normalization, gate mixing and residual updates where measured.
   Keep the top-k selection and sampled ID on the GPU until needed.
4. **Wire in DFlash2.** Consume the target hidden-state taps, implement the
   draft forward pass, and pass proposed IDs to the batched target verifier.
   Commit accepted state only. Restore convolution history, recurrent state,
   PLE history and KV lengths at the first rejection. Measure draft time,
   verification time, accepted length and end-to-end output tok/s together.
   Validate against CFLLM greedy target-only output before measuring sampling.
