# Radeon RX 6800

## Inkling 2 Mini SQ15 on RX 6800

CFLLM can serve the [SC117 abliterated SQ15 pack](https://huggingface.co/SC117/Inkling-2-Mini-abliterated-Strata)
through a local Strata engine. Strata handles all Inkling inference. CFLLM
passes the JSON body and streamed replies through unchanged. The native CFabric kernels below apply to Qwen4.

If Strata already serves that model on loopback port 8102, run
`./cfllm etc/inkling-sq15.toml`. Change `upstream_ports` for another port.
To measure the current server directly, use its port and model ID from
`/v1/models` (the example uses the SC117 config).

```sh
python3 tools/inkling.py --running-port 8102 --model-id inkling-2-mini-sq-15-abliterated
```

To start both processes together on Linux, first install the
[Strata HIP runtime](https://github.com/Niko1221/Strata/blob/main/docs/AMD_HIP.md)
and the [Inkling engine component](https://github.com/Niko1221/Strata/blob/main/docs/MODELS.md#inkling-2-mini).
Use Strata's Python environment. The RX 6800 package is experimental.
Set these paths for your installation, then run from the CFLLM root.

```sh
make
export STRATA_DIR=/path/to/Strata
export STRATA_PYTHON=/path/to/strata-environment/bin/python
model=/path/to/Inkling-2-Mini-SQ-15-abliterated.strata
python3 tools/inkling.py "$model" --fetch-tokenizer --verify --check
python3 tools/inkling.py "$model"
```

Without a local pack, `python3 tools/inkling.py --fetch` downloads the
14.35 GB model and tokenizer under `build/models`, verifies SHA-256 and
starts both processes. For an existing file, normal startup checks size,
the 4 KiB header and all five adjacent `strata-tokenizer` files.
Use `--verify` to recheck the full checkpoint. The launcher defaults to
text only, 8192 tokens, one slot, FP8 KV and drafting off. Set
`--context N` to change capacity. Query the gateway from another terminal.

```sh
curl -sS http://127.0.0.1:8181/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini-sq-15-abliterated","messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

### Tune DFlash 2 on the RX 6800

Stop any server using port 8102. To measure and then serve the selected
configuration, run

```sh
python3 tools/inkling.py "$model" --fetch-draft --tune
```

Add `--bench` to print the selected flags and exit. The tuner holds KV
precision and context fixed. It times drafting off, adaptive drafting and
fixed windows of 2, 4 and 7 proposals using the HIP engine's
[`STRATA_INK_DFLASH2_FIXED` setting](https://github.com/Niko1221/Strata/blob/main/engine/src/inkling2/hip/ink_hip_backend.hip.cpp).
A fixed window is an upper bound near the end of a response. Each trial
starts a fresh engine. Expect up to seven starts before serving.

The tuner checks the difference in Strata's draft counters across the
three measured prompts. It excludes runs without proposals, concurrent
requests, changed messages or different completion lengths. It repeats
the fastest eligible configuration and the baseline in reverse order.
Both median decode gains must reach 3% to enable drafting. The comparison
covers these prompts only. Run again for a different KV format or context.
To reuse a result, pass its printed flags, for example
`--draft dflash2 --draft-width 4`. No machine-wide settings are changed.

### Compare single-stream decode

Stop the resident server before these trials. Each starts a fresh engine,
warms it, measures three greedy responses of up to 192 tokens and exits.
The optional [DFlash 2 sidecar](https://huggingface.co/strata-engine/Inkling-2-Mini-DFlash2)
adds 552 MB on disk. Check the engine log for actual drafting and expert
residency. Strata can disable speculation when memory is tight.

```sh
python3 tools/inkling.py "$model" --bench --kv fp8
python3 tools/inkling.py "$model" --bench --kv fp16
python3 tools/inkling.py "$model" --bench --kv fp8 --fetch-draft --draft dflash2
python3 tools/inkling.py "$model" --bench --kv fp16 --draft dflash2
```

Repeat in reverse order. Compare message hashes and completion counts
before interpreting changes in speed. KV precision can change answers.
Server decode timing counts completion tokens including hidden reasoning.
The end-to-end rate includes prompt processing and transport. A goal of
50 tok/s requires 20 ms per token, down from 31.25 ms at 32 tok/s.
No RX 6800 results have been measured here.

## Qwen4 on HIP

With sibling CFabric `b701a0723` or later, run `make hip check-hip-wave`
from the CFLLM root. Only CFabric compiles the service, code object and
tests. The build translates `src/kernels/gpt_batch.chpl` directly to
`build/gfx1030.hsaco` and embeds it in CFLLM. The runtime loads this object
without hipcc, HIPRTC, a separate plugin or a kernel source file.

On Linux with a gfx1030 device and the HIP runtime (`libamdhip64.so`),
test the actual module loader and execution before running a checkpoint.

```sh
make hip check-hip
make bench-hip
./cfllm --hip -n 12 run etc/qwen4-exuo.toml 'The capital of France is'
```

Set `device = "hip"` in the snapshot table to select it in a profile.
Large dense BF16 projections and the full output head can run on HIP.
Attention, routed experts, compact vocabulary selection and sampling stay
on CPU. Use `make check-hip-wave` for a CPU simulation of the emitted
machine instructions and staging calls without ROCm. The device benchmark reports the average of 100 warm
projection groups per batch size, including staging, transfers and wait.

### Inspect RX 6800 code generation without a GPU

The optional comparison requires LLVM with the AMDGPU target.

```sh
make inspect-gfx1030 HIP_CLANG=/path/to/clang++ HIP_OBJDUMP=/path/to/llvm-objdump
```

Compare CFabric’s disassembled `build/gfx1030-native.s` with the LLVM
reference in `build/gfx1030.s`. Both use the same group layout. The
reference uses device builtins for the grid and wave operations and
specializes the single-token entry separately. It is never linked or run.

| gfx1030 assembly | Decode global loads before first loop wait | VGPRs used by kernel | Private bytes |
|---|---:|---:|---:|
| CFabric grouped kernel, all batch sizes | 8 | 20 | 0 |
| Clang 23.1.8 decode | 8 | 37 | 0 |

Each wave combines its 32 partial sums with one cross-row exchange per
accumulator and one shared LGKM wait. Four DPP adds finish the reduction
within each 16-lane row, preserving the original pairwise addition order.

These are static counts. CFabric reserves 24 registers per lane after
hardware allocation rounding. Compare `make bench-hip` on hardware before
drawing throughput conclusions.
