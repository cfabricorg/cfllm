# Radeon RX 6800

## Inkling 2 Mini SQ15 on RX 6800

CFLLM can serve the [SC117 abliterated SQ15 pack](https://huggingface.co/SC117/Inkling-2-Mini-abliterated-Strata)
through a local Strata engine. Strata handles all Inkling inference. CFLLM
passes the JSON body and streamed replies through unchanged. This path
does not use the Qwen4 plugin.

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

With sibling CFabric `dd83d5265` or later, Linux and a ROCm toolchain
targeting gfx1030, run the following from the CFLLM root.

```sh
make hip check-hip
make bench-hip
./cfllm --hip -n 12 run etc/qwen4-exuo.toml 'The capital of France is'
```

The optional plugin uses hipcc to compile CFabric's Chapel output.
Set `device = "hip"` in the snapshot table to select it in a profile.
Large dense BF16 projections and the full output head can run on HIP.
Attention, routed experts, compact vocabulary selection and sampling stay
on CPU. Use `make check-hip-wave` for a CPU simulation of the emitted
grid without ROCm. The device benchmark reports the average of 100 warm
projection groups per batch size, including staging, transfers and wait.

### Inspect RX 6800 code generation without a GPU

Run `make inspect-gfx1030 HIP_CLANG=/path/to/clang++` with an AMDGPU-enabled
LLVM build. The probe compiles the grouped Chapel kernels to
`build/gfx1030.s` using device builtins for the grid and wave operations.
The runtime's shuffle implementation and host launch code are outside this
probe. The load count is a static count between VM waits in assembly.

| Clang 23.1.8 on gfx1030 | Peak decode global loads between waits | Decode VGPRs | Prefill VGPRs | Private bytes |
|---|---:|---:|---:|---:|
| Original loop | 2 | 22 | 30 | 0 |
| Four-way unroll | 8 | 34 | 36 | 0 |

More loads can overlap at the cost of higher register use. Compare
`make bench-hip` on hardware before drawing throughput conclusions.
