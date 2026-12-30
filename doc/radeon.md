# Radeon RX 6800 and NVIDIA CUDA

For [GPU profiles](gpu.md#choose-a-profile), build the optional HIP
plugin with hipcc and `make hip HIP_ARCH=gfx1030`. Test packed projections
with `make check-linear-hip` and generation, HTTP concurrency, sampling
and adapters with `make check-stories-hip`. See [Qwen4 on HIP](#qwen4-on-hip)
for placement and hardware requirements.

| Inkling setup | Where inference runs |
|---|---|
| [Native SQ15](../etc/gpu/inkling-native.toml) | In CFLLM on [CUDA](#nvidia-cuda) or [Radeon](#radeon-rx-6800) |
| [Local Strata](../etc/gpu/inkling.toml) | In a [Strata engine](#optional-comparisons-with-strata) launched locally |
| [Forwarding](../etc/inkling-sq15.toml) | In a separate Strata server already listening on port 8102 |

## Standalone Inkling 2 Mini SQ15

CFLLM reads the [SC117 abliterated SQ15 pack](https://huggingface.co/SC117/Inkling-2-Mini-abliterated-Strata)
in place. The file extension identifies the checkpoint format. Neither
the Strata engine nor its Python environment is required.

### NVIDIA CUDA

Use `--cuda` for NVIDIA on Linux. CFabric compiles and embeds PTX for
`sm_70`. The NVIDIA driver loads it through `libcuda.so.1`. The build
requires no CUDA toolkit or nvcc. Install the PCRE2 8-bit runtime for
the tokenizer. The model path and tokenizer layout match the Radeon path.

```sh
make -j4 cfllm check-ink
make check-ink-cuda
model=/path/to/Inkling-2-Mini-SQ-15-abliterated.strata
make check-inkling INK_DEVICE=--cuda INK_MODEL="$model"
./cfllm inkling --cuda -n 32 "$model" 'What is the capital of France?'
./cfllm inkling --cuda --port 8181 "$model"
```

The Python launcher and benchmark also accept `--cuda`. CUDA uses device
zero and uploads dense matrices and the output head during initialization.
It caches routed experts in remaining VRAM with 384 MiB of headroom.
S5 experts and cache misses that exceed the budget run on CPU. The model
still needs host memory for the mapped checkpoint, attention and KV.

`make check-ink` executes the CUDA kernel source with simulated warp and
driver calls. `make check-ink-cuda` checks the actual driver and PTX on a
GPU. For a hardware-free end-to-end comparison, use
`make check-ink-cuda-host INK_MODEL="$model"`.

### Radeon RX 6800

Build with sibling CFabric `88f88be4d` or later. CFabric compiles the host
and Chapel kernels and embeds the gfx1030 code object. On Linux install
the HIP runtime (`libamdhip64.so`) and PCRE2 8-bit runtime for Unicode BPE.
The GPU needs no compiler at runtime. Start with the device checks.

```sh
make -j4 hip check-hip-wave
make check-hip
model=/path/to/Inkling-2-Mini-SQ-15-abliterated.strata
./cfllm inkling --hip -n 32 "$model" 'What is the capital of France?'
./cfllm inkling --hip --context 8192 --port 8181 "$model"
```

### Tokenizer and text generation

Keep `vocab.json` and `merges.txt` under `strata-tokenizer/` next to the file,
or pass `--tokenizer DIR`. Use `--cpu` to run the reference path without a GPU.
Use `--raw` for direct completion. All options precede the model path.
The native engine supports greedy text inference and one active request.
The server accepts `/v1/completions` and `/v1/chat/completions` with optional
SSE streaming. Chat supports system, developer, user and assistant text
and [guided function calls](gpu.md#tool-calls). Return a tool result with
the matching call ID. The default reasoning effort is none. Guided
generation opens the answer channel directly. The native path excludes
images, nonzero temperatures and speculative decoding.

Use `./cfllm --hip etc/gpu/inkling-native.toml` with the local pack and
tokenizer. Set `context` up to 32,768 and `threads` between 1 and 64.

```sh
curl -sS http://127.0.0.1:8181/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini-sq-15-abliterated","messages":[{"role":"user","content":"Hello"}],"max_tokens":64,"stream":true}'
```

The optional Python helper uses curl for downloads. It checks all five
published tokenizer files. Use the first command for an existing pack,
or the second to download the 14.35 GB pack under `build/models`.

```sh
./cfllm pull inkling:sq15 "$model" --tokenizer --verify
./cfllm pull inkling:sq15
```

Use `./cfllm pull inkling:sq15 --check` to validate the pack header,
size and tokenizer digests offline. Add `--verify` to hash the entire pack.
The reader pins the SC117 revision in `src/pull.c`. Layout checks
cover the header, compressed manifest and expert directory. Run the
full SHA-256 verification before using a new file. The runtime skips
decompression by using the matching section offsets in `ink-layout.h`.

### Verify inference and measure performance

```sh
make check-inkling INK_MODEL="$model"
make check-inkling INK_MODEL="$model" INK_DEVICE=--cpu
./cfllm bench -p 8181 -n 128 --warmup --cases tests/data/bench-inkling.jsonl
```

The integration test starts its own server, checks a factual completion,
repeats it via streaming, and asks a short arithmetic question in chat.
For a slow hardware-free check, `make check-ink-wave INK_MODEL="$model"`
compares the first greedy token for `Hello` on CPU and the Radeon
instruction simulator using real weights. This tests
addressing and arithmetic. Device scheduling, HIP loading and throughput
still need an RX 6800.

The engine maps the checkpoint, expands dense Q8 matrices and the S6
output head once to BF16, and keeps independent FP32 KV and convolution
state for 48 visits. The default 8192 context reserves about 832 MiB for
KV. Local layers retain 1024 positions. Global layers retain the full
context. Raise `--context` up to 32768 if host memory allows.

### Optional comparisons with Strata

The relay profile `etc/inkling-sq15.toml` is only for comparing with a
separate server on port 8102. To launch the reference engine, install
its [HIP runtime](https://github.com/Niko1221/Strata/blob/main/docs/AMD_HIP.md)
and Inkling component. Set `STRATA_DIR` and `STRATA_PYTHON` for that
installation. The optional helper launches Strata with `--backend cuda`
or `--backend hip`. Use the [Strata profile](../etc/gpu/inkling.toml)
or `--dflash` to request Strata from CFLLM. A direct `.strata` path or
`inkling:sq15` uses native inference by default. The gateway
forwards JSON bodies and streamed replies unchanged.

Stop any server using port 8102. To measure and then serve the selected
configuration, run

```sh
./cfllm pull inkling:sq15 "$model" --draft
python3 tools/inkling.py "$model" --tune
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
python3 tools/inkling.py "$model" --bench --kv fp8 --draft dflash2
python3 tools/inkling.py "$model" --bench --kv fp16 --draft dflash2
```

Repeat in reverse order. Compare answer hashes and completion counts
before interpreting changes in speed. KV precision can change answers.
Server decode timing counts completion tokens including hidden reasoning.
The end-to-end rate includes prompt processing and transport. A goal of
50 tok/s requires 20 ms per token, down from 31.25 ms at 32 tok/s.
No RX 6800 results have been measured here.

## Qwen4 on HIP

For [Qwen4 GGUF Q3_K_M](qwen4.md#radeon-hip-for-q3_k_m), build the
hipcc plugin with `make check-q4-hip HIP_ARCH=gfx1030`. The embedded
runtime path below applies to SafeTensors checkpoints.

With sibling CFabric `88f88be4d` or later, run `make hip check-hip-wave`
from the CFLLM root. CFabric compiles the service, code object and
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
When the HIP plugin is present, Qwen4 also offloads routed NVFP4 experts.
The CPU handles attention, routing, compact vocabulary selection and
sampling. Use `make check-hip-wave` for a CPU simulation of the embedded
machine instructions and staging calls without ROCm. The device benchmark
reports the average of 100 warm projection groups per batch size,
including staging, transfers and wait.

### Inspect RX 6800 code generation without a GPU

The optional comparison requires LLVM with the AMDGPU target. The
probe compiles the grouped Chapel kernels, shared matrix kernels and
TinyStories. It excludes the HIP runtime and host launch code.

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
| Clang 23.1.8 decode | 8 | 39 | 0 |

Each wave combines its 32 partial sums with one cross-row exchange per
accumulator and one shared LGKM wait. Four DPP adds finish the reduction
within each 16-lane row, preserving the original pairwise addition order.

These are static counts. CFabric reserves 24 registers per lane after
hardware allocation rounding. Compare `make bench-hip` on hardware before
drawing throughput conclusions.
