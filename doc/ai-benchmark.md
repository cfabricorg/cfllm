# Update the CFLLM benchmark table

Use this prompt with a coding agent in a CFLLM checkout on each machine.

> Build CFLLM for this machine. Check the actual hardware and use
> `./cfllm list --local` and `python3 tools/ai-benchmark.py --backend cuda --list`
> to find local models. Substitute `cpu`, `hip` or `metal` for `cuda` as
> appropriate. On an idle machine, run `make update-readme-benchmark AI_BENCH_ARGS='--backend cuda'`
> once per backend you want to measure. Use the exact prompt in
> [doc/ai-benchmark.txt](ai-benchmark.txt) with the runner's default settings.
> Check that the hardware names are correct. Keep other machines' results
> and any earlier rows for models that failed. Report errors and skipped
> models. Never estimate results or download missing weights. Run
> `python3 tools/ai-benchmark.py --check` and review `git diff -- README.md doc/benchmarks`
> and `git status --short`. Commit the updated table and its new or changed
> measurement files together, leaving unrelated edits alone.

## Run it yourself

Use Python 3.11 or newer. From the repository root, [build CFLLM](getting-started.md#build-cfllm)
and close unrelated workloads. To inspect what will run and measure a subset
on NVIDIA, use the model IDs printed by the runner.

```sh
make cfllm
python3 tools/ai-benchmark.py --backend cuda --list
make update-readme-benchmark AI_BENCH_ARGS='--backend cuda gemma4:31b qwen3-8b'
```

Omit the IDs to measure every recognized local model for that backend.
`make update-readme-benchmark` selects CUDA on a detected NVIDIA device,
Metal with the built GPT-OSS plugin on macOS and CPU otherwise. To select a
backend explicitly, use one of these examples.

```sh
make update-readme-benchmark AI_BENCH_ARGS='--backend cpu stories260k'
make hip
python3 tools/ai-benchmark.py --backend hip --hardware 'AMD Radeon RX 6800' sophon:4b
make metal
python3 tools/ai-benchmark.py --backend metal gpt-oss:20b
```

Use `--hardware` for HIP, multiple GPUs or an unrecognized device. Use a
public product name and add a distinguishing detail such as memory size
when needed. Each run replaces only the matching **hardware, backend and
model**. Consistent spelling keeps repeated runs together. Inspect the
detected device before publishing. For GPU tests, verify sufficient free
memory for the model. Include only models that fit.

## Replay a coding conversation in the terminal

The [six-turn conversation](ai-benchmark-chat.txt) starts with the same
merge function, then asks for a streaming fix, a regression test, a new
comparison key, a review and a final test suite. Each line is a user
message. A single `cfllm chat` process retains the actual replies and
can reuse previous tokens.

```sh
./cfllm chat etc/qwen4-exuo.toml < doc/ai-benchmark-chat.txt
./cfllm chat --json --timings -n 512 etc/qwen4-exuo.toml < doc/ai-benchmark-chat.txt
```

Both commands run the conversation. The first prints terminal rates,
the second gives per-turn JSON for scripts. Use the **decode** rate to
compare generated tokens. Prefill counts new input tokens processed per
second. The overall output rate includes time spent on the prompt.

## What gets measured

The [runner](../tools/ai-benchmark.py) reads the [one-line coding prompt](ai-benchmark.txt).
For example, the Gemma 4 command on NVIDIA is equivalent to the following
in a clean environment.

```sh
CFLLM_NO_DRAFT=1 CFLLM_FLASH_NO_DRAFT=1 ./cfllm bench --cuda \
  --warmup --repeat 3 -n 48 --no-mtp gemma4:31b "$(cat doc/ai-benchmark.txt)"
```

- One warmup precedes three independent single-request runs. Each run starts
  a fresh process. Model templates and tokenizers can change the input length.
- Each rate counts decoded tokens after the first token divided by decode
  seconds. The table shows the median of those three rates. The cap includes
  the first token. Early stops can produce shorter rows.
- The runner clears inherited `CFLLM_*` options and disables drafts. It uses
  `--no-mtp` on Gemma 4 and Qwen4 and `--tensor-cores` on the NVIDIA Qwen
  snapshots. The ExUO profile uses its own vocabulary with DFlash and
  approximate expert selection disabled.
- A result requires three matching output hashes and token counts, zero
  draft proposals and a positive rate for every run. Matching outputs
  establish repeatability for that run. Use the [coding checks](coding.md)
  to test correctness and tool use.
- Each successful case updates [one JSONL file](benchmarks) and the marked
  section of the [README](../README.md#measured-generation-speed). Each
  record includes the UTC date, checkout revision, prompt and output hashes,
  token count and all three rates in run order. Failed cases leave earlier
  rows intact and cause a nonzero exit. Commit only the results and table.
  Avoid changing the prompt in place, since its hash identifies this set of runs.

The initial Jetson AGX Thor runs used CFLLM `8d2253085e0f` and CFabric
`0adfc72bc2c9`. Other GPU jobs overlapped some runs, so check the spread
of the three rates when comparing results across machines.

After merging results from different machines, regenerate the table and
check it offline. Neither command needs model weights or GPU access.

```sh
python3 tools/ai-benchmark.py --render
python3 tools/ai-benchmark.py --check
```
