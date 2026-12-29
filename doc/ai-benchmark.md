# Update the CFLLM benchmark table

Use this prompt with a coding agent from the repository root on any machine.

> Build CFLLM for this machine. Check the actual hardware and inspect
> `./cfllm list --local` and `python3 tools/ai-benchmark.py --list`.
> Run `make update-readme-benchmark` on an idle machine. Use the same
> [six coding prompts](ai-benchmark-chat.txt) in one `./cfllm chat` process
> per model. Keep the profile's drafting and caching settings. Select the
> actual backend and a stable public hardware label if detection needs help.
> Never download weights or estimate results. Each model is a row. Update
> only this machine's hardware and backend column. Keep all other columns
> and any earlier results for skipped or failed models. Report failures.
> Run `python3 tools/ai-benchmark.py --check`. Review
> `git diff -- README.md doc/benchmarks` and `git status --short`.
> Commit the refreshed tables and measurement files together, leaving
> unrelated edits alone.

## Run it yourself

Use Python 3.11 or newer and [build CFLLM](getting-started.md#build-cfllm).
By default, the runner selects CUDA on a detected NVIDIA device, Metal
with the GPT-OSS plugin on macOS and CPU otherwise. A normal run times
one local conversation. It prefers Qwen4 ExUO, then Falcon-E 1B, then
Qwen4 MTP, then the first available model. Use `--list` to see the IDs.
The separate `--single` baseline prefers TinyStories when available.

```sh
make cfllm
python3 tools/ai-benchmark.py --list
make update-readme-benchmark
```

A full sweep can generate up to 3,072 tokens per model. Reserve it for
a longer run with `make update-readme-benchmark AI_BENCH_ARGS='--all'`.

To choose specific models or select a backend, use one of these
commands. The direct Python invocation runs the same updater. Use
`make hip` or `make metal` first for those backends.

```sh
make update-readme-benchmark AI_BENCH_ARGS='--backend cuda qwen4-exuo'
make update-readme-benchmark AI_BENCH_ARGS='--backend cuda qwen4-35b qwen4-mtp'
make update-readme-benchmark AI_BENCH_ARGS='--backend cpu falcon-e:1b'
python3 tools/ai-benchmark.py --backend hip --hardware 'AMD Radeon RX 6800' sophon:4b
python3 tools/ai-benchmark.py --backend metal gpt-oss:20b
```

Use `--hardware` for HIP, multiple GPUs or an unrecognized device. Supply
a public product name with a detail such as memory size when needed.
Use the same spelling on future runs. Each **hardware and backend** pair
gets one column and one [JSONL file](benchmarks/chat). New machines add
columns. An em dash marks a missing measurement. Every successful case
updates its own cell immediately. Failures leave earlier results in place
and cause a nonzero exit. The runner stores timing data and hashes, with
no hostnames, file paths or reply text.

## Replay a coding conversation in the terminal

The [six turns](ai-benchmark-chat.txt) start with a merge function, then
ask for a streaming fix, a regression test, a new comparison key, a review
and a final test suite. Each line is a user message. A single `cfllm chat`
process retains the actual replies and can reuse previous tokens.

```sh
./cfllm chat etc/qwen4-exuo.toml < doc/ai-benchmark-chat.txt
./cfllm chat --json --timings -n 512 --cuda etc/qwen4-exuo.toml < doc/ai-benchmark-chat.txt
```

Both commands run the conversation. The first prints terminal rates.
The second gives per-turn JSON for scripts. The [README](../README.md#measured-generation-speed)
shows **median decode tok/s for turns 2 through 6**. Each rate counts
newly decoded tokens after the first token or verified prefix, divided
by decode seconds. Prefill counts input tokens. [Detailed measurements](benchmarks)
include the first reply, all five follow-ups, end-to-end output rates,
cached input, draft acceptance and the number of replies that reached
the 512-token cap. Use [coding checks](coding.md) to evaluate correctness.

The runner clears inherited `CFLLM_*` overrides. ExUO uses its own Latin
vocabulary and DFlash2. Full Qwen4 uses [DFlash2](../etc/qwen4.toml) or
`--mtp` on the same weights. Qwen3 NVFP4 uses `--tensor-cores` on CUDA.
The [Gemma 4 profile](../etc/gemma4.toml) detects a cached assistant.
Draft acceptance depends on the replies. Other prompts, tokenizers,
power settings and concurrent jobs can give different rates.

## Compare a single prompt without drafting

`--single` updates the [separate comparison](benchmarks#single-prompt-without-drafting).
It also works for TinyStories, a completion model with a short context.
The [opening prompt](ai-benchmark.txt) is identical to turn one above.

```sh
make update-readme-benchmark AI_BENCH_ARGS='--single --backend cpu stories260k'
make update-readme-benchmark AI_BENCH_ARGS='--single --backend cuda gemma4:31b'
```

The baseline uses `cfllm bench --warmup --repeat 3 -n 48` with fresh
processes and drafts disabled. It requires three matching output hashes,
matching token counts, zero draft proposals and a positive decode rate
for every run. Each cell reports the median of those rates. The initial
Thor baseline used CFLLM `8d2253085e0f` and CFabric `0adfc72bc2c9`.
Other GPU jobs overlapped some runs. Check all three samples when comparing
machines. The first six-turn measurements used CFLLM `7ddc69e75357` and
the same CFabric build.

## Merge measurements

The [runner](../tools/ai-benchmark.py) reads all recorded machines when
regenerating the tables. Records include the UTC date, checkout revision,
prompt hash, reply hashes and counters. Keep the prompt files stable.
After merging measurement files from other machines, regenerate and
check both tables offline. Neither command needs model weights or GPU
access.

```sh
python3 tools/ai-benchmark.py --render
python3 tools/ai-benchmark.py --check
```
