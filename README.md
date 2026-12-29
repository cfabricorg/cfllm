# CFLLM

**Run local language models in the terminal or behind an OpenAI-compatible API.**

Chat, stream text, call tools and request structured JSON. Train a smaller
model on reviewed answers or let a worker learn reusable drafts while it
serves requests. CFLLM pairs a C server with [Chapel](https://chapel-lang.org/)
kernels compiled by [CFabric](https://github.com/lasarux/cfabric).

## Build and try it on CPU

From the repository root, with [CFabric built next door](doc/getting-started.md#build-cfllm),
build CFLLM and download the 1.2 MB TinyStories demo.

```sh
../cfabric/cfpkg build
model=$(./cfllm pull ggml-org/models tinyllamas/stories260K.gguf)
./cfllm -n 11 run "$model" 'Once upon a time'
```

> Once upon a time, there was a little girl named Lily.

## Find models and chat

```sh
./cfllm list
./cfllm list --paths
./cfllm search ggml-org
./cfllm search qwen Q4_K_M
```

`list` shows installed models and flags incomplete cache entries. Use
`--paths` to see the file behind a profile or shortcut. `search` filters
CFLLM's recommended Hugging Face GGUFs offline. Use `list --available`
for missing downloads or `list --all` for the combined inventory.

On Apple silicon, build Metal with `make` and try
[GPT-OSS 20B](doc/gpt-oss.md) directly from Hugging Face (12.1 GB).

```sh
make
model=$(./cfllm pull ggml-org/gpt-oss-20b-GGUF gpt-oss-20b-MXFP4.gguf)
./cfllm inspect "$model"
./cfllm -c 8192 chat "$model"
```

The shortcuts `gpt-oss:20b` and `stories260K` reuse the same downloads.
For example, run `./cfllm -c 8192 chat gpt-oss:20b` to chat again.

| Shortcut | Download | Try it for |
|---|---:|---|
| `falcon-e:1b` | 0.67 GB | Small ternary model on CPU or CUDA |
| `bonsai:8b` | 1.16 GB | Binary weights and code edits |
| `sophon:4b` | 2.50 GB | Terminal chat and the examples below |
| `glm-4.7-flash` | 18.31 GB | Coding with routed experts |
| `gemma4:31b` | 18.32 GB | Tool calls and teacher answers |

Use `./cfllm pull OWNER/REPO FILE.gguf` to [select a Hugging Face file](doc/getting-started.md#pull-a-gguf-or-use-a-local-file).
You can also pass a local GGUF, direct URL or GitHub file link to `inspect`,
`chat` and `run`. Check [supported layouts](doc/getting-started.md#model-files)
and [memory requirements](doc/models.md) before downloading large weights.

## Chat or run a single prompt

```sh
./cfllm --auto run sophon:4b 'What does git status show?'
./cfllm --auto chat sophon:4b
```

In [interactive chat](doc/getting-started.md#chat-in-the-terminal), type
`/clear` to start over or `/bye` to exit. You can also save a default
system prompt under `[chat]` in a TOML profile.

[`--auto`](doc/gpu.md#automatic-selection) picks a device for the model
and the hardware you have. Explicit flags like `--cpu` or `--cuda` take
precedence. For the Radeon plugin, build with `make hip`.

```sh
./cfllm --cuda -n 64 run glm-4.7-flash 'Write a C function to reverse a list.'
./cfllm --cuda -n 64 run gemma4:31b 'Explain why integer division can round down.'
```

## Train and run text diffusion

Try masked character generation on CPU, or run Qwen3 block diffusion
with the packed CUDA path on a supported NVIDIA GPU.

```sh
./cfllm run mdlm:11m 'KING:' -n 64 --temperature 0.8
./cfllm run qwen3-bd3lm:0.6b --auto --steps 32 -n 64 'Explain recursion.'
./cfllm diffusion train train.txt build/tiny.safetensors --steps 500 --eval dev.txt
```

The [text diffusion guide](doc/diffusion.md) covers model downloads,
infilling, CPU and CUDA training, adapter fitting, streaming and
[matched benchmarks](doc/diffusion.md#measure-speed-and-quality).

## Measured generation speed

<!-- ai-benchmark:start -->
Each cell shows **median decode tok/s on turns 2–6** of one `./cfllm chat` session.
The six prompts in [`doc/ai-benchmark-chat.txt`](doc/ai-benchmark-chat.txt) start with this request.

> Write a Python function that merges two sorted lists. Include a docstring and two tests. Return code only.

Follow-ups ask for a streaming fix, a regression test, a new sort key, a review
and more tests. Each reply can use up to 512 tokens. A dash means unmeasured.

Run `make update-readme-benchmark` for one local model (prefers Qwen4 ExUO).
Use `AI_BENCH_ARGS='--all'` for a full sweep. Find the reusable prompt in [`doc/ai-benchmark.md`](doc/ai-benchmark.md).
A run updates only this machine’s column and keeps earlier results for skipped or failed models.
[Detailed results](doc/benchmarks) include every turn, cache hits, draft acceptance and a
single-prompt comparison.

| Model | NVIDIA Jetson AGX Thor (CPU) | NVIDIA Jetson AGX Thor (CUDA) |
|---|---:|---:|
| BitNet 2B | — | 50.04 |
| Bonsai 8B | — | 28.15 |
| CoPaw Flash 9B | — | 24.00 |
| Falcon-E 1B | 25.73 | 79.21 |
| Falcon-E 3B | — | 43.40 |
| GPT-OSS 20B | — | 8.68 |
| Gemma 4 31B Q4_K_M | — | 14.61 |
| Qwen3 8B NVFP4 | — | 16.29 |
| Qwen4 35B A3B (DFlash2) | — | 32.96 |
| Qwen4 35B A3B (MTP) | — | 48.51 |
| Qwen4 ExUO (DFlash2) | — | 81.92 |
| Sophon 4B | — | 34.85 |
<!-- ai-benchmark:end -->

Other workloads have separate results. [Verified edits](doc/coding.md#check-correctness-and-elapsed-time)
reached 52.37 tok/s on Gemma 4 31B and 65.39 on Qwen3 8B on Thor.
[GPT-OSS 20B on an M1 Max](doc/rules/XP.md#time-a-twelve-turn-coding-conversation)
measured 39.47 tok/s median decode over 11 PMAI follow-up turns with drafts.

## Serve an OpenAI-compatible API

In one terminal, pull Gemma 4 and start the [CUDA profile](etc/gemma4.toml).
It listens on `http://127.0.0.1:8181/v1` with one worker. This example
uses verified drafts learned in memory. `--no-mtp` keeps the example
independent of the optional assistant checkpoint.

```sh
./cfllm pull gemma4:31b
./cfllm --no-mtp --learn etc/gemma4.toml
```

In another terminal, list the model IDs and send a chat request.

```sh
curl -sS http://127.0.0.1:8181/v1/models
curl -sS http://127.0.0.1:8181/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma4:31b","temperature":0,"max_tokens":48,"messages":[{"role":"user","content":"Name the Git command for showing the working tree status. Only the command."}]}'
```

To try the same [server API](doc/getting-started.md#serve-the-same-model)
on CPU, run `./cfllm --cpu -p 8181 etc/sophon-flash.toml` instead and
use model ID `flash`. Stop the previous server before reusing its port.

## Connect PMAI

With [PMAI](https://github.com/trufae/pmai#install) installed, point it
at the Gemma worker. The API key below is a local placeholder.
The first command prints one reply. The second opens an interactive chat.

```sh
pmai -i -q --base-url http://127.0.0.1:8181/v1 --model gemma4:31b --api-key local \
  --effort off 'Which Git command shows the working tree status? Reply with only the command.'
pmai -i --base-url http://127.0.0.1:8181/v1 --model gemma4:31b --api-key local --effort off
```

Both examples use incognito mode. To use project context and tools,
run the second command without `-i` in a trusted working directory.
Review proposed file changes and shell commands before approving them.

## Learn from live requests

Use `--learn` for repeated coding tasks. The worker proposes text from
past replies and the current prompt. The model checks each proposed
token and corrects mistakes. This can speed up edits and repeated tool
calls. It leaves the weights unchanged.

| Setting | What the worker keeps |
|---|---|
| `--learn` | Completed replies in memory until the worker exits |
| `--learn-from FILE` | Read-only drafts from reviewed chat JSONL, encoded by the serving model |
| `--learn=FILE` | Gemma prompt, reply and tool token IDs saved between runs |
| `--no-learn` | Disables live learning and imported examples |

For a [coding worker](doc/coding.md), set `weights` in
[the Qwen3 profile](etc/gpu/qwen3-code.toml) to a local
[Qwen3-8B NVFP4 directory](doc/tune.md#inspect-the-qwen3-reference-checkpoint).
Start the worker and run the checks in a second terminal.

```sh
./cfllm etc/gpu/qwen3-code.toml
```

```sh
python3 tests/coding.py -p 8183
python3 tests/coding.py -p 8183 --code --instructions
```

This profile combines two settings in `[qwen3]`. Paths are relative to the
TOML file. The same keys work in `[gemma4]`. Use greedy generation and
one worker per trusted client. See [model support and privacy](doc/tune.md#learn-from-completed-server-replies).

```toml
learn_from = "../../tests/data/coding-tools.jsonl"
learn = true
```

## Train a small adapter on CPU

With the TinyStories demo above, train on one example and load the new
adapter. The expected continuation is `strlen`. This checks memorization.
Use separate examples to measure how well a student generalizes.

```sh
demo=$(mktemp -d build/demo.XXXXXX)
printf '%s\n' '{"messages":[{"role":"user","content":"Length of a C string?"},{"role":"assistant","content":"strlen"}]}' > "$demo/pair.jsonl"
./cfllm tune etc/gguf.toml "$demo/pair.jsonl" "$demo/demo.adapter" --epochs 50
./cfllm --adapter "$demo/demo.adapter" -n 8 run etc/gguf.toml 'Length of a C string?'
```

## Distill Gemma into a smaller coding model

Leave the Gemma server on port 8181 running. In another terminal, ask it
to label [20 C library questions](tests/data/distill-prompts.jsonl).
`distill` can collect from any local Chat Completions teacher. Review
the answers before training. Each run needs a fresh output path.

```sh
work=$(mktemp -d build/student.XXXXXX)
./cfllm distill gemma4:31b tests/data/distill-prompts.jsonl "$work/answers.jsonl" -p 8181 -n 64
cat "$work/answers.jsonl"
```

Stop the teacher to reclaim GPU memory. In the same shell that defined
`work`, set `QWEN3` to your NVFP4 directory. Hold out a quarter of the
questions and train a rank-eight output adapter for the existing 8B model.

```sh
QWEN3="$HOME/tensorrt-edgellm-workspace/qwen3-8b"
./cfllm split "$work/answers.jsonl" "$work/train.jsonl" "$work/dev.jsonl" --percent 25
./cfllm prepare qwen3 "$QWEN3" "$work/train.jsonl"
./cfllm tune qwen3 "$QWEN3" "$work/train.jsonl" "$work/code.adapter" \
  --cuda --tensor-cores --epochs 4 --eval "$work/dev.jsonl"
./cfllm eval qwen3 "$QWEN3" "$work/dev.jsonl" --cuda --tensor-cores --adapter "$work/code.adapter"
```

Compare held-out loss and exact turns with the base model. To serve the
student, point [this profile](etc/gpu/qwen3.toml) at the same weights and
free port 8183. The adapter can change answers. The reviewed examples
and live drafts can speed up verification.

```sh
./cfllm --tensor-cores --adapter "$work/code.adapter" --learn-from "$work/train.jsonl" --learn etc/gpu/qwen3.toml
```

See [training and evaluation](doc/tune.md) for CPU training, resuming a
checkpoint and [query/value LoRA](doc/tune.md#tune-qwen3-query-and-value-projections).
The [project test example](doc/coding.md#train-the-student-to-choose-a-project-test)
uses `--teacher-system` to give only the teacher a repository-specific test map.

### Try the same answers on a 1B student

After splitting the teacher replies, you can skip Qwen3 and use a
[small GGUF student](doc/tune.md#train-a-flash-gguf-student) on CPU.
The student uses its own tokenizer. Only the output adapter is trained.
Keep the same GGUF when loading it.

```sh
./cfllm pull falcon-e:1b
./cfllm tune flash falcon-e:1b "$work/train.jsonl" "$work/small.adapter" \
  --cpu --epochs 4 --eval "$work/dev.jsonl"
./cfllm eval flash falcon-e:1b "$work/dev.jsonl" --cpu --adapter "$work/small.adapter"
./cfllm --cpu --adapter "$work/small.adapter" chat falcon-e:1b
```

You can also use `--cuda`. Test on unseen coding and tool requests before
deploying a smaller model.

## Train from live traffic

The [training router](doc/router.md#automatically-train-and-roll-back-a-qwen3-adapter)
can collect eligible Gemma tool calls and train Qwen3 when idle.
**This saves prompts, arguments and tool results to disk.** Use trusted,
non-sensitive traffic. Set the student weight path and replace the sample
validation set with independent cases from your project. Stop standalone
workers before asking the router to supervise them.

```sh
./cfllm router --supervise --check etc/router-train.toml
./cfllm router --supervise etc/router-train.toml
```

Send tool requests to `http://127.0.0.1:8180/v1` with model `auto`.
The [example policy](etc/router-train.toml) trains after 32 new examples
using up to 128 recent rows. It checks held-out answers and latency before
trying the adapter on live traffic, and keeps the previous version for
rollback. Check progress with `curl -sS http://127.0.0.1:8180/v1/router/stats`.

## Prune and refit Gemma

To reduce the model file itself, collect activity on representative prompts
and build a new GGUF. The example records private token IDs. Replace the
sample prompts with your own coding tasks before judging the result.

```sh
trial=$(mktemp -d build/gemma.XXXXXX)
CFLLM_G4_PROFILE="$trial/parent.stats" ./cfllm --no-mtp --learn="$trial/parent.replay" \
  -n 64 run etc/gemma4.toml --chat-stream tests/data/distill-prompts.jsonl
./cfllm inspect "$trial/parent.stats" --keep 0.75 --replay "$trial/parent.replay"
./cfllm compact gemma4:31b "$trial/parent.stats" "$trial/student.gguf" \
  16128 channels --distill "$trial/parent.replay"
./cfllm --cuda -n 192 run "$trial/student.gguf" \
  'Write struct Node *reverse(struct Node *head) in C. The next pointer is called next. Only output the function.'
```

`16128` retains 75% of each feed-forward layer's channels. On the tested
31B Q4_K_M model this reduced the GGUF from 18.32 to 15.17 GB. The
result still has all 60 layers. `--distill` fits normalization weights
against the parent. Dropping channels can hurt quality. Keep the parent and
[test the candidate](doc/gemma-specialization.md#build-and-run-a-smaller-gguf)
on new requests before switching. For continuous collection and checked
rebuilds, see the [Gemma watcher](doc/gemma-specialization.md#automate-distillation-and-serving).

For [Qwen4 pruning](doc/expert-pruning.md), preview savings before
exporting. This plan keeps tool support and removes selected capabilities.

```sh
./cfllm inspect --prune-plan etc/gpu/qwen4.toml --drop-caps vision,audio,voice,mtp
```

## More examples

- [Coding tools and edits](doc/coding.md) covers a Qwen3-8B coding worker,
  verified source predictions and training on repository conventions.
- [Flash GGUFs](doc/flash.md) run on CPU, CUDA and Radeon HIP with a
  default memory estimate limit of 32 GB. See [Radeon checks](doc/radeon.md),
  [GPT-OSS on M1 Max](doc/gpt-oss.md) and [Qwen4 on Jetson AGX Thor](doc/qwen4.md).
- [OpenAI tool calls](doc/gpu.md#tool-calls) include [dense Qwen3 GGUF](etc/gpu/qwen3-gguf.toml)
  and [native Inkling](etc/gpu/inkling-native.toml). Download SC117 Inkling 2
  Mini SQ15 with `./cfllm pull inkling:sq15` (14.35 GB), then run
  `./cfllm inkling --cuda MODEL PROMPT` or use `--hip`. See [tokenizer setup](doc/radeon.md).
- [Benchmark](doc/testing.md#benchmark-generation) with
  `./cfllm bench -n 11 --repeat 3 etc/gguf.toml 'Once upon a time'`.
- Run `./cfllm -h` for commands and environment variables, `./cfllm help run`
  for argument examples, `./cfllm help options` for flags, `./cfllm help env`
  for variable descriptions or `./cfllm help all` for both.

[Getting started](doc/getting-started.md) · [API guide](doc/api.md) · [All documentation](doc/README.md)
