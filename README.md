# CFLLM

CFLLM uses C for the service and storage, Chapel for model math and CFabric for compilation.
The native CPU decoder generates text with TinyStories 260K. Native Qwen4
currently runs the first decoder layer for a single token.

## Run locally

Build with a sibling CFabric checkout that includes Chapel and the decimal
TOML parser. Run these commands from the CFLLM root.

```sh
../cfabric/cfpkg build
make fetch-gguf
./cfllm run build/models/stories260K.gguf 'Once upon a time'
./cfllm -p 9000 etc/gguf.toml
```

The last command starts the local server. In a second terminal try

```sh
curl -sS http://127.0.0.1:9000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"stories260K","prompt":"Once upon a time","max_tokens":64,"temperature":0.8,"top_k":40,"top_p":0.95}'
```

Use `"stream":true` for SSE. The chat endpoint accepts a single user
message. The decoder has a 512-token context. Local profiles never forward
a prompt. Running `./cfllm` alone loads [the gateway](etc/cfllm.toml) on
port 8181 and forwards requests to a separately running server on port 8000.

## Sampling and timing

Edit the existing section of [etc/gguf.toml](etc/gguf.toml) or
[etc/stories.toml](etc/stories.toml) and restart the server. To use the same
defaults for a CLI prompt, run `./cfllm run etc/gguf.toml 'Once upon a time'`.

```toml
[sampling]
temperature = 0.8
top_k = 40
top_p = 0.95
# seed = 42
```

HTTP fields override the local profile for one request. Temperature ranges
from 0 to 2. Zero is the shipped greedy default and repeats the same answer.
Positive temperatures sample from the top K logits (0 keeps all 512), then
keep the smallest prefix reaching the selected probability mass
(`0 < top_p <= 1`). A fixed seed from 0 to 2147483647 makes sampling
repeatable. Without a seed each request starts with a fresh clock value.

Generated tokens per second go to stderr. Local elapsed time includes
prompt processing and excludes model loading. Forwarded requests include
upstream latency and require reported usage counts. For SSE, request
`"stream_options":{"include_usage":true}` if the provider supports it.
Use `-q` to suppress timing and startup output. Use `-p PORT` to override
the server profile's listening port.

## Model files

| Input | Native support |
|---|---|
| GGUF | Inspect v2/v3 metadata. Run the FP32 [stories260K fixture](https://huggingface.co/ggml-org/models/tree/main/tinyllamas) with embedded vocabulary and tied output. |
| SafeTensors | Inspect individual files. Run FP32 Stories with HF Llama names, split rotary pairs, tied output and adjacent `tok512.bin`. |
| Original TinyStories | `make fetch-stories` downloads the pinned checkpoint and tokenizer. Use `etc/stories.toml`. |
| Qwen4 NVFP4 | Check the sharded target and DFlash2 draft. Execute layer zero on CPU with FP32 activations. |

Paths inside profiles resolve relative to the TOML file. A leading `~/`
uses the current home directory. The package manifest stays at the root.

## Qwen4 on Thor

```sh
./cfllm inspect etc/qwen4-exuo.toml
./cfllm inspect etc/qwen4.toml
```

The [Exuo profile](etc/qwen4-exuo.toml) reads the running container's
host files under `~/.cache/vllmqwen/qwen4-exuo/{target,draft}`. The
[full profile](etc/qwen4.toml) pins the two RadixArk snapshots from
`../../vllmqwen/run-qwen4-good.sh` in the Hugging Face cache. Exuo has its
own tokenizer and a smaller vocabulary. Set `token` to an ID from the
selected vocabulary. Inspection opens read-only mappings, validates index
membership, shapes and byte ranges, checks the tokenizer file is readable
and checks the draft projection shape. It leaves the running server alone.

[Layer zero](src/models/qwen4.c) runs the embedding, four-stream mixing,
gated delta attention, shared expert and eight routed NVFP4 experts.
The CPU path widens one weight row at a time. It does not reproduce the
GPU's activation quantization. Full Qwen4 generation still needs tokenization,
the remaining layers including PLE and full attention, final logits and
a decode loop. DFlash2 draft inference is also pending.

## Tests

```sh
make check
make fetch-stories fetch-gguf
make check-local check-gguf check-safe
make check-qwen4  # requires both cached snapshots above
```

See the [implementation plan](doc/PLAN.md) and [documentation](doc/README.md).
