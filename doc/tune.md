# Train a CPU output adapter

Use the [TinyStories files](getting-started.md) and a CFabric build.
This small model tests the training loop and adapter lifecycle. The current
trainer accepts a local CPU Stories profile and one text pair per JSONL row.
The base weights stay read-only. Running the same command without the adapter
restores the original behavior.

```sh
printf '%s\n' '{"messages":[{"role":"user","content":"Print four bytes as hex\n"},{"role":"assistant","content":"p8 4"}]}' > build/pair.jsonl
./cfllm tune etc/stories.toml build/pair.jsonl build/demo.adapter --epochs 50
./cfllm --adapter build/demo.adapter -n 8 run etc/stories.toml 'Print four bytes as hex
'
```

The newline is part of the prompt. With the reference checkpoint the
continuation is `p8 4`. This is a memorization test. Use a separate set of
questions to measure transfer. Serve the result with
`./cfllm --adapter build/demo.adapter etc/stories.toml`.

## Data and checkpoints

- Use `-` as the training path to read stdin. Each line must fit in 65,535
  bytes and contain a user message followed by an assistant message.
  System prompts, tool calls and longer histories need a model-specific
  renderer. Unsupported conversations and long examples fail with a line
  number. Empty lines are skipped.
- The user span uses the serving tokenizer, including BOS and its initial
  space. The answer starts a fresh BPE span without either prefix. Only
  answer tokens and EOS contribute to next-token loss. At most 512 input
  positions predict the continuation including EOS.
- Use `--eval held-out.jsonl` for a separate, read-only loss pass. Supply
  your own split. Standard output reports mean cross-entropy in nats per
  target token, counts, epochs and optimizer steps as JSON.
- `--epochs N` defaults to one. Use `--resume old.adapter` with a **new**
  output path to add epochs, up to 10,000 total. Each run saves once at
  the final epoch and refuses to overwrite a file. The local binary format
  stores both rank-eight matrices, FP32 moments, counters and fingerprints
  for the loaded model, tokenizer and ordered training IDs. Resume checks
  both identities. Inference checks the base. Use the same build and profile.
  This format is private to CFLLM. PEFT export remains planned.

## Implementation and checks

The [C trainer](../src/train/tune.c) runs the frozen decoder once, caching
64 normalized features, 512 base logits and one label per supervised
position (2,308 bytes before allocation slack). Use small datasets on this
path. The [Chapel operations](../src/train/lora.chpl) add B(Ax) to the
output logits. The embedding table remains frozen. A starts from a fixed
seed and B starts at zero. Update in file order every 32 targets and on
the final partial batch. Clip the mean gradient at norm one, then apply
AdamW with learning rate 0.01, betas 0.9 and 0.999, epsilon 1e-8 and
weight decay 0.01.

Run `make check` for numerical gradient checks and `make check-local`
for adapter replay, byte-identical resume and rejection tests. These CPU
paths use CFabric, C and Chapel. They require no Python training framework,
GPU, downloaded package at runtime or network service.
