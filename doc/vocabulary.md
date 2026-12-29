# Vocabulary and experts

## Inspect tokens

```sh
./cfllm inspect --languages etc/qwen4.toml
./cfllm inspect --vocab '0-255,latin,common' etc/gguf.toml --limit 30
./cfllm inspect --vocab 'russian,han,indic' --languages etc/sophon-flash.toml
./cfllm -j inspect --special etc/gemma4.toml
```

Use `--vocab` alone for the full listing. Each row has the original ID,
script group, type and decoded text. JSON also includes the tokenizer's
stored spelling and named roles. `--languages` shows counts, percentages
and examples per group. `--limit N` limits displayed rows or examples per
group. The totals always cover the entire selection.

Combine inclusive ID ranges, individual IDs and group names with commas.
Apply them left to right. A leading `!` starts with all tokens and removes
the matching IDs. Quote exclusions in a shell, for example
`'all,!han,!cyrillic,!500-599'`. Named control IDs, added tokens, reserved
slots and other special entries are always retained, even inside excluded
ranges. Token IDs belong to the selected checkpoint. Compact tokenizers can
use different IDs.

Groups describe writing systems, so a group can cover several languages.
Use `han` (alias `chinese`), `cyrillic` (`russian`), `devanagari` (`hindi`),
or `indic` (`indian`) for Devanagari, Bengali, Gurmukhi, Gujarati, Odia,
Tamil, Telugu, Kannada and Malayalam together. `latin` includes many
languages. Punctuation, spaces and numbers generally fall under `common`.
`mixed` spans scripts, `bytes` includes incomplete UTF-8 fragments and
`other` covers unclassified characters. These are approximate Unicode
ranges. A token alone rarely identifies a language.

## Find out which tokens reach each expert

```sh
./cfllm inspect --experts etc/qwen4-exuo.toml
./cfllm inspect --expert-vocab etc/qwen4.toml --layer 2 --limit 4
./cfllm inspect --experts etc/qwen4.toml --prompt 'Hello 汉字 мир नमस्ते' --layer 0
./cfllm -j inspect --experts etc/qwen4.toml --file sample.txt --vocab 'all,!han'
```

`--experts` reads the layer widths and routed expert IDs without running
the decoder. IDs are local to a layer. In a compact snapshot the numbering
can differ from the original. Shared feed-forward blocks are separate.

Add `--prompt TEXT` or `--file PATH` (`-` reads stdin) for a forward pass.
`--expert-vocab` supplies a small multilingual example when you omit the
prompt. A probe takes up to 8192 tokens and reads at most 1 MiB of text.
Use `--layer N` and `--expert N` to narrow the report. The text view shows
the six most frequent pieces per expert, with ties in ID order.
`--limit 0` or JSON shows all observed pieces.

**Hits** counts input positions routed to each expert. **Kept** counts
hits whose token survives the optional `--vocab` selection, including
special tokens. Both columns use the same unfiltered forward pass.
Qwen4 uses the full top eight with raw text. Flash and Inkling use raw
text too. Inkling counts repeated visits to a physical layer. GPT-OSS
includes the Harmony prompt wrapper. Use `--cuda` or `--hip` for GPT-OSS,
`--cpu` or `--cuda` for Qwen4. Flash probes use host routing even with
accelerated projections.

A token can take different routes in different contexts. An unobserved
expert has no evidence in this sample. Compare multiple representative
texts before excluding experts and check answer quality on held-out text.
