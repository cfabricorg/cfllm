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
