# ollamatok

A verbatim copy of the non-test files of Ollama's `tokenizer` package at
`github.com/ollama/ollama v0.34.0-rc3`, with only the package clause renamed.
Ollama's licence is in `LICENSE` (MIT).

Ollama removed this package before v0.40.21. Its remaining Go tokenizer
(`mlxrunner/tokenizer`) loads Hugging Face `tokenizer.json` files rather than the
GGUF vocabulary `/api/show` returns, so it cannot replace this one. The service
needs v0.40.21 for its renderers (`qwen4` among them) but keeps this tokenizer so
that models which already count correctly, such as `gemma4:26b`, count exactly
as they did.

Do not edit these files to change behaviour; put model-specific choices in
`internal/tokenizer` instead.
