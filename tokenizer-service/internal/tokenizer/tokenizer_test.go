package tokenizer

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/andyjmorgan/ollama-compaction-proxy/tokenizer-service/internal/testsupport"
)

// rawInfo converts fixture metadata to the raw-JSON form /api/show yields.
func rawInfo(t *testing.T, info map[string]any) map[string]json.RawMessage {
	t.Helper()

	out := make(map[string]json.RawMessage, len(info))
	for k, v := range info {
		raw, err := json.Marshal(v)
		if err != nil {
			t.Fatalf("marshal %s: %v", k, err)
		}
		out[k] = raw
	}
	return out
}

func TestParseVocabulary(t *testing.T) {
	meta, err := parseVocabulary(rawInfo(t, testsupport.ByteVocabulary()))
	if err != nil {
		t.Fatalf("parseVocabulary: %v", err)
	}

	if meta.family != "gpt2" {
		t.Errorf("family = %q, want gpt2", meta.family)
	}
	if meta.pre != "default" {
		t.Errorf("pre = %q, want default", meta.pre)
	}
	if got, want := len(meta.vocab.Values), 258; got != want {
		t.Errorf("vocab size = %d, want %d", got, want)
	}
	if len(meta.vocab.Types) != len(meta.vocab.Values) {
		t.Errorf("Types len = %d, want %d", len(meta.vocab.Types), len(meta.vocab.Values))
	}
	if len(meta.vocab.BOS) != 1 || len(meta.vocab.EOS) != 1 {
		t.Errorf("BOS = %v, EOS = %v, want one each", meta.vocab.BOS, meta.vocab.EOS)
	}
	if meta.vocab.AddBOS {
		t.Error("AddBOS = true, want false per the fixture metadata")
	}
}

// gemma4 declares three stop tokens via eos_token_ids alongside a scalar
// eos_token_id; all must survive, without duplicates.
func TestParseVocabularyMergesEOSList(t *testing.T) {
	info := testsupport.ByteVocabulary()
	info["tokenizer.ggml.eos_token_id"] = 1
	info["tokenizer.ggml.eos_token_ids"] = []int32{1, 106, 50}

	meta, err := parseVocabulary(rawInfo(t, info))
	if err != nil {
		t.Fatalf("parseVocabulary: %v", err)
	}

	want := []int32{1, 106, 50}
	if len(meta.vocab.EOS) != len(want) {
		t.Fatalf("EOS = %v, want %v", meta.vocab.EOS, want)
	}
	for i, id := range want {
		if meta.vocab.EOS[i] != id {
			t.Errorf("EOS[%d] = %d, want %d", i, meta.vocab.EOS[i], id)
		}
	}
}

// A short token_type array would panic on lookup during encoding.
func TestParseVocabularyPadsShortTypes(t *testing.T) {
	info := testsupport.ByteVocabulary()
	info["tokenizer.ggml.token_type"] = []int32{1, 1, 1}

	meta, err := parseVocabulary(rawInfo(t, info))
	if err != nil {
		t.Fatalf("parseVocabulary: %v", err)
	}
	if len(meta.vocab.Types) != len(meta.vocab.Values) {
		t.Errorf("Types len = %d, want %d", len(meta.vocab.Types), len(meta.vocab.Values))
	}
}

func TestParseVocabularyErrors(t *testing.T) {
	cases := []struct {
		name string
		info map[string]any
		want string
	}{
		{"no metadata", map[string]any{}, "model_info missing"},
		{"no tokenizer family", map[string]any{"general.architecture": "gemma4"}, "tokenizer.ggml.model missing"},
		{"no tokens", map[string]any{"tokenizer.ggml.model": "gpt2"}, "tokenizer.ggml.tokens missing"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := parseVocabulary(rawInfo(t, tc.info))
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Errorf("err = %v, want it to mention %q", err, tc.want)
			}
		})
	}
}

func TestBuildSelectsAlgorithm(t *testing.T) {
	cases := []struct {
		name   string
		family string
		merges []string
		scores bool
		want   Algorithm
	}{
		{"gpt2 is byte-pair", "gpt2", nil, false, AlgoBPE},
		{"llama with merges is sentencepiece bpe", "llama", []string{"a b"}, true, AlgoSPMBytePair},
		{"gemma4 is sentencepiece bpe", "gemma4", []string{"a b"}, true, AlgoSPMBytePair},
		{"gemma4 without scores is still bpe", "gemma4", []string{"a b"}, false, AlgoSPMBytePair},
		{"llama without merges is unigram", "llama", nil, true, AlgoSPMUnigram},
		{"spm alias", "spm", nil, true, AlgoSPMUnigram},
		{"bert is wordpiece", "bert", nil, false, AlgoWordPiece},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			info := testsupport.ByteVocabulary()
			info["tokenizer.ggml.model"] = tc.family
			info["tokenizer.ggml.merges"] = tc.merges
			if tc.scores {
				scores := make([]float32, 258)
				info["tokenizer.ggml.scores"] = scores
			}

			meta, err := parseVocabulary(rawInfo(t, info))
			if err != nil {
				t.Fatalf("parseVocabulary: %v", err)
			}
			_, algo, err := build(meta)
			if err != nil {
				t.Fatalf("build: %v", err)
			}
			if algo != tc.want {
				t.Errorf("algorithm = %q, want %q", algo, tc.want)
			}
		})
	}
}

func TestBuildRejectsUnusableTokenizers(t *testing.T) {
	cases := []struct {
		name   string
		family string
		want   string
	}{
		{"unknown family", "rwkv", "unsupported tokenizer"},
		{"sentencepiece without merges or scores", "llama", "neither merges nor complete scores"},
		{"gemma4 without merges", "gemma4", "has no merges"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			info := testsupport.ByteVocabulary()
			info["tokenizer.ggml.model"] = tc.family

			meta, err := parseVocabulary(rawInfo(t, info))
			if err != nil {
				t.Fatalf("parseVocabulary: %v", err)
			}
			if _, _, err := build(meta); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Errorf("err = %v, want it to mention %q", err, tc.want)
			}
		})
	}
}

// The byte-level fixture yields one token per byte, which makes the sanity
// properties checkable without pinning arbitrary counts.
func TestCountIsPositiveAndMonotonic(t *testing.T) {
	meta, err := parseVocabulary(rawInfo(t, testsupport.ByteVocabulary()))
	if err != nil {
		t.Fatalf("parseVocabulary: %v", err)
	}
	tok, algo, err := build(meta)
	if err != nil {
		t.Fatalf("build: %v", err)
	}
	m := &Model{Algorithm: algo, tok: tok}

	short, err := m.Count("hello")
	if err != nil {
		t.Fatalf("Count: %v", err)
	}
	if short <= 0 {
		t.Errorf("Count(hello) = %d, want > 0", short)
	}

	long, err := m.Count(strings.Repeat("hello world ", 40))
	if err != nil {
		t.Fatalf("Count: %v", err)
	}
	if long <= short {
		t.Errorf("Count(long) = %d, want > %d", long, short)
	}
}

func TestPatternsForFallsBackToOllamaDefault(t *testing.T) {
	if got := patternsFor("a-variant-that-does-not-exist", nil); got != nil {
		t.Errorf("patternsFor(unknown) = %v, want nil so Ollama applies its default", got)
	}
	for _, pre := range []string{"default", "llama3", "llama4", "qwen2", "qwen35", "qwen4"} {
		if len(patternsFor(pre, nil)) == 0 {
			t.Errorf("patternsFor(%q) is empty, want a pattern", pre)
		}
	}
}

// A vocabulary carrying the o200k_harmony markers is tokenized with the GPT-4o
// pretokenizer even though it declares the default variant.
func TestPatternsForDetectsO200kVocabulary(t *testing.T) {
	plain := []string{"hello", "world"}
	o200k := append(append([]string{}, plain...), "<|return|>", "<|call|>", "<|constrain|>")

	if got, want := patternsFor("default", o200k), gpt4oPretokenizer; len(got) != len(want) || got[0] != want[0] {
		t.Errorf("o200k vocabulary got the default pretokenizer, want the GPT-4o one")
	}
	if got := patternsFor("default", plain); len(got) != len(pretokenizers["default"]) {
		t.Errorf("plain vocabulary should keep the default pretokenizer, got %d patterns", len(got))
	}
	// An explicitly named variant is never overridden.
	if got, want := patternsFor("qwen2", o200k), pretokenizers["qwen2"]; got[0] != want[0] {
		t.Error("a declared variant must win over vocabulary detection")
	}
}

// spmBPEVocabulary is a tiny SentencePiece-style BPE vocabulary in the shape
// Gemma 4 ships: control tokens, ▁ word markers, single characters, and merges
// that build "▁hello" up from them.
func spmBPEVocabulary(family string, addBOS bool) map[string]any {
	tokens := []string{
		"<pad>", "<eos>", "<bos>", "<unk>", "<|turn>", "<turn|>",
		"▁", "h", "e", "l", "o",
		"▁h", "▁he", "▁hel", "▁hell", "▁hello",
	}
	types := make([]int32, len(tokens))
	for i := range types {
		types[i] = 1 // TOKEN_TYPE_NORMAL
	}
	for i := range 6 {
		types[i] = 3 // TOKEN_TYPE_CONTROL
	}
	return map[string]any{
		"tokenizer.ggml.model":         family,
		"tokenizer.ggml.pre":           "gemma4",
		"tokenizer.ggml.tokens":        tokens,
		"tokenizer.ggml.token_type":    types,
		"tokenizer.ggml.scores":        make([]float32, len(tokens)),
		"tokenizer.ggml.merges":        []string{"▁ h", "▁h e", "▁he l", "▁hel l", "▁hell o"},
		"tokenizer.ggml.bos_token_id":  2,
		"tokenizer.ggml.eos_token_id":  1,
		"tokenizer.ggml.add_bos_token": addBOS,
		"tokenizer.ggml.add_eos_token": false,
	}
}

func buildModel(t *testing.T, info map[string]any) *Model {
	t.Helper()
	meta, err := parseVocabulary(rawInfo(t, info))
	if err != nil {
		t.Fatalf("parseVocabulary: %v", err)
	}
	tok, algo, err := build(meta)
	if err != nil {
		t.Fatalf("build: %v", err)
	}
	return &Model{Algorithm: algo, tok: tok, leadingBOS: leadingBOS(meta.vocab)}
}

// Current Gemma 4 builds label their tokenizer "gemma4"; older ones label the
// same vocabulary "llama". Ollama's llama.cpp tokenizes both as SentencePiece
// BPE, so the new label must take the same path and produce the same pieces.
func TestGemma4FamilyTokenizesLikeLlamaLabel(t *testing.T) {
	// add_bos_token is true on both so the only difference is the label.
	llama := buildModel(t, spmBPEVocabulary("llama", true))
	gemma4 := buildModel(t, spmBPEVocabulary("gemma4", true))

	if gemma4.Algorithm != AlgoSPMBytePair {
		t.Fatalf("algorithm = %q, want %q", gemma4.Algorithm, AlgoSPMBytePair)
	}

	for _, text := range []string{
		"hello",
		" hello hello",
		"<|turn>hello<turn|>",
		"<bos><|turn>hello hello<turn|>",
		"hole",
	} {
		want, err := llama.Count(text)
		if err != nil {
			t.Fatalf("llama Count(%q): %v", text, err)
		}
		got, err := gemma4.Count(text)
		if err != nil {
			t.Fatalf("gemma4 Count(%q): %v", text, err)
		}
		if got != want {
			t.Errorf("Count(%q) = %d with family gemma4, %d with family llama", text, got, want)
		}
	}

	// Merges are applied: " hello" is one piece plus BOS, not one per letter.
	if got, _ := gemma4.Count(" hello"); got != 2 {
		t.Errorf("Count(\" hello\") = %d, want 2 (<bos> ▁hello)", got)
	}
	// Control tokens in rendered text stay single tokens.
	if got, _ := gemma4.Count("<|turn><turn|>"); got != 3 {
		t.Errorf("Count(\"<|turn><turn|>\") = %d, want 3 (<bos> <|turn> <turn|>)", got)
	}
}

// llama.cpp forces BOS on for the gemma4 family even when the metadata says
// add_bos_token=false. A renderer that writes <bos> itself must still be
// counted once, and text without one must still pay for it.
func TestGemma4FamilyForcesBOSOnce(t *testing.T) {
	m := buildModel(t, spmBPEVocabulary("gemma4", false))

	bare, err := m.Count(" hello")
	if err != nil {
		t.Fatalf("Count: %v", err)
	}
	if bare != 2 {
		t.Errorf("Count(\" hello\") = %d, want 2: BOS is added even though add_bos_token is false", bare)
	}

	withLiteral, err := m.Count("<bos> hello")
	if err != nil {
		t.Fatalf("Count: %v", err)
	}
	if withLiteral != bare {
		t.Errorf("Count(\"<bos> hello\") = %d, want %d: a rendered <bos> must not be counted twice", withLiteral, bare)
	}
}

// The older "llama"-labelled build keeps its metadata's add_bos_token, so its
// counts do not move.
func TestLlamaLabelKeepsDeclaredBOS(t *testing.T) {
	m := buildModel(t, spmBPEVocabulary("llama", false))
	if got, _ := m.Count(" hello"); got != 1 {
		t.Errorf("Count(\" hello\") = %d, want 1: add_bos_token=false must be honoured for the llama label", got)
	}
	if got, _ := m.Count("<bos> hello"); got != 2 {
		t.Errorf("Count(\"<bos> hello\") = %d, want 2: the literal <bos> is the only BOS", got)
	}
}

// qwen4 declares its own pretokenizer variant; it must resolve to a pattern
// that compiles and tokenizes, not to Ollama's byte-level default.
func TestQwen4PretokenizerCompiles(t *testing.T) {
	info := testsupport.ByteVocabulary()
	info["tokenizer.ggml.pre"] = "qwen4"
	m := buildModel(t, info)

	text := `{"type":"object","properties":{"location":{"type":"string"}}} café`
	got, err := m.Count(text)
	if err != nil {
		t.Fatalf("Count: %v", err)
	}
	// One token per byte under the fixture vocabulary, so every byte must
	// survive pretokenization.
	if want := testsupport.CountBytes(text); got != want {
		t.Errorf("Count = %d, want %d", got, want)
	}
}
