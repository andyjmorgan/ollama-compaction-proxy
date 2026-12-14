package tokenizer

import (
	"context"
	"testing"

	"github.com/andyjmorgan/ollama-compaction-proxy/tokenizer-service/internal/ollama"
	"github.com/andyjmorgan/ollama-compaction-proxy/tokenizer-service/internal/testsupport"
)

// TestProviderPrefersResolvedRenderer checks the renderer Ollama reports in
// /api/show wins over the modelfile directive, and that the directive is used
// when the reported name is missing or unknown to the renderers package.
func TestProviderPrefersResolvedRenderer(t *testing.T) {
	fake := testsupport.NewOllama(t, map[string]testsupport.Model{
		"resolved": {Renderer: "gemma4", ResolvedRenderer: "gemma4-large", Template: testsupport.StubTemplate},
		"empty":    {Renderer: "gemma4", Template: testsupport.StubTemplate},
		"unknown":  {Renderer: "gemma4", ResolvedRenderer: "gemma9-huge", Template: testsupport.StubTemplate},
	})
	p := NewProvider(ollama.New(fake.URL, nil))

	for id, want := range map[string]string{
		"resolved": "gemma4-large",
		"empty":    "gemma4",
		"unknown":  "gemma4",
	} {
		m, _, err := p.ForModel(context.Background(), id)
		if err != nil {
			t.Fatalf("ForModel(%q): %v", id, err)
		}
		if m.Renderer != want {
			t.Errorf("ForModel(%q).Renderer = %q, want %q", id, m.Renderer, want)
		}
	}
}
