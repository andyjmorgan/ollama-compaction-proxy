package proxytest

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/andyjmorgan/ollama-compaction-proxy/internal/config"
)

// fakeAnthropic records the last count_tokens call and answers with a fixed
// status and body.
type fakeAnthropic struct {
	srv    *httptest.Server
	calls  int
	path   string
	query  string
	header http.Header
	body   string
}

func newFakeAnthropic(t *testing.T, status int, reply string) *fakeAnthropic {
	t.Helper()
	f := &fakeAnthropic{}
	f.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		data, _ := io.ReadAll(r.Body)
		f.calls++
		f.path, f.query, f.header, f.body = r.URL.Path, r.URL.RawQuery, r.Header.Clone(), string(data)
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Request-Id", "req_upstream")
		w.WriteHeader(status)
		_, _ = io.WriteString(w, reply)
	}))
	t.Cleanup(f.srv.Close)
	return f
}

func withAnthropic(url string) func(*config.Config) {
	return func(c *config.Config) { c.AnthropicURL = url }
}

func countRequest(body string) *http.Request {
	req := httptest.NewRequest(http.MethodPost, "/v1/messages/count_tokens?beta=true", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer oauth-token")
	req.Header.Set("Anthropic-Version", "2023-06-01")
	req.Header.Set("Anthropic-Beta", "oauth-2025-04-20")
	req.Header.Set("Cf-Connecting-Ip", "203.0.113.9")
	req.Header.Set("X-Slipspace-Identity", "sk_live_secret")
	return req
}

func TestCountTokensForwardsClaudeModels(t *testing.T) {
	up := newFakeAnthropic(t, http.StatusOK, `{"input_tokens":1234}`)
	h, fake := newProxy(t, withAnthropic(up.srv.URL))
	body := `{"model":"claude-opus-5-5","messages":[{"role":"user","content":"hi"}]}`

	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, countRequest(body))

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d: %s", rec.Code, rec.Body)
	}
	if got := mustJSON(t, rec.Body.Bytes())["input_tokens"]; got != float64(1234) {
		t.Errorf("input_tokens = %v, want Anthropic's 1234", got)
	}
	if got := rec.Header().Get("Request-Id"); got != "req_upstream" {
		t.Errorf("Request-Id = %q, want upstream's", got)
	}
	if up.path != "/v1/messages/count_tokens" || up.query != "beta=true" {
		t.Errorf("forwarded to %s?%s", up.path, up.query)
	}
	if up.body != body {
		t.Errorf("forwarded body changed:\n%s", up.body)
	}
	for name, want := range map[string]string{
		"Authorization":     "Bearer oauth-token",
		"Anthropic-Version": "2023-06-01",
		"Anthropic-Beta":    "oauth-2025-04-20",
	} {
		if got := up.header.Get(name); got != want {
			t.Errorf("forwarded %s = %q, want %q", name, got, want)
		}
	}
	for _, name := range []string{"Cf-Connecting-Ip", "X-Slipspace-Identity"} {
		if got := up.header.Get(name); got != "" {
			t.Errorf("forwarded %s = %q, want it dropped", name, got)
		}
	}
	if len(fake.CountReqs) != 0 {
		t.Errorf("local tokenizer called %d times for a Claude model", len(fake.CountReqs))
	}
}

func TestCountTokensRelaysAnthropicErrors(t *testing.T) {
	reply := `{"type":"error","error":{"type":"authentication_error","message":"invalid x-api-key"}}`
	up := newFakeAnthropic(t, http.StatusUnauthorized, reply)
	h, _ := newProxy(t, withAnthropic(up.srv.URL))

	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, countRequest(`{"model":"claude-haiku-4-5","messages":[]}`))

	if rec.Code != http.StatusUnauthorized || rec.Body.String() != reply {
		t.Errorf("got %d %s, want Anthropic's 401 verbatim", rec.Code, rec.Body)
	}
}

func TestCountTokensUnreachableAnthropic(t *testing.T) {
	up := newFakeAnthropic(t, http.StatusOK, `{}`)
	up.srv.Close()
	h, _ := newProxy(t, withAnthropic(up.srv.URL))

	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, countRequest(`{"model":"claude-opus-5-5","messages":[]}`))

	if rec.Code != http.StatusBadGateway {
		t.Errorf("status = %d, want 502", rec.Code)
	}
}

func TestCountTokensKeepsLocalModelsLocal(t *testing.T) {
	up := newFakeAnthropic(t, http.StatusOK, `{"input_tokens":1}`)
	h, fake := newProxy(t, withAnthropic(up.srv.URL))
	fake.TokenCount = 42

	// Prefixed names are always local, even one that looks like a Claude id.
	for _, model := range []string{"agent/qwen3.6:35b-a3b", "gemma4:26b", "agent/claude-lookalike"} {
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, countRequest(`{"model":"`+model+`","messages":[{"role":"user","content":"hi"}]}`))
		if rec.Code != http.StatusOK {
			t.Fatalf("%s: status = %d: %s", model, rec.Code, rec.Body)
		}
		if got := mustJSON(t, rec.Body.Bytes())["input_tokens"]; got != float64(42) {
			t.Errorf("%s: input_tokens = %v, want local 42", model, got)
		}
	}
	if up.calls != 0 {
		t.Errorf("Anthropic called %d times for local models", up.calls)
	}
}
