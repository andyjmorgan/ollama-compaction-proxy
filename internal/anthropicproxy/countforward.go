package anthropicproxy

import (
	"bytes"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/andyjmorgan/ollama-compaction-proxy/internal/httpapi"
)

// countForwardTimeout bounds a forwarded count_tokens call. Clients treat
// counting as a fast preflight; a hung upstream must not hold them.
const countForwardTimeout = 60 * time.Second

// isAnthropicModel reports whether model is a real Claude model rather than a
// local one. Anthropic model ids all start with "claude-"; local models
// arrive with the gateway prefix or as bare Ollama names.
func isAnthropicModel(model string) bool {
	return strings.HasPrefix(model, "claude-")
}

// forwardedCountHeader reports whether a client header is relayed to
// Anthropic. Credentials and Anthropic protocol headers pass; edge, gateway
// and hop-by-hop headers stay here.
func forwardedCountHeader(name string) bool {
	switch http.CanonicalHeaderKey(name) {
	case "Authorization", "X-Api-Key", "Content-Type", "Accept", "User-Agent", "X-App":
		return true
	}
	lower := strings.ToLower(name)
	return strings.HasPrefix(lower, "anthropic-") || strings.HasPrefix(lower, "x-stainless-")
}

// forwardCountTokens relays a count_tokens call for a Claude model to the
// Anthropic API verbatim, using the caller's own credentials, and returns
// Anthropic's response as is.
func (h *Handler) forwardCountTokens(w http.ResponseWriter, r *http.Request, body []byte) {
	url := h.cfg.AnthropicURL + "/v1/messages/count_tokens"
	if r.URL.RawQuery != "" {
		url += "?" + r.URL.RawQuery
	}
	out, err := http.NewRequestWithContext(r.Context(), http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		httpapi.WriteError(w, httpapi.DialectAnthropic, http.StatusBadGateway, "token counting unavailable")
		return
	}
	for name, values := range r.Header {
		if forwardedCountHeader(name) {
			out.Header[name] = values
		}
	}

	resp, err := h.anthropic.Do(out)
	if err != nil {
		h.log.Error("count_tokens forward failed", "error", err)
		httpapi.WriteError(w, httpapi.DialectAnthropic, http.StatusBadGateway, "token counting unavailable")
		return
	}
	defer func() { _ = resp.Body.Close() }()

	for _, name := range []string{"Content-Type", "Request-Id", "Retry-After"} {
		if v := resp.Header.Get(name); v != "" {
			w.Header().Set(name, v)
		}
	}
	w.WriteHeader(resp.StatusCode)
	_, _ = io.Copy(w, resp.Body)
}
