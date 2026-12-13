//go:build parity

// Package parity characterizes drift between this service's estimate and the
// prompt token count Ollama actually reports.
//
// This is a validation harness, not part of the API contract. It never fails on
// non-zero drift: its job is to tell us how large the drift is, per model and
// per request shape, so a tolerance can be chosen from evidence.
//
// It needs a real Ollama with the models installed, and it loads them, so it is
// behind a build tag:
//
//	OLLAMA_URL=http://192.168.69.28:11434 go test -tags parity ./internal/parity/ -v
//
// The Ollama it targets may be production, so each measurement is one short
// /api/chat call with num_predict 1 and keep_alive -1, and never sets num_ctx
// (which would make Ollama reload the model). Set PARITY_ACTUALS to a file path
// to cache the measured counts: a later run reads them back instead of calling
// Ollama again, which lets a before/after comparison cost one set of requests.
package parity

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"sort"
	"strings"
	"testing"
	"text/tabwriter"
	"time"

	"github.com/ollama/ollama/anthropic"

	"github.com/andyjmorgan/ollama-compaction-proxy/tokenizer-service/internal/httpapi"
	"github.com/andyjmorgan/ollama-compaction-proxy/tokenizer-service/internal/ollama"
	"github.com/andyjmorgan/ollama-compaction-proxy/tokenizer-service/internal/tokenizer"
)

// defaultModels are the models served in production. Override with
// PARITY_MODELS.
var defaultModels = []string{
	"qwen4:35b-a3b",
	"gemma4:26b",
}

// shape is one representative request, per spec section 18.
//
// A native shape is an Ollama /api/chat body without the model. An anthropic
// shape is an Anthropic Messages body: the service receives it with
// X-Tokenizer-Dialect: anthropic, and Ollama receives it after the same
// conversion its /v1/messages endpoint applies.
type shape struct {
	name      string
	anthropic bool
	body      map[string]any
}

var weatherTool = map[string]any{
	"type": "function",
	"function": map[string]any{
		"name":        "get_weather",
		"description": "Get the current weather for a location",
		"parameters": map[string]any{
			"type": "object",
			"properties": map[string]any{
				"location": map[string]any{"type": "string", "description": "City and country"},
				"unit":     map[string]any{"type": "string", "enum": []string{"celsius", "fahrenheit"}},
			},
			"required": []string{"location"},
		},
	},
}

var anthropicWeatherTool = map[string]any{
	"name":        "get_weather",
	"description": "Get the current weather for a location",
	"input_schema": map[string]any{
		"type": "object",
		"properties": map[string]any{
			"location": map[string]any{"type": "string", "description": "City and country"},
		},
		"required": []string{"location"},
	},
}

var userOnly = []map[string]any{{"role": "user", "content": "Explain Kubernetes."}}

var shapes = []shape{
	{name: "user", body: map[string]any{"messages": userOnly}},
	{
		name: "system+user",
		body: map[string]any{"messages": []map[string]any{
			{"role": "system", "content": "You are a terse assistant. Answer in one sentence."},
			{"role": "user", "content": "Explain Kubernetes."},
		}},
	},
	{name: "think on", body: map[string]any{"messages": userOnly, "think": true}},
	{name: "think off", body: map[string]any{"messages": userOnly, "think": false}},
	{
		name: "multi-turn",
		body: map[string]any{"messages": []map[string]any{
			{"role": "system", "content": "You are a terse assistant."},
			{"role": "user", "content": "Explain Kubernetes."},
			{"role": "assistant", "content": "It orchestrates containers across a cluster."},
			{"role": "user", "content": "How does scheduling work?"},
			{"role": "assistant", "content": "The scheduler binds pods to nodes by fit and priority."},
			{"role": "user", "content": "And rescheduling?"},
		}},
	},
	{
		name: "tools",
		body: map[string]any{
			"messages": []map[string]any{{"role": "user", "content": "What is the weather in Dublin?"}},
			"tools":    []map[string]any{weatherTool},
		},
	},
	{
		name: "tools think off",
		body: map[string]any{
			"messages": []map[string]any{{"role": "user", "content": "What is the weather in Dublin?"}},
			"tools":    []map[string]any{weatherTool},
			"think":    false,
		},
	},
	{
		name: "tool call+result",
		body: map[string]any{
			"messages": []map[string]any{
				{"role": "user", "content": "What is the weather in Dublin?"},
				{"role": "assistant", "tool_calls": []map[string]any{{
					"function": map[string]any{"name": "get_weather", "arguments": map[string]any{"location": "Dublin"}},
				}}},
				{"role": "tool", "tool_name": "get_weather", "content": "12C, raining"},
				{"role": "user", "content": "Should I bring an umbrella?"},
			},
			"tools": []map[string]any{weatherTool},
		},
	},
	{
		name:      "anthropic system+tools",
		anthropic: true,
		body: map[string]any{
			"max_tokens": 1024,
			"system":     "You are a terse assistant.",
			"messages":   []map[string]any{{"role": "user", "content": "What is the weather in Dublin?"}},
			"tools":      []map[string]any{anthropicWeatherTool},
		},
	},
	{
		name:      "anthropic tool_use+result",
		anthropic: true,
		body: map[string]any{
			"max_tokens": 1024,
			"system":     []map[string]any{{"type": "text", "text": "You are a terse assistant."}},
			"messages": []map[string]any{
				{"role": "user", "content": "What is the weather in Dublin?"},
				{"role": "assistant", "content": []map[string]any{
					{"type": "text", "text": "Let me check."},
					{"type": "tool_use", "id": "toolu_01", "name": "get_weather", "input": map[string]any{"location": "Dublin"}},
				}},
				{"role": "user", "content": []map[string]any{
					{"type": "tool_result", "tool_use_id": "toolu_01", "content": "12C, raining"},
				}},
			},
			"tools": []map[string]any{anthropicWeatherTool},
		},
	},
}

type row struct {
	model     string
	shape     string
	estimated int
	actual    int
	err       string
}

func (r row) diff() int { return r.estimated - r.actual }

func (r row) diffPct() float64 {
	if r.actual == 0 {
		return 0
	}
	return float64(r.diff()) / float64(r.actual) * 100
}

func TestDriftAgainstOllama(t *testing.T) {
	baseURL := os.Getenv("OLLAMA_URL")
	if baseURL == "" {
		t.Skip("set OLLAMA_URL to run the parity harness")
	}

	models := defaultModels
	if env := os.Getenv("PARITY_MODELS"); env != "" {
		models = strings.Split(env, ",")
	}

	actuals := loadActuals(t, os.Getenv("PARITY_ACTUALS"))
	defer saveActuals(t, os.Getenv("PARITY_ACTUALS"), actuals)

	// Loading a model can be slow on a cold cache.
	hc := &http.Client{Timeout: 10 * time.Minute}
	client := ollama.New(baseURL, hc)
	svc := httpapi.New(tokenizer.NewProvider(client), slog.New(slog.DiscardHandler))

	var rows []row
	for _, model := range models {
		model = strings.TrimSpace(model)
		t.Run(model, func(t *testing.T) {
			for _, s := range shapes {
				t.Run(s.name, func(t *testing.T) {
					body := make(map[string]any, len(s.body)+1)
					for k, v := range s.body {
						body[k] = v
					}
					body["model"] = model

					key := model + "|" + s.name
					actual, ok := actuals[key]
					if !ok {
						var err error
						actual, err = promptEvalCount(t.Context(), hc, baseURL, body, s.anthropic)
						if err != nil {
							t.Fatalf("measure: %v", err)
						}
						actuals[key] = actual
					}

					r := row{model: model, shape: s.name, actual: actual}
					estimated, err := estimate(svc, body, s.anthropic)
					if err != nil {
						// Record rather than stop: a rejected model is a
						// result the report should show.
						r.err = err.Error()
						rows = append(rows, r)
						t.Errorf("estimate: %v", err)
						return
					}
					r.estimated = estimated
					rows = append(rows, r)
					t.Logf("estimated %d, actual %d, diff %+d (%+.1f%%)", r.estimated, r.actual, r.diff(), r.diffPct())
				})
			}
		})
	}

	report(t, rows)
}

// estimate calls the service in process, exactly as a consumer would.
func estimate(svc http.Handler, body map[string]any, anthropicDialect bool) (int, error) {
	raw, err := json.Marshal(body)
	if err != nil {
		return 0, err
	}

	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/count-tokens", bytes.NewReader(raw))
	if anthropicDialect {
		req.Header.Set("X-Tokenizer-Dialect", "anthropic")
	}
	svc.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		return 0, fmt.Errorf("service returned %d: %s", rec.Code, strings.TrimSpace(rec.Body.String()))
	}

	var resp struct {
		Tokens int `json:"tokens"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		return 0, err
	}
	return resp.Tokens, nil
}

// promptEvalCount asks Ollama how many prompt tokens the request really costs.
//
// num_predict is 1, so Ollama evaluates the prompt and samples a single token.
// keep_alive -1 leaves the model resident, and num_ctx is never sent, so the
// call does not change what is loaded. This is a measurement for the harness
// only; the service itself must never obtain a count this way.
func promptEvalCount(ctx context.Context, hc *http.Client, baseURL string, body map[string]any, anthropicDialect bool) (int, error) {
	req := make(map[string]any, len(body)+3)
	if anthropicDialect {
		// Convert exactly as Ollama's /v1/messages endpoint does, then
		// measure through /api/chat like every other shape.
		raw, err := json.Marshal(body)
		if err != nil {
			return 0, err
		}
		var wire anthropic.MessagesRequest
		if err := json.Unmarshal(raw, &wire); err != nil {
			return 0, err
		}
		chat, err := anthropic.FromMessagesRequest(wire)
		if err != nil {
			return 0, err
		}
		raw, err = json.Marshal(chat)
		if err != nil {
			return 0, err
		}
		if err := json.Unmarshal(raw, &req); err != nil {
			return 0, err
		}
	} else {
		for k, v := range body {
			req[k] = v
		}
	}
	req["stream"] = false
	req["keep_alive"] = -1
	req["options"] = map[string]any{"num_predict": 1}

	raw, err := json.Marshal(req)
	if err != nil {
		return 0, err
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost,
		strings.TrimRight(baseURL, "/")+"/api/chat", bytes.NewReader(raw))
	if err != nil {
		return 0, err
	}
	httpReq.Header.Set("Content-Type", "application/json")

	resp, err := hc.Do(httpReq)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()

	var decoded struct {
		PromptEvalCount int    `json:"prompt_eval_count"`
		Error           string `json:"error"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&decoded); err != nil {
		return 0, err
	}
	if decoded.Error != "" {
		return 0, fmt.Errorf("ollama: %s", decoded.Error)
	}
	if decoded.PromptEvalCount == 0 {
		return 0, fmt.Errorf("ollama reported no prompt_eval_count")
	}
	return decoded.PromptEvalCount, nil
}

func loadActuals(t *testing.T, path string) map[string]int {
	t.Helper()
	actuals := map[string]int{}
	if path == "" {
		return actuals
	}
	raw, err := os.ReadFile(path)
	if os.IsNotExist(err) {
		return actuals
	}
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	if err := json.Unmarshal(raw, &actuals); err != nil {
		t.Fatalf("decode %s: %v", path, err)
	}
	return actuals
}

func saveActuals(t *testing.T, path string, actuals map[string]int) {
	t.Helper()
	if path == "" {
		return
	}
	raw, err := json.MarshalIndent(actuals, "", "  ")
	if err != nil {
		t.Errorf("encode actuals: %v", err)
		return
	}
	if err := os.WriteFile(path, raw, 0o644); err != nil {
		t.Errorf("write %s: %v", path, err)
	}
}

func report(t *testing.T, rows []row) {
	t.Helper()
	if len(rows) == 0 {
		return
	}

	var b strings.Builder
	b.WriteString("\ndrift against ollama prompt_eval_count\n\n")
	w := tabwriter.NewWriter(&b, 0, 0, 2, ' ', 0)
	fmt.Fprintln(w, "MODEL\tSHAPE\tESTIMATED\tACTUAL\tDIFF\tDIFF%")
	for _, r := range rows {
		if r.err != "" {
			fmt.Fprintf(w, "%s\t%s\terror\t%d\t\t%s\n", r.model, r.shape, r.actual, r.err)
			continue
		}
		fmt.Fprintf(w, "%s\t%s\t%d\t%d\t%+d\t%+.1f%%\n", r.model, r.shape, r.estimated, r.actual, r.diff(), r.diffPct())
	}

	// Worst absolute drift per model is what a consumer would size a margin on.
	worst := map[string]float64{}
	for _, r := range rows {
		if r.err == "" && abs(r.diffPct()) > abs(worst[r.model]) {
			worst[r.model] = r.diffPct()
		}
	}
	models := make([]string, 0, len(worst))
	for m := range worst {
		models = append(models, m)
	}
	sort.Strings(models)

	fmt.Fprintln(w, "\tSUMMARY\t\t\t\t")
	for _, m := range models {
		fmt.Fprintf(w, "%s\tworst drift\t\t\t\t%+.1f%%\n", m, worst[m])
	}
	w.Flush()

	t.Log(b.String())
}

func abs(f float64) float64 {
	if f < 0 {
		return -f
	}
	return f
}
