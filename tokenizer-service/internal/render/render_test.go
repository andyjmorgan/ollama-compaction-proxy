package render_test

import (
	"encoding/json"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/model/renderers"
	"strings"
	"testing"

	"github.com/andyjmorgan/ollama-compaction-proxy/tokenizer-service/internal/extract"
	"github.com/andyjmorgan/ollama-compaction-proxy/tokenizer-service/internal/render"
)

func parse(t *testing.T, body string) *extract.Request {
	t.Helper()
	req, err := extract.Parse([]byte(body))
	if err != nil {
		t.Fatalf("extract.Parse: %v", err)
	}
	return req
}

const chatTemplate = `{{- range .Messages }}<|{{ .Role }}|>{{ .Content }}{{ end }}`

func TestTierSelection(t *testing.T) {
	cases := []struct {
		name  string
		model render.Model
		want  render.Tier
	}{
		{"renderer wins over template", render.Model{Renderer: "gemma4", Template: "{{ .Prompt }}"}, render.TierRenderer},
		{"qwen4 renderer is known", render.Model{Renderer: "qwen4", Template: "{{ .Prompt }}"}, render.TierRenderer},
		{"template when no renderer", render.Model{Template: chatTemplate}, render.TierTemplate},
		{"concat when neither", render.Model{}, render.TierConcat},
		{"unknown renderer degrades to template", render.Model{Renderer: "nope", Template: chatTemplate}, render.TierTemplate},
		{"unknown renderer and no template degrades to concat", render.Model{Renderer: "nope"}, render.TierConcat},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := render.Render(parse(t, `{"model":"m","messages":[{"role":"user","content":"hello"}]}`), tc.model)
			if got.Tier != tc.want {
				t.Errorf("Tier = %q, want %q (fallback %q)", got.Tier, tc.want, got.Fallback)
			}
			if !strings.Contains(got.Text, "hello") {
				t.Errorf("rendered text lost the prompt: %q", got.Text)
			}
		})
	}
}

// Every tier must preserve prompt text; a renderer failure must never silently
// drop content.
func TestUnknownRendererKeepsContentAndRecordsReason(t *testing.T) {
	got := render.Render(parse(t, `{"model":"m","prompt":"hello"}`), render.Model{Renderer: "no-such-renderer"})

	if !strings.Contains(got.Text, "hello") {
		t.Errorf("text = %q, want it to contain the prompt", got.Text)
	}
	if got.Fallback == "" {
		t.Error("Fallback is empty, want the reason the renderer was skipped")
	}
}

func TestContentBlockNormalization(t *testing.T) {
	cases := []struct {
		name string
		body string
		want []string
	}{
		{
			"anthropic text blocks",
			`{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"alpha"},{"type":"text","text":"beta"}]}]}`,
			[]string{"alpha", "beta"},
		},
		{
			"openai responses input list",
			`{"model":"m","input":[{"role":"user","content":[{"type":"input_text","text":"gamma"}]}]}`,
			[]string{"gamma"},
		},
		{
			"input as bare string",
			`{"model":"m","input":"delta"}`,
			[]string{"delta"},
		},
		{
			"plain string array content",
			`{"model":"m","messages":[{"role":"user","content":["epsilon","zeta"]}]}`,
			[]string{"epsilon", "zeta"},
		},
		{
			"system and instructions both kept",
			`{"model":"m","system":"eta","instructions":"theta","prompt":"iota"}`,
			[]string{"eta", "theta", "iota"},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := render.Render(parse(t, tc.body), render.Model{Template: chatTemplate})
			for _, want := range tc.want {
				if !strings.Contains(got.Text, want) {
					t.Errorf("text %q missing %q", got.Text, want)
				}
			}
		})
	}
}

func TestMediaBlocksCountedButNotPricedAsText(t *testing.T) {
	got := render.Render(parse(t, `{"model":"m","messages":[{"role":"user","content":[
		{"type":"text","text":"describe"},
		{"type":"image","source":{"data":"AAAA"}},
		{"type":"input_audio","audio":{"data":"BBBB"}}]}]}`), render.Model{Template: chatTemplate})

	if got.Media != 2 {
		t.Errorf("Media = %d, want 2", got.Media)
	}
	if strings.Contains(got.Text, "AAAA") || strings.Contains(got.Text, "BBBB") {
		t.Errorf("media payload leaked into rendered text: %q", got.Text)
	}
	if !strings.Contains(got.Text, "describe") {
		t.Errorf("text lost the accompanying prompt: %q", got.Text)
	}
}

// Malformed tools still cost tokens, so they must reach the rendered text
// rather than being dropped.
func TestUnparseableToolsStillCounted(t *testing.T) {
	got := render.Render(parse(t, `{"model":"m","prompt":"hi","tools":["not-a-tool-object"]}`),
		render.Model{Template: chatTemplate})

	if !strings.Contains(got.Text, "not-a-tool-object") {
		t.Errorf("text = %q, want the raw tool JSON retained", got.Text)
	}
}

func TestToolCallsAndResultsCounted(t *testing.T) {
	got := render.Render(parse(t, `{"model":"m","messages":[
		{"role":"assistant","tool_calls":[{"function":{"name":"get_weather","arguments":{"location":"Dublin"}}}]},
		{"role":"tool","tool_name":"get_weather","content":"12C and raining"}]}`),
		render.Model{Renderer: "gemma4", Template: "{{ .Prompt }}"})

	for _, want := range []string{"get_weather", "Dublin", "12C and raining"} {
		if !strings.Contains(got.Text, want) {
			t.Errorf("rendered text %q missing %q", got.Text, want)
		}
	}
}

// The renderer must produce real chat markup, not just the bare text.
func TestRendererEmitsChatMarkup(t *testing.T) {
	got := render.Render(parse(t, `{"model":"m","messages":[{"role":"user","content":"hi"}]}`),
		render.Model{Renderer: "gemma4", Template: "{{ .Prompt }}"})

	if got.Tier != render.TierRenderer {
		t.Fatalf("Tier = %q, want %q", got.Tier, render.TierRenderer)
	}
	if len(got.Text) <= len("hi") {
		t.Errorf("text = %q, want chat markup around the prompt", got.Text)
	}
}

// OpenAI Responses items carry payloads outside "content": function_call in
// "arguments", function_call_output in "output". Both cost tokens.
func TestResponsesToolItemsCounted(t *testing.T) {
	got := render.Render(parse(t, `{"model":"m","input":[
		{"type":"message","role":"user","content":[{"type":"input_text","text":"look it up"}]},
		{"type":"function_call","name":"lookup","arguments":"{\"city\":\"Dublin\"}","call_id":"c1"},
		{"type":"function_call_output","call_id":"c1","output":"a very large tool result payload"}]}`),
		render.Model{Template: chatTemplate})

	for _, want := range []string{"look it up", "Dublin", "a very large tool result payload"} {
		if !strings.Contains(got.Text, want) {
			t.Errorf("rendered text %q missing %q", got.Text, want)
		}
	}
}

func TestNativeThinkingAndToolResultIdentitySurviveNormalization(t *testing.T) {
	const body = `{"model":"test","think":false,"messages":[{"role":"user","content":"Find alpha."},{"role":"assistant","thinking":"Remember the owner is Ada."},{"role":"assistant","tool_calls":[{"id":"call_one","function":{"name":"lookup","arguments":{"name":"alpha"}}}]},{"role":"tool","tool_call_id":"call_one","content":"Owner Ada; count 7391."}]}`
	var native struct {
		Messages []api.Message `json:"messages"`
	}
	if err := json.Unmarshal([]byte(body), &native); err != nil {
		t.Fatal(err)
	}
	for _, renderer := range []string{"glimmer", "gemma4"} {
		t.Run(renderer, func(t *testing.T) {
			want, err := renderers.RenderWithRenderer(renderer, native.Messages, nil, &api.ThinkValue{Value: false})
			if err != nil {
				t.Fatal(err)
			}
			got := render.Render(parse(t, body), render.Model{Renderer: renderer})
			if got.Text != want {
				t.Fatalf("native message fields lost\ngot: %q\nwant: %q", got.Text, want)
			}
		})
	}
}

const weatherTools = `"tools":[{"type":"function","function":{"name":"get_weather",` +
	`"description":"Get the current weather for a location",` +
	`"parameters":{"type":"object","properties":{"location":{"type":"string"}}}}}]`

// A model whose renderer is unknown to this build ships only a placeholder
// template. That placeholder keeps the last user turn and nothing else, so it
// must not be mistaken for a usable template: every message and every tool
// definition still has to be counted.
func TestUnknownRendererWithPlaceholderTemplateKeepsHistoryAndTools(t *testing.T) {
	req := parse(t, `{"model":"m","messages":[`+
		`{"role":"system","content":"Be terse."},`+
		`{"role":"user","content":"first question"},`+
		`{"role":"assistant","content":"first answer"},`+
		`{"role":"user","content":"second question"}],`+weatherTools+`}`)

	got := render.Render(req, render.Model{Renderer: "no-such-renderer", Template: "{{ .Prompt }}"})

	if got.Tier != render.TierConcat {
		t.Errorf("Tier = %q, want %q", got.Tier, render.TierConcat)
	}
	for _, want := range []string{"Be terse.", "first question", "first answer", "second question", "get_weather", "Get the current weather"} {
		if !strings.Contains(got.Text, want) {
			t.Errorf("text lost %q: %q", want, got.Text)
		}
	}
	if !strings.Contains(got.Fallback, "no-such-renderer") || !strings.Contains(got.Fallback, "does not render messages") {
		t.Errorf("Fallback = %q, want the renderer and the placeholder template named", got.Fallback)
	}
}

// When the stand-in template renders messages but ignores tools, the tool
// definitions the renderer would have sent are appended rather than dropped.
func TestUnknownRendererWithToollessTemplateAppendsTools(t *testing.T) {
	req := parse(t, `{"model":"m","messages":[{"role":"user","content":"hello"}],`+weatherTools+`}`)

	got := render.Render(req, render.Model{Renderer: "no-such-renderer", Template: chatTemplate})

	if got.Tier != render.TierTemplate {
		t.Errorf("Tier = %q, want %q", got.Tier, render.TierTemplate)
	}
	if !strings.Contains(got.Text, "<|user|>hello") {
		t.Errorf("template output missing: %q", got.Text)
	}
	if !strings.Contains(got.Text, "Get the current weather") {
		t.Errorf("tool definition dropped: %q", got.Text)
	}
	if !strings.Contains(got.Fallback, "tools appended") {
		t.Errorf("Fallback = %q, want it to record that tools were appended", got.Fallback)
	}
}

// A model with no renderer whose own template ignores tools really does not
// send them, so they stay uncounted; only a stand-in for a renderer is held to
// the renderer's behavior.
func TestTemplateModelThatIgnoresToolsIsUnchanged(t *testing.T) {
	req := parse(t, `{"model":"m","messages":[{"role":"user","content":"hello"}],`+weatherTools+`}`)

	got := render.Render(req, render.Model{Template: chatTemplate})

	if strings.Contains(got.Text, "get_weather") {
		t.Errorf("tools appended for a template-only model: %q", got.Text)
	}
	if got.Fallback != "" {
		t.Errorf("Fallback = %q, want none", got.Fallback)
	}
}

// With no renderer and no template, concatenation counts tool definitions and
// the payload of earlier tool calls, not just message text.
func TestConcatKeepsToolsAndToolCalls(t *testing.T) {
	req := parse(t, `{"model":"m","messages":[`+
		`{"role":"user","content":"weather?"},`+
		`{"role":"assistant","tool_calls":[{"function":{"name":"get_weather","arguments":{"location":"Dublin"}}}]},`+
		`{"role":"tool","tool_name":"get_weather","content":"12C"}],`+weatherTools+`}`)

	got := render.Render(req, render.Model{Renderer: "no-such-renderer"})

	if got.Tier != render.TierConcat {
		t.Fatalf("Tier = %q, want %q", got.Tier, render.TierConcat)
	}
	for _, want := range []string{"Dublin", "12C", "Get the current weather"} {
		if !strings.Contains(got.Text, want) {
			t.Errorf("text lost %q: %q", want, got.Text)
		}
	}
}

// qwen4 is rendered by Ollama's own renderer, with chat scaffolding and tool
// definitions, rather than reduced to the bare prompt.
func TestQwen4RendersScaffoldingAndTools(t *testing.T) {
	req := parse(t, `{"model":"m","messages":[{"role":"user","content":"hello"}],`+weatherTools+`}`)

	got := render.Render(req, render.Model{Renderer: "qwen4", Template: "{{ .Prompt }}", Thinking: true})

	if got.Tier != render.TierRenderer || got.Fallback != "" {
		t.Fatalf("Tier = %q, Fallback = %q; want the renderer tier with no fallback", got.Tier, got.Fallback)
	}
	if !strings.Contains(got.Text, "hello") || !strings.Contains(got.Text, "get_weather") {
		t.Errorf("rendered text missing prompt or tools: %q", got.Text)
	}
	if len(got.Text) <= len("hello")+len("get_weather") {
		t.Errorf("rendered text has no chat scaffolding: %q", got.Text)
	}
}

func TestKnownRenderer(t *testing.T) {
	for name, want := range map[string]bool{
		"gemma4":       true,
		"gemma4-large": true,
		"qwen4":        true,
		"glimmer":      true,
		"gemma9-huge":  false,
		"":             false,
	} {
		if got := render.KnownRenderer(name); got != want {
			t.Errorf("KnownRenderer(%q) = %v, want %v", name, got, want)
		}
	}
}
