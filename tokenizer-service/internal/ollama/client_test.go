package ollama

import "testing"

func TestShowRenderer(t *testing.T) {
	known := func(name string) bool { return name == "gemma4" || name == "gemma4-large" }
	const modelfile = "FROM /blob\nTEMPLATE {{ .Prompt }}\nRENDERER gemma4\n"

	tests := []struct {
		name string
		show Show
		want string
	}{
		{"resolved name present", Show{Modelfile: modelfile, ResolvedRenderer: "gemma4-large"}, "gemma4-large"},
		{"resolved name empty", Show{Modelfile: modelfile}, "gemma4"},
		{"resolved name unknown", Show{Modelfile: modelfile, ResolvedRenderer: "gemma9-huge"}, "gemma4"},
		{"resolved name only", Show{ResolvedRenderer: "gemma4-large"}, "gemma4-large"},
		{"neither", Show{Modelfile: "FROM /blob\n"}, ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.show.Renderer(known); got != tt.want {
				t.Errorf("Renderer() = %q, want %q", got, tt.want)
			}
		})
	}
}
