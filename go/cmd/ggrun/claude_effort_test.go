package main

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/raketenkater/ggrun/pkg/claudeauto"
)

// Tests must not ask whatever server happens to listen on a test port for its
// effort levels; the tests below set the real lookup explicitly.
func init() { claudeDefaultEffort = func(_, want string) string { return want } }

func TestClaudeProfileDefaultEffortFollowsServedTemplate(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, `{"chat_template_caps":{"reasoning_effort_levels":["low","medium","high","max"],"reasoning_effort_rejected":["minimal","xhigh"]}}`)
	}))
	defer srv.Close()
	saved := claudeDefaultEffort
	defer func() { claudeDefaultEffort = saved }()
	claudeDefaultEffort = claudeauto.DefaultEffort
	args := []string{"llama-server", "--ctx-size", "131072"}
	if got := claudeClientProfileAt(args, 0, srv.URL).Policy.Effort; got != "max" {
		t.Fatalf("default effort for a template without xhigh = %q, want max", got)
	}
	if got := claudeClientProfileAt(args, 0, "http://127.0.0.1:1").Policy.Effort; got != "xhigh" {
		t.Fatalf("unreachable backend must keep xhigh, got %q", got)
	}
	if got := claudeClientProfileAt(args, 0, srv.URL); got.Validate() != nil {
		t.Fatalf("mapped profile must stay valid: %v", got.Validate())
	}
}

func TestClaudeEnvKeepsUserEffortOverModelDefault(t *testing.T) {
	saved := claudeDefaultEffort
	defer func() { claudeDefaultEffort = saved }()
	claudeDefaultEffort = func(_, _ string) string { return "max" }
	t.Setenv("CLAUDE_CODE_EFFORT_LEVEL", "medium")
	env := strings.Join(claudeCodeEnv("127.0.0.1", 8080, []string{"llama-server", "--ctx-size", "65536"}, 0), "\n")
	if !strings.Contains(env, "CLAUDE_CODE_EFFORT_LEVEL=medium") {
		t.Fatalf("the user's effort must win over the model default:\n%s", env)
	}
	t.Setenv("CLAUDE_CODE_EFFORT_LEVEL", "")
	env = strings.Join(claudeCodeEnv("127.0.0.1", 8080, []string{"llama-server", "--ctx-size", "65536"}, 0), "\n")
	if !strings.Contains(env, "CLAUDE_CODE_EFFORT_LEVEL=max") {
		t.Fatalf("without a user choice the model default applies:\n%s", env)
	}
}
