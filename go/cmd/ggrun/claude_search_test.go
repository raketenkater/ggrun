package main

import (
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/raketenkater/ggrun/pkg/claudesession"
	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/websearch"
)

func searchOn(t *testing.T) { t.Helper(); t.Setenv("GGRUN_CLAUDE_SEARCH", "") }

func probeOK() (string, error) { return "a test query got 5 results from duckduckgo-html", nil }
func probeFail() (string, error) {
	return "", errors.New("no source returned results (duckduckgo-html: blocked (bot check (HTTP 202 without results)))")
}
func probeMustNot(t *testing.T) searchProbe {
	return func() (string, error) { t.Fatal("probe must not run"); return "", nil }
}

func TestSearchMCPCheckedWiresBuiltinServer(t *testing.T) {
	searchOn(t)
	got, msg := claudeCodeSearchMCPArgs(nil, false, "auto", "http://search.example.org", probeOK)
	if len(got) < 2 || got[0] != "--mcp-config" {
		t.Fatalf("args %v", got)
	}
	var cfg struct {
		MCPServers map[string]struct {
			Command string            `json:"command"`
			Args    []string          `json:"args"`
			Env     map[string]string `json:"env"`
		} `json:"mcpServers"`
	}
	if err := json.Unmarshal([]byte(got[1]), &cfg); err != nil {
		t.Fatalf("mcp config is not JSON: %v", err)
	}
	srv, ok := cfg.MCPServers["ggrun-search"]
	exe, _ := os.Executable()
	if !ok || srv.Command != exe || len(srv.Args) != 1 || srv.Args[0] != searchMCPCommand {
		t.Fatalf("server entry %+v (want this binary with %s)", cfg.MCPServers, searchMCPCommand)
	}
	if srv.Env["LLM_SEARCH_BACKEND"] != "auto" || srv.Env["LLM_SEARCH_SEARXNG_URL"] != "http://search.example.org" {
		t.Fatalf("env %v", srv.Env)
	}
	joined := strings.Join(got, " ")
	for _, want := range []string{"--allowedTools", "mcp__ggrun-search__search", "mcp__ggrun-search__fetch_content"} {
		if !strings.Contains(joined, want) {
			t.Fatalf("missing %q in %v", want, got)
		}
	}
	if strings.Contains(joined, "uvx") || strings.Contains(joined, "duckduckgo-mcp-server") {
		t.Fatalf("no external search package may be wired: %v", got)
	}
	if !strings.Contains(msg, "Online research enabled") || !strings.Contains(msg, "duckduckgo-html") {
		t.Fatalf("msg = %q", msg)
	}
	got, _ = claudeCodeSearchMCPArgs([]string{"--allowed-tools", "mine"}, false, "auto", "", probeOK)
	if hasArg(got, "--allowedTools") {
		t.Fatalf("user allowed-tools must not be overridden: %v", got)
	}
}

func TestSearchMCPFailedCheckNotWired(t *testing.T) {
	searchOn(t)
	got, msg := claudeCodeSearchMCPArgs(nil, false, "auto", "", probeFail)
	if got != nil {
		t.Fatalf("a failed check must wire nothing, got %v", got)
	}
	for _, want := range []string{"not wired", "HTTP 202", "--no-claude-search", "GGRUN_CLAUDE_SEARCH=off"} {
		if !strings.Contains(msg, want) {
			t.Fatalf("msg %q lacks %q", msg, want)
		}
	}
	if strings.Contains(msg, "enabled") {
		t.Fatalf("msg must not claim research is enabled: %q", msg)
	}
}

func TestSearchMCPOptedOutSkipsProbe(t *testing.T) {
	searchOn(t)
	got, msg := claudeCodeSearchMCPArgs(nil, true, "auto", "", probeMustNot(t))
	if got != nil || !strings.Contains(msg, "disabled by you") {
		t.Fatalf("flag opt-out: %v %q", got, msg)
	}
	t.Setenv("GGRUN_CLAUDE_SEARCH", "off")
	got, msg = claudeCodeSearchMCPArgs(nil, false, "auto", "", probeMustNot(t))
	if got != nil || !strings.Contains(msg, "disabled by you") {
		t.Fatalf("env opt-out: %v %q", got, msg)
	}
}

func TestSearchMCPBackendOffSkipsProbe(t *testing.T) {
	searchOn(t)
	got, msg := claudeCodeSearchMCPArgs(nil, false, "off", "", probeMustNot(t))
	if got != nil || !strings.Contains(msg, "SEARCH_BACKEND=off") {
		t.Fatalf("backend off: %v %q", got, msg)
	}
}

func TestSearchMCPRespectsUserConfig(t *testing.T) {
	got, msg := claudeCodeSearchMCPArgs([]string{"--mcp-config", "mine.json"}, false, "auto", "", probeMustNot(t))
	if got != nil || !strings.Contains(msg, "--mcp-config") {
		t.Fatalf("user config: %v %q", got, msg)
	}
}

func TestDescribeSearchCheckNeedsRealResults(t *testing.T) {
	if _, err := describeSearchCheck(websearch.Response{Outcomes: []websearch.Outcome{
		{Source: "duckduckgo-html", Status: "blocked", Reason: "captcha page"},
		{Source: "stackoverflow", Status: "empty", Reason: "no results"},
	}}); err == nil || !strings.Contains(err.Error(), "duckduckgo-html: blocked (captcha page)") {
		t.Fatalf("no results must fail with each reason, err %v", err)
	}
	msg, err := describeSearchCheck(websearch.Response{
		Results:  []websearch.Result{{Title: "t", URL: "https://example.org", Source: "wikipedia"}},
		Fallback: true,
		Outcomes: []websearch.Outcome{
			{Source: "duckduckgo-html", Status: "blocked", Reason: "bot check"},
			{Source: "wikipedia", Status: "ok", Count: 1},
		},
	})
	if err != nil || !strings.Contains(msg, "from wikipedia") || !strings.Contains(msg, "only the keyless API sources") || !strings.Contains(msg, "duckduckgo-html: blocked") {
		t.Fatalf("fallback msg %q err %v", msg, err)
	}
}

func TestSearchMCPHelperServesOverStdio(t *testing.T) {
	if os.Getenv("GGRUN_TEST_SEARCH_MCP_CHILD") == "1" {
		runSearchMCPHelper([]string{searchMCPCommand})
		return
	}
	cmd := exec.Command(os.Args[0], "-test.run=^TestSearchMCPHelperServesOverStdio$")
	cmd.Env = append(os.Environ(), "GGRUN_TEST_SEARCH_MCP_CHILD=1", "LLM_SEARCH_BACKEND=off", "LLM_CONFIG="+filepath.Join(t.TempDir(), "none"))
	cmd.Stdin = strings.NewReader(`{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}` + "\n" +
		`{"jsonrpc":"2.0","id":2,"method":"tools/list"}` + "\n")
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("helper: %v", err)
	}
	lines := strings.Split(strings.TrimSpace(string(out)), "\n")
	if len(lines) != 2 || !strings.Contains(lines[0], `"serverInfo"`) || !strings.Contains(lines[1], `"fetch_content"`) {
		t.Fatalf("stdout must hold exactly the two protocol answers, got:\n%s", out)
	}
}

func TestLiveResumeKeepsRecordedSearchOptOut(t *testing.T) {
	rec := claudesession.Record{SessionID: "s", LaunchArgs: []string{"m.gguf", "--claude-code", "--no-claude-search"}}
	if !claudeLiveResumeSpec(rec).NoSearch {
		t.Fatal("a recorded --no-claude-search must survive a resume against a live server")
	}
	rec.LaunchArgs = []string{"m.gguf", "--claude-code"}
	if claudeLiveResumeSpec(rec).NoSearch {
		t.Fatal("no recorded opt-out must leave search on")
	}
}

// The search a launch was started with holds for its Claude Code session, also
// for one resumed against the running server; a flag wins over the config file.
func TestTypedSearchReachesTheSession(t *testing.T) {
	isolateConfig(t)
	optionConfigFile(t, "SEARCH_BACKEND=ddg", "SEARCH_SEARXNG_URL=http://saved.example.org")
	typed := []string{"m.gguf", "--claude-code", "--search-backend", "searxng", "--search-searxng-url", "http://typed.example.org"}
	check := func(from string, cfg *config.Config, backend, address string) {
		t.Helper()
		if b, u := claudeSearchSettings(cfg); b != backend || u != address {
			t.Errorf("%s: search with %q at %q, want %q at %q", from, b, u, backend, address)
		}
	}
	req, err := parseLaunchArgs(typed)
	if err != nil {
		t.Fatal(err)
	}
	check("launch", req.config, "searxng", "http://typed.example.org")
	check("resumed session", claudeLiveResumeSpec(claudesession.Record{SessionID: "s", LaunchArgs: typed}).config, "searxng", "http://typed.example.org")
	check("config file", nil, "ddg", "http://saved.example.org")
	if args := claudeSearchRecipeArgs(req.config); !strings.Contains(strings.Join(args, " "), "http://typed.example.org") {
		t.Errorf("the printed command searches elsewhere: %q", args)
	}
	for _, off := range []string{"--search-backend=off", "--no-claude-search"} {
		if req, err = parseLaunchArgs([]string{"m.gguf", off}); err != nil {
			t.Fatal(err)
		}
		if args := claudeSearchRecipeArgs(req.config); args != nil {
			t.Errorf("%s still wires a search: %q", off, args)
		}
	}
}
