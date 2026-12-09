package main

import (
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/raketenkater/ggrun/pkg/claudesession"
)

func fakeUvx(t *testing.T) {
	t.Helper()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "uvx"), []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", dir)
	t.Setenv("GGRUN_CLAUDE_SEARCH", "")
}

func probeOK() error   { return nil }
func probeFail() error { return errors.New("dial tcp: i/o timeout") }
func probeMustNot(t *testing.T) searchProbe {
	return func() error { t.Fatal("probe must not run"); return nil }
}

func TestSearchMCPReachableWires(t *testing.T) {
	fakeUvx(t)
	got, msg := claudeCodeSearchMCPArgs(nil, false, probeOK)
	joined := strings.Join(got, " ")
	for _, want := range []string{"--mcp-config", "duckduckgo-mcp-server", "--allowedTools", "mcp__ddg-search__search", "mcp__ddg-search__fetch_content"} {
		if !strings.Contains(joined, want) {
			t.Fatalf("missing %q in %v", want, got)
		}
	}
	if !strings.Contains(msg, "Online research enabled") {
		t.Fatalf("msg = %q", msg)
	}
	got, _ = claudeCodeSearchMCPArgs([]string{"--allowed-tools", "mine"}, false, probeOK)
	if hasArg(got, "--allowedTools") {
		t.Fatalf("user allowed-tools must not be overridden: %v", got)
	}
}

func TestSearchMCPUnreachableNotWired(t *testing.T) {
	fakeUvx(t)
	got, msg := claudeCodeSearchMCPArgs(nil, false, probeFail)
	if got != nil {
		t.Fatalf("unreachable endpoint must wire nothing, got %v", got)
	}
	for _, want := range []string{"not wired", "i/o timeout", "--no-claude-search", "GGRUN_CLAUDE_SEARCH=off"} {
		if !strings.Contains(msg, want) {
			t.Fatalf("msg %q lacks %q", msg, want)
		}
	}
	if strings.Contains(msg, "enabled") {
		t.Fatalf("msg must not claim research is enabled: %q", msg)
	}
}

func TestSearchMCPOptedOutSkipsProbe(t *testing.T) {
	fakeUvx(t)
	got, msg := claudeCodeSearchMCPArgs(nil, true, probeMustNot(t))
	if got != nil || !strings.Contains(msg, "disabled by you") {
		t.Fatalf("flag opt-out: %v %q", got, msg)
	}
	t.Setenv("GGRUN_CLAUDE_SEARCH", "off")
	got, msg = claudeCodeSearchMCPArgs(nil, false, probeMustNot(t))
	if got != nil || !strings.Contains(msg, "disabled by you") {
		t.Fatalf("env opt-out: %v %q", got, msg)
	}
}

func TestSearchMCPUvxMissingSkipsProbe(t *testing.T) {
	t.Setenv("PATH", t.TempDir())
	t.Setenv("GGRUN_CLAUDE_SEARCH", "")
	got, msg := claudeCodeSearchMCPArgs(nil, false, probeMustNot(t))
	if got != nil || !strings.Contains(msg, "install uvx") {
		t.Fatalf("uvx missing: %v %q", got, msg)
	}
}

func TestSearchMCPRespectsUserConfig(t *testing.T) {
	got, msg := claudeCodeSearchMCPArgs([]string{"--mcp-config", "mine.json"}, false, probeMustNot(t))
	if got != nil || !strings.Contains(msg, "--mcp-config") {
		t.Fatalf("user config: %v %q", got, msg)
	}
}

func TestProbeSearchEndpointFakedNetwork(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(202) }))
	if err := probeSearchEndpoint(srv.URL, time.Second); err != nil {
		t.Fatalf("reachable (even non-200) must pass: %v", err)
	}
	srv.Close()
	if err := probeSearchEndpoint(srv.URL, time.Second); err == nil {
		t.Fatal("closed listener must fail")
	}
	// A listener that accepts but never answers must hit the budget, not hang.
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	start := time.Now()
	if err := probeSearchEndpoint("http://"+ln.Addr().String(), 200*time.Millisecond); err == nil {
		t.Fatal("silent endpoint must time out")
	}
	if d := time.Since(start); d > 2*time.Second {
		t.Fatalf("probe took %s, budget not enforced", d)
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
