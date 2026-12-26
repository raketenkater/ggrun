package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/websearch"
)

// searchMCPCommand is the hidden subcommand that runs ggrun's built-in search
// MCP server over stdio. Claude Code starts it; it is not meant for users.
const searchMCPCommand = "__search-mcp"

// claudeSearchCheckBudget bounds the launch check: one real query through the
// configured chain, each source capped at claudeSearchSourceBudget. A healthy
// first source answers in well under a second; the full budget is spent only
// when every general engine is down and the API fallback answers last.
const (
	claudeSearchCheckBudget  = 12 * time.Second
	claudeSearchSourceBudget = 3 * time.Second
	claudeSearchCheckQuery   = "linux kernel"
)

const claudeSearchOptOutHint = "pass --no-claude-search or set GGRUN_CLAUDE_SEARCH=off to skip this check"

// searchProbe runs the launch check and describes which source answered.
// Tests replace it.
type searchProbe func() (string, error)

// claudeSearchSettings returns the search backend and SearXNG URL of a launch,
// whose config holds its flags; without one they come from the config file and
// the environment.
func claudeSearchSettings(cfg *config.Config) (backend, searxngURL string) {
	if cfg == nil {
		var err error
		if cfg, err = config.Load(); err != nil {
			return websearch.BackendAuto, ""
		}
	}
	backend, err := websearch.NormalizeBackend(cfg.SearchBackend)
	if err != nil {
		backend = websearch.BackendAuto
	}
	return backend, cfg.SearchSearXNGURL
}

// checkBuiltinSearch is the production launch check: a real query that must
// return real results. A block page, captcha or rate limit counts as failure.
func checkBuiltinSearch(backend, searxngURL string) (string, error) {
	e := websearch.New(websearch.Options{Backend: backend, SearXNGURL: searxngURL, Version: version, SourceTimeout: claudeSearchSourceBudget})
	ctx, cancel := context.WithTimeout(context.Background(), claudeSearchCheckBudget)
	defer cancel()
	resp, err := e.Search(ctx, claudeSearchCheckQuery, "", 5)
	if err != nil {
		return "", err
	}
	return describeSearchCheck(resp)
}

// describeSearchCheck turns the launch-check answer into the status text, or
// an error naming every source's reason when no source returned results.
func describeSearchCheck(resp websearch.Response) (string, error) {
	if len(resp.Results) == 0 {
		return "", fmt.Errorf("no source returned results (%s)", strings.Join(resp.Failures(), "; "))
	}
	msg := fmt.Sprintf("a test query got %d results from %s", len(resp.Results), strings.Join(resp.Answered(), ", "))
	if failed := resp.Failures(); len(failed) > 0 {
		if resp.Fallback {
			msg += "; general web search did not answer, so only the keyless API sources are available"
		}
		msg += " (skipped: " + strings.Join(failed, "; ") + ")"
	}
	return msg, nil
}

// claudeSearchOff reports whether the user turned the search MCP off with the
// environment (the flag is handled by the caller).
func claudeSearchOff() bool { return disabledEnv("GGRUN_CLAUDE_SEARCH") }

// claudeSearchAllowedTools are the built-in MCP's tools as Claude Code names them.
var claudeSearchAllowedTools = "mcp__" + websearch.ServerName + "__search,mcp__" + websearch.ServerName + "__fetch_content"

// claudeSearchMCPConfig is the --mcp-config value that starts this binary's
// built-in search server. The resolved backend settings travel in its env so
// the server searches the way the launch check did.
func claudeSearchMCPConfig(exe, backend, searxngURL string) string {
	env := map[string]string{"LLM_SEARCH_BACKEND": backend}
	if searxngURL != "" {
		env["LLM_SEARCH_SEARXNG_URL"] = searxngURL
	}
	b, _ := json.Marshal(map[string]any{"mcpServers": map[string]any{
		websearch.ServerName: map[string]any{"command": exe, "args": []string{searchMCPCommand}, "env": env},
	}})
	return string(b)
}

// claudeSearchExecutable is the path Claude Code runs the search server from.
func claudeSearchExecutable() (string, error) {
	exe, err := os.Executable()
	if err != nil {
		return "", fmt.Errorf("cannot locate the ggrun binary: %w", err)
	}
	return exe, nil
}

// claudeSearchRecipeArgs are the search args for the printed Claude Code
// recipe, or nil when search is off in the config.
func claudeSearchRecipeArgs(cfg *config.Config) []string {
	backend, searxngURL := claudeSearchSettings(cfg)
	exe, err := claudeSearchExecutable()
	if backend == websearch.BackendOff || err != nil {
		return nil
	}
	return []string{"--allowedTools", claudeSearchAllowedTools, "--mcp-config", claudeSearchMCPConfig(exe, backend, searxngURL)}
}

// claudeCodeSearchMCPArgs returns --mcp-config args that wire ggrun's built-in,
// key-free search MCP into Claude Code, replacing the Anthropic-only WebSearch
// tool that can't run against a local endpoint, plus the one-line status to
// print. It wires nothing (nil args) when the user passed their own
// --mcp-config, opted out, set SEARCH_BACKEND=off, or the launch check got no
// real result from any source. The exposed tools surface as
// mcp__ggrun-search__search and mcp__ggrun-search__fetch_content.
func claudeCodeSearchMCPArgs(extraArgs []string, flagOff bool, backend, searxngURL string, probe searchProbe) ([]string, string) {
	if hasArg(extraArgs, "--mcp-config") {
		return nil, "[claude-code] WebSearch disabled (Anthropic-only); ggrun adds no search MCP because you passed --mcp-config."
	}
	if flagOff || claudeSearchOff() {
		return nil, "[claude-code] WebSearch disabled (Anthropic-only); search MCP not wired (disabled by you: --no-claude-search / GGRUN_CLAUDE_SEARCH)."
	}
	if backend == websearch.BackendOff {
		return nil, "[claude-code] WebSearch disabled (Anthropic-only); search MCP not wired (SEARCH_BACKEND=off)."
	}
	exe, err := claudeSearchExecutable()
	if err != nil {
		return nil, fmt.Sprintf("[claude-code] WebSearch disabled (Anthropic-only); search MCP not wired: %v.", err)
	}
	answered, err := probe()
	if err != nil {
		return nil, fmt.Sprintf("[claude-code] WebSearch disabled (Anthropic-only); search MCP not wired: the search check failed: %v. fetch_content is not wired either; %s.",
			err, claudeSearchOptOutHint)
	}
	args := []string{"--mcp-config", claudeSearchMCPConfig(exe, backend, searxngURL)}
	if !hasArg(extraArgs, "--allowedTools") && !hasArg(extraArgs, "--allowed-tools") {
		args = append(args, "--allowedTools", claudeSearchAllowedTools)
	}
	return args, "[claude-code] Online research enabled through ggrun's built-in search MCP (search + fetch_content); " + answered + "."
}

// runSearchMCPHelper runs the built-in search MCP server when ggrun was
// started as `ggrun __search-mcp`. It runs before anything else in main so
// stdout carries protocol messages only.
func runSearchMCPHelper(args []string) {
	if len(args) > 0 && args[0] == searchMCPCommand {
		os.Exit(cmdSearchMCP())
	}
}

func cmdSearchMCP() int {
	backend, searxngURL := claudeSearchSettings(nil)
	e := websearch.New(websearch.Options{Backend: backend, SearXNGURL: searxngURL, Version: version})
	s := &websearch.Server{Engine: e, Fetcher: websearch.NewFetcher(e.UserAgent()), Version: version, Log: os.Stderr}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	if err := s.Serve(ctx, os.Stdin, os.Stdout); err != nil {
		fmt.Fprintf(os.Stderr, "ggrun-search: %v\n", err)
		return 1
	}
	return 0
}
