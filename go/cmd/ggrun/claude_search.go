package main

import (
	"context"
	"fmt"
	"net/http"
	"os/exec"
	"time"
)

// claudeSearchEndpoint is the host duckduckgo-mcp-server posts its searches to.
const claudeSearchEndpoint = "https://html.duckduckgo.com/html/"

// claudeSearchProbeBudget bounds the single reachability probe (DNS, connect,
// TLS and the first response, no retries). A healthy network answers in a few
// hundred ms; a blackholed host costs this much once per launch, which is the
// price of not printing "research enabled" for a search that cannot work.
const claudeSearchProbeBudget = 2 * time.Second

const claudeSearchOptOutHint = "pass --no-claude-search or set GGRUN_CLAUDE_SEARCH=off to skip this check"

// searchProbe reports whether the search endpoint answers. Tests replace it.
type searchProbe func() error

// probeDuckDuckGo is the production probe.
func probeDuckDuckGo() error {
	return probeSearchEndpoint(claudeSearchEndpoint, claudeSearchProbeBudget)
}

// probeSearchEndpoint makes one GET and treats any HTTP response as reachable:
// the question is whether the host can be reached, not what it answers.
func probeSearchEndpoint(url string, budget time.Duration) error {
	ctx, cancel := context.WithTimeout(context.Background(), budget)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return err
	}
	resp, err := (&http.Client{Timeout: budget}).Do(req)
	if err != nil {
		return err
	}
	resp.Body.Close()
	return nil
}

// claudeSearchOff reports whether the user turned the search MCP off with the
// environment (the flag is handled by the caller).
func claudeSearchOff() bool { return disabledEnv("GGRUN_CLAUDE_SEARCH") }

// claudeCodeSearchMCPArgs returns --mcp-config args that wire a no-key DuckDuckGo
// search MCP into Claude Code, replacing the Anthropic-only WebSearch tool that
// can't run against a local endpoint, plus the one-line status to print. It
// wires nothing (nil args) when the user passed their own --mcp-config, opted
// out, uvx is missing, or the search endpoint did not answer the probe. The
// exposed tools surface as mcp__ddg-search__search and
// mcp__ddg-search__fetch_content. A reachable endpoint does not prove useful
// results; the message says only what was checked.
func claudeCodeSearchMCPArgs(extraArgs []string, flagOff bool, probe searchProbe) ([]string, string) {
	if hasArg(extraArgs, "--mcp-config") {
		return nil, "[claude-code] WebSearch disabled (Anthropic-only); ggrun adds no search MCP because you passed --mcp-config."
	}
	if flagOff || claudeSearchOff() {
		return nil, "[claude-code] WebSearch disabled (Anthropic-only); search MCP not wired (disabled by you: --no-claude-search / GGRUN_CLAUDE_SEARCH)."
	}
	// The canonical duckduckgo-mcp-server is a Python package; uvx runs it with no
	// install step and no API key. Only wire it up when uvx is actually present.
	if _, err := exec.LookPath("uvx"); err != nil {
		return nil, "[claude-code] WebSearch disabled (Anthropic-only); install uvx or add a search MCP for web research."
	}
	if err := probe(); err != nil {
		return nil, fmt.Sprintf("[claude-code] WebSearch disabled (Anthropic-only); search MCP not wired: %s did not answer within %s (%v). fetch_content is not wired either; %s.",
			claudeSearchEndpoint, claudeSearchProbeBudget, err, claudeSearchOptOutHint)
	}
	cfg := `{"mcpServers":{"ddg-search":{"command":"uvx","args":["duckduckgo-mcp-server"]}}}`
	args := []string{"--mcp-config", cfg}
	if !hasArg(extraArgs, "--allowedTools") && !hasArg(extraArgs, "--allowed-tools") {
		args = append(args, "--allowedTools", "mcp__ddg-search__search,mcp__ddg-search__fetch_content")
	}
	return args, "[claude-code] Online research enabled through DuckDuckGo MCP (search + fetch_content); the search endpoint answered a reachability check."
}
