package websearch

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"strings"
	"sync"
	"time"
)

// MCP server over stdio: newline-delimited JSON-RPC 2.0, as the MCP stdio
// transport specifies. Only protocol messages go to out; diagnostics go to
// the log writer (stderr).

// ServerName is the MCP server name ggrun registers with Claude Code; tools
// appear there as mcp__<ServerName>__search and mcp__<ServerName>__fetch_content.
const ServerName = "ggrun-search"

// supportedProtocols are the MCP revisions this server speaks (newest first).
var supportedProtocols = []string{"2025-06-18", "2025-03-26", "2024-11-05"}

const maxMessageBytes = 4 << 20

type rpcMessage struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Method  string          `json:"method,omitempty"`
	Params  json.RawMessage `json:"params,omitempty"`
}

type rpcError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

type rpcResponse struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id"`
	Result  any             `json:"result,omitempty"`
	Error   *rpcError       `json:"error,omitempty"`
}

// Server answers MCP requests with an Engine and a Fetcher.
type Server struct {
	Engine  *Engine
	Fetcher *Fetcher
	Version string
	Log     io.Writer
}

// Serve reads requests from in until EOF and writes responses to out. Tool
// calls run concurrently; writes are serialized.
func (s *Server) Serve(ctx context.Context, in io.Reader, out io.Writer) error {
	if s.Log == nil {
		s.Log = io.Discard
	}
	r := bufio.NewReaderSize(in, 64<<10)
	var wmu sync.Mutex
	write := func(resp rpcResponse) {
		resp.JSONRPC = "2.0"
		if resp.ID == nil {
			resp.ID = json.RawMessage("null")
		}
		b, err := json.Marshal(resp)
		if err != nil {
			fmt.Fprintf(s.Log, "ggrun-search: encode response: %v\n", err)
			return
		}
		wmu.Lock()
		defer wmu.Unlock()
		out.Write(append(b, '\n'))
	}
	var wg sync.WaitGroup
	defer wg.Wait()
	for {
		line, tooLong, err := readLine(r)
		if tooLong {
			write(rpcResponse{Error: &rpcError{Code: -32600, Message: "message too large"}})
		} else if len(bytes.TrimSpace(line)) > 0 {
			s.handleLine(ctx, line, write, &wg)
		}
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
	}
}

// readLine reads one newline-terminated message without bufio.Scanner's
// 64 KB line limit. A line over maxMessageBytes is drained and returned as
// tooLong.
func readLine(r *bufio.Reader) (line []byte, tooLong bool, err error) {
	for {
		chunk, err := r.ReadSlice('\n')
		if !tooLong {
			if len(line)+len(chunk) > maxMessageBytes {
				tooLong, line = true, nil
			} else {
				line = append(line, chunk...)
			}
		}
		if err == bufio.ErrBufferFull {
			continue
		}
		return line, tooLong, err
	}
}

func (s *Server) handleLine(ctx context.Context, line []byte, write func(rpcResponse), wg *sync.WaitGroup) {
	var msg rpcMessage
	if err := json.Unmarshal(line, &msg); err != nil {
		write(rpcResponse{Error: &rpcError{Code: -32700, Message: "parse error"}})
		return
	}
	isRequest := len(msg.ID) > 0 && string(msg.ID) != "null"
	if msg.Method == "" {
		// A response to a server request (we send none) or junk: ignore
		// responses, reject anything else that carries an id.
		return
	}
	if !isRequest {
		// Notifications (initialized, cancelled, ...) get no reply.
		return
	}
	reply := func(result any, err *rpcError) {
		write(rpcResponse{ID: msg.ID, Result: result, Error: err})
	}
	switch msg.Method {
	case "initialize":
		var p struct {
			ProtocolVersion string `json:"protocolVersion"`
		}
		_ = json.Unmarshal(msg.Params, &p)
		version := supportedProtocols[0]
		for _, v := range supportedProtocols {
			if v == p.ProtocolVersion {
				version = v
			}
		}
		reply(map[string]any{
			"protocolVersion": version,
			"capabilities":    map[string]any{"tools": map[string]any{}},
			"serverInfo":      map[string]any{"name": ServerName, "version": s.Version},
			"instructions":    "Free web search built into ggrun. Use search to find pages and fetch_content to read one.",
		}, nil)
	case "ping":
		reply(map[string]any{}, nil)
	case "tools/list":
		reply(map[string]any{"tools": toolDefs()}, nil)
	case "tools/call":
		var p struct {
			Name      string          `json:"name"`
			Arguments json.RawMessage `json:"arguments"`
		}
		if err := json.Unmarshal(msg.Params, &p); err != nil {
			reply(nil, &rpcError{Code: -32602, Message: "invalid params"})
			return
		}
		if p.Name != "search" && p.Name != "fetch_content" {
			reply(nil, &rpcError{Code: -32602, Message: "unknown tool: " + p.Name})
			return
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			text, isErr := s.callTool(ctx, p.Name, p.Arguments)
			reply(map[string]any{
				"content": []map[string]any{{"type": "text", "text": text}},
				"isError": isErr,
			}, nil)
		}()
	default:
		reply(nil, &rpcError{Code: -32601, Message: "method not found: " + msg.Method})
	}
}

func toolDefs() []map[string]any {
	var srcLines []string
	for _, name := range sourceOrder {
		srcLines = append(srcLines, name+" ("+sources[name].desc+")")
	}
	return []map[string]any{
		{
			"name": "search",
			"description": "Search the web without an API key. The default source 'auto' tries a SearXNG instance, then DuckDuckGo, and falls back to Stack Overflow, Wikipedia and GitHub when general web search is blocked. " +
				"Name a source to ask it directly: " + strings.Join(srcLines, "; ") + ". The answer lists which sources answered and why others were skipped.",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"query":       map[string]any{"type": "string", "description": "What to search for."},
					"source":      map[string]any{"type": "string", "enum": Sources(), "description": "Source to ask; default auto."},
					"max_results": map[string]any{"type": "integer", "minimum": 1, "maximum": 25, "description": "Maximum results (default 10)."},
				},
				"required": []string{"query"},
			},
		},
		{
			"name":        "fetch_content",
			"description": fmt.Sprintf("Fetch a public http(s) web page and return its readable text (scripts and markup removed), at most %d characters per call; use start_index to read further. Local and private network addresses are refused.", MaxFetchChars),
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"url":         map[string]any{"type": "string", "description": "The http(s) URL to read."},
					"start_index": map[string]any{"type": "integer", "minimum": 0, "description": "Character offset to start from (default 0)."},
					"max_length":  map[string]any{"type": "integer", "minimum": 1, "maximum": MaxFetchChars, "description": fmt.Sprintf("Maximum characters to return (default %d).", DefaultFetchChars)},
				},
				"required": []string{"url"},
			},
		},
	}
}

// callTool runs one tool and returns its text and whether it failed.
func (s *Server) callTool(ctx context.Context, name string, raw json.RawMessage) (string, bool) {
	switch name {
	case "search":
		var a struct {
			Query      string `json:"query"`
			Source     string `json:"source"`
			MaxResults int    `json:"max_results"`
		}
		if err := json.Unmarshal(orEmpty(raw), &a); err != nil {
			return "invalid arguments: " + err.Error(), true
		}
		cctx, cancel := context.WithTimeout(ctx, 60*time.Second)
		defer cancel()
		resp, err := s.Engine.Search(cctx, a.Query, a.Source, a.MaxResults)
		if err != nil {
			return "search failed: " + err.Error(), true
		}
		text := FormatResponse(a.Query, resp)
		fmt.Fprintf(s.Log, "ggrun-search: search %q source=%q -> %d results (%s)\n", a.Query, a.Source, len(resp.Results), strings.Join(resp.Answered(), ","))
		return text, len(resp.Results) == 0 && !anyEmpty(resp)
	case "fetch_content":
		var a struct {
			URL        string `json:"url"`
			StartIndex int    `json:"start_index"`
			MaxLength  int    `json:"max_length"`
		}
		if err := json.Unmarshal(orEmpty(raw), &a); err != nil {
			return "invalid arguments: " + err.Error(), true
		}
		page, err := s.Fetcher.Fetch(ctx, a.URL, a.StartIndex, a.MaxLength)
		if err != nil {
			return "fetch failed: " + err.Error(), true
		}
		var b strings.Builder
		if page.Title != "" {
			fmt.Fprintf(&b, "Title: %s\n", page.Title)
		}
		fmt.Fprintf(&b, "URL: %s\n\n%s", page.URL, page.Text)
		if page.Truncated {
			fmt.Fprintf(&b, "\n\n[truncated: %d of %d characters shown from index %d; call again with start_index=%d for more]",
				len([]rune(page.Text)), page.TotalChars, a.StartIndex, a.StartIndex+len([]rune(page.Text)))
		}
		return b.String(), false
	}
	return "unknown tool", true
}

// anyEmpty reports whether some source answered but had no results, which
// is a real answer rather than a failure.
func anyEmpty(resp Response) bool {
	for _, o := range resp.Outcomes {
		if o.Status == "empty" {
			return true
		}
	}
	return false
}

func orEmpty(raw json.RawMessage) []byte {
	if len(raw) == 0 || string(raw) == "null" {
		return []byte("{}")
	}
	return raw
}

// FormatResponse renders a search response for the model.
func FormatResponse(query string, resp Response) string {
	var b strings.Builder
	if len(resp.Results) == 0 {
		fmt.Fprintf(&b, "No search results for %q. No source returned results:\n", query)
		for _, f := range resp.Failures() {
			fmt.Fprintf(&b, "- %s\n", f)
		}
		return strings.TrimRight(b.String(), "\n")
	}
	for i, r := range resp.Results {
		fmt.Fprintf(&b, "%d. %s\n   %s\n", i+1, r.Title, r.URL)
		if r.Snippet != "" {
			fmt.Fprintf(&b, "   %s\n", r.Snippet)
		}
	}
	fmt.Fprintf(&b, "\nAnswered by: %s.", strings.Join(resp.Answered(), ", "))
	if resp.Fallback {
		b.WriteString(" General web search did not answer, so these come from keyless API sources only.")
	}
	if f := resp.Failures(); len(f) > 0 {
		fmt.Fprintf(&b, "\nSkipped: %s.", strings.Join(f, "; "))
	}
	return b.String()
}
