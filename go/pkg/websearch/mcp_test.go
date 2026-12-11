package websearch

import (
	"bufio"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

type mcpClient struct {
	t   *testing.T
	in  io.WriteCloser
	out *bufio.Reader
}

func startServer(t *testing.T, s *Server) *mcpClient {
	t.Helper()
	inR, inW := io.Pipe()
	outR, outW := io.Pipe()
	go func() {
		s.Serve(context.Background(), inR, outW)
		outW.Close()
	}()
	t.Cleanup(func() { inW.Close() })
	return &mcpClient{t: t, in: inW, out: bufio.NewReaderSize(outR, 1<<20)}
}

func (c *mcpClient) send(msg string) {
	c.t.Helper()
	if _, err := io.WriteString(c.in, msg+"\n"); err != nil {
		c.t.Fatal(err)
	}
}

func (c *mcpClient) recv() map[string]any {
	c.t.Helper()
	type res struct {
		line string
		err  error
	}
	ch := make(chan res, 1)
	go func() {
		l, err := c.out.ReadString('\n')
		ch <- res{l, err}
	}()
	select {
	case r := <-ch:
		if r.err != nil {
			c.t.Fatal(r.err)
		}
		var m map[string]any
		if err := json.Unmarshal([]byte(r.line), &m); err != nil {
			c.t.Fatalf("server wrote non-JSON %q: %v", r.line, err)
		}
		return m
	case <-time.After(10 * time.Second):
		c.t.Fatal("no answer from the MCP server")
	}
	return nil
}

func toolText(t *testing.T, m map[string]any) (string, bool) {
	t.Helper()
	res, ok := m["result"].(map[string]any)
	if !ok {
		t.Fatalf("no result in %v", m)
	}
	content := res["content"].([]any)
	return content[0].(map[string]any)["text"].(string), res["isError"].(bool)
}

func TestMCPRoundTrip(t *testing.T) {
	stack := serve(t, 200, fixture(t, "stackexchange_results.json"), nil)
	e := testEngine(t, BackendAPIs, map[string]string{SrcStackExchange: stack.URL})
	page := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html")
		io.WriteString(w, "<html><head><title>T</title></head><body><p>Hello page</p></body></html>")
	}))
	defer page.Close()
	c := startServer(t, &Server{Engine: e, Fetcher: NewFetcher("ggrun/test"), Version: "1.2.3"})

	c.send(`{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"t","version":"0"}}}`)
	init := c.recv()
	r := init["result"].(map[string]any)
	if init["id"].(float64) != 1 || r["protocolVersion"] != "2025-03-26" || r["serverInfo"].(map[string]any)["name"] != ServerName {
		t.Fatalf("initialize: %v", init)
	}
	if _, ok := r["capabilities"].(map[string]any)["tools"]; !ok {
		t.Fatalf("tools capability missing: %v", r)
	}
	c.send(`{"jsonrpc":"2.0","method":"notifications/initialized"}`) // no reply expected

	c.send(`{"jsonrpc":"2.0","id":"two","method":"tools/list"}`)
	list := c.recv()
	if list["id"] != "two" {
		t.Fatalf("a notification must not be answered; got %v", list)
	}
	tools := list["result"].(map[string]any)["tools"].([]any)
	names := []string{}
	for _, tl := range tools {
		m := tl.(map[string]any)
		names = append(names, m["name"].(string))
		if m["inputSchema"].(map[string]any)["type"] != "object" {
			t.Fatalf("schema %v", m)
		}
	}
	if strings.Join(names, ",") != "search,fetch_content" {
		t.Fatalf("tools %v", names)
	}

	c.send(`{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"search","arguments":{"query":"go context"}}}`)
	text, isErr := toolText(t, c.recv())
	if isErr || !strings.Contains(text, "1. ") || !strings.Contains(text, "Answered by: stackoverflow") {
		t.Fatalf("search answer (isError %v):\n%s", isErr, text)
	}

	// The real fetcher refuses loopback: the tool reports it as a tool error.
	c.send(`{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"fetch_content","arguments":{"url":"` + page.URL + `"}}}`)
	text, isErr = toolText(t, c.recv())
	if !isErr || !strings.Contains(text, "not a public internet address") {
		t.Fatalf("fetch of loopback: isError %v %q", isErr, text)
	}

	c.send(`{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"nope","arguments":{}}}`)
	if e := c.recv()["error"].(map[string]any); e["code"].(float64) != -32602 {
		t.Fatalf("unknown tool: %v", e)
	}
	c.send(`{"jsonrpc":"2.0","id":6,"method":"resources/list"}`)
	if e := c.recv()["error"].(map[string]any); e["code"].(float64) != -32601 {
		t.Fatalf("unknown method: %v", e)
	}
	c.send(`{not json`)
	if e := c.recv()["error"].(map[string]any); e["code"].(float64) != -32700 {
		t.Fatalf("parse error: %v", e)
	}
	c.send(`{"jsonrpc":"2.0","id":7,"method":"ping"}`)
	if m := c.recv(); m["id"].(float64) != 7 || m["result"] == nil {
		t.Fatalf("ping: %v", m)
	}
}

func TestMCPFetchContentAndLongLines(t *testing.T) {
	page := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html")
		io.WriteString(w, "<html><head><title>T</title></head><body><p>Hello page</p></body></html>")
	}))
	defer page.Close()
	e := testEngine(t, BackendAPIs, nil)
	f := newFetcher("ggrun/test", onlyAddr(strings.TrimPrefix(page.URL, "http://")))
	c := startServer(t, &Server{Engine: e, Fetcher: f, Version: "1"})
	c.send(`{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"fetch_content","arguments":{"url":"` + page.URL + `"}}}`)
	text, isErr := toolText(t, c.recv())
	if isErr || !strings.Contains(text, "Title: T") || !strings.Contains(text, "Hello page") {
		t.Fatalf("fetch: %v %q", isErr, text)
	}
	// A request line longer than bufio.Scanner's 64 KB default must work.
	long := strings.Repeat("x", 200<<10)
	c.send(`{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"search","arguments":{"query":"` + long + `","source":"nope"}}}`)
	text, isErr = toolText(t, c.recv())
	if !isErr || !strings.Contains(text, "unknown source") {
		t.Fatalf("long line: %v %q", isErr, text[:min(len(text), 200)])
	}
}

func TestMCPNegotiatesUnknownVersionToLatest(t *testing.T) {
	c := startServer(t, &Server{Engine: testEngine(t, BackendOff, nil), Fetcher: NewFetcher("ggrun/test")})
	c.send(`{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"1999-01-01"}}`)
	if v := c.recv()["result"].(map[string]any)["protocolVersion"]; v != supportedProtocols[0] {
		t.Fatalf("version %v", v)
	}
}
