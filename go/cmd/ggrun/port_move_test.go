package main

import (
	"bytes"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/tui"
)

func TestTakenPortMovesUnlessTyped(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	busy := ln.Addr().(*net.TCPAddr).Port
	t.Setenv("LLM_PORT", strconv.Itoa(busy))

	for _, typed := range [][]string{{"--port", strconv.Itoa(busy)}, {"--port=" + strconv.Itoa(busy)}} {
		req, err := parseLaunchArgs(append([]string{"m.gguf"}, typed...))
		if err != nil {
			t.Fatal(err)
		}
		var out bytes.Buffer
		if moveFromTakenPort(req, &out) || req.Port != busy || out.Len() != 0 {
			t.Fatalf("%v: a typed port moved to %d: %q", typed, req.Port, out.String())
		}
		if guardPortFree(req.Port, "launch") == nil {
			t.Fatalf("%v: a typed taken port is no longer refused", typed)
		}
	}

	// PORT_AUTO=false keeps the configured port, which is then refused.
	t.Setenv("LLM_PORT_AUTO", "false")
	fixed, err := parseLaunchArgs([]string{"m.gguf"})
	if err != nil {
		t.Fatal(err)
	}
	if moveFromTakenPort(fixed, io.Discard) || fixed.Port != busy || guardPortFree(fixed.Port, "launch") == nil {
		t.Fatalf("PORT_AUTO=false: port %d", fixed.Port)
	}
	t.Setenv("LLM_PORT_AUTO", "true")

	req, err := parseLaunchArgs([]string{"m.gguf"})
	if err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if !moveFromTakenPort(req, &out) || req.Port <= busy || req.Port > busy+portSearchSpan {
		t.Fatalf("configured taken port %d was not moved: %d", busy, req.Port)
	}
	want := fmt.Sprintf("[launch] port %d is taken by another server; using port %d instead\n", busy, req.Port)
	if out.String() != want {
		t.Fatalf("line = %q, want %q", out.String(), want)
	}
	argv := []string{"llama-server", "--port", strconv.Itoa(req.Port)}
	if got := evidenceArgs(req, argv); !slices.Equal(got, []string{"llama-server", "--port", strconv.Itoa(busy)}) {
		t.Fatalf("evidence argv = %v", got)
	}
	if argv[2] != strconv.Itoa(req.Port) {
		t.Fatalf("the server argv was rewritten: %v", argv)
	}
	moved := req.Port
	// The gateway's own port is not taken for the model server.
	gate, err := parseLaunchArgs([]string{"m.gguf"})
	if err != nil {
		t.Fatal(err)
	}
	gate.RemoteClaude.Headless, gate.RemoteClaude.Port = true, moved
	if !moveFromTakenPort(gate, io.Discard) || gate.Port <= moved {
		t.Fatalf("gateway port %d: the model server got %d", moved, gate.Port)
	}
	if moveFromTakenPort(req, &out) || req.Port != moved {
		t.Fatalf("a free port moved: %d", req.Port)
	}
}

func TestTUILeavesConfiguredPortUntyped(t *testing.T) {
	req := &tui.LaunchRequest{ModelPath: "m.gguf", Port: 8081}
	if got := tuiLaunchArgs(req, &config.Config{Port: 8081}); slices.Contains(got, "--port") {
		t.Fatalf("configured port passed as typed: %s", strings.Join(got, " "))
	}
	if got := tuiLaunchArgs(req, &config.Config{Port: 9000}); !slices.Contains(got, "--port") {
		t.Fatalf("another port was dropped: %s", strings.Join(got, " "))
	}
}

// Only a server that may be going away is waited for.
func TestLiveServerOnThePortIsNotWaitedFor(t *testing.T) {
	// health answers the given status codes in turn, the last one for good.
	health := func(codes ...int) (*httptest.Server, int) {
		var n atomic.Int32
		s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(codes[min(int(n.Add(1)), len(codes))-1])
		}))
		t.Cleanup(s.Close)
		return s, s.Listener.Addr().(*net.TCPAddr).Port
	}
	launch := func(port int) *launchRequest { return &launchRequest{Host: "127.0.0.1", Port: port} }

	_, port := health(200)
	req, start := launch(port), time.Now()
	if !waitForPortUnlessLive(req, port, time.Minute, io.Discard) || !moveFromTakenPort(req, io.Discard) {
		t.Fatalf("live server: port %d kept", req.Port)
	}
	if took := time.Since(start); took > 3*time.Second {
		t.Fatalf("moving past a live server took %s", took)
	}
	for _, kept := range []*launchRequest{{Host: "127.0.0.1", Port: port, portTyped: true}, {Host: "127.0.0.1", Port: port, portFixed: true}} {
		if waitForPortUnlessLive(kept, port, 100*time.Millisecond, io.Discard) {
			t.Fatalf("a typed or fixed port was not waited for: %+v", kept)
		}
	}

	// An IPv6 host, as --host gives it.
	if ln, err := net.Listen("tcp", "[::1]:0"); err == nil {
		six := &httptest.Server{Listener: ln, Config: &http.Server{Handler: http.HandlerFunc(func(http.ResponseWriter, *http.Request) {})}}
		six.Start()
		defer six.Close()
		if !serverStaysOnPort("::1", ln.Addr().(*net.TCPAddr).Port) {
			t.Fatal("a live server on ::1 was not seen")
		}
	}

	// Taken but silent: waited for, then left.
	silent, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer silent.Close()
	port = silent.Addr().(*net.TCPAddr).Port
	req = launch(port)
	if waitForPortUnlessLive(req, port, 100*time.Millisecond, io.Discard) || !moveFromTakenPort(req, io.Discard) {
		t.Fatalf("silent server: port %d", req.Port)
	}

	// One good answer is not enough.
	_, port = health(200, 503)
	if waitForPortUnlessLive(launch(port), port, 100*time.Millisecond, io.Discard) {
		t.Fatal("a server that stopped answering 200 counted as live")
	}

	// Gone during the wait: the configured port is kept.
	leaving, port := health(503)
	time.AfterFunc(700*time.Millisecond, leaving.Close)
	req = launch(port)
	if !waitForPortUnlessLive(req, port, 30*time.Second, io.Discard) || moveFromTakenPort(req, io.Discard) || req.Port != port {
		t.Fatalf("a server that left: port %d, want %d", req.Port, port)
	}
}
