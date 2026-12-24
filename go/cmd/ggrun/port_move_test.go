package main

import (
	"bytes"
	"fmt"
	"io"
	"net"
	"slices"
	"strconv"
	"strings"
	"testing"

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
