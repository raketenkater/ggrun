//go:build !windows

package server

import (
	"errors"
	"io"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func backendScript(t *testing.T, body string) string {
	t.Helper()
	script := filepath.Join(t.TempDir(), "backend.sh")
	if err := os.WriteFile(script, []byte("#!/bin/sh\n"+body+"\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	return script
}

// A stop request must not wait for a load that takes minutes.
func TestCancelEndsAStartInProgress(t *testing.T) {
	cancel := make(chan struct{})
	time.AfterFunc(200*time.Millisecond, func() { close(cancel) })
	begin := time.Now()
	p, err := StartWithTimeoutToOptions([]string{backendScript(t, "exec sleep 60")}, 59995, time.Minute, io.Discard, io.Discard, StartOptions{Cancel: cancel})
	if !errors.Is(err, ErrStartCanceled) {
		t.Fatalf("err = %v", err)
	}
	if time.Since(begin) > 20*time.Second || p.IsRunning() {
		t.Fatalf("running=%v after %s", p.IsRunning(), time.Since(begin))
	}
	marker := filepath.Join(t.TempDir(), "ran")
	if _, err := StartWithTimeoutToOptions([]string{backendScript(t, "touch "+marker)}, 59995, time.Minute, io.Discard, io.Discard, StartOptions{Cancel: cancel}); !errors.Is(err, ErrStartCanceled) {
		t.Fatalf("second start: %v", err)
	}
	if _, err := os.Stat(marker); !os.IsNotExist(err) {
		t.Fatal("a canceled start ran the backend")
	}
}

func TestExitCodeReadsLikeAShell(t *testing.T) {
	for body, want := range map[string]int{
		"exit 0": 0, "exit 7": 7, "kill -SEGV $$": 139, "kill -KILL $$": 137, "kill -TERM $$": 143,
		"exit 137": 137, // the memory-scope wrapper's report of a killed backend
	} {
		p, err := StartWithTimeout([]string{backendScript(t, body)}, 59994, 10*time.Second)
		if err == nil {
			t.Fatalf("%q became ready", body)
		}
		if code, ok := p.ExitCode(); !ok || code != want {
			t.Errorf("%q: code=%d ok=%v, want %d", body, code, ok, want)
		}
	}
}
