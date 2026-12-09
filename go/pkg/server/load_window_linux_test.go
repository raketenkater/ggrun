//go:build linux

package server

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func shortLoadSampling(t *testing.T) {
	t.Helper()
	old := loadSampleEvery
	loadSampleEvery = 100 * time.Millisecond
	t.Cleanup(func() { loadSampleEvery = old })
}

func writeScript(t *testing.T, body string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "backend.sh")
	if err := os.WriteFile(path, []byte("#!/bin/sh\n"+body), 0o755); err != nil {
		t.Fatal(err)
	}
	return path
}

// A loader that goes silent fails after the no-progress window, typed as a
// timeout, with no total limit configured.
func TestNoProgressWindowEndsASilentLoad(t *testing.T) {
	shortLoadSampling(t)
	script := writeScript(t, "echo 'load_tensors: loading model tensors' >&2\nexec sleep 30\n")
	var out bytes.Buffer
	window := 1500 * time.Millisecond
	started := time.Now()
	p, err := StartWithTimeoutToOptions([]string{script}, 59991, 0, &out, &out, StartOptions{NoProgressWindow: window})
	if err == nil {
		_ = p.Stop()
		t.Fatal("silent loader reported ready")
	}
	var failure *StartupFailure
	if !errors.As(err, &failure) || failure.Outcome != "timeout" {
		t.Fatalf("silent loader = %v (%#v)", err, failure)
	}
	if !strings.Contains(err.Error(), "timeout waiting for server") || !strings.Contains(err.Error(), "no load progress for 1.5s") {
		t.Fatalf("error does not name the window: %v", err)
	}
	if failure.NoProgressWindow != window || failure.Timeout != 0 {
		t.Fatalf("failure limits = window %s total %s", failure.NoProgressWindow, failure.Timeout)
	}
	if elapsed := time.Since(started); elapsed < window || elapsed > 10*time.Second {
		t.Fatalf("elapsed %s for a %s window", elapsed, window)
	}
	if p.IsRunning() {
		t.Fatal("stalled loader was left running")
	}
	if !strings.Contains(out.String(), "stops after 2s without load progress") {
		t.Fatalf("start lines do not name the window:\n%s", out.String())
	}
}

// A loader that keeps producing output runs past the window: it ends on its
// own (here by exiting) instead of being cut off.
func TestNoProgressWindowWaitsWhileOutputGrows(t *testing.T) {
	shortLoadSampling(t)
	script := writeScript(t, "i=0\nwhile [ $i -lt 12 ]; do echo \"load_tensors: chunk $i\" >&2; sleep 0.25; i=$((i+1)); done\nexit 3\n")
	var out bytes.Buffer
	// Activity alone may carry 3 windows (6 s), longer than the 3 s of output.
	_, err := StartWithTimeoutToOptions([]string{script}, 59990, 0, &out, &out, StartOptions{NoProgressWindow: 2 * time.Second})
	var failure *StartupFailure
	if !errors.As(err, &failure) || failure.Outcome != "exited" {
		t.Fatalf("progressing loader = %v (%#v); want it to run to its own exit", err, failure)
	}
	if failure.Elapsed < 2500*time.Millisecond {
		t.Fatalf("loader ended after %s, before its 3 s of output", failure.Elapsed)
	}
}

// A backend that prints forever but loads no model bytes still fails: output
// alone keeps a start alive for at most activityWindowsWithoutBytes windows.
func TestChattyBackendThatLoadsNothingStillFails(t *testing.T) {
	shortLoadSampling(t)
	script := writeScript(t, "while :; do echo 'retrying device init' >&2; sleep 0.1; done\n")
	var out bytes.Buffer
	window := 500 * time.Millisecond
	started := time.Now()
	p, err := StartWithTimeoutToOptions([]string{script}, 59987, 0, &out, &out, StartOptions{NoProgressWindow: window})
	if err == nil {
		_ = p.Stop()
		t.Fatal("chatty backend reported ready")
	}
	var failure *StartupFailure
	if !errors.As(err, &failure) || failure.Outcome != "timeout" || !strings.Contains(err.Error(), "no model bytes loaded") {
		t.Fatalf("chatty backend = %v (%#v)", err, failure)
	}
	if elapsed := time.Since(started); elapsed < activityWindowsWithoutBytes*window || elapsed > 15*time.Second {
		t.Fatalf("chatty backend ended after %s", elapsed)
	}
}

// A hard total limit (HEALTH_TIMEOUT) wins over progress.
func TestHardTotalLimitWinsOverProgress(t *testing.T) {
	shortLoadSampling(t)
	script := writeScript(t, "while :; do echo 'load_tensors: chunk' >&2; sleep 0.1; done\n")
	var out bytes.Buffer
	started := time.Now()
	p, err := StartWithTimeoutToOptions([]string{script}, 59989, 1200*time.Millisecond, &out, &out, StartOptions{NoProgressWindow: time.Hour})
	if err == nil {
		_ = p.Stop()
		t.Fatal("endless loader reported ready")
	}
	var failure *StartupFailure
	if !errors.As(err, &failure) || failure.Outcome != "timeout" || strings.Contains(err.Error(), "no load progress") {
		t.Fatalf("hard limit = %v (%#v)", err, failure)
	}
	if elapsed := time.Since(started); elapsed > 10*time.Second {
		t.Fatalf("hard limit ignored: %s", elapsed)
	}
}

// A discarded backend (the allocation probe) still shows its progress line on
// ProgressOut, under its own tag, without forwarding backend output.
func TestDiscardedBackendShowsProgressOnProgressOut(t *testing.T) {
	shortLoadSampling(t)
	script := writeScript(t, "echo 'secret backend line' >&2\nexec sleep 30\n")
	var progress bytes.Buffer
	_, err := StartWithTimeoutToOptions([]string{script}, 59988, 0, discardWriter{}, discardWriter{},
		StartOptions{NoProgressWindow: 700 * time.Millisecond, ProgressOut: &progress, ProgressTag: "[launch] allocation probe:"})
	if err == nil {
		t.Fatal("probe reported ready")
	}
	got := progress.String()
	if !strings.Contains(got, "[launch] allocation probe: loading") || !strings.Contains(got, "[launch] allocation probe: health check") {
		t.Fatalf("probe progress missing:\n%s", got)
	}
	for _, line := range strings.Split(got, "\n") {
		if strings.HasPrefix(line, "secret backend line") {
			t.Fatalf("backend output was forwarded:\n%s", got)
		}
	}
}

type discardWriter struct{}

func (discardWriter) Write(p []byte) (int, error) { return len(p), nil }
