package main

import (
	"bytes"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/placement"
	"github.com/raketenkater/ggrun/pkg/server"
)

// D6: an ordinary start fails only when its load stopped making progress for
// the model's startup ceiling; the user's HEALTH_TIMEOUT is a hard total that
// replaces the window.
func TestOrdinaryStartUsesNoProgressWindowAndHealthTimeoutWins(t *testing.T) {
	work := newAdmissionWork("start", 90*time.Minute, 30*time.Minute, maxStartAdmissionLoads, "", nil)
	reserved, err := work.beginLoad(90 * time.Minute)
	if err != nil {
		t.Fatal(err)
	}
	if got := work.loadLimit(reserved); got != (loadLimit{Window: 30 * time.Minute}) {
		t.Fatalf("ordinary start limit = %+v, want a 30m no-progress window and no total", got)
	}
	work.healthTimeout = 2 * time.Hour
	if got := work.loadLimit(reserved); got != (loadLimit{Total: 2 * time.Hour}) {
		t.Fatalf("HEALTH_TIMEOUT limit = %+v, want the user's 2h total", got)
	}
	if got := configHealthTimeout(&config.Config{HealthTimeout: 7200}); got != 2*time.Hour {
		t.Fatalf("HEALTH_TIMEOUT is seconds: got %s", got)
	}
	if got := configHealthTimeout(&config.Config{}); got != 0 {
		t.Fatalf("unset HEALTH_TIMEOUT = %s", got)
	}
}

// Contract invariant 10: optimizer challengers, restorations and prescreens
// are priced at the ceiling, so they keep a hard total that HEALTH_TIMEOUT can
// only shorten.
func TestBoundedExperimentsKeepAHardTotal(t *testing.T) {
	for _, phase := range []string{"challenger", "restore", "prescreen"} {
		work := newAdmissionWork(phase, 60*time.Minute, 30*time.Minute, maxBoundedAdmissionLoads, "", nil)
		reserved, err := work.beginLoad(60 * time.Minute)
		if err != nil {
			t.Fatal(err)
		}
		if got := work.loadLimit(reserved); got != (loadLimit{Total: 30 * time.Minute}) {
			t.Fatalf("%s limit = %+v, want the 30m hard total", phase, got)
		}
		work.healthTimeout = 2 * time.Hour
		if got := work.loadLimit(reserved); got != (loadLimit{Total: 30 * time.Minute}) {
			t.Fatalf("%s: a longer HEALTH_TIMEOUT unbounded the experiment: %+v", phase, got)
		}
		work.healthTimeout = 10 * time.Minute
		if got := work.loadLimit(reserved); got != (loadLimit{Total: 10 * time.Minute}) {
			t.Fatalf("%s: a shorter HEALTH_TIMEOUT was ignored: %+v", phase, got)
		}
		deadline := work.deadline
		work.endLoad(reserved, 3*reserved)
		if !work.deadline.Equal(deadline) {
			t.Fatalf("%s: a bounded experiment's window was extended", phase)
		}
	}
	var nilWork *admissionWork
	if got := nilWork.loadLimit(time.Minute); got != (loadLimit{Total: time.Minute}) {
		t.Fatalf("unbudgeted gate limit = %+v", got)
	}
}

// A cold probe that keeps reading for longer than the admission window must
// not cost the production start it was run for; stalled loads still end the
// admission within its window and load allowance.
func TestProgressingProbeKeepsTheProductionStart(t *testing.T) {
	clock := &admissionClock{t: time.Unix(1_700_000_000, 0)}
	ceiling := 30 * time.Minute
	work := newAdmissionWork("start", 3*ceiling, ceiling, maxStartAdmissionLoads, "", clock.now)
	probe, err := work.beginLoad(ceiling)
	if err != nil {
		t.Fatal(err)
	}
	clock.advance(4 * ceiling) // slow disk, progressing the whole time
	work.endLoad(probe, 4*ceiling)
	production, err := work.beginLoad(3 * ceiling)
	if err != nil {
		t.Fatalf("production start refused after a progressing probe: %v", err)
	}
	if production != ceiling {
		t.Fatalf("production window = %s, want the %s ceiling", production, ceiling)
	}

	stalled := newAdmissionWork("start", 3*ceiling, ceiling, maxStartAdmissionLoads, "", clock.now)
	loads := 0
	for {
		reserved, err := stalled.beginLoad(3 * ceiling)
		if err != nil {
			if !isAdmissionBudgetError(err) {
				t.Fatalf("stalled admission ended with %v", err)
			}
			break
		}
		loads++
		clock.advance(reserved) // the window ran out without progress
		stalled.endLoad(reserved, reserved)
		if loads > maxStartAdmissionLoads {
			t.Fatal("stalled loads were not bounded")
		}
	}
	if loads != 3 {
		t.Fatalf("stalled admission started %d loads, want 3 within its window", loads)
	}
}

// The contained allocation probe can do the whole cold read: it gets the
// same window as the production start and a progress line of its own, while
// its backend output stays discarded.
func TestAllocationProbeGetsTheWindowAndAProgressLine(t *testing.T) {
	work := newAdmissionWork("start", 90*time.Minute, 30*time.Minute, maxStartAdmissionLoads, "", nil)
	reserved, err := work.beginLoad(allocationProbeTimeout(&placement.ModelProfile{SizeBytes: 200 << 30, IsMoE: true}))
	if err != nil {
		t.Fatal(err)
	}
	var progress bytes.Buffer
	timeout, opts := allocationProbeStartOptions(work.loadLimit(reserved), server.StartOptions{MemoryMaxMB: 4096}, &progress)
	if timeout != 0 || opts.NoProgressWindow != 30*time.Minute {
		t.Fatalf("probe limit = total %s window %s, want no total and a 30m window", timeout, opts.NoProgressWindow)
	}
	if opts.ProgressOut != &progress || !strings.Contains(opts.ProgressTag, "allocation probe") || opts.MemoryMaxMB != 4096 {
		t.Fatalf("probe options = %+v", opts)
	}
	work.healthTimeout = time.Hour
	timeout, opts = allocationProbeStartOptions(work.loadLimit(reserved), server.StartOptions{}, &progress)
	if timeout != time.Hour || opts.NoProgressWindow != 0 {
		t.Fatalf("probe with HEALTH_TIMEOUT = total %s window %s", timeout, opts.NoProgressWindow)
	}
}

// End to end through the start boundary: HEALTH_TIMEOUT ends a backend that
// keeps logging (progress) and the ledger records it as a total limit.
func TestHealthTimeoutEndsAProgressingStart(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX fake backend")
	}
	backend := writeFakeBackend(t, "llama-server", "while :; do echo 'load_tensors: chunk' >&2; sleep 0.2; done\n")
	cacheDir := t.TempDir()
	args := []string{backend, "--port", "59994"}
	started := time.Now()
	_, _, _, err := startLaunchWithCUDAOOMRecoveryState(
		&launchRequest{SpecMode: "off", Port: 59994}, &config.Config{CacheDir: cacheDir, HealthTimeout: 1},
		&placement.ModelProfile{Basename: "endless"}, nil, &backendInfo{Path: backend, Identity: "fake"}, nil, args,
		time.Minute, newLaunchMemoryRecovery(),
	)
	if err == nil {
		t.Fatal("endless loader reported success")
	}
	if elapsed := time.Since(started); elapsed > 20*time.Second {
		t.Fatalf("HEALTH_TIMEOUT did not end the start: %s", elapsed)
	}
	records := readLaunchWork(t, cacheDir)
	if len(records) == 0 {
		t.Fatal("no ledger record")
	}
	rec := records[0]
	if rec.Kind != "production" || rec.Outcome != "timeout" || rec.TimeoutSec != 1 || rec.NoProgress {
		t.Fatalf("record = %#v, want a 1 s total-limit timeout", rec)
	}
}
