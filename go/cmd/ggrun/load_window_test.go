package main

import (
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/raketenkater/ggrun/pkg/placement"
	"github.com/raketenkater/ggrun/pkg/server"
)

// An ordinary start of a MoE model over 100 GiB gets a 60-minute no-progress
// window, for the probe and the production load alike. Bounded work keeps the
// size-scaled 30-minute hard ceiling, and so does calibration's pricing.
func TestBigMoEStartGetsAnHourWithoutProgress(t *testing.T) {
	big := &placement.ModelProfile{SizeBytes: 300 << 30, IsMoE: true}
	if got := startLoadWindow(big); got != time.Hour {
		t.Fatalf("big MoE start window = %s, want 1h", got)
	}
	if got := autoStartupTimeout(big); got != 30*time.Minute {
		t.Fatalf("hard ceiling moved to %s; calibration and challengers price loads at it", got)
	}
	if got := restartAdmissionWindow(big); got != time.Hour {
		t.Fatalf("calibration restart window = %s, want the unchanged 2 x 30m", got)
	}
	for _, m := range []*placement.ModelProfile{
		{SizeBytes: 300 << 30},              // dense
		{SizeBytes: 90 << 30, IsMoE: true},  // MoE under 100 GiB
		{SizeBytes: 100 << 30, IsMoE: true}, // not over 100 GiB
		nil,
	} {
		if got, want := startLoadWindow(m), autoStartupTimeout(m); got != want {
			t.Fatalf("start window for %+v = %s, want the unchanged %s", m, got, want)
		}
	}

	clock := &admissionClock{t: time.Unix(1_700_000_000, 0)}
	work := newAdmissionWork("start", startupAdmissionWindow(big), admissionLoadCeiling("start", big), maxStartAdmissionLoads, "", clock.now)
	probe, err := work.beginLoad(work.probeTimeout(big))
	if err != nil {
		t.Fatal(err)
	}
	if got := work.loadLimit(probe); got != (loadLimit{Window: time.Hour}) {
		t.Fatalf("probe limit = %+v, want a 1h no-progress window", got)
	}
	// The probe stalls for its whole window; the production load still gets
	// a whole window, and so does a third start.
	clock.advance(probe)
	work.endLoad(probe, probe)
	for i := 0; i < 2; i++ {
		next, err := work.beginLoad(startupAdmissionWindow(big))
		if err != nil {
			t.Fatalf("start %d refused after a stalled probe: %v", i+2, err)
		}
		if got := work.loadLimit(next); got != (loadLimit{Window: time.Hour}) {
			t.Fatalf("start %d limit = %+v, want a whole 1h window", i+2, got)
		}
		clock.advance(next)
		work.endLoad(next, next)
	}
	if _, err := work.beginLoad(time.Hour); !isAdmissionBudgetError(err) {
		t.Fatalf("a stalled admission was not bounded: %v", err)
	}

	// An ordinary restart (advisor retry, runtime-OOM relaunch) gets the
	// window too.
	relaunch := newAdmissionWork("start", relaunchAdmissionWindow(big), admissionLoadCeiling("start", big), maxStartAdmissionLoads, "", nil)
	if got, _ := relaunch.beginLoad(relaunch.probeTimeout(big)); got != time.Hour {
		t.Fatalf("relaunch window = %s, want 1h", got)
	}

	for _, phase := range []string{"challenger", "restore"} {
		w := newAdmissionWork(phase, restartAdmissionWindow(big), admissionLoadCeiling(phase, big), maxBoundedAdmissionLoads, "", nil)
		reserved, err := w.beginLoad(w.probeTimeout(big))
		if err != nil {
			t.Fatal(err)
		}
		if got := w.loadLimit(reserved); got != (loadLimit{Total: 30 * time.Minute}) {
			t.Fatalf("%s limit = %+v, want the 30m hard total", phase, got)
		}
	}
	var unbudgeted *admissionWork
	if got := unbudgeted.probeTimeout(big); got != 30*time.Minute {
		t.Fatalf("unbudgeted probe = %s, want the 30m hard ceiling", got)
	}
	if warning := longModelLoadWarningLimit(big, startLoadWindow(big), 0); !strings.Contains(warning, "1h0m0s without load progress") {
		t.Fatalf("warning = %q", warning)
	}
}

// HEALTH_TIMEOUT is a hard total that replaces the hour, longer or shorter.
func TestHealthTimeoutWinsOverTheHourWindow(t *testing.T) {
	big := &placement.ModelProfile{SizeBytes: 300 << 30, IsMoE: true}
	for _, health := range []time.Duration{20 * time.Minute, 3 * time.Hour} {
		work := newAdmissionWork("start", startupAdmissionWindow(big), admissionLoadCeiling("start", big), maxStartAdmissionLoads, "", nil)
		work.healthTimeout = health
		reserved, err := work.beginLoad(work.probeTimeout(big))
		if err != nil {
			t.Fatal(err)
		}
		timeout, opts := work.loadLimit(reserved).startOptions(server.StartOptions{})
		if timeout != health || opts.NoProgressWindow != 0 {
			t.Fatalf("HEALTH_TIMEOUT %s: total %s window %s, want the total alone", health, timeout, opts.NoProgressWindow)
		}
	}
}

// Lazy lookup ranges reach the start only when the argv turns a reviewed lazy
// loader on; under the layer policy the tables are read like any weight.
func TestLazyLoadRangesFollowTheLazyPolicy(t *testing.T) {
	if runtime.GOOS != "linux" {
		t.Skip("the reviewed loader is Linux-only")
	}
	model := engramModel()
	model.SparseLookupRanges = []placement.SparseLookupRange{{Shard: "m-00003-of-00008.gguf", Offset: 4096, Bytes: engramTierBytes}}
	be := reviewedLazyBackend()
	got := lazyLoadRanges(be, []string{be.Path, "--lazy-mode", "on"}, model)
	if len(got) != 1 || got[0] != (server.ShardRange{Shard: "m-00003-of-00008.gguf", Offset: 4096, Bytes: engramTierBytes}) {
		t.Fatalf("lazy policy ranges = %+v", got)
	}
	for name, args := range map[string][]string{
		"layer policy":   {be.Path, "--lazy-mode", "off"},
		"no lazy flag":   {be.Path},
		"unreviewed bin": nil,
	} {
		b := be
		if args == nil {
			b, args = &backendInfo{Path: "/b/llama-server", Identity: "x"}, []string{"/b/llama-server", "--lazy-mode", "on"}
		}
		if got := lazyLoadRanges(b, args, model); got != nil {
			t.Fatalf("%s: ranges %+v, want none", name, got)
		}
	}
}
