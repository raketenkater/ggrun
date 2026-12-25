package main

import (
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"sync/atomic"
	"testing"

	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/controller"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
)

// A launch is not tested again once two complete tests ended degraded. Every
// request here is answered in process; no stand-in program starts.
func TestDegradedLaunchIsNotTestedAgain(t *testing.T) {
	// Every answer differs, so a test ends as "output varied across replay".
	var sent atomic.Int32
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			http.NotFound(w, r)
			return
		}
		_, _ = io.WriteString(w, fmt.Sprintf(`{"choices":[{"message":{"content":"answer %d"}}]}`, sent.Add(1)))
	}))
	defer backend.Close()
	u, err := url.Parse(backend.URL)
	if err != nil {
		t.Fatal(err)
	}
	port, err := strconv.Atoi(u.Port())
	if err != nil {
		t.Fatal(err)
	}

	type launch struct {
		req      launchRequest
		model    placement.ModelProfile
		be       backendInfo
		caps     detect.Capabilities
		strategy placement.Strategy
		args     []string
		testFlag string // --first-start-test
	}
	var cache, placementFile string
	var base launch
	fresh := func() {
		cache = t.TempDir()
		placementFile = filepath.Join(t.TempDir(), "placement.json")
		base = launch{
			req:      launchRequest{Host: u.Hostname(), Port: port},
			model:    placement.ModelProfile{Path: "/models/test.gguf", Name: "test", ModelArch: "test", SizeBytes: 1234},
			be:       backendInfo{Tag: "llama", Identity: "build-a"},
			strategy: placement.Strategy{Type: placement.MoEOffload, PlacementCachePath: placementFile},
			args:     []string{"llama-server", "-ot", "16", "-cram", "5632"},
		}
		base.req.ProfilePolicyIdentity = requestedLaunchPolicyIdentity(&base.req, &base.model)
	}
	// tested starts the launch and reports whether it sent test requests.
	tested := func(change func(*launch)) bool {
		t.Helper()
		l := base
		l.args = slices.Clone(base.args)
		if change != nil {
			change(&l)
		}
		cfg := &config.Config{CacheDir: cache}
		if l.testFlag != "" {
			if err := cfg.SetOption("FIRST_START_TEST", l.testFlag, "flag"); err != nil {
				t.Fatal(err)
			}
		}
		before, given := sent.Load(), slices.Clone(l.args)
		if err := verifyAndActivateLaunch(&l.req, cfg, &l.model, &l.be, &l.caps, &l.strategy, l.args, "", nil); err != nil {
			t.Fatal(err)
		}
		// The argv a restart would start the server with is left as it is.
		if !slices.Equal(l.args, given) {
			t.Fatalf("the argv was changed: %v", l.args)
		}
		return sent.Load() > before
	}
	argv := func(args ...string) func(*launch) {
		return func(l *launch) { l.args = append([]string{"llama-server"}, args...) }
	}
	// twice leaves two degraded tests of the base launch behind.
	twice := func() {
		t.Helper()
		fresh()
		if !tested(nil) || !tested(nil) {
			t.Fatal("one degraded result was enough")
		}
		if tested(nil) {
			t.Fatal("tested a third time")
		}
	}

	twice()
	for _, same := range [][]string{{"-ot", "16", "-cram", "5120"}, {"-ot", "16", "--cache-ram", "4096"}} {
		if tested(argv(same...)) {
			t.Fatalf("another cache size was tested: %v", same)
		}
	}
	if _, err := os.Stat(placementFile); !os.IsNotExist(err) {
		t.Fatalf("a degraded plan was promoted: %v", err)
	}
	if saved, _ := filepath.Glob(filepath.Join(cache, "verified-configs", "*")); len(saved) != 0 {
		t.Fatalf("a degraded plan was saved as verified: %v", saved)
	}

	for name, change := range map[string]func(*launch){
		"no cache":             argv("-ot", "16", "-cram", "0"),
		"unlimited cache":      argv("-ot", "16", "-cram", "-1"),
		"later flag, no cache": argv("-ot", "16", "-cram", "5632", "--cache-ram", "0"),
		"checkpoint count":     argv("-ot", "16", "-cram", "5632", "--ctx-checkpoints", "4"),
		"command":              argv("-ot", "17", "-cram", "5632"),
		"engine build":         func(l *launch) { l.be.Identity = "build-b" },
		"model":                func(l *launch) { l.model.SizeBytes++ },
		"no cached config":     func(l *launch) { l.req.NoCachedConfig = true },
		"pending speed search": func(l *launch) { l.req.CalibrationPending = true },
		"test asked for":       func(l *launch) { l.testFlag = "on" },
	} {
		twice()
		if !tested(change) {
			t.Fatalf("another %s was not tested", name)
		}
	}

	// Two commands of one scope: 16 layers, then 17, then 17 with another cache.
	fresh()
	other := argv("-ot", "17", "-cram", "5120")
	if !tested(nil) || !tested(other) {
		t.Fatal("the first two starts were not tested")
	}
	if tested(argv("-ot", "17", "-cram", "4608")) {
		t.Fatal("the third start was tested")
	}
	if tested(nil) {
		t.Fatal("the first command's result is one of the two newest, yet it was tested")
	}

	// Out of memory while serving revokes the launch for every cache size.
	twice()
	if err := invalidateRuntimeOOMLaunch(&base.req, &config.Config{CacheDir: cache}, &base.model, &base.be, &base.caps, &base.strategy,
		[]string{"llama-server", "-ot", "16", "-cram", "5120"}, "CUDA OOM"); err != nil {
		t.Fatal(err)
	}
	if !tested(nil) {
		t.Fatal("a launch that ran out of memory was not tested again")
	}

	// record files a result for another command, or a newer one for this.
	record := func(args []string, states ...controller.State) {
		t.Helper()
		scope := launchProfileScope(&base.req, &base.model, &base.be, &base.caps)
		store := controller.Store{CacheDir: cache}
		p, err := store.Begin(controller.Profile{Scope: scope, ArgsHash: controller.HashArgs(args), BackendIdentity: base.be.Identity,
			ModelIdentity: placement.SpecTargetIdentity(&base.model), HardwareIdentity: launchHardwareIdentity(&base.caps),
			Properties: map[string]string{controller.PropertyLaunchKey: launchKey(args)}})
		if err != nil {
			t.Fatal(err)
		}
		for _, state := range states {
			if _, err := store.Transition(scope, p.ID, state, "", "cache-canary"); err != nil {
				t.Fatal(err)
			}
		}
	}
	// Another command passes after one degraded result of this one.
	fresh()
	if !tested(nil) {
		t.Fatal("not tested")
	}
	record([]string{"llama-server", "passed"}, controller.StateAllocationVerified, controller.StateLoadHealthy,
		controller.StateFunctionalVerified, controller.StateCacheVerified, controller.StatePerformanceVerified,
		controller.StateActive)
	if !tested(nil) {
		t.Fatal("a pass after this launch's degraded result did not lead to a test")
	}
	// Degraded, passed, degraded is not two in a row.
	fresh()
	if !tested(other) {
		t.Fatal("not tested")
	}
	// The pass becomes the active profile, which the record keeps apart.
	record([]string{"llama-server", "passed"}, controller.StateAllocationVerified, controller.StateLoadHealthy,
		controller.StateFunctionalVerified, controller.StateCacheVerified, controller.StatePerformanceVerified,
		controller.StateActive)
	if !tested(nil) || !tested(nil) {
		t.Fatal("a passed test between two degraded ones did not count")
	}
	// Now the two newest are degraded; the older pass, kept apart, does not count.
	if tested(nil) {
		t.Fatal("tested although the two newest results are degraded")
	}
	// A newer rejected, interrupted or incomplete (endpoint only, too slow:
	// degraded without the complete mark) result of this launch decides.
	for _, end := range []controller.State{controller.StateRejected, controller.StateAllocationVerified, controller.StateDegraded} {
		twice()
		record(base.args, end)
		if !tested(nil) {
			t.Fatalf("a newer %s result did not lead to a test", end)
		}
	}

	// A context too small to prove reuse: endpoint only, tested every time.
	fresh()
	base.strategy.ContextSize = 512
	for i := 0; i < 3; i++ {
		if !tested(nil) {
			t.Fatal("an endpoint-only result was kept")
		}
	}
}
