package main

import (
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"sync/atomic"
	"testing"

	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/controller"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
)

// A launch whose complete test ended degraded is not tested again, until one of
// the things it was measured on differs or the result is revoked.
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
	cache := t.TempDir()
	cfg := &config.Config{CacheDir: cache}
	placementFile := filepath.Join(t.TempDir(), "placement.json")
	model := &placement.ModelProfile{Path: "/models/test.gguf", Name: "test", ModelArch: "test", SizeBytes: 1234}
	be := &backendInfo{Tag: "llama", Identity: "build-a"}
	caps := &detect.Capabilities{}
	base := &launchRequest{Host: u.Hostname(), Port: port}
	base.ProfilePolicyIdentity = requestedLaunchPolicyIdentity(base, model)
	args := []string{"llama-server", "-m", model.Path}
	strategy := &placement.Strategy{Type: placement.MoEOffload, PlacementCachePath: placementFile}

	// start reports whether the launch sent test requests.
	start := func(change func(req *launchRequest, m *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities, strategy *placement.Strategy, args *[]string)) bool {
		t.Helper()
		req, m, b, c, s, a := *base, *model, *be, *caps, *strategy, args
		if change != nil {
			change(&req, &m, &b, &c, &s, &a)
		}
		before := sent.Load()
		if err := verifyAndActivateLaunch(&req, cfg, &m, &b, &c, &s, a, "", nil); err != nil {
			t.Fatal(err)
		}
		return sent.Load() > before
	}
	same := func() {
		t.Helper()
		if start(nil) {
			t.Fatal("the same launch was tested again")
		}
	}
	if !start(nil) {
		t.Fatal("the first start was not tested")
	}
	same()
	for name, change := range map[string]func(*launchRequest, *placement.ModelProfile, *backendInfo, *detect.Capabilities, *placement.Strategy, *[]string){
		"argv": func(_ *launchRequest, _ *placement.ModelProfile, _ *backendInfo, _ *detect.Capabilities, _ *placement.Strategy, a *[]string) {
			*a = append([]string{}, append(*a, "-fa")...)
		},
		"engine build": func(_ *launchRequest, _ *placement.ModelProfile, b *backendInfo, _ *detect.Capabilities, _ *placement.Strategy, _ *[]string) {
			b.Identity = "build-b"
		},
		"model": func(_ *launchRequest, m *placement.ModelProfile, _ *backendInfo, _ *detect.Capabilities, _ *placement.Strategy, _ *[]string) {
			m.SizeBytes++
		},
		"hardware": func(_ *launchRequest, _ *placement.ModelProfile, _ *backendInfo, c *detect.Capabilities, _ *placement.Strategy, _ *[]string) {
			c.RAM.TotalMB = 4096
		},
		"no cached config": func(r *launchRequest, _ *placement.ModelProfile, _ *backendInfo, _ *detect.Capabilities, _ *placement.Strategy, _ *[]string) {
			r.NoCachedConfig = true
		},
		"pending speed search": func(r *launchRequest, _ *placement.ModelProfile, _ *backendInfo, _ *detect.Capabilities, _ *placement.Strategy, _ *[]string) {
			r.CalibrationPending = true
		},
	} {
		if !start(change) {
			t.Fatalf("another %s was not tested", name)
		}
	}
	// The first launch's result is now in history, behind the others.
	same()
	if _, err := os.Stat(placementFile); !os.IsNotExist(err) {
		t.Fatalf("a degraded plan was promoted: %v", err)
	}
	if saved, _ := filepath.Glob(filepath.Join(cache, "verified-configs", "*")); len(saved) != 0 {
		t.Fatalf("a degraded plan was saved as verified: %v", saved)
	}

	// Out of memory while serving: test it again.
	if err := invalidateRuntimeOOMLaunch(base, cfg, model, be, caps, strategy, args, "CUDA OOM"); err != nil {
		t.Fatal(err)
	}
	if !start(nil) {
		t.Fatal("a launch that ran out of memory was not tested again")
	}
	same()

	// A newer result that is no complete degraded test decides.
	scope := launchProfileScope(base, model, be, caps)
	store := controller.Store{CacheDir: cache}
	newer := func(end controller.State) {
		t.Helper()
		p, err := store.Begin(controller.Profile{Scope: scope, ArgsHash: controller.HashArgs(args), BackendIdentity: be.Identity,
			ModelIdentity: placement.SpecTargetIdentity(model), HardwareIdentity: launchHardwareIdentity(caps)})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := store.Transition(scope, p.ID, end, "newer", "cache-canary"); err != nil {
			t.Fatal(err)
		}
	}
	// Rejected, too slow to measure, interrupted.
	for _, end := range []controller.State{controller.StateRejected, controller.StateDegraded, controller.StateAllocationVerified} {
		newer(end)
		if !start(nil) {
			t.Fatalf("a newer %s result did not lead to a test", end)
		}
		same()
	}

	// A context too small to prove reuse: endpoint only, tested every time.
	small := func(_ *launchRequest, _ *placement.ModelProfile, _ *backendInfo, _ *detect.Capabilities, s *placement.Strategy, a *[]string) {
		s.ContextSize = 512
		*a = []string{"llama-server", "-m", model.Path, "--ctx-size", "512"}
	}
	for i := 0; i < 2; i++ {
		if !start(small) {
			t.Fatal("an endpoint-only result was kept")
		}
	}
}
