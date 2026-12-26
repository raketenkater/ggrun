package main

import (
	"net/http"
	"net/http/httptest"
	"net/url"
	"strconv"
	"testing"
	"time"

	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/controller"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
)

// An active profile skips the first-start check only on the engine build that
// passed it.
func TestActiveProfileIsBoundToTheEngineBuild(t *testing.T) {
	// A server that answers nothing: the check fails whenever it runs.
	server := httptest.NewServer(http.NotFoundHandler())
	defer server.Close()
	u, err := url.Parse(server.URL)
	if err != nil {
		t.Fatal(err)
	}
	port, err := strconv.Atoi(u.Port())
	if err != nil {
		t.Fatal(err)
	}
	cfg := &config.Config{CacheDir: t.TempDir()}
	model := &placement.ModelProfile{Path: "/models/test.gguf", Name: "test", ModelArch: "test", SizeBytes: 1234}
	built := &backendInfo{Tag: "llama", Identity: "backend-build-a"}
	caps := &detect.Capabilities{}
	req := &launchRequest{Host: u.Hostname(), Port: port, NoCachedConfig: true}
	req.ProfilePolicyIdentity = requestedLaunchPolicyIdentity(req, model)
	args := []string{"llama-server", "-m", model.Path, "--port", "8081"}
	strategy := &placement.Strategy{}
	scope := launchProfileScope(req, model, built, caps)
	store := controller.Store{CacheDir: cfg.CacheDir}
	profile, err := store.Begin(controller.Profile{Scope: scope, BackendIdentity: built.Identity, ArgsHash: controller.HashArgs(args)})
	if err != nil {
		t.Fatal(err)
	}
	for _, state := range []controller.State{
		controller.StateAllocationVerified, controller.StateLoadHealthy, controller.StateFunctionalVerified,
		controller.StateCacheVerified, controller.StatePerformanceVerified, controller.StateActive,
	} {
		if _, err := store.Transition(scope, profile.ID, state, "", "test"); err != nil {
			t.Fatal(err)
		}
	}
	if err := verifyAndActivateLaunch(req, cfg, model, built, caps, strategy, args, "", nil); err != nil {
		t.Fatalf("same build, same command: the check ran again: %v", err)
	}
	// A launch ggrun moved off port 8081 is the same launch.
	moved := *req
	moved.movedFromPort = 8081
	served := setArgValue(args, "--port", u.Port())
	if err := verifyAndActivateLaunch(&moved, cfg, model, built, caps, strategy, served, "", nil); err != nil {
		t.Fatalf("a moved port ran the check again: %v", err)
	}
	updated := &backendInfo{Tag: "llama", Identity: "backend-build-b"}
	if err := verifyAndActivateLaunch(req, cfg, model, updated, caps, strategy, args, "", nil); err == nil {
		t.Fatal("the check was skipped after an engine update")
	}

	// Switched off it does not run, and nothing counts as tested; the result of a
	// speed search is still tested.
	if err := cfg.SetOption("FIRST_START_TEST", "off", "file"); err != nil {
		t.Fatal(err)
	}
	if err := verifyAndActivateLaunch(req, cfg, model, updated, caps, strategy, args, "", nil); err != nil {
		t.Fatalf("the check is off and ran: %v", err)
	}
	if store.IsActiveBuild(scope, controller.HashArgs(args), updated.Identity) {
		t.Fatal("an untested command counts as tested")
	}
	searched := *req
	searched.CalibrationPending = true
	if err := verifyAndActivateLaunch(&searched, cfg, model, updated, caps, strategy, args, "", nil); err == nil {
		t.Fatal("the result of a speed search was not tested")
	}
}

func TestFirstStartTestTimeIsAnOption(t *testing.T) {
	cfg := config.Defaults()
	if got := firstStartTestTime(cfg); got != cacheCanaryPrefillBudget {
		t.Errorf("not set: %s", got)
	}
	if err := cfg.SetOption("FIRST_START_TEST_TIME", "90", "file"); err != nil {
		t.Fatal(err)
	}
	if got := firstStartTestTime(cfg); got != 90*time.Second {
		t.Errorf("90 seconds became %s", got)
	}
}
