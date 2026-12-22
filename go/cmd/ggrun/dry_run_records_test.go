package main

import (
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
)

// dirContents maps every file below dir to its content.
func dirContents(t *testing.T, dir string) map[string]string {
	t.Helper()
	out := map[string]string{}
	err := filepath.WalkDir(dir, func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		data, err := os.ReadFile(path)
		out[path] = string(data)
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	return out
}

// The previous run of this exact launch ended in an OOM, and the backend's
// parser rejects a flag ggrun generates. A launch files both and re-plans; the
// dry run shows the argv the launch then starts and files nothing.
func TestDryRunTakesTheLaunchsRecoverySteps(t *testing.T) {
	launchOrderTestEnv(t)
	c := launchOrderCase{goldenPlanCase: goldenPlanCase{name: "gpu24/moe/recovery", hw: "gpu24", model: "moe"}}
	launchOrderRunCase(t, c, func(t *testing.T) {
		const refused = "--metrics"
		bin := filepath.Join(t.TempDir(), "llama-server")
		script := "#!/bin/sh\nfor arg in \"$@\"; do\n" +
			"  if [ \"$arg\" = \"" + refused + "\" ]; then echo 'error: unknown argument: " + refused + "' >&2; exit 1; fi\ndone\nexit 0\n"
		if err := os.WriteFile(bin, []byte(script), 0o755); err != nil {
			t.Fatal(err)
		}
		logs := t.TempDir()
		t.Setenv("LLM_LOG_DIR", logs)
		req, model := planLaunchFixture(t, c.hw, c.model, "--claude-code")
		cache, args := os.Getenv("LLM_CACHE_DIR"), req.OriginalArgs
		host, err := planLaunchSilentInventory(req.InventoryPath)
		if err != nil {
			t.Fatal(err)
		}
		plan := func(launch bool, repair argvRepair) *launchPlan {
			t.Helper()
			req, err := parseLaunchArgs(args)
			if err != nil {
				t.Fatal(err)
			}
			req.InventoryPath = ""
			be := goldenPlanBackend(t, "")
			be.Path, be.Help = bin, be.Help+"\n--version  print the version\n"
			in := goldenPlanInputs(t, c.name, model, be, nil)
			in.Detect = func() (*detect.Capabilities, error) { return host, nil }
			in.RepairArgv = repair
			if launch {
				cfg, err := config.Load()
				if err != nil {
					t.Fatal(err)
				}
				var envPrefix string
				req.ProfilePolicyIdentity = requestedLaunchPolicyIdentity(req, model)
				detected := in.Detect
				in = launchOrderInputs(t, c.name, in, req, cfg, &envPrefix)
				in.Detect, in.RepairArgv = detected, repair
			}
			got, planErr := planLaunch(req, in)
			if planErr != nil || got.Refusal != nil {
				t.Fatalf("launch=%v: %+v %+v", launch, planErr, got)
			}
			t.Cleanup(got.discardScratch)
			return got
		}

		generated := plan(false, nil)
		first := plan(false, validateAndRepairBackendArgs)
		if !hasArg(generated.ServerArgv, refused) || hasArg(first.ServerArgv, refused) {
			t.Fatalf("%s was not generated and then removed:\n%v\n%v", refused, generated.ServerArgv, first.ServerArgv)
		}
		// A launch looks for the log under the identity of its first argv.
		log := fmt.Sprintf("[ggrun] launch-scope: %s\n%s\nn_slots = %d, n_ctx_slot = %d\n[launch] health check OK after 5s\n"+
			"ggml_backend_cuda_buffer_type_alloc_buffer: allocating 3000.00 MiB on device 0: cudaMalloc failed: out of memory\n",
			generated.LaunchScope, filepath.Base(model.Path), generated.Strategy.Parallel, generated.Strategy.ContextSize/generated.Strategy.Parallel)
		if err := os.WriteFile(claudeServerLogPath(generated.Config, req.Port, generated.LaunchScope), []byte(log), 0o600); err != nil {
			t.Fatal(err)
		}

		before := []map[string]string{dirContents(t, cache), dirContents(t, logs)}
		dry := plan(false, validateAndRepairBackendArgs)
		if after := []map[string]string{dirContents(t, cache), dirContents(t, logs)}; !reflect.DeepEqual(before, after) {
			t.Fatalf("the dry run changed the saved evidence:\n%v\n%v", before, after)
		}
		if reflect.DeepEqual(dry.ServerArgv, first.ServerArgv) {
			t.Fatal("the previous OOM did not change the dry run's plan")
		}
		launch := plan(true, validateAndRepairBackendArgs)
		if a, b := strings.Join(dry.ServerArgv, "\n"), strings.Join(launch.ServerArgv, "\n"); a != b {
			t.Fatalf("dry run and launch differ after recovery:\n%s\n---\n%s", a, b)
		}
		if reflect.DeepEqual(before[0], dirContents(t, cache)) {
			t.Fatal("the launch filed nothing: the fixture exercises no recovery")
		}
		dir := dry.scratchDir
		dry.discardScratch()
		if _, err := os.Stat(dir); dir == "" || !os.IsNotExist(err) {
			t.Fatalf("the private copy %q was not removed: %v", dir, err)
		}
	})
}

// A catalog chat template is written into the cache and named in the argv: the
// dry run names the path a launch uses, not its private copy.
func TestDryRunArgvNamesTheSavedPaths(t *testing.T) {
	plan := &launchPlan{Req: &launchRequest{}, Config: &config.Config{CacheDir: "/saved"}, Model: &placement.ModelProfile{},
		scratch: &config.Config{CacheDir: "/scratch/cache"}}
	got := plan.savedPaths([]string{"/scratch/cache-other", "--chat-template-file", "/scratch/cache/chat-templates/a.jinja"})
	want := []string{"/scratch/cache-other", "--chat-template-file", "/saved/chat-templates/a.jinja"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
}
