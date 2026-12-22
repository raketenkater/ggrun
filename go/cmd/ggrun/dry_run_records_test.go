//go:build linux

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

// A file or directory the user cannot read must not stop a dry run, and bulk
// data stays out of the private copy.
func TestCopyRecordsSkipsWhatItCannotUse(t *testing.T) {
	from, to := t.TempDir(), filepath.Join(t.TempDir(), "copy")
	for name, size := range map[string]int64{"a.probe": 3, "sub/b.json": 3, "big.bin": scratchRecordsMaxBytes + 1, "locked/c.json": 3, "secret.json": 3} {
		path := filepath.Join(from, name)
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, nil, 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.Truncate(path, size); err != nil {
			t.Fatal(err)
		}
	}
	want := []string{"a.probe", "sub/b.json"}
	if err := os.Chmod(filepath.Join(from, "secret.json"), 0); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(filepath.Join(from, "locked"), 0); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(filepath.Join(from, "locked"), 0o700) })
	if _, err := os.ReadFile(filepath.Join(from, "secret.json")); err == nil {
		t.Skip("this user or system reads files without permission")
	}
	if err := copyRecords(from, to); err != nil {
		t.Fatal(err)
	}
	got := dirContents(t, to)
	for _, name := range want {
		if _, ok := got[filepath.Join(to, filepath.FromSlash(name))]; !ok {
			t.Errorf("%s was not copied", name)
		}
	}
	if len(got) != len(want) {
		t.Errorf("copied %d files, want %v", len(got), want)
	}
	if err := copyRecords(filepath.Join(from, "missing"), to); err != nil {
		t.Errorf("a cache that does not exist yet: %v", err)
	}
}

// Without room for the private copy the dry run still shows its plan, says what
// it skipped, and its estimate refuses what does not fit.
func TestDryRunWithoutAPrivateCopy(t *testing.T) {
	launchOrderTestEnv(t)
	launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: "gpu24/no-private-copy"}}, func(t *testing.T) {
		oneLaunchFakeSMI(t)
		model := amdPlanDense27B()
		req, in, _ := oneLaunchInputs(t, oneLaunchNVIDIA24, model, 600, []string{model.Path})
		t.Setenv("TMPDIR", filepath.Join(t.TempDir(), "missing"))
		plan, lines, refusal, planErr := planDryRun(req, in)
		if planErr != nil || refusal != nil || len(plan.ServerArgv) == 0 {
			t.Fatalf("plan %+v refusal %+v error %+v", plan, refusal, planErr)
		}
		if len(lines) != 1 || !strings.Contains(lines[0], "not run: could not copy the saved measurements") || !strings.Contains(lines[0], "flag check") {
			t.Fatalf("lines %q", lines)
		}
		plan.Strategy = &placement.Strategy{Type: placement.DenseCPUOffload, ResourceLedger: &placement.ResourceLedger{Devices: []placement.DeviceResourceLedger{
			{GPU: 0, FreeMB: 1587, ContextMB: 4000, SlackMB: -2758},
		}}}
		if _, refusal, again := dryRunPreflight(plan, false); refusal == nil || refusal.Code != 1 || again {
			t.Fatalf("an estimate that does not fit: refusal %+v again %v", refusal, again)
		}
	})
}
