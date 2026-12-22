package main

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/raketenkater/ggrun/pkg/backends"
	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
)

// dryRunPreflightOnce is dryRunPreflight's text for a plan that is already the
// second one, so a failed admission is the refusal a launch ends with.
func dryRunPreflightOnce(plan *launchPlan) (lines []string, refusal string) {
	defer plan.discardScratch()
	lines, planErr, _ := dryRunPreflight(plan, true)
	if planErr != nil {
		refusal = planErr.Message
	}
	return lines, refusal
}

// dryRunPreflightPlan is a dry run's plan of one AMD card on the gated path:
// the fit tool prints oracle and sysfs reports usedMB in use.
func dryRunPreflightPlan(t *testing.T, oracle string, usedMB int) (*launchPlan, string) {
	t.Helper()
	be := gatedPreflightFixture(t, gatedListing, oracle)
	fakeAMDGPUSysfs(t, synthAMD, synthAMDT*testMiB, int64(usedMB)*testMiB, "active")
	gatedHostFixture(t, synthInventory(true), true)
	cache := t.TempDir()
	model := &placement.ModelProfile{Path: filepath.Join(t.TempDir(), "m.gguf"), NumLayers: 65}
	plan := &launchPlan{
		Req:        &launchRequest{},
		Config:     &config.Config{CacheDir: cache},
		Caps:       &detect.Capabilities{GPUs: []detect.GPU{admissionAMD32(0)}},
		Model:      model,
		Backend:    be,
		Strategy:   plainPlan(),
		ServerArgv: []string{be.Path, "-m", model.Path},
	}
	return plan, cache
}

// The dry run runs the launch's memory admission. Where the oracle's rows fit
// no re-plan, a launch plans once more from what it measured and then refuses:
// so does the dry run (cmdDryRun exits 1), with the per-device arithmetic. Where
// they fit it says so. It files its measurements in the private copy only.
func TestDryRunPreflightRefusesWhatTheLaunchPreflightRefuses(t *testing.T) {
	plan, cache := dryRunPreflightPlan(t, gatedOracleRows, 26000)
	if lines, refusal, again := dryRunPreflight(plan, false); refusal != nil || !again || len(lines) != 1 || !strings.Contains(lines[0], "planning once more") {
		t.Fatalf("a first plan the oracle shows short: lines %q refusal %+v again %v", lines, refusal, again)
	}
	plan.discardScratch()
	plan, cache = dryRunPreflightPlan(t, gatedOracleRows, 26000)
	lines, refusal := dryRunPreflightOnce(plan)
	if refusal == "" || len(lines) != 0 || !strings.Contains(refusal, "a launch would refuse") || !strings.Contains(refusal, "Vulkan0") ||
		!strings.Contains(refusal, "model=16000 context=1200 compute=400") {
		t.Fatalf("an argv no re-plan fits was not refused: lines %q refusal %q", lines, refusal)
	}
	if entries, _ := os.ReadDir(cache); len(entries) != 0 {
		t.Fatalf("the dry run wrote %d cache entries", len(entries))
	}

	plan, _ = dryRunPreflightPlan(t, gatedOracleRows, 10)
	lines, refusal = dryRunPreflightOnce(plan)
	if refusal != "" || len(lines) == 0 || !strings.Contains(lines[len(lines)-1], "this argv fits") {
		t.Fatalf("a fitting argv: lines %q refusal %q", lines, refusal)
	}
}

// The dry run's fit pass takes a paged lookup tier out of the Host row as the
// launch's does, under the contract of the exact server and fit tool. The plan
// without a tier keeps the row as reported (priced alone: the admission would
// re-plan it to the paged tier the contract prefers).
func TestDryRunPreflightExcludesAPagedLookupTier(t *testing.T) {
	const tierMB = 51881
	oracle := fmt.Sprintf(`Vulkan0 16000 1200 400\nHost %d 0 100\n`, 600+tierMB)
	run := func(s *placement.Strategy) (dryRun, alone string, host preflightDevice) {
		t.Helper()
		plan, cache := dryRunPreflightPlan(t, oracle, 10)
		plan.Model.SparseLookupBytes, plan.Model.SparseLookupKind = tierMB<<20, "ngram"
		plan.Strategy = s
		args := plan.ServerArgv
		plan.Backend.Help = reviewedLazyHelp
		dir := filepath.Dir(plan.Backend.Path)
		sums := map[string]string{}
		for _, name := range []string{"llama-server", backends.FitParamsTool} {
			sum, err := fileSHA256Cached(filepath.Join(dir, name))
			if err != nil {
				t.Fatal(err)
			}
			sums[name] = sum
		}
		writeLocalContracts(t, localContractsJSON(t, map[string]any{
			"id": "lab-lazy-test/v1", "server": map[string]string{"llama-server": sums["llama-server"]},
			"fit":   map[string]string{backends.FitParamsTool: sums[backends.FitParamsTool]},
			"kinds": []string{"ngram"}, "platforms": []string{runtime.GOOS}, "flag": placement.SparseLookupLazyFlag,
			"oracle": string(sparseLookupOracleInclusiveV1), "prefer": "paged", "review": "test review",
		}))
		stop := captureStderrForPureEnv(t)
		lines, refusal := dryRunPreflightOnce(plan)
		dryRun = stop()
		if refusal != "" || len(lines) == 0 || !strings.Contains(lines[len(lines)-1], "this argv fits") {
			t.Fatalf("lines %q refusal %q", lines, refusal)
		}
		stop = captureStderrForPureEnv(t)
		out := preflightPlacement(plan.Req, plan.Backend, &configForPreflight{CacheDir: cache, DryRun: true}, plan.Caps, plan.Model, s, args)
		alone = stop()
		for _, d := range out.Evidence.Devices {
			if d.Name == "Host" {
				return dryRun, alone, d
			}
		}
		t.Fatalf("no Host row in %+v", out.Evidence)
		return "", "", preflightDevice{}
	}
	paged := plainPlan()
	paged.SparseLookupPolicy, paged.SparseLookupMB, paged.SparseLookupBytes = placement.SparseLookupPaged, tierMB, tierMB<<20
	const resident = "resident host model is 600 MiB"
	if dryRun, alone, host := run(paged); host.ModelMB != 600 || host.SparseLookupExcludedMB != tierMB || !strings.Contains(dryRun, resident) || !strings.Contains(alone, resident) {
		t.Errorf("paged tier: Host row %+v, stderr %q, %q", host, dryRun, alone)
	}
	if _, stderr, host := run(plainPlan()); host.ModelMB != 600+tierMB || host.SparseLookupExcludedMB != 0 || strings.Contains(stderr, "[sparse]") {
		t.Errorf("no tier: Host row %+v, stderr %q", host, stderr)
	}
}

// Without an oracle, or when it fails, a launch measures with a contained
// model load. The dry run starts no server: it reports the check as not run.
func TestDryRunPreflightNeverStartsTheServer(t *testing.T) {
	for _, oracle := range []string{"", "FAIL"} {
		be := gatedPreflightFixture(t, gatedListing, oracle)
		log := filepath.Join(t.TempDir(), "server-argv.log")
		server := "#!/bin/sh\necho \"$*\" >> '" + log + "'\nexit 1\n"
		if err := os.WriteFile(be.Path, []byte(server), 0o755); err != nil {
			t.Fatal(err)
		}
		be.Tag, be.Dialect, be.Help = "llama", "llama", "--dry-run"
		gatedHostFixture(t, synthInventory(true), true)
		model := &placement.ModelProfile{Path: filepath.Join(t.TempDir(), "m.gguf"), NumLayers: 65}
		plan := &launchPlan{
			Req:        &launchRequest{AllowLiveMemoryProbe: true},
			Config:     &config.Config{CacheDir: t.TempDir()},
			Caps:       &detect.Capabilities{GPUs: []detect.GPU{admissionNVIDIA24()}},
			Model:      model,
			Backend:    be,
			Strategy:   plainPlan(),
			ServerArgv: []string{be.Path, "-m", model.Path},
		}
		lines, refusal := dryRunPreflightOnce(plan)
		if refusal != "" || len(lines) != 1 || !strings.Contains(lines[0], "not run") || !strings.Contains(lines[0], "does not start") {
			t.Fatalf("oracle %q: lines %q refusal %q", oracle, lines, refusal)
		}
		if data, err := os.ReadFile(log); err == nil {
			t.Fatalf("oracle %q: the dry run started the server: %q", oracle, data)
		}
	}
}

// An inventory plan describes other hardware: the check, which prices this
// host's cards, is not run.
func TestDryRunPreflightSkipsAnInventoryPlan(t *testing.T) {
	plan, _ := dryRunPreflightPlan(t, gatedOracleRows, 26000)
	plan.Req.InventoryPath = "inv.json"
	lines, refusal := dryRunPreflightOnce(plan)
	if refusal != "" || len(lines) != 1 || !strings.Contains(lines[0], "--inventory") {
		t.Fatalf("inventory plan: lines %q refusal %q", lines, refusal)
	}
}

// planLaunch into dryRunPreflight for the AMD card of a host with both
// vendors: the check runs on the plan's argv under the plan's device
// environment. A deficit no re-plan covers is a refusal.
func TestDryRunPreflightThroughPlanLaunch(t *testing.T) {
	launchOrderTestEnv(t)
	c := launchOrderCase{goldenPlanCase: goldenPlanCase{name: "amd/dense-small/dry-run-preflight", hw: "mixed3", model: "dense-small"}}
	launchOrderRunCase(t, c, func(t *testing.T) {
		selectorsOn(t)
		t.Setenv("LLAMA_ARG_SPLIT_MODE", "")
		root := fakeMultiVendorSysfs(t)
		saved := amdgpuSysfsRoot
		amdgpuSysfsRoot = root
		t.Cleanup(func() { amdgpuSysfsRoot = saved })
		gatedHostFixture(t, sysfsDisplays(t, root, nil)(), true)
		amd := fakeVulkanDevice{name: "AMD Test GPU (RADV TEST)", driver: "radv", totalMB: synthAMDT, uuid: "amd", priority: 1}
		loader := fakeVulkanLoader{devices: []fakeVulkanDevice{vkCPU, vkNV24, amd, vkNV12}, driverLines: true}
		fakeAdmissionListing(t, loader.output("2", true), nil)

		// run plans the launch, then runs the check with a fit tool that prints
		// modelMB of weights on the card.
		run := func(modelMB int) ([]string, string) {
			t.Helper()
			req, model := planLaunchFixture(t, c.hw, c.model, "--calibrate", "off", "--gpus", "pci:"+synthAMD)
			host, err := planLaunchSilentInventory(req.InventoryPath)
			if err != nil {
				t.Fatal(err)
			}
			host.GPUs = synthTwoNVIDIA().GPUs
			req.InventoryPath = ""
			cache := os.Getenv("LLM_CACHE_DIR")
			bin := filepath.Join(t.TempDir(), "llama-server")
			fit := fmt.Sprintf("#!/bin/sh\nprintf 'Vulkan0 %d 100 300\\nHost 200 0 0\\n'\nexit 0\n\x00%s\x00\n", modelMB, model.ModelArch)
			for path, text := range map[string]string{bin: "x", filepath.Join(filepath.Dir(bin), backends.FitParamsTool): fit} {
				if err := os.WriteFile(path, []byte(text), 0o755); err != nil {
					t.Fatal(err)
				}
			}
			be := goldenPlanBackend(t, "")
			be.Dialect = "vulkan"
			be.Path = bin
			in := goldenPlanInputs(t, c.name, model, be, nil)
			in.Detect = func() (*detect.Capabilities, error) { return host, nil }
			in.HostDisplays = sysfsDisplays(t, root, nil)
			in.ListVulkan = func(string) ([]listedDevice, error) { return loader.defaultListing(), nil }
			in.ListVulkanUnder = func(_, visible string) (string, error) { return loader.output(visible, true), nil }
			planLaunchCollect(&in)
			plan, perr := planLaunch(req, in)
			if perr != nil || plan == nil || plan.Refusal != nil {
				t.Fatalf("plan failed: %+v", perr)
			}
			before, _ := os.ReadDir(cache)
			lines, refusal := dryRunPreflightOnce(plan)
			if after, _ := os.ReadDir(cache); len(after) != len(before) {
				t.Fatalf("the dry run's check wrote to the cache: %d entries before, %d after", len(before), len(after))
			}
			return lines, refusal
		}

		lines, refusal := run(6000)
		if refusal != "" || len(lines) != 1 || !strings.Contains(lines[0], "this argv fits") || !strings.Contains(lines[0], "Vulkan0") {
			t.Fatalf("fitting argv: %q %q", lines, refusal)
		}
		// Weights no re-plan can seat: refused, as by a launch.
		lines, refusal = run(40000)
		if len(lines) != 0 || !strings.Contains(refusal, "a launch would refuse") || !strings.Contains(refusal, "model=40000") {
			t.Fatalf("deficit: %q %q", lines, refusal)
		}
	})
}

// A first launch measures alternatives once its server is up, which a dry run
// cannot: it says so in one line, and is silent where a launch would not.
func TestDryRunSaysWhenALaunchWouldCalibrate(t *testing.T) {
	req, cfg, model, be, caps := calibrateTestSetup(60 * 1024)
	strategy := placement.Strategy{Type: placement.MoEOffload, KVPlacement: "cpu", NCPUMoE: 40}
	plan := &launchPlan{Req: req, Config: cfg, Caps: caps, Model: model, Backend: be, Strategy: &strategy}
	note := calibrationNote(plan, cfg, newLaunchMemoryRecovery())
	if !strings.Contains(note, "a first launch loads this command") || strings.Contains(note, "\n") {
		t.Fatalf("no one-line note where a launch calibrates: %q", note)
	}
	req.Calibrate = calibrateOff
	if note := calibrationNote(plan, cfg, newLaunchMemoryRecovery()); note != "" {
		t.Fatalf("--calibrate off still announces a calibration: %q", note)
	}
}
