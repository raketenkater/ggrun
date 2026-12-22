package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"

	"github.com/raketenkater/ggrun/pkg/backends"
	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
)

// dryRunPreflightPlan is a dry run's plan of one AMD card on the gated path:
// the fit tool prints oracle, sysfs reports usedMB in use, and the plan
// counts heldMB of it as our own server's (planAroundOwnMixedServer).
func dryRunPreflightPlan(t *testing.T, oracle string, usedMB int, heldMB int) (*launchPlan, string) {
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
	if heldMB > 0 {
		plan.OwnServerHeldMB = map[string]int{synthAMD: heldMB}
	}
	return plan, cache
}

// The dry run runs the launch's memory preflight on its own argv. Where the
// oracle's rows do not fit the card it prints the per-device arithmetic: a
// refusal (cmdDryRun exits 1) for an argv the --mixed-* flags pin, a report
// for a planner-owned argv, which a launch re-plans. Where they fit it says
// so. It writes no evidence: a dry run changes nothing a later plan reads.
func TestDryRunPreflightRefusesWhatTheLaunchPreflightRefuses(t *testing.T) {
	plan, cache := dryRunPreflightPlan(t, gatedOracleRows, 26000, 0)
	lines, refusal := dryRunPreflight(plan)
	if refusal != "" || len(lines) != 1 || !strings.Contains(lines[0], "does not fit") || !strings.Contains(lines[0], "re-plans") ||
		!strings.Contains(lines[0], "model=16000 context=1200 compute=400") {
		t.Fatalf("a planner-owned argv the oracle shows short: lines %q refusal %q", lines, refusal)
	}
	plan.Req.mixedSplit = &mixedSplit{}
	lines, refusal = dryRunPreflight(plan)
	if refusal == "" || len(lines) != 0 || !strings.Contains(refusal, "does not fit as printed") || !strings.Contains(refusal, "Vulkan0") ||
		!strings.Contains(refusal, "model=16000 context=1200 compute=400") {
		t.Fatalf("a pinned argv the oracle shows short was not refused: lines %q refusal %q", lines, refusal)
	}
	if entries, _ := os.ReadDir(cache); len(entries) != 0 {
		t.Fatalf("the dry run wrote %d cache entries", len(entries))
	}

	plan, _ = dryRunPreflightPlan(t, gatedOracleRows, 10, 0)
	lines, refusal = dryRunPreflight(plan)
	if refusal != "" || len(lines) != 1 || !strings.Contains(lines[0], "this argv fits") {
		t.Fatalf("a fitting argv: lines %q refusal %q", lines, refusal)
	}
}

// The plan counts our own running server's memory as free; the preflight's
// live readings get the same credit, so the dry run does not refuse an argv
// only because our own server still holds the card.
func TestDryRunPreflightCountsOwnServerAsFree(t *testing.T) {
	plan, _ := dryRunPreflightPlan(t, gatedOracleRows, 26000, 26000)
	lines, refusal := dryRunPreflight(plan)
	if refusal != "" || len(lines) != 1 || !strings.Contains(lines[0], "this argv fits") {
		t.Fatalf("own server's memory was not counted as free: lines %q refusal %q", lines, refusal)
	}
}

// The dry run's fit pass takes a paged lookup tier out of the Host row as the
// launch's does, under the contract of the exact server and fit tool. The plan
// without a tier keeps the row as reported.
func TestDryRunPreflightExcludesAPagedLookupTier(t *testing.T) {
	const tierMB = 51881
	oracle := fmt.Sprintf(`Vulkan0 16000 1200 400\nHost %d 0 100\n`, 600+tierMB)
	run := func(s *placement.Strategy) (string, preflightDevice) {
		t.Helper()
		plan, cache := dryRunPreflightPlan(t, oracle, 10, 0)
		plan.Model.SparseLookupBytes, plan.Model.SparseLookupKind = tierMB<<20, "ngram"
		plan.Strategy = s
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
		lines, refusal := dryRunPreflight(plan)
		stderr := stop()
		if refusal != "" || len(lines) != 1 || !strings.Contains(lines[0], "this argv fits") {
			t.Fatalf("lines %q refusal %q", lines, refusal)
		}
		out := preflightPlacement(plan.Req, plan.Backend, &configForPreflight{CacheDir: cache, DryRun: true}, plan.Caps, plan.Model, plan.Strategy, plan.ServerArgv)
		for _, d := range out.Evidence.Devices {
			if d.Name == "Host" {
				return stderr, d
			}
		}
		t.Fatalf("no Host row in %+v", out.Evidence)
		return "", preflightDevice{}
	}
	paged := plainPlan()
	paged.SparseLookupPolicy, paged.SparseLookupMB, paged.SparseLookupBytes = placement.SparseLookupPaged, tierMB, tierMB<<20
	if stderr, host := run(paged); host.ModelMB != 600 || host.SparseLookupExcludedMB != tierMB || !strings.Contains(stderr, "resident host model is 600 MiB") {
		t.Errorf("paged tier: Host row %+v, stderr %q", host, stderr)
	}
	if stderr, host := run(plainPlan()); host.ModelMB != 600+tierMB || host.SparseLookupExcludedMB != 0 || strings.Contains(stderr, "[sparse]") {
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
		lines, refusal := dryRunPreflight(plan)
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
	plan, _ := dryRunPreflightPlan(t, gatedOracleRows, 26000, 0)
	plan.Req.InventoryPath = "inv.json"
	lines, refusal := dryRunPreflight(plan)
	if refusal != "" || len(lines) != 1 || !strings.Contains(lines[0], "--inventory") {
		t.Fatalf("inventory plan: lines %q refusal %q", lines, refusal)
	}
}

// planLaunch into dryRunPreflight on the mixed-vendor fixture (an NVIDIA and
// an AMD card in one Vulkan server): the check runs on the plan's argv under
// the plan's device environment and sees the free memory the plan saw,
// including our own running server's, counted free only while that server
// still runs. A deficit on a planner-owned argv is reported (a launch
// re-plans); on an argv the --mixed-* flags pin it is a refusal.
func TestDryRunPreflightThroughPlanLaunch(t *testing.T) {
	launchOrderTestEnv(t)
	c := launchOrderCase{goldenPlanCase: goldenPlanCase{name: "mixed/dense-small/dry-run-preflight", hw: "mixed3", model: "dense-small"}}
	launchOrderRunCase(t, c, func(t *testing.T) {
		selectorsOn(t)
		t.Setenv(detect.MixedVendorEnv, "1")
		t.Setenv("LLAMA_ARG_SPLIT_MODE", "")
		root := fakeMultiVendorSysfs(t)
		amdDir := filepath.Join(root, "sys", "bus", "pci", "devices", synthAMD)
		saved := amdgpuSysfsRoot
		amdgpuSysfsRoot = root
		t.Cleanup(func() { amdgpuSysfsRoot = saved })
		gatedHostFixture(t, sysfsDisplays(t, root, nil)(), true)
		amd := fakeVulkanDevice{name: "AMD Test GPU (RADV TEST)", driver: "radv", totalMB: synthAMDT, uuid: "amd", priority: 1}
		loader := fakeVulkanLoader{devices: []fakeVulkanDevice{vkCPU, vkNV24, amd, vkNV12}, driverLines: true}
		const nv24, nv12 = "11111111-2222-3333-4444-555555555555", "66666666-7777-8888-9999-000000000000"
		summary := "Devices:\n========\n" +
			"GPU0:\n\tvendorID = 0x10005\n\tdeviceName = " + vkCPU.name + "\n\tdriverID = DRIVER_ID_MESA_LLVMPIPE\n\tdeviceUUID = 6d657361-0000-0000-0000-000000000000\n" +
			"GPU1:\n\tvendorID = 0x10de\n\tdeviceName = " + vkNV24.name + "\n\tdriverID = DRIVER_ID_NVIDIA_PROPRIETARY\n\tdeviceUUID = " + nv24 + "\n" +
			"GPU2:\n\tvendorID = 0x1002\n\tdeviceID = 0x66a1\n\tdeviceName = " + amd.name + "\n\tdriverID = DRIVER_ID_MESA_RADV\n\tdeviceUUID = 00000000-0c00-0000-0000-000000000000\n" +
			"GPU3:\n\tvendorID = 0x10de\n\tdeviceName = " + vkNV12.name + "\n\tdriverID = DRIVER_ID_NVIDIA_PROPRIETARY\n\tdeviceUUID = " + nv12 + "\n"
		savedArch := mixedArchSupport
		t.Cleanup(func() { mixedArchSupport = savedArch })
		mixedArchSupport = func(string, string) (bool, bool) { return true, true }
		fakeAdmissionListing(t, loader.output("1,2", true), nil)

		// run plans with the AMD card holding usedMB (heldMB of it by our own
		// server, whose record is live when live), then runs the check with a
		// fit tool that prints amdModelMB of weights on the AMD card.
		run := func(usedMB, heldMB int, live bool, amdModelMB int, extra ...string) ([]string, string, *launchPlan) {
			t.Helper()
			writeSysfs(t, amdDir, "mem_info_vram_used", strconv.FormatInt(int64(usedMB)*testMiB, 10))
			bin := mxServer(t)
			args := append([]string{"--mixed-vendor-vulkan", "--server-bin", bin, "--gpus", "pci:" + synthNV0 + ",pci:" + synthAMD}, extra...)
			req, model := planLaunchFixture(t, c.hw, c.model, args...)
			host, err := planLaunchSilentInventory(req.InventoryPath)
			if err != nil {
				t.Fatal(err)
			}
			host.GPUs = synthTwoNVIDIA().GPUs
			req.InventoryPath = ""
			cache := os.Getenv("LLM_CACHE_DIR")
			if heldMB > 0 {
				rec := mixedServerRecord{PID: 4242, Start: "777", At: "2026-12-09T00:00:00Z", Cards: []mixedHeldCard{{PCI: synthAMD, HeldMB: heldMB}}}
				data, _ := json.Marshal(rec)
				if err := os.WriteFile(filepath.Join(cache, mixedServerRecordName), data, 0o644); err != nil {
					t.Fatal(err)
				}
			}
			// Rows for the devices the oracle's argv selects.
			amdRow := fmt.Sprintf("Vulkan1 %d 100 300\\n", amdModelMB)
			const nvRow = "Vulkan0 3000 100 200\\n"
			fit := "#!/bin/sh\ncase \" $* \" in\n" +
				"*' --device Vulkan1 '*) printf '" + amdRow + "Host 200 0 0\\n' ;;\n" +
				"*' --device Vulkan0 '*) printf '" + nvRow + "Host 200 0 0\\n' ;;\n" +
				"*) printf '" + nvRow + amdRow + "Host 200 0 0\\n' ;; esac\nexit 0\n\x00" + model.ModelArch + "\x00\n"
			if err := os.WriteFile(filepath.Join(filepath.Dir(bin), backends.FitParamsTool), []byte(fit), 0o755); err != nil {
				t.Fatal(err)
			}
			be := goldenPlanBackend(t, "")
			be.Dialect = "llama"
			be.Path = bin
			in := goldenPlanInputs(t, c.name, model, be, nil)
			in.Detect = func() (*detect.Capabilities, error) { return host, nil }
			in.HostDisplays = sysfsDisplays(t, root, nil)
			in.Mixed = mixedListers{
				VulkanInfo: func() (string, error) { return summary, nil },
				NvidiaUUIDs: func() (map[string]string, error) {
					return map[string]string{normalizeVulkanUUID(nv24): synthNV0, normalizeVulkanUUID(nv12): synthNV1}, nil
				},
				ListVulkanUnder: func(_, visible string) (string, error) { return loader.output(visible, true), nil },
				Displays:        in.HostDisplays,
			}
			in.ProcStartTime = func(pid int) string {
				if live && pid == 4242 {
					return "777"
				}
				return ""
			}
			planLaunchCollect(&in)
			plan, perr := planLaunch(req, in)
			if perr != nil || plan == nil || plan.Refusal != nil {
				t.Fatalf("plan failed: %+v", perr)
			}
			before, _ := os.ReadDir(cache)
			lines, refusal := dryRunPreflight(plan)
			if after, _ := os.ReadDir(cache); len(after) != len(before) {
				t.Fatalf("the dry run's check wrote to the cache: %d entries before, %d after", len(before), len(after))
			}
			return lines, refusal, plan
		}

		lines, refusal, _ := run(synthAMDUsed, 0, false, 6000)
		if refusal != "" || len(lines) != 1 || !strings.Contains(lines[0], "this argv fits") || !strings.Contains(lines[0], "Vulkan1") {
			t.Fatalf("fitting argv: %q %q", lines, refusal)
		}
		// A planner-owned argv short on the AMD card: reported, exit 0.
		lines, refusal, _ = run(synthAMDUsed, 0, false, 40000)
		if refusal != "" || len(lines) != 1 || !strings.Contains(lines[0], "does not fit") || !strings.Contains(lines[0], "re-plans") {
			t.Fatalf("planner-owned deficit: %q %q", lines, refusal)
		}
		// Pinned by --mixed-tensor-split: the same deficit is a refusal.
		lines, refusal, _ = run(synthAMDUsed, 0, false, 40000, "--mixed-tensor-split", "1,1")
		if refusal == "" || !strings.Contains(refusal, "does not fit as printed") || !strings.Contains(refusal, "model=40000") {
			t.Fatalf("pinned deficit: %q %q", lines, refusal)
		}
		// Our own live server holds 29000 MiB of the AMD card: counted free.
		lines, refusal, plan := run(30000, 29000, true, 6000)
		if refusal != "" || len(lines) != 1 || !strings.Contains(lines[0], "this argv fits") || plan.OwnServerHeldMB[synthAMD] != 29000 {
			t.Fatalf("own live server: %q %q held %v", lines, refusal, plan.OwnServerHeldMB)
		}
		// The same record of a server that has exited credits nothing: the
		// plan leaves the busy AMD card, and so does the check.
		lines, refusal, plan = run(30000, 29000, false, 6000)
		if refusal != "" || plan.OwnServerHeldMB != nil || len(lines) != 1 || !strings.Contains(lines[0], "this argv fits (Vulkan0") ||
			strings.Contains(lines[0], "Vulkan1") {
			t.Fatalf("stale record: %q %q held %v", lines, refusal, plan.OwnServerHeldMB)
		}
	})
}
