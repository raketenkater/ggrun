package main

import (
	"strings"
	"testing"
	"time"

	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
)

func vulkanLabel(gpu int) string { return "Vulkan" + string(rune('0'+gpu)) }

// verdictStrategy is a three-card plan whose known parts fit and whose compute
// buffers are unmeasured on every card, shaped like a mixed-mode Vulkan plan.
func verdictStrategy() *placement.Strategy {
	return &placement.Strategy{
		Residency: placement.ResidencyTight, ContextSize: 262144, BatchSize: 2048, UBatchSize: 2048, Parallel: 1,
		KVPlacement: "gpu", KVType: "q5_1",
		OptimizationBoundary: &placement.OptimizationBoundary{CandidateCount: 18, UnmeasuredCount: 18,
			MinBatch: 2048, MaxBatch: 8192, MinUBatch: 2048, MaxUBatch: 2048, MinParallel: 1, MaxParallel: 8},
		ResourceLedger: &placement.ResourceLedger{
			Evidence: "incomplete-compute-evidence", NeedsAdmission: true, MissingComputeGPUs: []int{0, 1, 2},
			Devices: []placement.DeviceResourceLedger{
				{GPU: 0, Role: "layers", FreeMB: 22395, ModelMB: 8548, ContextMB: 830, GraphMB: 1024, SlackMB: 11993, Active: true},
				{GPU: 1, Role: "main/layers", FreeMB: 30508, ModelMB: 17996, ContextMB: 1475, GraphMB: 1024, SlackMB: 10013, Active: true},
				{GPU: 2, Role: "experts", FreeMB: 30508, ModelMB: 26400, GraphMB: 1024, SlackMB: 3084, Active: true},
			},
			Host: placement.HostResourceLedger{FreeMB: 178556, RequiredMB: 57700, SlackMB: 120856},
		},
	}
}

// D16: "0 feasible" counted candidates that only lack compute evidence as if
// they did not fit. The count line names them as needing memory admission.
func TestDryRunCountLineNamesCandidatesThatNeedAdmission(t *testing.T) {
	lines := optimizationSummaryLinesFor("dry-run", verdictStrategy(), false, vulkanLabel)
	text := strings.Join(lines, "\n")
	if !strings.Contains(text, "calculated 18 candidates (0 feasible, 18 need memory admission, 0 exact)") {
		t.Fatalf("count line does not separate unmeasured candidates from infeasible ones:\n%s", text)
	}
}

// D16: the dry run states its verdict, and the verdict says what decides.
func TestDryRunVerdictLine(t *testing.T) {
	s := verdictStrategy()
	got := dryRunVerdictLine(s, vulkanLabel, false)
	for _, want := range []string{"not refused by the plan", "compute buffers unmeasured on Vulkan0, Vulkan1, Vulkan2",
		"memory admission decides at launch", "Vulkan2", "3084 MiB"} {
		if !strings.Contains(got, want) {
			t.Fatalf("needs-admission verdict %q lacks %q", got, want)
		}
	}

	// A fully priced plan that fits names its tightest device.
	s.ResourceLedger.NeedsAdmission, s.ResourceLedger.Fits, s.ResourceLedger.MissingComputeGPUs = false, true, nil
	got = dryRunVerdictLine(s, vulkanLabel, false)
	if !strings.Contains(got, "fits on the estimate") || !strings.Contains(got, "tightest Vulkan2") || !strings.Contains(got, "3084 MiB") {
		t.Fatalf("fit verdict: %q", got)
	}
	s.ResourceLedger.Exact = true
	if got = dryRunVerdictLine(s, vulkanLabel, false); !strings.Contains(got, "fits on measured allocations") {
		t.Fatalf("exact fit verdict: %q", got)
	}

	// The DSV4 shape: the estimate is short on one card. A deficit re-plans at
	// launch; the estimate only advises, so this is not a refusal.
	s.ResourceLedger.Exact, s.ResourceLedger.Fits = false, false
	s.ResourceLedger.Devices[1] = placement.DeviceResourceLedger{GPU: 1, Role: "experts", FreeMB: 30694, ModelMB: 31906, GraphMB: 1024,
		RequiredMB: 32930, SlackMB: -2236, Active: true}
	got = dryRunVerdictLine(s, vulkanLabel, false)
	for _, want := range []string{"not refused by the plan", "Vulkan1", "2236 MiB short", "free 30694", "need 32930", "re-plan"} {
		if !strings.Contains(got, want) {
			t.Fatalf("short-estimate verdict %q lacks %q", got, want)
		}
	}

	// With a --mixed-* split override the rows are the planner's split, not
	// the argv's, so no device is named from them.
	got = dryRunVerdictLine(verdictStrategy(), vulkanLabel, true)
	if !strings.Contains(got, "planner's own split") || strings.Contains(got, "Vulkan2") {
		t.Fatalf("override verdict: %q", got)
	}
	// A card the plan leaves unused is never the tightest.
	idle := verdictStrategy()
	idle.ResourceLedger.Devices = append(idle.ResourceLedger.Devices,
		placement.DeviceResourceLedger{GPU: 3, Role: "unused", FreeMB: 1100, GraphMB: 1024, SlackMB: 76, Active: true})
	if got = dryRunVerdictLine(idle, vulkanLabel, false); strings.Contains(got, "Vulkan3") {
		t.Fatalf("an unused card was named: %q", got)
	}
	if dryRunVerdictLine(&placement.Strategy{}, vulkanLabel, false) != "" {
		t.Fatal("a plan without a ledger has no verdict")
	}
}

// D16 regression guard: an estimate that leaves one card short (the DSV4
// shape: -2236 MiB on one card, the others positive) is not a refusal. A
// deficit at launch re-plans, so the dry run keeps exit 0 and says so; only
// the dense-offload KV overflow (documented) refuses on the estimate. The
// synthetic plan fixtures never produce a short ledger (the planner packs
// within it), so the guard sits on the two values cmdDryRun exits on.
func TestDryRunShortEstimateIsNotARefusal(t *testing.T) {
	s := verdictStrategy()
	s.Type = placement.MoEOffload
	s.ResourceLedger.NeedsAdmission, s.ResourceLedger.MissingComputeGPUs = false, nil
	s.ResourceLedger.Devices = []placement.DeviceResourceLedger{
		{GPU: 0, Role: "main/layers", FreeMB: 30694, ModelMB: 24318, ContextMB: 1707, GraphMB: 1024, RequiredMB: 27049, SlackMB: 3645, Active: true},
		{GPU: 1, Role: "experts", FreeMB: 30694, ModelMB: 31906, GraphMB: 1024, RequiredMB: 32930, SlackMB: -2236, Active: true},
	}
	if refusal := planFitRefusal(s); refusal != nil {
		t.Fatalf("a short estimate on a MoE plan refused the dry run: %s", refusal.Message)
	}
	if got := dryRunVerdictLine(s, vulkanLabel, false); !strings.Contains(got, "Vulkan1 2236 MiB short") || !strings.Contains(got, "re-plan") {
		t.Fatalf("verdict %q", got)
	}
	// The documented estimate refusal stays: a dense CPU-offload plan whose
	// GPU KV does not fit exits non-zero and names the device and numbers.
	s.Type = placement.DenseCPUOffload
	s.ResourceLedger.Devices[1].ContextMB = 900
	refusal := planFitRefusal(s)
	if refusal == nil || refusal.Code == 0 || !strings.Contains(refusal.Message, "CUDA1 KV 900 MiB, slack -2236 MiB") {
		t.Fatalf("dense-offload KV overflow: %+v", refusal)
	}
}

// The gated check reads nothing and refuses nothing for a CUDA backend: a
// host without the fit tool plans exactly as before, opt-in or not.
func TestDryRunCUDAPlanIgnoresTheFitTool(t *testing.T) {
	for _, optIn := range []string{"", "1"} {
		launchOrderTestEnv(t)
		c := launchOrderCase{goldenPlanCase: goldenPlanCase{name: "cuda/no-fit-tool/" + optIn, hw: "gpu12", model: "dense-small"}}
		launchOrderRunCase(t, c, func(t *testing.T) {
			t.Setenv("GGRUN_EXPERIMENTAL_AMD", optIn)
			req, m := planLaunchFixture(t, c.hw, c.model)
			host, err := planLaunchSilentInventory(req.InventoryPath)
			if err != nil {
				t.Fatal(err)
			}
			req.InventoryPath = "" // a host plan: the gated check is not skipped as for an inventory
			in := goldenPlanInputs(t, c.name, m, goldenPlanBackend(t, ""), nil)
			in.Detect = func() (*detect.Capabilities, error) { return host, nil }
			in.HostDisplays = func() []detect.PCIDisplay {
				return []detect.PCIDisplay{{Address: "0000:01:00.0", Vendor: "nvidia", Driver: "nvidia"}}
			}
			asked := false
			in.FitTool = func(string, string) string { asked = true; return "" }
			planLaunchCollect(&in)
			plan, planErr := planLaunch(req, in)
			if planErr != nil || plan == nil || plan.Refusal != nil {
				t.Fatalf("CUDA plan refused without a fit tool: %+v", planErr)
			}
			if asked {
				t.Fatal("a CUDA plan looked for the fit tool")
			}
		})
	}
}

// D16: a gated (non-CUDA) launch refuses an argv before its memory oracle
// runs when the backend has no fit tool or asks for tensor split. The dry
// run of the same plan refuses it too, with a non-zero exit.
func TestDryRunRefusesWhatGatedAdmissionRefusesBeforeTheOracle(t *testing.T) {
	plan := func(t *testing.T, fitTool bool, env string) (*launchPlan, *planError) {
		t.Helper()
		launchOrderTestEnv(t)
		c := launchOrderCase{goldenPlanCase: goldenPlanCase{name: "amd2/gated", hw: "mixed3", model: "dense-small"}}
		var plan *launchPlan
		var planErr *planError
		launchOrderRunCase(t, c, func(t *testing.T) {
			selectorsOn(t)
			t.Setenv(detect.MixedVendorEnv, "")
			t.Setenv("LLAMA_ARG_SPLIT_MODE", env)
			root := fakeMI50Sysfs(t, 2, true, 0, 0)
			loader := mi50Loader(2, true)
			req, m := planLaunchFixture(t, c.hw, c.model, "--gpus", "amd:0,amd:1")
			host, err := planLaunchSilentInventory(req.InventoryPath)
			if err != nil {
				t.Fatal(err)
			}
			req.InventoryPath = ""
			host.GPUs = synthTwoNVIDIA().GPUs[:1]
			be := goldenPlanBackend(t, "")
			be.Dialect = "vulkan"
			in := goldenPlanInputs(t, c.name, m, be, nil)
			if !fitTool {
				in.FitTool = func(string, string) string { return "" }
			}
			in.Detect = func() (*detect.Capabilities, error) { return host, nil }
			in.HostDisplays = sysfsDisplays(t, root, nil)
			in.ListVulkan = func(string) ([]listedDevice, error) { return loader.defaultListing(), nil }
			in.ListVulkanUnder = func(_, visible string) (string, error) { return loader.output(visible, true), nil }
			planLaunchCollect(&in)
			plan, planErr = planLaunch(req, in)
		})
		return plan, planErr
	}
	t.Run("no fit tool", func(t *testing.T) {
		_, planErr := plan(t, false, "")
		if planErr == nil || planErr.Code == 0 || !strings.Contains(planErr.Message, "llama-fit-params") ||
			!strings.Contains(planErr.Message, "cannot be proven") {
			t.Fatalf("dry run did not refuse a gated plan without the fit tool: %+v", planErr)
		}
	})
	t.Run("tensor split", func(t *testing.T) {
		_, planErr := plan(t, true, "tensor")
		if planErr == nil || planErr.Code == 0 || !strings.Contains(planErr.Message, "Meta()") {
			t.Fatalf("dry run did not refuse a gated tensor-split plan: %+v", planErr)
		}
	})
	t.Run("admitted path plans", func(t *testing.T) {
		p, planErr := plan(t, true, "")
		if planErr != nil || p == nil || p.Refusal != nil {
			t.Fatalf("a gated plan with its fit tool must plan: %+v", planErr)
		}
	})
}

// D17: a re-plan inside the admission loop changes the argv after the launch
// printed its first plan. Before the load the launch prints the final
// placement and the final argv; the plan that was replaced is not what runs.
func TestAdmissionReplanPrintsFinalPlacementAndArgv(t *testing.T) {
	req, model, strategy, be, caps, args, loads := warmupFixture(t, "59984", "never")
	cacheDir := t.TempDir()
	recovery := newLaunchMemoryRecovery()
	recovery.plannerDisproved = true // keep the proven fit; only the staged raise re-plans
	stop := captureStdout(t)
	p, _, gotArgs, err := startLaunchWithCUDAOOMRecoveryState(req, &config.Config{CacheDir: cacheDir}, model, strategy, be, caps, args, 30*time.Second, recovery)
	out := stop()
	if err != nil {
		t.Fatalf("launch failed: %v\n%s", err, out)
	}
	defer p.Stop()
	if formatCommand(gotArgs) == formatCommand(args) {
		t.Fatalf("fixture did not re-plan (served the first argv); output:\n%s", out)
	}
	loaded := loadedArgvs(t, loads)
	if len(loaded) != 1 || !strings.Contains(loaded[0], "-ub 512") {
		t.Fatalf("loads = %q, want the raised plan once", loaded)
	}
	final := "[launch] " + displayCommand(gotArgs)
	idx := strings.Index(out, final)
	if idx < 0 {
		t.Fatalf("final argv not printed before the load:\n%s", out)
	}
	placementIdx := strings.Index(out, "[launch] re-planned before the load; final placement:")
	if placementIdx < 0 || placementIdx > idx || !strings.Contains(out[placementIdx:idx], "ubatch 512") {
		t.Fatalf("final placement line missing or not before the argv:\n%s", out)
	}
	if strings.Count(out, final) != 1 {
		t.Fatalf("final argv printed %d times:\n%s", strings.Count(out, final), out)
	}
}

// D17: no re-plan, nothing re-printed: the caller already showed this argv.
func TestAdmissionWithoutReplanDoesNotReprintTheArgv(t *testing.T) {
	req, model, strategy, be, caps, args, _ := warmupFixture(t, "59985", "never")
	req.UBatchSize, req.UBatchSizeSet = 64, true // explicit: no raise
	cacheDir := t.TempDir()
	recovery := newLaunchMemoryRecovery()
	recovery.plannerDisproved = true
	stop := captureStdout(t)
	p, _, gotArgs, err := startLaunchWithCUDAOOMRecoveryState(req, &config.Config{CacheDir: cacheDir}, model, strategy, be, caps, args, 30*time.Second, recovery)
	out := stop()
	if err != nil {
		t.Fatalf("launch failed: %v\n%s", err, out)
	}
	defer p.Stop()
	if formatCommand(gotArgs) != formatCommand(args) {
		t.Fatalf("fixture re-planned: %v", gotArgs)
	}
	if strings.Contains(out, "final placement") || strings.Contains(out, "[launch] "+displayCommand(gotArgs)) {
		t.Fatalf("an unchanged argv was printed again:\n%s", out)
	}
}
