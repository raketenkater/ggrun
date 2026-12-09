package main

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
)

// splitSelection is a three-card mixed selection whose Devices are listed out
// of backend order (the order the selection struct keeps is by address).
func splitSelection() *vendorSelection {
	return &vendorSelection{Mixed: true, Dialect: "vulkan", Devices: []vendorDevice{
		{Row: "Vulkan1", Host: 1, Display: detect.PCIDisplay{Address: "0000:03:00.0", Vendor: "amd"}},
		{Row: "Vulkan0", Host: 0, Display: detect.PCIDisplay{Address: "0000:05:00.0", Vendor: "nvidia"}},
		{Row: "Vulkan2", Host: 2, Display: detect.PCIDisplay{Address: "0000:07:00.0", Vendor: "amd"}},
	}}
}

func splitRequest(f mixedSplitFlags) *launchRequest {
	return &launchRequest{MixedVendorVulkan: true, vendorSelection: splitSelection(), MixedTensorSplit: f.TensorSplit,
		MixedExpertLayers: f.ExpertLayers, MixedSplitMode: f.SplitMode, MixedPlacement: f.Placement}
}

func splitModel() *placement.ModelProfile {
	return &placement.ModelProfile{Path: "/models/m.gguf", NumLayers: 12, IsMoE: true}
}

// plannedSplit is a planner-shaped multi-card strategy.
func plannedSplit() *placement.Strategy {
	return &placement.Strategy{ContextSize: 8192, BatchSize: 2048, UBatchSize: 512, Parallel: 1, KVPlacement: "gpu", KVType: "q8_0",
		TensorSplit: []float64{0.3, 0.7, 0}, SplitMode: "layer", NCPUMoE: 4,
		OTString: `blk\.(4|5)\.` + placement.ExpertTensorPattern + `.*=Vulkan1,exps=CPU`}
}

func argValue(args []string, flag string) string {
	for i, a := range args {
		if a == flag && i+1 < len(args) {
			return args[i+1]
		}
	}
	return ""
}

// Each placement flag reaches the server argv and the argv the memory oracle
// prices (fitPreflightArgs derives it from the server argv), cards in backend
// device order; the planner's strategy is not changed.
func TestMixedSplitFlagsReachServerAndOracleArgv(t *testing.T) {
	req := splitRequest(mixedSplitFlags{TensorSplit: "1,0,0", ExpertLayers: "2-2,5-7,-", SplitMode: "layer"})
	var notes []string
	if err := prepareMixedSplit(req, splitModel(), nil, func(s string) { notes = append(notes, s) }); err != nil {
		t.Fatal(err)
	}
	planned := plannedSplit()
	before := *planned
	server := append([]string{"/b/llama-server"}, mixedArgsStrategy(req, planned).Args("/models/m.gguf", 8080)...)
	wantOT := `blk\.(2)\.` + placement.ExpertTensorPattern + `.*=Vulkan0,blk\.(5|6|7)\.` + placement.ExpertTensorPattern + `.*=Vulkan1,exps=CPU`
	oracle := fitPreflightArgs("/b/llama-fit-params", server)
	for name, args := range map[string][]string{"server": server, "oracle": oracle} {
		if got := argValue(args, "--tensor-split"); got != "1.00,0.00,0.00" {
			t.Errorf("%s -ts %q", name, got)
		}
		if got := argValue(args, "-ot"); got != wantOT {
			t.Errorf("%s -ot %q\nwant %q", name, got, wantOT)
		}
		if got := argValue(args, "--split-mode"); got != "layer" {
			t.Errorf("%s -sm %q", name, got)
		}
		if got := argValue(args, "--n-cpu-moe"); got != "4" {
			t.Errorf("%s keeps the planned --n-cpu-moe: %q", name, got)
		}
	}
	if !reflect.DeepEqual(*planned, before) {
		t.Fatalf("the planner's strategy changed:\n%+v\n%+v", *planned, before)
	}
	if len(notes) != 1 || !strings.Contains(notes[0], "-ts 1,0,0") || !strings.Contains(notes[0], "memory oracle prices") {
		t.Fatalf("notes %q", notes)
	}
	// A re-plan (recovery, other context) keeps the user's split.
	replanned := plannedSplit()
	replanned.ContextSize, replanned.TensorSplit = 4096, []float64{0.5, 0.5, 0}
	again := mixedArgsStrategy(req, replanned).Args("/models/m.gguf", 8080)
	if argValue(again, "--tensor-split") != "1.00,0.00,0.00" || argValue(again, "-ot") != wantOT || argValue(again, "--ctx-size") != "4096" {
		t.Fatalf("re-plan dropped the override: %v", again)
	}
}

// Without the flags (or with the mode off) the argv is the plan's, from the
// same strategy pointer.
func TestMixedSplitOffLeavesTheArgvAlone(t *testing.T) {
	planned := plannedSplit()
	for name, req := range map[string]*launchRequest{
		"mode on, no flags": splitRequest(mixedSplitFlags{}),
		"mode off":          {},
		"nil":               nil,
	} {
		if req != nil {
			if err := prepareMixedSplit(req, splitModel(), nil, func(string) {}); err != nil {
				t.Fatalf("%s: %v", name, err)
			}
			if req.mixedSplit != nil {
				t.Fatalf("%s: override prepared", name)
			}
		}
		if got := mixedArgsStrategy(req, planned); got != planned {
			t.Fatalf("%s: a copy was made", name)
		}
	}
	// --mixed-placement plan alone is the plan.
	req := splitRequest(mixedSplitFlags{Placement: "plan"})
	if err := prepareMixedSplit(req, splitModel(), nil, func(string) {}); err != nil || req.mixedSplit != nil {
		t.Fatalf("plan: %v %+v", err, req.mixedSplit)
	}
}

// Split mode tensor stays refused (its one Meta() device has no per-card
// rows); every other wrong input is refused before anything starts.
func TestMixedSplitRefusals(t *testing.T) {
	for _, c := range []struct {
		f    mixedSplitFlags
		want string
	}{
		{mixedSplitFlags{SplitMode: "tensor"}, "Meta()"},
		{mixedSplitFlags{SplitMode: "row"}, "split buffer type"},
		{mixedSplitFlags{SplitMode: "graph"}, "use layer"},
		{mixedSplitFlags{TensorSplit: "1,0"}, "2 values for 3 cards"},
		{mixedSplitFlags{TensorSplit: "1,x,0"}, "not a non-negative number"},
		{mixedSplitFlags{TensorSplit: "0,0,0"}, "all values are zero"},
		{mixedSplitFlags{ExpertLayers: "0-3,3-5,-"}, "layer 3 is given twice"},
		{mixedSplitFlags{ExpertLayers: "0-3,4-12,-"}, "exceeds the model's 12 layers"},
		{mixedSplitFlags{ExpertLayers: "0-3,-"}, "2 ranges for 3 cards"},
		{mixedSplitFlags{ExpertLayers: "5-3,-,-"}, "not a range"},
		{mixedSplitFlags{Placement: "dense-fast", TensorSplit: "1,0,0"}, "drop --mixed-tensor-split"},
		{mixedSplitFlags{Placement: "fastest"}, "use dense-fast or plan"},
	} {
		req := splitRequest(c.f)
		err := prepareMixedSplit(req, splitModel(), nil, func(string) {})
		if err == nil || !strings.Contains(err.Error(), c.want) || req.mixedSplit != nil {
			t.Errorf("%+v: %v, want %q", c.f, err, c.want)
		}
		if c.f.SplitMode == "tensor" && !errors.Is(err, errTensorSplitUnadmitted) {
			t.Errorf("tensor: not the admission's refusal: %v", err)
		}
	}
	// Rows that are not the backend devices 0..n-1 cannot be indexed by -ts.
	req := splitRequest(mixedSplitFlags{TensorSplit: "1,1,1"})
	req.vendorSelection.Devices[2].Row = "Vulkan4"
	if err := prepareMixedSplit(req, splitModel(), nil, func(string) {}); err == nil || !strings.Contains(err.Error(), "not backend devices") {
		t.Fatalf("gap in rows: %v", err)
	}
}

// The flags are refused without the mode, at parse time.
func TestMixedSplitFlagsNeedTheMode(t *testing.T) {
	t.Setenv("LLM_APP_HOME", t.TempDir())
	t.Setenv("HOME", t.TempDir())
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	t.Setenv(detect.MixedVendorEnv, "")
	t.Setenv("LLM_MIXED_VENDOR_VULKAN", "")
	for _, flag := range []string{"--mixed-tensor-split", "--mixed-expert-layers", "--mixed-split-mode", "--mixed-placement"} {
		if _, err := parseLaunchArgs([]string{"m.gguf", flag, "1"}); !errors.Is(err, errMixedFlagsWithoutMode) {
			t.Errorf("%s without the mode: %v", flag, err)
		}
		if _, err := parseLaunchArgs([]string{"m.gguf", "--mixed-cards", "05:00.0", flag, "1", "--no-mixed-vendor-vulkan"}); !errors.Is(err, errMixedFlagsWithoutMode) {
			t.Errorf("%s with the mode switched off: %v", flag, err)
		}
	}
	req, err := parseLaunchArgs([]string{"m.gguf", "--mixed-vendor-vulkan", "--mixed-tensor-split", "1,0", "--mixed-expert-layers", "0-1,-", "--mixed-split-mode", "layer", "--mixed-placement", "plan"})
	if err != nil {
		t.Fatal(err)
	}
	if got := req.mixedSplitFlags(); got != (mixedSplitFlags{"1,0", "0-1,-", "layer", "plan"}) {
		t.Fatalf("parsed %+v", got)
	}
	if firstPositional([]string{"--mixed-expert-layers", "0-1,-", "m.gguf"}) != "m.gguf" {
		t.Fatal("firstPositional takes the flag's value for the model")
	}
}

// splitFitFixture is a backend directory whose llama-fit-params records its
// argv and prints rows (or fails for "FAIL").
func splitFitFixture(t *testing.T, rows string) (*backendInfo, string) {
	t.Helper()
	be := gatedPreflightFixture(t, gatedListing, gatedOracleRows)
	argvFile := filepath.Join(t.TempDir(), "fit-argv")
	body := "#!/bin/sh\nprintf '%s\\n' \"$@\" > " + argvFile + "\nprintf '" + rows + "'\n"
	if rows == "FAIL" {
		body = "#!/bin/sh\nprintf '%s\\n' \"$@\" > " + argvFile + "\necho 'failed to load model' >&2\nexit 1\n"
	}
	if err := os.WriteFile(filepath.Join(filepath.Dir(be.Path), "llama-fit-params"), []byte(body), 0o755); err != nil {
		t.Fatal(err)
	}
	return be, argvFile
}

// Invariant: an override is admitted only by the memory oracle on the argv it
// produces. The oracle sees the override; a deficit is reported as does-not-
// fit (recovery re-plans, and the override is applied again to every re-plan,
// see above); an oracle failure refuses and never falls back to the contained
// probe.
func TestMixedSplitIsProvenByTheOracle(t *testing.T) {
	fakeAMDGPUSysfs(t, synthAMD, synthAMDT*testMiB, 10*testMiB, "active")
	caps := &detect.Capabilities{GPUs: []detect.GPU{admissionAMD32(0)}}
	model := &placement.ModelProfile{Path: filepath.Join(t.TempDir(), "m.gguf"), NumLayers: 12, IsMoE: true}
	req := &launchRequest{MixedVendorVulkan: true, MixedTensorSplit: "1", MixedExpertLayers: "3-6", MixedSplitMode: "layer",
		vendorSelection: &vendorSelection{Mixed: true, Dialect: "vulkan", Devices: []vendorDevice{{Row: "Vulkan0", Display: detect.PCIDisplay{Address: synthAMD, Vendor: "amd"}}}}}
	if err := prepareMixedSplit(req, model, caps, func(string) {}); err != nil {
		t.Fatal(err)
	}
	s := &placement.Strategy{ContextSize: 32768, BatchSize: 2048, Parallel: 1, KVPlacement: "gpu"}
	for _, c := range []struct {
		name, rows string
		check      func(preflightOutcome) bool
	}{
		{"fits", `Vulkan0 16000 1200 400\nHost 600 0 100\n`, func(o preflightOutcome) bool { return o.Err == nil && !o.DoesNotFit }},
		{"deficit", `Vulkan0 31000 1200 400\nHost 600 0 100\n`, func(o preflightOutcome) bool { return o.Err == nil && o.DoesNotFit && o.Device == 0 }},
		{"oracle fails", "FAIL", func(o preflightOutcome) bool {
			var unknown *admissionUnknownError
			return errors.As(o.Err, &unknown) && strings.Contains(o.Err.Error(), "memory oracle failed") && o.Evidence.Level != memoryEvidenceAllocated
		}},
	} {
		be, argvFile := splitFitFixture(t, c.rows)
		gatedHostFixture(t, synthInventory(true), true)
		server := append([]string{be.Path}, mixedArgsStrategy(req, s).Args(model.Path, 8080)...)
		out := preflightPlacement(req, be, &configForPreflight{CacheDir: t.TempDir()}, caps, model, s, server)
		if !c.check(out) {
			t.Errorf("%s: %+v", c.name, out)
		}
		data, err := os.ReadFile(argvFile)
		if err != nil {
			t.Fatalf("%s: the oracle did not run: %v", c.name, err)
		}
		got := strings.Split(strings.TrimSpace(string(data)), "\n")
		wantOT := fmt.Sprintf(`blk\.(3|4|5|6)\.%s.*=Vulkan0,exps=CPU`, placement.ExpertTensorPattern)
		if argValue(got, "--tensor-split") != "1.00" || argValue(got, "-ot") != wantOT || argValue(got, "--split-mode") != "layer" {
			t.Errorf("%s: the oracle priced another argv: %q", c.name, got)
		}
	}
}

func TestDenseFastPlan(t *testing.T) {
	layers := make([]int, 40)
	for i := range layers {
		layers[i] = 1000
	}
	cards := []splitCard{{"Vulkan0", "nvidia", 20000}, {"Vulkan1", "amd", 30000}, {"Vulkan2", "amd", 30000}}
	in := denseFastInput{Cards: cards, LayerMB: layers, DenseMB: 3000, KVMB: 2000, MarginMB: 2000, FastCompMB: 2000, OtherComp: 500}
	r, err := denseFastPlan(in)
	if err != nil {
		t.Fatal(err)
	}
	// fast room 20000-2000-2000-3000-2000 = 11000 -> 11 layers; others 27500 each share 29: 14 and 15.
	ts, ot, note := denseFastArgs(cards, r)
	if r.Fast != 0 || r.Ranges[0] != [2]int{0, 10} || r.Ranges[1] != [2]int{11, 24} || r.Ranges[2] != [2]int{25, 39} || r.CPU[0] <= r.CPU[1] {
		t.Fatalf("plan %+v (%s)", r, note)
	}
	if fmt.Sprint(ts) != "[1 0 0]" || !strings.HasSuffix(ot, "=Vulkan2,exps=CPU") || note != "placement dense-fast: fast=Vulkan0 experts Vulkan0 0-10 / Vulkan1 11-24 / Vulkan2 25-39 / CPU -" {
		t.Fatalf("args %v %s %q", ts, ot, note)
	}
	// The fast card is the NVIDIA one wherever it is listed.
	swapped := []splitCard{cards[1], cards[0], cards[2]}
	in.Cards = swapped
	if r, _ := denseFastPlan(in); r.Fast != 1 || r.Ranges[1] != [2]int{0, 10} {
		t.Fatalf("fast card not the NVIDIA one: %+v", r)
	}
	// Overflow goes to the CPU after every card is full.
	big := make([]int, 60)
	for i := range big {
		big[i] = 2000
	}
	r, err = denseFastPlan(denseFastInput{Cards: cards[:2], LayerMB: big, Start: 1, DenseMB: 3000, KVMB: 2000, MarginMB: 2000, FastCompMB: 2000, OtherComp: 500})
	if err != nil || r.Ranges[0] != [2]int{1, 5} || r.Ranges[1] != [2]int{6, 18} || r.CPU != [2]int{19, 59} {
		t.Fatalf("overflow %+v %v", r, err)
	}
	if _, err := denseFastPlan(denseFastInput{Cards: []splitCard{{"Vulkan0", "amd", 4000}}, LayerMB: big, DenseMB: 3000, MarginMB: 2000, FastCompMB: 2000}); err == nil || !strings.Contains(err.Error(), "do not fit") {
		t.Fatalf("dense does not fit: %v", err)
	}
}

// dense-fast reaches the argv as -ts 1 on the NVIDIA card plus expert
// ranges. It is a user constraint: when it cannot be built for a plan, or the
// model has no expert layers, the launch refuses instead of serving the
// plan's split.
func TestDenseFastReachesTheArgv(t *testing.T) {
	model := &placement.ModelProfile{NumLayers: 8, IsMoE: true, ExpertBytes: 8 * 1000 << 20, NonExpertBytes: 1000 << 20}
	caps := &detect.Capabilities{GPUs: []detect.GPU{
		{Index: 0, VRAMTotalMB: 12000}, {Index: 1, VRAMTotalMB: 9000}, {Index: 2, VRAMTotalMB: 9000},
	}}
	req := splitRequest(mixedSplitFlags{Placement: "dense-fast"})
	var notes []string
	if err := prepareMixedSplit(req, model, caps, func(s string) { notes = append(notes, s) }); err != nil {
		t.Fatal(err)
	}
	s := plannedSplit()
	s.KVPlacement = "cpu"
	args := mixedArgsStrategy(req, s).Args("/m.gguf", 8080)
	_ = mixedArgsStrategy(req, s) // logged once
	if argValue(args, "--tensor-split") != "1.00,0.00,0.00" || !strings.Contains(argValue(args, "-ot"), "=Vulkan2,exps=CPU") {
		t.Fatalf("argv %v", args)
	}
	if len(notes) != 1 || !strings.HasPrefix(notes[0], "placement dense-fast: fast=Vulkan0") {
		t.Fatalf("notes %q", notes)
	}
	if mixedSplitError(req) != nil {
		t.Fatalf("a dense-fast that fits recorded %v", mixedSplitError(req))
	}
	// No room for the dense part: the refusal is recorded and stays.
	caps.GPUs[0].VRAMTotalMB = 3000
	req = splitRequest(mixedSplitFlags{Placement: "dense-fast"})
	notes = nil
	if err := prepareMixedSplit(req, model, caps, func(s string) { notes = append(notes, s) }); err != nil {
		t.Fatal(err)
	}
	_ = mixedArgsStrategy(req, s).Args("/m.gguf", 8080)
	if err := mixedSplitError(req); err == nil || !strings.Contains(err.Error(), "do not fit") || len(notes) != 0 {
		t.Fatalf("no refusal: %v %q", err, notes)
	}
	// A dense model has no expert layers: refused before anything is planned.
	dense := &placement.ModelProfile{NumLayers: 8}
	req = splitRequest(mixedSplitFlags{Placement: "dense-fast"})
	if err := prepareMixedSplit(req, dense, caps, func(string) {}); err == nil || !strings.Contains(err.Error(), "no expert layers") || req.mixedSplit != nil {
		t.Fatalf("dense model: %v", err)
	}
}

// The gated admission refuses a recorded dense-fast refusal before the oracle
// runs, so no other split is ever admitted in its place.
func TestDenseFastRefusalStopsTheAdmission(t *testing.T) {
	fakeAMDGPUSysfs(t, synthAMD, synthAMDT*testMiB, 10*testMiB, "active")
	caps := &detect.Capabilities{GPUs: []detect.GPU{admissionAMD32(0)}}
	model := &placement.ModelProfile{Path: filepath.Join(t.TempDir(), "m.gguf"), NumLayers: 12, IsMoE: true}
	req := &launchRequest{MixedVendorVulkan: true, MixedPlacement: "dense-fast",
		vendorSelection: &vendorSelection{Mixed: true, Dialect: "vulkan", Devices: []vendorDevice{{Row: "Vulkan0", Display: detect.PCIDisplay{Address: synthAMD, Vendor: "amd"}}}}}
	req.mixedSplit = &mixedSplit{out: func(string) {}, err: errors.New("--mixed-placement dense-fast: placement dense-fast: do not fit")}
	be, argvFile := splitFitFixture(t, `Vulkan0 16000 1200 400\nHost 600 0 100\n`)
	gatedHostFixture(t, synthInventory(true), true)
	s := &placement.Strategy{ContextSize: 32768, BatchSize: 2048, Parallel: 1, KVPlacement: "gpu"}
	out := preflightPlacement(req, be, &configForPreflight{CacheDir: t.TempDir()}, caps, model, s, []string{be.Path, "-m", model.Path})
	var unknown *admissionUnknownError
	if !errors.As(out.Err, &unknown) || !strings.Contains(out.Err.Error(), "dense-fast") {
		t.Fatalf("not refused: %+v", out)
	}
	if _, err := os.Stat(argvFile); err == nil {
		t.Fatal("the oracle ran for a refused dense-fast")
	}
}

// Evidence measured under a placement flag is filed under its own scope:
// without a flag every key is the one it was before, and two different
// overrides never share evidence.
func TestMixedSplitEvidenceScope(t *testing.T) {
	model := splitModel()
	be := &backendInfo{Tag: "vulkan", Identity: "build-1"}
	plain := splitRequest(mixedSplitFlags{})
	if got := requestWorkloadProfile(plain, model); got != "" {
		t.Fatalf("no flag changed the workload scope: %q", got)
	}
	plainTag := scopedProbeBackendTag(plain, model, be)
	if plainTag != "vulkan@build-1" {
		t.Fatalf("no flag changed the probe tag: %q", plainTag)
	}
	a := splitRequest(mixedSplitFlags{TensorSplit: "1,0,0"})
	b := splitRequest(mixedSplitFlags{TensorSplit: "0,1,0"})
	sa, sb := requestWorkloadProfile(a, model), requestWorkloadProfile(b, model)
	if !strings.HasPrefix(sa, "mixed-split-") || sa == sb || strings.Contains(sa, "parallel") {
		t.Fatalf("scopes %q %q", sa, sb)
	}
	if scopedProbeBackendTag(a, model, be) == plainTag || scopedProbeBackendTag(a, model, be) == scopedProbeBackendTag(b, model, be) {
		t.Fatal("the probe tag does not follow the override")
	}
	if requestedLaunchPolicyIdentity(a, model) == requestedLaunchPolicyIdentity(plain, model) {
		t.Fatal("the launch policy identity does not follow the override")
	}
	// A Claude profile keeps its prefix (the optimizer reads it) and gains the scope.
	c := splitRequest(mixedSplitFlags{TensorSplit: "1,0,0"})
	c.BatchSizeSet = true
	c.BatchSize = 2048
	if got := requestWorkloadProfile(c, model); !strings.HasPrefix(got, "claude-explicit-batch-v4:") || !strings.HasSuffix(got, "+"+sa) {
		t.Fatalf("claude scope %q", got)
	}
}

// The probe commands build the plan's argv without the override, so they
// refuse the flags instead of measuring another argv under the override's
// evidence scope.
func TestMixedSplitFlagsOnlyInLaunch(t *testing.T) {
	if err := mixedSplitFlagsOnlyInLaunch(splitRequest(mixedSplitFlags{}), "memory-probe"); err != nil {
		t.Fatalf("no flag refused: %v", err)
	}
	for _, f := range []mixedSplitFlags{{TensorSplit: "1,0,0"}, {ExpertLayers: "0-1,-,-"}, {SplitMode: "layer"}, {Placement: "dense-fast"}} {
		if err := mixedSplitFlagsOnlyInLaunch(splitRequest(f), "kv-probe"); err == nil || !strings.Contains(err.Error(), "ggrun kv-probe does not take") {
			t.Errorf("%+v: %v", f, err)
		}
	}
}
