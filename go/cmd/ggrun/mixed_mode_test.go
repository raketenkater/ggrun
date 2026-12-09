package main

import (
	"encoding/json"
	"io"
	"os"
	"os/exec"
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

// The switch: a flag, --mixed-cards or the config key (or its environment
// spelling) turns the mode on, --no-mixed-vendor-vulkan wins, nothing turns
// it on by default, and the binary's name plays no part.
func TestMixedModeSwitch(t *testing.T) {
	t.Setenv("LLM_APP_HOME", t.TempDir())
	t.Setenv(detect.MixedVendorEnv, "")
	t.Setenv("LLM_MIXED_VENDOR_VULKAN", "")
	t.Setenv("GGRUN_MIXED_CARDS", "")
	t.Setenv("LLM_MIXED_CARDS", "")
	parse := func(args ...string) *launchRequest {
		t.Helper()
		req, err := parseLaunchArgs(append([]string{"m.gguf"}, args...))
		if err != nil {
			t.Fatalf("parse %v: %v", args, err)
		}
		return req
	}
	if req := parse(); req.MixedVendorVulkan || req.MixedCards != "" {
		t.Fatalf("on by default: %+v", req)
	}
	if req := parse("--mixed-vendor-vulkan"); !req.MixedVendorVulkan || req.mixedCardsSet {
		t.Fatal("--mixed-vendor-vulkan")
	}
	if req := parse("--mixed-cards", "01:00.0,05:00.0"); !req.MixedVendorVulkan || req.MixedCards != "01:00.0,05:00.0" || !req.mixedCardsSet {
		t.Fatalf("--mixed-cards: %+v", req)
	}
	if req := parse("--mixed-cards", "05:00.0", "--no-mixed-vendor-vulkan"); req.MixedVendorVulkan || req.MixedCards != "" {
		t.Fatal("--no-mixed-vendor-vulkan must win")
	}
	// Selector syntax is accepted with the mode, without GGRUN_EXPERIMENTAL_AMD
	// (launch and dry-run accept selectors at all).
	selectorsOn(t)
	t.Setenv("GGRUN_EXPERIMENTAL_AMD", "")
	if _, err := parseLaunchArgs([]string{"m.gguf", "--gpus", "pci:0000:03:00.0"}); err == nil {
		t.Fatal("a selector without the mode or GGRUN_EXPERIMENTAL_AMD was accepted")
	}
	if req := parse("--mixed-vendor-vulkan", "--gpus", "pci:0000:03:00.0"); req.GPUsFlag != "pci:0000:03:00.0" {
		t.Fatalf("selector with the mode: %q", req.GPUsFlag)
	}
	t.Setenv(detect.MixedVendorEnv, "1")
	req := parse()
	if !req.MixedVendorVulkan {
		t.Fatal("GGRUN_MIXED_VENDOR_VULKAN=1 (the config key's environment spelling) did not turn the mode on")
	}
	if req = parse("--no-mixed-vendor-vulkan"); req.MixedVendorVulkan {
		t.Fatal("--no-mixed-vendor-vulkan must win over the environment")
	}
	// Turning it off for one run also clears the inherited switch, so
	// detection and children see the mode off.
	if err := activateMixedMode(req); err != nil || detect.MixedVendorVulkan() || os.Getenv(detect.MixedVendorEnv) != "" {
		t.Fatalf("off: %v %v", err, detect.MixedVendorVulkan())
	}
	if err := activateMixedMode(&launchRequest{MixedVendorVulkan: true}); err != nil || !detect.MixedVendorVulkan() || !detect.ExperimentalAMD() {
		t.Fatalf("on: %v", err)
	}
	// The config file key.
	t.Setenv(detect.MixedVendorEnv, "")
	cfgPath := filepath.Join(t.TempDir(), "config")
	if err := os.WriteFile(cfgPath, []byte("MIXED_VENDOR_VULKAN=true\nMIXED_CARDS=05:00.0\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("LLM_CONFIG", cfgPath)
	if req = parse(); !req.MixedVendorVulkan || req.MixedCards != "05:00.0" || req.mixedCardsSet {
		t.Fatalf("config key: %+v", req)
	}
}

// Without the opt-in a launch is today's: numeric --gpus untouched, selectors
// keep their error, no dialect probe, no PCI order, no policy, no checks.
func TestMixedModeOffByDefault(t *testing.T) {
	t.Setenv(detect.MixedVendorEnv, "")
	t.Setenv("GGRUN_EXPERIMENTAL_AMD", "")
	if detect.MixedVendorVulkan() || detect.ExperimentalAMD() {
		t.Fatal("opt-in must be off by default")
	}
	req := &launchRequest{GPUsFlag: "0", Calibrate: "auto"}
	if note, err := resolveGPUSelectors(req, mxCaps(), mxDisplays); err != nil || note != "" || req.vendorSelection != nil || req.GPUsFlag != "0" {
		t.Fatalf("numeric --gpus changed: %q %v %+v", note, err, req.vendorSelection)
	}
	if _, err := resolveGPUSelectors(&launchRequest{GPUsFlag: "pci:" + mxAMD1}, mxCaps(), mxDisplays); err == nil || !strings.Contains(err.Error(), "GGRUN_EXPERIMENTAL_AMD=1") {
		t.Fatalf("selector without opt-in: %v", err)
	}
	listed := false
	be := &backendInfo{Path: "/x/build-vk/bin/llama-server", Dialect: "llama"}
	if note := refineVulkanDialect(be, func(string) (string, error) { listed = true; return "", nil }); note != "" || listed || be.Dialect != "llama" {
		t.Fatal("dialect probe ran without the opt-in")
	}
	if vulkanPCIOrderApplies(req, &backendInfo{Dialect: "vulkan"}, mxCaps()) {
		t.Fatal("PCI order without the opt-in")
	}
	applyMixedPolicy(req, func(string) { t.Fatal("policy without the mode") })
	if req.Calibrate != "auto" {
		t.Fatal("calibration changed")
	}
	if err := mixedLaunchChecks(req, be, nil, mixedHostChecks{FanService: "x", FanActive: func(string) (bool, error) { return false, nil }}); err != nil {
		t.Fatalf("mode checks without the mode: %v", err)
	}
	if err := mixedBackendCheck(req, nil, nil); err != nil {
		t.Fatal(err)
	}
	if err := mixedDaemonRefusal(&config.Config{}); err != nil {
		t.Fatal(err)
	}
	if planDeviceLabeler(req, &backendInfo{Dialect: "llama"}) != nil {
		t.Fatal("CUDA labels changed")
	}
}

func TestTensorSplitRequested(t *testing.T) {
	for _, c := range []struct {
		args []string
		env  []string
		want bool
	}{
		{[]string{"-sm", "tensor"}, nil, true},
		{[]string{"--split-mode", "TENSOR"}, nil, true},
		{[]string{"--split-mode=tensor"}, nil, true},
		{[]string{"-sm=tensor"}, nil, true},
		{[]string{"-sm", "layer"}, nil, false},
		{nil, []string{"LLAMA_ARG_SPLIT_MODE=tensor"}, true},
		{[]string{"-sm", "layer"}, []string{"LLAMA_ARG_SPLIT_MODE=tensor"}, false},
		{[]string{"-ts", "1,1"}, []string{"LLAMA_ARG_SPLIT_MODE=row"}, false},
		{[]string{"-sm"}, nil, false},
	} {
		if got := tensorSplitRequested(c.args, c.env); got != c.want {
			t.Errorf("%v %v: %v, want %v", c.args, c.env, got, c.want)
		}
	}
}

// Tensor split is one Meta() device with no per-card rows: refused in the
// mode before planning goes further, and on the gated admission path.
func TestMixedTensorSplitRefused(t *testing.T) {
	t.Setenv("LLAMA_ARG_SPLIT_MODE", "")
	req := mxReq(t, "")
	be := &backendInfo{Path: req.ServerBin, Dialect: "vulkan"}
	req.ExtraArgs = []string{"-sm", "tensor"}
	if err := mixedLaunchChecks(req, be, nil, mixedHostChecks{}); err == nil || !strings.Contains(err.Error(), "Meta()") || !strings.Contains(err.Error(), "layer split") {
		t.Fatalf("argv tensor split: %v", err)
	}
	req.ExtraArgs = nil
	t.Setenv("LLAMA_ARG_SPLIT_MODE", "tensor")
	if err := mixedLaunchChecks(req, be, nil, mixedHostChecks{}); err == nil || !strings.Contains(err.Error(), "LLAMA_ARG_SPLIT_MODE") {
		t.Fatalf("environment tensor split: %v", err)
	}
	t.Setenv("LLAMA_ARG_SPLIT_MODE", "")
	if err := mixedLaunchChecks(req, be, nil, mixedHostChecks{}); err != nil {
		t.Fatalf("layer split refused: %v", err)
	}
	// Off: the same argv is not this mode's business.
	if err := mixedTensorSplitCheck(&launchRequest{ExtraArgs: []string{"-sm", "tensor"}}, []string{"-sm", "tensor"}); err != nil {
		t.Fatal(err)
	}
}

// A Vulkan build without the fit tool of the same build cannot be admitted:
// refused, and the message names the tool and where it goes.
func TestMixedMissingFitToolRefused(t *testing.T) {
	dir := t.TempDir()
	bin := filepath.Join(dir, "llama-server")
	if err := os.WriteFile(bin, []byte("x"), 0o755); err != nil {
		t.Fatal(err)
	}
	req := &launchRequest{MixedVendorVulkan: true, ServerBin: bin, ServerBinExplicit: true}
	be := &backendInfo{Path: bin, Dialect: "vulkan"}
	model := &placement.ModelProfile{ModelArch: "testarch"}
	err := mixedFitToolCheck(req, be, model)
	if err == nil || !strings.Contains(err.Error(), backends.FitParamsTool) || !strings.Contains(err.Error(), dir) {
		t.Fatalf("missing fit tool: %v", err)
	}
	if err := mixedLaunchChecks(req, be, model, mixedHostChecks{}); err == nil || !strings.Contains(err.Error(), backends.FitParamsTool) {
		t.Fatalf("launch checks: %v", err)
	}
	// A fit tool that does not load the model's architecture is no fit tool.
	tool := filepath.Join(dir, backends.FitParamsTool)
	if err := os.WriteFile(tool, []byte("\x00llama\x00"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := mixedFitToolCheck(req, be, model); err == nil {
		t.Fatal("a fit tool without the architecture was accepted")
	}
	if err := os.WriteFile(tool, []byte("\x00testarch\x00"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := mixedFitToolCheck(req, be, model); err != nil {
		t.Fatalf("fit tool present: %v", err)
	}
}

// Numeric --gpus on a Vulkan backend (with the opt-in) is found among the
// raw Vulkan devices by PCI address, and GGML_VK_VISIBLE_DEVICES is set to
// the raw index, also when the CPU renderer or an AMD card comes first.
func TestVulkanOrderByPCINumericGPUs(t *testing.T) {
	t.Setenv("GGRUN_EXPERIMENTAL_AMD", "1")
	t.Setenv(detect.MixedVendorEnv, "")
	var seen []string
	l := mxListers(&seen)
	// The NVIDIA card is raw 2 here: llvmpipe and an AMD card come first.
	l.VulkanInfo = func() (string, error) {
		head, rest, _ := strings.Cut(mxSummary, "GPU0:")
		blocks := strings.Split("GPU0:"+rest, "\nGPU")
		for i := 1; i < len(blocks); i++ {
			blocks[i] = "GPU" + blocks[i]
		}
		body := func(b string) string { _, after, _ := strings.Cut(b, ":"); return after }
		order := []int{1, 2, 0, 3}
		out := head
		for k, i := range order {
			out += "GPU" + strconv.Itoa(k) + ":" + strings.TrimSuffix(body(blocks[i]), "\n") + "\n"
		}
		return out, nil
	}
	rawName := map[string]string{"0": mxRawName["1"], "1": mxRawName["2"], "2": mxRawName["0"]}
	l.ListVulkanUnder = func(_, visible string) (string, error) {
		seen = append(seen, visible)
		out := ""
		for k, raw := range strings.Split(visible, ",") {
			out += "  Vulkan" + strconv.Itoa(k) + ": " + rawName[raw] + "\n"
		}
		return out, nil
	}
	req := &launchRequest{GPUsFlag: "0"}
	be := &backendInfo{Path: "/x/build-vk/bin/llama-server", Dialect: "vulkan"}
	if !vulkanPCIOrderApplies(req, be, mxCaps()) {
		t.Fatal("numeric --gpus on Vulkan with the opt-in must take the PCI order")
	}
	key, value, note, err := vulkanOrderByPCI(req, be, mxCaps(), l)
	if err != nil || key != "GGML_VK_VISIBLE_DEVICES" || value != "2" {
		t.Fatalf("%s=%s %v", key, value, err)
	}
	if !strings.Contains(note, "GPU 0 at "+mxNV) || len(seen) != 1 || seen[0] != "2" {
		t.Fatalf("note %q listings %v", note, seen)
	}
	// The listing shows another card under the value: refused (the caller
	// keeps the name-and-memory match).
	l.ListVulkanUnder = func(_, visible string) (string, error) { return "  Vulkan0: " + mxRawName["1"] + "\n", nil }
	if _, _, _, err := vulkanOrderByPCI(req, be, mxCaps(), l); err == nil {
		t.Fatal("mismatched listing accepted")
	}
	// Not for a CUDA build, a selector, or without the opt-in.
	if vulkanPCIOrderApplies(req, &backendInfo{Dialect: "llama"}, mxCaps()) || vulkanPCIOrderApplies(&launchRequest{GPUsFlag: "pci:" + mxNV}, be, mxCaps()) {
		t.Fatal("PCI order applied outside numeric Vulkan --gpus")
	}
}

// A mainline build whose path does not say Vulkan ("build-vk") is the Vulkan
// dialect when its own listing shows only Vulkan devices, so numeric --gpus
// sets GGML_VK_VISIBLE_DEVICES and not CUDA_VISIBLE_DEVICES.
func TestRefineVulkanDialect(t *testing.T) {
	t.Setenv("GGRUN_EXPERIMENTAL_AMD", "1")
	listing := "Available devices:\n  Vulkan0: NVIDIA Test GPU 24G (24810 MiB, 24000 MiB free)\n  Vulkan1: AMD Test GPU B (RADV TEST) (32768 MiB, 32700 MiB free)\n"
	be := &backendInfo{Path: "/x/build-vk/bin/llama-server", Tag: "llama", Identity: "id", Dialect: "llama"}
	if note := refineVulkanDialect(be, func(string) (string, error) { return listing, nil }); note == "" || be.Dialect != "vulkan" || be.Tag != "llama" || be.Identity != "id" {
		t.Fatalf("dialect %s tag %s id %s note %q", be.Dialect, be.Tag, be.Identity, note)
	}
	req := &launchRequest{GPUsFlag: "0"}
	if key, value := gpuVisibilityEnv(req, backendDialect(be)); key != "GGML_VK_VISIBLE_DEVICES" || value != "0" {
		t.Fatalf("visibility %s=%s", key, value)
	}
	// A CUDA build (or one with CUDA and Vulkan) keeps its dialect.
	for _, out := range []string{
		"Available devices:\n  CUDA0: NVIDIA Test GPU 24G (24124 MiB, 23000 MiB free)\n",
		listing + "  CUDA0: NVIDIA Test GPU 24G (24124 MiB, 23000 MiB free)\n",
	} {
		be := &backendInfo{Path: "/x/build/bin/llama-server", Dialect: "llama"}
		if note := refineVulkanDialect(be, func(string) (string, error) { return out, nil }); note != "" || be.Dialect != "llama" {
			t.Fatalf("CUDA build became %s", be.Dialect)
		}
	}
	ik := &backendInfo{Path: "/x/ik/llama-server", Dialect: "llama", IsIK: true}
	if refineVulkanDialect(ik, func(string) (string, error) { return listing, nil }); ik.Dialect != "llama" {
		t.Fatal("ik build changed")
	}
}

// Memory rows are named in the backend's dialect: Vulkan<n> by the
// selection's row, never CUDA<host index>; CUDA builds keep CUDA<n>.
func TestPlanDeviceLabels(t *testing.T) {
	var seen []string
	req, be, _, _, err := mxApply(t, "pci:"+mxNV+",pci:"+mxAMD2, mxListers(&seen))
	if err != nil {
		t.Fatal(err)
	}
	label := planDeviceLabeler(req, be)
	if label == nil || label(0) != "Vulkan0" || label(1) != "Vulkan1" {
		t.Fatal("labels: want Vulkan0 and Vulkan1")
	}
	strategy := &placement.Strategy{Residency: "gpu", ContextSize: 4096, Parallel: 1,
		ResourceLedger: &placement.ResourceLedger{Devices: []placement.DeviceResourceLedger{{GPU: 0, Role: "split-owner"}, {GPU: 1, Role: "split-owner"}}}}
	text := strings.Join(optimizationSummaryLinesFor("dry-run", strategy, true, label), "\n")
	if !strings.Contains(text, "[dry-run] Vulkan0 split-owner") || !strings.Contains(text, "[dry-run] Vulkan1 split-owner") || strings.Contains(text, "CUDA") {
		t.Fatalf("summary:\n%s", text)
	}
	// Numeric --gpus on Vulkan without a selection: the visible index.
	// The ledgers number devices as the backend sees them: with --gpus 1,3 on
	// Vulkan the second card is Vulkan1, whatever its host index.
	numeric := planDeviceLabeler(&launchRequest{GPUsFlag: "1,3"}, &backendInfo{Dialect: "vulkan"})
	if numeric(0) != "Vulkan0" || numeric(1) != "Vulkan1" {
		t.Fatalf("numeric labels %s %s", numeric(0), numeric(1))
	}
	// Mode on, two AMD cards beside a detected NVIDIA card: host indexes 1
	// and 2, backend Vulkan0 and Vulkan1.
	seen = nil
	amdReq, amdBe, _, _, err := mxApply(t, "pci:"+mxAMD1+",pci:"+mxAMD2, mxListers(&seen))
	if err != nil {
		t.Fatal(err)
	}
	if amdReq.GPUsFlag != "1,2" {
		t.Fatalf("host list %s", amdReq.GPUsFlag)
	}
	amdLabel := planDeviceLabeler(amdReq, amdBe)
	text = strings.Join(optimizationSummaryLinesFor("dry-run", strategy, true, amdLabel), "\n")
	if amdLabel(0) != "Vulkan0" || amdLabel(1) != "Vulkan1" || strings.Count(text, "Vulkan0") != 1 || strings.Count(text, "Vulkan1") != 1 {
		t.Fatalf("AMD-only mixed labels %s %s:\n%s", amdLabel(0), amdLabel(1), text)
	}
	if text := strings.Join(optimizationSummaryLines("dry-run", strategy, true), "\n"); !strings.Contains(text, "[dry-run] CUDA1 split-owner") {
		t.Fatalf("CUDA summary changed:\n%s", text)
	}
}

func TestMixedDaemonRefusal(t *testing.T) {
	t.Setenv(detect.MixedVendorEnv, "")
	if err := mixedDaemonRefusal(&config.Config{MixedVendorVulkan: true}); err == nil || !strings.Contains(err.Error(), "MIXED_VENDOR_VULKAN=false") {
		t.Fatalf("config key: %v", err)
	}
	t.Setenv(detect.MixedVendorEnv, "1")
	if err := mixedDaemonRefusal(nil); err == nil {
		t.Fatal("environment switch")
	}
	t.Setenv(detect.MixedVendorEnv, "")
	if err := mixedDaemonRefusal(&config.Config{}); err != nil {
		t.Fatal(err)
	}
}

// Calibration is off in the mode, and a cached calibration decision is then
// not applied either (contract invariant 9).
func TestMixedCalibrationOffSkipsCachedDecision(t *testing.T) {
	var seen []string
	req, be, caps, _, err := mxApply(t, "pci:"+mxNV+",pci:"+mxAMD1, mxListers(&seen))
	if err != nil {
		t.Fatal(err)
	}
	applyMixedPolicy(req, func(string) {})
	strategy := &placement.Strategy{ContextSize: 4096}
	if got := applyCalibrationDecision(req, &config.Config{CacheDir: t.TempDir()}, &placement.ModelProfile{}, be, caps, strategy); got != strategy {
		t.Fatal("a cached decision was applied with calibration off")
	}
}

type mixedFakeCard struct {
	root, pci string
}

func newMixedFakeCard(t *testing.T, root, pci string, usedMiB, capW int) mixedFakeCard {
	t.Helper()
	c := mixedFakeCard{root: root, pci: pci}
	writeSysfs(t, c.dir(), "mem_info_vram_used", strconv.Itoa(usedMiB<<20))
	writeSysfs(t, c.hwmon(), "power1_cap", strconv.Itoa(capW*1000000))
	return c
}

func (c mixedFakeCard) dir() string {
	return filepath.Join(c.root, "sys", "bus", "pci", "devices", c.pci)
}
func (c mixedFakeCard) hwmon() string { return filepath.Join(c.dir(), "hwmon", "hwmon3") }

func TestMixedHostChecks(t *testing.T) {
	root := t.TempDir()
	c := newMixedFakeCard(t, root, mxAMD1, 10, 150)
	waiver := filepath.Join(t.TempDir(), "waiver")
	hold := filepath.Join(t.TempDir(), "HOLD")
	base := func() mixedHostChecks {
		return mixedHostChecks{Root: root, FanService: "case-fans", RequireRAM: true, RAMFix: "sudo bash /opt/offline-pages.sh",
			MaxCapW: 150, BusyMiB: mixedBusyMiB, QueueHold: hold, WaiverFile: waiver,
			FanActive: func(string) (bool, error) { return true, nil },
			MemInfo:   func() (string, error) { return "MemTotal: 1 kB\nHardwareCorrupted:   39932 kB\n", nil },
			BootID:    func() (string, error) { return "boot-1", nil }}
	}
	if err := base().run([]string{c.pci}); err != nil {
		t.Fatalf("all fine refused: %v", err)
	}
	// Every check is off while its key is empty.
	if err := (mixedHostChecks{Root: root, BusyMiB: mixedBusyMiB}).run([]string{c.pci}); err != nil {
		t.Fatalf("no keys: %v", err)
	}
	fans := base()
	fans.FanActive = func(string) (bool, error) { return false, nil }
	ram := base()
	ram.MemInfo = func() (string, error) { return "HardwareCorrupted:       0 kB\n", nil }
	for name, tc := range map[string]struct {
		chk  mixedHostChecks
		want string
	}{
		"fans": {fans, "sudo systemctl start case-fans"},
		"ram":  {ram, "sudo bash /opt/offline-pages.sh"},
	} {
		if err := tc.chk.run([]string{c.pci}); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: %v, want %q", name, err, tc.want)
		}
	}
	if err := os.WriteFile(waiver, []byte("boot=boot-1 owner said leave it\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := ram.run([]string{c.pci}); err != nil {
		t.Errorf("waived boot refused: %v", err)
	}
	writeSysfs(t, c.hwmon(), "power1_cap", "250000000")
	if err := base().run([]string{c.pci}); err == nil || !strings.Contains(err.Error(), "echo 150000000 | sudo tee "+c.hwmon()+"/power1_cap") {
		t.Errorf("cap: %v", err)
	}
	writeSysfs(t, c.hwmon(), "power1_cap", "150000000")
	writeSysfs(t, c.dir(), "mem_info_vram_used", strconv.Itoa(17323<<20))
	if err := base().run([]string{c.pci}); err == nil || !strings.Contains(err.Error(), "17323 MiB in use") || !strings.Contains(err.Error(), "touch "+hold) {
		t.Errorf("busy card: %v", err)
	}
	if err := base().run([]string{"0000:77:00.0"}); err == nil || !strings.Contains(err.Error(), "lspci -s 0000:77:00.0") {
		t.Errorf("missing card: %v", err)
	}
	if err := base().run(nil); err != nil {
		t.Errorf("no AMD card, nothing to check: %v", err)
	}
	// From the config: empty keys, no checks beyond the busy card.
	h := mixedHostChecksFromConfig(&config.Config{MixedFanService: "case-fans", MixedPowerCapW: 150, MixedQueueHoldFile: hold})
	if h.FanService != "case-fans" || h.MaxCapW != 150 || h.QueueHold != hold || h.RequireRAM {
		t.Fatalf("from config: %+v", h)
	}
}

// A dry run while our own mixed server runs plans each card from total minus
// the memory others use, counting what our server holds as free; a record of
// a gone process (or a reused PID) changes nothing.
func TestPlanAroundOwnMixedServer(t *testing.T) {
	dir := t.TempDir()
	rec := mixedServerRecord{PID: 4242, Start: "777", At: "2026-12-09T00:00:00Z", Cards: []mixedHeldCard{{PCI: mxAMD1, HeldMB: 20000}, {PCI: mxNV, HeldMB: 18000}}}
	data, _ := json.Marshal(rec)
	if err := os.WriteFile(filepath.Join(dir, mixedServerRecordName), data, 0o644); err != nil {
		t.Fatal(err)
	}
	if liveMixedServerRecord(dir, func(int) string { return "778" }) != nil || liveMixedServerRecord(dir, func(int) string { return "" }) != nil {
		t.Fatal("a reused PID or a gone process counted as our server")
	}
	live := liveMixedServerRecord(dir, func(pid int) string { return map[int]string{4242: "777"}[pid] })
	if live == nil {
		t.Fatal("live record not read")
	}
	caps := &detect.Capabilities{GPUs: []detect.GPU{
		{Index: 0, PCIBusID: "00000000:01:00.0", VRAMTotalMB: 24564, VRAMUsedMB: 18500},
		{Index: 1, PCIBusID: mxAMD1, VRAMTotalMB: 32752, VRAMUsedMB: 20100},
	}}
	lines := planAroundOwnMixedServer(caps, live)
	if caps.GPUs[0].VRAMUsedMB != 500 || caps.GPUs[1].VRAMUsedMB != 100 || len(lines) != 3 {
		t.Fatalf("used %d %d lines %v", caps.GPUs[0].VRAMUsedMB, caps.GPUs[1].VRAMUsedMB, lines)
	}
	if !strings.Contains(lines[2], "total 32752 - (used 20100 - our server 20000) = 32652 MiB free") || !strings.Contains(lines[0], "pid 4242") {
		t.Fatalf("lines %v", lines)
	}
	if planAroundOwnMixedServer(caps, nil) != nil {
		t.Fatal("no record, no change")
	}
}

// The dry run lists inherited LLAMA_* / GGML_* variables that reach the
// server and the fit tool, leaves out what ggrun sets itself, and hides
// secrets.
func TestInheritedServerEnv(t *testing.T) {
	environ := []string{"PATH=/bin", "LLAMA_ARG_MOE_CACHE_MIB=4096", "GGML_VK_ALLOW_GRAPHICS_QUEUE=0", "LLAMA_ARG_NUMA=numactl",
		"GGML_VK_VISIBLE_DEVICES=0,1", "LLAMA_API_KEY=hunter2", "LLAMA_SERVER=/x/llama-server", "CUDA_VISIBLE_DEVICES=0"}
	got := inheritedServerEnv(environ, []string{"/x/llama-server"}, map[string]bool{"GGML_VK_VISIBLE_DEVICES": true})
	want := []string{"GGML_VK_ALLOW_GRAPHICS_QUEUE=0", "LLAMA_API_KEY=<redacted>", "LLAMA_ARG_MOE_CACHE_MIB=4096", "LLAMA_ARG_NUMA=numactl"}
	if strings.Join(got, " ") != strings.Join(want, " ") {
		t.Fatalf("got %v, want %v", got, want)
	}
}

// D2: without the mode, a dry run with LLAMA_ARG_* / GGML_* variables set
// prints no inherited-environment line and its JSON has no
// inherited_environment key, and a launch prints nothing for them either.
func TestInheritedEnvOnlyInTheMode(t *testing.T) {
	if runtime.GOOS != "linux" {
		t.Skip("the dry-run console fixture is Linux only")
	}
	python, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 not found")
	}
	root := dryRunConsoleFixture(t, python)
	env := []string{"LLAMA_ARG_MOE_CACHE_MIB=4096", "GGML_VK_ALLOW_GRAPHICS_QUEUE=0"}
	args := []string{dryRunConsoleDense, "--server-bin", dryRunConsoleBackend, "--inventory", "inventories/gpu12.json"}
	for _, c := range []dryRunConsoleCase{
		{name: "default/text", args: args, env: env},
		{name: "default/json", args: append(append([]string(nil), args...), "--emit-server-argv-json"), env: env},
	} {
		rec := dryRunConsoleRun(t, c, root)
		if rec.ExitCode != 0 {
			t.Fatalf("%s: exit %d: %s", c.name, rec.ExitCode, rec.Stderr)
		}
		if strings.Contains(rec.Stdout+rec.Stderr, "inherited") || strings.Contains(rec.Stdout+rec.Stderr, "LLAMA_ARG_MOE_CACHE_MIB") {
			t.Fatalf("%s: default dry run shows the inherited environment:\n%s\n%s", c.name, rec.Stdout, rec.Stderr)
		}
	}
	t.Setenv("LLAMA_ARG_MOE_CACHE_MIB", "4096")
	read, write, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	saved := os.Stderr
	os.Stderr = write
	printInheritedServerEnv("launch", &launchRequest{}, &backendInfo{Path: "/x/llama-server"}, []string{"/x/llama-server"})
	printInheritedServerEnv("launch", &launchRequest{MixedVendorVulkan: true}, &backendInfo{Path: "/x/llama-server"}, []string{"/x/llama-server"})
	os.Stderr = saved
	write.Close()
	out, _ := io.ReadAll(read)
	if n := strings.Count(string(out), "LLAMA_ARG_MOE_CACHE_MIB=4096"); n != 1 {
		t.Fatalf("want one line, from the mode's launch only; got %q", out)
	}
}

// The #248 path with the mode off: amd:0,amd:1 beside one detected NVIDIA
// card, so the AMD cards are host indexes 1 and 2 (overlapping the backend's
// 0 and 1), GGML_VK_VISIBLE_DEVICES of their raw indexes, and a model that
// uses one card and leaves the other unused. The dry-run rows name the cards
// Vulkan0 and Vulkan1, once each, as the backend numbers them.
func TestPlanLaunchTwoAMDCardsRowLabels(t *testing.T) {
	launchOrderTestEnv(t)
	c := launchOrderCase{goldenPlanCase: goldenPlanCase{name: "amd2/labels", hw: "mixed3", model: "dense-small"}}
	launchOrderRunCase(t, c, func(t *testing.T) {
		selectorsOn(t)
		t.Setenv(detect.MixedVendorEnv, "")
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
		in.Detect = func() (*detect.Capabilities, error) { return host, nil }
		in.HostDisplays = sysfsDisplays(t, root, nil)
		in.ListVulkan = func(string) ([]listedDevice, error) { return loader.defaultListing(), nil }
		in.ListVulkanUnder = func(_, visible string) (string, error) { return loader.output(visible, true), nil }
		planLaunchCollect(&in)
		plan, planErr := planLaunch(req, in)
		if planErr != nil || plan == nil || plan.Refusal != nil {
			t.Fatalf("plan failed: %+v", planErr)
		}
		if req.MixedVendorVulkan || req.GPUsFlag != "1,2" || !strings.HasPrefix(plan.EnvPrefix, "GGML_VK_VISIBLE_DEVICES=") {
			t.Fatalf("not the #248 selection: mode %v gpus %s env %s", req.MixedVendorVulkan, req.GPUsFlag, plan.EnvPrefix)
		}
		ledger := plan.Strategy.ResourceLedger
		if ledger == nil || len(ledger.Devices) != 2 {
			t.Fatalf("want two ledger rows, got %+v", ledger)
		}
		roles := map[string]bool{}
		for _, d := range ledger.Devices {
			roles[d.Role] = true
		}
		if !roles["unused"] {
			t.Fatalf("want one card unused, roles %v", roles)
		}
		text := strings.Join(optimizationSummaryLinesFor("dry-run", plan.Strategy, true, planDeviceLabeler(req, plan.Backend)), "\n")
		if strings.Count(text, "] Vulkan0 ") != 1 || strings.Count(text, "] Vulkan1 ") != 1 || strings.Contains(text, "CUDA") {
			t.Fatalf("rows must name Vulkan0 and Vulkan1 once each:\n%s", text)
		}
	})
}
