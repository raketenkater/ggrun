package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/raketenkater/ggrun/pkg/backends"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
	"github.com/raketenkater/ggrun/pkg/tui"
)

// A synthetic mixed host: one NVIDIA card, two AMD cards of one model with
// different firmware names, and the CPU renderer. Addresses, names and ids
// are illustrative; the AMD names keep only the "(RADV <chip>)" form of the
// RADV driver's device names.
// The vulkaninfo text follows the --summary layout (GPU<n>: then tab-indented
// key = value lines); names, UUIDs, addresses and ids are illustrative.
const (
	mxNV   = "0000:01:00.0"
	mxAMD1 = "0000:03:00.0"
	mxAMD2 = "0000:05:00.0"
	mxNVID = "abcdef01-2345-6789-abcd-ef0123456789"
)

const mxSummary = `==========
VULKANINFO
==========

Vulkan Instance Version: 1.3.275

Devices:
========
GPU0:
	apiVersion         = 1.4.312
	vendorID           = 0x10de
	deviceID           = 0x2203
	deviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
	deviceName         = NVIDIA Test GPU 24G
	driverID           = DRIVER_ID_NVIDIA_PROPRIETARY
	driverName         = NVIDIA
	deviceUUID         = ` + mxNVID + `
GPU1:
	apiVersion         = 1.4.318
	vendorID           = 0x1002
	deviceID           = 0x66a1
	deviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
	deviceName         = AMD Test GPU A (RADV TEST)
	driverID           = DRIVER_ID_MESA_RADV
	driverName         = radv
	deviceUUID         = 00000000-0300-0000-0000-000000000000
GPU2:
	apiVersion         = 1.4.318
	vendorID           = 0x1002
	deviceID           = 0x66a1
	deviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
	deviceName         = AMD Test GPU B (RADV TEST)
	driverID           = DRIVER_ID_MESA_RADV
	driverName         = radv
	deviceUUID         = 00000000-0500-0000-0000-000000000000
GPU3:
	apiVersion         = 1.4.318
	vendorID           = 0x10005
	deviceID           = 0x0000
	deviceType         = PHYSICAL_DEVICE_TYPE_CPU
	deviceName         = llvmpipe (LLVM 20.1.2, 256 bits)
	driverID           = DRIVER_ID_MESA_LLVMPIPE
	driverName         = llvmpipe
	deviceUUID         = 6d657361-3235-2e32-2e38-2d3075627500
`

func mxDisplays() []detect.PCIDisplay {
	return []detect.PCIDisplay{
		{Address: mxAMD1, Vendor: "amd", VendorID: "0x1002", DeviceID: "0x66a1", Driver: "amdgpu", Name: "AMD Test GPU", VRAMTotalMB: 32752, VRAMUsedMB: 10},
		{Address: mxNV, Vendor: "nvidia", VendorID: "0x10de", DeviceID: "0x2203", Driver: "nvidia", Name: "NVIDIA"},
		{Address: mxAMD2, Vendor: "amd", VendorID: "0x1002", DeviceID: "0x66a1", Driver: "amdgpu", Name: "AMD Test GPU", VRAMTotalMB: 32752, VRAMUsedMB: 10},
	}
}

func mxCaps() *detect.Capabilities {
	return &detect.Capabilities{GPUs: []detect.GPU{{Index: 0, Name: "NVIDIA Test GPU 24G", VRAMTotalMB: 24564, VRAMUsedMB: 9, PCIBusID: "00000000:01:00.0"}}}
}

var mxRawName = map[string]string{
	"0": "NVIDIA Test GPU 24G (24810 MiB, 24000 MiB free)",
	"1": "AMD Test GPU A (RADV TEST) (32768 MiB, 32700 MiB free)",
	"2": "AMD Test GPU B (RADV TEST) (32768 MiB, 32700 MiB free)",
}

// mxListUnder answers like llama-server --list-devices under
// GGML_VK_VISIBLE_DEVICES=visible, and records each value.
func mxListUnder(seen *[]string) func(path, visible string) (string, error) {
	return func(path, visible string) (string, error) {
		*seen = append(*seen, visible)
		var b strings.Builder
		b.WriteString("Available devices:\n")
		for k, raw := range strings.Split(visible, ",") {
			fmt.Fprintf(&b, "  Vulkan%d: %s\n", k, mxRawName[raw])
		}
		return b.String(), nil
	}
}

func mxListers(seen *[]string) mixedListers {
	return mixedListers{
		VulkanInfo: func() (string, error) { return mxSummary, nil },
		NvidiaUUIDs: func() (map[string]string, error) {
			return map[string]string{normalizeVulkanUUID("GPU-" + mxNVID): mxNV}, nil
		},
		ListVulkanUnder: mxListUnder(seen),
		Displays:        mxDisplays,
	}
}

func TestParseVulkaninfoSummary(t *testing.T) {
	devs, err := parseVulkaninfoSummary(mxSummary)
	if err != nil || len(devs) != 4 {
		t.Fatalf("devices = %d, err %v", len(devs), err)
	}
	if devs[0].Name != "NVIDIA Test GPU 24G" || devs[0].VendorID != "0x10de" || devs[0].UUID != mxNVID {
		t.Fatalf("GPU0 = %+v", devs[0])
	}
	if devs[2].Raw != 2 || devs[2].Name != "AMD Test GPU B (RADV TEST)" || !isRADV(devs[2]) || devs[2].DeviceID != "0x66a1" {
		t.Fatalf("GPU2 = %+v", devs[2])
	}
	if _, err := parseVulkaninfoSummary("Devices:\n========\nGPU1:\n\tdeviceName = x\n"); err == nil {
		t.Fatal("a listing that starts at GPU1 must be refused")
	}
	if _, err := parseVulkaninfoSummary("no devices here\n"); err == nil {
		t.Fatal("an empty listing must be refused")
	}
}

func TestRADVPCIAddress(t *testing.T) {
	for uuid, want := range map[string]string{
		"00000000-0300-0000-0000-000000000000": "0000:03:00.0",
		"00000000-0500-0000-0000-000000000000": "0000:05:00.0",
		"01000000-0c00-0000-0300-000001000000": "0001:0c:03.1",
	} {
		if got, ok := radvPCIAddress(uuid); !ok || got != want {
			t.Errorf("%s -> %q %v, want %s", uuid, got, ok, want)
		}
	}
	for _, bad := range []string{"00000000-0000-0000-0000-000000000000", "00000000-0001-0000-0000-000000000000", mxNVID[:20], "zz"} {
		if got, ok := radvPCIAddress(bad); ok {
			t.Errorf("%s must have no address, got %s", bad, got)
		}
	}
}

func TestResolveVulkanPCI(t *testing.T) {
	devs, _ := parseVulkaninfoSummary(mxSummary)
	nv := map[string]string{normalizeVulkanUUID("GPU-" + mxNVID): mxNV}
	got := resolveVulkanPCI(devs, mxDisplays(), nv)
	want := []struct{ pci, how string }{{mxNV, "nvml-uuid"}, {mxAMD1, "radv-uuid"}, {mxAMD2, "radv-uuid"}, {"", ""}}
	for i, w := range want {
		if got[i].PCI != w.pci || got[i].How != w.how {
			t.Errorf("raw %d = %s by %q, want %s by %q", i, got[i].PCI, got[i].How, w.pci, w.how)
		}
	}
	// No UUID answer, one NVIDIA card and one NVIDIA device: paired.
	if got := resolveVulkanPCI(devs, mxDisplays(), nil); got[0].PCI != mxNV || got[0].How != "only-nvidia-card" {
		t.Errorf("single NVIDIA card fallback: %+v", got[0])
	}
	// Two NVIDIA cards and no UUID answer: no address.
	two := append(mxDisplays(), detect.PCIDisplay{Address: "0000:66:00.0", Vendor: "nvidia", Driver: "nvidia"})
	if got := resolveVulkanPCI(devs, two, nil); got[0].PCI != "" {
		t.Errorf("two NVIDIA cards without a UUID match must stay unresolved, got %s", got[0].PCI)
	}
	// A RADV address whose card has another device id is not that card.
	other := mxDisplays()
	other[0].DeviceID = "0x7408"
	if got := resolveVulkanPCI(devs, other, nv); got[1].PCI != "" {
		t.Errorf("device id mismatch must stay unresolved, got %s", got[1].PCI)
	}
}

// mxServer is a stand-in for the mode's Vulkan llama-server: a file that
// exists, with the fit tool of the same build beside it (it names the test
// architectures, which is how BackendSupportsArch reads a build).
func mxServer(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	bin := filepath.Join(dir, "llama-server")
	if err := os.WriteFile(bin, []byte("x"), 0o755); err != nil {
		t.Fatal(err)
	}
	tool := "\x00llama\x00testarch\x00testarchb\x00"
	if err := os.WriteFile(filepath.Join(dir, backends.FitParamsTool), []byte(tool), 0o755); err != nil {
		t.Fatal(err)
	}
	return bin
}

func mxReq(t *testing.T, gpus string) *launchRequest {
	t.Helper()
	return &launchRequest{GPUsFlag: gpus, ClaudeReviewerDisabled: true, ServerBin: mxServer(t), ServerBinExplicit: true, MixedVendorVulkan: true}
}

func TestResolveMixedSelectors(t *testing.T) {
	t.Setenv(detect.MixedVendorEnv, "1")
	for flag, wantErr := range map[string]string{
		"pci:0000:77:00.0":                 "no GPU at PCI 0000:77:00.0",
		"pci:" + mxAMD1 + ",pci:" + mxAMD1: "name the same card",
		"pci:" + mxAMD1 + ",amd:0":         "name the same card",
	} {
		_, err := resolveGPUSelectors(mxReq(t, flag), mxCaps(), mxDisplays)
		if err == nil || !strings.Contains(err.Error(), wantErr) {
			t.Errorf("--gpus %q: err %v, want %q", flag, err, wantErr)
		}
	}
	// An NVIDIA card nvidia-smi does not report is refused.
	if _, err := resolveGPUSelectors(mxReq(t, "pci:"+mxNV), &detect.Capabilities{}, mxDisplays); err == nil || !strings.Contains(err.Error(), "not among the GPUs nvidia-smi reports") {
		t.Errorf("undetected NVIDIA: %v", err)
	}
	// The separate reviewer seats by NVIDIA index: refused when asked for by
	// name, turned off (reviews on the main model) when it was only the default.
	rev := mxReq(t, "pci:"+mxNV+",pci:"+mxAMD1)
	rev.ClaudeCode, rev.ClaudeReviewerDisabled, rev.ClaudeReviewerOverride = true, false, "resident"
	if _, err := resolveGPUSelectors(rev, mxCaps(), mxDisplays); err == nil || !strings.Contains(err.Error(), "--claude-reviewer off") || rev.vendorSelection != nil {
		t.Errorf("reviewer: %v", err)
	}
	rev = mxReq(t, "pci:"+mxNV+",pci:"+mxAMD1)
	rev.ClaudeCode, rev.ClaudeReviewerDisabled = true, false
	if note, err := resolveGPUSelectors(rev, mxCaps(), mxDisplays); err != nil || !rev.ClaudeReviewerDisabled || !strings.Contains(note, "reviewer off") {
		t.Errorf("default reviewer: %v %v %q", err, rev.ClaudeReviewerDisabled, note)
	}
	req := mxReq(t, "pci:"+mxAMD1+",pci:"+mxNV)
	if _, err := resolveGPUSelectors(req, mxCaps(), mxDisplays); err != nil {
		t.Fatal(err)
	}
	sel := req.vendorSelection
	if sel == nil || !sel.Mixed || len(sel.Devices) != 2 {
		t.Fatalf("selection = %+v", sel)
	}
	for _, d := range sel.Devices {
		if d.Display.Vendor == "nvidia" && d.Host != 0 || d.Display.Vendor == "amd" && d.Host != -1 {
			t.Errorf("before the backend is known: %s host %d", d.Display.Address, d.Host)
		}
	}
	// One vendor only (no AMD card): the mode refuses and names the switch.
	nvOnly := func() []detect.PCIDisplay { return mxDisplays()[1:2] }
	if _, err := resolveGPUSelectors(mxReq(t, "pci:"+mxNV), mxCaps(), nvOnly); err == nil || !strings.Contains(err.Error(), "--mixed-vendor-vulkan") {
		t.Errorf("single-vendor host: %v", err)
	}
}

func mxApply(t *testing.T, flag string, l mixedListers) (*launchRequest, *backendInfo, *detect.Capabilities, string, error) {
	t.Helper()
	t.Setenv(detect.MixedVendorEnv, "1")
	req := mxReq(t, flag)
	if _, err := resolveGPUSelectors(req, mxCaps(), mxDisplays); err != nil {
		t.Fatal(err)
	}
	be := &backendInfo{Path: req.ServerBin, Tag: "llama", Dialect: "llama"}
	caps, note, err := applyVendorSelection(req, be, mxCaps(), vendorListers{Mixed: l})
	return req, be, caps, note, err
}

func TestMixedQwen2BReviewerSharesSingleAMDCard(t *testing.T) {
	t.Setenv(detect.MixedVendorEnv, "1")
	t.Setenv("GGRUN_CLAUDE_AUTO_REVIEWER", "1")
	req := mxReq(t, "pci:"+mxAMD2)
	req.ClaudeCode, req.ClaudeReviewerDisabled, req.ClaudeReviewerOverride = true, false, claudeReviewerQwen2B
	if _, err := resolveGPUSelectors(req, mxCaps(), mxDisplays); err != nil {
		t.Fatal(err)
	}
	var seen []string
	be := &backendInfo{Path: req.ServerBin}
	caps, _, err := applyVendorSelection(req, be, mxCaps(), vendorListers{Mixed: mxListers(&seen)})
	if err != nil {
		t.Fatal(err)
	}
	sel := req.vendorSelection
	card := sel.Devices[0]
	if req.ClaudeReviewerDisabled || card.Display.Address != mxAMD2 || card.Row != "Vulkan0" || sel.VisValue != "2" || card.Host != 1 {
		t.Fatalf("selection = %+v, reviewer disabled = %v", sel, req.ClaudeReviewerDisabled)
	}
	reserve := claudeReviewerReservation(req, caps, "")
	if reserve == nil || reserve.Name != claudeSmallReviewerCompanionName || reserve.VRAMMB != claudeSmallReviewerReservationVRAMMB ||
		reserve.AllowCPU || len(reserve.GPUPreference) != 1 || reserve.GPUPreference[0] != card.Host {
		t.Fatalf("reviewer reservation = %+v", reserve)
	}
	wrongSeat := []placement.CompanionPlacement{{Name: reserve.Name, GPU: 0}}
	if _, err := startClaudeAutoReviewer(req, nil, caps, wrongSeat); err == nil || !strings.Contains(err.Error(), mxAMD2) {
		t.Fatalf("starting reviewer on the wrong physical GPU returned %v", err)
	}
}

func TestApplyMixedSelectionMilestoneOne(t *testing.T) {
	var seen []string
	req, be, caps, note, err := mxApply(t, "pci:"+mxNV+",pci:"+mxAMD1, mxListers(&seen))
	if err != nil {
		t.Fatal(err)
	}
	sel := req.vendorSelection
	if sel.VisKey != "GGML_VK_VISIBLE_DEVICES" || sel.VisValue != "0,1" || req.GPUsFlag != "0,1" || be.Dialect != "vulkan" {
		t.Fatalf("vis %s=%s gpus %s dialect %s", sel.VisKey, sel.VisValue, req.GPUsFlag, be.Dialect)
	}
	// The only backend listing ran under the selected raw indexes: the other
	// AMD card (raw 2) is never named.
	if len(seen) != 1 || seen[0] != "0,1" {
		t.Fatalf("listings under %v", seen)
	}
	if sel.Devices[0].Row != "Vulkan0" || sel.Devices[0].Display.Address != mxNV || sel.Devices[1].Row != "Vulkan1" || sel.Devices[1].Display.Address != mxAMD1 {
		t.Fatalf("rows %+v", sel.Devices)
	}
	if len(caps.GPUs) != 2 || caps.GPUs[1].Index != 1 || caps.GPUs[1].PCIBusID != mxAMD1 || caps.GPUs[1].Name != "AMD Test GPU A (RADV TEST)" || caps.GPUs[1].VRAMFreeMB() <= 0 {
		t.Fatalf("caps %+v", caps.GPUs)
	}
	if caps.GPUs[0].PCIBusID != "00000000:01:00.0" || caps.GPUs[0].VRAMTotalMB != 24564 {
		t.Fatalf("NVIDIA entry changed: %+v", caps.GPUs[0])
	}
	for _, want := range []string{"Vulkan0 = NVIDIA Test GPU 24G at " + mxNV, "Vulkan1 = AMD Test GPU A (RADV TEST) at " + mxAMD1, "GGML_VK_VISIBLE_DEVICES=0,1"} {
		if !strings.Contains(note, want) {
			t.Errorf("note lacks %q: %s", want, note)
		}
	}
	if strings.Contains(note, mxAMD2) {
		t.Errorf("the unselected card appears in the note: %s", note)
	}
	if key, value := gpuVisibilityEnv(req, backendDialect(be)); key != "GGML_VK_VISIBLE_DEVICES" || value != "0,1" {
		t.Errorf("visibility export %s=%s", key, value)
	}
}

func TestApplyMixedSelectionOrdersByHostIndex(t *testing.T) {
	var seen []string
	// Tokens out of order; AMD cards follow NVIDIA, in PCI order.
	req, _, caps, _, err := mxApply(t, "pci:"+mxAMD2+",pci:"+mxAMD1+",pci:"+mxNV, mxListers(&seen))
	if err != nil {
		t.Fatal(err)
	}
	if req.vendorSelection.VisValue != "0,1,2" || req.GPUsFlag != "0,1,2" || caps.GPUs[1].PCIBusID != mxAMD1 || caps.GPUs[2].PCIBusID != mxAMD2 {
		t.Fatalf("vis %s gpus %s caps %+v", req.vendorSelection.VisValue, req.GPUsFlag, caps.GPUs)
	}
	seen = nil
	req, _, _, _, err = mxApply(t, "pci:"+mxNV+",pci:"+mxAMD2, mxListers(&seen))
	if err != nil || req.vendorSelection.VisValue != "0,2" {
		t.Fatalf("NVIDIA + second card: %v %+v", err, req.vendorSelection)
	}
}

func TestApplyMixedSelectionRefusesDoubt(t *testing.T) {
	var seen []string
	// The backend shows another card at row 1 under the value.
	l := mxListers(&seen)
	l.ListVulkanUnder = func(path, visible string) (string, error) {
		return "  Vulkan0: " + mxRawName["0"] + "\n  Vulkan1: " + mxRawName["2"] + "\n", nil
	}
	if _, _, _, _, err := mxApply(t, "pci:"+mxNV+",pci:"+mxAMD1, l); err == nil || !strings.Contains(err.Error(), "the plan expects") {
		t.Errorf("listing mismatch: %v", err)
	}
	// Two drivers expose the first AMD card.
	l = mxListers(&seen)
	l.VulkanInfo = func() (string, error) {
		return mxSummary + "GPU4:\n\tvendorID = 0x1002\n\tdeviceID = 0x66a1\n\tdeviceName = AMD Test GPU A (RADV TEST)\n\tdriverID = DRIVER_ID_MESA_RADV\n\tdeviceUUID = 00000000-0300-0000-0000-000000000000\n", nil
	}
	if _, _, _, _, err := mxApply(t, "pci:"+mxAMD1, l); err == nil || !strings.Contains(err.Error(), "2 Vulkan devices resolve") {
		t.Errorf("duplicate device: %v", err)
	}
	// vulkaninfo missing.
	l = mxListers(&seen)
	l.VulkanInfo = func() (string, error) {
		return "", fmt.Errorf("vulkaninfo --summary: not found (install vulkan-tools)")
	}
	if _, _, _, _, err := mxApply(t, "pci:"+mxAMD1, l); err == nil || !strings.Contains(err.Error(), "vulkan-tools") {
		t.Errorf("no vulkaninfo: %v", err)
	}
	// No device resolves to the card (an AMDVLK-only host).
	l = mxListers(&seen)
	l.VulkanInfo = func() (string, error) {
		return strings.ReplaceAll(strings.ReplaceAll(mxSummary, "DRIVER_ID_MESA_RADV", "DRIVER_ID_AMD_OPEN_SOURCE"), "= radv", "= AMD open-source driver"), nil
	}
	if _, _, _, _, err := mxApply(t, "pci:"+mxAMD1, l); err == nil || !strings.Contains(err.Error(), "no Vulkan device resolves to "+mxAMD1) {
		t.Errorf("unresolvable card: %v", err)
	}
	// An ik_llama build cannot take the selection.
	t.Setenv(detect.MixedVendorEnv, "1")
	req := mxReq(t, "pci:"+mxAMD1)
	if _, err := resolveGPUSelectors(req, mxCaps(), mxDisplays); err != nil {
		t.Fatal(err)
	}
	if _, _, err := applyVendorSelection(req, &backendInfo{Path: "x", IsIK: true, Dialect: "ik_llama"}, mxCaps(), vendorListers{Mixed: mxListers(&seen)}); err == nil || !strings.Contains(err.Error(), "mainline llama.cpp Vulkan") {
		t.Errorf("ik backend: %v", err)
	}
}

func TestMixedDeviceLinesNamePlannedAddresses(t *testing.T) {
	var seen []string
	req, _, _, _, err := mxApply(t, "pci:"+mxNV+",pci:"+mxAMD1, mxListers(&seen))
	if err != nil {
		t.Fatal(err)
	}
	good := "llama_prepare_model_devices: using device Vulkan0 (NVIDIA Test GPU 24G) (0000:01:00.0) - 24000 MiB free\n" +
		"llama_prepare_model_devices: using device Vulkan1 (AMD Test GPU A (RADV TEST)) (0000:03:00.0) - 32700 MiB free\n"
	if err := checkUsingDevices(req.vendorSelection, good, true); err != nil {
		t.Fatalf("planned lines refused: %v", err)
	}
	bad := strings.Replace(good, "(0000:03:00.0)", "(0000:05:00.0)", 1)
	if err := checkUsingDevices(req.vendorSelection, bad, false); err == nil || !strings.Contains(err.Error(), "0000:05:00.0") {
		t.Fatalf("the other card's line must stop the launch: %v", err)
	}
}

// The TUI hands cmdLaunch its plain launch argv (model, port, ctx, backend
// auto). With the mode in the config that argv gets every card and the
// configured Vulkan server, and a route-arch fork registered for the model's
// architecture is not picked.
func TestMixedTUILaunchSkipsRouteArchBackend(t *testing.T) {
	t.Setenv(detect.MixedVendorEnv, "1")
	t.Setenv("LLM_APP_HOME", t.TempDir())
	vk := mxServer(t)
	t.Setenv("LLAMA_SERVER", vk)
	cuda := writeFakeBackend(t, "fork-cuda-server", "echo llama server help\n")
	if err := backends.Save([]backends.Backend{{Tag: "fork-flash-next", Path: cuda, RouteArch: "testarchb"}}); err != nil {
		t.Fatal(err)
	}
	req, err := parseLaunchArgs(tuiLaunchArgs(&tui.LaunchRequest{ModelPath: "m.gguf", Port: 8080, Backend: "auto"}, nil))
	if err != nil {
		t.Fatal(err)
	}
	if !req.MixedVendorVulkan {
		t.Fatal("GGRUN_MIXED_VENDOR_VULKAN=1 did not turn the mode on")
	}
	if _, err := resolveGPUSelectors(req, mxCaps(), mxDisplays); err != nil {
		t.Fatal(err)
	}
	if req.vendorSelection == nil || !req.vendorSelection.Mixed || req.GPUsFlag != "pci:"+mxNV+",pci:"+mxAMD1+",pci:"+mxAMD2 {
		t.Fatalf("TUI argv not mixed over every card: %q %+v", req.GPUsFlag, req.vendorSelection)
	}
	model := &placement.ModelProfile{ModelArch: "testarchb"}
	be := selectBackendForModel(mxCaps(), req, model)
	if be == nil || be.Path != vk {
		t.Fatalf("picked %+v, want the Vulkan server %s", be, vk)
	}
	saved := mixedArchSupport
	t.Cleanup(func() { mixedArchSupport = saved })
	mixedArchSupport = func(string, string) (bool, bool) { return true, true }
	if err := mixedBackendCheck(req, model, be); err != nil {
		t.Fatal(err)
	}
	// The route-arch fork, had anything picked it, is refused.
	if err := mixedBackendCheck(req, model, &backendInfo{Path: cuda}); err == nil || !strings.Contains(err.Error(), "only through its Vulkan") {
		t.Fatalf("route-arch backend accepted: %v", err)
	}
	// An architecture the Vulkan build lacks is refused by name.
	mixedArchSupport = func(string, string) (bool, bool) { return false, true }
	if err := mixedBackendCheck(req, model, be); err == nil || !strings.Contains(err.Error(), `architecture "testarchb"`) {
		t.Fatalf("missing arch: %v", err)
	}
	// Off: nothing to check.
	if err := mixedBackendCheck(&launchRequest{}, model, &backendInfo{Path: cuda}); err != nil {
		t.Fatal(err)
	}
}

func TestMixedCardDefaults(t *testing.T) {
	t.Setenv(detect.MixedVendorEnv, "1")
	// Default: every NVIDIA card and every AMD card.
	req := mxReq(t, "")
	note, err := resolveGPUSelectors(req, mxCaps(), mxDisplays)
	if err != nil {
		t.Fatal(err)
	}
	if req.GPUsFlag != "pci:"+mxNV+",pci:"+mxAMD1+",pci:"+mxAMD2 || !strings.Contains(note, "--mixed-cards") {
		t.Fatalf("default cards %q (%s)", req.GPUsFlag, note)
	}
	// --mixed-cards with short addresses names the cards.
	req = mxReq(t, "")
	req.MixedCards = "01:00.0,03:00.0,pci:05:00.0"
	if _, err := resolveGPUSelectors(req, mxCaps(), mxDisplays); err != nil {
		t.Fatal(err)
	}
	if req.GPUsFlag != "pci:"+mxNV+",pci:"+mxAMD1+",pci:"+mxAMD2 || len(req.vendorSelection.Devices) != 3 {
		t.Fatalf("--mixed-cards %q", req.GPUsFlag)
	}
	// --gpus wins over a card list from the config; both flags are refused.
	req = mxReq(t, "pci:"+mxAMD2)
	req.MixedCards = mxAMD1
	if _, err := resolveGPUSelectors(req, mxCaps(), mxDisplays); err != nil || req.GPUsFlag != "pci:"+mxAMD2 {
		t.Fatalf("--gpus over MIXED_CARDS: %v %q", err, req.GPUsFlag)
	}
	req = mxReq(t, "pci:"+mxNV)
	req.MixedCards, req.mixedCardsSet = mxAMD1, true
	if _, err := resolveGPUSelectors(req, mxCaps(), mxDisplays); err == nil || !strings.Contains(err.Error(), "once") {
		t.Fatalf("both --gpus and --mixed-cards: %v", err)
	}
	req = mxReq(t, "")
	req.MixedCards = "01:00"
	if _, err := resolveGPUSelectors(req, mxCaps(), mxDisplays); err == nil || !strings.Contains(err.Error(), "not a PCI address") {
		t.Fatalf("bad --mixed-cards: %v", err)
	}
	// The server binary: required, and it must exist.
	req = &launchRequest{ClaudeReviewerDisabled: true, MixedVendorVulkan: true}
	if _, err := resolveGPUSelectors(req, mxCaps(), mxDisplays); err == nil || !strings.Contains(err.Error(), "--server-bin") || !strings.Contains(err.Error(), "LLAMA_SERVER") {
		t.Fatalf("no server: %v", err)
	}
	bin := mxServer(t)
	req = &launchRequest{ClaudeReviewerDisabled: true, MixedVendorVulkan: true, ServerBin: bin}
	if _, err := resolveGPUSelectors(req, mxCaps(), mxDisplays); err != nil || req.ServerBin != bin || !req.ServerBinExplicit {
		t.Fatalf("configured server: %v %q %v", err, req.ServerBin, req.ServerBinExplicit)
	}
	req = &launchRequest{ClaudeReviewerDisabled: true, MixedVendorVulkan: true, ServerBin: bin + ".missing"}
	if _, err := resolveGPUSelectors(req, mxCaps(), mxDisplays); err == nil || !strings.Contains(err.Error(), "is missing") {
		t.Fatalf("missing server: %v", err)
	}
}

func TestMixedPolicyFixedSplit(t *testing.T) {
	var seen []string
	req, _, _, _, err := mxApply(t, "pci:"+mxNV+",pci:"+mxAMD1, mxListers(&seen))
	if err != nil {
		t.Fatal(err)
	}
	req.Calibrate = "auto"
	var lines []string
	applyMixedPolicy(req, func(s string) { lines = append(lines, s) })
	if req.Calibrate != calibrateOff || req.VRAMHeadroomMB != 2*mixedHeadroomPerCardMB || len(lines) != 2 || !strings.Contains(lines[0], "calibration off") {
		t.Fatalf("policy: calibrate %s headroom %d lines %v", req.Calibrate, req.VRAMHeadroomMB, lines)
	}
	if !strings.Contains(lines[1], "mode's default as none was given") {
		t.Fatalf("margin note %q", lines[1])
	}
	// A margin the user set stays, an explicit 0 included, and the note says so.
	for _, given := range []int{1000, 0} {
		req.VRAMHeadroomMB, req.vramHeadroomSet = given, true
		lines = nil
		applyMixedPolicy(req, func(s string) { lines = append(lines, s) })
		if req.VRAMHeadroomMB != given || len(lines) != 1 || !strings.Contains(lines[0], "as given") {
			t.Fatalf("user margin %d: now %d, lines %v", given, req.VRAMHeadroomMB, lines)
		}
	}
	// --vram-headroom 0 on the command line is recorded as given.
	t.Setenv("LLM_APP_HOME", t.TempDir())
	if parsed, err := parseLaunchArgs([]string{"m.gguf", "--vram-headroom", "0"}); err != nil || !parsed.vramHeadroomSet || parsed.VRAMHeadroomMB != 0 {
		t.Fatalf("--vram-headroom 0: %v %+v", err, parsed)
	}
	if parsed, err := parseLaunchArgs([]string{"m.gguf"}); err != nil || parsed.vramHeadroomSet {
		t.Fatalf("no --vram-headroom: %v", err)
	}
	// Not mixed: nothing changes.
	plain := &launchRequest{Calibrate: "auto"}
	applyMixedPolicy(plain, func(string) {})
	if plain.Calibrate != "auto" || plain.VRAMHeadroomMB != 0 {
		t.Fatal("policy applied without a mixed selection")
	}
}

// A card whose firmware has a 16 GiB CPU-visible window is planned like the
// one with a full window: from mem_info_vram_total - used, and the selection
// note says so.
func TestMixedPlannedVRAMIgnoresTheVisibleWindow(t *testing.T) {
	root := t.TempDir()
	devices := filepath.Join(root, "sys", "bus", "pci", "devices")
	for _, c := range []struct{ addr, vis string }{{mxAMD1, "34342961152"}, {mxAMD2, "17179869184"}} {
		dir := filepath.Join(devices, c.addr)
		writeSysfs(t, dir, "class", "0x038000")
		writeSysfs(t, dir, "vendor", "0x1002")
		writeSysfs(t, dir, "device", "0x66a1")
		writeSysfs(t, dir, "mem_info_vram_total", "34342961152")
		writeSysfs(t, dir, "mem_info_vis_vram_total", c.vis)
		writeSysfs(t, dir, "mem_info_vram_used", strconv.Itoa(10<<20))
		if err := os.Symlink(filepath.Join(root, "sys", "bus", "pci", "drivers", "amdgpu"), filepath.Join(dir, "driver")); err != nil {
			t.Fatal(err)
		}
	}
	inv, err := detect.ReadPCIDisplays(root)
	if err != nil || len(inv) != 2 {
		t.Fatalf("%v %+v", err, inv)
	}
	if inv[1].Address != mxAMD2 || inv[1].VisVRAMTotalMB != 16384 || inv[1].VRAMTotalMB != 32752 {
		t.Fatalf("b5 window not read: %+v", inv[1])
	}
	for i, d := range inv {
		dev := vendorDevice{Display: d, Host: 1 + i, TotalMB: 16384}
		free, source := mixedPlannedVRAM(dev, []detect.GPU{vendorDeviceGPU(dev)})
		if free != 32752-10 || !strings.Contains(source, "mem_info_vram_total 32752") {
			t.Errorf("%s: planned %d MiB from %s, want 32742 from sysfs", d.Address, free, source)
		}
		if wantNote := d.Address == mxAMD2; strings.Contains(source, "CPU-visible window 16384 MiB") != wantNote {
			t.Errorf("%s: window note %v in %q", d.Address, wantNote, source)
		}
	}
}

// The dry-run plan of a mixed launch on the synthetic three-card host: one
// NVIDIA card and the AMD card by PCI address, the raw indexes from the
// vulkaninfo fixture, Vulkan rows only, calibration off, Vulkan labels; tensor
// split and a build without its fit tool are refused at plan time.
func TestPlanLaunchMixedSelection(t *testing.T) {
	launchOrderTestEnv(t)
	c := launchOrderCase{goldenPlanCase: goldenPlanCase{name: "mixed/dense-small/mixed-vulkan", hw: "mixed3", model: "dense-small"}}
	launchOrderRunCase(t, c, func(t *testing.T) {
		selectorsOn(t)
		t.Setenv(detect.MixedVendorEnv, "1")
		t.Setenv("LLAMA_ARG_SPLIT_MODE", "")
		root := fakeMultiVendorSysfs(t)
		amd := fakeVulkanDevice{name: "AMD Test GPU (RADV TEST)", driver: "radv", totalMB: synthAMDT, uuid: "amd", priority: 1}
		loader := fakeVulkanLoader{devices: []fakeVulkanDevice{vkCPU, vkNV24, amd, vkNV12}, driverLines: true}
		const nv24, nv12 = "11111111-2222-3333-4444-555555555555", "66666666-7777-8888-9999-000000000000"
		summary := "Devices:\n========\n" +
			"GPU0:\n\tvendorID = 0x10005\n\tdeviceName = " + vkCPU.name + "\n\tdriverID = DRIVER_ID_MESA_LLVMPIPE\n\tdeviceUUID = 6d657361-0000-0000-0000-000000000000\n" +
			"GPU1:\n\tvendorID = 0x10de\n\tdeviceName = " + vkNV24.name + "\n\tdriverID = DRIVER_ID_NVIDIA_PROPRIETARY\n\tdeviceUUID = " + nv24 + "\n" +
			"GPU2:\n\tvendorID = 0x1002\n\tdeviceID = 0x66a1\n\tdeviceName = " + amd.name + "\n\tdriverID = DRIVER_ID_MESA_RADV\n\tdeviceUUID = 00000000-0c00-0000-0000-000000000000\n" +
			"GPU3:\n\tvendorID = 0x10de\n\tdeviceName = " + vkNV12.name + "\n\tdriverID = DRIVER_ID_NVIDIA_PROPRIETARY\n\tdeviceUUID = " + nv12 + "\n"
		saved := mixedArchSupport
		t.Cleanup(func() { mixedArchSupport = saved })
		mixedArchSupport = func(string, string) (bool, bool) { return true, true }
		run := func(bin string, extra ...string) (*launchPlan, *planError, []string) {
			t.Helper()
			args := append([]string{"--mixed-vendor-vulkan", "--server-bin", bin, "--gpus", "pci:" + synthNV0 + ",pci:" + synthAMD}, extra...)
			req, model := planLaunchFixture(t, c.hw, c.model, args...)
			host, err := planLaunchSilentInventory(req.InventoryPath)
			if err != nil {
				t.Fatal(err)
			}
			host.GPUs = synthTwoNVIDIA().GPUs
			req.InventoryPath = ""
			// The fit tool beside the server must load the model's architecture.
			if tool := filepath.Join(filepath.Dir(bin), backends.FitParamsTool); fileExistsForTest(tool) {
				if err := os.WriteFile(tool, []byte("\x00"+model.ModelArch+"\x00"), 0o755); err != nil {
					t.Fatal(err)
				}
			}
			be := goldenPlanBackend(t, "")
			be.Dialect = "llama"
			be.Path = bin // the resolved backend is the mode's own server
			in := goldenPlanInputs(t, c.name, model, be, nil)
			in.Detect = func() (*detect.Capabilities, error) { return host, nil }
			in.HostDisplays = sysfsDisplays(t, root, nil)
			var seen []string
			in.Mixed = mixedListers{
				VulkanInfo: func() (string, error) { return summary, nil },
				NvidiaUUIDs: func() (map[string]string, error) {
					return map[string]string{normalizeVulkanUUID(nv24): synthNV0, normalizeVulkanUUID(nv12): synthNV1}, nil
				},
				ListVulkanUnder: func(_, visible string) (string, error) {
					seen = append(seen, visible)
					return loader.output(visible, true), nil
				},
				Displays: in.HostDisplays,
			}
			in.AMDProfileRoot = ""
			planLaunchCollect(&in)
			plan, perr := planLaunch(req, in)
			return plan, perr, seen
		}
		bin := mxServer(t)
		plan, perr, seen := run(bin)
		if perr != nil || plan == nil || plan.Refusal != nil {
			t.Fatalf("plan failed: %+v", perr)
		}
		req := plan.Req
		argv := strings.Join(plan.ServerArgv, " ")
		if strings.Contains(argv, "CUDA") || strings.Contains(argv, "ROCm") || !strings.Contains(argv, "Vulkan") {
			t.Fatalf("argv %s", argv)
		}
		if plan.EnvPrefix != "GGML_VK_VISIBLE_DEVICES=1,2" || len(seen) != 1 || seen[0] != "1,2" {
			t.Fatalf("env %q listings %v", plan.EnvPrefix, seen)
		}
		if plan.Backend.Dialect != "vulkan" || req.Calibrate != calibrateOff || req.VRAMHeadroomMB != 2*mixedHeadroomPerCardMB {
			t.Fatalf("dialect %s calibrate %s headroom %d", plan.Backend.Dialect, req.Calibrate, req.VRAMHeadroomMB)
		}
		if len(plan.Caps.GPUs) != 3 || plan.Caps.GPUs[2].PCIBusID != synthAMD || req.GPUsFlag != "0,2" {
			t.Fatalf("caps %+v gpus %s", plan.Caps.GPUs, req.GPUsFlag)
		}
		summaryText := strings.Join(optimizationSummaryLinesFor("dry-run", plan.Strategy, true, planDeviceLabeler(req, plan.Backend)), "\n")
		if strings.Contains(summaryText, "CUDA") || (plan.Strategy.ResourceLedger != nil && len(plan.Strategy.ResourceLedger.Devices) > 0 && !strings.Contains(summaryText, "Vulkan")) {
			t.Fatalf("dry-run rows not in the backend's dialect:\n%s", summaryText)
		}
		// Tensor split: refused at plan time.
		if _, perr, _ := run(bin, "-sm", "tensor"); perr == nil || !strings.Contains(perr.Message, "Meta()") {
			t.Fatalf("tensor split: %+v", perr)
		}
		// A build without its fit tool: refused, naming where the tool goes.
		bare := filepath.Join(t.TempDir(), "llama-server")
		if err := os.WriteFile(bare, []byte("x"), 0o755); err != nil {
			t.Fatal(err)
		}
		if _, perr, _ := run(bare); perr == nil || !strings.Contains(perr.Message, backends.FitParamsTool) || !strings.Contains(perr.Message, filepath.Dir(bare)) {
			t.Fatalf("missing fit tool: %+v", perr)
		}
	})
}

func fileExistsForTest(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}

// With several cards the qwen2b reviewer is no longer refused: its seat is
// planned jointly over every selected card, a start needs the seat the plan
// chose, and the running reviewer's card is pinned for later re-plans.
func TestMixedQwen2BReviewerSeatsOnAnySelectedCard(t *testing.T) {
	t.Setenv(detect.MixedVendorEnv, "1")
	t.Setenv("GGRUN_CLAUDE_AUTO_REVIEWER", "1")
	req := mxReq(t, "pci:"+mxNV+",pci:"+mxAMD1+",pci:"+mxAMD2)
	req.ClaudeCode, req.ClaudeReviewerDisabled, req.ClaudeReviewerOverride = true, false, claudeReviewerQwen2B
	if _, err := resolveGPUSelectors(req, mxCaps(), mxDisplays); err != nil {
		t.Fatalf("three cards with qwen2b refused: %v", err)
	}
	var seen []string
	caps, _, err := applyVendorSelection(req, &backendInfo{Path: req.ServerBin}, mxCaps(), vendorListers{Mixed: mxListers(&seen)})
	if err != nil {
		t.Fatal(err)
	}
	if req.ClaudeReviewerDisabled {
		t.Fatal("the reviewer was switched off")
	}
	reserve := claudeReviewerReservation(req, caps, "")
	if reserve == nil || !reserve.Joint || reserve.Name != claudeSmallReviewerCompanionName || reserve.AllowCPU ||
		fmt.Sprint(reserve.GPUPreference) != "[0 1 2]" {
		t.Fatalf("reviewer reservation = %+v", reserve)
	}
	req.ReviewerReservation = reserve
	elsewhere := []placement.CompanionPlacement{{Name: reserve.Name, GPU: 7}}
	if _, err := startClaudeAutoReviewer(req, nil, caps, elsewhere); err == nil || !strings.Contains(err.Error(), "no reserved seat") {
		t.Fatalf("a seat outside the selection returned %v", err)
	}
	// The plan reserved no seat (no card holds it beside the model): the
	// launch goes on with reviews through the main model.
	unseated := *req
	if rt, err := startClaudeAutoReviewer(&unseated, nil, caps, nil); err != nil || rt != nil || !unseated.ClaudeReviewerDisabled || unseated.ReviewerReservation != nil {
		t.Fatalf("no seat in the plan: runtime %v err %v reviewer off %v", rt, err, unseated.ClaudeReviewerDisabled)
	}
	pinMixedReviewerSeat(req, 2)
	if r := req.ReviewerReservation; r.Joint || fmt.Sprint(r.GPUPreference) != "[2]" || r.VRAMMB != reserve.VRAMMB {
		t.Fatalf("pinned reservation = %+v", r)
	}

	// Another reviewer name is still refused in the mixed mode.
	other := mxReq(t, "pci:"+mxAMD1+",pci:"+mxAMD2)
	other.ClaudeCode, other.ClaudeReviewerDisabled, other.ClaudeReviewerOverride = true, false, "qwen"
	if _, err := resolveGPUSelectors(other, mxCaps(), mxDisplays); err == nil || !strings.Contains(err.Error(), "--claude-reviewer qwen2b") {
		t.Fatalf("--claude-reviewer qwen in mixed mode returned %v", err)
	}
}
