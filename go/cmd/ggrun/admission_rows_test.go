package main

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strconv"
	"strings"
	"testing"

	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/devicelist"
	"github.com/raketenkater/ggrun/pkg/placement"
)

// A synthetic multi-vendor host: two NVIDIA cards, one AMD card and a BMC
// display in the OS inventory, at made-up PCI addresses with round sizes.
const (
	synthNV0  = "0000:0a:00.0"
	synthNV1  = "0000:0b:00.0"
	synthAMD  = "0000:0c:00.0"
	testMiB   = int64(1) << 20
	synthAMDT = 32768 // MiB
)

func synthInventory(withAMD bool) []detect.PCIDisplay {
	inv := []detect.PCIDisplay{
		{Address: "0000:01:00.0", Vendor: "0x1a03", Driver: "ast"},
		{Address: synthNV0, Vendor: "nvidia", Driver: "nvidia"},
		{Address: synthNV1, Vendor: "nvidia", Driver: "nvidia"},
	}
	if withAMD {
		inv = append(inv, detect.PCIDisplay{Address: synthAMD, Vendor: "amd", Driver: "amdgpu"})
	}
	return inv
}

func admissionNVIDIA24() detect.GPU {
	return detect.GPU{Index: 0, Name: "NVIDIA Test GPU 24G", VRAMTotalMB: 24576, VRAMUsedMB: 3000, PCIBusID: "00000000:0A:00.0"}
}

func admissionAMD32(index int) detect.GPU {
	return detect.GPU{Index: index, Name: "AMD Test GPU 32G (RADV)", VRAMTotalMB: synthAMDT, PCIBusID: synthAMD}
}

func synthTwoNVIDIA() *detect.Capabilities {
	b := admissionNVIDIA24()
	b.Index, b.Name, b.VRAMTotalMB, b.PCIBusID = 1, "NVIDIA Test GPU 12G", 12288, "00000000:0B:00.0"
	return &detect.Capabilities{GPUs: []detect.GPU{admissionNVIDIA24(), b}}
}

func vulkanTestBackend() *backendInfo {
	return &backendInfo{Path: "/x/llama-server-vulkan", Tag: "vulkan", Dialect: "vulkan"}
}

// gatedHostFixture sets the opt-in and serves inventory to the launch; the
// result counts the inventory reads.
func gatedHostFixture(t *testing.T, inventory []detect.PCIDisplay, optIn bool) *int {
	t.Helper()
	if runtime.GOOS != "linux" {
		t.Skip("the opt-in is Linux only")
	}
	reads := 0
	saved := hostPCIDisplays
	hostPCIDisplays = func() []detect.PCIDisplay { reads++; return inventory }
	t.Cleanup(func() { hostPCIDisplays = saved })
	value := ""
	if optIn {
		value = "1"
	}
	t.Setenv("GGRUN_EXPERIMENTAL_AMD", value)
	return &reads
}

// fakeAMDGPUSysfs writes amdgpu's memory files for pci under a fixture root.
func fakeAMDGPUSysfs(t *testing.T, pci string, totalBytes, usedBytes int64, status string) {
	t.Helper()
	root := t.TempDir()
	dir := filepath.Join(root, "sys", "bus", "pci", "devices", pci)
	if err := os.MkdirAll(filepath.Join(dir, "power"), 0o755); err != nil {
		t.Fatal(err)
	}
	for name, value := range map[string]string{
		"mem_info_vram_total":  strconv.FormatInt(totalBytes, 10),
		"mem_info_vram_used":   strconv.FormatInt(usedBytes, 10),
		"power/runtime_status": status,
	} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(value+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	saved := amdgpuSysfsRoot
	amdgpuSysfsRoot = root
	t.Cleanup(func() { amdgpuSysfsRoot = saved })
}

func fakeAdmissionListing(t *testing.T, out string, err error) *int {
	t.Helper()
	calls := 0
	saved := admissionListing
	admissionListing = func(string) (string, error) { calls++; return out, err }
	t.Cleanup(func() { admissionListing = saved })
	return &calls
}

func amdListing(freeMB int) string {
	return fmt.Sprintf("  Vulkan0: AMD Test GPU 32G (RADV) (%d MiB, %d MiB free)\n", synthAMDT, freeMB)
}

// The gate: opt-in, Linux, a non-CUDA dialect, an inventory with GPUs of two
// vendors. The inventory is read only after the opt-in and the dialect.
func TestNonCUDAAdmissionGate(t *testing.T) {
	if runtime.GOOS != "linux" {
		t.Skip("the opt-in is Linux only")
	}
	nvidiaOnly := synthInventory(false)
	mixed := synthInventory(true)
	vfio := append(synthInventory(false), detect.PCIDisplay{Address: synthAMD, Vendor: "amd", Driver: "vfio-pci"})
	amdOnly := []detect.PCIDisplay{{Address: "0000:01:00.0", Vendor: "0x1a03", Driver: "ast"}, {Address: synthAMD, Vendor: "amd", Driver: "amdgpu"}}
	workaround := &detect.Capabilities{GPUs: []detect.GPU{{Index: 0, Name: "AMD Test GPU 32G (RADV)", VRAMTotalMB: synthAMDT}}}
	cuda := &backendInfo{Path: "/x/llama-server", Tag: "llama", Dialect: "llama"}
	for _, c := range []struct {
		name  string
		optIn bool
		be    *backendInfo
		caps  *detect.Capabilities
		inv   []detect.PCIDisplay
		want  bool
		reads int
	}{
		{"opt-in off", false, vulkanTestBackend(), synthTwoNVIDIA(), mixed, false, 0},
		{"NVIDIA-only host, Vulkan", true, vulkanTestBackend(), synthTwoNVIDIA(), nvidiaOnly, false, 1},
		{"CUDA backend beside AMD", true, cuda, synthTwoNVIDIA(), mixed, false, 0},
		{"Vulkan on NVIDIA beside AMD", true, vulkanTestBackend(), synthTwoNVIDIA(), mixed, true, 1},
		{"vulkaninfo-only AMD card beside NVIDIA", true, vulkanTestBackend(), workaround, mixed, true, 1},
		{"other vendor bound to vfio-pci", true, vulkanTestBackend(), synthTwoNVIDIA(), vfio, false, 1},
		{"AMD-only host with a BMC display", true, vulkanTestBackend(), workaround, amdOnly, false, 1},
		{"no GPU in caps", true, vulkanTestBackend(), &detect.Capabilities{}, mixed, false, 0},
	} {
		value := ""
		if c.optIn {
			value = "1"
		}
		t.Setenv("GGRUN_EXPERIMENTAL_AMD", value)
		reads := 0
		before := devicelist.StartedListings()
		got := nonCUDAAdmissionApplies(c.be, c.caps, func() []detect.PCIDisplay { reads++; return c.inv })
		if got != c.want || reads != c.reads || devicelist.StartedListings() != before {
			t.Errorf("%s: applies=%v reads=%d listings=%d, want %v reads=%d listings=0",
				c.name, got, reads, devicelist.StartedListings()-before, c.want, c.reads)
		}
	}
}

// The launch-path switches built on the gate: the staged-prefill raise and
// the MoE post-launch system probes run off the gate and not on it.
func TestGatedLaunchSkipsCUDAOnlyLaunchSteps(t *testing.T) {
	caps := synthTwoNVIDIA()
	for _, c := range []struct {
		optIn bool
		inv   []detect.PCIDisplay
		be    *backendInfo
		apply bool
	}{
		{false, synthInventory(true), vulkanTestBackend(), true},
		{true, synthInventory(false), vulkanTestBackend(), true},
		{true, synthInventory(true), &backendInfo{Path: "/x/llama-server", Dialect: "llama"}, true},
		{true, synthInventory(true), vulkanTestBackend(), false},
	} {
		gatedHostFixture(t, c.inv, c.optIn)
		if got := stagedPrefillRaiseApplies(c.be, caps); got != c.apply {
			t.Errorf("opt-in %v, dialect %s: staged raise applies=%v, want %v", c.optIn, c.be.Dialect, got, c.apply)
		}
		if got := postLaunchSystemProbesApply(c.be, caps); got != c.apply {
			t.Errorf("opt-in %v, dialect %s: post-launch probes apply=%v, want %v", c.optIn, c.be.Dialect, got, c.apply)
		}
	}
}

// A gated refusal for want of proof keeps a reused verified config; every
// other launch failure still retires it.
func TestVerifiedConfigKeptAfterAGatedRefusal(t *testing.T) {
	refusal := fmt.Errorf("memory preflight failed closed: %w", admissionUnknown(errors.New("free memory of Vulkan0 is unknown")))
	if verifiedConfigStaleAfter(nil) || verifiedConfigStaleAfter(refusal) {
		t.Fatal("no failure, or a gated refusal for want of proof, must keep the verified config")
	}
	if !verifiedConfigStaleAfter(errors.New("memory preflight did not converge")) {
		t.Fatal("an ordinary launch failure must retire the verified config")
	}
}

// Each row maps to its view GPU; free memory is the minimum of the ok
// readers. The listing reports the AMD card's whole heap as free while sysfs
// shows another process holding most of it: the listing figure is not used.
func TestAdmissionRowsMapRowsAndReadEachVendor(t *testing.T) {
	fakeAdmissionListing(t, "Available devices:\n"+
		"  Vulkan0: NVIDIA Test GPU 24G (24800 MiB, 20000 MiB free)\n"+
		"  Vulkan1: AMD Test GPU 32G (RADV) (32768 MiB, 32768 MiB free)\n", nil)
	// One byte past 26,000 MiB used: free rounds down to 6,767.
	fakeAMDGPUSysfs(t, synthAMD, synthAMDT*testMiB, 26000*testMiB+1, "active")
	caps := &detect.Capabilities{GPUs: []detect.GPU{admissionNVIDIA24(), admissionAMD32(1)}}
	rows, err := buildAdmissionRows(vulkanTestBackend(), caps, synthInventory(true), false, nil)
	if err != nil {
		t.Fatal(err)
	}
	if v, ok := rows.index("Vulkan1"); !ok || v != 1 {
		t.Fatalf("Vulkan1 -> %d %v, want GPU 1", v, ok)
	}
	for _, name := range []string{"Vulkan2", "CUDA0", "Host"} {
		if _, ok := rows.index(name); ok {
			t.Fatalf("%s resolved to a device", name)
		}
	}
	nv, _ := rows.device("Vulkan0")
	if !nv.FreeOK || nv.FreeMB != 20000 || nv.Vendor != "nvidia" || !reflect.DeepEqual(nv.Sources, []string{"nvml=21576", "listing=20000"}) {
		t.Fatalf("NVIDIA row: %+v", nv)
	}
	amd, _ := rows.device("Vulkan1")
	if !amd.FreeOK || amd.FreeMB != 6767 || amd.PCI != synthAMD || !reflect.DeepEqual(amd.Sources, []string{"sysfs=6767"}) {
		t.Fatalf("AMD row: %+v", amd)
	}
	if !strings.Contains(strings.Join(amd.Reasons, ";"), "whole heap as free") {
		t.Fatalf("the listing's total-as-free figure was not set aside: %q", amd.Reasons)
	}
	if got := rows.freeMB(caps.GPUs[1]); got != 6767 {
		t.Fatalf("admission free for GPU 1 = %d", got)
	}
	if !strings.Contains(rows.summary(), "Vulkan1 = GPU 1 (AMD Test GPU 32G (RADV), "+synthAMD+"): free 6767 MiB") {
		t.Fatalf("summary %q", rows.summary())
	}
	over := rows.overheadByGPU(t.TempDir(), caps.GPUs)
	if over[0] != placement.UnmeasuredCUDAOverheadMB || over[1] != placement.UnmeasuredCUDAOverheadMB {
		t.Fatalf("gated overhead %v", over)
	}
}

// A listing that does not show exactly the plan's GPUs in view order leaves
// the order unverified, and the attempt is refused with a next step.
func TestAdmissionRowsRefuseAnUnverifiedOrder(t *testing.T) {
	two := &detect.Capabilities{GPUs: []detect.GPU{admissionNVIDIA24(), admissionAMD32(1)}}
	nvLine := "  Vulkan0: NVIDIA Test GPU 24G (24800 MiB, 20000 MiB free)\n"
	amdLine := "  Vulkan1: AMD Test GPU 32G (RADV) (32768 MiB, 30000 MiB free)\n"
	for _, c := range []struct {
		name string
		caps *detect.Capabilities
		out  string
		err  error
	}{
		{"unrestricted: an extra device", two, nvLine + amdLine + "  Vulkan2: NVIDIA Test GPU 12G (12288 MiB, 12000 MiB free)\n", nil},
		{"swapped order", two, "  Vulkan0: AMD Test GPU 32G (RADV) (32768 MiB, 30000 MiB free)\n  Vulkan1: NVIDIA Test GPU 24G (24800 MiB, 20000 MiB free)\n", nil},
		{"another card of that name", two, nvLine + "  Vulkan1: AMD Test GPU 32G (RADV) (16384 MiB, 16000 MiB free)\n", nil},
		{"listing failed", two, "", errors.New("exit status 1")},
		{"GPU indexes not 0..n-1", &detect.Capabilities{GPUs: []detect.GPU{admissionAMD32(1)}}, amdLine, nil},
	} {
		fakeAdmissionListing(t, c.out, c.err)
		_, err := buildAdmissionRows(vulkanTestBackend(), c.caps, synthInventory(true), false, nil)
		if err == nil || !strings.Contains(err.Error(), "could not be verified") || !strings.Contains(err.Error(), "--gpus") {
			t.Errorf("%s: err %v", c.name, err)
		}
	}
}

// Unknown stays unknown: no ok reader means the device is refused, and the
// refusal names the readers.
func TestAdmissionRowsUnknownMemoryFailsClosed(t *testing.T) {
	heapAsFree := amdListing(synthAMDT)
	oracle := []preflightDevice{{Name: "Vulkan0", ModelMB: 16000, ContextMB: 1200, ComputeMB: 400}, {Name: "Host", ModelMB: 600}}
	one := &detect.Capabilities{GPUs: []detect.GPU{admissionAMD32(0)}}

	fakeAdmissionListing(t, heapAsFree, nil)
	fakeAMDGPUSysfs(t, synthAMD, synthAMDT*testMiB, 10*testMiB, "suspended")
	rows, err := buildAdmissionRows(vulkanTestBackend(), one, synthInventory(true), false, nil)
	if err != nil {
		t.Fatal(err)
	}
	err = rows.checkMemory(oracle)
	if err == nil || !strings.Contains(err.Error(), "runtime-suspended") || !strings.Contains(err.Error(), "whole heap as free") {
		t.Fatalf("suspended card with no budget: %v", err)
	}

	// Runtime PM disabled ("unsupported"): the card never suspends, so sysfs
	// is read.
	fakeAMDGPUSysfs(t, synthAMD, synthAMDT*testMiB, 10*testMiB, "unsupported")
	if rows, err = buildAdmissionRows(vulkanTestBackend(), one, synthInventory(true), false, nil); err != nil {
		t.Fatal(err)
	}
	if err := rows.checkMemory(oracle); err != nil || rows.freeMB(one.GPUs[0]) != synthAMDT-10 {
		t.Fatalf("runtime PM unsupported: err %v free %d", err, rows.freeMB(one.GPUs[0]))
	}

	// Detected through vulkaninfo: no PCI address.
	noPCI := &detect.Capabilities{GPUs: []detect.GPU{{Index: 0, Name: "AMD Test GPU 32G (RADV)", VRAMTotalMB: synthAMDT}}}
	if rows, err = buildAdmissionRows(vulkanTestBackend(), noPCI, synthInventory(true), false, nil); err != nil {
		t.Fatal(err)
	}
	if err := rows.checkMemory(oracle); err == nil || !strings.Contains(err.Error(), "no PCI address") {
		t.Fatalf("no PCI and no budget: %v", err)
	}
	fakeAdmissionListing(t, amdListing(6000), nil)
	if rows, err = buildAdmissionRows(vulkanTestBackend(), noPCI, synthInventory(true), false, nil); err != nil {
		t.Fatal(err)
	}
	if err := rows.checkMemory(oracle); err != nil || rows.freeMB(noPCI.GPUs[0]) != 6000 {
		t.Fatalf("a budget-backed listing is a reading: err %v free %d", err, rows.freeMB(noPCI.GPUs[0]))
	}

	// While the baseline serves, live readings are not used: an NVIDIA card
	// keeps its detection figure, the AMD card is unknown.
	fakeAdmissionListing(t, "  Vulkan0: NVIDIA Test GPU 24G (24800 MiB, 1000 MiB free)\n  Vulkan1: AMD Test GPU 32G (RADV) (32768 MiB, 1000 MiB free)\n", nil)
	fakeAMDGPUSysfs(t, synthAMD, synthAMDT*testMiB, 10*testMiB, "active")
	two := &detect.Capabilities{GPUs: []detect.GPU{admissionNVIDIA24(), admissionAMD32(1)}}
	if rows, err = buildAdmissionRows(vulkanTestBackend(), two, synthInventory(true), true, nil); err != nil {
		t.Fatal(err)
	}
	if nv, _ := rows.device("Vulkan0"); !nv.FreeOK || nv.FreeMB != 21576 {
		t.Fatalf("NVIDIA row while the baseline serves: %+v", nv)
	}
	if amd, _ := rows.device("Vulkan1"); amd.FreeOK {
		t.Fatalf("AMD row while the baseline serves: %+v", amd)
	}
}

// Two cards the listing cannot tell apart (same name, totals within the order
// check's tolerance) are each charged against the smaller free figure.
func TestAdmissionRowsIdenticalCardsChargeTheSmallerFree(t *testing.T) {
	fakeAdmissionListing(t, "  Vulkan0: NVIDIA Test GPU 24G (24800 MiB, 21000 MiB free)\n  Vulkan1: NVIDIA Test GPU 24G (24400 MiB, 9000 MiB free)\n", nil)
	a, b := admissionNVIDIA24(), admissionNVIDIA24()
	b.Index, b.PCIBusID, b.VRAMUsedMB, b.VRAMTotalMB = 1, "00000000:0B:00.0", 15000, 24176
	rows, err := buildAdmissionRows(vulkanTestBackend(), &detect.Capabilities{GPUs: []detect.GPU{a, b}}, synthInventory(true), false, nil)
	if err != nil {
		t.Fatal(err)
	}
	if rows.freeMB(a) != 9000 || rows.freeMB(b) != 9000 {
		t.Fatalf("identical cards: free %d and %d, want 9000 each", rows.freeMB(a), rows.freeMB(b))
	}
}

// The oracle's rows must match the map: one row per mapped device, and no
// nonzero row outside it.
func TestAdmissionRowsMustMatchTheMap(t *testing.T) {
	rows := &admissionRows{prefix: "Vulkan", devices: []admissionDevice{
		{Row: "Vulkan0", View: 0, FreeOK: true, FreeMB: 30000},
		{Row: "Vulkan1", View: 1, FreeOK: true, FreeMB: 30000},
	}}
	host := preflightDevice{Name: "Host", ModelMB: 600}
	both := []preflightDevice{{Name: "Vulkan0", ModelMB: 1}, {Name: "Vulkan1"}, host}
	if err := rows.checkRows(both); err != nil {
		t.Fatalf("a full row set with an idle device: %v", err)
	}
	for name, devs := range map[string][]preflightDevice{
		"empty":     nil,
		"Host only": {host},
		"partial":   {{Name: "Vulkan0", ModelMB: 1}, host},
		"duplicate": {{Name: "Vulkan0", ModelMB: 1}, {Name: "Vulkan0"}, {Name: "Vulkan1"}, host},
	} {
		if err := rows.checkRows(devs); err == nil || !strings.Contains(err.Error(), "want exactly one") {
			t.Errorf("%s: err %v", name, err)
		}
	}
	for _, foreign := range []preflightDevice{
		{Name: "SYCL0", ModelMB: 900, ContextMB: 10, ComputeMB: 10},
		{Name: "Vulkan3", ModelMB: 1},
		{Name: "CUDA0", ComputeMB: 100},
		{Name: "garbage", ContextMB: 5},
	} {
		if err := rows.checkRows(append(append([]preflightDevice(nil), both...), foreign)); err == nil || !strings.Contains(err.Error(), "device map does not contain") {
			t.Errorf("%s: err %v", foreign.Name, err)
		}
	}
	if err := rows.checkRows(append(append([]preflightDevice(nil), both...), preflightDevice{Name: "Vulkan3"})); err != nil {
		t.Fatalf("an empty row of an idle device outside the map: %v", err)
	}
	var cuda *admissionRows
	if err := cuda.checkRows(nil); err != nil {
		t.Fatalf("today's path checks nothing: %v", err)
	}
}

// The three-term MTP charge on a delta-net hybrid (64 + 1 blocks, ctx
// 32,768, -b 8192, one slot, n_max 2). The CUDA charge on the same inputs is
// today's, unchanged. The snapshots and h_nextn are not context.
func TestEmbeddedMTPReservationForNonCUDARows(t *testing.T) {
	model := placementMTPYardstick()
	strategy := &placement.Strategy{
		ContextSize: 32768, BatchSize: 8192, Parallel: 1, KVPlacement: "gpu",
		Draft: &placement.DraftConfig{Type: placement.DraftMTP, SpecType: "draft-mtp", DraftMax: 2},
	}
	kv := placement.EmbeddedMTPContextMB(model, 32768, "f16")
	if kv <= 0 {
		t.Fatal("no MTP context for the fixture")
	}
	cudaRows, err := embeddedMTPPreflightReservation(model, strategy, []preflightDevice{{Name: "CUDA0", ComputeMB: 1100}, {Name: "Host", ComputeMB: 10}})
	if err != nil || !reflect.DeepEqual(cudaRows, []preflightDevice{{Name: "CUDA0", ContextMB: kv, ComputeMB: 1100}}) {
		t.Fatalf("CUDA charge changed: %#v %v", cudaRows, err)
	}

	adm := &admissionRows{prefix: "Vulkan", devices: []admissionDevice{{Row: "Vulkan0", View: 0, FreeOK: true, FreeMB: 30000}}}
	got, err := embeddedMTPPreflightReservationRows(adm, model, strategy, []preflightDevice{{Name: "Vulkan0", ModelMB: 16000, ContextMB: 1200, ComputeMB: 400}, {Name: "Host", ModelMB: 600}})
	if err != nil {
		t.Fatal(err)
	}
	// nextn ceil(334.75), rs ceil(2 x 149.625), h_nextn ceil(4 x 5120 x 8193 B)
	want := []preflightDevice{{Name: "Vulkan0", ModelMB: 335, ContextMB: kv, ComputeMB: 1024, UnaccountedMB: 300 + 161}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("non-CUDA MTP charge:\n got  %#v\n want %#v", got, want)
	}

	// A term that cannot be derived refuses MTP, never charges zero.
	unknown := *model
	unknown.NonExpertLayerBytes = nil
	if _, err := embeddedMTPPreflightReservationRows(adm, &unknown, strategy, []preflightDevice{{Name: "Vulkan0", ComputeMB: 400}}); err == nil {
		t.Fatal("unknown NextN weights must refuse embedded MTP")
	}
	if _, err := embeddedMTPPreflightReservationRows(adm, model, strategy, []preflightDevice{{Name: "Host", ComputeMB: 400}}); err == nil || !strings.Contains(err.Error(), "no measured Vulkan device rows") {
		t.Fatalf("no device row: %v", err)
	}
}

// placementMTPYardstick is a synthetic 64 + 1-block delta-net hybrid whose
// recurrent state is 149.625 MiB per slot and whose NextN block is 334.75 MiB.
func placementMTPYardstick() *placement.ModelProfile {
	layers := make([]int64, 65)
	for i := range layers {
		layers[i] = 256 * testMiB
	}
	layers[64] = 351010816
	return &placement.ModelProfile{
		ModelArch: "qwen35", NumLayers: 65, NextNPredictLayers: 1, HasSSM: 1, FullAttnInterval: 4,
		HeadCountKV: 4, KeyLength: 256, ValueLength: 256, EmbeddingLength: 5120,
		SSMConvKernel: 4, SSMStateSize: 128, SSMGroupCount: 16, SSMInnerSize: 6144, SSMTimeStepRank: 48,
		NonExpertLayerBytes: layers,
	}
}

// gatedPreflightFixture is a fake backend directory: a llama-server that
// prints listing for --list-devices and, unless oracle is "", a
// llama-fit-params that prints oracle (or fails when it is "FAIL").
func gatedPreflightFixture(t *testing.T, listing, oracle string) *backendInfo {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("shell backend fixture")
	}
	dir := t.TempDir()
	server := "#!/bin/sh\n[ \"$1\" = --list-devices ] && printf '" + listing + "'\nexit 0\n"
	if err := os.WriteFile(filepath.Join(dir, "llama-server"), []byte(server), 0o755); err != nil {
		t.Fatal(err)
	}
	fit := "#!/bin/sh\nprintf '" + oracle + "'\n"
	if oracle == "FAIL" {
		fit = "#!/bin/sh\necho 'failed to load model' >&2\nexit 1\n"
	}
	if oracle != "" {
		if err := os.WriteFile(filepath.Join(dir, "llama-fit-params"), []byte(fit), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	return &backendInfo{Path: filepath.Join(dir, "llama-server"), Tag: "vulkan", Dialect: "vulkan"}
}

const (
	gatedOracleRows = `Vulkan0 16000 1200 400\nHost 600 0 100\n`
	gatedListing    = `Available devices:\n  Vulkan0: AMD Test GPU 32G (RADV) (32768 MiB, 32768 MiB free)\n`
)

func plainPlan() *placement.Strategy {
	return &placement.Strategy{ContextSize: 32768, BatchSize: 8192, Parallel: 1, KVPlacement: "gpu"}
}

// End to end through preflightPlacement on the AMD card beside NVIDIA cards:
// the listing reports total as free while sysfs shows 26,000 MiB in use, so
// the plan is short and is re-planned instead of admitted. Without the
// opt-in, or on a single-vendor host, it is today's empty admission, with no
// listing and no inventory read beyond the opt-in check.
func TestGatedPreflightRefusesAnOverCommitTheListingHides(t *testing.T) {
	be := gatedPreflightFixture(t, gatedListing, gatedOracleRows)
	fakeAMDGPUSysfs(t, synthAMD, synthAMDT*testMiB, 26000*testMiB, "active")
	caps := &detect.Capabilities{GPUs: []detect.GPU{admissionAMD32(0)}}
	model := &placement.ModelProfile{Path: filepath.Join(t.TempDir(), "m.gguf"), NumLayers: 65}
	run := func(optIn bool, inventory []detect.PCIDisplay) (preflightOutcome, int, int) {
		reads := gatedHostFixture(t, inventory, optIn)
		before := devicelist.StartedListings()
		out := preflightPlacement(&launchRequest{}, be, &configForPreflight{CacheDir: t.TempDir()}, caps, model, plainPlan(), []string{be.Path, "-m", model.Path})
		return out, devicelist.StartedListings() - before, *reads
	}

	today, listings, reads := run(false, synthInventory(true))
	if today.Err != nil || today.DoesNotFit || today.Device != -1 || listings != 0 || reads != 0 {
		t.Fatalf("opt-in off: %+v listings=%d reads=%d", today, listings, reads)
	}
	single, listings, _ := run(true, synthInventory(false))
	if !reflect.DeepEqual(single, today) || listings != 0 {
		t.Fatalf("single-vendor host differs from today:\n%+v\n%+v (listings %d)", single, today, listings)
	}

	gated, listings, _ := run(true, synthInventory(true))
	free := synthAMDT - 26000
	want := 16000 + 1200 + 400 + placement.UnmeasuredCUDAOverheadMB - free
	if gated.Err != nil || !gated.DoesNotFit || gated.Device != 0 || gated.DeficitMB != want || listings != 1 {
		t.Fatalf("gated: %+v listings=%d, want a %d MiB deficit on GPU 0 after one listing", gated, listings, want)
	}
	if gated.DeviceComputeMB != 400 || gated.DeviceContextMB != 1200 {
		t.Fatalf("deficit rows: compute %d context %d", gated.DeviceComputeMB, gated.DeviceContextMB)
	}

	// The same card without a PCI address (detected through vulkaninfo): the
	// listing's figure is the only one and it is the whole heap, so the
	// attempt fails closed instead of admitting against 32 GiB.
	noPCI := &detect.Capabilities{GPUs: []detect.GPU{{Index: 0, Name: "AMD Test GPU 32G (RADV)", VRAMTotalMB: synthAMDT}}}
	gatedHostFixture(t, synthInventory(true), true)
	out := preflightPlacement(&launchRequest{}, be, &configForPreflight{CacheDir: t.TempDir()}, noPCI, model, plainPlan(), []string{be.Path, "-m", model.Path})
	var unknown *admissionUnknownError
	if out.Err == nil || !strings.Contains(out.Err.Error(), "free memory of Vulkan0") || !errors.As(out.Err, &unknown) {
		t.Fatalf("unknown free memory: %+v", out)
	}
	// While a calibration baseline serves, the same unknown is inconclusive.
	out = preflightPlacement(&launchRequest{}, be, &configForPreflight{CacheDir: t.TempDir(), BaselineServing: true}, noPCI, model, plainPlan(), []string{be.Path, "-m", model.Path})
	if out.Err != nil || out.ProbeUnavailable == "" || out.DoesNotFit {
		t.Fatalf("prescreen: %+v", out)
	}
}

// Gated, every way the oracle can fail to prove the device refuses the
// attempt, never falls back to the contained probe and never admits "fits ()".
func TestGatedPreflightRefusesWithoutOracleProof(t *testing.T) {
	fakeAMDGPUSysfs(t, synthAMD, synthAMDT*testMiB, 10*testMiB, "active")
	caps := &detect.Capabilities{GPUs: []detect.GPU{admissionAMD32(0)}}
	model := &placement.ModelProfile{Path: filepath.Join(t.TempDir(), "m.gguf"), NumLayers: 65}
	for _, c := range []struct {
		name, oracle, want string
	}{
		{"no fit-params", "", "has no llama-fit-params"},
		{"oracle failed", "FAIL", "memory oracle failed"},
		{"Host row only", `Host 600 0 100\n`, "want exactly one"},
		{"row of another backend", `CUDA0 16000 1200 400\nHost 600 0 100\n`, "rows for Vulkan0"},
	} {
		be := gatedPreflightFixture(t, gatedListing, c.oracle)
		gatedHostFixture(t, synthInventory(true), true)
		before := devicelist.StartedListings()
		out := preflightPlacement(&launchRequest{}, be, &configForPreflight{CacheDir: t.TempDir()}, caps, model, plainPlan(), []string{be.Path, "-m", model.Path})
		var unknown *admissionUnknownError
		if out.Err == nil || !strings.Contains(out.Err.Error(), c.want) || !errors.As(out.Err, &unknown) || out.DoesNotFit || out.Evidence.Level == memoryEvidenceAllocated {
			t.Errorf("%s: %+v", c.name, out)
		}
		if c.oracle == "" || c.oracle == "FAIL" {
			if n := devicelist.StartedListings() - before; n != 0 {
				t.Errorf("%s: %d listings before the oracle proved anything", c.name, n)
			}
		}
	}
}

// A CUDA backend on the same multi-vendor host is today's admission with the
// opt-in on: same outcome, no inventory read, no listing.
func TestGatedPreflightLeavesCUDALaunchesAlone(t *testing.T) {
	be := gatedPreflightFixture(t, `Available devices:\n  CUDA0: NVIDIA Test GPU 24G (24576 MiB, 21576 MiB free)\n`, `CUDA0 16000 1200 400\nHost 600 0 100\n`)
	be.Tag, be.Dialect = "llama", "llama"
	caps := &detect.Capabilities{GPUs: []detect.GPU{admissionNVIDIA24()}}
	model := &placement.ModelProfile{Path: filepath.Join(t.TempDir(), "m.gguf"), NumLayers: 65}
	run := func(optIn bool) (preflightOutcome, int, int) {
		reads := gatedHostFixture(t, synthInventory(true), optIn)
		before := devicelist.StartedListings()
		out := preflightPlacement(&launchRequest{}, be, &configForPreflight{CacheDir: t.TempDir()}, caps, model, plainPlan(), []string{be.Path, "-m", model.Path})
		return out, devicelist.StartedListings() - before, *reads
	}
	off, _, _ := run(false)
	on, listings, reads := run(true)
	if !reflect.DeepEqual(on, off) || listings != 0 || reads != 0 {
		t.Fatalf("CUDA admission changed with the opt-in:\n%+v\n%+v (listings %d, reads %d)", on, off, listings, reads)
	}
	if off.DoesNotFit || off.Device != -1 || off.Err != nil {
		t.Fatalf("the CUDA row was not admitted as today: %+v", off)
	}
}

// Embedded MTP on a gated Vulkan row is admitted when the reservation fits,
// rejected as a companion (target-only) when only the target fits, and still
// refused without the opt-in, as today. Attention-only here: the fake oracle
// carries no architecture names, so the snapshot term is covered by
// TestEmbeddedMTPReservationForNonCUDARows.
func TestGatedPreflightProvesEmbeddedMTP(t *testing.T) {
	fakeAMDGPUSysfs(t, synthAMD, synthAMDT*testMiB, 10*testMiB, "active")
	caps := &detect.Capabilities{GPUs: []detect.GPU{admissionAMD32(0)}}
	model := placementMTPYardstick()
	model.ModelArch, model.HasSSM = "", 0
	model.Path = filepath.Join(t.TempDir(), "m.gguf")
	mtp := func() *placement.Strategy {
		return &placement.Strategy{ContextSize: 32768, BatchSize: 8192, Parallel: 1, KVPlacement: "gpu",
			Draft: &placement.DraftConfig{Type: placement.DraftMTP, SpecType: "draft-mtp", DraftMax: 2}}
	}
	run := func(optIn bool, freeMB int) preflightOutcome {
		be := gatedPreflightFixture(t, `Available devices:\n`+strings.TrimSuffix(amdListing(freeMB), "\n")+`\n`, gatedOracleRows)
		gatedHostFixture(t, synthInventory(true), optIn)
		return preflightPlacement(&launchRequest{}, be, &configForPreflight{CacheDir: t.TempDir()}, caps, model, mtp(), []string{be.Path, "-m", model.Path})
	}
	if today := run(false, 30000); !today.CompanionRejected || today.Err != nil {
		t.Fatalf("opt-in off: embedded MTP must stay refused as today: %+v", today)
	}
	if roomy := run(true, 30000); roomy.CompanionRejected || roomy.DoesNotFit || roomy.Err != nil {
		t.Fatalf("gated, room for MTP: %+v", roomy)
	}
	// 19,000 MiB free: the target's 18,624 MiB fit, the MTP charge does not.
	if tight := run(true, 19000); !tight.CompanionRejected || tight.DoesNotFit || tight.Err != nil {
		t.Fatalf("gated, room for the target only: %+v", tight)
	}
}

// Scope keys gain the admission-rows component only on the gated path, so a
// record written while the rows were skipped is not found there and every
// other key is unchanged.
func TestAdmissionRowsScopeOnlyOnTheGatedPath(t *testing.T) {
	if runtime.GOOS != "linux" {
		t.Skip("the opt-in is Linux only")
	}
	cuda := &backendInfo{Path: "/x/llama-server", Tag: "llama", Dialect: "llama", Identity: "cuda-build"}
	vulkan := &backendInfo{Path: "/x/llama-server-vulkan", Tag: "vulkan", Dialect: "vulkan", Identity: "vulkan-build"}
	keys := func(optIn bool, be *backendInfo, inventory []detect.PCIDisplay) (string, string, string) {
		gatedHostFixture(t, inventory, optIn)
		req, _, model, _, caps := calibrateTestSetup(20 * 1024)
		scope := calibrationScope(req, model, be, caps, nil)
		plain := scope
		plain.AdmissionRows = ""
		return verifiedConfigScopeKey(req, model, be, caps), scope.String(), plain.String()
	}
	for _, c := range []struct {
		name  string
		optIn bool
		be    *backendInfo
		inv   []detect.PCIDisplay
	}{
		{"opt-in off", false, vulkan, synthInventory(true)},
		{"single-vendor host", true, vulkan, synthInventory(false)},
		{"CUDA backend", true, cuda, synthInventory(true)},
	} {
		offVerified, offScope, _ := keys(false, c.be, c.inv)
		verified, scope, plain := keys(c.optIn, c.be, c.inv)
		if verified != offVerified || scope != offScope || scope != plain {
			t.Errorf("%s: keys changed off the gated path", c.name)
		}
	}
	offVerified, offScope, _ := keys(false, vulkan, synthInventory(true))
	verified, scope, plain := keys(true, vulkan, synthInventory(true))
	if verified == offVerified || scope == offScope || plain != offScope {
		t.Fatal("the gated path must get its own verified-config and calibration scope, and nothing else in the key may change")
	}
}

// Gated, split mode tensor (one Meta() device, no per-card rows) is refused
// as unknown, from the argv in both spellings and from LLAMA_ARG_SPLIT_MODE;
// layer split is not refused for it. Without the fit tool the refusal names
// the server's directory. A CUDA launch with -sm tensor is today's admission.
func TestGatedPreflightRefusesTensorSplit(t *testing.T) {
	t.Setenv("LLAMA_ARG_SPLIT_MODE", "")
	fakeAMDGPUSysfs(t, synthAMD, synthAMDT*testMiB, 10*testMiB, "active")
	caps := &detect.Capabilities{GPUs: []detect.GPU{admissionAMD32(0)}}
	model := &placement.ModelProfile{Path: filepath.Join(t.TempDir(), "m.gguf"), NumLayers: 65}
	run := func(be *backendInfo, caps *detect.Capabilities, extra ...string) preflightOutcome {
		t.Helper()
		gatedHostFixture(t, synthInventory(true), true)
		args := append([]string{be.Path, "-m", model.Path}, extra...)
		return preflightPlacement(&launchRequest{}, be, &configForPreflight{CacheDir: t.TempDir()}, caps, model, plainPlan(), args)
	}
	refusedForTensor := func(out preflightOutcome) bool {
		var unknown *admissionUnknownError
		return out.Err != nil && errors.As(out.Err, &unknown) && strings.Contains(out.Err.Error(), "Meta()") && !out.DoesNotFit
	}
	be := gatedPreflightFixture(t, gatedListing, gatedOracleRows)
	for _, extra := range [][]string{{"-sm", "tensor"}, {"--split-mode", "tensor"}, {"--split-mode=tensor"}} {
		if out := run(be, caps, extra...); !refusedForTensor(out) {
			t.Errorf("%v: %+v", extra, out)
		}
	}
	t.Setenv("LLAMA_ARG_SPLIT_MODE", "tensor")
	if out := run(be, caps); !refusedForTensor(out) || !strings.Contains(out.Err.Error(), "LLAMA_ARG_SPLIT_MODE") {
		t.Errorf("environment spelling: %+v", out)
	}
	// The argv wins over the environment, as in llama.cpp.
	if out := run(be, caps, "-sm", "layer"); refusedForTensor(out) {
		t.Errorf("layer split on the argv refused: %+v", out)
	}
	t.Setenv("LLAMA_ARG_SPLIT_MODE", "")
	if out := run(be, caps, "-sm", "layer"); refusedForTensor(out) || out.Err != nil {
		t.Errorf("layer split refused: %+v", out)
	}
	// No fit tool beside the server: the refusal says where it goes.
	bare := gatedPreflightFixture(t, gatedListing, "")
	if out := run(bare, caps); out.Err == nil || !strings.Contains(out.Err.Error(), filepath.Dir(bare.Path)) || !strings.Contains(out.Err.Error(), "has no llama-fit-params") {
		t.Errorf("missing fit tool: %+v", out)
	}
	// CUDA, not gated: -sm tensor is not this path's business.
	cuda := gatedPreflightFixture(t, `Available devices:\n  CUDA0: NVIDIA Test GPU 24G (24576 MiB, 21576 MiB free)\n`, `CUDA0 16000 1200 400\nHost 600 0 100\n`)
	cuda.Tag, cuda.Dialect = "llama", "llama"
	nv := &detect.Capabilities{GPUs: []detect.GPU{admissionNVIDIA24()}}
	if out := run(cuda, nv, "-sm", "tensor"); refusedForTensor(out) || out.Err != nil {
		t.Errorf("CUDA launch with -sm tensor changed: %+v", out)
	}
}

// The device selection the oracle argv makes, read as llama.cpp reads it:
// both spellings, a comma list, the last occurrence winning, "none" only as
// the sole entry, the argv over LLAMA_ARG_DEVICE.
func TestOracleDeviceSelection(t *testing.T) {
	all := oracleDevices{all: true}
	for _, c := range []struct {
		name    string
		argv    []string
		environ []string
		want    oracleDevices
	}{
		{"no flag", []string{"-m", "m.gguf", "-ngl", "999"}, nil, all},
		{"--device", []string{"-m", "m.gguf", "--device", "Vulkan0"}, nil, oracleDevices{names: []string{"Vulkan0"}}},
		{"-dev list", []string{"-dev", "Vulkan0,Vulkan1", "-m", "m.gguf"}, nil, oracleDevices{names: []string{"Vulkan0", "Vulkan1"}}},
		{"last wins across spellings", []string{"--device", "Vulkan0,Vulkan1", "-dev", "Vulkan1"}, nil, oracleDevices{names: []string{"Vulkan1"}}},
		{"none", []string{"--device", "none"}, nil, oracleDevices{}},
		{"none in a list is a name", []string{"--device", "none,Vulkan0"}, nil, oracleDevices{names: []string{"none", "Vulkan0"}}},
		{"environment", []string{"-m", "m.gguf"}, []string{"PATH=/bin", "LLAMA_ARG_DEVICE=Vulkan1"}, oracleDevices{names: []string{"Vulkan1"}}},
		{"argv over environment", []string{"--device", "Vulkan0"}, []string{"LLAMA_ARG_DEVICE=Vulkan1"}, oracleDevices{names: []string{"Vulkan0"}}},
	} {
		if got, err := oracleDeviceSelection(c.argv, c.environ); err != nil || !reflect.DeepEqual(got, c.want) {
			t.Errorf("%s: %+v %v, want %+v", c.name, got, err, c.want)
		}
	}
	// A malformed selection refuses; it never means every device.
	for _, c := range []struct {
		name    string
		argv    []string
		environ []string
		want    string
	}{
		{"trailing --device", []string{"-m", "m.gguf", "--device"}, nil, "--device without a device list"},
		{"trailing -dev", []string{"-m", "m.gguf", "-dev"}, nil, "-dev without a device list"},
		{"flag followed by a flag", []string{"--device", "-m", "m.gguf"}, nil, "--device without a device list"},
		{"malformed later occurrence", []string{"--device", "Vulkan0", "-dev"}, nil, "-dev without a device list"},
		{"empty list", []string{"--device", ""}, nil, "empty device name"},
		{"empty entry", []string{"--device", "Vulkan0,,Vulkan1"}, nil, "empty device name"},
		{"trailing comma", []string{"-dev", "Vulkan0,"}, nil, "empty device name"},
		{"empty environment list", nil, []string{"LLAMA_ARG_DEVICE="}, "LLAMA_ARG_DEVICE"},
	} {
		if got, err := oracleDeviceSelection(c.argv, c.environ); err == nil || !strings.Contains(err.Error(), c.want) || got.all {
			t.Errorf("%s: %+v %v, want an error with %q", c.name, got, err, c.want)
		}
	}
	// The selection is read from the argv the oracle receives: an inline
	// --device=X of the server argv reaches it split, other flags dropped.
	args := fitPreflightArgs("/x/llama-fit-params", []string{"/x/llama-server", "-m", "m.gguf", "--device=Vulkan1", "--port", "8080"})
	if got, err := oracleDeviceSelection(args, nil); err != nil || !reflect.DeepEqual(got, oracleDevices{names: []string{"Vulkan1"}}) {
		t.Fatalf("oracle argv %q selects %+v %v", args, got, err)
	}
	// A server argv whose --device swallows no value reaches the oracle as a
	// bare flag, which refuses.
	args = fitPreflightArgs("/x/llama-fit-params", []string{"/x/llama-server", "--device", "--port", "8080", "-m", "m.gguf"})
	if _, err := oracleDeviceSelection(args, nil); err == nil {
		t.Fatalf("oracle argv %q: a --device without a value was accepted", args)
	}
	if !(oracleDevices{names: []string{"vulkan0"}}).selects("Vulkan0") {
		t.Fatal("device names match case-insensitively, as ggml_backend_dev_by_name does")
	}
}

// Under an argv that selects devices, the rows required are those of the
// selected mapped devices; an excluded device must print no memory; a named
// device still needs exactly one row; no selection requires every device.
func TestAdmissionRowsFollowTheOracleDeviceSelection(t *testing.T) {
	rows := &admissionRows{prefix: "Vulkan", devices: []admissionDevice{
		{Row: "Vulkan0", View: 0, FreeOK: true, FreeMB: 30000},
		{Row: "Vulkan1", View: 1, FreeOK: true, FreeMB: 30000},
	}}
	only0 := oracleDevices{names: []string{"Vulkan0"}}
	v0 := preflightDevice{Name: "Vulkan0", ModelMB: 20470, ContextMB: 2785, ComputeMB: 1634}
	host := preflightDevice{Name: "Host", ModelMB: 600}
	for name, devs := range map[string][]preflightDevice{
		"excluded device absent":         {v0},
		"excluded device absent, Host":   {v0, host},
		"excluded device with empty row": {v0, {Name: "Vulkan1"}, host},
	} {
		if err := rows.checkSelectedRows(devs, only0); err != nil {
			t.Errorf("%s: %v", name, err)
		}
	}
	for name, c := range map[string]struct {
		devs []preflightDevice
		sel  oracleDevices
		want string
	}{
		"nonzero row for the excluded device": {[]preflightDevice{v0, {Name: "Vulkan1", ComputeMB: 1}}, only0, "which its argv does not select"},
		"two rows for the excluded device":    {[]preflightDevice{v0, {Name: "Vulkan1"}, {Name: "Vulkan1"}}, only0, "which its argv does not select"},
		"named device missing":                {[]preflightDevice{host}, only0, "printed 0 rows for Vulkan0"},
		"named device twice":                  {[]preflightDevice{v0, v0}, only0, "printed 2 rows for Vulkan0"},
		"second named device missing":         {[]preflightDevice{v0}, oracleDevices{names: []string{"Vulkan0", "Vulkan1"}}, "printed 0 rows for Vulkan1"},
		"no --device: every device":           {[]preflightDevice{v0, host}, oracleDevices{all: true}, "printed 0 rows for Vulkan1"},
		"named device outside the map":        {[]preflightDevice{v0}, oracleDevices{names: []string{"Vulkan0", "Vulkan3"}}, `selects device "Vulkan3"`},
		"foreign nonzero row":                 {[]preflightDevice{v0, {Name: "CUDA0", ModelMB: 1}}, only0, "device map does not contain"},
		"none, memory on a card":              {[]preflightDevice{{Name: "Vulkan0", ModelMB: 1}, host}, oracleDevices{}, "which its argv does not select"},
		"none, no Host row":                   {nil, oracleDevices{}, "0 Host rows under --device none"},
		"none, two Host rows":                 {[]preflightDevice{host, host}, oracleDevices{}, "2 Host rows under --device none"},
	} {
		if err := rows.checkSelectedRows(c.devs, c.sel); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: err %v, want %q", name, err, c.want)
		}
	}
	if err := rows.checkSelectedRows([]preflightDevice{host}, oracleDevices{}); err != nil {
		t.Fatalf("--device none, Host only: %v", err)
	}
	// The measured launch: the oracle argv names Vulkan0 only and prints
	// only its row. checkRows (every device) refuses it, as it did.
	if err := rows.checkRows([]preflightDevice{v0}); err == nil || !strings.Contains(err.Error(), "printed 0 rows for Vulkan1") {
		t.Fatalf("checkRows still requires every device: %v", err)
	}

	// An unselected device is never charged: no index, no memory check, no
	// MTP terms, and it is named so in the summary.
	rows.devices[1].FreeOK, rows.devices[1].Reasons = false, []string{"sysfs not read"}
	rows.useSelected(only0)
	if _, ok := rows.index("Vulkan1"); ok {
		t.Fatal("an unselected device resolved to a GPU")
	}
	if v, ok := rows.index("Vulkan0"); !ok || v != 0 {
		t.Fatalf("Vulkan0 -> %d %v", v, ok)
	}
	if err := rows.checkMemory([]preflightDevice{v0, {Name: "Vulkan1"}}); err != nil {
		t.Fatalf("unknown free memory of an unselected device refused: %v", err)
	}
	if !strings.Contains(rows.summary(), "not selected by --device") {
		t.Fatalf("summary %q", rows.summary())
	}
	// The companion's --device selects its card too; no selection is every
	// device.
	rows.useSelected(only0, oracleDevices{names: []string{"Vulkan1"}})
	if _, ok := rows.index("Vulkan1"); !ok {
		t.Fatal("a device the companion selects is not used")
	}
	rows.useSelected(only0, oracleDevices{all: true})
	if len(rows.unused) != 0 {
		t.Fatalf("unused %v under a selection of every device", rows.unused)
	}
	if err := rows.checkMemory([]preflightDevice{v0, {Name: "Vulkan1"}}); err == nil {
		t.Fatal("a used device with unknown free memory was not refused")
	}

	var cuda *admissionRows
	if err := cuda.checkSelectedRows(nil, only0); err != nil {
		t.Fatalf("today's path checks nothing: %v", err)
	}
	cuda.useSelected(only0)
	if idx, ok := cuda.index("CUDA1"); !ok || idx != 1 {
		t.Fatalf("CUDA mapping changed: %d %v", idx, ok)
	}
}

const synthAMD2 = "0000:0d:00.0"

// fakeAMDGPUSysfsCards writes amdgpu's memory files for several cards under
// one fixture root: pci -> {total bytes, used bytes, runtime status}.
func fakeAMDGPUSysfsCards(t *testing.T, cards map[string][3]string) {
	t.Helper()
	root := t.TempDir()
	for pci, c := range cards {
		dir := filepath.Join(root, "sys", "bus", "pci", "devices", pci)
		if err := os.MkdirAll(filepath.Join(dir, "power"), 0o755); err != nil {
			t.Fatal(err)
		}
		for name, value := range map[string]string{"mem_info_vram_total": c[0], "mem_info_vram_used": c[1], "power/runtime_status": c[2]} {
			if err := os.WriteFile(filepath.Join(dir, name), []byte(value+"\n"), 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}
	saved := amdgpuSysfsRoot
	amdgpuSysfsRoot = root
	t.Cleanup(func() { amdgpuSysfsRoot = saved })
}

func mib(n int) string { return strconv.FormatInt(int64(n)*testMiB, 10) }

// twoAMDPreflight runs preflightPlacement on two AMD cards beside an NVIDIA
// card with a fit tool that logs its argv and prints oracle when the argv
// selects Vulkan1 alone as companionOracle, else oracle.
func twoAMDPreflight(t *testing.T, optIn bool, listing, oracle, companionOracle string, caps *detect.Capabilities, strategy *placement.Strategy, extra ...string) (preflightOutcome, string) {
	t.Helper()
	return twoAMDPreflightReq(t, &launchRequest{}, optIn, listing, oracle, companionOracle, caps, strategy, extra...)
}

// twoAMDPreflightReq is twoAMDPreflight for the launch request req.
func twoAMDPreflightReq(t *testing.T, req *launchRequest, optIn bool, listing, oracle, companionOracle string, caps *detect.Capabilities, strategy *placement.Strategy, extra ...string) (preflightOutcome, string) {
	t.Helper()
	be := gatedPreflightFixture(t, listing, oracle)
	log := filepath.Join(t.TempDir(), "fit-argv.log")
	fit := "#!/bin/sh\necho \"$*\" >> '" + log + "'\n" +
		"case \" $* \" in *' --device Vulkan1 '*) printf '" + companionOracle + "' ;; *) printf '" + oracle + "' ;; esac\n"
	if err := os.WriteFile(filepath.Join(filepath.Dir(be.Path), "llama-fit-params"), []byte(fit), 0o755); err != nil {
		t.Fatal(err)
	}
	inv := append(synthInventory(true), detect.PCIDisplay{Address: synthAMD2, Vendor: "amd", Driver: "amdgpu"})
	gatedHostFixture(t, inv, optIn)
	model := &placement.ModelProfile{Path: "/models/m.gguf", NumLayers: 41}
	args := append([]string{be.Path, "-m", model.Path, "-ngl", "999"}, extra...)
	out := preflightPlacement(req, be, &configForPreflight{CacheDir: t.TempDir()}, caps, model, strategy, args)
	data, _ := os.ReadFile(log)
	return out, string(data)
}

// The measured two-card launch that uses one card: ggrun plans the model on
// Vulkan0 and passes --device Vulkan0; the oracle prints only Vulkan0's row.
// It is admitted; the unused card is neither charged nor admits anything.
func TestGatedPreflightAdmitsAnUnusedSelectedCard(t *testing.T) {
	const measured = `Vulkan0 20470 2785 1634\n`
	twins := "Available devices:\n" +
		"  Vulkan0: AMD Test GPU 32G (RADV) (32768 MiB, 32768 MiB free)\n" +
		"  Vulkan1: AMD Test GPU 32G (RADV) (32768 MiB, 32768 MiB free)\n"
	twinCaps := &detect.Capabilities{GPUs: []detect.GPU{admissionAMD32(0), admissionAMD32(1)}}
	twinCaps.GPUs[1].PCIBusID = synthAMD2
	fakeAMDGPUSysfsCards(t, map[string][3]string{
		synthAMD:  {mib(synthAMDT), mib(10), "active"},
		synthAMD2: {mib(synthAMDT), mib(10), "active"},
	})
	listing := strings.ReplaceAll(twins, "\n", `\n`)

	out, argv := twoAMDPreflight(t, true, listing, measured, measured, twinCaps, plainPlan(), "--device", "Vulkan0")
	if out.Err != nil || out.DoesNotFit || out.Device != -1 {
		t.Fatalf("one card used of two selected: %+v", out)
	}
	if !strings.Contains(argv, "--device Vulkan0") {
		t.Fatalf("the oracle did not receive the launch's --device: %q", argv)
	}
	// The same rows from an argv without --device (every device) refuse.
	out, _ = twoAMDPreflight(t, true, listing, measured, measured, twinCaps, plainPlan())
	if out.Err == nil || !strings.Contains(out.Err.Error(), "printed 0 rows for Vulkan1") {
		t.Fatalf("no --device, one row: %+v", out)
	}
	// Memory on the card the argv excludes refuses.
	out, _ = twoAMDPreflight(t, true, listing, measured+`Vulkan1 100 0 0\n`, measured, twinCaps, plainPlan(), "--device", "Vulkan0")
	var unknown *admissionUnknownError
	if out.Err == nil || !strings.Contains(out.Err.Error(), "which its argv does not select") || !errors.As(out.Err, &unknown) {
		t.Fatalf("memory on the excluded card: %+v", out)
	}

	// Excluding a twin does not tell the twins apart: Vulkan0 is still
	// charged the smaller free figure of the two.
	fakeAMDGPUSysfsCards(t, map[string][3]string{
		synthAMD:  {mib(synthAMDT), mib(10), "active"},
		synthAMD2: {mib(synthAMDT), mib(20000), "active"},
	})
	out, _ = twoAMDPreflight(t, true, listing, measured, measured, twinCaps, plainPlan(), "--device", "Vulkan0")
	if want := 20470 + 2785 + 1634 + placement.UnmeasuredCUDAOverheadMB - (synthAMDT - 20000); out.Err != nil || !out.DoesNotFit || out.Device != 0 || out.DeficitMB != want {
		t.Fatalf("excluded twin with less free memory: %+v, want a %d MiB deficit on GPU 0", out, want)
	}
	fakeAMDGPUSysfsCards(t, map[string][3]string{
		synthAMD:  {mib(synthAMDT), mib(10), "active"},
		synthAMD2: {mib(synthAMDT), mib(10), "active"},
	})
	// A malformed device list on the server argv refuses before any charge.
	for _, bad := range [][]string{{"--device", ""}, {"--device", "Vulkan0,,Vulkan1"}, {"--device"}, {"-dev", "--port", "8080"}} {
		out, _ = twoAMDPreflight(t, true, listing, measured, measured, twinCaps, plainPlan(), bad...)
		if out.Err == nil || !errors.As(out.Err, &unknown) || out.DoesNotFit {
			t.Errorf("malformed %q: %+v", bad, out)
		}
	}
	// --device none: the whole model is on the host. The oracle must print
	// its Host row; the outcome is then today's (opt-in off) outcome for the
	// same rows: preflightPlacement compares no Host row with host memory on
	// any path, it records it as allocation evidence.
	hostOnly := `Host 21000 2785 1634\n`
	gatedNone, argv := twoAMDPreflight(t, true, listing, hostOnly, hostOnly, twinCaps, plainPlan(), "--device", "none")
	todayNone, _ := twoAMDPreflight(t, false, listing, hostOnly, hostOnly, twinCaps, plainPlan(), "--device", "none")
	if gatedNone.Err != nil || !reflect.DeepEqual(gatedNone, todayNone) || !strings.Contains(argv, "--device none") {
		t.Fatalf("--device none differs from today:\n%+v\n%+v (argv %q)", gatedNone, todayNone, argv)
	}
	if len(gatedNone.Evidence.Devices) != 1 || gatedNone.Evidence.Devices[0].Name != "Host" || gatedNone.Evidence.Devices[0].ModelMB != 21000 {
		t.Fatalf("--device none evidence: %+v", gatedNone.Evidence)
	}
	out, _ = twoAMDPreflight(t, true, listing, `Vulkan1 0 0 0\n`, `Vulkan1 0 0 0\n`, twinCaps, plainPlan(), "--device", "none")
	if out.Err == nil || !strings.Contains(out.Err.Error(), "0 Host rows under --device none") {
		t.Fatalf("--device none without a Host row: %+v", out)
	}

	// Distinguishable cards: the excluded one is nearly full, then of
	// unknown free memory; an empty row for it is not charged either way.
	small := admissionAMD32(1)
	small.Name, small.VRAMTotalMB, small.PCIBusID = "AMD Test GPU 16G (RADV)", 16384, synthAMD2
	mixed := &detect.Capabilities{GPUs: []detect.GPU{admissionAMD32(0), small}}
	mixedListing := `Available devices:\n  Vulkan0: AMD Test GPU 32G (RADV) (32768 MiB, 32768 MiB free)\n  Vulkan1: AMD Test GPU 16G (RADV) (16384 MiB, 16384 MiB free)\n`
	for _, status := range []string{"active", "suspended"} {
		fakeAMDGPUSysfsCards(t, map[string][3]string{
			synthAMD:  {mib(synthAMDT), mib(10), "active"},
			synthAMD2: {mib(16384), mib(16000), status},
		})
		out, _ = twoAMDPreflight(t, true, mixedListing, measured+`Vulkan1 0 0 0\n`, measured, mixed, plainPlan(), "--device", "Vulkan0")
		if out.Err != nil || out.DoesNotFit {
			t.Errorf("excluded card %s with 384 MiB free: %+v", status, out)
		}
	}
	// A short Vulkan0 is not rescued by the empty Vulkan1: the deficit is
	// Vulkan0's own.
	fakeAMDGPUSysfsCards(t, map[string][3]string{
		synthAMD:  {mib(synthAMDT), mib(20000), "active"},
		synthAMD2: {mib(16384), mib(10), "active"},
	})
	out, _ = twoAMDPreflight(t, true, mixedListing, measured, measured, mixed, plainPlan(), "--device", "Vulkan0")
	want := 20470 + 2785 + 1634 + placement.UnmeasuredCUDAOverheadMB - (synthAMDT - 20000)
	if out.Err != nil || !out.DoesNotFit || out.Device != 0 || out.DeficitMB != want {
		t.Fatalf("short Vulkan0 beside an empty Vulkan1: %+v, want a %d MiB deficit on GPU 0", out, want)
	}

	// The companion on the card the target excludes: each run is checked
	// against its own --device, and the companion's card is charged.
	fakeAMDGPUSysfsCards(t, map[string][3]string{
		synthAMD:  {mib(synthAMDT), mib(10), "active"},
		synthAMD2: {mib(16384), mib(16000), "active"},
	})
	draft := plainPlan()
	draft.BackendTag = "vulkan"
	draft.Draft = &placement.DraftConfig{Type: placement.DraftModel, Path: filepath.Join(t.TempDir(), "d.gguf"), DraftGPU: 1}
	out, argv = twoAMDPreflight(t, true, mixedListing, measured, `Vulkan1 900 100 50\n`, mixed, draft, "--device", "Vulkan0")
	want = 900 + 100 + 50 + placement.UnmeasuredCUDAOverheadMB - (16384 - 16000)
	if out.Err != nil || !out.DoesNotFit || out.Device != 1 || out.DeficitMB != want || !strings.Contains(argv, "--device Vulkan1") {
		t.Fatalf("companion on the excluded card: %+v (argv %q), want a %d MiB deficit on GPU 1", out, argv, want)
	}
	// A companion run that misses its own card's row refuses.
	out, _ = twoAMDPreflight(t, true, mixedListing, measured, `Host 100 0 0\n`, mixed, draft, "--device", "Vulkan0")
	if out.Err == nil || !strings.Contains(out.Err.Error(), "printed 0 rows for Vulkan1") {
		t.Fatalf("companion without its row: %+v", out)
	}
}

// A CUDA launch that selects one of two cards is today's admission with the
// opt-in on: the oracle's single row is matched by name, nothing is listed.
func TestGatedPreflightLeavesACUDADeviceSelectionAlone(t *testing.T) {
	be := gatedPreflightFixture(t, `Available devices:\n  CUDA0: NVIDIA Test GPU 24G (24576 MiB, 21576 MiB free)\n`, `CUDA0 16000 1200 400\nHost 600 0 100\n`)
	be.Tag, be.Dialect = "llama", "llama"
	caps := synthTwoNVIDIA()
	model := &placement.ModelProfile{Path: filepath.Join(t.TempDir(), "m.gguf"), NumLayers: 65}
	run := func(optIn bool) (preflightOutcome, int, int) {
		reads := gatedHostFixture(t, synthInventory(true), optIn)
		before := devicelist.StartedListings()
		out := preflightPlacement(&launchRequest{}, be, &configForPreflight{CacheDir: t.TempDir()}, caps, model, plainPlan(), []string{be.Path, "-m", model.Path, "--device", "CUDA0"})
		return out, devicelist.StartedListings() - before, *reads
	}
	off, _, _ := run(false)
	on, listings, reads := run(true)
	if !reflect.DeepEqual(on, off) || listings != 0 || reads != 0 {
		t.Fatalf("CUDA admission changed with the opt-in:\n%+v\n%+v (listings %d, reads %d)", on, off, listings, reads)
	}
	if off.DoesNotFit || off.Device != -1 || off.Err != nil {
		t.Fatalf("the CUDA row was not admitted as today: %+v", off)
	}
}

// The mixed-vendor mode charges each card the share of its headroom the
// planner held back (detect.ApplyVRAMHeadroom: by card size) in place of the
// unmeasured overhead when that is larger: a plan that leaves the overhead
// free but not the share is refused like any other deficit, and the line
// names the margin as what was charged. Outside the mode the charge and the
// line are unchanged.
func TestMixedModeAdmissionChargesThePlannersShare(t *testing.T) {
	caps := &detect.Capabilities{GPUs: []detect.GPU{{Index: 0, VRAMTotalMB: 24000}, {Index: 1, VRAMTotalMB: 32000}}}
	devs := []preflightDevice{{Name: "Vulkan0", ModelMB: 18000, ComputeMB: 500}, {Name: "Vulkan1", ModelMB: 17500}}
	two := &vendorSelection{Mixed: true, Devices: []vendorDevice{{Row: "Vulkan0"}, {Row: "Vulkan1"}}}
	admit := func(req *launchRequest) (int, int, string) {
		rows := &admissionRows{prefix: "Vulkan", devices: []admissionDevice{
			{Row: "Vulkan0", View: 0, FreeOK: true, FreeMB: 20000},
			{Row: "Vulkan1", View: 1, FreeOK: true, FreeMB: 20000},
		}, marginByGPU: mixedAdmissionMarginsMB(req, caps)}
		// The margin is what the planner held back on each card.
		planned := detect.ApplyVRAMHeadroom(caps, req.VRAMHeadroomMB)
		for i, g := range caps.GPUs {
			if req.MixedVendorVulkan && rows.marginByGPU[g.Index] != g.VRAMTotalMB-planned.GPUs[i].VRAMTotalMB {
				t.Fatalf("GPU %d: margin %d, planner held back %d", g.Index, rows.marginByGPU[g.Index], g.VRAMTotalMB-planned.GPUs[i].VRAMTotalMB)
			}
		}
		return preflightWorstDeficitRows(rows, devs, caps.GPUs, rows.overheadByGPU(t.TempDir(), caps.GPUs), nil)
	}
	// Not the mode (the experimental AMD path), even with a headroom given:
	// 18500 + 1024 fits in 20000.
	if dev, deficit, summary := admit(&launchRequest{VRAMHeadroomMB: 4096, vramHeadroomSet: true}); dev != -1 || deficit != 0 ||
		!strings.Contains(summary, "Vulkan0 19524/20000 MiB") || !strings.Contains(summary, "overhead=1024") || strings.Contains(summary, "margin=") {
		t.Fatalf("without the mode: dev %d deficit %d %s", dev, deficit, summary)
	}
	// The mode's default (2048 per card, 4096 in total): 1755 and 2340.
	mode := &launchRequest{MixedVendorVulkan: true, vendorSelection: two}
	applyMixedPolicy(mode, func(string) {})
	if dev, deficit, summary := admit(mode); dev != 0 || deficit != 255 ||
		!strings.Contains(summary, "Vulkan0 20255/20000 MiB") || !strings.Contains(summary, "margin=1755") ||
		!strings.Contains(summary, "margin=2340") || strings.Contains(summary, "overhead=") {
		t.Fatalf("mode default: dev %d deficit %d %s", dev, deficit, summary)
	}
	// An explicit --vram-headroom is split the same way; a share below the
	// unmeasured overhead (and an explicit 0) charges the overhead.
	for _, c := range []struct {
		totalMB, dev, deficit int
		want                  []string
	}{
		{6000, 0, 1071, []string{"margin=2571", "margin=3428"}},
		{2000, -1, 0, []string{"overhead=1024", "margin=1142"}},
		{0, -1, 0, []string{"Vulkan0 19524/20000 MiB (fit=18500 [model=18000 context=0 compute=500 unaccounted=0] overhead=1024 runtime=0)", "Vulkan1 18524/20000"}},
	} {
		req := &launchRequest{MixedVendorVulkan: true, vendorSelection: two, VRAMHeadroomMB: c.totalMB, vramHeadroomSet: true}
		dev, deficit, summary := admit(req)
		for _, w := range c.want {
			if !strings.Contains(summary, w) {
				t.Fatalf("--vram-headroom %d: no %q in %s", c.totalMB, w, summary)
			}
		}
		if dev != c.dev || deficit != c.deficit {
			t.Fatalf("--vram-headroom %d: dev %d deficit %d %s", c.totalMB, dev, deficit, summary)
		}
	}
	// The CUDA path (no rows) never sees a margin.
	var cuda *admissionRows
	if cuda.chargesMargin(0) || mixedAdmissionMarginsMB(&launchRequest{VRAMHeadroomMB: 4096}, caps) != nil {
		t.Fatal("a margin outside the mode")
	}
}

// End to end through preflightPlacement: the same card and oracle rows fit
// with the unmeasured overhead and are refused with the mode's margin.
func TestMixedModePreflightRefusesBelowTheMargin(t *testing.T) {
	be := gatedPreflightFixture(t, gatedListing, gatedOracleRows)
	const free = 19000 // fit 17600: +1024 fits, +2048 does not
	fakeAMDGPUSysfs(t, synthAMD, synthAMDT*testMiB, (synthAMDT-free)*testMiB, "active")
	gatedHostFixture(t, synthInventory(true), true)
	caps := &detect.Capabilities{GPUs: []detect.GPU{admissionAMD32(0)}}
	model := &placement.ModelProfile{Path: filepath.Join(t.TempDir(), "m.gguf"), NumLayers: 65}
	run := func(req *launchRequest) preflightOutcome {
		return preflightPlacement(req, be, &configForPreflight{CacheDir: t.TempDir()}, caps, model, plainPlan(), []string{be.Path, "-m", model.Path})
	}
	if out := run(&launchRequest{}); out.Err != nil || out.DoesNotFit {
		t.Fatalf("without the mode: %+v", out)
	}
	mode := &launchRequest{MixedVendorVulkan: true,
		vendorSelection: &vendorSelection{Mixed: true, Dialect: "vulkan", Devices: []vendorDevice{{Row: "Vulkan0", Display: detect.PCIDisplay{Address: synthAMD, Vendor: "amd"}}}}}
	applyMixedPolicy(mode, func(string) {})
	if out := run(mode); out.Err != nil || !out.DoesNotFit || out.Device != 0 || out.DeficitMB != 17600+mixedHeadroomPerCardMB-free {
		t.Fatalf("mode: %+v", out)
	}
}

// End to end on two cards of different size with an explicit headroom: each
// card is charged the planner's share, not an equal split. Equal shares
// (3000 each) would admit Vulkan1 and refuse Vulkan0; the planner's split
// (2571, 3428) does the opposite.
func TestMixedModePreflightChargesTheShareOfEachCard(t *testing.T) {
	const small = 24576
	listing := strings.ReplaceAll("Available devices:\n"+
		"  Vulkan0: AMD Test GPU 24G (RADV) (24576 MiB, 24576 MiB free)\n"+
		"  Vulkan1: AMD Test GPU 32G (RADV) (32768 MiB, 32768 MiB free)\n", "\n", `\n`)
	caps := &detect.Capabilities{GPUs: []detect.GPU{
		{Index: 0, Name: "AMD Test GPU 24G (RADV)", VRAMTotalMB: small, PCIBusID: synthAMD},
		admissionAMD32(1),
	}}
	caps.GPUs[1].PCIBusID = synthAMD2
	fakeAMDGPUSysfsCards(t, map[string][3]string{
		synthAMD:  {mib(small), mib(10), "active"},
		synthAMD2: {mib(synthAMDT), mib(10), "active"},
	})
	const oracle = `Vulkan0 21900 0 0\nVulkan1 29500 0 0\n`
	plain, _ := twoAMDPreflightReq(t, &launchRequest{}, true, listing, oracle, oracle, caps, plainPlan())
	if plain.Err != nil || plain.DoesNotFit {
		t.Fatalf("without the mode: %+v", plain)
	}
	devices := []vendorDevice{
		{Row: "Vulkan0", Display: detect.PCIDisplay{Address: synthAMD, Vendor: "amd"}},
		{Row: "Vulkan1", Display: detect.PCIDisplay{Address: synthAMD2, Vendor: "amd"}},
	}
	mode := &launchRequest{MixedVendorVulkan: true, VRAMHeadroomMB: 6000, vramHeadroomSet: true,
		vendorSelection: &vendorSelection{Mixed: true, Dialect: "vulkan", Devices: devices}}
	out, _ := twoAMDPreflightReq(t, mode, true, listing, oracle, oracle, caps, plainPlan())
	if want := 29500 + 6000*synthAMDT/(small+synthAMDT) - (synthAMDT - 10); out.Err != nil || !out.DoesNotFit || out.Device != 1 || out.DeficitMB != want {
		t.Fatalf("mode: %+v, want a %d MiB deficit on GPU 1", out, want)
	}
}
