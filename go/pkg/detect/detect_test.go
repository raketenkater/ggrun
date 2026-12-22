package detect

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestCompactCPURange(t *testing.T) {
	if got := CompactCPURange([]int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}); got != "0-13" {
		t.Fatalf("contiguous = %q, want 0-13", got)
	}
	if got := CompactCPURange([]int{13, 0, 1}); got != "" {
		t.Fatalf("gapped IDs should not emit a single range: %q", got)
	}
	if got := CompactCPURange(nil); got != "" {
		t.Fatalf("empty = %q", got)
	}
}

func TestDetect(t *testing.T) {
	caps, err := Detect()
	if err != nil {
		t.Fatalf("detect failed: %v", err)
	}
	if caps.OS == "" {
		t.Fatalf("OS should not be empty")
	}
	if caps.Arch == "" {
		t.Fatalf("Arch should not be empty")
	}
	if caps.CPU.Cores == 0 {
		t.Fatalf("CPU cores should not be zero")
	}
}

func TestTotalVRAM(t *testing.T) {
	caps := &Capabilities{
		GPUs: []GPU{
			{Index: 0, VRAMTotalMB: 12288},
			{Index: 1, VRAMTotalMB: 12288},
		},
	}
	if got := caps.TotalVRAM(); got != 24576 {
		t.Fatalf("expected 24576 MB, got %d", got)
	}
}

func TestJSON(t *testing.T) {
	caps := &Capabilities{
		OS:   "linux",
		Arch: "amd64",
		GPUs: []GPU{{Index: 0, Name: "RTX 4070", VRAMTotalMB: 12288}},
		RAM:  RAMInfo{TotalMB: 65536, FreeMB: 32768},
		CPU:  CPUInfo{Model: "AMD Ryzen", Cores: 16},
	}
	data, err := caps.JSON()
	if err != nil {
		t.Fatalf("json failed: %v", err)
	}
	if len(data) == 0 {
		t.Fatalf("empty json")
	}
}

func TestDetectBackends(t *testing.T) {
	b := detectBackends()
	// At least llama-server might exist on this system
	_ = b
}

func TestDetectCPU(t *testing.T) {
	cpu := detectCPU()
	if cpu.Cores == 0 {
		t.Fatalf("cpu cores should not be zero")
	}
}

func TestDetectRAMLinux(t *testing.T) {
	ram := detectRAMLinux()
	if ram.TotalMB == 0 {
		t.Fatalf("expected non-zero RAM total")
	}
}

func TestDetectNVIDIA(t *testing.T) {
	gpus, _ := detectNVIDIA()
	// May or may not have nvidia-smi
	_ = gpus
}

func TestNVIDIAPCIeLinkUsesObservedWidthWithMaxGen(t *testing.T) {
	links := parseNVIDIAPCIeLinks("1, 1, 3, 16\n1, 4, 3, 16\n")
	if len(links) != 2 {
		t.Fatalf("expected two parsed links, got %d", len(links))
	}
	gpu := GPU{}
	applyNVIDIAPCIeLink(&gpu, links[0])
	if gpu.PCIGen != 3 || gpu.PCILanes != 1 || gpu.BandwidthMBps != pcieBandwidth(3, 1) || gpu.BandwidthSource != "observed_width" {
		t.Fatalf("unexpected observed-width link: %+v", gpu)
	}
}

func TestNVIDIAPCIeLinkKeepsMaxWhenWidthMatches(t *testing.T) {
	links := parseNVIDIAPCIeLinks("1, 16, 3, 16\n")
	if len(links) != 1 {
		t.Fatalf("expected one parsed link, got %d", len(links))
	}
	gpu := GPU{}
	applyNVIDIAPCIeLink(&gpu, links[0])
	if gpu.PCIGen != 3 || gpu.PCILanes != 16 || gpu.BandwidthMBps != pcieBandwidth(3, 16) || gpu.BandwidthSource != "max" {
		t.Fatalf("unexpected max link: %+v", gpu)
	}
}

func TestParseVulkanGPUsKeepsMetadataWithDeviceBlock(t *testing.T) {
	summary := `GPU0:
	apiVersion         = 1.3.277
	driverVersion      = 550.54.14
	deviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
	deviceName         = NVIDIA GeForce RTX 4070
GPU1:
	apiVersion         = 1.3.274
	driverVersion      = 24.0.0
	deviceType         = PHYSICAL_DEVICE_TYPE_CPU
	deviceName         = llvmpipe (LLVM 17.0.6, 256 bits)
`

	gpus := parseVulkanGPUs(summary)
	if len(gpus) != 1 {
		t.Fatalf("expected one non-software GPU, got %d: %#v", len(gpus), gpus)
	}
	if gpus[0].Name != "NVIDIA GeForce RTX 4070" {
		t.Fatalf("unexpected GPU name: %q", gpus[0].Name)
	}
	if gpus[0].Driver != "550.54.14" {
		t.Fatalf("expected discrete GPU driver, got %q", gpus[0].Driver)
	}
	if gpus[0].ComputeCap != "1.3.277" {
		t.Fatalf("expected discrete GPU apiVersion, got %q", gpus[0].ComputeCap)
	}
	if gpus[0].VRAMTotalMB != 12288 {
		t.Fatalf("expected RTX 4070 VRAM estimate, got %d", gpus[0].VRAMTotalMB)
	}
}

func TestParseVulkanGPUsUsesConservativeIntegratedBudget(t *testing.T) {
	summary := `GPU0:
	apiVersion         = 1.3.250
	driverVersion      = Mesa 24.0.0
	deviceType         = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
	deviceName         = Intel(R) Iris(R) Xe Graphics
`

	gpus := parseVulkanGPUs(summary)
	if len(gpus) != 1 {
		t.Fatalf("expected one integrated GPU, got %d: %#v", len(gpus), gpus)
	}
	if gpus[0].VRAMTotalMB != 2048 {
		t.Fatalf("expected conservative integrated budget, got %d", gpus[0].VRAMTotalMB)
	}
}

func TestEstimateVRAMFromNameUsesConservativeUnknownDefault(t *testing.T) {
	if got := estimateVRAMFromName("Unknown Vulkan Device"); got != 4096 {
		t.Fatalf("expected conservative unknown default, got %d", got)
	}
}

func TestAppleSiliconGPUSizing(t *testing.T) {
	gpu, ok := appleSiliconGPU(32*1024*1024*1024, "Apple M2 Pro")
	if !ok {
		t.Fatal("expected a GPU for 32GB unified memory")
	}
	// Metal's default working-set limit is ~75% of unified memory.
	if gpu.VRAMTotalMB != 24576 {
		t.Fatalf("expected 24576 MB (75%% of 32GB), got %d", gpu.VRAMTotalMB)
	}
	if gpu.Index != 0 || gpu.Name != "Apple M2 Pro" {
		t.Fatalf("unexpected GPU entry: %+v", gpu)
	}
	if _, ok := appleSiliconGPU(0, "x"); ok {
		t.Fatal("zero memsize must not produce a GPU")
	}
}

func TestApplyVRAMHeadroom(t *testing.T) {
	caps := &Capabilities{GPUs: []GPU{
		{Index: 0, VRAMTotalMB: 24000},
		{Index: 1, VRAMTotalMB: 12000},
		{Index: 2, VRAMTotalMB: 12000},
	}}
	// Reserve 4800 MB total across 48000 MB => 10% off each GPU.
	out := ApplyVRAMHeadroom(caps, 4800)
	if got := out.TotalVRAM(); got != 48000-4800 {
		t.Fatalf("expected total %d, got %d", 48000-4800, got)
	}
	if out.GPUs[0].VRAMTotalMB != 21600 || out.GPUs[1].VRAMTotalMB != 10800 {
		t.Fatalf("expected proportional split, got %d / %d", out.GPUs[0].VRAMTotalMB, out.GPUs[1].VRAMTotalMB)
	}
	// Original caps must be untouched (returns a copy).
	if caps.GPUs[0].VRAMTotalMB != 24000 {
		t.Fatalf("ApplyVRAMHeadroom mutated the input caps")
	}
	// Zero/negative headroom is a no-op returning the same pointer.
	if ApplyVRAMHeadroom(caps, 0) != caps {
		t.Fatalf("zero headroom should be a no-op")
	}
}

func TestParseBudgetMBViaHeadroomCases(t *testing.T) {
	// Sanity for the shared budget parser used by --vram-headroom and config.
	caps := &Capabilities{GPUs: []GPU{{VRAMTotalMB: 10000}}}
	if ApplyVRAMHeadroom(caps, 100000).GPUs[0].VRAMTotalMB != 0 {
		t.Fatalf("headroom larger than VRAM should floor at 0")
	}
}

func TestApplyRAMHeadroom(t *testing.T) {
	caps := &Capabilities{RAM: RAMInfo{TotalMB: 128000, FreeMB: 100000}}
	out := ApplyRAMHeadroom(caps, 8000)
	if out.RAM.TotalMB != 120000 || out.RAM.FreeMB != 92000 {
		t.Fatalf("expected 120000/92000, got %d/%d", out.RAM.TotalMB, out.RAM.FreeMB)
	}
	if caps.RAM.TotalMB != 128000 {
		t.Fatalf("ApplyRAMHeadroom mutated the input caps")
	}
	if ApplyRAMHeadroom(caps, 0) != caps {
		t.Fatalf("zero headroom should be a no-op")
	}
	if ApplyRAMHeadroom(caps, 999999).RAM.FreeMB != 0 {
		t.Fatalf("headroom larger than RAM should floor at 0")
	}
}

func TestRAMLimitPercentSubtractsCurrentHostUsage(t *testing.T) {
	caps := &Capabilities{RAM: RAMInfo{TotalMB: 128727, FreeMB: 125239}}
	if got := RAMLimitMB(caps.RAM, 90); got != 112366 {
		t.Fatalf("90%% backend limit = %d MiB, want 112366", got)
	}
	out := ApplyRAMLimitPercent(caps, 90)
	if out.RAM.TotalMB != 112366 || out.RAM.FreeMB != 112366 {
		t.Fatalf("percent-limited RAM = %+v", out.RAM)
	}
	if caps.RAM.TotalMB != 128727 {
		t.Fatal("ApplyRAMLimitPercent mutated input")
	}
}

func TestParseNVIDIAMemory(t *testing.T) {
	out := "00000000:01:00.0, 20114, 3998\n00000000:03:00.0, 9037, 2872\n00000000:04:00.0, 9661, 2212\n"
	got := parseNVIDIAMemory(out)
	want := map[string]nvidiaMemorySample{
		"00000000:01:00.0": {UsedMB: 20114, FreeMB: 3998},
		"00000000:03:00.0": {UsedMB: 9037, FreeMB: 2872},
		"00000000:04:00.0": {UsedMB: 9661, FreeMB: 2212},
	}
	if len(got) != len(want) {
		t.Fatalf("got %v, want %v", got, want)
	}
	for k, v := range want {
		if got[k] != v {
			t.Fatalf("busID %s: got %+v, want %+v", k, got[k], v)
		}
	}
	if parseNVIDIAMemory("") != nil {
		t.Fatalf("empty output should return nil, not an empty map")
	}
}

func TestAnyMeaningfulUsage(t *testing.T) {
	idle := []GPU{{PCIBusID: "a", VRAMUsedMB: 1}, {PCIBusID: "b", VRAMUsedMB: 30}}
	if anyMeaningfulUsage(idle) {
		t.Fatalf("all-idle GPUs should not trigger the settle check")
	}
	busy := []GPU{{PCIBusID: "a", VRAMUsedMB: 1}, {PCIBusID: "b", VRAMUsedMB: 9000}}
	if !anyMeaningfulUsage(busy) {
		t.Fatalf("a GPU with real usage should trigger the settle check")
	}
}

// TestApplySettleRoundKeysByPCIBusIDNotIndex guards the exact bug this
// feature almost shipped with: after detectNVIDIA sorts GPUs by PCI bus ID
// and reassigns Index to 0..N-1, nvidia-smi's own "index" column is still its
// raw, un-resorted enumeration. Keying the settle comparison by Index instead
// of PCIBusID would silently compare the wrong devices on a box (like this
// one) where PCIe physical position doesn't match nvidia-smi's default CUDA
// enumeration order.
func TestApplySettleRoundKeysByPCIBusIDNotIndex(t *testing.T) {
	// Reassigned Index (0,1,2) deliberately does NOT match PCI bus ID sort
	// order below, mirroring a box where nvidia-smi's raw enumeration and the
	// PCI-bus-ID sort disagree.
	gpus := []GPU{
		{Index: 0, PCIBusID: "0000:04:00.0", VRAMUsedMB: 100}, // physically last by bus ID
		{Index: 1, PCIBusID: "0000:01:00.0", VRAMUsedMB: 9000},
		{Index: 2, PCIBusID: "0000:03:00.0", VRAMUsedMB: 200},
	}
	prev := busIDUsageMap(gpus)
	cur := map[string]nvidiaMemorySample{
		"0000:04:00.0": {UsedMB: 100, FreeMB: 11400},
		"0000:01:00.0": {UsedMB: 8990, FreeMB: 2510},
		"0000:03:00.0": {UsedMB: 200, FreeMB: 11300},
	}
	if !applySettleRound(gpus, prev, cur, 64) {
		t.Fatalf("expected stable within threshold, deltas were small")
	}
	for i, want := range []int{100, 8990, 200} {
		if gpus[i].VRAMUsedMB != want {
			t.Fatalf("gpu[%d] (bus %s): got %d, want %d — settle round used the wrong key", i, gpus[i].PCIBusID, gpus[i].VRAMUsedMB, want)
		}
	}
}

func TestApplySettleRoundDetectsInstability(t *testing.T) {
	gpus := []GPU{{PCIBusID: "a", VRAMUsedMB: 9000}}
	prev := busIDUsageMap(gpus)
	// A prior process's VRAM is still being reclaimed: a big drop between rounds.
	cur := map[string]nvidiaMemorySample{"a": {UsedMB: 500, FreeMB: 11000}}
	if applySettleRound(gpus, prev, cur, 64) {
		t.Fatalf("expected instability to be detected (large delta), got stable")
	}
	if gpus[0].VRAMUsedMB != 500 {
		t.Fatalf("expected the GPU reading to still be updated to the latest sample, got %d", gpus[0].VRAMUsedMB)
	}
}

// A card that own leaves out may load and unload all the time: its changing
// memory is not waited for, and an own card's still is.
func TestSettleWaitsOnlyForTheLaunchsCards(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX fake")
	}
	bin := t.TempDir()
	reads := filepath.Join(bin, "reads")
	t.Setenv("PATH", bin+string(os.PathListSeparator)+os.Getenv("PATH"))
	const moves = "$((2000 + 7000 * (n % 2)))"
	card := func(index int) func([]GPU) []GPU {
		return func(gpus []GPU) []GPU { return gpus[index : index+1] }
	}
	for _, c := range []struct {
		name  string
		card0 string // used MiB of card 0, by the number of the read
		card1 string
		first int // used MiB of card 1 at detection
		own   func([]GPU) []GPU
		reads int
	}{
		{"every card, one moves", moves, "300", 300, nil, 4},
		{"the other card moves", moves, "300", 300, card(1), 1},
		{"the other card moves, own idle", moves, "0", 0, card(1), 0},
		{"no own card", moves, "300", 300, func([]GPU) []GPU { return nil }, 0},
		{"the own card moves", "300", moves, 2000, card(1), 4},
	} {
		script := fmt.Sprintf("#!/bin/sh\necho x >> '%s'\nn=$(wc -l < '%s')\necho \"0000:01:00.0, %s, 100\"\necho \"0000:02:00.0, %s, 100\"\n", reads, reads, c.card0, c.card1)
		if err := os.WriteFile(filepath.Join(bin, "nvidia-smi"), []byte(script), 0o755); err != nil {
			t.Fatal(err)
		}
		_ = os.Remove(reads)
		gpus := []GPU{
			{Index: 0, PCIBusID: "0000:01:00.0", VRAMTotalMB: 24576, VRAMUsedMB: 2000},
			{Index: 1, PCIBusID: "0000:02:00.0", VRAMTotalMB: 24576, VRAMUsedMB: c.first},
		}
		settleGPUFreeVRAM(gpus, c.own)
		data, _ := os.ReadFile(reads)
		if got := strings.Count(string(data), "x"); got != c.reads {
			t.Errorf("%s: %d reads, want %d", c.name, got, c.reads)
		}
		if c.own != nil && gpus[0].VRAMUsedMB != 2000 {
			t.Errorf("%s: the other card's reading became %d", c.name, gpus[0].VRAMUsedMB)
		}
	}
}

func TestVRAMFreeUsesNVIDIAReservedMemory(t *testing.T) {
	gpu := GPU{VRAMTotalMB: 12282, VRAMUsedMB: 1, VRAMReservedMB: 408}
	if got := gpu.VRAMFreeMB(); got != 11873 {
		t.Fatalf("free VRAM = %d MiB, want NVIDIA-reported 11873 MiB", got)
	}
}
