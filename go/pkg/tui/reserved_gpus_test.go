package tui

import (
	"strings"
	"testing"

	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/detect"
)

// With RESERVED_GPUS leaving only AMD cards, the session shows and sizes for
// those cards and says which backend a launch uses; a configured backend is
// not sent as a typed --backend, which would replace that one.
func TestReservedGPUsInTheSession(t *testing.T) {
	modelPath := isolatedModelDir(t)
	t.Cleanup(func() { SetHardwareRestriction("", false) })
	const nvidia, amd0, amd1 = "0000:0a:00.0", "0000:19:00.0", "0000:1a:00.0"
	caps := &detect.Capabilities{OS: "linux", CPU: detect.CPUInfo{Cores: 8}, RAM: detect.RAMInfo{TotalMB: 65536, FreeMB: 60000},
		GPUs: []detect.GPU{{Name: "NVIDIA GeForce RTX 3060", VRAMTotalMB: 12288, PCIBusID: "00000000:0A:00.0"}}}
	read := detect.CardReaders{Inventory: func() []detect.PCIDisplay {
		return []detect.PCIDisplay{
			{Address: nvidia, Vendor: "nvidia", Driver: "nvidia"},
			{Address: amd0, Vendor: "amd", Driver: "amdgpu", Name: "AMD Test", VRAMTotalMB: 32768},
			{Address: amd1, Vendor: "amd", Driver: "amdgpu", Name: "AMD Test", VRAMTotalMB: 32768},
		}
	}}
	set := func(change func(*config.Config)) {
		t.Helper()
		cfg, err := config.Load()
		if err != nil {
			t.Fatal(err)
		}
		change(cfg)
		if err := cfg.Save(); err != nil {
			t.Fatal(err)
		}
	}

	if got := unreservedHardware(caps, read); got != caps {
		t.Error("without RESERVED_GPUS the hardware changed")
	}
	set(func(c *config.Config) { c.ReservedGPUs, c.AMDLlamaServer = "pci:"+nvidia, "/opt/amd/llama-server" })
	for _, restrict := range []struct {
		gpus string
		cpu  bool
	}{{"0", false}, {"", true}} {
		SetHardwareRestriction(restrict.gpus, restrict.cpu)
		if got := unreservedHardware(caps, read); got != caps {
			t.Errorf("opened with --gpus %q, --cpu %v: the reservation applied", restrict.gpus, restrict.cpu)
		}
	}
	SetHardwareRestriction("", false)
	set(func(c *config.Config) { _ = c.SetOption("CPU_ONLY", "on", "config") })
	if got := unreservedHardware(caps, read); len(got.GPUs) != 0 {
		t.Errorf("CPU_ONLY=on leaves the cards %v", got.GPUs)
	}
	set(func(c *config.Config) { _ = c.SetOption("CPU_ONLY", "auto", "config") })
	view := unreservedHardware(caps, read)
	if got := hwSummary(view); !strings.Contains(got, "2 x AMD Test 32G") || strings.Contains(got, "RTX") {
		t.Errorf("header %q", got)
	}

	m := InitialModel()
	m.caps, m.backend, m.width = view, "vulkan", 160
	m.models = []ModelItem{{Name: "tiny", Path: modelPath}}
	m.selectedModel = 0
	if got := strings.Join(m.buildLaunchRequest().LaunchArgs(), " "); strings.Contains(got, "vulkan") || strings.Contains(got, "--gpus") {
		t.Errorf("launch arguments %q", got)
	}
	if got := m.viewModelConfig(); !strings.Contains(got, "AMD_LLAMA_SERVER /opt/amd/llama-server") {
		t.Errorf("the launch screen does not name the backend:\n%s", got)
	}
	m.caps = view
	view.AMDDefault.Server = ""
	if got := m.viewModelConfig(); !strings.Contains(got, "set AMD_LLAMA_SERVER") {
		t.Errorf("the launch screen does not say what is missing:\n%s", got)
	}
	m.caps = caps
	if got := strings.Join(m.buildLaunchRequest().LaunchArgs(), " "); !strings.Contains(got, "--backend vulkan") {
		t.Errorf("without the reservation the configured backend is not sent: %q", got)
	}
}

// Identical cards are one entry; the entry of a detected card is unchanged.
func TestHardwareSummaryGroupsAMDCards(t *testing.T) {
	gpus := []detect.GPU{{Name: "A", VRAMTotalMB: 32768}, {Name: "A", VRAMTotalMB: 32768}, {Name: "B", VRAMTotalMB: 16384}, {Name: "A", VRAMTotalMB: 32768}}
	caps := &detect.Capabilities{GPUs: gpus, AMDDefault: &detect.AMDDefault{}}
	if got := hwSummary(caps); !strings.HasPrefix(got, "2 x A 32G + 1 x B 16G + 1 x A 32G · ") {
		t.Errorf("AMD cards: %q", got)
	}
	caps.AMDDefault = nil
	if got := hwSummary(caps); !strings.HasPrefix(got, "A 32G + A 32G + B 16G + A 32G · ") {
		t.Errorf("detected cards: %q", got)
	}
}
