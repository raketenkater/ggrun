package main

import (
	"fmt"
	"strings"
	"testing"

	"github.com/raketenkater/ggrun/pkg/detect"
)

// A synthetic host: one NVIDIA card, two AMD cards of one model with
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

func mxListers(seen *[]string) vulkanPCIListers {
	return vulkanPCIListers{
		VulkanInfo: func() (string, error) { return mxSummary, nil },
		NvidiaUUIDs: func() (map[string]string, error) {
			return map[string]string{detect.UUIDKey("GPU-" + mxNVID): mxNV}, nil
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
	nv := map[string]string{detect.UUIDKey("GPU-" + mxNVID): mxNV}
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

// vulkanRawByPCI finds the cards in the order asked for and lists the backend
// once, under their raw indexes only; every doubt is an error.
func TestVulkanRawByPCI(t *testing.T) {
	for _, c := range []struct {
		addresses []string
		value     string
	}{
		{[]string{mxNV}, "0"},
		{[]string{mxAMD2, mxAMD1}, "2,1"},
		{[]string{mxNV, mxAMD2}, "0,2"},
	} {
		var seen []string
		raws, value, listed, err := vulkanRawByPCI(c.addresses, true, "/x/llama-server", mxListers(&seen))
		if err != nil || value != c.value || len(seen) != 1 || seen[0] != c.value || len(listed) != len(c.addresses) {
			t.Fatalf("%v: value %q listings %v listed %+v err %v", c.addresses, value, seen, listed, err)
		}
		for k, address := range c.addresses {
			if raws[k].PCI != address || raws[k].Name != listed[k].Name {
				t.Errorf("%v: device %d is %+v, listed %+v", c.addresses, k, raws[k], listed[k])
			}
		}
	}
	info := func(text string, err error) func() (string, error) {
		return func() (string, error) { return text, err }
	}
	for _, c := range []struct {
		name, want string
		change     func(*vulkanPCIListers)
	}{
		{"two drivers expose the card", "2 Vulkan devices resolve", func(l *vulkanPCIListers) {
			l.VulkanInfo = info(mxSummary+"GPU4:\n\tvendorID = 0x1002\n\tdeviceID = 0x66a1\n\tdeviceName = AMD Test GPU A (RADV TEST)\n\tdriverID = DRIVER_ID_MESA_RADV\n\tdeviceUUID = 00000000-0300-0000-0000-000000000000\n", nil)
		}},
		{"no vulkaninfo", "vulkan-tools", func(l *vulkanPCIListers) {
			l.VulkanInfo = info("", fmt.Errorf("vulkaninfo --summary: not found (install vulkan-tools)"))
		}},
		{"an AMDVLK-only host", "no Vulkan device resolves to " + mxAMD1, func(l *vulkanPCIListers) {
			l.VulkanInfo = info(strings.ReplaceAll(strings.ReplaceAll(mxSummary, "DRIVER_ID_MESA_RADV", "DRIVER_ID_AMD_OPEN_SOURCE"), "= radv", "= AMD open-source driver"), nil)
		}},
		{"another device count", "the selection has 1", func(l *vulkanPCIListers) {
			l.ListVulkanUnder = func(string, string) (string, error) {
				return "  Vulkan0: " + mxRawName["1"] + "\n  Vulkan1: " + mxRawName["2"] + "\n", nil
			}
		}},
	} {
		var seen []string
		l := mxListers(&seen)
		c.change(&l)
		if _, _, _, err := vulkanRawByPCI([]string{mxAMD1}, false, "/x/llama-server", l); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v, want %q", c.name, err, c.want)
		}
	}
}
