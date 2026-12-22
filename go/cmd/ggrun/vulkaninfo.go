package main

import (
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/raketenkater/ggrun/pkg/boundexec"
	"github.com/raketenkater/ggrun/pkg/detect"
)

// Finding cards among the Vulkan loader's raw devices by PCI address:
//   - `vulkaninfo --summary` lists the raw devices (GPU<n> is the index
//     GGML_VK_VISIBLE_DEVICES takes) with vendor, driver and device UUID;
//   - an NVIDIA device's UUID is the NVML UUID, which nvidia-smi maps to its
//     PCI address; when no UUID matches and the host has exactly one NVIDIA
//     card and one NVIDIA Vulkan device, they are paired;
//   - a RADV device's UUID is its PCI domain, bus, device and function as four
//     little-endian 32-bit words (Mesa ac_compute_device_uuid); the address
//     must be an amdgpu card of the inventory with the same device id;
//   - any other device has no address and cannot be selected.
// A card that matches no raw device or more than one is refused. The backend
// is then listed under GGML_VK_VISIBLE_DEVICES=<raw indexes>; the callers
// (vulkan_pci_order.go, selectOnVulkanByPCI) check that it shows exactly their
// cards.

// vulkanPCIListers are the reads the PCI resolution runs (test seams).
type vulkanPCIListers struct {
	VulkanInfo      func() (string, error)
	NvidiaUUIDs     func() (map[string]string, error)
	ListVulkanUnder func(path, visible string) (string, error)
	Displays        func() []detect.PCIDisplay
}

func launchVulkanPCIListers() vulkanPCIListers {
	return vulkanPCIListers{VulkanInfo: runVulkaninfoSummary, NvidiaUUIDs: detect.NVIDIAUUIDs, ListVulkanUnder: listVulkanOutputUnder, Displays: hostPCIDisplays}
}

func runVulkaninfoSummary() (string, error) {
	out, err := boundexec.Output(15*time.Second, "vulkaninfo", "--summary")
	if err != nil && len(out) == 0 {
		return "", fmt.Errorf("vulkaninfo --summary: %v (install vulkan-tools)", err)
	}
	return string(out), nil
}

// vulkanInfoDevice is one physical device of `vulkaninfo --summary`; Raw is
// its index in the loader's list.
type vulkanInfoDevice struct {
	Raw        int
	Name       string
	VendorID   string
	DeviceID   string
	DeviceType string
	DriverID   string
	DriverName string
	UUID       string
	PCI        string // canonical, "" when unknown
	How        string // how PCI was found
}

var vulkaninfoGPUHeader = regexp.MustCompile(`^GPU(\d+):\s*$`)

// parseVulkaninfoSummary reads the "Devices:" blocks of vulkaninfo
// --summary. A repeated or out-of-order index makes the listing unusable.
func parseVulkaninfoSummary(out string) ([]vulkanInfoDevice, error) {
	var devs []vulkanInfoDevice
	cur := -1
	for _, raw := range strings.Split(out, "\n") {
		line := strings.TrimSpace(raw)
		if m := vulkaninfoGPUHeader.FindStringSubmatch(line); m != nil {
			n, _ := strconv.Atoi(m[1])
			if n != len(devs) {
				return nil, fmt.Errorf("vulkaninfo lists GPU%d where GPU%d was expected", n, len(devs))
			}
			devs = append(devs, vulkanInfoDevice{Raw: n})
			cur = n
			continue
		}
		if cur < 0 {
			continue
		}
		if !strings.HasPrefix(raw, "\t") && !strings.HasPrefix(raw, " ") {
			// A section header or the end of the device blocks.
			cur = -1
			continue
		}
		key, value, ok := strings.Cut(line, "=")
		if !ok {
			continue
		}
		key, value = strings.TrimSpace(key), strings.TrimSpace(value)
		d := &devs[cur]
		switch key {
		case "deviceName":
			d.Name = value
		case "vendorID":
			d.VendorID = strings.ToLower(value)
		case "deviceID":
			d.DeviceID = strings.ToLower(value)
		case "deviceType":
			d.DeviceType = value
		case "driverID":
			d.DriverID = value
		case "driverName":
			d.DriverName = value
		case "deviceUUID":
			d.UUID = value
		}
	}
	if len(devs) == 0 {
		return nil, fmt.Errorf("vulkaninfo --summary lists no Vulkan device")
	}
	return devs, nil
}

// radvPCIAddress decodes a RADV device UUID: domain, bus, device and
// function as four little-endian uint32 words. An all-zero or out-of-range
// value has no address.
func radvPCIAddress(uuid string) (string, bool) {
	b, err := hex.DecodeString(strings.ReplaceAll(strings.TrimSpace(uuid), "-", ""))
	if err != nil || len(b) != 16 {
		return "", false
	}
	domain := binary.LittleEndian.Uint32(b[0:4])
	bus := binary.LittleEndian.Uint32(b[4:8])
	dev := binary.LittleEndian.Uint32(b[8:12])
	fn := binary.LittleEndian.Uint32(b[12:16])
	if domain > 0xffff || bus > 0xff || dev > 0x1f || fn > 7 || domain|bus|dev|fn == 0 {
		return "", false
	}
	return fmt.Sprintf("%04x:%02x:%02x.%x", domain, bus, dev, fn), true
}

func isRADV(d vulkanInfoDevice) bool {
	if d.DriverID == "" && d.DriverName == "" {
		// An older vulkaninfo without driver fields: RADV names its devices
		// "<name> (RADV <chip>)".
		return strings.Contains(d.Name, "(RADV ")
	}
	return strings.Contains(strings.ToUpper(d.DriverID), "MESA_RADV") || strings.EqualFold(d.DriverName, "radv")
}

// vulkanVendor is the device's PCI vendor id, from vendorID or, when
// vulkaninfo printed none, from the name.
func vulkanVendor(d vulkanInfoDevice) string {
	if d.VendorID != "" {
		return d.VendorID
	}
	switch {
	case strings.HasPrefix(d.Name, "NVIDIA "):
		return "0x10de"
	case strings.Contains(d.Name, "(RADV "):
		return "0x1002"
	}
	return ""
}

// resolveVulkanPCI fills PCI and How for every device it can place.
func resolveVulkanPCI(devs []vulkanInfoDevice, inv []detect.PCIDisplay, nvUUID map[string]string) []vulkanInfoDevice {
	out := append([]vulkanInfoDevice(nil), devs...)
	byAddress := map[string]detect.PCIDisplay{}
	nvidiaCards := 0
	for _, d := range inv {
		byAddress[d.Address] = d
		if d.Vendor == "nvidia" && d.Driver == "nvidia" {
			nvidiaCards++
		}
	}
	var unmatchedNV []int
	nvVulkan := 0
	for i := range out {
		d := &out[i]
		switch vulkanVendor(*d) {
		case "0x10de":
			nvVulkan++
			if pci, ok := nvUUID[detect.UUIDKey(d.UUID)]; ok {
				if c, found := byAddress[pci]; found && c.Vendor == "nvidia" {
					d.PCI, d.How = pci, "nvml-uuid"
					continue
				}
			}
			unmatchedNV = append(unmatchedNV, i)
		case "0x1002":
			if !isRADV(*d) {
				continue
			}
			pci, ok := radvPCIAddress(d.UUID)
			if !ok {
				continue
			}
			c, found := byAddress[pci]
			if found && c.Vendor == "amd" && c.Driver == "amdgpu" && (d.DeviceID == "" || strings.EqualFold(c.DeviceID, d.DeviceID)) {
				d.PCI, d.How = pci, "radv-uuid"
			}
		}
	}
	// One NVIDIA card and one NVIDIA Vulkan device: they are the same card.
	if len(unmatchedNV) == 1 && nvVulkan == 1 && nvidiaCards == 1 {
		for _, c := range inv {
			if c.Vendor == "nvidia" && c.Driver == "nvidia" {
				out[unmatchedNV[0]].PCI, out[unmatchedNV[0]].How = c.Address, "only-nvidia-card"
			}
		}
	}
	return out
}

func describeVulkanInfo(devs []vulkanInfoDevice) string {
	parts := make([]string, 0, len(devs))
	for _, d := range devs {
		pci := d.PCI
		if pci == "" {
			pci = "PCI unknown"
		}
		parts = append(parts, fmt.Sprintf("raw %d %s (%s)", d.Raw, d.Name, pci))
	}
	return strings.Join(parts, ", ")
}

// vulkanRawByPCI finds each address among the Vulkan loader's raw devices
// (vulkaninfo plus NVML UUIDs when an NVIDIA card is asked for) and lists the
// backend under GGML_VK_VISIBLE_DEVICES set to their raw indexes. It returns
// the raw devices in the order of addresses, that value and the listing; the
// caller checks names and totals. The listing must show as many devices as
// addresses were asked for.
func vulkanRawByPCI(addresses []string, wantNVIDIA bool, bePath string, in vulkanPCIListers) ([]vulkanInfoDevice, string, []listedDevice, error) {
	if in.VulkanInfo == nil || in.ListVulkanUnder == nil {
		return nil, "", nil, fmt.Errorf("the Vulkan device listings are not available")
	}
	info, err := in.VulkanInfo()
	if err != nil {
		return nil, "", nil, err
	}
	devs, err := parseVulkaninfoSummary(info)
	if err != nil {
		return nil, "", nil, err
	}
	var inv []detect.PCIDisplay
	if in.Displays != nil {
		inv = in.Displays()
	}
	nv := map[string]string{}
	if wantNVIDIA && in.NvidiaUUIDs != nil {
		if m, err := in.NvidiaUUIDs(); err == nil {
			nv = m
		}
	}
	devs = resolveVulkanPCI(devs, inv, nv)
	raws := make([]vulkanInfoDevice, len(addresses))
	for k, address := range addresses {
		var match []vulkanInfoDevice
		for _, v := range devs {
			if v.PCI == address {
				match = append(match, v)
			}
		}
		switch len(match) {
		case 1:
			raws[k] = match[0]
		case 0:
			return nil, "", nil, fmt.Errorf("no Vulkan device resolves to %s (vulkaninfo: %s)", address, describeVulkanInfo(devs))
		default:
			return nil, "", nil, fmt.Errorf("%d Vulkan devices resolve to %s (two drivers expose the card; pin one with VK_DRIVER_FILES) (vulkaninfo: %s)", len(match), address, describeVulkanInfo(devs))
		}
	}
	indices := make([]string, len(raws))
	for k, r := range raws {
		indices[k] = strconv.Itoa(r.Raw)
	}
	value := strings.Join(indices, ",")
	out, err := in.ListVulkanUnder(bePath, value)
	if err != nil {
		return nil, "", nil, fmt.Errorf("the backend's listing under %s=%s failed: %v", vulkanVisibleDevicesKey, value, err)
	}
	listed := parseVulkanDeviceList(out)
	if len(listed) != len(addresses) {
		return nil, "", nil, fmt.Errorf("the backend lists %d Vulkan devices under %s=%s, the selection has %d", len(listed), vulkanVisibleDevicesKey, value, len(addresses))
	}
	return raws, value, listed, nil
}
