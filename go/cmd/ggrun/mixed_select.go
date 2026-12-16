package main

import (
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/raketenkater/ggrun/pkg/boundexec"
	"github.com/raketenkater/ggrun/pkg/detect"
)

// Mixed-vendor Vulkan selection: one Vulkan llama-server over NVIDIA and AMD
// cards (mixed_mode.go has the switch and the launch policy).
//
// In the mode every launch and dry run resolves its cards here: --gpus tokens
// of any form (numeric, amd:<n>, pci:<address>), --mixed-cards, or by default
// every NVIDIA card nvidia-smi reports and every amdgpu card. Each card is
// then found among the Vulkan loader's raw devices by its PCI address:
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
// is then listed under GGML_VK_VISIBLE_DEVICES=<raw indexes> and must show
// exactly the selected cards, in plan order, with vulkaninfo's names and the
// cards' totals. After load the backend's "using device" lines must name the
// planned PCI addresses (checkUsingDevices).
//
// NVIDIA cards keep their detected (nvidia-smi) indexes; AMD cards follow
// them in PCI address order, as the AMD selection does, so no index-keyed
// nvidia-smi reader can name an NVIDIA card for an AMD one.

// mixedListers are the reads the PCI resolution runs (test seams).
type mixedListers struct {
	VulkanInfo      func() (string, error)
	NvidiaUUIDs     func() (map[string]string, error)
	ListVulkanUnder func(path, visible string) (string, error)
	Displays        func() []detect.PCIDisplay
}

func launchMixedListers() mixedListers {
	return mixedListers{VulkanInfo: runVulkaninfoSummary, NvidiaUUIDs: nvidiaUUIDsByPCI, ListVulkanUnder: listVulkanOutputUnder, Displays: hostPCIDisplays}
}

func runVulkaninfoSummary() (string, error) {
	out, err := boundexec.Output(15*time.Second, "vulkaninfo", "--summary")
	if err != nil && len(out) == 0 {
		return "", fmt.Errorf("vulkaninfo --summary: %v (install vulkan-tools)", err)
	}
	return string(out), nil
}

// nvidiaUUIDsByPCI maps each NVML UUID (lower case, without "GPU-") to the
// card's canonical PCI address.
func nvidiaUUIDsByPCI() (map[string]string, error) {
	out, err := boundexec.Output(nvidiaUUIDTimeout, "nvidia-smi", "--query-gpu=pci.bus_id,uuid", "--format=csv,noheader")
	if err != nil {
		return nil, err
	}
	return parseNvidiaUUIDs(string(out)), nil
}

var nvidiaUUIDTimeout = 15 * time.Second

func parseNvidiaUUIDs(out string) map[string]string {
	m := map[string]string{}
	for _, line := range strings.Split(out, "\n") {
		parts := strings.Split(line, ",")
		if len(parts) != 2 {
			continue
		}
		pci, ok := detect.CanonicalPCIAddress(parts[0])
		uuid := normalizeVulkanUUID(parts[1])
		if ok && uuid != "" {
			m[uuid] = pci
		}
	}
	return m
}

func normalizeVulkanUUID(s string) string {
	s = strings.ToLower(strings.TrimSpace(s))
	s = strings.TrimPrefix(s, "gpu-")
	return strings.ReplaceAll(s, "-", "")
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
			if pci, ok := nvUUID[normalizeVulkanUUID(d.UUID)]; ok {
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
func vulkanRawByPCI(addresses []string, wantNVIDIA bool, bePath string, in mixedListers) ([]vulkanInfoDevice, string, []listedDevice, error) {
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

// resolveMixedSelectors resolves the cards of a mixed-vendor launch before
// the backend is known: the card list and the server binary
// (applyMixedRequestDefaults), then every token through pickSelectedCards.
// NVIDIA cards must be ones nvidia-smi reports, AMD cards amdgpu-driven with
// a known memory total; other vendors are refused. A Claude Code reviewer
// asked for by name is refused unless it is the small reviewer on a single
// AMD card; one not asked for is turned off (reviews use the main model).
func resolveMixedSelectors(req *launchRequest, caps *detect.Capabilities, displays func() []detect.PCIDisplay) (string, error) {
	var inv []detect.PCIDisplay
	if displays != nil {
		inv = displays()
	}
	note, err := applyMixedRequestDefaults(req, caps, inv)
	if err != nil {
		return "", err
	}
	flag := strings.TrimSpace(req.GPUsFlag)
	if flag == "" {
		return "", fmt.Errorf("the mixed-vendor Vulkan mode found no NVIDIA card nvidia-smi reports and no amdgpu card (GPUs: %s); name the cards with --mixed-cards <PCI address>[,<PCI address>...]", inventoryGPUList(inv))
	}
	if n := inventoryGPUVendors(inv); n < 2 && !amdOnlyInventory(inv) {
		return "", fmt.Errorf("the mixed-vendor Vulkan mode runs on a host with GPUs of more than one vendor or with AMD GPUs only; the PCI inventory shows %d vendor(s) (%s); launch without --mixed-vendor-vulkan (or set MIXED_VENDOR_VULKAN=false)", n, inventoryGPUList(inv))
	}
	selectors, err := parseGPUSelectors(flag)
	if err != nil {
		return "", fmt.Errorf("--gpus: %w", err)
	}
	picks, err := pickSelectedCards(flag, selectors, caps, inv)
	if err != nil {
		return "", err
	}
	replace := !inventoryHasNVIDIA(inv)
	sel := &vendorSelection{Flag: flag, Mixed: true, Replace: replace}
	for _, p := range picks {
		d := p.display
		dev := vendorDevice{Display: d, Token: p.token, Host: -1}
		switch d.Vendor {
		case "nvidia":
			if p.detected < 0 {
				return "", fmt.Errorf("--gpus %s: the NVIDIA card at %s is not among the GPUs nvidia-smi reports", flag, d.Address)
			}
			dev.Host = p.detected
		case "amd":
			if d.Driver != "amdgpu" {
				return "", fmt.Errorf("--gpus %s: the AMD card at %s is driven by %s, not amdgpu", flag, d.Address, driverOrNone(d.Driver))
			}
			if d.VRAMTotalMB <= 0 {
				return "", amdMemoryUnknownError(flag, d)
			}
		default:
			return "", fmt.Errorf("--gpus %s: the card at %s is a %s GPU; the mixed-vendor mode takes NVIDIA and AMD cards", flag, d.Address, vendorLabel(d.Vendor))
		}
		sel.Devices = append(sel.Devices, dev)
	}
	if caps != nil {
		byAddress := map[string]detect.PCIDisplay{}
		for _, d := range inv {
			byAddress[d.Address] = d
		}
		for _, g := range caps.GPUs {
			address, ok := detect.CanonicalPCIAddress(g.PCIBusID)
			if replace && !ok {
				continue
			}
			if d, found := byAddress[address]; !ok || !found || d.Vendor != "nvidia" {
				return "", fmt.Errorf("--gpus %s: detected GPU %d (%s) is not an NVIDIA card nvidia-smi reports with a PCI address, so AMD cards cannot be added beside it", flag, g.Index, g.Name)
			}
		}
	}
	req.vendorSelection = sel
	if req.ClaudeCode && !req.ClaudeReviewerDisabled && !mixedQwen2BReviewer(req) {
		if req.ClaudeReviewerOverride != "" {
			req.vendorSelection = nil
			return "", fmt.Errorf("--gpus %s: the mixed-vendor mode runs the separate Claude Code reviewer only as --claude-reviewer qwen2b; otherwise use --claude-reviewer off", flag)
		}
		// Not asked for by name (a TUI or remote-server launch): reviews go
		// through the main model, as with --claude-reviewer off.
		req.ClaudeReviewerDisabled = true
		note = joinNotes(note, "Claude Code reviewer off (reviews use the main model)")
	}
	if note != "" {
		note = "mixed mode: " + note
	}
	return note, nil
}

func joinNotes(a, b string) string {
	if a == "" {
		return b
	}
	if b == "" {
		return a
	}
	return a + "; " + b
}

// mixedQwen2BReviewer reports a mixed launch that asked for the small
// Qwen3.5-2B reviewer. The planner seats it on one of the selected cards
// together with the model's fit, and it runs there through the selection's
// own Vulkan devices (claude_auto.go).
func mixedQwen2BReviewer(req *launchRequest) bool {
	if req == nil {
		return false
	}
	sel := req.vendorSelection
	return req.ClaudeReviewerOverride == claudeReviewerQwen2B && sel != nil && sel.Mixed && len(sel.Devices) > 0
}

// mixedReviewerSeats lists the selected cards the reviewer may sit on, by
// their launch GPU index; cards the backend has not listed yet are left out.
func mixedReviewerSeats(sel *vendorSelection) []int {
	var seats []int
	for _, d := range sel.Devices {
		if d.Host >= 0 && d.Row != "" {
			seats = append(seats, d.Host)
		}
	}
	return seats
}

// applyMixedSelection resolves the mixed selection on the launch's backend:
// raw Vulkan indexes by PCI address, the backend's listing under them, the
// launch's GPU list and the visibility. Any doubt refuses the launch.
func applyMixedSelection(req *launchRequest, be *backendInfo, caps *detect.Capabilities, in mixedListers) (*detect.Capabilities, string, error) {
	sel := req.vendorSelection
	if be == nil || be.IsIK || strings.EqualFold(be.Dialect, "ik_llama") || strings.EqualFold(be.Dialect, "metal") {
		return nil, "", fmt.Errorf("--gpus %s: the mixed-vendor mode needs a mainline llama.cpp Vulkan build; pass its llama-server with --server-bin", sel.Flag)
	}
	// Host indexes: NVIDIA keeps its detected index, AMD follows in PCI order.
	base := 0
	if caps != nil && !sel.Replace {
		for _, g := range caps.GPUs {
			if g.Index >= base {
				base = g.Index + 1
			}
		}
	}
	var amd []int
	wantNVIDIA := false
	for k, d := range sel.Devices {
		if d.Display.Vendor == "amd" {
			amd = append(amd, k)
		} else {
			wantNVIDIA = true
		}
	}
	sort.Slice(amd, func(i, j int) bool { return sel.Devices[amd[i]].Display.Address < sel.Devices[amd[j]].Display.Address })
	for n, k := range amd {
		sel.Devices[k].Host = base + n
	}
	sort.SliceStable(sel.Devices, func(i, j int) bool { return sel.Devices[i].Host < sel.Devices[j].Host })

	addresses := make([]string, len(sel.Devices))
	for k, d := range sel.Devices {
		addresses[k] = d.Display.Address
	}
	raws, value, listed, err := vulkanRawByPCI(addresses, wantNVIDIA, be.Path, in)
	if err != nil {
		return nil, "", fmt.Errorf("--gpus %s: %v", sel.Flag, err)
	}
	detectedTotal := map[int]int{}
	if caps != nil {
		for _, g := range caps.GPUs {
			detectedTotal[g.Index] = g.VRAMTotalMB
		}
	}
	for k, d := range sel.Devices {
		l := listed[k]
		want := d.Display.VRAMTotalMB
		if d.Display.Vendor == "nvidia" {
			want = detectedTotal[d.Host]
		}
		if l.Index != k || !strings.EqualFold(strings.TrimSpace(l.Name), strings.TrimSpace(raws[k].Name)) || want <= 0 || !admissionTotalMatches(l.TotalMB, want) {
			return nil, "", fmt.Errorf("--gpus %s: under %s=%s the backend's Vulkan%d is %s (%d MiB); the plan expects %s at %s (%d MiB) there",
				sel.Flag, vulkanVisibleDevicesKey, value, l.Index, l.Name, l.TotalMB, raws[k].Name, d.Display.Address, want)
		}
		sel.Devices[k].Row = "Vulkan" + strconv.Itoa(k)
		sel.Devices[k].Name, sel.Devices[k].TotalMB = l.Name, l.TotalMB
	}
	sel.Dialect, sel.VisKey, sel.VisValue, sel.Unset = "vulkan", vulkanVisibleDevicesKey, value, nil

	var next detect.Capabilities
	if caps != nil {
		next = *caps
	}
	next.GPUs = append([]detect.GPU(nil), next.GPUs...)
	if sel.Replace {
		next.GPUs = nil
	}
	hosts := make([]string, 0, len(sel.Devices))
	for _, d := range sel.Devices {
		hosts = append(hosts, strconv.Itoa(d.Host))
		if d.Display.Vendor == "nvidia" {
			for i := range next.GPUs {
				if next.GPUs[i].Index == d.Host {
					// The backend's own name, so its listing and rows match.
					next.GPUs[i].Name = d.Name
				}
			}
			continue
		}
		next.GPUs = append(next.GPUs, vendorDeviceGPU(d))
	}
	req.GPUsFlag = strings.Join(hosts, ",")
	be.Dialect = "vulkan"

	lines := make([]string, 0, len(sel.Devices))
	for k, d := range sel.Devices {
		free, source := mixedPlannedVRAM(d, next.GPUs)
		lines = append(lines, fmt.Sprintf("%s = %s at %s (raw Vulkan %d by %s, GPU %d, listed %d MiB; plans with %d MiB = %.1f GiB free from %s)",
			d.Row, d.Name, d.Display.Address, raws[k].Raw, raws[k].How, d.Host, d.TotalMB, free, float64(free)/1024, source))
	}
	return &next, fmt.Sprintf("mixed-vendor Vulkan selection: %s; %s=%s; the backend's \"using device\" lines are checked against these PCI addresses after load",
		strings.Join(lines, ", "), vulkanVisibleDevicesKey, value), nil
}

// mixedPlannedVRAM is the free memory the plan uses for one selected card and
// where it comes from. An amdgpu card is planned from sysfs
// mem_info_vram_total - mem_info_vram_used: the whole card, also when its
// firmware's CPU-visible window (mem_info_vis_vram_total) is smaller and the
// Vulkan driver splits the card into two device-local heaps.
func mixedPlannedVRAM(d vendorDevice, gpus []detect.GPU) (int, string) {
	for _, g := range gpus {
		if g.Index != d.Host {
			continue
		}
		if d.Display.Vendor == "nvidia" {
			return g.VRAMFreeMB(), "nvidia-smi"
		}
		source := fmt.Sprintf("sysfs mem_info_vram_total %d - mem_info_vram_used %d MiB", g.VRAMTotalMB, g.VRAMUsedMB)
		if vis := d.Display.VisVRAMTotalMB; vis > 0 && vis < d.Display.VRAMTotalMB {
			source += fmt.Sprintf("; CPU-visible window %d MiB, the whole card is planned", vis)
		}
		return g.VRAMFreeMB(), source
	}
	return 0, "no reading"
}
