package detect

import (
	"fmt"
	"regexp"
	"slices"
	"strings"

	"github.com/raketenkater/ggrun/pkg/boundexec"
)

// Reserved cards (the RESERVED_GPUS config key): cards that a launch without
// --gpus never uses. Launch and dry run (planLaunch), the TUI and the commands
// that use detected cards themselves all ask ReserveGPUs, so they agree on what
// is left.

// ReservedGPU is one entry of RESERVED_GPUS: a GPU by its UUID, which stays the
// same when the card moves to another slot, or whatever sits at a PCI address.
type ReservedGPU struct {
	Text    string // as written
	UUID    string // normalized (uuidKey); empty for a pci: entry
	Address string // canonical; empty for a UUID entry
}

var gpuUUID = regexp.MustCompile(`^(?i:GPU)-[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$`)

// ParseReservedGPUs parses a RESERVED_GPUS value; empty is no reservation.
func ParseReservedGPUs(raw string) ([]ReservedGPU, error) {
	var out []ReservedGPU
	for _, token := range strings.Split(raw, ",") {
		token = strings.TrimSpace(token)
		if token == "" {
			continue
		}
		r := ReservedGPU{Text: token}
		if gpuUUID.MatchString(token) {
			r.UUID = uuidKey(token)
		} else if len(token) > 4 && strings.EqualFold(token[:4], "pci:") {
			r.Address, _ = CanonicalPCIAddress(token[4:])
		}
		if r.UUID == "" && r.Address == "" {
			return nil, fmt.Errorf("%q is neither a GPU UUID as nvidia-smi -L prints it (GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx) nor a PCI address such as pci:0000:0c:00.0", token)
		}
		out = append(out, r)
	}
	return out, nil
}

// uuidKey is a UUID in lower case without "GPU-" and dashes.
func uuidKey(s string) string {
	s = strings.TrimPrefix(strings.ToLower(strings.TrimSpace(s)), "gpu-")
	return strings.ReplaceAll(s, "-", "")
}

// NVIDIAUUIDs maps the UUID of each card nvidia-smi reports (lower case,
// without "GPU-" and dashes) to its canonical PCI address.
func NVIDIAUUIDs() (map[string]string, error) {
	out, err := boundexec.Output(nvidiaProbeTimeout, "nvidia-smi", "--query-gpu=pci.bus_id,uuid", "--format=csv,noheader")
	if err != nil {
		return nil, err
	}
	m := map[string]string{}
	for _, line := range strings.Split(string(out), "\n") {
		bus, uuid, ok := strings.Cut(line, ",")
		if address, valid := CanonicalPCIAddress(bus); ok && valid && uuidKey(uuid) != "" {
			m[uuidKey(uuid)] = address
		}
	}
	return m, nil
}

// CardReaders are the reads ReserveGPUs takes from the host beside detection.
type CardReaders struct {
	Inventory func() []PCIDisplay
	UUIDs     func() (map[string]string, error)
}

// HostCards reads this host.
var HostCards = CardReaders{Inventory: PCIInventory, UUIDs: NVIDIAUUIDs}

// FreeGPUs is what RESERVED_GPUS leaves on this host. The zero value is a host
// on which the reservation changes nothing.
type FreeGPUs struct {
	// AMD is set when only AMD cards are left: the amdgpu cards not reserved,
	// in PCI address order.
	AMD []PCIDisplay
	// NVIDIA is set when a card is kept free and detected NVIDIA cards are
	// left: their detection indexes. Also when the kept card is an AMD card: a
	// Vulkan build without a selection opens every vendor's cards.
	NVIDIA []int
	// None says that a card is reserved and nothing ggrun could use is left.
	None bool
	// Reserved are the PCI addresses of the cards kept free.
	Reserved []string
	// Notes explain entries of RESERVED_GPUS that name no card, and NVIDIA
	// cards nvidia-smi does not report.
	Notes []string

	silent []GPU // with AMD: the NVIDIA cards when nvidia-smi reports none (Beside)
}

// Changes reports whether the reservation changes the detected card set.
func (f FreeGPUs) Changes() bool { return f.None || len(f.AMD) > 0 || len(f.NVIDIA) > 0 }

// ReserveGPUs applies a RESERVED_GPUS value to the detected GPUs and the PCI
// inventory. An empty value reads nothing. The UUIDs are read only when an
// entry is one, an NVIDIA card is present and nvidia-smi answered before.
//
// An entry that names no card fails safe. With an NVIDIA card in the machine
// that no other entry names, that card counts as the reserved one: nvidia-smi
// may be broken, or the card may have moved. Without one the card is gone, and
// a note says so. That takes a readable PCI inventory: without one, detected
// GPUs that have no address could be the reserved card, which is an error.
func ReserveGPUs(value string, caps *Capabilities, read CardReaders) (FreeGPUs, error) {
	var free FreeGPUs
	reserved, err := ParseReservedGPUs(value)
	if err != nil {
		return free, fmt.Errorf("RESERVED_GPUS: %w", err)
	}
	if len(reserved) == 0 || caps == nil {
		return free, nil
	}
	var inv []PCIDisplay
	if read.Inventory != nil {
		inv = read.Inventory()
	}
	type nvidiaCard struct {
		address string
		index   int    // detection index, -1 when nvidia-smi does not report it
		driver  string // from the inventory, for a card nvidia-smi does not report
	}
	var nvidia []nvidiaCard
	var amd []PCIDisplay
	var silent []GPU
	present := map[string]bool{}
	for _, g := range caps.GPUs {
		// Only nvidia-smi gives an address; vulkaninfo and Metal do not.
		if address, ok := CanonicalPCIAddress(g.PCIBusID); ok {
			nvidia = append(nvidia, nvidiaCard{address: address, index: g.Index})
			present[address] = true
		}
	}
	for _, d := range inv {
		switch {
		case d.Vendor == "nvidia" && !present[d.Address]:
			nvidia = append(nvidia, nvidiaCard{d.Address, -1, d.Driver})
			if d.Openable() {
				silent = append(silent, GPU{Index: len(silent), Name: d.Name, Driver: d.Driver, PCIBusID: d.Address})
			}
		case d.Vendor == "amd" && d.Driver == "amdgpu":
			amd = append(amd, d)
		}
		present[d.Address] = true
	}

	var byUUID map[string]string
	kept := map[string]bool{}
	keep := func(address string) {
		if !kept[address] {
			kept[address] = true
			free.Reserved = append(free.Reserved, address)
		}
	}
	var missing []string
	for _, r := range reserved {
		address := r.Address
		if r.UUID != "" {
			if byUUID == nil && len(nvidia) > 0 && caps.GPUStateUnknown == "" && read.UUIDs != nil {
				byUUID, _ = read.UUIDs() // no answer: the entry names no card
			}
			address = byUUID[r.UUID]
		}
		if present[address] {
			keep(address)
		} else {
			missing = append(missing, r.Text)
		}
	}
	if len(missing) > 0 {
		var suspects []string
		for _, c := range nvidia {
			if !kept[c.address] {
				keep(c.address)
				suspects = append(suspects, c.address)
			}
		}
		names := strings.Join(missing, ", ")
		if len(inv) == 0 && slices.ContainsFunc(caps.GPUs, func(g GPU) bool { _, ok := CanonicalPCIAddress(g.PCIBusID); return !ok }) {
			return FreeGPUs{}, fmt.Errorf("RESERVED_GPUS: %s was not found, and neither nvidia-smi nor the PCI inventory says which cards the detected GPUs are, so one of them could be it; repair the NVIDIA driver, or name the launch's cards with --gpus", names)
		}
		if len(suspects) > 0 {
			free.Notes = append(free.Notes, fmt.Sprintf("RESERVED_GPUS: %s was not found among the cards nvidia-smi reports, so the NVIDIA card at %s counts as reserved and is not used", names, strings.Join(suspects, ", ")))
		} else {
			free.Notes = append(free.Notes, fmt.Sprintf("RESERVED_GPUS: %s is not in this machine; going on without it", names))
		}
	}

	var left []int
	var unreported []string
	for _, c := range nvidia {
		switch {
		case kept[c.address]:
		case c.index >= 0:
			left = append(left, c.index)
		case c.driver == "nvidia":
			unreported = append(unreported, c.address)
		}
	}
	if len(left) > 0 {
		if len(kept) > 0 {
			free.NVIDIA = left
		}
		return free, nil
	}
	if len(unreported) > 0 {
		free.Notes = append(free.Notes, fmt.Sprintf("the NVIDIA card at %s is not used: nvidia-smi does not report it", strings.Join(unreported, ", ")))
	}
	for _, d := range amd {
		if !kept[d.Address] {
			free.AMD = append(free.AMD, d)
		}
	}
	free.None = len(free.AMD) == 0 && len(kept) > 0
	if !slices.ContainsFunc(nvidia, func(c nvidiaCard) bool { return c.index >= 0 }) {
		free.silent = silent
	}
	return free, nil
}

// Beside is caps for a launch on the AMD cards: they are added after the
// detected GPUs, which must be NVIDIA cards with an address. Where nvidia-smi
// reports none although the inventory shows some, those stand in without
// memory, so no index of an AMD card is ever an NVIDIA card's; what detection
// found instead (vulkaninfo's GPUs, or an unanswered probe) is dropped.
func (f FreeGPUs) Beside(caps *Capabilities) *Capabilities {
	view := *caps
	view.GPUStateUnknown = ""
	if len(f.silent) > 0 {
		view.GPUs = append([]GPU(nil), f.silent...)
	}
	return &view
}

// AMDDefault marks a hardware view whose GPUs are the AMD cards RESERVED_GPUS
// leaves for a launch without --gpus. Server is AMD_LLAMA_SERVER, the only
// backend such a launch picks by itself; empty refuses the launch.
type AMDDefault struct{ Server string }

// View is caps as a launch without --gpus sees them: caps itself when the
// reservation changes nothing, otherwise a copy with only the cards that are
// left. It is for sizing a model, not for launching: an AMD card has its PCI
// inventory name, and one whose memory is unknown (runtime-suspended) is left
// out.
func (f FreeGPUs) View(caps *Capabilities, amdServer string) *Capabilities {
	if caps == nil || !f.Changes() {
		return caps
	}
	view := *caps
	view.GPUs = nil
	if len(f.AMD) > 0 {
		view.GPUStateUnknown = "" // about NVIDIA cards only
		view.AMDDefault = &AMDDefault{Server: amdServer}
		for i, d := range f.AMD {
			if d.VRAMTotalMB > 0 {
				view.GPUs = append(view.GPUs, d.GPU(i))
			}
		}
		return &view
	}
	for _, g := range caps.GPUs {
		if slices.Contains(f.NVIDIA, g.Index) {
			view.GPUs = append(view.GPUs, g)
		}
	}
	return &view
}

// GPU is the card as a planning device with the given index.
func (d PCIDisplay) GPU(index int) GPU {
	g := GPU{
		Index: index, Name: d.Name, VRAMTotalMB: d.VRAMTotalMB, VRAMUsedMB: d.VRAMUsedMB,
		Driver: d.Driver, PCIBusID: d.Address, PCIGen: d.LinkGen, PCILanes: d.LinkWidth,
		RootLinkGen: d.RootLinkGen, RootLinkWidth: d.RootLinkWidth,
	}
	// Gen 6 stays unknown here: placement and older evidence keys read this value.
	if mbps := PCIeLinkMBps(g.PCIGen, g.PCILanes); mbps > 0 && g.PCIGen <= 5 {
		g.BandwidthMBps, g.BandwidthSource = mbps, "sysfs_link"
	}
	return g
}
