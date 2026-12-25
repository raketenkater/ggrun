package main

import (
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"

	"github.com/raketenkater/ggrun/pkg/backends"
	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
	"github.com/raketenkater/ggrun/pkg/server"
)

// The default cards of a launch: RESERVED_GPUS names cards that a launch
// without --gpus never uses. When only AMD cards are left, plain `ggrun
// <model>` runs on them with the llama-server AMD_LLAMA_SERVER names, exactly
// as if their pci: selectors and that --server-bin had been typed.

// selectDefaultGPUs applies RESERVED_GPUS to a launch or dry run without --gpus
// and --cpu, before the selectors are resolved. It writes the selection and
// the backend into req and returns the hardware view to plan on and the lines
// to print. With a typed selection, or without RESERVED_GPUS, it reads and
// changes nothing.
func selectDefaultGPUs(req *launchRequest, cfg *config.Config, caps *detect.Capabilities, read detect.CardReaders) (*detect.Capabilities, []string, error) {
	free, err := freeGPUs(cfg, req.GPUsFlag, req.CPUMode, caps, read)
	if err != nil {
		return nil, nil, err
	}
	notes := free.Notes
	switch {
	case free.None:
		return nil, notes, fmt.Errorf("RESERVED_GPUS leaves no GPU for this launch%s; name its cards with --gpus, or use --cpu", reservedCards(free, " (it keeps %s free)"))
	case len(free.NVIDIA) > 0:
		req.GPUsFlag, req.reservedDefault, req.keptFree = joinInts(free.NVIDIA), true, free.Reserved
		return caps, append(notes, "using GPU "+req.GPUsFlag+reservedCards(free, "; RESERVED_GPUS keeps %s free (use it with --gpus)")), nil
	case len(free.AMD) == 0:
		return caps, notes, nil
	}

	addresses, tokens := make([]string, len(free.AMD)), make([]string, len(free.AMD))
	for i, d := range free.AMD {
		addresses[i], tokens[i] = d.Address, "pci:"+d.Address
	}
	cards := strings.Join(addresses, ", ")
	engine := "backend " + req.Backend + " (--backend)"
	switch {
	case req.ServerBinExplicit:
		engine = req.ServerBin + " (--server-bin)"
	case req.BackendExplicit && userExplicitBackendFlag(req, "--backend"):
	default:
		// BACKEND and LLAMA_SERVER are the choice for the other cards.
		bin := strings.TrimSpace(cfg.AMDLlamaServer)
		if err := amdServerError(bin); err != nil {
			return nil, notes, fmt.Errorf("without --gpus this launch runs on the AMD cards at %s (RESERVED_GPUS), and %w", cards, err)
		}
		req.ServerBin, req.ServerBinExplicit, req.amdDefaultServer = bin, true, true
		engine = bin + " (AMD_LLAMA_SERVER)"
	}
	if req.ClaudeCode && !req.ClaudeReviewerDisabled && (req.ClaudeReviewerOverride == "" || savedReviewer(req)) {
		// A reviewer typed by name is refused with the selection.
		req.ClaudeReviewerDisabled = true
		notes = append(notes, "Claude Code reviewer off (reviews use the main model): it is not supported beside an AMD selection yet")
	}
	line := fmt.Sprintf("using the AMD cards at %s with %s", cards, engine) + reservedCards(free, "; RESERVED_GPUS keeps %s free (use it with --gpus)")
	req.GPUsFlag, req.reservedDefault, req.keptFree = strings.Join(tokens, ","), true, free.Reserved
	detect.EnableAMD()
	return free.Beside(caps), append(notes, line), nil
}

// freeGPUs is what RESERVED_GPUS leaves for a command line with this --gpus and
// --cpu; the zero value when one was typed or the key is not set.
func freeGPUs(cfg *config.Config, gpus string, cpuOnly bool, caps *detect.Capabilities, read detect.CardReaders) (detect.FreeGPUs, error) {
	if cfg == nil || cpuOnly || strings.TrimSpace(gpus) != "" {
		return detect.FreeGPUs{}, nil
	}
	return detect.ReserveGPUs(cfg.ReservedGPUs, caps, read)
}

// A Vulkan listing prints names and totals but no addresses, its numbers are the
// loader's, and a build without a selection opens the cards of every vendor. So
// when RESERVED_GPUS chose a launch's cards they are found by PCI address before
// anything starts. Names are enough only while no card that is kept free could
// pass for one of them. A typed --gpus keeps the name match.

// proveDefaultVulkan finds the NVIDIA cards RESERVED_GPUS left among a Vulkan
// backend's devices and stores the checked GGML_VK_VISIBLE_DEVICES value in
// req.vulkanVisible; it refuses when it cannot. A build whose path does not say
// Vulkan is asked for its devices first. The AMD cards' step is selectOnVulkan.
func proveDefaultVulkan(req *launchRequest, be *backendInfo, caps *detect.Capabilities, in planInputs) (note string, err error) {
	if len(req.keptFree) == 0 || req.vendorSelection != nil || be == nil {
		return "", nil
	}
	refuse := func(why string) error {
		return fmt.Errorf("RESERVED_GPUS keeps %s free, but %s; use a CUDA build without Vulkan, or name the launch's cards with --gpus", strings.Join(req.keptFree, ", "), why)
	}
	if !be.IsIK && strings.EqualFold(backendDialect(be), "llama") && in.ListUnderEnv != nil {
		// A CUDA build sees only the launch's cards while it lists.
		out, _ := in.ListUnderEnv(be.Path, server.OverrideEnv(vulkanListingEnv("", false), []string{"CUDA_DEVICE_ORDER=PCI_BUS_ID", "CUDA_VISIBLE_DEVICES=" + req.GPUsFlag}))
		vulkan, other := countListedDevices(out)
		if vulkan > 0 && other > 0 {
			return "", refuse(be.Path + " opens the cards through Vulkan as well")
		}
		if vulkan > 0 {
			be.Dialect = "vulkan"
		}
	}
	if !vulkanDeviceOrderApplies(be, caps) {
		return "", nil
	}
	in.VulkanPCI.Displays = in.Cards.Inventory
	_, value, note, err := vulkanOrderByPCI(req, be, caps, in.VulkanPCI)
	if err != nil && in.ListVulkanUnder != nil && !keptNVIDIATwin(req, caps, in.Cards.Inventory) {
		listed, listErr := in.ListVulkan(be.Path)
		if listErr != nil {
			return "", refuse(listErr.Error())
		}
		value, err = checkedVulkanOrder(req, caps, listed, func(visible string) (string, error) { return in.ListVulkanUnder(be.Path, visible) })
		note = "Vulkan devices selected by name and memory; no card kept free has the same name"
	}
	if err != nil {
		return "", refuse(fmt.Sprintf("the other cards could not be found for certain among the Vulkan devices (%v)", err))
	}
	req.vulkanVisible = value
	return note, nil
}

// keptNVIDIATwin reports whether a card kept free could pass for one of the
// launch's NVIDIA cards in a Vulkan listing: it has the same name, or
// nvidia-smi does not report it although a driver is bound to it.
func keptNVIDIATwin(req *launchRequest, caps *detect.Capabilities, inventory func() []detect.PCIDisplay) bool {
	var inv []detect.PCIDisplay
	if inventory != nil {
		inv = inventory()
	}
	own := selectedGPUs(req.GPUsFlag, false, caps.GPUs)
	return slices.ContainsFunc(req.keptFree, func(address string) bool {
		for _, g := range caps.GPUs {
			if a, _ := detect.CanonicalPCIAddress(g.PCIBusID); a == address {
				return slices.ContainsFunc(own, func(o detect.GPU) bool {
					return strings.EqualFold(strings.TrimSpace(o.Name), strings.TrimSpace(g.Name))
				})
			}
		}
		return slices.ContainsFunc(inv, func(d detect.PCIDisplay) bool {
			return d.Address == address && d.Vendor == "nvidia" && d.Openable()
		})
	})
}

// keptAMDTwin is the same question for an AMD selection, whose listing is
// matched by memory: the kept card has the same device id or total, or its
// total is unknown.
func keptAMDTwin(sel *vendorSelection, inventory func() []detect.PCIDisplay) bool {
	return inventory == nil || slices.ContainsFunc(inventory(), func(d detect.PCIDisplay) bool {
		return d.Vendor == "amd" && d.Openable() && slices.Contains(sel.KeptFree, d.Address) &&
			slices.ContainsFunc(sel.Devices, func(own vendorDevice) bool {
				return d.VRAMTotalMB <= 0 || d.DeviceID == own.Display.DeviceID || admissionTotalMatches(d.VRAMTotalMB, own.Display.VRAMTotalMB)
			})
	})
}

// ownCards is caps with only the cards the launch runs on, under the host's
// indexes: what a wait or check after a stop compares. Another program may load
// and unload on the other cards meanwhile. Without a selection it is every
// card. Before planLaunch has settled --gpus, use launchGPUs.
func ownCards(req *launchRequest, caps *detect.Capabilities) *detect.Capabilities {
	if req == nil || caps == nil {
		return caps
	}
	own := *caps
	own.GPUs = selectedGPUs(req.GPUsFlag, req.CPUMode, caps.GPUs)
	return &own
}

// onlyAMDCards reports a launch on AMD cards alone.
func onlyAMDCards(caps *detect.Capabilities) bool {
	return caps != nil && len(caps.GPUs) > 0 && !slices.ContainsFunc(caps.GPUs, func(g detect.GPU) bool { return !isAMDCard(g) })
}

// launchGPUs are the detected GPUs that a launch will run on, by its command
// line and RESERVED_GPUS, before it is planned. AMD cards are not among them:
// nvidia-smi, which these GPUs are compared with, does not know them. A value
// planLaunch will refuse restricts nothing.
func launchGPUs(req *launchRequest, cfg *config.Config, detected []detect.GPU, read detect.CardReaders) []detect.GPU {
	free, err := freeGPUs(cfg, req.GPUsFlag, req.CPUMode, &detect.Capabilities{GPUs: detected}, read)
	switch {
	case err != nil || !free.Changes():
		return selectedGPUs(req.GPUsFlag, req.CPUMode, detected)
	case len(free.NVIDIA) > 0:
		return selectedGPUs(joinInts(free.NVIDIA), false, detected)
	}
	return nil
}

func selectedGPUs(gpus string, cpuOnly bool, detected []detect.GPU) []detect.GPU {
	if cpuOnly {
		return nil
	}
	if strings.TrimSpace(gpus) == "" {
		return detected
	}
	selectors, err := parseGPUSelectors(gpus)
	if err != nil {
		return detected
	}
	var own []detect.GPU
	for _, g := range detected {
		address, _ := detect.CanonicalPCIAddress(g.PCIBusID)
		if slices.ContainsFunc(selectors, func(s gpuSelector) bool {
			return s.Index == g.Index || (s.PCI != "" && s.PCI == address)
		}) {
			own = append(own, g)
		}
	}
	return own
}

// detectForLaunch is detect.Detect that waits for steady memory only on the
// launch's cards.
func detectForLaunch(req *launchRequest, cfg *config.Config) (*detect.Capabilities, error) {
	return detect.DetectFor(func(detected []detect.GPU) []detect.GPU {
		return launchGPUs(req, cfg, detected, detect.HostCards)
	})
}

func joinInts(values []int) string {
	parts := make([]string, len(values))
	for i, v := range values {
		parts[i] = strconv.Itoa(v)
	}
	return strings.Join(parts, ",")
}

// amdServerError says why AMD_LLAMA_SERVER cannot be started.
func amdServerError(bin string) error {
	const fix = "set it in the config to a Vulkan or HIP (ROCm) llama-server, or pass one with --server-bin"
	if bin == "" {
		return fmt.Errorf("AMD_LLAMA_SERVER is not set; %s", fix)
	}
	fi, err := os.Stat(bin)
	switch {
	case err != nil:
		return fmt.Errorf("AMD_LLAMA_SERVER=%s cannot be used (%v); %s", bin, err, fix)
	case fi.IsDir() || fi.Mode()&0o111 == 0:
		return fmt.Errorf("AMD_LLAMA_SERVER=%s is not an executable file; %s", bin, fix)
	}
	return nil
}

// amdDefaultArchError refuses a model that AMD_LLAMA_SERVER cannot load before
// a backend is resolved: the default never falls back to another build, which
// would be one for the NVIDIA cards.
func amdDefaultArchError(req *launchRequest, model *placement.ModelProfile) error {
	if !req.amdDefaultServer || model == nil || strings.TrimSpace(model.ModelArch) == "" {
		return nil
	}
	arch := model.ModelArch
	if supported, probed := backends.BackendSupportsArch(req.ServerBin, arch); supported || !probed {
		return nil
	}
	routed := backends.ForArch(arch)
	if routed == nil {
		routed = backends.SoleHelperForArch(arch)
	}
	fix := "name a build that does with --server-bin"
	if routed != nil {
		fix = fmt.Sprintf("its backend here is %q: add --backend %s if that build runs on AMD cards, or --backend %s --gpus <n> for an NVIDIA card", routed.Tag, routed.Tag, routed.Tag)
	}
	return fmt.Errorf("AMD_LLAMA_SERVER=%s does not load model architecture %q; %s", req.ServerBin, arch, fix)
}

// defaultSelectionError says that a refused --gpus value was not typed.
func defaultSelectionError(req *launchRequest, err error) error {
	if err == nil || !req.reservedDefault {
		return err
	}
	return fmt.Errorf("the AMD cards RESERVED_GPUS leaves for a launch without --gpus cannot be used: %w (a card added to RESERVED_GPUS is left out)", err)
}

// gpuIndexError refuses a numeric --gpus that could name another card than the
// user means: the numbers are nvidia-smi's, and while it reports nothing
// although an NVIDIA card is installed, detection lists what vulkaninfo finds,
// where 0 can be an AMD card. That is an error with RESERVED_GPUS, and on the
// nvidia driver, whose cards nvidia-smi reports when all is well. On another
// driver or none (nouveau) the numbers are vulkaninfo's, as on a host without
// an NVIDIA card.
func gpuIndexError(gpus, reserved string, caps *detect.Capabilities, inventory func() []detect.PCIDisplay) error {
	if indices, err := parseGPUIndices(gpus); err != nil || len(indices) == 0 || caps == nil || inventory == nil {
		return nil
	}
	for _, g := range caps.GPUs {
		if _, ok := detect.CanonicalPCIAddress(g.PCIBusID); ok {
			return nil
		}
	}
	for _, d := range inventory() {
		if d.Vendor == "nvidia" && (d.Driver == "nvidia" || strings.TrimSpace(reserved) != "") {
			return fmt.Errorf("--gpus %s: the numbers are nvidia-smi's, and it reports no GPU although an NVIDIA card is at %s (%s), so %s could name another card; repair the NVIDIA driver, or select AMD cards with --gpus pci:<address> and GGRUN_EXPERIMENTAL_AMD=1",
				strings.TrimSpace(gpus), d.Address, driverOrNone(d.Driver), strings.TrimSpace(gpus))
		}
	}
	return nil
}

// reservedGPUsUnsupported refuses a command that starts or plans a backend
// itself, without planLaunch, when RESERVED_GPUS would change its cards: it
// must neither use a reserved card nor size for cards a launch does not use.
// fix is what to do instead; empty for a command that takes --gpus and --cpu.
func reservedGPUsUnsupported(command, fix string, cfg *config.Config, req *launchRequest, caps *detect.Capabilities, read detect.CardReaders) error {
	reserved := ""
	if cfg != nil {
		reserved = cfg.ReservedGPUs
	}
	if err := gpuIndexError(req.GPUsFlag, reserved, caps, read.Inventory); err != nil {
		return err
	}
	free, err := freeGPUs(cfg, req.GPUsFlag, req.CPUMode, caps, read)
	if err != nil || !free.Changes() {
		return err
	}
	if fix == "" {
		fix = "name its cards with --gpus, or use --cpu"
	}
	return fmt.Errorf("%s does not support RESERVED_GPUS%s; %s", command, reservedCards(free, " (it keeps %s free)"), fix)
}

// freeGPUsView is caps as a launch without --gpus sees them, for commands that
// only size a model; it prints which cards that are when the reservation
// changes them.
func freeGPUsView(command string, cfg *config.Config, gpus string, cpuOnly bool, caps *detect.Capabilities, read detect.CardReaders) (*detect.Capabilities, error) {
	if cfg != nil && !cpuOnly && strings.TrimSpace(gpus) == "" && cfg.Option("CPU_ONLY") == "on" {
		fmt.Fprintf(os.Stderr, "[%s] a launch without --gpus uses no GPU (CPU_ONLY)\n", command)
		view := *caps
		view.GPUs = nil
		return &view, nil
	}
	free, err := freeGPUs(cfg, gpus, cpuOnly, caps, read)
	if err != nil {
		return nil, err
	}
	for _, note := range free.Notes {
		fmt.Fprintf(os.Stderr, "[%s] %s\n", command, note)
	}
	if !free.Changes() {
		return caps, nil
	}
	view := free.View(caps, strings.TrimSpace(cfg.AMDLlamaServer))
	cards := "none"
	if len(view.GPUs) > 0 {
		names := make([]string, len(view.GPUs))
		for i, g := range view.GPUs {
			names[i] = g.Name + " at " + g.PCIBusID
		}
		cards = strings.Join(names, ", ")
	}
	fmt.Fprintf(os.Stderr, "[%s] cards of a launch without --gpus: %s%s\n", command, cards, reservedCards(free, "; RESERVED_GPUS keeps %s free"))
	return view, nil
}

// reservedCards is format with the reserved cards' addresses, "" without any
// (RESERVED_GPUS names a card that is gone).
func reservedCards(free detect.FreeGPUs, format string) string {
	if len(free.Reserved) == 0 {
		return ""
	}
	return fmt.Sprintf(format, strings.Join(free.Reserved, ", "))
}
