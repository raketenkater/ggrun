package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/raketenkater/ggrun/pkg/backends"
	"github.com/raketenkater/ggrun/pkg/boundexec"
	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
	"github.com/raketenkater/ggrun/pkg/server"
)

// The mixed-vendor Vulkan mode (opt-in, off by default, Linux only): one
// mainline llama.cpp Vulkan server over NVIDIA and AMD cards chosen by PCI
// address (mixed_select.go). It is switched on by --mixed-vendor-vulkan,
// --mixed-cards or the MIXED_VENDOR_VULKAN config key (environment
// GGRUN_MIXED_VENDOR_VULKAN), and off for one run by --no-mixed-vendor-vulkan.
//
// What the mode changes:
//   - the server is the one named by --server-bin or the LLAMA_SERVER config
//     key, required, and never replaced by another installed backend or an
//     install offer (mixedBackendCheck);
//   - memory admission takes the gated non-CUDA path (admission_rows.go) with
//     the fit tool beside that server: a build without llama-fit-params, and
//     tensor split (one Meta() device, no per-card rows), are refused;
//   - calibration is off (its measurements are CUDA-only so far) and each card
//     keeps a 2 GiB margin unless --vram-headroom is given;
//   - host checks from the config run before the launch (mixedHostChecks);
//   - the daemon refuses the mode (it has no card mapping).
// Nothing here names a host path, service, GPU index or model.

// activateMixedMode publishes the request's mode to the process, so every
// reader of detect.MixedVendorVulkan / detect.ExperimentalAMD and every child
// sees one value. It runs after parsing (parseLaunchArgs stays free of
// process side effects). The mode is Linux only.
func activateMixedMode(req *launchRequest) error {
	if req == nil || !req.MixedVendorVulkan {
		// --no-mixed-vendor-vulkan or the key off: an inherited switch must not
		// reach detection or children either.
		_ = os.Unsetenv(detect.MixedVendorEnv)
		return nil
	}
	if runtime.GOOS != "linux" {
		return fmt.Errorf("the mixed-vendor Vulkan mode (--mixed-vendor-vulkan, MIXED_VENDOR_VULKAN) runs on Linux only")
	}
	return os.Setenv(detect.MixedVendorEnv, "1")
}

// mixedPCIToken accepts pci:<address>, a full address or a short bb:dd.f
// (domain 0000), and returns the canonical pci: token.
func mixedPCIToken(raw string) (string, error) {
	s := strings.TrimSpace(raw)
	s = strings.TrimPrefix(strings.TrimPrefix(s, "pci:"), "PCI:")
	if strings.Count(s, ":") == 1 {
		s = "0000:" + s
	}
	address, ok := detect.CanonicalPCIAddress(s)
	if !ok {
		return "", fmt.Errorf("%q is not a PCI address such as 03:00.0 or 0000:03:00.0", raw)
	}
	return "pci:" + address, nil
}

// mixedCardsFlag turns --mixed-cards into canonical pci: tokens.
func mixedCardsFlag(raw string) (string, error) {
	var out []string
	for _, t := range strings.Split(raw, ",") {
		if strings.TrimSpace(t) == "" {
			continue
		}
		tok, err := mixedPCIToken(t)
		if err != nil {
			return "", fmt.Errorf("--mixed-cards: %w", err)
		}
		out = append(out, tok)
	}
	if len(out) == 0 {
		return "", fmt.Errorf("--mixed-cards names no card")
	}
	return strings.Join(out, ","), nil
}

// mixedDefaultCards is the card set when neither --gpus nor a card list is
// given: every NVIDIA card nvidia-smi reports and every amdgpu card.
func mixedDefaultCards(caps *detect.Capabilities, inv []detect.PCIDisplay) string {
	var tokens []string
	nvidia := map[string]bool{}
	if caps != nil {
		for _, g := range caps.GPUs {
			if a, ok := detect.CanonicalPCIAddress(g.PCIBusID); ok {
				nvidia[a] = true
			}
		}
	}
	var amd []string
	for _, d := range inv {
		if d.Vendor == "nvidia" && nvidia[d.Address] {
			tokens = append(tokens, "pci:"+d.Address)
		}
		if d.Vendor == "amd" && d.Driver == "amdgpu" {
			amd = append(amd, d.Address)
		}
	}
	sort.Strings(amd)
	for _, a := range amd {
		tokens = append(tokens, "pci:"+a)
	}
	return strings.Join(tokens, ",")
}

// applyMixedRequestDefaults fills the card list and checks the server binary
// of a mixed launch or dry run before anything is resolved. --gpus wins over
// a card list from the config; --gpus and --mixed-cards together are refused.
func applyMixedRequestDefaults(req *launchRequest, caps *detect.Capabilities, inv []detect.PCIDisplay) (string, error) {
	var notes []string
	switch {
	case strings.TrimSpace(req.GPUsFlag) != "" && req.mixedCardsSet:
		return "", fmt.Errorf("give the cards once: --gpus or --mixed-cards")
	case strings.TrimSpace(req.GPUsFlag) != "":
	case strings.TrimSpace(req.MixedCards) != "":
		flag, err := mixedCardsFlag(req.MixedCards)
		if err != nil {
			return "", err
		}
		req.GPUsFlag = flag
	default:
		req.GPUsFlag = mixedDefaultCards(caps, inv)
		notes = append(notes, "cards "+req.GPUsFlag+" (default: every NVIDIA card and every AMD card; choose fewer with --mixed-cards)")
	}
	bin := strings.TrimSpace(req.ServerBin)
	if bin == "" {
		return "", fmt.Errorf("the mixed-vendor Vulkan mode serves through one Vulkan llama-server build and none is named; pass --server-bin <path to a Vulkan llama-server> or set LLAMA_SERVER in the config")
	}
	if fi, err := os.Stat(bin); err != nil || fi.IsDir() {
		return "", fmt.Errorf("the mixed-vendor mode's Vulkan llama-server %s is missing; fix --server-bin or LLAMA_SERVER in the config", bin)
	}
	// A configured server is a preference elsewhere; in the mode it is the
	// server (resolveLaunchBackend never falls through to another build).
	req.ServerBin, req.ServerBinExplicit = bin, true
	notes = append(notes, "Vulkan server "+bin)
	return strings.Join(notes, "; "), nil
}

// mixedHeadroomPerCardMB is the VRAM margin each card keeps in the mode when
// the user set none (an explicit 0 is kept): the split is placed before any
// per-card measurement.
const mixedHeadroomPerCardMB = 2048

// mixedAdmissionMarginsMB is the VRAM margin the mode's gated admission
// charges each card (by caps index) in place of the unmeasured overhead when
// it is larger: the card's share of the mode's headroom (--vram-headroom,
// VRAM_HEADROOM or the mode's default), split exactly as the planner held it
// back (detect.VRAMHeadroomSharesMB). Outside the mode it is nil.
func mixedAdmissionMarginsMB(req *launchRequest, caps *detect.Capabilities) map[int]int {
	if req == nil || !req.MixedVendorVulkan || caps == nil {
		return nil
	}
	shares := detect.VRAMHeadroomSharesMB(caps, req.VRAMHeadroomMB)
	if shares == nil {
		return nil
	}
	out := make(map[int]int, len(shares))
	for i, g := range caps.GPUs {
		out[g.Index] = shares[i]
	}
	return out
}

// applyMixedPolicy turns calibration off (with the reason) and sets the
// per-card margin of a mixed launch. Without a mixed selection it does
// nothing.
func applyMixedPolicy(req *launchRequest, out func(string)) {
	if req == nil || req.vendorSelection == nil || !req.vendorSelection.Mixed {
		return
	}
	if req.Calibrate != calibrateOff {
		req.Calibrate = calibrateOff
		out("calibration off: its measurement path reads CUDA devices only, and the mixed-vendor mode has no Vulkan calibration yet")
	}
	if req.vramHeadroomSet {
		out(fmt.Sprintf("VRAM safety margin %d MiB as given (--vram-headroom or VRAM_HEADROOM), held back from the cards in proportion to their size and charged at admission", req.VRAMHeadroomMB))
		return
	}
	req.VRAMHeadroomMB = mixedHeadroomPerCardMB * len(req.vendorSelection.Devices)
	out(fmt.Sprintf("VRAM safety margin %d MiB in total (%d MiB per selected card, the mode's default as none was given), held back from the cards in proportion to their size and charged at admission; set --vram-headroom to change it", req.VRAMHeadroomMB, mixedHeadroomPerCardMB))
}

// mixedBackendCheck runs right after the backend is resolved, before any
// install, build or download offer. The mode serves only through its named
// Vulkan build: another installed backend (a route-arch or custom CUDA build)
// must never be picked, and a model architecture the build does not carry is
// refused by name instead of falling back to another build.
func mixedBackendCheck(req *launchRequest, model *placement.ModelProfile, be *backendInfo) error {
	if req == nil || !req.MixedVendorVulkan {
		return nil
	}
	if be == nil {
		return fmt.Errorf("the mixed-vendor mode's Vulkan llama-server %s did not resolve; fix --server-bin or LLAMA_SERVER in the config", req.ServerBin)
	}
	if !req.ServerBinExplicit || be.Path != req.ServerBin {
		return fmt.Errorf("the mixed-vendor mode serves only through its Vulkan llama-server %s, but %s was picked; name the Vulkan build with --server-bin or LLAMA_SERVER", req.ServerBin, be.Path)
	}
	if model == nil || strings.TrimSpace(model.ModelArch) == "" {
		return nil
	}
	if supported, probed := mixedArchSupport(be.Path, model.ModelArch); probed && !supported {
		return fmt.Errorf("the mixed-vendor mode's Vulkan llama-server %s does not load architecture %q; refusing instead of falling back to another backend (name a Vulkan build that has it, or launch without the mixed-vendor mode)", be.Path, model.ModelArch)
	}
	return nil
}

var mixedArchSupport = backends.BackendSupportsArch

// mixedFitToolCheck is the mode's admission prerequisite, checked at plan
// time so the dry run shows it: the gated Vulkan admission needs the fit tool
// of the same build, beside the server. preflightPlacement refuses the launch
// the same way.
func mixedFitToolCheck(req *launchRequest, be *backendInfo, model *placement.ModelProfile) error {
	if req == nil || !req.MixedVendorVulkan || be == nil {
		return nil
	}
	arch := ""
	if model != nil {
		arch = model.ModelArch
	}
	if findFitParamsBin(be.Path, arch) != "" {
		return nil
	}
	return fmt.Errorf("the mixed-vendor mode admits Vulkan memory only with the fit tool of the same build, and %s has no %s beside it that loads this model; build the %s target from the same source tree as the server and place it in %s",
		be.Path, backends.FitParamsTool, backends.FitParamsTool, filepath.Dir(be.Path))
}

// tensorSplitRequested reports a backend argv or environment that asks for
// split mode tensor: the backend then loads every card as one Meta() device,
// which has no per-card memory rows.
func tensorSplitRequested(args []string, environ []string) bool {
	argvSet := false
	for i, a := range args {
		key, val, eq := strings.Cut(a, "=")
		if key != "-sm" && key != "--split-mode" {
			continue
		}
		if !eq {
			if i+1 >= len(args) {
				continue
			}
			val = args[i+1]
		}
		argvSet = true
		if strings.EqualFold(strings.TrimSpace(val), "tensor") {
			return true
		}
	}
	if argvSet {
		// The argv wins over LLAMA_ARG_SPLIT_MODE.
		return false
	}
	for _, kv := range environ {
		if key, val, ok := strings.Cut(kv, "="); ok && key == "LLAMA_ARG_SPLIT_MODE" && strings.EqualFold(strings.TrimSpace(val), "tensor") {
			return true
		}
	}
	return false
}

// errTensorSplitUnadmitted is the refusal of tensor split on the gated path.
var errTensorSplitUnadmitted = errors.New("split mode tensor loads every card as one Meta() device, which has no per-card memory rows, so its Vulkan memory cannot be admitted; use layer split (drop -sm/--split-mode tensor and LLAMA_ARG_SPLIT_MODE=tensor)")

// mixedTensorSplitCheck refuses tensor split in the mode at plan time.
func mixedTensorSplitCheck(req *launchRequest, args []string) error {
	if req == nil || !req.MixedVendorVulkan || !tensorSplitRequested(args, os.Environ()) {
		return nil
	}
	return errTensorSplitUnadmitted
}

// mixedDaemonRefusal refuses the daemon in the mode: it has no card mapping.
func mixedDaemonRefusal(cfg *config.Config) error {
	if detect.MixedVendorVulkan() || (cfg != nil && cfg.MixedVendorVulkan) {
		return errors.New("the daemon does not run the mixed-vendor Vulkan mode (no card mapping); set MIXED_VENDOR_VULKAN=false in the config (or unset GGRUN_MIXED_VENDOR_VULKAN), or use ggrun launch")
	}
	return nil
}

// mixedHostChecks are the refusals before a mixed launch, each with its fix.
// Every check is off while its config key is empty or zero. Root is the
// filesystem root of /proc and /sys (tests use a fake tree).
type mixedHostChecks struct {
	Root       string
	FanService string
	FanActive  func(service string) (bool, error)
	RequireRAM bool
	RAMFix     string
	WaiverFile string
	MemInfo    func() (string, error)
	BootID     func() (string, error)
	QueueHold  string
	MaxCapW    int
	BusyMiB    int
	// Thermal holds the watchdog's temperature stops: a card at or above one
	// is refused at the start (its MaxCapW is unused; the cap is MaxCapW).
	Thermal mixedThermalLimits
}

// mixedBusyMiB is the VRAM use above which a chosen AMD card counts as used
// by another process (an idle card shows a few MiB).
const mixedBusyMiB = 512

func mixedHostChecksFromConfig(cfg *config.Config) mixedHostChecks {
	c := mixedHostChecks{
		Root: "/",
		FanActive: func(service string) (bool, error) {
			out, err := boundexec.Output(10*time.Second, "systemctl", "is-active", service)
			if strings.TrimSpace(string(out)) == "active" {
				return true, nil
			}
			if len(out) > 0 {
				return false, nil
			}
			return false, err
		},
		MemInfo: func() (string, error) { b, err := os.ReadFile("/proc/meminfo"); return string(b), err },
		BootID: func() (string, error) {
			b, err := os.ReadFile("/proc/sys/kernel/random/boot_id")
			return strings.TrimSpace(string(b)), err
		},
		BusyMiB: mixedBusyMiB,
	}
	if cfg != nil {
		c.FanService = strings.TrimSpace(cfg.MixedFanService)
		c.RequireRAM = cfg.MixedRequireRAMOffline
		c.RAMFix = strings.TrimSpace(cfg.MixedRAMOfflineFix)
		c.WaiverFile = strings.TrimSpace(cfg.MixedRAMWaiverFile)
		c.QueueHold = strings.TrimSpace(cfg.MixedQueueHoldFile)
		c.MaxCapW = cfg.MixedPowerCapW
		c.Thermal = mixedThermalLimitsFromConfig(cfg)
		c.Thermal.MaxCapW = 0
	}
	return c
}

func hardwareCorruptedKB(meminfo string) (int, bool) {
	for _, line := range strings.Split(meminfo, "\n") {
		if strings.HasPrefix(line, "HardwareCorrupted:") {
			f := strings.Fields(line)
			if len(f) >= 2 {
				v, err := strconv.Atoi(f[1])
				return v, err == nil
			}
		}
	}
	return 0, false
}

// mixedSelectedAMDCards are the PCI addresses of the selection's AMD cards.
func mixedSelectedAMDCards(req *launchRequest) []string {
	if req == nil || req.vendorSelection == nil || !req.vendorSelection.Mixed {
		return nil
	}
	var out []string
	for _, d := range req.vendorSelection.Devices {
		if d.Display.Vendor == "amd" {
			out = append(out, d.Display.Address)
		}
	}
	return out
}

// run checks the host and every chosen AMD card. The first failure refuses
// the launch with its fix. Without an AMD card nothing is checked.
func (c mixedHostChecks) run(cards []string) error {
	if len(cards) == 0 {
		return nil
	}
	if c.FanService != "" && c.FanActive != nil {
		ok, err := c.FanActive(c.FanService)
		if !ok {
			why := "inactive"
			if err != nil {
				why = err.Error()
			}
			return fmt.Errorf("refusing: the fan service %s (MIXED_FAN_SERVICE) is %s; fix: sudo systemctl start %s (check: systemctl is-active %s)", c.FanService, why, c.FanService, c.FanService)
		}
	}
	if c.RequireRAM && c.MemInfo != nil {
		info, err := c.MemInfo()
		kb, ok := hardwareCorruptedKB(info)
		if err != nil || !ok {
			return fmt.Errorf("refusing: HardwareCorrupted is not readable in /proc/meminfo (MIXED_REQUIRE_RAM_OFFLINE)")
		}
		if kb == 0 && !c.waived() {
			fix := c.RAMFix
			if fix == "" {
				fix = "offline the known-bad memory pages"
			}
			return fmt.Errorf("refusing: HardwareCorrupted is 0 kB, so the known-bad memory pages are in use again since the boot (MIXED_REQUIRE_RAM_OFFLINE); fix: %s, then check grep HardwareCorrupted /proc/meminfo", fix)
		}
	}
	for _, pci := range cards {
		dir := filepath.Join(c.Root, "sys", "bus", "pci", "devices", pci)
		if c.MaxCapW > 0 {
			hwmon, capUW, err := readAMDPowerCap(dir)
			if err != nil {
				return fmt.Errorf("refusing: %s power cap is unreadable (%v; MIXED_POWER_CAP_W=%d); fix: check the card is present (lspci -s %s) and its driver is amdgpu", pci, err, c.MaxCapW, pci)
			}
			if capUW > c.MaxCapW*1000000 {
				return fmt.Errorf("refusing: %s power cap is %s W, above MIXED_POWER_CAP_W=%d W; fix: echo %d | sudo tee %s/power1_cap", pci, watts(capUW), c.MaxCapW, c.MaxCapW*1000000, hwmon)
			}
		}
		used, err := readSysfsInt(filepath.Join(dir, "mem_info_vram_used"))
		if err != nil {
			return fmt.Errorf("refusing: %s VRAM use is unreadable (mem_info_vram_used)", pci)
		}
		if mib := int(used >> 20); mib > c.BusyMiB {
			fix := "stop what uses the card"
			if c.QueueHold != "" {
				fix = "touch " + c.QueueHold + " (MIXED_QUEUE_HOLD_FILE) and wait for the queue's running job to end, or " + fix
			}
			return fmt.Errorf("refusing: %s already has %d MiB in use by another process; fix: %s; check with cat /sys/bus/pci/devices/%s/mem_info_vram_used", pci, mib, fix, pci)
		}
	}
	if t := c.Thermal; t.temps() {
		t.MaxCapW = 0 // checked above, with its fix
		if _, err := mixedCheckCards(c.Root, cards, t); err != nil {
			return fmt.Errorf("refusing: %v (MIXED_JUNCTION_STOP_C, MIXED_JUNCTION_CRIT_MARGIN_C, MIXED_MEM_STOP_C); fix: let the card cool down and check its fans", err)
		}
	}
	return nil
}

func (c mixedHostChecks) waived() bool {
	if c.BootID == nil || c.WaiverFile == "" {
		return false
	}
	id, err := c.BootID()
	data, rerr := os.ReadFile(c.WaiverFile)
	if err != nil || rerr != nil || id == "" {
		return false
	}
	for _, line := range strings.Split(string(data), "\n") {
		if strings.HasPrefix(strings.TrimSpace(line), "boot="+id) {
			return true
		}
	}
	return false
}

func readSysfsInt(path string) (int64, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return 0, err
	}
	return strconv.ParseInt(strings.TrimSpace(string(data)), 10, 64)
}

// readAMDPowerCap reads power1_cap (microwatts) from the card's hwmon
// directory.
func readAMDPowerCap(dir string) (string, int, error) {
	dirs, _ := filepath.Glob(filepath.Join(dir, "hwmon", "hwmon*"))
	for _, d := range dirs {
		v, err := readSysfsInt(filepath.Join(d, "power1_cap"))
		if err == nil && v > 0 {
			return d, int(v), nil
		}
	}
	return "", 0, fmt.Errorf("no hwmon power1_cap")
}

// watts prints a power value in microwatts.
func watts(uw int) string {
	if uw%1000000 == 0 {
		return strconv.Itoa(uw / 1000000)
	}
	return strconv.FormatFloat(float64(uw)/1e6, 'f', 1, 64)
}

// Our own running server, for the dry run (NOTES: plan without free cards).
// A mixed launch records, once its server is ready, how much memory that
// server added on each card. A dry run while that server still runs plans
// each card from total - (used - ours), so it shows the plan a relaunch would
// get, instead of failing on cards our own server holds. Admission never uses
// the record: a real launch is admitted against what is free.

const mixedServerRecordName = "mixed-server.json"

type mixedServerRecord struct {
	PID   int             `json:"pid"`
	Start string          `json:"start"` // /proc/<pid>/stat field 22
	Cards []mixedHeldCard `json:"cards"`
	At    string          `json:"at"`
}

type mixedHeldCard struct {
	PCI    string `json:"pci"`
	HeldMB int    `json:"held_mib"`
}

// procStartTime is field 22 of /proc/<pid>/stat, or "" when the process is
// gone or a zombie. It tells the server from a later process with its PID.
func procStartTime(pid int) string {
	data, err := os.ReadFile(filepath.Join("/proc", strconv.Itoa(pid), "stat"))
	if err != nil {
		return ""
	}
	s := string(data)
	end := strings.LastIndexByte(s, ')')
	if end < 0 {
		return ""
	}
	f := strings.Fields(s[end+1:])
	// f[0] is the state (field 3); field 22 is f[19].
	if len(f) < 20 || f[0] == "Z" {
		return ""
	}
	return f[19]
}

// mixedCardUsedMB reads one selected card's used memory now: nvidia-smi for an
// NVIDIA card (by its detected index), sysfs for an AMD card.
func mixedCardUsedMB(d vendorDevice) (int, bool) {
	if d.Display.Vendor == "nvidia" {
		mb := placement.QueryVRAMUsed(d.Host)
		return mb, mb >= 0
	}
	used, err := readSysfsInt(filepath.Join("/sys/bus/pci/devices", d.Display.Address, "mem_info_vram_used"))
	if err != nil {
		return 0, false
	}
	return int(used >> 20), true
}

// mixedUsedBaseline reads every selected card's used memory before the start.
func mixedUsedBaseline(req *launchRequest) map[string]int {
	base := map[string]int{}
	if req == nil || req.vendorSelection == nil || !req.vendorSelection.Mixed {
		return base
	}
	for _, d := range req.vendorSelection.Devices {
		if mb, ok := mixedCardUsedMB(d); ok {
			base[d.Display.Address] = mb
		}
	}
	return base
}

// recordMixedServer writes the record of a ready mixed server: what it added
// on each card against the baseline taken before its start.
func recordMixedServer(req *launchRequest, cacheDir string, pid int, baseline map[string]int) {
	if req == nil || req.vendorSelection == nil || !req.vendorSelection.Mixed || cacheDir == "" || pid <= 0 {
		return
	}
	rec := mixedServerRecord{PID: pid, Start: procStartTime(pid), At: time.Now().UTC().Format(time.RFC3339)}
	if rec.Start == "" {
		return
	}
	for _, d := range req.vendorSelection.Devices {
		before, ok := baseline[d.Display.Address]
		now, ok2 := mixedCardUsedMB(d)
		if !ok || !ok2 {
			continue
		}
		rec.Cards = append(rec.Cards, mixedHeldCard{PCI: d.Display.Address, HeldMB: max(0, now-before)})
	}
	data, err := json.Marshal(rec)
	if err != nil {
		return
	}
	_ = os.MkdirAll(cacheDir, 0o755)
	_ = os.WriteFile(filepath.Join(cacheDir, mixedServerRecordName), data, 0o644)
}

// liveMixedServerRecord is the record of our server when that process still
// runs (same PID and start time), else nil.
func liveMixedServerRecord(cacheDir string, startTime func(int) string) *mixedServerRecord {
	if cacheDir == "" {
		return nil
	}
	data, err := os.ReadFile(filepath.Join(cacheDir, mixedServerRecordName))
	if err != nil {
		return nil
	}
	var rec mixedServerRecord
	if json.Unmarshal(data, &rec) != nil || rec.PID <= 0 || rec.Start == "" {
		return nil
	}
	if startTime == nil || startTime(rec.PID) != rec.Start {
		return nil
	}
	return &rec
}

// heldByPCI is the record's held VRAM per card (PCI address).
func (r *mixedServerRecord) heldByPCI() map[string]int {
	if r == nil {
		return nil
	}
	out := make(map[string]int, len(r.Cards))
	for _, c := range r.Cards {
		if c.HeldMB > 0 {
			out[c.PCI] = c.HeldMB
		}
	}
	return out
}

// planAroundOwnMixedServer lowers each selected card's used memory by what our
// own running server holds there, for the dry run's plan, and returns one
// line per card with the arithmetic.
func planAroundOwnMixedServer(caps *detect.Capabilities, rec *mixedServerRecord) []string {
	if caps == nil || rec == nil {
		return nil
	}
	held := map[string]int{}
	for _, c := range rec.Cards {
		held[c.PCI] = c.HeldMB
	}
	var lines []string
	for i := range caps.GPUs {
		g := &caps.GPUs[i]
		pci, ok := detect.CanonicalPCIAddress(g.PCIBusID)
		mb, found := held[pci]
		if !ok || !found || mb <= 0 {
			continue
		}
		used := g.VRAMUsedMB
		g.VRAMUsedMB = max(0, used-mb)
		lines = append(lines, fmt.Sprintf("%s plans from total %d - (used %d - our server %d) = %d MiB free",
			pci, g.VRAMTotalMB, used, mb, g.VRAMFreeMB()))
	}
	if len(lines) == 0 {
		return nil
	}
	return append([]string{fmt.Sprintf("our own server (pid %d, recorded %s) still holds the cards; this plan counts its memory as free, a launch is admitted against what is free then", rec.PID, rec.At)}, lines...)
}

// inheritedServerEnv lists the variables of the parent environment that reach
// the server (and the fit tool, which gets the same environment) and steer
// llama.cpp or ggml: LLAMA_* and GGML_*. Keys ggrun itself sets or unsets for
// the launch (own) are left out; values of names that look secret are
// redacted.
func inheritedServerEnv(environ, serverArgs []string, own map[string]bool) []string {
	var out []string
	for _, kv := range server.ChildEnv(environ, serverArgs) {
		key, val, ok := strings.Cut(kv, "=")
		if !ok || own[key] || !(strings.HasPrefix(key, "LLAMA_") || strings.HasPrefix(key, "GGML_")) {
			continue
		}
		if key == "LLAMA_SERVER" {
			// ggrun's own config key (the server path), read by ggrun only.
			continue
		}
		upper := strings.ToUpper(key)
		if strings.Contains(upper, "KEY") || strings.Contains(upper, "TOKEN") || strings.Contains(upper, "SECRET") || strings.Contains(upper, "PASSWORD") {
			val = "<redacted>"
		}
		out = append(out, key+"="+val)
	}
	sort.Strings(out)
	return out
}

// mixedLaunchChecks are the mode's refusals once the selection is resolved:
// the fit tool beside the server, no tensor split, and the host checks.
func mixedLaunchChecks(req *launchRequest, be *backendInfo, model *placement.ModelProfile, host mixedHostChecks) error {
	if req == nil || !req.MixedVendorVulkan {
		return nil
	}
	if err := mixedFitToolCheck(req, be, model); err != nil {
		return err
	}
	if err := mixedTensorSplitCheck(req, req.ExtraArgs); err != nil {
		return err
	}
	return host.run(mixedSelectedAMDCards(req))
}

// launchOwnEnvKeys are the variables ggrun itself sets or unsets for the
// launch's server, which inheritedServerEnv leaves out.
func launchOwnEnvKeys(req *launchRequest, be *backendInfo) map[string]bool {
	own := map[string]bool{"CUDA_DEVICE_ORDER": true, "CUDA_SCALE_LAUNCH_QUEUES": true}
	if key, _ := gpuVisibilityEnv(req, backendDialect(be)); key != "" {
		own[key] = true
		for _, name := range gpuVisibilityUnset(req, key) {
			own[name] = true
		}
	}
	if req != nil && req.vendorSelection != nil && req.vendorSelection.VisKey != "" {
		own[req.vendorSelection.VisKey] = true
	}
	return own
}

// printInheritedServerEnv names the inherited LLAMA_* / GGML_* variables
// that reach the server and the fit tool (an LLAMA_ARG_* variable acts like
// the flag it names, with no trace on the argv). Only in the mode: without it
// a launch prints what it printed before.
func printInheritedServerEnv(label string, req *launchRequest, be *backendInfo, serverArgs []string) {
	if req == nil || !req.MixedVendorVulkan {
		return
	}
	if env := inheritedServerEnv(os.Environ(), serverArgs, launchOwnEnvKeys(req, be)); len(env) > 0 {
		fmt.Fprintf(os.Stderr, "[%s] inherited environment that reaches the server and the fit tool: %s\n", label, strings.Join(env, " "))
	}
}

// planDeviceLabeler names a plan's memory row the way the backend does. The
// ledgers number devices as the backend sees them (the -ot and --device names
// use the same index): backend-visible index v is the v-th card of the sorted
// --gpus list, whose selection row (Vulkan1, ROCm0) is the name; without a
// selection row it is the dialect prefix with v. nil for the CUDA-family
// dialects, whose lines keep CUDA<index>.
func planDeviceLabeler(req *launchRequest, be *backendInfo) func(int) string {
	prefix := admissionRowPrefix(be)
	if prefix == "" {
		return nil
	}
	rows := map[int]string{}
	if req != nil && req.vendorSelection != nil {
		for _, d := range req.vendorSelection.Devices {
			if d.Row != "" {
				rows[d.Host] = d.Row
			}
		}
	}
	var hosts []int
	if req != nil && strings.TrimSpace(req.GPUsFlag) != "" {
		hosts, _ = parseGPUIndices(req.GPUsFlag) // sorted, as runtimeGPUCapabilities numbers them
	}
	return func(visible int) string {
		if visible >= 0 && visible < len(hosts) {
			if row, ok := rows[hosts[visible]]; ok {
				return row
			}
		}
		return prefix + strconv.Itoa(visible)
	}
}

// cudaDeviceLabel is the label of the CUDA-family dialects.
func cudaDeviceLabel(gpu int) string { return "CUDA" + strconv.Itoa(gpu) }
