package main

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/devicelist"
	"github.com/raketenkater/ggrun/pkg/placement"
)

// Memory admission for backends whose oracle rows are not CUDA rows.
//
// The no-alloc oracle prints one row per backend device, named by the
// backend's own ordinal ("Vulkan1"). cudaDeviceIndex reads only "CUDA<n>", so
// a Vulkan launch compared no device at all ("placement fits ()") and embedded
// MTP was always refused. On the gated path below every row is mapped to the
// launch's device through one table built from the backend's own listing
// under the launch's exact environment, each device's free memory comes from
// readers that say when they do not know, and anything unmapped or unknown
// refuses the attempt.
//
// The gate (nonCUDAAdmissionApplies) is GGRUN_EXPERIMENTAL_AMD=1 on Linux, a
// non-CUDA backend dialect, and an OS inventory with GPUs of more than one
// vendor, or an AMD --gpus selection on a host whose GPUs are all AMD. Every
// host without the opt-in, and every CUDA-family backend, reads nothing new.
// With the opt-in and a Vulkan backend each gate check reads the sysfs PCI
// inventory; on a single-vendor host that read is all, and the
// launch is today's byte for byte (no listing, no reader).

// admissionRowsScopeVersion is the calibration and verified-config scope of
// a gated launch (placement.CalibrationScopeKey.AdmissionRows).
const admissionRowsScopeVersion = "noncuda-v1"

// admissionRowPrefix is the device-name prefix the oracle and the listing use
// for a non-CUDA dialect, or "" for the CUDA-family dialects cudaDeviceIndex
// already reads. ROCm is set only by an AMD --gpus selection (amd_select.go).
func admissionRowPrefix(be *backendInfo) string {
	if be != nil && strings.EqualFold(be.Dialect, "vulkan") {
		return "Vulkan"
	}
	if be != nil && strings.EqualFold(be.Dialect, "rocm") {
		return "ROCm"
	}
	return ""
}

// nonCUDAAdmissionApplies reports whether a launch takes the mapped-row
// admission. On a host whose GPUs are all AMD it applies once caps hold a card
// the inventory names AMD at its PCI address, which only an AMD --gpus
// selection gives (vulkaninfo reports no address), so a numeric launch there
// stays today's. The opt-in and the dialect are checked before the inventory is
// read. Vulkan is the native API of no vendor group, so for it the design's
// third condition (a device outside the primary group, or a backend API that
// is not the primary group's) always holds. ROCm is the AMD group's own API,
// so it applies only with an AMD card beside a GPU of another vendor: caps
// holds a GPU the inventory names AMD at its PCI address.
//
// The answer depends on caps only through the GPUs it holds at a PCI address:
// on a multi-vendor host any caps agree, but on a single-vendor AMD host the
// detection-time caps (vulkaninfo, no address) answer false and the caps after
// an AMD selection answer true. Every caller therefore passes the caps of the
// launch after applyVendorSelection (cmdLaunch and planLaunch), so the scope
// key agrees at lookup and save; a caller holding detection-time caps would
// not (TestAMDOnlyHostSelection pins both answers).
func nonCUDAAdmissionApplies(be *backendInfo, caps *detect.Capabilities, inventory func() []detect.PCIDisplay) bool {
	if be == nil || caps == nil || len(caps.GPUs) == 0 || inventory == nil || !detect.ExperimentalAMD() {
		return false
	}
	prefix := admissionRowPrefix(be)
	if prefix == "" {
		return false
	}
	inv := inventory()
	holdsAMD := capsHoldVendor(caps, inv, "amd")
	if inventoryGPUVendors(inv) < 2 && !holdsAMD {
		return false
	}
	return prefix != "ROCm" || holdsAMD
}

// capsHoldVendor reports whether a GPU of caps is a card of vendor in the
// inventory, matched by PCI address.
func capsHoldVendor(caps *detect.Capabilities, inv []detect.PCIDisplay, vendor string) bool {
	for _, g := range caps.GPUs {
		address, ok := detect.CanonicalPCIAddress(g.PCIBusID)
		if !ok {
			continue
		}
		for _, d := range inv {
			if d.Address == address && d.Vendor == vendor {
				return true
			}
		}
	}
	return false
}

// inventoryGPUVendors counts the GPU vendors a backend could open: a known
// vendor with a bound driver that is not a VM passthrough. A BMC display (an
// unknown vendor) does not count.
func inventoryGPUVendors(inv []detect.PCIDisplay) int {
	vendors := map[string]bool{}
	for _, d := range inv {
		known := d.Vendor == "nvidia" || d.Vendor == "amd" || d.Vendor == "intel"
		if known && d.Driver != "" && d.Driver != "vfio-pci" {
			vendors[d.Vendor] = true
		}
	}
	return len(vendors)
}

// admissionRowsScope is the scope component of a gated launch, or "".
func admissionRowsScope(be *backendInfo, caps *detect.Capabilities) string {
	if nonCUDAAdmissionApplies(be, caps, hostPCIDisplays) {
		return admissionRowsScopeVersion
	}
	return ""
}

// verifiedScopeKeyString is the verified-config key, the same at lookup and
// save.
func verifiedScopeKeyString(model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities, opts placement.Options, powerProfile string) string {
	key := placement.NewCalibrationScopeKey(model, caps, opts, nil)
	key.AdmissionRows = admissionRowsScope(be, caps)
	key.PowerProfile = powerProfile
	return key.String() + "-plan" + planLogicVersion
}

// admissionUnknownError is a gated refusal for want of proof (an unverified
// device order, unknown free memory, a missing or failed oracle, a row set
// that does not match the map), not a measured deficit. It says nothing
// about a reused verified config, which therefore is kept.
type admissionUnknownError struct{ err error }

func (e *admissionUnknownError) Error() string { return e.err.Error() }
func (e *admissionUnknownError) Unwrap() error { return e.err }

func admissionUnknown(err error) error {
	if err == nil {
		return nil
	}
	return &admissionUnknownError{err: err}
}

// verifiedConfigStaleAfter reports whether a launch failure is evidence
// against the verified config it reused: every failure except a gated
// refusal for want of proof.
func verifiedConfigStaleAfter(err error) bool {
	var unknown *admissionUnknownError
	return err != nil && !errors.As(err, &unknown)
}

// postLaunchSystemProbesApply reports whether the MoE post-launch system
// overhead and VRAM-delta probes may run: they read nvidia-smi and CUDA log
// tags into a cache keyed by hardware only, which a gated launch must not
// write.
func postLaunchSystemProbesApply(be *backendInfo, caps *detect.Capabilities) bool {
	return !nonCUDAAdmissionApplies(be, caps, hostPCIDisplays)
}

// stagedPrefillRaiseApplies reports whether the staged-prefill microbatch
// raise may be tried: it prices its rungs with CUDA rows only, so not on the
// gated path.
func stagedPrefillRaiseApplies(be *backendInfo, runtimeCaps *detect.Capabilities) bool {
	return !nonCUDAAdmissionApplies(be, runtimeCaps, hostPCIDisplays)
}

// launchRowViews maps the device ordinals a non-CUDA launch's log names
// ("Vulkan1" is ordinal 1) to the launch's GPU indexes, so what the log
// measured can be recorded for the right card. The table is the selection's
// own row-to-GPU table (vendorDevice.Row to Host), the one the launch was
// planned and admitted with, and it is used only when this log's "using
// device" lines name the planned cards (the check postLoadDeviceCheck makes
// before a launch serves). A CUDA-family launch, a launch without a vendor
// selection, or a log that does not prove the order gets ok=false.
func launchRowViews(req *launchRequest, be *backendInfo, serverLog string) (prefix string, views map[int]int, ok bool) {
	prefix = admissionRowPrefix(be)
	if prefix == "" || req == nil || req.vendorSelection == nil || len(req.vendorSelection.Devices) == 0 {
		return "", nil, false
	}
	if checkUsingDevices(req.vendorSelection, serverLog, true) != nil {
		return "", nil, false
	}
	views = map[int]int{}
	for _, d := range req.vendorSelection.Devices {
		ordinal, err := strconv.Atoi(strings.TrimPrefix(d.Row, prefix))
		if !strings.HasPrefix(d.Row, prefix) || err != nil || ordinal < 0 {
			return "", nil, false
		}
		views[ordinal] = d.Host
	}
	return prefix, views, true
}

// admissionDevice is one device of a gated launch.
type admissionDevice struct {
	Row     string // the backend's name, prefix + ordinal: "Vulkan1"
	View    int    // the launch's GPU index (runtime caps): placement, -ts, --device
	Name    string
	TotalMB int
	PCI     string // canonical; "" when detection reported none (vulkaninfo)
	Vendor  string // the inventory's vendor at PCI; "" when unknown
	FreeOK  bool
	FreeMB  int      // the admission figure: the minimum over every ok reader
	Sources []string // "reader=MiB" for each ok reading
	Reasons []string // why a reader gave no reading
}

// admissionRows maps the oracle's rows to the launch's devices for one
// admission attempt. A nil *admissionRows is today's CUDA mapping.
type admissionRows struct {
	prefix  string
	devices []admissionDevice // in ordinal order, which is view order
	// unused holds the rows of mapped devices that no oracle argv of the
	// attempt selects (useSelected): they stay in the map (order check,
	// indistinguishable cards) but are never charged or admitted against.
	unused map[string]bool
	// marginByGPU is the mixed-vendor mode's VRAM margin per view GPU
	// (mixedAdmissionMarginsMB); nil outside the mode.
	marginByGPU map[int]int
}

// chargesMargin reports whether view GPU idx is charged the mode's margin
// instead of the unmeasured overhead.
func (r *admissionRows) chargesMargin(idx int) bool {
	return r != nil && r.marginByGPU[idx] > placement.UnmeasuredCUDAOverheadMB
}

// mapped finds a device of the map, selected by the argv or not.
func (r *admissionRows) mapped(name string) (admissionDevice, bool) {
	if r == nil {
		return admissionDevice{}, false
	}
	for _, d := range r.devices {
		if d.Row == name {
			return d, true
		}
	}
	return admissionDevice{}, false
}

// device finds a mapped device the launch uses: one an oracle argv selects.
func (r *admissionRows) device(name string) (admissionDevice, bool) {
	d, ok := r.mapped(name)
	if !ok || r.unused[name] {
		return admissionDevice{}, false
	}
	return d, true
}

// oracleDevices is the device list one oracle argv selects, read as
// llama.cpp's parser reads it (common/arg.cpp): -dev or --device, the last
// occurrence winning, over LLAMA_ARG_DEVICE in the environment; a comma list
// of names matched case-insensitively (ggml_backend_dev_by_name); "none" as
// the sole entry selects no device. Without either, every device.
type oracleDevices struct {
	all   bool
	names []string
}

// oracleDeviceSelection reads the selection from the argv the oracle
// receives (fitPreflightArgs: --device=X already split) and the environment
// it inherits. A malformed selection is an error, never "every device": a
// flag without a value (last, or followed by another flag) or an empty name.
func oracleDeviceSelection(argv, environ []string) (oracleDevices, error) {
	value, source, set := "", "LLAMA_ARG_DEVICE", false
	for _, kv := range environ {
		if key, val, ok := strings.Cut(kv, "="); ok && key == "LLAMA_ARG_DEVICE" {
			value, set = val, true
		}
	}
	for i := 0; i < len(argv); i++ {
		if argv[i] != "-dev" && argv[i] != "--device" {
			continue
		}
		if i+1 >= len(argv) || strings.HasPrefix(argv[i+1], "-") {
			return oracleDevices{}, fmt.Errorf("the memory oracle argv has %s without a device list; refusing", argv[i])
		}
		value, source, set = argv[i+1], argv[i], true
		i++
	}
	switch {
	case !set:
		return oracleDevices{all: true}, nil
	case value == "none":
		return oracleDevices{}, nil
	}
	names := strings.Split(value, ",")
	for _, name := range names {
		if name == "" {
			return oracleDevices{}, fmt.Errorf("the memory oracle's device list %s %q has an empty device name; refusing", source, value)
		}
	}
	return oracleDevices{names: names}, nil
}

func (s oracleDevices) selects(row string) bool {
	if s.all {
		return true
	}
	for _, name := range s.names {
		if strings.EqualFold(name, row) {
			return true
		}
	}
	return false
}

func (s oracleDevices) String() string {
	switch {
	case s.all:
		return "every device"
	case len(s.names) == 0:
		return "--device none"
	}
	return "--device " + strings.Join(s.names, ",")
}

// useSelected marks the mapped devices that none of the attempt's oracle
// argvs selects as unused: they get no model, KV or compute, so they are not
// charged and their free memory admits nothing.
func (r *admissionRows) useSelected(sels ...oracleDevices) {
	if r == nil {
		return
	}
	r.unused = nil
	for _, m := range r.devices {
		selected := false
		for _, s := range sels {
			selected = selected || s.selects(m.Row)
		}
		if !selected {
			if r.unused == nil {
				r.unused = map[string]bool{}
			}
			r.unused[m.Row] = true
		}
	}
}

// index is the view index an oracle row names.
func (r *admissionRows) index(name string) (int, bool) {
	if r == nil {
		return cudaDeviceIndex(name)
	}
	d, ok := r.device(name)
	return d.View, ok
}

// freeMB is the free memory admission charges a view GPU against. Gated, it
// is 0 for a device without an ok reading; checkMemory refuses those first.
func (r *admissionRows) freeMB(g detect.GPU) int {
	if r == nil {
		return g.VRAMFreeMB()
	}
	for _, d := range r.devices {
		if d.View == g.Index && d.FreeOK {
			return d.FreeMB
		}
	}
	return 0
}

// overheadByGPU is the per-device runtime overhead reserve. A measured CUDA
// overhead is not evidence for another backend on the same card (the system
// cache is keyed by hardware only), so a gated device keeps the unmeasured
// reserve, raised to the mixed-vendor mode's per-card margin when that is
// larger.
func (r *admissionRows) overheadByGPU(cacheDir string, gpus []detect.GPU) map[int]int {
	if r == nil {
		return placement.PlanningCUDAOverheadByGPU(cacheDir, gpus)
	}
	out := map[int]int{}
	for _, g := range gpus {
		out[g.Index] = max(placement.UnmeasuredCUDAOverheadMB, r.marginByGPU[g.Index])
	}
	return out
}

// checkRows requires the rows of an oracle run whose argv selects every
// device to match the map (checkSelectedRows).
func (r *admissionRows) checkRows(devs []preflightDevice) error {
	return r.checkSelectedRows(devs, oracleDevices{all: true})
}

// checkSelectedRows requires one oracle run's rows to match the map under
// the device selection of that run's argv: one row for every mapped device
// the argv selects (0/0/0 is fine, absence is not: a missing row would
// compare nothing and admit, as "fits ()" did); no nonzero row, and at most
// one row, for a mapped device it excludes (the oracle prints none for it);
// exactly one Host row under --device none; every device it names in the
// map; and no nonzero row that names no device of the map (an empty one is
// an idle device and is ignored).
func (r *admissionRows) checkSelectedRows(devs []preflightDevice, sel oracleDevices) error {
	if r == nil {
		return nil
	}
	for _, m := range r.devices {
		n, nonzero := 0, false
		for _, d := range devs {
			if d.Name == m.Row {
				n++
				nonzero = nonzero || d.TotalMB() != 0
			}
		}
		if sel.selects(m.Row) {
			if n != 1 {
				return fmt.Errorf("the memory oracle printed %d rows for %s (GPU %d), want exactly one (map: %s; oracle argv: %s); refusing", n, m.Row, m.View, r.describe(), sel)
			}
		} else if n > 1 || nonzero {
			return fmt.Errorf("the memory oracle printed memory on %s (GPU %d), which its argv does not select (map: %s; oracle argv: %s); refusing", m.Row, m.View, r.describe(), sel)
		}
	}
	if !sel.all && len(sel.names) == 0 {
		// --device none: the whole model is on the host, so the Host row is
		// the run's only proof and must be there, once.
		n := 0
		for _, d := range devs {
			if d.Name == "Host" {
				n++
			}
		}
		if n != 1 {
			return fmt.Errorf("the memory oracle printed %d Host rows under --device none, want exactly one; refusing", n)
		}
	}
	for _, name := range sel.names {
		known := false
		for _, m := range r.devices {
			known = known || strings.EqualFold(name, m.Row)
		}
		if !known {
			return fmt.Errorf("the memory oracle argv selects device %q that this launch's device map does not contain (map: %s); refusing", name, r.describe())
		}
	}
	for _, d := range devs {
		if d.Name == "Host" || d.TotalMB() == 0 {
			continue
		}
		if _, ok := r.mapped(d.Name); !ok {
			return fmt.Errorf("the memory oracle printed device row %s that this launch's device map does not contain (map: %s); refusing", d.Name, r.describe())
		}
	}
	return nil
}

// checkMemory refuses a device row whose free memory is unknown.
func (r *admissionRows) checkMemory(devs []preflightDevice) error {
	if r == nil {
		return nil
	}
	for _, d := range devs {
		dev, ok := r.device(d.Name)
		if !ok || dev.FreeOK {
			continue
		}
		pci := dev.PCI
		if pci == "" {
			pci = "unknown"
		}
		return fmt.Errorf("free memory of %s (%s, PCI %s) is unknown: %s", dev.Row, dev.Name, pci, strings.Join(dev.Reasons, "; "))
	}
	return nil
}

func (r *admissionRows) describe() string {
	parts := make([]string, 0, len(r.devices))
	for _, d := range r.devices {
		parts = append(parts, fmt.Sprintf("%s=GPU %d", d.Row, d.View))
	}
	return strings.Join(parts, ", ")
}

// summary is one line per launch attempt: each row's device and the readings
// behind its free figure.
func (r *admissionRows) summary() string {
	parts := make([]string, 0, len(r.devices))
	for _, d := range r.devices {
		pci := d.PCI
		if pci == "" {
			pci = "PCI unknown"
		}
		free := "free unknown"
		if d.FreeOK {
			free = fmt.Sprintf("free %d MiB", d.FreeMB)
		}
		readings := append(append([]string(nil), d.Sources...), d.Reasons...)
		unused := ""
		if r.unused[d.Row] {
			unused = ", not selected by --device: not charged"
		}
		parts = append(parts, fmt.Sprintf("%s = GPU %d (%s, %s%s): %s [%s]", d.Row, d.View, d.Name, pci, unused, free, strings.Join(readings, "; ")))
	}
	return strings.Join(parts, ", ")
}

// admissionListing is the backend's own listing under this process's
// environment, which is the launch's (the visibility export is already set),
// never served from the cache: its free figures are read.
var admissionListing = func(path string) (string, error) {
	res := devicelist.Run(devicelist.Probe{Binary: path, Timeout: devicelist.DefaultTimeout, NoCache: true})
	if res.TimedOut {
		return "", fmt.Errorf("%s --list-devices timed out", path)
	}
	if res.Err != nil {
		return "", fmt.Errorf("%s --list-devices: %w", path, res.Err)
	}
	return res.Output, nil
}

// amdgpuSysfsRoot is the file-system root of the amdgpu memory reader (a
// test seam).
var amdgpuSysfsRoot = "/"

// listedMemory is one "  <Prefix><k>: <description> (T MiB, F MiB free)"
// line of --list-devices (llama.cpp common/arg.cpp).
type listedMemory struct {
	Ordinal int
	Name    string
	TotalMB int
	FreeMB  int
}

func parseListedMemory(prefix, out string) []listedMemory {
	line := regexp.MustCompile(`^\s*` + regexp.QuoteMeta(prefix) + `(\d+):\s*(.+?)\s*\((\d+) MiB, (\d+) MiB free\)\s*$`)
	var listed []listedMemory
	for _, text := range strings.Split(out, "\n") {
		m := line.FindStringSubmatch(text)
		if m == nil {
			continue
		}
		ordinal, _ := strconv.Atoi(m[1])
		total, _ := strconv.Atoi(m[3])
		free, _ := strconv.Atoi(m[4])
		listed = append(listed, listedMemory{Ordinal: ordinal, Name: m[2], TotalMB: total, FreeMB: free})
	}
	return listed
}

// admissionTotalMatches allows the spread APIs report for one card (NVML and
// Vulkan differ by a few hundred MiB), as matchBackendDevices does.
func admissionTotalMatches(reported, detected int) bool {
	diff := reported - detected
	if diff < 0 {
		diff = -diff
	}
	return diff <= detected/10+256
}

// amdgpuVRAMFree reads whole-card VRAM from amdgpu sysfs: every process's
// use, floored to MiB free. A card that is runtime-suspended (or changing
// state) is not read: the read would wake it.
func amdgpuVRAMFree(pci string) (freeMB, totalMB int, reason string, ok bool) {
	dir := filepath.Join(amdgpuSysfsRoot, "sys", "bus", "pci", "devices", pci)
	read := func(name string) (int64, bool) {
		data, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			return 0, false
		}
		v, err := strconv.ParseInt(strings.TrimSpace(string(data)), 10, 64)
		return v, err == nil
	}
	if data, err := os.ReadFile(filepath.Join(dir, "power", "runtime_status")); err == nil {
		// "unsupported" means runtime PM is off: the card never suspends.
		switch status := strings.TrimSpace(string(data)); status {
		case "suspended", "suspending", "resuming", "error":
			return 0, 0, "sysfs not read: the card is runtime-" + status, false
		}
	}
	total, okTotal := read("mem_info_vram_total")
	used, okUsed := read("mem_info_vram_used")
	if !okTotal || !okUsed {
		return 0, 0, "sysfs mem_info_vram_total/used unreadable", false
	}
	if total <= 0 || used < 0 || used > total {
		return 0, 0, fmt.Sprintf("sysfs reports %d of %d bytes used", used, total), false
	}
	return int((total - used) >> 20), int(total >> 20), "", true
}

// buildAdmissionRows lists the backend under the launch's environment and
// builds the gated map. The listing must show exactly the launch's GPUs as
// <prefix>0..n-1 in view order, with their names and totals; otherwise the
// order is unverified and the attempt is refused. Free memory per device is
// the minimum of every ok reader:
//   - nvml: an NVIDIA card's detected figure (nvidia-smi, refreshed at the
//     launch boundary, net of seated companions), only with a PCI address
//     the inventory names as NVIDIA;
//   - listing: the backend's free figure, only when it is below the total
//     (Vulkan reports the whole heap as free without VK_EXT_memory_budget);
//   - sysfs: amdgpu mem_info_vram_*, only for a card the inventory names as
//     AMD at its PCI address.
//
// baselineServing marks a calibration prescreen while the baseline still
// holds its memory: the live listing and sysfs figures would count it, so
// they are not used and a device without another reading is unknown.
//
// ownServerMB is what our own running server holds per card (PCI address),
// added back to the live listing and sysfs readings: the dry run plans with
// that memory counted as free, and its check must price the same view. Nil
// for a launch.
func buildAdmissionRows(be *backendInfo, caps *detect.Capabilities, inventory []detect.PCIDisplay, baselineServing bool, ownServerMB map[string]int) (*admissionRows, error) {
	rows, err := buildAdmissionRowsChecked(be, caps, inventory, baselineServing, ownServerMB)
	if err != nil {
		return nil, fmt.Errorf("%v; select the launch's devices with --gpus, or unset GGRUN_EXPERIMENTAL_AMD for the unchecked path", err)
	}
	return rows, nil
}

func buildAdmissionRowsChecked(be *backendInfo, caps *detect.Capabilities, inventory []detect.PCIDisplay, baselineServing bool, ownServerMB map[string]int) (*admissionRows, error) {
	prefix := admissionRowPrefix(be)
	gpus := append([]detect.GPU(nil), caps.GPUs...)
	sort.Slice(gpus, func(i, j int) bool { return gpus[i].Index < gpus[j].Index })
	for pos, g := range gpus {
		if g.Index != pos {
			return nil, fmt.Errorf("%s device order could not be verified: the launch's GPU indexes are not 0..%d", prefix, len(gpus)-1)
		}
	}
	out, err := admissionListing(be.Path)
	if err != nil {
		return nil, fmt.Errorf("%s device order could not be verified: %v", prefix, err)
	}
	listed := parseListedMemory(prefix, out)
	if len(listed) != len(gpus) {
		return nil, fmt.Errorf("%s device order could not be verified: the backend lists %d %s devices under this launch's environment, the plan uses %d", prefix, len(listed), prefix, len(gpus))
	}
	vendorAt := map[string]string{}
	for _, d := range inventory {
		vendorAt[d.Address] = d.Vendor
	}
	rows := &admissionRows{prefix: prefix}
	for pos, g := range gpus {
		l := listed[pos]
		if l.Ordinal != pos || !strings.EqualFold(strings.TrimSpace(l.Name), strings.TrimSpace(g.Name)) || !admissionTotalMatches(l.TotalMB, g.VRAMTotalMB) {
			return nil, fmt.Errorf("%s device order could not be verified: %s%d is %s (%d MiB), the plan expects %s (%d MiB) there",
				prefix, prefix, l.Ordinal, l.Name, l.TotalMB, g.Name, g.VRAMTotalMB)
		}
		d := admissionDevice{Row: prefix + strconv.Itoa(pos), View: g.Index, Name: g.Name, TotalMB: g.VRAMTotalMB}
		if pci, ok := detect.CanonicalPCIAddress(g.PCIBusID); ok {
			d.PCI, d.Vendor = pci, vendorAt[pci]
		}
		var readings []int
		reading := func(source string, mb int) {
			d.Sources = append(d.Sources, fmt.Sprintf("%s=%d", source, mb))
			readings = append(readings, mb)
		}
		// A live reading with our own server's memory counted as free.
		liveReading := func(source string, mb int) {
			held := ownServerMB[d.PCI]
			if held <= 0 {
				reading(source, mb)
				return
			}
			credited := min(mb+held, g.VRAMTotalMB)
			d.Sources = append(d.Sources, fmt.Sprintf("%s=%d+own-server %d", source, mb, held))
			readings = append(readings, credited)
		}
		if d.Vendor == "nvidia" {
			reading("nvml", g.VRAMFreeMB())
		}
		if baselineServing {
			d.Reasons = append(d.Reasons, "the live listing and sysfs figures would count the serving baseline")
		} else {
			if l.FreeMB < l.TotalMB {
				liveReading("listing", l.FreeMB)
			} else {
				d.Reasons = append(d.Reasons, "the backend listing reports the whole heap as free (no memory budget)")
			}
			if d.Vendor == "amd" {
				free, total, why, ok := amdgpuVRAMFree(d.PCI)
				switch {
				case !ok:
					d.Reasons = append(d.Reasons, why)
				case !admissionTotalMatches(total, g.VRAMTotalMB):
					d.Reasons = append(d.Reasons, fmt.Sprintf("sysfs total %d MiB does not match the card's %d MiB", total, g.VRAMTotalMB))
				default:
					liveReading("sysfs", free)
				}
			}
		}
		if d.PCI == "" {
			d.Reasons = append(d.Reasons, "no PCI address, so no NVML or sysfs reading")
		}
		if len(readings) > 0 {
			d.FreeOK = true
			d.FreeMB = g.VRAMFreeMB() // never above detection's figure, which carries companion reservations
			for _, mb := range readings {
				d.FreeMB = min(d.FreeMB, mb)
			}
		}
		rows.devices = append(rows.devices, d)
	}
	rows.chargeIndistinguishable()
	return rows, nil
}

// chargeIndistinguishable charges each of two or more cards that the listing
// cannot tell apart (same name, totals within the order check's tolerance) against the smallest
// free figure of the set: which ordinal is which card is not proven before
// load, so a swap must not admit a plan against the emptier card. One member
// without an ok reading leaves the whole set unknown.
func (r *admissionRows) chargeIndistinguishable() {
	// The same tolerance the order check accepts: two cards it cannot tell
	// apart there are not told apart here either.
	alike := func(a, b admissionDevice) bool {
		return strings.EqualFold(strings.TrimSpace(a.Name), strings.TrimSpace(b.Name)) &&
			(admissionTotalMatches(a.TotalMB, b.TotalMB) || admissionTotalMatches(b.TotalMB, a.TotalMB))
	}
	out := make([]admissionDevice, len(r.devices))
	copy(out, r.devices)
	for i, a := range r.devices {
		for j, b := range r.devices {
			if i == j || !alike(a, b) {
				continue
			}
			switch {
			case !b.FreeOK:
				out[i].FreeOK = false
				out[i].Reasons = append(out[i].Reasons, fmt.Sprintf("indistinguishable from %s, whose free memory is unknown", b.Row))
			case out[i].FreeOK && b.FreeMB < out[i].FreeMB:
				out[i].FreeMB = b.FreeMB
				out[i].Sources = append(out[i].Sources, fmt.Sprintf("indistinguishable-from-%s=%d", b.Row, b.FreeMB))
			}
		}
	}
	r.devices = out
}

// nonCUDAEmbeddedMTPReservation is the embedded-MTP charge for gated rows:
// today's KV and compute terms plus the three the oracle cannot price
// (placement.EmbeddedMTPExtraReservation). All terms are charged on every
// device row: which device holds the NextN block, the recurrent layers and
// the output is not proven here, so a multi-device plan over-reserves.
func nonCUDAEmbeddedMTPReservation(adm *admissionRows, model *placement.ModelProfile, strategy *placement.Strategy, target []preflightDevice, contextMB, computeFloorMB int) ([]preflightDevice, error) {
	extra, err := placement.EmbeddedMTPExtraReservation(model, strategy)
	if err != nil {
		return nil, fmt.Errorf("embedded MTP memory terms are unknown (%v); rerun with --spec off to skip this check", err)
	}
	var rows []preflightDevice
	var terms []string
	for _, d := range target {
		if _, ok := adm.device(d.Name); !ok {
			continue
		}
		computeMB := max(d.ComputeMB, computeFloorMB)
		// The recurrent snapshots and h_nextn do not scale with context, so
		// they stay out of ContextMB, which recovery prices per token.
		rows = append(rows, preflightDevice{
			Name:          d.Name,
			ModelMB:       extra.NextNWeightsMB,
			ContextMB:     contextMB,
			ComputeMB:     computeMB,
			UnaccountedMB: extra.RSSnapshotMB + extra.HNextnMB,
		})
		terms = append(terms, fmt.Sprintf("%s kv=%d compute=%d nextn=%d rs=%d h_nextn=%d", d.Name, contextMB, computeMB, extra.NextNWeightsMB, extra.RSSnapshotMB, extra.HNextnMB))
	}
	if len(rows) == 0 {
		return nil, fmt.Errorf("embedded MTP has no measured %s device rows; rerun with --spec off to skip this check", adm.prefix)
	}
	fmt.Fprintf(os.Stderr, "[launch] embedded MTP reservation: %s MiB\n", strings.Join(terms, "; "))
	return rows, nil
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
