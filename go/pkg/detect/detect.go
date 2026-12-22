package detect

import (
	"bytes"
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"os/exec"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/raketenkater/ggrun/pkg/boundexec"
)

// Capabilities represents the full hardware and environment profile.
type Capabilities struct {
	OS                        string    `json:"os"`
	Arch                      string    `json:"arch"`
	GPUs                      []GPU     `json:"gpus"`
	RAM                       RAMInfo   `json:"ram"`
	CPU                       CPUInfo   `json:"cpu"`
	Backends                  []Backend `json:"backends"`
	HostMemoryBandwidthMBps   int       `json:"host_memory_bandwidth_mbps,omitempty"`
	HostMemoryBandwidthSource string    `json:"host_memory_bandwidth_source,omitempty"`
	// GPUStateUnknown is set when a GPU probe did not answer in time. The
	// GPU list is then not evidence of "no GPU", and the planner refuses to
	// place on it (unknown stays unknown).
	GPUStateUnknown string `json:"gpu_state_unknown,omitempty"`
	// AMDDefault is set only on a view RESERVED_GPUS made (FreeGPUs.View).
	AMDDefault *AMDDefault `json:"-"`
}

// nvidiaProbeTimeout bounds each nvidia-smi call. Tests shorten it.
var nvidiaProbeTimeout = boundexec.ProbeTimeout

// GPU represents a single GPU device.
type GPU struct {
	Index           int    `json:"index"`
	Name            string `json:"name"`
	VRAMTotalMB     int    `json:"vram_total_mb"`
	VRAMUsedMB      int    `json:"vram_used_mb,omitempty"`
	VRAMReservedMB  int    `json:"vram_reserved_mb,omitempty"`
	Driver          string `json:"driver,omitempty"`
	PCIGen          int    `json:"pci_gen,omitempty"`
	PCILanes        int    `json:"pci_lanes,omitempty"`
	BandwidthMBps   int    `json:"bandwidth_mbps,omitempty"`
	BandwidthSource string `json:"bandwidth_source,omitempty"`
	// MemClockMHz and MemBandwidthMBps describe VRAM, not the PCIe link.
	// BandwidthMBps above is link bandwidth, which is what a streaming MoE
	// cares about; a fully-resident dense model reads its weights out of VRAM
	// once per token and is bounded by MemBandwidthMBps instead. Zero means
	// unknown (card not in the bus-width table), and callers fall back to
	// BandwidthMBps.
	MemClockMHz      int    `json:"mem_clock_mhz,omitempty"`
	MemBandwidthMBps int    `json:"mem_bandwidth_mbps,omitempty"`
	PCIBusID         string `json:"pci_bus_id,omitempty"`
	ComputeCap       string `json:"compute_cap,omitempty"`
	// RootLinkGen and RootLinkWidth are PCIDisplay's: the narrowest link on
	// the way to the root complex, independent of the idle speed. Known only
	// for cards taken from the PCI inventory; never part of an evidence key.
	RootLinkGen   int `json:"root_link_gen,omitempty"`
	RootLinkWidth int `json:"root_link_width,omitempty"`
	// VRAMHeldBackMB is the VRAM margin ApplyVRAMHeadroom took out of
	// VRAMTotalMB. Planning sees the smaller total; evidence recorded for
	// the card is keyed by its own total (VRAMTotalMB + VRAMHeldBackMB).
	VRAMHeldBackMB int `json:"-"`
}

// RAMInfo represents system memory.
type RAMInfo struct {
	TotalMB int `json:"total_mb"`
	FreeMB  int `json:"free_mb"`
}

// CPUInfo represents CPU details.
type CPUInfo struct {
	Model   string `json:"model"`
	Cores   int    `json:"cores"`
	Threads int    `json:"threads"`
	Flags   string `json:"flags,omitempty"`
	// PhysicalIDs are the lowest logical CPU of each physical core. Prefill and
	// decode GEMM on CPU experts are DRAM-bandwidth bound; pinning llama.cpp to
	// these IDs keeps both agent phases off hyperthread siblings.
	PhysicalIDs []int `json:"physical_ids,omitempty"`
}

// Backend represents a discovered inference backend binary.
type Backend struct {
	Name    string `json:"name"`
	Path    string `json:"path"`
	Version string `json:"version,omitempty"`
}

// Detect probes the system and returns capabilities.
func Detect() (*Capabilities, error) { return DetectFor(nil) }

// DetectFor is Detect for a launch that runs only on the GPUs own picks from
// the detected ones: a reading that still changes on another card is not waited
// for. A nil own is every card.
func DetectFor(own func([]GPU) []GPU) (*Capabilities, error) {
	gpus, nvidiaErr := detectNVIDIA()
	unknown := ""
	if boundexec.IsTimeout(nvidiaErr) {
		// A hung nvidia-smi says nothing about which GPUs exist or how much
		// memory they have free. Falling back to another vendor or to CPU-only
		// would plan on a guess.
		unknown = nvidiaErr.Error()
		boundexec.Report(nvidiaErr, "GPU state unknown; ggrun will not place a model until it answers")
	}
	if len(gpus) == 0 && unknown == "" {
		gpus = detectVulkanGPUs()
	}
	if len(gpus) == 0 && unknown == "" {
		gpus = detectAppleSilicon()
	}
	if unknown == "" {
		settleGPUFreeVRAM(gpus, own)
	}

	ram := detectRAM()
	cpu := detectCPU()
	backends := detectBackends()

	caps := &Capabilities{
		OS:       runtime.GOOS,
		Arch:     runtime.GOARCH,
		GPUs:     gpus,
		RAM:      ram,
		CPU:      cpu,
		Backends: backends,
		// Set only by a probe timeout, never by an ordinary failure.
		GPUStateUnknown: unknown,
	}
	// A profile is optional measured evidence. Missing, corrupt, or stale
	// profiles never make hardware detection fail: the PCIe topology derived
	// above remains the conservative fallback.
	_ = ApplyCachedBandwidthProfile(caps)
	return caps, nil
}

func detectNVIDIA() ([]GPU, error) {
	out, err := boundexec.Output(nvidiaProbeTimeout, "nvidia-smi",
		"--query-gpu=index,pci.bus_id,name,memory.total,memory.used,memory.free,driver_version,compute_cap,clocks.max.memory",
		"--format=csv,noheader,nounits")
	if err != nil {
		return nil, err
	}
	// Query PCIe bandwidth separately. Link speed often idles down to Gen1 when
	// the GPU is not busy, so current gen is not a stable performance signal.
	// Lane width is different: on mixed-slot/riser systems a GPU can be physically
	// limited to x1/x4 even though the card's advertised max width is x16. Use
	// max gen with observed current width when current width is lower than max;
	// otherwise keep max gen/width. Non-NVIDIA and unknown platforms leave
	// bandwidth empty, and placement falls back to neutral free-VRAM weighting.
	pcieOut, pcieErr := boundexec.Output(nvidiaProbeTimeout, "nvidia-smi",
		"--query-gpu=pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max",
		"--format=csv,noheader,nounits")
	boundexec.Report(pcieErr, "PCIe link data unknown; bandwidth falls back to sysfs")
	pcieLinks := parseNVIDIAPCIeLinks(string(pcieOut))

	var gpus []GPU
	for i, line := range strings.Split(strings.TrimSpace(string(out)), "\n") {
		parts := strings.Split(line, ", ")
		if len(parts) < 7 {
			continue
		}
		idx, _ := strconv.Atoi(strings.TrimSpace(parts[0]))
		pciBusID := strings.TrimSpace(parts[1])
		vramTotal, _ := strconv.Atoi(strings.TrimSpace(parts[3]))
		vramUsed, _ := strconv.Atoi(strings.TrimSpace(parts[4]))
		vramFree, _ := strconv.Atoi(strings.TrimSpace(parts[5]))
		vramReserved := vramTotal - vramUsed - vramFree
		if vramReserved < 0 {
			vramReserved = 0
		}
		driver := ""
		if len(parts) >= 7 {
			driver = strings.TrimSpace(parts[6])
		}
		computeCap := ""
		if len(parts) >= 8 {
			computeCap = strings.TrimSpace(parts[7])
		}
		gpu := GPU{
			Index:          idx,
			Name:           strings.TrimSpace(parts[2]),
			VRAMTotalMB:    vramTotal,
			VRAMUsedMB:     vramUsed,
			VRAMReservedMB: vramReserved,
			Driver:         driver,
			PCIBusID:       pciBusID,
			ComputeCap:     computeCap,
		}
		// VRAM bandwidth: the memory clock comes from nvidia-smi, the bus width
		// from the name table. Unknown cards leave both zero and dense placement
		// falls back to PCIe weighting.
		if len(parts) >= 9 {
			if mhz, err := strconv.Atoi(strings.TrimSpace(parts[8])); err == nil && mhz > 0 {
				gpu.MemClockMHz = mhz
				gpu.MemBandwidthMBps = memoryBandwidthMBps(gpu.Name, mhz)
			}
		}
		// Parse PCIe bandwidth.
		if i < len(pcieLinks) {
			applyNVIDIAPCIeLink(&gpu, pcieLinks[i])
		}
		// Fallback: if nvidia-smi returned no usable PCIe data, try sysfs.
		if gpu.BandwidthMBps <= 0 && gpu.PCIBusID != "" {
			gpu.BandwidthMBps = pcieBandwidthFromSysfs(gpu.PCIBusID)
			if gpu.BandwidthMBps > 0 {
				gpu.BandwidthSource = "sysfs_max"
			}
		}
		gpus = append(gpus, gpu)
	}

	// Sort GPUs by PCI bus ID ascending to match CUDA_DEVICE_ORDER=PCI_BUS_ID.
	// The Go server sets this env var when launching llama-server, so CUDA
	// assigns device 0 to the lowest PCI bus ID. Re-index 0..N-1.
	sort.Slice(gpus, func(i, j int) bool {
		return gpus[i].PCIBusID < gpus[j].PCIBusID
	})
	for i := range gpus {
		gpus[i].Index = i
	}

	return gpus, nil
}

// settleGPUFreeVRAM guards against a race where a just-killed process's VRAM
// hasn't finished being reclaimed by the driver at the moment ggrun samples
// it. Placement made on that stale reading can wrongly exclude a GPU that is
// actually free, dumping the whole model onto a different GPU and system RAM
// instead — reproduced 2026-07-08 twice (tensor-split 0.00,0.00,1.00 and
// 0.00,1.00,0.00) immediately after killing a prior server. Idle GPUs
// (already near zero) skip the check entirely — the race only matters when
// there's real reported usage that might actually be stale. Bounded to a few
// hundred ms in the common (already-stable) case, up to ~1.6s worst case.
// Cards that own leaves out keep their first reading.
func settleGPUFreeVRAM(gpus []GPU, own func([]GPU) []GPU) {
	if !anyMeaningfulUsage(gpus) {
		return
	}
	others := map[string]bool{}
	if own != nil {
		mine := own(gpus)
		if !anyMeaningfulUsage(mine) {
			return
		}
		for _, g := range gpus {
			others[g.PCIBusID] = !slices.ContainsFunc(mine, func(m GPU) bool { return m.Index == g.Index })
		}
	}
	const maxAttempts = 4
	const settleDelay = 400 * time.Millisecond
	prev := busIDUsageMap(gpus)
	for attempt := 0; attempt < maxAttempts; attempt++ {
		time.Sleep(settleDelay)
		cur := queryNVIDIAMemory()
		if cur == nil {
			return // nvidia-smi unavailable this round; keep the original reading
		}
		maps.DeleteFunc(cur, func(bus string, _ nvidiaMemorySample) bool { return others[bus] })
		if applySettleRound(gpus, prev, cur, settleStableThresholdMB) {
			return
		}
	}
}

const settleStableThresholdMB = 64

// anyMeaningfulUsage reports whether any GPU shows non-trivial VRAM use. An
// idle machine (all near zero) can never be mid-teardown, so it skips the
// settle delay entirely — the race only matters when there's real reported
// usage that might actually be stale.
func anyMeaningfulUsage(gpus []GPU) bool {
	for _, g := range gpus {
		if g.VRAMUsedMB > settleStableThresholdMB {
			return true
		}
	}
	return false
}

// busIDUsageMap snapshots each GPU's VRAMUsedMB keyed by PCI bus ID — the one
// identifier stable across nvidia-smi's own (un-resorted) enumeration and
// detectNVIDIA's PCI-bus-ID-sorted GPU list. Using Index instead would
// silently compare the wrong devices on any box where those two orderings
// differ (true on this box: PCIe positions don't match nvidia-smi's default
// CUDA enumeration).
func busIDUsageMap(gpus []GPU) map[string]int {
	m := make(map[string]int, len(gpus))
	for _, g := range gpus {
		if g.PCIBusID != "" {
			m[g.PCIBusID] = g.VRAMUsedMB
		}
	}
	return m
}

// applySettleRound merges one fresh nvidia-smi reading into gpus and prev
// (both updated in place, keyed by PCI bus ID) and reports whether every GPU's
// reading moved by no more than thresholdMB since the previous round —
// "stopped changing" is the signal that any post-kill VRAM reclaim has
// finished and the reading can be trusted for placement.
func applySettleRound(gpus []GPU, prev map[string]int, cur map[string]nvidiaMemorySample, thresholdMB int) bool {
	stable := true
	for i := range gpus {
		if gpus[i].PCIBusID == "" {
			continue
		}
		sample, ok := cur[gpus[i].PCIBusID]
		if !ok {
			continue
		}
		u := sample.UsedMB
		delta := u - prev[gpus[i].PCIBusID]
		if delta < 0 {
			delta = -delta
		}
		if delta > thresholdMB {
			stable = false
		}
		prev[gpus[i].PCIBusID] = u
		gpus[i].VRAMUsedMB = u
		reserved := gpus[i].VRAMTotalMB - sample.UsedMB - sample.FreeMB
		if reserved < 0 {
			reserved = 0
		}
		gpus[i].VRAMReservedMB = reserved
	}
	return stable
}

type nvidiaMemorySample struct {
	UsedMB int
	FreeMB int
}

// queryNVIDIAMemory re-samples memory.used and memory.free, keyed by PCI bus ID.
// Returns nil on any failure so the caller falls back to whatever it already
// had rather than zeroing GPUs out.
func queryNVIDIAMemory() map[string]nvidiaMemorySample {
	out, err := boundexec.Output(nvidiaProbeTimeout, "nvidia-smi",
		"--query-gpu=pci.bus_id,memory.used,memory.free",
		"--format=csv,noheader,nounits")
	if err != nil {
		boundexec.Report(err, "keeping the first memory reading")
		return nil
	}
	return parseNVIDIAMemory(string(out))
}

// parseNVIDIAMemory parses `nvidia-smi --query-gpu=pci.bus_id,memory.used,memory.free
// --format=csv,noheader,nounits` output. Split out from queryNVIDIAMemory
// so the parsing logic is testable without shelling out to nvidia-smi.
func parseNVIDIAMemory(out string) map[string]nvidiaMemorySample {
	result := make(map[string]nvidiaMemorySample)
	for _, line := range strings.Split(strings.TrimSpace(out), "\n") {
		parts := strings.Split(line, ", ")
		if len(parts) < 3 {
			continue
		}
		busID := strings.TrimSpace(parts[0])
		used, err := strconv.Atoi(strings.TrimSpace(parts[1]))
		free, freeErr := strconv.Atoi(strings.TrimSpace(parts[2]))
		if err != nil || freeErr != nil || busID == "" {
			continue
		}
		result[busID] = nvidiaMemorySample{UsedMB: used, FreeMB: free}
	}
	if len(result) == 0 {
		return nil
	}
	return result
}

type nvidiaPCIeLink struct {
	currentGen   int
	currentWidth int
	maxGen       int
	maxWidth     int
}

func parseNVIDIAPCIeLinks(out string) []nvidiaPCIeLink {
	var links []nvidiaPCIeLink
	for _, line := range strings.Split(strings.TrimSpace(out), "\n") {
		if strings.TrimSpace(line) == "" {
			continue
		}
		parts := strings.Split(line, ",")
		if len(parts) < 4 {
			continue
		}
		links = append(links, nvidiaPCIeLink{
			currentGen:   parsePositiveInt(parts[0]),
			currentWidth: parsePositiveInt(parts[1]),
			maxGen:       parsePositiveInt(parts[2]),
			maxWidth:     parsePositiveInt(parts[3]),
		})
	}
	return links
}

func parsePositiveInt(s string) int {
	v, err := strconv.Atoi(strings.TrimSpace(s))
	if err != nil || v <= 0 {
		return 0
	}
	return v
}

func applyNVIDIAPCIeLink(gpu *GPU, link nvidiaPCIeLink) {
	if gpu == nil {
		return
	}
	gen, lanes, source := 0, 0, ""
	if link.maxGen > 0 && link.currentWidth > 0 && link.maxWidth > 0 && link.currentWidth < link.maxWidth {
		gen = link.maxGen
		lanes = link.currentWidth
		source = "observed_width"
	} else if link.maxGen > 0 && link.maxWidth > 0 {
		gen = link.maxGen
		lanes = link.maxWidth
		source = "max"
	} else if link.currentGen > 0 && link.currentWidth > 0 {
		gen = link.currentGen
		lanes = link.currentWidth
		source = "current"
	}
	if gen <= 0 || lanes <= 0 {
		return
	}
	gpu.PCIGen = gen
	gpu.PCILanes = lanes
	gpu.BandwidthMBps = pcieBandwidth(gen, lanes)
	gpu.BandwidthSource = source
}

// pcieBandwidth computes PCIe bandwidth in MB/s from generation and lane count.
func pcieBandwidth(gen, lanes int) int {
	// Per-lane bandwidth in MB/s (unidirectional)
	perLane := map[int]int{
		1: 250,
		2: 500,
		3: 985,  // ~984.6 MB/s
		4: 1969, // ~1969.0 MB/s
		5: 3938, // ~3938.0 MB/s
	}
	bw, ok := perLane[gen]
	if !ok {
		bw = 985 // default to gen3
	}
	return bw * lanes
}

// pcieBandwidthFromSysfs tries to read max PCIe link from sysfs.
// Used as fallback when nvidia-smi returns 0 (GPU under load).
func pcieBandwidthFromSysfs(busID string) int {
	if busID == "" {
		return 0
	}
	// busID is like "00000000:01:00.0"
	// sysfs path: /sys/bus/pci/devices/0000:01:00.0/
	dev := strings.TrimPrefix(busID, "0000")
	if dev == busID {
		dev = busID
	}
	sysPath := "/sys/bus/pci/devices/0000" + dev

	// Read max link speed (1=2.5GT/s, 2=5GT/s, 3=8GT/s, 4=16GT/s)
	speedBytes, err := os.ReadFile(sysPath + "/max_link_speed")
	if err != nil {
		return 0
	}
	speedStr := strings.TrimSpace(string(speedBytes))
	// Format: "8.0 GT/s PCIe" or just "8"
	speedStr = strings.TrimSuffix(speedStr, " GT/s")
	speedStr = strings.TrimSuffix(speedStr, " GT/s PCIe")
	speedStr = strings.TrimSpace(speedStr)
	speed, _ := strconv.ParseFloat(speedStr, 64)
	gen := int(speed / 2.5) // 2.5GT/s = Gen1, 5=Gen2, 8=Gen3, 16=Gen4

	// Read max link width
	widthBytes, err := os.ReadFile(sysPath + "/max_link_width")
	if err != nil {
		return 0
	}
	widthStr := strings.TrimSpace(string(widthBytes))
	lanes, _ := strconv.Atoi(widthStr)

	return pcieBandwidth(gen, lanes)
}

// detectAppleSilicon synthesizes a GPU entry for Apple Silicon unified memory.
// There is no nvidia-smi/vulkaninfo equivalent on macOS, so without this a Mac
// reports zero GPUs, placement picks CPUOnly, and the Metal backend is never
// engaged (-ngl 0). llama.cpp's Metal backend can address roughly 75% of
// unified memory (Metal's default recommendedMaxWorkingSetSize).
func detectAppleSilicon() []GPU {
	if runtime.GOOS != "darwin" || runtime.GOARCH != "arm64" {
		return nil
	}
	out, err := exec.Command("sysctl", "-n", "hw.memsize").Output()
	if err != nil {
		return nil
	}
	memBytes, _ := strconv.ParseInt(strings.TrimSpace(string(out)), 10, 64)
	name := "Apple Silicon"
	if out, err := exec.Command("sysctl", "-n", "machdep.cpu.brand_string").Output(); err == nil {
		if s := strings.TrimSpace(string(out)); s != "" {
			name = s
		}
	}
	gpu, ok := appleSiliconGPU(memBytes, name)
	if !ok {
		return nil
	}
	return []GPU{gpu}
}

// appleSiliconGPU builds the unified-memory GPU entry. Split out from
// detectAppleSilicon so the sizing rule is unit-testable off-macOS.
func appleSiliconGPU(memBytes int64, name string) (GPU, bool) {
	if memBytes <= 0 {
		return GPU{}, false
	}
	return GPU{
		Index:       0,
		Name:        name,
		VRAMTotalMB: int(memBytes / 1024 / 1024 * 3 / 4),
	}, true
}

func detectRAM() RAMInfo {
	switch runtime.GOOS {
	case "linux":
		return detectRAMLinux()
	case "darwin":
		return detectRAMDarwin()
	case "windows":
		return detectRAMWindows()
	default:
		return RAMInfo{}
	}
}

func detectRAMLinux() RAMInfo {
	freeMB := detectRAMFreeMB()
	totalMB := freeMB
	// Try to get total from /proc/meminfo on Linux
	if runtime.GOOS == "linux" {
		data, _ := os.ReadFile("/proc/meminfo")
		for _, line := range strings.Split(string(data), "\n") {
			if strings.HasPrefix(line, "MemTotal:") {
				var kb int
				fmt.Sscanf(line, "MemTotal: %d kB", &kb)
				totalMB = kb / 1024
				break
			}
		}
	}
	return RAMInfo{TotalMB: totalMB, FreeMB: freeMB}
}

func detectRAMDarwin() RAMInfo {
	out, err := exec.Command("sysctl", "-n", "hw.memsize").Output()
	if err != nil {
		return RAMInfo{}
	}
	bytes, _ := strconv.ParseInt(strings.TrimSpace(string(out)), 10, 64)
	totalMB := int(bytes / 1024 / 1024)
	freeMB := detectRAMFreeMB()
	if freeMB <= 0 {
		freeMB = totalMB * 80 / 100
	}
	return RAMInfo{TotalMB: totalMB, FreeMB: freeMB}
}

func detectCPU() CPUInfo {
	threads := runtime.NumCPU()
	cores := detectPhysicalCores()
	model := "unknown"
	flags := ""

	if runtime.GOOS == "linux" {
		data, _ := os.ReadFile("/proc/cpuinfo")
		for _, line := range strings.Split(string(data), "\n") {
			if strings.HasPrefix(line, "model name") {
				if parts := strings.SplitN(line, ":", 2); len(parts) == 2 {
					model = strings.TrimSpace(parts[1])
				}
			}
			if strings.HasPrefix(line, "flags") {
				if parts := strings.SplitN(line, ":", 2); len(parts) == 2 {
					flags = strings.TrimSpace(parts[1])
				}
			}
		}
	} else if runtime.GOOS == "darwin" {
		out, _ := exec.Command("sysctl", "-n", "machdep.cpu.brand_string").Output()
		model = strings.TrimSpace(string(out))
	}

	ids := detectPhysicalCPUList()
	if len(ids) > 0 {
		// The sysfs list is filtered through this process's allowed CPU set, so it
		// is a better worker count than the host-wide /proc topology in containers
		// and cpuset-constrained services.
		cores = len(ids)
	}
	if quota := cpuQuotaCores(); quota > 0 && quota < cores {
		cores = quota
	}
	return CPUInfo{
		Model:       model,
		Cores:       cores,
		Threads:     threads,
		Flags:       flags,
		PhysicalIDs: ids,
	}
}

// CompactCPURange formats physical CPU IDs as a llama.cpp --cpu-range value
// when they form one contiguous block (the common 0..N-1 case). An empty
// string means the caller should omit the flag or use a mask instead.
func CompactCPURange(ids []int) string {
	if len(ids) == 0 {
		return ""
	}
	seen := map[int]bool{}
	uniq := make([]int, 0, len(ids))
	for _, id := range ids {
		if id < 0 || seen[id] {
			continue
		}
		seen[id] = true
		uniq = append(uniq, id)
	}
	if len(uniq) == 0 {
		return ""
	}
	sort.Ints(uniq)
	if uniq[len(uniq)-1]-uniq[0]+1 != len(uniq) {
		return ""
	}
	if len(uniq) == 1 {
		return strconv.Itoa(uniq[0])
	}
	return strconv.Itoa(uniq[0]) + "-" + strconv.Itoa(uniq[len(uniq)-1])
}

func detectBackends() []Backend {
	var backends []Backend
	for _, name := range []string{"llama-server", "ik_llama", "ik_llama-server"} {
		path, err := exec.LookPath(name)
		if err != nil {
			continue
		}
		backends = append(backends, Backend{Name: name, Path: path})
	}
	return backends
}

// VRAMFreeMB returns free VRAM for this GPU.
func (g GPU) VRAMFreeMB() int {
	free := g.VRAMTotalMB - g.VRAMUsedMB - g.VRAMReservedMB
	if free < 0 {
		return 0
	}
	return free
}

// ApplyVRAMHeadroom returns a copy of caps with headroomMB of total VRAM held
// back, distributed across GPUs in proportion to their size, so the recommender
// and placement leave a hardware safety margin. headroomMB <= 0 is a no-op.
func ApplyVRAMHeadroom(caps *Capabilities, headroomMB int) *Capabilities {
	shares := VRAMHeadroomSharesMB(caps, headroomMB)
	if shares == nil {
		return caps
	}
	out := *caps
	out.GPUs = make([]GPU, len(caps.GPUs))
	copy(out.GPUs, caps.GPUs)
	for i := range out.GPUs {
		out.GPUs[i].VRAMTotalMB -= shares[i]
		out.GPUs[i].VRAMHeldBackMB += shares[i]
	}
	return &out
}

// VRAMHeadroomSharesMB is the part of headroomMB that ApplyVRAMHeadroom holds
// back on each GPU of caps, in caps.GPUs order; nil when it holds back none.
func VRAMHeadroomSharesMB(caps *Capabilities, headroomMB int) []int {
	if caps == nil || headroomMB <= 0 || len(caps.GPUs) == 0 {
		return nil
	}
	total := caps.TotalVRAM()
	if total <= 0 {
		return nil
	}
	shares := make([]int, len(caps.GPUs))
	for i, g := range caps.GPUs {
		shares[i] = min(headroomMB*g.VRAMTotalMB/total, g.VRAMTotalMB)
	}
	return shares
}

// ApplyRAMHeadroom returns a copy of caps with headroomMB of system RAM held
// back (total and free), so the recommender and placement leave RAM free for
// the rest of the system. headroomMB <= 0 is a no-op.
func ApplyRAMHeadroom(caps *Capabilities, headroomMB int) *Capabilities {
	if caps == nil || headroomMB <= 0 {
		return caps
	}
	out := *caps
	if out.RAM.TotalMB -= headroomMB; out.RAM.TotalMB < 0 {
		out.RAM.TotalMB = 0
	}
	if out.RAM.FreeMB -= headroomMB; out.RAM.FreeMB < 0 {
		out.RAM.FreeMB = 0
	}
	return &out
}

// RAMLimitMB returns the memory one backend may consume while keeping total
// whole-host use at or below percent of physical RAM at the current baseline.
func RAMLimitMB(ram RAMInfo, percent int) int {
	if percent < 1 || percent > 100 || ram.TotalMB <= 0 || ram.FreeMB <= 0 {
		return 0
	}
	usedMB := ram.TotalMB - ram.FreeMB
	if usedMB < 0 {
		usedMB = 0
	}
	targetUsedMB := ram.TotalMB * percent / 100
	limitMB := targetUsedMB - usedMB
	if limitMB < 0 {
		return 0
	}
	if limitMB > ram.FreeMB {
		return ram.FreeMB
	}
	return limitMB
}

// ApplyRAMLimitPercent converts a whole-host utilisation target into the
// current process budget consumed by placement calculations.
func ApplyRAMLimitPercent(caps *Capabilities, percent int) *Capabilities {
	if caps == nil {
		return nil
	}
	limitMB := RAMLimitMB(caps.RAM, percent)
	if limitMB <= 0 {
		return caps
	}
	out := *caps
	out.RAM.TotalMB = limitMB
	out.RAM.FreeMB = limitMB
	return &out
}

// TotalVRAM returns the sum of total VRAM across all detected GPUs.
func (c *Capabilities) TotalVRAM() int {
	total := 0
	for _, g := range c.GPUs {
		total += g.VRAMTotalMB
	}
	return total
}

// TotalVRAMFree returns the sum of free VRAM across all detected GPUs.
func (c *Capabilities) TotalVRAMFree() int {
	total := 0
	for _, g := range c.GPUs {
		total += g.VRAMFreeMB()
	}
	return total
}

// JSON returns a pretty-printed JSON representation.
func (c *Capabilities) JSON() ([]byte, error) {
	return json.MarshalIndent(c, "", "  ")
}

// LoadCapabilities decodes an inventory captured by Capabilities.JSON, so a plan
// can be computed for a machine other than the one running ggrun — or for this
// machine while another process is holding its VRAM.
//
// This is a PLANNING input only. Every caller on a real launch must reject it:
// invariant 4 makes exact-argv admission and observed allocations the authority,
// and a synthetic inventory reaching admission would defeat fail-closed memory
// safety. It lives here rather than in cmd so the same decode is available to
// tests and tools without importing the launcher.
//
// Validation is deliberately strict, because a half-populated inventory silently
// produces a plausible plan for hardware that does not exist:
//   - every GPU must carry a positive VRAMTotalMB, since every placement decision
//     is budgeted against it and zero would silently fit nothing;
//   - RAM and CPU counts must not be negative.
func LoadCapabilities(data []byte) (*Capabilities, error) {
	var caps Capabilities
	dec := json.NewDecoder(bytes.NewReader(data))
	// Reject unknown fields: a typo in a hand-written inventory (VRAMTotalMb for
	// vram_total_mb) would otherwise be ignored and planned as zero VRAM.
	dec.DisallowUnknownFields()
	if err := dec.Decode(&caps); err != nil {
		return nil, fmt.Errorf("inventory is not a ggrun hardware inventory: %w", err)
	}
	for i, g := range caps.GPUs {
		if g.VRAMTotalMB <= 0 {
			return nil, fmt.Errorf("inventory GPU %d (%s) has no vram_total_mb; "+
				"every placement decision is budgeted against it", i, g.Name)
		}
	}
	if caps.RAM.TotalMB < 0 || caps.RAM.FreeMB < 0 {
		return nil, fmt.Errorf("inventory has negative RAM: total=%d free=%d", caps.RAM.TotalMB, caps.RAM.FreeMB)
	}
	if caps.CPU.Cores < 0 {
		return nil, fmt.Errorf("inventory has negative CPU cores: %d", caps.CPU.Cores)
	}
	return &caps, nil
}
