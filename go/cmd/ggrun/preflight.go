package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"

	"net"
	"net/http"

	"github.com/raketenkater/ggrun/pkg/backends"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/memprobe"
	"github.com/raketenkater/ggrun/pkg/placement"
	"github.com/raketenkater/ggrun/pkg/server"
)

// Launch preflight: before paying a real model load (15+ minutes for a big MoE
// on --no-mmap), ask the backend itself whether the computed placement fits.
// llama.cpp's `llama-fit-params --fit-print on` loads the model with
// no_alloc=true, builds the exact startup graphs, and prints per-device
// model/context/compute MiB — the same allocator accounting a real load will
// use, without committing a byte of VRAM (~1s). ggrun's own placement math
// predicts these numbers; the preflight catches the cases where prediction and
// backend disagree BEFORE the load, and feeds the measured deficit back into
// the re-planner. No fit-params binary next to the backend (ik_llama, forks) →
// preflight is skipped and behavior is unchanged.

// preflightDevice is one row of `llama-fit-params --fit-print on` output:
// planned MiB per device for model weights, context (KV) and compute buffers.
type preflightDevice struct {
	Name          string // "CUDA0", "Host", ...
	ModelMB       int
	ContextMB     int
	ComputeMB     int
	UnaccountedMB int // allocator peak not identified by optional backend log labels
	// SparseLookupExcludedMB is the paged lookup tier already removed from a
	// Host row whose oracle contract counts it, so it is removed only once.
	SparseLookupExcludedMB int
}

type memoryEvidenceLevel string

const (
	memoryEvidenceNone          memoryEvidenceLevel = "none"
	memoryEvidenceOraclePlanned memoryEvidenceLevel = "oracle-planned"
	memoryEvidenceAllocated     memoryEvidenceLevel = "allocation-verified"
)

type memoryPlanEvidence struct {
	Level    memoryEvidenceLevel
	Backend  string
	Devices  []preflightDevice
	Host     memprobe.HostMemory
	Coverage memprobe.Coverage
}

type preflightOutcome struct {
	Device  int
	AllocMB int
	// AllocMBMeasured records that AllocMB is a size the backend actually
	// printed, not one synthesized from the deficit. Only a real reported
	// allocation may be written back as compute-buffer evidence: a graph-capture
	// abort (cudaGraphInstantiate) names no size at all, and storing the
	// stand-in as a measurement teaches the planner a compute buffer that was
	// never observed — in either direction.
	AllocMBMeasured bool
	DeficitMB       int
	// ShortMB is what every short GPU lacks, Device's DeficitMB among them.
	ShortMB         map[int]int
	IsComputeBuffer bool
	// IsKVCache marks a failed KV-cache allocation. Like a compute buffer it
	// shrinks with context, so automatic context is a valid recovery lever.
	IsKVCache         bool
	DoesNotFit        bool
	CompanionRejected bool
	Evidence          memoryPlanEvidence
	Err               error
	BackendAdjustment *backendLaunchAdjustment
	// ProbeUnavailable is set when the host cannot run the guarded allocation
	// probe at all, as opposed to running it and learning something. It is not
	// an error: a launch continues on the planner's estimate, exactly as it does
	// on a machine with no GPU. `ggrun memory-probe` asked for the measurement
	// specifically, so it still treats this as a failure.
	ProbeUnavailable string
	// DeviceComputeMB is the no-allocation oracle's compute-buffer row for the
	// failed device: an exact graph size, reported even though the deficit
	// itself is a device total.
	DeviceComputeMB int
	// DeviceContextMB is the oracle's KV/context row for the failed device.
	DeviceContextMB int
	// Summary is the per-device arithmetic the fit verdict was made on.
	Summary string
}

const memoryEvidenceSchemaVersion = memprobe.SchemaVersion

type ikAllocationOOMError struct {
	Device          int
	AllocMB         int
	DeficitMB       int
	IsComputeBuffer bool
	IsKVCache       bool
}

// kvCacheAllocationFailed reports the loader's own account of a failed KV-cache
// allocation ("llama_kv_cache_init: failed to allocate buffer for kv cache").
func kvCacheAllocationFailed(logData string) bool {
	lower := strings.ToLower(logData)
	return strings.Contains(lower, "failed to allocate buffer for kv cache") ||
		strings.Contains(lower, "llama_kv_cache_init() failed")
}

func (e *ikAllocationOOMError) Error() string {
	return fmt.Sprintf("guarded allocation probe CUDA%d allocation failed at %d MiB (exact deficit %d MiB)", e.Device, e.AllocMB, e.DeficitMB)
}

type backendLaunchAdjustment struct {
	RemoveFlag string
	KVQuality  string
	// KVQualityV promotes only the V-cache leg (--cache-type-v) to the given
	// type while leaving K at its requested quant. Some backends reject a
	// quantized V cache outright ("model does not support a quantized V cache
	// (q4_0)") even when a compressed K is fine; the V leg is the only one that
	// must be forced to f16.
	KVQualityV string
	Feature    string
	// Advisory marks an adjustment learned from a backend that WARNED and then
	// started successfully, as opposed to one that refused to start. The two
	// need different handling for an explicitly user-supplied flag: refusing to
	// override the user is right when the launch is already dead, but aborting a
	// launch the backend was perfectly willing to run would turn a working
	// command line into an error.
	Advisory      bool
	RequireReplan bool
	Reason        string
}

type backendLaunchAdjustmentError struct {
	Adjustment backendLaunchAdjustment
}

func (e *backendLaunchAdjustmentError) Error() string {
	return e.Adjustment.Reason
}

type liveMemoryProbeConsentError struct {
	Reason string
}

func (e *liveMemoryProbeConsentError) Error() string {
	return e.Reason + "; rerun with --allow-live-memory-probe or approve the interactive prompt"
}

// waitForPredecessorPort blocks until no server holds the launch address, so
// placement is not computed against the VRAM of a predecessor still exiting.
// The settle rounds in detect cannot catch this: a server that has not started
// releasing yet reads as perfectly stable, and the information that its 43 GB
// is about to vanish is not in the numbers. The port is: if the previous
// server still holds it, the machine ggrun is about to measure is not the
// machine it will launch into. The backend is not chosen yet, so whether its
// bind can pass the TIME_WAIT connections a clean stop leaves behind is
// waitForBackendPort's question; they hold no VRAM.
// Returns false if the port never freed within the timeout, which is worth a
// warning but not an abort: the holder may be an unrelated persistent server,
// and then its VRAM use is genuinely occupied and the plan is right to see it.
func waitForPredecessorPort(host string, port int, timeout time.Duration, warn io.Writer) bool {
	if port <= 0 {
		return true
	}
	addr := net.JoinHostPort(host, strconv.Itoa(port))
	deadline := time.Now().Add(timeout)
	waited := false
	for {
		if !predecessorHoldsPort(addr) {
			if waited {
				// The process releases the port before the driver finishes
				// releasing its VRAM; give the frees a moment to land and let
				// the normal settle rounds absorb the tail.
				time.Sleep(1500 * time.Millisecond)
			}
			return true
		}
		if time.Now().After(deadline) {
			return false
		}
		if !waited {
			fmt.Fprintf(warn, "[launch] port %d is still held by the previous server; waiting for it to exit so placement sees the real free VRAM\n", port)
			waited = true
		}
		time.Sleep(500 * time.Millisecond)
	}
}

// waitForPortUnlessLive is waitForPredecessorPort, skipped for a port that may
// move and whose server is alive: that one stays, and the memory it holds is
// already missing from the free memory the plan reads.
func waitForPortUnlessLive(req *launchRequest, port int, timeout time.Duration, warn io.Writer) bool {
	if !req.portTyped && !req.portFixed && serverStaysOnPort(req.Host, port) {
		return true
	}
	return waitForPredecessorPort(req.Host, port, timeout, warn)
}

// serverStaysOnPort reports whether /health on the port answers 200 twice, half
// a second apart. A server that is going away stops doing that.
func serverStaysOnPort(host string, port int) bool {
	client := &http.Client{Timeout: time.Second, Transport: &http.Transport{DisableKeepAlives: true}}
	url := fmt.Sprintf("http://%s:%d/health", server.ClientHost(host), port)
	for i := range 2 {
		if i > 0 {
			time.Sleep(500 * time.Millisecond)
		}
		resp, err := client.Get(url)
		if err != nil {
			return false
		}
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			return false
		}
	}
	return true
}

// portSearchSpan is how far above a taken port ggrun looks for a free one.
const portSearchSpan = 20

// moveFromTakenPort gives a launch whose port was not typed or fixed, and on which
// another server answers, the next free port and prints one line about it. With
// none free the port stays, and the launch refuses it as it would a typed one.
func moveFromTakenPort(req *launchRequest, out io.Writer) bool {
	taken := func(port int) bool {
		return guardPortFree(port, "launch") != nil || predecessorHoldsPort(net.JoinHostPort(req.Host, strconv.Itoa(port)))
	}
	if req.portTyped || req.portFixed || !taken(req.Port) {
		return false
	}
	for port := req.Port + 1; port <= req.Port+portSearchSpan && port <= 65535; port++ {
		if req.RemoteClaude.Headless && port == req.RemoteClaude.Port {
			continue // the gateway's own port
		}
		if taken(port) || backendPortBusy(net.JoinHostPort(req.Host, strconv.Itoa(port)), bindStyleUnknown) != nil {
			continue
		}
		fmt.Fprintf(out, "[launch] port %d is taken by another server; using port %d instead\n", req.Port, port)
		req.movedFromPort, req.Port = req.Port, port
		return true
	}
	return false
}

// evidenceArgs is the server argv as launch evidence is keyed: a port ggrun
// moved is written back, so the move repeats no first-start check.
func evidenceArgs(req *launchRequest, args []string) []string {
	if req == nil || req.movedFromPort == 0 {
		return args
	}
	return setArgValue(args, "--port", strconv.Itoa(req.movedFromPort))
}

// portBindStyle is the reuse option a backend's HTTP listener sets. On Linux a
// bind passes the previous server's TIME_WAIT sockets only when both carry the
// same one, so the probe must bind with the backend's option, not ggrun's.
type portBindStyle int

const (
	// bindStyleUnknown sets neither option: any socket on the port reads busy.
	bindStyleUnknown portBindStyle = iota
	// bindStyleReuseAddr: mainline llama-server since b8560 (5c1a7b835) sets
	// SO_REUSEADDR itself, and added --reuse-port in the same change.
	bindStyleReuseAddr
	// bindStyleReusePort: cpp-httplib's default, SO_REUSEPORT alone where the
	// OS has it. ik_llama (1fddd12 vendors httplib 0.46) and older mainline.
	bindStyleReusePort
)

// backendBindStyle reads the listener's reuse option from the probed --help.
// Every llama.cpp-family server binds through cpp-httplib; the ones listing
// --reuse-port replace its default with SO_REUSEADDR. Empty or broken help
// stays unknown.
func backendBindStyle(be *backendInfo) portBindStyle {
	if be == nil || strings.TrimSpace(be.Help) == "" || backendLoaderFailed(be.Help) {
		return bindStyleUnknown
	}
	if helpHasExactFlag(be.Help, "--reuse-port") {
		return bindStyleReuseAddr
	}
	return bindStyleReusePort
}

// waitForBackendPort blocks until the selected backend could bind the launch
// address: no server answers there and a bind with the backend's own reuse
// option succeeds. Probing with other options waited out the full TIME_WAIT
// after every clean stop (~55 s) for a port the backend could already bind,
// or reported free a port it could not. Returns false on timeout.
func waitForBackendPort(host string, port int, style portBindStyle, timeout time.Duration, warn io.Writer) bool {
	if port <= 0 {
		return true
	}
	addr := net.JoinHostPort(host, strconv.Itoa(port))
	deadline := time.Now().Add(timeout)
	waited := false
	for {
		err := backendPortBusy(addr, style)
		if err == nil {
			return true
		}
		if time.Now().After(deadline) {
			return false
		}
		if !waited {
			fmt.Fprintf(warn, "[launch] port %d is not yet bindable by the backend (%v); waiting for the previous server's connections to close\n", port, err)
			waited = true
		}
		time.Sleep(500 * time.Millisecond)
	}
}

// memoryProbeUnavailableError marks a host that can never run the guarded
// allocation probe, as distinct from a probe that ran and found a deficit.
//
// The probe contains a live model load in a cgroup v2 memory scope, which only
// exists on Linux -- backendMemoryMaxMB returns 0 off Linux by construction. So
// on macOS/Metal and Windows/CUDA, both supported backends, every launch that
// reached this path failed outright with "requires a positive backend
// MemoryMax". Refusing to launch because the *optional* measurement is
// impossible rejects the platform rather than protecting it; a host with no GPU
// already skips preflight and launches on the planner's estimate, and this is
// the same situation.
type memoryProbeUnavailableError struct {
	Reason string
}

func (e *memoryProbeUnavailableError) Error() string { return e.Reason }

var ikBufferLinePattern = regexp.MustCompile(`(CUDA[0-9]+|CUDA_Host|CPU|Host)[^=\n]*buffer size\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*MiB`)

func parseIKAllocationDevices(logData string) []preflightDevice {
	byName := map[string]*preflightDevice{}
	var order []string
	for _, line := range strings.Split(logData, "\n") {
		match := ikBufferLinePattern.FindStringSubmatch(line)
		if match == nil {
			continue
		}
		name := match[1]
		if name == "CUDA_Host" || name == "CPU" {
			name = "Host"
		}
		value, err := strconv.ParseFloat(match[2], 64)
		if err != nil || value <= 0 {
			continue
		}
		mb := int(math.Ceil(value))
		device := byName[name]
		if device == nil {
			device = &preflightDevice{Name: name}
			byName[name] = device
			order = append(order, name)
		}
		lower := strings.ToLower(line)
		switch {
		case strings.Contains(lower, "compute buffer"):
			device.ComputeMB += mb
		case strings.Contains(lower, "kv buffer"), strings.Contains(lower, "recurrent buffer"):
			device.ContextMB += mb
		case strings.Contains(lower, "llm_load_tensors"):
			device.ModelMB += mb
		}
	}
	result := make([]preflightDevice, 0, len(order))
	for _, name := range order {
		device := byName[name]
		if device.TotalMB() > 0 {
			result = append(result, *device)
		}
	}
	return result
}

func memoryEvidenceKey(be *backendInfo, model *placement.ModelProfile, caps *detect.Capabilities, serverArgs []string) string {
	h := sha256.New()
	_, _ = io.WriteString(h, fmt.Sprintf("schema=%d\n", memoryEvidenceSchemaVersion))
	if be != nil {
		_, _ = io.WriteString(h, "backend="+be.Identity+"\n")
	}
	if model != nil {
		_, _ = io.WriteString(h, "model="+placement.SpecTargetIdentity(model)+"\n")
	}
	if caps != nil {
		for _, gpu := range caps.GPUs {
			// Index is the slot the device rows were measured in. PCI address
			// and link shape distinguish two cards that share a name and a
			// VRAM size; free memory is intentionally absent so a tighter
			// budget does not erase a still-valid allocation observation.
			_, _ = io.WriteString(h, fmt.Sprintf("gpu=%d|%s|%s|%d|gen%d|x%d\n",
				gpu.Index, gpu.PCIBusID, gpu.Name, gpu.VRAMTotalMB, gpu.PCIGen, gpu.PCILanes))
		}
	}
	// The ik canary is sensitive to host-allocation flags such as --no-mmap,
	// which mainline fit-params intentionally strips. Hash the exact backend
	// argv; network-only differences merely create an extra safe cache entry.
	_, _ = io.WriteString(h, strings.Join(serverArgs, "\x00"))
	return hex.EncodeToString(h.Sum(nil)[:16])
}

func loadMemoryEvidence(cacheDir, key string) (memoryPlanEvidence, bool) {
	plan, ok := memprobe.Load(cacheDir, key)
	// A CPU-only launch measures host memory only; its evidence has no device
	// rows. Rejecting that made every CPU-only relaunch probe again.
	hostMeasured := plan.Host.ModelBytes+plan.Host.ContextBytes+plan.Host.ComputeBytes+plan.Host.UnaccountedBytes > 0
	if !ok || plan.Evidence != memprobe.EvidenceGuardedAllocated || (len(plan.Devices) == 0 && !hostMeasured) {
		return memoryPlanEvidence{}, false
	}
	devices := make([]preflightDevice, 0, len(plan.Devices))
	for _, device := range plan.Devices {
		devices = append(devices, preflightDevice{
			Name:          device.ID,
			ModelMB:       bytesToMiBCeil(device.ModelBytes),
			ContextMB:     bytesToMiBCeil(device.ContextBytes),
			ComputeMB:     bytesToMiBCeil(device.ComputeBytes),
			UnaccountedMB: bytesToMiBCeil(device.UnaccountedBytes),
		})
	}
	if plan.Host.ModelBytes+plan.Host.ContextBytes+plan.Host.ComputeBytes+plan.Host.UnaccountedBytes > 0 {
		devices = append(devices, preflightDevice{
			Name:          "Host",
			ModelMB:       bytesToMiBCeil(plan.Host.ModelBytes),
			ContextMB:     bytesToMiBCeil(plan.Host.ContextBytes),
			ComputeMB:     bytesToMiBCeil(plan.Host.ComputeBytes),
			UnaccountedMB: bytesToMiBCeil(plan.Host.UnaccountedBytes),
		})
	}
	return memoryPlanEvidence{Level: memoryEvidenceAllocated, Backend: plan.BackendIdentity, Devices: devices, Host: plan.Host, Coverage: plan.Coverage}, true
}

func saveMemoryEvidence(cacheDir, key string, evidence memoryPlanEvidence) error {
	if cacheDir == "" || key == "" || len(evidence.Devices) == 0 {
		return nil
	}
	plan := memprobe.Plan{
		Key:             key,
		Evidence:        memprobe.EvidenceGuardedAllocated,
		BackendIdentity: evidence.Backend,
		Outcome:         "fit",
		Coverage:        memprobe.Coverage{GuardLoaded: true, DeviceAllocations: true, CgroupV2: true, Complete: true},
		Host:            evidence.Host,
	}
	for _, device := range evidence.Devices {
		if device.Name == "Host" {
			plan.Host.ModelBytes = uint64(maxPreflightInt(device.ModelMB, 0)) * 1024 * 1024
			plan.Host.ContextBytes = uint64(maxPreflightInt(device.ContextMB, 0)) * 1024 * 1024
			plan.Host.ComputeBytes = uint64(maxPreflightInt(device.ComputeMB, 0)) * 1024 * 1024
			plan.Host.UnaccountedBytes = uint64(maxPreflightInt(device.UnaccountedMB, 0)) * 1024 * 1024
			continue
		}
		plan.Devices = append(plan.Devices, memprobe.DeviceMemory{
			ID:               device.Name,
			PeakBytes:        uint64(maxPreflightInt(device.TotalMB(), 0)) * 1024 * 1024,
			ModelBytes:       uint64(maxPreflightInt(device.ModelMB, 0)) * 1024 * 1024,
			ContextBytes:     uint64(maxPreflightInt(device.ContextMB, 0)) * 1024 * 1024,
			ComputeBytes:     uint64(maxPreflightInt(device.ComputeMB, 0)) * 1024 * 1024,
			UnaccountedBytes: uint64(maxPreflightInt(device.UnaccountedMB, 0)) * 1024 * 1024,
		})
	}
	_, err := memprobe.Save(cacheDir, plan)
	return err
}

func bytesToMiBCeil(value uint64) int {
	if value == 0 {
		return 0
	}
	return int((value + 1024*1024 - 1) / (1024 * 1024))
}

func maxPreflightInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func setArgValue(args []string, name, value string) []string {
	out := append([]string(nil), args...)
	for i := 0; i+1 < len(out); i++ {
		if out[i] == name {
			out[i+1] = value
			return out
		}
	}
	return append(out, name, value)
}

func backendSupportsAllocationDryRun(be *backendInfo) bool {
	if be == nil {
		return false
	}
	for _, field := range strings.Fields(be.Help) {
		if strings.Trim(field, " ,;[]()") == "--dry-run" || strings.HasPrefix(field, "--dry-run=") {
			return true
		}
	}
	return false
}

func reconcileGuardedDevices(parsed []preflightDevice, summary memprobe.Summary) []preflightDevice {
	devices := append([]preflightDevice(nil), parsed...)
	byName := make(map[string]int, len(devices))
	for i, device := range devices {
		byName[device.Name] = i
	}
	for _, measured := range summary.DeviceSlice() {
		peakMB := bytesToMiBCeil(measured.PeakBytes)
		idx, ok := byName[measured.ID]
		if !ok {
			devices = append(devices, preflightDevice{Name: measured.ID, UnaccountedMB: peakMB})
			byName[measured.ID] = len(devices) - 1
			continue
		}
		if unexplained := peakMB - devices[idx].TotalMB(); unexplained > 0 {
			devices[idx].UnaccountedMB += unexplained
		}
	}
	// CUDA guard events and the cgroup peak are two halves of the same exact
	// allocation proof. Preserve an unlabelled host peak in the returned device
	// rows as well as the persisted memprobe plan, because these rows are fed
	// into placement immediately during this launch.
	if peakMB := bytesToMiBCeil(summary.Host.CgroupPeakBytes); peakMB > 0 {
		if idx, ok := byName["Host"]; ok {
			if unexplained := peakMB - devices[idx].TotalMB(); unexplained > 0 {
				devices[idx].UnaccountedMB += unexplained
			}
		} else {
			devices = append(devices, preflightDevice{Name: "Host", UnaccountedMB: peakMB})
		}
	}
	return devices
}

func guardedPlanDevices(devices []preflightDevice, summary memprobe.Summary) ([]memprobe.DeviceMemory, memprobe.HostMemory) {
	measured := summary.Devices
	host := summary.Host
	for _, device := range devices {
		if device.Name == "Host" {
			host.ModelBytes = uint64(maxPreflightInt(device.ModelMB, 0)) * 1024 * 1024
			host.ContextBytes = uint64(maxPreflightInt(device.ContextMB, 0)) * 1024 * 1024
			host.ComputeBytes = uint64(maxPreflightInt(device.ComputeMB, 0)) * 1024 * 1024
			host.UnaccountedBytes = uint64(maxPreflightInt(device.UnaccountedMB, 0)) * 1024 * 1024
			continue
		}
		idx, ok := cudaDeviceIndex(device.Name)
		if !ok {
			continue
		}
		entry := measured[idx]
		entry.ID = device.Name
		entry.ModelBytes = uint64(maxPreflightInt(device.ModelMB, 0)) * 1024 * 1024
		entry.ContextBytes = uint64(maxPreflightInt(device.ContextMB, 0)) * 1024 * 1024
		entry.ComputeBytes = uint64(maxPreflightInt(device.ComputeMB, 0)) * 1024 * 1024
		entry.UnaccountedBytes = uint64(maxPreflightInt(device.UnaccountedMB, 0)) * 1024 * 1024
		measured[idx] = entry
	}
	// cgroup peak is the exact resident host footprint of the contained process.
	// Backends do not consistently label host model buffers (qwen4exp PLE is one
	// example), so retain every peak byte not explained by parsed model/context/
	// compute rows as unaccounted instead of silently reducing a 60+ GiB process
	// to its small host compute buffer.
	accountedHost := host.ModelBytes + host.ContextBytes + host.ComputeBytes + host.UnaccountedBytes
	if host.CgroupPeakBytes > accountedHost {
		host.UnaccountedBytes += host.CgroupPeakBytes - accountedHost
	}
	ordered := memprobe.Summary{Devices: measured}.DeviceSlice()
	return ordered, host
}

// persistFailedAllocationProbe keeps the complete backend and firewall evidence
// for a load that could not be classified automatically. The terminal's final
// 20 lines are usually just tensor-override bookkeeping followed by
// "unable to load model"; the actionable allocator/loader error can be hundreds
// of lines earlier. Keeping one file per exact memory-evidence key makes the
// failure debuggable without weakening containment or repeating a 100+ GiB load
// merely to recover stderr.
func persistFailedAllocationProbe(cacheDir, key, backendLog, guardLogPath string) string {
	if strings.TrimSpace(cacheDir) == "" || strings.TrimSpace(key) == "" {
		return ""
	}
	dir := filepath.Join(cacheDir, "memory-probes")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return ""
	}
	var data strings.Builder
	data.WriteString(backendLog)
	if data.Len() > 0 && !strings.HasSuffix(backendLog, "\n") {
		data.WriteByte('\n')
	}
	if guardLogPath != "" {
		if guardData, err := os.ReadFile(guardLogPath); err == nil && len(guardData) > 0 {
			data.WriteString("\n--- ggrun CUDA allocation firewall ---\n")
			data.Write(guardData)
			if guardData[len(guardData)-1] != '\n' {
				data.WriteByte('\n')
			}
		}
	}
	path := filepath.Join(dir, "failed-"+key+".log")
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, []byte(data.String()), 0o600); err != nil {
		return ""
	}
	if err := os.Rename(tmp, path); err != nil {
		_ = os.Remove(tmp)
		return ""
	}
	return path
}

func backendLoadFailureDiagnostic(logData string) string {
	best := ""
	for _, line := range strings.Split(logData, "\n") {
		trimmed := strings.TrimSpace(line)
		lower := strings.ToLower(trimmed)
		if trimmed == "" || strings.Contains(lower, "unable to load model") {
			continue
		}
		if strings.Contains(lower, "failed") || strings.Contains(lower, "error:") ||
			strings.Contains(lower, "cannot allocate") || strings.Contains(lower, "unable to allocate") ||
			strings.Contains(lower, "exception") {
			best = trimmed
		}
	}
	if len(best) > 500 {
		best = best[:500]
	}
	return best
}

// modelFormatRejectionMarkers are llama.cpp loader errors about the GGUF's own
// metadata or tensor layout. They mean the backend predates the model's format
// (for example a newer revision of a supported architecture that adds layers),
// so no memory, context or KV setting can make the load succeed. Allocation
// failures ("unable to allocate ... buffer") are deliberately absent: they are
// reported through the same "error loading model" prefix but are memory errors.
var modelFormatRejectionMarkers = []string{
	"error loading model hyperparameters",
	"error loading model architecture",
	"error loading model vocabulary",
	"unknown model architecture",
	"wrong array length",
	"missing tensor",
	"has wrong shape",
	"wrong number of tensors",
}

// modelFormatRejection returns the backend's loader line when it rejected the
// model file itself, or "" when the log shows no such rejection.
func modelFormatRejection(logData string) string {
	for _, line := range strings.Split(logData, "\n") {
		lower := strings.ToLower(line)
		for _, marker := range modelFormatRejectionMarkers {
			if !strings.Contains(lower, marker) {
				continue
			}
			detail := strings.TrimSpace(line)
			if i := strings.LastIndex(lower, "error loading model"); i >= 0 {
				detail = strings.TrimSpace(line[i:])
			}
			if len(detail) > 300 {
				detail = detail[:300]
			}
			return detail
		}
	}
	return ""
}

// backendModelFormatError marks a backend that cannot read the model file. It
// is not a memory result: the launch must not suggest memory controls, and the
// actionable fix is a newer backend.
type backendModelFormatError struct {
	Backend string
	Detail  string
	LogPath string
}

func (e *backendModelFormatError) Error() string {
	msg := fmt.Sprintf("backend %s cannot read this model file; it is older than the model's format: %s. Update it with: ggrun backend update", e.Backend, e.Detail)
	if e.LogPath != "" {
		msg += " (backend log: " + e.LogPath + ")"
	}
	return msg
}

// backendUnclassifiedProbeError marks a contained allocation preflight that
// failed with a backend/model error no ggrun rule classified: no memory OOM
// (device or firewall/cgroup), no backendAdjustmentFromLog rule, and no known
// flag. It carries a bounded excerpt of the backend's own startup log so the
// crash-diagnosis hook can ask the advisor what happened. It is advisory-only —
// the wrapped Cause is the real launch error and nothing about this type changes
// launch behavior.
type backendUnclassifiedProbeError struct {
	// LogExcerpt is a bounded excerpt of the backend startup log around the
	// actionable allocator/loader error, for the advisor's diagnosis. Never fed
	// back into a launch command line.
	LogExcerpt string
	Cause      error
}

func (e *backendUnclassifiedProbeError) Error() string {
	if e == nil || e.Cause == nil {
		return "backend launch failure was not classified"
	}
	return e.Cause.Error()
}

func (e *backendUnclassifiedProbeError) Unwrap() error {
	return e.Cause
}

// backendUnclassifiedLogExcerpt returns a bounded excerpt of a backend startup
// log for the crash-diagnosis hook. It prefers a window around the actionable
// error line over a blind tail: the allocator/loader error can be hundreds of
// lines above the generic "unable to load model" tail (the comment on
// persistFailedAllocationProbe makes the same point). Falls back to the log's
// tail when no error line is found.
func backendUnclassifiedLogExcerpt(logData string) string {
	if strings.TrimSpace(logData) == "" {
		return ""
	}
	detail := backendLoadFailureDiagnostic(logData)
	if detail != "" {
		if idx := strings.Index(logData, detail); idx >= 0 {
			const window = 400
			start := idx - window
			if start < 0 {
				start = 0
			}
			end := idx + len(detail) + window
			if end > len(logData) {
				end = len(logData)
			}
			return strings.TrimSpace(logData[start:end])
		}
	}
	const maxTail = 2048
	if len(logData) > maxTail {
		logData = logData[len(logData)-maxTail:]
	}
	return strings.TrimSpace(logData)
}

// backendAdjustmentFromLog classifies options that a backend accepts during
// parsing but rejects only after it has inspected the model or created its
// context. Each rule removes one optional flag generated by ggrun; callers
// separately refuse to override an explicit user passthrough.
func backendAdjustmentFromLog(logData string) *backendLaunchAdjustment {
	lower := strings.ToLower(logData)
	if (strings.Contains(lower, "swa_full is not supported") ||
		strings.Contains(lower, "swa-full is not supported") ||
		strings.Contains(lower, "full swa cache is not supported") ||
		strings.Contains(lower, "full swa cache is unsupported")) &&
		(strings.Contains(lower, "disabl") || strings.Contains(lower, "unsupported") || strings.Contains(lower, "not supported")) {
		return &backendLaunchAdjustment{
			RemoveFlag:    "--swa-full",
			Feature:       "swa-full",
			RequireReplan: true,
			Reason:        "selected backend reports that this model cannot use full SWA cache",
		}
	}
	if strings.Contains(lower, "deepseek4 k-cache supports only f16, bf16, and q8_0") &&
		strings.Contains(lower, "requested ") {
		return &backendLaunchAdjustment{
			KVQuality: "q8_0",
			Reason:    "selected backend reports that DeepSeek4 K-cache supports only F16, BF16, or Q8_0",
		}
	}
	if strings.Contains(lower, "k-cache hadamard is not supported") &&
		strings.Contains(lower, "use an untransformed k-cache") {
		return &backendLaunchAdjustment{
			RemoveFlag: "-khad",
			Reason:     "selected backend reports that this model does not support K-cache Hadamard",
		}
	}
	if strings.Contains(lower, "quantized v cache") &&
		(strings.Contains(lower, "not support") || strings.Contains(lower, "unsupported")) {
		return &backendLaunchAdjustment{
			KVQualityV: "f16",
			Reason:     "selected backend reports that this model does not support a quantized V cache; promoting only the V cache to f16",
		}
	}
	return nil
}

// guardedProbeCoverageComplete reports whether a contained probe observed
// everything its memory evidence claims. Device allocations are required only
// when a device was visible: a CPU-only launch has none to observe, and
// requiring them turned every CPU-only probe into a consent refusal.
func guardedProbeCoverageComplete(summary memprobe.Summary, guardInstalled, cgroupComplete, devicesVisible bool) bool {
	return summary.Loaded && guardInstalled && cgroupComplete && (summary.DeviceEvents || !devicesVisible)
}

func runGuardedAllocationPreflight(req *launchRequest, be *backendInfo, cfg *configForPreflight, caps *detect.Capabilities, model *placement.ModelProfile, serverArgs []string) (memoryPlanEvidence, error) {
	key := memoryEvidenceKey(be, model, caps, evidenceArgs(req, serverArgs))
	if evidence, ok := loadMemoryEvidence(cfg.CacheDir, key); ok {
		cfg.Work.record(launchWorkRecord{Kind: "cached-evidence", Model: modelBasename(model), Backend: backendIdentity(be),
			ArgvHash: argvHash(serverArgs), EvidenceKey: key, Outcome: "reused"})
		return evidence, nil
	}
	memoryMaxMB := backendMemoryMaxMB(req, caps)
	if memoryMaxMB <= 0 {
		return memoryPlanEvidence{}, &memoryProbeUnavailableError{
			Reason: "allocation probe needs a positive backend MemoryMax, which only Linux hosts report",
		}
	}
	if _, err := os.Stat("/sys/fs/cgroup/cgroup.controllers"); err != nil {
		return memoryPlanEvidence{}, &memoryProbeUnavailableError{
			Reason: fmt.Sprintf("allocation probe needs Linux cgroup v2 containment: %v", err),
		}
	}
	dryRun := backendSupportsAllocationDryRun(be)
	guardLibrary := memprobe.FindGuardLibrary(backends.AppHome())
	if !dryRun && !req.AllowLiveMemoryProbe {
		return memoryPlanEvidence{}, &liveMemoryProbeConsentError{Reason: "the selected backend has no advertised --dry-run allocation mode, so measurement requires one contained live model load"}
	}
	if guardLibrary == "" && !req.AllowLiveMemoryProbe {
		return memoryPlanEvidence{}, &liveMemoryProbeConsentError{Reason: "the CUDA allocation firewall is unavailable, so only the slower cgroup-contained live fallback is possible"}
	}
	port, err := freeLoopbackPort()
	if err != nil {
		return memoryPlanEvidence{}, fmt.Errorf("allocate memory-probe port: %w", err)
	}
	args := setArgValue(serverArgs, "--port", strconv.Itoa(port))
	args = setArgValue(args, "--host", "127.0.0.1")
	if dryRun && !hasArg(args, "--dry-run") {
		args = append(args, "--dry-run")
	}
	envOverrides := []string{"GGML_CUDA_NO_PINNED=1"}
	guardLogPath := ""
	if guardLibrary != "" {
		guardLog, createErr := os.CreateTemp("", "ggrun-memory-probe-*.jsonl")
		if createErr != nil {
			return memoryPlanEvidence{}, fmt.Errorf("create allocation guard log: %w", createErr)
		}
		guardLogPath = guardLog.Name()
		_ = guardLog.Close()
		defer os.Remove(guardLogPath)
		gpuLimitsMB := allocationGuardLimitsMB(cfg.CacheDir, caps)
		// Total host allocation is already fail-closed under this probe's cgroup
		// MemoryMax. Do not add a second pinned-only ceiling: zero in memguard means
		// deny all, not unlimited, and ik_llama's CPU expert buffer legitimately
		// uses CUDA host registration even with GGML_CUDA_NO_PINNED requested.
		envOverrides = memprobe.GuardEnvironment(guardLibrary, guardLogPath, gpuLimitsMB, 0, os.Getenv("LD_PRELOAD"))
	}
	if req != nil {
		if err := cacheHoldLoadModeCheck(req.cacheHold, args, func(line string) { fmt.Fprintln(os.Stderr, line) }); err != nil {
			return memoryPlanEvidence{}, err
		}
	}
	// The probe reads the weights, so it spends one of the admission's loads and
	// may not outlive the admission's deadline.
	timeout, budgetErr := cfg.Work.beginLoad(cfg.Work.probeTimeout(model))
	if budgetErr != nil {
		cfg.Work.record(launchWorkRecord{Kind: "budget-refusal", Model: modelBasename(model), Backend: backendIdentity(be),
			ArgvHash: argvHash(serverArgs), EvidenceKey: key, Outcome: "refused", Reason: budgetErr.Error()})
		return memoryPlanEvidence{}, budgetErr
	}
	probeStarted := time.Now()
	// Same scope regime as the production launch (backendStartOptions): under
	// mmap the plan's full file-backed footprint is charged to the cgroup as
	// reclaimable page cache, so a hard cap at the resident budget OOM-kills a
	// probe the launch would survive. Routing through the shared builder keeps
	// probe and launch from ever diverging.
	limit := cfg.Work.loadLimit(timeout)
	probeTimeout, probeOpts := allocationProbeStartOptions(limit, backendStartOptions(req, caps, be, envOverrides, args), os.Stderr)
	probeOpts.LazyRanges = lazyLoadRanges(be, args, model)
	p, startErr := server.StartWithTimeoutToOptions(args, port, probeTimeout, io.Discard, io.Discard, probeOpts)
	cfg.Work.endLoad(timeout, time.Since(probeStarted))
	logData := ""
	var cgroupPeakBytes uint64
	var cgroupOOMKills uint64
	cgroupStatsComplete := false
	if p != nil {
		logData = p.LogBuf.String()
		var peakErr, oomErr error
		cgroupPeakBytes, peakErr = p.MemoryPeakBytes()
		cgroupOOMKills, oomErr = p.MemoryOOMKillCount()
		cgroupStatsComplete = peakErr == nil && oomErr == nil
		_ = p.Stop()
	}
	outcome, reason, lastOutputAge := describeStartOutcome(startErr)
	cfg.Work.record(launchWorkRecord{Kind: "contained-probe", LoadedWeights: true, Model: modelBasename(model), Backend: backendIdentity(be),
		ArgvHash: argvHash(serverArgs), EvidenceKey: key, ElapsedSec: time.Since(probeStarted).Seconds(), TimeoutSec: limit.seconds(), NoProgress: limit.Window > 0,
		Outcome: outcome, Reason: reason, LastOutputAge: lastOutputAge, CgroupPeakMiB: bytesToMiBCeil(cgroupPeakBytes), OOMKills: cgroupOOMKills})
	summary := memprobe.Summary{Devices: map[int]memprobe.DeviceMemory{}}
	if guardLogPath != "" {
		var parseErr error
		summary, parseErr = memprobe.ParseGuardLog(guardLogPath)
		if parseErr != nil {
			return memoryPlanEvidence{}, fmt.Errorf("read CUDA allocation firewall evidence: %w", parseErr)
		}
		if summary.Denied != nil && (summary.Denied.Kind == "device" || summary.Denied.Kind == "managed") {
			// Keep the raw backend and firewall logs before returning: the denial
			// is the evidence a later launch needs to explain this refusal
			// without paying for another full load.
			if startErr != nil {
				persistFailedAllocationProbe(cfg.CacheDir, key, logData, guardLogPath)
			}
			deficitBytes := summary.Denied.ActiveBytes + summary.Denied.Bytes
			if deficitBytes > summary.Denied.LimitBytes {
				deficitBytes -= summary.Denied.LimitBytes
			} else {
				deficitBytes = 1
			}
			_, _, isComputeBuffer, _ := startupLogCUDAOOMDetailed(logData)
			return memoryPlanEvidence{}, &ikAllocationOOMError{
				Device:          summary.Denied.Device,
				AllocMB:         bytesToMiBCeil(summary.Denied.Bytes),
				DeficitMB:       bytesToMiBCeil(deficitBytes),
				IsComputeBuffer: isComputeBuffer,
				IsKVCache:       !isComputeBuffer && kvCacheAllocationFailed(logData),
			}
		}
	}
	summary.Host.CgroupPeakBytes = cgroupPeakBytes
	summary.Host.CgroupLimitBytes = uint64(memoryMaxMB) * 1024 * 1024
	if startErr != nil {
		failureLogPath := persistFailedAllocationProbe(cfg.CacheDir, key, logData, guardLogPath)
		withEvidence := func(message string) string {
			if failureLogPath == "" {
				return message
			}
			return message + " (full probe evidence: " + failureLogPath + ")"
		}
		if summary.Denied != nil && (summary.Denied.Kind == "pinned" || summary.Denied.Kind == "mlock") {
			message := fmt.Sprintf(
				"contained backend allocation firewall denied %s host allocation of %d MiB at %d MiB active (limit %d MiB)",
				summary.Denied.Kind, bytesToMiBCeil(summary.Denied.Bytes),
				bytesToMiBCeil(summary.Denied.ActiveBytes), bytesToMiBCeil(summary.Denied.LimitBytes),
			)
			return memoryPlanEvidence{}, fmt.Errorf("%s: %w", withEvidence(message), startErr)
		}
		if cgroupOOMKills > 0 {
			return memoryPlanEvidence{}, fmt.Errorf("%s", withEvidence(fmt.Sprintf("contained backend exceeded the %d MiB host-memory cap (cgroup peak %d MiB, oom_kill=%d)", memoryMaxMB, bytesToMiBCeil(cgroupPeakBytes), cgroupOOMKills)))
		}
		if device, allocMB, isComputeBuffer, ok := startupLogCUDAOOMDetailed(logData); ok {
			deficit := oomOvershoot(caps, device, allocMB)
			if deficit < 1 {
				deficit = 1
			}
			return memoryPlanEvidence{}, &ikAllocationOOMError{
				Device: device, AllocMB: allocMB, DeficitMB: deficit, IsComputeBuffer: isComputeBuffer,
				IsKVCache: !isComputeBuffer && kvCacheAllocationFailed(logData),
			}
		}
		// A loader that rejects the file itself cannot be helped by any launch
		// flag, so it is reported before flag adjustments are considered.
		if detail := modelFormatRejection(logData); detail != "" {
			return memoryPlanEvidence{}, &backendModelFormatError{Backend: be.Path, Detail: detail, LogPath: failureLogPath}
		}
		// Resource failures take precedence when more than one diagnostic is
		// present. Only mutate optional launch flags once the firewall, cgroup,
		// and CUDA log all agree that allocation itself succeeded.
		if adjustment := backendAdjustmentFromLog(logData); adjustment != nil {
			return memoryPlanEvidence{}, &backendLaunchAdjustmentError{Adjustment: *adjustment}
		}
		message := failedAllocationPreflightMessage(logData, failureLogPath)
		cause := fmt.Errorf("%s: %w", message, startErr)
		// The unclassified path: no OOM, no firewall/cgroup rejection, and no
		// backendAdjustmentFromLog rule matched the log. Mark it explicitly so the
		// launch caller can consult the advisor for a diagnosis. The wrapper is
		// advisory-only and wraps the exact error the caller would have seen.
		return memoryPlanEvidence{}, &backendUnclassifiedProbeError{LogExcerpt: backendUnclassifiedLogExcerpt(logData), Cause: cause}
	}
	// Some model/backend incompatibilities are reported as startup warnings and
	// the server continues after silently disabling the feature. That is not a
	// successful verification of the requested memory shape. This log contains
	// only the contained startup/model-load phase (no user requests), so it is a
	// trusted place to convert the warning into a typed full re-plan.
	if adjustment := backendAdjustmentFromLog(logData); adjustment != nil {
		return memoryPlanEvidence{}, &backendLaunchAdjustmentError{Adjustment: *adjustment}
	}
	parsed := parseIKAllocationDevices(logData)
	devicesVisible := !req.CPUMode && caps != nil && len(caps.GPUs) > 0
	coverageComplete := guardedProbeCoverageComplete(summary, guardLibrary != "", cgroupStatsComplete, devicesVisible)
	devices := reconcileGuardedDevices(parsed, summary)
	if !coverageComplete && !req.AllowLiveMemoryProbe {
		return memoryPlanEvidence{}, &liveMemoryProbeConsentError{Reason: "the automatic memory probe completed without full CUDA/cgroup evidence, so only an explicitly approved one-use result is available"}
	}
	level := memoryEvidenceAllocated
	if !coverageComplete {
		level = memoryEvidenceOraclePlanned
	}
	coverage := memprobe.Coverage{
		GuardLoaded: summary.Loaded, DeviceAllocations: summary.DeviceEvents,
		PinnedAllocations: summary.PinnedEvents, CgroupV2: cgroupStatsComplete,
		Complete: coverageComplete,
	}
	evidence := memoryPlanEvidence{Level: level, Backend: be.Identity, Devices: devices, Host: summary.Host, Coverage: coverage}
	if len(evidence.Devices) == 0 {
		return memoryPlanEvidence{}, fmt.Errorf("contained backend probe reached health but produced neither allocator events nor parseable memory buffers; this is unexpected — try again, or check that the selected backend and its memory guard library installed correctly")
	}
	if coverageComplete {
		planDevices, host := guardedPlanDevices(devices, summary)
		host.CgroupLimitBytes = uint64(memoryMaxMB) * 1024 * 1024
		plan := memprobe.Plan{
			Key:             key,
			Evidence:        memprobe.EvidenceGuardedAllocated,
			BackendIdentity: be.Identity,
			ModelIdentity:   placement.SpecTargetIdentity(model),
			ShapeIdentity:   key,
			Outcome:         "fit",
			Coverage:        coverage,
			Devices:         planDevices,
			Host:            host,
			BackendArgs:     append([]string(nil), serverArgs...),
		}
		if _, err := memprobe.Save(cfg.CacheDir, plan); err != nil {
			fmt.Fprintf(os.Stderr, "[launch] warning: could not persist guarded allocation evidence: %v\n", err)
		}
	} else {
		fmt.Fprintln(os.Stderr, "[launch] warning: allocation coverage was incomplete; using this explicitly approved live result once and not caching it")
	}
	return evidence, nil
}

// failedAllocationPreflightMessage keeps an unclassified backend failure from
// becoming a dead end. It retains the backend's strongest diagnostic and the
// persisted evidence path, then names bounded launch controls that can avoid a
// cache/shape incompatibility while the optional advisor is unavailable.
func failedAllocationPreflightMessage(logData, failureLogPath string) string {
	message := "contained backend memory probe did not complete"
	if detail := backendLoadFailureDiagnostic(logData); detail != "" {
		message += ": " + detail
	}
	message += "; try --kv-quality f16, a smaller --ctx-size, or --kv-placement cpu"
	if failureLogPath != "" {
		message += " (full probe evidence: " + failureLogPath + ")"
	}
	return message
}

// TotalMB is the device's planned VRAM demand at load time.
func (d preflightDevice) TotalMB() int {
	return d.ModelMB + d.ContextMB + d.ComputeMB + d.UnaccountedMB
}

func preflightContextTotalMB(devs []preflightDevice) int {
	total := 0
	for _, d := range devs {
		if d.ContextMB > 0 {
			total += d.ContextMB
		}
	}
	return total
}

// findFitParamsBin locates the llama-fit-params binary belonging to the given
// server binary: the oracle must sit in the same directory as the resolved
// server, i.e. come from the same build. Empty when unavailable.
//
// Same-build is required, not merely preferred. An app-home .bin directory can
// hold llama-server linked into ik_llama's build next to llama-fit-params
// linked into mainline's; pairing them would price ik_llama's allocations with
// mainline's graph planner. A bare server name is resolved through PATH first
// and held to the same rule.
//
// modelArch guards against a same-build oracle that still cannot load the
// served architecture; a failed architecture probe does not refuse, because the
// contained exact-argv probe remains available either way.
func findFitParamsBin(serverBin, modelArch string) string {
	if serverBin == "" {
		return ""
	}
	if filepath.Base(serverBin) == serverBin {
		found, err := exec.LookPath(serverBin)
		if err != nil {
			return ""
		}
		serverBin = found
	}
	resolved, err := filepath.EvalSymlinks(serverBin)
	if err != nil {
		return ""
	}
	candidate := filepath.Join(filepath.Dir(resolved), backends.FitParamsTool)
	if fi, err := os.Stat(candidate); err != nil || fi.IsDir() {
		return ""
	}
	if modelArch != "" {
		if supported, probed := backends.BackendSupportsArch(candidate, modelArch); probed && !supported {
			return ""
		}
	}
	return candidate
}

// preflightArgValueFlags are the launch flags that shape memory allocation.
// Server networking, sampling and logging are omitted. Memory policy flags
// must survive even when a particular fit-params build rejects them: an oracle
// error selects the contained exact-argv probe, whereas dropping a flag can
// incorrectly admit a different allocation shape.
var preflightArgValueFlags = map[string]bool{
	"-m": true, "--model": true,
	"-c": true, "--ctx-size": true, "--ctx": true,
	"-b": true, "--batch-size": true,
	"-ub": true, "--ubatch-size": true,
	"-ctk": true, "--cache-type-k": true,
	"-ctv": true, "--cache-type-v": true,
	"-np": true, "--parallel": true,
	"-ngl": true, "--n-gpu-layers": true, "--gpu-layers": true,
	"-ts": true, "--tensor-split": true,
	"-sm": true, "--split-mode": true,
	"-ot": true, "--override-tensor": true,
	"-ncmoe": true, "--n-cpu-moe": true,
	"-fa": true, "--flash-attn": true,
	"-mg": true, "--main-gpu": true,
	"-dev": true, "--device": true,
	"--override-kv": true,
	// Lazy lookup reads decide whether ~195 GiB of Engram tables are counted
	// at all; the fit pass must see the same tier as the server.
	"-lzm": true, "--lazy-mode": true,
	"-lm": true, "--load-mode": true,
}

// These switches change KV placement, graph shape or host/model allocation.
var preflightBoolFlags = map[string]bool{
	"--swa-full": true,
	"-kvo":       true, "--kv-offload": true, "-nkvo": true, "--no-kv-offload": true,
	"-kvu": true, "--kv-unified": true, "-no-kvu": true, "--no-kv-unified": true,
	"--op-offload": true, "--no-op-offload": true,
	"-cmoe": true, "--cpu-moe": true,
	"--mmap": true, "--no-mmap": true, "--mlock": true,
	"--repack": true, "-nr": true, "--no-repack": true, "--no-host": true,
}

// preflightArgs preserves order, including repeated last-wins overrides.
func preflightArgs(serverArgs []string) []string {
	out := []string{"--fit-print", "on"}
	for i := 0; i < len(serverArgs); i++ {
		a := serverArgs[i]
		if preflightBoolFlags[a] {
			out = append(out, a)
			continue
		}
		flag, value, inline := strings.Cut(a, "=")
		if inline && preflightBoolFlags[flag] {
			out = append(out, a) // Preserve backend-specific boolean syntax or rejection.
			continue
		}
		if !preflightArgValueFlags[flag] {
			continue
		}
		if inline {
			out = append(out, flag, value)
			continue
		}
		if i+1 >= len(serverArgs) {
			out = append(out, flag) // Let the oracle reject the malformed shape.
			continue
		}
		value = serverArgs[i+1]
		// A negative numeric value (for example -ngl -1) is a value, not a flag.
		// Do not consume a following option when the value is missing.
		if strings.HasPrefix(value, "-") {
			if _, err := strconv.Atoi(value); err != nil {
				out = append(out, flag)
				continue
			}
		}
		out = append(out, flag, value)
		i++
	}
	return out
}

// fitPreflightArgs is the argv runFitPreflight gives the oracle (without the
// binary), so the gated admission reads the oracle's device selection from
// the same argv the oracle receives.
func fitPreflightArgs(fitBin string, serverArgs []string) []string {
	return server.LoadModeArgs(append([]string{fitBin}, preflightArgs(serverArgs[1:])...))[1:]
}

// runFitPreflight executes the no-alloc accounting and parses the per-device
// rows. serverArgs are the real launch args (binary path at index 0).
// runFitPreflight returns the measured per-device rows and the backend's own
// stderr. The stderr matters: llama.cpp reports "swa_full is not supported by
// this model" as a load-time WARNING on an otherwise successful start, so it
// never reached backendAdjustmentFromLog, which only ran on startup failures.
// The flag then survived the whole launch. Measured 2026-08-02 on deepseek4:
// carrying --swa-full cost 6364 MiB of context instead of 871 MiB — 5.5 GiB of
// the main GPU spent on a feature the model silently ignored.
func runFitPreflight(fitBin string, serverArgs []string) ([]preflightDevice, string, error) {
	args := fitPreflightArgs(fitBin, serverArgs)
	cmd := exec.Command(fitBin, args...)
	// Same device numbering contract as the real server launch (server.go):
	// placement indices are PCI-ordered, CUDA's default order is fastest-first.
	env := os.Environ()
	filtered := env[:0]
	oldLibraryPath := ""
	for _, e := range env {
		if !strings.HasPrefix(e, "CUDA_DEVICE_ORDER=") {
			if strings.HasPrefix(e, "LD_LIBRARY_PATH=") {
				oldLibraryPath = strings.TrimPrefix(e, "LD_LIBRARY_PATH=")
				continue
			}
			filtered = append(filtered, e)
		}
	}
	libraryPath := fitPreflightLibraryPath(fitBin)
	if oldLibraryPath != "" {
		libraryPath += string(os.PathListSeparator) + oldLibraryPath
	}
	if !server.HIPLaunch {
		filtered = append(filtered, "CUDA_DEVICE_ORDER=PCI_BUS_ID")
	}
	cmd.Env = append(filtered, "LD_LIBRARY_PATH="+libraryPath)

	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	done := make(chan struct{})
	var out []byte
	var err error
	go func() {
		out, err = cmd.Output()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(2 * time.Minute):
		_ = cmd.Process.Kill()
		<-done
		return nil, stderr.String(), fmt.Errorf("fit-params preflight timed out; falling back automatically for this launch")
	}
	if err != nil {
		detail := strings.TrimSpace(stderr.String())
		if detail != "" {
			const maxDetail = 600
			if len(detail) > maxDetail {
				detail = detail[len(detail)-maxDetail:]
			}
			return nil, stderr.String(), fmt.Errorf("fit-params preflight failed: %w: %s", err, detail)
		}
		return nil, stderr.String(), fmt.Errorf("fit-params preflight failed: %w", err)
	}

	var devs []preflightDevice
	for _, line := range strings.Split(string(out), "\n") {
		f := strings.Fields(line)
		if len(f) < 4 {
			continue
		}
		model, err1 := strconv.Atoi(f[1])
		ctx, err2 := strconv.Atoi(f[2])
		comp, err3 := strconv.Atoi(f[3])
		if err1 != nil || err2 != nil || err3 != nil {
			continue
		}
		devs = append(devs, preflightDevice{Name: f[0], ModelMB: model, ContextMB: ctx, ComputeMB: comp})
	}
	if len(devs) == 0 {
		return nil, stderr.String(), fmt.Errorf("fit-params preflight produced no device rows")
	}
	return devs, stderr.String(), nil
}

func fitPreflightLibraryPath(fitBin string) string {
	dirs := []string{filepath.Dir(fitBin)}
	if resolved, err := filepath.EvalSymlinks(fitBin); err == nil {
		resolvedDir := filepath.Dir(resolved)
		if resolvedDir != dirs[0] {
			dirs = append([]string{resolvedDir}, dirs...)
		}
	}
	return strings.Join(dirs, string(os.PathListSeparator))
}

// backendSpecCandidateValidator returns a cached, no-allocation load probe for
// the selected backend. It catches private GGML tensor types and draft
// architectures that look compatible in metadata but the binary cannot load.
func backendSpecCandidateValidator(be *backendInfo, modelArch string) func(string) error {
	if be == nil {
		return nil
	}
	fitBin := findFitParamsBin(be.Path, modelArch)
	if fitBin == "" {
		return nil
	}
	results := map[string]error{}
	return func(path string) error {
		if err, ok := results[path]; ok {
			return err
		}
		_, _, err := runFitPreflight(fitBin, []string{
			"llama-fit-candidate", "-m", path,
			"-c", "512", "-b", "128", "-ub", "64", "-ngl", "all",
		})
		results[path] = err
		return err
	}
}

// draftPreflightServerArgs maps the server's separate draft configuration back
// to the ordinary model/context flags understood by llama-fit-params. Running
// the no-allocation oracle once for the target and once for the companion gives
// us backend-measured model/KV/graph bytes for both without loading either.
//
// A head-only MTP companion gets no oracle run: the oracle loads without
// load_mtp and cannot load a file that holds only NextN blocks, and the run
// would open every device for nothing. headOnlyMTPPreflightReservation prices
// it from GGUF instead.
func draftPreflightServerArgs(strategy *placement.Strategy) []string {
	if strategy == nil || strategy.Draft == nil || strategy.Draft.Path == "" || isHeadOnlyMTPCompanion(strategy) {
		return nil
	}
	draft := strategy.Draft
	args := []string{"llama-fit-draft", "-m", draft.Path}
	draftCTX := strategy.ContextSize
	if draft.SupportsDraftCTX && draft.CTXSizeDraft > 0 {
		draftCTX = draft.CTXSizeDraft
	}
	if draftCTX > 0 {
		args = append(args, "-c", strconv.Itoa(draftCTX))
	}
	if strategy.BatchSize > 0 {
		args = append(args, "-b", strconv.Itoa(strategy.BatchSize))
	}
	if strategy.UBatchSize > 0 {
		args = append(args, "-ub", strconv.Itoa(strategy.UBatchSize))
	}
	if draft.KVTypeDraft != "" {
		args = append(args, "-ctk", draft.KVTypeDraft, "-ctv", draft.KVTypeDraft)
	}
	if strategy.Parallel > 0 {
		args = append(args, "-np", strconv.Itoa(strategy.Parallel))
	}
	ngl := draft.GPULayersDraft
	if ngl == "" {
		ngl = "all"
	}
	args = append(args, "-ngl", ngl)
	if draft.DraftGPU >= 0 {
		args = append(args, "--device", draftDeviceForPreflight(strategy.BackendTag, draft.DraftGPU))
	}
	if strategy.FlashAttention {
		args = append(args, "--flash-attn", "on")
	}
	return args
}

func draftDeviceForPreflight(backendTag string, gpu int) string {
	if strings.Contains(strings.ToLower(backendTag), "vulkan") {
		return fmt.Sprintf("Vulkan%d", gpu)
	}
	if strings.EqualFold(strings.TrimSpace(backendTag), "rocm") {
		return fmt.Sprintf("ROCm%d", gpu)
	}
	return fmt.Sprintf("CUDA%d", gpu)
}

func mergePreflightDevices(groups ...[]preflightDevice) []preflightDevice {
	order := []string{}
	byName := map[string]preflightDevice{}
	for _, group := range groups {
		for _, d := range group {
			if _, ok := byName[d.Name]; !ok {
				order = append(order, d.Name)
			}
			merged := byName[d.Name]
			merged.Name = d.Name
			merged.ModelMB += d.ModelMB
			merged.ContextMB += d.ContextMB
			merged.ComputeMB += d.ComputeMB
			merged.UnaccountedMB += d.UnaccountedMB
			byName[d.Name] = merged
		}
	}
	out := make([]preflightDevice, 0, len(order))
	for _, name := range order {
		out = append(out, byName[name])
	}
	return out
}

func hasExternalSpecCompanion(strategy *placement.Strategy) bool {
	return strategy != nil && strategy.Draft != nil && strategy.Draft.Type != placement.DraftNone && strategy.Draft.Path != ""
}

func isHeadOnlyMTPCompanion(strategy *placement.Strategy) bool {
	return hasExternalSpecCompanion(strategy) && strategy.Draft.Type == placement.DraftMTP && strategy.Draft.HeadOnlyMTP != nil
}

// headOnlyMTPDraftDevice is the oracle row name of a head-only companion's
// --device-draft, as draftPreflightServerArgs would select it.
func headOnlyMTPDraftDevice(strategy *placement.Strategy) string {
	return draftDeviceForPreflight(strategy.BackendTag, strategy.Draft.DraftGPU)
}

// headOnlyMTPPreflightReservation charges a head-only MTP companion without
// an oracle run (placement.HeadOnlyMTPDraftReservation): its weights and
// NextN KV on the draft device, plus a graph reserve there of the largest
// target compute row (at least 1 GiB), the embedded-MTP rule's reserve: the
// MTP graph is one block and the output head at the target's ubatch, with
// fewer outputs (common/speculative.cpp sets n_outputs_max to n_parallel).
// The target's recurrent rollback snapshots and its h_nextn hand-off go on
// every target device that holds memory, since which of them hold the
// recurrent layers and the output is not proven here.
func headOnlyMTPPreflightReservation(adm *admissionRows, model *placement.ModelProfile, strategy *placement.Strategy, target []preflightDevice) ([]preflightDevice, error) {
	if !isHeadOnlyMTPCompanion(strategy) {
		return nil, nil
	}
	r, err := placement.HeadOnlyMTPDraftReservation(model, strategy)
	if err != nil {
		return nil, err
	}
	const computeFloorMB = 1024
	computeMB := computeFloorMB
	for _, d := range target {
		computeMB = max(computeMB, d.ComputeMB)
	}
	draftDev := headOnlyMTPDraftDevice(strategy)
	if _, ok := adm.index(draftDev); !ok {
		return nil, fmt.Errorf("the draft device %s is not a device this launch admits", draftDev)
	}
	rows := []preflightDevice{{Name: draftDev, ModelMB: r.WeightsMB, ContextMB: r.ContextMB, ComputeMB: computeMB}}
	var targetRows []string
	for _, d := range target {
		if _, ok := adm.index(d.Name); !ok || d.TotalMB() == 0 {
			continue
		}
		rows = append(rows, preflightDevice{Name: d.Name, UnaccountedMB: r.RSSnapshotMB + r.HNextnMB})
		targetRows = append(targetRows, d.Name)
	}
	if len(targetRows) == 0 {
		return nil, fmt.Errorf("the target has no measured device rows to charge its MTP hand-off on")
	}
	fmt.Fprintf(os.Stderr, "[launch] head-only MTP companion priced from GGUF, no oracle run: %s weights=%d kv=%d compute=%d MiB; rs=%d h_nextn=%d MiB on each of [%s]\n",
		draftDev, r.WeightsMB, r.ContextMB, computeMB, r.RSSnapshotMB, r.HNextnMB, strings.Join(targetRows, " "))
	return rows, nil
}

func isEmbeddedMainlineMTP(strategy *placement.Strategy) bool {
	return strategy != nil && strategy.Draft != nil &&
		strategy.Draft.Type == placement.DraftMTP && strategy.Draft.Path == "" &&
		strings.EqualFold(strategy.Draft.SpecType, "draft-mtp")
}

// embeddedMTPPreflightReservation supplies the context+compute rows that the
// standalone fit-params frontend cannot request. llama-server creates a second
// LLAMA_CONTEXT_TYPE_MTP against the target model, so weights are already in the
// target rows but KV and graph buffers are not. The exact MTP layer KV formula is
// metadata-derived; charging that full amount plus at least one full target graph
// reserve to every active CUDA device is intentionally conservative near a limit.
func embeddedMTPPreflightReservation(model *placement.ModelProfile, strategy *placement.Strategy, target []preflightDevice) ([]preflightDevice, error) {
	return embeddedMTPPreflightReservationRows(nil, model, strategy, target)
}

// embeddedMTPPreflightReservationRows is embeddedMTPPreflightReservation for
// the rows of adm; nil is today's CUDA charge, unchanged.
func embeddedMTPPreflightReservationRows(adm *admissionRows, model *placement.ModelProfile, strategy *placement.Strategy, target []preflightDevice) ([]preflightDevice, error) {
	if !isEmbeddedMainlineMTP(strategy) || model == nil {
		return nil, nil
	}
	if !strings.EqualFold(strategy.KVPlacement, "gpu") {
		return nil, fmt.Errorf("embedded MTP Auto requires verified GPU KV placement; rerun with --spec off to skip this check")
	}
	kvType := strategy.Draft.KVTypeDraft
	if kvType == "" {
		kvType = "f16" // llama.cpp's draft-context default
	}
	contextMB := placement.EmbeddedMTPContextMB(model, strategy.ContextSize, kvType)
	if contextMB <= 0 {
		return nil, fmt.Errorf("embedded MTP context cannot be derived from GGUF metadata; rerun with --spec off to skip this check")
	}
	const computeFloorMB = 1024
	if adm != nil {
		return nonCUDAEmbeddedMTPReservation(adm, model, strategy, target, contextMB, computeFloorMB)
	}
	rows := make([]preflightDevice, 0, len(target))
	for _, d := range target {
		if _, ok := cudaDeviceIndex(d.Name); !ok {
			continue
		}
		computeMB := d.ComputeMB
		if computeMB < computeFloorMB {
			computeMB = computeFloorMB
		}
		rows = append(rows, preflightDevice{Name: d.Name, ContextMB: contextMB, ComputeMB: computeMB})
	}
	if len(rows) == 0 {
		return nil, fmt.Errorf("embedded MTP has no measured CUDA device rows; rerun with --spec off to skip this check")
	}
	return rows, nil
}

// preflightWorstDeficit compares the backend's planned per-GPU demand against
// free VRAM. The only extra terms are measured per-device CUDA context overhead
// and measured runtime graph growth for the exact runtime signature. Missing
// entries mean unknown and contribute 0; there are no percentage reserves or
// static fallback margins hidden in this calculation. Device rows are matched
// to GPUs by CUDA index == detect index, both PCI-ordered under
// CUDA_DEVICE_ORDER=PCI_BUS_ID.
func cudaDeviceIndex(name string) (int, bool) {
	if !strings.HasPrefix(name, "CUDA") {
		return 0, false
	}
	idx, err := strconv.Atoi(strings.TrimPrefix(name, "CUDA"))
	return idx, err == nil
}

func preflightWorstDeficit(devs []preflightDevice, gpus []detect.GPU, overheadByGPU, runtimeGrowthByGPU map[int]int) (int, int, string) {
	dev, deficit, _, summary := preflightWorstDeficitRows(nil, devs, gpus, overheadByGPU, runtimeGrowthByGPU)
	return dev, deficit, summary
}

// preflightWorstDeficitRows is preflightWorstDeficit with the rows matched
// and the free memory read through rows; nil is today's CUDA matching. shortMB
// holds the deficit of every GPU that has one.
func preflightWorstDeficitRows(rows *admissionRows, devs []preflightDevice, gpus []detect.GPU, overheadByGPU, runtimeGrowthByGPU map[int]int) (worstDev, worstDeficit int, shortMB map[int]int, _ string) {
	worstDev, shortMB = -1, map[int]int{}
	var summary []string
	for _, d := range devs {
		idx, ok := rows.index(d.Name)
		if !ok {
			continue
		}
		for _, g := range gpus {
			if g.Index != idx {
				continue
			}
			overheadMB := overheadByGPU[idx]
			runtimeMB := runtimeGrowthByGPU[idx]
			fitMB := d.TotalMB()
			need := fitMB + overheadMB + runtimeMB
			free := rows.freeMB(g)
			// Decompose fit into the components the probe already measured. The
			// success path prints model/context/compute per device; the failure
			// path printed only the total, so a plan that does NOT fit -- the one
			// case where knowing why matters -- could not be attributed without
			// re-deriving it by hand. That cost three wrong attributions on
			// 2026-09-15 (see PLANOVER), including one that blamed compute buffers
			// the probe cache then showed scale linearly.
			summary = append(summary, fmt.Sprintf(
				"%s %d/%d MiB (fit=%d [model=%d context=%d compute=%d unaccounted=%d] overhead=%d runtime=%d)",
				d.Name, need, free, fitMB,
				d.ModelMB, d.ContextMB, d.ComputeMB, d.UnaccountedMB,
				overheadMB, runtimeMB))
			deficit := need - free
			if deficit > 0 {
				shortMB[idx] = deficit
			}
			if deficit > worstDeficit {
				worstDev, worstDeficit = idx, deficit
			}
		}
	}
	return worstDev, worstDeficit, shortMB, strings.Join(summary, ", ")
}

// gatedAdmissionArgvRefusal is what the gated (non-CUDA) admission refuses
// from the argv alone, before its memory oracle runs; nil when the oracle
// would run. fitBin is findFitParamsBin's answer for the backend and model.
// preflightPlacement and the dry run (planLaunch) share it, so a dry run
// exits non-zero for exactly these refusals.
func gatedAdmissionArgvRefusal(req *launchRequest, be *backendInfo, fitBin string, serverArgs, environ []string) error {
	// Split mode tensor loads the cards as one Meta() device: the oracle has
	// no per-card row to map, so the gated path cannot admit it.
	if tensorSplitRequested(serverArgs, environ) {
		return fmt.Errorf("%s memory cannot be proven: %v", admissionRowPrefix(be), errTensorSplitUnadmitted)
	}
	if fitBin == "" {
		return fmt.Errorf("%s memory cannot be proven: this backend build has no %s that loads this model; build that target from the same source tree and place it beside the server, in %s", admissionRowPrefix(be), backends.FitParamsTool, filepath.Dir(be.Path))
	}
	return nil
}

// preflightPlacement runs the selected backend's memory gate for one launch attempt. It
// returns a normalized outcome with the evidence level that supports it. A rejected
// companion is distinct from a memory deficit: the caller disables speculation
// and recomputes the target-only placement instead of launching a known-bad pair.
// the caller feeds the deficit into the re-planner instead of paying a real
// load to learn the same thing. Mainline oracle infrastructure failures remain
// best-effort; an ik allocation canary failure is blocking because treating an
// incomplete contained allocation as proof would immediately repeat it in the
// real server.
func preflightPlacement(req *launchRequest, be *backendInfo, cfg *configForPreflight, caps *detect.Capabilities, model *placement.ModelProfile, strategy *placement.Strategy, serverArgs []string) preflightOutcome {
	outcome := preflightOutcome{Device: -1, Evidence: memoryPlanEvidence{Level: memoryEvidenceNone}}
	if be == nil || caps == nil || len(caps.GPUs) == 0 {
		return outcome
	}
	cacheBackendTag := scopedProbeBackendTagForStrategy(req, model, be, strategy)
	fitBin := findFitParamsBin(be.Path, model.ModelArch)
	// Gated (admission_rows.go): the backend's non-CUDA rows are mapped and
	// admitted. The contained allocation probe cannot prove their memory: its
	// allocator guard and log parsing see CUDA only, and amdgpu spills to
	// system memory instead of failing, so a load that succeeds proves nothing.
	var inventory []detect.PCIDisplay
	gated := nonCUDAAdmissionApplies(be, caps, func() []detect.PCIDisplay {
		inventory = hostPCIDisplays()
		return inventory
	})
	if gated {
		if err := gatedAdmissionArgvRefusal(req, be, fitBin, serverArgs, os.Environ()); err != nil {
			outcome.Err = admissionUnknown(err)
			return outcome
		}
	}
	allocationProbe := false
	var targetDevs []preflightDevice
	var fitStderr string
	if fitBin == "" && cfg.DryRun {
		outcome.ProbeUnavailable = "the backend has no " + backends.FitParamsTool + " memory oracle beside it; a launch measures this argv with a contained model load, which a dry run does not start"
		return outcome
	}
	if fitBin == "" {
		allocationProbe = true
		evidence, err := runGuardedAllocationPreflight(req, be, cfg, caps, model, serverArgs)
		if err != nil {
			if adjustment, ok := err.(*backendLaunchAdjustmentError); ok {
				outcome.BackendAdjustment = &adjustment.Adjustment
				return outcome
			}
			if oom, ok := err.(*ikAllocationOOMError); ok {
				return allocationOOMOutcome(outcome, oom)
			}
			if unavailable, ok := err.(*memoryProbeUnavailableError); ok {
				outcome.ProbeUnavailable = unavailable.Reason
				return outcome
			}
			outcome.Err = err
			return outcome
		}
		outcome.Evidence = evidence
		targetDevs = evidence.Devices
	} else {
		var err error
		oracleStarted := time.Now()
		targetDevs, fitStderr, err = runFitPreflight(fitBin, serverArgs)
		oracleOutcome, oracleReason := "planned", ""
		if err != nil {
			oracleOutcome, oracleReason = "failed", err.Error()
		}
		cfg.Work.record(launchWorkRecord{Kind: "oracle", Model: modelBasename(model), Backend: backendIdentity(be),
			ArgvHash: argvHash(serverArgs), ElapsedSec: time.Since(oracleStarted).Seconds(), Outcome: oracleOutcome, Reason: oracleReason})
		if err != nil && gated {
			outcome.Err = admissionUnknown(fmt.Errorf("%s memory cannot be proven: the selected backend's memory oracle failed (%v), and the contained allocation probe cannot measure %s devices; fix the oracle error, or unset GGRUN_EXPERIMENTAL_AMD for the unchecked path", admissionRowPrefix(be), err, admissionRowPrefix(be)))
			return outcome
		}
		if err != nil && cfg.DryRun {
			outcome.ProbeUnavailable = fmt.Sprintf("the backend's memory oracle failed (%v); a launch measures this argv with a contained model load, which a dry run does not start", err)
			return outcome
		}
		if err != nil {
			fmt.Fprintf(os.Stderr, "[launch] selected-backend memory oracle failed; switching to contained allocation probe: %v\n", err)
			allocationProbe = true
			fitBin = ""
			evidence, allocationErr := runGuardedAllocationPreflight(req, be, cfg, caps, model, serverArgs)
			if allocationErr != nil {
				if adjustment, ok := allocationErr.(*backendLaunchAdjustmentError); ok {
					outcome.BackendAdjustment = &adjustment.Adjustment
					return outcome
				}
				if oom, ok := allocationErr.(*ikAllocationOOMError); ok {
					return allocationOOMOutcome(outcome, oom)
				}
				if unavailable, ok := allocationErr.(*memoryProbeUnavailableError); ok {
					outcome.ProbeUnavailable = unavailable.Reason
					return outcome
				}
				outcome.Err = allocationErr
				return outcome
			}
			outcome.Evidence = evidence
			targetDevs = evidence.Devices
		} else {
			targetDevs = oracleDevicesExcludingLookupTier(targetDevs, sparseLookupOracleFor(be, model), strategy)
			outcome.Evidence = memoryPlanEvidence{
				Level:   memoryEvidenceOraclePlanned,
				Backend: be.Tag,
				Devices: append([]preflightDevice(nil), targetDevs...),
			}
		}
	}
	// The oracle loads the model for real (no_alloc), so any capability warning
	// the model triggers is already on its stderr — before a byte of VRAM is
	// committed. Acting on it here drops the dead flag and re-plans against the
	// smaller context, instead of carrying it through the entire launch because
	// the backend "only warned" and never failed.
	if adjustment := backendAdjustmentFromLog(fitStderr); adjustment != nil {
		// An explicit user flag is not ggrun's to remove. The backend only
		// warned here — it loaded fine — so the launch continues; say plainly
		// that the flag buys nothing, because silently carrying it is how
		// --swa-full cost 5.5 GiB of the main GPU on deepseek4 for a feature the
		// model ignored.
		if adjustment.RemoveFlag != "" && userExplicitBackendFlag(req, adjustment.RemoveFlag) {
			fmt.Fprintf(os.Stderr,
				"[launch] %s is a no-op on this model (%s), but you asked for it explicitly, so it stays. Drop it to reclaim the VRAM it reserves.\n",
				adjustment.RemoveFlag, adjustment.Reason,
			)
		} else {
			advisory := *adjustment
			advisory.Advisory = true
			outcome.BackendAdjustment = &advisory
			return outcome
		}
	}
	devs := targetDevs
	companionRejected := false
	var draftDevs []preflightDevice
	var draftArgs []string
	if !allocationProbe {
		if args := draftPreflightServerArgs(strategy); len(args) > 0 {
			if flashAttentionOff(req) {
				args = append(args, "--flash-attn", "off")
			}
			var draftErr error
			draftDevs, _, draftErr = runFitPreflight(fitBin, args)
			if draftErr != nil {
				fmt.Fprintf(os.Stderr, "[launch] companion rejected by selected backend; disabling speculation: %v\n", draftErr)
				companionRejected = true
			} else {
				draftArgs = args
				devs = mergePreflightDevices(targetDevs, draftDevs)
			}
		}
	}
	var rows *admissionRows
	if gated {
		var rowsErr error
		rows, rowsErr = buildAdmissionRows(be, caps, inventory, cfg.BaselineServing)
		if rowsErr == nil {
			// Each oracle run prints rows for the devices its own argv
			// selects (a server --device, the companion's --device), so each
			// run is checked against its argv before the merged rows are
			// charged; a device no run selects is not charged.
			type oracleRun struct {
				args []string
				devs []preflightDevice
			}
			runs := []oracleRun{{serverArgs, targetDevs}}
			if draftArgs != nil {
				runs = append(runs, oracleRun{draftArgs, draftDevs})
			}
			var sels []oracleDevices
			for _, run := range runs {
				sel, selErr := oracleDeviceSelection(fitPreflightArgs(fitBin, run.args), os.Environ())
				if rowsErr = selErr; rowsErr == nil {
					rowsErr = rows.checkSelectedRows(run.devs, sel)
				}
				if rowsErr != nil {
					break
				}
				sels = append(sels, sel)
			}
			// A head-only MTP companion has no oracle run; its --device-draft
			// is used all the same.
			if !allocationProbe && isHeadOnlyMTPCompanion(strategy) {
				sels = append(sels, oracleDevices{names: []string{headOnlyMTPDraftDevice(strategy)}})
			}
			rows.useSelected(sels...)
		}
		if rowsErr != nil {
			outcome.Err = admissionUnknown(rowsErr)
			return outcome
		}
		fmt.Fprintf(os.Stderr, "%s admission rows: %s\n", cfg.tag(), rows.summary())
	}
	if !allocationProbe && isEmbeddedMainlineMTP(strategy) {
		reservation, reserveErr := embeddedMTPPreflightReservationRows(rows, model, strategy, targetDevs)
		if reserveErr != nil {
			fmt.Fprintf(os.Stderr, "[launch] embedded MTP memory cannot be proven; disabling speculation: %v\n", reserveErr)
			outcome.CompanionRejected = true
			return outcome
		}
		devs = mergePreflightDevices(devs, reservation)
	}
	if !allocationProbe && isHeadOnlyMTPCompanion(strategy) {
		reservation, reserveErr := headOnlyMTPPreflightReservation(rows, model, strategy, targetDevs)
		if reserveErr != nil {
			fmt.Fprintf(os.Stderr, "[launch] head-only MTP companion memory cannot be proven; disabling speculation: %v\n", reserveErr)
			outcome.CompanionRejected = true
			return outcome
		}
		devs = mergePreflightDevices(devs, reservation)
	}
	// Feed the backend's measured context and compute buffers back into placement
	// BEFORE checking fit, regardless of outcome. A re-plan below
	// (ReplanAfterOOM -> Compute) must see these real numbers immediately, not
	// the first-launch formulas that produced this (possibly wrong) strategy.
	if model != nil && strategy != nil {
		computeByGPU := map[int]int{}
		allocation := placement.MeasuredAllocation{
			Evidence:          string(outcome.Evidence.Level),
			PlacementIdentity: placement.AllocationPlacementIdentity(strategy),
			ContextByGPU:      map[int]int{},
			ModelByGPU:        map[int]int{},
			UnaccountedByGPU:  map[int]int{},
		}
		for _, d := range targetDevs {
			if idx, ok := rows.index(d.Name); ok {
				computeByGPU[idx] = d.ComputeMB
				allocation.ContextByGPU[idx] = d.ContextMB
				allocation.ModelByGPU[idx] = d.ModelMB
				allocation.UnaccountedByGPU[idx] = d.UnaccountedMB
				continue
			}
			if d.Name == "Host" {
				allocation.ContextHostMB = d.ContextMB
				allocation.ModelHostMB = d.ModelMB
				allocation.UnaccountedHostMB = d.UnaccountedMB
			}
		}
		if !allocationProbe || !hasExternalSpecCompanion(strategy) {
			allocation.ContextTotalMB = preflightContextTotalMB(targetDevs)
			if err := placement.RecordMeasuredAllocation(cfg.CacheDir, model, strategy.ContextSize,
				strategy.UBatchSize, strategy.KVQuality, strategy.KVPlacement, cacheBackendTag,
				caps.GPUs, strategy.Parallel, allocation); err != nil {
				fmt.Fprintf(os.Stderr, "[launch] warning: could not persist scoped allocation evidence: %v\n", err)
			}
		}
		_ = placement.RecordMeasuredComputeBuffers(cfg.CacheDir, model, strategy.ContextSize, strategy.UBatchSize, strategy.KVQuality, strategy.KVPlacement, cacheBackendTag, caps.GPUs, strategy.Parallel, computeByGPU)
		if fitBin != "" && hostExpertCardPlan(strategy) && !strategy.VerifiedConfigReused && !req.UBatchSizeSet && !req.NoCachedConfig {
			// The next plan weighs the batch sizes against each other. The cold
			// estimate, several times too high here, cannot do that.
			measureUBatchCandidates(fitBin, serverArgs, cfg, caps, model, strategy, cacheBackendTag, rows,
				placement.UnmeasuredHostExpertSteps(cfg.CacheDir, model, strategy, cacheBackendTag, caps.GPUs))
		}
	}
	overheadByGPU := rows.overheadByGPU(cfg.CacheDir, caps.GPUs)
	var runtimeGrowthByGPU map[int]int
	if model != nil && strategy != nil {
		// Cold-start carry: agree with the fit loop — a device without keyed
		// growth reserves the measured related-key growth so preflight and
		// placement both pack around it (preflight must not fit while the real
		// launch would OOM, or vice versa). Per device: a measurement on one GPU
		// is no evidence for another.
		runtimeGrowthByGPU = runtimeGrowthReserve(
			placement.RuntimeGraphGrowthByGPU(cfg.CacheDir, model, strategy.ContextSize, strategy.UBatchSize, strategy.KVQuality, strategy.KVPlacement, cacheBackendTag, caps.GPUs, strategy.Parallel),
			placement.RelatedModelRuntimeGraphGrowth(cfg.CacheDir, model, caps.GPUs, strategy.Parallel, cacheBackendTag),
			caps.GPUs, 0)
	}
	if err := rows.checkMemory(devs); err != nil {
		if cfg.BaselineServing {
			outcome.ProbeUnavailable = err.Error() + " while the baseline serves; exact admission decides"
		} else {
			outcome.Err = admissionUnknown(err)
		}
		return outcome
	}
	dev, deficit, shortMB, summary := preflightWorstDeficitRows(rows, devs, caps.GPUs, overheadByGPU, runtimeGrowthByGPU)
	if (isEmbeddedMainlineMTP(strategy) || (!allocationProbe && isHeadOnlyMTPCompanion(strategy))) && deficit > 0 {
		_, targetDeficit, _, _ := preflightWorstDeficitRows(rows, targetDevs, caps.GPUs, overheadByGPU, runtimeGrowthByGPU)
		if targetDeficit == 0 {
			label := "embedded MTP"
			if isHeadOnlyMTPCompanion(strategy) {
				label = "head-only MTP companion"
			}
			fmt.Fprintf(os.Stderr, "[launch] %s reservation does not fit (%s); disabling speculation and keeping the proven target placement\n", label, summary)
			outcome.CompanionRejected = true
			return outcome
		}
	}
	outcome.Summary = summary
	if deficit > 0 {
		if !cfg.DryRun {
			fmt.Fprintf(os.Stderr, "[launch] preflight: placement does not fit (%s) - re-planning before load\n", summary)
		}
		if fitBin != "" && model != nil && model.IsMoE && strategy != nil && !usesCardSubset(strategy) {
			// The re-plan below may fall through pkg/placement's ubatch-fit
			// ladder (maximizeMoEGPUFitByUBatch). Without this, a ladder rung
			// that was never measured here falls back to the first-launch
			// heuristic — the same wrong-by-4x estimate that produced this
			// deficit in the first place, just at a different ubatch.
			measureUBatchCandidates(fitBin, serverArgs, cfg, caps, model, strategy, cacheBackendTag, rows,
				slices.DeleteFunc(slices.Clone(placement.UBatchFitLadder), func(ub int) bool { return ub >= strategy.UBatchSize }))
		}
		outcome.Device = dev
		outcome.DeficitMB = deficit
		outcome.ShortMB = shortMB
		outcome.DoesNotFit = true
		outcome.CompanionRejected = companionRejected
		for _, d := range devs {
			if idx, ok := rows.index(d.Name); ok && idx == dev {
				outcome.DeviceComputeMB += d.ComputeMB
				outcome.DeviceContextMB += d.ContextMB
			}
		}
		return outcome
	}
	if !cfg.DryRun {
		fmt.Printf("[launch] preflight: placement fits (%s)\n", summary)
	}
	outcome.CompanionRejected = companionRejected
	return outcome
}

func allocationOOMOutcome(outcome preflightOutcome, oom *ikAllocationOOMError) preflightOutcome {
	if oom == nil {
		return outcome
	}
	outcome.Device = oom.Device
	outcome.AllocMBMeasured = oom.AllocMB > 0
	outcome.AllocMB = maxPreflightInt(oom.AllocMB, 1)
	outcome.DeficitMB = maxPreflightInt(oom.DeficitMB, 1)
	outcome.ShortMB = map[int]int{oom.Device: outcome.DeficitMB}
	outcome.IsComputeBuffer = oom.IsComputeBuffer
	outcome.IsKVCache = oom.IsKVCache
	outcome.DoesNotFit = true
	return outcome
}

// measureUBatchCandidates runs the no-alloc preflight for other ubatch sizes of
// the current placement and records each one's real per-GPU compute buffer, so
// a downstream re-plan at one of them (the ubatch-fit ladder, the steps of a
// card plan with experts in RAM) has measured data to work from rather than the
// heuristic first-launch estimate. Best-effort: a failed candidate run just
// means that size stays on the heuristic.
func measureUBatchCandidates(fitBin string, serverArgs []string, cfg *configForPreflight, caps *detect.Capabilities, model *placement.ModelProfile, strategy *placement.Strategy, backendTag string, rows *admissionRows, ubatches []int) {
	for _, ub := range ubatches {
		candArgs := replaceUBatchArg(serverArgs, ub)
		devs, _, err := runFitPreflight(fitBin, candArgs)
		if err != nil {
			continue
		}
		computeByGPU := map[int]int{}
		for _, d := range devs {
			if idx, ok := rows.index(d.Name); ok {
				computeByGPU[idx] = d.ComputeMB
			}
		}
		_ = placement.RecordMeasuredComputeBuffers(cfg.CacheDir, model, strategy.ContextSize, ub, strategy.KVQuality, strategy.KVPlacement, backendTag, caps.GPUs, strategy.Parallel, computeByGPU)
	}
}

// stagedPrefillUBatchRaise proposes a larger physical microbatch for an
// admitted automatic plan whose host-resident experts are staged onto a GPU
// during prefill (placement.StagedPrefillUBatchRaiseCandidates). Each rung is
// checked with the backend's no-alloc oracle on this exact argv with only -ub
// (and, for an automatic context, --ctx-size) changed; a rung qualifies only
// if model weights stay on the same devices, no backend compatibility warning
// appears, and no device is short by the measure that admitted the current
// plan. It returns the largest such rung and its context, or 0. The caller
// still sends the new argv through full preflight.
//
// The microbatch is reserved before context (user policy, 2026-09-30): when a
// rung is short only because an automatic context filled the cards, context
// is fitted to what remains, never below the minimum per agent. The fit reads
// only oracle answers. GLM-5.3-Flash's compute buffers grow with ubatch x
// context, so its KV rows alone priced every rung as unaffordable at any context.
func stagedPrefillUBatchRaise(fitBin string, serverArgs []string, current []preflightDevice, cfg *configForPreflight, caps *detect.Capabilities,
	model *placement.ModelProfile, strategy *placement.Strategy, backendTag string, candidates []int, contextAuto bool) (int, int) {
	if fitBin == "" || model == nil || strategy == nil || caps == nil || len(candidates) == 0 {
		return 0, 0
	}
	modelRows := func(devs []preflightDevice) string {
		parts := []string{}
		for _, d := range devs {
			parts = append(parts, fmt.Sprintf("%s=%d", d.Name, d.ModelMB))
		}
		sort.Strings(parts)
		return strings.Join(parts, ",")
	}
	want := modelRows(current)
	overheadByGPU := placement.PlanningCUDAOverheadByGPU(cfg.CacheDir, caps.GPUs)
	// The growth this model measured under related keys, raised to any
	// estimate a warmup abort left at the rung: that estimate is kept free at
	// every context, or the fit would return one granule below the failure.
	relatedByUB := map[int]map[int]int{}
	relatedGrowth := func(ub int) map[int]int {
		if related, ok := relatedByUB[ub]; ok {
			return related
		}
		related := map[int]int{}
		for dev, mb := range placement.RelatedModelRuntimeGraphGrowth(cfg.CacheDir, model, caps.GPUs, strategy.Parallel, backendTag) {
			related[dev] = mb
		}
		for dev, mb := range placement.EstimatedRuntimeGraphGrowthAtUBatch(cfg.CacheDir, model, ub, strategy.KVQuality, strategy.KVPlacement, backendTag, caps.GPUs, strategy.Parallel) {
			related[dev] = max(related[dev], mb)
		}
		relatedByUB[ub] = related
		return related
	}
	check := func(ub, ctx int) (raiseProbe, bool) {
		args := replaceUBatchArg(serverArgs, ub)
		if ctx != strategy.ContextSize {
			args = replaceContextArg(args, ctx)
		}
		devs, stderr, err := runFitPreflight(fitBin, args)
		if err != nil || backendAdjustmentFromLog(stderr) != nil || modelRows(devs) != want {
			return raiseProbe{}, false
		}
		// A device whose growth at this rung was never measured here keeps the
		// unmeasured reserve: a context fitted to the oracle's boundary would
		// leave nothing for it. A measurement on another device does not count.
		growth := runtimeGrowthReserve(
			placement.RuntimeGraphGrowthByGPU(cfg.CacheDir, model, ctx, ub, strategy.KVQuality, strategy.KVPlacement, backendTag, caps.GPUs, strategy.Parallel),
			relatedGrowth(ub), activePreflightGPUs(devs, caps.GPUs), raiseUnmeasuredGrowthMB)
		return raiseProbe{ctx: ctx, devs: devs, slack: preflightDeviceSlack(devs, caps.GPUs, overheadByGPU, growth)}, true
	}
	minimum := placement.MinimumContext(model, strategy.ContextMinimum) // only plans with one slot get here
	for _, ub := range candidates {
		p, ok := check(ub, strategy.ContextSize)
		if ok && !p.fits() && contextAuto && strategy.ContextSize > minimum {
			p, ok = largestFittingContext(minimum, p, func(ctx int) (raiseProbe, bool) { return check(ub, ctx) })
		}
		if !ok || !p.fits() {
			if contextAuto {
				fmt.Fprintf(os.Stderr, "[launch] ubatch %d not admitted by backend accounting with at least %d tokens of automatic context\n", ub, minimum)
			} else {
				fmt.Fprintf(os.Stderr, "[launch] ubatch %d not admitted by backend accounting at the explicit context\n", ub)
			}
			continue
		}
		computeByGPU := map[int]int{}
		for _, d := range p.devs {
			if idx, ok := cudaDeviceIndex(d.Name); ok {
				computeByGPU[idx] = d.ComputeMB
			}
		}
		_ = placement.RecordMeasuredComputeBuffers(cfg.CacheDir, model, p.ctx, ub, strategy.KVQuality, strategy.KVPlacement, backendTag, caps.GPUs, strategy.Parallel, computeByGPU)
		return ub, p.ctx
	}
	return 0, 0
}

// raiseProbe is one oracle answer for a candidate microbatch: the context it
// was asked at, its rows, and the MiB each CUDA device has left (negative when
// short).
type raiseProbe struct {
	ctx   int
	devs  []preflightDevice
	slack map[int]int
}

func (p raiseProbe) fits() bool {
	for _, mb := range p.slack {
		if mb < 0 {
			return false
		}
	}
	return true
}

// largestFittingContext searches automatic context between minimum and hi, an
// oracle answer that is short. Every row is close to linear in context, compute
// included, so each step interpolates the nearest fitting and short answers.
// Only a context the oracle admitted is returned.
func largestFittingContext(minimum int, hi raiseProbe, check func(int) (raiseProbe, bool)) (raiseProbe, bool) {
	lo, ok := check(minimum)
	if !ok || !lo.fits() {
		return lo, false
	}
	for attempt := 0; attempt < 4; attempt++ {
		next := interpolateFittingContext(lo, hi)
		if next <= lo.ctx {
			break
		}
		p, ok := check(next)
		if !ok {
			break
		}
		if p.fits() {
			lo = p
		} else {
			hi = p
		}
	}
	return lo, true
}

// interpolateFittingContext is the largest 1,024-token context below hi at
// which every device short at hi reaches zero slack on the line through lo.
func interpolateFittingContext(lo, hi raiseProbe) int {
	best := hi.ctx - 1
	for idx, short := range hi.slack {
		if short >= 0 {
			continue
		}
		perToken := float64(lo.slack[idx]-short) / float64(hi.ctx-lo.ctx)
		if perToken <= 0 {
			return lo.ctx
		}
		best = min(best, lo.ctx+int(float64(lo.slack[idx])/perToken))
	}
	return best / 1024 * 1024
}

// admittedPlan is a placement exact preflight admitted in this launch, with
// the argv and oracle rows that admitted it.
type admittedPlan struct {
	strategy *placement.Strategy
	args     []string
	devs     []preflightDevice
}

// chooseStagedPrefillPlan raises every placement admitted in this launch and
// returns the index, microbatch and context of the lowest staged-prefill plus
// decode cost (placement.HostExpertAgentCost). Placement and microbatch
// compete for the same VRAM: on GLM-5.3-Flash a re-plan that put two more
// expert layers on the GPUs left no room for a larger microbatch, while the
// plan it replaced could run ubatch 128 — 39% less staged prefill traffic
// against 4.7% fewer decode host reads. The current (last) plan wins ties and
// is the only candidate when costs are unknown. ub is 0 when nothing helps.
func chooseStagedPrefillPlan(fitBin string, plans []admittedPlan, cfg *configForPreflight, caps *detect.Capabilities,
	model *placement.ModelProfile, opts placement.Options, backendTag func(*placement.Strategy) string, contextAuto bool) (int, int, int) {
	if len(plans) == 0 {
		return -1, 0, 0
	}
	current := len(plans) - 1
	type result struct{ ub, ctx int }
	evaluate := func(p admittedPlan) (result, float64, bool) {
		r := result{p.strategy.UBatchSize, p.strategy.ContextSize}
		if candidates := placement.StagedPrefillUBatchRaiseCandidates(caps, opts, p.strategy); len(candidates) > 0 {
			if ub, ctx := stagedPrefillUBatchRaise(fitBin, p.args, p.devs, cfg, caps, model, p.strategy, backendTag(p.strategy), candidates, contextAuto); ub > 0 {
				r = result{ub, ctx}
			}
		}
		cost, ok := placement.HostExpertAgentCost(caps, model, opts, r.ub, p.strategy.NCPUMoE)
		return r, cost, ok
	}
	best, bestResult := current, result{}
	bestResult, bestCost, ok := evaluate(plans[current])
	if ok {
		seen := map[string]bool{placementKey(plans[current].strategy): true}
		for i := 0; i < current; i++ {
			// The same placement gives the same answer; only a different
			// expert/backbone layout can trade residency for microbatch.
			key := placementKey(plans[i].strategy)
			if seen[key] {
				continue
			}
			seen[key] = true
			if r, cost, ok := evaluate(plans[i]); ok && cost < bestCost*0.98 {
				best, bestResult, bestCost = i, r, cost
			}
		}
	}
	if best == current && bestResult.ub == plans[current].strategy.UBatchSize {
		return best, 0, 0
	}
	return best, bestResult.ub, bestResult.ctx
}

// placementKey identifies the weight layout of a plan: expert layers on the
// host, tensor split and expert pins.
func placementKey(s *placement.Strategy) string {
	return fmt.Sprintf("%d|%v|%s", s.NCPUMoE, s.TensorSplit, s.OTString)
}

// raiseUnmeasuredGrowthMB is kept free on each device for a raised rung whose
// runtime growth has not been measured: CUDA pool temporaries and lazily
// loaded kernels that no-alloc accounting does not see. It is llama.cpp's own
// --fit-target default. GLM-5.3-Flash at ubatch 512, fitted to the oracle's
// exact boundary, aborted in warmup with 256 MiB free on CUDA0.
const raiseUnmeasuredGrowthMB = 1024

// runtimeGrowthReserve is the runtime graph growth to hold free on each of
// gpus. A device's own keyed measurement is kept as observed, zero included.
// A device without one is unknown, whatever its peers measured: it reserves
// the largest growth the model measured under a related key, or floorMB if
// that is larger. GPUs outside gpus get no entry.
func runtimeGrowthReserve(measured, related map[int]int, gpus []detect.GPU, floorMB int) map[int]int {
	out := map[int]int{}
	for _, g := range gpus {
		if mb, ok := measured[g.Index]; ok {
			out[g.Index] = mb
		} else if mb := max(related[g.Index], floorMB); mb > 0 {
			out[g.Index] = mb
		}
	}
	return out
}

// activePreflightGPUs is the subset of gpus the oracle placed anything on.
func activePreflightGPUs(devs []preflightDevice, gpus []detect.GPU) []detect.GPU {
	used := map[int]bool{}
	for _, d := range devs {
		if idx, ok := cudaDeviceIndex(d.Name); ok && d.TotalMB() > 0 {
			used[idx] = true
		}
	}
	var out []detect.GPU
	for _, g := range gpus {
		if used[g.Index] {
			out = append(out, g)
		}
	}
	return out
}

// preflightDeviceSlack is the MiB each CUDA device has left after its oracle
// rows, CUDA overhead and runtime graph growth; negative when short.
func preflightDeviceSlack(devs []preflightDevice, gpus []detect.GPU, overheadByGPU, runtimeGrowthByGPU map[int]int) map[int]int {
	required := map[int]int{}
	for _, d := range devs {
		if idx, ok := cudaDeviceIndex(d.Name); ok {
			required[idx] += d.TotalMB()
		}
	}
	out := map[int]int{}
	for _, g := range gpus {
		if mb, ok := required[g.Index]; ok {
			out[g.Index] = g.VRAMFreeMB() - mb - overheadByGPU[g.Index] - runtimeGrowthByGPU[g.Index]
		}
	}
	return out
}

// replaceContextArg sets --ctx-size/-c to ctx, appending it if absent.
func replaceContextArg(args []string, ctx int) []string {
	out := append([]string(nil), args...)
	val := strconv.Itoa(ctx)
	for i, a := range out {
		if (a == "--ctx-size" || a == "-c") && i+1 < len(out) {
			out[i+1] = val
			return out
		}
	}
	return append(out, "--ctx-size", val)
}

// replaceUBatchArg returns a copy of args with -ub/--ubatch-size's value set
// to ub, appending the flag if absent. Leaves the input slice untouched.
func replaceUBatchArg(args []string, ub int) []string {
	out := append([]string(nil), args...)
	val := strconv.Itoa(ub)
	for i, a := range out {
		if (a == "-ub" || a == "--ubatch-size") && i+1 < len(out) {
			out[i+1] = val
			return out
		}
	}
	return append(out, "-ub", val)
}

// configForPreflight is the slice of config the preflight needs; a tiny struct
// keeps preflightPlacement testable without a full config.Config.
type configForPreflight struct {
	CacheDir string
	// Work bounds and records the enclosing admission. Nil is unbounded.
	Work *admissionWork
	// BaselineServing marks a calibration prescreen while the serving
	// baseline still holds its memory. Gated rows then cannot use live
	// readings, and a device left without one makes the outcome inconclusive.
	BaselineServing bool
	// DryRun runs the launch's check for a dry run: no contained model load (an
	// argv without a working oracle is reported unavailable) and no fit lines.
	// CacheDir is then the dry run's private copy, so what the check files for
	// the next re-plan changes nothing a later plan reads.
	DryRun bool
}

// tag is the console prefix of the preflight's lines.
func (c *configForPreflight) tag() string {
	if c != nil && c.DryRun {
		return "[dry-run]"
	}
	return "[launch]"
}

// allocationProbeStartOptions gives the contained probe the limit of its
// admission phase (the no-progress window for an ordinary start) and a
// progress line of its own: the probe can do the whole cold read of a model,
// and its backend output is discarded.
func allocationProbeStartOptions(limit loadLimit, opts server.StartOptions, progress io.Writer) (time.Duration, server.StartOptions) {
	timeout, opts := limit.startOptions(opts)
	opts.ProgressOut, opts.ProgressTag = progress, "[launch] allocation probe:"
	return timeout, opts
}

// allocationProbeTimeout bounds the contained allocation probe. A --dry-run
// probe used a fixed two minutes on the assumption that it touches no weights,
// but ik_llama's dry run still reads and repacks every expert tensor: a fresh
// install timed out at expert layer 56/60 of a 148.5 GiB MiniMax-M3 and failed
// closed on its first launch. The bound is a ceiling, not a cost, so a dry run
// gets the same size-scaled budget as a load.
func allocationProbeTimeout(model *placement.ModelProfile) time.Duration {
	return autoStartupTimeout(model)
}
