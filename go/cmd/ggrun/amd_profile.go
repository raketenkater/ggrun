package main

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"time"

	"github.com/raketenkater/ggrun/pkg/amdprofile"
	"github.com/raketenkater/ggrun/pkg/detect"
)

// The COMPUTE power profile for AMD cards a Vulkan backend runs on (Linux,
// amdgpu, GGRUN_EXPERIMENTAL_AMD=1, an AMD selection). Under ROCm the kernel
// selects it for a compute process by itself; under Vulkan a bursty load
// (CPU-expert MoE decode) otherwise runs near the idle clock.
//
// Two steps:
//   - planAMDComputeProfile, at selection time, only reads: which cards would
//     run COMPUTE. That prediction is a calibration scope component
//     (amdPowerProfileScope), so performance evidence measured under one
//     profile is never reused under the other.
//   - ensureAMDComputeProfile, at the first production backend start (after
//     planning and admission, so a refused launch never touches a card),
//     writes, once per launch. A restore guardian (pkg/amdprofile) puts the
//     previous state back when this process ends; releaseAMDComputeProfile
//     does it at once before the process replaces itself with exec.
//
// The switch is an environment variable, like the experimental gate it sits
// behind: it reaches launch, the TUI and wrapped launches alike, and the
// launch flag parser stays as it is.
const amdComputeProfileEnv = "GGRUN_AMD_COMPUTE_PROFILE"

const amdPCIDevicesRoot = "/sys/bus/pci/devices"

// amdProfilePlan is one launch's power profile plan.
type amdProfilePlan struct {
	sys       amdprofile.Sysfs
	addresses []string
	predicted map[string]bool // address -> expected to run COMPUTE
	scope     string
	applied   bool
	// journalDir and startGuard are the guardian's; tests replace startGuard.
	journalDir string
	startGuard func(amdprofile.Sysfs, string) (amdprofile.Holder, error)
}

// runAMDProfileGuard runs the restore guardian and exits when args name it;
// it returns for every other command. The sysfs root is this constant, never
// an argument.
func runAMDProfileGuard(args []string) {
	if len(args) > 0 && args[0] == amdprofile.GuardCommand {
		os.Exit(amdprofile.GuardMain(amdPCIDevicesRoot, args[1:], os.Stdin, os.Stdout))
	}
}

// amdComputeProfileSwitch reads the off switch. Unset or an explicit yes is
// on; an explicit no is off; anything else is off too, with a note, because
// the switch exists to keep ggrun's hands off a card.
func amdComputeProfileSwitch(value string) (on bool, note string) {
	switch strings.ToLower(strings.TrimSpace(value)) {
	case "", "1", "on", "true", "yes":
		return true, ""
	case "0", "off", "false", "no":
		return false, fmt.Sprintf("AMD power profile: left as is (%s=%s)", amdComputeProfileEnv, value)
	}
	return false, fmt.Sprintf("AMD power profile: left as is: %s=%q is not one of 1/on/true/yes or 0/off/false/no", amdComputeProfileEnv, value)
}

// amdComputeProfileAddresses is the gate: the PCI addresses of the cards this
// launch selected, when they run on a Vulkan backend under the experimental
// AMD gate on Linux; nothing otherwise (NVIDIA, CPU-only, ROCm, Windows,
// unselected cards).
func amdComputeProfileAddresses(goos string, gate bool, switchValue string, req *launchRequest, be *backendInfo) ([]string, string) {
	if goos != "linux" || !gate || req == nil || req.vendorSelection == nil || be == nil {
		return nil, ""
	}
	sel := req.vendorSelection
	if sel.Dialect != "vulkan" || !strings.EqualFold(be.Dialect, "vulkan") {
		return nil, ""
	}
	if on, note := amdComputeProfileSwitch(switchValue); !on {
		return nil, note
	}
	out := make([]string, 0, len(sel.Devices))
	for _, d := range sel.Devices {
		if d.Display.Vendor == "amd" && d.Display.Driver == "amdgpu" && amdprofile.ValidAddress(d.Display.Address) {
			out = append(out, d.Display.Address)
		}
	}
	return out, ""
}

// planAMDComputeProfile is the selection-time step: it reads the cards and
// keeps the plan on req. It writes nothing.
func planAMDComputeProfile(req *launchRequest, be *backendInfo, cacheDir string, w io.Writer) {
	addresses, note := amdComputeProfileAddresses(runtime.GOOS, detect.ExperimentalAMD(), os.Getenv(amdComputeProfileEnv), req, be)
	if note != "" {
		fmt.Fprintf(w, "[launch] %s\n", note)
	}
	if len(addresses) == 0 || req == nil {
		return
	}
	if abs, err := filepath.Abs(cacheDir); err == nil {
		cacheDir = abs
	}
	req.amdProfile = newAMDProfilePlan(amdprofile.Sysfs{Root: amdPCIDevicesRoot}, addresses, filepath.Join(cacheDir, "amd-profile"), startAMDProfileGuard)
	if req.amdProfile.scope != "" {
		// The verified-config key is cached on req: derive it again with the
		// profile component.
		req.verifiedScopeKey, req.verifiedScopeShape = "", ""
	}
}

func newAMDProfilePlan(sys amdprofile.Sysfs, addresses []string, journalDir string, start func(amdprofile.Sysfs, string) (amdprofile.Holder, error)) *amdProfilePlan {
	p := &amdProfilePlan{sys: sys, addresses: addresses, predicted: map[string]bool{}, journalDir: journalDir, startGuard: start}
	var computeCards []string
	for _, o := range sys.Predict(addresses) {
		if o.Compute {
			p.predicted[o.Address] = true
			computeCards = append(computeCards, o.Address)
		}
	}
	if len(computeCards) > 0 {
		sort.Strings(computeCards)
		p.scope = "compute:" + strings.Join(computeCards, ",")
	}
	return p
}

// amdPowerProfileScope is the calibration and verified-config scope
// component: "" (every key unchanged) unless selected cards run COMPUTE.
func amdPowerProfileScope(req *launchRequest) string {
	if req == nil || req.amdProfile == nil {
		return ""
	}
	return req.amdProfile.scope
}

// ensureAMDComputeProfile is the start-time step, called by the production
// backend start; it acts once per launch.
func ensureAMDComputeProfile(req *launchRequest, w io.Writer) {
	if req == nil || req.amdProfile == nil || req.amdProfile.applied {
		return
	}
	req.amdProfile.apply(w)
}

// activeAMDPlan is the plan applied in this process, re-armed by a release.
var activeAMDPlan *amdProfilePlan

func (p *amdProfilePlan) apply(w io.Writer) {
	p.applied = true
	activeAMDPlan = p
	for _, l := range amdprofile.ReadReport(p.journalDir) {
		fmt.Fprintf(w, "[launch] AMD power profile, earlier restore: %s\n", l)
	}
	for _, l := range amdprofile.Reconcile(p.sys, p.journalDir) {
		fmt.Fprintf(w, "[launch] AMD power profile: %s\n", l)
	}
	needGuard := false
	for _, o := range p.sys.Predict(p.addresses) {
		needGuard = needGuard || o.Set
	}
	var holder amdprofile.Holder = refuseHolder{}
	if needGuard {
		h, err := p.startGuard(p.sys, p.journalDir)
		if err != nil {
			fmt.Fprintf(w, "[launch] AMD power profile: not changed on %s: the restore guardian did not start (%v)\n", strings.Join(p.addresses, ", "), err)
			for _, o := range p.sys.Predict(p.addresses) {
				if o.Set && p.predicted[o.Address] {
					fmt.Fprintf(w, "[launch] AMD power profile: %s runs its previous profile, but this launch's calibration evidence is keyed as COMPUTE\n", o.Address)
				}
			}
			return
		}
		holder = h
	}
	var locked []string
	for _, o := range p.sys.Apply(p.addresses, holder) {
		switch {
		case o.Set:
			fmt.Fprintf(w, "[launch] AMD power profile: %s set to COMPUTE (was %s at level %s); restored when ggrun stops; by hand, as root: %s\n",
				o.Address, o.Card.PrevName, o.Card.PrevLevel, amdprofile.UndoHint(p.sys.Root, o.Card))
			if o.Note != "" {
				fmt.Fprintf(w, "[launch] AMD power profile: %s: %s\n", o.Address, o.Note)
			}
		case o.NotWritable:
			locked = append(locked, o.Address)
		case o.Note != "":
			fmt.Fprintf(w, "[launch] AMD power profile: %s: %s\n", o.Address, o.Note)
		}
		if p.predicted[o.Address] && !o.Compute {
			fmt.Fprintf(w, "[launch] AMD power profile: %s runs its previous profile, but this launch's calibration evidence is keyed as COMPUTE\n", o.Address)
		}
	}
	if len(locked) > 0 {
		fmt.Fprintf(w, "[launch] AMD power profile: not changed on %s (power files not writable); to let ggrun select COMPUTE for Vulkan, see \"AMD cards\" in docs/usage.md, or set %s=0\n",
			strings.Join(locked, ", "), amdComputeProfileEnv)
	}
}

// refuseHolder stands in when no guardian runs: nothing is changed.
type refuseHolder struct{}

func (refuseHolder) Intent(amdprofile.Card) error { return fmt.Errorf("no restore guardian") }
func (refuseHolder) Held(amdprofile.Card) error   { return nil }
func (refuseHolder) Drop(amdprofile.Card) error   { return nil }

func startAMDProfileGuard(sys amdprofile.Sysfs, journalDir string) (amdprofile.Holder, error) {
	exe := "/proc/self/exe" // still runs after the binary was replaced on disk
	if runtime.GOOS != "linux" {
		var err error
		if exe, err = os.Executable(); err != nil {
			return nil, err
		}
	}
	return amdprofile.StartGuard(sys, amdprofile.GuardOptions{
		Exe: exe, Argv0: "ggrun", JournalDir: journalDir,
		OnLost: func(msg string) { fmt.Fprintf(os.Stderr, "[launch] AMD power profile: %s\n", msg) },
	})
}

// releaseAMDComputeProfile restores at once, before this process replaces
// itself with exec: the new image plans and applies again from the restored
// state.
func releaseAMDComputeProfile() {
	for _, err := range amdprofile.ReleaseAll(10 * time.Second) {
		fmt.Fprintf(os.Stderr, "[launch] AMD power profile: %v\n", err)
	}
	// If the exec fails and this process starts a backend after all, the next
	// start applies again.
	if activeAMDPlan != nil {
		activeAMDPlan.applied = false
		activeAMDPlan = nil
	}
}
