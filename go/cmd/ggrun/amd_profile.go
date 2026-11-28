package main

import (
	"fmt"
	"io"
	"os"
	"runtime"
	"strings"

	"github.com/raketenkater/ggrun/pkg/amdprofile"
	"github.com/raketenkater/ggrun/pkg/detect"
)

// The COMPUTE power profile for AMD cards a Vulkan backend runs on (Linux,
// amdgpu, GGRUN_EXPERIMENTAL_AMD=1, an AMD selection). Under ROCm the kernel
// selects it for a compute process by itself; under Vulkan a bursty load
// (CPU-expert MoE decode) otherwise runs near the idle clock. pkg/amdprofile
// sets it and a guardian process restores it when this launch process ends,
// so calibration relaunches and recovery restarts keep one profile.
//
// The switch is an environment variable, like the experimental gate it sits
// behind: it reaches launch, the TUI and wrapped launches alike, and the
// launch flag parser stays as it is.
const amdComputeProfileEnv = "GGRUN_AMD_COMPUTE_PROFILE"

const amdPCIDevicesRoot = "/sys/bus/pci/devices"

// runAMDProfileGuard runs the restore guardian (amdprofile.Sysfs.Hold) and
// exits when args name it; it returns for every other command.
func runAMDProfileGuard(args []string) {
	if len(args) > 0 && args[0] == amdprofile.GuardCommand {
		os.Exit(amdprofile.GuardMain(args[1:], os.Stdin, os.Stderr))
	}
}

func amdComputeProfileOff(value string) bool {
	switch strings.ToLower(strings.TrimSpace(value)) {
	case "0", "off", "false", "no":
		return true
	}
	return false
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
	if amdComputeProfileOff(switchValue) {
		return nil, fmt.Sprintf("AMD power profile: left as is (%s=%s)", amdComputeProfileEnv, switchValue)
	}
	out := make([]string, 0, len(sel.Devices))
	for _, d := range sel.Devices {
		if d.Display.Vendor == "amd" && d.Display.Driver == "amdgpu" && d.Display.Address != "" {
			out = append(out, d.Display.Address)
		}
	}
	return out, ""
}

// holdAMDComputeProfile is the launch's single call: set COMPUTE on the
// selected cards and hand their restore to the guardian.
func holdAMDComputeProfile(req *launchRequest, be *backendInfo, w io.Writer) {
	addresses, note := amdComputeProfileAddresses(runtime.GOOS, detect.ExperimentalAMD(), os.Getenv(amdComputeProfileEnv), req, be)
	if note != "" {
		fmt.Fprintf(w, "[launch] %s\n", note)
	}
	if len(addresses) == 0 {
		return
	}
	s := amdprofile.Sysfs{Root: amdPCIDevicesRoot}
	applyAMDComputeProfile(s, addresses, w, func(cards []amdprofile.Card) error {
		exe, err := os.Executable()
		if err != nil {
			if rerr := s.Restore(cards); len(rerr) > 0 {
				return fmt.Errorf("ggrun's own path is unknown (%v), and restoring at once failed: %v", err, rerr)
			}
			return fmt.Errorf("ggrun's own path is unknown (%v); the previous state was put back", err)
		}
		_, err = s.Hold(exe, cards)
		return err
	})
}

func applyAMDComputeProfile(s amdprofile.Sysfs, addresses []string, w io.Writer, hold func([]amdprofile.Card) error) {
	var held []amdprofile.Card
	var locked []string
	for _, o := range s.Apply(addresses) {
		switch {
		case o.Set:
			held = append(held, o.Card)
		case o.NotWritable:
			locked = append(locked, o.Address)
		case o.Note != "":
			fmt.Fprintf(w, "[launch] AMD power profile: %s: %s\n", o.Address, o.Note)
		}
	}
	if len(locked) > 0 {
		fmt.Fprintf(w, "[launch] AMD power profile: not changed on %s: its power files are not writable, so the Vulkan backend may run near the idle clock under a bursty load such as CPU-expert MoE decode (one measured case decoded about a fifth slower); allow it with the udev rule in docs/usage.md (AMD cards), or set %s=0\n",
			strings.Join(locked, ", "), amdComputeProfileEnv)
	}
	if len(held) == 0 {
		return
	}
	if err := hold(held); err != nil {
		fmt.Fprintf(w, "[launch] AMD power profile: not kept: %v\n", err)
		return
	}
	for _, c := range held {
		fmt.Fprintf(w, "[launch] AMD power profile: %s set to COMPUTE (was %s at level %s); restored to that when ggrun stops\n", c.Address, c.PrevName, c.PrevLevel)
	}
}
