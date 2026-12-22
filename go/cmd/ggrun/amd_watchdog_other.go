//go:build !linux

package main

import (
	"fmt"
	"os"

	"github.com/raketenkater/ggrun/pkg/detect"
)

// The temperature stop reads the Linux amdgpu sensors, so elsewhere there is
// no watchdog to run; a launch on AMD GPUs says so.

func runAMDWatchdog([]string) {}

func amdStopReason() string { return "" }

func amdSensorStop() string { return "" }

func amdSensorsBack() error { return nil }

func amdLiftSensorStop() error { return nil }

func amdWatchedCards() []string { return nil }

func installAMDGuard(req *launchRequest, caps *detect.Capabilities, be *backendInfo, host amdHostChecks, _ string) error {
	if w := host.watch(req, caps, be); w.Note != "" {
		fmt.Fprintf(os.Stderr, "[launch] %s\n", w.Note)
	}
	return nil
}
