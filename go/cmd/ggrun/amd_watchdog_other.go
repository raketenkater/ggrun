//go:build !linux

package main

// The mixed-vendor mode runs on Linux only (activateMixedMode refuses it
// elsewhere), so there is no watchdog to run or install here.

func runMixedWatchdog([]string) {}

func installMixedGuard(*launchRequest, mixedThermalLimits, string) error { return nil }
