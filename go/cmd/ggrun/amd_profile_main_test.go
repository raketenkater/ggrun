package main

import (
	"os"
	"testing"
)

// TestMain lets the test binary act as the restore guardian and the mixed
// mode's watchdog, through the same entries as the ggrun binary
// (runAMDProfileGuard, runMixedWatchdog).
func TestMain(m *testing.M) {
	runAMDProfileGuard(os.Args[1:])
	runMixedWatchdog(os.Args[1:])
	os.Exit(m.Run())
}
