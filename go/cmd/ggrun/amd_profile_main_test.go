package main

import (
	"os"
	"testing"
	"time"
)

// testIdleServerArg makes the test binary an idle stand-in server: it sleeps
// regardless of its own name (a multicall coreutils sleep, copied under
// another name, exits at once).
const testIdleServerArg = "__test-idle-server"

// TestMain lets the test binary act as the restore guardian and the mixed
// mode's watchdog, through the same entries as the ggrun binary
// (runAMDProfileGuard, runMixedWatchdog), and as an idle server.
func TestMain(m *testing.M) {
	if len(os.Args) > 1 && os.Args[1] == testIdleServerArg {
		time.Sleep(time.Minute)
		os.Exit(0)
	}
	runAMDProfileGuard(os.Args[1:])
	runMixedWatchdog(os.Args[1:])
	runCacheHoldHelper(os.Args[1:])
	os.Exit(m.Run())
}
