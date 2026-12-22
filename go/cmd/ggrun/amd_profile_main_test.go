package main

import (
	"net/http"
	"os"
	"testing"
	"time"
)

// testIdleServerArg makes the test binary an idle stand-in server: it sleeps
// regardless of its own name (a multicall coreutils sleep, copied under
// another name, exits at once).
const testIdleServerArg = "__test-idle-server"

// testHealthServerArg makes the test binary a stand-in backend that answers
// every request with 200 on --port, for tests of the server's start.
const testHealthServerArg = "__test-health-server"

// TestMain lets the test binary act as the restore guardian and the AMD
// watchdog, through the same entries as the ggrun binary (runAMDProfileGuard,
// runAMDWatchdog), and as an idle or a healthy server.
func TestMain(m *testing.M) {
	if len(os.Args) > 1 && os.Args[1] == testIdleServerArg {
		time.Sleep(time.Minute)
		os.Exit(0)
	}
	if len(os.Args) > 3 && os.Args[1] == testHealthServerArg {
		_ = http.ListenAndServe("127.0.0.1:"+os.Args[3], http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
		os.Exit(1)
	}
	runAMDProfileGuard(os.Args[1:])
	runAMDWatchdog(os.Args[1:])
	runCacheHoldHelper(os.Args[1:])
	os.Exit(m.Run())
}
