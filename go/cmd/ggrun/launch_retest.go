package main

import (
	"fmt"
	"os"

	"github.com/raketenkater/ggrun/pkg/controller"
)

// evidenceCompleteCanary marks a degraded result of a test that ran in full:
// every long request answered, with room to prove prefix reuse. Raise the
// version when RunCacheCanary changes: older results then lead to a new test.
const evidenceCompleteCanary = "cache-canary-complete/v1"

// knownDegradedLaunch says whether the newest result for exactly this launch is
// a complete test that ended degraded, and says so. Such a test is not repeated.
// A pending speed search needs a fresh result, and --no-cached-config asks for
// a new test.
func knownDegradedLaunch(req *launchRequest, store controller.Store, scope string, want controller.Profile) bool {
	if req.CalibrationPending || req.NoCachedConfig {
		return false
	}
	last, ok := store.Latest(scope, want)
	if !ok || last.State != controller.StateDegraded {
		return false
	}
	for i := len(last.Events) - 1; i >= 0; i-- {
		if e := last.Events[i]; e.State == controller.StateDegraded && e.Evidence == evidenceCompleteCanary {
			fmt.Fprintf(os.Stderr, "[verify] launch test not repeated: on %s this exact launch ended degraded (%s); "+
				"serving, placement is not promoted (--no-cached-config tests again)\n", e.At.Local().Format("2006-01-02"), e.Reason)
			return true
		}
	}
	return false
}
