package main

import (
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"

	"github.com/raketenkater/ggrun/pkg/controller"
)

// evidenceCompleteCanary marks a degraded result of a test that ran in full:
// every long request answered, with room to prove prefix reuse. Raise the
// version when RunCacheCanary changes: older results then lead to a new test.
const evidenceCompleteCanary = "cache-canary-complete/v1"

// launchKey is the argv's hash with the size of a prompt cache in RAM left out:
// it follows the free RAM and differs from start to start. No cache (0) is
// another launch. The test's result does not depend on the size: its long
// requests stay in one slot, and its short one fits the smallest cache.
func launchKey(argv []string) string {
	argv = slices.Clone(argv)
	for i, arg := range argv {
		name, value, joined := strings.Cut(arg, "=")
		if name != "-cram" && name != "--cache-ram" {
			continue
		}
		if !joined && i+1 < len(argv) {
			value = argv[i+1]
		}
		if n, err := strconv.Atoi(value); err != nil || n <= 0 {
			continue
		}
		if joined {
			argv[i] = "--cache-ram=+"
		} else {
			argv[i], argv[i+1] = "--cache-ram", "+"
		}
	}
	return controller.HashArgs(argv)
}

// completeTest returns the event of a full test that ended degraded, and
// whether p holds the result of a full test at all.
func completeTest(p controller.Profile) (degraded *controller.Event, complete bool) {
	for i, e := range p.Events {
		switch {
		case e.State == controller.StateCacheVerified:
			complete = true
		case e.State == controller.StateDegraded && e.Evidence == evidenceCompleteCanary:
			complete = true
			if p.State == controller.StateDegraded {
				degraded = &p.Events[i]
			}
		}
	}
	return degraded, complete
}

// knownDegradedLaunch says whether the test of this launch may be left out, and
// says so: the two newest complete tests of its model, engine build and
// hardware in this scope both ended degraded, and the newest result of this
// launch is one of them. One bad result by chance leads to another test. A
// pending speed search needs a fresh result, and --no-cached-config asks for a
// new test.
func knownDegradedLaunch(req *launchRequest, store controller.Store, scope string, want controller.Profile) bool {
	if req.CalibrationPending || req.NoCachedConfig {
		return false
	}
	var newest string // the newest result of this launch
	var pair []controller.Profile
	for _, p := range store.Results(scope) {
		if p.BackendIdentity != want.BackendIdentity || p.ModelIdentity != want.ModelIdentity ||
			p.HardwareIdentity != want.HardwareIdentity {
			continue
		}
		if newest == "" && p.Properties[controller.PropertyLaunchKey] == want.Properties[controller.PropertyLaunchKey] {
			newest = p.ID
		}
		if _, complete := completeTest(p); complete && len(pair) < 2 {
			pair = append(pair, p)
		}
	}
	if len(pair) < 2 || (newest != pair[0].ID && newest != pair[1].ID) {
		return false
	}
	last, _ := completeTest(pair[0])
	if before, _ := completeTest(pair[1]); last == nil || before == nil {
		return false
	}
	fmt.Fprintf(os.Stderr, "[verify] launch test not repeated: the last two complete tests ended degraded, the latest on %s (%s); "+
		"serving, placement is not promoted (--no-cached-config tests again)\n", last.At.Local().Format("2006-01-02"), last.Reason)
	return true
}
