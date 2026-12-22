package main

import (
	"fmt"
	"os"
	"strings"

	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
	"github.com/raketenkater/ggrun/pkg/server"
)

// dryRunFitRefusal returns the refusal a dry run prints when the plan's own
// per-device ledger says KV on a GPU does not fit there, or "" when it does.
func dryRunFitRefusal(strategy *placement.Strategy) string {
	if strategy == nil {
		return ""
	}
	over := placement.DenseOffloadKVOverflow(strategy, strategy.ResourceLedger)
	if len(over) == 0 {
		return ""
	}
	return "[dry-run] plan does not fit as estimated: " + placement.FormatKVOverflow(over) +
		". Lower --ctx-size or use --kv-placement cpu."
}

// dryRunVerdictLine is the dry run's memory verdict on its own plan, from the
// plan's ledger. The ledger is an estimate: it can advise, but the launch's
// memory admission prices the exact argv and decides (a deficit there
// re-plans before the load). So the line says which of three things the
// estimate shows and leaves the decision to admission: a fit (naming the
// tightest device), known parts that fit with compute buffers unmeasured, or
// a device the estimate leaves short. overrideArgv is a --mixed-* split
// override: the ledger then prices the planner's own split, not the argv, and
// names no device. "" without a ledger.
func dryRunVerdictLine(strategy *placement.Strategy, device func(int) string, overrideArgv bool) string {
	if strategy == nil || strategy.ResourceLedger == nil {
		return ""
	}
	if device == nil {
		device = cudaDeviceLabel
	}
	ledger := strategy.ResourceLedger
	const prefix = "[dry-run] verdict: "
	if overrideArgv {
		return prefix + "not refused by the plan; the rows above price the planner's own split, not the --mixed-* override in the argv, so memory admission prices the argv at launch"
	}
	tightest, found := placement.DeviceResourceLedger{}, false
	for _, d := range ledger.Devices {
		// A card the plan leaves unused carries only the overhead reserve.
		if !d.Active || d.Role == "unused" {
			continue
		}
		if !found || d.SlackMB < tightest.SlackMB {
			tightest, found = d, true
		}
	}
	least := ""
	if found {
		least = fmt.Sprintf("tightest %s, slack %d MiB", device(tightest.GPU), tightest.SlackMB)
	}
	switch {
	case ledger.Fits:
		evidence := "the estimate"
		if ledger.Exact {
			evidence = "measured allocations"
		}
		if least != "" {
			least = " (" + least + ")"
		}
		return prefix + "fits on " + evidence + least + "; memory admission prices the argv before the load"
	case ledger.NeedsAdmission:
		names := make([]string, 0, len(ledger.MissingComputeGPUs))
		for _, gpu := range ledger.MissingComputeGPUs {
			names = append(names, device(gpu))
		}
		line := prefix + "not refused by the plan; compute buffers unmeasured on " + strings.Join(names, ", ") +
			", so memory admission decides at launch"
		if found {
			line += fmt.Sprintf(" (known parts leave %s the least slack, %d MiB)", device(tightest.GPU), tightest.SlackMB)
		}
		return line
	}
	if found && tightest.SlackMB < 0 {
		return fmt.Sprintf("%snot refused by the plan; the estimate leaves %s %d MiB short (free %d - need %d), so expect memory admission to re-plan before the load (the estimate only advises)",
			prefix, device(tightest.GPU), -tightest.SlackMB, tightest.FreeMB, tightest.FreeMB-tightest.SlackMB)
	}
	if ledger.Host.SlackMB < 0 {
		return fmt.Sprintf("%snot refused by the plan; the estimate leaves the host %d MiB short (free %d - required %d), so expect memory admission to re-plan before the load (the estimate only advises)",
			prefix, -ledger.Host.SlackMB, ledger.Host.FreeMB, ledger.Host.RequiredMB)
	}
	return prefix + "not refused by the plan; memory admission decides at launch (" + ledger.Evidence + ")"
}

// dryRunAdmission runs the launch's memory admission
// (startLaunchWithCUDAOOMRecoveryStateMode) up to its first load.
type dryRunAdmission struct {
	// OwnServerHeldMB is the plan's credit for our own running server.
	OwnServerHeldMB map[string]int
	// Last is the preflight of the argv the admission ended with.
	Last preflightOutcome
}

// startBoundary is the launch's last checks before it starts the server, as a
// launch without a terminal answers them.
func (d *dryRunAdmission) startBoundary(req *launchRequest, caps *detect.Capabilities, strategy *placement.Strategy, serverArgs []string) error {
	if err := validateHostMemoryContainment(req, caps, strategy); err != nil {
		return err
	}
	if err := confirmRequiredMMap(req, strategy, strings.NewReader(""), os.Stderr, false); err != nil {
		return err
	}
	return cacheHoldLoadModeCheck(req.cacheHold, serverArgs, func(line string) { fmt.Fprintln(os.Stderr, line) })
}

// calibrationNote says that a launch would still calibrate once this plan is
// loaded, which only a load can do: the server it ends with can then differ.
func calibrationNote(plan *launchPlan, records *config.Config, recovery *launchMemoryRecovery) string {
	strategy := *plan.Strategy
	candidates := calibrationPlan(plan.Req, records, plan.Model, plan.Backend, plan.Caps, &strategy, func(candidate *placement.Strategy) bool {
		return recovery.isRejected(buildLaunchServerArgs(plan.Req, records, plan.Backend, plan.Caps, plan.Model, candidate))
	})
	if len(candidates) < 2 {
		return ""
	}
	return fmt.Sprintf("[dry-run] calibration: a first launch loads this command, then measures up to %d alternative(s) and may keep a faster one; --calibrate off skips that", len(candidates)-1)
}

// planDryRun is the plan cmdDryRun shows: planLaunch and then the launch's
// memory admission (dryRunPreflight), with its lines and its refusal. When a
// launch would start over once from what the admission measured, so does this.
func planDryRun(req *launchRequest, in planInputs) (plan *launchPlan, lines []string, refusal, planErr *planError) {
	defer func() {
		if plan == nil || plan.Req.cardSubset == nil || in.Note == nil {
			return
		}
		// Which layout was chosen and why: once, for the plan shown.
		plan.Req.cardSubset.settle(plan.Strategy, false)
		if line := plan.Req.cardSubset.note; line != "" {
			in.Note(planNote{Stream: planStderr, Text: "[dry-run] " + line + "\n"})
		}
	}()
	plan, planErr = planLaunch(req, in)
	if planErr != nil || plan.Refusal != nil {
		return plan, nil, nil, planErr
	}
	lines, refusal, again := dryRunPreflight(plan, false)
	if !again {
		return plan, lines, refusal, nil
	}
	// Printed now, as the launch does: it explains the second plan's own notes
	// and any refusal of it.
	if in.Note != nil {
		for _, line := range lines {
			in.Note(planNote{Stream: planStderr, Text: line + "\n"})
		}
	}
	first := plan
	defer first.discardScratch()
	next, err := parseLaunchArgs(req.OriginalArgs)
	if err == nil {
		err = activateMixedMode(next)
	}
	if err != nil {
		return nil, nil, nil, &planError{Code: 2, Message: fmt.Sprintf("Error: %v", err), Err: err}
	}
	next.argvCacheDir = first.Config.CacheDir
	in.Config = func() (*config.Config, error) { return first.scratch, nil }
	in.AMDHost = nil // checked and shown with the first plan
	plan, planErr = planLaunch(next, in)
	if planErr != nil || plan.Refusal != nil {
		return plan, nil, nil, planErr
	}
	lines, refusal, _ = dryRunPreflight(plan, true)
	plan.Config = first.Config // what the rest of the output reads
	return plan, lines, refusal, nil
}

// dryRunPreflight runs the launch's memory admission on the plan: the memory
// oracle's preflight of the argv, under the device environment the launch gives
// the server and on the free memory the plan used, and the re-plans that follow
// from it. The plan becomes the one a launch would then load. It loads no model
// and files what it measures in the private copy (scratchRecords) only.
//
// It returns the lines to print and the refusal the dry run exits 1 with: the
// one a launch gives before any load. again is true when a launch would instead
// plan once more from what its oracle just measured (learnedReplanEnv);
// replanned says this plan is that second one.
func dryRunPreflight(plan *launchPlan, replanned bool) (lines []string, refusal *planError, again bool) {
	if plan == nil || plan.Req == nil || plan.Strategy == nil || plan.Config == nil || len(plan.ServerArgv) == 0 {
		return nil, nil, false
	}
	const tag = "[dry-run] memory preflight"
	if plan.Req.InventoryPath != "" {
		return []string{tag + " not run: the plan is for an --inventory, and the check prices this host's cards"}, nil, false
	}
	records, err := plan.scratchRecords()
	if err != nil {
		// Only the plan's own estimate is left to judge it.
		return []string{fmt.Sprintf("%s not run: could not copy the saved measurements: %v; the previous run's out-of-memory log and the backend's flag check are not applied either", tag, err)}, planFitRefusal(plan.Strategy), false
	}
	defer setPlanEnvironment(plan.EnvPrefix, plan.EnvUnset)()
	recovery := newLaunchMemoryRecovery()
	recovery.dryRun = &dryRunAdmission{OwnServerHeldMB: plan.OwnServerHeldMB}
	planned, before := plan.Strategy, formatCommand(plan.ServerArgv)
	plan.Req.cardSubset.settle(planned, false)
	_, strategy, args, err := startLaunchWithCUDAOOMRecoveryState(plan.Req, records, plan.Model, planned, plan.Backend, plan.Caps,
		plan.ServerArgv, startupAdmissionWindow(plan.Model), recovery)
	if err != nil {
		if shouldReplanFromLearnedEvidence(err, recovery, replanned) {
			return []string{tag + ": the first plan failed memory admission before any model load; planning once more from the memory the backend just measured, as a launch does"}, nil, true
		}
		refused := fmt.Sprintf("%s: a launch would refuse this plan before loading: %v", tag, err)
		if out := recovery.dryRun.Last; out.DoesNotFit {
			refused += fmt.Sprintf(" (last argv checked: %s)", out.Summary)
		}
		return nil, &planError{Code: 1, Message: refused + dryRunMemoryWaitNote(err), Err: err}, false
	}
	plan.adopt(planned, strategy, args)
	if formatCommand(plan.ServerArgv) != before {
		plan.describeProcess()
		lines = append(lines, tag+": re-planned from the memory the backend measured, as a launch does before loading; the argv shown is the re-planned one")
	}
	if note := calibrationNote(plan, records, recovery); note != "" {
		lines = append(lines, note)
	}
	switch out := recovery.dryRun.Last; {
	case out.ProbeUnavailable != "":
		lines = append(lines, fmt.Sprintf("%s not run: %s", tag, out.ProbeUnavailable))
		// Only the plan's own estimate is left to judge it.
		return lines, planFitRefusal(plan.Strategy), false
	case out.Summary != "":
		lines = append(lines, fmt.Sprintf("%s: this argv fits (%s)", tag, out.Summary))
	}
	return lines, nil, false
}

// setPlanEnvironment applies a plan's device variable (KEY=VALUE) and unsets
// what the launch unsets beside it, as applyGPUVisibility does in a launch;
// the returned func restores the previous values.
func setPlanEnvironment(prefix string, unset []string) (restore func()) {
	type saved struct {
		key, val string
		ok       bool
	}
	var prev []saved
	keep := func(key string) {
		val, ok := os.LookupEnv(key)
		prev = append(prev, saved{key, val, ok})
	}
	hip := server.HIPLaunch
	key, val, ok := strings.Cut(prefix, "=")
	server.HIPLaunch = ok && key == rocmVisibleDevicesKey
	if ok && key != "" {
		keep(key)
		_ = os.Setenv(key, val)
	}
	for _, key := range unset {
		keep(key)
		_ = os.Unsetenv(key)
	}
	return func() {
		server.HIPLaunch = hip
		for i := len(prev) - 1; i >= 0; i-- {
			if prev[i].ok {
				_ = os.Setenv(prev[i].key, prev[i].val)
			} else {
				_ = os.Unsetenv(prev[i].key)
			}
		}
	}
}
