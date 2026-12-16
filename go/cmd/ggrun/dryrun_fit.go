package main

import (
	"fmt"
	"os"
	"strings"

	"github.com/raketenkater/ggrun/pkg/placement"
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

// dryRunPreflight runs the launch's memory preflight (preflightPlacement) on
// the dry run's own argv, under the device environment the launch gives the
// server and its fit tool, and on the free memory the plan used. It changes
// nothing: no model load and no evidence written. It returns the lines to
// print and the refusal the dry run exits 1 with: a preflight that fails
// closed (a launch refuses it), or an argv the --mixed-* split flags pin that
// does not fit as printed (a launch keeps that split and can only lower the
// microbatch or an automatic context, and refuses when no re-plan fits). A
// planner-owned argv that does not fit is re-planned by the launch before
// loading, so the dry run reports the deficit and exits 0.
func dryRunPreflight(plan *launchPlan) (lines []string, refusal string) {
	if plan == nil || plan.Req == nil || plan.Strategy == nil || plan.Config == nil || len(plan.ServerArgv) == 0 {
		return nil, ""
	}
	const tag = "[dry-run] memory preflight"
	if plan.Req.InventoryPath != "" {
		return []string{tag + " not run: the plan is for an --inventory, and the check prices this host's cards"}, ""
	}
	defer setPlanEnvironment(plan.EnvPrefix, plan.EnvUnset)()
	// The launch's view of the cards with the reviewer's seat charged; the
	// plan's own readings stand for the live ones, which would undo the
	// credit for our own running server.
	runtimeCaps, _ := runtimeGPUCapabilitiesWithUsage(plan.Caps, plan.Req, plan.Strategy, func(int) int { return 0 })
	cfg := &configForPreflight{CacheDir: plan.Config.CacheDir, DryRun: true, OwnServerHeldMB: plan.OwnServerHeldMB}
	out := preflightPlacement(plan.Req, plan.Backend, cfg, runtimeCaps, plan.Model, plan.Strategy, plan.ServerArgv)
	pinned := plan.Req.mixedSplit != nil
	switch {
	case out.Err != nil:
		return nil, fmt.Sprintf("%s: a launch would refuse this argv before loading: memory preflight failed closed: %v", tag, out.Err)
	case out.DoesNotFit && pinned:
		return nil, fmt.Sprintf("%s: this argv does not fit as printed (%s); a launch keeps the --mixed-* split, re-plans only the microbatch or an automatic context, and refuses when none fits", tag, out.Summary)
	case out.DoesNotFit:
		lines = append(lines, fmt.Sprintf("%s: this argv does not fit (%s); a launch re-plans from this deficit before loading, so the argv that runs differs", tag, out.Summary))
	case out.BackendAdjustment != nil:
		lines = append(lines, fmt.Sprintf("%s: fit not checked: the backend asks for a change first (%s); a launch applies it and re-plans", tag, out.BackendAdjustment.Reason))
	case out.ProbeUnavailable != "":
		lines = append(lines, fmt.Sprintf("%s not run: %s", tag, out.ProbeUnavailable))
	case out.Summary != "":
		lines = append(lines, fmt.Sprintf("%s: this argv fits (%s)", tag, out.Summary))
	}
	if out.CompanionRejected {
		lines = append(lines, tag+": the backend rejects the speculative companion; a launch serves without speculation")
	}
	return lines, ""
}

// setPlanEnvironment applies a plan's device variable (KEY=VALUE) and unsets
// what the launch unsets beside it, as the launch does before its preflight;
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
	if key, val, ok := strings.Cut(prefix, "="); ok && key != "" {
		keep(key)
		_ = os.Setenv(key, val)
	}
	for _, key := range unset {
		keep(key)
		_ = os.Unsetenv(key)
	}
	return func() {
		for i := len(prev) - 1; i >= 0; i-- {
			if prev[i].ok {
				_ = os.Setenv(prev[i].key, prev[i].val)
			} else {
				_ = os.Unsetenv(prev[i].key)
			}
		}
	}
}
