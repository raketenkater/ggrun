package main

import (
	"fmt"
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
