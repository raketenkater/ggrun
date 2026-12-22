package main

import (
	"errors"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
)

// planLaunch computes the first plan of a launch and of a dry run: the adjusted
// request, hardware view, model, backend, strategy and server argv, and for the
// dry run also the environment additions, memory limits and launch scope it
// shows. Both take the same steps in the same order; in (dryRunPlanInputs,
// launchPlanInputs) holds what differs: who answers the questions, what a real
// launch does to this process and host on the way (offers, Prepare, waits), and
// the console lines.
//
// It never calls os.Exit itself, and in a dry run it never writes the process
// environment. Its notes go to in.Note in order and by stream, and an error that
// ends the run comes back as a planError.
//
// The functions it calls still print some lines directly (backend selection,
// the arch KV rule, placement.Compute, host-memory containment, slot adjustment,
// calibration reuse, batch normalisation, the Claude sampling summary,
// printVRAMLedger under GGRUN_TRACE_PLACEMENT). In JSON mode cmdDryRun runs
// planLaunch under withStdoutOnStderr, so their stdout lines and the stdout notes
// reach stderr instead.
// resolveLaunchBackend can still exit through preflightIKOnlyArch.
func planLaunch(req *launchRequest, in planInputs) (*launchPlan, *planError) {
	note := in.Note
	if note == nil {
		note = func(planNote) {}
	}
	// cmdLaunch prints this and warnModelCompatibility itself, before the staging
	// copy and the waits for the previous server.
	if w := exposedHostWarning(req.Host, req.Port, req.ExtraArgs, os.Getenv); w != "" && !in.Policy.Launch {
		note(planNote{Stream: planStderr, Text: w + "\n"})
	}

	tag := "[dry-run] "
	if in.Policy.Launch {
		tag = "[launch] "
	}
	stdout, stderr := planNoteWriter{stream: planStdout, note: note}, planNoteWriter{stream: planStderr, note: note}

	// A dry-run may plan for a DIFFERENT machine, or for this one while another
	// process holds its VRAM. Planning-only: real launches refuse the flag
	// outright (see loadInventory), because exact-argv admission and observed
	// allocations are the authority for what actually fits. An inventory plan
	// reads nothing from this host's devices: no detection, and the live
	// readings planning takes later come from the inventory (useInventoryReadings).
	fromInventory := in.Policy.Inventory && req.InventoryPath != ""
	var ownServerHeldMB map[string]int
	var caps *detect.Capabilities
	var err error
	if fromInventory {
		caps, err = in.Inventory(req.InventoryPath)
		if err != nil {
			return nil, &planError{Code: 2, Message: fmt.Sprintf("Error reading inventory: %v", err), Err: err}
		}
		// Refused, never renumbered: saved host records store per-card values by
		// index under an identity that ignores the index (validateInventoryNumbering).
		if err := validateInventoryNumbering(caps.GPUs); err != nil {
			return nil, &planError{Code: 2, Message: fmt.Sprintf("Error reading inventory: %v", err), Err: err}
		}
		defer useInventoryReadings(caps, req)()
	} else {
		caps, err = in.Detect()
		if err != nil {
			return nil, &planError{Code: 1, Message: fmt.Sprintf("Error detecting hardware: %v", err), Err: err}
		}
	}

	// --gpus selects real hardware, so a name that is not there is a mistake, not
	// a hint. Silently dropping it narrowed the selection (--gpus 0,3 quietly ran
	// on one card) and dropping all of it fell back to EVERY GPU -- the opposite
	// of what someone reserving a card for other work asked for. It is rejected
	// here, before a dry run reads the model or anything is planned.
	// amd:<n> and pci:<address> name this host's cards (amd_select.go).
	if fromInventory && req.MixedVendorVulkan {
		return nil, &planError{Code: 2, Message: "Error: the mixed-vendor Vulkan mode selects this host's cards by PCI address and cannot be used with --inventory"}
	}
	if fromInventory && hasVendorSelector(req.GPUsFlag) {
		return nil, &planError{Code: 2, Message: "Error: --gpus amd:<n> and pci:<address> select this host's cards and cannot be used with --inventory"}
	}
	loadConfig := in.Config
	if loadConfig == nil {
		loadConfig = config.Load
	}
	cfg, err := loadConfig()
	if err != nil {
		return nil, &planError{Code: 2, Message: fmt.Sprintf("Error loading config: %v", err), Err: err}
	}
	if !fromInventory {
		if err := gpuIndexError(req.GPUsFlag, cfg.ReservedGPUs, caps, in.Cards.Inventory); err != nil {
			return nil, &planError{Code: 1, Message: fmt.Sprintf("Error: %v", err), Err: err}
		}
		// The cards RESERVED_GPUS leaves when none are named.
		view, notes, err := selectDefaultGPUs(req, cfg, caps, in.Cards)
		for _, line := range notes {
			note(planNote{Stream: planStderr, Text: tag + line + "\n"})
		}
		if err != nil {
			return nil, &planError{Code: 1, Message: fmt.Sprintf("Error: %v", err), Err: err}
		}
		caps = view
	}
	if selectNote, selErr := resolveGPUSelectors(req, caps, in.HostDisplays); selErr != nil {
		selErr = defaultSelectionError(req, selErr)
		return nil, &planError{Code: 1, Message: fmt.Sprintf("Error: %v", selErr), Err: selErr}
	} else if selectNote != "" {
		note(planNote{Stream: planStderr, Text: tag + selectNote + "\n"})
	}
	if gpuErr := requestedGPUsPlanError(caps, req); gpuErr != nil {
		return nil, gpuErr
	}
	req.ModelPath = resolveModelPath(req.ModelPath, cfg.ModelDir)

	model, err := in.Model(req.ModelPath)
	if err != nil {
		return nil, &planError{Code: 1, Message: fmt.Sprintf("Error parsing model: %v", err), Err: err}
	}
	if req.reservedDefault && req.ProfilePolicyIdentity != "" {
		// cmdLaunch froze it before the default cards were known. With them it
		// is the identity of the launch that names them with --gpus.
		req.ProfilePolicyIdentity = requestedLaunchPolicyIdentity(req, model)
	}
	if in.Policy.Launch {
		req.stagedModelPath = in.Staged
	} else {
		warnModelCompatibility(model)
		// The launch's staging decision, planned only: a dry run copies nothing.
		staged, stageErr := stageLookupTables(cfg, req.ModelPath, model, true, defaultNgramStageEnv(nil), func(line string) {
			note(planNote{Stream: planStderr, Text: line + "\n"})
		})
		if stageErr != nil {
			return nil, &planError{Code: 1, Message: fmt.Sprintf("Error: %v", stageErr), Err: stageErr}
		}
		req.stagedModelPath = staged
	}
	if !fromInventory {
		// Memory a cache hold keeps locked for this model counts as free.
		req.cacheHold = applyCacheHoldCredit(caps, cfg.CacheDir, req.ModelPath, cfg.ModelDir, procStartTime)
	}

	if err := amdDefaultArchError(req, model); err != nil {
		return nil, &planError{Code: 1, Message: fmt.Sprintf("Error: %v", err), Err: err}
	}
	be := in.ResolveBackend(req, model, caps)
	if mixErr := mixedBackendCheck(req, model, be); mixErr != nil {
		return nil, &planError{Code: 1, Message: fmt.Sprintf("Error: %v", mixErr), Err: mixErr}
	}
	if be == nil {
		return nil, &planError{Code: 1, Message: "Error: " + backendUnavailableMessage(req)}
	}
	applyCachedBackendCapabilities(req, cfg.CacheDir, model, be)
	if err := checkLocalSparseLookupLoaders(be, model); err != nil {
		return nil, &planError{Code: 1, Message: fmt.Sprintf("Error: %v", err), Err: err}
	}
	if !fromInventory {
		if dialectNote := refineVulkanDialect(be, in.ListDevices); dialectNote != "" {
			note(planNote{Stream: planStderr, Text: tag + dialectNote + "\n"})
		}
		if provenNote, err := proveDefaultVulkan(req, be, caps, in); err != nil {
			return nil, &planError{Code: 1, Message: fmt.Sprintf("Error: %v", err), Err: err}
		} else if provenNote != "" {
			note(planNote{Stream: planStderr, Text: tag + provenNote + "\n"})
		}
	}
	if req.vendorSelection != nil {
		if len(req.keptFree) > 0 {
			in.Mixed.Displays = in.Cards.Inventory
		}
		listers := vendorListers{ListVulkan: in.ListVulkan, ListVulkanUnder: in.ListVulkanUnder, ListVulkanFresh: in.ListVulkanFresh, ListUnderEnv: in.ListUnderEnv, Environ: os.Environ, Mixed: in.Mixed}
		selected, selectNote, selErr := applyVendorSelection(req, be, caps, listers)
		if selErr != nil {
			selErr = defaultSelectionError(req, selErr)
			return nil, &planError{Code: 1, Message: fmt.Sprintf("Error: %v", selErr), Err: selErr}
		}
		caps = selected
		note(planNote{Stream: planStderr, Text: tag + selectNote + "\n"})
		if req.MixedVendorVulkan && !in.Policy.Launch {
			mixedNote := func(line string) { note(planNote{Stream: planStderr, Text: "[dry-run] [mixed] " + line + "\n"}) }
			applyMixedPolicy(req, mixedNote)
			// The launch refuses these; so does its dry run.
			if mixErr := mixedFitToolCheck(req, be, model); mixErr != nil {
				return nil, &planError{Code: 1, Message: fmt.Sprintf("Error: %v", mixErr), Err: mixErr}
			}
			if mixErr := mixedTensorSplitCheck(req, req.ExtraArgs); mixErr != nil {
				return nil, &planError{Code: 1, Message: fmt.Sprintf("Error: %v", mixErr), Err: mixErr}
			}
			if mixErr := prepareMixedSplit(req, model, caps, mixedNote); mixErr != nil {
				return nil, &planError{Code: 1, Message: fmt.Sprintf("Error: %v", mixErr), Err: mixErr}
			}
			// Host checks read the state now: shown, never a dry-run refusal.
			if in.MixedHost != nil {
				if hostErr := in.MixedHost(cfg).run(amdSelectedCards(req)); hostErr != nil {
					mixedNote("a launch now would stop at the host checks: " + hostErr.Error())
				}
			}
			if in.ProcStartTime != nil {
				rec := liveMixedServerRecord(cfg.CacheDir, in.ProcStartTime)
				lines := planAroundOwnMixedServer(caps, rec)
				for _, line := range lines {
					mixedNote(line)
				}
				if len(lines) > 0 {
					ownServerHeldMB = rec.heldByPCI()
				}
			}
		}
		// The read-only power profile prediction: the calibration and
		// verified-config keys carry it. Only the launch prints the switch note.
		amdNotes := io.Discard
		if in.Policy.Launch {
			amdNotes = stderr
		}
		planAMDComputeProfile(req, be, in.AMDProfileRoot, cfg.CacheDir, amdNotes)
	}
	if in.AMDHost != nil && !fromInventory {
		lines, amdErr := in.AMDHost(cfg).dryRun(req, caps, be)
		for _, line := range lines {
			note(planNote{Stream: planStderr, Text: "[dry-run] " + line + "\n"})
		}
		if amdErr != nil {
			return nil, &planError{Code: 1, Message: fmt.Sprintf("Error: a launch would refuse to start: %v", amdErr), Err: amdErr}
		}
	}
	if in.Prepare != nil {
		if prepErr := in.Prepare(model, be, caps); prepErr != nil {
			return nil, &planError{Code: 1, Message: fmt.Sprintf("Error: %v", prepErr), Err: prepErr}
		}
	}
	// Claude Code's Auto permission checks must not run on the giant coding
	// model: one tool call can otherwise trigger ten extra ~25k-token turns.
	// The dedicated reviewer is a placement companion: its VRAM is reserved in
	// the same ledger before the main model's split is computed, and the planner
	// returns the GPU the reviewer should occupy. The reservation lives on the
	// request so every placement.Compute path — first plan and every re-plan —
	// keeps the reviewer's VRAM accounted. A self-classify answer the user
	// already gave for this scope applies first, so no reviewer is seated.
	applyRememberedClaudeSelfClassify(req, cfg.CacheDir, model, caps, stderr)
	req.ReviewerReservation = claudeReviewerReservation(req, caps, cfg.CacheDir)

	// A dense model that cannot fit on GPU even at reduced context asks before
	// it goes to system RAM; without a terminal it goes there silently. The hook
	// rides the request so every Compute path — first plan and every re-plan —
	// asks the same question.
	req.DenseOffloadPrompt = confirmDenseCPUOffloadWith(cfg.AssumeYes, in.Answers.input(), stderr, in.Answers.Terminal)
	// The plan for one request: placement (the saved verified config when this
	// scope has one), then a prior calibration decision for that exact scope,
	// which already measured the fastest placement. The first plan and every
	// re-plan below use it.
	planOptions := dryRunPlacementOptions
	if in.Policy.Launch {
		planOptions = placementOptionsFromRequestCaps
	}
	computeStrategy := func(candidate *launchRequest) (*placement.Strategy, error) {
		next, computeErr := placement.Compute(caps, model, planOptions(candidate, model, be, cfg.CacheDir, caps))
		if computeErr != nil {
			return nil, computeErr
		}
		return applyCalibrationDecision(candidate, cfg, model, be, caps, next), nil
	}
	strategy, err := computeStrategy(req)
	if err != nil {
		strategy, err = planAfterPlacementFailure(req, cfg, model, be, caps, err, in, stderr, computeStrategy)
	}
	if err != nil {
		return nil, planPlacementError("Error computing placement", req, err, fromInventory)
	}
	// A cache hold's credit was all of its locked bytes; cut it to this plan's
	// host-resident weights before anything else reads caps.
	strategy, err = trimCacheHoldCredit(req.cacheHold, caps, model, strategy, func() (*placement.Strategy, error) { return computeStrategy(req) },
		func(line string) { note(planNote{Stream: planStderr, Text: line + "\n"}) })
	if err != nil {
		return nil, planPlacementError("Error computing placement", req, err, fromInventory)
	}
	// Proactive reviewer-drop gate: a dense model that fits fully on GPU with
	// no room for a separate Auto reviewer may do without one. This runs only on
	// the FIRST successful plan; happened-before any reactive retry path, and
	// never on a plan that only fits because the reviewer was already dropped.
	strategy = proactivelyDropReviewerForVRAMModel(req, caps, model, strategy, computeStrategy, in.Answers.input(), stderr, in.Answers.Terminal, cfg.CacheDir)
	// With --claude-resume, re-plan so the resumed session fits. The session's
	// size is read from this machine's session records and Claude Code
	// transcripts even for an inventory plan: the session lives where the user
	// launches, and the inventory describes hardware, not conversations.
	strategy, unread := resumeContextPlan(req, cfg.CacheDir, model, strategy, computeStrategy, stdout, stderr)
	if unread && !in.Policy.Launch {
		note(planNote{Stream: planStderr, Text: fmt.Sprintf("[dry-run] could not read the size of Claude session %s on this machine; a launch plans the same context without it, and stops with an error after the server starts if no resumable record of the session exists here\n", req.ClaudeResume)})
	}
	refused := confirmRequiredMMap(req, strategy, in.Answers.input(), stderr, in.Answers.Terminal)
	if errors.Is(refused, errMMapDeclined) {
		fmt.Fprintln(stderr, "[placement] mmap declined; recomputing a fully resident placement")
		strategy, err = computeStrategy(req)
		if err != nil {
			strategy, err = tryResidentWithoutClaudeReviewer(req, err, in.Answers.input(), stderr, in.Answers.Terminal, computeStrategy)
		}
		if err != nil {
			return nil, planPlacementError("Error computing resident placement", req, err, fromInventory)
		}
		refused = nil
	}
	if refused == nil {
		// Saves only an answer given at the terminal, so never in a dry run.
		rememberClaudeSelfClassify(req, cfg.CacheDir, model, caps, stderr)
		containHost := in.ContainHost
		if containHost == nil {
			containHost = validateHostMemoryContainment
		}
		strategy, refused = containHostMemory(req, caps, strategy, computeStrategy, containHost)
	}
	if refused == nil {
		claudeCodeSlotAdjust(strategy, model, req.ClaudeCode, req.ParallelSet, req.BatchSizeSet, req.UBatchSizeSet)
	}
	if !in.Policy.Launch {
		strategy = explainServingOptimization(req, cfg, model, be, caps, strategy, in.Policy.FullFrontier)
	}

	if os.Getenv("GGRUN_TRACE_PLACEMENT") != "" {
		printVRAMLedgerFor(strategy, planDeviceLabeler(req, be))
		note(planNote{Stream: planStdout, Text: fmt.Sprintf("[trace] NCPUMoE=%d OT=%s\n", strategy.NCPUMoE, strategy.OTString)})
	}
	plan := &launchPlan{Req: req, Config: cfg, Caps: caps, Model: model, Backend: be, Strategy: strategy, OwnServerHeldMB: ownServerHeldMB}
	if refused != nil {
		plan.Refusal = &planError{Code: 1, Message: fmt.Sprintf("Error: %v", refused), Err: refused}
		if !in.Policy.Launch && !fromInventory {
			plan.Refusal.Message += dryRunMemoryWaitNote(refused)
		}
		return plan, nil
	}
	// On this host the memory oracle prices the argv and decides, as in a launch
	// (dryRunPreflight); the estimate refuses only where it cannot run.
	if in.Policy.FitRefusal && fromInventory {
		if plan.Refusal = planFitRefusal(strategy); plan.Refusal != nil {
			return plan, nil
		}
	}

	plan.ServerArgv = buildLaunchServerArgs(req, cfg, be, caps, model, strategy)
	if mixErr := mixedSplitError(req); mixErr != nil {
		return nil, &planError{Code: 1, Message: fmt.Sprintf("Error: %v", mixErr), Err: mixErr}
	}
	if in.Policy.Launch {
		if err := settleLaunchArgv(plan, cfg, in.RepairArgv); err != nil {
			return nil, &planError{Code: 1, Message: fmt.Sprintf("Error: %v", err), Err: err}
		}
		return plan, nil
	}
	// The launch's gated admission refuses some argvs before its memory
	// oracle runs (preflightPlacement); the dry run refuses the same ones.
	// It reads this host's PCI inventory, so never for an inventory plan.
	// The launch decides on its runtime view of the cards (the --gpus
	// subset); so does this check.
	runtimeCaps, _ := runtimeGPUCapabilities(caps, req)
	if !fromInventory && nonCUDAAdmissionApplies(be, runtimeCaps, in.HostDisplays) {
		fitTool := in.FitTool
		if fitTool == nil {
			fitTool = findFitParamsBin
		}
		if gateErr := gatedAdmissionArgvRefusal(req, be, fitTool(be.Path, model.ModelArch), plan.ServerArgv, os.Environ()); gateErr != nil {
			return nil, &planError{Code: 1, Message: fmt.Sprintf("Error: a launch would refuse this plan before loading: memory preflight failed closed: %v", gateErr), Err: gateErr}
		}
	}
	if key, value := gpuVisibilityEnv(req, backendDialect(be)); key != "" {
		plan.EnvPrefix = key + "=" + value
		plan.EnvUnset = gpuVisibilityUnset(req, key)
	}
	pciOrdered := req.vulkanVisible != "" // by proveDefaultVulkan
	if !fromInventory && in.Mixed.VulkanInfo != nil && vulkanPCIOrderApplies(req, be, caps) {
		if key, value, pciNote, pciErr := vulkanOrderByPCI(req, be, caps, in.Mixed); pciErr == nil {
			plan.EnvPrefix, pciOrdered = key+"="+value, true
			note(planNote{Stream: planStderr, Text: "[dry-run] " + pciNote + "\n"})
		} else {
			note(planNote{Stream: planStderr, Text: fmt.Sprintf("[dry-run] the --gpus cards could not be found among the Vulkan devices by PCI address (%v); matching them by name and memory\n", pciErr)})
		}
	}
	// An AMD selection's Vulkan order was checked when it was listed.
	if !pciOrdered && req.vendorSelection == nil && vulkanDeviceOrderApplies(be, caps) {
		var listed []listedDevice
		var vkErr error
		if fromInventory {
			// No backend runs: the inventory's order stands for the backend's.
			listed = inventoryVulkanListing(caps)
			note(planNote{Stream: planStderr, Text: "[dry-run] Vulkan device order taken from the inventory; not checked against the backend's own listing\n"})
		} else {
			listed, vkErr = in.ListVulkan(be.Path)
		}
		key, value := "", ""
		if vkErr == nil {
			// Never for an inventory plan: it reads nothing from this host.
			if !fromInventory && in.ListVulkanUnder != nil && vulkanRestrictionApplies(be, caps, in.HostDisplays) {
				var restrictNote string
				key, value, restrictNote, vkErr = restrictedVulkanDeviceOrder(req, be, caps, listed, func(visible string) (string, error) {
					return in.ListVulkanUnder(be.Path, visible)
				})
				if restrictNote != "" {
					note(planNote{Stream: planStderr, Text: "[dry-run] " + restrictNote + "\n"})
				}
			} else {
				key, value, vkErr = vulkanDeviceOrder(req, be, caps, listed)
			}
		}
		if vkErr != nil {
			note(planNote{Stream: planStderr, Text: fmt.Sprintf("[dry-run] warning: could not align Vulkan device order with detected GPUs: %v\n", vkErr)})
		} else if key != "" {
			plan.EnvPrefix = key + "=" + value
		}
	}
	// The log and the parser are this host's; an inventory plan is about
	// another machine's cards.
	if !fromInventory && (req.ClaudeCode || in.RepairArgv != nil) {
		if err := plan.settleDryRunArgv(in.RepairArgv); err != nil {
			plan.discardScratch()
			return nil, &planError{Code: 1, Message: fmt.Sprintf("Error: %v", err), Err: err}
		}
	}
	plan.describeProcess()
	return plan, nil
}

// settleLaunchArgv is what a launch does with its first argv before it starts
// anything: it looks for a runtime OOM in the previous log of this exact launch
// and re-plans around it, and it has the backend's own parser check the flags
// ggrun generated. A ggrun-generated dialect mismatch must be a cheap, explicit
// pre-launch error, never a reviewer load followed by a giant backend help dump
// from the contained memory probe. What it learns is filed in records' cache.
func settleLaunchArgv(plan *launchPlan, records *config.Config, repair argvRepair) error {
	req, model, be, caps := plan.Req, plan.Model, plan.Backend, plan.Caps
	if req.ClaudeCode {
		// Recovery must use the exact final launch identity: the first argv
		// names the previous scoped log; rebuild it only when a recovered OOM
		// changed the placement.
		strategy, err := recoverPreviousClaudeRuntimeOOM(req, records, model, plan.Strategy, be, caps, plan.ServerArgv)
		if err != nil {
			return err
		}
		if strategy != plan.Strategy {
			plan.Strategy, plan.ServerArgv = strategy, buildLaunchServerArgs(req, records, be, caps, model, strategy)
		}
	}
	if repair == nil {
		return nil
	}
	strategy, args, err := repair(req, records, model, be, caps, plan.Strategy, plan.ServerArgv)
	if err != nil {
		return err
	}
	plan.Strategy, plan.ServerArgv = strategy, args
	return nil
}

// settleDryRunArgv is settleLaunchArgv on the private copy of the evidence and
// under the launch's device variables.
func (p *launchPlan) settleDryRunArgv(repair argvRepair) error {
	records, err := p.scratchRecords()
	if err != nil {
		return nil // dryRunPreflight says what was skipped
	}
	defer setPlanEnvironment(p.EnvPrefix, p.EnvUnset)()
	planned := p.Strategy
	if err := settleLaunchArgv(p, records, repair); err != nil {
		return err
	}
	p.adopt(planned, p.Strategy, p.ServerArgv)
	return nil
}

// adopt makes a re-planned strategy and argv the dry run's plan: explained like
// the first one when the strategy changed.
func (p *launchPlan) adopt(planned, strategy *placement.Strategy, args []string) {
	if strategy != planned {
		strategy = explainServingOptimization(p.Req, p.scratch, p.Model, p.Backend, p.Caps, strategy, true)
	}
	p.Strategy, p.ServerArgv = strategy, args
}

// describeProcess fills in what the dry run shows beside the argv.
func (p *launchPlan) describeProcess() {
	req, be := p.Req, p.Backend
	p.Environment, p.MemoryHighMB, p.MemoryMaxMB = planBackendProcess(req, p.Caps, be, p.ServerArgv, p.EnvPrefix)
	if req.MixedVendorVulkan {
		// The mode shows what of this environment steers the server and the
		// fit tool; without it the dry run is today's.
		own := launchOwnEnvKeys(req, be)
		if key, _, ok := strings.Cut(p.EnvPrefix, "="); ok {
			own[key] = true
		}
		for key := range p.Environment {
			own[key] = true
		}
		p.InheritedEnv = inheritedServerEnv(os.Environ(), p.ServerArgv, own)
	}
	// The name a crash log would be filed under. Exposed because it is a
	// hash: when recovery silently fails to find a previous OOM, the only
	// way to see why is to compare this between two runs.
	p.LaunchScope = claudeLaunchLogScope(req, p.Model, be, p.ServerArgv)
}

// planAfterPlacementFailure is the ladder below a first plan that failed:
//
//  1. ask to drop only the separate reviewer, where that makes the plan fit;
//  2. the Layer-1 deterministic re-plan before any Layer-2 escalation: the
//     first Compute may have consumed a poisoned .place cache, so recompute
//     with the cache bypassed. Compute already walks UBatchFitLadder
//     internally, so clearing the cache is the re-plan's only knob;
//  3. in.Escalate, the launch's Layer-2/Layer-3 boundary. It escalates only a
//     genuinely novel failure (or a classified class that recurred after the
//     deterministic budget), and only after the user consents. Every
//     declined/absent path returns the ORIGINAL re-plan error, which is what a
//     dry run (no Escalate, it starts no helper) ends with.
func planAfterPlacementFailure(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities, cause error,
	in planInputs, stderr io.Writer, compute func(*launchRequest) (*placement.Strategy, error),
) (*placement.Strategy, error) {
	strategy, err := tryResidentWithoutClaudeReviewer(req, cause, in.Answers.input(), stderr, in.Answers.Terminal, compute)
	if err == nil {
		return strategy, nil
	}
	firstCode := classifyAdvisorFailure(err)
	strategy, err = deterministicReplanOnPlacementFailure(req, model, be, cfg, caps, nil)
	if err == nil || in.Escalate == nil {
		return strategy, err
	}
	return in.Escalate(req, cfg, model, be, caps, firstCode, err, compute)
}

// planPlacementError ends a plan at a placement failure. The running-server
// hint scans this host's processes, which say nothing about an inventory's
// machine.
func planPlacementError(prefix string, req *launchRequest, err error, fromInventory bool) *planError {
	msg := prefix + ": " + err.Error()
	if !fromInventory {
		msg = placementFailureReport(prefix, req, err)
	}
	return &planError{Code: 1, Message: msg, Err: err}
}

// dryRunPlacementOptions are the launch's options (placementOptionsFromRequestCaps)
// without its console lines: a launch says when its scope has no verified
// config and compares an explicit context with the one that fits. The scope key
// is the launch's, memoized on req like the launch's, so a saved config the
// launch would replay is replayed here.
func dryRunPlacementOptions(req *launchRequest, model *placement.ModelProfile, be *backendInfo, cacheDir string, caps *detect.Capabilities) placement.Options {
	opts := placementOptionsFromRequest(req, model, be, cacheDir)
	attachVerifiedScopeKey(&opts, req, model, be, caps)
	if _, err := os.Stat(placement.VerifiedConfigPath(cacheDir, opts.VerifiedConfigScopeKey)); os.IsNotExist(err) {
		opts.VerifiedConfigScopeKey = ""
	}
	return opts
}

// requestedGPUsPlanError is validateRequestedGPUs as a planError, with the text
// and exit status cmdLaunch gives the same input: "Error: <message>", exit 1.
func requestedGPUsPlanError(caps *detect.Capabilities, req *launchRequest) *planError {
	if err := validateRequestedGPUs(caps, req); err != nil {
		return &planError{Code: 1, Message: fmt.Sprintf("Error: %v", err), Err: err}
	}
	return nil
}

// launchPlan is planLaunch's result.
type launchPlan struct {
	Req      *launchRequest // the request as planning adjusted it (same pointer as the input)
	Config   *config.Config // the loaded config; the summary prints learned reserves from its cache
	Caps     *detect.Capabilities
	Model    *placement.ModelProfile
	Backend  *backendInfo
	Strategy *placement.Strategy
	// Refusal is a plan the launch would not start: the mmap consent it does
	// not have, host-memory containment, or the dry run's fit refusal. When set, the plan stops at the
	// strategy: no argv, environment, memory limits or scope is computed.
	Refusal      *planError
	ServerArgv   []string
	EnvPrefix    string            // the GPU visibility or Vulkan order assignment the summary shows
	EnvUnset     []string          // variables the launch unsets beside EnvPrefix (an AMD selection on HIP)
	Environment  map[string]string // planBackendProcess, the plan JSON's "environment"
	MemoryHighMB int               // planBackendProcess, the plan JSON's "memory_high_mb"
	MemoryMaxMB  int               // planBackendProcess, the plan JSON's "memory_max_mb"
	LaunchScope  string            // claudeLaunchLogScope, the plan JSON's "launch_scope"
	// InheritedEnv are the parent's LLAMA_* / GGML_* variables that reach the
	// server and the fit tool unchanged (inheritedServerEnv).
	InheritedEnv []string
	// OwnServerHeldMB is the VRAM per card (PCI address) of our own running
	// server that the plan counts as free (planAroundOwnMixedServer); nil
	// when it counted none.
	OwnServerHeldMB map[string]int
	// scratch is the dry run's private copy of the saved evidence, in scratchDir.
	scratch    *config.Config
	scratchDir string
	scratchErr error // why there is no copy
}

// planBackendProcess is the environment and memory scope a launch starts the
// backend with for serverArgs. The limits and the environment overrides come
// from the call startLaunchProcess makes, backendStartOptions(req, caps, be,
// hostExpertPinningEnv(be, serverArgs), serverArgs), so they are the values the
// backend's scope gets: MemoryMax raised to the host reclaim ceiling for
// mmap-backed experts and banded for lazy sparse lookup. The overrides (today
// GGML_CUDA_NO_PINNED=1 for ik with CPU experts) are laid over
// launchPlanEnvironment last, because the launch applies them after
// server.ChildEnv (server.OverrideEnv, or /usr/bin/env inside the scope). They
// are values the plan derives; nothing beyond launchPlanEnvironment's
// allow-list is read from this process's environment.
func planBackendProcess(req *launchRequest, caps *detect.Capabilities, be *backendInfo, serverArgs []string, envPrefix string) (env map[string]string, memoryHighMB, memoryMaxMB int) {
	start := backendStartOptions(req, caps, be, hostExpertPinningEnv(be, serverArgs), serverArgs)
	env = launchPlanEnvironment(serverArgs, envPrefix, be.Path)
	for _, item := range start.EnvOverrides {
		if key, value, ok := strings.Cut(item, "="); ok && key != "" {
			env[key] = value
		}
	}
	return env, start.MemoryHighMB, start.MemoryMaxMB
}

// useInventoryReadings points the live readers planning consults at inv for
// the rest of an inventory plan and returns the function that puts the
// previous readers back; planLaunch defers it, so every return and a panic
// restore them. The readers are package variables (test seams) read by
// runtimeGPUCapabilitiesForLaunch, bindFitToGuard, claudeReviewerReservation
// and resolveClaudeCompanionProfile, which the launch shares; swapping them here keeps
// those bodies and the launch untouched. Not safe beside goroutines that call
// the readers concurrently: planning starts none that outlive it, and nothing
// plans concurrently with a dry run in one process.
//
//   - used VRAM: the inventory's own vram_used_mb, so the live floor adds
//     nothing to what the inventory already charges;
//   - driver free VRAM: total - used of the inventory card, what a driver on
//     that machine would report (ggrun's own vram_reserved_mb is withheld by
//     the planner, not by the driver);
//   - resident reviewer: none; an inventory cannot describe running processes;
//   - Nano reviewer GPU check (--claude-reviewer nanbeige; it runs the reviewer
//     backend with --list-devices and needs a CUDA device there): capable only
//     when an inventory GPU's name says NVIDIA. detect.GPU carries no vendor,
//     and ComputeCap holds the Vulkan API version on Vulkan inventories, so the
//     name is the only marker; a card it cannot identify counts as not
//     capable, which keeps the Qwen reviewer a non-CUDA machine could run.
func useInventoryReadings(inv *detect.Capabilities, req *launchRequest) (restore func()) {
	savedUsed, savedFree, savedResident, savedNano := runtimeVRAMUsedMB, fitDriverFreeVRAM, residentReviewerVRAM, claudeNanoGPUCapable
	byIndex := map[int]detect.GPU{}
	if inv != nil {
		for _, g := range inv.GPUs {
			byIndex[g.Index] = g
		}
	}
	runtimeVRAMUsedMB = func(physical int) int { return byIndex[physical].VRAMUsedMB }
	fitDriverFreeVRAM = func(runtime *detect.Capabilities) map[int]int {
		if runtime == nil || len(runtime.GPUs) == 0 {
			return nil
		}
		_, visibleToPhysical := runtimeGPUCapabilities(inv, req)
		free := map[int]int{}
		for _, g := range runtime.GPUs {
			if card, ok := byIndex[physicalGPUIndex(g.Index, visibleToPhysical)]; ok {
				free[g.Index] = max(card.VRAMTotalMB-card.VRAMUsedMB, 0)
			}
		}
		return free
	}
	residentReviewerVRAM = func(string) int { return 0 }
	claudeNanoGPUCapable = func(string) bool {
		if inv == nil {
			return false
		}
		for _, g := range inv.GPUs {
			if strings.Contains(strings.ToLower(g.Name), "nvidia") {
				return true
			}
		}
		return false
	}
	return func() {
		runtimeVRAMUsedMB, fitDriverFreeVRAM, residentReviewerVRAM, claudeNanoGPUCapable = savedUsed, savedFree, savedResident, savedNano
	}
}

// inventoryVulkanListing is the device listing an inventory plan uses in place
// of the backend's: the inventory's GPUs in their own order.
func inventoryVulkanListing(inv *detect.Capabilities) []listedDevice {
	listed := make([]listedDevice, len(inv.GPUs))
	for i, g := range inv.GPUs {
		listed[i] = listedDevice{Index: i, Name: g.Name, TotalMB: g.VRAMTotalMB}
	}
	return listed
}

// planPolicy holds what the dry run does that a launch does not (D1, D31, D32
// of the W11 design), and Launch for the reverse.
type planPolicy struct {
	Launch       bool // a real launch: its console lines, and no summary, environment or scope for show
	Inventory    bool // read --inventory in place of the detected hardware and the live readings
	FullFrontier bool // explainServingOptimization's fullFrontier
	FitRefusal   bool // refuse a plan whose own ledger says GPU KV does not fit
}

var dryRunPlanPolicy = planPolicy{Inventory: true, FullFrontier: true, FitRefusal: true}

// planAnswers is who answers planLaunch's questions: a terminal, or nobody (the
// zero value), which gives every question the answer of a launch without a
// terminal.
type planAnswers struct {
	In       io.Reader
	Terminal bool
}

func (a planAnswers) input() io.Reader {
	if a.In == nil {
		return strings.NewReader("")
	}
	return a.In
}

// planInputs are planLaunch's readers and its note sink. dryRunPlanInputs
// gives the production ones; the golden tests inject fakes for hardware,
// model, backend and the Vulkan listing. With an inventory, Detect and
// ListVulkan are not called.
type planInputs struct {
	Policy         planPolicy
	Answers        planAnswers // the dry run leaves it empty: no terminal
	Detect         func() (*detect.Capabilities, error)
	Inventory      func(path string) (*detect.Capabilities, error)
	Model          func(path string) (*placement.ModelProfile, error)
	ResolveBackend func(req *launchRequest, model *placement.ModelProfile, caps *detect.Capabilities) *backendInfo
	// Config loads the config; nil is config.Load. Staged is the model path a
	// launch already staged (stageLookupTables).
	Config func() (*config.Config, error)
	Staged string
	// Prepare is what a launch does to this process and host once the backend
	// and the cards are known (prepareLaunchDevices); nil in a dry run.
	Prepare func(model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities) error
	// ContainHost is the host-memory containment gate. A launch waits for
	// memory that is still being released; nil checks once.
	ContainHost func(req *launchRequest, caps *detect.Capabilities, strategy *placement.Strategy) error
	// RepairArgv is the backend's parser check (validateAndRepairBackendArgs);
	// nil skips it.
	RepairArgv argvRepair
	// Escalate is the support-advisor step after a placement failure
	// (escalatePlacementFailure); nil in a dry run.
	Escalate   func(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities, firstCode string, replanErr error, compute func(*launchRequest) (*placement.Strategy, error)) (*placement.Strategy, error)
	ListVulkan func(path string) ([]listedDevice, error)
	// HostDisplays and ListVulkanUnder serve the Vulkan restriction
	// (vulkanRestrictionApplies): this host's PCI display inventory and a
	// listing's output under a given GGML_VK_VISIBLE_DEVICES. Nil leaves
	// today's order.
	HostDisplays func() []detect.PCIDisplay
	// Cards are the reads of the default card selection (selectDefaultGPUs).
	Cards detect.CardReaders
	// FitTool finds the backend's memory-oracle tool for the gated
	// admission check (findFitParamsBin); nil uses findFitParamsBin.
	FitTool         func(serverPath, modelArch string) string
	ListVulkanUnder func(path, visible string) (string, error)
	ListVulkanFresh func(path, visible string) (string, error)
	// ListUnderEnv is a listing under exactly the given environment: the HIP
	// listing of an AMD selection (applyVendorSelection).
	ListUnderEnv func(path string, env []string) (string, error)
	// Mixed are the mixed-vendor selection's reads (mixed_select.go); also
	// the PCI selection of numeric --gpus on Vulkan (vulkan_pci_order.go).
	Mixed mixedListers
	// ListDevices is the backend's default device listing, for
	// refineVulkanDialect; nil skips that step.
	ListDevices func(path string) (string, error)
	// AMDHost builds the checks of the launch's AMD cards from the config; nil
	// skips them. Only cmdDryRun sets it: a launch runs them in
	// installAMDGuard, so dryRunPlanInputs leaves it nil.
	AMDHost func(*config.Config) amdHostChecks
	// MixedHost builds the mixed-vendor host checks from the config; the dry
	// run shows their result. nil skips them.
	MixedHost func(*config.Config) mixedHostChecks
	// ProcStartTime tells whether a recorded own server still runs
	// (planAroundOwnMixedServer); nil skips that step.
	ProcStartTime func(pid int) string
	// AMDProfileRoot is the sysfs PCI device root the power profile
	// prediction reads (amd_profile.go); "" predicts nothing.
	AMDProfileRoot string
	// Note receives each note when it happens, so a sink that prints keeps
	// today's order against the lines the called functions print directly.
	Note func(planNote)
}

// argvRepair is validateAndRepairBackendArgs.
type argvRepair func(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities, strategy *placement.Strategy, args []string) (*placement.Strategy, []string, error)

func dryRunPlanInputs(note func(planNote)) planInputs {
	return planInputs{
		Policy:          dryRunPlanPolicy,
		Detect:          detect.Detect,
		Inventory:       loadInventory,
		Model:           parseModel,
		ResolveBackend:  resolveLaunchBackend,
		RepairArgv:      validateAndRepairBackendArgs,
		ListVulkan:      listVulkanDevices,
		HostDisplays:    detect.HostPCIDisplays,
		Cards:           detect.HostCards,
		FitTool:         findFitParamsBin,
		ListVulkanUnder: listVulkanOutputUnder,
		ListUnderEnv:    listDevicesUnderEnv,
		Mixed:           launchMixedListers(),
		ListDevices:     listBackendDevices,
		MixedHost:       mixedHostChecksFromConfig,
		ProcStartTime:   procStartTime,
		AMDProfileRoot:  amdPCIDevicesRoot,
		Note:            note,
	}
}

// launchPlanInputs are a real launch's: what cmdLaunch already read, the
// terminal, the offers, the waits and prepareLaunchDevices, whose result goes
// into mixedBaseline. cmdLaunch hands them to planLaunch as they are, so no
// launch plans or starts without the AMD temperature stop.
func launchPlanInputs(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, staged string, mixedBaseline *map[string]int) planInputs {
	in := dryRunPlanInputs(printPlanNote)
	in.Policy = planPolicy{Launch: true}
	in.Answers = planAnswers{In: os.Stdin, Terminal: stdinIsTerminal()}
	in.Detect = func() (*detect.Capabilities, error) { return detectForLaunch(req, cfg) }
	in.Config = func() (*config.Config, error) { return cfg, nil }
	in.Model = func(string) (*placement.ModelProfile, error) { return model, nil }
	in.Staged = staged
	in.ResolveBackend = func(req *launchRequest, model *placement.ModelProfile, caps *detect.Capabilities) *backendInfo {
		return resolveLaunchBackendWithOffers(req, cfg, model, caps)
	}
	in.Prepare = func(model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities) (err error) {
		*mixedBaseline, err = prepareLaunchDevices(req, cfg, amdHostChecksFromConfig(cfg), model, be, caps)
		return err
	}
	in.ListVulkanFresh = listVulkanOutputUnderFresh
	in.ContainHost = validateHostMemoryContainmentWaiting
	in.Escalate = escalatePlacementFailure
	return in
}

type planStream int

const (
	planStdout planStream = iota
	planStderr
)

// planNote is one piece of console text: Text is exactly what is printed,
// trailing newline included.
type planNote struct {
	Stream planStream
	Text   string
}

// printPlanNote is cmdDryRun's sink.
func printPlanNote(n planNote) {
	if n.Stream == planStdout {
		fmt.Fprint(os.Stdout, n.Text)
		return
	}
	fmt.Fprint(os.Stderr, n.Text)
}

// withStdoutOnStderr runs fn with os.Stdout set to os.Stderr and puts the
// previous os.Stdout back when fn returns or panics. The dry run uses it in
// JSON mode so stdout carries only the plan document. It swaps the Go
// variable, not file descriptor 1: everything that looks up os.Stdout when it
// prints (fmt.Print*, printPlanNote, a child given cmd.Stdout = os.Stdout)
// follows it; a child with no Stdout set gets the null device either way.
// Not safe beside goroutines that use os.Stdout concurrently; planning starts
// none that outlive it.
func withStdoutOnStderr(fn func()) {
	saved := os.Stdout
	os.Stdout = os.Stderr
	defer func() { os.Stdout = saved }()
	fn()
}

// planNoteWriter turns a callee's writes into notes on one stream.
type planNoteWriter struct {
	stream planStream
	note   func(planNote)
}

func (w planNoteWriter) Write(p []byte) (int, error) {
	w.note(planNote{Stream: w.stream, Text: string(p)})
	return len(p), nil
}

// planError ends a dry run: Message is printed on stderr as one line and the
// process exits with Code (2 for input errors, 1 for everything else). Err is
// the cause when there is one; for a placement error it is the raw error
// without placementErrorMessage's running-server hint.
type planError struct {
	Code    int
	Message string
	Err     error
}

func (e *planError) Error() string { return e.Message }

// note is the stderr text cmdDryRun prints for e.
func (e *planError) note() planNote {
	return planNote{Stream: planStderr, Text: e.Message + "\n"}
}

// planFitRefusal is the dry run's refusal of a plan whose per-device ledger
// says KV on a GPU does not fit there: exit 1, the dryRunFitRefusal text on
// stderr. nil when the plan fits.
func planFitRefusal(strategy *placement.Strategy) *planError {
	if refusal := dryRunFitRefusal(strategy); refusal != "" {
		return &planError{Code: 1, Message: refusal}
	}
	return nil
}
