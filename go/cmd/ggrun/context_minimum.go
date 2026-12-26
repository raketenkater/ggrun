package main

import (
	"errors"
	"fmt"
	"os"
	"time"

	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
	"github.com/raketenkater/ggrun/pkg/server"
)

// contextFallbackEnv marks a launch that starts over without the minimum
// context per agent (relaunchAfterFailedVerification).
const contextFallbackEnv = "GGRUN_CONTEXT_FALLBACK"

// contextMinimumNote is the launch's one line about the minimum context per
// agent (server slot): an automatic context has less, or it needs host RAM to
// have it. "" when there is nothing to say. failed says that a plan with more
// context failed before this one, which then need not be the longest that fits.
// cacheInRAM answers for the start that the line names, with this context
// (placement.CacheInRAM).
func contextMinimumNote(model *placement.ModelProfile, s *placement.Strategy, failed bool, cacheInRAM func(context int) (quality string, ok bool)) string {
	if model == nil || s == nil || !s.ContextAuto {
		return ""
	}
	slots := maxPreflightInt(s.Parallel, 1)
	minimum := placement.MinimumContext(model, s.ContextMinimum)
	context, fewer := fmt.Sprintf("context: %d tokens", s.ContextSize), ""
	if slots > 1 {
		context += fmt.Sprintf(", %d for each of %d slots", s.ContextSize/slots, slots)
		fewer = "fewer slots (--parallel), "
	}
	if s.ContextSize >= slots*minimum {
		if model.IsMoE && s.KVPlacement == "cpu" && s.Fallback != nil && s.Fallback.KVPlacement == "gpu" {
			return fmt.Sprintf("%s, the minimum per agent, with its cache in host RAM, which is slower. --ctx-size %d keeps the cache on the GPUs.",
				context, s.Fallback.ContextSize)
		}
		return ""
	}
	most, full, memory := ", the most that stays on the GPUs", "This computer has no room for more", "memory"
	if !model.IsMoE && (s.Type == placement.SingleGPU || s.Type == placement.MultiGPUDense) {
		if failed {
			most = "; a plan with more on the GPUs failed"
		}
		if quality, ok := cacheInRAM(slots * minimum); ok {
			if quality != "" {
				quality = " --kv-quality " + quality
			}
			return fmt.Sprintf("%s%s. The minimum of %d per agent needs its cache in host RAM, which is slower: --ctx-size %d --kv-placement cpu%s",
				context, most, minimum, slots*minimum, quality)
		}
		full, memory = "The GPUs have no room for more", "GPU memory"
	}
	if failed {
		full = "A plan with more failed"
	}
	return fmt.Sprintf("%s, below the minimum of %d per agent. %s with these settings; %sa smaller quantization or more free %s gives more.",
		context, minimum, full, fewer, memory)
}

// automaticSlots reports a number of slots that ggrun chose itself. It goes down
// before the context of one slot goes below the minimum per agent.
func automaticSlots(req *launchRequest) bool {
	return req != nil && req.ClaudeCode && !req.ParallelSet
}

// heldContext is the context that recovery does not cut an automatic plan below:
// the minimum per agent on every typed slot or on one automatic slot, or, in a
// plan that has less, what the plan had that it took the place of. Experts leave
// the GPUs and the microbatch shrinks instead. When that is not enough, the
// launch is planned once more without the rules (startWithContextFallback). 0 is
// no such limit.
func heldContext(req *launchRequest, model *placement.ModelProfile, s *placement.Strategy) int {
	if req == nil || req.contextFallback || !s.ContextAuto {
		return 0
	}
	minimum := placement.MinimumContext(model, s.ContextMinimum)
	if !automaticSlots(req) {
		minimum *= maxPreflightInt(s.Parallel, 1)
	}
	if s.ContextSize >= minimum {
		return minimum
	}
	if s.Fallback != nil {
		return s.Fallback.ContextSize
	}
	return 0
}

// contextRule names what a plan gives up when it is planned without the rules
// for the context.
func contextRule(req *launchRequest, s *placement.Strategy) string {
	switch {
	case s.ContextAuto:
		return fmt.Sprintf("%d tokens of context", s.ContextSize)
	case s.Fallback == nil && automaticSlots(req):
		return "longer slots"
	}
	return "the whole cache on the GPUs"
}

// slotsGivenUp reports an automatic number of slots that went down for the
// minimum per agent: the context has room for one more of the length that they
// have without the rules. The plan names no other that it replaced, but its
// recovery may end where that of the other one does not. An SSM layout has one
// slot anyway (claudeHybridSSMSlots), and the card planner counts for itself.
func slotsGivenUp(req *launchRequest, model *placement.ModelProfile, s *placement.Strategy) bool {
	if s == nil || !automaticSlots(req) || req.contextFallback || usesCardSubset(s) ||
		model.HasSSM != 0 && req.ClaudeProfile != claudeProfileParallel {
		return false
	}
	slots := maxPreflightInt(s.Parallel, 1)
	return slots < claudeCodeParallel(req.Parallel, true, req.parallelChosen(), req.ClaudeProfile) && s.ContextSize >= (slots+1)*placement.UsefulContext
}

// newContextMinimumNote is contextMinimumNote unless this launch gave that line
// already.
func newContextMinimumNote(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities, s *placement.Strategy, failed bool) string {
	note := contextMinimumNote(model, s, failed, func(context int) (string, bool) {
		opts := placementOptionsFromRequest(req, model, be, cfg.CacheDir)
		opts.Parallel = s.Parallel
		return placement.CacheInRAM(caps, model, opts, context)
	})
	if note == req.contextNote {
		return ""
	}
	req.contextNote = note
	return note
}

// containContext is containHostMemory for a plan that the rules for the context
// may have changed. When the gate refuses it with its reserve held back too, the
// launch is planned without the rules.
func containContext(req *launchRequest, caps *detect.Capabilities, strategy *placement.Strategy,
	recompute func(*launchRequest) (*placement.Strategy, error),
	validate func(*launchRequest, *detect.Capabilities, *placement.Strategy) error,
) (*placement.Strategy, error) {
	next, err := containHostMemory(req, caps, strategy, recompute, validate)
	if err == nil || req == nil || strategy == nil || recompute == nil || req.contextFallback || strategy.Fallback == nil && !req.contextRuled {
		return next, err
	}
	fmt.Fprintf(os.Stderr, "[placement] %v; re-planning without %s\n", err, contextRule(req, strategy))
	req.contextFallback, req.PlacementHostReserveMB = true, 0
	next, replanErr := recompute(req)
	if replanErr != nil {
		return strategy, fmt.Errorf("%w; re-plan without it failed: %v", err, replanErr)
	}
	return containHostMemory(req, caps, next, recompute, validate)
}

// startWithContextFallback starts a plan. When it does not start, and the rules
// for the context had a part in that (launchRequest.contextRuled), the launch is
// planned once more without them, with a fresh recovery record and a fresh
// window: the rules may cost a try, never the launch.
func startWithContextFallback(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, strategy *placement.Strategy, be *backendInfo, caps *detect.Capabilities, serverArgs []string, timeout time.Duration, memoryRecovery *launchMemoryRecovery) (*server.Process, *placement.Strategy, []string, error) {
	if memoryRecovery == nil {
		memoryRecovery = newLaunchMemoryRecovery()
	}
	dry, tag := memoryRecovery.dryRun != nil, "[launch]"
	if dry {
		tag = "[dry-run]"
	}
	failed := req != nil && req.contextFallback // a plan with the rules, before this start
	start := func(s *placement.Strategy, args []string) (*server.Process, *placement.Strategy, []string, error) {
		p, served, servedArgs, err := startLaunchWithCUDAOOMRecoveryStateMode(req, cfg, model, s, be, caps, args, timeout, memoryRecovery, false, false)
		if err == nil {
			if note := newContextMinimumNote(req, cfg, model, be, caps, served, failed); note != "" {
				fmt.Fprintf(os.Stderr, "%s %s\n", tag, note)
			}
		}
		return p, served, servedArgs, err
	}
	fewerSlots := slotsGivenUp(req, model, strategy)
	if req == nil || strategy == nil || strategy.Fallback == nil && !fewerSlots && !usesCardSubset(strategy) && heldContext(req, model, strategy) == 0 {
		if req != nil {
			// Recovery must not apply the rules to a plan with nothing to fall back
			// to. After a card plan it may end with one of the general planner, which has.
			req.contextFallback = true
		}
		return start(strategy, serverArgs)
	}
	rule := contextRule(req, strategy) // recovery changes the plan in place
	req.contextRuled = strategy.Fallback != nil || fewerSlots
	var baseline *detect.Capabilities
	if !dry {
		baseline = captureLaunchResourceBaseline(req, caps)
	}
	p, last, lastArgs, err := start(strategy, serverArgs)
	// After a plan with experts in RAM the general planner's turn is still to come
	// (afterHostExperts), with the rules.
	if err == nil || !req.contextRuled || hostExpertCardPlan(last) || !contextFallbackApplies(err) {
		return p, last, lastArgs, err
	}
	if releaseErr := releaseReplacedPlan(p, baseline, failedStartReleaseWait); releaseErr != nil {
		return p, last, lastArgs, fmt.Errorf("%w (after %w)", releaseErr, err)
	}
	fmt.Fprintf(os.Stderr, "%s the plan with %s does not start: %v; planning without it\n", tag, rule, err)
	next, nextArgs, planErr := planContextFallback(req, cfg, model, be, caps, memoryRecovery)
	if planErr != nil {
		return nil, last, lastArgs, fmt.Errorf("%w (after %w)", planErr, err)
	}
	*memoryRecovery, failed = *newLaunchMemoryRecovery(), true
	if dry {
		memoryRecovery.dryRun = &dryRunAdmission{}
	} else {
		fmt.Println(replannedPlacementLine(nextArgs))
		fmt.Printf("%s %s\n", tag, displayCommand(nextArgs))
	}
	return start(next, nextArgs)
}

// releaseReplacedPlan stops a failed plan that gives way and waits for the
// cards' memory. RAM is back when the process is gone, and the check of the next
// plan waits for what a driver still holds. Card memory that another program
// took meanwhile never comes back: once the process is gone that does not end
// the launch, the next plan is checked against what is free then.
func releaseReplacedPlan(process *server.Process, baseline *detect.Capabilities, timeout time.Duration) error {
	if baseline != nil {
		cards := *baseline
		cards.RAM.FreeMB = 0
		baseline = &cards
	}
	err := stopFailedLaunchBeforeAdvisor(process, baseline, timeout)
	if err == nil || process != nil && process.IsRunning() {
		return err
	}
	fmt.Fprintf(os.Stderr, "[launch] the failed start has ended, but less GPU memory is free than before it; going on after %s\n", timeout)
	return nil
}

// contextFallbackApplies reports whether a failed start may be about the plan.
// What no other plan helps with is not, nor a memory probe nobody approved.
func contextFallbackApplies(err error) bool {
	var declined *liveProbeDeclinedError
	return !noOtherPlanHelps(err) && !errors.As(err, &declined)
}

// planContextFallback plans the launch without the rules for the context, with
// the steps planLaunch takes after placement.
func planContextFallback(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities, recovery *launchMemoryRecovery) (*placement.Strategy, []string, error) {
	req.contextFallback = true
	model.MeasuredComputeCoefficient = 0 // it was read for the replaced plan, in its cache type
	compute := func(candidate *launchRequest) (*placement.Strategy, error) {
		next, err := placement.Compute(caps, model, startBoundaryReplanOptions(placementOptionsFromRequest(candidate, model, be, cfg.CacheDir)))
		if err != nil {
			return nil, err
		}
		return applyCalibrationDecision(candidate, cfg, model, be, caps, next), nil
	}
	next, err := compute(req)
	if err != nil {
		return nil, nil, err
	}
	next, _ = resumeContextPlan(req, cfg.CacheDir, model, next, compute, os.Stdout, os.Stderr)
	if next, err = containReplan(req, caps, next, compute, recovery); err != nil {
		return nil, nil, err
	}
	claudeCodeSlotAdjust(next, model, req.ClaudeCode, req.ParallelSet, req.BatchSizeSet, req.UBatchSizeSet)
	args := buildLaunchServerArgs(req, cfg, be, caps, model, next)
	return next, args, validateBackendLaunchArgs(be, args)
}

// relaunchAfterFailedVerification starts the launch once more after a plan that
// loaded and then failed its first requests. What the failure taught comes first
// (relaunchAfterVerificationOOM). When that has nothing to offer, a plan with a
// Fallback gives way. It returns only when the launch ends here.
func relaunchAfterFailedVerification(req *launchRequest, learned bool, strategy *placement.Strategy, process *server.Process, baseline *detect.Capabilities, cleanup func()) {
	if strategy == nil || strategy.Fallback == nil || req.contextFallback || learned && os.Getenv(verifyOOMReplanEnv) == "" {
		relaunchAfterVerificationOOM(req, learned, process, baseline, cleanup)
		return
	}
	if err := releaseReplacedPlan(process, baseline, failedStartReleaseWait); err != nil {
		fmt.Fprintf(os.Stderr, "[launch] not relaunching: %v\n", err)
		return
	}
	fmt.Fprintf(os.Stderr, "[launch] relaunching without %s\n", contextRule(req, strategy))
	if cleanup != nil {
		cleanup()
	}
	// The plan it stands for starts with the tries of a new launch.
	_ = os.Unsetenv(verifyOOMReplanEnv)
	_ = os.Unsetenv(learnedReplanEnv)
	if err := verificationOOMRelaunch(req.OriginalArgs, contextFallbackEnv); err != nil {
		by := fmt.Sprintf("--ctx-size %d", strategy.Fallback.ContextSize)
		if !strategy.ContextAuto {
			by = "--kv-quality " + strategy.Fallback.KVType
			if strategy.IsMoE {
				by = "--kv-placement cpu"
			}
		}
		fmt.Fprintf(os.Stderr, "[launch] could not relaunch (%v). Launch again with %s.\n", err, by)
	}
}
