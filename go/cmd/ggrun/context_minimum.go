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
// agent: the plan has less, or it needs host RAM to have it. "" when there is
// nothing to say. It speaks of an automatic context on one slot.
func contextMinimumNote(model *placement.ModelProfile, s *placement.Strategy) string {
	if s == nil || !s.ContextAuto || s.Parallel > 1 {
		return ""
	}
	if minimum := placement.MinimumContext(model); s.ContextSize < minimum {
		limit, saved := "", ""
		if minimum < placement.AgentContextMinimum {
			limit = " (this model's limit)"
		}
		if s.VerifiedConfigReused {
			saved = " This is the saved plan of an earlier launch; --no-cached-config plans anew."
		}
		return fmt.Sprintf("context: %d tokens, below the minimum of %d per agent%s: GPU memory and RAM hold no more for this model with these settings. A smaller quantization or more free memory gives more; --ctx-size sets it by hand.%s",
			s.ContextSize, minimum, limit, saved)
	}
	if s.Fallback == nil || s.ContextFitTier == "gpu-resident" || s.Type == placement.CPUOnly {
		return ""
	}
	instead := "needs less of it"
	switch {
	case s.Fallback.Tier != "gpu-resident":
	case s.Type == placement.MoEOffload:
		instead = "keeps the cache on the GPUs"
	default:
		instead = "stays on the GPUs"
	}
	return fmt.Sprintf("context: %d tokens, the minimum per agent, needs host RAM here, which is slower. --ctx-size %d %s and is faster.",
		s.ContextSize, s.Fallback.ContextSize, instead)
}

// replacedPlanRule names, for a plan with a Fallback, the rule that made it.
func replacedPlanRule(s *placement.Strategy) string {
	if s.ContextAuto {
		return fmt.Sprintf("the minimum context per agent (%d tokens)", s.ContextSize)
	}
	return "the whole cache on the GPUs"
}

// newContextMinimumNote is contextMinimumNote unless this launch gave that line
// already.
func newContextMinimumNote(req *launchRequest, model *placement.ModelProfile, s *placement.Strategy) string {
	note := contextMinimumNote(model, s)
	if note == req.contextNote {
		return ""
	}
	req.contextNote = note
	return note
}

// startWithContextFallback starts a plan. One that took the place of another
// (Strategy.Fallback: the minimum context per agent, the cache of a typed
// context on the GPUs) and does not start gives way to that one, with a fresh
// recovery record and a fresh window: the rule may cost a try, never the launch.
func startWithContextFallback(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, strategy *placement.Strategy, be *backendInfo, caps *detect.Capabilities, serverArgs []string, timeout time.Duration, memoryRecovery *launchMemoryRecovery) (*server.Process, *placement.Strategy, []string, error) {
	if memoryRecovery == nil {
		memoryRecovery = newLaunchMemoryRecovery()
	}
	dry, tag := memoryRecovery.dryRun != nil, "[launch]"
	if dry {
		tag = "[dry-run]"
	}
	start := func(s *placement.Strategy, args []string) (*server.Process, *placement.Strategy, []string, error) {
		p, served, servedArgs, err := startLaunchWithCUDAOOMRecoveryStateMode(req, cfg, model, s, be, caps, args, timeout, memoryRecovery, false, false)
		if err == nil {
			if note := newContextMinimumNote(req, model, served); note != "" {
				fmt.Fprintf(os.Stderr, "%s %s\n", tag, note)
			}
		}
		return p, served, servedArgs, err
	}
	if req == nil || strategy == nil || strategy.Fallback == nil {
		if req != nil {
			// Recovery must not apply the rule to a plan with nothing to fall back to.
			req.contextFallback = true
		}
		return start(strategy, serverArgs)
	}
	var baseline *detect.Capabilities
	if !dry {
		baseline = captureLaunchResourceBaseline(req, caps)
	}
	p, last, lastArgs, err := start(strategy, serverArgs)
	if err == nil || !contextFallbackApplies(err) {
		return p, last, lastArgs, err
	}
	if releaseErr := releaseReplacedPlan(p, baseline, failedStartReleaseWait); releaseErr != nil {
		return p, last, lastArgs, fmt.Errorf("%w (after %w)", releaseErr, err)
	}
	fmt.Fprintf(os.Stderr, "%s the plan with %s does not start: %v; planning without it\n", tag, replacedPlanRule(strategy), err)
	next, nextArgs, planErr := planContextFallback(req, cfg, model, be, caps, dry)
	if planErr != nil {
		return nil, last, lastArgs, fmt.Errorf("%w (after %w)", planErr, err)
	}
	*memoryRecovery = *newLaunchMemoryRecovery()
	if dry {
		memoryRecovery.dryRun = &dryRunAdmission{}
	} else {
		fmt.Println(replannedPlacementLine(nextArgs))
		fmt.Printf("%s %s\n", tag, displayCommand(nextArgs))
	}
	return start(next, nextArgs)
}

// releaseReplacedPlan stops a plan with a Fallback that failed and waits for the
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
// A canceled start, a temperature stop, cards in another order and a model file
// the backend cannot read are not.
func contextFallbackApplies(err error) bool {
	var order *deviceOrderMismatchError
	var format *backendModelFormatError
	return !errors.Is(err, server.ErrStartCanceled) && !errors.As(err, &order) && !errors.As(err, &format) && amdStopReason() == ""
}

// planContextFallback plans the launch as Strategy.Fallback names it, with the
// steps planLaunch takes after placement.
func planContextFallback(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities, dry bool) (*placement.Strategy, []string, error) {
	req.contextFallback = true
	compute := func(candidate *launchRequest) (*placement.Strategy, error) {
		next, err := placement.Compute(caps, model, startBoundaryReplanOptions(placementOptionsFromRequest(candidate, model, be, cfg.CacheDir)))
		if err != nil {
			return nil, err
		}
		return applyCalibrationDecision(candidate, cfg, model, be, caps, next), nil
	}
	contain := validateHostMemoryContainmentWaiting
	if dry {
		contain = validateHostMemoryContainment
	}
	next, err := compute(req)
	if err != nil {
		return nil, nil, err
	}
	next, _ = resumeContextPlan(req, cfg.CacheDir, model, next, compute, os.Stdout, os.Stderr)
	if next, err = containHostMemory(req, caps, next, compute, contain); err != nil {
		return nil, nil, err
	}
	claudeCodeSlotAdjust(next, model, req.ClaudeCode, req.ParallelSet, req.BatchSizeSet, req.UBatchSizeSet)
	args := buildLaunchServerArgs(req, cfg, be, caps, model, next)
	return next, args, validateBackendLaunchArgs(be, args)
}

// relaunchAfterFailedVerification starts the launch once more after a plan that
// loaded and then failed its first requests. What the failure taught comes first
// (relaunchAfterVerificationOOM). When that has nothing to offer, a plan with a
// Fallback gives way to it. It returns only when the launch ends here.
func relaunchAfterFailedVerification(req *launchRequest, learned bool, strategy *placement.Strategy, process *server.Process, baseline *detect.Capabilities, cleanup func()) {
	if strategy == nil || strategy.Fallback == nil || req.contextFallback || learned && os.Getenv(verifyOOMReplanEnv) == "" {
		relaunchAfterVerificationOOM(req, learned, process, baseline, cleanup)
		return
	}
	if err := releaseReplacedPlan(process, baseline, failedStartReleaseWait); err != nil {
		fmt.Fprintf(os.Stderr, "[launch] not relaunching: %v\n", err)
		return
	}
	fmt.Fprintf(os.Stderr, "[launch] relaunching without %s\n", replacedPlanRule(strategy))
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
