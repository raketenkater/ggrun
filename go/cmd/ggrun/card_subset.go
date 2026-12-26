package main

import (
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"

	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
	"github.com/raketenkater/ggrun/pkg/server"
)

// The launch side of the card-subset planner (placement.CardSubsetOptions): the
// environment switch, the plans this launch saw refused, and the store of
// measured layouts. The planner is on; it leaves every launch that is not an MoE
// on AMD cards alone.
//
//	GGRUN_PLANNER=general         plan such models with the general planner too
//	GGRUN_PLANNER_LAYOUT=layer:3  consider only this split mode and card count

type cardSubsetState struct {
	mode    string
	cards   int
	refused []placement.CardSubsetRefusal
	results []placement.LayoutResult
	loaded  bool
	// off ends the planner for this launch: once the general planner's plan is
	// the one to run, recovery must not switch planners in between.
	off  bool
	note string // the last layout line of this launch's plans
}

// cardSubsetFromEnv reads the switch; nil when the planner is off.
func cardSubsetFromEnv(getenv func(string) string) (*cardSubsetState, error) {
	switch planner := strings.TrimSpace(getenv("GGRUN_PLANNER")); planner {
	case "", "subset":
	case "general":
		return nil, nil
	default:
		return nil, fmt.Errorf("--planner (or GGRUN_PLANNER) %q: use general, or subset (the default)", planner)
	}
	st := &cardSubsetState{}
	if layout := getenv("GGRUN_PLANNER_LAYOUT"); layout != "" {
		var err error
		if st.mode, st.cards, err = placement.ParseCardSubsetLayout(layout); err != nil {
			return nil, fmt.Errorf("--planner-layout (or PLANNER_LAYOUT, GGRUN_PLANNER_LAYOUT): %w", err)
		}
	}
	return st, nil
}

// options is the planner's part of the placement options; nil leaves the plan
// to the general planner.
func (st *cardSubsetState) options(req *launchRequest, cacheDir string) *placement.CardSubsetOptions {
	if st == nil || st.off {
		return nil
	}
	if !st.loaded && cacheDir != "" && !req.NoCachedConfig {
		st.loaded = true
		results, err := placement.LoadLayoutResults(cacheDir)
		if err != nil {
			fmt.Fprintf(os.Stderr, "[planner] saved layout results ignored: %v\n", err)
		}
		st.results = results
	}
	return &placement.CardSubsetOptions{UserPlaced: userPlacedLayers(req), Mode: st.mode, Cards: st.cards, Results: st.results, Refused: st.refused}
}

// settle fixes which planner this launch uses and, with show, prints the plan's
// layout line. A dry run prints only the last one, at its end (planDryRun).
func (st *cardSubsetState) settle(strategy *placement.Strategy, show bool) {
	if st == nil || strategy == nil {
		return
	}
	if note := strategy.LayoutNote; note != "" && note != st.note {
		st.note = note
		if show {
			fmt.Fprintf(os.Stderr, "[planner] %s\n", note)
		}
	}
	st.off = !usesCardSubset(strategy)
}

// withoutPlannedDevices drops the --device list the planner wrote: like the
// split it is a placement decision, not part of the launch a crash log is
// filed under. The general planner names a device only without a split.
func (st *cardSubsetState) withoutPlannedDevices(req *launchRequest, args []string) []string {
	if st == nil || userPlacedLayers(req) || !slices.Contains(args, "--tensor-split") {
		return args
	}
	var out []string
	for i := 0; i < len(args); i++ {
		if args[i] == "--device" {
			i++
			continue
		}
		out = append(out, args[i])
	}
	return out
}

// plannerWithoutEffect is the line for a typed --planner-layout or --planner
// subset on a launch that the card-subset planner does not look at. A saved one
// is meant for every model and stays silent.
func plannerWithoutEffect(req *launchRequest, caps *detect.Capabilities, model *placement.ModelProfile) string {
	opts := placement.Options{CPUMode: req.CPUMode}
	if indices, err := parseGPUIndices(req.GPUsFlag); err == nil {
		opts.GPUs = indices
	}
	if req.cardSubset == nil || placement.CardSubsetConcerns(caps, model, opts) {
		return ""
	}
	for _, flag := range []string{"--planner-layout", "--planner"} {
		if !userExplicitBackendFlag(req, flag) {
			continue
		}
		o, _ := config.OptionByFlag(flag)
		if value := req.config.Option(o.Key); value != config.Auto {
			return fmt.Sprintf("%s %s has no effect here: only MoE models on AMD cards are placed that way", flag, value)
		}
	}
	return ""
}

func usesCardSubset(strategy *placement.Strategy) bool {
	return strategy != nil && len(strategy.Devices) > 0
}

// hostExpertCardPlan reports a card-subset plan that leaves experts in RAM.
func hostExpertCardPlan(strategy *placement.Strategy) bool {
	return usesCardSubset(strategy) && strategy.NCPUMoE > 0
}

// anotherCardSet reports that recovery left the cards, or the kind of card plan,
// it was working on, so its count of re-plans starts over.
func anotherCardSet(next, last *placement.Strategy) bool {
	return len(next.Devices) != len(last.Devices) || usesCardSubset(next) && hostExpertCardPlan(next) != hostExpertCardPlan(last)
}

// passedHostPlans are the plans with experts in RAM that passed their memory
// check in this launch. When the search for a better one ends without one, the
// launch goes back to the best of them and searches no more.
type passedHostPlans struct {
	plans []passedHostPlan
	ended bool // the search
}

type passedHostPlan struct {
	strategy *placement.Strategy
	args     []string
}

// next answers a plan with experts in RAM that passed its check with the one to
// check next, nil to keep it. With search that is a better one planned from the
// buffers the checks just measured: the cold estimate behind a first plan is
// several times too high.
func (p *passedHostPlans) next(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities,
	opts placement.Options, strategy *placement.Strategy, args []string, recovery *launchMemoryRecovery, search bool,
) (*placement.Strategy, []string) {
	if !hostExpertCardPlan(strategy) || strategy.VerifiedConfigReused {
		return nil, nil
	}
	p.plans = append(p.plans, passedHostPlan{strategy, append([]string(nil), args...)})
	if best := p.best(recovery); search && !p.ended && best != nil {
		opts.SkipPlacementCache = true
		if next, err := placement.Compute(caps, model, opts); err == nil && hostExpertCardPlan(next) {
			claudeCodeSlotAdjust(next, model, req.ClaudeCode, req.ParallelSet, req.BatchSizeSet, req.UBatchSizeSet)
			nextArgs := buildLaunchServerArgs(req, cfg, be, caps, model, next)
			if placement.BetterHostExpertPlan(next, best.strategy) && !recovery.isRejected(nextArgs) {
				return next, nextArgs
			}
		}
	}
	return p.back(args, recovery)
}

// best is the best plan that passed and was not rejected since, nil for none.
func (p *passedHostPlans) best(recovery *launchMemoryRecovery) *passedHostPlan {
	var best *passedHostPlan
	for i := range p.plans {
		plan := &p.plans[i]
		if !recovery.isRejected(plan.args) && (best == nil || placement.BetterHostExpertPlan(plan.strategy, best.strategy)) {
			best = plan
		}
	}
	return best
}

// back ends the search and returns the best plan that passed, nil when that is
// the current one or there is none.
func (p *passedHostPlans) back(current []string, recovery *launchMemoryRecovery) (*placement.Strategy, []string) {
	best := p.best(recovery)
	if best == nil || formatCommand(best.args) == formatCommand(current) {
		return nil, nil
	}
	p.ended = true
	fmt.Fprintln(os.Stderr, "[launch] going back to the best placement that passed its memory check")
	return best.strategy, best.args
}

// afterHostExperts is where a launch goes on when its plan with experts in RAM,
// ended, cannot: with the best other one that passed its memory check, else with
// the first plan of the general planner, as if there were no such plans.
func afterHostExperts(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities,
	ended []string, recovery *launchMemoryRecovery,
) (*placement.Strategy, []string, error) {
	recovery.reject(ended)
	if passed, args := recovery.passedHost.back(ended, recovery); passed != nil {
		return passed, args, nil
	}
	req.cardSubset.off, req.PlacementHostReserveMB = true, 0
	model.MeasuredComputeCoefficient = 0 // it was read for these plans; the general planner reads its own
	compute := func(req *launchRequest) (*placement.Strategy, error) {
		return firstStrategy(req, cfg, model, be, caps, recovery.dryRun == nil)
	}
	next, err := compute(req)
	if err != nil {
		next, err = planAfterPlacementFailure(req, cfg, model, be, caps, err, planInputs{}, os.Stderr, compute)
	}
	if err == nil {
		next, err = containReplan(req, caps, next, compute, recovery)
	}
	if err != nil {
		return nil, nil, err
	}
	next.LayoutNote = "layout: no plan with experts in RAM is left, so the general planner runs"
	claudeCodeSlotAdjust(next, model, req.ClaudeCode, req.ParallelSet, req.BatchSizeSet, req.UBatchSizeSet)
	return next, buildLaunchServerArgs(req, cfg, be, caps, model, next), nil
}

// containReplan is the check of a first plan's host memory (planLaunch) for a
// plan made after a failed one. A launch waits for memory that is still being
// returned, a dry run checks once.
func containReplan(req *launchRequest, caps *detect.Capabilities, strategy *placement.Strategy,
	compute func(*launchRequest) (*placement.Strategy, error), recovery *launchMemoryRecovery,
) (*placement.Strategy, error) {
	validate := validateHostMemoryContainmentWaiting
	if recovery != nil && recovery.dryRun != nil {
		validate = validateHostMemoryContainment
	}
	return containContext(req, caps, strategy, compute, validate)
}

// noOtherPlanHelps reports an error that ends a launch whatever it would plan
// next: a safety check stopped or refused the server, the start was canceled, or
// the backend loaded on other devices or cannot read the model file.
func noOtherPlanHelps(err error) bool {
	var refused *server.StartRefused
	var order *deviceOrderMismatchError
	var format *backendModelFormatError
	return amdStopReason() != "" || errors.Is(err, server.ErrStartCanceled) ||
		errors.As(err, &refused) || errors.As(err, &order) || errors.As(err, &format)
}

// cardSubsetAdvice is the last line of a launch that ran out of memory on a
// card-subset plan: what the user can change. Empty for any other plan.
func cardSubsetAdvice(strategy *placement.Strategy) string {
	if !usesCardSubset(strategy) {
		return ""
	}
	cards, more := len(strategy.Devices), ""
	if cards < len(strategy.TensorSplit) {
		more = fmt.Sprintf(" --planner-layout %s:%d,", strategy.SplitMode, cards+1)
	}
	return fmt.Sprintf("\n[planner] the last layout was %s:%d at %d tokens; try a smaller --ctx-size,%s or --planner general",
		strategy.SplitMode, cards, strategy.ContextSize, more)
}

// userPlacedLayers reports a placement the user typed.
func userPlacedLayers(req *launchRequest) bool {
	for _, arg := range req.ExtraArgs {
		flag, _, _ := strings.Cut(arg, "=")
		switch flag {
		case "-ot", "--override-tensor", "-ts", "--tensor-split", "-sm", "--split-mode", "-dev", "--device",
			"-ncmoe", "--n-cpu-moe", "-cmoe", "--cpu-moe", "-ngl", "--n-gpu-layers", "--gpu-layers", "-mg", "--main-gpu",
			"-nkvo", "--no-kv-offload":
			return true
		}
	}
	return false
}

// replanCardSubset answers a refused card-subset plan: less context on the same
// cards, then a larger set, then experts in RAM, more of them after each
// refusal. shortMB is what each card lacked, by its index in the launch's GPUs.
// It never returns an argv this launch refused. The general planner follows a
// plan with all experts on the cards; one with experts in RAM ends with an error
// (afterHostExperts), once one of them has passed also before a plan where typed
// slots share a context.
func replanCardSubset(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities,
	failed *placement.Strategy, failedArgs []string, shortMB map[int]int, recovery *launchMemoryRecovery,
) (*placement.Strategy, []string, error) {
	st := req.cardSubset
	if st == nil {
		return nil, nil, errors.New("the card-subset planner is off")
	}
	if recovery != nil {
		recovery.reject(failedArgs)
	}
	hostExperts := hostExpertCardPlan(failed)
	passed := hostExperts && recovery.passedHost.best(recovery) != nil
	compute := func(req *launchRequest) (*placement.Strategy, error) {
		opts := placementOptionsFromRequest(req, model, be, cfg.CacheDir)
		opts.SkipPlacementCache = true
		return placement.Compute(caps, model, opts)
	}
	for {
		st.refused = append(st.refused, placement.CardSubsetRefusal{Plan: failed, ShortMB: shortMB})
		next, err := compute(req)
		if err == nil {
			next, err = containReplan(req, caps, next, compute, recovery)
		}
		if err != nil {
			return nil, nil, err
		}
		claudeCodeSlotAdjust(next, model, req.ClaudeCode, req.ParallelSet, req.BatchSizeSet, req.UBatchSizeSet)
		args := buildLaunchServerArgs(req, cfg, be, caps, model, next)
		refused := recovery.isRejected(args)
		if !usesCardSubset(next) && (refused || hostExperts) || passed && !hostExpertCardPlan(next) {
			return nil, nil, errors.New("every layout was refused in this launch")
		}
		if !refused {
			st.settle(next, recovery == nil || recovery.dryRun == nil)
			return next, args, nil
		}
		failed, shortMB = next, nil
	}
}

// layoutResultTemplate is the plan's own layout as a results record without
// measurements, for the script that measures it.
func layoutResultTemplate(plan *launchPlan) *placement.LayoutResult {
	runtimeCaps, _ := runtimeGPUCapabilities(plan.Caps, plan.Req)
	if runtimeCaps == nil {
		return nil
	}
	return placement.LayoutResultFor(plan.Model, plan.Strategy, plan.Backend.Identity, runtimeCaps.GPUs)
}

// cmdLayoutResult is the hidden `ggrun layout-result add|list`.
func cmdLayoutResult(args []string) {
	if err := runLayoutResult(loadConfigOrExit().CacheDir, args, os.Stdin, os.Stdout); err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
}

func runLayoutResult(cacheDir string, args []string, stdin io.Reader, stdout io.Writer) error {
	switch {
	case len(args) == 1 && args[0] == "list":
		results, err := placement.LoadLayoutResults(cacheDir)
		if err != nil {
			return err
		}
		for i := range results {
			fmt.Fprintln(stdout, results[i].Summary())
		}
		return nil
	case len(args) == 1 && args[0] == "add", len(args) == 2 && args[0] == "add":
		var record []byte
		var err error
		if len(args) == 1 || args[1] == "-" {
			record, err = io.ReadAll(stdin)
		} else {
			record, err = os.ReadFile(args[1])
		}
		if err != nil {
			return err
		}
		saved, err := placement.AddLayoutResult(cacheDir, record)
		if err != nil {
			return err
		}
		fmt.Fprintln(stdout, "saved: "+saved.Summary())
		return nil
	}
	return errors.New("usage: ggrun layout-result add [record.json | -]\n       ggrun layout-result list")
}
