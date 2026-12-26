package main

import (
	"fmt"
	"os"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
	"github.com/raketenkater/ggrun/pkg/server"
)

// launchMemoryRecovery is the single state machine shared by contained
// preflight and real-startup allocation recovery. The two paths produce
// different evidence, but neither may resurrect an argv that this launch has
// already disproved.
type launchMemoryRecovery struct {
	rejected map[string]struct{}
	// lastProductionArgs/lastProductionLoad are the most recent production
	// start that reached health and how long its load took.
	lastProductionArgs string
	lastProductionLoad time.Duration
	// weightLoads and oracleRuns total every admission in this lifecycle.
	weightLoads int
	oracleRuns  int
	// lastRecoveryMethod is the rung the previous memory recovery took. When it
	// was a planner re-plan and the exact check still refused the result, the
	// planner's estimate for this launch is disproved: plannerDisproved then
	// limits the rest of the lifecycle to deterministic levers.
	lastRecoveryMethod string
	plannerDisproved   bool
	// rejectedContext is the smallest automatic context this launch has proven
	// does not fit. The argv identity ledger cannot carry this: a later
	// recompute from the original automatic request proposes a *different* argv
	// at a context already disproved, so no identity ever matches and the loop
	// climbs back into the rejected range until the re-plan budget expires.
	rejectedContext int
	// acceptedContext is the smallest automatic context an exact preflight has
	// proven fits this launch. The backend-measured re-plan exists to refine
	// placement from measured buffers, never to spend that proof on a larger
	// context: observed twice on GLM-5.3-Flash, it discarded an accepted
	// 555,008-token plan for 562,176 and failed against the same limit that had
	// just rejected 563,200.
	acceptedContext int
	// acceptedUBatch is the smallest ubatch an exact preflight has proven fits.
	// recoverPreflightOOM already refuses to recompute a derated ubatch back up;
	// the measured re-plan did not, so a plan accepted at ubatch 128 came back
	// at 256 and overshot every device at the same context.
	acceptedUBatch int
	// acceptedNCPUMoE is the largest CPU expert-layer count an exact preflight has
	// proven fits. More experts on the CPU means less VRAM, so a recompute that
	// lowers it is undoing proven relief. Observed on Qwen3.8-Flash-Next: the
	// expert derate freed 1,073 MiB and CUDA2 fitted at 10,937/11,909, then the
	// measured re-plan returned to 12,003 and the launch never converged.
	acceptedNCPUMoE int
	// derivedNCPUMoE is the largest CPU expert-layer count any round of this
	// launch has reached, whether or not it fitted. acceptedNCPUMoE only arms
	// after an exact preflight fits, so on a launch where nothing ever fits it
	// stays zero and guards nothing.
	//
	// That is the Qwen3.8-Flash-Next reviewer-seat failure. Every expert-derate
	// raised n-cpu-moe and every context re-plan lowered it, nine rounds for
	// nine: 46, 45, 46, 40, 44, 45, 46, 44, 45. The re-plan recomputes a
	// complete placement at a smaller context and placement.Options carries no
	// residency floor, so the packer is free to put experts back on the GPU.
	// The derate ladder then restarts from a lower rung every time and the
	// replan budget runs out before it can converge.
	derivedNCPUMoE int
	// pricedContext is the lowest context a priced rejection asked for when
	// one-granule steps could not cover its deficit within the whole re-plan
	// budget. Nanbeige4.2 missed by ~950 MiB per round on CUDA1 while each
	// 1,024-token step freed ~95 MiB, so five rounds could never converge.
	pricedContext int
	// outstrippedContext is the smallest automatic context rejected with a deficit
	// that was priced and found larger than a single cut could cover. Those
	// rounds get a bounded descent instead of the one-granule minimum, because
	// the priced lever has correctly bowed out and the ceiling is the only
	// remaining way down.
	//
	// Unknown geometry is deliberately NOT recorded here: knowing nothing and
	// knowing the shortfall exceeds the device's share want opposite responses.
	outstrippedContext int
	// provenStrategy/provenArgs are the plan an exact preflight admitted before
	// a backend-measured re-plan replaced it. When the re-plan's own preflight
	// is refused, the launch returns to this plan instead of derating from the
	// refused one. Observed on a fresh install (ik_llama, Qwen3.8-27B): twice a
	// probe-proven plan was re-planned into a CUDA1 overshoot, and the ladder
	// derated from the overshoot until the start budget refused the launch.
	provenStrategy *placement.Strategy
	provenArgs     []string
	// deviceReplans counts the device-penalty re-plans a compute-bound deficit
	// has taken at the ubatch floor; maxComputeBoundDeviceReplans bounds it.
	deviceReplans int
	passedHost    passedHostPlans
	// loadBaseline is the free memory before the last load.
	loadBaseline *detect.Capabilities
	// dryRun makes the admission stop where the first load would start.
	dryRun *dryRunAdmission
}

// noteMeasuredReplan records the admitted plan a backend-measured re-plan is
// about to replace.
func (r *launchMemoryRecovery) noteMeasuredReplan(proven *placement.Strategy, provenArgs []string) {
	if r == nil || proven == nil {
		return
	}
	r.provenStrategy, r.provenArgs = proven, append([]string(nil), provenArgs...)
	r.lastRecoveryMethod = "measured-replanned"
}

// restoreAfterRefusedReplan returns the admitted plan when the plan just
// refused is the measured re-plan that replaced it. The refused argv is
// rejected for this launch and the planner is disproved, so the restored plan
// is served rather than re-planned again. It applies once per proven plan.
func (r *launchMemoryRecovery) restoreAfterRefusedReplan(refusedArgs []string) (*placement.Strategy, []string, bool) {
	if r == nil || r.provenStrategy == nil || r.lastRecoveryMethod != "measured-replanned" ||
		formatCommand(refusedArgs) == formatCommand(r.provenArgs) || r.isRejected(r.provenArgs) {
		return nil, nil, false
	}
	strategy, args := r.provenStrategy, r.provenArgs
	r.reject(refusedArgs)
	r.plannerDisproved = true
	r.provenStrategy, r.provenArgs, r.lastRecoveryMethod = nil, nil, ""
	return strategy, args, true
}

// observeProductionLoad records the observed cost of a production start that
// reached health. It is what an optional experiment must budget to restore this
// configuration; a prediction from file size is not.
func (r *launchMemoryRecovery) observeProductionLoad(args []string, elapsed time.Duration) {
	if r == nil {
		return
	}
	r.lastProductionArgs = formatCommand(args)
	r.lastProductionLoad = elapsed
}

func (r *launchMemoryRecovery) plannerWasDisproved() bool {
	return r != nil && r.plannerDisproved
}

func (r *launchMemoryRecovery) observeAdmissionWork(work *admissionWork) {
	if r == nil || work == nil {
		return
	}
	r.weightLoads += work.loads
	r.oracleRuns += work.oracleRuns
}

// productionLoadCost returns the observed load time of args, when this launch
// has loaded exactly that configuration.
func (r *launchMemoryRecovery) productionLoadCost(args []string) (time.Duration, bool) {
	if r == nil || r.lastProductionLoad <= 0 || r.lastProductionArgs != formatCommand(args) {
		return 0, false
	}
	return r.lastProductionLoad, true
}

func newLaunchMemoryRecovery() *launchMemoryRecovery {
	return &launchMemoryRecovery{rejected: map[string]struct{}{}}
}

// observeExpertResidency records the residency of a plan this launch actually
// constructed. It ratchets only toward more experts on the CPU, the direction
// that frees VRAM, so the floor is always safe to re-impose.
func (r *launchMemoryRecovery) observeExpertResidency(strategy *placement.Strategy) {
	if r == nil || strategy == nil {
		return
	}
	if strategy.NCPUMoE > r.derivedNCPUMoE {
		r.derivedNCPUMoE = strategy.NCPUMoE
	}
}

// expertResidencyFloor is the CPU expert-layer count a re-plan in this launch
// must not fall below. Zero means nothing has been derated yet, so a re-plan is
// unconstrained.
func (r *launchMemoryRecovery) expertResidencyFloor() int {
	if r == nil {
		return 0
	}
	return r.derivedNCPUMoE
}

func (r *launchMemoryRecovery) reject(args []string) {
	if r == nil {
		return
	}
	if r.rejected == nil {
		r.rejected = map[string]struct{}{}
	}
	r.rejected[launchArgsIdentity(args)] = struct{}{}
}

func (r *launchMemoryRecovery) isRejected(args []string) bool {
	if r == nil {
		return false
	}
	_, rejected := r.rejected[launchArgsIdentity(args)]
	return rejected
}

// rejectContext records an automatic context proven not to fit. An explicit
// context is a user constraint, not a coordinate this launch may move, so only
// automatic contexts are recorded.
//
// reclaimTokens is how far below the rejected context the next proposal has to
// land to have any chance of covering the measured deficit. Without it the
// ceiling sits one granule down, and the search creeps 1,024 tokens at a time:
// GLM-5.3-Flash at --parallel 2 went 870,400 -> 817,152 -> 816,128 against
// deficits of 2,763, 912 and 4,636 MiB and spent its whole budget getting
// nowhere. Pass 0 when the deficit cannot be converted to tokens; absent is
// not zero, so the ceiling then falls back to the one-granule step.
func (r *launchMemoryRecovery) rejectContext(strategy *placement.Strategy, reclaimTokens int) {
	if r == nil || strategy == nil || !strategy.ContextAuto || strategy.ContextSize <= 0 {
		return
	}
	_ = reclaimTokens // retained in the signature for the caller's measurement; see automaticContextCeiling
	if r.rejectedContext == 0 || strategy.ContextSize < r.rejectedContext {
		r.rejectedContext = strategy.ContextSize
	}
}

// notePricedContextStep lets a rejection whose deficit sits on a device holding
// at least an even share of the KV take a priced step when one-granule steps
// could not cover it within the re-plan budget. The step never exceeds the
// fraction the outstripped descent uses: an uncapped deficit-sized step once
// leapt GLM-5.3-Flash from 662,528 to 236,544 tokens. Pass the result of
// majorityDevicePricedTokens; 0 records nothing.
func (r *launchMemoryRecovery) notePricedContextStep(strategy *placement.Strategy, reclaimTokens int) {
	if r == nil || strategy == nil || !strategy.ContextAuto || strategy.ContextSize <= 0 {
		return
	}
	if reclaimTokens > maxPreflightReplans*contextRecoveryGranuleTokens {
		step := reclaimTokens
		if limit := strategy.ContextSize / contextRecoveryStepDivisor; step > limit {
			step = limit
		}
		if candidate := strategy.ContextSize - step; r.pricedContext == 0 || candidate < r.pricedContext {
			r.pricedContext = candidate
		}
	}
}

// rejectContextOutstripped records a rejection whose deficit was priced and found
// larger than one cut can cover. The caller decides this with
// contextDeficitOutstripsDevice, because only it holds the model and argv needed
// to price the deficit.
func (r *launchMemoryRecovery) rejectContextOutstripped(strategy *placement.Strategy) {
	if r == nil || strategy == nil || !strategy.ContextAuto || strategy.ContextSize <= 0 {
		return
	}
	if r.outstrippedContext == 0 || strategy.ContextSize < r.outstrippedContext {
		r.outstrippedContext = strategy.ContextSize
	}
}

// contextReclaimRequirement prices a measured VRAM deficit in context tokens on
// the device that failed, and reports whether the geometry was known well enough
// to price it at all.
//
// The two results answer different questions and the difference matters. "How
// many tokens would cover this?" and "do we know anything about this device's KV
// geometry?" were previously collapsed into a single 0 return, so a launch that
// knew the deficit exceeded the device's whole KV share was indistinguishable
// from one that knew nothing. Those want opposite responses: the first should
// descend, the second must stay conservative.
func contextReclaimRequirement(model *placement.ModelProfile, strategy *placement.Strategy, args []string, deficitMB, device int) (tokens int, priced bool) {
	if model == nil || strategy == nil || deficitMB <= 0 || strategy.ContextSize <= 0 {
		return 0, false
	}
	kvType := strategy.KVType
	if kvType == "" {
		kvType = effectiveMemoryArgValues(args)["cache-k"]
	}
	if kvType == "" {
		return 0, false
	}
	deviceKVMB := placement.StrategyDeviceKVCacheMB(model, strategy, kvType, hasArg(args, "--swa-full"), device)
	if deviceKVMB <= 0 {
		return 0, false
	}
	// tokens = deficit / (deviceKV / ctx), with the same safety margin the other
	// recovery levers require of themselves.
	required := recoveryRequiredMB(deficitMB)
	tokens = int(int64(required) * int64(strategy.ContextSize) / int64(deviceKVMB))
	if tokens <= 0 {
		return 0, false
	}
	return tokens, true
}

// contextDeficitOutstripsDevice reports that the deficit WAS priceable and is
// larger than one cut can cover while leaving a usable window -- the case where
// contextReclaimTokens correctly bows out, leaving the ceiling as the only
// descent.
//
// This is deliberately not "contextReclaimTokens returned 0". That value is also
// 0 for unknown geometry, where staying at the one-granule step is right
// (TestUnknownGeometryLeavesRecoveryAFallback). Here the geometry is known and
// the shortfall is simply bigger than the device's KV share, so a bounded
// descent is both safe and necessary: measured on a cold GLM-5.3-Flash probe
// 2026-09-15, five consecutive rounds surrendered 1,024 tokens each against a
// ~9,300 MiB deficit shrinking ~18 MiB per round.
func contextDeficitOutstripsDevice(model *placement.ModelProfile, strategy *placement.Strategy, args []string, deficitMB, device int) bool {
	tokens, priced := contextReclaimRequirement(model, strategy, args, deficitMB, device)
	if !priced || tokens <= 0 {
		return false
	}
	return strategy.ContextSize-tokens < contextRecoveryFloorTokens
}

// contextReclaimTokens converts a measured VRAM deficit into the number of
// context tokens whose KV cache covers it on the device that actually failed.
//
// The exchange rate must be that device's KV share, not the aggregate across
// every GPU. Sizing against the total credits the failing device with savings
// that land on its neighbours, so on a multi-device split the step comes out
// several times too small. When KV is host-resident the share is zero and a
// context change relieves no VRAM on that device at all.
//
// Returns 0 when the geometry is unknown rather than guessing a rate.
//
// The returned value is a REQUIREMENT, not a step. oracleContextDropCoversDeficit
// uses it to judge whether a proposed drop covers the shortfall, so it must never
// be clamped to something smaller than the deficit actually needs.
func contextReclaimTokens(model *placement.ModelProfile, strategy *placement.Strategy, args []string, deficitMB, device int) int {
	tokens, priced := contextReclaimRequirement(model, strategy, args, deficitMB, device)
	if !priced || tokens <= 0 {
		return 0
	}
	// Context can only be the lever when it can credibly cover the deficit while
	// leaving a usable window. Demanding a cut that lands below the floor yields
	// no computable plan, recovery returns nothing and the launch fails closed --
	// observed on GLM-5.3-Flash, where a 2,432 MiB CUDA0 deficit against that
	// device's KV share asks for more context than exists. Report 0 so expert and
	// ubatch relief are tried instead of ruling every candidate out.
	if strategy.ContextSize-tokens < contextRecoveryFloorTokens {
		return 0
	}
	// One step may not discard most of the window. A deficit-sized cut is the
	// right direction but a poor single move: on GLM-5.3-Flash it leapt 662,528
	// to 236,544 tokens, and the plan computed at that depth was then refused by
	// the recovery guards, leaving no lever and failing a launch that converges
	// gently to ~500,736 without it. Bounding the step keeps the search
	// converging quickly while every round stays a small perturbation of a plan
	// the rest of the system has already reasoned about.
	if maxStep := strategy.ContextSize / contextRecoveryStepDivisor; tokens > maxStep {
		tokens = maxStep
	}
	if tokens <= 0 {
		return 0
	}
	return tokens
}

// majorityDevicePricedTokens prices a deficit for notePricedContextStep, only
// when the failing device holds at least an even share of the KV. A deficit on
// a small-share device prices to a large global cut (every token frees little
// there); moving layers off that device is the right lever, not shrinking
// everyone's context.
func majorityDevicePricedTokens(model *placement.ModelProfile, strategy *placement.Strategy, args []string, deficitMB, device int) int {
	tokens := contextReclaimTokens(model, strategy, args, deficitMB, device)
	if tokens <= 0 {
		return 0
	}
	kvType := strategy.KVType
	if kvType == "" {
		kvType = effectiveMemoryArgValues(args)["cache-k"]
	}
	swaFull := hasArg(args, "--swa-full")
	deviceKV := placement.StrategyDeviceKVCacheMB(model, strategy, kvType, swaFull, device)
	// The total is priced at the same shape as the device share: per-slot
	// recurrent and windowed state on every device.
	totalKV := 0
	devices := 0
	for i, share := range strategy.TensorSplit {
		totalKV += placement.StrategyDeviceKVCacheMB(model, strategy, kvType, swaFull, i)
		if share > 0 {
			devices++
		}
	}
	if devices <= 1 {
		return tokens
	}
	if deviceKV <= 0 || totalKV <= 0 || deviceKV*devices < totalKV {
		return 0
	}
	return tokens
}

// contextRecoveryStepDivisor bounds a single context recovery step to this
// fraction of the current window.
const contextRecoveryStepDivisor = 4

// maxPreflightReplans bounds backend-measured re-plans in one launch.
const maxPreflightReplans = 5

// contextRecoveryGranuleTokens is the automatic context granule placement uses.
const contextRecoveryGranuleTokens = 1024

// contextRecoveryFloorTokens is the smallest window a context-based recovery may
// leave. It matches the floor automaticContextRecoveryTarget already applies, so
// the two context levers agree on what counts as a usable result.
const contextRecoveryFloorTokens = placement.LastResortContext

// acceptContext records the shape an exact preflight proved fits. Only
// measured evidence may be recorded; a planner estimate is not proof.
func (r *launchMemoryRecovery) acceptContext(strategy *placement.Strategy) {
	if r == nil || strategy == nil {
		return
	}
	// ubatch is recorded whatever the context policy, because it is a compute
	// lever recovery derates on its own and the re-plan recomputes it from the
	// original automatic request otherwise.
	if strategy.UBatchSize > 0 && (r.acceptedUBatch == 0 || strategy.UBatchSize < r.acceptedUBatch) {
		r.acceptedUBatch = strategy.UBatchSize
	}
	if strategy.NCPUMoE > r.acceptedNCPUMoE {
		r.acceptedNCPUMoE = strategy.NCPUMoE
	}
	if !strategy.ContextAuto || strategy.ContextSize <= 0 {
		return
	}
	if r.acceptedContext == 0 || strategy.ContextSize < r.acceptedContext {
		r.acceptedContext = strategy.ContextSize
	}
}

// undoesProvenExpertRelief reports whether a recomputed plan would return expert
// layers to a device that an exact preflight has already proven needs them on
// the CPU. Compute takes no expert-residency input, so this is checked on the
// result rather than pinned on the way in.
func (r *launchMemoryRecovery) undoesProvenExpertRelief(next *placement.Strategy) bool {
	return r != nil && next != nil && r.acceptedNCPUMoE > 0 && next.NCPUMoE < r.acceptedNCPUMoE
}

// automaticContextCeiling is the largest automatic context this launch may
// still propose, and it only ever ratchets down.
//
// A rejected context contributes a step below itself: at least one token, so
// that placement.Compute's granule floor drops the rejected value, and as much
// as the measured deficit requires when that is known. An accepted context
// contributes itself, because re-proposing exactly the plan that passed is the
// fixed point this loop is trying to reach.
func (r *launchMemoryRecovery) automaticContextCeiling() int {
	if r == nil {
		return 0
	}
	ceiling := 0
	// A context accepted at or above the smallest rejected one was rejected at a
	// larger ubatch that boundByProvenLimits now pins away, so the accepted plan
	// is the fixed point. Excluding it made the re-plan creep one granule below
	// a proven-fitting context every round (Nanbeige4.2, 2026-09-23).
	rejectionSuperseded := r.acceptedContext > 0 && r.acceptedContext >= r.rejectedContext
	if r.rejectedContext > 1 && !rejectionSuperseded {
		// One token below, so placement.Compute's granule floor drops the rejected
		// value. Widening this to a deficit-sized step was tried and reverted: it
		// made GLM-5.3-Flash leap 662,528 -> 236,544 tokens in a single round, and
		// the plans computed at that depth were refused by the recovery guards,
		// failing a launch that converges gently to ~500,736 without it. The
		// deficit-to-tokens conversion is still used to judge whether a proposed
		// drop covers the shortfall; it is not used to force one.
		ceiling = r.rejectedContext - 1
	}
	// A priced-but-uncoverable rejection descends by the same fraction the priced
	// lever already bounds itself by, so this adds no step size the system has not
	// already reasoned about. Every guard the one-granule step relied on still
	// holds: it only ever lowers the ceiling, never drops below the usable-window
	// floor, and never goes under a context an exact preflight has proven fits --
	// spending proven context to chase an unproven one is the trade
	// acceptedContext exists to prevent.
	if r.outstrippedContext > 1 {
		candidate := r.outstrippedContext - r.outstrippedContext/contextRecoveryStepDivisor
		if candidate < contextRecoveryFloorTokens {
			candidate = contextRecoveryFloorTokens
		}
		if r.acceptedContext > 0 && candidate < r.acceptedContext {
			candidate = r.acceptedContext
		}
		if candidate > 0 && (ceiling == 0 || candidate < ceiling) {
			ceiling = candidate
		}
	}
	if r.pricedContext > 0 {
		candidate := r.pricedContext
		if candidate < contextRecoveryFloorTokens {
			candidate = contextRecoveryFloorTokens
		}
		if r.acceptedContext > 0 && candidate < r.acceptedContext {
			candidate = r.acceptedContext
		}
		if ceiling == 0 || candidate < ceiling {
			ceiling = candidate
		}
	}
	if r.acceptedContext > 0 && (ceiling == 0 || r.acceptedContext < ceiling) {
		ceiling = r.acceptedContext
	}
	return ceiling
}

// boundByProvenLimits constrains a recompute to the shapes this launch has not
// already disproved. It is the single place that applies them, so production
// and tests exercise the same rule rather than two descriptions of it.
//
// An explicit context is untouched: AutoContextMax caps only an automatic/fit
// context. ubatch is pinned the same way recoverPreflightOOM pins it, so a
// recompute cannot undo a derating this launch had to make.
func boundByProvenLimits(opts placement.Options, r *launchMemoryRecovery) placement.Options {
	if ceiling := r.automaticContextCeiling(); ceiling > 0 &&
		(opts.AutoContextMax <= 0 || ceiling < opts.AutoContextMax) {
		opts.AutoContextMax = ceiling
	}
	if r != nil && r.acceptedUBatch > 0 && (opts.UBatchSize <= 0 || r.acceptedUBatch < opts.UBatchSize) {
		opts.UBatchSize = r.acceptedUBatch
		// Without the explicit bit Compute treats the value as a default and
		// runs its own ubatch ladder: Nanbeige4.2 was pinned to a proven 128 and
		// every re-plan came back at 512, failed, derated and repeated until the
		// budget ran out.
		opts.UBatchSizeExplicit = true
	}
	return opts
}

func (r *launchMemoryRecovery) hasRejections() bool {
	return r != nil && len(r.rejected) > 0
}

func (r *launchMemoryRecovery) rejectionCount() int {
	if r == nil {
		return 0
	}
	return len(r.rejected)
}

// recomputeDecision reports whether next changes the exact process argv and,
// if so, whether that argv has already failed this launch's memory checks.
func (r *launchMemoryRecovery) recomputeDecision(current, next []string) (changed, rejected bool) {
	if launchArgsIdentity(current) == launchArgsIdentity(next) {
		return false, false
	}
	if r == nil {
		return true, false
	}
	_, rejected = r.rejected[launchArgsIdentity(next)]
	return true, rejected
}

// launchArgsIdentity is deliberately the complete argv, not only the common
// CUDA flags: backend-specific switches such as full SWA cache and checkpoint
// modes also change memory. NUL is not valid inside an argv element, so this is
// collision-free for process arguments.
func launchArgsIdentity(args []string) string {
	return strings.Join(args, "\x00")
}

// recoverPreflightOOM converts one measured allocation failure into a strictly
// different launch shape. Failed graph allocations are useful component
// measurements, but are never promoted to complete allocation evidence.
func recoverPreflightOOM(
	req *launchRequest,
	cfg *config.Config,
	model *placement.ModelProfile,
	be *backendInfo,
	caps, runtimeCaps *detect.Capabilities,
	visibleToPhysical map[int]int,
	strategy *placement.Strategy,
	serverArgs []string,
	oomPenalty map[int]int,
	outcome preflightOutcome,
	recovery *launchMemoryRecovery,
) (*placement.Strategy, []string, string, error) {
	if !outcome.DoesNotFit || outcome.Device < 0 || model == nil || strategy == nil {
		return nil, nil, "", fmt.Errorf("invalid preflight allocation failure")
	}
	if usesCardSubset(strategy) {
		next, nextArgs, err := replanCardSubset(req, cfg, model, be, caps, strategy, serverArgs, outcome.ShortMB, recovery)
		return next, nextArgs, "layout-replanned", err
	}
	// The plan entering this round is evidence of how far the derate ladder has
	// climbed, even though it did not fit. A later context re-plan must not fall
	// below it.
	recovery.observeExpertResidency(strategy)
	if outcome.AllocMB <= 0 {
		outcome.AllocMB = maxPreflightInt(outcome.DeficitMB, 1)
		outcome.AllocMBMeasured = false
	}
	if outcome.DeficitMB <= 0 {
		outcome.DeficitMB = 1
	}
	outcome = oracleComputeBoundOutcome(outcome)
	// Entering recovery again right after a planner re-plan means the exact
	// check refused what the planner predicted would fit. Its next candidate
	// would come from the same estimate, and on MiMo-V2.6-Flash such candidates
	// only shed one 1,024-token context granule per round against a 0.6-1.8 GiB
	// deficit until the re-plan budget ran out.
	if recovery != nil && (recovery.lastRecoveryMethod == "context-replanned" || recovery.lastRecoveryMethod == "replanned" ||
		recovery.lastRecoveryMethod == "device-replanned") {
		recovery.plannerDisproved = true
	}
	next, nextArgs, method, err := recoverPreflightOOMOnce(req, cfg, model, be, caps, runtimeCaps, visibleToPhysical,
		strategy, serverArgs, oomPenalty, outcome, recovery)
	if recovery != nil {
		recovery.lastRecoveryMethod = method
	}
	return next, nextArgs, method, err
}

func recoverPreflightOOMOnce(
	req *launchRequest,
	cfg *config.Config,
	model *placement.ModelProfile,
	be *backendInfo,
	caps, runtimeCaps *detect.Capabilities,
	visibleToPhysical map[int]int,
	strategy *placement.Strategy,
	serverArgs []string,
	oomPenalty map[int]int,
	outcome preflightOutcome,
	recovery *launchMemoryRecovery,
) (*placement.Strategy, []string, string, error) {
	var candidate *placement.Strategy
	var replanErr error
	if outcome.IsComputeBuffer && outcome.AllocMBMeasured && cfg != nil && be != nil && runtimeCaps != nil && !recovery.plannerWasDisproved() {
		cacheBackendTag := scopedProbeBackendTagForStrategy(req, model, be, strategy)
		recordErr := placement.RecordMeasuredComputeBuffers(
			cfg.CacheDir, model, strategy.ContextSize, strategy.UBatchSize,
			strategy.KVQuality, strategy.KVPlacement, cacheBackendTag,
			runtimeCaps.GPUs, strategy.Parallel, map[int]int{outcome.Device: outcome.AllocMB},
		)
		if recordErr == nil {
			opts := placementOptionsFromRequest(req, model, be, cfg.CacheDir)
			// Preserve a prior derating: a retry at ubatch 256 must never be
			// recomputed from the original automatic request back to 512. The
			// same holds for context, which this ledger carries: at --parallel 2
			// this candidate climbed back to 524,288 after recovery had derated
			// to 301,056, and the launch spent its whole re-plan budget there.
			opts.UBatchSize = strategy.UBatchSize
			opts.SkipPlacementCache = true
			opts.CacheFile = ""
			opts = boundByProvenLimits(opts, recovery)
			candidate, replanErr = placement.Compute(caps, model, opts)
			// This candidate is returned directly as "context-replanned", so the
			// residency floor has to be re-imposed here rather than only in the
			// context-derate recompute below.
			candidate = holdExpertResidency(caps, model, opts, candidate, recovery.expertResidencyFloor(), outcome.Device)
		}
	}

	penalized := false
	if candidate == nil && !outcome.IsComputeBuffer && !recovery.plannerWasDisproved() {
		physicalDev := physicalGPUIndex(outcome.Device, visibleToPhysical)
		oomPenalty[physicalDev] += outcome.DeficitMB
		penalized = true
		replanOpts := boundByProvenLimits(placementOptionsFromRequest(req, model, be, cfg.CacheDir), recovery)
		// Pin ubatch exactly as the compute-buffer branch above does. A recovery
		// that frees VRAM by cutting context leaves headroom Compute will spend on
		// a larger microbatch, and the oracle guard then rejects its own candidate
		// for raising ubatch -- leaving no lever at all. Observed on GLM-5.3-Flash:
		// a 428k-token cut produced a plan that was refused for that reason and the
		// launch failed closed.
		replanOpts.UBatchSize = strategy.UBatchSize
		candidate, replanErr = placement.ReplanAfterOOM(caps, model, replanOpts, oomPenalty)
		candidate = holdExpertResidency(caps, model, replanOpts, candidate, recovery.expertResidencyFloor(), outcome.Device)
	}

	if candidate != nil && candidate.ContextSize < heldContext(req, model, strategy) {
		candidate, req.contextRuled = nil, true
	}

	var candidateArgs []string
	if candidate != nil {
		candidateArgs = buildLaunchServerArgs(req, cfg, be, caps, model, candidate)
	}
	// The no-allocation oracle reports a total device deficit, not a failed
	// compute allocation. Its fully recomputed automatic-context plan must not
	// be discarded by the partial-overlay selector below. Return it for the
	// caller's next exact preflight; this is a candidate, never fit proof.
	oracleReplanEligible := outcome.Evidence.Level == memoryEvidenceOraclePlanned &&
		req != nil && automaticContextRequest(req) && strategy.ContextAuto &&
		candidate != nil && candidate.ContextAuto &&
		candidate.ContextSize > 0 && candidate.ContextSize < strategy.ContextSize &&
		candidate.Parallel == strategy.Parallel && candidate.KVType == strategy.KVType &&
		candidate.KVTypeV == strategy.KVTypeV && candidate.KVPlacement == strategy.KVPlacement &&
		candidate.MMapRequired == strategy.MMapRequired && candidate.UBatchSize <= strategy.UBatchSize
	// A smaller context wins outright only when it reclaims enough KV to cover
	// the deficit. Taking it unconditionally let a single 1,024-token granule
	// worth about 7 MiB satisfy a ~100 MiB shortfall and return before any other
	// lever was considered, so Qwen3.8-Flash-Next never launched: 101 -> 94 ->
	// 87 MiB with ubatch still at 256. The codebase names this shape in
	// TestGLMContextNudgeCannotBeatFailedDeviceExpertRelief.
	//
	// This is a preference, not a veto. An under-sized drop is still better than
	// failing closed, so it is retained below as a last resort when no other
	// lever moves.
	if oracleReplanEligible && oracleContextDropCoversDeficit(model, strategy, serverArgs, candidate, outcome) {
		// At the ubatch floor this drop would be the first context derate, so
		// the device re-plan is tried before it.
		if ubatchAtFitFloor(serverArgs) {
			if next, nextArgs, ok := computeBoundDeviceReplan(req, cfg, model, be, caps, visibleToPhysical,
				strategy, serverArgs, oomPenalty, outcome, recovery); ok {
				return next, nextArgs, "device-replanned", nil
			}
		}
		candidate.PerformanceTuned = false
		return candidate, candidateArgs, "context-replanned", nil
	}
	nextStrategy, nextArgs, method, changed := applyMemoryRecoverySelection(
		req, strategy, serverArgs, candidate, model, runtimeCaps, backendDialect(be), outcome, candidateArgs,
	)
	// An untyped (oracle total) shortfall goes to the oracle's own complete
	// re-plan first when one is eligible; the KV-backed context derate answers
	// only when none is -- MiniMax-M3's re-plan kept its context and failed
	// closed 103-151 MiB short with 5,929 MiB of KV on the device.
	untyped := !outcome.IsComputeBuffer && !outcome.IsKVCache
	// A compute-bound deficit that survives the ubatch floor has one lever left
	// before context: move load off the failed device. Its result is only a
	// candidate for the caller's next exact preflight; a refusal falls through
	// to the context derate or fail-closed below on a later round.
	if !changed && ubatchAtFitFloor(serverArgs) {
		if next, nextArgs, ok := computeBoundDeviceReplan(req, cfg, model, be, caps, visibleToPhysical,
			strategy, serverArgs, oomPenalty, outcome, recovery); ok {
			return next, nextArgs, "device-replanned", nil
		}
	}
	if !changed && !(untyped && oracleReplanEligible) {
		// Context is the last automatic compute-memory lever. It cannot be an
		// argv patch: context changes KV, graph, CRAM, checkpoint, placement-cache,
		// and host-ledger state together. Recompute the complete configuration at
		// one deficit-sized target, then let the normal exact preflight prove it.
		if outcome.IsKVCache && !penalized && oomPenalty != nil {
			// The context re-plan must keep this device's shortfall even when
			// the device-penalty branch above did not run.
			oomPenalty[physicalGPUIndex(outcome.Device, visibleToPhysical)] += outcome.DeficitMB
		}
		contextCandidate, contextArgs, contextErr := recomputeAutomaticContextRecovery(
			req, cfg, model, be, caps, strategy, serverArgs, outcome, recovery.expertResidencyFloor(), oomPenalty,
		)
		if contextErr != nil {
			return nil, nil, "", contextErr
		}
		if contextCandidate != nil {
			return contextCandidate, contextArgs, "context-derate", nil
		}
	}
	if !changed && oracleReplanEligible {
		// No lever sized to the deficit exists. An under-sized context drop is a
		// worse recovery than one that covers the shortfall, and a better one
		// than refusing to launch.
		candidate.PerformanceTuned = false
		return candidate, candidateArgs, "context-replanned", nil
	}
	if !changed {
		detail := ""
		if replanErr != nil {
			detail = ": " + replanErr.Error()
		}
		return nil, nil, "", fmt.Errorf(
			"CUDA%d allocation of %d MiB exceeded the guard by %d MiB, but neither exact re-planning nor deterministic derating changed the effective memory configuration%s",
			outcome.Device, outcome.AllocMB, outcome.DeficitMB, detail,
		)
	}
	return nextStrategy, nextArgs, method, nil
}

// maxComputeBoundDeviceReplans bounds the device-penalty re-plan per launch.
// Each attempt costs one exact preflight from the shared re-plan budget, and a
// refused attempt leaves the ladder the launch would have taken without it.
const maxComputeBoundDeviceReplans = 1

// replanAfterDeviceOOM is the device-penalty re-plan. It is a variable only so
// tests can pin the planner's answer.
var replanAfterDeviceOOM = placement.ReplanAfterOOM

// ubatchAtFitFloor reports whether args already run the smallest ubatch the fit
// ladder can derate to.
func ubatchAtFitFloor(args []string) bool {
	ladder := placement.UBatchFitLadder
	ub := placement.CurrentUBatch(args)
	return len(ladder) > 0 && ub > 0 && ub <= ladder[len(ladder)-1]
}

// computeBoundDeviceReplan re-plans a compute-bound deficit with the failed
// device's shortfall charged to it, at the current context, slots, KV and
// ubatch. A compute deficit never reached the device-penalty branch, so a
// fresh install whose first 3-GPU preflight was short on one card derated
// context until the planner dropped that card (2026-11-26). The candidate is
// returned only when it changes the argv, relieves the failed device and keeps
// every workload coordinate; the caller's exact preflight is its admission.
// The penalty is committed to oomPenalty only for a returned candidate.
func computeBoundDeviceReplan(
	req *launchRequest,
	cfg *config.Config,
	model *placement.ModelProfile,
	be *backendInfo,
	caps *detect.Capabilities,
	visibleToPhysical map[int]int,
	strategy *placement.Strategy,
	serverArgs []string,
	oomPenalty map[int]int,
	outcome preflightOutcome,
	recovery *launchMemoryRecovery,
) (*placement.Strategy, []string, bool) {
	if recovery == nil || recovery.deviceReplans >= maxComputeBoundDeviceReplans ||
		!outcome.IsComputeBuffer || outcome.Device < 0 || outcome.DeficitMB <= 0 ||
		req == nil || cfg == nil || be == nil || caps == nil || model == nil ||
		strategy == nil || strategy.ContextSize <= 0 {
		return nil, nil, false
	}
	recovery.deviceReplans++
	penalty := make(map[int]int, len(oomPenalty)+1)
	for dev, mb := range oomPenalty {
		penalty[dev] = mb
	}
	penalty[physicalGPUIndex(outcome.Device, visibleToPhysical)] += outcome.DeficitMB
	opts := boundByProvenLimits(placementOptionsFromRequest(req, model, be, cfg.CacheDir), recovery)
	// The context is pinned: this lever moves load, and an explicit context is
	// never derated here.
	opts.ContextSize = strategy.ContextSize
	opts.AutoContextMax = 0
	opts.Parallel = maxPreflightInt(strategy.Parallel, 1)
	opts.AutoParallel = false
	opts = holdRaisedCache(opts, strategy)
	opts.BatchSize = strategy.BatchSize
	opts.UBatchSize = strategy.UBatchSize
	opts.UBatchSizeExplicit = true
	opts.SkipPlacementCache = true
	opts.CacheFile = ""
	opts.VerifiedConfigScopeKey = ""
	fmt.Fprintf(os.Stderr,
		"[launch] CUDA%d is %d MiB short with ubatch at its floor; re-planning with that deficit charged to the device before any context derate\n",
		outcome.Device, outcome.DeficitMB)
	next, err := replanAfterDeviceOOM(caps, model, opts, penalty)
	reason := ""
	switch {
	case err != nil:
		reason = err.Error()
	case next == nil:
		reason = "the re-plan returned no strategy"
	}
	if reason == "" {
		next = holdExpertResidency(caps, model, opts, next, recovery.expertResidencyFloor(), outcome.Device)
		if next.ContextSize != strategy.ContextSize || next.Parallel != strategy.Parallel ||
			next.KVType != strategy.KVType || next.KVTypeV != strategy.KVTypeV ||
			next.KVPlacement != strategy.KVPlacement || next.MMapRequired != strategy.MMapRequired ||
			next.UBatchSize > strategy.UBatchSize || recovery.undoesProvenExpertRelief(next) {
			reason = "the re-plan changed context, slots, KV, mmap or ubatch"
		} else if heldContext(req, model, strategy) > 0 && placement.MinimumMovesDenseToRAM(strategy, next) {
			reason, req.contextRuled = "the re-plan takes a dense model off the GPUs", true
		}
	}
	var nextArgs []string
	if reason == "" {
		next.ContextAuto = strategy.ContextAuto
		next.ContextFitTier = strategy.ContextFitTier
		next.ContextFitRejected = strategy.ContextFitRejected
		next.ContextFitEvidence = strategy.ContextFitEvidence
		next.Fallback = strategy.Fallback
		next.PerformanceTuned = false
		nextArgs = buildLaunchServerArgs(req, cfg, be, caps, model, next)
		switch {
		case effectiveMemoryArgsFingerprint(nextArgs) == effectiveMemoryArgsFingerprint(serverArgs):
			reason = "the re-plan did not change the effective memory arguments"
		case recovery.isRejected(nextArgs):
			reason = "the re-plan reproduced an argv this launch already rejected"
		case !candidateRelievesFailedDevice(serverArgs, nextArgs, outcome.Device):
			reason = fmt.Sprintf("the re-plan did not move load off CUDA%d", outcome.Device)
		}
	}
	if reason != "" {
		fmt.Fprintf(os.Stderr, "[launch] device re-plan not taken (%s)\n", reason)
		return nil, nil, false
	}
	if oomPenalty != nil {
		for dev, mb := range penalty {
			oomPenalty[dev] = mb
		}
	}
	return next, nextArgs, true
}

// oracleComputeBoundOutcome classifies an oracle deficit that the failed
// device's own graph buffer could cover as a compute-buffer failure of exactly
// that oracle-reported size. The oracle reports device totals, so without this
// the ladder saw an unclassified deficit, could only move experts, and failed
// closed once the device had none left even though a smaller ubatch fit:
// MiMo-V2.6-Flash on the default path stopped 220 MiB over on CUDA0 while the
// oracle priced its compute buffer at 3125 MiB (2026-09-24). The ordinary
// order still applies: experts leave the failed device before ubatch drops.
func oracleComputeBoundOutcome(outcome preflightOutcome) preflightOutcome {
	if outcome.IsComputeBuffer || outcome.Evidence.Level != memoryEvidenceOraclePlanned ||
		outcome.DeviceComputeMB <= 0 || outcome.DeviceComputeMB < outcome.DeficitMB {
		return outcome
	}
	outcome.IsComputeBuffer = true
	outcome.AllocMB = outcome.DeviceComputeMB
	outcome.AllocMBMeasured = true
	return outcome
}

// applyMemoryRecoverySelection turns a selected non-context memory recovery
// action into the next Strategy+argv pair. Production callers pass the complete
// candidate argv rebuilt from its Strategy; the optional form keeps the pure
// selector testable. Context recovery is deliberately outside this function
// because it must re-enter placement.Compute before any argv is emitted.
func applyMemoryRecoverySelection(
	req *launchRequest,
	current *placement.Strategy,
	currentArgs []string,
	candidate *placement.Strategy,
	model *placement.ModelProfile,
	caps *detect.Capabilities,
	backendTag string,
	outcome preflightOutcome,
	completeCandidateArgs ...[]string,
) (*placement.Strategy, []string, string, bool) {
	// Withdraw a ggrun-generated --swa-full before shedding any weights.
	//
	// It is the largest single reclaimable block on a memory failure and the
	// cheapest to give up: measured 2026-08-03 on DeepSeek-V4-Flash, it cost
	// 6196 MiB of KV on CUDA0 against 871 MiB without — 5.3 GiB, more than an
	// expert layer and a half — while the very runs that carried it still logged
	// "forcing full prompt re-processing due to lack of cache data", so it was
	// buying no prefix reuse at all. Dropping it only ever frees VRAM, so the
	// placement computed against the larger cache stays valid; the next loop
	// re-plans around the headroom. A --swa-full typed on the command line is an
	// instruction and is never withdrawn here.
	if req != nil && hasArg(currentArgs, "--swa-full") && !userExplicitBackendFlag(req, "--swa-full") {
		// Compare the argv directly, not the memory fingerprint: --swa-full is
		// not one of the canonical memory args, so the fingerprint is identical
		// with and without it even though the KV allocation differs sevenfold.
		withdrawn := setPassthroughBoolFlag(currentArgs, "--swa-full", false)
		if len(withdrawn) != len(currentArgs) {
			req.ExtraArgs = setPassthroughBoolFlag(req.ExtraArgs, "--swa-full", false)
			disableBackendFlag(req, "--swa-full", "withdrawn after a memory failure; it reserves a full-context KV cache this model does not reuse")
			return current, withdrawn, "swa-full-withdrawn", true
		}
	}
	// Context changes need a complete placement recompute. Reject any
	// contradictory partial candidate here; an explicit context is immutable,
	// while the automatic path below derives one deficit-sized target and sends
	// it back through Compute.
	if candidate != nil && current != nil && candidate.ContextSize > 0 &&
		candidate.ContextSize != current.ContextSize {
		// Even an automatically-selected context cannot be a partial candidate
		// argv. The caller will derive one deficit-sized target and fully recompute
		// it after the non-context levers are exhausted.
		candidate = nil
	}
	var candidateArgs []string
	if candidate != nil {
		if len(completeCandidateArgs) > 0 {
			candidateArgs = completeCandidateArgs[0]
		} else {
			candidateArgs = patchPlacementArgs(currentArgs, candidate)
		}
	}
	// The user's flags stay as they are. Their tensor rules stand in front of the
	// plan's in one flag (withUserFlags); only the plan's give way to a full card.
	var typed []string
	if req != nil {
		typed = req.ExtraArgs
	}
	rules := tensorRules(typed)
	planned := func(value string) string { return strings.TrimPrefix(strings.TrimPrefix(value, rules), ",") }
	nextArgs, entry, method, changed := selectChangedPreflightRecoveryWithArgs(
		mapTensorRules(currentArgs, planned), candidate, mapTensorRules(candidateArgs, planned), model, caps, backendTag, outcome,
	)
	if !changed {
		return nil, nil, "", false
	}
	nextArgs = mapTensorRules(nextArgs, func(value string) string { return strings.Trim(rules+","+value, ",") })
	if method == "replanned" {
		if candidate == nil {
			return nil, nil, "", false
		}
		return candidate, nextArgs, method, true
	}
	if current == nil || entry == nil {
		return nil, nil, "", false
	}
	// The plan is saved for later launches, which may not have these flags.
	for _, arg := range typed {
		switch flagOption(arg) {
		case "tensor-split":
			entry.TensorSplit = nil
		case "split-mode":
			entry.SplitMode = ""
		}
	}
	applyDeratedPlacementEntry(current, entry)
	return current, nextArgs, method, true
}

// selectChangedPreflightRecovery accepts a packer result only when it changes
// the backend's effective memory flags. Otherwise it applies a monotonic
// black-box fallback. A known failed CUDA device first loses one expert layer;
// only when that device has no movable expert layer does a graph OOM lower
// ubatch. Returning changed=false forbids an identical reload.
func selectChangedPreflightRecovery(
	currentArgs []string,
	candidate *placement.Strategy,
	model *placement.ModelProfile,
	caps *detect.Capabilities,
	backendTag string,
	outcome preflightOutcome,
) ([]string, *placement.CacheEntry, string, bool) {
	var candidateArgs []string
	if candidate != nil {
		candidateArgs = patchPlacementArgs(currentArgs, candidate)
	}
	return selectChangedPreflightRecoveryWithArgs(currentArgs, candidate, candidateArgs, model, caps, backendTag, outcome)
}

func selectChangedPreflightRecoveryWithArgs(
	currentArgs []string,
	candidate *placement.Strategy,
	candidateArgs []string,
	model *placement.ModelProfile,
	caps *detect.Capabilities,
	backendTag string,
	outcome preflightOutcome,
) ([]string, *placement.CacheEntry, string, bool) {
	currentFingerprint := effectiveMemoryArgsFingerprint(currentArgs)
	candidateLowersUBatch := false
	if candidate != nil {
		currentUB := placement.CurrentUBatch(currentArgs)
		if outcome.IsComputeBuffer && currentUB > 0 {
			switch {
			case candidate.UBatchSize > currentUB:
				candidate = nil
				candidateArgs = nil
			case candidate.UBatchSize > 0 && candidate.UBatchSize < currentUB:
				candidateLowersUBatch = true
			}
		}
	}
	if candidate != nil {
		candidateArgs = append([]string(nil), candidateArgs...)
		if effectiveMemoryArgsFingerprint(candidateArgs) == currentFingerprint {
			candidateArgs = nil
		}
	}
	// A same-ubatch re-pack wins early only when it actually relieves the failed
	// device. Context is part of the memory fingerprint, so the old generic
	// changed-fingerprint test accepted GLM's 1,024-token nudges (4-5 MiB each)
	// against a 2.5 GiB deficit until the retry budget expired.
	candidateRelievesTopology := candidateArgs != nil && candidateRelievesFailedDevice(currentArgs, candidateArgs, outcome.Device)
	candidateUBatchCovers := candidateArgs != nil && candidateLowersUBatch && ubatchCandidateCoversDeficit(currentArgs, candidateArgs, outcome)
	if candidateArgs != nil && !candidateLowersUBatch && candidateRelievesTopology {
		return candidateArgs, nil, "replanned", true
	}

	// The exact deficit is the minimum memory that must be reclaimed from the
	// loaded state. Passing the full allocation here could drop many expert
	// layers even when the guard was exceeded by only a few MiB.
	if outcome.IsComputeBuffer {
		// The failed device is stronger evidence than a generic compute-buffer
		// classification. Move one routed expert layer off that exact GPU before
		// reducing global compute throughput via ubatch.
		nextArgs, entry, ok := placement.DerateCUDAOOMArgsForDeficit(
			currentArgs, model, caps, backendTag, outcome.Device,
			maxPreflightInt(outcome.AllocMB, 1), maxPreflightInt(outcome.DeficitMB, 1), false,
		)
		if ok && effectiveMemoryArgsFingerprint(nextArgs) != currentFingerprint {
			return nextArgs, entry, "expert-derate", true
		}
	}
	if candidateArgs != nil && (candidateRelievesTopology || candidateUBatchCovers) {
		return candidateArgs, nil, "replanned", true
	}
	nextArgs, entry, ok := placement.DerateCUDAOOMArgsForDeficit(
		currentArgs, model, caps, backendTag, outcome.Device,
		maxPreflightInt(outcome.AllocMB, 1), maxPreflightInt(outcome.DeficitMB, 1), outcome.IsComputeBuffer,
	)
	if ok && effectiveMemoryArgsFingerprint(nextArgs) != currentFingerprint {
		method := "expert-derate"
		if outcome.IsComputeBuffer && entry != nil && entry.UBatchSize > 0 {
			method = "ubatch-derate"
		}
		return nextArgs, entry, method, true
	}
	return nil, nil, "", false
}

func recoveryRequiredMB(deficitMB int) int {
	deficitMB = maxPreflightInt(deficitMB, 1)
	margin := (deficitMB + 9) / 10
	if margin < 64 {
		margin = 64
	}
	return deficitMB + margin
}

func effectiveMemoryArgValues(args []string) map[string]string {
	values := map[string]string{}
	for i := 0; i < len(args); i++ {
		canonical, ok := memoryArgCanonical[args[i]]
		if !ok || i+1 >= len(args) || strings.HasPrefix(args[i+1], "-") {
			continue
		}
		if canonical == "override-tensor" && values[canonical] != "" {
			// The backend accumulates every -ot in order (first match wins);
			// only the other memory flags are last-value-wins.
			values[canonical] += "," + args[i+1]
		} else {
			values[canonical] = args[i+1]
		}
		i++
	}
	if hasArg(args, "--no-kv-offload") {
		values["--no-kv-offload"] = "true"
	}
	// Classic and native loading flags describe one state. Fold them so
	// "--no-mmap" and "--load-mode none" are the same allocation identity.
	delete(values, "load-mode")
	if mode, err := server.ParseLoadMode(args); err != nil {
		values["load-mode"] = "invalid"
	} else if mode.Stated() {
		values["load-mode"] = mode.Spelling()
	}
	return values
}

func memoryValueInt(values map[string]string, key string) int {
	v, _ := strconv.Atoi(values[key])
	return v
}

func tensorSplitShare(values map[string]string, device int) float64 {
	parts := strings.Split(values["tensor-split"], ",")
	if device < 0 || device >= len(parts) {
		return 0
	}
	shares := make([]float64, len(parts))
	total := 0.0
	for i, part := range parts {
		share, err := strconv.ParseFloat(strings.TrimSpace(part), 64)
		if err != nil || share < 0 {
			return 0
		}
		shares[i] = share
		total += share
	}
	if total <= 0 {
		return 0
	}
	return shares[device] / total
}

// candidateRelievesFailedDevice proves a topology candidate reduces pressure on
// the device that failed. A generic changed argv is not enough: lateral split
// churn and context-only changes do not address a device-local allocation.
func candidateRelievesFailedDevice(currentArgs, candidateArgs []string, device int) bool {
	currentLayers := placement.CurrentGPUExpertLayers(currentArgs, device)
	candidateLayers := placement.CurrentGPUExpertLayers(candidateArgs, device)
	if currentLayers > 0 && candidateLayers < currentLayers {
		return true
	}
	current := effectiveMemoryArgValues(currentArgs)
	candidate := effectiveMemoryArgValues(candidateArgs)
	if currentLayers > 0 && memoryValueInt(candidate, "n-cpu-moe") > memoryValueInt(current, "n-cpu-moe") {
		return true
	}
	currentShare := tensorSplitShare(current, device)
	candidateShare := tensorSplitShare(candidate, device)
	if currentShare > 0 && candidateShare >= 0 && candidateShare < currentShare {
		return true
	}
	currentLayersGeneric := memoryValueInt(current, "gpu-layers")
	candidateLayersGeneric := memoryValueInt(candidate, "gpu-layers")
	return currentLayersGeneric > 0 && candidateLayersGeneric >= 0 && candidateLayersGeneric < currentLayersGeneric
}

func ubatchCandidateCoversDeficit(currentArgs, candidateArgs []string, outcome preflightOutcome) bool {
	current := memoryValueInt(effectiveMemoryArgValues(currentArgs), "ubatch")
	next := memoryValueInt(effectiveMemoryArgValues(candidateArgs), "ubatch")
	if current <= 0 || next <= 0 || next >= current {
		return false
	}
	if !outcome.AllocMBMeasured || outcome.AllocMB <= 0 {
		return true
	}
	return outcome.AllocMB*(current-next)/current >= recoveryRequiredMB(outcome.DeficitMB)
}

func contextCandidateCoversDeficit(currentArgs, candidateArgs []string, model *placement.ModelProfile, outcome preflightOutcome) bool {
	kvBacked := deviceKVShareMB(model, currentArgs, outcome.Device) > 0
	typed := outcome.IsComputeBuffer || outcome.IsKVCache
	if !(typed || kvBacked) || (typed && (!outcome.AllocMBMeasured || outcome.AllocMB <= 0)) || outcome.DeficitMB <= 0 {
		return false
	}
	currentValues := effectiveMemoryArgValues(currentArgs)
	candidateValues := effectiveMemoryArgValues(candidateArgs)
	currentCtx := memoryValueInt(currentValues, "ctx")
	nextCtx := memoryValueInt(candidateValues, "ctx")
	if currentCtx <= 0 || nextCtx <= 0 || nextCtx >= currentCtx {
		return false
	}
	// Allocation scaling plus total KV reduction is an optimistic upper bound
	// for one device. If even that bound misses the deficit, the candidate is
	// disproved. If it passes, exact preflight remains authoritative.
	reclaim := outcome.AllocMB * (currentCtx - nextCtx) / currentCtx
	kvType := currentValues["cache-k"]
	if kvType == "" {
		kvType = "q8_0"
	}
	currentKV := placement.EstimateKVCacheMB(model, currentCtx, kvType, hasArg(currentArgs, "--swa-full"))
	nextKV := placement.EstimateKVCacheMB(model, nextCtx, kvType, hasArg(candidateArgs, "--swa-full"))
	if currentKV > nextKV {
		reclaim += currentKV - nextKV
	}
	return reclaim >= recoveryRequiredMB(outcome.DeficitMB)
}

func automaticContextRecoveryTarget(req *launchRequest, current *placement.Strategy, currentArgs []string, outcome preflightOutcome) (int, bool) {
	return automaticContextRecoveryTargetWithKV(req, current, currentArgs, outcome, 0)
}

// deviceKVShareMB estimates the KV cache the failed device holds under
// currentArgs: the model's KV at the current context times the device's
// tensor-split share (all of it on a single-device plan). Zero when KV is not
// on the GPUs or the share is unknown. A byte-weighted backend reads the split
// as bytes, so the share is the KV of the blocks its walk puts on the device
// (argvDeviceKVCacheMB).
func deviceKVShareMB(model *placement.ModelProfile, currentArgs []string, device int) int {
	if model == nil || hasArg(currentArgs, "--no-kv-offload") {
		return 0
	}
	values := effectiveMemoryArgValues(currentArgs)
	ctx := memoryValueInt(values, "ctx")
	if ctx <= 0 {
		return 0
	}
	share := tensorSplitShare(values, device)
	if values["tensor-split"] == "" {
		share = 1
	}
	if share <= 0 {
		return 0
	}
	kvType := values["cache-k"]
	if kvType == "" {
		kvType = "q8_0"
	}
	if model.ByteWeightedLayerSplit && values["tensor-split"] != "" {
		return argvDeviceKVCacheMB(model, currentArgs, values, ctx, kvType, device)
	}
	return int(float64(placement.EstimateKVCacheMB(model, ctx, kvType, hasArg(currentArgs, "--swa-full"))) * share)
}

// argvDeviceKVCacheMB is placement.StrategyDeviceKVCacheMB for the shape an
// argv states: context, split, slots, microbatch (min of -b and -ub, as the
// backend takes it) and MTP decoding.
func argvDeviceKVCacheMB(model *placement.ModelProfile, args []string, values map[string]string, ctx int, kvType string, device int) int {
	parts := strings.Split(values["tensor-split"], ",")
	split := make([]float64, len(parts))
	for i, part := range parts {
		share, err := strconv.ParseFloat(strings.TrimSpace(part), 64)
		if err != nil || share < 0 {
			return 0
		}
		split[i] = share
	}
	ubatch := memoryValueInt(values, "ubatch")
	if batch := memoryValueInt(values, "batch"); batch > 0 && (ubatch <= 0 || batch < ubatch) {
		ubatch = batch
	}
	s := &placement.Strategy{
		ContextSize: ctx, TensorSplit: split, Parallel: maxPreflightInt(memoryValueInt(values, "parallel"), 1),
		UBatchSize: ubatch, KVType: kvType, KVPlacement: "gpu",
	}
	for i := 0; i+1 < len(args); i++ {
		if args[i] == "--spec-type" {
			s.Draft = nil
			if strings.HasPrefix(args[i+1], "mtp") {
				s.Draft = &placement.DraftConfig{Type: placement.DraftMTP}
			}
		}
	}
	return placement.StrategyDeviceKVCacheMB(model, s, kvType, hasArg(args, "--swa-full"), device)
}

func automaticContextRecoveryTargetWithKV(req *launchRequest, current *placement.Strategy, currentArgs []string, outcome preflightOutcome, deviceKVMB int) (int, bool) {
	// A failed KV-cache allocation scales with context exactly as a compute
	// buffer does. Excluding it left a --claude-code launch of Qwen3.8-27B (4
	// slots, 628,736 tokens) failing closed 308 MiB short on CUDA0 with context,
	// the one lever that fits, never tried.
	// Any shortfall on a device that holds KV under automatic context can be
	// met by a context cut. MiniMax-M3 planned 5,929 MiB of KV on CUDA0 and
	// failed closed 103-151 MiB short on an oracle total that was neither a
	// compute nor a KV allocation.
	kvBacked := deviceKVMB > 0
	typed := outcome.IsComputeBuffer || outcome.IsKVCache
	if req == nil || current == nil || !current.ContextAuto || !(typed || kvBacked) {
		return 0, false
	}
	// A typed allocation needs its measured size; the KV-backed path is sized
	// on the device's KV share and needs only the measured deficit.
	if typed && (!outcome.AllocMBMeasured || outcome.AllocMB <= 0) {
		return 0, false
	}
	if !typed && outcome.DeficitMB <= 0 {
		return 0, false
	}
	if !automaticContextRequest(req) {
		return 0, false
	}
	currentCtx := memoryValueInt(effectiveMemoryArgValues(currentArgs), "ctx")
	if currentCtx <= 0 {
		currentCtx = current.ContextSize
	}
	minimum := placement.LastResortContext
	if req.ClaudeCode {
		slots := maxPreflightInt(current.Parallel, 1)
		minimum = maxPreflightInt(minimum, slots*claudeSlotMin)
	}
	if currentCtx <= minimum {
		return 0, false
	}
	required := recoveryRequiredMB(outcome.DeficitMB)
	// What a context cut reclaims. For a failed graph allocation that is the
	// compute buffer; for an oracle deficit the device's KV row shrinks with
	// context too. Sizing an oracle deficit on compute alone cut Qwen3.8-Flash-
	// Next from 262,144 to 64,512 tokens for a 974 MiB shortfall on a device
	// whose KV row alone was 4,600 MiB.
	scalableMB := outcome.AllocMB
	if outcome.Evidence.Level == memoryEvidenceOraclePlanned && outcome.DeviceContextMB > 0 {
		scalableMB = outcome.DeviceComputeMB + outcome.DeviceContextMB
	} else if !outcome.IsComputeBuffer && !outcome.IsKVCache && kvBacked {
		scalableMB = deviceKVMB
	} else if outcome.IsComputeBuffer && deviceKVMB > 0 {
		// A context cut also frees the failed device's KV share. Sized on the
		// compute buffer alone, a 15-29 MiB shortfall on a 73-79 MiB allocation
		// cut the --claude-code Qwen3.8-27B context from ~518k to its 98,304
		// floor.
		scalableMB += deviceKVMB
	}
	target := minimum
	if required < scalableMB {
		target = currentCtx * (scalableMB - required) / scalableMB
	}
	target = target / 1024 * 1024
	if target < minimum {
		target = minimum
	}
	if target >= currentCtx {
		target = (currentCtx - 1024) / 1024 * 1024
	}
	if target < minimum || target >= currentCtx {
		return 0, false
	}
	return target, true
}

// holdRaisedCache keeps the cache type and place of a plan with a Fallback.
// Both were chosen to hold its context; a re-plan at a fixed context would
// start from the defaults again.
func holdRaisedCache(opts placement.Options, raised *placement.Strategy) placement.Options {
	if raised.Fallback != nil {
		opts.KVQuality, opts.KVPlacement = raised.KVType, raised.KVPlacement
	}
	return opts
}

// recomputeAutomaticContextRecovery turns the measured target into one complete
// placement. A context change is never applied to the current Strategy in
// place: all context-derived memory and cache state must come from Compute.
func recomputeAutomaticContextRecovery(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities, current *placement.Strategy, currentArgs []string, outcome preflightOutcome, floorNCPUMoE int, oomPenalty map[int]int) (*placement.Strategy, []string, error) {
	target, ok := automaticContextRecoveryTargetWithKV(req, current, currentArgs, outcome, deviceKVShareMB(model, currentArgs, outcome.Device))
	if !ok || cfg == nil || model == nil || be == nil || caps == nil {
		return nil, nil, nil
	}
	if held := heldContext(req, model, current); target < held {
		target, req.contextRuled = held, true
		if target >= current.ContextSize {
			return nil, nil, nil
		}
	}
	slots := maxPreflightInt(current.Parallel, 1)
	if automaticSlots(req) {
		slots = slotsWithMinimum(slots, target, placement.MinimumContext(model, current.ContextMinimum))
		target = min(target, placement.ContextLimit(model, slots))
	}
	opts := placementOptionsFromRequest(req, model, be, cfg.CacheDir)
	opts.ContextSize = target
	opts.AutoContextMax = 0
	opts.Parallel = slots
	opts.AutoParallel = false
	opts = holdRaisedCache(opts, current)
	opts.BatchSize = current.BatchSize
	opts.UBatchSize = current.UBatchSize
	opts.SkipPlacementCache = true
	opts.CacheFile = ""
	opts.VerifiedConfigScopeKey = ""
	var next *placement.Strategy
	var err error
	if outcome.IsKVCache && len(oomPenalty) > 0 {
		// A free re-plan at the smaller context rebalances layers across the
		// GPUs and refills the KV room it just freed: the --claude-code launch
		// of Qwen3.8-27B cut 593,920 -> 460,800 tokens over four starts while
		// the deficit stayed 466-737 MiB and moved between CUDA0 and CUDA1,
		// until the start-admission budget ended it. Keep the accumulated
		// per-device deficits out of the re-plan so the cut stays where it
		// was needed.
		next, err = placement.ReplanAfterOOM(caps, model, opts, oomPenalty)
	} else {
		next, err = placement.Compute(caps, model, opts)
	}
	if err != nil {
		return nil, nil, fmt.Errorf("full context-recovery re-plan at %d tokens: %w", target, err)
	}
	next = holdExpertResidency(caps, model, opts, next, floorNCPUMoE, outcome.Device)
	if next == nil || next.ContextSize != target {
		return nil, nil, fmt.Errorf("full context-recovery re-plan did not preserve target %d", target)
	}
	if heldContext(req, model, current) > 0 && placement.MinimumMovesDenseToRAM(current, next) {
		req.contextRuled = true // a shorter context may stay there
		return nil, nil, fmt.Errorf("full context-recovery re-plan at %d tokens takes a dense model off the GPUs", target)
	}
	next.ContextAuto = true
	next.ContextFitRejected = current.ContextSize
	next.ContextFitTier = current.ContextFitTier
	if next.ContextFitTier == "" {
		next.ContextFitTier = "recovered"
	}
	next.ContextFitEvidence = fmt.Sprintf("exact CUDA%d compute allocation missed guard by %d MiB", outcome.Device, outcome.DeficitMB)
	next.Fallback = current.Fallback
	next.PerformanceTuned = false
	nextArgs := buildLaunchServerArgs(req, cfg, be, caps, model, next)
	if effectiveMemoryArgsFingerprint(nextArgs) == effectiveMemoryArgsFingerprint(currentArgs) {
		return nil, nil, fmt.Errorf("full context-recovery re-plan at %d tokens did not change effective memory arguments", target)
	}
	if !contextCandidateCoversDeficit(currentArgs, nextArgs, model, outcome) {
		return nil, nil, fmt.Errorf("full context-recovery re-plan at %d tokens cannot cover the measured %d MiB deficit", target, outcome.DeficitMB)
	}
	return next, nextArgs, nil
}

// holdExpertResidency re-imposes this launch's expert-residency floor on a
// freshly recomputed plan.
//
// placement.Options has no residency input, so the floor cannot be requested
// directly. ReplanAfterOOM is the existing mechanism for the same problem: it
// shrinks a device's usable VRAM and re-runs the real packer, which moves
// experts to the CPU on its own and keeps the sub-pin squeeze rather than
// dropping whole layers blindly.
//
// The penalty goes to the device whose allocation failed, because that is the
// card the plan has to give room back on. Returns the recomputed plan when it
// restores the floor, and otherwise the original: a re-plan that still fits is
// better than failing closed, and the caller's exact preflight remains the
// authority either way.
func holdExpertResidency(caps *detect.Capabilities, model *placement.ModelProfile, opts placement.Options, next *placement.Strategy, floorNCPUMoE, device int) *placement.Strategy {
	if next == nil || floorNCPUMoE <= 0 || next.NCPUMoE >= floorNCPUMoE || device < 0 {
		return next
	}
	perLayerMB := expertLayerVRAMMB(model)
	if perLayerMB <= 0 {
		return next
	}
	returned := floorNCPUMoE - next.NCPUMoE
	// Report the attempt, not only the success. This guard previously printed
	// only when the re-pack worked, so a failed ReplanAfterOOM returned the
	// original plan in silence and was indistinguishable from a guard that never
	// ran at all. Seven launches were inspected for evidence it had fired before
	// that was noticed, including one whose n-cpu-moe visibly dipped
	// (47 44 46 47 47 48) with nothing logged.
	fmt.Fprintf(os.Stderr,
		"[launch] re-plan returned %d expert layer(s) this launch had already moved to the CPU; re-packing CUDA%d to hold n-cpu-moe>=%d\n",
		returned, device, floorNCPUMoE)
	penalty := map[int]int{device: perLayerMB * returned}
	held, err := placement.ReplanAfterOOM(caps, model, opts, penalty)
	if err != nil || held == nil || held.NCPUMoE < next.NCPUMoE {
		reason := "the re-pack did not fit"
		if err != nil {
			reason = err.Error()
		} else if held != nil {
			reason = fmt.Sprintf("the re-pack returned n-cpu-moe=%d, below the recomputed %d", held.NCPUMoE, next.NCPUMoE)
		}
		fmt.Fprintf(os.Stderr,
			"[launch] could not hold expert residency (%s); keeping the recomputed placement at n-cpu-moe=%d\n",
			reason, next.NCPUMoE)
		return next
	}
	fmt.Fprintf(os.Stderr, "[launch] held expert residency at n-cpu-moe=%d\n", held.NCPUMoE)
	return held
}

func automaticContextRequest(req *launchRequest) bool {
	if req == nil {
		return false
	}
	switch strings.ToLower(strings.TrimSpace(req.CtxFlag)) {
	case "", "fit", "auto":
		return true
	default:
		return false
	}
}

var memoryArgCanonical = map[string]string{
	"-m": "model", "--model": "model",
	"-c": "ctx", "--ctx-size": "ctx", "--ctx": "ctx",
	"-b": "batch", "--batch-size": "batch",
	"-ub": "ubatch", "--ubatch-size": "ubatch",
	"-ctk": "cache-k", "--cache-type-k": "cache-k",
	"-ctv": "cache-v", "--cache-type-v": "cache-v",
	"-np": "parallel", "--parallel": "parallel",
	"-ngl": "gpu-layers", "--n-gpu-layers": "gpu-layers", "--gpu-layers": "gpu-layers",
	"-ts": "tensor-split", "--tensor-split": "tensor-split",
	"-sm": "split-mode", "--split-mode": "split-mode",
	"-ot": "override-tensor", "--override-tensor": "override-tensor",
	"-ncmoe": "n-cpu-moe", "--n-cpu-moe": "n-cpu-moe",
	"-fa": "flash-attn", "--flash-attn": "flash-attn",
	"-mg": "main-gpu", "--main-gpu": "main-gpu",
	"-dev": "device", "--device": "device",
	"-lzm": "lazy-mode", "--lazy-mode": "lazy-mode",
	"-lm": "load-mode", "--load-mode": "load-mode",
}

// effectiveMemoryArgsFingerprint follows the backend's last-value-wins argv
// behavior. This catches retries where ggrun changed an earlier generated flag
// but a later user override kept the effective placement identical.
func effectiveMemoryArgsFingerprint(args []string) string {
	values := effectiveMemoryArgValues(args)
	keys := make([]string, 0, len(values))
	for key := range values {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	var parts []string
	for _, key := range keys {
		parts = append(parts, key+"="+values[key])
	}
	return strings.Join(parts, "\n")
}

// deficitProgress reports whether a re-plan materially reduced the measured
// shortfall. "Materially" is deliberate: a deficit that creeps down by a few
// MiB per round is the nudge pathology, not convergence, and must still be
// charged against the re-plan budget. The first round has nothing to compare
// against and is never treated as progress.
func deficitProgress(previousMB, currentMB int) bool {
	if previousMB <= 0 || currentMB <= 0 || currentMB >= previousMB {
		return false
	}
	// At least a fifth of the previous shortfall must be gone.
	return previousMB-currentMB >= previousMB/5
}

// oracleContextDropCoversDeficit reports whether shrinking to the candidate's
// context reclaims enough KV to cover the oracle's measured device deficit.
//
// The no-allocation oracle reports a total device shortfall rather than a
// failed allocation, so contextCandidateCoversDeficit -- which needs a measured
// compute-buffer allocation -- cannot judge it. KV is what a context change
// moves, so its size per token is the exchange rate, and contextReclaimTokens
// already converts a deficit into that many tokens.
//
// Unknown geometry returns true: without an exchange rate there is no basis to
// reject a candidate the rest of the guard accepted, and the exact preflight
// that follows remains the authority either way.
func oracleContextDropCoversDeficit(
	model *placement.ModelProfile, current *placement.Strategy, currentArgs []string,
	candidate *placement.Strategy, outcome preflightOutcome,
) bool {
	if current == nil || candidate == nil {
		return false
	}
	needed := contextReclaimTokens(model, current, currentArgs, outcome.DeficitMB, outcome.Device)
	if needed <= 0 {
		return true
	}
	return current.ContextSize-candidate.ContextSize >= needed
}
