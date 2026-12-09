package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/raketenkater/ggrun/pkg/advisor"
	"github.com/raketenkater/ggrun/pkg/benchmark"
	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
	"github.com/raketenkater/ggrun/pkg/server"
)

// calibrationMinImprovementPct is the margin a challenger must beat the default
// by before it is cached as the winner. Below this the two placements are
// indistinguishable at micro-probe precision and the estimated default stands.
const calibrationMinImprovementPct = 3.0

// A faster aggregate agent turn is not a valid core winner if it achieves that
// result by materially sacrificing either prompt ingestion or generation.
// Five percent is above the micro-screen noise floor while still permitting
// small phase trade-offs whose end-to-end workflow improvement is repeatable.
const calibrationMaxPhaseRegressionPct = 5.0

const (
	// Standard launch measures the already-running baseline plus at most one
	// successfully admitted challenger. It may walk a short ranked admission
	// ladder when an optimistic finalist cannot start exactly; this avoids
	// declaring the baseline tuned merely because the first estimate missed its
	// memory boundary. A wider successful live sweep still belongs to explicit
	// maintenance mode.
	calibrationAutoMaxCandidates   = 4
	calibrationForcedMaxCandidates = 9
	calibrationAutoFailureBudget   = 3
	calibrationForcedFailureBudget = 4
	calibrationAutoMaxElapsed      = 20 * time.Minute
	calibrationForcedMaxElapsed    = 60 * time.Minute
	calibrationAdvisorTiePct       = 3.0
	// Automatic launch sizes one identical per-lane prompt from a short baseline
	// prefill so two repeated baseline/finalist scenarios fit inside the finite
	// controller budget even for a slow CPU-expert MoE. Maintenance calibration
	// keeps benchmark.Runner's full prompt geometry.
	calibrationAutoAgentWaveTarget = time.Minute
	calibrationAutoProbeTimeout    = 2 * time.Minute
)

type calibrationBudget struct {
	MaxCandidates int
	MaxFailures   int
	MaxElapsed    time.Duration
}

func calibrationBudgetFor(mode string) calibrationBudget {
	if mode == calibrateOn {
		return calibrationBudget{calibrationForcedMaxCandidates, calibrationForcedFailureBudget, calibrationForcedMaxElapsed}
	}
	return calibrationBudget{calibrationAutoMaxCandidates, calibrationAutoFailureBudget, calibrationAutoMaxElapsed}
}

func effectiveCalibrationMode(req *launchRequest) string {
	if req == nil || req.Calibrate == "" {
		return calibrateAuto
	}
	return req.Calibrate
}

// calibrationPlan decides whether this launch should run first-launch
// calibration and, if so, the candidate set to measure. It is a pure function
// of the request, model, hardware, and whether a prior decision exists, so the
// policy is unit-testable without starting a server.
//
// Returns nil when there is nothing to do: optimization is disabled, a
// decision is already cached for this exact scope, or the active workload
// exposes no bounded full-placement alternate. Automatic mode owns this search
// for ordinary launch; --calibrate on only widens its maintenance budget.
func calibrationPlan(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities, strategy *placement.Strategy, rejected ...func(*placement.Strategy) bool) []placement.CalibrationCandidate {
	if req == nil || cfg == nil || model == nil || be == nil || caps == nil || strategy == nil {
		return nil
	}
	if strategy.PerformanceTuned {
		return nil
	}
	mode := effectiveCalibrationMode(req)
	if mode == calibrateOff {
		return nil
	}
	if mode == calibrateAuto && (req.Benchmark || req.WorkerBenchmark) {
		// One-shot benchmark commands measure the requested baseline; recursively
		// benchmarking optimizer candidates first would make their output
		// non-reproducible. Explicit maintenance mode may still request it.
		return nil
	}
	// An unchanged verified config is already the serving decision. Automatic
	// mode must not schedule another challenger load on top of it: the Qwen3.8
	// 27B and Flash-Next relaunches reused the config and then still paid for
	// a baseline, a challenger, and a restore. Explicit --calibrate on remains
	// a maintenance sweep.
	if mode == calibrateAuto && strategy.VerifiedConfigReused {
		return nil
	}
	scope := calibrationScope(req, model, be, caps, strategy)
	scopeKey := scope.String()
	candidates := calibrationCandidates(req, cfg, model, be, caps, strategy)
	if len(rejected) > 0 && rejected[0] != nil {
		candidates = filterCalibrationCandidates(candidates, rejected[0])
	}
	if len(candidates) < 2 {
		return nil
	}
	var cachedDecision *placement.CalibrationDecision
	decision, loadErr := placement.LoadCalibrationDecision(cfg.CacheDir, scopeKey)
	if loadErr != nil {
		explainCalibrationMiss(cfg.CacheDir, model, scope)
	}
	if loadErr == nil {
		cachedDecision = decision
		// A reusable recorded decision (including "default won") makes the
		// controller finite. A merely screened explicit result is intentionally
		// not reusable by auto mode and therefore must not suppress the core
		// workflow search that can promote complete evidence. Likewise, a named
		// winner that no longer exists in the deterministic candidate set cannot
		// block a fresh bounded search.
		reusable := mode == calibrateOn || decision.AutomaticEligible()
		if reusable && decision.Winner == "default" {
			return nil
		}
		if reusable {
			for _, candidate := range candidates {
				if candidate.Name == decision.Winner {
					return nil
				}
			}
		}
	}
	budget := calibrationBudgetFor(mode)
	if mode == calibrateAuto {
		candidates = automaticCalibrationFinalistPlan(req, cfg, model, be, caps, candidates)
	} else {
		// Explicit maintenance is the scientific sweep. Batch search can emit
		// dozens of coordinates before slot count is appended; without family
		// ordering the nine-load budget never reached p1/p2/p4 at all.
		candidates = prioritizeParallelCalibrationCurve(candidates)
	}
	if len(candidates) < 2 {
		return nil
	}
	// Compare negative admission evidence with the finalist that automatic mode
	// will actually load, not the first raw candidate. The finalist planner can
	// reorder the calculated set, and comparing before that step caused the same
	// failed argv to be retried on every launch. The decision records the
	// calculated finalist of the plan it searched, so a finalist redirected
	// after the baseline measurement still covers this identical plan.
	if mode == calibrateAuto && cachedDecision != nil &&
		cachedDecision.SuppressesAutomaticSearch(candidates[1].Name, placement.CalibrationStrategyFingerprint(candidates[1].Strategy)) {
		return nil
	}
	if len(candidates) > budget.MaxCandidates {
		candidates = candidates[:budget.MaxCandidates]
	}
	return candidates
}

// prioritizeParallelCalibrationCurve guarantees the bounded maintenance plan
// observes the useful power-of-two scheduler curve before spending the rest of
// its load budget on dense batch coordinates. Every candidate remains in the
// result; this changes experiment order, not feasibility or promotion policy.
func prioritizeParallelCalibrationCurve(candidates []placement.CalibrationCandidate) []placement.CalibrationCandidate {
	if len(candidates) < 2 {
		return candidates
	}
	out := make([]placement.CalibrationCandidate, 0, len(candidates))
	out = append(out, candidates[0])
	used := make([]bool, len(candidates))
	used[0] = true
	for _, want := range []int{1, 2, 4, 8} {
		for i := 1; i < len(candidates); i++ {
			candidate := candidates[i]
			if used[i] || !strings.HasPrefix(candidate.Name, "parallel-") ||
				candidate.Strategy == nil || candidate.Strategy.Parallel != want {
				continue
			}
			out = append(out, candidate)
			used[i] = true
			break
		}
	}
	for i := 1; i < len(candidates); i++ {
		if !used[i] {
			out = append(out, candidates[i])
		}
	}
	return out
}

// filterCalibrationCandidates removes only challengers. Candidate zero is the
// currently serving baseline and must always remain available for measurement
// and restoration. This lets a recovered launch continue into the performance
// lane without ever retrying an argv already disproved in the same lifecycle.
func filterCalibrationCandidates(candidates []placement.CalibrationCandidate, rejected func(*placement.Strategy) bool) []placement.CalibrationCandidate {
	if len(candidates) < 2 || rejected == nil {
		return candidates
	}
	out := make([]placement.CalibrationCandidate, 0, len(candidates))
	out = append(out, candidates[0])
	for _, candidate := range candidates[1:] {
		if candidate.Strategy == nil || rejected(candidate.Strategy) {
			continue
		}
		out = append(out, candidate)
	}
	return out
}

// automaticCalibrationFinalistPlan reduces the calculated candidate set to the
// stable baseline plus one live finalist. The placement package first rejects
// candidates that do not fit its common device/host ledger and orders the rest
// with a topology-aware relative performance model. Existing exact allocation
// evidence wins ties because it can skip an otherwise speculative admission;
// the live agent benchmark remains the only authority that can promote a win.
func automaticCalibrationFinalistPlan(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities, candidates []placement.CalibrationCandidate) []placement.CalibrationCandidate {
	if len(candidates) < 2 {
		return candidates
	}
	candidates = automaticWorkloadCandidateSet(req, candidates)
	if len(candidates) < 2 {
		return candidates
	}
	cacheDir := ""
	if cfg != nil {
		cacheDir = cfg.CacheDir
	}
	opts := placementOptionsFromRequest(req, model, be, cacheDir)
	candidates = placement.AnalyzeCandidateFrontier(caps, model, opts, candidates)
	if len(candidates) > 0 && candidates[0].Strategy != nil &&
		(candidates[0].Strategy.Residency == placement.ResidencyNonResident ||
			candidates[0].Strategy.Residency == placement.ResidencyCPUResident) {
		// Required mmap/dense CPU offload is the last-resort fit lane, and a
		// CPU-only plan keeps the same baseline-only lane. Its stable
		// baseline may collect evidence, but ordinary launch must not pay another
		// very long load to chase a low-confidence performance estimate. An
		// explicit --calibrate on maintenance run remains available.
		return candidates[:1]
	}
	ranked := candidates
	if len(candidates) > 0 && candidates[0].Strategy != nil &&
		candidates[0].Strategy.Residency == placement.ResidencyTight &&
		candidates[0].Strategy.ResourceLedger != nil &&
		candidates[0].Strategy.ResourceLedger.Exact {
		// Tight launches keep the allocation-proven shape, except a denser
		// GPU-expert pack may still be live-tested so a too-conservative baseline
		// can recover. Topology reshuffles remain calculated-only. Without an
		// exact ledger the launch is merely unmeasured, not proven tight.
		if tight := placement.TightLiveCandidates(candidates); len(tight) >= 2 {
			ranked = tight
		} else {
			return candidates[:1]
		}
	} else {
		feasible := make([]placement.CalibrationCandidate, 0, len(candidates))
		if len(candidates) > 0 {
			feasible = append(feasible, candidates[0])
		}
		for _, candidate := range candidates[1:] {
			if candidate.Estimate.Feasible || candidate.Estimate.NeedsAdmission {
				feasible = append(feasible, candidate)
			}
		}
		if len(feasible) >= 2 {
			ranked = feasible
		}
	}
	// An estimated miss is not a product gate on a roomy launch. Contained
	// admission remains the fail-closed proof.
	return selectAutomaticCalibrationAdmissionPlan(ranked, func(strategy *placement.Strategy) bool {
		return strategy != nil && strategy.ResourceLedger != nil &&
			strategy.ResourceLedger.Exact && strategy.ResourceLedger.Fits
	}, calibrationAutoMaxCandidates)
}

// automaticWorkloadCandidateSet removes slot-width experiments that cannot
// serve another runnable request in the declared workload. An idle llama.cpp
// slot does not speed an active sequence; it only consumes sequence state and
// divides the guaranteed context window. Keep the serving baseline and every
// non-slot coordinate so a configured wider baseline can still be compared
// with the useful p1/p2 curve. Explicit maintenance retains the full p1..p8
// experiment set through its separate path.
func automaticWorkloadCandidateSet(req *launchRequest, candidates []placement.CalibrationCandidate) []placement.CalibrationCandidate {
	if len(candidates) < 2 || candidates[0].Strategy == nil {
		return candidates
	}
	demand := max(1, requestWorkloadConcurrency(req))
	baselineParallel := max(1, candidates[0].Strategy.Parallel)
	out := make([]placement.CalibrationCandidate, 0, len(candidates))
	out = append(out, candidates[0])
	for _, candidate := range candidates[1:] {
		if candidate.Strategy != nil {
			parallel := max(1, candidate.Strategy.Parallel)
			if parallel != baselineParallel && parallel > demand {
				continue
			}
		}
		out = append(out, candidate)
	}
	return out
}

// selectAutomaticCalibrationAdmissionPlan keeps one calculated primary plus a
// short sequence of already-ranked fallbacks. runCalibration stops after the
// first challenger that both starts exactly and completes its measurement, so
// these extra entries increase admission robustness without turning ordinary
// launch into a successful-candidate sweep.
func selectAutomaticCalibrationAdmissionPlan(candidates []placement.CalibrationCandidate, hasExactAllocation func(*placement.Strategy) bool, limit int) []placement.CalibrationCandidate {
	if len(candidates) < 2 || limit < 2 {
		return candidates
	}
	primary := selectAutomaticCalibrationFinalist(candidates, hasExactAllocation)
	if len(primary) < 2 {
		return primary
	}
	out := make([]placement.CalibrationCandidate, 0, min(limit, len(candidates)))
	out = append(out, candidates[0], primary[1])
	// If the predicted primary is a batch/topology coordinate, keep one legal
	// slot-count fallback in the bounded admission ladder. This is especially
	// important after a high-ubatch candidate fails: retrying two more members
	// of the same family teaches nothing about aggregate agent throughput.
	if !strings.HasPrefix(primary[1].Name, "parallel-") && len(out) < limit {
		for _, candidate := range candidates[1:] {
			if strings.HasPrefix(candidate.Name, "parallel-") {
				out = append(out, candidate)
				break
			}
		}
	}
	// Fill the remaining slots with a coordinate nobody has tried yet before
	// falling back to another rung of a family already represented. This is the
	// same reasoning the parallel case above states, applied to every lever
	// rather than only to slot count.
	//
	// Without it the ladder degenerates whenever the generator offers several
	// rungs of the predicted family. Measured on Qwen3.8-Flash-Next: the
	// frontier calculated five candidates including two topology shapes, the
	// automatic set keeps four, and all three challenger slots went to
	// ubatch-2048, ubatch-1024 and ubatch-512. All three were refused for the
	// same reason on the same device, and no topology shape was ever admitted.
	for _, preferNewFamily := range []bool{true, false} {
		for _, candidate := range candidates[1:] {
			if len(out) >= limit {
				break
			}
			if selectedCalibrationCandidate(out[1:], candidate) {
				continue
			}
			if preferNewFamily && selectedCalibrationFamily(out[1:], candidate) {
				continue
			}
			out = append(out, candidate)
		}
	}
	return out
}

// calibrationLeverFamilies names every coordinate a candidate moves, read from
// the generator's own naming. Candidates sharing a coordinate are
// near-duplicates for admission: when one cannot be admitted the next usually
// cannot either, and measuring a second says nothing about a different
// bottleneck.
//
// The generator names candidates as key-value runs, so a new key is a
// non-numeric token that follows a value: "batch-1024-ubatch-512" moves both
// batch and ubatch. Taking only the leading token would call that one "batch"
// and treat it as unrelated to "ubatch-512", which is exactly the pairing the
// spreading is meant to avoid. Descriptive tails are not keys — in
// "topology-balanced-012" and "moe-owner-1" the second token follows a key
// rather than a value, so the families are "topology" and "moe".
//
// Qwen3.8-Flash-Next never exposed this: its frontier produced five candidates
// with simple names. Qwen3.8-27B produces twenty-seven, including the compound
// form.
func calibrationLeverFamilies(name string) []string {
	parts := strings.Split(name, "-")
	if len(parts) == 0 || parts[0] == "" {
		return []string{name}
	}
	families := []string{parts[0]}
	for i := 1; i < len(parts); i++ {
		if isNumericToken(parts[i]) || !isNumericToken(parts[i-1]) {
			continue
		}
		families = append(families, parts[i])
	}
	return families
}

func isNumericToken(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if r < '0' || r > '9' {
			return false
		}
	}
	return true
}

func selectedCalibrationCandidate(selected []placement.CalibrationCandidate, candidate placement.CalibrationCandidate) bool {
	for _, s := range selected {
		if s.Name == candidate.Name {
			return true
		}
	}
	return false
}

// selectedCalibrationFamily reports whether any coordinate this candidate moves
// is already represented in the ladder. Overlap is the right relation rather
// than equality: "batch-1024-ubatch-512" shares ubatch with "ubatch-512" and
// would be refused for the same reason on the same device.
func selectedCalibrationFamily(selected []placement.CalibrationCandidate, candidate placement.CalibrationCandidate) bool {
	families := calibrationLeverFamilies(candidate.Name)
	for _, s := range selected {
		for _, taken := range calibrationLeverFamilies(s.Name) {
			for _, family := range families {
				if taken == family {
					return true
				}
			}
		}
	}
	return false
}

func selectAutomaticCalibrationFinalist(candidates []placement.CalibrationCandidate, hasExactAllocation func(*placement.Strategy) bool) []placement.CalibrationCandidate {
	if len(candidates) < 2 {
		return candidates
	}
	if hasExactAllocation != nil {
		bestCost := candidates[1].Estimate.AgentCost
		for _, candidate := range candidates[1:] {
			candidateCost := candidate.Estimate.AgentCost
			withinEstimateTie := bestCost <= 0 || candidateCost <= 0 ||
				candidateCost <= bestCost*(1+calibrationAdvisorTiePct/100)
			if withinEstimateTie && hasExactAllocation(candidate.Strategy) {
				return []placement.CalibrationCandidate{candidates[0], candidate}
			}
		}
	}
	// No alternate shares exact allocation evidence yet. The candidate generator
	// has already run every option through a complete placement computation and
	// orders nearest coordinate changes first, so validate only its first
	// calculated finalist. Contained admission remains the fail-closed proof.
	return []placement.CalibrationCandidate{candidates[0], candidates[1]}
}

// applyCalibrationDecision returns the strategy to serve with when a prior
// calibration decision exists for this scope. The winner is re-derived by name
// from the deterministic candidate generator rather than deserialized, so the
// full placement (KV placement, main GPU, split) is reproduced exactly and can
// never be a partial overlay. Context, batch, and slots always come from the
// current request. Returns the input strategy unchanged when no decision
// applies or the winner's candidate no longer exists for this hardware.
func applyCalibrationDecision(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities, strategy *placement.Strategy) *placement.Strategy {
	if req == nil || cfg == nil || model == nil || be == nil || caps == nil || strategy == nil {
		return strategy
	}
	if req.Calibrate == calibrateOff {
		return strategy
	}
	// --no-cached-config is the escape hatch for a stale cached decision: do not
	// re-apply a measured calibration winner to this launch either.
	if req.NoCachedConfig {
		return strategy
	}
	// The decision was measured after the Claude slot/fairness baseline was
	// finalized. Reproduce that same base before deriving its scope key; looking
	// up against placement's cold 4096/512 pair can never find a decision saved
	// under the effective 128/128 workload. A returned batch candidate carries
	// BatchTuned, so later idempotent slot adjustment preserves the measured win.
	claudeCodeSlotAdjust(strategy, model, req.ClaudeCode, req.ParallelSet, req.BatchSizeSet, req.UBatchSizeSet)
	scopeKey := calibrationScopeKey(req, model, be, caps, strategy)
	decision, err := placement.LoadCalibrationDecision(cfg.CacheDir, scopeKey)
	if err != nil || decision.Winner == "" {
		return strategy
	}
	mode := effectiveCalibrationMode(req)
	if mode != calibrateOn && !decision.AutomaticEligible() {
		return strategy
	}
	if decision.Winner == "default" {
		strategy.PerformanceTuned = true
		attachOptimizationEvidence(strategy, decision)
		req.AppliedCalibration = decision
		printOptimizationReuse(decision)
		return strategy
	}
	for _, cand := range calibrationCandidates(req, cfg, model, be, caps, strategy) {
		if cand.Name == decision.Winner {
			req.CalibrationScreened = !decision.AutomaticEligible()
			cand.Strategy.PerformanceTuned = true
			attachOptimizationEvidence(cand.Strategy, decision)
			req.AppliedCalibration = decision
			printOptimizationReuse(decision)
			return cand.Strategy
		}
	}
	return strategy
}

// attachOptimizationEvidence copies the finite recorded search onto the serving
// strategy so later launches and dry-runs explain the same settled boundary
// instead of re-analyzing a one-candidate placeholder.
func attachOptimizationEvidence(strategy *placement.Strategy, decision *placement.CalibrationDecision) {
	if strategy == nil || decision == nil {
		return
	}
	if decision.ExploredBoundary != nil {
		strategy.OptimizationBoundary = decision.ExploredBoundary
	}
	if strategy.Residency == "" && decision.BaselineResidency != "" {
		strategy.Residency = decision.BaselineResidency
	}
	if strategy.OptimizationBottleneck == "" && decision.BaselineBottleneck != "" {
		strategy.OptimizationBottleneck = decision.BaselineBottleneck
	}
}

func printOptimizationReuse(decision *placement.CalibrationDecision) {
	if decision == nil || decision.Winner == "" {
		return
	}
	label := "optimize"
	if decision.ValidationLevel == placement.CalibrationValidationScreened {
		label = "calibrate"
	}
	outcome := decision.FinalistOutcome
	if outcome == "" {
		if decision.Winner == "default" {
			outcome = "baseline-won"
		} else {
			outcome = "promoted"
		}
	}
	explored := ""
	if b := decision.ExploredBoundary; b != nil {
		explored = fmt.Sprintf("; explored %d candidates (%d feasible, %d need memory admission), batch %d..%d, ubatch %d..%d, parallel %d..%d",
			b.CandidateCount, b.FeasibleCount, b.UnmeasuredCount, b.MinBatch, b.MaxBatch, b.MinUBatch, b.MaxUBatch, b.MinParallel, b.MaxParallel)
	}
	measured := ""
	if decision.MeasuredAt != "" {
		measured = ", measured " + decision.MeasuredAt
	}
	fmt.Printf("[%s] reusing %s %s (%s%s, agent workload %.2fs vs default %.2fs%s)\n",
		label, decision.ValidationLevel, decision.Winner, outcome, measured,
		decision.WinnerTurnTimeS, decision.DefaultTurnTimeS, explored)
}

// explainServingOptimization annotates the strategy that launch/dry-run will
// actually serve. A cached winner already carries its recorded boundary; a cold
// estimate may compute the full frontier for inspectability, but that ranking
// never replaces a measured winner with an unbenchmarked neighbor.
func explainServingOptimization(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities, strategy *placement.Strategy, fullFrontier bool) *placement.Strategy {
	if strategy == nil {
		return nil
	}
	if strategy.OptimizationBoundary != nil && (!fullFrontier || strategy.PerformanceTuned) {
		return strategy
	}
	cacheDir := ""
	if cfg != nil {
		cacheDir = cfg.CacheDir
	}
	opts := placementOptionsFromRequest(req, model, be, cacheDir)
	if fullFrontier && !strategy.PerformanceTuned {
		frontier := calibrationCandidates(req, cfg, model, be, caps, strategy)
		if len(frontier) == 0 {
			frontier = []placement.CalibrationCandidate{{Name: "default", Strategy: strategy}}
		}
		frontier = placement.AnalyzeCandidateFrontier(caps, model, opts, frontier)
		if len(frontier) > 0 && frontier[0].Strategy != nil {
			return frontier[0].Strategy
		}
		return strategy
	}
	if strategy.OptimizationBoundary != nil {
		return strategy
	}
	analyzed := placement.AnalyzeCandidateFrontier(caps, model, opts, []placement.CalibrationCandidate{{Name: "default", Strategy: strategy}})
	if len(analyzed) > 0 && analyzed[0].Strategy != nil {
		return analyzed[0].Strategy
	}
	return strategy
}

// recomputeAndApplyCalibration re-derives placement from current evidence and
// re-applies the cached calibration winner on top, so a corrective recompute
// never replaces the applied winner with an unbenchmarked estimate. Mirror of
// the computeStrategy path in main(); SkipPlacementCache and CacheFile are
// caller-managed because a mid-retry placement is never persisted.
func recomputeAndApplyCalibration(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities, s *placement.Strategy) *placement.Strategy {
	return applyCalibrationDecision(req, cfg, model, be, caps, s)
}

// calibrationScopeKey builds the opaque cache key for this launch shape. It
// mirrors placement.NewCalibrationScopeKey on the request's resolved options so
// a decision is valid only for the exact model + backend + hardware + workload
// + runtime knobs it was measured under.
func calibrationCandidates(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities, strategy *placement.Strategy) []placement.CalibrationCandidate {
	cacheDir := ""
	if cfg != nil {
		cacheDir = cfg.CacheDir
	}
	opts := placementOptionsFromRequest(req, model, be, cacheDir)
	candidates := placement.CalibrationCandidates(caps, model, strategy, opts)
	if req == nil || req.ForceMMap || len(candidates) < 2 {
		return candidates
	}
	// Do not stop a resident server and then ask for a new disk-paging policy
	// halfway through calibration. An mmap-dependent alternate is eligible only
	// when the user approved mmap on the original command line or launch prompt.
	out := candidates[:1]
	for _, cand := range candidates[1:] {
		if cand.Strategy != nil && !cand.Strategy.MMapRequired {
			out = append(out, cand)
		}
	}
	return out
}

func calibrationScopeKey(req *launchRequest, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities, strategy *placement.Strategy) string {
	return calibrationScope(req, model, be, caps, strategy).String()
}

func calibrationScope(req *launchRequest, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities, strategy *placement.Strategy) placement.CalibrationScopeKey {
	opts := placementOptionsFromRequest(req, model, be, "")
	key := placement.NewCalibrationScopeKey(model, caps, opts, strategy)
	key.AdmissionRows = admissionRowsScope(be, caps)
	key.PowerProfile = amdPowerProfileScope(req)
	return key
}

// scopedCalibrationDecision records the scope components beside the hash.
func scopedCalibrationDecision(scope placement.CalibrationScopeKey, model *placement.ModelProfile, defaultResult *benchmark.Result, best calibrationMeasurement) *placement.CalibrationDecision {
	decision := newCalibrationDecision(scope.String(), model, defaultResult, best)
	if decision != nil {
		decision.Scope = &scope
	}
	return decision
}

// explainCalibrationMiss says why this launch has no reusable decision when an
// earlier launch of the same model recorded one: the optimizer is about to
// repeat, and the changed scope component is the reason.
func explainCalibrationMiss(cacheDir string, model *placement.ModelProfile, scope placement.CalibrationScopeKey) {
	if model == nil {
		return
	}
	file, differing := placement.ExplainCalibrationScopeMiss(cacheDir, placement.CalibrationModelBasename(model.Path), scope)
	if file == "" {
		return
	}
	if len(differing) == 0 {
		fmt.Printf("[optimize] no reusable decision for this scope although %s has identical components\n", file)
		return
	}
	fmt.Printf("[optimize] no decision for this scope; %s was recorded with different %s\n", file, strings.Join(differing, ", "))
}

type calibrationMeasurement struct {
	Name     string
	Strategy *placement.Strategy
	Args     []string
	Result   *benchmark.Result
	Score    float64
}

func exactCalibrationCandidate(candidateArgs, measuredArgs []string) bool {
	return formatCommand(candidateArgs) == formatCommand(measuredArgs)
}

func validCalibrationResult(result *benchmark.Result) bool {
	if result == nil || result.GenTPS <= 0 || result.PromptTPS <= 0 || result.GenTokens <= 0 || result.PromptTokens <= 0 {
		return false
	}
	if math.IsNaN(result.GenTPS) || math.IsInf(result.GenTPS, 0) ||
		math.IsNaN(result.PromptTPS) || math.IsInf(result.PromptTPS, 0) {
		return false
	}
	if result.AgentSamples > 0 {
		return result.MixedGenTokens > 0 && result.MixedGenTPS > 0 &&
			result.AgentSamples >= 2 && result.AgentTurnTimeS > 0 && result.AgentTurnMaxS > 0 &&
			result.AgentScenarioTimeS > 0 && result.AgentScenarioMaxS > 0 && result.AgentPromptBytes > 0 &&
			result.AgentCachedTokens > 0 && result.AgentNewPromptTokens > 0 &&
			!math.IsNaN(result.MixedGenTPS) && !math.IsInf(result.MixedGenTPS, 0)
	}
	return result.GenTimeS > 0 && !math.IsNaN(result.GenTimeS) && !math.IsInf(result.GenTimeS, 0)
}

func automaticCalibrationEvidenceValid(decision *placement.CalibrationDecision) bool {
	if decision == nil {
		return false
	}
	// A baseline copied into the winner fields after every challenger failed is
	// useful stability evidence, but it is not comparative performance evidence.
	// Require an actually measured challenger before automatic launch may call
	// either that challenger or the baseline a workflow winner.
	challengerMeasured := decision.Finalist != "" &&
		(decision.FinalistOutcome == "promoted" || decision.FinalistOutcome == "baseline-won")
	return challengerMeasured &&
		decision.DefaultAgentSamples >= 2 && decision.WinnerAgentSamples >= 2 &&
		decision.DefaultTurnTimeS > 0 && decision.WinnerTurnTimeS > 0 &&
		decision.DefaultTurnMaxS > 0 && decision.WinnerTurnMaxS > 0 &&
		decision.AgentPromptBytes > 0 &&
		decision.DefaultCachedTokens > 0 && decision.WinnerCachedTokens > 0 &&
		decision.DefaultNewPromptTokens > 0 && decision.WinnerNewPromptTokens > 0 &&
		decision.DefaultMixedTPS > 0 && decision.WinnerMixedTPS > 0
}

func automaticCalibrationAdmissionEvidenceValid(decision *placement.CalibrationDecision) bool {
	if decision == nil {
		return false
	}
	// This state records only an exact admission failure. A benchmark timeout,
	// malformed response, incomplete workload, or untested estimate must retry
	// later rather than becoming a permanent negative result.
	return decision.Winner == "default" &&
		decision.Finalist != "" &&
		decision.FinalistOutcome == "unavailable" &&
		decision.FinalistFailureClass != "" &&
		decision.FinalistFailureReason != ""
}

type unmeasuredSearchOutcome int

const (
	// searchRetry keeps the search retryable: nothing stable was learned.
	searchRetry unmeasuredSearchOutcome = iota
	// searchBudgetBound records a bounded attempt: the elapsed budget cut the
	// search off, and the next launch would repeat it identically.
	searchBudgetBound
	// searchAdmissionOnly records that the finalist failed exact admission.
	searchAdmissionOnly
)

// classifyUnmeasuredSearch decides what a search that measured no challenger
// may record. Only exact admission failures are stable negative evidence; a
// candidate that started and then timed out or returned incomplete data stays
// retryable, unless the controller's own budget cut the search off, which
// repeats identically and so is recorded as a bounded attempt. That includes a
// refused finalist whose fallback ran out of time (MiniMax-M3, 2026-09-23).
func classifyUnmeasuredSearch(mode string, budgetExhausted, stableAdmissionFailed, admissionInconclusive, exactCandidateStarted bool) unmeasuredSearchOutcome {
	if budgetExhausted && mode == calibrateAuto {
		return searchBudgetBound
	}
	if !stableAdmissionFailed || admissionInconclusive || exactCandidateStarted {
		return searchRetry
	}
	return searchAdmissionOnly
}

// errCalibrationBudgetExhausted marks a measurement cut off by the
// controller's elapsed-time budget rather than by the candidate itself.
var errCalibrationBudgetExhausted = errors.New("calibration elapsed-time budget exhausted")

// markFinalistUnmeasured records a budget-bound finalist, counting attempts
// across launches for the same finalist so the retry is bounded.
func markFinalistUnmeasured(pending, prev *placement.CalibrationDecision) {
	pending.Winner = "default"
	pending.FinalistOutcome = placement.FinalistOutcomeUnmeasured
	pending.FinalistFailureClass = "elapsed-budget"
	pending.FinalistFailureReason = "the finalist could not be measured within the calibration elapsed-time budget"
	pending.FinalistAttempts = 1
	if prev != nil && prev.Finalist == pending.Finalist && prev.FinalistOutcome == placement.FinalistOutcomeUnmeasured {
		pending.FinalistAttempts = prev.FinalistAttempts + 1
	}
}

func unmeasuredFinalistEvidenceValid(decision *placement.CalibrationDecision) bool {
	return decision != nil && decision.Winner == "default" && decision.Finalist != "" &&
		decision.FinalistOutcome == placement.FinalistOutcomeUnmeasured && decision.FinalistAttempts > 0
}

// degradedBaselinePersistable reports whether a pending automatic decision may
// be kept although the served profile is degraded rather than active. Only a
// baseline winner qualifies, and only on a profile that answered the functional
// canary: nothing new is promoted, so the unprovable cache gate does not
// matter, while throwing the decision away makes every launch repeat the same
// search (invariant 10). A challenger winner still needs the full gates.
func degradedBaselinePersistable(mode string, decision *placement.CalibrationDecision, functional bool) bool {
	if mode != calibrateAuto || !functional || decision == nil || decision.Winner != "default" {
		return false
	}
	return automaticCalibrationEvidenceValid(decision) ||
		automaticCalibrationAdmissionEvidenceValid(decision) ||
		unmeasuredFinalistEvidenceValid(decision)
}

func exactAdmissionFailureEvidence(err error) (string, string) {
	var failure *exactAdmissionFailure
	if !errors.As(err, &failure) || failure == nil {
		return "", ""
	}
	return string(failure.class), failure.Error()
}

func calibrationTurnTime(result *benchmark.Result) float64 {
	if result == nil {
		return 0
	}
	if result.AgentWorkloadTimeS > 0 {
		return result.AgentWorkloadTimeS
	}
	if result.AgentScenarioTimeS > 0 {
		return result.AgentScenarioTimeS
	}
	if result.AgentSamples > 0 {
		return result.AgentTurnTimeS
	}
	// Runner.Run's generation request includes both prompt ingestion and decode,
	// so its request wall time is already the end-to-end serial turn. Adding the
	// separate prefill probe would double-count prompt work.
	return result.GenTimeS
}

// calibrationWorstWorkloadTime compares confirmation samples at the same
// requested agent concurrency. Raw per-wave latency is not comparable across
// slot widths because a wider server intentionally performs more work in each
// wave.
func calibrationWorstWorkloadTime(result *benchmark.Result) float64 {
	if result == nil {
		return 0
	}
	if result.AgentWorkloadMaxS > 0 {
		return result.AgentWorkloadMaxS
	}
	if result.AgentScenarioMaxS > 0 {
		return result.AgentScenarioMaxS
	}
	worst := result.AgentTurnMaxS
	if worst <= 0 {
		return 0
	}
	lanes := max(1, result.AgentWorkloadLanes)
	active := max(1, result.Parallel)
	if active > lanes {
		active = lanes
	}
	waves := (lanes + active - 1) / active
	return worst * float64(waves)
}

// calibrationScore is a direct relative workflow-time objective: baseline
// cold-ingest-plus-append wall time divided by the candidate's identical
// scenario. Throughput remains visible for diagnosis and tie-breaking but
// cannot outweigh a slower user-visible workflow.
func calibrationScore(result, baseline *benchmark.Result) float64 {
	if !validCalibrationResult(result) || !validCalibrationResult(baseline) {
		return 0
	}
	if (result.AgentSamples > 0) != (baseline.AgentSamples > 0) ||
		result.AgentWorkloadLanes != baseline.AgentWorkloadLanes ||
		(result.AgentSamples > 0 && (result.AgentPromptBytes != baseline.AgentPromptBytes || result.GenTokens != baseline.GenTokens)) {
		return 0
	}
	baseTime, resultTime := calibrationTurnTime(baseline), calibrationTurnTime(result)
	if baseTime <= 0 || resultTime <= 0 {
		return 0
	}
	return baseTime / resultTime
}

func calibrationCandidateBetter(candidate, current calibrationMeasurement) bool {
	if math.IsNaN(candidate.Score) || math.IsInf(candidate.Score, 0) ||
		math.IsNaN(current.Score) || math.IsInf(current.Score, 0) ||
		candidate.Score <= 0 || current.Score <= 0 ||
		candidate.Score <= current.Score*(1+calibrationMinImprovementPct/100) {
		return false
	}
	if candidate.Result != nil && current.Result != nil {
		floor := 1 - calibrationMaxPhaseRegressionPct/100
		for _, phase := range [][2]float64{
			{candidate.Result.PromptTPS, current.Result.PromptTPS},
			{candidate.Result.GenTPS, current.Result.GenTPS},
			{candidate.Result.MixedGenTPS, current.Result.MixedGenTPS},
		} {
			if phase[1] > 0 && phase[0] < phase[1]*floor {
				return false
			}
		}
	}
	if candidate.Result != nil && current.Result != nil && candidate.Result.AgentSamples > 0 {
		// The mean must win beyond the noise floor and the slower confirmation
		// sample must not regress. This prevents one lucky append from winning.
		return calibrationWorstWorkloadTime(candidate.Result) <= calibrationWorstWorkloadTime(current.Result)
	}
	return true
}

// calibrationSideEffects are the process, clock and workload effects of
// runCalibration. Tests replace them to drive the controller through time
// without processes or GPUs; runCalibration reads them once per call.
type calibrationSideEffects struct {
	now             func() time.Time
	waitIdleSlots   func(*benchmark.Runner) bool
	probePrefill    func(*benchmark.Runner) (benchmark.PrefillProbe, error)
	runWorkload     func(r *benchmark.Runner, slots, lanes int) (*benchmark.Result, error)
	oracleAvailable func(be *backendInfo, model *placement.ModelProfile) bool
	prescreen       func(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, be *backendInfo, caps, resourceBaseline *detect.Capabilities, strategy *placement.Strategy, args []string) (bool, string, string)
	stopAndWait     func(p *server.Process, label string, baseline *detect.Capabilities, timeout time.Duration) bool
	startExact      func(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, strategy *placement.Strategy, be *backendInfo, caps *detect.Capabilities, args []string, timeout time.Duration, recovery *launchMemoryRecovery) (*server.Process, *placement.Strategy, []string, error)
	restart         func(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, strategy *placement.Strategy, be *backendInfo, caps *detect.Capabilities, args []string, window time.Duration, recovery *launchMemoryRecovery) (*server.Process, *placement.Strategy, []string)
	// directFinalist is the phase-directed finalist selector; nil means
	// bottleneckDirectedCalibrationFinalist. A seam for tests only.
	directFinalist func(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities, strategy *placement.Strategy, diagnosis placement.WorkloadBottleneck, recovery *launchMemoryRecovery) (placement.CalibrationCandidate, bool)
}

var calibrationEffects = calibrationSideEffects{
	now:           time.Now,
	waitIdleSlots: (*benchmark.Runner).WaitForIdleSlots,
	probePrefill:  (*benchmark.Runner).ProbeAgentPrefill,
	runWorkload:   (*benchmark.Runner).RunAgentWorkload,
	oracleAvailable: func(be *backendInfo, model *placement.ModelProfile) bool {
		return be != nil && model != nil && findFitParamsBin(be.Path, model.ModelArch) != ""
	},
	prescreen:   prescreenCalibrationCandidate,
	stopAndWait: stopCalibrationProcessAndWait,
	startExact:  startLaunchExactAdmission,
	restart:     restartPlacement,
}

func boundedCalibrationTimeout(configured, remaining time.Duration) time.Duration {
	if configured <= 0 || configured > remaining {
		return remaining
	}
	return configured
}

// runCalibration measures each candidate placement/runtime pair with a live
// workload benchmark and returns the strategy to actually serve with. Automatic
// mode walks a bounded ladder even for very large models, but a
// start/failure/elapsed budget makes the controller finite. The optional support
// optimizer only sees typed, already-measured candidates after every main-model
// process has stopped.
//
// The decision is returned pending: the caller persists it only after the
// winner passes the normal functional/cache/profile lifecycle and becomes
// active. A benchmark alone must never become last-known-good state.
func runCalibration(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities, strategy *placement.Strategy, serverArgs []string, timeout time.Duration, p *server.Process, memoryRecovery *launchMemoryRecovery, resourceBaseline *detect.Capabilities, planned ...[]placement.CalibrationCandidate) (*server.Process, *placement.Strategy, []string, *placement.CalibrationDecision) {
	candidates := []placement.CalibrationCandidate(nil)
	if len(planned) > 0 {
		candidates = planned[0]
	} else {
		candidates = calibrationPlan(req, cfg, model, be, caps, strategy)
	}
	if len(candidates) < 2 {
		return p, strategy, serverArgs, nil
	}
	// The planned finalist, before any telemetry- or phase-directed swap below;
	// decisions record it so the next identical plan is recognised.
	calculatedFinalist := candidates[1].Name
	calculatedFingerprint := placement.CalibrationStrategyFingerprint(candidates[1].Strategy)
	mode := effectiveCalibrationMode(req)
	budget := calibrationBudgetFor(mode)
	scope := calibrationScope(req, model, be, caps, strategy)
	scopeKey := scope.String()
	fx := calibrationEffects
	// One deadline for the whole experiment; restoration may exceed it only by
	// the separately reported emergency policy (restoreService). The serving
	// baseline's own measurement is not cut off (see bench), so while it
	// serves the launch may take max(deadline, baseline measurement) before
	// the emergency window.
	exp := newCalibrationExperiment(budget.MaxElapsed, restartAdmissionWindow(model), fx.now)
	if mode == calibrateAuto {
		fmt.Printf("[optimize] measuring the live baseline plus one successful calculated challenger (up to %d contained admissions, elapsed budget=%s)\n",
			max(1, len(candidates)-1), budget.MaxElapsed)
		printOptimizationSummary("optimize", candidates[0].Strategy, false)
		finalist := candidates[1]
		relative := 0.0
		if candidates[0].Estimate.AgentCost > 0 && finalist.Estimate.AgentCost > 0 &&
			!math.IsInf(candidates[0].Estimate.AgentCost, 0) && !math.IsInf(finalist.Estimate.AgentCost, 0) {
			relative = candidates[0].Estimate.AgentCost / finalist.Estimate.AgentCost
		}
		fmt.Printf("[optimize] calculated finalist %s: predicted relative %.3f, bottleneck %s, confidence %s; live agent workflows decide\n",
			finalist.Name, relative, finalist.Estimate.Bottleneck, finalist.Estimate.Confidence)
	} else {
		fmt.Printf("[calibrate] explicit maintenance sweep: measuring at most %d placements (failures=%d, elapsed=%s)\n",
			budget.MaxCandidates, budget.MaxFailures, budget.MaxElapsed)
	}

	baseURL := backendBaseURL(req)
	// A pilot or earlier sample cancelled by its timeout may still be
	// prefilling (llama.cpp stops only between ubatches). Each timed step first
	// waits for idle slots outside its request timeouts but inside the
	// experiment budget, and a backend still busy at that bound is not measured.
	waitIdle := func(until time.Time) bool {
		if !until.After(fx.now()) {
			return false
		}
		return fx.waitIdleSlots(&benchmark.Runner{BaseURL: baseURL, IdleSlotWait: launchProbeIdleSlotWait, Deadline: until})
	}
	workloadLanes := requestWorkloadConcurrency(req)
	utilizationCaps, _ := runtimeGPUCapabilities(caps, req)
	agentPromptBytes := 0
	if mode == calibrateAuto {
		activeSlots := 1
		if strategy != nil && strategy.Parallel > 1 {
			activeSlots = strategy.Parallel
		}
		if activeSlots > workloadLanes {
			activeSlots = workloadLanes
		}
		// RunAgentParallel deliberately caps a bounded screen at four lanes.
		if activeSlots > 4 {
			activeSlots = 4
		}
		maxUBatch := 0
		for _, candidate := range candidates {
			if candidate.Strategy != nil && candidate.Strategy.UBatchSize > maxUBatch {
				maxUBatch = candidate.Strategy.UBatchSize
			}
		}
		var probe benchmark.PrefillProbe
		probeErr := fmt.Errorf("%w: backend still processing an earlier request", errCalibrationBudgetExhausted)
		if waitIdle(exp.deadline) {
			probeTimeout := calibrationAutoProbeTimeout
			if remaining := exp.remaining(); remaining/4 < probeTimeout {
				probeTimeout = remaining / 4
			}
			probeRunner := &benchmark.Runner{
				BaseURL: baseURL, Model: model.Basename, Timeout: probeTimeout, Deadline: exp.deadline, WorkloadID: scopeKey,
			}
			probe, probeErr = fx.probePrefill(probeRunner)
		}
		agentPromptBytes = benchmark.SuggestedAgentPromptBytes(probe, activeSlots, maxUBatch, calibrationAutoAgentWaveTarget)
		if probeErr != nil {
			fmt.Fprintf(os.Stderr, "[optimize] short prefill pilot failed (%v); using bounded %d-byte/lane fallback\n",
				probeErr, agentPromptBytes)
		} else {
			approxTokens := agentPromptBytes / 4
			if probe.PromptBytes > 0 && probe.PromptTokens > 0 {
				approxTokens = agentPromptBytes * probe.PromptTokens / probe.PromptBytes
			}
			fmt.Printf("[optimize] prefill pilot %.1f tok/s; bounded screen uses %d bytes (~%d tokens) per lane for both placements\n",
				probe.PromptTPS, agentPromptBytes, approxTokens)
		}
	}
	// bench measures the active process. A challenger passes a hard deadline
	// that leaves the restoration reserve; the serving baseline passes none,
	// since stopping its measurement early would protect nothing and only
	// lose the evidence (the loop refuses any challenger that no longer fits).
	bench := func(active *placement.Strategy, activeProcess *server.Process, deadline time.Time) (*benchmark.Result, error) {
		waitUntil := exp.deadline
		if !deadline.IsZero() && deadline.Before(waitUntil) {
			waitUntil = deadline
		}
		if waitUntil.Sub(fx.now()) <= 3*time.Second {
			return nil, errCalibrationBudgetExhausted
		}
		if !waitIdle(waitUntil) {
			return nil, fmt.Errorf("%w: backend still processing an earlier request", errCalibrationBudgetExhausted)
		}
		remaining := exp.remaining()
		if !deadline.IsZero() {
			remaining = deadline.Sub(fx.now())
		}
		if remaining <= 3*time.Second {
			return nil, errCalibrationBudgetExhausted
		}
		// Bound each request by a fraction of the remaining controller budget. The
		// agent runner issues several requests concurrently, so this is deliberately
		// a per-request guard rather than an estimate of total call count.
		requestTimeout := 5 * time.Minute
		if perRequest := remaining / 3; perRequest < requestTimeout {
			requestTimeout = perRequest
		}
		runner := &benchmark.Runner{
			BaseURL: baseURL, Model: model.Basename, Timeout: requestTimeout, Deadline: deadline,
			WorkloadID: scopeKey, AgentPromptBytes: agentPromptBytes,
			// The budget-bounded idle wait above already ran.
			SampleResources: calibrationProcessResourceSampler(activeProcess),
			SampleGPUUtilization: func() []benchmark.GPUUtilization {
				return sampleLaunchGPUUtilization(utilizationCaps)
			},
		}
		slots := 1
		if active != nil && active.Parallel > 1 {
			slots = active.Parallel
		}
		res, err := fx.runWorkload(runner, slots, workloadLanes)
		if errors.Is(err, benchmark.ErrDeadline) {
			return nil, fmt.Errorf("%w: %v", errCalibrationBudgetExhausted, err)
		}
		if err != nil {
			return nil, err
		}
		if !validCalibrationResult(res) {
			return nil, fmt.Errorf("benchmark returned incomplete metrics")
		}
		return res, nil
	}

	// The default is already running: measure it in place.
	benchStarted := fx.now()
	defaultResult, err := bench(strategy, p, time.Time{})
	baselineWorkload := fx.now().Sub(benchStarted)
	if err != nil {
		fmt.Fprintf(os.Stderr, "[calibrate] baseline measurement failed (%v); serving default placement\n", err)
		return p, strategy, serverArgs, nil
	}
	measurements := []calibrationMeasurement{{
		Name: "default", Strategy: strategy, Args: serverArgs,
		Result: defaultResult, Score: 1,
	}}
	fmt.Printf("[calibrate] default: workload makespan %.2fs, decode %.1f tok/s, prefill %.1f tok/s\n",
		calibrationTurnTime(defaultResult), defaultResult.GenTPS, defaultResult.PromptTPS)
	baselineDiagnosis := recordAgentBottleneckDiagnosis("default", caps, model, strategy, defaultResult)
	if bottleneck := deviceBalanceBottleneckFromResult(strategy, defaultResult); bottleneck != "" {
		fmt.Printf("[optimize] device balance: %s\n", bottleneck)
		if strategy != nil && (strategy.OptimizationBottleneck == "" || strings.Contains(strategy.OptimizationBottleneck, "layer service")) {
			strategy.OptimizationBottleneck = bottleneck
		}
	}
	if defaultResult.AgentSamples > 0 {
		fmt.Printf("[calibrate] default agent evidence: %d active lanes for %d-agent target, %d samples, %d bytes/lane, reuse >=%d tokens/lane, slowest workflow %.2fs, mixed foreground %.1f tok/s\n",
			defaultResult.Parallel, defaultResult.AgentWorkloadLanes, defaultResult.AgentSamples, defaultResult.AgentPromptBytes,
			defaultResult.AgentCachedTokens, calibrationWorstWorkloadTime(defaultResult), defaultResult.MixedGenTPS)
	}
	if mode == calibrateAuto {
		signal := deviceBalanceSignalFromResult(strategy, defaultResult)
		if signal.Imbalanced {
			measuredBottleneck := placement.DeviceBalanceBottleneck(strategy, gpuUtilSamplesFromResult(defaultResult))
			if strategy != nil && strategy.Residency != placement.ResidencyRoomy {
				fmt.Printf("[optimize] measured device imbalance, but the exact launch is %s; retaining its proven live-search boundary\n",
					strategy.Residency)
			} else if finalist, ok := telemetryDirectedCalibrationFinalist(req, cfg, model, be, caps, strategy, signal, memoryRecovery); ok {
				if candidates[1].Name != finalist.Name {
					fmt.Printf("[optimize] replacing calculated finalist %s with telemetry-directed %s to move work off saturated GPU %d\n",
						candidates[1].Name, finalist.Name, signal.BusyGPU)
				}
				candidates = prioritizeCalibrationFinalist(candidates, finalist)
			} else {
				fmt.Printf("[optimize] measured device imbalance, but no non-rejected same-workload topology can relieve GPU %d; keeping calculated finalist %s\n",
					signal.BusyGPU, candidates[1].Name)
			}
			if measuredBottleneck != "" {
				strategy.OptimizationBottleneck = measuredBottleneck
			}
		}
		directFinalist := fx.directFinalist
		if directFinalist == nil {
			directFinalist = bottleneckDirectedCalibrationFinalist
		}
		if finalist, ok := directFinalist(req, cfg, model, be, caps, strategy, baselineDiagnosis, memoryRecovery); ok {
			if candidates[1].Name != finalist.Name {
				fmt.Printf("[optimize] replacing calculated finalist %s with phase-directed %s for %s/%s\n",
					candidates[1].Name, finalist.Name, baselineDiagnosis.PrimaryPhase, baselineDiagnosis.Primary)
			}
			candidates = prioritizeCalibrationFinalist(candidates, finalist)
		}
	}

	curP := p
	baselineLoad, baselineLoadObserved := memoryRecovery.productionLoadCost(serverArgs)
	oracleAvailable := fx.oracleAvailable(be, model)
	// The baseline's priced restoration: its admission (the oracle reruns) and
	// its load. A winner restart holds it back, plus the failed winner's
	// release, so the baseline can still come back if the winner does not.
	restoreFloor := oracleAdmissionCost + estimateChallengerCost(challengerCostInputs{
		BaselineLoad: baselineLoad, BaselineLoadObserved: baselineLoadObserved, Ceiling: autoStartupTimeout(model),
	}).Restore
	// A stop whose resource wait timed out leaves either a process that is
	// still running, which keeps serving, or one that exited. An exited process
	// is not a server: returning it reported "Server running" over nothing
	// while a concurrent download held memory (TUI cell, 2026-09-28). Restore
	// the measured baseline through the bounded restoration instead; its
	// admission rechecks live memory and fails closed if it cannot fit.
	afterFailedRelease := func(stopped *server.Process, strategy2 *placement.Strategy, args2 []string) (*server.Process, *placement.Strategy, []string, *placement.CalibrationDecision) {
		if stopped != nil && stopped.IsRunning() {
			return stopped, strategy2, args2, nil
		}
		fmt.Fprintln(os.Stderr, "[calibrate] the stopped process exited but its resources did not settle; restoring the measured baseline")
		restored, restoredStrategy, restoredArgs := restoreService(fx, exp, cfg, model, be, "baseline", 0, restoreFloor, func(window time.Duration) (*server.Process, *placement.Strategy, []string) {
			return fx.restart(req, cfg, model, strategy, be, caps, serverArgs, window, memoryRecovery)
		}, serverArgs)
		if restored == nil {
			return nil, strategy, serverArgs, nil
		}
		return restored, restoredStrategy, restoredArgs, nil
	}
	unaffordable := ""
	failures := 0
	stableAdmissionFailed := false
	stableFailureClass := ""
	stableFailureReason := ""
	admissionInconclusive := false
	exactCandidateStarted := false
	budgetExhausted := false
	for _, cand := range candidates[1:] {
		remaining := exp.remaining()
		if remaining <= 3*time.Second {
			fmt.Fprintln(os.Stderr, "[calibrate] elapsed-time budget reached; stopping candidate search")
			admissionInconclusive = true
			budgetExhausted = true
			break
		}
		candArgs := buildLaunchServerArgs(req, cfg, be, caps, model, cand.Strategy)
		if fmt.Sprintf("%v", candArgs) == fmt.Sprintf("%v", serverArgs) {
			continue // candidate serializes identically to the default; nothing to measure
		}
		if memoryRecovery.isRejected(candArgs) {
			fmt.Printf("[calibrate] skipping %s: its exact argv already failed memory admission in this launch\n", cand.Name)
			stableAdmissionFailed = true
			if stableFailureClass == "" {
				stableFailureClass = "cached-memory-rejection"
				stableFailureReason = "the finalist exact argv already failed memory admission in this launch"
			}
			continue
		}
		// Price the whole experiment before touching the healthy baseline:
		// candidate admission, its load, the workload, two releases and the
		// baseline's restoration, from this launch's observed costs.
		cost := estimateChallengerCost(challengerCostInputs{
			BaselineLoad: baselineLoad, BaselineLoadObserved: baselineLoadObserved,
			BaselineWorkload: baselineWorkload, Ceiling: autoStartupTimeout(model),
			ProbeNeeded:     !oracleAvailable && !candidateAllocationEvidenceCached(req, cfg, be, caps, model, cand.Strategy, candArgs),
			BaselineRunning: curP != nil,
		})
		// With a same-build oracle, admission can be decided in seconds without
		// stopping the healthy baseline: price the candidate exactly as its
		// exact admission will once the baseline is gone. A refusal here saves
		// a stop and a restoration load. An experiment that already does not
		// fit is refused below without paying for the oracle run.
		if curP != nil && oracleAvailable && cost.Affordable(exp.remaining()) {
			if refused, class, reason := fx.prescreen(req, cfg, model, be, caps, resourceBaseline, cand.Strategy, candArgs); refused {
				fmt.Fprintf(os.Stderr, "[calibrate] %s refused by the memory oracle while the baseline keeps serving (%s)\n", cand.Name, reason)
				memoryRecovery.reject(candArgs)
				stableAdmissionFailed = true
				if stableFailureClass == "" {
					stableFailureClass, stableFailureReason = class, reason
				}
				continue
			}
		}
		// The remaining time is read after the prescreen, and nothing runs
		// between this check and the baseline stop.
		remaining = exp.remaining()
		if remaining <= 3*time.Second {
			fmt.Fprintln(os.Stderr, "[calibrate] elapsed-time budget reached; stopping candidate search")
			admissionInconclusive = true
			budgetExhausted = true
			break
		}
		if !cost.Affordable(remaining) {
			unaffordable = fmt.Sprintf("the finalist experiment and baseline restoration need about %s; %s remains", cost.Total().Round(time.Second), remaining.Round(time.Second))
			appendLaunchWork(cfg.CacheDir, launchWorkRecord{Phase: "challenger", Kind: "budget-refusal", Model: modelBasename(model),
				Backend: backendIdentity(be), ArgvHash: argvHash(candArgs), Outcome: "not-started", Reason: unaffordable + "; " + cost.String()})
			fmt.Fprintf(os.Stderr, "[optimize] not measuring %s: %s; keeping the live baseline\n", cand.Name, unaffordable)
			admissionInconclusive = true
			budgetExhausted = true
			break
		}
		fmt.Printf("[calibrate] measuring %s...\n", cand.Name)
		if curP != nil {
			if !fx.stopAndWait(curP, "default before "+cand.Name, resourceBaseline, 30*time.Second) {
				return afterFailedRelease(curP, strategy, serverArgs)
			}
			curP = nil
		}
		// Shutdown spent part of the budget. Admission, across probe, load and
		// retries alike, may use what is left after the workload and the
		// restoration reserve: a candidate that loads later could not be
		// measured and restored in time anyway.
		candidateTimeout := boundedCalibrationTimeout(timeout, exp.until(cost.Workload+cost.Reserve()))
		cp, measuredStrategy, measuredArgs, serr := fx.startExact(req, cfg, model, cand.Strategy, be, caps, candArgs, candidateTimeout, memoryRecovery)
		if serr != nil {
			fmt.Fprintf(os.Stderr, "[calibrate] %s failed to start (%v); skipping\n", cand.Name, serr)
			if isAdmissionBudgetError(serr) {
				// Out of time is not negative evidence about the candidate, and
				// no later candidate can do better on the same budget.
				admissionInconclusive = true
				budgetExhausted = true
				break
			}
			if isStableExactAdmissionFailure(serr) {
				stableAdmissionFailed = true
				if stableFailureClass == "" {
					stableFailureClass, stableFailureReason = exactAdmissionFailureEvidence(serr)
				}
			} else {
				admissionInconclusive = true
			}
			// The failure budget bounds expensive work: a candidate that read 84
			// GiB of weights and then died is why it exists. A refusal that
			// happens before any weight is read costs a plan and a preflight,
			// and charging it the same retires the whole search after three
			// cheap rejections inside one lever family.
			//
			// Observed on Qwen3.8-Flash-Next: ubatch 2048, 1024 and 512 were
			// each refused by preflight with no model load between them
			// (deficits 7026, 3608 and 1885 MiB on CUDA0), the budget was spent,
			// and expert packing, topology and slot count were never measured at
			// all. The elapsed-time budget and the finite candidate list still
			// bound this loop.
			if !exactAdmissionLoadedWeights(serr) {
				fmt.Fprintf(os.Stderr, "[calibrate] %s was refused before any model load; not charging the reload failure budget\n", cand.Name)
				continue
			}
			failures++
			if failures >= budget.MaxFailures {
				fmt.Fprintln(os.Stderr, "[calibrate] failure budget reached; stopping candidate search")
				break
			}
			continue
		}
		// A larger ubatch candidate is useful only when that exact candidate
		// passed admission. Recovery may make it start by moving experts or
		// derating ubatch; measuring that different argv and caching the original
		// candidate name would replay an unverified shape on the next launch.
		if !exactCalibrationCandidate(candArgs, measuredArgs) {
			fmt.Fprintf(os.Stderr, "[calibrate] %s needed memory recovery; skipping the altered candidate\n", cand.Name)
			stableAdmissionFailed = true
			if stableFailureClass == "" {
				stableFailureClass = "memory-recovery-rewrote-argv"
				stableFailureReason = "the finalist started only after memory recovery changed its exact argv"
			}
			if !fx.stopAndWait(cp, cand.Name+" after memory recovery", resourceBaseline, 30*time.Second) {
				if cp.IsRunning() {
					req.CalibrationScreened = true
					return cp, measuredStrategy, measuredArgs, nil
				}
				return afterFailedRelease(cp, measuredStrategy, measuredArgs)
			}
			failures++
			if failures >= budget.MaxFailures {
				fmt.Fprintln(os.Stderr, "[calibrate] failure budget reached; stopping candidate search")
				break
			}
			continue
		}
		exactCandidateStarted = true
		result, berr := bench(measuredStrategy, cp, exp.deadline.Add(-cost.Reserve()))
		if berr != nil {
			fmt.Fprintf(os.Stderr, "[calibrate] %s measurement failed (%v); skipping\n", cand.Name, berr)
			admissionInconclusive = true
			if !fx.stopAndWait(cp, cand.Name+" after failed measurement", resourceBaseline, 30*time.Second) {
				if cp.IsRunning() {
					req.CalibrationScreened = true
					return cp, measuredStrategy, measuredArgs, nil
				}
				return afterFailedRelease(cp, measuredStrategy, measuredArgs)
			}
			if errors.Is(berr, errCalibrationBudgetExhausted) {
				// Only the reserve is left: pricing another candidate against
				// it would misreport a workload cut-off as a restore refusal.
				budgetExhausted = true
				break
			}
			failures++
			if failures >= budget.MaxFailures {
				fmt.Fprintln(os.Stderr, "[calibrate] failure budget reached; stopping candidate search")
				break
			}
			continue
		}
		score := calibrationScore(result, defaultResult)
		fmt.Printf("[calibrate] %s: workload makespan %.2fs, decode %.1f tok/s, prefill %.1f tok/s, relative %.3f\n",
			cand.Name, calibrationTurnTime(result), result.GenTPS, result.PromptTPS, score)
		recordAgentBottleneckDiagnosis(cand.Name, caps, model, measuredStrategy, result)
		if result.AgentSamples > 0 {
			fmt.Printf("[calibrate] %s agent evidence: %d active lanes for %d-agent target, %d samples, %d bytes/lane, reuse >=%d tokens/lane, slowest workflow %.2fs, mixed foreground %.1f tok/s\n",
				cand.Name, result.Parallel, result.AgentWorkloadLanes, result.AgentSamples, result.AgentPromptBytes,
				result.AgentCachedTokens, calibrationWorstWorkloadTime(result), result.MixedGenTPS)
		}
		measurements = append(measurements, calibrationMeasurement{
			Name: cand.Name, Strategy: measuredStrategy, Args: measuredArgs,
			Result: result, Score: score,
		})
		if !fx.stopAndWait(cp, "measured candidate "+cand.Name, resourceBaseline, 30*time.Second) {
			if cp.IsRunning() {
				req.CalibrationScreened = true
				return cp, measuredStrategy, measuredArgs, nil
			}
			return afterFailedRelease(cp, measuredStrategy, measuredArgs)
		}
		if mode == calibrateAuto {
			// The extra candidates are admission fallbacks, not permission to make
			// ordinary launch reload a large model for a broad successful sweep.
			break
		}
	}

	// A failed finalist still leaves a complete baseline workload measurement.
	// Bring the known-good default back and return a default-won decision so the
	// exact scope does not repeat the same failed experiment next launch. The
	// caller still withholds persistence until the restored baseline passes the
	// ordinary functional/cache/lifecycle gates.
	if len(measurements) < 2 {
		if curP == nil {
			restored, restoredStrategy, restoredArgs := restoreService(fx, exp, cfg, model, be, "baseline", 0, restoreFloor, func(window time.Duration) (*server.Process, *placement.Strategy, []string) {
				return fx.restart(req, cfg, model, strategy, be, caps, serverArgs, window, memoryRecovery)
			}, serverArgs)
			if restored == nil {
				return nil, strategy, serverArgs, nil
			}
			curP = restored
			if formatCommand(restoredArgs) != formatCommand(serverArgs) {
				// Recovery changed the restored shape, so the baseline measurement
				// describes a configuration that is not serving. Serve what
				// actually runs and let ordinary validation judge it.
				fmt.Fprintln(os.Stderr, "[calibrate] baseline restoration needed memory recovery; its measurement no longer applies and is not recorded")
				return curP, restoredStrategy, restoredArgs, nil
			}
		}
		// A search the elapsed budget cut off is not negative evidence, but the
		// next launch repeats it identically, including when the finalist was
		// refused and only its fallback ran out of time. Record the attempt so
		// the retry is bounded; the decision never names a winner other than the
		// measured baseline.
		outcome := classifyUnmeasuredSearch(mode, budgetExhausted, stableAdmissionFailed, admissionInconclusive, exactCandidateStarted)
		if outcome == searchBudgetBound {
			pending := scopedCalibrationDecision(scope, model, defaultResult, measurements[0])
			annotateOptimizationDecision(pending, candidates, measurements)
			recordCalculatedFinalist(pending, calculatedFinalist, calculatedFingerprint, candidates[1].Name)
			if pending != nil {
				prev, _ := placement.LoadCalibrationDecision(cfg.CacheDir, scopeKey)
				markFinalistUnmeasured(pending, prev)
				if unaffordable != "" {
					pending.FinalistFailureClass = "restore-budget"
					pending.FinalistFailureReason = unaffordable
				}
				fmt.Printf("[optimize] finalist %s was not measured within the time budget (attempt %d of %d); serving the measured baseline\n",
					pending.Finalist, pending.FinalistAttempts, placement.MaxUnmeasuredFinalistAttempts)
				return curP, strategy, serverArgs, pending
			}
		}
		if outcome == searchRetry {
			return curP, strategy, serverArgs, nil
		}
		pending := scopedCalibrationDecision(scope, model, defaultResult, measurements[0])
		annotateOptimizationDecision(pending, candidates, measurements)
		recordCalculatedFinalist(pending, calculatedFinalist, calculatedFingerprint, candidates[1].Name)
		pending.FinalistFailureClass = stableFailureClass
		pending.FinalistFailureReason = stableFailureReason
		if mode == calibrateAuto {
			fmt.Printf("[optimize] calculated finalist was unavailable; restored measured baseline and will record that bounded result after launch validation\n")
		} else {
			fmt.Printf("[calibrate] no challenger completed; restored measured baseline pending launch validation\n")
		}
		return curP, strategy, serverArgs, pending
	}

	best := measurements[0]
	for _, measured := range measurements[1:] {
		if calibrationCandidateBetter(measured, best) {
			best = measured
		}
	}
	selected, optimized := "", false
	if mode == calibrateOn && defaultResult.Parallel <= 1 {
		var optimizerErr error
		// The advisor is optional: it runs only inside the optimization budget
		// and may not delay the winner restart past it.
		// Only the query honors the context: the helper's start and release do
		// not, so the advisor runs only when its whole lifecycle fits.
		if remaining := exp.remaining(); remaining < calibrationAdvisorBound {
			fmt.Fprintln(os.Stderr, "[calibrate] optimization budget too short for the support optimizer; skipping it")
		} else {
			ctx, cancel := context.WithTimeout(context.Background(), remaining)
			selected, optimized, optimizerErr = maybeOptimizeCalibration(ctx, req, cfg, model, be, caps, scopeKey, measurements)
			cancel()
		}
		if optimizerErr != nil {
			fmt.Fprintf(os.Stderr, "[calibrate] refusing main-model restart: %v\n", optimizerErr)
			return nil, strategy, serverArgs, nil
		}
	}
	if optimized {
		for _, measured := range measurements {
			if measured.Name != selected {
				continue
			}
			floor := best.Score * (1 - calibrationAdvisorTiePct/100)
			if measured.Score >= floor {
				fmt.Printf("[calibrate] support optimizer selected measured near-tie %s (score %.3f)\n", measured.Name, measured.Score)
				best = measured
			} else {
				fmt.Fprintf(os.Stderr, "[calibrate] rejected advisor selection %s: score %.3f is below deterministic floor %.3f\n", measured.Name, measured.Score, floor)
			}
			break
		}
	}

	// The support helper (when enabled) has stopped and verified resource release.
	// Only now may the winning main-model process be started. A restart is
	// unavoidable either way, so a measured winner is not skipped merely because
	// the optimization deadline passed; it must leave the baseline's priced
	// restoration inside the emergency window.
	var restoredStrategy *placement.Strategy
	var restoredArgs []string
	winnerRestartFailed := false
	if best.Name != "default" {
		winner := best
		curP, restoredStrategy, restoredArgs = restoreService(fx, exp, cfg, model, be, "winner "+winner.Name, restoreFloor+calibrationReleaseCost, 0, func(window time.Duration) (*server.Process, *placement.Strategy, []string) {
			return fx.restart(req, cfg, model, winner.Strategy, be, caps, winner.Args, window, memoryRecovery)
		}, winner.Args)
		if curP == nil {
			fmt.Fprintln(os.Stderr, "[calibrate] winner restart failed; restoring measured default")
			winnerRestartFailed = true
			best = measurements[0]
		}
	}
	if curP == nil {
		curP, restoredStrategy, restoredArgs = restoreService(fx, exp, cfg, model, be, "baseline", 0, restoreFloor, func(window time.Duration) (*server.Process, *placement.Strategy, []string) {
			return fx.restart(req, cfg, model, strategy, be, caps, serverArgs, window, memoryRecovery)
		}, serverArgs)
	}
	if curP == nil {
		return nil, best.Strategy, best.Args, nil
	}
	if formatCommand(restoredArgs) != formatCommand(best.Args) {
		// The restart boundary recovered into a different argv. The measured
		// performance belongs to best.Args, so it must not become this
		// configuration's evidence.
		fmt.Fprintf(os.Stderr, "[calibrate] restart of %s needed memory recovery; serving the recovered configuration without its measurement\n", best.Name)
		return curP, restoredStrategy, restoredArgs, nil
	}

	pending := scopedCalibrationDecision(scope, model, defaultResult, best)
	annotateOptimizationDecision(pending, candidates, measurements)
	recordCalculatedFinalist(pending, calculatedFinalist, calculatedFingerprint, candidates[1].Name)
	if winnerRestartFailed {
		// The finalist measured, but it could not be put back into service.
		// Recording that as baseline-won would bury a faster finalist as
		// comparative evidence; record a bounded attempt instead.
		if mode != calibrateAuto || pending == nil {
			return curP, strategy, serverArgs, nil
		}
		prev, _ := placement.LoadCalibrationDecision(cfg.CacheDir, scopeKey)
		markFinalistUnmeasured(pending, prev)
		pending.FinalistFailureClass = "winner-restart"
		pending.FinalistFailureReason = "the measured finalist could not be restarted within the restoration window"
		return curP, strategy, serverArgs, pending
	}
	if best.Name != "default" && mode == calibrateOn {
		req.CalibrationScreened = true
	}
	if mode == calibrateOn {
		fmt.Printf("[calibrate] screened winner %s (turn %.2fs, relative %.3f); explicit run only, awaiting lifecycle canaries and not eligible for automatic default\n",
			best.Name, calibrationTurnTime(best.Result), best.Score)
	} else {
		fmt.Printf("[optimize] candidate winner %s (turn %.2fs, relative %.3f); awaiting launch/cache/workload validation\n",
			best.Name, calibrationTurnTime(best.Result), best.Score)
	}
	return curP, best.Strategy, best.Args, pending
}

// restoreService puts a measured configuration back into service: the only
// step allowed past the optimization deadline. Its window never exceeds one
// restart window and ends by the experiment's shared emergency deadline after
// holding back keep; floor guarantees the baseline its priced restoration even
// when bounded process stops already used that window. Any overrun of the
// optimization budget is printed and recorded in the launch-work ledger.
func restoreService(fx calibrationSideEffects, exp *calibrationExperiment, cfg *config.Config, model *placement.ModelProfile, be *backendInfo, label string, keep, floor time.Duration, restart func(time.Duration) (*server.Process, *placement.Strategy, []string), args []string) (*server.Process, *placement.Strategy, []string) {
	window := exp.serviceWindow(restartAdmissionWindow(model), keep, floor)
	if window < minUsefulLoadWindow {
		fmt.Fprintf(os.Stderr, "[calibrate] no restoration time left for %s; the baseline keeps the emergency window\n", label)
		return nil, nil, nil
	}
	started := fx.now()
	p, strategy, restoredArgs := restart(window)
	if over := exp.overrun(); over > 0 {
		outcome := "ready"
		if p == nil {
			outcome = "failed"
		}
		reason := fmt.Sprintf("restoring %s ended %s past the %s optimization budget (emergency bound %s)",
			label, over.Round(time.Second), exp.deadline.Sub(exp.started).Round(time.Second),
			exp.emergencyDeadline.Sub(exp.deadline).Round(time.Second))
		// The restart's own admission records its weight load; this line only
		// reports the overrun, so it must not count a second load.
		appendLaunchWork(cfg.CacheDir, launchWorkRecord{Phase: "restore", Kind: "emergency-restore", Model: modelBasename(model),
			Backend: backendIdentity(be), ArgvHash: argvHash(args), ElapsedSec: fx.now().Sub(started).Seconds(),
			TimeoutSec: window.Seconds(), Outcome: outcome, Reason: reason})
		fmt.Fprintf(os.Stderr, "[optimize] %s\n", reason)
	}
	return p, strategy, restoredArgs
}

func newCalibrationDecision(scopeKey string, model *placement.ModelProfile, defaultResult *benchmark.Result, best calibrationMeasurement) *placement.CalibrationDecision {
	if defaultResult == nil || best.Result == nil {
		return nil
	}
	modelBasename := ""
	if model != nil {
		modelBasename = placement.CalibrationModelBasename(model.Path)
	}
	return &placement.CalibrationDecision{
		ScopeKey: scopeKey, Winner: best.Name,
		ModelBasename:          modelBasename,
		ValidationLevel:        placement.CalibrationValidationScreened,
		DefaultTPS:             defaultResult.GenTPS,
		DefaultPromptTPS:       defaultResult.PromptTPS,
		DefaultMixedTPS:        defaultResult.MixedGenTPS,
		DefaultTurnTimeS:       calibrationTurnTime(defaultResult),
		DefaultTurnMaxS:        calibrationWorstWorkloadTime(defaultResult),
		DefaultAgentSamples:    defaultResult.AgentSamples,
		DefaultWorkloadLanes:   defaultResult.AgentWorkloadLanes,
		DefaultCachedTokens:    defaultResult.AgentCachedTokens,
		DefaultNewPromptTokens: defaultResult.AgentNewPromptTokens,
		AgentPromptBytes:       defaultResult.AgentPromptBytes,
		DefaultScore:           1,
		WinnerTPS:              best.Result.GenTPS,
		WinnerPromptTPS:        best.Result.PromptTPS,
		WinnerMixedTPS:         best.Result.MixedGenTPS,
		WinnerTurnTimeS:        calibrationTurnTime(best.Result),
		WinnerTurnMaxS:         calibrationWorstWorkloadTime(best.Result),
		WinnerAgentSamples:     best.Result.AgentSamples,
		WinnerWorkloadLanes:    best.Result.AgentWorkloadLanes,
		WinnerCachedTokens:     best.Result.AgentCachedTokens,
		WinnerNewPromptTokens:  best.Result.AgentNewPromptTokens,
		WinnerScore:            best.Score,
		Improvement:            (best.Score - 1) * 100,
	}
}

func annotateOptimizationDecision(decision *placement.CalibrationDecision, candidates []placement.CalibrationCandidate, measurements []calibrationMeasurement) {
	if decision == nil || len(candidates) < 2 || candidates[0].Strategy == nil {
		return
	}
	baseline := candidates[0].Strategy
	decision.BaselineResidency = baseline.Residency
	decision.BaselineBottleneck = baseline.OptimizationBottleneck
	decision.ExploredBoundary = baseline.OptimizationBoundary

	// If the primary estimate failed admission but a fallback completed, record
	// the candidate that was actually compared. With no measured challenger the
	// primary remains visible as unavailable and cannot pass the automatic
	// evidence gate.
	finalist := candidates[1]
	for _, measured := range measurements[1:] {
		for _, candidate := range candidates[1:] {
			if candidate.Name == measured.Name {
				finalist = candidate
				break
			}
		}
		break
	}
	decision.Finalist = finalist.Name
	// An infeasible estimate is +Inf, which JSON cannot encode: storing it made
	// the whole decision unsavable, so the next identical launch repeated the
	// search (MiMo-V2.6-Flash, 2026-09-24). Unknown cost is simply omitted.
	if cost := finalist.Estimate.AgentCost; !math.IsInf(cost, 0) && !math.IsNaN(cost) {
		decision.FinalistEstimatedCost = cost
	}
	decision.FinalistConfidence = finalist.Estimate.Confidence
	decision.FinalistOutcome = "unavailable"
	for _, measured := range measurements {
		if measured.Name != finalist.Name {
			continue
		}
		if decision.Winner == finalist.Name {
			decision.FinalistOutcome = "promoted"
		} else {
			decision.FinalistOutcome = "baseline-won"
		}
		return
	}
}

// recordCalculatedFinalist stores the plan's calculated finalist (name and
// strategy fingerprint, both taken before any swap) on a decision annotated
// from the measured candidate order, which a directed swap may have reordered;
// lead is the finalist that order put first. The next launch's calibrationPlan
// compares against it. It is recorded only when the decision's finalist is the
// calculated or the lead finalist: a decision about an admission fallback
// keeps the older comparison, so a failed primary that was never measured is
// not skipped.
func recordCalculatedFinalist(decision *placement.CalibrationDecision, calculated, fingerprint, lead string) {
	if decision == nil || decision.Finalist == "" || calculated == "" || fingerprint == "" {
		return
	}
	if decision.Finalist != calculated && decision.Finalist != lead {
		return
	}
	decision.CalculatedFinalist = calculated
	decision.CalculatedFingerprint = fingerprint
}

// boundedBaselineKeptLine reports a saved bounded decision. It promises a
// skipped search only when the decision covers its own recorded plan; an
// unmeasured finalist below the attempt cap, or a decision about an admission
// fallback, is searched again.
func boundedBaselineKeptLine(decision *placement.CalibrationDecision, path string) string {
	prefix := fmt.Sprintf("[optimize] baseline kept for %s (%s); the profile serves but could not prove cache reuse", decision.Finalist, decision.FinalistOutcome)
	if decision.SuppressesAutomaticSearch(decision.CalculatedFinalist, decision.CalculatedFingerprint) {
		return fmt.Sprintf("%s, so identical launches skip this search while the calculated finalist stays %s (%s)", prefix, decision.CalculatedFinalist, path)
	}
	return fmt.Sprintf("%s; the next identical launch searches again (%s)", prefix, path)
}

func prioritizeCalibrationFinalist(candidates []placement.CalibrationCandidate, finalist placement.CalibrationCandidate) []placement.CalibrationCandidate {
	if len(candidates) < 2 || finalist.Name == "" {
		return candidates
	}
	out := make([]placement.CalibrationCandidate, 0, len(candidates))
	out = append(out, candidates[0], finalist)
	for _, candidate := range candidates[1:] {
		if candidate.Name == finalist.Name {
			continue
		}
		out = append(out, candidate)
	}
	return out
}

func stopCalibrationProcess(process *server.Process, label string) bool {
	if process == nil {
		return true
	}
	err := process.Stop()
	if process.IsRunning() {
		fmt.Fprintf(os.Stderr, "[calibrate] %s did not stop; refusing overlapping candidate/helper start", label)
		if err != nil {
			fmt.Fprintf(os.Stderr, ": %v", err)
		}
		fmt.Fprintln(os.Stderr)
		return false
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "[calibrate] %s exited with stop warning: %v\n", label, err)
	}
	return true
}

func stopCalibrationProcessAndWait(process *server.Process, label string, baseline *detect.Capabilities, timeout time.Duration) bool {
	if !stopCalibrationProcess(process, label) {
		return false
	}
	if timeout <= 0 {
		timeout = 30 * time.Second
	}
	deadline := time.Now().Add(timeout)
	for {
		if launchResourcesAtBaseline(baseline) {
			return true
		}
		if time.Now().After(deadline) {
			fmt.Fprintf(os.Stderr, "[calibrate] %s released its process but RAM/VRAM did not return to the pre-main baseline within %s; refusing an overlapping start\n", label, timeout)
			return false
		}
		time.Sleep(250 * time.Millisecond)
	}
}

func sampleLaunchGPUUtilization(caps *detect.Capabilities) []benchmark.GPUUtilization {
	if caps == nil {
		return nil
	}
	mapped := detect.MapUtilizationToIndexes(caps.GPUs, detect.SampleGPUUtilization())
	if len(mapped) == 0 {
		return nil
	}
	out := make([]benchmark.GPUUtilization, 0, len(mapped))
	for _, sample := range mapped {
		out = append(out, benchmark.GPUUtilization{
			GPU: sample.Index, SMPercent: sample.SMPercent, MemPercent: sample.MemPercent,
			PCIeRXMBps: sample.PCIeRXMBps, PCIeTXMBps: sample.PCIeTXMBps,
		})
	}
	return out
}

func calibrationProcessResourceSampler(p *server.Process) func() benchmark.ResourceSnapshot {
	if p == nil || p.Cmd == nil || p.Cmd.Process == nil || p.Cmd.Process.Pid <= 0 {
		return nil
	}
	return benchmark.NewProcessTreeResourceSampler(p.Cmd.Process.Pid)
}

func recordAgentBottleneckDiagnosis(label string, caps *detect.Capabilities, model *placement.ModelProfile, strategy *placement.Strategy, result *benchmark.Result) placement.WorkloadBottleneck {
	diagnosis := placement.DiagnoseAgentBottleneck(caps, model, strategy, result)
	if diagnosis.Primary == placement.BottleneckUnknown {
		fmt.Printf("[optimize] %s bottleneck: unknown (%s)\n", label, diagnosis.Summary)
		return diagnosis
	}
	fmt.Printf("[optimize] %s bottleneck [%s/%s]: %s\n",
		label, diagnosis.Primary, diagnosis.Confidence, diagnosis.Summary)
	for _, phase := range diagnosis.Phases {
		if phase.Kind == placement.BottleneckUnknown {
			continue
		}
		fmt.Printf("[optimize] %s phase %s [%s/%s]: %s\n",
			label, phase.Phase, phase.Kind, phase.Confidence, phase.Summary)
	}
	if len(diagnosis.Levers) > 0 {
		fmt.Printf("[optimize] %s safe levers: %s\n", label, strings.Join(diagnosis.Levers, "; "))
	}
	if strategy != nil {
		strategy.OptimizationBottleneck = diagnosis.Summary
	}
	return diagnosis
}

func deviceBalanceBottleneckFromResult(strategy *placement.Strategy, result *benchmark.Result) string {
	return placement.DeviceBalanceBottleneck(strategy, gpuUtilSamplesFromResult(result))
}

func deviceBalanceSignalFromResult(strategy *placement.Strategy, result *benchmark.Result) placement.DeviceBalanceSignal {
	return placement.AnalyzeDeviceBalance(strategy, gpuUtilSamplesFromResult(result))
}

func gpuUtilSamplesFromResult(result *benchmark.Result) []placement.GPUUtilSample {
	if result == nil || len(result.GPUUtilization) == 0 {
		return nil
	}
	samples := make([]placement.GPUUtilSample, 0, len(result.GPUUtilization))
	for _, sample := range result.GPUUtilization {
		samples = append(samples, placement.GPUUtilSample{
			GPU: sample.GPU, SMPercent: sample.SMPercent, MemPercent: sample.MemPercent,
		})
	}
	return samples
}

func telemetryDirectedCalibrationFinalist(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities, strategy *placement.Strategy, signal placement.DeviceBalanceSignal, memoryRecovery *launchMemoryRecovery) (placement.CalibrationCandidate, bool) {
	// Utilization can prove a performance defect but cannot prove memory
	// headroom. Exact resource accounting must have admitted the launch to the
	// roomy lane before telemetry may authorize a topology reshuffle.
	if strategy == nil || strategy.Residency != placement.ResidencyRoomy {
		return placement.CalibrationCandidate{}, false
	}
	frontier := analyzedMeasuredCalibrationFrontier(req, cfg, model, be, caps, strategy, memoryRecovery)
	return placement.SelectDeviceBalanceFinalist(frontier, signal)
}

func bottleneckDirectedCalibrationFinalist(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities, strategy *placement.Strategy, diagnosis placement.WorkloadBottleneck, memoryRecovery *launchMemoryRecovery) (placement.CalibrationCandidate, bool) {
	if strategy == nil || strategy.Residency != placement.ResidencyRoomy ||
		diagnosis.Primary == placement.BottleneckUnknown ||
		diagnosis.Primary == placement.BottleneckCapacity {
		return placement.CalibrationCandidate{}, false
	}
	frontier := analyzedMeasuredCalibrationFrontier(req, cfg, model, be, caps, strategy, memoryRecovery)
	return placement.SelectBottleneckFinalist(frontier, diagnosis)
}

func analyzedMeasuredCalibrationFrontier(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities, strategy *placement.Strategy, memoryRecovery *launchMemoryRecovery) []placement.CalibrationCandidate {
	frontier := calibrationCandidates(req, cfg, model, be, caps, strategy)
	if memoryRecovery != nil && memoryRecovery.hasRejections() {
		frontier = filterCalibrationCandidates(frontier, func(candidate *placement.Strategy) bool {
			args := buildLaunchServerArgs(req, cfg, be, caps, model, candidate)
			return memoryRecovery.isRejected(args)
		})
	}
	cacheDir := ""
	if cfg != nil {
		cacheDir = cfg.CacheDir
	}
	opts := placementOptionsFromRequest(req, model, be, cacheDir)
	return placement.AnalyzeCandidateFrontier(caps, model, opts, frontier)
}

func cmdStatus(args []string) {
	cfg := loadConfigOrExit()
	jsonOut := hasArg(args, "--json")
	modelArg := ""
	for _, arg := range args {
		if arg == "--json" {
			continue
		}
		if strings.HasPrefix(arg, "-") {
			fmt.Fprintf(os.Stderr, "unknown status option %q\n", arg)
			os.Exit(2)
		}
		if modelArg == "" {
			modelArg = arg
		}
	}

	type statusRecord struct {
		Model     string                          `json:"model,omitempty"`
		Status    string                          `json:"status"`
		Decision  *placement.CalibrationDecision  `json:"decision,omitempty"`
		Decisions []placement.CalibrationDecision `json:"decisions,omitempty"`
	}

	if modelArg != "" {
		decision, err := placement.LatestCalibrationDecisionForModel(cfg.CacheDir, filepath.Base(modelArg))
		if err != nil {
			if jsonOut {
				_ = json.NewEncoder(os.Stdout).Encode(statusRecord{
					Model: filepath.Base(modelArg), Status: placement.FormatCalibrationStatus(nil),
				})
				return
			}
			fmt.Printf("ggrun launch optimizer: %s\n", placement.FormatCalibrationStatus(nil))
			fmt.Printf("  model: %s\n", filepath.Base(modelArg))
			fmt.Printf("  detail: %v\n", err)
			return
		}
		if jsonOut {
			_ = json.NewEncoder(os.Stdout).Encode(statusRecord{
				Model: decision.ModelBasename, Status: placement.FormatCalibrationStatus(decision), Decision: decision,
			})
			return
		}
		printLaunchOptimizerStatus(decision)
		return
	}

	decisions := placement.ListCalibrationDecisions(cfg.CacheDir, 8)
	if jsonOut {
		status := "no measured winner yet (cold estimate on launch)"
		if len(decisions) > 0 {
			status = placement.FormatCalibrationStatus(&decisions[0])
		}
		_ = json.NewEncoder(os.Stdout).Encode(statusRecord{Status: status, Decisions: decisions})
		return
	}
	if len(decisions) == 0 {
		fmt.Println("ggrun launch optimizer: no measured winner yet (cold estimate on launch)")
		fmt.Println("  inspect a model with: ggrun status <model.gguf>")
		fmt.Println("  dry-run prints the same residency/boundary payload")
		return
	}
	fmt.Println("ggrun launch optimizer")
	for i, decision := range decisions {
		if i == 0 {
			printLaunchOptimizerStatus(&decision)
			continue
		}
		fmt.Printf("  also %s: %s\n", decision.ModelBasename, placement.FormatCalibrationStatus(&decision))
	}
}

func printLaunchOptimizerStatus(decision *placement.CalibrationDecision) {
	if decision == nil {
		fmt.Println("ggrun launch optimizer: no measured winner yet (cold estimate on launch)")
		return
	}
	fmt.Printf("ggrun launch optimizer: %s\n", placement.FormatCalibrationStatus(decision))
	if decision.ModelBasename != "" {
		fmt.Printf("  model:     %s\n", decision.ModelBasename)
	}
	fmt.Printf("  winner:    %s (%s)\n", decision.Winner, decision.ValidationLevel)
	if decision.Finalist != "" {
		fmt.Printf("  finalist:  %s (%s)\n", decision.Finalist, decision.FinalistOutcome)
	}
	if decision.ExploredBoundary != nil {
		b := decision.ExploredBoundary
		fmt.Printf("  explored:  %d candidates (%d feasible, %d need memory admission), batch %d..%d, ubatch %d..%d, parallel %d..%d\n",
			b.CandidateCount, b.FeasibleCount, b.UnmeasuredCount, b.MinBatch, b.MaxBatch, b.MinUBatch, b.MaxUBatch, b.MinParallel, b.MaxParallel)
	}
}

// maybeOptimizeCalibration invokes NanoBeige only when it is explicitly on or
// fully installed in auto mode. Its candidate IDs and metrics come exclusively
// from successful ggrun benchmark runs, and the caller retains a deterministic
// near-tie guard even after schema validation.
func maybeOptimizeCalibration(ctx context.Context, req *launchRequest, cfg *config.Config, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities, scopeKey string, measurements []calibrationMeasurement) (string, bool, error) {
	if cfg == nil || len(measurements) < 2 {
		return "", false, nil
	}
	mode, online := cfg.SupportExpert, cfg.SupportOnline
	if req != nil {
		if req.SupportExpert != "" {
			mode = req.SupportExpert
		}
		online = req.SupportOnline
	}
	if mode == "off" {
		return "", false, nil
	}
	if mode == "auto" && !currentSupportStatus(cfg, caps).Ready {
		return "", false, nil
	}
	incident := calibrationAdvisorIncident(req, model, be, caps, scopeKey, measurements)
	preferred := ""
	if be != nil {
		preferred = be.Path
	}
	decision, report, runErr := runSupportIncidentFn(ctx, cfg, caps, preferred, incident, online)
	var decisionPtr *advisor.Decision
	if runErr == nil {
		decisionPtr = &decision
	}
	history, historyErr := advisor.SaveAnalysis(cfg.CacheDir, incident, decisionPtr, report, runErr)
	if historyErr != nil {
		fmt.Fprintf(os.Stderr, "[support] could not persist optimizer analysis: %v\n", historyErr)
	}
	if runErr != nil {
		fmt.Fprintf(os.Stderr, "[support] optimizer unavailable; deterministic measured score remains authoritative: %v\n", runErr)
		if errors.Is(runErr, advisor.ErrResourceReleaseUnverified) {
			return "", false, runErr
		}
		return "", false, nil
	}
	fmt.Printf("[support] optimizer decision=%s confidence=%.2f; helper release verified; record=%s\n",
		decision.Action, decision.Confidence, history)
	if decision.Action != advisor.ActionSelectCandidate {
		return "", false, nil
	}
	return decision.CandidateID, true, nil
}

func calibrationAdvisorIncident(req *launchRequest, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities, scopeKey string, measurements []calibrationMeasurement) advisor.Incident {
	arch, family, identity := "", "", ""
	if model != nil {
		arch = model.ModelArch
	}
	if be != nil {
		family, identity = backendDialect(be), evidenceBackendCacheTag(be)
	}
	hardware := map[string]string{}
	if caps != nil {
		hardware["ram_total_mb"] = strconv.Itoa(caps.RAM.TotalMB)
		hardware["ram_free_mb"] = strconv.Itoa(caps.RAM.FreeMB)
		for _, gpu := range caps.GPUs {
			prefix := fmt.Sprintf("gpu%d_", gpu.Index)
			hardware[prefix+"name"] = gpu.Name
			hardware[prefix+"total_mb"] = strconv.Itoa(gpu.VRAMTotalMB)
			hardware[prefix+"free_mb"] = strconv.Itoa(gpu.VRAMFreeMB())
		}
	}
	settings := map[string]string{}
	if req != nil {
		settings["context"] = req.CtxFlag
		settings["kv_quality"] = req.KVQuality
		settings["parallel"] = strconv.Itoa(req.Parallel)
	}
	candidates := make([]advisor.Candidate, 0, len(measurements))
	observations := make([]advisor.Observation, 0, len(measurements))
	for index, measured := range measurements {
		properties := map[string]string{}
		if measured.Strategy != nil {
			properties["placement_type"] = string(measured.Strategy.Type)
			properties["kv_placement"] = measured.Strategy.KVPlacement
			properties["cpu_moe_layers"] = strconv.Itoa(measured.Strategy.NCPUMoE)
			properties["main_gpu"] = strconv.Itoa(measured.Strategy.MainGPU)
			properties["mmap"] = strconv.FormatBool(measured.Strategy.MMap)
		}
		properties["agent_prompt_bytes"] = strconv.Itoa(measured.Result.AgentPromptBytes)
		candidates = append(candidates, advisor.Candidate{
			ID: measured.Name, Verified: true, Properties: properties,
			Metrics: map[string]float64{
				"decode_tps": measured.Result.GenTPS, "prefill_tps": measured.Result.PromptTPS,
				"decode_seconds": measured.Result.GenTimeS, "prefill_seconds": measured.Result.PromptTimeS,
				"agent_workflow_seconds": calibrationTurnTime(measured.Result),
				"agent_append_seconds":   measured.Result.AgentTurnTimeS,
				"cache_reused_tokens":    float64(measured.Result.AgentCachedTokens),
				"relative_turn_score":    measured.Score,
			},
		})
		observations = append(observations, advisor.Observation{
			Code: fmt.Sprintf("candidate_%d_measured", index), Component: "calibration",
			Value: calibrationTurnTime(measured.Result), Unit: "seconds", Source: "ggrun_agent_turn_screen", Confidence: "measured",
			Attributes: map[string]string{"candidate_id": measured.Name},
		})
	}
	sum := sha256.Sum256([]byte(scopeKey + "|optimizer"))
	incident := advisor.Incident{
		ID: "opt-" + hex.EncodeToString(sum[:8]), Mode: advisor.ModeOptimizer,
		Architecture: arch, BackendFamily: family, BackendIdentity: identity,
		Workload: requestWorkloadProfile(req, model), ProfileState: "performance_measured",
		Hardware: hardware, Settings: settings, Observations: observations,
		AllowedActions: []advisor.ActionID{advisor.ActionNoAction, advisor.ActionSelectCandidate},
		Candidates:     candidates,
	}
	_ = incident.Normalize()
	return incident
}

// restartPlacement brings the selected measured strategy back up after the
// losing candidate stopped it. A nil return means the restart failed; the
// caller then reports the error and stops any reviewer before exiting, since
// leaving the user with no server after a calibration that already measured a
// working default is worse than failing loudly.
func restartPlacement(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, strategy *placement.Strategy, be *backendInfo, caps *detect.Capabilities, serverArgs []string, window time.Duration, memoryRecovery *launchMemoryRecovery) (*server.Process, *placement.Strategy, []string) {
	p, restoredStrategy, restoredArgs, err := restoreLaunchWithCUDAOOMRecoveryState(req, cfg, model, strategy, be, caps, serverArgs, window, memoryRecovery)
	if err != nil {
		fmt.Fprintf(os.Stderr, "[calibrate] restart of best placement failed: %v\n", err)
		return nil, strategy, serverArgs
	}
	// The start boundary may recover into a different argv; the caller needs
	// the configuration that is actually running, not the one it asked for.
	return p, restoredStrategy, restoredArgs
}
