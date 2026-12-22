package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/libhub"
	"github.com/raketenkater/ggrun/pkg/placement"
	"github.com/raketenkater/ggrun/pkg/specbench"
)

type specTestConfiguration struct {
	Name       string           `json:"name"`
	DraftMax   int              `json:"draft_max,omitempty"`
	Context    int              `json:"context_size"`
	Parallel   int              `json:"parallel"`
	DraftPath  string           `json:"draft_path,omitempty"`
	LaunchID   string           `json:"launch_identity,omitempty"`
	Result     specbench.Result `json:"result"`
	Skipped    bool             `json:"skipped,omitempty"`
	SkipReason string           `json:"skip_reason,omitempty"`
}

type specTestReport struct {
	Model           string                  `json:"model"`
	BackendIdentity string                  `json:"backend_identity"`
	MeasuredAt      string                  `json:"measured_at"`
	Rounds          int                     `json:"rounds"`
	Configurations  []specTestConfiguration `json:"configurations"`
}

func cmdSpecTest(args []string) {
	if err := runSpecTest(args); err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
}

// specTestMode names the speculative path under test.
//
// This command was written around MTP and hardcoded it throughout, so the only
// harness able to prove a speculative win could not evaluate DFlash, EAGLE-3 or
// a plain draft model. On a mixture-of-experts model served from system RAM
// that is the wrong thing to be unable to measure: a forward pass costs nearly
// the same whether it carries one token or many, which makes speculation the
// largest available lever and the one most in need of proof.
type specTestMode struct {
	Flag  string              // --spec value
	Label string              // human-readable, used in every message
	Draft placement.DraftType // draft type the plan must actually select
}

var specTestModes = map[string]specTestMode{
	"mtp":    {Flag: "mtp", Label: "MTP", Draft: placement.DraftMTP},
	"dflash": {Flag: "dflash", Label: "DFlash", Draft: placement.DraftDFlash},
	"eagle3": {Flag: "eagle3", Label: "EAGLE-3", Draft: placement.DraftEagle3},
	"draft":  {Flag: "draft", Label: "draft model", Draft: placement.DraftModel},
}

// resolveSpecTestMode picks the path to test. MTP remains the default so an
// existing invocation keeps its meaning.
func resolveSpecTestMode(requested string) (specTestMode, error) {
	requested = strings.ToLower(strings.TrimSpace(requested))
	if requested == "" || requested == "auto" || requested == "off" {
		requested = "mtp"
	}
	mode, ok := specTestModes[requested]
	if !ok {
		names := make([]string, 0, len(specTestModes))
		for name := range specTestModes {
			names = append(names, name)
		}
		sort.Strings(names)
		return specTestMode{}, fmt.Errorf(
			"spec-test cannot evaluate --spec %q; supported: %s", requested, strings.Join(names, ", "))
	}
	return mode, nil
}

// runSpecTest benchmarks the stable target-only placement against the exact
// speculative placement at ceilings 1-4. Auto never consumes a result unless
// this command proves correctness, repeated stability, end-to-end speed, and
// the requested parallel/long-context workload for the exact
// artifact/backend/hardware scope.
func runSpecTest(args []string) error {
	req, err := parseLaunchArgs(args)
	if err != nil {
		return err
	}
	if req.ModelPath == "" {
		return fmt.Errorf("usage: ggrun spec-test <model.gguf> [--spec mtp|dflash|eagle3|draft] [--rounds 2] [--ctx 1048576] [--parallel 4]")
	}
	if err := guardPortFree(req.Port, "spec-test"); err != nil {
		return err
	}
	mode, err := resolveSpecTestMode(req.SpecMode)
	if err != nil {
		return err
	}
	fmt.Printf("[spec-test] evaluating %s against a target-only baseline\n", mode.Label)

	cfg, loadErr := config.Load()
	if loadErr != nil {
		return fmt.Errorf("load config: %w", loadErr)
	}
	rounds, err := roundsFromArgs(args, 2)
	if err != nil {
		return err
	}
	if rounds < 2 {
		return fmt.Errorf("spec-test requires at least 2 rounds")
	}
	req.ModelPath = resolveModelPath(req.ModelPath, cfg.ModelDir)
	model, err := parseModel(req.ModelPath)
	if err != nil {
		return fmt.Errorf("parse model: %w", err)
	}
	caps, err := detect.Detect()
	if err != nil {
		return fmt.Errorf("detect hardware: %w", err)
	}
	if err := reservedGPUsUnsupported("spec-test", "", cfg, req, caps, detect.HostCards); err != nil {
		return err
	}
	be := resolveLaunchBackend(req, model, caps)
	if be == nil {
		return fmt.Errorf("backend resolution: %s", backendUnavailableMessage(req))
	}
	if err := installAMDGuard(req, caps, be, amdHostChecksFromConfig(cfg), filepath.Join(cfg.CacheDir, "amd-watchdog")); err != nil {
		return err
	}
	if env := applyGPUVisibility(req, backendDialect(be)); env != "" {
		fmt.Printf("[spec-test] GPU restriction: %s\n", env)
	}
	applyVulkanDeviceOrder(req, be, caps)
	if hubDir, ok, setupErr := libhub.Setup(be.Path); setupErr != nil {
		fmt.Fprintf(os.Stderr, "[spec-test] warning: lib hub: %v\n", setupErr)
	} else if ok {
		os.Setenv("LLM_SERVER_LIB_HUB", hubDir)
		defer libhub.Cleanup(hubDir)
	}

	report := specTestReport{
		Model: req.ModelPath, BackendIdentity: be.Identity,
		MeasuredAt: time.Now().UTC().Format(time.RFC3339), Rounds: rounds,
	}

	// The core matrix is deterministic and compares target-only against MTP,
	// not the model's variable-length thinking budget. Reasoning models can spend
	// the entire short answer budget in reasoning_content and never emit the
	// verification marker, making a healthy baseline look broken. The extended
	// matrix tracks thinking on/off separately; keep this first proof explicit.
	testReq := *req
	testReq.Benchmark = true
	fmt.Println("[spec-test] deterministic matrix: reasoning off")
	baselineReq := testReq
	baselineReq.SpecMode = "off"
	baseline, baselineStrategy, err := runSpecConfiguration(&baselineReq, cfg, caps, model, be, rounds, 0, mode)
	if err != nil {
		report.Configurations = append(report.Configurations, baseline)
		reportPath, saveErr := saveSpecTestReport(cfg.CacheDir, report)
		if saveErr != nil {
			return fmt.Errorf("baseline: %w (also failed to save raw report: %v)", err, saveErr)
		}
		fmt.Printf("[spec-test] baseline failures: %s\n", specFailureSummary(baseline.Result))
		return fmt.Errorf("baseline: %w; raw report: %s", err, reportPath)
	}
	report.Configurations = append(report.Configurations, baseline)
	fmt.Printf("[spec-test] baseline: %.2f tok/s, %.2fs mean wall, %.2f prompt tok/s\n",
		baseline.Result.MedianGenerateTPS, baseline.Result.MeanWallSeconds, baseline.Result.MedianPromptTPS)

	bestEligibleIndex := -1
	bestEligibleWallGain := -1e9
	bestStableIndex := -1
	bestStableWallGain := -1e9
	for ceiling := 1; ceiling <= 4; ceiling++ {
		specReq := testReq
		specReq.SpecMode = mode.Flag
		specReq.SpecDraftMax = ceiling
		result, strategy, runErr := runSpecConfiguration(&specReq, cfg, caps, model, be, rounds, ceiling, mode)
		if runErr != nil {
			result.Skipped = true
			result.SkipReason = runErr.Error()
			fmt.Printf("[spec-test] %s ceiling %d skipped: %v\n", mode.Label, ceiling, runErr)
		} else if strategy.ContextSize != baselineStrategy.ContextSize || strategy.Parallel != baselineStrategy.Parallel {
			result.Skipped = true
			result.SkipReason = mode.Label + " changed context or parallelism relative to baseline"
			fmt.Printf("[spec-test] %s ceiling %d rejected: %s\n", mode.Label, ceiling, result.SkipReason)
		} else {
			decodeGain := percentGain(result.Result.MedianGenerateTPS, baseline.Result.MedianGenerateTPS)
			wallGain := inversePercentGain(result.Result.MeanWallSeconds, baseline.Result.MeanWallSeconds)
			promptRegression := percentRegression(result.Result.MedianPromptTPS, baseline.Result.MedianPromptTPS)
			lengthDelta := absolutePercentDelta(result.Result.MeanGenerated, baseline.Result.MeanGenerated)
			fmt.Printf("[spec-test] %s ceiling %d: %.2f tok/s (%+.2f%%), %.2fs wall (%+.2f%%), accept %.1f%%\n",
				mode.Label, ceiling, result.Result.MedianGenerateTPS, decodeGain, result.Result.MeanWallSeconds, wallGain, result.Result.DraftAcceptRate*100)
			if result.Result.CorrectnessPassed && result.Result.StabilityPassed {
				if wallGain > bestStableWallGain {
					bestStableIndex = len(report.Configurations)
					bestStableWallGain = wallGain
				}
				longProofOK := result.Context/result.Parallel < 60000 || result.Result.MaxPromptTokens >= 60000
				if decodeGain >= 2 && wallGain >= 2 && promptRegression <= 5 && lengthDelta <= 10 && longProofOK && wallGain > bestEligibleWallGain {
					bestEligibleIndex = len(report.Configurations)
					bestEligibleWallGain = wallGain
				}
			}
		}
		report.Configurations = append(report.Configurations, result)
	}

	reportPath, err := saveSpecTestReport(cfg.CacheDir, report)
	if err != nil {
		return fmt.Errorf("save raw report: %w", err)
	}
	fmt.Printf("[spec-test] raw report: %s\n", reportPath)
	bestIndex := bestEligibleIndex
	if bestIndex < 0 {
		bestIndex = bestStableIndex
	}
	if bestIndex < 0 {
		return fmt.Errorf("no %s ceiling completed correctness and stability checks; Auto remains off", mode.Label)
	}

	best := report.Configurations[bestIndex]
	opts := placementOptionsFromRequest(&testReq, model, be, cfg.CacheDir)
	opts.ContextSize = best.Context
	opts.Parallel = best.Parallel
	scope := placement.NewSpecProfileScope(model, caps, opts, mode.Flag, best.DraftPath)
	decodeGain := percentGain(best.Result.MedianGenerateTPS, baseline.Result.MedianGenerateTPS)
	wallGain := inversePercentGain(best.Result.MeanWallSeconds, baseline.Result.MeanWallSeconds)
	promptRegression := percentRegression(best.Result.MedianPromptTPS, baseline.Result.MedianPromptTPS)
	lengthDelta := absolutePercentDelta(best.Result.MeanGenerated, baseline.Result.MeanGenerated)
	profile := placement.SpecPerformanceProfile{
		Scope: scope, LaunchIdentity: best.LaunchID, DraftMax: best.DraftMax,
		BaselineTPS: baseline.Result.MedianGenerateTPS, SpeculativeTPS: best.Result.MedianGenerateTPS,
		ImprovementPct: decodeGain, WallImprovementPct: wallGain, PromptRegressionPct: promptRegression, OutputLengthDeltaPct: lengthDelta,
		PromptCases: len(specbench.Prompts(false)), RepeatedRounds: rounds, MaxPromptTokens: best.Result.MaxPromptTokens,
		CorrectnessPassed: best.Result.CorrectnessPassed, StabilityPassed: best.Result.StabilityPassed,
		ParallelLoadPassed: best.Parallel <= 1 || best.Result.StabilityPassed, Complete: true,
	}
	profilePath, err := placement.SaveSpecPerformanceProfile(cfg.CacheDir, profile)
	if err != nil {
		return fmt.Errorf("save performance profile: %w", err)
	}
	if ok, reason := profile.AutoEligible(); !ok {
		fmt.Printf("[spec-test] profile saved but Auto remains off: %s\n", reason)
	} else {
		fmt.Printf("[spec-test] verified %s ceiling %d; Auto is enabled for this exact runtime scope\n", mode.Label, best.DraftMax)
	}
	fmt.Printf("[spec-test] profile: %s\n", profilePath)
	return nil
}

func specFailureSummary(result specbench.Result) string {
	failures := make([]string, 0)
	for _, sample := range result.Samples {
		if sample.Correct {
			continue
		}
		reason := sample.Error
		if reason == "" {
			reason = "verification failed"
		}
		failures = append(failures, sample.Prompt+": "+reason)
		if len(failures) == 5 {
			break
		}
	}
	if len(failures) == 0 {
		return "stability proof incomplete"
	}
	return strings.Join(failures, "; ")
}

func runSpecConfiguration(req *launchRequest, cfg *config.Config, caps *detect.Capabilities, model *placement.ModelProfile, be *backendInfo, rounds, ceiling int, mode specTestMode) (specTestConfiguration, *placement.Strategy, error) {
	name := "baseline"
	if ceiling > 0 {
		name = fmt.Sprintf("%s-%d", mode.Flag, ceiling)
	}
	opts := placementOptionsFromRequest(req, model, be, cfg.CacheDir)
	strategy, err := placement.Compute(caps, model, opts)
	if err != nil {
		return specTestConfiguration{Name: name, DraftMax: ceiling}, nil, err
	}
	claudeCodeSlotAdjust(strategy, model, req.ClaudeCode, req.ParallelSet, req.BatchSizeSet, req.UBatchSizeSet)
	if ceiling > 0 && (strategy.Draft == nil || strategy.Draft.Type != mode.Draft) {
		return specTestConfiguration{Name: name, DraftMax: ceiling}, strategy, fmt.Errorf("no compatible %s path for selected backend", mode.Label)
	}
	serverArgs := buildLaunchServerArgs(req, cfg, be, caps, model, strategy)
	fmt.Printf("[spec-test] loading %s: %s\n", name, displayCommand(serverArgs))
	p, finalStrategy, finalArgs, err := startLaunchWithCUDAOOMRecovery(req, cfg, model, strategy, be, caps, serverArgs, autoStartupTimeout(model))
	if err != nil {
		return specTestConfiguration{Name: name, DraftMax: ceiling}, finalStrategy, err
	}
	defer p.Stop()
	if ceiling > 0 && (finalStrategy.Draft == nil || finalStrategy.Draft.Type != mode.Draft || finalStrategy.Draft.DraftMax != ceiling) {
		return specTestConfiguration{Name: name, DraftMax: ceiling}, finalStrategy, fmt.Errorf("startup safety re-plan disabled or changed %s", mode.Label)
	}
	parallel := finalStrategy.Parallel
	if parallel < 1 {
		parallel = 1
	}
	include60K := finalStrategy.ContextSize/parallel >= 60000
	timeout := 30 * time.Minute
	if model.IsMoE {
		timeout = 2 * time.Hour
	}
	modelName := filepath.Base(req.ModelPath)
	if req.ClaudeCode {
		modelName = "local"
	}
	result := (&specbench.Runner{
		BaseURL: fmt.Sprintf("http://127.0.0.1:%d", req.Port), Model: modelName,
		Timeout: timeout, Rounds: rounds, Parallel: parallel, Include60K: include60K,
	}).Run()
	draftPath := ""
	if finalStrategy.Draft != nil {
		draftPath = finalStrategy.Draft.Path
	}
	configuration := specTestConfiguration{
		Name: name, DraftMax: ceiling, Context: finalStrategy.ContextSize,
		Parallel: parallel, DraftPath: draftPath, LaunchID: specLaunchIdentity(finalArgs), Result: result,
	}
	if !result.CorrectnessPassed || !result.StabilityPassed {
		return configuration, finalStrategy, fmt.Errorf("request correctness or repeated stability failed")
	}
	return configuration, finalStrategy, nil
}

func percentGain(candidate, baseline float64) float64 {
	if baseline <= 0 {
		return -100
	}
	return (candidate/baseline - 1) * 100
}

func inversePercentGain(candidate, baseline float64) float64 {
	if candidate <= 0 || baseline <= 0 {
		return -100
	}
	return (baseline/candidate - 1) * 100
}

func percentRegression(candidate, baseline float64) float64 {
	if baseline <= 0 || candidate >= baseline {
		return 0
	}
	return (baseline - candidate) / baseline * 100
}

func absolutePercentDelta(candidate, baseline float64) float64 {
	if baseline <= 0 {
		return 100
	}
	delta := (candidate - baseline) / baseline * 100
	if delta < 0 {
		return -delta
	}
	return delta
}

func saveSpecTestReport(cacheDir string, report specTestReport) (string, error) {
	if cacheDir == "" {
		home, _ := os.UserHomeDir()
		cacheDir = filepath.Join(home, ".cache", "ggrun")
	}
	dir := filepath.Join(cacheDir, "spec-results")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return "", err
	}
	data, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		return "", err
	}
	path := filepath.Join(dir, fmt.Sprintf("spec-%d.json", time.Now().UTC().Unix()))
	tmp := path + fmt.Sprintf(".%d.tmp", os.Getpid())
	if err := os.WriteFile(tmp, data, 0o600); err != nil {
		return "", err
	}
	if err := os.Rename(tmp, path); err != nil {
		_ = os.Remove(tmp)
		return "", err
	}
	return path, nil
}

// roundsFromArgs reads --rounds N (or --rounds=N); fallback when absent.
func roundsFromArgs(args []string, fallback int) (int, error) {
	if fallback <= 0 {
		fallback = 8
	}
	for i := 0; i < len(args); i++ {
		if key, val, ok := strings.Cut(args[i], "="); ok && (key == "--rounds" || key == "-rounds") {
			return parsePositiveFlag(key, val)
		}
		if args[i] == "--rounds" || args[i] == "-rounds" {
			if i+1 >= len(args) {
				return 0, fmt.Errorf("%s requires a value", args[i])
			}
			return parsePositiveFlag(args[i], args[i+1])
		}
	}
	return fallback, nil
}
