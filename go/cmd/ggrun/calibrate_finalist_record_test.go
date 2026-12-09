package main

// The measured finalist's numbers and the baseline's own estimate are kept on
// the decision without a schema bump. These tests pin that the fields are
// filled from the finalist's own measurement, that they never change the
// winner or any reuse gate, and that records with and without them load and
// are reused alike.

import (
	"encoding/json"
	"math"
	"os"
	"reflect"
	"strings"
	"testing"

	"github.com/raketenkater/ggrun/pkg/benchmark"
	"github.com/raketenkater/ggrun/pkg/placement"
)

var finalistRecordKeys = []string{
	"finalist_argv_hash", "finalist_tps", "finalist_prompt_tps", "finalist_turn_time_s",
	"finalist_turn_max_s", "finalist_score", "baseline_estimated_agent_cost",
}

func finalistRecordResult(genTPS, promptTPS, turn, turnMax float64) *benchmark.Result {
	r := reusePinResult()
	r.GenTPS, r.PromptTPS = genTPS, promptTPS
	r.AgentTurnTimeS, r.AgentTurnMaxS = turn, turnMax
	r.AgentScenarioTimeS, r.AgentScenarioMaxS = 3*turn, 3*turnMax
	return r
}

func finalistRecordCandidates(baselineCost, finalistCost float64) []placement.CalibrationCandidate {
	return []placement.CalibrationCandidate{
		{Name: "default", Strategy: &placement.Strategy{}, Estimate: placement.CandidateEstimate{AgentCost: baselineCost}},
		{Name: "ubatch-512", Strategy: &placement.Strategy{}, Estimate: placement.CandidateEstimate{AgentCost: finalistCost, Confidence: "derived"}},
		{Name: "batch-4096", Strategy: &placement.Strategy{}, Estimate: placement.CandidateEstimate{AgentCost: finalistCost * 1.1, Confidence: "derived"}},
	}
}

// bestOf is the deterministic selection of runCalibration, unchanged.
func bestOf(measurements []calibrationMeasurement) calibrationMeasurement {
	best := measurements[0]
	for _, measured := range measurements[1:] {
		if calibrationCandidateBetter(measured, best) {
			best = measured
		}
	}
	return best
}

func assertFinalistNumbers(t *testing.T, d *placement.CalibrationDecision, m calibrationMeasurement) {
	t.Helper()
	if d.FinalistTPS != m.Result.GenTPS || d.FinalistPromptTPS != m.Result.PromptTPS ||
		d.FinalistTurnTimeS != calibrationTurnTime(m.Result) || d.FinalistTurnMaxS != calibrationWorstWorkloadTime(m.Result) ||
		d.FinalistScore != m.Score || d.FinalistArgvHash != argvHash(m.Args) {
		t.Fatalf("finalist numbers not kept from %s: %+v", m.Name, d)
	}
}

func TestBaselineWonDecisionKeepsFinalistMeasurement(t *testing.T) {
	baseline := finalistRecordResult(40, 800, 10, 11)
	slower := finalistRecordResult(36, 700, 12, 14)
	measurements := []calibrationMeasurement{
		{Name: "default", Args: []string{"-m", "m.gguf", "-ub", "1024"}, Result: baseline, Score: 1},
		{Name: "ubatch-512", Args: []string{"-m", "m.gguf", "-ub", "512"}, Result: slower, Score: calibrationScore(slower, baseline)},
	}
	best := bestOf(measurements)
	if best.Name != "default" {
		t.Fatalf("fixture: slower finalist won: %s", best.Name)
	}
	d := newCalibrationDecision("scope", nil, baseline, best)
	annotateOptimizationDecision(d, finalistRecordCandidates(0.05, 0.06), measurements)

	if d.Winner != "default" || d.FinalistOutcome != "baseline-won" || d.Finalist != "ubatch-512" {
		t.Fatalf("winner or outcome changed: %+v", d)
	}
	if d.WinnerTPS != baseline.GenTPS || d.WinnerTurnTimeS != d.DefaultTurnTimeS || d.WinnerScore != 1 {
		t.Fatalf("winner fields no longer repeat the baseline: %+v", d)
	}
	assertFinalistNumbers(t, d, measurements[1])
	if d.FinalistScore >= 1 || d.FinalistTurnTimeS <= d.DefaultTurnTimeS {
		t.Fatalf("the record does not show by how much the finalist lost: %+v", d)
	}
	if d.BaselineEstimatedCost != 0.05 || d.FinalistEstimatedCost != 0.06 {
		t.Fatalf("estimates baseline=%v finalist=%v, want 0.05 and 0.06", d.BaselineEstimatedCost, d.FinalistEstimatedCost)
	}
	if !automaticCalibrationEvidenceValid(d) {
		t.Fatalf("measured baseline-won comparison was rejected: %+v", d)
	}

	// Every new key reaches the file and reads back unchanged.
	d.SchemaVersion = placement.CalibrationSchemaVersion
	d.ValidationLevel = placement.CalibrationValidationWorkflow
	d.MeasuredAt = "2026-12-09T00:00:00Z"
	dir := t.TempDir()
	path, err := placement.SaveCalibrationDecision(dir, *d)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var fields map[string]any
	if err := json.Unmarshal(raw, &fields); err != nil {
		t.Fatal(err)
	}
	for _, key := range finalistRecordKeys {
		if _, ok := fields[key]; !ok {
			t.Errorf("saved decision lacks %s: %s", key, raw)
		}
	}
	got, err := placement.LoadCalibrationDecision(dir, "scope")
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, d) {
		t.Fatalf("round trip changed the decision:\n got %+v\nwant %+v", got, d)
	}
}

func TestPromotedDecisionKeepsBothSides(t *testing.T) {
	baseline := finalistRecordResult(40, 800, 10, 11)
	faster := finalistRecordResult(44, 900, 8, 9)
	measurements := []calibrationMeasurement{
		{Name: "default", Args: []string{"-m", "m.gguf"}, Result: baseline, Score: 1},
		{Name: "ubatch-512", Args: []string{"-m", "m.gguf", "-ub", "512"}, Result: faster, Score: calibrationScore(faster, baseline)},
	}
	best := bestOf(measurements)
	if best.Name != "ubatch-512" {
		t.Fatalf("fixture: faster finalist lost: %s", best.Name)
	}
	d := newCalibrationDecision("scope", nil, baseline, best)
	annotateOptimizationDecision(d, finalistRecordCandidates(0.05, 0.04), measurements)

	if d.Winner != "ubatch-512" || d.FinalistOutcome != "promoted" {
		t.Fatalf("winner or outcome changed: %+v", d)
	}
	if d.DefaultTPS != baseline.GenTPS || d.DefaultTurnTimeS != calibrationTurnTime(baseline) || d.DefaultScore != 1 {
		t.Fatalf("baseline side lost: %+v", d)
	}
	assertFinalistNumbers(t, d, measurements[1])
	if d.FinalistTPS != d.WinnerTPS || d.FinalistPromptTPS != d.WinnerPromptTPS || d.FinalistTurnTimeS != d.WinnerTurnTimeS ||
		d.FinalistTurnMaxS != d.WinnerTurnMaxS || d.FinalistScore != d.WinnerScore {
		t.Fatalf("promoted finalist numbers differ from the winner fields: %+v", d)
	}
	if d.BaselineEstimatedCost != 0.05 || d.FinalistEstimatedCost != 0.04 {
		t.Fatalf("estimates baseline=%v finalist=%v", d.BaselineEstimatedCost, d.FinalistEstimatedCost)
	}
}

// Under --calibrate on a later candidate can win; the finalist fields still
// describe the finalist (measurements[1]), never the winner.
func TestFinalistNumbersComeFromTheFinalistNotTheWinner(t *testing.T) {
	baseline := finalistRecordResult(40, 800, 10, 11)
	slower := finalistRecordResult(36, 700, 12, 14)
	fastest := finalistRecordResult(48, 950, 7, 8)
	measurements := []calibrationMeasurement{
		{Name: "default", Result: baseline, Score: 1},
		{Name: "ubatch-512", Args: []string{"-ub", "512"}, Result: slower, Score: calibrationScore(slower, baseline)},
		{Name: "batch-4096", Args: []string{"-b", "4096"}, Result: fastest, Score: calibrationScore(fastest, baseline)},
	}
	best := bestOf(measurements)
	if best.Name != "batch-4096" {
		t.Fatalf("fixture: winner %s", best.Name)
	}
	d := newCalibrationDecision("scope", nil, baseline, best)
	annotateOptimizationDecision(d, finalistRecordCandidates(0.05, 0.06), measurements)
	if d.Winner != "batch-4096" || d.Finalist != "ubatch-512" || d.FinalistOutcome != "baseline-won" {
		t.Fatalf("winner/finalist changed: %+v", d)
	}
	assertFinalistNumbers(t, d, measurements[1])
}

// No measured finalist: none of the new keys appear, and an infinite baseline
// estimate is dropped rather than making the decision unsavable.
func TestUnmeasuredFinalistAddsNoKeysAndInfiniteEstimateStillSaves(t *testing.T) {
	baseline := finalistRecordResult(40, 800, 10, 11)
	measurements := []calibrationMeasurement{{Name: "default", Result: baseline, Score: 1}}
	d := newCalibrationDecision("scope-unmeasured", nil, baseline, measurements[0])
	annotateOptimizationDecision(d, finalistRecordCandidates(math.Inf(1), 0.06), measurements)
	if d.FinalistOutcome != "unavailable" {
		t.Fatalf("outcome %q, want unavailable", d.FinalistOutcome)
	}
	path, err := placement.SaveCalibrationDecision(t.TempDir(), *d)
	if err != nil {
		t.Fatalf("decision with an infinite baseline estimate is unsavable: %v", err)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	for _, key := range finalistRecordKeys {
		if strings.Contains(string(raw), `"`+key+`"`) {
			t.Errorf("unmeasured decision carries %s: %s", key, raw)
		}
	}
}

// A measured finalist whose winner restart failed is recorded as unmeasured
// (markFinalistUnmeasured); its completed measurement is kept on purpose,
// since the failure class says why it was not served.
func TestWinnerRestartFailureKeepsTheCompletedFinalistMeasurement(t *testing.T) {
	baseline := finalistRecordResult(40, 800, 10, 11)
	faster := finalistRecordResult(44, 900, 8, 9)
	measurements := []calibrationMeasurement{
		{Name: "default", Result: baseline, Score: 1},
		{Name: "ubatch-512", Args: []string{"-ub", "512"}, Result: faster, Score: calibrationScore(faster, baseline)},
	}
	d := newCalibrationDecision("scope", nil, baseline, measurements[0])
	annotateOptimizationDecision(d, finalistRecordCandidates(0.05, 0.04), measurements)
	markFinalistUnmeasured(d, nil)
	if d.Winner != "default" || d.FinalistOutcome != placement.FinalistOutcomeUnmeasured {
		t.Fatalf("restart-failure bookkeeping changed: %+v", d)
	}
	assertFinalistNumbers(t, d, measurements[1])
}

func TestFinalistRecordRoundTripsThroughTheCache(t *testing.T) {
	req, cfg, model, be, caps, strategy := reusePinFixture(t)
	first := calibrationPlan(req, cfg, model, be, caps, strategy)
	if len(first) < 2 {
		t.Fatalf("fixture produced no automatic finalist: %v", reusePinNames(first))
	}
	scope := calibrationScope(req, model, be, caps, strategy)
	d := reusePinMeasuredDecision(t, scope, model, first)
	d.ValidationLevel = placement.CalibrationValidationWorkflow
	d.SchemaVersion = placement.CalibrationSchemaVersion
	d.MeasuredAt = "2026-12-09T00:00:00Z"
	if d.FinalistTPS == 0 || d.FinalistScore == 0 {
		t.Fatalf("fixture decision has no finalist numbers: %+v", d)
	}
	if _, err := placement.SaveCalibrationDecision(cfg.CacheDir, *d); err != nil {
		t.Fatal(err)
	}
	got, err := placement.LoadCalibrationDecision(cfg.CacheDir, scope.String())
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, d) {
		t.Fatalf("round trip changed the decision:\n got %+v\nwant %+v", got, d)
	}
}

// An old record (current schema, written before these fields existed) and a
// record from a newer build (an unknown extra key) both load and suppress the
// search on an identical launch, with the same gate answers as the full one.
func TestOldAndNewRecordShapesAreReusedAlike(t *testing.T) {
	req, cfg, model, be, caps, strategy := reusePinFixture(t)
	first := calibrationPlan(req, cfg, model, be, caps, strategy)
	if len(first) < 2 {
		t.Fatalf("fixture produced no automatic finalist: %v", reusePinNames(first))
	}
	scope := calibrationScope(req, model, be, caps, strategy)
	d := reusePinMeasuredDecision(t, scope, model, first)
	d.ValidationLevel = placement.CalibrationValidationWorkflow
	d.SchemaVersion = placement.CalibrationSchemaVersion
	path, err := placement.SaveCalibrationDecision(cfg.CacheDir, *d)
	if err != nil {
		t.Fatal(err)
	}
	full, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var fields map[string]any
	if err := json.Unmarshal(full, &fields); err != nil {
		t.Fatal(err)
	}
	for _, key := range finalistRecordKeys {
		if _, ok := fields[key]; !ok && key != "finalist_argv_hash" && key != "baseline_estimated_agent_cost" {
			t.Fatalf("fixture record lacks %s: %s", key, full)
		}
	}

	write := func(t *testing.T, mutate func(map[string]any)) {
		t.Helper()
		m := map[string]any{}
		for k, v := range fields {
			m[k] = v
		}
		mutate(m)
		data, err := json.Marshal(m)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, data, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	shapes := map[string]func(map[string]any){
		"old record without the fields": func(m map[string]any) {
			for _, key := range finalistRecordKeys {
				delete(m, key)
			}
		},
		"record with an unknown newer field": func(m map[string]any) {
			m["finalist_future_field"] = []any{1.0, "x"}
		},
	}
	for name, mutate := range shapes {
		t.Run(name, func(t *testing.T) {
			write(t, mutate)
			loaded, err := placement.LoadCalibrationDecision(cfg.CacheDir, scope.String())
			if err != nil {
				t.Fatalf("record did not load: %v", err)
			}
			if loaded.Winner != d.Winner || loaded.Finalist != d.Finalist || loaded.FinalistOutcome != d.FinalistOutcome {
				t.Fatalf("loaded decision differs: %+v", loaded)
			}
			if automaticCalibrationEvidenceValid(loaded) != automaticCalibrationEvidenceValid(d) ||
				loaded.AutomaticEligible() != d.AutomaticEligible() ||
				loaded.SuppressesAutomaticAdmissionRetry(d.Finalist) != d.SuppressesAutomaticAdmissionRetry(d.Finalist) {
				t.Fatalf("gate answers differ from the full record: %+v", loaded)
			}
			if got := calibrationPlan(req, cfg, model, be, caps, strategy); len(got) != 0 {
				t.Errorf("identical launch re-searched (%v)", reusePinNames(got))
			}
		})
	}
}
