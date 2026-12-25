//go:build linux

package main

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
	"github.com/raketenkater/ggrun/pkg/server"
)

var oneLaunchNVIDIA12 = oneLaunchHost{inventory: "gpu12", devices: []string{"CUDA0"}}

// A plan with the minimum context per agent, or with the cache of a typed one
// on the GPUs, that the memory check refuses gives way to the plan of before:
// dry run and launch then show and start exactly the argv they have without
// that rule.
func TestRefusedPlanStartsThePlanOfBefore(t *testing.T) {
	launchOrderTestEnv(t)
	oneLaunchFakeSMI(t)
	for _, tc := range []struct {
		name, full string
		typed      []string
		cache      string // of the plan that is refused
		says       []string
	}{
		{"minimum", "ctx >= 204800", nil, "--no-kv-offload", []string{"the plan with the minimum context per agent (204800 tokens) does not start", "below the minimum of 204800 per agent"}},
		{"typed", "kv", []string{"--ctx-size", "32768"}, "--kv-offload", []string{"the plan with the whole cache on the GPUs does not start"}},
	} {
		for _, launch := range []bool{false, true} {
			launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: fmt.Sprintf("%s/launch=%v", tc.name, launch)}}, func(t *testing.T) {
				model := goldenPlanModels["moe"]
				args := append([]string{model().Path, "--port", strconv.Itoa(oneLaunchFreePort(t))}, tc.typed...)
				t.Setenv(contextFallbackEnv, "1")
				before, _ := oneLaunchArgv(t, oneLaunchNVIDIA12, model(), 600, launch, args)
				t.Setenv(contextFallbackEnv, "")
				ruled, _ := oneLaunchArgv(t, oneLaunchNVIDIA12, model(), 600, launch, args)
				if !slices.Contains(ruled, tc.cache) || slices.Contains(before, tc.cache) || tc.typed == nil && argValue(ruled, "--ctx-size") != strconv.Itoa(placement.AgentContextMinimum) {
					t.Fatalf("the case needs another plan than before:\n%q\n%q", ruled, before)
				}
				full := oneLaunchNVIDIA12
				full.full = tc.full
				var refused []string
				log := captureStderr(t, func() { refused, _ = oneLaunchArgv(t, full, model(), 600, launch, args) })
				if !slices.Equal(refused, before) {
					t.Errorf("argv after the refusal:\n%q\nwithout the rule:\n%q", refused, before)
				}
				for i, says := range tc.says {
					// The stand-in backend of a launch exits, so only a dry run
					// gets to say what the context is now.
					if told := strings.Count(log, says); told != 1 && (i == 0 || !launch) {
						t.Errorf("%q is said %d times:\n%s", says, told, log)
					}
				}
			})
		}
	}
}

// The warning about a typed context comes only when the GPUs do not hold it.
func TestTypedContextWarnsOnlyWhenTheCacheLeavesTheGPUs(t *testing.T) {
	launchOrderTestEnv(t)
	oneLaunchFakeSMI(t)
	t.Cleanup(func() { ctxOffloadWarning = sync.Once{} })
	for ctx, warns := range map[string]bool{"98304": false, "204800": true} {
		t.Run(ctx, func(t *testing.T) {
			ctxOffloadWarning = sync.Once{}
			model := goldenPlanModels["moe"]()
			req, in, _ := oneLaunchInputs(t, oneLaunchNVIDIA12, model, 600, []string{model.Path, "--ctx-size", ctx})
			caps, err := in.Detect()
			if err != nil {
				t.Fatal(err)
			}
			var plan *placement.Strategy
			log := captureStderr(t, func() {
				plan, err = placement.Compute(caps, model, placementOptionsFromRequestCaps(req, model, goldenPlanBackend(t, ""), t.TempDir(), caps))
			})
			if err != nil || (plan.KVPlacement == "cpu") != warns {
				t.Fatalf("the case needs the cache in RAM = %v: %+v %v", warns, plan, err)
			}
			if said := strings.Contains(log, "exceeds what fits in VRAM (69632)") && strings.Contains(log, "--ctx 69632 keeps it resident"); said != warns {
				t.Errorf("warned = %v:\n%s", said, log)
			}
		})
	}
}

// The same when the backend itself dies on the raised plan: that one is loaded,
// then the plan of before is, and serves.
func TestFailedLoadOfTheMinimumServesThePlanOfBefore(t *testing.T) {
	if _, err := exec.LookPath("python3"); err != nil {
		t.Skip("python3 serves the stand-in backend's /health")
	}
	launchOrderTestEnv(t)
	oneLaunchFakeSMI(t)
	launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: "dies at the minimum"}}, func(t *testing.T) {
		model := goldenPlanModels["moe"]()
		req, in, started := oneLaunchInputs(t, oneLaunchNVIDIA12, model, 600, []string{model.Path, "--port", strconv.Itoa(oneLaunchFreePort(t))})
		script := `#!/bin/sh
case " $* " in *" --version "*) exit 0 ;; esac
echo "$*" >> '` + started + `'
case " $* " in *" --ctx-size 204800 "*) echo "E CUDA error: out of memory" >&2; exit 1 ;; esac
port=; prev=
for a in "$@"; do [ "$prev" = --port ] && port=$a; prev=$a; done
exec python3 -c '
import http.server, sys
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"{}")
    def log_message(self, *a):
        pass
http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
' "$port"
`
		if err := os.WriteFile(filepath.Join(filepath.Dir(started), "llama-server"), []byte(script), 0o755); err != nil {
			t.Fatal(err)
		}
		plan, planErr := planLaunch(req, in)
		if planErr != nil || plan.Strategy.Fallback == nil {
			t.Fatalf("the fixture's plan is not raised: %+v %v", plan, planErr)
		}
		t.Cleanup(plan.discardScratch)
		before := plan.Strategy.Fallback
		var served *placement.Strategy
		var args []string
		log := captureStderr(t, func() {
			p, strategy, servedArgs, err := startLaunchWithCUDAOOMRecoveryState(req, plan.Config, model, plan.Strategy, plan.Backend, plan.Caps, plan.ServerArgv, 30*time.Second, newLaunchMemoryRecovery())
			if p != nil {
				defer p.Stop()
			}
			if err != nil {
				t.Error(err)
			}
			served, args = strategy, servedArgs
		})
		loads := loadedArgvs(t, started)
		if first, last := loads[0], loads[len(loads)-1]; !strings.Contains(first, "--ctx-size 204800 ") || strings.Contains(last, "--ctx-size 204800 ") {
			t.Fatalf("loads:\n%s\n%s", strings.Join(loads, "\n"), log)
		}
		if served == nil {
			t.Fatalf("nothing serves:\n%s", log)
		}
		if served.ContextSize != before.ContextSize || served.KVPlacement != "gpu" || argValue(args, "--ctx-size") != strconv.Itoa(before.ContextSize) {
			t.Errorf("serves %d tokens with the cache on %s, want the plan of before %+v", served.ContextSize, served.KVPlacement, before)
		}
		if strings.Count(log, "below the minimum of 204800 per agent") != 1 {
			t.Errorf("the user is not told once what the context is now:\n%s", log)
		}
	})
}

// A typed context below the minimum keeps the re-plans of its own size: more
// experts go to RAM, the context and the place of its cache stay.
func TestRecoveryKeepsATypedContextOnTheGPUs(t *testing.T) {
	launchOrderTestEnv(t)
	model := goldenPlanModels["moe"]()
	req, in, _ := oneLaunchInputs(t, oneLaunchHost{inventory: "gpu24", devices: []string{"CUDA0"}}, model, 600, []string{model.Path, "--ctx-size", "32768"})
	caps, err := in.Detect()
	if err != nil {
		t.Fatal(err)
	}
	be, cfg := goldenPlanBackend(t, ""), &config.Config{CacheDir: t.TempDir()}
	typed, err := placement.Compute(caps, model, placementOptionsFromRequest(req, model, be, cfg.CacheDir))
	if err != nil || typed.Fallback == nil || typed.KVPlacement != "gpu" {
		t.Fatalf("the fixture needs a typed context whose cache was in RAM before: %+v %v", typed, err)
	}
	args, before := buildLaunchServerArgs(req, cfg, be, caps, model, typed), typed.NCPUMoE
	outcome := preflightOutcome{Device: 0, DeficitMB: 6000, DoesNotFit: true, Evidence: memoryPlanEvidence{Level: memoryEvidenceOraclePlanned}}
	next, _, method, err := recoverPreflightOOM(req, cfg, model, be, caps, caps, nil, typed, args, map[int]int{}, outcome, nil)
	if err != nil || method != "replanned" || next.ContextSize != 32768 || next.KVPlacement != "gpu" || next.NCPUMoE <= before {
		t.Errorf("%s from %d expert layers in RAM: %+v %v", method, before, next, err)
	}
}

// Whatever a failed start says about the plan, it is tried without the minimum.
// A canceled start and a file the backend cannot read say nothing about it.
func TestOnlyPlanFailuresGiveUpTheMinimum(t *testing.T) {
	for _, c := range []struct {
		err  error
		want bool
	}{
		{errors.New("health check timed out"), true},
		{&preflightUnresolvedError{errors.New("memory preflight recovery failed closed")}, true},
		{&liveMemoryProbeConsentError{Reason: "no exact check"}, true},
		{fmt.Errorf("start: %w", server.ErrStartCanceled), false},
		{fmt.Errorf("start: %w", &deviceOrderMismatchError{}), false},
		{fmt.Errorf("start: %w", &backendModelFormatError{}), false},
	} {
		if got := contextFallbackApplies(c.err); got != c.want {
			t.Errorf("%T %v: falls back %v, want %v", c.err, c.err, got, c.want)
		}
	}
}

// Memory that other programs take during a failed start does not end the
// launch, and RAM is not even waited for.
func TestReplacedPlanGivesWayOnABusyHost(t *testing.T) {
	oneLaunchFakeSMI(t)
	started := time.Now()
	if err := releaseReplacedPlan(nil, &detect.Capabilities{RAM: detect.RAMInfo{FreeMB: 1 << 40}}, time.Minute); err != nil || time.Since(started) > 30*time.Second {
		t.Errorf("less RAM than before: %v after %s", err, time.Since(started))
	}
	fuller := &detect.Capabilities{GPUs: []detect.GPU{{VRAMUsedMB: -1 << 30}}}
	if stopFailedLaunchBeforeAdvisor(nil, fuller, time.Millisecond) == nil {
		t.Fatal("the case needs a card that never gets back to the reading")
	}
	log := captureStderr(t, func() {
		if err := releaseReplacedPlan(nil, fuller, time.Millisecond); err != nil {
			t.Errorf("a fuller card ends the launch: %v", err)
		}
	})
	if !strings.Contains(log, "less GPU memory is free") {
		t.Errorf("the user is not told: %q", log)
	}
}

// A plan with nothing to fall back to is started as it is, and its recovery
// may not raise it.
func TestPlanWithoutFallbackIsNotRaisedByRecovery(t *testing.T) {
	req := &launchRequest{CtxFlag: "fit"}
	recovery := newLaunchMemoryRecovery()
	args := []string{"backend", "--ctx-size", "65536"}
	recovery.reject(args) // ends the start before anything runs
	_, _, _, err := startLaunchWithCUDAOOMRecoveryState(req, &config.Config{CacheDir: t.TempDir()}, fitTestModel(262144, 6000),
		&placement.Strategy{ContextSize: 65536, ContextAuto: true, Parallel: 1}, fitTestBackend(), fitTestCaps(12000), args, time.Second, recovery)
	if err == nil {
		t.Fatal("a rejected argv was started")
	}
	if !placementOptionsFromRequest(req, fitTestModel(262144, 6000), fitTestBackend(), t.TempDir()).PlanFallback {
		t.Error("a re-plan of this launch may still raise the context")
	}
}

// A raised plan that the host-memory gate refuses gives way first; only then is
// the gate's reserve held back from placement, as before.
func TestContainHostMemoryGivesUpTheMinimumFirst(t *testing.T) {
	caps := &detect.Capabilities{RAM: detect.RAMInfo{TotalMB: 65536, FreeMB: 60000}}
	raised := &placement.Strategy{ContextSize: 204800, Fallback: &placement.ContextFit{ContextSize: 65536}, PlannedHostFootprintMB: 40000}
	before := &placement.Strategy{ContextSize: 65536, PlannedHostFootprintMB: 30000}
	smaller := &placement.Strategy{ContextSize: 40960, PlannedHostFootprintMB: 20000}
	recompute := func(req *launchRequest) (*placement.Strategy, error) {
		switch {
		case !req.contextFallback:
			return raised, nil
		case req.PlacementHostReserveMB == 0:
			return before, nil
		}
		return smaller, nil
	}
	for ceiling, want := range map[int]*placement.Strategy{45000: raised, 35000: before, 25000: smaller, 10000: nil} {
		gate := func(_ *launchRequest, _ *detect.Capabilities, s *placement.Strategy) error {
			if s.PlannedHostFootprintMB > ceiling {
				return fmt.Errorf("needs %d MiB of %d", s.PlannedHostFootprintMB, ceiling)
			}
			return nil
		}
		req := &launchRequest{RamBudgetMB: ceiling, CgroupHeadroomMB: 4096}
		got, err := containHostMemory(req, caps, raised, recompute, gate)
		if want == nil {
			if err == nil {
				t.Errorf("ceiling %d: accepted %+v", ceiling, got)
			}
			continue
		}
		if err != nil || got != want || req.contextFallback != (want != raised) {
			t.Errorf("ceiling %d: %+v, %v, without the minimum %v; want %+v", ceiling, got, err, req.contextFallback, want)
		}
	}
}

func TestContextMinimumNote(t *testing.T) {
	big, small := &placement.ModelProfile{CTXTrain: 262144}, &placement.ModelProfile{CTXTrain: 131072}
	onGPUs, inRAM := &placement.ContextFit{ContextSize: 77824, Tier: "gpu-resident"}, &placement.ContextFit{ContextSize: 40960, Tier: "memory-resident"}
	for _, c := range []struct {
		name  string
		model *placement.ModelProfile
		s     placement.Strategy
		want  string // a part of the line, "" for none
	}{
		{"enough on the GPUs", big, placement.Strategy{ContextSize: 262144}, ""},
		{"raised on the GPUs", big, placement.Strategy{ContextSize: 204800, Fallback: onGPUs, ContextFitTier: "gpu-resident"}, ""},
		{"no GPU at all", big, placement.Strategy{ContextSize: 204800, Fallback: inRAM, ContextFitTier: "memory-resident", Type: placement.CPUOnly}, ""},
		{"less than the minimum", big, placement.Strategy{ContextSize: 77824}, "77824 tokens, below the minimum of 204800 per agent: "},
		{"less than the model's limit", small, placement.Strategy{ContextSize: 77824}, "below the minimum of 131072 per agent (this model's limit): "},
		{"the model's limit", small, placement.Strategy{ContextSize: 131072}, ""},
		{"a saved plan", big, placement.Strategy{ContextSize: 77824, VerifiedConfigReused: true}, "--no-cached-config plans anew"},
		{"dense model with RAM", big, placement.Strategy{ContextSize: 204800, Fallback: onGPUs, Type: placement.DenseCPUOffload}, "--ctx-size 77824 stays on the GPUs and is faster"},
		{"cache of a MoE in RAM", big, placement.Strategy{ContextSize: 204800, Fallback: onGPUs, Type: placement.MoEOffload}, "--ctx-size 77824 keeps the cache on the GPUs and is faster"},
		{"in RAM before too", big, placement.Strategy{ContextSize: 204800, Fallback: inRAM, Type: placement.MoEOffload}, "--ctx-size 40960 needs less of it and is faster"},
		{"several slots", big, placement.Strategy{ContextSize: 77824, Parallel: 2}, ""},
	} {
		c.s.ContextAuto = true
		got := contextMinimumNote(c.model, &c.s)
		if (got == "") != (c.want == "") || !strings.Contains(got, c.want) || strings.Contains(got, "\n") {
			t.Errorf("%s: %q, want one line with %q", c.name, got, c.want)
		}
		c.s.ContextAuto = false
		if got := contextMinimumNote(c.model, &c.s); got != "" {
			t.Errorf("%s with a typed context: %q", c.name, got)
		}
	}
	// One launch says a line once, and a changed one again.
	req, s := &launchRequest{}, &placement.Strategy{ContextAuto: true, ContextSize: 77824}
	first, second := newContextMinimumNote(req, big, s), newContextMinimumNote(req, big, s)
	s.ContextSize = 65536
	if third := newContextMinimumNote(req, big, s); first == "" || second != "" || third == "" || third == first {
		t.Errorf("lines %q, %q, %q", first, second, third)
	}
}

// Recovery inside a raised plan keeps the minimum with its cache type and
// place. It cuts a context that has room above the minimum, and a cut below it
// is not taken: the plan then gives way as a whole.
func TestRecoveryKeepsTheMinimumOfARaisedPlan(t *testing.T) {
	model, caps, be := fitTestModel(262144, 2500), fitTestCaps(14000), fitTestBackend()
	req := &launchRequest{CtxFlag: "fit", Parallel: 1, ParallelSet: true, RAMLimitPercent: 95}
	cfg := &config.Config{CacheDir: t.TempDir()}
	raised, err := placement.Compute(caps, model, placementOptionsFromRequest(req, model, be, cfg.CacheDir))
	if err != nil {
		t.Fatal(err)
	}
	if raised.Fallback == nil || raised.KVType != "q4_0" || raised.KVPlacement != "gpu" || raised.ContextSize < placement.AgentContextMinimum+8192 {
		t.Fatalf("the fixture needs a raised plan with room above the minimum: %+v", raised)
	}
	args := buildLaunchServerArgs(req, cfg, be, caps, model, raised)
	recoverFrom := func(deficitMB int) (*placement.Strategy, string, error) {
		outcome := preflightOutcome{Device: 0, DeficitMB: deficitMB, DoesNotFit: true, Evidence: memoryPlanEvidence{Level: memoryEvidenceOraclePlanned}}
		next, _, method, err := recoverPreflightOOM(req, cfg, model, be, caps, caps, nil, raised, args, map[int]int{}, outcome, nil)
		return next, method, err
	}
	next, method, err := recoverFrom(200)
	if err != nil || method != "context-replanned" || next.ContextSize >= raised.ContextSize || next.ContextSize < placement.AgentContextMinimum {
		t.Fatalf("a small deficit: %s %+v %v, want less context down to the minimum", method, next, err)
	}
	if next.KVType != raised.KVType || next.KVPlacement != raised.KVPlacement || next.Fallback == nil {
		t.Errorf("a re-plan lost what the raise chose: %s cache on %s, fallback %+v", next.KVType, next.KVPlacement, next.Fallback)
	}
	if next, method, err := recoverFrom(4000); err == nil && next.ContextSize < placement.AgentContextMinimum {
		t.Errorf("a large deficit: %s cut the context to %d", method, next.ContextSize)
	}
	// The measured target has the same floor; a plan that was not raised keeps
	// the old one.
	outcome := oracleComputeBoundOutcome(preflightOutcome{Device: 0, DeficitMB: 2400, DoesNotFit: true, DeviceComputeMB: 2500, DeviceContextMB: 5500,
		Evidence: memoryPlanEvidence{Level: memoryEvidenceOraclePlanned}})
	if target, ok := automaticContextRecoveryTarget(req, raised, args, outcome); !ok || target != placement.AgentContextMinimum {
		t.Errorf("the target of a raised plan is %d (%v)", target, ok)
	}
	plain := *raised
	plain.Fallback = nil
	if target, ok := automaticContextRecoveryTarget(req, &plain, args, outcome); !ok || target >= placement.AgentContextMinimum || target < placement.LastResortContext {
		t.Errorf("the target of a plan that was not raised is %d (%v)", target, ok)
	}
}

// A raised plan that loads and fails its first requests is not the end either:
// what the failure taught is tried once, then the launch starts over without
// the minimum, with the tries of a new launch. A plan that was not raised
// relaunches as before.
func TestFailedVerificationGivesUpTheMinimum(t *testing.T) {
	saved := verificationOOMRelaunch
	defer func() { verificationOOMRelaunch = saved }()
	raised := &placement.Strategy{ContextSize: 204800, ContextAuto: true, Fallback: &placement.ContextFit{ContextSize: 65536}}
	typed := func(moe bool) *placement.Strategy {
		return &placement.Strategy{ContextSize: 65536, IsMoE: moe, Fallback: &placement.ContextFit{ContextSize: 65536, KVType: "q8_0"}}
	}
	for _, c := range []struct {
		name             string
		strategy         *placement.Strategy
		learned, retried bool
		fallback         bool // this launch already plans without the minimum
		want             string
		by               string // what the user is told where no relaunch is possible
	}{
		{"learned something", raised, true, false, false, verifyOOMReplanEnv, ""},
		{"learned something twice", raised, true, true, false, contextFallbackEnv, "--ctx-size 65536"},
		{"learned nothing", raised, false, false, false, contextFallbackEnv, "--ctx-size 65536"},
		{"already without the minimum", raised, false, false, true, "", ""},
		{"not raised", &placement.Strategy{ContextSize: 65536}, false, false, false, "", ""},
		{"not raised, learned something", &placement.Strategy{ContextSize: 65536}, true, false, false, verifyOOMReplanEnv, ""},
		{"typed, experts", typed(true), false, false, false, contextFallbackEnv, "--kv-placement cpu"},
		{"typed, dense", typed(false), false, false, false, contextFallbackEnv, "--kv-quality q8_0"},
	} {
		t.Run(c.name, func(t *testing.T) {
			t.Setenv(verifyOOMReplanEnv, "")
			t.Setenv(learnedReplanEnv, "1")
			if c.retried {
				t.Setenv(verifyOOMReplanEnv, "1")
			}
			marker, cleaned := "", false
			verificationOOMRelaunch = func(args []string, env string) error {
				if env == contextFallbackEnv && os.Getenv(verifyOOMReplanEnv)+os.Getenv(learnedReplanEnv) != "" {
					t.Error("the new launch would start with its tries used up")
				}
				marker = env
				return errors.New("no exec on this platform")
			}
			var log string
			req := &launchRequest{OriginalArgs: []string{"model.gguf"}, contextFallback: c.fallback}
			log = captureStderr(t, func() {
				relaunchAfterFailedVerification(req, c.learned, c.strategy, nil, nil, func() { cleaned = true })
			})
			if marker != c.want || cleaned != (c.want != "") {
				t.Errorf("relaunched with %q (cleanup %v), want %q", marker, cleaned, c.want)
			}
			if by := "Launch again with " + c.by + "."; strings.Contains(log, by) != (c.by != "") {
				t.Errorf("without a way to relaunch the user is told %q, want %q", log, by)
			}
		})
	}
	t.Setenv(contextFallbackEnv, "1")
	if req, err := parseLaunchArgs([]string{"model.gguf"}); err != nil || !req.contextFallback {
		t.Errorf("the marker does not reach the new launch: %v", err)
	}
}
