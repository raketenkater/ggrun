//go:build linux

package main

import (
	"errors"
	"fmt"
	"io"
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

// A plan with the minimum context per agent, or for a typed one with its cache on
// the GPUs or with fewer slots, that the memory check refuses gives way to the
// plan of before: dry run and launch then show and start exactly the argv they
// have without that rule.
func TestRefusedPlanStartsThePlanOfBefore(t *testing.T) {
	launchOrderTestEnv(t)
	oneLaunchFakeSMI(t)
	for _, tc := range []struct {
		name, model string
		host        oneLaunchHost
		full        string
		typed       []string
		mark        string // in the argv of the plan that is refused only
		says        []string
	}{
		{"minimum", "moe", oneLaunchNVIDIA12, "(ctx >= 204800) * 90000", nil, "--no-kv-offload", []string{"the plan with 204800 tokens of context does not start", "below the minimum of 204800 per agent. A plan with more failed"}},
		{"typed", "moe", oneLaunchNVIDIA12, "kv * 90000", []string{"--ctx-size", "32768"}, "--kv-offload", []string{"the plan with the whole cache on the GPUs does not start"}},
		{"typed, slots", "dense-small", oneLaunchNVIDIA24, "(np < 2) * 90000", []string{"--claude-code", "--claude-reviewer", "off", "--ctx-size", "131072"}, "--parallel 1", []string{"the plan with longer slots does not start"}},
	} {
		for _, launch := range []bool{false, true} {
			launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: fmt.Sprintf("%s/launch=%v", tc.name, launch)}}, func(t *testing.T) {
				model := goldenPlanModels[tc.model]
				args := append([]string{model().Path, "--port", strconv.Itoa(oneLaunchFreePort(t))}, tc.typed...)
				t.Setenv(contextFallbackEnv, "1")
				before, _ := oneLaunchArgv(t, tc.host, model(), 600, launch, args)
				t.Setenv(contextFallbackEnv, "")
				ruled, _ := oneLaunchArgv(t, tc.host, model(), 600, launch, args)
				if has := func(argv []string) bool { return strings.Contains(strings.Join(argv, " ")+" ", tc.mark+" ") }; !has(ruled) || has(before) || tc.typed == nil && argValue(ruled, "--ctx-size") != strconv.Itoa(placement.AgentContextMinimum) {
					t.Fatalf("the case needs another plan than before:\n%q\n%q", ruled, before)
				}
				full := tc.host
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

// The rules did not change a first plan above the minimum per agent, only what
// its recovery may do. When that ends without a start, the launch starts what it
// starts without the rules.
func TestRecoveryAboveTheMinimumLosesNoStart(t *testing.T) {
	launchOrderTestEnv(t)
	oneLaunchFakeSMI(t)
	launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: "above the minimum"}}, func(t *testing.T) {
		model, host := goldenPlanModels["moe"], oneLaunchNVIDIA24
		// All experts are in RAM, and no shorter context seems to free this much.
		host.full = "(ctx > 230000) * 20000"
		args := []string{model().Path, "--port", strconv.Itoa(oneLaunchFreePort(t))}
		t.Setenv(contextFallbackEnv, "1")
		before, _ := oneLaunchArgv(t, host, model(), 600, false, args)
		t.Setenv(contextFallbackEnv, "")
		var got []string
		log := captureStderr(t, func() { got, _ = oneLaunchArgv(t, host, model(), 600, false, args) })
		if !strings.Contains(log, "the plan with 262144 tokens of context does not start") {
			t.Fatalf("the case needs a longer first plan whose recovery fails:\n%s", log)
		}
		if !slices.Equal(got, before) {
			t.Errorf("starts\n%q\nwithout the rules\n%q", got, before)
		}
	})
}

// The memory check accepts a plan with the minimum and measures a compute buffer
// that an estimate would rather meet with less context: the accepted plan stays.
func TestAcceptedMinimumIsNotPlannedAway(t *testing.T) {
	launchOrderTestEnv(t)
	oneLaunchFakeSMI(t)
	for _, launch := range []bool{false, true} {
		launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: fmt.Sprintf("launch=%v", launch)}}, func(t *testing.T) {
			model := goldenPlanModels["moe"]()
			args := []string{model.Path, "--port", strconv.Itoa(oneLaunchFreePort(t))}
			var argv []string
			log := captureStderr(t, func() { argv, _ = oneLaunchArgv(t, oneLaunchNVIDIA12, model, 4000, launch, args) })
			if !strings.Contains(log, "recompute would undo proven expert relief or the minimum context") {
				t.Fatalf("the case needs an estimate with less context:\n%s", log)
			}
			if got := argValue(argv, "--ctx-size"); got != strconv.Itoa(placement.AgentContextMinimum) {
				t.Errorf("starts with %s tokens:\n%s", got, log)
			}
		})
	}
}

// What the check of the replaced plan taught about compute buffers holds for its
// cache type. The plan without the rules reads its own.
func TestPlanWithoutTheRulesReadsItsOwnBuffers(t *testing.T) {
	launchOrderTestEnv(t)
	plan := func(learned float64) *placement.Strategy {
		model := goldenPlanModels["moe"]()
		req, in, _ := oneLaunchInputs(t, oneLaunchNVIDIA24, model, 600, []string{model.Path})
		caps, err := in.Detect()
		if err != nil {
			t.Fatal(err)
		}
		model.MeasuredComputeCoefficient = learned
		recovery := newLaunchMemoryRecovery()
		recovery.dryRun = &dryRunAdmission{}
		// The error is about the backend, which has no program to ask here.
		next, _, err := planContextFallback(req, &config.Config{CacheDir: t.TempDir()}, model, goldenPlanBackend(t, ""), caps, recovery)
		if next == nil {
			t.Fatal(err)
		}
		return next
	}
	if fresh, after := plan(0), plan(40); after.ContextSize != fresh.ContextSize || after.UBatchSize != fresh.UBatchSize || after.NCPUMoE != fresh.NCPUMoE {
		t.Errorf("%d tokens, microbatch %d, %d layers in RAM; without a replaced plan %d, %d, %d",
			after.ContextSize, after.UBatchSize, after.NCPUMoE, fresh.ContextSize, fresh.UBatchSize, fresh.NCPUMoE)
	}
}

// The warning about a typed context comes only when the GPUs do not hold it.
func TestTypedContextWarnsOnlyWhenTheCacheLeavesTheGPUs(t *testing.T) {
	launchOrderTestEnv(t)
	oneLaunchFakeSMI(t)
	t.Cleanup(func() { ctxOffloadWarning = sync.Once{} })
	for ctx, warns := range map[string]bool{"98304": false, "131072": false, "204800": true} {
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
			if said := strings.Contains(log, "exceeds what fits in VRAM (131072)") && strings.Contains(log, "--ctx 131072 keeps it resident"); said != warns {
				t.Errorf("warned = %v:\n%s", said, log)
			}
		})
	}
}

// The backend follows its own switch for the cache's place whatever the plan
// says, so the plan has to follow it too.
func TestPlanFollowsTheBackendsOwnCacheSwitch(t *testing.T) {
	launchOrderTestEnv(t)
	oneLaunchFakeSMI(t)
	for _, tc := range []struct {
		args []string
		want string
	}{
		{nil, "gpu"},
		{[]string{"-nkvo"}, "cpu"},
		{[]string{"--no-kv-offload"}, "cpu"},
		{[]string{"--kv-offload=off"}, "cpu"},
		{[]string{"--no-kv-offload", "-kvo"}, "gpu"},
		{[]string{"--kv-placement", "cpu", "--kv-offload"}, "cpu"},
	} {
		t.Run(fmt.Sprint(tc.args), func(t *testing.T) {
			model := goldenPlanModels["moe"]()
			req, in, _ := oneLaunchInputs(t, oneLaunchNVIDIA24, model, 600, append([]string{model.Path, "--ctx-size", "32768"}, tc.args...))
			caps, err := in.Detect()
			if err != nil {
				t.Fatal(err)
			}
			plan, err := placement.Compute(caps, model, placementOptionsFromRequest(req, model, goldenPlanBackend(t, ""), t.TempDir()))
			if err != nil || plan.KVPlacement != tc.want {
				t.Errorf("the cache is planned on %+v, want %s: %v", plan, tc.want, err)
			}
			if flags := unplannedFlags(req.ExtraArgs); len(flags) > 0 {
				t.Errorf("the launch says that it plans without %v", flags)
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
		options := placementOptionsFromRequest(req, model, plan.Backend, t.TempDir())
		options.PlanFallback = true
		before, err := placement.Compute(plan.Caps, model, options)
		if err != nil {
			t.Fatal(err)
		}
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

// Recovery does not take a dense model off the GPUs to hold the minimum context
// per agent, or one above it: the launch then knows that a shorter context is
// left to try. Without the rules both steps go on as before.
func TestRecoveryKeepsADenseModelOnTheGPUs(t *testing.T) {
	for _, fallback := range []bool{false, true} {
		req, cfg, _, be, caps, current, _ := deviceReplanFixture(t, "fit", 64)
		model := fitTestModel(262144, 6000)
		req.contextFallback, current.ContextSize = fallback, 262144
		args := buildLaunchServerArgs(req, cfg, be, caps, model, current)
		inRAM := *current
		inRAM.Type = placement.DenseCPUOffload
		stub := &stubDeviceReplan{}
		stub.install(t, &inRAM)
		outcome := oracleComputeBoundOutcome(computeBoundOracleOutcome())
		_, _, taken := computeBoundDeviceReplan(req, cfg, model, be, caps, nil, current, args, map[int]int{}, outcome, disprovedRecovery(current, args))
		if stub.calls != 1 || taken != fallback || req.contextRuled == fallback {
			t.Errorf("without the rules %v: the device re-plan is taken %v (%d calls), another try is left %v", fallback, taken, stub.calls, req.contextRuled)
		}

		// The GPUs turn out to hold less than any context above the minimum needs.
		req.contextRuled = false
		for i := range caps.GPUs {
			caps.GPUs[i].VRAMUsedMB = 5500
		}
		outcome.DeviceContextMB = 9000
		next, _, err := recomputeAutomaticContextRecovery(req, cfg, model, be, caps, current, args, outcome, 0, nil)
		if kept := err != nil && strings.Contains(err.Error(), "takes a dense model off the GPUs"); kept == fallback || req.contextRuled == fallback ||
			fallback && (next == nil || next.Type != placement.DenseCPUOffload) {
			t.Errorf("without the rules %v: the shorter context has the plan %+v, %v; another try is left %v", fallback, next, err, req.contextRuled)
		}
	}
}

// Whatever a failed start says about the plan, it is tried without the minimum.
// A canceled start, a refusing safety check and a file the backend cannot read say
// nothing about it.
func TestOnlyPlanFailuresGiveUpTheMinimum(t *testing.T) {
	for _, c := range []struct {
		err  error
		want bool
	}{
		{errors.New("health check timed out"), true},
		{&preflightUnresolvedError{errors.New("memory preflight recovery failed closed")}, true},
		{fmt.Errorf("start: %w", server.ErrStartCanceled), false},
		{fmt.Errorf("start: %w", &server.StartRefused{Err: errors.New("a card is too hot")}), false},
		{fmt.Errorf("start: %w", &deviceOrderMismatchError{}), false},
		{fmt.Errorf("start: %w", &backendModelFormatError{}), false},
	} {
		if got := contextFallbackApplies(c.err); got != c.want {
			t.Errorf("%T %v: falls back %v, want %v", c.err, c.err, got, c.want)
		}
	}
	// Another plan would only repeat a question that was answered.
	for _, interactive := range []bool{false, true} {
		if err := confirmLiveMemoryProbe(&launchRequest{}, "no exact check", strings.NewReader("n\n"), io.Discard, interactive); err == nil || contextFallbackApplies(err) {
			t.Errorf("the probe was not approved: %v falls back", err)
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

// A plan with nothing to fall back to is started once: below the minimum its
// recovery may not raise it, and above it a failure that the rules had no part
// in is the launch's own.
func TestPlanWithoutFallbackIsStartedOnce(t *testing.T) {
	oneLaunchFakeSMI(t)
	for _, context := range []int{65536, placement.AgentContextMinimum} {
		req := &launchRequest{CtxFlag: "fit"}
		recovery := newLaunchMemoryRecovery()
		args := []string{"backend", "--ctx-size", strconv.Itoa(context)}
		recovery.reject(args) // ends the start before anything runs
		var err error
		log := captureStderr(t, func() {
			_, _, _, err = startLaunchWithCUDAOOMRecoveryState(req, &config.Config{CacheDir: t.TempDir()}, fitTestModel(262144, 6000),
				&placement.Strategy{ContextSize: context, ContextAuto: true, Parallel: 1}, fitTestBackend(), fitTestCaps(12000), args, time.Second, recovery)
		})
		if err == nil || strings.Contains(log, "planning without it") {
			t.Errorf("%d tokens are planned a second time: %v\n%s", context, err, log)
		}
		ruled := placementOptionsFromRequest(req, fitTestModel(262144, 6000), fitTestBackend(), t.TempDir()).PlanFallback
		if ruled != (context < placement.AgentContextMinimum) {
			t.Errorf("%d tokens: re-plans go without the rules = %v", context, ruled)
		}
	}
}

// A plan that gave up slots for the minimum has no Fallback either, but it is
// not the plan of before: when it does not start, the launch is planned again.
func TestPlanWithFewerSlotsHasASecondTry(t *testing.T) {
	oneLaunchFakeSMI(t)
	for _, typed := range []bool{false, true} {
		req := &launchRequest{CtxFlag: "fit", ClaudeCode: true, ParallelSet: typed}
		recovery := newLaunchMemoryRecovery()
		recovery.dryRun = &dryRunAdmission{}
		args := []string{"backend", "--ctx-size", "204800"}
		recovery.reject(args) // ends the start before anything runs
		be := fitTestBackend()
		be.Path = filepath.Join(t.TempDir(), "none")
		log := captureStderr(t, func() {
			_, _, _, _ = startLaunchWithCUDAOOMRecoveryState(req, &config.Config{CacheDir: t.TempDir()}, fitTestModel(262144, 6000),
				&placement.Strategy{ContextSize: 204800, ContextAuto: true, Parallel: 1}, be, fitTestCaps(12000), args, time.Second, recovery)
		})
		if again := strings.Contains(log, "the plan with 204800 tokens of context does not start"); again == typed || req.contextFallback == typed {
			t.Errorf("a typed number of slots %v: planned again %v\n%s", typed, again, log)
		}
	}
}

// A raised plan that the host-memory gate refuses is planned with the gate's
// reserve held back, then without the minimum. So is a saved one, made when more
// RAM was free, and one that only the reserve makes the rules raise.
func TestContainContextGivesUpTheMinimumLast(t *testing.T) {
	caps := &detect.Capabilities{RAM: detect.RAMInfo{TotalMB: 65536, FreeMB: 60000}}
	fallback := &placement.ContextFit{ContextSize: 65536}
	raised := &placement.Strategy{ContextSize: 204800, ContextAuto: true, Fallback: fallback, PlannedHostFootprintMB: 40000}
	saved := &placement.Strategy{ContextSize: 204800, ContextAuto: true, Fallback: fallback, PlannedHostFootprintMB: 40000, CRAM: 24000, VerifiedConfigReused: true}
	longer := &placement.Strategy{ContextSize: 262144, ContextAuto: true, PlannedHostFootprintMB: 48000}
	contained := &placement.Strategy{ContextSize: 131072, ContextAuto: true, Fallback: fallback, PlannedHostFootprintMB: 36000}
	before := &placement.Strategy{ContextSize: 65536, PlannedHostFootprintMB: 30000}
	smaller := &placement.Strategy{ContextSize: 40960, PlannedHostFootprintMB: 20000}
	for _, c := range []struct {
		name    string
		first   *placement.Strategy
		ceiling int
		want    *placement.Strategy
	}{
		{"fits", raised, 45000, raised},
		{"with the reserve held back", raised, 38000, contained},
		{"without the minimum", raised, 35000, before},
		{"without the minimum, with the reserve held back", raised, 25000, smaller},
		{"nothing fits", raised, 10000, nil},
		{"saved, its prompt cache is too large", saved, 45000, contained},
		{"saved, without the minimum", saved, 35000, before},
		{"raised by the reserve, fits", longer, 45000, contained},
		{"raised by the reserve", longer, 35000, before},
	} {
		req := &launchRequest{RamBudgetMB: c.ceiling, CgroupHeadroomMB: 4096}
		recompute := func(req *launchRequest) (*placement.Strategy, error) {
			if req.PlacementHostReserveMB > 4096 {
				t.Errorf("%s: %d MiB held back for the prompt cache of the plan that goes", c.name, req.PlacementHostReserveMB)
			}
			switch {
			case !req.contextFallback && req.PlacementHostReserveMB > 0:
				req.contextRuled = true
				return contained, nil
			case !req.contextFallback:
				return raised, nil
			case req.PlacementHostReserveMB == 0:
				return before, nil
			}
			return smaller, nil
		}
		gate := func(_ *launchRequest, _ *detect.Capabilities, s *placement.Strategy) error {
			if s.PlannedHostFootprintMB+s.CRAM > c.ceiling {
				return fmt.Errorf("needs %d MiB of %d", s.PlannedHostFootprintMB+s.CRAM, c.ceiling)
			}
			return nil
		}
		got, err := containContext(req, caps, c.first, recompute, gate)
		if c.want == nil {
			if err == nil {
				t.Errorf("%s: accepted %+v", c.name, got)
			}
			continue
		}
		if err != nil || got != c.want || req.contextFallback != (got == before || got == smaller) {
			t.Errorf("%s: %+v, %v, without the minimum %v; want %+v", c.name, got, err, req.contextFallback, c.want)
		}
	}
}

// A typed context whose one long slot the host-memory gate refuses gets the
// shorter slots of before.
func TestRefusedHostMemoryGivesTheSlotsBack(t *testing.T) {
	launchOrderTestEnv(t)
	launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: "gpu24/dense-small/slots"}}, func(t *testing.T) {
		req, model := planLaunchFixture(t, "gpu24", "dense-small", "--claude-code", "--claude-reviewer", "off", "--ctx-size", "131072")
		in, first := goldenPlanInputs(t, "slots", model, goldenPlanBackend(t, ""), nil), 0
		in.ContainHost = func(_ *launchRequest, _ *detect.Capabilities, s *placement.Strategy) error {
			if first == 0 {
				first = s.Parallel
			}
			if s.Parallel < 2 {
				return errors.New("no room for one long slot")
			}
			return nil
		}
		plan, planErr := planLaunch(req, in)
		if planErr != nil || plan.Refusal != nil || first != 1 || plan.Strategy.Parallel < 2 {
			t.Errorf("first %d slots, then %+v (%+v)", first, plan, planErr)
		}
	})
}

// Slots are given up only where the launch would have more of them without the
// rules: then a start that fails is planned once more.
func TestSlotsGivenUp(t *testing.T) {
	claude, plain := launchRequest{ClaudeCode: true}, &placement.ModelProfile{}
	fallback, typed, interactive, saved := claude, claude, claude, claude
	fallback.contextFallback, typed.ParallelSet, interactive.ClaudeProfile = true, true, claudeProfileInteractive
	saved.Parallel, saved.config = 2, config.Defaults()
	if err := saved.config.SetOption("PARALLEL", "2", "file"); err != nil {
		t.Fatal(err)
	}
	for name, c := range map[string]struct {
		req            launchRequest
		model          *placement.ModelProfile
		slots, context int
		devices        []int
		want           bool
	}{
		"one for the minimum":   {claude, plain, 1, 204800, nil, true},
		"one, a shorter model":  {claude, plain, 1, 131072, nil, true},
		"three":                 {claude, plain, 3, 393216, nil, true},
		"no room for two":       {claude, plain, 1, 131072 - 1024, nil, false},
		"all four":              {claude, plain, 4, 819200, nil, false},
		"a typed number":        {typed, plain, 1, 204800, nil, false},
		"a saved two":           {saved, plain, 2, 614400, nil, false},
		"one of a saved two":    {saved, plain, 1, 204800, nil, true},
		"one interactive agent": {interactive, plain, 1, 204800, nil, false},
		"an SSM layout":         {claude, &placement.ModelProfile{HasSSM: 1}, 1, 262144, nil, false},
		"the card planner's":    {claude, plain, 1, 204800, []int{0}, false},
		"without the rules":     {fallback, plain, 1, 204800, nil, false},
		"not Claude Code":       {launchRequest{}, plain, 1, 204800, nil, false},
	} {
		if got := slotsGivenUp(&c.req, c.model, &placement.Strategy{Parallel: c.slots, ContextSize: c.context, Devices: c.devices}); got != c.want {
			t.Errorf("%s: %v", name, got)
		}
	}
}

func TestContextMinimumNote(t *testing.T) {
	big, small := &placement.ModelProfile{CTXTrain: 262144}, &placement.ModelProfile{CTXTrain: 131072}
	experts := &placement.ModelProfile{CTXTrain: 262144, IsMoE: true}
	shorter := &placement.ContextFit{ContextSize: 77824, KVPlacement: "gpu"}
	const full = "77824 tokens, below the minimum of 204800 per agent. This computer has no room for more with these settings; a smaller quantization or more free memory gives more."
	for _, c := range []struct {
		name  string
		model *placement.ModelProfile
		s     placement.Strategy
		ram   string // the cache type of the minimum that RAM holds, "" for none
		want  string // the end of the line, "" for none
	}{
		{"enough", big, placement.Strategy{ContextSize: 262144, Type: placement.SingleGPU}, "q8_0", ""},
		{"the model's own limit", small, placement.Strategy{ContextSize: 131072, Type: placement.SingleGPU}, "q8_0", ""},
		{"on one GPU", big, placement.Strategy{ContextSize: 77824, Type: placement.SingleGPU}, "q8_0", "77824 tokens, the most that stays on the GPUs. The minimum of 204800 per agent needs its cache in host RAM, which is slower: --ctx-size 204800 --kv-placement cpu"},
		{"on several GPUs, smaller limit", small, placement.Strategy{ContextSize: 77824, Type: placement.MultiGPUDense}, "q8_0", "slower: --ctx-size 131072 --kv-placement cpu"},
		{"RAM holds the smaller type", big, placement.Strategy{ContextSize: 77824, Type: placement.SingleGPU}, "q4_0", "slower: --ctx-size 204800 --kv-placement cpu --kv-quality q4_0"},
		{"on the GPUs, too little RAM", big, placement.Strategy{ContextSize: 77824, Type: placement.SingleGPU}, "", "77824 tokens, below the minimum of 204800 per agent. The GPUs have no room for more with these settings; a smaller quantization or more free GPU memory gives more."},
		{"layers in RAM", big, placement.Strategy{ContextSize: 77824, Type: placement.DenseCPUOffload}, "q8_0", full},
		{"no GPU", big, placement.Strategy{ContextSize: 77824, Type: placement.CPUOnly}, "q8_0", full},
		{"experts, too little RAM", experts, placement.Strategy{ContextSize: 77824, Type: placement.MoEOffload}, "q8_0", full},
		{"experts, cache in RAM", experts, placement.Strategy{ContextSize: 204800, Type: placement.MoEOffload, KVPlacement: "cpu", Fallback: shorter}, "q8_0", "204800 tokens, the minimum per agent, with its cache in host RAM, which is slower. --ctx-size 77824 keeps the cache on the GPUs."},
		{"experts, cache in RAM without the minimum too", experts, placement.Strategy{ContextSize: 204800, Type: placement.MoEOffload, KVPlacement: "cpu", Fallback: &placement.ContextFit{ContextSize: 77824, KVPlacement: "cpu"}}, "q8_0", ""},
		{"dense model, cache in RAM", big, placement.Strategy{ContextSize: 204800, Type: placement.DenseCPUOffload, KVPlacement: "cpu", Fallback: shorter}, "q8_0", ""},
		{"two slots with the minimum", big, placement.Strategy{ContextSize: 409600, Parallel: 2, Type: placement.SingleGPU}, "q8_0", ""},
		{"two slots on one GPU", big, placement.Strategy{ContextSize: 262144, Parallel: 2, Type: placement.SingleGPU}, "q8_0", "262144 tokens, 131072 for each of 2 slots, the most that stays on the GPUs. The minimum of 204800 per agent needs its cache in host RAM, which is slower: --ctx-size 409600 --kv-placement cpu"},
		{"two slots, no GPU", big, placement.Strategy{ContextSize: 155648, Parallel: 2, Type: placement.CPUOnly}, "q8_0", "155648 tokens, 77824 for each of 2 slots, below the minimum of 204800 per agent. This computer has no room for more with these settings; fewer slots (--parallel), a smaller quantization or more free memory gives more."},
		{"a smaller chosen minimum", big, placement.Strategy{ContextSize: 77824, ContextMinimum: 65536, Type: placement.CPUOnly}, "q8_0", ""},
		{"a larger chosen minimum", big, placement.Strategy{ContextSize: 204800, ContextMinimum: 230000, Type: placement.SingleGPU}, "q8_0", "The minimum of 230400 per agent needs its cache in host RAM, which is slower: --ctx-size 230400 --kv-placement cpu"},
	} {
		holds := func(context int) (string, bool) {
			if want := max(c.s.Parallel, 1) * placement.MinimumContext(c.model, c.s.ContextMinimum); context != want {
				t.Errorf("%s: asked for a start with %d tokens, want %d", c.name, context, want)
			}
			return strings.TrimPrefix(c.ram, "q8_0"), c.ram != ""
		}
		c.s.ContextAuto = true
		got := contextMinimumNote(c.model, &c.s, false, holds)
		if (got == "") != (c.want == "") || !strings.HasSuffix(got, c.want) || strings.Contains(got, "\n") {
			t.Errorf("%s: %q, want one line that ends with %q", c.name, got, c.want)
		}
		c.s.ContextAuto = false
		if got := contextMinimumNote(c.model, &c.s, false, holds); got != "" {
			t.Errorf("%s with a typed context: %q", c.name, got)
		}
	}
	// After a longer plan failed, this one need not be the longest that fits.
	for want, s := range map[string]*placement.Strategy{
		"context: 77824 tokens; a plan with more on the GPUs failed. The minimum of 204800 per agent needs": {Type: placement.SingleGPU},
		"context: 77824 tokens, below the minimum of 204800 per agent. A plan with more failed with these":  {Type: placement.DenseCPUOffload},
	} {
		s.ContextAuto, s.ContextSize = true, 77824
		if got := contextMinimumNote(big, s, true, func(int) (string, bool) { return "", true }); !strings.HasPrefix(got, want) {
			t.Errorf("%q, want %q", got, want)
		}
	}
	// One launch says a line once, and a changed one again.
	req, s := &launchRequest{}, &placement.Strategy{ContextAuto: true, ContextSize: 77824, Type: placement.CPUOnly}
	say := func() string { return newContextMinimumNote(req, &config.Config{}, big, &backendInfo{}, nil, s, false) }
	first, second := say(), say()
	s.ContextSize = 65536
	if third := say(); first == "" || second != "" || third == "" || third == first {
		t.Errorf("lines %q, %q, %q", first, second, third)
	}
}

// The start that the line names for a dense model runs: the memory check, which
// finds no room for that cache on the card, takes it.
func TestNamedStartOfTheMinimumRuns(t *testing.T) {
	launchOrderTestEnv(t)
	oneLaunchFakeSMI(t)
	model, host := goldenPlanModels["dense-small"], oneLaunchNVIDIA12
	host.full = "(kv && ctx > 80000) * 90000"
	start := func(args ...string) (*placement.Strategy, []string, string) {
		m := model()
		req, in, _ := oneLaunchInputs(t, host, m, 600, append([]string{m.Path, "--kv-quality", "mid"}, args...))
		var notes strings.Builder
		in.Note = func(n planNote) { notes.WriteString(n.Text) }
		plan, _, refusal, planErr := planDryRun(req, in)
		if planErr != nil || refusal != nil || plan.Refusal != nil {
			t.Fatalf("%v is refused: %+v %+v %+v", args, planErr, refusal, plan)
		}
		t.Cleanup(plan.discardScratch)
		return plan.Strategy, plan.ServerArgv, notes.String()
	}
	short, _, note := start()
	_, named, found := strings.Cut(note, "which is slower: ")
	named, _, _ = strings.Cut(named, "\n")
	if !found || short.Type != placement.SingleGPU {
		t.Fatalf("the case needs a dense model below the minimum on its card: %+v\n%s", short, note)
	}
	if _, args, _ := start(strings.Fields(named)...); argValue(args, "--ctx-size") != strconv.Itoa(placement.MinimumContext(model(), 0)) || !slices.Contains(args, "--no-kv-offload") {
		t.Errorf("%s starts %q", named, args)
	}
}

// Recovery does not cut an automatic context below the minimum per agent: other
// steps come first, and a plan with its cache in RAM for the minimum keeps the
// type and the place. Without the rule the old floor is back.
func TestRecoveryKeepsTheMinimumPerAgent(t *testing.T) {
	launchOrderTestEnv(t)
	be := goldenPlanBackend(t, "")
	for _, tc := range []struct {
		name, card string
		raised     bool // for the minimum, with its cache in RAM
	}{
		{"at the minimum", "gpu12", true},
		{"above the minimum", "gpu24", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			model, cfg := goldenPlanModels["moe"](), &config.Config{CacheDir: t.TempDir()}
			req, in, _ := oneLaunchInputs(t, oneLaunchHost{inventory: tc.card, devices: []string{"CUDA0"}}, model, 600, []string{model.Path})
			caps, err := in.Detect()
			if err != nil {
				t.Fatal(err)
			}
			plan, err := placement.Compute(caps, model, placementOptionsFromRequest(req, model, be, cfg.CacheDir))
			if err != nil || (plan.Fallback != nil) != tc.raised || (plan.KVPlacement == "cpu") != tc.raised || (plan.ContextSize == placement.AgentContextMinimum) != tc.raised || heldContext(req, model, plan) != placement.AgentContextMinimum {
				t.Fatalf("the case needs another plan: %+v %v", plan, err)
			}
			args := buildLaunchServerArgs(req, cfg, be, caps, model, plan)
			if req.contextRuled != tc.raised {
				t.Errorf("the plan tells the launch that the rules changed it: %v", req.contextRuled)
			}
			req.contextRuled = false
			short := func(deficitMB int) preflightOutcome {
				return preflightOutcome{Device: 0, DeficitMB: deficitMB, DoesNotFit: true, DeviceComputeMB: 600, DeviceContextMB: 5500, Evidence: memoryPlanEvidence{Level: memoryEvidenceOraclePlanned}}
			}
			recovered := 0
			for _, deficitMB := range []int{100, 400, 1500, 4000} {
				current := *plan
				next, _, method, err := recoverPreflightOOM(req, cfg, model, be, caps, caps, nil, &current, args, map[int]int{}, short(deficitMB), newLaunchMemoryRecovery())
				if err != nil {
					continue
				}
				recovered++
				if next.ContextSize < placement.AgentContextMinimum || tc.raised && (next.KVType != plan.KVType || next.KVPlacement != "cpu" || next.Fallback == nil) {
					t.Errorf("%d MiB short, %s: %d tokens in %s on %s, fallback %+v", deficitMB, method, next.ContextSize, next.KVType, next.KVPlacement, next.Fallback)
				}
			}
			if recovered == 0 {
				t.Error("no shortage was recovered; the fixture no longer covers the rule")
			}
			// The step that cuts the context itself has the same floor.
			outcome := oracleComputeBoundOutcome(short(550))
			next, _, err := recomputeAutomaticContextRecovery(req, cfg, model, be, caps, plan, args, outcome, 0, nil)
			if err == nil && next != nil && next.ContextSize < placement.AgentContextMinimum || tc.raised && (next != nil || err != nil) {
				t.Errorf("the context is cut to %+v, %v", next, err)
			}
			if tc.raised && !req.contextRuled {
				t.Error("the launch does not know that a smaller context is left to try")
			}
			req.contextFallback = true
			if held := heldContext(req, model, plan); held != 0 {
				t.Errorf("%d tokens are held without the rules", held)
			}
			if target, ok := automaticContextRecoveryTarget(req, plan, args, outcome); !ok || target >= plan.ContextSize || target < placement.LastResortContext {
				t.Errorf("without the rule the context is cut to %d (%v)", target, ok)
			}
		})
	}
}

// A recovery that cuts the context lets an automatic number of slots go down and
// keeps a typed one. Every slot keeps the minimum per agent.
func TestRecoveryKeepsTheMinimumOnEverySlot(t *testing.T) {
	launchOrderTestEnv(t)
	be := goldenPlanBackend(t, "")
	for _, tc := range []struct {
		args        string
		slots, held int
	}{
		{"--claude-code", 1, placement.AgentContextMinimum},
		{"--claude-code --parallel 2", 2, 2 * placement.AgentContextMinimum},
		{"--parallel 2", 2, 2 * placement.AgentContextMinimum},
	} {
		t.Run(tc.args, func(t *testing.T) {
			model, cfg := goldenPlanModels["moe"](), &config.Config{CacheDir: t.TempDir()}
			req, in, _ := oneLaunchInputs(t, oneLaunchNVIDIA3, model, 600, append([]string{model.Path}, strings.Fields(tc.args)...))
			caps, err := in.Detect()
			if err != nil {
				t.Fatal(err)
			}
			plan, err := placement.Compute(caps, model, placementOptionsFromRequest(req, model, be, cfg.CacheDir))
			if err != nil || plan.Parallel < 2 || plan.ContextSize < plan.Parallel*placement.AgentContextMinimum {
				t.Fatalf("the case needs several slots with more than the minimum: %+v %v", plan, err)
			}
			if held := heldContext(req, model, plan); held != tc.held {
				t.Errorf("recovery keeps %d tokens, want %d", held, tc.held)
			}
			args := buildLaunchServerArgs(req, cfg, be, caps, model, plan)
			short := oracleComputeBoundOutcome(preflightOutcome{Device: 0, DeficitMB: 2000, DoesNotFit: true, DeviceComputeMB: 600, DeviceContextMB: 5500, Evidence: memoryPlanEvidence{Level: memoryEvidenceOraclePlanned}})
			next, nextArgs, err := recomputeAutomaticContextRecovery(req, cfg, model, be, caps, plan, args, short, 0, nil)
			if err != nil || next == nil {
				t.Fatalf("the context of %d tokens is not cut: %v", plan.ContextSize, err)
			}
			if next.ContextSize >= plan.ContextSize || next.Parallel != tc.slots || next.ContextSize < tc.slots*placement.AgentContextMinimum || argValue(nextArgs, "--parallel") != strconv.Itoa(tc.slots) {
				t.Errorf("%d tokens on %d slots became %d on %d, want %d slots with the minimum", plan.ContextSize, plan.Parallel, next.ContextSize, next.Parallel, tc.slots)
			}
		})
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
