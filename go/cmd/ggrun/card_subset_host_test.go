//go:build linux

package main

import (
	"cmp"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/raketenkater/ggrun/pkg/backends"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
	"github.com/raketenkater/ggrun/pkg/server"
)

// amdPlanMoELarge is an MoE of 48 layers with light MiB of experts in each of
// the first 40, heavy MiB in the others and little beside them; 4160 and 5400
// make 210 GiB of weights, more than six cards hold. Every sixth layer keeps the
// whole context, the others a window of it.
func amdPlanMoELarge(light, heavy int64) *placement.ModelProfile {
	const layers, rest, embedding = 48, 90 << 20, 730 << 20
	m := &placement.ModelProfile{
		Path: "synthetic/moe-large.gguf", Basename: "moe-large", ModelArch: "qwen3moe", QuantType: "Q4_K_M", IsMoE: true,
		NumLayers: layers, NumParams: 350e9, NumExperts: 256, ExpertUsedCount: 8, ContextSize: 1048576, CTXTrain: 1048576,
		HiddenSize: 4096, EmbeddingLength: 4096, FeedForwardLength: 8192, ExpertFF: 2048,
		HeadCount: 64, HeadCountKV: 8, KeyLength: 128, ValueLength: 128, VocabSize: 200000, SlidingWindow: 1024,
		NonExpertBytes: layers*rest + 2*embedding, TokenEmbdBytes: embedding, OutputBytes: embedding,
		ExpertLayerBytes: amdPlanRuns(40, light<<20, 8, heavy<<20), NonExpertLayerBytes: amdPlanRuns(layers, rest),
	}
	m.RoutedExpertLayerBytes = m.ExpertLayerBytes
	for il, b := range m.ExpertLayerBytes {
		m.ExpertBytes += b
		windowed := 1
		if il%6 == 5 {
			windowed = 0
		}
		m.SWAPattern = append(m.SWAPattern, windowed)
	}
	m.SizeBytes = m.ExpertBytes + m.NonExpertBytes
	m.TotalSizeMB = int(m.SizeBytes >> 20)
	return m
}

// moeLargeOracle prices an argv of that model as a memory tool would: whole
// layers by the split, the experts of the first --n-cpu-moe layers on the host,
// KV and work memory by context and ubatch. The first card's work memory also
// holds the experts of one layer, which it copies in; the last card's is never
// below the output of a whole batch. EXTRA is Python over i, the card's place
// in the split: MiB of weights the plan does not know of. A plan of the general
// planner, without --device, fits.
const moeLargeOracle = `
import sys
a = sys.argv[1:]
open(LOG, "a").write(" ".join(a) + "\n")
def val(name, short=""):
    return next((a[i + 1] for i in range(len(a) - 1) if a[i] in (name, short)), "")
if not val("--device"):
    for i in range(CARDS):
        print("ROCm%d" % i, 20000, 1000, 900)
    print("Host", 730, 0, 100)
    sys.exit()
EXPERTS = [LIGHT] * 40 + [HEAVY] * 8
ctx, ub, host = int(val("--ctx-size", "-c")), int(val("--ubatch-size", "-ub")), int(val("--n-cpu-moe") or 0)
cards, split = val("--device").split(","), [float(v) for v in val("--tensor-split").split(",")]
edges = [sum(split[:i + 1]) / sum(split) for i in range(len(split))]
owner = [next(i for i, e in enumerate(edges) if slot / 49 < e) for slot in range(49)]
for i, card in enumerate(cards):
    mine = [il for il in range(48) if owner[il] == i]
    model = sum(90 + (0 if il < host else EXPERTS[il]) for il in mine) + (730 if owner[48] == i else 0) + (EXTRA)
    kv = sum(2176 * (ctx if il % 6 == 5 else 1024 + ub) for il in mine) >> 20
    work = 6 * ctx * ub // 2**20 + (800 + 40 * i) * ub // 2048
    if i == 0 and host > 0:
        work += EXPERTS[0] - 500 * ub // 2048
    if owner[48] == i:
        work = max(work, 3200 * ub // 2048)
    print(card, model, kv, work)
print("Host", 730 + sum(EXPERTS[:host]), 0, 6 * ctx * ub // 2**20 + 100 * ub // 2048)
`

// moeLargeDryRun is a dry run of such a model on cards with so much memory in
// use, to be run once or again, also with another amount of free RAM. asked are
// the argvs the memory tool was given.
func moeLargeDryRun(t *testing.T, model *placement.ModelProfile, usedMB []int, extra string, args ...string) (dryRun func(freeRAMMB ...int) (plan *launchPlan, asked []string, said string)) {
	t.Helper()
	if _, err := exec.LookPath("python3"); err != nil {
		t.Skip("python3 runs the memory tool")
	}
	const amd = "amd:0,amd:1,amd:2,amd:3,amd:4,amd:5"
	host := oneLaunchHost{devices: oneLaunchAMD6.devices[:len(usedMB)], usedMB: usedMB}
	args = append([]string{model.Path, "--gpus", amd[:6*len(usedMB)-1]}, args...)
	_, in, started := oneLaunchInputs(t, host, model, 0, args)
	dir := filepath.Dir(started)
	log := filepath.Join(dir, "asked")
	experts := model.ExpertLayerBytes
	oracle := strings.NewReplacer("LOG", fmt.Sprintf("%q", log), "EXTRA", extra, "CARDS", fmt.Sprint(len(usedMB)),
		"LIGHT", fmt.Sprint(experts[0]>>20), "HEAVY", fmt.Sprint(experts[len(experts)-1]>>20)).Replace(moeLargeOracle)
	for name, text := range map[string]string{
		"oracle.py":            oracle,
		backends.FitParamsTool: "#!/bin/sh\nexec python3 '" + filepath.Join(dir, "oracle.py") + "' \"$@\"\n\x00" + model.ModelArch + "\x00\n",
	} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(text), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	detected := in.Detect
	return func(freeRAMMB ...int) (plan *launchPlan, asked []string, said string) {
		t.Helper()
		_ = os.Remove(log)
		in.Detect = func() (*detect.Capabilities, error) {
			caps, err := detected()
			if len(freeRAMMB) > 0 {
				caps.RAM.FreeMB = freeRAMMB[0]
			}
			return caps, err
		}
		req, err := parseLaunchArgs(args)
		if err != nil {
			t.Fatal(err)
		}
		in.Note = func(n planNote) { said += n.Text }
		plan, lines, refusal, planErr := planDryRun(req, in)
		if planErr != nil || refusal != nil || plan.Refusal != nil {
			t.Fatalf("refusal %+v, error %+v, plan %+v", refusal, planErr, plan)
		}
		t.Cleanup(plan.discardScratch)
		return plan, loadedArgvs(t, log), said + strings.Join(lines, "\n")
	}
}

// A model the cards cannot hold with the context floor: the plan keeps all
// layers and the KV on the cards, best link first, and only the experts of the
// first layers in RAM. The first plan prices its buffers several times too high;
// the memory check measures them and the plan moves to the largest step.
func TestDryRunKeepsExpertsInRAM(t *testing.T) {
	launchOrderTestEnv(t)
	oneLaunchFakeSMI(t)
	// The memory tool refuses every plan but the first one, 1024 with 22 layers.
	const refusing = "0 if (ub, host) == (1024, 22) or i > 0 else "
	for _, c := range []struct {
		name       string
		usedMB     [6]int
		args       []string
		extra      string
		ctx, ub, n string
		asked      int // runs of the memory tool
	}{
		// The first plan, two other steps, the final plan.
		{name: "auto", extra: "0", ctx: "204800", ub: "2048", n: "16", asked: 4},
		// 11 layers fit by the driver's reading of the free memory, not by the
		// lower one of the backend's device list: refused once.
		{name: "typed context", args: []string{"--ctx-size", "65536"}, extra: "0", ctx: "65536", ub: "2048", n: "12", asked: 5},
		{name: "typed ubatch", args: []string{"-ub", "512"}, extra: "0", ctx: "204800", ub: "512", n: "11", asked: 2},
		// The RAM holds the largest step, but not with the room the launch wants
		// beside it.
		{name: "little RAM", args: []string{"--ram-budget", "74000", "--cgroup-headroom", "4096"}, extra: "0", ctx: "204800", ub: "1024", n: "14", asked: 5},
		// The minimum counts for each of the slots the user typed.
		{name: "two slots", args: []string{"--parallel", "2"}, extra: "0", ctx: "409600", ub: "2048", n: "22", asked: 4},
		// One card needs more than planned: one more layer in RAM, no less context.
		{name: "refused", extra: "1000 if i == 0 else 0", ctx: "204800", ub: "2048", n: "17", asked: 5},
		// One of the identical cards is partly in use: it gets fewer layers, the
		// others are full.
		{name: "one card in use", usedMB: [6]int{3: 6000}, extra: "0", ctx: "204800", ub: "2048", n: "18", asked: 4},
		// Every re-plan is refused, by more each time or once by less, or its
		// check fails: the launch goes back to the plan that passed.
		{name: "re-plans used up", extra: refusing + "5000 * (host - 15)", ctx: "204800", ub: "1024", n: "22", asked: 9},
		{name: "refusals used up", extra: refusing + "4200 * (host - 10)", ctx: "204800", ub: "1024", n: "22", asked: 9},
		{name: "check fails", extra: "0 if host == 22 else 1 // 0", ctx: "204800", ub: "1024", n: "22", asked: 5},
	} {
		launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: "amd/moe-large/" + c.name}}, func(t *testing.T) {
			dryRun := moeLargeDryRun(t, amdPlanMoELarge(4160, 5400), c.usedMB[:], c.extra, c.args...)
			plan, asked, said := dryRun()
			argv := plan.ServerArgv
			for flag, want := range map[string]string{"--device": "ROCm4,ROCm0,ROCm1,ROCm2,ROCm3,ROCm5", "-b": "2048", "-ot": "",
				"--ctx-size": c.ctx, "-ub": c.ub, "--n-cpu-moe": c.n} {
				if got := argValue(argv, flag); got != want {
					t.Errorf("%s %q, want %q", flag, got, want)
				}
			}
			if slices.Contains(argv, "--no-kv-offload") || !slices.Contains(argv, "--no-mmap") {
				t.Error("the KV or the experts are not held in memory")
			}
			if len(asked) != c.asked {
				t.Errorf("the memory tool ran %d times, want %d", len(asked), c.asked)
			}
			t.Logf("asked:\n%s\n%s\nargv: %s", strings.Join(asked, "\n"), said, strings.Join(argv, " "))

			// Once it served, a dry run shows it again after one check, as a
			// launch starts it.
			saveVerifiedConfigForLaunch(plan.Config, plan.Req, plan.Model, plan.Backend, plan.Caps, plan.Strategy, argv)
			if again, asked, said := dryRun(); len(asked) != 1 || !slices.Equal(again.ServerArgv, argv) {
				t.Errorf("after a start with it the memory tool ran %d times\n%s\nargv: %s", len(asked), said, strings.Join(again.ServerArgv, " "))
			}
		})
	}
}

// When no plan with experts in RAM can go on, the dry run ends as with the
// general planner alone. That keeps a typed context's cache on the cards too:
// the refused plans must not count as the try with the rules for the context
// (startWithContextFallback).
func TestDryRunHandsOverToTheGeneralPlanner(t *testing.T) {
	launchOrderTestEnv(t)
	oneLaunchFakeSMI(t)
	for _, c := range []struct {
		name, extra string
		args        []string
	}{
		{"every plan refused", "90000", nil},
		{"every check fails", "1 // 0", nil},
		{"typed context", "90000", []string{"--ctx-size", "204800"}},
		// The general planner's plan is checked against the RAM limit too.
		{"little RAM", "90000", []string{"--ram-budget", "70000", "--cgroup-headroom", "4096"}},
	} {
		launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: "amd/moe-large/" + c.name}}, func(t *testing.T) {
			dryRun := moeLargeDryRun(t, amdPlanMoELarge(4160, 5400), make([]int, 6), c.extra, c.args...)
			plan, asked, said := dryRun()
			t.Logf("asked:\n%s\n%s\nargv: %s", strings.Join(asked, "\n"), said, strings.Join(plan.ServerArgv, " "))
			if !strings.Contains(asked[0], "--device") {
				t.Errorf("first asked %s", asked[0])
			}
			t.Setenv("GGRUN_PLANNER", "general")
			alone, _, _ := dryRun()
			if usesCardSubset(alone.Strategy) || !slices.Equal(alone.ServerArgv, plan.ServerArgv) {
				t.Errorf("the general planner alone ends with %s", strings.Join(alone.ServerArgv, " "))
			}
			if ruled := slices.Contains(c.args, "--ctx-size"); alone.Strategy.Fallback != nil != ruled || slices.Contains(plan.ServerArgv, "--no-kv-offload") {
				t.Errorf("the rules for the context changed the general plan: %v, want %v", !ruled, ruled)
			}
		})
	}
}

// The plan saved on a day with more free RAM does not fit: the start ends with
// the plan it makes without a saved one, not with a smaller one or the general
// planner's.
func TestDryRunWithLessRAMThanTheSavedPlanNeeds(t *testing.T) {
	launchOrderTestEnv(t)
	oneLaunchFakeSMI(t)
	launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: "amd/moe-large/less RAM"}}, func(t *testing.T) {
		dryRun := moeLargeDryRun(t, amdPlanMoELarge(4160, 5400), make([]int, 6), "0", "--cgroup-headroom", "4096")
		want := map[int][]string{75000: nil, 87500: nil}
		for free := range want {
			plan, _, _ := dryRun(free)
			want[free] = plan.ServerArgv
		}
		saved, _, _ := dryRun()
		saveVerifiedConfigForLaunch(saved.Config, saved.Req, saved.Model, saved.Backend, saved.Caps, saved.Strategy, saved.ServerArgv)
		for free, argv := range want {
			plan, _, said := dryRun(free)
			if !hostExpertCardPlan(plan.Strategy) || slices.Equal(argv, saved.ServerArgv) || !slices.Equal(plan.ServerArgv, argv) {
				t.Errorf("%d MiB free: %s\nargv: %s\nwithout a saved plan: %s", free, said, strings.Join(plan.ServerArgv, " "), strings.Join(argv, " "))
			}
		}
	})
}

// A layout asked for once (GGRUN_PLANNER_LAYOUT) is replayed for that request
// only: without it every card is used again.
func TestDryRunForgetsARestrictedLayout(t *testing.T) {
	launchOrderTestEnv(t)
	oneLaunchFakeSMI(t)
	launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: "amd/moe-large/restricted once"}}, func(t *testing.T) {
		dryRun := moeLargeDryRun(t, amdPlanMoELarge(4160, 5400), make([]int, 6), "0")
		t.Setenv("GGRUN_PLANNER_LAYOUT", "layer:4")
		plan, _, _ := dryRun()
		saveVerifiedConfigForLaunch(plan.Config, plan.Req, plan.Model, plan.Backend, plan.Caps, plan.Strategy, plan.ServerArgv)
		again, asked, said := dryRun()
		if len(plan.Strategy.Devices) != 4 || !hostExpertCardPlan(plan.Strategy) || len(asked) != 1 || !slices.Equal(again.ServerArgv, plan.ServerArgv) {
			t.Fatalf("the memory tool ran %d times\n%s\nfirst  %v\nsecond %v", len(asked), said, plan.ServerArgv, again.ServerArgv)
		}
		t.Setenv("GGRUN_PLANNER_LAYOUT", "")
		if free, _, said := dryRun(); len(free.Strategy.Devices) != 6 || free.Strategy.NCPUMoE != 16 {
			t.Fatalf("%s\nargv: %v", said, free.ServerArgv)
		}
	})
}

// A model whose weights fit, but by the estimate not its work memory: the memory
// tool is asked with every expert on the cards before any go to RAM, with one
// card and with three. Only its refusal costs experts.
func TestDryRunAsksForTheCardsFirst(t *testing.T) {
	launchOrderTestEnv(t)
	oneLaunchFakeSMI(t)
	for _, c := range []struct {
		name      string
		cards     int
		expertsMB int64
		extra     string
		args      []string
		ubatch    string
		inRAM     bool
		asked     int // runs of the memory tool
	}{
		{"one card", 1, 440, "0", nil, "512", false, 1},
		{"three cards", 3, 1600, "0", nil, "512", false, 1},
		{"one card is short", 3, 1600, "2000 if i == 2 else 0", nil, "512", false, 2},
		{"every card is short", 3, 1600, "4000", nil, "2048", true, 6},
		{"typed step", 1, 440, "0", []string{"-ub", "2048"}, "2048", true, 4},
	} {
		launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: "amd/moe-near/" + c.name}}, func(t *testing.T) {
			plan, asked, said := moeLargeDryRun(t, amdPlanMoELarge(c.expertsMB, c.expertsMB), make([]int, c.cards), c.extra, c.args...)()
			argv := plan.ServerArgv
			if got := argValue(argv, "--n-cpu-moe"); (got != "") != c.inRAM || argValue(argv, "-ub") != c.ubatch || argValue(argv, "--ctx-size") != "204800" {
				t.Errorf("experts of %q layers in RAM", got)
			}
			if len(asked) != c.asked || strings.Contains(asked[0], "--n-cpu-moe") || !strings.Contains(asked[0], "-ub "+cmp.Or(argValue(c.args, "-ub"), "512")) {
				t.Errorf("the memory tool ran %d times, want %d, first with %s", len(asked), c.asked, asked[0])
			}
			t.Logf("asked:\n%s\n%s\nargv: %s", strings.Join(asked, "\n"), said, strings.Join(argv, " "))
		})
	}
}

// hostExpertStart starts the fixture's model on one of its cards, which leaves
// experts in RAM.
func (l *subsetLaunch) hostExpertStart(t *testing.T) (served, asked, loaded []string) {
	t.Helper()
	return l.start(t, &cardSubsetState{mode: "layer", cards: 1})
}

// start is one start of the fixture's model, with nil by the general planner
// alone. It returns the served argv and the argvs the memory tool and the server
// were given meanwhile.
func (l *subsetLaunch) start(t *testing.T, planner *cardSubsetState) (served, asked, loaded []string) {
	t.Helper()
	_, _ = os.Remove(l.fits), os.Remove(l.loads)
	request, profile := *l.req, *l.model // each start reads its own
	req, model := &request, &profile
	req.cardSubset = planner
	strategy, err := placement.Compute(l.caps, model, placementOptionsFromRequestCaps(req, model, l.be, l.cfg.CacheDir, l.caps))
	if err != nil || hostExpertCardPlan(strategy) != (planner != nil) {
		t.Fatalf("the first plan has experts in RAM: %v, %v", hostExpertCardPlan(strategy), err)
	}
	args := buildLaunchServerArgs(req, l.cfg, l.be, l.caps, model, strategy)
	p, strategy, args, err := startLaunchWithCUDAOOMRecoveryState(req, l.cfg, model, strategy, l.be, l.caps, args, 30*time.Second, newLaunchMemoryRecovery())
	if err != nil {
		t.Fatalf("%v, asked %v", err, layouts(t, l.fits))
	}
	defer p.Stop()
	// What a promoted launch files: the buffers its log shows, here smaller than
	// the memory tool's, and its configuration.
	recordMeasuredLaunchProbes(req, l.cfg, model, strategy, l.be, l.caps, p.LogBuf.String()+"sched_reserve: ROCm4 compute buffer size = 300.00 MiB\n", nil, 0)
	saveVerifiedConfigForLaunch(l.cfg, req, model, l.be, l.caps, strategy, args)
	return args, layouts(t, l.fits), layouts(t, l.loads)
}

// memoryToolRun is Python for the number of the memory tool's run in a start.
const memoryToolRun = "sum(1 for _ in open(a[0][:-16] + 'fits'))"

// The second start of a request serves the plan the first one ended with, after
// one run of the memory tool, although a refusal led there and the load changed
// the measured buffers.
func TestHostExpertPlanIsServedAgain(t *testing.T) {
	l := newSubsetLaunch(t, "", "3000 if "+memoryToolRun+" == 4 else 0", "False")
	first, asked, loaded := l.hostExpertStart(t)
	if len(asked) != 6 || len(loaded) != 1 {
		t.Fatalf("the case is not set up: asked %v, loaded %v", asked, loaded)
	}
	second, asked, loaded := l.hostExpertStart(t)
	if len(asked) != 1 || len(loaded) != 1 || !slices.Equal(second, first) {
		t.Errorf("asked %v, loaded %v\nfirst  %v\nsecond %v", asked, loaded, first, second)
	}
	// Without the record the evidence leads to another plan.
	if err := os.RemoveAll(filepath.Join(l.cfg.CacheDir, "verified-configs")); err != nil {
		t.Fatal(err)
	}
	if third, _, _ := l.hostExpertStart(t); slices.Equal(third, first) {
		t.Error("the plan is the same without the record: the case shows nothing")
	}
}

// The better plan runs out of memory at the load and no other of its kind
// passes: the launch goes back to the first plan, which had passed.
func TestHostExpertPlanFallsBackAfterALoad(t *testing.T) {
	l := newSubsetLaunch(t, "", "90000 if "+memoryToolRun+" > 4 and open(a[0][:-16] + 'fits').readline().rstrip() != ' '.join(a[1:]) else 0",
		"sum(1 for _ in open(a[0][:-12] + 'loads')) == 1")
	_, asked, loaded := l.hostExpertStart(t)
	if len(loaded) != 2 || loaded[1] != asked[0] || loaded[0] == asked[0] {
		t.Errorf("loaded %v, asked %v", loaded, asked)
	}
}

// A start that the temperature check refuses ends the launch: no other plan is
// tried.
func TestHostExpertPlanEndsWithARefusedStart(t *testing.T) {
	l := newSubsetLaunch(t, "", "0", "False")
	starts := 0
	setPreStartCheck(t, func() error { starts++; return errors.New("a card is too hot") })
	l.req.cardSubset = &cardSubsetState{mode: "layer", cards: 1}
	strategy, args := l.plan(t)
	_, last, _, err := startLaunchWithCUDAOOMRecoveryState(l.req, l.cfg, l.model, strategy, l.be, l.caps, args, 30*time.Second, newLaunchMemoryRecovery())
	if starts != 1 || !hostExpertCardPlan(last) || err == nil || !strings.Contains(err.Error(), "a card is too hot") {
		t.Errorf("%d starts, last on %v, %v", starts, last.Devices, err)
	}
}

// What ends a launch whatever it would plan next, and what does not.
func TestNoOtherPlanHelps(t *testing.T) {
	for _, c := range []struct {
		err  error
		ends bool
	}{
		{&server.StartRefused{Err: errors.New("a card is too hot")}, true},
		{server.ErrStartCanceled, true},
		{&deviceOrderMismatchError{}, true},
		{&backendModelFormatError{}, true},
		{&preflightUnresolvedError{errors.New("no plan passed")}, false},
	} {
		if got := noOtherPlanHelps(fmt.Errorf("start: %w", c.err)); got != c.ends {
			t.Errorf("%T: %v", c.err, got)
		}
	}
}

// After a plan with experts in RAM a launch goes on with one of another kind only
// while none with experts in RAM has passed.
func TestHostExpertPlanThatPassedIsKept(t *testing.T) {
	l := newSubsetLaunch(t, "", "0", "False")
	l.req.cardSubset = &cardSubsetState{mode: "layer", cards: 1}
	failed, args := l.plan(t)
	for _, passed := range []bool{false, true} {
		l.req.cardSubset = &cardSubsetState{} // on more cards no experts need the RAM
		recovery := newLaunchMemoryRecovery()
		if passed {
			recovery.passedHost.plans = []passedHostPlan{{failed, []string{"another argv"}}}
		}
		next, _, err := replanCardSubset(l.req, l.cfg, l.model, l.be, l.caps, failed, args, nil, recovery)
		if !hostExpertCardPlan(failed) || passed != (err != nil) || !passed && (!usesCardSubset(next) || hostExpertCardPlan(next)) {
			t.Errorf("one passed: %v, next %+v, %v", passed, next, err)
		}
	}
}

// No plan with experts in RAM loads, for a reason no plan answers: both that
// passed have their turn, then the plan that the general planner alone makes
// serves. What the others measured does not price it.
func TestHostExpertPlanHandsOverAfterALoad(t *testing.T) {
	l := newSubsetLaunch(t, "", "0", "n > 0", "the backend gave up")
	path := l.model.Path
	l.model = amdPlanMoELarge(4160, 5400) // more than the cards hold, also for the general planner
	l.model.Path, l.model.ModelArch = path, ""
	served, asked, loaded := l.start(t, &cardSubsetState{})
	if len(loaded) != 3 || loaded[1] != asked[0] || loaded[0] == asked[0] || slices.Contains(served, "--device") {
		t.Errorf("loaded %v, asked %v", loaded, asked)
	}
	l.cfg.CacheDir = t.TempDir()
	if alone, _, _ := l.start(t, nil); !slices.Equal(served, alone) {
		t.Errorf("served %v\nthe general planner alone %v", served, alone)
	}
}
