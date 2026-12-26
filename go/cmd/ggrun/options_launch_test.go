//go:build linux

package main

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"

	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/placement"
	"github.com/raketenkater/ggrun/pkg/tui"
)

// advancedScreen opens the Advanced screen. What it returns changes a row by the
// keys a user presses.
func advancedScreen(t *testing.T) (set func(label, value string)) {
	t.Helper()
	var m tea.Model = tui.InitialModel()
	m, _ = m.Update(tea.WindowSizeMsg{Width: 120, Height: 60})
	press := func(msg tea.KeyMsg) { m, _ = m.Update(msg) }
	typed := func(text string) { press(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune(text)}) }
	// down moves the cursor to the line that starts with text.
	down := func(text string) {
		t.Helper()
		for range 100 {
			if strings.Contains(m.View(), "> "+text) {
				return
			}
			press(tea.KeyMsg{Type: tea.KeyDown})
		}
		t.Fatalf("no line %q on the screen:\n%s", text, m.View())
	}
	press(tea.KeyMsg{Type: tea.KeyEsc}) // from the first-run page to the main screen
	typed("s")
	typed("a")
	return func(label, value string) {
		t.Helper()
		down(label + ":")
		press(tea.KeyMsg{Type: tea.KeyEnter})
		if strings.Contains(m.View(), "═══ "+label+" ═══") { // a list to pick from
			for range 10 {
				press(tea.KeyMsg{Type: tea.KeyUp})
			}
			down(value + "\n")
		} else {
			press(tea.KeyMsg{Type: tea.KeyCtrlU}) // empty the input line
			typed(value)
		}
		press(tea.KeyMsg{Type: tea.KeyEnter})
		if !strings.Contains(m.View(), "Saved: "+label+" = "+value) {
			t.Fatalf("%s = %s was not saved:\n%s", label, value, m.View())
		}
	}
}

// serverValue is the value the server gets for a flag, which stands in its
// command once.
func serverValue(t *testing.T, argv []string, spellings ...string) string {
	t.Helper()
	value, times := "", 0
	for i := 0; i+1 < len(argv); i++ {
		if slices.Contains(spellings, argv[i]) {
			value = argv[i+1]
			times++
		}
	}
	if times > 1 {
		t.Errorf("%s is %d times in the server's command: %v", spellings[0], times, argv)
	}
	return value
}

// serverSwitch is "on" or "off" when the server gets a switch, which stands in
// its command once.
func serverSwitch(t *testing.T, argv []string, o config.Option) string {
	t.Helper()
	var found []string
	for _, arg := range argv {
		switch {
		case slices.Contains(o.Flags, arg):
			found = append(found, "on")
		case slices.Contains(o.NoValue, arg):
			found = append(found, "off")
		}
	}
	if len(found) > 1 {
		t.Errorf("%s is %d times in the server's command: %v", o.Name, len(found), argv)
	}
	return strings.Join(found, " ")
}

// serverGets is the value the server gets for an option.
func serverGets(t *testing.T, argv []string, o config.Option) string {
	t.Helper()
	if o.Kind == config.Switch {
		return serverSwitch(t, argv, o)
	}
	return serverValue(t, argv, o.Flags...)
}

// withoutRecurrentState is a model that can drop a part of its context.
func withoutRecurrentState() *placement.ModelProfile {
	m := amdPlanDense27B()
	m.HasSSM, m.RecurrentState = 0, 0
	return m
}

// smallLookupTable is a model with a lookup table that also fits in RAM.
func smallLookupTable() *placement.ModelProfile {
	const table = 1 << 30
	m, from := amdPlanDense27B(), amdPlanMoELookup()
	m.SizeBytes += table
	m.TotalSizeMB += table >> 20
	m.SparseLookupBytes, m.SparseLookupKind, m.SparseLookupRanges = table, from.SparseLookupKind, from.SparseLookupRanges
	m.SparseLookupRanges[0].Bytes = table
	return m
}

// serverOptions are the options that reach the server's command as a flag of
// their own.
var serverOptions = []struct {
	option     string
	file, flag string // two values; the first is not the automatic one
	typedAuto  string // what a typed "auto" gives; "" is the automatic value
	host       oneLaunchHost
	model      func() *placement.ModelProfile
}{
	{"batch-size", "1024", "512", "", oneLaunchNVIDIA24, amdPlanDense27B},
	{"ubatch-size", "256", "128", "", oneLaunchNVIDIA24, amdPlanDense27B},
	{"threads", "3", "5", "", oneLaunchNVIDIA24, amdPlanDense27B},
	{"mmap", "off", "on", "", oneLaunchNVIDIA24, amdPlanDense27B},
	{"cache-ram", "1024", "0", "", oneLaunchNVIDIA24, amdPlanDense27B},
	{"ctx-checkpoints", "4", "8", "", oneLaunchNVIDIA24, amdPlanDense27B},
	{"flash-attn", "off", "auto", "auto", oneLaunchNVIDIA24, amdPlanDense27B},
	{"op-offload", "off", "on", "", oneLaunchNVIDIA24, amdPlanDense27B},
	{"cpu-range", "0-1", "0-3", "", oneLaunchNVIDIA24, amdPlanDense27B},
	{"context-shift", "on", "off", "", oneLaunchNVIDIA24, withoutRecurrentState},
	{"threads-batch", "3", "5", "", oneLaunchNVIDIA24, amdPlanDense27B},
	{"spec-draft-n-max", "5", "7", "", oneLaunchNVIDIA24, amdPlanDense27B},
	{"spec-draft-ngl", "5", "7", "auto", oneLaunchNVIDIA24, amdPlanDense27B},
	{"mlock", "on", "off", "", oneLaunchNVIDIA24, amdPlanDense27B},
	{"lazy-mode", "off", "on", "", oneLaunchNVIDIA24, smallLookupTable},
	{"checkpoint-min-step", "300", "700", "", oneLaunchNVIDIA24, amdPlanDense27B},
	{"cache-reuse", "64", "128", "", oneLaunchNVIDIA24, amdPlanDense27B},
	{"verbosity", "3", "2", "", oneLaunchNVIDIA24, amdPlanDense27B},
}

// typedWord is how a typed value stands in the server's command, which has no
// word for what the server does by itself.
func typedWord(o config.Option, value string) string {
	if o.Kind == config.Switch && len(o.NoValue) == 0 && value == "off" || o.Name == "mmap" && value == "on" {
		return ""
	}
	return value
}

// An option reaches the server's command from the command line, the config file
// and the terminal interface, and a flag wins over the file, the file over the
// automatic value.
func TestOptionReachesTheServerFromEveryPlace(t *testing.T) {
	launchOrderTestEnv(t)
	oneLaunchFakeSMI(t)
	for _, c := range serverOptions {
		launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: c.option}}, func(t *testing.T) {
			o := optionNamed(t, c.option)
			model := c.model()
			port := strconv.Itoa(oneLaunchFreePort(t))
			value := func(args ...string) string {
				t.Helper()
				argv, _ := oneLaunchArgv(t, c.host, model, 600, false, append([]string{model.Path, "--port", port, "--ctx-size", "32768"}, args...))
				return serverGets(t, argv, o)
			}
			typed := func(flag, value string) []string {
				if o.Kind == config.Switch {
					return []string{flag + "=" + value}
				}
				return []string{flag, value}
			}
			check := func(from, got, want string) {
				t.Helper()
				if got != want {
					t.Errorf("%s: the server gets %s %q, want %q", from, c.option, got, want)
				}
			}
			screen := tuiLaunchArgs(&tui.LaunchRequest{ModelPath: model.Path, CtxFlag: "32768", KVPlacement: "auto", SupportExpert: "auto"}, nil)[1:]

			optionConfigFile(t)
			auto := value()
			if auto == c.file || c.flag == c.file {
				t.Fatalf("the automatic value is %q: the case proves nothing", auto)
			}
			for _, flag := range o.Flags {
				check(flag, value(typed(flag, c.file)...), c.file)
			}
			for _, flag := range o.NoValue {
				check(flag, value(flag), "off")
			}
			set := advancedScreen(t)
			set(o.Label, c.file)
			check("terminal interface", value(screen...), c.file)
			set(o.Label, config.Auto)
			check("terminal interface, back to auto", value(screen...), auto)

			optionConfigFile(t, "LLM_"+o.Key+"="+c.file)
			check("config file, automatic context", value("--ctx-size", "fit"), c.file)
			check("flag over config file", value(o.Typed(c.flag)...), typedWord(o, c.flag))
			if c.typedAuto == "" {
				c.typedAuto = auto
			}
			check("typed auto over config file", value(o.Typed(config.Auto)...), c.typedAuto)

			req, in, _ := oneLaunchInputs(t, c.host, model, 600, []string{model.Path, "--port", port, "--no-such-flag"})
			var notes strings.Builder
			in.Note = func(n planNote) { notes.WriteString(n.Text) }
			plan, _, _, planErr := planDryRun(req, in)
			if planErr != nil {
				t.Fatal(planErr)
			}
			t.Cleanup(plan.discardScratch)
			if line := "the plan is made without it: " + o.Flags[0] + "\n"; strings.Contains(notes.String(), line) != o.Unplanned {
				t.Errorf("the line %q is wrong here:\n%s", line, notes.String())
			}
		})
	}
}

// The backend is started with every option that the config file sets, or a flag
// over it. One start takes them all: a start that fails waits two seconds.
func TestLaunchStartsTheServerWithEveryOption(t *testing.T) {
	launchOrderTestEnv(t)
	oneLaunchFakeSMI(t)
	launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: "every-option"}}, func(t *testing.T) {
		model := smallLookupTable()
		model.HasSSM, model.RecurrentState = 0, 0 // now it can use them all
		var saved, typed []string
		for _, c := range serverOptions {
			o := optionNamed(t, c.option)
			saved = append(saved, "LLM_"+o.Key+"="+c.file)
			typed = append(typed, o.Typed(c.flag)...)
		}
		optionConfigFile(t, saved...)
		args := []string{model.Path, "--port", strconv.Itoa(oneLaunchFreePort(t)), "--ctx-size", "32768"}
		fromFile, _ := oneLaunchArgv(t, oneLaunchNVIDIA24, model, 600, true, args)
		overFile, _ := oneLaunchArgv(t, oneLaunchNVIDIA24, model, 600, true, append(args, typed...))
		for _, c := range serverOptions {
			o := optionNamed(t, c.option)
			if got := serverGets(t, fromFile, o); got != c.file {
				t.Errorf("config file: the server is started with %s %q, want %q", c.option, got, c.file)
			}
			if got, want := serverGets(t, overFile, o), typedWord(o, c.flag); got != want {
				t.Errorf("flag over config file: the server is started with %s %q, want %q", c.option, got, want)
			}
		}
	})
}

func optionNamed(t *testing.T, name string) config.Option {
	t.Helper()
	at := slices.IndexFunc(config.Options, func(o config.Option) bool { return o.Name == name })
	if at < 0 {
		t.Fatalf("there is no option %s", name)
	}
	return config.Options[at]
}

// planOptions are the options that show in other parts of the server's command,
// or that only one launch can have. DIR is the model's folder.
var planOptions = []struct {
	option, value string
	beside        string // other flags of the launch with and without the option
	host          oneLaunchHost
	model         func() *placement.ModelProfile
}{
	{"gpus", "0", "", oneLaunchNVIDIA3, amdPlanDense27B},
	{"cpu", "on", "", oneLaunchNVIDIA24, amdPlanDense27B},
	{"tensor-split", "1,2,1", "", oneLaunchNVIDIA3, amdPlanDense27B},
	{"split-mode", "row", "", oneLaunchNVIDIA3, amdPlanDense27B},
	{"override-tensor", "exps=CPU", "", oneLaunchNVIDIA24, amdPlanDense27B},
	{"gpu-layers", "20", "", oneLaunchNVIDIA24, amdPlanDense27B},
	{"main-gpu", "2", "", oneLaunchNVIDIA3, amdPlanDense27B},
	{"device", "CUDA0,CUDA1", "", oneLaunchNVIDIA3, amdPlanDense27B},
	{"n-cpu-moe", "3", "", oneLaunchNVIDIA3, amdPlanMoESmall},
	{"cpu-moe", "on", "", oneLaunchNVIDIA3, amdPlanMoESmall},
	{"ctx-size", "4096", "", oneLaunchNVIDIA24, amdPlanDense27B},
	{"ctx-min", "65536", "", oneLaunchHost{inventory: "gpu12", devices: []string{"CUDA0"}}, goldenPlanMoE},
	{"kv-placement", "cpu", "", oneLaunchNVIDIA24, amdPlanDense27B},
	{"kv-quality", "high", "", oneLaunchNVIDIA24, amdPlanDense27B},
	{"swa-full", "on", "", oneLaunchNVIDIA24, amdPlanDense30B},
	{"parallel", "2", "", oneLaunchNVIDIA24, amdPlanDense27B},
	{"kv-offload", "off", "", oneLaunchNVIDIA24, amdPlanDense27B},
	{"spec", "ngram", "", oneLaunchNVIDIA24, amdPlanDense27B},
	{"force-spec-moe", "on", "--spec ngram", oneLaunchNVIDIA3, amdPlanMoESmall},
	{"model-draft", "DIR/draft.gguf", "", oneLaunchNVIDIA24, amdPlanDense27B},
	{"device-draft", "CUDA0", "", oneLaunchNVIDIA24, amdPlanDense27B},
	{"vision", "on", "", oneLaunchNVIDIA24, amdPlanDense27B},
	{"mmproj", "DIR/mmproj.gguf", "", oneLaunchNVIDIA24, amdPlanDense27B},
	{"ram-budget", "24G", "--cpu", oneLaunchNVIDIA24, amdPlanDense27B},
	{"ram-limit-percent", "25", "--cpu", oneLaunchNVIDIA24, amdPlanDense27B},
	{"ram-headroom", "86G", "--cpu", oneLaunchNVIDIA24, amdPlanDense27B},
	{"vram-headroom", "4G", "", oneLaunchNVIDIA24, amdPlanDense27B},
	{"cgroup-headroom", "92000", "--cpu --no-mmap", oneLaunchNVIDIA24, amdPlanDense27B},
	{"port", "1234", "", oneLaunchNVIDIA24, amdPlanDense27B},
	{"host", "127.0.0.2", "", oneLaunchNVIDIA24, amdPlanDense27B},
	{"chat-template", "chatml", "", oneLaunchNVIDIA24, amdPlanDense27B},
	{"claude-profile", claudeProfileInteractive, "--claude-code --cpu", oneLaunchNVIDIA24, goldenPlanModels["dense-small"]},
	{"claude-penalties", "full", "--claude-code", oneLaunchNVIDIA24, amdPlanDense27B},
}

// With the option the server gets another command, and an option that is handed
// on stands in it once, with the user's value.
func TestOptionChangesThePlan(t *testing.T) {
	launchOrderTestEnv(t)
	dir, port := t.TempDir(), strconv.Itoa(oneLaunchFreePort(t))
	if err := os.WriteFile(filepath.Join(dir, "mmproj.gguf"), nil, 0o600); err != nil {
		t.Fatal(err)
	}
	plain := map[string][]string{} // the launches without the option
	for _, c := range planOptions {
		launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: c.option}}, func(t *testing.T) {
			t.Setenv("LLM_SERVER_SKIP_MMPROJ_CHECK", "1")
			o, model, value := optionNamed(t, c.option), c.model(), strings.Replace(c.value, "DIR", dir, 1)
			model.Path = filepath.Join(dir, "model.gguf")
			args := append([]string{model.Path, "--port", port}, strings.Fields(c.beside)...)
			launch := fmt.Sprint(c.host, model.Basename, c.beside)
			if plain[launch] == nil {
				plain[launch], _ = oneLaunchArgv(t, c.host, model, 600, false, args)
			}
			with, _ := oneLaunchArgv(t, c.host, model, 600, false, append(slices.Clone(args), o.Typed(value)...))
			if slices.Equal(with, plain[launch]) {
				t.Errorf("%v changes nothing: %q", o.Typed(value), with)
			}
			if o.Route != config.PassedOn {
				return
			}
			if got := serverGets(t, with, o); got != value {
				t.Errorf("the server gets %q, want %q: %q", got, value, with)
			}
		})
	}
}

// Claude Code mode lowers a saved number of parallel requests that would leave
// each too little context, and names it. A typed number is kept.
func TestLoweredParallelIsNamed(t *testing.T) {
	launchOrderTestEnv(t)
	for _, c := range []struct {
		name, args string
		model      func() *placement.ModelProfile
		line       string
	}{
		{"typed context", "--claude-code --cpu --ctx-size 32768", goldenPlanModels["dense-small"],
			"PARALLEL=3 is lowered to 1, for 32768 tokens per request; --parallel 3 keeps it\n"},
		{"automatic context", "--claude-code --claude-reviewer off", withoutRecurrentState, "PARALLEL=3 is lowered to 1, for "},
		{"typed number", "--claude-code --claude-reviewer off --parallel 3", withoutRecurrentState, ""},
		{"no Claude Code", "", withoutRecurrentState, ""},
	} {
		launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: c.name}}, func(t *testing.T) {
			optionConfigFile(t, "PARALLEL=3")
			model := c.model()
			args := append([]string{model.Path, "--port", strconv.Itoa(oneLaunchFreePort(t))}, strings.Fields(c.args)...)
			req, in, _ := oneLaunchInputs(t, oneLaunchNVIDIA24, model, 600, args)
			var notes strings.Builder
			in.Note = func(n planNote) { notes.WriteString(n.Text) }
			plan, _, _, planErr := planDryRun(req, in)
			if planErr != nil {
				t.Fatal(planErr)
			}
			t.Cleanup(plan.discardScratch)
			slots := 3
			if c.line != "" {
				slots = 1
			}
			out := notes.String()
			if plan.Strategy.Parallel != slots || !strings.Contains(out, c.line) || strings.Contains(out, "is lowered to") != (c.line != "") {
				t.Errorf("%d requests at once, want %d and the line %q in\n%s", plan.Strategy.Parallel, slots, c.line, out)
			}
		})
	}
}

// The same settings give one server command, typed, saved in the config file and
// chosen in the terminal interface, in the dry run and in the launch: three hosts
// also start the backend, each from one of the places.
func TestOneLaunchPlanWithSettings(t *testing.T) {
	launchOrderTestEnv(t)
	oneLaunchFakeSMI(t)
	for _, c := range []struct {
		name     string
		model    func() *placement.ModelProfile
		host     oneLaunchHost
		launched string
	}{
		{"nvidia/dense-27b", amdPlanDense27B, oneLaunchNVIDIA24, "terminal interface"},
		{"nvidia/moe-lookup", amdPlanMoELookup, oneLaunchNVIDIA3, ""},
		{"reserved/dense-27b", amdPlanDense27B, oneLaunchReserved, "config file"},
		{"reserved/moe-ngram", amdPlanMoENgram, oneLaunchReservedLazy, "terminal interface"},
	} {
		launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: c.name}}, func(t *testing.T) {
			model, port := c.model(), oneLaunchFreePort(t)
			plain := []string{model.Path, "--port", strconv.Itoa(port)}
			typed := append(slices.Clone(plain), "--ctx-size", "32768", "--kv-quality", "low", "--parallel", "2", "--ubatch-size", "256", "--threads", "5")
			argv := func(launch bool, args []string, settings ...string) []string {
				t.Helper()
				optionConfigFile(t, settings...)
				got, _ := oneLaunchArgv(t, c.host, model, 600, launch, args)
				return got
			}
			auto, want := argv(false, plain), argv(false, typed)
			if slices.Equal(auto, want) {
				t.Fatalf("the settings change nothing: %q", want)
			}
			check := func(from string, args []string, settings ...string) {
				t.Helper()
				for _, launch := range []bool{false, true} {
					if launch && from != c.launched {
						continue
					}
					if got := argv(launch, args, settings...); !slices.Equal(got, want) {
						t.Errorf("%s, launch %v:\n%q\nwant\n%q", from, launch, got, want)
					}
				}
			}

			advanced := []string{"UBATCH_SIZE=256", "THREADS=5"} // the Advanced screen saves them
			optionConfigFile(t, advanced...)
			cfg, err := config.Load()
			if err != nil {
				t.Fatal(err)
			}
			check("terminal interface", tuiLaunchArgs(&tui.LaunchRequest{ModelPath: model.Path, Port: port, CtxFlag: "32768", KVPlacement: "auto",
				KVQuality: "low", KVQualitySet: true, Parallel: 2, ParallelSet: true, SupportExpert: "auto"}, cfg), advanced...)

			all := append(advanced, "CTX_SIZE=32768", "KV_QUALITY=low", "PARALLEL=2")
			check("config file", plain, all...)
		})
	}
}

// An option that this launch cannot use is named with the reason. A saved layout
// is meant for every model and stays silent.
func TestOptionWithoutEffectSaysSo(t *testing.T) {
	launchOrderTestEnv(t)
	const amd = "--gpus amd:0,amd:1,amd:2,amd:3,amd:4,amd:5 "
	const notPlaced = " has no effect here: only MoE models on AMD cards are placed that way\n"
	const notForced = " is left out: for a MoE model --force-spec-moe must allow it\n"
	for _, c := range []struct {
		name, file, args string
		want             string // the line; "" is none
		host             oneLaunchHost
		model            func() *placement.ModelProfile
	}{
		{"nvidia, layout", "", "--planner-layout layer:4", "--planner-layout layer:4" + notPlaced, oneLaunchNVIDIA3, amdPlanMoESmall},
		{"nvidia, subset", "", "--planner subset", "--planner subset" + notPlaced, oneLaunchNVIDIA24, amdPlanDense27B},
		{"nvidia, general", "", "--planner general", "", oneLaunchNVIDIA24, amdPlanDense27B},
		{"nvidia, automatic", "", "--planner auto", "", oneLaunchNVIDIA24, amdPlanDense27B},
		{"nvidia, saved", "PLANNER_LAYOUT=layer:4", "", "", oneLaunchNVIDIA24, amdPlanDense27B},
		{"amd, dense model", "", amd + "--planner-layout layer:4", "--planner-layout layer:4" + notPlaced, oneLaunchAMD6, amdPlanDense27B},
		{"amd, MoE model", "", amd + "--planner-layout layer:4", "", oneLaunchAMD6Lazy, amdPlanMoENgram},
		{"n-gram draft, MoE model", "", "--spec ngram", "[spec] ngram" + notForced, oneLaunchNVIDIA3, amdPlanMoESmall},
		{"saved draft model, MoE model", "SPEC=draft", "", "[spec] draft" + notForced, oneLaunchNVIDIA3, amdPlanMoESmall},
		{"n-gram draft, allowed", "FORCE_SPEC_MOE=on", "--spec ngram", "", oneLaunchNVIDIA3, amdPlanMoESmall},
		{"n-gram draft, dense model", "", "--spec ngram", "", oneLaunchNVIDIA24, amdPlanDense27B},
	} {
		launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: c.name}}, func(t *testing.T) {
			optionConfigFile(t, c.file)
			model := c.model()
			req, in, _ := oneLaunchInputs(t, c.host, model, 600, append([]string{model.Path, "--port", strconv.Itoa(oneLaunchFreePort(t))}, strings.Fields(c.args)...))
			var notes strings.Builder
			in.Note = func(n planNote) { notes.WriteString(n.Text) }
			plan, _, _, planErr := planDryRun(req, in)
			if planErr != nil {
				t.Fatal(planErr)
			}
			t.Cleanup(plan.discardScratch)
			said := notes.String()
			for _, line := range []string{notPlaced, notForced} {
				if strings.Contains(said, line) != strings.HasSuffix(c.want, line) || !strings.Contains(said, c.want) {
					t.Errorf("want %q, said:\n%s", c.want, said)
				}
			}
		})
	}
}

// optionTests names, for an option that no server command shows, the test that
// proves its effect, and the option's word there: a flag, the key, or the field
// of the request or config that the option sets.
var optionTests = map[string][2]string{
	"reserved-gpus":           {"TestReservedGPUsDefaultCards", "RESERVED_GPUS"},
	"planner":                 {"TestPlannerFromEveryPlace", "PLANNER"},
	"planner-layout":          {"TestPlannerFromEveryPlace", "PLANNER_LAYOUT"},
	"ngram-staging":           {"TestOneLaunchPlanPassesTheStagedModel", "NGRAM_STAGING"},
	"ngram-stage-dir":         {"TestOneLaunchPlanPassesTheStagedModel", "NGRAM_STAGE_DIR"},
	"allow-live-memory-probe": {"TestConfirmLiveMemoryProbeRequiresExplicitNonInteractiveConsent", "AllowLiveMemoryProbe"},
	"amd-junction-stop":       {"TestAMDHostChecks", "AMDJunctionStopC"},
	"amd-junction-margin":     {"TestAMDHostChecks", "AMDJunctionCritMarginC"},
	"amd-mem-stop":            {"TestAMDHostChecks", "AMDMemStopC"},
	"amd-power-cap":           {"TestAMDHostChecks", "AMDPowerCapW"},
	"amd-fan-service":         {"TestAMDHostChecks", "AMDFanService"},
	"assume-yes":              {"TestAssumeYesFromEveryPlace", "ASSUME_YES"},
	"first-start-test":        {"TestActiveProfileIsBoundToTheEngineBuild", "FIRST_START_TEST"},
	"first-start-test-time":   {"TestFirstStartTestTimeIsAnOption", "FIRST_START_TEST_TIME"},
	"calibrate":               {"TestCalibrationPlanForcedOnIgnoresSizeGate", "Calibrate"},
	"calibrate-time":          {"TestSetSearchTimeBoundsTheExperiment", "CALIBRATE_TIME"},
	"no-cached-config":        {"TestSaveVerifiedConfigSkipsNoCachedConfig", "NoCachedConfig"},
	"restarts-per-hour":       {"TestRestartsPerHourIsAnOption", "RESTARTS_PER_HOUR"},
	"serve-hang-timeout":      {"TestServingHangLimits", "ServeHangTimeout"},
	"health-timeout":          {"TestHealthTimeoutEndsAProgressingStart", "HealthTimeout"},
	"port-auto":               {"TestTypedPortAutoLetsATypedPortMove", "--port-auto"},
	"backend":                 {"TestSelectBackendBackendFlagOverridesConfiguredServerBin", "Backend"},
	"server-bin":              {"TestMissingExplicitServerBinNeverFallsBack", "--server-bin"},
	"amd-llama-server":        {"TestReservedGPUsDefaultIsTheTypedLaunch", "AMD_LLAMA_SERVER"},
	"claude-reviewer":         {"TestClaudeReviewerOffMakesNoReservation", "--claude-reviewer"},
	"claude-max-active":       {"TestClaudeMaxActiveOverrideIsClampedToSlots", "ClaudeMaxActive"},
	"support-expert":          {"TestAdviseUnclassifiedLaunchFailurePolicyAndAdvisory", "SupportExpert"},
	"support-online":          {"TestMaybeAnalyzeLaunchFailureForcesOnlineOnEscalation", "SupportOnline"},
	"support-model":           {"TestSupportModelNamesTheExpertsFile", "SUPPORT_MODEL"},
	"search-backend":          {"TestTypedSearchReachesTheSession", "--search-backend"},
	"search-searxng-url":      {"TestTypedSearchReachesTheSession", "--search-searxng-url"},
}

// No option is offered that nobody reads: each is in one of the tables of server
// commands or has a test of its effect.
func TestEveryOptionHasATestOfItsEffect(t *testing.T) {
	isolateConfig(t)
	inTable := map[string]bool{}
	for _, c := range serverOptions {
		inTable[c.option] = true
	}
	for _, c := range planOptions {
		inTable[c.option] = true
	}
	tests := map[string]string{}
	files, err := filepath.Glob(filepath.Join("..", "..", "*", "*", "*_test.go"))
	if err != nil || len(files) == 0 {
		t.Fatalf("%d test files: %v", len(files), err)
	}
	for _, path := range files {
		src, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		fset := token.NewFileSet()
		file, err := parser.ParseFile(fset, path, src, 0)
		if err != nil {
			t.Fatal(err)
		}
		for _, d := range file.Decls {
			if f, ok := d.(*ast.FuncDecl); ok {
				tests[f.Name.Name] = string(src[fset.Position(f.Pos()).Offset:fset.Position(f.End()).Offset])
			}
		}
	}
	field := func(name string, args ...string) string {
		optionConfigFile(t)
		req, err := parseLaunchArgs(append([]string{"m.gguf"}, args...))
		if err != nil {
			t.Fatal(err)
		}
		if f := reflect.ValueOf(req).Elem().FieldByName(name); f.IsValid() {
			return fmt.Sprint(f)
		}
		return fmt.Sprint(reflect.ValueOf(req.config).Elem().FieldByName(name))
	}
	for _, o := range config.Options {
		test, listed := optionTests[o.Name]
		if o.Exception != "" || inTable[o.Name] {
			if listed {
				t.Errorf("%s needs no entry in optionTests", o.Name)
			}
			continue
		}
		name, word := test[0], test[1]
		if !listed || !regexp.MustCompile(`(^|[^\w-])(LLM_)?`+regexp.QuoteMeta(word)+`($|[^\w-])`).MatchString(tests[name]) {
			t.Errorf("no test proves the effect of %s: %q does not name %q", o.Name, name, word)
			continue
		}
		if word == o.Key || slices.Contains(o.Flags, word) {
			continue
		}
		mode := []string{"--claude-code"}
		if value := optionSamples(o)[0]; field(word, mode...) == field(word, append(mode, o.Typed(value)...)...) {
			t.Errorf("%s does not set %s, which %s uses", o.Name, word, name)
		}
	}
}

// Without flash attention the server takes only an uncompressed cache: the
// automatic type follows, and of two values that exclude each other the typed
// one stays.
func TestFlashAttentionOffPlansAnUncompressedCache(t *testing.T) {
	launchOrderTestEnv(t)
	oneLaunchFakeSMI(t)
	launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: "flash-attention"}}, func(t *testing.T) {
		model := amdPlanDense27B()
		// With a typed context the cache type is not lowered for a longer one.
		args := []string{model.Path, "--port", strconv.Itoa(oneLaunchFreePort(t)), "--ctx-size", "32768"}
		for _, c := range []struct {
			file, typed        string
			flash, cache, note string
			launched           bool // also starts the backend
		}{
			{"", "", "on", "q8_0", "", false},
			{"", "--flash-attn off", "off", "f16", "", false},
			{"FLASH_ATTN=off", "", "off", "f16", "", true},
			{"FLASH_ATTN=off", "--kv-quality bf16", "off", "bf16", "", false},
			{"FLASH_ATTN=off", "--kv-quality mid", "on", "q8_0", "FLASH_ATTN=off gives way to --kv-quality mid", false},
			{"FLASH_ATTN=off", "--split-mode tensor", "on", "q8_0", "FLASH_ATTN=off gives way to --split-mode tensor", false},
			{"KV_QUALITY=low", "-fa off", "off", "f16", "KV_QUALITY=low gives way to -fa off", true},
			{"KV_QUALITY=low\nFLASH_ATTN=off", "", "off", "f16", "KV_QUALITY=low gives way to FLASH_ATTN=off", false},
		} {
			optionConfigFile(t, c.file)
			configNotes.Clear()
			for _, launch := range []bool{false, true} {
				if launch && !c.launched {
					continue
				}
				said := captureStderr(t, func() {
					argv, _ := oneLaunchArgv(t, oneLaunchNVIDIA24, model, 600, launch, append(slices.Clone(args), strings.Fields(c.typed)...))
					got := []string{serverValue(t, argv, "-fa", "--flash-attn"), serverValue(t, argv, "--cache-type-k"), serverValue(t, argv, "--cache-type-v")}
					if want := []string{c.flash, c.cache, c.cache}; !slices.Equal(got, want) {
						t.Errorf("%q, %q, launch %v: flash attention and cache types %v, want %v", c.file, c.typed, launch, got, want)
					}
				})
				if !launch && c.note != "" && !strings.Contains(said, "[config] "+c.note+"\n") {
					t.Errorf("%q, %q: %q is not said:\n%s", c.file, c.typed, c.note, said)
				}
			}
		}
		if _, err := parseLaunchArgs(append(slices.Clone(args), "--flash-attn", "off", "--kv-quality", "mid")); err == nil || !strings.Contains(err.Error(), "use --kv-quality f16 with it") {
			t.Errorf("two typed flags that exclude each other: %v", err)
		}
	})
}

// A saved value that contradicts a typed flag of another option gives way, in
// the plan and in the launch, and one line says so.
func TestSavedStepGivesWayToTypedBatch(t *testing.T) {
	launchOrderTestEnv(t)
	oneLaunchFakeSMI(t)
	launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: "typed-batch"}}, func(t *testing.T) {
		model := amdPlanDense27B()
		optionConfigFile(t, "LLM_UBATCH_SIZE=1024")
		args := []string{model.Path, "--port", strconv.Itoa(oneLaunchFreePort(t)), "--ctx-size", "32768", "-b", "512"}
		for _, launch := range []bool{false, true} {
			configNotes.Clear()
			said := captureStderr(t, func() {
				argv, _ := oneLaunchArgv(t, oneLaunchNVIDIA24, model, 600, launch, args)
				batch, step := serverValue(t, argv, "-b", "--batch-size"), serverValue(t, argv, "-ub", "--ubatch-size")
				if batch != "512" || step != "512" {
					t.Errorf("launch %v: batch %s, step %s", launch, batch, step)
				}
			})
			if got := strings.Count(said, "[config] UBATCH_SIZE=1024 gives way to -b 512\n"); got != 1 {
				t.Errorf("launch %v: said %d times:\n%s", launch, got, said)
			}
		}
	})
}

// A launch saves its plan for the next ones. A placement the user typed belongs
// to its own launch: the next one without the flag gets the plain plan again.
func TestTypedPlacementEndsWithItsLaunch(t *testing.T) {
	launchOrderTestEnv(t)
	oneLaunchFakeSMI(t)
	launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: "typed-placement"}}, func(t *testing.T) {
		optionConfigFile(t)
		model := amdPlanMoENgram()
		args := []string{model.Path, "--port", strconv.Itoa(oneLaunchFreePort(t))}
		_, in, _ := oneLaunchInputs(t, oneLaunchNVIDIA3, model, 600, args)
		plan := func(typed ...string) *launchPlan {
			t.Helper()
			req, err := parseLaunchArgs(append(slices.Clone(args), typed...))
			if err != nil {
				t.Fatal(err)
			}
			req.ProfilePolicyIdentity = requestedLaunchPolicyIdentity(req, model)
			plan, planErr := planLaunch(req, in)
			if planErr != nil || plan.Refusal != nil {
				t.Fatalf("%v: %+v %+v", typed, planErr, plan)
			}
			return plan
		}
		for _, typed := range [][]string{
			{"-ot", `blk\.1\.ffn_.*_exps.*=CUDA1`}, {"--tensor-split", "3,1,1"}, {"--split-mode", "row"},
			{"--n-cpu-moe", "3"}, {"--cpu-moe"}, {"-ngl", "20"}, {"--no-kv-offload"}, {"--cpu-range", "0-1"},
			{"--flash-attn", "off"}, {"--flash-attn", "off", "--kv-quality", "f16"},
		} {
			// The same launch without the first flag. Of the last case only the
			// cache type stays, which flash attention off would choose as well.
			var without []string
			if len(typed) > 2 {
				without = typed[2:]
			}
			before := plan(without...)
			plain := before.ServerArgv
			p := plan(typed...)
			if typed[0] == "--flash-attn" && p.Req.ProfilePolicyIdentity == before.Req.ProfilePolicyIdentity {
				t.Errorf("%v: the launch profile is filed under the key of one without it", typed)
			}
			if slices.Equal(p.ServerArgv, plain) {
				t.Errorf("%v changes nothing: the case proves nothing", typed)
			}
			// What a launch that serves keeps (verifyAndActivateLaunch). The path
			// is empty when it started from the saved plan of an equal launch.
			if path := p.Strategy.PlacementCachePath; path != "" {
				if err := placement.SavePlacementCache(path, placement.StrategyToCacheEntry(p.Strategy)); err != nil {
					t.Fatal(err)
				}
			}
			saveVerifiedConfigForLaunch(p.Config, p.Req, model, p.Backend, p.Caps, p.Strategy, p.ServerArgv)
			if again := plan(typed...); !again.Strategy.VerifiedConfigReused || !slices.Equal(again.ServerArgv, p.ServerArgv) {
				t.Errorf("%v: the saved plan is not used again: %v\n%v\n%v", typed, again.Strategy.VerifiedConfigReused, again.ServerArgv, p.ServerArgv)
			}
			if got := plan(without...).ServerArgv; !slices.Equal(got, plain) {
				t.Errorf("after a launch with %v, one without it gets\n%v, want\n%v", typed, got, plain)
			}
		}
	})
}

// --yes sets a config value for one launch. It answers the question a dense
// model asks before it goes to system RAM.
func TestAssumeYesFromEveryPlace(t *testing.T) {
	launchOrderTestEnv(t)
	oneLaunchFakeSMI(t)
	launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: "assume-yes"}}, func(t *testing.T) {
		model := amdPlanDense27B()
		asks := func(from string, want bool, args ...string) {
			t.Helper()
			for _, launch := range []bool{false, true} {
				req, in, _ := oneLaunchInputs(t, oneLaunchNVIDIA24, model, 600, append([]string{model.Path}, args...))
				if launch {
					in.Config = launchPlanInputs(req, req.config, model, "").Config
				}
				in.Answers = planAnswers{In: strings.NewReader("n\n"), Terminal: true}
				if _, planErr := planLaunch(req, in); planErr != nil {
					t.Fatal(planErr)
				}
				if got := !req.DenseOffloadPrompt(30804, 41509); got != want {
					t.Errorf("%s, launch %v: asks %v, want %v", from, launch, got, want)
				}
			}
		}
		optionConfigFile(t)
		asks("nothing set", true)
		asks("--yes", false, "--yes")
		asks("-y", false, "-y")
		set := advancedScreen(t)
		set("Answer yes to questions", "on")
		asks("terminal interface", false)
		set("Answer yes to questions", "auto")
		asks("terminal interface, back to auto", true)
		optionConfigFile(t, "LLM_ASSUME_YES=true")
		asks("config file", false)
		asks("--yes=false over config file", true, "--yes=false")
		asks("--yes=auto over config file", true, "--yes=auto")
	})
}
