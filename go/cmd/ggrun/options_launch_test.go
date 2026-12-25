//go:build linux

package main

import (
	"slices"
	"strconv"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"

	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/placement"
	"github.com/raketenkater/ggrun/pkg/tui"
)

// setAdvanced changes a row of the Advanced screen by the keys a user presses.
func setAdvanced(t *testing.T, label, value string) {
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
	{"cache-ram", "1024", "2048", "", oneLaunchNVIDIA24, amdPlanDense27B},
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

// An option reaches the server's command from the command line, the config file
// and the terminal interface, and a flag wins over the file, the file over the
// automatic value. The dry run shows it, and the backend is started with it.
func TestOptionReachesTheServerFromEveryPlace(t *testing.T) {
	launchOrderTestEnv(t)
	oneLaunchFakeSMI(t)
	for _, c := range serverOptions {
		launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: c.option}}, func(t *testing.T) {
			at := slices.IndexFunc(config.Options, func(o config.Option) bool { return o.Name == c.option })
			o := config.Options[at]
			model := c.model()
			port := strconv.Itoa(oneLaunchFreePort(t))
			value := func(launch bool, args ...string) string {
				t.Helper()
				args = append([]string{model.Path, "--port", port}, args...)
				argv, _ := oneLaunchArgv(t, c.host, model, 600, launch, args)
				if o.Kind == config.Switch {
					return serverSwitch(t, argv, o)
				}
				return serverValue(t, argv, o.Flags...)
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
			screen := tuiLaunchArgs(&tui.LaunchRequest{ModelPath: model.Path, CtxFlag: "fit", KVPlacement: "auto", SupportExpert: "auto"}, nil)[1:]

			optionConfigFile(t)
			auto := value(false)
			if auto == c.file || c.flag == c.file {
				t.Fatalf("the automatic value is %q: the case proves nothing", auto)
			}
			for _, flag := range o.Flags {
				check(flag, value(false, typed(flag, c.file)...), c.file)
			}
			for _, flag := range o.NoValue {
				check(flag, value(false, flag), "off")
			}
			over := typed(o.Flags[0], c.flag)
			if o.Kind == config.Switch && len(o.NoValue) == 0 && c.flag == "off" || c.option == "mmap" {
				c.flag = "" // the server gets no word for it
			}
			setAdvanced(t, o.Label, c.file)
			check("terminal interface", value(false, screen...), c.file)
			setAdvanced(t, o.Label, config.Auto)
			check("terminal interface, back to auto", value(false, screen...), auto)

			optionConfigFile(t, "LLM_"+o.Key+"="+c.file)
			check("config file", value(false), c.file)
			check("config file, launch", value(true), c.file)
			check("flag over config file", value(false, over...), c.flag)
			check("flag over config file, launch", value(true, over...), c.flag)
			if c.typedAuto == "" {
				c.typedAuto = auto
			}
			check("typed auto over config file", value(false, typed(o.Flags[0], config.Auto)...), c.typedAuto)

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
		}{
			{"", "", "on", "q8_0", ""},
			{"", "--flash-attn off", "off", "f16", ""},
			{"FLASH_ATTN=off", "", "off", "f16", ""},
			{"FLASH_ATTN=off", "--kv-quality bf16", "off", "bf16", ""},
			{"FLASH_ATTN=off", "--kv-quality mid", "on", "q8_0", "FLASH_ATTN=off gives way to --kv-quality mid"},
			{"FLASH_ATTN=off", "--split-mode tensor", "on", "q8_0", "FLASH_ATTN=off gives way to --split-mode tensor"},
			{"KV_QUALITY=low", "-fa off", "off", "f16", "KV_QUALITY=low gives way to -fa off"},
			{"KV_QUALITY=low\nFLASH_ATTN=off", "", "off", "f16", "KV_QUALITY=low gives way to FLASH_ATTN=off"},
		} {
			optionConfigFile(t, c.file)
			configNotes.Clear()
			for _, launch := range []bool{false, true} {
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
		args := []string{model.Path, "--port", strconv.Itoa(oneLaunchFreePort(t)), "-b", "512"}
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
		setAdvanced(t, "Answer yes to questions", "on")
		asks("terminal interface", false)
		setAdvanced(t, "Answer yes to questions", "auto")
		asks("terminal interface, back to auto", true)
		optionConfigFile(t, "LLM_ASSUME_YES=true")
		asks("config file", false)
		asks("--yes=false over config file", true, "--yes=false")
		asks("--yes=auto over config file", true, "--yes=auto")
	})
}
