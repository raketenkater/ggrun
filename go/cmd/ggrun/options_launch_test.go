//go:build linux

package main

import (
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/raketenkater/ggrun/pkg/config"
)

func optionConfigFile(t *testing.T, lines ...string) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "config")
	if err := os.WriteFile(path, []byte(strings.Join(lines, "\n")+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("LLM_CONFIG", path)
}

// serverValue is the value the server uses for a flag: the last one it is given.
func serverValue(argv []string, spellings ...string) string {
	value := ""
	for i := 0; i+1 < len(argv); i++ {
		if slices.Contains(spellings, argv[i]) {
			value = argv[i+1]
		}
	}
	return value
}

// An option reaches the server's command from the command line and the config
// file, and a flag wins over the file, the file over the automatic value. The
// dry run shows it, and the backend is started with it.
func TestOptionReachesTheServerFromEveryPlace(t *testing.T) {
	launchOrderTestEnv(t)
	oneLaunchFakeSMI(t)
	for _, c := range []struct {
		option      string
		file, flag  string // two values that are not the automatic one
		typedAuto   string // what a typed "auto" gives; "" is the automatic value
		passedOn    bool   // ggrun says that it plans without the value
		serverFlags []string
	}{
		{"ubatch-size", "256", "128", "", false, []string{"-ub", "--ubatch-size"}},
		{"flash-attn", "off", "auto", "auto", true, []string{"-fa", "--flash-attn"}},
	} {
		launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: c.option}}, func(t *testing.T) {
			at := slices.IndexFunc(config.Options, func(o config.Option) bool { return o.Name == c.option })
			o := config.Options[at]
			model := amdPlanDense27B()
			port := strconv.Itoa(oneLaunchFreePort(t))
			value := func(launch bool, args ...string) string {
				t.Helper()
				args = append([]string{model.Path, "--port", port}, args...)
				argv, _ := oneLaunchArgv(t, oneLaunchNVIDIA24, model, 600, launch, args)
				return serverValue(argv, c.serverFlags...)
			}
			check := func(from, got, want string) {
				t.Helper()
				if got != want {
					t.Errorf("%s: the server gets %s %q, want %q", from, c.option, got, want)
				}
			}

			optionConfigFile(t)
			auto := value(false)
			if auto == c.file || auto == c.flag {
				t.Fatalf("the automatic value is %q: the case proves nothing", auto)
			}
			for _, flag := range o.Flags {
				check(flag, value(false, flag, c.file), c.file)
			}

			optionConfigFile(t, "LLM_"+o.Key+"="+c.file)
			check("config file", value(false), c.file)
			check("config file, launch", value(true), c.file)
			check("flag over config file", value(false, o.Flags[0], c.flag), c.flag)
			check("flag over config file, launch", value(true, o.Flags[0], c.flag), c.flag)
			if c.typedAuto == "" {
				c.typedAuto = auto
			}
			check("typed auto over config file", value(false, o.Flags[0], config.Auto), c.typedAuto)

			req, in, _ := oneLaunchInputs(t, oneLaunchNVIDIA24, model, 600, []string{model.Path, "--port", port, "--no-such-flag"})
			var notes strings.Builder
			in.Note = func(n planNote) { notes.WriteString(n.Text) }
			plan, _, _, planErr := planDryRun(req, in)
			if planErr != nil {
				t.Fatal(planErr)
			}
			t.Cleanup(plan.discardScratch)
			if line := "the plan is made without it: " + o.Flags[0] + "\n"; strings.Contains(notes.String(), line) != c.passedOn {
				t.Errorf("the line %q is wrong here:\n%s", line, notes.String())
			}
		})
	}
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
		optionConfigFile(t, "LLM_ASSUME_YES=true")
		asks("config file", false)
		asks("--yes=false over config file", true, "--yes=false")
		asks("--yes=auto over config file", true, "--yes=auto")
	})
}
