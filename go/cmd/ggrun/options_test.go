package main

import (
	"encoding/json"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
	"github.com/raketenkater/ggrun/pkg/tui"
)

// optionConfigFile points the config at a file with these lines.
func optionConfigFile(t *testing.T, lines ...string) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "config")
	if err := os.WriteFile(path, []byte(strings.Join(lines, "\n")+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("LLM_CONFIG", path)
}

// A value ggrun chooses needs a flag, a config key and a row in the terminal
// interface. What has no key, or is offered nowhere, says why in config.Options.
func TestEveryOptionIsInEveryPlace(t *testing.T) {
	names, flags := map[string]bool{}, map[string]string{}
	for _, o := range config.Options {
		if names[o.Name] {
			t.Errorf("%s is listed twice", o.Name)
		}
		names[o.Name] = true
		for _, f := range slices.Concat(o.Flags, o.NoValue) {
			if other := flags[f]; other != "" {
				t.Errorf("%s belongs to %s and %s", f, other, o.Name)
			}
			flags[f] = o.Name
		}
		var missing []string
		if len(o.Flags) == 0 {
			missing = append(missing, "flag")
		}
		if (o.Key == "") != (o.NoKey != "") {
			missing = append(missing, "key or, without one, the reason in NoKey")
		}
		if o.Screen == config.NoScreen {
			missing = append(missing, "row")
		}
		if len(missing) > 0 && o.Exception == "" {
			t.Errorf("%s has no %s", o.Name, strings.Join(missing, ", no "))
		}
		if o.Exception == "" && (o.Group == "" || o.Label == "" || o.Help == "" || o.Automatic == "") {
			t.Errorf("%s has no group, label, help or automatic value to show", o.Name)
		}
	}
}

// serverFlagsWithoutOption are the flags ggrun writes into the server's command
// on its own that are no option, each with the reason.
var serverFlagsWithoutOption = map[string]string{
	"-m":                       "the model itself",
	"--alias":                  "the model name Claude Code asks for",
	"--jinja":                  "tool calls fail without it",
	"--chat-template-file":     "how the option chat-template takes effect",
	"--spec-type":              "how the option spec takes effect",
	"--cpu-range-batch":        "follows the option cpu-range",
	"--cpu-strict":             "follows the option cpu-range",
	"--cpu-strict-batch":       "follows the option cpu-range",
	"--fit":                    "ggrun's plan replaces the server's own fitting",
	"--metrics":                "ggrun reads its measurements there",
	"--timeout":                "a long prompt must not end in the server's timeout",
	"--reasoning":              "off in benchmarks only",
	"--top-k":                  "sampling of Claude Code mode; a typed value wins",
	"--top-p":                  "sampling of Claude Code mode; a typed value wins",
	"--min-p":                  "sampling of Claude Code mode; a typed value wins",
	"--presence-penalty":       "how the option claude-penalties takes effect",
	"--repeat-penalty":         "how the option claude-penalties takes effect",
	"--run-time-repack":        "ik_llama speed switch with one right value",
	"-khad":                    "ik_llama speed switch with one right value",
	"--defrag-thold":           "ik_llama speed switch with one right value",
	"-muge":                    "ik_llama speed switch with one right value",
	"-ger":                     "ik_llama speed switch with one right value",
	"-mqkv":                    "ik_llama speed switch with one right value",
	"--ctx-size-draft":         "follows the context of the main model",
	"--cache-type-k-draft":     "follows the draft method",
	"--cache-type-v-draft":     "follows the draft method",
	"--threads-draft":          "follows the option threads",
	"--spec-draft-n-min":       "follows the draft method",
	"--spec-draft-p-split":     "follows the draft method",
	"--p-split":                "follows the draft method",
	"--spec-autotune":          "follows the draft method",
	"--multi-token-prediction": "how the option spec takes effect",
}

// Every flag ggrun writes into the server's command stands for a value it
// chose: it belongs to an option or has a reason above. The flags come from the
// functions that write the plan's part of the command and from the recorded
// plans, which also hold what a launch adds to it.
func TestGeneratedServerFlagsAreOptions(t *testing.T) {
	seen := map[string]bool{}
	add := func(s string) {
		if len(s) > 1 && s[0] == '-' && strings.Trim(s, "-") != "" && !strings.ContainsAny(s[:2], "0123456789") && !strings.ContainsAny(s, " =%") {
			seen[s] = true
		}
	}
	for file, writers := range map[string][]string{"placement.go": {"Args", "SplitArgs"}, "draft.go": {"DraftFlags"}} {
		f, err := parser.ParseFile(token.NewFileSet(), filepath.Join("..", "..", "pkg", "placement", file), nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		for _, d := range f.Decls {
			fn, ok := d.(*ast.FuncDecl)
			if !ok || !slices.Contains(writers, fn.Name.Name) {
				continue
			}
			writers = slices.DeleteFunc(writers, func(w string) bool { return w == fn.Name.Name })
			ast.Inspect(fn, func(n ast.Node) bool {
				if e, ok := n.(ast.Expr); ok {
					add(stringLiteral(e))
				}
				return true
			})
		}
		if len(writers) > 0 {
			t.Errorf("%s has no %v any more: this test must read what writes the server's flags", file, writers)
		}
	}
	plans, err := filepath.Glob(filepath.Join("testdata", "*plans*golden*.json"))
	if err != nil || len(plans) == 0 {
		t.Fatalf("no recorded plans: %v", err)
	}
	var walk func(v any)
	walk = func(v any) {
		switch v := v.(type) {
		case map[string]any:
			for k, x := range v {
				if argv, ok := x.([]any); ok && strings.EqualFold(strings.ReplaceAll(k, "_", ""), "ServerArgv") {
					for _, arg := range argv {
						s, _ := arg.(string)
						add(s)
					}
				}
				walk(x)
			}
		case []any:
			for _, x := range v {
				walk(x)
			}
		}
	}
	for _, path := range plans {
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		var plan any
		if err := json.Unmarshal(data, &plan); err != nil {
			t.Fatalf("%s: %v", path, err)
		}
		walk(plan)
	}
	if !seen["--tensor-split"] || !seen["--cache-reuse"] {
		t.Fatalf("the flags of the plan or of the launch were not found: %v", seen)
	}
	for flag := range seen {
		_, option := config.OptionByFlag(flag)
		_, reason := serverFlagsWithoutOption[flag]
		if strings.HasPrefix(flag, "--spec-ngram-") {
			reason = true // the parameters of the n-gram draft methods
		}
		if option == reason {
			t.Errorf("ggrun writes %s into the server's command: option %v, reason not to be one %v; want one of the two", flag, option, reason)
		}
	}
	for flag := range serverFlagsWithoutOption {
		if !seen[flag] {
			t.Errorf("ggrun no longer writes %s: take it off the list", flag)
		}
	}
}

// A typed "auto" is the same as not typing the flag, for every option whose
// flag does not know the word itself.
func TestEveryFlagAcceptsAuto(t *testing.T) {
	isolateConfig(t)
	plain, err := requestWithoutArgs(t, []string{"m.gguf"})
	if err != nil {
		t.Fatal(err)
	}
	for _, o := range config.Options {
		for _, flag := range o.Flags {
			if slices.Contains(o.Values, config.Auto) {
				continue
			}
			for _, args := range [][]string{{flag, config.Auto, "m.gguf"}, {flag + "=" + config.Auto, "m.gguf"}} {
				if o.Kind == config.Switch && len(args) == 3 {
					continue // a switch takes no separate value
				}
				if got, err := requestWithoutArgs(t, args); err != nil || !reflect.DeepEqual(got, plain) {
					t.Errorf("%v is not the plain launch (%v)", args, err)
				}
			}
		}
	}
}

// --flag value and --flag=value mean the same for every option, also for the
// ones the server reads: it knows only the first form.
func TestEveryOptionHasTheSameMeaningInBothForms(t *testing.T) {
	isolateConfig(t)
	same := func(equals string, space ...string) {
		t.Helper()
		want, err := requestWithoutArgs(t, append(space, "m.gguf"))
		if err != nil {
			t.Errorf("%v: %v", space, err)
			return
		}
		if got, err := requestWithoutArgs(t, []string{equals, "m.gguf"}); err != nil || !reflect.DeepEqual(got, want) {
			t.Errorf("%s and %v differ (%v):\n%v\n%v", equals, space, err, got["ExtraArgs"], want["ExtraArgs"])
		}
	}
	for _, o := range config.Options {
		if o.Route != config.PassedOn {
			continue // TestEveryLaunchFlagHasTheSameMeaningInBothForms
		}
		for _, flag := range slices.Concat(o.Flags, o.NoValue) {
			if o.Kind == config.Switch {
				same(flag+"=true", flag)
				same(flag+"=off", o.Opposite(flag)...)
			} else {
				same(flag+"=1,2", flag, "1,2")
			}
		}
	}
	same("--no-op-offload=false", "--op-offload")
	same("--op-offload=false", "--no-op-offload")
	same("--mlock=false")
	same("--no-such-flag=1", "--no-such-flag=1") // the server refuses it, not ggrun
}

// `ggrun --calibrate off model.gguf` took "off" for the model.
func TestFirstPositionalKnowsEveryFlag(t *testing.T) {
	check := func(flag string, value bool) {
		args := []string{flag, "model.gguf"}
		if value {
			args = []string{flag, "value", "model.gguf"}
		}
		if got := firstPositional(args); got != "model.gguf" {
			t.Errorf("%v: the model is %q", args, got)
		}
	}
	for flag, spec := range launchFlags {
		check(flag, spec.value)
	}
	for flag, value := range remoteClaudeFlags {
		check(flag, value)
	}
	for _, o := range config.Options {
		for _, flag := range o.Flags {
			check(flag, o.Kind != config.Switch)
		}
		for _, flag := range o.NoValue {
			check(flag, false)
		}
	}
}

// The daemon says which saved options it does not use.
func TestDaemonNamesTheOptionsItLeavesOut(t *testing.T) {
	isolateConfig(t)
	cfg := config.Defaults()
	if got := unusedByDaemon(cfg); len(got) != 0 {
		t.Errorf("nothing is set, but %v is named", got)
	}
	for key, value := range map[string]string{"UBATCH_SIZE": "256", "FLASH_ATTN": "off", "PARALLEL": "4", "KV_QUALITY": "high", "MODEL_DIR": "/models"} {
		if err := cfg.SetOption(key, value, "file"); err != nil {
			t.Fatal(err)
		}
	}
	if got := unusedByDaemon(cfg); !slices.Equal(got, []string{"PARALLEL", "FLASH_ATTN", "UBATCH_SIZE"}) {
		t.Errorf("named %v", got)
	}
	for _, key := range daemonKeys {
		if !slices.Contains(config.DefaultKeys, key) {
			t.Errorf("the daemon uses %s, which is no key", key)
		}
	}
	optionConfigFile(t, "CPU_ONLY=on") // a promise to leave the cards alone
	if _, err := computeServerArgs("m.gguf", 8081); err == nil || !strings.Contains(err.Error(), "does not support CPU_ONLY") {
		t.Errorf("the daemon with CPU_ONLY: %v", err)
	}
}

// The options of Claude Code mode count only there: the parser refuses their
// flags elsewhere, and a saved one must not stop a plain launch.
func TestSavedClaudeOptionsLeavePlainLaunchesAlone(t *testing.T) {
	isolateConfig(t)
	for file, set := range map[string]func(*launchRequest) bool{
		"CLAUDE_REVIEWER=off":              func(r *launchRequest) bool { return r.ClaudeReviewerDisabled },
		"CLAUDE_PROFILE=agent-interactive": func(r *launchRequest) bool { return r.ClaudeProfile == claudeProfileInteractive },
		"CLAUDE_MAX_ACTIVE=2":              func(r *launchRequest) bool { return r.ClaudeMaxActiveSet && r.ClaudeMaxActive == 2 },
	} {
		optionConfigFile(t, file)
		for args, want := range map[string]bool{
			"m.gguf": false, "m.gguf --claude-code=false": false, "m.gguf -- --claude-code": false,
			"m.gguf --claude-code": true, "m.gguf --claude-code=on": true, "m.gguf --claude-resume latest": true, "m.gguf --claude-resume=latest": true,
		} {
			req, err := parseLaunchArgs(strings.Fields(args))
			if err != nil {
				t.Errorf("%s, %s: %v", file, args, err)
			} else if set(req) != want {
				t.Errorf("%s, %s: used %v, want %v", file, args, !want, want)
			}
		}
	}
}

// A flag can set a config value for one launch, so a command that parses launch
// arguments reads the request's config and does not load the saved one again.
func TestParsedCommandsUseTheRequestsConfig(t *testing.T) {
	files, err := filepath.Glob("*.go")
	if err != nil {
		t.Fatal(err)
	}
	commands := 0
	for _, path := range files {
		if strings.HasSuffix(path, "_test.go") {
			continue
		}
		file, err := parser.ParseFile(token.NewFileSet(), path, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		for _, d := range file.Decls {
			fn, ok := d.(*ast.FuncDecl)
			if !ok || fn.Body == nil {
				continue
			}
			calls := map[string]bool{}
			ast.Inspect(fn.Body, func(n ast.Node) bool {
				if call, ok := n.(*ast.CallExpr); ok {
					switch f := call.Fun.(type) {
					case *ast.Ident:
						calls[f.Name] = true
					case *ast.SelectorExpr:
						if pkg, ok := f.X.(*ast.Ident); ok {
							calls[pkg.Name+"."+f.Sel.Name] = true
						}
					}
				}
				return true
			})
			if !calls["parseLaunchArgs"] {
				continue
			}
			commands++
			if calls["loadConfigOrExit"] || calls["config.Load"] {
				t.Errorf("%s parses launch arguments and then loads the config again: a flag that sets a config value is lost", fn.Name.Name)
			}
		}
	}
	if commands < 5 {
		t.Errorf("only %d commands parse launch arguments: the check does not see them", commands)
	}
}

// A server flag the user sets stands in ggrun's command once, with the user's
// value, and in ggrun's spelling where ggrun writes the flag itself.
func TestUserFlagsReplaceOwn(t *testing.T) {
	const own = "srv -m m.gguf --flash-attn on --threads-batch 8 --cpu-range 0-7 --cpu-range-batch 0-7 --kv-offload -mg 0 " +
		"--override-kv a=int:1 --timeout 3600 -ot A=CUDA0,exps=CPU --n-cpu-moe 40"
	for _, c := range []struct{ user, old, want string }{ // want stands where old stood, at the end if there is no old
		{"", "", ""},
		{"-fa off", "--flash-attn on", "--flash-attn off"},
		{"--flash-attn off -fa auto", "--flash-attn on", "--flash-attn auto"},
		{"-tb 4", "--threads-batch 8", "--threads-batch 4"},
		{"-Cr 0-3", "--cpu-range 0-7 --cpu-range-batch 0-7", "--cpu-range 0-3 --cpu-range-batch 0-3"},
		{"--cpu-range 0-3 --cpu-range-batch 4-7", "--cpu-range 0-7 --cpu-range-batch 0-7", "--cpu-range 0-3 --cpu-range-batch 4-7"},
		{"-kvo", "", ""},
		{"-nkvo", "--kv-offload", "--no-kv-offload"},
		{"-mg -1", "-mg 0", "-mg -1"},
		{"--timeout 60", "--timeout 3600", "--timeout 60"},
		{"--override-kv b=int:2 --override-kv c=int:3", "", "--override-kv b=int:2 --override-kv c=int:3"},
		{"--some-switch --lora x --lora y", "", "--some-switch --lora x --lora y"},
		{"--cache-reuse 1 --no-warmup --cache-reuse 2", "", "--cache-reuse 2 --no-warmup"},
		// Rules of the user come first; ggrun's place the rest.
		{"-ot B=CPU --override-tensor C=CUDA1", "-ot A=CUDA0,exps=CPU", "-ot B=CPU,C=CUDA1,A=CUDA0,exps=CPU"},
		// A number of layers is another way to place the experts.
		{"-ncmoe 5", "-ot A=CUDA0,exps=CPU --n-cpu-moe 40", "-ncmoe 5"},
		{"--cpu-moe", "-ot A=CUDA0,exps=CPU --n-cpu-moe 40", "--cpu-moe"},
		{"--n-cpu-moe 5 -ot B=CPU", "-ot A=CUDA0,exps=CPU --n-cpu-moe 40", "--n-cpu-moe 5 -ot B=CPU"},
	} {
		want := own + " " + c.want
		if c.old != "" {
			want = strings.Replace(own, c.old, c.want, 1)
		}
		got := withUserFlags(strings.Fields(own), strings.Fields(c.user))
		if !slices.Equal(got, strings.Fields(want)) {
			t.Errorf("%s:\n got %v\nwant %v", c.user, got, strings.Fields(want))
		}
	}
	got := withUserFlags(strings.Fields("srv --n-cpu-moe 40"), strings.Fields("-ot B=CPU --cpu-range"))
	if want := strings.Fields("srv -ot B=CPU --n-cpu-moe 40 --cpu-range"); !slices.Equal(got, want) {
		t.Errorf("no rules of ggrun's: got %v, want %v", got, want)
	}

	for cpus, want := range map[string]string{"": "14 14", "0-3": "4 4", "-1": "2 2", "4-": "14 14", "0-27": "14 14", "x": "14 14"} {
		got := fitThreads(strings.Fields("srv --threads 14 --threads-batch 14"), cpus)
		if strings.Join([]string{got[2], got[4]}, " ") != want {
			t.Errorf("--cpu-range %q: got %v, want %s threads", cpus, got, want)
		}
	}
}

// The server's options of the config file reach each backend in its own words.
// What a backend or a model cannot do is left out with a line; a typed flag
// stays, and the server refuses what it does not know.
func TestSavedServerOptionsFitTheBackend(t *testing.T) {
	isolateConfig(t)
	ik := &backendInfo{IsIK: true, Help: goldenPlanIKHelp + "--context-shift (auto|on|off|0|1) set context-shift (default: on)\n"}
	mainline := &backendInfo{Help: goldenPlanMainlineHelp}
	const saved = "OP_OFFLOAD=off CONTEXT_SHIFT=on CHECKPOINT_MIN_STEP=300 CACHE_REUSE=64 VERBOSITY=3"
	const all = "--no-op-offload --context-shift --checkpoint-min-step 300 --cache-reuse 64 --verbosity 3"
	recurrent := &placement.ModelProfile{RecurrentState: 1}
	table := &placement.ModelProfile{SparseLookupBytes: 1 << 30, SparseLookupKind: "engram"}
	for _, c := range []struct {
		be           *backendInfo
		model        *placement.ModelProfile
		saved, typed string
		want, lazy   string
		leftOut      []string
	}{
		{mainline, nil, saved, "", all, "", nil},
		{&backendInfo{}, nil, saved, "", all, "", nil}, // no help text to judge by
		{ik, nil, saved, "", "--context-shift on --ctx-checkpoints-interval 300", "", []string{"OP_OFFLOAD", "CACHE_REUSE", "VERBOSITY"}},
		{ik, nil, "FLASH_ATTN=off CONTEXT_SHIFT=off", "", "--flash-attn off --no-context-shift", "", nil},
		{ik, nil, saved, "--op-offload -cms 5 -lv 1", "--context-shift on --op-offload -cms 5 -lv 1", "", []string{"CACHE_REUSE"}},
		{mainline, recurrent, "CONTEXT_SHIFT=on", "", "", "", []string{"CONTEXT_SHIFT"}},
		{mainline, recurrent, "CONTEXT_SHIFT=off", "", "--no-context-shift", "", nil},
		{mainline, recurrent, "CONTEXT_SHIFT=off", "--context-shift", "--context-shift", "", nil},
		{mainline, table, "LAZY_MODE=on", "", "", "", []string{"LAZY_MODE"}},
		{mainline, table, "LAZY_MODE=off", "", "", "off", nil},
		{mainline, table, "LAZY_MODE=off", "--lazy-mode on", "", "on", nil},
		{mainline, nil, "LAZY_MODE=on", "", "", "on", nil},
		{mainline, nil, "MLOCK=on", "", "--mlock", "", nil}, // it has only --load-mode; the start translates
		{ik, nil, "MLOCK=on", "", "--mlock", "", nil},
		{mainline, nil, "VERBOSITY=5", "--claude-code --headless", "", "", []string{"VERBOSITY"}},
		{mainline, nil, "VERBOSITY=4", "--claude-code --headless", "--verbosity 4", "", nil},
	} {
		optionConfigFile(t, strings.Fields(c.saved)...)
		// named are the keys left out since the last call.
		named := func() (keys []string) {
			configNotes.Range(func(note, _ any) bool {
				if key, _, leftOut := strings.Cut(note.(string), " is left out: "); leftOut {
					keys = append(keys, key)
				}
				return true
			})
			configNotes.Clear()
			return keys
		}
		named()
		req, err := parseLaunchArgs(append([]string{"m.gguf"}, strings.Fields(c.typed)...))
		if err != nil {
			t.Fatal(err)
		}
		leftOut := named()
		fitSavedFlags(req, nil, ik) // a launch can change its backend
		fitSavedFlags(req, nil, mainline)
		named()
		fitSavedFlags(req, c.model, c.be)
		if got := strings.Join(req.ExtraArgs, " "); got != c.want || req.SparseLookupLazy != c.lazy {
			t.Errorf("%s, typed %q: the server gets %q, lookup table %q; want %q, %q", c.saved, c.typed, got, req.SparseLookupLazy, c.want, c.lazy)
		}
		leftOut = append(leftOut, named()...)
		slices.Sort(leftOut)
		slices.Sort(c.leftOut)
		if !slices.Equal(leftOut, c.leftOut) {
			t.Errorf("%s, typed %q: named as left out %v, want %v", c.saved, c.typed, leftOut, c.leftOut)
		}
	}
}

// The page of a launch fills in the saved number of requests. It gives the same
// launch as the command: a Claude profile for one agent wins over that number.
func TestPageLeavesSavedRequestsToTheConfig(t *testing.T) {
	isolateConfig(t)
	for _, c := range []struct {
		file, profile string
		onPage, want  int
		typed         bool
	}{
		{"PARALLEL=4", "", 4, 4, false},
		{"PARALLEL=4", "agent-interactive", 4, 1, false},
		{"PARALLEL=4", "agent-interactive", 3, 3, true},
		{"PARALLEL=1", "", 1, 2, true}, // everybody's file says 1: the one on the page is typed
	} {
		optionConfigFile(t, c.file)
		cfg, err := config.Load()
		if err != nil {
			t.Fatal(err)
		}
		req, err := parseLaunchArgs(tuiLaunchArgs(&tui.LaunchRequest{ModelPath: "m.gguf", ClaudeCode: true, ClaudeProfile: c.profile, Parallel: c.onPage, ParallelSet: true}, cfg))
		if err != nil {
			t.Fatal(err)
		}
		if got := requestWorkloadConcurrency(req); got != c.want || req.ParallelSet != c.typed {
			t.Errorf("%s, profile %q, %d on the page: %d at once, typed %v; want %d, %v", c.file, c.profile, c.onPage, got, req.ParallelSet, c.want, c.typed)
		}
	}
}

// A launch that ran out of memory lowers its plan. Beside a typed placement that
// plan stays out of the store the next launches start from.
func TestPlanBesideATypedPlacementIsNotKept(t *testing.T) {
	isolateConfig(t)
	for _, typed := range []string{"", "--cache-reuse 64", "--tensor-split 3,1", "-ot exps=CPU", "--n-cpu-moe 4", "-ngl 20"} {
		req, err := parseLaunchArgs(append([]string{"m.gguf"}, strings.Fields(typed)...))
		if err != nil {
			t.Fatal(err)
		}
		path := filepath.Join(t.TempDir(), "m.place")
		if err := keepPlacement(req, &placement.Strategy{Type: placement.MoEOffload, ContextSize: 4096, PlacementCachePath: path}); err != nil {
			t.Fatal(err)
		}
		_, err = os.Stat(path)
		if kept := err == nil; kept != !userPlacedLayers(req) || kept != (typed == "" || typed == "--cache-reuse 64") {
			t.Errorf("%q: kept %v", typed, kept)
		}
	}
}

// A typed --port is refused when it is taken, unless --port-auto is typed too.
func TestTypedPortAutoLetsATypedPortMove(t *testing.T) {
	isolateConfig(t)
	for _, c := range []struct {
		file, args  string
		typed, stay bool
	}{
		{"", "", false, false},
		{"", "--port 9000", true, false},
		{"", "--port 9000 --port-auto", false, false},
		{"", "--port-auto=auto --port 9000", true, false},
		{"PORT_AUTO=true", "--port 9000", true, false},
		{"PORT_AUTO=false", "", false, true},
		{"PORT_AUTO=false", "--port-auto", false, false},
		{"", "--no-port-auto", false, true},
	} {
		optionConfigFile(t, c.file)
		req, err := parseLaunchArgs(append([]string{"m.gguf"}, strings.Fields(c.args)...))
		if err != nil {
			t.Fatal(err)
		}
		if req.portTyped != c.typed || req.portFixed != c.stay {
			t.Errorf("%q %q: typed %v, fixed %v, want %v, %v", c.file, c.args, req.portTyped, req.portFixed, c.typed, c.stay)
		}
	}
}

// The planner and its layout come from the command line, the config file or the
// environment; a layout typed for a launch wins over a saved general planner.
func TestPlannerFromEveryPlace(t *testing.T) {
	isolateConfig(t)
	environment := func(set string) {
		t.Helper()
		key, value, _ := strings.Cut(set, "=")
		for _, name := range []string{"PLANNER", "PLANNER_LAYOUT"} {
			t.Setenv("GGRUN_"+name, map[string]string{key: value}[name])
		}
	}
	for _, c := range []struct {
		file, env, args string
		want            string // "" is the general planner
	}{
		{"", "", "", ":0"},
		{"PLANNER=general", "", "", ""},
		{"PLANNER=general", "", "--planner subset", ":0"},
		{"PLANNER=general", "", "--planner auto", ":0"},
		{"PLANNER=general", "", "--planner-layout layer:3", "layer:3"},
		{"PLANNER_LAYOUT=layer:3", "", "", "layer:3"},
		{"PLANNER_LAYOUT=layer:3", "", "--planner-layout=layer:4", "layer:4"},
		{"PLANNER_LAYOUT=layer:3", "", "--planner general", ""},
		{"PLANNER_LAYOUT=layer:3", "PLANNER_LAYOUT=layer:5", "", "layer:5"},
		{"PLANNER_LAYOUT=layer:3", "PLANNER=general", "", ""},
		{"", "PLANNER_LAYOUT=layer:5", "--planner-layout auto", ":0"},
		{"", "PLANNER_LAYOUT=layer:5", "--planner general", ""},
		{"", "PLANNER=general", "", ""},
		{"", "PLANNER=general", "--planner auto", ":0"},
		{"", "PLANNER=general", "--planner-layout layer:3", "layer:3"},
		{"", "PLANNER=fast", "--planner subset", ":0"},
		{"", "PLANNER=fast", "--planner auto", ":0"},
	} {
		optionConfigFile(t, c.file)
		environment(c.env)
		req, err := parseLaunchArgs(append([]string{"m.gguf"}, strings.Fields(c.args)...))
		if err != nil {
			t.Fatal(err)
		}
		got := ""
		if st := req.cardSubset; st != nil {
			got = fmt.Sprintf("%s:%d", st.mode, st.cards)
		}
		if got != c.want {
			t.Errorf("%q, environment %q, %q: planner %q, want %q", c.file, c.env, c.args, got, c.want)
		}
	}
	optionConfigFile(t)
	for _, c := range [][3]string{ // refused, naming what the user wrote
		{"", "--planner-layout layer:many", `--planner-layout (or PLANNER_LAYOUT, GGRUN_PLANNER_LAYOUT): "layer:many" is not a layout`},
		{"PLANNER=fast", "", `GGRUN_PLANNER) "fast": use general, or subset`},
		{"", "--planner fast", "--planner: must be one of auto, subset, general"},
		{"", "--gpus 0 --reserved-gpus pci:0000:01:00.0", "--reserved-gpus chooses cards for a launch without --gpus"},
	} {
		environment(c[0])
		if _, err := parseLaunchArgs(append([]string{"m.gguf"}, strings.Fields(c[1])...)); err == nil || !strings.Contains(err.Error(), c[2]) {
			t.Errorf("%q: %v, want %s", c[:2], err, c[2])
		}
	}
}

// Commands that size a model see the hardware of a launch: without a GPU when
// that is saved, with the typed cards otherwise.
func TestSavedCPUOnlyReachesTheSizingCommands(t *testing.T) {
	cfg := config.Defaults()
	if err := cfg.SetOption("CPU_ONLY", "on", "config"); err != nil {
		t.Fatal(err)
	}
	caps := &detect.Capabilities{GPUs: []detect.GPU{{Index: 0, VRAMTotalMB: 24564}}}
	for gpus, want := range map[string]int{"": 0, "0": 1} {
		said := captureStderrForPureEnv(t)
		view, err := freeGPUsView("recommend", cfg, gpus, false, caps, detect.CardReaders{})
		if err != nil || len(view.GPUs) != want || len(caps.GPUs) != 1 {
			t.Errorf("--gpus %q: %v, %v, want %d card(s)", gpus, view, err, want)
		}
		if out := said(); strings.Contains(out, "[recommend] a launch without --gpus uses no GPU (CPU_ONLY)\n") != (want == 0) {
			t.Errorf("--gpus %q: said %q", gpus, out)
		}
	}
}

// A prompt cache of 0 is a choice and not the automatic size: the plan has none,
// and what was measured with one does not count.
func TestNoPromptCacheIsAChoice(t *testing.T) {
	isolateConfig(t)
	identity := map[string]bool{}
	for _, c := range []struct {
		file, typed string
		size        int
		chosen      bool
	}{{"", "", 0, false}, {"", "--cache-ram 0", 0, true}, {"CACHE_RAM=0", "", 0, true}, {"CACHE_RAM=0", "-cram 512", 512, true}} {
		optionConfigFile(t, c.file)
		req, err := parseLaunchArgs(append([]string{"m.gguf"}, strings.Fields(c.typed)...))
		if err != nil {
			t.Fatal(err)
		}
		if opts := placementOptionsFromRequest(req, &placement.ModelProfile{Name: "m"}, &backendInfo{Tag: "llama"}, t.TempDir()); opts.CacheRAMMB != c.size || opts.CacheRAMSet != c.chosen {
			t.Errorf("%q, %q: %d MiB, chosen %v; want %d, %v", c.file, c.typed, opts.CacheRAMMB, opts.CacheRAMSet, c.size, c.chosen)
		}
		identity[requestedLaunchPolicyIdentity(req, nil)] = true
	}
	if len(identity) != 3 {
		t.Errorf("%d different launches, want 3: automatic, none and 512 MiB", len(identity))
	}
}

// The smallest automatic context reaches the plan, typed and saved. The identity
// of measurements and the key of a saved plan contain it, so what was saved with
// one minimum is not used again with another.
func TestSmallestAutomaticContextReachesThePlan(t *testing.T) {
	isolateConfig(t)
	model, be, caps := fitTestModel(262144, 6000), fitTestBackend(), fitTestCaps(24000)
	identities, savedPlans := map[string]bool{}, map[string]bool{}
	for _, c := range []struct {
		file, typed string
		want        int
	}{
		{"", "", 0}, {"", "--ctx-min 40000", 40000}, {"", "--ctx-min=130000", 130000}, {"CTX_MIN=130000", "", 130000},
	} {
		optionConfigFile(t, c.file)
		req, err := parseLaunchArgs(append([]string{"m.gguf"}, strings.Fields(c.typed)...))
		if err != nil {
			t.Fatal(err)
		}
		if opts := placementOptionsFromRequest(req, model, be, t.TempDir()); opts.ContextMinimum != c.want {
			t.Errorf("%q, %q: the plan gets %d, want %d", c.file, c.typed, opts.ContextMinimum, c.want)
		}
		identities[requestedLaunchPolicyIdentity(req, nil)] = true
		savedPlans[verifiedConfigScopeKey(req, model, be, caps)] = true
	}
	if len(identities) != 3 || len(savedPlans) != 3 {
		t.Errorf("%d identities and %d keys of saved plans, want 3 for 3 different minimums", len(identities), len(savedPlans))
	}
}

// A launch names the settings that decide something in it, and no typed ones.
func TestLaunchNamesTheSavedSettings(t *testing.T) {
	isolateConfig(t)
	optionConfigFile(t, "UBATCH_SIZE=1024", "LAZY_MODE=off", "THREADS=auto", "PORT=8081", "MODEL_DIR=/models", "CLAUDE_PENALTIES=late", "SEARCH_BACKEND=ddg")
	t.Setenv("GGRUN_CACHE_REUSE", "64")
	for typed, want := range map[string]string{
		"":                              "[config] set by you: UBATCH_SIZE, LAZY_MODE, CACHE_REUSE (ggrun config shows the values)\n",
		"--ubatch-size 512":             "[config] set by you: LAZY_MODE, CACHE_REUSE (ggrun config shows the values)\n",
		"-b 512 --lazy-mode auto":       "[config] UBATCH_SIZE=1024 gives way to -b 512\n[config] set by you: CACHE_REUSE (ggrun config shows the values)\n",
		"-ub 1 -lzm on --cache-reuse 1": "",
		"-ub 1 -lzm on --claude-code":   "[config] set by you: CACHE_REUSE, CLAUDE_PENALTIES, SEARCH_BACKEND (ggrun config shows the values)\n",
	} {
		configNotes.Clear()
		said := captureStderrForPureEnv(t)
		_, err := parseLaunchArgs(append([]string{"m.gguf"}, strings.Fields(typed)...))
		if out := said(); err != nil || out != want {
			t.Errorf("%q: %v, said\n%swant\n%s", typed, err, out, want)
		}
	}
	configNotes.Clear()
}

// The command line saves a setting too. It never prints a value, and its help
// names every key that does something.
func TestConfigSetSavesOneSetting(t *testing.T) {
	optionConfigFile(t, "# my notes")
	done := captureStdout(t)
	cmdConfig([]string{"set", "HOST", "10.1.2.3"})
	out := done()
	data, err := os.ReadFile(config.Path())
	if out != "Saved.\n" || err != nil || string(data) != "# my notes\nLLM_HOST=\"10.1.2.3\"\n" {
		t.Errorf("printed %q, the file is now (%v)\n%s", out, err, data)
	}
	help := optionsHelp(true)
	for _, o := range config.Options {
		if useless := strings.HasPrefix(o.Help, "has no effect"); o.Key != "" && strings.Contains(help, "\n  "+o.Key+" ") == useless {
			t.Errorf("the help of config set is wrong about %s", o.Key)
		}
	}
}

// Without a value nothing is saved: an empty one takes the setting back.
func TestConfigSetNeedsAValue(t *testing.T) {
	if os.Getenv("CONFIG_SET_HELPER") != "" {
		cmdConfig([]string{"set", "HOST"})
		return
	}
	optionConfigFile(t, "LLM_HOST=10.1.2.3")
	cmd := exec.Command(os.Args[0], "-test.run=^TestConfigSetNeedsAValue$")
	cmd.Env = append(os.Environ(), "CONFIG_SET_HELPER=1")
	out, err := cmd.CombinedOutput()
	data, readErr := os.ReadFile(config.Path())
	if cmd.ProcessState.ExitCode() != 2 || !strings.HasPrefix(string(out), "Usage: ggrun config set KEY VALUE\n") || string(data) != "LLM_HOST=10.1.2.3\n" {
		t.Errorf("%v, the file is now (%v)\n%s\nsaid\n%s", err, readErr, data, out)
	}
}

// The help names every option once, with all its flags and what auto does.
func TestHelpListsEveryOption(t *testing.T) {
	help := usageText()
	lines := strings.Split(help, "\n")
	text := strings.Join(strings.Fields(help), " ")
	for _, o := range config.Options {
		if len(o.Flags) == 0 || o.Exception != "" {
			continue
		}
		at := slices.IndexFunc(lines, func(l string) bool { return strings.HasPrefix(l, "  "+strings.Join(o.Flags, ", ")) })
		if at < 0 || !strings.Contains(text, o.Help+" ["+o.Automatic+"]") {
			t.Errorf("the help does not explain %s", o.Name)
			continue
		}
		for i, line := range lines {
			first, _, _ := strings.Cut(strings.TrimSpace(line), " ")
			if i != at && strings.HasPrefix(line, "  -") && slices.Contains(slices.Concat(o.Flags, o.NoValue), strings.TrimSuffix(first, ",")) {
				t.Errorf("%s is explained twice: %q and %q", o.Name, lines[at], line)
			}
		}
	}
	for _, line := range lines {
		if strings.HasPrefix(line, "                       ") && len(line) > 110 {
			t.Errorf("%d columns: %q", len(line), line)
		}
	}
}

// A row of the page for one launch gives the launch of its flag.
func TestOneLaunchRowGivesTheLaunchOfItsFlag(t *testing.T) {
	isolateConfig(t)
	projector := filepath.Join(t.TempDir(), "mmproj.gguf")
	if err := os.WriteFile(projector, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	flags := map[string]string{
		"gpus": "--gpus 1", "tensor-split": "--tensor-split 3,1", "split-mode": "--split-mode none", "override-tensor": "--override-tensor exps=CPU",
		"gpu-layers": "--gpu-layers 20", "main-gpu": "--main-gpu 1", "device": "--device CUDA0", "n-cpu-moe": "--n-cpu-moe 3", "cpu-moe": "--cpu-moe",
		"kv-offload": "--no-kv-offload", "model-draft": "--model-draft d.gguf", "device-draft": "--device-draft CUDA0", "mmproj": "-mm " + projector,
	}
	plain, err := requestWithoutArgs(t, []string{"m.gguf"})
	if err != nil {
		t.Fatal(err)
	}
	for _, o := range config.Options {
		if o.Screen != config.OneLaunchScreen {
			continue
		}
		typed := strings.Fields(flags[o.Name])
		value := "on"
		switch {
		case len(typed) == 2:
			value = typed[1]
		case len(typed) == 1 && slices.Contains(o.NoValue, typed[0]):
			value = "off"
		case len(typed) != 1:
			t.Errorf("%s has no case", o.Name)
			continue
		}
		want, err := requestWithoutArgs(t, append([]string{"m.gguf"}, typed...))
		if err != nil {
			t.Fatal(err)
		}
		got, err := requestWithoutArgs(t, tuiLaunchArgs(&tui.LaunchRequest{ModelPath: "m.gguf", KVPlacement: "auto", SupportExpert: "auto", Options: map[string]string{o.Name: value}}, config.Defaults()))
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(got, want) || reflect.DeepEqual(got, plain) {
			t.Errorf("%s: the row gives\n%v\n%v\n%v", o.Name, got, flags[o.Name], want)
		}
	}
}

// optionSamples are two values of an option; the first is not the automatic one.
func optionSamples(o config.Option) [2]string {
	samples := map[string][2]string{ // where the kind of the option does not say enough
		"ctx-size": {"4096", "max"}, "kv-quality": {"mid", "low"}, "ram-budget": {"8G", "9G"},
		"backend": {"ik_llama", "vulkan"}, "claude-profile": {"agent-interactive", "agent-parallel"},
		"reserved-gpus": {"pci:0000:0c:00.0", "pci:0000:0d:00.0"}, "port-auto": {"off", "on"},
		"search-searxng-url": {"http://a.example.org", "http://b.example.org"}, "planner-layout": {"layer:3", "tensor:4"},
	}
	values, ok := samples[o.Name]
	switch {
	case ok:
	case o.Kind == config.Switch:
		values = [2]string{"on", "off"}
	case o.Kind == config.Choice:
		choices := slices.DeleteFunc(o.Choices(), func(v string) bool { return v == config.Auto || v == "off" })
		values = [2]string{choices[0], choices[len(choices)-1]}
		if len(choices) == 1 {
			values[1] = "off"
		}
	default:
		values = [2]string{"7", "9"}
	}
	return values
}

// A saved value gives the same request as the typed one, and a typed value wins
// over another saved one, for every option that has a key and a flag. A typed
// "off" wins over a saved "on" as well.
func TestKeyAndFlagGiveTheSameLaunch(t *testing.T) {
	isolateConfig(t)
	// The marks of a typed value: what recovery and the rules of Claude Code mode
	// leave alone or a check refuses.
	marks := []string{"BackendExplicit", "ServerBinExplicit", "SupportOnlineSet", "ClaudePenaltiesSet", "ParallelSet"}
	launch := func(file string, args ...string) (map[string]any, *config.Config) {
		t.Helper()
		optionConfigFile(t, file)
		args = append([]string{"m.gguf"}, args...)
		req, err := parseLaunchArgs(args)
		if err != nil {
			t.Fatalf("%q %v: %v", file, args, err)
		}
		data, err := requestWithoutArgs(t, args)
		if err != nil {
			t.Fatal(err)
		}
		if passedOn, _ := data["ExtraArgs"].([]any); len(passedOn) == 0 {
			data["ExtraArgs"] = nil
		}
		return data, req.config
	}
	for _, o := range config.Options {
		if o.Key == "" || len(o.Flags) == 0 {
			continue
		}
		values := optionSamples(o)
		var mode []string
		if strings.HasPrefix(o.Name, "claude-") {
			mode = []string{"--claude-code"}
		}
		same := func(from string, got, want map[string]any, gotCfg, wantCfg *config.Config) {
			t.Helper()
			if !reflect.DeepEqual(got, want) || gotCfg.Option(o.Key) != wantCfg.Option(o.Key) && o.Route == config.FromConfig {
				t.Errorf("%s: %s gives another launch:\n%v\n%v", o.Name, from, got, want)
			}
		}
		plain, plainCfg := launch("", mode...)
		over, overCfg := launch(o.Key+"="+values[0], append(slices.Clone(mode), o.Typed(values[1])...)...)
		other, otherCfg := launch("", append(slices.Clone(mode), o.Typed(values[1])...)...)
		same("the typed value over the saved one", over, other, overCfg, otherCfg)
		for i, value := range values {
			saved, savedCfg := launch(o.Key+"="+value, mode...)
			typed, typedCfg := launch("", append(slices.Clone(mode), o.Typed(value)...)...)
			for _, mark := range marks {
				saved[mark], typed[mark], plain[mark] = nil, nil, nil
			}
			same("the saved "+value, saved, typed, savedCfg, typedCfg)
			if i == 0 && reflect.DeepEqual(saved, plain) && savedCfg.Option(o.Key) == plainCfg.Option(o.Key) {
				t.Errorf("%s=%s changes nothing", o.Key, value)
			}
			for _, flag := range o.Flags[1:] {
				if o.Route != config.Planned || o.Name == "kv-quality" { // -ctk and -ctv set one half each
					continue
				}
				words := []string{flag, value}
				if o.Kind == config.Switch && value == "on" {
					words = words[:1]
				} else if o.Kind == config.Switch {
					words = []string{flag + "=off"}
				}
				other, otherCfg := launch("", append(slices.Clone(mode), words...)...)
				for _, mark := range marks {
					other[mark] = nil
				}
				same(strings.Join(words, " "), other, typed, otherCfg, typedCfg)
			}
			for _, flag := range o.NoValue {
				if o.Kind != config.Switch || value != "off" {
					continue
				}
				off, offCfg := launch("", append(slices.Clone(mode), flag)...)
				for _, mark := range marks {
					off[mark] = nil
				}
				same("the saved off beside "+flag, saved, off, savedCfg, offCfg)
			}
		}
	}
}
