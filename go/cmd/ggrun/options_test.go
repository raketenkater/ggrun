package main

import (
	"encoding/json"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/raketenkater/ggrun/pkg/config"
)

// optionGaps names the places where an option cannot be set yet. A value ggrun
// chooses needs a flag, a config key and a row in the terminal interface, or an
// Exception with its reason in config.Options.
var optionGaps = map[string]string{
	"gpus":                  "key, row",
	"reserved-gpus":         "flag, row",
	"cpu":                   "key, row",
	"planner":               "flag, key, row",
	"planner-layout":        "flag, key, row",
	"tensor-split":          "key, row",
	"split-mode":            "key, row",
	"override-tensor":       "key, row",
	"gpu-layers":            "key, row",
	"main-gpu":              "key, row",
	"device":                "key, row",
	"n-cpu-moe":             "key, row",
	"cpu-moe":               "key, row",
	"op-offload":            "key, row",
	"cpu-range":             "key, row",
	"flash-attn":            "key, row",
	"context-shift":         "key, row",
	"kv-offload":            "key, row",
	"batch-size":            "key, row",
	"ubatch-size":           "key, row",
	"threads":               "key, row",
	"threads-batch":         "key, row",
	"model-draft":           "key, row",
	"spec-draft-n-max":      "key, row",
	"spec-draft-ngl":        "key, row",
	"device-draft":          "key, row",
	"force-spec-moe":        "key, row",
	"mmproj":                "key, row",
	"mmap":                  "key, row",
	"mlock":                 "key, row",
	"lazy-mode":             "key, row",
	"ngram-staging":         "flag, row",
	"ngram-stage-dir":       "flag, row",
	"cache-ram":             "key, row",
	"ctx-checkpoints":       "key, row",
	"checkpoint-min-step":   "key, row",
	"cache-reuse":           "key, row",
	"ram-budget":            "row",
	"cgroup-headroom":       "row",
	"amd-junction-stop":     "flag, row",
	"amd-junction-margin":   "flag, row",
	"amd-mem-stop":          "flag, row",
	"amd-power-cap":         "flag, row",
	"amd-fan-service":       "flag, row",
	"assume-yes":            "flag, row",
	"first-start-test":      "flag, key, row",
	"first-start-test-time": "flag, key, row",
	"calibrate":             "key, row",
	"calibrate-time":        "flag, key, row",
	"no-cached-config":      "key",
	"max-restarts":          "flag, row",
	"serve-hang-timeout":    "flag, row",
	"health-timeout":        "flag, row",
	"keep-alive":            "flag, row",
	"port-auto":             "flag",
	"server-bin":            "row",
	"amd-llama-server":      "flag, row",
	"verbosity":             "key, row",
	"chat-template":         "key",
	"claude-reviewer":       "key",
	"claude-profile":        "key",
	"claude-max-active":     "key, row",
	"support-model":         "flag, row",
	"search-backend":        "flag, row",
	"search-searxng-url":    "flag, row",
}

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
		if o.Key == "" {
			missing = append(missing, "key")
		}
		if o.Screen == config.NoScreen {
			missing = append(missing, "row")
		}
		gap := optionGaps[o.Name]
		if o.Exception != "" {
			missing = nil
		}
		if got := strings.Join(missing, ", "); got != gap {
			t.Errorf("%s lacks %q, optionGaps says %q: give a new option a flag, a config key and a row, and take a closed gap off the list", o.Name, got, gap)
		}
		if o.Exception == "" && (o.Group == "" || o.Label == "" || o.Help == "" || o.Automatic == "") {
			t.Errorf("%s has no group, label, help or automatic value to show", o.Name)
		}
	}
	for name := range optionGaps {
		if !names[name] {
			t.Errorf("optionGaps names %s, which is no option", name)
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
