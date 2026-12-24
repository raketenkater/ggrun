package main

import (
	"fmt"
	"os"
	"slices"
	"strings"

	"github.com/raketenkater/ggrun/pkg/config"
)

// launchFlag describes one flag of parseLaunchArgs. value: it takes an
// argument. equalsCase: parseLaunchArgs has a dedicated --flag=value case for
// it; every other flag's --flag=value form is rewritten to the space form, so
// both spellings mean the same and neither reaches the backend (review C-14).
type launchFlag struct {
	value, equalsCase bool
}

// launchFlags is every flag parseLaunchArgs has a case for: the options of
// config.Options it reads, and the flags that are no option.
// TestLaunchFlagTableMatchesParser fails when a case is missing here.
var launchFlags = parserFlags()

func parserFlags() map[string]launchFlag {
	flags := map[string]launchFlag{
		// What to start.
		"--model":               {value: true, equalsCase: true},
		"-m":                    {value: true, equalsCase: true},
		"--inventory":           {value: true, equalsCase: true},
		"--claude-code":         {},
		"--install-claude":      {equalsCase: true},
		"--claude-resume":       {value: true, equalsCase: true},
		"--claude-resume-force": {},
		// Another command instead of a launch.
		"--dry-run":               {},
		"--emit-server-argv-json": {},
		"--download":              {},
		"--benchmark":             {},
		"--worker-benchmark":      {},
		"--rounds":                {value: true, equalsCase: true},
		// Removed: they say so, or do nothing.
		"--ai-tune":      {},
		"--retune":       {},
		"--show-configs": {},
		"--tune-cache":   {value: true, equalsCase: true},
		"--keep-alive":   {},
	}
	// The options without a --flag=value case.
	spaceForm := []string{
		"--calibrate", "--cgroup-headroom", "--cpu", "-cpu", "--force-spec-moe",
		"--no-cached-config", "--no-claude-search", "--vision", "-vision",
	}
	for _, o := range config.Options {
		if o.Route != config.Planned {
			continue
		}
		for _, f := range o.Flags {
			flags[f] = launchFlag{value: o.Kind != config.Switch, equalsCase: !slices.Contains(spaceForm, f)}
		}
		for _, f := range o.NoValue {
			flags[f] = launchFlag{equalsCase: !slices.Contains(spaceForm, f)}
		}
	}
	return flags
}

// knownFlag describes a flag of parseLaunchArgs or of an option that somebody
// else reads.
func knownFlag(flag string) (launchFlag, bool) {
	if f, ok := launchFlags[flag]; ok {
		return f, true
	}
	o, ok := config.OptionByFlag(flag)
	return launchFlag{value: o.Kind != config.Switch}, ok
}

// flagTakesValue says that the argument after this flag belongs to it.
func flagTakesValue(flag string) bool {
	f, known := knownFlag(flag)
	return known && f.value || remoteClaudeFlags[flag]
}

// unplannedFlags names the flags in args that ggrun hands to the server without
// planning around them. Names only: a value can be private.
func unplannedFlags(args []string) []string {
	var flags []string
	for _, a := range args {
		flag, _, _ := strings.Cut(a, "=")
		if o, ok := config.OptionByFlag(flag); ok && o.Unplanned && !slices.Contains(flags, flag) {
			flags = append(flags, flag)
		}
	}
	return flags
}

// savedFlags names the options of the config that a launch reads as flags. The
// daemon plans from the config's fields alone and leaves them out.
func savedFlags(cfg *config.Config) []string {
	args, passedOn, _ := cfg.MergeArgs(nil)
	return slices.DeleteFunc(append(args, passedOn...), func(a string) bool {
		_, isFlag := config.OptionByFlag(a)
		return !isFlag
	})
}

// normalizeLaunchFlagForms rewrites --flag=value for known flags without a
// dedicated equals case into the space form, the only one the main switch and
// the server read: a value flag becomes "--flag value"; a switch becomes
// "--flag" when true, and its opposite or nothing when false. Unknown flags and
// everything after "--" pass unchanged.
func normalizeLaunchFlagForms(args []string) ([]string, error) {
	out := make([]string, 0, len(args))
	for i, a := range args {
		if a == "--" {
			return append(out, args[i:]...), nil
		}
		key, val, ok := strings.Cut(a, "=")
		spec, known := knownFlag(key)
		if !ok || !known || spec.equalsCase {
			out = append(out, a)
			continue
		}
		if spec.value {
			out = append(out, key, val)
			continue
		}
		on, err := parseSwitchValue(val)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", key, err)
		}
		if on {
			out = append(out, key)
		} else if o, _ := config.OptionByFlag(key); o.Route == config.PassedOn {
			out = append(out, o.Opposite(key)...)
		}
	}
	return out, nil
}

func parseSwitchValue(v string) (bool, error) {
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "", "1", "true", "yes", "on":
		return true, nil
	case "0", "false", "no", "off":
		return false, nil
	}
	return false, fmt.Errorf("want true or false, got %q", v)
}

// looksLikeModelArg is a positional that names a model: a .gguf file, an
// existing file, or a Hugging Face owner/name repository.
func looksLikeModelArg(a string) bool {
	if a == "" || strings.HasPrefix(a, "-") {
		return false
	}
	if strings.HasSuffix(strings.ToLower(a), ".gguf") {
		return true
	}
	if st, err := os.Stat(a); err == nil && st.Mode().IsRegular() {
		return true
	}
	owner, name, ok := strings.Cut(a, "/")
	return ok && owner != "" && name != "" && !strings.ContainsAny(name, "/ ") && !strings.ContainsAny(owner, " .")
}

// unknownFlagTakesNext decides whether a backend flag ggrun does not know
// takes the next token as its value. It must not take the only model path:
// "ggrun --some-switch model.gguf" lost the model. When a later positional
// also names a model, the next token is this flag's value as before
// ("--lora adapter.gguf model.gguf").
func unknownFlagTakesNext(args []string, i int, haveModel bool) bool {
	if i+1 >= len(args) || strings.HasPrefix(args[i+1], "-") {
		return false
	}
	if haveModel || !looksLikeModelArg(args[i+1]) {
		return true
	}
	for _, later := range args[i+2:] {
		if later == "--" {
			break
		}
		if looksLikeModelArg(later) {
			return true
		}
	}
	return false
}
