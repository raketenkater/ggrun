package main

import (
	"cmp"
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"

	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/placement"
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
		// Kept for a resumed session; MergeArgs turns the search off as well.
		"--no-claude-search": {},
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
		"--no-cached-config", "--vision", "-vision",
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

// optionsHelp lists config.Options by their flags, or by their config keys.
func optionsHelp(byKey bool) string {
	var b strings.Builder
	group := ""
	for _, o := range config.Options {
		names, offered := strings.Join(o.Flags, ", "), o.Exception == ""
		if byKey {
			names, offered = o.Key, o.Group != "" // the old keys without effect have no group
		}
		if names == "" || !offered {
			continue
		}
		if o.Group != group {
			group = o.Group
			b.WriteString("\n " + group + "\n")
		}
		value := map[config.Kind]string{config.Number: "N", config.Size: "SIZE", config.File: "PATH", config.Text: "TEXT"}[o.Kind]
		if byKey || o.Kind != config.Switch {
			names += " " + cmp.Or(strings.Join(o.Choices(), "|"), value)
		}
		if !byKey {
			names = strings.Join(append([]string{names}, o.NoValue...), ", ")
		}
		text := o.Help + " [" + o.Automatic + "]"
		if o.More != "" {
			text += ". " + o.More
		}
		b.WriteString(helpEntry(names, text))
	}
	return b.String()
}

// helpEntry sets a text beside its names, or below them when they are long.
func helpEntry(names, text string) string {
	const column, width = 23, 100
	line := fmt.Sprintf("  %-*s", column-3, names)
	var b strings.Builder
	if len(line) >= column {
		b.WriteString(line + "\n")
		line = strings.Repeat(" ", column-1)
	}
	for _, word := range strings.Fields(text) {
		if len(line)+1+len(word) > width {
			b.WriteString(line + "\n")
			line = strings.Repeat(" ", column-1)
		}
		line += " " + word
	}
	return b.String() + line + "\n"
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

// withUserFlags puts the server flags the user set into ggrun's own command. A
// flag of ggrun's takes the user's value where it stands, so nothing is said
// twice and whoever reads the command later reads what the server does. The
// rest follows at the end.
func withUserFlags(own, user []string) []string {
	last := map[string][]string{}
	for _, g := range flagGroups(user) {
		last[flagOption(g[0])] = g
	}
	rules := tensorRules(user)
	if rules != "" {
		last["override-tensor"] = []string{"-ot", rules}
	}
	// ggrun's tensor rules name a place for every expert. Beside them a number
	// of layers in RAM changes nothing, so it replaces them.
	layers := last["n-cpu-moe"] != nil || last["cpu-moe"] != nil

	var out []string
	done := map[string]bool{}
	for _, g := range flagGroups(own) {
		name := flagOption(g[0])
		experts := name == "override-tensor" || name == "n-cpu-moe"
		switch set := last[name]; {
		case experts && layers:
			continue
		case experts && rules != "" && !done["override-tensor"]:
			// The server takes the first rule that matches a tensor, so ggrun's
			// place what the user's leave open.
			done["override-tensor"] = true
			if name == "override-tensor" {
				g = []string{g[0], rules + "," + g[1]}
			} else {
				out = append(out, "-ot", rules)
			}
		case g[0] == "--cpu-range-batch" && set == nil && len(last["cpu-range"]) == 2:
			g = []string{g[0], last["cpu-range"][1]}
		case set != nil && !experts && name != "--override-kv": // that one adds up
			g, done[name] = inPlaceOf(g, set), true
		}
		out = append(out, g...)
	}
	for _, g := range flagGroups(user) {
		name := flagOption(g[0])
		if done[name] {
			continue
		}
		if name != g[0] { // an option; the server knows best what other flags do twice
			g, done[name] = last[name], true
		}
		out = append(out, g...)
	}
	return out
}

// inPlaceOf is the flag own as the user set it.
func inPlaceOf(own, set []string) []string {
	o, _ := config.OptionByFlag(own[0])
	switch {
	case len(own) != len(set):
		return set
	case len(own) > 1:
		return []string{own[0], set[1]}
	case slices.Contains(o.NoValue, own[0]) != slices.Contains(o.NoValue, set[0]):
		return o.Opposite(own[0])
	}
	return own
}

// fitSavedFlags puts the server's options of the config file into the words of
// this backend. What the backend or the model cannot do is left out and named:
// a setting never stops a launch. A typed flag stays as it is.
func fitSavedFlags(req *launchRequest, model *placement.ModelProfile, be *backendInfo) {
	var args []string
	saved := map[string]bool{}
	for _, g := range flagGroups(req.savedFlags) {
		o, _ := config.OptionByFlag(g[0])
		saved[o.Name] = true
		words, why := savedWords(o, g, model, be)
		if why != "" {
			printConfigNote(o.Key + " is left out: " + why)
		}
		if o.Name == "lazy-mode" { // placement writes this flag
			req.SparseLookupLazy = ""
			if len(words) > 0 {
				applyNativeLazyMode(req, words, 0)
			}
			continue
		}
		args = append(args, words...)
	}
	req.ExtraArgs = append(args, withoutOptions(req.ExtraArgs, saved)...)
}

// savedWords is a saved server flag as this backend reads it, or why it cannot.
func savedWords(o config.Option, set []string, model *placement.ModelProfile, be *backendInfo) (words []string, why string) {
	switch o.Name {
	case "lazy-mode":
		capability, _, _ := sparseLookupCapabilityFor(be, model)
		if set[1] == "on" && model != nil && model.SparseLookupBytes > 0 && capability != placement.SparseLookupFileBacked {
			return nil, "this backend has no proven way to read the model's lookup table from disk"
		}
		return set, ""
	case "context-shift":
		if set[0] == o.Flags[0] && placement.HasRecurrentState(model) {
			return nil, "this model cannot drop a part of its context"
		}
	case "verbosity":
		if be.IsIK {
			return nil, "at a log level ik_llama writes every request into its log"
		}
	case "mlock":
		if backendParsesLoadMode(be.Help) { // the start turns it into --load-mode
			return set, ""
		}
	}
	if strings.TrimSpace(be.Help) == "" { // unknown, not unsupported
		return set, ""
	}
	spellings := o.Flags
	if slices.Contains(o.NoValue, set[0]) {
		spellings = o.NoValue
	}
	for _, flag := range spellings {
		if !helpHasExactFlag(be.Help, flag) {
			continue
		}
		words = append([]string{flag}, set[1:]...)
		if len(set) == 1 && strings.Contains(be.Help, flag+" (auto|on|off") { // ik_llama's --context-shift
			words = append(words, "on")
		}
		return words, ""
	}
	return nil, "this backend has no " + set[0]
}

// dropSavedFlag leaves out the option of the config file that the backend
// refused, and names it. It reports false for any other flag.
func dropSavedFlag(req *launchRequest, flag, diagnostic string) bool {
	o, _ := config.OptionByFlag(flag)
	refused := map[string]bool{o.Name: true}
	kept := withoutOptions(req.savedFlags, refused)
	if len(kept) == len(req.savedFlags) {
		return false
	}
	req.savedFlags, req.ExtraArgs = kept, withoutOptions(req.ExtraArgs, refused)
	printConfigNote(o.Key + " is left out: " + diagnostic)
	return true
}

// withoutOptions is a server command without the flags of these options.
func withoutOptions(args []string, names map[string]bool) []string {
	var out []string
	for _, g := range flagGroups(args) {
		if !names[flagOption(g[0])] {
			out = append(out, g...)
		}
	}
	return out
}

// flagGroups splits a server command into its flags, each with its value.
func flagGroups(args []string) [][]string {
	var groups [][]string
	for i := 0; i < len(args); {
		n := 1
		if strings.HasPrefix(args[i], "-") && i+1 < len(args) {
			if _, err := strconv.ParseFloat(args[i+1], 64); err == nil || !strings.HasPrefix(args[i+1], "-") {
				n = 2
			}
		}
		groups = append(groups, args[i:i+n])
		i += n
	}
	return groups
}

// flagOption is the name of the option a flag sets, or the flag itself.
func flagOption(flag string) string {
	if o, ok := config.OptionByFlag(flag); ok {
		return o.Name
	}
	return flag
}

// userValue is the last value an option has in the user's server flags.
func userValue(user []string, option string) string {
	value := ""
	for _, g := range flagGroups(user) {
		if flagOption(g[0]) == option && len(g) == 2 {
			value = g[1]
		}
	}
	return value
}

// fitThreads lowers ggrun's own thread counts to the CPUs of a --cpu-range such
// as 0-3: more threads than CPUs only wait for each other.
func fitThreads(own []string, cpuRange string) []string {
	first, last, _ := strings.Cut(cpuRange, "-")
	from, _ := strconv.Atoi(first) // the server reads "-3" as 0-3
	to, err := strconv.Atoi(last)
	if err != nil || to < from {
		return own
	}
	for _, flag := range []string{"--threads", "--threads-batch"} {
		if argIntValue(own, flag) > to-from+1 {
			own = setArgValue(own, flag, strconv.Itoa(to-from+1))
		}
	}
	return own
}

// tensorRules are the tensor rules of a server command, joined to one value.
func tensorRules(args []string) string {
	var rules []string
	mapTensorRules(args, func(r string) string {
		rules = append(rules, r)
		return r
	})
	return strings.Join(rules, ",")
}

// mapTensorRules changes the tensor rules of a server command.
func mapTensorRules(args []string, change func(rules string) string) []string {
	var out []string
	for _, g := range flagGroups(args) {
		if flagOption(g[0]) == "override-tensor" && len(g) == 2 {
			g = []string{g[0], change(g[1])}
		}
		out = append(out, g...)
	}
	return out
}

// daemonKeys are the config keys the daemon plans with (computeServerArgs),
// watches the cards with, or refuses to start with.
var daemonKeys = []string{
	"CPU_ONLY",
	"CTX_SIZE", "KV_PLACEMENT", "KV_QUALITY", "SWA_FULL", "SPEC", "VISION", "HOST", "BACKEND", "LLAMA_SERVER",
	"RAM_BUDGET", "RAM_LIMIT_PERCENT", "RAM_HEADROOM", "VRAM_HEADROOM",
	"RESERVED_GPUS", "AMD_JUNCTION_STOP_C", "AMD_JUNCTION_CRIT_MARGIN_C", "AMD_MEM_STOP_C", "AMD_POWER_CAP_W", "AMD_FAN_SERVICE",
}

// unusedByDaemon names the saved options of a launch that the daemon leaves out.
func unusedByDaemon(cfg *config.Config) []string {
	return slices.DeleteFunc(cfg.SavedKeys(), func(key string) bool { return slices.Contains(daemonKeys, key) })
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
