package config

import (
	"cmp"
	"errors"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"
)

// optionFile points the config at a file with these lines and removes every
// environment variable that would win over it.
func optionFile(t *testing.T, lines ...string) string {
	t.Helper()
	for _, k := range EnvKeys {
		t.Setenv(k, "")
		t.Setenv(GGRUNAlias(k), "")
	}
	path := filepath.Join(t.TempDir(), "config")
	if err := os.WriteFile(path, []byte(strings.Join(lines, "\n")+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("LLM_CONFIG", path)
	return path
}

func mustLoad(t *testing.T) *Config {
	t.Helper()
	cfg, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	return cfg
}

func TestMergeArgsFlagOverFileOverAuto(t *testing.T) {
	file := []string{"LLM_UBATCH_SIZE=256", "LLM_FLASH_ATTN=off", "LLM_ASSUME_YES=true", "LLM_PORT=9090"}
	for _, c := range []struct {
		name            string
		file            []string
		typed           string
		args, passedOn  string
		yes             bool
		port            int
		wantErrContains string
	}{
		{name: "nothing set", typed: "m.gguf", args: "m.gguf", port: 8081},
		{name: "file", file: file, typed: "m.gguf", args: "--ubatch-size 256 m.gguf", passedOn: "--flash-attn off", yes: true, port: 9090},
		{name: "flags", typed: "m.gguf -ub 128 -fa on -y", args: "m.gguf -ub 128 -fa on", yes: true, port: 8081},
		{name: "flags over file", file: file, typed: "m.gguf --ubatch-size=128 -fa on --yes=false", args: "m.gguf --ubatch-size=128 -fa on", port: 9090},
		{name: "auto over file", file: file, typed: "m.gguf --ubatch-size auto --yes=auto --port=auto", args: "m.gguf", passedOn: "--flash-attn off", port: 8081},
		// The server has an auto of its own for this one.
		{name: "auto the server knows", file: file, typed: "m.gguf --flash-attn auto", args: "--ubatch-size 256 m.gguf --flash-attn auto", yes: true, port: 9090},
		{name: "after --", file: file, typed: "m.gguf -- --flash-attn on --yes", args: "--ubatch-size 256 m.gguf -- --flash-attn on --yes", yes: true, port: 9090},
		{name: "auto of a switch that says no", typed: "m.gguf --no-mmap=auto --no-swa-full=auto", args: "m.gguf", port: 8081},
		// The parser folds the loading flags: this one takes --no-mmap back.
		{name: "auto the parser knows", typed: "m.gguf --no-mmap --load-mode auto -lm=auto", args: "m.gguf --no-mmap --load-mode auto -lm=auto", port: 8081},
		{name: "a value of another flag", typed: "--samplers auto m.gguf", args: "--samplers auto m.gguf", port: 8081},
		{name: "no word for yes", typed: "m.gguf --yes=maybe", wantErrContains: "--yes: must be auto, on or off"},
	} {
		t.Run(c.name, func(t *testing.T) {
			optionFile(t, c.file...)
			cfg := mustLoad(t)
			args, passedOn, err := cfg.MergeArgs(strings.Fields(c.typed))
			if c.wantErrContains != "" {
				if err == nil || !strings.Contains(err.Error(), c.wantErrContains) {
					t.Fatalf("error %v, want %q", err, c.wantErrContains)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if got := strings.Join(args, " "); got != c.args {
				t.Errorf("args %q, want %q", got, c.args)
			}
			if got := strings.Join(passedOn, " "); got != c.passedOn {
				t.Errorf("passed on %q, want %q", got, c.passedOn)
			}
			if cfg.AssumeYes != c.yes || cfg.Port != c.port {
				t.Errorf("assume yes %v, port %d; want %v, %d", cfg.AssumeYes, cfg.Port, c.yes, c.port)
			}
		})
	}
}

// A typed flag wins over a saved value also when the two are different options
// that cannot both hold. One line says what gave way.
func TestTypedFlagWinsOverContradictingSavedValue(t *testing.T) {
	proved := map[string]bool{} // "saved typed" of the cases where the saved one gives way
	for _, c := range []struct {
		name, file, env, typed string
		args, note             string
	}{
		{"step above the typed batch", "UBATCH_SIZE=1024", "", "-b 512", "-b 512", "UBATCH_SIZE=1024 gives way to -b 512"},
		{"batch below the typed step", "BATCH_SIZE=512", "", "-ub 1024", "-ub 1024", "BATCH_SIZE=512 gives way to -ub 1024"},
		{"environment", "", "UBATCH_SIZE=1024", "--batch-size=512", "--batch-size=512", "UBATCH_SIZE=1024 gives way to --batch-size 512"},
		{"after --", "UBATCH_SIZE=1024", "", "-- -b 512", "-- -b 512", "UBATCH_SIZE=1024 gives way to -b 512"},
		{"step below the typed batch", "UBATCH_SIZE=256", "", "-b 512", "--ubatch-size 256 -b 512", ""},
		{"both typed", "UBATCH_SIZE=1024", "", "-b 512 -ub 2048", "-b 512 -ub 2048", ""},
		{"typed auto", "UBATCH_SIZE=1024", "", "-b auto", "--ubatch-size 1024", ""},
		{"no number", "UBATCH_SIZE=1024", "", "-b many", "--ubatch-size 1024 -b many", ""},
		{"step as large as the typed batch", "UBATCH_SIZE=512", "", "-b 512", "--ubatch-size 512 -b 512", ""},
		{"typed context", "CTX_MIN=100000", "", "-c 32768", "-c 32768", "CTX_MIN=100000 gives way to -c 32768"},
		{"typed context above it", "CTX_MIN=100000", "", "-c max", "--ctx-min 100000 -c max", ""},
		{"typed minimum", "CTX_SIZE=32768", "", "--ctx-min 100000", "--ctx-min 100000", "CTX_SIZE=32768 gives way to --ctx-min 100000"},
		{"cache on the GPU", "KV_PLACEMENT=gpu", "", "-nkvo", "-nkvo", "KV_PLACEMENT=gpu gives way to -nkvo"},
		{"cache in RAM", "KV_PLACEMENT=cpu", "", "--no-kv-offload", "--no-kv-offload", ""},
		{"cache in RAM, denied", "KV_PLACEMENT=cpu", "", "--no-kv-offload=false", "--no-kv-offload=false", "KV_PLACEMENT=cpu gives way to --no-kv-offload"},
		{"one agent", "PARALLEL=4", "", "--claude-profile agent-interactive", "--claude-profile agent-interactive", "PARALLEL=4 gives way to --claude-profile agent-interactive"},
		{"several agents", "PARALLEL=4", "", "--claude-profile agent-parallel", "--claude-profile agent-parallel", ""},
		{"server program", "BACKEND=ik_llama", "", "--server-bin srv", "--server-bin srv", "BACKEND=ik_llama gives way to --server-bin srv"},
		{"backend", "LLAMA_SERVER=srv", "", "--backend ik_llama", "--backend ik_llama", ""}, // used if it is one
		{"a card by number", "CPU_ONLY=on", "", "--gpus 1", "--gpus 1", "CPU_ONLY=on gives way to --gpus 1"},
		{"layers on a card", "CPU_ONLY=on", "", "-ngl 20", "-ngl 20", "CPU_ONLY=on gives way to -ngl 20"},
		{"cards by share", "CPU_ONLY=on", "", "--tensor-split 3,1", "--tensor-split 3,1", "CPU_ONLY=on gives way to --tensor-split 3,1"},
		{"the main card", "CPU_ONLY=on", "", "-mg 1", "-mg 1", "CPU_ONLY=on gives way to -mg 1"},
		{"layers over cards", "CPU_ONLY=on", "", "--split-mode layer", "--split-mode layer", "CPU_ONLY=on gives way to --split-mode layer"},
		{"no split", "CPU_ONLY=on", "", "--split-mode none", "--cpu --split-mode none", ""},
		{"split by tensor", "FLASH_ATTN=off", "", "--split-mode tensor", "--split-mode tensor", "FLASH_ATTN=off gives way to --split-mode tensor"},
		{"compressed cache", "FLASH_ATTN=off", "", "--kv-quality mid", "--kv-quality mid", "FLASH_ATTN=off gives way to --kv-quality mid"},
		{"no flash attention", "KV_QUALITY=mid", "", "-fa off", "-fa off", "KV_QUALITY=mid gives way to -fa off"},
		{"flash attention", "KV_QUALITY=mid", "", "-fa on", "-fa on", ""},
		{"split by layer", "FLASH_ATTN=off", "", "--split-mode layer", "--split-mode layer", ""},
		{"no device", "CPU_ONLY=on", "", "--device none", "--cpu --device none", ""},
		{"a device", "CPU_ONLY=on", "", "--device CUDA0", "--device CUDA0", "CPU_ONLY=on gives way to --device CUDA0"},
		{"no layer on a card", "CPU_ONLY=on", "", "-ngl 0", "--cpu -ngl 0", ""},
		{"cache on a card", "CPU_ONLY=on", "", "--kv-placement gpu", "--kv-placement gpu", "CPU_ONLY=on gives way to --kv-placement gpu"},
		{"cache not on a card", "CPU_ONLY=on", "", "--kv-placement cpu", "--cpu --kv-placement cpu", ""},
		{"no card, saved cache", "KV_PLACEMENT=gpu", "", "--cpu", "--cpu", "KV_PLACEMENT=gpu gives way to --cpu"},
		{"native loading, saved lock", "MLOCK=on", "", "--load-mode dio", "--load-mode dio", "MLOCK=on gives way to --load-mode dio"},
		{"native loading", "MMAP=off", "", "--load-mode mlock", "--load-mode mlock", "MMAP=off gives way to --load-mode mlock"},
		{"typed layout", "PLANNER=general", "", "--planner-layout layer:3", "", "PLANNER=general gives way to --planner-layout layer:3"},
		{"typed planner", "PLANNER_LAYOUT=layer:3", "", "--planner general", "", "PLANNER_LAYOUT=layer:3 gives way to --planner general"},
		{"the planner of the layout", "PLANNER_LAYOUT=layer:3", "", "--planner subset", "", ""},
		{"typed stop", "AMD_JUNCTION_CRIT_MARGIN_C=20", "", "--amd-junction-stop 95", "", "AMD_JUNCTION_CRIT_MARGIN_C=20 gives way to --amd-junction-stop 95"},
		{"no typed stop", "AMD_JUNCTION_CRIT_MARGIN_C=20", "", "--amd-junction-stop 0", "", ""},
		{"typed margin", "AMD_JUNCTION_STOP_C=80", "", "--amd-junction-margin 15", "", "AMD_JUNCTION_STOP_C=80 gives way to --amd-junction-margin 15"},
		{"typed search address", "SEARCH_BACKEND=ddg", "", "--search-searxng-url http://s", "", "SEARCH_BACKEND=ddg gives way to --search-searxng-url http://s"},
		{"the same search", "SEARCH_BACKEND=searxng", "", "--search-searxng-url http://s", "", ""},
	} {
		t.Run(c.name, func(t *testing.T) {
			optionFile(t, c.file)
			key, saved, _ := strings.Cut(cmp.Or(c.env, c.file), "=")
			if c.env != "" {
				t.Setenv("GGRUN_"+key, saved)
			}
			cfg := mustLoad(t)
			args, _, err := cfg.MergeArgs(strings.Fields(c.typed))
			if err != nil {
				t.Fatal(err)
			}
			if got := strings.Join(args, " "); got != c.args {
				t.Errorf("args %q, want %q", got, c.args)
			}
			if got := strings.Join(cfg.Notes(), "\n"); got != c.note {
				t.Errorf("note %q, want %q", got, c.note)
			}
			want := saved
			if c.note != "" {
				want = Auto
			}
			if got := cfg.Option(key); got != want {
				t.Errorf("%s is %q now, want %q", key, got, want)
			}
			for _, arg := range strings.Fields(c.typed) {
				flag, _, _ := strings.Cut(arg, "=")
				o, _ := OptionByFlag(flag)
				s, _ := optionByKey(key)
				proved[s.Name+" "+o.Name] = proved[s.Name+" "+o.Name] || c.note != ""
			}
		})
	}
	for _, pair := range clashes {
		if !proved[pair.first+" "+pair.second] {
			t.Errorf("no case where a saved %s gives way to a typed %s", pair.first, pair.second)
		}
		if second, _ := findOption(func(o Option) bool { return o.Name == pair.second }); !pair.firstOnly && second.Key != "" && !proved[pair.second+" "+pair.first] {
			t.Errorf("no case where a saved %s gives way to a typed %s", pair.second, pair.first)
		}
		first, second := Defaults().setting(pair.first, nil), Defaults().setting(pair.second, nil)
		if first.place != notSet || second.place != notSet {
			t.Errorf("the defaults of %s and %s count as set", pair.first, pair.second)
		}
		for _, name := range []string{pair.first, pair.second} {
			if _, ok := findOption(func(o Option) bool { return o.Name == name }); !ok {
				t.Errorf("%s is no option", name)
			}
		}
		if o, _ := findOption(func(o Option) bool { return o.Name == pair.first }); o.Key == "" {
			t.Errorf("%s cannot be saved, so it never gives way", pair.first)
		}
	}
}

// Of two typed options one is never left without effect in silence. The pairs
// that are not refused here are read by others, who name or refuse them.
func TestTypedOptionsThatExcludeEachOther(t *testing.T) {
	refused := map[string]string{
		"planner-layout planner":            "--planner-layout layer:3 and --planner General exclude each other",
		"ctx-min ctx-size":                  "--ctx-min 100000 and --ctx-size 32768 exclude each other",
		"search-backend search-searxng-url": "--search-backend ddg and --search-searxng-url http://s exclude each other",
	}
	for _, pair := range clashes {
		want := refused[pair.first+" "+pair.second]
		if pair.refused != (want != "") {
			t.Errorf("no case for a typed %s beside a typed %s", pair.first, pair.second)
		}
		if want == "" {
			continue
		}
		first, second, _ := strings.Cut(strings.TrimSuffix(want, " exclude each other"), " and ")
		optionFile(t)
		for _, typed := range []string{first + " " + second, second + " " + first} {
			if _, _, err := mustLoad(t).MergeArgs(strings.Fields(typed)); err == nil || err.Error() != want {
				t.Errorf("%s: %v, want %s", typed, err, want)
			}
		}
	}
}

// The automatic search asks the typed address first.
func TestTypedOptionsThatCanBothHold(t *testing.T) {
	for _, typed := range []string{"--search-backend auto --search-searxng-url http://s", "--search-searxng-url http://s --search-backend=SearXNG"} {
		optionFile(t)
		cfg := mustLoad(t)
		if _, _, err := cfg.MergeArgs(strings.Fields(typed)); err != nil || cfg.SearchSearXNGURL != "http://s" {
			t.Errorf("%s: %v, address %q", typed, err, cfg.SearchSearXNGURL)
		}
	}
}

// Of several saved values only the one goes that cannot hold beside the typed one.
func TestOnlyTheContradictingSavedValueGivesWay(t *testing.T) {
	optionFile(t, "KV_QUALITY=mid", "FLASH_ATTN=off")
	cfg := mustLoad(t)
	if _, _, err := cfg.MergeArgs([]string{"--split-mode", "tensor"}); err != nil {
		t.Fatal(err)
	}
	if got, want := strings.Join(cfg.Notes(), "\n"), "FLASH_ATTN=off gives way to --split-mode tensor"; got != want {
		t.Errorf("notes %q, want %q", got, want)
	}
}

// Old versions wrote keys that do nothing with their default. Only a value that
// somebody changed gets a line.
func TestUselessKeysOfOldVersions(t *testing.T) {
	for file, want := range map[string]string{
		"MAX_RESTARTS=5 KEEP_ALIVE=0 TUNE_ROUNDS=5": "", // v3.0.0
		"MAX_RESTARTS=5 KEEP_ALIVE=0 TUNE_ROUNDS=8": "",
		"MAX_RESTARTS=9 KEEP_ALIVE=0 TUNE_ROUNDS=8": "MAX_RESTARTS=9 has no effect; RESTARTS_PER_HOUR does",
	} {
		optionFile(t, strings.Fields(file)...)
		if got := strings.Join(mustLoad(t).Notes(), "\n"); got != want {
			t.Errorf("%s: %q, want %q", file, got, want)
		}
	}
}

// Two saved values that a typed one of either would replace, but that can both
// hold, both stay.
func TestSavedValuesThatCanBothHold(t *testing.T) {
	proved := map[string]bool{}
	for _, file := range [][]string{
		{"BACKEND=ik_llama", "LLAMA_SERVER=srv"},
		{"CPU_ONLY=on", "KV_PLACEMENT=gpu"},
		{"AMD_JUNCTION_CRIT_MARGIN_C=20", "AMD_JUNCTION_STOP_C=80"},
		{"SEARCH_BACKEND=ddg", "SEARCH_SEARXNG_URL=http://s"},
	} {
		optionFile(t, file...)
		cfg := mustLoad(t)
		if _, _, err := cfg.MergeArgs([]string{"m.gguf"}); err != nil {
			t.Fatal(err)
		}
		for _, line := range file {
			if key, value, _ := strings.Cut(line, "="); cfg.Option(key) != value {
				t.Errorf("%v: %s is %q now", file, key, cfg.Option(key))
			}
		}
		if len(cfg.Notes()) != 0 {
			t.Errorf("%v: notes %q", file, cfg.Notes())
		}
		first, _ := optionByKey(strings.Split(file[0], "=")[0])
		second, _ := optionByKey(strings.Split(file[1], "=")[0])
		proved[first.Name+" "+second.Name] = true
	}
	for _, pair := range clashes {
		if pair.typedOnly && !proved[pair.first+" "+pair.second] {
			t.Errorf("no case where a saved %s and a saved %s both stay", pair.first, pair.second)
		}
	}
}

// A typed "off" wins over a saved "on". Behind "--" the flag is the server's.
func TestTypedOffOverSavedOn(t *testing.T) {
	for _, c := range []struct {
		typed, args string
		vision      bool
	}{
		{"--vision=off", "--mmap --vision=off", false},
		{"-- --vision=off", "--mmap -- --vision=off", true},
		{"--mmap=off", "--no-mmap", true},
		{"--no-mmap", "--no-mmap", true},
		{"-- --mmap=off", "-- --mmap=off", true},
	} {
		optionFile(t, "VISION=on", "MMAP=on")
		cfg := mustLoad(t)
		args, _, err := cfg.MergeArgs(strings.Fields(c.typed))
		if err != nil {
			t.Fatal(err)
		}
		if got := strings.Join(args, " "); got != c.args || cfg.Vision != c.vision {
			t.Errorf("%q: args %q, vision %v; want %q, %v", c.typed, got, cfg.Vision, c.args, c.vision)
		}
	}
}

// A list to pick from offers "auto" first, except where the word switches
// something on that is off by default: there it stands where the option puts it.
func TestChoicesOfferAuto(t *testing.T) {
	for _, o := range Options {
		choices := o.Choices()
		if len(choices) == 0 {
			continue
		}
		if !slices.Contains(choices, Auto) {
			t.Errorf("%s: no way back to auto in %v", o.Name, choices)
		}
		if first := choices[0]; (first == Auto) == (o.Key != "" && Defaults().value(o.Key) == "off" && slices.Contains(o.Values, Auto)) {
			t.Errorf("%s: %q is the first of %v", o.Name, first, choices)
		}
	}
}

// Every key accepts "auto", and it means the same as leaving the key out unless
// the word is a value of its own.
func TestEveryConfigKeyAcceptsAuto(t *testing.T) {
	for _, o := range Options {
		if o.Key == "" {
			continue
		}
		optionFile(t, optionKeys("LLM_")[slices.Index(DefaultKeys, o.Key)]+"=auto")
		cfg, err := Load()
		if err != nil {
			t.Errorf("%s=auto: %v", o.Key, err)
			continue
		}
		if got := cfg.Option(o.Key); got != Auto {
			t.Errorf("%s=auto is %q", o.Key, got)
		}
		want := Defaults()
		want.sources, want.options = cfg.sources, cfg.options
		if !o.knowsAuto() && !reflect.DeepEqual(cfg, want) {
			t.Errorf("%s=auto gives another config than the defaults:\n%+v\n%+v", o.Key, cfg, want)
		}
	}
}

func TestOptionWithoutFieldIsSavedAndClearedAgain(t *testing.T) {
	path := optionFile(t, "LLM_PORT=9090")
	saved := func() string {
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		return string(data)
	}
	cfg := mustLoad(t)
	if err := cfg.Save(); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(saved(), "UBATCH_SIZE") {
		t.Fatalf("a key nobody set was written:\n%s", saved())
	}
	if err := cfg.SetOption("UBATCH_SIZE", " 256 ", "file"); err != nil {
		t.Fatal(err)
	}
	if err := cfg.Save(); err != nil {
		t.Fatal(err)
	}
	if got := mustLoad(t).Option("UBATCH_SIZE"); got != "256" {
		t.Fatalf("UBATCH_SIZE came back as %q:\n%s", got, saved())
	}
	t.Setenv("GGRUN_UBATCH_SIZE", "64") // the environment wins over the file
	if got := mustLoad(t).Option("UBATCH_SIZE"); got != "64" {
		t.Errorf("GGRUN_UBATCH_SIZE=64 gives %q", got)
	}
	t.Setenv("GGRUN_UBATCH_SIZE", "")
	if err := cfg.SetOption("UBATCH_SIZE", Auto, "file"); err != nil {
		t.Fatal(err)
	}
	if err := cfg.Save(); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(saved(), "UBATCH_SIZE") || mustLoad(t).Option("UBATCH_SIZE") != Auto {
		t.Fatalf("back to auto left the key behind:\n%s", saved())
	}
}

func TestOptionValuesAreChecked(t *testing.T) {
	for _, line := range []string{"LLM_UBATCH_SIZE=0", "LLM_UBATCH_SIZE=many", "LLM_FLASH_ATTN=perhaps"} {
		optionFile(t, line)
		key, value, _ := strings.Cut(strings.TrimPrefix(line, "LLM_"), "=")
		if cfg := mustLoad(t); cfg.Option(key) != Auto || len(cfg.Notes()) != 1 {
			t.Errorf("%s was accepted: %s, notes %q", line, cfg.Option(key), cfg.Notes())
		}
		if err := Defaults().SetOption(key, value, "flag"); err == nil {
			t.Errorf("%s was accepted from the command line or the terminal interface", line)
		}
	}
	optionFile(t, "LLM_FLASH_ATTN=OFF")
	if got := mustLoad(t).Option("FLASH_ATTN"); got != "off" {
		t.Errorf("FLASH_ATTN=OFF is %q", got)
	}
}

// A key with a field in Config has a case in setConfigValue and in value, and
// belongs to an option. A case without an option would be read from the file
// but shown nowhere.
func TestConfigKeysAreOptions(t *testing.T) {
	file, err := parser.ParseFile(token.NewFileSet(), "config.go", nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	cases := map[string][]string{}
	for _, d := range file.Decls {
		fn, ok := d.(*ast.FuncDecl)
		if !ok || (fn.Name.Name != "setConfigValue" && fn.Name.Name != "value") {
			continue
		}
		for _, st := range fn.Body.List {
			sw, ok := st.(*ast.SwitchStmt)
			if !ok {
				continue
			}
			for _, clause := range sw.Body.List {
				for _, e := range clause.(*ast.CaseClause).List {
					key, _ := strconv.Unquote(e.(*ast.BasicLit).Value)
					cases[fn.Name.Name] = append(cases[fn.Name.Name], key)
					if _, ok := optionByKey(key); !ok {
						t.Errorf("%s reads %s, which is no option", fn.Name.Name, key)
					}
				}
			}
		}
	}
	set, shown := cases["setConfigValue"], cases["value"]
	slices.Sort(set)
	slices.Sort(shown)
	if len(set) == 0 || !slices.Equal(set, shown) {
		t.Errorf("setConfigValue and value know different keys:\n%v\n%v", set, shown)
	}
}

// Every file loads. A line names each value that is wrong, with what is
// allowed, and each key that is none; a key that always refused a wrong value
// still does.
func TestWrongValuesAndUnknownKeysAreNamed(t *testing.T) {
	optionFile(t, "LLM_KV_PLACEMENT=vram", "LLM_VISION=ja", "LLM_SWA_FULL=1", "LLM_SPEC=eagle", "LLM_KV_QUALITY=high",
		"LLM_UBATCH_SIZE=many", "LLM_FLASH_ATTN=maybe", "LLM_CACHE_REUSE=-1", "LLM_THEME=dark", "COLOUR=blue", "THEME=light")
	t.Setenv("GGRUN_OP_OFFLOAD", "perhaps")
	cfg := mustLoad(t)
	want := []string{
		"KV_PLACEMENT=vram must be one of auto, gpu, cpu",
		"VISION=ja must be auto, on or off; it counts as off",
		"UBATCH_SIZE=many is ignored: it must be auto or a whole number from 1",
		"FLASH_ATTN=maybe is ignored: it must be one of auto, on, off",
		"CACHE_REUSE=-1 is ignored: it must be auto or a whole number from 0",
		"OP_OFFLOAD=perhaps is ignored: it must be auto, on or off",
		"ignored config keys: COLOUR, THEME",
	}
	if got := cfg.Notes(); !slices.Equal(got, want) {
		t.Errorf("notes:\n%s\nwant:\n%s", strings.Join(got, "\n"), strings.Join(want, "\n"))
	}
	if cfg.Vision || !cfg.SWAFull || cfg.KVPlacement != "vram" || !slices.Equal(cfg.SavedKeys(), []string{"KV_PLACEMENT", "KV_QUALITY", "SWA_FULL", "SPEC"}) {
		t.Errorf("read as %+v, set: %v", cfg, cfg.SavedKeys())
	}
	for _, o := range Options {
		if o.Key == "" || o.Kind != Switch && o.Kind != Choice {
			continue
		}
		optionFile(t, optionKeys("LLM_")[slices.Index(DefaultKeys, o.Key)]+"=nonsense")
		cfg, err := Load()
		if err != nil {
			for _, want := range append(o.Values, "LLM_"+o.Key+": ") {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("%s: the error does not name the key and what is allowed: %v", o.Key, err)
				}
			}
		} else if notes := cfg.Notes(); o.Key != "SPEC" && (len(notes) != 1 || !strings.HasPrefix(notes[0], o.Key+"=nonsense ")) {
			t.Errorf("%s: a wrong value is not named: %q", o.Key, notes) // SPEC has more spellings; the planner names it
		}
	}
}

// One setting is saved without touching another line of the file.
func TestSaveOptionChangesOneLine(t *testing.T) {
	path := optionFile(t)
	saved := func() string {
		data, err := os.ReadFile(path)
		if err != nil && !errors.Is(err, os.ErrNotExist) {
			t.Fatal(err)
		}
		return string(data)
	}
	const mine = "# my notes: LLM_PORT=1\r\n\nHF_TOKEN=secret\n"
	folder, err := filepath.Abs("a b")
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct{ file, key, value, want string }{
		{mine + "LLM_UBATCH_SIZE = 256\nLLM_HOST=a\nUBATCH_SIZE=512\n", "UBATCH_SIZE", " 1024", mine + "LLM_UBATCH_SIZE=1024\nLLM_HOST=a\n"},
		{mine + "LLM_UBATCH_SIZE=256\nLLM_HOST=a\nUBATCH_SIZE=512\n", "ubatch-size", "AUTO", mine + "LLM_HOST=a\n"},
		{mine + "LLM_HOST=a", "LLM_VISION", "yes", mine + "LLM_HOST=a\nLLM_VISION=true\n"},
		{mine, "LLAMA_SERVER", "./a b/server", mine + "LLAMA_SERVER=" + strconv.Quote(filepath.Join(folder, "server")) + "\n"},
		{mine, "SPEC", "auto", mine + "LLM_SPEC=\"auto\"\n"}, // a mode of its own here
		{mine, "SPEC", "", mine},
		{"#LLM_PORT=1\n", "PORT", "9000", "#LLM_PORT=1\nLLM_PORT=9000\n"},
		{"LLM_PORT=many\n", "PORT", "9000", "LLM_PORT=9000\n"}, // a file that does not load can be repaired
		{"", "PORT", "9000", fileHeader + "LLM_PORT=9000\n"},
		{"", "PORT", "auto", ""},
	} {
		if err := os.WriteFile(path, []byte(c.file), 0o600); err != nil {
			t.Fatal(err)
		}
		if c.file == "" {
			os.Remove(path)
		}
		if err := SaveOption(c.key, c.value); err != nil || saved() != c.want {
			t.Errorf("%s=%q in\n%s\ngives (%v)\n%s\nwant\n%s", c.key, c.value, c.file, err, saved(), c.want)
		}
	}

	if err := os.WriteFile(path, []byte(mine), 0o600); err != nil {
		t.Fatal(err)
	}
	for _, c := range [][3]string{
		{"UBATCH_SIZE", "many", "UBATCH_SIZE: must be auto or a whole number from 1"},
		{"FLASH_ATTN", "perhaps", "FLASH_ATTN: must be one of auto, on, off"},
		{"HF_TOKEN", "hidden", "HF_TOKEN is no setting; ggrun config lists them"},
		{"", "hidden", " is no setting; ggrun config lists them"},
		{"tensor_split", "3,1", "TENSOR_SPLIT is not saved: " + placesEveryModel},
	} {
		if err := SaveOption(c[0], c[1]); err == nil || err.Error() != c[2] || saved() != mine {
			t.Errorf("%s=%s: error %v, want %s; the file is now\n%s", c[0], c[1], err, c[2], saved())
		}
	}
}

// A value of every key is saved and read again, and so is the way back to auto.
func TestEveryKeySurvivesASave(t *testing.T) {
	samples := map[string]string{
		"CTX_SIZE": "4096", "KV_QUALITY": "high", "RESERVED_GPUS": "pci:0000:0a:00.0", "SEARCH_SEARXNG_URL": "http://127.0.0.1:9",
	}
	for _, o := range Options {
		if o.Key == "" {
			continue
		}
		value := samples[o.Key]
		switch {
		case value != "":
		case o.Kind == Switch:
			value = map[bool]string{true: "off", false: "on"}[Defaults().value(o.Key) == "true"]
		case o.Kind == Choice:
			value = o.Values[len(o.Values)-1]
		case o.Kind == Number:
			value = "7"
		case o.Kind == Size:
			value = "3G"
		default:
			value = `C:\some folder`
			if o.Kind == File {
				value, _ = filepath.Abs(value)
			}
		}
		optionFile(t)
		cfg := mustLoad(t)
		unset := cfg.Option(o.Key)
		for _, v := range []string{value, unset} {
			if err := cfg.SetOption(o.Key, v, "file"); err != nil {
				t.Fatalf("%s=%s: %v", o.Key, v, err)
			}
			useless := v == value && strings.HasPrefix(o.Help, "has no effect") // and gets a line
			for range 2 {
				if err := cfg.Save(); err != nil {
					t.Fatalf("%s=%s: %v", o.Key, v, err)
				}
				if cfg = mustLoad(t); cfg.Option(o.Key) != v || len(cfg.Notes()) > 0 != useless {
					t.Errorf("%s=%s was saved and read as %s, notes %q", o.Key, v, cfg.Option(o.Key), cfg.Notes())
				}
			}
			optionFile(t)
			if err := SaveOption(o.Key, v); err != nil || mustLoad(t).Option(o.Key) != v {
				t.Errorf("%s=%s was saved alone and read as %s: %v", o.Key, v, mustLoad(t).Option(o.Key), err)
			}
		}
	}
}

// config show prints what the user set, else auto and what ggrun does.
func TestShowSaysAutoForWhatIsNotSet(t *testing.T) {
	optionFile(t, "LLM_PORT=8081", "LLM_UBATCH_SIZE=256", "LLM_SPEC=auto")
	show := mustLoad(t).Show()
	for _, want := range []string{
		"  PORT:                        auto: 8081           (default)\n", // what Save writes for everybody
		"  UBATCH_SIZE:                 256                  (file)\n",
		"  FLASH_ATTN:                  auto: on, unless the cache is in RAM (default)\n",
		"  MODEL_DIR:                   auto: " + Defaults().ModelDir + " (default)\n",
		"  SPEC:                        auto                 (file)\n",
		"  NGRAM_STAGING:               off                  (default)\n",
	} {
		if !strings.Contains(show, want) {
			t.Errorf("%q is missing:\n%s", want, show)
		}
	}
}
