package config

import (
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
		if _, err := Load(); err == nil {
			t.Errorf("%s was accepted", line)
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
