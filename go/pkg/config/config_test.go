package config

import (
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
)

func TestDefaults(t *testing.T) {
	cfg := Defaults()
	if cfg.Port != 8081 {
		t.Fatalf("expected port 8081, got %d", cfg.Port)
	}
	if cfg.ModelDir == "" {
		t.Fatalf("model dir should not be empty")
	}
	if cfg.Host != "127.0.0.1" {
		t.Fatalf("expected safe loopback host, got %q", cfg.Host)
	}
	if cfg.RAMLimitPercent != 95 {
		t.Fatalf("expected default RAM limit 95%%, got %d", cfg.RAMLimitPercent)
	}
	if cfg.SWAFull {
		t.Fatal("full SWA cache should default off")
	}
	if cfg.CgroupHeadroomMB != 4096 {
		t.Fatalf("expected default cgroup headroom 4096 MiB, got %d", cfg.CgroupHeadroomMB)
	}
	if cfg.AllowLiveMemoryProbe {
		t.Fatal("live memory probe approval must default off")
	}
}

func TestLoadFile(t *testing.T) {
	tmpDir := t.TempDir()
	path := filepath.Join(tmpDir, "config")
	content := `PORT=9090
CTX_SIZE=8192
MODEL_DIR="/models"
BACKEND=ik_llama
KV_PLACEMENT=gpu
SWA_FULL=true
ALLOW_LIVE_MEMORY_PROBE=true
VISION=true
`
	if err := os.WriteFile(path, []byte(content), 0644); err != nil {
		t.Fatalf("write: %v", err)
	}

	cfg := Defaults()
	if err := loadFile(path, cfg); err != nil {
		t.Fatalf("load: %v", err)
	}

	if cfg.Port != 9090 {
		t.Fatalf("expected port 9090, got %d", cfg.Port)
	}
	if cfg.CtxValue() != "8192" {
		t.Fatalf("expected ctx 8192, got %s", cfg.CtxValue())
	}
	if cfg.ModelDir != "/models" {
		t.Fatalf("expected /models, got %s", cfg.ModelDir)
	}
	if cfg.Backend != "ik_llama" {
		t.Fatalf("expected ik_llama, got %s", cfg.Backend)
	}
	if cfg.KVPlacement != "gpu" {
		t.Fatalf("expected gpu, got %s", cfg.KVPlacement)
	}
	if !cfg.SWAFull {
		t.Fatal("expected full SWA cache true")
	}
	if !cfg.AllowLiveMemoryProbe {
		t.Fatal("expected remembered live memory probe approval")
	}
	if !cfg.Vision {
		t.Fatalf("expected vision true")
	}
}

func TestSaveAndLoad(t *testing.T) {
	tmpDir := t.TempDir()
	origHome := os.Getenv("HOME")
	os.Setenv("HOME", tmpDir)
	defer os.Setenv("HOME", origHome)

	cfg := &Config{
		Port:                 9090,
		Ctx:                  "4096",
		ModelDir:             "/test/models",
		CacheDir:             "/test/cache",
		Backend:              "llama",
		KVPlacement:          "cpu",
		KVQuality:            "high",
		SWAFull:              true,
		AllowLiveMemoryProbe: true,
		TuneRounds:           3,
		Vision:               true,
		Parallel:             2,
		KeepAlive:            30,
		Host:                 "0.0.0.0",
		Spec:                 "ngram",
		RAMLimitPercent:      87,
		CgroupHeadroomMB:     2048,
	}

	if err := cfg.Save(); err != nil {
		t.Fatalf("save: %v", err)
	}

	loaded, err := Load()
	if err != nil {
		t.Fatalf("load: %v", err)
	}

	if loaded.Port != 9090 {
		t.Fatalf("port mismatch: %d", loaded.Port)
	}
	if loaded.CgroupHeadroomMB != 2048 {
		t.Fatalf("cgroup headroom mismatch: %d", loaded.CgroupHeadroomMB)
	}
	if loaded.ModelDir != "/test/models" {
		t.Fatalf("model dir mismatch: %s", loaded.ModelDir)
	}
	if !loaded.Vision {
		t.Fatalf("vision mismatch")
	}
	if loaded.CtxValue() != "4096" {
		t.Fatalf("ctx mismatch: %s", loaded.CtxValue())
	}
	if loaded.Spec != "ngram" {
		t.Fatalf("spec mismatch: %s", loaded.Spec)
	}
	if loaded.RAMLimitPercent != 87 {
		t.Fatalf("RAM limit percent mismatch: %d", loaded.RAMLimitPercent)
	}
	if !loaded.SWAFull {
		t.Fatal("full SWA cache mismatch")
	}
	if !loaded.AllowLiveMemoryProbe {
		t.Fatal("live memory probe approval mismatch")
	}

	data, err := os.ReadFile(Path())
	if err != nil {
		t.Fatalf("read saved config: %v", err)
	}
	for _, want := range []string{"LLM_PORT=", "LLM_CTX_SIZE=", "LLM_KV_QUALITY=", "LLM_SWA_FULL=true", "LLM_ALLOW_LIVE_MEMORY_PROBE=true", "LLM_RAM_LIMIT_PERCENT=87", "LLM_SPEC="} {
		if !strings.Contains(string(data), want) {
			t.Fatalf("saved config missing %s:\n%s", want, string(data))
		}
	}
}

func TestLoadFileCanonicalKeysAndContextModes(t *testing.T) {
	tmpDir := t.TempDir()
	path := filepath.Join(tmpDir, "config")
	content := `LLM_PORT=9091
LLM_CTX_SIZE=fit
LLM_MODEL_DIR="/models-v3"
LLM_KV_PLACEMENT=cpu
LLM_KV_QUALITY=low
LLM_SWA_FULL=1
LLM_SPEC=ngram
LLM_TUNE_ROUNDS=7
LLM_HOST="127.0.0.1"
`
	if err := os.WriteFile(path, []byte(content), 0644); err != nil {
		t.Fatalf("write: %v", err)
	}

	cfg := Defaults()
	if err := loadFile(path, cfg); err != nil {
		t.Fatalf("load: %v", err)
	}
	if cfg.Port != 9091 {
		t.Fatalf("expected port 9091, got %d", cfg.Port)
	}
	if cfg.CtxValue() != "fit" || cfg.Ctx != "fit" {
		t.Fatalf("expected fit context, got %q", cfg.Ctx)
	}
	if cfg.ModelDir != "/models-v3" {
		t.Fatalf("expected canonical model dir, got %s", cfg.ModelDir)
	}
	if cfg.KVPlacement != "cpu" || cfg.KVQuality != "low" {
		t.Fatalf("kv config mismatch: %s/%s", cfg.KVPlacement, cfg.KVQuality)
	}
	if !cfg.SWAFull {
		t.Fatal("full SWA cache was not loaded")
	}
	if cfg.Spec != "ngram" || cfg.TuneRounds != 7 || cfg.Host != "127.0.0.1" {
		t.Fatalf("new config keys mismatch: spec=%s rounds=%d host=%s", cfg.Spec, cfg.TuneRounds, cfg.Host)
	}
}

func TestApplyCtxValueMax(t *testing.T) {
	cfg := Defaults()
	if err := cfg.SetCtxValue("max"); err != nil {
		t.Fatal(err)
	}
	if cfg.CtxValue() != "max" || cfg.Ctx != "max" {
		t.Fatalf("expected max context, got %q", cfg.Ctx)
	}
}

func TestLoadFileRejectsInvalidSafetyValues(t *testing.T) {
	for name, content := range map[string]string{
		"port":        "LLM_PORT=abc\n",
		"context":     "LLM_CTX_SIZE=lots\n",
		"headroom":    "LLM_VRAM_HEADROOM=two gigabytes\n",
		"parallel":    "LLM_PARALLEL=-1\n",
		"keep_alive":  "LLM_KEEP_ALIVE=never\n",
		"ram_percent": "LLM_RAM_LIMIT_PERCENT=101\n",
	} {
		t.Run(name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "config")
			if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
				t.Fatal(err)
			}
			if err := loadFile(path, Defaults()); err == nil {
				t.Fatalf("loadFile(%q) accepted invalid value", content)
			}
		})
	}
}

func TestShowReportsEachSettingSource(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config")
	if err := os.WriteFile(path, []byte("LLM_PORT=9090\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("LLM_CONFIG", path)
	t.Setenv("LLM_MODEL_DIR", "/from-env")
	t.Setenv("LLM_SWA_FULL", "true")
	cfg, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	if got := cfg.sources["PORT"]; got != "file" {
		t.Fatalf("PORT source = %q, want file", got)
	}
	if got := cfg.sources["MODEL_DIR"]; got != "env" {
		t.Fatalf("MODEL_DIR source = %q, want env", got)
	}
	if got := cfg.sources["CACHE_DIR"]; got != "default" {
		t.Fatalf("CACHE_DIR source = %q, want default", got)
	}
	if !cfg.SWAFull || !cfg.IsExplicit("SWA_FULL") || !cfg.IsExplicit("LLM_SWA_FULL") || !cfg.IsExplicit("port") || cfg.IsExplicit("CACHE_DIR") {
		t.Fatalf("explicit source reporting is wrong: swa=%v sources=%v", cfg.SWAFull, cfg.sources)
	}
	show := cfg.Show()
	for _, want := range []string{"9090                 (file)", "/from-env            (env)", "true                 (env)", "(default)"} {
		if !strings.Contains(show, want) {
			t.Fatalf("show missing %q:\n%s", want, show)
		}
	}
}

func TestBudgetParserRejectsMalformedValues(t *testing.T) {
	for _, raw := range []string{"-1G", "twoG", "2.5G"} {
		if _, err := ParseBudgetMBStrict(raw); err == nil {
			t.Fatalf("ParseBudgetMBStrict(%q) succeeded", raw)
		}
	}
	if got, err := ParseBudgetMBStrict("2G"); err != nil || got != 2048 {
		t.Fatalf("ParseBudgetMBStrict(2G) = %d, %v; want 2048, nil", got, err)
	}
}

// A binary installed at ~/.local/bin/ggrun makes AppHome() resolve to ~/.local.
// Treating that as an app home hid the user's real $HOME/.config/ggrun/config:
// saved settings silently reverted to defaults on the next launch.
func TestPathIgnoresABinDirectoryThatIsNotAGgrunInstall(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("LLM_CONFIG", "")
	// Pretend the executable lives in <home>/.local/bin, so AppHome() reports
	// <home>/.local -- a directory holding no ggrun state at all.
	t.Setenv("LLM_APP_HOME", filepath.Join(home, ".local"))

	want := filepath.Join(home, ".config", "ggrun", "config")
	if got := Path(); got != want {
		t.Errorf("Path() = %q, want the user's own config at %q", got, want)
	}
}

// An existing $HOME config must win over an app home that has none, so an
// install location change never orphans settings that are already on disk.
func TestPathPrefersAnExistingUserConfigOverAnEmptyAppHome(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("LLM_CONFIG", "")
	t.Setenv("LLM_APP_HOME", filepath.Join(home, ".local"))

	userCfg := filepath.Join(home, ".config", "ggrun", "config")
	if err := os.MkdirAll(filepath.Dir(userCfg), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(userCfg, []byte("LLM_MODEL_DIR=\"/models\"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if got := Path(); got != userCfg {
		t.Errorf("Path() = %q, want the existing user config %q", got, userCfg)
	}
}

// A genuine self-contained install keeps its config beside backends.json.
func TestPathHonoursARealAppHome(t *testing.T) {
	home := t.TempDir()
	appHome := filepath.Join(home, "ggrun")
	t.Setenv("HOME", home)
	t.Setenv("LLM_CONFIG", "")
	t.Setenv("LLM_APP_HOME", appHome)

	if err := os.MkdirAll(filepath.Join(appHome, ".config"), 0o755); err != nil {
		t.Fatal(err)
	}
	manifest := filepath.Join(appHome, ".config", "backends.json")
	if err := os.WriteFile(manifest, []byte("[]"), 0o600); err != nil {
		t.Fatal(err)
	}
	want := filepath.Join(appHome, ".config", "ggrun", "config")
	if got := Path(); got != want {
		t.Errorf("Path() = %q, want the install-local config %q", got, want)
	}
}

// LLM_CONFIG stays an absolute override.
func TestPathRespectsExplicitOverride(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("LLM_CONFIG", "/tmp/explicit-ggrun.conf")
	if got := Path(); got != "/tmp/explicit-ggrun.conf" {
		t.Errorf("Path() = %q, want the explicit override", got)
	}
}

// Under a test runner stdin is a pipe (or /dev/null), never a terminal. Edit
// must refuse before launching $EDITOR: nano against a pipe sprays curses
// output and then dies, and the user is left without the config path.
func TestEditRefusesNonInteractiveTerminal(t *testing.T) {
	t.Setenv("EDITOR", "/bin/true") // would "succeed" instantly if launched
	if err := Edit(); err == nil {
		t.Fatal("Edit succeeded without an interactive terminal; editor guard missing")
	} else {
		msg := err.Error()
		if !strings.Contains(msg, "interactive terminal") {
			t.Errorf("error %q does not mention the interactive-terminal requirement", msg)
		}
		if !strings.Contains(msg, Path()) {
			t.Errorf("error %q does not name the config path %q", msg, Path())
		}
	}
}

func TestSaveLoadKeepsWindowsPathsAcrossRepeatedCycles(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config")
	t.Setenv("LLM_CONFIG", path)
	for _, k := range []string{"LLM_MODEL_DIR", "LLM_CACHE_DIR", "LLM_LOG_DIR", "LLAMA_SERVER"} {
		t.Setenv(k, "")
	}
	cfg := Defaults()
	cfg.ModelDir = `C:\Users\a b\models`
	cfg.CacheDir = `\\server\share\ggrun cache`
	cfg.LogDir = `D:\logs\it's "quoted"`
	cfg.LlamaServer = `C:\Program Files\ggrun\llama-server.exe`
	for cycle := 0; cycle < 4; cycle++ {
		if err := cfg.Save(); err != nil {
			t.Fatalf("cycle %d save: %v", cycle, err)
		}
		loaded, err := Load()
		if err != nil {
			t.Fatalf("cycle %d load: %v", cycle, err)
		}
		for _, got := range []struct{ name, got, want string }{
			{"model dir", loaded.ModelDir, cfg.ModelDir},
			{"cache dir", loaded.CacheDir, cfg.CacheDir},
			{"log dir", loaded.LogDir, cfg.LogDir},
			{"llama server", loaded.LlamaServer, cfg.LlamaServer},
		} {
			if got.got != got.want {
				t.Fatalf("cycle %d %s = %q, want %q", cycle, got.name, got.got, got.want)
			}
		}
		cfg = loaded
	}
	entries, err := os.ReadDir(filepath.Dir(path))
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 1 {
		t.Fatalf("save left extra files behind: %v", entries)
	}
}

func TestUnquoteConfigValueKeepsHandWrittenWindowsPaths(t *testing.T) {
	for _, tc := range []struct{ raw, want string }{
		{`"C:\\Users\\me\\models"`, `C:\Users\me\models`},
		{`"C:\Users\me\models"`, `C:\Users\me\models`},
		{`"C:\new\tools"`, `C:\new\tools`},
		{`'C:\new\tools'`, `C:\new\tools`},
		// Valid Go escapes with another meaning: kept as written (review 2026-10-28).
		{`"E:\2024"`, `E:\2024`},
		{`"D:\123"`, `D:\123`},
		{`"C:\x41dir"`, `C:\x41dir`},
		// What Save writes still decodes.
		{`"E:\\2024"`, `E:\2024`},
		{`"D:\\café\\models"`, `D:\café\models`},
		{`C:\Users\me`, `C:\Users\me`},
		{` "/models" `, `/models`},
		{`"`, ``},
	} {
		if got := unquoteConfigValue(tc.raw); got != tc.want {
			t.Fatalf("unquoteConfigValue(%s) = %q, want %q", tc.raw, got, tc.want)
		}
	}
}

func TestSaveReportsWriteFailureAndKeepsPreviousFile(t *testing.T) {
	dir := t.TempDir()
	blocker := filepath.Join(dir, "not-a-dir")
	if err := os.WriteFile(blocker, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("LLM_CONFIG", filepath.Join(blocker, "config"))
	if err := Defaults().Save(); err == nil {
		t.Fatal("save into a path under a regular file must fail")
	}

	path := filepath.Join(dir, "config")
	t.Setenv("LLM_CONFIG", path)
	if err := os.WriteFile(path, []byte("LLM_PORT=9999\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	cfg := Defaults()
	cfg.Port = -1
	if err := cfg.Save(); err == nil {
		t.Fatal("invalid config must not save")
	}
	data, err := os.ReadFile(path)
	if err != nil || string(data) != "LLM_PORT=9999\n" {
		t.Fatalf("previous config changed: %q, %v", data, err)
	}
	before, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := Defaults().Save(); err != nil {
		t.Fatal(err)
	}
	if info, err := os.Stat(path); err != nil || info.Mode().Perm() != before.Mode().Perm() {
		t.Fatalf("save must keep the existing file mode %v: %v %v", before.Mode(), info, err)
	}
}

// M-02: every config variable has a GGRUN_ spelling that wins over LLM_.
func TestGGRUNAliasesSetConfigAndWin(t *testing.T) {
	for _, k := range EnvKeys {
		t.Setenv(k, "")
		t.Setenv(GGRUNAlias(k), "")
	}
	t.Setenv("LLM_PORT", "9001")
	if got := snapshotEnv()["LLM_PORT"]; got != "9001" {
		t.Fatalf("LLM_PORT alone: %q", got)
	}
	t.Setenv("GGRUN_PORT", "9002")
	if got := snapshotEnv()["LLM_PORT"]; got != "9002" {
		t.Fatalf("GGRUN_PORT must win: %q", got)
	}
	t.Setenv("GGRUN_LLAMA_SERVER", "/opt/llama-server")
	if got := snapshotEnv()["LLAMA_SERVER"]; got != "/opt/llama-server" {
		t.Fatalf("GGRUN_LLAMA_SERVER: %q", got)
	}
	if GGRUNAlias("LLM_MODEL_DIR") != "GGRUN_MODEL_DIR" || GGRUNAlias("LLAMA_SERVER") != "GGRUN_LLAMA_SERVER" {
		t.Fatal("alias spelling")
	}
}

func TestClaudePenaltiesSettingRoundTripsAndValidates(t *testing.T) {
	if got := Defaults().ClaudePenalties; got != DefaultClaudePenalties {
		t.Fatalf("default ClaudePenalties = %q, want %q", got, DefaultClaudePenalties)
	}
	t.Setenv("LLM_CONFIG", filepath.Join(t.TempDir(), "config"))
	for _, mode := range []string{"off", "late", "full"} {
		cfg := Defaults()
		cfg.ClaudePenalties = mode
		if err := cfg.Save(); err != nil {
			t.Fatalf("Save(%s): %v", mode, err)
		}
		got, err := LoadPersisted()
		if err != nil || got.ClaudePenalties != mode {
			t.Fatalf("round trip %s = %q, %v", mode, got.ClaudePenalties, err)
		}
		if !got.IsExplicit("CLAUDE_PENALTIES") {
			t.Errorf("%s: a saved value must read as explicit", mode)
		}
	}
	path := filepath.Join(t.TempDir(), "bad")
	if err := os.WriteFile(path, []byte("LLM_CLAUDE_PENALTIES=heavy\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := loadFile(path, Defaults()); err == nil {
		t.Fatal("loadFile accepted an unknown CLAUDE_PENALTIES value")
	}
	if got, err := NormalizeClaudePenalties(" LATE "); err != nil || got != "late" {
		t.Fatalf("Normalize = %q, %v", got, err)
	}
}

func TestSearchKeysDefaultAutoAndValidate(t *testing.T) {
	cfg := Defaults()
	if cfg.SearchBackend != "auto" || cfg.SearchSearXNGURL != "" {
		t.Fatalf("search defaults: %q %q", cfg.SearchBackend, cfg.SearchSearXNGURL)
	}
	path := filepath.Join(t.TempDir(), "config")
	if err := os.WriteFile(path, []byte("SEARCH_BACKEND=DDG\nSEARCH_SEARXNG_URL=\"http://search.example.org:8888/\"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := loadFile(path, cfg); err != nil {
		t.Fatal(err)
	}
	if cfg.SearchBackend != "ddg" || cfg.SearchSearXNGURL != "http://search.example.org:8888" {
		t.Fatalf("loaded %q %q", cfg.SearchBackend, cfg.SearchSearXNGURL)
	}
	for _, bad := range []string{"SEARCH_BACKEND=google\n", "SEARCH_SEARXNG_URL=search.example.org\n"} {
		if err := os.WriteFile(path, []byte(bad), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := loadFile(path, Defaults()); err == nil {
			t.Fatalf("%q was accepted", bad)
		}
	}
}

func TestNgramStagingKeysDefaultOffAndValidate(t *testing.T) {
	cfg := Defaults()
	if cfg.NgramStaging != NgramStagingOff || cfg.NgramStageDir != "" {
		t.Fatalf("staging defaults: %q %q", cfg.NgramStaging, cfg.NgramStageDir)
	}
	path := filepath.Join(t.TempDir(), "config")
	if err := os.WriteFile(path, []byte("LLM_NGRAM_STAGING=Auto\nNGRAM_STAGE_DIR=\"/fast/stage\"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := loadFile(path, cfg); err != nil {
		t.Fatal(err)
	}
	if cfg.NgramStaging != NgramStagingAuto || cfg.NgramStageDir != "/fast/stage" {
		t.Fatalf("loaded %q %q", cfg.NgramStaging, cfg.NgramStageDir)
	}
	if err := os.WriteFile(path, []byte("NGRAM_STAGING=sometimes\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := loadFile(path, Defaults()); err == nil {
		t.Fatal("an unknown staging mode was accepted")
	}
	for _, mode := range []string{"", "off", "auto", "always"} {
		if _, err := NormalizeNgramStaging(mode); err != nil {
			t.Fatalf("%q: %v", mode, err)
		}
	}
}

func TestAMDGuardKeysDefaultOffAndLoad(t *testing.T) {
	cfg := Defaults()
	if cfg.AMDFanService != "" || cfg.AMDPowerCapW != 0 || cfg.AMDJunctionStopC != 0 || cfg.AMDJunctionCritMarginC != 0 || cfg.AMDMemStopC != 0 {
		t.Fatalf("not off by default: %+v", cfg)
	}
	path := filepath.Join(t.TempDir(), "config")
	load := func(content string) error {
		t.Helper()
		if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
		return loadFile(path, cfg)
	}
	if err := load("AMD_FAN_SERVICE=case-fans\nAMD_POWER_CAP_W=150\nAMD_JUNCTION_STOP_C=90\nAMD_JUNCTION_CRIT_MARGIN_C=12\nAMD_MEM_STOP_C=80\n"); err != nil {
		t.Fatal(err)
	}
	if cfg.AMDFanService != "case-fans" || cfg.AMDPowerCapW != 150 || cfg.AMDJunctionStopC != 90 || cfg.AMDJunctionCritMarginC != 12 || cfg.AMDMemStopC != 80 {
		t.Fatalf("loaded %+v", cfg)
	}
	for _, bad := range []string{"AMD_POWER_CAP_W=-1\n", "AMD_MEM_STOP_C=hot\n"} {
		if load(bad) == nil {
			t.Errorf("%q was accepted", bad)
		}
	}
}

// A config or environment that switches the mixed NVIDIA + AMD mode on is
// refused, naming its branch, and so is the old name of an AMD limit, whatever
// its value and also beside the AMD_ key. The mode's other keys, and the
// switch set to off, are named in one line.
func TestMixedModeKeysAreRefusedOrNamed(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config")
	t.Setenv("LLM_CONFIG", path)
	load := func(content string) (*Config, error) {
		t.Helper()
		if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
		return Load()
	}
	refused := func(content, key, why string) {
		t.Helper()
		_, err := load(content)
		if err == nil || !strings.Contains(err.Error(), key+": ") || !strings.Contains(err.Error(), why) || strings.Contains(err.Error(), "\n") {
			t.Errorf("%q: %v", content, err)
		}
	}
	for _, c := range []struct {
		key, why string
		values   []string
	}{
		{"MIXED_VENDOR_VULKAN", "branch mixed-nvidia-amd", []string{"1", "true"}},
		{"MIXED_JUNCTION_STOP_C", "AMD_JUNCTION_STOP_C only", []string{"80", "0", "hot"}},
		{"MIXED_JUNCTION_CRIT_MARGIN_C", "AMD_JUNCTION_CRIT_MARGIN_C only", []string{"10", "0"}},
		{"MIXED_MEM_STOP_C", "AMD_MEM_STOP_C only", []string{"80", "0"}},
		{"MIXED_POWER_CAP_W", "AMD_POWER_CAP_W only", []string{"150", "0"}},
		{"MIXED_FAN_SERVICE", "AMD_FAN_SERVICE only", []string{"case-fans"}},
	} {
		t.Run(c.key, func(t *testing.T) {
			for _, v := range c.values {
				refused(c.key+"="+v+"\n", c.key, c.why)
				refused("LLM_"+c.key+"=\""+v+"\"\n", c.key, c.why)
				for _, name := range []string{"LLM_" + c.key, "GGRUN_" + c.key} {
					t.Run(name, func(t *testing.T) {
						t.Setenv(name, v)
						refused("", c.key, c.why)
					})
				}
			}
		})
	}
	refused("AMD_MEM_STOP_C=70\nMIXED_MEM_STOP_C=80\n", "MIXED_MEM_STOP_C", "AMD_MEM_STOP_C only")
	// Edit-and-save must not drop the limit from the file.
	if _, err := LoadPersisted(); err == nil {
		t.Error("LoadPersisted read a file with the old name of a limit")
	}

	if cfg, err := load("AMD_MEM_STOP_C=80\n"); err != nil || len(cfg.Notes()) != 0 {
		t.Fatalf("no such key: %v", err)
	}
	t.Setenv("GGRUN_MIXED_QUEUE_HOLD_FILE", "/var/tmp/HOLD")
	cfg, err := load("MIXED_VENDOR_VULKAN=0\nMIXED_CARDS=01:00.0\nMIXED_CARDS=02:00.0\nMIXED_REQUIRE_RAM_OFFLINE=true\nMIXED_RAM_OFFLINE_FIX=fix\nMIXED_RAM_WAIVER_FILE=/var/tmp/waiver\n")
	if err != nil {
		t.Fatal(err)
	}
	const want = "ignored config keys: MIXED_CARDS, MIXED_QUEUE_HOLD_FILE, MIXED_RAM_OFFLINE_FIX, MIXED_RAM_WAIVER_FILE, MIXED_REQUIRE_RAM_OFFLINE, MIXED_VENDOR_VULKAN"
	if got := cfg.Notes(); !slices.Equal(got, []string{want}) {
		t.Errorf("notes %q, want %q", got, want)
	}
}

// A line without a key does not hide the lines after it.
func TestLoadFileLineWithoutKey(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config")
	if err := os.WriteFile(path, []byte("=junk\nAMD_MEM_STOP_C=70\nAMD_JUNCTION_STOP_C=80\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg := Defaults()
	if err := loadFile(path, cfg); err != nil || cfg.AMDMemStopC != 70 || cfg.AMDJunctionStopC != 80 {
		t.Fatalf("%v: mem %d junction %d", err, cfg.AMDMemStopC, cfg.AMDJunctionStopC)
	}
}

func TestServeHangTimeoutDefaultsToAutoAndValidates(t *testing.T) {
	cfg := Defaults()
	if _, auto, err := ParseServeHangTimeout(cfg.ServeHangTimeout); err != nil || !auto {
		t.Fatalf("default %q: auto=%v err=%v", cfg.ServeHangTimeout, auto, err)
	}
	path := filepath.Join(t.TempDir(), "config")
	for _, tc := range []struct {
		value   string
		seconds int
		auto    bool
	}{{"Auto", 0, true}, {"0", 0, false}, {"900", 900, false}} {
		if err := os.WriteFile(path, []byte("SERVE_HANG_TIMEOUT="+tc.value+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		cfg := Defaults()
		if err := loadFile(path, cfg); err != nil {
			t.Fatalf("%q: %v", tc.value, err)
		}
		seconds, auto, err := ParseServeHangTimeout(cfg.ServeHangTimeout)
		if err != nil || seconds != tc.seconds || auto != tc.auto {
			t.Fatalf("%q read as %d auto=%v err=%v", tc.value, seconds, auto, err)
		}
	}
	for _, bad := range []string{"-1", "10m", "never"} {
		if err := os.WriteFile(path, []byte("SERVE_HANG_TIMEOUT="+bad+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := loadFile(path, Defaults()); err == nil {
			t.Fatalf("%q was accepted", bad)
		}
	}
}

func TestReservedGPUKeysDefaultUnsetAndRoundTrip(t *testing.T) {
	const uuid = "GPU-00000000-1111-2222-3333-444444444444"
	path := filepath.Join(t.TempDir(), "config")
	t.Setenv("LLM_CONFIG", path)
	for _, key := range []string{"LLM_RESERVED_GPUS", "GGRUN_RESERVED_GPUS", "LLM_AMD_LLAMA_SERVER", "GGRUN_AMD_LLAMA_SERVER"} {
		t.Setenv(key, "")
	}
	cfg := Defaults()
	if cfg.ReservedGPUs != "" || cfg.AMDLlamaServer != "" {
		t.Fatalf("defaults: %q %q", cfg.ReservedGPUs, cfg.AMDLlamaServer)
	}
	if err := cfg.Save(); err != nil {
		t.Fatal(err)
	}
	if data, err := os.ReadFile(path); err != nil || strings.Contains(string(data), "RESERVED_GPUS") || strings.Contains(string(data), "AMD_LLAMA_SERVER") {
		t.Fatalf("unset keys were written: %v\n%s", err, data)
	}
	cfg.ReservedGPUs, cfg.AMDLlamaServer = uuid+",pci:0000:0a:00.0", "/opt/amd/llama-server"
	if err := cfg.Save(); err != nil {
		t.Fatal(err)
	}
	loaded, err := Load()
	if err != nil || loaded.ReservedGPUs != cfg.ReservedGPUs || loaded.AMDLlamaServer != cfg.AMDLlamaServer {
		t.Fatalf("loaded %q %q, %v", loaded.ReservedGPUs, loaded.AMDLlamaServer, err)
	}
	if show := loaded.Show(); !strings.Contains(show, uuid) || !strings.Contains(show, "/opt/amd/llama-server") {
		t.Fatalf("config show:\n%s", show)
	}
	t.Setenv("LLM_RESERVED_GPUS", "pci:0000:0b:00.0")
	if loaded, err = Load(); err != nil || loaded.ReservedGPUs != "pci:0000:0b:00.0" {
		t.Fatalf("environment: %q, %v", loaded.ReservedGPUs, err)
	}
	// A malformed value is an error: it must never read as "nothing reserved".
	t.Setenv("LLM_RESERVED_GPUS", "0")
	if _, err = Load(); err == nil || !strings.Contains(err.Error(), "RESERVED_GPUS") {
		t.Fatalf("malformed: %v", err)
	}
}

// savedAndLoaded writes cfg to a config file and reads it back.
func savedAndLoaded(t *testing.T, cfg *Config) *Config {
	t.Helper()
	t.Setenv("LLM_CONFIG", filepath.Join(t.TempDir(), "config"))
	if err := cfg.Save(); err != nil {
		t.Fatal(err)
	}
	got, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	return got
}

// A margin set to 0 is a choice and survives a save; an unset one is not.
func TestJunctionMarginZeroIsKept(t *testing.T) {
	cfg := Defaults()
	if savedAndLoaded(t, cfg).AMDJunctionCritMarginZero {
		t.Fatal("an unset margin was saved as 0")
	}
	if err := setConfigValue(cfg, "AMD_JUNCTION_CRIT_MARGIN_C", "0", "test"); err != nil {
		t.Fatal(err)
	}
	if !savedAndLoaded(t, cfg).AMDJunctionCritMarginZero {
		t.Fatal("a margin of 0 was lost by a save")
	}
	// The display tells the choice apart from an unset margin.
	line := regexp.MustCompile(`AMD_JUNCTION_CRIT_MARGIN_C:\s+(\S+)`)
	if unset, zero := line.FindStringSubmatch(Defaults().Show()), line.FindStringSubmatch(cfg.Show()); unset == nil || zero == nil || unset[1] != "(empty)" || zero[1] != "0" {
		t.Fatalf("shown unset %q, set to 0 %q", unset, zero)
	}
}

// PORT_AUTO is on unless switched off, and the switch survives a save.
func TestPortAutoKey(t *testing.T) {
	cfg := Defaults()
	if !savedAndLoaded(t, cfg).PortAuto {
		t.Fatal("PORT_AUTO is off by default")
	}
	if err := setConfigValue(cfg, "LLM_PORT_AUTO", "false", "test"); err != nil {
		t.Fatal(err)
	}
	if savedAndLoaded(t, cfg).PortAuto {
		t.Fatal("LLM_PORT_AUTO=false was lost by a save")
	}
}
