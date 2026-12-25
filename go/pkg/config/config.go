package config

import (
	"bufio"
	"cmp"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/raketenkater/ggrun/pkg/backends"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/websearch"
)

// Config holds ggrun settings with precedence:
// CLI flag > env var > config file > built-in default.
// This is the single source of truth for all user-tunable settings.
type Config struct {
	Port            int    `json:"port"`
	Ctx             string `json:"ctx_size"` // fit, max, or a positive token count
	MaxRestarts     int    `json:"max_restarts"`
	KeepAlive       int    `json:"keep_alive"`
	HealthTimeout   int    `json:"health_timeout"`
	ModelDir        string `json:"model_dir"`
	CacheDir        string `json:"cache_dir"`
	LogDir          string `json:"log_dir"`
	RamBudget       string `json:"ram_budget"`
	RAMLimitPercent int    `json:"ram_limit_percent"` // maximum whole-host RAM use, 1-100
	VRAMHeadroom    string `json:"vram_headroom"`     // VRAM to hold back, e.g. "2G"
	RAMHeadroom     string `json:"ram_headroom"`      // system RAM to hold back, e.g. "8G"
	// CgroupHeadroomMB is how much headroom the measured-footprint cgroup sizing
	// keeps between the backend's measured non-reclaimable footprint and its hard
	// MemoryMax. 0 disables the automatic post-launch re-size (the pre-launch
	// plan-derived ceiling stands).
	CgroupHeadroomMB int    `json:"cgroup_headroom_mb,omitempty"`
	KVPlacement      string `json:"kv_placement"`
	KVQuality        string `json:"kv_quality"`
	SWAFull          bool   `json:"swa_full"`
	AssumeYes        bool   `json:"assume_yes"`
	// AllowLiveMemoryProbe remembers the user's approval for ggrun to run a
	// contained full model load when a backend cannot report complete allocation
	// evidence without one. The guarded result is still cached per launch shape;
	// this setting only removes the repeated consent prompt.
	AllowLiveMemoryProbe bool   `json:"allow_live_memory_probe"`
	Backend              string `json:"backend"`
	LlamaServer          string `json:"llama_server"`
	AppHome              string `json:"app_home"`
	// TuneRounds is read from older config files and kept on save; AI Tune
	// that used it was removed (review D6).
	TuneRounds    int    `json:"tune_rounds"`
	Vision        bool   `json:"vision"`
	Parallel      int    `json:"parallel"`
	Host          string `json:"host"`
	Spec          string `json:"spec"`           // off, auto, draft, eagle3, ngram, ngram-mod, ngram-k4v, mtp
	SupportExpert string `json:"support_expert"` // off, auto (installed-only), on
	SupportOnline bool   `json:"support_online"` // official llama.cpp research only
	SupportModel  string `json:"support_model"`  // optional verified local artifact override
	// ClaudePenalties is the Claude Code mode repetition-penalty policy: off,
	// late (penalties after top-k) or full (llama.cpp default order).
	ClaudePenalties string `json:"claude_penalties"`
	// SearchBackend chooses the built-in web search of Claude Code mode:
	// auto (SearXNG, then DuckDuckGo, then keyless APIs), searxng, ddg, apis
	// or off. SearchSearXNGURL is the SearXNG instance to ask; empty tries
	// SearXNG's stock local address.
	SearchBackend    string `json:"search_backend,omitempty"`
	SearchSearXNGURL string `json:"search_searxng_url,omitempty"`

	// ReservedGPUs are cards a launch without --gpus never uses, as a comma
	// list of GPU UUIDs (GPU-..., as nvidia-smi prints them) and
	// pci:<address>. When only AMD cards are left, such a launch runs on them
	// with AMDLlamaServer, the llama-server for AMD cards. Empty is unset.
	ReservedGPUs   string `json:"reserved_gpus,omitempty"`
	AMDLlamaServer string `json:"amd_llama_server,omitempty"`

	// Checks and temperature stop of a launch on AMD cards. Each card stops at
	// its own critical junction and memory temperature (hwmon temp2_crit,
	// temp3_crit). The stops below only lower that: AMDJunctionStopC and
	// AMDMemStopC as absolute values, AMDJunctionCritMarginC as a distance
	// below the card's critical junction temperature; with both junction stops
	// unset the margin is 10 C, and a margin set to 0
	// (AMDJunctionCritMarginZero) stops at critical. AMDPowerCapW refuses a
	// card whose power cap is above it; AMDFanService is a systemd unit that
	// must be active. Zero or empty is unset.
	AMDFanService          string `json:"amd_fan_service,omitempty"`
	AMDPowerCapW           int    `json:"amd_power_cap_w,omitempty"`
	AMDJunctionStopC       int    `json:"amd_junction_stop_c,omitempty"`
	AMDJunctionCritMarginC int    `json:"amd_junction_crit_margin_c,omitempty"`
	AMDMemStopC            int    `json:"amd_mem_stop_c,omitempty"`
	// PortAuto lets a launch leave a configured or default port that another
	// server holds for the next free one; a typed --port never moves.
	PortAuto bool `json:"port_auto"`

	// AMDJunctionCritMarginZero tells a margin set to 0 from an unset one.
	AMDJunctionCritMarginZero bool `json:"amd_junction_crit_margin_zero,omitempty"`

	// NgramStaging copies a split model's lookup-table shard (n-gram or
	// per-layer embedding table, read row by row) once to a persistent
	// directory on a fast disk and serves it from there: off (default), auto
	// (stage when the source is FUSE or fails a short random-read probe) or
	// always. NgramStageDir is that directory; empty means CacheDir/ngram-stage.
	NgramStaging  string `json:"ngram_staging,omitempty"`
	NgramStageDir string `json:"ngram_stage_dir,omitempty"`

	// ServeHangTimeout is how long a backend may process a request without any
	// slot counter moving before ggrun restarts it: auto (default, from the
	// batch size), a number of seconds, or 0 to turn hang detection off.
	ServeHangTimeout string `json:"serve_hang_timeout,omitempty"`

	// options holds the keys of Options without a field above. A key that is
	// not here, or "", is left to ggrun.
	options map[string]string
	// sources is populated by Load and intentionally not serialized. Keeping
	// provenance next to the merged value lets `config show` report the source
	// of each individual setting rather than guessing from file/env existence.
	sources map[string]string
	// leftover are the keys that are set but not read, notes the lines about
	// wrong values and about saved ones that gave way to a typed flag.
	leftover, notes []string
	inUse           []string // see InUse
}

// DefaultKeys is the display order for config show.
var DefaultKeys = optionKeys("")

// Defaults returns the built-in defaults.
func Defaults() *Config {
	home, _ := os.UserHomeDir()
	return &Config{
		Port:            8081,
		PortAuto:        true,
		Ctx:             "fit",
		MaxRestarts:     5,
		KeepAlive:       0,
		HealthTimeout:   0, // auto
		ModelDir:        filepath.Join(home, "ai_models"),
		CacheDir:        filepath.Join(home, ".cache", "ggrun"),
		LogDir:          "",
		RamBudget:       "",
		RAMLimitPercent: 95,
		VRAMHeadroom:    "",
		RAMHeadroom:     "",
		// The default headroom keeps a correct plan comfortably under its hard
		// ceiling after the post-launch re-size: 4 GiB covers allocator jitter,
		// checkpoint growth, and host staging without being so large that a
		// genuinely oversized plan sneaks under the whole-host clamp. 0 disables
		// the auto re-size (see --cgroup-headroom).
		CgroupHeadroomMB:     4096,
		KVPlacement:          "auto",
		KVQuality:            "auto", // model-aware default: generic models use q8_0; stricter architectures may require f16
		SWAFull:              false,
		AssumeYes:            false,
		AllowLiveMemoryProbe: false,
		Backend:              "",
		LlamaServer:          "",
		AppHome:              "",
		TuneRounds:           8,
		Vision:               false,
		Parallel:             1,
		Host:                 "127.0.0.1",
		Spec:                 "off",
		SupportExpert:        "auto",
		SupportOnline:        false,
		SupportModel:         "",
		ClaudePenalties:      DefaultClaudePenalties,
		SearchBackend:        websearch.BackendAuto,
		NgramStaging:         NgramStagingOff,
		ServeHangTimeout:     ServeHangTimeoutAuto,
		sources:              defaultSources(),
	}
}

// ParseBudgetMB parses a memory budget like "2G", "2048M", or "2048" into MB.
// Returns 0 for empty or unparseable input.
func ParseBudgetMB(s string) int {
	mb, err := ParseBudgetMBStrict(s)
	if err != nil {
		return 0
	}
	return mb
}

// ParseBudgetMBStrict parses a non-negative memory budget like "2G", "2048M",
// or "2048" into MB. Empty means no reservation. It rejects malformed and
// negative values so launch-time safety reservations cannot disappear silently.
func ParseBudgetMBStrict(s string) (int, error) {
	s = strings.TrimSpace(strings.ToUpper(s))
	if s == "" {
		return 0, nil
	}
	mult := 1
	if strings.HasSuffix(s, "G") || strings.HasSuffix(s, "GB") {
		mult = 1024
		s = strings.TrimSuffix(strings.TrimSuffix(s, "GB"), "G")
	} else if strings.HasSuffix(s, "M") || strings.HasSuffix(s, "MB") {
		s = strings.TrimSuffix(strings.TrimSuffix(s, "MB"), "M")
	}
	n, err := strconv.Atoi(strings.TrimSpace(s))
	if err != nil || n < 0 {
		return 0, fmt.Errorf("must be a non-negative memory amount such as 2G or 2048M")
	}
	if n > int(^uint(0)>>1)/mult {
		return 0, fmt.Errorf("memory amount is too large")
	}
	return n * mult, nil
}

// ParsePort validates a TCP port used by the local serving/control endpoints.
func ParsePort(s string) (int, error) {
	n, err := strconv.Atoi(strings.TrimSpace(s))
	if err != nil || n < 1 || n > 65535 {
		return 0, fmt.Errorf("must be an integer from 1 to 65535")
	}
	return n, nil
}

// ParseRAMLimitPercent validates the maximum whole-host RAM utilisation.
func ParseRAMLimitPercent(s string) (int, error) {
	n, err := strconv.Atoi(strings.TrimSpace(s))
	if err != nil || n < 1 || n > 100 {
		return 0, fmt.Errorf("must be an integer from 1 to 100")
	}
	return n, nil
}

func defaultSources() map[string]string {
	sources := make(map[string]string, len(DefaultKeys))
	for _, key := range DefaultKeys {
		sources[key] = "default"
	}
	return sources
}

// IsExplicit reports whether a setting came from the config file or the
// environment instead of a built-in default. Callers use this to distinguish
// policy defaults from values the user deliberately pinned.
func (c *Config) IsExplicit(key string) bool {
	if c == nil || c.sources == nil {
		return false
	}
	key = strings.ToUpper(strings.TrimSpace(key))
	key = strings.TrimPrefix(key, "LLM_")
	source := c.sources[key]
	return source != "" && source != "default"
}

// Path returns the canonical config file path. A self-contained ggrun install
// keeps its config beside backends.json in AppHome()/.config/ rather than in
// $HOME/.config/ggrun.
//
// AppHome() strips a trailing bin directory from the executable's path, so a
// normal OS install at ~/.local/bin/ggrun resolves to an "app home" of
// ~/.local. Claiming that as the config location hid the user's real
// $HOME/.config/ggrun/config: settings appeared to save, and the next launch
// silently used built-in defaults, including the wrong model directory. Worse,
// a repo-local ./ggrun is not in a bin directory and did fall through to $HOME,
// so two builds of the same version disagreed about where settings lived.
//
// An app home is therefore only honoured when it actually holds ggrun state.
// A binary that merely lives in a bin directory does not get to claim one.
func Path() string {
	if p := os.Getenv("LLM_CONFIG"); p != "" {
		return p
	}
	userHome := os.Getenv("HOME")
	if home := backends.AppHome(); home != "" && home != userHome {
		for _, f := range []string{
			filepath.Join(home, ".config", "config"),
			filepath.Join(home, "config", "config"),
			filepath.Join(home, ".config", "ggrun", "config"),
		} {
			if fileExists(f) {
				return f
			}
		}
		// No config there yet: only create one if this really is a ggrun
		// install tree, evidenced by its backend manifest.
		if fileExists(filepath.Join(home, ".config", "backends.json")) {
			return filepath.Join(home, ".config", "ggrun", "config")
		}
	}
	if userHome == "" {
		userHome = "."
	}
	return filepath.Join(userHome, ".config", "ggrun", "config")
}

// Load reads the config file and env vars, returning a merged config.
// Precedence: env var > config file > built-in default.
func Load() (*Config, error) {
	// Snapshot env-set values BEFORE loading file, so env wins.
	envSnapshot := snapshotEnv()

	cfg, err := LoadPersisted()
	if err != nil {
		return nil, err
	}

	// Re-apply env snapshot so env wins over file
	if err := applyEnvSnapshot(cfg, envSnapshot); err != nil {
		return nil, fmt.Errorf("read environment: %w", err)
	}

	// Fill remaining unset keys from defaults (already in cfg)
	return cfg, nil
}

// LoadPersisted reads only the config file over built-in defaults. Edit-and-
// save callers use it so a one-off LLM_* environment override is not written
// into the file as if the user had chosen it.
func LoadPersisted() (*Config, error) {
	cfg := Defaults()

	// Migrate legacy config.sh if needed
	cfgPath := Path()
	if err := migrateLegacyConfig(cfgPath); err != nil {
		return nil, fmt.Errorf("migrate config: %w", err)
	}

	if fileExists(cfgPath) {
		if err := loadFile(cfgPath, cfg); err != nil {
			return nil, fmt.Errorf("load config: %w", err)
		}
	}
	return cfg, nil
}

// EnvKeys are the environment variables that set config values. Each also has
// a GGRUN_ spelling (GGRUN_PORT for LLM_PORT; GGRUN_LLAMA_SERVER for
// LLAMA_SERVER) that wins when both are set; the LLM_ names keep working.
var EnvKeys = optionKeys("LLM_")

// GGRUNAlias is the GGRUN_ spelling of an EnvKeys name.
func GGRUNAlias(key string) string {
	return "GGRUN_" + strings.TrimPrefix(key, "LLM_")
}

func snapshotEnv() map[string]string {
	m := make(map[string]string)
	read := func(name, key string) {
		if m[key] != "" {
			return
		}
		if v := os.Getenv(GGRUNAlias(name)); v != "" {
			m[key] = v
		} else if v := os.Getenv(name); v != "" {
			m[key] = v
		}
	}
	for _, k := range EnvKeys {
		read(k, k)
	}
	for _, kv := range os.Environ() {
		name, _, _ := strings.Cut(kv, "=")
		if prefix, key, _ := strings.Cut(name, "_"); (prefix == "LLM" || prefix == "GGRUN") && strings.HasPrefix(key, leftoverPrefix) {
			read("LLM_"+key, "LLM_"+key)
		}
	}
	return m
}

func applyEnvSnapshot(cfg *Config, snap map[string]string) error {
	for key, val := range snap {
		if err := setConfigValue(cfg, key, val, "env"); err != nil {
			return fmt.Errorf("%s: %w", key, err)
		}
	}
	return nil
}

func loadFile(path string, cfg *Config) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()

	scanner := bufio.NewScanner(f)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		parts := strings.SplitN(line, "=", 2)
		if len(parts) != 2 {
			continue
		}
		key := strings.TrimSpace(parts[0])
		if err := setConfigValue(cfg, key, parts[1], "file"); err != nil {
			return fmt.Errorf("%s: %w", key, err)
		}
	}
	return scanner.Err()
}

// unquoteConfigValue reverses the %q quoting Save writes, so a Windows path
// such as C:\Users\me keeps single backslashes across save/load cycles
// instead of doubling on every save. The decoded value is used only when it is
// exactly what Save would write back: a hand-written "E:\2024" or "D:\123" is
// a valid Go literal with a different meaning, and "C:\new\tools" decodes to
// control characters, so those fall back to plain quote trimming.
func unquoteConfigValue(raw string) string {
	val := strings.TrimSpace(raw)
	if len(val) >= 2 && val[0] == '"' && val[len(val)-1] == '"' {
		if s, err := strconv.Unquote(val); err == nil && utf8.ValidString(s) &&
			!strings.ContainsFunc(s, unicode.IsControl) && strconv.Quote(s) == val {
			return s
		}
	}
	return strings.Trim(val, `"'`)
}

func setConfigValue(cfg *Config, key, raw, source string) error {
	key = strings.TrimPrefix(strings.TrimSpace(key), "LLM_")
	val := unquoteConfigValue(raw)
	if cfg.sources == nil {
		cfg.sources = defaultSources()
	}
	mark := func() { cfg.sources[key] = source }
	o, known := optionByKey(key)
	toAuto := known && strings.EqualFold(val, Auto) && !o.knowsAuto()
	if toAuto {
		val, source = Defaults().value(key), "default"
	}
	if known && slices.Contains(readAsTheyAre, key) {
		if _, err := o.Normalize(val); err != nil {
			note := fmt.Sprintf("%s=%s %v", key, val, err)
			if o.Kind == Switch {
				note += "; it counts as off"
			}
			cfg.notes = append(cfg.notes, note)
		}
	}
	switch key {
	case "PORT":
		n, err := ParsePort(val)
		if err != nil {
			return err
		}
		cfg.Port = n
	case "PORT_AUTO":
		cfg.PortAuto = parseBool(val)
	case "CTX_SIZE":
		if err := cfg.SetCtxValue(val); err != nil {
			return err
		}
	case "MAX_RESTARTS":
		n, err := parseNonNegativeInt(val)
		if err != nil {
			return err
		}
		cfg.MaxRestarts = n
	case "KEEP_ALIVE":
		n, err := parseNonNegativeInt(val)
		if err != nil {
			return err
		}
		cfg.KeepAlive = n
	case "HEALTH_TIMEOUT":
		n, err := parseNonNegativeInt(val)
		if err != nil {
			return err
		}
		cfg.HealthTimeout = n
	case "MODEL_DIR":
		cfg.ModelDir = val
	case "CACHE_DIR":
		cfg.CacheDir = val
	case "LOG_DIR":
		cfg.LogDir = val
	case "RAM_BUDGET":
		if _, err := ParseBudgetMBStrict(val); err != nil {
			return err
		}
		cfg.RamBudget = val
	case "RAM_LIMIT_PERCENT":
		n, err := ParseRAMLimitPercent(val)
		if err != nil {
			return err
		}
		cfg.RAMLimitPercent = n
	case "VRAM_HEADROOM":
		if _, err := ParseBudgetMBStrict(val); err != nil {
			return err
		}
		cfg.VRAMHeadroom = val
	case "RAM_HEADROOM":
		if _, err := ParseBudgetMBStrict(val); err != nil {
			return err
		}
		cfg.RAMHeadroom = val
	case "CGROUP_HEADROOM_MB":
		n, err := parseNonNegativeInt(val)
		if err != nil {
			return err
		}
		cfg.CgroupHeadroomMB = n
	case "KV_PLACEMENT":
		cfg.KVPlacement = val
	case "KV_QUALITY":
		cfg.KVQuality = val
	case "SWA_FULL":
		cfg.SWAFull = parseBool(val)
	case "ASSUME_YES":
		cfg.AssumeYes = parseBool(val)
	case "ALLOW_LIVE_MEMORY_PROBE":
		cfg.AllowLiveMemoryProbe = parseBool(val)
	case "BACKEND":
		cfg.Backend = val
	case "LLAMA_SERVER":
		cfg.LlamaServer = val
	case "APP_HOME":
		cfg.AppHome = val
	case "TUNE_ROUNDS":
		n, err := parseNonNegativeInt(val)
		if err != nil {
			return err
		}
		cfg.TuneRounds = n
	case "VISION":
		cfg.Vision = parseBool(val)
	case "PARALLEL":
		n, err := parseNonNegativeInt(val)
		if err != nil {
			return err
		}
		cfg.Parallel = n
	case "HOST":
		cfg.Host = val
	case "SPEC":
		cfg.Spec = val
	case "SUPPORT_EXPERT":
		mode, err := NormalizeSupportExpert(val)
		if err != nil {
			return err
		}
		cfg.SupportExpert = mode
	case "SUPPORT_ONLINE":
		cfg.SupportOnline = parseBool(val)
	case "SUPPORT_MODEL":
		cfg.SupportModel = val
	case "CLAUDE_PENALTIES":
		mode, err := NormalizeClaudePenalties(val)
		if err != nil {
			return err
		}
		cfg.ClaudePenalties = mode
	case "SEARCH_BACKEND":
		mode, err := websearch.NormalizeBackend(val)
		if err != nil {
			return err
		}
		cfg.SearchBackend = mode
	case "SEARCH_SEARXNG_URL":
		u, err := websearch.NormalizeSearXNGURL(val)
		if err != nil {
			return err
		}
		cfg.SearchSearXNGURL = u
	case "RESERVED_GPUS":
		if _, err := detect.ParseReservedGPUs(val); err != nil {
			return err
		}
		cfg.ReservedGPUs = val
	case "AMD_LLAMA_SERVER":
		cfg.AMDLlamaServer = val
	case "AMD_FAN_SERVICE":
		cfg.AMDFanService = val
	case "AMD_POWER_CAP_W":
		n, err := parseNonNegativeInt(val)
		if err != nil {
			return err
		}
		cfg.AMDPowerCapW = n
	case "AMD_JUNCTION_STOP_C", "AMD_JUNCTION_CRIT_MARGIN_C", "AMD_MEM_STOP_C":
		n, err := parseNonNegativeInt(val)
		if err != nil && !toAuto { // an unset margin has no number: 0 is a choice
			return err
		}
		switch key {
		case "AMD_JUNCTION_STOP_C":
			cfg.AMDJunctionStopC = n
		case "AMD_JUNCTION_CRIT_MARGIN_C":
			cfg.AMDJunctionCritMarginC, cfg.AMDJunctionCritMarginZero = n, n == 0 && !toAuto
		default:
			cfg.AMDMemStopC = n
		}
	case "NGRAM_STAGING":
		mode, err := NormalizeNgramStaging(val)
		if err != nil {
			return err
		}
		cfg.NgramStaging = mode
	case "NGRAM_STAGE_DIR":
		cfg.NgramStageDir = val
	case "SERVE_HANG_TIMEOUT":
		if _, _, err := ParseServeHangTimeout(val); err != nil {
			return err
		}
		cfg.ServeHangTimeout = strings.ToLower(strings.TrimSpace(val))
	default:
		if !known {
			return cfg.leftoverKey(key, val)
		}
		v, err := o.Normalize(val)
		if err != nil { // the key may be older than its meaning: start without it
			cfg.notes = append(cfg.notes, fmt.Sprintf("%s=%s is ignored: it %v", key, val, err))
			return nil
		}
		if cfg.options == nil {
			cfg.options = map[string]string{}
		}
		cfg.options[key] = v
	}
	mark()
	return nil
}

// readAsTheyAre are keys that take a wrong value without an error. They still
// do, so that every file loads, but now a line says what is allowed.
var readAsTheyAre = []string{"PORT_AUTO", "KV_PLACEMENT", "SWA_FULL", "ASSUME_YES", "ALLOW_LIVE_MEMORY_PROBE", "VISION", "SUPPORT_ONLINE"}

// leftoverPrefix starts the keys of the mixed NVIDIA + AMD Vulkan mode, which
// is on the branch mixed-nvidia-amd only.
const leftoverPrefix = "MIXED_"

// renamedLimits are the MIXED_ keys that also limited launches outside the
// mode; each is now read under its AMD_ name only.
var renamedLimits = []string{"FAN_SERVICE", "JUNCTION_CRIT_MARGIN_C", "JUNCTION_STOP_C", "MEM_STOP_C", "POWER_CAP_W"}

// leftoverKey refuses the key that switched the mode on, because a launch
// without the mode would start something else, and the old names of the AMD
// limits, because cards would run without them. It notes every other key that
// is no option.
func (c *Config) leftoverKey(key, val string) error {
	if key == "MIXED_VENDOR_VULKAN" && parseBool(val) {
		return errors.New("the mixed NVIDIA + AMD Vulkan mode is only on the branch mixed-nvidia-amd; remove this key to launch without it")
	}
	if limit, ok := strings.CutPrefix(key, leftoverPrefix); ok && slices.Contains(renamedLimits, limit) {
		return fmt.Errorf("this limit is now read from AMD_%s only; rename the key, otherwise AMD cards run without it", limit)
	}
	if key != "" && !slices.Contains(c.leftover, key) {
		c.leftover = append(c.leftover, key)
	}
	return nil
}

func parseNonNegativeInt(val string) (int, error) {
	n, err := strconv.Atoi(strings.TrimSpace(val))
	if err != nil || n < 0 {
		return 0, fmt.Errorf("must be a non-negative integer")
	}
	return n, nil
}

// SetCtxValue updates the one canonical context representation.
func (c *Config) SetCtxValue(val string) error {
	normalized, err := normalizeCtxValue(val)
	if err != nil {
		return err
	}
	c.Ctx = normalized
	return nil
}

func (c *Config) CtxValue() string {
	if c == nil {
		return "fit"
	}
	value, err := normalizeCtxValue(c.Ctx)
	if err != nil {
		return "fit"
	}
	return value
}

// CtxMode derives the UI mode from the canonical context value.
func (c *Config) CtxMode() string {
	switch c.CtxValue() {
	case "fit":
		return "fit"
	case "max":
		return "max"
	default:
		return "manual"
	}
}

func normalizeCtxValue(val string) (string, error) {
	val = strings.TrimSpace(strings.Trim(val, `"'`))
	switch strings.ToLower(val) {
	case "", "fit", "auto":
		return "fit", nil
	case "max", "native":
		return "max", nil
	default:
		n, err := strconv.Atoi(val)
		if err != nil || n <= 0 {
			return "", fmt.Errorf("context must be fit, max, or a positive token count")
		}
		return strconv.Itoa(n), nil
	}
}

func parseBool(v string) bool {
	v = strings.ToLower(strings.TrimSpace(v))
	return v == "1" || v == "true" || v == "yes" || v == "on"
}

// NormalizeSupportExpert validates the optional in-controller advisor policy.
// Auto never downloads or starts a model proactively: it uses an already
// verified artifact only after deterministic recovery or during an explicit
// calibration window. On makes a missing/incompatible artifact visible as a
// diagnostic; off keeps the controller fully deterministic and offline.
func NormalizeSupportExpert(value string) (string, error) {
	mode := strings.ToLower(strings.TrimSpace(value))
	if mode == "" {
		mode = "auto"
	}
	switch mode {
	case "off", "auto", "on":
		return mode, nil
	default:
		return "", fmt.Errorf("must be off, auto, or on")
	}
}

// ServeHangTimeoutAuto derives the hang timeout from the batch size.
const ServeHangTimeoutAuto = "auto"

// ParseServeHangTimeout reads SERVE_HANG_TIMEOUT: auto (or empty), else
// seconds, where 0 turns hang detection off.
func ParseServeHangTimeout(value string) (seconds int, auto bool, err error) {
	value = strings.ToLower(strings.TrimSpace(value))
	if value == "" || value == ServeHangTimeoutAuto {
		return 0, true, nil
	}
	seconds, err = parseNonNegativeInt(value)
	if err != nil {
		return 0, false, fmt.Errorf("must be %q or a number of seconds (0 turns it off)", ServeHangTimeoutAuto)
	}
	return seconds, false, nil
}

// Lookup-table staging modes (NGRAM_STAGING).
const (
	NgramStagingOff    = "off"
	NgramStagingAuto   = "auto"
	NgramStagingAlways = "always"
)

// NormalizeNgramStaging validates a lookup-table staging mode. Empty means off.
func NormalizeNgramStaging(value string) (string, error) {
	mode := strings.ToLower(strings.TrimSpace(value))
	switch mode {
	case "", NgramStagingOff:
		return NgramStagingOff, nil
	case NgramStagingAuto, NgramStagingAlways:
		return mode, nil
	default:
		return "", fmt.Errorf("must be off, auto, or always")
	}
}

// DefaultClaudePenalties is the built-in Claude Code mode penalty policy. It is
// the single place to change the default: "off" sends neutral penalty values,
// "late" applies repeat 1.05 to the top-k candidates only (about 2.2 ms/token
// cheaper on a 248k vocabulary than the full-vocabulary pass), and "full" is the
// llama.cpp default order with presence 1.0. Off is the default because in live
// W1 runs a repeat penalty broke GLM-4.7-Flash's tool calls in either order
// (0 of 12 passed against 10 of 12 without it), while only a loop-prone 4B
// dense model was helped by it.
const DefaultClaudePenalties = "off"

// NormalizeClaudePenalties validates a Claude Code penalty policy. Empty means
// the built-in default.
func NormalizeClaudePenalties(value string) (string, error) {
	mode := strings.ToLower(strings.TrimSpace(value))
	if mode == "" {
		mode = DefaultClaudePenalties
	}
	switch mode {
	case "off", "late", "full":
		return mode, nil
	default:
		return "", fmt.Errorf("must be off, late, or full")
	}
}

// Save writes the config to the canonical config file.
func (c *Config) Save() error {
	if _, err := ParsePort(strconv.Itoa(c.Port)); err != nil {
		return fmt.Errorf("PORT: %w", err)
	}
	ctx, err := normalizeCtxValue(c.Ctx)
	if err != nil {
		return fmt.Errorf("CTX_SIZE: %w", err)
	}
	c.Ctx = ctx
	for _, budget := range []struct {
		key, value string
	}{
		{"RAM_BUDGET", c.RamBudget},
		{"VRAM_HEADROOM", c.VRAMHeadroom},
		{"RAM_HEADROOM", c.RAMHeadroom},
	} {
		if _, err := ParseBudgetMBStrict(budget.value); err != nil {
			return fmt.Errorf("%s: %w", budget.key, err)
		}
	}
	if c.CgroupHeadroomMB < 0 {
		return fmt.Errorf("CGROUP_HEADROOM_MB: must be a non-negative integer")
	}
	for _, numeric := range []struct {
		key string
		val int
	}{
		{"MAX_RESTARTS", c.MaxRestarts}, {"KEEP_ALIVE", c.KeepAlive},
		{"HEALTH_TIMEOUT", c.HealthTimeout}, {"TUNE_ROUNDS", c.TuneRounds},
		{"PARALLEL", c.Parallel},
	} {
		if numeric.val < 0 {
			return fmt.Errorf("%s: must be a non-negative integer", numeric.key)
		}
	}
	if _, err := ParseRAMLimitPercent(strconv.Itoa(c.RAMLimitPercent)); err != nil {
		return fmt.Errorf("RAM_LIMIT_PERCENT: %w", err)
	}
	supportMode, err := NormalizeSupportExpert(c.SupportExpert)
	if err != nil {
		return fmt.Errorf("SUPPORT_EXPERT: %w", err)
	}
	c.SupportExpert = supportMode
	penalties, err := NormalizeClaudePenalties(c.ClaudePenalties)
	if err != nil {
		return fmt.Errorf("CLAUDE_PENALTIES: %w", err)
	}
	c.ClaudePenalties = penalties
	var b strings.Builder
	b.WriteString(fileHeader)
	fmt.Fprintf(&b, "LLM_PORT=%d\n", c.Port)
	fmt.Fprintf(&b, "LLM_CTX_SIZE=%q\n", c.CtxValue())
	fmt.Fprintf(&b, "LLM_MAX_RESTARTS=%d\n", c.MaxRestarts)
	fmt.Fprintf(&b, "LLM_KEEP_ALIVE=%d\n", c.KeepAlive)
	fmt.Fprintf(&b, "LLM_HEALTH_TIMEOUT=%d\n", c.HealthTimeout)
	fmt.Fprintf(&b, "LLM_MODEL_DIR=%q\n", c.ModelDir)
	fmt.Fprintf(&b, "LLM_CACHE_DIR=%q\n", c.CacheDir)
	fmt.Fprintf(&b, "LLM_LOG_DIR=%q\n", c.LogDir)
	fmt.Fprintf(&b, "LLM_RAM_BUDGET=%q\n", c.RamBudget)
	fmt.Fprintf(&b, "LLM_RAM_LIMIT_PERCENT=%d\n", c.RAMLimitPercent)
	fmt.Fprintf(&b, "LLM_VRAM_HEADROOM=%q\n", c.VRAMHeadroom)
	fmt.Fprintf(&b, "LLM_RAM_HEADROOM=%q\n", c.RAMHeadroom)
	fmt.Fprintf(&b, "LLM_CGROUP_HEADROOM_MB=%d\n", c.CgroupHeadroomMB)
	fmt.Fprintf(&b, "LLM_KV_PLACEMENT=%q\n", c.KVPlacement)
	fmt.Fprintf(&b, "LLM_KV_QUALITY=%q\n", c.KVQuality)
	fmt.Fprintf(&b, "LLM_SWA_FULL=%v\n", c.SWAFull)
	fmt.Fprintf(&b, "LLM_ASSUME_YES=%v\n", c.AssumeYes)
	fmt.Fprintf(&b, "LLM_ALLOW_LIVE_MEMORY_PROBE=%v\n", c.AllowLiveMemoryProbe)
	fmt.Fprintf(&b, "LLM_BACKEND=%q\n", c.Backend)
	fmt.Fprintf(&b, "LLAMA_SERVER=%q\n", c.LlamaServer)
	fmt.Fprintf(&b, "LLM_APP_HOME=%q\n", c.AppHome)
	fmt.Fprintf(&b, "LLM_TUNE_ROUNDS=%d\n", c.TuneRounds)
	fmt.Fprintf(&b, "LLM_VISION=%v\n", c.Vision)
	fmt.Fprintf(&b, "LLM_PARALLEL=%d\n", c.Parallel)
	fmt.Fprintf(&b, "LLM_HOST=%q\n", c.Host)
	fmt.Fprintf(&b, "LLM_SPEC=%q\n", c.Spec)
	fmt.Fprintf(&b, "LLM_SUPPORT_EXPERT=%q\n", c.SupportExpert)
	fmt.Fprintf(&b, "LLM_SUPPORT_ONLINE=%v\n", c.SupportOnline)
	fmt.Fprintf(&b, "LLM_SUPPORT_MODEL=%q\n", c.SupportModel)
	fmt.Fprintf(&b, "LLM_CLAUDE_PENALTIES=%q\n", c.ClaudePenalties)
	if c.SearchBackend != "" && c.SearchBackend != websearch.BackendAuto {
		fmt.Fprintf(&b, "LLM_SEARCH_BACKEND=%q\n", c.SearchBackend)
	}
	if c.SearchSearXNGURL != "" {
		fmt.Fprintf(&b, "LLM_SEARCH_SEARXNG_URL=%q\n", c.SearchSearXNGURL)
	}
	// The AMD and staging keys and the reserved cards are written
	// only when set, so a config file that never used them keeps its shape.
	for _, kv := range []struct {
		key string
		set bool
		val string
	}{
		{"LLM_RESERVED_GPUS", c.ReservedGPUs != "", strconv.Quote(c.ReservedGPUs)},
		{"LLM_AMD_LLAMA_SERVER", c.AMDLlamaServer != "", strconv.Quote(c.AMDLlamaServer)},
		{"LLM_AMD_FAN_SERVICE", c.AMDFanService != "", strconv.Quote(c.AMDFanService)},
		{"LLM_AMD_POWER_CAP_W", c.AMDPowerCapW > 0, strconv.Itoa(c.AMDPowerCapW)},
		{"LLM_AMD_JUNCTION_STOP_C", c.AMDJunctionStopC > 0, strconv.Itoa(c.AMDJunctionStopC)},
		{"LLM_AMD_JUNCTION_CRIT_MARGIN_C", c.AMDJunctionCritMarginC > 0 || c.AMDJunctionCritMarginZero, strconv.Itoa(c.AMDJunctionCritMarginC)},
		{"LLM_AMD_MEM_STOP_C", c.AMDMemStopC > 0, strconv.Itoa(c.AMDMemStopC)},
		{"LLM_NGRAM_STAGING", c.NgramStaging != "" && c.NgramStaging != NgramStagingOff, strconv.Quote(c.NgramStaging)},
		{"LLM_NGRAM_STAGE_DIR", c.NgramStageDir != "", strconv.Quote(c.NgramStageDir)},
		{"LLM_PORT_AUTO", !c.PortAuto, "false"},
		{"LLM_SERVE_HANG_TIMEOUT", c.ServeHangTimeout != "" && c.ServeHangTimeout != ServeHangTimeoutAuto, c.ServeHangTimeout},
	} {
		if kv.set {
			fmt.Fprintf(&b, "%s=%s\n", kv.key, kv.val)
		}
	}
	for _, o := range Options {
		if v := c.options[o.Key]; v != "" {
			b.WriteString(o.line(v))
		}
	}
	return writeConfigFile(Path(), []byte(b.String()))
}

const fileHeader = "# ggrun configuration\n# Precedence: CLI flag > env var > this file > built-in default\n"

// SaveOption checks a value for a key of Options and writes it into the config
// file; auto takes the key out of it. Every other line of the file stays as it
// is. The errors do not repeat the value of a key they do not know: it can be a
// secret.
func SaveOption(key, value string) error {
	key = strings.TrimPrefix(strings.ToUpper(strings.TrimSpace(key)), "LLM_")
	o, known := findOption(func(o Option) bool {
		return o.Name == strings.ToLower(strings.ReplaceAll(key, "_", "-")) || o.Key == key && key != ""
	})
	switch {
	case !known:
		return fmt.Errorf("%s is no setting; ggrun config lists them", key)
	case o.Key == "":
		return fmt.Errorf("%s is not saved: %s", key, cmp.Or(o.NoKey, o.Exception))
	}
	cfg := Defaults()
	if err := cfg.SetOption(o.Key, value, "file"); err != nil {
		return fmt.Errorf("%s: %w", o.Key, err)
	}
	saved := cfg.value(o.Key)
	if full, err := filepath.Abs(saved); o.Kind == File && err == nil {
		saved = full // a relative one would name another file in another folder
	}
	line := o.line(saved)
	if value = strings.TrimSpace(value); value == "" || strings.EqualFold(value, Auto) && !o.autoIsAMode() {
		line = ""
	}

	path := Path()
	if err := migrateLegacyConfig(path); err != nil {
		return fmt.Errorf("migrate config: %w", err)
	}
	old, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		old = []byte(fileHeader)
	} else if err != nil {
		return err
	}
	var b strings.Builder
	for _, l := range strings.SplitAfter(string(old), "\n") {
		name, _, set := strings.Cut(l, "=")
		if !set || strings.TrimPrefix(strings.TrimSpace(name), "LLM_") != o.Key {
			b.WriteString(l)
			continue
		}
		b.WriteString(line) // where the key stood first; a further line of it would win
		line = ""
	}
	if line != "" {
		if s := b.String(); s != "" && !strings.HasSuffix(s, "\n") {
			b.WriteString("\n")
		}
		b.WriteString(line)
	}
	if b.String() == string(old) {
		return nil
	}
	return writeConfigFile(path, []byte(b.String()))
}

// writeConfigFile replaces path atomically: a crash or full disk mid-save
// leaves the previous config intact instead of a truncated file.
func writeConfigFile(path string, data []byte) error {
	if resolved, err := filepath.EvalSymlinks(path); err == nil {
		path = resolved
	}
	mode := os.FileMode(0o644)
	if info, err := os.Stat(path); err == nil {
		mode = info.Mode().Perm()
	}
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, ".config-*.tmp")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	defer os.Remove(tmpName)
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Chmod(tmpName, mode); err != nil {
		return err
	}
	return os.Rename(tmpName, path)
}

// value is a setting as the config file spells it.
func (c *Config) value(key string) string {
	switch key {
	case "PORT":
		return strconv.Itoa(c.Port)
	case "CTX_SIZE":
		return c.CtxValue()
	case "MAX_RESTARTS":
		return strconv.Itoa(c.MaxRestarts)
	case "KEEP_ALIVE":
		return strconv.Itoa(c.KeepAlive)
	case "HEALTH_TIMEOUT":
		return strconv.Itoa(c.HealthTimeout)
	case "MODEL_DIR":
		return c.ModelDir
	case "CACHE_DIR":
		return c.CacheDir
	case "LOG_DIR":
		return c.LogDir
	case "RAM_BUDGET":
		return c.RamBudget
	case "RAM_LIMIT_PERCENT":
		return strconv.Itoa(c.RAMLimitPercent)
	case "VRAM_HEADROOM":
		return c.VRAMHeadroom
	case "RAM_HEADROOM":
		return c.RAMHeadroom
	case "CGROUP_HEADROOM_MB":
		return strconv.Itoa(c.CgroupHeadroomMB)
	case "KV_PLACEMENT":
		return c.KVPlacement
	case "KV_QUALITY":
		return c.KVQuality
	case "SWA_FULL":
		return strconv.FormatBool(c.SWAFull)
	case "ASSUME_YES":
		return strconv.FormatBool(c.AssumeYes)
	case "ALLOW_LIVE_MEMORY_PROBE":
		return strconv.FormatBool(c.AllowLiveMemoryProbe)
	case "BACKEND":
		return c.Backend
	case "LLAMA_SERVER":
		return c.LlamaServer
	case "APP_HOME":
		return c.AppHome
	case "TUNE_ROUNDS":
		return strconv.Itoa(c.TuneRounds)
	case "VISION":
		return strconv.FormatBool(c.Vision)
	case "PARALLEL":
		return strconv.Itoa(c.Parallel)
	case "HOST":
		return c.Host
	case "SPEC":
		return c.Spec
	case "SUPPORT_EXPERT":
		return c.SupportExpert
	case "SUPPORT_ONLINE":
		return strconv.FormatBool(c.SupportOnline)
	case "SUPPORT_MODEL":
		return c.SupportModel
	case "CLAUDE_PENALTIES":
		return c.ClaudePenalties
	case "SEARCH_BACKEND":
		return c.SearchBackend
	case "SEARCH_SEARXNG_URL":
		return c.SearchSearXNGURL
	case "RESERVED_GPUS":
		return c.ReservedGPUs
	case "AMD_LLAMA_SERVER":
		return c.AMDLlamaServer
	case "AMD_FAN_SERVICE":
		return c.AMDFanService
	case "AMD_POWER_CAP_W":
		return strconv.Itoa(c.AMDPowerCapW)
	case "AMD_JUNCTION_STOP_C":
		return strconv.Itoa(c.AMDJunctionStopC)
	case "AMD_JUNCTION_CRIT_MARGIN_C":
		// Unset means the built-in margin; 0 switches it off.
		if c.AMDJunctionCritMarginC == 0 && !c.AMDJunctionCritMarginZero {
			return ""
		}
		return strconv.Itoa(c.AMDJunctionCritMarginC)
	case "AMD_MEM_STOP_C":
		return strconv.Itoa(c.AMDMemStopC)
	case "NGRAM_STAGING":
		return c.NgramStaging
	case "NGRAM_STAGE_DIR":
		return c.NgramStageDir
	case "SERVE_HANG_TIMEOUT":
		return c.ServeHangTimeout
	case "PORT_AUTO":
		return strconv.FormatBool(c.PortAuto)
	default: // no field of its own
		return cmp.Or(c.options[key], Auto)
	}
}

// Show prints every setting: the user's value and where it comes from, or auto
// with what ggrun does.
func (c *Config) Show() string {
	var b strings.Builder
	b.WriteString("ggrun configuration\n")
	b.WriteString("═══════════════════════\n\n")
	for _, o := range Options {
		if o.Key == "" {
			continue
		}
		val, source := c.value(o.Key), cmp.Or(c.sources[o.Key], "default")
		if !c.isSet(o.Key) {
			source = "default"
			if !o.autoIsAMode() {
				does := o.Automatic
				if o.Group == "Folders" {
					does = cmp.Or(val, does)
				}
				val = strings.TrimSuffix(Auto+": "+does, ": ")
			}
		}
		b.WriteString(fmt.Sprintf("  %-28s %-20s (%s)\n", o.Key+":", val, source))
	}
	return b.String()
}

// Edit opens the config file in the user's preferred editor. Without an
// interactive terminal it refuses up front: a curses editor launched against a
// pipe sprays escape sequences and then dies confusingly, and the caller cannot
// tell the user where the config actually lives.
func Edit() error {
	path := Path()
	if !stdinIsTerminal() {
		return fmt.Errorf("config edit needs an interactive terminal; edit %s directly", path)
	}
	if !fileExists(path) {
		cfg := Defaults()
		if err := cfg.Save(); err != nil {
			return err
		}
	}
	editor := os.Getenv("EDITOR")
	if editor == "" {
		editor = os.Getenv("VISUAL")
	}
	if editor == "" {
		if _, err := exec.LookPath("nano"); err == nil {
			editor = "nano"
		} else {
			editor = "vi"
		}
	}
	cmd := exec.Command(editor, path)
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	if err := cmd.Run(); err != nil {
		return err
	}
	if _, err := Load(); err != nil {
		return fmt.Errorf("configuration saved but is invalid: %w", err)
	}
	return nil
}

// stdinIsTerminal reports whether standard input is a terminal the editor could
// actually run on. The ModeCharDevice test alone is not enough: /dev/null is a
// character device too, and redirecting from it is exactly what a scripted run
// does. On Linux the fd's target names the device, which separates a real tty
// from /dev/null; elsewhere fall back to the mode test.
func stdinIsTerminal() bool {
	info, err := os.Stdin.Stat()
	if err != nil {
		return false
	}
	if info.Mode()&os.ModeCharDevice == 0 {
		return false // pipe or regular file: certainly not interactive
	}
	if target, err := os.Readlink("/proc/self/fd/0"); err == nil {
		return strings.HasPrefix(target, "/dev/pts/") ||
			strings.HasPrefix(target, "/dev/tty") ||
			strings.HasPrefix(target, "/dev/console")
	}
	return true
}

// Reset removes the config file (with backup).
func Reset() error {
	path := Path()
	if !fileExists(path) {
		return fmt.Errorf("no config file to reset")
	}
	backup := path + ".bak." + strconv.FormatInt(timeNow().Unix(), 10)
	if err := os.Rename(path, backup); err != nil {
		return err
	}
	return nil
}

// migrateLegacyConfig collapses legacy config.sh into the canonical config file.
func migrateLegacyConfig(canonical string) error {
	if strings.HasSuffix(canonical, ".sh") {
		return nil // already pointing at legacy
	}
	legacy := canonical + ".sh"
	if !fileExists(legacy) {
		return nil
	}
	if !fileExists(canonical) {
		return os.Rename(legacy, canonical)
	}
	// Both exist: merge (legacy values historically won)
	cfg := Defaults()
	if err := loadFile(canonical, cfg); err != nil {
		return fmt.Errorf("read canonical config: %w", err)
	}
	if err := loadFile(legacy, cfg); err != nil {
		return fmt.Errorf("read legacy config: %w", err)
	}
	if err := cfg.Save(); err != nil {
		return err
	}
	backup := legacy + ".bak." + strconv.FormatInt(timeNow().Unix(), 10)
	os.Rename(legacy, backup)
	return nil
}

func fileExists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}

var timeNow = func() time.Time { return time.Now() }
