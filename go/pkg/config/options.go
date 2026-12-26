package config

import (
	"cmp"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
)

// Kind is the type of an option's value.
type Kind int

const (
	Switch Kind = iota // on or off
	Choice             // one of Values
	Number             // a whole number, Min or more
	Size               // a memory amount such as 8G
	File               // a file or folder, saved with its full path
	Text
)

// Route says who reads an option's flag.
type Route int

const (
	Planned    Route = iota // parseLaunchArgs
	PassedOn                // llama-server; ggrun hands the flag on
	FromConfig              // MergeArgs, which sets the value in the launch's Config
)

// Screen is where the terminal interface shows an option.
type Screen int

const (
	NoScreen        Screen = iota
	SettingsScreen         // saved in the config file
	LaunchScreen           // the page of one model, for one launch
	AdvancedScreen         // saved in the config file; its rows are built from Options
	OneLaunchScreen        // behind LaunchScreen, for one launch; its rows are built from Options
)

// Auto leaves an option to ggrun, in every place where it can be set.
const Auto = "auto"

// Option is one value ggrun chooses unless the user sets it. A flag wins over
// the config file, the config file over the automatic value.
type Option struct {
	Name  string
	Group string
	Label string // in the terminal interface
	Help  string // one line: what the option does
	More  string // further lines for the help of the command line
	// Automatic says in a few words what ggrun does while the option is not set.
	Automatic string

	Kind Kind
	// Values of a Choice. Auto is listed where the reader of the flag or key
	// knows the word itself; everywhere else it means "not set".
	Values []string
	Min    int // of a Number

	// Flags are the spellings on the command line, the documented one first.
	// NoValue are the spellings that turn the option off.
	Flags, NoValue []string
	Key            string // in the config file, without LLM_
	Screen         Screen
	Route          Route
	// Unplanned: ggrun makes its plan without looking at the value.
	Unplanned bool
	// NoKey is why the option has no config key.
	NoKey string
	// Exception is why the option will not be offered everywhere: it is a
	// measured fact, a fixed safety limit or no part of a launch.
	Exception string
}

// Why a value belongs to one launch only.
const (
	fitsOneModel     = "it fits one model; a saved value would hit every one"
	placesEveryModel = "a saved value would hit every model and keep the card planner from every MoE model on AMD cards"
)

// Options is the one list of what can be set. The command line, the config
// file and the terminal interface are read from it. Each has a flag, a config
// key or NoKey, and a row, or it has an Exception.
var Options = []Option{
	{Name: "gpus", Group: "Cards and layout", Label: "Cards", Kind: Text, Automatic: "all free cards",
		Help: "cards to use: 0,1 or amd:<n>, pci:<address>", Flags: []string{"--gpus", "-gpus"}, NoKey: "RESERVED_GPUS is its saved form", Screen: OneLaunchScreen},
	{Name: "reserved-gpus", Group: "Cards and layout", Label: "Reserved cards", Kind: Text, Automatic: "none",
		Help: "cards a launch without --gpus never uses: GPU UUIDs and pci:<address>", Flags: []string{"--reserved-gpus"}, Key: "RESERVED_GPUS", Screen: AdvancedScreen, Route: FromConfig},
	{Name: "cpu", Group: "Cards and layout", Label: "CPU only", Kind: Switch, Automatic: "off when a GPU is found",
		Help: "use no GPU", Flags: []string{"--cpu", "-cpu"}, Key: "CPU_ONLY", Screen: AdvancedScreen},
	{Name: "planner", Group: "Cards and layout", Label: "Planner", Kind: Choice, Values: []string{"subset", "general"}, Automatic: "subset for MoE models on AMD cards",
		Help: "subset picks as few cards as hold the model, general spreads it over all", Flags: []string{"--planner"}, Key: "PLANNER", Screen: AdvancedScreen, Route: FromConfig},
	{Name: "planner-layout", Group: "Cards and layout", Label: "Number of cards", Kind: Text, Automatic: "the fastest saved layout, else the fewest cards that fit",
		Help: "split mode and card count of the subset planner, e.g. layer:4", Flags: []string{"--planner-layout"}, Key: "PLANNER_LAYOUT", Screen: AdvancedScreen, Route: FromConfig},
	{Name: "tensor-split", Group: "Cards and layout", Label: "Layer split", Kind: Text, Automatic: "by the free memory of the cards",
		Help: "share of the layers per card, e.g. 3,1", Flags: []string{"--tensor-split", "-ts"}, NoKey: placesEveryModel, Screen: OneLaunchScreen, Route: PassedOn, Unplanned: true},
	{Name: "split-mode", Group: "Cards and layout", Label: "Split mode", Kind: Choice, Values: []string{"none", "layer", "row", "tensor"}, Automatic: "whole layers",
		Help: "how the model is divided between cards", Flags: []string{"--split-mode", "-sm"}, NoKey: placesEveryModel, Screen: OneLaunchScreen, Route: PassedOn, Unplanned: true},
	{Name: "override-tensor", Group: "Cards and layout", Label: "Tensor placement", Kind: Text, Automatic: "MoE experts where they fit",
		Help: "<tensor pattern>=<device>, comma separated", Flags: []string{"--override-tensor", "-ot"}, NoKey: placesEveryModel, Screen: OneLaunchScreen, Route: PassedOn, Unplanned: true},
	{Name: "gpu-layers", Group: "Cards and layout", Label: "Layers on GPU", Kind: Text, Values: []string{Auto}, Automatic: "all, or what the backend fits",
		Help: "number of layers kept in GPU memory", Flags: []string{"--gpu-layers", "-ngl", "--n-gpu-layers"}, NoKey: placesEveryModel, Screen: OneLaunchScreen, Route: PassedOn, Unplanned: true},
	{Name: "main-gpu", Group: "Cards and layout", Label: "Main card", Kind: Number, Automatic: "chosen by the planner",
		Help: "card for the parts that are not divided", Flags: []string{"--main-gpu", "-mg"}, NoKey: placesEveryModel, Screen: OneLaunchScreen, Route: PassedOn, Unplanned: true},
	{Name: "device", Group: "Cards and layout", Label: "Server devices", Kind: Text, Automatic: "the planned cards",
		Help: "device names as the server lists them", Flags: []string{"--device", "-dev"}, NoKey: placesEveryModel, Screen: OneLaunchScreen, Route: PassedOn, Unplanned: true},
	{Name: "n-cpu-moe", Group: "Cards and layout", Label: "MoE layers in RAM", Kind: Number, Automatic: "what does not fit the cards",
		Help: "keep the experts of the first N layers in RAM", Flags: []string{"--n-cpu-moe", "-ncmoe"}, NoKey: placesEveryModel, Screen: OneLaunchScreen, Route: PassedOn, Unplanned: true},
	{Name: "cpu-moe", Group: "Cards and layout", Label: "All experts in RAM", Kind: Switch, Automatic: "off",
		Help: "keep the experts of every layer in RAM", Flags: []string{"--cpu-moe", "-cmoe"}, NoKey: placesEveryModel, Screen: OneLaunchScreen, Route: PassedOn, Unplanned: true},
	{Name: "op-offload", Group: "Cards and layout", Label: "Compute RAM parts on GPU", Kind: Switch, Automatic: "as the backend does by default",
		Help: "copy work on weights in RAM to a GPU", Flags: []string{"--op-offload"}, NoValue: []string{"--no-op-offload"}, Key: "OP_OFFLOAD", Screen: AdvancedScreen, Route: PassedOn},
	{Name: "cpu-range", Group: "Cards and layout", Label: "CPU cores for experts", Kind: Text, Automatic: "the physical cores",
		Help: "CPU numbers the server may use, e.g. 0-15", Flags: []string{"--cpu-range", "-Cr"}, Key: "CPU_RANGE", Screen: AdvancedScreen, Route: PassedOn, Unplanned: true},

	{Name: "ctx-size", Group: "Context and cache", Label: "Context", Kind: Text, Values: []string{Auto}, Automatic: "the largest the GPUs hold, --ctx-min at least where possible",
		Help: "fit, max or a number of tokens", Flags: []string{"--ctx-size", "--ctx", "-ctx", "-c"}, Key: "CTX_SIZE", Screen: SettingsScreen},
	{Name: "ctx-min", Group: "Context and cache", Label: "Smallest automatic context", Kind: Number, Min: 1, Automatic: "204800, or the model's own limit",
		Help: "tokens an automatic context gives each agent at least, if this computer holds them", Flags: []string{"--ctx-min"}, Key: "CTX_MIN", Screen: AdvancedScreen,
		More: "Claude Code needs 24576 for its own prompt: where ggrun chooses the number of requests, less counts as that."},
	{Name: "kv-placement", Group: "Context and cache", Label: "KV placement", Kind: Choice, Values: []string{Auto, "gpu", "cpu"}, Automatic: "the GPUs as long as they hold it, else RAM",
		Help: "where the context cache lives", Flags: []string{"--kv-placement", "--kv", "-kv"}, Key: "KV_PLACEMENT", Screen: SettingsScreen},
	{Name: "kv-quality", Group: "Context and cache", Label: "KV quality", Kind: Text, Values: []string{Auto}, Automatic: "q8_0 for most models, smaller when the context needs it",
		Help:  "high, mid, low or an exact llama.cpp type such as q5_1",
		Flags: []string{"--kv-quality", "-kv-quality", "--cache-type-k", "-ctk", "--cache-type-v", "-ctv"}, Key: "KV_QUALITY", Screen: SettingsScreen},
	{Name: "kv-type-v", Group: "Context and cache", Label: "Another type for V than for K",
		Exception: "the planner sizes K and V as one pair and refuses a mixed one"},
	{Name: "kv-type-rule", Group: "Context and cache", Label: "Cache type a model needs",
		Exception: "a measured fact: some models compute wrong with other types; the launch says when it changes the type"},
	{Name: "swa-full", Group: "Context and cache", Label: "Full SWA cache", Kind: Switch, Automatic: "off",
		Help: "keep the whole sliding-window cache for more prompt-cache hits", Flags: []string{"--swa-full"}, NoValue: []string{"--no-swa-full"}, Key: "SWA_FULL", Screen: SettingsScreen},
	{Name: "parallel", Group: "Context and cache", Label: "Parallel", Kind: Number, Min: 1, Automatic: "1, up to 4 for Claude Code",
		Help: "requests served at the same time", Flags: []string{"--parallel", "-np"}, Key: "PARALLEL", Screen: SettingsScreen,
		More: "Claude Code mode treats a saved 1 as no choice and lowers a larger saved number until each request has --ctx-min tokens; a typed number is kept."},
	{Name: "flash-attn", Group: "Context and cache", Label: "Flash attention", Kind: Choice, Values: []string{Auto, "on", "off"}, Automatic: "on, unless the cache is in RAM",
		Help: "faster attention with less memory; off needs an uncompressed cache", Flags: []string{"--flash-attn", "-fa"}, Key: "FLASH_ATTN", Screen: AdvancedScreen, Route: PassedOn},
	{Name: "context-shift", Group: "Context and cache", Label: "Context shift", Kind: Switch, Automatic: "off where the backend allows it",
		Help: "drop the oldest part of a full context instead of an error", Flags: []string{"--context-shift"}, NoValue: []string{"--no-context-shift"}, Key: "CONTEXT_SHIFT", Screen: AdvancedScreen, Route: PassedOn, Unplanned: true},
	{Name: "kv-offload", Group: "Context and cache", Label: "Cache offload", Kind: Switch, Automatic: "follows KV placement",
		Help: "the server's own switch for the cache on the GPU", Flags: []string{"--kv-offload", "-kvo"}, NoValue: []string{"--no-kv-offload", "-nkvo"}, NoKey: placesEveryModel, Screen: OneLaunchScreen, Route: PassedOn},

	{Name: "batch-size", Group: "Batch and threads", Label: "Batch", Kind: Number, Min: 1, Automatic: "2048 to 8192, by what fits one card",
		Help: "prompt tokens handed over at once", Flags: []string{"--batch-size", "-b"}, Key: "BATCH_SIZE", Screen: AdvancedScreen},
	{Name: "ubatch-size", Group: "Batch and threads", Label: "Reading step (ubatch)", Kind: Number, Min: 1, Automatic: "512 to 2048, by what fits the cards",
		Help: "prompt tokens computed in one step; more read faster and need more memory", Flags: []string{"--ubatch-size", "-ub"}, Key: "UBATCH_SIZE", Screen: AdvancedScreen},
	{Name: "threads", Group: "Batch and threads", Label: "CPU threads", Kind: Number, Min: 1, Automatic: "the physical cores",
		Help: "threads for writing and reading", Flags: []string{"--threads", "-t"}, Key: "THREADS", Screen: AdvancedScreen},
	{Name: "threads-batch", Group: "Batch and threads", Label: "CPU threads for reading", Kind: Number, Min: 1, Automatic: "same as CPU threads",
		Help: "threads for reading the prompt", Flags: []string{"--threads-batch", "-tb"}, Key: "THREADS_BATCH", Screen: AdvancedScreen, Route: PassedOn, Unplanned: true},

	{Name: "spec", Group: "Draft and vision", Label: "Speculative", Kind: Choice, Automatic: "off",
		Values: []string{"off", Auto, "draft", "eagle3", "dflash", "ngram", "ngram-mod", "ngram-k4v", "mtp"},
		Help:   "guess several tokens ahead and check them in one step", Flags: []string{"--spec"}, Key: "SPEC", Screen: SettingsScreen,
		More: "Here auto is a value of its own: ggrun picks the method."},
	{Name: "model-draft", Group: "Draft and vision", Label: "Draft model file", Kind: File, Automatic: "found beside the model or downloaded",
		Help: "GGUF file of the draft model", Flags: []string{"--model-draft", "-md", "--spec-draft-model"}, NoKey: fitsOneModel, Screen: OneLaunchScreen, Route: PassedOn, Unplanned: true},
	{Name: "spec-draft-n-max", Group: "Draft and vision", Label: "Draft length", Kind: Number, Automatic: "by draft model",
		Help: "tokens guessed at most in one step", Flags: []string{"--spec-draft-n-max"}, Key: "SPEC_DRAFT_N_MAX", Screen: AdvancedScreen, Route: PassedOn, Unplanned: true},
	{Name: "spec-draft-ngl", Group: "Draft and vision", Label: "Draft layers on GPU", Kind: Text, Values: []string{Auto}, Automatic: "all",
		Help: "layers of the draft model kept in GPU memory", Flags: []string{"--spec-draft-ngl", "-ngld", "--gpu-layers-draft", "--n-gpu-layers-draft"}, Key: "SPEC_DRAFT_NGL", Screen: AdvancedScreen, Route: PassedOn, Unplanned: true},
	{Name: "device-draft", Group: "Draft and vision", Label: "Draft card", Kind: Text, Automatic: "chosen by the planner",
		Help: "device of the draft model, as the server lists it", Flags: []string{"--device-draft", "-devd", "--spec-draft-device"}, NoKey: fitsOneModel, Screen: OneLaunchScreen, Route: PassedOn, Unplanned: true},
	{Name: "force-spec-moe", Group: "Draft and vision", Label: "Speculative for MoE", Kind: Switch, Automatic: "off",
		Help: "allow guessing by n-gram, draft model and EAGLE-3 for a MoE model", Flags: []string{"--force-spec-moe"}, Key: "FORCE_SPEC_MOE", Screen: AdvancedScreen},
	{Name: "vision", Group: "Draft and vision", Label: "Vision", Kind: Switch, Automatic: "off",
		Help: "load the image projector", Flags: []string{"--vision", "-vision"}, Key: "VISION", Screen: SettingsScreen},
	{Name: "mmproj", Group: "Draft and vision", Label: "Projector file", Kind: File, Values: []string{Auto}, Automatic: "found beside the model or downloaded",
		Help: "GGUF file of the image projector", Flags: []string{"--mmproj", "-mm"}, NoKey: fitsOneModel, Screen: OneLaunchScreen},

	{Name: "mmap", Group: "Loading", Label: "Map the model from disk", Kind: Switch, Automatic: "off while the RAM part fits",
		Help: "read weights from disk when they are needed", Flags: []string{"--mmap"}, NoValue: []string{"--no-mmap"}, Key: "MMAP", Screen: AdvancedScreen},
	{Name: "mlock", Group: "Loading", Label: "Lock in RAM", Kind: Switch, Automatic: "off",
		Help: "never let the system move the weights out of RAM", Flags: []string{"--mlock"}, Key: "MLOCK", Screen: AdvancedScreen, Route: PassedOn},
	{Name: "load-mode", Group: "Loading", Label: "Load mode", Kind: Choice, Values: []string{Auto, "none", "mmap", "mlock", "mmap+mlock", "dio"},
		Help: "llama-server's one flag for mapping and locking", Flags: []string{"--load-mode", "-lm"}, Route: PassedOn,
		Exception: "the same choice as --mmap and --mlock in the server's spelling"},
	{Name: "lazy-mode", Group: "Loading", Label: "Lookup table on disk", Kind: Choice, Values: []string{Auto, "on", "off"}, Automatic: "what leaves more context",
		Help: "read a lookup table (n-gram, Engram) from disk row by row", Flags: []string{"--lazy-mode", "-lzm"}, Key: "LAZY_MODE", Screen: AdvancedScreen, Route: PassedOn},
	{Name: "ngram-staging", Group: "Loading", Label: "Copy lookup table", Kind: Choice, Values: []string{"off", Auto, "always"}, Automatic: "off",
		Help: "copy a lookup table to a faster disk first: when it is slow (auto) or always", Flags: []string{"--ngram-staging"}, Key: "NGRAM_STAGING", Screen: AdvancedScreen, Route: FromConfig},
	{Name: "ngram-stage-dir", Group: "Loading", Label: "Folder for that copy", Kind: File, Automatic: "ngram-stage in the cache folder",
		Help: "folder on the faster disk", Flags: []string{"--ngram-stage-dir"}, Key: "NGRAM_STAGE_DIR", Screen: AdvancedScreen, Route: FromConfig},

	{Name: "cache-ram", Group: "Prompt cache", Label: "Prompt cache in RAM", Kind: Number, Automatic: "by the free RAM",
		Help: "MiB of RAM for prompts the server has already read, 0 for none; the checkpoints stay as planned", Flags: []string{"--cache-ram", "-cram"}, Key: "CACHE_RAM", Screen: AdvancedScreen},
	{Name: "ctx-checkpoints", Group: "Prompt cache", Label: "Context checkpoints", Kind: Number, Automatic: "0 to 16, by the free memory",
		Help: "saved states per slot a later turn can continue from", Flags: []string{"--ctx-checkpoints", "-ctxcp", "--swa-checkpoints"}, Key: "CTX_CHECKPOINTS", Screen: AdvancedScreen},
	{Name: "checkpoint-min-step", Group: "Prompt cache", Label: "Checkpoint distance", Kind: Number, Automatic: "by the model's window",
		Help: "tokens between two checkpoints at least", Flags: []string{"--checkpoint-min-step", "-cms", "--ctx-checkpoints-interval"}, Key: "CHECKPOINT_MIN_STEP", Screen: AdvancedScreen, Route: PassedOn, Unplanned: true},
	{Name: "cache-reuse", Group: "Prompt cache", Label: "Cache reuse", Kind: Number, Automatic: "off, 256 for Claude Code",
		Help: "smallest piece of an old prompt worth moving, in tokens", Flags: []string{"--cache-reuse"}, Key: "CACHE_REUSE", Screen: AdvancedScreen, Route: PassedOn},

	{Name: "ram-budget", Group: "Memory limits", Label: "RAM budget", Kind: Size, Automatic: "the free RAM",
		Help: "RAM ggrun may plan with", Flags: []string{"--ram-budget"}, Key: "RAM_BUDGET", Screen: AdvancedScreen},
	{Name: "ram-limit-percent", Group: "Memory limits", Label: "RAM limit percent", Kind: Number, Min: 1, Automatic: "95",
		Help: "share of the whole RAM that may be in use", Flags: []string{"--ram-limit-percent"}, Key: "RAM_LIMIT_PERCENT", Screen: SettingsScreen},
	{Name: "ram-headroom", Group: "Memory limits", Label: "RAM headroom", Kind: Size, Automatic: "0",
		Help: "RAM to leave free, e.g. 8G", Flags: []string{"--ram-headroom"}, Key: "RAM_HEADROOM", Screen: SettingsScreen},
	{Name: "vram-headroom", Group: "Memory limits", Label: "VRAM headroom", Kind: Size, Automatic: "0",
		Help: "GPU memory to leave free, e.g. 2G", Flags: []string{"--vram-headroom"}, Key: "VRAM_HEADROOM", Screen: SettingsScreen},
	{Name: "cgroup-headroom", Group: "Memory limits", Label: "Room before a kill", Kind: Number, Automatic: "4096",
		Help: "MiB above the measured use before the system ends the server; 0 keeps the planned limit", Flags: []string{"--cgroup-headroom"}, Key: "CGROUP_HEADROOM_MB", Screen: AdvancedScreen},
	{Name: "allow-live-memory-probe", Group: "Memory limits", Label: "Remember live probes", Kind: Switch, Automatic: "ask",
		Help: "allow a full test load where the backend cannot tell its memory use", Flags: []string{"--allow-live-memory-probe"}, Key: "ALLOW_LIVE_MEMORY_PROBE", Screen: SettingsScreen},
	{Name: "server-swap", Group: "Memory limits", Label: "Swap for the server",
		Exception: "a safety limit: a swapping server slows down the whole machine"},
	{Name: "card-overhead", Group: "Memory limits", Label: "Overhead per card",
		Exception: "stands in for a measurement until the first launch makes it; --vram-headroom adds to it"},

	{Name: "amd-junction-stop", Group: "Temperature and power (AMD)", Label: "Junction stop", Kind: Number, Automatic: "10 C below the card's critical value",
		Help: "stop the server at this junction temperature in C, never above the card's critical value", Flags: []string{"--amd-junction-stop"}, Key: "AMD_JUNCTION_STOP_C", Screen: AdvancedScreen, Route: FromConfig},
	{Name: "amd-junction-margin", Group: "Temperature and power (AMD)", Label: "Junction margin", Kind: Number, Automatic: "10, without a junction stop",
		Help: "stop this many C below the card's critical junction temperature; 0 stops at it", Flags: []string{"--amd-junction-margin"}, Key: "AMD_JUNCTION_CRIT_MARGIN_C", Screen: AdvancedScreen, Route: FromConfig},
	{Name: "amd-mem-stop", Group: "Temperature and power (AMD)", Label: "Memory stop", Kind: Number, Automatic: "the card's critical value",
		Help: "stop the server at this memory temperature in C, never above the card's critical value", Flags: []string{"--amd-mem-stop"}, Key: "AMD_MEM_STOP_C", Screen: AdvancedScreen, Route: FromConfig},
	{Name: "amd-power-cap", Group: "Temperature and power (AMD)", Label: "Highest power cap", Kind: Number, Automatic: "no check",
		Help: "refuse a card whose power cap in W is higher", Flags: []string{"--amd-power-cap"}, Key: "AMD_POWER_CAP_W", Screen: AdvancedScreen, Route: FromConfig},
	{Name: "amd-fan-service", Group: "Temperature and power (AMD)", Label: "Fan service", Kind: Text, Automatic: "no check",
		Help: "systemd unit that must run before a launch", Flags: []string{"--amd-fan-service"}, Key: "AMD_FAN_SERVICE", Screen: AdvancedScreen, Route: FromConfig},

	{Name: "assume-yes", Group: "Checks and restarts", Label: "Answer yes to questions", Kind: Switch, Automatic: "ask",
		Help: "install backends, even from an open pull request, and delete in models rm without asking", Flags: []string{"--yes", "-y"}, Key: "ASSUME_YES", Screen: AdvancedScreen, Route: FromConfig,
		More: "Typed, it answers the questions of this launch only, also whether a dense model may go to system RAM."},
	{Name: "first-start-test", Group: "Checks and restarts", Label: "Test after the first start", Kind: Switch, Automatic: "once per server command",
		Help: "send a few test requests before the server counts as checked; after a speed search always", Flags: []string{"--first-start-test"}, NoValue: []string{"--no-first-start-test"}, Key: "FIRST_START_TEST", Screen: AdvancedScreen, Route: FromConfig},
	{Name: "first-start-test-time", Group: "Checks and restarts", Label: "Time for that test", Kind: Number, Min: 1, Automatic: "300",
		Help: "seconds its long prompt may take; a slow server gets a shorter one", Flags: []string{"--first-start-test-time"}, Key: "FIRST_START_TEST_TIME", Screen: AdvancedScreen, Route: FromConfig},
	{Name: "calibrate", Group: "Checks and restarts", Label: "Speed search", Kind: Choice, Values: []string{Auto, "on", "off"}, Automatic: "a short search where it can pay off",
		Help: "try other batch sizes and layouts after the first start; on searches wider", Flags: []string{"--calibrate"}, Key: "CALIBRATE", Screen: AdvancedScreen},
	{Name: "calibrate-time", Group: "Checks and restarts", Label: "Time for the speed search", Kind: Number, Min: 1, Automatic: "20, 60 with Speed search on",
		Help: "minutes the speed search may take; more than last time repeats one that ran out of time", Flags: []string{"--calibrate-time"}, Key: "CALIBRATE_TIME", Screen: AdvancedScreen, Route: FromConfig},
	{Name: "calibrate-rule", Group: "Checks and restarts", Label: "Win rule of the speed search",
		Exception: "saved results were ranked with it; another rule makes them incomparable"},
	{Name: "no-cached-config", Group: "Checks and restarts", Label: "Launch without cached config", Kind: Switch, Automatic: "off",
		Help: "plan afresh instead of using saved plans and measurements", Flags: []string{"--no-cached-config"}, Key: "NO_CACHED_CONFIG", Screen: LaunchScreen},
	{Name: "restarts-per-hour", Group: "Checks and restarts", Label: "Restarts per hour", Kind: Number, Automatic: "3",
		Help: "how often a crashed or hanging server is started again; 0 never", Flags: []string{"--restarts-per-hour"}, Key: "RESTARTS_PER_HOUR", Screen: AdvancedScreen, Route: FromConfig},
	{Name: "restart-wait", Group: "Checks and restarts", Label: "Waits between restarts",
		Exception: "a safety limit: the cards need that time to release memory and cool down"},
	{Name: "serve-hang-timeout", Group: "Checks and restarts", Label: "Hang limit", Kind: Number, Automatic: "10 minutes or more, by batch",
		Help: "seconds without progress before a restart; 0 never restarts", Flags: []string{"--serve-hang-timeout"}, Key: "SERVE_HANG_TIMEOUT", Screen: AdvancedScreen, Route: FromConfig},
	{Name: "health-timeout", Group: "Checks and restarts", Label: "Load time limit", Kind: Number, Automatic: "stops only a load without progress",
		Help: "seconds one start may take in total", Flags: []string{"--health-timeout"}, Key: "HEALTH_TIMEOUT", Screen: AdvancedScreen, Route: FromConfig},

	{Name: "port", Group: "Server and engine", Label: "Port", Kind: Number, Min: 1, Automatic: "8081",
		Help: "port the server listens on", Flags: []string{"--port", "-port"}, Key: "PORT", Screen: SettingsScreen},
	{Name: "port-auto", Group: "Server and engine", Label: "Next free port", Kind: Switch, Automatic: "on",
		Help: "use the next free port when another server holds the configured one", Flags: []string{"--port-auto"}, NoValue: []string{"--no-port-auto"}, Key: "PORT_AUTO", Screen: SettingsScreen, Route: FromConfig},
	{Name: "host", Group: "Server and engine", Label: "Host", Kind: Text, Automatic: "127.0.0.1",
		Help: "address the server listens on", Flags: []string{"--host"}, Key: "HOST", Screen: SettingsScreen},
	{Name: "backend", Group: "Server and engine", Label: "Backend", Kind: Text, Values: []string{Auto}, Automatic: "by model and card",
		Help: "auto, llama, ik_llama or the tag of an added backend", Flags: []string{"--backend"}, Key: "BACKEND", Screen: SettingsScreen},
	{Name: "server-bin", Group: "Server and engine", Label: "Server program", Kind: File, Automatic: "the installed backend",
		Help: "path of the llama-server to use", Flags: []string{"--server-bin"}, Key: "LLAMA_SERVER", Screen: AdvancedScreen},
	{Name: "amd-llama-server", Group: "Server and engine", Label: "Server program for AMD", Kind: File, Automatic: "none",
		Help: "llama-server for the AMD cards that RESERVED_GPUS leaves", Flags: []string{"--amd-llama-server"}, Key: "AMD_LLAMA_SERVER", Screen: AdvancedScreen, Route: FromConfig},
	{Name: "verbosity", Group: "Server and engine", Label: "Server log level", Kind: Number, Automatic: "4, which ggrun reads its measurements from",
		Help: "how much the server writes to its log", Flags: []string{"--verbosity", "-lv", "--log-verbosity"}, Key: "VERBOSITY", Screen: AdvancedScreen, Route: PassedOn},
	{Name: "chat-template", Group: "Server and engine", Label: "Chat template", Kind: Text, Automatic: "a corrected one for models that need it",
		Help: "name of a corrected template, or a template the server knows", Flags: []string{"--chat-template"}, NoKey: fitsOneModel, Screen: LaunchScreen,
		More: "Corrected ones, such as nanbeige4.2-3b or qwen3.8-27b, are for models whose own template llama.cpp cannot parse."},

	{Name: "claude-reviewer", Group: "Claude Code and helpers", Label: "Reviewer/worker", Kind: Choice, Values: []string{Auto, "qwen", "qwen2b", "nanbeige", "off"}, Automatic: "a small local model",
		Help: "model that checks Claude Code's actions", Flags: []string{"--claude-reviewer"}, Key: "CLAUDE_REVIEWER", Screen: LaunchScreen,
		More: "auto and qwen run the Qwen3.5-4B worker and reviewer, qwen2b the light Qwen3.5-2B, which is review-only, nanbeige the Nanbeige4.2 worker for big MoE models. " +
			"With off no reviewer runs and the main model does a self-review. A yes to the question at launch is saved per model and hardware; a value here replaces it."},
	{Name: "claude-profile", Group: "Claude Code and helpers", Label: "Claude profile", Kind: Choice, Values: []string{Auto, "agent-interactive", "agent-parallel"}, Automatic: "agent-parallel",
		Help: "one agent in front, or several at once", Flags: []string{"--claude-profile"}, Key: "CLAUDE_PROFILE", Screen: LaunchScreen},
	{Name: "claude-max-active", Group: "Claude Code and helpers", Label: "Requests at once", Kind: Number, Automatic: "by the measured speed",
		Help: "Claude Code requests the main model works on at once; 0 is no limit", Flags: []string{"--claude-max-active"}, Key: "CLAUDE_MAX_ACTIVE", Screen: AdvancedScreen},
	{Name: "claude-penalties", Group: "Claude Code and helpers", Label: "Claude penalties", Kind: Choice, Values: []string{"off", "late", "full"}, Automatic: "off",
		Help: "repetition penalties in Claude Code mode", Flags: []string{"--claude-penalties"}, Key: "CLAUDE_PENALTIES", Screen: SettingsScreen,
		More: "off sends neutral values. late applies repeat 1.05 to the top-k candidates only, for small models that loop. full is presence 1.0 and repeat 1.05 over the whole vocabulary."},
	{Name: "support-expert", Group: "Claude Code and helpers", Label: "Support expert / optimizer", Kind: Choice, Values: []string{Auto, "off", "on"}, Automatic: "only when it is installed",
		Help: "small local model that helps after a failed start", Flags: []string{"--support-expert"}, Key: "SUPPORT_EXPERT", Screen: SettingsScreen},
	{Name: "support-online", Group: "Claude Code and helpers", Label: "Support online research", Kind: Switch, Automatic: "off",
		Help: "let that helper read the official llama.cpp pages", Flags: []string{"--support-online"}, NoValue: []string{"--no-support-online"}, Key: "SUPPORT_ONLINE", Screen: SettingsScreen},
	{Name: "support-model", Group: "Claude Code and helpers", Label: "Support model file", Kind: File, Automatic: "the installed one",
		Help: "GGUF file of the support helper", Flags: []string{"--support-model"}, Key: "SUPPORT_MODEL", Screen: AdvancedScreen, Route: FromConfig},
	{Name: "search-backend", Group: "Claude Code and helpers", Label: "Web search", Kind: Choice, Values: []string{Auto, "searxng", "ddg", "apis", "off"}, Automatic: "SearXNG, then DuckDuckGo, then free APIs",
		Help: "web search of Claude Code mode", Flags: []string{"--search-backend"}, NoValue: []string{"--no-claude-search"}, Key: "SEARCH_BACKEND", Screen: AdvancedScreen, Route: FromConfig},
	{Name: "search-searxng-url", Group: "Claude Code and helpers", Label: "SearXNG address", Kind: Text, Automatic: "its usual local address",
		Help: "address of your SearXNG", Flags: []string{"--search-searxng-url"}, Key: "SEARCH_SEARXNG_URL", Screen: AdvancedScreen, Route: FromConfig},

	{Name: "model-dir", Group: "Folders", Label: "Model directory", Kind: File, Automatic: "ai_models in the home folder",
		Help: "folder of the model files", Key: "MODEL_DIR", Screen: SettingsScreen, Route: FromConfig, Exception: "a folder of the installation, no part of a launch"},
	{Name: "cache-dir", Group: "Folders", Label: "Cache folder", Kind: File, Automatic: ".cache/ggrun in the home folder",
		Help: "folder of saved plans and measurements", Key: "CACHE_DIR", Route: FromConfig, Exception: "a folder of the installation, no part of a launch"},
	{Name: "log-dir", Group: "Folders", Label: "Log folder", Kind: File, Automatic: "in the cache folder",
		Help: "folder of the logs", Key: "LOG_DIR", Route: FromConfig, Exception: "a folder of the installation, no part of a launch"},
	{Name: "app-home", Group: "Folders", Label: "Program folder", Kind: File, Automatic: "where ggrun is installed",
		Help: "folder of the backends", Key: "APP_HOME", Route: FromConfig, Exception: "a folder of the installation, no part of a launch"},

	{Name: "max-restarts", Label: "Restarts (old key)", Kind: Number, Help: "has no effect; RESTARTS_PER_HOUR does", Key: "MAX_RESTARTS", Route: FromConfig,
		Exception: "nothing reads it; it is only kept so that old files load"},
	{Name: "keep-alive", Label: "Keep the model loaded", Kind: Number, Help: "has no effect; the model stays loaded until ggrun is stopped", Key: "KEEP_ALIVE", Route: FromConfig,
		Exception: "nothing reads it; it is only kept so that old files load"},
	{Name: "tune-rounds", Label: "Rounds of AI Tune", Kind: Number, Help: "has no effect; AI Tune was removed", Key: "TUNE_ROUNDS", Route: FromConfig,
		Exception: "nothing reads it; it is only kept so that old files load"},
}

// OptionByFlag finds the option a command-line spelling belongs to.
func OptionByFlag(flag string) (Option, bool) {
	return findOption(func(o Option) bool { return slices.Contains(o.Flags, flag) || slices.Contains(o.NoValue, flag) })
}

func optionByKey(key string) (Option, bool) {
	return findOption(func(o Option) bool { return o.Key != "" && o.Key == key })
}

func findOption(match func(Option) bool) (Option, bool) {
	if i := slices.IndexFunc(Options, match); i >= 0 {
		return Options[i], true
	}
	return Option{}, false
}

// optionKeys are the config keys in the order of Options, as they are written
// in the file or, with a prefix, as environment variables.
func optionKeys(prefix string) []string {
	var keys []string
	for _, o := range Options {
		if o.Key != "" {
			keys = append(keys, o.prefixedKey(prefix))
		}
	}
	return keys
}

func (o Option) prefixedKey(prefix string) string {
	if o.Key == "LLAMA_SERVER" { // never had the prefix
		return o.Key
	}
	return prefix + o.Key
}

// line is the option set to value as it stands in the config file.
func (o Option) line(value string) string {
	if o.Kind == Switch || o.Kind == Number {
		return o.prefixedKey("LLM_") + "=" + value + "\n"
	}
	return fmt.Sprintf("%s=%q\n", o.prefixedKey("LLM_"), value)
}

// knowsAuto says that the reader of the option's flag or key knows the word.
func (o Option) knowsAuto() bool { return slices.Contains(o.Values, Auto) }

// flagArgs is the option set to value, as it would be typed.
func (o Option) flagArgs(value string) []string {
	switch {
	case o.Kind != Switch:
		return []string{o.Flags[0], value}
	case parseBool(value):
		return []string{o.Flags[0]}
	case len(o.NoValue) > 0:
		return []string{o.NoValue[0]}
	}
	return nil
}

// Typed is the option set to value in a form every flag of a launch takes.
func (o Option) Typed(value string) []string {
	if o.Kind == Switch {
		return []string{o.Flags[0] + "=" + value}
	}
	return []string{o.Flags[0], value}
}

// Opposite is the flag that says the reverse of this one, if there is one.
func (o Option) Opposite(flag string) []string {
	if slices.Contains(o.NoValue, flag) {
		return o.flagArgs("on")
	}
	return o.flagArgs("off")
}

// Normalize checks a value and gives it its one spelling; "" is automatic.
func (o Option) Normalize(value string) (string, error) {
	value = strings.TrimSpace(value)
	if value == "" || strings.EqualFold(value, Auto) {
		return "", nil
	}
	switch o.Kind {
	case Switch:
		switch strings.ToLower(value) {
		case "1", "true", "yes", "on":
			return "on", nil
		case "0", "false", "no", "off":
			return "off", nil
		}
		return "", errors.New("must be auto, on or off")
	case Choice:
		if v := strings.ToLower(value); slices.Contains(o.Values, v) {
			return v, nil
		}
		return "", fmt.Errorf("must be one of %s", strings.Join(o.Choices(), ", "))
	case Number:
		n, err := strconv.Atoi(value)
		if err != nil || n < o.Min {
			return "", fmt.Errorf("must be auto or a whole number from %d", o.Min)
		}
		return strconv.Itoa(n), nil
	case Size:
		_, err := ParseBudgetMBStrict(value)
		return value, err
	}
	return value, nil
}

// Choices are the values to pick from, Auto first; none for a value to type.
func (o Option) Choices() []string {
	switch {
	case o.Kind == Switch:
		return []string{Auto, "on", "off"}
	case o.Kind == Choice && o.autoIsAMode():
		return slices.Clone(o.Values)
	case o.Kind == Choice:
		return append([]string{Auto}, slices.DeleteFunc(slices.Clone(o.Values), func(v string) bool { return v == Auto })...)
	}
	return nil
}

// autoIsAMode says that Auto switches on something that is off by default, as
// SPEC=auto does. The way back to the default is then "off".
func (o Option) autoIsAMode() bool { return o.knowsAuto() && Defaults().value(o.Key) == "off" }

// Option is the value a key of Options is set to, or Auto while ggrun decides:
// the key is not set, or set to what it is by default.
func (c *Config) Option(key string) string {
	if o, _ := optionByKey(key); !c.isSet(key) && !o.autoIsAMode() {
		return Auto
	}
	switch v := c.value(key); v {
	case "true":
		return "on"
	case "false":
		return "off"
	default:
		return v
	}
}

// isSet reports a key with another value than by default.
func (c *Config) isSet(key string) bool { return c.value(key) != Defaults().value(key) }

// ParallelChosen reports a number of parallel requests that the user chose. A 1
// in the file is no choice: Save writes it for everybody, and Claude Code mode
// must stay free to use more.
func (c *Config) ParallelChosen() bool {
	return c != nil && c.Parallel > 0 && c.IsExplicit("PARALLEL") && (c.Parallel > 1 || c.sources["PARALLEL"] == "env")
}

// SavedKeys are the options of a launch that are set here, by their keys.
func (c *Config) SavedKeys() []string {
	var keys []string
	for _, o := range Options {
		if o.Key != "" && o.Exception == "" && c.isSet(o.Key) {
			keys = append(keys, o.Key)
		}
	}
	return keys
}

// SetOption checks a value for a key of Options and sets it. source says where
// the value comes from.
func (c *Config) SetOption(key, value, source string) error {
	if o, ok := optionByKey(key); ok {
		if _, err := o.Normalize(value); err != nil {
			return err
		}
	}
	return setConfigValue(c, key, value, source)
}

// setting is what the user set an option to.
type setting struct {
	option Option
	value  string
	text   string // as the user wrote it: --batch-size 512 or BATCH_SIZE=512
	place  int
}

// The places of a setting; a higher one wins.
const (
	notSet = iota
	inFile
	inEnv
	onCommandLine
)

// clashes are pairs of options that cannot both hold. The one from the lower
// place gives way, the first of two from the same place. Two typed ones are
// left to whoever reads them, unless nobody would say that one has no effect.
var clashes = []struct {
	first, second string
	when          func(first, second string) bool // of the two values
	typedOnly     bool                            // two saved ones can both hold
	firstOnly     bool                            // the second never gives way
	refused       bool                            // when both are typed
}{
	// The server would lower the step to the batch.
	{first: "ubatch-size", second: "batch-size", when: larger},
	{first: "ctx-min", second: "ctx-size", when: larger, refused: true}, // the size is no automatic one
	{first: "kv-placement", second: "kv-offload", when: func(place, offload string) bool { return (place == "gpu") != (offload == "on") }},
	// The server refuses both pairs. A saved "off" that has given way to the split
	// leaves the cache type alone.
	{first: "flash-attn", second: "split-mode", when: func(flash, split string) bool { return SaysOff(flash) && split == "tensor" }},
	{first: "kv-quality", second: "flash-attn", when: func(quality, flash string) bool {
		return SaysOff(flash) && !slices.Contains([]string{Auto, "high", "f16", "fp16", "bf16", "f32", "fp32"}, strings.ToLower(quality))
	}},
	{first: "parallel", second: "claude-profile", when: func(_, profile string) bool { return profile == "agent-interactive" }, firstOnly: true},
	{first: "backend", second: "server-bin", when: always, typedOnly: true, firstOnly: true},
	// One native value stands for mapping and locking together.
	{first: "mlock", second: "load-mode", when: always, firstOnly: true},
	{first: "mmap", second: "load-mode", when: always, firstOnly: true},
	// These need a card.
	{first: "cpu", second: "gpus", when: noGPU},
	{first: "cpu", second: "device", when: func(cpu, device string) bool { return cpu == "on" && device != "none" }},
	{first: "cpu", second: "main-gpu", when: noGPU},
	{first: "cpu", second: "tensor-split", when: noGPU},
	{first: "cpu", second: "split-mode", when: func(cpu, split string) bool { return cpu == "on" && split != "none" }},
	{first: "cpu", second: "gpu-layers", when: func(cpu, layers string) bool { return cpu == "on" && layers != "0" }},
	{first: "cpu", second: "kv-placement", when: func(cpu, place string) bool { return cpu == "on" && place == "gpu" }, typedOnly: true},
	{first: "planner-layout", second: "planner", when: func(_, planner string) bool { return planner == "general" }, refused: true}, // it has no layouts
	// Of two saved ones the lower stop holds; a typed one is meant alone. 0 is no stop.
	{first: "amd-junction-margin", second: "amd-junction-stop", when: func(_, stop string) bool { return stop != "0" }, typedOnly: true},
	{first: "search-backend", second: "search-searxng-url", when: func(backend, _ string) bool { return backend != "searxng" && backend != Auto }, typedOnly: true, firstOnly: true, refused: true},
}

// claudeKeys decide nothing in a launch without Claude Code mode.
var claudeKeys = []string{"CLAUDE_REVIEWER", "CLAUDE_PROFILE", "CLAUDE_MAX_ACTIVE", "CLAUDE_PENALTIES", "SEARCH_BACKEND", "SEARCH_SEARXNG_URL"}

func always(_, _ string) bool { return true }

func noGPU(cpu, _ string) bool { return cpu == "on" }

// larger reports two numbers of which the first is the larger one.
func larger(first, second string) bool {
	a, _ := strconv.Atoi(first)
	b, err := strconv.Atoi(second)
	return err == nil && b < a
}

// SaysOff reports a value that switches a server flag off, in the server's words.
func SaysOff(value string) bool {
	return slices.Contains([]string{"off", "0", "false", "disabled"}, value)
}

// setting is what the user set an option to, on the command line or here.
func (c *Config) setting(name string, given map[string]setting) setting {
	if s, ok := given[name]; ok {
		return s
	}
	o, _ := findOption(func(o Option) bool { return o.Name == name })
	if !c.isSet(o.Key) {
		return setting{}
	}
	value := c.Option(o.Key)
	s := setting{option: o, value: value, text: o.Key + "=" + value, place: inFile}
	if c.sources[o.Key] == "env" {
		s.place = inEnv
	}
	return s
}

// settle takes back the saved values that contradict another setting.
func (c *Config) settle(given map[string]setting) error {
	for _, pair := range clashes {
		loser, winner := c.setting(pair.first, given), c.setting(pair.second, given)
		if loser.place == notSet || winner.place == notSet || !pair.when(loser.value, winner.value) {
			continue
		}
		if winner.place < loser.place {
			if pair.firstOnly {
				continue
			}
			loser, winner = winner, loser
		}
		if loser.place == onCommandLine && pair.refused {
			return fmt.Errorf("%s and %s exclude each other", loser.text, winner.text)
		}
		if loser.place == onCommandLine || pair.typedOnly && winner.place != onCommandLine {
			continue
		}
		if err := c.reset(loser.option); err != nil {
			return err
		}
		c.notes = append(c.notes, loser.text+" gives way to "+winner.text)
	}
	return nil
}

// reset leaves an option to ggrun again.
func (c *Config) reset(o Option) error {
	value := Auto
	if o.knowsAuto() {
		value = Defaults().value(o.Key)
	}
	return setConfigValue(c, o.Key, value, "default")
}

// InUse are the keys that decide something in the launch MergeArgs has read: set
// here, and not typed.
func (c *Config) InUse() []string { return c.inUse }

// Notes are the lines for the user about this config: wrong values, what gave
// way to a typed flag, and the keys that do nothing.
func (c *Config) Notes() []string {
	notes := slices.Clone(c.notes)
	for _, o := range Options { // old versions wrote these keys with their default, v3.0.0 TUNE_ROUNDS=5
		if value := c.value(o.Key); strings.HasPrefix(o.Help, "has no effect") && c.isSet(o.Key) && o.Key+value != "TUNE_ROUNDS5" {
			notes = append(notes, fmt.Sprintf("%s=%s %s", o.Key, value, o.Help))
		}
	}
	if len(c.leftover) > 0 {
		notes = append(notes, "ignored config keys: "+strings.Join(slices.Sorted(slices.Values(c.leftover)), ", "))
	}
	return notes
}

// Number is the whole number a key of Options is set to; false while ggrun
// decides.
func (c *Config) Number(key string) (int, bool) {
	if c == nil {
		return 0, false
	}
	n, err := strconv.Atoi(c.Option(key))
	return n, err == nil
}

// MergeArgs joins what the user typed for a launch with this config. A typed
// flag wins over the config file, the config file over the automatic value, and
// a saved value that contradicts a typed one is taken back.
//
// A flag that sets a config value is taken out of the arguments and set here,
// and so is a typed "auto" the flag's reader does not know. An option of the
// config file without a field in Config goes the other way and becomes a flag:
// in front of args where parseLaunchArgs reads it, in passedOn where the server
// does.
func (c *Config) MergeArgs(argv []string) (args, passedOn []string, err error) {
	given := map[string]setting{}
	forServer := false // everything after "--"
	claude := false    // Claude Code mode
	for i := 0; i < len(argv); i++ {
		flag, value, inline := strings.Cut(argv[i], "=")
		forServer = forServer || argv[i] == "--"
		if !forServer && (flag == "--claude-code" || flag == "--claude-resume") {
			claude = !SaysOff(strings.ToLower(value))
		}
		o, known := OptionByFlag(flag)
		if !known {
			args = append(args, argv[i])
			continue
		}
		last, text := i, flag // last is the argument that holds the value
		turnsOff := slices.Contains(o.NoValue, flag)
		switch {
		case o.Kind == Switch:
			value = cmp.Or(value, "on")
			if v, err := o.Normalize(value); err == nil && v != "" {
				value = v
				if turnsOff {
					value = map[string]string{"on": "off", "off": "on"}[v]
				}
			}
		case turnsOff:
			value = "off"
		default:
			if !inline && i+1 < len(argv) {
				last, value = i+1, argv[i+1]
			}
			text += " " + value
			if v, err := o.Normalize(value); o.Kind == Choice && value != "" && err == nil {
				value = cmp.Or(v, Auto) // the reader takes any case
			}
		}
		toAuto := strings.EqualFold(value, Auto) && !o.knowsAuto()
		given[o.Name] = setting{option: o, value: value, text: text, place: onCommandLine}
		if toAuto {
			given[o.Name] = setting{}
		}
		if forServer || !toAuto && (o.Route != FromConfig || turnsOff && o.Kind != Switch) {
			args = append(args, argv[i])
			if !forServer && (o.Route == FromConfig || o.Kind == Switch && value == "off" && o.Route == Planned && o.Key != "") {
				// The parser only leaves out a switch that is "=off".
				if !turnsOff && len(o.NoValue) > 0 {
					args[len(args)-1] = o.NoValue[0]
				}
				if err := c.SetOption(o.Key, value, "flag"); err != nil {
					return nil, nil, fmt.Errorf("%s: %w", flag, err)
				}
			}
			continue
		}
		if value == "" {
			return nil, nil, fmt.Errorf("%s requires a value", flag)
		}
		if o.Key != "" {
			if err := c.SetOption(o.Key, value, "flag"); err != nil {
				return nil, nil, fmt.Errorf("%s: %w", flag, err)
			}
		}
		i = last
	}
	if !claude { // the parser takes their flags only there
		for _, key := range claudeKeys {
			delete(c.options, key)
		}
	}
	if err := c.settle(given); err != nil {
		return nil, nil, err
	}
	c.inUse = slices.DeleteFunc(c.SavedKeys(), func(key string) bool {
		o, _ := optionByKey(key)
		_, isTyped := given[o.Name]
		return isTyped || !claude && slices.Contains(claudeKeys, key)
	})
	var saved []string
	for _, o := range Options {
		value := c.options[o.Key]
		_, isTyped := given[o.Name]
		switch {
		case value == "" || isTyped:
		case o.Route == Planned:
			saved = append(saved, o.flagArgs(value)...)
		case o.Route == PassedOn:
			passedOn = append(passedOn, o.flagArgs(value)...)
		}
	}
	return append(saved, args...), passedOn, nil
}
