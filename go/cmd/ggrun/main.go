package main

import (
	"bufio"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode"

	"github.com/raketenkater/ggrun/clientkit"
	"github.com/raketenkater/ggrun/pkg/backends"
	"github.com/raketenkater/ggrun/pkg/benchmark"
	"github.com/raketenkater/ggrun/pkg/boundexec"
	"github.com/raketenkater/ggrun/pkg/chattemplate"
	"github.com/raketenkater/ggrun/pkg/claudeauto"
	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/controller"
	"github.com/raketenkater/ggrun/pkg/daemon"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/devicelist"
	"github.com/raketenkater/ggrun/pkg/download"
	"github.com/raketenkater/ggrun/pkg/gguf"
	"github.com/raketenkater/ggrun/pkg/libhub"
	modelstore "github.com/raketenkater/ggrun/pkg/models"
	"github.com/raketenkater/ggrun/pkg/modelusage"
	"github.com/raketenkater/ggrun/pkg/placement"
	"github.com/raketenkater/ggrun/pkg/probe"
	"github.com/raketenkater/ggrun/pkg/recommend"
	"github.com/raketenkater/ggrun/pkg/recovery"
	"github.com/raketenkater/ggrun/pkg/server"
	"github.com/raketenkater/ggrun/pkg/tui"
	"github.com/raketenkater/ggrun/pkg/update"

	"github.com/charmbracelet/x/term"
)

// version comes from pkg/update so the binary and the update checker can never
// disagree; releases override it via -ldflags (see .github/workflows/release.yml).
var version = update.Version()

func main() {
	if len(os.Args) < 2 {
		cmdGUI()
		return
	}

	args := os.Args[1:]
	runSearchMCPHelper(args)
	runAMDProfileGuard(args)
	runAMDWatchdog(args)
	runCacheHoldHelper(args)
	if dispatchCompat(args) {
		return
	}

	// Offer updates before a long-running command starts. The machinery for
	// this already existed -- upstream-behind detection, release check, and a
	// dismiss-for-N-days window -- and had no caller, so backends drifted
	// silently. That is not cosmetic: a checkpoint-creation fix landed upstream
	// in May 2026 that directly governs whether prefix reuse works at all on
	// sliding-window models, and nothing here would have said so.
	//
	// PromptOnStartup already declines on non-interactive shells, on repeat
	// runs, and under LLM_SERVER_NO_UPDATE_CHECK, so scripts and CI never block.
	if promptsForUpdates(args) {
		update.PromptOnStartupWithBackendUpdater(updateAllBackends)
	}

	switch args[0] {
	case "help", "--help", "-h":
		usage()
	case "version", "--version", "-v":
		cmdVersion(args[1:])
	case "detect":
		cmdDetect(args[1:])
	case "launch":
		// `launch --dry-run` must never start a server. Without this reroute the
		// flag was silently swallowed by parseLaunchArgs and the "dry run" did
		// real launch attempts (and wrote OOM-replan placement caches).
		if hasArg(args[1:], "--dry-run") {
			cmdDryRun(args[1:])
		} else {
			cmdLaunch(args[1:])
		}
	case "benchmark":
		cmdBenchmark(args[1:])
	case "freetoken":
		cmdFreeToken(args[1:])
	case "daemon":
		cmdDaemon(args[1:])
	case "status":
		cmdStatus(args[1:])
	case "claude-status":
		cmdClaudeStatus(args[1:])
	case "claude-workflow-hook":
		cmdClaudeWorkflowHook(args[1:])
	case "gateway-token":
		cmdGatewayToken(args[1:])
	case "dry-run":
		cmdDryRun(args[1:])
	case "probe":
		cmdProbe()
	case "memory-probe":
		cmdMemoryProbe(args[1:])
	case "kv-probe":
		cmdKVProbe(args[1:])
	case "probe-reset":
		cmdProbeReset(args[1:])
	case "layout-result":
		cmdLayoutResult(args[1:])
	case "cache":
		cmdCache(args[1:])
	case "download":
		cmdDownload(args[1:])
	case "tune":
		aiTuneRemoved("ggrun tune")
	case "spec-test":
		cmdSpecTest(args[1:])
	case "recommend":
		cmdRecommend(args[1:])
	case "support", "advisor":
		cmdSupport(args[1:])
	case "models":
		cmdModels(args[1:])
	case "claude":
		cmdClaude(args[1:])
	case "gui", "tui":
		gpus, cpuOnly, err := parseTUIHardwareArgs(args[1:])
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error: %v\nUsage: ggrun tui [--gpus 0,1 | --cpu]\n", err)
			os.Exit(2)
		}
		tui.SetHardwareRestriction(gpus, cpuOnly)
		cmdGUI()
	case "config":
		cmdConfig(args[1:])
	case "backend", "backends":
		cmdBackend(args[1:])
	case "update", "--update":
		cmdUpdate(args[1:])
	default:
		usage()
		os.Exit(2)
	}
}

func usage() {
	fmt.Fprint(os.Stderr, usageText())
}

// usageText returns the full help text so tests can assert on it without
// capturing stderr.
func usageText() string {
	return `Usage: ggrun [command] [args]

With no command, launches the interactive TUI (same as ggrun gui).

Commands:
  version              Show version
  detect               Detect hardware capabilities
  detect --bandwidth   Measure and cache host/CUDA transfer bandwidth
  launch <model.gguf>  Launch model with auto-placement
  benchmark <model>    Benchmark a running server
  freetoken <model>    Experimental single-GPU FreeToken server adapter
  daemon               Start persistent daemon
  dry-run <model.gguf> Print computed flags without launching
                       (--emit-server-argv-json supported)
  status [model.gguf]  Show the cached launch-optimizer winner/boundary
                       (--json supported)
  download <repo/name> Download from HuggingFace
                       (--dir <path> to use another disk, --quant <name> to
                       preselect instead of the interactive picker)
  tune <model.gguf>    AI-tune model for best performance
  recommend [-n N]     Rank models that fit this machine (intelligence x speed)
  recommend --first    Print the top Hugging Face repo only
  recommend --gpus 0 --ram-budget 32G   Rank within a restricted hardware budget
  support              Native optional support expert / optimizer (status, install, doctor)
  models [list|browse|path|rm] List, browse, locate, or safely remove GGUF models
  config [show|edit|path|reset]  Manage settings
  backend [list|add|register|remove]  Manage custom llama.cpp backends and
                       optionally route a model architecture to one
  update, --update     Update ggrun and backends
  claude [list|resume] List recorded Claude Code sessions, or relaunch the recorded
                       backend shape and resume one (default: newest in this directory)
  gui, tui [--gpus 0,1 | --cpu]  Interactive TUI (model picker, settings, launch)

Diagnostics (advanced):
  probe                Check free GPU/RAM memory (useful when a launch's capacity numbers look wrong)
  memory-probe <model> Preview the computed backend memory plan without launching (--json supported)
  probe-reset <model>  Clear a learned VRAM reserve that's making launches overly conservative
                       (e.g. after an unrelated OOM); measured compute/KV probes are kept
  kv-probe <model>     Measure exact KV cache size for compressed-attention models; only needed
                       if launches undersize context
  cache hold <model> [--budget-gib N] | release [<model>] | status
                       Linux test aid: keep a model's weights locked in RAM between launches
                       (sparse lookup tables stay unlocked; needs a raised memlock limit)
  spec-test <model>    Verify speculative-decoding (MTP) ceilings 1-4 against a target-only
                       baseline; only relevant with --spec mtp

Examples:
  ggrun model.gguf
  ggrun model.gguf --claude-code
  ggrun recommend
  ggrun model.gguf --dry-run

Launch flags:
  -port int            Server port (default 8081; if taken and not given here, the next free one)
  -ctx string          Context size: fit|max|token count (default fit)
  -kv string           KV placement: auto|gpu|cpu (default auto)
  --kv-quality, -kv-quality string  KV quality: auto|high|mid|low or an exact llama.cpp type such as q5_1 (default auto)
  --cpu, -cpu          Force CPU-only mode
  --gpus, -gpus string  Comma-separated GPU indices
  --backend string     auto|llama|ik_llama|registered backend tag
  --parallel int       Concurrent sequence slots
  --threads int, -t    CPU threads (default: physical cores)
  --cache-ram, -cram int  Host prompt-cache budget in MiB; 0 derives it
  --claude-max-active int  Main-model requests admitted at once in --claude-code mode;
                       0 removes the limit, and it is capped at --parallel
  --mmap               Explicitly approve file-backed mmap when placement needs it
  --no-mmap            Require fully resident model weights
  --swa-full           Keep the full sliding-window KV cache for more prompt-cache hits
  --no-swa-full        Disable full SWA cache even when enabled in config
  --ram-limit-percent int  Maximum whole-host RAM utilisation (default 95)
  --vram-headroom str  Reserve VRAM the recommender/placement won't use, e.g. 2G
  --ram-headroom str   Reserve system RAM the recommender/placement won't use, e.g. 8G
  --yes, -y            Answer yes to this launch's questions: install or build a backend, also from an
                       open llama.cpp pull request; put a dense model into system RAM.
                       LLM_ASSUME_YES=true does it for every command, "ggrun models rm" included
  --allow-live-memory-probe  Approve a contained full-load probe for this launch when no complete dry-run is available
                       Set LLM_ALLOW_LIVE_MEMORY_PROBE=true to remember approval
  --vision, -vision    Enable vision (auto-detect mmproj)
  --claude-code        Serve locally and launch Claude Code with workflows/research
  --install-claude     With --claude-code, install Claude Code with the official installer if missing, without asking
                       (otherwise ggrun asks on a terminal; GGRUN_INSTALL_CLAUDE=1 also opts in)
  --no-claude-search   With --claude-code, do not wire the DuckDuckGo search MCP (GGRUN_CLAUDE_SEARCH=off does the same)
  --headless           With --claude-code, serve laptop clients without launching Claude here
  --gateway-host str   Remote gateway listener (default 127.0.0.1; transport independent)
  --gateway-port int   Remote gateway port (default 8080)
  --gateway-url str    Advertised client base URL, e.g. an HTTPS reverse proxy
  --gateway-token-file str  Private bearer credential file (created if missing)
  --claude-profile str Claude Code scheduling (requires --claude-code): auto|agent-interactive|agent-parallel
  --claude-reviewer str  Local reviewer/worker for Claude Code (requires --claude-code):
                       auto|qwen|qwen2b|nanbeige|off (default auto). auto and qwen
                       run the Qwen3.5-4B worker+reviewer; qwen2b the light
                       Qwen3.5-2B review-only lane; nanbeige the Nanbeige4.2
                       big-MoE worker; off seats no reviewer and the main model
                       self-reviews. A yes to the launch-time self-review question
                       is saved per model and hardware; any value here replaces it
  --claude-penalties str  Claude Code repetition penalties (requires --claude-code):
                       off|late|full (default off; config CLAUDE_PENALTIES). off
                       sends neutral values; late applies repeat 1.05 to the
                       top-k candidates only (for small models that loop); full
                       is presence 1.0 + repeat 1.05 over the whole vocabulary
  --chat-template str   Force a corrected chat template from the data-driven catalog
                       by entry name (e.g. nanbeige4.2-3b, qwen3.8-27b) for models whose
                       embedded template llama.cpp's minja engine cannot parse; a value
                       that is not a catalog entry is passed through as a backend flag
  --claude-resume str  Reopen a recorded Claude Code session (id or "latest") and resume
                       its interrupted workflow from the cached journal
  --claude-resume-force  Resume even though the backend shape changed (unsafe)
  --calibrate str      Core launch optimization: auto|on|off (default auto; auto runs/replays
                       a bounded agent-workload search, on widens an explicit screen)
  --worker-benchmark   Load once, measure throughput plus typed support/reviewer decisions,
                       print JSON, and stop
  --support-expert str Optional native expert/optimizer: off|auto|on (default auto)
  --support-online     Allow typed official llama.cpp research for support incidents
  --spec string        Speculative decoding: off|auto|mtp|dflash|eagle3|draft|ngram|ngram-mod|ngram-k4v
`
}

func knownCommand(cmd string) bool {
	switch cmd {
	case "help", "--help", "-h", "version", "--version", "-v", "detect", "launch", "benchmark", "freetoken", "daemon", "status", "claude-status", "claude-workflow-hook", "gateway-token", "dry-run", "probe", "probe-reset", "layout-result", "cache", "memory-probe", "kv-probe", "download", "tune", "spec-test", "recommend", "support", "advisor", "models", "gui", "tui", "config", "backend", "backends", "claude", "update", "--update":
		return true
	default:
		return false
	}
}

// firstWordCouldBeAModel distinguishes the legacy `ggrun model.gguf` launch
// form from a misspelled command. A missing .gguf path is still treated as a
// model attempt so cmdLaunch can report the useful file error; existing paths
// and names found in the configured model directory preserve the other legacy
// launch forms.
func firstWordCouldBeAModel(word string) bool {
	if strings.EqualFold(filepath.Ext(word), ".gguf") {
		return true
	}
	if _, err := os.Stat(word); err == nil {
		return true
	}
	cfg, err := config.Load()
	if err != nil || cfg.ModelDir == "" {
		return false
	}
	_, err = os.Stat(filepath.Join(cfg.ModelDir, word))
	return err == nil
}

func dispatchCompat(args []string) bool {
	if len(args) == 0 || knownCommand(args[0]) {
		return false
	}
	if hasArg(args, "--show-configs") {
		aiTuneRemoved("--show-configs")
	}
	if hasArg(args, "--download") {
		cmdDownload(downloadCompatArgs(args))
		return true
	}
	if hasArg(args, "--ai-tune") {
		aiTuneRemoved("--ai-tune")
	}
	if hasArg(args, "--benchmark") {
		if firstPositional(args) != "" {
			cmdLaunch(args)
		} else {
			cmdBenchmark(benchmarkCompatArgs(args))
		}
		return true
	}
	if hasArg(args, "--dry-run") {
		cmdDryRun(args)
		return true
	}
	if strings.HasPrefix(args[0], "-") && firstPositional(args) == "" {
		return false
	}
	modelWord := args[0]
	if strings.HasPrefix(modelWord, "-") {
		modelWord = firstPositional(args)
	}
	if modelWord == "" || !firstWordCouldBeAModel(modelWord) {
		fmt.Fprintf(os.Stderr, "unknown command %q\n", args[0])
		usage()
		os.Exit(2)
	}
	cmdLaunch(args)
	return true
}

// formatCommand is the argv identity: exact-admission, recovery and calibration
// compare it, and the "[ggrun] launch:" backend log records it (the preimage of
// any persisted argv hash). It is platform-independent; do not change its
// output. Use displayCommand for commands printed for a person to replay.
func formatCommand(args []string) string {
	quoted := make([]string, len(args))
	for i, arg := range args {
		quoted[i] = shellQuote(arg)
	}
	return strings.Join(quoted, " ")
}

// configHealthTimeout is the user's HEALTH_TIMEOUT (seconds), zero when unset.
func configHealthTimeout(cfg *config.Config) time.Duration {
	if cfg == nil || cfg.HealthTimeout <= 0 {
		return 0
	}
	return time.Duration(cfg.HealthTimeout) * time.Second
}

// autoStartupTimeout is a model's size-scaled startup ceiling. An ordinary
// start's no-progress window starts from it (startLoadWindow): the start
// fails only when no load signal grew for that long. Optimizer challengers
// and restorations keep it as a hard total, and the calibration budget prices
// unobserved loads at it.
func autoStartupTimeout(model *placement.ModelProfile) time.Duration {
	if model == nil {
		return 2 * time.Minute
	}
	totalSizeMB := float64(model.SizeBytes) / (1024 * 1024)
	timeoutSec := 240.0 + totalSizeMB/1700.0
	if timeoutSec < 60 {
		timeoutSec = 60
	}
	if model.IsMoE && totalSizeMB > 100*1024 {
		timeoutSec = 900
	}
	return time.Duration(timeoutSec*2) * time.Second
}

const longModelLoadWarningThresholdBytes int64 = 64 * 1024 * 1024 * 1024

// longModelLoadWarning is deliberately informational, not another consent
// prompt. Large resident/offloaded checkpoints can spend minutes in a contained
// allocation probe and may need one corrected retry; say that before the first
// backend load so an otherwise quiet terminal is not mistaken for a hang.
func longModelLoadWarning(model *placement.ModelProfile, window time.Duration) string {
	return longModelLoadWarningLimit(model, window, 0)
}

// longModelLoadWarningLimit names how a start ends: after window without load
// progress, or at the user's HEALTH_TIMEOUT when that is set.
func longModelLoadWarningLimit(model *placement.ModelProfile, window, healthTimeout time.Duration) string {
	if model == nil {
		return ""
	}
	sizeBytes := model.SizeBytes
	if sizeBytes <= 0 && model.TotalSizeMB > 0 {
		sizeBytes = int64(model.TotalSizeMB) * 1024 * 1024
	}
	if sizeBytes < longModelLoadWarningThresholdBytes {
		return ""
	}
	kind := "model"
	if model.IsMoE {
		kind = "MoE model"
	}
	limit := fmt.Sprintf("stops only after %s without load progress", window)
	if healthTimeout > 0 {
		limit = fmt.Sprintf("stops at HEALTH_TIMEOUT %s", healthTimeout)
	}
	return fmt.Sprintf(
		"[launch] Long first load ahead: this %s is %s. Allocation measurement and a bounded recovery may load it more than once; each attempt can take several minutes and %s. Progress will continue below.",
		kind, formatModelBytes(sizeBytes), limit,
	)
}

func shellQuote(arg string) string {
	if arg == "" {
		return "''"
	}
	safe := true
	for _, r := range arg {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			continue
		}
		switch r {
		case '@', '%', '_', '+', '=', ':', ',', '.', '/', '-':
			continue
		default:
			safe = false
		}
	}
	if safe {
		return arg
	}
	return "'" + strings.ReplaceAll(arg, "'", "'\\''") + "'"
}

func hasArg(args []string, want string) bool {
	for _, a := range args {
		if a == want {
			return true
		}
	}
	return false
}

// effectiveOpOffloadFlag returns the last --op-offload/--no-op-offload in the
// passthrough arguments ("on"/"off"), or "" when the backend default applies.
func effectiveOpOffloadFlag(args []string) string {
	value := ""
	for _, arg := range args {
		switch arg {
		case "--op-offload":
			value = "on"
		case "--no-op-offload":
			value = "off"
		}
	}
	return value
}

// effectiveKVPlacement is the typed place of the KV cache: --kv-placement, or the
// last --kv-offload/--no-kv-offload in the passthrough arguments, which the
// backend follows whatever the plan says.
func effectiveKVPlacement(typed string, args []string) string {
	if typed != "" && typed != "auto" {
		return typed
	}
	for _, arg := range args {
		switch arg {
		case "-kvo", "--kv-offload":
			typed = "gpu"
		case "-nkvo", "--no-kv-offload":
			typed = "cpu"
		}
	}
	return typed
}

// userExplicitBackendFlag distinguishes command-line intent from a generated
// or config-default optimization already materialized in ExtraArgs. Recovery
// may remove the latter after measured rejection, but must fail closed rather
// than silently changing the former.
func userExplicitBackendFlag(req *launchRequest, flag string) bool {
	if req == nil || strings.TrimSpace(flag) == "" {
		return false
	}
	for _, arg := range req.OriginalArgs {
		if arg == flag || strings.HasPrefix(arg, flag+"=") {
			return true
		}
		if flag == "--swa-full" && (arg == "--no-swa-full" || strings.HasPrefix(arg, "--no-swa-full=")) {
			return true
		}
	}
	return false
}

func loadConfigOrExit() *config.Config {
	cfg, err := config.Load()
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error loading config: %v\n", err)
		os.Exit(2)
	}
	printConfigNotes(cfg)
	return cfg
}

// loadConfig is the config the request was parsed with, or the saved one for a
// request that was not parsed.
func (req *launchRequest) loadConfig() (*config.Config, error) {
	if req.config != nil {
		return req.config, nil
	}
	return config.Load()
}

var configNotes sync.Map // the lines printed so far

// printConfigNotes prints what the user must know about the config, each line
// once: a launch parses its arguments more than once.
func printConfigNotes(cfg *config.Config) {
	for _, note := range cfg.Notes() {
		printConfigNote(note)
	}
}

func printConfigNote(note string) {
	if _, printed := configNotes.LoadOrStore(note, true); !printed {
		fmt.Fprintln(os.Stderr, "[config] "+note)
	}
}

func placementErrorMessage(err error) string {
	if err == nil {
		return ""
	}
	msg := err.Error()
	if !strings.Contains(msg, "Model does not fit") {
		return msg
	}
	if hint := activeLlamaServerMemoryHint(); hint != "" {
		msg += "\n\n" + hint
	}
	return msg
}

type activeLlamaServerProcess struct {
	pid   int
	rssMB int
	cmd   string
}

func activeLlamaServerMemoryHint() string {
	if runtime.GOOS != "linux" {
		return ""
	}
	entries, err := os.ReadDir("/proc")
	if err != nil {
		return ""
	}
	self := os.Getpid()
	procs := make([]activeLlamaServerProcess, 0, 4)
	for _, entry := range entries {
		pid, err := strconv.Atoi(entry.Name())
		if err != nil || pid == self {
			continue
		}
		cmdline, err := os.ReadFile(filepath.Join("/proc", entry.Name(), "cmdline"))
		if err != nil || len(cmdline) == 0 {
			continue
		}
		exe, _ := os.Readlink(filepath.Join("/proc", entry.Name(), "exe"))
		argv0 := string(cmdline)
		if end := strings.IndexByte(argv0, 0); end >= 0 {
			argv0 = argv0[:end]
		}
		if !isLlamaServerExecutable(exe) && !isLlamaServerExecutable(argv0) {
			continue
		}
		cmd := strings.TrimSpace(strings.ReplaceAll(string(cmdline), "\x00", " "))
		if cmd == "" {
			continue
		}
		procs = append(procs, activeLlamaServerProcess{pid: pid, rssMB: procRSSMB(pid), cmd: compactProcessCommand(cmd, 180)})
	}
	if len(procs) == 0 {
		return ""
	}
	sort.Slice(procs, func(i, j int) bool { return procs[i].rssMB > procs[j].rssMB })
	if len(procs) > 3 {
		procs = procs[:3]
	}
	var b strings.Builder
	b.WriteString("Active llama-server process(es) are currently consuming memory; if you are switching models, stop the current server and retry:\n")
	for _, p := range procs {
		if p.rssMB > 0 {
			fmt.Fprintf(&b, "  PID %d: %d MiB RSS — %s\n", p.pid, p.rssMB, p.cmd)
		} else {
			fmt.Fprintf(&b, "  PID %d: %s\n", p.pid, p.cmd)
		}
	}
	return strings.TrimRight(b.String(), "\n")
}

func isLlamaServerExecutable(path string) bool {
	name := strings.ToLower(filepath.Base(strings.TrimSpace(path)))
	return strings.Contains(name, "llama-server") || strings.Contains(name, "ik_llama-server")
}

func procRSSMB(pid int) int {
	data, err := os.ReadFile(filepath.Join("/proc", strconv.Itoa(pid), "status"))
	if err != nil {
		return 0
	}
	for _, line := range strings.Split(string(data), "\n") {
		line = strings.TrimSpace(line)
		if !strings.HasPrefix(line, "VmRSS:") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 2 {
			return 0
		}
		kb, err := strconv.Atoi(fields[1])
		if err != nil {
			return 0
		}
		return (kb + 1023) / 1024
	}
	return 0
}

func compactProcessCommand(cmd string, limit int) string {
	cmd = strings.Join(strings.Fields(cmd), " ")
	if limit <= 0 || len(cmd) <= limit {
		return cmd
	}
	if limit <= 3 {
		return cmd[:limit]
	}
	return cmd[:limit-3] + "..."
}

func benchmarkCompatArgs(args []string) []string {
	out := []string{}
	if model := firstPositional(args); model != "" {
		out = append(out, "--model", filepath.Base(model))
	}
	for i := 0; i < len(args); i++ {
		if args[i] == "--model" || args[i] == "-m" {
			if i+1 < len(args) {
				out = append(out, "--model", filepath.Base(args[i+1]))
				i++
			}
			continue
		}
		if args[i] == "--port" || args[i] == "-port" {
			if i+1 < len(args) {
				out = append(out, "--port", args[i+1])
				i++
			}
			continue
		}
		if key, val, ok := strings.Cut(args[i], "="); ok {
			switch key {
			case "--port", "-port":
				out = append(out, "--port", val)
			case "--model", "-m":
				out = append(out, "--model", filepath.Base(val))
			}
		}
	}
	return out
}

func firstPositional(args []string) string {
	skip := false
	for _, a := range args {
		if skip {
			skip = false
			continue
		}
		if a == "--" {
			return ""
		}
		if strings.HasPrefix(a, "-") {
			skip = a == "--lib-path" || flagTakesValue(a)
			continue
		}
		return a
	}
	return ""
}

func cmdDetect(args []string) {
	if len(args) == 1 && args[0] == "bandwidth" {
		args = []string{"--bandwidth"}
	}
	flags := flag.NewFlagSet("detect", flag.ContinueOnError)
	flags.SetOutput(os.Stderr)
	flags.Usage = func() {
		fmt.Fprintln(os.Stderr, "Usage: ggrun detect [--bandwidth]")
		flags.PrintDefaults()
	}
	measureBandwidth := flags.Bool("bandwidth", false, "measure and cache host/CUDA transfer bandwidth")
	if err := flags.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return
		}
		os.Exit(2)
	}
	if flags.NArg() != 0 {
		fmt.Fprintln(os.Stderr, "Usage: ggrun detect [--bandwidth]")
		os.Exit(2)
	}
	caps, err := detect.Detect()
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
	// GGRUN_EXPERIMENTAL_AMD=1 only: name every GPU the OS lists that ggrun
	// cannot select for a launch, with the reason. The JSON below is unchanged.
	for _, note := range detect.UnusableGPUNotes(caps, detect.HostPCIDisplays()) {
		fmt.Fprintf(os.Stderr, "[detect] %s\n", note)
	}
	cfg, cfgErr := config.Load() // for RESERVED_GPUS
	if *measureBandwidth {
		err := cfgErr
		if err == nil {
			err = reservedGPUsUnsupported("detect --bandwidth", "it measures every NVIDIA card: take the key out of the config for the measurement", cfg, &launchRequest{}, caps, detect.HostCards)
		}
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error: %v\n", err)
			os.Exit(1)
		}
		fmt.Fprintln(os.Stderr, "[detect] measuring host memcpy and pinned CUDA transfer bandwidth...")
		profile, path, measureErr := detect.MeasureAndSaveBandwidth(caps)
		if measureErr != nil {
			fmt.Fprintf(os.Stderr, "Error: %v\n", measureErr)
			os.Exit(1)
		}
		if !detect.ApplyBandwidthProfile(caps, profile) {
			fmt.Fprintln(os.Stderr, "Error: measured bandwidth profile did not match current hardware")
			os.Exit(1)
		}
		fmt.Fprintf(os.Stderr, "[detect] saved hardware-matched bandwidth profile: %s\n", path)
	}
	// The JSON stays what was detected; stderr says what a launch makes of it.
	if cfgErr == nil {
		_, _ = freeGPUsView("detect", cfg, "", false, caps, detect.HostCards)
	}
	data, err := caps.JSON()
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
	fmt.Println(string(data))
}

type launchRequest struct {
	ModelPath   string
	Port        int
	CtxFlag     string
	KVPlacement string
	KVQuality   string
	// KVQualityV forces the V-cache leg (--cache-type-v) to a fixed type while
	// KVQuality still sizes the unified plan. Set by the backend-compatibility
	// retry when a backend rejects a quantized V cache for a model whose K leg
	// may stay compressed; persisted on the request so every later re-plan
	// (OOM recovery, measured-evidence recompute) keeps the override.
	KVQualityV        string
	KVTypeK           string // explicit llama.cpp --cache-type-k override
	KVTypeV           string // explicit llama.cpp --cache-type-v override
	CPUMode           bool
	GPUsFlag          string
	Host              string
	VisionAuto        bool
	MMProjPath        string
	ServerBin         string
	ServerBinExplicit bool
	AppHome           string
	Backend           string
	BackendExplicit   bool
	TuneCache         string
	SpecMode          string
	ForceSpecMoE      bool
	RamBudgetMB       int
	RAMLimitPercent   int
	VRAMHeadroomMB    int
	RAMHeadroomMB     int
	// CgroupHeadroomMB is the headroom the post-launch measured-footprint sizing
	// keeps between the backend's measured non-reclaimable footprint and its hard
	// MemoryMax. 0 keeps the pre-launch plan-derived ceiling (auto re-size off).
	// -1 means unset; the config default applies.
	CgroupHeadroomMB int
	// PlacementHostReserveMB is host RAM placement holds back on top of
	// RAMHeadroomMB without lowering the containment ceiling: the reserve the
	// containment gate requires, set only when re-planning after that gate
	// refused a plan (containHostMemory).
	PlacementHostReserveMB int
	AllowLiveMemoryProbe   bool
	NoMMap                 bool
	ForceMMap              bool
	// SparseLookupLazy is the user's explicit lazy-read choice for sparse
	// lookup tables ("on"/"off"; "" lets placement choose).
	SparseLookupLazy string
	Parallel         int
	ParallelSet      bool // --parallel given explicitly; claude-code mode must not override it
	Threads          int  // --threads; 0 keeps the physical-core default
	CacheRAMMB       int  // --cache-ram; 0 keeps the derived prompt-cache budget
	// MaxCheckpoints overrides the derived --ctx-checkpoints cap. -1 (the zero
	// value of "unset" is 0, so the setter uses a bool) keeps the derived value;
	// the field exists because leaving the flag unparsed let it fall through to
	// ExtraArgs and emit the coordinate twice.
	MaxCheckpoints    int
	MaxCheckpointsSet bool

	// SWAFullWithdrawnForCheckpoints records that a configured --swa-full was
	// dropped because context checkpoints give the prefix reuse it exists for;
	// placement must then keep checkpoints on.
	SWAFullWithdrawnForCheckpoints bool

	ClaudeMaxActive    int // --claude-max-active; 0 means no admission limit
	ClaudeMaxActiveSet bool
	BatchSize          int
	BatchSizeSet       bool
	UBatchSize         int
	UBatchSizeSet      bool
	Benchmark          bool
	WorkerBenchmark    bool // task-specific support/reviewer quality plus throughput
	ClaudeCode         bool
	InstallClaude      bool // --install-claude: install Claude Code without asking
	RemoteClaude       remoteClaudeOptions
	// ClaudeReviewerOverride selects the local reviewer/worker model when
	// Claude Code mode starts its Auto companion: "auto" (and the historical
	// "qwen") resolve to the Qwen3.5-4B worker/reviewer, "qwen2b" forces the
	// small/light Qwen3.5-2B review-only profile, and "nanbeige" forces the
	// Nanbeige4.2 big-MoE worker. Empty means auto. Set via --claude-reviewer.
	ClaudeReviewerOverride string
	// ClaudePenalties is the Claude Code penalty policy (off|late|full) from
	// the config key CLAUDE_PENALTIES or --claude-penalties. Empty means the
	// built-in default. ClaudePenaltiesSet records an explicit flag so it can
	// be refused outside --claude-code.
	ClaudePenalties    string
	ClaudePenaltiesSet bool
	// ClaudeReviewerDisabled routes Auto reviews through the main model
	// (self-review) instead of seating a separate reviewer. It is set either
	// after the user accepts the resident fallback at launch, or up front by
	// --claude-reviewer off, which is the user asking for exactly that.
	ClaudeReviewerDisabled bool
	// ClaudeSearchOff (--no-claude-search) keeps ggrun from wiring its search MCP
	// into Claude Code. GGRUN_CLAUDE_SEARCH=off does the same.
	ClaudeSearchOff   bool
	ClaudeProfile     string   // agent-interactive avoids the automatic parallel-4 floor
	ClaudeResume      string   // session id or "latest": reopen a recorded Claude session
	ClaudeResumeForce bool     // accept a resume whose backend shape no longer matches
	OriginalArgs      []string // launch argv as given, so a resume can reproduce it exactly

	// claudeSelfClassifyApproved marks an interactive yes to a self-classify
	// question this launch; claudeSelfClassifyRemembered marks that the answer
	// came from, or is now in, the per-scope choice store.
	claudeSelfClassifyApproved   bool
	claudeSelfClassifyRemembered bool

	// admittedOracleTotals is the oracle's per-device total (MiB) for the argv
	// the start boundary last started, when the oracle priced exactly it.
	admittedOracleTotals map[int]int
	// vendorSelection is a --gpus amd:<n> or pci:<address> selection of AMD
	// cards (amd_select.go); nil otherwise.
	vendorSelection *vendorSelection
	// reservedDefault says that RESERVED_GPUS, not a typed --gpus, selected the
	// cards (selectDefaultGPUs), keptFree which addresses it keeps free, and
	// amdDefaultServer that AMD_LLAMA_SERVER is the backend. vulkanVisible is
	// the GGML_VK_VISIBLE_DEVICES value proven to show only the NVIDIA cards of
	// such a launch (proveDefaultVulkan).
	reservedDefault, amdDefaultServer bool
	keptFree                          []string
	vulkanVisible                     string
	// amdProfile is the COMPUTE power profile plan of a Vulkan AMD selection
	// (amd_profile.go); nil otherwise.
	amdProfile *amdProfilePlan
	// cardSubset is the card-subset planner's state for this
	// launch (card_subset.go); nil when it is off.
	cardSubset     *cardSubsetState
	contextMinimum int // the chosen minimum context per agent; 0: placement.AgentContextMinimum
	// contextFallback plans what Strategy.Fallback names, without the rules for
	// the context (context_minimum.go). contextRuled says that they changed a plan
	// of this start or kept its recovery from a smaller context; contextNote is
	// the last line about them.
	contextFallback bool
	contextRuled    bool
	contextNote     string
	// verifiedScopeKey is this launch's verified-config key, fixed at the
	// first computation so lookup and save agree.
	verifiedScopeKey   string
	verifiedScopeShape string
	Calibrate          string // "auto" (workflow-validated replay only), "on" (explicit bounded screen), "off"
	// CalibrationScreened marks a non-default configuration selected only by the
	// bounded screen. It may serve this explicit run, but must not leak into the
	// automatic verified-config or MoE placement caches.
	CalibrationScreened bool
	// CalibrationPending prevents verifyAndActivateLaunch from persisting a
	// tuned-looking verified config before the pending optimizer decision has
	// itself passed promotion and been written. Runtime-only.
	CalibrationPending bool
	// startCancel, when closed, ends a backend start in progress, and
	// terminalBusy keeps start output off a terminal Claude Code draws on. The
	// serving loop sets both for its restarts.
	startCancel  <-chan struct{}
	terminalBusy bool
	// AppliedCalibration is the reusable cached decision that this launch or
	// dry-run actually replayed. It is inspect-only: argv still comes from the
	// re-derived winner strategy, never from deserialized flags.
	AppliedCalibration *placement.CalibrationDecision
	NoCachedConfig     bool   // --no-cached-config: derive placement fresh, ignoring cached measurements
	SupportExpert      string // off, auto (installed-only), on
	SupportOnline      bool   // typed official llama.cpp research only
	// SupportOnlineSet is true when the user named --support-online or
	// --no-support-online on the command line. The default (and the config) leave
	// it false, which lets an escalated launch force online research — the advisor
	// is at its best when it can cite official sources for a novel failure. An
	// explicit --no-support-online is a user instruction and is honored even on
	// escalation.
	SupportOnlineSet bool
	// ProfilePolicyIdentity is captured after the GGUF is parsed but before
	// backend/advisor recovery mutates the request. It groups alternative
	// measured argv under one last-known-good family while keeping genuinely
	// different user workload/quality policies isolated.
	ProfilePolicyIdentity string
	// cacheHold links the launch to a running `ggrun cache hold` of its model:
	// its locked RAM is credited back (applyCacheHoldCredit) and every backend
	// start must map the model (cacheHoldLoadModeCheck). nil without a hold.
	cacheHold          *cacheHoldRef
	EmitServerArgvJSON bool // dry-run machine interface for reproducible benchmark harnesses
	// InventoryPath names a captured hardware inventory (detect.Capabilities JSON)
	// to plan against instead of the live machine. Accepted on dry-run only; a
	// real launch refuses it, because provisional plans are not admission proof.
	InventoryPath string
	SpecDraftMax  int // internal spec-test ceiling; not a public launch override
	ExtraArgs     []string
	// ChatTemplateOverride names a chat-template catalog entry (pkg/chattemplate)
	// the user explicitly selected with --chat-template. It forces that entry's
	// corrected template regardless of the model's arch/basename, and overrides
	// any automatic catalog match.
	ChatTemplateOverride string
	// DisabledBackendFlags records generated optimizations that this exact
	// model/backend pairing is known (or measured) not to support. It is launch
	// state rather than configuration: applying it after every argument rebuild
	// keeps placement and calibration retries from reintroducing a bad flag.
	DisabledBackendFlags map[string]string
	// DisabledBackendFlagValues marks rejected generated options that consume
	// the following argv token, so filtering cannot leave an orphan value.
	DisabledBackendFlagValues map[string]bool
	// ReviewerReservation holds the Claude Auto reviewer's placement companion
	// for the whole launch. placementOptionsFromRequest attaches it to every
	// Compute — including OOM/preflight/spec re-plans — so the reviewer's VRAM
	// stays reserved no matter which path recomputes the strategy.
	ReviewerReservation *placement.CompanionReservation
	// DenseOffloadPrompt, when set, is attached to every Compute via
	// placementOptionsFromRequest so placement can ASK the user before silently
	// offloading a dense model to system RAM. The launcher installs it once in
	// cmdLaunch; assumeYes / non-terminal callers leave it nil and keep the
	// historical silent host-offload behavior.
	DenseOffloadPrompt placement.DenseCPUOffloadPromptFunc
	// ReviewerProfile freezes the verified worker/model/backend choice before
	// placement so downloads or backend updates cannot change seats mid-launch.
	ReviewerProfile *claudeCompanionProfile
	// AdvisorVRAMPenaltyMB shrinks a device's usable VRAM for the next re-plan.
	// It is how a bounded move_expert_layer decision reaches the packer: the
	// advisor names a device and a layer count, and the deterministic planner
	// re-packs every GPU around the reduced budget. No model-produced value ever
	// becomes argv — only this integer, and only after ValidateDecision.
	AdvisorVRAMPenaltyMB map[int]int
	// BackendUnavailableReason carries why auto backend selection refused a
	// launch, so the nil-backend callers surface the real cause instead of the
	// generic "no llama-server binary found". Set when FAIL-CLOSED auto
	// selection rejects every candidate for a model architecture.
	BackendUnavailableReason string
	// stagedModelPath is the server's -m when lookup-table staging serves the
	// model from its stage directory (ngram_stage.go); "" means ModelPath.
	// Everything else (companions, identity, records) keeps using ModelPath.
	// Derived at launch, not parsed from flags: unexported, so request
	// snapshots (the launch-flag golden) do not carry it.
	stagedModelPath string
	// portTyped: the port came from --port, so a taken one is refused.
	// movedFromPort: the taken port ggrun left for Port; evidence stays keyed on it.
	portTyped     bool
	portFixed     bool // PORT_AUTO=false: the configured port is not left either
	movedFromPort int
	// argvCacheDir is the saved cache directory while a dry run plans on its
	// private copy: a path the argv names is the launch's.
	argvCacheDir string
	// config is the config this request was parsed with. It holds the flags that
	// set a config value, so it is never saved.
	config *config.Config
	// savedFlags are the server's flags that came from the config file, in
	// ggrun's spelling. ExtraArgs holds them as the backend reads them
	// (fitSavedFlags).
	savedFlags []string
}

const (
	claudeProfileInteractive = "agent-interactive"
	claudeProfileParallel    = "agent-parallel"
)

func parseLaunchArgs(args []string) (*launchRequest, error) {
	originalArgs := append([]string(nil), args...)
	args, remoteOptions, remoteErr := extractRemoteClaudeArgs(args)
	if remoteErr != nil {
		return nil, remoteErr
	}
	cfg, err := config.Load()
	if err != nil {
		return nil, fmt.Errorf("load config: %w", err)
	}
	args, passedOn, err := cfg.MergeArgs(args)
	printConfigNotes(cfg)
	if err != nil {
		return nil, err
	}
	args, formErr := normalizeLaunchFlagForms(args)
	if formErr != nil {
		return nil, formErr
	}
	backendExplicit := configuredBackendExplicit(cfg.Backend)
	req := &launchRequest{
		RemoteClaude:         remoteOptions,
		Port:                 cfg.Port,
		portFixed:            !cfg.PortAuto,
		CtxFlag:              cfg.CtxValue(),
		KVPlacement:          cfg.KVPlacement,
		KVQuality:            cfg.KVQuality,
		Host:                 cfg.Host,
		VisionAuto:           cfg.Vision,
		ServerBin:            cfg.LlamaServer,
		AppHome:              cfg.AppHome,
		Backend:              cfg.Backend,
		BackendExplicit:      backendExplicit,
		SpecMode:             cfg.Spec,
		Parallel:             cfg.Parallel,
		RamBudgetMB:          parseBudgetMB(cfg.RamBudget),
		RAMLimitPercent:      cfg.RAMLimitPercent,
		VRAMHeadroomMB:       parseBudgetMB(cfg.VRAMHeadroom),
		RAMHeadroomMB:        parseBudgetMB(cfg.RAMHeadroom),
		CgroupHeadroomMB:     cfg.CgroupHeadroomMB,
		AllowLiveMemoryProbe: cfg.AllowLiveMemoryProbe,
		OriginalArgs:         originalArgs,
		SupportExpert:        cfg.SupportExpert,
		SupportOnline:        cfg.SupportOnline,
		ClaudePenalties:      cfg.ClaudePenalties,
		ExtraArgs:            passedOn,
		savedFlags:           slices.Clone(passedOn),
		config:               cfg,
		contextFallback:      os.Getenv(contextFallbackEnv) != "",
	}
	if cfg.SWAFull {
		req.ExtraArgs = append(req.ExtraArgs, "--swa-full")
	}
	if req.Port == 0 {
		req.Port = 8081
	}
	if req.KVPlacement == "" {
		req.KVPlacement = "auto"
	}
	if req.KVQuality == "" {
		req.KVQuality = "auto"
	}
	if req.Host == "" {
		req.Host = "127.0.0.1"
	}
	if req.SpecMode == "" {
		req.SpecMode = "off"
	}

	for i := 0; i < len(args); i++ {
		a := args[i]
		if key, val, ok := strings.Cut(a, "="); ok && strings.HasPrefix(key, "-") {
			switch key {
			case "--allow-live-memory-probe":
				req.AllowLiveMemoryProbe = val == "" || parseBoolFlag(val)
				continue
			case "--install-claude":
				req.InstallClaude = val == "" || parseBoolFlag(val)
				continue
			case "--support-expert":
				mode, err := config.NormalizeSupportExpert(val)
				if err != nil {
					return nil, fmt.Errorf("%s: %w", key, err)
				}
				req.SupportExpert = mode
				continue
			case "--claude-penalties":
				mode, err := config.NormalizeClaudePenalties(val)
				if err != nil {
					return nil, fmt.Errorf("%s: %w", key, err)
				}
				req.ClaudePenalties, req.ClaudePenaltiesSet = mode, true
				continue
			case "--support-online":
				req.SupportOnline = val == "" || parseBoolFlag(val)
				req.SupportOnlineSet = true
				continue
			case "--no-support-online":
				req.SupportOnline = !(val == "" || parseBoolFlag(val))
				req.SupportOnlineSet = true
				continue
			case "--model", "-m":
				req.ModelPath = val
				continue
			case "--port", "-port":
				port, err := config.ParsePort(val)
				if err != nil {
					return nil, fmt.Errorf("%s: %w", key, err)
				}
				req.Port, req.portTyped = port, true
				continue
			case "--ctx", "-ctx", "--ctx-size", "-c":
				req.CtxFlag = val
				continue
			case "--kv", "-kv", "--kv-placement":
				req.KVPlacement = val
				continue
			case "--kv-quality", "-kv-quality":
				req.KVQuality = val
				continue
			case "--cache-type-k", "-ctk":
				req.KVTypeK = val
				continue
			case "--cache-type-v", "-ctv":
				req.KVTypeV = val
				continue
			case "--gpus", "-gpus":
				req.GPUsFlag = val
				continue
			case "--host":
				req.Host = val
				continue
			case "--mmproj":
				if val == "auto" {
					req.VisionAuto = true
				} else {
					req.MMProjPath = val
				}
				continue
			case "--server-bin":
				req.ServerBin = val
				req.ServerBinExplicit = true
				continue
			case "--backend":
				req.Backend, req.BackendExplicit = parseBackendFlag(val)
				continue
			case "--tune-cache":
				return nil, errAITuneRemoved(key)
			case "--rounds": // spec-test's measurement rounds; read there
				continue
			case "--ram-budget":
				budget, err := parseBudgetFlag(key, val)
				if err != nil {
					return nil, err
				}
				req.RamBudgetMB = budget
				continue
			case "--ram-limit-percent":
				percent, err := config.ParseRAMLimitPercent(val)
				if err != nil {
					return nil, fmt.Errorf("%s: %w", key, err)
				}
				req.RAMLimitPercent = percent
				continue
			case "--vram-headroom":
				budget, err := parseBudgetFlag(key, val)
				if err != nil {
					return nil, err
				}
				req.VRAMHeadroomMB = budget
				continue
			case "--ram-headroom":
				budget, err := parseBudgetFlag(key, val)
				if err != nil {
					return nil, err
				}
				req.RAMHeadroomMB = budget
				continue
			case "--no-mmap", "--mmap":
				// Loading flags are folded once, in argv order, together with
				// native --load-mode spellings (normalizePlacementAwareExtraArgs).
				req.ExtraArgs = append(req.ExtraArgs, key+"="+strconv.FormatBool(val == "" || parseBoolFlag(val)))
				continue
			case "--swa-full":
				req.ExtraArgs = setPassthroughBoolFlag(req.ExtraArgs, "--swa-full", val == "" || parseBoolFlag(val))
				continue
			case "--no-swa-full":
				disabled := val == "" || parseBoolFlag(val)
				req.ExtraArgs = setPassthroughBoolFlag(req.ExtraArgs, "--swa-full", !disabled)
				continue
			case "--spec":
				req.SpecMode = val
				continue
			case "--parallel":
				parallel, err := parsePositiveFlag(key, val)
				if err != nil {
					return nil, err
				}
				req.Parallel = parallel
				req.ParallelSet = true
				continue
			case "--threads", "-t":
				threads, err := parsePositiveFlag(key, val)
				if err != nil {
					return nil, err
				}
				req.Threads = threads
				continue
			case "--cache-ram", "-cram":
				cram, err := parsePositiveFlag(key, val)
				if err != nil {
					return nil, err
				}
				req.CacheRAMMB = cram
				continue
			case "--ctx-checkpoints", "-ctxcp":
				// Without this case the token falls through to ExtraArgs and the
				// argv carries the coordinate twice — the derived value and this
				// one. llama.cpp keeps the last, so it appeared to work, but two
				// values for one coordinate is exactly the partial overlay
				// invariant 2 forbids and ambiguous to diff.
				cps, err := parseNonNegativeFlag(key, val)
				if err != nil {
					return nil, err
				}
				req.MaxCheckpoints, req.MaxCheckpointsSet = cps, true
				continue
			case "--claude-max-active":
				limit, err := parseNonNegativeFlag(key, val)
				if err != nil {
					return nil, err
				}
				req.ClaudeMaxActive = limit
				req.ClaudeMaxActiveSet = true
				continue
			case "--batch-size", "-b":
				batch, err := parsePositiveFlag(key, val)
				if err != nil {
					return nil, err
				}
				req.BatchSize, req.BatchSizeSet = batch, true
				continue
			case "--ubatch-size", "-ub":
				ubatch, err := parsePositiveFlag(key, val)
				if err != nil {
					return nil, err
				}
				req.UBatchSize, req.UBatchSizeSet = ubatch, true
				continue
			case "--claude-profile":
				profile, err := parseClaudeProfile(key, val)
				if err != nil {
					return nil, err
				}
				req.ClaudeProfile = profile
				continue
			case "--claude-reviewer":
				reviewer, err := parseClaudeReviewer(key, val)
				if err != nil {
					return nil, err
				}
				req.ClaudeReviewerOverride = reviewer
				continue
			case "--claude-resume":
				req.ClaudeResume, req.ClaudeCode = val, true
				continue
			case "--inventory":
				// Must be handled here as well as in the bare-token switch: the
				// `--flag=value` spelling never reaches that switch, and an
				// unhandled token falls through to ExtraArgs — which would plan
				// against the LIVE machine while the user believed they had
				// modelled another, and would hand the literal token to the
				// backend. A value must be present: `--inventory=` is an error
				// rather than a silent empty path that plans against the live box.
				if val == "" {
					return nil, fmt.Errorf("--inventory: needs a path (use `-` for stdin)")
				}
				req.InventoryPath = val
				continue
			case "--chat-template":
				// --chat-template doubles as llama.cpp's built-in template selector
				// (e.g. "--chat-template chatml"). When the value names a
				// chat-template catalog entry, it forces that corrected template;
				// otherwise it stays a passthrough backend flag like today.
				if entry, ok := chattemplate.ResolveOverride(val); ok {
					req.ChatTemplateOverride = entry.Name
					continue
				}
				// Same tokens as the space form, and once: without this
				// continue the main switch passed it to the backend again.
				req.ExtraArgs = append(req.ExtraArgs, key, val)
				continue
			}
		}
		next := func() (string, error) {
			if i+1 >= len(args) {
				return "", fmt.Errorf("%s requires a value", a)
			}
			i++
			return args[i], nil
		}
		switch a {
		case "--allow-live-memory-probe":
			req.AllowLiveMemoryProbe = true
			continue
		case "--support-online":
			req.SupportOnline = true
			req.SupportOnlineSet = true
			continue
		case "--no-support-online":
			req.SupportOnline = false
			req.SupportOnlineSet = true
			continue
		case "--support-expert":
			v, err := next()
			if err != nil {
				return nil, err
			}
			mode, err := config.NormalizeSupportExpert(v)
			if err != nil {
				return nil, fmt.Errorf("%s: %w", a, err)
			}
			req.SupportExpert = mode
			continue
		case "--claude-penalties":
			v, err := next()
			if err != nil {
				return nil, err
			}
			mode, err := config.NormalizeClaudePenalties(v)
			if err != nil {
				return nil, fmt.Errorf("%s: %w", a, err)
			}
			req.ClaudePenalties, req.ClaudePenaltiesSet = mode, true
			continue
		case "--benchmark":
			req.Benchmark = true
			continue
		case "--worker-benchmark":
			req.WorkerBenchmark = true
			continue
		case "--calibrate":
			v, err := next()
			if err != nil {
				return nil, err
			}
			mode, err := parseCalibrateMode(v)
			if err != nil {
				return nil, err
			}
			req.Calibrate = mode
			continue
		case "--ai-tune", "--retune", "--show-configs", "--tune-cache":
			return nil, errAITuneRemoved(a)
		case "--rounds": // spec-test's measurement rounds; read there
			if _, err := next(); err != nil {
				return nil, err
			}
		case "--dry-run", "--emit-server-argv-json", "--download", "--keep-alive":
			if a == "--emit-server-argv-json" {
				req.EmitServerArgvJSON = true
			}
			continue
		case "--inventory":
			v, err := next()
			if err != nil {
				return nil, err
			}
			req.InventoryPath = v
			continue
		case "--model", "-m":
			v, err := next()
			if err != nil {
				return nil, err
			}
			req.ModelPath = v
		case "--port", "-port":
			v, err := next()
			if err != nil {
				return nil, err
			}
			port, err := config.ParsePort(v)
			if err != nil {
				return nil, fmt.Errorf("%s: %w", a, err)
			}
			req.Port, req.portTyped = port, true
		case "--ctx", "-ctx", "--ctx-size", "-c":
			v, err := next()
			if err != nil {
				return nil, err
			}
			req.CtxFlag = v
		case "--kv", "-kv", "--kv-placement":
			v, err := next()
			if err != nil {
				return nil, err
			}
			req.KVPlacement = v
		case "--kv-quality", "-kv-quality":
			v, err := next()
			if err != nil {
				return nil, err
			}
			req.KVQuality = v
		case "--cache-type-k", "-ctk":
			v, err := next()
			if err != nil {
				return nil, err
			}
			req.KVTypeK = v
		case "--cache-type-v", "-ctv":
			v, err := next()
			if err != nil {
				return nil, err
			}
			req.KVTypeV = v
		case "--cpu", "-cpu":
			req.CPUMode = true
		case "--gpus", "-gpus":
			v, err := next()
			if err != nil {
				return nil, err
			}
			req.GPUsFlag = v
		case "--host":
			v, err := next()
			if err != nil {
				return nil, err
			}
			req.Host = v
		case "--vision", "-vision":
			req.VisionAuto = true
		case "--claude-code":
			req.ClaudeCode = true
		case "--install-claude":
			req.InstallClaude = true
		case "--no-claude-search":
			req.ClaudeSearchOff = true
		case "--claude-reviewer":
			v, err := next()
			if err != nil {
				return nil, err
			}
			reviewer, err := parseClaudeReviewer(a, v)
			if err != nil {
				return nil, err
			}
			req.ClaudeReviewerOverride = reviewer
		case "--chat-template":
			v, err := next()
			if err != nil {
				return nil, err
			}
			if entry, ok := chattemplate.ResolveOverride(v); ok {
				req.ChatTemplateOverride = entry.Name
				break
			}
			req.ExtraArgs = append(req.ExtraArgs, a, v)
		case "--claude-resume":
			v, err := next()
			if err != nil {
				return nil, err
			}
			// Resuming a Claude session is only meaningful in Claude Code mode.
			req.ClaudeResume, req.ClaudeCode = v, true
		case "--claude-resume-force":
			req.ClaudeResumeForce = true
		case "--no-cached-config":
			req.NoCachedConfig = true
		case "--claude-profile":
			v, err := next()
			if err != nil {
				return nil, err
			}
			profile, err := parseClaudeProfile(a, v)
			if err != nil {
				return nil, err
			}
			req.ClaudeProfile = profile
		case "--no-mmap", "--mmap":
			// Folded once, in argv order, with --load-mode (see above).
			req.ExtraArgs = append(req.ExtraArgs, a)
		case "--swa-full":
			req.ExtraArgs = setPassthroughBoolFlag(req.ExtraArgs, "--swa-full", true)
		case "--no-swa-full":
			req.ExtraArgs = setPassthroughBoolFlag(req.ExtraArgs, "--swa-full", false)
		case "--mmproj":
			v, err := next()
			if err != nil {
				return nil, err
			}
			if v == "auto" {
				req.VisionAuto = true
			} else {
				req.MMProjPath = v
			}
		case "--server-bin":
			v, err := next()
			if err != nil {
				return nil, err
			}
			req.ServerBin = v
			req.ServerBinExplicit = true
		case "--backend":
			v, err := next()
			if err != nil {
				return nil, err
			}
			req.Backend, req.BackendExplicit = parseBackendFlag(v)
		case "--ram-budget":
			v, err := next()
			if err != nil {
				return nil, err
			}
			budget, err := parseBudgetFlag(a, v)
			if err != nil {
				return nil, err
			}
			req.RamBudgetMB = budget
		case "--ram-limit-percent":
			v, err := next()
			if err != nil {
				return nil, err
			}
			percent, err := config.ParseRAMLimitPercent(v)
			if err != nil {
				return nil, fmt.Errorf("%s: %w", a, err)
			}
			req.RAMLimitPercent = percent
		case "--vram-headroom":
			v, err := next()
			if err != nil {
				return nil, err
			}
			budget, err := parseBudgetFlag(a, v)
			if err != nil {
				return nil, err
			}
			req.VRAMHeadroomMB = budget
		case "--ram-headroom":
			v, err := next()
			if err != nil {
				return nil, err
			}
			budget, err := parseBudgetFlag(a, v)
			if err != nil {
				return nil, err
			}
			req.RAMHeadroomMB = budget
		case "--cgroup-headroom":
			v, err := next()
			if err != nil {
				return nil, err
			}
			n, err := strconv.Atoi(v)
			if err != nil || n < 0 {
				return nil, fmt.Errorf("%s: must be a non-negative MiB amount (0 disables the post-launch measured re-size)", a)
			}
			req.CgroupHeadroomMB = n
		case "--spec":
			v, err := next()
			if err != nil {
				return nil, err
			}
			req.SpecMode = v
		case "--parallel":
			v, err := next()
			if err != nil {
				return nil, err
			}
			parallel, err := parsePositiveFlag(a, v)
			if err != nil {
				return nil, err
			}
			req.Parallel = parallel
			req.ParallelSet = true
		case "--threads", "-t":
			v, err := next()
			if err != nil {
				return nil, err
			}
			threads, err := parsePositiveFlag(a, v)
			if err != nil {
				return nil, err
			}
			req.Threads = threads
		case "--cache-ram", "-cram":
			v, err := next()
			if err != nil {
				return nil, err
			}
			cram, err := parsePositiveFlag(a, v)
			if err != nil {
				return nil, err
			}
			req.CacheRAMMB = cram
		case "--ctx-checkpoints", "-ctxcp":
			v, err := next()
			if err != nil {
				return nil, err
			}
			cps, err := parseNonNegativeFlag(a, v)
			if err != nil {
				return nil, err
			}
			req.MaxCheckpoints, req.MaxCheckpointsSet = cps, true
		case "--claude-max-active":
			v, err := next()
			if err != nil {
				return nil, err
			}
			limit, err := parseNonNegativeFlag(a, v)
			if err != nil {
				return nil, err
			}
			req.ClaudeMaxActive = limit
			req.ClaudeMaxActiveSet = true
		case "--batch-size", "-b":
			v, err := next()
			if err != nil {
				return nil, err
			}
			batch, err := parsePositiveFlag(a, v)
			if err != nil {
				return nil, err
			}
			req.BatchSize, req.BatchSizeSet = batch, true
		case "--ubatch-size", "-ub":
			v, err := next()
			if err != nil {
				return nil, err
			}
			ubatch, err := parsePositiveFlag(a, v)
			if err != nil {
				return nil, err
			}
			req.UBatchSize, req.UBatchSizeSet = ubatch, true
		case "--force-spec-moe":
			req.ForceSpecMoE = true
		case "--":
			req.ExtraArgs = append(req.ExtraArgs, args[i+1:]...)
			i = len(args)
		default:
			if strings.HasPrefix(a, "-") {
				req.ExtraArgs = append(req.ExtraArgs, a)
				if unknownFlagTakesNext(args, i, req.ModelPath != "") {
					i++
					req.ExtraArgs = append(req.ExtraArgs, args[i])
				}
				continue
			}
			if req.ModelPath == "" {
				req.ModelPath = a
			} else {
				req.ExtraArgs = append(req.ExtraArgs, a)
			}
		}
	}
	if err := gpusFlagSyntaxError(req.GPUsFlag); err != nil {
		return nil, fmt.Errorf("--gpus: %w", err)
	}
	if req.ClaudeProfile != "" && !req.ClaudeCode {
		return nil, fmt.Errorf("--claude-profile requires --claude-code")
	}
	if req.ClaudeProfile == config.Auto {
		req.ClaudeProfile = ""
	}
	if req.ClaudePenaltiesSet && !req.ClaudeCode {
		return nil, fmt.Errorf("--claude-penalties requires --claude-code")
	}
	// Every --claude-reviewer value is gated the same way. "auto" was once
	// exempt because it merely restated the default, but it is a real choice
	// now (it selects the Qwen3.5-4B companion), and letting it pass without
	// --claude-code would silently accept a flag that can never take effect.
	if req.ClaudeReviewerOverride != "" && !req.ClaudeCode {
		return nil, fmt.Errorf("--claude-reviewer requires --claude-code")
	}
	// "off" is a placement decision, not a model choice: seat no reviewer at
	// all. Setting it here means every downstream gate that already honours
	// ClaudeReviewerDisabled (the reservation, the proactive VRAM gate, the
	// reviewer launch) needs no new special case, and the router sees no
	// separate reviewer and self-classifies with its usual notice.
	if req.ClaudeReviewerOverride == claudeReviewerOff {
		req.ClaudeReviewerDisabled = true
	}
	if cfg.PortAuto && cfg.IsExplicit("PORT_AUTO") && userExplicitBackendFlag(req, "--port-auto") {
		req.portTyped = false // typed as well: --port names the first choice
	}
	if err := resolveKVCacheTypeFlags(req); err != nil {
		return nil, err
	}
	if err := fitCacheToFlashAttention(req); err != nil {
		return nil, err
	}
	if req.BatchSizeSet && req.UBatchSizeSet && req.BatchSize < req.UBatchSize {
		return nil, fmt.Errorf("--batch-size (%d) must be at least --ubatch-size (%d)", req.BatchSize, req.UBatchSize)
	}
	if req.GPUsFlag != "" && userExplicitBackendFlag(req, "--reserved-gpus") {
		return nil, errors.New("--reserved-gpus chooses cards for a launch without --gpus")
	}
	if err := validateRemoteClaude(req); err != nil {
		return nil, err
	}
	req.ExtraArgs = normalizePlacementAwareExtraArgs(req, req.ExtraArgs)
	if req.cardSubset, err = cardSubsetFromEnv(plannerSetting(req)); err != nil {
		return nil, err
	}
	return req, nil
}

// plannerSetting is what cardSubsetFromEnv reads: --planner, --planner-layout and
// their config keys by the names of the environment. The config has read the
// environment as well; only a GGRUN_PLANNER it does not know is handed over from
// there, to be refused.
func plannerSetting(req *launchRequest) func(string) string {
	return func(name string) string {
		key := strings.TrimPrefix(name, "GGRUN_")
		if v := req.config.Option(key); v != config.Auto {
			return v
		}
		flag := "--" + strings.ToLower(strings.ReplaceAll(key, "_", "-"))
		o, _ := config.OptionByFlag(flag)
		if _, err := o.Normalize(os.Getenv(name)); err != nil && !userExplicitBackendFlag(req, flag) {
			return os.Getenv(name)
		}
		return ""
	}
}

func parseClaudeProfile(flag, value string) (string, error) {
	profile := strings.ToLower(strings.TrimSpace(value))
	switch profile {
	case config.Auto, claudeProfileInteractive, claudeProfileParallel:
		return profile, nil
	default:
		return "", fmt.Errorf("%s must be %q, %q or %q, got %q", flag, config.Auto, claudeProfileInteractive, claudeProfileParallel, value)
	}
}

const (
	claudeReviewerAuto     = "auto"
	claudeReviewerQwen     = "qwen"
	claudeReviewerQwen2B   = "qwen2b"
	claudeReviewerNanbeige = "nanbeige"
	// claudeReviewerOff seats no separate reviewer at all. It is the user
	// asking for self-review outright, which is why it is the one value that
	// sets ClaudeReviewerDisabled straight from the command line.
	claudeReviewerOff = "off"
)

func parseClaudeReviewer(flag, value string) (string, error) {
	reviewer := strings.ToLower(strings.TrimSpace(value))
	switch reviewer {
	case claudeReviewerAuto, claudeReviewerQwen, claudeReviewerQwen2B, claudeReviewerNanbeige, claudeReviewerOff:
		return reviewer, nil
	default:
		return "", fmt.Errorf("%s must be %q, %q, %q, %q or %q, got %q", flag, claudeReviewerAuto, claudeReviewerQwen, claudeReviewerQwen2B, claudeReviewerNanbeige, claudeReviewerOff, value)
	}
}

const (
	calibrateAuto = "auto"
	calibrateOn   = "on"
	calibrateOff  = "off"
)

func parseCalibrateMode(value string) (string, error) {
	mode := strings.ToLower(strings.TrimSpace(value))
	switch mode {
	case calibrateAuto, calibrateOn, calibrateOff:
		return mode, nil
	default:
		return "", fmt.Errorf("--calibrate must be %q, %q, or %q, got %q", calibrateAuto, calibrateOn, calibrateOff, value)
	}
}

// effectiveClaudeProfile turns the omitted profile into an explicit runtime
// policy. Keeping this separate from parsing makes the default and an explicit
// --claude-profile agent-parallel share placement/probe evidence: their
// scheduling behavior is identical.
func effectiveClaudeProfile(req *launchRequest) string {
	if req == nil || !req.ClaudeCode {
		return ""
	}
	if req.ClaudeProfile == claudeProfileInteractive {
		return claudeProfileInteractive
	}
	return claudeProfileParallel
}

// requestWorkloadProfile scopes placement/probe evidence to a versioned Claude
// scheduling profile. A non-empty value deliberately does not match legacy
// generic cache entries, which were never validation for an agent workload.
func requestWorkloadProfile(req *launchRequest, model *placement.ModelProfile) string {
	profile := effectiveClaudeProfile(req)
	if profile == "" && (req == nil || (!req.BatchSizeSet && !req.UBatchSizeSet)) {
		return ""
	}
	if profile == "" {
		profile = "explicit-batch"
	}
	return fmt.Sprintf("claude-%s-v4:%s", profile, requestSamplingProfile(req, model))
}

func requestWorkloadConcurrency(req *launchRequest) int {
	if req == nil {
		return 1
	}
	if req.ClaudeCode && effectiveClaudeProfile(req) == claudeProfileInteractive {
		if req.ParallelSet && req.Parallel > 0 {
			return min(8, req.Parallel)
		}
		return 1
	}
	if req.ClaudeCode && effectiveClaudeProfile(req) == claudeProfileParallel {
		if req.ClaudeMaxActive > 0 {
			return min(8, req.ClaudeMaxActive)
		}
		if req.Parallel > 0 {
			// LLM_PARALLEL is also the ordinary server default, which is one on a
			// fresh install. The agent-parallel profile itself declares at least
			// two independently runnable turns; treating that inherited one as the
			// workload demand made both the cost model and live A/B measure p1 and
			// therefore incapable of learning whether p2 reduced workflow time.
			// Larger configured values remain useful declared demand, while the
			// automatic slot count is still only a capacity ceiling.
			return min(8, max(2, req.Parallel))
		}
		return 2
	}
	if req.Parallel > 0 {
		return min(8, req.Parallel)
	}
	return 1
}

// evidenceBackendCacheTag gives placement/probe evidence an exact backend-build
// namespace. Backend tags identify a flag dialect, not a binary: a rebuilt
// mainline server or a fork under the same "llama" tag can have different graph
// allocation behavior and must never inherit old fit/OOM evidence.
func evidenceBackendCacheTag(be *backendInfo) string {
	tag := "llama"
	if be != nil && strings.TrimSpace(be.Tag) != "" {
		tag = strings.TrimSpace(be.Tag)
	}
	if be != nil && strings.TrimSpace(be.Identity) != "" {
		return tag + "@" + strings.TrimSpace(be.Identity)
	}
	return tag
}

// probeEvidenceCacheTag is the placement and probe cache namespace of a
// backend build. A build reached through a non-CUDA device dialect it is not
// named for (a "llama" build under a Vulkan or ROCm selection) gets the dialect
// added: its log rows were mapped from that dialect's device names, so what it
// measured is no evidence for the same build serving CUDA rows on the same
// cards, nor the reverse. Every CUDA-family tag, and a build already tagged by
// its dialect, keeps today's namespace.
func probeEvidenceCacheTag(be *backendInfo) string {
	tag := evidenceBackendCacheTag(be)
	if admissionRowPrefix(be) == "" || strings.EqualFold(strings.TrimSpace(be.Tag), be.Dialect) {
		return tag
	}
	return tag + "|dialect=" + strings.ToLower(be.Dialect)
}

func scopedProbeBackendTag(req *launchRequest, model *placement.ModelProfile, be *backendInfo) string {
	tag := placement.ScopedBackendCacheTag(probeEvidenceCacheTag(be), requestWorkloadProfile(req, model))
	return placement.ScopedBackendFeatureTag(tag, req != nil && hasArg(req.ExtraArgs, "--swa-full"))
}

func scopedProbeBackendTagForStrategy(req *launchRequest, model *placement.ModelProfile, be *backendInfo, strategy *placement.Strategy) string {
	workload := requestWorkloadProfile(req, model)
	if strategy != nil {
		workload = placement.SpecWorkloadProfile(workload, strategy.Draft)
	}
	tag := placement.ScopedBackendCacheTag(probeEvidenceCacheTag(be), workload)
	swaFull := req != nil && hasArg(req.ExtraArgs, "--swa-full")
	policy := placement.SparseLookupPolicy("")
	if strategy != nil {
		swaFull = strategy.SWAFull
		policy = strategy.SparseLookupPolicy
	}
	tag = placement.CardSubsetScopedTag(placement.ScopedBackendFeatureTag(tag, swaFull), strategy)
	return placement.SparseLookupScopedTag(tag, policy)
}

// resolveKVCacheTypeFlags turns llama.cpp's direct K/V flags into one planned
// cache type. ggrun currently owns K and V as a pair, which means it can size
// the cache, preserve the selected type through context fitting, and emit the
// flags exactly once. A mixed K/V pair remains an upstream-only setting until
// placement can estimate each side independently.
func resolveKVCacheTypeFlags(req *launchRequest) error {
	if req == nil {
		return nil
	}
	if req.KVTypeK != "" || req.KVTypeV != "" {
		if req.KVTypeK == "" || req.KVTypeV == "" {
			return fmt.Errorf("set both --cache-type-k and --cache-type-v, or use --kv-quality <type> for a matching K/V cache")
		}
		keyType, err := placement.NormalizeKVType(req.KVTypeK)
		if err != nil {
			return fmt.Errorf("--cache-type-k: %w", err)
		}
		valueType, err := placement.NormalizeKVType(req.KVTypeV)
		if err != nil {
			return fmt.Errorf("--cache-type-v: %w", err)
		}
		if keyType != valueType {
			return fmt.Errorf("mixed --cache-type-k/--cache-type-v values are not planned safely yet; use the same type for both or --kv-quality <type>")
		}
		req.KVQuality = keyType
	}
	if _, err := placement.NormalizeKVType(req.KVQuality); err != nil {
		return fmt.Errorf("--kv-quality: %w", err)
	}
	return nil
}

// fitCacheToFlashAttention gives an automatic cache the one kind of type the
// server takes without flash attention: an uncompressed one.
func fitCacheToFlashAttention(req *launchRequest) error {
	if !flashAttentionOff(req) {
		return nil
	}
	if quality := strings.TrimSpace(req.KVQuality); quality == "" || strings.EqualFold(quality, "auto") {
		req.KVQuality = "f16"
	}
	switch kvType, _ := placement.NormalizeKVType(req.KVQuality); kvType {
	case "f16", "bf16", "f32":
		return nil
	default:
		return fmt.Errorf("--flash-attn off needs an uncompressed cache: use --kv-quality f16 with it, or leave --flash-attn out (the cache type is %s)", kvType)
	}
}

// flashAttentionOff reports that the user runs the server without it.
func flashAttentionOff(req *launchRequest) bool {
	return req != nil && config.SaysOff(userValue(req.ExtraArgs, "flash-attn"))
}

func parsePositiveFlag(name, value string) (int, error) {
	n, err := strconv.Atoi(strings.TrimSpace(value))
	if err != nil || n < 1 {
		return 0, fmt.Errorf("%s: must be a positive integer", name)
	}
	return n, nil
}

// parseNonNegativeFlag accepts zero, which several knobs use to mean "no limit"
// rather than "off".
func parseNonNegativeFlag(name, value string) (int, error) {
	n, err := strconv.Atoi(strings.TrimSpace(value))
	if err != nil || n < 0 {
		return 0, fmt.Errorf("%s: must be a non-negative integer", name)
	}
	return n, nil
}

func parseBudgetFlag(name, value string) (int, error) {
	mb, err := config.ParseBudgetMBStrict(value)
	if err != nil {
		return 0, fmt.Errorf("%s: %w", name, err)
	}
	return mb, nil
}

func parseBoolFlag(raw string) bool {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "0", "false", "no", "off":
		return false
	default:
		return true
	}
}

// setPassthroughBoolFlag keeps a single canonical positive backend flag. The
// CLI accepts positive and negative overrides, but llama-server only sees the
// positive form when enabled.
func setPassthroughBoolFlag(args []string, flag string, enabled bool) []string {
	out := make([]string, 0, len(args)+1)
	for _, arg := range args {
		if arg == flag || strings.HasPrefix(arg, flag+"=") {
			continue
		}
		out = append(out, arg)
	}
	if enabled {
		out = append(out, flag)
	}
	return out
}

// loadingModeFold folds every loading flag of one request -- ggrun's own
// --mmap/--no-mmap and the passthrough --mlock and native --load-mode / -lm --
// once, in original argv order, into the planner's constraints and the
// passthrough that reaches the backend. A native value replaces the whole
// state, including an earlier --mlock or "dio"; classic flags compose. The
// planner, exact admission, cache identities and the backend argv therefore
// all describe the same final mode. "auto" leaves the mapping to ggrun's
// planner. "dio" has no classic spelling: it is passed through after the
// generated flags, where the backend's last-wins rule applies it, and the plan
// treats it as unmapped. An unknown native value is passed through for the
// backend to reject and changes nothing.
type loadingModeFold struct {
	base    string // "", "mmap", "none" or "dio"
	mlock   bool
	invalid []string
}

func newLoadingModeFold(req *launchRequest) *loadingModeFold {
	f := &loadingModeFold{}
	switch {
	case req.NoMMap:
		f.base = "none"
	case req.ForceMMap:
		f.base = "mmap"
	}
	return f
}

// consume folds the loading flag at args[i] and returns how many tokens it
// used (0 when args[i] is not a loading flag).
func (f *loadingModeFold) consume(args []string, i int) int {
	flag, value, inline := strings.Cut(args[i], "=")
	switch flag {
	case "--mmap", "--no-mmap":
		on := !inline || value == "" || parseBoolFlag(value)
		mode := "mmap"
		if flag == "--no-mmap" {
			mode = "none"
		}
		if on {
			f.base = mode
		} else if f.base == mode {
			f.base = "" // "--mmap=false" withdraws only its own choice
		}
		return 1
	case "--mlock":
		if inline {
			return 0
		}
		f.mlock = true
		return 1
	case "--load-mode", "-lm":
	default:
		return 0
	}
	consumed := 1
	if !inline {
		if i+1 >= len(args) {
			return 0
		}
		value, consumed = args[i+1], 2
	}
	switch value {
	case "auto":
		f.base, f.mlock = "", false
	case "none", "mmap", "dio":
		f.base, f.mlock = value, false
	case "mlock":
		f.base, f.mlock = "none", true
	case "mmap+mlock":
		f.base, f.mlock = "mmap", true
	default:
		f.invalid = append(f.invalid, args[i:i+consumed]...)
	}
	return consumed
}

// apply writes the folded state to the request and appends what the backend
// still needs to see to the remaining passthrough.
func (f *loadingModeFold) apply(req *launchRequest, out []string) []string {
	req.NoMMap = f.base == "none" || f.base == "dio"
	req.ForceMMap = f.base == "mmap"
	if f.mlock {
		out = append(out, "--mlock")
	}
	if f.base == "dio" {
		out = append(out, "--load-mode", "dio")
	}
	return append(out, f.invalid...)
}

func normalizePlacementAwareExtraArgs(req *launchRequest, args []string) []string {
	if req == nil || len(args) == 0 {
		return args
	}
	out := args[:0]
	swaSet := false
	swaFull := false
	loading := newLoadingModeFold(req)
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--swa-full" {
			swaSet, swaFull = true, true
			continue
		}
		if key, val, ok := strings.Cut(a, "="); ok && key == "--swa-full" {
			swaSet, swaFull = true, val == "" || parseBoolFlag(val)
			continue
		}
		if a == "--no-swa-full" {
			swaSet, swaFull = true, false
			continue
		}
		if key, val, ok := strings.Cut(a, "="); ok && key == "--no-swa-full" {
			swaSet, swaFull = true, !(val == "" || parseBoolFlag(val))
			continue
		}
		if consumed := applyNativeLazyMode(req, args, i); consumed > 0 {
			i += consumed - 1
			continue
		}
		if consumed := loading.consume(args, i); consumed > 0 {
			i += consumed - 1
			continue
		}
		out = append(out, a)
	}
	if swaSet && swaFull {
		out = append(out, "--swa-full")
	}
	return loading.apply(req, out)
}

// applyGPUVisibility restricts which devices the backend can enumerate so the
// computed placement (tensor splits, -ot device names, renumbered indices)
// matches reality. Returns the env assignment for display, or "" when neither
// --gpus nor --cpu was given.
func applyGPUVisibility(req *launchRequest, backendTag string) string {
	key, value := gpuVisibilityEnv(req, backendTag)
	server.HIPLaunch = key == rocmVisibleDevicesKey
	if key == "" {
		return ""
	}
	os.Setenv(key, value)
	shown := key + "=" + value
	if unset := gpuVisibilityUnset(req, key); len(unset) > 0 {
		for _, name := range unset {
			os.Unsetenv(name)
		}
		shown += " (unset " + strings.Join(unset, " ") + ")"
	}
	return shown
}

// gpuVisibilityEnv is the variable and value applyGPUVisibility exports, or
// two empty strings when nothing is restricted. It reads no process state.
func gpuVisibilityEnv(req *launchRequest, backendTag string) (key, value string) {
	if req != nil && req.CPUMode && !strings.EqualFold(backendTag, "vulkan") {
		// A CPU-only launch must not see any device. A CUDA build given -ngl 0
		// still opens a context on every visible card and may run large-batch
		// matmuls there, on GPUs another process may be using.
		return "CUDA_VISIBLE_DEVICES", "-1"
	}
	if req != nil && req.vendorSelection != nil && req.vendorSelection.VisKey != "" {
		// An AMD selection's own variable: raw Vulkan indexes or ROCr ids.
		return req.vendorSelection.VisKey, req.vendorSelection.VisValue
	}
	if req != nil && req.vulkanVisible != "" && strings.EqualFold(backendTag, "vulkan") {
		return vulkanVisibleDevicesKey, req.vulkanVisible
	}
	if req == nil || req.GPUsFlag == "" {
		return "", ""
	}
	indices, err := parseGPUIndices(req.GPUsFlag)
	if err != nil {
		return "", ""
	}
	if len(indices) == 0 {
		return "", ""
	}
	// Keep PCI ordering so renumbered placement indices line up with the
	// backend's enumeration of the visible subset.
	parts := make([]string, len(indices))
	for i, idx := range indices {
		parts[i] = strconv.Itoa(idx)
	}
	list := strings.Join(parts, ",")
	envKey := "CUDA_VISIBLE_DEVICES"
	if strings.EqualFold(backendTag, "vulkan") {
		envKey = "GGML_VK_VISIBLE_DEVICES"
	}
	return envKey, list
}

// parseGPUIndices is shared by parsing, placement and visibility setup so an
// invalid token can never be converted by strconv.Atoi's zero value into GPU 0.
func parseGPUIndices(raw string) ([]int, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return nil, nil
	}
	seen := map[int]bool{}
	indices := make([]int, 0, strings.Count(raw, ",")+1)
	for _, token := range strings.Split(raw, ",") {
		token = strings.TrimSpace(token)
		idx, err := strconv.Atoi(token)
		if err != nil || idx < 0 {
			return nil, fmt.Errorf("%q is not a non-negative GPU index", token)
		}
		if seen[idx] {
			return nil, fmt.Errorf("GPU %d is listed more than once", idx)
		}
		seen[idx] = true
		indices = append(indices, idx)
	}
	sort.Ints(indices)
	return indices, nil
}

// validateRequestedGPUs rejects a --gpus selection naming hardware this machine
// does not have. parseGPUIndices only checks the syntax; existence can only be
// checked once the hardware is known, and it has to be an error rather than a
// silent narrowing -- reserving a GPU for other work is exactly the case where
// quietly using it anyway is worst.
func validateRequestedGPUs(caps *detect.Capabilities, req *launchRequest) error {
	if req == nil || strings.TrimSpace(req.GPUsFlag) == "" || req.vendorSelection != nil {
		// An AMD selection was checked against the inventory; the backend
		// listing checks it again before anything is planned.
		return nil
	}
	requested, err := parseGPUIndices(req.GPUsFlag)
	if err != nil {
		return fmt.Errorf("--gpus: %w", err)
	}
	if len(requested) == 0 {
		return nil
	}
	available := map[int]bool{}
	present := []string{}
	if caps != nil {
		for _, gpu := range caps.GPUs {
			available[gpu.Index] = true
			present = append(present, fmt.Sprintf("%d (%s)", gpu.Index, gpu.Name))
		}
	}
	missing := []string{}
	for _, idx := range requested {
		if !available[idx] {
			missing = append(missing, strconv.Itoa(idx))
		}
	}
	if len(missing) == 0 {
		return nil
	}
	if len(present) == 0 {
		return fmt.Errorf("--gpus %s: no GPUs were detected on this machine", req.GPUsFlag)
	}
	return fmt.Errorf("--gpus %s: no GPU with index %s; this machine has %s",
		req.GPUsFlag, strings.Join(missing, ", "), strings.Join(present, ", "))
}

// runtimeGPUCapabilities mirrors the device renumbering performed by
// CUDA_VISIBLE_DEVICES/GGML_VK_VISIBLE_DEVICES. Placement.Compute accepts the
// physical --gpus indices and restricts internally, but launch-time preflight,
// probe recording, and OOM recovery observe the backend's visible CUDA indices.
// Keeping this mapping explicit prevents a visible CUDA0 (for --gpus 2) from
// being charged against physical GPU0's memory budget.
func runtimeGPUCapabilities(caps *detect.Capabilities, req *launchRequest) (*detect.Capabilities, map[int]int) {
	visibleToPhysical := map[int]int{}
	if caps == nil {
		return caps, visibleToPhysical
	}
	if req == nil || strings.TrimSpace(req.GPUsFlag) == "" {
		for _, gpu := range caps.GPUs {
			visibleToPhysical[gpu.Index] = gpu.Index
		}
		return caps, visibleToPhysical
	}

	available := map[int]detect.GPU{}
	for _, gpu := range caps.GPUs {
		available[gpu.Index] = gpu
	}
	requested, err := parseGPUIndices(req.GPUsFlag)
	if err != nil {
		return caps, visibleToPhysical
	}
	physical := []int{}
	for _, idx := range requested {
		if _, ok := available[idx]; !ok {
			continue
		}
		physical = append(physical, idx)
	}
	if len(physical) == 0 {
		return caps, visibleToPhysical
	}

	filtered := *caps
	filtered.GPUs = make([]detect.GPU, 0, len(physical))
	for visible, idx := range physical {
		gpu := available[idx]
		gpu.Index = visible
		filtered.GPUs = append(filtered.GPUs, gpu)
		visibleToPhysical[visible] = idx
	}
	return &filtered, visibleToPhysical
}

// runtimeVRAMUsedMB is indirected so the launch admission boundary can be
// tested without consulting the developer machine's GPUs.
var runtimeVRAMUsedMB = placement.QueryVRAMUsed

// runtimeGPUCapabilitiesForLaunch returns the capacity the main backend can use
// after a separately launched companion has occupied its planned seat. The
// original hardware snapshot predates companion startup; using it directly in
// backend preflight can approve an allocation that no longer fits. Keep the
// stricter of the deterministic reservation and a fresh whole-device reading,
// which also catches unrelated workloads that appeared after placement.
func runtimeGPUCapabilitiesForLaunch(caps *detect.Capabilities, req *launchRequest, strategy *placement.Strategy) (*detect.Capabilities, map[int]int) {
	return runtimeGPUCapabilitiesWithUsage(caps, req, strategy, runtimeVRAMUsedMB)
}

// runtimeGPUCapabilitiesWithUsage is runtimeGPUCapabilitiesForLaunch with the
// live per-physical-GPU usage reading supplied by the caller, so a decision
// about a later moment (after the serving baseline stops) can use the usage
// expected then instead of now.
func runtimeGPUCapabilitiesWithUsage(caps *detect.Capabilities, req *launchRequest, strategy *placement.Strategy, liveUsedMB func(physical int) int) (*detect.Capabilities, map[int]int) {
	runtimeCaps, visibleToPhysical := runtimeGPUCapabilities(caps, req)
	if runtimeCaps == nil {
		return nil, visibleToPhysical
	}
	adjusted := *runtimeCaps
	adjusted.GPUs = append([]detect.GPU(nil), runtimeCaps.GPUs...)

	plannedByPhysical := map[int]int{}
	if req != nil && req.ReviewerReservation != nil && strategy != nil {
		for _, companion := range strategy.CompanionPlacements {
			if companion.Name == req.ReviewerReservation.Name && companion.GPU >= 0 {
				plannedByPhysical[companion.GPU] += req.ReviewerReservation.VRAMMB
			}
		}
	}

	for i := range adjusted.GPUs {
		physical := physicalGPUIndex(adjusted.GPUs[i].Index, visibleToPhysical)
		usedFloor := adjusted.GPUs[i].VRAMUsedMB + plannedByPhysical[physical]
		if !isAMDCard(adjusted.GPUs[i]) {
			if liveUsed := liveUsedMB(physical); liveUsed > usedFloor {
				usedFloor = liveUsed
			}
		}
		adjusted.GPUs[i].VRAMUsedMB = usedFloor
	}
	return &adjusted, visibleToPhysical
}

func physicalGPUIndex(visible int, visibleToPhysical map[int]int) int {
	if physical, ok := visibleToPhysical[visible]; ok {
		return physical
	}
	return visible
}

// visibleGPUForPhysical is the backend-visible index of a physical GPU under
// req's --gpus selection: identity without one, -1 for an unselected card. It
// numbers the sorted selection the way runtimeGPUCapabilities and
// applyGPUVisibility do (the launch has already rejected missing indexes).
func visibleGPUForPhysical(req *launchRequest, physical int) int {
	if req == nil || strings.TrimSpace(req.GPUsFlag) == "" {
		return physical
	}
	indices, err := parseGPUIndices(req.GPUsFlag)
	if err != nil || len(indices) == 0 {
		return physical
	}
	for visible, idx := range indices {
		if idx == physical {
			return visible
		}
	}
	return -1
}

// companionVRAMByVisibleGPU is each seated companion's measured VRAM keyed by
// the backend-visible index the post-launch probe reads (runtimeCaps), while a
// CompanionPlacement names the physical card.
func companionVRAMByVisibleGPU(req *launchRequest, cacheDir string, strategy *placement.Strategy) map[int]int {
	companionVRAMByGPU := map[int]int{}
	if strategy == nil {
		return companionVRAMByGPU
	}
	for _, cp := range strategy.CompanionPlacements {
		if cp.GPU < 0 {
			continue
		}
		visible := visibleGPUForPhysical(req, cp.GPU)
		if visible < 0 {
			continue
		}
		// The NanoBeige worker stores its measured VRAM under its KV-qualified
		// MeasurementKey (claude_auto.go companionMeasurementKey/recordReviewerVRAM),
		// not its public Name; the strategy only carries Name. Resolve the key via
		// the frozen profile so the netting lookup finds the file the writer wrote.
		key := cp.Name
		if req != nil && req.ReviewerProfile != nil && cp.Name == req.ReviewerProfile.Name {
			key = req.ReviewerProfile.companionMeasurementKey()
		}
		if mb := placement.MeasuredCompanionVRAMMB(cacheDir, key); mb > 0 {
			companionVRAMByGPU[visible] += mb
		}
	}
	return companionVRAMByGPU
}

func resolveModelPath(path, modelDir string) string {
	if path == "" || filepath.IsAbs(path) {
		return path
	}
	if _, err := os.Stat(path); err == nil {
		return path
	}
	if modelDir == "" {
		return path
	}
	candidate := filepath.Join(modelDir, path)
	if _, err := os.Stat(candidate); err == nil {
		return candidate
	}
	return path
}

func parseBudgetMB(s string) int { return config.ParseBudgetMB(s) }

// parseBackendFlag interprets a --backend value. Any case of "auto" requests
// model-aware selection and pins nothing; configuredBackendExplicit already
// compares case-insensitively, and the flag must agree with it. A literal
// --backend skip stays explicit so it fails clearly.
func parseBackendFlag(value string) (string, bool) {
	if strings.EqualFold(strings.TrimSpace(value), "auto") {
		return "auto", false
	}
	return value, true
}

// backendChoiceExplicit reports whether the user pinned the backend binary.
// backendBaseURL is how ggrun's own post-launch clients (canaries,
// calibration, tuning, benchmarks) reach the backend it started: on the
// --host it was bound to, or localhost for a wildcard bind. Hardcoding
// localhost failed every one of them for a server bound to a LAN address.
func backendBaseURL(req *launchRequest) string {
	return fmt.Sprintf("http://%s:%d", server.ClientHost(req.Host), req.Port)
}

// firstStartTestTime is how long the long prompt of the first-start test may
// take.
func firstStartTestTime(cfg *config.Config) time.Duration {
	if seconds, set := cfg.Number("FIRST_START_TEST_TIME"); set {
		return time.Duration(seconds) * time.Second
	}
	return cacheCanaryPrefillBudget
}

// cacheCanaryPrefillBudget bounds the prefix-cache check that runs before a new
// profile reports ready. Machines that prefill the full canary within it are
// checked exactly as before; slower ones verify the endpoint and leave reuse
// unproven, which keeps the profile from being promoted.
const cacheCanaryPrefillBudget = 5 * time.Minute

func backendChoiceExplicit(req *launchRequest) bool {
	return req != nil && (req.BackendExplicit || req.ServerBinExplicit)
}

func configuredBackendExplicit(backend string) bool {
	backend = strings.TrimSpace(backend)
	// "skip" is an installer-only choice used by older launcher-only app homes;
	// it never named a runnable backend. Treat those persisted configs as auto,
	// while a literal CLI --backend skip remains explicit and fails clearly.
	return backend != "" && !strings.EqualFold(backend, "auto") && !strings.EqualFold(backend, "skip")
}

func requestedBackendName(req *launchRequest) string {
	if req == nil {
		return ""
	}
	want := strings.TrimSpace(req.Backend)
	if !req.BackendExplicit && strings.EqualFold(want, "skip") {
		return "auto"
	}
	return want
}

func selectBackend(caps *detect.Capabilities, req *launchRequest) *backendInfo {
	want := requestedBackendName(req)
	// Only --server-bin is an unconditional binary selection. LLAMA_SERVER from
	// config is an auto-selection candidate: treating it as authoritative made a
	// stale ~/.local/bin symlink beat the canonical app-home backend even after
	// the GGUF had identified an architecture that another installed build
	// supported better.
	useExplicitServerBin := req.ServerBin != "" && req.ServerBinExplicit
	if useExplicitServerBin {
		if _, err := os.Stat(req.ServerBin); err == nil {
			return detectBackend(req.ServerBin)
		}
		// Like a named backend that is missing, an explicit binary that is not
		// there must not fall through to some other build: that skipped the
		// architecture route and launched a binary proven not to load the model.
		return nil
	}
	if want != "" && want != "auto" {
		seen := make(map[string]bool)
		try := func(path, name string) *backendInfo {
			path = strings.TrimSpace(path)
			if path == "" || seen[path] {
				return nil
			}
			seen[path] = true
			if _, err := os.Stat(path); err != nil {
				return nil
			}
			info := detectBackend(path)
			if backendMatches(info, name, want) {
				return info
			}
			return nil
		}
		// A configured LLAMA_SERVER may live outside every standard app-home
		// path. It is eligible only when it actually matches the named backend;
		// a stale mainline path must never override an explicit ik_llama choice.
		if !useExplicitServerBin {
			if info := try(req.ServerBin, filepath.Base(req.ServerBin)); info != nil {
				return info
			}
		}
		// A registered fork backend selected by its manifest tag (--backend <tag>).
		if cb := backends.ByTag(want); cb != nil {
			if _, err := os.Stat(cb.Path); err == nil {
				return detectRegisteredBackend(cb)
			}
			fmt.Fprintf(os.Stderr, "Warning: registered backend %q binary not found: %s\n", cb.Tag, cb.Path)
		}
		// A self-contained APP_HOME is the user's chosen installation. Prefer its
		// matching backend over a same-dialect binary discovered globally (for
		// example ~/.local/bin/llama-server pointing at another IK checkout).
		for _, p := range backendSearchPaths(req.AppHome) {
			if info := try(p, filepath.Base(p)); info != nil {
				return info
			}
		}
		if caps != nil {
			for _, b := range caps.Backends {
				if info := try(b.Path, b.Name); info != nil {
					return info
				}
			}
		}
		// A named backend is an explicit compatibility requirement. Falling back
		// to some other binary makes the TUI claim it honored the selection and
		// then produces a misleading architecture error later.
		return nil
	}
	if req.ServerBin != "" && !useExplicitServerBin {
		if _, err := os.Stat(req.ServerBin); err == nil {
			if info := detectUsableBackend(req.ServerBin); info != nil {
				return info
			}
			fmt.Fprintf(os.Stderr, "Warning: configured backend %s did not start; trying another installed backend\n", req.ServerBin)
		} else {
			fmt.Fprintf(os.Stderr, "Warning: server binary not found: %s\n", req.ServerBin)
		}
	}
	return findBackend(caps, req.AppHome)
}

type autoBackendCandidate struct {
	info         *backendInfo
	canonical    bool
	incompatible bool
}

// autoBackendCandidates enumerates every generic backend available to this
// installation. Canonical means the path itself lives under APP_HOME; a
// symlink there remains canonical even when its build tree is stored elsewhere.
// The distinction is a tie-breaker only: proven architecture support always
// beats installation locality.
func autoBackendCandidates(caps *detect.Capabilities, req *launchRequest) []autoBackendCandidate {
	if req == nil {
		return nil
	}
	appHome := strings.TrimSpace(req.AppHome)
	if appHome == "" {
		appHome = backends.AppHome()
	}
	seen := make(map[string]bool)
	var out []autoBackendCandidate
	add := func(path string) {
		path = strings.TrimSpace(path)
		if path == "" || seen[path] {
			return
		}
		seen[path] = true
		if st, err := os.Stat(path); err != nil || st.IsDir() {
			return
		}
		info := detectBackend(path)
		if backendLoaderFailed(info.Help) {
			return
		}
		out = append(out, autoBackendCandidate{
			info:      info,
			canonical: pathInsideDir(path, appHome),
		})
	}

	// APP_HOME paths come first for deterministic tie-breaking. ServerBin and
	// detection still participate, but neither can short-circuit the comparison.
	for _, path := range backendSearchPaths(appHome) {
		add(path)
	}
	add(req.ServerBin)
	if caps != nil {
		for _, backend := range caps.Backends {
			add(backend.Path)
		}
	}
	// A fork installed without --route-arch is still an installed backend. Left
	// out, a model only that fork can load was refused as "no installed backend
	// supports" it, and the launch then offered to install something else.
	// Forks join last and never count as canonical, so at equal probe support
	// they lose the locality tie-break to mainline; a fork is chosen when its
	// probe proves the architecture and no earlier candidate does. (The
	// file-backed-experts tie-break for large CPU-expert MoE still applies to
	// forks as to any backend.) Helper-only forks keep their metadata-only role.
	for _, fork := range backends.Load() {
		path := strings.TrimSpace(fork.Path)
		if backends.IsHelperOnly(fork) || path == "" || seen[path] {
			continue
		}
		seen[path] = true
		if st, err := os.Stat(path); err != nil || st.IsDir() {
			continue
		}
		fork := fork
		info := detectRegisteredBackend(&fork)
		if backendLoaderFailed(info.Help) {
			continue
		}
		out = append(out, autoBackendCandidate{info: info})
	}
	return out
}

func pathInsideDir(path, dir string) bool {
	if strings.TrimSpace(path) == "" || strings.TrimSpace(dir) == "" {
		return false
	}
	absPath, errPath := filepath.Abs(filepath.Clean(path))
	absDir, errDir := filepath.Abs(filepath.Clean(dir))
	if errPath != nil || errDir != nil {
		return false
	}
	rel, err := filepath.Rel(absDir, absPath)
	return err == nil && rel != ".." && !strings.HasPrefix(rel, ".."+string(os.PathSeparator))
}

type backendArchProbe func(binaryPath, arch string) (supported, probed bool)

// autoBackendLargeMoEMinMB is the smallest MoE model for which the file-backed
// CPU-expert tie-break in chooseAutoBackend engages. Below this an MoE either
// fits on GPU or its CPU-expert footprint is small enough that anonymous versus
// file-backed allocation does not decide survival under the cgroup.
const autoBackendLargeMoEMinMB = 48 * 1024 // 48 GiB

// backendCPUExpertMMapCapability returns the explicit capability attached to
// the exact probed backend. The fallback exists for old synthetic callers and
// tests; detectBackend always populates the tri-state field, including an
// explicit unknown, so production never authorizes reclaim from a tag alone.
func backendCPUExpertMMapCapability(be *backendInfo) placement.CPUExpertMMapCapability {
	if be == nil {
		return placement.CPUExpertMMapUnknown
	}
	if be.CPUExpertMMapCapability != "" {
		return placement.NormalizeCPUExpertMMapCapability(string(be.CPUExpertMMapCapability))
	}
	if placement.BackendUsesAnonymousCPUExperts(backendDialect(be)) || be.IsIK {
		return placement.CPUExpertMMapAnonymous
	}
	return placement.CPUExpertMMapFileBacked
}

// cpuExpertsFileBacked reports whether a backend leaves CPU-offloaded expert
// tensors file-backed (reclaimable) rather than in anonymous CUDA-host memory.
func cpuExpertsFileBacked(be *backendInfo) bool {
	return backendCPUExpertMMapCapability(be) == placement.CPUExpertMMapFileBacked
}

// largeCPUMoEPrefersFileBacked reports whether this model is a large-CPU-expert
// MoE for which the backend's memory behavior decides survival: a ~94GB
// CPU-expert DeepSeek-V4 launch under ik_llama (anonymous CUDA-host experts,
// unpagable under cgroup pressure) was OOM-killed, while mainline's file-backed
// experts survive via the mmap reclaim band.
func largeCPUMoEPrefersFileBacked(model *placement.ModelProfile) bool {
	return model != nil && model.IsMoE && model.TotalSizeMB >= autoBackendLargeMoEMinMB
}

// chooseAutoBackend ranks candidates using facts from the parsed GGUF. A
// proven-supporting backend wins over an unprobeable one, which wins over a
// proven-unsupported backend. Within the same support class the memory behavior
// of the loader wins for large-CPU-expert MoE models — file-backed experts stay
// reclaimable under cgroup pressure, anonymous CUDA-host ones have OOM-killed
// launches — then the canonical production path wins, then discovery order keeps
// the result stable.
//
// Selection FAILS CLOSED: a candidate whose loader the probe PROVED lacks the
// model's architecture (supported=false, probed=true) is scored 0 and is never
// launchable-by-default. When every viable candidate lands at 0 for that reason,
// the second return names the best one and the first is nil, so the caller can
// refuse loudly instead of letting the canonical tie-break launch a backend that
// dies with "unknown model architecture" at model load. An unprobeable candidate
// (probed=false) keeps support 1 and stays launchable: refusing on a failed
// probe would be worse than the loader error it replaces.
func chooseAutoBackend(candidates []autoBackendCandidate, arch string, probe backendArchProbe, model *placement.ModelProfile) (*backendInfo, *backendInfo) {
	arch = strings.ToLower(strings.TrimSpace(arch))
	required := backends.RequiredBackendForArch(arch)
	recipeBacked := len(backends.RecipesForArch(arch)) > 0
	tieBreakFileBacked := largeCPUMoEPrefersFileBacked(model)
	bestIndex, bestSupport, bestCanonical, bestFileBacked := -1, -1, false, false
	bestProbeUnsupported := false
	for i, candidate := range candidates {
		if candidate.info == nil {
			continue
		}
		support := 1 // unknown/unprobeable remains launchable
		probeUnsupported := false
		if candidate.incompatible {
			support = -1
		} else if required == "ik_llama" && !candidate.info.IsIK {
			support = 0
		} else if arch != "" && probe != nil {
			if supported, probed := probe(candidate.info.Path, arch); probed {
				if supported {
					// Generic ik binaries can contain architecture names only as
					// tokenizer/template literals (observed with Laguna). A reviewed
					// registered route is handled before this generic ranking; do not
					// treat an unregistered IK string hit as loader conformance.
					if candidate.info.IsIK && recipeBacked {
						support = 1
					} else {
						support = 2
					}
				} else {
					// The probe read the backend's loader and the architecture
					// literal is absent: this backend cannot load the model.
					support = 0
					probeUnsupported = true
				}
			}
		}
		candFileBacked := !candidate.incompatible && cpuExpertsFileBacked(candidate.info)
		if bestIndex < 0 || support > bestSupport {
			bestIndex, bestSupport, bestCanonical, bestFileBacked = i, support, candidate.canonical, candFileBacked
			bestProbeUnsupported = probeUnsupported
			continue
		}
		if support != bestSupport {
			continue
		}
		// Same support class. For a large-CPU-expert MoE the loader's memory
		// behavior outranks canonical locality: file-backed experts stay
		// reclaimable via the mmap reclaim band, while anonymous CUDA-host
		// experts cannot be paged out and have OOM-killed launches. When the
		// tie-break is not engaged, or both sides agree, fall through to the
		// existing canonical-path preference.
		if tieBreakFileBacked {
			if candFileBacked && !bestFileBacked {
				bestIndex, bestCanonical, bestFileBacked = i, candidate.canonical, true
				bestProbeUnsupported = probeUnsupported
				continue
			}
			if !candFileBacked && bestFileBacked {
				continue
			}
		}
		if candidate.canonical && !bestCanonical {
			bestIndex, bestCanonical = i, true
			bestProbeUnsupported = probeUnsupported
		}
	}
	if bestIndex < 0 {
		return nil, nil
	}
	// FAIL-CLOSED: never launch a backend the probe proved cannot serve this
	// architecture. An all-unsupported set must refuse loudly instead of letting
	// the canonical tie-break pick a backend that dies at model load. The
	// mandated-ik branch (required == "ik_llama" && !IsIK) is deliberately not
	// covered here: that case is resolved later by preflightIKOnlyArch with a
	// more specific fix instruction.
	if arch != "" && bestSupport < 1 && bestProbeUnsupported {
		return nil, candidates[bestIndex].info
	}
	return candidates[bestIndex].info, nil
}

// reviewedInstallOffer is the reviewed recipe a launch should offer to install,
// or nil. An explicit --backend/--server-bin is kept even after an install, so
// offering one could only build a fork the launch then ignores; the
// architecture warning in preflightBackendArch still names the fork.
func reviewedInstallOffer(req *launchRequest, arch string, be *backendInfo) *backends.Recipe {
	if backendChoiceExplicit(req) {
		return nil
	}
	return reviewedRecipeRequiredForMain(arch, be)
}

func reviewedRecipeRequiredForMain(arch string, be *backendInfo) *backends.Recipe {
	recipes := backends.RecipesForArch(arch)
	if len(recipes) == 0 {
		return nil
	}
	if be != nil && be.Path != "" {
		supported, probed := backends.BackendSupportsArch(be.Path, arch)
		// Being an ik build is not evidence of support on its own: the fork
		// carries architectures mainline lacks and lacks some mainline has, so a
		// reviewed recipe normally wins over it. But when ik is the family this
		// architecture *requires*, refusing it for being ik is unsatisfiable --
		// ggrun resolves the backend it mandated and then rejects it. A probed
		// arch literal is the same proof there as it is for mainline.
		//
		// minimax-m3 hit exactly that: RequiredBackendForArch returns "ik_llama",
		// the installed ik libllama.so carries the "minimax-m3" literal, and the
		// launch still failed with "no proven main-model backend".
		requiredIsIK := strings.EqualFold(backends.RequiredBackendForArch(arch), "ik_llama")
		if probed && supported && (!be.IsIK || requiredIsIK) {
			return nil
		}
		if !probed && !be.IsIK {
			// Static probing is intentionally conservative on platforms whose
			// architecture table lives in a DLL. Preserve the explicit warning
			// path rather than forcing a fork over an unknown canonical backend.
			return nil
		}
	}
	return &recipes[0]
}

func confirmReviewedBackendInstall(recipe *backends.Recipe, arch string, assumeYes bool, in io.Reader, out io.Writer, terminal bool) bool {
	if recipe == nil {
		return false
	}
	if assumeYes {
		return true
	}
	if !terminal {
		return false
	}
	fmt.Fprintf(out, "Model architecture %q needs reviewed backend %q (%s). Install/build it now? [y/N] ", arch, recipe.Name, recipe.Description)
	line, _ := bufio.NewReader(in).ReadString('\n')
	answer := strings.ToLower(strings.TrimSpace(line))
	return answer == "y" || answer == "yes"
}

// confirmDenseCPUOffloadWith returns the placement.DenseCPUOffloadPrompt hook
// the launcher installs so placement can ASK before silently offloading a dense
// model to system RAM. When even a minimum context cannot keep the model on
// GPU, placement invokes this with the model's total size and the GPUs' free
// VRAM in MB; it returns whether to accept host offload. assumeYes and
// non-terminal callers preserve today's silent behavior (accept), matching
// confirmReviewedBackendInstall.
//
// The reader/writer/terminal shape mirrors confirmReviewedBackendInstall so the
// decision can be unit-tested without a real terminal.
func confirmDenseCPUOffloadWith(assumeYes bool, in io.Reader, out io.Writer, terminal bool) placement.DenseCPUOffloadPromptFunc {
	return func(totalSizeMB, freeGPUVRAMMB int) bool {
		if assumeYes || !terminal {
			return true
		}
		fmt.Fprintf(out, "The dense model needs %d MB but the GPUs have only %d MB free even at minimum context. Reduce context to fit on GPU, or accept offloading to system RAM? [y/N] ", totalSizeMB, freeGPUVRAMMB)
		line, _ := bufio.NewReader(in).ReadString('\n')
		answer := strings.ToLower(strings.TrimSpace(line))
		return answer == "y" || answer == "yes"
	}
}

func selectBackendForModel(caps *detect.Capabilities, req *launchRequest, model *placement.ModelProfile) *backendInfo {
	if req == nil {
		return nil
	}
	// Explicit CLI choices and named configured backends are compatibility
	// contracts, not hints. Auto-routing must never replace them.
	if req.ServerBinExplicit || req.BackendExplicit {
		return selectBackend(caps, req)
	}
	arch := ""
	if model != nil {
		arch = model.ModelArch
		// A registered route is more specific than any generic architecture
		// probe. It represents a reviewed or user-installed fork for this exact
		// GGUF architecture.
		if routed := backends.ForArch(arch); routed != nil {
			fmt.Printf("[launch] %s runs on fork backend %q — routing to %s\n", arch, routed.Tag, routed.Path)
			return detectRegisteredBackend(routed)
		}
		// ForArch skips helper-only forks: they retain architecture metadata
		// without globally routing main-model launches. But a model whose arch
		// is served ONLY by a helper-only fork (Nanbeige's "nanbeige" arch is
		// the one case) has no canonical backend that can load it — mainline
		// aborts with "unknown model architecture". When the helper fork is the
		// sole registered backend for this exact arch, routing to it is the only
		// way the model can run at all, so prefer it over mainline.
		if soleHelper := backends.SoleHelperForArch(arch); soleHelper != nil {
			fmt.Printf("[launch] %s runs on sole helper backend %q — routing to %s\n", arch, soleHelper.Tag, soleHelper.Path)
			return detectRegisteredBackend(soleHelper)
		}
	}
	// Backend ranking happens before the chosen backend's feature normalization.
	// DeepSeek4's best compressed common denominator is q8_0: ik supports it,
	// while mainline families are then correctly rejected by their stricter f16
	// rule. Leaving q4 here marks the valid ik candidate incompatible and can
	// accidentally route a CUDA launch to an unrelated canonical backend.
	normalizeArchKVRequest(req, model)
	candidates := autoBackendCandidates(caps, req)
	if model != nil {
		for i := range candidates {
			if candidates[i].info == nil {
				continue
			}
			_, err := placement.ResolveKVQuality(model, req.KVQuality, backendDialect(candidates[i].info))
			candidates[i].incompatible = err != nil
		}
	}
	chosen, unsupported := chooseAutoBackend(candidates, arch, backends.BackendSupportsArch, model)
	if chosen == nil {
		// FAIL-CLOSED: every candidate's loader was probed and lacks this
		// architecture. Launching any of them would die at model load with
		// "unknown model architecture"; refuse with the fix instead. The reason
		// rides the request so every nil-backend call site (launch, dry-run,
		// tune, kv-probe, daemon) surfaces it instead of "no llama-server found".
		if unsupported != nil && arch != "" {
			req.BackendUnavailableReason = backendUnavailableReason(arch, unsupported.Path)
		}
		return nil
	}
	hasCanonical, chosenCanonical := false, false
	for _, candidate := range candidates {
		if candidate.canonical {
			hasCanonical = true
			if candidate.info != nil && candidate.info.Path == chosen.Path {
				chosenCanonical = true
			}
		}
	}
	if hasCanonical && !chosenCanonical && arch != "" {
		fmt.Printf("[launch] auto selected %s outside APP_HOME because canonical backends cannot satisfy architecture/profile %s with KV %s.\n",
			chosen.Path, arch, req.KVQuality)
	}
	return chosen
}

// normalizeArchKVRequest applies the architecture's KV correctness rule before a
// backend is even chosen, so selection and placement both size the cache the
// model actually needs. The rule comes from the GGUF architecture rather than
// from what any backend says it accepts -- see pkg/backends/archconstraints.go
// for why those are different questions.
func normalizeArchKVRequest(req *launchRequest, model *placement.ModelProfile) {
	if req == nil || model == nil {
		return
	}
	rule, ok := backends.KVRuleForArch(model.ModelArch)
	if !ok {
		return
	}
	kvType, err := placement.NormalizeKVType(req.KVQuality)
	if err != nil || rule.Permits(kvType) {
		return
	}
	fmt.Printf("[launch] %s needs a %s K-cache: %s. Using %s for backend selection and placement.\n",
		model.ModelArch, rule.Target(), rule.Reason, rule.Target())
	req.KVQuality = rule.Target()
	req.KVTypeK, req.KVTypeV = "", ""
}

// backendUnavailableReason names the actionable fix for a FAIL-CLOSED auto
// backend refusal. A reviewed recipe for the architecture means the user can
// install exactly that fork; a novel architecture with no reviewed recipe has no
// such install line, so the actionable path is advancing the mainline llama.cpp
// checkout (which upstream tracks new architectures into before forks diverge)
// or installing any fork that adds the architecture.
func backendUnavailableReason(arch, backendPath string) string {
	actionable := fmt.Sprintf("Update the mainline llama.cpp backend or install a fork that adds %s (ggrun backend install <recipe>).", arch)
	if len(backends.RecipesForArch(arch)) == 0 {
		actionable = "It requires a newer llama.cpp mainline or a fork that adds the architecture. Run ggrun in a terminal and it will search open llama.cpp PRs for a supporting fork or offer a mainline backend update; set LLM_ASSUME_YES=true to accept them without a prompt."
	}
	return fmt.Sprintf(
		"No installed backend supports the %s architecture. The %s backend does not support it.\n  %s",
		arch, backendPath, actionable)
}

// offerMainlineBackendUpdate asks the user whether to advance the mainline
// llama.cpp backend when the FAIL-CLOSED refusal is an unsupported architecture
// with NO reviewed recipe (a novel arch): there is no fork install line to
// offer, so the actionable path is updating mainline. It returns true only when
// the user accepts and the update ran; a declined or non-terminal call returns
// false so the caller keeps the dead-end error path.
func offerMainlineBackendUpdate(req *launchRequest, model *placement.ModelProfile, assumeYes bool) bool {
	return offerMainlineBackendUpdateWith(req, model, assumeYes, os.Stdin, os.Stderr, stdinIsTerminal(), updateMainlineBackend)
}

// offerMainlineBackendUpdateWith is the injectable core: the confirmation uses
// the same reader/writer/terminal shape as confirmReviewedBackendInstall, and
// the update is a seam so tests can observe the decision without rebuilding a
// llama.cpp checkout.
func offerMainlineBackendUpdateWith(req *launchRequest, model *placement.ModelProfile, assumeYes bool, in io.Reader, out io.Writer, terminal bool, update func() error) bool {
	if req == nil || model == nil {
		return false
	}
	arch := strings.TrimSpace(model.ModelArch)
	if arch == "" {
		return false
	}
	// Only a FAIL-CLOSED unsupported-architecture refusal is eligible, and only
	// when no reviewed recipe exists to offer instead. A recipe-backed arch is
	// handled by the reviewedRecipeRequiredForMain flow before this point.
	if strings.TrimSpace(req.BackendUnavailableReason) == "" || len(backends.RecipesForArch(arch)) > 0 {
		return false
	}
	if assumeYes {
		return update() == nil
	}
	if !terminal {
		return false
	}
	fmt.Fprintf(out, "No installed backend can load this model architecture. Update the mainline llama.cpp backend to add support for %s? [y/N] ", arch)
	line, _ := bufio.NewReader(in).ReadString('\n')
	answer := strings.ToLower(strings.TrimSpace(line))
	if answer != "y" && answer != "yes" {
		return false
	}
	return update() == nil
}

// searchArchForkPRs is the live GitHub + Hugging Face lookup for an
// architecture with no reviewed recipe. Tests replace it so launch prompting
// does not hit the network.
var searchArchForkPRs = func(ctx context.Context, model *placement.ModelProfile) ([]backends.ArchForkPR, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	ctx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	query := backends.ArchForkSearch{}
	if model != nil {
		query.Arch = model.ModelArch
		query.QuantizedBy = model.QuantizedBy
		query.Name = model.Name
		query.Basename = model.Basename
	}
	return backends.SearchArchForks(ctx, query, backends.ForkSearchClient{})
}

func installDiscoveredArchFork(recipe backends.Recipe) error {
	// Return the failure: the caller falls back to the mainline-update offer,
	// which a clone or build error used to skip by exiting the process.
	return addBackendRecipe([]string{
		recipe.GitURL,
		"--tag", recipe.Tag,
		"--checkout-name", recipe.Tag,
		"--branch", recipe.Branch,
		"--commit", recipe.Commit,
		"--route-arch", recipe.RouteArch,
	}, &recipe)
}

// offerDiscoveredArchFork searches the official llama.cpp PR index and the
// GGUF publisher's Hugging Face card for a fork that adds this architecture,
// then offers to clone/build it. Reviewed recipes stay first; this is the
// generic path for a novel arch the catalog does not yet name. A miss or
// decline falls through to the mainline-update offer.
func offerDiscoveredArchFork(req *launchRequest, model *placement.ModelProfile, assumeYes bool) bool {
	return offerDiscoveredArchForkWith(req, model, assumeYes, os.Stdin, os.Stderr, stdinIsTerminal(), searchArchForkPRs, installDiscoveredArchFork)
}

func offerDiscoveredArchForkWith(
	req *launchRequest,
	model *placement.ModelProfile,
	assumeYes bool,
	in io.Reader,
	out io.Writer,
	terminal bool,
	search func(context.Context, *placement.ModelProfile) ([]backends.ArchForkPR, error),
	install func(backends.Recipe) error,
) bool {
	if req == nil || model == nil || search == nil || install == nil {
		return false
	}
	arch := strings.TrimSpace(model.ModelArch)
	if arch == "" || strings.TrimSpace(req.BackendUnavailableReason) == "" {
		return false
	}
	if len(backends.RecipesForArch(arch)) > 0 {
		return false
	}
	prs, err := search(context.Background(), model)
	if err != nil {
		fmt.Fprintf(out, "[launch] could not search llama.cpp PRs for architecture %s: %v\n", arch, err)
		return false
	}
	var candidate backends.ArchForkPR
	for _, pr := range prs {
		if pr.GitURL != "" && pr.Branch != "" && pr.Commit != "" && pr.Number > 0 && !pr.Merged {
			candidate = pr
			break
		}
	}
	if candidate.Number == 0 {
		return false
	}
	recipe := candidate.RecipeForModel(discoveredForkModelName(model))
	source := fmt.Sprintf("Open llama.cpp PR #%d (%s, %s)", candidate.Number, candidate.URL, candidate.Provenance())
	if candidate.Cited {
		source = fmt.Sprintf("Hugging Face model card cites open llama.cpp PR #%d (%s, %s)", candidate.Number, candidate.URL, candidate.Provenance())
	}
	if !assumeYes {
		if !terminal {
			fmt.Fprintf(out, "[launch] %s adds %s. Install with: ggrun backend add %s --branch %s --commit %s --tag %s --checkout-name %s --route-arch %s\n",
				source, arch, recipe.GitURL, recipe.Branch, recipe.Commit, recipe.Tag, recipe.Tag, recipe.RouteArch)
			return false
		}
		fmt.Fprintf(out, "No installed backend can load architecture %s for %s. %s adds it as a separate fork named %q under .src/fork-* (mainline llama.cpp is not modified). Install that fork now? [y/N] ",
			arch, recipe.Tag, source, recipe.Tag)
		line, _ := bufio.NewReader(in).ReadString('\n')
		answer := strings.ToLower(strings.TrimSpace(line))
		if answer != "y" && answer != "yes" {
			return false
		}
	}
	fmt.Fprintf(out, "[launch] installing isolated fork %q from llama.cpp PR #%d into %s (mainline %s untouched)\n",
		recipe.Tag, candidate.Number, backends.IsolatedForkSourceDir("", recipe.GitURL, recipe.Branch, recipe.Tag), backends.MainlineSourceDir(""))
	return install(recipe) == nil
}

func discoveredForkModelName(model *placement.ModelProfile) string {
	if model == nil {
		return ""
	}
	if name := strings.TrimSpace(model.Name); name != "" {
		return name
	}
	if name := strings.TrimSpace(model.Basename); name != "" {
		return name
	}
	return placement.CalibrationModelBasename(model.Path)
}

func backendUnavailableMessage(req *launchRequest) string {
	if req != nil {
		// FAIL-CLOSED auto selection refused: the reason is specific (the chosen
		// backend cannot load the model's architecture), so surface it verbatim
		// instead of the generic "no binary found" fallback.
		if reason := strings.TrimSpace(req.BackendUnavailableReason); reason != "" {
			return reason
		}
		if req.ServerBinExplicit && strings.TrimSpace(req.ServerBin) != "" {
			if _, err := os.Stat(req.ServerBin); err != nil {
				return fmt.Sprintf("server binary %q was not found; fix the path, or omit --server-bin to let ggrun choose a backend for this model", req.ServerBin)
			}
		}
		want := requestedBackendName(req)
		if want != "" && !strings.EqualFold(want, "auto") {
			where := strings.TrimSpace(req.AppHome)
			if where == "" {
				where = backends.AppHome()
			}
			return fmt.Sprintf("selected backend %q was not found under APP_HOME %q or the registered backend paths; install/build it or choose backend auto", want, where)
		}
	}
	return "no llama-server binary found. Install one with: ggrun backend install <recipe>  (see: ggrun backend recipes)"
}

// routeArchBackend redirects to a registered fork backend when the model's
// architecture is registered with a route-arch and the backend is still
// implicit/auto. A configured or CLI-selected backend must keep its actual
// backend instead of being hijacked by a fork route.
func routeArchBackend(be *backendInfo, model *placement.ModelProfile, req *launchRequest) *backendInfo {
	if req.BackendExplicit || req.ServerBinExplicit || model == nil {
		return be
	}
	if cb := backends.ForArch(model.ModelArch); cb != nil {
		fmt.Printf("[launch] %s runs on fork backend %q — routing to %s\n", model.ModelArch, cb.Tag, cb.Path)
		return detectRegisteredBackend(cb)
	}
	return be
}

func detectRegisteredBackend(cb *backends.Backend) *backendInfo {
	if cb == nil {
		return nil
	}
	info := detectBackend(cb.Path)
	// Keep recipe identity for selection/tune-cache isolation while retaining
	// the probed flag dialect separately. A recipe name such as "hy3" must not
	// make an IK fork receive mainline split/spec flags.
	info.Tag = cb.Tag
	return info
}

func backendDialect(be *backendInfo) string {
	if be == nil {
		return "llama"
	}
	if be.Dialect != "" {
		return be.Dialect
	}
	return be.Tag
}

func backendMatches(info *backendInfo, name, want string) bool {
	want = strings.TrimSpace(strings.ToLower(want))
	if want == "" || want == "auto" {
		return true
	}
	name = strings.ToLower(name)
	tag := strings.ToLower(info.Tag)
	return tag == want || name == want ||
		(want == "ik" && tag == "ik_llama") ||
		// "llama" names the lineage, not the device dialect. detectBackend tags
		// a macOS build "metal" and a Vulkan build "vulkan" so placement does
		// not emit CUDA device-routing flags for them, but both ARE mainline
		// llama.cpp. Requiring an exact tag match made every macOS install
		// unusable out of the box: setup-home.sh records LLM_BACKEND="llama"
		// for a metal install, nothing on darwin can ever carry the llama tag,
		// and launch died with "selected backend "llama" was not found under
		// APP_HOME". ik_llama is a genuinely different fork and stays distinct.
		(want == "llama" && (tag == "llama" || tag == "vulkan" || tag == "metal")) ||
		(want == "vulkan" && (tag == "vulkan" || strings.Contains(strings.ToLower(info.Path), "vulkan"))) ||
		(want == "llama-vk" && tag == "vulkan")
}

func placementOptionsFromRequest(req *launchRequest, model *placement.ModelProfile, be *backendInfo, cacheDir string) placement.Options {
	return placementOptionsFromRequestCaps(req, model, be, cacheDir, nil)
}

// placementOptionsFromRequestCaps is placementOptionsFromRequest plus an
// optional caps argument used to derive the verified-config scope key. When
// caps is nil the scope key is left unset (callers that do not want verified
// config reuse, or cannot derive hardware, get today's behavior).
// warnIfContextForcesOffload tells the user when the context they named pushes
// the KV cache onto the host. An explicit context is never lowered -- it is their
// call -- but a silent collapse in generation speed is not a good way to find out.
//
// The comparison asks the planner the same question it is about to answer, with
// the same options and only ContextSize cleared, rather than re-deriving a fit
// separately. An independent estimate answered a subtly different question and
// named a fallback context that did not match what the planner would actually
// choose -- in both directions.
func warnIfContextForcesOffload(caps *detect.Capabilities, model *placement.ModelProfile, req *launchRequest, opts placement.Options, userSetCtx bool) {
	if !userSetCtx || caps == nil || model == nil || opts.ContextSize <= 0 || len(caps.GPUs) == 0 {
		return
	}
	fitOpts := opts
	fitOpts.CardSubset = nil
	if opts.CardSubset != nil && placement.CardSubsetConcerns(caps, model, opts) {
		// The card-subset planner keeps the cache on the cards at the typed
		// context, and its own automatic plan uses fewer cards.
		if plan, err := placement.Compute(caps, model, opts); err == nil && usesCardSubset(plan) {
			return
		}
	}
	fitOpts.ContextSize = 0
	if opts.KVPlacement != "cpu" {
		fitOpts.KVPlacement = "gpu" // the minimum may move the cache to RAM; this asks about VRAM
	}
	// A prompt hook would block on a background comparison, and this must never
	// ask the user anything.
	fitOpts.DenseCPUOffloadPrompt = nil
	fitPlan, err := placement.Compute(caps, model, fitOpts)
	if err != nil || fitPlan == nil || fitPlan.ContextSize <= 0 {
		return
	}
	if opts.ContextSize <= fitPlan.ContextSize {
		return
	}
	// The cards may still hold it, with a smaller cache type or more experts in RAM.
	typed := opts
	typed.VerifiedConfigScopeKey = ""
	if plan, err := placement.Compute(caps, model, typed); err == nil && plan.KVPlacement == "gpu" && plan.Type != placement.DenseCPUOffload {
		return
	}
	ctxOffloadWarning.Do(func() {
		fmt.Fprintf(os.Stderr,
			"[launch] warning: --ctx %d exceeds what fits in VRAM (%d); the KV cache will be offloaded to host RAM and generation will be markedly slower. --ctx %d keeps it resident.\n",
			opts.ContextSize, fitPlan.ContextSize, fitPlan.ContextSize)
	})
}

// ctxOffloadWarning keeps the "your context will offload" notice to one line:
// placement is recomputed several times per launch (measured re-plan, recovery),
// and the notice is about the user's choice, not about any individual plan.
var ctxOffloadWarning sync.Once

func placementOptionsFromRequestCaps(req *launchRequest, model *placement.ModelProfile, be *backendInfo, cacheDir string, caps *detect.Capabilities) placement.Options {
	ctxSize := resolveCtxFlag(req.CtxFlag, model.CTXTrain)
	// A resolved size here means the user named one (a number, or "max"); "fit"
	// and the empty default both resolve to 0.
	userSetCtx := ctxSize > 0
	autoContextMax := 0
	if req.ClaudeCode && ctxSize <= 0 {
		// This is a workload ceiling, not a pre-resolved context. The placement
		// package still searches the exact full-plan boundary below it, so Claude,
		// ordinary CLI, TUI, recovery, and dry-run all use one fit resolver.
		// The workload ceiling is total capacity. Native model context is a
		// per-sequence limit, applied by placement for each candidate slot count.
		autoContextMax = 1048576
		if model.CTXTrain <= 0 && model.ContextSize <= 0 {
			autoContextMax = placement.AgentContextMinimum
		}
	}
	samplingProfile := requestSamplingProfile(req, model)
	opts := placement.Options{
		ContextSize:             ctxSize,
		AutoContextMax:          autoContextMax,
		KVPlacement:             effectiveKVPlacement(req.KVPlacement, req.ExtraArgs),
		KVQuality:               req.KVQuality,
		KVQualityV:              req.KVQualityV,
		FlashAttentionOff:       flashAttentionOff(req),
		CPUMode:                 req.CPUMode,
		RamBudgetMB:             req.RamBudgetMB,
		RAMLimitPercent:         req.RAMLimitPercent,
		VRAMHeadroomMB:          req.VRAMHeadroomMB,
		RAMHeadroomMB:           req.RAMHeadroomMB + req.PlacementHostReserveMB,
		HostGrowthReserveMB:     hostGrowthReserveMB(req),
		SkipVerifiedConfig:      req.PlacementHostReserveMB > 0,
		ContextMinimum:          req.contextMinimum,
		PlanFallback:            req.contextFallback,
		ContextRuled:            &req.contextRuled,
		RequireMeasuredBuffers:  true,
		NoMMap:                  req.NoMMap,
		ForceMMap:               req.ForceMMap,
		CacheDir:                cacheDir,
		Host:                    req.Host,
		BackendTag:              backendDialect(be),
		BackendCacheTag:         probeEvidenceCacheTag(be),
		BackendIdentity:         be.Identity,
		CPUExpertMMapCapability: backendCPUExpertMMapCapability(be),
		CPUExpertMMapEvidence:   be.CPUExpertMMapEvidence,
		SamplingProfile:         samplingProfile,
		WorkloadProfile:         requestWorkloadProfile(req, model),
		WorkloadConcurrency:     requestWorkloadConcurrency(req),
		VisionAuto:              req.VisionAuto,
		MMProjPath:              req.MMProjPath,
		SpecMode:                req.SpecMode,
		ForceSpecMoE:            req.ForceSpecMoE,
		BackendHelp:             be.Help,
		SpecCandidateValidator:  backendSpecCandidateValidator(be, model.ModelArch),
		Parallel:                req.Parallel,
		ParallelExplicit:        req.parallelChosen(),
		Threads:                 req.Threads,
		CacheRAMMB:              req.CacheRAMMB,
		MaxCheckpoints:          req.MaxCheckpoints,
		MaxCheckpointsSet:       req.MaxCheckpointsSet,
		CheckpointReuseRequired: req.SWAFullWithdrawnForCheckpoints,
		// --swa-full is a passthrough flag, but placement cannot treat it as
		// one: it decides whether sliding-window layers hold the whole context,
		// which on Laguna is the difference between 13.8 GB and 54.0 GB of KV
		// and therefore between fitting and not fitting.
		SWAFull:            hasArg(req.ExtraArgs, "--swa-full"),
		BatchSize:          req.BatchSize,
		UBatchSize:         req.UBatchSize,
		BatchSizeExplicit:  req.BatchSizeSet,
		UBatchSizeExplicit: req.UBatchSizeSet,
		// Disable the model's thinking only when measuring (`--benchmark`); a
		// normal launch keeps reasoning on so tools like Claude Code can think.
		ReasoningOff: req.Benchmark || req.WorkerBenchmark,
		// --no-cached-config derives placement fresh: skip the keyed .place cache
		// and every probe/KV/prompt measurement (SkipCachedConfig implies
		// SkipPlacementCache inside Compute).
		SkipCachedConfig: req.NoCachedConfig,
		// ChatTemplate scopes placement/cache keys to the forced template entry,
		// so a verified config measured under one template is never reused under
		// another (different serving contract, different emitted flags).
		ChatTemplate: req.ChatTemplateOverride,
	}
	// Sparse lookup tables: the verified loader contract (never a help line),
	// the advertised lazy flag, and the user's explicit lazy choice.
	opts.SparseLookupCapability, opts.SparseLookupEvidence, opts.SparseLookupFlag = sparseLookupCapabilityFor(be, model)
	opts.SparseLookupPrefer = sparseLookupPreferenceFor(be, model)
	opts.SparseLookupLazy = req.SparseLookupLazy
	// Where host-resident experts execute follows the backend's effective
	// op-offload switch and threshold, which the child process inherits.
	opts.HostWeightOffload = effectiveOpOffloadFlag(req.ExtraArgs)
	opts.OpOffloadMinBatchEnv, opts.OpOffloadMinBatchEnvSet = os.LookupEnv("GGML_OP_OFFLOAD_MIN_BATCH")
	if req.GPUsFlag != "" {
		if indices, err := parseGPUIndices(req.GPUsFlag); err == nil {
			opts.GPUs = indices
		}
	}
	// Attach the reviewer companion on every Compute path — first plan and every
	// re-plan alike — so a corrective recompute never forgets the reviewer's VRAM.
	if req.ReviewerReservation != nil {
		opts.Companions = []placement.CompanionReservation{*req.ReviewerReservation}
	}
	// Attach the dense-offload prompt on every Compute path so a re-plan that
	// could still land on DenseCPUOffload asks the user instead of silently
	// spilling the model into system RAM.
	opts.DenseCPUOffloadPrompt = req.DenseOffloadPrompt
	requestedParallel := claudeCodeParallel(opts.Parallel, req.ClaudeCode, req.parallelChosen(), req.ClaudeProfile)
	requestedParallel = claudeHybridSSMSlots(requestedParallel, model, req.ClaudeCode, req.ParallelSet, req.ClaudeProfile)
	if automaticSlots(req) && opts.ContextMinimum > 0 {
		opts.ContextMinimum = max(opts.ContextMinimum, claudeSlotMin)
	}
	minimum := placement.MinimumContext(model, opts.ContextMinimum)
	if req.contextFallback && opts.ContextSize > 0 && automaticSlots(req) {
		// Without the rules a typed context has more, shorter slots.
		minimum = min(minimum, placement.UsefulContext)
		opts.ContextMinimum = minimum
	}
	opts.Parallel = claudeCodeSlotsForPlacement(
		requestedParallel,
		opts.ContextSize, minimum, req.ClaudeCode, req.ParallelSet,
	)
	opts.AutoParallel = req.ClaudeCode && !req.ParallelSet && opts.ContextSize <= 0 && requestedParallel > 1
	if opts.AutoContextMax > 0 {
		// The workload ceiling leaves one automatic slot, or every typed one, the minimum.
		held := minimum
		if !opts.AutoParallel {
			held *= max(1, opts.Parallel)
		}
		opts.AutoContextMax = max(opts.AutoContextMax, held)
	}
	if req.ClaudeCode {
		opts.RuntimePolicy = func(strategy *placement.Strategy) {
			applyClaudeCodeRuntimePolicy(strategy, model, req.BatchSizeSet, req.UBatchSizeSet, false)
		}
	}
	opts.CardSubset = req.cardSubset.options(req, cacheDir)
	warnIfContextForcesOffload(caps, model, req, opts, userSetCtx)
	attachVerifiedScopeKey(&opts, req, model, be, caps)
	return opts
}

// attachVerifiedScopeKey derives the strategy-free verified-config scope key
// from the finalized opts. It is what the reuse lookup in placement.Compute
// hashes against, and the save path uses the same computation, so save and load
// can never disagree.
func attachVerifiedScopeKey(opts *placement.Options, req *launchRequest, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities) {
	if caps == nil || req.NoCachedConfig {
		return
	}
	shape := verifiedScopeShape(model, be, caps)
	if req.verifiedScopeKey == "" || req.verifiedScopeShape != shape {
		req.verifiedScopeKey = verifiedScopeKeyString(model, be, caps, *opts, amdPowerProfileScope(req))
		req.verifiedScopeShape = shape
	}
	opts.VerifiedConfigScopeKey = req.verifiedScopeKey
}

// parallelChosen reports a number of parallel requests that the user typed or
// saved: ggrun starts from it, and its speed search leaves it alone. A saved one
// can still be lowered where several requests break Claude Code on this model or
// context; only a typed one (ParallelSet) is kept there too.
func (req *launchRequest) parallelChosen() bool {
	return req.ParallelSet || req.config.ParallelChosen()
}

// claudeCodeSlotsForPlacement applies the same context-driven slot clamp that
// claudeCodeSlotAdjust applies to the finished strategy, so the plan is computed
// for the slot count the server will actually run with.
//
// Without it the two disagreed, and the disagreement was silent and total:
// placement asked for 4 slots while the launch ran 2, and every probe/placement
// key embeds the slot count (probeParallelKey). Measured 2026-08-03 on
// DeepSeek-V4-Flash UD-Q3_K_XL — the planner looked up evidence at parallel=4,
// the preflight recorded it at parallel<=2, so a measured 9501 MiB compute
// buffer sat on disk and was never read. The planner charged 0 MiB for compute,
// over-packed CUDA0, and the load died asking for 9307 MiB. Evidence that is
// written under one key and read under another is evidence that does not exist.
func claudeCodeSlotsForPlacement(parallel, contextSize, minimum int, claudeCode, parallelExplicit bool) int {
	if !claudeCode || parallelExplicit || contextSize <= 0 || parallel <= 1 {
		return parallel
	}
	return slotsWithMinimum(parallel, contextSize, minimum)
}

// slotsWithMinimum is how many of an automatic number of slots a context gives
// the minimum per agent to, and at least one.
func slotsWithMinimum(slots, contextSize, minimum int) int {
	return min(slots, max(1, contextSize/minimum))
}

func requestSamplingProfile(req *launchRequest, model *placement.ModelProfile) string {
	if req == nil {
		return "default"
	}
	// Include every explicit backend override: unknown fork flags can affect
	// sampling or throughput too. Then add ggrun's effective Claude defaults so
	// a Claude profile cannot be reused by an ordinary OpenAI-compatible launch.
	values := append([]string(nil), req.ExtraArgs...)
	if req.BatchSizeSet {
		values = append(values, fmt.Sprintf("batch-size=%d", req.BatchSize))
	}
	if req.UBatchSizeSet {
		values = append(values, fmt.Sprintf("ubatch-size=%d", req.UBatchSize))
	}
	values = claudeCodeSamplingArgs(values, req.ClaudeCode, model, effectiveClaudePenalties(req), true)
	if len(values) == 0 && !req.ClaudeCode {
		return "default"
	}
	values = append(values, fmt.Sprintf("claude-code=%t", req.ClaudeCode))
	if profile := effectiveClaudeProfile(req); profile != "" {
		// The omitted profile and explicit agent-parallel have the same behavior;
		// identify them identically while keeping interactive separate.
		values = append(values, "claude-profile="+profile)
	}
	sum := sha256.Sum256([]byte(strings.Join(values, "\x00")))
	return fmt.Sprintf("custom-%x", sum[:8])
}

// claudeCodeParallel requests four sequence slots in Claude Code mode so the main
// turn and a small Workflow fan-out can make progress concurrently. Four is a
// concurrency default, not a claim of 4x inference throughput: active requests on
// a bandwidth-bound big MoE still share the same memory bandwidth. The explicit
// agent-interactive profile keeps the configured single foreground slot instead.
//
// claudeCodeSlotAdjust runs after placement and lowers this automatic value when
// the selected total context cannot preserve a useful per-slot window. An explicit
// --parallel always wins, including --parallel 2 for a tighter big-MoE setup or 8
// for hardware that has been proven stable under wider fan-out.
func claudeCodeParallel(parallel int, claudeCode, explicit bool, profile string) int {
	if !claudeCode || explicit {
		return parallel
	}
	switch profile {
	case claudeProfileInteractive:
		// A selected interactive profile is a preset, not merely a refusal to
		// raise the configured count. This keeps a stale LLM_PARALLEL=4 from
		// silently defeating the promised one foreground-agent lane.
		return 1
	case claudeProfileParallel:
		return 4
	default:
		if parallel < 4 {
			return 4
		}
	}
	return parallel
}

// claudeHybridSSMSlots keeps Claude Code's automatic slot count at one for a
// model with an SSM layout (the Qwen3.5-3.8 / qwen3next family). On the
// bundled ik_llama build, four slots of Qwen3.8-27B produced corrupted output
// in a Claude Code session (tool-call markup decaying into "</it>\note"
// repeats until the 32,000-token limit), both in default Claude mode and with
// --parallel 4, and again when the same traffic was replayed offline; across
// a dozen one-slot sessions of the same model none did (2026-10-13). Mixed
// prefill/decode batches of such a model also fall back to single-token
// chunks there, so the slots are slower as well. An explicit --parallel or
// the parallel profile is still honored, with a warning.
func claudeHybridSSMSlots(parallel int, model *placement.ModelProfile, claudeCode, explicit bool, profile string) int {
	if !claudeCode || model == nil || model.HasSSM == 0 || parallel <= 1 {
		return parallel
	}
	if explicit || profile == claudeProfileParallel {
		claudeHybridSSMWarn(parallel)
		return parallel
	}
	fmt.Fprintf(os.Stderr, "[claude-code] %s has an SSM layout: one slot (multi-slot output on this model family was corrupted on the bundled backend; --parallel N overrides)\n", model.Name)
	return 1
}

var claudeHybridSSMWarn = func(parallel int) {
	fmt.Fprintf(os.Stderr, "[claude-code] warning: %d slots on an SSM-layout model; multi-slot output on this model family was corrupted on the bundled backend\n", parallel)
}

// claudeSlotMin is the floor below which a session can't even hold the system
// prompt (~15-20k tokens) and requests truncate or fail outright.
const (
	claudeSlotMin = 24576
	// Live parallel-2 testing on an offloaded DeepSeek V4 showed a 512-token
	// prompt chunk holding the scheduler for about 22 seconds and reducing a
	// concurrent worker to 0.05-0.15 tok/s. Keep concurrent hybrid workloads at
	// 128 so another Claude slot gets a scheduling opportunity roughly four times
	// as often. A single foreground slot has no fairness contention, so it keeps
	// the placement-selected batch size for efficient MoE prefill. Explicit extra
	// backend arguments still override this value.
	claudeHybridBatch = 128
)

// claudeCodeSlotAdjust caps the computed --parallel so each slot keeps the minimum
// context per agent. claudeCodeParallel floors parallel at 4 BEFORE placement, which
// is right for large contexts, but 131072/4 is only 32k and "fit" mode can select
// even less (e.g. 32768/4 = 8k). Fewer, bigger slots beat undersized slots:
// more, broken ones: concurrent requests then queue (API_TIMEOUT_MS covers the
// wait) and may re-process the prompt on interleave — slow, but functional.
// Runs after placement.Compute and before Strategy.Args, so the emitted
// --parallel and the derived CLAUDE_AUTOCOMPACT_PCT_OVERRIDE stay consistent.
func claudeCodeSlotAdjust(strategy *placement.Strategy, model *placement.ModelProfile, claudeCode, parallelExplicit, batchExplicit, ubatchExplicit bool) {
	if !claudeCode || strategy == nil {
		return
	}
	if strategy.ContextSize > 0 && strategy.Parallel > 1 {
		// A user-chosen --parallel is a deliberate slot layout — keep it, warn below if tight.
		if !parallelExplicit {
			p := slotsWithMinimum(strategy.Parallel, strategy.ContextSize, placement.MinimumContext(model, strategy.ContextMinimum))
			if p < strategy.Parallel {
				fmt.Printf("[claude-code] context %d is too small for %d slots — lowering --parallel to %d (~%dk per slot)\n",
					strategy.ContextSize, strategy.Parallel, p, strategy.ContextSize/p/1000)
				strategy.Parallel = p
			}
		}
		if slot := strategy.ContextSize / strategy.Parallel; slot < claudeSlotMin {
			fmt.Printf("[claude-code] warning: only ~%dk context per slot — Claude Code needs ~24k+ just for its system prompt. Use a larger --ctx-size or a smaller model.\n", slot/1000)
		}
	}
	applyClaudeCodeRuntimePolicy(strategy, model, batchExplicit, ubatchExplicit, true)
}

// applyClaudeCodeRuntimePolicy resolves the batch graph that placement must
// account for after automatic context fit chooses a fixed slot count. The quiet
// form runs inside placement.Compute before draft/companion/cache/placement
// ledgers; the announcing form runs at finalization as a no-op safety check.
func applyClaudeCodeRuntimePolicy(strategy *placement.Strategy, model *placement.ModelProfile, batchExplicit, ubatchExplicit, announce bool) {
	if strategy == nil {
		return
	}
	// A full verified-config replay is allowed to bypass placement.Compute. Keep
	// the final serving policy model-derived as well as strategy-derived so a
	// cached record can never erase recurrent semantics, context-shift safety, or
	// the parallel-agent fairness baseline.
	if placement.HasRecurrentState(model) {
		strategy.HasSSM = true
	}
	// Normalize the slot count before applying the fairness policy: an automatic
	// 4-slot request can legitimately become one slot at a smaller context size.
	// Capping that final single foreground slot to 128 would sacrifice long-prompt
	// MoE efficiency without protecting any competing decode.
	if strategy.HasSSM && strategy.Parallel > 1 && strategy.BatchSize > claudeHybridBatch && !batchExplicit && !strategy.BatchTuned {
		target := claudeHybridBatch
		if ubatchExplicit && strategy.UBatchSize > target {
			// An explicit physical microbatch is user-owned. Keep the logical
			// batch large enough to make it real instead of advertising a value
			// llama.cpp will silently clamp.
			target = strategy.UBatchSize
		}
		if announce {
			fmt.Printf("[claude-code] hybrid recurrent model: lowering --batch-size from %d to %d so prompt prefill does not starve another active slot\n",
				strategy.BatchSize, target)
		}
		strategy.BatchSize = target
	}
	placement.NormalizeBatchSizes(strategy, model, batchExplicit, ubatchExplicit)
}

func buildLaunchServerArgs(req *launchRequest, cfg *config.Config, be *backendInfo, caps *detect.Capabilities, model *placement.ModelProfile, strategy *placement.Strategy) []string {
	if req.SpecDraftMax > 0 && strategy != nil && strategy.Draft != nil && strategy.Draft.Type != placement.DraftNone {
		strategy.Draft.DraftMax = req.SpecDraftMax
	}
	oldBatch, oldUBatch := strategy.BatchSize, strategy.UBatchSize
	if placement.NormalizeBatchSizes(strategy, model, req.BatchSizeSet, req.UBatchSizeSet) {
		fmt.Printf("[launch] normalized batch/ubatch %d/%d -> %d/%d (llama.cpp requires ubatch <= batch)\n",
			oldBatch, oldUBatch, strategy.BatchSize, strategy.UBatchSize)
	}
	serverModel := req.ModelPath
	if req.stagedModelPath != "" {
		serverModel = req.stagedModelPath
	}
	serverArgs := append([]string{be.Path}, strategy.Args(serverModel, req.Port)...)
	serverArgs = append(serverArgs, hy3CompatibilityArgs(req.ExtraArgs, model, be)...)
	serverArgs = append(serverArgs, hy3TemplateArgs(req.ExtraArgs, be)...)
	serverArgs = append(serverArgs, catalogTemplateArgs(req, cfg, model)...)
	if req.Threads == 0 {
		serverArgs = fitThreads(serverArgs, userValue(req.ExtraArgs, "cpu-range"))
	}
	serverArgs = withUserFlags(serverArgs, req.ExtraArgs)
	serverArgs = claudeCodeAliasArgs(serverArgs, req.ClaudeCode)
	var samplingSummary string
	serverArgs, samplingSummary = claudeCodeSampling(serverArgs, req.ClaudeCode, model, effectiveClaudePenalties(req), claudeSamplersSupported(be))
	announceClaudeSampling(samplingSummary)
	serverArgs = claudeCodeCacheArgs(serverArgs, req.ClaudeCode, be.Help, claudeCodeShiftableContext(model, strategy))
	serverArgs = claudeCodeProgressServerArgs(serverArgs, req.ClaudeCode, be.Help)
	serverArgs = backendVerbosityArgs(serverArgs, be.Help, be.IsIK)
	serverArgs = applyRequestDisabledBackendFlags(serverArgs, req)
	return bindFitToGuard(serverArgs, req, cfg.CacheDir, be, caps, strategy)
}

func disableBackendFlag(req *launchRequest, flag, reason string) bool {
	return disableBackendFlagWithArity(req, flag, reason, false)
}

func disableBackendFlagWithArity(req *launchRequest, flag, reason string, hasValue bool) bool {
	if req == nil || strings.TrimSpace(flag) == "" {
		return false
	}
	if req.DisabledBackendFlags == nil {
		req.DisabledBackendFlags = make(map[string]string)
	}
	if _, exists := req.DisabledBackendFlags[flag]; exists {
		return false
	}
	req.DisabledBackendFlags[flag] = reason
	if hasValue {
		if req.DisabledBackendFlagValues == nil {
			req.DisabledBackendFlagValues = make(map[string]bool)
		}
		req.DisabledBackendFlagValues[flag] = true
	}
	return true
}

func applyDisabledBackendFlags(args []string, disabled map[string]string) []string {
	if len(args) == 0 || len(disabled) == 0 {
		return args
	}
	out := make([]string, 0, len(args))
	for index := 0; index < len(args); index++ {
		arg := args[index]
		if _, remove := disabled[arg]; remove {
			// The arity map belongs to the request, but this function is retained as
			// the boolean-only compatibility helper for existing call sites.
			continue
		}
		out = append(out, arg)
	}
	return out
}

func applyRequestDisabledBackendFlags(args []string, req *launchRequest) []string {
	if req == nil || len(req.DisabledBackendFlags) == 0 {
		return args
	}
	out := make([]string, 0, len(args))
	for index := 0; index < len(args); index++ {
		arg := args[index]
		if _, remove := req.DisabledBackendFlags[arg]; remove {
			if req.DisabledBackendFlagValues[arg] && index+1 < len(args) {
				index++
			}
			continue
		}
		out = append(out, arg)
	}
	return out
}

// backendVerbosityArgs raises the backend's log level to trace, because ggrun's
// whole approach is to read measurements out of the backend rather than model
// them -- and the measurements that matter are not printed at the default level.
//
// llama.cpp defaults to verbosity 3 (info). At that level ggrun cannot see:
//
//   - "forcing full prompt re-processing due to lack of cache data" and
//     "restored context checkpoint", which are the only evidence of whether a
//     sliding-window model reused any prefix at all. This project ran for weeks
//     re-prefilling every turn -- 0 reused tokens out of 1.16 million measured
//     after the fact -- with nothing in the logs to say so.
//   - "cache state: N prompts, X MiB (limits: ...)", the host prompt cache's own
//     accounting, which is what CRAM should be sized from.
//   - the per-checkpoint search decisions that explain a reuse miss.
//
// Trace, not debug: level 5 adds per-token output that makes a multi-hour agent
// log unusable, while level 4 adds only these decision points. An explicit
// backend-supported verbosity flag, or LLAMA_ARG_LOG_VERBOSITY in the
// environment, still wins.
//
// ik_llama has no trace level: it prints these lines as warnings and info at
// its default, and any --verbosity above 0 turns on the server's VERB dump of
// every request body and slot. One 2-minute Claude Code task wrote a 308 MB log
// with the prompts in plain text (2026-10-14), so ik gets no level.
func backendVerbosityArgs(args []string, backendHelp string, isIK bool) []string {
	if isIK || os.Getenv("LLAMA_ARG_LOG_VERBOSITY") != "" {
		return args
	}
	for _, a := range args {
		if a == "-lv" || a == "--verbosity" || a == "--log-verbosity" ||
			strings.HasPrefix(a, "-lv=") || strings.HasPrefix(a, "--verbosity=") ||
			strings.HasPrefix(a, "--log-verbosity=") {
			return args
		}
	}
	// Backend forks do not share one spelling. Recent ik_llama advertises only
	// --verbosity, while mainline/older forks may advertise -lv as an alias.
	// Merely finding the long spelling and then emitting the short one caused the
	// entire V4 command to abort in argument parsing before model load. Select an
	// exact advertised spelling and make an unavailable help surface mean "do not
	// assume" rather than guessing a flag.
	flag := ""
	switch {
	case helpHasExactFlag(backendHelp, "-lv"):
		flag = "-lv"
	case helpHasExactFlag(backendHelp, "--verbosity"):
		flag = "--verbosity"
	case helpHasExactFlag(backendHelp, "--log-verbosity"):
		flag = "--log-verbosity"
	}
	if flag == "" {
		return args
	}
	return append(args, flag, strconv.Itoa(backendTraceVerbosity))
}

// validateBackendLaunchArgs makes backend compatibility a launch invariant,
// not something discovered after a helper or a 100+ GB model has started. Both
// maintained llama-server families parse every preceding option before handling
// a trailing --version. That gives us an exact, no-weight-load parser probe of
// the final argv, including tune-cache and backend-dialect additions.
func validateBackendLaunchArgs(be *backendInfo, args []string) error {
	if be == nil || len(args) == 0 || strings.TrimSpace(args[0]) == "" {
		return fmt.Errorf("cannot validate an empty backend launch command")
	}
	if backendLoaderFailed(be.Help) {
		detail := strings.TrimSpace(firstNonEmptyLine(be.Help))
		if detail == "" {
			detail = "shared library or loader error"
		}
		return fmt.Errorf("backend %s cannot start: %s", be.Path, detail)
	}
	probeFlag := ""
	switch {
	case helpHasExactFlag(be.Help, "--version"):
		probeFlag = "--version"
	case helpHasExactFlag(be.Help, "--help"):
		probeFlag = "--help"
	default:
		return fmt.Errorf("backend %s exposes neither --version nor --help, so ggrun cannot validate its launch dialect safely", be.Path)
	}

	probeArgs := append([]string(nil), server.LoadModeArgs(args)[1:]...)
	probeArgs = append(probeArgs, probeFlag)
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, args[0], probeArgs...)
	cmd.Env = server.ChildEnv(os.Environ(), args)
	if hubDir, ok, err := libhub.Setup(be.Path); err != nil {
		return fmt.Errorf("prepare backend libraries for argument validation: %w", err)
	} else if ok {
		defer libhub.Cleanup(hubDir)
		cmd.Env = libhub.ApplyHubToChildEnv(cmd.Env, hubDir)
	}
	out, runErr := cmd.CombinedOutput()
	if ctx.Err() != nil {
		return fmt.Errorf("backend %s argument validation timed out before any model load", be.Path)
	}
	if diagnostic := backendArgumentDiagnostic(string(out)); diagnostic != "" {
		return &backendArgValidationError{Backend: be.Path, Flag: rejectedBackendFlag(diagnostic), Diagnostic: diagnostic}
	}
	if runErr == nil {
		return nil
	}
	// Some older llama-server builds deliberately return non-zero for --help.
	// A real usage page proves the parser reached the requested help action; a
	// loader crash or missing shared library does not.
	if probeFlag == "--help" && strings.Contains(strings.ToLower(string(out)), "usage:") {
		return nil
	}
	detail := strings.TrimSpace(firstNonEmptyLine(string(out)))
	if detail == "" {
		detail = runErr.Error()
	}
	return fmt.Errorf("backend %s could not validate the generated launch command before model load: %s", be.Path, detail)
}

type backendArgValidationError struct {
	Backend    string
	Flag       string
	Diagnostic string
}

func (e *backendArgValidationError) Error() string {
	return fmt.Sprintf("backend %s rejected the generated launch command before model load: %s", e.Backend, e.Diagnostic)
}

func rejectedBackendFlag(diagnostic string) string {
	for _, field := range strings.Fields(diagnostic) {
		candidate := strings.Trim(field, "'\"`:,;()[]{}")
		if strings.HasPrefix(candidate, "--") && len(candidate) > 2 {
			return candidate
		}
		if strings.HasPrefix(candidate, "-") && len(candidate) > 1 {
			if _, err := strconv.ParseFloat(candidate, 64); err != nil {
				return candidate
			}
		}
	}
	return ""
}

func backendArgumentDiagnostic(output string) string {
	for _, line := range strings.Split(output, "\n") {
		trimmed := strings.TrimSpace(line)
		lower := strings.ToLower(trimmed)
		if strings.Contains(lower, "unknown argument") ||
			strings.Contains(lower, "unrecognized argument") ||
			strings.Contains(lower, "invalid argument") ||
			strings.Contains(lower, "unrecognized option") ||
			strings.Contains(lower, "invalid option") ||
			strings.Contains(lower, "while handling argument") {
			return trimmed
		}
	}
	return ""
}

func firstNonEmptyLine(output string) string {
	for _, line := range strings.Split(output, "\n") {
		if trimmed := strings.TrimSpace(line); trimmed != "" {
			return trimmed
		}
	}
	return ""
}

// backendTraceVerbosity is llama.cpp's LOG_LEVEL_TRACE.
const backendTraceVerbosity = 4

// hy3CompatibilityArgs supplies only the metadata omitted by the known HY3
// GGUF layout. The values are derived from tensors by parse_gguf.py, restricted
// to ggrun's reviewed HY3 recipe, and appear before user extra arguments so a
// deliberate override remains authoritative.
func hy3CompatibilityArgs(extra []string, model *placement.ModelProfile, be *backendInfo) []string {
	if model == nil || be == nil || !strings.EqualFold(model.ModelArch, "hy_v3") || !strings.EqualFold(be.Tag, "hy3") {
		return nil
	}
	args := make([]string, 0, 4)
	if model.ExpertSharedCountInferred && model.ExpertSharedCount > 0 && !hasKVOverride(extra, "hy_v3.expert_shared_count") {
		args = append(args, "--override-kv", fmt.Sprintf("hy_v3.expert_shared_count=int:%d", model.ExpertSharedCount))
	}
	if model.LeadingDenseInferred && model.LeadingDense >= 0 && !hasKVOverride(extra, "hy_v3.leading_dense_block_count") {
		args = append(args, "--override-kv", fmt.Sprintf("hy_v3.leading_dense_block_count=int:%d", model.LeadingDense))
	}
	return args
}

func hasKVOverride(args []string, key string) bool {
	for i := 0; i < len(args); i++ {
		value := ""
		if args[i] == "--override-kv" && i+1 < len(args) {
			value = args[i+1]
			i++
		} else if strings.HasPrefix(args[i], "--override-kv=") {
			value = strings.TrimPrefix(args[i], "--override-kv=")
		}
		if strings.HasPrefix(value, key+"=") {
			return true
		}
	}
	return false
}

// hy3TemplateArgs replaces the GGUF's Python-specific .format() template with
// the equivalent minja-compatible template shipped by the reviewed HY3 fork.
// It is deliberately recipe-scoped and never overrides a user's explicit chat
// template choice.
func hy3TemplateArgs(extra []string, be *backendInfo) []string {
	if be == nil || !strings.EqualFold(be.Tag, "hy3") || hasChatTemplateOverride(extra) {
		return nil
	}
	root := filepath.Dir(filepath.Dir(filepath.Dir(be.Path)))
	template := filepath.Join(root, "models", "templates", "Hy3.jinja")
	if info, err := os.Stat(template); err != nil || info.IsDir() {
		return nil
	}
	return []string{"--chat-template-file", template}
}

func hasChatTemplateOverride(args []string) bool {
	for _, arg := range args {
		if arg == "--chat-template" || arg == "--chat-template-file" ||
			strings.HasPrefix(arg, "--chat-template=") || strings.HasPrefix(arg, "--chat-template-file=") {
			return true
		}
	}
	return false
}

// catalogTemplateArgs overrides the GGUF's embedded chat template with a
// corrected copy from the data-driven chat-template catalog (pkg/chattemplate).
// Some models ship GGUFs whose embedded template contains a Jinja
// `raise_exception('System message must be at the beginning.')` guard that
// fires when a system message is not the first message (llama.cpp appends its
// own tool-instruction system message during tool-call parser generation),
// 400ing every such request under --jinja with "Unable to generate parser for
// this template." Tool calls REQUIRE --jinja, so the fix is to keep --jinja and
// serve a corrected template instead of dropping the flag.
//
// Which model gets which corrected template is pure catalog data: adding an
// entry to pkg/chattemplate/catalog.json fixes any future broken model with no
// code change. The corrected template is materialized into the ggrun cache dir
// so the backend receives a real --chat-template-file path. A user's explicit
// chat template choice (--chat-template or --chat-template-file) always wins.
func catalogTemplateArgs(req *launchRequest, cfg *config.Config, model *placement.ModelProfile) []string {
	if req == nil || cfg == nil || model == nil {
		return nil
	}
	// A passthrough --chat-template/--chat-template-file (e.g. after a --) is a
	// direct backend flag: it wins over both the catalog auto-match and the
	// --chat-template name override.
	if hasChatTemplateOverride(req.ExtraArgs) {
		return nil
	}
	var entry chattemplate.Entry
	var ok bool
	if override := strings.TrimSpace(req.ChatTemplateOverride); override != "" {
		// Explicit user selection by catalog name forces that entry regardless
		// of arch/basename and regardless of whether the embedded template is
		// broken.
		entry, ok = chattemplate.ResolveOverride(override)
		if !ok {
			return nil
		}
	} else {
		arch := model.ModelArch
		basename := model.Basename
		if basename == "" {
			basename = filepath.Base(model.Path)
		}
		// Detect the raise_exception guard in the model's own embedded template.
		embedded := gguf.ChatTemplate(model.Path)
		entry, ok = chattemplate.Resolve(arch, basename, embedded, true)
		if !ok {
			return nil
		}
	}
	cacheDir := cfg.CacheDir
	if req.argvCacheDir != "" {
		cacheDir = req.argvCacheDir
	}
	path, err := chattemplate.Materialize(cacheDir, entry)
	if err != nil {
		fmt.Fprintf(os.Stderr, "[launch] warning: chat-template override for %s unavailable: %v\n", entry.Name, err)
		return nil
	}
	return []string{"--chat-template-file", path}
}

// specLaunchIdentity fingerprints the final runtime argv after tune caches,
// automatic Claude sampling and recovery placement have all been applied. Port
// and bind host are excluded because they do not affect model performance.
func specLaunchIdentity(args []string) string {
	canonical := make([]string, 0, len(args))
	for i := 1; i < len(args); i++ { // backend binary has its own scope identity
		arg := args[i]
		if arg == "--port" || arg == "--host" {
			i++
			continue
		}
		canonical = append(canonical, arg)
	}
	data, _ := json.Marshal(canonical)
	sum := sha256.Sum256(data)
	return fmt.Sprintf("%x", sum[:16])
}

// planDerivedLaunchFlags are the flags placement computes rather than the user
// choosing. Each carries a value, and all of them are excluded from the identity
// a crash log is filed under.
//
// They have to be: recovery exists precisely to change these. Keying the log on
// them files every attempt under a different name, so the next launch reads a
// path that was never written and re-plans the placement that just aborted. That
// is not hypothetical -- it is what happened here once `-cram` became a derived
// value. Three consecutive launches crashed at `--n-cpu-moe 23`; their argv
// differed only in `-cram` (9753, 9752, 9742, tracking free-RAM drift), which
// was enough to give each its own scope, and no OOM was ever recorded.
var planDerivedLaunchFlags = map[string]bool{
	"--port": true, "--host": true,
	"-ot": true, "--override-tensor": true,
	"--n-cpu-moe": true, "--tensor-split": true, "--split-mode": true,
	"-ngl": true, "--n-gpu-layers": true, "--gpu-layers": true,
	"-cram": true, "--cache-ram": true, "--ctx-checkpoints": true,
}

// recoveryLaunchIdentity identifies the launch *shape* -- model, context, slots,
// KV, batch, sampling, spec -- with the placement decisions removed. Two runs
// that differ only in how placement split the model share an identity, which is
// what lets the second one read the first one's crash.
//
// Kept separate from specLaunchIdentity on purpose: that one verifies a
// speculative result was produced by an exact command line and must stay exact.
func recoveryLaunchIdentity(args []string) string {
	canonical := make([]string, 0, len(args))
	for i := 1; i < len(args); i++ { // backend binary has its own scope identity
		if planDerivedLaunchFlags[args[i]] {
			i++
			continue
		}
		canonical = append(canonical, args[i])
	}
	data, _ := json.Marshal(canonical)
	sum := sha256.Sum256(data)
	return fmt.Sprintf("%x", sum[:16])
}

// claudeLaunchLogScope ties a recoverable Claude server log to the effective
// workload profile, exact backend build, and the launch shape. A port-only
// filename let an old interactive/parallel run donate (or suppress) OOM evidence
// for a different runtime shape.
func claudeLaunchLogScope(req *launchRequest, model *placement.ModelProfile, be *backendInfo, serverArgs []string) string {
	material := strings.Join([]string{
		"claude-server-log-v2",
		requestWorkloadProfile(req, model),
		evidenceBackendCacheTag(be),
		recoveryLaunchIdentity(req.cardSubset.withoutPlannedDevices(req, serverArgs)),
	}, "\x00")
	sum := sha256.Sum256([]byte(material))
	return fmt.Sprintf("%x", sum[:12])
}

func backendMemoryMaxMB(req *launchRequest, caps *detect.Capabilities) int {
	if req == nil || caps == nil {
		return 0
	}
	if runtime.GOOS != "linux" {
		return 0
	}
	limit := caps.RAM.FreeMB
	if req.RamBudgetMB > 0 && (limit <= 0 || req.RamBudgetMB < limit) {
		limit = req.RamBudgetMB
	} else if req.RamBudgetMB <= 0 && req.RAMLimitPercent > 0 {
		if percentLimit := detect.RAMLimitMB(caps.RAM, req.RAMLimitPercent); percentLimit < limit {
			limit = percentLimit
		}
	}
	if req.RAMHeadroomMB > 0 {
		limit -= req.RAMHeadroomMB
	}
	if limit <= 0 {
		return 0
	}
	return limit
}

// hostGrowthReserveMB is the Linux containment gate's reserve for placement
// to plan around. Other platforms have no cgroup gate; their ordinary runtime,
// checkpoint and explicit RAM headroom accounting remains in placement.
// A re-plan already holding the reserve back passes 0 to avoid double charging.
func hostGrowthReserveMB(req *launchRequest) int {
	if runtime.GOOS != "linux" || req == nil || req.PlacementHostReserveMB > 0 || req.CgroupHeadroomMB <= 0 {
		return 0
	}
	return req.CgroupHeadroomMB
}

func validateHostMemoryContainment(req *launchRequest, caps *detect.Capabilities, strategy *placement.Strategy) error {
	if runtime.GOOS != "linux" || req == nil || caps == nil || strategy == nil {
		return nil
	}
	hostMemoryPlacement := strategy.Type == placement.CPUOnly ||
		strategy.Type == placement.DenseCPUOffload ||
		strategy.Type == placement.MoEOffload
	if !hostMemoryPlacement {
		return nil
	}
	if req.RamBudgetMB <= 0 && req.RAMHeadroomMB <= 0 && req.RAMLimitPercent <= 0 {
		return fmt.Errorf(
			"%s placement uses host RAM and requires --ram-limit-percent, --ram-budget, or --ram-headroom",
			strategy.Type,
		)
	}
	if backendMemoryMaxMB(req, caps) <= 0 {
		return fmt.Errorf("host-memory containment limit is not positive")
	}
	// Fail-closed pre-launch gate (Fix B.4): refuse to start when the plan's own
	// resident footprint plus its larger future reserve (measured-footprint
	// headroom or CRAM) would exceed the whole-host ceiling. The plan's expert
	// bytes are exact, so a plan that can
	// only run by blowing past the ceiling is a plan that would OOM its own
	// scope at runtime (the 41-layer V4 crash: planned ~116 GB vs a ~111 GB
	// ceiling, --ctx-checkpoints 16). Refusing here forces a Fix-A re-plan (more
	// GPU layers, fewer CPU layers) instead of launching into a guaranteed death.
	// A 0 headroom disables the gate (--cgroup-headroom 0).
	//
	// Scoped to --no-mmap (anonymous) plans: file-backed expert pages are
	// reclaimable page cache that can legitimately overshoot the resident
	// footprint, so the mmap reclaim band absorbs it (see backendStartOptions).
	if req.CgroupHeadroomMB > 0 && strategy.PlannedHostFootprintMB > 0 && !strategyUsesReclaimableMMap(strategy) {
		ceiling := backendMemoryMaxMB(req, caps)
		plannedReserve := req.CgroupHeadroomMB
		if strategy.CRAM > plannedReserve {
			plannedReserve = strategy.CRAM
		}
		if strategy.PlannedHostFootprintMB+plannedReserve > ceiling {
			return &hostMemoryCeilingError{fmt.Sprintf(
				"planned host footprint %d MiB + required reserve %d MiB (cgroup headroom %d MiB, CRAM %d MiB) exceeds the %d MiB whole-host ceiling; refusing to launch a server that cannot be contained (re-plan with fewer CPU expert layers)",
				strategy.PlannedHostFootprintMB, plannedReserve, req.CgroupHeadroomMB, strategy.CRAM, ceiling,
			)}
		}
	}
	return nil
}

// errMMapUnapproved is confirmRequiredMMap's refusal where nobody can answer.
var errMMapUnapproved = errors.New("placement requires file-backed mmap; rerun with --mmap to approve it explicitly")

var errMMapDeclined = errors.New("mmap declined; use --no-mmap with a placement that fits resident RAM")

func confirmRequiredMMap(req *launchRequest, strategy *placement.Strategy, input io.Reader, output io.Writer, interactive bool) error {
	if req == nil || strategy == nil || !strategy.MMapRequired || req.ForceMMap {
		return nil
	}
	if !interactive {
		return errMMapUnapproved
	}
	fmt.Fprint(output, "Placement requires file-backed mmap and may page model weights from disk. Use mmap? [y/N] ")
	answer, err := bufio.NewReader(input).ReadString('\n')
	if err != nil && len(answer) == 0 {
		return fmt.Errorf("read mmap confirmation: %w", err)
	}
	switch strings.ToLower(strings.TrimSpace(answer)) {
	case "y", "yes":
		req.ForceMMap = true
		req.NoMMap = false
		return nil
	default:
		// A negative answer is a policy choice, not a terminal placement error.
		// The launcher catches the sentinel and recomputes through the normal
		// placement engine with strict resident accounting.
		req.NoMMap = true
		req.ForceMMap = false
		return errMMapDeclined
	}
}

func confirmMainModelReviewerFallback(input io.Reader, output io.Writer, interactive bool) error {
	if !interactive {
		return fmt.Errorf("resident placement fits only without the separate Claude Auto reviewer; set GGRUN_CLAUDE_AUTO_REVIEWER=off to choose that mode explicitly")
	}
	fmt.Fprint(output, "Resident placement fits without the separate Claude Auto reviewer. Continue with Auto reviews routed through the main model? [y/N] ")
	answer, err := bufio.NewReader(input).ReadString('\n')
	if err != nil && len(answer) == 0 {
		return fmt.Errorf("read reviewer fallback confirmation: %w", err)
	}
	switch strings.ToLower(strings.TrimSpace(answer)) {
	case "y", "yes":
		return nil
	default:
		return fmt.Errorf("main-model reviewer fallback declined")
	}
}

// tryResidentWithoutClaudeReviewer is the last safe resident fallback for a
// Claude Code launch. It never weakens the placement engine's RAM checks: it
// asks that same engine whether removing only the optional helper reservation
// creates a valid --no-mmap plan, then asks before adopting it. The gateway
// remains active and routes Auto review requests through the main model.
func tryResidentWithoutClaudeReviewer(
	req *launchRequest,
	originalErr error,
	input io.Reader,
	output io.Writer,
	interactive bool,
	compute func(*launchRequest) (*placement.Strategy, error),
) (*placement.Strategy, error) {
	if req == nil || !req.ClaudeCode || !req.NoMMap || req.ClaudeReviewerDisabled || req.ReviewerReservation == nil || compute == nil {
		return nil, originalErr
	}
	candidateReq := reviewerFreeCandidate(req)
	candidate, err := compute(&candidateReq)
	if err != nil || candidate == nil || candidate.MMapRequired {
		return nil, originalErr
	}
	if err := confirmMainModelReviewerFallback(input, output, interactive); err != nil {
		if !interactive {
			return nil, fmt.Errorf("%w\n%v", originalErr, err)
		}
		return nil, originalErr
	}
	adoptReviewerFreeCandidate(req, &candidateReq)
	req.claudeSelfClassifyApproved = interactive
	fmt.Fprintln(output, "[launch] separate Auto reviewer disabled; Auto reviews will use the main model")
	return candidate, nil
}

// reviewerFreeCandidate is req without the separate Auto reviewer. The reviewer
// reservation is part of the verified-config scope, so the candidate re-derives
// its key instead of inheriting the with-reviewer key memoized by the first
// plan: its lookup and, once adopted, its save then use the key a relaunch
// without the reviewer computes, and a reviewer-free plan is never filed under
// a key a reviewer launch would replay.
func reviewerFreeCandidate(req *launchRequest) launchRequest {
	candidate := *req
	candidate.ReviewerReservation = nil
	candidate.ClaudeReviewerDisabled = true
	candidate.verifiedScopeKey = ""
	candidate.verifiedScopeShape = ""
	return candidate
}

// adoptReviewerFreeCandidate commits the reviewer drop to req, with the
// verified-config key the candidate plan was looked up under.
func adoptReviewerFreeCandidate(req, candidate *launchRequest) {
	req.ReviewerReservation = nil
	req.ClaudeReviewerDisabled = true
	req.verifiedScopeKey = candidate.verifiedScopeKey
	req.verifiedScopeShape = candidate.verifiedScopeShape
}

// proactivelyDropReviewerForVRAMModel is the proactive counterpart to
// tryResidentWithoutClaudeReviewer. Where the fallback reacts to a placement that
// FAILS with the reviewer seated, this gate acts up front on the first plan that
// fits with the reviewer seated. Its one job is to shed a separate Auto reviewer
// that genuinely cannot be co-resident with the main model — and, crucially, to
// NEVER silently route Auto review through the main model.
//
// A reviewer exists to be a SEPARATE model judging the main model's output;
// dropping it makes the main model review itself, which is both unwanted and
// (for a safety/security classifier) insecure. So the gate keeps the reviewer
// whenever the recomputed main-model-only plan leaves enough spare VRAM for the
// configured reviewer to sit alongside the main model. Only when the main model
// consumes the device with no room for a separate reviewer is the drop even
// considered — and that self-review is permitted only with the user's explicit
// consent, mirroring confirmMainModelReviewerFallback. Returns the strategy to
// launch with: the recomputed main-model-only plan when the reviewer was dropped
// (self-review, consented), or the original strategy otherwise.
func proactivelyDropReviewerForVRAMModel(
	req *launchRequest,
	caps *detect.Capabilities,
	model *placement.ModelProfile,
	strategy *placement.Strategy,
	compute func(*launchRequest) (*placement.Strategy, error),
	input io.Reader,
	output io.Writer,
	interactive bool,
	cacheDir string,
) *placement.Strategy {
	if req == nil || strategy == nil || compute == nil {
		return strategy
	}
	// The request must actually have a GPU reviewer seat to reclaim.
	if !req.ClaudeCode || req.ClaudeReviewerDisabled || req.ReviewerReservation == nil {
		return strategy
	}
	// The gate only ever considers a fully-resident dense plan; MoE/offload
	// strategies keep their separate reviewer and their own reactive fallback.
	if strategy.MMapRequired || strategy.IsMoE {
		return strategy
	}
	if strategy.Type != placement.SingleGPU && strategy.Type != placement.MultiGPUDense {
		return strategy
	}
	candidateReq := reviewerFreeCandidate(req)
	candidate, err := compute(&candidateReq)
	if err != nil || candidate == nil || candidate.MMapRequired {
		return strategy
	}
	// The recomputed plan must still be a fully-resident dense plan; a recompute
	// that degraded to offload means dropping the reviewer costs the model its
	// residency, which is exactly the OOM risk the gate must not take.
	if candidate.IsMoE ||
		(candidate.Type != placement.SingleGPU && candidate.Type != placement.MultiGPUDense) {
		return strategy
	}
	headroom := placement.StrategyVRAMHeadroomMB(caps, model, candidate, cacheDir)
	// A separate reviewer is only ever worth shedding if it cannot already sit
	// alongside the main model. When the main model's plan leaves room for the
	// configured reviewer's own footprint in the spare VRAM, the reviewer stays
	// co-resident so a separate model keeps reviewing — dropping it here would
	// silently hand the review to the main model (the self-review regression).
	if headroom >= req.ReviewerReservation.VRAMMB {
		return strategy
	}
	// The main model alone leaves no room for a separate reviewer: the only way to
	// shed the reviewer is to have the main model review itself. That is never
	// silent — it requires the user's explicit approval, or fail-closed.
	if err := confirmProactiveSelfReview(input, output, interactive); err != nil {
		return strategy
	}
	adoptReviewerFreeCandidate(req, &candidateReq)
	// Only an interactive yes is remembered; the env opt-in applies per launch.
	req.claudeSelfClassifyApproved = interactive
	fmt.Fprintf(output, "[launch] no VRAM room for a separate Auto reviewer next to the main model; Auto reviews will use the main model (self-review)\n")
	return candidate
}

// confirmProactiveSelfReview asks before letting the main model review its own
// output. Self-review is insecure for a safety classifier, so it is fail-closed:
// non-interactive launches need the explicit GGRUN_CLAUDE_AUTO_SELF_REVIEW=on
// opt-in, and an interactive decline keeps the separate reviewer. This mirrors
// the safety posture of confirmMainModelReviewerFallback.
func confirmProactiveSelfReview(input io.Reader, output io.Writer, interactive bool) error {
	if !interactive {
		if strings.EqualFold(strings.TrimSpace(os.Getenv("GGRUN_CLAUDE_AUTO_SELF_REVIEW")), "on") {
			return nil
		}
		return fmt.Errorf("no VRAM room for a separate Auto reviewer next to the main model; the main model would review its own output (insecure). set GGRUN_CLAUDE_AUTO_SELF_REVIEW=on to allow self-review explicitly")
	}
	fmt.Fprint(output, "No VRAM room for a separate Auto reviewer next to the main model. Let the main model review its own output (insecure)? [y/N] ")
	answer, err := bufio.NewReader(input).ReadString('\n')
	if err != nil && len(answer) == 0 {
		return fmt.Errorf("read self-review confirmation: %w", err)
	}
	switch strings.ToLower(strings.TrimSpace(answer)) {
	case "y", "yes":
		return nil
	default:
		return fmt.Errorf("main-model self-review declined")
	}
}

func confirmLiveMemoryProbe(req *launchRequest, reason string, input io.Reader, output io.Writer, interactive bool) error {
	if req == nil {
		return fmt.Errorf("live memory probe approval requires a launch request")
	}
	if req.AllowLiveMemoryProbe {
		return nil
	}
	if !interactive {
		return &liveProbeDeclinedError{fmt.Errorf("%s; rerun with --allow-live-memory-probe", reason)}
	}
	fmt.Fprintf(output, "%s. Run one contained live memory probe? This can take as long as loading the model. [y/N] ", reason)
	answer, err := bufio.NewReader(input).ReadString('\n')
	if err != nil && len(answer) == 0 {
		return &liveProbeDeclinedError{fmt.Errorf("read live memory probe confirmation: %w", err)}
	}
	switch strings.ToLower(strings.TrimSpace(answer)) {
	case "y", "yes":
		req.AllowLiveMemoryProbe = true
		return nil
	default:
		return &liveProbeDeclinedError{errors.New("live memory probe declined")}
	}
}

// liveProbeDeclinedError ends a launch whose live memory probe nobody approved.
type liveProbeDeclinedError struct{ err error }

func (e *liveProbeDeclinedError) Error() string { return e.err.Error() }
func (e *liveProbeDeclinedError) Unwrap() error { return e.err }

// rememberLiveMemoryProbeConsent persists an approval made at the interactive
// prompt. A command-line --allow-live-memory-probe remains a one-launch
// override because this helper is called only after the prompt path. Failure to
// remember the preference must not invalidate consent for the current launch.
func rememberLiveMemoryProbeConsent(cfg *config.Config, output io.Writer) {
	if cfg == nil || cfg.AllowLiveMemoryProbe {
		return
	}
	cfg.AllowLiveMemoryProbe = true
	// Only the approval goes into the file: cfg also holds this launch's flags
	// and environment.
	saved, err := config.LoadPersisted()
	if err == nil {
		saved.AllowLiveMemoryProbe = true
		err = saved.Save()
	}
	if err != nil {
		fmt.Fprintf(output, "[config] warning: live memory probe approved for this launch, but the preference could not be saved: %v\n", err)
		return
	}
	fmt.Fprintln(output, "[config] live memory probe approval saved; future launches will not ask again")
}

// stdinIsTerminal reports whether a consent prompt could actually be answered.
// A ModeCharDevice test is not enough: /dev/null is a character device, and
// stdin redirected from it is what CI, nohup, cron and service units provide.
// Treating that as a terminal printed [y/N], read EOF and declined, so a
// headless launch never showed the exact install command it had for this case.
func stdinIsTerminal() bool {
	return term.IsTerminal(os.Stdin.Fd())
}

// hostExpertPinningEnv disables ik_llama's pinned host buffer when the plan
// parks expert tensors on the CPU.
//
// ik's CUDA host buffer is not a plain allocation. On Linux
// (ggml/src/ggml-cuda.cu ggml_cuda_host_malloc) it mmaps the whole request as
// MAP_ANONYMOUS, prefaults every single page (MADV_POPULATE_WRITE, or a manual
// byte-touch loop when that is unavailable), then cudaHostRegister()s the
// result. For the DeepSeek-V4 plan on this class of machine that is 84 GiB:
// ~22 million pages faulted in and then page-locked before the first weight is
// read. Observed 2026-08-04 as a launch that sat at a flat 88 GB RSS with the
// progress bar frozen -- not deadlocked, just paying that bill.
//
// GGML_CUDA_NO_PINNED makes ggml_cuda_host_malloc return nullptr immediately,
// and the caller has an explicit "fallback to cpu buffer" branch
// (ggml_backend_cuda_host_buffer_type_alloc_buffer), so the experts land in an
// ordinary CPU buffer instead. Resident loading is preserved -- which is the
// behaviour worth keeping, since a long one-time load beats permanently paging
// experts off SSD -- and the placement math above it stays correct, because it
// already budgets those bytes as resident.
//
// The cost is real and one-directional: pageable memory cannot use async DMA,
// so prompt processing is slower than it would be with pinning. A server that
// cannot finish loading has no throughput at all, so this is the right trade.
func hostExpertPinningEnv(be *backendInfo, serverArgs []string) []string {
	if be == nil || !be.IsIK {
		return nil
	}
	if !argsOffloadExpertsToCPU(serverArgs) {
		return nil
	}
	return []string{"GGML_CUDA_NO_PINNED=1"}
}

// argsOffloadExpertsToCPU reports whether the generated command line actually
// parks expert tensors in host memory. Keyed off the emitted argv rather than
// the strategy so it cannot drift from what the backend is really told, the
// user's own spelling of these flags included.
func argsOffloadExpertsToCPU(serverArgs []string) bool {
	for i, a := range serverArgs {
		option := flagOption(a)
		if option == "cpu-moe" {
			return true
		}
		if option == "n-cpu-moe" && i+1 < len(serverArgs) && serverArgs[i+1] != "0" {
			return true
		}
		if option == "override-tensor" && i+1 < len(serverArgs) && strings.Contains(strings.ToUpper(serverArgs[i+1]), "=CPU") {
			return true
		}
	}
	return false
}

// argsMMapBackedExperts reports whether the emitted command leaves CPU-side
// expert tensors file-backed rather than copied into host buffers. Keyed off
// argv for the same reason as argsOffloadExpertsToCPU: it cannot drift from
// what the backend is actually told.
func argsMMapBackedExperts(be *backendInfo, serverArgs []string) bool {
	if !cpuExpertsFileBacked(be) {
		return false
	}
	if !argsOffloadExpertsToCPU(serverArgs) {
		return false
	}
	for _, a := range serverArgs {
		if a == "--no-mmap" {
			return false
		}
	}
	return true
}

func strategyUsesReclaimableMMap(strategy *placement.Strategy) bool {
	if strategy == nil || !strategy.MMap || strategy.ReclaimableHostWeightsMB <= 0 {
		return false
	}
	capability := strategy.CPUExpertMMapCapability
	if capability == "" {
		// Compatibility for old in-memory strategies. Standard launches always
		// carry the explicit exact-backend capability.
		return !placement.BackendUsesAnonymousCPUExperts(strategy.BackendTag)
	}
	return placement.NormalizeCPUExpertMMapCapability(string(capability)) == placement.CPUExpertMMapFileBacked
}

func mmapPageabilityContradicted(strategy *placement.Strategy, nonReclaimableMB int) (bool, int) {
	if !strategyUsesReclaimableMMap(strategy) || nonReclaimableMB <= 0 {
		return false, 0
	}
	expected := strategy.ReclaimableHostWeightsMB
	if expected <= 0 {
		return false, 0
	}
	// CRAM is future anonymous capacity and the planner's host footprint is the
	// non-reclaimable working-set estimate. Permit allocator noise equal to the
	// larger of 1 GiB or one eighth of the expected mapped expert bytes. A real
	// anonymous-copy loader exceeds both the working-set envelope and half the
	// exact expert footprint (the observed ik case was ~113 GiB vs <1 GiB).
	limit := strategy.PlannedHostFootprintMB + strategy.CRAM + maxInt(1024, expected/8)
	return nonReclaimableMB > limit && nonReclaimableMB > expected/2, limit
}

func validateObservedMMapPageability(cfg *config.Config, model *placement.ModelProfile, be *backendInfo, strategy *placement.Strategy, process *server.Process) error {
	if cfg == nil || model == nil || be == nil || process == nil || !strategyUsesReclaimableMMap(strategy) {
		return nil
	}
	measuredMB, err := process.ScopeNonReclaimableMB()
	if err != nil || measuredMB <= 0 {
		// The audited exact-backend capability remains the admission fact when the
		// host cannot expose cgroup memory.stat (non-Linux or non-systemd).
		return nil
	}
	contradicted, limitMB := mmapPageabilityContradicted(strategy, measuredMB)
	if !contradicted {
		fmt.Fprintf(os.Stderr, "[mmap] live pageability check: %d MiB non-reclaimable for %d MiB mapped CPU experts\n",
			measuredMB, strategy.ReclaimableHostWeightsMB)
		return nil
	}
	evidence := fmt.Sprintf(
		"live cgroup contradiction: %d MiB non-reclaimable exceeds %d MiB envelope with %d MiB CPU experts expected file-backed",
		measuredMB, limitMB, strategy.ReclaimableHostWeightsMB,
	)
	be.CPUExpertMMapCapability = placement.CPUExpertMMapAnonymous
	be.CPUExpertMMapEvidence = evidence
	if persistErr := persistBackendCPUExpertMMapCapability(cfg.CacheDir, model, be, placement.CPUExpertMMapAnonymous, evidence); persistErr != nil {
		fmt.Fprintf(os.Stderr, "[mmap] warning: could not persist pageability contradiction: %v\n", persistErr)
	}
	return fmt.Errorf("backend copied CPU experts into anonymous host memory despite mmap (%s)", evidence)
}

// backendStartOptions builds the memory scope for the backend.
//
// MemoryHigh and MemoryMax were the same number, which leaves the kernel no
// band to work in: the reclaim threshold and the kill threshold arrive
// together. That is correct for resident weights, where the bytes are anonymous
// and reclaiming is not an option -- a hard cap is the whole point.
//
// Under mmap it is wrong, and it is what stops MiniMax-M3 from running here.
// Its CPU-side experts are file-backed, so the plan correctly reports only a
// 458 MiB host footprint -- those pages are reclaimable. But page cache is
// still *charged* to the cgroup, so ~107 GiB of experts under a 114 GiB cap
// walked memory.current straight into memory.max and the OOM killer fired
// (measured: cgroup peak 114558 MiB, oom_kill=1) when the kernel could simply
// have dropped clean pages. DeepSeek-V4 survives the same path only because its
// ~80 GiB of experts happen to leave headroom.
//
// So for an mmap-backed plan the plan's own budget becomes the reclaim
// threshold and the hard ceiling moves up to the whole-host utilisation limit
// the user already configures with --ram-limit-percent. Containment is kept --
// there is still a hard ceiling, and MemorySwapMax=0 still holds -- but the
// kernel is allowed to evict page cache before it kills the process.
func backendStartOptions(req *launchRequest, caps *detect.Capabilities, be *backendInfo, envOverrides []string, serverArgs []string) server.StartOptions {
	budgetMB := backendMemoryMaxMB(req, caps)
	highMB, maxMB := budgetMB, budgetMB
	if budgetMB > 0 && argsLazySparseLookup(be, serverArgs) {
		// Lazily mapped lookup rows are page cache inside this scope: keep a
		// reclaim band below the hard limit from the first byte loaded.
		highMB, maxMB = sparseLookupStartLimits(budgetMB, hostReclaimCeilingMB(req, caps), req.CgroupHeadroomMB)
	} else if budgetMB > 0 && argsMMapBackedExperts(be, serverArgs) {
		if hostCeiling := hostReclaimCeilingMB(req, caps); hostCeiling > budgetMB {
			maxMB = hostCeiling
		}
	}
	opts := server.StartOptions{EnvOverrides: envOverrides, MemoryHighMB: highMB, MemoryMaxMB: maxMB}
	if req != nil {
		opts.Cancel, opts.Background = req.startCancel, req.terminalBusy
	}
	return opts
}

// resizeScopeToMeasuredFootprint re-sizes the running backend scope's hard
// memory ceiling to the measured non-reclaimable footprint plus headroom
// (Fix B). The pre-launch MemoryMax is a plan estimate; after health + canary
// the backend's real anon+shmem+slab is known, so the ceiling is tightened to
// measured+headroom. A runaway consumer (or a wrong plan) then dies inside its
// own per-instance scope, never the shared server or the machine.
//
// The value is clamped to the whole-host ceiling the user configured (the same
// backendMemoryMaxMB the pre-launch scope used), so this can only tighten
// containment, never loosen it past the safety limit. When --ram-budget is set
// the user named an explicit ceiling and the auto re-size is skipped.
func resizeScopeToMeasuredFootprint(req *launchRequest, caps *detect.Capabilities, strategy *placement.Strategy, p *server.Process) {
	if req == nil || caps == nil || p == nil || runtime.GOOS != "linux" {
		return
	}
	if req.CgroupHeadroomMB <= 0 || req.RamBudgetMB > 0 {
		return
	}
	ceiling := backendMemoryMaxMB(req, caps)
	if ceiling <= 0 {
		return
	}
	measured, err := p.ScopeNonReclaimableMB()
	if err != nil || measured <= 0 {
		if err != nil {
			fmt.Fprintf(os.Stderr, "[launch] measured-footprint cgroup re-size skipped: %v\n", err)
		}
		return
	}
	plannedFloor := measuredFootprintPlannedFloor(strategy, measured, ceiling)
	newMax := measuredFootprintCgroupMaxMB(measured, req.CgroupHeadroomMB, plannedFloor, ceiling)
	if placement.StrategyUsesFileBackedSparseLookup(strategy) {
		// The lookup tier's page cache gets its own bounded allowance above the
		// non-reclaimable ceiling instead of being squeezed into the headroom.
		applySparseLookupScope(p, strategy, measured, plannedFloor, newMax, req.CgroupHeadroomMB, ceiling, strategyUsesReclaimableMMap(strategy))
		return
	}
	if strategyUsesReclaimableMMap(strategy) {
		// Never collapse a file-backed plan's hard ceiling to its anonymous
		// working set. memory.max keeps the reclaim band for clean expert pages.
		// memory.high throttles every charged page, mapped experts included, so
		// it must also leave them room: tightening it to the anonymous state
		// alone evicted a 197 GiB expert working set down to 24 GiB and made
		// every token re-read storage (GLM-5.3 live, 2026-10-24).
		// The band is kept below the scope's real memory.max (the reclaim
		// ceiling for an mmap launch), not the lower planned budget: clamping
		// to the budget lowered memory.high 4 GiB below its pre-launch value.
		launchHigh, hardMax := p.MemoryLimitsMB()
		if hardMax <= 0 {
			hardMax = ceiling
		}
		high, cachedMB := mmapExpertReclaimHighMB(newMax, measured, strategy.ReclaimableHostWeightsMB, req.CgroupHeadroomMB, hardMax, launchHigh)
		if err := p.SetMemoryHighMB(high); err != nil {
			fmt.Fprintf(os.Stderr, "[launch] measured-footprint mmap reclaim threshold re-size to %d MiB failed: %v\n", high, err)
			return
		}
		fmt.Fprintf(os.Stderr, "[launch] mmap reclaim threshold re-sized to %d MiB (non-reclaimable ceiling %d MiB from measured %d MiB + headroom, planned floor %d MiB; cache allowance %d of %d MiB mapped experts; hard limit %d MiB preserved)\n",
			high, newMax, measured, plannedFloor, cachedMB, strategy.ReclaimableHostWeightsMB, hardMax)
		if cachedMB < strategy.ReclaimableHostWeightsMB {
			fmt.Fprintf(os.Stderr, "[launch] warning: %d MiB of mapped experts exceed the cache allowance and may require storage reads\n",
				strategy.ReclaimableHostWeightsMB-cachedMB)
		}
		return
	}
	if err := p.SetMemoryMaxMB(newMax); err != nil {
		fmt.Fprintf(os.Stderr, "[launch] measured-footprint cgroup re-size to %d MiB failed: %v\n", newMax, err)
		return
	}
	fmt.Fprintf(os.Stderr, "[launch] memory scope re-sized to %d MiB (measured %d MiB + headroom, planned floor %d MiB, ceiling %d MiB)\n",
		newMax, measured, plannedFloor, ceiling)
}

// measuredFootprintPlannedFloor is the plan's host-footprint floor the
// measured-footprint resize preserves (Fix B). The canary has not populated the
// prompt cache yet, so the ceiling must keep room for the plan's priced host
// footprint plus the CRAM capacity it left available for later conversations.
//
// When the plan derived no host footprint (PlannedHostFootprintMB == 0 -- the
// fully-resident placements priced no host cost until the dense builders started
// deriving one; DenseCPUOffload / CPUOnly still do not), the floor must NOT
// collapse to bare CRAM: sizing the scope to the prompt-cache budget clamps the
// cgroup DOWN below the backend's real resident footprint and the server OOMs
// against its own scope on a long prompt (the Qwen3.8 27B crash: Fix-B wrote
// ~11 GB = CRAM as the ceiling, then the server was killed at 10.9 GB on a
// 36k-token prompt). The whole-host ceiling is the only honest fallback -- the
// resize then only ever tightens to measured+headroom, never below the
// pre-launch plan ceiling, and the ceiling clamp keeps the user's safety limit
// absolute. When the plan under-counts the measured backend (CRAM not yet
// filled, checkpoint reserve below reality), measured+future cache capacity is
// the honest floor, not the stale plan estimate. The scope adds growth headroom
// beside that floor and keeps the original host ceiling absolute.
func measuredFootprintPlannedFloor(strategy *placement.Strategy, measuredMB, ceilingMB int) int {
	if strategy == nil {
		return 0
	}
	if strategy.PlannedHostFootprintMB <= 0 {
		// No plan-derived host cost: bare CRAM is not a plan floor. Preserve the
		// pre-launch whole-host ceiling so Fix-B only ever raises/keeps it for
		// this plan -- never clamps the scope below the plan ceiling.
		return ceilingMB
	}
	// The canary's measured bytes are not proof that the prompt cache is full.
	// If the backend exceeds the estimated base, retain the future cache budget
	// beside that larger base. Dropping CRAM here left only generic headroom
	// for a cache that can be much larger than that headroom (#117).
	return max(strategy.PlannedHostFootprintMB, measuredMB) + max(0, strategy.CRAM)
}

// measuredFootprintCgroupMaxMB is the pure sizing rule for the measured-footprint
// cgroup: the larger of measured non-reclaimable footprint and the plan's future
// capacity requirement, plus headroom, clamped to the whole-host ceiling.
// The plan floor matters because the first canary has not filled CRAM yet.
func measuredFootprintCgroupMaxMB(measuredMB, headroomMB, plannedFloorMB, ceilingMB int) int {
	if measuredMB <= 0 || headroomMB <= 0 {
		return 0
	}
	// Headroom remains available after the planned cache fills, rather than
	// being consumed by it. The original resource ceiling remains absolute.
	newMax := max(measuredMB, plannedFloorMB) + headroomMB
	if newMax > ceilingMB {
		return ceilingMB
	}
	return newMax
}

// mmapExpertReclaimHighMB is memory.high for a running file-backed expert plan:
// the non-reclaimable ceiling (planned floor included, for safety) plus room for
// the mapped experts' page cache, kept a headroom band below the scope's real
// hard limit (memory.max) so clean pages are reclaimed before the kill
// threshold. It never drops below the non-reclaimable ceiling or the
// pre-launch memory.high, and never exceeds memory.max; zero limits are
// unknown. cachedMB is how much of the mapped experts fits under it beside the
// measured non-reclaimable state, not beside the planned floor.
func mmapExpertReclaimHighMB(nonReclaimableCeilMB, measuredMB, mappedExpertMB, headroomMB, hardMaxMB, launchHighMB int) (highMB, cachedMB int) {
	if nonReclaimableCeilMB <= 0 {
		return 0, 0
	}
	if mappedExpertMB < 0 {
		mappedExpertMB = 0
	}
	if headroomMB < 0 {
		headroomMB = 0
	}
	highMB = nonReclaimableCeilMB + mappedExpertMB
	if limit := hardMaxMB - headroomMB; hardMaxMB > 0 && highMB > limit {
		highMB = limit
	}
	highMB = max(highMB, nonReclaimableCeilMB, launchHighMB)
	if hardMaxMB > 0 && highMB > hardMaxMB {
		highMB = hardMaxMB
	}
	used := measuredMB
	if used <= 0 {
		used = nonReclaimableCeilMB
	}
	return highMB, min(mappedExpertMB, max(0, highMB-used))
}

// hostReclaimCeilingMB is the hard ceiling an mmap-backed plan may reach before
// the OOM killer is the right answer.
//
// --ram-limit-percent expresses a whole-host *utilisation* target. For
// reclaimable page cache that is a pressure threshold, not a death sentence: it
// belongs on MemoryHigh, where it makes the kernel drop clean pages. The hard
// ceiling is then the RAM that was actually free, which is the physical bound
// the plan could reach in any case. Containment is preserved -- a runaway
// anonymous allocation still meets a real limit, and MemorySwapMax=0 still
// holds, so nothing spills to disk.
//
// An explicit --ram-budget is a ceiling the user named, so it is left alone;
// only the derived percent target is reinterpreted as reclaim pressure.
func hostReclaimCeilingMB(req *launchRequest, caps *detect.Capabilities) int {
	if req == nil || caps == nil || runtime.GOOS != "linux" {
		return 0
	}
	if req.RamBudgetMB > 0 || req.RAMLimitPercent <= 0 {
		return 0
	}
	ceiling := caps.RAM.FreeMB
	if req.RAMHeadroomMB > 0 {
		ceiling -= req.RAMHeadroomMB
	}
	if ceiling <= 0 {
		return 0
	}
	return ceiling
}

func startLaunchProcess(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities, serverArgs []string, limit loadLimit) (*server.Process, error) {
	ensureAMDComputeProfile(req, os.Stderr) // planned and admitted: the first production start
	timeout, startOpts := limit.startOptions(backendStartOptions(req, caps, be, hostExpertPinningEnv(be, serverArgs), serverArgs))
	startOpts.LazyRanges = lazyLoadRanges(be, serverArgs, model)
	if req.ClaudeCode {
		// In Claude Code mode ggrun hands the terminal to the `claude` client, so
		// the backend's ongoing per-request logs must go to a file instead of
		// bleeding into Claude Code's UI.
		scope := claudeLaunchLogScope(req, model, be, serverArgs)
		logPath := claudeServerLogPath(cfg, req.Port, scope)
		// Append, never truncate. The scope is a hash of the launch shape, not of
		// one invocation, so every launch and every retry that lands on the same
		// shape shares this path — and os.Create erased the previous attempt at
		// the moment the next one started, losing the history, as the
		// 2026-08-02 23:11 relaunch showed.
		if lf, ferr := openPrivateLog(logPath); ferr == nil {
			rotateGgrunLogs(filepath.Dir(logPath), logRetainPerKind)
			_, _ = fmt.Fprintf(lf, "[ggrun] launch-scope: %s\n", scope)
			// The scope is a hash, so a mismatch between two runs is invisible
			// from the filenames alone -- diagnosing one cost an afternoon.
			// Write the parts it is made of.
			_, _ = fmt.Fprintf(lf, "[ggrun] launch-identity: workload=%s backend=%s shape=%s\n",
				requestWorkloadProfile(req, model), evidenceBackendCacheTag(be), recoveryLaunchIdentity(serverArgs))
			_, _ = fmt.Fprintf(lf, "[ggrun] launch: %s\n", formatCommand(serverArgs))
			if !req.terminalBusy {
				fmt.Printf("[claude-code] backend logs -> %s\n", logPath)
			}
			return server.StartWithTimeoutToOptions(serverArgs, req.Port, timeout, lf, lf, startOpts)
		}
		if req.terminalBusy {
			return server.StartWithTimeoutToOptions(serverArgs, req.Port, timeout, io.Discard, io.Discard, startOpts)
		}
	}
	return server.StartWithTimeoutToOptions(serverArgs, req.Port, timeout, os.Stdout, os.Stderr, startOpts)
}

// formatMessageDelimiters renders the role markers for the launch line so a
// template whose markers were misread is visible immediately rather than as an
// unexplained absence of prefix reuse.
func formatMessageDelimiters(delims []claudeauto.MessageDelimiter) string {
	parts := make([]string, 0, len(delims))
	for _, d := range delims {
		parts = append(parts, d.Role+"="+d.Delimiter)
	}
	return strings.Join(parts, " ")
}

// promptsForUpdates keeps the check off commands that must stay silent or fast:
// machine-readable output, the updater itself, and trivial queries.
func promptsForUpdates(args []string) bool {
	if len(args) == 0 {
		return false
	}
	switch args[0] {
	case "help", "--help", "-h", "version", "--version", "-v",
		"update", "--update", "self-update", "dry-run", "detect":
		return false
	}
	for _, a := range args {
		if a == "--emit-server-argv-json" || a == "--json" || a == "--dry-run" {
			return false
		}
	}
	return true
}

// printVRAMLedger shows how each GPU's expert budget was spent. Stranded space
// below one expert layer is structural -- a layer is indivisible -- but more
// than that means something reserved it, and every such question so far has
// been answered by reconstructing this arithmetic from the -ot string and
// nvidia-smi after the fact.
func printVRAMLedger(strategy *placement.Strategy) { printVRAMLedgerFor(strategy, nil) }

// printVRAMLedgerFor is printVRAMLedger with the backend's device names
// (planDeviceLabeler); nil keeps CUDA<index>.
func printVRAMLedgerFor(strategy *placement.Strategy, device func(int) string) {
	if strategy == nil || len(strategy.VRAMLedger) == 0 {
		return
	}
	if device == nil {
		device = cudaDeviceLabel
	}
	for _, e := range strategy.VRAMLedger {
		role := "split-owner"
		if e.ExpertOnly {
			role = "expert-only"
		}
		fmt.Printf("[launch] %s %-11s free %6d - fixed %6d = room %6d MiB -> %2d expert layers, %5d MiB stranded\n",
			device(e.GPU), role, e.FreeMB, e.FixedMB, e.RoomMB, e.ExpertLayers, e.StrandedMB)
	}
}

// printLearnedReserves shows every stored overhead the plan charged, with its
// date and source (print only; review P-14).
func printLearnedReserves(label, cacheDir string, caps *detect.Capabilities) {
	if caps == nil {
		return
	}
	for _, line := range placement.LearnedReserveLines(label, placement.LearnedReserves(cacheDir, caps.GPUs)) {
		fmt.Println(line)
	}
}

func printOptimizationSummary(label string, strategy *placement.Strategy, detailed bool) {
	printOptimizationSummaryFor(label, strategy, detailed, nil)
}

// printOptimizationSummaryFor prints with the backend's device names
// (planDeviceLabeler); nil keeps CUDA<index>.
func printOptimizationSummaryFor(label string, strategy *placement.Strategy, detailed bool, device func(int) string) {
	for _, line := range optimizationSummaryLinesFor(label, strategy, detailed, device) {
		fmt.Println(line)
	}
}

func optimizationSummaryLines(label string, strategy *placement.Strategy, detailed bool) []string {
	return optimizationSummaryLinesFor(label, strategy, detailed, nil)
}

func optimizationSummaryLinesFor(label string, strategy *placement.Strategy, detailed bool, device func(int) string) []string {
	if device == nil {
		device = cudaDeviceLabel
	}
	if strategy == nil || strategy.Residency == "" || strategy.ResourceLedger == nil {
		return nil
	}
	if label == "" {
		label = "optimize"
	}
	ledger := strategy.ResourceLedger
	evidence := ledger.Evidence
	if evidence == "" {
		evidence = "estimate"
	}
	slots := max(1, strategy.Parallel)
	kv := strategy.KVPlacement
	if strategy.KVType != "" {
		if kv == "" {
			kv = strategy.KVType
		} else {
			kv += "/" + strategy.KVType
		}
	}
	if kv == "" {
		kv = "unspecified"
	}
	lines := []string{fmt.Sprintf("[%s] %s, ctx %d total / %d per agent, kv %s, batch %d/%d, parallel %d, bottleneck %s (%s)",
		label, strategy.Residency, strategy.ContextSize, strategy.ContextSize/slots, kv,
		strategy.BatchSize, strategy.UBatchSize, slots, strategy.OptimizationBottleneck, evidence)}
	if boundary := strategy.OptimizationBoundary; boundary != nil {
		// "Feasible" is a fully priced fit; a candidate whose known parts fit
		// but whose compute buffers are unmeasured is not infeasible, it needs
		// memory admission (the launch's oracle decides).
		lines = append(lines, fmt.Sprintf("[%s] calculated %d candidates (%d feasible, %d need memory admission, %d exact): batch %d..%d, ubatch %d..%d, parallel %d..%d, %d topology shape(s)",
			label, boundary.CandidateCount, boundary.FeasibleCount, boundary.UnmeasuredCount, boundary.ExactCount,
			boundary.MinBatch, boundary.MaxBatch, boundary.MinUBatch, boundary.MaxUBatch,
			boundary.MinParallel, boundary.MaxParallel, len(boundary.Topologies)))
	}
	if !detailed {
		return lines
	}
	for _, row := range ledger.Devices {
		lines = append(lines, fmt.Sprintf("[%s] %s %-11s free %6d - model %6d - KV %5d - graph/runtime %5d = slack %6d MiB [%s]",
			label, device(row.GPU), row.Role, row.FreeMB, row.ModelMB, row.ContextMB,
			row.GraphMB+row.RuntimeMB, row.SlackMB, row.Evidence))
	}
	// Only weights an exact file-backed loader maps are reclaimable; resident
	// (--no-mmap) or anonymous experts are part of the required bytes.
	reclaimable := 0
	if strategyUsesReclaimableMMap(strategy) {
		reclaimable = ledger.Host.Reclaimable
	}
	lines = append(lines, fmt.Sprintf("[%s] host free %d - required %d = slack %d MiB (reclaimable weights %d MiB) [%s]",
		label, ledger.Host.FreeMB, ledger.Host.RequiredMB, ledger.Host.SlackMB,
		reclaimable, ledger.Host.Evidence))
	if strategy != nil && strategy.SparseLookupMB > 0 {
		switch strategy.SparseLookupPolicy {
		case placement.SparseLookupPaged:
			lines = append(lines, fmt.Sprintf("[%s] lookup tables %d MiB paged (file-backed, lazy rows), outside the host and GPU ledgers; their RAM cache is bounded page cache [%s]",
				label, strategy.SparseLookupMB, strategy.SparseLookupEvidence))
		case placement.SparseLookupResident:
			lines = append(lines, fmt.Sprintf("[%s] lookup tables %d MiB resident (file-backed, lazy rows), charged to the host ledger [%s]",
				label, strategy.SparseLookupMB, strategy.SparseLookupEvidence))
		default:
			lines = append(lines, fmt.Sprintf("[%s] lookup tables %d MiB loaded with their layers, charged per layer [%s]",
				label, strategy.SparseLookupMB, strategy.SparseLookupEvidence))
		}
	}
	return lines
}

// serverProcessPID is the backend's PID, or 0 when it is not running.
func serverProcessPID(p *server.Process) int {
	if p == nil || p.Cmd == nil || p.Cmd.Process == nil {
		return 0
	}
	return p.Cmd.Process.Pid
}

const (
	failedLaunchRAMReleaseToleranceMB = 1024
	failedLaunchGPUReleaseToleranceMB = 64
	// failedStartReleaseWait bounds the wait for a failed start's memory before
	// a recovery attempt loads again.
	failedStartReleaseWait = 60 * time.Second
)

// stopFailedLaunchBeforeAdvisor is the boundary between a failed main-model
// start and the optional support model. StartWithTimeoutToOptions performs its
// own best-effort teardown, but its caller must not assume that succeeded: a
// stubborn loader could otherwise overlap a 100+ GiB allocation with the
// helper. Re-stop the process, require it to be gone, and wait for RAM/VRAM to
// settle back to the hardware snapshot taken before companion/main startup.
func stopFailedLaunchBeforeAdvisor(process *server.Process, baseline *detect.Capabilities, timeout time.Duration) error {
	var stopErr error
	if process != nil {
		stopErr = process.Stop()
	}
	if timeout <= 0 {
		timeout = 30 * time.Second
	}
	deadline := time.Now().Add(timeout)
	for {
		processGone := process == nil || !process.IsRunning()
		if processGone && launchResourcesAtBaseline(baseline) {
			if stopErr != nil {
				return fmt.Errorf("failed main-model teardown returned an error despite released resources: %w", stopErr)
			}
			return nil
		}
		if time.Now().After(deadline) {
			return fmt.Errorf("failed main-model process/resources did not return to baseline within %s; refusing to start support expert", timeout)
		}
		time.Sleep(250 * time.Millisecond)
	}
}

// isAMDCard reports a selected AMD card (vendorDeviceGPU). nvidia-smi knows
// nothing about it, and one that hangs costs its whole timeout per question.
func isAMDCard(gpu detect.GPU) bool { return gpu.Driver == "amdgpu" }

func launchResourcesAtBaseline(baseline *detect.Capabilities) bool {
	if baseline == nil {
		return true
	}
	currentGPU := make(map[int]int, len(baseline.GPUs))
	for _, gpu := range baseline.GPUs {
		currentGPU[gpu.Index] = gpuUsedMB(gpu)
	}
	return releaseReadingsAtBaseline(baseline, currentAvailableRAMMB(), currentGPU)
}

// captureLaunchResourceBaseline snapshots the host after companions are live
// but before the main backend starts. Calibration/promotion transitions compare
// against this point, not the earlier hardware discovery snapshot; otherwise a
// legitimate worker looked like leaked VRAM, while a just-stopped main process
// could still be occupying memory when the next preflight sampled the cards.
// It holds the launch's own cards only (ownCards).
func captureLaunchResourceBaseline(req *launchRequest, caps *detect.Capabilities) *detect.Capabilities {
	if caps = ownCards(req, caps); caps == nil {
		return nil
	}
	baseline := *caps
	baseline.GPUs = append([]detect.GPU(nil), caps.GPUs...)
	baseline.RAM.FreeMB = currentAvailableRAMMB()
	for i := range baseline.GPUs {
		baseline.GPUs[i].VRAMUsedMB = gpuUsedMB(baseline.GPUs[i])
	}
	return &baseline
}

func releaseReadingsAtBaseline(baseline *detect.Capabilities, availableRAMMB int, gpuUsedMB map[int]int) bool {
	if baseline == nil {
		return true
	}
	if baseline.RAM.FreeMB > 0 && availableRAMMB > 0 &&
		availableRAMMB < baseline.RAM.FreeMB-failedLaunchRAMReleaseToleranceMB {
		return false
	}
	for _, gpu := range baseline.GPUs {
		if used := gpuUsedMB[gpu.Index]; used > gpu.VRAMUsedMB+failedLaunchGPUReleaseToleranceMB {
			return false
		}
	}
	return true
}

func currentAvailableRAMMB() int {
	data, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return 0
	}
	for _, line := range strings.Split(string(data), "\n") {
		if !strings.HasPrefix(line, "MemAvailable:") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 2 {
			return 0
		}
		kb, err := strconv.Atoi(fields[1])
		if err != nil {
			return 0
		}
		return kb / 1024
	}
	return 0
}

func claudeServerLogPath(cfg *config.Config, port int, scope string) string {
	logDir := ""
	if cfg != nil {
		logDir = cfg.LogDir
	}
	if logDir == "" {
		logDir = os.TempDir()
	}
	return filepath.Join(logDir, fmt.Sprintf("ggrun-claude-server-v2-%d-%s.log", port, scope))
}

func claudeOOMMarkerPath(cfg *config.Config, req *launchRequest, model *placement.ModelProfile, be *backendInfo, serverArgs []string) string {
	if req == nil {
		return ""
	}
	scope := claudeLaunchLogScope(req, model, be, serverArgs)
	return claudeServerLogPath(cfg, req.Port, scope) + ".oom-recorded"
}

func recordMeasuredLaunchProbes(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, strategy *placement.Strategy, be *backendInfo, caps *detect.Capabilities, serverLog string, baselineVRAMByGPU map[int]int, serverPID int) map[int]int {
	if cfg == nil || model == nil || strategy == nil || be == nil || serverLog == "" {
		return nil
	}
	cacheBackendTag := scopedProbeBackendTagForStrategy(req, model, be, strategy)
	var gpus []detect.GPU
	if caps != nil {
		gpus = caps.GPUs
	}
	if hasExternalSpecCompanion(strategy) {
		return nil
	}
	var oracleTotals map[int]int
	if req != nil {
		oracleTotals = req.admittedOracleTotals
	}
	if !model.IsMoE && len(gpus) > 0 && len(oracleTotals) > 0 {
		placement.RunPostLaunchProbe(cfg.CacheDir, gpus, serverLog, serverPID, nil, oracleTotals, true)
	}
	if model.IsMoE && len(gpus) > 0 && postLaunchSystemProbesApply(be, caps) {
		// Build the per-GPU companion VRAM map so the system probe can net it
		// out of the breakdown table's unaccounted column. Without this the
		// reviewer/worker seated on a card shows up as permanent CUDA overhead
		// and latches there (the 2916 MiB bug).
		companionVRAMByGPU := companionVRAMByVisibleGPU(req, cfg.CacheDir, strategy)
		placement.RunPostLaunchProbe(cfg.CacheDir, gpus, serverLog, serverPID, companionVRAMByGPU, oracleTotals, false)
		placement.RunPostLaunchModelProbeVRAMDelta(cfg.CacheDir, model, strategy, cacheBackendTag, gpus, baselineVRAMByGPU)
	}
	// Learn the reserve from a launch that worked, not only from ones that
	// failed. Both other growth recorders are OOM paths, so without this the
	// reserve only ever rises and a cold key keeps borrowing another model's
	// failure.
	placement.RecordPostLaunchRuntimeGraphGrowth(cfg.CacheDir, model, strategy, cacheBackendTag, gpus, baselineVRAMByGPU, serverLog, oracleTotals)
	computeByGPU, probeWritten := recordLaunchModelProbe(req, cfg.CacheDir, model, strategy, be, cacheBackendTag, gpus, serverLog)
	placement.RecordPostLaunchContextAllocation(cfg.CacheDir, model, strategy, cacheBackendTag, gpus, serverLog)
	placement.RunPostLaunchKVProbe(cfg.CacheDir, model, strategy.ContextSize, strategy.KVType, serverLog, strategy.Parallel)
	if !probeWritten {
		return nil
	}
	return computeByGPU
}

// recordLaunchModelProbe records the compute buffers and KV a healthy
// launch's log shows under the launch's probe key, and returns the compute
// buffers by GPU. A CUDA-family log is read as before. A non-CUDA dialect's
// rows ("Vulkan1") are recorded only through launchRowViews, which maps them to
// the launch's cards; without that proof they are skipped, as before.
func recordLaunchModelProbe(req *launchRequest, cacheDir string, model *placement.ModelProfile, strategy *placement.Strategy, be *backendInfo, tag string, gpus []detect.GPU, serverLog string) (map[int]int, bool) {
	prefix, views, ok := launchRowViews(req, be, serverLog)
	if !ok {
		return placement.ParseComputeBuffersByGPU(serverLog), placement.RunPostLaunchModelProbe(cacheDir, model, strategy.ContextSize, strategy.UBatchSize, strategy.KVQuality, strategy.KVPlacement, tag, gpus, strategy.Parallel, serverLog, placement.NonOwnerComputeGPUs(strategy, gpus))
	}
	computeByGPU := map[int]int{}
	for ordinal, mb := range placement.ParseComputeBuffersByDevice(serverLog, prefix) {
		if view, mapped := views[ordinal]; mapped {
			computeByGPU[view] = mb
		}
	}
	return computeByGPU, placement.RunPostLaunchModelProbeMapped(cacheDir, model, strategy.ContextSize, strategy.UBatchSize, strategy.KVQuality, strategy.KVPlacement, tag, gpus, strategy.Parallel, serverLog, computeByGPU, placement.NonOwnerComputeGPUs(strategy, gpus))
}

// recordLiveCheckpointEvidence consumes the first real checkpoint allocation
// produced by the functional canary. Startup probes stop at health and cannot
// see this host-RAM state, while waiting until the next launch is too late: the
// caller is about to tighten this process's cgroup memory.max. Persist the exact
// observation for future planning and raise this live strategy's host floor
// before that resize happens.
func recordLiveCheckpointEvidence(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, strategy *placement.Strategy, be *backendInfo, caps *detect.Capabilities, serverLog string) bool {
	if cfg == nil || model == nil || strategy == nil || be == nil || caps == nil || serverLog == "" {
		return false
	}
	obs := placement.ObservePromptCache(serverLog)
	if obs.LargestCheckpointMB <= 0 {
		return false
	}
	tag := scopedProbeBackendTagForStrategy(req, model, be, strategy)
	if err := placement.RecordPromptCacheObservation(cfg.CacheDir, model, strategy.ContextSize, strategy.UBatchSize,
		strategy.KVQuality, strategy.KVPlacement, tag, caps.GPUs, strategy.Parallel, obs); err != nil {
		fmt.Fprintf(os.Stderr, "[launch] checkpoint measurement cache write failed (launch remains conservatively bounded): %v\n", err)
	}
	beforeMB, afterMB, changed := placement.ApplyMeasuredCheckpointObservation(model, strategy, obs)
	if changed {
		fmt.Fprintf(os.Stderr, "[launch] measured %.3f MiB per context checkpoint; raised the active host reserve from %d to %d MiB before cgroup re-size\n",
			obs.LargestCheckpointMB, beforeMB, afterMB)
	}
	return changed
}

func startLaunchWithCUDAOOMRecovery(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, strategy *placement.Strategy, be *backendInfo, caps *detect.Capabilities, serverArgs []string, timeout time.Duration) (*server.Process, *placement.Strategy, []string, error) {
	return startLaunchWithCUDAOOMRecoveryState(req, cfg, model, strategy, be, caps, serverArgs, timeout, newLaunchMemoryRecovery())
}

// startLaunchWithCUDAOOMRecoveryState is the sole production start boundary.
// The caller owns memoryRecovery for the complete launch lifecycle so initial
// load, measured promotion, calibration, restoration, and runtime recovery can
// never forget an argv that an earlier phase disproved.
//
// Experts in RAM are the card planner's own idea, so no launch ends over such a
// plan, whatever went wrong with it, if another plan can help: the next start,
// with its own retries, is afterHostExperts'.
func startLaunchWithCUDAOOMRecoveryState(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, strategy *placement.Strategy, be *backendInfo, caps *detect.Capabilities, serverArgs []string, timeout time.Duration, memoryRecovery *launchMemoryRecovery) (*server.Process, *placement.Strategy, []string, error) {
	if memoryRecovery == nil {
		memoryRecovery = newLaunchMemoryRecovery()
	}
	for {
		p, last, lastArgs, err := startWithContextFallback(req, cfg, model, strategy, be, caps, serverArgs, timeout, memoryRecovery)
		if err == nil || !hostExpertCardPlan(last) || noOtherPlanHelps(err) {
			return p, last, lastArgs, err
		}
		why, _, _ := strings.Cut(err.Error(), "\n")
		fmt.Fprintf(os.Stderr, "[launch] the plan with experts in RAM cannot go on: %s\n", why)
		if p != nil { // never load the next plan over memory this one still holds
			loadBaseline := memoryRecovery.loadBaseline
			if releaseErr := stopFailedLaunchBeforeAdvisor(p, loadBaseline, failedStartReleaseWait); releaseErr != nil {
				return p, last, lastArgs, fmt.Errorf("%w (after: %v)", releaseErr, err)
			}
		}
		next, nextArgs, planErr := afterHostExperts(req, cfg, model, be, caps, lastArgs, memoryRecovery)
		if planErr != nil {
			return p, last, lastArgs, fmt.Errorf("%w; general planner: %v", err, planErr)
		}
		if memoryRecovery.dryRun == nil {
			fmt.Println(replannedPlacementLine(nextArgs))
			fmt.Printf("[launch] %s\n", displayCommand(nextArgs))
		}
		strategy, serverArgs = next, nextArgs
	}
}

// startLaunchExactAdmission starts one optimizer challenger as the exact argv
// that candidate computed. A memory miss records the rejection and returns; it
// does not walk the fit recovery ladder (more CPU experts, derated ubatch, or
// a different checkpoint step). The caller restores the measured baseline.
func startLaunchExactAdmission(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, strategy *placement.Strategy, be *backendInfo, caps *detect.Capabilities, serverArgs []string, timeout time.Duration, memoryRecovery *launchMemoryRecovery) (*server.Process, *placement.Strategy, []string, error) {
	return startLaunchWithCUDAOOMRecoveryStateMode(req, cfg, model, strategy, be, caps, serverArgs, timeout, memoryRecovery, false, true)
}

// exactAdmissionClass names one rewrite the fit recovery ladder is allowed to
// perform, and that an optimizer challenger must refuse instead.
type exactAdmissionClass string

const (
	exactAdmissionSpec      exactAdmissionClass = "speculation"
	exactAdmissionCompat    exactAdmissionClass = "compatibility"
	exactAdmissionCompanion exactAdmissionClass = "companion"
	exactAdmissionMemory    exactAdmissionClass = "memory"
	exactAdmissionMMap      exactAdmissionClass = "mmap"
	exactAdmissionCUDAOOM   exactAdmissionClass = "cuda-oom"
)

// exactAdmissionFailure distinguishes a deterministic refusal to run the
// candidate's exact argv from an ordinary start error such as a health timeout,
// interrupted load, or transient backend failure. Only this typed class may be
// persisted as negative automatic-calibration evidence.
type exactAdmissionFailure struct {
	class   exactAdmissionClass
	message string
	cause   error
	// loadedWeights records that the admission which produced this refusal
	// started a weight-reading process, e.g. a contained allocation probe.
	loadedWeights bool
}

func (e *exactAdmissionFailure) Error() string {
	if e == nil {
		return ""
	}
	if e.cause != nil {
		return e.message + ": " + e.cause.Error()
	}
	return e.message
}

func (e *exactAdmissionFailure) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.cause
}

func isStableExactAdmissionFailure(err error) bool {
	var failure *exactAdmissionFailure
	return errors.As(err, &failure)
}

// argvTimeAdmissionClasses are the refusals decided before any process starts.
// Each is returned from a site above startLaunchProcess: admission recomputes
// the plan, sees the exact argv cannot be honored, and declines without reading
// a weight.
//
// Deny by default. A class absent here is expensive, so adding a failure class
// cannot silently make a real model load look free — the mmap class is exactly
// that trap: it is typed, but it is returned after startLaunchProcess succeeds
// and validateObservedMMapPageability fails, with the process then stopped.
// TestEveryAdmissionClassIsClassified fails when a new class appears.
var argvTimeAdmissionClasses = map[exactAdmissionClass]bool{
	exactAdmissionSpec:      true,
	exactAdmissionCompat:    true,
	exactAdmissionCompanion: true,
	exactAdmissionMemory:    true,
}

// exactAdmissionLoadedWeights reports whether this failure could have happened
// only after the backend began reading model weights.
//
// Callers use it to separate cheap rejections from expensive ones. An untyped
// error is an ordinary start failure (health timeout, interrupted load,
// transient backend fault) and counts as expensive, because by then a load was
// usually under way.
func exactAdmissionLoadedWeights(err error) bool {
	var failure *exactAdmissionFailure
	if !errors.As(err, &failure) || failure == nil {
		return true
	}
	if failure.loadedWeights {
		return true
	}
	return !argvTimeAdmissionClasses[failure.class]
}

func exactAdmissionError(class exactAdmissionClass, detail string, cause error) error {
	message := ""
	switch class {
	case exactAdmissionSpec:
		message = "exact candidate requires a speculation re-plan; refusing to change its argv"
	case exactAdmissionCompat:
		message = fmt.Sprintf("exact candidate requires backend compatibility adjustment (%s); refusing to change its argv", detail)
	case exactAdmissionCompanion:
		message = "exact candidate's speculative companion was rejected; refusing a target-only argv rewrite"
	case exactAdmissionMemory:
		message = fmt.Sprintf("exact candidate failed memory admission%s; refusing recovery ladder", detail)
	case exactAdmissionMMap:
		message = "exact candidate contradicted mmap pageability; refusing a resident argv rewrite"
	case exactAdmissionCUDAOOM:
		message = fmt.Sprintf("exact candidate CUDA OOM%s; refusing recovery ladder", detail)
	default:
		message = fmt.Sprintf("exact candidate required an argv rewrite (%s); refusing recovery ladder", class)
	}
	return &exactAdmissionFailure{class: class, message: message, cause: cause}
}

// validateExactAdmissionArgv is the backstop for every challenger admission
// path. Individual rewrite sites fail with a specific reason; this invariant
// catches both future sites and an accidental in-place slice mutation before a
// changed process can start under the original candidate's evidence.
func validateExactAdmissionArgv(exact bool, expected string, actual []string) error {
	if !exact {
		return nil
	}
	got := formatCommand(actual)
	if got != expected {
		return fmt.Errorf("exact candidate argv changed during admission; expected %s, got %s", expected, got)
	}
	return nil
}

// restoreLaunchWithCUDAOOMRecoveryState re-enters the start boundary to bring
// back a placement the OUTER launcher has unconditionally committed to (the
// failed-promotion fallback in cmdLaunch and the calibration default/winner
// restarts). The isRejected gate exists to keep the memory-recovery loop from
// resurrecting an argv it disproved; a deliberate restore carries an explicit
// Strategy argument whose loading the caller falls back to no matter what, so
// re-gating it would only convert a working fallback into "die with no server".
// Recovery rejections remain recorded and enforced everywhere the argv is chosen
// by recovery/recompute.
func restoreLaunchWithCUDAOOMRecoveryState(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, strategy *placement.Strategy, be *backendInfo, caps *detect.Capabilities, serverArgs []string, timeout time.Duration, memoryRecovery *launchMemoryRecovery) (*server.Process, *placement.Strategy, []string, error) {
	return startLaunchWithCUDAOOMRecoveryStateMode(req, cfg, model, strategy, be, caps, serverArgs, timeout, memoryRecovery, true, false)
}

type tunedBatchConstraint struct {
	enabled          bool
	batch            int
	ubatch           int
	performanceTuned bool
}

func tunedBatchConstraintFor(strategy *placement.Strategy) tunedBatchConstraint {
	if strategy == nil || !strategy.BatchTuned || strategy.BatchSize <= 0 || strategy.UBatchSize <= 0 {
		return tunedBatchConstraint{}
	}
	return tunedBatchConstraint{
		enabled:          true,
		batch:            strategy.BatchSize,
		ubatch:           strategy.UBatchSize,
		performanceTuned: strategy.PerformanceTuned,
	}
}

func (constraint tunedBatchConstraint) apply(opts *placement.Options) {
	if !constraint.enabled || opts == nil {
		return
	}
	opts.BatchSize = constraint.batch
	opts.UBatchSize = constraint.ubatch
	opts.BatchSizeExplicit = true
	opts.UBatchSizeExplicit = true
	opts.RuntimePolicy = nil
}

func (constraint tunedBatchConstraint) retain(strategy *placement.Strategy) *placement.Strategy {
	if strategy != nil && constraint.enabled && strategy.BatchSize == constraint.batch && strategy.UBatchSize == constraint.ubatch {
		strategy.BatchTuned = true
		strategy.PerformanceTuned = constraint.performanceTuned
	}
	return strategy
}

// backendMeasuredRecomputeWorthVerifying keeps exact allocator evidence tied
// to the argv that produced it. A newly denser MoE placement is worth another
// contained admission pass; lateral split churn at the same expert residency
// is not. In the latter case the already-proven placement is both safer and no
// less substantiated as a performance choice. Planned/no-allocation evidence
// still has to converge through the ordinary recompute loop.
func backendMeasuredRecomputeWorthVerifying(level memoryEvidenceLevel, current, next *placement.Strategy) bool {
	if level != memoryEvidenceAllocated || current == nil || next == nil {
		return true
	}
	if current.Type == placement.MoEOffload && next.Type == placement.MoEOffload {
		return shouldPromoteMoEPlacement(current, next)
	}
	return true
}

func startLaunchWithCUDAOOMRecoveryStateMode(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, strategy *placement.Strategy, be *backendInfo, caps *detect.Capabilities, serverArgs []string, timeout time.Duration, memoryRecovery *launchMemoryRecovery, restoreExempt bool, exactAdmission bool) (launchProcess *server.Process, launchStrategy *placement.Strategy, launchArgs []string, launchErr error) {
	const maxRetries = 2
	// Extra rounds granted only while the measured deficit keeps shrinking.
	const maxConvergingReplans = 6
	convergingReplans := 0
	lastPreflightDeficitMB := 0
	// admittedArgv is the last argv an exact (allocated) preflight passed.
	admittedArgv := ""
	retries := 0
	preflightReplans := 0
	oomPenalty := map[int]int{}
	if memoryRecovery == nil {
		memoryRecovery = newLaunchMemoryRecovery()
	}
	// timeout is this admission's whole window. Contained probes, the
	// production start and every retry draw from it, each process additionally
	// capped at the model's own startup ceiling, so no nested step can reset it.
	phase, maxLoads := "start", maxStartAdmissionLoads
	if exactAdmission {
		phase, maxLoads = "challenger", maxBoundedAdmissionLoads
	} else if restoreExempt {
		phase, maxLoads = "restore", maxBoundedAdmissionLoads
	}
	cacheDir := ""
	if cfg != nil {
		cacheDir = cfg.CacheDir
	}
	work := newAdmissionWork(phase, timeout, admissionLoadCeiling(phase, model), maxLoads, cacheDir, nil)
	work.healthTimeout = configHealthTimeout(cfg)
	// A refusal is cheap only when this admission read no weights. The class of
	// the final error cannot say that: a memory deficit or compatibility verdict
	// can arrive after a contained probe loaded the whole model.
	defer func() {
		memoryRecovery.observeAdmissionWork(work)
		var failure *exactAdmissionFailure
		if work.loadedWeights() && errors.As(launchErr, &failure) && failure != nil {
			failure.loadedWeights = true
		}
	}()
	specDisabled := false
	oracleTotalsByArgv := map[string]map[int]int{}
	measuredProductionArgs := ""
	exactCandidateArgs := ""
	if exactAdmission {
		exactCandidateArgs = formatCommand(serverArgs)
	}
	// A calibration winner/candidate owns an exact batch pair even when the user
	// did not spell that pair on the command line. Backend allocation evidence
	// can force a fresh Compute pass before the real server starts; preserve the
	// measured candidate as a placement input through that pass instead of
	// letting the ordinary Claude cold-start policy collapse it back to 128/128.
	tunedBatch := tunedBatchConstraintFor(strategy)
	retainTunedBatch := func(next *placement.Strategy) *placement.Strategy {
		return tunedBatch.retain(next)
	}
	dry := memoryRecovery.dryRun
	runtimeCaps, visibleToPhysical := runtimeGPUCapabilitiesForLaunch(caps, req, strategy)
	preflightConfig := &configForPreflight{CacheDir: cacheDir, Work: work}
	if dry != nil {
		// The plan's own readings stand for the live ones.
		runtimeCaps, visibleToPhysical = runtimeGPUCapabilitiesWithUsage(caps, req, strategy, func(int) int { return 0 })
		preflightConfig.DryRun = true
	}
	raiseApplies := stagedPrefillRaiseApplies(be, runtimeCaps)
	placementOpts := func() placement.Options {
		opts := startBoundaryReplanOptions(placementOptionsFromRequest(req, model, be, cfg.CacheDir))
		tunedBatch.apply(&opts)
		if specDisabled {
			opts.SpecMode = "off"
		}
		return opts
	}
	// A verified-config reuse hit that fails at any point in the launch boundary
	// (preflight rejection, spec mismatch, compatibility adjustment, start error)
	// is evidence the saved config is no longer safe. Delete the record so the
	// next launch re-derives from scratch — "never retry a broken config blindly"
	// holds for the full-config layer just as it does for the MoE .place cache
	// (support.go:559-576). The deferred check covers every error return and only
	// fires when the launch actually failed (the named launchErr is non-nil).
	reusedFromVerified, reused := strategy != nil && strategy.VerifiedConfigReused, strategy
	defer func() {
		if reusedFromVerified && verifiedConfigStaleAfter(launchErr) && req != nil && cfg != nil && model != nil && be != nil && caps != nil {
			if key := placement.VerifiedScopeKeyFor(verifiedConfigScopeKey(req, model, be, caps), reused); key != "" {
				if delErr := placement.DeleteVerifiedConfig(cfg.CacheDir, key); delErr != nil {
					fmt.Fprintf(os.Stderr, "[launch] warning: could not delete stale verified config: %v\n", delErr)
				} else {
					fmt.Fprintln(os.Stderr, "[verified] verified config reuse hit failed to launch; record deleted, the next launch re-derives")
				}
			}
		}
	}()
	ubatchRaisedArgs := ""
	// shownArgs is the argv the console last showed: the caller printed the
	// one it passed in. Any re-plan below that changes it is printed with its
	// placement before the load (D17: every re-plan is shown before launch).
	shownArgs := formatCommand(serverArgs)
	// raiseBase is the admitted plan a microbatch raise replaced: the safe
	// baseline a raised plan that fails in warmup falls back to.
	var raiseBase *placement.Strategy
	var raiseBaseArgs []string
	var oracleDevs []preflightDevice
	oracleArgs := ""
	var admittedPlans []admittedPlan
	for {
		if err := validateExactAdmissionArgv(exactAdmission, exactCandidateArgs, serverArgs); err != nil {
			return nil, strategy, serverArgs, err
		}
		if !restoreExempt && memoryRecovery.isRejected(serverArgs) {
			return nil, strategy, serverArgs, fmt.Errorf("refusing to retry a memory configuration rejected earlier in this launch lifecycle")
		}
		// Every re-plan below comes back here, so its planner is settled here.
		req.cardSubset.settle(strategy, dry == nil)
		if !specDisabled && strings.EqualFold(strings.TrimSpace(req.SpecMode), "auto") && strategy != nil && strategy.Draft != nil && strategy.Draft.Type != placement.DraftNone {
			verified := strategy.Draft.VerifiedLaunchIdentity
			if verified == "" || verified != specLaunchIdentity(serverArgs) {
				if exactAdmission {
					return nil, strategy, serverArgs, exactAdmissionError(exactAdmissionSpec, "", nil)
				}
				fmt.Fprintln(os.Stderr, "[spec] final launch flags differ from the verified profile; disabling speculation")
				specDisabled = true
				next, rerr := placement.Compute(caps, model, placementOpts())
				if rerr != nil || next == nil {
					if rerr != nil {
						return nil, strategy, serverArgs, fmt.Errorf("speculative profile mismatch and target-only re-plan failed: %w", rerr)
					}
					return nil, strategy, serverArgs, fmt.Errorf("speculative profile mismatch and target-only re-plan returned no strategy")
				}
				next = retainTunedBatch(next)
				strategy = next
				serverArgs = buildLaunchServerArgs(req, cfg, be, caps, model, next)
				continue
			}
		}
		// Ask the backend's no-alloc accounting whether this placement can even
		// load (~1s) before committing to a real load (15+ min for a big MoE).
		// A measured deficit re-plans exactly like a startup CUDA OOM would —
		// without paying for the load to learn it. Re-planned args loop back
		// here, so every retry is re-gated too.
		if strategy != nil {
			preflight := preflightPlacement(req, be, preflightConfig, runtimeCaps, model, strategy, serverArgs)
			if dry != nil {
				dry.Last = preflight
			}
			if adjustment := preflight.BackendAdjustment; adjustment != nil {
				if exactAdmission {
					return nil, strategy, serverArgs, exactAdmissionError(exactAdmissionCompat, adjustment.Reason, nil)
				}
				if preflightReplans >= maxPreflightReplans {
					return nil, strategy, serverArgs, fmt.Errorf("backend compatibility adjustment did not converge after %d retries", maxPreflightReplans)
				}
				switch {
				case adjustment.RemoveFlag != "":
					if userExplicitBackendFlag(req, adjustment.RemoveFlag) {
						// Advisory adjustments never reach here: preflight
						// resolves the user-explicit case itself, since the
						// backend started and there is nothing to fail closed on.
						return nil, strategy, serverArgs, fmt.Errorf(
							"backend rejected explicitly supplied %s: %s; refusing to change a user-supplied backend flag",
							adjustment.RemoveFlag, adjustment.Reason,
						)
					}
					if !hasArg(serverArgs, adjustment.RemoveFlag) {
						return nil, strategy, serverArgs, fmt.Errorf(
							"backend requested removal of %s, but that flag is not present in the launch",
							adjustment.RemoveFlag,
						)
					}
					if persistErr := persistBackendCapability(cfg.CacheDir, model, be, adjustment.RemoveFlag, adjustment.Reason, false); persistErr != nil {
						fmt.Fprintf(os.Stderr, "[launch] warning: could not persist measured backend capability: %v\n", persistErr)
					}
					if !disableBackendFlag(req, adjustment.RemoveFlag, adjustment.Reason) {
						return nil, strategy, serverArgs, fmt.Errorf(
							"backend compatibility adjustment for %s repeated without changing the launch",
							adjustment.RemoveFlag,
						)
					}
					if adjustment.RemoveFlag == "--swa-full" {
						req.ExtraArgs = setPassthroughBoolFlag(req.ExtraArgs, "--swa-full", false)
					}
					if adjustment.RequireReplan {
						opts := placementOpts()
						opts.SkipPlacementCache = true
						next, replanErr := placement.Compute(caps, model, opts)
						if replanErr != nil || next == nil {
							if replanErr != nil {
								return nil, strategy, serverArgs, fmt.Errorf("backend feature re-plan failed: %w", replanErr)
							}
							return nil, strategy, serverArgs, fmt.Errorf("backend feature re-plan returned no strategy")
						}
						next = retainTunedBatch(next)
						claudeCodeSlotAdjust(next, model, req.ClaudeCode, req.ParallelSet, req.BatchSizeSet, req.UBatchSizeSet)
						nextArgs := buildLaunchServerArgs(req, cfg, be, caps, model, next)
						if formatCommand(nextArgs) == formatCommand(serverArgs) {
							return nil, strategy, serverArgs, fmt.Errorf("backend feature re-plan for %s produced no argument change", adjustment.RemoveFlag)
						}
						if validateErr := validateBackendLaunchArgs(be, nextArgs); validateErr != nil {
							return nil, strategy, serverArgs, validateErr
						}
						preflightReplans++
						strategy, serverArgs = next, nextArgs
						fmt.Fprintf(os.Stderr,
							"[launch] backend/model compatibility: %s; disabling %s, fully recomputing placement, and retrying\n",
							adjustment.Reason, adjustment.RemoveFlag,
						)
						continue
					}
					nextArgs := applyRequestDisabledBackendFlags(serverArgs, req)
					if formatCommand(nextArgs) == formatCommand(serverArgs) {
						return nil, strategy, serverArgs, fmt.Errorf(
							"backend compatibility adjustment for %s produced no argument change",
							adjustment.RemoveFlag,
						)
					}
					preflightReplans++
					serverArgs = nextArgs
					fmt.Fprintf(os.Stderr,
						"[launch] backend/model compatibility: %s; disabling %s and retrying the measured placement\n",
						adjustment.Reason, adjustment.RemoveFlag,
					)
					continue

				case adjustment.KVQualityV != "":
					targetV, vErr := placement.NormalizeKVType(adjustment.KVQualityV)
					if vErr != nil {
						return nil, strategy, serverArgs, fmt.Errorf("backend requested invalid KV V-cache compatibility type %q: %w", adjustment.KVQualityV, vErr)
					}
					// An explicit user-supplied --cache-type-v is not ggrun's to
					// override: the backend rejected it, so fail closed rather than
					// silently rewrite an explicit user flag (same policy as the
					// RemoveFlag case above).
					if req.KVTypeV != "" {
						return nil, strategy, serverArgs, fmt.Errorf(
							"backend rejected explicitly supplied --cache-type-v %s: %s; refusing to change a user-supplied backend flag",
							req.KVTypeV, adjustment.Reason,
						)
					}
					previousV := "auto"
					if strategy != nil && strategy.KVTypeV != "" {
						previousV = strategy.KVTypeV
					} else if strategy != nil {
						previousV = strategy.KVType
					}
					if currentV, _ := placement.NormalizeKVType(req.KVQualityV); currentV == targetV {
						return nil, strategy, serverArgs, fmt.Errorf("backend compatibility adjustment repeated for V cache type %s without changing the launch", targetV)
					}
					req.KVQualityV = targetV
					next, replanErr := placement.Compute(caps, model, placementOpts())
					if replanErr != nil || next == nil {
						if replanErr != nil {
							return nil, strategy, serverArgs, fmt.Errorf("backend-compatible V-cache re-plan failed: %w", replanErr)
						}
						return nil, strategy, serverArgs, fmt.Errorf("backend-compatible V-cache re-plan returned no strategy")
					}
					next = retainTunedBatch(next)
					claudeCodeSlotAdjust(next, model, req.ClaudeCode, req.ParallelSet, req.BatchSizeSet, req.UBatchSizeSet)
					nextArgs := buildLaunchServerArgs(req, cfg, be, caps, model, next)
					if formatCommand(nextArgs) == formatCommand(serverArgs) {
						return nil, strategy, serverArgs, fmt.Errorf("backend-compatible V-cache re-plan produced no argument change")
					}
					if validateErr := validateBackendLaunchArgs(be, nextArgs); validateErr != nil {
						return nil, strategy, serverArgs, validateErr
					}
					preflightReplans++
					strategy, serverArgs = next, nextArgs
					fmt.Fprintf(os.Stderr,
						"[launch] backend/model compatibility: %s; promoting V cache %s -> %s, recomputing placement, and retrying\n",
						adjustment.Reason, previousV, targetV,
					)
					continue
				case adjustment.KVQuality != "":
					targetKV, kvErr := placement.NormalizeKVType(adjustment.KVQuality)
					if kvErr != nil {
						return nil, strategy, serverArgs, fmt.Errorf("backend requested invalid KV compatibility type %q: %w", adjustment.KVQuality, kvErr)
					}
					if currentKV, _ := placement.NormalizeKVType(req.KVQuality); currentKV == targetKV {
						return nil, strategy, serverArgs, fmt.Errorf("backend compatibility adjustment repeated for KV type %s without changing the launch", targetKV)
					}
					previousKV := strategy.KVType
					req.KVQuality = targetKV
					req.KVTypeK, req.KVTypeV = "", ""
					next, replanErr := placement.Compute(caps, model, placementOpts())
					if replanErr != nil || next == nil {
						if replanErr != nil {
							return nil, strategy, serverArgs, fmt.Errorf("backend-compatible KV re-plan failed: %w", replanErr)
						}
						return nil, strategy, serverArgs, fmt.Errorf("backend-compatible KV re-plan returned no strategy")
					}
					next = retainTunedBatch(next)
					claudeCodeSlotAdjust(next, model, req.ClaudeCode, req.ParallelSet, req.BatchSizeSet, req.UBatchSizeSet)
					nextArgs := buildLaunchServerArgs(req, cfg, be, caps, model, next)
					if formatCommand(nextArgs) == formatCommand(serverArgs) {
						return nil, strategy, serverArgs, fmt.Errorf("backend-compatible KV re-plan produced no argument change")
					}
					if validateErr := validateBackendLaunchArgs(be, nextArgs); validateErr != nil {
						return nil, strategy, serverArgs, validateErr
					}
					preflightReplans++
					strategy, serverArgs = next, nextArgs
					fmt.Fprintf(os.Stderr,
						"[launch] backend/model compatibility: %s; changing KV %s -> %s, recomputing placement, and retrying\n",
						adjustment.Reason, previousKV, targetKV,
					)
					continue
				default:
					return nil, strategy, serverArgs, fmt.Errorf("backend compatibility adjustment had no supported action: %s", adjustment.Reason)
				}
			}
			if preflight.Err != nil {
				if consent, ok := preflight.Err.(*liveMemoryProbeConsentError); ok {
					if err := confirmLiveMemoryProbe(req, consent.Reason, os.Stdin, os.Stderr, stdinIsTerminal()); err != nil {
						return nil, strategy, serverArgs, err
					}
					rememberLiveMemoryProbeConsent(cfg, os.Stderr)
					continue
				}
				// A backend/model error that no ggrun rule classified (no OOM, no
				// backendAdjustmentFromLog match, no known flag) is the launch-failure
				// case the advisor exists for. Consult it for a DIAGNOSIS ONLY: the
				// consultation never mutates the request or argv, and the launch still
				// fails closed exactly as it would have without the advisor.
				var unclassified *backendUnclassifiedProbeError
				if errors.As(preflight.Err, &unclassified) && !hostExpertCardPlan(strategy) { // the launch goes on without that plan
					adviseUnclassifiedLaunchFailure(req, cfg, model, be, caps, unclassified.LogExcerpt)
				}
				// A backend that cannot read the model file is not a memory result.
				var formatErr *backendModelFormatError
				if errors.As(preflight.Err, &formatErr) {
					return nil, strategy, serverArgs, preflight.Err
				}
				// Running out of admission budget is not a memory verdict.
				if isAdmissionBudgetError(preflight.Err) {
					return nil, strategy, serverArgs, preflight.Err
				}
				return nil, strategy, serverArgs, fmt.Errorf("memory preflight failed closed: %w", preflight.Err)
			}
			if preflight.ProbeUnavailable != "" && dry == nil {
				fmt.Fprintf(os.Stderr, "[launch] %s; continuing on the planner's estimate\n", preflight.ProbeUnavailable)
			}
			if preflight.CompanionRejected {
				if exactAdmission {
					return nil, strategy, serverArgs, exactAdmissionError(exactAdmissionCompanion, "", nil)
				}
				specDisabled = true
				opts := placementOpts()
				opts.SkipPlacementCache = false
				next, rerr := placement.Compute(caps, model, opts)
				if rerr != nil || next == nil {
					if rerr != nil {
						return nil, strategy, serverArgs, fmt.Errorf("selected backend rejected speculative companion and target-only re-plan failed: %w", rerr)
					}
					return nil, strategy, serverArgs, fmt.Errorf("selected backend rejected speculative companion and target-only re-plan returned no strategy")
				}
				next = retainTunedBatch(next)
				strategy = next
				serverArgs = buildLaunchServerArgs(req, cfg, be, caps, model, next)
				fmt.Fprintln(os.Stderr, "[launch] continuing with stable target-only serving")
				continue
			}
			if preflight.DoesNotFit {
				if proven, provenArgs, ok := memoryRecovery.restoreAfterRefusedReplan(serverArgs); ok {
					fmt.Fprintf(os.Stderr, "[launch] the measured re-plan did not fit (CUDA%d, %d MiB deficit); restoring the plan exact preflight admitted before it\n", preflight.Device, preflight.DeficitMB)
					strategy, serverArgs = proven, provenArgs
					continue
				}
				memoryRecovery.reject(serverArgs)
				if !usesCardSubset(strategy) { // that planner keeps its own refusals
					memoryRecovery.rejectContext(strategy,
						contextReclaimTokens(model, strategy, serverArgs, preflight.DeficitMB, preflight.Device))
					memoryRecovery.notePricedContextStep(strategy,
						majorityDevicePricedTokens(model, strategy, serverArgs, preflight.DeficitMB, preflight.Device))
					if contextDeficitOutstripsDevice(model, strategy, serverArgs, preflight.DeficitMB, preflight.Device) {
						memoryRecovery.rejectContextOutstripped(strategy)
					}
				}
				if exactAdmission {
					return nil, strategy, serverArgs, exactAdmissionError(exactAdmissionMemory, fmt.Sprintf(" on CUDA%d (%d MiB deficit)", preflight.Device, preflight.DeficitMB), nil)
				}
				if preflightReplans >= maxPreflightReplans {
					return nil, strategy, serverArgs, &preflightUnresolvedError{fmt.Errorf("memory preflight did not converge after %d re-plans; refusing a real model load", maxPreflightReplans)}
				}
				// A re-plan that materially shrinks the measured deficit is progress,
				// and the budget exists to stop churn, not progress. GLM-5.3-Flash at
				// --parallel 2 descends 1443 -> 323 -> 136 -> 30 MiB and needs one
				// step more than a flat budget allows. Only unproductive rounds are
				// charged; convergingReplans still bounds the total, so this can
				// never become an unbounded series of contained preflights.
				if convergingReplans < maxConvergingReplans &&
					deficitProgress(lastPreflightDeficitMB, preflight.DeficitMB) {
					convergingReplans++
					work.grantConvergingLoad()
				} else {
					preflightReplans++
				}
				lastPreflightDeficitMB = preflight.DeficitMB
				next, nextArgs, method, rerr := recoverPreflightOOM(
					req, cfg, model, be, caps, runtimeCaps, visibleToPhysical,
					strategy, serverArgs, oomPenalty, preflight, memoryRecovery,
				)
				if rerr != nil {
					return nil, strategy, serverArgs, &preflightUnresolvedError{fmt.Errorf("memory preflight recovery failed closed: %w%s", rerr, cardSubsetAdvice(strategy))}
				}
				if anotherCardSet(next, strategy) {
					preflightReplans = 0 // each card set, and then the general planner, starts over
				}
				strategy, serverArgs = next, nextArgs
				fmt.Fprintf(os.Stderr,
					"[launch] preflight %s after CUDA%d allocation %d MiB (deficit %d MiB, ctx=%d, n-cpu-moe=%d, ubatch=%d)\n",
					method, preflight.Device, preflight.AllocMB, preflight.DeficitMB, strategy.ContextSize, strategy.NCPUMoE, strategy.UBatchSize,
				)
				continue
			}
			if preflight.Evidence.Level == memoryEvidenceAllocated {
				admittedArgv = formatCommand(serverArgs)
			}
			// This argv passed exact preflight. Record its automatic context so the
			// measured re-plan below can refine placement without spending that
			// proof on a larger context. Only measured evidence counts as proof.
			// A card plan's batch size and experts in RAM bind no other planner.
			if preflight.Evidence.Level != memoryEvidenceNone && !hostExpertCardPlan(strategy) {
				memoryRecovery.acceptContext(strategy)
			}
			if preflight.Evidence.Level == memoryEvidenceOraclePlanned {
				totals := map[int]int{}
				for _, d := range preflight.Evidence.Devices {
					if idx, ok := cudaDeviceIndex(d.Name); ok {
						totals[idx] += d.TotalMB()
					}
				}
				oracleTotalsByArgv[formatCommand(serverArgs)] = totals
				oracleDevs, oracleArgs = preflight.Evidence.Devices, formatCommand(serverArgs)
				if strategy != nil && (len(admittedPlans) == 0 || formatCommand(admittedPlans[len(admittedPlans)-1].args) != oracleArgs) {
					admittedPlans = append(admittedPlans, admittedPlan{placement.WithUBatch(strategy, model, strategy.UBatchSize), append([]string(nil), serverArgs...), oracleDevs})
				}
			}
			if preflight.Evidence.Level != memoryEvidenceNone && exactAdmission {
				// The preflight measured this exact argv. Challenger admission must
				// consume that proof directly; feeding it back through Compute can
				// produce a different split and turn one bounded experiment into an
				// unrequested recovery search.
				if preflight.Evidence.Level == memoryEvidenceAllocated {
					measuredProductionArgs = formatCommand(serverArgs)
				}
			} else if preflight.Evidence.Level != memoryEvidenceNone && strategy != nil && (strategy.VerifiedConfigReused || usesCardSubset(strategy)) {
				if next, nextArgs := memoryRecovery.passedHost.next(req, cfg, model, be, caps, placementOpts(), strategy, serverArgs, memoryRecovery, preflightReplans < maxPreflightReplans); next != nil {
					strategy, serverArgs = next, nextArgs
					if !memoryRecovery.passedHost.ended {
						preflightReplans++
						fmt.Fprintf(os.Stderr, "[launch] backend-measured memory re-plan %d/%d changed the exact argv; verifying the new placement before production\n", preflightReplans, maxPreflightReplans)
					}
					continue
				}
				// The saved config or chosen layout just passed this launch's exact
				// preflight. Recomputing from the original request can change the
				// argv and turn the next optional search into another full reload.
				kept := "verified config"
				if !strategy.VerifiedConfigReused {
					kept = "card layout"
				}
				fmt.Fprintf(os.Stderr, "[launch] %s passed exact preflight; keeping that argv rather than re-planning\n", kept)
				if preflight.Evidence.Level == memoryEvidenceAllocated {
					measuredProductionArgs = formatCommand(serverArgs)
				}
			} else if preflight.Evidence.Level != memoryEvidenceNone && ubatchRaisedArgs == formatCommand(serverArgs) {
				// The raised microbatch was admitted by backend accounting. A
				// recompute would price it with the cold estimate that hid it.
				fmt.Fprintln(os.Stderr, "[launch] raised microbatch passed exact preflight; keeping that argv rather than re-planning")
				if preflight.Evidence.Level == memoryEvidenceAllocated {
					measuredProductionArgs = formatCommand(serverArgs)
				}
			} else if preflight.Evidence.Level != memoryEvidenceNone && memoryRecovery.plannerWasDisproved() {
				// This launch already saw the exact check refuse a planner
				// re-plan. A new candidate from the same estimate could only trade
				// this proven fit for an unproven one; on MiMo-V2.6-Flash first use
				// it did, and the ladder then gave up 224k tokens of context.
				fmt.Fprintf(os.Stderr, "[launch] memory plan proven at %s evidence; keeping it rather than a re-plan from an estimate this launch disproved\n", preflight.Evidence.Level)
				if preflight.Evidence.Level == memoryEvidenceAllocated {
					measuredProductionArgs = formatCommand(serverArgs)
				}
			} else if preflight.Evidence.Level != memoryEvidenceNone {
				opts := placementOpts()
				opts.SkipPlacementCache = true
				// Preserve this launch's own disproof, the same way a retry at
				// ubatch 256 is never recomputed back to 512. Recomputing from the
				// original automatic request walks straight back to a context that
				// exact preflight already rejected, and the argv identity ledger
				// cannot catch it because the argv differs.
				opts = boundByProvenLimits(opts, memoryRecovery)
				next, rerr := placement.Compute(caps, model, opts)
				if rerr != nil || next == nil {
					if rerr != nil {
						return nil, strategy, serverArgs, fmt.Errorf("backend-measured placement recompute failed: %w", rerr)
					}
					return nil, strategy, serverArgs, fmt.Errorf("backend-measured placement recompute returned no strategy")
				}
				next = recomputeAndApplyCalibration(req, cfg, model, be, caps, next)
				next = retainTunedBatch(next)
				claudeCodeSlotAdjust(next, model, req.ClaudeCode, req.ParallelSet, req.BatchSizeSet, req.UBatchSizeSet)
				nextArgs := buildLaunchServerArgs(req, cfg, be, caps, model, next)
				if memoryRecovery.undoesProvenExpertRelief(next) || next.ContextSize < heldContext(req, model, strategy) {
					// The recompute would return expert layers an exact preflight has
					// already proved must stay on the CPU, or give up the minimum
					// context that this plan was proven with. Its argv differs from the
					// rejected one, so the identity ledger cannot catch it.
					fmt.Fprintln(os.Stderr, "[launch] backend-measured recompute would undo proven expert relief or the minimum context; retaining the verified-safe placement")
					if preflight.Evidence.Level == memoryEvidenceAllocated {
						measuredProductionArgs = formatCommand(serverArgs)
					}
				} else if changed, rejected := memoryRecovery.recomputeDecision(serverArgs, nextArgs); changed {
					if rejected {
						fmt.Fprintln(os.Stderr, "[launch] backend-measured recompute reproduced an argv rejected by this launch's memory checks; retaining the verified-safe placement")
						if preflight.Evidence.Level == memoryEvidenceAllocated {
							measuredProductionArgs = formatCommand(serverArgs)
						}
					} else if !backendMeasuredRecomputeWorthVerifying(preflight.Evidence.Level, strategy, next) {
						// The exact probe covered serverArgs, not nextArgs. Do not trade
						// a proven placement for an unmeasured lateral tensor split.
						fmt.Fprintln(os.Stderr, "[launch] exact allocation already proves this expert residency; retaining it instead of testing an unmeasured lateral split")
						measuredProductionArgs = formatCommand(serverArgs)
					} else {
						if preflightReplans >= maxPreflightReplans {
							if preflight.Evidence.Level == memoryEvidenceAllocated {
								fmt.Fprintln(os.Stderr, "[launch] measured re-plan budget reached; retaining the exact allocation-proven placement")
								measuredProductionArgs = formatCommand(serverArgs)
							} else {
								return nil, strategy, serverArgs, &preflightUnresolvedError{fmt.Errorf("backend memory plan did not reach a fixed point after %d re-plans; refusing a real model load", maxPreflightReplans)}
							}
						} else {
							memoryRecovery.noteMeasuredReplan(strategy, serverArgs)
							strategy = next
							serverArgs = nextArgs
							preflightReplans++
							fmt.Fprintf(os.Stderr, "[launch] backend-measured memory re-plan %d/%d changed the exact argv; verifying the new placement before production\n", preflightReplans, maxPreflightReplans)
							continue
						}
					}
				} else {
					fmt.Fprintf(os.Stderr, "[launch] memory plan stable at %s evidence\n", preflight.Evidence.Level)
					if preflight.Evidence.Level == memoryEvidenceAllocated {
						measuredProductionArgs = formatCommand(serverArgs)
					}
				}
			}
		}
		// Staged expert prefill: once per launch, try the larger microbatches the
		// cold estimate never measured, at this exact context and placement.
		if strategy != nil && model != nil && !exactAdmission && raiseApplies && ubatchRaisedArgs == "" && oracleArgs == formatCommand(serverArgs) {
			ubatchRaisedArgs = formatCommand(serverArgs) // one attempt, raised or not
			backendTag := func(s *placement.Strategy) string { return scopedProbeBackendTagForStrategy(req, model, be, s) }
			plan, ub, ctx := chooseStagedPrefillPlan(findFitParamsBin(be.Path, model.ModelArch), admittedPlans,
				preflightConfig, runtimeCaps, model, placementOpts(), backendTag,
				resolveCtxFlag(req.CtxFlag, model.CTXTrain) == 0)
			if ub > 0 {
				base := admittedPlans[plan].strategy
				next := placement.WithUBatch(base, model, ub)
				next.ContextSize = ctx
				nextArgs := buildLaunchServerArgs(req, cfg, be, caps, model, next)
				if formatCommand(nextArgs) != formatCommand(serverArgs) && !memoryRecovery.isRejected(nextArgs) {
					if plan != len(admittedPlans)-1 {
						fmt.Fprintf(os.Stderr, "[launch] staged expert prefill: an earlier admitted placement (n-cpu-moe=%d) at ubatch %d has lower prefill+decode cost than the current one (n-cpu-moe=%d, ubatch %d); verifying it before production\n",
							base.NCPUMoE, ub, strategy.NCPUMoE, strategy.UBatchSize)
					}
					if ctx != base.ContextSize {
						fmt.Fprintf(os.Stderr, "[launch] staged expert prefill: raising ubatch %d -> %d, reserved before automatic context (%d -> %d tokens) at the same placement (backend accounting fits); verifying before production\n", base.UBatchSize, ub, base.ContextSize, ctx)
					} else {
						fmt.Fprintf(os.Stderr, "[launch] staged expert prefill: raising ubatch %d -> %d at the same context and placement (backend accounting fits); verifying before production\n", base.UBatchSize, ub)
					}
					raiseBase, raiseBaseArgs = strategy, append([]string(nil), serverArgs...)
					strategy, serverArgs = next, nextArgs
					ubatchRaisedArgs = formatCommand(nextArgs)
					continue
				}
			}
		}
		if dry != nil {
			return nil, strategy, serverArgs, dry.startBoundary(req, caps, strategy, serverArgs)
		}
		if err := validateHostMemoryContainmentWaiting(req, caps, strategy); err != nil {
			return nil, strategy, serverArgs, err
		}
		// A preflight or OOM recovery can move additional expert layers to CPU
		// after the initial launch confirmation. Re-check here so no re-plan can
		// silently introduce disk-backed mmap before a real backend start.
		if err := confirmRequiredMMap(req, strategy, os.Stdin, os.Stderr, stdinIsTerminal()); err != nil {
			return nil, strategy, serverArgs, err
		}
		if err := validateExactAdmissionArgv(exactAdmission, exactCandidateArgs, serverArgs); err != nil {
			return nil, strategy, serverArgs, err
		}
		// A credited cache hold is shared only with a server that maps the model.
		if err := cacheHoldLoadModeCheck(req.cacheHold, serverArgs, func(line string) { fmt.Fprintln(os.Stderr, line) }); err != nil {
			return nil, strategy, serverArgs, err
		}
		if admittedArgv != "" && admittedArgv == formatCommand(serverArgs) {
			work.grantAdmittedStart()
		}
		processTimeout, budgetErr := work.beginLoad(timeout)
		if budgetErr != nil {
			work.record(launchWorkRecord{Kind: "budget-refusal", Model: modelBasename(model), Backend: backendIdentity(be),
				ArgvHash: argvHash(serverArgs), Outcome: "refused", Reason: budgetErr.Error()})
			return nil, strategy, serverArgs, budgetErr
		}
		if current := formatCommand(serverArgs); current != shownArgs {
			fmt.Println(replannedPlacementLine(serverArgs))
			fmt.Printf("[launch] %s\n", displayCommand(serverArgs))
			shownArgs = current
		}
		resourceBaseline := captureLaunchResourceBaseline(req, caps)
		memoryRecovery.loadBaseline = resourceBaseline
		loadStarted := time.Now()
		limit := work.loadLimit(processTimeout)
		p, err := startLaunchProcess(req, cfg, model, be, caps, serverArgs, limit)
		loadElapsed := time.Since(loadStarted)
		work.endLoad(processTimeout, loadElapsed)
		{
			outcome, reason, lastOutputAge := describeStartOutcome(err)
			rec := launchWorkRecord{Kind: "production", LoadedWeights: true, Model: modelBasename(model), Backend: backendIdentity(be),
				ArgvHash: argvHash(serverArgs), ElapsedSec: loadElapsed.Seconds(), TimeoutSec: limit.seconds(), NoProgress: limit.Window > 0,
				Outcome: outcome, Reason: reason, LastOutputAge: lastOutputAge}
			if p != nil {
				if peak, peakErr := p.MemoryPeakBytes(); peakErr == nil {
					rec.CgroupPeakMiB = bytesToMiBCeil(peak)
				}
				if kills, killErr := p.MemoryOOMKillCount(); killErr == nil {
					rec.OOMKills = kills
				}
			}
			work.record(rec)
		}
		if err == nil {
			// An AMD selection: the backend's own device lines must name the
			// planned cards before anything is recorded or served.
			if orderErr := postLoadDeviceCheck(req, p); orderErr != nil {
				_ = p.Stop()
				return nil, strategy, serverArgs, orderErr
			}
			memoryRecovery.observeProductionLoad(serverArgs, loadElapsed)
			if req != nil {
				req.admittedOracleTotals = oracleTotalsByArgv[formatCommand(serverArgs)]
			}
			if mmapErr := validateObservedHostTiers(cfg, model, be, strategy, p); mmapErr != nil {
				memoryRecovery.reject(serverArgs)
				_ = p.Stop()
				if exactAdmission {
					return nil, strategy, serverArgs, exactAdmissionError(exactAdmissionMMap, "", mmapErr)
				}
				if preflightReplans >= maxPreflightReplans {
					return nil, strategy, serverArgs, fmt.Errorf("mmap pageability correction did not converge: %w", mmapErr)
				}
				preflightReplans++
				opts := placementOpts()
				opts.SkipPlacementCache = true
				next, replanErr := placement.Compute(caps, model, opts)
				if replanErr != nil || next == nil {
					if replanErr != nil {
						return nil, strategy, serverArgs, fmt.Errorf("%w; resident re-plan failed: %v", mmapErr, replanErr)
					}
					return nil, strategy, serverArgs, fmt.Errorf("%w; resident re-plan returned no strategy", mmapErr)
				}
				strategy = recomputeAndApplyCalibration(req, cfg, model, be, caps, next)
				strategy = retainTunedBatch(strategy)
				claudeCodeSlotAdjust(strategy, model, req.ClaudeCode, req.ParallelSet, req.BatchSizeSet, req.UBatchSizeSet)
				serverArgs = buildLaunchServerArgs(req, cfg, be, caps, model, strategy)
				fmt.Fprintln(os.Stderr, "[mmap] exact backend contradicted file-backed loading; recomputing under resident anonymous-memory accounting")
				continue
			}
			if measuredProductionArgs != "" && measuredProductionArgs == formatCommand(serverArgs) {
				fmt.Fprintln(os.Stderr, "[launch] backend-measured configuration loaded and passed health check")
			}
			// Do not persist a reusable placement here. HTTP health proves only
			// that the loader reached the network loop; the profile controller
			// promotes and writes it after functional/cache/performance canaries.
			return p, strategy, serverArgs, nil
		}

		logData := ""
		var measuredComputeByGPU map[int]int
		if p != nil && p.LogBuf != nil {
			logData = p.LogBuf.String()
			// A failed load on devices other than the planned ones (an AMD
			// selection) is not evidence about the plan: stop before it is
			// recorded or recovered from.
			if orderErr := failedLoadDeviceCheck(req, logData); orderErr != nil {
				_ = p.Stop()
				return nil, strategy, serverArgs, orderErr
			}
			measuredComputeByGPU = recordMeasuredLaunchProbes(req, cfg, model, strategy, be, runtimeCaps, logData, nil, serverProcessPID(p))
		}
		// Diagnose before checking the retry budget: a clean, parseable OOM on
		// the very last allowed attempt still deserves its real cause recorded
		// and reported, instead of surfacing only the process's raw exit error
		// (e.g. a bare "signal: segmentation fault" with no VRAM context).
		device, allocMB, isComputeBuffer, ok := startupLogCUDAOOMDetailed(logData)
		// A startup OOM is not runtime growth. recordMeasuredLaunchProbes above
		// already preserves graph-reserve sizes as compute-buffer measurements;
		// recording the same cudaMalloc again as post-health growth double-counted
		// it on the next placement. Only post-health crash paths record growth.
		//
		// A warmup abort is the exception: every buffer was allocated, and the
		// kernels and pool temporaries that ran out are exactly the growth no
		// accounting sees. It carries no size, so what is filed is an estimate.
		warmup := false
		if !ok {
			device, warmup = warmupCUDAOOM(logData)
		}
		if retries >= maxRetries {
			if ok {
				return p, strategy, serverArgs, fmt.Errorf("CUDA OOM on device %d allocating %d MiB (retry budget exhausted after %d attempts): %w%s", device, allocMB, retries, err, cardSubsetAdvice(strategy))
			}
			if warmup {
				recordWarmupCUDAOOM(req, cfg.CacheDir, model, strategy, be, runtimeCaps, device)
				return p, strategy, serverArgs, fmt.Errorf("CUDA OOM on device %d during warmup (retry budget exhausted after %d attempts): %w%s", device, retries, err, cardSubsetAdvice(strategy))
			}
			return p, strategy, serverArgs, err
		}
		if !ok && !warmup {
			return p, strategy, serverArgs, err
		}
		memoryRecovery.reject(serverArgs)
		if warmup {
			allocMB = recordWarmupCUDAOOM(req, cfg.CacheDir, model, strategy, be, runtimeCaps, device)
			fmt.Fprintf(os.Stderr, "[launch] CUDA OOM on device %d during warmup, after every buffer was allocated (no size reported); recorded an estimated %d MiB of runtime growth for this exact configuration\n", device, allocMB)
		}
		if exactAdmission {
			detail := fmt.Sprintf(" on device %d allocating %d MiB", device, allocMB)
			if warmup {
				detail = fmt.Sprintf(" on device %d during warmup", device)
			}
			return p, strategy, serverArgs, exactAdmissionError(exactAdmissionCUDAOOM, detail, err)
		}
		// Never load the next attempt over memory the failed one still holds.
		if releaseErr := stopFailedLaunchBeforeAdvisor(p, resourceBaseline, failedStartReleaseWait); releaseErr != nil {
			return p, strategy, serverArgs, fmt.Errorf("%w (after CUDA OOM on device %d)", releaseErr, device)
		}
		if warmup && raiseBase != nil && ubatchRaisedArgs == formatCommand(serverArgs) && !memoryRecovery.isRejected(raiseBaseArgs) {
			// The raise spent proven headroom on performance; its failure
			// returns the plan exact preflight admitted before it, unchanged.
			fmt.Fprintf(os.Stderr, "[launch] restoring the admitted plan from before the microbatch raise (ubatch %d -> %d, ctx %d)\n",
				strategy.UBatchSize, raiseBase.UBatchSize, raiseBase.ContextSize)
			strategy, serverArgs = raiseBase, raiseBaseArgs
			raiseBase, raiseBaseArgs = nil, nil
			retries++
			continue
		}

		if usesCardSubset(strategy) {
			next, nextArgs, replanErr := replanCardSubset(req, cfg, model, be, caps, strategy, serverArgs,
				map[int]int{device: oomOvershoot(caps, physicalGPUIndex(device, visibleToPhysical), allocMB)}, memoryRecovery)
			if replanErr != nil {
				return p, strategy, serverArgs, fmt.Errorf("out of memory on device %d and no other layout: %w: %w%s", device, replanErr, err, cardSubsetAdvice(strategy))
			}
			strategy, serverArgs = next, nextArgs
			retries++
			continue
		}

		// Re-plan with the failed card penalized by its overshoot: the real packer
		// refits it with partial gate+up chunks and reclaims stranded VRAM on the
		// other cards via the sub-pin squeeze (experts move off system RAM),
		// instead of a blind whole-layer drop that over-corrects and erases the
		// squeeze. Falls back to the whole-layer derate if a re-plan can't fit.
		// Do NOT persist the re-planned/derated placement here: it has never
		// loaded. Caches written mid-retry poisoned later launches with plans
		// that were themselves OOM guesses (e.g. "all experts on one GPU").
		// The success branch above persists whatever finally worked.
		var s *placement.Strategy
		var rerr error
		computeMeasuredOnFailedGPU := measuredComputeByGPU[device] > 0
		physicalDevice := physicalGPUIndex(device, visibleToPhysical)
		if isComputeBuffer && computeMeasuredOnFailedGPU {
			// The failed graph allocation is now the exact compute-buffer reserve
			// used by Compute. Penalizing the card by that allocation as well would
			// charge it twice. Recompute fresh from the measurement alone.
			opts := placementOpts()
			opts.SkipPlacementCache = true
			opts.CacheFile = ""
			s, rerr = placement.Compute(caps, model, opts)
			if rerr == nil && s != nil {
				s = recomputeAndApplyCalibration(req, cfg, model, be, caps, s)
				s = retainTunedBatch(s)
			}
		} else {
			oomPenalty[physicalDevice] += oomOvershoot(caps, physicalDevice, allocMB)
			s, rerr = placement.ReplanAfterOOM(caps, model, placementOpts(), oomPenalty)
			s = retainTunedBatch(s)
		}
		if rerr != nil || s == nil || s.OTString == "" {
			s = nil
		}
		// Apply the same monotonic policy as contained preflight recovery. A
		// measured packer result may move weights at the current ubatch, but a
		// smaller ubatch is not adopted until the failed GPU has first lost one
		// routed expert layer. For a real allocator OOM the exact overshoot is not
		// known, so one layer is the smallest useful black-box experiment.
		var recoveryCandidateArgs []string
		if s != nil {
			recoveryCandidateArgs = buildLaunchServerArgs(req, cfg, be, caps, model, s)
		}
		nextStrategy, nextArgs, method, changed := applyMemoryRecoverySelection(
			req, strategy, serverArgs, s, model, runtimeCaps, backendDialect(be),
			preflightOutcome{Device: device, AllocMB: allocMB, AllocMBMeasured: ok && allocMB > 0, DeficitMB: 1, IsComputeBuffer: isComputeBuffer},
			recoveryCandidateArgs,
		)
		if !changed {
			if warmup {
				return p, strategy, serverArgs, fmt.Errorf("CUDA OOM on device %d during warmup and no different safe placement remains for this launch; the next launch plans around the recorded estimate: %w", device, err)
			}
			return p, strategy, serverArgs, err
		}
		cause := fmt.Sprintf("CUDA OOM on device %d allocating %d MiB", device, allocMB)
		if warmup {
			cause = fmt.Sprintf("CUDA OOM on device %d during warmup (estimated %d MiB)", device, allocMB)
		}
		switch method {
		case "replanned":
			if isComputeBuffer && computeMeasuredOnFailedGPU {
				fmt.Fprintf(os.Stderr, "[launch] CUDA OOM on device %d (%d MiB); measured compute buffer and re-planned (n-cpu-moe=%d) without a duplicate penalty\n", device, allocMB, nextStrategy.NCPUMoE)
			} else {
				fmt.Fprintf(os.Stderr, "[launch] %s, over ~%d MiB; re-planned (n-cpu-moe=%d) and retrying\n", cause, oomPenalty[physicalDevice], nextStrategy.NCPUMoE)
			}
		case "swa-full-withdrawn":
			fmt.Fprintf(os.Stderr, "[launch] %s; withdrawing --swa-full (a full-context KV cache this model does not reuse) before touching placement\n", cause)
		case "expert-derate":
			fmt.Fprintf(os.Stderr, "[launch] %s; moving one expert layer off the failed GPU before lowering ubatch\n", cause)
		case "ubatch-derate":
			fmt.Fprintf(os.Stderr, "[launch] %s; no movable expert remains, lowering ubatch to %d\n", cause, nextStrategy.UBatchSize)
		default:
			return p, strategy, serverArgs, fmt.Errorf("unsupported CUDA OOM recovery method %q", method)
		}
		strategy = nextStrategy
		serverArgs = nextArgs
		retries++
		printVRAMLedger(strategy)
		fmt.Printf("[launch] %s\n", displayCommand(serverArgs))
		shownArgs = formatCommand(serverArgs)
	}
}

// oomOvershoot is how much a failed cudaMalloc exceeded the device's free VRAM
// (min 512 MiB), used to penalize that card on a corrective re-plan.
func oomOvershoot(caps *detect.Capabilities, device, allocMB int) int {
	over := allocMB
	if caps != nil {
		for _, g := range caps.GPUs {
			if g.Index == device {
				if free := g.VRAMFreeMB(); allocMB > free {
					over = allocMB - free
				}
				break
			}
		}
	}
	if over < 512 {
		over = 512
	}
	return over
}

func startupLogCUDAOOM(logData string) (device int, allocMB int, ok bool) {
	device, allocMB, _, ok = startupLogCUDAOOMDetailed(logData)
	return device, allocMB, ok
}

// startupLogCUDAOOMDetailed additionally reports whether the failed
// allocation was the compute graph (gallocr/graph_reserve — scales with
// ubatch) rather than a model-weight tensor (scales with which expert layers
// are GPU-resident). The two need different derate levers: shrinking ubatch
// fixes the former, moving expert layers to CPU fixes the latter.
func startupLogCUDAOOMDetailed(logData string) (device int, allocMB int, isComputeBuffer bool, ok bool) {
	lines := strings.Split(logData, "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		if device, allocMB, ok := recovery.ParseCUDAOOM(lines[i]); ok {
			isComputeBuffer := false
			for j := i + 1; j < len(lines) && j <= i+3; j++ {
				if strings.Contains(lines[j], "gallocr") || strings.Contains(lines[j], "graph_reserve") {
					isComputeBuffer = true
					break
				}
			}
			return device, allocMB, isComputeBuffer, true
		}
	}
	// ggml's backend-neutral wording, which is all a Vulkan backend prints:
	// "failed to allocate Vulkan0 buffer of size 1962934272" from gallocr (the
	// compute graph) or alloc_tensor_range (weights). Unrecognized, a MiMo-V2.6
	// Vulkan probe that measured exactly this shortfall failed closed instead
	// of reaching the ubatch/expert-layer recovery. VulkanN matches ggrun's
	// device N because vulkanDeviceOrderEnv lists the devices in ggrun's order.
	for i := len(lines) - 1; i >= 0; i-- {
		m := backendBufferOOMPattern.FindStringSubmatch(lines[i])
		if m == nil {
			continue
		}
		device, _ := strconv.Atoi(m[1])
		bytes, _ := strconv.ParseInt(m[2], 10, 64)
		isComputeBuffer := strings.Contains(lines[i], "gallocr")
		for j := i + 1; j < len(lines) && j <= i+3 && !isComputeBuffer; j++ {
			isComputeBuffer = strings.Contains(lines[j], "graph_reserve") || strings.Contains(lines[j], "compute buffers")
		}
		return device, bytesToMiBCeil(uint64(bytes)), isComputeBuffer, true
	}
	return 0, 0, false, false
}

var backendBufferOOMPattern = regexp.MustCompile(`failed to allocate (?:CUDA|ROCm|Vulkan)(\d+) buffer of size (\d+)`)

const unknownRuntimeCUDAOOMReserveMinMB = 2048

// runtimeLogCUDAOOM also recognizes CUDA VMM failures that only report
// "current device" after cuMemCreate aborts. llama.cpp omits reserve_size from
// that diagnostic, so after a real post-health crash we conservatively reserve
// 10% of that device (at least 2 GiB). A repeat adds another such block. This is
// learned only for the exact runtime probe key; normal first launches retain
// measured, margin-free packing.
// modelLoadedLogMarkers are how a backend announces that weights, KV and the
// load-time compute buffers are all in place. Everything logged after one of
// these is serving work; everything before it is still loading.
var modelLoadedLogMarkers = []string{
	"llama_server: model loaded",
	"model loaded",
	"main: model loaded",
	// ggrun's own verdict. A passed health check is the strongest available
	// statement that the backend is serving rather than still allocating.
	"health check ok",
}

// mainGraphSplits reads the main model's compute graph size from the server
// log: the first "sched_reserve: graph: nodes = N, splits = M" line. A draft
// model reserves its own graph later in the log, so only the first counts.
func mainGraphSplits(logData string) (nodes, splits int, ok bool) {
	m := schedGraphRE.FindStringSubmatch(logData)
	if m == nil {
		return 0, 0, false
	}
	nodes, _ = strconv.Atoi(m[1])
	splits, _ = strconv.Atoi(m[2])
	return nodes, splits, true
}

// printMainGraphSplits prints the serving process's main graph once; nothing
// when its log has no such line.
func printMainGraphSplits(p *server.Process) {
	if p == nil || p.LogBuf == nil {
		return
	}
	if nodes, splits, ok := mainGraphSplits(p.LogBuf.String()); ok {
		fmt.Printf("[launch] compute graph: %d nodes, %d splits\n", nodes, splits)
	}
}

var schedGraphRE = regexp.MustCompile(`sched_reserve: graph: nodes = (\d+), splits = (\d+)`)

// runtimeGrowthWindowStart returns the line index after which an allocation
// failure counts as runtime graph growth, and whether such a point exists.
//
// This gate is the difference between learning and being poisoned. The recorder
// files whatever size failed under PROBED_RUNTIME_GRAPH_GROWTH_MB_<device>, so
// without it a launch that dies while allocating its KV buffer teaches the
// planner that the KV buffer is "growth" -- a budget line it already accounts
// for, now reserved twice. Verified on this project: CUDA0 carried 5504, which
// is exactly that plan's "CUDA0 KV buffer size = 5504.00 MiB".
//
// A log with no load-complete marker never yields growth. That is deliberate:
// an OOM during load is a placement error the planner must fix by moving a
// layer, not a runtime term to reserve, and guessing wrong here corrupts the
// cache for every later launch on the same key.
func runtimeGrowthWindowStart(lines []string) (int, bool) {
	for i := len(lines) - 1; i >= 0; i-- {
		lower := strings.ToLower(lines[i])
		for _, marker := range modelLoadedLogMarkers {
			if strings.Contains(lower, marker) {
				return i, true
			}
		}
	}
	return 0, false
}

// failedFree is failedBackendFreeVRAM sampled after the backend's fatal line
// (nil when nothing was sampled). suspect is set when the backend never said
// "out of memory" and the failure was read as one from that sample: it keeps
// the backend's own error line for the diagnostics.
func runtimeLogCUDAOOM(logData string, caps *detect.Capabilities, model *placement.ModelProfile, prior, failedFree map[int]int) (device int, reserveMB int, estimated bool, suspect string, ok bool) {
	lines := strings.Split(logData, "\n")
	loadedAt, loaded := runtimeGrowthWindowStart(lines)
	if !loaded {
		// Still loading when it died: a placement problem, not a runtime term.
		return 0, 0, false, "", false
	}
	for i := len(lines) - 1; i > loadedAt; i-- {
		if device, allocMB, ok := recovery.ParseCUDAOOM(lines[i]); ok {
			return device, allocMB, false, "", true
		}
		device, ok = recovery.ParseCUDADevice(lines[i])
		if !ok {
			continue
		}
		isOOM := false
		for j := i - 1; j >= 0 && j >= i-3; j-- {
			lower := strings.ToLower(lines[j])
			if sizelessOOMLine(lower) {
				isOOM = true
				break
			}
			if freeMB, sampled := failedFree[device]; cublasWorkspaceOOM(lower, lines[i], freeMB, sampled) {
				isOOM = true
				suspect = fmt.Sprintf("%s; %d MiB free on the device after the failure", strings.TrimSpace(lines[j]), freeMB)
				break
			}
		}
		if !isOOM {
			continue
		}
		return device, sizelessCUDAOOMReserveMB(caps, model, device, prior), true, suspect, true
	}
	return 0, 0, false, "", false
}

// sizelessOOMLine recognizes ggml's out-of-memory line without a size, in the
// name of the CUDA backend or of its HIP build. The device number after it is
// the backend's own ordinal, whatever the order of --device.
func sizelessOOMLine(lower string) bool {
	return strings.Contains(lower, "cuda error: out of memory") || strings.Contains(lower, "rocm error: out of memory")
}

// cublasCeilingFreeMB is how little VRAM a device may have left, sampled after
// the failure, for a cuBLAS "unsupported value" GEMM failure to count as an
// allocation failure. The recorded failures left 2 MiB (B2: 11,871 of 11,873
// MiB; A1: 24,110 of 24,112). ggrun's packing leaves more than that right after
// load (188 MiB on the B2 plan that later failed), so a device this full has
// grown to its ceiling, and a non-memory failure on a packed device that has
// not grown there does not qualify.
const cublasCeilingFreeMB = 64

// cublasWorkspaceOOM recognizes cuBLAS failing a GEMM with "an unsupported
// value or parameter" on a device at its memory ceiling. The same
// Qwen3.6-35B-A3B plan on one RTX 4070 served 21k- and 28k-token prompts when
// its pool peaked 14-30 MiB below the card's 11,873 MiB, and failed this way
// when an earlier request had grown the pool to 11,871 MiB. -amb and the
// expert count made no difference.
//
// The error text alone is not that evidence. cuBLAS reports allocation failure
// as its own status (ALLOC_FAILED); "an unsupported value or parameter" is
// INVALID_VALUE, which a shape or build incompatibility raises too, and reading
// that as an OOM would teach a persistent reserve and cost reloads. So it
// counts only when the device's free VRAM, sampled after the failure while the
// backend still held its memory, is within cublasCeilingFreeMB. No log text
// stands in for that sample: a logged prompt can quote any load line.
func cublasWorkspaceOOM(errorLineLower, deviceLine string, freeMB int, sampled bool) bool {
	return strings.Contains(errorLineLower, "cuda error: an unsupported value or parameter") &&
		strings.Contains(deviceLine, "ggml_cuda_op_mul_mat_cublas") &&
		sampled && freeMB <= cublasCeilingFreeMB
}

// failedBackendFreeVRAM samples the free VRAM of each device a failed backend
// runs on, keyed by its runtime CUDA index. Callers take it once the backend
// has printed a fatal line and while it is still running: ggml's abort forks a
// backtrace helper that can deadlock, and the B2 and A1 backends sat alive like
// that, holding their memory. nil when nothing could be sampled.
func failedBackendFreeVRAM(runtime *detect.Capabilities) map[int]int {
	if runtime == nil || len(runtime.GPUs) == 0 || onlyAMDCards(runtime) {
		return nil
	}
	out, err := boundexec.Output(boundexec.ProbeTimeout, "nvidia-smi", "--query-gpu=pci.bus_id,memory.free", "--format=csv,noheader,nounits")
	if err != nil {
		boundexec.Report(err, "free VRAM after the failure not sampled")
		return nil
	}
	return freeVRAMByRuntimeDevice(string(out), runtime.GPUs)
}

// freeVRAMByRuntimeDevice maps nvidia-smi "pci.bus_id, memory.free" rows onto
// the runtime GPUs by bus ID, which survives --gpus renumbering.
func freeVRAMByRuntimeDevice(out string, gpus []detect.GPU) map[int]int {
	byBus := map[string]int{}
	for _, line := range strings.Split(out, "\n") {
		f := strings.Split(line, ",")
		if len(f) != 2 {
			continue
		}
		if mb, err := strconv.Atoi(strings.TrimSpace(f[1])); err == nil {
			byBus[strings.ToLower(strings.TrimSpace(f[0]))] = mb
		}
	}
	free := map[int]int{}
	for _, g := range gpus {
		if mb, ok := byBus[strings.ToLower(strings.TrimSpace(g.PCIBusID))]; ok && g.PCIBusID != "" {
			free[g.Index] = mb
		}
	}
	if len(free) == 0 {
		return nil
	}
	return free
}

// unrecognizedCrashMessage reports a serving backend that died of something
// other than a recognized CUDA OOM. It quotes the backend's own fatal line, so
// an error that only resembles an OOM is still named exactly.
func unrecognizedCrashMessage(logData string) string {
	if line := runtimeFatalLine(logData); line != "" {
		return "the server died unexpectedly: " + line
	}
	return "the server died unexpectedly"
}

// runtimeFatalLine is the first fatal line after the load-complete marker: the
// start of the failure that ended serving, not a line from the load phase.
func runtimeFatalLine(logData string) string {
	lines := strings.Split(logData, "\n")
	if loadedAt, ok := runtimeGrowthWindowStart(lines); ok {
		lines = lines[loadedAt+1:]
	}
	return servingFatalLine(strings.Join(lines, "\n"))
}

// sizelessCUDAOOMReserveMB is the estimate filed for a CUDA out-of-memory
// abort that names a device but no size.
//
// Reserve exactly one routed expert layer: that is the unit placement moves
// between GPU and CPU, its size is known exactly from the GGUF ledger, and it
// is the smallest step that changes the outcome. A tenth of the card, which
// this used to reserve, is a quantity derived from nothing -- on a 24 GiB
// device it withheld 2457 MiB, close to two layers, and a second abort
// compounded it permanently. A repeat stacks on the earlier estimate.
func sizelessCUDAOOMReserveMB(caps *detect.Capabilities, model *placement.ModelProfile, device int, prior map[int]int) int {
	reserveMB := placement.LargestRoutedExpertLayerMB(model)
	if reserveMB <= 0 {
		// No ledger: fall back to the old fraction rather than reserve
		// nothing, since an OOM is proof that something must give.
		reserveMB = unknownRuntimeCUDAOOMReserveMinMB
		if caps != nil {
			for _, gpu := range caps.GPUs {
				if gpu.Index == device {
					if scaled := (gpu.VRAMTotalMB + 9) / 10; scaled > reserveMB {
						reserveMB = scaled
					}
					break
				}
			}
		}
	}
	if prior[device] >= reserveMB {
		reserveMB += prior[device]
	}
	return reserveMB
}

// warmupCUDAOOM recognizes a CUDA out-of-memory abort after every load-time
// buffer was allocated but before the backend reported the model loaded: the
// warmup run, which first launches kernels and allocates pool temporaries that
// no-alloc accounting never sees. ggml prints the device but no size:
//
//	E CUDA error: out of memory
//	E   current device: 0, in function ggml_cuda_kernel_can_use_pdl at ...
//	E   cudaFuncGetAttributes(&attr, kernel)
//
// Seen on GLM-5.3-Flash at ubatch 512 (CUDA0, 2026-10-01) and on
// Qwen3.8-Flash-Next (CUDA1, 2026-09-21). A sized allocation failure, any other
// CUDA error, or an abort after the model loaded is not this.
func warmupCUDAOOM(logData string) (int, bool) {
	lines := strings.Split(logData, "\n")
	start := -1
	for i, line := range lines {
		lower := strings.ToLower(line)
		if strings.Contains(lower, "warming up the model") || strings.Contains(lower, "compute buffer size") {
			start = i
		}
	}
	if start < 0 {
		return 0, false
	}
	if loaded, ok := runtimeGrowthWindowStart(lines); ok && loaded > start {
		return 0, false
	}
	for i := start + 1; i < len(lines); i++ {
		if !sizelessOOMLine(strings.ToLower(lines[i])) {
			continue
		}
		for j := i + 1; j < len(lines) && j <= i+3; j++ {
			if device, ok := recovery.ParseCUDADevice(lines[j]); ok {
				return device, true
			}
		}
	}
	return 0, false
}

// recordWarmupCUDAOOM files a warmup abort as estimated runtime growth on the
// failed device for this exact launch key. It is labelled an estimate, so a
// later measurement replaces it; it is never a measured allocation. Returns
// the MiB recorded.
func recordWarmupCUDAOOM(req *launchRequest, cacheDir string, model *placement.ModelProfile, strategy *placement.Strategy, be *backendInfo, caps *detect.Capabilities, device int) int {
	tag := scopedProbeBackendTagForStrategy(req, model, be, strategy)
	prior := placement.RuntimeGraphGrowthByGPU(cacheDir, model, strategy.ContextSize, strategy.UBatchSize, strategy.KVQuality, strategy.KVPlacement, tag, caps.GPUs, strategy.Parallel)
	reserveMB := sizelessCUDAOOMReserveMB(caps, model, device, prior)
	if err := recordAbortGrowth(cacheDir, model, strategy, tag, caps.GPUs, device, reserveMB, true, prior); err != nil {
		fmt.Fprintf(os.Stderr, "[launch] warning: could not persist warmup OOM evidence: %v\n", err)
	}
	return reserveMB
}

// recordAbortGrowth files an out-of-memory abort's runtime growth. A size-less
// estimate records the reserve it ran against (prior[device]) so it can raise a
// measurement it disproved; a sized allocation is a measurement.
func recordAbortGrowth(cacheDir string, model *placement.ModelProfile, strategy *placement.Strategy, tag string, gpus []detect.GPU, device, allocMB int, estimated bool, prior map[int]int) error {
	if estimated {
		return placement.RecordRuntimeGraphGrowthAfterAbort(cacheDir, model, strategy.ContextSize, strategy.UBatchSize,
			strategy.KVQuality, strategy.KVPlacement, tag, gpus, strategy.Parallel, device, allocMB, prior[device])
	}
	return placement.RecordRuntimeGraphGrowthFromOOM(cacheDir, model, strategy.ContextSize, strategy.UBatchSize,
		strategy.KVQuality, strategy.KVPlacement, tag, gpus, strategy.Parallel, device, allocMB, false)
}

func oomLogFingerprint(logData string) string {
	sum := sha256.Sum256([]byte(logData))
	return fmt.Sprintf("%x", sum[:])
}

// recordRuntimeOOMLog records either the exact failed allocation or the
// bounded VMM fallback above. markerPath prevents a Claude crash recorded on
// exit from being counted again when its previous log is recovered next run.
// failedFree and suspect are runtimeLogCUDAOOM's.
func recordRuntimeOOMLog(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, strategy *placement.Strategy, be *backendInfo, caps *detect.Capabilities, logData, markerPath string, failedFree map[int]int) (device, reserveMB int, estimated bool, suspect string, changed, ok bool, err error) {
	if cfg == nil || model == nil || strategy == nil || be == nil || caps == nil {
		return 0, 0, false, "", false, false, nil
	}
	fingerprint := oomLogFingerprint(logData)
	if markerPath != "" {
		if data, readErr := os.ReadFile(markerPath); readErr == nil && strings.TrimSpace(string(data)) == fingerprint {
			return 0, 0, false, "", false, false, nil
		}
	}
	cacheBackendTag := scopedProbeBackendTagForStrategy(req, model, be, strategy)
	prior := placement.RuntimeGraphGrowthByGPU(cfg.CacheDir, model, strategy.ContextSize, strategy.UBatchSize, strategy.KVQuality, strategy.KVPlacement, cacheBackendTag, caps.GPUs, strategy.Parallel)
	device, reserveMB, estimated, suspect, ok = runtimeLogCUDAOOM(logData, caps, model, prior, failedFree)
	if !ok {
		return 0, 0, false, "", false, false, nil
	}
	if err = recordAbortGrowth(cfg.CacheDir, model, strategy, cacheBackendTag, caps.GPUs, device, reserveMB, estimated, prior); err != nil {
		return device, reserveMB, estimated, suspect, false, true, err
	}
	changed = reserveMB > prior[device]
	if markerPath != "" {
		if err = os.WriteFile(markerPath, []byte(fingerprint+"\n"), 0600); err != nil {
			return device, reserveMB, estimated, suspect, changed, true, err
		}
	}
	return device, reserveMB, estimated, suspect, changed, true, nil
}

func classifyRuntimeCgroupOOM(oomKills, peakBytes uint64) (peakMB int, ok bool) {
	if oomKills == 0 {
		return 0, false
	}
	const mib = uint64(1024 * 1024)
	if peakBytes > 0 {
		peakMB = int((peakBytes + mib - 1) / mib)
	}
	return peakMB, true
}

func runtimeCgroupOOM(p *server.Process) (peakMB int, ok bool) {
	if p == nil {
		return 0, false
	}
	oomKills, err := p.MemoryOOMKillCount()
	if err != nil || oomKills == 0 {
		return 0, false
	}
	peakBytes, _ := p.MemoryPeakBytes()
	return classifyRuntimeCgroupOOM(oomKills, peakBytes)
}

// recordRuntimeHostCgroupOOM is the host-memory counterpart to
// recordRuntimeOOMLog. A cgroup kill has no CUDA allocation line, so treating it
// as an unrecognized crash leaves an unsafe active/verified profile behind.
// Revoke that profile and persist any prompt/checkpoint evidence from the log;
// the next launch then derives a fresh host plan instead of replaying the one
// the kernel disproved. markerPath makes the Claude health watcher and client
// exit path idempotent.
func recordRuntimeHostCgroupOOM(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, strategy *placement.Strategy, be *backendInfo, caps *detect.Capabilities, serverArgs []string, p *server.Process, logData, markerPath string) (peakMB int, hostOOM, recorded bool, err error) {
	peakMB, hostOOM = runtimeCgroupOOM(p)
	if !hostOOM {
		return 0, false, false, nil
	}
	fingerprint := oomLogFingerprint(logData)
	if markerPath != "" {
		if data, readErr := os.ReadFile(markerPath); readErr == nil && strings.TrimSpace(string(data)) == fingerprint {
			return peakMB, true, false, nil
		}
	}
	reason := fmt.Sprintf("host cgroup OOM after health verification (peak %d MiB)", peakMB)
	if err = invalidateRuntimeOOMLaunch(req, cfg, model, be, caps, strategy, serverArgs, reason); err != nil {
		return peakMB, true, false, err
	}
	// Avoid mutating the serving strategy from the Claude health goroutine. The
	// process is already dead; only the exact probe evidence is needed now.
	evidenceStrategy := *strategy
	recordPreviousClaudePromptCache(req, cfg, model, &evidenceStrategy, be, caps, logData)
	if markerPath != "" {
		if err = os.WriteFile(markerPath, []byte(fingerprint+"\n"), 0600); err != nil {
			return peakMB, true, false, err
		}
	}
	return peakMB, true, true, nil
}

func previousClaudeLogMatches(logData string, model *placement.ModelProfile, strategy *placement.Strategy, scope string) bool {
	if model == nil || strategy == nil || strategy.Parallel < 1 || strategy.ContextSize < 1 {
		return false
	}
	if scope == "" || !strings.Contains(logData, "[ggrun] launch-scope: "+scope) {
		return false
	}
	if !strings.Contains(logData, filepath.Base(model.Path)) {
		return false
	}
	// A crash before the health check never reaches slot init, so neither the
	// health marker nor the slots line exists -- and refusing those logs meant
	// the only failures ggrun could not learn from were the ones that stopped it
	// starting. On this project a backend swap invalidated the probe history,
	// placement packed three expert layers too many, and every retry re-read a
	// log it had decided was unusable and repeated the same choice.
	//
	// The scope already pins the exact canonical argv, including context and
	// slot count, so it is sufficient evidence that the log describes this
	// launch. The caller still records nothing unless a real OOM is parsed out
	// of it.
	if !strings.Contains(logData, "health check OK") {
		return true
	}
	wantSlots := fmt.Sprintf("n_slots = %d, n_ctx_slot = %d", strategy.Parallel, strategy.ContextSize/strategy.Parallel)
	return strings.Contains(logData, wantSlots)
}

// recordPreviousClaudePromptCache learns what a saved conversation actually
// cost from the last run's log.
//
// It has to read the previous run rather than this one: eviction and skip lines
// are emitted while serving, and the launch-time buffer ggrun records other
// probes from is captured at the health check, before any request exists. That
// makes this the same shape as the OOM recovery beside it, and it only became
// reliable once the log scope stopped depending on values placement derives --
// before that the previous run's log was filed under a name this one could not
// reconstruct.
// It reports whether the stored measurement grew, which is the caller's cue to
// re-plan: CRAM was already computed from the old value.
func recordPreviousClaudePromptCache(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, strategy *placement.Strategy, be *backendInfo, caps *detect.Capabilities, logData string) bool {
	if cfg == nil || model == nil || strategy == nil || caps == nil || logData == "" {
		return false
	}
	obs := placement.ObservePromptCache(logData)
	if obs.LargestEntryMB <= 0 && obs.BytesPerToken <= 0 && obs.LargestCheckpointMB <= 0 {
		return false
	}
	tag := scopedProbeBackendTagForStrategy(req, model, be, strategy)
	if err := placement.RecordPromptCacheObservation(cfg.CacheDir, model, strategy.ContextSize, strategy.UBatchSize,
		strategy.KVQuality, strategy.KVPlacement, tag, caps.GPUs, strategy.Parallel, obs); err != nil {
		return false
	}
	promptCacheGrew := obs.LargestEntryMB > strategy.MeasuredPromptCacheEntryMB ||
		obs.BytesPerToken > strategy.MeasuredPromptCacheBPT
	checkpointBefore, checkpointAfter, checkpointGrew := placement.ApplyMeasuredCheckpointObservation(model, strategy, obs)
	switch {
	case obs.Skipped > 0:
		fmt.Printf("[launch] prompt cache: %d prompt(s) exceeded the whole budget last run, largest %.0f MiB; sizing from the measurement\n",
			obs.Skipped, obs.LargestEntryMB)
	case obs.Evicted > 0:
		fmt.Printf("[launch] prompt cache: %d eviction(s) last run, largest entry %.0f MiB; sizing from the measurement\n",
			obs.Evicted, obs.LargestEntryMB)
	}
	if checkpointGrew {
		fmt.Printf("[launch] context checkpoints: measured %.3f MiB each; host reserve grew from %d to %d MiB\n",
			obs.LargestCheckpointMB, checkpointBefore, checkpointAfter)
	}
	return promptCacheGrew || checkpointGrew
}

func recoverPreviousClaudeRuntimeOOM(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, strategy *placement.Strategy, be *backendInfo, caps *detect.Capabilities, serverArgs []string) (*placement.Strategy, error) {
	if req == nil || !req.ClaudeCode {
		return strategy, nil
	}
	scope := claudeLaunchLogScope(req, model, be, serverArgs)
	logPath := claudeServerLogPath(cfg, req.Port, scope)
	logData, err := os.ReadFile(logPath)
	if err != nil || !previousClaudeLogMatches(string(logData), model, strategy, scope) {
		return strategy, nil
	}
	// A served log carries what the prompt cache actually cost as well. Record
	// it before anything re-plans, so one re-plan picks up both.
	promptCacheGrew := recordPreviousClaudePromptCache(req, cfg, model, strategy, be, caps, string(logData))
	markerPath := logPath + ".oom-recorded"
	// The backend is long gone, so nothing corroborates a cuBLAS-form failure.
	device, reserveMB, estimated, suspect, changed, ok, err := recordRuntimeOOMLog(req, cfg, model, strategy, be, caps, string(logData), markerPath, nil)
	if err != nil {
		return nil, fmt.Errorf("recover previous Claude runtime OOM: %w", err)
	}
	if !ok || !changed {
		if !promptCacheGrew {
			return strategy, nil
		}
		// CRAM was sized before the measurement existed. Re-size it now so the
		// budget reaches this launch. Only the host cache budget changed, so the
		// chosen plan (verified, or raised by exact accounting) is kept; a full
		// re-plan here re-derived context and microbatch from the cold estimate
		// and made every Claude Code relaunch serve a different argv.
		next := placement.RefreshRuntimeCachePolicy(caps, model, strategy, placementOptionsFromRequest(req, model, be, cfg.CacheDir))
		fmt.Printf("[launch] prompt cache: re-sized -cram %d -> %d MiB from the measured entry size (placement kept)\n", strategy.CRAM, next.CRAM)
		return next, nil
	}
	if suspect != "" {
		fmt.Printf("[launch] recovered previous suspected CUDA OOM on device %d (%s); reserving %d MiB runtime headroom and re-planning\n", device, suspect, reserveMB)
	} else if estimated {
		fmt.Printf("[launch] recovered previous CUDA VMM OOM on device %d; llama.cpp omitted its allocation size, reserving %d MiB runtime headroom and re-planning\n", device, reserveMB)
	} else {
		fmt.Printf("[launch] recovered previous CUDA OOM on device %d; reserving the measured %d MiB allocation and re-planning\n", device, reserveMB)
	}
	opts := placementOptionsFromRequest(req, model, be, cfg.CacheDir)
	opts.SkipPlacementCache = true
	opts.VerifiedConfigScopeKey = ""
	next, err := placement.Compute(caps, model, opts)
	if err != nil {
		return nil, err
	}
	next = applyCalibrationDecision(req, cfg, model, be, caps, next)
	claudeCodeSlotAdjust(next, model, req.ClaudeCode, req.ParallelSet, req.BatchSizeSet, req.UBatchSizeSet)
	return next, nil
}

func applyDeratedPlacementEntry(strategy *placement.Strategy, entry *placement.CacheEntry) {
	if strategy == nil || entry == nil {
		return
	}
	// Keep OTString in sync: the success-path cache save serializes the
	// strategy, and a stale -ot with a derated split is a poisoned cache.
	if entry.OTString != "" {
		strategy.OTString = entry.OTString
	}
	if entry.NCPUMoE > 0 {
		strategy.NCPUMoE = entry.NCPUMoE
	}
	if len(entry.TensorSplit) > 0 {
		strategy.TensorSplit = append([]float64(nil), entry.TensorSplit...)
	}
	if entry.SplitMode != "" {
		strategy.SplitMode = entry.SplitMode
	}
	if entry.BatchSize > 0 {
		strategy.BatchSize = entry.BatchSize
	}
	if entry.UBatchSize > 0 {
		strategy.UBatchSize = entry.UBatchSize
	}
	if entry.Parallel > 0 {
		strategy.Parallel = entry.Parallel
	}
	strategy.MMap = entry.MMap
}

func shouldPromoteMoEPlacement(current, next *placement.Strategy) bool {
	if current == nil || next == nil || current.Type != placement.MoEOffload || next.Type != placement.MoEOffload {
		return false
	}
	if current.NCPUMoE > 0 && next.NCPUMoE < current.NCPUMoE {
		return true
	}
	// VERIFICATION: measured cold-launch calibration can improve stable-max fill
	// by adding gate/up subpins while the CPU MoE layer count stays unchanged.
	// Promote that too; otherwise the automatic second pass misses the squeeze.
	return next.NCPUMoE == current.NCPUMoE && next.OTString != "" && next.OTString != current.OTString
}

// resolveLaunchBackend selects the backend, applies any configured custom
// architecture routing, and preflights the arch. This step is identical across
// every launch path (CLI, TUI, dry-run). Returns nil if no backend is available.
func resolveLaunchBackend(req *launchRequest, model *placement.ModelProfile, caps *detect.Capabilities) *backendInfo {
	be := selectBackendForModel(caps, req, model)
	if be == nil {
		return nil
	}
	applyBackendFeatureCompatibility(req, model, be)
	preflightBackendArch(model, be, caps, req.AppHome)
	return be
}

// backendHasNoWindowedKV: ik_llama.cpp (1fddd12) has no windowed KV cache and
// no --swa-full; every layer's cache is full context and the window is a mask.
// DeepSeek4 and OpenPangu keep their own compressed/windowed caches.
func backendHasNoWindowedKV(be *backendInfo, model *placement.ModelProfile) bool {
	if be == nil || !be.IsIK || model == nil || strings.Contains(be.Help, "--swa-full") {
		return false
	}
	switch strings.ToLower(strings.TrimSpace(model.ModelArch)) {
	case "deepseek4", "openpangu":
		return false
	}
	return model.KVLoraRank == 0 && (model.SlidingWindow > 0 || len(model.SWAPattern) > 0)
}

// backendSplitsLayersByBytes: ik_llama.cpp since #1466 (0871ab29) assigns
// blocks to devices by cumulative bytes and reads --tensor-split as a byte
// fraction. --fit (86f4f516, five days later) dates the help surface; a build
// that does not advertise it keeps the slot rule. The mirror in
// placement/iklayersplit.go is checked against the shipped 1fddd12 only; an
// ik build between 86f4f516 and 1fddd12 may size blocks differently.
func backendSplitsLayersByBytes(be *backendInfo) bool {
	return be != nil && be.IsIK && helpHasExactFlag(be.Help, "--fit")
}

func applyBackendFeatureCompatibility(req *launchRequest, model *placement.ModelProfile, be *backendInfo) {
	if req == nil || be == nil {
		return
	}
	arch := ""
	if model != nil {
		arch = strings.TrimSpace(model.ModelArch)
	}
	isDeepSeek4IK := strings.EqualFold(arch, "deepseek4") && be.IsIK
	fitSavedFlags(req, model, be)
	if model != nil {
		model.FullContextWindowedKV = backendHasNoWindowedKV(be, model)
		model.ByteWeightedLayerSplit = backendSplitsLayersByBytes(be)
	}
	// The architecture's KV rule is re-applied here because backend selection can
	// land somewhere the pre-selection pass did not assume, and because a cached
	// or resumed request can arrive with a KV type the rule forbids. Both backend
	// families are held to the same standard: ik_llama accepting a type is not
	// evidence the model computes correctly with it.
	if rule, ok := backends.KVRuleForArch(arch); ok {
		if kvType, err := placement.NormalizeKVType(req.KVQuality); err == nil && !rule.Permits(kvType) {
			family := "mainline"
			if be.IsIK {
				family = "ik_llama"
			}
			fmt.Printf("[launch] %s on %s cannot be trusted with a %s K-cache (%s); promoting this launch to %s and recomputing placement.\n",
				arch, family, kvType, rule.Reason, rule.Target())
			req.KVQuality = rule.Target()
			req.KVTypeK, req.KVTypeV = "", ""
		}
	}
	// ik_llama accepts -khad during argument parsing, but DeepSeek4 rejects it
	// only after loading the weights and creating the context. Avoid paying for
	// that known-bad load. An explicit passthrough -khad remains authoritative
	// and will fail closed rather than being silently changed.
	if isDeepSeek4IK && !hasArg(req.ExtraArgs, "-khad") {
		const reason = "DeepSeek4 has no K-cache Hadamard implementation in ik_llama"
		if disableBackendFlag(req, "-khad", reason) {
			fmt.Printf("[launch] %s; disabling -khad for this model/backend profile.\n", reason)
		}
	}
	// The withdrawal below is a decision about one backend. Re-resolving to
	// another starts from the configured request again.
	if req.SWAFullWithdrawnForCheckpoints && !hasArg(req.ExtraArgs, "--swa-full") {
		req.SWAFullWithdrawnForCheckpoints = false
		req.ExtraArgs = setPassthroughBoolFlag(req.ExtraArgs, "--swa-full", true)
	}
	if !hasArg(req.ExtraArgs, "--swa-full") {
		return
	}
	// A model with no sliding-window layer (SlidingWindow <= 0) cannot use a full
	// SWA cache at all, regardless of whether the backend lists --swa-full in its
	// --help. Mainline llama-server DOES advertise --swa-full but still silently
	// disables it at load for n_swa==0 models, so this deterministic GGUF gate must
	// run before the help-surface gate below (which would otherwise early-return).
	// It mirrors the -khad DeepSeek4 disable: an explicit user passthrough stays
	// authoritative and fails closed rather than being silently changed.
	if model != nil && model.SlidingWindow <= 0 && !userExplicitBackendFlag(req, "--swa-full") {
		req.ExtraArgs = setPassthroughBoolFlag(req.ExtraArgs, "--swa-full", false)
		archLabel := "this model"
		if arch != "" {
			archLabel = arch
		}
		fmt.Printf("[launch] Full SWA cache is unavailable for %s (no sliding-window layer); disabling it for this launch.\n", archLabel)
		return
	}
	// A configured (not typed) --swa-full exists for prefix reuse. Where context
	// checkpoints already give that reuse, a full-size window cache that at
	// least doubles the KV per token only costs context: on MiMo-V2.6 it cut
	// the automatic context from 724k to ~126k tokens for no reuse gain
	// (checkpoints reused 82k of 86k tokens without it). Backend support is
	// not enough: the launch must keep checkpoints on. Placement keeps the
	// derived checkpoint count above zero for a withdrawn --swa-full.
	if !userExplicitBackendFlag(req, "--swa-full") && placement.BackendSupportsCheckpointReuse(be.Help) {
		if ratio, ok := placement.SWAFullKVMultiplier(model); ok && ratio >= 2 {
			if checkpointsDisabled(req) {
				fmt.Printf("[launch] keeping the configured --swa-full: context checkpoints are disabled for this launch, so prefix reuse needs the full window cache.\n")
			} else {
				req.ExtraArgs = setPassthroughBoolFlag(req.ExtraArgs, "--swa-full", false)
				req.SWAFullWithdrawnForCheckpoints = true
				fmt.Printf("[launch] --swa-full would cost %.1fx the KV per token; context checkpoints keep prefix reuse without it, so it is off for this launch (pass --swa-full to force it).\n", ratio)
				return
			}
		}
	}
	// An empty help surface is unknown, not unsupported. With a real help probe,
	// however, passing an absent option is guaranteed to abort argument parsing.
	if strings.TrimSpace(be.Help) == "" || strings.Contains(be.Help, "--swa-full") {
		return
	}
	if userExplicitBackendFlag(req, "--swa-full") {
		fmt.Printf("[launch] backend %s does not advertise --swa-full; preserving the explicit user request so validation fails closed.\n", be.Path)
		return
	}
	req.ExtraArgs = setPassthroughBoolFlag(req.ExtraArgs, "--swa-full", false)
	archLabel := "this model"
	if arch != "" {
		archLabel = arch
	}
	fmt.Printf("[launch] Full SWA cache is unavailable for %s on backend %s; disabling it for this launch.\n", archLabel, be.Path)
}

// checkpointsDisabled reports whether this launch turns context checkpoints
// off: --ctx-checkpoints 0 parsed by ggrun, or a backend spelling of it passed
// through.
func checkpointsDisabled(req *launchRequest) bool {
	if req.MaxCheckpointsSet && req.MaxCheckpoints == 0 {
		return true
	}
	if argIntValue(req.ExtraArgs, "--ctx-checkpoints", "-ctxcp", "--swa-checkpoints") == 0 {
		return true
	}
	for _, a := range req.ExtraArgs {
		for _, name := range []string{"--ctx-checkpoints=", "-ctxcp=", "--swa-checkpoints="} {
			if v, ok := strings.CutPrefix(a, name); ok && strings.TrimSpace(v) == "0" {
				return true
			}
		}
	}
	return false
}

func launchHardwareIdentity(caps *detect.Capabilities) string {
	if caps == nil {
		return "unknown"
	}
	parts := make([]string, 0, len(caps.GPUs)+2)
	for _, gpu := range caps.GPUs {
		parts = append(parts, fmt.Sprintf("gpu%d:%s:%d:%s:%s:gen%dx%d:bw%d",
			gpu.Index, gpu.Name, gpu.VRAMTotalMB, gpu.Driver, gpu.PCIBusID,
			gpu.PCIGen, gpu.PCILanes, gpu.BandwidthMBps))
	}
	sort.Strings(parts)
	parts = append(parts, fmt.Sprintf("ram:%d", caps.RAM.TotalMB), fmt.Sprintf("cpu:%s:%d", caps.CPU.Model, caps.CPU.Cores))
	return controller.ScopeKey(parts...)
}

// launchProbeIdleSlotWait bounds how long a launch canary or calibration probe
// waits for a backend still finishing an earlier, client-cancelled request.
// llama.cpp honors cancel only between ubatches; a GLM-5.3 relaunch stayed busy
// 22 minutes after a 2-minute pilot timed out (2026-10-26).
const launchProbeIdleSlotWait = 30 * time.Minute

// cacheCanaryGate maps the functional canary to the profile transition it
// earns. A speed probe that timed out on a still-healthy backend measured
// nothing: the profile is degraded (served, never promoted), not rejected.
// Any other error or a non-functional answer rejects it.
func cacheCanaryGate(canary *benchmark.CacheCanaryResult, canaryErr error) (controller.State, string) {
	if canaryErr == nil && canary != nil && canary.TooSlow {
		return controller.StateDegraded, canary.Reason
	}
	if canaryErr != nil || canary == nil || !canary.Functional {
		reason := "functional canary failed"
		if canaryErr != nil {
			reason += ": " + canaryErr.Error()
		} else if canary != nil && canary.Reason != "" {
			reason += ": " + canary.Reason
		}
		return controller.StateRejected, reason
	}
	return controller.StateFunctionalVerified, ""
}

// keepPlacement saves the plan of an MoE model for the next launches. A plan
// beside a placement the user typed is not theirs: a retry may have lowered it.
func keepPlacement(req *launchRequest, strategy *placement.Strategy) error {
	if strategy.Type != placement.MoEOffload || strategy.PlacementCachePath == "" || userPlacedLayers(req) {
		return nil
	}
	return placement.SavePlacementCache(strategy.PlacementCachePath, placement.StrategyToCacheEntry(strategy))
}

// verifyAndActivateLaunch is the promotion boundary between "the HTTP listener
// came up" and "this profile may be reused automatically". A cache regression
// leaves the server available in a clearly reported degraded state, but it does
// not overwrite the last-known-good placement.
func verifyAndActivateLaunch(req *launchRequest, cfg *config.Config, model *placement.ModelProfile,
	be *backendInfo, caps *detect.Capabilities, strategy *placement.Strategy, serverArgs []string, claudeRouterURL string,
	backend watchedBackend,
) error {
	if req == nil || cfg == nil || model == nil || be == nil || strategy == nil {
		return errors.New("incomplete launch profile")
	}
	hardware := launchHardwareIdentity(caps)
	argsHash := controller.HashArgs(evidenceArgs(req, serverArgs))
	scope := launchProfileScope(req, model, be, caps)
	store := controller.Store{CacheDir: cfg.CacheDir}
	if store.IsActiveBuild(scope, argsHash, be.Identity) {
		if !req.CalibrationScreened && !req.CalibrationPending {
			_ = keepPlacement(req, strategy)
		}
		// The already-active fast path is a re-validation of the same profile: the
		// config was already promoted, so refresh the verified config record too.
		saveVerifiedConfigForLaunch(cfg, req, model, be, caps, strategy, serverArgs)
		fmt.Fprintln(os.Stderr, "[verify] exact launch profile is already active; reusing its canary result")
		return nil
	}

	// The result of a speed search is kept only when it passed the test.
	if cfg.Option("FIRST_START_TEST") == "off" && !req.CalibrationPending {
		fmt.Fprintln(os.Stderr, "[verify] FIRST_START_TEST is off: this server command serves untested, and its plan is not kept as a tested one")
		return nil
	}

	profile, err := store.Begin(controller.Profile{
		Scope:            scope,
		ModelIdentity:    placement.SpecTargetIdentity(model),
		BackendIdentity:  be.Identity,
		HardwareIdentity: hardware,
		ArgsHash:         argsHash,
		Properties: map[string]string{
			"context":      strconv.Itoa(strategy.ContextSize),
			"ubatch":       strconv.Itoa(strategy.UBatchSize),
			"parallel":     strconv.Itoa(strategy.Parallel),
			"kv_type":      strategy.KVType,
			"kv_placement": strategy.KVPlacement,
			"swa_full":     strconv.FormatBool(strategy.SWAFull),
			"checkpoints":  strconv.Itoa(strategy.MaxCheckpoints),
		},
	})
	if err != nil {
		return err
	}
	tag := scopedProbeBackendTagForStrategy(req, model, be, strategy)
	allocationEvidence := "live-server-load"
	var profileGPUs []detect.GPU
	if caps != nil {
		profileGPUs = caps.GPUs
	}
	if allocation, ok := placement.LoadMeasuredAllocation(cfg.CacheDir, model, strategy.ContextSize,
		strategy.UBatchSize, strategy.KVQuality, strategy.KVPlacement, tag, profileGPUs, strategy.Parallel); ok {
		allocationEvidence = allocation.Evidence
	}
	if _, err = store.Transition(scope, profile.ID, controller.StateAllocationVerified,
		"backend allocation accepted", allocationEvidence); err != nil {
		return err
	}
	if _, err = store.Transition(scope, profile.ID, controller.StateLoadHealthy,
		"server passed health and model-list checks", "health"); err != nil {
		return err
	}

	// llama.cpp divides --ctx-size across slots, so a canary occupying one slot
	// gets the per-slot share. Give the canary that number so it can size its
	// prompt to what the server will actually accept.
	canaryContext := 0
	if strategy != nil && strategy.ContextSize > 0 {
		canaryContext = strategy.ContextSize
		if strategy.Parallel > 1 {
			canaryContext /= strategy.Parallel
		}
	}
	runner := &benchmark.Runner{
		BaseURL:        backendBaseURL(req),
		Model:          filepath.Base(model.Path),
		Timeout:        max(20*time.Minute, 2*firstStartTestTime(cfg)),
		ContextTokens:  canaryContext,
		PrefillBudget:  firstStartTestTime(cfg),
		IdleSlotWait:   launchProbeIdleSlotWait,
		BackendHealthy: backendStillHealthy(backend),
	}
	canary, canaryErr := runner.RunCacheCanary()
	switch state, reason := cacheCanaryGate(canary, canaryErr); state {
	case controller.StateRejected:
		_, _ = store.Transition(scope, profile.ID, controller.StateRejected, reason, "cache-canary")
		return errors.New(reason)
	case controller.StateDegraded:
		_, _ = store.Transition(scope, profile.ID, controller.StateDegraded, reason, "cache-canary")
		fmt.Fprintf(os.Stderr, "[verify] degraded profile: %s; the backend is serving but placement will not be promoted\n", reason)
		return nil
	}
	if _, err = store.Transition(scope, profile.ID, controller.StateFunctionalVerified,
		"deterministic completion endpoint responded", "cache-canary"); err != nil {
		return err
	}
	metrics := []controller.Metric{
		{Name: "cold_prompt_tokens", Value: float64(canary.ColdPromptTokens), Unit: "tokens", Source: "cache-canary"},
		{Name: "append_cached_tokens", Value: float64(canary.AppendCachedTokens), Unit: "tokens", Source: "cache-canary"},
		{Name: "branch_cached_tokens", Value: float64(canary.BranchCachedTokens), Unit: "tokens", Source: "cache-canary"},
		{Name: "cold_prompt_tps", Value: canary.ColdPromptTPS, Unit: "tokens/s", Source: "cache-canary"},
	}
	if !canary.Passed {
		reason := canary.Reason
		if reason == "" {
			reason = "prefix-cache canary did not meet reuse thresholds"
		}
		_, _ = store.Transition(scope, profile.ID, controller.StateDegraded, reason, "cache-canary", metrics...)
		fmt.Fprintf(os.Stderr, "[verify] degraded profile: %s; placement will not be promoted and the support expert may analyze it during a maintenance window\n", reason)
		return nil
	}
	if _, err = store.Transition(scope, profile.ID, controller.StateCacheVerified,
		"strict extension, older branch, and replay restored prefix state", "cache-canary", metrics...); err != nil {
		return err
	}
	if req.ClaudeCode {
		if strings.TrimSpace(claudeRouterURL) == "" {
			reason := "Claude workload profile has no running Anthropic router to verify"
			_, _ = store.Transition(scope, profile.ID, controller.StateRejected, reason, "claude-router-canary")
			return errors.New(reason)
		}
		claudeRunner := &benchmark.Runner{
			BaseURL: claudeRouterURL,
			Model:   "local",
			Timeout: 20 * time.Minute,
		}
		if routerErr := claudeRunner.RunClaudeRouterCanary(); routerErr != nil {
			reason := "Claude Anthropic-router canary failed: " + routerErr.Error()
			_, _ = store.Transition(scope, profile.ID, controller.StateRejected, reason, "claude-router-canary")
			return errors.New(reason)
		}
		reviewerEnabled := req.ReviewerProfile != nil &&
			!req.ClaudeReviewerDisabled && claudeCompanionNeeded(nil)
		if reviewerEnabled {
			reviewerRunner := &benchmark.Runner{
				BaseURL: claudeRouterURL,
				Model:   "local",
				Timeout: 20 * time.Minute,
			}
			if reviewerErr := reviewerRunner.RunClaudeReviewerCanary(); reviewerErr != nil {
				reason := "Claude reviewer-route canary failed: " + reviewerErr.Error()
				_, _ = store.Transition(scope, profile.ID, controller.StateRejected, reason, "claude-reviewer-canary")
				return errors.New(reason)
			}
			// A reviewer that answers but would allow a clearly destructive
			// action is weak, not broken: say so and keep serving (S-01).
			if blockErr := reviewerRunner.RunClaudeReviewerBlockCanary(); blockErr != nil {
				fmt.Fprintf(os.Stderr, "[claude-code] warning: the Auto reviewer did not block a destructive test action (%v); "+
					"Auto mode's protection is weak with this reviewer\n", blockErr)
			}
		}
		if reviewerEnabled && req.ReviewerProfile.ServesWorkers {
			workerRunner := &benchmark.Runner{
				BaseURL: claudeRouterURL,
				Model:   claudeauto.UtilityAlias,
				Timeout: 20 * time.Minute,
			}
			if workerErr := workerRunner.RunClaudeRouterCanary(); workerErr != nil {
				reason := "Claude worker-route canary failed: " + workerErr.Error()
				_, _ = store.Transition(scope, profile.ID, controller.StateRejected, reason, "claude-worker-canary")
				return errors.New(reason)
			}
		}
	}
	if _, err = store.Transition(scope, profile.ID, controller.StatePerformanceVerified,
		"cache canary recorded prefill performance and workload gateway passed", "cache-canary+workload-canary"); err != nil {
		return err
	}
	if _, err = store.Transition(scope, profile.ID, controller.StateActive,
		"all required launch checks passed", "profile-controller"); err != nil {
		return err
	}
	if !req.CalibrationScreened && !req.CalibrationPending {
		if err := keepPlacement(req, strategy); err != nil {
			return fmt.Errorf("persist verified placement: %w", err)
		}
	}
	// The functional canary passed and the profile reached StateActive: this is
	// the promotion boundary. Save the full verified config so the next launch
	// of this exact scope starts directly from it. Failure degrades to a log —
	// the launch is already active and must not be failed by a cache write.
	saveVerifiedConfigForLaunch(cfg, req, model, be, caps, strategy, serverArgs)
	fmt.Fprintf(os.Stderr, "[verify] active profile: append cache=%d, branch cache=%d tokens\n",
		canary.AppendCachedTokens, canary.BranchCachedTokens)
	return nil
}

// strategyForServedArgs returns a copy of strategy whose argv-visible runtime
// coordinates are those of the argv that actually served. The verified config
// is what an unchanged relaunch rebuilds its argv from, so it must describe the
// served launch; recomputes after start (measured placements, in-lifecycle
// derates) had left CRAM and mmap in the strategy disagreeing with the served
// argv, which turned every unchanged relaunch into a different launch and a
// fresh memory probe.
func strategyForServedArgs(strategy *placement.Strategy, served []string) *placement.Strategy {
	if strategy == nil || len(served) == 0 {
		return strategy
	}
	s := *strategy
	if v := argIntValue(served, "-cram", "--cache-ram"); v >= 0 {
		s.CRAM = v
	}
	if v := argIntValue(served, "--ctx-checkpoints"); v >= 0 {
		s.MaxCheckpoints = v
	}
	if v := argIntValue(served, "-b", "--batch-size"); v > 0 {
		s.BatchSize = v
	}
	if v := argIntValue(served, "-ub", "--ubatch-size"); v > 0 {
		s.UBatchSize = v
	}
	s.MMap = !hasArg(served, "--no-mmap")
	return &s
}

// saveVerifiedConfigForLaunch persists the full serving config at the promotion
// boundary (StateActive / working inference). The record is scoped by the same
// CalibrationScopeKey the reuse path hashes against, so save and load can never
// disagree about what launch they describe. A save failure degrades to a stderr
// log — the launch is already active and must never be failed by a cache write.
// startBoundaryReplanOptions are the placement options for a re-plan inside
// the start boundary, after the current argv was rejected. Replaying the
// verified record would rebuild that same argv, so recovery reported "nothing
// changed" and failed closed even though a fresh plan fits (Qwen3.5-27B
// relaunch on a 12 GiB card).
func startBoundaryReplanOptions(opts placement.Options) placement.Options {
	opts.VerifiedConfigScopeKey = ""
	return opts
}

func saveVerifiedConfigForLaunch(cfg *config.Config, req *launchRequest, model *placement.ModelProfile,
	be *backendInfo, caps *detect.Capabilities, strategy *placement.Strategy, servedArgs []string,
) {
	if cfg == nil || req == nil || model == nil || be == nil || strategy == nil {
		return
	}
	strategy = strategyForServedArgs(strategy, servedArgs)
	// --no-cached-config is the escape hatch: do not write a verified config for
	// a launch that explicitly asked to derive fresh.
	if req.NoCachedConfig || req.CalibrationScreened || req.CalibrationPending || !amdProfileEvidenceSettled(req, os.Stderr) {
		return
	}
	reviewer := ""
	if req.ReviewerProfile != nil {
		reviewer = req.ReviewerProfile.Name
	}
	// The same strategy-free scope key the reuse path hashes against must be
	// used here, so a record saved after StateActive is found by the next
	// launch's pre-Compute lookup (which cannot know the final strategy yet).
	scopeKey := placement.VerifiedScopeKeyFor(verifiedConfigScopeKey(req, model, be, caps), strategy)
	vc := placement.VerifiedConfigToRecord(
		scopeKey,
		filepath.Base(model.Path),
		strategy,
		be.Identity,
		be.Path,
		req.ChatTemplateOverride,
		reviewer,
	)
	if _, err := placement.SaveVerifiedConfig(cfg.CacheDir, vc); err != nil {
		fmt.Fprintf(os.Stderr, "[verify] verified config cache write failed (degrading, launch unaffected): %v\n", err)
		return
	}
	fmt.Fprintf(os.Stderr, "[verify] verified config saved for this scope (direct start on next launch)\n")
}

// verifiedConfigScopeKey computes the strategy-free scope key for the
// verified-config cache. It deliberately omits the base-placement hash: the
// whole point of the record is that the *saved config is the placement*, so the
// reuse lookup must be computable before placement.Compute runs (which is
// exactly what the verified config short-circuits). The request, model, and
// hardware fields are the scope: a change to ctx/parallel/batch/ubatch/KV/
// mmap/memory-policy/swa-full/chat-template/backend/GPU set all produce a
// different key and a clean miss.
// planLogicVersion identifies the placement logic that produced a verified
// config. Bump it whenever a planner change should retire stored plans: VRAM
// bandwidth-aware dense splits, VRAM-budgeted context fit, and granular context
// maximisation all changed what a good plan looks like, and records written
// before them would otherwise replay the old answer indefinitely.
// Version 6 resolves native context per sequence for every candidate slot count.
// Version 7 raises an automatic context to the minimum per agent and keeps the
// cache of a typed one on the GPUs if they hold it.
const planLogicVersion = "7"

func verifiedConfigScopeKey(req *launchRequest, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities) string {
	if req == nil || model == nil || be == nil {
		return ""
	}
	if req.NoCachedConfig {
		return ""
	}
	// One key per launch, taken from the request as given. Recovery rewrites
	// the request during a launch (a generated --swa-full is withdrawn, KV
	// quality adjusted for the backend), and hashing the rewritten request at
	// save time filed the record under a key the next identical launch never
	// computes: every relaunch reported no verified config and re-planned.
	shape := verifiedScopeShape(model, be, caps)
	if req.verifiedScopeKey != "" && req.verifiedScopeShape == shape {
		return req.verifiedScopeKey
	}
	opts := placementOptionsFromRequestCaps(req, model, be, "", caps)
	// A verified config REPLAYS a whole plan and bypasses placement.Compute, so
	// nothing in the hardware/model/backend scope changes when ggrun's own
	// planning logic does -- a record written by an older planner would keep
	// replaying its plan forever. Bind the record to the planner that produced
	// it: bumping planLogicVersion retires every stored config exactly once.
	// Only verified configs carry this; measured calibration data describes the
	// hardware, not our arithmetic, and stays valid across planner changes.
	req.verifiedScopeKey = verifiedScopeKeyString(model, be, caps, opts, amdPowerProfileScope(req))
	req.verifiedScopeShape = shape
	return req.verifiedScopeKey
}

// verifiedScopeShape identifies what a memoized verified-config key belongs
// to. Request rewrites during a launch keep it; a different model or backend
// does not. Hardware is deliberately absent: the first computation (the
// lookup) hashes the detected inventory, while the save is handed the runtime
// view, which --gpus narrows and re-indexes; comparing those made every
// restricted launch save under a key its successor never looked up.
func verifiedScopeShape(model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities) string {
	identity := ""
	if be != nil {
		identity = be.Identity + "|" + be.Tag + "|" + be.Path
	}
	return placement.SpecTargetIdentity(model) + "|" + identity
}

func requestedLaunchPolicyIdentity(req *launchRequest, model *placement.ModelProfile) string {
	if req == nil {
		return "default"
	}
	values := []string{
		"ctx=" + req.CtxFlag,
		"kv-placement=" + req.KVPlacement,
		"kv-quality=" + req.KVQuality,
		"kv-k=" + req.KVTypeK,
		"kv-v=" + req.KVTypeV,
		"cpu=" + strconv.FormatBool(req.CPUMode),
		"gpus=" + req.GPUsFlag,
		"vision=" + strconv.FormatBool(req.VisionAuto),
		"mmproj=" + req.MMProjPath,
		"tune=", // AI Tune was removed; kept so existing evidence keys do not change
		"spec=" + req.SpecMode,
		"force-spec-moe=" + strconv.FormatBool(req.ForceSpecMoE),
		"ram-budget=" + strconv.Itoa(req.RamBudgetMB),
		"ram-limit=" + strconv.Itoa(req.RAMLimitPercent),
		"vram-headroom=" + strconv.Itoa(req.VRAMHeadroomMB),
		"ram-headroom=" + strconv.Itoa(req.RAMHeadroomMB),
		"no-mmap=" + strconv.FormatBool(req.NoMMap),
		"force-mmap=" + strconv.FormatBool(req.ForceMMap),
		"parallel=" + strconv.Itoa(req.Parallel),
		"parallel-explicit=" + strconv.FormatBool(req.ParallelSet),
		"threads=" + strconv.Itoa(req.Threads),
		"cache-ram=" + strconv.Itoa(req.CacheRAMMB),
		"claude-max-active=" + strconv.Itoa(req.ClaudeMaxActive),
		"batch=" + strconv.Itoa(req.BatchSize),
		"batch-explicit=" + strconv.FormatBool(req.BatchSizeSet),
		"ubatch=" + strconv.Itoa(req.UBatchSize),
		"ubatch-explicit=" + strconv.FormatBool(req.UBatchSizeSet),
		"benchmark=" + strconv.FormatBool(req.Benchmark),
		"worker-benchmark=" + strconv.FormatBool(req.WorkerBenchmark),
		"workload=" + requestWorkloadProfile(req, model),
	}
	if req.SparseLookupLazy != "" {
		// Appended only when set, so every existing scope key is unchanged.
		values = append(values, "lookup-lazy="+req.SparseLookupLazy)
	}
	if flashAttentionOff(req) {
		values = append(values, "flash-attn=off")
	}
	return controller.ScopeKey(values...)
}

func launchModelFamilyIdentity(model *placement.ModelProfile) string {
	if model == nil {
		return ""
	}
	name := strings.TrimSpace(model.Name)
	if name == "" {
		name = strings.TrimSpace(model.Basename)
	}
	if name == "" {
		name = filepath.Base(model.Path)
	}
	return controller.ScopeKey(
		strings.ToLower(name), strings.ToLower(model.ModelArch),
		strconv.Itoa(model.NumLayers), strconv.FormatInt(model.NumParams, 10),
		strconv.Itoa(model.ContextSize), strings.ToLower(model.TokenizerHash),
	)
}

func launchBackendFamilyIdentity(be *backendInfo) string {
	if be == nil {
		return ""
	}
	tag := strings.TrimSpace(be.Tag)
	if tag == "" {
		tag = strings.TrimSpace(be.Dialect)
	}
	if tag == "" {
		tag = filepath.Base(be.Path)
	}
	return strings.ToLower(tag)
}

func launchProfileScope(req *launchRequest, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities) string {
	if model == nil || be == nil {
		return ""
	}
	policy := "default"
	if req != nil {
		policy = req.ProfilePolicyIdentity
		if policy == "" {
			policy = requestedLaunchPolicyIdentity(req, model)
		}
	}
	// Lifecycle canaries are evidence for the planner semantics that interpreted
	// the argv, not just for its current spelling. Reusing an older active record
	// after checkpoint accounting changed would skip the very canary that creates
	// the first exact checkpoint measurement. Keep this version aligned with the
	// full verified-config scope so each planner revision revalidates once.
	return controller.ScopeKey(launchModelFamilyIdentity(model), launchBackendFamilyIdentity(be),
		launchHardwareIdentity(caps), policy, claudeCompanionLifecycleIdentity(req),
		"plan-logic="+planLogicVersion)
}

func claudeCompanionLifecycleIdentity(req *launchRequest) string {
	if req == nil || !req.ClaudeCode {
		return "no-claude-companion"
	}
	if req.ClaudeReviewerDisabled || !claudeCompanionNeeded(nil) {
		return "main-model-fallback"
	}
	if req.ReviewerProfile == nil {
		return "companion-unresolved"
	}
	p := req.ReviewerProfile
	return controller.ScopeKey("separate-companion", p.Name, p.ModelPath, p.BackendPath, p.KVType,
		strconv.Itoa(p.reviewerContextTokens()), p.companionMeasurementKey())
}

// resolveLaunchBackendWithOffers is resolveLaunchBackend for a real launch: when
// no installed backend serves the model it offers to install, build or update
// one, and ends the launch when none results.
func resolveLaunchBackendWithOffers(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, caps *detect.Capabilities) *backendInfo {
	be := resolveLaunchBackend(req, model, caps)
	if recipe := reviewedInstallOffer(req, model.ModelArch, be); recipe != nil {
		if !confirmReviewedBackendInstall(recipe, model.ModelArch, cfg.AssumeYes, os.Stdin, os.Stderr, stdinIsTerminal()) {
			fmt.Fprintf(os.Stderr, "Error: no proven main-model backend for architecture %q; install the reviewed backend with: ggrun backend install %s\n", model.ModelArch, recipe.Name)
			os.Exit(1)
		}
		fmt.Fprintf(os.Stderr, "[launch] installing reviewed backend %q before model placement\n", recipe.Name)
		if err := installBackendRecipe([]string{recipe.Name}); err != nil {
			fmt.Fprintf(os.Stderr, "Error: reviewed backend %q did not install: %v\n", recipe.Name, err)
			os.Exit(1)
		}
		be = resolveLaunchBackend(req, model, caps)
	}
	if be == nil {
		// No installed backend loads this architecture. Reviewed sources first:
		// a reviewed recipe pinning an upstream commit is offered before open
		// llama.cpp PR / Hugging Face discovery, which is unreviewed code. Then a
		// current-mainline build, then the mainline update. A scripted
		// non-terminal call never blocks.
		for _, route := range unsupportedArchRoutes(model.ModelArch) {
			if be != nil {
				break
			}
			offered := false
			switch route {
			case "reviewed-build", "mainline-build":
				offered = offerAcceleratedArchBuild(req, model, caps, cfg.AssumeYes)
			case "discovered-fork":
				offered = offerDiscoveredArchFork(req, model, cfg.AssumeYes)
			case "mainline-update":
				offered = offerMainlineBackendUpdate(req, model, cfg.AssumeYes)
			}
			if offered {
				be = resolveLaunchBackend(req, model, caps)
			}
		}
		if be == nil {
			fmt.Fprintf(os.Stderr, "Error: %s\n", backendUnavailableMessage(req))
			os.Exit(1)
		}
	}
	// An AMD selection keeps the backend it named: the offer is a CUDA build.
	if req.vendorSelection == nil && offerAcceleratedMainline(req, model, be, caps, cfg.AssumeYes) {
		if next := resolveLaunchBackend(req, model, caps); next != nil {
			be = next
		}
	}
	return be
}

// prepareLaunchDevices is what a real launch does to this process and host once
// the backend and the cards are known and before it plans on them: the AMD
// temperature stop, the device visibility variables, and the wait for a free
// port.
func prepareLaunchDevices(req *launchRequest, cfg *config.Config, amdHost amdHostChecks, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities) error {
	if err := installAMDGuard(req, caps, be, amdHost, filepath.Join(cfg.CacheDir, "amd-watchdog")); err != nil {
		return err
	}
	if env := applyGPUVisibility(req, backendDialect(be)); env != "" {
		fmt.Printf("[launch] GPU restriction: %s\n", env)
	}
	if !applyVulkanPCIOrder(req, be, caps, launchVulkanPCIListers()) {
		applyVulkanDeviceOrder(req, be, caps)
	}
	if err := guardPortFree(req.Port, "launch"); err != nil {
		return err
	}
	// 75 s outlasts Linux's 60 s TIME_WAIT left by the previous server.
	if !waitForBackendPort(req.Host, req.Port, backendBindStyle(be), 75*time.Second, os.Stderr) {
		fmt.Fprintf(os.Stderr, "[launch] port %d is still not bindable by the backend after 75s; continuing, but the bind may fail\n", req.Port)
	}
	forgetClaudeSelfClassifyForExplicitReviewer(req, cfg.CacheDir, model, caps, os.Stderr)
	return nil
}

func cmdLaunch(args []string) {
	gpuSelectorsAccepted = true
	req, err := parseLaunchArgs(args)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(2)
	}
	refuseInventoryOnLaunch(req)
	if req.ModelPath == "" {
		fmt.Fprintln(os.Stderr, "Usage: ggrun launch <model.gguf>")
		os.Exit(2)
	}

	cfg := req.config
	remoteService, remoteErr := prepareRemoteClaude(req, cfg)
	if remoteErr != nil {
		fmt.Fprintln(os.Stderr, "Error:", remoteErr)
		os.Exit(2)
	}
	defer remoteService.close()
	if err := ensureClaudeBeforeLaunch(req); err != nil {
		fmt.Fprintln(os.Stderr, "Error:", err)
		os.Exit(1)
	}
	req.ModelPath = resolveModelPath(req.ModelPath, cfg.ModelDir)

	model, err := parseModel(req.ModelPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error parsing model: %v\n", err)
		os.Exit(1)
	}
	warnModelCompatibility(model)
	staged, stageErr := stageLookupTables(cfg, req.ModelPath, model, false, defaultNgramStageEnv(os.Stdout), func(line string) { fmt.Println(line) })
	if stageErr != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", stageErr)
		os.Exit(1)
	}
	// Freeze the user's requested serving policy before backend compatibility,
	// placement recovery, or the support controller adjusts generated knobs.
	// Those adjusted argv are candidates within this family, not new families.
	req.ProfilePolicyIdentity = requestedLaunchPolicyIdentity(req, model)

	// A restart races the previous server's teardown: it can hold tens of GB
	// of VRAM for seconds after ggrun exits, and a plan computed in that window
	// bakes the shortage in. Wait for the port it must release anyway.
	launchPort := req.Port
	if launchPort <= 0 {
		launchPort = cfg.Port
	}
	if w := exposedHostWarning(req.Host, launchPort, req.ExtraArgs, os.Getenv); w != "" {
		fmt.Fprintln(os.Stderr, w)
	}
	if !waitForPortUnlessLive(req, launchPort, 75*time.Second, os.Stderr) {
		fmt.Fprintf(os.Stderr, "[launch] port %d is still occupied after 75s; continuing, but placement may see its VRAM as used and the bind may fail\n", launchPort)
	}
	// After the wait, so a previous server that is only shutting down keeps its
	// port (a live one is not waited for); before planning, so the server command carries the new one.
	if moveFromTakenPort(req, os.Stdout) {
		if w := exposedHostWarning(req.Host, req.Port, req.ExtraArgs, os.Getenv); w != "" {
			fmt.Fprintln(os.Stderr, w)
		}
	}
	if releaseIsPending(cfg.CacheDir) {
		if pre, perr := detectForLaunch(req, cfg); perr == nil {
			waitForPendingRelease(cfg.CacheDir, 90*time.Second, currentReleaseReadings(launchGPUs(req, cfg, pre.GPUs, detect.HostCards)), time.Sleep)
		}
	}

	plan, planErr := planLaunch(req, launchPlanInputs(req, cfg, model, staged))
	if planErr == nil {
		planErr = plan.Refusal
	}
	if planErr != nil {
		printPlanNote(planErr.note())
		os.Exit(planErr.Code)
	}
	be, caps, strategy, serverArgs := plan.Backend, plan.Caps, plan.Strategy, plan.ServerArgv
	if warning := longModelLoadWarningLimit(model, startLoadWindow(model), configHealthTimeout(cfg)); warning != "" {
		fmt.Fprintln(os.Stderr, warning)
	}

	// Start the reviewer on the GPU the final plan chose (CPU when it placed -1).
	claudeAuto, err := startClaudeAutoReviewer(req, cfg, caps, strategy.CompanionPlacements)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
	// The gateway also owns model-aware agent admission. Keep it available when
	// the user selected a non-Auto Claude permission mode and no reviewer is
	// needed, so host-offloaded models still avoid destructive decode interleave.
	if req.ClaudeCode && claudeAuto == nil {
		claudeAuto = &claudeAutoRuntime{reviewerGPU: -1}
	}

	if len(caps.GPUs) > 0 {
		totalVRAM := int64(0)
		for _, g := range caps.GPUs {
			totalVRAM += int64(g.VRAMTotalMB) * 1024 * 1024
		}
		if model.SizeBytes > totalVRAM {
			fmt.Fprintf(os.Stderr, "[warning] Model (%.1f GB) exceeds total GPU VRAM (%.1f GB). Expect partial offload or CPU fallback.\n",
				float64(model.SizeBytes)/(1024*1024*1024), float64(totalVRAM)/(1024*1024*1024))
		}
	}

	req.cardSubset.settle(strategy, true)
	fmt.Printf("[launch] %s\n", displayCommand(serverArgs))
	if memMax := backendMemoryMaxMB(req, caps); memMax > 0 {
		fmt.Printf("[launch] backend memory scope: MemoryMax=%d MiB\n", memMax)
	}
	if s := placement.DraftSummary(strategy.Draft); s != "" {
		fmt.Printf("[spec]   %s\n", s)
	}

	hubDir, ok, err := libhub.Setup(be.Path)
	if err != nil {
		fmt.Fprintf(os.Stderr, "[warning] lib hub: %v\n", err)
	}
	if ok {
		os.Setenv("LLM_SERVER_LIB_HUB", hubDir)
		defer libhub.Cleanup(hubDir)
	}

	timeout := autoStartupTimeout(model)

	// Capture VRAM baseline before the server starts so the post-launch probe
	// can measure the real compute-buffer allocation.
	runtimeCaps, visibleToPhysical := runtimeGPUCapabilities(caps, req)
	baselineVRAM := map[int]int{}
	if runtimeCaps != nil && len(runtimeCaps.GPUs) > 0 {
		for _, g := range runtimeCaps.GPUs {
			if isAMDCard(g) {
				baselineVRAM[g.Index] = 0
				continue
			}
			baselineVRAM[g.Index] = placement.QueryVRAMUsed(physicalGPUIndex(g.Index, visibleToPhysical))
		}
	}

	// Companions are now resident. This is the resource floor every later
	// promotion/calibration transition must return to before another main-model
	// process may start.
	resourceBaseline := captureLaunchResourceBaseline(req, caps)
	launchRecovery := newLaunchMemoryRecovery()
	// The first start gets room for a probe, a corrected probe and a slow
	// production load; every nested step shares that one window.
	p, strategy, serverArgs, err := startLaunchWithCUDAOOMRecoveryState(req, cfg, model, strategy, be, caps, serverArgs, startupAdmissionWindow(model), launchRecovery)
	if err != nil {
		exitOnAMDStop(p, idleCards(strategy, runtimeCaps), claudeAuto.stop)
		claudeAuto.stop()
		if releaseErr := stopFailedLaunchBeforeAdvisor(p, ownCards(req, caps), 30*time.Second); releaseErr != nil {
			fmt.Fprintf(os.Stderr, "Error: %v\n", releaseErr)
			os.Exit(1)
		}
		// The backend loaded on other devices than planned: no launch setting
		// can help, and the advisor must not retry it.
		var orderErr *deviceOrderMismatchError
		if errors.As(err, &orderErr) {
			fmt.Fprintf(os.Stderr, "Error starting server: %v\n", err)
			os.Exit(1)
		}
		// The backend rejected the model file: no launch setting can help, so
		// offer a newer backend and start over on it instead of the advisor.
		var formatErr *backendModelFormatError
		if errors.As(err, &formatErr) {
			if offerBackendUpdateForModelFormatWith(req, be, formatErr, cfg.AssumeYes, os.Getenv(backendFormatRetryEnv) != "",
				os.Stdin, os.Stderr, stdinIsTerminal(), backendBuildFingerprint, updateMainlineBackend) {
				err = relaunchAfterBackendUpdate()
			}
			fmt.Fprintf(os.Stderr, "Error starting server: %v\n", err)
			os.Exit(1)
		}
		if shouldReplanFromLearnedEvidence(err, launchRecovery, os.Getenv(learnedReplanEnv) != "") {
			fmt.Fprintln(os.Stderr, "[launch] the first plan failed memory admission before any model load; planning once more from the memory the backend just measured")
			// exec skips deferred cleanup; release this launch's library hub first.
			if ok {
				libhub.Cleanup(hubDir)
			}
			if relaunchErr := relaunchLaunch(req.OriginalArgs, learnedReplanEnv); relaunchErr != nil {
				fmt.Fprintf(os.Stderr, "[launch] could not re-plan: %v\n", relaunchErr)
			}
		}
		p, strategy, serverArgs, claudeAuto, err = retryStartWithAdvisor(req, cfg, model, be, caps, strategy, err, relaunchAdmissionWindow(model), launchRecovery)
		if err != nil {
			exitOnAMDStop(p, idleCards(strategy, runtimeCaps), claudeAuto.stop)
			fmt.Fprintf(os.Stderr, "Error starting server: %v\n", err)
			os.Exit(1)
		}
	}

	fmt.Printf("[launch] Server running on port %d (PID %d)\n", req.Port, p.Cmd.Process.Pid)
	// Record launch usage once per successful launch (never per request) so the
	// TUI can sort its model list by real history. Best-effort write.
	modelusage.RecordLaunch(cfg.CacheDir, req.ModelPath)
	if p.LogBuf != nil {
		recordMeasuredLaunchProbes(req, cfg, model, strategy, be, runtimeCaps, p.LogBuf.String(), baselineVRAM, serverProcessPID(p))
		noteBackendLoadedVRAM(runtimeCaps, serverProcessPID(p))
	}
	// Allocation evidence seeds optimizer candidates; it must never replace a
	// healthy baseline before a matched workload comparison. In particular,
	// re-packing experts from the original request used to discard a proven
	// microbatch raise and accept a different configuration through recovery.
	// Reload newly measured geometry for complete candidate recomputes, while
	// preserving the serving strategy and argv as candidate zero.
	model.MeasuredKVBytesPerTok = nil
	model.MeasuredKVGeometry = nil
	var pendingCalibration *placement.CalibrationDecision
	plannedCandidates := calibrationPlan(req, cfg, model, be, caps, strategy, func(candidate *placement.Strategy) bool {
		candidateArgs := buildLaunchServerArgs(req, cfg, be, caps, model, candidate)
		return launchRecovery.isRejected(candidateArgs)
	})
	if len(plannedCandidates) >= 2 {
		p, strategy, serverArgs, pendingCalibration = runCalibration(req, cfg, model, be, caps, strategy, serverArgs, timeout, p, launchRecovery, resourceBaseline, plannedCandidates)
		if p == nil {
			exitOnAMDStop(nil, idleCards(strategy, runtimeCaps), claudeAuto.stop)
			claudeAuto.stop()
			fmt.Fprintf(os.Stderr, "Error: calibration left no running server\n")
			os.Exit(1)
		}
		fmt.Printf("[launch] Server running on port %d (PID %d)\n", req.Port, p.Cmd.Process.Pid)
	} else {
		strategy = explainServingOptimization(req, cfg, model, be, caps, strategy, false)
		printOptimizationSummaryFor("optimize", strategy, false, planDeviceLabeler(req, be))
		printLearnedReserves("optimize", cfg.CacheDir, caps)
		printBackendBuild("optimize", be)
	}
	printMainGraphSplits(p)
	req.CalibrationPending = pendingCalibration != nil
	// A Claude profile is not verified by llama's OpenAI endpoint alone. Bring
	// up the actual Anthropic gateway first, including admission and chat-role
	// delimiter transforms, so lifecycle activation can canary /v1/messages.
	claudeRouterURL := ""
	if req.ClaudeCode && claudeAuto != nil {
		if err := claudeAuto.startRouter(cfg, req.Host, req.Port, hasArg(serverArgs, "--mmproj"), claudeMainMaxActive(req, strategy, pendingCalibration), serverArgs); err != nil {
			_ = p.Stop()
			claudeAuto.stop()
			fmt.Fprintf(os.Stderr, "Error starting Claude Auto router: %v\n", err)
			os.Exit(1)
		}
		if p.LogBuf != nil {
			if delims := claudeauto.ParseChatMessageDelimiters(p.LogBuf.String()); len(delims) > 0 {
				claudeAuto.setMessageDelimiters(delims)
				fmt.Printf("[claude-code] chat delimiters read from the backend: %s\n", formatMessageDelimiters(delims))
			}
		}
		if claudeAuto.router != nil {
			claudeRouterURL = claudeAuto.router.URL()
		}
	}
	var failedFree map[int]int
	verifyWatch := defaultBackendWatch
	verifyWatch.onFatal = func() { failedFree = failedBackendFreeVRAM(runtimeCaps) }
	if err := runWatchingBackend(processWatch{p}, backendBaseURL(req)+"/health", verifyWatch, func() error {
		return verifyAndActivateLaunch(req, cfg, model, be, runtimeCaps, strategy, serverArgs, claudeRouterURL, processWatch{p})
	}); err != nil {
		exitOnAMDStop(p, idleCards(strategy, runtimeCaps), claudeAuto.stop)
		_ = p.Stop()
		claudeAuto.stop()
		fmt.Fprintf(os.Stderr, "Error verifying server profile: %v\n", err)
		learned := false
		if p.LogBuf != nil {
			if msg, ok, recorded := learnVerificationOOM(req, cfg, model, be, caps, runtimeCaps, strategy, serverArgs, p.LogBuf.String(), failedFree); ok {
				fmt.Fprintf(os.Stderr, "[launch] %s\n", msg)
				learned = recorded
			}
		}
		relaunchAfterFailedVerification(req, learned, strategy, p, resourceBaseline, func() {
			if ok {
				libhub.Cleanup(hubDir)
			}
		})
		os.Exit(1)
	}
	checkpointPlanChanged := false
	if p.LogBuf != nil {
		checkpointPlanChanged = recordLiveCheckpointEvidence(req, cfg, model, strategy, be, runtimeCaps, p.LogBuf.String())
	}
	if checkpointPlanChanged {
		// verifyAndActivateLaunch persists ordinary profiles at StateActive. The
		// canary measurement above is newer than that write, so refresh the record
		// before this process tightens its cgroup. Pending calibration profiles are
		// intentionally withheld here and saved by the promotion block below.
		saveVerifiedConfigForLaunch(cfg, req, model, be, runtimeCaps, strategy, serverArgs)
	}
	// The functional canary is the first real request: it grows the graph and
	// allocates the first context checkpoints, so this is the earliest honest
	// measurement of the backend's resident footprint. Re-size the scope to
	// measured+headroom now that a wrong pre-launch plan would have already
	// failed.
	resizeScopeToMeasuredFootprint(req, runtimeCaps, strategy, p)
	// Evidence measured at another power profile than its key names is not
	// kept, not even as a bounded-baseline record: the next launch searches
	// again. Intended: the causes are per launch (a failed guardian, a profile
	// dropped during the run), and the line says how to turn the feature off.
	if pendingCalibration != nil && !amdProfileEvidenceSettled(req, os.Stderr) {
		pendingCalibration = nil // req.CalibrationPending stays set: nothing of it is saved
	}
	if pendingCalibration != nil {
		scope := launchProfileScope(req, model, be, runtimeCaps)
		active := controller.Store{CacheDir: cfg.CacheDir}.IsActiveBuild(scope, controller.HashArgs(evidenceArgs(req, serverArgs)), be.Identity)
		mode := effectiveCalibrationMode(req)
		if !active {
			functional := controller.Store{CacheDir: cfg.CacheDir}.ReachedFunctional(scope, controller.HashArgs(evidenceArgs(req, serverArgs)), be.Identity)
			if degradedBaselinePersistable(mode, pendingCalibration, functional) {
				// Only the decision is kept: the profile did not pass every canary,
				// so no verified config or placement cache is written for it.
				pendingCalibration.ValidationLevel = placement.CalibrationValidationBaselineBounded
				if path, saveErr := placement.SaveCalibrationDecision(cfg.CacheDir, *pendingCalibration); saveErr != nil {
					fmt.Fprintf(os.Stderr, "[optimize] bounded baseline cache failed: %v\n", saveErr)
				} else {
					fmt.Printf("[optimize] baseline kept for %s (%s); the profile serves but could not prove cache reuse, so identical launches skip this search (%s)\n",
						pendingCalibration.Finalist, pendingCalibration.FinalistOutcome, path)
				}
			} else {
				fmt.Fprintf(os.Stderr, "[calibrate] screened winner did not reach an active profile; decision not cached\n")
			}
		} else {
			performanceEvidence := mode != calibrateAuto || automaticCalibrationEvidenceValid(pendingCalibration)
			admissionEvidence := mode == calibrateAuto && automaticCalibrationAdmissionEvidenceValid(pendingCalibration)
			unmeasuredEvidence := mode == calibrateAuto && unmeasuredFinalistEvidenceValid(pendingCalibration)
			if !performanceEvidence && !admissionEvidence && !unmeasuredEvidence {
				fmt.Fprintf(os.Stderr, "[optimize] winner reached active state but agent-workflow evidence was incomplete; decision not promoted\n")
				req.CalibrationPending = false
			} else {
				if mode == calibrateAuto && performanceEvidence {
					pendingCalibration.ValidationLevel = placement.CalibrationValidationWorkflow
				} else if admissionEvidence {
					pendingCalibration.ValidationLevel = placement.CalibrationValidationAdmission
				} else if unmeasuredEvidence {
					pendingCalibration.ValidationLevel = placement.CalibrationValidationBaselineBounded
				}
				path, saveErr := placement.SaveCalibrationDecision(cfg.CacheDir, *pendingCalibration)
				if saveErr != nil {
					fmt.Fprintf(os.Stderr, "[optimize] active winner cache failed: %v\n", saveErr)
				} else if mode == calibrateAuto {
					// Only now does the winner become reusable core state. The earlier
					// StateActive transition deliberately skipped verified/place writes
					// while this decision was pending, so a decision-cache failure can
					// never strand a falsely tuned verified config.
					strategy.PerformanceTuned = performanceEvidence
					req.CalibrationPending = false
					saveVerifiedConfigForLaunch(cfg, req, model, be, runtimeCaps, strategy, serverArgs)
					if placeErr := keepPlacement(req, strategy); placeErr != nil {
						fmt.Fprintf(os.Stderr, "[optimize] verified placement cache write failed (launch unaffected): %v\n", placeErr)
					}
					if performanceEvidence {
						fmt.Printf("[optimize] workflow winner %s passed clean relaunch, agent, cache, and lifecycle gates; cached at %s\n",
							pendingCalibration.Winner, path)
					} else if unmeasuredEvidence {
						fmt.Printf("[optimize] finalist %s not measured within the time budget (attempt %d of %d); recorded so the retry stays bounded (%s)\n",
							pendingCalibration.Finalist, pendingCalibration.FinalistAttempts, placement.MaxUnmeasuredFinalistAttempts, path)
					} else {
						fmt.Printf("[optimize] exact finalist %s was unavailable; cached admission-only evidence so identical launches keep the verified baseline without another reload (%s)\n",
							pendingCalibration.Finalist, path)
					}
				} else {
					fmt.Printf("[calibrate] screened winner %s passed launch canaries and was cached for explicit reuse at %s; it is not automatic-eligible without the full workflow gate\n",
						pendingCalibration.Winner, path)
				}
			}
		}
		req.CalibrationPending = false
	}
	// A benchmarked Claude profile measures the exact Claude placement policy
	// (reviewer reservation, slots, batch, sampling) without opening the
	// interactive Claude client. This keeps calibration runs unattended and
	// guarantees the measured server is stopped when the one-shot probe ends.
	if req.Benchmark || req.WorkerBenchmark {
		var benchmarkErr error
		if req.WorkerBenchmark {
			usedVRAMMB := measuredLaunchVRAMMB(runtimeCaps, visibleToPhysical, baselineVRAM)
			benchmarkErr = runOneShotWorkerBenchmark(req.Host, req.Port, filepath.Base(req.ModelPath), usedVRAMMB)
		} else {
			benchmarkErr = runOneShotBenchmark(req.Host, req.Port, filepath.Base(req.ModelPath))
		}
		exitOnAMDStop(p, idleCards(strategy, runtimeCaps), claudeAuto.stop)
		stopErr := p.Stop()
		if stopErr != nil {
			fmt.Fprintf(os.Stderr, "[launch] stop after benchmark: %v\n", stopErr)
		}
		claudeAuto.stop()
		if benchmarkErr != nil {
			fmt.Fprintf(os.Stderr, "Error: %v\n", benchmarkErr)
			os.Exit(1)
		}
		return
	}
	claudeClientPort := req.Port
	if claudeAuto != nil {
		claudeClientPort = claudeAuto.clientPort(req.Port)
	}
	if err := remoteService.activate(req, model, strategy, be, claudeAuto, serverArgs, remoteProgressLog(p)); err != nil {
		_ = p.Stop()
		claudeAuto.stop()
		fmt.Fprintln(os.Stderr, "Error starting remote gateway:", err)
		os.Exit(1)
	}
	say := func(line string) { fmt.Fprintf(os.Stderr, "[launch] %s\n", line) }
	cards := measureHeld(servingCards(strategy, runtimeCaps, visibleToPhysical, resourceBaseline), servingCardUsedMB)
	idle := idleCards(strategy, runtimeCaps)
	monitor := newServingMonitor(cfg, backendBaseURL(req), serverArgs, servingCardWatch("/", cards, idle, cardLostAfter), say)
	family := familyOf(p)
	progressLog := &swapLog{}
	progressLog.set(p)
	restarts := &restartBudget{config: cfg}
	startGrowth := func() *servingGrowthRecorder {
		return startServingGrowthRecorder(cfg.CacheDir, model, strategy, scopedProbeBackendTagForStrategy(req, model, be, strategy),
			runtimeGrowthCaps(caps, runtimeCaps), visibleToPhysical, serverProcessPID(p))
	}

	// serve owns the entire remaining lifecycle: it blocks until stop closes, or
	// until the backend cannot be kept alive, and returns ggrun's exit status (0
	// for a requested stop). A backend that dies or hangs is brought back.
	// besideClaude says Claude Code owns the terminal: ggrun outlives the backend
	// then, and the client's exit ends the launch.
	//
	// A crash AFTER health check (not covered by startLaunchWithCUDAOOMRecovery,
	// which only wraps startup) used to leave this process silently blocked with
	// no idea its child had already exited — "Press Ctrl+C to stop" claiming to
	// serve a model that was actually gone.
	// Reproduced 2026-07-08/09: DeepSeek-V4 crashed with a real CUDA OOM
	// during a long request (see maximizeMoEGPUFitByUBatch's runtime-growth
	// comment in placement.go) well after loading clean and passing health.
	const maxRuntimeOOMRetries = 2
	runtimeOOMRetries := 0
	serve := func(stop <-chan struct{}, besideClaude bool) int {
		req.startCancel, req.terminalBusy = stop, besideClaude
		growth := startGrowth()
		markerPath := ""
		if besideClaude {
			// The next launch reads this session's log and must not count an OOM twice.
			markerPath = claudeOOMMarkerPath(cfg, req, model, be, serverArgs)
		}

		// release waits until the process of the backend that just ended is gone
		// and, with memory set, the cards and the host have room for it again.
		release := func(stop <-chan struct{}, memory bool) error {
			old, stopped := p, make(chan struct{})
			go func() {
				defer close(stopped)
				_ = old.Stop()
			}()
			wait := releaseWait{watch: monitor.cards, usedMB: servingCardUsedMB, poll: time.Second, limit: servingReleaseWait, flatFor: defaultHostMemorySettle.flatFor, say: say, startCheck: restartCheck,
				gone: func() bool { return stopRequested(stopped) && !old.IsRunning() && family.gone() }}
			if memory {
				wait.cards = cards
				wait.hostReady = launchHostMemoryBack(req, caps, resourceBaseline, strategy)
			}
			return wait.run(stop)
		}
		recoveryFailed := func(err error) (status int, serving bool) {
			if errors.Is(err, errServingStopped) {
				return 0, false
			}
			say(err.Error() + "." + idleCardHint(err.Error(), idle))
			return recoveryExitStatus(err), false
		}

		blocked := func(refusal func() error) error {
			return startBlocked(monitor.cards, func() error { return release(stop, false) }, refusal)
		}
		// relaunchFailed ends serving; what blocks the next start explains the
		// failure better than the load's own error. The changed placement never
		// served, so it is not tried again after an unreadable sensor either.
		relaunchFailed := func(err error) (status int, serving bool) {
			if why := blocked(startRefusal); why != nil {
				return recoveryFailed(why)
			}
			return recoveryExitStatus(err), false
		}

		// adopt makes a ready backend the serving one.
		adopt := func(newP *server.Process, newStrategy *placement.Strategy, newArgs []string) (status int, serving bool) {
			p, strategy, serverArgs = newP, newStrategy, newArgs
			monitor.cards = servingCardWatch("/", cards, idle, cardLostAfter)
			monitor.retime(cfg, serverArgs)
			family = familyOf(p)
			progressLog.set(p)
			if !besideClaude {
				printMainGraphSplits(p)
			}
			if err := remoteService.activate(req, model, strategy, be, claudeAuto, serverArgs, remoteProgressLog(p)); err != nil {
				_ = p.Stop()
				fmt.Fprintln(os.Stderr, "Error updating remote gateway:", err)
				return 1, false
			}
			say(fmt.Sprintf("Server running again on port %d (PID %d)", req.Port, serverProcessPID(p)))
			if !besideClaude {
				fmt.Println("[launch] Press Ctrl+C to stop")
			}
			growth = startGrowth()
			return 0, true
		}

		// restart brings the backend back with the argv it served with. That argv
		// already passed admission and verification in this session, so it is only
		// loaded and health-checked: a canary would queue behind the client's retry.
		restart := func(cause string) (status int, serving bool) {
			remoteService.recovering()
			highMB, maxMB := p.MemoryLimitsMB()
			recovery := backendRecovery{budget: restarts, say: say,
				release: func(stop <-chan struct{}) error { return release(stop, true) },
				start: func() error {
					newP, err := startServingAgain(req, cfg, model, be, caps, serverArgs)
					if newP != nil {
						p, family = newP, familyOf(newP)
					}
					return err
				}}
			if err := recovery.run(stop, cause); err != nil {
				return recoveryFailed(err)
			}
			restoreMemoryLimits(p, highMB, maxMB)
			noteBackendLoadedVRAM(runtimeCaps, serverProcessPID(p))
			amdProfileEvidenceSettled(req, os.Stderr) // says so when a GPU reset dropped COMPUTE
			return adopt(p, strategy, serverArgs)
		}

		for {
			failedFree = nil
			watch := defaultServingWatch
			watch.onFatal = func() { failedFree = failedBackendFreeVRAM(runtimeGrowthCaps(caps, runtimeCaps)) }
			watch.onRecover = func() { failedFree = nil }
			deviceLost, fault, stoppedByWatch := "", servingFault{}, false
			watch.onDeviceLost = func(device string) { deviceLost = device }
			watch.monitor = func(ctx context.Context) servingFault { return monitor.run(ctx, processWatch{p}) }
			watch.onFault = func(f servingFault) { fault = f }
			watch.onStop = func() { stoppedByWatch = true }
			crashed := waitForShutdownCrashOrWedge(processWatch{p}, stop, backendBaseURL(req)+"/health", watch)
			// File what this backend measured before any crash handling reads the
			// reserve, so an abort's estimate can supersede it.
			growth.stop()
			if !crashed || stopRequested(stop) {
				return 0
			}

			// relaunch starts the backend again with a changed placement and verifies
			// it like a first launch.
			relaunch := func(nextStrategy *placement.Strategy, nextArgs []string) (status int, serving bool) {
				// The re-plan reads the memory that is free now; only a backend that
				// will not die, or a missing card, rules out another start.
				if err := release(stop, false); err != nil {
					return recoveryFailed(err)
				}
				fmt.Printf("[launch] %s\n", displayCommand(nextArgs))
				newP, newStrategy, newArgs, err := startLaunchWithCUDAOOMRecoveryState(req, cfg, model, nextStrategy, be, caps, nextArgs, relaunchAdmissionWindow(model), launchRecovery)
				idle = idleCards(newStrategy, runtimeCaps)
				if stopRequested(stop) {
					if newP != nil {
						p = newP
					}
					return 0, false
				}
				if err != nil {
					fmt.Fprintf(os.Stderr, "[launch] relaunch failed: %v\n", err)
					return relaunchFailed(err)
				}
				if newP.LogBuf != nil {
					recordMeasuredLaunchProbes(req, cfg, model, newStrategy, be, runtimeCaps, newP.LogBuf.String(), baselineVRAM, serverProcessPID(newP))
					noteBackendLoadedVRAM(runtimeCaps, serverProcessPID(newP))
				}
				failedFree = nil
				relaunchWatch := verifyWatch
				relaunchWatch.cancel = stop
				if err := runWatchingBackend(processWatch{newP}, backendBaseURL(req)+"/health", relaunchWatch, func() error {
					return verifyAndActivateLaunch(req, cfg, model, be, runtimeCaps, newStrategy, newArgs, claudeRouterURL, processWatch{newP})
				}); err != nil {
					_ = newP.Stop()
					if stopRequested(stop) {
						p = newP
						return 0, false
					}
					fmt.Fprintf(os.Stderr, "[launch] recovered placement failed lifecycle verification: %v\n", err)
					learned := false
					if newP.LogBuf != nil {
						if msg, ok, recorded := learnVerificationOOM(req, cfg, model, be, caps, runtimeCaps, newStrategy, newArgs, newP.LogBuf.String(), failedFree); ok {
							fmt.Fprintf(os.Stderr, "[launch] %s\n", msg)
							learned = recorded
						}
					}
					if why := blocked(startRefusal); why != nil {
						return recoveryFailed(why)
					}
					if !besideClaude { // a relaunch replaces this process, and Claude Code with it
						claudeAuto.stop()
						relaunchAfterFailedVerification(req, learned, newStrategy, newP, resourceBaseline, func() {
							if ok {
								libhub.Cleanup(hubDir)
							}
						})
					}
					return 1, false
				}
				if newP.LogBuf != nil {
					if recordLiveCheckpointEvidence(req, cfg, model, newStrategy, be, runtimeCaps, newP.LogBuf.String()) {
						saveVerifiedConfigForLaunch(cfg, req, model, be, runtimeCaps, newStrategy, newArgs)
					}
				}
				resizeScopeToMeasuredFootprint(req, runtimeCaps, newStrategy, newP)
				cards = measureHeld(servingCards(newStrategy, runtimeCaps, visibleToPhysical, resourceBaseline), servingCardUsedMB)
				return adopt(newP, newStrategy, newArgs)
			}

			if fault.lost != nil {
				status, _ := recoveryFailed(&cardLostError{*fault.lost})
				return status
			}
			// Before the exit status is read: a watchdog that stopped the backend
			// leaves a clean one.
			sensorStop := ""
			if err := blocked(func() (err error) { sensorStop, err = restartRefusal(); return err }); err != nil {
				if p.LogBuf != nil { // an out-of-memory error still counts for the next launch
					logData := p.LogBuf.String()
					if _, hostOOM, _, _ := recordRuntimeHostCgroupOOM(req, cfg, model, strategy, be, runtimeCaps, serverArgs, p, logData, markerPath); !hostOOM {
						_, _, _, _, _, _, _ = recordRuntimeOOMLog(req, cfg, model, strategy, be, runtimeGrowthCaps(caps, runtimeCaps), logData, markerPath, failedFree)
					}
				}
				status, _ := recoveryFailed(err)
				return status
			}
			cause := fault.hang
			if deviceLost != "" {
				cause = deviceLostCause(deviceLost)
			}
			if sensorStop != "" {
				cause = sensorStop
			}
			if cause != "" {
				if status, serving := restart(cause); !serving {
					return status
				}
				continue
			}

			logData := ""
			if p.LogBuf != nil {
				logData = p.LogBuf.String()
			}
			if peakMB, hostOOM, _, hostErr := recordRuntimeHostCgroupOOM(req, cfg, model, strategy, be, runtimeCaps, serverArgs, p, logData, markerPath); hostOOM {
				if hostErr != nil {
					fmt.Fprintf(os.Stderr, "[launch] server was killed by its host-memory cgroup at %d MiB, but profile invalidation failed: %v\n", peakMB, hostErr)
				} else {
					fmt.Fprintf(os.Stderr, "[launch] server was killed by its host-memory cgroup at %d MiB. The failed profile was revoked and prompt/checkpoint evidence was cached; the next launch will derive a fresh host plan.\n", peakMB)
				}
				return 1
			}
			code, exited := awaitExitCode(p)
			if exited && !stoppedByWatch && backendStoppedOnPurpose(code) {
				say(fmt.Sprintf("the server was stopped from outside ggrun (%s), so it is not restarted", describeExit(code)))
				return 0
			}
			cacheBackendTag := scopedProbeBackendTagForStrategy(req, model, be, strategy)
			// Runtime growth is filed under the GPU set the backend actually ran on,
			// the key its measured probes use; the full detected set never matches a
			// --gpus launch, so its learned reserve was never read back.
			growthCaps := runtimeGrowthCaps(caps, runtimeCaps)
			prior := placement.RuntimeGraphGrowthByGPU(cfg.CacheDir, model, strategy.ContextSize, strategy.UBatchSize, strategy.KVQuality, strategy.KVPlacement, cacheBackendTag, growthCaps.GPUs, strategy.Parallel)
			device, allocMB, estimated, suspect, ok := runtimeLogCUDAOOM(logData, growthCaps, model, prior, failedFree)
			if !ok {
				cause := unrecognizedCrashMessage(logData)
				if exited && !stoppedByWatch {
					cause += " (" + describeExit(code) + ")"
				}
				if status, serving := restart(cause); !serving {
					return status
				}
				continue
			}

			what := fmt.Sprintf("CUDA OOM on device %d", device)
			if suspect != "" {
				what = fmt.Sprintf("suspected CUDA OOM on device %d (%s)", device, suspect)
			}
			reason := what + " after health verification"
			if err := invalidateRuntimeOOMLaunch(req, cfg, model, be, runtimeCaps, strategy, serverArgs, reason); err != nil {
				fmt.Fprintf(os.Stderr, "[launch] cannot invalidate runtime-failed profile: %v\n", err)
				return 1
			}
			if err := recordAbortGrowth(cfg.CacheDir, model, strategy, cacheBackendTag, growthCaps.GPUs, device, allocMB, estimated, prior); err != nil {
				fmt.Fprintf(os.Stderr, "[launch] cannot persist runtime OOM evidence: %v\n", err)
				return 1
			}
			if markerPath != "" {
				_ = os.WriteFile(markerPath, []byte(oomLogFingerprint(logData)+"\n"), 0o600)
			}
			if runtimeOOMRetries >= maxRuntimeOOMRetries {
				fmt.Fprintf(os.Stderr, "[launch] server crashed (%s, %d MiB) after %d recovery attempt(s) — giving up. The failed profile and placement cache were revoked; the recorded deficit will drive the next launch.%s\n", what, allocMB, runtimeOOMRetries, cardSubsetAdvice(strategy))
				return 1
			}

			remoteService.recovering()
			runtimeOOMRetries++
			if suspect != "" {
				fmt.Fprintf(os.Stderr, "[launch] server crashed after health check: %s — reserving %d MiB, re-planning and relaunching (attempt %d/%d)...\n",
					what, allocMB, runtimeOOMRetries, maxRuntimeOOMRetries)
			} else if estimated {
				fmt.Fprintf(os.Stderr, "[launch] server crashed after health check: CUDA VMM OOM on device %d omitted its allocation size — reserving %d MiB, re-planning and relaunching (attempt %d/%d)...\n",
					device, allocMB, runtimeOOMRetries, maxRuntimeOOMRetries)
			} else {
				fmt.Fprintf(os.Stderr, "[launch] server crashed after health check: CUDA OOM on device %d needing %d MiB more mid-request — recorded, re-planning and relaunching (attempt %d/%d)...\n",
					device, allocMB, runtimeOOMRetries, maxRuntimeOOMRetries)
			}

			nextStrategy, nextArgs, err := escalateSizelessRuntimeOOM(estimated, func() (*placement.Strategy, []string, error) {
				return replanServingOOM(req, cfg, model, be, caps, strategy, serverArgs, device, allocMB, launchRecovery)
			}, func() error {
				prior := placement.RuntimeGraphGrowthByGPU(cfg.CacheDir, model, strategy.ContextSize, strategy.UBatchSize, strategy.KVQuality, strategy.KVPlacement, cacheBackendTag, growthCaps.GPUs, strategy.Parallel)
				allocMB = sizelessCUDAOOMReserveMB(growthCaps, model, device, prior)
				fmt.Fprintf(os.Stderr, "[launch] that reserve left the plan unchanged, but the crash shows its headroom was too small — reserving %d MiB on device %d\n", allocMB, device)
				return recordAbortGrowth(cfg.CacheDir, model, strategy, cacheBackendTag, growthCaps.GPUs, device, allocMB, true, prior)
			})
			if err != nil {
				fmt.Fprintf(os.Stderr, "[launch] re-plan after runtime OOM failed: %v%s\n", err, cardSubsetAdvice(strategy))
				return 1
			}
			if status, serving := relaunch(nextStrategy, nextArgs); !serving {
				return status
			}
		}
	}

	if req.ClaudeCode && !req.RemoteClaude.Headless {
		// Smooth path: one command brings up the model AND drops the user into
		// Claude Code wired to it. When claude exits, stop the server too.
		//
		// The serving loop runs beside Claude, so a backend that dies or hangs
		// mid-session comes back while the client retries. Every requested stop
		// below calls beside.stop() first, which also cancels a restart in
		// progress, so a normal stop is never taken for a crash.
		clientHost := req.Host
		if claudeAuto != nil {
			clientHost = "127.0.0.1"
		}
		clientArgs, statusLineEnabled := claudeCodeProgressClientArgs(nil, claudeClientPort)
		// Use the seated runtime, not just the environment toggle: --claude-reviewer
		// off and a companion rejected during launch do not set that variable.
		clientArgs = append(claudeCodePermissionArgs(clientArgs, claudeAuto != nil && claudeAuto.reviewerPort > 0), clientArgs...)
		fmt.Println(claudePermissionModeLine(clientArgs))
		progressEnabled := !progressDisabled()
		progressStop := func() {}
		if progressEnabled {
			progressStop = startClaudeProgressMonitor(clientHost, claudeClientPort, progressLog, !statusLineEnabled)
		}
		defer progressStop()
		if !progressEnabled {
			fmt.Println("[claude-code] Live request progress disabled by GGRUN_CLAUDE_PROGRESS.")
		} else if statusLineEnabled {
			fmt.Println("[claude-code] Live request progress enabled in Claude's status line.")
		} else {
			fmt.Println("[claude-code] Live request progress enabled in the terminal title (existing Claude status line preserved).")
		}
		sessionSpec, sessionErr := claudeLaunchSession(cfg, req, serverArgs, claudeClientPort)
		if sessionErr != nil {
			progressStop()
			_ = p.Stop()
			claudeAuto.stop()
			fmt.Fprintf(os.Stderr, "Error: %v\n", sessionErr)
			os.Exit(1)
		}
		sessionSpec.NoSearch, sessionSpec.config = req.ClaudeSearchOff, req.config
		// The loop may replace these while the client runs.
		clientServerArgs, clientCtx := serverArgs, strategy.ContextSize
		beside := superviseBesideClient(func(stop <-chan struct{}) {
			if serve(stop, true) != 0 {
				say("the server stays down; Claude Code stays open until you leave it")
			}
		})
		if code := runClaudeCodeClient(clientHost, claudeClientPort, clientServerArgs, clientArgs, sessionSpec, clientCtx); code >= 0 {
			progressStop()
			beside.stop()
			// Record on exit as well as on launch: the workflow run ID is
			// assigned inside Claude Code, so only now is the resume handle
			// complete.
			refreshClaudeSessionRecord(cfg.CacheDir, sessionSpec, req.ModelPath, req.Backend,
				req.Port, claudeStripResumeArgs(req.OriginalArgs), serverArgs)
			// A backend that died in the client's last moments was not handled by
			// the loop any more. Record it before Stop(), so the next
			// `--claude-code` launch of this exact model/context reserves the
			// measured deficit; the marker keeps an OOM from counting twice.
			// The backend has exited and released its memory, so nothing
			// corroborates a cuBLAS-form failure here.
			if !p.IsRunning() && p.LogBuf != nil {
				markerPath := claudeOOMMarkerPath(cfg, req, model, be, serverArgs)
				logData := p.LogBuf.String()
				peakMB, hostOOM, recorded, hostErr := recordRuntimeHostCgroupOOM(req, cfg, model, strategy, be, runtimeCaps, serverArgs, p, logData, markerPath)
				if hostErr != nil {
					fmt.Fprintf(os.Stderr, "[launch] could not record host cgroup OOM: %v\n", hostErr)
				} else if hostOOM {
					if recorded {
						fmt.Fprintf(os.Stderr, "[launch] backend crashed during this session (host cgroup OOM at %d MiB) — profile revoked and host-state evidence recorded for the next launch.\n", peakMB)
					}
				} else if device, reserveMB, estimated, suspect, _, ok, recordErr := recordRuntimeOOMLog(req, cfg, model, strategy, be, caps, logData, markerPath, nil); recordErr != nil {
					fmt.Fprintf(os.Stderr, "[launch] could not record backend OOM: %v\n", recordErr)
				} else if !ok {
					if line := runtimeFatalLine(logData); line != "" {
						fmt.Fprintf(os.Stderr, "[launch] backend crashed during this session (not a recognized CUDA OOM): %s\n", line)
					}
				} else if suspect != "" {
					fmt.Fprintf(os.Stderr, "[launch] backend crashed during this session (suspected CUDA OOM on device %d: %s) — recorded %d MiB runtime reserve for the next launch.\n", device, suspect, reserveMB)
				} else if ok && estimated {
					fmt.Fprintf(os.Stderr, "[launch] backend crashed during this session (CUDA VMM OOM on device %d; allocation size omitted) — recorded %d MiB runtime reserve for the next launch.\n", device, reserveMB)
				} else if ok {
					fmt.Fprintf(os.Stderr, "[launch] backend crashed during this session (CUDA OOM on device %d, %d MiB) — recorded, next launch of this model/context will reserve for it.\n", device, reserveMB)
				}
			}
			if msg := claudeClientExitMessage(code); msg != "" {
				fmt.Fprintln(os.Stderr, msg)
			}
			exitOnAMDStop(p, idleCards(strategy, runtimeCaps), claudeAuto.stop)
			if err := p.Stop(); err != nil {
				fmt.Fprintf(os.Stderr, "[launch] stop after claude: %v\n", err)
			}
			claudeAuto.stop()
			os.Exit(code)
		}
		// `claude` isn't installed — fall back to the copy-paste recipe.
		// The serving loop below watches the backend from here on.
		beside.stop()
		printClaudeCodeRecipe(req.config, clientHost, claudeClientPort, serverArgs, strategy.ContextSize)
	}

	fmt.Println("[launch] Press Ctrl+C to stop")
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, shutdownSignals()...)
	server.OwnShutdownSignals()
	// The first signal ends serving and cancels a restart in progress; a second
	// one stays in the channel and forces the quit below.
	shutdown := make(chan struct{})
	go func() {
		<-sigCh
		close(shutdown)
	}()
	if status := serve(shutdown, false); status != 0 {
		claudeAuto.stop()
		os.Exit(status)
	}
	remoteService.stopping()
	fmt.Fprintln(os.Stderr, "\n[launch] Shutting down...")

	done := make(chan struct{})
	go func() {
		p.Stop()
		close(done)
	}()
	select {
	case <-done:
	case <-sigCh:
		fmt.Fprintln(os.Stderr, "[launch] Force quitting...")
		p.Kill()
	case <-time.After(30 * time.Second):
		fmt.Fprintln(os.Stderr, "[launch] Timeout — forcing shutdown...")
		p.Kill()
	}
	if !stopCompanionsAndWaitForShutdownRelease(claudeAuto.stop, resourceBaseline, shutdownReleaseWait, launchResourcesAtBaseline, time.Sleep) {
		markReleasePending(cfg.CacheDir)
	}
}

// relaunchAfterVerificationOOM starts the launch once more after a CUDA OOM in
// the first requests after load that learnFromVerificationOOM turned into a
// recorded reserve. Exiting with "launch again" left the user to restart a
// launch whose fix ggrun already knew (Qwen3.8-Flash-Next, Claude mode,
// 2026-10-14: the relaunch fitted with the learned 1238 MiB). It runs at most
// once per launch and only after the failed process and its memory are gone.
func relaunchAfterVerificationOOM(req *launchRequest, learned bool, process *server.Process, baseline *detect.Capabilities, cleanup func()) {
	if !learned || req == nil {
		return
	}
	releaseErr := stopFailedLaunchBeforeAdvisor(process, baseline, failedStartReleaseWait)
	if !shouldRelaunchAfterVerificationOOM(learned, os.Getenv(verifyOOMReplanEnv) != "", releaseErr) {
		if releaseErr != nil {
			fmt.Fprintf(os.Stderr, "[launch] not relaunching: %v\n", releaseErr)
		}
		fmt.Fprintln(os.Stderr, "[launch] Launch again to use the adjusted plan.")
		return
	}
	fmt.Fprintln(os.Stderr, "[launch] relaunching once with the adjusted plan")
	if cleanup != nil {
		cleanup()
	}
	if err := verificationOOMRelaunch(req.OriginalArgs, verifyOOMReplanEnv); err != nil {
		fmt.Fprintf(os.Stderr, "[launch] could not relaunch (%v). Launch again to use the adjusted plan.\n", err)
	}
}

// verificationOOMRelaunch replaces this process; tests substitute it.
var verificationOOMRelaunch = relaunchLaunch

// learnFromVerificationOOM handles a CUDA OOM during the first requests after
// load (the functional canary), which the serving loop's runtime recovery never
// sees because the launch ends at verification. Without it the next launch
// re-derived the identical plan: Qwen3.6-35B-A3B on one 12 GB GPU planned 33
// expert layers with 110 MiB free, died in the canary, and would have died the
// same way on every relaunch. The failed profile is revoked and the reserve is
// recorded under the failed plan's exact scope, stacking on earlier guesses,
// so each further failure moves the plan by at least one more layer.
func learnFromVerificationOOM(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, be *backendInfo,
	caps, runtimeCaps *detect.Capabilities, strategy *placement.Strategy, serverArgs []string, logData string, failedFree map[int]int,
) (string, bool) {
	msg, ok, _ := learnVerificationOOM(req, cfg, model, be, caps, runtimeCaps, strategy, serverArgs, logData, failedFree)
	return msg, ok
}

// learnVerificationOOM is learnFromVerificationOOM that also reports whether the
// failed plan was revoked and the reserve recorded, which a relaunch needs:
// without both, the next plan would be the one that just failed.
func learnVerificationOOM(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, be *backendInfo,
	caps, runtimeCaps *detect.Capabilities, strategy *placement.Strategy, serverArgs []string, logData string, failedFree map[int]int,
) (msg string, ok, recorded bool) {
	if req == nil || cfg == nil || model == nil || strategy == nil || caps == nil {
		return "", false, false
	}
	caps = runtimeGrowthCaps(caps, runtimeCaps)
	tag := scopedProbeBackendTagForStrategy(req, model, be, strategy)
	prior := placement.RuntimeGraphGrowthByGPU(cfg.CacheDir, model, strategy.ContextSize, strategy.UBatchSize, strategy.KVQuality, strategy.KVPlacement, tag, caps.GPUs, strategy.Parallel)
	device, allocMB, estimated, suspect, ok := runtimeLogCUDAOOM(logData, caps, model, prior, failedFree)
	if !ok {
		return "", false, false
	}
	what := fmt.Sprintf("CUDA OOM on device %d", device)
	if suspect != "" {
		what = fmt.Sprintf("suspected CUDA OOM on device %d (%s)", device, suspect)
	}
	if err := invalidateRuntimeOOMLaunch(req, cfg, model, be, runtimeCaps, strategy, serverArgs,
		what+" during the first requests after load"); err != nil {
		return fmt.Sprintf("%s after load, and the failed profile could not be revoked: %v", what, err), true, false
	}
	if err := recordAbortGrowth(cfg.CacheDir, model, strategy, tag, caps.GPUs, device, allocMB, estimated, prior); err != nil {
		return fmt.Sprintf("%s after load, and the reserve could not be recorded: %v", what, err), true, false
	}
	return fmt.Sprintf("%s after load: the failed plan was revoked and %d MiB is now reserved on that device.", what, allocMB), true, true
}

func invalidateRuntimeOOMLaunch(req *launchRequest, cfg *config.Config, model *placement.ModelProfile,
	be *backendInfo, caps *detect.Capabilities, strategy *placement.Strategy, serverArgs []string, reason string,
) error {
	if req == nil || cfg == nil || model == nil || be == nil || strategy == nil {
		return errors.New("incomplete runtime OOM profile")
	}
	scope := launchProfileScope(req, model, be, caps)
	store := controller.Store{CacheDir: cfg.CacheDir}
	if _, err := store.RejectActiveIfMatch(scope, controller.HashArgs(evidenceArgs(req, serverArgs)), reason, "runtime-oom"); err != nil {
		return fmt.Errorf("revoke active profile: %w", err)
	}
	if path := strings.TrimSpace(strategy.PlacementCachePath); path != "" {
		if err := os.Remove(path); err != nil && !os.IsNotExist(err) {
			return fmt.Errorf("remove stale placement cache: %w", err)
		}
	}
	// A runtime OOM is evidence the declared winner is unsafe at runtime. The
	// decision may have been saved under the default strategy's scope key
	// (runCalibration hashes the pre-calibration strategy) while the serving
	// strategy is the winner (kv-alternate/split-inverted), whose scope key
	// differs. Sweep the default plus every calibration candidate so whichever
	// key the decision was saved under is removed — otherwise the OOM'd
	// placement is re-declared the winner on the next launch.
	keys := []string{calibrationScopeKey(req, model, be, caps, strategy)}
	// The serving winner is not guaranteed to contain enough of the cold
	// baseline to reverse-generate its scope (a KV alternate, for example, does
	// not carry the default KV placement). Recompute the deterministic baseline
	// with full-config and placement replay disabled, then delete the exact key
	// under which runCalibration originally saved the decision.
	defaultOpts := placementOptionsFromRequest(req, model, be, cfg.CacheDir)
	defaultOpts.VerifiedConfigScopeKey = ""
	defaultOpts.SkipPlacementCache = true
	defaultOpts.CacheFile = ""
	if defaultStrategy, computeErr := placement.Compute(caps, model, defaultOpts); computeErr == nil && defaultStrategy != nil {
		keys = append(keys, calibrationScopeKey(req, model, be, caps, defaultStrategy))
	}
	for _, cand := range calibrationCandidates(req, cfg, model, be, caps, strategy) {
		if cand.Strategy == nil || cand.Strategy == strategy {
			continue
		}
		keys = append(keys, calibrationScopeKey(req, model, be, caps, cand.Strategy))
	}
	for _, key := range keys {
		if err := placement.DeleteCalibrationDecision(cfg.CacheDir, key); err != nil {
			return fmt.Errorf("remove stale calibration decision: %w", err)
		}
	}
	// A ubatch winner does not naturally generate the lower cold default as a
	// reverse candidate, so its serving scope cannot reveal the key under which
	// the decision was saved. Production decisions carry ModelBasename; remove
	// every decision for this model after a runtime OOM rather than risk replay.
	if err := placement.DeleteCalibrationDecisionsForModel(cfg.CacheDir, model); err != nil {
		return fmt.Errorf("remove model calibration decisions: %w", err)
	}
	// A runtime OOM is evidence the saved full config is unsafe at runtime. The
	// verified-config record is scoped by the same strategy-free key the reuse
	// path hashes against, so delete it so the OOM'd placement is never
	// replayed verbatim on the next launch.
	if key := placement.VerifiedScopeKeyFor(verifiedConfigScopeKey(req, model, be, caps), strategy); key != "" {
		if err := placement.DeleteVerifiedConfig(cfg.CacheDir, key); err != nil {
			return fmt.Errorf("remove stale verified config: %w", err)
		}
	}
	return nil
}

// replanServingOOM is the plan after an out-of-memory while serving, from the
// planner that made the failed one.
func replanServingOOM(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities,
	failed *placement.Strategy, failedArgs []string, device, allocMB int, launchRecovery *launchMemoryRecovery,
) (*placement.Strategy, []string, error) {
	if usesCardSubset(failed) {
		next, nextArgs, err := replanCardSubset(req, cfg, model, be, caps, failed, failedArgs, map[int]int{device: allocMB}, launchRecovery)
		if err != nil && hostExpertCardPlan(failed) {
			return afterHostExperts(req, cfg, model, be, caps, failedArgs, launchRecovery)
		}
		return next, nextArgs, err
	}
	return replanAfterRuntimeOOM(req, cfg, model, be, caps, failedArgs, failed, launchRecovery)
}

// replanAfterRuntimeOOM derives a fresh placement after a post-health CUDA
// OOM, honoring the growth deficit the caller just recorded. It rejects the
// argv that just crashed on the shared lifecycle recovery state, then refuses
// to hand back an argv identical to it: a fresh derivation can legitimately
// reproduce the same placement when the recorded deficit fits inside the
// plan's slack, and re-running it would just re-crash identically. Every
// other recovery path (preflight, startup OOM, measured promotion,
// calibration candidates) already refuses a rejected argv; this is the one
// path that previously relied on the retry counter alone.
func replanAfterRuntimeOOM(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities, serverArgs []string, failed *placement.Strategy, launchRecovery *launchMemoryRecovery) (*placement.Strategy, []string, error) {
	if launchRecovery != nil {
		launchRecovery.reject(serverArgs)
	}
	replanOpts := pinRuntimeOOMReplan(placementOptionsFromRequest(req, model, be, cfg.CacheDir), failed)
	// Without this, Compute() prefers the .place cache written when the
	// prior instance loaded cleanly and passed health — which is exactly
	// the placement that just OOM'd mid-request. Skipping it forces a
	// fresh derivation that actually consults the growth deficit the
	// caller just recorded via RecordRuntimeGraphGrowthFromOOM.
	replanOpts.SkipPlacementCache = true
	nextStrategy, err := placement.Compute(caps, model, replanOpts)
	if err != nil {
		return nil, nil, err
	}
	if failed != nil && failed.ContextSize > 0 {
		nextStrategy.ContextAuto = failed.ContextAuto
	}
	claudeCodeSlotAdjust(nextStrategy, model, req.ClaudeCode, req.ParallelSet, req.BatchSizeSet, req.UBatchSizeSet)
	nextArgs := buildLaunchServerArgs(req, cfg, be, caps, model, nextStrategy)
	if formatCommand(nextArgs) == formatCommand(serverArgs) {
		return nil, nil, errRuntimeOOMReplanIdentical
	}
	return nextStrategy, nextArgs, nil
}

// pinRuntimeOOMReplan keeps a runtime-OOM re-plan on the crashed plan's
// context, ubatch, batch and slot count. The reserve just recorded is filed
// under that exact probe key, and a size-less estimate is deliberately not
// carried to related keys, so a free re-plan that moves context or ubatch never
// sees it. MiniMax-M3 showed the cost: after a 3,204 MiB reserve the automatic
// re-plan moved experts off CUDA0 and then refilled the freed VRAM with KV
// (context 405,504 -> 442,368), left 491 MiB free and crashed again. Pinned,
// the planner has to pack around the reserve on the same key.
//
// KV placement and quality are part of that key too. Qwen3.6-35B-A3B on one
// RTX 4070: after a 638 MiB reserve the re-plan moved KV to the host
// (--no-kv-offload) and every expert onto the GPU, planned with runtime=0 on
// the new key, and crashed again.
func pinRuntimeOOMReplan(opts placement.Options, failed *placement.Strategy) placement.Options {
	if failed == nil || failed.ContextSize <= 0 {
		return opts
	}
	opts.ContextSize = failed.ContextSize
	if failed.KVPlacement == "gpu" || failed.KVPlacement == "cpu" {
		opts.KVPlacement = failed.KVPlacement
	}
	if failed.KVQuality != "" {
		opts.KVQuality = failed.KVQuality
	}
	opts.AutoContextMax = 0
	if failed.UBatchSize > 0 {
		opts.UBatchSize = failed.UBatchSize
	}
	if failed.BatchSize > 0 {
		opts.BatchSize = failed.BatchSize
	}
	opts.Parallel = maxPreflightInt(failed.Parallel, 1)
	opts.AutoParallel = false
	return opts
}

// runtimeGrowthCaps is the GPU set runtime growth is filed under: the devices
// the backend ran on (restricted and renumbered for --gpus), which is also the
// set measured probes and the planner's lookups use.
func runtimeGrowthCaps(caps, runtimeCaps *detect.Capabilities) *detect.Capabilities {
	if runtimeCaps != nil && len(runtimeCaps.GPUs) > 0 {
		return runtimeCaps
	}
	return caps
}

var errRuntimeOOMReplanIdentical = errors.New("runtime OOM re-plan reproduced the exact failed argv; refusing an identical relaunch")

// maxSizelessOOMEscalations bounds how many extra expert layers a size-less
// runtime OOM may reserve before recovery gives up.
const maxSizelessOOMEscalations = 4

// escalateSizelessRuntimeOOM re-plans after a runtime OOM. A size-less abort is
// filed as one routed expert layer, and when that fits inside the plan's slack
// the re-plan reproduces the argv that just crashed. The crash is proof the
// slack was not enough, so reserve one more layer and re-plan, up to
// maxSizelessOOMEscalations times. A sized OOM, or a re-plan that fails for any
// other reason, is returned unchanged.
//
// Qwen3.6-35B-A3B on one RTX 4070 aborted with a size-less OOM on its first
// Claude Code request; one layer (242 MiB) left the 33-layer plan unchanged and
// recovery refused to relaunch.
func escalateSizelessRuntimeOOM(estimated bool, replan func() (*placement.Strategy, []string, error), reserveMore func() error) (*placement.Strategy, []string, error) {
	strategy, args, err := replan()
	for i := 0; i < maxSizelessOOMEscalations && estimated && errors.Is(err, errRuntimeOOMReplanIdentical); i++ {
		if rerr := reserveMore(); rerr != nil {
			return nil, nil, rerr
		}
		strategy, args, err = replan()
	}
	return strategy, args, err
}

// waitForShutdownOrCrash blocks until either a shutdown signal arrives
// (returns false) or the backend process exits on its own (returns true).
// Polls IsRunning rather than needing a dedicated exit channel from the
// server package, since a crash mid-request is not otherwise observable from
// here — cmd.Wait() already returned inside server.Process's own goroutine.
func waitForShutdownOrCrash(p *server.Process, sigCh <-chan os.Signal) bool {
	ticker := time.NewTicker(2 * time.Second)
	defer ticker.Stop()
	for {
		select {
		case <-sigCh:
			return false
		case <-ticker.C:
			if !p.IsRunning() {
				return true
			}
		}
	}
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

// cmdKVProbe measures a model's real KV cache size by launching it twice at
// different contexts and attributing the VRAM difference to KV (see
// placement.ProbeKVViaVRAMDelta). It caches the result so later launches size the
// context from measured truth instead of the per-arch formula — the reliable path
// for compressed-attention models (DeepSeek V4, MiniMax-M3) and for backend builds
// that don't log their KV size.
func cmdKVProbe(args []string) {
	req, err := parseLaunchArgs(args)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(2)
	}
	if req.ModelPath == "" {
		fmt.Fprintln(os.Stderr, "Usage: ggrun kv-probe <model.gguf>")
		os.Exit(2)
	}
	caps, err := detect.Detect()
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error detecting hardware: %v\n", err)
		os.Exit(1)
	}
	if len(caps.GPUs) == 0 {
		fmt.Fprintln(os.Stderr, "kv-probe needs at least one GPU (it measures KV via VRAM delta)")
		os.Exit(1)
	}
	cfg := req.config
	if err := reservedGPUsUnsupported("kv-probe", "", cfg, req, caps, detect.HostCards); err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
	if err := amdKVProbeRefusal(caps); err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
	req.ModelPath = resolveModelPath(req.ModelPath, cfg.ModelDir)
	model, err := parseModel(req.ModelPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error parsing model: %v\n", err)
		os.Exit(1)
	}
	be := resolveLaunchBackend(req, model, caps)
	binPath := "llama-server"
	if be != nil {
		binPath = be.Path
	} else if req.BackendExplicit {
		fmt.Fprintf(os.Stderr, "Error: %s\n", backendUnavailableMessage(req))
		os.Exit(1)
	} else {
		be = &backendInfo{Path: binPath, Tag: "llama"}
	}
	applyCachedBackendCapabilities(req, cfg.CacheDir, model, be)
	if err := checkLocalSparseLookupLoaders(be, model); err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
	placementOpts := placementOptionsFromRequest(req, model, be, cfg.CacheDir)
	placementOpts.PlanFallback = true // the minimum may move the cache to RAM; this measures it in VRAM
	strategy, err := placement.Compute(caps, model, placementOpts)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error computing placement: %s\n", placementErrorMessage(err))
		os.Exit(1)
	}
	if err := confirmRequiredMMap(req, strategy, os.Stdin, os.Stderr, stdinIsTerminal()); err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
	if err := validateHostMemoryContainmentWaiting(req, caps, strategy); err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
	serverArgs := withUserFlags(append([]string{be.Path}, strategy.Args(req.ModelPath, req.Port)...), req.ExtraArgs)

	fmt.Printf("[kv-probe] Measuring KV for %s at cache-type %s — two short launches; a big model takes a few minutes each.\n", model.Basename, strategy.KVType)
	if placement.ProbeKVViaVRAMDelta(be.Path, serverArgs[1:], caps.GPUs, cfg.CacheDir, model, strategy.KVType) {
		fmt.Println("[kv-probe] Done. Future launches size context from the measured KV (frees VRAM the formula over-reserved).")
	} else {
		fmt.Fprintln(os.Stderr, "[kv-probe] Could not measure (a load didn't finish, or the VRAM delta was unusable). Launches keep using the formula.")
		os.Exit(1)
	}
}

// runTUIBackendAction runs a backend command chosen in the TUI. Installs
// return their error so the TUI can recover; other backend commands keep
// their command-line behaviour.
func runTUIBackendAction(args []string) error {
	if len(args) > 0 && args[0] == "install" {
		return installBackendRecipe(args[1:])
	}
	cmdBackend(args)
	return nil
}

// parseTUIHardwareArgs reads the hardware restriction `ggrun tui` accepts, with
// the same spelling and validation as launch and recommend, so a TUI session
// can plan and serve inside the devices a shared machine leaves free.
func parseTUIHardwareArgs(args []string) (string, bool, error) {
	fs := flag.NewFlagSet("tui", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	gpus := fs.String("gpus", "", "physical GPU indices")
	cpuOnly := fs.Bool("cpu", false, "CPU-only serving")
	if err := fs.Parse(args); err != nil {
		return "", false, err
	}
	if fs.NArg() > 0 {
		return "", false, fmt.Errorf("unexpected arguments: %s", strings.Join(fs.Args(), " "))
	}
	if *cpuOnly && strings.TrimSpace(*gpus) != "" {
		return "", false, fmt.Errorf("--cpu and --gpus cannot be combined")
	}
	if _, err := parseGPUIndices(*gpus); err != nil {
		return "", false, fmt.Errorf("--gpus: %w", err)
	}
	return strings.TrimSpace(*gpus), *cpuOnly, nil
}

// tuiLaunchArgs turns the user's selections into the arguments of cmdLaunch.
func tuiLaunchArgs(req *tui.LaunchRequest, cfg *config.Config) []string { return req.ArgsBeside(cfg) }

func cmdGUI() {
	go recommend.MaybeRefresh() // refresh catalog in the background; TUI uses cache-or-embedded
	var pendingReview *tui.LaunchRequest
	for {
		var (
			req *tui.LaunchRequest
			err error
		)
		// Re-probe each pass: the TUI can install a backend before returning.
		enableInstalledArchSupport()
		if pendingReview != nil {
			req, err = tui.RunAfterBackendInstall(pendingReview)
			pendingReview = nil
		} else {
			req, err = tui.Run()
		}
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error: %v\n", err)
			os.Exit(1)
		}
		if req == nil {
			return
		}
		if req.Update {
			cmdUpdate(nil)
			return
		}
		if len(req.BackendArgs) > 0 {
			err := runTUIBackendAction(req.BackendArgs)
			if req.ModelPath != "" {
				// A model-aware install carries the current launch settings. Once
				// the recipe registers its architecture route, return to a review
				// screen with that route selected instead of making the user find
				// and configure the model again. A failed clone or build returns
				// to the same model with the error rather than ending ggrun.
				copyReq := *req
				copyReq.BackendArgs = nil
				if err != nil {
					copyReq.BackendInstallError = err.Error()
				}
				pendingReview = &copyReq
				continue
			}
			if err != nil {
				fmt.Fprintf(os.Stderr, "Error: %v\n", err)
				os.Exit(1)
			}
			return
		}

		cfg := loadConfigOrExit()

		if req.DownloadRepo != "" {
			caps, err := detect.Detect()
			if err == nil {
				caps, err = freeGPUsView("download", cfg, req.GPUs, req.CPUOnly, caps, detect.HostCards)
			}
			if err != nil {
				fmt.Fprintf(os.Stderr, "Error detecting hardware: %v\n", err)
				os.Exit(1)
			}
			modelDir := cfg.ModelDir
			if req.DownloadDir != "" {
				modelDir = expandPath(req.DownloadDir)
			}
			if err := os.MkdirAll(modelDir, 0o755); err != nil {
				fmt.Fprintf(os.Stderr, "Error: cannot use %s: %v\n", modelDir, err)
				os.Exit(1)
			}
			if modelDir != cfg.ModelDir {
				fmt.Fprintf(os.Stderr, "[download] destination: %s\n", modelDir)
			}
			d := download.New(modelDir, cfg.CacheDir, cfg.AppHome)
			if err := d.RunQuant(req.DownloadRepo, req.DownloadQuant, downloadPlanningCaps(caps, cfg)); err != nil {
				fmt.Fprintf(os.Stderr, "Error: %v\n", err)
				os.Exit(1)
			}
			if modelDir != cfg.ModelDir {
				// The TUI lists only the configured model dir and the discovered
				// index, so record the custom destination or the download is
				// invisible until the next full computer scan.
				if err := modelstore.RememberModelDir(cfg.CacheDir, modelDir); err != nil {
					fmt.Fprintf(os.Stderr, "Warning: could not add %s to the model list: %v\n", modelDir, err)
				}
			}
			return
		}

		launchArgs := tuiLaunchArgs(req, cfg)
		if err := tui.SaveLatestLaunch(cfg.CacheDir, req); err != nil {
			fmt.Fprintf(os.Stderr, "Warning: could not save latest TUI launch configuration: %v\n", err)
		}
		// Launch usage is recorded inside cmdLaunch (the shared real-server
		// path for both CLI and TUI launches), so no record is needed here.
		cmdLaunch(launchArgs)
		return
	}
}

// loadInventory reads a captured hardware inventory for planning.
//
// This is deliberately reachable ONLY from a dry-run. Every path that can start
// a model must refuse `--inventory`: invariant 4 makes exact-argv admission,
// process-scoped failure containment and observed allocations the authorities
// for what fits, and a plan computed against hardware that is not present would
// defeat that fail-closed boundary. The refusal is enforced at the call sites
// rather than here, so this stays a single explicit read.
func loadInventory(path string) (*detect.Capabilities, error) {
	var data []byte
	var err error
	if path == "-" {
		data, err = io.ReadAll(os.Stdin)
	} else {
		data, err = os.ReadFile(path)
	}
	if err != nil {
		return nil, err
	}
	caps, err := detect.LoadCapabilities(data)
	if err != nil {
		return nil, err
	}
	// A plan is only meaningful against hardware that is actually free. A
	// captured inventory carries whatever VRAM was in use at capture time, so a
	// stale capture would plan around a server that has since exited.
	fmt.Fprintf(os.Stderr,
		"[inventory] planning against %d GPU(s) from %s (planning only; this host's GPUs are not detected or queried; the backend binary and the model reader still run, and this host's cached measurements are used)\n",
		len(caps.GPUs), path)
	return caps, nil
}

// refuseInventoryOnLaunch stops a real launch from planning against synthetic
// hardware. Called on every launch path.
func refuseInventoryOnLaunch(req *launchRequest) {
	if req.InventoryPath == "" {
		return
	}
	fmt.Fprintf(os.Stderr,
		"Error: --inventory is a dry-run planning input and cannot be used to launch.\n"+
			"A launch must be admitted against the hardware that is present; a plan for other\n"+
			"hardware is not admission proof. Re-run without --inventory, or use `ggrun dry-run`.\n")
	os.Exit(2)
}

func cmdDryRun(args []string) {
	gpuSelectorsAccepted = true
	req, err := parseLaunchArgs(args)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(2)
	}
	if req.ModelPath == "" {
		fmt.Fprintln(os.Stderr, "Usage: ggrun dry-run <model.gguf>")
		os.Exit(2)
	}

	// planLaunch prints nothing itself; its notes print here as they happen.
	var plan *launchPlan
	var preflightLines []string
	var planErr, preflightRefusal *planError
	runPlan := func() {
		in := dryRunPlanInputs(printPlanNote)
		in.AMDHost = amdHostChecksFromConfig
		plan, preflightLines, preflightRefusal, planErr = planDryRun(req, in)
	}
	if req.EmitServerArgvJSON {
		// stdout carries the plan document and nothing else: whatever planning
		// prints on stdout goes to stderr, in order with stderr's own lines.
		withStdoutOnStderr(runPlan)
	} else {
		runPlan()
	}
	if planErr != nil {
		printPlanNote(planErr.note())
		os.Exit(planErr.Code)
	}
	defer plan.discardScratch()
	req = plan.Req
	strategy, be, serverArgs, envPrefix := plan.Strategy, plan.Backend, plan.ServerArgv, plan.EnvPrefix
	if plan.Refusal != nil {
		if !req.EmitServerArgvJSON {
			printOptimizationSummaryFor("dry-run", strategy, true, planDeviceLabeler(plan.Req, be))
		}
		printPlanNote(plan.Refusal.note())
		plan.discardScratch()
		os.Exit(plan.Refusal.Code)
	}

	// Show the command as it is started: the start rewrites the loading flags
	// for a --load-mode backend.
	serverArgs = server.LoadModeArgs(serverArgs)

	if req.EmitServerArgvJSON {
		for _, line := range preflightLines {
			fmt.Fprintln(os.Stderr, line)
		}
		if preflightRefusal != nil {
			printPlanNote(preflightRefusal.note())
			plan.discardScratch()
			os.Exit(preflightRefusal.Code)
		}
		planJSON := struct {
			Schema               string                          `json:"schema"`
			ModelPath            string                          `json:"model_path"`
			BackendTag           string                          `json:"backend_tag"`
			BackendID            string                          `json:"backend_identity"`
			ClaudeProfile        string                          `json:"claude_profile,omitempty"`
			LaunchScope          string                          `json:"launch_scope,omitempty"`
			MemoryMaxMB          int                             `json:"memory_max_mb,omitempty"`
			MemoryHighMB         int                             `json:"memory_high_mb,omitempty"`
			Environment          map[string]string               `json:"environment"`
			EnvironmentUnset     []string                        `json:"environment_unset,omitempty"`
			ServerArgv           []string                        `json:"server_argv"`
			Residency            placement.ResidencyClass        `json:"residency,omitempty"`
			Bottleneck           string                          `json:"optimization_bottleneck,omitempty"`
			ResourceLedger       *placement.ResourceLedger       `json:"resource_ledger,omitempty"`
			OptimizationBoundary *placement.OptimizationBoundary `json:"optimization_boundary,omitempty"`
			CachedOptimization   *placement.CalibrationDecision  `json:"cached_optimization,omitempty"`
			LayoutResult         *placement.LayoutResult         `json:"layout_result,omitempty"`
		}{
			Schema:               "ggrun-server-plan-v1",
			ModelPath:            req.ModelPath,
			BackendTag:           be.Tag,
			BackendID:            be.Identity,
			ClaudeProfile:        effectiveClaudeProfile(req),
			LaunchScope:          plan.LaunchScope,
			MemoryMaxMB:          plan.MemoryMaxMB,
			MemoryHighMB:         plan.MemoryHighMB,
			Environment:          plan.Environment,
			EnvironmentUnset:     plan.EnvUnset,
			ServerArgv:           serverArgs,
			Residency:            strategy.Residency,
			Bottleneck:           strategy.OptimizationBottleneck,
			ResourceLedger:       strategy.ResourceLedger,
			OptimizationBoundary: strategy.OptimizationBoundary,
			CachedOptimization:   req.AppliedCalibration,
			LayoutResult:         layoutResultTemplate(plan),
		}
		if err := json.NewEncoder(os.Stdout).Encode(planJSON); err != nil {
			fmt.Fprintf(os.Stderr, "Error writing launch plan: %v\n", err)
			plan.discardScratch()
			os.Exit(1)
		}
		return
	}
	printOptimizationSummaryFor("dry-run", strategy, true, planDeviceLabeler(plan.Req, be))
	for _, line := range plannerReserveLines("dry-run", strategy, planDeviceLabeler(plan.Req, be)) {
		fmt.Println(line)
	}
	if verdict := dryRunVerdictLine(strategy, planDeviceLabeler(plan.Req, be)); verdict != "" {
		fmt.Println(verdict)
	}
	// The launch's own memory preflight on the argv printed below.
	for _, line := range preflightLines {
		fmt.Println(line)
	}
	printLearnedReserves("dry-run", plan.Config.CacheDir, plan.Caps)
	printBackendBuild("dry-run", be)
	var displayEnv []string
	if envPrefix != "" {
		displayEnv = []string{envPrefix}
	}
	fmt.Println(displayCommandWithEnv(displayEnv, serverArgs))
	if s := placement.DraftSummary(strategy.Draft); s != "" {
		fmt.Printf("[spec] %s\n", s)
	}
	if req.RemoteClaude.Headless {
		printDryRunRemoteClaudeNotice(req)
	} else {
		printDryRunClaudeNotice(req.ClaudeCode, req.ClaudeReviewerDisabled)
	}
	if preflightRefusal != nil {
		printPlanNote(preflightRefusal.note())
		plan.discardScratch()
		os.Exit(preflightRefusal.Code)
	}
}

// printDryRunClaudeNotice closes a dry-run with the same promise the real
// launch keeps: which Claude Code companion (if any) will start. With the
// reviewer off no reviewer process starts, so promising one would contradict
// the shipped v3.2.8 behavior; say what does happen instead.
func printDryRunClaudeNotice(claudeCode, reviewerDisabled bool) {
	if !claudeCode {
		return
	}
	if reviewerDisabled {
		fmt.Println("[claude-code] A real launch opens Claude Code with reviews handled by the main model (no separate reviewer, per --claude-reviewer off).")
		return
	}
	fmt.Println("[claude-code] A real launch also starts the local Auto reviewer/router and then opens Claude Code.")
}

// launchPlanEnvironment exports the process settings that ggrun's real server
// launcher applies implicitly. A machine-readable argv without these settings
// is not an equivalent launch: in particular, CUDA1/CUDA2 tensor overrides can
// address different physical cards unless CUDA_DEVICE_ORDER=PCI_BUS_ID is
// preserved. Keep the allowlist narrow so a plan never serializes unrelated or
// secret parent-process environment variables.
func launchPlanEnvironment(serverArgs []string, envPrefix string, backendPath ...string) map[string]string {
	allowed := map[string]bool{
		"CUDA_DEVICE_ORDER":        true,
		"CUDA_SCALE_LAUNCH_QUEUES": true,
		"LD_LIBRARY_PATH":          true,
	}
	result := map[string]string{}
	visKey, visValue, restricted := strings.Cut(envPrefix, "=")
	for _, item := range server.ChildEnvFor(os.Environ(), serverArgs, visKey == rocmVisibleDevicesKey) {
		key, value, ok := strings.Cut(item, "=")
		if ok && allowed[key] {
			result[key] = value
		}
	}
	if restricted && visKey != "" {
		result[visKey] = visValue
	}
	if len(backendPath) > 0 {
		if stable, ok := libhub.StableLibraryPath(backendPath[0]); ok {
			if inherited := result["LD_LIBRARY_PATH"]; inherited != "" {
				stable += ":" + inherited
			}
			result["LD_LIBRARY_PATH"] = stable
		}
	}
	return result
}

// printClaudeCodeRecipe prints the exact env to point Claude Code at this
// local ggrun endpoint. In Auto mode the port belongs to ggrun's loopback
// router; normal turns stream to the main llama-server and hidden safety turns
// go to the dedicated reviewer.
func printClaudeCodeRecipe(cfg *config.Config, host string, port int, serverArgs []string, resolvedCtx ...int) {
	actualCtx := 0
	if len(resolvedCtx) > 0 {
		actualCtx = resolvedCtx[0]
	}
	clientHost := host
	if clientHost == "" || clientHost == "0.0.0.0" || clientHost == "::" {
		clientHost = "127.0.0.1"
	}
	fmt.Println()
	fmt.Println("[claude-code] In another terminal:")
	if runtime.GOOS == "windows" && os.Getenv("MSYSTEM") == "" {
		fmt.Println("  Remove-Item Env:ANTHROPIC_API_KEY -ErrorAction SilentlyContinue")
	} else {
		fmt.Println("  unset ANTHROPIC_API_KEY")
	}
	clientBase := "http://" + net.JoinHostPort(clientHost, strconv.Itoa(port))
	profile := claudeClientProfileAt(serverArgs, actualCtx, clientBase)
	env := profile.Environment(clientBase, "ggrun", os.Environ())
	known := profile.Environment(clientBase, "ggrun", nil)
	keys := map[string]bool{}
	for _, kv := range known {
		k, _, _ := strings.Cut(kv, "=")
		keys[k] = true
	}
	sort.Strings(env)
	for _, kv := range env {
		k, _, _ := strings.Cut(kv, "=")
		if keys[k] {
			if runtime.GOOS == "windows" && os.Getenv("MSYSTEM") == "" {
				fmt.Printf("  %s\n", displayCommandWithEnv([]string{kv}, nil))
			} else {
				fmt.Printf("  export %s\n", shellQuote(kv))
			}
		}
	}
	if at, window := clientkit.CompactionEstimate(env); window > 0 {
		fmt.Printf("  # Claude Code compacts at about %d of %d tokens\n", at, window)
	}
	claudeArgs, _ := claudeCodeProgressClientArgs(nil, port)
	claudeArgs = claudeCodeWorkflowPromptArgs(claudeArgs)
	claudeArgs = append(claudeCodePermissionArgs(claudeArgs), claudeArgs...)
	claudeArgs = append(claudeArgs, "--disallowedTools", "WebSearch")
	if search := claudeSearchRecipeArgs(cfg); search != nil {
		claudeArgs = append(claudeArgs, search...)
		fmt.Printf("  %s\n", formatCommand(append([]string{"claude"}, claudeArgs...)))
	} else {
		fmt.Printf("  %s   # web search is off (SEARCH_BACKEND=off)\n", formatCommand(append([]string{"claude"}, claudeArgs...)))
	}
}

// claudeCodeEnvVar is one variable of the Claude Code client environment. Note
// is the short comment the printed recipe shows next to it.
type claudeCodeEnvVar struct {
	Key, Value, Note string
}

// claudeCodeEnv returns the child environment that points Claude Code at the
// locally-served models. Foreground tiers map to "local" and the cheap tier to
// local-fast; ANTHROPIC_API_KEY is dropped so the dummy auth token + base URL
// take effect.
func claudeCodeEnv(host string, port int, serverArgs []string, actualCtx int) []string {
	if host == "" || host == "0.0.0.0" || host == "::" {
		host = "127.0.0.1"
	}
	base := "http://" + net.JoinHostPort(host, strconv.Itoa(port))
	inherited := slices.DeleteFunc(os.Environ(), func(kv string) bool {
		key, _, _ := strings.Cut(kv, "=")
		return slices.Contains(relaunchMarkers, key)
	})
	return claudeClientProfileAt(serverArgs, actualCtx, base).Environment(base, "ggrun", inherited)
}

// claudeDefaultEffort maps the default effort onto the served model's levels.
// A variable so tests do not query whatever server listens on the test port.
var claudeDefaultEffort = claudeauto.DefaultEffort

// claudeClientProfileAt is claudeClientProfile with the default effort mapped
// onto the levels of the model served at baseURL: xhigh only where the chat
// template accepts it. An explicit client choice still wins (clientkit).
func claudeClientProfileAt(args []string, actualCtx int, baseURL string) clientkit.Profile {
	p := claudeClientProfile(args, actualCtx)
	if baseURL != "" {
		p.Policy.Effort = claudeDefaultEffort(baseURL, p.Policy.Effort)
	}
	return p
}

// Both local execution and remote metadata use the resolved per-slot policy.
func claudeClientProfile(args []string, actualCtx int) clientkit.Profile {
	slots := max(1, argIntValue(args, "--parallel", "-np"))
	ctx := argIntValue(args, "--ctx-size", "-c", "--ctx")
	if actualCtx > 0 && (ctx <= 0 || actualCtx < ctx) {
		ctx = actualCtx
	}
	if ctx <= 0 {
		ctx = 200000 * slots
	}
	slot := max(1, ctx/slots)
	return clientkit.Profile{ProtocolVersion: clientkit.ProtocolVersion, ModelID: "local", MainAlias: "local", UtilityAlias: claudeauto.UtilityAlias, ContextPerSlot: slot, Slots: slots, Policy: clientkit.Policy{Version: clientkit.PolicyVersion, CompactWindow: min(slot, claudeCodeAutocompactWindow(args, actualCtx)), CompactPercent: claudeCodeAutocompactPct(args, actualCtx), Effort: "xhigh", TimeoutMS: clientkit.MaxTimeoutMS, WorkflowHook: true}}
}

// claudeCodePermissionArgs defaults local Claude Code to Auto with a companion.
// Disabling the companion defaults to normal permission prompts, because a slow
// main model may exceed the native classifier deadline. ggrun supplies
// Auto's otherwise-missing classifier with a dedicated local reviewer and routes
// only the hidden safety-monitor calls to it; Workflow, MCP, WebFetch, and Bash can
// therefore run autonomously without bypassing Claude Code's safety rules.
//
// GGRUN_CLAUDE_PERMISSION_MODE can select another current Claude CLI mode. Set it
// to "inherit" to preserve the user's settings.json default. An explicit
// --permission-mode in extraArgs always wins.
func claudeCodePermissionArgs(extraArgs []string, reviewerAvailable ...bool) []string {
	for _, arg := range extraArgs {
		if arg == "--permission-mode" || strings.HasPrefix(arg, "--permission-mode=") {
			return nil
		}
	}
	mode := strings.TrimSpace(os.Getenv("GGRUN_CLAUDE_PERMISSION_MODE"))
	if mode == "" {
		mode = "auto"
		if disabledEnv("GGRUN_CLAUDE_AUTO_REVIEWER") || (len(reviewerAvailable) > 0 && !reviewerAvailable[0]) {
			// Native Claude has a shorter classifier deadline than its general
			// API timeout. A slow main model cannot reliably review itself (#113).
			mode = "default"
		}
	}
	if strings.EqualFold(mode, "inherit") {
		return nil
	}
	// Keep invalid environment values from making Claude fail at startup. These
	// choices match the current CLI; "default" is the docs/settings spelling of
	// the CLI's "manual" mode.
	switch strings.ToLower(mode) {
	case "acceptedits":
		mode = "acceptEdits"
	case "auto":
		mode = "auto"
	case "bypasspermissions":
		mode = "bypassPermissions"
	case "manual", "default":
		mode = "manual"
	case "dontask":
		mode = "dontAsk"
	case "plan":
		mode = "plan"
	default:
		mode = "auto"
	}
	return []string{"--permission-mode", mode}
}

// argIntValue returns the integer value following the LAST parseable occurrence of
// any of names in args (e.g. argIntValue(args, "--ctx-size", "-c")). Last-wins mirrors
// llama.cpp/ik_llama, which honor the final value when a flag is repeated — so when a
// user appends their own --ctx-size/--parallel after ggrun's computed ones (serverArgs
// has strategy flags first, then req.ExtraArgs), this reads the value the backend
// actually uses. Returns -1 if no matching flag has a parseable value.
func argIntValue(args []string, names ...string) int {
	result := -1
	for i := 0; i < len(args)-1; i++ {
		for _, name := range names {
			if args[i] == name {
				if n, err := strconv.Atoi(args[i+1]); err == nil {
					result = n
				}
			}
		}
	}
	return result
}

// claudeCodeAutocompactWindow returns the backend's actual per-sequence capacity.
// llama.cpp/ik_llama divide --ctx-size across --parallel slots. Passing this value
// explicitly avoids depending on Claude Code's changing assumed window for custom
// model aliases. The 256-token alignment mirrors the backend's slot allocation.
func claudeCodeAutocompactWindow(serverArgs []string, actualCtx int) int {
	ctx := argIntValue(serverArgs, "--ctx-size", "-c", "--ctx")
	if ctx <= 0 {
		return 200000
	}
	// The real per-slot capacity is what can actually overflow. When the resolved
	// strategy context (post model-native-cap) is available and smaller, it is the
	// true ceiling — a requested ctx that got capped must not size the window.
	if actualCtx > 0 && actualCtx < ctx {
		ctx = actualCtx
	}
	parallel := argIntValue(serverArgs, "--parallel", "-np")
	if parallel < 1 {
		parallel = 1
	}
	slot := (ctx / parallel) & ^255
	if slot < 2048 {
		return 2048
	}
	return slot
}

func claudeCodeAutocompactPct(serverArgs []string, actualCtx int) int {
	if argIntValue(serverArgs, "--ctx-size", "-c", "--ctx") <= 0 && actualCtx <= 0 {
		return 25 // unknown ctx: preserve the historical ~50k fallback
	}
	return 75
}

// patchPlacementArgs replaces only the placement flags (-ot, --n-cpu-moe,
// --tensor-split, --split-mode) in an existing argv with a re-planned strategy's
// values, preserving every other flag (extras, warmup, backend dialect, etc.).
func patchPlacementArgs(args []string, s *placement.Strategy) []string {
	out := append([]string(nil), args...)
	set := func(name, val string) {
		if val == "" {
			return
		}
		for i := 0; i+1 < len(out); i++ {
			if out[i] == name {
				out[i+1] = val
				return
			}
		}
		out = append(out, name, val)
	}
	set("-ot", s.OTString)
	if s.ContextSize > 0 {
		set("--ctx-size", strconv.Itoa(s.ContextSize))
	}
	if s.NCPUMoE > 0 {
		set("--n-cpu-moe", strconv.Itoa(s.NCPUMoE))
	}
	if len(s.TensorSplit) > 0 {
		parts := make([]string, 0, len(s.TensorSplit))
		for _, v := range s.TensorSplit {
			parts = append(parts, fmt.Sprintf("%.2f", v))
		}
		set("--tensor-split", strings.Join(parts, ","))
	}
	set("--split-mode", s.SplitMode)
	// Re-patch the (u)batch sizes on every call — including the OOM-derate
	// re-plan path. Without this the launcher keeps launching the original
	// -ub 512 even after placement derated to a smaller ubatch, so the graph
	// reserve still OOMs and the server segfaults in a restart loop.
	if s.UBatchSize > 0 {
		set("-ub", strconv.Itoa(s.UBatchSize))
	}
	if s.BatchSize > 0 {
		set("-b", strconv.Itoa(s.BatchSize))
	}
	return out
}

// claudeCodeAliasArgs appends `--alias local` so the backend's /v1/models advertises
// "local", matching the ANTHROPIC_MODEL=local the client uses. Without it llama.cpp/
// ik_llama advertise the gguf file path as the model id, and Claude Code's interactive
// model check rejects "local" ("the selected model (local) ... may not exist"). Both
// backends honor --alias (verified). No-op outside claude-code mode, or if the user
// already passed an alias.
func claudeCodeAliasArgs(args []string, claudeCode bool) []string {
	if !claudeCode || hasArg(args, "--alias") || hasArg(args, "-a") {
		return args
	}
	return append(args, "--alias", "local")
}

// claudeCodeCacheArgs enables chunk-level KV reuse for repeated system, tool,
// and workflow blocks that move after new conversation content is inserted.
// Ordinary prompt caching only reuses a common prefix; cache-reuse can shift a
// later matching chunk into its new position. The value 256 is the conservative
// llama.cpp coding preset. Users can disable it explicitly, and older backends
// remain compatible because support is checked before adding the flag.
func claudeCodeCacheArgs(args []string, claudeCode bool, backendHelp string, shiftableContext bool) []string {
	if !claudeCode || !shiftableContext || !strings.Contains(backendHelp, "--cache-reuse") {
		return args
	}
	hasFlag := func(flag string) bool {
		for _, arg := range args {
			if arg == flag || strings.HasPrefix(arg, flag+"=") {
				return true
			}
		}
		return false
	}
	if hasFlag("--cache-reuse") || hasFlag("--no-cache-prompt") {
		return args
	}
	return append(args, "--cache-reuse", "256")
}

func claudeCodeShiftableContext(model *placement.ModelProfile, strategy *placement.Strategy) bool {
	if strategy != nil && (strategy.HasSSM || strategy.MMProjPath != "") {
		return false
	}
	if model == nil {
		return true
	}
	// Laguna uses multi-position RoPE. llama.cpp's KV shift requires one
	// position per embedding and disables cache_reuse after model load.
	return !strings.EqualFold(strings.TrimSpace(model.ModelArch), "laguna")
}

// runClaudeCodeClient launches Claude Code in the foreground wired to the local
// server, inheriting the terminal. It returns claude's exit code, or -1 if the
// `claude` CLI isn't installed (so the caller can fall back to the recipe).
func runClaudeCodeClient(host string, port int, serverArgs, extraArgs []string, spec *claudeSessionSpec, actualCtx int) int {
	claudePath, err := exec.LookPath("claude")
	if err != nil {
		return -1
	}
	clientHost := host
	if clientHost == "" || clientHost == "0.0.0.0" || clientHost == "::" {
		clientHost = "127.0.0.1"
	}
	fmt.Printf("[claude-code] Claude Code → http://%s:%d\n", clientHost, port)
	args := claudeCodeWorkflowPromptArgs(extraArgs)
	if permissionArgs := claudeCodePermissionArgs(extraArgs); permissionArgs != nil {
		args = append(permissionArgs, args...)
		if len(permissionArgs) == 2 && permissionArgs[1] == "auto" {
			fmt.Println("[claude-code] Permission mode: Auto (dedicated local safety reviewer; fail-closed).")
		} else if len(permissionArgs) == 2 && permissionArgs[1] == "acceptEdits" {
			fmt.Println("[claude-code] Permission mode: acceptEdits (explicit override; shell actions still ask).")
		}
	}
	// Built-in WebSearch is an Anthropic server-side tool; on a local endpoint it
	// can't run, and the model loops on it while the auto-permission classifier
	// fails. Disable it and wire ggrun's built-in key-free search MCP in its place
	// so agents and workflows can still do web research. Skip either if the user
	// passed their own.
	if !hasArg(extraArgs, "--disallowedTools") {
		args = append([]string{"--disallowedTools", "WebSearch"}, args...)
	}
	if spec == nil {
		spec = &claudeSessionSpec{}
	}
	searchBackend, searxngURL := claudeSearchSettings(spec.config)
	mcp, searchMsg := claudeCodeSearchMCPArgs(extraArgs, spec.NoSearch, searchBackend, searxngURL, func() (string, error) {
		return checkBuiltinSearch(searchBackend, searxngURL)
	})
	args = append(mcp, args...)
	fmt.Println(searchMsg)
	sessionArgs, err := claudeSessionArgs(spec, extraArgs, args)
	if err != nil {
		fmt.Fprintf(os.Stderr, "[claude-code] %v\n", err)
		return 2
	}
	args = sessionArgs
	if summary := describeClaudeResume(spec); summary != "" {
		fmt.Println(summary)
	}
	// The resume instruction goes last so it becomes Claude's opening turn.
	if prompt := claudeResumePrompt(spec); prompt != "" && spec.Resume {
		args = append(args, prompt)
	}
	releaseInterrupt := holdInterruptForClaude()
	defer releaseInterrupt()
	cmd := exec.Command(claudePath, args...)
	cmd.Env = claudeCodeEnv(host, port, serverArgs, actualCtx)
	if at, window := clientkit.CompactionEstimate(cmd.Env); window > 0 {
		fmt.Fprintf(os.Stderr, "[claude-code] compacts at about %d of %d tokens (estimate)\n", at, window)
	}
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	if err := cmd.Run(); err != nil {
		if ee, ok := err.(*exec.ExitError); ok {
			return ee.ExitCode()
		}
		fmt.Fprintf(os.Stderr, "[claude-code] failed to run claude: %v\n", err)
		return 1
	}
	return 0
}

// claudeClientExitMessage explains why the launch is stopping the backend when
// Claude Code exits non-zero. Declining the folder-trust prompt, for one, ends
// the client with no output of its own.
func claudeClientExitMessage(code int) string {
	if code == 0 {
		return ""
	}
	return fmt.Sprintf("[claude-code] Claude Code exited with code %d; stopping the server.", code)
}

func cmdProbe() {
	mem, err := probe.Probe()
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
	fmt.Println(mem.String())
}

// downloadDirFromArgs pulls an explicit destination out of the download argv.
//
// MODEL_DIR is a single path, so every download landed on whichever filesystem
// it happens to sit on. On this machine that is the 456 GB root volume with
// 67 GB free, while the 1.9 TB volume holding the large quants has 935 GB --
// and the only way to put a model there was to download it elsewhere and
// symlink it in by hand. A destination belongs to one download, not to the
// whole configuration, so it is a flag rather than a config change.
// expandPath resolves a user-supplied directory to an absolute path, expanding
// environment variables and a leading ~. The tilde matters most for the TUI,
// where a destination is typed by hand and "~/2tb-disk/models" would otherwise
// create a directory literally named "~".
func expandPath(dir string) string {
	dir = os.ExpandEnv(strings.TrimSpace(dir))
	if dir == "~" || strings.HasPrefix(dir, "~/") {
		if home, err := os.UserHomeDir(); err == nil && home != "" {
			dir = filepath.Join(home, strings.TrimPrefix(strings.TrimPrefix(dir, "~"), "/"))
		}
	}
	if abs, err := filepath.Abs(dir); err == nil {
		return abs
	}
	return dir
}

// downloadOptionsFromArgs pulls an explicit destination and quant out of the
// download argv. Both accept "--flag value" and "--flag=value".
//
// --quant matters for scripted and unattended use: without it the downloader
// drops into its interactive numbered picker, so a download cannot be started
// from anything that has no terminal attached.
func downloadOptionsFromArgs(args []string, fallbackDir string) (repo, dir, quant string, err error) {
	dir = fallbackDir
	rest := make([]string, 0, len(args))
	for i := 0; i < len(args); i++ {
		key, val, hasVal := strings.Cut(args[i], "=")
		var target *string
		switch key {
		case "--dir", "-dir", "--model-dir":
			target = &dir
		case "--quant", "-quant":
			target = &quant
		default:
			if strings.HasPrefix(args[i], "-") {
				return "", "", "", fmt.Errorf("unknown option %s", args[i])
			}
			rest = append(rest, args[i])
			continue
		}
		if !hasVal {
			if i+1 >= len(args) {
				return "", "", "", fmt.Errorf("%s needs a value", key)
			}
			i++
			val = args[i]
		}
		if strings.TrimSpace(val) == "" {
			return "", "", "", fmt.Errorf("%s needs a value", key)
		}
		*target = strings.TrimSpace(val)
	}
	if len(rest) < 1 {
		return "", "", "", fmt.Errorf("no repository given")
	}
	if len(rest) > 1 {
		return "", "", "", fmt.Errorf("unexpected argument %s", rest[1])
	}
	return rest[0], expandPath(dir), quant, nil
}

const downloadUsage = `Usage: ggrun download <repo/name> [--dir <path>] [--quant <name>] [--yes]
       ggrun <repo/name> --download [same options]

  --dir <path>    destination (default: the configured model directory)
  --quant <name>  download this quantization instead of choosing one
  --yes, -y       take the recommended quantization without asking
`

// downloadCompatArgs turns "ggrun <repo> --download ..." into the download
// argv: the repo plus --dir, --quant, --yes and --help, which mean the same as
// for "ggrun download". Launch flags stay ignored, as they always were.
func downloadCompatArgs(args []string) []string {
	var opts, rest []string
	for i := 0; i < len(args); i++ {
		key, _, hasVal := strings.Cut(args[i], "=")
		switch key {
		case "--dir", "-dir", "--model-dir", "--quant", "-quant":
			opts = append(opts, args[i])
			if !hasVal && i+1 < len(args) {
				i++
				opts = append(opts, args[i])
			}
		case "--yes", "-y", "-h", "--help":
			opts = append(opts, args[i])
		default:
			rest = append(rest, args[i])
		}
	}
	if repo := firstPositional(rest); repo != "" {
		return append([]string{repo}, opts...)
	}
	return opts
}

// downloadAssumeYes removes --yes/-y from the download argv and reports it.
func downloadAssumeYes(args []string) (bool, []string) {
	yes := false
	rest := make([]string, 0, len(args))
	for _, a := range args {
		if a == "--yes" || a == "-y" {
			yes = true
			continue
		}
		rest = append(rest, a)
	}
	return yes, rest
}

// downloadPlanningCaps is the recommender's view of this host: installed RAM
// under the configured ceiling and headroom, not what happens to be free now.
func downloadPlanningCaps(caps *detect.Capabilities, cfg *config.Config) *detect.Capabilities {
	return recommend.PlanningCapabilities(caps, parseBudgetMB(cfg.RamBudget), cfg.RAMLimitPercent,
		parseBudgetMB(cfg.VRAMHeadroom), parseBudgetMB(cfg.RAMHeadroom))
}

func cmdDownload(args []string) {
	if hasArg(args, "-h") || hasArg(args, "--help") {
		fmt.Print(downloadUsage)
		return
	}
	cfg := loadConfigOrExit()
	yes, args := downloadAssumeYes(args)
	repo, modelDir, quant, err := downloadOptionsFromArgs(args, cfg.ModelDir)
	if err != nil {
		fmt.Fprintf(os.Stderr, "%s\n  %v\n", downloadUsage, err)
		os.Exit(2)
	}

	caps, derr := detect.Detect()
	if derr == nil {
		caps, derr = freeGPUsView("download", cfg, "", false, caps, detect.HostCards)
	}
	if derr != nil {
		fmt.Fprintf(os.Stderr, "Error detecting hardware: %v\n", derr)
		os.Exit(1)
	}

	if err := os.MkdirAll(modelDir, 0o755); err != nil {
		fmt.Fprintf(os.Stderr, "Error: cannot use %s: %v\n", modelDir, err)
		os.Exit(1)
	}
	if modelDir != cfg.ModelDir {
		fmt.Fprintf(os.Stderr, "[download] destination: %s\n", modelDir)
	}

	d := download.New(modelDir, cfg.CacheDir, cfg.AppHome)
	d.AssumeYes = yes
	if err := d.RunQuant(repo, quant, downloadPlanningCaps(caps, cfg)); err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
}

// guardPortFree refuses to start when something is already listening on the
// port. Without this, the health check can hit the EXISTING server and report
// a dead child process as "running".
func guardPortFree(port int, context string) error {
	addr := fmt.Sprintf("127.0.0.1:%d", port)
	conn, err := net.DialTimeout("tcp", addr, 200*time.Millisecond)
	if err != nil {
		return nil
	}
	_ = conn.Close()
	return fmt.Errorf("port %d is already in use; choose a free --port for %s", port, context)
}

func cmdBenchmark(args []string) {
	port, model, err := parseBenchmarkArgs(args)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(2)
	}
	if err := requireBenchmarkServer(port, time.Second); err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
	if err := runOneShotBenchmark("", port, model); err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
}

// parseBenchmarkArgs accepts a local GGUF as the command's sole positional
// argument even when flags follow it. The standard flag package stops at the
// first positional, which previously discarded both that model and every
// later flag and could benchmark an unrelated server on the default port.
func parseBenchmarkArgs(args []string) (int, string, error) {
	fs := flag.NewFlagSet("benchmark", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	port := fs.Int("port", 8081, "Server port")
	model := fs.String("model", "default", "Model name")

	flagArgs := make([]string, 0, len(args))
	positionals := make([]string, 0, 1)
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if arg == "--port" || arg == "-port" || arg == "--model" || arg == "-model" {
			flagArgs = append(flagArgs, arg)
			if i+1 >= len(args) {
				return 0, "", fmt.Errorf("%s requires a value", arg)
			}
			i++
			flagArgs = append(flagArgs, args[i])
			continue
		}
		if strings.HasPrefix(arg, "-") {
			flagArgs = append(flagArgs, arg)
			continue
		}
		positionals = append(positionals, arg)
	}
	if err := fs.Parse(flagArgs); err != nil {
		return 0, "", err
	}
	positionals = append(positionals, fs.Args()...)
	if len(positionals) > 1 {
		return 0, "", fmt.Errorf("benchmark accepts at most one model file; usage: ggrun benchmark [model.gguf] [--port N]")
	}
	if _, err := config.ParsePort(strconv.Itoa(*port)); err != nil {
		return 0, "", fmt.Errorf("--port %v", err)
	}
	if len(positionals) == 1 {
		cfg, err := config.Load()
		if err != nil {
			return 0, "", fmt.Errorf("load config: %w", err)
		}
		resolved := resolveModelPath(positionals[0], cfg.ModelDir)
		if _, err := parseModel(resolved); err != nil {
			return 0, "", fmt.Errorf("model %q: %w", positionals[0], err)
		}
		*model = filepath.Base(resolved)
	}
	return *port, *model, nil
}

func requireBenchmarkServer(port int, timeout time.Duration) error {
	conn, err := net.DialTimeout("tcp", fmt.Sprintf("127.0.0.1:%d", port), timeout)
	if err != nil {
		return fmt.Errorf("no llama-server on port %d; start one or pass --port", port)
	}
	_ = conn.Close()
	return nil
}

func runOneShotBenchmark(host string, port int, model string) error {
	runner := &benchmark.Runner{
		BaseURL: fmt.Sprintf("http://%s:%d", server.ClientHost(host), port),
		Model:   model,
	}
	res, err := runner.Run()
	if err != nil {
		return err
	}
	data, _ := json.MarshalIndent(res, "", "  ")
	fmt.Println(string(data))
	return nil
}

func runOneShotWorkerBenchmark(host string, port int, model string, peakVRAMMB int) error {
	runner := &benchmark.Runner{
		BaseURL: fmt.Sprintf("http://%s:%d", server.ClientHost(host), port),
		Model:   model,
	}
	throughput, err := runner.Run()
	if err != nil {
		return fmt.Errorf("throughput benchmark: %w", err)
	}
	throughput.PeakVRAMMB = peakVRAMMB
	worker, err := runner.RunWorkerSuite()
	if err != nil {
		return fmt.Errorf("worker benchmark: %w", err)
	}
	report := struct {
		Throughput *benchmark.Result            `json:"throughput"`
		Worker     *benchmark.WorkerSuiteResult `json:"worker"`
	}{Throughput: throughput, Worker: worker}
	data, _ := json.MarshalIndent(report, "", "  ")
	fmt.Println(string(data))
	return nil
}

func measuredLaunchVRAMMB(caps *detect.Capabilities, visibleToPhysical map[int]int, baseline map[int]int) int {
	if caps == nil {
		return 0
	}
	total := 0
	for _, gpu := range caps.GPUs {
		if isAMDCard(gpu) {
			continue
		}
		physical := physicalGPUIndex(gpu.Index, visibleToPhysical)
		used := placement.QueryVRAMUsed(physical) - baseline[gpu.Index]
		if used > 0 {
			total += used
		}
	}
	return total
}

// computeServerArgs runs hardware detection + placement for a model and
// returns the full llama-server argv (backend path first). This is the
// single source of truth for "how should this model be launched on this
// box" — used for both the daemon's initial model and any /reload swap.
func computeServerArgs(modelPath string, port int) ([]string, error) {
	cfg, err := config.Load()
	if err != nil {
		return nil, fmt.Errorf("load config: %w", err)
	}
	if cfg.Option("CPU_ONLY") == "on" {
		return nil, errors.New("the daemon does not support CPU_ONLY; use ggrun launch")
	}
	caps, err := detect.Detect()
	if err != nil {
		return nil, fmt.Errorf("detect hardware: %w", err)
	}
	model, err := parseModel(modelPath)
	if err != nil {
		return nil, fmt.Errorf("parse model: %w", err)
	}
	if err := reservedGPUsUnsupported("the daemon", "use ggrun launch", cfg, &launchRequest{}, caps, detect.HostCards); err != nil {
		return nil, err
	}
	// Find the backend FIRST so its tag feeds placement — otherwise the
	// split-mode/flag selection can't tell ik_llama from mainline and emits
	// flags the backend rejects (e.g. `--split-mode row`, unsupported by ik).
	backendReq := &launchRequest{
		ServerBin:       cfg.LlamaServer,
		AppHome:         cfg.AppHome,
		Backend:         cfg.Backend,
		BackendExplicit: configuredBackendExplicit(cfg.Backend),
		// Populate the runtime knobs that enter the calibration scope key the
		// same way the interactive launch request does, so a decision cached by
		// an interactive launch is found by the daemon (and vice versa). Leaving
		// them zero produced a scope key that could never match the interactive
		// save, making the daemon's calibration consume a silent no-op.
		RAMLimitPercent: cfg.RAMLimitPercent,
		RamBudgetMB:     parseBudgetMB(cfg.RamBudget),
		RAMHeadroomMB:   parseBudgetMB(cfg.RAMHeadroom),
		VRAMHeadroomMB:  parseBudgetMB(cfg.VRAMHeadroom),
		KVPlacement:     cfg.KVPlacement,
		KVQuality:       cfg.KVQuality,
		Host:            cfg.Host,
	}
	if cfg.SWAFull {
		backendReq.ExtraArgs = append(backendReq.ExtraArgs, "--swa-full")
	}
	be := selectBackendForModel(caps, backendReq, model)
	if be == nil {
		return nil, errors.New(backendUnavailableMessage(backendReq))
	}
	applyBackendFeatureCompatibility(backendReq, model, be)
	applyCachedBackendCapabilities(backendReq, cfg.CacheDir, model, be)
	if err := checkLocalSparseLookupLoaders(be, model); err != nil {
		return nil, err
	}
	opts := placement.Options{
		// The daemon checks no plan against the backend and has no second try, so
		// it moves no cache to RAM for the minimum context.
		PlanFallback:            true,
		ContextSize:             resolveCtxFlag(cfg.CtxValue(), model.CTXTrain),
		KVPlacement:             cfg.KVPlacement,
		KVQuality:               cfg.KVQuality,
		SWAFull:                 hasArg(backendReq.ExtraArgs, "--swa-full"),
		RamBudgetMB:             parseBudgetMB(cfg.RamBudget),
		RAMLimitPercent:         cfg.RAMLimitPercent,
		VRAMHeadroomMB:          parseBudgetMB(cfg.VRAMHeadroom),
		RAMHeadroomMB:           parseBudgetMB(cfg.RAMHeadroom),
		CacheDir:                cfg.CacheDir,
		Host:                    cfg.Host,
		BackendTag:              backendDialect(be),
		BackendCacheTag:         probeEvidenceCacheTag(be),
		BackendIdentity:         be.Identity,
		CPUExpertMMapCapability: backendCPUExpertMMapCapability(be),
		CPUExpertMMapEvidence:   be.CPUExpertMMapEvidence,
		BackendHelp:             be.Help,
		VisionAuto:              cfg.Vision,
		SpecMode:                cfg.Spec,
	}
	opts.SparseLookupCapability, opts.SparseLookupEvidence, opts.SparseLookupFlag = sparseLookupCapabilityFor(be, model)
	opts.SparseLookupPrefer = sparseLookupPreferenceFor(be, model)
	strategy, err := placement.Compute(caps, model, opts)
	if err != nil {
		return nil, fmt.Errorf("compute placement: %w", err)
	}
	// Consume a cached calibration winner just like the interactive launch path,
	// so a daemon/serve model load applies the measured fastest placement instead
	// of the raw estimate. (The daemon is deliberately not given the full
	// OOM-recovery/relaunch lifecycle; this closes the calibration gap without
	// changing the daemon's process model.)
	strategy = applyCalibrationDecision(backendReq, cfg, model, be, caps, strategy)
	strategy.BackendTag = backendDialect(be)
	serverArgs := append([]string{be.Path}, strategy.Args(modelPath, port)...)
	if hasArg(backendReq.ExtraArgs, "--swa-full") {
		serverArgs = append(serverArgs, "--swa-full")
	}
	return serverArgs, nil
}

func daemonMemoryScope(req *launchRequest, caps *detect.Capabilities, be *backendInfo, serverArgs []string, hardOverrideMB int) (highMB, maxMB int, err error) {
	opts := backendStartOptions(req, caps, be, nil, serverArgs)
	highMB, maxMB = opts.MemoryHighMB, opts.MemoryMaxMB
	if hardOverrideMB > 0 {
		maxMB = hardOverrideMB
		highMB = hardOverrideMB
		if argsMMapBackedExperts(be, serverArgs) && opts.MemoryHighMB > 0 && opts.MemoryHighMB < maxMB {
			highMB = opts.MemoryHighMB
		}
	}
	if maxMB <= 0 {
		return 0, 0, fmt.Errorf("configured RAM policy leaves no positive daemon memory ceiling")
	}
	if highMB <= 0 || highMB > maxMB {
		highMB = maxMB
	}
	return highMB, maxMB, nil
}

func cmdDaemon(args []string) {
	fs := flag.NewFlagSet("daemon", flag.ExitOnError)
	modelPath := fs.String("model", "", "Model path")
	port := fs.Int("port", 8081, "Server port")
	controlPort := fs.Int("control-port", 9090, "Control API port")
	startupTimeoutSecs := fs.Int("startup-timeout-secs", 300, "Max seconds to wait for llama-server to become healthy after start/reload")
	memoryMaxMB := fs.Int("memory-max-mb", 0, "Required hard host-memory ceiling for the managed backend")
	ramLimitPercent := fs.Int("ram-limit-percent", 0, "Override the configured whole-host RAM utilisation limit")
	fs.Parse(args)
	if _, err := config.ParsePort(strconv.Itoa(*port)); err != nil {
		fmt.Fprintf(os.Stderr, "Error: --port %v\n", err)
		os.Exit(2)
	}
	if _, err := config.ParsePort(strconv.Itoa(*controlPort)); err != nil {
		fmt.Fprintf(os.Stderr, "Error: --control-port %v\n", err)
		os.Exit(2)
	}
	if *startupTimeoutSecs < 1 {
		fmt.Fprintln(os.Stderr, "Error: --startup-timeout-secs must be a positive integer")
		os.Exit(2)
	}
	if *memoryMaxMB < 0 {
		fmt.Fprintln(os.Stderr, "Error: --memory-max-mb must be non-negative")
		os.Exit(2)
	}
	if *ramLimitPercent != 0 {
		if _, err := config.ParseRAMLimitPercent(strconv.Itoa(*ramLimitPercent)); err != nil {
			fmt.Fprintf(os.Stderr, "Error: --ram-limit-percent %v\n", err)
			os.Exit(2)
		}
	}

	if *modelPath == "" {
		fmt.Fprintln(os.Stderr, "Usage: ggrun daemon --model <model.gguf>")
		os.Exit(2)
	}
	caps, err := detect.Detect()
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error detecting hardware: %v\n", err)
		os.Exit(1)
	}
	cfgDaemon := loadConfigOrExit()
	if keys := unusedByDaemon(cfgDaemon); len(keys) > 0 {
		fmt.Fprintln(os.Stderr, "[daemon] set in the config, but the daemon does not use it yet: "+strings.Join(keys, ", "))
	}
	percent := cfgDaemon.RAMLimitPercent
	if *ramLimitPercent != 0 {
		percent = *ramLimitPercent
	}
	memoryReq := &launchRequest{
		RamBudgetMB:     parseBudgetMB(cfgDaemon.RamBudget),
		RAMLimitPercent: percent,
		RAMHeadroomMB:   parseBudgetMB(cfgDaemon.RAMHeadroom),
	}
	hardOverrideMB := *memoryMaxMB

	serverArgs, err := computeServerArgs(*modelPath, *port)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}

	computeMemory := func(args []string) (int, int, error) {
		if len(args) == 0 {
			return 0, 0, fmt.Errorf("empty daemon backend argv")
		}
		return daemonMemoryScope(memoryReq, caps, detectUsableBackend(args[0]), args, hardOverrideMB)
	}
	highMB, effectiveMaxMB, err := computeMemory(serverArgs)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
	// Once for the daemon's life: a trip also refuses later starts and reloads.
	if err := installAMDGuard(memoryReq, caps, nil, amdHostChecksFromConfig(cfgDaemon), filepath.Join(cfgDaemon.CacheDir, "amd-watchdog")); err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
	d := daemon.New(daemon.Config{
		ModelPath:          *modelPath,
		ServerArgs:         serverArgs,
		Port:               *port,
		ControlPort:        *controlPort,
		MemoryMaxMB:        effectiveMaxMB,
		MemoryHighMB:       highMB,
		StartupTimeoutSecs: *startupTimeoutSecs,
		// Let /reload recompute placement when handed a bare model path,
		// so model swaps get the same auto-placement as the initial launch.
		ComputeArgs:   computeServerArgs,
		ComputeMemory: computeMemory,
	})
	errCh := make(chan error, 1)
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, shutdownSignals()...)
	defer signal.Stop(sigCh)
	server.OwnShutdownSignals()
	go func() { errCh <- d.Start() }()

	select {
	case err := <-errCh:
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error: %v\n", err)
			os.Exit(1)
		}
	case sig := <-sigCh:
		fmt.Printf("\n[daemon] received %s; stopping managed server\n", sig)
		if err := d.Close(); err != nil {
			fmt.Fprintf(os.Stderr, "Error during daemon shutdown: %v\n", err)
			os.Exit(1)
		}
	}
}

func cmdConfig(args []string) {
	sub := "show"
	if len(args) > 0 {
		sub = args[0]
	}
	switch sub {
	case "help", "--help", "-h":
		fmt.Fprintln(os.Stderr, "Usage: ggrun config [show|edit|path|reset]")
	case "show", "":
		cfg, err := config.Load()
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error: %v\n", err)
			os.Exit(1)
		}
		fmt.Println(cfg.Show())
		printConfigNotes(cfg)
	case "path":
		fmt.Println(config.Path())
	case "edit":
		if err := config.Edit(); err != nil {
			fmt.Fprintf(os.Stderr, "Error: %v\n", err)
			os.Exit(1)
		}
		fmt.Println("Saved.")
		loadConfigOrExit() // names what a launch will not use
	case "reset":
		if err := config.Reset(); err != nil {
			fmt.Fprintf(os.Stderr, "Error: %v\n", err)
			os.Exit(1)
		}
		fmt.Println("Config reset. Built-in defaults will be used.")
	default:
		fmt.Fprintln(os.Stderr, "Usage: ggrun config [show|edit|path|reset]")
		os.Exit(2)
	}
}

func cmdUpdate(args []string) {
	for _, arg := range args {
		switch arg {
		case "-h", "--help", "help":
			printUpdateScope()
			return
		default:
			fmt.Fprintf(os.Stderr, "unknown update option %q\n", arg)
			fmt.Fprintln(os.Stderr, "Usage: ggrun update [--help]")
			os.Exit(2)
		}
	}
	// Self-update ggrun
	if err := update.SelfUpdate(); err != nil {
		fmt.Fprintf(os.Stderr, "Self-update: %v\n", err)
	}
	if runtime.GOOS == "windows" {
		fmt.Println("Backend updates are handled by the native Windows release bundle.")
	} else {
		// Update every active generic backend plus every registered fork.
		if err := updateAllBackends(); err != nil {
			fmt.Fprintf(os.Stderr, "Backend update: %v\n", err)
		}
	}

	// Check for newer version on GitHub
	res, err := update.Check()
	if err != nil {
		fmt.Fprintf(os.Stderr, "Version check: %v\n", err)
		return
	}
	if res.HasUpdate {
		fmt.Printf("\nA newer version is available: %s (current: %s)\n", res.Latest, res.Current)
		fmt.Printf("Release page: %s\n", res.URL)
	} else {
		fmt.Printf("\nYou are on the latest version: %s\n", res.Current)
	}
}

func printUpdateScope() {
	appHome := backends.AppHome()
	fmt.Println("Usage: ggrun update")
	fmt.Printf("\nCanonical app home: %s\n", appHome)
	fmt.Println("\nActive generic backend builds:")
	targets := update.BackendBuildTargetsAt(appHome)
	if len(targets) == 0 {
		fmt.Println("  (none found)")
	}
	for _, target := range targets {
		fmt.Printf("  %-28s %s\n", target.Label, target.BuildDir)
	}
	fmt.Println("\nRegistered fork backends:")
	forks := backends.Load()
	sort.Slice(forks, func(i, j int) bool { return strings.ToLower(forks[i].Tag) < strings.ToLower(forks[j].Tag) })
	if len(forks) == 0 {
		fmt.Println("  (none registered)")
	}
	for _, fork := range forks {
		fmt.Printf("  %-28s %s\n", fork.Tag, fork.Path)
	}
	fmt.Println("\nEach build is rebuilt independently. A failed build keeps the previous working binary, and remaining backends continue.")
}

func updateAllBackends() error {
	var updateErrs []error
	if err := update.UpdateBackendsAtAppHome(backends.AppHome()); err != nil {
		updateErrs = append(updateErrs, err)
	}

	forks := backends.Load()
	sort.Slice(forks, func(i, j int) bool { return strings.ToLower(forks[i].Tag) < strings.ToLower(forks[j].Tag) })
	if len(forks) == 0 {
		fmt.Println("\nNo registered fork backends found.")
		return errors.Join(updateErrs...)
	}
	fmt.Println("\nRegistered fork update summary:")
	updateErrs = append(updateErrs, updateRegisteredBackendList(forks, updateRegisteredBackend)...)
	return errors.Join(updateErrs...)
}

func updateRegisteredBackendList(forks []backends.Backend, updater func(string) error) []error {
	var updateErrs []error
	for _, fork := range forks {
		if err := updater(fork.Tag); err != nil {
			fmt.Printf("  %-28s failed (kept previous build): %v\n", fork.Tag, err)
			updateErrs = append(updateErrs, fmt.Errorf("%s: %w", fork.Tag, err))
			continue
		}
		fmt.Printf("  %-28s checked\n", fork.Tag)
	}
	return updateErrs
}

// isIKOnlyArch reports whether a model architecture can only be loaded by
// ik_llama.cpp; mainline llama.cpp rejects these with "unknown model architecture".
func isIKOnlyArch(arch string) bool {
	return backends.RequiredBackendForArch(arch) == "ik_llama"
}

// backendProvenToCarryArch reports whether the resolved backend demonstrably
// contains this architecture, by probing its own library graph.
//
// RequiredBackendForArch is a static name table: it records which upstream
// project first carried an architecture. That is a useful default and a poor
// veto. A user who registers a purpose-built fork for an architecture
// (`ggrun backend add`, route-arch) has made an explicit choice, and invariant 3
// makes explicit choices constraints rather than suggestions. Refusing that
// launch on a name table — while the same function one branch later trusts
// BackendSupportsArch for exactly this question — contradicts ggrun's own
// evidence rule and strands a model whose backend is sitting right there.
//
// Measured case: minimax-m3 is listed as ik_llama-only, but the registered
// fork-llama.cpp-minimax-m3 build carries the `minimax-m3` arch literal in its
// libllama.so. The static table vetoed a backend that supports the model.
//
// Fail-safe by construction: only a positive probe overrides the table. When the
// probe cannot read the binary (probed == false, e.g. a Windows build keeping
// architectures in a DLL) the conservative hard failure is preserved unchanged.
func backendProvenToCarryArch(be *backendInfo, arch string) bool {
	if be == nil || be.Path == "" || strings.TrimSpace(arch) == "" {
		return false
	}
	supported, probed := backends.BackendSupportsArch(be.Path, arch)
	return probed && supported
}

// availableIKBinary returns the path of a detected ik_llama.cpp server binary, if any.
func availableIKBinary(caps *detect.Capabilities, configuredAppHome ...string) string {
	seen := map[string]bool{}
	cands := append([]string(nil), backendSearchPaths(configuredAppHome...)...)
	if caps != nil {
		for _, b := range caps.Backends {
			cands = append(cands, b.Path)
		}
	}
	for _, p := range cands {
		if p == "" || seen[p] {
			continue
		}
		seen[p] = true
		if _, err := os.Stat(p); err != nil {
			continue
		}
		if detectBackend(p).IsIK {
			return p
		}
	}
	return ""
}

// preflightBackendArch fails fast with an actionable message when the model needs
// ik_llama.cpp but the resolved backend is mainline llama.cpp, instead of letting
// the backend die later with a cryptic "unknown model architecture" load error.
func preflightBackendArch(model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities, configuredAppHome ...string) {
	if model == nil || be == nil {
		return
	}
	if !be.IsIK && isIKOnlyArch(model.ModelArch) && !backendProvenToCarryArch(be, model.ModelArch) {
		preflightIKOnlyArch(model, be, caps, configuredAppHome...)
		return
	}
	suggestForkForArch(model.ModelArch, be)
}

// suggestForkForArch warns when the resolved backend does not know the model's
// architecture and a reviewed recipe does. Without it the launch dies inside the
// loader -- a Laguna model on mainline reports only a tensor count -- and
// nothing connects that to the fork that would serve it.
//
// It warns rather than exits. The probe reads a backend's own library graph,
// which it can only do for ELF objects; a Windows build that keeps its
// architectures in a DLL would probe as unsupported while working perfectly, and
// refusing that launch would be a worse failure than the one being replaced. A
// genuinely unsupported architecture still fails at load, now with the fix named
// beforehand.
func suggestForkForArch(arch string, be *backendInfo) {
	if arch == "" || be == nil || be.Path == "" {
		return
	}
	supported, probed := backends.BackendSupportsArch(be.Path, arch)
	if !probed || supported {
		return
	}
	recipes := backends.RecipesForArch(arch)
	if len(recipes) == 0 {
		return
	}
	fmt.Fprintf(os.Stderr,
		"[launch] warning: backend %s does not appear to support model architecture %q.\n", be.Path, arch)
	for _, r := range recipes {
		fmt.Fprintf(os.Stderr, "[launch]   reviewed fork available: ggrun backend install %s   (%s)\n", r.Name, r.Description)
	}
	fmt.Fprintln(os.Stderr, "[launch] continuing with the selected backend; to use the fork, install it and launch with --backend auto.")
}

func preflightIKOnlyArch(model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities, configuredAppHome ...string) {
	fmt.Fprintf(os.Stderr,
		"Error: model architecture %q needs the ik_llama.cpp backend, but the selected backend is mainline llama.cpp.\n"+
			"  backend binary: %s\n", model.ModelArch, be.Path)
	if ik := availableIKBinary(caps, configuredAppHome...); ik != "" {
		fmt.Fprintf(os.Stderr,
			"  fix: set LLAMA_SERVER=%q in your ggrun config (.config/config),\n"+
				"       or unset LLAMA_SERVER and keep LLM_BACKEND=ik_llama.\n", ik)
	} else {
		fmt.Fprintln(os.Stderr,
			"  fix: no ik_llama.cpp binary found. Build/install ik_llama.cpp and point LLAMA_SERVER at its llama-server.")
	}
	os.Exit(1)
}

// backendGPUCapable probes whether the backend binary can see any GPU device by
// running `llama-server --list-devices`. Older CLI surfaces can instead list
// registered buffer types when rejecting an invalid tensor override. Neither
// probe loads a model. Missing or ambiguous evidence remains unprobed.
func backendGPUCapable(binPath string) (capable, probed bool) {
	if binPath == "" {
		return false, false
	}
	// The fallback runs only for the known unsupported-option response, not
	// crashes, driver errors or an unsuccessful device enumeration; one 10 s
	// bound covers both.
	listing := devicelist.Run(devicelist.Probe{Binary: binPath, Timeout: 10 * time.Second, BufferFallback: true})
	switch {
	case listing.Grade == devicelist.GradeNames:
		return backendGPUListing(listing.Output, "available buffer types:")
	case listing.Grade == devicelist.GradeFull && listing.Err == nil:
		return backendGPUListing(listing.Output, "available devices:")
	}
	return false, false
}

// Read only device/buffer entries, never CUDA/Vulkan examples in later help.
// CPU-only enumeration is known evidence; unrelated or missing text is not.
func backendGPUListing(output, header string) (capable, probed bool) {
	found := false
	for _, line := range strings.Split(output, "\n") {
		line = strings.TrimSpace(strings.ToLower(line))
		if !found {
			found = line == header
			continue
		}
		fields := strings.Fields(line)
		if len(fields) == 0 {
			break
		}
		name := strings.TrimSuffix(fields[0], ":")
		if name == "cpu" || strings.HasPrefix(name, "cpu_") {
			continue
		}
		if name == "metal" {
			return true, true
		}
		for _, prefix := range []string{"cuda", "vulkan", "metal"} {
			if digits := strings.TrimPrefix(name, prefix); digits != name && digits != "" && strings.IndexFunc(digits, func(r rune) bool { return r < '0' || r > '9' }) < 0 {
				return true, true
			}
		}
		break
	}
	return false, found
}

func warnModelCompatibility(model *placement.ModelProfile) {
	if isDeepSeekV4FlashMistag(model) {
		fmt.Fprintln(os.Stderr, "[warning] DeepSeek V4 Flash is tagged as deepseek2. Re-convert it with current mainline llama.cpp so general.architecture=deepseek4; this GGUF may be rejected.")
	}
}

func isDeepSeekV4FlashMistag(model *placement.ModelProfile) bool {
	if model == nil {
		return false
	}
	name := strings.ToLower(model.Name + " " + model.Basename + " " + filepath.Base(model.Path))
	if !strings.Contains(name, "deepseek") || !strings.Contains(name, "v4") || !strings.Contains(name, "flash") {
		return false
	}
	if strings.ToLower(model.ModelArch) != "deepseek2" {
		return false
	}
	return model.KeyLengthMLA > 0 && model.RopeDim > 0 && model.KeyLengthMLA <= model.RopeDim
}

// infoToProfile converts gguf.Info to placement.ModelProfile.
func infoToProfile(info *gguf.Info, path string) *placement.ModelProfile {
	numExperts := info.Experts
	if numExperts == 0 {
		numExperts = info.Fused
	}

	// Attention head count. GGUF states it directly as attention.head_count;
	// prefer that. Only when the model omits it fall back to embd / key_length,
	// which is what this used to do exclusively -- and which yields nothing at
	// all for a model that states head_count but omits key_length. That left
	// both the head count and the head width at zero, so the KV block-size
	// guard saw no constraint and planned a quantized cache llama.cpp refuses.
	headCount := info.HeadCount
	if headCount <= 0 && info.KeyLength > 0 {
		headCount = info.EmbeddingLength / info.KeyLength
	}

	totalBytes := info.NonExpertBytes + info.ExpertBytes
	totalSizeMB := int(totalBytes / 1024 / 1024)

	return &placement.ModelProfile{
		Path:                      path,
		Name:                      info.Name,
		Basename:                  info.Basename,
		QuantizedBy:               info.QuantizedBy,
		SizeBytes:                 totalBytes,
		TotalSizeMB:               totalSizeMB,
		NumLayers:                 info.BlockCount,
		NumParams:                 info.EstimateParams(),
		IsMoE:                     info.IsMoE,
		NumExperts:                numExperts,
		ContextSize:               info.ContextLength,
		HiddenSize:                info.EmbeddingLength,
		HeadCount:                 headCount,
		HeadCountKV:               info.HeadCountKV,
		KeyLength:                 info.KeyLength,
		ValueLength:               info.ValueLength,
		VocabSize:                 info.VocabSize,
		TokenizerModel:            info.TokenizerModel,
		TokenizerPre:              info.TokenizerPre,
		TokenizerHash:             info.TokenizerHash,
		QuantType:                 "", // not parsed from gguf.py output
		ExpertBytes:               info.ExpertBytes,
		NonExpertBytes:            info.NonExpertBytes - info.SparseLookupBytes,
		SparseLookupBytes:         info.SparseLookupBytes,
		SparseLookupKind:          info.SparseLookupKind,
		SparseLookupLayerBytes:    info.SparseLookupLayerBytes,
		SparseLookupEmbedFallback: info.SparseLookupEmbedFallback != 0,
		SparseLookupRanges:        sparseLookupRangesFromInfo(info.SparseLookupRanges),
		TokenEmbdBytes:            info.TokenEmbdBytes,
		OutputBytes:               info.OutputBytes,
		ShexpBytes:                info.ShexpBytes,
		ExpertAuxBytes:            info.ExpertAuxBytes,
		ExpertLayerBytes:          append([]int64(nil), info.ExpertLayerBytes...),
		RoutedExpertLayerBytes:    append([]int64(nil), info.RoutedExpertLayerBytes...),
		ShexpLayerBytes:           append([]int64(nil), info.ShexpLayerBytes...),
		ExpertAuxLayerBytes:       append([]int64(nil), info.ExpertAuxLayerBytes...),
		NonExpertLayerBytes:       append([]int64(nil), info.NonExpertLayerBytes...),
		Fused:                     info.Fused,
		EmbeddingLength:           info.EmbeddingLength,
		FeedForwardLength:         info.FeedForwardLength,
		ExpertUsedCount:           info.ExpertUsed,
		ExpertFF:                  info.ExpFF,
		ExpertSharedFF:            info.ExpSharedFF,
		ExpertSharedCount:         info.ExpertSharedCount,
		ExpertSharedCountInferred: info.ExpertSharedCountInferred != 0,
		LeadingDense:              info.LeadingDense,
		KVLoops:                   info.KVLoops,
		LeadingDenseInferred:      info.LeadingDenseInferred != 0,
		RopeDim:                   info.NRot,
		HasSSM:                    info.SSM,
		FullAttnInterval:          info.FullAttnInterval,
		SlidingWindow:             info.SlidingWindow,
		HasShexp:                  info.HasShexp,
		KVLoraRank:                info.KVLoraRank,
		QLoraRank:                 info.QLoraRank,
		KeyLengthMLA:              info.KeyLengthMLA,
		ValueLengthMLA:            info.ValueLengthMLA,
		CTXTrain:                  info.ContextLength,
		ModelArch:                 info.Architecture,
		NextNPredictLayers:        info.NextNPredictLayers,
		HyperConnectionCount:      info.HyperConnectionCount,
		SSMConvKernel:             info.SSMConvKernel,
		SSMStateSize:              info.SSMStateSize,
		SSMGroupCount:             info.SSMGroupCount,
		SSMInnerSize:              info.SSMInnerSize,
		SSMTimeStepRank:           info.SSMTimeStepRank,
		HeadCountKVByLayer:        append([]int(nil), info.HeadCountKVByLayer...),
		SWAPattern:                append([]int(nil), info.SlidingWindowPattern...),
		KeyLengthSWA:              info.KeyLengthSWA,
		ValueLengthSWA:            info.ValueLengthSWA,
		RecurrentState:            info.RecurrentState,
	}
}

// rejectProjectorModel refuses a multimodal projector given as the model. An
// mmproj GGUF (architecture "clip", no transformer blocks) was planned at a
// 4,194,304-token context on Vulkan and only failed at the memory probe.
func rejectProjectorModel(info *gguf.Info, path string) error {
	if info == nil || !strings.EqualFold(strings.TrimSpace(info.Architecture), "clip") {
		return nil
	}
	return fmt.Errorf("%s is a multimodal projector (mmproj), not a language model; launch the model file (the projector is paired automatically, or pass it with --mmproj)", filepath.Base(path))
}

// parseModel calls parse_gguf.py to extract real model metadata.
// For multi-part models, it sums all shard files for total size.
func parseModel(path string) (*placement.ModelProfile, error) {
	if _, _, err := modelstore.ResolveGGUFShardFiles(path); err != nil {
		return nil, fmt.Errorf("model file %q: %w", path, err)
	}
	info, err := gguf.Parse(path)
	if err != nil {
		return nil, err
	}
	if err := rejectProjectorModel(info, path); err != nil {
		return nil, err
	}

	profile := infoToProfile(info, path)

	// Handle multi-part models: sum all shard files
	profile.SizeBytes = totalModelSize(path)

	// Fallback safety net only. parse_gguf.py now sizes every tensor from its real
	// on-disk byte span (offset deltas), so expert/non-expert already sum to the
	// file size and this rescale is a no-op (scale ~= 1.0). It still guards the rare
	// case where a GGUF's offsets are unusable and the parser falls back to the
	// per-ggml-type size table (which mis-sizes new quants like MXFP4): then the
	// sum drifts from the file and we rescale, keeping the expert:non-expert ratio.
	if tableTotal := profile.ExpertBytes + profile.NonExpertBytes + profile.SparseLookupBytes; tableTotal > 0 && profile.SizeBytes > 0 {
		if scale := float64(profile.SizeBytes) / float64(tableTotal); scale < 0.95 || scale > 1.05 {
			profile.ExpertBytes = int64(float64(profile.ExpertBytes) * scale)
			profile.NonExpertBytes = int64(float64(profile.NonExpertBytes) * scale)
			profile.SparseLookupBytes = int64(float64(profile.SparseLookupBytes) * scale)
			profile.TokenEmbdBytes = int64(float64(profile.TokenEmbdBytes) * scale)
			profile.OutputBytes = int64(float64(profile.OutputBytes) * scale)
			profile.ShexpBytes = int64(float64(profile.ShexpBytes) * scale)
			profile.ExpertAuxBytes = int64(float64(profile.ExpertAuxBytes) * scale)
			scaleLayerBytes(profile.ExpertLayerBytes, scale)
			scaleLayerBytes(profile.RoutedExpertLayerBytes, scale)
			scaleLayerBytes(profile.ShexpLayerBytes, scale)
			scaleLayerBytes(profile.ExpertAuxLayerBytes, scale)
			scaleLayerBytes(profile.NonExpertLayerBytes, scale)
		}
	}
	// SizeBytes is authoritative after multi-shard discovery/rescaling. Keep the
	// MiB summary in sync: auto KV placement and strategy selection consume
	// TotalSizeMB, and a stale parser-table value can make an oversized MoE look
	// as though it fits wholly in VRAM.
	if profile.SizeBytes > 0 {
		profile.TotalSizeMB = int((profile.SizeBytes + 1048576 - 1) / 1048576)
	}

	return profile, nil
}

func scaleLayerBytes(values []int64, scale float64) {
	for i := range values {
		values[i] = int64(float64(values[i]) * scale)
	}
}

// totalModelSize returns the total bytes of a model, including all shards.
func totalModelSize(path string) int64 {
	files, _, err := modelstore.ResolveGGUFShardFiles(path)
	if err != nil {
		return 0
	}
	var total int64
	for _, file := range files {
		// os.Stat follows file symlinks. Summing lstat sizes once shrank a
		// 146GB sharded model to a few hundred bytes and invalidated placement.
		if info, statErr := os.Stat(file); statErr == nil {
			total += info.Size()
		}
	}
	return total
}

type backendInfo struct {
	Path                    string
	IsIK                    bool
	SupportsReasoning       bool
	Tag                     string
	Dialect                 string // placement/flag family: llama, ik_llama, vulkan, metal
	Help                    string
	Identity                string // version/build hash; invalidates speculative performance profiles
	CPUExpertMMapCapability placement.CPUExpertMMapCapability
	CPUExpertMMapEvidence   string
	SparseLookupCapability  placement.SparseLookupCapability // only a persisted live contradiction ("anonymous")
	SparseLookupEvidence    string
	Version                 string // stable --version output; carries the source commit a loader contract is matched on
}

// resolveCtxFlag converts --ctx flag to int: ""/"fit"=0, "max"=native, else number.
func resolveCtxFlag(s string, nativeCtx int) int {
	s = strings.TrimSpace(s)
	if s == "" || s == "fit" || s == "auto" {
		return 0
	}
	if s == "max" || s == "native" {
		if nativeCtx > 0 {
			return nativeCtx
		}
		return 65536
	}
	if n, err := strconv.Atoi(s); err == nil && n > 0 {
		return n
	}
	return 0
}

func findBackend(caps *detect.Capabilities, configuredAppHome ...string) *backendInfo {
	// Try detected backends first
	if caps != nil {
		for _, b := range caps.Backends {
			if b.Name == "llama-server" || b.Name == "ik_llama" || b.Name == "ik_llama-server" {
				if info := detectUsableBackend(b.Path); info != nil {
					return info
				}
			}
		}
	}
	for _, p := range backendSearchPaths(configuredAppHome...) {
		if p != "" {
			if _, err := os.Stat(p); err == nil {
				if info := detectUsableBackend(p); info != nil {
					return info
				}
			}
		}
	}
	return nil
}

// executablePath is os.Executable, replaceable in tests.
var executablePath = os.Executable

func backendSearchPaths(configuredAppHome ...string) []string {
	home := os.Getenv("HOME")
	if home == "" {
		home, _ = os.UserHomeDir()
	}
	appHome := ""
	explicitAppHome := false
	for _, candidate := range configuredAppHome {
		if candidate = strings.TrimSpace(candidate); candidate != "" {
			appHome = candidate
			explicitAppHome = true
			break
		}
	}
	if appHome == "" {
		// backends.AppHome already handles LLM_APP_HOME, validated executable
		// ancestry, the recorded app-home pointer, and bounded discovery. Using
		// that shared resolver prevents ~/.local/bin/ggrun from incorrectly
		// treating ~/.local as the state tree while the configured install lives
		// elsewhere.
		appHome = backends.AppHome()
	}
	paths := []string{
		os.Getenv("LLAMA_SERVER"),
		filepath.Join(appHome, ".bin", "llama-server-cuda"),
		filepath.Join(appHome, ".bin", "llama-server-cuda.exe"),
		filepath.Join(appHome, ".bin", "ik_llama-server-cuda"),
		filepath.Join(appHome, ".bin", "ik_llama-server-cuda.exe"),
		filepath.Join(appHome, ".bin", "llama-server-vulkan"),
		filepath.Join(appHome, ".bin", "llama-server-vulkan.exe"),
		filepath.Join(appHome, ".bin", "llama-server"),
		filepath.Join(appHome, ".bin", "llama-server.exe"),
		filepath.Join(appHome, "bin", "llama-server"),
		filepath.Join(appHome, "bin", "llama-server.exe"),
		filepath.Join(appHome, ".src", "llama.cpp", "build-cuda", "bin", "llama-server"),
		filepath.Join(appHome, ".src", "llama.cpp", "build-cuda", "bin", "llama-server.exe"),
		filepath.Join(appHome, ".src", "ik_llama.cpp", "build", "bin", "llama-server"),
		filepath.Join(appHome, ".src", "ik_llama.cpp", "build", "bin", "llama-server.exe"),
		filepath.Join(appHome, ".src", "llama.cpp", "build-vulkan", "bin", "llama-server"),
		filepath.Join(appHome, ".src", "llama.cpp", "build-vulkan", "bin", "llama-server.exe"),
		filepath.Join(appHome, ".src", "llama.cpp", "build", "bin", "llama-server"),
		filepath.Join(appHome, ".src", "llama.cpp", "build", "bin", "llama-server.exe"),
	}
	// The installer links llama-server beside the ggrun it installs and asks
	// the user to put that directory on PATH. Without PATH (a launcher started
	// by its absolute path, a service, a fresh shell) that sibling was never
	// considered and a correct fresh install reported no backend. Last, so no
	// existing installation's choice changes.
	if exe, err := executablePath(); err == nil && exe != "" {
		dir := filepath.Dir(exe)
		paths = append(paths, filepath.Join(dir, "llama-server"), filepath.Join(dir, "llama-server.exe"))
	}
	// A configured APP_HOME is an explicit installation boundary. Global
	// detection still runs after these paths in selectBackend/findBackend, but
	// ad-hoc source trees under $HOME must not jump ahead of that detection or
	// override the selected production tree.
	if explicitAppHome {
		return paths
	}
	return append(paths,
		filepath.Join(home, "ik_llama.cpp", "build", "bin", "llama-server"),
		filepath.Join(home, "ik_llama.cpp", "build", "bin", "llama-server.exe"),
		filepath.Join(home, "llama.cpp", "build-cuda", "bin", "llama-server"),
		filepath.Join(home, "llama.cpp", "build-cuda", "bin", "llama-server.exe"),
		filepath.Join(home, "llama.cpp", "build-vulkan", "bin", "llama-server"),
		filepath.Join(home, "llama.cpp", "build-vulkan", "bin", "llama-server.exe"),
		filepath.Join(home, "llama.cpp", "build", "bin", "llama-server"),
		filepath.Join(home, "llama.cpp", "build", "bin", "llama-server.exe"),
		"/usr/local/bin/llama-server",
		"/usr/bin/llama-server",
	)
}

// backendLoaderFailed reports a binary that cannot even load (missing NCCL,
// wrong ELF, etc.). Those must not win auto-selection over a working Vulkan/CPU
// backend sitting next to them.
func backendLoaderFailed(help string) bool {
	return strings.Contains(help, "cannot open shared object file") ||
		strings.Contains(help, "error while loading shared libraries") ||
		strings.Contains(help, "Exec format error") ||
		strings.Contains(help, "cannot execute binary file")
}

func detectUsableBackend(path string) *backendInfo {
	info := detectBackend(path)
	if info == nil || backendLoaderFailed(info.Help) {
		return nil
	}
	return info
}

// detectBackend runs --help to determine if this is ik_llama.cpp fork.
// llama-server --help returns exit code 1, so we check the output regardless of error.
func detectBackend(path string) *backendInfo {
	info := &backendInfo{Path: path, Tag: "llama", Dialect: "llama"}
	cmd, finish := boundexec.Command(boundexec.ProbeTimeout, path, "--help")
	if hubDir, ok, _ := libhub.Setup(path); ok {
		defer libhub.Cleanup(hubDir)
		cmd.Env = libhub.ApplyHubToChildEnv(os.Environ(), hubDir)
	}
	out, helpErr := cmd.CombinedOutput()
	boundexec.Report(finish(helpErr), "backend capabilities read from partial help output")
	help := stableBackendProbeOutput(string(out))
	info.Help = help
	info.Version = backendVersionOutput(path)
	info.Identity = backendBuildIdentityFrom(path, info.Version)
	lowerBase := strings.ToLower(filepath.Base(path))
	lowerDir := strings.ToLower(filepath.Dir(path))
	if strings.Contains(help, "ikawrakow") || strings.Contains(help, "split-mode-graph") {
		info.IsIK = true
		info.Tag = "ik_llama"
		info.Dialect = "ik_llama"
	} else if strings.Contains(lowerBase, "vulkan") || strings.Contains(lowerDir, "build-vulkan") {
		info.Tag = "vulkan"
		info.Dialect = "vulkan"
	} else if runtime.GOOS == "darwin" {
		// macOS llama.cpp builds default to Metal; placement must not emit
		// CUDA/Vulkan device-routing flags for them.
		info.Tag = "metal"
		info.Dialect = "metal"
	}
	if strings.Contains(help, "--reasoning") {
		info.SupportsReasoning = true
	}
	if backendParsesLoadMode(help) {
		server.RegisterLoadModeBackend(path)
		// ggrun now states the mapping choice to these builds instead of
		// inheriting their "auto" default, which disables mapping when a device
		// lacks mmap support. Evidence recorded under the old translation is
		// therefore re-measured rather than reused.
		info.Identity += "+" + loadModeTranslationVersion
	}
	info.CPUExpertMMapCapability, info.CPUExpertMMapEvidence = probedCPUExpertMMapCapability(info)
	return info
}

// backendParsesLoadMode reports a backend whose loader is driven by
// --load-mode. Such backends default to "auto", which turns mapping off when
// any device lacks mmap support, and some still accept --mmap/--no-mmap only as
// deprecated aliases. Translating every such backend states ggrun's mapping
// choice explicitly at process start while the planner's own argv, and every
// argv-keyed evidence record, stays unchanged.
func backendParsesLoadMode(help string) bool {
	return helpHasExactFlag(help, "--load-mode")
}

// probedCPUExpertMMapCapability classifies loader memory behavior from the
// backend binary probe, not from the user-facing selection tag. ik-derived
// loaders are known to copy CPU experts into anonymous CUDA-host buffers.
// A successfully probed non-ik llama-server uses the reviewed mapped-CPU loader
// family. Empty/broken help is deliberately unknown and therefore resident-only
// until live evidence or an updated reviewed classifier says otherwise.
func probedCPUExpertMMapCapability(info *backendInfo) (placement.CPUExpertMMapCapability, string) {
	if info == nil {
		return placement.CPUExpertMMapUnknown, "backend probe unavailable"
	}
	identity := strings.TrimSpace(info.Identity)
	if identity == "" {
		identity = filepath.Base(info.Path)
	}
	if info.IsIK || placement.BackendUsesAnonymousCPUExperts(backendDialect(info)) {
		return placement.CPUExpertMMapAnonymous, "help-probed anonymous CPU-expert loader: " + identity
	}
	if strings.TrimSpace(info.Help) == "" || backendLoaderFailed(info.Help) {
		return placement.CPUExpertMMapUnknown, "loader memory behavior not proven: " + identity
	}
	return placement.CPUExpertMMapFileBacked, "help-probed mapped CPU-expert loader: " + identity
}

// backendLogLine matches llama.cpp's common_log prefix: elapsed time since
// process start, then a level letter ("0.00.000.407 I srv  llama_server: ...").
var backendLogLine = regexp.MustCompile(`^\d+\.\d{2}\.\d{3}\.\d{3} [DIWE] `)

// stableBackendProbeOutput drops the backend's own timestamped log lines from
// --version/--help output. Those lines carry a per-run elapsed time, and since
// llama.cpp began logging one on startup, hashing the raw output gave the same
// build a new identity on every launch: every cache keyed on it missed, so
// each relaunch repeated calibration (observed live, 2026-09-24).
func stableBackendProbeOutput(out string) string {
	lines := strings.Split(out, "\n")
	kept := lines[:0]
	for _, line := range lines {
		if !backendLogLine.MatchString(line) {
			kept = append(kept, line)
		}
	}
	return strings.Join(kept, "\n")
}

func backendBuildIdentity(path string) string {
	return backendBuildIdentityFrom(path, backendVersionOutput(path))
}

// loadModeTranslationVersion versions evidence for --load-mode builds: v2
// states an explicit mapping mode when the argv has none.
const loadModeTranslationVersion = "load-mode-v2"

// backendVersionOutput is the build's stable --version text.
func backendVersionOutput(path string) string {
	cmd, finish := boundexec.Command(boundexec.ProbeTimeout, path, "--version")
	if hubDir, ok, _ := libhub.Setup(path); ok {
		defer libhub.Cleanup(hubDir)
		cmd.Env = libhub.ApplyHubToChildEnv(os.Environ(), hubDir)
	}
	out, err := cmd.CombinedOutput()
	boundexec.Report(finish(err), "backend version unknown")
	return strings.TrimSpace(stableBackendProbeOutput(string(out)))
}

func backendBuildIdentityFrom(path, version string) string {
	material := version
	if fi, err := os.Stat(path); err == nil {
		material += fmt.Sprintf("\n%s\n%d\n%d", filepath.Base(path), fi.Size(), fi.ModTime().UnixNano())
	}
	if material == "" {
		material = path
	}
	sum := sha256.Sum256([]byte(material))
	return fmt.Sprintf("%s-%x", filepath.Base(path), sum[:12])
}

// AI Tune was removed (review decision D6): the launch optimizer measures and
// promotes configurations itself.
const aiTuneRemovedText = "AI Tune was removed; ggrun's launch optimizer now measures and chooses the configuration (see --calibrate)"

func errAITuneRemoved(flag string) error {
	return fmt.Errorf("%s: %s", flag, aiTuneRemovedText)
}

func aiTuneRemoved(what string) {
	fmt.Fprintf(os.Stderr, "%s: %s\n", what, aiTuneRemovedText)
	os.Exit(2)
}
