//go:build linux

package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/raketenkater/ggrun/pkg/gguf"
	modelstore "github.com/raketenkater/ggrun/pkg/models"
	"golang.org/x/sys/unix"
)

// Exit codes of the hidden helper.
const (
	cacheHoldExitFailed = 1
	cacheHoldExitBusy   = 3 // another hold's state file exists
)

const cacheHoldUsage = `Usage:
  ggrun cache hold <model.gguf> [--budget-gib N]   lock the model's resident bytes in RAM
  ggrun cache release [<model.gguf>]               stop the hold and unlock
  ggrun cache status                               show what is held
`

func cmdCache(args []string) {
	if len(args) == 0 {
		fmt.Fprint(os.Stderr, cacheHoldUsage)
		os.Exit(2)
	}
	cfg := loadConfigOrExit()
	env := cacheHoldEnv{
		out: os.Stdout, cacheDir: cfg.CacheDir, modelDir: cfg.ModelDir,
		memlock: memlockLimit, memTotal: memTotalBytes, startTime: procStartTime,
		poll: time.Second, stopWait: 10 * time.Second,
	}
	var err error
	switch args[0] {
	case "hold":
		err = env.hold(args[1:])
	case "release":
		err = env.release(args[1:])
	case "status":
		err = env.status()
	default:
		fmt.Fprint(os.Stderr, cacheHoldUsage)
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
}

type cacheHoldEnv struct {
	out       io.Writer
	cacheDir  string
	modelDir  string
	exe       string // "" = os.Executable()
	memlock   func() int64
	memTotal  func() int64
	startTime func(int) string
	poll      time.Duration
	stopWait  time.Duration
}

func memlockLimit() int64 {
	var rl unix.Rlimit
	if err := unix.Getrlimit(unix.RLIMIT_MEMLOCK, &rl); err != nil {
		return 0
	}
	if rl.Cur == unix.RLIM_INFINITY || rl.Cur > math.MaxInt64 {
		return math.MaxInt64
	}
	return int64(rl.Cur)
}

func memTotalBytes() int64 {
	data, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return 0
	}
	for _, line := range strings.Split(string(data), "\n") {
		if f := strings.Fields(line); len(f) >= 2 && f[0] == "MemTotal:" {
			kb, _ := strconv.ParseInt(f[1], 10, 64)
			return kb << 10
		}
	}
	return 0
}

func parseCacheHoldArgs(args []string) (model string, budget int64, err error) {
	for i := 0; i < len(args); i++ {
		a := args[i]
		v, hasValue := "", false
		if name, val, ok := strings.Cut(a, "="); ok && name == "--budget-gib" {
			a, v, hasValue = name, val, true
		}
		switch {
		case a == "--budget-gib":
			if !hasValue {
				if i+1 >= len(args) {
					return "", 0, errors.New("--budget-gib needs a value")
				}
				i++
				v = args[i]
			}
			g, perr := strconv.ParseFloat(v, 64)
			if perr != nil || g <= 0 || g > 1<<20 {
				return "", 0, fmt.Errorf("--budget-gib %q: want a positive number of GiB", v)
			}
			budget = int64(g * (1 << 30))
		case strings.HasPrefix(a, "-"):
			return "", 0, fmt.Errorf("unknown flag %s", a)
		case model != "":
			return "", 0, fmt.Errorf("one model only (got %s and %s)", model, a)
		default:
			model = a
		}
	}
	if model == "" {
		return "", 0, errors.New("ggrun cache hold needs a model path")
	}
	return model, budget, nil
}

// planCacheHold resolves the shard files and builds the lock plan.
func (e cacheHoldEnv) planCacheHold(model string, requested int64) (*cacheHoldPlan, string, error) {
	key := cacheHoldModelKey(model, e.modelDir)
	files, _, err := modelstore.ResolveGGUFShardFiles(key)
	if err != nil {
		return nil, "", fmt.Errorf("model %s: %w", key, err)
	}
	profile, err := parseModel(key)
	if err != nil {
		return nil, "", fmt.Errorf("parsing %s: %w", key, err)
	}
	sizes := make([]int64, len(files))
	for i, f := range files {
		st, err := os.Stat(f)
		if err != nil {
			return nil, "", err
		}
		sizes[i] = st.Size()
	}
	lookup, err := cacheHoldLookupRanges(files, gguf.ReadTensorRanges)
	if err != nil {
		return nil, "", err
	}
	ranges, excluded, err := cacheHoldRanges(files, sizes, profile.SparseLookupRanges, profile.SparseLookupBytes, lookup, int64(os.Getpagesize()))
	if err != nil {
		return nil, "", err
	}
	var planned int64
	for _, r := range ranges {
		planned += r.Bytes
	}
	budget, why, err := cacheHoldBudget(planned, requested, e.memlock(), e.memTotal())
	if err != nil {
		return nil, "", err
	}
	return &cacheHoldPlan{Model: key, Files: files, Sizes: sizes, Ranges: ranges, Planned: planned, Budget: budget, Sparse: excluded}, why, nil
}

func (e cacheHoldEnv) hold(args []string) error {
	model, requested, err := parseCacheHoldArgs(args)
	if err != nil {
		return err
	}
	statePath := cacheHoldStatePath(e.cacheDir)
	live, stale, err := liveCacheHold(statePath, e.startTime)
	if err != nil {
		return err
	}
	e.reportStale(stale)
	key := cacheHoldModelKey(model, e.modelDir)
	if live != nil {
		if live.Model == key {
			fmt.Fprintf(e.out, "[cache] already held by pid %d: %s locked (%s); nothing to do\n", live.PID, cacheSize(live.Locked), live.Phase)
			return nil
		}
		return fmt.Errorf("pid %d already holds %s; run ggrun cache release first", live.PID, live.Model)
	}
	plan, why, err := e.planCacheHold(model, requested)
	if err != nil {
		return err
	}
	fmt.Fprintf(e.out, "[cache] hold %s: %s in %d ranges of %d file(s)", plan.Model, cacheSize(plan.Planned), len(plan.Ranges), len(plan.Files))
	if plan.Sparse > 0 {
		fmt.Fprintf(e.out, "; lookup tables (%s) stay unlocked", cacheSize(plan.Sparse))
	}
	fmt.Fprintf(e.out, "; budget %s (%s)\n", cacheSize(plan.Budget), why)
	fmt.Fprintln(e.out, cacheHoldLoadModeWarning)
	return e.startHelper(plan, statePath)
}

func (e cacheHoldEnv) reportStale(stale *cacheHoldState) {
	if stale == nil {
		return
	}
	if stale.PID > 0 {
		fmt.Fprintf(e.out, "[cache] removed stale state of pid %d (%s), which no longer runs\n", stale.PID, stale.Model)
	} else {
		fmt.Fprintf(e.out, "[cache] removed an unreadable state file: %s\n", stale.Note)
	}
}

// startHelper starts the detached helper, feeds it the plan and follows its
// state file until everything within the budget is locked. Ctrl-C stops only
// the following: the helper runs in its own session.
func (e cacheHoldEnv) startHelper(plan *cacheHoldPlan, statePath string) error {
	if err := os.MkdirAll(e.cacheDir, 0o755); err != nil {
		return err
	}
	exe := e.exe
	if exe == "" {
		var err error
		if exe, err = os.Executable(); err != nil {
			return err
		}
	}
	logPath := filepath.Join(e.cacheDir, cacheHoldLogName)
	logFile, err := os.OpenFile(logPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		return err
	}
	defer logFile.Close()
	if abs, err := filepath.Abs(statePath); err == nil {
		statePath = abs
	}
	cmd := exec.Command(exe, cacheHoldCommand, "--state", statePath)
	// Run from / so the long-lived helper keeps no working directory busy.
	cmd.Dir = "/"
	cmd.Stdout, cmd.Stderr = logFile, logFile
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return err
	}
	if err := cmd.Start(); err != nil {
		return err
	}
	exited := make(chan int, 1)
	go func() {
		err := cmd.Wait()
		code := 0
		if exit, ok := err.(*exec.ExitError); ok {
			code = exit.ExitCode()
		} else if err != nil {
			code = cacheHoldExitFailed
		}
		exited <- code
	}()
	if err := json.NewEncoder(stdin).Encode(plan); err != nil {
		_ = cmd.Process.Kill()
		return fmt.Errorf("handing the plan to the helper: %w", err)
	}
	_ = stdin.Close()
	pid := cmd.Process.Pid

	interrupt := make(chan os.Signal, 1)
	signal.Notify(interrupt, os.Interrupt)
	defer signal.Stop(interrupt)
	tick := time.NewTicker(e.poll)
	defer tick.Stop()
	lastPrint, lastLocked := time.Time{}, int64(-1)
	for {
		select {
		case code := <-exited:
			tail := cacheHoldLogTail(logPath)
			if code == cacheHoldExitBusy {
				return fmt.Errorf("another cache hold started meanwhile; see ggrun cache status")
			}
			return fmt.Errorf("the hold helper (pid %d) exited %d before holding anything: %s (log %s)", pid, code, tail, logPath)
		case <-interrupt:
			fmt.Fprintf(e.out, "\n[cache] stopped following; helper pid %d keeps locking. See ggrun cache status, or ggrun cache release\n", pid)
			return nil
		case <-tick.C:
		}
		st, err := readCacheHoldState(statePath)
		if err != nil || st == nil || st.PID != pid {
			continue
		}
		if st.Phase == "held" {
			fmt.Fprintf(e.out, "[cache] held: pid %d keeps %s of %s locked", pid, cacheSize(st.Locked), cacheSize(st.Planned))
			if rest := st.Planned - st.Locked; rest > 0 {
				fmt.Fprintf(e.out, "; NOT locked: %s (%s)", cacheSize(rest), st.Note)
			}
			fmt.Fprintf(e.out, ". Release with: ggrun cache release\n")
			return nil
		}
		if st.Locked != lastLocked && time.Since(lastPrint) >= 10*e.poll {
			fmt.Fprintf(e.out, "[cache] locking: %s of %s\n", cacheSize(st.Locked), cacheSize(st.Budget))
			lastPrint, lastLocked = time.Now(), st.Locked
		}
	}
}

func cacheHoldLogTail(path string) string {
	data, _ := os.ReadFile(path)
	lines := strings.Split(strings.TrimSpace(string(data)), "\n")
	if len(lines) == 0 || lines[len(lines)-1] == "" {
		return "no output"
	}
	return lines[len(lines)-1]
}

func (e cacheHoldEnv) release(args []string) error {
	if len(args) > 1 {
		return errors.New("usage: ggrun cache release [<model.gguf>]")
	}
	statePath := cacheHoldStatePath(e.cacheDir)
	live, stale, err := liveCacheHold(statePath, e.startTime)
	if err != nil {
		return err
	}
	e.reportStale(stale)
	if live == nil {
		fmt.Fprintln(e.out, "[cache] nothing is held")
		return nil
	}
	if len(args) == 1 {
		if key := cacheHoldModelKey(args[0], e.modelDir); key != live.Model {
			return fmt.Errorf("pid %d holds %s, not %s; nothing released", live.PID, live.Model, key)
		}
	}
	if err := stopCacheHold(live, e.startTime, e.stopWait); err != nil {
		return err
	}
	// The helper removes its own state file on SIGTERM; after a SIGKILL this does.
	if st, _ := readCacheHoldState(statePath); st != nil && st.PID == live.PID && st.Start == live.Start {
		_ = os.Remove(statePath)
	}
	fmt.Fprintf(e.out, "[cache] released %s (pid %d, %s unlocked)\n", live.Model, live.PID, cacheSize(live.Locked))
	return nil
}

// stopCacheHold ends the helper by PID and start time, never by name:
// SIGTERM, then SIGKILL after wait. Each signal is preceded by the identity
// check, so a PID reused meanwhile is never signalled.
func stopCacheHold(st *cacheHoldState, startTime func(int) string, wait time.Duration) error {
	for _, sig := range []syscall.Signal{syscall.SIGTERM, syscall.SIGKILL} {
		if !cacheHoldAlive(st, startTime) {
			return nil
		}
		if err := syscall.Kill(st.PID, sig); err != nil && !errors.Is(err, syscall.ESRCH) {
			return fmt.Errorf("signalling hold pid %d: %w", st.PID, err)
		}
		for deadline := time.Now().Add(wait); time.Now().Before(deadline); time.Sleep(50 * time.Millisecond) {
			if !cacheHoldAlive(st, startTime) {
				return nil
			}
		}
	}
	return fmt.Errorf("hold pid %d did not exit after SIGKILL", st.PID)
}

func (e cacheHoldEnv) status() error {
	live, stale, err := liveCacheHold(cacheHoldStatePath(e.cacheDir), e.startTime)
	if err != nil {
		return err
	}
	e.reportStale(stale)
	if live == nil {
		fmt.Fprintln(e.out, "[cache] nothing is held")
		return nil
	}
	fmt.Fprintf(e.out, "[cache] pid %d (since %s) holds %s\n", live.PID, live.Since, live.Model)
	fmt.Fprintf(e.out, "[cache] %s: %s locked of %s planned (budget %s)", live.Phase, cacheSize(live.Locked), cacheSize(live.Planned), cacheSize(live.Budget))
	if live.Sparse > 0 {
		fmt.Fprintf(e.out, "; lookup tables %s unlocked by design", cacheSize(live.Sparse))
	}
	fmt.Fprintln(e.out)
	if live.Note != "" {
		fmt.Fprintf(e.out, "[cache] not locked: %s (%s)\n", cacheSize(live.Planned-live.Locked), live.Note)
	}
	return nil
}

// runCacheHoldHelper runs the hidden subcommand and exits; any other argv
// returns at once.
func runCacheHoldHelper(args []string) {
	if len(args) > 0 && args[0] == cacheHoldCommand {
		os.Exit(cacheHoldHelperMain(args[1:], os.Stdin, newMlockFiles().lock))
	}
}

// cacheHoldHelperMain reads the plan from stdin, claims the state file,
// locks, then holds until SIGTERM or SIGINT.
func cacheHoldHelperMain(args []string, in io.Reader, lock func(path string, off, n int64) error) int {
	fs := flag.NewFlagSet(cacheHoldCommand, flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	statePath := fs.String("state", "", "state file")
	if err := fs.Parse(args); err != nil || *statePath == "" {
		fmt.Fprintf(os.Stderr, "ggrun %s: --state is required (internal command of ggrun cache hold)\n", cacheHoldCommand)
		return cacheHoldExitFailed
	}
	var plan cacheHoldPlan
	if err := json.NewDecoder(in).Decode(&plan); err != nil {
		fmt.Fprintf(os.Stderr, "reading the plan: %v\n", err)
		return cacheHoldExitFailed
	}
	for i, f := range plan.Files {
		if st, err := os.Stat(f); err != nil || i >= len(plan.Sizes) || st.Size() != plan.Sizes[i] {
			fmt.Fprintf(os.Stderr, "%s changed since the plan was made\n", f)
			return cacheHoldExitFailed
		}
	}
	signals := make(chan os.Signal, 1)
	signal.Notify(signals, syscall.SIGTERM, syscall.SIGINT)
	var stopped atomic.Bool
	go func() { <-signals; stopped.Store(true) }()

	pid := os.Getpid()
	st := cacheHoldState{PID: pid, Start: procStartTime(pid), Model: plan.Model, Planned: plan.Planned,
		Budget: plan.Budget, Sparse: plan.Sparse, Phase: "locking", Since: time.Now().Format(time.RFC3339),
		Files: plan.Files, Sizes: plan.Sizes}
	if st.Start == "" {
		fmt.Fprintln(os.Stderr, "cannot read own start time from /proc")
		return cacheHoldExitFailed
	}
	if err := writeCacheHoldState(*statePath, &st, true); err != nil {
		if errors.Is(err, os.ErrExist) {
			fmt.Fprintln(os.Stderr, "another cache hold owns the state file")
			return cacheHoldExitBusy
		}
		fmt.Fprintf(os.Stderr, "writing state: %v\n", err)
		return cacheHoldExitFailed
	}
	removeOwn := func() {
		if cur, _ := readCacheHoldState(*statePath); cur != nil && cur.PID == pid && cur.Start == st.Start {
			_ = os.Remove(*statePath)
		}
	}
	lastWrite := time.Now()
	locked, note := lockCacheHoldRanges(plan.Ranges, plan.Budget, cacheHoldChunk, lock, stopped.Load, func(n int64) {
		st.Locked = n
		if time.Since(lastWrite) >= time.Second {
			_ = writeCacheHoldState(*statePath, &st, false)
			lastWrite = time.Now()
		}
	})
	fmt.Fprintf(os.Stderr, "locked %d of %d bytes; %s\n", locked, plan.Planned, note)
	if locked == 0 || stopped.Load() {
		removeOwn()
		if stopped.Load() {
			return 0
		}
		return cacheHoldExitFailed
	}
	st.Locked, st.Note, st.Phase = locked, note, "held"
	if err := writeCacheHoldState(*statePath, &st, false); err != nil {
		fmt.Fprintf(os.Stderr, "writing state: %v\n", err)
		removeOwn()
		return cacheHoldExitFailed
	}
	for !stopped.Load() {
		time.Sleep(200 * time.Millisecond)
	}
	removeOwn()
	return 0
}

// mlockFiles maps each shard read-only once and locks byte ranges of it.
type mlockFiles struct{ maps map[string][]byte }

func newMlockFiles() *mlockFiles { return &mlockFiles{maps: map[string][]byte{}} }

func (m *mlockFiles) lock(path string, off, n int64) error {
	data, ok := m.maps[path]
	if !ok {
		f, err := os.Open(path)
		if err != nil {
			return err
		}
		st, err := f.Stat()
		if err != nil {
			f.Close()
			return err
		}
		data, err = unix.Mmap(int(f.Fd()), 0, int(st.Size()), unix.PROT_READ, unix.MAP_SHARED)
		f.Close()
		if err != nil {
			return fmt.Errorf("mmap: %w", err)
		}
		m.maps[path] = data
	}
	if off < 0 || n <= 0 || off+n > int64(len(data)) {
		return fmt.Errorf("range %d+%d outside the %d-byte mapping", off, n, len(data))
	}
	chunk := data[off : off+n]
	// Ask for the whole chunk at once: large reads instead of one fault per page.
	_ = unix.Madvise(chunk, unix.MADV_WILLNEED)
	return unix.Mlock(chunk)
}
