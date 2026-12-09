//go:build linux

package main

import (
	"bufio"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/raketenkater/ggrun/pkg/server"
)

// The mixed-vendor mode's thermal and power watchdog (opt-in: it runs only
// in the mode, with an AMD card selected and at least one limit configured,
// mixed_thermal.go).
//
// Every backend start of the launch gets its own watchdog process: this
// binary re-executed as __mixed-watchdog, in its own process group, so it
// outlives a Ctrl-C or a crash of ggrun for as long as the backend lives.
// Once a second it reads each selected AMD card's watched hwmon sensors and
// stops the backend when a reading reaches a stop, a watched sensor cannot be
// read, or the power cap is above the limit. It stops only the process ggrun
// started and the server behind it (by PID and start time, never by name):
// SIGINT, then SIGTERM, then SIGKILL, a grace period apart. Before that it
// writes a trip file, so ggrun starts no further backend in this launch.
//
// ggrun's side (mixedGuard) refuses each start while a card is at or above a
// stop or a trip happened, and stops the backend (its whole scope) when the
// watchdog fails to arm or ends while the backend runs.

const mixedStopGrace = 10 * time.Second

// procExe is /proc/<pid>/exe, or "" when the process is gone.
func procExe(pid int) string {
	exe, _ := os.Readlink(fmt.Sprintf("/proc/%d/exe", pid))
	return exe
}

// procStat reads ppid and session id from /proc/<pid>/stat.
func procStat(pid int) (ppid, sid int, ok bool) {
	data, err := os.ReadFile(fmt.Sprintf("/proc/%d/stat", pid))
	if err != nil {
		return 0, 0, false
	}
	s := string(data)
	i := strings.LastIndexByte(s, ')')
	if i < 0 {
		return 0, 0, false
	}
	f := strings.Fields(s[i+1:])
	if len(f) < 4 || f[0] == "Z" || f[0] == "X" {
		return 0, 0, false
	}
	ppid, err1 := strconv.Atoi(f[1])
	sid, err2 := strconv.Atoi(f[3])
	return ppid, sid, err1 == nil && err2 == nil
}

// procChildren maps each live pid to its children, in pid order.
func procChildren() map[int][]int {
	out := map[int][]int{}
	entries, _ := os.ReadDir("/proc")
	var pids []int
	for _, e := range entries {
		if pid, err := strconv.Atoi(e.Name()); err == nil {
			pids = append(pids, pid)
		}
	}
	sort.Ints(pids)
	for _, pid := range pids {
		if ppid, _, ok := procStat(pid); ok {
			out[ppid] = append(out[ppid], pid)
		}
	}
	return out
}

// mixedWrapperExes are the launch wrappers the started pid may be: the
// ggrun-scope-watch shell, env, setsid, systemd-run. The server runs as one
// of their descendants.
var mixedWrapperExes = map[string]bool{"sh": true, "dash": true, "bash": true, "env": true, "setsid": true, "systemd-run": true, "nice": true, "taskset": true}

// resolveBackendPID finds the server behind the started pid. The pid itself
// is the server once its exe is no wrapper (env, systemd-run and setsid exec
// in place). Otherwise the server is the wrapper's descendant that leads its
// own session: ggrun-scope-watch starts it with setsid, while its watcher
// subshell (and that one's sleep) stays in the wrapper's session. final is
// false while that session leader is still a wrapper about to exec.
func resolveBackendPID(pid int) (server int, final bool) {
	exe := procExe(pid)
	if exe == "" {
		return 0, false
	}
	if !mixedWrapperExes[filepath.Base(exe)] {
		return pid, true
	}
	children := procChildren()
	queue := append([]int(nil), children[pid]...)
	for len(queue) > 0 {
		p := queue[0]
		queue = queue[1:]
		if _, sid, ok := procStat(p); ok && sid == p {
			e := procExe(p)
			return p, e != "" && !mixedWrapperExes[filepath.Base(e)]
		}
		queue = append(queue, children[p]...)
	}
	return 0, false
}

// stopByPID ends pid, only while it is still the process that started at
// start: SIGINT, SIGTERM, SIGKILL, grace apart. It reports the last signal.
func stopByPID(pid int, start string, grace time.Duration) string {
	gone := func() bool { return procStartTime(pid) != start }
	wait := func() bool {
		deadline := time.Now().Add(grace)
		for time.Now().Before(deadline) {
			if gone() {
				return true
			}
			time.Sleep(100 * time.Millisecond)
		}
		return gone()
	}
	for _, sig := range []syscall.Signal{syscall.SIGINT, syscall.SIGTERM, syscall.SIGKILL} {
		if gone() {
			return "gone"
		}
		_ = syscall.Kill(pid, sig)
		if wait() {
			return sig.String()
		}
	}
	return "still running after SIGKILL"
}

// watchdogConfig is one watchdog run.
type watchdogConfig struct {
	PID      int
	Cards    []string
	Root     string
	Limits   mixedThermalLimits
	Interval time.Duration
	Grace    time.Duration
	Log      io.Writer
	TripFile string
	// Start is the start time ggrun read for PID; a different one means the
	// pid was reused and the watchdog refuses without stopping anything.
	Start string
	Armed func() // called once, after the start check passed
}

// runWatchdog is the watchdog loop. It returns the exit code.
func runWatchdog(cfg watchdogConfig) int {
	logf := func(format string, a ...any) {
		fmt.Fprintf(cfg.Log, "%s "+format+"\n", append([]any{time.Now().UTC().Format("15:04:05")}, a...)...)
	}
	start := procStartTime(cfg.PID)
	if start == "" {
		logf("backend pid %d is not running; nothing to watch", cfg.PID)
		return wdExitServerGone
	}
	if cfg.Start != "" && start != cfg.Start {
		logf("pid %d started at %s, not at %s: not the backend ggrun started; nothing is stopped", cfg.PID, start, cfg.Start)
		return wdExitRefused
	}
	// The started pid may be a wrapper (ggrun-scope-watch runs the server as
	// a setsid child). The real server is resolved and watched too, so it is
	// stopped even when the wrapper dies without passing the stop on.
	server, serverStart := 0, ""
	pending, pendingStart := 0, "" // the session leader seen before its exec
	lock := func(p int, st string) {
		server, serverStart = p, st
		logf("server pid %d is %s (started pid %d is %s)", p, procExe(p), cfg.PID, procExe(cfg.PID))
	}
	resolve := func() {
		if server != 0 {
			return
		}
		p, final := resolveBackendPID(cfg.PID)
		if p <= 0 {
			return
		}
		st := procStartTime(p)
		if st == "" {
			return
		}
		if final {
			lock(p, st)
		} else {
			pending, pendingStart = p, st
		}
	}
	wrapperAlive := func() bool { return procStartTime(cfg.PID) == start }
	serverAlive := func() bool { return server != 0 && procStartTime(server) == serverStart }
	trip := func(code int, why string) int {
		if cfg.TripFile != "" {
			_ = os.WriteFile(cfg.TripFile, []byte(why+"\n"), 0o644)
		}
		resolve()
		if server == 0 && pending != 0 && procStartTime(pending) == pendingStart {
			// Seen but not yet exec'd: still the server's process.
			server, serverStart = pending, pendingStart
		}
		target := cfg.PID
		if server != 0 {
			target = server
		}
		logf("STOP: %s: stopping server pid %d (started pid %d)", why, target, cfg.PID)
		how := "already gone"
		if server != 0 {
			how = stopByPID(server, serverStart, cfg.Grace)
			logf("server pid %d: %s", server, how)
		}
		if wrapperAlive() {
			wh := stopByPID(cfg.PID, start, cfg.Grace)
			logf("started pid %d: %s", cfg.PID, wh)
			if server == 0 {
				how = wh
			}
		}
		logf("backend pid %d ended by %s", target, how)
		return code
	}
	cards, err := mixedCheckCards(cfg.Root, cfg.Cards, cfg.Limits)
	if err != nil {
		return trip(wdExitRefused, "watchdog cannot arm: "+err.Error())
	}
	logf("watchdog pid %d armed for backend pid %d (%s)", os.Getpid(), cfg.PID, procExe(cfg.PID))
	for _, c := range cards {
		logf("watching %s", c.describe())
	}
	if cfg.Armed != nil {
		cfg.Armed()
	}
	wrapperGoneLogged := false
	for tick := 0; ; tick++ {
		resolve()
		w, sv := wrapperAlive(), serverAlive()
		if !w && server == 0 {
			// The wrapper is gone before the server was resolved: watch the
			// session leader seen so far, or stop as unresolvable.
			if pending != 0 && procStartTime(pending) == pendingStart {
				lock(pending, pendingStart)
				sv = true
			} else if pending == 0 {
				return trip(wdExitRefused, fmt.Sprintf("started pid %d is gone and no server was found behind it", cfg.PID))
			}
		}
		if !w && !sv {
			logf("backend pid %d ended", cfg.PID)
			return wdExitServerGone
		}
		if !w && !wrapperGoneLogged {
			wrapperGoneLogged = true
			logf("started pid %d is gone; still watching server pid %d", cfg.PID, server)
		}
		for _, c := range cards {
			r, err := c.read()
			if err != nil {
				return trip(wdExitUnreadable, "sensors unreadable: "+err.Error())
			}
			if tick%10 == 0 {
				logf("%s junction %d mem %d C cap %s W", c.PCI, r.Junction, r.Mem, watts(r.CapUW))
			}
			if why, code := c.verdict(r); why != "" {
				return trip(code, why)
			}
		}
		time.Sleep(cfg.Interval)
	}
}

type multiFlag []string

func (m *multiFlag) String() string     { return strings.Join(*m, ",") }
func (m *multiFlag) Set(v string) error { *m = append(*m, v); return nil }

// mixedWatchdogMain is the hidden subcommand. --sysfs-root, --interval and
// --grace exist for the dry-run script and the tests; the launch passes the
// limits and the cards.
func mixedWatchdogMain(args []string) int {
	fs := flag.NewFlagSet(mixedWatchdogCommand, flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	pid := fs.Int("pid", 0, "backend pid")
	var cards multiFlag
	fs.Var(&cards, "card", "PCI address of a watched card (repeat)")
	var l mixedThermalLimits
	fs.IntVar(&l.JunctionStopC, "junction-stop", 0, "junction stop in C")
	fs.IntVar(&l.JunctionCritMarginC, "junction-crit-margin", 0, "stop this far below each card's temp2_crit")
	fs.IntVar(&l.MemStopC, "mem-stop", 0, "memory stop in C")
	fs.IntVar(&l.MaxCapW, "max-cap-w", 0, "highest allowed power cap in W")
	root := fs.String("sysfs-root", "/", "file-system root of /sys (tests)")
	interval := fs.Duration("interval", time.Second, "reading interval")
	grace := fs.Duration("grace", mixedStopGrace, "time between stop signals")
	logPath := fs.String("log", "", "log file")
	tripFile := fs.String("trip-file", "", "written before a stop")
	startTime := fs.String("start", "", "start time of --pid as ggrun read it (/proc/<pid>/stat field 22)")
	if err := fs.Parse(args); err != nil {
		fmt.Fprintf(os.Stderr, "ggrun %s: %v (internal command of ggrun launch)\n", mixedWatchdogCommand, err)
		return wdExitRefused
	}
	var log io.Writer = io.Discard
	if *logPath != "" {
		f, err := os.OpenFile(*logPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
		if err == nil {
			defer f.Close()
			log = f
		}
	}
	if *pid <= 0 || len(cards) == 0 || !l.on() {
		fmt.Fprintln(log, "watchdog: --pid, at least one --card and one limit are required")
		return wdExitRefused
	}
	return runWatchdog(watchdogConfig{
		PID: *pid, Cards: cards, Root: *root, Limits: l, Interval: *interval, Grace: *grace,
		Log: log, TripFile: *tripFile, Start: *startTime,
		// The only stdout write: ggrun waits for it. Closing stdout afterwards
		// means a gone ggrun can never kill the watchdog with SIGPIPE.
		Armed: func() { fmt.Fprintln(os.Stdout, "armed"); _ = os.Stdout.Close() },
	})
}

// runMixedWatchdog runs the hidden subcommand and exits; any other argv
// returns at once.
func runMixedWatchdog(args []string) {
	if len(args) > 0 && args[0] == mixedWatchdogCommand {
		os.Exit(mixedWatchdogMain(args[1:]))
	}
}

// mixedGuard is ggrun's side: the start check, one watchdog per backend
// start, and the sticky stop.
type mixedGuard struct {
	cards    []string
	limits   mixedThermalLimits
	root     string
	exe      string
	tripFile string
	logDir   string
	armWait  time.Duration
	// stopBackend ends a backend whose watchdog is gone; nil is p.Stop
	// (its whole scope). Tests replace it.
	stopBackend func(*server.Process)
	mu          sync.Mutex
	stopped     string // why no further backend may start
	// watchdogPID is the last watchdog started (for the log and the tests).
	watchdogPID int
}

func (g *mixedGuard) stop(why string) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.stopped == "" {
		g.stopped = why
	}
}

// preStart is server.PreStartCheck.
func (g *mixedGuard) preStart() error {
	g.mu.Lock()
	why := g.stopped
	g.mu.Unlock()
	if why != "" {
		return fmt.Errorf("mixed mode: no further backend starts after: %s", why)
	}
	if data, err := os.ReadFile(g.tripFile); err == nil {
		return fmt.Errorf("mixed mode: the watchdog stopped a backend of this launch: %s", strings.TrimSpace(string(data)))
	}
	if _, err := mixedCheckCards(g.root, g.cards, g.limits); err != nil {
		return fmt.Errorf("mixed mode: refusing to start: %w", err)
	}
	return nil
}

// start is server.StartGuard: it arms a watchdog for p or fails, and
// server.StartWithTimeoutToOptions then stops p.
func (g *mixedGuard) start(p *server.Process) error {
	pid := p.Cmd.Process.Pid
	start := procStartTime(pid)
	if err := g.startWatchdog(p, pid, start); err != nil {
		g.stop("watchdog failed to arm: " + err.Error())
		return fmt.Errorf("mixed mode: the watchdog did not arm: %w", err)
	}
	return nil
}

func (g *mixedGuard) startWatchdog(p *server.Process, pid int, start string) error {
	logPath := filepath.Join(g.logDir, fmt.Sprintf("mixed-watchdog-%d.log", pid))
	args := []string{mixedWatchdogCommand, "--pid", strconv.Itoa(pid), "--log", logPath, "--trip-file", g.tripFile}
	if start != "" {
		args = append(args, "--start", start)
	}
	for _, c := range g.cards {
		args = append(args, "--card", c)
	}
	for _, f := range []struct {
		name string
		v    int
	}{{"--junction-stop", g.limits.JunctionStopC}, {"--junction-crit-margin", g.limits.JunctionCritMarginC}, {"--mem-stop", g.limits.MemStopC}, {"--max-cap-w", g.limits.MaxCapW}} {
		if f.v > 0 {
			args = append(args, f.name, strconv.Itoa(f.v))
		}
	}
	if g.root != "/" {
		args = append(args, "--sysfs-root", g.root)
	}
	cmd := exec.Command(g.exe, args...)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	out, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	if err := cmd.Start(); err != nil {
		return err
	}
	armed := make(chan bool, 1)
	go func() {
		line, _ := bufio.NewReader(out).ReadString('\n')
		armed <- strings.TrimSpace(line) == "armed"
	}()
	select {
	case ok := <-armed:
		if !ok {
			_ = cmd.Wait()
			return fmt.Errorf("it exited before arming (log %s)", logPath)
		}
	case <-time.After(g.armWait):
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		return fmt.Errorf("no answer within %s (log %s)", g.armWait, logPath)
	}
	g.mu.Lock()
	g.watchdogPID = cmd.Process.Pid
	g.mu.Unlock()
	fmt.Fprintf(os.Stderr, "[mixed] watchdog pid %d armed for backend pid %d (/proc/%d/exe = %s) on %s (log %s)\n", cmd.Process.Pid, pid, pid, procExe(pid), strings.Join(g.cards, ", "), logPath)
	go func() {
		err := cmd.Wait()
		code := 0
		if exit, ok := err.(*exec.ExitError); ok {
			code = exit.ExitCode()
		}
		if code != wdExitServerGone {
			why := fmt.Sprintf("the watchdog of backend pid %d exited %d (log %s)", pid, code, logPath)
			if data, rerr := os.ReadFile(g.tripFile); rerr == nil {
				why = fmt.Sprintf("the watchdog stopped backend pid %d: %s (log %s)", pid, strings.TrimSpace(string(data)), logPath)
			}
			g.stop(why)
			fmt.Fprintf(os.Stderr, "[mixed] %s\n", why)
		}
		if start != "" && procStartTime(pid) == start {
			why := fmt.Sprintf("the watchdog of backend pid %d ended (exit %d) while the backend runs", pid, code)
			g.stop(why)
			fmt.Fprintf(os.Stderr, "[mixed] %s: stopping the backend\n", why)
			if g.stopBackend != nil {
				g.stopBackend(p)
			} else {
				_ = p.Stop()
			}
		}
	}()
	return nil
}

// mixedTripFile is the trip file of one ggrun launch, named by its pid and
// start time so a later launch that reuses the pid never reads it.
func mixedTripFile(dir string, pid int, start string) string {
	return filepath.Join(dir, fmt.Sprintf("mixed-trip-%d-%s", pid, start))
}

// removeStaleTripFiles deletes the trip files of launches that have ended
// (their pid no longer runs with the recorded start time). The file of a
// running launch stays: it keeps that launch's stop sticky.
func removeStaleTripFiles(dir string) {
	names, _ := filepath.Glob(filepath.Join(dir, "mixed-trip-*"))
	for _, name := range names {
		var pid int
		var start string
		rest := strings.TrimPrefix(filepath.Base(name), "mixed-trip-")
		i := strings.IndexByte(rest, '-')
		if i > 0 {
			pid, _ = strconv.Atoi(rest[:i])
			start = rest[i+1:]
		}
		if pid > 0 && start != "" && procStartTime(pid) == start {
			continue
		}
		_ = os.Remove(name)
	}
}

// installMixedGuard arms the watchdog for a mixed launch with an AMD card
// and at least one configured limit, and sets the server's start hooks.
// ggrun stops a backend whose watchdog ends while ggrun runs; a watchdog
// killed after ggrun has exited leaves the server unwatched.
// Without either it leaves the hooks nil: today's launch. It refuses the
// launch when a card fails the start check.
func installMixedGuard(req *launchRequest, limits mixedThermalLimits, logDir string) error {
	cards := mixedSelectedAMDCards(req)
	if req == nil || !req.MixedVendorVulkan || len(cards) == 0 {
		return nil
	}
	if !limits.on() {
		fmt.Fprintln(os.Stderr, "[mixed] watchdog off: no MIXED_JUNCTION_STOP_C, MIXED_JUNCTION_CRIT_MARGIN_C, MIXED_MEM_STOP_C or MIXED_POWER_CAP_W is set")
		return nil
	}
	exe, err := os.Executable()
	if err != nil {
		return fmt.Errorf("mixed mode: cannot find this binary to start the watchdog: %w", err)
	}
	if logDir == "" {
		logDir = os.TempDir()
	}
	if err := os.MkdirAll(logDir, 0o755); err != nil {
		return fmt.Errorf("mixed mode: watchdog log directory: %w", err)
	}
	g := &mixedGuard{cards: cards, limits: limits, root: "/", exe: exe, logDir: logDir, armWait: 10 * time.Second,
		tripFile: mixedTripFile(logDir, os.Getpid(), procStartTime(os.Getpid()))}
	removeStaleTripFiles(logDir)
	if err := g.preStart(); err != nil {
		return err
	}
	parsed, _ := mixedCheckCards(g.root, cards, limits)
	var lines []string
	for _, c := range parsed {
		lines = append(lines, c.describe())
	}
	fmt.Fprintf(os.Stderr, "[mixed] watchdog on %s; each backend start is checked and watched once a second, and stopped by its own PID on a trip\n", strings.Join(lines, "; "))
	server.PreStartCheck = g.preStart
	server.StartGuard = g.start
	return nil
}
