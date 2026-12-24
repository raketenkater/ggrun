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

	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/server"
)

// The watchdog of the AMD temperature stop (amd_guard.go): it runs in every
// launch with an AMD card to watch.
//
// Every backend start of the launch gets its own watchdog process: this
// binary re-executed as __amd-watchdog, in its own process group, so it
// outlives a Ctrl-C or a crash of ggrun for as long as the backend lives.
// Once a second it reads each AMD card's watched hwmon sensors and stops the
// backend when a reading reaches a stop, a watched sensor cannot be read or
// does not answer, or the power cap is above the limit; a card the driver has
// suspended is off and only read again. It stops only the process ggrun started
// and the server behind it (by PID and start time, never by name): SIGINT,
// then SIGTERM, then SIGKILL, a grace period apart. Before that it writes a
// trip file with the kind of the stop, so ggrun starts no further backend in
// this launch. One exception: after a stop because a sensor became unreadable,
// the serving loop may restart the server once the whole start check passes
// again (serving_recovery.go), under a new watchdog.
//
// ggrun's side (amdGuard) refuses each start while a card is at or above a
// stop or a trip happened, and stops the backend (its whole scope) when the
// watchdog fails to arm or ends while the backend runs.

// amdStopGrace is short because a stop may be set at the critical temperature.
// llama-server ends at once on a second signal. A hot or unreadable card gets
// amdHotStopGrace, so its server is killed at most 4 s after the reading.
const (
	amdStopGrace    = 5 * time.Second
	amdHotStopGrace = 2 * time.Second
)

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

// wrapperExes are the launch wrappers the started pid may be: the
// ggrun-scope-watch shell, env, setsid, systemd-run. The server runs as one
// of their descendants.
var wrapperExes = map[string]bool{"sh": true, "dash": true, "bash": true, "env": true, "setsid": true, "systemd-run": true, "nice": true, "taskset": true}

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
	if !wrapperExes[filepath.Base(exe)] {
		return pid, true
	}
	children := procChildren()
	queue := append([]int(nil), children[pid]...)
	for len(queue) > 0 {
		p := queue[0]
		queue = queue[1:]
		if _, sid, ok := procStat(p); ok && sid == p {
			e := procExe(p)
			return p, e != "" && !wrapperExes[filepath.Base(e)]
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
	Limits   amdLimits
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
			// Without the file ggrun still learns of the stop from the exit code.
			if err := os.WriteFile(cfg.TripFile, []byte(amdTripText(code, why)), 0o644); err != nil {
				logf("trip file: %v", err)
			}
		}
		grace := cfg.Grace
		if code == wdExitTemp || code == wdExitUnreadable {
			grace = min(grace, amdHotStopGrace)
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
			how = stopByPID(server, serverStart, grace)
			logf("server pid %d: %s", server, how)
		}
		if wrapperAlive() {
			wh := stopByPID(cfg.PID, start, grace)
			logf("started pid %d: %s", cfg.PID, wh)
			if server == 0 {
				how = wh
			}
		}
		logf("backend pid %d ended by %s", target, how)
		return code
	}
	cards, err := amdCheckCards(cfg.Root, cfg.Cards, cfg.Limits)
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
	sleeping := map[string]bool{}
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
		looks, over := amdLookAtAll(len(cards), false, func(i int) amdLook {
			k := amdLook{card: cards[i]}
			k.asleep, _ = amdPersist(cfg.Root, k.card.PCI, func() (err error) { k.reading, err = k.card.read(); return k.judge(err) })
			return k
		})
		if over != nil {
			return trip(over.code, over.why)
		}
		var errs []error
		for _, k := range looks {
			c, r := k.card, k.reading
			if k.asleep != sleeping[c.PCI] {
				sleeping[c.PCI] = k.asleep
				logf("%s suspended: %v", c.PCI, k.asleep)
			}
			if k.asleep {
				continue
			}
			errs = append(errs, k.err)
			if tick%10 == 0 && k.err == nil {
				line := fmt.Sprintf("%s junction %d mem %d C", c.PCI, r.Junction, r.Mem)
				if c.CapW > 0 {
					line += " cap " + watts(r.CapUW) + " W"
				}
				logf("%s", line)
			}
		}
		if err := amdDecides(errs...); err != nil {
			return trip(wdExitUnreadable, "sensors unreadable: "+err.Error())
		}
		time.Sleep(cfg.Interval)
	}
}

type multiFlag []string

func (m *multiFlag) String() string     { return strings.Join(*m, ",") }
func (m *multiFlag) Set(v string) error { *m = append(*m, v); return nil }

// amdWatchdogMain is the hidden subcommand. --sysfs-root, --interval and
// --grace exist for the dry-run script and the tests; the launch passes the
// limits and the cards.
func amdWatchdogMain(args []string) int {
	fs := flag.NewFlagSet(amdWatchdogCommand, flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	pid := fs.Int("pid", 0, "backend pid")
	var cards multiFlag
	fs.Var(&cards, "card", "PCI address of a watched card (repeat)")
	var l amdLimits
	fs.IntVar(&l.JunctionStopC, "junction-stop", 0, "junction stop in C")
	fs.IntVar(&l.JunctionCritMarginC, "junction-crit-margin", 0, "stop this far below each card's temp2_crit")
	fs.IntVar(&l.MemStopC, "mem-stop", 0, "memory stop in C")
	fs.IntVar(&l.MaxCapW, "max-cap-w", 0, "highest allowed power cap in W")
	root := fs.String("sysfs-root", "/", "file-system root of /sys (tests)")
	interval := fs.Duration("interval", time.Second, "reading interval")
	grace := fs.Duration("grace", amdStopGrace, "time between stop signals")
	logPath := fs.String("log", "", "log file")
	tripFile := fs.String("trip-file", "", "written before a stop")
	startTime := fs.String("start", "", "start time of --pid as ggrun read it (/proc/<pid>/stat field 22)")
	if err := fs.Parse(args); err != nil {
		fmt.Fprintf(os.Stderr, "ggrun %s: %v (internal command of ggrun launch)\n", amdWatchdogCommand, err)
		return wdExitRefused
	}
	// A margin given as 0 is a choice, not an unset one.
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "junction-crit-margin" && l.JunctionCritMarginC == 0 {
			l.MarginZero = true
		}
	})
	var log io.Writer = io.Discard
	if *logPath != "" {
		f, err := os.OpenFile(*logPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
		if err == nil {
			defer f.Close()
			log = f
		}
	}
	if *pid <= 0 || len(cards) == 0 {
		fmt.Fprintln(log, "watchdog: --pid and at least one --card are required")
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

// runAMDWatchdog runs the hidden subcommand and exits; any other argv
// returns at once.
func runAMDWatchdog(args []string) {
	if len(args) > 0 && args[0] == amdWatchdogCommand {
		os.Exit(amdWatchdogMain(args[1:]))
	}
}

// amdGuard is ggrun's side: the start check, one watchdog per backend
// start, and the sticky stop.
type amdGuard struct {
	cards    []string
	host     amdHostChecks
	exe      string
	tripFile string
	logDir   string
	armWait  time.Duration
	// stopBackend ends a backend whose watchdog is gone; nil is p.Stop
	// (its whole scope). Tests replace it.
	stopBackend func(*server.Process)
	mu          sync.Mutex
	stopped     string // why no further backend may start
	// unreadable says stopped is a sensor that could not be read, and nothing
	// else happened: the only stop that lift may end.
	unreadable bool
	// watchdogPID is the last watchdog started (for the log and the tests).
	watchdogPID int
	watched     []amdWatched
}

// amdWatched is a backend with its watchdog; reported closes once ggrun
// has taken in the watchdog's exit code.
type amdWatched struct {
	pid      int
	start    string
	reported chan struct{}
}

// launchAMDGuard is this process's guard; nil when no AMD card is watched.
var launchAMDGuard *amdGuard

// amdStopReason says why the temperature stop ended a backend of this process
// or lets no further one start, or "".
func amdStopReason() string {
	if launchAMDGuard == nil {
		return ""
	}
	why, _ := launchAMDGuard.stopReason()
	return why
}

// amdSensorStop is amdStopReason when the reason is a sensor that became
// unreadable and nothing else.
func amdSensorStop() string {
	if launchAMDGuard == nil {
		return ""
	}
	if why, unreadable := launchAMDGuard.stopReason(); unreadable {
		return why
	}
	return ""
}

// amdSensorsBack is the whole start check while an amdSensorStop stands.
func amdSensorsBack() error { return launchAMDGuard.sensorsBack() }

// amdLiftSensorStop ends an amdSensorStop; any other stop stays.
func amdLiftSensorStop() error {
	if amdSensorStop() == "" {
		return nil
	}
	return launchAMDGuard.lift()
}

// amdWatchedCards are the PCI addresses the temperature stop watches.
func amdWatchedCards() []string {
	if launchAMDGuard == nil {
		return nil
	}
	return launchAMDGuard.cards
}

// stopReason reads the watchdogs' exit codes and the trip file. The watchdog
// of an ended backend is given time to exit: its code confirms the kind of the
// stop, and is the only trace of a trip whose file could not be written.
func (g *amdGuard) stopReason() (why string, unreadable bool) {
	g.mu.Lock()
	watched := append([]amdWatched(nil), g.watched...)
	g.mu.Unlock()
	timeout := time.After(g.armWait)
	for _, b := range watched {
		if procStartTime(b.pid) == b.start {
			continue // still running, and watched
		}
		select {
		case <-b.reported:
			continue
		case <-timeout:
		}
		g.stop(fmt.Sprintf("the watchdog of backend pid %d did not end within %s of its backend", b.pid, g.armWait), false)
		break
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.stopped != "" {
		return g.stopped, g.unreadable
	}
	if data, err := os.ReadFile(g.tripFile); err == nil {
		code, text := parseAMDTrip(string(data))
		return "the watchdog stopped a backend of this launch: " + text, code == wdExitUnreadable
	}
	return "", false
}

// stop records the first reason. A stop that must stay replaces an unreadable
// sensor, never the reverse.
func (g *amdGuard) stop(why string, unreadable bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.stopped == "" || g.unreadable && !unreadable {
		g.stopped, g.unreadable = why, unreadable
	}
}

// sensorsBack runs the whole start check. A card that can be read again but is
// hot, or a wrong cap or fan service, makes the stop permanent.
func (g *amdGuard) sensorsBack() error {
	err := g.host.startCheck(g.cards)
	if err == nil {
		return nil
	}
	if !sensorUnreadable(err) {
		g.stop("a sensor became unreadable, and once it could be read again: "+err.Error(), false)
	}
	return fmt.Errorf("AMD temperature stop: refusing to start: %w", err)
}

// lift ends a stop for an unreadable sensor right before the next start, which
// preStart checks again and start gives a new watchdog.
func (g *amdGuard) lift() error {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.stopped != "" && !g.unreadable {
		return fmt.Errorf("AMD temperature stop: no further backend starts after: %s", g.stopped)
	}
	if err := os.Remove(g.tripFile); err != nil && !os.IsNotExist(err) {
		return fmt.Errorf("AMD temperature stop: the old trip file stays: %w", err)
	}
	g.stopped, g.unreadable = "", false
	return nil
}

// preStart is server.PreStartCheck.
func (g *amdGuard) preStart() error {
	if why, _ := g.stopReason(); why != "" {
		return fmt.Errorf("AMD temperature stop: no further backend starts after: %s", why)
	}
	if err := g.host.startCheck(g.cards); err != nil {
		return fmt.Errorf("AMD temperature stop: refusing to start: %w", err)
	}
	return nil
}

// start is server.StartGuard: it arms a watchdog for p or fails, and
// server.StartWithTimeoutToOptions then stops p. Not arming is always final,
// also when a sensor could not be read.
func (g *amdGuard) start(p *server.Process) error {
	pid := p.Cmd.Process.Pid
	start := procStartTime(pid)
	if err := g.startWatchdog(p, pid, start); err != nil {
		g.stop("watchdog failed to arm: "+err.Error(), false)
		return fmt.Errorf("AMD temperature stop: the watchdog did not arm: %w", err)
	}
	return nil
}

func (g *amdGuard) startWatchdog(p *server.Process, pid int, start string) error {
	logPath := filepath.Join(g.logDir, fmt.Sprintf("amd-watchdog-%d.log", pid))
	args := []string{amdWatchdogCommand, "--pid", strconv.Itoa(pid), "--log", logPath, "--trip-file", g.tripFile}
	if start != "" {
		args = append(args, "--start", start)
	}
	for _, c := range g.cards {
		args = append(args, "--card", c)
	}
	for _, f := range []struct {
		name string
		v    int
	}{{"--junction-stop", g.host.Limits.JunctionStopC}, {"--junction-crit-margin", g.host.Limits.JunctionCritMarginC}, {"--mem-stop", g.host.Limits.MemStopC}, {"--max-cap-w", g.host.Limits.MaxCapW}} {
		if f.v > 0 {
			args = append(args, f.name, strconv.Itoa(f.v))
		}
	}
	if g.host.Limits.MarginZero {
		args = append(args, "--junction-crit-margin", "0")
	}
	if g.host.Root != "/" {
		args = append(args, "--sysfs-root", g.host.Root)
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
			go cmd.Wait()
			return fmt.Errorf("it exited before arming (log %s)", logPath)
		}
	case <-time.After(g.armWait):
		// Not waited for: a watchdog inside a hung read cannot exit.
		_ = cmd.Process.Kill()
		go cmd.Wait()
		return fmt.Errorf("no answer within %s (log %s)", g.armWait, logPath)
	}
	g.mu.Lock()
	g.watchdogPID = cmd.Process.Pid
	reported := make(chan struct{})
	g.watched = append(g.watched, amdWatched{pid, start, reported})
	g.mu.Unlock()
	fmt.Fprintf(os.Stderr, "[launch] AMD temperature stop: watchdog pid %d armed for backend pid %d (/proc/%d/exe = %s) on %s (log %s)\n", cmd.Process.Pid, pid, pid, procExe(pid), strings.Join(g.cards, ", "), logPath)
	go func() {
		err := cmd.Wait()
		code := 0
		if exit, ok := err.(*exec.ExitError); ok {
			code = exit.ExitCode()
		}
		unreadable := code == wdExitUnreadable
		if code != wdExitServerGone {
			why := fmt.Sprintf("the watchdog of backend pid %d exited %d (log %s)", pid, code, logPath)
			if data, rerr := os.ReadFile(g.tripFile); rerr == nil {
				kind, text := parseAMDTrip(string(data))
				unreadable = unreadable && kind == code
				why = fmt.Sprintf("the watchdog stopped backend pid %d: %s (log %s)", pid, text, logPath)
			} else if !os.IsNotExist(rerr) {
				unreadable = false
			}
			g.stop(why, unreadable)
			fmt.Fprintf(os.Stderr, "[launch] AMD temperature stop: %s\n", why)
		}
		close(reported)
		if start != "" && procStartTime(pid) == start {
			why := fmt.Sprintf("the watchdog of backend pid %d ended (exit %d) while the backend runs", pid, code)
			g.stop(why, unreadable)
			fmt.Fprintf(os.Stderr, "[launch] AMD temperature stop: %s: stopping the backend\n", why)
			if g.stopBackend != nil {
				g.stopBackend(p)
			} else {
				_ = p.Stop()
			}
		}
	}()
	return nil
}

// amdTripFile is the trip file of one ggrun launch, named by its pid and
// start time so a later launch that reuses the pid never reads it.
func amdTripFile(dir string, pid int, start string) string {
	return filepath.Join(dir, fmt.Sprintf("amd-trip-%d-%s", pid, start))
}

// removeStaleTripFiles deletes the trip files of launches that have ended
// (their pid no longer runs with the recorded start time). The file of a
// running launch stays: it keeps that launch's stop sticky.
func removeStaleTripFiles(dir string) {
	names, _ := filepath.Glob(filepath.Join(dir, "amd-trip-*"))
	for _, name := range names {
		var pid int
		var start string
		rest := strings.TrimPrefix(filepath.Base(name), "amd-trip-")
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

// installAMDGuard checks the launch's AMD cards and sets the server's start
// hooks, so every backend start is checked and gets a watchdog. ggrun stops a
// backend whose watchdog ends while ggrun runs; a watchdog killed after ggrun
// has exited leaves the server unwatched. A launch without an AMD card leaves
// the hooks nil and prints nothing.
func installAMDGuard(req *launchRequest, caps *detect.Capabilities, be *backendInfo, host amdHostChecks, logDir string) error {
	w := host.watch(req, caps, be)
	if w.Note != "" {
		fmt.Fprintf(os.Stderr, "[launch] %s\n", w.Note)
	}
	if len(w.Cards) == 0 {
		return nil
	}
	exe, err := os.Executable()
	if err != nil {
		return fmt.Errorf("AMD temperature stop: cannot find this binary to start the watchdog: %w", err)
	}
	if logDir == "" {
		logDir = os.TempDir()
	}
	if err := os.MkdirAll(logDir, 0o755); err != nil {
		return fmt.Errorf("AMD temperature stop: watchdog log directory: %w", err)
	}
	g := &amdGuard{cards: w.Cards, host: host, exe: exe, logDir: logDir, armWait: 10 * time.Second,
		tripFile: amdTripFile(logDir, os.Getpid(), procStartTime(os.Getpid()))}
	removeStaleTripFiles(logDir)
	rotateGgrunLogs(logDir, logRetainPerKind)
	if err := g.preStart(); err != nil {
		return err
	}
	if err := host.busyCheck(w); err != nil {
		return fmt.Errorf("AMD temperature stop: refusing to start: %w", err)
	}
	cards, err := amdReadCards(host.Root, w.Cards, host.Limits)
	if err != nil {
		return fmt.Errorf("AMD temperature stop: refusing to start: %w", err)
	}
	fmt.Fprintf(os.Stderr, "[launch] AMD temperature stop: %s; checked before every backend start and once a second; a trip stops only this launch's server\n", describeAMDCards(cards))
	launchAMDGuard = g
	server.PreStartCheck = g.preStart
	server.StartGuard = g.start
	return nil
}
