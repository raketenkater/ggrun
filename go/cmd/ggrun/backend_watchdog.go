package main

import (
	"context"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/raketenkater/ggrun/pkg/server"
)

// watchedBackend is what the launch watchdog needs from a running backend.
type watchedBackend interface {
	IsRunning() bool
	Stop() error
	Log() string
	// CPUTicks is the backend process tree's cumulative CPU time; ok is false
	// when it cannot be read on this platform.
	CPUTicks() (ticks uint64, ok bool)
}

// backendWatch bounds how long a launch step may wait on a backend that has
// stopped working.
type backendWatch struct {
	interval     time.Duration // how often to check
	probeTimeout time.Duration // one /health request
	// wedgedAfter is how long /health may stay silent with NO CPU progress
	// before the backend counts as wedged. /health alone is not enough: ik's
	// handler waits on the main task queue, so one long llama_decode (about
	// 100 s for a 2048-token batch on CPU experts) legitimately stalls it.
	wedgedAfter time.Duration
	// stopGrace bounds the wait for the step to return once the backend has
	// been stopped.
	stopGrace time.Duration
	// onFatal, when set, runs on a fatal line before the backend is stopped,
	// while it still holds its memory.
	onFatal func()
	// cancel, when closed, stops the backend and ends the step.
	cancel <-chan struct{}
}

var defaultBackendWatch = backendWatch{
	interval:     5 * time.Second,
	probeTimeout: 10 * time.Second,
	wedgedAfter:  3 * time.Minute,
	stopGrace:    time.Minute,
}

// fatalBackendMarkers are lines ggml prints immediately before aborting. The
// abort itself can then hang in ggml's backtrace handler (it forks a child and
// waits), leaving a live process that answers nothing: MiniMax-M3 on the
// bundled ik CUDA build did exactly that, and the launch waited out a
// 20-minute canary timeout.
var fatalBackendMarkers = []string{
	"CUDA error:",
	"GGML_ASSERT(",
	"GGML_ABORT",
	"ggml_abort",
	"Segmentation fault",
	"terminate called",
	"ROCm error",
	"Memory access fault by GPU",
	"HSA_STATUS_ERROR",
}

func fatalBackendLine(log string) string {
	for _, line := range strings.Split(log, "\n") {
		for _, marker := range fatalBackendMarkers {
			if strings.Contains(line, marker) {
				return strings.TrimSpace(line)
			}
		}
		if ggmlAbortRe.MatchString(strings.TrimSpace(line)) {
			return strings.TrimSpace(line)
		}
	}
	return ""
}

// ggmlAbortRe is GGML_ABORT's own output, "<source file>:<line>: <message>",
// whatever the message. ik_llama's "mmq.cuh:112: fatal error" (an IQ1_M tensor
// reaching MMQ) matched no marker, and the launch waited out its canary
// timeouts for 28 minutes on a backend that had already aborted.
var ggmlAbortRe = regexp.MustCompile(`^\S+\.(?:c|cc|cpp|cu|cuh|h|hpp):\d+: \S`)

// runWatchingBackend runs step (a canary or verification that talks to the
// backend) and stops the backend as soon as it has exited, printed a fatal
// error, or is wedged. Stopping the backend closes its sockets, which is what
// unblocks step's pending request. A backend that is merely slow keeps running.
//
// The whole log is checked, not only lines written during step: the buffer
// belongs to this one backend process, and ggml aborts right after printing
// these lines, so a fatal line printed earlier (the MiniMax abort happened
// during calibration, before the canary) still means the process is dead.
func runWatchingBackend(b watchedBackend, healthURL string, w backendWatch, step func() error) error {
	done := make(chan error, 1)
	go func() { done <- step() }()

	client := &http.Client{Timeout: w.probeTimeout}
	ticker := time.NewTicker(w.interval)
	defer ticker.Stop()
	var silentSince time.Time
	lastTicks, ticksOK := b.CPUTicks()
	for {
		cause, canceled := "", false
		select {
		case err := <-done:
			return err
		case <-w.cancel:
			canceled = true
		case <-ticker.C:
		}
		if canceled {
			cause = "stop requested"
		} else if !b.IsRunning() {
			cause = "backend process exited"
		} else if line := fatalBackendLine(b.Log()); line != "" {
			cause = "backend reported a fatal error: " + line
			if w.onFatal != nil {
				w.onFatal()
			}
		} else if backendAnswers(client, healthURL) {
			silentSince = time.Time{}
		} else {
			ticks, ok := b.CPUTicks()
			progressing := !ok || !ticksOK || ticks != lastTicks
			lastTicks, ticksOK = ticks, ok
			switch {
			case progressing:
				silentSince = time.Time{}
			case silentSince.IsZero():
				silentSince = time.Now()
			case time.Since(silentSince) >= w.wedgedAfter:
				cause = fmt.Sprintf("backend stopped answering /health and used no CPU for %s", w.wedgedAfter)
			}
		}
		if cause == "" {
			continue
		}
		_ = b.Stop()
		select {
		case err := <-done:
			if err != nil {
				return fmt.Errorf("%s; stopped it (%v)", cause, err)
			}
			return fmt.Errorf("%s; stopped it", cause)
		case <-time.After(w.stopGrace):
			return fmt.Errorf("%s; stopped it, and the pending request did not return", cause)
		}
	}
}

// backendAnswers reports whether the backend's HTTP server answered at all. Any
// status counts: 503 while loading or with no free slot is still an answer.
func backendAnswers(client *http.Client, url string) bool {
	resp, err := client.Get(url)
	if err != nil {
		return false
	}
	_ = resp.Body.Close()
	return true
}

// servingFatalLine is fatalBackendLine for the serving phase. At verbose log
// levels the backend logs request bodies and generated text, so a marker in a
// user's prompt or a model's answer must not count: only lines that begin like
// ggml's own abort output ("CUDA error: ...", "/src/ggml-cuda.cu:139: CUDA
// error", "terminate called ...") do.
func servingFatalLine(text string) string {
	for _, line := range strings.Split(text, "\n") {
		line = strings.TrimSpace(line)
		if servingFatalRe.MatchString(line) {
			return line
		}
	}
	return ""
}

// servingFatalRe anchors the fatal markers at the start of a line, after at
// most a llama.cpp log prefix ("0.12.345.678 E ") and a "file.cu:139: " source
// location, which is how ggml writes them. A logged request body or generated
// text begins with something else. The HIP runtime writes its own lines: a page
// fault as "Memory access fault by GPU node-<n> ...", a queue error behind its
// ":0:<file>:<line>: <time>us:" prefix.
var servingFatalRe = regexp.MustCompile(`^(?:\d+\.\d+\.\d+\.\d+ [A-Z] )?(?:(?:\S+:\d+: )?(?:CUDA error|ROCm error|GGML_ASSERT\(|GGML_ABORT|ggml_abort|terminate called|Segmentation fault|Memory access fault by GPU|HSA_STATUS_ERROR)|\S+\.(?:c|cc|cpp|cu|cuh|h|hpp):\d+: \S|:\d+:\S+\s*:\d+\s*: .*HSA_STATUS_ERROR)`)

// deviceLostRe is the line a Vulkan backend prints when the driver reports a
// lost device (a GPU reset, for example after a job ran past the driver's time
// limit). The process keeps running, but the device never comes back inside
// it: later requests fail and the server aborts on a later check. Anchored
// like servingFatalRe, so a logged prompt cannot match.
var deviceLostRe = regexp.MustCompile(`^(?:\d+\.\d+\.\d+\.\d+ [A-Z] )?ggml_vulkan: device lost on (\S+)`)

// servingDeviceLost returns the device named by the first lost-device line in
// text, or "".
func servingDeviceLost(text string) string {
	for _, line := range strings.Split(text, "\n") {
		if m := deviceLostRe.FindStringSubmatch(strings.TrimSpace(line)); m != nil {
			return m[1]
		}
	}
	return ""
}

// deviceLostCause opens the restart notice after a lost device.
func deviceLostCause(device string) string {
	return fmt.Sprintf("GPU device %s was lost while serving (a GPU reset) and does not come back inside the running backend", device)
}

// servingBackend is what the serving watch needs from a running backend.
type servingBackend interface {
	IsRunning() bool
	Kill()
	LogSince(offset int) (string, int)
	CPUTicks() (uint64, bool)
}

// servingWatch bounds how long a backend may sit dead after printing a fatal
// error while serving.
type servingWatch struct {
	interval     time.Duration
	probeTimeout time.Duration
	// confirmAfter is how long, after a fatal line, /health must stay silent
	// with no CPU progress before the backend is stopped.
	confirmAfter time.Duration
	// onFatal, when set, runs once per fatal line while the backend is still
	// running, before it can be stopped.
	onFatal func()
	// onRecover, when set, runs when /health answers again after a fatal line:
	// whatever onFatal sampled describes a failure the backend survived, not a
	// later one it dies of between ticks.
	onRecover func()
	// onDeviceLost, when set, runs when the backend reports a lost GPU device;
	// the backend is then stopped and the watch returns as a crash.
	onDeviceLost func(device string)
	// monitor, when set, runs beside the watch and returns the first fault it
	// finds; onFault gets it, the backend is stopped, and the watch returns as a
	// crash.
	monitor func(ctx context.Context) servingFault
	onFault func(servingFault)
	// onStop, when set, runs before the watch stops the backend itself: its exit
	// status then says nothing about why it failed.
	onStop func()
}

var defaultServingWatch = servingWatch{interval: 2 * time.Second, probeTimeout: 5 * time.Second, confirmAfter: 20 * time.Second}

// watchStopWait bounds how long the watch waits for its own stop of a backend. A
// process stuck in the driver can outlast any signal; the restart checks it.
const watchStopWait = 30 * time.Second

func (w servingWatch) stop(b servingBackend, shutdown <-chan struct{}) {
	if w.onStop != nil {
		w.onStop()
	}
	done := make(chan struct{})
	go func() {
		defer close(done)
		b.Kill()
	}()
	select {
	case <-done:
	case <-shutdown:
	case <-time.After(watchStopWait):
	}
}

// waitForShutdownCrashOrWedge returns false when shutdown closes and true when
// the backend has died. Dead includes a backend that printed a fatal ggml error
// and then hung: ggml's abort forks a backtrace helper, which can deadlock, and
// the process then never exits. Qwen3.6-35B-A3B on the bundled ik CUDA build
// did that after "CUDA error: an unsupported value or parameter was passed to
// the function" and Claude Code waited on it indefinitely. A fatal line alone is
// not enough; /health must also stop answering and the process tree stop using
// CPU, so text in a logged prompt never stops a working server.
func waitForShutdownCrashOrWedge(b servingBackend, shutdown <-chan struct{}, healthURL string, w servingWatch) bool {
	var faults chan servingFault
	if w.monitor != nil {
		ctx, cancel := context.WithCancel(context.Background())
		faults = make(chan servingFault, 1)
		done := make(chan struct{})
		go func() {
			defer close(done)
			faults <- w.monitor(ctx)
		}()
		defer func() {
			cancel()
			<-done
		}()
	}
	ticker := time.NewTicker(w.interval)
	defer ticker.Stop()
	client := &http.Client{Timeout: w.probeTimeout}
	offset, carry, fatal := 0, "", ""
	var fatalSince time.Time
	var lastTicks uint64
	for {
		select {
		case <-shutdown:
			return false
		case fault := <-faults:
			if !b.IsRunning() {
				return true // it died by itself meanwhile
			}
			if w.onFault != nil {
				w.onFault(fault)
			}
			w.stop(b, shutdown)
			return true
		case <-ticker.C:
		}
		if !b.IsRunning() {
			return true
		}
		chunk, next := b.LogSince(offset)
		offset = next
		text := carry + chunk
		if i := strings.LastIndexByte(text, '\n'); i >= 0 {
			carry, text = text[i+1:], text[:i+1]
		} else {
			carry, text = text, ""
		}
		if len(carry) > 4096 {
			carry = carry[len(carry)-4096:]
		}
		if device := servingDeviceLost(text); device != "" {
			fmt.Fprintf(os.Stderr, "[launch] backend lost GPU device %s; stopping it\n", device)
			if w.onDeviceLost != nil {
				w.onDeviceLost(device)
			}
			w.stop(b, shutdown)
			return true
		}
		if fatal == "" {
			if fatal = servingFatalLine(text); fatal == "" {
				continue
			}
			fatalSince = time.Now()
			lastTicks, _ = b.CPUTicks()
			if w.onFatal != nil {
				w.onFatal()
			}
		}
		if backendAnswers(client, healthURL) {
			fatal = ""
			if w.onRecover != nil {
				w.onRecover()
			}
			continue
		}
		if ticks, ok := b.CPUTicks(); !ok || ticks != lastTicks {
			lastTicks, fatalSince = ticks, time.Now()
			continue
		}
		if time.Since(fatalSince) >= w.confirmAfter {
			fmt.Fprintf(os.Stderr, "[launch] backend failed and stopped responding: %s\n", fatal)
			w.stop(b, shutdown)
			return true
		}
	}
}

// backendStillHealthy is the canary's judgement of a backend whose speed probe
// timed out: still running and no fatal line in its log. /health is not used,
// because ik_llama.cpp answers it from the busy scheduler; a wedge stays the
// watchdog's call. Nil leaves the benchmark runner's own /health check.
func backendStillHealthy(b watchedBackend) func() bool {
	if b == nil {
		return nil
	}
	return func() bool { return b.IsRunning() && fatalBackendLine(b.Log()) == "" }
}

// processWatch adapts a launched backend to watchedBackend.
type processWatch struct{ p *server.Process }

func (w processWatch) IsRunning() bool { return w.p.IsRunning() }
func (w processWatch) Stop() error     { return w.p.Stop() }

func (w processWatch) Kill() { w.p.Kill() }

func (w processWatch) LogSince(offset int) (string, int) {
	if w.p.LogBuf == nil {
		return "", 0
	}
	return w.p.LogBuf.Since(offset)
}

func (w processWatch) Log() string {
	if w.p.LogBuf == nil {
		return ""
	}
	return w.p.LogBuf.String()
}

func (w processWatch) CPUTicks() (uint64, bool) {
	if w.p.Cmd == nil || w.p.Cmd.Process == nil {
		return 0, false
	}
	return processTreeCPUTicks(w.p.Cmd.Process.Pid)
}

// procEntry is one /proc/<pid>/stat row reduced to what the watchdog needs.
type procEntry struct {
	ppid  int
	comm  string
	ticks uint64
}

// processTreeCPUTicks sums utime+stime of the backend processes under root.
// The launched pid is a scope wrapper; the backend is its child. Linux only;
// elsewhere ok=false and the watchdog never treats silence as a wedge.
func processTreeCPUTicks(root int) (uint64, bool) {
	entries, err := os.ReadDir("/proc")
	if err != nil {
		return 0, false
	}
	procs := map[int]procEntry{}
	for _, entry := range entries {
		pid, err := strconv.Atoi(entry.Name())
		if err != nil {
			continue
		}
		data, err := os.ReadFile(filepath.Join("/proc", entry.Name(), "stat"))
		if err != nil {
			continue
		}
		// The command name is parenthesised and may contain spaces.
		stat := string(data)
		start, end := strings.IndexByte(stat, '('), strings.LastIndexByte(stat, ')')
		if start < 0 || end < start {
			continue
		}
		fields := strings.Fields(stat[end+1:])
		if len(fields) < 13 {
			continue
		}
		ppid, _ := strconv.Atoi(fields[1])
		utime, _ := strconv.ParseUint(fields[11], 10, 64)
		stime, _ := strconv.ParseUint(fields[12], 10, 64)
		procs[pid] = procEntry{ppid: ppid, comm: stat[start+1 : end], ticks: utime + stime}
	}
	return backendTreeTicks(procs, root)
}

// Launch helpers that live as long as the backend. The memory-scope wrapper's
// watcher subshell polls with `sleep 1` for the backend's whole life; its fork
// ticks made a frozen backend (SIGSTOP, 10 minutes, live) look busy, so the
// wedge rule never fired.
var watchdogHelperComms = map[string]bool{"sh": true, "bash": true, "dash": true, "sleep": true, "setsid": true, "systemd-run": true}

func backendTreeTicks(procs map[int]procEntry, root int) (uint64, bool) {
	if _, ok := procs[root]; !ok {
		return 0, false
	}
	var total uint64
	for pid, p := range procs {
		if watchdogHelperComms[p.comm] {
			continue
		}
		for cur, hops := pid, 0; cur > 0 && hops < 64; cur, hops = procs[cur].ppid, hops+1 {
			if cur == root {
				total += p.ticks
				break
			}
		}
	}
	return total, true
}
